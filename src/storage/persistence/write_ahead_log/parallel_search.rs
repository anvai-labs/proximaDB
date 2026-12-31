//! Parallel WAL Search with SIMD Optimization
//!
//! This module provides a parallel, SIMD-optimized search implementation
//! for the Write-Ahead Log (WAL) to improve search performance.
//!
//! Expected Performance Improvement: 30-40% reduction in WAL search time

use anyhow::Result;
use parking_lot::RwLock;
use rayon::prelude::*;
use std::{collections::HashMap, sync::Arc};
use tracing::debug;

use crate::core::search::OptimizedSearchRecord;
use crate::core::search::sql_value_filter::FilterContext;
use crate::storage::memtable::specialized::wal_behavior::WALVectorBatch;
use proximadb_distance_kernel::DistanceMetric;
use proximadb_distance_kernel::engine::UnifiedDistanceCompute;
use proximadb_filter_expression::FilterExpression;
use proximadb_hardware_caps::HardwareCapabilities;
use proximadb_records::ProximaRecord;

/// Parallel WAL search coordinator
pub struct ParallelWALSearch {
    /// Hardware capabilities for SIMD
    hardware: Arc<HardwareCapabilities>,

    /// Distance compute engine
    distance_compute: Arc<UnifiedDistanceCompute>,

    /// Batch size for parallel processing
    #[allow(dead_code)]
    parallel_batch_size: usize,

    /// Early termination threshold (stop when we have k * multiplier candidates)
    #[allow(dead_code)]
    early_termination_multiplier: f32,

    /// What the caller's filter reads that the rows do not carry.
    filter_context: FilterContext,
}

impl ParallelWALSearch {
    /// Create a new parallel WAL search coordinator
    pub fn new(distance_metric: DistanceMetric, filter_context: FilterContext) -> Self {
        Self {
            hardware: proximadb_hardware_caps::get_hardware_capabilities(),
            distance_compute: Arc::new(UnifiedDistanceCompute::new(distance_metric)),
            parallel_batch_size: 4,            // Process 4 batches in parallel
            early_termination_multiplier: 3.0, // Stop when we have 3x candidates
            filter_context,
        }
    }

    /// Perform parallel search across WAL batches
    pub async fn search_parallel(
        &self,
        batches: Vec<WALVectorBatch>,
        query_vector: &[f32],
        top_k: usize,
        distance_metric: &DistanceMetric,
        metadata_filters: Option<&FilterExpression>,
        include_vectors: bool,
        include_metadata: bool,
    ) -> Result<Vec<OptimizedSearchRecord>> {
        let start = std::time::Instant::now();

        if batches.is_empty() {
            return Ok(vec![]);
        }

        debug!(
            "Starting parallel WAL search across {} batches for top_k={}",
            batches.len(),
            top_k
        );

        // Use Arc for shared query vector to avoid cloning
        let query_arc = Arc::new(query_vector.to_vec());
        let filters_arc = metadata_filters.cloned();
        let distance_metric_arc = Arc::new(*distance_metric);

        // Process batches in parallel using rayon
        let candidates: Vec<WalSearchCandidate> = batches
            .into_par_iter()
            .flat_map(|batch| {
                self.process_batch_parallel(
                    batch,
                    query_arc.clone(),
                    filters_arc.as_ref(),
                    distance_metric_arc.clone(),
                    include_vectors,
                    include_metadata,
                )
            })
            .collect();

        // Use parallel sorting for large result sets
        let sorted_candidates = if candidates.len() > 1000 {
            self.parallel_top_k_sort(candidates, top_k)
        } else {
            self.sequential_top_k_sort(candidates, top_k)
        };

        // Convert to SearchResults and set ranks
        let results = sorted_candidates
            .into_iter()
            .map(|candidate| candidate.into_search_result())
            .collect();

        let elapsed = start.elapsed();
        debug!(
            "Parallel WAL search completed in {:?} (SIMD: {}, parallelism: {})",
            elapsed,
            self.hardware.has_simd(),
            rayon::current_num_threads()
        );

        Ok(results)
    }

    /// Process a single batch in parallel
    fn process_batch_parallel(
        &self,
        batch: WALVectorBatch,
        query_vector: Arc<Vec<f32>>,
        metadata_filter: Option<&FilterExpression>,
        distance_metric: Arc<DistanceMetric>,
        include_vectors: bool,
        include_metadata: bool,
    ) -> Vec<WalSearchCandidate> {
        // Use SIMD-optimized distance computation when available
        let use_simd =
            self.hardware.cpu.features.avx2_support || self.hardware.cpu.features.sse42_support;

        // Get current time in seconds for tombstone detection
        let current_time_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);

        batch
            .vector_records
            .par_iter()
            .filter_map(|record| {
                let vector = record
                    .embeddings
                    .first()
                    .map(|embedding| embedding.as_fp32_slice())
                    .unwrap_or(&[]);

                // Skip tombstones (no vector payload + expired validity marker)
                let is_tombstone = vector.is_empty()
                    && record
                        .valid_to_ns
                        .is_some_and(|e| e <= current_time_secs * 1_000_000_000);
                if is_tombstone {
                    return None;
                }

                // Skip empty vectors (safety check)
                if vector.is_empty() {
                    return None;
                }

                // Apply metadata filter if present
                if let Some(filter) = metadata_filter
                    && !self.evaluate_filter(record, filter)
                {
                    return None;
                }

                // Calculate distance using SIMD when available
                let score = if use_simd {
                    self.compute_distance_simd(&query_vector, vector, &distance_metric)
                } else {
                    self.compute_distance_scalar(&query_vector, vector, &distance_metric)
                };

                Some(WalSearchCandidate {
                    record: record.clone(),
                    score,
                    include_vectors,
                    include_metadata,
                })
            })
            .collect()
    }

    /// SIMD-optimized distance computation
    fn compute_distance_simd(&self, query: &[f32], vector: &[f32], metric: &DistanceMetric) -> f32 {
        match metric {
            DistanceMetric::Cosine => self.cosine_similarity_simd(query, vector),
            DistanceMetric::Euclidean => self.euclidean_distance_simd(query, vector),
            DistanceMetric::DotProduct => self.dot_product_simd(query, vector),
            _ => self.compute_distance_scalar(query, vector, metric),
        }
    }

    /// AVX2 optimized cosine similarity
    #[cfg(target_arch = "x86_64")]
    fn cosine_similarity_simd(&self, a: &[f32], b: &[f32]) -> f32 {
        use std::arch::x86_64::*;

        if !self.hardware.cpu.features.avx2_support {
            return self.cosine_similarity_scalar(a, b);
        }

        unsafe {
            let len = a.len().min(b.len());
            let chunks = len / 8;
            let _remainder = len % 8;

            let mut dot = 0.0f32;
            let mut norm_a = 0.0f32;
            let mut norm_b = 0.0f32;

            // Process 8 elements at a time with AVX2
            for i in 0..chunks {
                let va = _mm256_loadu_ps(a.as_ptr().add(i * 8));
                let vb = _mm256_loadu_ps(b.as_ptr().add(i * 8));

                // Dot product
                let prod = _mm256_mul_ps(va, vb);
                let sum = _mm256_hadd_ps(prod, prod);
                let sum = _mm256_hadd_ps(sum, sum);
                dot += _mm256_cvtss_f32(sum);

                // Norms
                let sq_a = _mm256_mul_ps(va, va);
                let sum_a = _mm256_hadd_ps(sq_a, sq_a);
                let sum_a = _mm256_hadd_ps(sum_a, sum_a);
                norm_a += _mm256_cvtss_f32(sum_a);

                let sq_b = _mm256_mul_ps(vb, vb);
                let sum_b = _mm256_hadd_ps(sq_b, sq_b);
                let sum_b = _mm256_hadd_ps(sum_b, sum_b);
                norm_b += _mm256_cvtss_f32(sum_b);
            }

            // Handle remainder
            for i in (chunks * 8)..len {
                dot += a[i] * b[i];
                norm_a += a[i] * a[i];
                norm_b += b[i] * b[i];
            }

            let denominator = (norm_a * norm_b).sqrt();
            if denominator > 0.0 {
                dot / denominator
            } else {
                0.0
            }
        }
    }

    /// Fallback for non-x86_64
    #[cfg(not(target_arch = "x86_64"))]
    fn cosine_similarity_simd(&self, a: &[f32], b: &[f32]) -> f32 {
        self.cosine_similarity_scalar(a, b)
    }

    /// Scalar cosine similarity fallback
    fn cosine_similarity_scalar(&self, a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();

        if norm_a > 0.0 && norm_b > 0.0 {
            dot / (norm_a * norm_b)
        } else {
            0.0
        }
    }

    /// AVX2 optimized Euclidean distance
    #[cfg(target_arch = "x86_64")]
    fn euclidean_distance_simd(&self, a: &[f32], b: &[f32]) -> f32 {
        use std::arch::x86_64::*;

        if !self.hardware.cpu.features.avx2_support {
            return self.euclidean_distance_scalar(a, b);
        }

        unsafe {
            let len = a.len().min(b.len());
            let chunks = len / 8;
            let _remainder = len % 8;

            let mut sum = 0.0f32;

            // Process 8 elements at a time
            for i in 0..chunks {
                let va = _mm256_loadu_ps(a.as_ptr().add(i * 8));
                let vb = _mm256_loadu_ps(b.as_ptr().add(i * 8));

                let diff = _mm256_sub_ps(va, vb);
                let sq = _mm256_mul_ps(diff, diff);
                let s = _mm256_hadd_ps(sq, sq);
                let s = _mm256_hadd_ps(s, s);
                sum += _mm256_cvtss_f32(s);
            }

            // Handle remainder
            for i in (chunks * 8)..len {
                let diff = a[i] - b[i];
                sum += diff * diff;
            }

            -sum.sqrt() // Negative for sorting (higher is better)
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    fn euclidean_distance_simd(&self, a: &[f32], b: &[f32]) -> f32 {
        self.euclidean_distance_scalar(a, b)
    }

    /// Scalar Euclidean distance
    fn euclidean_distance_scalar(&self, a: &[f32], b: &[f32]) -> f32 {
        let sum: f32 = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| {
                let diff = x - y;
                diff * diff
            })
            .sum();
        -sum.sqrt() // Negative for sorting
    }

    /// AVX2 optimized dot product
    #[cfg(target_arch = "x86_64")]
    fn dot_product_simd(&self, a: &[f32], b: &[f32]) -> f32 {
        use std::arch::x86_64::*;

        if !self.hardware.cpu.features.avx2_support {
            return self.dot_product_scalar(a, b);
        }

        unsafe {
            let len = a.len().min(b.len());
            let chunks = len / 8;
            let _remainder = len % 8;

            let mut dot = 0.0f32;

            for i in 0..chunks {
                let va = _mm256_loadu_ps(a.as_ptr().add(i * 8));
                let vb = _mm256_loadu_ps(b.as_ptr().add(i * 8));

                let prod = _mm256_mul_ps(va, vb);
                let sum = _mm256_hadd_ps(prod, prod);
                let sum = _mm256_hadd_ps(sum, sum);
                dot += _mm256_cvtss_f32(sum);
            }

            for i in (chunks * 8)..len {
                dot += a[i] * b[i];
            }

            dot
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    fn dot_product_simd(&self, a: &[f32], b: &[f32]) -> f32 {
        self.dot_product_scalar(a, b)
    }

    fn dot_product_scalar(&self, a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }

    /// Scalar distance computation fallback
    fn compute_distance_scalar(
        &self,
        query: &[f32],
        vector: &[f32],
        metric: &DistanceMetric,
    ) -> f32 {
        let result = self
            .distance_compute
            .calculate_distance(query, vector, metric);
        result.raw_value
    }

    /// Parallel top-k sorting for large result sets
    fn parallel_top_k_sort(
        &self,
        mut candidates: Vec<WalSearchCandidate>,
        k: usize,
    ) -> Vec<WalSearchCandidate> {
        // Use parallel partial sort for large datasets
        candidates.par_sort_unstable_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        candidates.truncate(k);
        candidates
    }

    /// Sequential top-k sorting for small result sets
    fn sequential_top_k_sort(
        &self,
        mut candidates: Vec<WalSearchCandidate>,
        k: usize,
    ) -> Vec<WalSearchCandidate> {
        candidates.sort_unstable_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        candidates.truncate(k);
        candidates
    }

    /// Evaluate the caller's filter on a record via the canonical evaluator (the
    /// record's properties, and its own fields; no intermediate json-map detour).
    fn evaluate_filter(&self, record: &ProximaRecord, filter: &FilterExpression) -> bool {
        crate::core::search::sql_value_filter::evaluate_filter_on_record(
            filter,
            record,
            &self.filter_context,
        )
    }
}

/// Backwards-compat alias for [`WalSearchCandidate`].
pub type SearchCandidate = WalSearchCandidate;

/// Intermediate search candidate
#[derive(Clone)]
pub struct WalSearchCandidate {
    record: ProximaRecord,
    score: f32,
    include_vectors: bool,
    include_metadata: bool,
}

impl WalSearchCandidate {
    /// Convert to OptimizedSearchRecord - preserves all source information
    fn into_search_result(self) -> OptimizedSearchRecord {
        let metadata = if self.include_metadata {
            proximadb_records::conversions::proxima_tree_to_value_map(&self.record.props)
        } else {
            HashMap::new()
        };

        let mut result = OptimizedSearchRecord::new(self.record.oid.clone(), self.score)
            .with_similarity(self.score)
            .with_proxima_metadata(metadata)
            .with_version_info(
                self.record.record_version as u32,
                self.record.updated_at_ns / 1_000_000,
            );

        if self.include_vectors
            && let Some(embedding) = self.record.embeddings.first()
        {
            result = result.add_vector(embedding.values.to_fp32_owned());
        }

        result
    }
}

/// Early termination support for large searches
pub struct EarlyTerminationTracker {
    target_k: usize,
    multiplier: f32,
    candidates: Arc<RwLock<Vec<WalSearchCandidate>>>,
}

impl EarlyTerminationTracker {
    pub fn new(target_k: usize, multiplier: f32) -> Self {
        Self {
            target_k,
            multiplier,
            candidates: Arc::new(RwLock::new(Vec::new())),
        }
    }

    /// Check if we should terminate early
    pub fn should_terminate(&self) -> bool {
        let candidates = self.candidates.read();
        candidates.len() >= (self.target_k as f32 * self.multiplier) as usize
    }

    /// Add candidates
    pub fn add_candidates(&self, mut new_candidates: Vec<WalSearchCandidate>) {
        let mut candidates = self.candidates.write();
        candidates.append(&mut new_candidates);
    }

    /// Get final results
    pub fn get_top_k(self) -> Vec<WalSearchCandidate> {
        let mut candidates = Arc::try_unwrap(self.candidates)
            .map_or_else(|arc| arc.read().clone(), |rwlock| rwlock.into_inner());

        candidates.sort_unstable_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        candidates.truncate(self.target_k);
        candidates
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simd_cosine_similarity() {
        let search = ParallelWALSearch::new(DistanceMetric::Cosine, FilterContext::owned_by("t1"));

        let a = vec![1.0, 2.0, 3.0, 4.0];
        let b = vec![2.0, 3.0, 4.0, 5.0];

        let simd_result = search.cosine_similarity_simd(&a, &b);
        let scalar_result = search.cosine_similarity_scalar(&a, &b);

        assert!((simd_result - scalar_result).abs() < 0.001);
    }

    /// A hit shows a nested object too.
    #[test]
    fn a_hit_keeps_its_nested_objects() {
        use proximadb_data_model::ProximaValue;
        use proximadb_records::ProximaTreeNode;
        let mut rec = ProximaRecord::default();
        rec.props.insert(
            "p".to_string(),
            ProximaTreeNode::Object(
                [(
                    "city".to_string(),
                    ProximaTreeNode::Value(ProximaValue::String("Oslo".to_string())),
                )]
                .into_iter()
                .collect(),
            ),
        );
        let hit = WalSearchCandidate {
            record: rec,
            score: 1.0,
            include_vectors: false,
            include_metadata: true,
        }
        .into_search_result();
        assert!(hit.metadata.contains_key("p"), "{:?}", hit.metadata);
    }

    #[test]
    fn test_parallel_sorting() {
        let search = ParallelWALSearch::new(DistanceMetric::Cosine, FilterContext::owned_by("t1"));

        let mut candidates = vec![];
        for i in 0..1000 {
            candidates.push(WalSearchCandidate {
                record: ProximaRecord::default(),
                score: (i as f32) / 1000.0,
                include_vectors: false,
                include_metadata: false,
            });
        }

        let sorted = search.parallel_top_k_sort(candidates, 10);
        assert_eq!(sorted.len(), 10);

        // Check that results are sorted in descending order
        for i in 1..sorted.len() {
            assert!(sorted[i - 1].score >= sorted[i].score);
        }
    }

    /// Two records with a vector and no property: a filter on `id` finds one only where
    /// the place that evaluates it reads the record's own fields (TD-FILT-ID-1).
    fn two_records() -> Vec<proximadb_records::ProximaRecord> {
        ["a", "b"]
            .into_iter()
            .map(|id| {
                proximadb_records::ProximaRecord::from(
                    proximadb_proto::proximadb_v1::VectorRecord {
                        id: id.to_string(),
                        vector: vec![1.0, 0.0],
                        ..Default::default()
                    },
                )
            })
            .collect()
    }

    fn id_is_b() -> proximadb_filter_expression::FilterExpression {
        proximadb_filter_expression::FilterExpression::Comparison {
            field: "id".to_string(),
            operator: proximadb_filter_expression::ComparisonOperator::Equals,
            value: serde_json::json!("b"),
        }
    }

    #[test]
    fn the_parallel_search_reads_the_record_s_own_id() {
        let search = ParallelWALSearch::new(DistanceMetric::Cosine, FilterContext::owned_by("t1"));
        let kept: Vec<bool> = two_records()
            .iter()
            .map(|record| search.evaluate_filter(record, &id_is_b()))
            .collect();
        assert_eq!(kept, vec![false, true]);
    }
}
