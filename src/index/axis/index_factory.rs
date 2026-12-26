/*
 * Copyright 2025 ProximaDB
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//! Factory for creating AXIS-native index implementations
//!
//! This module provides a clean, adapter-free factory for creating AXIS indexes.
//! All index types are first-class citizens in the AXIS ecosystem with deep integration.

use anyhow::{Result, anyhow};
use async_trait::async_trait;
// Removed unused imports
// use std::collections::HashMap;
// use std::sync::Arc;

use crate::compute::distance_computation::DistanceMetric;
// VectorRecord eliminated from AXIS - zero-overhead storage only
use crate::index::axis::filterable_metadata::{FilterableFieldsConfig, FilterableHnswMetadata};
use crate::index::axis::indexes::dual_store_ivf::{UnifiedIvfConfig, UnifiedIvfIndex};
use crate::index::axis::indexes::hnsw_index::{AxisHnswConfig, AxisHnswIndex};
use crate::index::axis::types::IndexAlgorithm;
use crate::index::edr::{EdrIndex, EdrIndexConfig};

/// Trait for vector indexes that can be used by AXIS
///
/// TD-064: This trait now supports filterable metadata for predicate-aware search.
/// All AXIS indexes (HNSW, IVF, Annoy, LSH) can cache filterable metadata for
/// early pruning during index traversal.
///
/// Clean design: No VectorRecord, just raw vector data + optional filterable metadata
#[async_trait]
pub trait AxisVectorIndex: Send + Sync {
    /// Add a vector to the index - just ID and raw data
    async fn add(&self, id: String, vector_data: Vec<f32>) -> Result<()>;

    /// TD-064: Add a vector with filterable metadata
    ///
    /// This allows indexes to cache metadata for predicate-aware search.
    /// Default implementation falls back to add() without metadata.
    async fn add_with_metadata(
        &self,
        id: String,
        vector_data: Vec<f32>,
        _metadata: &FilterableHnswMetadata,
    ) -> Result<()> {
        // Default: ignore metadata and call standard add
        self.add(id, vector_data).await
    }

    /// Search for nearest neighbors with optional metadata filter
    async fn search(
        &self,
        query: &[f32],
        top_k: usize,
        filter: Option<&std::collections::HashMap<String, String>>,
    ) -> Result<Vec<(String, f32)>>;

    /// Search with an optional per-query accuracy-vs-latency budget.
    ///
    /// `ef_override` is the index-specific exploration budget for THIS query
    /// (HNSW `ef`; analogous knobs for other graph indexes). `None` keeps the
    /// index's own size-aware default — so the default search path is
    /// behavior-identical. Indexes that have no per-query budget knob inherit
    /// this default, which simply ignores the override and calls
    /// [`AxisVectorIndex::search`]. Only `AxisHnswIndex` overrides it today.
    ///
    /// This is the seam that lets the caller's `SearchMode`/`SearchEffort`
    /// (mapped via [`crate::core::search::SearchEffort::hnsw_ef_override`])
    /// actually control recall on the warm AXIS path, which previously
    /// discarded the knob entirely.
    async fn search_with_effort(
        &self,
        query: &[f32],
        top_k: usize,
        _ef_override: Option<usize>,
        filter: Option<&std::collections::HashMap<String, String>>,
    ) -> Result<Vec<(String, f32)>> {
        // Default: no per-query budget knob — behave exactly like `search`.
        self.search(query, top_k, filter).await
    }

    /// TD-064: Search with predicate-aware metadata filter
    ///
    /// This method allows indexes to use cached metadata for early pruning.
    /// Default implementation falls back to search() with HashMap filter.
    async fn search_with_predicate(
        &self,
        query: &[f32],
        top_k: usize,
        _tenant_id: Option<&str>,
        _time_range_ns: Option<(i64, i64)>,
        _rls_tags: Option<&[String]>,
    ) -> Result<Vec<(String, f32)>> {
        // Default: fall back to standard search
        self.search(query, top_k, None).await
    }

    /// Phase D — Quantization Trait Convergence Plan: search with a
    /// generic [`CandidateSet`] allowlist.
    ///
    /// The default implementation calls `search(query, top_k, None)` then
    /// post-filters via `cs.contains(id)`. This is the correct shape for
    /// every AXIS adapter today (Annoy/HNSW/IVF/LSH) — none of them have
    /// a scoring kernel that consumes a packed bitmap directly.
    ///
    /// The new `TurboQuantAxisIndex` adapter (next to this trait in
    /// `src/index/axis/indexes/turboquant_index.rs`) overrides this
    /// method to push the bitmap straight into the modality crate's
    /// SIMD kernel via `src/index/turboquant_bridge.rs`. The override
    /// avoids the post-filter pass entirely, which is the load-bearing
    /// win for high-selectivity (≤10%) queries — the headline result
    /// from ADR-021 §"In-kernel allowlist".
    ///
    /// Trait contract: `QuantizationMethod::supports_candidate_mask()`
    /// (in the foundation crate, Phase A) declares whether an adapter
    /// has a real override here. Default `false` ⇒ default impl runs.
    /// `true` ⇒ adapter overrides.
    async fn search_with_candidate_set(
        &self,
        query: &[f32],
        top_k: usize,
        candidate_set: Option<&dyn crate::core::search::filter_contract::CandidateSet>,
    ) -> Result<Vec<(String, f32)>> {
        // Default: ignore the mask shape, run the normal search, then
        // post-filter. Correct but slower than a kernel-pushed mask.
        let hits = self.search(query, top_k, None).await?;
        Ok(match candidate_set {
            None => hits,
            Some(cs) => hits.into_iter().filter(|(id, _)| cs.contains(id)).collect(),
        })
    }

    /// Remove a vector from the index
    async fn remove(&self, id: &str) -> Result<()>;

    /// Remove several vectors. An index that scans to remove one can do it in one scan for all.
    async fn remove_many(&self, ids: &[String]) -> Result<()> {
        for id in ids {
            self.remove(id).await?;
        }
        Ok(())
    }

    /// Get the algorithm type
    fn algorithm(&self) -> &IndexAlgorithm;

    /// Get index statistics
    fn stats(&self) -> AxisIndexStats;

    /// TD-064: Check if this index supports predicate-aware search
    ///
    /// Returns true if the index has cached metadata for filtering.
    /// Default implementation returns false (metadata not supported).
    fn supports_predicate_search(&self) -> bool {
        false
    }

    /// TD-064: Configure filterable fields for metadata extraction
    ///
    /// This tells the index which fields to extract and cache from records.
    /// Default implementation does nothing (metadata not configurable).
    fn configure_filterable_fields(&self, _config: &FilterableFieldsConfig) -> Result<()> {
        Ok(())
    }
}

/// Backwards-compat alias for [`AxisIndexStats`].
pub type IndexStats = AxisIndexStats;

/// Index statistics
#[derive(Debug, Clone)]
pub struct AxisIndexStats {
    /// Number of vectors currently stored in the index.
    pub vector_count: usize,
    /// Approximate memory consumption of the index in bytes.
    pub memory_usage_bytes: usize,
    /// Human-readable name of the index algorithm (e.g., "HNSW", "IVF").
    pub index_type: String,
}

/// AXIS index creation result
pub enum AxisIndexCreationResult {
    /// IVF index (requires training)
    Ivf(Box<UnifiedIvfIndex>),
    /// HNSW index (ready to use, no training required)
    Hnsw(Box<AxisHnswIndex>),
    /// EDR index (ready to use, no training required)
    Edr(Box<EdrIndex>),
}

/// Factory for creating AXIS-native index implementations
pub struct IndexFactory;

impl IndexFactory {
    /// Create an AXIS-native index based on the algorithm specification
    /// Returns the specific index type to allow proper initialization (e.g., training for IVF)
    pub fn create_index(
        algorithm: &IndexAlgorithm,
        dimension: usize,
        distance_metric: DistanceMetric,
    ) -> Result<AxisIndexCreationResult> {
        match algorithm {
            IndexAlgorithm::HNSW {
                m,
                ef_construction,
                ef_search,
                max_elements: _,
            } => {
                let config = AxisHnswConfig {
                    m: *m as usize,
                    ef_construction: *ef_construction as usize,
                    ef: *ef_search as usize,
                    max_layers: 16,
                    distance_metric,
                    ..AxisHnswConfig::default()
                };

                let index = AxisHnswIndex::new(config, dimension)?;
                Ok(AxisIndexCreationResult::Hnsw(Box::new(index)))
            }

            IndexAlgorithm::IVF {
                nlist,
                nprobe,
                quantizer: _,
            } => {
                let config = UnifiedIvfConfig {
                    n_clusters: *nlist as usize,
                    n_probe: *nprobe as usize,
                    dimension,
                    distance_metric,
                    ..UnifiedIvfConfig::default()
                };

                // For factory, use a default collection ID (will be updated when attached to collection)
                let index = UnifiedIvfIndex::new("default".to_string(), config)?;
                Ok(AxisIndexCreationResult::Ivf(Box::new(index)))
            }

            IndexAlgorithm::LSH { .. } => Err(anyhow!(
                "LSH index has been retired per ADR-097 D2. Use HNSW (default) or IVF instead."
            )),

            IndexAlgorithm::Annoy { .. } => Err(anyhow!(
                "Annoy index has been retired per ADR-097 D2. Use HNSW (default) or IVF instead."
            )),

            IndexAlgorithm::EDR {
                num_query_expansions,
                num_document_vectors,
                top_k,
                enable_query_expansion,
                enable_document_expansion,
            } => {
                let config = EdrIndexConfig {
                    distance_metric,
                    num_query_expansions: *num_query_expansions,
                    num_document_vectors: *num_document_vectors,
                    top_k: *top_k,
                    enable_query_expansion: *enable_query_expansion,
                    enable_document_expansion: *enable_document_expansion,
                };

                let index = EdrIndex::new(config)?;
                Ok(AxisIndexCreationResult::Edr(Box::new(index)))
            }

            IndexAlgorithm::PQ { .. } => Err(anyhow!(
                "Product Quantization will be integrated in next phase"
            )),

            _ => Err(anyhow!(
                "Index algorithm {:?} not supported for vector search",
                algorithm
            )),
        }
    }

    /// Create a pre-trained index that's ready to use
    /// This is a convenience method that handles training for algorithms that require it
    pub async fn create_trained_index(
        algorithm: &IndexAlgorithm,
        dimension: usize,
        distance_metric: DistanceMetric,
        training_data: Option<&[Vec<f32>]>,
    ) -> Result<Box<dyn AxisVectorIndex>> {
        match Self::create_index(algorithm, dimension, distance_metric)? {
            AxisIndexCreationResult::Ivf(mut index) => {
                if let Some(data) = training_data {
                    index.train(data.to_vec()).await?;
                }
                Ok(index as Box<dyn AxisVectorIndex>)
            }
            AxisIndexCreationResult::Hnsw(index) => {
                // HNSW is ready to use immediately - no training required
                Ok(index as Box<dyn AxisVectorIndex>)
            }
            AxisIndexCreationResult::Edr(index) => {
                // EDR is ready to use immediately - no training required
                Ok(index as Box<dyn AxisVectorIndex>)
            }
        }
    }
}

// No adapters needed - all index types implement AxisVectorIndex directly!

// Implementation of AxisVectorIndex for AXIS-native indexes is in their respective modules:
// - UnifiedIvfIndex in dual_store_ivf.rs
// - AxisHnswIndex in hnsw_index.rs

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_create_ivf_index() {
        let algorithm = IndexAlgorithm::IVF {
            nlist: 100,
            nprobe: 10,
            quantizer: None,
        };

        let result = IndexFactory::create_index(&algorithm, 128, DistanceMetric::Cosine);

        assert!(result.is_ok());
        match result.unwrap() {
            AxisIndexCreationResult::Ivf(index) => {
                assert_eq!(index.stats().cluster_count, 100);
            }
            _ => panic!("Expected IVF index"),
        }
    }

    #[test]
    fn test_lsh_index_retired_returns_error() {
        let algorithm = IndexAlgorithm::LSH {
            n_projections: 8,
            n_hash_tables: 10,
            hash_width: 1.0,
        };

        let result = IndexFactory::create_index(&algorithm, 128, DistanceMetric::Cosine);
        assert!(result.is_err(), "LSH must be rejected after ADR-097 D2");
        let err_msg = result.err().unwrap().to_string();
        assert!(
            err_msg.contains("retired") && err_msg.contains("ADR-097"),
            "Error should mention retirement and ADR-097: {err_msg}"
        );
    }

    #[test]
    fn test_annoy_index_retired_returns_error() {
        let algorithm = IndexAlgorithm::Annoy {
            n_trees: 5,
            search_k: -1,
            max_leaf_size: 10,
        };

        let result = IndexFactory::create_index(&algorithm, 128, DistanceMetric::Cosine);
        assert!(result.is_err(), "Annoy must be rejected after ADR-097 D2");
        let err_msg = result.err().unwrap().to_string();
        assert!(
            err_msg.contains("retired") && err_msg.contains("ADR-097"),
            "Error should mention retirement and ADR-097: {err_msg}"
        );
    }

    #[test]
    fn test_create_hnsw_index() {
        // Initialize hardware capabilities for HNSW
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init

        let algorithm = IndexAlgorithm::HNSW {
            m: 16,
            ef_construction: 200,
            ef_search: 100,
            max_elements: 10000,
        };

        let result = IndexFactory::create_index(&algorithm, 128, DistanceMetric::Cosine);

        assert!(result.is_ok());
        match result.unwrap() {
            AxisIndexCreationResult::Hnsw(index) => {
                let stats = index.stats();
                assert_eq!(stats.index_type, "HNSW");
                assert_eq!(stats.vector_count, 0); // Empty initially
            }
            _ => panic!("Expected HNSW index"),
        }
    }

    #[tokio::test]
    async fn test_create_trained_hnsw_index() {
        // Initialize hardware capabilities for HNSW
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init

        let algorithm = IndexAlgorithm::HNSW {
            m: 16,
            ef_construction: 200,
            ef_search: 50,
            max_elements: 10000,
        };

        // HNSW doesn't require training - it's ready to use immediately
        let index = IndexFactory::create_trained_index(
            &algorithm,
            4,
            DistanceMetric::Euclidean,
            None, // No training data needed
        )
        .await;

        assert!(index.is_ok());
        let index = index.unwrap();
        assert_eq!(index.stats().index_type, "HNSW");

        // Test that we can add and search vectors
        index
            .add("test_vec".to_string(), vec![1.0, 0.0, 0.0, 0.0])
            .await
            .unwrap();
        assert_eq!(index.stats().vector_count, 1);

        let results = index.search(&[1.0, 0.0, 0.0, 0.0], 1, None).await.unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, "test_vec");
    }

    #[tokio::test]
    async fn test_create_trained_index() {
        let algorithm = IndexAlgorithm::IVF {
            nlist: 4,
            nprobe: 2,
            quantizer: None,
        };

        let training_data = vec![
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0],
            vec![0.0, 0.0, 0.0, 1.0],
        ];

        let index = IndexFactory::create_trained_index(
            &algorithm,
            4,
            DistanceMetric::Euclidean,
            Some(&training_data),
        )
        .await;

        assert!(index.is_ok());
        let index = index.unwrap();
        assert_eq!(index.stats().index_type, "IVF");
    }
}
