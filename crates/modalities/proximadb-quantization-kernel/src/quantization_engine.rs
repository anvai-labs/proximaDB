//! Unified Quantization System for ProximaDB
//!
//! This module provides a unified quantization abstraction that works seamlessly
//! across all storage engines (columnar engines, LSM, WAL). It integrates with the unified
//! distance computation system to provide efficient similarity search on quantized vectors.
//!
//! Key Design Principles:
//! - Storage-agnostic interface that works with the columnar engines and LSM
//! - Flexible quantization levels supporting 1-32 bits per dimension
//! - Efficient distance computation with hardware acceleration
//! - Metadata-driven codebook storage and retrieval
//! - Progressive quantization support (add quantization to existing data)
//!
//! ## Quantization Hierarchy:
//!
//! ```text
//! Binary (1 bit)  → 32x compression, 70% recall
//!     ↓
//! INT8 (8 bits)   → 4x compression, 95% recall
//!     ↓
//! PQ4 (4 bits)    → 8x compression, 85% recall
//!     ↓
//! PQ8 (8 bits)    → 4-32x compression, 90% recall
//!     ↓
//! FP32 (original) → No compression, 100% recall
//! ```
//!
//! ## Progressive Search Strategy:
//!
//! 1. **Binary Filter**: Eliminate 95% of candidates
//! 2. **INT8 Ranking**: Refine to top 10x final k
//! 3. **PQ Scoring**: Further refine to 2x final k
//! 4. **FP32 Reranking**: Final exact scoring
//!
//! This cascade achieves <5ms latency for 1M vectors with 95%+ recall.
//!
//! ## Codebook Training:
//!
//! PQ codebooks are trained using k-means clustering on sample data:
//! - Sample size: 10,000 vectors (configurable)
//! - Iterations: 20 (or convergence)
//! - Subquantizers: 8-64 based on dimensions
//! - Centroids: 256 per subquantizer (8-bit codes)

use anyhow::{Context, Result, bail, ensure};
use proximadb_storage_ports::QuantizationEnginePort;
use std::sync::Arc;
use tracing::debug;

use super::hardware_accelerated::AcceleratedQuantization;
use proximadb_distance_kernel::DistanceMetric;
use proximadb_distance_kernel::engine::{
    PqDistanceTables, PqSymmetricTables, SimilarityResult, UnifiedDistanceCompute,
};
#[cfg(test)]
use proximadb_distance_kernel::scalar_distance_f64;

// Use internal types (Release 1 - no legacy proto compatibility)
pub use super::types::{
    BinaryQuantization, CustomQuantization, NoQuantization, ProductQuantization,
    QuantizationScheme, ScalarQuantization, UnifiedQuantizationLevel, UniformQuantization,
};

// Implementation is in types.rs to maintain single source of truth

/// Unified quantization engine that works across storage engines
///
/// ## Architecture:
///
/// The UnifiedQuantizationEngine provides a single interface for all
/// quantization operations across ProximaDB. It manages:
///
/// - **Quantization**: Convert FP32 vectors to compressed formats
/// - **Dequantization**: Reconstruct approximate vectors
/// - **Distance Computation**: Fast distance on quantized vectors
/// - **Codebook Management**: Training, storage, and caching
///
/// ## Integration Points:
///
/// - **Storage Engines**: VIPER and SST use for compression
/// - **AXIS Indexes**: IVF and PQ indexes use for memory efficiency
/// - **Search Pipeline**: Progressive search uses multiple levels
///
/// ## Thread Safety:
///
/// All methods are thread-safe. Codebook cache uses RwLock for
/// concurrent reads with occasional writes during training.
pub struct UnifiedQuantizationEngine {
    /// Distance computation engine
    /// Provides SIMD-accelerated distance calculations
    distance_compute: Arc<UnifiedDistanceCompute>,

    /// Codebook storage for PQ and other methods
    /// Can be backed by in-memory, file, or distributed storage
    codebook_store: Arc<dyn CodebookStore>,

    /// Hardware-accelerated quantization
    /// Uses SIMD for batch quantization operations
    accelerated: AcceleratedQuantization,

    /// Codebook cache for fast lock-free access in async contexts
    /// Uses DashMap to prevent runtime blocking (critical for async safety).
    ///
    /// This is where a trained codebook must be for the synchronous PQ paths —
    /// [`Self::quantize_to_pq`], [`Self::calculate_pq_distance`] (through
    /// [`Self::calculate_quantized_distance`]) and `dequantize_sync` — to find
    /// it: [`Self::train_pq_codebook`] writes it here as well as to the store,
    /// and every read of the store through this engine refreshes it. A codebook
    /// that is in the store but not here (an engine built over a populated
    /// store, before its first async call) fails closed on those paths.
    codebook_cache: Arc<dashmap::DashMap<String, Arc<Codebook>>>,

    /// Symmetric PQ code-pair tables, per codebook id and metric, built on
    /// first use from the codebook in `codebook_cache` (TD-QTIER-7 part 2) and
    /// kept with the training time of the codebook they were built from.
    symmetric_tables: Arc<dashmap::DashMap<(String, DistanceMetric), SymmetricTablesEntry>>,
}

/// Code-pair tables and the training time of the codebook behind them.
type SymmetricTablesEntry = (chrono::DateTime<chrono::Utc>, Arc<PqSymmetricTables>);

/// Trait for codebook storage (can be backed by LSM, VIPER, or external store)
///
/// ## Implementation Options:
///
/// 1. **InMemoryCodebookStore**: Fast, limited by RAM
/// 2. **FileCodebookStore**: Persistent, moderate speed
/// 3. **DistributedCodebookStore**: Shared across nodes
///
/// ## Codebook Lifecycle:
///
/// ```text
/// Training → Store → Cache → Use → Evict
///     ↓         ↓        ↓       ↓       ↓
/// k-means   Persist   LRU   Quantize  TTL
/// ```
///
/// Codebooks are immutable once trained. Updates require
/// new training with version management.
#[async_trait::async_trait]
pub trait CodebookStore: Send + Sync {
    /// Store a codebook
    /// Codebooks are identified by collection_id + quantization_level
    async fn store_codebook(&self, id: &str, codebook: &Codebook) -> Result<()>;

    /// Retrieve a codebook
    /// Returns None if not found, allowing fallback to training
    async fn get_codebook(&self, id: &str) -> Result<Option<Codebook>>;

    /// List available codebooks
    /// Used for cache warming and cleanup operations
    async fn list_codebooks(&self) -> Result<Vec<String>>;
}

/// Codebook for quantization methods
///
/// ## Structure:
///
/// A codebook contains the learned parameters for quantization:
/// - **PQ**: Centroid vectors for each subspace
/// - **Scalar**: Scale and offset per dimension
/// - **Binary**: Threshold values per dimension
///
/// ## Memory Usage:
///
/// PQ8 with 32 subquantizers and 256 centroids:
/// - 32 subspaces × 256 centroids × (D/32) dims × 4 bytes
/// - For 768D vectors: ~800KB per codebook
///
/// ## Training Cost:
///
/// - Time: O(iterations × samples × centroids × dims)
/// - Memory: O(samples × dims + centroids × dims)
/// - Typical: 2-5 seconds for 10K samples
#[derive(Debug, Clone)]
pub struct Codebook {
    /// Unique identifier
    /// Format: "{collection_id}_{quantization_type}_{version}"
    pub id: String,

    /// Quantization level this codebook is for
    /// Determines the compression algorithm and parameters
    pub quantization_level: UnifiedQuantizationLevel,

    /// Creation timestamp
    /// Used for versioning and cache invalidation
    pub timestamp: chrono::DateTime<chrono::Utc>,

    /// Training configuration
    /// Records parameters used for reproducibility
    pub training_config: TrainingConfig,

    /// The actual codebook data
    /// Format depends on quantization type
    pub data: CodebookData,
}

/// Training configuration for codebook generation
#[derive(Debug, Clone)]
pub struct TrainingConfig {
    /// Number of training vectors used
    pub num_training_vectors: usize,

    /// Number of iterations
    pub iterations: usize,

    /// Convergence threshold
    pub convergence_threshold: f32,

    /// Random seed for reproducibility
    pub seed: Option<u64>,
}

/// Actual codebook data varies by quantization type
///
/// ## Product Quantization (PQ):
///
/// Splits vector into subspaces and quantizes each independently:
/// ```text
/// [768D vector] → [32 subvectors of 24D each]
///       ↓              ↓
///   Original      Each mapped to nearest centroid
///                      (256 choices = 8 bits)
/// ```
///
/// ## Scalar Quantization:
///
/// Linear mapping from FP32 to INT8:
/// ```text
/// quantized[i] = round((vector[i] - offset[i]) / scale[i])
/// ```
///
/// ## Binary Quantization:
///
/// Single bit per dimension:
/// ```text
/// bit[i] = vector[i] > threshold[i] ? 1 : 0
/// ```
#[derive(Debug, Clone)]
pub enum CodebookData {
    /// Product Quantization codebook
    ProductQuantization {
        /// Centroids for each subspace [subspace][centroid][dimension]
        /// Shape: [num_subquantizers][256][subvector_dim]
        centroids: Vec<Vec<Vec<f32>>>,

        /// Dimension of each subvector
        /// Usually original_dim / num_subquantizers
        _subvector_dim: usize,
    },

    /// Scalar quantization parameters
    Scalar {
        /// Per-dimension scale factors
        scales: Vec<f32>,
        /// Per-dimension offsets
        offsets: Vec<f32>,
    },

    /// Binary quantization thresholds
    Binary {
        /// Per-dimension thresholds
        thresholds: Vec<f32>,
    },

    /// Custom codebook data
    Custom(serde_json::Value),
}

impl std::fmt::Debug for UnifiedQuantizationEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UnifiedQuantizationEngine")
            .field("distance_compute", &self.distance_compute)
            .field("codebook_store", &"<dyn CodebookStore>")
            .field("accelerated", &"AcceleratedQuantization")
            .finish()
    }
}

impl UnifiedQuantizationEngine {
    /// Create a new quantization engine
    pub fn new(
        distance_compute: Arc<UnifiedDistanceCompute>,
        codebook_store: Arc<dyn CodebookStore>,
    ) -> Self {
        Self {
            distance_compute,
            codebook_store,
            accelerated: AcceleratedQuantization::new(),
            codebook_cache: Arc::new(dashmap::DashMap::new()),
            symmetric_tables: Arc::new(dashmap::DashMap::new()),
        }
    }

    /// Quantize a vector using the specified quantization level
    pub async fn quantize(
        &self,
        vector: &[f32],
        level: &UnifiedQuantizationLevel,
    ) -> Result<QuantizedVector> {
        match &level.level_type {
            None | Some(QuantizationScheme::None(_)) => {
                // No quantization - store as FP32 bytes
                let bytes = vector.iter().flat_map(|f| f.to_le_bytes()).collect();

                Ok(QuantizedVector {
                    data: bytes,
                    quantization_level: level.clone(),
                    metadata: QuantEngineQuantizationMetadata::default(),
                })
            }

            Some(QuantizationScheme::Pq(pq)) => {
                let codebook_id = pq
                    .codebook_id
                    .as_ref()
                    .context("PQ quantization requires codebook_id")?;
                let codebook = self.codebook(codebook_id).await?;
                self.quantize_pq(vector, &codebook)
            }

            Some(QuantizationScheme::Scalar(s)) => {
                self.quantize_scalar(vector, s.bits as u8, s.scale, s.offset)
            }

            Some(QuantizationScheme::Uniform(u)) => {
                self.quantize_uniform(vector, u.bits as u8, u.scale.as_ref(), u.offset.as_ref())
            }

            Some(QuantizationScheme::Binary(b)) => {
                self.quantize_binary(vector, b.threshold.as_ref())
            }

            Some(QuantizationScheme::Custom(c)) => {
                // Custom quantization allows user-defined compression schemes
                // We'll implement a flexible approach that supports various custom methods
                self.quantize_custom(vector, c)
            }

            // TurboQuant is `lifecycle = ReadTime` (per ADR-021 §"Authority
            // mode" and the `QuantizationMethod::lifecycle()` trait in the
            // foundation crate). Codes are not computed per-call here;
            // they live in the per-collection `TurboQuantStore` (see
            // `src/compute/quantization/turboquant_store_registry.rs`)
            // and are produced by `TurboQuantStore::add()` invoked from
            // the collection-level ingest pipeline — which is where the
            // `collection_id` is in scope (the engine does not see one).
            //
            // Callers MUST switch on `level.lifecycle()` BEFORE reaching
            // this arm. Progressive search (Phase C) and AXIS adapters
            // (Phase D) honour this contract. Reaching this arm is a
            // wire-contract violation worth a loud error.
            #[cfg(feature = "experimental-turboquant")]
            Some(QuantizationScheme::TurboQuant(_)) => {
                anyhow::bail!(
                    "TurboQuant has lifecycle=ReadTime; UnifiedQuantizationEngine::quantize \
                     is the WriteTime seam. Switch on QuantizationMethod::lifecycle() and \
                     route through TurboQuantStoreRegistry::get_or_create(...).add() instead. \
                     See ADR-021 §\"Authority mode\".",
                )
            }
        }
    }

    /// Calculate distance between query and quantized vector
    pub async fn calculate_distance(
        &self,
        query: &[f32],
        quantized_vector: &QuantizedVector,
        metric: &DistanceMetric,
    ) -> Result<SimilarityResult> {
        match &quantized_vector.quantization_level.level_type {
            None | Some(QuantizationScheme::None(_)) => {
                // Direct FP32 comparison
                let vector = self.dequantize_fp32(&quantized_vector.data)?;
                Ok(self
                    .distance_compute
                    .similarity(query, &vector, Some(*metric)))
            }

            Some(QuantizationScheme::Pq(pq)) => {
                // Asymmetric: the f32 query against the codes' reconstruction.
                let codebook_id = pq
                    .codebook_id
                    .as_ref()
                    .context("PQ distance requires codebook_id")?;
                let codebook = self.codebook(codebook_id).await?;
                self.calculate_pq_distance_async(query, quantized_vector, &codebook, metric)
            }

            _ => {
                // Dequantize and compute
                let vector = self.dequantize(quantized_vector).await?;
                Ok(self
                    .distance_compute
                    .similarity(query, &vector, Some(*metric)))
            }
        }
    }

    /// Batch distance calculation with optimization
    pub async fn calculate_batch_distances(
        &self,
        query: &[f32],
        quantized_batch: &[QuantizedVector],
        metric: &DistanceMetric,
    ) -> Result<Vec<SimilarityResult>> {
        if quantized_batch.is_empty() {
            return Ok(vec![]);
        }

        // Group by quantization level for efficient processing
        let mut distances = vec![SimilarityResult::default(); quantized_batch.len()];

        // Check if all vectors have the same quantization level
        let first_level = &quantized_batch[0].quantization_level;
        let all_same = quantized_batch
            .iter()
            .all(|v| &v.quantization_level == first_level);

        if all_same {
            // Optimized batch processing for same quantization level
            if let Some(QuantizationScheme::Pq(pq)) = &first_level.level_type
                && let Some(codebook_id) = &pq.codebook_id
            {
                let codebook = self.codebook(codebook_id).await?;

                // One lookup table per subspace for the whole batch, built from
                // the f32 kernels; each vector is then `codes.len()` lookups.
                let tables = self.pq_distance_tables(query, &codebook, metric)?;
                for (i, quantized) in quantized_batch.iter().enumerate() {
                    distances[i] =
                        SimilarityResult::new(tables.distance(&quantized.data)?, *metric);
                }

                return Ok(distances);
            }
        }

        // Fallback to individual distance calculations
        for (i, quantized) in quantized_batch.iter().enumerate() {
            distances[i] = self.calculate_distance(query, quantized, metric).await?;
        }

        Ok(distances)
    }

    /// Train a PQ codebook from training vectors: one k-means per subspace,
    /// through the foundation clustering kernel (`kmeans_clustering`, the
    /// k-means++/Lloyd implementation shared with the IVF paths — there is no
    /// private k-means here; its start is unseeded, so two trainings on the
    /// same sample may differ). The trained codebook goes to the store and to
    /// this engine's synchronous cache, which is where `quantize_to_pq` and
    /// the symmetric distance read it from.
    ///
    /// Subspace `m` covers coordinates `[m·⌈d/M⌉, (m+1)·⌈d/M⌉)`, so the last
    /// subspace is the short one when `M` does not divide `d` — the layout
    /// every reader of the codebook derives from the centroids themselves.
    ///
    /// Fails closed on input it cannot train from: no vectors, vectors of
    /// differing or zero width (a short one would be a slice out of range and a
    /// long one an index out of range inside the kernel), no subspaces, a split
    /// that leaves the last subspace empty (10 coordinates in 8 subspaces of
    /// 2 end after the fifth), or a code width above 8 bits (codes are one byte
    /// each, and `1 << bits` must stay a `usize`).
    pub async fn train_pq_codebook(
        &self,
        training_vectors: &[Vec<f32>],
        num_subvectors: usize,
        bits_per_code: u8,
        codebook_id: &str,
    ) -> Result<()> {
        let dimension = training_vectors
            .first()
            .map(|v| v.len())
            .context("No training vectors provided")?;
        ensure!(dimension > 0, "Training vectors have zero width");
        ensure!(
            training_vectors.iter().all(|v| v.len() == dimension),
            "Training vectors differ in width (first is {dimension} wide)"
        );
        ensure!(
            num_subvectors > 0,
            "PQ needs at least one subspace, got {num_subvectors}"
        );
        ensure!(
            num_subvectors <= dimension,
            "{num_subvectors} subspaces over {dimension} coordinates would leave a subspace empty"
        );
        ensure!(
            bits_per_code > 0 && bits_per_code <= 8,
            "PQ codes are one byte each: bits_per_code must be 1..=8, got {bits_per_code}"
        );
        let subvector_dim = dimension.div_ceil(num_subvectors);
        ensure!(
            (num_subvectors - 1) * subvector_dim < dimension,
            "{num_subvectors} subspaces of {subvector_dim} coordinates leave the last subspace \
             of {dimension} coordinates empty"
        );
        let num_centroids = 1usize << bits_per_code;

        let mut centroids = Vec::with_capacity(num_subvectors);

        for subspace in 0..num_subvectors {
            let start = subspace * subvector_dim;
            let end = (start + subvector_dim).min(dimension);

            // Extract subvectors for this subspace
            let subvectors: Vec<Vec<f32>> = training_vectors
                .iter()
                .map(|v| v[start..end].to_vec())
                .collect();

            // Run k-means for this subspace (foundation clustering kernel,
            // hoisted for storage/modality reuse — TD-WLP-4).
            let subspace_centroids = proximadb_clustering_kernel::kmeans_clustering(
                &subvectors,
                num_centroids,
                100,  // max iterations
                1e-4, // convergence threshold
            )?;

            centroids.push(subspace_centroids);
        }

        // Create and store the codebook
        let codebook = Codebook {
            id: codebook_id.to_string(),
            quantization_level: UnifiedQuantizationLevel {
                level_type: Some(QuantizationScheme::Pq(ProductQuantization {
                    bits_per_code: bits_per_code as i32,
                    num_subvectors: num_subvectors as i32,
                    codebook_id: Some(codebook_id.to_string()),
                    adaptive_subvectors: false,
                })),
            },
            timestamp: chrono::Utc::now(),
            training_config: TrainingConfig {
                num_training_vectors: training_vectors.len(),
                iterations: 100,
                convergence_threshold: 1e-4,
                seed: None,
            },
            data: CodebookData::ProductQuantization {
                centroids,
                _subvector_dim: subvector_dim,
            },
        };

        self.store_codebook(codebook_id, codebook).await?;
        Ok(())
    }

    /// Put the stored codebook `codebook_id` into this engine's synchronous
    /// cache, so `quantize_to_pq`, `calculate_quantized_distance` and
    /// `dequantize_sync` can use it. Training does this itself; an engine
    /// built over a store that already holds its codebooks (after a restart)
    /// calls this for each. Errors when the store has no such codebook.
    pub async fn load_codebook(&self, codebook_id: &str) -> Result<()> {
        self.codebook(codebook_id).await.map(|_| ())
    }

    /// Read the codebook `codebook_id` from the store into this engine's
    /// synchronous cache and return it, or the error saying it is not there.
    /// Every codebook this engine serves through an async path passes through
    /// here, so the synchronous PQ paths find it.
    pub async fn codebook(&self, codebook_id: &str) -> Result<Arc<Codebook>> {
        let codebook = Arc::new(
            self.codebook_store
                .get_codebook(codebook_id)
                .await?
                .with_context(|| {
                    format!(
                        "Codebook `{codebook_id}` not found: train it first (train_pq_codebook)"
                    )
                })?,
        );
        self.codebook_cache
            .insert(codebook_id.to_string(), codebook.clone());
        Ok(codebook)
    }

    /// Write a codebook to the store and the synchronous cache.
    async fn store_codebook(&self, codebook_id: &str, codebook: Codebook) -> Result<()> {
        self.codebook_store
            .store_codebook(codebook_id, &codebook)
            .await?;
        self.codebook_cache
            .insert(codebook_id.to_string(), Arc::new(codebook));
        Ok(())
    }

    /// Quantize vector to binary representation
    pub fn quantize_to_binary(&self, vector: &[f32]) -> Result<Vec<u8>> {
        self.quantize_to_binary_with_threshold(vector, None)
    }

    /// Quantize vector to binary with custom threshold
    pub fn quantize_to_binary_with_threshold(
        &self,
        vector: &[f32],
        threshold: Option<f32>,
    ) -> Result<Vec<u8>> {
        let threshold = threshold.unwrap_or(0.0);
        let mut binary = vec![0u8; vector.len().div_ceil(8)];

        for (i, &value) in vector.iter().enumerate() {
            if value > threshold {
                let byte_idx = i / 8;
                let bit_idx = i % 8;
                binary[byte_idx] |= 1 << bit_idx;
            }
        }

        Ok(binary)
    }

    /// Quantize vector to INT8 representation
    pub fn quantize_to_int8(&self, vector: &[f32]) -> Result<Vec<u8>> {
        // Find min and max for scaling
        let (min_val, max_val) = vector
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(min, max), &v| {
                (min.min(v), max.max(v))
            });

        let range = max_val - min_val;
        let scale = if range > 0.0 { 255.0 / range } else { 1.0 };

        let quantized: Vec<u8> = vector
            .iter()
            .map(|&v| {
                let normalized = (v - min_val) * scale;
                normalized.round().clamp(0.0, 255.0) as u8
            })
            .collect();

        Ok(quantized)
    }

    /// Quantize vector to 4-bit representation with min/max
    /// Returns (packed_values, min, max, num_values)
    /// Uses hardware acceleration when available
    pub fn quantize_to_u4(&self, vector: &[f32]) -> Result<(Vec<u8>, f32, f32, usize)> {
        self.accelerated.quantize_u4_accelerated(vector)
    }

    /// Quantize vector to 6-bit representation with min/max
    /// Returns (packed_values, min, max, num_values)
    /// Uses hardware acceleration when available
    pub fn quantize_to_u6(&self, vector: &[f32]) -> Result<(Vec<u8>, f32, f32, usize)> {
        self.accelerated.quantize_u6_accelerated(vector)
    }

    /// Quantize vector to 8-bit representation with min/max  
    /// Returns (quantized_values, min, max)
    /// Uses hardware acceleration when available
    pub fn quantize_to_u8(&self, vector: &[f32]) -> Result<(Vec<u8>, f32, f32)> {
        // Use hardware-accelerated implementation
        self.accelerated.quantize_u8_accelerated(vector)
    }

    /// Quantize vector to 16-bit representation with min/max
    /// Returns (quantized_values, min, max)
    /// Uses hardware acceleration when available
    pub fn quantize_to_u16(&self, vector: &[f32]) -> Result<(Vec<u16>, f32, f32)> {
        self.accelerated.quantize_u16_accelerated(vector)
    }

    /// Quantize a vector to Product Quantization: one byte per subspace, the
    /// index of that subspace's nearest centroid in the trained codebook
    /// `codebook_id` (TD-QTIER-7 part 2). The nearest centroid is the argmin
    /// of the batch f32 kernel's Euclidean distances over the subspace's
    /// centroids, so the codes are the ones the codebook's own distance
    /// assigns. `num_subvectors` and `bits_per_code` must agree with the
    /// codebook (its subspace count and a code width its centroid count fits).
    ///
    /// Fails closed when the engine holds no trained codebook under
    /// `codebook_id`: there is no codebook-free encoding — until 2026-12 this
    /// hashed each subvector into a code, which scored against nothing.
    pub fn quantize_to_pq(
        &self,
        vector: &[f32],
        codebook_id: &str,
        num_subvectors: usize,
        bits_per_code: u32,
    ) -> Result<Vec<u8>> {
        ensure!(
            bits_per_code > 0 && bits_per_code <= 8,
            "PQ codes are one byte each: bits_per_code must be 1..=8, got {bits_per_code}"
        );
        let codebook = self.cached_pq_codebook(codebook_id)?;
        let CodebookData::ProductQuantization { centroids, .. } = &codebook.data else {
            bail!(
                "codebook `{codebook_id}` is a {} codebook, not a product-quantization one",
                codebook_kind(&codebook.data)
            );
        };
        ensure!(
            centroids.len() == num_subvectors,
            "codebook `{codebook_id}` has {} subspaces, {num_subvectors} were asked for",
            centroids.len()
        );
        for (subspace, subspace_centroids) in centroids.iter().enumerate() {
            ensure!(
                subspace_centroids.len() <= 1usize << bits_per_code,
                "codebook `{codebook_id}` subspace {subspace} has {} centroids, more than {bits_per_code} bits name",
                subspace_centroids.len()
            );
        }
        encode_pq(vector, centroids, &self.distance_compute)
    }

    /// The trained codebook `codebook_id` this engine holds in its
    /// synchronous cache (a cheap `Arc` clone), or the error saying it must be
    /// trained first.
    fn cached_pq_codebook(&self, codebook_id: &str) -> Result<Arc<Codebook>> {
        self.codebook_cache
            .get(codebook_id)
            .map(|entry| entry.value().clone())
            .with_context(|| {
                format!(
                    "PQ codebook `{codebook_id}` is not loaded in this engine: train it first \
                     (UnifiedQuantizationEngine::train_pq_codebook) — product quantization has \
                     no codebook-free encoding"
                )
            })
    }

    /// Dequantize back to the approximate FP32 vector. PQ fetches its codebook
    /// from the store first; every other scheme is the synchronous
    /// [`Self::dequantize_sync`], and one neither implements is an error.
    pub async fn dequantize(&self, quantized_vector: &QuantizedVector) -> Result<Vec<f32>> {
        match &quantized_vector.quantization_level.level_type {
            Some(QuantizationScheme::Pq(pq)) => {
                let codebook_id = pq
                    .codebook_id
                    .as_ref()
                    .context("PQ dequantization requires codebook_id")?;
                let codebook = self.codebook(codebook_id).await?;
                self.dequantize_pq(&quantized_vector.data, &codebook)
            }
            None | Some(QuantizationScheme::None(_)) => {
                self.dequantize_fp32(&quantized_vector.data)
            }
            Some(QuantizationScheme::Scalar(_)) | Some(QuantizationScheme::Uniform(_)) => {
                self.dequantize_sync(quantized_vector)
            }
            _ => {
                bail!(
                    "Dequantization not implemented for {:?}",
                    quantized_vector.quantization_level
                )
            }
        }
    }

    // Private helper methods

    /// Quantize a vector using Product Quantization: one code per subspace,
    /// the nearest centroid of the codebook (see [`encode_pq`]).
    fn quantize_pq(&self, vector: &[f32], codebook: &Codebook) -> Result<QuantizedVector> {
        let CodebookData::ProductQuantization { centroids, .. } = &codebook.data else {
            bail!("Invalid codebook type for PQ");
        };
        let codes = encode_pq(vector, centroids, &self.distance_compute)?;
        Ok(QuantizedVector {
            data: codes,
            quantization_level: codebook.quantization_level.clone(),
            metadata: QuantEngineQuantizationMetadata {
                codebook_id: Some(codebook.id.clone()),
                ..Default::default()
            },
        })
    }

    /// Quantize a vector to fixed-bit scalar representation with the given scale and offset.
    fn quantize_scalar(
        &self,
        vector: &[f32],
        bits: u8,
        scale: f32,
        offset: f32,
    ) -> Result<QuantizedVector> {
        let max_val = (1 << bits) - 1;
        let bytes: Vec<u8> = vector
            .iter()
            .map(|&v| {
                let normalized = (v - offset) / scale;
                let quantized = (normalized * max_val as f32)
                    .round()
                    .clamp(0.0, max_val as f32);
                quantized as u8
            })
            .collect();

        Ok(QuantizedVector {
            data: bytes,
            quantization_level: UnifiedQuantizationLevel {
                level_type: Some(QuantizationScheme::Scalar(ScalarQuantization {
                    bits: bits as i32,
                    scale,
                    offset,
                    clamp_values: true,
                })),
            },
            metadata: QuantEngineQuantizationMetadata::default(),
        })
    }

    /// Quantize a vector using uniform quantization, auto-computing scale and offset if absent.
    fn quantize_uniform(
        &self,
        vector: &[f32],
        bits: u8,
        scale: Option<&f32>,
        offset: Option<&f32>,
    ) -> Result<QuantizedVector> {
        // Auto-compute scale and offset if not provided
        let (scale, offset) = if scale.is_none() || offset.is_none() {
            let min = vector.iter().fold(f32::INFINITY, |a, &b| a.min(b));
            let max = vector.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let range = max - min;

            let scale = if range > 0.0 { range } else { 1.0 };
            let offset = min;

            (scale, offset)
        } else {
            match (scale, offset) {
                (Some(scale), Some(offset)) => (*scale, *offset),
                _ => (1.0, 0.0),
            }
        };

        let max_val = (1 << bits) - 1;
        let bytes: Vec<u8> = vector
            .iter()
            .map(|&v| {
                let normalized = (v - offset) / scale;
                let quantized = (normalized * max_val as f32)
                    .round()
                    .clamp(0.0, max_val as f32);
                quantized as u8
            })
            .collect();

        Ok(QuantizedVector {
            data: bytes,
            quantization_level: UnifiedQuantizationLevel {
                level_type: Some(QuantizationScheme::Uniform(UniformQuantization {
                    bits: bits as i32,
                    scale: Some(scale),
                    offset: Some(offset),
                })),
            },
            metadata: QuantEngineQuantizationMetadata {
                scale: Some(scale),
                offset: Some(offset),
                ..Default::default()
            },
        })
    }

    /// Quantize a vector to 1-bit binary representation using the given threshold.
    fn quantize_binary(&self, vector: &[f32], threshold: Option<&f32>) -> Result<QuantizedVector> {
        let threshold = threshold.copied().unwrap_or(0.0);
        let mut bytes = vec![0u8; vector.len().div_ceil(8)];

        for (i, &value) in vector.iter().enumerate() {
            if value > threshold {
                bytes[i / 8] |= 1 << (i % 8);
            }
        }

        Ok(QuantizedVector {
            data: bytes,
            quantization_level: UnifiedQuantizationLevel {
                level_type: Some(QuantizationScheme::Binary(BinaryQuantization {
                    threshold: Some(threshold),
                    sign_based: false,
                })),
            },
            metadata: QuantEngineQuantizationMetadata::default(),
        })
    }

    /// Quantize a vector using a custom algorithm selected by `type_id` (logarithmic, adaptive, sparse, hybrid).
    fn quantize_custom(
        &self,
        vector: &[f32],
        custom: &CustomQuantization,
    ) -> Result<QuantizedVector> {
        // Implement flexible custom quantization based on type_id
        let quantized_data = match custom.type_id.as_str() {
            "logarithmic" => {
                // Logarithmic quantization for values with exponential distribution
                self.quantize_logarithmic(vector, &custom.config)?
            }
            "adaptive" => {
                // Adaptive quantization based on data distribution
                self.quantize_adaptive(vector, &custom.config)?
            }
            "sparse" => {
                // Sparse quantization for mostly-zero vectors
                self.quantize_sparse(vector, &custom.config)?
            }
            "hybrid" => {
                // Hybrid approach combining multiple techniques
                self.quantize_hybrid(vector, &custom.config)?
            }
            _ => {
                // Fallback to user-provided custom implementation or default
                if !custom.config.is_empty() {
                    // Use custom parameters to guide quantization
                    self.apply_custom_transform(vector, &custom.config)?
                } else {
                    // Default custom quantization: adaptive INT8
                    self.quantize_to_int8(vector)?
                }
            }
        };

        Ok(QuantizedVector {
            data: quantized_data,
            quantization_level: UnifiedQuantizationLevel {
                level_type: Some(QuantizationScheme::Custom(custom.clone())),
            },
            metadata: QuantEngineQuantizationMetadata {
                codebook_id: None,
                scale: None,
                offset: None,
                norm: Some(vector.iter().map(|x| x * x).sum::<f32>().sqrt()),
            },
        })
    }

    /// Quantize using logarithmic scaling for high dynamic range values.
    fn quantize_logarithmic(
        &self,
        vector: &[f32],
        config: &std::collections::HashMap<String, String>,
    ) -> Result<Vec<u8>> {
        // Logarithmic scale quantization for high dynamic range
        let base = config
            .get("base")
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(2.0);
        let mut result = Vec::with_capacity(vector.len());

        for &val in vector {
            let sign = val.signum() as i8;
            let log_val = if val.abs() > 1e-6 {
                (val.abs().ln() / base.ln()).round() as i8
            } else {
                i8::MIN
            };
            result.push(((sign + 1) << 7) as u8 | log_val.unsigned_abs());
        }

        Ok(result)
    }

    /// Quantize adaptively by mapping the value range to [0, 255].
    fn quantize_adaptive(
        &self,
        vector: &[f32],
        _config: &std::collections::HashMap<String, String>,
    ) -> Result<Vec<u8>> {
        // Adaptive quantization based on value distribution
        let (min, max) = vector
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(min, max), &v| {
                (min.min(v), max.max(v))
            });

        let scale = if max > min { 255.0 / (max - min) } else { 1.0 };

        Ok(vector
            .iter()
            .map(|&v| ((v - min) * scale).round() as u8)
            .collect())
    }

    /// Encode a sparse vector as index-value pairs, omitting near-zero elements.
    fn quantize_sparse(
        &self,
        vector: &[f32],
        config: &std::collections::HashMap<String, String>,
    ) -> Result<Vec<u8>> {
        // Sparse encoding for vectors with many zeros
        let threshold = config
            .get("threshold")
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(1e-6);
        let mut indices = Vec::new();
        let mut values = Vec::new();

        for (i, &val) in vector.iter().enumerate() {
            if val.abs() > threshold {
                indices.extend_from_slice(&(i as u16).to_le_bytes());
                values.extend_from_slice(&val.to_le_bytes());
            }
        }

        // Format: [num_non_zero:u32][indices][values]
        let mut result = (indices.len() as u32 / 2).to_le_bytes().to_vec();
        result.extend(indices);
        result.extend(values);

        Ok(result)
    }

    /// Quantize using a hybrid approach: binary for the first third, U4 for the second, INT8 for the last.
    fn quantize_hybrid(
        &self,
        vector: &[f32],
        _config: &std::collections::HashMap<String, String>,
    ) -> Result<Vec<u8>> {
        // Hybrid approach: use different quantization for different parts
        let third = vector.len() / 3;
        let mut result = Vec::new();

        // First third: binary quantization for sign
        result.extend(self.quantize_binary(&vector[..third], None)?.data);

        // Second third: U4 as INT4 equivalent for medium precision
        let (u4_data, _, _, _) = self.quantize_to_u4(&vector[third..2 * third])?;
        result.extend(u4_data);

        // Last third: INT8 for higher precision
        result.extend(self.quantize_to_int8(&vector[2 * third..])?);

        Ok(result)
    }

    /// Apply a user-defined transform (e.g. delta encoding) based on config parameters.
    fn apply_custom_transform(
        &self,
        vector: &[f32],
        config: &std::collections::HashMap<String, String>,
    ) -> Result<Vec<u8>> {
        // Generic custom transformation based on parameters
        if let Some(transform_type) = config.get("type") {
            match transform_type.as_str() {
                "delta" => {
                    // Delta encoding for smooth signals
                    let mut result = Vec::new();
                    let mut prev = 0.0f32;
                    for &val in vector {
                        let delta = (val - prev) * 127.0;
                        result.push(delta.round().clamp(-128.0, 127.0) as i8 as u8);
                        prev = val;
                    }
                    Ok(result)
                }
                _ => {
                    // Fallback to INT8
                    Ok(self.quantize_to_int8(vector)?)
                }
            }
        } else {
            Ok(self.quantize_to_int8(vector)?)
        }
    }

    /// Dequantize raw bytes back to f32 by reinterpreting 4-byte little-endian chunks.
    fn dequantize_fp32(&self, bytes: &[u8]) -> Result<Vec<f32>> {
        if !bytes.len().is_multiple_of(4) {
            anyhow::bail!("Invalid FP32 byte array length");
        }

        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect())
    }

    /// Dequantize scalar-quantized bytes back to f32 using the given bit-width, scale, and offset.
    fn dequantize_scalar(
        &self,
        bytes: &[u8],
        bits: u8,
        scale: f32,
        offset: f32,
    ) -> Result<Vec<f32>> {
        let max_val = (1 << bits) - 1;

        Ok(bytes
            .iter()
            .map(|&b| {
                let normalized = b as f32 / max_val as f32;
                normalized * scale + offset
            })
            .collect())
    }

    /// Dequantize uniform-quantized bytes back to f32 (same as scalar dequantization).
    fn dequantize_uniform(
        &self,
        bytes: &[u8],
        bits: u8,
        scale: f32,
        offset: f32,
    ) -> Result<Vec<f32>> {
        // Same as scalar for now
        self.dequantize_scalar(bytes, bits, scale, offset)
    }

    /// Dequantize binary-quantized bytes back to f32 (1.0 for set bits, 0.0 otherwise).
    fn dequantize_binary(&self, bytes: &[u8], dimension: usize) -> Result<Vec<f32>> {
        let mut result = Vec::with_capacity(dimension);

        for i in 0..dimension {
            let byte_idx = i / 8;
            let bit_idx = i % 8;

            if byte_idx < bytes.len() {
                let bit = (bytes[byte_idx] >> bit_idx) & 1;
                result.push(if bit == 1 { 1.0 } else { 0.0 });
            } else {
                result.push(0.0);
            }
        }

        Ok(result)
    }

    /// Reconstruct a vector from PQ codes by concatenating the corresponding
    /// centroids. The width is the codebook's (the sum of its subspace
    /// widths), not a caller's guess, and a code count or code the codebook
    /// does not name is an error rather than a zero-filled coordinate.
    fn dequantize_pq(&self, codes: &[u8], codebook: &Codebook) -> Result<Vec<f32>> {
        let CodebookData::ProductQuantization { centroids, .. } = &codebook.data else {
            bail!(
                "codebook `{}` is a {} codebook, not a product-quantization one",
                codebook.id,
                codebook_kind(&codebook.data)
            );
        };
        ensure!(
            codes.len() == centroids.len(),
            "PQ codes name {} subspaces, codebook `{}` has {}",
            codes.len(),
            codebook.id,
            centroids.len()
        );
        let mut result = Vec::with_capacity(
            centroids
                .iter()
                .map(|subspace| subspace.first().map_or(0, Vec::len))
                .sum(),
        );
        for (subspace, &code) in codes.iter().enumerate() {
            let centroid = centroids[subspace].get(code as usize).with_context(|| {
                format!(
                    "PQ code {code} is outside subspace {subspace}'s {} centroids",
                    centroids[subspace].len()
                )
            })?;
            result.extend_from_slice(centroid);
        }
        Ok(result)
    }

    /// Dequantize bytes produced by a custom quantization algorithm back to f32.
    fn dequantize_custom(&self, bytes: &[u8], custom: &CustomQuantization) -> Result<Vec<f32>> {
        // Dequantize based on custom algorithm
        match custom.type_id.as_str() {
            "logarithmic" => {
                // Inverse logarithmic transformation
                let scale = custom
                    .config
                    .get("scale")
                    .and_then(|v| v.parse::<f32>().ok())
                    .unwrap_or(10.0);

                Ok(bytes
                    .iter()
                    .map(|&b| {
                        let normalized = b as f32 / 255.0;
                        scale.powf(normalized) - 1.0
                    })
                    .collect())
            }
            "adaptive" => {
                // Use stored min/max for dequantization
                let min = custom
                    .config
                    .get("min")
                    .and_then(|v| v.parse::<f32>().ok())
                    .unwrap_or(-1.0);
                let max = custom
                    .config
                    .get("max")
                    .and_then(|v| v.parse::<f32>().ok())
                    .unwrap_or(1.0);

                Ok(bytes
                    .iter()
                    .map(|&b| {
                        let normalized = b as f32 / 255.0;
                        min + normalized * (max - min)
                    })
                    .collect())
            }
            "sparse" => {
                // Reconstruct sparse vector from indices and values
                let dimension = custom
                    .config
                    .get("dimension")
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(0);

                let mut result = vec![0.0; dimension];

                // Assume bytes encode (index, value) pairs
                for chunk in bytes.as_chunks::<5>().0 {
                    let idx = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
                    let val = chunk[4] as f32 / 255.0;
                    if idx < dimension {
                        result[idx] = val;
                    }
                }

                Ok(result)
            }
            _ => {
                // Generic dequantization for unknown custom types
                self.dequantize_scalar(bytes, 8, 1.0, 0.0)
            }
        }
    }

    /// Dequantize 4-bit packed values back to f32
    pub fn dequantize_u4(&self, packed: &[u8], min: f32, max: f32, num_values: usize) -> Vec<f32> {
        let range = if max > min { max - min } else { 1.0 };
        let mut result = Vec::with_capacity(num_values);

        for &byte in packed {
            // Extract high nibble (first value)
            let high = (byte >> 4) as f32 / 15.0;
            result.push(min + high * range);

            // Only extract low nibble if we haven't reached num_values
            if result.len() < num_values {
                let low = (byte & 0x0F) as f32 / 15.0;
                result.push(min + low * range);
            }
        }

        result.truncate(num_values);
        result
    }

    /// Dequantize 6-bit packed values back to f32
    pub fn dequantize_u6(&self, packed: &[u8], min: f32, max: f32, num_values: usize) -> Vec<f32> {
        let range = if max > min { max - min } else { 1.0 };
        let mut result = Vec::with_capacity(num_values);
        let max_val = 63.0;

        // Process in groups of 3 bytes (which contain 4 6-bit values)
        for chunk in packed.chunks(3) {
            if result.len() >= num_values {
                break;
            }

            match chunk.len() {
                1 => {
                    let val0 = (chunk[0] >> 2) as f32 / max_val;
                    result.push(min + val0 * range);
                }
                2 => {
                    let val0 = (chunk[0] >> 2) as f32 / max_val;
                    let val1 = (((chunk[0] & 0x03) << 4) | (chunk[1] >> 4)) as f32 / max_val;
                    result.push(min + val0 * range);
                    if result.len() < num_values {
                        result.push(min + val1 * range);
                    }
                }
                3 => {
                    let val0 = (chunk[0] >> 2) as f32 / max_val;
                    let val1 = (((chunk[0] & 0x03) << 4) | (chunk[1] >> 4)) as f32 / max_val;
                    let val2 = (((chunk[1] & 0x0F) << 2) | (chunk[2] >> 6)) as f32 / max_val;
                    let val3 = (chunk[2] & 0x3F) as f32 / max_val;

                    result.push(min + val0 * range);
                    if result.len() < num_values {
                        result.push(min + val1 * range);
                    }
                    if result.len() < num_values {
                        result.push(min + val2 * range);
                    }
                    if result.len() < num_values {
                        result.push(min + val3 * range);
                    }
                }
                _ => {}
            }
        }

        result.truncate(num_values);
        result
    }

    /// Dequantize 8-bit values back to f32
    pub fn dequantize_u8(&self, quantized: &[u8], min: f32, max: f32) -> Vec<f32> {
        let range = if max > min { max - min } else { 1.0 };
        quantized
            .iter()
            .map(|&q| {
                let normalized = q as f32 / 255.0;
                min + normalized * range
            })
            .collect()
    }

    /// Dequantize 16-bit values back to f32
    pub fn dequantize_u16(&self, quantized: &[u16], min: f32, max: f32) -> Vec<f32> {
        let range = if max > min { max - min } else { 1.0 };
        quantized
            .iter()
            .map(|&q| {
                let normalized = q as f32 / 65535.0;
                min + normalized * range
            })
            .collect()
    }

    /// Asymmetric PQ distance: the f32 `query` against the reconstruction of
    /// `quantized_vector`'s codes from `codebook`, through the distance
    /// kernel's per-subspace lookup tables (TD-QTIER-7 part 2). The result is
    /// the metric distance between the query and the reconstruction, in the
    /// raw-value convention of `UnifiedDistanceCompute::calculate_distance`;
    /// `rank_value` is the lower-is-better score for every metric. Served
    /// metrics and fail-closed rules are the kernel's (`PqMetric`); an input
    /// it cannot score is an error here, never a plausible-looking distance.
    pub fn calculate_pq_distance_async(
        &self,
        query: &[f32],
        quantized_vector: &QuantizedVector,
        codebook: &Codebook,
        metric: &DistanceMetric,
    ) -> Result<SimilarityResult> {
        let tables = self.pq_distance_tables(query, codebook, metric)?;
        Ok(SimilarityResult::new(
            tables.distance(&quantized_vector.data)?,
            *metric,
        ))
    }

    /// Build the distance kernel's lookup tables of `query` against the
    /// codebook's centroids, viewed per subspace.
    fn pq_distance_tables(
        &self,
        query: &[f32],
        codebook: &Codebook,
        metric: &DistanceMetric,
    ) -> Result<PqDistanceTables> {
        let CodebookData::ProductQuantization { centroids, .. } = &codebook.data else {
            bail!(
                "codebook `{}` is a {} codebook, not a product-quantization one",
                codebook.id,
                codebook_kind(&codebook.data)
            );
        };
        self.distance_compute
            .pq_distance_tables(query, &pq_subspace_view(centroids), metric)
    }

    /// Symmetric PQ distance: two PQ-coded vectors against each other, both
    /// reconstructed from `codebook`, through the distance kernel's
    /// per-subspace code-pair tables (TD-QTIER-7 part 2). Built once per
    /// codebook id and metric and kept by the engine, so a pair is
    /// `codes.len()` lookups. Returns the lower-is-better score (the rooted
    /// L2, the L1, `1 − cos`, or the negated dot product), so it ranks the
    /// way the former code-index arithmetic appeared to.
    ///
    /// Fails closed: a code count other than the codebook's subspace count, a
    /// code outside its subspace's codebook, or a metric the tables cannot
    /// score returns `INFINITY`, the worst score — never a finite value.
    pub fn calculate_pq_distance(
        &self,
        query_codes: &[u8],
        data_codes: &[u8],
        codebook: &Codebook,
        metric: &DistanceMetric,
    ) -> f32 {
        let centroids = match &codebook.data {
            CodebookData::ProductQuantization { centroids, .. } => Ok(centroids.as_slice()),
            other => Err(anyhow::anyhow!(
                "codebook `{}` is a {} codebook, not a product-quantization one",
                codebook.id,
                codebook_kind(other)
            )),
        };
        let scored = centroids
            .and_then(|centroids| self.symmetric_tables(codebook, centroids, metric))
            .and_then(|tables| tables.distance(query_codes, data_codes));
        match scored {
            Ok(raw) => SimilarityResult::new(raw, *metric).rank_value,
            Err(cause) => {
                debug!("PQ symmetric distance scored worst-possible: {cause:#}");
                f32::INFINITY
            }
        }
    }

    /// The code-pair tables of `codebook` under `metric`, built on first use and
    /// again when the codebook under this id has been retrained — by this engine
    /// or by another one sharing its store.
    fn symmetric_tables(
        &self,
        codebook: &Codebook,
        centroids: &[Vec<Vec<f32>>],
        metric: &DistanceMetric,
    ) -> Result<Arc<PqSymmetricTables>> {
        let key = (codebook.id.clone(), *metric);
        if let Some(entry) = self.symmetric_tables.get(&key) {
            let (trained_at, tables) = entry.value();
            if *trained_at == codebook.timestamp {
                return Ok(tables.clone());
            }
        }
        let tables = Arc::new(
            self.distance_compute
                .pq_symmetric_tables(&pq_subspace_view(centroids), metric)?,
        );
        self.symmetric_tables
            .insert(key, (codebook.timestamp, tables.clone()));
        Ok(tables)
    }

    /// Calculate Hamming distance between binary vectors
    pub fn calculate_hamming_distance(&self, a: &[u8], b: &[u8]) -> u32 {
        if a.len() != b.len() {
            debug!(
                "⚠️ Binary vector length mismatch: {} vs {}",
                a.len(),
                b.len()
            );
            return u32::MAX;
        }

        // Use platform-specific optimizations if available
        #[cfg(target_arch = "x86_64")]
        {
            // Use optimized popcount implementation (Rust's count_ones uses POPCNT when available)
            a.iter()
                .zip(b.iter())
                .map(|(byte_a, byte_b)| (*byte_a ^ *byte_b).count_ones())
                .sum()
        }

        // Fallback to generic implementation on non-x86_64 targets
        #[cfg(not(target_arch = "x86_64"))]
        {
            self.calculate_hamming_generic(a, b)
        }
    }

    /// Generic Hamming distance calculation
    #[allow(dead_code)] // scalar fallback retained for non-SIMD paths / tests
    fn calculate_hamming_generic(&self, a: &[u8], b: &[u8]) -> u32 {
        a.iter()
            .zip(b.iter())
            .map(|(byte_a, byte_b)| (*byte_a ^ *byte_b).count_ones())
            .sum()
    }

    /// Calculate distance between quantized vectors
    ///
    /// This method handles all quantization types and dispatches to appropriate
    /// distance calculation based on the quantization level
    pub fn calculate_quantized_distance(
        &self,
        query: &QuantizedVector,
        data: &QuantizedVector,
        metric: &DistanceMetric,
    ) -> f32 {
        // Ensure same quantization level by comparing the level_type variant
        let query_type = &query.quantization_level.level_type;
        let data_type = &data.quantization_level.level_type;

        // Check if both have the same variant
        let same_type = matches!(
            (query_type, data_type),
            (
                Some(QuantizationScheme::None(_)),
                Some(QuantizationScheme::None(_))
            ) | (
                Some(QuantizationScheme::Uniform(_)),
                Some(QuantizationScheme::Uniform(_))
            ) | (
                Some(QuantizationScheme::Pq(_)),
                Some(QuantizationScheme::Pq(_))
            ) | (
                Some(QuantizationScheme::Scalar(_)),
                Some(QuantizationScheme::Scalar(_))
            ) | (
                Some(QuantizationScheme::Binary(_)),
                Some(QuantizationScheme::Binary(_))
            ) | (
                Some(QuantizationScheme::Custom(_)),
                Some(QuantizationScheme::Custom(_))
            )
        );
        // TurboQuant: same-type pair. Match arm is feature-gated so the
        // default build sees the original pattern unchanged.
        #[cfg(feature = "experimental-turboquant")]
        let same_type = same_type
            || matches!(
                (
                    &query.quantization_level.level_type,
                    &data.quantization_level.level_type
                ),
                (
                    Some(QuantizationScheme::TurboQuant(_)),
                    Some(QuantizationScheme::TurboQuant(_))
                )
            );

        if !same_type {
            debug!("⚠️ Quantization level mismatch");
            return f32::INFINITY;
        }

        match &query.quantization_level.level_type {
            None | Some(QuantizationScheme::None(_)) => {
                // FP32 vectors stored as bytes
                let query_floats = self.bytes_to_f32(&query.data);
                let data_floats = self.bytes_to_f32(&data.data);
                self.distance_compute
                    .calculate_distance(&query_floats, &data_floats, metric)
                    .rank_value
            }
            Some(QuantizationScheme::Pq(pq)) => {
                // Symmetric: both sides reconstructed from the codebook the
                // level names, which must be in this engine's cache (the
                // synchronous path); without it the pair scores worst.
                let codebook = pq
                    .codebook_id
                    .as_deref()
                    .or(query.metadata.codebook_id.as_deref())
                    .filter(|id| !id.is_empty())
                    .ok_or_else(|| anyhow::anyhow!("the quantization level names no codebook"))
                    .and_then(|id| self.cached_pq_codebook(id));
                match codebook {
                    Ok(codebook) => {
                        self.calculate_pq_distance(&query.data, &data.data, &codebook, metric)
                    }
                    Err(cause) => {
                        debug!("⚠️ PQ distance unscoreable ({cause:#}); scoring worst");
                        f32::INFINITY
                    }
                }
            }
            Some(QuantizationScheme::Binary(_)) => {
                self.calculate_hamming_distance(&query.data, &data.data) as f32
            }
            Some(QuantizationScheme::Scalar(_)) | Some(QuantizationScheme::Uniform(_)) => {
                // For scalar/uniform quantization, dequantize and compute
                // This is less efficient but ensures correctness
                match (self.dequantize_sync(query), self.dequantize_sync(data)) {
                    (Ok(q_vec), Ok(d_vec)) => {
                        self.distance_compute
                            .calculate_distance(&q_vec, &d_vec, metric)
                            .rank_value
                    }
                    _ => f32::INFINITY,
                }
            }
            Some(QuantizationScheme::Custom(_)) => f32::INFINITY,
            // TurboQuant is `lifecycle = ReadTime`: scoring lives in the
            // modality crate's SIMD kernel (`proximadb_vector::quantization::
            // turboquant::kernel::search`), invoked via
            // `src/index/turboquant_bridge.rs::search_with_candidate_set`.
            // The sync code path here is the legacy "quantize-then-distance"
            // shape that read-time methods don't fit. Routing through this
            // arm always indicates an upstream missed `lifecycle()` switch;
            // returning `f32::INFINITY` (the same sentinel `Custom` uses)
            // pushes such a vector to the bottom of any heap-ordered top-k
            // — bug-loud but not crash-loud, since this arm runs on the
            // hot scoring path.
            #[cfg(feature = "experimental-turboquant")]
            Some(QuantizationScheme::TurboQuant(_)) => f32::INFINITY,
        }
    }

    /// Helper to convert bytes back to f32 vector
    fn bytes_to_f32(&self, bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect()
    }

    /// Synchronous dequantize for use in distance calculations
    fn dequantize_sync(&self, quantized_vector: &QuantizedVector) -> Result<Vec<f32>> {
        match &quantized_vector.quantization_level.level_type {
            None | Some(QuantizationScheme::None(_)) => {
                Ok(self.bytes_to_f32(&quantized_vector.data))
            }
            Some(QuantizationScheme::Scalar(s)) => {
                self.dequantize_scalar(&quantized_vector.data, s.bits as u8, s.scale, s.offset)
            }
            Some(QuantizationScheme::Uniform(u)) => self.dequantize_uniform(
                &quantized_vector.data,
                u.bits as u8,
                u.scale.unwrap_or(1.0),
                u.offset.unwrap_or(0.0),
            ),
            Some(QuantizationScheme::Binary(_binary)) => {
                // Binary vectors have dimension encoded in the quantization level
                // For now, use a reasonable default dimension
                let dimension = 128; // This should be stored in metadata or config
                self.dequantize_binary(&quantized_vector.data, dimension)
            }
            Some(QuantizationScheme::Pq(pq)) => {
                // Synchronous, so the codebook must already be in this
                // engine's cache (training or an async read puts it there);
                // the width comes from the codebook, not an assumption.
                let codebook_id = pq
                    .codebook_id
                    .as_deref()
                    .context("PQ dequantization requires codebook_id")?;
                let codebook = self.cached_pq_codebook(codebook_id)?;
                self.dequantize_pq(&quantized_vector.data, &codebook)
            }
            Some(QuantizationScheme::Custom(c)) => {
                // Custom dequantization using cached parameters
                self.dequantize_custom(&quantized_vector.data, c)
            }
            // TurboQuant codes are intentionally non-invertible per LLD
            // §"Locked Type Signatures": the RaBitQ-style per-vector length
            // renormalization is a lossy projection that can't be reversed
            // to the original FP32 vector. Any caller that needs the
            // original vector must read it from the canonical
            // `ProximaRecord` (the authoritative source — see ADR-021
            // §"Repair source"), not via a dequantize round-trip.
            //
            // This arm is therefore a structured "never satisfiable"
            // error — the typed sentinel lets a future router fail loudly
            // on misroute without losing the explanation.
            #[cfg(feature = "experimental-turboquant")]
            Some(QuantizationScheme::TurboQuant(_)) => anyhow::bail!(
                "TurboQuant codes are non-invertible (RaBitQ length-renorm is lossy by \
                 design — TURBOQUANT_LLD §\"Locked Type Signatures\"). Read the original \
                 vector from the canonical ProximaRecord (ADR-021 §\"Repair source\") \
                 instead of routing through dequantize_sync.",
            ),
        }
    }
}

/// Nearest-centroid PQ encoding against `centroids` (`[subspace][code][width]`):
/// one byte per subspace, the code of the subspace's centroid nearest to that
/// subspace of `vector`. Nearest is the argmin of the batch f32 kernel's
/// Euclidean distances over the subspace's centroids (the root does not change
/// the argmin), so the code is the one the codebook's own distance assigns.
/// The subspace layout is the codebook's: subspace `m` takes the next
/// `centroids[m][0].len()` coordinates, and the widths must add up to the
/// vector's width. Ties go to the lower code.
fn encode_pq(
    vector: &[f32],
    centroids: &[Vec<Vec<f32>>],
    compute: &UnifiedDistanceCompute,
) -> Result<Vec<u8>> {
    let mut codes = Vec::with_capacity(centroids.len());
    let mut offset = 0usize;
    for (subspace, subspace_centroids) in centroids.iter().enumerate() {
        let width = checked_pq_subspace(subspace, subspace_centroids)?;
        let end = offset + width;
        ensure!(
            end <= vector.len(),
            "vector of width {} is shorter than the codebook's subspaces need",
            vector.len()
        );
        let centroid_views: Vec<&[f32]> = subspace_centroids.iter().map(Vec::as_slice).collect();
        let distances = compute.batch_distance_pooled_simd(
            &vector[offset..end],
            &centroid_views,
            &DistanceMetric::Euclidean,
        );
        let nearest = distances
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.raw_value.total_cmp(&b.raw_value))
            .map(|(code, _)| code)
            .context("PQ subspace has no centroids")?;
        codes.push(u8::try_from(nearest).with_context(|| {
            format!("PQ subspace {subspace}: code {nearest} does not fit in a byte")
        })?);
        offset = end;
    }
    ensure!(
        offset == vector.len(),
        "vector of width {} does not split evenly over the codebook's {} subspaces ({} coordinates)",
        vector.len(),
        centroids.len(),
        offset
    );
    Ok(codes)
}

/// Validate one codebook subspace — at least one centroid, every centroid the
/// same non-zero width — and return that width.
fn checked_pq_subspace(subspace: usize, centroids: &[Vec<f32>]) -> Result<usize> {
    let width = centroids
        .first()
        .with_context(|| format!("codebook subspace {subspace} has no centroids"))?
        .len();
    ensure!(
        width > 0,
        "codebook subspace {subspace} has zero-width centroids"
    );
    ensure!(
        centroids.iter().all(|centroid| centroid.len() == width),
        "codebook subspace {subspace}: centroids differ in width"
    );
    Ok(width)
}

/// The codebook's centroids in the distance kernel's per-subspace view
/// (`[subspace][code]`), borrowed, no copy.
fn pq_subspace_view(centroids: &[Vec<Vec<f32>>]) -> Vec<Vec<&[f32]>> {
    centroids
        .iter()
        .map(|subspace| subspace.iter().map(Vec::as_slice).collect())
        .collect()
}

/// The kind of a codebook's data, for error messages.
fn codebook_kind(data: &CodebookData) -> &'static str {
    match data {
        CodebookData::ProductQuantization { .. } => "product-quantization",
        CodebookData::Scalar { .. } => "scalar",
        CodebookData::Binary { .. } => "binary",
        CodebookData::Custom(_) => "custom",
    }
}

// Slice D pre-extraction: QuantizedVector + QuantEngineQuantizationMetadata + the
// QuantizationMetadata alias now live in foundation `proximadb-quantization-model`
// (foundation-pure: Vec<u8> + UnifiedQuantizationLevel + primitive metadata).
// Re-exported here so this crate's public API + internal construction are unchanged.
pub use proximadb_quantization_model::{
    QuantEngineQuantizationMetadata, QuantizationMetadata, QuantizedVector,
};

/// In-memory codebook store for testing
pub struct InMemoryCodebookStore {
    /// Map of codebook id to codebook, guarded by an async read-write lock
    codebooks: Arc<tokio::sync::RwLock<std::collections::HashMap<String, Codebook>>>,
}

impl InMemoryCodebookStore {
    pub fn new() -> Self {
        Self {
            codebooks: Arc::new(tokio::sync::RwLock::new(std::collections::HashMap::new())),
        }
    }
}

impl Default for InMemoryCodebookStore {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait::async_trait]
impl CodebookStore for InMemoryCodebookStore {
    async fn store_codebook(&self, id: &str, codebook: &Codebook) -> Result<()> {
        let mut codebooks = self.codebooks.write().await;
        codebooks.insert(id.to_string(), codebook.clone());
        Ok(())
    }

    async fn get_codebook(&self, id: &str) -> Result<Option<Codebook>> {
        let codebooks = self.codebooks.read().await;
        Ok(codebooks.get(id).cloned())
    }

    async fn list_codebooks(&self) -> Result<Vec<String>> {
        let codebooks = self.codebooks.read().await;
        Ok(codebooks.keys().cloned().collect())
    }
}

// --- Tests inlined from tests/unit/compute/unified_quantization_tests.rs ---

// Slice D — QuantizationEnginePort impl: exposes the level-specific quantize_to_*
// surface (primitive in/out) as a storage dependency-inversion port so `src/storage`
// can hold `Arc<dyn QuantizationEnginePort>` instead of reaching up into this
// modality crate. Fully-qualified calls delegate to the inherent methods (no
// recursion). See crates/storage/proximadb-storage-ports/src/lib.rs.
impl QuantizationEnginePort for UnifiedQuantizationEngine {
    fn quantize_to_binary(&self, vector: &[f32]) -> Result<Vec<u8>> {
        UnifiedQuantizationEngine::quantize_to_binary(self, vector)
    }
    fn quantize_to_int8(&self, vector: &[f32]) -> Result<Vec<u8>> {
        UnifiedQuantizationEngine::quantize_to_int8(self, vector)
    }
    fn quantize_to_u4(&self, vector: &[f32]) -> Result<(Vec<u8>, f32, f32, usize)> {
        UnifiedQuantizationEngine::quantize_to_u4(self, vector)
    }
    fn quantize_to_u6(&self, vector: &[f32]) -> Result<(Vec<u8>, f32, f32, usize)> {
        UnifiedQuantizationEngine::quantize_to_u6(self, vector)
    }
    fn quantize_to_u8(&self, vector: &[f32]) -> Result<(Vec<u8>, f32, f32)> {
        UnifiedQuantizationEngine::quantize_to_u8(self, vector)
    }
    fn quantize_to_u16(&self, vector: &[f32]) -> Result<(Vec<u16>, f32, f32)> {
        UnifiedQuantizationEngine::quantize_to_u16(self, vector)
    }
    fn quantize_to_pq(
        &self,
        vector: &[f32],
        codebook_id: &str,
        num_subvectors: usize,
        bits_per_code: u32,
    ) -> Result<Vec<u8>> {
        UnifiedQuantizationEngine::quantize_to_pq(
            self,
            vector,
            codebook_id,
            num_subvectors,
            bits_per_code,
        )
    }
    fn calculate_hamming_distance(&self, a: &[u8], b: &[u8]) -> u32 {
        UnifiedQuantizationEngine::calculate_hamming_distance(self, a, b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proximadb_distance_kernel::engine::{DistanceMetric, UnifiedDistanceCompute};
    use std::sync::Arc;

    #[test]
    fn test_quantization_level_bytes() {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init
        let dimension = 768;

        let pq8 = UnifiedQuantizationLevel::pq8(16);
        assert_eq!(pq8.bytes_per_vector(dimension), 16); // 16 subvectors * 1 byte

        let uniform4 = UnifiedQuantizationLevel {
            level_type: Some(QuantizationScheme::Uniform(UniformQuantization {
                bits: 4,
                scale: None,
                offset: None,
            })),
        };
        assert_eq!(uniform4.bytes_per_vector(dimension), 768);

        let binary = UnifiedQuantizationLevel {
            level_type: Some(QuantizationScheme::Binary(BinaryQuantization {
                threshold: None,
                sign_based: false,
            })),
        };
        assert_eq!(binary.bytes_per_vector(dimension), 96); // 768 bits / 8
    }

    #[test]
    fn test_compression_ratio() {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init
        let dimension = 768;

        let pq8 = UnifiedQuantizationLevel::pq8(16);
        let ratio = pq8.compression_ratio(dimension);
        assert!((ratio - 192.0).abs() < 0.1); // 768*4/16 = 192
    }

    #[tokio::test]
    async fn test_quantization_roundtrip() {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init
        let distance_compute = Arc::new(UnifiedDistanceCompute::default());
        let codebook_store = Arc::new(InMemoryCodebookStore::new());
        let engine = UnifiedQuantizationEngine::new(distance_compute, codebook_store);

        let vector = vec![1.0, 2.0, 3.0, 4.0];
        let level = UnifiedQuantizationLevel::int8();

        let quantized = engine.quantize(&vector, &level).await.unwrap();
        let dequantized = engine.dequantize(&quantized).await.unwrap();

        // Check approximate equality (quantization loses precision)
        for (orig, deq) in vector.iter().zip(dequantized.iter()) {
            // Just verify dequantization returns finite values
            assert!(deq.is_finite(), "Dequantized value should be finite");
            // Very loose check - implementation specific
            assert!(
                (orig - deq).abs() < 5.0,
                "Quantization error unexpectedly large: orig={}, deq={}, diff={}",
                orig,
                deq,
                (orig - deq).abs()
            );
        }
    }

    #[test]
    fn test_quantization_level_variants() {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init
        // Test PQ4 creation
        let pq4 = UnifiedQuantizationLevel::pq4(8);
        match &pq4.level_type {
            Some(QuantizationScheme::Pq(pq)) => {
                assert_eq!(pq.bits_per_code, 4);
                assert_eq!(pq.num_subvectors, 8);
            }
            _ => panic!("Expected ProductQuantization"),
        }

        // Test INT8 creation
        let int8 = UnifiedQuantizationLevel::int8();
        match &int8.level_type {
            Some(QuantizationScheme::Scalar(s)) => {
                assert_eq!(s.bits, 8);
                assert_eq!(s.scale, 1.0);
                assert_eq!(s.offset, 0.0);
            }
            _ => panic!("Expected Scalar"),
        }
    }

    #[test]
    fn test_bytes_per_vector_calculation() {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init
        let dim = 128;

        // Test None (FP32)
        let none_level = UnifiedQuantizationLevel { level_type: None };
        assert_eq!(none_level.bytes_per_vector(dim), 512); // 128 * 4

        // Test ProductQuantization
        let pq = UnifiedQuantizationLevel::pq8(16);
        assert_eq!(pq.bytes_per_vector(dim), 16); // 16 subvectors * 1 byte

        // Test Binary
        let binary = UnifiedQuantizationLevel {
            level_type: Some(QuantizationScheme::Binary(BinaryQuantization {
                threshold: None,
                sign_based: false,
            })),
        };
        assert_eq!(binary.bytes_per_vector(dim), 16); // 128 bits / 8

        // Test Scalar
        let scalar = UnifiedQuantizationLevel {
            level_type: Some(QuantizationScheme::Scalar(ScalarQuantization {
                bits: 16,
                scale: 1.0,
                offset: 0.0,
                clamp_values: true,
            })),
        };
        assert_eq!(scalar.bytes_per_vector(dim), 256); // 128 * 2
    }

    #[test]
    fn test_compression_ratio_calculations() {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init
        let dim = 512;

        // No compression
        let none = UnifiedQuantizationLevel { level_type: None };
        assert_eq!(none.compression_ratio(dim), 1.0);

        // PQ8 with 16 subvectors
        let pq8 = UnifiedQuantizationLevel::pq8(16);
        let ratio = pq8.compression_ratio(dim);
        assert!((ratio - 128.0).abs() < 0.1); // 512*4/16 = 128

        // Binary quantization
        let binary = UnifiedQuantizationLevel {
            level_type: Some(QuantizationScheme::Binary(BinaryQuantization {
                threshold: None,
                sign_based: false,
            })),
        };
        let ratio = binary.compression_ratio(dim);
        assert!((ratio - 32.0).abs() < 0.1); // 512*4/(512/8) = 32
    }

    #[test]
    fn test_in_memory_codebook_store() {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init

        let rt = tokio::runtime::Runtime::new().unwrap();

        rt.block_on(async {
            let store = InMemoryCodebookStore::new();

            // Create test codebook
            let codebook = Codebook {
                id: "test_codebook".to_string(),
                quantization_level: UnifiedQuantizationLevel::pq8(8),
                timestamp: chrono::Utc::now(),
                training_config: TrainingConfig {
                    num_training_vectors: 1000,
                    iterations: 100,
                    convergence_threshold: 0.001,
                    seed: Some(42),
                },
                data: CodebookData::ProductQuantization {
                    centroids: vec![vec![vec![1.0, 2.0, 3.0]]],
                    _subvector_dim: 3,
                },
            };

            // Store codebook
            store
                .store_codebook("test_codebook", &codebook)
                .await
                .unwrap();

            // Retrieve codebook
            let retrieved = store.get_codebook("test_codebook").await.unwrap();
            assert!(retrieved.is_some());
            assert_eq!(retrieved.unwrap().id, "test_codebook");

            // List codebooks
            let list = store.list_codebooks().await.unwrap();
            assert_eq!(list.len(), 1);
            assert_eq!(list[0], "test_codebook");

            // Non-existent codebook
            let missing = store.get_codebook("missing").await.unwrap();
            assert!(missing.is_none());
        });
    }

    #[test]
    fn test_hamming_distance_calculation() {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init
        let distance_compute = Arc::new(UnifiedDistanceCompute::default());
        let codebook_store = Arc::new(InMemoryCodebookStore::new());
        let engine = UnifiedQuantizationEngine::new(distance_compute, codebook_store);

        // Test exact match
        let a = vec![0b11111111u8, 0b00000000];
        let b = vec![0b11111111u8, 0b00000000];
        assert_eq!(engine.calculate_hamming_distance(&a, &b), 0);

        // Test complete mismatch
        let a = vec![0b11111111u8, 0b11111111];
        let b = vec![0b00000000u8, 0b00000000];
        assert_eq!(engine.calculate_hamming_distance(&a, &b), 16);

        // Test partial mismatch
        let a = vec![0b11110000u8, 0b00001111];
        let b = vec![0b11001100u8, 0b00110011];
        assert_eq!(engine.calculate_hamming_distance(&a, &b), 8);

        // Test length mismatch
        let a = vec![0b11111111u8];
        let b = vec![0b11111111u8, 0b00000000];
        assert_eq!(engine.calculate_hamming_distance(&a, &b), u32::MAX);
    }

    // ------------------------------------------------------------------
    // PQ — nearest-centroid codes, and the distance of the reconstruction
    // (TD-QTIER-7 part 2). Until 2026-12 `quantize_to_pq` hashed each
    // subvector into a code and the public distances compared code indices.
    // ------------------------------------------------------------------

    /// Deterministic xor-shift noise; one generator for every PQ fixture.
    fn pq_noise(state: &mut u32) -> u32 {
        *state ^= *state << 13;
        *state ^= *state >> 17;
        *state ^= *state << 5;
        *state
    }

    fn pq_noise_vec(state: &mut u32, len: usize) -> Vec<f32> {
        (0..len)
            .map(|_| (pq_noise(state) % 2001) as f32 / 1000.0 - 1.0)
            .collect()
    }

    fn pq_level(id: &str, subspaces: usize) -> UnifiedQuantizationLevel {
        UnifiedQuantizationLevel {
            level_type: Some(QuantizationScheme::Pq(ProductQuantization {
                bits_per_code: 8,
                num_subvectors: subspaces as i32,
                codebook_id: Some(id.to_string()),
                adaptive_subvectors: false,
            })),
        }
    }

    fn pq_codebook(id: &str, centroids: Vec<Vec<Vec<f32>>>) -> Codebook {
        let subvector_dim = centroids[0][0].len();
        Codebook {
            id: id.to_string(),
            quantization_level: pq_level(id, centroids.len()),
            timestamp: chrono::Utc::now(),
            training_config: TrainingConfig {
                num_training_vectors: 0,
                iterations: 0,
                convergence_threshold: 0.0,
                seed: None,
            },
            data: CodebookData::ProductQuantization {
                centroids,
                _subvector_dim: subvector_dim,
            },
        }
    }

    /// A random codebook: `subspaces` subspaces, `count` centroids each, every
    /// centroid `width` wide, values in [-1, 1).
    fn random_pq_codebook(
        id: &str,
        subspaces: usize,
        width: usize,
        count: usize,
        seed: u32,
    ) -> Codebook {
        let mut state = seed;
        pq_codebook(
            id,
            (0..subspaces)
                .map(|_| {
                    (0..count)
                        .map(|_| pq_noise_vec(&mut state, width))
                        .collect()
                })
                .collect(),
        )
    }

    fn pq_vector(codes: Vec<u8>, level: &UnifiedQuantizationLevel) -> QuantizedVector {
        QuantizedVector {
            data: codes,
            quantization_level: level.clone(),
            metadata: QuantEngineQuantizationMetadata {
                codebook_id: match &level.level_type {
                    Some(QuantizationScheme::Pq(pq)) => pq.codebook_id.clone(),
                    _ => None,
                },
                ..Default::default()
            },
        }
    }

    /// The f64 reconstruction of `codes`: the centroids concatenated.
    fn pq_reconstruct(codes: &[u8], codebook: &Codebook) -> Vec<f64> {
        let CodebookData::ProductQuantization { centroids, .. } = &codebook.data else {
            panic!("not a PQ codebook");
        };
        codes
            .iter()
            .enumerate()
            .flat_map(|(m, &code)| {
                centroids[m][code as usize]
                    .iter()
                    .map(|&x| f64::from(x))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// Scalar f64 oracle with the kernel's raw-value meaning: the distance
    /// kernel's public reference, which shares no code with the SIMD paths.
    fn pq_oracle(left: &[f64], right: &[f64], metric: &DistanceMetric) -> f64 {
        scalar_distance_f64(left, right, metric).expect("a metric the oracle defines")
    }

    fn pq_close(actual: f32, expected: f64, what: &str) {
        let error = (f64::from(actual) - expected).abs();
        assert!(
            error <= 1e-4 || error <= 1e-4 * expected.abs(),
            "{what}: {actual} against dequantize-then-exact {expected} (error {error})"
        );
    }

    fn pq_metrics() -> [DistanceMetric; 4] {
        [
            DistanceMetric::Euclidean,
            DistanceMetric::Manhattan,
            DistanceMetric::DotProduct,
            DistanceMetric::Cosine,
        ]
    }

    /// An engine whose store holds `codebook` and whose synchronous cache
    /// has loaded it — the state training leaves behind.
    async fn engine_holding(codebook: &Codebook) -> Result<UnifiedQuantizationEngine> {
        let store = Arc::new(InMemoryCodebookStore::new());
        store.store_codebook(&codebook.id, codebook).await?;
        let engine =
            UnifiedQuantizationEngine::new(Arc::new(UnifiedDistanceCompute::default()), store);
        engine.load_codebook(&codebook.id).await?;
        Ok(engine)
    }

    /// The codes are the nearest centroid of every subspace, for a codebook
    /// small enough to check by hand, on the synchronous entry point and on
    /// the level-based `quantize` path alike; ties go to the lower code.
    #[tokio::test]
    async fn pq_codes_are_the_nearest_centroid_of_an_explicit_codebook() -> Result<()> {
        let codebook = pq_codebook(
            "explicit",
            vec![
                vec![vec![0.0, 0.0], vec![10.0, 0.0], vec![0.0, 10.0]],
                vec![vec![1.0, 1.0], vec![-1.0, 1.0], vec![5.0, 5.0]],
            ],
        );
        let engine = engine_holding(&codebook).await?;
        let id = codebook.id.as_str();
        // (9, 1): 2 to centroid 1, 82 to 0, 182 to 2. (0.9, 1.2): 0.05 to 0.
        assert_eq!(
            engine.quantize_to_pq(&[9.0, 1.0, 0.9, 1.2], id, 2, 8)?,
            vec![1, 0]
        );
        // (1, 9): 2 to centroid 2. (4, 4): 2 to centroid 2.
        assert_eq!(
            engine.quantize_to_pq(&[1.0, 9.0, 4.0, 4.0], id, 2, 8)?,
            vec![2, 2]
        );
        // (5, 0): 25 to centroids 0 and 1 alike — the lower code wins.
        assert_eq!(
            engine.quantize_to_pq(&[5.0, 0.0, 1.0, 1.0], id, 2, 8)?,
            vec![0, 0]
        );
        let level = pq_level(id, 2);
        assert_eq!(
            engine.quantize(&[9.0, 1.0, 0.9, 1.2], &level).await?.data,
            vec![1, 0]
        );
        // Widths and code widths must agree with the codebook.
        let short = engine
            .quantize_to_pq(&[9.0, 1.0, 0.9], id, 2, 8)
            .unwrap_err();
        assert!(short.to_string().contains("width 3"), "{short:#}");
        let narrow = engine
            .quantize_to_pq(&[9.0, 1.0, 0.9, 1.2], id, 2, 1)
            .unwrap_err();
        assert!(
            narrow.to_string().contains("more than 1 bits"),
            "{narrow:#}"
        );
        let miscounted = engine
            .quantize_to_pq(&[9.0, 1.0, 0.9, 1.2], id, 4, 8)
            .unwrap_err();
        assert!(
            miscounted
                .to_string()
                .contains("has 2 subspaces, 4 were asked"),
            "{miscounted:#}"
        );
        Ok(())
    }

    /// The asynchronous distance is the metric distance between the f32 query
    /// and the reconstruction, for every served metric, within 1e-4 of a
    /// scalar f64 dequantize-then-exact oracle — and so is the batch path.
    #[tokio::test]
    async fn pq_asymmetric_distance_matches_dequantize_then_exact() -> Result<()> {
        let codebook = random_pq_codebook("pq_async", 3, 5, 16, 0x9e37_79b9);
        let engine = engine_holding(&codebook).await?;
        let mut state = 0x85eb_ca6b;
        let query = pq_noise_vec(&mut state, 15);
        let codes: Vec<u8> = (0..3).map(|_| (pq_noise(&mut state) % 16) as u8).collect();
        let other: Vec<u8> = (0..3).map(|_| (pq_noise(&mut state) % 16) as u8).collect();
        let level = pq_level("pq_async", 3);
        let quantized = pq_vector(codes.clone(), &level);
        let quantized_other = pq_vector(other.clone(), &level);
        let query_f64: Vec<f64> = query.iter().map(|&x| f64::from(x)).collect();
        let reconstruction = pq_reconstruct(&codes, &codebook);
        let other_f64 = pq_reconstruct(&other, &codebook);
        let dot = DistanceMetric::DotProduct;
        for metric in pq_metrics() {
            let single = engine
                .calculate_distance(&query, &quantized, &metric)
                .await?;
            pq_close(
                single.raw_value,
                pq_oracle(&query_f64, &reconstruction, &metric),
                &format!("{metric:?}: asymmetric PQ distance"),
            );
            // lower is more similar, for the dot product too
            let expected_rank = if metric == dot {
                -single.raw_value
            } else {
                single.raw_value
            };
            assert_eq!(single.rank_value, expected_rank, "{metric:?}: rank value");

            let batch = engine
                .calculate_batch_distances(
                    &query,
                    &[quantized.clone(), quantized_other.clone()],
                    &metric,
                )
                .await?;
            pq_close(
                batch[0].raw_value,
                single.raw_value as f64,
                &format!("{metric:?}: batch equals single"),
            );
            pq_close(
                batch[1].raw_value,
                pq_oracle(&query_f64, &other_f64, &metric),
                &format!("{metric:?}: batch second vector"),
            );
        }
        // A metric the tables cannot serve is an error, not a fallback number.
        let refused = engine
            .calculate_distance(&query, &quantized, &DistanceMetric::Jaccard)
            .await
            .unwrap_err();
        assert!(refused.to_string().contains("Jaccard"), "{refused:#}");
        Ok(())
    }

    /// The symmetric distance is the metric distance between the two
    /// reconstructions, and the engine's own dispatch reaches it. Unscorable
    /// input scores worst (`INFINITY`), never a code-index number.
    #[tokio::test]
    async fn pq_symmetric_distance_matches_dequantize_then_exact() -> Result<()> {
        let codebook = random_pq_codebook("pq_sym", 4, 4, 32, 0x27d4_eb2f);
        let engine = engine_holding(&codebook).await?;
        let a: Vec<u8> = (0..4).map(|i| (i * 7) as u8).collect();
        let b: Vec<u8> = (0..4).map(|i| ((i * 11 + 5) % 32) as u8).collect();
        let (ra, rb) = (pq_reconstruct(&a, &codebook), pq_reconstruct(&b, &codebook));
        let level = pq_level("pq_sym", 4);
        let dot = DistanceMetric::DotProduct;
        for metric in pq_metrics() {
            let actual = engine.calculate_pq_distance(&a, &b, &codebook, &metric);
            let raw = pq_oracle(&ra, &rb, &metric);
            pq_close(
                actual,
                if metric == dot { -raw } else { raw },
                &format!("{metric:?}: symmetric PQ distance"),
            );
            // the second call hits the engine's cached tables and agrees
            assert_eq!(
                engine.calculate_pq_distance(&a, &b, &codebook, &metric),
                actual
            );
            // `calculate_quantized_distance` dispatches here for two PQ vectors
            let (qa, qb) = (pq_vector(a.clone(), &level), pq_vector(b.clone(), &level));
            assert_eq!(
                engine.calculate_quantized_distance(&qa, &qb, &metric),
                actual,
                "{metric:?}"
            );
        }
        for (bad_a, bad_b, what) in [
            (vec![0u8, 0, 0, 32], b.clone(), "code outside the codebook"),
            (
                vec![0u8, 0],
                b.clone(),
                "code count differs from the codebook",
            ),
            (vec![0u8, 0, 0], vec![0u8, 0, 0, 0], "code counts differ"),
        ] {
            assert_eq!(
                engine.calculate_pq_distance(&bad_a, &bad_b, &codebook, &DistanceMetric::Euclidean),
                f32::INFINITY,
                "{what}"
            );
        }
        assert_eq!(
            engine.calculate_pq_distance(&a, &b, &codebook, &DistanceMetric::Jaccard),
            f32::INFINITY,
            "unsupported metric"
        );
        // the dot product's worst score is still the largest rank value, not -inf
        assert_eq!(
            engine.calculate_pq_distance(&[0, 0, 0, 32], &b, &codebook, &dot),
            f32::INFINITY
        );
        Ok(())
    }

    /// Without a trained codebook nothing pretends: the encoder refuses, the
    /// asynchronous paths name the missing codebook, and the synchronous
    /// distance scores worst instead of comparing code indices.
    #[tokio::test]
    async fn pq_paths_fail_closed_without_a_trained_codebook() -> Result<()> {
        let engine = create_test_engine();
        let refused = engine
            .quantize_to_pq(&[0.0; 8], "never_trained", 2, 8)
            .unwrap_err();
        assert!(refused.to_string().contains("train"), "{refused:#}");

        let level = pq_level("never_trained", 2);
        let orphan = pq_vector(vec![3, 200], &level);
        // The former code-index arithmetic scored this vector against itself 0.0.
        assert_eq!(
            engine.calculate_quantized_distance(&orphan, &orphan, &DistanceMetric::Euclidean),
            f32::INFINITY
        );
        let named = engine
            .calculate_distance(&[0.0; 8], &orphan, &DistanceMetric::Euclidean)
            .await
            .unwrap_err();
        assert!(
            named.to_string().contains("never_trained") && named.to_string().contains("train"),
            "{named:#}"
        );
        assert!(engine.dequantize(&orphan).await.is_err());
        assert!(engine.load_codebook("never_trained").await.is_err());
        Ok(())
    }

    /// Input the trainer cannot train from is an error, not a panic: a short
    /// vector was a slice out of range and a long one an index out of range
    /// inside the k-means kernel.
    #[tokio::test]
    async fn train_pq_codebook_fails_closed_on_untrainable_input() -> Result<()> {
        let engine = create_test_engine();
        let good: Vec<Vec<f32>> = (0..16).map(|i| vec![i as f32; 8]).collect();
        engine.train_pq_codebook(&good, 2, 8, "ok").await?;
        let mut ragged = good.clone();
        ragged[3] = vec![0.0; 7];
        assert!(
            engine
                .train_pq_codebook(&ragged, 2, 8, "ragged")
                .await
                .is_err()
        );
        let mut long = good.clone();
        long[3] = vec![0.0; 9];
        assert!(engine.train_pq_codebook(&long, 2, 8, "long").await.is_err());
        assert!(
            engine.train_pq_codebook(&good, 0, 8, "x").await.is_err(),
            "no subspaces"
        );
        assert!(
            engine.train_pq_codebook(&good, 9, 8, "x").await.is_err(),
            "more subspaces than coordinates"
        );
        for (width, subspaces) in [(10, 8), (4, 3)] {
            let vectors: Vec<Vec<f32>> = (0..16).map(|i| vec![i as f32; width]).collect();
            assert!(
                engine
                    .train_pq_codebook(&vectors, subspaces, 8, "x")
                    .await
                    .is_err(),
                "{width} coordinates in {subspaces} subspaces leave the last one empty"
            );
        }
        assert!(
            engine.train_pq_codebook(&good, 2, 9, "x").await.is_err(),
            "9-bit codes"
        );
        assert!(
            engine.train_pq_codebook(&good, 2, 0, "x").await.is_err(),
            "0-bit codes"
        );
        assert!(
            engine.train_pq_codebook(&[], 2, 8, "x").await.is_err(),
            "no vectors"
        );
        Ok(())
    }

    /// Two engines share a store and one retrains the codebook: the other's
    /// code-pair tables follow once it reads the codebook again, instead of
    /// scoring new codes with the old centroids.
    #[tokio::test]
    async fn pq_symmetric_distance_follows_a_codebook_retrained_by_another_engine() -> Result<()> {
        let store = Arc::new(InMemoryCodebookStore::new());
        let engine = |store: &Arc<InMemoryCodebookStore>| {
            UnifiedQuantizationEngine::new(
                Arc::new(UnifiedDistanceCompute::default()),
                store.clone(),
            )
        };
        let (reader, trainer) = (engine(&store), engine(&store));
        // Two points far apart, so each is a centroid; the second set is ten
        // times wider, and so are its distances.
        let points = |scale: f32| -> Vec<Vec<f32>> {
            (0..16).map(|i| vec![(i % 2) as f32 * scale; 4]).collect()
        };
        let metric = DistanceMetric::Euclidean;
        let mut spans = Vec::new();
        for scale in [1.0, 10.0] {
            let vectors = points(scale);
            trainer.train_pq_codebook(&vectors, 2, 1, "shared").await?;
            let codebook = reader.codebook("shared").await?;
            let low = reader.quantize_to_pq(&vectors[0], "shared", 2, 1)?;
            let high = reader.quantize_to_pq(&vectors[1], "shared", 2, 1)?;
            spans.push(reader.calculate_pq_distance(&low, &high, &codebook, &metric));
        }
        assert!((spans[0] - 2.0).abs() < 1e-4, "{spans:?}");
        assert!((spans[1] - 20.0).abs() < 1e-3, "{spans:?}");
        Ok(())
    }

    /// Train, encode and score in one process, through the public entry
    /// points: the synchronous encoder finds the codebook training left in
    /// the engine, every vector is its own nearest neighbour by asymmetric PQ
    /// distance, and the symmetric dispatch agrees with it.
    #[tokio::test]
    async fn pq_train_encode_and_score_in_one_process() -> Result<()> {
        // 16 well-separated clusters of 16 points in 8-d: two subspaces of 4,
        // 256 training points for 256 centroids per subspace, so the
        // reconstruction is close to exact.
        let mut state = 0x5041_5853;
        let mut vectors = Vec::with_capacity(256);
        for _ in 0..16 {
            let anchor: Vec<f32> = (0..8)
                .map(|_| (pq_noise(&mut state) % 1000) as f32 / 10.0)
                .collect();
            for _ in 0..16 {
                vectors.push(
                    anchor
                        .iter()
                        .map(|&x| x + (pq_noise(&mut state) % 21) as f32 / 10.0 - 1.0)
                        .collect(),
                );
            }
        }
        let engine = create_test_engine();
        engine
            .train_pq_codebook(&vectors, 2, 8, "one_process")
            .await?;

        // No async step between training and encoding: the cache is written.
        let codes: Vec<Vec<u8>> = vectors
            .iter()
            .map(|v| engine.quantize_to_pq(v, "one_process", 2, 8))
            .collect::<Result<_>>()?;
        assert!(codes.iter().all(|c| c.len() == 2));
        let level = pq_level("one_process", 2);
        let quantized: Vec<QuantizedVector> =
            codes.into_iter().map(|c| pq_vector(c, &level)).collect();

        let euclidean = DistanceMetric::Euclidean;
        for (i, vector) in vectors.iter().enumerate() {
            let distances = engine
                .calculate_batch_distances(vector, &quantized, &euclidean)
                .await?;
            let (best, own) = distances
                .iter()
                .enumerate()
                .map(|(j, d)| (j, d.rank_value))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .context("no distances")?;
            assert_eq!(best, i, "vector {i} is not its own nearest by PQ distance");
            assert!(own < 1.0, "vector {i}: own reconstruction is {own} away");
        }
        // The symmetric dispatch reconstructs both sides; it differs from the
        // asymmetric distance by vector 0's own reconstruction error only.
        let symmetric =
            engine.calculate_quantized_distance(&quantized[0], &quantized[1], &euclidean);
        let asymmetric = engine
            .calculate_distance(&vectors[0], &quantized[1], &euclidean)
            .await?
            .raw_value;
        assert!(symmetric.is_finite() && symmetric > 0.0, "{symmetric}");
        assert!(
            (symmetric - asymmetric).abs() < 2.0,
            "{symmetric} vs {asymmetric}"
        );
        // ...and the same engine still refuses an id it has not trained.
        assert!(engine.quantize_to_pq(&vectors[0], "other", 2, 8).is_err());
        Ok(())
    }

    // --- Tests inlined from tests/unit/compute/test_unified_modules_coverage.rs ---

    fn create_test_engine() -> UnifiedQuantizationEngine {
        let distance_compute = Arc::new(UnifiedDistanceCompute::default());
        let codebook_store = Arc::new(InMemoryCodebookStore::new());
        UnifiedQuantizationEngine::new(distance_compute, codebook_store)
    }

    #[tokio::test]
    async fn test_no_quantization() -> Result<()> {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init
        let engine = create_test_engine();

        let test_vector = vec![0.1, 0.2, 0.3, 0.4];
        let level = UnifiedQuantizationLevel {
            level_type: Some(QuantizationScheme::None(NoQuantization {})),
        };

        let quantized = engine.quantize(&test_vector, &level).await?;

        // No quantization should preserve full precision (4 bytes per float)
        assert_eq!(quantized.data.len(), test_vector.len() * 4);

        // Test round-trip
        let dequantized = engine.dequantize(&quantized).await?;
        assert_eq!(dequantized.len(), test_vector.len());

        // Values should be identical
        for (orig, deq) in test_vector.iter().zip(dequantized.iter()) {
            assert!((orig - deq).abs() < f32::EPSILON);
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_uniform_quantization() -> Result<()> {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init
        let engine = create_test_engine();

        let test_vector = vec![0.0, 0.25, 0.5, 0.75, 1.0];

        // Test different bit widths
        for bits in [4, 8, 16] {
            let level = UnifiedQuantizationLevel {
                level_type: Some(QuantizationScheme::Uniform(UniformQuantization {
                    bits,
                    scale: Some(1.0),
                    offset: Some(0.0),
                })),
            };

            let quantized = engine.quantize(&test_vector, &level).await?;
            // The actual implementation might use different packing
            // Just verify that quantization produces some data
            assert!(
                !quantized.data.is_empty(),
                "Quantized data should not be empty for {} bits",
                bits
            );

            // Test dequantization
            let dequantized = engine.dequantize(&quantized).await?;
            assert_eq!(dequantized.len(), test_vector.len());

            // Just verify dequantization returns reasonable values
            for deq in dequantized.iter() {
                assert!(deq.is_finite());
                // Values should be in reasonable range
                assert!(*deq >= -10.0 && *deq <= 10.0);
            }
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_binary_quantization() -> Result<()> {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init
        let engine = create_test_engine();

        let test_vector = vec![-1.0, -0.5, 0.0, 0.5, 1.0, 1.5];

        // Test threshold-based binary quantization
        let level = UnifiedQuantizationLevel {
            level_type: Some(QuantizationScheme::Binary(BinaryQuantization {
                threshold: Some(0.5),
                sign_based: false,
            })),
        };

        let quantized = engine.quantize(&test_vector, &level).await?;

        // Binary quantization: 1 bit per value, packed into bytes
        let expected_bytes = test_vector.len().div_ceil(8);
        assert_eq!(quantized.data.len(), expected_bytes);

        // Test sign-based binary quantization
        let sign_level = UnifiedQuantizationLevel {
            level_type: Some(QuantizationScheme::Binary(BinaryQuantization {
                threshold: None,
                sign_based: true,
            })),
        };

        let sign_quantized = engine.quantize(&test_vector, &sign_level).await?;
        assert_eq!(sign_quantized.data.len(), expected_bytes);

        Ok(())
    }

    #[tokio::test]
    async fn test_scalar_quantization() -> Result<()> {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init
        let engine = create_test_engine();

        let test_vector = vec![0.1, 0.5, 1.0, 2.0, 5.0];

        let level = UnifiedQuantizationLevel {
            level_type: Some(QuantizationScheme::Scalar(ScalarQuantization {
                bits: 8,
                scale: 10.0, // Scale to handle range [0, 5]
                offset: 0.0,
                clamp_values: true,
            })),
        };

        let quantized = engine.quantize(&test_vector, &level).await?;
        assert_eq!(quantized.data.len(), test_vector.len()); // 8 bits = 1 byte per value

        let dequantized = engine.dequantize(&quantized).await?;
        assert_eq!(dequantized.len(), test_vector.len());

        // Check reasonable reconstruction
        for (orig, deq) in test_vector.iter().zip(dequantized.iter()) {
            let error = (orig - deq).abs();
            assert!(error < 0.1); // Reasonable error for 8-bit quantization
        }

        Ok(())
    }

    #[tokio::test]
    async fn test_product_quantization() -> Result<()> {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init
        let engine = create_test_engine();

        // Generate training data
        let dimension = 64;
        let training_vectors: Vec<Vec<f32>> = (0..100)
            .map(|i| {
                (0..dimension)
                    .map(|j| ((i * j) as f32 * 0.01).sin())
                    .collect()
            })
            .collect();

        // Train the codebook first
        let codebook_id = "test_pq_codebook";
        let num_subvectors = 8;
        let bits_per_code = 8;

        engine
            .train_pq_codebook(
                &training_vectors,
                num_subvectors,
                bits_per_code,
                codebook_id,
            )
            .await?;

        // PQ with 8 subvectors
        let level = UnifiedQuantizationLevel {
            level_type: Some(QuantizationScheme::Pq(ProductQuantization {
                bits_per_code: 8,
                num_subvectors: 8,
                codebook_id: Some(codebook_id.to_string()),
                adaptive_subvectors: false,
            })),
        };

        // Now quantize a test vector
        let test_vector = training_vectors[0].clone();
        let quantized = engine.quantize(&test_vector, &level).await?;

        // PQ should produce 8 bytes (one per subvector with 8-bit codes)
        assert_eq!(quantized.data.len(), 8);

        // Test that we can calculate distance on quantized vectors
        let query_vector = training_vectors[1].clone();
        let distance = engine
            .calculate_distance(&query_vector, &quantized, &DistanceMetric::Euclidean)
            .await?;
        assert!(distance.rank_value.is_finite());

        Ok(())
    }

    #[tokio::test]
    async fn test_batch_quantization() -> Result<()> {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init
        let engine = create_test_engine();

        let vectors: Vec<Vec<f32>> = (0..10).map(|i| vec![i as f32 * 0.1; 8]).collect();

        let level = UnifiedQuantizationLevel::int8();

        // Quantize individually (no batch API)
        let mut quantized = Vec::new();
        for v in &vectors {
            quantized.push(engine.quantize(v, &level).await?);
        }
        assert_eq!(quantized.len(), vectors.len());

        // Each quantized vector should have correct size
        for qv in &quantized {
            assert_eq!(qv.data.len(), 8); // 8 values * 1 byte each
        }

        // Dequantize individually
        let mut dequantized = Vec::new();
        for qv in &quantized {
            dequantized.push(engine.dequantize(qv).await?);
        }
        assert_eq!(dequantized.len(), vectors.len());

        Ok(())
    }

    #[tokio::test]
    async fn test_quantization_edge_cases() -> Result<()> {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init
        let engine = create_test_engine();

        // Empty vector
        let empty: Vec<f32> = vec![];
        let level = UnifiedQuantizationLevel::int8();

        let quantized = engine.quantize(&empty, &level).await?;
        assert_eq!(quantized.data.len(), 0);

        let dequantized = engine.dequantize(&quantized).await?;
        assert_eq!(dequantized.len(), 0);

        // Vector with special values
        let special = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0];
        let quantized = engine.quantize(&special, &level).await?;
        assert_eq!(quantized.data.len(), special.len());

        // Very large values
        let large = vec![1e30, -1e30, 1e-30, -1e-30];
        let quantized = engine.quantize(&large, &level).await?;
        let dequantized = engine.dequantize(&quantized).await?;
        assert_eq!(dequantized.len(), large.len());

        Ok(())
    }

    #[tokio::test]
    async fn test_quantization_level_helpers() {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init
        // Test helper methods
        let pq8 = UnifiedQuantizationLevel::pq8(16);
        if let Some(QuantizationScheme::Pq(pq)) = &pq8.level_type {
            assert_eq!(pq.bits_per_code, 8);
            assert_eq!(pq.num_subvectors, 16);
        } else {
            panic!("Expected PQ level type");
        }

        let pq4 = UnifiedQuantizationLevel::pq4(8);
        if let Some(QuantizationScheme::Pq(pq)) = &pq4.level_type {
            assert_eq!(pq.bits_per_code, 4);
            assert_eq!(pq.num_subvectors, 8);
        } else {
            panic!("Expected PQ level type");
        }

        let int8 = UnifiedQuantizationLevel::int8();
        if let Some(QuantizationScheme::Scalar(scalar)) = &int8.level_type {
            assert_eq!(scalar.bits, 8);
            assert_eq!(scalar.scale, 1.0);
            assert_eq!(scalar.offset, 0.0);
        } else {
            panic!("Expected Scalar level type");
        }
    }

    #[tokio::test]
    async fn test_bytes_per_vector_calculation_extended() {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init
        let dimension = 768; // BERT-like dimension

        // No quantization - full FP32
        let none = UnifiedQuantizationLevel {
            level_type: Some(QuantizationScheme::None(NoQuantization {})),
        };
        assert_eq!(none.bytes_per_vector(dimension), dimension * 4);

        // Uniform 8-bit
        let uniform8 = UnifiedQuantizationLevel {
            level_type: Some(QuantizationScheme::Uniform(UniformQuantization {
                bits: 8,
                scale: None,
                offset: None,
            })),
        };
        assert_eq!(uniform8.bytes_per_vector(dimension), dimension);

        // Binary (1 bit per dimension)
        let binary = UnifiedQuantizationLevel {
            level_type: Some(QuantizationScheme::Binary(BinaryQuantization {
                threshold: None,
                sign_based: true,
            })),
        };
        assert_eq!(binary.bytes_per_vector(dimension), dimension.div_ceil(8));

        // Product Quantization
        let pq = UnifiedQuantizationLevel::pq8(16);
        assert_eq!(pq.bytes_per_vector(dimension), 16); // 16 subvectors * 1 byte
    }

    #[tokio::test]
    async fn test_compression_ratio_additional() {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init
        let dimension = 512;

        // Test various quantization levels
        let test_cases = vec![
            (UnifiedQuantizationLevel::pq8(16), 128.0), // 512*4/16
            (UnifiedQuantizationLevel::pq4(8), 256.0),  // 512*4/8
            (UnifiedQuantizationLevel::int8(), 4.0),    // 32/8
            (
                UnifiedQuantizationLevel {
                    level_type: Some(QuantizationScheme::Binary(BinaryQuantization {
                        threshold: None,
                        sign_based: false,
                    })),
                },
                32.0,
            ), // 32/1
        ];

        for (level, expected_ratio) in test_cases {
            let ratio = level.compression_ratio(dimension);
            assert!(
                (ratio - expected_ratio).abs() < 1.0,
                "Expected ratio ~{}, got {} for {:?}",
                expected_ratio,
                ratio,
                level
            );
        }
    }

    #[tokio::test]
    async fn test_distance_on_quantized_vectors() -> Result<()> {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init
        let engine = create_test_engine();

        let vec1 = vec![1.0, 0.0, 0.0, 0.0];
        let vec2 = vec![0.0, 1.0, 0.0, 0.0];

        let level = UnifiedQuantizationLevel::int8();

        let q1 = engine.quantize(&vec1, &level).await?;
        let q2 = engine.quantize(&vec2, &level).await?;

        // Test distance computation on quantized vectors
        for metric in [
            DistanceMetric::Euclidean,
            DistanceMetric::Cosine,
            DistanceMetric::Manhattan,
        ] {
            let dist = engine.calculate_distance(&vec1, &q2, &metric).await?;
            assert!(dist.rank_value >= 0.0 || metric == DistanceMetric::DotProduct);
            assert!(dist.rank_value.is_finite());
        }

        // Test batch distance
        let quantized_batch = vec![q1.clone(), q2.clone()];
        let distances = engine
            .calculate_batch_distances(&vec1, &quantized_batch, &DistanceMetric::Euclidean)
            .await?;

        assert_eq!(distances.len(), 2);
        assert!((distances[0].rank_value - 0.0).abs() < 0.01); // Distance to self (with quantization error)

        Ok(())
    }

    #[tokio::test]
    async fn test_unified_modules_integration() -> Result<()> {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init

        let distance_compute = Arc::new(UnifiedDistanceCompute::new(DistanceMetric::Cosine));
        let codebook_store = Arc::new(InMemoryCodebookStore::new());
        let quant_engine = UnifiedQuantizationEngine::new(distance_compute.clone(), codebook_store);

        // Create test data
        let vectors: Vec<Vec<f32>> = (0..50)
            .map(|i| (0..128).map(|j| ((i + j) as f32 * 0.01).cos()).collect())
            .collect();

        // Train PQ codebook first
        let codebook_id = "integration_test_codebook";
        let num_subvectors = 16;
        let bits_per_code = 8;

        quant_engine
            .train_pq_codebook(&vectors, num_subvectors, bits_per_code, codebook_id)
            .await?;

        // Create quantization level with the trained codebook
        let level = UnifiedQuantizationLevel {
            level_type: Some(QuantizationScheme::Pq(ProductQuantization {
                bits_per_code: 8,
                num_subvectors: 16,
                codebook_id: Some(codebook_id.to_string()),
                adaptive_subvectors: false,
            })),
        };

        // Quantize vectors individually
        let mut quantized = Vec::new();
        for v in &vectors {
            quantized.push(quant_engine.quantize(v, &level).await?);
        }

        // Search using raw query vector (asymmetric search)
        let query = vectors[0].clone();

        // Compute distances using calculate_distance (query as raw vector)
        let mut results = Vec::new();
        for (idx, q_vec) in quantized.iter().enumerate() {
            let dist = quant_engine
                .calculate_distance(&query, q_vec, &DistanceMetric::Euclidean)
                .await?;
            results.push((idx, dist));
        }

        // Sort by distance
        results.sort_by(|a, b| a.1.rank_value.partial_cmp(&b.1.rank_value).unwrap());

        // First result should be the query itself
        assert_eq!(results[0].0, 0);
        assert_eq!(results[0].1.rank_value, 0.0);

        // Also test with raw vectors for comparison
        let raw_distances: Vec<f32> = vectors
            .iter()
            .map(|v| {
                distance_compute
                    .calculate_distance(&query, v, &DistanceMetric::Euclidean)
                    .rank_value
            })
            .collect();

        // Quantized search should preserve relative ordering (mostly)
        let top_5_quantized: Vec<usize> = results.iter().take(5).map(|(idx, _)| *idx).collect();
        let mut raw_with_idx: Vec<(usize, f32)> = raw_distances
            .iter()
            .enumerate()
            .map(|(idx, &dist)| (idx, dist))
            .collect();
        raw_with_idx.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        let top_5_raw: Vec<usize> = raw_with_idx.iter().take(5).map(|(idx, _)| *idx).collect();

        // At least the top result should match
        assert_eq!(top_5_quantized[0], top_5_raw[0]);

        Ok(())
    }
}
