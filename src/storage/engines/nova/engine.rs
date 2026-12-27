// NOVA Engine: Next-gen Optimized Vector Analytics with columnar quantization
// Implements UnifiedStorageFormat trait for integration with ProximaDB

use crate::core::search::{DataFreshnessTier, SearchMode};
use crate::proto::proximadb_v1::VectorRecord;
// Import column constants from columnar module
use crate::storage::engines::core::formats::columnar::{
    FIELD_EXPIRES_AT, FIELD_ID, FIELD_SOURCE, FIELD_TIMESTAMP, FIELD_UPDATED_AT, FIELD_VECTOR_FP32,
    FIELD_VERSION,
};
use crate::storage::engines::core::ops::{
    UniversalOptimizationStrategy, UniversalPerformanceOptimizer, UniversallyOptimized,
    insert_universal_optimizer_metrics,
};
use crate::storage::engines::nova::NovaFile;
use crate::storage::traits::{
    CompactionParameters, CompactionResult, EngineHealth, EngineStatistics, FlushParameters,
    FlushResult, OperationPriority, UnifiedStorageFormat,
};
use anyhow::{Result, anyhow};
use async_trait::async_trait;
use proximadb_compression::StandardCompression;
use proximadb_engine_core::parquet_write_engine::props_column;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use tokio::sync::RwLock;
use tracing::{debug, info};
// Health status handled internally
use super::operations::{NovaCompactionOperations, NovaFlushOperations, NovaSearchOperations};
use super::optimized_operations::OptimizedNovaOperations;
use crate::core::search::bounded_queue::BoundedPriorityQueue;
use crate::core::search::results::OptimizedSearchRecord;
use crate::metrics::collectors::{EngineMetricsCollector, OperationTimer};
use proximadb_distance_kernel::DistanceMetric;
// Arrow schema handled by parquet reader

// Performance optimization handled internally
// NOVA-specific optimization structures removed - now using universal module

use proximadb_hardware_caps::HardwareCapabilities;

/// NOVA Engine - Next-generation Optimized Vector Analytics
///
/// ## Architecture Overview
///
/// NOVA (Next-gen Optimized Vector Analytics) is ProximaDB's progressive columnar
/// storage engine, designed for mixed workloads requiring both analytical batch
/// processing and selective point queries.
///
/// ### Core Design Principles:
/// - **Progressive Quantization**: Multi-level refinement (Binary → INT8 → PQ8 → FP32)
/// - **Operations-Based Architecture**: Modular design with separate flush/compaction/search modules
/// - **Hierarchical Statistics**: Progressive filtering using stored min/max/bloom filters
/// - **Adaptive I/O**: Intelligent buffering and coalescing for cloud storage
///
/// ### Data Flow:
/// ```text
/// Insert → Batch → Quantize (3 levels) → Compress → Parquet Row Groups
///                          ↓
///                   Statistics Collection
///                          ↓
///                   Progressive Search Pipeline:
///                   1. Bloom Filter Check
///                   2. Binary Quantization Scan
///                   3. INT8 Refinement
///                   4. PQ8 Final Filter
///                   5. FP32 Distance (top-k only)
/// ```
///
/// ### Key Differentiators:
/// - **vs SST**: Pure columnar (Parquet) vs hybrid columnar (ProximaBlocks), 10x better compression
///
/// ### Performance Characteristics:
/// - **Write Latency**: ~10-20ms (batched quantization + compression)
/// - **Selective Query**: ~5-15ms (progressive filtering eliminates 95%+ candidates)
/// - **Batch Scan**: ~50-200ms (full columnar scan with SIMD)
/// - **Compression**: 8-12x (multiple quantization levels + ZSTD)
///
/// Per-row values of a `vector_fp32` column, accepting both Arrow list flavors
/// the writers emit: `List` from the shared columnar path, and `FixedSizeList`
/// from the Parquet factory.
///
/// Re-homed from the removed VIPER engine (ADR-093 S3), which shared the same
/// Parquet schema via the common writer.
fn list_row_values(
    col: &dyn arrow_array::Array,
    row_idx: usize,
) -> Option<std::sync::Arc<dyn arrow_array::Array>> {
    if let Some(list) = col.as_any().downcast_ref::<arrow_array::ListArray>() {
        Some(list.value(row_idx))
    } else if let Some(fixed) = col
        .as_any()
        .downcast_ref::<arrow_array::FixedSizeListArray>()
    {
        Some(fixed.value(row_idx))
    } else {
        None
    }
}

pub struct NovaEngine {
    /// **Filesystem Factory**
    ///
    /// Creates filesystem instances for different storage backends:
    /// - Local filesystem (file://)
    /// - S3 (s3://) with intelligent chunking
    /// - Azure Blob (azure://) with range optimization
    /// - GCS (gs://) with footer caching
    ///
    /// Shared across all NOVA operations for consistent access patterns
    filesystem: Arc<crate::storage::persistence::filesystem::FilesystemFactory>,

    /// **Optimized Operations Handler**
    ///
    /// High-performance operation executor:
    /// - SIMD-accelerated batch processing
    /// - Zero-copy I/O when possible
    /// - Parallel row group processing
    /// - Memory-mapped file access for large scans
    ///
    /// Used for hot-path operations requiring maximum throughput
    _optimized_ops: Arc<OptimizedNovaOperations>,

    /// **Flush Operations Module**
    ///
    /// Handles write path from memory to Parquet:
    /// - Batches vectors into optimal row groups (128K default)
    /// - Applies 3-level quantization (binary, INT8, PQ8)
    /// - Compresses each column independently (ZSTD)
    /// - Computes statistics (min/max/null count)
    /// - Writes bloom filters for string columns
    ///
    /// Modular design allows independent testing and optimization
    flush_ops: Arc<NovaFlushOperations>,

    /// **Compaction Operations Module**
    ///
    /// Background storage optimization:
    /// - Merges small files into larger ones (reduce metadata overhead)
    /// - Recomputes statistics after tombstone cleanup
    /// - Re-sorts data by clustering key if specified
    /// - Updates collection-level metadata
    ///
    /// Runs asynchronously, triggered by file count or size thresholds
    compaction_ops: Arc<NovaCompactionOperations>,

    /// **Search Operations Module**
    ///
    /// Progressive query execution engine:
    /// - **Stage 1**: Bloom filter check (eliminates 90%+ misses)
    /// - **Stage 2**: Binary quantization scan (1 bit/dim, ultra-fast)
    /// - **Stage 3**: INT8 refinement (8x smaller than FP32)
    /// - **Stage 4**: PQ8 final filtering (top-k candidates)
    /// - **Stage 5**: FP32 exact distance (verify top-k only)
    ///
    /// Each stage reduces candidate set by 50-90%, minimizing I/O
    search_ops: Arc<NovaSearchOperations>,

    /// **Engine Statistics** (RwLock for concurrent access)
    ///
    /// Real-time metrics tracking:
    /// - Storage size per collection (compressed + uncompressed)
    /// - Memory usage (buffers, caches, working sets)
    /// - Operation counts (flush, compaction, search)
    /// - Latency percentiles (p50, p95, p99)
    /// - Last operation timestamps
    ///
    /// RwLock allows many concurrent readers, exclusive writer
    statistics: Arc<RwLock<EngineStatistics>>,

    /// **Hardware Capabilities**
    ///
    /// System capability detector:
    /// - CPU features (SIMD: AVX2/AVX512/NEON/SSE)
    /// - Memory available and speed (DDR4/DDR5)
    /// - Storage type (NVMe/SSD/HDD)
    /// - Network capabilities for cloud storage
    ///
    /// Used to select optimal algorithms at runtime
    hardware: Arc<HardwareCapabilities>,

    /// **Metrics Collector** (Optional)
    ///
    /// Integration with monitoring systems:
    /// - Exports to Prometheus/StatsD
    /// - Aggregates metrics across operations
    /// - Provides operation timing decorators
    /// - Tracks custom engine-specific metrics
    ///
    /// None if monitoring disabled, Some in production
    metrics_collector: Option<Arc<EngineMetricsCollector>>,

    /// **Compression Provider**
    ///
    /// Direct compression interface (no adapter overhead):
    /// - ZSTD (best compression for vectors)
    /// - Snappy (fast for metadata)
    /// - LZ4 (fastest for hot paths)
    /// - Adaptive selection based on data characteristics
    ///
    /// Stateless provider, thread-safe for concurrent use
    _compression_provider: StandardCompression,

    /// **Storage Quantization Engine** (Collection-Aware)
    ///
    /// Persistent quantization with trained codebooks:
    /// - PQ8 codebooks stored per collection in filesystem
    /// - Binary quantization (1 bit per dimension)
    /// - INT8 quantization with learned scaling factors
    /// - Training uses k-means++ on first 10K vectors
    /// - Codebooks reused forever after first flush
    ///
    /// Critical for consistent progressive search results
    storage_quantization_engine:
        Arc<crate::compute::quantization::storage_engine::StorageQuantizationEngine>,

    /// **Fallback Quantization Engine** (Stateless)
    ///
    /// In-memory quantization for ad-hoc operations:
    /// - No persistent codebooks needed
    /// - Used when collection codebook unavailable
    /// - Same algorithms as storage engine
    /// - Faster for one-off quantization tasks
    ///
    /// Falls back when storage engine doesn't have trained codebooks
    fallback_quantization_engine:
        Arc<crate::compute::quantization::quantization_engine::UnifiedQuantizationEngine>,

    /// **Distance Computation Engine**
    ///
    /// Hardware-accelerated similarity calculations:
    /// - Auto-detects SIMD (AVX2/AVX512/NEON)
    /// - Supports L2, cosine, dot product metrics
    /// - Batch processing for throughput (1M+ vectors/sec)
    /// - Progressive refinement (coarse → fine distances)
    ///
    /// Shared singleton across all distance operations
    _distance_engine: Arc<proximadb_distance_kernel::engine::UnifiedDistanceCompute>,

    /// **Universal Performance Optimizer**
    ///
    /// Cross-cutting optimization coordinator:
    /// - Vector memory pooling (reduces allocations)
    /// - I/O coalescing for cloud storage
    /// - Adaptive batching based on system load
    /// - Query plan optimization
    ///
    /// Replaces engine-specific optimizers, eliminates code duplication
    universal_optimizer: UniversalPerformanceOptimizer,

    /// **AXIS Manager** (Optional)
    ///
    /// Index management for O(log N) approximate nearest neighbor search:
    /// - HNSW (Hierarchical Navigable Small World) graphs
    /// - IVF (Inverted File Index) with product quantization
    /// - Automatic index updates on vector inserts/deletes
    /// - Query-time index selection based on collection size
    ///
    /// None by default, set externally when AXIS indexes are enabled for collection
    axis_manager: Option<Arc<dyn proximadb_index_traits::IndexEngine>>,
}
#[allow(dead_code)]
impl NovaEngine {
    /// Create new NOVA engine instance
    pub async fn new() -> Result<Self> {
        let hardware = proximadb_hardware_caps::get_hardware_capabilities();
        let optimized_ops = Arc::new(OptimizedNovaOperations::new()?);

        // Initialize filesystem factory
        let filesystem_config =
            crate::storage::persistence::filesystem::FilesystemConfig::default();
        let filesystem = Arc::new(
            crate::storage::persistence::filesystem::FilesystemFactory::create(filesystem_config)
                .await?,
        );

        // Initialize compression provider directly
        let compression_provider = StandardCompression;
        // Initialize unified quantization engine from compute module
        let distance_compute =
            Arc::new(proximadb_distance_kernel::engine::UnifiedDistanceCompute::default());
        let codebook_store = Arc::new(
            crate::compute::quantization::quantization_engine::InMemoryCodebookStore::new(),
        );
        let unified_engine = Arc::new(
            crate::compute::quantization::quantization_engine::UnifiedQuantizationEngine::new(
                distance_compute.clone(),
                codebook_store,
            ),
        );

        // Configure storage quantization for NOVA (columnar engine)
        let storage_config =
            crate::compute::quantization::storage_engine::StorageQuantizationConfig {
                primary_level: Some(proximadb_quantization_model::UnifiedQuantizationLevel::Pq8),
                filter_level: Some(proximadb_quantization_model::UnifiedQuantizationLevel::Binary),
                fast_level: Some(proximadb_quantization_model::UnifiedQuantizationLevel::Int8),
                distance_metric: DistanceMetric::Cosine,
                enable_progressive: true,
                filter_threshold: 100.0,
                candidate_multiplier: 10,
                training_sample_size: 10000,
                memory_budget_mb: 512, // Columnar uses more memory
                enable_hardware_acceleration: true,
            };

        let storage_quantization_engine = Arc::new(
            crate::compute::quantization::storage_engine::StorageQuantizationEngine::new(
                unified_engine.clone(),
                distance_compute.clone(),
                storage_config,
            ),
        );

        // Create fallback stateless quantization engine for ad-hoc queries
        let fallback_codebook_store = Arc::new(
            crate::compute::quantization::quantization_engine::InMemoryCodebookStore::new(),
        );
        let fallback_quantization_engine = Arc::new(
            crate::compute::quantization::quantization_engine::UnifiedQuantizationEngine::new(
                distance_compute.clone(),
                fallback_codebook_store,
            ),
        );

        // Initialize universal performance optimization
        let universal_optimizer =
            UniversalPerformanceOptimizer::with_strategy(UniversalOptimizationStrategy::Balanced)
                .await?;

        // Initialize modularized operation handlers
        let flush_ops = Arc::new(NovaFlushOperations::new(filesystem.clone()));
        let compaction_ops = Arc::new(NovaCompactionOperations::new(filesystem.clone()));
        let search_ops = Arc::new(NovaSearchOperations::new(
            filesystem.clone(),
            DistanceMetric::Cosine,
        ));

        // NOVA benefits from UnifiedCachingFilesystem for caching hierarchical stats
        // We'll create collection-specific instances during operations since we need
        // the actual storage path to get the right filesystem from the factory

        Ok(Self {
            filesystem,
            _optimized_ops: optimized_ops,
            flush_ops,
            compaction_ops,
            search_ops,
            statistics: Arc::new(RwLock::new(EngineStatistics {
                engine_name: "NOVA".to_string(),
                engine_version: "1.0.0".to_string(), // Release 1 version
                total_storage_bytes: 0,
                memory_usage_bytes: 0,
                collection_count: 0,
                last_flush: None,
                last_compaction: None,
                pending_flushes: 0,
                pending_compactions: 0,
                engine_specific: HashMap::new(),
            })),
            hardware,
            metrics_collector: None,
            _compression_provider: compression_provider,
            storage_quantization_engine,
            fallback_quantization_engine,
            _distance_engine: distance_compute,
            universal_optimizer,
            axis_manager: None, // AXIS manager will be set externally if available
        })
    }
    /// Set metrics collector for monitoring
    pub fn set_metrics_collector(&mut self, collector: Arc<EngineMetricsCollector>) {
        self.metrics_collector = Some(collector);
    }

    /// Start operation timer if metrics collector is available
    fn start_operation_timer(&self, operation: &str) -> Option<OperationTimer> {
        self.metrics_collector.as_ref().map(|collector| {
            OperationTimer::new(collector.clone(), "NOVA".to_string(), operation.to_string())
        })
    }

    /// Load NOVA files for collection from storage
    /// UnifiedCachingFilesystem provides transparent cloud storage support:
    /// - Cloud files (S3/GCS/Azure) are automatically downloaded to local disk cache on first access
    /// - Subsequent reads use the local cached copy (path: /tmp/proximadb/cache/{collection}/nova/)
    /// - Parquet metadata and footers are cached separately for fast schema access
    /// - Hot files remain in cache based on LRU policy and access patterns
    async fn load_collection_files(
        &self,
        collection_id: &str,
        storage_path: &str,
    ) -> Result<Vec<super::NovaFile>> {
        // Get UnifiedCachingFilesystem for NOVA
        // This creates a collection-specific cache instance that:
        // - Downloads cloud files to local disk cache on first read
        // - Caches Parquet metadata/footers for fast schema access
        // - Tracks access patterns for intelligent prefetching
        let unified_fs = self
            .filesystem
            .get_unified_caching_filesystem(
                storage_path,
                collection_id.to_string(),
                crate::storage::engines::ENGINE_NOVA.to_string(),
            )
            .map_err(|e| anyhow!("Failed to create unified filesystem: {}", e))?;

        // List all NOVA files in the collection directory
        let files = unified_fs.list(storage_path).await?;
        let mut nova_files = Vec::new();

        // Filter for NOVA Parquet files (using NOVA_FILE_EXT constant)
        for file_path in files {
            if file_path
                .name
                .ends_with(crate::storage::engines::constants::NOVA_FILE_EXT)
            {
                // Create a reader for this file based on query type
                let reader = super::columnar_strategy_reader::UnifiedNOVAReader::for_search(
                    self.filesystem.clone(),
                    collection_id.to_string(),
                    128, // Deferred: Pass actual dimension from StorageQueryContext when available
                )?;

                // Read vectors using the cached filesystem (metadata will be cached)
                let vectors = reader.read_progressive(&file_path.name).await?;

                // Compute dimension and zone maps from loaded vectors
                let dimension = if !vectors.is_empty() {
                    vectors[0].vector.len()
                } else {
                    0
                };

                // Compute zone maps for pruning optimization
                let zone_maps = if !vectors.is_empty() && dimension > 0 {
                    match self.compute_basic_zone_maps(&vectors, dimension) {
                        Ok(zm) => {
                            tracing::debug!(
                                "[NOVA] Zone maps computed for file {}: {} dimensions, {} vectors",
                                file_path.name,
                                dimension,
                                vectors.len()
                            );
                            Some(zm)
                        }
                        Err(e) => {
                            tracing::warn!("[NOVA] Failed to compute zone maps: {}", e);
                            None
                        }
                    }
                } else {
                    None
                };

                // Create NovaFile structure with zone maps for pruning
                let nova_file = super::NovaFile {
                    quantized_columns: super::quantized_columns::QuantizedColumnMetadata::default(),
                    schema: Arc::new(arrow_schema::Schema::empty()),
                    metadata:
                        crate::storage::engines::core::formats::columnar::ColumnarFileMetadata {
                            collection_id: collection_id.to_string(),
                            num_vectors: vectors.len() as u64,
                            dimension,
                            distance_metric: proximadb_distance_kernel::DistanceMetric::Euclidean,
                            quantization: Default::default(),
                            column_stats: Default::default(),
                            version: 1,
                            timestamp: chrono::Utc::now(),
                            modified_at: chrono::Utc::now(),
                        },
                    row_groups: Vec::new(),
                    enhanced_stats: Vec::new(),
                    superblocks: Vec::new(),
                    advanced_zone_maps: zone_maps,
                };

                nova_files.push(nova_file);
            }
        }

        // If no files found, return empty vec (normal for new collections)
        if nova_files.is_empty() {
            debug!(
                "No NOVA files found for collection {} in {}",
                collection_id, storage_path
            );
        } else {
            info!(
                "Loaded {} NOVA files for collection {} from {} (cached)",
                nova_files.len(),
                collection_id,
                storage_path
            );
        }

        Ok(nova_files)
    }

    /// Update global statistics file for collection
    async fn update_global_stats(&self, _collection_id: &str, _storage_path: &str) -> Result<()> {
        // Path: {storage_path}/{collection_id}/global.stats
        // This is updated after flush/compaction to maintain collection-wide metrics
        // File-level statistics are embedded in Parquet metadata properties
        Ok(())
    }

    /// Compute enhanced row group statistics (optimized NOVA design)
    fn compute_enhanced_row_group_stats(
        &self,
        records: &[VectorRecord],
        dimension: usize,
    ) -> Result<Vec<super::hierarchical_stats::EnhancedRowGroupStats>> {
        if records.is_empty() {
            return Ok(Vec::new());
        }

        // Group vectors into row groups (default: 10K vectors per group)
        let row_group_size = 10000;
        let mut stats = Vec::new();

        for (group_idx, chunk) in records.chunks(row_group_size).enumerate() {
            let mut min_vals = vec![f32::INFINITY; dimension];
            let mut max_vals = vec![f32::NEG_INFINITY; dimension];
            let mut sum_vals = vec![0.0f32; dimension];
            let mut null_counts = vec![0u64; dimension];

            // Compute per-dimension statistics
            for record in chunk {
                if record.vector.len() != dimension {
                    continue; // Skip malformed vectors
                }

                for (dim_idx, &value) in record.vector.iter().enumerate() {
                    if value.is_finite() {
                        min_vals[dim_idx] = min_vals[dim_idx].min(value);
                        max_vals[dim_idx] = max_vals[dim_idx].max(value);
                        sum_vals[dim_idx] += value;
                    } else {
                        null_counts[dim_idx] += 1;
                    }
                }
            }

            // Compute centroid for pruning
            let centroid: Vec<f32> = sum_vals
                .iter()
                .map(|&sum| sum / chunk.len() as f32)
                .collect();

            // Create enhanced statistics using the optimized design
            let enhanced_stat = super::EnhancedRowGroupStats::create_basic(
                group_idx as u32,
                chunk.len() as u64,
                dimension,
                min_vals,
                max_vals,
                centroid,
                null_counts,
                1.0 / records.len() as f32, // Basic selectivity estimate
                0.7,                        // Placeholder - actual ratio computed during write
                0,                          // Will be updated based on query patterns
            );

            stats.push(enhanced_stat);
        }

        Ok(stats)
    }

    /// Compute basic zone maps for dimension-level pruning (simplified design)
    fn compute_basic_zone_maps(
        &self,
        records: &[VectorRecord],
        dimension: usize,
    ) -> Result<super::hierarchical_stats::BasicZoneMaps> {
        if records.is_empty() {
            return Ok(super::hierarchical_stats::BasicZoneMaps {
                dimension_ranges: Vec::new(),
                total_vectors: 0,
                creation_time: chrono::Utc::now(),
            });
        }

        let mut dimension_ranges = Vec::with_capacity(dimension);

        // Compute min/max range for each dimension across all vectors
        for dim_idx in 0..dimension {
            let mut min_val = f32::INFINITY;
            let mut max_val = f32::NEG_INFINITY;
            let mut valid_count = 0;

            for record in records {
                if dim_idx < record.vector.len() {
                    let value = record.vector[dim_idx];
                    if value.is_finite() {
                        min_val = min_val.min(value);
                        max_val = max_val.max(value);
                        valid_count += 1;
                    }
                }
            }

            dimension_ranges.push(super::hierarchical_stats::DimensionRange {
                dimension_index: dim_idx,
                min_value: if valid_count > 0 { min_val } else { 0.0 },
                max_value: if valid_count > 0 { max_val } else { 0.0 },
                selectivity: valid_count as f32 / records.len() as f32,
            });
        }

        Ok(super::hierarchical_stats::BasicZoneMaps {
            dimension_ranges,
            total_vectors: records.len() as u64,
            creation_time: chrono::Utc::now(),
        })
    }

    // ============================================================================
    // PERFORMANCE OPTIMIZATION METHODS - DELEGATING TO UNIFIED MODULES
    // ============================================================================

    /// Fast read optimization using memory-mapped Parquet files (delegates to universal optimizer)
    async fn mmap_parquet_file(&self, file_path: &str) -> Result<Vec<u8>> {
        // Use universal optimizer's memory mapping functionality
        if let Some(mmap) = self
            .universal_optimizer
            .get_memory_mapped_file(file_path)
            .await?
        {
            Ok(mmap.to_vec())
        } else {
            // Fallback to regular file reading for cloud storage
            self.universal_optimizer
                .read_data_optimized(file_path)
                .await
        }
    }

    /// Columnar I/O optimization with parallel column reads (delegates to universal optimizer)
    async fn parallel_column_read(
        &self,
        file_path: &str,
        column_indices: &[usize],
    ) -> Result<Vec<Vec<u8>>> {
        // Use universal optimizer for parallel operations
        let optimizer = self.universal_optimizer.clone();
        let file_path_owned = file_path.to_string();
        let read_operations: Vec<_> = column_indices
            .iter()
            .map(|&column_idx| {
                let file_path = file_path_owned.clone();
                let optimizer_clone = optimizer.clone();
                async move {
                    // Simulate column-specific read (in production, use actual column reader)
                    optimizer_clone
                        .read_data_optimized(&format!("{}:col:{}", file_path, column_idx))
                        .await
                }
            })
            .collect();

        let results = self
            .universal_optimizer
            .parallel_operations(read_operations, |operation| operation)
            .await?;

        // Unwrap the nested Results
        let mut unwrapped_results = Vec::new();
        for res in results {
            match res {
                Ok(Ok(data)) => unwrapped_results.push(data),
                Ok(Err(e)) => return Err(anyhow::anyhow!("Column read failed: {}", e)),
                Err(e) => return Err(anyhow::anyhow!("Column read failed: {}", e)),
            }
        }

        Ok(unwrapped_results)
    }

    /// Storage tier optimization for Parquet files based on access patterns (delegates to universal optimizer)
    async fn optimize_parquet_storage_tier(
        &self,
        file_path: &str,
        _row_group_stats: &super::hierarchical_stats::EnhancedRowGroupStats,
    ) -> Result<DataFreshnessTier> {
        // Use common utility for consistent vector size estimation
        // Default configuration since NovaEngine doesn't have config field
        let dimension = 1536; // Default dimension
        // Estimate storage size based on dimension and number of row groups
        // Use a reasonable estimate of vectors per row group (e.g., 10000)
        let estimated_vectors = 10000; // Default estimate for row group size
        let estimated_size = crate::storage::engines::core::ops::estimate_vector_storage_size(
            dimension,
            None, // No quantization config available
            estimated_vectors,
        );

        // Use universal optimizer's storage tier optimization
        let infrastructure_tier = self
            .universal_optimizer
            .optimize_storage_tier(file_path, estimated_size as usize)
            .await?;

        // Convert from filesystem::StorageTier to multi_tier_deduplication::StorageTier
        let tier = match infrastructure_tier {
            crate::storage::persistence::filesystem::FileStorageTier::Memory => {
                DataFreshnessTier::Unflushed
            }
            crate::storage::persistence::filesystem::FileStorageTier::NVMe => {
                DataFreshnessTier::Flushed
            }
            crate::storage::persistence::filesystem::FileStorageTier::SSD => {
                DataFreshnessTier::Flushed
            }
            _ => DataFreshnessTier::Compacted,
        };

        Ok(tier)
    }

    /// Compression optimization using unified compression module (delegates to universal optimizer)
    async fn compress_parquet_optimized(
        &self,
        data: &[u8],
        tier: DataFreshnessTier,
    ) -> Result<Vec<u8>> {
        // Convert from multi_tier_deduplication::StorageTier to filesystem::StorageTier
        let fs_tier = match tier {
            DataFreshnessTier::Unflushed => {
                crate::storage::persistence::filesystem::FileStorageTier::Memory
            }
            DataFreshnessTier::Flushed => {
                crate::storage::persistence::filesystem::FileStorageTier::NVMe
            }
            DataFreshnessTier::Compacted => {
                crate::storage::persistence::filesystem::FileStorageTier::SSD
            }
        };

        // Use universal optimizer's tier-aware compression
        self.universal_optimizer
            .compress_for_tier(data, fs_tier)
            .await
    }

    /// Distance computation using unified distance compute engine (delegates to universal optimizer)
    async fn compute_distances_unified(
        &self,
        query: &[f32],
        candidates: &[Vec<f32>],
        metric: DistanceMetric,
    ) -> Result<Vec<f32>> {
        // Use universal optimizer's hardware-accelerated distance computation
        self.universal_optimizer
            .compute_distances_accelerated(query, candidates, metric)
            .await
    }

    /// Row group prefetching optimization (delegates to universal optimizer)
    async fn prefetch_row_groups(
        &self,
        file_path: &str,
        row_group_indices: &[usize],
    ) -> Result<()> {
        let config = self.universal_optimizer.get_config();
        if !config.enable_prefetching {
            return Ok(());
        }

        // Generate row group URLs for prefetching
        let prefetch_count = (config.prefetch_size_mb / 10).min(row_group_indices.len()); // Assume ~10MB per row group
        let row_group_urls: Vec<String> = row_group_indices
            .iter()
            .take(prefetch_count)
            .map(|&idx| format!("{}:rg:{}", file_path, idx))
            .collect();

        // Use universal optimizer's prefetching capability
        self.universal_optimizer
            .prefetch_data(&row_group_urls)
            .await
    }

    /// Memory pool optimization for columnar operations (delegates to universal optimizer)
    async fn get_columnar_buffer(&self, size: usize) -> Result<Vec<f32>> {
        self.universal_optimizer
            .get_memory_buffer(size)
            .await
            .map_err(|e| anyhow::anyhow!("Failed to acquire columnar buffer: {}", e))
    }

    /// Write NOVA file to disk using StreamingParquetWriter with sidecar metadata
    async fn write_nova_file_to_disk(
        &self,
        nova_file: &NovaFile,
        file_path: &str,
        params: &FlushParameters,
        _collection_id: &str,
    ) -> Result<u64> {
        use super::nova_meta_collector::{NovaCollectorConfig, NovaMetadataCollector};
        use crate::storage::engines::core::formats::columnar::{
            hybrid_writer::{HybridParquetWriter, HybridWriterConfig},
            parquet_write_engine::ParquetWriterConfig,
        };

        // Get filterable columns from collection config (use proto type directly)
        let filterable_columns = params
            .collection_config
            .as_ref()
            .and_then(|c| c.config.as_ref())
            .map_or_else(
                || {
                    vec![crate::proto::proximadb_v1::FilterableColumnSpec {
                        name: FIELD_ID.to_string(),
                        data_type: crate::proto::proximadb_v1::FilterableDataType::FilterableString
                            as i32,
                        indexed: true,
                        supports_range: false,
                        estimated_cardinality: Some(1000000),
                    }]
                },
                |cfg| cfg.filterable_columns.clone(),
            );

        // Configure writer with NOVA-specific settings
        // Include both ID and filterable columns in bloom filters
        let mut bloom_columns = vec![FIELD_ID.to_string()];
        bloom_columns.extend(filterable_columns.iter().map(|c| c.name.clone()));

        let writer_config = ParquetWriterConfig {
            compression: parquet::basic::Compression::ZSTD(Default::default()),
            row_group_size: 50_000, // 50K vectors per row group
            write_batch_size: 10_000,
            enable_bloom_filters: true,
            bloom_filter_fpp: 0.01,    // 1% false positive rate
            bloom_filter_ndv: 1000000, // Expect up to 1M unique IDs
            enable_statistics: true,
            enable_page_index: true,
            enable_dictionary: true,
            quantization: crate::proto::proximadb_v1::QuantizationConfig::default(),
            id_less_storage: false, // Keep IDs for compatibility
            page_size: 8192,
            sort_columns: vec![], // No sorting for now
            filterable_metadata_columns: Some(
                filterable_columns.iter().map(|c| c.name.clone()).collect(),
            ),
            compression_level: None,
            max_records_per_file: None,
            target_file_size_bytes: None,
            enable_async_io: false,
        };

        // Create NOVA metadata collector for sidecar generation
        let nova_collector = NovaMetadataCollector::new(NovaCollectorConfig {
            row_groups_per_superblock: 10, // 10 row groups per SuperBlock
            compute_vector_stats: true,
            sample_rate: 0.1, // Sample 10% for expensive statistics
        });

        // Configure HybridParquetWriter for adaptive optimization
        let hybrid_config = HybridWriterConfig {
            base_config: writer_config,
            ..Default::default()
        };

        // Use HybridParquetWriter with integrated disk cache and metadata collection
        // This handles:
        // 1. Writing to temp file
        // 2. Collecting metadata during write
        // 3. Finalizing the writer
        // 4. Uploading to cloud/local storage
        // 5. Populating disk cache for future reads
        // 6. Returning metadata collector for sidecar generation
        let (stats, collector) = HybridParquetWriter::write_with_cache(
            &params.vector_records,
            nova_file.metadata.dimension,
            hybrid_config,
            file_path,
            &self.filesystem,
            Some(filterable_columns),
            Some(Box::new(nova_collector)),
        )
        .await?;

        let bytes_written = stats.file_size;

        // Write sidecar metadata file if collector has data
        if let Some(collector) = collector {
            let sidecar_path = format!("{}.{}", file_path, collector.sidecar_extension());
            let sidecar_data = collector.serialize_metadata()?;

            // Write sidecar using filesystem (this also gets cached)
            let fs = self
                .filesystem
                .get_filesystem(&self.determine_fs_url(file_path))?;
            fs.write(&sidecar_path, &sidecar_data, None).await?;

            info!(
                "NOVA: Wrote sidecar metadata ({} bytes) to {} with disk cache",
                sidecar_data.len(),
                sidecar_path
            );
        }

        debug!(
            "NOVA: Wrote {} records to {} with disk cache ({}MB)",
            stats.total_records,
            file_path,
            bytes_written / 1024 / 1024
        );

        info!(
            "NOVA: Successfully wrote {} bytes to {} with {} row groups",
            bytes_written, file_path, stats.total_row_groups
        );
        Ok(bytes_written)
    }

    /// Helper method to get file size in GB
    async fn get_file_size_gb(&self, file_path: &str) -> Result<f32> {
        let metadata = tokio::fs::metadata(file_path).await?;
        Ok(metadata.len() as f32 / (1024.0 * 1024.0 * 1024.0))
    }

    /// Convert VectorRecords to Arrow RecordBatch
    fn vectors_to_record_batch(
        &self,
        records: &[VectorRecord],
        schema: &Arc<arrow_schema::Schema>,
    ) -> Result<arrow_array::RecordBatch> {
        use arrow_array::builder::*;
        use arrow_array::builder::{FixedSizeBinaryBuilder, FixedSizeListBuilder, Int8Builder};
        use std::sync::Arc;

        // Build arrays for each field
        let mut id_builder = StringBuilder::new();

        // Get dimension from schema for the vector field
        let dimension =
            if let arrow_schema::DataType::FixedSizeList(_, dim) = schema.fields()[1].data_type() {
                *dim as usize
            } else {
                // Fallback: use first record's vector dimension
                records.first().map_or(0, |r| r.vector.len())
            };

        // Build vector column as FixedSizeList
        let values_builder = Float32Builder::new();
        let mut vector_builder = FixedSizeListBuilder::new(values_builder, dimension as i32);

        let mut timestamp_builder = Int64Builder::new();
        let mut version_builder = UInt32Builder::new();

        // Check if quantization fields are present in schema (they would be after the 4 core fields)
        let mut quantization_field_count = 0;
        for field in schema.fields().iter().skip(4) {
            if field.name().starts_with("vector_")
                || field.name() == "int8_scale"
                || field.name() == "int8_zero_point"
            {
                quantization_field_count += 1;
            } else {
                break; // Stop when we hit the first non-quantization field
            }
        }

        // Build metadata columns dynamically based on schema (skip core + quantization fields)
        let mut metadata_builders: Vec<Box<dyn arrow_array::builder::ArrayBuilder>> = Vec::new();
        for field_idx in (4 + quantization_field_count)..schema.fields().len() {
            let field = &schema.fields()[field_idx];
            let builder: Box<dyn arrow_array::builder::ArrayBuilder> = match field.data_type() {
                arrow_schema::DataType::Utf8 => Box::new(StringBuilder::new()),
                arrow_schema::DataType::Int64 => Box::new(Int64Builder::new()),
                arrow_schema::DataType::Float64 => Box::new(Float64Builder::new()),
                arrow_schema::DataType::Boolean => Box::new(BooleanBuilder::new()),
                _ => Box::new(StringBuilder::new()), // Default to string
            };
            metadata_builders.push(builder);
        }

        for record in records {
            // ID column
            id_builder.append_value(&record.id);

            // Vector column as FixedSizeList
            let values_builder = vector_builder.values();
            for val in &record.vector {
                values_builder.append_value(*val);
            }
            vector_builder.append(true);

            // Timestamp column
            timestamp_builder.append_value(record.timestamp.unwrap_or(0));

            // Version column
            version_builder.append_option(record.version);

            // Metadata columns
            for (field_idx, builder) in metadata_builders.iter_mut().enumerate() {
                let field = &schema.fields()[field_idx + 4 + quantization_field_count];
                let field_name = field.name();

                // Get metadata value for this field
                let metadata_value = record.metadata.get(field_name);

                // Append value based on field type
                match field.data_type() {
                    arrow_schema::DataType::Utf8 => {
                        let string_builder = builder
                            .as_any_mut()
                            .downcast_mut::<StringBuilder>()
                            .ok_or_else(|| {
                            anyhow!("Failed to downcast metadata builder to StringBuilder")
                        })?;
                        if let Some(value) = metadata_value {
                            // TD-PROTO-2: JSONB decodes to compact JSON text
                            // instead of being dropped by the `_` wildcard.
                            // The decoded String needs an owned binding before
                            // it can be borrowed as &str below.
                            let jsonb_text = value.value.as_ref().and_then(|v| match v {
                                crate::proto::proximadb_v1::sql_value::Value::JsonbValue(b) => {
                                    // The string-only seam (round 6: was the
                                    // one bypass among string-only consumers).
                                    Some(
                                        proximadb_data_model::ProximaValue::jsonb_to_json_string_lossy(
                                            b,
                                        ),
                                    )
                                }
                                _ => None,
                            });
                            let borrowed = jsonb_text.as_deref().or_else(|| {
                                value.value.as_ref().and_then(|v| match v {
                                    crate::proto::proximadb_v1::sql_value::Value::StringValue(
                                        s,
                                    ) => Some(s.as_str()),
                                    _ => None,
                                })
                            });
                            if let Some(s) = borrowed {
                                string_builder.append_value(s);
                            } else {
                                string_builder.append_null();
                            }
                        } else {
                            string_builder.append_null();
                        }
                    }
                    arrow_schema::DataType::Int64 => {
                        let int_builder = builder
                            .as_any_mut()
                            .downcast_mut::<Int64Builder>()
                            .ok_or_else(|| {
                                anyhow!("Failed to downcast metadata builder to Int64Builder")
                            })?;
                        if let Some(value) = metadata_value {
                            if let Some(i) = value.value.as_ref().and_then(|v| match v {
                                crate::proto::proximadb_v1::sql_value::Value::Int64Value(i) => {
                                    Some(*i)
                                }
                                _ => None,
                            }) {
                                int_builder.append_value(i);
                            } else {
                                int_builder.append_null();
                            }
                        } else {
                            int_builder.append_null();
                        }
                    }
                    arrow_schema::DataType::Float64 => {
                        let float_builder = builder
                            .as_any_mut()
                            .downcast_mut::<Float64Builder>()
                            .ok_or_else(|| {
                            anyhow!("Failed to downcast metadata builder to Float64Builder")
                        })?;
                        if let Some(value) = metadata_value {
                            if let Some(f) = value.value.as_ref().and_then(|v| match v {
                                crate::proto::proximadb_v1::sql_value::Value::NumberValue(f) => {
                                    Some(*f)
                                }
                                _ => None,
                            }) {
                                float_builder.append_value(f);
                            } else {
                                float_builder.append_null();
                            }
                        } else {
                            float_builder.append_null();
                        }
                    }
                    arrow_schema::DataType::Boolean => {
                        let bool_builder = builder
                            .as_any_mut()
                            .downcast_mut::<BooleanBuilder>()
                            .ok_or_else(|| {
                                anyhow!("Failed to downcast metadata builder to BooleanBuilder")
                            })?;
                        if let Some(value) = metadata_value {
                            if let Some(b) = value.value.as_ref().and_then(|v| match v {
                                crate::proto::proximadb_v1::sql_value::Value::BoolValue(b) => {
                                    Some(*b)
                                }
                                _ => None,
                            }) {
                                bool_builder.append_value(b);
                            } else {
                                bool_builder.append_null();
                            }
                        } else {
                            bool_builder.append_null();
                        }
                    }
                    _ => {
                        // Default to string representation
                        let string_builder = builder
                            .as_any_mut()
                            .downcast_mut::<StringBuilder>()
                            .ok_or_else(|| {
                            anyhow!("Failed to downcast fallback metadata builder to StringBuilder")
                        })?;
                        string_builder.append_null();
                    }
                }
            }
        }

        // Create arrays
        let mut arrays: Vec<Arc<dyn arrow_array::Array>> = vec![
            Arc::new(id_builder.finish()),
            Arc::new(vector_builder.finish()),
            Arc::new(timestamp_builder.finish()),
            Arc::new(version_builder.finish()),
        ];

        // Add null arrays for quantization fields if present
        for field_idx in 4..(4 + quantization_field_count) {
            let field = &schema.fields()[field_idx];
            let null_array = match field.data_type() {
                arrow_schema::DataType::FixedSizeBinary(len) => {
                    let mut builder = FixedSizeBinaryBuilder::new(*len);
                    for _ in 0..records.len() {
                        builder.append_null();
                    }
                    Arc::new(builder.finish()) as Arc<dyn arrow_array::Array>
                }
                arrow_schema::DataType::Float32 => {
                    let mut builder = Float32Builder::new();
                    for _ in 0..records.len() {
                        builder.append_null();
                    }
                    Arc::new(builder.finish()) as Arc<dyn arrow_array::Array>
                }
                arrow_schema::DataType::Int8 => {
                    let mut builder = Int8Builder::new();
                    for _ in 0..records.len() {
                        builder.append_null();
                    }
                    Arc::new(builder.finish()) as Arc<dyn arrow_array::Array>
                }
                _ => {
                    // Default to null string array
                    let mut builder = StringBuilder::new();
                    for _ in 0..records.len() {
                        builder.append_null();
                    }
                    Arc::new(builder.finish()) as Arc<dyn arrow_array::Array>
                }
            };
            arrays.push(null_array);
        }

        // Add metadata arrays
        for mut builder in metadata_builders {
            arrays.push(builder.finish());
        }

        // Create record batch
        arrow_array::RecordBatch::try_new(schema.clone(), arrays)
            .map_err(|e| anyhow!("Failed to create record batch: {}", e))
    }

    /// Determine filesystem URL from path
    fn determine_fs_url(&self, path: &str) -> String {
        if path.starts_with("s3://")
            || path.starts_with("gs://")
            || path.starts_with("azure://")
            || path.starts_with("wasbs://")
        {
            path.to_string()
        } else {
            "file://".to_string()
        }
    }

    /// Check if we should use persistent quantization for this operation
    /// Returns true for collection-based operations with quantization enabled
    pub fn should_use_persistent_quantization(&self, params: &FlushParameters) -> bool {
        crate::compute::quantization::QuantizationSelector::should_use_persistent_quantization(
            params, "NOVA",
        )
    }

    /// Get the storage quantization engine for persistent collection operations
    pub fn get_storage_quantization_engine(
        &self,
    ) -> &Arc<crate::compute::quantization::storage_engine::StorageQuantizationEngine> {
        &self.storage_quantization_engine
    }

    /// Get the fallback quantization engine for stateless operations
    pub fn get_fallback_quantization_engine(
        &self,
    ) -> &Arc<crate::compute::quantization::quantization_engine::UnifiedQuantizationEngine> {
        &self.fallback_quantization_engine
    }

    /// Wrapper function for tests and benchmarks
    /// Converts legacy storage_url parameter to proper StorageQueryContext
    ///
    /// # Parameters
    /// - `collection_id`: Collection identifier
    /// - `storage_url`: Storage URL (can be full path with /data or base path)
    /// - `query_vector`: Query vector
    /// - `k`: Number of results to return
    pub async fn search_vectors(
        &self,
        collection_id: &str,
        storage_url: &str,
        query_vector: &[f32],
        k: usize,
    ) -> Result<Vec<crate::proto::proximadb_v1::SearchResult>> {
        info!(
            "🔍 NOVA Engine: search_vectors called - collection={}, storage_url={}, k={}",
            collection_id, storage_url, k
        );

        use crate::core::search::SearchParams;
        use crate::storage::traits::{StorageQueryContext, StorageQueryMetadata};

        let search_params = Arc::new(SearchParams {
            vector: Some(query_vector.to_vec()),
            top_k: Some(proximadb_search_types::top_k_limit::u16_top_k_hint(k)),
            ..SearchParams::default()
        });

        // Extract base_location from storage_url (tests/benchmarks often pass full path)
        // Production behavior: metadata.storage_path should be base_location
        let base_location = if storage_url.contains(&format!("/{}/data", collection_id)) {
            storage_url.replace(&format!("/{}/data", collection_id), "")
        } else {
            storage_url.to_string()
        };

        // Create minimal collection config for testing
        let collection = crate::proto::proximadb_v1::Collection {
            id: collection_id.to_string(),
            config: Some(crate::proto::proximadb_v1::CollectionConfig {
                name: collection_id.to_string(),
                dimension: query_vector.len() as u32,
                distance_metric: Some(crate::proto::proximadb_v1::DistanceMetric::Cosine as i32),
                storage_engine: Some(crate::proto::proximadb_v1::StorageEngine::Nova as i32),
                ..Default::default()
            }),
            storage_assignment: Some(crate::proto::proximadb_v1::StorageAssignment {
                base_location: base_location.clone(),
                primary_path: storage_url.to_string(),
                backup_paths: vec![],
                engine: crate::proto::proximadb_v1::StorageEngine::Nova as i32,
                engine_config: Default::default(),
                assigned_at: 0,
                ..Default::default()
            }),
            ..Default::default()
        };

        let collection = Arc::new(collection);

        let ctx = StorageQueryContext {
            search_params,
            collection,
            metadata: StorageQueryMetadata {
                collection_id: collection_id.to_string(),
                use_axis_indexes: false,
                has_quantization: false,
                storage_path: base_location, // Use base_location, not full path
                ..Default::default()
            },
            user_context: None,
            tenant_context: None,
        };

        let internal_results = self.search_vectors_unified(&ctx).await?;
        debug!(
            "search_vectors_unified returned {} results",
            internal_results.len()
        );

        // Convert OptimizedSearchRecord to SearchVectorRecord and wrap in SearchResult
        let search_records: Vec<crate::proto::proximadb_v1::SearchVectorRecord> = internal_results
            .into_iter()
            .map(|r| {
                let vector = r
                    .vector
                    .as_ref()
                    .map(|arc| (**arc).clone())
                    .unwrap_or_default();
                crate::proto::proximadb_v1::SearchVectorRecord {
                    id: r.id,
                    score: r.similarity.unwrap_or(r.score) as f64,
                    vector,
                    metadata: crate::core::search::results::proxima_map_to_sql(r.metadata.clone()),
                    version: None,
                    similarity: r.similarity,
                    timestamp: None,
                    source: r.source.map(|sc| match sc.data {
                        Some(crate::proto::proximadb_v1::source_content::Data::TextContent(
                            text,
                        )) => text,
                        Some(
                            crate::proto::proximadb_v1::source_content::Data::ExternalReference(
                                url,
                            ),
                        ) => url,
                        Some(crate::proto::proximadb_v1::source_content::Data::BinaryContent(
                            _,
                        )) => "[Binary Content]".to_string(),
                        None => "[Empty Content]".to_string(),
                    }),
                    expanded_context: r
                        .expanded_context
                        .iter()
                        .map(|sc| match &sc.data {
                            Some(
                                crate::proto::proximadb_v1::source_content::Data::TextContent(text),
                            ) => text.clone(),
                            Some(
                                crate::proto::proximadb_v1::source_content::Data::ExternalReference(
                                    url,
                                ),
                            ) => url.clone(),
                            Some(
                                crate::proto::proximadb_v1::source_content::Data::BinaryContent(_),
                            ) => "[Binary Content]".to_string(),
                            None => "[Empty Content]".to_string(),
                        })
                        .collect(),
                    semantic_similarity: None,
                    quantization_info: None,
                    engine_stats: std::collections::HashMap::new(),
                    index_path: None,
                }
            })
            .collect();

        // Wrap in SearchResult
        Ok(vec![crate::proto::proximadb_v1::SearchResult {
            results: search_records.clone(),
            total_found: search_records.len() as i64,
            collection_id: Some(collection_id.to_string()),
        }])
    }
}

#[async_trait]
impl UnifiedStorageFormat for NovaEngine {
    // =============================================================================
    // ENGINE IDENTIFICATION
    fn engine_name(&self) -> &'static str {
        "NOVA"
    }

    fn engine_version(&self) -> &'static str {
        "1.0.0" // Release 1 version
    }

    fn strategy(&self) -> crate::storage::traits::StorageFormatStrategy {
        crate::storage::traits::StorageFormatStrategy::Nova
    }

    /// Read ALL records of a collection from persisted Parquet files (Phase 8
    /// F1). Discovers `.parquet` files at the service-resolved `storage_url` and
    /// reads them via the columnar `UnifiedParquetReader` (returns canonical
    /// `ProximaRecord`s). WAL/memtable records are merged in by the service.
    async fn read_all_records(
        &self,
        collection_id: &str,
        storage_url: Option<&str>,
    ) -> Result<Vec<proximadb_records::ProximaRecord>> {
        let Some(storage_url) = storage_url else {
            return Ok(Vec::new());
        };
        let fs = self.filesystem.get_filesystem(storage_url)?;
        let mut files = Vec::new();
        for entry in
            crate::storage::common::segment_read::list_segments(fs.as_ref(), storage_url).await?
        {
            if !entry.metadata.is_directory && entry.url.ends_with(".parquet") {
                files.push(entry.url);
            }
        }
        if files.is_empty() {
            return Ok(Vec::new());
        }
        // UnifiedParquetReader wants a concrete UnifiedCachingFilesystem; build a
        // minimal one over the base fs (mirrors sst_reader.rs direct mode).
        let base_fs = self.filesystem.get_filesystem(storage_url)?;
        let caching = std::sync::Arc::new(
            crate::storage::persistence::filesystem::caching_filesystem::UnifiedCachingFilesystem::new(
                base_fs,
                collection_id.to_string(),
                "nova".to_string(),
            ),
        );
        let reader = crate::storage::engines::core::formats::columnar::UnifiedParquetReader::new(
            files,
            0,
            self.filesystem.clone(),
            caching,
            collection_id.to_string(),
            "nova".to_string(),
        )?;
        reader.read_all_records(0, None).await
    }

    // CORE OPERATIONS
    async fn do_flush(&self, params: &FlushParameters) -> Result<FlushResult> {
        // Delegate to modularized flush operations
        let result = self.flush_ops.flush(params).await?;

        // Index the just-flushed vectors into AXIS directly (ADR-078). This lives
        // in each engine's `do_flush` (not the trait default) so the traits layer
        // stays a pure consumer with no root-service dependency (root-crate
        // decomposition gap 4). Best-effort: errors are logged inside the hook,
        // never propagated — the flush itself already succeeded.
        if result.success {
            crate::storage::common::axis_flush_hook::index_flushed_into_axis(
                self.axis_manager().cloned(),
                params,
                result.file_paths.clone(),
            )
            .await;
        }

        Ok(result)
    }

    /// NOVA's LSM bulk-load override (Phase 2F-b).
    ///
    /// Bypasses WAL + memtable entirely: the queue drainer hands us a
    /// pre-sorted batch, and we write a single Parquet file directly
    /// through `flush_ops.flush()` — the SAME writer the normal flush
    /// path uses for memtable-to-disk promotion. Because the writer is
    /// already record-shape-aware (`Vec<ProximaRecord>` in,
    /// VectorRecord-on-the-fly conversion + Parquet out), no engine
    /// refactor was needed — the trait method just builds a synthetic
    /// `FlushParameters` and delegates.
    ///
    /// Returns `used_engine_specific_path = true` so the caller's
    /// `BulkLoader` knows it doesn't need the per-record WAL fallback.
    async fn ingest_sorted_segment(
        &self,
        collection_id: &str,
        base_path: &str,
        records: Vec<proximadb_records::ProximaRecord>,
    ) -> Result<crate::storage::traits::SegmentIngestResult> {
        use crate::storage::engines::core::ops::bulk_ingest::{
            build_bulk_flush_parameters, empty_segment_result, segment_result_from_flush,
        };

        let count = records.len();
        if count == 0 {
            return Ok(empty_segment_result(collection_id));
        }

        let params = build_bulk_flush_parameters(collection_id, base_path, records, "NOVA")?;
        let flush_result = self.flush_ops.flush(&params).await?;
        Ok(segment_result_from_flush(
            collection_id,
            count,
            &flush_result,
            "nova",
        ))
    }

    async fn do_compact(&self, params: &CompactionParameters) -> Result<CompactionResult> {
        // Delegate to modularized compaction operations
        self.compaction_ops.compact(params).await
    }

    async fn collection_stats(
        &self,
        _collection_id: &str,
    ) -> Result<crate::storage::traits::CollectionStats> {
        let stats = self.statistics.read().await;
        let total_bytes = stats.total_storage_bytes;
        let collection_count = stats.collection_count as u64;

        // Estimate per-collection row count from total storage and collection count
        let per_collection_bytes = total_bytes
            .checked_div(collection_count)
            .unwrap_or(total_bytes);

        // NOVA uses columnar Parquet: avg ~256 bytes per vector after compression
        let avg_record_bytes: u64 = 256;
        let estimated_row_count = if avg_record_bytes > 0 && per_collection_bytes > 0 {
            per_collection_bytes / avg_record_bytes
        } else {
            0
        };

        Ok(crate::storage::traits::CollectionStats {
            row_count: estimated_row_count,
            avg_vector_bytes: avg_record_bytes,
            engine_strategy: crate::storage::traits::StorageFormatStrategy::Nova,
            has_metadata_index: true, // NOVA has zone maps and bloom filters
            has_hnsw_index: false,
            total_bytes: per_collection_bytes,
            dimension: None,
            index_type: Some("zone_map".to_string()),
        })
    }

    async fn collect_engine_metrics(&self) -> Result<HashMap<String, serde_json::Value>> {
        let mut metrics = HashMap::new();

        // Engine is stateless, so we report engine-level metrics only
        metrics.insert("engine_type".to_string(), serde_json::json!("NOVA"));
        metrics.insert("columnar_engine".to_string(), serde_json::json!(true));

        // Deferred: Collect actual metrics from storage when needed
        let total_files = 0;
        let total_row_groups = 0;
        metrics.insert(
            "total_parquet_files".to_string(),
            serde_json::json!(total_files),
        );
        metrics.insert(
            "total_row_groups".to_string(),
            serde_json::json!(total_row_groups),
        );
        let stats = self.statistics.read().await;
        // Use existing fields instead of non-existent ones
        metrics.insert(
            "pending_flushes".to_string(),
            serde_json::json!(stats.pending_flushes),
        );
        metrics.insert(
            "pending_compactions".to_string(),
            serde_json::json!(stats.pending_compactions),
        );
        // Hardware info
        metrics.insert(
            "simd_backend".to_string(),
            serde_json::json!(format!("{:?}", self.hardware.cpu)),
        );
        metrics.insert("columnar_optimization".to_string(), serde_json::json!(true));
        Ok(metrics)
    }

    async fn vector_by_id(
        &self,
        collection_id: &str,
        base_path: &str,
        vector_id: &str,
    ) -> Result<Option<proximadb_records::ProximaRecord>> {
        let ids = [vector_id.to_string()];
        Ok(self
            .point_lookup(collection_id, base_path, &ids, None)
            .await?
            .pop())
    }

    /// One listing for all of `ids`, and a second if a compaction removes a listed
    /// file meanwhile; each file's footer and id column are read once per listing.
    async fn point_lookup(
        &self,
        collection_id: &str,
        base_path: &str,
        ids: &[String],
        _identity: Option<crate::core::stable_id::CollectionIdentity>,
    ) -> Result<Vec<proximadb_records::ProximaRecord>> {
        let wanted: HashSet<&str> = ids.iter().map(String::as_str).collect();
        debug!(
            "NOVA point read: collection={}, base_path={}, ids={}",
            collection_id,
            base_path,
            wanted.len()
        );

        // Point read over this collection's flushed Parquet files. This was
        // previously a `Ok(None)` placeholder, then (post-#1743) a naive
        // first-match scan via `UnifiedParquetReader::read_all_records` —
        // that reader excludes `version`/`expires_at` from the `ProximaRecord`s
        // it builds (see columnar_reader.rs), so it can't be used for MVCC
        // resolution or dead-record filtering. This reads the raw Arrow
        // columns directly instead, mirroring the pattern VIPER's own
        // point-read and the former shared compaction dedup (since removed)
        // used —
        // NOT VIPER's dead-record check itself, which has its own bugs (see
        // TD-DSEFF-2): it compares the millisecond `expires_at` column
        // against `timestamp_micros()` (1000x unit mismatch) and skips
        // candidates mid-scan rather than resolving MVCC first, so a
        // tombstone can lose to a stale live version instead of shadowing it.
        let data_dir = format!("{}/{}/data", base_path, collection_id);
        crate::storage::common::segment_read::retry_missing_segment(|| {
            self.lookup_in_listed_files(&data_dir, &wanted)
        })
        .await
    }

    async fn search_vectors_unified(
        &self,
        ctx: &crate::storage::traits::StorageQueryContext,
    ) -> Result<Vec<crate::core::search::results::OptimizedSearchRecord>> {
        let collection_id = ctx.collection_id();
        let query_vector = ctx
            .query_vector()
            .ok_or_else(|| anyhow!("Query vector required for search"))?;
        let k = ctx.top_k();
        let filter_expression = ctx.search_params.filter_expression.as_ref();

        // ========================================================================
        // PHASE 0: TRY AXIS-BASED SEARCH FIRST (HNSW/IVF) - FASTEST PATH
        // ========================================================================
        // Use AXIS manager if available for O(log N) approximate search
        let exact_mode = matches!(ctx.search_params.search_mode, SearchMode::Exact);
        let has_axis_manager = self.axis_manager().is_some();
        if has_axis_manager {
            tracing::debug!("🔍 NOVA: AXIS manager is available for HNSW/IVF search");
        }

        if exact_mode {
            tracing::debug!("🎯 NOVA: SearchMode::Exact requested; skipping approximate AXIS path");
        } else if let Some(axis_manager) = self.axis_manager() {
            tracing::debug!(
                "🔍 NOVA: Attempting AXIS search for collection='{}', top_k={}, dimension={}",
                collection_id,
                k,
                query_vector.len()
            );

            // Convert filter expression to index format
            let index_filters = Self::convert_filter_to_index(filter_expression);

            // Build hybrid query for AXIS
            use proximadb_index_traits::{IndexHybridQuery, IndexVectorQuery};
            let hybrid_query = IndexHybridQuery {
                collection_id: collection_id.to_string(),
                vector_query: Some(IndexVectorQuery::Dense {
                    vector: query_vector.to_vec(),
                    similarity_threshold: 0.0, // Return all results up to k
                }),
                metadata_filters: index_filters,
                id_filters: Vec::new(),
                top_k: k,
                include_expired: false,
                search_effort: None,
            };

            // Execute AXIS query (HNSW or IVF based on index type)
            let axis_start = std::time::Instant::now();
            match axis_manager.query(hybrid_query).await {
                Ok(axis_results) => {
                    let axis_duration = axis_start.elapsed();
                    tracing::info!(
                        "✅ NOVA: AXIS search completed in {:?} - found {} candidates",
                        axis_duration,
                        axis_results.results.len()
                    );

                    // Convert AXIS results to OptimizedSearchRecord
                    let results: Vec<OptimizedSearchRecord> = axis_results
                        .results
                        .into_iter()
                        .take(k)
                        .map(|scored| OptimizedSearchRecord {
                            id: scored.vector_id.clone(),
                            vector_id: Some(scored.vector_id),
                            score: scored.similarity,
                            similarity: Some(scored.similarity),
                            vector: None, // AXIS doesn't return vectors by default
                            ..Default::default()
                        })
                        .collect();

                    // If we got results, return them
                    if !results.is_empty() {
                        return Ok(results);
                    }

                    tracing::debug!(
                        "⚠️ NOVA: AXIS returned no results, falling back to progressive columnar search"
                    );
                }
                Err(e) => {
                    tracing::debug!(
                        "⚠️ NOVA: AXIS search failed: {}, falling back to progressive columnar search",
                        e
                    );
                }
            }
        }

        // ========================================================================
        // PHASE 1: PROGRESSIVE COLUMNAR SEARCH (Fallback)
        // ========================================================================
        // Delegate to modularized search operations for progressive columnar search
        crate::storage::common::segment_read::retry_missing_segment(|| {
            self.search_ops.search_vectors_unified(ctx)
        })
        .await
    }

    // Old search implementation removed - using modularized search_operations.rs

    // OPTIONAL OPERATIONS
    async fn optimize(&self, collection_id: &str) -> Result<()> {
        info!("NOVA optimize: collection={}", collection_id);
        // Trigger compaction for optimization
        let params = CompactionParameters {
            full_target_segments: None,
            full: false,
            collection_id: Some(collection_id.to_string()),
            force: false,
            synchronous: true,
            hints: HashMap::new(),
            timeout_ms: Some(60000),
            priority: OperationPriority::Low,
            collection_config: None,
            estimated_input_size: 0,
        };
        self.do_compact(&params).await?;
        Ok(())
    }

    async fn get_statistics(&self) -> Result<EngineStatistics> {
        Ok(self.statistics.read().await.clone())
    }

    async fn health_check(&self) -> Result<EngineHealth> {
        Ok(EngineHealth {
            healthy: true,
            status: "Healthy".to_string(),
            last_check: chrono::Utc::now(),
            response_time_ms: 1.0,
            warnings: vec![],
            metrics: HashMap::new(),
            error_count: 0,
        })
    }

    fn supports_feature(&self, feature: &str) -> bool {
        matches!(
            feature,
            "id_lookup"
                | "similarity_search"
                | "columnar_search"
                | "quantization"
                | "compression"
                | "batch_operations"
                | "predicate_pushdown"
                | "projection"
        )
    }

    /// Engine-level RLS predicate (Tier 1 multi-tenant safety hardening).
    ///
    /// Mirrors the SST implementation at `src/storage/engines/sst/trait_impl.rs`.
    /// Extracts tenant_id from the query context so NOVA's scan iterator can
    /// apply row-level isolation without referencing application-layer middleware.
    fn rls_record_filter(
        &self,
        ctx: &crate::storage::traits::StorageQueryContext,
    ) -> Option<crate::storage::traits::RlsRecordPredicate> {
        crate::storage::traits::rls_predicate_from_ctx(ctx)
    }
}

impl crate::storage::traits::EngineFilesystemAccess for NovaEngine {
    fn get_filesystem_factory(
        &self,
    ) -> &crate::storage::persistence::filesystem::FilesystemFactory {
        &self.filesystem
    }
}

impl NovaFile {
    /// Load record at specific location
    pub fn load_record_at_location(
        &self,
        location: &crate::storage::engines::core::formats::columnar::id_index::ParquetLocation,
    ) -> Result<VectorRecord> {
        // In production, would load from Parquet row group
        Ok(VectorRecord {
            id: format!("vec_rg{}_row{}", location.row_group_id, location.row_offset),
            vector: vec![0.0; self.metadata.dimension],
            metadata: std::collections::HashMap::new(),
            timestamp: Some(0),
            updated_at: None,
            expires_at: None,
            version: None,
            source: None,
        })
    }
}

// Deferred: Fix columnar search config implementation when module is available
/*
impl crate::storage::engines::core::formats::columnar::columnar_search::ColumnarSearchConfig {
    /// Create from search parameters
    pub fn from_params(params: Option<&serde_json::Value>) -> Self {
        // Parse parameters or use defaults
        Self::default()
    }
}
*/

/// Implementation of UniversallyOptimized trait for NOVA engine
#[async_trait]
impl UniversallyOptimized for NovaEngine {
    /// Get the universal performance optimizer instance
    fn universal_optimizer(&self) -> &UniversalPerformanceOptimizer {
        &self.universal_optimizer
    }

    /// NOVA-specific optimization setup
    async fn setup_engine_optimizations(&self) -> Result<()> {
        // NOVA-specific optimizations for columnar storage
        info!("🔧 NOVA Engine: Setting up universal performance optimizations");

        // Initialize columnar-specific optimizations
        let config = self.universal_optimizer.get_config();
        debug!("   Cache size: {}MB", config.cache_size_mb);
        debug!("   Parallel operations: {}", config.parallel_operations);
        debug!("   Prefetching enabled: {}", config.enable_prefetching);
        debug!(
            "   Memory mapping enabled: {}",
            config.enable_memory_mapping
        );

        // NOVA is ready for columnar analytics operations
        info!("✅ NOVA Engine: Universal optimizations configured for columnar analytics");
        Ok(())
    }

    /// NOVA-specific performance metrics
    async fn collect_performance_metrics(&self) -> Result<HashMap<String, serde_json::Value>> {
        let mut metrics = HashMap::new();

        // Basic NOVA metrics
        let stats = self.statistics.read().await;
        metrics.insert(
            "nova_total_storage_bytes".to_string(),
            serde_json::Value::Number(serde_json::Number::from(stats.total_storage_bytes)),
        );
        metrics.insert(
            "nova_memory_usage_bytes".to_string(),
            serde_json::Value::Number(serde_json::Number::from(stats.memory_usage_bytes)),
        );
        metrics.insert(
            "nova_collection_count".to_string(),
            serde_json::Value::Number(serde_json::Number::from(stats.collection_count)),
        );
        metrics.insert(
            "nova_pending_flushes".to_string(),
            serde_json::Value::Number(serde_json::Number::from(stats.pending_flushes)),
        );

        // Universal optimizer metrics
        insert_universal_optimizer_metrics(&mut metrics, &self.universal_optimizer);

        Ok(metrics)
    }
}

// Helper methods for NovaEngine
impl NovaEngine {
    /// Get the AXIS manager if configured
    ///
    /// Returns the optional AXIS manager for HNSW/IVF-based search.
    /// When available, AXIS provides O(log N) approximate nearest neighbor search
    /// that is significantly faster than progressive columnar search.
    pub fn axis_manager(&self) -> Option<&Arc<dyn proximadb_index_traits::IndexEngine>> {
        self.axis_manager.as_ref()
    }

    /// Convert FilterExpression to Index MetadataFilter format (DTO)
    ///
    /// This helper converts our internal FilterExpression type to the
    /// IndexMetadataFilter DTO format for hybrid vector + metadata queries.
    fn convert_filter_to_index(
        filter_expression: Option<&proximadb_filter_expression::FilterExpression>,
    ) -> Vec<proximadb_index_traits::IndexMetadataFilter> {
        // Canonical converter (redundancy pass 3): the six per-engine copies
        // had drifted — only SST mapped Contains/StartsWith/EndsWith/Like/
        // Between. See proximadb_filter_expression::to_index_metadata_filters.
        proximadb_filter_expression::to_index_metadata_filters(filter_expression)
    }

    // Removed unnecessary helper methods - engines receive all params directly
    // No need for CollectionService, distance/quantization engines are already in the struct
}

// Additional helper methods for NovaEngine
impl NovaEngine {
    /// Fallback to direct search when orchestration fails
    #[allow(dead_code)]
    async fn fallback_to_direct_search(
        &self,
        _ctx: &crate::storage::traits::StorageQueryContext,
        collection_id: &str,
        storage_path: &str,
        _query_vector: &[f32],
        top_k: usize,
        distance_metric: proximadb_distance_kernel::DistanceMetric,
        _filter_expression: Option<&proximadb_filter_expression::FilterExpression>,
    ) -> Result<Vec<crate::core::search::results::OptimizedSearchRecord>> {
        tracing::warn!("🔄 NOVA: Falling back to direct search implementation");

        // Use the existing search implementation
        // Load files from storage
        let files = self
            .load_collection_files(collection_id, storage_path)
            .await?;
        let mut all_results = Vec::new();

        // Search each NOVA file using columnar optimization
        for _nova_file in &files {
            // Placeholder - would implement actual columnar search
            let results: Vec<(crate::proto::proximadb_v1::VectorRecord, f32)> = Vec::new();

            // Convert to search results
            for (record, score) in results {
                all_results.push((record, score));
            }
        }

        // Use bounded priority queue for efficient top-k selection
        let mut priority_queue = BoundedPriorityQueue::new(top_k);

        // Insert all results into bounded queue
        for (record, distance) in all_results {
            // Use SimilarityResult for proper normalization
            let similarity_result =
                proximadb_distance_kernel::SimilarityResult::new(distance, distance_metric);

            let search_record = OptimizedSearchRecord {
                id: record.id.clone(),
                vector_id: Some(record.id.clone()),
                score: similarity_result.normalized_score,
                similarity: Some(similarity_result.normalized_score),
                vector: Some(Arc::new(record.vector.clone())),
                metadata: crate::core::search::results::sql_map_to_proxima(record.metadata.clone()),
                ..Default::default()
            };

            priority_queue.try_insert(search_record);
        }

        // Get sorted results from bounded queue
        let final_results = priority_queue.into_sorted_vec();

        // Return the results from bounded priority queue
        Ok(final_results)
    }
}

/// Check whether `rg_meta`'s Parquet column statistics for `FIELD_ID` allow
/// `vector_id` to exist in this row group. Fail-safe: returns `true` whenever
/// the file's column order is not `UNSIGNED`, statistics are absent or
/// deprecated (legacy signed `min`/`max`), or stats are non-ByteArray.
fn row_group_may_contain_id(
    file_metadata: &parquet::file::metadata::FileMetaData,
    rg_meta: &parquet::file::metadata::RowGroupMetaData,
    id_col_idx: Option<usize>,
    vector_id: &str,
) -> bool {
    let Some(col_idx) = id_col_idx else {
        return true;
    };
    if file_metadata.column_order(col_idx).sort_order() != parquet::basic::SortOrder::UNSIGNED {
        return true;
    }
    let col_chunk = rg_meta.column(col_idx);
    if col_chunk.column_descr().sort_order() != parquet::basic::SortOrder::UNSIGNED {
        return true;
    }
    let Some(stats) = col_chunk.statistics() else {
        return true;
    };
    if stats.is_min_max_deprecated()
        || !matches!(stats, parquet::file::statistics::Statistics::ByteArray(_))
    {
        return true;
    }
    let target = vector_id.as_bytes();
    if let Some(min_bytes) = stats.min_bytes_opt()
        && target < min_bytes
    {
        return false;
    }
    if let Some(max_bytes) = stats.max_bytes_opt()
        && target > max_bytes
    {
        return false;
    }
    true
}

/// Build a [`parquet::arrow::arrow_reader::RowSelection`] spanning the selected
/// row groups so Phase 2 decodes only the matching rows.
fn build_row_selection(
    metadata: &parquet::file::metadata::ParquetMetaData,
    matched_by_rg: &[(usize, Vec<usize>)],
) -> parquet::arrow::arrow_reader::RowSelection {
    use parquet::arrow::arrow_reader::{RowSelection, RowSelector};

    let mut selectors: Vec<RowSelector> = Vec::new();
    for (rg_idx, local_rows) in matched_by_rg {
        let rg_num_rows = metadata.row_group(*rg_idx).num_rows().max(0) as usize;
        let mut cursor = 0usize;
        for &row in local_rows {
            if row > cursor {
                selectors.push(RowSelector::skip(row - cursor));
            }
            if row >= cursor && row < rg_num_rows {
                selectors.push(RowSelector::select(1));
                cursor = row + 1;
            }
        }
        if rg_num_rows > cursor {
            selectors.push(RowSelector::skip(rg_num_rows - cursor));
        }
    }
    RowSelection::from(selectors)
}

fn id_column(batch: &arrow_array::RecordBatch) -> Result<&arrow_array::StringArray> {
    batch
        .column_by_name(FIELD_ID)
        .and_then(|column| arrow_array::Array::as_any(column).downcast_ref())
        .ok_or_else(|| anyhow!("Missing or invalid 'id' column"))
}

/// Extract the rows of `ids` from a decoded NOVA Arrow batch and
/// fold them into `newest` under the canonical MVCC newest-copy order.
fn extract_matching_records_from_batch(
    batch: &arrow_array::RecordBatch,
    ids: &HashSet<&str>,
    newest: &mut HashMap<
        String,
        (
            proximadb_records::ProximaRecord,
            proximadb_records::VersionKey,
        ),
    >,
) -> Result<()> {
    use arrow_array::{Array, Float32Array, Int64Array, StringArray, UInt32Array};

    let id_array = id_column(batch)?;

    for row_idx in 0..batch.num_rows() {
        if id_array.is_null(row_idx) || !ids.contains(id_array.value(row_idx)) {
            continue;
        }
        let timestamp = batch
            .column_by_name(FIELD_TIMESTAMP)
            .and_then(|c| c.as_any().downcast_ref::<Int64Array>())
            .filter(|a| !a.is_null(row_idx))
            .map_or(0, |a| a.value(row_idx));
        // NOVA's schema (schema_builder.rs) declares FIELD_VERSION
        // as UInt32, NOT Int64 — unlike VIPER's own factory schema,
        // which declares it Int8 (yet another VIPER unit/type
        // inconsistency, out of scope here per TD-DSEFF-2).
        let version: i64 = batch
            .column_by_name(FIELD_VERSION)
            .and_then(|c| c.as_any().downcast_ref::<UInt32Array>())
            .filter(|a| !a.is_null(row_idx))
            .map_or(0, |a| a.value(row_idx) as i64);
        let expires_at = batch
            .column_by_name(FIELD_EXPIRES_AT)
            .and_then(|c| c.as_any().downcast_ref::<Int64Array>())
            .and_then(|a| {
                if a.is_null(row_idx) {
                    None
                } else {
                    Some(a.value(row_idx))
                }
            });

        let vector_column = batch
            .column_by_name(FIELD_VECTOR_FP32)
            .ok_or_else(|| anyhow!("Missing 'vector_fp32' column"))?;
        // A null entry is a row without a vector (TD-NOVA-1).
        let vector: Vec<f32> = if vector_column.is_null(row_idx) {
            Vec::new()
        } else {
            list_row_values(vector_column, row_idx)
                .ok_or_else(|| anyhow!("Invalid 'vector_fp32' column"))?
                .as_any()
                .downcast_ref::<Float32Array>()
                .ok_or_else(|| anyhow!("Invalid vector values type"))?
                .values()
                .to_vec()
        };

        let updated_at = batch
            .column_by_name(FIELD_UPDATED_AT)
            .and_then(|c| c.as_any().downcast_ref::<Int64Array>())
            .filter(|a| !a.is_null(row_idx))
            .map_or(0, |a| a.value(row_idx));

        let source = batch
            .column_by_name(FIELD_SOURCE)
            .and_then(|c| c.as_any().downcast_ref::<StringArray>())
            .filter(|a| !a.is_null(row_idx))
            .map(|a| a.value(row_idx).to_string());

        let mut record = proximadb_records::ProximaRecord::from(VectorRecord {
            id: id_array.value(row_idx).to_string(),
            vector,
            metadata: HashMap::new(),
            timestamp: Some(timestamp),
            updated_at: Some(updated_at),
            expires_at,
            version: Some(version as u32),
            source,
        });
        record.props = props_column::decode(batch, row_idx)?;

        // The shared newest-copy order (TD-ENGINE-MVCC-1 /
        // TD-MVCC-ORDER-1), the same one search uses. This was
        // version-first, so a version-2 live copy beat a later
        // version-0 tombstone, and get-by-id returned a record that
        // search hides.
        let key = proximadb_records::VersionKey {
            updated_at_ns: if updated_at != 0 {
                updated_at.saturating_mul(1_000_000)
            } else {
                timestamp.saturating_mul(1_000_000)
            },
            tombstone: expires_at == Some(0),
            version: u64::try_from(version).unwrap_or(0),
        };
        if newest
            .get(&record.oid)
            .is_none_or(|(_, best_key)| key.supersedes(best_key))
        {
            newest.insert(record.oid.clone(), (record, key));
        }
    }

    Ok(())
}

impl NovaEngine {
    /// The live rows of `wanted` in the files that `data_dir` lists now. A listed
    /// file that is gone is a `FilesystemError::NotFound`.
    async fn lookup_in_listed_files(
        &self,
        data_dir: &str,
        wanted: &HashSet<&str>,
    ) -> Result<Vec<proximadb_records::ProximaRecord>> {
        let fs = self.filesystem.get_filesystem(data_dir)?;
        // A failure is material: swallowing it could make an older file look
        // like the MVCC winner.
        let entries =
            crate::storage::common::segment_read::list_segments(fs.as_ref(), data_dir).await?;
        let files: Vec<String> = entries
            .into_iter()
            .filter(|e| !e.metadata.is_directory && e.name.ends_with(".parquet"))
            .map(|e| format!("{}/{}", data_dir, e.name))
            .collect();

        // Resolve MVCC winner across ALL candidate rows in ALL files before
        // any liveness check — a delete is itself a newer version and must
        // be able to shadow an older live one (CLAUDE.md invariant 16d).
        // (record, its position in the shared newest-copy order), by id
        let mut newest: HashMap<
            String,
            (
                proximadb_records::ProximaRecord,
                proximadb_records::VersionKey,
            ),
        > = HashMap::new();
        for file_path in &files {
            let file_fs = self.filesystem.get_filesystem(file_path)?;
            let scanned =
                scan_nova_parquet_for_ids(file_fs.clone(), file_path, wanted, &mut newest).await;
            if let Err(error) = scanned {
                // The Parquet reader does not keep the kind of an error at every
                // step, so the store is asked whether the file is gone.
                if matches!(file_fs.exists(file_path).await, Ok(false)) {
                    return Err(
                        crate::storage::persistence::filesystem::FilesystemError::NotFound(
                            file_path.clone(),
                        )
                        .into(),
                    );
                }
                return Err(error);
            }
        }

        // Do not use the global vector cache here: NOVA's flush path has no
        // version-aware invalidation, so an ID-only key can hide a newer MVCC
        // version or tombstone indefinitely.
        let now_ns = chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0);
        Ok(newest
            .into_values()
            .map(|(record, _)| record)
            .filter(|record| !record.is_dead(now_ns))
            .collect())
    }
}

/// Footer-first, ranged point-read over a single NOVA Parquet file:
///
/// 1. Reads only the Parquet footer via [`FileSystemParquetReader`].
/// 2. Prunes row groups whose `"id"` column statistics exclude every one of `ids`.
/// 3. Phase 1: reads only the projected `"id"` column of surviving row groups
///    to locate matching `(row_group, local_row)` coordinates without decoding
///    heavy `vector_fp32` buffers.
/// 4. Phase 2: decodes only matching row groups and rows (via `RowSelection`)
///    and folds them into `newest` under the canonical MVCC order.
async fn scan_nova_parquet_for_ids(
    file_fs: Arc<dyn proximadb_storage_filesystem_types::FileSystem>,
    file_path: &str,
    ids: &HashSet<&str>,
    newest: &mut HashMap<
        String,
        (
            proximadb_records::ProximaRecord,
            proximadb_records::VersionKey,
        ),
    >,
) -> Result<()> {
    use arrow_array::Array;
    use futures::StreamExt;
    use parquet::arrow::{ParquetRecordBatchStreamBuilder, ProjectionMask};

    let mut reader =
        crate::storage::persistence::filesystem::parquet_async_reader::FileSystemParquetReader::new(
            file_fs, file_path,
        );
    let metadata = reader.load_metadata(None).await.map_err(|e| {
        anyhow!(
            "NOVA point read could not read candidate file '{}': {}",
            file_path,
            e
        )
    })?;

    if metadata.num_row_groups() == 0 {
        return Ok(());
    }

    let id_col_idx = metadata
        .file_metadata()
        .schema_descr()
        .columns()
        .iter()
        .position(|col| col.path().parts() == [FIELD_ID]);
    if id_col_idx.is_none() {
        return Err(anyhow!("Missing or invalid 'id' column"));
    }

    let file_metadata = metadata.file_metadata();
    let candidate_row_groups: Vec<usize> = metadata
        .row_groups()
        .iter()
        .enumerate()
        .filter(|(_, rg)| {
            ids.iter()
                .any(|id| row_group_may_contain_id(file_metadata, rg, id_col_idx, id))
        })
        .map(|(rg_idx, _)| rg_idx)
        .collect();
    if candidate_row_groups.is_empty() {
        return Ok(());
    }

    // Phase 1: project ONLY the "id" column over surviving row groups so heavy
    // float vectors are never fetched for row groups that hold none of `ids`.
    let id_builder = ParquetRecordBatchStreamBuilder::new(reader.clone())
        .await
        .map_err(|e| {
            anyhow!(
                "NOVA point read could not decode candidate file '{}': {}",
                file_path,
                e
            )
        })?;
    let id_mask = ProjectionMask::columns(id_builder.parquet_schema(), [FIELD_ID]);
    let mut id_stream = id_builder
        .with_row_groups(candidate_row_groups.clone())
        .with_projection(id_mask)
        .build()?;

    let mut rg_ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(candidate_row_groups.len());
    let mut offset = 0usize;
    for &rg_idx in &candidate_row_groups {
        let count = metadata.row_group(rg_idx).num_rows().max(0) as usize;
        rg_ranges.push((rg_idx, offset, offset + count));
        offset += count;
    }

    let mut matched_by_rg: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut global_row = 0usize;
    let mut rg_cursor = 0usize;

    while let Some(batch_res) = id_stream.next().await {
        let batch = batch_res?;
        let id_array = id_column(&batch)?;
        for row_idx in 0..batch.num_rows() {
            let row_pos = global_row + row_idx;
            if !id_array.is_null(row_idx) && ids.contains(id_array.value(row_idx)) {
                while rg_cursor < rg_ranges.len() && row_pos >= rg_ranges[rg_cursor].2 {
                    rg_cursor += 1;
                }
                if let Some(&(rg_idx, rg_start, _)) = rg_ranges.get(rg_cursor) {
                    let local_row = row_pos - rg_start;
                    if let Some((last_rg, rows)) = matched_by_rg.last_mut()
                        && *last_rg == rg_idx
                    {
                        rows.push(local_row);
                    } else {
                        matched_by_rg.push((rg_idx, vec![local_row]));
                    }
                }
            }
        }
        global_row += batch.num_rows();
    }

    if matched_by_rg.is_empty() {
        return Ok(());
    }

    // Phase 2: fetch and decode ONLY the matching row groups and row indices.
    let matched_row_groups: Vec<usize> = matched_by_rg.iter().map(|(rg_idx, _)| *rg_idx).collect();
    let row_selection = build_row_selection(&metadata, &matched_by_rg);
    let full_builder = ParquetRecordBatchStreamBuilder::new(reader)
        .await
        .map_err(|e| {
            anyhow!(
                "NOVA point read could not decode candidate file '{}': {}",
                file_path,
                e
            )
        })?;
    let mut full_stream = full_builder
        .with_row_groups(matched_row_groups)
        .with_row_selection(row_selection)
        .build()?;

    while let Some(batch_res) = full_stream.next().await {
        let batch = batch_res?;
        extract_matching_records_from_batch(&batch, ids, newest)
            .map_err(|error| crate::storage::engines::segment_error(file_path, error))?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every property is read back as it was written, by every reader of a NOVA segment, with
    /// each key as plain property and as filterable column of each type.
    #[tokio::test]
    async fn every_reader_returns_every_property() {
        use crate::proto::proximadb_v1::{FilterableColumnSpec, FilterableDataType as Declared};
        use crate::storage::engines::core::formats::columnar;
        use crate::storage::persistence::filesystem::{FilesystemConfig, FilesystemFactory};
        use proximadb_records::{EmbeddingCell, ProximaRecord, ProximaTree};

        let _ = proximadb_hardware::hardware_capabilities();
        let props = proximadb_records::test_support::every_property();
        let row = |id: &str, vector: Option<f32>, props: &ProximaTree| ProximaRecord {
            oid: id.to_string(),
            origin: Some("import".to_string()),
            created_at_ns: 5_000_000,
            updated_at_ns: 7_000_000,
            embeddings: vector
                .map(|x| EmbeddingCell::new_fp32("default", "vector", 2, vec![x, 1.0]))
                .into_iter()
                .collect(),
            props: props.clone(),
            ..Default::default()
        };
        let rows = [
            row("full", Some(1.0), &props),
            row("no-vector", None, &props),
            row("no-properties", Some(2.0), &ProximaTree::new()),
        ];
        let factory = FilesystemFactory::create(FilesystemConfig::default()).await;
        let factory = Arc::new(factory.unwrap());
        let dir = tempfile::tempdir().unwrap();
        for declared in [
            None,
            Some(Declared::FilterableString),
            Some(Declared::FilterableInteger),
            Some(Declared::FilterableFloat),
            Some(Declared::FilterableBoolean),
            Some(Declared::FilterableDatetime),
        ] {
            let columns = declared.map(|declared| {
                let column = |name: &String| FilterableColumnSpec {
                    name: name.clone(),
                    data_type: declared as i32,
                    ..Default::default()
                };
                props.keys().map(column).collect::<Vec<_>>()
            });
            let path = format!("{}/{declared:?}.parquet", dir.path().display());
            let mut writer = columnar::StreamingParquetWriter::with_filesystem_factory(
                &path,
                2,
                Default::default(),
                columns.as_deref(),
                factory.clone(),
                columnar::hybrid_writer::root_quantization_engine(),
            )
            .unwrap();
            writer.write_batch(&rows).await.unwrap();
            std::fs::write(&path, writer.finalize().await.unwrap().1).unwrap();

            let same = |reader: &str, id: &str, read: &ProximaTree| {
                let wrote = &rows.iter().find(|r| r.oid == id).unwrap().props;
                let mut wrong: Vec<_> = wrote
                    .iter()
                    .filter(|(key, node)| read.get(*key) != Some(*node))
                    .map(|(key, node)| format!("{key}: {node:.60?}, read {:.60?}", read.get(key)))
                    .collect();
                let more = read.iter().filter(|(key, _)| !wrote.contains_key(*key));
                wrong.extend(more.map(|(key, node)| format!("{key}: only read, {node:.60?}")));
                wrong.sort();
                assert!(wrong.is_empty(), "{reader}, {declared:?}, {id}: {wrong:#?}");
            };

            let fs = factory.get_filesystem("file://").unwrap();
            let ids = rows.iter().map(|row| row.oid.as_str()).collect();
            let mut found = HashMap::new();
            scan_nova_parquet_for_ids(fs, &path, &ids, &mut found)
                .await
                .unwrap();
            assert_eq!(found.len(), rows.len());
            for (id, (record, _)) in &found {
                same("by id", id, &record.props);
            }
            let ranged = super::super::nova_ranged_reader::read_selected_row_groups(&path, &[0]);
            let ranged = ranged.await.unwrap().unwrap();
            assert_eq!(ranged.len(), rows.len());
            for read in &ranged {
                same("ranged", &read.oid, &read.props);
            }
            let cached = crate::storage::persistence::filesystem::UnifiedCachingFilesystem::new(
                factory.get_filesystem("file://").unwrap(),
                "c".to_string(),
                "test".to_string(),
            );
            let reader = columnar::UnifiedParquetReader::new(
                vec![path.clone()],
                2,
                factory.clone(),
                Arc::new(cached),
                "c".to_string(),
                "test".to_string(),
            )
            .unwrap();
            let read = reader.read_all_records(0, None).await.unwrap();
            assert_eq!(read.len(), rows.len());
            for read in &read {
                same("scan", &read.oid, &read.props);
            }

            // A segment of an earlier release has lost properties, so every reader refuses it.
            let batches = std::fs::File::open(&path).unwrap();
            let batches =
                parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(batches);
            let mut old = batches.unwrap().build().unwrap().next().unwrap().unwrap();
            let at = old.schema().index_of("props_msgpack").unwrap();
            old.remove_column(at);
            let file = std::fs::File::create(&path).unwrap();
            let mut writer =
                parquet::arrow::ArrowWriter::try_new(file, old.schema(), None).unwrap();
            writer.write(&old).unwrap();
            writer.close().unwrap();
            let fs = factory.get_filesystem("file://").unwrap();
            let ids = HashSet::from(["full"]);
            let by_id = scan_nova_parquet_for_ids(fs, &path, &ids, &mut HashMap::new()).await;
            let ranged = super::super::nova_ranged_reader::read_selected_row_groups(&path, &[0]);
            for error in [
                by_id.unwrap_err(),
                ranged.await.unwrap_err(),
                reader.read_all_records(0, None).await.unwrap_err(),
            ] {
                let error = error.to_string();
                assert!(error.contains("load the data again"), "{error}");
                assert!(error.contains(&path), "{error}");
            }
        }
    }

    #[tokio::test]
    async fn test_nova_engine_creation() {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init
        let engine = NovaEngine::new().await.unwrap();
        assert_eq!(engine.format_name(), "NOVA");
        assert_eq!(engine.format_version(), "1.0.0");
    }

    #[tokio::test]
    async fn test_nova_feature_support() {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init
        let engine = NovaEngine::new().await.unwrap();
        assert!(engine.supports_feature("id_lookup"));
        assert!(engine.supports_feature("columnar_search"));
        assert!(engine.supports_feature("predicate_pushdown"));
        assert!(engine.supports_feature("projection"));
        assert!(!engine.supports_feature("unknown_feature"));
    }

    /// A segment that was listed and then deleted is an error the caller can
    /// recognise, never a file to skip.
    #[tokio::test]
    async fn a_missing_segment_is_an_error() {
        use crate::storage::persistence::filesystem::{
            FilesystemError, caching_filesystem::UnifiedCachingFilesystem,
        };
        let engine = NovaEngine::new().await.unwrap();
        let dir = tempfile::tempdir().unwrap();
        let gone = format!("file://{}/gone.parquet", dir.path().display());
        let reader = crate::storage::engines::core::formats::columnar::UnifiedParquetReader::new(
            vec![gone.clone()],
            2,
            engine.filesystem.clone(),
            Arc::new(UnifiedCachingFilesystem::new(
                engine.filesystem.get_filesystem(&gone).unwrap(),
                "c".to_string(),
                "nova".to_string(),
            )),
            "c".to_string(),
            "nova".to_string(),
        )
        .unwrap();
        let error = reader.read_all_records(0, None).await.unwrap_err();
        assert!(
            error
                .downcast_ref::<FilesystemError>()
                .is_some_and(FilesystemError::is_not_found),
            "{error:#}"
        );
    }

    struct NovaTestRow {
        id: String,
        vector: Vec<f32>,
        timestamp_ms: i64,
        updated_at_ms: i64,
        version: u32,
        expires_at_ms: Option<i64>,
    }

    fn write_nova_parquet_with_row_groups(
        path: &std::path::Path,
        rows: &[NovaTestRow],
        max_rows_per_group: usize,
    ) -> u64 {
        use arrow_array::builder::{Float32Builder, ListBuilder};
        use arrow_array::{Int64Array, RecordBatch, StringArray, UInt32Array};
        use arrow_schema::{DataType, Field, Schema};
        use parquet::arrow::ArrowWriter;
        use parquet::file::properties::{EnabledStatistics, WriterProperties};
        use proximadb_storage_common::columnar_constants::FIELD_PROPS_MSGPACK;

        let schema = Arc::new(Schema::new(vec![
            Field::new(FIELD_ID, DataType::Utf8, false),
            Field::new(
                FIELD_VECTOR_FP32,
                DataType::List(Arc::new(Field::new("item", DataType::Float32, true))),
                false,
            ),
            Field::new(FIELD_TIMESTAMP, DataType::Int64, false),
            Field::new(FIELD_UPDATED_AT, DataType::Int64, false),
            Field::new(FIELD_VERSION, DataType::UInt32, false),
            Field::new(FIELD_EXPIRES_AT, DataType::Int64, true),
            Field::new(FIELD_PROPS_MSGPACK, DataType::Binary, true),
        ]));

        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(max_rows_per_group))
            .set_statistics_enabled(EnabledStatistics::Chunk)
            .build();

        let file = std::fs::File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema.clone(), Some(props)).unwrap();

        for chunk in rows.chunks(max_rows_per_group) {
            let ids = StringArray::from_iter_values(chunk.iter().map(|r| r.id.as_str()));
            let mut list_builder = ListBuilder::new(Float32Builder::new());
            for row in chunk {
                for &v in &row.vector {
                    list_builder.values().append_value(v);
                }
                list_builder.append(true);
            }
            let vectors = list_builder.finish();
            let timestamps = Int64Array::from_iter_values(chunk.iter().map(|r| r.timestamp_ms));
            let updated_ats = Int64Array::from_iter_values(chunk.iter().map(|r| r.updated_at_ms));
            let versions = UInt32Array::from_iter_values(chunk.iter().map(|r| r.version));
            let expires_ats = Int64Array::from_iter(chunk.iter().map(|r| r.expires_at_ms));

            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(ids),
                    Arc::new(vectors),
                    Arc::new(timestamps),
                    Arc::new(updated_ats),
                    Arc::new(versions),
                    Arc::new(expires_ats),
                    Arc::new(arrow_array::BinaryArray::new_null(chunk.len())),
                ],
            )
            .unwrap();
            writer.write(&batch).unwrap();
            writer.flush().unwrap();
        }
        writer.close().unwrap();
        std::fs::metadata(path).unwrap().len()
    }

    #[tokio::test]
    async fn vector_by_id_ranged_read_prunes_row_groups_and_reads_far_less_than_file_size() {
        use crate::storage::persistence::filesystem::local::{LocalConfig, LocalFileSystem};
        use proximadb_storage_filesystem_types::FileSystem;
        use proximadb_storage_filesystem_types::counting::{CountingFileSystem, GetCounters};
        use std::sync::atomic::Ordering;

        let tmp = tempfile::tempdir().unwrap();
        let parquet_path = tmp.path().join("multi_rg.parquet");
        let path_str = parquet_path.to_string_lossy().to_string();

        // 10 row groups x 20 rows each, 512-dim distinct float vectors (~400 KB uncompressed).
        let dim = 512usize;
        let mut rows = Vec::with_capacity(200);
        for i in 0..200usize {
            let vector: Vec<f32> = (0..dim).map(|d| (i * dim + d) as f32 * 0.001).collect();
            rows.push(NovaTestRow {
                id: format!("vec_{i:04}"),
                vector,
                timestamp_ms: 1_000,
                updated_at_ms: 1_000,
                version: 1,
                expires_at_ms: None,
            });
        }
        let file_size = write_nova_parquet_with_row_groups(&parquet_path, &rows, 20);
        assert!(file_size > 200_000, "test file should be multi-hundred-KB");

        let local: Arc<dyn FileSystem> =
            Arc::new(LocalFileSystem::new(LocalConfig::default()).await.unwrap());
        let counters = Arc::new(GetCounters::default());
        let counting_fs: Arc<dyn FileSystem> =
            Arc::new(CountingFileSystem::new(local, counters.clone()));

        // Case 1: target in row group 7 (vec_0145) — only footer + RG 7 should be read.
        let mut best_match = HashMap::new();
        scan_nova_parquet_for_ids(
            counting_fs.clone(),
            &path_str,
            &HashSet::from(["vec_0145"]),
            &mut best_match,
        )
        .await
        .unwrap();
        let (record, _) = best_match
            .remove("vec_0145")
            .expect("vec_0145 must be found");
        assert_eq!(record.oid, "vec_0145");
        let vector = record.embeddings[0].values.to_fp32_owned();
        assert_eq!(vector.len(), dim);
        assert!((vector[0] - (145 * dim) as f32 * 0.001).abs() < 1e-5);
        assert_eq!(
            counters.full_reads.load(Ordering::Relaxed),
            0,
            "ranged point read must never issue full-file reads"
        );
        let hit_bytes = counters.bytes_read.load(Ordering::Relaxed);
        assert!(
            hit_bytes < file_size / 3,
            "expected bytes read ({hit_bytes}) << file size ({file_size}) when 9 of 10 row groups are pruned"
        );

        // Case 2: target outside every row group's [min, max] — zero column chunks read.
        counters.reset();
        let mut missing_match = HashMap::new();
        scan_nova_parquet_for_ids(
            counting_fs.clone(),
            &path_str,
            &HashSet::from(["vec_9999"]),
            &mut missing_match,
        )
        .await
        .unwrap();
        assert!(missing_match.is_empty());
        assert_eq!(counters.full_reads.load(Ordering::Relaxed), 0);
        let pruned_bytes = counters.bytes_read.load(Ordering::Relaxed);
        assert!(
            pruned_bytes < file_size / 5,
            "fully pruned miss ({pruned_bytes}) should read only the footer, not row groups ({file_size})"
        );

        // Case 3: target inside RG 5's [min, max] ("vec_0105_absent") — Phase 1 reads
        // only the "id" column and skips Phase 2 heavy vector decode completely.
        counters.reset();
        let mut in_range_miss = HashMap::new();
        scan_nova_parquet_for_ids(
            counting_fs,
            &path_str,
            &HashSet::from(["vec_0105_absent"]),
            &mut in_range_miss,
        )
        .await
        .unwrap();
        assert!(in_range_miss.is_empty());
        assert_eq!(counters.full_reads.load(Ordering::Relaxed), 0);
        let id_only_bytes = counters.bytes_read.load(Ordering::Relaxed);
        assert!(
            id_only_bytes < hit_bytes,
            "in-range miss ({id_only_bytes}) must avoid decoding vector_fp32 (hit read {hit_bytes} bytes)"
        );
    }

    #[tokio::test]
    async fn vector_by_id_ranged_read_preserves_mvcc_tombstone_and_ttl() {
        let _ = proximadb_hardware::hardware_capabilities();
        let engine = NovaEngine::new().await.unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let collection_id = "ranged_mvcc_coll";
        let data_dir = tmp.path().join(collection_id).join("data");
        std::fs::create_dir_all(&data_dir).unwrap();

        let now_ms = chrono::Utc::now().timestamp_millis();
        let past_ms = now_ms - 3_600_000;
        let future_ms = now_ms + 3_600_000;

        // File 1: older versions across multiple row groups.
        let file1_rows = vec![
            NovaTestRow {
                id: "aaa_filler".into(),
                vector: vec![0.0; 8],
                timestamp_ms: 1_000,
                updated_at_ms: 1_000,
                version: 1,
                expires_at_ms: None,
            },
            NovaTestRow {
                id: "live_updated".into(),
                vector: vec![1.0; 8],
                timestamp_ms: 1_000,
                updated_at_ms: 1_000,
                version: 1,
                expires_at_ms: None,
            },
            NovaTestRow {
                id: "tombstoned_id".into(),
                vector: vec![3.0; 8],
                timestamp_ms: 1_000,
                updated_at_ms: 1_000,
                version: 1,
                expires_at_ms: None,
            },
            NovaTestRow {
                id: "ttl_expired".into(),
                vector: vec![4.0; 8],
                timestamp_ms: 1_000,
                updated_at_ms: 1_000,
                version: 1,
                expires_at_ms: Some(past_ms),
            },
            NovaTestRow {
                id: "ttl_live".into(),
                vector: vec![5.0; 8],
                timestamp_ms: 1_000,
                updated_at_ms: 1_000,
                version: 1,
                expires_at_ms: Some(future_ms),
            },
        ];
        write_nova_parquet_with_row_groups(&data_dir.join("seg_0001.parquet"), &file1_rows, 2);

        // File 2: newer update for live_updated + newer tombstone for tombstoned_id.
        let file2_rows = vec![
            NovaTestRow {
                id: "bbb_filler".into(),
                vector: vec![0.0; 8],
                timestamp_ms: 2_000,
                updated_at_ms: 2_000,
                version: 1,
                expires_at_ms: None,
            },
            NovaTestRow {
                id: "live_updated".into(),
                vector: vec![2.0; 8],
                timestamp_ms: 1_000,
                updated_at_ms: 2_000,
                version: 2,
                expires_at_ms: None,
            },
            NovaTestRow {
                id: "tombstoned_id".into(),
                vector: vec![0.0; 8],
                timestamp_ms: 1_000,
                updated_at_ms: 2_000,
                version: 0, // newer updated_at tombstone must still shadow v1 live copy
                expires_at_ms: Some(0),
            },
        ];
        write_nova_parquet_with_row_groups(&data_dir.join("seg_0002.parquet"), &file2_rows, 2);

        let base = tmp.path().to_string_lossy().to_string();

        // Updated record returns newer MVCC winner (v2, vector [2.0; 8]).
        let updated = engine
            .vector_by_id(collection_id, &base, "live_updated")
            .await
            .unwrap()
            .expect("live_updated must be returned");
        assert_eq!(updated.record_version, 2);
        assert_eq!(updated.embeddings[0].values.to_fp32_owned(), vec![2.0; 8]);

        // Newer tombstone shadows older live record across files.
        assert!(
            engine
                .vector_by_id(collection_id, &base, "tombstoned_id")
                .await
                .unwrap()
                .is_none(),
            "tombstone must shadow older live record"
        );

        // TTL-expired record is filtered post-MVCC.
        assert!(
            engine
                .vector_by_id(collection_id, &base, "ttl_expired")
                .await
                .unwrap()
                .is_none(),
            "expired record must be filtered"
        );

        // Future TTL record is returned.
        let live = engine
            .vector_by_id(collection_id, &base, "ttl_live")
            .await
            .unwrap()
            .expect("future-TTL record must be returned");
        assert_eq!(live.embeddings[0].values.to_fp32_owned(), vec![5.0; 8]);

        // The same answers for several ids at once, one of them asked for twice.
        let ids = [
            "ttl_live",
            "tombstoned_id",
            "absent",
            "live_updated",
            "ttl_expired",
            "ttl_live",
        ]
        .map(str::to_string);
        let mut together: Vec<_> = engine
            .point_lookup(collection_id, &base, &ids, None)
            .await
            .unwrap()
            .into_iter()
            .map(|r| {
                (
                    r.oid,
                    r.record_version,
                    r.embeddings[0].values.to_fp32_owned(),
                )
            })
            .collect();
        together.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(
            together,
            [
                ("live_updated".to_string(), 2, vec![2.0; 8]),
                ("ttl_live".to_string(), 1, vec![5.0; 8]),
            ]
        );
    }

    /// The bytes of a segment that holds one row, `flushed`.
    fn one_row_segment() -> Vec<u8> {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let row = NovaTestRow {
            id: "flushed".into(),
            vector: vec![1.0; 8],
            timestamp_ms: 1_000,
            updated_at_ms: 1_000,
            version: 1,
            expires_at_ms: None,
        };
        write_nova_parquet_with_row_groups(tmp.path(), &[row], 2);
        std::fs::read(tmp.path()).unwrap()
    }

    /// An object store has no directories, so whether one exists says nothing
    /// about the files below it.
    #[tokio::test]
    async fn vector_by_id_finds_a_flushed_row_on_an_object_store() {
        use crate::storage::persistence::filesystem::object_store_fs::test_support::over_store;
        use crate::storage::persistence::filesystem::{FileSystem, FilesystemFactory};

        let fs = over_store(Arc::new(object_store::memory::InMemory::new()));
        let base = "s3://bucket/tenants/müller~1";
        fs.write(
            &format!("{base}/7/data/seg.parquet"),
            &one_row_segment(),
            None,
        )
        .await
        .unwrap();
        let mut factory = FilesystemFactory::create(Default::default()).await.unwrap();
        factory.register_test_backend("s3", Arc::new(fs));
        let mut engine = NovaEngine::new().await.unwrap();
        engine.filesystem = Arc::new(factory);

        let found = engine.vector_by_id("7", base, "flushed").await.unwrap();
        assert_eq!(found.expect("the flushed row").record_version, 1);
        let other = engine.vector_by_id("7", base, "other").await.unwrap();
        assert!(other.is_none());
        let unflushed = engine.vector_by_id("8", base, "flushed").await.unwrap();
        assert!(unflushed.is_none());
    }

    /// A compaction may remove a listed file at any step of the read. The read
    /// then lists again; a file that is there and cannot be read stays an error.
    #[tokio::test]
    async fn vector_by_id_lists_again_when_a_listed_file_is_gone() {
        use crate::storage::persistence::filesystem::object_store_fs::test_support::factory_over_a_fake_bucket;

        let (fake, filesystem) = factory_over_a_fake_bucket().await;
        fake.seed("/b/tenants/1/7/data/seg.parquet", one_row_segment());
        let mut engine = NovaEngine::new().await.unwrap();
        engine.filesystem = filesystem;
        let read = || engine.vector_by_id("7", "s3://b/tenants/1", "flushed");

        assert!(read().await.unwrap().is_some());
        let received = fake.received();
        let requests = received.len() as u32;
        assert!(requests > 3, "{received:?}");
        for served in 1..requests {
            // Gone for the read and for the question whether it is gone.
            fake.fail_after(served, 2, 404);
            let found = read().await;
            assert!(
                matches!(found, Ok(Some(_))),
                "gone after {served} requests: {found:?}"
            );
        }

        fake.fail_after(1, 20, 404);
        assert!(
            read().await.is_err(),
            "a second listing that fails is an error, not an empty answer"
        );
        fake.fail_after(1, 1, 403);
        assert!(
            read().await.is_err(),
            "a refused read is not a missing file"
        );
    }

    /// A directory that cannot be listed is not an empty one: neither a search
    /// nor a compaction may answer as if there were no segments.
    #[tokio::test]
    async fn a_failed_listing_is_an_error_and_a_missing_directory_is_empty() {
        use crate::core::search::SearchParams;
        use crate::proto::proximadb_v1::{Collection, CollectionConfig, StorageAssignment};
        use crate::storage::persistence::filesystem::object_store_fs::test_support::factory_over_a_fake_bucket;
        use crate::storage::traits::{CompactionParameters, StorageQueryContext};

        let (fake, filesystem) = factory_over_a_fake_bucket().await;
        let mut engine = NovaEngine::new().await.unwrap();
        engine.filesystem = filesystem.clone();
        engine.search_ops = Arc::new(NovaSearchOperations::new(
            filesystem.clone(),
            DistanceMetric::Cosine,
        ));
        engine.compaction_ops = Arc::new(NovaCompactionOperations::new(filesystem));
        let collection = Collection {
            id: "7".to_string(),
            config: Some(CollectionConfig::default()),
            storage_assignment: Some(StorageAssignment {
                base_location: "s3://b/tenants/1".to_string(),
                ..Default::default()
            }),
            ..Default::default()
        };
        let ctx = StorageQueryContext::new(
            Arc::new(SearchParams {
                top_k: Some(1),
                ..SearchParams::single_vector(vec![1.0, 0.0])
            }),
            Arc::new(collection.clone()),
        );
        let compaction = CompactionParameters {
            collection_id: Some("7".to_string()),
            collection_config: Some(collection),
            ..Default::default()
        };

        assert!(
            engine
                .search_vectors_unified(&ctx)
                .await
                .unwrap()
                .is_empty()
        );
        engine.compaction_ops.compact(&compaction).await.unwrap();

        fake.fail_next(1, 403);
        assert!(engine.search_vectors_unified(&ctx).await.is_err());
        fake.fail_next(1, 403);
        assert!(engine.compaction_ops.compact(&compaction).await.is_err());

        // An input that cannot be read stops a compaction before it deletes any.
        let inputs = ["a", "b"].map(|f| format!("/b/tenants/1/7/data/{f}.parquet"));
        for input in &inputs {
            fake.seed(input, "not a parquet file");
        }
        assert!(engine.compaction_ops.compact(&compaction).await.is_err());
        assert!(inputs.iter().all(|input| fake.object(input).is_some()));
    }

    #[test]
    fn row_group_pruning_fails_safe_on_undefined_column_order_and_deprecated_stats() {
        use parquet::basic::{
            ColumnOrder, ConvertedType, Repetition, SortOrder, Type as PhysicalType,
        };
        use parquet::data_type::ByteArray;
        use parquet::file::metadata::{ColumnChunkMetaData, FileMetaData, RowGroupMetaData};
        use parquet::file::statistics::{Statistics, ValueStatistics};
        use parquet::schema::types::{SchemaDescriptor, Type};

        let id_field = Arc::new(
            Type::primitive_type_builder(FIELD_ID, PhysicalType::BYTE_ARRAY)
                .with_repetition(Repetition::REQUIRED)
                .with_converted_type(ConvertedType::UTF8)
                .build()
                .unwrap(),
        );
        let root = Arc::new(
            Type::group_type_builder("schema")
                .with_fields(vec![id_field])
                .build()
                .unwrap(),
        );
        let schema_descr = Arc::new(SchemaDescriptor::new(root));

        let build_rg = |stats: Statistics| -> RowGroupMetaData {
            let col_chunk = ColumnChunkMetaData::builder(schema_descr.column(0))
                .set_statistics(stats)
                .build()
                .unwrap();
            RowGroupMetaData::builder(schema_descr.clone())
                .set_column_metadata(vec![col_chunk])
                .set_num_rows(10)
                .set_total_byte_size(128)
                .build()
                .unwrap()
        };

        let modern_stats = Statistics::ByteArray(ValueStatistics::new(
            Some(ByteArray::from("bbb")),
            Some(ByteArray::from("ddd")),
            None,
            Some(0),
            false,
        ));
        let deprecated_stats = Statistics::ByteArray(ValueStatistics::new(
            Some(ByteArray::from("bbb")),
            Some(ByteArray::from("ddd")),
            None,
            Some(0),
            true,
        ));

        let modern_rg = build_rg(modern_stats);
        let deprecated_rg = build_rg(deprecated_stats);

        // Case 1: legacy file with no column_orders (ColumnOrder::UNDEFINED -> SIGNED).
        // Must NEVER prune even when target is outside [min, max] (e.g. non-ASCII UTF-8).
        let legacy_file_meta = FileMetaData::new(1, 10, None, None, schema_descr.clone(), None);
        assert!(
            row_group_may_contain_id(&legacy_file_meta, &modern_rg, Some(0), "é_utf8"),
            "UNDEFINED column_order must fail-safe and keep row group"
        );
        assert!(
            row_group_may_contain_id(&legacy_file_meta, &modern_rg, Some(0), "aaa"),
            "UNDEFINED column_order must fail-safe and keep row group"
        );

        // Case 2: modern UNSIGNED column_order, but deprecated min/max statistics.
        let unsigned_file_meta = FileMetaData::new(
            2,
            10,
            None,
            None,
            schema_descr,
            Some(vec![ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::UNSIGNED)]),
        );
        assert!(
            row_group_may_contain_id(&unsigned_file_meta, &deprecated_rg, Some(0), "é_utf8"),
            "deprecated min/max statistics must fail-safe and keep row group"
        );
        assert!(
            row_group_may_contain_id(&unsigned_file_meta, &deprecated_rg, Some(0), "aaa"),
            "deprecated min/max statistics must fail-safe and keep row group"
        );

        // Case 3: modern UNSIGNED column_order + non-deprecated stats prunes out-of-range IDs.
        assert!(!row_group_may_contain_id(
            &unsigned_file_meta,
            &modern_rg,
            Some(0),
            "aaa"
        ));
        assert!(!row_group_may_contain_id(
            &unsigned_file_meta,
            &modern_rg,
            Some(0),
            "é_utf8"
        ));
        assert!(row_group_may_contain_id(
            &unsigned_file_meta,
            &modern_rg,
            Some(0),
            "ccc"
        ));
    }
}
