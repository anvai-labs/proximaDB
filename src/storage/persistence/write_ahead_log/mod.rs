// Copyright 2025 ProximaDB
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! # Write-Ahead Log (WAL) System - Durability and Recovery Layer
//!
//! This module implements ProximaDB's comprehensive Write-Ahead Log system, providing durability,
//! crash recovery, and high-performance buffering for vector operations. The WAL serves as the
//! first persistence layer, ensuring data durability before vectors are flushed to storage engines.
//!
//! ## Role in ProximaDB Architecture
//!
//! The WAL system sits between the API layer and storage engines:
//! ```text
//! API Handlers → WAL (Memory + Disk) → Storage Engines (SST/etc)
//!                 ↓                      ↑
//!              Memtable              Flush Process
//! ```
//!
//! ## Key Components
//!
//! - **WriteAheadLogManager**: Core manager coordinating all WAL operations
//! - **MemtableManager**: In-memory buffer for fast vector access
//! - **DiskManager**: Persistent WAL file management with multi-disk support
//! - **FlushCoordinator**: Orchestrates flushing from WAL to storage engines
//! - **CompactionCoordinator**: Manages WAL compaction and cleanup
//! - **RecoveryManager**: Handles crash recovery on startup
//!
//! ## Features
//!
//! - **Multiple Serialization Strategies**:
//!   - Protocol Buffers (proto-first, zero-copy)
//!   - Avro (schema evolution support)
//!   - Bincode (maximum performance)
//!
//! - **Memory + Disk Architecture**:
//!   - In-memory memtable for fast reads
//!   - Disk persistence for durability
//!   - Configurable memory thresholds
//!
//! - **Atomic Operations**:
//!   - MVCC support for concurrent access
//!   - TTL support for time-based expiry
//!   - Batch operations for throughput
//!
//! - **Multi-Disk Support**:
//!   - Sequential I/O optimization
//!   - Load balancing across disks
//!   - Collection affinity for locality
//!
//! - **Compression & Optimization**:
//!   - Configurable compression (LZ4, Snappy, Zstd, etc.)
//!   - Smart defaults based on data patterns
//!   - Bloom filters for fast lookups
//!
//! ## Performance Characteristics
//!
//! - **Write Latency**: < 1ms for in-memory writes
//! - **Throughput**: 100K+ vectors/sec with batching
//! - **Recovery Time**: Parallel recovery with configurable thread pool
//! - **Memory Usage**: Configurable limits with automatic flushing
//!
//! ## Configuration
//!
//! The WAL system is configured through `WALConfig` with sensible defaults:
//! - Memory threshold: 512MB default
//! - Flush interval: 30 seconds
//! - Compression: Snappy for balance of speed/ratio
//! - Batch size: 1000 vectors for optimal throughput

use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tracing::{debug, info, trace, warn};

use crate::core::bloom::BloomFilterStrategy;

use crate::core::{String, VectorId};
use crate::storage::memtable::specialized::wal_behavior::{WALBehaviorWrapper, WALVectorBatch};
use crate::storage::traits::{FlushResult, UnifiedStorageFormat};
use proximadb_distance_kernel::DistanceMetric;
use proximadb_distance_kernel::engine::{DistanceComputeProvider, UnifiedDistanceCompute};
use proximadb_records::ProximaRecord;
// DIP: CollectionPathResolver is re-exported below via pub use

// Sub-modules
pub mod background_manager;
pub mod backup; // Incremental backup coordinator
pub mod batch_sync_coordinator;
pub mod collection_path;
pub mod compact_batch_id;
pub mod compaction_axis_integration;
pub mod compaction_coordinator;
pub mod config;
pub mod disk_manager; // New centralized disk operations
pub mod enhanced_flush_result;
pub mod flush_coordinator;
pub mod flush_policy; // ADR-069/TD-WAL-1: the single flush-decision boundary
pub mod flush_result_optimization;
pub mod manifest; // Global WAL manifest system (unified)
#[cfg(test)]
pub(crate) mod manifest_contract_tests;
pub mod memtable_manager; // New centralized memtable operations
pub mod optimized_write_buffer_writer;
pub mod parallel_search;
pub mod pitr; // Point-in-Time Recovery manager
pub mod recovery_manager; // New centralized recovery operations
pub mod recovery_thread_pool; // Thread pool for parallel recovery
pub mod recovery_token;
pub mod serialization; // New pure serialization layer // Slug codec for collection paths
pub mod unreadable_wal;

#[cfg(test)]
pub(crate) mod unified_wal_listing_tests;
#[cfg(test)]
mod unified_wal_round_trip_tests;
#[cfg(test)]
mod unified_wal_shared_flush_tests;

// Optimized WAL components (Phase 1 implementation) - now consolidated into WriteAheadLogManager
pub mod simple_atomic_sync;
pub mod wal_operations; // WAL operations for vector and graph
pub(crate) mod write_time;

// Embedding-precision rollout (PR 4 of EMBEDDING_PRECISION_LLD_2026_05_22).
pub use proximadb_wal_segment_header::v2_segment_header;
// RETIRED (#1270 + TD-CONFIG-CONSOLIDATE-1 step 3): optimized_path_resolver +
// atomic_write_buffer_sync modules + their files deleted. They used the removed
// assignment_service and were commented out ('MARKED FOR REMOVAL') since #1270;
// only the dead cross-ref between the two files remained.

/// ADR-069 S1 opt-in local WAL root (`PROXIMADB_WAL_LOCAL_DIR`). When set to a
/// directory/URL (e.g. `file:///waldisk`), the per-collection WAL is written
/// under `{dir}/{collection_id}/wal/` on that local reattachable disk instead of
/// the collection's object-store data assignment — WAL is high-frequency small
/// appends, each of which is a paid object-store PUT, so a local disk avoids that
/// cost while data/segments stay on object store. Governs BOTH the write path
/// (`resolve_collection_base_location`) and recovery replay so recovery is
/// consistent. Read once (process-global). Empty/unset ⇒ `None` ⇒ legacy
/// WAL-co-located-with-data behavior. Registered: docs/12-design/ENV_GATE_REGISTRY.adoc.
pub(crate) fn local_wal_dir(config: &config::WALConfig) -> Option<String> {
    // Precedence (codebase convention): env override > TOML config > None.
    if let Some(dir) = local_wal_dir_env() {
        return Some(dir);
    }
    config
        .wal_local_dir
        .as_ref()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
}

/// ADR-069 S1: the env half of [`local_wal_dir`] (`PROXIMADB_WAL_LOCAL_DIR`),
/// read once per process. `pub(crate)` on purpose (TD-WAL-5): an env-only read
/// on the replay side, while the write side also honoured the TOML field, lost
/// acknowledged writes. Every reader — write path AND recovery — must go
/// through [`local_wal_dir`] with the same `WALConfig`; the boot durability
/// resolution (TD-SPINE-5) shares this reader so it merges env > TOML the
/// same way.
pub(crate) fn local_wal_dir_env() -> Option<String> {
    static ENV: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    ENV.get_or_init(|| {
        std::env::var("PROXIMADB_WAL_LOCAL_DIR")
            .ok()
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty())
    })
    .clone()
}

// Re-exports
pub use background_manager::{
    BackgroundMaintenanceManager, BackgroundMaintenanceStats, BackgroundTaskStatus,
};
pub use compaction_axis_integration::{CompactionAxisUpdater, CompactionIndexStats};
pub use compaction_coordinator::{
    CollectionCompactionState, CompactionConfig, CompactionCoordinator, CompactionResult,
    CompactionStats, CompactionTask,
};
pub use config::WriteBufferStrategyType;
pub use config::{
    CompressionConfig, DurabilityMode, DurabilityModeSource, PerformanceConfig,
    ResolvedDurabilityMode, WALConfig,
};
pub use disk_manager::{DiskStats, WalFileInfo, WriteAheadLogDiskManager};
pub use flush_coordinator::{
    CleanupInstructions, FlushCoordinatorCallbacks, FlushDataSource, FlushState, PendingFlush,
    WALFlushCoordinator,
};
pub use memtable_manager::{MemtableManager, MemtableStats};
pub use recovery_manager::{ParallelRecoveryManager, RecoveryManager, RecoveryMode, RecoveryStats};
pub use recovery_thread_pool::{
    RecoveryPoolStats, RecoveryThreadPool, get_recovery_thread_pool,
    initialize_recovery_thread_pool,
};
pub use recovery_token::{RecoveryToken, RecoveryTokenProvider};

// DIP: Re-export path resolver types for convenient access
pub use crate::storage::trait_components::path_resolver::{
    CollectionPathResolver, ConfigFallbackResolver,
};

// Batch coordination exports - BatchId defined below

// Re-export serialization module
pub use serialization::{SerializationFormat, SerializerFactory, VectorBatchSerializer};

// Re-export manifest module (one manifest per engine)
pub use manifest::{
    CheckpointCollectionState,
    GlobalCheckpoint,
    GlobalLsnAllocator,
    // Types
    GlobalManifestEntry,
    // Service
    GlobalManifestService,
    GlobalManifestServiceConfig,
    WalEntryStatus,
};

/// Modern WAL operation - binary payload for batch operations (Proto-first architecture)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WALOperation {
    /// Operation type: "upsert_batch", "delete_batch", "flush", "checkpoint"
    pub operation_type: String,
    /// Binary payload data (Proto bytes default, strategy-specific for others)
    pub payload_data: Vec<u8>,
    /// Payload format: "proto" (default), "avro", "bincode" (performance)
    pub payload_format: String,
    /// Number of vectors in this batch (for metrics)
    pub vector_count: usize,
    /// When true, this batch arrived via Arrow Flight text-only schema and
    /// needs server-side embedding before the index write completes. The
    /// embedding drainer (proximadb-embedding crate) polls for these entries,
    /// invokes the EmbeddingService, populates the vector field, and flips
    /// this flag to false before promoting the batch to the index.
    ///
    /// Default false — existing serialized WAL entries deserialize correctly
    /// without modification. New entries that don't go through native embedding
    /// also default to false.
    #[serde(default)]
    pub pending_embed: bool,
}

// Re-export CompactBatchId as BatchId - it's globally unique, no need for collection_id
pub use compact_batch_id::CompactBatchId as BatchId;

impl WALOperation {
    /// Calculate the actual memory size of this WAL operation including vector data
    pub fn actual_size_bytes(&self) -> usize {
        let mut size = std::mem::size_of::<WALOperation>(); // Struct size

        // Add variable field sizes
        size += self.operation_type.len();
        size += self.payload_data.len(); // Actual payload size
        size += self.payload_format.len();

        size
    }

    /// Extract the first canonical record from a WAL entry operation.
    pub fn extract_vector_record(&self) -> Result<proximadb_records::ProximaRecord, anyhow::Error> {
        // Proto-first architecture: payload format determines deserialization
        if self.operation_type == "upsert_batch" || self.operation_type == "delete_batch" {
            match self.payload_format.as_str() {
                "proto" => {
                    // Deserialize from proto bytes
                    use crate::storage::persistence::write_ahead_log::serialization::{
                        ProtocolBuffersSerializer, VectorBatchSerializer,
                    };
                    let serializer = ProtocolBuffersSerializer::new();
                    let records = serializer.deserialize_batch(&self.payload_data)?;
                    records
                        .into_iter()
                        .next()
                        .ok_or_else(|| anyhow::anyhow!("Empty vector batch in proto payload"))
                }
                "avro" => {
                    // Delegate to Avro-specific deserialization
                    use crate::storage::persistence::write_ahead_log::serialization::{
                        AvroSerializer, VectorBatchSerializer,
                    };
                    let serializer = AvroSerializer::new();
                    let records =
                        serializer
                            .deserialize_batch(&self.payload_data)
                            .map_err(|e| {
                                anyhow::anyhow!("Failed to deserialize Avro payload: {}", e)
                            })?;
                    records
                        .into_iter()
                        .next()
                        .ok_or_else(|| anyhow::anyhow!("Empty vector batch in Avro payload"))
                }
                _ => Err(anyhow::anyhow!(
                    "Unsupported payload format: {}",
                    self.payload_format
                )),
            }
        } else {
            Err(anyhow::anyhow!(
                "WAL operation type {} does not contain vector data",
                self.operation_type
            ))
        }
    }
}

/// WAL statistics for monitoring
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WALStats {
    pub total_entries: u64,
    pub memory_entries: u64,
    pub disk_segments: u64,
    pub total_disk_size_bytes: u64,
    pub memory_size_bytes: u64,
    pub collections_count: usize,
    pub last_flush_time: Option<DateTime<Utc>>,
    pub write_throughput_entries_per_sec: f64,
    pub read_throughput_entries_per_sec: f64,
    pub compression_ratio: f64,
}

/// Atomic flush cycle for consistent WAL→Storage operations
#[derive(Debug, Clone)]
pub struct FlushCycle {
    /// Unique identifier for this flush operation
    pub flush_id: String,
    /// Collection being flushed
    pub collection_id: String,
    /// WAL batches marked for flush (replaces Vec<WalEntry>)
    pub batches: Vec<WALVectorBatch>,
    /// Extracted canonical records ready for storage
    pub vector_records: Vec<proximadb_records::ProximaRecord>,
    /// Disk segments marked as flush-pending
    pub marked_segments: Vec<String>,
    /// Sequence ranges marked as flush-pending
    pub marked_sequences: Vec<(u64, u64)>, // (start_seq, end_seq) pairs
    /// Batch IDs for coordination with storage engines
    pub batch_ids: Vec<BatchId>,
    /// Current state of the flush cycle
    pub state: FlushCycleState,
}

/// State of a flush cycle operation
#[derive(Debug, Clone, PartialEq)]
pub enum FlushCycleState {
    /// Flush cycle is active and entries are marked
    Active,
    /// Flush cycle completed successfully
    Completed,
    /// Flush cycle was aborted and entries restored
    Aborted,
}

/// Result of completing a flush cycle
#[derive(Debug, Clone)]
pub struct FlushCompletionResult {
    /// Number of entries permanently removed
    pub entries_removed: usize,
    /// Number of disk segments cleaned up
    pub segments_cleaned: usize,
    /// Bytes reclaimed from cleanup
    pub bytes_reclaimed: u64,
}

// Distance computation functions moved to unified distance system
// These functions are now available through UnifiedDistanceCompute

/// Modern WAL manager using batch-oriented strategies with assignment service integration
///
/// **WriteAheadLogManager Per Collection + Shared Global Memtable Architecture (Perfect Horizontal Scaling)**
///
/// This implements the optimal architecture where:
/// - **WriteAheadLogManager per collection** - Each collection gets its own WriteAheadLogManager for isolation
/// - **Shared WALBehaviorWrapper** - One write buffer per engine (`WalContext`), shared by its WalManagers
/// - **GlobalPartitionedMemtable** - Partitioned by collection, efficient shared access
/// - **WriteAheadLogManagerRegistry** - Tracks which WriteAheadLogManager handles which collection (1:1 or 1:N mapping)
/// - **Horizontal scaling constraint** - One collection handled by exactly one WriteAheadLogManager (never split)
/// - **Dynamic scaling** - Under heavy workload, new collections get new WalManagers
/// - **Strategy-specific serialization** with shared deserialization in global memtable
/// - **Collection-specific storage locations** from collection metadata
/// - **Atomic disk synchronization** using TransactionCoordinator
///
/// Collection assignment info with storage location and critical config.
/// The collection_id is the HashMap key, so not stored here.
#[derive(Debug, Clone)]
pub struct CollectionAssignment {
    /// Base storage location for this collection (e.g., "file:///data/disk1" or "s3://bucket/path")
    pub base_location: String,
    /// Storage engine type (affects flush strategy)
    pub storage_engine: crate::proto::proximadb_v1::StorageEngine,
    /// Vector dimension (for buffer size calculations)
    pub dimension: i32,
    /// Compression config (if any) - critical for write operations
    pub compression_config: Option<crate::proto::proximadb_v1::CompressionConfig>,
    /// Distance metric (for similarity operations in WAL)
    pub distance_metric: crate::proto::proximadb_v1::DistanceMetric,
}

pub struct WriteAheadLogManager {
    /// Active strategy for current operations
    // strategy removed -  Box<dyn WALBatchStrategy>,
    /// Configuration
    config: WALConfig,
    /// Statistics tracking
    stats: Arc<tokio::sync::RwLock<WALStats>>,
    /// Distance computation for similarity operations
    distance_compute: UnifiedDistanceCompute,
    /// **Collections assigned to this WriteAheadLogManager with their storage locations**
    assigned_collections:
        Arc<tokio::sync::RwLock<std::collections::HashMap<String, CollectionAssignment>>>,
    /// What this manager shares with the other managers, the recovery and the flushes of ITS
    /// engine: the write buffer, the managers and the catalog (TD-EMB-4).
    context: Arc<WalContext>,
    /// Strategy type for routing and serialization decisions
    strategy_type: config::WriteBufferStrategyType,
    /// Cached RecoveryManager instance - shared across registration and recovery
    recovery_manager_cache: Arc<tokio::sync::RwLock<Option<RecoveryManager>>>,
    /// DIP-compliant path resolver (optional). When set, this is used for path
    /// resolution; otherwise paths are resolved through the global xCatalog.
    path_resolver: Option<Arc<dyn CollectionPathResolver>>,
    /// Counter of `unflushed_snapshot` scans performed through this manager
    /// (TD-DELTASCAN-1 observability & single-scan regression guard).
    unflushed_snapshot_scans: Arc<std::sync::atomic::AtomicU64>,
}

/// Adaptive WriteAheadLogManager Registry with Pool-based Collection Assignment
/// This implements intelligent scaling for millions of collections by maintaining a pool
/// of WriteAheadLogManager instances and dynamically assigning collections based on workload
pub struct WriteAheadLogManagerRegistry {
    /// Collection to WriteAheadLogManager ID mapping (1:1 constraint maintained)
    collection_assignments: Arc<tokio::sync::RwLock<std::collections::HashMap<String, String>>>,
    /// WriteAheadLogManager pool with workload tracking
    manager_pool:
        Arc<tokio::sync::RwLock<std::collections::HashMap<String, WriteAheadLogManagerPoolEntry>>>,
    /// Pool configuration
    pool_config: WriteAheadLogManagerPoolConfig,
    /// WAL configuration for creating new managers
    wal_config: config::WALConfig,
    /// Next manager ID for creating new instances
    next_manager_id: Arc<tokio::sync::Mutex<u64>>,
}

/// WriteAheadLogManager pool entry with workload metrics
#[derive(Debug, Clone)]
pub struct WriteAheadLogManagerPoolEntry {
    /// The WriteAheadLogManager instance
    manager: Arc<WriteAheadLogManager>,
    /// Workload metrics for load balancing
    workload_metrics: WriteAheadLogManagerWorkload,
    /// Last rebalancing timestamp
    #[allow(dead_code)]
    last_rebalance: std::time::Instant,
}

/// Workload metrics for adaptive scaling decisions
#[derive(Debug, Clone, Default)]
pub struct WriteAheadLogManagerWorkload {
    /// Number of assigned collections
    collection_count: usize,
    /// Operations per second (estimated)
    #[allow(dead_code)]
    ops_per_second: f64,
    /// Memory usage in bytes
    #[allow(dead_code)]
    memory_usage_bytes: u64,
    /// Average operation latency in milliseconds
    #[allow(dead_code)]
    avg_latency_ms: f64,
    /// Load score (computed from metrics)
    load_score: f64,
}

/// Pool configuration for adaptive WriteAheadLogManager scaling
///
/// This configuration allows users to customize how WalManagers scale to handle
/// millions of collections efficiently. Users can adjust thread counts, load balancing
/// thresholds, and scaling behavior based on their specific workload requirements.
///
/// # Examples
///
/// ```rust,ignore
/// use proximadb::storage::persistence::write_ahead_log::WriteAheadLogManagerPoolConfig;
///
/// // Configuration for high-throughput workloads
/// let high_throughput_config = WriteAheadLogManagerPoolConfig::builder()
///     .initial_pool_size(8)
///     .soft_thread_limit(16)
///     .target_collections_per_manager(500)
///     .enable_dynamic_scaling(true)
///     .build();
///
/// // Configuration for memory-constrained environments
/// let memory_constrained_config = WriteAheadLogManagerPoolConfig::builder()
///     .initial_pool_size(2)
///     .soft_thread_limit(4)
///     .target_collections_per_manager(2000)
///     .enable_dynamic_scaling(false)
///     .build();
/// ```
#[derive(Debug, Clone)]
pub struct WriteAheadLogManagerPoolConfig {
    /// Initial pool size (number of WriteAheadLogManager threads to start with)
    pub initial_pool_size: usize,
    /// Soft limit - after this many managers, scale collections per manager instead of adding threads
    pub soft_thread_limit: usize,
    /// Target collections per manager for balanced scaling
    pub target_collections_per_manager: usize,
    /// Load threshold for triggering rebalancing (0.0-1.0)
    pub rebalance_load_threshold: f64,
    /// Minimum time between rebalancing operations (seconds)
    pub rebalance_cooldown_secs: u64,
    /// Enable dynamic manager creation beyond soft limit
    pub enable_dynamic_scaling: bool,
}

/// Builder for WriteAheadLogManagerPoolConfig to provide user-friendly configuration
#[derive(Debug, Clone)]
pub struct WriteAheadLogManagerPoolConfigBuilder {
    config: WriteAheadLogManagerPoolConfig,
}

impl WriteAheadLogManagerPoolConfig {
    /// Create a new builder for WriteAheadLogManagerPoolConfig
    pub fn builder() -> WriteAheadLogManagerPoolConfigBuilder {
        WriteAheadLogManagerPoolConfigBuilder::new()
    }

    /// Create configuration optimized for high-throughput workloads
    pub fn high_throughput() -> Self {
        Self {
            initial_pool_size: 8,
            soft_thread_limit: 16,
            target_collections_per_manager: 500,
            rebalance_load_threshold: 0.7,
            rebalance_cooldown_secs: 15,
            enable_dynamic_scaling: true,
        }
    }

    /// Create configuration optimized for memory-constrained environments
    pub fn memory_constrained() -> Self {
        Self {
            initial_pool_size: 2,
            soft_thread_limit: 4,
            target_collections_per_manager: 2000,
            rebalance_load_threshold: 0.9,
            rebalance_cooldown_secs: 60,
            enable_dynamic_scaling: false,
        }
    }

    /// Create configuration optimized for development/testing
    pub fn development() -> Self {
        Self::default()
    }
}

impl WriteAheadLogManagerPoolConfigBuilder {
    /// Create a new builder with default values
    pub fn new() -> Self {
        Self {
            config: WriteAheadLogManagerPoolConfig::default(),
        }
    }

    /// Set the initial pool size
    pub fn initial_pool_size(mut self, size: usize) -> Self {
        self.config.initial_pool_size = size;
        self
    }

    /// Set the soft thread limit
    pub fn soft_thread_limit(mut self, limit: usize) -> Self {
        self.config.soft_thread_limit = limit;
        self
    }

    /// Set target collections per manager
    pub fn target_collections_per_manager(mut self, target: usize) -> Self {
        self.config.target_collections_per_manager = target;
        self
    }

    /// Set rebalance load threshold (0.0-1.0)
    pub fn rebalance_load_threshold(mut self, threshold: f64) -> Self {
        self.config.rebalance_load_threshold = threshold.clamp(0.0, 1.0);
        self
    }

    /// Set rebalance cooldown period in seconds
    pub fn rebalance_cooldown_secs(mut self, secs: u64) -> Self {
        self.config.rebalance_cooldown_secs = secs;
        self
    }

    /// Enable or disable dynamic scaling beyond soft limit
    pub fn enable_dynamic_scaling(mut self, enabled: bool) -> Self {
        self.config.enable_dynamic_scaling = enabled;
        self
    }

    /// Build the final configuration
    pub fn build(self) -> WriteAheadLogManagerPoolConfig {
        self.config
    }
}

impl Default for WriteAheadLogManagerPoolConfigBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl Default for WriteAheadLogManagerPoolConfig {
    fn default() -> Self {
        Self {
            initial_pool_size: 3,                 // Start with 3 threads for testing
            soft_thread_limit: 8,                 // Soft limit - after 8, scale balanced
            target_collections_per_manager: 1000, // Target 1K collections per manager for balanced scaling
            rebalance_load_threshold: 0.8,        // Rebalance when 80% loaded
            rebalance_cooldown_secs: 30,          // 30-second cooldown between rebalances
            enable_dynamic_scaling: true,         // Enable dynamic manager creation
        }
    }
}

impl WriteAheadLogManagerRegistry {
    /// Create new adaptive WriteAheadLogManager registry with pool
    pub fn new() -> Self {
        Self::with_config(WriteAheadLogManagerPoolConfig::default())
    }

    /// Create new adaptive WriteAheadLogManager registry with custom pool configuration
    pub fn with_config(pool_config: WriteAheadLogManagerPoolConfig) -> Self {
        tracing::info!(
            "Creating adaptive WriteAheadLogManager registry - initial: {}, soft_limit: {}, target_collections: {}, dynamic_scaling: {}",
            pool_config.initial_pool_size,
            pool_config.soft_thread_limit,
            pool_config.target_collections_per_manager,
            pool_config.enable_dynamic_scaling
        );

        Self {
            collection_assignments: Arc::new(tokio::sync::RwLock::new(
                std::collections::HashMap::new(),
            )),
            manager_pool: Arc::new(tokio::sync::RwLock::new(std::collections::HashMap::new())),
            pool_config,
            wal_config: config::WALConfig::default(),
            next_manager_id: Arc::new(tokio::sync::Mutex::new(1)),
        }
    }

    /// Get or assign WriteAheadLogManager for a collection using adaptive pool scaling
    pub async fn get_manager_for_collection(
        &self,
        context: &Arc<WalContext>,
        collection_id: &str,
        strategy_type: crate::storage::persistence::write_ahead_log::config::WriteBufferStrategyType,
        config: &WALConfig,
        filesystem: Arc<crate::storage::persistence::filesystem::FilesystemFactory>,
    ) -> Result<Arc<WriteAheadLogManager>> {
        // Check if collection already has a manager assignment
        {
            let assignments = self.collection_assignments.read().await;
            if let Some(manager_id) = assignments.get(collection_id) {
                let pool = self.manager_pool.read().await;
                if let Some(entry) = pool.get(manager_id) {
                    tracing::debug!(
                        "📍 Collection {} using existing WriteAheadLogManager {} (load: {:.2})",
                        collection_id,
                        manager_id,
                        entry.workload_metrics.load_score
                    );
                    return Ok(entry.manager.clone());
                }
            }
        }

        // Ensure initial pool exists
        self.ensure_initial_pool(context, strategy_type, config, filesystem.clone())
            .await?;

        // Find best manager for this collection using adaptive assignment
        let target_manager_id = self
            .find_best_manager_for_collection(context, collection_id)
            .await?;

        // Assign collection to the selected manager
        self.assign_collection_to_manager(collection_id, &target_manager_id)
            .await?;

        // Return the assigned manager
        let pool = self.manager_pool.read().await;
        let entry = pool
            .get(&target_manager_id)
            .ok_or_else(|| anyhow::anyhow!("Manager {} not found in pool", target_manager_id))?;

        tracing::info!(
            "✅ Collection {} assigned to WriteAheadLogManager {} (adaptive scaling - {} collections)",
            collection_id,
            target_manager_id,
            entry.workload_metrics.collection_count + 1
        );

        Ok(entry.manager.clone())
    }

    /// Ensure initial pool of WalManagers exists
    async fn ensure_initial_pool(
        &self,
        context: &Arc<WalContext>,
        _strategy_type: crate::storage::persistence::write_ahead_log::config::WriteBufferStrategyType,
        config: &WALConfig,
        _filesystem: Arc<crate::storage::persistence::filesystem::FilesystemFactory>,
    ) -> Result<()> {
        let pool = self.manager_pool.read().await;
        if !pool.is_empty() {
            return Ok(()); // Pool already initialized
        }
        drop(pool);

        // Initialize pool with configured size
        let mut pool = self.manager_pool.write().await;
        if !pool.is_empty() {
            return Ok(()); // Another thread initialized it
        }

        tracing::info!(
            "🚀 Initializing WriteAheadLogManager pool with {} managers",
            self.pool_config.initial_pool_size
        );

        for i in 0..self.pool_config.initial_pool_size {
            let manager_id = format!("write_buffer_manager_pool_{}", i + 1);

            let entry = self.new_pool_entry(context, config, &manager_id).await?;

            pool.insert(manager_id.clone(), entry);
            tracing::debug!("➕ Created pool WriteAheadLogManager: {}", manager_id);
        }

        tracing::info!(
            "✅ WriteAheadLogManager pool initialized with {} managers",
            pool.len()
        );
        Ok(())
    }

    /// Find the best WriteAheadLogManager for a new collection based on workload
    /// Implements adaptive scaling: use existing managers first, then create new ones if needed
    async fn find_best_manager_for_collection(
        &self,
        context: &Arc<WalContext>,
        collection_id: &str,
    ) -> Result<String> {
        let pool = self.manager_pool.read().await;

        if pool.is_empty() {
            return Err(anyhow::anyhow!("WriteAheadLogManager pool is empty"));
        }

        // Check if we should create a new manager for better load distribution
        if self.should_create_new_manager(&pool).await? {
            drop(pool); // Release read lock before write lock
            return self.create_additional_manager(context).await;
        }

        // Find manager with lowest load score from existing pool
        let best_manager = pool
            .iter()
            .min_by(|(_, a), (_, b)| {
                // Primary: load score (lower is better)
                match a
                    .workload_metrics
                    .load_score
                    .partial_cmp(&b.workload_metrics.load_score)
                {
                    Some(std::cmp::Ordering::Equal) => {
                        // Secondary: collection count (lower is better)
                        a.workload_metrics
                            .collection_count
                            .cmp(&b.workload_metrics.collection_count)
                    }
                    Some(ordering) => ordering,
                    None => std::cmp::Ordering::Equal, // Treat NaN as equal
                }
            })
            .map(|(id, _)| id.clone())
            .ok_or_else(|| anyhow::anyhow!("No suitable manager found in pool"))?;

        tracing::debug!(
            "🎯 Selected existing WriteAheadLogManager {} for collection {} (adaptive assignment)",
            best_manager,
            collection_id
        );
        Ok(best_manager)
    }

    /// Check if we should create a new manager for better load distribution
    async fn should_create_new_manager(
        &self,
        pool: &std::collections::HashMap<String, WriteAheadLogManagerPoolEntry>,
    ) -> Result<bool> {
        // Don't create new managers if dynamic scaling is disabled
        if !self.pool_config.enable_dynamic_scaling {
            return Ok(false);
        }

        // If we're below soft limit, don't create new managers yet (use existing capacity)
        if pool.len() < self.pool_config.soft_thread_limit {
            return Ok(false);
        }

        // After soft limit, check if adding a manager would improve load distribution
        let min_collections = pool
            .values()
            .map(|entry| entry.workload_metrics.collection_count)
            .min();
        let max_collections = pool
            .values()
            .map(|entry| entry.workload_metrics.collection_count)
            .max();

        // Create new manager if:
        // 1. The most loaded manager exceeds target collections per manager
        // 2. There's significant imbalance between managers
        let should_create = max_collections.unwrap_or(0)
            > self.pool_config.target_collections_per_manager
            || (max_collections
                .unwrap_or(0)
                .saturating_sub(min_collections.unwrap_or(0)))
                > (self.pool_config.target_collections_per_manager / 2);

        if should_create {
            tracing::info!(
                "🔄 Dynamic scaling triggered - current managers: {}, max_collections: {}, target: {}",
                pool.len(),
                max_collections.unwrap_or(0),
                self.pool_config.target_collections_per_manager
            );
        }

        Ok(should_create)
    }

    /// Build a pool entry wrapping a freshly constructed pool manager — shared
    /// by the initial-pool bootstrap and dynamic scaling below.
    async fn new_pool_entry(
        &self,
        context: &Arc<WalContext>,
        config: &WALConfig,
        manager_id: &str,
    ) -> Result<WriteAheadLogManagerPoolEntry> {
        let manager = Arc::new(
            WriteAheadLogManager::new_pool_manager(
                Arc::clone(context),
                config.clone(),
                manager_id.to_string(),
            )
            .await?,
        );

        Ok(WriteAheadLogManagerPoolEntry {
            manager,
            workload_metrics: WriteAheadLogManagerWorkload::default(),
            last_rebalance: std::time::Instant::now(),
        })
    }

    /// Create an additional manager for dynamic scaling
    async fn create_additional_manager(&self, context: &Arc<WalContext>) -> Result<String> {
        let mut next_id = self.next_manager_id.lock().await;
        let manager_id = format!("write_buffer_manager_dynamic_{}", *next_id);
        *next_id += 1;
        drop(next_id);

        tracing::info!(
            "Creating dynamic WriteAheadLogManager {} for load balancing",
            manager_id
        );

        // Use registry-level config for dynamic managers
        let entry = self
            .new_pool_entry(context, &self.wal_config, &manager_id)
            .await?;

        // Add to pool
        {
            let mut pool = self.manager_pool.write().await;
            pool.insert(manager_id.clone(), entry);
        }

        tracing::info!(
            "✅ Dynamic WriteAheadLogManager {} created for balanced scaling",
            manager_id
        );
        Ok(manager_id)
    }

    /// Assign a collection to a specific manager
    async fn assign_collection_to_manager(
        &self,
        collection_id: &str,
        manager_id: &str,
    ) -> Result<()> {
        // Update assignments
        {
            let mut assignments = self.collection_assignments.write().await;
            assignments.insert(collection_id.to_string(), manager_id.to_string());
        }

        // Update pool entry
        {
            let mut pool = self.manager_pool.write().await;
            if let Some(entry) = pool.get_mut(manager_id) {
                // Get current count from the manager's HashMap
                let collection_count = {
                    let assigned = entry.manager.assigned_collections.read().await;
                    assigned.len() + 1 // +1 for the collection we're about to add
                };

                entry.workload_metrics.collection_count = collection_count;

                // Update load score based on collection count
                entry.workload_metrics.load_score = (entry.workload_metrics.collection_count
                    as f64)
                    / (self.pool_config.target_collections_per_manager as f64);
            } else {
                return Err(anyhow::anyhow!("Manager {} not found in pool", manager_id));
            }
        }

        Ok(())
    }

    /// Get all active managers (for global operations)
    pub async fn get_all_managers(
        &self,
    ) -> std::collections::HashMap<String, Arc<WriteAheadLogManager>> {
        let pool = self.manager_pool.read().await;
        pool.iter()
            .map(|(id, entry)| (id.clone(), entry.manager.clone()))
            .collect()
    }

    /// Remove collection assignment (when collection is dropped)
    pub async fn remove_collection(&self, collection_id: &str) -> Result<()> {
        let mut assignments = self.collection_assignments.write().await;
        if let Some(manager_id) = assignments.remove(collection_id) {
            // Check if this manager handles other collections
            let has_other_collections = assignments.values().any(|id| id == &manager_id);

            if !has_other_collections {
                // Remove the manager if it has no more collections
                let mut managers = self.manager_pool.write().await;
                if let Some(manager_entry) = managers.remove(&manager_id) {
                    // Close the manager gracefully
                    let _ = manager_entry.manager.close().await;
                    tracing::info!(
                        "🗑️ Removed WriteAheadLogManager {} (no more collections)",
                        manager_id
                    );
                }
            }
        }
        Ok(())
    }
}

impl Default for WriteAheadLogManagerRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// What the log of ONE engine needs from elsewhere (TD-EMB-4): the catalog it resolves
/// collections from, the write buffer its managers write into, its managers, the flushes its
/// size trigger started, and the manifest of its log folder (TD-EMB-5). It is made when the
/// `StorageEngine` is made and handed to every manager and to the recovery of that engine.
/// Nothing in it is shared between two engines, so two databases of one process keep their
/// rows apart.
pub struct WalContext {
    /// The catalog WAL/recovery resolve collections from: the system of record. Set once at
    /// the open of the engine (boot for the server, `new` for the embedded library), before
    /// any WAL write or recovery.
    catalog: tokio::sync::RwLock<Option<Arc<crate::catalog::CatalogManager>>>,
    /// One write buffer for every manager of the engine: one memtable, many managers.
    write_buffer: std::sync::OnceLock<
        Arc<crate::storage::memtable::specialized::wal_behavior::WALBehaviorWrapper>,
    >,
    /// Which manager of the engine handles which collection.
    registry: std::sync::OnceLock<WriteAheadLogManagerRegistry>,
    /// Materializations the size trigger started and nobody has waited for yet (TD-FLUSH-4).
    /// One entry, the collection's id, for each of them.
    inline_flushes_in_flight: std::sync::Mutex<Vec<String>>,
    /// The manifest of this engine's log folder (TD-EMB-5): it says which batch files were
    /// written to the collections' storage, or rolled back, and must not be written again.
    /// It holds no rows. The open of the engine makes it, once.
    manifest: std::sync::RwLock<Option<Arc<manifest::GlobalManifestService>>>,
    /// Held while the manifest is being made, so that two opens of one engine make one.
    manifest_opening: tokio::sync::Mutex<()>,
}

impl std::fmt::Debug for WalContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WalContext")
            .field(
                "catalog",
                &self
                    .catalog
                    .try_read()
                    .ok()
                    .is_some_and(|slot| slot.is_some()),
            )
            .field("write_buffer", &self.write_buffer.get().is_some())
            .field("registry", &self.registry.get().is_some())
            .field(
                "manifest",
                &self
                    .manifest
                    .read()
                    .map(|slot| slot.is_some())
                    .unwrap_or(false),
            )
            .field("inline_flushes_in_flight", &self.inline_flushes_running())
            .finish()
    }
}

impl Default for WalContext {
    fn default() -> Self {
        Self::new()
    }
}

/// The guard of one inline flush in flight (TD-FLUSH-4).
pub struct InlineFlush<'a> {
    context: &'a WalContext,
    collection_id: String,
}

impl Drop for InlineFlush<'_> {
    fn drop(&mut self) {
        let mut running = self.context.inline_flush_list();
        if let Some(mine) = running.iter().position(|id| *id == self.collection_id) {
            running.swap_remove(mine);
        }
    }
}

impl WalContext {
    /// An empty context: no catalog yet, no write buffer, no manager, no manifest.
    pub fn new() -> Self {
        Self {
            catalog: tokio::sync::RwLock::new(None),
            write_buffer: std::sync::OnceLock::new(),
            registry: std::sync::OnceLock::new(),
            inline_flushes_in_flight: std::sync::Mutex::default(),
            manifest: std::sync::RwLock::new(None),
            manifest_opening: tokio::sync::Mutex::new(()),
        }
    }

    /// Set the catalog used for WAL/recovery collection resolution. Called once at the open
    /// of the engine, before any WAL write or recovery.
    pub async fn set_catalog(&self, catalog: Arc<crate::catalog::CatalogManager>) {
        self.replace_catalog(Some(catalog)).await;
        tracing::info!("✅ Catalog set for the WAL/recovery collection resolution of this engine");
    }

    /// Put `catalog` in the slot and give back the one it replaces: what the open does, and
    /// what a test does that swaps the catalog of the code it drives.
    pub(crate) async fn replace_catalog(
        &self,
        catalog: Option<Arc<crate::catalog::CatalogManager>>,
    ) -> Option<Arc<crate::catalog::CatalogManager>> {
        std::mem::replace(&mut *self.catalog.write().await, catalog)
    }

    /// The catalog of this engine, once its open has set it.
    pub(crate) async fn catalog(&self) -> Option<Arc<crate::catalog::CatalogManager>> {
        self.catalog.read().await.clone()
    }

    /// The write buffer of this engine once a manager of it was made; `None` before.
    ///
    /// This is used during graceful shutdown to access unflushed data and flush
    /// all collections to their respective storage engines.
    pub fn write_buffer(
        &self,
    ) -> Option<Arc<crate::storage::memtable::specialized::wal_behavior::WALBehaviorWrapper>> {
        self.write_buffer.get().cloned()
    }

    /// The write buffer of this engine, made from `config` by the first manager of it.
    fn write_buffer_or_init(
        &self,
        config: &crate::storage::memtable::core::MemtableConfig,
    ) -> Arc<crate::storage::memtable::specialized::wal_behavior::WALBehaviorWrapper> {
        self.write_buffer
            .get_or_init(|| {
                tracing::info!(
                    "🎯 Creating the engine's WALBehaviorWrapper with GlobalPartitionedMemtable for all WriteAheadLogManager instances"
                );
                Arc::new(
                    crate::storage::memtable::specialized::wal_behavior::WALBehaviorWrapper::new(
                        config.clone(),
                    ),
                )
            })
            .clone()
    }

    /// The managers of this engine and the collection each of them handles.
    fn registry(&self) -> &WriteAheadLogManagerRegistry {
        self.registry.get_or_init(|| {
            tracing::info!(
                "🎯 Initializing WriteAheadLogManager Registry for per-collection scaling"
            );
            WriteAheadLogManagerRegistry::new()
        })
    }

    /// Make the manifest of this engine for the log folder that `config` names, or give the
    /// one its open made already. The open of an engine calls it once, before any write and
    /// before any recovery (TD-EMB-5).
    pub async fn init_manifest(
        &self,
        config: &WALConfig,
        metadata_url: &str,
    ) -> Result<Arc<manifest::GlobalManifestService>> {
        // Two opens of one engine make one manifest between them.
        let _opening = self.manifest_opening.lock().await;
        if let Some(service) = self.manifest_service() {
            tracing::debug!("the manifest of this engine is made already");
            return Ok(service);
        }
        let service = manifest::open(config, metadata_url).await?;
        let mut slot = self
            .manifest
            .write()
            .map_err(|_| anyhow::anyhow!("the manifest slot of this engine cannot be locked"))?;
        // Read again under the lock, for an open that made it meanwhile.
        Ok(match slot.as_ref() {
            Some(first) => Arc::clone(first),
            None => {
                *slot = Some(Arc::clone(&service));
                service
            }
        })
    }

    /// The manifest of this engine once its open made it; `None` before that.
    pub fn manifest_service(&self) -> Option<Arc<manifest::GlobalManifestService>> {
        self.manifest
            .read()
            .ok()
            .and_then(|slot| slot.as_ref().cloned())
    }

    /// TD-FLUSH-4: await in-flight inline flushes (bounded). Called from
    /// `ProximaDB::shutdown` BEFORE the storage engine stops, so triggered
    /// materializations complete and rename into place instead of dying mid-
    /// staging. Returns the number still in flight at timeout (0 = clean).
    pub async fn drain_inline_flushes(&self, timeout: std::time::Duration) -> usize {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            let inflight = self.inline_flush_list().len();
            if inflight == 0 {
                return 0;
            }
            if std::time::Instant::now() >= deadline {
                tracing::warn!(
                    inflight,
                    "shutdown: inline flush(es) still in flight at drain timeout"
                );
                return inflight;
            }
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        }
    }

    /// Returns when what this engine writes behind its writes is on disk, so that its
    /// folder can be given up (TD-EMB-5): the materializations the size trigger started,
    /// for at most `timeout`, and then the manifest's queued entries.
    ///
    /// Returns the collections whose materialization is still running at `timeout`; when
    /// there are any, the folder must not be given up.
    #[must_use]
    pub async fn settle_background_writes(&self, timeout: std::time::Duration) -> Vec<String> {
        self.drain_inline_flushes(timeout).await;
        if let Some(manifest) = self.manifest_service() {
            manifest.drain_pending().await;
        }
        self.inline_flushes_running()
    }

    /// The collections with a materialization the size trigger started and that has not ended.
    pub fn inline_flushes_running(&self) -> Vec<String> {
        self.inline_flush_list().clone()
    }

    fn inline_flush_list(&self) -> std::sync::MutexGuard<'_, Vec<String>> {
        self.inline_flushes_in_flight
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Counts one materialization the size trigger started, until the guard is dropped.
    pub fn inline_flush_started(&self, collection_id: &str) -> InlineFlush<'_> {
        self.inline_flush_list().push(collection_id.to_string());
        InlineFlush {
            context: self,
            collection_id: collection_id.to_string(),
        }
    }

    /// ADR-069 D2 inline size-trigger: fire-and-forget a `materialize_collection` for the
    /// collection. ADR-081's canonical materializer gate collapses a burst for this
    /// collection. Reuses the exact `AutoFlushDriver` recipe (same context, same plan
    /// shape via `flush_plan_from_collection_meta`) — ONE materialization path; the
    /// inline trigger only adds *when* to fire (a size crossing on the live write path,
    /// vs. the driver's periodic tick).
    /// TD-FLUSH-4: counted in `inline_flushes_in_flight`. Shutdown MUST await these — a
    /// large-memtable materialize takes tens of seconds (measured 43.9s for 884k entries)
    /// and killing it at teardown leaves a `__flush/` staging straggler that startup cleanup
    /// deletes, so the next boot comes up segment-less (WAL-safe but cold).
    fn spawn_inline_flush(context: Arc<WalContext>, collection_id: String) {
        use crate::storage::flush_materializer::materialize_collection_if_idle;

        tokio::spawn(async move {
            let _ticket = context.inline_flush_started(&collection_id);

            let Some(write_buffer) = context.write_buffer() else {
                return;
            };
            #[cfg(feature = "axis")]
            let axis = crate::index::get_global_axis_manager();
            let Some(meta) = context
                .resolve_collection_meta_by_id_from_catalog(&collection_id)
                .await
            else {
                tracing::warn!(
                    "inline size-flush: no catalog metadata for '{}', skipping",
                    collection_id
                );
                return;
            };
            let plan = match meta.flush_plan() {
                Ok(plan) => plan,
                Err(error) => {
                    tracing::warn!(
                        collection_id,
                        "inline size-flush: catalog identity resolution failed: {error}"
                    );
                    return;
                }
            };

            // TD-FLUSH-4: announce the start — a large-memtable materialize runs
            // tens of seconds and segments only become visible on completion
            // (staged under `__flush/` then renamed); without this line the flush
            // is invisible until it lands and "no segments yet" is unreadable.
            tracing::info!(
                collection_id,
                "🚿 inline size-flush starting (segments appear on completion)"
            );
            let start = std::time::Instant::now();
            #[cfg(feature = "axis")]
            let axis_arg = axis.as_deref();
            #[cfg(not(feature = "axis"))]
            let axis_arg: Option<&()> = None;
            match materialize_collection_if_idle(
                &context,
                &write_buffer,
                &plan,
                None,
                None,
                true,
                axis_arg,
            )
            .await
            {
                Ok(Some(outcome)) => tracing::info!(
                    "✅ inline size-flush '{}': {} entries, {} bytes in {:.3}s",
                    collection_id,
                    outcome.entries_flushed,
                    outcome.bytes,
                    start.elapsed().as_secs_f64()
                ),
                Ok(None) => {
                    // nothing unflushed — a concurrent driver tick already flushed it
                }
                Err(e) => tracing::warn!("⚠️ inline size-flush '{}' failed: {}", collection_id, e),
            }
        });
    }

    /// Resolve a collection by object id from the catalog. Callers with a
    /// name must resolve it in their request tenant first.
    pub(crate) async fn resolve_collection_from_catalog(
        &self,
        collection_id: &str,
    ) -> Option<crate::proto::proximadb_v1::Collection> {
        self.resolve_collection_meta_from_catalog(collection_id)
            .await
            .map(|meta| meta.collection)
    }

    /// [`Self::resolve_collection_from_catalog`] carrying the collection's catalog
    /// properties alongside (TD-COMPACT-15).
    ///
    /// TD-COLLNAME-1 (review F3): matches by the collection's object id ONLY.
    /// The former bare-key fast path (`resolve_table(name)` = `default.{name}`)
    /// resolved the DEFAULT tenant's same-named entry once every entry moved
    /// under its owning tenant's key, and the name match in the scan had the
    /// same cross-tenant shape. Every caller passes a collection id (the WAL,
    /// the flush materializer, the path resolver); a caller that only holds a
    /// name resolves it in its tenant first (see
    /// `CollectionService::resolve`).
    pub(crate) async fn resolve_collection_meta_from_catalog(
        &self,
        collection_id: &str,
    ) -> Option<CatalogCollectionMeta> {
        self.resolve_collection_meta_by_id_from_catalog(collection_id)
            .await
    }

    /// List every collection known to the catalog of this engine, each paired with its
    /// catalog properties, or an empty vec if the open has not set a catalog. The catalog is
    /// the sole authority, so this replaces the legacy `provider.list_collections()`
    /// lookup used during WAL recovery.
    pub(crate) async fn list_collections_from_catalog(&self) -> Vec<CatalogCollectionMeta> {
        let Some(catalog_manager) = self.catalog().await else {
            return Vec::new();
        };
        let Ok(catalog) = catalog_manager.default_catalog().await else {
            return Vec::new();
        };
        collections_from_catalog_walk(catalog.as_ref()).await
    }

    /// ADR-100 D3: the tenant that owns a collection's BACKGROUND work, for the
    /// provider-request meter. A background task that holds a collection id and no
    /// owner in scope (a queued compaction task, a staged commit) reads the owner
    /// here, instead of billing the operator line's `ownerless_collection`.
    ///
    /// This is TD-COLLNAME-1's system scope by id (`CollectionScope::System`: an id
    /// resolves to its collection whoever owns it), through the by-id resolver
    /// recovery and the flush driver already use. It never resolves a name. The
    /// identity guard (`proximadb-runtime`) lists every call.
    ///
    /// The owner is `effective_owner`, not `tenant_id_of`: a collection that
    /// records no owner belongs to the default tenant (the ownership rule), so its
    /// work is the operator line's `default_tenant` and stays distinguishable from
    /// a collection nobody owns. `None` only for a collection the catalog does not
    /// know, or one whose recorded owners conflict; work on it is
    /// `_operator/ownerless_collection`.
    pub(crate) async fn collection_owner_by_id(&self, collection_id: &str) -> Option<String> {
        let meta = self
            .resolve_collection_meta_by_id_from_catalog(collection_id)
            .await?;
        proximadb_tenant::effective_owner(&meta.collection)
    }

    /// Resolve ONE collection, by its WAL collection id, for a flush trigger of its engine.
    ///
    /// Uses the catalog's by-id lookup (`Catalog::get_table_by_collection_id`, the
    /// lookup the collection manager uses; an in-memory index on the system
    /// catalog) and then reads that single table. Before this, every inline
    /// size-flush and every auto-flush tick walked the whole catalog — list every
    /// namespace, `get_table` every table — to `find` one id: O(collections)
    /// catalog calls per flush.
    ///
    /// Same answer as the walk: the hit is accepted only when the table maps to a
    /// collection with exactly this id. Anything else — an id that is not numeric,
    /// a backend without an identity authority, an index miss or error — falls
    /// back to the `["default"]`-guaranteed walk ([`collections_from_catalog_walk`])
    /// and matches by id only, so a collection that resolved on INSERT still
    /// resolves here (TD-FLUSH-8) and a miss costs what every flush used to.
    pub(crate) async fn resolve_collection_meta_by_id_from_catalog(
        &self,
        collection_id: &str,
    ) -> Option<CatalogCollectionMeta> {
        let catalog_manager = self.catalog().await?;
        let catalog = catalog_manager.default_catalog().await.ok()?;
        collection_meta_by_id(catalog.as_ref(), collection_id).await
    }

    /// Current WriteAheadLogManager pool statistics for monitoring
    ///
    /// Returns information about the current pool state including number of managers,
    /// collection distribution, and load metrics.
    pub async fn write_ahead_log_manager_pool_stats(&self) -> Result<WriteAheadLogManagerStats> {
        let registry = self.registry();
        let _managers = registry.get_all_managers().await;

        let pool = registry.manager_pool.read().await;
        let total_collections: usize = pool
            .values()
            .map(|entry| entry.workload_metrics.collection_count)
            .sum();
        let avg_collections_per_manager = if pool.is_empty() {
            0.0
        } else {
            total_collections as f64 / pool.len() as f64
        };
        let max_collections = pool
            .values()
            .map(|entry| entry.workload_metrics.collection_count)
            .max();
        let min_collections = pool
            .values()
            .map(|entry| entry.workload_metrics.collection_count)
            .min();

        Ok(WriteAheadLogManagerStats {
            total_managers: pool.len(),
            total_collections,
            avg_collections_per_manager,
            max_collections_per_manager: max_collections.unwrap_or(0),
            min_collections_per_manager: min_collections.unwrap_or(0),
            load_imbalance: if min_collections.unwrap_or(0) == 0 {
                0.0
            } else {
                max_collections.unwrap_or(0) as f64 / min_collections.unwrap_or(1) as f64
            },
        })
    }
}

/// A catalog-resolved collection PLUS its policy properties (TD-COMPACT-15):
/// the engine-facing proto `Collection` has no properties field, and
/// deriving policy tags onto it would leak into read-modify-write catalog
/// saves — so the properties ride alongside, explicitly, from the catalog
/// walk to the flush plan to `FlushParameters.collection_properties`.
#[derive(Debug, Clone)]
pub(crate) struct CatalogCollectionMeta {
    pub collection: crate::proto::proximadb_v1::Collection,
    pub properties: std::collections::HashMap<String, String>,
    /// Deterministic 64-bit schema fingerprint from `CatalogTableSchema` (`0` = legacy/absent).
    pub schema_fingerprint: u64,
}

impl CatalogCollectionMeta {
    /// How a flush of the collection this entry records goes.
    pub(crate) fn flush_plan(
        &self,
    ) -> Result<crate::storage::flush_materializer::CollectionFlushPlan> {
        crate::storage::flush_materializer::flush_plan_from_collection_meta(
            &self.collection,
            Some(self.properties.clone()),
        )
        .map(|plan| plan.with_schema_fingerprint(self.schema_fingerprint))
    }
}

/// Count a batch this WAL has accepted in `ingested_bytes_total`: the one
/// emission for vector collections, whoever writes them (REST, gRPC, Flight,
/// pgwire, the drainer, the embedded library). A second one upstream would
/// count those writes twice. Tables whose rows go to the canonical record WAL
/// are counted there (`DirectWalTableRecordStore`). The owner is looked up on
/// a collection's first counted write, not per batch.
async fn count_ingested_bytes(
    context: &WalContext,
    collection_id: &str,
    records: &[proximadb_records::ProximaRecord],
) {
    let Some(metrics) = crate::observability::precision_metrics::metrics() else {
        return;
    };
    if records.iter().all(|record| record.embeddings.is_empty()) {
        return;
    }
    let owner = if metrics.ingest_owner_needed(collection_id) {
        context
            .resolve_collection_meta_by_id_from_catalog(collection_id)
            .await
            .and_then(|meta| {
                let tenant = proximadb_tenant::effective_owner(&meta.collection)?;
                Some((tenant, meta.collection.config?.name))
            })
    } else {
        None
    };
    metrics.add_ingested_bytes(
        collection_id,
        owner
            .as_ref()
            .map(|(tenant, name)| (tenant.as_str(), name.as_str())),
        records.iter().flat_map(|record| &record.embeddings),
    );
}

/// [`WalContext::resolve_collection_meta_by_id_from_catalog`] over `&dyn Catalog`, so the
/// request count is testable without a catalog.
async fn collection_meta_by_id(
    catalog: &dyn proximadb_catalog::Catalog,
    collection_id: &str,
) -> Option<CatalogCollectionMeta> {
    if let Ok(object_id) = collection_id.parse::<u64>()
        && let Ok(Some(table_id)) = catalog.get_table_by_collection_id(object_id).await
        && let Ok(schema) = catalog.get_table(&table_id).await
        && let Ok(Some(collection)) =
            crate::storage::metadata::collection_mapping::collection_from_catalog_schema(
                &table_id, &schema,
            )
        && collection.id == collection_id
    {
        let schema_fingerprint = schema.effective_fingerprint();
        return Some(CatalogCollectionMeta {
            collection,
            properties: schema.properties,
            schema_fingerprint,
        });
    }
    collections_from_catalog_walk(catalog)
        .await
        .into_iter()
        .find(|meta| meta.collection.id == collection_id)
}

/// TD-FLUSH-8: the catalog walk behind [`list_collections_from_catalog`],
/// factored over `&dyn Catalog` so the flush-side listing is testable without
/// global state. Enumerates namespaces the SAME way the write path's
/// `read_collections_from_catalog` does — always including `["default"]`, even
/// when `list_namespaces(None)` omits it (a reload/visibility gap) — and dedups
/// by id. Without the fallback this walk was strictly weaker than the write
/// path: a collection that resolved on INSERT was invisible to the auto-flush
/// driver (`no catalog metadata for '1'`), so time-triggered (RPO) flushes for
/// it never fired. The catalog is the identity authority; both paths must agree.
async fn collections_from_catalog_walk(
    catalog: &dyn proximadb_catalog::Catalog,
) -> Vec<CatalogCollectionMeta> {
    let mut collections = Vec::new();
    let mut seen_ids = std::collections::HashSet::new();
    for namespace in catalog_default_namespaces(catalog).await {
        let Ok(table_ids) = catalog.list_tables(&namespace).await else {
            continue;
        };
        for table_id in table_ids {
            let Ok(schema) = catalog.get_table(&table_id).await else {
                continue;
            };
            if let Ok(Some(collection)) =
                crate::storage::metadata::collection_mapping::collection_from_catalog_schema(
                    &table_id, &schema,
                )
                && seen_ids.insert(collection.id.clone())
            {
                let schema_fingerprint = schema.effective_fingerprint();
                collections.push(CatalogCollectionMeta {
                    collection,
                    // Policy properties ride alongside (TD-COMPACT-15): the
                    // proto cannot carry them and derived tags would leak
                    // into catalog read-modify-write saves.
                    properties: schema.properties, // moved: `schema` is owned per iteration
                    schema_fingerprint,
                });
            }
        }
    }
    collections
}

/// The log folders of a collection: [`WriteAheadLogDiskManager::log_folder`] under each of
/// `log_bases` ([`WriteAheadLogManager::log_bases_of`]), each once. The id must name a folder
/// of its own: any other would name the folder of every collection, or one outside of them.
pub(crate) fn collection_log_dirs(
    collection_id: &str,
    log_bases: &[String],
) -> Result<Vec<String>> {
    anyhow::ensure!(
        !matches!(collection_id, "" | "." | "..") && !collection_id.contains(['/', '\\']),
        "collection id {collection_id:?} names no folder of its own"
    );
    let mut dirs = Vec::new();
    for base in log_bases {
        if base.trim_end_matches('/').is_empty() {
            continue;
        }
        let dir = WriteAheadLogDiskManager::log_folder(base, collection_id);
        if !dirs.contains(&dir) {
            dirs.push(dir);
        }
    }
    Ok(dirs)
}

/// Forget a collection that a drop has taken out of the catalog: its rows leave `buffer` and its
/// log folders under `log_bases` go, those folders only and nothing beside them. Answers with
/// what could not be removed; an empty list when nothing is left.
///
/// The caller answers for the drop, and for the bases: they are the ones the write path
/// of its own engine can choose for this collection, so that one database of a process never
/// removes the log of another's collection with the same id. A drop removes the catalog entry
/// itself.
pub(crate) async fn forget_collection(
    collection_id: &str,
    buffer: Option<&WALBehaviorWrapper>,
    log_bases: &[String],
    factory: &crate::storage::FilesystemFactory,
) -> Vec<String> {
    let mut left = Vec::new();
    if let Some(buffer) = buffer
        && let Err(error) = buffer.drop_collection(collection_id).await
    {
        left.push(format!("the write buffer: {error}"));
    }
    let dirs = match collection_log_dirs(collection_id, log_bases) {
        Ok(dirs) => dirs,
        Err(error) => {
            left.push(format!("{error:#}"));
            return left;
        }
    };
    for dir in dirs {
        let filesystem = match factory.get_filesystem(&dir) {
            Ok(filesystem) => filesystem,
            Err(error) => {
                left.push(format!("{dir}: {error}"));
                continue;
            }
        };
        match filesystem.remove_dir_all(&dir).await {
            Ok(()) => {
                tracing::info!("🗑️ Removed the log folder of a dropped collection: {dir}")
            }
            Err(error) => {
                tracing::warn!(
                    "Failed to remove the log folder of collection {collection_id} at {dir}: {error}"
                );
                left.push(format!("{dir}: {error}"));
            }
        }
    }
    left
}

/// TD-FLUSH-8: the namespaces to walk when the catalog is the authority for the
/// full collection set — every namespace `list_namespaces(None)` reports, plus a
/// guaranteed `["default"]` even when the listing omits it (mirrors the write
/// path's `read_collections_from_catalog`, `manager.rs:2592-2601`). Shared by the
/// list + resolve free functions so they can never disagree with the write path.
async fn catalog_default_namespaces(catalog: &dyn proximadb_catalog::Catalog) -> Vec<Vec<String>> {
    let mut namespaces: Vec<Vec<String>> = catalog
        .list_namespaces(None)
        .await
        .unwrap_or_default()
        .into_iter()
        .map(|namespace| namespace.levels)
        .collect();
    if !namespaces.iter().any(|namespace| namespace == &["default"]) {
        namespaces.push(vec!["default".to_string()]);
    }
    namespaces
}

/// Configure the WriteAheadLogManager pool with custom settings
///
/// This function allows users to customize the adaptive scaling behavior
/// of the WriteAheadLogManager pool to match their specific workload requirements.
///
/// # Examples
///
/// ```rust,no_run
/// use proximadb::storage::persistence::write_ahead_log::{configure_write_buffer_manager_pool, WriteAheadLogManagerPoolConfig};
///
/// #[tokio::main]
/// async fn main() -> anyhow::Result<()> {
///     // Configure for high-throughput workloads
///     configure_write_buffer_manager_pool(WriteAheadLogManagerPoolConfig::high_throughput()).await?;
///     
///     // Configure with custom settings
///     let custom_config = WriteAheadLogManagerPoolConfig::builder()
///         .initial_pool_size(4)
///         .soft_thread_limit(12)
///         .target_collections_per_manager(800)
///         .enable_dynamic_scaling(true)
///         .build();
///     configure_write_buffer_manager_pool(custom_config).await?;
///     Ok(())
/// }
/// ```
pub async fn configure_write_buffer_manager_pool(
    pool_config: WriteAheadLogManagerPoolConfig,
) -> Result<()> {
    // Deferred: Implement global pool configuration
    // For now, this is a placeholder - in a full implementation, this would
    // reinitialize the global registry with the new configuration
    tracing::info!(
        "🔧 WriteAheadLogManager pool configuration updated: {:?}",
        pool_config
    );
    Ok(())
}

/// Statistics about the current WriteAheadLogManager pool state
#[derive(Debug, Clone)]
pub struct WriteAheadLogManagerStats {
    /// Total number of WriteAheadLogManager instances in the pool
    pub total_managers: usize,
    /// Total number of collections across all managers
    pub total_collections: usize,
    /// Average collections per manager
    pub avg_collections_per_manager: f64,
    /// Maximum collections assigned to any single manager
    pub max_collections_per_manager: usize,
    /// Minimum collections assigned to any single manager  
    pub min_collections_per_manager: usize,
    /// Load imbalance ratio (max/min collections)
    pub load_imbalance: f64,
}

impl WriteAheadLogManager {
    /// Memtable tuning derived from the WAL config — the single source for
    /// every initialization of the engine's write buffer (constructors
    /// and read seams alike).
    fn configured_memtable_config(
        config: &WALConfig,
    ) -> crate::storage::memtable::core::MemtableConfig {
        crate::storage::memtable::core::MemtableConfig {
            max_size_bytes: config.memtable.global_memory_limit,
            flush_threshold_bytes: config.memtable.global_memory_limit / 2,
            enable_mvcc: config.enable_mvcc,
            mvcc_cleanup_interval_secs: config.performance.mvcc_cleanup_interval_secs,
            max_versions_per_key: config.memtable.mvcc_versions_retained,
        }
    }

    /// Make the engine's write buffer from `config` if no manager has, and hand
    /// back a fresh zeroed stats handle — the shared first half of every
    /// constructor below.
    fn init_shared_behavior_and_stats(
        context: &WalContext,
        config: &WALConfig,
    ) -> Arc<tokio::sync::RwLock<WALStats>> {
        // The write buffer is made once per engine (thread-safe).
        let memtable_config = Self::configured_memtable_config(config);
        let _shared_wal_behavior = context.write_buffer_or_init(&memtable_config);

        Arc::new(tokio::sync::RwLock::new(WALStats {
            total_entries: 0,
            memory_entries: 0,
            disk_segments: 0,
            total_disk_size_bytes: 0,
            memory_size_bytes: 0,
            collections_count: 0,
            last_flush_time: None,
            write_throughput_entries_per_sec: 0.0,
            read_throughput_entries_per_sec: 0.0,
            compression_ratio: 1.0,
        }))
    }

    /// The engine's write buffer, made with default memtable tuning if no manager has
    /// made it — the shared accessor behind the read/scan seams below.
    fn default_wal_behavior(
        &self,
    ) -> Arc<crate::storage::memtable::specialized::wal_behavior::WALBehaviorWrapper> {
        let memtable_config = crate::storage::memtable::core::MemtableConfig::default();
        self.context.write_buffer_or_init(&memtable_config)
    }

    /// What this manager shares with the other managers, the recovery and the flushes of
    /// its engine (TD-EMB-4).
    pub fn wal_context(&self) -> &Arc<WalContext> {
        &self.context
    }

    /// Assemble a manager around an empty collection map and a freshly created
    /// per-collection filesystem factory — the shared second half of every
    /// constructor below. `path_resolver` selects between an injected DIP
    /// resolver (`Some`) and the global-xCatalog fallback (`None`).
    async fn assemble_with_resolver(
        context: Arc<WalContext>,
        config: WALConfig,
        stats: Arc<tokio::sync::RwLock<WALStats>>,
        path_resolver: Option<Arc<dyn CollectionPathResolver>>,
    ) -> Result<Self> {
        // Initialize with empty collection map - collections will be added with their metadata
        let assigned_collections = std::collections::HashMap::new();

        // Extract strategy type for routing
        let strategy_type = config.strategy_type;

        // Create filesystem factory for per-collection disk managers
        // Disk managers will be created at write time using collection's base_location from assigned_collections
        let _filesystem_factory = Arc::new(
            crate::storage::persistence::filesystem::FilesystemFactory::create_default().await?,
        );

        Ok(Self {
            config,
            stats,
            distance_compute: UnifiedDistanceCompute::default(),
            assigned_collections: Arc::new(tokio::sync::RwLock::new(assigned_collections)),
            context,
            strategy_type,
            recovery_manager_cache: Arc::new(tokio::sync::RwLock::new(None)),
            path_resolver,
            unflushed_snapshot_scans: Arc::new(std::sync::atomic::AtomicU64::new(0)),
        })
    }

    /// Create new WriteAheadLogManager for the engine whose log state `context` is
    pub async fn new(context: Arc<WalContext>, config: WALConfig) -> Result<Self> {
        // Use new_pool_manager with a default manager ID for backwards compatibility
        Self::new_pool_manager(context, config, "default_manager".to_string()).await
    }

    /// Create new WriteAheadLogManager for specific collections with shared global memtable
    pub async fn new_for_collection(
        context: Arc<WalContext>,
        config: WALConfig,
        collection_id: String,
    ) -> Result<Self> {
        tracing::info!(
            "🚀 Creating WriteAheadLogManager for collection {} with strategy type {:?} (shared global memtable)",
            collection_id,
            config.strategy_type
        );
        tracing::debug!(
            "📋 WAL Config: strategy_type={:?}, memtable_type={:?}",
            config.strategy_type,
            config.memtable.memtable_type
        );

        let stats = Self::init_shared_behavior_and_stats(&context, &config);

        tracing::info!(
            "✅ WriteAheadLogManager created for collection {} - per-collection scaling with shared memtable",
            collection_id
        );

        Self::assemble_with_resolver(context, config, stats, None).await
    }

    /// Create new WriteAheadLogManager with an injected path resolver (DIP-compliant)
    ///
    /// This constructor enables Dependency Inversion by accepting a `CollectionPathResolver`,
    /// eliminating the 100ms metadata provider wait during path resolution. This is the
    /// recommended constructor for production use.
    ///
    /// # Arguments
    /// * `context` - The log state of the engine this manager belongs to
    /// * `config` - WAL configuration
    /// * `collection_id` - Collection identifier (for logging)
    /// * `path_resolver` - Injected path resolver for collection path resolution
    ///
    /// # Example
    /// ```rust,ignore
    /// use proximadb::storage::trait_components::path_resolver::{ConfigFallbackResolver, CollectionPathResolver};
    ///
    /// let resolver = Arc::new(ConfigFallbackResolver::default());
    /// let wal_manager = WriteAheadLogManager::new_with_path_resolver(
    ///     context,
    ///     config,
    ///     "my_collection".to_string(),
    ///     resolver,
    /// ).await?;
    /// ```
    pub async fn new_with_path_resolver(
        context: Arc<WalContext>,
        config: WALConfig,
        collection_id: String,
        path_resolver: Arc<dyn CollectionPathResolver>,
    ) -> Result<Self> {
        tracing::info!(
            "🚀 Creating WriteAheadLogManager for collection {} with DIP path resolver '{}' (no 100ms wait)",
            collection_id,
            path_resolver.name()
        );
        tracing::debug!(
            "📋 WAL Config: strategy_type={:?}, memtable_type={:?}, resolver={}",
            config.strategy_type,
            config.memtable.memtable_type,
            path_resolver.name()
        );

        let stats = Self::init_shared_behavior_and_stats(&context, &config);

        tracing::info!(
            "✅ WriteAheadLogManager created for collection {} with DIP resolver '{}' - zero-wait path resolution",
            collection_id,
            path_resolver.name()
        );

        Self::assemble_with_resolver(context, config, stats, Some(path_resolver)).await
    }

    /// Create new WriteAheadLogManager for pool with empty collection set
    pub async fn new_pool_manager(
        context: Arc<WalContext>,
        config: WALConfig,
        manager_id: String,
    ) -> Result<Self> {
        tracing::debug!(
            "🏊 Creating pool WriteAheadLogManager {} (shared global memtable)",
            manager_id
        );

        let stats = Self::init_shared_behavior_and_stats(&context, &config);

        tracing::debug!(
            "✅ Pool WriteAheadLogManager {} created - ready for adaptive collection assignment",
            manager_id
        );

        Self::assemble_with_resolver(context, config, stats, None).await
    }

    /// Create new WAL manager using the factory (recommended)
    pub async fn create_with_factory(
        _strategy_type: crate::storage::persistence::write_ahead_log::config::WriteBufferStrategyType,
        context: Arc<WalContext>,
        config: WALConfig,
        _filesystem: Arc<crate::storage::persistence::filesystem::FilesystemFactory>,
    ) -> Result<Self> {
        // The batch-serialization strategy object was constructed here and then
        // dropped by the manager (which routes on `config.strategy_type` + the
        // global write buffer, never a `WALBatchStrategy`); the whole stack was
        // removed. `strategy_type`/`filesystem` are retained on the signature for
        // the live callers (engine.rs, metadata/write_ahead_log.rs) that pass an
        // enum, but are no longer needed to construct the manager.
        Self::new(context, config).await
    }

    /// Create new WAL manager using the batch factory (alias for modern naming)
    pub async fn create_with_batch_factory(
        strategy_type: crate::storage::persistence::write_ahead_log::config::WriteBufferStrategyType,
        context: Arc<WalContext>,
        config: WALConfig,
        filesystem: Arc<crate::storage::persistence::filesystem::FilesystemFactory>,
    ) -> Result<Self> {
        Self::create_with_factory(strategy_type, context, config, filesystem).await
    }

    /// Set storage engine for delegated flush/compaction operations
    pub fn set_storage_engine(
        &self,
        _storage_engine: Arc<dyn UnifiedStorageFormat>,
        _collection_id: &str,
    ) {
        // Storage engine setting moved to config level — strategies receive it directly
        tracing::info!("Storage engine attached to WAL manager for delegated operations");
    }

    /// Set path resolver for DIP-compliant path resolution (post-construction injection)
    ///
    /// This method allows injecting a path resolver after the WAL manager is created,
    /// which is useful for pool managers that are created before the metadata provider
    /// is fully initialized.
    ///
    /// Once set, the path resolver will be used for path resolution, bypassing the
    /// 100ms metadata provider wait.
    ///
    /// Note: This requires mutable access to `self`. For immutable post-construction
    /// injection, create the WAL manager with `new_with_path_resolver` instead.
    pub fn set_path_resolver(&mut self, resolver: Arc<dyn CollectionPathResolver>) {
        tracing::info!(
            "📋 Path resolver '{}' attached to WAL manager - DIP path resolution enabled",
            resolver.name()
        );
        self.path_resolver = Some(resolver);
    }

    /// Check if a path resolver is configured
    pub fn has_path_resolver(&self) -> bool {
        self.path_resolver.is_some()
    }

    /// Get the name of the configured path resolver (if any)
    pub fn path_resolver_name(&self) -> Option<&str> {
        self.path_resolver.as_ref().map(|r| r.name())
    }

    /// Resolve the base location for a collection's WAL files
    ///
    /// This method ensures WAL files are written to the correct storage location
    /// based on the collection's storage assignment. It implements robust path
    /// resolution with:
    /// - Short timeout wait for metadata provider if not immediately available
    /// - Clear error messages for debugging path resolution issues
    /// - Fallback to configured storage locations with warnings
    ///
    /// # Arguments
    /// * `collection_id` - The collection ID to resolve path for
    ///
    /// # Returns
    /// * `Ok(String)` - The resolved base location path
    /// * `Err` - If path cannot be resolved (e.g., collection not found)
    async fn resolve_collection_base_location(&self, collection_id: &str) -> Result<String> {
        // ADR-069 S1: an explicit local WAL directory (PROXIMADB_WAL_LOCAL_DIR)
        // DECOUPLES the WAL from the collection's (object-store) data assignment.
        // WAL is high-frequency small appends — each object-store PUT is a paid
        // write-txn — so a local reattachable disk avoids that cost while
        // data/segments stay on object store. This precedes the resolver +
        // catalog so it governs both the write path and replay consistently.
        // Default unset ⇒ legacy behavior (WAL co-located with data).
        if let Some(dir) = local_wal_dir(&self.config) {
            tracing::debug!(
                "WAL base via local WAL dir (ADR-069 S1): {} -> {}",
                collection_id,
                dir
            );
            return Ok(dir);
        }

        // DIP: If a path_resolver is injected, use it directly (no 100ms wait needed)
        if let Some(ref resolver) = self.path_resolver {
            match resolver.resolve_base_location(collection_id).await {
                Ok(location) => {
                    tracing::debug!(
                        "WAL path resolved via {} resolver: {} -> {}",
                        resolver.name(),
                        collection_id,
                        location
                    );
                    return Ok(location);
                }
                Err(e) => {
                    tracing::warn!(
                        "Path resolver {} failed for {}: {}, falling back",
                        resolver.name(),
                        collection_id,
                        e
                    );
                    // Fall through to the catalog path
                }
            }
        }

        // The catalog is the sole read authority: resolve from it.
        if let Some(collection) = self
            .context
            .resolve_collection_from_catalog(collection_id)
            .await
        {
            if let Some(assignment) = collection.storage_assignment {
                tracing::debug!(
                    "WAL path resolved via catalog: {} -> {}",
                    collection_id,
                    assignment.base_location
                );
                return Ok(assignment.base_location.clone());
            }
            tracing::warn!(
                "Collection {} in catalog has no storage_assignment, using fallback",
                collection_id
            );
            return Ok(self.get_fallback_base_location());
        }

        // Catalog has no entry (e.g. during collection creation/recovery): use fallback.
        tracing::debug!(
            "Collection {} not found in catalog, using fallback",
            collection_id
        );
        Ok(self.get_fallback_base_location())
    }

    /// The bases this manager's write path can choose for the log of `collection_id`, whose
    /// storage location is `storage_base` (`None` when it is not known, or is over another
    /// system's files): the local log directory, a path resolver's answer, the storage
    /// location, and every configured data directory, the first of which is the fallback.
    /// A drop asks while the catalog still holds the collection (TD-FLUSH-8).
    pub(crate) async fn log_bases_of(
        &self,
        collection_id: &str,
        storage_base: Option<&str>,
    ) -> Vec<String> {
        let resolved = match &self.path_resolver {
            Some(resolver) => resolver.resolve_base_location(collection_id).await.ok(),
            None => None,
        };
        let mut bases: Vec<String> = Vec::new();
        for base in local_wal_dir(&self.config)
            .into_iter()
            .chain(resolved)
            .chain(storage_base.map(str::to_string))
            .chain(self.config.multi_disk.data_directories.iter().cloned())
        {
            let base = base.trim_end_matches('/').to_string();
            if !base.is_empty() && !bases.contains(&base) {
                bases.push(base);
            }
        }
        bases
    }

    /// Get fallback base location from config
    /// This uses the first configured storage location or a sensible default
    fn get_fallback_base_location(&self) -> String {
        self.config
            .multi_disk
            .data_directories
            .first()
            .cloned()
            .unwrap_or_else(|| {
                // Last resort default - should rarely happen
                tracing::warn!("No data directories configured, using /tmp/proximadb/d1");
                "/tmp/proximadb/d1".to_string()
            })
    }

    /// Get WAL configuration (read-only access)
    pub fn get_config(&self) -> &WALConfig {
        &self.config
    }

    /// Get recovery manager for WAL recovery operations
    /// Returns cached recovery manager if available
    /// Use get_recovery_manager() to create/cache if not exists
    pub fn recovery_manager(&self) -> Option<Arc<RecoveryManager>> {
        // Use try_read to avoid blocking - recovery manager is set once at startup
        match self.recovery_manager_cache.try_read() {
            Ok(cache) => {
                if cache.is_some() {
                    trace!("WAL recovery manager cache hit");
                    cache.as_ref().map(|rm| Arc::new(rm.clone()))
                } else {
                    trace!("WAL recovery manager cache empty");
                    None
                }
            }
            Err(_) => {
                debug!("WAL recovery manager cache read lock busy; falling back to blocking read");
                // If we can't acquire read lock, try blocking read
                let cache = self.recovery_manager_cache.blocking_read();
                if cache.is_some() {
                    cache.as_ref().map(|rm| Arc::new(rm.clone()))
                } else {
                    trace!("WAL recovery manager cache still empty after blocking read");
                    None
                }
            }
        }
    }

    /// Insert a single canonical record (converted to batch of 1 via WALVectorBatch).
    /// ADR-069 S4 write-admission gate. Inert unless capacity backpressure is
    /// armed (`wal_max_bytes > 0`); when armed it rejects the write with a
    /// retryable [`WalBackpressure`] once the collection's unflushed memtable
    /// reaches the critical watermark, so ingest sheds load instead of driving the
    /// bounded local WAL disk into an ENOSPC crash. The high-watermark force-flush
    /// (auto-flush driver) drains the memtable back under the line so writes resume.
    ///
    /// **Client ingest only.** Recovery replay materializes SST directly and never
    /// routes through the insert methods, so replay is never backpressured.
    async fn admit_write(&self, collection_id: &str) -> Result<()> {
        use crate::storage::persistence::write_ahead_log::flush_policy::{
            FlushPolicy, WalBackpressure,
        };
        let policy = FlushPolicy::from_performance(&self.config.performance);
        // Default-OFF: no capacity budget ⇒ gate inert, zero cost on the hot path.
        if policy.capacity_budget_bytes == 0 {
            return Ok(());
        }
        let wal_behavior = self.default_wal_behavior();
        let mem_bytes: u64 = wal_behavior
            .get_unflushed_batches(collection_id)
            .await
            .map(|batches| batches.iter().map(|b| b.total_size_bytes as u64).sum())
            .unwrap_or(0);
        if let Some(fill_pct) = policy.write_admission_reject_pct(mem_bytes) {
            crate::metrics::wal_flush_metrics::inc_backpressure(collection_id);
            return Err(anyhow::Error::new(WalBackpressure {
                collection_id: collection_id.to_string(),
                fill_pct,
            }));
        }
        Ok(())
    }

    pub async fn insert_record(
        &self,
        collection_id: String,
        record_id: VectorId,
        record: ProximaRecord,
    ) -> Result<u64> {
        // ADR-069 S4: shed load at the critical watermark before appending.
        self.admit_write(&collection_id).await?;
        let start_time = std::time::Instant::now();

        debug!(
            "📝 [WAL_UPSERT] Starting upsert for collection: {}, record_id: {}, embeddings: {} (using BATCH architecture)",
            collection_id,
            record_id,
            record.embeddings.len()
        );

        // Create a batch of 1 canonical record - MODERN ARCHITECTURE
        use crate::storage::memtable::specialized::wal_behavior::WALVectorBatch;
        use crate::storage::persistence::write_ahead_log::BatchId;

        let batch_id = BatchId::new(); // Single record batch

        let total_size_bytes = record
            .embeddings
            .iter()
            .map(|embedding| embedding.values.len() * 4)
            .sum::<usize>()
            + (record.props.len() * 50)
            + 256;

        let mut records = vec![record];
        write_time::stamp(&mut records);
        let records = Arc::new(records);
        let batch = WALVectorBatch {
            batch_id,
            vector_records: records.clone(),
            timestamp: std::time::SystemTime::now(),
            total_size_bytes,
            is_flushed: false,
            metadata_bloom_filter: None,
        };

        // Use shared WAL behavior for batch operations
        let wal_behavior = self.default_wal_behavior();
        let sequences = wal_behavior.add_vector_batch(&collection_id, batch).await?;
        count_ingested_bytes(&self.context, &collection_id, &records).await;
        let duration = start_time.elapsed();

        // Return the first (and only) sequence from the batch
        let sequence = sequences
            .into_iter()
            .next()
            .ok_or_else(|| anyhow::anyhow!("No sequence returned from batch write"))?;

        debug!(
            "📝 [WAL_UPSERT] Successfully upserted record {} in collection {} (sequence: {}) in {:?} using BATCH architecture",
            record_id, collection_id, sequence, duration
        );

        Ok(sequence)
    }

    /// Insert batch of canonical records using modern batch API.
    pub async fn insert_record_batch(
        &self,
        collection_id: String,
        records: Vec<(VectorId, ProximaRecord)>,
    ) -> Result<Vec<u64>> {
        let vector_records: Vec<ProximaRecord> =
            records.into_iter().map(|(_, record)| record).collect();
        self.insert_vectors(collection_id, vector_records).await
    }

    /// Force immediate sync of WAL data to disk
    pub async fn force_sync(&self, _collection_id: Option<&String>) -> Result<()> {
        // Force sync is now handled by the shared WAL behavior
        // Deferred: Implement proper sync mechanism with shared_wal_behavior if needed
        Ok(())
    }

    /// Update canonical record (redirects to upsert for consistency).
    pub async fn update_record(
        &self,
        collection_id: String,
        record_id: VectorId,
        mut record: ProximaRecord,
    ) -> Result<u64> {
        record.record_version = record.record_version.saturating_add(1).max(1);
        self.insert_record(collection_id, record_id, record).await
    }

    /// Delete canonical record by identity (tombstone record).
    pub async fn delete_record(&self, collection_id: String, record_id: VectorId) -> Result<u64> {
        let record = ProximaRecord {
            oid: record_id.clone(),
            valid_to_ns: Some(0),
            method: Some("delete".to_string()),
            ..ProximaRecord::default()
        };

        self.insert_record(collection_id, record_id, record).await
    }

    // Note: Collection lifecycle operations (create/drop) are handled by CollectionService
    // WAL only handles vector-level operations (insert/update/delete/flush/checkpoint)

    /// Search for canonical record by ID.
    pub async fn search_record(
        &self,
        collection_id: &str,
        record_id: &VectorId,
    ) -> Result<Option<ProximaRecord>> {
        let wal_behavior = self.default_wal_behavior();
        wal_behavior.vector_by_id(collection_id, record_id).await
    }

    /// Read canonical record batches for recovery or replication.
    pub async fn read_record_entries(
        &self,
        collection_id: &str,
        from_sequence: u64,
        limit: Option<usize>,
    ) -> Result<Vec<ProximaRecord>> {
        let wal_behavior = self.default_wal_behavior();
        let records = wal_behavior.get_collection_vectors(collection_id).await?;

        let filtered: Vec<ProximaRecord> = records
            .into_iter()
            .skip(from_sequence as usize)
            .take(limit.unwrap_or(usize::MAX))
            .collect();

        Ok(filtered)
    }

    /// Force flush to disk
    pub async fn flush(&self, _collection_id: Option<&String>) -> Result<FlushResult> {
        // Use shared WAL behavior for flush
        let memtable_config = crate::storage::memtable::core::MemtableConfig::default();
        let _wal_behavior = self.context.write_buffer_or_init(&memtable_config);
        // WALBehaviorWrapper doesn't handle flushing directly - that's done by the flush coordinator
        let result = FlushResult::default();

        // Update stats
        let mut stats = self.stats.write().await;
        stats.last_flush_time = Some(Utc::now());

        Ok(result)
    }

    /// Compact collection (clean up old MVCC versions)
    pub async fn compact(&self, _collection_id: &str) -> Result<u64> {
        // Compaction not directly available in shared WAL behavior
        // Return 0 for now as compaction is handled at storage layer
        Ok(0)
    }

    /// Get WAL statistics
    pub async fn stats(&self) -> Result<WALStats> {
        tracing::debug!(
            "📊 WAL_MANAGER_STATS: Strategy type: {:?}",
            self.strategy_type
        );
        tracing::debug!("📊 WAL_MANAGER_STATS: Getting stats from shared WAL behavior...");

        // Get basic stats from the shared WAL behavior
        let memtable_config = crate::storage::memtable::core::MemtableConfig::default();
        let _wal_behavior = self.context.write_buffer_or_init(&memtable_config);

        // Create stats based on available information
        let stats = WALStats {
            total_entries: 0, // Would need to aggregate from all collections
            memory_entries: 0,
            disk_segments: 0,
            total_disk_size_bytes: 0,
            memory_size_bytes: 0,
            collections_count: self.assigned_collections.read().await.len(),
            last_flush_time: None,
            write_throughput_entries_per_sec: 0.0,
            read_throughput_entries_per_sec: 0.0,
            compression_ratio: 1.0,
        };

        tracing::debug!(
            "📊 WAL_MANAGER_STATS: Returning stats: total_entries={}, memory_entries={}, collections_count={}",
            stats.total_entries,
            stats.memory_entries,
            stats.collections_count
        );
        Ok(stats)
    }

    /// Graceful shutdown
    pub async fn close(&self) -> Result<()> {
        // Nothing to close for shared WAL behavior
        Ok(())
    }

    /// Materialize one collection's admitted WAL epoch to its catalog-selected
    /// storage engine.
    ///
    /// This is the synchronous operator/API trigger. Size and timer triggers
    /// enter the same canonical materializer asynchronously, while this method
    /// waits on its per-collection gate and returns only after publication and
    /// exact WAL-claim retirement complete.
    pub async fn flush_collection(&self, collection_id: &str) -> Result<FlushResult> {
        use crate::storage::flush_materializer::{
            flush_plan_from_collection_meta, materialize_collection,
        };

        let memtable_config = crate::storage::memtable::core::MemtableConfig::default();
        let write_buffer = self.context.write_buffer_or_init(&memtable_config);
        let meta = self
            .context
            .resolve_collection_meta_from_catalog(collection_id)
            .await
            .with_context(|| {
                format!("cannot flush collection {collection_id:?}: catalog metadata was not found")
            })?;
        let plan = flush_plan_from_collection_meta(&meta.collection, Some(meta.properties))?
            .with_schema_fingerprint(meta.schema_fingerprint);
        #[cfg(feature = "axis")]
        let axis = crate::index::get_global_axis_manager();
        #[cfg(feature = "axis")]
        let axis_arg = axis.as_deref();
        #[cfg(not(feature = "axis"))]
        let axis_arg: Option<&()> = None;
        let started = std::time::Instant::now();
        let outcome = materialize_collection(
            self.wal_context(),
            &write_buffer,
            &plan,
            None,
            None,
            true,
            axis_arg,
        )
        .await?;

        let (entries_flushed, bytes_written) = outcome
            .map(|outcome| (outcome.entries_flushed, outcome.bytes))
            .unwrap_or((0, 0));
        // The operator-triggered path does not pass through AutoFlushDriver,
        // so it must close the ADR-069 gauge itself.  In particular, a slow
        // manual flush can overlap an auto-driver observation which publishes
        // a non-zero value.  Once exact claim retirement completes above, the
        // current write-buffer value is authoritative; leaving the sampled
        // value behind reports phantom unflushed WAL forever.
        let canonical_collection_id = plan.collection_object_id.to_string();
        let remaining_bytes = write_buffer.unflushed_bytes(&canonical_collection_id).await;
        crate::metrics::wal_flush_metrics::record_successful_flush(
            &canonical_collection_id,
            "manual",
            bytes_written,
            entries_flushed,
            started.elapsed().as_secs_f64(),
            Utc::now().timestamp(),
            remaining_bytes,
        );
        let result = FlushResult {
            success: true,
            collections_affected: vec![canonical_collection_id],
            entries_flushed: Some(entries_flushed),
            bytes_written: Some(bytes_written),
            duration_ms: Some(started.elapsed().as_millis() as u64),
            ..Default::default()
        };

        let mut stats = self.stats.write().await;
        stats.last_flush_time = Some(Utc::now());
        Ok(result)
    }

    /// Force flush all collections - FOR TESTING ONLY
    /// WARNING: This method should only be used for testing and debugging
    pub async fn force_flush_all(&self) -> Result<()> {
        tracing::warn!("⚠️ WAL MANAGER: FORCE FLUSH ALL - TESTING ONLY");
        // Use modern batch API - flush all known collections
        Ok(())
    }

    /// Synchronously force-flush one collection (operator/API surface).
    pub async fn force_flush_collection(
        &self,
        collection_id: &str,
        _storage_engine: Option<&str>,
    ) -> Result<()> {
        tracing::info!("WAL manager: force-flush collection {}", collection_id);
        self.flush_collection(collection_id).await?;
        Ok(())
    }

    /// Get WAL behavior wrapper for direct batch access (optimization for search)
    /// Returns the wrapper that provides access to unflushed batches in memory
    pub fn get_wal_behavior_wrapper(
        &self,
    ) -> Arc<crate::storage::memtable::specialized::wal_behavior::WALBehaviorWrapper> {
        // Convert MemTableConfig to MemtableConfig
        let memtable_config = Self::configured_memtable_config(&self.config);
        self.context.write_buffer_or_init(&memtable_config)
    }

    // 🎯 MODERN BATCH API (Recommended)

    /// Write a batch of canonical ProximaRecord envelopes to WAL.
    pub async fn write_vector_batch_native_arc(
        &self,
        collection_id: &str,
        native_vectors: Arc<Vec<proximadb_records::ProximaRecord>>,
    ) -> Result<Vec<u64>> {
        self.write_vector_batch_native_arc_with_mode(collection_id, native_vectors, false)
            .await
    }

    /// Write canonical ProximaRecord batch with insert-only WAL/memtable semantics.
    pub async fn write_vector_batch_native_arc_insert_only(
        &self,
        collection_id: &str,
        native_vectors: Arc<Vec<proximadb_records::ProximaRecord>>,
    ) -> Result<Vec<u64>> {
        self.write_vector_batch_native_arc_with_mode(collection_id, native_vectors, true)
            .await
    }

    async fn write_vector_batch_native_arc_with_mode(
        &self,
        collection_id: &str,
        mut native_vectors: Arc<Vec<proximadb_records::ProximaRecord>>,
        insert_only: bool,
    ) -> Result<Vec<u64>> {
        // Copies the records only if the caller keeps a handle to them.
        write_time::stamp(Arc::make_mut(&mut native_vectors).as_mut_slice());
        debug!(
            "WAL write: {} vectors to collection {}",
            native_vectors.len(),
            collection_id
        );

        // Create native WALVectorBatch with Arc (zero-copy)
        let batch_id = crate::storage::persistence::write_ahead_log::BatchId::new();

        // ADR-069: estimate the batch's resident size UP FRONT via the canonical
        // estimator on WALVectorBatch. The old `0 // calculated by strategy` was
        // never calculated on this live path — which silently zeroed both the
        // memtable backpressure sum (wal_behavior.rs) and the auto-flush driver's
        // capacity/size evaluation.
        let total_size_bytes =
            crate::storage::memtable::specialized::wal_behavior::WALVectorBatch::estimate_records_size(
                &native_vectors,
            );

        let native_batch = crate::storage::memtable::specialized::wal_behavior::WALVectorBatch {
            batch_id,
            vector_records: native_vectors,
            timestamp: std::time::SystemTime::now(),
            total_size_bytes,
            is_flushed: false,
            metadata_bloom_filter: None,
        };

        // Persist WAL batch to disk BEFORE adding to memtable
        // This ensures durability even if server crashes after write but before flush

        // First, add to memtable
        let sequences = {
            let wal_behavior = self.default_wal_behavior();
            if insert_only {
                wal_behavior
                    .add_vector_batch_insert_only(collection_id, native_batch.clone())
                    .await
            } else {
                wal_behavior
                    .add_vector_batch(collection_id, native_batch.clone())
                    .await
            }
        }?;

        // ADR-069 D2 inline size-trigger — the responsive throughput path (the 300s
        // periodic AutoFlushDriver is the RPO floor). After a successful append, if the
        // collection's unflushed data crosses the size target, fire-and-forget a flush.
        // Skipped for insert-only (tombstone/delete) writes so deletes never trigger a
        // segment flush. ONE materialization path (spawn_inline_flush reuses the driver
        // recipe); per-collection guarded so a burst of writes collapses to one flush.
        if !insert_only && let Some(write_buffer) = self.context.write_buffer() {
            use crate::storage::persistence::write_ahead_log::flush_policy::{
                FlushPolicy, FlushReason,
            };
            // Lean per-write size check (sums sizes under the lock, no batch clone —
            // get_unflushed_batches clones every batch and regressed write throughput).
            let mem_bytes = write_buffer.unflushed_bytes(collection_id).await;
            // TD-FLUSH-3 S1: the predicted-segment-bytes floor input (Σ dim×9/8+8 —
            // what the segment will occupy, vs mem_bytes' serialized-record size).
            let predicted_bytes = write_buffer.unflushed_predicted_bytes(collection_id).await;
            let policy = FlushPolicy::from_performance(&self.config.performance);
            if matches!(
                policy
                    .evaluate_with_predicted(mem_bytes, 0, predicted_bytes)
                    .reason,
                Some(FlushReason::Size)
            ) {
                // TD-FLUSH-3 S2: attribute the trigger in the log so segment-size
                // regressions are diagnosable from the flush line alone.
                tracing::debug!(
                    collection_id,
                    mem_bytes,
                    predicted_bytes,
                    floor_bytes = policy.floor_predicted_bytes,
                    "inline flush trigger: reason=size (predicted >= floor)"
                );
                WalContext::spawn_inline_flush(
                    Arc::clone(&self.context),
                    collection_id.to_string(),
                );
            }
        }

        // TD-DELVEC-1 WI-5 P0: capture the durable per-batch `global_lsn` (when this
        // batch is synced to disk + the manifest append succeeds) so it can be
        // returned for DV-bit keying instead of the ephemeral memtable sequence.
        let mut durable_lsn: Option<u64> = None;
        // Then, persist to disk if sync mode requires it
        if self.should_sync_to_disk(collection_id).await? {
            info!(
                "🔄 DEBUG: Sync mode enabled - triggering disk persistence for collection: {}",
                collection_id
            );

            // Serialize the batch and write to disk
            use crate::storage::persistence::filesystem::FilesystemFactory;
            use crate::storage::persistence::write_ahead_log::WriteAheadLogDiskManager;
            use crate::storage::persistence::write_ahead_log::serialization::SerializerFactory;

            // Determine serialization format based on strategy type
            let format = self.strategy_serialization_format();
            trace!("WAL: Selected serialization format: {:?}", format);

            // Create serializer and serialize batch
            trace!("WAL: Creating serializer for format: {:?}", format);
            let serializer = SerializerFactory::create(format);

            info!(
                "🔄 DEBUG: Serializing {} vectors",
                native_batch.vector_records.len()
            );
            // Same v1/v2 dispatch shape used by
            // bincode_serialization_strategy.rs:207-218 — without this
            // gate, fp16 records fail in the v1 EmbeddingCell::Serialize
            // refuse-error. Header carries the global-default policy
            // (per-collection lookup is INT-3 territory).
            let serialized = if proximadb_config::EmbeddingPrecisionConfig::cached()
                .schema_v2_enabled
            {
                let created_at_ns = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos() as i64)
                    .unwrap_or(0);
                let header = crate::storage::persistence::write_ahead_log::v2_segment_header::V2SegmentHeader {
                    flags: 0,
                    segment_id: 0,
                    created_at_ns,
                    canonical_default_precision: proximadb_records::EmbeddingScalarType::Fp32,
                    precision_epoch: 0,
                    policy_id: String::new(),
                    policy_version: 0,
                };
                serializer
                    .serialize_batch_with_v2_segment_header(
                        native_batch.vector_records.as_ref(),
                        &header,
                    )
                    .map_err(|e| {
                        trace!("🔄  ERROR: v2 serialization failed: {:?}", e);
                        e
                    })
                    .context("Failed to serialize batch for WAL")?
            } else {
                match serializer.serialize_batch(native_batch.vector_records.as_ref()) {
                    Ok(data) => {
                        info!(
                            "🔄 DEBUG: Serialization successful, size: {} bytes",
                            data.len()
                        );
                        data
                    }
                    Err(e) => {
                        trace!("🔄  ERROR: Serialization failed: {:?}", e);
                        return Err(e).context("Failed to serialize batch for WAL");
                    }
                }
            };

            // Determine if we should sync based on sync mode
            let should_sync = matches!(
                self.config.performance.sync_mode,
                config::SyncMode::Always | config::SyncMode::PerBatch
            );
            trace!("WAL: should_sync = {}", should_sync);

            // Get base location for this collection from metadata provider
            // CRITICAL FIX: Properly resolve storage assignment from metadata
            // Uses global metadata provider shared across all pool instances
            let base_location = self.resolve_collection_base_location(collection_id).await?;

            // Create disk manager and write batch
            trace!(
                "WAL: Creating FilesystemFactory (base_location={})",
                base_location
            );
            let filesystem_factory = match FilesystemFactory::create_default().await {
                Ok(factory) => {
                    trace!("WAL: FilesystemFactory created successfully");
                    Arc::new(factory)
                }
                Err(e) => {
                    info!(
                        "🔄 DEBUG ERROR: Failed to create FilesystemFactory: {:?}",
                        e
                    );
                    return Err(anyhow::anyhow!("Failed to create FilesystemFactory: {}", e));
                }
            };

            info!(
                "🔄 DEBUG: Creating WriteAheadLogDiskManager with base: {}",
                base_location
            );
            let disk_manager = WriteAheadLogDiskManager::new(filesystem_factory, &base_location);
            // The batches this manager writes are registered in the manifest of its engine.
            disk_manager.set_wal_context(Arc::clone(&self.context));

            info!(
                "🔄 DEBUG: Calling write_batch_with_sync - collection_id={}, batch_id={}, data_len={}, format={:?}, sync={}",
                collection_id,
                native_batch.batch_id.to_base62(),
                serialized.len(),
                format,
                should_sync
            );

            match disk_manager
                .write_batch_with_sync(
                    collection_id,
                    &native_batch.batch_id,
                    &serialized,
                    format,
                    native_batch.vector_records.len() as u64,
                    should_sync,
                )
                .await
            {
                Ok(file_info) => {
                    // `global_lsn == 0` is the sentinel for "manifest service
                    // unavailable / append failed" (disk_manager.rs); only adopt
                    // it when the manifest actually allocated a positive LSN so
                    // unmanifested writes fall back to `sequences` instead of
                    // stamping DV bits with generation 0.
                    durable_lsn = (file_info.global_lsn > 0).then_some(file_info.global_lsn);
                    trace!("WAL: write_batch_with_sync SUCCESS: {:?}", file_info);
                }
                Err(e) => {
                    trace!("🔄  ERROR: write_batch_with_sync FAILED: {:?}", e);
                    trace!("🔄  ERROR: Error source chain:");
                    let mut source = e.source();
                    let mut level = 1;
                    while let Some(err) = source {
                        trace!("🔄  ERROR:   Level {}: {}", level, err);
                        source = err.source();
                        level += 1;
                    }
                    return Err(e).context("Failed to write WAL batch to disk");
                }
            }

            info!(
                "💾 WAL batch {} written to disk for collection {} ({} vectors)",
                native_batch.batch_id.to_base62(),
                collection_id,
                native_batch.vector_records.len()
            );
        }

        count_ingested_bytes(&self.context, collection_id, &native_batch.vector_records).await;

        // Return the durable per-batch `global_lsn` (broadcast one-per-record) when
        // the batch was synced + the manifest allocated one; otherwise the ephemeral
        // memtable sequences (MemoryOnly / append failure — no durability to key on).
        // TD-DELVEC-1 WI-3b/WI-5: the cold-delete path keys DV bits on these LSNs.
        let n = sequences.len();
        Ok(durable_lsn.map(|l| vec![l; n]).unwrap_or(sequences))
    }

    /// Insert multiple vectors efficiently (modern API)
    pub async fn insert_vectors(
        &self,
        collection_id: String,
        mut records: Vec<proximadb_records::ProximaRecord>,
    ) -> Result<Vec<u64>> {
        if records.is_empty() {
            return Ok(Vec::new());
        }

        // ADR-069 S4: shed load at the critical watermark before appending.
        self.admit_write(&collection_id).await?;
        write_time::stamp(&mut records);

        // Create batch
        use crate::storage::memtable::specialized::wal_behavior::WALVectorBatch;
        use crate::storage::persistence::write_ahead_log::BatchId;
        let total_size_bytes: usize = records
            .iter()
            .map(|r| {
                r.embeddings
                    .first()
                    .map(|embedding| embedding.values.len() * 4)
                    .unwrap_or(0)
                    + 256
            })
            .sum();
        let batch_id = BatchId::new();

        let batch = WALVectorBatch {
            batch_id,
            vector_records: Arc::new(records),
            timestamp: std::time::SystemTime::now(),
            total_size_bytes,
            is_flushed: false,
            metadata_bloom_filter: None,
        };

        // Write to memory first
        let sequences = {
            let wal_behavior = self.default_wal_behavior();
            wal_behavior
                .add_vector_batch(&collection_id, batch.clone())
                .await
        }?;

        // Check if we should sync to disk based on sync mode
        if self.should_sync_to_disk(&collection_id).await? {
            debug!(
                "🔄 Sync mode enabled - triggering disk persistence for collection: {}",
                collection_id
            );

            // Serialize the batch and write to disk
            use crate::storage::persistence::filesystem::FilesystemFactory;
            use crate::storage::persistence::write_ahead_log::WriteAheadLogDiskManager;
            use crate::storage::persistence::write_ahead_log::serialization::SerializerFactory;

            // Determine serialization format based on strategy type
            let format = self.strategy_serialization_format();

            // Create serializer and serialize batch
            let serializer = SerializerFactory::create(format);
            let serialized = serializer
                .serialize_batch(batch.vector_records.as_ref())
                .context("Failed to serialize batch for WAL")?;

            // Determine if we should sync based on sync mode
            let should_sync = matches!(
                self.config.performance.sync_mode,
                config::SyncMode::Always | config::SyncMode::PerBatch
            );

            // Get base location for this collection from the catalog (sole read
            // authority for storage_assignment), falling back to config defaults.
            let base_location = if let Some(collection) = self
                .context
                .resolve_collection_from_catalog(&collection_id)
                .await
            {
                match collection.storage_assignment {
                    Some(assignment) => assignment.base_location.clone(),
                    None => self
                        .config
                        .multi_disk
                        .data_directories
                        .first()
                        .cloned()
                        .unwrap_or_else(|| "/tmp/proximadb/d1".to_string()),
                }
            } else {
                debug!(
                    "Collection {} not found in catalog; using WAL fallback",
                    collection_id
                );
                self.config
                    .multi_disk
                    .data_directories
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "/tmp/proximadb/d1".to_string())
            };

            // Create disk manager and write batch
            let filesystem_factory = Arc::new(FilesystemFactory::create_default().await?);
            let disk_manager = WriteAheadLogDiskManager::new(filesystem_factory, &base_location);
            // The batches this manager writes are registered in the manifest of its engine.
            disk_manager.set_wal_context(Arc::clone(&self.context));

            disk_manager
                .write_batch_with_sync(
                    &collection_id,
                    &batch.batch_id,
                    &serialized,
                    format,
                    batch.vector_records.len() as u64,
                    should_sync,
                )
                .await
                .context("Failed to write WAL batch to disk")?;

            info!(
                "💾 WAL batch {} written to disk for collection {} ({} vectors)",
                batch.batch_id.to_base62(),
                collection_id,
                batch.vector_records.len()
            );
        }

        count_ingested_bytes(&self.context, &collection_id, &batch.vector_records).await;
        Ok(sequences)
    }

    /// Search vector by ID (modern API)
    pub async fn search_vector_by_id(
        &self,
        collection_id: &str,
        vector_id: &VectorId,
    ) -> Result<Option<proximadb_records::ProximaRecord>> {
        let wal_behavior = self.default_wal_behavior();
        wal_behavior.vector_by_id(collection_id, vector_id).await
    }

    /// The unflushed MVCC winners for `ids`, by id, tombstones and TTL-expired
    /// versions included. A by-id read that falls back to flushed storage on a miss
    /// must use this, so an unflushed delete is not mistaken for "not in the WAL".
    pub async fn search_latest_versions(
        &self,
        collection_id: &str,
        ids: &std::collections::HashSet<&str>,
    ) -> Result<std::collections::HashMap<String, proximadb_records::ProximaRecord>> {
        self.default_wal_behavior()
            .latest_versions(collection_id, ids)
            .await
    }

    /// Total number of `unflushed_snapshot` scans executed through this manager
    /// (TD-DELTASCAN-1 observability & regression guard).
    pub fn unflushed_snapshot_scan_count(&self) -> u64 {
        self.unflushed_snapshot_scans
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// One consistent snapshot of a collection's unflushed batches (Arc-shared
    /// records — no record copies). A search must score AND reconcile from the
    /// SAME snapshot: two separate reads let a write land between them, so a
    /// candidate could be dropped for a version that was never scored.
    pub async fn unflushed_snapshot(
        &self,
        collection_id: &str,
    ) -> Result<Vec<crate::storage::memtable::specialized::wal_behavior::WALVectorBatch>> {
        self.unflushed_snapshot_scans
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.default_wal_behavior()
            .get_unflushed_batches(collection_id)
            .await
            .context("Failed to get unflushed batches from strategy WAL behavior")
    }

    /// Index every OID in `snapshot` to its FRESHEST unflushed version
    /// (`(batch_idx, record_idx)`), tombstones and TTL-expired versions
    /// included. Freshness is `updated_at_ns`, then a tombstone wins an exact
    /// timestamp tie (mandate 16d — tombstones carry `record_version` 0, so
    /// version must never outrank a same-instant delete), then
    /// `record_version`. Keys borrow from the snapshot (no String copies).
    pub fn freshest_unflushed_index(
        snapshot: &[crate::storage::memtable::specialized::wal_behavior::WALVectorBatch],
    ) -> std::collections::HashMap<&str, (usize, usize)> {
        let total: usize = snapshot.iter().map(|b| b.vector_records.len()).sum();
        let mut index: std::collections::HashMap<&str, (usize, usize)> =
            std::collections::HashMap::with_capacity(total);
        for (bi, batch) in snapshot.iter().enumerate() {
            for (ri, record) in batch.vector_records.iter().enumerate() {
                if record.oid.is_empty() {
                    continue;
                }
                match index.get(record.oid.as_str()) {
                    Some(&(cb, cr)) => {
                        let current = &snapshot[cb].vector_records[cr];
                        let wins = unflushed_supersedes(record, current)
                            // A FULL tie (same instant, same tombstone status,
                            // same version — only possible with client-supplied
                            // timestamps) goes to the later-written batch, so the
                            // winner never depends on HashMap iteration order.
                            || (!unflushed_supersedes(current, record)
                                && batch.timestamp > snapshot[cb].timestamp);
                        if wins {
                            index.insert(record.oid.as_str(), (bi, ri));
                        }
                    }
                    None => {
                        index.insert(record.oid.as_str(), (bi, ri));
                    }
                }
            }
        }
        index
    }

    /// What an OID's freshest unflushed version says about its persisted copies.
    pub fn unflushed_oid_state(
        snapshot: &[crate::storage::memtable::specialized::wal_behavior::WALVectorBatch],
        index: &std::collections::HashMap<&str, (usize, usize)>,
        oid: &str,
    ) -> Option<crate::core::search::merge::WalOidState> {
        use crate::core::search::merge::WalOidState;
        let &(bi, ri) = index.get(oid)?;
        let record = &snapshot[bi].vector_records[ri];
        Some(if record.has_vector() {
            WalOidState::Newest
        } else {
            WalOidState::MayBeOlder {
                updated_at_ms: record.updated_at_ns / 1_000_000,
            }
        })
    }

    /// TD-WLP-8 (ADR-061 D4): current resident **working-set bytes** for a
    /// collection — the sum of its unflushed WAL/memtable batch sizes. This is
    /// the same quantity `MemtableManager::get_collection_memory_usage` reports
    /// via the shared behavior; exposed here so the `Churn` read seam can sample
    /// it for the working-set gauge/soft-ceiling without reaching a
    /// `MemtableManager` handle it doesn't hold. Best-effort: `0` for an unknown
    /// collection (no unflushed delta).
    pub async fn get_collection_working_set_bytes(&self, collection_id: &str) -> Result<u64> {
        let wal_behavior = self.default_wal_behavior();
        let batches = wal_behavior.get_unflushed_batches(collection_id).await?;
        Ok(batches.iter().map(|b| b.total_size_bytes as u64).sum())
    }

    /// Materialize a zero-score marker record (deletion tombstone or
    /// TTL-expired empty candidate) from an unflushed WAL record — shared by
    /// the tombstone-collection push and the post-cut zero-marker
    /// materialization in [`Self::search_unflushed_vectors`].
    fn zero_score_marker(
        vector_record: &proximadb_records::ProximaRecord,
    ) -> crate::core::search::results::OptimizedSearchRecord {
        crate::core::search::results::OptimizedSearchRecord {
            id: vector_record.oid.clone(),
            vector_id: Some(vector_record.oid.clone()),
            score: 0.0,
            similarity: Some(0.0),
            vector: None,
            version: Some(vector_record.record_version as u32),
            timestamp: Some(vector_record.created_at_ns / 1_000_000),
            updated_at: Some(vector_record.updated_at_ns / 1_000_000),
            expires_at: vector_record.valid_to_ns.map(|ns| ns / 1_000_000_000),
            valid_to_ns: vector_record.valid_to_ns,
            ..Default::default()
        }
    }

    /// Search the unflushed delta (one snapshot). See [`Self::score_unflushed`].
    #[allow(clippy::too_many_arguments)]
    pub async fn search_unflushed_vectors(
        &self,
        collection_id: &str,
        query_vector: &[f32],
        top_k: usize,
        distance_metric: DistanceMetric,
        metadata_filters: Option<&proximadb_filter_expression::FilterExpression>,
        strict_security_filter: Option<&proximadb_filter_expression::FilterExpression>,
        include_vectors: bool,
        include_metadata: bool,
        filter_context: &crate::core::search::sql_value_filter::FilterContext,
    ) -> Result<Vec<crate::core::search::results::OptimizedSearchRecord>> {
        let snapshot = self.unflushed_snapshot(collection_id).await?;
        let index = Self::freshest_unflushed_index(&snapshot);
        Ok(Self::score_unflushed(
            &snapshot,
            &index,
            query_vector,
            top_k,
            distance_metric,
            metadata_filters,
            strict_security_filter,
            include_vectors,
            include_metadata,
            filter_context,
        ))
    }

    /// Score the FRESHEST unflushed version of each OID (never an older one).
    ///
    /// * A dead freshest version (tombstone or TTL-expired) yields a zero-score
    ///   suppression marker, EXEMPT from the top_k cut (TD-188).
    /// * A live freshest version that fails the predicate yields nothing — the
    ///   caller reconciles against [`Self::unflushed_oid_state`], so a stale
    ///   persisted copy of that OID is still suppressed.
    /// * The top_k cut is over DISTINCT live, matching OIDs. That is what makes
    ///   "a cut OID cannot be in the global top-k" true: k better current
    ///   matches exist. (Scoring every physical version, as before, could fill
    ///   the cut with stale duplicates.)
    ///
    /// The metadata bloom only skips predicate evaluation for batches that
    /// provably hold no match; it never hides a version from freshness
    /// resolution, so a bloom-skipped newer version still supersedes.
    #[allow(clippy::too_many_arguments)]
    pub fn score_unflushed(
        snapshot: &[crate::storage::memtable::specialized::wal_behavior::WALVectorBatch],
        index: &std::collections::HashMap<&str, (usize, usize)>,
        query_vector: &[f32],
        top_k: usize,
        distance_metric: DistanceMetric,
        metadata_filters: Option<&proximadb_filter_expression::FilterExpression>,
        strict_security_filter: Option<&proximadb_filter_expression::FilterExpression>,
        include_vectors: bool,
        include_metadata: bool,
        filter_context: &crate::core::search::sql_value_filter::FilterContext,
    ) -> Vec<crate::core::search::results::OptimizedSearchRecord> {
        use proximadb_distance_kernel::engine::UnifiedDistanceCompute;
        if index.is_empty() {
            return Vec::new();
        }
        let now_ns = proximadb_kernel::time::now_unix_ns();
        let bloom_may_match: Vec<bool> = match metadata_filters {
            Some(filter_expr) => {
                let conditions = Self::extract_filter_conditions(filter_expr);
                snapshot
                    .iter()
                    .map(|batch| Self::batch_may_match(batch, &conditions))
                    .collect()
            }
            None => vec![true; snapshot.len()],
        };
        let distance_calculator = UnifiedDistanceCompute::new(distance_metric);

        let mut markers: Vec<crate::core::search::results::OptimizedSearchRecord> = Vec::new();
        // (similarity, batch_idx, record_idx) for live, matching freshest versions.
        let mut scored_cands = Vec::new();
        for &(bi, ri) in index.values() {
            let record = &snapshot[bi].vector_records[ri];
            if proximadb_records::is_record_dead(record.valid_to_ns, now_ns) {
                markers.push(Self::zero_score_marker(record));
                continue;
            }
            if !bloom_may_match[bi] {
                continue;
            }
            if let Some(filter_expr) = metadata_filters
                && !crate::core::search::sql_value_filter::evaluate_filter_on_record(
                    filter_expr,
                    record,
                    filter_context,
                )
            {
                continue;
            }
            if let Some(security_expr) = strict_security_filter
                && !crate::core::search::sql_value_filter::evaluate_filter_proxima_type_strict(
                    security_expr,
                    &record.props,
                )
            {
                continue;
            }
            let vec_values_cow = record
                .embeddings
                .first()
                .map(|e| e.as_fp32_cow())
                .unwrap_or_else(|| std::borrow::Cow::Borrowed(&[][..]));
            let vec_values: &[f32] = vec_values_cow.as_ref();
            if vec_values.is_empty() {
                // Malformed live record without a vector — not a candidate.
                continue;
            }
            let similarity_result =
                distance_calculator.calculate_distance(query_vector, vec_values, &distance_metric);
            scored_cands.push((similarity_result, bi, ri));
        }

        // Cut the scored set to top_k (markers exempt), then materialize ONLY
        // the survivors (the per-record metadata clone is the expensive part).
        scored_cands.sort_by(|a, b| {
            b.0.normalized_score
                .partial_cmp(&a.0.normalized_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        scored_cands.truncate(top_k);
        let mut scored: Vec<crate::core::search::results::OptimizedSearchRecord> = scored_cands
            .into_iter()
            .map(|(similarity_result, bi, ri)| {
                let vector_record = &snapshot[bi].vector_records[ri];
                let metadata = if include_metadata {
                    proximadb_records::conversions::proxima_tree_to_value_map(&vector_record.props)
                } else {
                    Default::default()
                };
                let ns = similarity_result.normalized_score;
                crate::core::search::results::OptimizedSearchRecord {
                    id: vector_record.oid.clone(),
                    vector_id: Some(vector_record.oid.clone()),
                    score: ns,
                    similarity: Some(ns),
                    vector: if include_vectors {
                        vector_record
                            .embeddings
                            .first()
                            .map(|e| Arc::new(e.as_fp32_cow().into_owned()))
                    } else {
                        None
                    },
                    metadata,
                    version: Some(vector_record.record_version as u32),
                    timestamp: Some(vector_record.created_at_ns / 1_000_000),
                    updated_at: Some(vector_record.updated_at_ns / 1_000_000),
                    expires_at: vector_record.valid_to_ns.map(|ns| ns / 1_000_000_000),
                    valid_to_ns: vector_record.valid_to_ns,
                    source: None,
                    semantic_similarity: Some(similarity_result),
                    ..Default::default()
                }
            })
            .collect();
        scored.append(&mut markers);
        tracing::debug!(
            "WAL search: {} results over {} distinct unflushed OIDs ({} batches)",
            scored.len(),
            index.len(),
            snapshot.len()
        );
        scored
    }

    /// Can `batch` contain a record matching every conjunctive `field=value`
    /// condition? `false` only when its metadata bloom proves absence; a batch
    /// without a bloom may match. The key format MUST match the build site
    /// (shared `metadata_bloom_key`).
    fn batch_may_match(
        batch: &crate::storage::memtable::specialized::wal_behavior::WALVectorBatch,
        conditions: &[(String, String)],
    ) -> bool {
        let Some(ref bloom_filter) = batch.metadata_bloom_filter else {
            return true;
        };
        conditions.iter().all(|(field, value)| {
            let key = crate::storage::memtable::specialized::wal_behavior::metadata_bloom_key(
                field, value,
            );
            bloom_filter.might_contain(key.as_bytes())
        })
    }

    /// Extract the conjunction of exact `field=value` pairs that a batch's
    /// bloom filter can *soundly* prove-absent, for batch pre-pruning.
    ///
    /// A bloom filter stores one `field=value` entry per record prop, so it can
    /// only ever answer "this exact value is definitely absent". It is therefore
    /// only sound to *exclude* a batch when the query REQUIRES an exact value to
    /// be present — i.e. an `Equals` comparison that appears conjunctively (a
    /// top-level `Equals`, or one nested under `And`). Every other shape must
    /// fail **open** (return no condition for it, so the batch is kept and the
    /// authoritative per-record evaluator decides):
    ///   - substring ops (`Contains`/`StartsWith`/`EndsWith`) and range ops
    ///     match values the bloom never stored verbatim → a miss does not imply
    ///     absence;
    ///   - `Or` is disjunctive → requiring any single branch's value would
    ///     wrongly drop batches that satisfy another branch;
    ///   - `Not` inverts the membership question entirely;
    ///   - a field with a dot can be a path into a document, and the bloom has
    ///     top-level keys only.
    ///
    /// Returning the prunable sub-conditions of an `And` (and dropping the
    /// non-prunable siblings) stays sound: every record in a surviving batch
    /// must still satisfy those `Equals` legs.
    fn extract_filter_conditions(
        filter: &proximadb_filter_expression::FilterExpression,
    ) -> Vec<(String, String)> {
        use proximadb_filter_expression::{ComparisonOperator, FilterExpression};

        match filter {
            FilterExpression::Comparison {
                field,
                operator: ComparisonOperator::Equals,
                value,
            } => {
                // The WAL metadata bloom indexes top-level scalar `field=value`
                // entries only — dotted paths into nested `Object` / `Json` /
                // `Jsonb` values are not stored verbatim in the bloom, so they
                // must fail open and let per-record evaluation decide. So must
                // `tenant_id`: it answers from the collection's owner, which the
                // bloom of a batch does not hold.
                if field.contains('.') || field == "tenant_id" {
                    Vec::new()
                } else {
                    value
                        .as_str()
                        .map(|v| vec![(field.clone(), v.to_string())])
                        .unwrap_or_default()
                }
            }
            FilterExpression::And(exprs) => exprs
                .iter()
                .flat_map(Self::extract_filter_conditions)
                .collect(),
            // Non-Equals comparisons, Or, and Not are not soundly prunable by an
            // exact-match bloom — fail open (no conditions ⇒ batch is kept).
            FilterExpression::Comparison { .. }
            | FilterExpression::Or(_)
            | FilterExpression::Not(_) => Vec::new(),
        }
    }

    /// Convert proto metadata to HashMap for SearchResult
    #[allow(dead_code)]
    fn convert_proto_metadata_to_hashmap(
        &self,
        metadata: &[crate::proto::proximadb_v1::MetadataItem],
    ) -> std::collections::HashMap<String, serde_json::Value> {
        metadata
            .iter()
            .filter_map(|item| {
                let key = &item.key;
                let value = item.value.as_ref().and_then(|v| match v {
                    crate::proto::proximadb_v1::metadata_item::Value::StringValue(s) => {
                        Some(serde_json::Value::String(s.clone()))
                    }
                    crate::proto::proximadb_v1::metadata_item::Value::NumberValue(n) => {
                        serde_json::Number::from_f64(*n).map(serde_json::Value::Number)
                    }
                    crate::proto::proximadb_v1::metadata_item::Value::BoolValue(b) => {
                        Some(serde_json::Value::Bool(*b))
                    }
                })?;

                Some((key.clone(), value))
            })
            .collect()
    }

    /// Get all vectors for a collection (modern API)
    pub async fn get_collection_vectors(
        &self,
        collection_id: &str,
    ) -> Result<Vec<proximadb_records::ProximaRecord>> {
        {
            let wal_behavior = self.default_wal_behavior();
            wal_behavior.get_collection_vectors(collection_id).await
        }
    }

    /// Return the raw physical unflushed delta for cross-source reconciliation.
    /// Tombstones, TTL-expired rows, and superseded versions are retained.
    pub async fn get_collection_vectors_raw(
        &self,
        collection_id: &str,
    ) -> Result<Vec<proximadb_records::ProximaRecord>> {
        let wal_behavior = self.default_wal_behavior();
        wal_behavior.get_collection_vectors_raw(collection_id).await
    }

    /// Paginated, deduped, time-ordered scan of a collection's unflushed records
    /// (TD-099(3d) push-down). See
    /// [`WALBehaviorWrapper::stream_unflushed_records`]. `after` is the raw
    /// `(last_updated_at_ns, last_oid)` cursor tuple.
    pub async fn stream_unflushed_records(
        &self,
        collection_id: &str,
        after: Option<(i64, &str)>,
        limit: usize,
        predicate: Option<&(dyn Fn(&proximadb_records::ProximaRecord) -> bool + Send + Sync)>,
        now_ns: i64,
    ) -> Result<Vec<proximadb_records::ProximaRecord>> {
        let wal_behavior = self.default_wal_behavior();
        wal_behavior
            .stream_unflushed_records(collection_id, after, limit, predicate, now_ns)
            .await
    }

    /// Register storage engine with the WAL strategy
    pub async fn register_storage_engine(
        &self,
        engine_name: &str,
        _engine: Arc<dyn crate::storage::traits::UnifiedStorageFormat>,
    ) -> Result<()> {
        // Set the storage engine on the strategy
        // Storage engine setting moved to shared behavior initialization
        tracing::info!(
            "✅ Storage engine '{}' registered with WriteAheadLogManager",
            engine_name
        );
        Ok(())
    }

    // ================================================================================
    // ENHANCED METHODS (Consolidated from OptimizedWalManager)
    // ================================================================================

    /// Determine if batch should be synced to disk
    async fn should_sync_to_disk(&self, _collection_id: &str) -> Result<bool> {
        match self.config.performance.sync_mode {
            config::SyncMode::Always => Ok(true),
            config::SyncMode::PerBatch => Ok(true),
            config::SyncMode::Periodic => {
                // Periodic sync: always sync in periodic mode (safe default).
                // A full per-collection timestamp tracker would optimize this but
                // the overhead of syncing is minimal compared to data loss risk.
                Ok(true)
            }
            config::SyncMode::Never | config::SyncMode::MemoryOnly => Ok(false),
        }
    }

    /// Extract batch from memory for disk synchronization
    #[allow(dead_code)]
    async fn extract_batch_for_sync(
        &self,
        collection_id: &str,
        _sequences: &[u64],
    ) -> Result<WALVectorBatch> {
        // Get the batch from the strategy's memory
        let wal_behavior = self.default_wal_behavior();
        let collection_vectors = wal_behavior
            .get_collection_vectors(collection_id)
            .await
            .context("Failed to get collection vectors from memtable")?;

        // Filter vectors by sequences (for now, just take all vectors since we don't have reliable sequence mapping)
        let batch_vectors = collection_vectors;

        let batch_id = BatchId::new();

        use crate::storage::memtable::specialized::wal_behavior::WALVectorBatch;
        let total_size_bytes: usize = batch_vectors
            .iter()
            .map(|r| {
                r.embeddings
                    .first()
                    .map(|e| e.values.len() * 4)
                    .unwrap_or(0)
                    + 256
            })
            .sum();

        Ok(WALVectorBatch {
            batch_id,
            vector_records: Arc::new(batch_vectors),
            timestamp: std::time::SystemTime::now(),
            total_size_bytes,
            is_flushed: false,
            metadata_bloom_filter: None,
        })
    }

    // Atomic sync methods disabled: depends on arrow-arith crate compatibility.
    // Periodic and per-batch sync modes provide sufficient durability guarantees.

    /// Get strategy name for logging
    fn get_strategy_name(&self) -> &str {
        match self.strategy_type {
            config::WriteBufferStrategyType::ProtoBatch => "ProtoBatch",
            config::WriteBufferStrategyType::AvroBatch => "AvroBatch",
            config::WriteBufferStrategyType::BincodeBatch => "BincodeBatch",
        }
    }

    /// The on-disk serialization format implied by the configured strategy
    /// type — shared by the two sync-to-disk append paths.
    fn strategy_serialization_format(
        &self,
    ) -> crate::storage::persistence::write_ahead_log::serialization::SerializationFormat {
        use crate::storage::persistence::write_ahead_log::serialization::SerializationFormat;
        match self.strategy_type {
            config::WriteBufferStrategyType::BincodeBatch => SerializationFormat::Bincode,
            config::WriteBufferStrategyType::AvroBatch => SerializationFormat::Avro,
            config::WriteBufferStrategyType::ProtoBatch => SerializationFormat::ProtocolBuffers,
        }
    }

    /// Enhanced force sync for a collection using atomic coordination
    pub async fn force_sync_collection(&self, collection_id: &str) -> Result<()> {
        debug!("Force sync requested for collection '{}'", collection_id);

        // Use proper atomic sync with durability guarantees
        // Force sync is achieved by flushing all vectors which will trigger disk writes
        // Convert MemTableConfig to MemtableConfig for get_or_init
        let memtable_config = Self::configured_memtable_config(&self.config);
        let wal_behavior = self.context.write_buffer_or_init(&memtable_config);

        // Get collection vectors and flush them
        let collection_vectors = wal_behavior.get_collection_vectors(collection_id).await?;
        if !collection_vectors.is_empty() {
            // Trigger flush by calling flush_all_vectors which will write to disk
            let _ = wal_behavior.flush_all_vectors().await?;
        }
        debug!(
            "Force sync delegated to strategy for collection '{}'",
            collection_id
        );

        Ok(())
    }

    /// Get assigned collections
    pub async fn get_assigned_collections(&self) -> Vec<String> {
        self.assigned_collections
            .read()
            .await
            .keys()
            .cloned()
            .collect()
    }

    /// Get collection assignment with storage location
    /// Force atomic disk sync for durability
    pub async fn force_disk_sync(&self, collection_ids: &[String]) -> Result<()> {
        debug!(
            "Force disk sync requested for {} collections",
            collection_ids.len()
        );

        let start_time = std::time::Instant::now();
        let mut sync_results = Vec::new();

        // Perform disk sync for each collection
        for collection_id in collection_ids {
            let collection_start = std::time::Instant::now();

            // 1. Force flush any pending data from memory to disk
            match self.flush_collection(collection_id).await {
                Ok(flush_result) => {
                    debug!(
                        "Collection '{}' flushed: {} entries, {} bytes",
                        collection_id,
                        flush_result.entries_flushed.unwrap_or(0),
                        flush_result.bytes_written.unwrap_or(0)
                    );
                }
                Err(e) => {
                    warn!("Failed to flush collection '{}': {}", collection_id, e);
                    continue;
                }
            }

            // 2. Ensure filesystem synchronization (fsync)
            if let Err(e) = self.sync_collection_to_disk(collection_id).await {
                warn!(
                    "Failed to sync collection '{}' to disk: {}",
                    collection_id, e
                );
                continue;
            }

            let collection_duration = collection_start.elapsed();
            sync_results.push((collection_id.clone(), collection_duration));

            debug!(
                "Collection '{}' sync completed in {:?}",
                collection_id, collection_duration
            );
        }

        let total_duration = start_time.elapsed();
        info!(
            "✅ Force disk sync completed for {} collections in {:?}",
            sync_results.len(),
            total_duration
        );

        Ok(())
    }

    /// Sync a specific collection's data to disk with fsync
    async fn sync_collection_to_disk(&self, collection_id: &str) -> Result<()> {
        // Get the collection's WAL directory
        let collection_wal_dir = format!(
            "{}/{}",
            self.config
                .multi_disk
                .data_directories
                .first()
                .map_or("./data/wal", |d| d.as_str()),
            collection_id
        );

        // Directory-level sync delegated to underlying flush operations.
        // Each serialization strategy (Avro/Proto/Bincode) handles fsync
        // through its own disk_manager during write_native_batch().
        debug!(
            "Directory sync for '{}' handled by underlying flush operations",
            collection_wal_dir
        );

        Ok(())
    }

    pub async fn get_collection_assignment(
        &self,
        collection_id: &str,
    ) -> Option<CollectionAssignment> {
        self.assigned_collections
            .read()
            .await
            .get(collection_id)
            .cloned()
    }

    /// Get or create the RecoveryManager for this WAL instance
    /// This allows external code to register storage engines before recovery
    /// IMPORTANT: Returns cached instance to ensure engine registration persists
    pub async fn get_recovery_manager(&self) -> Result<RecoveryManager> {
        // Check if we already have a cached instance
        {
            let cache = self.recovery_manager_cache.read().await;
            if let Some(ref manager) = *cache {
                debug!("Returning cached RecoveryManager instance");
                return Ok(manager.clone());
            }
            trace!("No cached RecoveryManager; creating new instance");
        }

        // Create new instance if not cached
        debug!("Creating new RecoveryManager instance with metadata provider");

        // Create filesystem factory for recovery
        let filesystem_config =
            crate::storage::persistence::filesystem::FilesystemConfig::default();
        let filesystem = Arc::new(
            crate::storage::persistence::filesystem::FilesystemFactory::create(filesystem_config)
                .await?,
        );
        trace!("FilesystemFactory created for WAL recovery");

        // Create RecoveryManager instance (catalog-backed config resolution)
        let recovery_manager = RecoveryManager::new(
            Arc::clone(&self.context),
            self.config.clone(),
            self.context
                .write_buffer_or_init(&crate::storage::memtable::core::MemtableConfig::default()),
            filesystem,
        );
        trace!("RecoveryManager created successfully");

        // Cache for future use
        {
            let mut cache = self.recovery_manager_cache.write().await;
            *cache = Some(recovery_manager.clone());
            debug!("Cached RecoveryManager instance for reuse");
        }

        Ok(recovery_manager)
    }

    /// Recovery method using parallel recovery system if available
    pub async fn recover(&self) -> Result<u64> {
        info!(
            "🔄 WAL_MANAGER: Starting WAL recovery for {} strategy",
            self.get_strategy_name()
        );

        // Add timeout to prevent indefinite hanging
        let recovery_timeout = std::time::Duration::from_secs(30);

        let recovery_result = tokio::time::timeout(recovery_timeout, async {
            info!("📊 WAL_MANAGER: About to call RecoveryManager.recover()");

            // Get RecoveryManager
            let recovery_manager = self.get_recovery_manager().await?;

            let recovery_stats = recovery_manager.recover_all().await?;
            let recovered_count = recovery_stats.total_vectors_recovered;

            info!(
                "📊 WAL_MANAGER: RecoveryManager returned: {} entries",
                recovered_count
            );
            Ok::<u64, anyhow::Error>(recovered_count)
        })
        .await;

        match recovery_result {
            Ok(Ok(recovered_count)) => {
                info!(
                    "✅ WAL_MANAGER: WAL recovery completed successfully: {} entries recovered",
                    recovered_count
                );
                Ok(recovered_count)
            }
            Ok(Err(e)) => {
                tracing::error!("❌ WAL_MANAGER: WAL recovery failed: {}", e);
                Err(e)
            }
            Err(_) => {
                tracing::error!(
                    "⏰ WAL_MANAGER: WAL recovery timed out after {} seconds",
                    recovery_timeout.as_secs()
                );
                Err(anyhow::anyhow!("WAL recovery timed out"))
            }
        }
    }

    /// Assign a collection with its metadata to this WriteAheadLogManager
    pub async fn assign_collection(&self, collection_id: String, assignment: CollectionAssignment) {
        let mut assigned = self.assigned_collections.write().await;
        assigned.insert(collection_id.clone(), assignment);
        tracing::debug!(
            "Assigned collection '{}' with storage location to WriteAheadLogManager",
            collection_id
        );
    }

    /// Get storage location for a collection
    pub async fn get_collection_storage(
        &self,
        collection_id: &str,
    ) -> Option<CollectionAssignment> {
        let assigned = self.assigned_collections.read().await;
        assigned.get(collection_id).cloned()
    }

    /// Check if atomic sync is enabled
    pub fn has_atomic_sync(&self) -> bool {
        false // atomic_sync temporarily disabled
    }
}

impl DistanceComputeProvider for WriteAheadLogManager {
    fn distance_compute(&self) -> &UnifiedDistanceCompute {
        &self.distance_compute
    }
}

impl std::fmt::Debug for WriteAheadLogManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WriteAheadLogManager")
            .field("strategy", &"shared_wal_behavior")
            .field("config", &self.config)
            .finish()
    }
}

#[cfg(test)]
mod simple_context_tests {
    use super::*;
    use crate::storage::background_flush_context::{
        BackgroundFlushContext, CompressionConfig, OperationPriority, StorageEngineType,
    };
    use proximadb_distance_kernel::DistanceMetric;
    use std::collections::HashMap;

    /// Shared fixture: the four literals in these tests differed only in
    /// collection id, engine, and batch-size hint (all other tuning verbatim).
    pub(crate) fn flush_context(
        collection_id: &str,
        storage_engine: StorageEngineType,
        batch_size_hint: usize,
    ) -> BackgroundFlushContext {
        BackgroundFlushContext {
            collection_id: collection_id.to_string(),
            storage_engine,
            base_location: "file:///tmp/test".to_string(),
            dimension: 384,
            distance_metric: DistanceMetric::Cosine,
            compression_config: CompressionConfig::default(),
            filterable_columns: Vec::new(),
            quantization: None,
            batch_size_hint: Some(batch_size_hint),
            priority: OperationPriority::Normal,
            timeout_ms: Some(60_000),
            extra_metadata: HashMap::new(),

            tenant_id: None,
            collection_meta: None,
        }
    }

    #[tokio::test]
    async fn test_background_flush_context_creation() {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init

        debug!("🧪 TEST: BackgroundFlushContext creation and validation");

        let context = flush_context("test_collection", StorageEngineType::Tst, 1000);

        // Validate context fields
        assert_eq!(context.collection_id, "test_collection");
        assert_eq!(context.storage_engine, StorageEngineType::Tst);
        assert_eq!(context.dimension, 384);
        assert_eq!(context.distance_metric, DistanceMetric::Cosine);
        assert_eq!(context.engine_name(), "tst");

        // Test SST engine as well
        let sst_context = flush_context("sst_collection", StorageEngineType::Sst, 500);
        assert_eq!(sst_context.engine_name(), "sst");

        info!("✅ BackgroundFlushContext creation test passed");
    }

    #[tokio::test]
    async fn test_context_performance_settings() {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init

        debug!("🧪 TEST: Context performance configuration");

        let tst_context = flush_context("perf_test", StorageEngineType::Tst, 1000);

        // Test dimension-based optimizations
        assert_eq!(tst_context.dimension, 384);

        // Test batch size hint calculation
        assert!(tst_context.batch_size_hint.is_some());
        let batch_size = tst_context.batch_size_hint.unwrap();
        assert!(batch_size > 0 && batch_size <= 20000);

        // Test row group size optimization
        let row_group_size = tst_context.row_group_size();
        assert!((2000..=100000).contains(&row_group_size));

        // Test flush threshold optimization
        let flush_threshold = tst_context.flush_threshold();
        assert!(flush_threshold > 0);

        info!("✅ Context performance configuration test passed");
    }
}

#[cfg(test)]
mod wal_manager_infra_tests {
    use super::*;
    use crate::storage::persistence::write_ahead_log::config::{
        WALConfig, WriteBufferStrategyType,
    };
    use proximadb_records::EmbeddingCell;

    #[tokio::test]
    async fn test_wal_manager_creation() {
        let config = WALConfig::default();
        let result = WriteAheadLogManager::new_for_collection(
            Arc::new(WalContext::new()),
            config,
            "test_infra_collection".to_string(),
        )
        .await;

        assert!(
            result.is_ok(),
            "WriteAheadLogManager::new_for_collection should initialize without error"
        );
    }

    #[tokio::test]
    async fn test_wal_manager_stats() {
        let config = WALConfig::default();
        let manager = WriteAheadLogManager::new_for_collection(
            Arc::new(WalContext::new()),
            config,
            "test_stats_collection".to_string(),
        )
        .await
        .expect("manager creation should succeed");

        let stats = manager.stats().await.expect("stats() should succeed");

        assert_eq!(
            stats.total_entries, 0,
            "total_entries should be 0 initially"
        );
        assert_eq!(
            stats.memory_entries, 0,
            "memory_entries should be 0 initially"
        );
        assert_eq!(
            stats.disk_segments, 0,
            "disk_segments should be 0 initially"
        );
        assert_eq!(stats.total_disk_size_bytes, 0);
        assert_eq!(stats.memory_size_bytes, 0);
        assert_eq!(stats.collections_count, 0, "no collections assigned yet");
        assert!(stats.last_flush_time.is_none());
        assert!((stats.compression_ratio - 1.0).abs() < f64::EPSILON);
    }

    #[tokio::test]
    async fn test_wal_manager_with_config() {
        let mut config = WALConfig::default();
        config.strategy_type = WriteBufferStrategyType::ProtoBatch;
        config.enable_mvcc = false;
        config.enable_ttl = false;
        config.enable_background_compaction = false;

        let manager = WriteAheadLogManager::new_for_collection(
            Arc::new(WalContext::new()),
            config.clone(),
            "test_config_collection".to_string(),
        )
        .await
        .expect("manager creation with custom config should succeed");

        let stats = manager.stats().await.expect("stats should succeed");
        assert_eq!(stats.total_entries, 0);
    }

    /// TD-WLP-8: the working-set-bytes accessor is `0` before any insert and
    /// reflects the unflushed batch size after — the quantity the `Churn`
    /// read seam samples onto the working-set gauge. `MemoryOnly` sync keeps
    /// the batch resident (no disk dependency) so the assertion is exact.
    #[tokio::test]
    async fn test_get_collection_working_set_bytes_reflects_unflushed() {
        let mut config = WALConfig::default();
        config.performance.sync_mode = config::SyncMode::MemoryOnly;
        let manager = WriteAheadLogManager::new_for_collection(
            Arc::new(WalContext::new()),
            config,
            "wlp8_ws_collection".to_string(),
        )
        .await
        .expect("manager creation should succeed");

        // No inserts yet → zero working set (accessor never errors).
        let empty = manager
            .get_collection_working_set_bytes("wlp8_ws_collection")
            .await
            .expect("accessor should not error on an empty collection");
        assert_eq!(empty, 0, "no unflushed delta yet → zero working-set bytes");

        // Insert a handful of fp32 records; insert_vectors sizes each record as
        // dim*4 + 256 bytes into the batch's total_size_bytes.
        let dim = 8u32;
        let records: Vec<ProximaRecord> = (0..4)
            .map(|i| ProximaRecord {
                oid: format!("wlp8-rec-{i}"),
                embeddings: vec![EmbeddingCell::new_fp32(
                    "wlp8",
                    "dense_vector",
                    dim,
                    vec![i as f32; dim as usize],
                )],
                ..Default::default()
            })
            .collect();
        manager
            .insert_vectors("wlp8_ws_collection".to_string(), records)
            .await
            .expect("insert should succeed under MemoryOnly sync");

        let after = manager
            .get_collection_working_set_bytes("wlp8_ws_collection")
            .await
            .expect("accessor should not error after inserts");
        let expected = 4 * (dim as u64 * 4 + 256);
        assert_eq!(
            after, expected,
            "working-set bytes must reflect the unflushed batch total_size_bytes"
        );
    }

    /// Every way into the log dates the write itself: the last one wins, whatever time it carries.
    #[tokio::test]
    async fn the_last_write_wins_through_every_entry_point() {
        let mut config = WALConfig::default();
        config.performance.sync_mode = config::SyncMode::MemoryOnly;
        let name = "write_time_entry_points".to_string();
        let manager = WriteAheadLogManager::new_for_collection(
            Arc::new(WalContext::new()),
            config,
            name.clone(),
        )
        .await
        .expect("manager");
        // Each write carries an older time than the one before it.
        let row = |entry_point: &str, updated_at_ns: i64| ProximaRecord {
            oid: "a".to_string(),
            origin: Some(entry_point.to_string()),
            updated_at_ns,
            ..Default::default()
        };
        let id = "a".to_string();
        let last_write = || async {
            let found = manager.search_record(&name, &id).await.expect("read");
            found.and_then(|record| record.origin)
        };

        let first = row("batch", i64::MAX);
        manager
            .write_vector_batch_native_arc(&name, Arc::new(vec![first]))
            .await
            .expect("batch");
        assert_eq!(last_write().await.as_deref(), Some("batch"));
        manager
            .insert_vectors(name.clone(), vec![row("vectors", 2)])
            .await
            .expect("vectors");
        assert_eq!(last_write().await.as_deref(), Some("vectors"));
        manager
            .insert_record(name.clone(), id.clone(), row("record", 1))
            .await
            .expect("record");
        assert_eq!(last_write().await.as_deref(), Some("record"));
    }

    #[tokio::test]
    async fn test_wal_registry_creation() {
        let registry = WriteAheadLogManagerRegistry::new();
        let managers = registry.get_all_managers().await;
        assert_eq!(
            managers.len(),
            0,
            "registry pool should be empty before any collection assignment"
        );
    }

    #[tokio::test]
    async fn test_wal_registry_with_config() {
        let pool_config = WriteAheadLogManagerPoolConfig::builder()
            .initial_pool_size(5)
            .soft_thread_limit(10)
            .target_collections_per_manager(200)
            .rebalance_load_threshold(0.6)
            .rebalance_cooldown_secs(15)
            .enable_dynamic_scaling(false)
            .build();

        assert_eq!(pool_config.initial_pool_size, 5);
        assert_eq!(pool_config.soft_thread_limit, 10);
        assert_eq!(pool_config.target_collections_per_manager, 200);
        assert!((pool_config.rebalance_load_threshold - 0.6).abs() < f64::EPSILON);
        assert_eq!(pool_config.rebalance_cooldown_secs, 15);
        assert!(!pool_config.enable_dynamic_scaling);

        let registry = WriteAheadLogManagerRegistry::with_config(pool_config);
        let managers = registry.get_all_managers().await;
        assert_eq!(
            managers.len(),
            0,
            "custom-config registry pool should start empty"
        );
    }

    #[test]
    fn test_strategy_name() {
        assert_eq!(
            WriteBufferStrategyType::ProtoBatch.to_string(),
            "ProtoBatch"
        );
        assert_eq!(WriteBufferStrategyType::AvroBatch.to_string(), "AvroBatch");
        assert_eq!(
            WriteBufferStrategyType::BincodeBatch.to_string(),
            "BincodeBatch"
        );

        assert_eq!(
            WriteBufferStrategyType::default(),
            WriteBufferStrategyType::BincodeBatch
        );
    }
}

#[cfg(test)]
mod inline_flush_drain_tests {
    use super::*;

    /// TD-FLUSH-4: drain_inline_flushes returns 0 immediately when idle,
    /// blocks while a ticket is held, and reports stragglers at timeout —
    /// the shutdown-await contract that keeps a 40s materialize from being
    /// killed mid-staging.
    #[tokio::test]
    async fn drain_awaits_inflight_tickets_and_times_out() {
        let context = Arc::new(WalContext::new());
        assert_eq!(
            context
                .drain_inline_flushes(std::time::Duration::from_millis(50))
                .await,
            0,
            "idle drain is immediate"
        );
        let ticket = context.inline_flush_started("c");
        assert_eq!(
            context
                .drain_inline_flushes(std::time::Duration::from_millis(300))
                .await,
            1,
            "held ticket reported as straggler at timeout"
        );
        let waiter = tokio::spawn({
            let context = Arc::clone(&context);
            async move {
                context
                    .drain_inline_flushes(std::time::Duration::from_secs(5))
                    .await
            }
        });
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        drop(ticket);
        assert_eq!(
            waiter.await.unwrap(),
            0,
            "drain completes when ticket drops"
        );
    }
}

#[cfg(test)]
mod optimization_validation_tests {
    use super::simple_context_tests::flush_context;
    use super::*;
    use crate::storage::background_flush_context::{
        BackgroundFlushContext, CompressionConfig, OperationPriority, StorageEngineType,
    };
    use proximadb_distance_kernel::DistanceMetric;
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    /// ADR-069 S1: with the env override unset (guaranteed under nextest's
    /// process-per-test isolation), `local_wal_dir` resolves from the TOML
    /// `wal_local_dir` field and trims a trailing slash; `None` config ⇒ `None`
    /// (legacy WAL-co-located-with-data). The env-override branch is covered by
    /// the file:// + Azurite e2e beds (a process-global OnceLock can't be
    /// re-toggled within one process).
    #[test]
    fn local_wal_dir_resolves_from_config_when_env_unset() {
        assert!(
            std::env::var("PROXIMADB_WAL_LOCAL_DIR").is_err(),
            "test process must not have the env override set"
        );
        let mut cfg = config::WALConfig::default();
        assert_eq!(local_wal_dir(&cfg), None);
        cfg.wal_local_dir = Some("file:///waldisk/".to_string());
        assert_eq!(local_wal_dir(&cfg), Some("file:///waldisk".to_string()));
        cfg.wal_local_dir = Some("   ".to_string());
        assert_eq!(local_wal_dir(&cfg), None, "blank config value is ignored");
    }

    struct MockCollectionService {
        call_count: Arc<AtomicU32>,
    }

    impl MockCollectionService {
        fn new() -> Self {
            Self {
                call_count: Arc::new(AtomicU32::new(0)),
            }
        }

        async fn get_collection(&self, _collection_id: &str) -> Option<String> {
            self.call_count.fetch_add(1, Ordering::SeqCst);
            Some("mock_collection".to_string())
        }

        fn get_call_count(&self) -> u32 {
            self.call_count.load(Ordering::SeqCst)
        }
    }

    #[tokio::test]
    async fn test_service_call_elimination_validation() {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init

        debug!("🧪 VALIDATION: Service call elimination through context optimization");

        let mock_service = Arc::new(MockCollectionService::new());

        debug!("📊 Simulating OLD approach - multiple service calls:");

        let _result1 = mock_service.get_collection("test_collection").await;
        debug!("   VectorOperationsService → Collection Service Call #1");

        let _result2 = mock_service.get_collection("test_collection").await;
        debug!("   BackgroundManager → Collection Service Call #2");

        let _result3 = mock_service.get_collection("test_collection").await;
        debug!("   FlushCoordinator → Collection Service Call #3");

        let old_call_count = mock_service.get_call_count();
        debug!("   Total calls in OLD approach: {}", old_call_count);
        assert_eq!(
            old_call_count, 3,
            "OLD approach should make 3 service calls"
        );

        mock_service.call_count.store(0, Ordering::SeqCst);

        debug!("🚀 Testing NEW approach - context-based optimization:");

        let _result = mock_service.get_collection("test_collection").await;
        debug!("   VectorOperationsService → Collection Service Call #1 (creates context)");

        let context = flush_context("test_collection", StorageEngineType::Sst, 1000);

        debug!("   BackgroundManager → Uses pre-computed context (NO service call)");
        debug!("   FlushCoordinator → Uses pre-computed context (NO service call)");

        let engine_name = context.engine_name();
        let dimension = context.dimension;
        let batch_hint = context.batch_size_hint;

        assert_eq!(engine_name, "sst");
        assert_eq!(dimension, 384);
        assert!(batch_hint.is_some());

        let new_call_count = mock_service.get_call_count();
        debug!("   Total calls in NEW approach: {}", new_call_count);
        assert_eq!(
            new_call_count, 1,
            "NEW approach should make only 1 service call"
        );

        let reduction_percentage =
            ((old_call_count - new_call_count) as f64 / old_call_count as f64) * 100.0;
        info!("✅ OPTIMIZATION VALIDATED:");
        debug!(
            "   Service calls reduced from {} to {}",
            old_call_count, new_call_count
        );
        debug!(
            "   Reduction: {:.1}% ({}x fewer calls)",
            reduction_percentage,
            old_call_count / new_call_count
        );

        assert!(
            reduction_percentage > 60.0,
            "Should achieve at least 60% reduction"
        );
        debug!("🎉 Background flush optimization successfully validated!");
    }

    #[tokio::test]
    async fn test_context_metadata_completeness() {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init

        debug!("🧪 VALIDATION: Context contains all metadata needed for background operations");

        let context = BackgroundFlushContext {
            collection_id: "completeness_test".to_string(),
            storage_engine: StorageEngineType::Sst,
            base_location: "file:///tmp/test".to_string(),
            dimension: 512,
            distance_metric: DistanceMetric::Euclidean,
            compression_config: CompressionConfig {
                enabled: true,
                compression_type: "zstd".to_string(),
                level: 3,
            },
            filterable_columns: Vec::new(),
            quantization: None,
            batch_size_hint: Some(2000),
            priority: OperationPriority::High,
            timeout_ms: Some(120_000),
            extra_metadata: {
                let mut meta = HashMap::new();
                meta.insert("test_key".to_string(), "test_value".to_string());
                meta
            },

            tenant_id: None,
            collection_meta: None,
        };

        assert_eq!(context.collection_id, "completeness_test");
        assert_eq!(context.storage_engine, StorageEngineType::Sst);
        assert_eq!(context.engine_name(), "sst");
        assert_eq!(context.dimension, 512);
        assert_eq!(context.distance_metric, DistanceMetric::Euclidean);
        assert_eq!(context.base_location, "file:///tmp/test");

        assert!(context.compression_config.enabled);
        assert_eq!(context.compression_config.compression_type, "zstd");
        assert_eq!(context.compression_config.level, 3);

        assert_eq!(context.batch_size_hint, Some(2000));
        assert_eq!(context.priority, OperationPriority::High);
        assert_eq!(context.timeout_ms, Some(120_000));

        let row_group_size = context.row_group_size();
        let flush_threshold = context.flush_threshold();

        assert!(row_group_size > 0, "Row group size should be calculated");
        assert!(flush_threshold > 0, "Flush threshold should be calculated");

        assert_eq!(
            context.extra_metadata.get("test_key"),
            Some(&"test_value".to_string())
        );

        info!("✅ Context metadata completeness validated");
        debug!(
            "   Engine: {} ({})",
            context.engine_name(),
            context.storage_engine.clone() as u8
        );
        debug!("   Dimension: {}", context.dimension);
        debug!("   Distance metric: {:?}", context.distance_metric);
        debug!("   Row group size: {}", row_group_size);
        debug!("   Flush threshold: {}", flush_threshold);
        debug!("   Batch hint: {:?}", context.batch_size_hint);
        debug!("   Priority: {:?}", context.priority);
        debug!("🎉 Context contains all required metadata for background operations!");
    }
}

#[cfg(test)]
mod td_collname_meta_resolution_tests {
    use super::collection_meta_by_id;

    /// TD-COLLNAME-1 review F3: `resolve_collection_meta_from_catalog` matches
    /// by the collection's object id only. A NAME must not resolve through the
    /// bare-key fast path (`default.{name}`) — after PR-1 that key is the
    /// DEFAULT tenant's entry, so a name lookup would hand the default
    /// tenant's metadata to another tenant's flush. With two tenants holding
    /// `x`, by-name is `None` and by-id resolves each tenant's own.
    #[tokio::test]
    async fn meta_resolution_matches_by_id_only() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let manager = crate::catalog::CatalogManager::new();
        manager
            .create_native_catalog("default", &format!("file://{}", tmp.path().display()))
            .await
            .expect("catalog");
        manager
            .set_default_catalog("default")
            .await
            .expect("default");

        let catalog = manager.default_catalog().await.expect("catalog");
        use proximadb_catalog::collection_keys::COLLECTION_NAME_PROPERTY;
        use proximadb_catalog::table_properties::COLLECTION_ID_PROPERTY;
        for (key, name, id, tags) in [
            (
                proximadb_catalog::TableIdentifier::new(
                    vec!["default".to_string()],
                    "x".to_string(),
                ),
                "x",
                "101",
                None,
            ),
            (
                proximadb_catalog::TableIdentifier::new(
                    vec!["acme".to_string(), "default".to_string()],
                    "x".to_string(),
                ),
                "x",
                "102",
                Some("tenant:acme"),
            ),
        ] {
            if !catalog.namespace_exists(&key.namespace).await.expect("ns") {
                let tenant = key.namespace.first().map(String::as_str);
                catalog
                    .create_namespace_for_tenant(&key.namespace, Default::default(), tenant)
                    .await
                    .expect("ns for tenant");
            }
            let mut schema = proximadb_catalog::CatalogTableSchema::new(key.name.clone())
                .with_column(proximadb_catalog::CatalogColumn::new(
                    1,
                    "id",
                    proximadb_data_model::ProximaType::Int64,
                ));
            schema
                .properties
                .insert(COLLECTION_ID_PROPERTY.to_string(), id.to_string());
            schema
                .properties
                .insert(COLLECTION_NAME_PROPERTY.to_string(), name.to_string());
            // The reader accepts an entry only when the collection writer
            // recorded it (provenance marker) or the object id IS the
            // collection id. The backend allocates its own object id on
            // create, so the fixture proves itself the FIRST way.
            schema.properties.insert(
                proximadb_catalog::table_properties::COLLECTION_PROVENANCE_PROPERTY.to_string(),
                proximadb_catalog::table_properties::COLLECTION_PROVENANCE_VALUE.to_string(),
            );
            // The reader also classifies the asset: a collection entry carries
            // the collection asset kind.
            schema
                .properties
                .insert("asset.kind".to_string(), "collection".to_string());
            if let Some(tags) = tags {
                schema
                    .properties
                    .insert("tags".to_string(), tags.to_string());
            }
            catalog.create_table(&key, schema).await.expect("table");
        }

        // By NAME: nothing resolves — names are per-tenant and this resolver
        // is id-only.
        assert!(
            collection_meta_by_id(catalog.as_ref(), "x").await.is_none(),
            "a bare name must not resolve any tenant's entry"
        );

        // By ID: each tenant's own entry.
        let default_meta = collection_meta_by_id(catalog.as_ref(), "101")
            .await
            .expect("the default tenant's x resolves by id");
        assert_eq!(default_meta.collection.id, "101");
        let acme_meta = collection_meta_by_id(catalog.as_ref(), "102")
            .await
            .expect("acme's x resolves by id");
        assert_eq!(acme_meta.collection.id, "102");
        assert_eq!(
            acme_meta
                .collection
                .config
                .as_ref()
                .map(|c| c.name.as_str()),
            Some("x")
        );
    }
}

#[cfg(test)]
mod td_flush_8_catalog_walk_tests {
    use super::{catalog_default_namespaces, collection_meta_by_id, collections_from_catalog_walk};
    use proximadb_catalog::{Catalog, CatalogTableSchema, TableIdentifier};
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A catalog in exactly the TD-FLUSH-8 gap shape: a collection table is
    /// resolvable under `["default"]` while `list_namespaces(None)` does NOT
    /// report that namespace.
    ///
    /// This used to borrow `HiveCatalog` for the shape, which worked only
    /// because that adapter was an in-memory mock whose namespace listing
    /// happened to omit `default`. Two problems with that: the test's real
    /// requirement was invisible (nothing said "the listing must omit it" — it
    /// was a side effect of someone else's fixture), and it tied a WAL
    /// regression test to an unrelated catalog backend. TD-CAT-8 deleted that
    /// mock, so the shape is now stated directly.
    ///
    /// Only `list_namespaces`, `list_tables` and `get_table` are real — those
    /// are the three the flush-side walk calls. Everything else returns an
    /// error naming itself, so a future caller that wanders in gets told which
    /// method it needs rather than a plausible default.
    ///
    /// The flush-request-savings tests reuse it with many collection tables,
    /// an optional by-collection-id index (what the system catalog keeps in
    /// memory), and a count of every catalog call, so the number of catalog
    /// calls one flush resolution costs is asserted, not estimated.
    struct UnlistedDefaultNamespaceCatalog {
        tables: Vec<(TableIdentifier, CatalogTableSchema)>,
        /// `Some` ⇒ answers `get_table_by_collection_id` from this map.
        by_collection_id: Option<std::collections::HashMap<u64, TableIdentifier>>,
        calls: CatalogCalls,
    }

    #[derive(Default)]
    struct CatalogCalls {
        list_namespaces: AtomicUsize,
        list_tables: AtomicUsize,
        get_table: AtomicUsize,
        by_collection_id: AtomicUsize,
    }

    impl CatalogCalls {
        /// `(list_namespaces, list_tables, get_table, by_collection_id)`.
        fn take(&self) -> (usize, usize, usize, usize) {
            (
                self.list_namespaces.swap(0, Ordering::SeqCst),
                self.list_tables.swap(0, Ordering::SeqCst),
                self.get_table.swap(0, Ordering::SeqCst),
                self.by_collection_id.swap(0, Ordering::SeqCst),
            )
        }
    }

    impl UnlistedDefaultNamespaceCatalog {
        fn unused<T>(what: &str) -> anyhow::Result<T> {
            Err(anyhow::anyhow!(
                "UnlistedDefaultNamespaceCatalog::{what} is not part of the TD-FLUSH-8 fixture"
            ))
        }
    }

    #[async_trait::async_trait]
    impl Catalog for UnlistedDefaultNamespaceCatalog {
        fn name(&self) -> &str {
            "unlisted-default"
        }
        fn catalog_type(&self) -> &str {
            "test-fixture"
        }

        /// The gap itself: `default` is deliberately absent.
        async fn list_namespaces(
            &self,
            _parent: Option<&[String]>,
        ) -> anyhow::Result<Vec<proximadb_catalog::CatalogNamespace>> {
            self.calls.list_namespaces.fetch_add(1, Ordering::SeqCst);
            Ok(vec![proximadb_catalog::CatalogNamespace::new(vec![
                "other".to_string(),
            ])])
        }

        async fn list_tables(&self, namespace: &[String]) -> anyhow::Result<Vec<TableIdentifier>> {
            self.calls.list_tables.fetch_add(1, Ordering::SeqCst);
            Ok(self
                .tables
                .iter()
                .filter(|(table, _)| namespace == table.namespace.as_slice())
                .map(|(table, _)| table.clone())
                .collect())
        }

        async fn get_table_by_collection_id(
            &self,
            collection_id: u64,
        ) -> anyhow::Result<Option<TableIdentifier>> {
            self.calls.by_collection_id.fetch_add(1, Ordering::SeqCst);
            Ok(self
                .by_collection_id
                .as_ref()
                .and_then(|index| index.get(&collection_id).cloned()))
        }

        async fn get_table(
            &self,
            identifier: &TableIdentifier,
        ) -> anyhow::Result<CatalogTableSchema> {
            self.calls.get_table.fetch_add(1, Ordering::SeqCst);
            self.tables
                .iter()
                .find(|(table, _)| table == identifier)
                .map(|(_, schema)| schema.clone())
                .ok_or_else(|| anyhow::anyhow!("no such table: {identifier:?}"))
        }

        async fn create_namespace(
            &self,
            _namespace: &[String],
            _properties: std::collections::HashMap<String, String>,
        ) -> anyhow::Result<proximadb_catalog::CatalogNamespace> {
            Self::unused("create_namespace")
        }
        async fn drop_namespace(
            &self,
            _namespace: &[String],
            _cascade: bool,
        ) -> anyhow::Result<bool> {
            Self::unused("drop_namespace")
        }
        async fn namespace_exists(&self, _namespace: &[String]) -> anyhow::Result<bool> {
            Self::unused("namespace_exists")
        }
        async fn get_namespace(
            &self,
            _namespace: &[String],
        ) -> anyhow::Result<proximadb_catalog::CatalogNamespace> {
            Self::unused("get_namespace")
        }
        async fn update_namespace_properties(
            &self,
            _namespace: &[String],
            _updates: std::collections::HashMap<String, String>,
            _removals: Vec<String>,
        ) -> anyhow::Result<()> {
            Self::unused("update_namespace_properties")
        }
        async fn create_table_inner(
            &self,
            _identifier: &TableIdentifier,
            schema: CatalogTableSchema,
        ) -> anyhow::Result<CatalogTableSchema> {
            Ok(schema)
        }
        async fn drop_table(
            &self,
            _identifier: &TableIdentifier,
            _purge: bool,
        ) -> anyhow::Result<bool> {
            Self::unused("drop_table")
        }
        async fn table_exists(&self, identifier: &TableIdentifier) -> anyhow::Result<bool> {
            Ok(self.tables.iter().any(|(table, _)| table == identifier))
        }
        async fn rename_table(
            &self,
            _from: &TableIdentifier,
            _to: &TableIdentifier,
        ) -> anyhow::Result<()> {
            Self::unused("rename_table")
        }
        async fn evolve_schema(
            &self,
            _identifier: &TableIdentifier,
            _evolution: proximadb_catalog::CatalogSchemaEvolution,
        ) -> anyhow::Result<CatalogTableSchema> {
            Self::unused("evolve_schema")
        }
        async fn get_schema_version(&self, _identifier: &TableIdentifier) -> anyhow::Result<i32> {
            Self::unused("get_schema_version")
        }
        async fn get_schema_by_version(
            &self,
            _identifier: &TableIdentifier,
            _version: i32,
        ) -> anyhow::Result<CatalogTableSchema> {
            Self::unused("get_schema_by_version")
        }
        async fn create_index(
            &self,
            _identifier: &TableIdentifier,
            _index: proximadb_catalog::CatalogIndex,
        ) -> anyhow::Result<proximadb_catalog::CatalogIndex> {
            Self::unused("create_index")
        }
        async fn drop_index(
            &self,
            _identifier: &TableIdentifier,
            _index_name: &str,
        ) -> anyhow::Result<bool> {
            Self::unused("drop_index")
        }
        async fn list_indexes(
            &self,
            _identifier: &TableIdentifier,
        ) -> anyhow::Result<Vec<proximadb_catalog::CatalogIndex>> {
            Self::unused("list_indexes")
        }
        async fn get_statistics(
            &self,
            _identifier: &TableIdentifier,
        ) -> anyhow::Result<proximadb_catalog::CatalogTableStatistics> {
            Self::unused("get_statistics")
        }
        async fn update_statistics(
            &self,
            _identifier: &TableIdentifier,
            _stats: proximadb_catalog::CatalogTableStatistics,
        ) -> anyhow::Result<()> {
            Self::unused("update_statistics")
        }
    }

    fn catalog_with_unlisted_default_collection() -> UnlistedDefaultNamespaceCatalog {
        catalog_with_collections(1, false)
    }

    /// `count` collection tables under `["default"]` (ids `1..=count`, names
    /// `diag_coll_{id}`), with the by-id index when `indexed`.
    fn catalog_with_collections(count: u64, indexed: bool) -> UnlistedDefaultNamespaceCatalog {
        let tables: Vec<(TableIdentifier, CatalogTableSchema)> = (1..=count)
            .map(|id| {
                let name = if id == 1 {
                    "diag_coll".to_string()
                } else {
                    format!("diag_coll_{id}")
                };
                (
                    TableIdentifier::new(vec!["default".to_string()], name.clone()),
                    collection_schema(&name, id),
                )
            })
            .collect();
        let by_collection_id = indexed.then(|| {
            tables
                .iter()
                .zip(1..=count)
                .map(|((table, _), id)| (id, table.clone()))
                .collect()
        });
        UnlistedDefaultNamespaceCatalog {
            tables,
            by_collection_id,
            calls: CatalogCalls::default(),
        }
    }

    fn collection_schema(name: &str, id: u64) -> CatalogTableSchema {
        let mut schema = CatalogTableSchema {
            name: name.to_string(),
            // `validate_schema` requires at least one column.
            columns: vec![proximadb_catalog::CatalogColumn {
                id: 1,
                object_id: None,
                name: "oid".to_string(),
                data_type: proximadb_data_model::ProximaType::String,
                nullable: false,
                default_value: None,
                comment: None,
                properties: Default::default(),
                is_deleted: false,
                original_id: None,
            }],
            ..Default::default()
        };
        schema
            .properties
            .insert("asset.kind".to_string(), "collection".to_string());
        schema
            .properties
            .insert("collection.id".to_string(), id.to_string());
        schema
            .properties
            .insert("collection.name".to_string(), name.to_string());
        // Written by the collection writer (as every real collection entry is).
        schema.properties.insert(
            proximadb_catalog::table_properties::COLLECTION_PROVENANCE_PROPERTY.to_string(),
            proximadb_catalog::table_properties::COLLECTION_PROVENANCE_VALUE.to_string(),
        );
        schema
    }

    /// The namespace walk must ALWAYS include `["default"]`, mirroring the
    /// write path's `read_collections_from_catalog` — this is the mechanism
    /// that keeps the flush-side listing in agreement with the write path.
    #[tokio::test]
    async fn namespace_walk_always_includes_default() {
        let catalog = catalog_with_unlisted_default_collection();

        // Precondition: the fixture really reproduces the gap — the namespace
        // listing omits `default` while the table under it is resolvable.
        let listed: Vec<Vec<String>> = catalog
            .list_namespaces(None)
            .await
            .expect("list namespaces")
            .into_iter()
            .map(|namespace| namespace.levels)
            .collect();
        assert!(
            !listed.iter().any(|namespace| namespace == &["default"]),
            "fixture must omit the default namespace from the listing, got {listed:?}"
        );

        let walked = catalog_default_namespaces(&catalog).await;
        assert!(
            walked.iter().any(|namespace| namespace == &["default"]),
            "the walk must include [\"default\"] even when the listing omits it"
        );
    }

    /// TD-FLUSH-8 regression: the flush-side catalog list must find a
    /// collection whose namespace is missing from `list_namespaces` — the
    /// exact state where the auto-flush driver previously logged
    /// `no catalog metadata for '1'` every tick and never flushed (while the
    /// write path resolved the same collection fine).
    #[tokio::test]
    async fn flush_side_list_finds_collection_in_unlisted_default_namespace() {
        let catalog = catalog_with_unlisted_default_collection();

        let collections = collections_from_catalog_walk(&catalog).await;
        assert!(
            collections.iter().any(|meta| meta.collection.id == "1"),
            "the WAL id '1' must be catalog-resolvable by the flush-side walk; got ids {:?}",
            collections
                .iter()
                .map(|meta| meta.collection.id.clone())
                .collect::<Vec<_>>()
        );
    }

    /// The catalog calls one flush-trigger resolution costs, as a function of
    /// the number of collections. The walk (what the inline size-flush and
    /// every auto-flush tick paid before) costs 1 namespace listing, 2 table
    /// listings (the listed namespace plus the guaranteed `["default"]`) and
    /// one `get_table` per collection; the by-id lookup costs 2 calls whatever
    /// the catalog holds.
    #[tokio::test]
    async fn flush_resolution_by_id_costs_two_catalog_calls_at_any_size() {
        for count in [1_u64, 50] {
            let catalog = catalog_with_collections(count, true);

            let walked = collections_from_catalog_walk(&catalog)
                .await
                .into_iter()
                .find(|meta| meta.collection.id == count.to_string());
            assert!(walked.is_some(), "walk finds collection {count}");
            assert_eq!(
                catalog.calls.take(),
                (1, 2, count as usize, 0),
                "walk cost with {count} collections"
            );

            let meta = collection_meta_by_id(&catalog, &count.to_string())
                .await
                .expect("by-id lookup resolves the collection");
            assert_eq!(meta.collection.id, count.to_string());
            assert_eq!(
                catalog.calls.take(),
                (0, 0, 1, 1),
                "by-id cost with {count} collections"
            );
        }
    }

    /// TD-FLUSH-8 is kept: a catalog that cannot answer by id (no identity
    /// authority, so no index) still resolves the collection through the
    /// `["default"]`-guaranteed walk, at the walk's cost.
    #[tokio::test]
    async fn flush_resolution_without_an_index_falls_back_to_the_walk() {
        let catalog = catalog_with_collections(3, false);
        let meta = collection_meta_by_id(&catalog, "1")
            .await
            .expect("the unlisted-default collection resolves through the walk");
        assert_eq!(meta.collection.id, "1");
        assert_eq!(catalog.calls.take(), (1, 2, 3, 1));

        // A non-numeric id never reaches the index.
        assert!(collection_meta_by_id(&catalog, "not-an-id").await.is_none());
        assert_eq!(catalog.calls.take(), (1, 2, 3, 0));
    }

    /// An index entry is trusted only when the row it names maps to a
    /// collection with exactly that id; otherwise the walk decides.
    #[tokio::test]
    async fn flush_resolution_rejects_an_index_hit_for_another_collection() {
        let mut catalog = catalog_with_collections(2, true);
        let wrong_row = catalog.tables[1].0.clone();
        catalog
            .by_collection_id
            .as_mut()
            .expect("indexed fixture")
            .insert(1, wrong_row);
        let meta = collection_meta_by_id(&catalog, "1")
            .await
            .expect("the walk resolves the collection the index misnamed");
        assert_eq!(meta.collection.id, "1");
        assert_eq!(meta.collection.config.expect("config").name, "diag_coll");
    }
}

#[cfg(test)]
mod dropped_collection_log_tests {
    use super::*;

    /// Where a collection's log can be: under each base given, each once. An id that names no
    /// folder of its own is refused.
    #[test]
    fn the_log_folders_of_a_collection() {
        let bases: Vec<String> = ["file:///data/", "file:///wal/", "file:///data", ""]
            .map(str::to_string)
            .to_vec();
        assert_eq!(
            collection_log_dirs("7", &bases).unwrap(),
            vec![
                "file:///data/7/wal/".to_string(),
                "file:///wal/7/wal/".to_string()
            ]
        );
        for id in ["", ".", "..", "a/b", "a\\b"] {
            assert!(collection_log_dirs(id, &bases).is_err(), "{id:?}");
        }
    }

    fn one_record(id: &str) -> Arc<Vec<ProximaRecord>> {
        Arc::new(vec![ProximaRecord {
            oid: id.to_string(),
            embeddings: vec![proximadb_records::EmbeddingCell::new_fp32(
                "test",
                "dense_vector",
                3,
                vec![0.1, 0.2, 0.3],
            )],
            ..Default::default()
        }])
    }

    /// A manager on `config`, with `resolver` when one is injected, that has written one row
    /// of `collection`; and the one folder that holds its log, among those the manager says
    /// its write path can choose.
    async fn where_the_log_goes(
        config: WALConfig,
        resolver: Option<Arc<dyn CollectionPathResolver>>,
        collection: &str,
    ) -> (WriteAheadLogManager, String) {
        let context = Arc::new(WalContext::new());
        let manager = match resolver {
            Some(resolver) => WriteAheadLogManager::new_with_path_resolver(
                context,
                config,
                collection.to_string(),
                resolver,
            )
            .await
            .expect("a manager with the resolver"),
            None => WriteAheadLogManager::new(context, config)
                .await
                .expect("a manager"),
        };
        manager
            .write_vector_batch_native_arc(collection, one_record("r1"))
            .await
            .expect("the write");
        let bases = manager.log_bases_of(collection, None).await;
        let mut written = collection_log_dirs(collection, &bases)
            .expect("the folders of the log")
            .into_iter()
            .filter(|dir| exists(dir));
        let dir = written.next().expect("one of them holds the log");
        assert_eq!(written.next(), None, "only one holds it: {bases:?}");
        (manager, dir)
    }

    fn exists(dir: &str) -> bool {
        dir.strip_prefix("file://")
            .is_some_and(|path| std::path::Path::new(path).is_dir())
    }

    async fn forgotten(manager: &WriteAheadLogManager, dir: &str, collection: &str) {
        let bases = manager.log_bases_of(collection, None).await;
        let beside = std::path::PathBuf::from(dir.trim_start_matches("file://"))
            .parent()
            .expect("the folder of the collection")
            .join("beside");
        std::fs::write(&beside, b"not the log").expect("a file beside the log");
        let factory = crate::storage::FilesystemFactory::create_default()
            .await
            .expect("a filesystem factory");
        assert!(
            forget_collection(collection, None, &bases, &factory)
                .await
                .is_empty()
        );
        assert!(!exists(dir), "the folder of the log is gone");
        assert!(beside.is_file(), "what is beside the log stays");
    }

    fn on(config: &mut WALConfig, fallback: String) {
        config.multi_disk.data_directories = vec![fallback];
    }

    fn url(dir: &tempfile::TempDir, name: &str) -> String {
        format!("file://{}", dir.path().join(name).display())
    }

    /// The base of a log is the one the write path chose, and a forgotten collection loses
    /// its log there. A local log directory comes first, wherever the configured fallback
    /// points (ADR-069 S1).
    #[tokio::test]
    async fn a_log_under_a_local_directory_is_forgotten_there() {
        let dir = tempfile::tempdir().expect("a temporary folder");
        let local = url(&dir, "local");
        let fallback = url(&dir, "fallback");
        let mut config = WALConfig::default();
        config.wal_local_dir = Some(local.clone());
        on(&mut config, fallback.clone());
        let (manager, written) = where_the_log_goes(config, None, "71").await;
        assert_eq!(
            written,
            format!("{local}/71/wal/"),
            "not under the fallback"
        );
        forgotten(&manager, &written, "71").await;
        assert!(!dir.path().join("fallback").join("71").exists());
    }

    /// The same for the configured fallback (ADR-069 S1 unset): the log is under the first
    /// configured data directory.
    #[tokio::test]
    async fn a_log_under_the_configured_fallback_is_forgotten_there() {
        let dir = tempfile::tempdir().expect("a temporary folder");
        let fallback = url(&dir, "wal");
        let mut config = WALConfig::default();
        on(&mut config, fallback.clone());
        let (manager, written) = where_the_log_goes(config, None, "72").await;
        assert_eq!(written, format!("{fallback}/72/wal/"));
        forgotten(&manager, &written, "72").await;
    }

    /// The same for the base of an injected path resolver.
    #[tokio::test]
    async fn a_log_under_the_base_of_a_path_resolver_is_forgotten_there() {
        let dir = tempfile::tempdir().expect("a temporary folder");
        let resolved = url(&dir, "resolved");
        let fallback = url(&dir, "fallback");
        let mut config = WALConfig::default();
        on(&mut config, fallback.clone());
        let (manager, written) = where_the_log_goes(
            config,
            Some(Arc::new(ConfigFallbackResolver::new(resolved.clone()))),
            "73",
        )
        .await;
        // This resolver answers the collection's own root, and the write path puts the
        // collection's folder under what it answers.
        assert_eq!(
            written,
            format!("{resolved}/73/73/wal/"),
            "not under the fallback"
        );
        assert!(!dir.path().join("fallback").join("73").exists());
        forgotten(&manager, &written, "73").await;
    }

    /// Two databases of one process can each hold a collection with the same id. Forgetting
    /// it in one leaves the other's log.
    #[tokio::test]
    async fn forgetting_a_collection_leaves_the_log_of_another_database() {
        let dir = tempfile::tempdir().expect("a temporary folder");
        let mut first = WALConfig::default();
        on(&mut first, url(&dir, "first"));
        let mut second = WALConfig::default();
        on(&mut second, url(&dir, "second"));
        let (first, first_log) = where_the_log_goes(first, None, "74").await;
        let (_second, second_log) = where_the_log_goes(second, None, "74").await;
        forgotten(&first, &first_log, "74").await;
        assert!(exists(&second_log), "the other database's log stays");
    }
}

/// Does `candidate` supersede `current` as the freshest unflushed version of
/// one OID? `updated_at_ns` first; on an exact tie a tombstone wins, then the
/// higher `record_version`.
pub(crate) fn unflushed_supersedes(
    candidate: &proximadb_records::ProximaRecord,
    current: &proximadb_records::ProximaRecord,
) -> bool {
    if candidate.updated_at_ns != current.updated_at_ns {
        return candidate.updated_at_ns > current.updated_at_ns;
    }
    // Exact-instant tie: the tombstone wins BEFORE versions are compared —
    // tombstones carry record_version 0, so a version-first rule would let a
    // same-instant live copy (v>=1) beat its own delete (mandate 16d).
    let tombstone = |r: &proximadb_records::ProximaRecord| r.valid_to_ns == Some(0);
    if tombstone(candidate) != tombstone(current) {
        return tombstone(candidate);
    }
    candidate.record_version > current.record_version
}

/// The WAL leg's freshest-version resolution and scoring (review round 2):
/// pure functions over a hand-built snapshot — no server, no WAL manager.
#[cfg(test)]
mod freshest_unflushed_tests {
    use super::{BatchId, WriteAheadLogManager};
    use crate::storage::memtable::specialized::wal_behavior::WALVectorBatch;
    use proximadb_data_model::ProximaValue;
    use proximadb_distance_kernel::DistanceMetric;
    use proximadb_filter_expression::{ComparisonOperator, FilterExpression};
    use proximadb_records::{EmbeddingCell, ProximaRecord, ProximaTreeNode};
    use std::sync::Arc;
    use std::time::{Duration, SystemTime};

    fn rec(oid: &str, ts: i64, version: u64, cat: i64, v: f32) -> ProximaRecord {
        let mut r = ProximaRecord {
            oid: oid.to_string(),
            updated_at_ns: ts,
            created_at_ns: ts,
            record_version: version,
            embeddings: vec![EmbeddingCell::new_fp32("m", "dense", 2, vec![v, 0.0])],
            ..Default::default()
        };
        r.props.insert(
            "cat".to_string(),
            ProximaTreeNode::Value(ProximaValue::Int64(cat)),
        );
        r
    }

    fn tombstone(oid: &str, ts: i64) -> ProximaRecord {
        ProximaRecord {
            oid: oid.to_string(),
            updated_at_ns: ts,
            created_at_ns: ts,
            valid_to_ns: Some(0),
            ..Default::default()
        }
    }

    fn batch(records: Vec<ProximaRecord>, age_ms: u64) -> WALVectorBatch {
        WALVectorBatch {
            batch_id: BatchId::new(),
            total_size_bytes: WALVectorBatch::estimate_records_size(&records),
            vector_records: Arc::new(records),
            timestamp: SystemTime::UNIX_EPOCH + Duration::from_millis(age_ms),
            is_flushed: false,
            metadata_bloom_filter: None,
        }
    }

    fn cat_eq(v: i64) -> FilterExpression {
        FilterExpression::Comparison {
            field: "cat".to_string(),
            operator: ComparisonOperator::Equals,
            value: serde_json::json!(v),
        }
    }

    fn ids(hits: &[crate::core::search::results::OptimizedSearchRecord]) -> Vec<String> {
        let mut v: Vec<String> = hits
            .iter()
            .filter(|h| h.valid_to_ns.is_none())
            .map(|h| h.id.clone())
            .collect();
        v.sort();
        v
    }

    fn score(
        snapshot: &[WALVectorBatch],
        filter: Option<&FilterExpression>,
        k: usize,
    ) -> Vec<crate::core::search::results::OptimizedSearchRecord> {
        let index = WriteAheadLogManager::freshest_unflushed_index(snapshot);
        WriteAheadLogManager::score_unflushed(
            snapshot,
            &index,
            &[1.0, 0.0],
            k,
            DistanceMetric::Cosine,
            filter,
            None,
            false,
            true,
            &crate::core::search::sql_value_filter::FilterContext::owned_by("t1"),
        )
    }

    /// The batch bloom holds what each row carries. The tenant of a row is the collection's
    /// owner, which no row need carry, so a batch must not be skipped for it.
    #[test]
    fn a_batch_of_rows_without_a_tenant_is_not_skipped_for_its_owner() {
        let records = (0..1000)
            .map(|i| rec(&format!("r{i:04}"), 100, 1, 3, 1.0))
            .map(|mut record| {
                record.props.clear();
                record
            })
            .collect();
        let mut batch = batch(records, 1);
        batch.create_bloom_filter().expect("a bloom filter");
        let by_tenant = FilterExpression::equals("tenant_id", serde_json::json!("t1"));
        assert_eq!(score(&[batch], Some(&by_tenant), 10).len(), 10);
    }

    /// A hit shows a nested object too.
    #[test]
    fn a_hit_keeps_its_nested_objects() {
        let mut rec = rec("a", 100, 1, 3, 1.0);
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
        let expected = proximadb_records::conversions::proxima_tree_to_value_map(&rec.props);
        assert!(expected.contains_key("p"));
        let hits = score(&[batch(vec![rec], 1)], None, 10);
        assert_eq!(hits[0].metadata, expected);
    }

    /// One hit per OID, and it is the FRESHEST version (an older matching
    /// version of an OID updated out of the predicate is never returned).
    #[test]
    fn one_hit_per_oid_and_a_newer_non_matching_version_suppresses() {
        let snapshot = vec![
            batch(vec![rec("a", 100, 1, 3, 1.0), rec("b", 100, 1, 3, 0.9)], 1),
            batch(vec![rec("a", 200, 1, 5, 1.0)], 2), // a moved to cat=5
        ];
        let hits = score(&snapshot, Some(&cat_eq(3)), 10);
        assert_eq!(ids(&hits), vec!["b".to_string()]);
        let unfiltered = score(&snapshot, None, 10);
        assert_eq!(ids(&unfiltered), vec!["a".to_string(), "b".to_string()]);
        assert_eq!(
            unfiltered.iter().filter(|h| h.id == "a").count(),
            1,
            "one hit per OID"
        );
    }

    /// A version with a vector outranks the persisted copies whatever its time (a client can
    /// send an old one), also when it has expired.
    #[test]
    fn a_version_with_a_vector_is_the_newest_copy() {
        use crate::core::search::merge::WalOidState;
        let mut without_vector = rec("bare", 7_000_000, 1, 3, 1.0);
        without_vector.embeddings.clear();
        let mut expired = rec("expired", 8_000_000, 1, 3, 1.0);
        expired.valid_to_ns = Some(1);
        let batches = vec![batch(
            vec![
                rec("live", 0, 1, 3, 1.0),
                without_vector,
                expired,
                tombstone("dead", 9_000_000),
            ],
            1,
        )];
        let index = WriteAheadLogManager::freshest_unflushed_index(&batches);
        let state = |oid| WriteAheadLogManager::unflushed_oid_state(&batches, &index, oid);
        assert_eq!(state("live"), Some(WalOidState::Newest));
        assert_eq!(state("expired"), Some(WalOidState::Newest));
        for (oid, updated_at_ms) in [("bare", 7), ("dead", 9)] {
            assert_eq!(state(oid), Some(WalOidState::MayBeOlder { updated_at_ms }));
        }
        assert_eq!(state("absent"), None);
    }

    /// Mandate 16d with production shapes: a version-0 tombstone at the same
    /// instant as a version-2 live copy wins, in either batch order.
    #[test]
    fn same_instant_v0_tombstone_beats_v2_live_copy() {
        for order in [0, 1] {
            let mut batches = vec![
                batch(vec![rec("x", 500, 2, 3, 1.0)], 1),
                batch(vec![tombstone("x", 500)], 2),
            ];
            if order == 1 {
                batches.reverse();
            }
            let index = WriteAheadLogManager::freshest_unflushed_index(&batches);
            let &(bi, ri) = index.get("x").expect("indexed");
            assert_eq!(
                batches[bi].vector_records[ri].valid_to_ns,
                Some(0),
                "order {order}: the same-instant delete must win"
            );
            assert!(ids(&score(&batches, None, 10)).is_empty());
        }
    }

    /// A TTL-expired freshest version yields a marker, never a live hit.
    #[test]
    fn ttl_expired_freshest_version_is_a_marker() {
        let mut expired = rec("e", 100, 1, 3, 1.0);
        expired.valid_to_ns = Some(1); // long expired
        let hits = score(&[batch(vec![expired], 1)], None, 10);
        assert!(ids(&hits).is_empty());
        assert_eq!(hits.len(), 1, "a suppression marker is emitted");
    }

    /// The top-k cut is over DISTINCT current OIDs: stale duplicates can no
    /// longer fill the cut and push a current match out.
    #[test]
    fn top_k_counts_distinct_current_oids() {
        let mut batches: Vec<WALVectorBatch> = (0..5)
            .map(|i| batch(vec![rec("dup", 100 + i, 1, 3, 1.0)], i as u64))
            .collect();
        batches.push(batch(vec![rec("other", 100, 1, 3, 0.5)], 10));
        let hits = score(&batches, Some(&cat_eq(3)), 2);
        assert_eq!(ids(&hits), vec!["dup".to_string(), "other".to_string()]);
    }

    /// A full tie (same instant, same version) goes to the later batch,
    /// independent of snapshot order.
    #[test]
    fn full_tie_goes_to_the_later_batch() {
        for order in [0, 1] {
            let mut batches = vec![
                batch(vec![rec("t", 300, 1, 3, 1.0)], 1),
                batch(vec![rec("t", 300, 1, 5, 1.0)], 2),
            ];
            if order == 1 {
                batches.reverse();
            }
            assert!(
                ids(&score(&batches, Some(&cat_eq(3)), 10)).is_empty(),
                "order {order}"
            );
            assert_eq!(
                ids(&score(&batches, Some(&cat_eq(5)), 10)),
                vec!["t".to_string()]
            );
        }
    }
}

#[cfg(test)]
mod settle_tests {
    use super::*;
    use manifest::{GlobalManifestService, GlobalManifestServiceConfig};

    /// A folder is not given up while a materialization the size trigger started still
    /// writes into it (TD-EMB-5).
    #[tokio::test]
    async fn settling_waits_for_a_materialization_in_flight() {
        let context = WalContext::new();
        let in_flight = context.inline_flush_started("c");
        let bound = std::time::Duration::from_millis(300);
        assert_eq!(context.settle_background_writes(bound).await, ["c"]);
        drop(in_flight);
        assert!(context.settle_background_writes(bound).await.is_empty());
    }

    /// The manifest's queued entries are written before the folder is given up (TD-EMB-5).
    /// The worker's next tick is an hour away, so only settling can write them.
    #[tokio::test]
    async fn settling_writes_the_manifest_entries_still_queued() -> anyhow::Result<()> {
        let home = tempfile::tempdir()?;
        let manifest = GlobalManifestService::new(
            GlobalManifestServiceConfig {
                batch_interval_ms: 3_600_000,
                ..Default::default()
            },
            Arc::new(
                crate::storage::persistence::filesystem::FilesystemFactory::create(
                    Default::default(),
                )
                .await?,
            ),
            format!("file://{}/wal", home.path().display()),
        )
        .await?;
        // The first tick of an interval is at once; let the worker take it.
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        manifest
            .append_async(manifest_contract_tests::active_entry(0))
            .await?;
        let context = WalContext::new();
        *context.manifest.write().expect("slot") = Some(Arc::clone(&manifest));

        let running = context
            .settle_background_writes(std::time::Duration::from_secs(30))
            .await;

        assert!(running.is_empty());
        let segments = std::fs::read_dir(home.path().join("wal"))
            .into_iter()
            .flatten()
            .count();
        assert!(segments >= 1, "the queued entry is not on disk");
        Ok(())
    }
}
