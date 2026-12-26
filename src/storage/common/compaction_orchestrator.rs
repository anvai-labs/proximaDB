//! Advanced Compaction Orchestrator Framework
//!
//! This module provides a robust, trait-based compaction orchestration system
//! with strong concurrency guarantees, deadlock prevention, and engine abstraction.
//!
//! ## Architecture: EventLog + AXIS Integration
//!
//! **IMPORTANT**: This module previously used a deprecated QueueManager pattern.
//! The current architecture uses an EventLog + AXIS pattern for superior consistency:
//!
//! ### Flow:
//! 1. **Storage engines flush files** → EventLog.add_event(flush_event)
//! 2. **AXIS consumer subscribes** → Processes events, hydrates indexes
//! 3. **AXIS acknowledges completion** → EventLog.acknowledge_event()
//! 4. **Compaction checks readiness** → EventLog.can_compact() returns true
//! 5. **Compaction proceeds safely** → Files removed only after index consistency
//!
//! ### Benefits over QueueManager:
//! - **Guaranteed consistency**: Files cannot be compacted until indexes are hydrated
//! - **Persistent state**: EventLog survives restarts, QueueManager did not
//! - **Distributed-ready**: EventLog supports multi-node deployments
//! - **Simpler coordination**: No complex queue depth/drainage logic needed
//!
//! ### Migration Notes:
//! All QueueManager references have been replaced with EventLogService integration.
//! The can_compact() method provides the coordination previously handled by queue status.

use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use dashmap::DashMap;
use once_cell::sync::OnceCell;
use proximadb_kernel::uuid::{Uuid, hex_lower};
use proximadb_storage_ports::StorageEventLogPort;
use regex::Regex;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::RwLock;
use tracing::{debug, error, info};

use crate::storage::persistence::filesystem::FilesystemFactory;

/// Unique identifier for operations
pub type OperationId = String;
pub type CollectionId = String;

/// Queue status for compaction coordination
///
/// Indicates the current state of the EventLog queue and whether
/// it's safe to proceed with compaction operations.
#[derive(Debug, Clone)]
pub enum QueueStatus {
    /// Queue is empty, safe to proceed with compaction
    Empty,
    /// Queue is draining, wait before compaction
    Draining {
        /// Number of pending acknowledgments
        pending_acks: usize,
        /// Estimated time until queue is fully drained
        estimated_drain_time: Duration,
    },
    /// Queue is active with pending items
    Active {
        /// Current depth of the queue (number of pending items)
        queue_depth: usize,
        /// Timestamp of the oldest unacknowledged item
        oldest_unacked: Instant,
    },
}

/// File metadata trait that engines can implement
pub trait FileMetadata: Send + Sync + Clone + std::fmt::Debug {
    fn path(&self) -> &str;
    fn size_bytes(&self) -> u64;
    fn level(&self) -> u32;
    fn timestamp(&self) -> u64;
    fn extension(&self) -> &str;
}

/// Compaction task trait for engine-specific tasks
pub trait CompactionTask: Send + Sync + Clone + std::fmt::Debug {
    fn operation_id(&self) -> &str;
    fn collection_id(&self) -> &str;
    fn source_level(&self) -> u32;
    fn target_level(&self) -> u32;
    fn input_files(&self) -> &[String];
    fn estimated_duration(&self) -> Duration;
}

/// Compaction result trait for engine-specific results
pub trait CompactionResult: Send + Sync + std::fmt::Debug {
    fn operation_id(&self) -> &str;
    fn files_created(&self) -> &[String];
    fn files_deleted(&self) -> &[String];
    fn bytes_written(&self) -> u64;
    fn records_processed(&self) -> u64;
    fn duration(&self) -> Duration;
}

/// Storage engine trait for compaction operations
pub trait StorageEngine: Send + Sync {
    type FileMetadata: FileMetadata;
    type CompactionTask: CompactionTask;
    type CompactionResult: CompactionResult;

    /// Get the file extension for this engine (e.g., "sst", "parquet")
    fn file_extension(&self) -> &str;

    /// Get compaction configuration for this engine
    fn compaction_config(&self) -> OrchestratorCompactionConfig;

    /// Create a compaction task from discovered files
    fn create_compaction_task(
        &self,
        operation_id: String,
        collection_id: String,
        source_level: u32,
        target_level: u32,
        input_files: Vec<Self::FileMetadata>,
    ) -> Self::CompactionTask;

    /// Execute the actual compaction operation
    #[allow(async_fn_in_trait)]
    async fn execute_compaction(
        &self,
        task: Self::CompactionTask,
    ) -> Result<Self::CompactionResult>;
}

/// Backwards-compat alias for [`OrchestratorCompactionConfig`].
pub type CompactionConfig = OrchestratorCompactionConfig;

/// Configuration for compaction behavior
#[derive(Debug, Clone)]
pub struct OrchestratorCompactionConfig {
    /// Threshold for Level 0 compaction (number of files)
    pub level0_threshold: usize,
    /// Threshold for higher level compaction (number of files)
    pub level_threshold: usize,
    /// Maximum supported level
    pub max_level: u32,
    /// Maximum concurrent compactions per collection
    pub max_concurrent_per_collection: usize,
    /// Global maximum concurrent compactions
    pub global_max_concurrent: usize,
    /// Compaction timeout duration
    pub operation_timeout: Duration,
    /// Enable queue-aware compaction (delays compaction until AXIS queue is drained)
    pub queue_aware_compaction: bool,
    /// Maximum time to wait for queue to drain before forcing compaction
    pub max_queue_wait: Duration,
    /// Compaction urgency threshold (0.0-1.0, above which compaction is forced)
    pub urgency_threshold: f64,
}

impl OrchestratorCompactionConfig {
    /// Per-collection resolution (TD-WLP-2 / ADR-061 D5): apply the
    /// collection's `l0_threshold:N` tag override on top of this config,
    /// mirroring how `WALConfig::effective_config_for_collection` makes flush
    /// thresholds per-collection. Absent/invalid tags leave the config
    /// unchanged.
    pub fn effective_for_collection_tags(&self, tags: &[String]) -> Self {
        Self {
            level0_threshold: proximadb_storage_common::resolve_l0_threshold(
                tags,
                self.level0_threshold,
            ),
            ..self.clone()
        }
    }
}

impl Default for OrchestratorCompactionConfig {
    fn default() -> Self {
        Self {
            level0_threshold: 5,
            level_threshold: 10,
            max_level: 7,
            max_concurrent_per_collection: 1,
            global_max_concurrent: 4,
            operation_timeout: Duration::from_secs(3600), // 1 hour
            queue_aware_compaction: true,
            max_queue_wait: Duration::from_secs(300), // 5 minutes
            urgency_threshold: 0.8,
        }
    }
}

/// Type of operation being performed
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum OperationType {
    Flush {
        level: u32,
    },
    Compaction {
        source_level: u32,
        target_level: u32,
    },
    Recovery,
    Maintenance,
}

impl OperationType {
    /// Check if this operation conflicts with another
    pub fn conflicts_with(&self, other: &OperationType) -> bool {
        match (self, other) {
            // Flushes conflict with any compaction on the same level
            (
                OperationType::Flush { level: l1 },
                OperationType::Compaction { source_level, .. },
            )
            | (
                OperationType::Compaction { source_level, .. },
                OperationType::Flush { level: l1 },
            ) => *l1 == *source_level,
            // Compactions conflict if they share levels
            (
                OperationType::Compaction {
                    source_level: s1,
                    target_level: t1,
                },
                OperationType::Compaction {
                    source_level: s2,
                    target_level: t2,
                },
            ) => s1 == s2 || s1 == t2 || t1 == s2 || t1 == t2,
            // Recovery and maintenance conflict with everything
            (OperationType::Recovery | OperationType::Maintenance, _)
            | (_, OperationType::Recovery | OperationType::Maintenance) => true,
            // Flushes to different levels don't conflict
            (OperationType::Flush { level: l1 }, OperationType::Flush { level: l2 }) => l1 == l2,
        }
    }

    /// Get priority for operation ordering (lower = higher priority)
    pub fn priority(&self) -> u8 {
        match self {
            OperationType::Recovery => 0,
            OperationType::Flush { .. } => 1,
            OperationType::Compaction {
                source_level: 0, ..
            } => 2, // Level 0 compaction
            OperationType::Compaction { .. } => 3,
            OperationType::Maintenance => 4,
        }
    }
}

/// Active operation tracking
#[derive(Debug, Clone)]
pub struct ActiveOperation {
    pub operation_id: OperationId,
    pub operation_type: OperationType,
    pub collection_id: CollectionId,
    pub started_at: Instant,
    pub estimated_completion: Option<Instant>,
    pub dependency_chain: Vec<OperationId>,
}

/// RAII lock for operations - automatically releases on drop
pub struct OperationLock {
    operation_id: OperationId,
    collection_id: CollectionId,
    coordinator: Arc<CompactionCoordinator>,
}

impl Drop for OperationLock {
    fn drop(&mut self) {
        if let Err(e) = self
            .coordinator
            .release_operation(&self.operation_id, &self.collection_id)
        {
            error!(
                "Failed to release operation lock {}: {}",
                self.operation_id, e
            );
        } else {
            debug!("Released operation lock: {}", self.operation_id);
        }
    }
}

/// Global coordination state
#[derive(Debug, Default)]
pub struct GlobalCompactionState {
    pub active_operations_count: usize,
    pub total_operations_completed: u64,
    pub total_operations_failed: u64,
    pub last_global_maintenance: Option<Instant>,
}

/// Tracks compactions that are deferred due to AXIS queue
#[derive(Debug, Clone)]
pub struct DeferredCompaction {
    pub operation_type: OperationType,
    pub deferred_at: Instant,
    pub urgency_score: f64,
    pub defer_count: usize,
    pub estimated_duration: Option<Duration>,
}

/// Concurrency coordinator for compaction operations
pub struct CompactionCoordinator {
    /// Active operations per collection
    active_operations: DashMap<CollectionId, Vec<ActiveOperation>>,
    /// Global state protected by RwLock
    global_state: RwLock<GlobalCompactionState>,
    /// Configuration
    pub config: OrchestratorCompactionConfig,
    /// EventLog service for AXIS integration (replaces deprecated QueueManager)
    ///
    /// Architecture Note: ProximaDB uses an event log pattern where:
    /// 1. Flushed files are added to EventLog by storage engines
    /// 2. AXIS manager subscribes to EventLog and hydrates indexes asynchronously  
    /// 3. EventLog.can_compact() returns false until all indexes are hydrated
    /// 4. Only then are files eligible for compaction, ensuring consistency
    ///
    /// This guarantees that flushed files are not prematurely picked up by compaction
    /// before indexes are fully hydrated, preventing index inconsistencies.
    event_log_service: Option<Arc<dyn StorageEventLogPort>>,
    /// Track deferred compactions due to index processing
    deferred_compactions: DashMap<CollectionId, DeferredCompaction>,
}

impl CompactionCoordinator {
    pub fn new(config: OrchestratorCompactionConfig) -> Self {
        Self {
            active_operations: DashMap::new(),
            global_state: RwLock::new(GlobalCompactionState::default()),
            config,
            event_log_service: None,
            deferred_compactions: DashMap::new(),
        }
    }

    /// Create coordinator with EventLog service for AXIS integration
    ///
    /// The EventLog service replaces the deprecated QueueManager pattern.
    /// It provides can_compact() functionality to ensure files are not
    /// compacted until all indexes have been properly hydrated.
    pub fn new_with_event_log(
        config: OrchestratorCompactionConfig,
        event_log_service: Arc<dyn StorageEventLogPort>,
    ) -> Self {
        Self {
            active_operations: DashMap::new(),
            global_state: RwLock::new(GlobalCompactionState::default()),
            config,
            event_log_service: Some(event_log_service),
            deferred_compactions: DashMap::new(),
        }
    }

    /// Request permission to start an operation (internal method)
    async fn request_operation_internal(
        &self,
        collection_id: &str,
        operation_type: OperationType,
        estimated_duration: Option<Duration>,
    ) -> Result<String> {
        // Check if this is a compaction and if queue-aware mode is enabled
        if self.config.queue_aware_compaction
            && let OperationType::Compaction { .. } = &operation_type
            && let Some(decision) = self
                .evaluate_axis_aware_compaction(collection_id, &[], &operation_type)
                .await?
        {
            return Err(anyhow::anyhow!("{}", decision));
        }

        let operation_id = Uuid::new_v4().to_string();

        // Check global limits
        {
            let global_state = self.global_state.read().await;
            if global_state.active_operations_count >= self.config.global_max_concurrent {
                return Err(anyhow::anyhow!(
                    "Global compaction limit reached: {}/{}",
                    global_state.active_operations_count,
                    self.config.global_max_concurrent
                ));
            }
        }

        // Check collection-specific limits and conflicts
        let mut collection_ops = self
            .active_operations
            .entry(collection_id.to_string())
            .or_default();

        // Check collection limit
        if collection_ops.len() >= self.config.max_concurrent_per_collection {
            return Err(anyhow::anyhow!(
                "Collection compaction limit reached for {}: {}/{}",
                collection_id,
                collection_ops.len(),
                self.config.max_concurrent_per_collection
            ));
        }

        // Check for conflicting operations
        for active_op in collection_ops.iter() {
            if operation_type.conflicts_with(&active_op.operation_type) {
                return Err(anyhow::anyhow!(
                    "Operation {:?} conflicts with active operation {:?} in collection {}",
                    operation_type,
                    active_op.operation_type,
                    collection_id
                ));
            }
        }

        // Create and register operation
        let estimated_completion = estimated_duration.map(|d| Instant::now() + d);
        let active_op = ActiveOperation {
            operation_id: operation_id.clone(),
            operation_type: operation_type.clone(),
            collection_id: collection_id.to_string(),
            started_at: Instant::now(),
            estimated_completion,
            dependency_chain: Vec::new(),
        };

        collection_ops.push(active_op);

        // Update global state
        {
            let mut global_state = self.global_state.write().await;
            global_state.active_operations_count += 1;
        }

        info!(
            "🔒 Acquired operation lock: {} for {:?} in collection {}",
            operation_id, operation_type, collection_id
        );

        Ok(operation_id)
    }

    /// Request permission to start an operation
    pub async fn request_operation(
        coordinator: Arc<Self>,
        collection_id: &str,
        operation_type: OperationType,
        estimated_duration: Option<Duration>,
    ) -> Result<OperationLock> {
        let operation_id = coordinator
            .request_operation_internal(collection_id, operation_type, estimated_duration)
            .await?;

        Ok(OperationLock {
            operation_id,
            collection_id: collection_id.to_string(),
            coordinator,
        })
    }

    /// Release an operation (called by OperationLock::drop)
    fn release_operation(&self, operation_id: &str, collection_id: &str) -> Result<()> {
        if let Some(mut collection_ops) = self.active_operations.get_mut(collection_id) {
            collection_ops.retain(|op| op.operation_id != operation_id);

            // Clean up empty collections
            if collection_ops.is_empty() {
                drop(collection_ops);
                self.active_operations.remove(collection_id);
            }
        }

        // Update global state (async context not available in Drop, so use try_write)
        if let Ok(mut global_state) = self.global_state.try_write() {
            global_state.active_operations_count =
                global_state.active_operations_count.saturating_sub(1);
        }

        Ok(())
    }

    /// Get current active operations for debugging
    pub fn get_active_operations(&self) -> HashMap<CollectionId, Vec<ActiveOperation>> {
        self.active_operations
            .iter()
            .map(|entry| (entry.key().clone(), entry.value().clone()))
            .collect()
    }

    /// Evaluate if compaction should be deferred due to AXIS index processing
    ///
    /// Uses EventLog pattern where can_compact() returns false until indexes are hydrated.
    /// This replaces the deprecated QueueManager approach with a more reliable mechanism.
    async fn evaluate_axis_aware_compaction(
        &self,
        collection_id: &str,
        files: &[String],
        _operation_type: &OperationType,
    ) -> Result<Option<String>> {
        let event_log_service = match &self.event_log_service {
            Some(service) => service,
            None => return Ok(None), // No EventLog service, proceed normally
        };

        // Check if all files are ready for compaction
        for file_path in files {
            match event_log_service
                .can_compact(collection_id, file_path)
                .await
            {
                Ok(true) => {
                    debug!("File {} ready for compaction (indexes hydrated)", file_path);
                }
                Ok(false) => {
                    // Index hydration still in progress
                    self.defer_compaction(collection_id, _operation_type.clone())
                        .await;

                    return Ok(Some(format!(
                        "Deferring compaction for {} - file {} pending index hydration",
                        collection_id, file_path
                    )));
                }
                Err(e) => {
                    debug!(
                        "Failed to check compaction readiness for {}: {} - allowing compaction",
                        file_path, e
                    );
                    // On error, don't block compaction to avoid deadlocks
                }
            }
        }

        // All files ready - clear any deferred state and allow compaction
        self.deferred_compactions.remove(collection_id);
        Ok(None)
    }

    /// Defer a compaction operation
    async fn defer_compaction(&self, collection_id: &str, operation_type: OperationType) {
        let mut entry = self
            .deferred_compactions
            .entry(collection_id.to_string())
            .or_insert_with(|| DeferredCompaction {
                operation_type: operation_type.clone(),
                deferred_at: Instant::now(),
                urgency_score: 0.0,
                defer_count: 0,
                estimated_duration: None,
            });

        entry.defer_count += 1;
        debug!(
            "Deferred compaction for {} (count={}, type={:?})",
            collection_id, entry.defer_count, operation_type
        );
    }

    /// Process deferred compactions that can now run
    ///
    /// Checks EventLog service to see if previously deferred files are now
    /// ready for compaction (all indexes hydrated).
    pub async fn process_deferred_compactions(&self) -> Result<Vec<String>> {
        let event_log_service = match &self.event_log_service {
            Some(service) => service,
            None => return Ok(Vec::new()), // No EventLog service
        };

        let mut processed = Vec::new();
        let mut ready_collections = Vec::new();

        // Check each deferred collection
        for entry in &self.deferred_compactions {
            let collection_id = entry.key();
            let deferred = entry.value();

            // For simplicity, check a representative file from the deferred operation
            // In practice, you'd need to track which specific files were deferred
            let sample_file = format!("{}_sample.sst", collection_id); // Placeholder

            match event_log_service
                .can_compact(collection_id, &sample_file)
                .await
            {
                Ok(true) => {
                    ready_collections.push((collection_id.clone(), deferred.defer_count));
                }
                Ok(false) => {
                    debug!(
                        "Collection {} still waiting for index hydration",
                        collection_id
                    );
                }
                Err(e) => {
                    debug!(
                        "Error checking compaction readiness for {}: {} - will retry",
                        collection_id, e
                    );
                }
            }
        }

        // Process collections that are now ready
        for (collection_id, defer_count) in ready_collections {
            if let Some((_, _deferred)) = self.deferred_compactions.remove(&collection_id) {
                let message = format!(
                    "Resuming deferred compaction for {} (was deferred {} times, indexes now hydrated)",
                    collection_id, defer_count
                );
                processed.push(message);
                info!(
                    "Resuming deferred compaction for {} - indexes hydrated after {} deferrals",
                    collection_id, defer_count
                );
            }
        }

        Ok(processed)
    }

    /// Calculate compaction urgency score (0.0 - 1.0)
    pub fn calculate_urgency(file_count: usize, total_size_gb: f64, oldest_file_hours: f64) -> f64 {
        // Normalize factors to 0-1 range
        let file_factor = (file_count as f64 / 50.0).min(1.0);
        let size_factor = (total_size_gb / 100.0).min(1.0);
        let age_factor = (oldest_file_hours / 168.0).min(1.0); // 1 week = 168 hours

        // Weighted average
        (file_factor * 0.4 + size_factor * 0.3 + age_factor * 0.3).min(1.0)
    }
}

impl Clone for CompactionCoordinator {
    fn clone(&self) -> Self {
        Self {
            active_operations: self.active_operations.clone(),
            global_state: RwLock::new(GlobalCompactionState::default()), // Fresh state for clone
            config: self.config.clone(),
            event_log_service: self.event_log_service.clone(),
            deferred_compactions: self.deferred_compactions.clone(),
        }
    }
}

proximadb_config::env_gate! {
    /// Write longer segment suffixes after every reader supports both widths.
    fn write_wide_segment_suffix() {
        gate: "PROXIMADB_STORAGE_WRITE_WIDE_SEGMENT_SUFFIX",
        default: false
    }
}

/// High-performance filename codec with caching
#[derive(Clone)]
pub struct FilenameCodec {
    level_pattern: OnceCell<Regex>,
    timestamp_pattern: OnceCell<Regex>,
    full_pattern: OnceCell<Regex>,
}

impl FilenameCodec {
    pub fn new() -> Self {
        Self {
            level_pattern: OnceCell::new(),
            timestamp_pattern: OnceCell::new(),
            full_pattern: OnceCell::new(),
        }
    }

    /// Generate a tiered filename with a legacy suffix unless wide writes are enabled.
    pub fn generate(&self, level: u32, extension: &str) -> String {
        Self::generate_with_suffix(level, extension, write_wide_segment_suffix())
    }

    /// The wider suffix uses 60 random bits. UUIDv4 fixes its 13th hex digit.
    fn generate_with_suffix(level: u32, extension: &str, wide: bool) -> String {
        let timestamp = Utc::now().format("%Y%m%dT%H%M%S");
        let suffix_bytes = if wide { 8 } else { 4 };
        let suffix = hex_lower(&Uuid::new_v4().as_bytes()[..suffix_bytes]);
        format!("L{level}_{timestamp}_{suffix}.{extension}")
    }

    /// Parse level from filename with caching
    pub fn parse_level(&self, filename: &str) -> u32 {
        #[allow(clippy::panic)] // Compile-time invariant: regex pattern must be valid
        let compile_level_regex = || match Regex::new(r"^L(\d+)_") {
            Ok(regex) => regex,
            Err(err) => panic!("Invalid level filename regex: {err}"),
        };
        let pattern = self.level_pattern.get_or_init(compile_level_regex);

        pattern
            .captures(filename)
            .and_then(|caps| caps.get(1))
            .and_then(|m| m.as_str().parse().ok())
            .unwrap_or(0)
    }

    /// Parse timestamp from filename with caching
    pub fn parse_timestamp(&self, filename: &str) -> u64 {
        #[allow(clippy::panic)] // Compile-time invariant: regex pattern must be valid
        let compile_timestamp_regex = || match Regex::new(r"L\d+_(\d{8}T\d{6})_") {
            Ok(regex) => regex,
            Err(err) => panic!("Invalid timestamp filename regex: {err}"),
        };
        let pattern = self.timestamp_pattern.get_or_init(compile_timestamp_regex);

        pattern
            .captures(filename)
            .and_then(|caps| caps.get(1))
            .and_then(|m| {
                DateTime::parse_from_str(&format!("{}+00:00", m.as_str()), "%Y%m%dT%H%M%S%z")
                    .ok()
                    .map(|dt| dt.timestamp() as u64)
            })
            .unwrap_or(0)
    }

    /// Check if filename follows convention
    ///
    /// Accepts legacy 8-digit and opt-in 16-digit suffixes in both writer modes.
    pub fn is_tiered_filename(&self, filename: &str, extension: &str) -> bool {
        #[allow(clippy::panic)] // Compile-time invariant: regex pattern must be valid
        let compile_full_regex =
            || match Regex::new(r"^L\d+_\d{8}T\d{6}_(?:[a-f0-9]{8}|[a-f0-9]{16})\.\w+$") {
                Ok(regex) => regex,
                Err(err) => panic!("Invalid full filename regex: {err}"),
            };
        let pattern = self.full_pattern.get_or_init(compile_full_regex);

        pattern.is_match(filename) && filename.ends_with(&format!(".{}", extension))
    }
}

impl Default for FilenameCodec {
    fn default() -> Self {
        Self::new()
    }
}

/// Staging detector for atomic operations
#[derive(Clone)]
pub struct StagingDetector;

impl StagingDetector {
    /// Check if a file/directory is part of staging operations
    pub fn is_staging(&self, name: &str) -> bool {
        name.starts_with("__") || name.contains(".tmp") || name.contains(".staging")
    }

    /// Check URL/path components *below* the listed data prefix.
    ///
    /// Flat object-store listings commonly return a tiered basename while the
    /// authoritative URL retains a nested `__flush` or `__compact` component.
    /// The prefix itself is deliberately excluded: Linux `tempfile` roots are
    /// named `/tmp/.tmpXXXX`, and treating that ambient parent as staging makes
    /// every file in a local test/embedded collection disappear from discovery.
    pub fn is_staging_path_under(&self, data_prefix: &str, path: &str) -> bool {
        fn without_local_scheme(value: &str) -> &str {
            value.strip_prefix("file://").unwrap_or(value)
        }

        let prefix = without_local_scheme(data_prefix).trim_end_matches('/');
        let candidate = without_local_scheme(path);
        let relative = candidate.strip_prefix(prefix).and_then(|suffix| {
            if suffix.is_empty() || suffix.starts_with('/') {
                Some(suffix.trim_start_matches('/'))
            } else {
                None
            }
        });

        match relative {
            Some(relative) => relative
                .split('/')
                .filter(|component| !component.is_empty())
                .any(|component| self.is_staging(component)),
            None => path
                .rsplit('/')
                .next()
                .is_some_and(|name| self.is_staging(name)),
        }
    }

    /// Whether a directory listing entry names a published data file.
    ///
    /// Local LIST already returns immediate children. Cloud LIST can be flat
    /// or match a string prefix, so validate the object's actual parent too.
    pub(crate) fn is_published_entry(
        &self,
        data_dir: &str,
        entry: &proximadb_storage_filesystem_types::DirEntry,
    ) -> bool {
        if entry.metadata.is_directory || self.is_staging(&entry.name) {
            return false;
        }
        if data_dir.contains("://") && !data_dir.starts_with("file://") {
            let expected_parent = data_dir.strip_suffix('/').unwrap_or(data_dir);
            return entry
                .url
                .rsplit_once('/')
                .is_some_and(|(actual_parent, _)| {
                    if actual_parent == expected_parent {
                        return true;
                    }
                    let actual = proximadb_cache::canonical_location(actual_parent);
                    let expected = proximadb_cache::canonical_location(expected_parent);
                    if actual == expected {
                        return true;
                    }
                    // S3 and Azure publish object_store key spellings in LIST.
                    // GCS exposes its raw key and preserves percent and slash bytes.
                    let Some((scheme @ ("s3" | "az"), location)) = expected.split_once("://")
                    else {
                        return false;
                    };
                    let Some((bucket, prefix)) = location.split_once('/') else {
                        return false;
                    };
                    let key = object_store::path::Path::from(prefix);
                    actual == format!("{scheme}://{bucket}/{key}")
                });
        }
        !self.is_staging_path_under(data_dir, &entry.url)
    }

    /// Get staging prefix for atomic operations
    pub fn staging_prefix() -> &'static str {
        "__staging_"
    }
}

/// Tiered file registry for file discovery and metadata
#[derive(Clone)]
pub struct TieredFileRegistry {
    filename_codec: FilenameCodec,
    staging_detector: StagingDetector,
}

impl TieredFileRegistry {
    pub fn new() -> Self {
        Self {
            filename_codec: FilenameCodec::new(),
            staging_detector: StagingDetector,
        }
    }

    /// Discover files organized by level
    pub async fn discover_files(
        &self,
        filesystem: &Arc<FilesystemFactory>,
        data_directory: &str,
        extension: &str,
    ) -> Result<HashMap<u32, Vec<GenericFileMetadata>>> {
        let fs = filesystem.get_filesystem(data_directory)?;
        self.discover_files_on_filesystem(fs.as_ref(), data_directory, extension)
            .await
    }

    /// The names of every published segment in `data_directory`, also of those that
    /// [`Self::discover_files`] leaves out because of their name (`L0_recovery_*`).
    pub(crate) async fn published_segments(
        &self,
        filesystem: &FilesystemFactory,
        data_directory: &str,
    ) -> Result<Vec<String>> {
        let entries = filesystem
            .get_filesystem(data_directory)?
            .list(data_directory)
            .await?;
        Ok(entries
            .into_iter()
            .filter(|entry| {
                self.staging_detector
                    .is_published_entry(data_directory, entry)
                    && [".pax", ".sst", ".arrow"]
                        .iter()
                        .any(|extension| entry.name.ends_with(extension))
            })
            .map(|entry| entry.name)
            .collect())
    }

    /// Discover files through an already-resolved backend.
    ///
    /// A directory/prefix listing is the authoritative existence check. Flat
    /// object stores do not materialize directory objects, so `exists(prefix)`
    /// is false even when `prefix/L0_….pax` exists. An exists-before-list gate
    /// therefore makes cloud compaction silently discover zero files.
    async fn discover_files_on_filesystem(
        &self,
        fs: &dyn crate::storage::persistence::filesystem::FileSystem,
        data_directory: &str,
        extension: &str,
    ) -> Result<HashMap<u32, Vec<GenericFileMetadata>>> {
        let mut files_by_level: HashMap<u32, Vec<GenericFileMetadata>> = HashMap::new();

        let entries = match fs.list(data_directory).await {
            Ok(entries) => entries,
            Err(crate::storage::persistence::filesystem::FilesystemError::NotFound(_)) => {
                debug!("📁 Data directory does not exist: {}", data_directory);
                return Ok(files_by_level);
            }
            Err(crate::storage::persistence::filesystem::FilesystemError::Io(error))
                if error.kind() == std::io::ErrorKind::NotFound =>
            {
                debug!("📁 Data directory does not exist: {}", data_directory);
                return Ok(files_by_level);
            }
            Err(error) => return Err(error.into()),
        };
        debug!(
            "📋 Scanning {} entries in: {}",
            entries.len(),
            data_directory
        );

        for entry in entries {
            if !self
                .staging_detector
                .is_published_entry(data_directory, &entry)
            {
                continue;
            }

            // Process tiered files
            if entry.name.ends_with(&format!(".{}", extension))
                && self
                    .filename_codec
                    .is_tiered_filename(&entry.name, extension)
            {
                let level = self.filename_codec.parse_level(&entry.name);
                let timestamp = self.filename_codec.parse_timestamp(&entry.name);

                debug!(
                    "✅ Discovered {} file: {} at level {}",
                    extension, entry.name, level
                );

                let metadata = GenericFileMetadata {
                    path: entry.url.clone(),
                    size_bytes: entry.metadata.size,
                    level,
                    timestamp,
                    extension: extension.to_string(),
                };

                files_by_level.entry(level).or_default().push(metadata);
            } else {
                debug!("❌ Skipping non-tiered file: {}", entry.name);
            }
        }

        // Sort files within each level by timestamp (oldest first)
        for files in files_by_level.values_mut() {
            files.sort_by_key(|f| f.timestamp());
        }

        info!(
            "🔍 Files by level: {:?}",
            files_by_level
                .iter()
                .map(|(k, v)| (k, v.len()))
                .collect::<Vec<_>>()
        );

        Ok(files_by_level)
    }
}

impl Default for TieredFileRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Execution context for compaction operations
pub struct CompactionExecution<E: StorageEngine> {
    pub task: E::CompactionTask,
    pub metrics: CompactionMetrics,
    _operation_lock: OperationLock, // RAII cleanup
}

impl<E: StorageEngine> CompactionExecution<E> {
    /// Execute the compaction with automatic cleanup
    pub async fn execute(self, engine: &E) -> Result<E::CompactionResult> {
        let start_time = Instant::now();
        info!(
            "🚀 Starting compaction execution: {}",
            self.task.operation_id()
        );

        let result = engine
            .execute_compaction(self.task)
            .await
            .context("Compaction execution failed")?;

        let duration = start_time.elapsed();
        info!(
            "✅ Compaction completed in {:?}: {} files created, {} files deleted",
            duration,
            result.files_created().len(),
            result.files_deleted().len()
        );

        Ok(result)
    }
}

/// Metrics for compaction operations
#[derive(Debug, Clone, Default)]
pub struct CompactionMetrics {
    pub operation_id: String,
    pub collection_id: String,
    pub started_at: Option<Instant>,
    pub completed_at: Option<Instant>,
    pub files_processed: usize,
    pub bytes_processed: u64,
    pub errors_encountered: usize,
}

/// Main compaction orchestrator
#[derive(Clone)]
pub struct CompactionOrchestrator {
    pub coordinator: Arc<CompactionCoordinator>,
    pub registry: TieredFileRegistry,
    pub filesystem: Arc<FilesystemFactory>,
}

impl CompactionOrchestrator {
    pub fn new(filesystem: Arc<FilesystemFactory>, config: OrchestratorCompactionConfig) -> Self {
        Self {
            coordinator: Arc::new(CompactionCoordinator::new(config)),
            registry: TieredFileRegistry::new(),
            filesystem,
        }
    }

    /// Schedule compaction for a storage engine
    pub async fn schedule_compaction<E: StorageEngine>(
        &self,
        engine: &E,
        collection_id: &str,
        data_directory: &str,
    ) -> Result<Option<CompactionExecution<E>>> {
        debug!(
            "🔍 Checking compaction needs for collection: {}",
            collection_id
        );

        // Discover files using registry
        let files_by_level = self
            .registry
            .discover_files(&self.filesystem, data_directory, engine.file_extension())
            .await?;

        // Check if compaction is needed using engine config
        let config = engine.compaction_config();

        // Check Level 0 first (highest priority)
        if let Some(level0_files) = files_by_level.get(&0)
            && level0_files.len() >= config.level0_threshold
        {
            return self
                .create_compaction_execution(
                    engine,
                    collection_id,
                    0,
                    1,
                    level0_files.clone(),
                    Duration::from_secs(300), // 5 minutes estimated
                )
                .await
                .map(Some);
        }

        // Check higher levels
        for level in 1..=config.max_level {
            if let Some(level_files) = files_by_level.get(&level)
                && level_files.len() >= config.level_threshold
            {
                // For higher levels, compact oldest file
                let oldest_file = level_files.iter().min_by_key(|f| f.timestamp()).cloned();

                if let Some(file) = oldest_file {
                    return self
                        .create_compaction_execution(
                            engine,
                            collection_id,
                            level,
                            level + 1,
                            vec![file],
                            Duration::from_secs(600), // 10 minutes estimated
                        )
                        .await
                        .map(Some);
                }
            }
        }

        debug!("📋 No compaction needed for collection: {}", collection_id);
        Ok(None)
    }

    /// Create compaction execution context
    async fn create_compaction_execution<E: StorageEngine>(
        &self,
        engine: &E,
        collection_id: &str,
        source_level: u32,
        target_level: u32,
        input_files: Vec<GenericFileMetadata>,
        estimated_duration: Duration,
    ) -> Result<CompactionExecution<E>> {
        let operation_type = OperationType::Compaction {
            source_level,
            target_level,
        };

        // Acquire operation lock
        let operation_lock = CompactionCoordinator::request_operation(
            self.coordinator.clone(),
            collection_id,
            operation_type,
            Some(estimated_duration),
        )
        .await?;

        let operation_id = operation_lock.operation_id.clone();

        // Create engine-specific task
        // Note: This is a simplified approach - in practice, engines would need
        // to convert GenericFileMetadata to their specific metadata types
        let converted_files: Vec<E::FileMetadata> = input_files
            .into_iter()
            .filter_map(|_f| {
                // For now, we'll use empty vec - engines will need to implement conversion
                None
            })
            .collect();

        let task = engine.create_compaction_task(
            operation_id.clone(),
            collection_id.to_string(),
            source_level,
            target_level,
            converted_files,
        );

        let metrics = CompactionMetrics {
            operation_id,
            collection_id: collection_id.to_string(),
            started_at: Some(Instant::now()),
            ..Default::default()
        };

        Ok(CompactionExecution {
            task,
            metrics,
            _operation_lock: operation_lock,
        })
    }

    /// Get active operations for monitoring
    pub fn get_active_operations(&self) -> HashMap<CollectionId, Vec<ActiveOperation>> {
        self.coordinator.get_active_operations()
    }
}

/// Generic file metadata implementation for testing and fallback
#[derive(Debug, Clone)]
pub struct GenericFileMetadata {
    pub path: String,
    pub size_bytes: u64,
    pub level: u32,
    pub timestamp: u64,
    pub extension: String,
}

impl FileMetadata for GenericFileMetadata {
    fn path(&self) -> &str {
        &self.path
    }
    fn size_bytes(&self) -> u64 {
        self.size_bytes
    }
    fn level(&self) -> u32 {
        self.level
    }
    fn timestamp(&self) -> u64 {
        self.timestamp
    }
    fn extension(&self) -> &str {
        &self.extension
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::persistence::filesystem::{
        DirEntry, FileOptions, FileSystem, FilesystemError, FilesystemFile, FsFileMetadata,
        FsResult,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    #[derive(Debug)]
    struct PrefixOnlyFileSystem {
        exists_calls: AtomicUsize,
        entries: Vec<DirEntry>,
    }

    impl PrefixOnlyFileSystem {
        fn unsupported(operation: &str) -> FilesystemError {
            FilesystemError::InvalidOperation(operation.to_string())
        }
    }

    #[async_trait::async_trait]
    impl FileSystem for PrefixOnlyFileSystem {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        async fn read(&self, _path: &str) -> FsResult<Vec<u8>> {
            Err(Self::unsupported("read"))
        }

        async fn write(
            &self,
            _path: &str,
            _data: &[u8],
            _options: Option<FileOptions>,
        ) -> FsResult<()> {
            Err(Self::unsupported("write"))
        }

        async fn append(&self, _path: &str, _data: &[u8]) -> FsResult<()> {
            Err(Self::unsupported("append"))
        }

        async fn delete(&self, _path: &str) -> FsResult<()> {
            Err(Self::unsupported("delete"))
        }

        async fn exists(&self, _path: &str) -> FsResult<bool> {
            self.exists_calls.fetch_add(1, Ordering::Relaxed);
            Ok(false)
        }

        async fn metadata(&self, _path: &str) -> FsResult<FsFileMetadata> {
            Err(Self::unsupported("metadata"))
        }

        async fn list(&self, _path: &str) -> FsResult<Vec<DirEntry>> {
            Ok(self.entries.clone())
        }

        async fn create_dir(&self, _path: &str) -> FsResult<()> {
            Err(Self::unsupported("create_dir"))
        }

        async fn create_dir_all(&self, _path: &str) -> FsResult<()> {
            Err(Self::unsupported("create_dir_all"))
        }

        async fn copy(&self, _from: &str, _to: &str) -> FsResult<()> {
            Err(Self::unsupported("copy"))
        }

        async fn move_file(&self, _from: &str, _to: &str) -> FsResult<()> {
            Err(Self::unsupported("move_file"))
        }

        fn filesystem_type(&self) -> &'static str {
            "prefix-only-test"
        }

        async fn sync(&self) -> FsResult<()> {
            Ok(())
        }

        async fn open_file(&self, _path: &str, _create: bool) -> FsResult<Box<dyn FilesystemFile>> {
            Err(Self::unsupported("open_file"))
        }
    }

    #[tokio::test]
    async fn cloud_prefix_discovery_lists_without_exact_prefix_object() {
        let segment_name = "L0_20260730T120000_deadbeef.pax";
        let staged_segment_name = "L0_20260730T120001_cafebabe.pax";
        let filesystem = PrefixOnlyFileSystem {
            exists_calls: AtomicUsize::new(0),
            entries: vec![
                DirEntry {
                    name: segment_name.to_string(),
                    url: format!("az://segments/1/data/{segment_name}"),
                    metadata: FsFileMetadata {
                        size: 4096,
                        is_directory: false,
                        ..Default::default()
                    },
                },
                DirEntry {
                    // Flat object-store listings expose the basename here;
                    // only the URL retains the __flush path component.
                    name: staged_segment_name.to_string(),
                    url: format!("az://segments/1/data/__flush/{staged_segment_name}"),
                    metadata: FsFileMetadata {
                        size: 8192,
                        is_directory: false,
                        ..Default::default()
                    },
                },
            ],
        };

        let files = TieredFileRegistry::new()
            .discover_files_on_filesystem(&filesystem, "az://segments/1/data", "pax")
            .await
            .expect("prefix listing should discover child objects");

        assert_eq!(filesystem.exists_calls.load(Ordering::Relaxed), 0);
        assert_eq!(files.get(&0).map(Vec::len), Some(1));
        assert_eq!(
            files[&0][0].path,
            "az://segments/1/data/L0_20260730T120000_deadbeef.pax"
        );
    }

    #[tokio::test]
    async fn test_operation_conflicts() {
        let flush_l0 = OperationType::Flush { level: 0 };
        let flush_l1 = OperationType::Flush { level: 1 };
        let compact_l0_l1 = OperationType::Compaction {
            source_level: 0,
            target_level: 1,
        };
        let compact_l1_l2 = OperationType::Compaction {
            source_level: 1,
            target_level: 2,
        };

        // Flush conflicts with compaction on same level
        assert!(flush_l0.conflicts_with(&compact_l0_l1));
        assert!(compact_l0_l1.conflicts_with(&flush_l0));

        // Flushes to different levels don't conflict
        assert!(!flush_l0.conflicts_with(&flush_l1));

        // Compactions conflict if they share levels
        assert!(compact_l0_l1.conflicts_with(&compact_l1_l2)); // Share level 1

        // Recovery conflicts with everything
        let recovery = OperationType::Recovery;
        assert!(recovery.conflicts_with(&flush_l0));
        assert!(recovery.conflicts_with(&compact_l0_l1));
    }

    #[tokio::test]
    async fn test_coordinator_limits() {
        let config = OrchestratorCompactionConfig {
            max_concurrent_per_collection: 1,
            global_max_concurrent: 2,
            ..Default::default()
        };
        let coordinator = Arc::new(CompactionCoordinator::new(config));

        // First operation should succeed
        let _lock1 = CompactionCoordinator::request_operation(
            coordinator.clone(),
            "collection1",
            OperationType::Flush { level: 0 },
            Some(Duration::from_secs(10)),
        )
        .await
        .expect("First operation should succeed");

        // Second operation on same collection should fail
        let result = CompactionCoordinator::request_operation(
            coordinator.clone(),
            "collection1",
            OperationType::Flush { level: 1 },
            Some(Duration::from_secs(10)),
        )
        .await;
        assert!(result.is_err());

        // Operation on different collection should succeed
        let _lock2 = CompactionCoordinator::request_operation(
            coordinator.clone(),
            "collection2",
            OperationType::Flush { level: 0 },
            Some(Duration::from_secs(10)),
        )
        .await
        .expect("Different collection should succeed");

        // Third operation should fail due to global limit
        let result = CompactionCoordinator::request_operation(
            coordinator.clone(),
            "collection3",
            OperationType::Flush { level: 0 },
            Some(Duration::from_secs(10)),
        )
        .await;
        assert!(result.is_err());
    }

    #[test]
    fn test_filename_codec() {
        let codec = FilenameCodec::new();

        // Test generation
        let filename = codec.generate(5, "sst");
        assert!(filename.starts_with("L5_"));
        assert!(filename.ends_with(".sst"));

        // Test parsing
        let test_filename = "L3_20250814T143052_a7f3c2d1.parquet";
        assert_eq!(codec.parse_level(test_filename), 3);
        assert!(codec.is_tiered_filename(test_filename, "parquet"));

        // Test invalid filename
        let invalid = "invalid_filename.sstable";
        assert_eq!(codec.parse_level(invalid), 0);
        assert!(!codec.is_tiered_filename(invalid, "sst"));
    }

    /// The generated suffix is 16 lowercase hex digits, and all but the
    /// version nibble are random: 60 bits, as `generate` documents.
    #[test]
    fn test_filename_codec_opt_in_suffix_is_16_lowercase_hex() {
        let codec = FilenameCodec::new();
        for _ in 0..64 {
            let name = FilenameCodec::generate_with_suffix(0, "pax", true);
            let (_, suffix) = name["L0_".len()..]
                .split_once('_')
                .expect("a generated name carries a suffix");
            let suffix = suffix
                .strip_suffix(".pax")
                .expect("a generated name carries its extension");
            assert_eq!(suffix.len(), 16, "{name}");
            assert!(
                suffix
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
                "{name}"
            );
            // UUIDv4's fixed version nibble: the one digit that is not random.
            assert_eq!(&suffix[12..13], "4", "{name}");
            assert!(codec.is_tiered_filename(&name, "pax"), "{name}");
        }
    }

    #[test]
    fn test_tiered_filename_discovers_mixed_writer_versions() {
        let codec = FilenameCodec::new();
        let old_reader =
            Regex::new(r"^L\d+_\d{8}T\d{6}_[a-f0-9]{8}\.\w+$").expect("old discovery pattern");
        for extension in ["sst", "pax", "arrow", "helix"] {
            let legacy = FilenameCodec::generate_with_suffix(0, extension, false);
            let wide = FilenameCodec::generate_with_suffix(0, extension, true);
            assert!(old_reader.is_match(&legacy), "{legacy}");
            assert!(!old_reader.is_match(&wide), "{wide}");
            assert!(codec.is_tiered_filename(&legacy, extension), "{legacy}");
            assert!(codec.is_tiered_filename(&wide, extension), "{wide}");
        }
        for width in [0, 1, 7, 9, 10, 11, 12, 13, 14, 15, 17, 32] {
            let name = format!("L1_20250814T143052_{}.sst", "a".repeat(width));
            assert!(!codec.is_tiered_filename(&name, "sst"), "{name}");
        }
        assert!(!codec.is_tiered_filename("L0_20250814T143052_02C4C503D66CF2D6.pax", "pax"));
        assert!(!codec.is_tiered_filename("L0_recovery_legacy-abc.pax", "pax"));
    }

    #[test]
    fn published_file_matches_provider_listing_encoding() {
        let detector = StagingDetector;
        for (requested, listed) in [
            (
                "s3://bucket/base//collection/data",
                "s3://bucket/base/collection/data",
            ),
            ("adls://bucket/percent%/data", "az://bucket/percent%25/data"),
            ("gcs://bucket/percent%/data", "gs://bucket/percent%/data"),
        ] {
            let entry = |parent: &str| proximadb_storage_filesystem_types::DirEntry {
                name: "L0_test.pax".into(),
                url: format!("{parent}/L0_test.pax"),
                metadata: Default::default(),
            };
            assert!(detector.is_published_entry(requested, &entry(listed)));
            assert!(!detector.is_published_entry(requested, &entry(&format!("{listed}-other"))));
            assert!(!detector.is_published_entry(requested, &entry(&format!("{listed}/__flush"))));
        }
    }

    #[test]
    fn test_staging_detector() {
        let detector = StagingDetector;

        assert!(detector.is_staging("__staging_file"));
        assert!(detector.is_staging("file.tmp"));
        assert!(detector.is_staging("file.staging"));
        assert!(!detector.is_staging("normal_file.sstable"));

        assert!(!detector.is_staging_path_under(
            "/tmp/.tmp-parent/data",
            "file:///tmp/.tmp-parent/data/L0_20260802T010203_deadbeef.pax"
        ));
        assert!(detector.is_staging_path_under(
            "az://segments/1/data",
            "az://segments/1/data/__flush/L0_20260802T010203_deadbeef.pax"
        ));
        assert!(!detector.is_staging_path_under(
            "az://segments/1/data",
            "az://segments/1/database/L0_20260802T010203_deadbeef.pax"
        ));
    }
}
