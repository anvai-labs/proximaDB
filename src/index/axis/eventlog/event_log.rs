/*
 * Copyright 2025 ProximaDB
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

//! Filesystem-based persistent metadata queue for AXIS
//! Uses atomic coordination to ensure cloud storage compatibility

use anyhow::{Context, Result};
use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::RwLock;
use tracing::{debug, info, warn};

use crate::core::types::StorageEngineType;
use crate::storage::persistence::filesystem::{FileSystem, FilesystemFactory};
use crate::storage::transaction_coordinator::TransactionCoordinator;

/// Index event for async processing
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct IndexEvent {
    /// Unique event ID
    pub event_id: String,

    /// Collection ID
    pub collection_id: String,

    /// Flushed/compacted file paths
    pub file_paths: Vec<String>,

    /// Number of vectors
    pub vector_count: usize,

    /// Storage engine type
    pub storage_engine: StorageEngineType,

    /// Whether files contain quantized vectors
    pub has_quantized: bool,

    /// Whether files contain FP32 vectors
    pub has_fp32: bool,

    /// Event timestamp
    pub timestamp: u64,

    /// Operation type
    pub operation: OperationType,
}

/// Type of storage operation that triggered an index event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum OperationType {
    /// Memtable flush to persistent storage.
    Flush,
    /// Background compaction merging storage files.
    Compaction,
    /// Record deletion requiring index cleanup.
    Delete,
}

/// Alias for backward compatibility with EventLog consumer
pub type EventType = OperationType;

/// File indexing status
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileIndexingStatus {
    /// File path
    pub file_path: String,

    /// Indexes that need to process this file
    pub pending_indexes: Vec<String>,

    /// Indexes that have processed this file
    pub completed_indexes: Vec<String>,

    /// Whether file can be compacted
    pub ready_for_compaction: bool,

    /// Creation timestamp
    pub timestamp: u64,
}

/// Queue state for persistence
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct QueueState {
    /// All events in order
    events: Vec<IndexEvent>,

    /// File status tracking
    file_status: Vec<FileIndexingStatus>,

    /// Last processed offset per index
    processed_offsets: std::collections::HashMap<String, usize>,

    /// Queue version for compatibility
    version: u32,
}

/// Filesystem-based event log queue
pub struct EventLogQueue {
    /// Base URL for queue storage (e.g., s3://bucket/queue/ or file:///data/queue/)
    base_url: String,

    /// Collection ID
    collection_id: String,

    /// Filesystem for cloud-compatible storage
    filesystem: Arc<dyn FileSystem>,

    /// Transaction coordinator for safe writes
    transaction_coordinator: Arc<TransactionCoordinator>,

    /// In-memory active events
    active_events: Arc<RwLock<VecDeque<IndexEvent>>>,

    /// File indexing status
    file_status: Arc<DashMap<String, FileIndexingStatus>>,

    /// Processed offsets per index
    processed_offsets: Arc<DashMap<String, usize>>,

    /// Current queue version
    version: u32,
}

/// The event log's directory below a collection's storage base: `queue`. The
/// manager roots it at the collection's storage assignment, else at the first
/// storage location (`event_log_manager.rs`), and the files sit one `queue`
/// further down, under `queue/{collection}/`.
pub const EVENT_LOG_DIR: &str = "queue";

/// `{base}/queue`: the queue URL for a collection whose storage base is `base`.
/// The base is taken as the catalog row records it: one with a trailing
/// slash gives `base//queue`, an empty segment, as the manager has always
/// composed it.
pub fn event_log_queue_url(base: &str) -> String {
    format!("{base}/{EVENT_LOG_DIR}")
}

/// `{queue_url}/queue/{collection}/state.json`: the queue's durable state.
pub fn event_log_state_path(queue_url: &str, collection_id: &str) -> String {
    format!("{queue_url}/{EVENT_LOG_DIR}/{collection_id}/state.json")
}

/// `{queue_url}/queue/{collection}/events/`: where the events live.
pub fn event_log_events_dir(queue_url: &str, collection_id: &str) -> String {
    format!("{queue_url}/{EVENT_LOG_DIR}/{collection_id}/events/")
}

/// What an event-log key names, relative to a storage base: the inverse of
/// [`event_log_queue_url`] with the collection's base as `tenants/{tenant}` or
/// the bare location.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EventLogKey<'a> {
    /// The tenant the collection's base names, when it names one.
    pub tenant_id: Option<&'a str>,
    pub collection_id: &'a str,
    /// Everything below `queue/{collection}/`; empty for the directory itself.
    pub rest: &'a str,
}

/// Inverse for a key taken relative to a storage location:
/// `tenants/{tenant}/queue/queue/{collection}[/{rest}]` or
/// `queue/queue/{collection}[/{rest}]`. The queue URL is `{base}/queue` and
/// the files sit under `queue/{collection}/` below it, so the double `queue`
/// is the layout. A base recorded with a trailing slash gives `base//queue`,
/// and the key then carries that one empty segment right before the pair
/// (`tenants/{tenant}//queue/queue/…`): it is read all the same, for the
/// builder itself emits it, and it still names its tenant. `None` for any
/// other empty segment. The key names the tenant when the collection's base
/// does (TD-METERDIR-1 step 12).
pub fn parse_event_log_key(key: &str) -> Option<EventLogKey<'_>> {
    let (tenant_id, below) = match key.strip_prefix("tenants/") {
        Some(below) => {
            let (tenant, below) = below.split_once('/')?;
            if tenant.is_empty() {
                return None;
            }
            (Some(tenant), below)
        }
        None => (None, key),
    };
    // The empty segment a base with a trailing slash leaves: exactly one.
    let below = below.strip_prefix('/').unwrap_or(below);
    let (collection_id, rest) = parse_bare(below)?;
    Some(EventLogKey {
        tenant_id,
        collection_id,
        rest,
    })
}

/// `queue/queue/{collection}[/{rest}]`, for a base that names no tenant.
fn parse_bare(key: &str) -> Option<(&str, &str)> {
    let below = key
        .strip_prefix(EVENT_LOG_DIR)?
        .strip_prefix('/')?
        .strip_prefix(EVENT_LOG_DIR)?
        .strip_prefix('/')?;
    if below.starts_with('/') {
        return None;
    }
    let (collection_id, rest) = below.split_once('/').unwrap_or((below, ""));
    (!collection_id.is_empty()).then_some((collection_id, rest))
}

impl EventLogQueue {
    /// Create new filesystem-based queue
    pub async fn new(
        base_url: String,
        collection_id: String,
        filesystem_factory: Arc<FilesystemFactory>,
    ) -> Result<Self> {
        // Create filesystem for the base URL
        let filesystem = filesystem_factory
            .get_filesystem(&base_url)
            .context("Failed to create filesystem")?;

        // Create transaction coordinator for this collection
        let transaction_coordinator = Arc::new(
            TransactionCoordinator::new(
                filesystem_factory.clone(),
                Some(format!("{}/queue/{}/temp", base_url, collection_id)),
            )
            .await?,
        );

        let queue = Self {
            base_url: base_url.clone(),
            collection_id: collection_id.clone(),
            filesystem,
            transaction_coordinator,
            active_events: Arc::new(RwLock::new(VecDeque::new())),
            file_status: Arc::new(DashMap::new()),
            processed_offsets: Arc::new(DashMap::new()),
            version: 1,
        };

        // Try to recover existing state
        queue.recover().await?;

        Ok(queue)
    }

    /// Get queue state file path
    fn queue_state_path(&self) -> String {
        event_log_state_path(&self.base_url, &self.collection_id)
    }

    /// Get event log directory path
    #[allow(dead_code)]
    fn event_log_dir(&self) -> String {
        event_log_events_dir(&self.base_url, &self.collection_id)
    }

    /// Add event to queue (fire-and-forget for producers)
    pub async fn add_event(&self, event: IndexEvent) {
        // Add to in-memory queue immediately (async)
        self.active_events.write().await.push_back(event.clone());

        // Track file status
        for file_path in &event.file_paths {
            self.file_status.insert(
                file_path.clone(),
                FileIndexingStatus {
                    file_path: file_path.clone(),
                    pending_indexes: self.get_active_indexes(),
                    completed_indexes: Vec::new(),
                    ready_for_compaction: false,
                    timestamp: current_timestamp(),
                },
            );
        }

        // Persist asynchronously (fire-and-forget)
        let queue = self.clone_refs();
        tokio::spawn(async move {
            if let Err(e) = queue.persist_state().await {
                warn!("Failed to persist queue state: {}", e);
                // Not critical - can be recovered from storage scan
            }
        });
    }

    /// Get pending events for processing
    pub async fn get_pending_events(&self) -> Vec<IndexEvent> {
        self.active_events.read().await.iter().cloned().collect()
    }

    /// Mark event as processed by an index
    pub async fn mark_processed(&self, event_id: &str, index_name: &str) {
        // Update processed offset
        if let Some(offset) = self.find_event_offset(event_id).await {
            self.processed_offsets
                .insert(index_name.to_string(), offset);
        }

        // Update file status for all files in the event
        if let Some(event) = self.find_event(event_id).await {
            for file_path in &event.file_paths {
                if let Some(mut status) = self.file_status.get_mut(file_path) {
                    // Move from pending to completed
                    status.pending_indexes.retain(|i| i != index_name);
                    if !status.completed_indexes.contains(&index_name.to_string()) {
                        status.completed_indexes.push(index_name.to_string());
                    }

                    // Check if all indexes are done
                    if status.pending_indexes.is_empty() {
                        status.ready_for_compaction = true;
                        info!("File {} ready for compaction_info", file_path);
                    }
                }
            }
        }

        // Persist state asynchronously
        let queue = self.clone_refs();
        tokio::spawn(async move {
            let _ = queue.persist_state().await;
        });
    }

    /// Acknowledge an event as fully processed by the active consumer.
    ///
    /// The current EventLog pipeline uses a single AXIS consumer that may build
    /// multiple concrete index types for a flush event. Treating acknowledgment as
    /// completion of all pending index work keeps queue state aligned with the
    /// actual background processing model.
    pub async fn acknowledge_event(&self, event_id: &str) {
        let pending_indexes = if let Some(event) = self.find_event(event_id).await {
            let mut pending_indexes = Vec::new();

            for file_path in &event.file_paths {
                if let Some(status) = self.file_status.get(file_path) {
                    for index_name in &status.pending_indexes {
                        if !pending_indexes.contains(index_name) {
                            pending_indexes.push(index_name.clone());
                        }
                    }
                }
            }

            pending_indexes
        } else {
            Vec::new()
        };

        if pending_indexes.is_empty() {
            self.mark_processed(event_id, "axis_consumer").await;
            return;
        }

        for index_name in pending_indexes {
            self.mark_processed(event_id, &index_name).await;
        }
    }

    /// Get file status for a specific file
    pub fn get_file_status(&self, file_path: &str) -> Option<FileIndexingStatus> {
        self.file_status.get(file_path).map(|s| s.clone())
    }

    /// Check if file can be compacted
    pub fn can_compact(&self, file_path: &str) -> bool {
        self.file_status
            .get(file_path)
            .is_none_or(|s| s.ready_for_compaction) // If not tracked, allow compaction
    }

    /// Clean up after compaction
    pub async fn cleanup_compacted_files(&self, deleted_files: Vec<String>) {
        for file in &deleted_files {
            self.file_status.remove(file);
        }

        // Remove events for deleted files
        self.active_events
            .write()
            .await
            .retain(|e| !e.file_paths.iter().any(|f| deleted_files.contains(f)));

        // Persist changes
        let queue = self.clone_refs();
        tokio::spawn(async move {
            let _ = queue.persist_state().await;
        });
    }

    /// Persist queue state to filesystem
    async fn persist_state(&self) -> Result<()> {
        let state = QueueState {
            events: self.active_events.read().await.iter().cloned().collect(),
            file_status: self.file_status.iter().map(|e| e.value().clone()).collect(),
            processed_offsets: self
                .processed_offsets
                .iter()
                .map(|e| (e.key().clone(), *e.value()))
                .collect(),
            version: self.version,
        };

        let json = serde_json::to_vec(&state)?;
        let state_path = self.queue_state_path();

        // In test mode or when transaction coordinator is not available, write directly
        #[cfg(test)]
        {
            // Ensure parent directory exists using filesystem API
            let state_dir = format!("{}/queue/{}", self.base_url, self.collection_id);
            self.filesystem
                .create_dir_all(&state_dir)
                .await
                .map_err(|e| anyhow::anyhow!("Failed to create queue directory: {}", e))?;

            // Now write the actual state file
            self.filesystem
                .write(&state_path, &json, None)
                .await
                .map_err(|e| anyhow::anyhow!("Failed to persist queue state: {}", e))?;
        }

        #[cfg(not(test))]
        {
            // Try transaction coordinator first for cloud-safe writes, fall back to direct write
            let operation_id = proximadb_kernel::uuid::Uuid::new_v4().to_string();
            let tc_result = self
                .transaction_coordinator
                .write_to_staging(&operation_id, "queue_state.json", &json)
                .await;

            if tc_result.is_ok() {
                // Commit the transaction
                self.transaction_coordinator
                    .commit_transaction(&operation_id)
                    .await
                    .context("Failed to commit queue state")?;
            } else {
                // Fallback to direct write for embedded/local mode
                debug!(
                    "Transaction coordinator unavailable, using direct filesystem write for queue state"
                );
                let state_dir = format!("{}/queue/{}", self.base_url, self.collection_id);
                self.filesystem
                    .create_dir_all(&state_dir)
                    .await
                    .map_err(|e| anyhow::anyhow!("Failed to create queue directory: {}", e))?;

                self.filesystem
                    .write(&state_path, &json, None)
                    .await
                    .map_err(|e| anyhow::anyhow!("Failed to persist queue state: {}", e))?;
            }
        }

        debug!("Persisted queue state to {}", state_path);
        Ok(())
    }

    /// Recover queue state from filesystem
    async fn recover(&self) -> Result<()> {
        let state_path = self.queue_state_path();

        // Check if state file exists
        if !self.filesystem.exists(&state_path).await? {
            info!("No existing queue state found, starting fresh");
            return Ok(());
        }

        // Read state file
        let data = self.filesystem.read(&state_path).await?;
        let state: QueueState = serde_json::from_slice(&data)?;

        // Restore in-memory structures
        *self.active_events.write().await = state.events.into_iter().collect();

        for status in state.file_status {
            self.file_status.insert(status.file_path.clone(), status);
        }

        for (index, offset) in state.processed_offsets {
            self.processed_offsets.insert(index, offset);
        }

        info!(
            "Recovered queue state: {} events, {} files tracked",
            self.active_events.read().await.len(),
            self.file_status.len()
        );

        Ok(())
    }

    /// Get list of active indexes from collection config
    fn get_active_indexes(&self) -> Vec<String> {
        // The current EventLog pipeline uses a single AXIS consumer task that
        // owns end-to-end index hydration for a flush event. Model queue
        // readiness in terms of that consumer so persisted state matches the
        // actual work unit being executed.
        vec!["axis_consumer".to_string()]
    }

    /// Find event by ID
    async fn find_event(&self, event_id: &str) -> Option<IndexEvent> {
        self.active_events
            .read()
            .await
            .iter()
            .find(|e| e.event_id == event_id)
            .cloned()
    }

    /// Find event offset by ID
    async fn find_event_offset(&self, event_id: &str) -> Option<usize> {
        self.active_events
            .read()
            .await
            .iter()
            .position(|e| e.event_id == event_id)
    }

    /// Clone references for async tasks
    fn clone_refs(&self) -> EventLogQueue {
        EventLogQueue {
            base_url: self.base_url.clone(),
            collection_id: self.collection_id.clone(),
            filesystem: self.filesystem.clone(),
            transaction_coordinator: self.transaction_coordinator.clone(),
            active_events: self.active_events.clone(),
            file_status: self.file_status.clone(),
            processed_offsets: self.processed_offsets.clone(),
            version: self.version,
        }
    }

    /// Generate smart extraction hints for AXIS
    pub fn get_extraction_hints(&self, event: &IndexEvent, index_type: &str) -> ExtractionMode {
        match (index_type, event.has_fp32, event.has_quantized) {
            // HNSW prefers FP32 for accuracy
            ("hnsw", true, _) => ExtractionMode::Fp32Only,

            // IVF can work with quantized for efficiency
            ("ivf", _, true) => ExtractionMode::QuantizedOnly,

            // PQ benefits from both
            ("pq", true, true) => ExtractionMode::Both,

            // LSH is flexible
            ("lsh", true, false) => ExtractionMode::Fp32Only,
            ("lsh", false, true) => ExtractionMode::QuantizedOnly,

            // Default: use what's available
            (_, true, false) => ExtractionMode::Fp32Only,
            (_, false, true) => ExtractionMode::QuantizedOnly,
            (_, true, true) => ExtractionMode::Auto,
            _ => ExtractionMode::Auto,
        }
    }
}

/// Vector extraction mode for AXIS index building.
#[derive(Debug, Clone)]
pub enum ExtractionMode {
    /// Extract only full-precision f32 vectors.
    Fp32Only,
    /// Extract only quantized (compressed) vectors.
    QuantizedOnly,
    /// Extract both f32 and quantized representations.
    Both,
    /// Automatically choose extraction mode based on index requirements.
    Auto,
}

fn current_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// Helper to create index events
pub struct IndexEventBuilder;

impl IndexEventBuilder {
    /// Create flush event
    pub fn flush_event(
        collection_id: String,
        file_paths: Vec<String>,
        vector_count: usize,
        storage_engine: StorageEngineType,
        has_quantized: bool,
        has_fp32: bool,
    ) -> IndexEvent {
        IndexEvent {
            event_id: proximadb_kernel::uuid::Uuid::new_v4().to_string(),
            collection_id,
            file_paths,
            vector_count,
            storage_engine,
            has_quantized,
            has_fp32,
            timestamp: current_timestamp(),
            operation: OperationType::Flush,
        }
    }

    /// Create compaction event
    pub fn compaction_event(
        collection_id: String,
        output_files: Vec<String>,
        vector_count: usize,
        storage_engine: StorageEngineType,
    ) -> IndexEvent {
        IndexEvent {
            event_id: proximadb_kernel::uuid::Uuid::new_v4().to_string(),
            collection_id,
            file_paths: output_files,
            vector_count,
            storage_engine,
            has_quantized: true, // Compacted files typically have both
            has_fp32: true,
            timestamp: current_timestamp(),
            operation: OperationType::Compaction,
        }
    }
}

/// The event log's layout and its inverse (TD-METERDIR-1 step 12).
#[cfg(test)]
mod event_log_key_tests {
    use super::*;

    #[test]
    fn event_log_paths_round_trip_through_the_inverse() {
        // A collection's base is its storage assignment: a tenant root below
        // the storage location, or the location itself. The key is the full
        // path below the location.
        const LOCATION: &str = "s3://b/data";
        fn key_below(full: &str) -> String {
            full.strip_prefix(LOCATION)
                .unwrap()
                .strip_prefix('/')
                .unwrap()
                .to_string()
        }
        for (tenant_dir, tenant) in [(Some("tenants/acme"), Some("acme")), (None, None)] {
            let base = match tenant_dir {
                Some(dir) => format!("{LOCATION}/{dir}"),
                None => LOCATION.to_string(),
            };
            let queue = event_log_queue_url(&base);
            assert_eq!(queue, format!("{base}/queue"));
            let state = key_below(&event_log_state_path(&queue, "77"));
            let events = key_below(&event_log_events_dir(&queue, "77"));
            let temp = key_below(&format!("{queue}/queue/77/temp/x.tmp"));
            let bare = key_below(&format!("{queue}/queue/77"));
            let tenant_prefix = tenant_dir.map(|dir| format!("{dir}/")).unwrap_or_default();
            for (key, tail) in [
                (state, "/state.json"),
                (events, "/events/"),
                (temp, "/temp/x.tmp"),
                (bare, ""),
            ] {
                assert_eq!(key, format!("{tenant_prefix}queue/queue/77{tail}"));
                let parsed = parse_event_log_key(&key).expect(&key);
                let rest = tail.trim_start_matches('/');
                assert_eq!(
                    (parsed.tenant_id, parsed.collection_id, parsed.rest),
                    (tenant, "77", rest),
                    "{key}"
                );
            }
        }
    }

    /// A base recorded with a trailing slash leaves one empty segment before
    /// the pair. The inverse reads through it, and only through one, so that
    /// a key the builder wrote still names its tenant.
    #[test]
    fn event_log_key_inverse_reads_the_empty_segment_a_slashed_base_leaves() {
        let queue = event_log_queue_url("s3://b/data/tenants/acme/");
        assert_eq!(queue, "s3://b/data/tenants/acme//queue");
        let state = event_log_state_path(&queue, "77");
        assert_eq!(state, "s3://b/data/tenants/acme//queue/queue/77/state.json");
        let parsed = parse_event_log_key(state.strip_prefix("s3://b/data/").unwrap()).unwrap();
        assert_eq!(
            (parsed.tenant_id, parsed.collection_id, parsed.rest),
            (Some("acme"), "77", "state.json")
        );
        // A location recorded with a trailing slash, as a base above it sees
        // the key.
        let state = event_log_state_path(&event_log_queue_url("s3://b/data/"), "77");
        assert_eq!(state, "s3://b/data//queue/queue/77/state.json");
        let parsed = parse_event_log_key("/queue/queue/77/state.json").unwrap();
        assert_eq!(
            (parsed.tenant_id, parsed.collection_id, parsed.rest),
            (None, "77", "state.json")
        );
        for none in [
            "tenants/acme///queue/queue/77/state.json",
            "//queue/queue/77/state.json",
            "tenants/acme//queue/77/state.json",
            "/x/queue/queue/77/state.json",
            "tenants/acme//other/queue/queue/77/state.json",
        ] {
            assert_eq!(parse_event_log_key(none), None, "{none:?}");
        }
    }

    /// The URL is the base as recorded, `/queue` appended: a trailing slash
    /// on the base stays as an empty segment.
    #[test]
    fn event_log_queue_url_takes_the_base_as_recorded() {
        assert_eq!(event_log_queue_url("s3://b/data"), "s3://b/data/queue");
        assert_eq!(event_log_queue_url("s3://b/data/"), "s3://b/data//queue");
        assert_eq!(event_log_queue_url("/srv/data"), "/srv/data/queue");
    }

    #[test]
    fn event_log_key_inverse_refuses_near_misses() {
        for none in [
            "",
            // A base recorded with a trailing slash: an empty segment.
            "queue//queue/77/state.json",
            "tenants/acme/queue/77/state.json",
            "tenants/acme/queue/queue//state.json",
            "tenants/acme/other/queue/77/state.json",
            "tenants//queue/queue/77/state.json",
            "queue/77/state.json",
            "queue/queue//state.json",
            "queuex/queue/77/state.json",
            "data/queue/queue/77/state.json",
        ] {
            assert_eq!(parse_event_log_key(none), None, "{none:?}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    async fn create_test_queue() -> (EventLogQueue, TempDir) {
        let temp_dir = TempDir::new().unwrap();
        let base_url = format!("file://{}", temp_dir.path().display());

        let mut config = crate::storage::persistence::filesystem::FilesystemConfig::default();
        config.default_fs = Some(base_url.clone());

        let filesystem_factory = Arc::new(FilesystemFactory::create(config).await.unwrap());

        let queue = EventLogQueue::new(base_url, "test_collection".to_string(), filesystem_factory)
            .await
            .unwrap();

        (queue, temp_dir)
    }

    #[tokio::test]
    async fn test_add_and_retrieve_events() {
        let (queue, _dir) = create_test_queue().await;

        // Add flush event
        let event = IndexEventBuilder::flush_event(
            "test_collection".to_string(),
            vec!["file1.sstable".to_string(), "file2.sstable".to_string()],
            1000,
            StorageEngineType::SST,
            false,
            true,
        );

        queue.add_event(event.clone()).await;

        // Retrieve events
        let events = queue.get_pending_events().await;
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].event_id, event.event_id);
        assert_eq!(events[0].vector_count, 1000);
    }

    #[tokio::test]
    async fn test_mark_processed_and_compaction_ready() {
        let (queue, _dir) = create_test_queue().await;

        // Add event
        let event = IndexEventBuilder::flush_event(
            "test_collection".to_string(),
            vec!["file1.sstable".to_string()],
            500,
            StorageEngineType::SST,
            true,
            true,
        );

        queue.add_event(event.clone()).await;

        // Initially not ready for compaction
        assert!(!queue.can_compact("file1.sstable"));

        queue.mark_processed(&event.event_id, "axis_consumer").await;
        assert!(queue.can_compact("file1.sstable"));
    }

    #[tokio::test]
    async fn test_cleanup_after_compaction() {
        let (queue, _dir) = create_test_queue().await;

        // Add multiple events
        let event1 = IndexEventBuilder::flush_event(
            "test_collection".to_string(),
            vec!["file1.sstable".to_string()],
            100,
            StorageEngineType::SST,
            false,
            true,
        );

        let event2 = IndexEventBuilder::flush_event(
            "test_collection".to_string(),
            vec!["file2.sstable".to_string()],
            200,
            StorageEngineType::SST,
            false,
            true,
        );

        queue.add_event(event1).await;
        queue.add_event(event2).await;

        assert_eq!(queue.get_pending_events().await.len(), 2);

        // Clean up file1 after compaction
        queue
            .cleanup_compacted_files(vec!["file1.sstable".to_string()])
            .await;

        // Should have only event2 remaining
        let events = queue.get_pending_events().await;
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].file_paths[0], "file2.sstable");
    }

    #[tokio::test]
    async fn test_persistence_and_recovery() {
        let temp_dir = TempDir::new().unwrap();
        let base_url = format!("file://{}", temp_dir.path().display());

        let mut config = crate::storage::persistence::filesystem::FilesystemConfig::default();
        config.default_fs = Some(base_url.clone());

        let filesystem_factory = Arc::new(FilesystemFactory::create(config.clone()).await.unwrap());

        // Create queue and add events
        {
            let queue = EventLogQueue::new(
                base_url.clone(),
                "test_collection".to_string(),
                filesystem_factory.clone(),
            )
            .await
            .unwrap();

            let event = IndexEventBuilder::flush_event(
                "test_collection".to_string(),
                vec!["file1.sstable".to_string()],
                1000,
                StorageEngineType::SST,
                true,
                false,
            );

            queue.add_event(event.clone()).await;
            queue.mark_processed(&event.event_id, "axis_consumer").await;

            // Force persist
            queue.persist_state().await.unwrap();
        }

        // Create new queue and verify recovery
        {
            let queue =
                EventLogQueue::new(base_url, "test_collection".to_string(), filesystem_factory)
                    .await
                    .unwrap();

            let events = queue.get_pending_events().await;
            assert_eq!(events.len(), 1);
            assert_eq!(events[0].vector_count, 1000);

            // Check processed offset was recovered
            assert!(queue.processed_offsets.contains_key("axis_consumer"));
        }
    }

    #[tokio::test]
    async fn test_acknowledge_event_marks_all_pending_indexes_complete() {
        let (queue, _dir) = create_test_queue().await;

        let event = IndexEventBuilder::flush_event(
            "test_collection".to_string(),
            vec!["file1.sstable".to_string()],
            1000,
            StorageEngineType::SST,
            true,
            true,
        );

        queue.add_event(event.clone()).await;
        assert!(!queue.can_compact("file1.sstable"));

        queue.acknowledge_event(&event.event_id).await;

        let status = queue.get_file_status("file1.sstable").unwrap();
        assert!(status.pending_indexes.is_empty());
        assert!(
            status
                .completed_indexes
                .contains(&"axis_consumer".to_string())
        );
        assert!(queue.can_compact("file1.sstable"));
    }

    #[tokio::test]
    async fn test_extraction_hints() {
        let (queue, _dir) = create_test_queue().await;

        // Test different scenarios
        let event_fp32 = IndexEventBuilder::flush_event(
            "test".to_string(),
            vec!["file.sstable".to_string()],
            100,
            StorageEngineType::SST,
            false,
            true,
        );

        let event_quantized = IndexEventBuilder::flush_event(
            "test".to_string(),
            vec!["file.sstable".to_string()],
            100,
            StorageEngineType::SST,
            true,
            false,
        );

        let event_both = IndexEventBuilder::flush_event(
            "test".to_string(),
            vec!["file.sstable".to_string()],
            100,
            StorageEngineType::SST,
            true,
            true,
        );

        // HNSW prefers FP32
        assert!(matches!(
            queue.get_extraction_hints(&event_fp32, "hnsw"),
            ExtractionMode::Fp32Only
        ));

        // IVF prefers quantized when available
        assert!(matches!(
            queue.get_extraction_hints(&event_quantized, "ivf"),
            ExtractionMode::QuantizedOnly
        ));

        // PQ uses both when available
        assert!(matches!(
            queue.get_extraction_hints(&event_both, "pq"),
            ExtractionMode::Both
        ));
    }
}
