/*
 * Copyright 2025 Vijaykumar Singh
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

//! # Unified WAL Operations
//!
//! Extends the WAL system to handle both vector and graph operations,
//! enabling atomic hybrid transactions across both data types.

use super::unreadable_wal::UNREADABLE_WAL_PAGE;
use crate::proto::proximadb_v1::{DocumentUpdate, LogEntry, MetricSample};
use crate::storage::document::DocumentRecord;
use crate::storage::memtable::implementations::graph_memtable::GraphOperation;
use crate::storage::persistence::filesystem::{
    DirEntry, FileSystem, FilesystemConfig, FilesystemFactory,
};
use anyhow::Context;
use proximadb_graph_model::{GraphWalEntry, GraphWalRecord};
use proximadb_io_trace::io_trace::{
    current_handle, instrument_operator, instrument_with_stable_tenant,
};
use proximadb_records::ProximaRecord;
use proximadb_storage_ports::{
    CanonicalWalReaderPort, FilesystemPort, GraphWalFactory, GraphWalPort, GraphWalReaderPort,
    LogTurn,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
#[cfg(test)]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use tokio::sync::watch;

/// Unified WAL operation supporting vector, graph, document, and observability operations
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum UnifiedWALOperation {
    /// Vector operation (existing)
    VectorOp(VectorOperation),

    /// Graph operation
    GraphOp(GraphOperation),

    /// Document operation
    DocumentOp(DocumentOperation),

    /// Observability operation (logs, metrics, traces)
    ObservabilityOp(ObservabilityOperation),

    /// Hybrid operation combining vector and graph operations
    HybridOp {
        vector_ops: Vec<VectorOperation>,
        graph_ops: Vec<GraphOperation>,
        /// Ensures atomicity across both operation types
        transaction_id: String,
    },

    /// Batch operation for performance
    BatchOp {
        operations: Vec<UnifiedWALOperation>,
        /// Optional batch identifier
        batch_id: Option<String>,
    },

    /// Time-series operation
    TimeSeriesOp(TimeSeriesOperation),

    /// Checkpoint operation for recovery
    Checkpoint {
        sequence_number: u64,
        timestamp_ms: u64,
        /// Collections/graphs/document-collections/observability namespaces included in checkpoint
        collections: Vec<String>,
        graphs: Vec<String>,
        document_collections: Vec<String>,
        observability_namespaces: Vec<String>,
    },

    /// TD-066 (c) Part 2: a non-data *marker* frame correlating the engine WAL
    /// with the canonical WAL's checkpoint LSN. Written once by `flush_wal`
    /// right after the canonical `Checkpoint` is emitted. Replay uses the
    /// latest marker whose LSN ≤ the recovered canonical checkpoint LSN as the
    /// truncation point (frames at/before it are already covered by the durable
    /// canonical snapshot). Appended LAST so existing variants keep their
    /// bincode discriminants — old segments decode unchanged (mixed-read-safe);
    /// emission is feature-gated default-OFF, so old binaries never read these
    /// frames until the fleet is upgraded.
    GraphMarker(MarkerKind),
}

/// Non-data marker kinds carried in [`UnifiedWALOperation::GraphMarker`].
///
/// Definition moved to the `proximadb-graph-model` foundation leaf (named by
/// the `GraphWalPort` contract + the ORION graph engine); re-exported here so
/// existing `crate::storage::persistence::write_ahead_log::...::MarkerKind`
/// references resolve unchanged.
pub use proximadb_graph_model::MarkerKind;

/// TD-066 (c) Part 2 feature gate (default OFF per the storage-format-migration
/// mandate). When enabled, `flush_wal` emits `CanonicalEmission` marker frames
/// and `replay_wal` truncates engine-WAL replay at the recovered canonical
/// checkpoint LSN. When disabled (default), recovery behavior is unchanged
/// (full replay) and no marker frames are written — old binaries/fleets are
/// unaffected. Flip fleet-wide after baking.
pub fn canonical_replay_scope_enabled() -> bool {
    std::env::var("PROXIMADB_GRAPH_CANONICAL_REPLAY_SCOPE").as_deref() == Ok("1")
}

/// Graph WAL segment size in bytes (`PROXIMADB_GRAPH_WAL_SEGMENT_MB`, default
/// 64, clamped to [1, 64]). Truncation-through-checkpoint deletes only whole
/// segments strictly below the marker's segment, so a WAL smaller than one
/// segment can never be reclaimed — embedded profiles set this to 8 so a
/// modest graph WAL spans several segments and checkpointing reclaims the
/// bulk. Server default is unchanged (64 = the previous hardcoded value).
pub fn graph_wal_segment_size_bytes() -> usize {
    const DEFAULT_MB: usize = 64;
    let mb = std::env::var("PROXIMADB_GRAPH_WAL_SEGMENT_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(DEFAULT_MB)
        .clamp(1, DEFAULT_MB);
    mb * 1024 * 1024
}

/// TD-066 (c) Part 2 — canonical-store recovery re-population (default OFF).
/// Graph recovery replays the engine WAL into the in-memory engine only; the
/// canonical/cold record store (a write-time projection, and a *buffered* one for
/// `ColdGraphSegmentStore`) is NOT rebuilt — an unflushed buffer is lost on crash.
/// When enabled, recovery re-drives every recovered node/edge through the
/// canonical store (idempotent upsert) so the cold store is rebuilt from the
/// authoritative recovered state — closing the data-loss path that blocks wiring
/// `ColdGraphSegmentStore` to production. Aligns graph durability to ADR-020
/// (canonical store rebuildable from recovery). Flip fleet-wide after baking.
pub fn canonical_recovery_repopulate_enabled() -> bool {
    std::env::var("PROXIMADB_GRAPH_CANONICAL_RECOVERY").as_deref() == Ok("1")
}

/// Parse the segment index out of a `wal_{:08}.log` segment filename. Accepts
/// either a bare filename or a full path (takes the last path component).
/// Returns `None` for anything that isn't a WAL segment file.
///
/// TD-066 (d): segment discovery (writer resume, reader replay, and LSN-bounded
/// truncation) keys off this so the three paths agree on which files are
/// segments and what their indices are — the basis for surviving a
/// non-contiguous (post-truncation) segment layout.
pub fn parse_wal_segment_index(name: &str) -> Option<u32> {
    let file = name.rsplit('/').next()?;
    file.strip_prefix("wal_")?
        .strip_suffix(".log")?
        .parse::<u32>()
        .ok()
}

/// The entries of a directory of the log. No directory is no entry; a listing that fails
/// is an error, because a log taken for empty is not replayed, and written over.
pub(super) async fn list_or_empty(fs: &dyn FileSystem, url: &str) -> anyhow::Result<Vec<DirEntry>> {
    match fs.list(url).await {
        Ok(entries) => Ok(entries),
        Err(error) if error.is_not_found() => Ok(Vec::new()),
        Err(error) => Err(error).with_context(|| {
            format!("cannot list the WAL directory {url} (what to do: {UNREADABLE_WAL_PAGE})")
        }),
    }
}

/// The URL of the folder of a log whose base may be a plain path.
fn folder_url(base_path: &str) -> String {
    if base_path.contains("://") {
        base_path.to_string()
    } else {
        format!("file://{}", base_path)
    }
}

/// [`segment_indexes`] of the log stored at `base_path`.
async fn segment_indexes_of(
    filesystem: &FilesystemFactory,
    base_path: &str,
) -> anyhow::Result<Vec<u32>> {
    let base_url = folder_url(base_path);
    let fs = filesystem.get_filesystem(&base_url)?;
    segment_indexes(&*fs, &base_url).await
}

/// The indexes of the segments in the log's folder, from the lowest.
async fn segment_indexes(fs: &dyn FileSystem, base_url: &str) -> anyhow::Result<Vec<u32>> {
    let mut indices = Vec::new();
    for file_info in list_or_empty(fs, base_url).await? {
        if let Some(idx) = parse_wal_segment_index(&file_info.name) {
            indices.push(idx);
        }
    }
    indices.sort_unstable();
    Ok(indices)
}

/// Name of one WAL segment below a `UnifiedWALWriter` base: `wal_{index:08}.log`.
/// The one composer of that name; [`parse_wal_segment_index`] is its inverse.
/// A segment holds the records of every collection or tenant the writer serves,
/// so the name never says whose bytes it holds (TD-METERDIR-1 step 12).
pub fn wal_segment_name(index: u32) -> String {
    format!("wal_{index:08}.log")
}

/// Time-series operations for WAL
//
// `InsertRecord` carries a full ProximaRecord; the other variants are
// small. Boxing would force every write-path caller to allocate even
// when buffered in batch Vecs (where the per-variant size is
// amortised). WAL ops are serialised on the durable path — heap
// layout is dominated by the record payload, not the enum tag.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TimeSeriesOperation {
    /// Insert a time-series record into a partition
    InsertRecord {
        collection_id: String,
        /// Timestamp in milliseconds since Unix epoch
        timestamp_ms: i64,
        record: ProximaRecord,
    },
    /// Insert an OHLC bar
    InsertOHLC {
        collection_id: String,
        symbol: String,
        /// Timestamp in milliseconds since Unix epoch
        timestamp_ms: i64,
        open: f64,
        high: f64,
        low: f64,
        close: f64,
        volume: i64,
    },
    /// Create a new time partition
    CreatePartition {
        collection_id: String,
        /// Partition start timestamp in milliseconds since Unix epoch
        partition_key_ms: i64,
    },
    /// Drop a time partition
    DropPartition {
        collection_id: String,
        /// Partition start timestamp in milliseconds since Unix epoch
        partition_key_ms: i64,
    },
}

/// Document operations for WAL
//
// `InsertDocument` carries a full DocumentRecord; smaller variants
// describe drops/edits/projections. Boxing every variant would force
// per-call heap allocation on the hot write path. WAL ops are framed
// for durable serialisation — the document payload itself dominates
// the byte budget.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum DocumentOperation {
    /// Insert or update a document
    InsertDocument {
        collection_id: String,
        document: DocumentRecord,
    },
    /// Insert or update a document as canonical durable record state.
    ///
    /// This is the Phase 2 document rebase WAL shape from
    /// `docs/12-design/RELATIONAL_DOCUMENT_GRAPH_CONVERGENCE_2026_05_14.adoc`.
    /// The document facade may still rebuild legacy `DocumentRecord`
    /// projections during recovery, but durable intent is expressed as a
    /// `ProximaRecord`.
    UpsertCanonicalDocumentRecord {
        collection_id: String,
        record: ProximaRecord,
    },
    /// Update a document with patch operations
    UpdateDocument {
        collection_id: String,
        document_id: String,
        updates: Vec<DocumentUpdate>,
        new_version: u64,
    },
    /// Delete a document
    DeleteDocument {
        collection_id: String,
        document_id: String,
    },
    /// Delete a document by canonical record identity.
    DeleteCanonicalDocumentRecord {
        collection_id: String,
        document_id: String,
        record_oid: String,
    },
    /// Batch insert documents
    BatchDocuments {
        collection_id: String,
        documents: Vec<DocumentRecord>,
    },
    /// Create document collection
    CreateCollection {
        collection_id: String,
        config_json: String, // Serialized DocumentCollectionConfig
    },
    /// Delete document collection
    DeleteCollection { collection_id: String },
}

impl ObservabilityOperation {
    /// The namespace a write of the log goes to: `None` for the making and the deleting of one.
    pub fn written_namespace(&self) -> Option<&str> {
        match self {
            Self::WriteLog { namespace, .. }
            | Self::WriteLogs { namespace, .. }
            | Self::WriteMetric { namespace, .. }
            | Self::WriteMetrics { namespace, .. }
            | Self::WriteSpan { namespace, .. } => Some(namespace.as_str()),
            _ => None,
        }
    }
}

/// Observability operations for WAL
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ObservabilityOperation {
    /// Write a log entry
    WriteLog { namespace: String, log: LogEntry },
    /// Write a batch of logs
    WriteLogs {
        namespace: String,
        logs: Vec<LogEntry>,
    },
    /// Write a metric sample
    WriteMetric {
        namespace: String,
        metric: MetricSample,
    },
    /// Write a batch of metrics
    WriteMetrics {
        namespace: String,
        metrics: Vec<MetricSample>,
    },
    /// Write a trace span (serialized as JSON for flexibility)
    WriteSpan {
        namespace: String,
        span_json: String,
    },
    /// Create observability namespace
    CreateNamespace {
        namespace: String,
        config_json: String,
    },
    /// Delete observability namespace
    DeleteNamespace { namespace: String },
}

/// Vector operations (existing functionality)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum VectorOperation {
    AddVector {
        collection_id: String,
        record: ProximaRecord,
    },
    UpdateVector {
        collection_id: String,
        record: ProximaRecord,
    },
    DeleteVector {
        collection_id: String,
        vector_id: String,
    },
    BatchVectors {
        collection_id: String,
        records: Vec<ProximaRecord>,
    },
}

/// WAL entry with metadata
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnifiedWALEntry {
    /// Unique sequence number
    pub sequence_number: u64,

    /// Operation to apply
    pub operation: UnifiedWALOperation,

    /// Timestamp of the operation (milliseconds since Unix epoch)
    pub timestamp_ms: u64,

    /// CRC32 checksum for integrity
    pub checksum: u32,

    /// Optional metadata
    pub metadata: Option<WALEntryMetadata>,
}

/// Metadata for WAL entries
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WALEntryMetadata {
    /// Client identifier
    pub client_id: Option<String>,

    /// Request ID for tracing
    pub request_id: Option<String>,

    /// Whether this operation requires fsync
    pub requires_fsync: bool,

    /// Priority for recovery ordering
    pub priority: i32,
}

impl UnifiedWALEntry {
    /// Create a new WAL entry
    pub fn new(sequence_number: u64, operation: UnifiedWALOperation) -> Self {
        let timestamp_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_millis() as u64)
            .unwrap_or(0);
        let checksum = Self::calculate_checksum(&operation);

        Self {
            sequence_number,
            operation,
            timestamp_ms,
            checksum,
            metadata: None,
        }
    }

    /// Calculate a stable operation checksum.
    fn calculate_checksum(operation: &UnifiedWALOperation) -> u32 {
        let serialized = Self::canonical_operation_bytes(operation)
            .or_else(|| bincode::serialize(operation).ok())
            .unwrap_or_default();
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        use std::hash::{Hash, Hasher};
        serialized.hash(&mut hasher);
        hasher.finish() as u32
    }

    fn canonical_operation_bytes(operation: &UnifiedWALOperation) -> Option<Vec<u8>> {
        let value = serde_json::to_value(operation).ok()?;
        let canonical = Self::canonical_json_value(value);
        serde_json::to_vec(&canonical).ok()
    }

    fn canonical_json_value(value: serde_json::Value) -> serde_json::Value {
        match value {
            serde_json::Value::Array(items) => serde_json::Value::Array(
                items.into_iter().map(Self::canonical_json_value).collect(),
            ),
            serde_json::Value::Object(map) => {
                let mut entries = map.into_iter().collect::<Vec<_>>();
                entries.sort_by(|left, right| left.0.cmp(&right.0));

                let mut canonical = serde_json::Map::new();
                for (key, value) in entries {
                    canonical.insert(key, Self::canonical_json_value(value));
                }
                serde_json::Value::Object(canonical)
            }
            scalar => scalar,
        }
    }

    /// The entry that these bytes are, if they are a whole one.
    fn read(frame: &[u8]) -> Option<Self> {
        let entry: Self = bincode::deserialize(frame).ok()?;
        entry.verify_checksum().then_some(entry)
    }

    /// Verify checksum integrity
    pub fn verify_checksum(&self) -> bool {
        let calculated = Self::calculate_checksum(&self.operation);
        calculated == self.checksum
    }

    /// Check if this is a graph operation
    pub fn is_graph_operation(&self) -> bool {
        matches!(
            &self.operation,
            UnifiedWALOperation::GraphOp(_) | UnifiedWALOperation::HybridOp { .. }
        )
    }

    /// Check if this is a vector operation
    pub fn is_vector_operation(&self) -> bool {
        matches!(
            &self.operation,
            UnifiedWALOperation::VectorOp(_) | UnifiedWALOperation::HybridOp { .. }
        )
    }

    /// Check if this is a document operation
    pub fn is_document_operation(&self) -> bool {
        matches!(&self.operation, UnifiedWALOperation::DocumentOp(_))
    }

    /// Check if this is an observability operation
    pub fn is_observability_operation(&self) -> bool {
        matches!(&self.operation, UnifiedWALOperation::ObservabilityOp(_))
    }

    /// Check if this is a time-series operation
    pub fn is_timeseries_operation(&self) -> bool {
        matches!(&self.operation, UnifiedWALOperation::TimeSeriesOp(_))
    }
}

fn starts_with_an_entry(bytes: &[u8]) -> bool {
    let Some((length, frame)) = bytes.split_first_chunk::<4>() else {
        return false;
    };
    let frame = frame.get(..u32::from_le_bytes(*length) as usize);
    frame.is_some_and(|frame| !frame.is_empty() && UnifiedWALEntry::read(frame).is_some())
}

/// Writer and recovery must accept exactly the same serialized frame sizes.
/// Otherwise replay stops before later, independently committed operations.
const MAX_FRAME_BYTES: usize = 10 * 1024 * 1024;

/// Largest segment on an object store. An object store cannot append, so each write uploads
/// the whole current segment: with segments of `cap` bytes and writes of `f` bytes that is
/// about `cap² / 2f` bytes for each segment. A smaller cap means less to upload and more
/// objects to read at a start.
pub(crate) const OBJECT_STORE_SEGMENT_BYTES: usize = 1024 * 1024;

/// The frames of `operations` in the format of the log, numbered from `first`. Nothing is
/// written here, so a request that cannot be written fails before any of it is.
fn frames_of(first: u64, operations: Vec<UnifiedWALOperation>) -> anyhow::Result<Vec<u8>> {
    let mut frames = Vec::new();
    for (offset, operation) in operations.into_iter().enumerate() {
        let entry = UnifiedWALEntry::new(first + offset as u64, operation);
        let serialized = bincode::serialize(&entry)?;
        let size = serialized.len();
        anyhow::ensure!(
            (1..=MAX_FRAME_BYTES).contains(&size),
            "serialized WAL frame of {size} bytes exceeds replay limit of {MAX_FRAME_BYTES} bytes"
        );
        frames.extend_from_slice(&(size as u32).to_le_bytes());
        frames.extend_from_slice(&serialized);
    }
    Ok(frames)
}

/// The log of graphs, documents, time series, and logs and metrics, for one writer at a time.
///
/// It holds nothing back: an operation is on the disk, or in the object store, when
/// [`Self::append_durable`] returns, whatever the `sync_mode` of the vector log is. So there
/// is nothing to flush at the end of a request or when the server stops.
///
/// A store gives its writers a [`SharedWalWriter`] over this, not this itself: alone, every
/// writer flushes alone.
pub struct UnifiedWALWriter {
    /// Base path for WAL files
    base_path: String,

    /// The sequence number of the next operation. A failed write uses up its numbers: its
    /// bytes may be on the disk.
    sequence_number: u64,

    /// Filesystem factory for file operations
    filesystem: Arc<FilesystemFactory>,

    /// Current segment path
    current_segment_path: Option<String>,

    /// Bytes of the current segment that are durable.
    segment_len: usize,

    /// Object store only: the contents of the current segment.
    segment_image: Vec<u8>,

    /// Maximum size per WAL segment
    max_segment_size: usize,

    /// Segment counter
    segment_counter: u32,
}

impl UnifiedWALWriter {
    /// Create a new unified WAL writer
    pub async fn new(base_path: String) -> anyhow::Result<Self> {
        // Create filesystem factory with default config
        let filesystem = Arc::new(
            FilesystemFactory::create(FilesystemConfig::default())
                .await
                .map_err(|e| anyhow::anyhow!("Failed to create filesystem: {}", e))?,
        );
        Self::new_with_filesystem(base_path, filesystem).await
    }

    /// A writer over an existing filesystem factory (one whose backends a
    /// caller chose, e.g. a test object store).
    pub async fn new_with_filesystem(
        base_path: String,
        filesystem: Arc<FilesystemFactory>,
    ) -> anyhow::Result<Self> {
        // Ensure base directory exists. If caller passed a URL, don't prefix again.
        let base_url = if base_path.contains("://") {
            base_path.clone()
        } else {
            format!("file://{}", base_path)
        };
        let fs = filesystem.get_filesystem(&base_url)?;
        fs.create_dir_all(&base_url).await?;

        // Discover existing WAL files to resume from max sequence number and
        // the highest existing segment index.
        let mut next_seq: u64 = 0;
        let mut segment_count: u64 = 0;
        // TD-066 (d): track the HIGHEST existing segment index, not just the
        // count. After an LSN-bounded prefix truncation the surviving segments
        // are non-contiguous (e.g. [3, 4]); resuming from `count` (= 2) would
        // make the next rotation reopen and clobber a kept segment. `max + 1`
        // is collision-free for both the contiguous and post-truncation layouts.
        let mut max_segment_index: Option<u32> = None;
        for file_info in &list_or_empty(&*fs, &base_url).await? {
            if let Some(name) = file_info.name.split('/').next_back()
                && name.starts_with("wal_")
            {
                segment_count += 1;
                // Resume the segment index from the `wal_{:08}.log` layout
                // actually written by `open_new_segment`.
                if let Some(idx) = parse_wal_segment_index(name) {
                    max_segment_index = Some(max_segment_index.map_or(idx, |cur| cur.max(idx)));
                }
                // Legacy `wal_YYYYMMDD_HHMMSS_{min_seq}_{max_seq}_{uuid}`
                // layout: extract max sequence (field 3, 0-indexed).
                let parts: Vec<&str> = name.split('_').collect();
                if parts.len() >= 4
                    && let Ok(seq) = parts[3].parse::<u64>()
                {
                    next_seq = next_seq.max(seq.saturating_add(1));
                }
            }
        }

        // The current `wal_{segment}.log` filename carries no sequence range.
        // Recover the allocator from frame contents; otherwise every reopen
        // restarts at zero and duplicates sequence numbers within one WAL.
        if max_segment_index.is_some() {
            let reader =
                UnifiedWALReader::new_with_filesystem(base_url.clone(), filesystem.clone());
            if let Some(last_seq) = reader
                .read_all()
                .await?
                .into_iter()
                .map(|entry| entry.sequence_number)
                .max()
            {
                next_seq = next_seq.max(last_seq.saturating_add(1));
            }
        }

        // Next segment to open: one past the highest existing index (0 when fresh).
        let segment_counter = max_segment_index.map_or(0, |idx| idx + 1);

        if segment_count > 0 {
            tracing::info!(
                "WAL recovery: found {} segments (next index {}), resuming from sequence {}",
                segment_count,
                segment_counter,
                next_seq
            );
        } else {
            tracing::debug!("WAL writer initialized fresh for path: {}", base_path);
        }

        // On an object store, see `OBJECT_STORE_SEGMENT_BYTES`.
        let mut max_segment_size = graph_wal_segment_size_bytes();
        if !base_url.starts_with("file://") {
            max_segment_size = max_segment_size.min(OBJECT_STORE_SEGMENT_BYTES);
        }

        Ok(Self {
            // Store the SCHEME-QUALIFIED url, never the bare path: every
            // segment path is joined from this, and no site below may
            // re-prepend `file://` — on an object-store base that yields
            // invalid `file://s3://…` URLs (TD-OBJSTORE-1, #960).
            base_path: base_url,
            sequence_number: next_seq,
            filesystem,
            current_segment_path: None,
            segment_len: 0,
            segment_image: Vec::new(),
            max_segment_size,
            segment_counter,
        })
    }

    /// The segment size cap in bytes.
    pub fn max_segment_size(&self) -> usize {
        self.max_segment_size
    }

    /// Append one operation; its sequence number. See [`Self::append_all_durable`].
    pub async fn append_durable(&mut self, operation: UnifiedWALOperation) -> anyhow::Result<u64> {
        self.append_all_durable(vec![operation]).await
    }

    /// Append the operations of one request with one flush, and return when they are durable.
    /// Gives the sequence number of the first; the others follow it.
    ///
    /// They are in one segment, also when that makes it larger than the cap.
    ///
    /// After an error no later call writes them. But the failed write may have left a part of
    /// them, or all when only its answer or the fsync failed, so a later start may find some:
    /// an error says that the outcome is not known.
    pub async fn append_all_durable(
        &mut self,
        operations: Vec<UnifiedWALOperation>,
    ) -> anyhow::Result<u64> {
        let first = self.sequence_number;
        let count = operations.len();
        let frames = frames_of(first, operations)?;
        if frames.is_empty() {
            return Ok(first);
        }
        self.sequence_number = first + count as u64;
        self.write_batch(&frames).await?;
        Ok(first)
    }

    /// Whether a write of `bytes` does not fit behind the current segment and goes into a new
    /// one. Nothing is behind a segment that has just been opened, so a first request is
    /// written whole however large it is.
    fn starts_new_segment(&self, bytes: usize) -> bool {
        self.segment_len > 0 && self.segment_len + bytes > self.max_segment_size
    }

    /// What is in the segment that a write of `bytes` goes into: nothing when the write does not
    /// fit behind the current segment and opens the next one.
    fn bytes_behind(&self, bytes: usize) -> usize {
        if self.starts_new_segment(bytes) {
            0
        } else {
            self.segment_len
        }
    }

    /// Write `frames` behind the current segment, or alone in a new one when they do not fit
    /// behind it. One flush: on a disk an append and an fsync, on an object store one PUT.
    async fn write_batch(&mut self, frames: &[u8]) -> anyhow::Result<()> {
        if self.starts_new_segment(frames.len()) {
            self.leave_segment();
        }
        self.write_frames(frames).await
    }

    /// The next write goes into a new segment.
    fn leave_segment(&mut self) {
        if self.current_segment_path.take().is_some() {
            self.segment_counter += 1;
        }
        self.segment_len = 0;
        self.segment_image.clear();
    }

    /// Write `frames` behind the current segment.
    ///
    /// A write that fails, or whose caller goes away, may leave a part of `frames`, and on an
    /// object store it may still arrive later. So the writer has left the segment until the
    /// write has succeeded: nothing follows a cut-off entry, and no late object replaces a
    /// newer one.
    async fn write_frames(&mut self, frames: &[u8]) -> anyhow::Result<()> {
        let url = match self.current_segment_path.clone() {
            Some(url) => url,
            None => self.open_new_segment().await?,
        };
        let fs = self.filesystem.get_filesystem(&url)?;
        let (segment, len) = (self.segment_counter, self.segment_len);
        let mut image = std::mem::take(&mut self.segment_image);
        self.leave_segment();

        if self.base_path.starts_with("file://") {
            // `append` fsyncs the file; `open_new_segment` did so for its directory entry.
            fs.append(&url, frames).await?;
        } else {
            // Object store (s3://, adls://, …): block/immutable blobs reject append, so the
            // object is replaced by one with the new frames behind the old. The byte layout
            // is that of a local segment (TD-OBJSTORE-1, #960).
            image.extend_from_slice(frames);
            let options = crate::storage::persistence::filesystem::FileOptions {
                create_dirs: true,
                overwrite: true,
                ..Default::default()
            };
            fs.write(&url, &image, Some(options)).await?;
        }

        self.segment_counter = segment;
        self.current_segment_path = Some(url);
        self.segment_len = len + frames.len();
        self.segment_image = image;
        Ok(())
    }

    /// Create the file of the current segment; its url.
    async fn open_new_segment(&mut self) -> anyhow::Result<String> {
        // base_path is scheme-qualified (normalized in `new`).
        let url = format!(
            "{}/{}",
            self.base_path,
            wal_segment_name(self.segment_counter)
        );
        let fs = self.filesystem.get_filesystem(&url)?;
        if !fs.exists(&url).await? {
            fs.write(&url, &[], None).await?;
        }
        self.current_segment_path = Some(url.clone());
        Ok(url)
    }

    /// TD-066 (d): reclaim WAL segments fully covered by a durable canonical
    /// snapshot. Deletes every whole segment whose frames all precede the
    /// `CanonicalEmission(lsn)` marker; KEEPS the marker's own segment and all
    /// later segments (they carry the marker that `replay_wal` searches for plus
    /// every post-checkpoint frame). Returns the number of segments reclaimed.
    ///
    /// Crash-safe by construction:
    ///  * Callers MUST invoke this only AFTER the snapshot at `lsn` is durable
    ///    (see `GraphOperationsService::flush_wal`), so every deleted frame is
    ///    already covered by a durable snapshot — a crash after this point still
    ///    recovers `snapshot + surviving post-marker frames`.
    ///  * Segments are deleted LOWEST-index first, so a crash mid-truncation
    ///    always leaves a contiguous suffix `[k..=N]` with the marker segment
    ///    intact — recovery still finds the marker and replays only post-marker
    ///    frames. Each segment is one file and `delete` is atomic, so there is
    ///    no torn-segment state.
    ///
    /// No-op (returns 0) when the marker for `lsn` isn't found, so a stale or
    /// not-yet-written checkpoint can never delete live frames.
    pub async fn truncate_through_canonical_marker(&mut self, lsn: u64) -> anyhow::Result<u64> {
        let base_url = folder_url(&self.base_path);
        let fs = self.filesystem.get_filesystem(&base_url)?;
        let indices = segment_indexes(&*fs, &base_url).await?;

        // Find the segment that contains `CanonicalEmission(lsn)`. There is at
        // most one such marker (one per checkpoint), so any scan order is
        // correct; ascending keeps it simple and the lower segments are read
        // exactly once before they are deleted.
        let reader =
            UnifiedWALReader::new_with_filesystem(base_url.clone(), self.filesystem.clone());
        let mut marker_segment: Option<u32> = None;
        // The unreadable end of a segment may be damage: such a segment is kept.
        let mut kept = Vec::new();
        for &seg in &indices {
            let (entries, whole) = reader.scan_segment(seg).await?;
            if !whole {
                kept.push(seg);
            }
            let has_marker = entries.iter().any(|entry| {
                matches!(
                    &entry.operation,
                    UnifiedWALOperation::GraphMarker(MarkerKind::CanonicalEmission(marker_lsn))
                        if *marker_lsn == lsn
                )
            });
            if has_marker {
                marker_segment = Some(seg);
                break;
            }
        }

        let Some(marker_segment) = marker_segment else {
            tracing::debug!(
                lsn,
                "TD-066 (d): no CanonicalEmission marker found; WAL truncation skipped"
            );
            return Ok(0);
        };

        // Delete every segment strictly below the marker's segment, lowest
        // first. The marker's segment and everything above it are kept.
        let mut reclaimed = 0u64;
        let covered = |seg: &u32| *seg < marker_segment && !kept.contains(seg);
        for seg in indices.into_iter().filter(covered) {
            let url = format!("{}/{}", base_url, wal_segment_name(seg));
            fs.delete(&url).await?;
            reclaimed += 1;
            tracing::debug!(segment = seg, lsn, "TD-066 (d): reclaimed WAL segment");
        }

        // TD-WAL-1 S6: observe segments reclaimed (operator aggregate; per-tenant
        // durable attribution lives in the io_trace warehouse, ADR-066).
        crate::metrics::wal_flush_metrics::inc_truncation_segments_reclaimed(reclaimed);
        Ok(reclaimed)
    }

    /// Lower the per-segment size cap so tests can force segment rotation
    /// without writing 64 MB of data.
    #[cfg(test)]
    pub fn set_max_segment_size_for_test(&mut self, bytes: usize) {
        self.max_segment_size = bytes;
    }
}

/// The log of graphs, documents, time series, and logs and metrics, held by many writers at once.
///
/// Every writer of a log holds one of these, and leaves each request here. The writer that finds
/// no flush running flushes for every writer that is waiting: one write carries all their
/// requests, where each alone would have written alone. A writer that arrives while a flush runs
/// joins the one after it, with the writers that arrive until then, and waits for no more than
/// that one. Each writer returns when the flush that carries its request has ended, with the
/// result of that flush: a flush that fails is an error for every writer in it. A writer whose
/// flush succeeded returns only when every writer before it in the log has given its turn back
/// ([`LogTurn`]), or has failed or gone away; a writer whose flush failed returns its error at
/// once. So a store changes its memory in the order of the log. The order in which the callers
/// then see their answers is not promised.
///
/// A step that needs the writer alone, such as the truncation, waits in the same queue: it runs
/// after all that arrived before it, and before all that arrived after it.
///
/// So an operation is on the disk, or in the object store, when the call that asked for it
/// returns, whatever the `sync_mode` of the vector log is.
///
/// No lock is held while a flush runs, here or at a caller.
#[derive(Clone)]
pub struct SharedWalWriter {
    state: Arc<Shared>,
}

/// What the writers of one log share.
struct Shared {
    /// Who holds the writer, and who is waiting. Held only for a step that does not wait.
    queued: Mutex<Queued>,

    /// Tells the waiting writers to look again: a flush ended, or the writer was put back.
    changes: watch::Sender<u64>,

    /// Calls of [`SharedWalWriter::append_all_durable`] and of the steps that take the writer
    /// alone that have put their request, or their place, in the queue and did not return.
    #[cfg(test)]
    in_flight: AtomicUsize,
}

struct Queued {
    /// `None` while a flush, or a step that needs the writer alone, holds it.
    writer: Option<UnifiedWALWriter>,

    /// The sequence number of the first operation of the next request to arrive.
    next_sequence: u64,

    /// What waits for the writer, in the order in which it arrived. The requests in it are in
    /// the order of their sequence numbers, and of their frames in the log.
    waiting: VecDeque<Item>,

    /// Every operation with a sequence number below this is done: it is in the log, and the
    /// writer that asked for it has given its turn back or will never take it.
    done_through: u64,

    /// The requests above `done_through` that are done and wait for the ones before them: the
    /// sequence number of their first operation and the one after their last.
    done: BTreeMap<u64, u64>,
}

/// What waits for the writer.
enum Item {
    /// A request, for the next flush.
    Write(Arc<Request>),

    /// A step that needs the writer alone. Nothing that arrived after it is written before it
    /// has run.
    Alone(Arc<Turn>),
}

/// The place in the queue of a step that needs the writer alone.
struct Turn;

/// A tenant as an I/O trace names it: its label, and its stable id where that is resolved.
type Tenant = (String, Option<u64>);

/// The route of a shared flush in the I/O trace.
const SHARED_FLUSH_ROUTE: &str = "bg:shared_wal_flush";

/// The tenant of the caller's trace, if the caller's requests to the store are a tenant's.
fn tenant_of_caller() -> Option<Tenant> {
    let trace = current_handle()
        .filter(|trace| trace.is_billing_scope() && trace.provider_owner().is_some())?;
    Some((trace.tenant()?, trace.tenant_stable_id()))
}

/// The operations of one call, with their sequence numbers and their frames.
struct Request {
    /// The sequence number of the first operation.
    first: u64,

    /// The sequence number after that of the last operation.
    end: u64,

    frames: Vec<u8>,

    /// The tenant the writer's requests to the store are charged to, if it asked as one.
    tenant: Option<Tenant>,

    /// Set when the flush that carries this request has ended: its result for this request. The
    /// writer that queued the request takes it.
    outcome: Mutex<Option<anyhow::Result<u64>>>,

    /// Whether the writer that queued the request is still there to take its answer. Read and
    /// written under the lock of the queue; the request is shared, so the flag is atomic.
    taker: AtomicBool,
}

/// A writer's turn to change what its write to the log is about: what [`LogTurn`] says. A
/// writer gets it with its answer and gives it back when it drops it, also when it goes away
/// or fails.
pub struct WriterTurn {
    /// Marks the writer's operations done. `None` for a call that wrote nothing.
    give_back: Option<Box<dyn FnOnce() + Send>>,
}

impl WriterTurn {
    /// The turn of a call that has no place in an order: it wrote nothing.
    pub(crate) fn none() -> Self {
        Self { give_back: None }
    }
}

impl Drop for WriterTurn {
    fn drop(&mut self) {
        if let Some(give_back) = self.give_back.take() {
            give_back();
        }
    }
}

impl std::fmt::Debug for WriterTurn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("WriterTurn")
    }
}

impl LogTurn for WriterTurn {}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Queued> {
        self.queued
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Tell the waiting writers to look again.
    fn changed(&self) {
        self.changes.send_modify(|changes| *changes += 1);
    }

    /// Put the operations of one call in the queue. The call counts as in flight once its request
    /// is there: a test that waits for the count finds the request in the queue, where the next
    /// flush takes it.
    #[cfg(test)]
    fn arrive(
        &self,
        operations: Vec<UnifiedWALOperation>,
    ) -> anyhow::Result<(InFlight<'_>, Arc<Request>)> {
        let request = {
            let mut queued = self.lock();
            let request = queued.enqueue(operations)?;
            self.in_flight.fetch_add(1, Ordering::SeqCst);
            request
        };
        Ok((InFlight(&self.in_flight), request))
    }

    /// Take a place in the queue for a step that needs the writer alone. The step counts as in
    /// flight once its place is there.
    #[cfg(test)]
    fn take_a_place(&self) -> (InFlight<'_>, Arc<Turn>) {
        let turn = {
            let mut queued = self.lock();
            let turn = queued.enqueue_turn();
            self.in_flight.fetch_add(1, Ordering::SeqCst);
            turn
        };
        (InFlight(&self.in_flight), turn)
    }
}

impl Queued {
    /// Give `operations` their sequence numbers and put them with the waiting requests. A call
    /// with no operation writes nothing: its numbers are used up at once, and it is done.
    fn enqueue(&mut self, operations: Vec<UnifiedWALOperation>) -> anyhow::Result<Arc<Request>> {
        let first = self.next_sequence;
        let count = operations.len();
        let frames = frames_of(first, operations)?;
        self.next_sequence = first + count as u64;
        let request = Arc::new(Request {
            first,
            end: self.next_sequence,
            frames,
            tenant: tenant_of_caller(),
            outcome: Mutex::new(None),
            taker: AtomicBool::new(true),
        });
        if request.frames.is_empty() {
            self.done(request.first, request.end);
        } else {
            self.waiting.push_back(Item::Write(request.clone()));
        }
        Ok(request)
    }

    /// The operations from `first` up to `end` are done. What waited behind them may be
    /// answered now.
    fn done(&mut self, first: u64, end: u64) {
        self.done.insert(first, end);
        while let Some((&first, &end)) = self.done.first_key_value() {
            if first > self.done_through {
                break;
            }
            self.done_through = self.done_through.max(end);
            self.done.remove(&first);
        }
    }

    /// Whether the writer of the request that begins at `first` has its answer: every operation
    /// before it in the log is done.
    fn answered(&self, first: u64) -> bool {
        self.done_through >= first
    }

    /// Put a step at the end of the queue. What finds it there again.
    fn enqueue_turn(&mut self) -> Arc<Turn> {
        let turn = Arc::new(Turn);
        self.waiting.push_back(Item::Alone(turn.clone()));
        turn
    }

    /// Where the first step that still waits stands in the queue.
    fn first_turn(&self) -> Option<usize> {
        self.waiting
            .iter()
            .position(|item| matches!(item, Item::Alone(_)))
    }

    /// Whether no step that has to go first is before `request` in the queue.
    fn may_flush(&self, request: &Arc<Request>) -> bool {
        let mine = self
            .waiting
            .iter()
            .position(|item| matches!(item, Item::Write(waiting) if Arc::ptr_eq(waiting, request)));
        let Some(mine) = mine else {
            return true;
        };
        self.first_turn().is_none_or(|turn| mine < turn)
    }

    /// Take the requests at the front of the queue: every one before the first step that waits.
    fn take_requests(&mut self) -> VecDeque<Arc<Request>> {
        let at = self.first_turn().unwrap_or(self.waiting.len());
        self.waiting
            .drain(..at)
            .filter_map(|item| match item {
                Item::Write(request) => Some(request),
                Item::Alone(_) => None,
            })
            .collect()
    }

    /// Whether the step `turn` is at the front of the queue: all that arrived before it is done.
    fn at_turn(&self, turn: &Arc<Turn>) -> bool {
        self.waiting
            .front()
            .is_some_and(|item| matches!(item, Item::Alone(waiting) if Arc::ptr_eq(waiting, turn)))
    }
}

impl Item {
    /// Whether both are one place in the queue.
    fn same_place(&self, other: &Item) -> bool {
        match (self, other) {
            (Item::Write(one), Item::Write(other)) => Arc::ptr_eq(one, other),
            (Item::Alone(one), Item::Alone(other)) => Arc::ptr_eq(one, other),
            _ => false,
        }
    }
}

impl Request {
    /// The writer that queued the request goes away and will not take its answer. Its operations
    /// are done: they are not written, or they are written and nothing is changed for them.
    fn gone(&self, queued: &mut Queued) {
        self.taker.store(false, Ordering::SeqCst);
        queued.done(self.first, self.end);
    }
}

fn not_held() -> anyhow::Error {
    anyhow::anyhow!("the writer of the log is not held")
}

/// The writer, held by one caller: to flush for every writer that is waiting, or alone for a
/// step.
///
/// A flush runs in a task of its own, so no caller that goes away ends it. A holder that is
/// dropped before its end (a step that was stopped, a task the runtime drops) puts the writer
/// back and gives an error to every writer whose request it has not written: whether a write
/// that was on its way reached the log is not known.
struct Held {
    state: Arc<Shared>,
    writer: Option<UnifiedWALWriter>,

    /// The requests taken out of the queue. Those at the front are in the next write.
    left: VecDeque<Arc<Request>>,
}

impl Held {
    /// Write everything that is left, each segment with one flush, and answer every request.
    async fn run(&mut self) {
        while !self.left.is_empty() {
            let count = self.in_one_segment();
            let result = match self.only_tenant(count) {
                Some((tenant, stable_id)) => {
                    instrument_with_stable_tenant(
                        Some(tenant),
                        stable_id,
                        SHARED_FLUSH_ROUTE,
                        self.write_one(count),
                    )
                    .await
                }
                None => {
                    instrument_operator(
                        "shared_wal_flush",
                        SHARED_FLUSH_ROUTE,
                        self.write_one(count),
                    )
                    .await
                }
            };
            let written: Vec<Arc<Request>> = self.left.drain(..count).collect();
            self.answer(written, result);
        }
    }

    /// How many requests at the front go into one write: all that fit behind one another in
    /// the segment the write goes into, the current one or a new one. The first always does: the
    /// operations of one request are not split over two segments.
    fn in_one_segment(&self) -> usize {
        let Some(writer) = &self.writer else {
            return self.left.len();
        };
        let Some(first) = self.left.front() else {
            return 0;
        };
        let behind = writer.bytes_behind(first.frames.len());
        let mut bytes = first.frames.len();
        let mut count = 1;
        for request in self.left.iter().skip(1) {
            if behind + bytes + request.frames.len() > writer.max_segment_size() {
                break;
            }
            count += 1;
            bytes += request.frames.len();
        }
        count
    }

    /// The tenant of the first `count` requests, if every one of them is that tenant's. The one
    /// request to the store that carries them is then charged to it, and otherwise to none.
    fn only_tenant(&self, count: usize) -> Option<Tenant> {
        let mut requests = self.left.iter().take(count);
        let (tenant, mut stable_id) = requests.next()?.tenant.clone()?;
        for request in requests {
            let (other, other_id) = request.tenant.as_ref()?;
            if *other != tenant {
                return None;
            }
            stable_id = stable_id.or(*other_id);
        }
        Some((tenant, stable_id))
    }

    /// One flush for the first `count` requests.
    async fn write_one(&mut self, count: usize) -> anyhow::Result<()> {
        let Some(writer) = self.writer.as_mut() else {
            return Err(not_held());
        };
        if count == 1
            && let Some(only) = self.left.front()
        {
            return writer.write_batch(&only.frames).await;
        }
        let mut frames = Vec::new();
        for request in self.left.iter().take(count) {
            frames.extend_from_slice(&request.frames);
        }
        writer.write_batch(&frames).await
    }

    /// Give every request of a flush that ended its answer, and tell the waiting writers to look.
    ///
    /// A request whose flush failed is done: nothing will be changed for it. So is one whose
    /// writer is gone: nobody takes its answer. A request whose writer is there is done when
    /// that writer gives its turn back.
    fn answer(&self, requests: impl IntoIterator<Item = Arc<Request>>, result: anyhow::Result<()>) {
        let failure = result.as_ref().err().map(|error| format!("{error:#}"));
        {
            let mut queued = self.state.lock();
            for request in requests {
                let answer = match &failure {
                    None => Ok(request.first),
                    Some(error) => Err(anyhow::anyhow!("{error}")),
                };
                *request
                    .outcome
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(answer);
                if failure.is_some() || !request.taker.load(Ordering::SeqCst) {
                    queued.done(request.first, request.end);
                }
            }
        }
        self.state.changed();
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        if !self.left.is_empty() {
            let error = anyhow::anyhow!(
                "the writer that flushed the log went away before its flush ended: whether \
                 the writes reached the log is not known"
            );
            let left = std::mem::take(&mut self.left);
            self.answer(left, Err(error));
        }
        self.state.lock().writer = self.writer.take();
        self.state.changed();
    }
}

/// Takes its place in the queue back when the caller that took it goes away while it waits for
/// its answer or for its turn.
///
/// A writer whose request is in no flush has written nothing, as before it asked. A writer whose
/// request a flush carries, or has carried, will change nothing for it. Both are done, so nobody
/// waits for them. A step that went away holds nobody back.
struct InLine<'a> {
    state: &'a Shared,
    item: Item,

    /// Until the caller has its answer in hand: until then its place in the queue is its own.
    armed: bool,
}

impl Drop for InLine<'_> {
    fn drop(&mut self) {
        if self.armed {
            {
                let mut queued = self.state.lock();
                queued.waiting.retain(|item| !item.same_place(&self.item));
                if let Item::Write(request) = &self.item {
                    request.gone(&mut queued);
                }
            }
            // What waited behind it may go now.
            self.state.changed();
        }
    }
}

impl SharedWalWriter {
    /// A writer for the log at `base_path`.
    pub async fn new(base_path: String) -> anyhow::Result<Self> {
        Ok(Self::around(UnifiedWALWriter::new(base_path).await?))
    }

    /// A writer over an existing filesystem factory. See [`UnifiedWALWriter::new_with_filesystem`].
    pub async fn new_with_filesystem(
        base_path: String,
        filesystem: Arc<FilesystemFactory>,
    ) -> anyhow::Result<Self> {
        Ok(Self::around(
            UnifiedWALWriter::new_with_filesystem(base_path, filesystem).await?,
        ))
    }

    fn around(writer: UnifiedWALWriter) -> Self {
        let next_sequence = writer.sequence_number;
        Self {
            state: Arc::new(Shared {
                queued: Mutex::new(Queued {
                    writer: Some(writer),
                    next_sequence,
                    waiting: VecDeque::new(),
                    // What an earlier open of the log wrote is done.
                    done_through: next_sequence,
                    done: BTreeMap::new(),
                }),
                changes: watch::channel(0).0,
                #[cfg(test)]
                in_flight: AtomicUsize::new(0),
            }),
        }
    }

    /// The turn of the writer of the operations from `first` up to `end`: given back when the
    /// writer drops it.
    fn turn_from(&self, first: u64, end: u64) -> WriterTurn {
        let state = Arc::clone(&self.state);
        WriterTurn {
            give_back: Some(Box::new(move || {
                let mut queued = state.lock();
                queued.done(first, end);
                // The writer whose turn comes now looks again.
                state.changed();
            })),
        }
    }

    /// Append one operation; its sequence number and the writer's turn. See
    /// [`Self::append_all_durable`].
    pub async fn append_durable(
        &self,
        operation: UnifiedWALOperation,
    ) -> anyhow::Result<(u64, WriterTurn)> {
        self.append_all_durable(vec![operation]).await
    }

    /// Append the operations of one request, and return when they are durable with the sequence
    /// number of the first and the writer's turn. The others follow it. The operations of one
    /// request are in one segment.
    ///
    /// They are written by the next flush, together with the requests of every writer that is
    /// waiting when it begins. Each writer returns with the result of the flush that carries
    /// its own request. After an error the operations are not written again: as with
    /// [`UnifiedWALWriter::append_all_durable`], an error says that the outcome is not known.
    ///
    /// A writer whose flush succeeded returns only when every writer before it in the log has
    /// given its turn back, or has failed or gone away; a writer whose flush failed returns its
    /// error at once. The order in which callers then see their answers is not promised. So
    /// hold the turn until the change this request stands for is made, then let it go: a store
    /// changes its memory in the order of the log, and a writer is answered only after its own
    /// change and those of the writers before it are made. A call with no operation writes
    /// nothing and holds no turn.
    pub async fn append_all_durable(
        &self,
        operations: Vec<UnifiedWALOperation>,
    ) -> anyhow::Result<(u64, WriterTurn)> {
        // A test counts this call once its request is in the queue.
        #[cfg(test)]
        let (_in_flight, request) = self.state.arrive(operations)?;
        #[cfg(not(test))]
        let request = self.state.lock().enqueue(operations)?;
        if request.frames.is_empty() {
            // A test that waits for the count looks again.
            #[cfg(test)]
            self.state.changed();
            return Ok((request.first, WriterTurn::none()));
        }
        let first = request.first;
        let mut in_line = InLine {
            state: &self.state,
            item: Item::Write(request.clone()),
            armed: true,
        };
        loop {
            let mut changes = self.state.changes.subscribe();
            let held = {
                let mut queued = self.state.lock();
                let mut outcome = request
                    .outcome
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let answered = outcome.is_some();
                // A failed flush is the answer of every writer in it, at once: an error needs
                // no turn. A writer whose flush succeeded returns with its turn when the writers
                // before it in the log are done.
                let failed = outcome.as_ref().is_some_and(|answer| answer.is_err());
                if (failed || queued.answered(first))
                    && let Some(outcome) = outcome.take()
                {
                    in_line.armed = false;
                    return outcome.map(|first| (first, self.turn_from(first, request.end)));
                }
                if answered {
                    // Nothing is left to flush for this writer. It waits for its turn.
                    None
                } else {
                    // Looked at first: while a flush runs there is nothing to look for.
                    let taken = if queued.writer.is_some() && queued.may_flush(&request) {
                        queued.writer.take()
                    } else {
                        None
                    };
                    taken.map(|writer| Held {
                        state: Arc::clone(&self.state),
                        writer: Some(writer),
                        left: queued.take_requests(),
                    })
                }
            };
            if let Some(mut held) = held {
                // This writer's request and all that wait with it are written by a task of
                // their own, one at a time for a log: the writer may go away, the flush may
                // not. Each flush of the task is charged by the requests it carries.
                drop(tokio::spawn(async move { held.run().await }));
                continue;
            }
            if changes.changed().await.is_err() {
                return Err(anyhow::anyhow!("the writer of the log went away"));
            }
        }
    }

    /// The writer alone, for a step that must not run beside a flush. The step waits in the
    /// queue like a request: it begins after every write that arrived before it, and no write
    /// that arrived after it goes into the log until the caller lets the writer go.
    async fn alone(&self) -> anyhow::Result<Held> {
        // A test counts this call once its place is in the queue.
        #[cfg(test)]
        let (_in_flight, turn) = self.state.take_a_place();
        #[cfg(not(test))]
        let turn = self.state.lock().enqueue_turn();
        let mut in_line = InLine {
            state: &self.state,
            item: Item::Alone(turn.clone()),
            armed: true,
        };
        loop {
            let mut changes = self.state.changes.subscribe();
            let held = {
                let mut queued = self.state.lock();
                if !queued.at_turn(&turn) {
                    None
                } else {
                    let taken = queued.writer.take();
                    taken.map(|writer| {
                        queued.waiting.pop_front();
                        Held {
                            state: Arc::clone(&self.state),
                            writer: Some(writer),
                            left: VecDeque::new(),
                        }
                    })
                }
            };
            let Some(held) = held else {
                if changes.changed().await.is_err() {
                    return Err(anyhow::anyhow!("the writer of the log went away"));
                }
                continue;
            };
            in_line.armed = false;
            return Ok(held);
        }
    }

    /// Reclaim the segments that a durable snapshot covers. See
    /// [`UnifiedWALWriter::truncate_through_canonical_marker`].
    pub async fn truncate_through_canonical_marker(&self, lsn: u64) -> anyhow::Result<u64> {
        let mut held = self.alone().await?;
        let result = match held.writer.as_mut() {
            Some(writer) => writer.truncate_through_canonical_marker(lsn).await,
            None => Err(not_held()),
        };
        drop(held);
        result
    }

    /// Lower the per-segment size cap so a test can force a new segment. See
    /// [`UnifiedWALWriter::set_max_segment_size_for_test`]. Call it before the first write:
    /// while a flush runs the cap stays as it is.
    #[cfg(test)]
    pub async fn set_max_segment_size_for_test(&self, bytes: usize) {
        if let Some(writer) = self.state.lock().writer.as_mut() {
            writer.set_max_segment_size_for_test(bytes);
        }
    }

    /// Calls of [`Self::append_all_durable`] and of the steps that take the writer alone that
    /// have put their request, or their place, in the queue and did not return. A test waits
    /// with it until the writers behind a flush have queued.
    #[cfg(test)]
    pub fn calls_in_flight(&self) -> usize {
        self.state.in_flight.load(Ordering::SeqCst)
    }
}

/// Counts a call of the writer until it returns.
#[cfg(test)]
struct InFlight<'a>(&'a AtomicUsize);

#[cfg(test)]
impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// The unified WAL reader is the composition-root-provided recovery source for
/// the ORION graph engine: it implements [`GraphWalReaderPort`] by projecting
/// graph operations / markers out of the unified entry stream, so ORION can
/// replay through the port without naming the concrete reader or the unified
/// operation/entry types.
#[async_trait::async_trait]
impl GraphWalReaderPort for UnifiedWALReader {
    async fn read_all_graph(&self) -> anyhow::Result<Vec<GraphWalEntry>> {
        let entries = self.read_all().await?;
        let mut out = Vec::with_capacity(entries.len());
        for entry in entries {
            let record = match entry.operation {
                UnifiedWALOperation::GraphOp(op) => GraphWalRecord::Op(Box::new(op)),
                UnifiedWALOperation::GraphMarker(marker) => GraphWalRecord::Marker(marker),
                // Non-graph unified ops (Document/Observability/Hybrid/…) are
                // not part of a graph engine's stream — filtered out.
                _ => continue,
            };
            out.push(GraphWalEntry {
                sequence_number: entry.sequence_number,
                record,
            });
        }
        Ok(out)
    }
}

/// The shared writer of the unified log is the composition-root-provided sink for the ORION
/// graph engine: it implements [`GraphWalPort`] by wrapping graph operations / markers into the
/// unified operation enum, so ORION can append through the port without naming the concrete
/// writer or the unified operation type.
#[async_trait::async_trait]
impl GraphWalPort for SharedWalWriter {
    async fn append_graph_op(&self, op: GraphOperation) -> anyhow::Result<(u64, Box<dyn LogTurn>)> {
        let (first, turn) = self
            .append_durable(UnifiedWALOperation::GraphOp(op))
            .await?;
        Ok((first, Box::new(turn)))
    }

    async fn append_graph_marker(&self, marker: MarkerKind) -> anyhow::Result<u64> {
        // A marker changes nothing, so its turn is given back at once. It came here only when
        // every write before it in the log is made.
        let (sequence, turn) = self
            .append_durable(UnifiedWALOperation::GraphMarker(marker))
            .await?;
        drop(turn);
        Ok(sequence)
    }

    async fn truncate_through_canonical_marker(&self, checkpoint_lsn: u64) -> anyhow::Result<u64> {
        SharedWalWriter::truncate_through_canonical_marker(self, checkpoint_lsn).await
    }
}

/// Composition-root factory for a graph engine's WAL writer + reader: the single
/// place the concrete `SharedWalWriter` / `UnifiedWALReader` are named, so the
/// ORION engine can obtain its [`GraphWalPort`] / [`GraphWalReaderPort`] through
/// the [`GraphWalFactory`] port without naming these types itself.
#[derive(Default)]
pub struct UnifiedWalFactory;

#[async_trait::async_trait]
impl GraphWalFactory for UnifiedWalFactory {
    async fn make_writer(&self, wal_path: &str) -> anyhow::Result<Arc<dyn GraphWalPort>> {
        let writer = SharedWalWriter::new(wal_path.to_string()).await?;
        let writer: Arc<dyn GraphWalPort> = Arc::new(writer);
        Ok(writer)
    }

    async fn make_reader(&self, wal_path: &str) -> anyhow::Result<Arc<dyn GraphWalReaderPort>> {
        let reader = UnifiedWALReader::new(wal_path.to_string()).await?;
        let reader: Arc<dyn GraphWalReaderPort> = Arc::new(reader);
        Ok(reader)
    }

    async fn make_filesystem(&self) -> anyhow::Result<Arc<dyn FilesystemPort>> {
        let fs = FilesystemFactory::create_default()
            .await
            .map_err(|e| anyhow::anyhow!("Failed to create default filesystem: {e}"))?;
        let fs: Arc<dyn FilesystemPort> = Arc::new(fs);
        Ok(fs)
    }

    async fn make_canonical_wal_reader(&self) -> anyhow::Result<Arc<dyn CanonicalWalReaderPort>> {
        Ok(Arc::new(
            crate::services::canonical_wal::CanonicalWalReaderBridge,
        ))
    }
}

/// Convenience constructor for the default (unified) graph WAL factory, erased
/// to the [`GraphWalFactory`] port. Composition-root callers (and tests) inject
/// this into the ORION engine constructors; it is the only symbol outside this
/// module that needs to name a concrete graph WAL type.
pub fn unified_wal_factory() -> Arc<dyn GraphWalFactory> {
    Arc::new(UnifiedWalFactory)
}

/// WAL reader for recovery
pub struct UnifiedWALReader {
    base_path: String,
    filesystem: Arc<FilesystemFactory>,
}

impl UnifiedWALReader {
    /// Create a new WAL reader
    pub async fn new(base_path: String) -> anyhow::Result<Self> {
        // Create filesystem factory with default config
        let filesystem = Arc::new(
            FilesystemFactory::create(FilesystemConfig::default())
                .await
                .map_err(|e| anyhow::anyhow!("Failed to create filesystem: {}", e))?,
        );
        Ok(Self::new_with_filesystem(base_path, filesystem))
    }

    /// A reader over an existing filesystem factory (one whose backends a
    /// caller chose, e.g. a test object store).
    pub fn new_with_filesystem(base_path: String, filesystem: Arc<FilesystemFactory>) -> Self {
        // Normalize to a scheme-qualified url once, mirroring the writer:
        // object-store bases (s3://, adls://, …) pass through untouched
        // (TD-OBJSTORE-1, #960).
        let base_url = if base_path.contains("://") {
            base_path
        } else {
            format!("file://{}", base_path)
        };

        Self {
            base_path: base_url,
            filesystem,
        }
    }

    /// The entries of one segment; none if there is no such segment.
    pub async fn read_segment(&self, segment_number: u32) -> anyhow::Result<Vec<UnifiedWALEntry>> {
        Ok(self.scan_segment(segment_number).await?.0)
    }

    /// The entries of one segment, and whether they are all that is in it.
    ///
    /// A write that a crash interrupted leaves its bytes at the end of a local segment: an
    /// entry that is cut off, or zeros, or a last entry whose contents did not all reach the
    /// disk. Its caller got no answer, so the entries before it are returned. Anything else
    /// that cannot be read is damage to acknowledged writes, and an error. An object is
    /// stored whole or not at all, so there every unreadable entry is damage.
    async fn scan_segment(&self, segment: u32) -> anyhow::Result<(Vec<UnifiedWALEntry>, bool)> {
        // base_path is scheme-qualified (normalized in `new`).
        let url = format!("{}/{}", self.base_path, wal_segment_name(segment));
        let unreadable = |error: String| {
            anyhow::anyhow!(
                "{url} cannot be read: {error}. It was not changed. It holds acknowledged writes: \
                 do not delete it. What to do: {UNREADABLE_WAL_PAGE}"
            )
        };
        let fs = self.filesystem.get_filesystem(&url)?;
        let there = fs.exists(&url).await;
        if !there.map_err(|error| unreadable(error.to_string()))? {
            return Ok((Vec::new(), true));
        }
        let data = fs.read(&url).await;
        let data = data.map_err(|error| unreadable(error.to_string()))?;
        let local = url.starts_with("file://");

        let mut entries = Vec::new();
        let mut rest = &data[..];
        while !rest.is_empty() {
            let at = data.len() - rest.len();
            let (problem, may_be_interrupted) = match rest.split_first_chunk::<4>() {
                None => ("the segment ends in a length", true),
                Some((length, frame)) => {
                    let size = u32::from_le_bytes(*length) as usize;
                    if !(1..=MAX_FRAME_BYTES).contains(&size) {
                        let unwritten = rest.iter().all(|byte| *byte == 0);
                        ("an impossible length", unwritten)
                    } else if let Some((frame, after)) = frame.split_at_checked(size) {
                        if let Some(entry) = UnifiedWALEntry::read(frame) {
                            entries.push(entry);
                            rest = after;
                            continue;
                        }
                        let last = after.iter().all(|byte| *byte == 0);
                        ("an entry with wrong contents", last)
                    } else {
                        // Or its length is damaged, and other entries come after it.
                        let last = !(1..rest.len()).any(|at| starts_with_an_entry(&rest[at..]));
                        ("an entry longer than the rest of the segment", last)
                    }
                }
            };
            if !(local && may_be_interrupted) {
                return Err(unreadable(format!("{problem} at byte {at}")));
            }
            tracing::warn!("{url}: {problem} at byte {at}; taken for an interrupted write");
            return Ok((entries, false));
        }
        Ok((entries, true))
    }

    /// Read all WAL entries for recovery
    pub async fn read_all(&self) -> anyhow::Result<Vec<UnifiedWALEntry>> {
        let mut all_entries = Vec::new();

        // TD-066 (d): enumerate segments by listing the directory and reading
        // them in ascending index order, tolerating a missing LOW prefix. The
        // old `0, 1, 2… break-on-empty` scan assumed segments are contiguous
        // from 0; after an LSN-bounded prefix truncation the surviving segments
        // start at S > 0, and that scan would stop at segment 0's gap and
        // silently drop every surviving (post-checkpoint) frame.
        let indices = segment_indexes_of(&self.filesystem, &self.base_path).await?;

        tracing::debug!(
            "WAL reader reading {} segments from path: {}",
            indices.len(),
            self.base_path
        );

        // A flush that failed may have left entries in their segment that the next one wrote
        // again: a server before 2026-12-29 wrote a failed batch again. An entry that is in
        // the log twice is read once.
        let mut seen = std::collections::HashSet::new();
        for segment in indices {
            let entries = self.read_segment(segment).await?;
            tracing::debug!("Read segment {}: {} entries", segment, entries.len());
            all_entries.extend(entries.into_iter().filter(|entry| {
                seen.insert((entry.sequence_number, entry.timestamp_ms, entry.checksum))
            }));
        }

        tracing::debug!("WAL reader total entries read: {}", all_entries.len());
        Ok(all_entries)
    }
}

#[cfg(test)]
mod tests {
    /// Three operations, each in a segment of its own under a small cap.
    async fn append_three(writer: &mut UnifiedWALWriter) {
        for id in ["a", "b", "c"] {
            writer.append_durable(node_op("g", id)).await.unwrap();
        }
    }

    /// A writer on a fresh folder, its segments small: a few operations make several.
    async fn small_writer() -> (tempfile::TempDir, String, UnifiedWALWriter) {
        let temp_dir = tempfile::tempdir().unwrap();
        let path = temp_dir.path().to_str().unwrap().to_string();
        let mut writer = UnifiedWALWriter::new(path.clone()).await.unwrap();
        writer.set_max_segment_size_for_test(64);
        (temp_dir, path, writer)
    }

    /// WAL-retention slice: `PROXIMADB_GRAPH_WAL_SEGMENT_MB` parsing + clamp.
    /// Runs under nextest process isolation, so the env mutation is contained.
    #[test]
    fn graph_wal_segment_size_env_knob_clamps() {
        // SAFETY: process-local env mutation; nextest isolates test processes.
        unsafe { std::env::remove_var("PROXIMADB_GRAPH_WAL_SEGMENT_MB") };
        assert_eq!(super::graph_wal_segment_size_bytes(), 64 * 1024 * 1024);
        unsafe { std::env::set_var("PROXIMADB_GRAPH_WAL_SEGMENT_MB", "8") };
        assert_eq!(super::graph_wal_segment_size_bytes(), 8 * 1024 * 1024);
        unsafe { std::env::set_var("PROXIMADB_GRAPH_WAL_SEGMENT_MB", "9999") };
        assert_eq!(
            super::graph_wal_segment_size_bytes(),
            64 * 1024 * 1024,
            "values above the previous hardcoded 64MB clamp down"
        );
        unsafe { std::env::set_var("PROXIMADB_GRAPH_WAL_SEGMENT_MB", "0") };
        assert_eq!(
            super::graph_wal_segment_size_bytes(),
            1024 * 1024,
            "zero clamps up to the 1MB minimum"
        );
        unsafe { std::env::set_var("PROXIMADB_GRAPH_WAL_SEGMENT_MB", "garbage") };
        assert_eq!(
            super::graph_wal_segment_size_bytes(),
            64 * 1024 * 1024,
            "unparsable values fall back to the default"
        );
        unsafe { std::env::remove_var("PROXIMADB_GRAPH_WAL_SEGMENT_MB") };
    }

    use super::*;
    use crate::graph::Node;
    use proximadb_records::EmbeddingCell;

    #[tokio::test]
    async fn test_unified_wal_operations() {
        let temp_dir = tempfile::tempdir().unwrap();
        let path = temp_dir.path().to_str().unwrap().to_string();

        // Create writer
        let mut writer = UnifiedWALWriter::new(path.clone()).await.unwrap();

        // Test graph operation
        let graph_op = UnifiedWALOperation::GraphOp(GraphOperation::CreateNode {
            graph_id: "test_graph".to_string(),
            node: Node {
                id: "node1".to_string(),
                labels: vec!["TestNode".to_string()],
                properties: Default::default(),
                embedding: None,
                created_at_ms: 0,
                updated_at_ms: 0,
            },
        });

        let seq1 = writer.append_durable(graph_op.clone()).await.unwrap();
        assert_eq!(seq1, 0);

        // Test vector operation
        let vector_op = UnifiedWALOperation::VectorOp(VectorOperation::AddVector {
            collection_id: "test_collection".to_string(),
            record: test_record("vec1", vec![0.1, 0.2, 0.3]),
        });

        let seq2 = writer.append_durable(vector_op).await.unwrap();
        assert_eq!(seq2, 1);

        // Read back
        let reader = UnifiedWALReader::new(path).await.unwrap();
        let entries = reader.read_all().await.unwrap();

        assert_eq!(entries.len(), 2);
        assert!(entries[0].is_graph_operation());
        assert!(entries[1].is_vector_operation());
    }

    #[test]
    fn test_hybrid_operation() {
        let hybrid_op = UnifiedWALOperation::HybridOp {
            vector_ops: vec![VectorOperation::AddVector {
                collection_id: "coll1".to_string(),
                record: test_record("vec1", vec![0.1, 0.2]),
            }],
            graph_ops: vec![GraphOperation::CreateNode {
                graph_id: "graph1".to_string(),
                node: Node {
                    id: "node1".to_string(),
                    labels: vec!["Label".to_string()],
                    properties: Default::default(),
                    embedding: None,
                    created_at_ms: 0,
                    updated_at_ms: 0,
                },
            }],
            transaction_id: "tx123".to_string(),
        };

        let entry = UnifiedWALEntry::new(0, hybrid_op);
        assert!(entry.is_graph_operation());
        assert!(entry.is_vector_operation());
        assert!(entry.verify_checksum());
    }

    /// A log is read only if each entry's checksum comes out as it was written, and a
    /// mismatch stops the start. The values are literals, so a change of the hash (a new
    /// toolchain) or of an operation's JSON form fails here before it meets a log.
    #[test]
    fn the_checksum_of_each_kind_of_operation_is_what_older_logs_hold() {
        let node = || Node {
            id: "node1".to_string(),
            labels: vec!["Label".to_string()],
            properties: Default::default(),
            embedding: None,
            created_at_ms: 1,
            updated_at_ms: 2,
        };
        // A record's default stamps the time of its making; the literals need it fixed.
        let record = |id: &str, vector: Vec<f32>| ProximaRecord {
            updated_at_ns: 0,
            ..test_record(id, vector)
        };
        let vector = || VectorOperation::AddVector {
            collection_id: "coll".to_string(),
            record: record("vec1", vec![0.5, 0.25]),
        };
        let graph = || GraphOperation::CreateNode {
            graph_id: "graph".to_string(),
            node: node(),
        };
        let mut document = record("document/coll/doc1", vec![]);
        for name in ["zeta", "alpha"] {
            document.props.insert(
                name.to_string(),
                proximadb_records::ProximaTreeNode::Value(
                    proximadb_data_model::ProximaValue::String(name.to_string()),
                ),
            );
        }
        let kinds = [
            ("vector", UnifiedWALOperation::VectorOp(vector())),
            ("graph", UnifiedWALOperation::GraphOp(graph())),
            (
                "document",
                UnifiedWALOperation::DocumentOp(DocumentOperation::UpsertCanonicalDocumentRecord {
                    collection_id: "coll".to_string(),
                    record: document,
                }),
            ),
            (
                "observability",
                UnifiedWALOperation::ObservabilityOp(ObservabilityOperation::WriteSpan {
                    namespace: "ns".to_string(),
                    span_json: "{}".to_string(),
                }),
            ),
            (
                "hybrid",
                UnifiedWALOperation::HybridOp {
                    vector_ops: vec![vector()],
                    graph_ops: vec![graph()],
                    transaction_id: "tx".to_string(),
                },
            ),
            (
                "batch",
                UnifiedWALOperation::BatchOp {
                    operations: vec![UnifiedWALOperation::VectorOp(vector())],
                    batch_id: Some("batch".to_string()),
                },
            ),
            (
                "time series",
                UnifiedWALOperation::TimeSeriesOp(TimeSeriesOperation::InsertOHLC {
                    collection_id: "coll".to_string(),
                    symbol: "S".to_string(),
                    timestamp_ms: 3,
                    open: 1.5,
                    high: 2.5,
                    low: 0.5,
                    close: 2.0,
                    volume: 4,
                }),
            ),
            (
                "checkpoint",
                UnifiedWALOperation::Checkpoint {
                    sequence_number: 5,
                    timestamp_ms: 6,
                    collections: vec!["coll".to_string()],
                    graphs: vec![],
                    document_collections: vec![],
                    observability_namespaces: vec![],
                },
            ),
            (
                "graph marker",
                UnifiedWALOperation::GraphMarker(MarkerKind::CanonicalEmission(7)),
            ),
        ];

        let found: Vec<(&str, u32)> = kinds
            .into_iter()
            .map(|(kind, op)| (kind, UnifiedWALEntry::new(0, op).checksum))
            .collect();

        assert_eq!(
            found,
            [
                ("vector", 3_905_963_265),
                ("graph", 3_261_157_707),
                ("document", 847_114_659),
                ("observability", 3_774_358_249),
                ("hybrid", 2_878_478_016),
                ("batch", 4_049_546_187),
                ("time series", 4_277_692_134),
                ("checkpoint", 3_420_651_200),
                ("graph marker", 421_832_111),
            ]
        );
    }

    #[test]
    fn test_document_checksum_survives_unordered_props_roundtrip() {
        let mut record = test_record("document/coll/doc1", vec![]);
        record.props.insert(
            "zeta".to_string(),
            proximadb_records::ProximaTreeNode::Value(proximadb_data_model::ProximaValue::String(
                "last".to_string(),
            )),
        );
        record.props.insert(
            "alpha".to_string(),
            proximadb_records::ProximaTreeNode::Value(proximadb_data_model::ProximaValue::String(
                "first".to_string(),
            )),
        );

        let entry = UnifiedWALEntry::new(
            7,
            UnifiedWALOperation::DocumentOp(DocumentOperation::UpsertCanonicalDocumentRecord {
                collection_id: "coll".to_string(),
                record,
            }),
        );
        let encoded = bincode::serialize(&entry).expect("serialize wal entry");
        let decoded: UnifiedWALEntry =
            bincode::deserialize(&encoded).expect("deserialize wal entry");

        assert!(decoded.verify_checksum());
    }

    /// A frame that cannot be read is skipped, so a document in a record must not make one.
    #[test]
    fn a_frame_whose_record_holds_a_document_is_read_back() {
        use proximadb_data_model::ProximaValue;
        let document = serde_json::json!({"a": [1, null, 0.1]});
        let mut record = test_record("a", vec![1.0, 2.0]);
        for (name, value) in [
            ("json", ProximaValue::Json(document.clone())),
            ("jsonb", ProximaValue::Jsonb(document)),
        ] {
            let node = proximadb_records::ProximaTreeNode::Value(value);
            record.props.insert(name.to_string(), node);
        }
        let collection_id = "c".to_string();
        let operations = [
            UnifiedWALOperation::TimeSeriesOp(TimeSeriesOperation::InsertRecord {
                collection_id: collection_id.clone(),
                timestamp_ms: 1,
                record: record.clone(),
            }),
            UnifiedWALOperation::DocumentOp(DocumentOperation::UpsertCanonicalDocumentRecord {
                collection_id: collection_id.clone(),
                record: record.clone(),
            }),
            UnifiedWALOperation::VectorOp(VectorOperation::AddVector {
                collection_id: collection_id.clone(),
                record: record.clone(),
            }),
            UnifiedWALOperation::VectorOp(VectorOperation::UpdateVector {
                collection_id: collection_id.clone(),
                record: record.clone(),
            }),
            UnifiedWALOperation::VectorOp(VectorOperation::BatchVectors {
                collection_id,
                records: vec![record],
            }),
        ];
        for operation in operations {
            let entry = UnifiedWALEntry::new(7, operation);
            let frame = bincode::serialize(&entry).expect("write");
            let read: UnifiedWALEntry = bincode::deserialize(&frame).expect("read");
            assert!(read.verify_checksum());
            let (Some(read), Some(written)) = (records_of(&read), records_of(&entry)) else {
                panic!("an operation without records: {entry:?}");
            };
            assert_eq!(read, written);
        }
    }

    fn records_of(entry: &UnifiedWALEntry) -> Option<Vec<ProximaRecord>> {
        match &entry.operation {
            UnifiedWALOperation::TimeSeriesOp(TimeSeriesOperation::InsertRecord {
                record, ..
            })
            | UnifiedWALOperation::DocumentOp(DocumentOperation::UpsertCanonicalDocumentRecord {
                record,
                ..
            })
            | UnifiedWALOperation::VectorOp(
                VectorOperation::AddVector { record, .. }
                | VectorOperation::UpdateVector { record, .. },
            ) => Some(vec![record.clone()]),
            UnifiedWALOperation::VectorOp(VectorOperation::BatchVectors { records, .. }) => {
                Some(records.clone())
            }
            _ => None,
        }
    }

    // ----- TD-066 (d): WAL truncation + non-contiguous-segment recovery -----

    fn node_op(graph: &str, id: &str) -> UnifiedWALOperation {
        UnifiedWALOperation::GraphOp(GraphOperation::CreateNode {
            graph_id: graph.to_string(),
            node: Node {
                id: id.to_string(),
                labels: vec!["N".to_string()],
                properties: Default::default(),
                embedding: None,
                created_at_ms: 0,
                updated_at_ms: 0,
            },
        })
    }

    #[tokio::test]
    async fn wal_rejects_unreplayable_frame_before_append() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let path = format!("file://{}", temp.path().display());
        let mut writer = UnifiedWALWriter::new(path.clone()).await?;
        let first = writer.append_durable(node_op("g", "before")).await?;
        let empty = UnifiedWALEntry::new(0, node_op("g", ""));
        let bytes = 10 * 1024 * 1024 - bincode::serialize(&empty)?.len();
        let boundary = writer
            .append_durable(node_op("g", &"x".repeat(bytes)))
            .await?;
        assert!(
            writer
                .append_durable(node_op("g", &"x".repeat(bytes + 1)))
                .await
                .is_err()
        );
        let last = writer.append_durable(node_op("g", "after")).await?;
        drop(writer);
        let reader = UnifiedWALReader::new(path).await?;
        assert_eq!(seqs(&reader.read_all().await?), vec![first, boundary, last]);
        Ok(())
    }

    fn seqs(entries: &[UnifiedWALEntry]) -> Vec<u64> {
        entries.iter().map(|e| e.sequence_number).collect()
    }

    /// Actual on-disk segment indices, ascending.
    fn list_segment_files(path: &str) -> Vec<u32> {
        let mut v: Vec<u32> = std::fs::read_dir(path)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter_map(|e| {
                let name = e.file_name().into_string().ok()?;
                name.strip_prefix("wal_")?
                    .strip_suffix(".log")?
                    .parse::<u32>()
                    .ok()
            })
            .collect();
        v.sort_unstable();
        v
    }

    /// A checkpoint deletes whole segments, so a log that never leaves its first one is
    /// never made smaller.
    #[tokio::test]
    async fn a_local_segment_is_full_at_the_cap_and_a_request_is_never_split() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().to_str().unwrap().to_string();
        let mut writer = UnifiedWALWriter::new(path.clone()).await.unwrap();
        writer.append_durable(node_op("g", "0")).await.unwrap();
        let one = std::fs::metadata(folder.path().join(wal_segment_name(0)));
        writer.set_max_segment_size_for_test(one.unwrap().len() as usize * 2);

        writer.append_durable(node_op("g", "1")).await.unwrap();
        writer.append_durable(node_op("g", "2")).await.unwrap();
        let request = ["3", "4", "5"].map(|id| node_op("g", id)).to_vec();
        assert_eq!(writer.append_all_durable(request).await.unwrap(), 3);
        assert_eq!(writer.append_all_durable(Vec::new()).await.unwrap(), 6);
        assert_eq!(writer.append_durable(node_op("g", "6")).await.unwrap(), 6);

        assert_eq!(list_segment_files(&path), [0, 1, 2, 3]);
        let reader = UnifiedWALReader::new(path).await.unwrap();
        for (segment, expected) in [vec![0, 1], vec![2], vec![3, 4, 5], vec![6]]
            .into_iter()
            .enumerate()
        {
            let entries = reader.read_segment(segment as u32).await.unwrap();
            assert_eq!(seqs(&entries), expected);
        }
    }

    /// Write enough rotating segments to place a `CanonicalEmission` marker in a
    /// known non-zero segment, then truncate. The segments below the marker must
    /// be reclaimed, and recovery must return exactly the post-marker frames
    /// (crash-after-truncate). This is the core size-bounding + no-loss proof.
    #[tokio::test]
    async fn truncate_reclaims_prefix_and_recovery_reads_post_marker() {
        let temp_dir = tempfile::tempdir().unwrap();
        let path = temp_dir.path().to_str().unwrap().to_string();

        let mut writer = UnifiedWALWriter::new(path.clone()).await.unwrap();
        // Tiny cap → roughly one entry per segment.
        writer.set_max_segment_size_for_test(64);

        for id in ["a", "b", "c"] {
            writer.append_durable(node_op("g", id)).await.unwrap();
        }
        writer
            .append_durable(UnifiedWALOperation::GraphMarker(
                MarkerKind::CanonicalEmission(100),
            ))
            .await
            .unwrap();
        for id in ["d", "e"] {
            writer.append_durable(node_op("g", id)).await.unwrap();
        }

        // Locate the marker's segment and compute the expected survivors
        // (everything from the marker's segment onward).
        let reader = UnifiedWALReader::new(path.clone()).await.unwrap();
        let mut marker_segment = None;
        let mut seg = 0u32;
        let mut expected_after: Vec<UnifiedWALEntry> = Vec::new();
        // Read a generous range; missing segments just yield empty.
        for s in 0..32u32 {
            let entries = reader.read_segment(s).await.unwrap();
            if entries.iter().any(|e| {
                matches!(
                    &e.operation,
                    UnifiedWALOperation::GraphMarker(MarkerKind::CanonicalEmission(100))
                )
            }) {
                marker_segment = Some(s);
            }
            if marker_segment.is_some() {
                expected_after.extend(entries);
            }
            seg = s;
        }
        let _ = seg;
        let marker_segment = marker_segment.expect("marker must land in some segment");
        // Count the segments that actually exist below the marker's segment
        // (the layout is not dense-from-zero under the tiny test cap).
        let expected_reclaim = list_segment_files(&path)
            .into_iter()
            .filter(|&s| s < marker_segment)
            .count() as u64;
        assert!(
            expected_reclaim > 0,
            "test needs segments below the marker to exercise prefix deletion"
        );

        let reclaimed = writer.truncate_through_canonical_marker(100).await.unwrap();
        assert_eq!(
            reclaimed, expected_reclaim,
            "every existing segment below the marker's segment should be reclaimed"
        );

        // crash-after-truncate: recovery returns exactly the post-marker frames.
        let after = UnifiedWALReader::new(path.clone())
            .await
            .unwrap()
            .read_all()
            .await
            .unwrap();
        assert_eq!(
            seqs(&after),
            seqs(&expected_after),
            "recovery must read the kept marker segment + all later frames, nothing below"
        );
        // The marker and the post-marker nodes survive; the pre-marker nodes do not.
        assert!(after.iter().any(|e| matches!(
            &e.operation,
            UnifiedWALOperation::GraphMarker(MarkerKind::CanonicalEmission(100))
        )));
    }

    /// A missing LOW segment prefix (as produced by truncation, or simulated by
    /// deleting `wal_00000000.log` mid-truncate) must not stop recovery — it
    /// reads the surviving suffix. Guards the `read_all` precursor fix.
    #[tokio::test]
    async fn read_all_tolerates_missing_low_segment_prefix() {
        let (_temp_dir, path, mut writer) = small_writer().await;
        for id in ["a", "b", "c", "d"] {
            writer.append_durable(node_op("g", id)).await.unwrap();
        }

        // Simulate a crash mid-truncation: the LOWEST existing segment is gone.
        let segments = list_segment_files(&path);
        assert!(segments.len() >= 2, "need multiple segments for this test");
        let lowest = segments[0];
        std::fs::remove_file(format!("{}/wal_{:08}.log", path, lowest)).unwrap();

        let reader = UnifiedWALReader::new(path.clone()).await.unwrap();
        let expected: Vec<UnifiedWALEntry> = {
            let mut acc = Vec::new();
            for &s in &segments[1..] {
                acc.extend(reader.read_segment(s).await.unwrap());
            }
            acc
        };
        let all = reader.read_all().await.unwrap();
        assert_eq!(
            seqs(&all),
            seqs(&expected),
            "read_all must skip the missing prefix and return the surviving suffix"
        );
        assert!(!all.is_empty(), "surviving segments must still be read");
    }

    /// After a prefix delete, reopening the writer must resume at `max_index + 1`
    /// and never reopen/clobber a kept higher segment. Guards the `new`
    /// segment-numbering precursor fix.
    #[tokio::test]
    async fn writer_resumes_past_highest_segment_after_prefix_delete() {
        let (_temp_dir, path, mut writer) = small_writer().await;
        append_three(&mut writer).await;
        drop(writer);

        // Capture the highest surviving segment's content, then delete segment 0.
        let reader = UnifiedWALReader::new(path.clone()).await.unwrap();
        let mut highest = 0u32;
        for s in 0..32u32 {
            if !reader.read_segment(s).await.unwrap().is_empty() {
                highest = s;
            }
        }
        let segments = list_segment_files(&path);
        assert!(segments.len() >= 2, "need multiple segments for this test");
        let highest_before = reader.read_segment(highest).await.unwrap();
        // Delete the lowest existing segment, leaving a non-contiguous layout.
        std::fs::remove_file(format!("{}/wal_{:08}.log", path, segments[0])).unwrap();

        // Reopen: file COUNT is now below the kept top index; only `max + 1`
        // avoids clobbering the kept top segment.
        let mut writer2 = UnifiedWALWriter::new(path.clone()).await.unwrap();
        writer2.append_durable(node_op("g", "z")).await.unwrap();

        // The kept top segment is untouched...
        let highest_after = reader.read_segment(highest).await.unwrap();
        assert_eq!(
            seqs(&highest_before),
            seqs(&highest_after),
            "the kept top segment must not be reopened/clobbered"
        );
        // ...and the new frame landed in a brand-new higher segment.
        let new_seg = reader.read_segment(highest + 1).await.unwrap();
        assert_eq!(
            new_seg.len(),
            1,
            "new append must open a fresh segment past the max"
        );
    }

    #[tokio::test]
    async fn writer_reopen_resumes_sequence_after_current_format_segments() {
        let temp_dir = tempfile::tempdir().unwrap();
        let path = temp_dir.path().to_str().unwrap().to_string();

        let mut writer = UnifiedWALWriter::new(path.clone()).await.unwrap();
        assert_eq!(writer.append_durable(node_op("g", "a")).await.unwrap(), 0);
        assert_eq!(writer.append_durable(node_op("g", "b")).await.unwrap(), 1);
        drop(writer);

        let mut reopened = UnifiedWALWriter::new(path.clone()).await.unwrap();
        assert_eq!(
            reopened.append_durable(node_op("g", "c")).await.unwrap(),
            2,
            "the current wal_NNNNNNNN.log format must restore the next sequence"
        );

        let entries = UnifiedWALReader::new(path)
            .await
            .unwrap()
            .read_all()
            .await
            .unwrap();
        assert_eq!(seqs(&entries), vec![0, 1, 2]);
    }

    /// A stale/missing checkpoint marker must never delete live frames: truncate
    /// is a strict no-op when the marker for `lsn` is absent.
    #[tokio::test]
    async fn truncate_is_noop_when_marker_absent() {
        let (_temp_dir, path, mut writer) = small_writer().await;
        append_three(&mut writer).await;

        let before = UnifiedWALReader::new(path.clone())
            .await
            .unwrap()
            .read_all()
            .await
            .unwrap();

        // No CanonicalEmission(999) marker was ever written.
        let reclaimed = writer.truncate_through_canonical_marker(999).await.unwrap();
        assert_eq!(reclaimed, 0, "absent marker must reclaim nothing");

        let after = UnifiedWALReader::new(path.clone())
            .await
            .unwrap()
            .read_all()
            .await
            .unwrap();
        assert_eq!(seqs(&before), seqs(&after), "no frames may be lost");
    }

    fn test_record(id: &str, vector: Vec<f32>) -> ProximaRecord {
        ProximaRecord {
            oid: id.to_string(),
            embeddings: vec![EmbeddingCell::new_fp32(
                "test",
                "dense_vector",
                vector.len() as u32,
                vector,
            )],
            created_at_ns: 0,
            ..Default::default()
        }
    }
}
