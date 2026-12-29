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
use proximadb_records::ProximaRecord;
use proximadb_storage_ports::{
    CanonicalWalReaderPort, FilesystemPort, GraphWalFactory, GraphWalPort, GraphWalReaderPort,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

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

/// The log of graphs, documents, time series, and logs and metrics.
///
/// It holds nothing back: an operation is on the disk, or in the object store, when
/// [`Self::append_durable`] returns, whatever the `sync_mode` of the vector log is. So there
/// is nothing to flush at the end of a request or when the server stops.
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
        let mut next = first;
        let mut frames = Vec::new();
        for operation in operations {
            let entry = UnifiedWALEntry::new(next, operation);
            let serialized = bincode::serialize(&entry)?;
            let size = serialized.len();
            anyhow::ensure!(
                (1..=MAX_FRAME_BYTES).contains(&size),
                "serialized WAL frame of {size} bytes exceeds replay limit of {MAX_FRAME_BYTES} bytes"
            );
            frames.extend_from_slice(&(size as u32).to_le_bytes());
            frames.extend_from_slice(&serialized);
            next += 1;
        }
        if frames.is_empty() {
            return Ok(first);
        }
        self.sequence_number = next;

        if self.segment_len > 0 && self.segment_len + frames.len() > self.max_segment_size {
            self.leave_segment();
        }
        self.write_frames(&frames).await?;
        Ok(first)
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

/// The unified WAL writer is the composition-root-provided sink for the ORION
/// graph engine: it implements [`GraphWalPort`] by wrapping graph operations /
/// markers into the unified operation enum, so ORION can append through the
/// port without naming the concrete writer or the unified operation type.
#[async_trait::async_trait]
impl GraphWalPort for UnifiedWALWriter {
    async fn append_graph_op(&mut self, op: GraphOperation) -> anyhow::Result<u64> {
        self.append_durable(UnifiedWALOperation::GraphOp(op)).await
    }

    async fn append_graph_marker(&mut self, marker: MarkerKind) -> anyhow::Result<u64> {
        self.append_durable(UnifiedWALOperation::GraphMarker(marker))
            .await
    }

    async fn truncate_through_canonical_marker(
        &mut self,
        checkpoint_lsn: u64,
    ) -> anyhow::Result<u64> {
        UnifiedWALWriter::truncate_through_canonical_marker(self, checkpoint_lsn).await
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

/// Composition-root factory for a graph engine's WAL writer + reader: the single
/// place the concrete `UnifiedWALWriter` / `UnifiedWALReader` are named, so the
/// ORION engine can obtain its [`GraphWalPort`] / [`GraphWalReaderPort`] through
/// the [`GraphWalFactory`] port without naming these types itself.
#[derive(Default)]
pub struct UnifiedWalFactory;

#[async_trait::async_trait]
impl GraphWalFactory for UnifiedWalFactory {
    async fn make_writer(
        &self,
        wal_path: &str,
    ) -> anyhow::Result<Arc<tokio::sync::Mutex<dyn GraphWalPort>>> {
        let writer = UnifiedWALWriter::new(wal_path.to_string()).await?;
        let writer: Arc<tokio::sync::Mutex<dyn GraphWalPort>> =
            Arc::new(tokio::sync::Mutex::new(writer));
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
