//! Global Manifest Service
//!
//! High-performance, thread-safe service for managing the global WAL manifest.
//!
//! Architecture:
//! - One service per engine (TD-EMB-5) with an async write-behind queue
//! - Lock-free append operations via channels
//! - Batched disk writes for performance
//! - Atomic manifest updates with double-buffering
//! - Crash recovery via write-ahead manifest staging
//!
//! Performance characteristics:
//! - O(1) append via channel send
//! - Batched disk writes (configurable interval)
//! - Zero contention between collections
//! - Scales to 1000s of concurrent collections

use anyhow::{Context, Result};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{Mutex, RwLock, mpsc};
use tokio::time::interval;
use tracing::{debug, error, info, trace, warn};

use crate::storage::persistence::filesystem::FileSystem;

use super::super::unreadable_wal::UNREADABLE_WAL_PAGE;
use super::super::wal_operations::list_or_empty;
use super::types::{
    CheckpointCollectionState, GlobalCheckpoint, GlobalLsnAllocator, GlobalManifestEntry,
    WalEntryStatus,
};

/// Name of the global manifest's own log below the WAL base.
pub const GLOBAL_MANIFEST_FILE: &str = "global_manifest.log";

/// Name of the global manifest's checkpoint below the WAL base. The server's
/// own record of the last checkpoint; it names no tenant (TD-METERDIR-1
/// step 12).
pub const GLOBAL_CHECKPOINT_FILE: &str = "checkpoint.state";

/// Stems of a manifest segment's name: `manifest_{min:020}_{max:020}.jsonl`.
const MANIFEST_SEGMENT_PREFIX: &str = "manifest_";
const MANIFEST_SEGMENT_SUFFIX: &str = ".jsonl";
const MANIFEST_LSN_WIDTH: usize = 20;

/// URL of the global manifest's log under `wal_base_url`. The one composer
/// of that key.
pub fn global_manifest_log_url(wal_base_url: &str) -> String {
    format!("{wal_base_url}/{GLOBAL_MANIFEST_FILE}")
}

/// URL of the global manifest's checkpoint under `wal_base_url`. The one
/// composer of that key.
pub fn global_checkpoint_url(wal_base_url: &str) -> String {
    format!("{wal_base_url}/{GLOBAL_CHECKPOINT_FILE}")
}

/// URL of the manifest segment covering LSNs `min_lsn..=max_lsn` under
/// `wal_base_url`. The one composer of that key.
pub fn manifest_segment_url(wal_base_url: &str, min_lsn: u64, max_lsn: u64) -> String {
    format!(
        "{wal_base_url}/{MANIFEST_SEGMENT_PREFIX}{min_lsn:0width$}_{max_lsn:0width$}{MANIFEST_SEGMENT_SUFFIX}",
        width = MANIFEST_LSN_WIDTH
    )
}

/// URL of a change of the status of entries in `min_lsn..=max_lsn`. Each has a
/// name of its own: an entry keeps its LSN, so the range alone is the name of
/// the segment that holds it.
fn status_update_url(wal_base_url: &str, min_lsn: u64, max_lsn: u64) -> String {
    let segment = manifest_segment_url(wal_base_url, min_lsn, max_lsn);
    let stem = segment.trim_end_matches(MANIFEST_SEGMENT_SUFFIX);
    let id = uuid::Uuid::new_v4().simple();
    format!("{stem}_{id}{MANIFEST_SEGMENT_SUFFIX}")
}

/// Which of the global manifest's objects a key is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlobalManifestKey {
    /// `global_manifest.log`
    Log,
    /// `manifest_{min:020}_{max:020}.jsonl`
    Segment { min_lsn: u64, max_lsn: u64 },
    /// `manifest_{min:020}_{max:020}_{id}.jsonl`
    StatusUpdate { min_lsn: u64, max_lsn: u64 },
    /// `checkpoint.state`
    Checkpoint,
}

impl GlobalManifestKey {
    /// The lowest and the highest LSN of a segment's or a status update's entries.
    fn lsns(self) -> Option<(u64, u64)> {
        match self {
            Self::Segment { min_lsn, max_lsn } | Self::StatusUpdate { min_lsn, max_lsn } => {
                Some((min_lsn, max_lsn))
            }
            Self::Log | Self::Checkpoint => None,
        }
    }
}

/// Inverse of [`global_manifest_log_url`], [`manifest_segment_url`],
/// [`status_update_url`] and [`global_checkpoint_url`] for a key taken relative
/// to the WAL base. `None` for anything else: a near miss in any of the names, an LSN
/// not padded to twenty digits, a non-digit, a key below any of them. The
/// global manifest records every collection's LSN range and names no tenant;
/// all of them are the server's own (TD-METERDIR-1 step 12).
pub fn parse_global_manifest_key(key: &str) -> Option<GlobalManifestKey> {
    if key == GLOBAL_MANIFEST_FILE {
        return Some(GlobalManifestKey::Log);
    }
    if key == GLOBAL_CHECKPOINT_FILE {
        return Some(GlobalManifestKey::Checkpoint);
    }
    let body = key
        .strip_prefix(MANIFEST_SEGMENT_PREFIX)?
        .strip_suffix(MANIFEST_SEGMENT_SUFFIX)?;
    let (min_lsn, rest) = body.split_once('_')?;
    let min_lsn = parse_padded_lsn(min_lsn)?;
    match rest.split_once('_') {
        None => Some(GlobalManifestKey::Segment {
            min_lsn,
            max_lsn: parse_padded_lsn(rest)?,
        }),
        Some((max_lsn, id)) => (id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit()))
            .then(|| parse_padded_lsn(max_lsn))
            .flatten()
            .map(|max_lsn| GlobalManifestKey::StatusUpdate { min_lsn, max_lsn }),
    }
}

/// An LSN exactly as the segment name pads it: twenty ASCII digits.
fn parse_padded_lsn(text: &str) -> Option<u64> {
    (text.len() == MANIFEST_LSN_WIDTH && text.bytes().all(|b| b.is_ascii_digit()))
        .then(|| text.parse().ok())
        .flatten()
}

/// Configuration for the global manifest service
#[derive(Debug, Clone)]
pub struct GlobalManifestServiceConfig {
    /// Batch writes every N milliseconds
    pub batch_interval_ms: u64,

    /// Maximum batch size before forcing a write
    pub max_batch_size: usize,

    /// Channel buffer size for append requests
    pub channel_buffer_size: usize,
}

impl Default for GlobalManifestServiceConfig {
    fn default() -> Self {
        Self {
            batch_interval_ms: 100,     // Write every 100ms
            max_batch_size: 1000,       // Or when 1000 entries accumulated
            channel_buffer_size: 10000, // Can buffer 10k pending entries
        }
    }
}

/// Request sent to the background manifest worker.
///
/// Issue #1126 (L1): the worker batches appends (write-behind), so readers of
/// `entries` could race in-flight appends — a shutdown flush inside the
/// batching window under-marked the freshest batch, leaving live WAL files
/// that the next boot re-materialized as duplicate `L0_recovery_*` segments.
/// `Barrier` lets a caller force the worker to drain its pending batch and
/// ack, making "append happened-before lookup" enforceable.
#[derive(Debug)]
enum AppendRequest {
    Append {
        entry: GlobalManifestEntry,
        /// Optional response channel for synchronous append
        response: Option<tokio::sync::oneshot::Sender<Result<()>>>,
    },
    /// Flush the worker's pending batch, then ack. Never enters the batch.
    Barrier(tokio::sync::oneshot::Sender<()>),
}

/// A segment that is to be written, as it will be written: a write whose answer
/// was lost is repeated with the same name and the same bytes.
struct PendingSegment {
    url: String,
    content: Vec<u8>,
    /// The lowest and highest LSN of the entries in it.
    lsns: (u64, u64),
    waiting: Vec<tokio::sync::oneshot::Sender<Result<()>>>,
}

/// What the background worker still has to write.
#[derive(Default)]
struct Backlog {
    segments: std::collections::VecDeque<PendingSegment>,
    failures: u32,
    retry_at: Option<tokio::time::Instant>,
}

impl Backlog {
    fn may_try(&self) -> bool {
        self.retry_at
            .is_none_or(|at| tokio::time::Instant::now() >= at)
    }

    /// Try again later: 0.2 s after the first failure, at most 5 s.
    fn failed(&mut self) {
        self.failures = self.failures.saturating_add(1);
        let wait = Duration::from_millis(100 << self.failures.min(6)).min(Duration::from_secs(5));
        self.retry_at = Some(tokio::time::Instant::now() + wait);
    }
}

/// The name of a segment is taken by other entries.
#[derive(Debug, thiserror::Error)]
#[error(
    "the WAL manifest segment {url} exists with other entries: another server writes to this manifest"
)]
struct SegmentTaken {
    url: String,
}

/// The manifest service of one engine, for all of its collections
pub struct GlobalManifestService {
    /// Configuration
    config: GlobalManifestServiceConfig,

    /// Filesystem factory for I/O
    filesystem_factory: Arc<crate::storage::persistence::filesystem::FilesystemFactory>,

    /// Base WAL directory
    wal_base_url: String,

    /// In-memory manifest entries (sorted by LSN)
    entries: Arc<RwLock<Vec<GlobalManifestEntry>>>,

    /// Latest checkpoint
    latest_checkpoint: Arc<RwLock<Option<GlobalCheckpoint>>>,

    /// Global LSN allocator
    lsn_allocator: Arc<GlobalLsnAllocator>,

    /// Append request channel (sender half)
    append_tx: mpsc::Sender<AppendRequest>,

    /// Background worker handle
    worker_handle: Arc<Mutex<Option<tokio::task::JoinHandle<()>>>>,
}

/// The manifest serves all collections. Scope each physical operation where
/// it runs, including writes performed by the independent batching task.
async fn manifest_io<F: std::future::Future>(work: F) -> F::Output {
    crate::observability::io_trace::instrument_operator("wal_manifest_log", "bg:wal_manifest", work)
        .await
}

impl GlobalManifestService {
    /// Create a new global manifest service
    pub async fn new(
        config: GlobalManifestServiceConfig,
        filesystem_factory: Arc<crate::storage::persistence::filesystem::FilesystemFactory>,
        wal_base_url: String,
    ) -> Result<Arc<Self>> {
        info!("🌐 Initializing GlobalManifestService at {}", wal_base_url);

        // Create append channel
        let (append_tx, append_rx) = mpsc::channel(config.channel_buffer_size);

        let service = Arc::new(Self {
            config: config.clone(),
            filesystem_factory: filesystem_factory.clone(),
            wal_base_url: wal_base_url.clone(),
            entries: Arc::new(RwLock::new(Vec::new())),
            latest_checkpoint: Arc::new(RwLock::new(None)),
            lsn_allocator: Arc::new(GlobalLsnAllocator::new(1)),
            append_tx,
            worker_handle: Arc::new(Mutex::new(None)),
        });

        // Load existing manifest from disk
        manifest_io(service.load_from_disk()).await?;

        // Start background worker
        service.start_background_worker(append_rx).await;

        info!(
            "✅ GlobalManifestService started with {} existing entries",
            service.entries.read().await.len()
        );

        Ok(service)
    }

    /// Start the background worker for batched writes
    async fn start_background_worker(
        self: &Arc<Self>,
        mut append_rx: mpsc::Receiver<AppendRequest>,
    ) {
        let service = Arc::clone(self);
        let config = self.config.clone();

        let handle = tokio::spawn(async move {
            info!("🔄 GlobalManifest background worker started");

            let mut write_interval = interval(Duration::from_millis(config.batch_interval_ms));
            let mut batch: Vec<AppendRequest> = Vec::new();
            let mut backlog = Backlog::default();

            loop {
                tokio::select! {
                    // Receive append requests
                    Some(request) = append_rx.recv() => {
                        match request {
                            AppendRequest::Barrier(ack) => {
                                // Issue #1126 L1: everything queued ahead of the
                                // barrier is in memory; try to write it too.
                                service.write_batch(&mut batch, &mut backlog).await;
                                let _ = ack.send(());
                            }
                            AppendRequest::Append { entry, response } => {
                                service.remember(&entry).await;
                                batch.push(AppendRequest::Append { entry, response });

                                // Force write if batch is full
                                if batch.len() >= config.max_batch_size {
                                    service.write_batch(&mut batch, &mut backlog).await;
                                }
                            }
                        }
                    }

                    // Periodic batch write
                    _ = write_interval.tick() => {
                        if backlog.may_try() {
                            service.write_batch(&mut batch, &mut backlog).await;
                        }
                    }

                    // Channel closed
                    else => {
                        info!("📛 GlobalManifest worker shutting down");
                        service.write_batch(&mut batch, &mut backlog).await;
                        break;
                    }
                }
            }

            info!("✅ GlobalManifest background worker stopped");
        });

        *self.worker_handle.lock().await = Some(handle);
    }

    /// Put an entry into memory, in LSN order. Readers see it from here on, also
    /// while its segment is not written.
    async fn remember(&self, entry: &GlobalManifestEntry) {
        let mut entries = self.entries.write().await;
        let at = entries.partition_point(|held| held.global_lsn <= entry.global_lsn);
        entries.insert(at, entry.clone());
    }

    /// Write the batch as one segment, after those that could not be written
    /// before. What fails is kept and written again; only a caller that waits
    /// for its entry learns of the failure at once.
    async fn write_batch(&self, batch: &mut Vec<AppendRequest>, backlog: &mut Backlog) {
        let mut entries = Vec::with_capacity(batch.len());
        let mut waiting = Vec::new();
        for request in batch.drain(..) {
            if let AppendRequest::Append { entry, response } = request {
                entries.push(entry);
                waiting.extend(response);
            }
        }
        if !entries.is_empty() {
            entries.sort_by_key(|entry| entry.global_lsn);
            let (min_lsn, max_lsn) = lsn_range(&entries);
            match manifest_lines(&entries) {
                Ok(content) => backlog.segments.push_back(PendingSegment {
                    url: manifest_segment_url(&self.wal_base_url, min_lsn, max_lsn),
                    content,
                    lsns: (min_lsn, max_lsn),
                    waiting,
                }),
                Err(error) => {
                    error!(
                        "WAL manifest entries {min_lsn} to {max_lsn} are not written: {error:#}"
                    );
                    answer(&mut waiting, Some(&error));
                }
            }
        }
        while let Some(segment) = backlog.segments.front_mut() {
            let mut written = manifest_io(self.write_segment(&segment.url, &segment.content)).await;
            // A log file that was acknowledged is named by an entry until its flush removes
            // it, so the entries take a name of their own, which loading merges by batch.
            if let Err(error) = &written
                && error.is::<SegmentTaken>()
            {
                error!("{error}");
                let (min_lsn, max_lsn) = segment.lsns;
                segment.url = status_update_url(&self.wal_base_url, min_lsn, max_lsn);
                written = manifest_io(self.write_segment(&segment.url, &segment.content)).await;
            }
            answer(&mut segment.waiting, written.as_ref().err());
            match written {
                Ok(()) => {
                    backlog.failures = 0;
                    backlog.retry_at = None;
                }
                Err(error) => {
                    error!(
                        "{} WAL manifest segment(s) wait to be written: {error:#}",
                        backlog.segments.len()
                    );
                    backlog.failed();
                    return;
                }
            }
            backlog.segments.pop_front();
        }
    }

    /// Record a changed status of entries. The entries' own segments stay as
    /// they are; loading takes the later status.
    async fn write_status_update(&self, changed: &[GlobalManifestEntry]) -> Result<()> {
        let (min_lsn, max_lsn) = lsn_range(changed);
        let url = status_update_url(&self.wal_base_url, min_lsn, max_lsn);
        manifest_io(self.write_segment(&url, &manifest_lines(changed)?)).await
    }

    /// Write one segment. On a store that honours a create-only write, a segment is never
    /// replaced: when its name is taken, this write has been done before, or somebody else
    /// holds the name. A store that does not honour it replaces it, so there is one
    /// writer of a manifest at a time there (TD-WAL-8; the changelog's known limit on
    /// such stores says the same of a table).
    async fn write_segment(&self, url: &str, content: &[u8]) -> Result<()> {
        use crate::storage::persistence::filesystem::FilesystemError;
        let fs = self.filesystem_factory.get_filesystem(&self.wal_base_url)?;
        let strategy = crate::storage::persistence::filesystem::write_strategy::WriteStrategyFactory
            ::create_metadata_strategy(&*fs, None)?;
        let options = strategy.create_file_options(&*fs, url)?;
        match fs
            .write_if_absent(url, content, Some(options.clone()))
            .await
        {
            Ok(()) => {}
            Err(FilesystemError::AlreadyExists(_)) => {
                let held = fs
                    .read(url)
                    .await
                    .with_context(|| format!("cannot read the WAL manifest segment {url}"))?;
                if held != content {
                    // A local write that was cut short leaves its beginning.
                    if !content.starts_with(&held) {
                        return Err(SegmentTaken {
                            url: url.to_string(),
                        }
                        .into());
                    }
                    fs.write_atomic(url, content, Some(options))
                        .await
                        .with_context(|| {
                            format!("cannot complete the WAL manifest segment {url}")
                        })?;
                }
            }
            Err(error) => {
                return Err(error)
                    .with_context(|| format!("cannot write the WAL manifest segment {url}"));
            }
        }
        // A no-op on object stores. A failure leaves the segment to be written again.
        fs.sync_file(url)
            .await
            .with_context(|| format!("cannot sync the WAL manifest segment {url}"))?;
        Ok(())
    }

    /// The manifest's segments, by name.
    async fn list_segments(&self) -> Result<Vec<String>> {
        let fs = self.filesystem_factory.get_filesystem(&self.wal_base_url)?;
        let mut segments: Vec<String> = list_or_empty(&*fs, &self.wal_base_url)
            .await?
            .into_iter()
            .map(|entry| entry.url)
            .filter(|url| manifest_key(url).is_some_and(|key| key.lsns().is_some()))
            .collect();
        segments.sort(); // The LSNs are padded with zeros.
        Ok(segments)
    }

    /// Get the global manifest URL
    fn global_manifest_url(&self) -> String {
        global_manifest_log_url(&self.wal_base_url)
    }

    /// Load manifest from disk
    ///
    /// Unified approach: Reads all manifest_*.jsonl files (sorted by LSN)
    /// Works consistently for local, S3, Azure, GCS storage
    async fn load_from_disk(&self) -> Result<()> {
        trace!("🔍 : Loading manifest from: {}", self.wal_base_url);
        let fs = self.filesystem_factory.get_filesystem(&self.wal_base_url)?;
        trace!("🔍 : Got filesystem for manifest");

        let manifest_files = self.list_segments().await?;

        if manifest_files.is_empty() {
            info!("📝 No existing manifest segments found, starting fresh");
            return Ok(());
        }

        info!("📂 Loading {} manifest segments", manifest_files.len());

        let mut entries = Vec::new();
        let mut max_lsn = 0u64;

        for file_url in &manifest_files {
            let data = fs
                .read(file_url)
                .await
                .with_context(|| format!("cannot read the WAL manifest segment {file_url}"))?;
            // Also when the last line was cut off: an LSN is not used twice.
            let lsns = manifest_key(file_url).and_then(|key| key.lsns());
            max_lsn = max_lsn.max(lsns.map_or(0, |(_, max)| max));

            let mut lines = data.split(|b| *b == b'\n').zip(1..).peekable();
            while let Some((line, number)) = lines.next() {
                if line.is_empty() {
                    continue;
                }

                match serde_json::from_slice::<GlobalManifestEntry>(line) {
                    Ok(entry) => {
                        max_lsn = max_lsn.max(entry.global_lsn);
                        entries.push(entry);
                    }
                    // No line end after it: an interrupted write leaves that on a local disk,
                    // and its caller got no answer. An object is stored whole or not at all.
                    Err(e) if file_url.starts_with("file://") && lines.peek().is_none() => {
                        warn!("{file_url}: line {number} is cut off by an interrupted write: {e}");
                    }
                    // It may say that a batch is flushed or rolled back. Without it, that
                    // batch would be written again.
                    Err(e) => anyhow::bail!(
                        "line {number} of the WAL manifest segment {file_url} cannot be read: \
                         {e}. What to do: {UNREADABLE_WAL_PAGE}"
                    ),
                }
            }
        }

        // Sort by global LSN
        entries.sort_by_key(|e| e.global_lsn);

        // Deduplicate: For same batch_id, keep entry with highest LSN (latest status)
        let mut deduped: std::collections::HashMap<String, GlobalManifestEntry> =
            std::collections::HashMap::new();
        for entry in entries {
            deduped
                .entry(entry.batch_id.clone())
                .and_modify(|existing| {
                    if should_replace_manifest_entry(existing, &entry) {
                        *existing = entry.clone();
                    }
                })
                .or_insert(entry);
        }

        let final_entries: Vec<GlobalManifestEntry> = deduped.into_values().collect();
        let mut sorted_entries = final_entries;
        sorted_entries.sort_by_key(|e| e.global_lsn);

        info!(
            "✅ Loaded {} unique manifest entries (after deduplication)",
            sorted_entries.len()
        );

        *self.entries.write().await = sorted_entries;

        // Set next LSN
        self.lsn_allocator.set_next(max_lsn + 1).await;

        info!("✅ Next LSN: {}", max_lsn + 1);

        // Load checkpoint
        self.load_checkpoint().await?;

        // Reaped entries must STAY reaped across restarts. Segment cleanup
        // deletes only segments whose max LSN is below the watermark, but a
        // surviving status-update segment (written at a later LSN) can still
        // carry records for entries the reaper removed — which resurrected
        // them here as Flushed. Apply the reaper's exact retention predicate
        // at load so the rewritten manifest + checkpoint stay authoritative.
        if let Some(checkpoint) = self.latest_checkpoint.read().await.clone() {
            let mut entries = self.entries.write().await;
            let before = entries.len();
            entries.retain(|e| {
                e.global_lsn >= checkpoint.safe_to_delete_before_lsn
                    || e.status == WalEntryStatus::Active
            });
            let dropped = before - entries.len();
            if dropped > 0 {
                info!(
                    "🧹 Dropped {} pre-checkpoint entries resurrected by surviving segments",
                    dropped
                );
            }
        }

        Ok(())
    }

    /// Load checkpoint from disk
    async fn load_checkpoint(&self) -> Result<()> {
        let url = global_checkpoint_url(&self.wal_base_url);
        let fs = self.filesystem_factory.get_filesystem(&url)?;

        if !fs.exists(&url).await? {
            debug!("No existing checkpoint found");
            return Ok(());
        }

        let data = fs.read(&url).await.context("Failed to read checkpoint")?;

        let checkpoint: GlobalCheckpoint =
            serde_json::from_slice(&data).context("Failed to parse checkpoint")?;

        *self.latest_checkpoint.write().await = Some(checkpoint.clone());

        info!(
            "✅ Loaded checkpoint {} at LSN {}",
            checkpoint.checkpoint_id, checkpoint.checkpoint_lsn
        );

        Ok(())
    }

    /// Append an entry asynchronously (the LSN is allocated synchronously; the
    /// entry is persisted by the background worker). Returns the allocated durable
    /// `global_lsn` — TD-DELVEC-1 WI-5 P0 keys deletion-vector bits on this LSN so
    /// the DV generation shares the read side's `snapshot_lsn` number space
    /// (correct MVCC) and is recoverable.
    pub async fn append_async(&self, mut entry: GlobalManifestEntry) -> Result<u64> {
        // Allocate global LSN
        entry.global_lsn = self.lsn_allocator.allocate().await;
        let global_lsn = entry.global_lsn;

        // Send to background worker (non-blocking)
        self.append_tx
            .send(AppendRequest::Append {
                entry,
                response: None,
            })
            .await
            .context("Failed to send append request")?;

        Ok(global_lsn)
    }

    /// Append an entry synchronously (waits for disk write)
    pub async fn append_sync(&self, mut entry: GlobalManifestEntry) -> Result<()> {
        // Allocate global LSN
        entry.global_lsn = self.lsn_allocator.allocate().await;

        // Create response channel
        let (tx, rx) = tokio::sync::oneshot::channel();

        // Send to background worker
        self.append_tx
            .send(AppendRequest::Append {
                entry,
                response: Some(tx),
            })
            .await
            .context("Failed to send append request")?;

        // Wait for response
        rx.await.context("Failed to receive append response")?
    }

    /// Get all entries for a collection
    pub async fn get_collection_entries(&self, collection_id: &str) -> Vec<GlobalManifestEntry> {
        let entries = self.entries.read().await;
        entries
            .iter()
            .filter(|e| e.collection_id == collection_id)
            .cloned()
            .collect()
    }

    /// Get all active entries
    pub async fn get_active_entries(&self) -> Vec<GlobalManifestEntry> {
        let entries = self.entries.read().await;
        entries
            .iter()
            .filter(|e| e.status == WalEntryStatus::Active)
            .cloned()
            .collect()
    }

    /// Get all entries sorted by LSN
    pub async fn get_all_entries(&self) -> Vec<GlobalManifestEntry> {
        self.entries.read().await.clone()
    }

    /// Get the LSN allocator
    pub fn lsn_allocator(&self) -> Arc<GlobalLsnAllocator> {
        self.lsn_allocator.clone()
    }

    /// Get the latest checkpoint
    pub async fn get_latest_checkpoint(&self) -> Option<GlobalCheckpoint> {
        self.latest_checkpoint.read().await.clone()
    }

    /// Issue #1126 L1: drain the worker's write-behind queue so every append
    /// enqueued before this call is visible in `entries`. Errors are swallowed:
    /// a gone worker means the channel is closed and nothing is pending.
    pub async fn drain_pending(&self) {
        let (tx, rx) = tokio::sync::oneshot::channel();
        if self
            .append_tx
            .send(AppendRequest::Barrier(tx))
            .await
            .is_ok()
        {
            let _ = rx.await;
        }
    }

    /// Give the active entries that `chosen` names another status: in the
    /// manifest first, then in memory. After a failure both are as before, and
    /// the call can be repeated.
    async fn change_status(
        &self,
        status: WalEntryStatus,
        chosen: impl Fn(&GlobalManifestEntry) -> bool,
    ) -> Result<usize> {
        let chosen =
            |entry: &GlobalManifestEntry| entry.status == WalEntryStatus::Active && chosen(entry);
        let mut changed: Vec<GlobalManifestEntry> = self
            .entries
            .read()
            .await
            .iter()
            .filter(|entry| chosen(entry))
            .cloned()
            .collect();
        if changed.is_empty() {
            return Ok(0);
        }
        for entry in &mut changed {
            entry.status = status;
        }
        self.write_status_update(&changed).await?;
        let written: std::collections::HashSet<(u64, &str)> = changed
            .iter()
            .map(|entry| (entry.global_lsn, entry.batch_id.as_str()))
            .collect();
        for entry in self.entries.write().await.iter_mut() {
            if written.contains(&(entry.global_lsn, entry.batch_id.as_str())) {
                entry.status = status;
            }
        }
        Ok(changed.len())
    }

    /// Mark entries as flushed
    ///
    /// Cloud-optimized: Writes status update as new manifest segment
    /// instead of editing existing files (append-only for S3/Azure/GCS)
    pub async fn mark_flushed(&self, batch_ids: &[String]) -> Result<()> {
        // Issue #1126 L1: the append path is write-behind; without this
        // barrier a flush racing the batching window under-marks the
        // freshest batch → leftover WAL → duplicate L0_recovery segments
        // on the next boot.
        self.drain_pending().await;

        // Batch-id membership as a set (was: a linear scan per manifest
        // entry on every flush acknowledgement).
        let batch_id_set: std::collections::HashSet<&String> = batch_ids.iter().collect();

        let marked = self
            .change_status(WalEntryStatus::Flushed, |entry| {
                batch_id_set.contains(&entry.batch_id)
            })
            .await?;
        if marked > 0 {
            info!("✅ Marked {marked} entries as Flushed");
        }

        Ok(())
    }

    /// Mark entries as flushed AND delete the actual WAL files from disk
    ///
    /// This is the safe pattern: mark as flushed first, then delete files.
    /// If deletion fails, the entry is already marked as flushed so we won't
    /// try to recover it again on restart.
    pub async fn mark_flushed_and_delete_files(&self, batch_ids: &[String]) -> Result<usize> {
        if batch_ids.is_empty() {
            return Ok(0);
        }

        // Issue #1126 L1: drain the write-behind queue BEFORE the lookup —
        // otherwise a batch appended moments ago is invisible here, its WAL
        // file survives, and the next boot re-materializes it as a duplicate
        // L0_recovery segment.
        self.drain_pending().await;

        // Batch-id membership as a set (was: a linear scan per manifest entry).
        let batch_id_set: std::collections::HashSet<&String> = batch_ids.iter().collect();

        // Collect file URLs before marking as flushed (need Active status entries)
        let file_urls: Vec<String> = {
            let entries = self.entries.read().await;
            entries
                .iter()
                .filter(|e| {
                    batch_id_set.contains(&e.batch_id) && e.status == WalEntryStatus::Active
                })
                .map(|e| {
                    // Construct full file URL from storage_url + file_path
                    format!("{}/{}", e.storage_url.trim_end_matches('/'), e.file_path)
                })
                .collect()
        };

        if file_urls.is_empty() {
            debug!(
                "🔍 No active WAL files found for batch IDs: {:?}",
                batch_ids
            );
            return Ok(0);
        }

        // Mark as flushed first (CRITICAL: must happen before file deletion)
        self.mark_flushed(batch_ids).await?;

        // Now delete the actual WAL files
        let mut deleted_count = 0;
        for file_url in &file_urls {
            match self.filesystem_factory.get_filesystem(file_url) {
                Ok(fs) => {
                    match fs.delete(file_url).await {
                        Ok(_) => {
                            debug!("🗑️ Deleted WAL file: {}", file_url);
                            deleted_count += 1;
                        }
                        Err(e) => {
                            // File deletion failed, but entry is already marked as flushed
                            // This is safe - file will be orphaned but won't be recovered
                            warn!(
                                "⚠️ Failed to delete WAL file {} (already marked flushed): {}",
                                file_url, e
                            );
                        }
                    }
                }
                Err(e) => {
                    warn!(
                        "⚠️ Failed to get filesystem for WAL file {}: {}",
                        file_url, e
                    );
                }
            }
        }

        info!(
            "🧹 Deleted {}/{} WAL files after flush (batch IDs: {})",
            deleted_count,
            file_urls.len(),
            batch_ids.len()
        );

        Ok(deleted_count)
    }

    /// Rewrite the entire manifest (used after status updates).
    /// Uses write_atomic (temp file + rename) to prevent corruption if the process
    /// crashes mid-write. A direct truncate+write would leave an empty or partial file.
    async fn rewrite_manifest(&self) -> Result<()> {
        let entries = self.entries.read().await;

        let url = self.global_manifest_url();
        let fs = self.filesystem_factory.get_filesystem(&url)?;

        let mut buf = Vec::new();
        for entry in entries.iter() {
            let mut line =
                serde_json::to_vec(entry).context("Failed to serialize manifest entry")?;
            line.push(b'\n');
            buf.extend_from_slice(&line);
        }

        let strategy = crate::storage::persistence::filesystem::write_strategy::WriteStrategyFactory
            ::create_metadata_strategy(&*fs, None)?;
        let opts = strategy.create_file_options(&*fs, &url)?;
        fs.write_atomic(&url, &buf, Some(opts))
            .await
            .context("Failed to rewrite global manifest")?;

        fs.sync_file(&url)
            .await
            .context("Failed to sync the rewritten global manifest")?;

        info!("✅ Rewrote global manifest with {} entries", entries.len());

        Ok(())
    }

    /// Create a new checkpoint
    pub async fn create_checkpoint(&self) -> Result<GlobalCheckpoint> {
        let entries = self.entries.read().await;

        // Get the latest checkpoint ID
        let checkpoint_id = {
            let latest = self.latest_checkpoint.read().await;
            latest.as_ref().map_or(1, |c| c.checkpoint_id + 1)
        };

        // Find the highest flushed LSN
        let checkpoint_lsn = entries
            .iter()
            .filter(|e| e.status == WalEntryStatus::Flushed)
            .map(|e| e.global_lsn)
            .max()
            .unwrap_or(0);

        // Group by collection
        let mut collection_map: std::collections::HashMap<String, CheckpointCollectionState> =
            std::collections::HashMap::new();
        for entry in entries.iter() {
            if entry.status == WalEntryStatus::Flushed && entry.global_lsn <= checkpoint_lsn {
                collection_map
                    .entry(entry.collection_id.clone())
                    .and_modify(|state| {
                        state.last_flushed_lsn = state.last_flushed_lsn.max(entry.global_lsn);
                        state.vector_count += entry.vector_count;
                    })
                    .or_insert(CheckpointCollectionState {
                        collection_id: entry.collection_id.clone(),
                        last_flushed_lsn: entry.global_lsn,
                        vector_count: entry.vector_count,
                    });
            }
        }

        let checkpoint = GlobalCheckpoint {
            checkpoint_id,
            checkpoint_lsn,
            timestamp_ms: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_millis() as u64)
                .unwrap_or(0),
            collections: collection_map.into_values().collect(),
            safe_to_delete_before_lsn: checkpoint_lsn,
        };

        drop(entries);

        // Save checkpoint to disk
        manifest_io(self.save_checkpoint(&checkpoint)).await?;

        // Update in-memory checkpoint
        *self.latest_checkpoint.write().await = Some(checkpoint.clone());

        info!(
            "✅ Created checkpoint {} at LSN {}",
            checkpoint.checkpoint_id, checkpoint.checkpoint_lsn
        );

        Ok(checkpoint)
    }

    /// Save checkpoint to disk
    async fn save_checkpoint(&self, checkpoint: &GlobalCheckpoint) -> Result<()> {
        let url = global_checkpoint_url(&self.wal_base_url);
        let fs = self.filesystem_factory.get_filesystem(&url)?;

        let data =
            serde_json::to_vec_pretty(checkpoint).context("Failed to serialize checkpoint")?;

        let strategy = crate::storage::persistence::filesystem::write_strategy::WriteStrategyFactory
            ::create_metadata_strategy(&*fs, None)?;
        let opts = strategy.create_file_options(&*fs, &url)?;
        fs.write(&url, &data, Some(opts))
            .await
            .context("Failed to write checkpoint")?;

        fs.sync_file(&url)
            .await
            .context("Failed to sync the checkpoint")?;

        Ok(())
    }

    /// Clean up old WAL entries that have been checkpointed
    pub async fn cleanup_checkpointed_entries(&self) -> Result<usize> {
        let checkpoint = match self.latest_checkpoint.read().await.clone() {
            Some(cp) => cp,
            None => {
                debug!("No checkpoint exists, skipping cleanup");
                return Ok(0);
            }
        };

        let mut entries = self.entries.write().await;
        let original_count = entries.len();

        // Remove entries that are checkpointed and can be safely deleted
        entries.retain(|e| {
            e.global_lsn >= checkpoint.safe_to_delete_before_lsn
                || e.status == WalEntryStatus::Active
        });

        let removed_count = original_count - entries.len();
        drop(entries);

        if removed_count > 0 {
            manifest_io(async {
                self.rewrite_manifest().await?;
                self.cleanup_old_manifest_segments(checkpoint.safe_to_delete_before_lsn)
                    .await
            })
            .await?;

            info!("🧹 Cleaned up {} checkpointed WAL entries", removed_count);
        }

        Ok(removed_count)
    }

    /// Delete the segments whose entries are all below `safe_to_delete_before_lsn`, and
    /// the status updates that no remaining segment needs: without its update, an entry
    /// of a segment that stays would be active again. A file whose range holds an entry that
    /// is still active stays too: loading reads these files alone, and a log file that was
    /// acknowledged is named by an entry until its flush removes it.
    async fn cleanup_old_manifest_segments(&self, safe_to_delete_before_lsn: u64) -> Result<()> {
        let fs = self.filesystem_factory.get_filesystem(&self.wal_base_url)?;
        // Listed before the active entries are read: the worker remembers an entry and then
        // writes its file, so whatever the list shows is in the set.
        let files = self.list_segments().await?;
        let active: std::collections::BTreeSet<u64> = self
            .entries
            .read()
            .await
            .iter()
            .filter(|entry| entry.status == WalEntryStatus::Active)
            .map(|entry| entry.global_lsn)
            .collect();
        let mut updates = Vec::new();
        let mut needed_from = safe_to_delete_before_lsn;
        let mut deleted_count = 0;
        for url in files {
            let Some(key) = manifest_key(&url) else {
                continue;
            };
            let Some((min_lsn, max_lsn)) = key.lsns() else {
                continue;
            };
            if active.range(min_lsn..=max_lsn).next().is_some() {
                needed_from = needed_from.min(min_lsn);
            } else if matches!(key, GlobalManifestKey::StatusUpdate { .. }) {
                updates.push((url, max_lsn));
            } else if max_lsn < safe_to_delete_before_lsn && delete_segment(&*fs, &url).await {
                deleted_count += 1;
            } else {
                needed_from = needed_from.min(min_lsn);
            }
        }
        for (url, max_lsn) in updates {
            if max_lsn < needed_from && delete_segment(&*fs, &url).await {
                deleted_count += 1;
            }
        }

        if deleted_count > 0 {
            info!("🧹 Deleted {} old manifest segments", deleted_count);
        }

        Ok(())
    }

    // ========================================================================
    // PITR (Point-in-Time Recovery) Support Methods
    // ========================================================================

    /// Get the current LSN (last allocated LSN, or 0 if none allocated)
    pub async fn current_lsn(&self) -> u64 {
        let next = self.lsn_allocator.current().await;
        next.saturating_sub(1)
    }

    /// Get all entries up to (and including) a specific LSN
    pub async fn get_entries_up_to_lsn(&self, target_lsn: u64) -> Vec<GlobalManifestEntry> {
        let entries = self.entries.read().await;
        entries
            .iter()
            .filter(|e| e.global_lsn <= target_lsn)
            .cloned()
            .collect()
    }

    /// Get all entries in a LSN range [start_lsn, end_lsn] (inclusive)
    pub async fn get_entries_between_lsn(
        &self,
        start_lsn: u64,
        end_lsn: u64,
    ) -> Vec<GlobalManifestEntry> {
        let entries = self.entries.read().await;
        entries
            .iter()
            .filter(|e| e.global_lsn >= start_lsn && e.global_lsn <= end_lsn)
            .cloned()
            .collect()
    }

    /// Mark all entries after a given LSN as rolled back (for PITR)
    ///
    /// This is used during point-in-time recovery to mark entries that should
    /// not be recovered. Returns the number of entries marked.
    pub async fn mark_entries_after_lsn_rolled_back(&self, target_lsn: u64) -> Result<usize> {
        let marked_count = self
            .change_status(WalEntryStatus::RolledBack, |entry| {
                entry.global_lsn > target_lsn
            })
            .await?;
        if marked_count > 0 {
            info!(
                "📛 PITR: Marked {} entries after LSN {} as RolledBack",
                marked_count, target_lsn
            );
        }

        Ok(marked_count)
    }

    /// Get entries that need to be replayed for a PITR recovery
    ///
    /// Returns active entries between current state and target LSN,
    /// sorted by LSN for replay order.
    pub async fn get_entries_for_pitr_replay(
        &self,
        current_lsn: u64,
        target_lsn: u64,
    ) -> Vec<GlobalManifestEntry> {
        let entries = self.entries.read().await;

        // For forward replay: current_lsn < target_lsn
        // For rollback: current_lsn > target_lsn (return empty, handled separately)
        if current_lsn >= target_lsn {
            return Vec::new();
        }

        let mut replay_entries: Vec<_> = entries
            .iter()
            .filter(|e| {
                e.global_lsn > current_lsn
                    && e.global_lsn <= target_lsn
                    && e.status == WalEntryStatus::Active
            })
            .cloned()
            .collect();

        replay_entries.sort_by_key(|e| e.global_lsn);
        replay_entries
    }

    /// Check if a LSN exists in the manifest
    pub async fn lsn_exists(&self, target_lsn: u64) -> bool {
        let entries = self.entries.read().await;
        entries.iter().any(|e| e.global_lsn == target_lsn)
    }

    /// Find the closest LSN at or before a given timestamp
    pub async fn find_lsn_at_timestamp(&self, timestamp_ms: u64) -> Option<u64> {
        let entries = self.entries.read().await;

        // Find entries at or before the timestamp, get the highest LSN
        entries
            .iter()
            .filter(|e| e.timestamp_ms <= timestamp_ms)
            .map(|e| e.global_lsn)
            .max()
    }

    /// Get entry count by status (for PITR diagnostics)
    pub async fn get_entry_counts_by_status(
        &self,
    ) -> std::collections::HashMap<WalEntryStatus, usize> {
        let entries = self.entries.read().await;
        let mut counts = std::collections::HashMap::new();

        for entry in entries.iter() {
            *counts.entry(entry.status).or_insert(0) += 1;
        }

        counts
    }

    // ========================================================================
    // End PITR Support Methods
    // ========================================================================

    /// Shutdown the service gracefully
    pub async fn shutdown(&self) -> Result<()> {
        debug!("Shutting down GlobalManifestService");

        // Entries that wait are written now, or once more tried to be.
        self.drain_pending().await;

        // Close append channel by dropping the sender
        // This signals the background worker to exit after flushing pending entries
        drop(self.append_tx.clone()); // Close the channel

        // Give worker a moment to process the channel closure
        tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;

        // Wait for background worker to finish with timeout
        if let Some(handle) = self.worker_handle.lock().await.take() {
            // Use timeout to prevent indefinite hang
            match tokio::time::timeout(
                tokio::time::Duration::from_secs(3), // Reduced from 5s to 3s
                handle,
            )
            .await
            {
                Ok(Ok(())) => {
                    debug!("GlobalManifestService worker exited cleanly");
                }
                Ok(Err(e)) => {
                    warn!("GlobalManifestService worker error: {}", e);
                }
                Err(_) => {
                    warn!("GlobalManifestService shutdown timeout - forcing exit");
                    // JoinHandle will be dropped, cancelling the task
                }
            }
        }

        debug!("GlobalManifestService shut down");
        Ok(())
    }
}

/// The lowest and the highest LSN of entries.
fn lsn_range(entries: &[GlobalManifestEntry]) -> (u64, u64) {
    let lsns = || entries.iter().map(|entry| entry.global_lsn);
    (lsns().min().unwrap_or(0), lsns().max().unwrap_or(0))
}

/// Entries as the lines of a segment.
fn manifest_lines(entries: &[GlobalManifestEntry]) -> Result<Vec<u8>> {
    let mut lines = Vec::new();
    for entry in entries {
        serde_json::to_writer(&mut lines, entry).context("Failed to serialize manifest entry")?;
        lines.push(b'\n');
    }
    Ok(lines)
}

/// Which of the manifest's objects a URL names.
fn manifest_key(url: &str) -> Option<GlobalManifestKey> {
    parse_global_manifest_key(url.rsplit('/').next()?)
}

/// Delete a segment. One that stays is deleted by a later clean-up.
async fn delete_segment(fs: &dyn FileSystem, url: &str) -> bool {
    match fs.delete(url).await {
        Ok(()) => {
            debug!("deleted the old WAL manifest segment {url}");
            true
        }
        Err(error) => {
            warn!("cannot delete the old WAL manifest segment {url}: {error}");
            false
        }
    }
}

/// Tell the callers that wait for a segment how its write ended.
fn answer(
    waiting: &mut Vec<tokio::sync::oneshot::Sender<Result<()>>>,
    error: Option<&anyhow::Error>,
) {
    for caller in waiting.drain(..) {
        let _ = caller.send(error.map_or(Ok(()), |error| Err(anyhow::anyhow!("{error:#}"))));
    }
}

fn status_rank(status: WalEntryStatus) -> u8 {
    match status {
        WalEntryStatus::Active => 0,
        WalEntryStatus::Flushed => 1,
        WalEntryStatus::Archived | WalEntryStatus::RolledBack => 2,
    }
}

fn should_replace_manifest_entry(
    existing: &GlobalManifestEntry,
    incoming: &GlobalManifestEntry,
) -> bool {
    incoming.global_lsn > existing.global_lsn
        || (incoming.global_lsn == existing.global_lsn
            && status_rank(incoming.status) > status_rank(existing.status))
}

#[cfg(test)]
mod manifest_status_tests {
    use super::*;
    use crate::storage::persistence::write_ahead_log::BatchId;
    use crate::storage::persistence::write_ahead_log::serialization::SerializationFormat;

    fn entry(status: WalEntryStatus) -> GlobalManifestEntry {
        let mut entry = GlobalManifestEntry::new(
            7,
            "collection".to_string(),
            &BatchId::new(),
            "batch.bcwal".to_string(),
            1,
            1,
            SerializationFormat::Bincode,
            1,
            "file:///tmp".to_string(),
        );
        entry.status = status;
        entry
    }

    #[test]
    fn equal_lsn_flushed_supersedes_active() {
        assert!(should_replace_manifest_entry(
            &entry(WalEntryStatus::Active),
            &entry(WalEntryStatus::Flushed)
        ));
        assert!(!should_replace_manifest_entry(
            &entry(WalEntryStatus::Flushed),
            &entry(WalEntryStatus::Active)
        ));
    }
}

/// Vector Object Economy `FreshnessLsnSource` adapter backed by the
/// global manifest service's LSN allocator.
///
/// The current impl returns the *global* current LSN regardless of the
/// requested `collection_id`. That is a safe over-approximation for the
/// strong-route decision: a watermark advanced past unrelated writes
/// means the planner does at most more delta-merge work, never less
/// correctness. A per-collection cursor can be added later without
/// changing the trait signature.
#[derive(Clone)]
pub struct WalCursorLsnSource {
    manifest: Arc<GlobalManifestService>,
}

impl std::fmt::Debug for WalCursorLsnSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WalCursorLsnSource")
            .field("manifest", &"Arc<GlobalManifestService>")
            .finish()
    }
}

impl WalCursorLsnSource {
    pub fn new(manifest: Arc<GlobalManifestService>) -> Self {
        Self { manifest }
    }
}

#[async_trait::async_trait]
impl crate::storage::engines::sst::object_economy_directory::FreshnessLsnSource
    for WalCursorLsnSource
{
    async fn current_lsn(&self, _collection_id: &str) -> u64 {
        self.manifest.current_lsn().await
    }
}

#[cfg(test)]
mod barrier_tests {
    use super::*;
    use crate::storage::persistence::filesystem::{FilesystemConfig, FilesystemFactory};
    use crate::storage::persistence::write_ahead_log::manifest::types::WalEntryStatus;
    use crate::storage::persistence::write_ahead_log::serialization::SerializationFormat;

    /// Stamped prologue: fresh tempdir-backed local WAL directory + a
    /// filesystem factory over it. Keep the `TempDir` alive for the test's
    /// length.
    async fn tempdir_wal_dir() -> (Arc<FilesystemFactory>, String, tempfile::TempDir) {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let wal_url = format!("file://{}", temp_dir.path().display());
        let fs_factory = Arc::new(
            FilesystemFactory::create(FilesystemConfig::default())
                .await
                .expect("fs factory"),
        );
        (fs_factory, wal_url, temp_dir)
    }

    /// A service over [`tempdir_wal_dir`]'s directory (fresh instance per
    /// call — the restart test opens a second one over the same dir).
    async fn service_for(
        fs_factory: &Arc<FilesystemFactory>,
        wal_url: &str,
    ) -> Arc<GlobalManifestService> {
        GlobalManifestService::new(
            GlobalManifestServiceConfig::default(),
            fs_factory.clone(),
            wal_url.to_string(),
        )
        .await
        .expect("service")
    }

    /// Stamped active-entry fixture for collection `c1`.
    fn active_entry(batch_id: &str, wal_url: &str) -> GlobalManifestEntry {
        GlobalManifestEntry {
            global_lsn: 0, // allocated by append_async
            collection_id: "c1".to_string(),
            batch_id: batch_id.to_string(),
            file_path: format!("c1/wal/{batch_id}.bcwal"),
            storage_url: wal_url.to_string(),
            size_bytes: 42,
            checksum_crc32: 0,
            timestamp_ms: 1,
            format: SerializationFormat::Bincode,
            vector_count: 1,
            status: WalEntryStatus::Active,
            checkpoint_id: None,
        }
    }

    #[tokio::test]
    async fn manifest_io_belongs_to_the_operator_in_the_worker_and_in_a_flush() {
        use crate::storage::persistence::filesystem::test_object_store::{
            RequestKind, TestObjectStore,
        };

        let store = TestObjectStore::new();
        let mut fs = FilesystemFactory::create(FilesystemConfig::default())
            .await
            .unwrap();
        fs.register_test_backend("s3", store.clone());
        let url = "s3://manifest-meter-tests/wal";
        let service = service_for(&Arc::new(fs), url).await;
        crate::observability::io_trace::with_collection_scope(
            Some("wal-caller"),
            "bg:flush",
            async {
                service.append_async(active_entry("a", url)).await.unwrap();
                service.drain_pending().await;
                service.append_sync(active_entry("b", url)).await.unwrap();
                service.mark_flushed(&["a".to_string()]).await.unwrap();
                service.create_checkpoint().await.unwrap();
                store.fail_next_write();
                service
                    .append_sync(active_entry("c", url))
                    .await
                    .expect_err("injected failure");
            },
        )
        .await;
        let requests = store.requests();
        assert_eq!(
            requests
                .iter()
                .filter(|r| r.kind == RequestKind::Put)
                .count(),
            4
        );
        assert!(requests.iter().any(|r| r.kind == RequestKind::FailedUpload));
        let operator = Some(("_operator".to_string(), "wal_manifest_log".to_string()));
        for request in requests {
            assert_eq!(request.owner, operator, "{request:?}");
        }
    }

    /// Issue #1126 L1 regression: an entry appended via the WRITE-BEHIND path
    /// must be visible to `mark_flushed_and_delete_files` immediately — the
    /// drain barrier makes append happen-before the flush-time lookup. Without
    /// the barrier this test flakes/fails whenever the worker's batch window
    /// (batch_interval_ms) hasn't elapsed — which was the restart data-loss
    /// trigger (leftover WAL → duplicate L0_recovery segments on next boot).
    #[tokio::test]
    async fn write_behind_append_visible_to_flush_lookup_without_sleep() {
        let (fs_factory, wal_url, _dir) = tempdir_wal_dir().await;
        let service = service_for(&fs_factory, &wal_url).await;

        let entry = active_entry("b1126", &wal_url);

        // Async (write-behind) append, then IMMEDIATELY mark — no sleep.
        service.append_async(entry).await.expect("append");
        service
            .mark_flushed_and_delete_files(&["b1126".to_string()])
            .await
            .expect("mark+delete");

        let entries = service.get_collection_entries("c1").await;
        assert_eq!(entries.len(), 1, "entry must be visible post-barrier");
        assert_eq!(
            entries[0].status,
            WalEntryStatus::Flushed,
            "freshly appended batch must be marked Flushed, not missed"
        );
    }

    /// TD-DELVEC-1 WI-5 P0: `append_async` returns the durable per-batch
    /// `global_lsn` it allocated (previously a discarded `()`), so the cold-delete
    /// path can key deletion-vector bits on a generation in the read side's
    /// `snapshot_lsn` number space. The LSN is allocated synchronously, monotonic
    /// across appends, and matches `current_lsn`.
    #[tokio::test]
    async fn append_async_returns_durable_global_lsn() {
        let (fs_factory, wal_url, _dir) = tempdir_wal_dir().await;
        let service = service_for(&fs_factory, &wal_url).await;

        let mk_entry = |batch_id: &str| active_entry(batch_id, &wal_url);

        let lsn1 = service
            .append_async(mk_entry("b1"))
            .await
            .expect("append b1");
        let lsn2 = service
            .append_async(mk_entry("b2"))
            .await
            .expect("append b2");
        assert!(
            lsn1 > 0,
            "append_async must return an allocated LSN, got {lsn1}"
        );
        assert!(
            lsn2 > lsn1,
            "returned LSNs must be monotonic: {lsn1} then {lsn2}"
        );
        assert_eq!(
            service.current_lsn().await,
            lsn2,
            "the returned LSN must match the manifest's current_lsn"
        );
    }

    /// WAL-retention slice: the reaper (checkpoint + cleanup) — which
    /// previously had ZERO production callers, so `data/wal` grew one
    /// `manifest_*.jsonl` per append for the life of the data dir — must
    /// (1) drop checkpointed/flushed entries, (2) shrink the on-disk
    /// segment count, and (3) survive a restart without duplicating or
    /// resurrecting entries that appear in both the rewritten manifest and
    /// a surviving segment.
    #[tokio::test]
    async fn reaper_reclaims_segments_and_restart_dedups() {
        let (fs_factory, wal_url, temp_dir) = tempdir_wal_dir().await;
        let count_segments = |dir: &std::path::Path| -> usize {
            std::fs::read_dir(dir)
                .map(|entries| {
                    entries
                        .filter_map(|e| e.ok())
                        .filter(|e| {
                            let name = e.file_name();
                            let name = name.to_string_lossy();
                            name.starts_with("manifest_") && name.ends_with(".jsonl")
                        })
                        .count()
                })
                .unwrap_or(0)
        };

        let mk_entry = |batch_id: &str| active_entry(batch_id, &wal_url);

        {
            let service = service_for(&fs_factory, &wal_url).await;
            // append_sync: one durable segment per append, so the segments
            // land with distinct LSN ranges and the watermark can strand the
            // oldest one (append_async may coalesce all three into a single
            // segment, which then legitimately cannot be reclaimed).
            for id in ["b0", "b1", "b2", "b3"] {
                service.append_sync(mk_entry(id)).await.expect("append");
            }
            // Flush b1 and b2 (their .bcwal files don't exist; deletion of
            // missing files is tolerated), leaving b3 active.
            service
                .mark_flushed_and_delete_files(&["b1".to_string(), "b2".to_string()])
                .await
                .expect("mark+delete");
            let before = count_segments(temp_dir.path());
            // The write-behind worker may coalesce appends into fewer files;
            // the property under test is monotonic growth WITHOUT the reaper
            // and shrinkage WITH it, not an exact per-append count.
            assert!(
                before >= 2,
                "appends + status updates write segments, saw {before}"
            );

            service.create_checkpoint().await.expect("checkpoint");
            let removed = service
                .cleanup_checkpointed_entries()
                .await
                .expect("cleanup");
            // Designed semantics: `safe_to_delete_before_lsn` is the HIGHEST
            // flushed LSN and cleanup retains entries at/above it, so the
            // newest flushed entry (b2) survives as the checkpoint watermark
            // and only strictly-older flushed entries (b1) are reaped.
            assert!(
                removed >= 1,
                "flushed entries below the watermark must be reaped, got {removed}"
            );
            let after = count_segments(temp_dir.path());
            assert!(
                after < before,
                "on-disk manifest segments must shrink ({before} -> {after})"
            );
        }

        // Restart: a fresh service over the same dir must see exactly the one
        // still-active entry — never a duplicate or a resurrected flushed one.
        let reopened = service_for(&fs_factory, &wal_url).await;
        let entries = reopened.get_collection_entries("c1").await;
        assert!(
            entries.iter().any(|e| e.batch_id == "b0"),
            "the active entry below the watermark is gone after restart: {entries:?}"
        );
        let active: Vec<_> = entries
            .iter()
            .filter(|e| e.status == WalEntryStatus::Active)
            .collect();
        assert_eq!(
            active.len(),
            2,
            "b0 and b3 must survive as active: {entries:?}"
        );
        assert_eq!(active[1].batch_id, "b3");
        assert!(
            !entries.iter().any(|e| e.batch_id == "b1"),
            "b1 (below the watermark) must stay reaped after restart: {entries:?}"
        );
        for id in ["b2", "b3"] {
            assert!(
                entries.iter().filter(|e| e.batch_id == id).count() <= 1,
                "no duplicate {id} after reap+restart: {entries:?}"
            );
        }

        // The kept segment goes once its last active entry is flushed.
        let before = count_segments(temp_dir.path());
        reopened
            .mark_flushed_and_delete_files(&["b0".to_string()])
            .await
            .expect("flush b0");
        reopened.create_checkpoint().await.expect("checkpoint");
        reopened
            .cleanup_checkpointed_entries()
            .await
            .expect("cleanup");
        assert!(count_segments(temp_dir.path()) < before);
        let last = service_for(&fs_factory, &wal_url).await;
        let entries = last.get_collection_entries("c1").await;
        assert!(
            !entries
                .iter()
                .any(|e| e.status == WalEntryStatus::Active && e.batch_id == "b0"),
            "{entries:?}"
        );
    }
}

// Deferred: Fix compilation errors - global_manifest renamed to manifest, import paths changed
// #[cfg(test)]
// mod tests {
//     use super::*;
//     use super::super::global_manifest::SerializationFormat;
//     use super::super::BatchId;
//
//     #[tokio::test]
//     async fn test_concurrent_appends() {
//         let temp_dir = tempfile::tempdir().ok().unwrap_or_default();
//         let wal_url = format!("file://{}", temp_dir.path().display());
//
//         let fs_factory = Arc::new(
//             crate::storage::persistence::filesystem::FilesystemFactory::create_default()
//                 .await
//                 .ok()
//         );
//
//         let service = GlobalManifestService::new(
//             GlobalManifestServiceConfig::default(),
//             fs_factory,
//             wal_url,
//         ).await.ok();
//
//         // Spawn 10 concurrent append tasks
//         let mut handles = vec![];
//         for i in 0..10 {
//             let service = service.clone();
//             let handle = tokio::spawn(async move {
//                 for j in 0..100 {
//                     let batch_id = BatchId::new();
//                     let entry = GlobalManifestEntry::new(
//                         0,  // Will be allocated
//                         format!("collection_{}", i),
//                         &batch_id,
//                         format!("batch_{}.bcwal", j),
//                         1024,
//                         12345,
//                         SerializationFormat::Bincode,
//                         10,
//                         format!("file://{}", temp_dir.path().display()),
//                     );
//                     service.append_async(entry).await.ok();
//                 }
//             });
//             handles.push(handle);
//         }
//
//         // Wait for all tasks
//         for handle in handles {
//             handle.await.ok();
//         }
//
//         // Give background worker time to flush
//         tokio::time::sleep(Duration::from_millis(500)).await;
//
//         // Verify all entries were written
//         let entries = service.get_all_entries().await;
//         assert_eq!(entries.len(), 1000);
//
//         // Verify LSNs are unique and sequential
//         // for (i, entry) in entries.iter().enumerate() {
//         //     assert_eq!(entry.global_lsn, (i + 1) as u64);
//         // }
//     // }
// }

/// TD-METERDIR-1 step 12: the global manifest's two key composers read back
/// through the one inverse, and nothing else does. The keys name no tenant.
#[cfg(test)]
mod manifest_key_tests {
    use super::*;

    #[test]
    fn global_manifest_keys_round_trip() {
        assert_eq!(
            global_manifest_log_url("s3://bucket/wal"),
            "s3://bucket/wal/global_manifest.log"
        );
        for (min_lsn, max_lsn) in [(0, 0), (1, 1), (1, 999), (u64::MAX, u64::MAX)] {
            let url = manifest_segment_url("s3://bucket/wal", min_lsn, max_lsn);
            assert_eq!(
                url,
                format!("s3://bucket/wal/manifest_{min_lsn:020}_{max_lsn:020}.jsonl")
            );
            let rel = &url["s3://bucket/wal/".len()..];
            assert_eq!(
                parse_global_manifest_key(rel),
                Some(GlobalManifestKey::Segment { min_lsn, max_lsn }),
                "{url}"
            );
            let update = status_update_url("s3://bucket/wal", min_lsn, max_lsn);
            assert_ne!(
                update,
                status_update_url("s3://bucket/wal", min_lsn, max_lsn)
            );
            assert_eq!(
                parse_global_manifest_key(&update["s3://bucket/wal/".len()..]),
                Some(GlobalManifestKey::StatusUpdate { min_lsn, max_lsn }),
                "{update}"
            );
        }
        assert_eq!(
            parse_global_manifest_key("global_manifest.log"),
            Some(GlobalManifestKey::Log)
        );
        // The checkpoint, the third object.
        assert_eq!(
            global_checkpoint_url("s3://bucket/wal"),
            "s3://bucket/wal/checkpoint.state"
        );
        assert_eq!(
            parse_global_manifest_key(
                &global_checkpoint_url("s3://bucket/wal")["s3://bucket/wal/".len()..]
            ),
            Some(GlobalManifestKey::Checkpoint)
        );
        assert_eq!(
            parse_global_manifest_key("checkpoint.state"),
            Some(GlobalManifestKey::Checkpoint)
        );
    }

    #[test]
    fn global_manifest_key_inverse_refuses_near_misses() {
        for none in [
            "",
            "global_manifest",
            "global_manifest.log.bak",
            "checkpoint.state.bak",
            "checkpoint_state",
            "wal/checkpoint.state",
            "global_manifest.jsonl",
            "Global_manifest.log",
            "manifest_00000000000000000000.jsonl",
            "manifest_00000000000000000000_0000000000000000000.jsonl",
            "manifest_00000000000000000000_00000000000000000000.json",
            "manifest_0000000000000000000x_00000000000000000000.jsonl",
            "manifest_+0000000000000000000_00000000000000000000.jsonl",
            "manifest_00000000000000000000_00000000000000000000_jsonl",
            "manifest_00000000000000000000_00000000000000000000_.jsonl",
            "manifest_00000000000000000000_00000000000000000000_7f.jsonl",
            "manifest_00000000000000000000_0_0123456789abcdef0123456789abcdef.jsonl",
            "wal/global_manifest.log",
            "global_manifest.log/x",
            "manifest_00000000000000000001_00000000000000000002.jsonl/x",
            "tenants/t/77/wal/global_manifest.log",
        ] {
            assert_eq!(parse_global_manifest_key(none), None, "{none:?}");
        }
    }
}
