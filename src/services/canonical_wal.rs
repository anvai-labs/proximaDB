//! File-backed canonical WAL appenders for service-layer table writes.
//!
//! This module provides a production-oriented `TableWalAppender`
//! implementation for the canonical DML path. It writes shared
//! `CanonicalWalEntry` records instead of vector-specific operation envelopes,
//! matching the Layer 0 spine described by ADR-010.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use anyhow::{Context, Result, anyhow, bail};
use async_trait::async_trait;
use crc32fast::Hasher as Crc32Hasher;
use lazy_static::lazy_static;
use prometheus::{IntCounter, register_int_counter};
use proximadb_storage_common::{CanonicalOperation, CanonicalWalEntry};
use tokio::io::AsyncWriteExt;
use tokio::sync::Mutex;

use crate::cluster::partition_lease::DmlLockGuard;
use crate::services::record_store::TableWalAppender;
use crate::services::writer_fence::WriterFence;

const FRAME_MAGIC: &[u8; 8] = b"PXWAL001";
const FRAME_VERSION: u16 = 1;
/// ADR-095 D3: one frame carrying a whole transaction (`Vec<CanonicalWalEntry>`
/// payload, one CRC). Readers expand it into ordinary entries, so replay, CDC
/// and every `CanonicalOperation` consumer are unchanged. Binaries that predate
/// it reject the version rather than apply part of a transaction.
const FRAME_VERSION_GROUP: u16 = 2;
const CODEC_MSGPACK_NAMED: u8 = 1;
const FRAME_HEADER_LEN: usize = 8 + 2 + 1 + 1 + 8 + 4 + 4;

/// Test-only fault injection for the atomic commit path (TD-PGOLTP-1 crash
/// matrix). Read per append so a test server can arm it through its env.
const COMMIT_FAULT_ENV: &str = "PROXIMADB_TEST_TXN_COMMIT_FAULT";

fn torn_tail_counter() -> IntCounter {
    register_int_counter!(
        "proximadb_canonical_wal_torn_tail_truncations_total",
        "Canonical WAL opens that truncated an unacknowledged torn tail (bytes quarantined beside the WAL)"
    )
    .unwrap_or_else(|_| {
        IntCounter::new("proximadb_canonical_wal_torn_tail_truncations_total_fallback", "fallback")
            .unwrap_or_else(|_| unreachable!("valid counter metric descriptor"))
    })
}

fn segment_rotation_counter() -> IntCounter {
    register_int_counter!(
        "proximadb_canonical_wal_segment_rotations_total",
        "Canonical WAL active files sealed into segments (P2.1 segment rotation)"
    )
    .unwrap_or_else(|_| {
        IntCounter::new(
            "proximadb_canonical_wal_segment_rotations_total_fallback",
            "fallback",
        )
        .unwrap_or_else(|_| unreachable!("valid counter metric descriptor"))
    })
}

lazy_static! {
    static ref TORN_TAIL_TRUNCATIONS: IntCounter = torn_tail_counter();
    static ref SEGMENT_ROTATIONS: IntCounter = segment_rotation_counter();
}

/// Env gate for P2.1 segment rotation of the shared canonical WAL: rotate the
/// active file once it reaches this many bytes. Default ON
/// ([`DEFAULT_WAL_SEGMENT_BYTES`](crate::services::storage_format::DEFAULT_WAL_SEGMENT_BYTES));
/// `0` or `off` disables it. See [`crate::services::storage_format`].
pub const SEGMENT_BYTES_ENV: &str = "PROXIMADB_CANONICAL_WAL_SEGMENT_BYTES";

/// The configured rotation size for the shared canonical WAL (`0` = off).
pub fn canonical_wal_segment_bytes() -> u64 {
    crate::services::storage_format::default_on_gate(
        SEGMENT_BYTES_ENV,
        crate::services::storage_format::DEFAULT_WAL_SEGMENT_BYTES,
    )
    .unwrap_or(0)
}

/// A reader racing a rotation re-reads (or waits 1 ms while one is mid-rename);
/// rotations are size-bounded (tens of MiB apart), so more than this many
/// attempts in one read means something is wrong.
const MAX_ROTATION_RETRIES: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AppendFault {
    FailBefore,
    AbortAfter,
    Torn,
    /// Write part of the frame, then fail as ENOSPC would.
    FailMidWrite,
    /// Write everything, then fail `sync_data`.
    FailSync,
}

fn armed_commit_fault() -> Option<AppendFault> {
    match std::env::var(COMMIT_FAULT_ENV).ok()?.as_str() {
        "fail_before_append" => Some(AppendFault::FailBefore),
        "abort_after_append" => Some(AppendFault::AbortAfter),
        "torn_append" => Some(AppendFault::Torn),
        "fail_mid_write" => Some(AppendFault::FailMidWrite),
        "fail_sync" => Some(AppendFault::FailSync),
        _ => None,
    }
}

/// Where the bytes dropped by a torn-tail truncation are kept, for forensics.
pub(crate) fn torn_tail_path(path: &Path, offset: u64) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut name = path
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_default();
    // Offset + time: a second torn tail at the same offset never overwrites the
    // first one's evidence.
    name.push(format!(".torn-{offset}-{nanos}"));
    path.with_file_name(name)
}

/// An append could not be safely acknowledged after bytes may have reached
/// the WAL. The write may or may not be durable. The appender is poisoned
/// and refuses further appends until restart re-reads the file.
/// Callers must report "outcome unknown" (08007),
/// never "nothing was committed".
#[derive(Debug)]
pub struct WalAppendIndeterminate(pub String);

impl std::fmt::Display for WalAppendIndeterminate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "canonical WAL append outcome is indeterminate: {}",
            self.0
        )
    }
}

impl std::error::Error for WalAppendIndeterminate {}

/// An append was refused because an EARLIER append left the appender poisoned
/// (see [`WalAppendIndeterminate`]). Nothing from THIS append was written, so
/// callers report "nothing committed", not "outcome unknown".
#[derive(Debug)]
pub struct WalAppenderPoisoned;

impl std::fmt::Display for WalAppenderPoisoned {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(
            "canonical WAL appender is poisoned by an earlier indeterminate write; \
             nothing was written; restart the server to recover",
        )
    }
}

impl std::error::Error for WalAppenderPoisoned {}

/// Framed binary canonical WAL appender.
///
/// Frame layout:
/// `[magic:8][version:u16][codec:u8][flags:u8][sequence:u64][payload_len:u32][payload_crc32:u32][payload]`.
///
/// Payloads currently use MessagePack named-field encoding for compact,
/// language-readable, schema-tolerant storage. The frame header keeps codec and
/// version explicit so later protobuf/Avro encodings can be introduced without
/// changing the `TableWalAppender` contract. Version 1 carries one entry;
/// version 2 carries an all-or-nothing group (ADR-095).
pub struct FramedTableWalAppender {
    path: PathBuf,
    next_sequence: AtomicU64,
    append_lock: Mutex<()>,
    /// ADR-095 M5: per-appender, so only the shared pgwire canonical WAL opts in.
    /// When set, a multi-operation `append_operations` is one group frame.
    atomic_groups: AtomicBool,
    /// Checked at append and apply boundaries. The writer-epoch watchdog drives it.
    fence: Arc<WriterFence>,
    #[cfg(test)]
    after_sync: Option<Box<dyn Fn() + Send + Sync>>,
    #[cfg(test)]
    before_ack: Option<Box<dyn Fn() + Send + Sync>>,
    /// Set when an append cannot be safely acknowledged
    /// (see [`WalAppendIndeterminate`]). Every later append is refused.
    poisoned: AtomicBool,
    /// TD-OLAP-17: per-collection high-water sequence_number, bumped atomically
    /// under `append_lock` on every append, AND seeded from the recovered entries
    /// on `open` (so read-only-after-restart tables fast-path immediately). Lets
    /// `read_changes_since` skip the O(WAL) scan when a collection hasn't advanced
    /// past a reader's `since_lsn` (the DF table-OPEN floor). Sync lock
    /// (parking_lot) so the sync trait method `collection_max_sequence_for` can
    /// read it without `.await`. Never regresses (worst case = scan).
    collection_max: parking_lot::Mutex<std::collections::HashMap<String, u64>>,
    /// P2.1 (ADR-097 S2): rotate the active file into a sealed segment once it
    /// reaches this many bytes. `0` = never rotate (the default; only the shared
    /// pgwire canonical WAL opts in via [`Self::enable_segment_rotation`]).
    segment_bytes: AtomicU64,
    /// True once this process has raised the directory's data format to 4
    /// for summary sections (checked once, not per rotation).
    trailer_format_raised: AtomicBool,
    /// Sealed segments (`{path}.{first_seq:020}.seg`), oldest first, with the
    /// LSN ranges a range read uses to skip them.
    sealed: parking_lot::RwLock<Vec<SegmentSummary>>,
    /// Running summary of the active file at `path`.
    active: parking_lot::Mutex<SegmentSummary>,
    /// Rotation generation, seqlock style: odd while a rotation is moving the
    /// active file into a segment, even otherwise. A reader that started on an
    /// odd value, or saw the value change mid-read, may have missed entries
    /// that moved from the active file into a new segment, and re-reads.
    rotations: AtomicU64,
    /// P2.2 (TD-SEAM-12): the first sequence still readable. `0` until
    /// [`Self::truncate_below`] removes a segment; afterwards one past the
    /// highest truncated sequence, persisted in `{path}.floor` so neither a
    /// restart nor an empty active file can reuse a sequence or present a
    /// truncated history as complete.
    retained_from: AtomicU64,
    /// Snapshot pins ([`Self::pin_history`]): floor → holder count. Truncation
    /// never passes the lowest; both sides decide under `append_lock`.
    pins: Arc<HistoryPins>,
    /// Armed by [`Self::fence_branches`], consumed by the next
    /// [`Self::truncate_below`].
    branch_fence: parking_lot::Mutex<Option<BranchFence>>,
}

/// What a merge-base checkpoint made durable for the truncation that follows
/// it ([`FramedTableWalAppender::fence_branches`]).
#[derive(Debug, Clone, Default)]
struct BranchFence {
    /// Branched collections whose base is imaged (or already marked lost).
    covered: BTreeSet<TenantCollection>,
    /// Collections whose truncated history is recorded.
    marked: BTreeSet<TenantCollection>,
}

/// A `(tenant, collection)` pair. The tenant is resolved as a request's is:
/// an entry without one belongs to the default tenant.
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub struct TenantCollection {
    pub tenant: String,
    pub collection: String,
}

impl TenantCollection {
    pub fn new(tenant: Option<&str>, collection: &str) -> Self {
        Self {
            tenant: proximadb_tenant::resolve_request_tenant(tenant),
            collection: collection.to_string(),
        }
    }
}

/// [`FramedTableWalAppender::truncate_below`] refused because its branch
/// fence would let history go unrecorded; nothing was removed. The truncator
/// reports it as a refusal, not a failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BranchFenceRefused(pub String);

impl std::fmt::Display for BranchFenceRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for BranchFenceRefused {}

/// The tenant of an entry, resolved without allocating (see
/// [`proximadb_tenant::resolve_request_tenant`]).
fn tenant_of(raw: Option<&str>) -> &str {
    raw.map(str::trim)
        .filter(|t| !t.is_empty())
        .unwrap_or(proximadb_tenant::DEFAULT_TENANT)
}

/// Branch-tagged records in the retained WAL ([`FramedTableWalAppender::branch_summary`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BranchSummary {
    /// Sequence of the oldest retained branch-tagged record.
    pub oldest_branch_seq: Option<u64>,
    /// Every `(tenant, collection)` with a retained branch-tagged record.
    pub collections: BTreeSet<TenantCollection>,
}

type HistoryPins = parking_lot::Mutex<std::collections::BTreeMap<u64, usize>>;

/// Keeps every canonical-WAL entry at or above [`Self::floor`] from being
/// truncated until dropped. Taken by [`FramedTableWalAppender::pin_history`]
/// for the span between capturing a snapshot LSN and publishing it, during
/// which no catalog record yet protects the entries after it (TD-SEAM-12).
#[derive(Debug)]
pub struct WalHistoryPin {
    pins: Arc<HistoryPins>,
    floor: u64,
}

impl WalHistoryPin {
    /// The lowest sequence this pin keeps.
    pub fn floor(&self) -> u64 {
        self.floor
    }
}

impl Drop for WalHistoryPin {
    fn drop(&mut self) {
        let mut pins = self.pins.lock();
        if let Some(count) = pins.get_mut(&self.floor) {
            *count -= 1;
            if *count == 0 {
                pins.remove(&self.floor);
            }
        }
    }
}

/// What [`FramedTableWalAppender::truncate_below`] removed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WalTruncation {
    /// Sealed segments deleted.
    pub segments: usize,
    /// Highest sequence no longer readable (`0` when nothing was removed).
    pub truncated_through: u64,
}

/// A read asked for entries the WAL no longer holds: `since + 1` lies below
/// the first retained sequence. A caller must surface this (e.g. HTTP 410)
/// rather than return the partial history as if it were complete.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalHistoryTruncated {
    pub since: u64,
    pub retained_from: u64,
}

impl std::fmt::Display for WalHistoryTruncated {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "canonical WAL history after sequence {} is no longer complete: entries before {} \
             were truncated",
            self.since, self.retained_from
        )
    }
}

impl std::error::Error for WalHistoryTruncated {}

/// Path of the durable truncation floor beside the active WAL file.
fn floor_marker_path(active: &Path) -> PathBuf {
    let mut name = active
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_default();
    name.push(".floor");
    active.with_file_name(name)
}

/// Highest truncated sequence recorded beside `active` (`0` = never truncated).
/// A marker that does not parse is an error: guessing would risk reusing a
/// sequence or serving a truncated history as complete.
async fn read_floor_marker(active: &Path) -> Result<u64> {
    let path = floor_marker_path(active);
    match tokio::fs::read_to_string(&path).await {
        Ok(text) => text
            .trim()
            .parse::<u64>()
            .with_context(|| format!("parse canonical WAL floor marker {}", path.display())),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(0),
        Err(err) => {
            Err(err).with_context(|| format!("read canonical WAL floor marker {}", path.display()))
        }
    }
}

/// Durably record that every sequence `<= through` is truncated: write a temp
/// file, sync it, rename it over the marker, sync the directory.
async fn write_floor_marker(active: &Path, through: u64) -> Result<()> {
    let path = floor_marker_path(active);
    let tmp = path.with_extension("floor.tmp");
    write_synced(&tmp, through.to_string().as_bytes()).await?;
    tokio::fs::rename(&tmp, &path)
        .await
        .with_context(|| format!("install canonical WAL floor marker {}", path.display()))?;
    if let Some(dir) = path.parent()
        && let Ok(handle) = std::fs::File::open(dir)
    {
        handle
            .sync_all()
            .with_context(|| format!("sync directory of {}", path.display()))?;
    }
    Ok(())
}

/// LSN coverage of one WAL segment: its overall sequence range and, per
/// collection, the range of that collection's entries. A range read
/// ([`FramedTableWalAppender::read_entries_since`]) opens only segments whose
/// summary can contain a matching entry.
#[derive(Debug, Clone, Default)]
struct SegmentSummary {
    path: PathBuf,
    first_seq: Option<u64>,
    last_seq: u64,
    /// collection id → highest sequence of that collection in this segment.
    collection_max: std::collections::HashMap<String, u64>,
    /// Whether any entry carries no collection (catalog/checkpoint ops), which
    /// a collection-scoped read never needs.
    has_uncollected: bool,
    /// Sequence of the first branch-tagged record (ADR-012). A branch merge
    /// reads the main-line history before a branch's first write, so the
    /// truncator keeps every entry from the oldest one up (TD-SEAM-12 hazard 2).
    first_branch_seq: Option<u64>,
    /// Every `(tenant, collection)` with a branch-tagged record here.
    branched: BTreeSet<TenantCollection>,
    /// Every `(tenant, collection)` with a `RecordPartitionDrop` here.
    /// TD-SEAM-12 follow-up: used to clear truncation marks for dropped collections.
    dropped: BTreeSet<TenantCollection>,
    /// collection id → every tenant with an entry of it here.
    tenants: std::collections::HashMap<String, BTreeSet<String>>,
}

impl SegmentSummary {
    fn new(path: PathBuf) -> Self {
        Self {
            path,
            dropped: BTreeSet::new(),
            ..Default::default()
        }
    }

    fn observe(&mut self, entry: &CanonicalWalEntry) {
        let seq = entry.sequence_number;
        self.first_seq = Some(self.first_seq.map_or(seq, |f| f.min(seq)));
        self.last_seq = self.last_seq.max(seq);
        match collection_id_of(&entry.operation) {
            Some(c) => {
                let cur = self.collection_max.entry(c.to_string()).or_insert(0);
                *cur = (*cur).max(seq);
                let tenant = tenant_of(entry.tenant_id.as_deref());
                let tenants = self.tenants.entry(c.to_string()).or_default();
                if !tenants.contains(tenant) {
                    tenants.insert(tenant.to_string());
                }
            }
            None => self.has_uncollected = true,
        }
        if let CanonicalOperation::RecordUpsert {
            collection_id,
            record,
            ..
        } = &entry.operation
            && record.branch_id.is_some()
        {
            self.first_branch_seq = Some(self.first_branch_seq.map_or(seq, |f| f.min(seq)));
            self.branched.insert(TenantCollection::new(
                entry.tenant_id.as_deref(),
                collection_id,
            ));
        }
        // TD-SEAM-12 follow-up: track partition drops so truncation marks
        // can be cleared for dropped-and-recreated collections.
        if let CanonicalOperation::RecordPartitionDrop { collection_id } = &entry.operation {
            self.dropped.insert(TenantCollection::new(
                entry.tenant_id.as_deref(),
                collection_id,
            ));
        }
    }

    /// Whether [`FramedTableWalAppender::truncate_below`] at `floor` removes
    /// this (sealed) segment.
    fn wholly_below(&self, floor: u64) -> bool {
        self.first_seq.is_none() || self.last_seq < floor
    }

    /// Whether this segment can hold an entry for `collection_id` with
    /// sequence `> since`.
    fn may_contain(&self, collection_id: &str, since: u64) -> bool {
        self.last_seq > since
            && self
                .collection_max
                .get(collection_id)
                .is_some_and(|max| *max > since)
    }

    /// TD-SEAM-12 follow-up: whether this segment has a `RecordPartitionDrop`
    /// for the given collection.
    fn has_partition_drop_for(&self, collection: &TenantCollection) -> bool {
        self.dropped.contains(collection)
    }

    /// TD-SEAM-12 follow-up: whether this segment has branch-tagged entries
    /// for the given collection.
    fn has_branch_for(&self, collection: &TenantCollection) -> bool {
        self.branched.contains(collection)
    }
}

/// Every `(tenant, collection)` in `segments` (oldest first) → the first
/// sequence of the oldest segment holding it.
fn collections_in<'a>(
    segments: impl Iterator<Item = &'a SegmentSummary>,
) -> BTreeMap<TenantCollection, u64> {
    let mut out = BTreeMap::new();
    for segment in segments {
        let Some(first) = segment.first_seq else {
            continue;
        };
        for (collection, tenants) in &segment.tenants {
            for tenant in tenants {
                out.entry(TenantCollection {
                    tenant: tenant.clone(),
                    collection: collection.clone(),
                })
                .or_insert(first);
            }
        }
    }
    out
}

/// Live appenders by absolute WAL path, for [`FramedTableWalAppender::open_shared`].
/// An async mutex because an open (recovery included) runs under it.
fn shared_appenders() -> &'static tokio::sync::Mutex<
    std::collections::HashMap<PathBuf, std::sync::Weak<FramedTableWalAppender>>,
> {
    static REGISTRY: std::sync::OnceLock<
        tokio::sync::Mutex<
            std::collections::HashMap<PathBuf, std::sync::Weak<FramedTableWalAppender>>,
        >,
    > = std::sync::OnceLock::new();
    REGISTRY.get_or_init(|| tokio::sync::Mutex::new(std::collections::HashMap::new()))
}

/// Path of the sealed segment whose first entry has sequence `first_seq`.
fn sealed_segment_path(active: &Path, first_seq: u64) -> PathBuf {
    let mut name = active
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_default();
    name.push(format!(".{first_seq:020}.seg"));
    active.with_file_name(name)
}

/// Sealed segments next to `active`, ordered by first sequence. Files are
/// matched exactly (`{name}.{20 digits}.seg`), so torn-tail quarantine files and
/// compaction temps are never mistaken for segments.
async fn discover_sealed_segments(active: &Path) -> Result<Vec<(u64, PathBuf)>> {
    let (Some(dir), Some(name)) = (active.parent(), active.file_name()) else {
        return Ok(Vec::new());
    };
    let dir = if dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        dir
    };
    let prefix = format!("{}.", name.to_string_lossy());
    let mut out = Vec::new();
    let mut entries = match tokio::fs::read_dir(dir).await {
        Ok(entries) => entries,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(out),
        Err(err) => {
            return Err(err)
                .with_context(|| format!("listing canonical WAL segments in {}", dir.display()));
        }
    };
    while let Some(entry) = entries.next_entry().await? {
        let file_name = entry.file_name();
        let file_name = file_name.to_string_lossy();
        let Some(rest) = file_name.strip_prefix(&prefix) else {
            continue;
        };
        let Some(digits) = rest.strip_suffix(".seg") else {
            continue;
        };
        if digits.len() == 20
            && digits.bytes().all(|b| b.is_ascii_digit())
            && let Ok(first_seq) = digits.parse::<u64>()
        {
            out.push((first_seq, entry.path()));
        }
    }
    out.sort_by_key(|(first_seq, _)| *first_seq);
    Ok(out)
}

/// TD-WALBOOT-1 cost-1 remedy: the summary SECTION of a sealed segment —
/// the Region-E/PAX-footer pattern applied to the canonical WAL (metadata
/// lives INSIDE the single file it describes; never a sidecar, which would
/// double the per-segment object count). The section is a self-locating
/// trailer appended at seal time; `path` is deliberately absent because boot
/// re-derives it from the directory listing.
#[derive(serde::Serialize, serde::Deserialize)]
struct SummaryData {
    first_seq: Option<u64>,
    last_seq: u64,
    collection_max: std::collections::HashMap<String, u64>,
    has_uncollected: bool,
    first_branch_seq: Option<u64>,
    branched: BTreeSet<TenantCollection>,
    /// TD-SEAM-12 follow-up: collections dropped in this segment.
    /// `#[serde(default)]` for backward compat — old summaries lack this field.
    #[serde(default)]
    dropped: BTreeSet<TenantCollection>,
    tenants: std::collections::HashMap<String, BTreeSet<String>>,
}

impl From<&SegmentSummary> for SummaryData {
    fn from(s: &SegmentSummary) -> Self {
        Self {
            first_seq: s.first_seq,
            last_seq: s.last_seq,
            collection_max: s.collection_max.clone(),
            has_uncollected: s.has_uncollected,
            first_branch_seq: s.first_branch_seq,
            branched: s.branched.clone(),
            dropped: s.dropped.clone(),
            tenants: s.tenants.clone(),
        }
    }
}

impl SummaryData {
    fn into_summary(self, path: PathBuf) -> SegmentSummary {
        SegmentSummary {
            path,
            first_seq: self.first_seq,
            last_seq: self.last_seq,
            collection_max: self.collection_max,
            has_uncollected: self.has_uncollected,
            first_branch_seq: self.first_branch_seq,
            branched: self.branched,
            dropped: self.dropped,
            tenants: self.tenants,
        }
    }
}

/// Section wire form, little-endian: `payload | crc32(payload) u32 |
/// payload_len u32 | magic`, magic at EOF so one small suffix read locates
/// the whole section — a segment's summary costs ONE range read, not a full
/// decode and not a second object.
const SUMMARY_TRAILER_MAGIC: &[u8; 8] = b"PXWSTL01";
/// A section larger than this is treated as absent (fall back to the decode):
/// the bound exists so a corrupt length can never make boot seek backwards
/// through the whole file.
const SUMMARY_TRAILER_MAX_PAYLOAD: usize = 4 * 1024 * 1024;

/// Gate for the whole feature (default ON per the pre-GA evidence-armed
/// directive; `0` writes no sections and boots by full decode — the
/// pre-feature behavior, byte-identical).
fn summary_trailer_enabled() -> bool {
    crate::services::storage_format::default_on_gate("PROXIMADB_WAL_SUMMARY_TRAILER", 1).is_some()
}

fn encode_summary_trailer(summary: &SegmentSummary) -> Result<Vec<u8>> {
    let payload = rmp_serde::to_vec_named(&SummaryData::from(summary))
        .context("serializing the sealed-segment summary section")?;
    let mut crc = Crc32Hasher::new();
    crc.update(&payload);
    let mut bytes = Vec::with_capacity(payload.len() + 16);
    bytes.extend_from_slice(&payload);
    bytes.extend_from_slice(&crc.finalize().to_le_bytes());
    bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    bytes.extend_from_slice(SUMMARY_TRAILER_MAGIC);
    Ok(bytes)
}

/// Split the summary section off the END of a sealed segment's bytes.
/// Returns `Some((frames, summary))` when a section is present AND its
/// payload is trustworthy; `Some((frames, None))` when a section is
/// structurally present (magic + sane length) but the payload fails CRC or
/// decode — the FRAMES boundary is still derivable and must be honored, or
/// the decode fallback would try to parse section bytes as frames; `None`
/// when the file has no section at all (every pre-feature segment), so the
/// caller treats the whole file as frames exactly as before.
fn split_summary_trailer(bytes: &[u8]) -> Option<(&[u8], Option<SummaryData>)> {
    if bytes.len() < 8 + 4 + 4 {
        return None;
    }
    let tail = &bytes[bytes.len() - 12..];
    if &tail[4..] != SUMMARY_TRAILER_MAGIC {
        return None;
    }
    let payload_len = u32::from_le_bytes(tail[..4].try_into().ok()?) as usize;
    // After the payload sit crc(4) + len(4) + magic(8) = 16 bytes.
    if payload_len > SUMMARY_TRAILER_MAX_PAYLOAD || bytes.len() < 16 + payload_len {
        return None;
    }
    let payload_end = bytes.len() - 16;
    let payload_start = payload_end - payload_len;
    let payload = &bytes[payload_start..payload_end];
    let crc = u32::from_le_bytes(bytes[payload_end..payload_end + 4].try_into().ok()?);
    let mut hasher = Crc32Hasher::new();
    hasher.update(payload);
    if hasher.finalize() != crc {
        return Some((&bytes[..payload_start], None));
    }
    match rmp_serde::from_slice::<SummaryData>(payload) {
        Ok(data) => Some((&bytes[..payload_start], Some(data))),
        // CRC passed but the decode failed (a format revision we don't know):
        // the boundary still stands; trust nothing.
        Err(_) => Some((&bytes[..payload_start], None)),
    }
}

/// If the ACTIVE file ends with a summary section, the rotation that wrote it
/// crashed before renaming; complete it (the bytes were synced). Returns the
/// segment's first_seq when a seal was completed.
async fn recover_interrupted_seal(active_path: &Path) -> Option<u64> {
    let bytes = tokio::fs::read(active_path).await.ok()?;
    // A nonempty active file WITHOUT a trailing section is the normal case
    // (crash before the section, or rotation never armed) — nothing to do;
    // the active reader's torn-tail repair owns that file.
    let (frames, data) = split_summary_trailer(&bytes)?;
    // The segment name needs the first seq: trust the section's summary when
    // present, else derive it from the frames themselves.
    let first_seq = match data {
        Some(data) if data.first_seq.is_some() => data.first_seq,
        _ => frames
            .first()
            .map(|_| scan_wal_bytes(frames, active_path).ok())
            .and_then(|scan| scan.map(|s| s.entries.first().map(|e| e.sequence_number)))
            .flatten(),
    }?;
    let sealed = sealed_segment_path(active_path, first_seq);
    // A sealed segment already occupying this name means the section's
    // first_seq is wrong (stale or corrupt) — renaming would SILENTLY CLOBBER
    // a real segment. Refuse: boot continues with the section un-recovered,
    // which surfaces loudly rather than losing acknowledged entries.
    if tokio::fs::try_exists(&sealed).await.unwrap_or(true) {
        tracing::warn!(
            active = %active_path.display(),
            target = %sealed.display(),
            "canonical WAL: interrupted-seal recovery refused — target segment already exists"
        );
        return None;
    }
    tokio::fs::rename(active_path, &sealed).await.ok()?;
    if let Some(dir) = sealed.parent()
        && let Ok(handle) = std::fs::File::open(dir)
    {
        let _ = handle.sync_all();
    }
    // The frames now live in the sealed segment; the active file must start
    // EMPTY (writing the frames back would duplicate every entry at replay).
    if let Ok(handle) = tokio::fs::File::create(active_path).await {
        drop(handle);
        if let Some(dir) = active_path.parent()
            && let Ok(handle) = std::fs::File::open(dir)
        {
            let _ = handle.sync_all();
        }
    }
    Some(first_seq)
}

/// Read a sealed segment's summary section with ONE suffix read — never the
/// whole file. `None` on absence or any distrust (fall back to decode).
async fn read_summary_section(segment: &Path) -> Option<SegmentSummary> {
    use tokio::io::{AsyncReadExt, AsyncSeekExt};
    let mut file = tokio::fs::File::open(segment).await.ok()?;
    let len = file.metadata().await.ok()?.len() as usize;
    if len < 12 {
        return None;
    }
    let mut tail = vec![0u8; 12];
    file.seek(std::io::SeekFrom::End(-12)).await.ok()?;
    file.read_exact(&mut tail).await.ok()?;
    if &tail[4..] != SUMMARY_TRAILER_MAGIC {
        return None;
    }
    let payload_len = u32::from_le_bytes(tail[..4].try_into().ok()?) as usize;
    if payload_len > SUMMARY_TRAILER_MAX_PAYLOAD || len < 16 + payload_len {
        return None;
    }
    let section_len = 16 + payload_len;
    let mut section = vec![0u8; section_len];
    file.seek(std::io::SeekFrom::End(-(section_len as i64)))
        .await
        .ok()?;
    file.read_exact(&mut section).await.ok()?;
    let (_, data) = split_summary_trailer(&section)?;
    // Structurally present but untrusted: not good enough for the fast path
    // (the caller falls back to the decode, which trims by structure).
    let data = data?;
    Some(data.into_summary(segment.to_path_buf()))
}

/// Trim a trailing summary section from file bytes (sealed OR active —
/// during a rotation the active file legitimately ends with one). The trim
/// is STRUCTURAL: the section's magic+length delimit the frames even when
/// its payload is untrusted; trust is the CALLER's concern.
fn trim_summary_section(bytes: &[u8]) -> &[u8] {
    match split_summary_trailer(bytes) {
        Some((frames, _)) => frames,
        None => bytes,
    }
}

/// Append the summary section to the ACTIVE file and sync it, just before
/// the seal rename — the rotation seqlock is odd and the append lock is
/// held, so no append can interleave. Best-effort: on failure the segment
/// seals without a section and every boot simply decodes it.
async fn append_summary_trailer(
    active_path: &Path,
    summary: &SegmentSummary,
    fence: &WriterFence,
) -> Result<bool> {
    let bytes = match encode_summary_trailer(summary) {
        Ok(bytes) => bytes,
        Err(err) => {
            tracing::warn!(
                segment = %active_path.display(),
                error = %err,
                "canonical WAL: summary section not written; boot will decode this segment"
            );
            return Ok(false);
        }
    };
    use tokio::io::AsyncWriteExt;
    // Rollback-safe (review round 1): a partial section write or a failed
    // sync leaves bytes in the active file that the frame decoder would
    // hard-fail on — the pre-feature format tore gracefully (an incomplete
    // FRAME header is quarantined). Only roll back a write we attempted,
    // using its already-open file and known pre-section length.
    let opened = async {
        let file = tokio::fs::OpenOptions::new()
            .append(true)
            .open(active_path)
            .await?;
        let pre_len = file.metadata().await?.len();
        Ok::<_, std::io::Error>((file, pre_len))
    }
    .await;
    let (mut file, pre_len) = match opened {
        Ok(opened) => opened,
        Err(err) => {
            tracing::warn!(
                segment = %active_path.display(),
                error = %err,
                "canonical WAL: could not prepare the summary section"
            );
            return Ok(false);
        }
    };
    fence.ensure_owner()?;
    let written = file.write_all(&bytes).await;
    fence.ensure_owner()?;
    let synced = match written {
        Ok(()) => file.sync_data().await,
        Err(err) => Err(err),
    };
    fence.ensure_owner()?;
    if let Err(err) = synced {
        file.set_len(pre_len)
            .await
            .context("rolling back an incomplete WAL summary section")?;
        fence.ensure_owner()?;
        file.sync_data()
            .await
            .context("syncing WAL summary rollback")?;
        tracing::warn!(
            segment = %active_path.display(),
            error = %err,
            "canonical WAL: summary section failed and was rolled back"
        );
        return Ok(false);
    }
    Ok(true)
}

/// TD-WALBOOT-1 instrumentation (measurement-first): the two costs the TD
/// names, made observable before any change to them —
/// * boot is O(retained WAL) in full decode (`open`'s summary rebuild): wall
///   time, segments decoded, bytes decoded;
/// * truncation and rotation hold the same `append_lock` as every append
///   across fsync-scale work: hold-duration histograms per operation.
///
/// Histogram buckets span 1ms..60s (+Inf above), coarse by design (order-of-magnitude
/// drift is the signal, not microseconds).
struct WalCostMetrics {
    boot_rebuild: prometheus::Histogram,
    boot_segments: prometheus::IntCounter,
    boot_bytes: prometheus::IntCounter,
    truncate_hold: prometheus::Histogram,
    rotate_hold: prometheus::Histogram,
    section_hits: prometheus::IntCounter,
    section_misses: prometheus::IntCounter,
}

fn wal_cost_metrics() -> &'static WalCostMetrics {
    static METRICS: std::sync::OnceLock<WalCostMetrics> = std::sync::OnceLock::new();
    METRICS.get_or_init(|| {
        let histogram = |name: &str, help: &str| {
            prometheus::register_histogram!(
                name,
                help,
                vec![
                    0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0
                ]
            )
            .unwrap_or_else(|_| {
                let opts = prometheus::HistogramOpts::new(
                    format!("{name}_fallback"),
                    "fallback",
                )
                .buckets(vec![
                    0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0,
                ]);
                prometheus::Histogram::with_opts(opts)
                    .unwrap_or_else(|_| unreachable!("valid histogram metric descriptor"))
            })
        };
        let counter = |name: &str, help: &str| {
            prometheus::register_int_counter!(name, help).unwrap_or_else(|_| {
                prometheus::IntCounter::new(format!("{name}_fallback"), "fallback")
                    .unwrap_or_else(|_| unreachable!("valid counter metric descriptor"))
            })
        };
        WalCostMetrics {
            boot_rebuild: histogram(
                "proximadb_wal_boot_rebuild_seconds",
                "Wall time of canonical-WAL open()'s sealed-segment summary rebuild (TD-WALBOOT-1: boot is O(retained WAL) in full decode)",
            ),
            boot_segments: counter(
                "proximadb_wal_boot_sealed_segments_decoded_total",
                "Sealed canonical-WAL segments fully decoded at boot to rebuild summaries (TD-WALBOOT-1)",
            ),
            boot_bytes: counter(
                "proximadb_wal_boot_sealed_decoded_bytes_total",
                "Bytes of sealed canonical-WAL segments fully decoded at boot (TD-WALBOOT-1)",
            ),
            truncate_hold: histogram(
                "proximadb_wal_append_lock_truncate_hold_seconds",
                "Duration truncate_below holds the append lock (floor-marker fsync + unlinks + dir fsync; TD-WALBOOT-1)",
            ),
            section_hits: counter(
                "proximadb_wal_boot_summary_section_hits_total",
                "Sealed segments whose summary section was trusted at boot (no decode; TD-WALBOOT-1)",
            ),
            section_misses: counter(
                "proximadb_wal_boot_summary_section_misses_total",
                "Sealed segments decoded at boot because the summary section was absent or untrusted (TD-WALBOOT-1)",
            ),
            rotate_hold: histogram(
                "proximadb_wal_append_lock_rotate_hold_seconds",
                "Duration rotate_active holds the append lock (seal rename + dir fsync; TD-WALBOOT-1)",
            ),
        }
    })
}

/// Observes a duration into `histogram` when dropped — measures a lock hold
/// across every exit path without threading timers through early returns.
struct HoldTimer<'a> {
    started: std::time::Instant,
    histogram: &'a prometheus::Histogram,
}

impl<'a> HoldTimer<'a> {
    fn start(histogram: &'a prometheus::Histogram) -> Self {
        Self {
            started: std::time::Instant::now(),
            histogram,
        }
    }
}

impl Drop for HoldTimer<'_> {
    fn drop(&mut self) {
        self.histogram.observe(self.started.elapsed().as_secs_f64());
    }
}

/// Read every complete entry of a sealed segment. A sealed segment was synced
/// before it was sealed, so anything short of a clean parse is corruption and
/// fails closed (unlike the active file, whose torn tail is repaired on open).
async fn read_sealed_segment(path: &Path) -> Result<Vec<CanonicalWalEntry>> {
    // The summary section (if present) is not a frame; trim it from the tail
    // so the frame decoder sees exactly the frames. A file with no section
    // decodes exactly as before.
    let bytes = tokio::fs::read(path)
        .await
        .with_context(|| format!("reading canonical WAL segment {}", path.display()))?;
    let bytes: &[u8] = trim_summary_section(&bytes);
    let scan = scan_wal_bytes(bytes, path)?;
    if scan.valid_len != bytes.len() {
        bail!(
            "sealed canonical WAL segment {} is truncated or corrupt at byte {} of {}",
            path.display(),
            scan.valid_len,
            bytes.len()
        );
    }
    Ok(scan.entries)
}

/// Extract the `collection_id` a canonical operation targets, if any (the
/// shared WAL tags every entry; non-record ops carry none).
fn collection_id_of(op: &CanonicalOperation) -> Option<&str> {
    match op {
        CanonicalOperation::RecordUpsert { collection_id, .. }
        | CanonicalOperation::RecordDelete { collection_id, .. }
        | CanonicalOperation::RecordPartitionDrop { collection_id } => Some(collection_id.as_str()),
        _ => None,
    }
}

impl FramedTableWalAppender {
    /// Open or create a framed binary canonical WAL file.
    /// The process's ONE appender for the WAL file at `path`: the live
    /// instance if any caller still holds one, otherwise a freshly opened one.
    ///
    /// Two appenders over one file each keep their own sequence counter, so
    /// whichever wrote second reissues the other's sequence numbers, and each
    /// misses the other's entries in its per-collection high-water marks and
    /// segment summaries (the change-feed fast path then skips them). Every
    /// production opener of a shared file goes through here. Plain [`open`]
    /// stays for owners of a private file (and for tests that reopen on
    /// purpose).
    ///
    /// Keyed by the absolute path, as given (not symlink-resolved). Holds only
    /// weak references, so dropping the last handle releases the file and a
    /// later call opens — and recovers — it afresh. Opens are serialized, so
    /// two first callers cannot both run recovery on one file.
    ///
    /// [`open`]: Self::open
    pub async fn open_shared(path: impl Into<PathBuf>) -> Result<Arc<Self>> {
        let path = path.into();
        let key = std::path::absolute(&path).unwrap_or_else(|_| path.clone());
        let mut registry = shared_appenders().lock().await;
        if let Some(live) = registry.get(&key).and_then(std::sync::Weak::upgrade) {
            return Ok(live);
        }
        let appender = Arc::new(Self::open(path).await?);
        registry.retain(|_, weak| weak.strong_count() > 0);
        registry.insert(key, Arc::downgrade(&appender));
        Ok(appender)
    }

    pub async fn open(path: impl Into<PathBuf>) -> Result<Self> {
        let path = path.into();
        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent).await.with_context(|| {
                format!("creating canonical WAL directory {}", parent.display())
            })?;
        }

        // TD-WALBOOT-1 crash window: a summary section was synced to the
        // ACTIVE file but the seal rename never ran (crash between them).
        // The section's bytes were durable, so the seal is complete in
        // substance — finish it here rather than let later appends land
        // after the section mid-file. The renamed segment then flows through
        // normal discovery below (and its own section is trusted).
        if let Some(first_seq) = recover_interrupted_seal(&path).await {
            tracing::info!(
                wal = %path.display(),
                first_seq,
                "canonical WAL: completed an interrupted segment rotation at open"
            );
        }

        // Sealed segments are discovered whether or not this appender rotates:
        // a WAL rotated by an earlier run must read back in full.
        let mut sealed = Vec::new();
        // P2.2: a truncation that recorded its floor but crashed before (or
        // failed while) deleting leaves segments wholly at or below it; they are
        // no longer part of the readable history, so finish removing them.
        let truncated_through = read_floor_marker(&path).await?;
        let mut sealed_last = truncated_through;
        let mut sealed_collection_max: std::collections::HashMap<String, u64> =
            std::collections::HashMap::new();
        // TD-WALBOOT-1: the boot cost the TD names — measure it where it
        // happens, so the sidecar-vs-status-quo decision is made on data.
        let boot_started = std::time::Instant::now();
        let mut boot_segments: u64 = 0;
        let mut boot_bytes: u64 = 0;
        for (_, segment_path) in discover_sealed_segments(&path).await? {
            boot_segments += 1;
            if let Ok(meta) = tokio::fs::metadata(&segment_path).await {
                boot_bytes += meta.len();
            }
            // Summary section first (one suffix read); full decode only when
            // it is absent or untrusted — the pre-feature behavior.
            let summary = match read_summary_section(&segment_path).await {
                Some(summary) => {
                    wal_cost_metrics().section_hits.inc();
                    summary
                }
                None => {
                    wal_cost_metrics().section_misses.inc();
                    let mut summary = SegmentSummary::new(segment_path.clone());
                    for entry in read_sealed_segment(&segment_path).await? {
                        summary.observe(&entry);
                    }
                    summary
                }
            };
            if truncated_through > 0 && summary.last_seq <= truncated_through {
                if let Err(err) = tokio::fs::remove_file(&segment_path).await
                    && err.kind() != std::io::ErrorKind::NotFound
                {
                    tracing::warn!(
                        segment = %segment_path.display(),
                        error = %err,
                        "canonical WAL: could not remove a segment below the truncation floor"
                    );
                }
                continue;
            }
            sealed_last = sealed_last.max(summary.last_seq);
            for (c, max) in &summary.collection_max {
                let cur = sealed_collection_max.entry(c.clone()).or_insert(0);
                *cur = (*cur).max(*max);
            }
            sealed.push(summary);
        }
        wal_cost_metrics()
            .boot_rebuild
            .observe(boot_started.elapsed().as_secs_f64());
        wal_cost_metrics().boot_segments.inc_by(boot_segments);
        wal_cost_metrics().boot_bytes.inc_by(boot_bytes);

        let mut recovery = recover_wal_state(&path).await?;
        recovery.last_sequence = recovery.last_sequence.max(sealed_last);
        for (c, max) in sealed_collection_max {
            let cur = recovery.collection_max.entry(c).or_insert(0);
            *cur = (*cur).max(max);
        }
        if recovery.valid_len < recovery.file_len {
            // An unacknowledged torn tail (appends ack only after `sync_data`).
            // Keep the dropped bytes beside the WAL before truncating, so a
            // truncation is never silent.
            // Best effort: a torn tail is most likely right when the disk is
            // full, and failing to keep forensics must not block recovery.
            let quarantine = torn_tail_path(&path, recovery.valid_len);
            if let Err(err) = write_synced(&quarantine, &recovery.tail).await {
                tracing::warn!(
                    quarantine = %quarantine.display(),
                    error = %err,
                    "canonical WAL: could not keep the torn tail for forensics; truncating anyway"
                );
            }
            TORN_TAIL_TRUNCATIONS.inc();
            tracing::warn!(
                wal = %path.display(),
                valid_len = recovery.valid_len,
                dropped_bytes = recovery.file_len - recovery.valid_len,
                quarantine = %quarantine.display(),
                "canonical WAL: truncating unacknowledged torn tail"
            );
            truncate_wal(&path, recovery.valid_len).await?;
        }

        let mut active = SegmentSummary::new(path.clone());
        for entry in &recovery.active_entries {
            active.observe(entry);
        }

        Ok(Self {
            path,
            next_sequence: AtomicU64::new(recovery.last_sequence),
            append_lock: Mutex::new(()),
            atomic_groups: AtomicBool::new(false),
            fence: WriterFence::global(),
            #[cfg(test)]
            after_sync: None,
            #[cfg(test)]
            before_ack: None,
            poisoned: AtomicBool::new(false),
            collection_max: parking_lot::Mutex::new(recovery.collection_max),
            segment_bytes: AtomicU64::new(0),
            trailer_format_raised: AtomicBool::new(false),
            sealed: parking_lot::RwLock::new(sealed),
            active: parking_lot::Mutex::new(active),
            rotations: AtomicU64::new(0),
            retained_from: AtomicU64::new(if truncated_through > 0 {
                truncated_through.saturating_add(1)
            } else {
                0
            }),
            pins: Arc::default(),
            branch_fence: parking_lot::Mutex::new(None),
        })
    }

    /// Highest sequence assigned so far (`0` for an empty WAL).
    pub fn last_sequence(&self) -> u64 {
        self.next_sequence.load(Ordering::SeqCst)
    }

    /// The retained branch-tagged records: the oldest one's sequence and every
    /// `(tenant, collection)` holding one (TD-SEAM-12 hazard 2). From the
    /// segment summaries; no file is read.
    pub fn branch_summary(&self) -> BranchSummary {
        // Active first: a rotation publishes the sealed summary before it
        // resets the active one, so a rotation between the two reads is seen
        // twice (harmless) rather than missed.
        let mut out = {
            let active = self.active.lock();
            BranchSummary {
                oldest_branch_seq: active.first_branch_seq,
                collections: active.branched.clone(),
            }
        };
        for summary in self.sealed.read().iter() {
            if let Some(seq) = summary.first_branch_seq {
                out.oldest_branch_seq = Some(out.oldest_branch_seq.map_or(seq, |o| o.min(seq)));
            }
            out.collections.extend(summary.branched.iter().cloned());
        }
        out
    }

    /// Collections with entries that [`Self::truncate_below`] at `floor` would
    /// remove, each mapped to the first sequence of the oldest such segment
    /// (history from there on is gone once it runs). A pin may make the real
    /// truncation remove less; never more.
    ///
    /// The active file counts too: it is not removable now, but a rotation
    /// before the truncation runs can seal it, and everything in it is below
    /// any floor up to `head + 1`. Read before the sealed list, for the same
    /// reason as in [`Self::branch_summary`].
    pub fn collections_below(&self, floor: u64) -> BTreeMap<TenantCollection, u64> {
        let active = self.active.lock().clone();
        let sealed = self.sealed.read();
        collections_in(
            sealed
                .iter()
                .chain(std::iter::once(&active))
                .take_while(|s| s.wholly_below(floor)),
        )
    }

    /// TD-SEAM-12 follow-up: check if there's a `RecordPartitionDrop` for
    /// `collection` at or after sequence `after` in the retained WAL. Used to
    /// clear truncation marks for collections that have been dropped and re-created.
    /// Uses `>=` (not `>`) so drops co-located with the mark's segment are found.
    pub fn has_partition_drop_after(&self, collection: &TenantCollection, after: u64) -> bool {
        let active = self.active.lock().clone();
        let sealed = self.sealed.read();
        for segment in sealed.iter().chain(std::iter::once(&active)) {
            if segment.first_seq.is_some_and(|f| f >= after)
                && segment.has_partition_drop_for(collection)
            {
                return true;
            }
        }
        false
    }

    /// TD-SEAM-12 follow-up: check if `collection` has any branch-tagged entries
    /// at or after sequence `after` in the retained WAL. Used to detect collections
    /// that were branched after truncation — these can get auto-registered by
    /// creating a fresh merge-base image from the retained history.
    pub fn has_branch_entries_after(&self, collection: &TenantCollection, after: u64) -> bool {
        let active = self.active.lock().clone();
        let sealed = self.sealed.read();
        for segment in sealed.iter().chain(std::iter::once(&active)) {
            if segment.first_seq.is_some_and(|f| f >= after) && segment.has_branch_for(collection) {
                return true;
            }
        }
        false
    }

    /// Arm the next [`Self::truncate_below`] (which consumes it) to refuse —
    /// removing nothing, with [`BranchFenceRefused`] — when, by the time it
    /// runs under the append lock, a victim segment holds history of a
    /// `(tenant, collection)` that either
    ///
    /// * has branched but is outside `covered` (its merge base would go
    ///   without an image: a first branch write raced the checkpoint), or
    /// * is outside `marked` (its loss would go unrecorded).
    ///
    /// The merge-base checkpoint arms it with what it made durable
    /// (TD-SEAM-12 hazard 2).
    pub fn fence_branches(
        &self,
        covered: BTreeSet<TenantCollection>,
        marked: BTreeSet<TenantCollection>,
    ) {
        *self.branch_fence.lock() = Some(BranchFence { covered, marked });
    }

    /// Whether a WAL exists at `path`: its active file, a sealed segment, or
    /// a truncation floor. The active file alone is not enough — right after
    /// a rotation it is gone until the next append.
    pub async fn exists_at(path: &Path) -> Result<bool> {
        for candidate in [path.to_path_buf(), floor_marker_path(path)] {
            if tokio::fs::try_exists(&candidate)
                .await
                .with_context(|| format!("checking {}", candidate.display()))?
            {
                return Ok(true);
            }
        }
        Ok(!discover_sealed_segments(path).await?.is_empty())
    }

    /// First sequence still readable; `0` when nothing was ever truncated.
    pub fn retained_from(&self) -> u64 {
        self.retained_from.load(Ordering::SeqCst)
    }

    /// Pin the history after a snapshot LSN (TD-SEAM-12). Under the append
    /// lock — so no append and no truncation interleaves — `snapshot_lsn`
    /// maps the WAL head to the snapshot's LSN `L` (clamped to the head), and
    /// every entry above `L` is kept until the pin drops. Fails with
    /// [`WalHistoryTruncated`] when entries above `L` are already gone.
    pub async fn pin_history(
        &self,
        snapshot_lsn: &(dyn Fn(u64) -> u64 + Send + Sync),
    ) -> Result<(u64, WalHistoryPin)> {
        let _guard = self.append_lock.lock().await;
        self.ensure_unpoisoned()?;
        let head = self.last_sequence();
        let lsn = snapshot_lsn(head).min(head);
        let retained_from = self.retained_from();
        if retained_from > lsn.saturating_add(1) {
            return Err(WalHistoryTruncated {
                since: lsn,
                retained_from,
            }
            .into());
        }
        let floor = lsn.saturating_add(1);
        *self.pins.lock().entry(floor).or_insert(0) += 1;
        Ok((
            lsn,
            WalHistoryPin {
                pins: self.pins.clone(),
                floor,
            },
        ))
    }

    /// P2.2 (TD-SEAM-2 / TD-SEAM-12): delete every sealed segment whose
    /// entries are ALL below `floor`. The caller computes `floor` as the
    /// minimum over every consumer (TD-SEAM-12); this method only enforces the
    /// mechanics:
    ///
    /// * only a contiguous oldest prefix of sealed segments is removed, never
    ///   the active file, so the retained history stays gap-free;
    /// * the new floor is made durable in `{path}.floor` BEFORE any delete, so
    ///   a crash mid-way leaves positive evidence and reopening finishes the
    ///   job, and a restart can never reuse a sequence even if every segment
    ///   is gone and the active file is empty;
    /// * readers overlapping it re-read (the rotation generation is odd while
    ///   the segment list and the files disagree).
    /// * `floor` is lowered to the lowest [`WalHistoryPin`], decided under the
    ///   same lock that takes pins;
    /// * an armed branch fence ([`Self::fence_branches`]) refuses the whole
    ///   truncation when a collection branched since would lose history.
    ///
    /// Serialized with appends (and so with rotation), which keeps the sealed
    /// list stable while victims are chosen.
    pub async fn truncate_below(&self, floor: u64) -> Result<WalTruncation> {
        let _guard = self.append_lock.lock().await;
        self.ensure_unpoisoned()?;
        self.fence.ensure_owner()?;
        let _hold = HoldTimer::start(&wal_cost_metrics().truncate_hold);
        let floor = self
            .pins
            .lock()
            .keys()
            .next()
            .map_or(floor, |&pinned| floor.min(pinned));
        let fence = self.branch_fence.lock().take();
        let victims: Vec<SegmentSummary> = self
            .sealed
            .read()
            .iter()
            .take_while(|s| s.wholly_below(floor))
            .cloned()
            .collect();
        let Some(through) = victims.iter().map(|s| s.last_seq).max() else {
            return Ok(WalTruncation::default());
        };
        if let Some(fence) = fence {
            let doomed = collections_in(victims.iter());
            let branched = self.branch_summary().collections;
            let name = |c: &TenantCollection| format!("{}/{}", c.tenant, c.collection);
            let uncovered: Vec<String> = doomed
                .keys()
                .filter(|c| branched.contains(*c) && !fence.covered.contains(*c))
                .map(name)
                .collect();
            if !uncovered.is_empty() {
                return Err(BranchFenceRefused(format!(
                    "canonical WAL truncation through {through} refused: {} gained a branch after \
                     the merge-base image was taken, and its main-line history would go with no \
                     image (TD-SEAM-12); the next run images it",
                    uncovered.join(", ")
                ))
                .into());
            }
            let unmarked: Vec<String> = doomed
                .keys()
                .filter(|c| !fence.marked.contains(*c))
                .map(name)
                .collect();
            if !unmarked.is_empty() {
                return Err(BranchFenceRefused(format!(
                    "canonical WAL truncation through {through} refused: the history of {} \
                     would go unrecorded by the merge-base checkpoint (TD-SEAM-12); the next run \
                     records it",
                    unmarked.join(", ")
                ))
                .into());
            }
        }
        write_floor_marker(&self.path, through).await?;

        self.rotations.fetch_add(1, Ordering::SeqCst); // odd: list ≠ disk
        self.sealed.write().drain(..victims.len());
        self.retained_from
            .fetch_max(through.saturating_add(1), Ordering::SeqCst);
        let mut failed = Vec::new();
        for victim in &victims {
            if let Err(err) = tokio::fs::remove_file(&victim.path).await
                && err.kind() != std::io::ErrorKind::NotFound
            {
                failed.push(format!("{}: {err}", victim.path.display()));
            }
        }
        if let Some(dir) = self.path.parent()
            && let Ok(handle) = std::fs::File::open(dir)
        {
            let _ = handle.sync_all();
        }
        self.rotations.fetch_add(1, Ordering::SeqCst); // even again
        if !failed.is_empty() {
            // Nothing is lost or resurrected: the floor is durable, readers
            // skip the segments, and the next open removes them.
            bail!(
                "canonical WAL truncation through {through} could not delete {} segment(s): {}",
                failed.len(),
                failed.join("; ")
            );
        }
        Ok(WalTruncation {
            segments: victims.len(),
            truncated_through: through,
        })
    }

    /// P2.1 (ADR-097 S2): seal the active file into a segment once it reaches
    /// `bytes`, so later range reads and truncation work segment by segment
    /// instead of over one ever-growing file. `0` disables rotation.
    pub fn enable_segment_rotation(&self, bytes: u64) {
        self.segment_bytes.store(bytes, Ordering::SeqCst);
    }

    /// Seal the active file: rename it to `{path}.{first_seq:020}.seg`. Called
    /// under the append lock after a synced append, so the sealed segment holds
    /// complete frames. An interrupted seal with a trailer is recovered at boot.
    async fn rotate_active(&self) -> Result<()> {
        let _hold = HoldTimer::start(&wal_cost_metrics().rotate_hold);
        let summary = {
            let active = self.active.lock();
            if active.first_seq.is_none() {
                return Ok(());
            }
            active.clone()
        };
        let Some(first_seq) = summary.first_seq else {
            return Ok(());
        };
        let sealed_path = sealed_segment_path(&self.path, first_seq);
        // Odd generation FIRST — the seqlock exists for READERS: an even
        // generation while the section bytes are visible in the active file
        // lets a concurrent change-feed poll hard-fail on them (the same
        // discipline truncate_below follows: odd before touching disk).
        self.rotations.fetch_add(1, Ordering::SeqCst);
        let result = self
            .seal_active(summary, sealed_path)
            .await
            .and_then(|()| self.fence.ensure_owner())
            .map_err(|error| self.indeterminate_append(error));
        self.rotations.fetch_add(1, Ordering::SeqCst);
        result
    }

    async fn seal_active(&self, summary: SegmentSummary, sealed_path: PathBuf) -> Result<()> {
        // TD-WALBOOT-1: the summary section rides inside the segment (one
        // object, one suffix read at boot). The format marker rises to 4
        // (WAL_SECTION_FORMAT) before the FIRST section a directory sees.
        self.fence.ensure_owner()?;
        // A torn trailer has no frame header. Lease-enforced writers seal
        // synced frames directly, so their successor can recover the segment
        // even when the lease expires during a rotation operation.
        let mut trailer_written = false;
        if summary_trailer_enabled() && !self.fence.enforces_lease() {
            if !self.trailer_format_raised.swap(true, Ordering::SeqCst)
                && let Some(dir) = self.path.parent()
                && crate::services::storage_format::raise_data_format(
                    dir,
                    crate::services::storage_format::WAL_SECTION_FORMAT,
                )
                .is_err()
            {
                tracing::warn!(
                    "canonical WAL: could not raise the data format for summary sections;                      skipping them for this process"
                );
                self.trailer_format_raised.store(false, Ordering::SeqCst);
            } else {
                trailer_written = append_summary_trailer(&self.path, &summary, &self.fence).await?;
            }
        }
        self.fence.ensure_owner()?;
        if let Err(err) = tokio::fs::rename(&self.path, &sealed_path).await {
            if trailer_written {
                return Err(err).context("sealing a WAL file with a synced summary section");
            }
            tracing::warn!(
                wal = %self.path.display(),
                segment = %sealed_path.display(),
                error = %err,
                "canonical WAL: segment rotation failed; continuing on the active file"
            );
            return Ok(());
        }
        let ownership = self.fence.ensure_owner();
        if ownership.is_ok()
            && let Some(dir) = self.path.parent()
            && let Ok(handle) = std::fs::File::open(dir)
        {
            let _ = handle.sync_all();
        }
        let mut sealed_summary = summary;
        sealed_summary.path = sealed_path;
        self.sealed.write().push(sealed_summary);
        *self.active.lock() = SegmentSummary::new(self.path.clone());
        SEGMENT_ROTATIONS.inc();
        ownership
    }

    /// Entries with `sequence_number > since` from every segment that can hold
    /// an entry for `collection_id`, oldest first. Segments whose summary rules
    /// the collection out are not read, so a change-feed read costs the
    /// segments it needs, not the whole log. Entries of other collections in a
    /// read segment are returned too; callers filter by collection.
    pub async fn read_entries_since(
        &self,
        collection_id: &str,
        since: u64,
    ) -> Result<Vec<CanonicalWalEntry>> {
        self.ensure_unpoisoned()?;
        for _ in 0..MAX_ROTATION_RETRIES {
            let generation = self.rotations.load(Ordering::SeqCst);
            if generation % 2 == 1 {
                // A rotation is mid-rename; it finishes in one rename + fsync.
                tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                continue;
            }
            let out = self.read_entries_since_once(collection_id, since).await;
            if self.rotations.load(Ordering::SeqCst) == generation {
                self.ensure_unpoisoned()?;
                return out;
            }
            // The segment set changed under the read (rotation or truncation),
            // so a failure — typically a segment deleted mid-read — is retried
            // rather than reported.
        }
        // Starvation guard: under a sustained rotation/truncation storm the
        // optimistic reads can keep losing. Both run under the append lock, so
        // one read taken under it is stable — guaranteed progress, at the cost
        // of holding appends for one read.
        let _stable = self.append_lock.lock().await;
        self.ensure_unpoisoned()?;
        self.read_entries_since_once(collection_id, since).await
    }

    async fn read_entries_since_once(
        &self,
        collection_id: &str,
        since: u64,
    ) -> Result<Vec<CanonicalWalEntry>> {
        let sealed: Vec<PathBuf> = self
            .sealed
            .read()
            .iter()
            .filter(|s| s.may_contain(collection_id, since))
            .map(|s| s.path.clone())
            .collect();
        let read_active = self.active.lock().may_contain(collection_id, since);
        let mut out = Vec::new();
        for segment in sealed {
            out.extend(
                read_sealed_segment(&segment)
                    .await?
                    .into_iter()
                    .filter(|e| e.sequence_number > since),
            );
        }
        if read_active {
            out.extend(
                read_active_file(&self.path)
                    .await?
                    .into_iter()
                    .filter(|e| e.sequence_number > since),
            );
        }
        Ok(out)
    }

    /// Make every multi-operation `append_operations` a single all-or-nothing
    /// group frame. The system catalog always needs atomic batches. The
    /// shared pgwire canonical WAL opts in under `[oltp] atomic_commit`.
    pub fn enable_atomic_groups(&self) {
        self.atomic_groups.store(true, Ordering::SeqCst);
    }

    /// Replace the writer fence (tests inject their own; production uses the
    /// process-wide one).
    pub fn with_writer_fence(mut self, fence: Arc<WriterFence>) -> Self {
        self.fence = fence;
        self
    }

    /// Once bytes may have reached the WAL, lost ownership leaves the
    /// outcome to recovery. A former writer must never truncate the frame.
    fn ensure_pending_append_authority(&self) -> Result<()> {
        self.fence
            .ensure_owner()
            .map_err(|error| self.indeterminate_append(error))
    }

    fn indeterminate_append(&self, error: anyhow::Error) -> anyhow::Error {
        self.poisoned.store(true, Ordering::SeqCst);
        WalAppendIndeterminate(format!("{error:#}")).into()
    }

    fn ensure_unpoisoned(&self) -> Result<()> {
        if self.poisoned.load(Ordering::SeqCst) {
            bail!(WalAppenderPoisoned);
        }
        Ok(())
    }

    /// Assign sequences, encode, write, `sync_data`, then publish the new
    /// sequence floor and per-collection high-water marks. `group` writes one
    /// version-2 frame; otherwise one version-1 frame per entry. Fault hooks run
    /// only on the atomic path.
    async fn append_entries(
        &self,
        operations: Vec<(CanonicalOperation, Option<String>)>,
        group: bool,
        fault_hooks: bool,
        guards: &[DmlLockGuard],
    ) -> Result<Vec<CanonicalWalEntry>> {
        if operations.is_empty() {
            return Ok(Vec::new());
        }

        let _guard = self.append_lock.lock().await;
        // Checked under the append lock so no write races past a tripped fence.
        self.ensure_unpoisoned()?;
        self.fence.ensure_owner()?;
        // Test seams only exist in debug builds: a release server can never be
        // aborted through an environment variable.
        let fault = if fault_hooks && cfg!(debug_assertions) {
            armed_commit_fault()
        } else {
            None
        };
        if fault == Some(AppendFault::FailBefore) {
            bail!("injected fault: {COMMIT_FAULT_ENV}=fail_before_append");
        }

        let base_sequence = self.next_sequence.load(Ordering::SeqCst);
        let entries: Vec<CanonicalWalEntry> = operations
            .into_iter()
            .enumerate()
            .map(|(offset, (operation, tenant_id))| {
                CanonicalWalEntry::new(base_sequence + offset as u64 + 1, operation, tenant_id)
            })
            .collect();

        let mut frames = Vec::new();
        if group {
            encode_group_frame(&entries, &mut frames)
                .context("encoding canonical WAL group frame")?;
        } else {
            for entry in &entries {
                encode_frame(entry, &mut frames).context("encoding canonical WAL frame")?;
            }
        }

        let mut file = tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .await
            .with_context(|| format!("opening canonical WAL {}", self.path.display()))?;

        let write_len = if matches!(fault, Some(AppendFault::Torn | AppendFault::FailMidWrite)) {
            frames.len() / 2
        } else {
            frames.len()
        };
        let pre_len = file
            .metadata()
            .await
            .with_context(|| format!("sizing canonical WAL {}", self.path.display()))?
            .len();
        if !guards.is_empty() {
            // This is inside the append lock, after planning and the file
            // open. A guard validated before queuing for the lock may already
            // name an expired generation by the time it can write.
            let valid = tokio::time::timeout(
                std::time::Duration::from_secs(5),
                DmlLockGuard::validate_for_commit(guards),
            )
            .await
            .context("timed out confirming the DML lease generations before WAL append")??;
            if !valid {
                return Err(crate::services::txn_staging::TxnSerializationConflict(
                    "the transaction no longer owns every acquired DML lease".into(),
                )
                .into());
            }
        }
        self.fence.ensure_owner()?;
        let written = async {
            file.write_all(&frames[..write_len])
                .await
                .with_context(|| format!("writing canonical WAL {}", self.path.display()))?;
            file.flush()
                .await
                .with_context(|| format!("flushing canonical WAL {}", self.path.display()))?;
            if fault == Some(AppendFault::FailMidWrite) {
                bail!("injected fault: write failed after a partial frame (ENOSPC)");
            }
            Ok::<(), anyhow::Error>(())
        }
        .await;
        self.ensure_pending_append_authority()?;
        // (error, failed_at_sync): which stage failed decides whether a
        // rollback can make the outcome determinate.
        let failure = match written {
            Err(err) => Some((err, false)),
            Ok(()) if fault == Some(AppendFault::FailSync) => {
                Some((anyhow!("injected fault: sync_data failed"), true))
            }
            Ok(()) => match file.sync_data().await {
                Ok(()) => None,
                Err(err) => Some((
                    anyhow::Error::new(err)
                        .context(format!("syncing canonical WAL {}", self.path.display())),
                    true,
                )),
            },
        };
        #[cfg(test)]
        if failure.is_none()
            && let Some(after_sync) = &self.after_sync
        {
            after_sync();
        }
        // The filesystem awaits may outlast the ownership lease. This check
        // precedes rollback, watermark publication and segment rotation.
        self.ensure_pending_append_authority()?;
        if let Some((err, failed_at_sync)) = failure {
            // Bytes may have reached the file. Roll the file back to its
            // pre-append length (still under the append lock) so a partial frame
            // can never sit in front of later, acknowledged frames. A failed
            // `sync_data` is treated as indeterminate even after a rollback:
            // after an fsync error the kernel's page state is not trustworthy.
            let rolled_back = async {
                file.set_len(pre_len).await?;
                file.sync_data().await
            }
            .await;
            self.ensure_pending_append_authority()?;
            if rolled_back.is_err() || failed_at_sync {
                self.poisoned.store(true, Ordering::SeqCst);
                tracing::error!(
                    wal = %self.path.display(),
                    error = %format!("{err:#}"),
                    rollback = ?rolled_back.err(),
                    "canonical WAL append failed indeterminately; appender poisoned"
                );
                bail!(WalAppendIndeterminate(format!("{err:#}")));
            }
            return Err(
                err.context("canonical WAL append failed and was rolled back; nothing was written")
            );
        }
        if matches!(fault, Some(AppendFault::Torn | AppendFault::AbortAfter)) {
            tracing::error!(fault = ?fault, "{COMMIT_FAULT_ENV}: aborting the process (test crash point)");
            std::process::abort();
        }

        self.next_sequence
            .store(base_sequence + entries.len() as u64, Ordering::SeqCst);

        // TD-OLAP-17: bump the per-collection high-water so `read_changes_since`
        // can skip the O(WAL) scan for collections that haven't advanced past a
        // reader's `since_lsn`. Still under `append_lock` (held above) and after
        // `sync_data`, so a reader that observes this high-water is guaranteed the
        // entry is durable.
        {
            let mut maxes = self.collection_max.lock();
            for entry in &entries {
                if let Some(c) = collection_id_of(&entry.operation) {
                    let cur = maxes.entry(c.to_string()).or_insert(0);
                    if entry.sequence_number > *cur {
                        *cur = entry.sequence_number;
                    }
                }
            }
        }
        {
            let mut active = self.active.lock();
            for entry in &entries {
                active.observe(entry);
            }
        }

        // P2.1: seal the active file once it is large enough. Still under the
        // append lock, after `sync_data`, so the next append opens a fresh file.
        let segment_bytes = self.segment_bytes.load(Ordering::SeqCst);
        if segment_bytes > 0 && pre_len + frames.len() as u64 >= segment_bytes {
            drop(file);
            self.rotate_active().await?;
        }
        #[cfg(test)]
        if let Some(before_ack) = &self.before_ack {
            before_ack();
        }
        self.ensure_pending_append_authority()?;

        Ok(entries)
    }

    /// Path backing this WAL appender.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Raise the next-assigned sequence floor so future appends never reuse a
    /// sequence at or below `floor` (monotonic — a lower floor is ignored).
    ///
    /// `next_sequence` is otherwise derived from the on-disk WAL's highest frame.
    /// That is correct only while the WAL still carries the full history; once a
    /// snapshot watermark advances *past* the on-disk frames — the WAL was
    /// compacted to empty (Phase 3), or this pod adopted a *peer's* snapshot
    /// whose watermark lives in a different local sequence space (Phase 6b) — the
    /// file-derived floor sits below the snapshot's `applied_seq`. A fresh append
    /// would then land at a sequence the in-RAM authority has already applied and
    /// be idempotently dropped on fold. Seeding the floor from the snapshot
    /// watermark at open closes that gap.
    pub fn advance_sequence_floor(&self, floor: u64) {
        self.next_sequence.fetch_max(floor, Ordering::SeqCst);
    }

    /// Read all complete entries currently present in the WAL: every sealed
    /// segment, oldest first, then the active file.
    pub async fn read_entries(&self) -> Result<Vec<CanonicalWalEntry>> {
        if let Some(entries) = try_read_entries_from_path(&self.path, MAX_ROTATION_RETRIES).await? {
            return Ok(entries);
        }
        // Same starvation guard as `read_entries_since`: rotation and
        // truncation hold the append lock, so this attempt cannot race them.
        let _stable = self.append_lock.lock().await;
        try_read_entries_from_path(&self.path, 1)
            .await?
            .context("canonical WAL changed under the append lock")
    }

    /// Read all complete entries from a framed WAL path.
    pub async fn read_entries_from_path(path: impl AsRef<Path>) -> Result<Vec<CanonicalWalEntry>> {
        read_entries_from_path(path.as_ref()).await
    }
}

/// Root bridge from [`proximadb_storage_ports::CanonicalWalReaderPort`] to
/// [`FramedTableWalAppender::read_entries_from_path`], so graph engines can read
/// the canonical WAL for TD-066 checkpoint-LSN correlation without naming the
/// concrete appender.
pub(crate) struct CanonicalWalReaderBridge;

#[async_trait]
impl proximadb_storage_ports::CanonicalWalReaderPort for CanonicalWalReaderBridge {
    async fn read_entries(&self, canonical_wal_path: &Path) -> Result<Vec<CanonicalWalEntry>> {
        FramedTableWalAppender::read_entries_from_path(canonical_wal_path).await
    }
}

#[async_trait]
impl TableWalAppender for FramedTableWalAppender {
    fn ensure_writer_authority(&self) -> Result<()> {
        self.fence.ensure_owner()
    }

    fn ensure_wal_readable(&self) -> Result<()> {
        self.ensure_unpoisoned()
    }

    fn has_readable_log(&self) -> bool {
        true
    }

    async fn read_all_entries(&self) -> Result<Vec<CanonicalWalEntry>> {
        self.read_entries().await
    }

    async fn read_entries_since(
        &self,
        collection_id: &str,
        since: u64,
    ) -> Result<Vec<CanonicalWalEntry>> {
        FramedTableWalAppender::read_entries_since(self, collection_id, since).await
    }

    async fn append_operations(
        &self,
        operations: Vec<CanonicalOperation>,
        tenant_id: Option<String>,
    ) -> Result<Vec<CanonicalWalEntry>> {
        let group = operations.len() > 1 && self.atomic_groups.load(Ordering::SeqCst);
        let operations = operations
            .into_iter()
            .map(|operation| (operation, tenant_id.clone()))
            .collect();
        self.append_entries(operations, group, false, &[]).await
    }

    async fn append_operations_atomic(
        &self,
        operations: Vec<(CanonicalOperation, Option<String>)>,
    ) -> Result<Vec<CanonicalWalEntry>> {
        self.append_operations_atomic_with_dml_guards(operations, &[])
            .await
    }

    async fn append_operations_atomic_with_dml_guards(
        &self,
        operations: Vec<(CanonicalOperation, Option<String>)>,
        guards: &[DmlLockGuard],
    ) -> Result<Vec<CanonicalWalEntry>> {
        // A single operation is already atomic as a version-1 frame; using it
        // keeps one-row commits readable by binaries that predate groups.
        let group = operations.len() > 1;
        self.append_entries(operations, group, true, guards).await
    }

    fn collection_max_sequence_for(&self, collection_id: &str) -> Option<u64> {
        self.collection_max.lock().get(collection_id).copied()
    }

    fn tracks_collection_high_water(&self) -> bool {
        true
    }

    fn last_sequence(&self) -> Option<u64> {
        Some(FramedTableWalAppender::last_sequence(self))
    }

    fn retained_from(&self) -> u64 {
        FramedTableWalAppender::retained_from(self)
    }

    async fn pin_history(
        &self,
        snapshot_lsn: &(dyn Fn(u64) -> u64 + Send + Sync),
    ) -> Result<Option<(u64, WalHistoryPin)>> {
        FramedTableWalAppender::pin_history(self, snapshot_lsn)
            .await
            .map(Some)
    }
}

/// In-memory `TableWalAppender` used when no on-disk canonical WAL is
/// configured. Operations are stored in a `Mutex<Vec<CanonicalWalEntry>>`
/// keyed by a single monotonic counter so consumers that need to replay or
/// inspect appended entries can do so.
///
/// Intended for test paths and the `opt_config = None` boot path where the
/// shared canonical WAL is not opened. Not durable — entries are lost when
/// the process exits.
pub struct MemoryTableWalAppender {
    next_sequence: AtomicU64,
    entries: Mutex<Vec<CanonicalWalEntry>>,
    /// TD-OLAP-17 per-collection high-water (see `FramedTableWalAppender`).
    collection_max: parking_lot::Mutex<std::collections::HashMap<String, u64>>,
}

impl MemoryTableWalAppender {
    /// Build an empty in-memory appender.
    pub fn new() -> Self {
        Self {
            next_sequence: AtomicU64::new(0),
            entries: Mutex::new(Vec::new()),
            collection_max: parking_lot::Mutex::new(std::collections::HashMap::new()),
        }
    }

    /// Snapshot the currently appended entries. Cheap clone; intended for
    /// tests + the rank-profile store's in-memory recovery path.
    pub async fn entries(&self) -> Vec<CanonicalWalEntry> {
        self.entries.lock().await.clone()
    }
}

impl Default for MemoryTableWalAppender {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl TableWalAppender for MemoryTableWalAppender {
    async fn append_operations(
        &self,
        operations: Vec<CanonicalOperation>,
        tenant_id: Option<String>,
    ) -> Result<Vec<CanonicalWalEntry>> {
        if operations.is_empty() {
            return Ok(Vec::new());
        }
        let base = self.next_sequence.load(Ordering::SeqCst);
        let entries: Vec<CanonicalWalEntry> = operations
            .into_iter()
            .enumerate()
            .map(|(offset, op)| {
                CanonicalWalEntry::new(base + offset as u64 + 1, op, tenant_id.clone())
            })
            .collect();
        self.next_sequence
            .store(base + entries.len() as u64, Ordering::SeqCst);
        self.entries.lock().await.extend(entries.clone());
        // TD-OLAP-17: bump the per-collection high-water (see FramedTableWalAppender).
        {
            let mut maxes = self.collection_max.lock();
            for entry in &entries {
                if let Some(c) = collection_id_of(&entry.operation) {
                    let cur = maxes.entry(c.to_string()).or_insert(0);
                    if entry.sequence_number > *cur {
                        *cur = entry.sequence_number;
                    }
                }
            }
        }
        Ok(entries)
    }

    /// All-or-nothing by construction (one push under the entries lock); the
    /// lock is taken BEFORE allocating sequences so concurrent appends cannot
    /// interleave inside a group.
    async fn append_operations_atomic(
        &self,
        operations: Vec<(CanonicalOperation, Option<String>)>,
    ) -> Result<Vec<CanonicalWalEntry>> {
        if operations.is_empty() {
            return Ok(Vec::new());
        }
        let mut stored = self.entries.lock().await;
        let base = self.next_sequence.load(Ordering::SeqCst);
        let entries: Vec<CanonicalWalEntry> = operations
            .into_iter()
            .enumerate()
            .map(|(offset, (op, tenant))| {
                CanonicalWalEntry::new(base + offset as u64 + 1, op, tenant)
            })
            .collect();
        self.next_sequence
            .store(base + entries.len() as u64, Ordering::SeqCst);
        stored.extend(entries.clone());
        drop(stored);
        {
            let mut maxes = self.collection_max.lock();
            for entry in &entries {
                if let Some(c) = collection_id_of(&entry.operation) {
                    let cur = maxes.entry(c.to_string()).or_insert(0);
                    if entry.sequence_number > *cur {
                        *cur = entry.sequence_number;
                    }
                }
            }
        }
        Ok(entries)
    }

    /// TD-OLAP-17: surface the in-memory entries through the trait so
    /// `read_changes_since` (the CDC feed + OLAP delta merge) works on the
    /// `opt_config = None` boot path that uses this appender. Without this
    /// override the trait default returned empty, so the change-feed was silently
    /// empty for in-memory WALs.
    fn has_readable_log(&self) -> bool {
        true
    }

    async fn read_all_entries(&self) -> Result<Vec<CanonicalWalEntry>> {
        Ok(self.entries().await)
    }

    fn last_sequence(&self) -> Option<u64> {
        Some(self.next_sequence.load(Ordering::SeqCst))
    }

    fn collection_max_sequence_for(&self, collection_id: &str) -> Option<u64> {
        self.collection_max.lock().get(collection_id).copied()
    }

    fn tracks_collection_high_water(&self) -> bool {
        true
    }
}

#[derive(Debug)]
struct WalRecoveryState {
    last_sequence: u64,
    /// TD-OLAP-17 recovery rebuild: per-collection high-water seeded from the
    /// recovered entries, so read-only-after-restart tables fast-path immediately.
    collection_max: std::collections::HashMap<String, u64>,
    valid_len: u64,
    file_len: u64,
    /// Bytes after `valid_len` (the torn tail), quarantined before truncation.
    tail: Vec<u8>,
    /// Entries recovered from the active file (seeds its segment summary).
    active_entries: Vec<CanonicalWalEntry>,
}

async fn recover_wal_state(path: &Path) -> Result<WalRecoveryState> {
    let bytes = match tokio::fs::read(path).await {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Ok(WalRecoveryState {
                last_sequence: 0,
                collection_max: std::collections::HashMap::new(),
                valid_len: 0,
                file_len: 0,
                tail: Vec::new(),
                active_entries: Vec::new(),
            });
        }
        Err(err) => {
            return Err(err).with_context(|| format!("opening canonical WAL {}", path.display()));
        }
    };

    let scan = scan_wal_bytes(&bytes, path)?;
    let last_sequence = scan
        .entries
        .iter()
        .map(|entry| entry.sequence_number)
        .max()
        .unwrap_or(0);
    // TD-OLAP-17 recovery rebuild: seed the per-collection high-water from the
    // recovered entries so a read-mostly table fast-paths immediately after a
    // restart, without waiting for the next write to repopulate it. No extra I/O
    // — `scan_wal_bytes` already parsed every entry for `last_sequence`.
    let mut collection_max: std::collections::HashMap<String, u64> =
        std::collections::HashMap::new();
    for entry in &scan.entries {
        if let Some(c) = collection_id_of(&entry.operation) {
            let cur = collection_max.entry(c.to_string()).or_insert(0);
            if entry.sequence_number > *cur {
                *cur = entry.sequence_number;
            }
        }
    }

    Ok(WalRecoveryState {
        last_sequence,
        collection_max,
        valid_len: scan.valid_len as u64,
        file_len: bytes.len() as u64,
        tail: bytes[scan.valid_len..].to_vec(),
        active_entries: scan.entries,
    })
}

/// Every complete entry of the WAL at `path`: sealed segments oldest first, then
/// the active file (P2.1). A WAL that never rotated is just its active file.
async fn read_entries_from_path(path: &Path) -> Result<Vec<CanonicalWalEntry>> {
    // No appender here to lock, so back off between attempts instead: a
    // reader racing a rotation/truncation storm sleeps a little longer each
    // time, until it lands in a quiet window.
    for attempt in 0..MAX_ROTATION_RETRIES {
        if let Some(entries) = try_read_entries_from_path(path, 1).await? {
            return Ok(entries);
        }
        let backoff = (attempt as u64 + 1).min(20);
        tokio::time::sleep(std::time::Duration::from_millis(backoff)).await;
    }
    bail!(
        "canonical WAL {} kept rotating during a read; retry later",
        path.display()
    )
}

/// Up to `attempts` optimistic reads of the WAL at `path`; `None` when every
/// attempt overlapped a change of the segment set.
async fn try_read_entries_from_path(
    path: &Path,
    attempts: usize,
) -> Result<Option<Vec<CanonicalWalEntry>>> {
    // A rotation between listing the segments and reading the active file would
    // move entries out of the file we are about to read; the segment list then
    // differs on the second look, and we re-read.
    'attempt: for _ in 0..attempts {
        let truncated_through = read_floor_marker(path).await?;
        let segments = discover_sealed_segments(path).await?;
        let mut out = Vec::new();
        for (_, segment) in &segments {
            match read_sealed_segment(segment).await {
                Ok(entries) => out.extend(entries),
                // Truncated (or rotated away) between listing and reading.
                Err(err)
                    if err.chain().any(|cause| {
                        cause
                            .downcast_ref::<std::io::Error>()
                            .is_some_and(|io| io.kind() == std::io::ErrorKind::NotFound)
                    }) =>
                {
                    continue 'attempt;
                }
                Err(err) => return Err(err),
            }
        }
        out.extend(read_active_file(path).await?);
        if discover_sealed_segments(path).await? == segments {
            // A segment whose delete failed after its floor was recorded is no
            // longer history.
            out.retain(|e| e.sequence_number > truncated_through);
            return Ok(Some(out));
        }
    }
    Ok(None)
}

/// Complete entries of the active WAL file (a missing file reads as empty).
async fn read_active_file(path: &Path) -> Result<Vec<CanonicalWalEntry>> {
    let bytes = match tokio::fs::read(path).await {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => {
            return Err(err).with_context(|| format!("opening canonical WAL {}", path.display()));
        }
    };
    let bytes: &[u8] = trim_summary_section(&bytes);
    Ok(scan_wal_bytes(bytes, path)?.entries)
}

/// Write `bytes` to a new file and fsync it.
async fn write_synced(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = tokio::fs::File::create(path).await?;
    file.write_all(bytes).await?;
    file.sync_all().await?;
    Ok(())
}

async fn truncate_wal(path: &Path, valid_len: u64) -> Result<()> {
    let file = tokio::fs::OpenOptions::new()
        .write(true)
        .open(path)
        .await
        .with_context(|| format!("opening canonical WAL {} for truncation", path.display()))?;
    file.set_len(valid_len)
        .await
        .with_context(|| format!("truncating canonical WAL {}", path.display()))
}

#[derive(Debug)]
struct WalScan {
    entries: Vec<CanonicalWalEntry>,
    valid_len: usize,
}

fn scan_wal_bytes(bytes: &[u8], path: &Path) -> Result<WalScan> {
    let mut entries = Vec::new();
    let mut offset = 0;

    while offset < bytes.len() {
        let decoded = match decode_frame(&bytes[offset..]) {
            Ok(decoded) => decoded,
            // A zero-extended tail (the file grew but the data blocks never
            // landed) is a torn, unacknowledged write — not corruption. Every
            // other decode failure stays a hard error: a non-zero bad frame may
            // be a committed frame from a newer binary or real corruption, and
            // must never be silently dropped (ADR-095 review B2).
            Err(_) if bytes[offset..].iter().all(|byte| *byte == 0) => break,
            Err(err) => {
                return Err(err).with_context(|| {
                    format!(
                        "decoding canonical WAL frame at byte {} in {}",
                        offset,
                        path.display()
                    )
                });
            }
        };
        match decoded {
            Some((frame_entries, consumed)) => {
                entries.extend(frame_entries);
                offset += consumed;
            }
            None => break,
        }
    }

    Ok(WalScan {
        entries,
        valid_len: offset,
    })
}

fn encode_frame(entry: &CanonicalWalEntry, out: &mut Vec<u8>) -> Result<()> {
    let payload = rmp_serde::to_vec_named(entry).context("serializing canonical WAL payload")?;
    let payload_len: u32 = payload
        .len()
        .try_into()
        .context("canonical WAL payload exceeds u32 frame size")?;
    let payload_crc = checksum(&payload);

    out.extend_from_slice(FRAME_MAGIC);
    out.extend_from_slice(&FRAME_VERSION.to_le_bytes());
    out.push(CODEC_MSGPACK_NAMED);
    out.push(0);
    out.extend_from_slice(&entry.sequence_number.to_le_bytes());
    out.extend_from_slice(&payload_len.to_le_bytes());
    out.extend_from_slice(&payload_crc.to_le_bytes());
    out.extend_from_slice(&payload);

    Ok(())
}

/// Encode `entries` as ONE version-2 frame: one header, one CRC over the whole
/// group. A crash anywhere inside it leaves an incomplete frame, which recovery
/// drops whole — never a prefix of the group.
fn encode_group_frame(entries: &[CanonicalWalEntry], out: &mut Vec<u8>) -> Result<()> {
    let first = entries
        .first()
        .ok_or_else(|| anyhow!("canonical WAL group frame needs at least one entry"))?;
    let payload =
        rmp_serde::to_vec_named(entries).context("serializing canonical WAL group payload")?;
    let payload_len: u32 = payload
        .len()
        .try_into()
        .context("canonical WAL group payload exceeds u32 frame size")?;
    let payload_crc = checksum(&payload);

    out.extend_from_slice(FRAME_MAGIC);
    out.extend_from_slice(&FRAME_VERSION_GROUP.to_le_bytes());
    out.push(CODEC_MSGPACK_NAMED);
    out.push(0);
    out.extend_from_slice(&first.sequence_number.to_le_bytes());
    out.extend_from_slice(&payload_len.to_le_bytes());
    out.extend_from_slice(&payload_crc.to_le_bytes());
    out.extend_from_slice(&payload);

    Ok(())
}

/// Atomically rewrite the canonical WAL at `path` so it contains exactly
/// `entries`, **preserving their original `sequence_number`s**. Writes a temp
/// file, fsyncs it, atomically renames it over `path`, then best-effort fsyncs
/// the parent directory so the rename is durable.
///
/// Used by the system catalog to compact its WAL after a durable snapshot: the
/// snapshot covers every mutation up to its watermark LSN, so the WAL is
/// rewritten to keep only the entries after it. Because the sequence numbers are
/// preserved verbatim (not reassigned), the live appender's monotonic counter
/// and the snapshot watermark stay consistent across the rewrite.
pub async fn rewrite_canonical_wal(path: &Path, entries: &[CanonicalWalEntry]) -> Result<()> {
    // A rotated WAL keeps history in sealed segments this rewrite would not
    // touch, so a rewrite could resurrect or duplicate entries. Rotation and
    // rewrite-compaction are separate retention mechanisms; refuse the mix.
    if !discover_sealed_segments(path).await?.is_empty() {
        bail!(
            "refusing to rewrite canonical WAL {}: it has sealed segments (segment \
             rotation and rewrite-compaction must not be combined)",
            path.display()
        );
    }
    let mut frames = Vec::new();
    for entry in entries {
        encode_frame(entry, &mut frames)?;
    }
    let tmp = path.with_extension("wal-compact-tmp");
    {
        let mut file = tokio::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp)
            .await
            .with_context(|| format!("opening compaction temp {}", tmp.display()))?;
        file.write_all(&frames)
            .await
            .with_context(|| format!("writing compaction temp {}", tmp.display()))?;
        file.flush().await?;
        file.sync_data()
            .await
            .with_context(|| format!("fsync compaction temp {}", tmp.display()))?;
    }
    tokio::fs::rename(&tmp, path)
        .await
        .with_context(|| format!("atomically replacing canonical WAL {}", path.display()))?;
    if let Some(dir) = path.parent()
        && let Ok(handle) = std::fs::File::open(dir)
    {
        let _ = handle.sync_all();
    }
    Ok(())
}

/// Decode one frame. Version 1 yields one entry; version 2 yields its whole
/// group. `Ok(None)` = an incomplete trailing frame (torn write).
fn decode_frame(bytes: &[u8]) -> Result<Option<(Vec<CanonicalWalEntry>, usize)>> {
    if bytes.len() < FRAME_HEADER_LEN {
        return Ok(None);
    }

    let mut offset = 0;

    let magic = &bytes[offset..offset + FRAME_MAGIC.len()];
    offset += FRAME_MAGIC.len();
    if magic != FRAME_MAGIC {
        bail!("invalid canonical WAL frame magic");
    }

    let version = read_u16(bytes, &mut offset)?;
    if version != FRAME_VERSION && version != FRAME_VERSION_GROUP {
        bail!("unsupported canonical WAL frame version {version}");
    }

    let codec = bytes[offset];
    offset += 1;
    if codec != CODEC_MSGPACK_NAMED {
        bail!("unsupported canonical WAL codec {codec}");
    }

    let _flags = bytes[offset];
    offset += 1;

    let header_sequence = read_u64(bytes, &mut offset)?;
    let payload_len = read_u32(bytes, &mut offset)? as usize;
    let expected_crc = read_u32(bytes, &mut offset)?;

    let frame_len = FRAME_HEADER_LEN
        .checked_add(payload_len)
        .ok_or_else(|| anyhow!("canonical WAL frame length overflow"))?;
    if bytes.len() < frame_len {
        return Ok(None);
    }

    let payload = &bytes[offset..frame_len];
    let actual_crc = checksum(payload);
    if actual_crc != expected_crc {
        bail!("canonical WAL payload checksum mismatch");
    }

    if version == FRAME_VERSION_GROUP {
        let entries: Vec<CanonicalWalEntry> =
            rmp_serde::from_slice(payload).context("deserializing canonical WAL group payload")?;
        if entries.is_empty() {
            bail!("canonical WAL group frame at sequence {header_sequence} is empty");
        }
        for (index, entry) in entries.iter().enumerate() {
            let expected = header_sequence + index as u64;
            if entry.sequence_number != expected {
                bail!(
                    "canonical WAL group frame sequences are not contiguous: expected {}, found {}",
                    expected,
                    entry.sequence_number
                );
            }
        }
        return Ok(Some((entries, frame_len)));
    }

    let entry: CanonicalWalEntry =
        rmp_serde::from_slice(payload).context("deserializing canonical WAL payload")?;
    if entry.sequence_number != header_sequence {
        bail!(
            "canonical WAL header sequence {} does not match payload sequence {}",
            header_sequence,
            entry.sequence_number
        );
    }

    Ok(Some((vec![entry], frame_len)))
}

fn checksum(payload: &[u8]) -> u32 {
    let mut hasher = Crc32Hasher::new();
    hasher.update(payload);
    hasher.finalize()
}

// Each `read_uN` helper takes an `&[u8]` and an offset, slices N bytes,
// and converts to a fixed-size array via `try_into`. The `.get(...)?`
// returns `None` when the slice would overrun, so by the time we hit
// `try_into`, the source slice is exactly N bytes long and the conversion
// is infallible. The `expect` is a documented "slice length matches array
// size" invariant — keep it inline so future readers see why panic is
// unreachable.
#[allow(clippy::expect_used)]
fn read_u16(bytes: &[u8], offset: &mut usize) -> Result<u16> {
    let end = *offset + 2;
    let value = bytes
        .get(*offset..end)
        .ok_or_else(|| anyhow!("canonical WAL frame missing u16"))?;
    *offset = end;
    Ok(u16::from_le_bytes(
        value.try_into().expect("u16 slice length"),
    ))
}

#[allow(clippy::expect_used)]
fn read_u32(bytes: &[u8], offset: &mut usize) -> Result<u32> {
    let end = *offset + 4;
    let value = bytes
        .get(*offset..end)
        .ok_or_else(|| anyhow!("canonical WAL frame missing u32"))?;
    *offset = end;
    Ok(u32::from_le_bytes(
        value.try_into().expect("u32 slice length"),
    ))
}

#[allow(clippy::expect_used)]
fn read_u64(bytes: &[u8], offset: &mut usize) -> Result<u64> {
    let end = *offset + 8;
    let value = bytes
        .get(*offset..end)
        .ok_or_else(|| anyhow!("canonical WAL frame missing u64"))?;
    *offset = end;
    Ok(u64::from_le_bytes(
        value.try_into().expect("u64 slice length"),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proximadb_records::ProximaRecord;
    use proximadb_storage_common::ProjectionDirective;
    use std::sync::Arc;

    /// ADR-097 data format 2: the frame layout is frozen — `[magic "PXWAL001"]
    /// [version u16 LE][codec u8][flags u8][sequence u64 LE][payload_len u32 LE]
    /// [payload_crc32 u32 LE][payload]`, version 1 for one entry and 2 for a
    /// group. The frozen frames below were built outside this code (Python:
    /// `struct` + `zlib.crc32` over the payloads frozen in
    /// `proximadb-storage-common/tests/wal_format_compat.rs`), so they check
    /// the codec against an independent oracle. Never regenerate them to make
    /// a failure go away; a new format adds a new pair.
    #[tokio::test]
    async fn format_2_frames_still_decode_and_todays_writer_emits_the_same_header() {
        const SINGLE_V1: &str = "505857414c303031010001000f000000000000006700000089ed228684af73657175656e63655f6e756d6265720fac74696d657374616d705f6d73cf00000199c82cc000a96f7065726174696f6e81af436174616c6f674d75746174696f6e82a36b6579a9666e3a646f75626c65a5627974657393010203a974656e616e745f6964c0";
        const GROUP_V2: &str = "505857414c303031020001000e00000000000000d0000000cf35ed209284af73657175656e63655f6e756d6265720eac74696d657374616d705f6d73cf00000199c82cc000a96f7065726174696f6e81b35265636f7264506172746974696f6e44726f7081ad636f6c6c656374696f6e5f6964a66f7264657273a974656e616e745f6964c084af73657175656e63655f6e756d6265720fac74696d657374616d705f6d73cf00000199c82cc000a96f7065726174696f6e81af436174616c6f674d75746174696f6e82a36b6579a9666e3a646f75626c65a5627974657393010203a974656e616e745f6964c0";
        let hex = |s: &str| -> Vec<u8> {
            (0..s.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex"))
                .collect()
        };
        let entry = |sequence_number, operation| CanonicalWalEntry {
            sequence_number,
            timestamp_ms: 1_760_000_000_000,
            operation,
            tenant_id: None,
        };
        let drop = entry(
            14,
            CanonicalOperation::RecordPartitionDrop {
                collection_id: "orders".to_string(),
            },
        );
        let catalog = entry(
            15,
            CanonicalOperation::CatalogMutation {
                key: "fn:double".to_string(),
                bytes: vec![1, 2, 3],
            },
        );
        let payloads = |entries: &[CanonicalWalEntry]| -> Vec<Vec<u8>> {
            entries
                .iter()
                .map(|e| rmp_serde::to_vec_named(e).expect("encode"))
                .collect()
        };

        for (frozen, expected, version) in [
            (hex(SINGLE_V1), vec![catalog.clone()], FRAME_VERSION),
            (
                hex(GROUP_V2),
                vec![drop.clone(), catalog.clone()],
                FRAME_VERSION_GROUP,
            ),
        ] {
            // Readable: what format-2 binaries wrote decodes whole.
            let (decoded, consumed) = decode_frame(&frozen)
                .expect("format-2 frame must decode")
                .expect("complete frame");
            assert_eq!(consumed, frozen.len());
            assert_eq!(payloads(&decoded), payloads(&expected));

            // Written the same way today: identical header fields, and the
            // length and CRC describe the payload actually written.
            let mut written = Vec::new();
            if version == FRAME_VERSION {
                encode_frame(&expected[0], &mut written).expect("encode frame");
            } else {
                encode_group_frame(&expected, &mut written).expect("encode group frame");
            }
            assert_eq!(FRAME_HEADER_LEN, 28);
            assert_eq!(
                &written[..20],
                &frozen[..20],
                "magic/version/codec/flags/sequence"
            );
            let len = u32::from_le_bytes(written[20..24].try_into().expect("len")) as usize;
            assert_eq!(len, written.len() - FRAME_HEADER_LEN);
            let crc = u32::from_le_bytes(written[24..28].try_into().expect("crc"));
            assert_eq!(crc, checksum(&written[FRAME_HEADER_LEN..]));
            // And the payload is still named msgpack carrying every key and
            // value format 2 wrote (added keys allowed): a switch to
            // positional arrays, or a rename, fails here even though the
            // writer would agree with itself.
            let as_json = |bytes: &[u8]| -> serde_json::Value {
                rmp_serde::from_slice(bytes).expect("msgpack payload")
            };
            if let Err(drift) = payload_covers(
                &as_json(&written[FRAME_HEADER_LEN..]),
                &as_json(&frozen[FRAME_HEADER_LEN..]),
                "payload",
            ) {
                panic!("format-2 payload drift: {drift}");
            }
        }

        // The file scan reads frozen bytes too, and a torn frame after them
        // (a crash mid-append) is dropped, not misread.
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("frozen.wal");
        let mut file = hex(GROUP_V2);
        file.extend_from_slice(&hex(SINGLE_V1)[..FRAME_HEADER_LEN + 7]);
        std::fs::write(&path, &file).expect("write frozen WAL");
        let read = FramedTableWalAppender::read_entries_from_path(&path)
            .await
            .expect("frozen WAL file must read");
        assert_eq!(payloads(&read), payloads(&[drop, catalog]));
    }

    /// `new` holds every key and value of `old` (recursively, arrays
    /// element-wise); keys only `new` has are additions.
    fn payload_covers(
        new: &serde_json::Value,
        old: &serde_json::Value,
        path: &str,
    ) -> std::result::Result<(), String> {
        use serde_json::Value;
        match (new, old) {
            (Value::Object(new), Value::Object(old)) => old.iter().try_for_each(|(key, old)| {
                let path = format!("{path}.{key}");
                match new.get(key) {
                    Some(new) => payload_covers(new, old, &path),
                    None => Err(format!("{path}: written by format 2, missing now")),
                }
            }),
            (Value::Array(new), Value::Array(old)) if new.len() == old.len() => new
                .iter()
                .zip(old)
                .enumerate()
                .try_for_each(|(i, (new, old))| payload_covers(new, old, &format!("{path}[{i}]"))),
            _ if new == old => Ok(()),
            _ => Err(format!("{path}: format 2 wrote {old}, now {new}")),
        }
    }

    /// TD-WALBOOT-1 measurement harness (advisory, run explicitly):
    /// `cargo test --lib wal_boot_summary_rebuild_cost -- --ignored --nocapture`.
    /// Boot's summary rebuild is claimed O(retained WAL) in full decode; this
    /// times `open()` across sealed-segment counts (3 opens each — the first
    /// includes cold-ish disk reads, the later ones the page-cache floor) so
    /// the sidecar-summary decision rests on data. Dev-profile provenance
    /// unless run with --release; record whichever in the evidence artifact.
    #[tokio::test]
    #[ignore = "TD-WALBOOT-1 measurement harness: advisory, run explicitly"]
    async fn wal_boot_summary_rebuild_cost_measurement() -> Result<()> {
        for segments in [8u32, 32, 128, 512] {
            let dir = tempfile::tempdir()?;
            let wal_path = dir.path().join("boot-cost.wal");
            {
                let wal = FramedTableWalAppender::open(&wal_path).await?;
                // Rotation at 1 byte: every append seals its own segment
                // (the same trick the truncation tests use), so the segment
                // count is exact without payload-size tuning.
                wal.enable_segment_rotation(1);
                for i in 0..segments {
                    wal.append_operations(
                        vec![upsert_operation("boot_cost", &format!("r{i}"))],
                        Some("t".to_string()),
                    )
                    .await?;
                }
            }
            let bytes: u64 = std::fs::read_dir(dir.path())?
                .flatten()
                .filter_map(|e| e.metadata().ok())
                .map(|m| m.len())
                .sum();
            let mut samples_ms = Vec::new();
            for _ in 0..3 {
                let started = std::time::Instant::now();
                let wal = FramedTableWalAppender::open(&wal_path).await?;
                samples_ms.push(started.elapsed().as_millis());
                drop(wal);
            }
            println!(
                "TD-WALBOOT-1 boot rebuild: segments={segments} bytes={bytes} open_ms={samples_ms:?}"
            );
        }
        Ok(())
    }

    /// Seal `segments` one-append segments into a tempdir WAL and return its
    /// path; shared by the summary-section tests.
    async fn seal_segments(dir: &tempfile::TempDir, segments: u32) -> PathBuf {
        let wal_path = dir.path().join("sections.wal");
        let wal = FramedTableWalAppender::open(&wal_path).await.unwrap();
        wal.enable_segment_rotation(1);
        for i in 0..segments {
            wal.append_operations(
                vec![upsert_operation("sec_test", &format!("r{i}"))],
                Some("t1".to_string()),
            )
            .await
            .unwrap();
        }
        wal_path
    }

    /// Every sealed `.seg`'s summary as boot recovered it, for comparisons.
    async fn recovered_summaries(wal_path: &Path) -> Vec<SegmentSummary> {
        let wal = FramedTableWalAppender::open(wal_path).await.unwrap();
        wal.sealed.read().clone()
    }

    #[tokio::test]
    async fn summary_section_round_trips_and_boot_trusts_it() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let wal_path = seal_segments(&dir, 5).await;
        // Every sealed segment ends with the section magic.
        for entry in std::fs::read_dir(dir.path())? {
            let path = entry?.path();
            if path.extension().is_none_or(|e| e != "seg") {
                continue;
            }
            let bytes = std::fs::read(&path)?;
            assert!(
                bytes.len() >= 12 && &bytes[bytes.len() - 8..] == SUMMARY_TRAILER_MAGIC,
                "{} lacks a summary section",
                path.display()
            );
        }
        let with_sections = recovered_summaries(&wal_path).await;
        // Force the decode HONESTLY (review round 1: gating only the write
        // path left the read path trusting the same sections — a vacuous
        // X==X comparison): delete every .idx-less section by truncating
        // each segment to its frames boundary. A fresh re-open then recovers
        // the same facts by full decode, proving the section payload agrees
        // with the frames.
        for entry in std::fs::read_dir(dir.path())? {
            let path = entry?.path();
            if path.extension().is_some_and(|e| e == "seg") {
                let bytes = std::fs::read(&path)?;
                if let Some((frames, _)) = split_summary_trailer(&bytes) {
                    std::fs::write(&path, frames)?;
                }
            }
        }
        let decoded = recovered_summaries(&wal_path).await;
        assert_eq!(with_sections.len(), decoded.len());
        for (section, decode) in with_sections.iter().zip(decoded.iter()) {
            assert_eq!(section.first_seq, decode.first_seq);
            assert_eq!(section.last_seq, decode.last_seq);
            assert_eq!(section.collection_max, decode.collection_max);
            assert_eq!(section.tenants, decode.tenants);
            assert_eq!(section.has_uncollected, decode.has_uncollected);
            assert_eq!(section.first_branch_seq, decode.first_branch_seq);
            assert_eq!(section.branched, decode.branched);
        }
        Ok(())
    }

    #[tokio::test]
    async fn corrupt_summary_section_falls_back_to_decode() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let wal_path = seal_segments(&dir, 3).await;
        // Corrupt one segment's section payload (a byte inside it).
        let mut segs: Vec<_> = std::fs::read_dir(dir.path())?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "seg"))
            .collect();
        segs.sort();
        let victim = segs[1].clone();
        let mut bytes = std::fs::read(&victim)?;
        let idx = bytes.len() - 20;
        bytes[idx] ^= 0xff; // inside the payload region
        std::fs::write(&victim, &bytes)?;
        // Boot still recovers the correct facts via the decode fallback.
        let summaries = recovered_summaries(&wal_path).await;
        assert_eq!(summaries.len(), 3);
        assert_eq!(summaries[1].collection_max.get("sec_test"), Some(&2));
        Ok(())
    }

    #[tokio::test]
    async fn gate_off_writes_no_sections_and_boots_by_decode() -> Result<()> {
        // SAFETY: set before any appender exists; RESTORED before return so
        // a shared-process libtest run (parallel by default — see review
        // round 1) cannot leak the gate-off state into sibling tests.
        unsafe { std::env::set_var("PROXIMADB_WAL_SUMMARY_TRAILER", "0") };
        let result = async {
            let dir = tempfile::tempdir()?;
            let wal_path = seal_segments(&dir, 2).await;
            for entry in std::fs::read_dir(dir.path())? {
                let path = entry?.path();
                if path.extension().is_some_and(|e| e == "seg") {
                    let bytes = std::fs::read(&path)?;
                    assert!(
                        &bytes[bytes.len().saturating_sub(8)..] != SUMMARY_TRAILER_MAGIC,
                        "gate off must write no sections"
                    );
                }
            }
            let summaries = recovered_summaries(&wal_path).await;
            assert_eq!(summaries.len(), 2);
            Ok::<(), anyhow::Error>(())
        }
        .await;
        unsafe { std::env::remove_var("PROXIMADB_WAL_SUMMARY_TRAILER") };
        result.map_err(|e| anyhow::anyhow!("{e:#}"))
    }

    #[tokio::test]
    async fn interrupted_seal_completes_at_boot() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let wal_path = seal_segments(&dir, 2).await;
        // Simulate the crash window: append entries to the active file, then
        // write ITS summary section, and never rotate.
        {
            let wal = FramedTableWalAppender::open(&wal_path).await?;
            for i in 0..2 {
                wal.append_operations(
                    vec![upsert_operation("sec_test", &format!("late{i}"))],
                    Some("t1".to_string()),
                )
                .await?;
            }
        }
        // Build the section exactly as rotate_active would: summarize the
        // active entries by decoding them, append, sync, NO rename.
        let entries = read_sealed_segment(wal_path.as_path()).await?;
        let mut summary = SegmentSummary::new(wal_path.clone());
        for entry in &entries {
            summary.observe(entry);
        }
        summary.first_seq = Some(3); // entries 1,2 are sealed; the active file holds 3,4
        assert!(append_summary_trailer(&wal_path, &summary, &WriterFence::default()).await?);
        // Boot: the interrupted rotation completes; three sealed segments now
        // exist and every entry is recoverable.
        let summaries = recovered_summaries(&wal_path).await;
        assert_eq!(summaries.len(), 3, "interrupted seal completed at boot");
        assert!(summaries.iter().any(|s| s.last_seq >= 3));
        let wal = FramedTableWalAppender::open(&wal_path).await?;
        let all = wal.read_entries().await?;
        assert_eq!(all.len(), 4, "every entry survives the interrupted seal");
        Ok(())
    }

    #[test]
    fn summary_section_codec_round_trips() {
        let mut summary = SegmentSummary::new(PathBuf::from("/tmp/x.seg"));
        summary.first_seq = Some(7);
        summary.last_seq = 42;
        summary.collection_max.insert("c".into(), 42);
        summary
            .tenants
            .insert("c".into(), ["t1".to_string()].into_iter().collect());
        summary.has_uncollected = true;
        let assert_facts = |d: &SummaryData| {
            assert_eq!(d.first_seq, Some(7));
            assert_eq!(d.last_seq, 42);
            assert_eq!(d.collection_max.get("c"), Some(&42));
        };
        let trailer = encode_summary_trailer(&summary).unwrap();
        // Bare trailer: split returns zero frames and the exact facts.
        let (frames, data) = split_summary_trailer(&trailer)
            .unwrap_or_else(|| panic!("split failed; trailer len {}", trailer.len()));
        assert!(frames.is_empty());
        assert_facts(&data.expect("freshly-encoded section must be trusted"));
        // Frame-prefixed file: exactly the prefix comes back as frames.
        let mut with_prefix = vec![0xABu8; 100];
        with_prefix.extend_from_slice(&trailer);
        let (frames2, data2) =
            split_summary_trailer(&with_prefix).expect("split with prefix failed");
        assert_eq!(frames2.len(), 100);
        assert_facts(&data2.expect("trusted"));
    }

    fn upsert_operation(collection_id: &str, oid: &str) -> CanonicalOperation {
        CanonicalOperation::RecordUpsert {
            collection_id: collection_id.to_string(),
            record: Box::new(ProximaRecord {
                oid: oid.to_string(),
                ..ProximaRecord::default()
            }),
            projections: vec![ProjectionDirective::ColumnarVariation {
                collection_id: collection_id.to_string(),
                fields: vec!["id".to_string()],
            }],
        }
    }

    #[tokio::test]
    async fn framed_table_wal_appender_persists_and_recovers_sequence() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let wal_path = dir.path().join("tables").join("catalog.wal");

        let appender = FramedTableWalAppender::open(&wal_path).await?;
        let first_entries = appender
            .append_operations(
                vec![
                    upsert_operation("orders", "order-1"),
                    upsert_operation("orders", "order-2"),
                ],
                Some("tenant-a".to_string()),
            )
            .await?;

        assert_eq!(
            first_entries
                .iter()
                .map(|entry| entry.sequence_number)
                .collect::<Vec<_>>(),
            vec![1, 2]
        );

        let reopened = FramedTableWalAppender::open(&wal_path).await?;
        let next_entries = reopened
            .append_operations(vec![upsert_operation("orders", "order-3")], None)
            .await?;
        assert_eq!(next_entries[0].sequence_number, 3);

        let entries = reopened.read_entries().await?;
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].tenant_id.as_deref(), Some("tenant-a"));
        assert_eq!(entries[2].sequence_number, 3);

        let entries_from_path = FramedTableWalAppender::read_entries_from_path(&wal_path).await?;
        assert_eq!(entries_from_path.len(), 3);

        let bytes = tokio::fs::read(&wal_path).await?;
        assert!(String::from_utf8(bytes.clone()).is_err());

        let mut offset = 0;
        let mut decoded_entries = Vec::new();
        while let Some((entries, consumed)) = decode_frame(&bytes[offset..])? {
            decoded_entries.extend(entries);
            offset += consumed;
        }
        assert_eq!(decoded_entries.len(), 3);

        Ok(())
    }

    /// Frame versions of every frame in a WAL file, in order.
    fn frame_versions(bytes: &[u8]) -> Result<Vec<u16>> {
        let mut offset = 0;
        let mut versions = Vec::new();
        while let Some((_, consumed)) = decode_frame(&bytes[offset..])? {
            let mut cursor = offset + FRAME_MAGIC.len();
            versions.push(read_u16(bytes, &mut cursor)?);
            offset += consumed;
        }
        Ok(versions)
    }

    fn tenant_op(
        collection_id: &str,
        oid: &str,
        tenant: &str,
    ) -> (CanonicalOperation, Option<String>) {
        (
            upsert_operation(collection_id, oid),
            Some(tenant.to_string()),
        )
    }

    #[tokio::test]
    async fn guarded_commit_rechecks_generation_after_waiting_for_wal() -> Result<()> {
        use crate::cluster::partition_lease::{
            DmlLockScope, DmlLockService, LockIntent, PartitionLeaseManager, PartitionLeaseStore,
        };
        use crate::cluster::primary_pod_registry::PrimaryPodRegistry;
        use crate::services::record_store::{
            DirectWalTableRecordStore, StagedTableWrite, TableRecordMutation,
            TableRecordMutationKind, TableRecordStore,
        };
        use crate::services::txn_staging::TxnSerializationConflict;
        use crate::storage::tenant::context::TenantContext;
        use proximadb_catalog::CatalogTableSchema;
        use proximadb_object_store::ProximaObjectStore;

        let dir = tempfile::tempdir()?;
        let wal = Arc::new(FramedTableWalAppender::open(dir.path().join("lease.wal")).await?);
        let records = DirectWalTableRecordStore::new_partitioned(wal.clone());
        let authority = Arc::new(PartitionLeaseStore::new(
            ProximaObjectStore::new(Arc::new(object_store::memory::InMemory::new())),
            "_operator/leases",
        ));
        let manager = Arc::new(PartitionLeaseManager::new(
            authority,
            Arc::new(PrimaryPodRegistry::new()),
            "writer",
            10_000,
        ));
        let service = Arc::new(DmlLockService::new(manager, "writer"));
        let scope = DmlLockScope::Table {
            schema_name: "public".into(),
            table_name: "accounts".into(),
        };
        let now = chrono::Utc::now().timestamp_millis();
        let old = service
            .acquire_dml_lock_guard(
                "tenant",
                Some("public"),
                scope.clone(),
                LockIntent::Write,
                now,
            )
            .await?;
        assert!(DmlLockGuard::validate_for_commit(std::slice::from_ref(&old)).await?);
        let batches = || {
            vec![StagedTableWrite {
                table_schema: CatalogTableSchema::new("accounts"),
                tenant_context: Some(TenantContext::for_tenant_id("tenant")),
                mutations: vec![TableRecordMutation::new(
                    TableRecordMutationKind::Insert,
                    ProximaRecord {
                        oid: "row".into(),
                        ..Default::default()
                    },
                )],
            }]
        };

        let append_lock = wal.append_lock.lock().await;
        let mut pending =
            Box::pin(records.commit_atomic_with_dml_guards(batches(), std::slice::from_ref(&old)));
        assert!(futures::poll!(&mut pending).is_pending());
        let successor = service
            .acquire_dml_lock_guard(
                "tenant",
                Some("public"),
                scope,
                LockIntent::Write,
                now + 10_001,
            )
            .await?;
        assert!(successor.lease_generation() > old.lease_generation());
        drop(append_lock);

        let error = pending.await.expect_err("old generation must be refused");
        assert!(error.downcast_ref::<TxnSerializationConflict>().is_some());
        assert_eq!(wal.last_sequence(), 0);
        assert!(wal.read_entries().await?.is_empty());

        records
            .commit_atomic_with_dml_guards(batches(), std::slice::from_ref(&successor))
            .await?;
        assert_eq!(wal.read_entries().await?.len(), 1);
        Ok(())
    }

    // ADR-095 D3 / TD-PGOLTP-1: a transaction is ONE frame. Every entry keeps its
    // own tenant and sequence, and the file holds a single version-2 frame.
    #[tokio::test]
    async fn atomic_group_round_trips_as_one_frame() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let wal_path = dir.path().join("group.wal");

        let appender = FramedTableWalAppender::open(&wal_path).await?;
        let entries = appender
            .append_operations_atomic(vec![
                tenant_op("accounts", "a1", "t1"),
                tenant_op("accounts", "a2", "t1"),
                tenant_op("history", "h1", "t2"),
            ])
            .await?;
        assert_eq!(
            entries
                .iter()
                .map(|e| e.sequence_number)
                .collect::<Vec<_>>(),
            vec![1, 2, 3]
        );

        let bytes = tokio::fs::read(&wal_path).await?;
        assert_eq!(frame_versions(&bytes)?, vec![FRAME_VERSION_GROUP]);

        let reopened = FramedTableWalAppender::open(&wal_path).await?;
        let recovered = reopened.read_entries().await?;
        assert_eq!(recovered.len(), 3);
        assert_eq!(recovered[2].tenant_id.as_deref(), Some("t2"));
        assert_eq!(reopened.collection_max_sequence_for("accounts"), Some(2));
        assert_eq!(reopened.collection_max_sequence_for("history"), Some(3));
        Ok(())
    }

    // Mixed-read safety (mandate #8): version-1 and version-2 frames coexist and
    // replay in sequence order.
    #[tokio::test]
    async fn mixed_single_and_group_frames_replay_in_order() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let wal_path = dir.path().join("mixed.wal");

        let appender = FramedTableWalAppender::open(&wal_path).await?;
        appender
            .append_operations(vec![upsert_operation("t", "r1")], None)
            .await?;
        appender
            .append_operations_atomic(vec![tenant_op("t", "r2", "x"), tenant_op("t", "r3", "x")])
            .await?;
        appender
            .append_operations(vec![upsert_operation("t", "r4")], None)
            .await?;

        let bytes = tokio::fs::read(&wal_path).await?;
        assert_eq!(
            frame_versions(&bytes)?,
            vec![FRAME_VERSION, FRAME_VERSION_GROUP, FRAME_VERSION]
        );
        let reopened = FramedTableWalAppender::open(&wal_path).await?;
        assert_eq!(
            reopened
                .read_entries()
                .await?
                .iter()
                .map(|e| e.sequence_number)
                .collect::<Vec<_>>(),
            vec![1, 2, 3, 4]
        );
        Ok(())
    }

    // A crash mid-write of a group must lose the WHOLE group, never a prefix.
    #[tokio::test]
    async fn torn_group_frame_drops_the_whole_group() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let wal_path = dir.path().join("torn.wal");

        let appender = FramedTableWalAppender::open(&wal_path).await?;
        appender
            .append_operations(vec![upsert_operation("t", "committed")], None)
            .await?;
        let committed_len = tokio::fs::metadata(&wal_path).await?.len();

        let group: Vec<CanonicalWalEntry> = (0..3)
            .map(|i| CanonicalWalEntry::new(2 + i, upsert_operation("t", &format!("g{i}")), None))
            .collect();
        let mut frame = Vec::new();
        encode_group_frame(&group, &mut frame)?;
        let mut file = tokio::fs::OpenOptions::new()
            .append(true)
            .open(&wal_path)
            .await?;
        file.write_all(&frame[..frame.len() / 2]).await?;
        file.flush().await?;
        drop(file);

        let reopened = FramedTableWalAppender::open(&wal_path).await?;
        let recovered = reopened.read_entries().await?;
        assert_eq!(recovered.len(), 1, "no member of a torn group may survive");
        assert_eq!(tokio::fs::metadata(&wal_path).await?.len(), committed_len);
        let next = reopened
            .append_operations(vec![upsert_operation("t", "after")], None)
            .await?;
        assert_eq!(next[0].sequence_number, 2);
        Ok(())
    }

    // A zero-extended tail (file size grew, data blocks never landed) is a torn
    // write, not corruption: boot must succeed, and the dropped bytes are kept.
    #[tokio::test]
    async fn zero_extended_tail_is_quarantined_and_truncated() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let wal_path = dir.path().join("zeros.wal");

        let appender = FramedTableWalAppender::open(&wal_path).await?;
        appender
            .append_operations(vec![upsert_operation("t", "r1")], None)
            .await?;
        let valid_len = tokio::fs::metadata(&wal_path).await?.len();
        let mut file = tokio::fs::OpenOptions::new()
            .append(true)
            .open(&wal_path)
            .await?;
        file.write_all(&[0u8; 4096]).await?;
        file.flush().await?;
        drop(file);

        let reopened = FramedTableWalAppender::open(&wal_path).await?;
        assert_eq!(reopened.read_entries().await?.len(), 1);
        assert_eq!(tokio::fs::metadata(&wal_path).await?.len(), valid_len);
        let prefix = format!("zeros.wal.torn-{valid_len}-");
        let mut quarantined = Vec::new();
        for entry in std::fs::read_dir(dir.path())? {
            let entry = entry?;
            if entry.file_name().to_string_lossy().starts_with(&prefix) {
                quarantined.push(std::fs::read(entry.path())?);
            }
        }
        assert_eq!(quarantined.len(), 1);
        assert_eq!(quarantined[0].len(), 4096);
        Ok(())
    }

    // Corruption that is NOT a torn tail stays a hard error: a bad frame followed
    // by more data must never be silently dropped.
    #[tokio::test]
    async fn corrupt_frame_before_valid_data_is_still_an_error() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let wal_path = dir.path().join("midfile.wal");

        let appender = FramedTableWalAppender::open(&wal_path).await?;
        appender
            .append_operations(vec![upsert_operation("t", "r1")], None)
            .await?;
        let first_len = tokio::fs::metadata(&wal_path).await?.len() as usize;
        appender
            .append_operations(vec![upsert_operation("t", "r2")], None)
            .await?;

        let mut bytes = tokio::fs::read(&wal_path).await?;
        bytes[first_len - 1] ^= 0x01;
        tokio::fs::write(&wal_path, bytes).await?;

        assert!(FramedTableWalAppender::open(&wal_path).await.is_err());
        Ok(())
    }

    #[test]
    fn group_frame_with_non_contiguous_sequences_is_rejected() -> Result<()> {
        let group = vec![
            CanonicalWalEntry::new(5, upsert_operation("t", "a"), None),
            CanonicalWalEntry::new(7, upsert_operation("t", "b"), None),
        ];
        let mut frame = Vec::new();
        encode_group_frame(&group, &mut frame)?;
        assert!(decode_frame(&frame).is_err());
        Ok(())
    }

    // ADR-095 D2 pre-ack self-fence: once a newer writer epoch has been observed,
    // this process must not make another write durable.
    #[tokio::test]
    async fn fenced_appender_refuses_every_append() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let wal_path = dir.path().join("fenced.wal");
        let fence = Arc::new(WriterFence::default());

        let appender = FramedTableWalAppender::open(&wal_path)
            .await?
            .with_writer_fence(fence.clone());
        appender
            .append_operations(vec![upsert_operation("t", "before")], None)
            .await?;
        fence.mark_lost();

        let plain = appender
            .append_operations(vec![upsert_operation("t", "after")], None)
            .await;
        let atomic = appender
            .append_operations_atomic(vec![tenant_op("t", "after2", "x")])
            .await;
        for result in [plain.map(|_| ()), atomic.map(|_| ())] {
            let err = result.err().map(|e| e.to_string()).unwrap_or_default();
            assert!(err.contains("writer fenced"), "got: {err}");
        }
        assert_eq!(appender.read_entries().await?.len(), 1);
        Ok(())
    }

    #[tokio::test]
    async fn writer_fenced_after_sync_leaves_the_unacknowledged_group_for_replay() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("fenced.wal");
        let fence = Arc::new(WriterFence::default());
        let mut appender = FramedTableWalAppender::open(&path)
            .await?
            .with_writer_fence(fence.clone());
        appender.after_sync = Some(Box::new(move || fence.mark_lost()));
        appender.enable_segment_rotation(1);

        let error = appender
            .append_operations_atomic(vec![tenant_op("t", "a", "x"), tenant_op("t", "b", "x")])
            .await
            .expect_err("lost ownership must prevent acknowledgement");
        assert!(error.downcast_ref::<WalAppendIndeterminate>().is_some());
        assert!(appender.poisoned.load(Ordering::SeqCst));
        assert_eq!(appender.last_sequence(), 0);
        assert!(path.exists(), "loss is detected before segment rotation");
        assert!(appender.pin_history(&|head| head).await.is_err());
        assert!(appender.read_entries_since("t", 0).await.is_err());
        assert!(appender.truncate_below(3).await.is_err());

        drop(appender);
        let reopened = FramedTableWalAppender::open(&path).await?;
        let entries = reopened.read_entries().await?;
        assert_eq!(entries.len(), 2);
        assert_eq!(reopened.last_sequence(), 2);
        Ok(())
    }

    #[tokio::test]
    async fn writer_fenced_at_ack_preserves_durable_frames_without_success() -> Result<()> {
        for rotates in [false, true] {
            let dir = tempfile::tempdir()?;
            let path = dir.path().join("fenced-at-ack.wal");
            let fence = Arc::new(WriterFence::default());
            let mut appender = FramedTableWalAppender::open(&path)
                .await?
                .with_writer_fence(fence.clone());
            if rotates {
                appender.enable_segment_rotation(1);
            }
            appender.before_ack = Some(Box::new(move || fence.mark_lost()));

            let error = appender
                .append_operations(vec![upsert_operation("t", "durable")], None)
                .await
                .expect_err("writer loss at acknowledgment must be indeterminate");
            assert!(error.is::<WalAppendIndeterminate>());
            assert!(appender.poisoned.load(Ordering::SeqCst));
            drop(appender);
            let reopened = FramedTableWalAppender::open(&path).await?;
            assert_eq!(reopened.read_entries().await?.len(), 1);
        }
        Ok(())
    }

    #[tokio::test]
    async fn writer_lease_seals_complete_frames_for_recovery() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("leased.wal");
        let fence = Arc::new(WriterFence::default());
        fence.enforce_lease(
            std::time::Instant::now(),
            std::time::Duration::from_secs(30),
        );
        let appender = FramedTableWalAppender::open(&path)
            .await?
            .with_writer_fence(fence);
        appender.enable_segment_rotation(1);
        appender
            .append_operations_atomic(vec![tenant_op("t", "a", "x"), tenant_op("t", "b", "x")])
            .await?;
        let sealed = sealed_segment_path(&path, 1);
        let bytes = tokio::fs::read(&sealed).await?;
        let scanned = scan_wal_bytes(&bytes, &sealed)?;
        assert_eq!(scanned.valid_len, bytes.len());
        assert_eq!(scanned.entries.len(), 2);
        drop(appender);
        assert_eq!(
            FramedTableWalAppender::open(&path).await?.last_sequence(),
            2
        );
        Ok(())
    }

    // M5: the group flag is per appender. When it is on, a plain multi-op append
    // (one multi-row statement) is also a single frame; when off, nothing changes.
    #[tokio::test]
    async fn multi_op_append_uses_one_group_frame_only_when_enabled() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let off_path = dir.path().join("off.wal");
        let on_path = dir.path().join("on.wal");
        let ops = || vec![upsert_operation("t", "a"), upsert_operation("t", "b")];

        FramedTableWalAppender::open(&off_path)
            .await?
            .append_operations(ops(), None)
            .await?;
        let on = FramedTableWalAppender::open(&on_path).await?;
        on.enable_atomic_groups();
        on.append_operations(ops(), Some("t1".to_string())).await?;

        assert_eq!(
            frame_versions(&tokio::fs::read(&off_path).await?)?,
            vec![FRAME_VERSION, FRAME_VERSION]
        );
        assert_eq!(
            frame_versions(&tokio::fs::read(&on_path).await?)?,
            vec![FRAME_VERSION_GROUP]
        );
        assert_eq!(on.read_entries().await?[1].tenant_id.as_deref(), Some("t1"));
        Ok(())
    }

    // Review finding 1: a write that fails part-way must not leave a partial
    // frame in front of later, acknowledged frames. ENOSPC mid-write → the
    // file is rolled back and the next append (and a reopen) is clean.
    #[tokio::test]
    async fn failed_mid_write_is_rolled_back_and_later_appends_survive() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let wal_path = dir.path().join("enospc.wal");
        let appender = FramedTableWalAppender::open(&wal_path).await?;
        appender
            .append_operations(vec![upsert_operation("t", "before")], None)
            .await?;
        let before_len = tokio::fs::metadata(&wal_path).await?.len();

        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var(COMMIT_FAULT_ENV, "fail_mid_write") };
        let failed = appender
            .append_operations_atomic(vec![tenant_op("t", "x", "a"), tenant_op("t", "y", "a")])
            .await;
        unsafe { std::env::remove_var(COMMIT_FAULT_ENV) };
        let err = failed
            .err()
            .ok_or_else(|| anyhow!("the injected write must fail"))?;
        assert!(
            err.downcast_ref::<WalAppendIndeterminate>().is_none(),
            "rolled back = determinate"
        );
        assert_eq!(tokio::fs::metadata(&wal_path).await?.len(), before_len);

        let next = appender
            .append_operations(vec![upsert_operation("t", "after")], None)
            .await?;
        assert_eq!(
            next[0].sequence_number, 2,
            "sequence not consumed by the failed write"
        );
        let reopened = FramedTableWalAppender::open(&wal_path).await?;
        assert_eq!(reopened.read_entries().await?.len(), 2);
        Ok(())
    }

    // fsyncgate: after a failed sync_data the outcome is unknowable → typed
    // indeterminate error, and the appender refuses everything afterwards.
    #[tokio::test]
    async fn failed_sync_poisons_the_appender() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let wal_path = dir.path().join("fsync.wal");
        let appender = FramedTableWalAppender::open(&wal_path).await?;

        unsafe { std::env::set_var(COMMIT_FAULT_ENV, "fail_sync") };
        let failed = appender
            .append_operations_atomic(vec![tenant_op("t", "x", "a"), tenant_op("t", "y", "a")])
            .await;
        unsafe { std::env::remove_var(COMMIT_FAULT_ENV) };
        let err = failed
            .err()
            .ok_or_else(|| anyhow!("the injected sync must fail"))?;
        assert!(
            err.downcast_ref::<WalAppendIndeterminate>().is_some(),
            "{err:#}"
        );

        let later = appender
            .append_operations(vec![upsert_operation("t", "later")], None)
            .await
            .err()
            .ok_or_else(|| anyhow!("a poisoned appender must refuse"))?;
        // Refused before writing: "nothing written", not "outcome unknown".
        assert!(later.downcast_ref::<WalAppenderPoisoned>().is_some());
        assert!(later.downcast_ref::<WalAppendIndeterminate>().is_none());
        Ok(())
    }

    #[tokio::test]
    async fn memory_appender_atomic_assigns_contiguous_sequences() -> Result<()> {
        let appender = MemoryTableWalAppender::new();
        appender
            .append_operations(vec![upsert_operation("t", "a")], None)
            .await?;
        let entries = appender
            .append_operations_atomic(vec![tenant_op("t", "b", "x"), tenant_op("u", "c", "y")])
            .await?;
        assert_eq!(
            entries
                .iter()
                .map(|e| e.sequence_number)
                .collect::<Vec<_>>(),
            vec![2, 3]
        );
        assert_eq!(appender.entries().await.len(), 3);
        assert_eq!(appender.collection_max_sequence_for("u"), Some(3));
        Ok(())
    }

    #[tokio::test]
    async fn framed_table_wal_appender_truncates_trailing_partial_frame() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let wal_path = dir.path().join("partial.wal");

        let appender = FramedTableWalAppender::open(&wal_path).await?;
        appender
            .append_operations(vec![upsert_operation("orders", "order-1")], None)
            .await?;

        let mut file = tokio::fs::OpenOptions::new()
            .append(true)
            .open(&wal_path)
            .await?;
        file.write_all(&FRAME_MAGIC[..4]).await?;
        file.flush().await?;

        let reopened = FramedTableWalAppender::open(&wal_path).await?;
        let next_entries = reopened
            .append_operations(vec![upsert_operation("orders", "order-2")], None)
            .await?;
        assert_eq!(next_entries[0].sequence_number, 2);

        let final_reopen = FramedTableWalAppender::open(&wal_path).await?;
        let entries = final_reopen.read_entries().await?;
        assert_eq!(
            entries
                .iter()
                .map(|entry| entry.sequence_number)
                .collect::<Vec<_>>(),
            vec![1, 2]
        );

        Ok(())
    }

    #[tokio::test]
    async fn framed_table_wal_appender_rejects_corrupt_complete_frame() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let wal_path = dir.path().join("corrupt.wal");

        let appender = FramedTableWalAppender::open(&wal_path).await?;
        appender
            .append_operations(vec![upsert_operation("orders", "order-1")], None)
            .await?;

        let mut bytes = tokio::fs::read(&wal_path).await?;
        let last_byte = bytes
            .last_mut()
            .expect("test WAL should contain one complete frame");
        *last_byte ^= 0x01;
        tokio::fs::write(&wal_path, bytes).await?;

        let err = match FramedTableWalAppender::open(&wal_path).await {
            Ok(_) => bail!("corrupt complete frame must not be silently truncated"),
            Err(err) => err,
        };
        assert!(
            err.to_string().contains("decoding canonical WAL frame")
                || err
                    .chain()
                    .any(|cause| cause.to_string().contains("checksum mismatch"))
        );

        Ok(())
    }

    /// TD-OLAP-17 recovery rebuild: reopening a WAL (process restart) must
    /// re-seed the per-collection high-water from the recovered entries, so a
    /// read-mostly table fast-paths immediately instead of scanning every query
    /// until the next write repopulates it.
    #[tokio::test]
    async fn framed_table_wal_rebuilds_collection_high_water_on_open() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let wal_path = dir.path().join("highwater.wal");

        // Append for two collections, then drop the appender (simulate process exit).
        {
            let appender = FramedTableWalAppender::open(&wal_path).await?;
            appender
                .append_operations(vec![upsert_operation("orders", "o1")], None)
                .await?;
            appender
                .append_operations(vec![upsert_operation("orders", "o2")], None)
                .await?;
            appender
                .append_operations(vec![upsert_operation("lineitems", "l1")], None)
                .await?;
        }

        // Reopen = restart. The high-water is rebuilt from the recovered WAL:
        // orders → seq 2, lineitems → seq 3 (the global counter assigned 1,2,3).
        let reopened = FramedTableWalAppender::open(&wal_path).await?;
        assert_eq!(reopened.collection_max_sequence_for("orders"), Some(2));
        assert_eq!(reopened.collection_max_sequence_for("lineitems"), Some(3));
        assert_eq!(reopened.collection_max_sequence_for("never-written"), None);

        Ok(())
    }
}
