//! TD-PAXDIR-1 D1: publish the collection-global PAX centroid directory.
//!
//! After a compaction has published its output and retired its inputs, the
//! collection's directory (`centroids-<gen>.pxcd`, format in
//! [`proximadb_storage_common::centroid_directory`]) is brought up to date
//! with the live segment set:
//!
//! 1. LIST the data directory, as discovery does: live segments are the
//!    `*.pax` objects not pending retirement (TD-COMPACT-13).
//! 2. Load the newest valid directory as the base; keep its entries for
//!    segments that are still live with the same size.
//! 3. Read the Region A0 of every other live segment (header prefix, then A0:
//!    two ranged reads, off the query path). Segments without a usable A0 are
//!    recorded as examined-but-uncovered, so later publishes skip them.
//!    TD-PAXDIR-1 D6 (`PROXIMADB_PAX_WRITE_DIRECTORY_DECODE_KEYS`, default
//!    ON since D8): a covered segment also gets a **decode key** (its Region-A header
//!    and footer: two more ranged reads, and its listed ETag), kept only when
//!    the A0 the directory rebuilds from it is byte-identical to the
//!    segment's. Entries carried from the base keep their key; a carried
//!    keyless entry is retried for one while keys are written.
//!    TD-PAXMETA-1 (ADR-098 D2): an UNCOVERED segment that is coalesced PAX
//!    (the untrained flush layout, or a trained segment whose dimension
//!    mismatches the directory) also gets a key — the zero-encoded untrained
//!    form, built from its header prefix and footer — so collection-level
//!    questions (row counts, exact-authority) read no footers. Legacy
//!    non-coalesced objects stay keyless.
//! 4. Write generation `g + 1` **create-only**. Losing the race to another
//!    publisher reloads and retries; repeated losses give up, since the next
//!    compaction repairs the directory.
//! 5. Delete generations older than the previous one (readers holding an older
//!    generation stay correct: every entry is validated against the live set).
//!
//! Gate: `PROXIMADB_PAX_WRITE_CENTROID_DIRECTORY` (default ON since D8;
//! `0/false/off/no` disables). A publish
//! failure is logged and never fails the compaction: the directory is a
//! projection, and without one queries use the per-segment cascade.

use std::collections::HashMap;

use proximadb_storage_common::centroid_directory::{
    DirectorySegment, LiveSegment, PaxCentroidDirectory, SegmentDecodeKey, object_name,
    parse_object_name, plan_reconcile_keeping,
};
use proximadb_storage_common::coarse_directory::CoarseDirectory;
use proximadb_storage_common::segment_layout::{
    SEG_HEADER_PREFIX_LEN, SegmentFooterIndex, SegmentHeaderPrefix, is_coalesced_segment,
};
use proximadb_storage_filesystem_types::{DirEntry, FileSystem, FilesystemError, FsFileMetadata};

use crate::storage::engines::sst::retirement_ledger;

/// Create-only publish attempts before giving up to a concurrent publisher.
const PUBLISH_ATTEMPTS: usize = 3;

// WRITE gate: compaction publishes the collection centroid directory.
proximadb_config::env_kill_switch! {
    /// Kill-switch gate; default ON (0|false|off|no disables).
    pub fn centroid_directory_write_enabled() { gate: "PROXIMADB_PAX_WRITE_CENTROID_DIRECTORY", default: true }
}

/// ADR-100 D3: an ownerless collection still flushes and compacts, but its
/// optional directory must not incur even the initial LIST. Check before
/// resolving a filesystem for either publication hook.
pub(super) fn publication_has_owner(dir_url: &str) -> bool {
    if crate::observability::io_trace::current_handle().is_some_and(|trace| {
        trace.is_billing_scope() && trace.tenant().is_some_and(|id| !id.is_empty())
    }) {
        return true;
    }
    tracing::warn!(
        dir = dir_url,
        "skipping PAX directory publication without a tenant"
    );
    false
}

// TD-PAXDIR-1 D6 WRITE gate: publishes add decode keys for the segments they
// load (two more ranged reads each) and write the v2 format. Default ON
// since D8; off, the directory is the D1 format, byte for byte.
proximadb_config::env_kill_switch! {
    /// Kill-switch gate; default ON (0|false|off|no disables).
    pub fn directory_decode_keys_write_enabled() { gate: "PROXIMADB_PAX_WRITE_DIRECTORY_DECODE_KEYS", default: true }
}

// TD-PAXMETA-1 (ADR-098 D2) WRITE gate: a flush that published new segments
// also refreshes the collection directory — the same create-only reconcile
// the compaction publish runs — so flush-written (uncovered) segments appear
// with their untrained decode keys instead of waiting for the next
// compaction. Default ON since the request-count flip evidence
// (`paxmeta1_directory_at_flush_request_counts_azurite`: cold collection-level
// metadata GETs 20→0 / 40→0 on Azurite, same recall). Each flush pays ~3 GETs
// (2 ranged + the directory) + 1 LIST (+1 PUT, +1 DELETE once two generations
// exist) off the query path, inline but bounded by
// [`directory_at_flush_timeout`]; `0/false/off/no` is the kill switch. Not memoized (`env_kill_switch!`) so
// tests can flip it mid-process.
proximadb_config::env_kill_switch! {
    /// Kill-switch gate; default ON (0|false|off|no disables).
    pub fn directory_at_flush_write_enabled() { gate: "PROXIMADB_PAX_WRITE_DIRECTORY_AT_FLUSH", default: true }
}

/// Default bound on the flush-time publish (ms). The publish runs inline on
/// the flush path (LIST + directory GET + per-changed-segment ranged GETs +
/// PUT + DELETE, up to [`PUBLISH_ATTEMPTS`] create-only attempts), so a slow
/// or hung object-store call must not stall the flush; a few seconds is far
/// above a healthy publish's handful of round trips. Latency unmeasured.
pub const DEFAULT_DIRECTORY_AT_FLUSH_TIMEOUT_MS: u64 = 5_000;

/// The flush-time publish bound: `PROXIMADB_PAX_WRITE_DIRECTORY_AT_FLUSH_TIMEOUT_MS`
/// as a positive integer of milliseconds; unset, `0`, an off spelling or a
/// typo keep [`DEFAULT_DIRECTORY_AT_FLUSH_TIMEOUT_MS`] (the bound itself can
/// never be switched off — `PROXIMADB_PAX_WRITE_DIRECTORY_AT_FLUSH=0` is the
/// way to take the publish off the flush path). Read on every call.
pub fn directory_at_flush_timeout() -> std::time::Duration {
    let raw = std::env::var("PROXIMADB_PAX_WRITE_DIRECTORY_AT_FLUSH_TIMEOUT_MS").ok();
    let ms = crate::services::storage_format::default_on_gate_value(
        raw.as_deref(),
        DEFAULT_DIRECTORY_AT_FLUSH_TIMEOUT_MS,
    )
    .unwrap_or(DEFAULT_DIRECTORY_AT_FLUSH_TIMEOUT_MS);
    std::time::Duration::from_millis(ms)
}

/// [`publish_centroid_directory`] bounded by `bound`. `None` when the bound
/// elapsed: the in-flight publish is dropped. Every step is create-only or a
/// delete of a superseded generation, so an interrupted publish leaves at
/// most a stale or extra generation — or, on a backend without atomic PUT
/// (local fs), a truncated newest object, which readers treat as no
/// directory (footer path) and the next publish supersedes.
pub(crate) async fn publish_centroid_directory_bounded(
    fs: &dyn FileSystem,
    dir_url: &str,
    bound: std::time::Duration,
) -> Option<anyhow::Result<DirectoryPublication>> {
    tokio::time::timeout(bound, publish_centroid_directory_with_listing(fs, dir_url))
        .await
        .ok()
}

/// Directory objects in a listing, newest generation first.
pub(crate) fn directory_objects_newest_first<'a>(
    dir_url: &str,
    entries: &'a [DirEntry],
) -> Vec<(u64, &'a DirEntry)> {
    let mut objects: Vec<(u64, &DirEntry)> = entries
        .iter()
        .filter(|entry| {
            crate::storage::common::compaction_orchestrator::StagingDetector
                .is_published_entry(dir_url, entry)
        })
        .filter_map(|e| parse_object_name(&e.name).map(|generation| (generation, e)))
        .collect();
    objects.sort_by_key(|o| std::cmp::Reverse(o.0));
    objects
}

/// What [`read_segment_a0_with_header`] found: a trained segment's A0, or no
/// usable A0 — carrying the header prefix it already read (when it read a
/// full one) so the untrained-key attach does not GET it again (TD-PAXMETA-1
/// review L1: an untrained flush segment costs 2 ranged GETs, not 3).
enum SegmentA0Read {
    Trained(Box<SegmentA0>),
    Untrained { prefix: Option<Vec<u8>> },
}

/// A segment's Region A0 as the publisher reads it.
pub(crate) struct SegmentA0 {
    pub(crate) a0: CoarseDirectory,
    /// The raw A0 bytes (the decode-key rebuild must reproduce them).
    a0_bytes: Vec<u8>,
    header: SegmentHeaderPrefix,
    prefix: Vec<u8>,
}

/// Read and parse a segment's Region A0. `Ok(None)` when the segment has no
/// usable A0 (a non-coalesced layout, an untrained segment, or a corrupt
/// directory); `Err` only for I/O failures.
pub(crate) async fn read_segment_a0(
    fs: &dyn FileSystem,
    url: &str,
    size_bytes: u64,
) -> Result<Option<CoarseDirectory>, FilesystemError> {
    Ok(
        match read_segment_a0_with_header(fs, url, size_bytes).await? {
            SegmentA0Read::Trained(segment) => Some(segment.a0),
            SegmentA0Read::Untrained { .. } => None,
        },
    )
}

async fn read_segment_a0_with_header(
    fs: &dyn FileSystem,
    url: &str,
    size_bytes: u64,
) -> Result<SegmentA0Read, FilesystemError> {
    let prefix_len = (SEG_HEADER_PREFIX_LEN as u64).min(size_bytes);
    if prefix_len < SEG_HEADER_PREFIX_LEN as u64 {
        return Ok(SegmentA0Read::Untrained { prefix: None });
    }
    let prefix = fs.read_range(url, 0, prefix_len).await?;
    let Ok(header) = SegmentHeaderPrefix::parse(&prefix) else {
        return Ok(SegmentA0Read::Untrained {
            prefix: Some(prefix),
        });
    };
    if header.a0_len == 0 || !within(size_bytes, header.a0_off, header.a0_len) {
        return Ok(SegmentA0Read::Untrained {
            prefix: Some(prefix),
        });
    }
    let a0_bytes = fs.read_range(url, header.a0_off, header.a0_len).await?;
    Ok(match CoarseDirectory::parse(&a0_bytes) {
        Ok(a0) => SegmentA0Read::Trained(Box::new(SegmentA0 {
            a0,
            a0_bytes,
            header,
            prefix,
        })),
        Err(_) => SegmentA0Read::Untrained {
            prefix: Some(prefix),
        },
    })
}

fn within(size_bytes: u64, off: u64, len: u64) -> bool {
    off.checked_add(len).is_some_and(|end| end <= size_bytes)
}

/// Outcome of one decode-key attempt. #2581 review MED-A: only a
/// [`KeyAttempt::Unkeyable`] outcome (the object's own bytes cannot yield a
/// key: legacy layout, out-of-bounds or unparsable parts, a refused key) is
/// remembered by the `unkeyable` negative cache; a [`KeyAttempt::Transient`]
/// read error leaves the object retryable by the next publish.
enum KeyAttempt {
    Keyed(Box<SegmentDecodeKey>),
    Unkeyable,
    Transient,
}

impl KeyAttempt {
    fn from_built(built: anyhow::Result<SegmentDecodeKey>, url: &str) -> Self {
        match built {
            Ok(key) => KeyAttempt::Keyed(Box::new(key)),
            Err(error) => {
                tracing::debug!(%url, %error, "segment has no decode key");
                KeyAttempt::Unkeyable
            }
        }
    }
}

/// TD-PAXDIR-1 D6: read the rest of a covered segment's query-path metadata
/// (the Region-A header and the footer) and build its decode key. Without a
/// key the segment stays covered and its queries read their own metadata.
async fn read_decode_key(
    fs: &dyn FileSystem,
    url: &str,
    size_bytes: u64,
    etag: Option<&str>,
    segment: &SegmentA0,
) -> KeyAttempt {
    let header = &segment.header;
    let hdr_len = proximadb_block_format::region_header_len(segment.a0.model.dim) as u64;
    if !within(size_bytes, header.rabitq_off, hdr_len)
        || !within(size_bytes, header.footer_off, header.footer_len)
    {
        return KeyAttempt::Unkeyable;
    }
    let read = async {
        let rabitq_header = fs.read_range(url, header.rabitq_off, hdr_len).await?;
        let footer = fs
            .read_range(url, header.footer_off, header.footer_len)
            .await?;
        Ok::<_, FilesystemError>((rabitq_header, footer))
    };
    let (rabitq_header, footer) = match read.await {
        Ok(parts) => parts,
        Err(error) => {
            tracing::debug!(%url, %error, "segment metadata unreadable; no decode key");
            return KeyAttempt::Transient;
        }
    };
    let Ok(footer) = SegmentFooterIndex::parse(&footer) else {
        return KeyAttempt::Unkeyable;
    };
    KeyAttempt::from_built(
        SegmentDecodeKey::from_segment(&segment.prefix, &segment.a0, &rabitq_header, &footer, etag),
        url,
    )
}

/// Keys the published directory may keep: none when the write gate is off
/// (so turning it off returns the directory to the D1 v1 format, carried
/// keys included), and otherwise only keys whose recorded ETag still matches
/// the segment's listing (a carried key for a rewritten object is dropped
/// rather than refused by every reader).
fn retain_current_decode_keys(
    dir: &mut PaxCentroidDirectory,
    decode_keys: bool,
    listed: &HashMap<String, (String, Option<String>)>,
) {
    for segment in &mut dir.segments {
        if !(decode_keys && key_matches_listing(segment, listed)) {
            segment.decode_key = None;
        }
    }
}

/// TD-PAXMETA-1 (ADR-098 D2): read an UNCOVERED segment's footer and build its
/// zero-encoded decode key — the coalesced-but-untrained segments a flush
/// writes, and trained segments whose dimension mismatches the directory. Two
/// ranged reads (header prefix, footer) — one when the caller passes the
/// `prefix` it already read. Unkeyable when the object is not coalesced PAX
/// or any part disagrees: the segment stays uncovered and keyless, and its
/// readers keep the per-segment footer path.
async fn read_uncovered_decode_key(
    fs: &dyn FileSystem,
    url: &str,
    size_bytes: u64,
    etag: Option<&str>,
    prefix: Option<Vec<u8>>,
) -> KeyAttempt {
    let prefix_len = (SEG_HEADER_PREFIX_LEN as u64).min(size_bytes);
    if prefix_len < SEG_HEADER_PREFIX_LEN as u64 {
        return KeyAttempt::Unkeyable;
    }
    let prefix = match prefix {
        Some(prefix) => prefix,
        None => match fs.read_range(url, 0, prefix_len).await {
            Ok(prefix) => prefix,
            Err(error) => {
                tracing::debug!(%url, %error, "segment header unreadable; no untrained key");
                return KeyAttempt::Transient;
            }
        },
    };
    if !is_coalesced_segment(&prefix) {
        return KeyAttempt::Unkeyable; // legacy block layout: never keyable
    }
    let Ok(header) = SegmentHeaderPrefix::parse(&prefix) else {
        return KeyAttempt::Unkeyable;
    };
    if header.footer_len == 0 || !within(size_bytes, header.footer_off, header.footer_len) {
        return KeyAttempt::Unkeyable;
    }
    let footer = match fs
        .read_range(url, header.footer_off, header.footer_len)
        .await
    {
        Ok(footer) => footer,
        Err(error) => {
            tracing::debug!(%url, %error, "segment footer unreadable; no untrained key");
            return KeyAttempt::Transient;
        }
    };
    let Ok(footer) = SegmentFooterIndex::parse(&footer) else {
        return KeyAttempt::Unkeyable;
    };
    KeyAttempt::from_built(
        SegmentDecodeKey::from_untrained_segment(&prefix, &footer, etag),
        url,
    )
}

/// Best-effort untrained-key attach for a segment just recorded as uncovered:
/// a failure leaves it keyless (readers use the footer path), never errors
/// the publish. Returns `true` when the attempt hit a read error (#2581
/// review MED-A: retryable, so never recorded as unkeyable).
async fn attach_untrained_key(
    builder: &mut proximadb_storage_common::centroid_directory::DirectoryBuilder,
    fs: &dyn FileSystem,
    name: &str,
    url: &str,
    size_bytes: u64,
    etag: Option<&str>,
    decode_keys: bool,
    prefix: Option<Vec<u8>>,
) -> bool {
    if !decode_keys {
        return false;
    }
    match read_uncovered_decode_key(fs, url, size_bytes, etag, prefix).await {
        KeyAttempt::Keyed(key) => {
            if let Err(error) = builder.set_decode_key(name, *key) {
                tracing::debug!(%url, %error, "untrained decode key refused; publishing keyless");
            }
            false
        }
        KeyAttempt::Unkeyable => false,
        KeyAttempt::Transient => true,
    }
}

/// Whether `segment`'s decode key records the ETag its listing reports.
fn key_matches_listing(
    segment: &DirectorySegment,
    listed: &HashMap<String, (String, Option<String>)>,
) -> bool {
    segment.decode_key.as_ref().is_some_and(|key| {
        listed
            .get(&segment.name)
            .is_some_and(|(_, etag)| key.matches_object(etag.as_deref()))
    })
}

/// Drop every freshly added key whose rebuilt A0 is not byte-identical to
/// the segment's own (e.g. two models sharing a `model_id`): a key must never
/// describe a segment differently from its bytes.
fn verify_decode_keys(dir: &mut PaxCentroidDirectory, a0_by_name: &HashMap<String, Vec<u8>>) {
    for idx in 0..dir.segments.len() {
        let Some(expected) = a0_by_name.get(&dir.segments[idx].name) else {
            continue;
        };
        if dir.segments[idx].decode_key.is_none() {
            continue;
        }
        let rebuilt = dir.segment_decode(idx).map(|d| d.a0);
        if rebuilt.as_ref().ok() != Some(expected) {
            tracing::warn!(
                segment = %dir.segments[idx].name,
                "decode key does not reproduce the segment's A0; publishing without it"
            );
            dir.segments[idx].decode_key = None;
        }
    }
}

/// The first directory among `objects` (`(generation, url)`, newest first)
/// that reads, parses and records its listed generation; corrupt or
/// unreadable generations are skipped. Shared by the publisher (an older
/// valid base still saves A0 reads) and the query-side reader (a corrupt
/// newest generation falls back instead of disabling the directory).
/// `resident` serves a resident copy without a GET (TD-TIER-1 SC4-5; the
/// query path), otherwise every object is read from the store (publish).
/// Concrete owned inputs and a plain flag, not a generic iterator or an
/// async closure: either makes the compaction worker future not `Send`.
pub(crate) async fn first_valid_directory(
    fs: &dyn FileSystem,
    objects: &[(u64, String)],
    resident: bool,
) -> Option<PaxCentroidDirectory> {
    first_valid_directory_noting_read_errors(fs, objects, resident)
        .await
        .0
}

/// [`first_valid_directory`], also reporting whether a NEWER object was
/// skipped because it could not be READ (a possibly transient error), as
/// opposed to read-but-invalid. #2581 review LOW-1: the reader caches a
/// fallback only in the second case, so a transient error is retried.
pub(crate) async fn first_valid_directory_noting_read_errors(
    fs: &dyn FileSystem,
    objects: &[(u64, String)],
    resident: bool,
) -> (Option<PaxCentroidDirectory>, bool) {
    let mut skipped_unreadable = false;
    for (generation, url) in objects {
        let (generation, url) = (*generation, url.as_str());
        let read = if resident {
            crate::storage::engines::sst::segment_io::ResidentRangeRead::read_resident(fs, url)
                .await
        } else {
            fs.read(url).await
        };
        match read {
            Ok(bytes) => match PaxCentroidDirectory::parse(&bytes) {
                Ok(dir) if dir.generation == generation => {
                    return (Some(dir), skipped_unreadable);
                }
                Ok(_) => tracing::warn!(%url, "centroid directory generation mismatch"),
                Err(error) => tracing::warn!(%url, %error, "corrupt centroid directory"),
            },
            Err(error) => {
                skipped_unreadable = true;
                tracing::warn!(%url, %error, "unreadable centroid directory");
            }
        }
    }
    (None, skipped_unreadable)
}

/// Newest directory in `objects` that reads and parses.
async fn load_newest_valid(
    fs: &dyn FileSystem,
    objects: &[(u64, &DirEntry)],
) -> Option<PaxCentroidDirectory> {
    let objects: Vec<(u64, String)> = objects.iter().map(|(g, e)| (*g, e.url.clone())).collect();
    first_valid_directory(fs, &objects, false).await
}

/// The newest valid directory of the collection data directory `dir_url`
/// (one LIST plus one read), or `None` when there is none or it is unreadable.
pub(crate) async fn load_newest_directory(
    fs: &dyn FileSystem,
    dir_url: &str,
) -> Option<PaxCentroidDirectory> {
    let entries = fs.list(dir_url.trim_end_matches('/')).await.ok()?;
    load_newest_valid(fs, &directory_objects_newest_first(dir_url, &entries)).await
}

/// Upper bound on keyless entries one publish retries for a key (#2581
/// review MED-1): keeps the flush-time publish's extra reads bounded
/// regardless of how many legacy keyless entries a directory carries.
const MAX_KEY_UPGRADES_PER_PUBLISH: usize = 16;

/// Process-local negative cache of objects a publish tried to key and could
/// not (#2581 review MED-1), keyed by `(url, size, listed ETag)` so a
/// rewritten object is tried afresh. Bounded: a full cache is reset, which
/// only costs one more attempt per object.
mod unkeyable {
    use std::collections::HashSet;
    use std::sync::{Mutex, OnceLock, PoisonError};

    const MAX_ENTRIES: usize = 4096;

    type Key = (String, u64, Option<String>);

    fn set() -> &'static Mutex<HashSet<Key>> {
        static SET: OnceLock<Mutex<HashSet<Key>>> = OnceLock::new();
        SET.get_or_init(Default::default)
    }

    pub(super) fn contains(url: &str, size: u64, etag: Option<&str>) -> bool {
        set()
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .contains(&(url.to_owned(), size, etag.map(str::to_owned)))
    }

    pub(super) fn insert(url: &str, size: u64, etag: Option<&str>) {
        let mut set = set().lock().unwrap_or_else(PoisonError::into_inner);
        if set.len() >= MAX_ENTRIES {
            set.clear();
        }
        set.insert((url.to_owned(), size, etag.map(str::to_owned)));
    }
}

/// Process-local backoff for keyless entries whose key attempt hit a READ
/// error (#2581 review round 3): e.g. an Archive-tier blob or a persistent
/// 403 keeps failing, and must not re-cost its reads on every publish nor
/// hold the retry window. Clock-free by design: the backoff is counted in
/// publishes that consider the entry (each skips it once), which is the
/// unit the cost is paid in; a wall clock would add an untested time
/// dependency and still need a per-publish rate. After the n-th consecutive
/// failure the entry is skipped by the next `2^(n-1) - 1` publishes (capped
/// at `MAX_SKIP`): the first retry is immediate. Keyed by
/// `(url, size, listed ETag)` like the `unkeyable` cache; bounded the same
/// way (a full map is reset, which only makes entries due early).
mod retry_backoff {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock, PoisonError};

    const MAX_ENTRIES: usize = 4096;
    const MAX_SKIP: u32 = 63;

    type Key = (String, u64, Option<String>);

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) enum Standing {
        /// Never failed transiently: tried first.
        Fresh,
        /// Failed before; its backoff has run out.
        Due,
        /// Failed before; skipped by this publish.
        Waiting,
    }

    struct State {
        failures: u32,
        skip: u32,
    }

    fn map() -> &'static Mutex<HashMap<Key, State>> {
        static MAP: OnceLock<Mutex<HashMap<Key, State>>> = OnceLock::new();
        MAP.get_or_init(Default::default)
    }

    fn key(url: &str, size: u64, etag: Option<&str>) -> Key {
        (url.to_owned(), size, etag.map(str::to_owned))
    }

    /// The entry's standing for this publish; a `Waiting` entry's remaining
    /// skip count is consumed. Call once per entry per publish.
    pub(super) fn standing(url: &str, size: u64, etag: Option<&str>) -> Standing {
        let mut map = map().lock().unwrap_or_else(PoisonError::into_inner);
        match map.get_mut(&key(url, size, etag)) {
            None => Standing::Fresh,
            Some(state) if state.skip == 0 => Standing::Due,
            Some(state) => {
                state.skip -= 1;
                Standing::Waiting
            }
        }
    }

    pub(super) fn record_failure(url: &str, size: u64, etag: Option<&str>) {
        let mut map = map().lock().unwrap_or_else(PoisonError::into_inner);
        if map.len() >= MAX_ENTRIES {
            map.clear();
        }
        let state = map.entry(key(url, size, etag)).or_insert(State {
            failures: 0,
            skip: 0,
        });
        state.failures = state.failures.saturating_add(1);
        let exp = state.failures.saturating_sub(1).min(31);
        state.skip = (1u32 << exp).saturating_sub(1).min(MAX_SKIP);
    }

    pub(super) fn forget(url: &str, size: u64, etag: Option<&str>) {
        map()
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&key(url, size, etag));
    }
}

async fn object_size(fs: &dyn FileSystem, entry: &DirEntry) -> Option<u64> {
    if entry.metadata.size > 0 {
        return Some(entry.metadata.size);
    }
    fs.metadata(&entry.url).await.ok().map(|m| m.size)
}

/// Bring the directory of the collection data directory `dir_url` up to date.
/// Returns the generation written, or `None` when nothing changed (or a
/// concurrent publisher kept winning).
pub async fn publish_centroid_directory(
    fs: &dyn FileSystem,
    dir_url: &str,
) -> anyhow::Result<Option<u64>> {
    Ok(publish_centroid_directory_with_listing(fs, dir_url)
        .await?
        .generation)
}

/// What one publish did, and the directory listing it leaves behind.
#[derive(Debug, Default)]
pub(crate) struct DirectoryPublication {
    /// The generation written, or `None` when nothing changed.
    pub generation: Option<u64>,
    /// `None` when concurrent publishers won every attempt: the last listing is
    /// then stale.
    pub listing: Option<DirectoryListing>,
}

/// The data directory as the publish's last attempt listed it, with the object
/// it wrote added and the generations it collected removed.
#[derive(Debug)]
pub(crate) struct DirectoryListing {
    pub entries: Vec<DirEntry>,
    /// The instant before the LIST was sent. A segment published later, by
    /// another server too, may be missing.
    pub listed_at: std::time::Instant,
}

/// [`publish_centroid_directory`], also handing back the listing it fetched,
/// so a caller that needs the live segments next does not LIST again.
pub(crate) async fn publish_centroid_directory_with_listing(
    fs: &dyn FileSystem,
    dir_url: &str,
) -> anyhow::Result<DirectoryPublication> {
    let dir_url = dir_url.trim_end_matches('/');
    // Per-publish state shared by the create-only retries: keyless entries
    // this publish already tried, and each entry's backoff standing (read
    // once per publish, so a retry does not advance the backoff twice).
    let mut tried_this_publish: std::collections::HashSet<String> =
        std::collections::HashSet::new();
    let mut standings: HashMap<String, retry_backoff::Standing> = HashMap::new();
    for _ in 0..PUBLISH_ATTEMPTS {
        let listed_at = std::time::Instant::now();
        let entries = fs.list(dir_url).await?;
        let pending = retirement_ledger::pending_paths();
        let mut live = Vec::new();
        let mut urls: HashMap<String, (String, Option<String>)> = HashMap::new();
        for entry in &entries {
            if !entry.name.ends_with(".pax")
                || pending.contains(&entry.url)
                || !crate::storage::common::compaction_orchestrator::StagingDetector
                    .is_published_entry(dir_url, entry)
            {
                continue;
            }
            let Some(size_bytes) = object_size(fs, entry).await else {
                continue; // vanished between LIST and stat: not live
            };
            urls.insert(
                entry.name.clone(),
                (entry.url.clone(), entry.metadata.etag.clone()),
            );
            live.push(LiveSegment {
                name: entry.name.clone(),
                size_bytes,
            });
        }
        let live_size: HashMap<&str, u64> = live
            .iter()
            .map(|s| (s.name.as_str(), s.size_bytes))
            .collect();
        let objects = directory_objects_newest_first(dir_url, &entries);
        let newest_generation = objects.first().map(|(g, _)| *g);
        let base = load_newest_valid(fs, &objects).await;
        let decode_keys = directory_decode_keys_write_enabled();
        // D6: a carried entry whose key no longer matches its object (a
        // rewrite in place) is reloaded, cells included. ADR-042: so is a key
        // carried from a v2 base (no filter facts) — a one-time re-read of
        // that segment's header and footer, after which the v3 entry is
        // carried like any other.
        let carry = |segment: &DirectorySegment| {
            segment.decode_key.as_ref().is_none_or(|key| {
                key_matches_listing(segment, &urls) && (key.filter_facts.is_some() || !decode_keys)
            })
        };
        // Post-#2535 review M1: a carried KEYLESS entry (a pre-key base, a
        // transient footer-read failure, a key gate toggled off then on) is
        // retried for a key while keys are written, instead of being carried
        // keyless forever. Bounded (#2581 review MED-1): each object is tried
        // at most once per process (`unkeyable` negative cache, also across
        // this publish's create-only retries), and at most
        // MAX_KEY_UPGRADES_PER_PUBLISH per publish, so a collection of
        // permanently unkeyable legacy segments costs no reads in steady
        // state. #2581 review LOW-2: a keyless entry records no ETag, so its
        // carried coverage cannot be shown to describe the listed object; a
        // COVERED candidate is therefore reloaded whole (cells + key) rather
        // than given a fresh-ETag key on stale cells. An UNCOVERED candidate
        // carries only its size, so its key is attached in place.
        // #2581 review round 3: the window is filled with never-tried
        // entries first, then entries whose transient-failure backoff has
        // expired, and never with an entry this publish already tried (its
        // create-only retries), so persistently failing entries cannot hold
        // the window and starve keyable ones.
        let candidates: Vec<DirectorySegment> = match (&base, decode_keys) {
            (Some(base), true) => {
                let mut fresh = Vec::new();
                let mut due = Vec::new();
                for s in &base.segments {
                    if s.decode_key.is_some()
                        || tried_this_publish.contains(&s.name)
                        || live_size.get(s.name.as_str()) != Some(&s.size_bytes)
                    {
                        continue;
                    }
                    let Some((url, etag)) = urls.get(&s.name) else {
                        continue;
                    };
                    if unkeyable::contains(url, s.size_bytes, etag.as_deref()) {
                        continue;
                    }
                    let standing = *standings.entry(s.name.clone()).or_insert_with(|| {
                        retry_backoff::standing(url, s.size_bytes, etag.as_deref())
                    });
                    match standing {
                        retry_backoff::Standing::Fresh => fresh.push(s.clone()),
                        retry_backoff::Standing::Due => due.push(s.clone()),
                        retry_backoff::Standing::Waiting => {}
                    }
                }
                fresh
                    .into_iter()
                    .chain(due)
                    .take(MAX_KEY_UPGRADES_PER_PUBLISH)
                    .collect()
            }
            _ => Vec::new(),
        };
        let reload: std::collections::HashSet<&str> = candidates
            .iter()
            .filter(|s| s.is_covered())
            .map(|s| s.name.as_str())
            .collect();
        let mut plan = plan_reconcile_keeping(base.as_ref(), &live, |segment| {
            !reload.contains(segment.name.as_str()) && carry(segment)
        });
        // Whether anything OTHER than an upgrade attempt changed: an attempt
        // that gains no key must not write a generation on its own.
        let base_changed = if reload.is_empty() {
            plan.changed
        } else {
            plan_reconcile_keeping(base.as_ref(), &live, carry).changed
        };
        // A base older than the newest object (the newest was corrupt) is
        // republished even if it matches the live set, and so is one whose
        // keys the write gate no longer allows (turning the gate off must
        // return the directory to v1 without waiting for another change).
        let base_is_newest = base.as_ref().map(|d| d.generation) == newest_generation;
        let keys_to_drop = !decode_keys
            && base
                .as_ref()
                .is_some_and(|d| d.segments.iter().any(|s| s.decode_key.is_some()));
        if !plan.changed && base_is_newest && !keys_to_drop && candidates.is_empty() {
            return Ok(DirectoryPublication {
                generation: None,
                listing: Some(DirectoryListing { entries, listed_at }),
            });
        }
        let mut a0_by_name = HashMap::new();
        // Segments whose key attempt this publish hit a READ error: retryable,
        // never recorded as unkeyable (#2581 review MED-A).
        let mut transient: std::collections::HashSet<String> = std::collections::HashSet::new();
        for segment in candidates.iter().filter(|s| !s.is_covered()) {
            let Some((url, etag)) = urls.get(&segment.name) else {
                continue;
            };
            if attach_untrained_key(
                &mut plan.builder,
                fs,
                &segment.name,
                url,
                segment.size_bytes,
                etag.as_deref(),
                decode_keys,
                None,
            )
            .await
            {
                transient.insert(segment.name.clone());
            }
        }
        for segment in &plan.to_load {
            let (url, etag) = &urls[&segment.name];
            match read_segment_a0_with_header(fs, url, segment.size_bytes).await {
                Ok(SegmentA0Read::Trained(read)) => {
                    if let Err(error) =
                        plan.builder
                            .add_covered(&segment.name, segment.size_bytes, &read.a0)
                    {
                        tracing::debug!(%url, %error, "segment not addressable by the directory");
                        plan.builder
                            .add_uncovered(&segment.name, segment.size_bytes);
                        // TD-PAXMETA-1: a trained segment the directory cannot
                        // address (dimension mismatch) still gets its
                        // collection-level facts published.
                        if attach_untrained_key(
                            &mut plan.builder,
                            fs,
                            &segment.name,
                            url,
                            segment.size_bytes,
                            etag.as_deref(),
                            decode_keys,
                            Some(read.prefix.clone()),
                        )
                        .await
                        {
                            transient.insert(segment.name.clone());
                        }
                    } else if decode_keys {
                        match read_decode_key(fs, url, segment.size_bytes, etag.as_deref(), &read)
                            .await
                        {
                            KeyAttempt::Keyed(key) => {
                                if plan.builder.set_decode_key(&segment.name, *key).is_ok() {
                                    a0_by_name.insert(segment.name.clone(), read.a0_bytes);
                                }
                            }
                            KeyAttempt::Transient => {
                                transient.insert(segment.name.clone());
                            }
                            KeyAttempt::Unkeyable => {}
                        }
                    }
                }
                Ok(SegmentA0Read::Untrained { prefix }) => {
                    plan.builder
                        .add_uncovered(&segment.name, segment.size_bytes);
                    // TD-PAXMETA-1: a coalesced-but-untrained segment (the
                    // flush layout) carries its footer facts in the directory.
                    if attach_untrained_key(
                        &mut plan.builder,
                        fs,
                        &segment.name,
                        url,
                        segment.size_bytes,
                        etag.as_deref(),
                        decode_keys,
                        prefix,
                    )
                    .await
                    {
                        transient.insert(segment.name.clone());
                    }
                }
                // Transient read failure: leave the segment out of the stamp
                // entirely, so readers scan it per segment and the next
                // publish retries it (never recorded as unkeyable).
                Err(error) => {
                    transient.insert(segment.name.clone());
                    tracing::warn!(%url, %error, "segment A0 unreadable; not stamped");
                }
            }
        }
        let generation = newest_generation.map_or(1, |g| g.saturating_add(1));
        let mut dir = plan.builder.build(generation)?;
        verify_decode_keys(&mut dir, &a0_by_name);
        retain_current_decode_keys(&mut dir, decode_keys, &urls);
        let upgraded = {
            let by_name = dir.segment_indices_by_name();
            let keyed = |name: &str| {
                by_name
                    .get(name)
                    .and_then(|&idx| dir.segments.get(idx))
                    .is_some_and(|s| s.decode_key.is_some())
            };
            if decode_keys {
                // Every object this publish DEFINITIVELY could not key (its
                // bytes yield none, or the key failed A0 verification) is not
                // tried again by this process (review MED-1); a read error
                // stays retryable (review MED-A).
                let tried = candidates
                    .iter()
                    .map(|s| (s.name.as_str(), s.size_bytes))
                    .chain(plan.to_load.iter().map(|s| (s.name.as_str(), s.size_bytes)));
                for (name, size) in tried {
                    let stamped = by_name.contains_key(name);
                    let is_candidate = candidates.iter().any(|c| c.name == name);
                    let Some((url, etag)) = urls.get(name) else {
                        continue;
                    };
                    let etag = etag.as_deref();
                    if keyed(name) {
                        retry_backoff::forget(url, size, etag);
                    } else if transient.contains(name) {
                        // Retryable, but backed off (round 3) so a
                        // persistently failing object stops costing reads on
                        // every publish.
                        retry_backoff::record_failure(url, size, etag);
                    } else if stamped || is_candidate {
                        unkeyable::insert(url, size, etag);
                        retry_backoff::forget(url, size, etag);
                    }
                }
            }
            tried_this_publish.extend(candidates.iter().map(|c| c.name.clone()));
            candidates.iter().any(|c| keyed(&c.name))
        };
        if !base_changed && base_is_newest && !keys_to_drop && !upgraded {
            return Ok(DirectoryPublication {
                generation: None, // no candidate gained a key
                listing: Some(DirectoryListing { entries, listed_at }),
            });
        }
        let bytes = dir.to_bytes()?;
        let url = format!("{dir_url}/{}", object_name(generation));
        // TD-TIER-1 SC5 residual: control objects (the centroid directory)
        // keep an EXPLICIT Hot tier so a cold-tier bucket policy never
        // transitions-lifecycle-moves them — they are read on every query.
        let options = crate::storage::persistence::filesystem::FileOptions::for_access_tier(Some(
            proximadb_storage_filesystem_types::ObjectAccessTier::Hot,
        ));
        match fs.write_if_absent(&url, &bytes, options).await {
            Ok(()) => {
                let mut collected = std::collections::HashSet::new();
                for (old, entry) in &objects {
                    // TD-TIER-1 SC4-5: g-1 is kept remotely for readers but is
                    // no longer what queries read — drop its resident copy so
                    // it stops charging the grant (review N-b).
                    if old.saturating_add(1) == generation {
                        crate::storage::engines::sst::segment_io::forget_object(&entry.url);
                    }
                    if old.saturating_add(1) < generation {
                        match fs.delete(&entry.url).await {
                            // TD-TIER-1 SC4-5: a collected generation's resident
                            // copy must not keep charging the grant.
                            Ok(()) => {
                                crate::storage::engines::sst::segment_io::forget_object(&entry.url);
                                collected.insert(entry.url.clone());
                            }
                            Err(error) => tracing::debug!(
                                url = %entry.url,
                                %error,
                                "centroid directory GC deferred"
                            ),
                        }
                    }
                }
                // Spelled as LIST spells it: a back-end reports one scheme for
                // every alias (`adls://` as `az://`), and a reader reloads a
                // directory whose URL changed.
                let url = urls
                    .values()
                    .find_map(|(segment, _)| segment.rsplit_once('/'))
                    .map_or(url, |(parent, _)| {
                        format!("{parent}/{}", object_name(generation))
                    });
                let mut entries = entries;
                entries.retain(|entry| !collected.contains(&entry.url));
                entries.push(DirEntry {
                    name: object_name(generation),
                    metadata: FsFileMetadata {
                        path: url.clone(),
                        size: bytes.len() as u64,
                        ..Default::default()
                    },
                    url,
                });
                return Ok(DirectoryPublication {
                    generation: Some(generation),
                    listing: Some(DirectoryListing { entries, listed_at }),
                });
            }
            Err(FilesystemError::AlreadyExists(_)) => continue,
            Err(error) => return Err(error.into()),
        }
    }
    tracing::debug!(
        dir_url,
        "centroid directory publish lost every race; next compaction repairs"
    );
    Ok(DirectoryPublication::default())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::storage::engines::sst::segment_format::write_pax_segment_compacted;
    use crate::storage::persistence::filesystem::local::{LocalConfig, LocalFileSystem};
    use proximadb_block_format::VectorQuant;
    use proximadb_records::{EmbeddingCell, ProximaRecord};
    use std::sync::Arc;

    const DIM: usize = 16;

    fn enable_trained_layout() {
        // SAFETY: nextest runs each test in its own process.
        unsafe {
            std::env::set_var("PROXIMADB_PAX_COALESCED_RABITQ", "1");
            std::env::set_var("PROXIMADB_PAX_WRITE_A0_TRAIN", "1");
            std::env::set_var("PROXIMADB_IVF_K", "4");
        }
    }

    fn records(seed: usize, n: usize) -> Vec<ProximaRecord> {
        (0..n)
            .map(|i| {
                let vector = (0..DIM)
                    .map(|d| ((((i + seed) * 131 + d * 17) % 251) as f32) * 0.01)
                    .collect::<Vec<f32>>();
                let mut r = ProximaRecord {
                    oid: format!("s{seed}-{i}"),
                    tenant_id: "t".into(),
                    created_at_ns: 1000 + i as i64,
                    updated_at_ns: 1000 + i as i64,
                    ..Default::default()
                };
                r.embeddings
                    .push(EmbeddingCell::new_fp32("", "dense", DIM as u32, vector));
                r
            })
            .collect()
    }

    pub(crate) fn write_segment(dir: &std::path::Path, name: &str, seed: usize) {
        write_pax_segment_compacted(
            &dir.join(name),
            &records(seed, 300),
            "col",
            1,
            VectorQuant::RaBitQ,
            VectorQuant::Sq8,
            false,
            Some(16 * 1024),
            None,
        )
        .expect("write trained segment");
    }

    async fn local_fs() -> LocalFileSystem {
        LocalFileSystem::new(LocalConfig::default()).await.unwrap()
    }

    /// Parsable directories, newest first.
    async fn newest(fs: &dyn FileSystem, dir: &str) -> Vec<(u64, PaxCentroidDirectory)> {
        let entries = fs.list(dir).await.unwrap();
        let mut out = Vec::new();
        for (generation, entry) in directory_objects_newest_first(dir, &entries) {
            let bytes = fs.read(&entry.url).await.unwrap();
            if let Ok(dir) = PaxCentroidDirectory::parse(&bytes) {
                out.push((generation, dir));
            }
        }
        out
    }

    #[tokio::test]
    async fn publish_covers_exactly_the_live_trained_segments() {
        enable_trained_layout();
        let tmp = tempfile::tempdir().unwrap();
        write_segment(tmp.path(), "a.pax", 0);
        write_segment(tmp.path(), "b.pax", 7);
        std::fs::write(tmp.path().join("l0.pax"), b"not a coalesced segment").unwrap();
        std::fs::write(tmp.path().join("retire-pending.json"), b"{}").unwrap();
        let fs = local_fs().await;
        let dir_url = tmp.path().to_string_lossy().to_string();

        assert_eq!(
            publish_centroid_directory(&fs, &dir_url).await.unwrap(),
            Some(1)
        );
        let published = newest(&fs, &dir_url).await;
        assert_eq!(published.len(), 1);
        let dir = &published[0].1;
        let covered: Vec<&str> = dir
            .covered_segments()
            .map(|(_, s)| s.name.as_str())
            .collect();
        assert_eq!(covered, ["a.pax", "b.pax"]);
        let uncovered: Vec<&str> = dir
            .segments
            .iter()
            .filter(|s| !s.is_covered())
            .map(|s| s.name.as_str())
            .collect();
        assert_eq!(uncovered, ["l0.pax"], "examined but not addressable");
        assert_eq!(dir.dim as usize, DIM);
        for (idx, segment) in dir.covered_segments() {
            assert_eq!(segment.rows_covered, 300);
            assert!(dir.cells.iter().any(|c| c.segment_idx as usize == idx));
        }

        // Every cell's extents equal the segment's own A0.
        for (idx, segment) in dir.covered_segments() {
            let url = tmp.path().join(&segment.name).to_string_lossy().to_string();
            let a0 = read_segment_a0(&fs, &url, segment.size_bytes)
                .await
                .unwrap()
                .unwrap();
            for cell in dir.cells.iter().filter(|c| c.segment_idx as usize == idx) {
                assert_eq!(cell.entry, a0.cells[cell.a0_cell as usize]);
            }
        }

        // Nothing changed: no new generation.
        assert_eq!(
            publish_centroid_directory(&fs, &dir_url).await.unwrap(),
            None
        );
    }

    /// TD-PAXDIR-1 D6: every covered segment is published with a decode key
    /// that rebuilds its header, Region A0, Region-A header and the footer's
    /// ANN fields exactly as the segment stores them.
    #[tokio::test]
    async fn published_decode_keys_reproduce_the_segment_metadata() {
        enable_trained_layout();
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("PROXIMADB_PAX_WRITE_DIRECTORY_DECODE_KEYS", "1") };
        let tmp = tempfile::tempdir().unwrap();
        write_segment(tmp.path(), "a.pax", 0);
        write_segment(tmp.path(), "b.pax", 7);
        let fs = local_fs().await;
        let dir_url = tmp.path().to_string_lossy().to_string();
        publish_centroid_directory(&fs, &dir_url).await.unwrap();
        let dir = &newest(&fs, &dir_url).await[0].1;
        assert_eq!(dir.covered_segments().count(), 2, "both segments covered");
        for (idx, segment) in dir.covered_segments() {
            // Read the segment's own metadata through the FileSystem seam,
            // as ranged reads — the same way the query path would.
            let url = format!("{dir_url}/{}", segment.name);
            let read = |off: u64, len: u64| fs.read_range(&url, off, len);
            let prefix = read(0, SEG_HEADER_PREFIX_LEN as u64).await.unwrap();
            let header = SegmentHeaderPrefix::parse(&prefix).unwrap();
            let decoded = dir
                .segment_decode(idx)
                .expect("covered segments carry a key");
            assert_eq!(decoded.header_prefix, prefix);
            assert_eq!(
                decoded.a0,
                read(header.a0_off, header.a0_len).await.unwrap()
            );
            let hdr_len = proximadb_block_format::region_header_len(DIM as u32) as u64;
            assert_eq!(
                decoded.rabitq_header,
                read(header.rabitq_off, hdr_len).await.unwrap()
            );
            let real = SegmentFooterIndex::parse(
                &read(header.footer_off, header.footer_len).await.unwrap(),
            )
            .unwrap();
            let ann = SegmentFooterIndex::parse(&decoded.ann_footer).unwrap();
            assert_eq!(ann.row_count, real.row_count);
            assert_eq!(
                (ann.sq8_min.to_bits(), ann.sq8_scale.to_bits()),
                (real.sq8_min.to_bits(), real.sq8_scale.to_bits())
            );
            assert_eq!(ann.embed_dim, real.embed_dim);
            assert_eq!(ann.embed_count, real.embed_count);
            assert_eq!(ann.embed_quant_tag, real.embed_quant_tag);
            assert_eq!(ann.has_f32_tier, real.has_f32_tier);
            assert_eq!(
                (ann.rabitq_off, ann.rabitq_len, ann.sq8_off, ann.sq8_len),
                (real.rabitq_off, real.rabitq_len, real.sq8_off, real.sq8_len)
            );
            assert_eq!(
                (ann.a0_off, ann.a0_len, ann.c_off, ann.c_len),
                (real.a0_off, real.a0_len, real.c_off, real.c_len)
            );
            assert_eq!(ann.blocks, real.blocks);
            assert_eq!(ann.block_stats, real.block_stats);
        }
    }

    /// Turning the decode-key write gate off returns the next publish to the
    /// D1 (v1) format, even for keys carried from a keyed base.
    #[tokio::test]
    async fn turning_the_key_gate_off_drops_carried_keys() {
        enable_trained_layout();
        let tmp = tempfile::tempdir().unwrap();
        write_segment(tmp.path(), "a.pax", 0);
        let fs = local_fs().await;
        let dir_url = tmp.path().to_string_lossy().to_string();
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("PROXIMADB_PAX_WRITE_DIRECTORY_DECODE_KEYS", "1") };
        assert_eq!(
            publish_centroid_directory(&fs, &dir_url).await.unwrap(),
            Some(1)
        );
        let keyed = fs
            .read(&format!("{dir_url}/{}", object_name(1)))
            .await
            .unwrap();
        // ADR-042 (2026-11-21): a keyed directory is written as v3 (the key
        // carries the filter facts; breaking change accepted pre-GA).
        assert_eq!(keyed[4], 3, "v3 with a key");

        // No live change: turning the gate off alone republishes as v1,
        // once; a later change keeps v1.
        unsafe { std::env::set_var("PROXIMADB_PAX_WRITE_DIRECTORY_DECODE_KEYS", "0") };
        assert_eq!(
            publish_centroid_directory(&fs, &dir_url).await.unwrap(),
            Some(2)
        );
        let v1 = fs
            .read(&format!("{dir_url}/{}", object_name(2)))
            .await
            .unwrap();
        assert_eq!(v1[4], 1, "the gate alone returns the directory to v1");
        assert_eq!(
            publish_centroid_directory(&fs, &dir_url).await.unwrap(),
            None,
            "and only once"
        );
        write_segment(tmp.path(), "b.pax", 7);
        assert_eq!(
            publish_centroid_directory(&fs, &dir_url).await.unwrap(),
            Some(3)
        );
        let bytes = fs
            .read(&format!("{dir_url}/{}", object_name(3)))
            .await
            .unwrap();
        assert_eq!(bytes[4], 1, "back to v1");
        let dir = PaxCentroidDirectory::parse(&bytes).unwrap();
        assert_eq!(dir.covered_segments().count(), 2);
        assert!(dir.segments.iter().all(|s| s.decode_key.is_none()));
    }

    /// A carried key whose recorded ETag no longer matches the listing means
    /// the object was rewritten in place: the segment is reloaded (cells and
    /// key), not carried. The local backend lists no ETag, so the newest
    /// generation is planted with a key recording one.
    #[tokio::test]
    async fn a_stale_etag_reloads_the_segment() {
        enable_trained_layout();
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("PROXIMADB_PAX_WRITE_DIRECTORY_DECODE_KEYS", "1") };
        let tmp = tempfile::tempdir().unwrap();
        write_segment(tmp.path(), "a.pax", 0);
        let fs = local_fs().await;
        let dir_url = tmp.path().to_string_lossy().to_string();
        publish_centroid_directory(&fs, &dir_url).await.unwrap();
        let mut planted = newest(&fs, &dir_url).await.remove(0).1;
        planted.generation = 2;
        planted.segments[0].decode_key.as_mut().unwrap().object_etag = Some("old".into());
        fs.write_if_absent(
            &format!("{dir_url}/{}", object_name(2)),
            &planted.to_bytes().unwrap(),
            None,
        )
        .await
        .unwrap();

        assert_eq!(
            publish_centroid_directory(&fs, &dir_url).await.unwrap(),
            Some(3),
            "a stale key is a change"
        );
        let dir = &newest(&fs, &dir_url).await[0].1;
        let key = dir.segments[0].decode_key.as_ref().expect("reloaded key");
        assert!(key.matches_object(None), "rebuilt from the listed object");
        assert_eq!(
            publish_centroid_directory(&fs, &dir_url).await.unwrap(),
            None
        );
    }

    /// With the decode-key write gate off, a publish writes the D1 (v1)
    /// format byte for byte: no keys, no extra segment reads.
    #[tokio::test]
    async fn without_the_key_gate_the_directory_is_the_d1_format() {
        enable_trained_layout();
        // Default ON since D8 — disable via the kill-switch for this arm.
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("PROXIMADB_PAX_WRITE_DIRECTORY_DECODE_KEYS", "0") };
        assert!(!directory_decode_keys_write_enabled());
        let tmp = tempfile::tempdir().unwrap();
        write_segment(tmp.path(), "a.pax", 0);
        let fs = local_fs().await;
        let dir_url = tmp.path().to_string_lossy().to_string();
        publish_centroid_directory(&fs, &dir_url).await.unwrap();
        let bytes = fs
            .read(&format!("{dir_url}/{}", object_name(1)))
            .await
            .unwrap();
        assert_eq!(bytes[4], 1, "v1");
        let dir = PaxCentroidDirectory::parse(&bytes).unwrap();
        assert_eq!(dir.covered_segments().count(), 1);
        assert!(dir.segments.iter().all(|s| s.decode_key.is_none()));
    }

    #[tokio::test]
    async fn publish_tracks_compaction_and_garbage_collects_old_generations() {
        enable_trained_layout();
        let tmp = tempfile::tempdir().unwrap();
        let fs = local_fs().await;
        let dir_url = tmp.path().to_string_lossy().to_string();
        write_segment(tmp.path(), "a.pax", 0);
        write_segment(tmp.path(), "b.pax", 7);
        assert_eq!(
            publish_centroid_directory(&fs, &dir_url).await.unwrap(),
            Some(1)
        );

        // A compaction folds a + b into c.
        write_segment(tmp.path(), "c.pax", 3);
        std::fs::remove_file(tmp.path().join("a.pax")).unwrap();
        std::fs::remove_file(tmp.path().join("b.pax")).unwrap();
        assert_eq!(
            publish_centroid_directory(&fs, &dir_url).await.unwrap(),
            Some(2)
        );
        let covered: Vec<String> = newest(&fs, &dir_url).await[0]
            .1
            .covered_segments()
            .map(|(_, s)| s.name.clone())
            .collect();
        assert_eq!(covered, ["c.pax"]);

        write_segment(tmp.path(), "d.pax", 5);
        assert_eq!(
            publish_centroid_directory(&fs, &dir_url).await.unwrap(),
            Some(3)
        );
        let generations: Vec<u64> = newest(&fs, &dir_url)
            .await
            .iter()
            .map(|(g, _)| *g)
            .collect();
        assert_eq!(generations, [3, 2], "keeps the newest two generations");
    }

    #[tokio::test]
    async fn a_corrupt_newest_generation_is_superseded_by_a_rebuild() {
        enable_trained_layout();
        let tmp = tempfile::tempdir().unwrap();
        let fs = local_fs().await;
        let dir_url = tmp.path().to_string_lossy().to_string();
        write_segment(tmp.path(), "a.pax", 0);
        std::fs::write(tmp.path().join(object_name(4)), b"garbage").unwrap();
        assert_eq!(
            publish_centroid_directory(&fs, &dir_url).await.unwrap(),
            Some(5)
        );
        let dir = &newest(&fs, &dir_url).await[0].1;
        assert_eq!(dir.generation, 5);
        assert_eq!(dir.covered_segments().count(), 1);
    }

    /// The listing a publish hands back is the one a LIST would answer now: the
    /// directory it wrote is in it, the generation it collected is not, and every
    /// URL is spelled as LIST spells it, also under a scheme alias.
    #[tokio::test]
    async fn the_returned_listing_is_what_a_list_answers_after_the_publish() {
        use crate::storage::persistence::filesystem::object_store_fs::test_support::azure_over_store;
        let fs = azure_over_store(Arc::new(object_store::memory::InMemory::new()));
        let dir_url = "adls://listing/7/data";
        for name in [&object_name(1), &object_name(2)] {
            fs.write(&format!("{dir_url}/{name}"), b"unreadable", None)
                .await
                .unwrap();
        }
        fs.write(
            &format!("{dir_url}/L0_20261225T000001_00000001.pax"),
            &[7u8; 64],
            None,
        )
        .await
        .unwrap();

        let publication = publish_centroid_directory_with_listing(&fs, dir_url)
            .await
            .unwrap();
        assert_eq!(publication.generation, Some(3));
        let facts = |entries: Vec<DirEntry>| {
            let mut facts: Vec<_> = entries
                .into_iter()
                .map(|e| (e.name, e.url, e.metadata.size))
                .collect();
            facts.sort();
            facts
        };
        let listed = facts(fs.list(dir_url).await.unwrap());
        assert_eq!(listed.len(), 3, "generation 1 was collected: {listed:?}");
        assert_eq!(facts(publication.listing.unwrap().entries), listed);
    }

    #[tokio::test]
    async fn losing_the_create_only_race_retries_on_the_winner() {
        enable_trained_layout();
        let tmp = tempfile::tempdir().unwrap();
        let fs = local_fs().await;
        let dir_url = tmp.path().to_string_lossy().to_string();
        write_segment(tmp.path(), "a.pax", 0);
        assert_eq!(
            publish_centroid_directory(&fs, &dir_url).await.unwrap(),
            Some(1)
        );
        write_segment(tmp.path(), "b.pax", 7);
        // Two publishers race on the same change: exactly one generation is
        // written for it, and the loser finds nothing left to do.
        let (first, second) = tokio::join!(
            publish_centroid_directory(&fs, &dir_url),
            publish_centroid_directory(&fs, &dir_url)
        );
        let mut written: Vec<u64> = [first.unwrap(), second.unwrap()]
            .into_iter()
            .flatten()
            .collect();
        written.sort();
        assert_eq!(written, [2]);
        let dir = &newest(&fs, &dir_url).await[0].1;
        assert_eq!(dir.covered_segments().count(), 2);
    }

    #[test]
    fn write_gate_defaults_on_with_kill_switch() {
        // Default ON since D8; the gate is a kill-switch.
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::remove_var("PROXIMADB_PAX_WRITE_CENTROID_DIRECTORY") };
        assert!(centroid_directory_write_enabled());
        unsafe { std::env::set_var("PROXIMADB_PAX_WRITE_CENTROID_DIRECTORY", "0") };
        assert!(!centroid_directory_write_enabled());
        // Restore for the shared-process `cargo test --lib` runner.
        unsafe { std::env::remove_var("PROXIMADB_PAX_WRITE_CENTROID_DIRECTORY") };
    }

    /// TD-PAXMETA-1: the flush-publish gate is a default-ON kill switch —
    /// unset (and unrecognized values) publish at flush; the kill-switch set
    /// `0|false|off|no` (case-insensitive, whitespace-tolerant) disables it.
    #[test]
    #[serial_test::serial]
    fn at_flush_gate_defaults_on_with_kill_switch() {
        // SAFETY: #[serial] keeps the gate private to this test in the
        // shared `cargo test --lib` process; restored at the end.
        unsafe { std::env::remove_var("PROXIMADB_PAX_WRITE_DIRECTORY_AT_FLUSH") };
        assert!(directory_at_flush_write_enabled(), "default ON");
        for on in ["1", "true", "on", "yes", "bogus"] {
            unsafe { std::env::set_var("PROXIMADB_PAX_WRITE_DIRECTORY_AT_FLUSH", on) };
            assert!(directory_at_flush_write_enabled(), "{on} keeps it on");
        }
        for off in ["0", "false", "off", "no", " OFF "] {
            unsafe { std::env::set_var("PROXIMADB_PAX_WRITE_DIRECTORY_AT_FLUSH", off) };
            assert!(!directory_at_flush_write_enabled(), "{off} kills it");
        }
        unsafe { std::env::remove_var("PROXIMADB_PAX_WRITE_DIRECTORY_AT_FLUSH") };
    }

    /// A filesystem whose LIST never completes (a hung object-store call).
    #[derive(Debug)]
    struct StallingListFs {
        inner: Arc<LocalFileSystem>,
    }

    proximadb_storage_filesystem_types::forward_filesystem_impl! {
        impl FileSystem for StallingListFs => inner;
        forward [
            as_any, filesystem_type, supports_mmap, write,
            supports_bounded_local_file_write, write_local_file, write_if_absent, append,
            supports_append, supports_conditional_replace, delete, exists, metadata,
            create_dir, create_dir_all, copy, move_file, sync, sync_file, sync_data, open_file,
        ];
        {
            async fn read(&self, path: &str) -> proximadb_storage_filesystem_types::FsResult<Vec<u8>> {
                self.inner.read(path).await
            }

            async fn read_range(
                &self,
                path: &str,
                offset: u64,
                length: u64,
            ) -> proximadb_storage_filesystem_types::FsResult<Vec<u8>> {
                self.inner.read_range(path, offset, length).await
            }

            async fn list(
                &self,
                _path: &str,
            ) -> proximadb_storage_filesystem_types::FsResult<Vec<DirEntry>> {
                std::future::pending().await
            }
        }
    }

    /// TD-PAXMETA-1 review M1: the flush-time publish is bounded — a publish
    /// whose object-store call hangs returns `None` at the bound instead of
    /// stalling the flush. Mutation check: replacing the `timeout` in
    /// `publish_centroid_directory_bounded` with a plain await makes the
    /// outer guard below fire (the test fails instead of hanging forever).
    #[tokio::test]
    async fn a_hung_flush_publish_returns_at_the_bound() {
        let tmp = tempfile::tempdir().unwrap();
        let fs = StallingListFs {
            inner: Arc::new(local_fs().await),
        };
        let dir = tmp.path().to_str().unwrap().to_string();
        let bound = std::time::Duration::from_millis(50);
        let started = std::time::Instant::now();
        let outcome = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            publish_centroid_directory_bounded(&fs, &dir, bound),
        )
        .await
        .expect("the bounded publish must return well before the 10 s guard");
        assert!(outcome.is_none(), "a hung publish reports the timeout");
        assert!(
            started.elapsed() < std::time::Duration::from_secs(5),
            "returned at the bound, not after the hang: {:?}",
            started.elapsed()
        );
        // Positive control: the same (non-stalling) backend under the default
        // bound completes — the `None` above is the stall, not the wrapper.
        let healthy = local_fs().await;
        let outcome = publish_centroid_directory_bounded(
            &healthy,
            &dir,
            std::time::Duration::from_millis(DEFAULT_DIRECTORY_AT_FLUSH_TIMEOUT_MS),
        )
        .await;
        assert!(
            outcome.is_some(),
            "a healthy publish finishes inside the bound"
        );
    }

    /// The bound's env knob: positive milliseconds; everything else keeps the
    /// default (the bound itself cannot be switched off).
    #[test]
    #[serial_test::serial]
    fn at_flush_timeout_knob_parses_positive_millis() {
        const KNOB: &str = "PROXIMADB_PAX_WRITE_DIRECTORY_AT_FLUSH_TIMEOUT_MS";
        let default = std::time::Duration::from_millis(DEFAULT_DIRECTORY_AT_FLUSH_TIMEOUT_MS);
        // SAFETY: #[serial]; restored at the end.
        unsafe { std::env::remove_var(KNOB) };
        assert_eq!(directory_at_flush_timeout(), default);
        unsafe { std::env::set_var(KNOB, "250") };
        assert_eq!(
            directory_at_flush_timeout(),
            std::time::Duration::from_millis(250)
        );
        for keep in ["0", "off", "typo", ""] {
            unsafe { std::env::set_var(KNOB, keep) };
            assert_eq!(directory_at_flush_timeout(), default, "{keep:?}");
        }
        unsafe { std::env::remove_var(KNOB) };
    }

    fn range_reads_of(counters: &proximadb_storage_filesystem_types::counting::GetCounters) -> u64 {
        counters
            .range_reads
            .load(std::sync::atomic::Ordering::Relaxed) as u64
    }

    /// #2581 review MED-1: a carried keyless entry that can never be keyed
    /// (a legacy non-coalesced object long enough to cost a header read) is
    /// tried once per process, not on every publish: the first keyed publish
    /// pays its header read, the next pays none, and neither writes a
    /// generation.
    #[tokio::test]
    async fn an_unkeyable_legacy_entry_is_tried_once_per_process() {
        enable_trained_layout();
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("legacy.pax"), vec![7u8; 4096]).unwrap();
        let fs = local_fs().await;
        let dir_url = tmp.path().to_string_lossy().to_string();
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("PROXIMADB_PAX_WRITE_DIRECTORY_DECODE_KEYS", "0") };
        assert_eq!(
            publish_centroid_directory(&fs, &dir_url).await.unwrap(),
            Some(1)
        );
        let base = &newest(&fs, &dir_url).await[0].1;
        let legacy = base.segments.iter().find(|s| s.name == "legacy.pax");
        assert!(
            legacy.is_some_and(|s| !s.is_covered() && s.decode_key.is_none()),
            "the legacy object is stamped uncovered and keyless"
        );

        unsafe { std::env::set_var("PROXIMADB_PAX_WRITE_DIRECTORY_DECODE_KEYS", "1") };
        let counters =
            Arc::new(proximadb_storage_filesystem_types::counting::GetCounters::default());
        let counting = proximadb_storage_filesystem_types::counting::CountingFileSystem::new(
            Arc::new(local_fs().await),
            counters.clone(),
        );
        assert_eq!(
            publish_centroid_directory(&counting, &dir_url)
                .await
                .unwrap(),
            None,
            "an attempt that gains no key writes no generation"
        );
        let first = range_reads_of(&counters);
        assert!(first >= 1, "the first attempt reads its header");
        assert_eq!(
            publish_centroid_directory(&counting, &dir_url)
                .await
                .unwrap(),
            None
        );
        assert_eq!(
            range_reads_of(&counters) - first,
            0,
            "a known-unkeyable object is not re-read"
        );
    }

    /// Fails the first `fail` ranged reads of `target` past offset 0 (the
    /// key's footer read, not the header probe): a transient object-store
    /// blip during a key attempt.
    #[derive(Debug)]
    struct FlakyFooterFs {
        inner: Arc<LocalFileSystem>,
        target: String,
        fail: std::sync::atomic::AtomicUsize,
    }

    proximadb_storage_filesystem_types::forward_filesystem_impl! {
        impl FileSystem for FlakyFooterFs => inner;
        forward [
            as_any, filesystem_type, supports_mmap, write,
            supports_bounded_local_file_write, write_local_file, write_if_absent, append,
            supports_append, supports_conditional_replace, delete, exists, metadata,
            create_dir, create_dir_all, copy, move_file, sync, sync_file, sync_data, open_file,
        ];
        {
            async fn read(&self, path: &str) -> proximadb_storage_filesystem_types::FsResult<Vec<u8>> {
                self.inner.read(path).await
            }

            async fn read_range(
                &self,
                path: &str,
                offset: u64,
                length: u64,
            ) -> proximadb_storage_filesystem_types::FsResult<Vec<u8>> {
                use std::sync::atomic::Ordering;
                if offset > 0
                    && path.ends_with(&self.target)
                    && self
                        .fail
                        .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
                        .is_ok()
                {
                    return Err(FilesystemError::Io(std::io::Error::other(
                        "injected transient footer read error",
                    )));
                }
                self.inner.read_range(path, offset, length).await
            }

            async fn list(
                &self,
                path: &str,
            ) -> proximadb_storage_filesystem_types::FsResult<Vec<DirEntry>> {
                self.inner.list(path).await
            }
        }
    }

    /// #2581 review MED-A: a READ error during a fresh segment's key attempt
    /// is transient — the segment is published keyless but NOT recorded as
    /// unkeyable, so the next publish attaches its key.
    #[tokio::test]
    async fn a_transient_key_read_error_is_retried_by_the_next_publish() {
        enable_trained_layout();
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("PROXIMADB_PAX_WRITE_DIRECTORY_DECODE_KEYS", "1") };
        let tmp = tempfile::tempdir().unwrap();
        crate::storage::engines::sst::segment_format::write_pax_segment(
            &tmp.path().join("l0.pax"),
            &records(0, 300),
            "col",
            1,
            VectorQuant::RaBitQ,
            None,
            None,
        )
        .expect("write untrained segment");
        let dir_url = tmp.path().to_string_lossy().to_string();
        let fs = FlakyFooterFs {
            inner: Arc::new(local_fs().await),
            target: "/l0.pax".into(),
            fail: std::sync::atomic::AtomicUsize::new(1),
        };
        assert_eq!(
            publish_centroid_directory(&fs, &dir_url).await.unwrap(),
            Some(1)
        );
        let first = &newest(&fs, &dir_url).await[0].1;
        assert!(
            first.segments[0].decode_key.is_none(),
            "the footer read failed: published keyless"
        );
        assert_eq!(
            publish_centroid_directory(&fs, &dir_url).await.unwrap(),
            Some(2),
            "a transient failure is retried, not remembered as unkeyable"
        );
        let second = &newest(&fs, &dir_url).await[0].1;
        assert!(second.segments[0].decode_key.is_some(), "key attached");
    }

    /// Every ranged read of an object whose name starts with `bad` fails (a
    /// persistent transient-class error: an Archive-tier blob, a 403);
    /// counts the failed reads.
    #[derive(Debug)]
    struct AlwaysFailingFs {
        inner: Arc<LocalFileSystem>,
        failed: std::sync::atomic::AtomicU64,
    }

    proximadb_storage_filesystem_types::forward_filesystem_impl! {
        impl FileSystem for AlwaysFailingFs => inner;
        forward [
            as_any, filesystem_type, supports_mmap, write,
            supports_bounded_local_file_write, write_local_file, write_if_absent, append,
            supports_append, supports_conditional_replace, delete, exists, metadata,
            create_dir, create_dir_all, copy, move_file, sync, sync_file, sync_data, open_file,
        ];
        {
            async fn read(&self, path: &str) -> proximadb_storage_filesystem_types::FsResult<Vec<u8>> {
                self.inner.read(path).await
            }

            async fn read_range(
                &self,
                path: &str,
                offset: u64,
                length: u64,
            ) -> proximadb_storage_filesystem_types::FsResult<Vec<u8>> {
                if path.rsplit('/').next().is_some_and(|n| n.starts_with("bad")) {
                    self.failed.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    return Err(FilesystemError::Io(std::io::Error::other(
                        "injected persistent read error",
                    )));
                }
                self.inner.read_range(path, offset, length).await
            }

            async fn list(
                &self,
                path: &str,
            ) -> proximadb_storage_filesystem_types::FsResult<Vec<DirEntry>> {
                self.inner.list(path).await
            }
        }
    }

    /// #2581 review round 3: more than a window of keyless entries that fail
    /// TRANSIENTLY on every attempt, ahead (in name order) of one keyable
    /// entry. Never-tried entries fill the window before retries, so the
    /// keyable entry gets its key by the second publish; and failing entries
    /// back off instead of being re-read on every publish.
    #[tokio::test]
    async fn persistently_failing_entries_neither_starve_the_window_nor_reread_every_publish() {
        enable_trained_layout();
        let tmp = tempfile::tempdir().unwrap();
        let bad = MAX_KEY_UPGRADES_PER_PUBLISH + 1;
        let write = |name: &str, seed: usize| {
            crate::storage::engines::sst::segment_format::write_pax_segment(
                &tmp.path().join(name),
                &records(seed, 50),
                "col",
                1,
                VectorQuant::RaBitQ,
                None,
                None,
            )
            .expect("write untrained segment");
        };
        for i in 0..bad {
            write(&format!("bad{i:02}.pax"), i);
        }
        write("good.pax", 99);
        let local = Arc::new(local_fs().await);
        let dir_url = tmp.path().to_string_lossy().to_string();
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("PROXIMADB_PAX_WRITE_DIRECTORY_DECODE_KEYS", "0") };
        assert_eq!(
            publish_centroid_directory(local.as_ref(), &dir_url)
                .await
                .unwrap(),
            Some(1)
        );
        unsafe { std::env::set_var("PROXIMADB_PAX_WRITE_DIRECTORY_DECODE_KEYS", "1") };
        let fs = AlwaysFailingFs {
            inner: local.clone(),
            failed: std::sync::atomic::AtomicU64::new(0),
        };
        let failed = || fs.failed.load(std::sync::atomic::Ordering::SeqCst);
        let mut failed_per_publish = Vec::new();
        let mut good_keyed_at = None;
        for publish in 1..=3 {
            let before = failed();
            publish_centroid_directory(&fs, &dir_url).await.unwrap();
            failed_per_publish.push(failed() - before);
            let dir = &newest(&fs, &dir_url).await[0].1;
            let good = dir.segments.iter().find(|s| s.name == "good.pax").unwrap();
            if good.decode_key.is_some() && good_keyed_at.is_none() {
                good_keyed_at = Some(publish);
            }
        }
        assert!(
            good_keyed_at.is_some_and(|p| p <= 2),
            "the keyable entry is not starved: keyed at {good_keyed_at:?}"
        );
        // Publish 1: a full window of never-tried failing entries. Publish 2:
        // the last never-tried failing entry + good + due retries. Publish 3:
        // entries that failed twice wait, so far fewer reads than a window.
        assert_eq!(failed_per_publish[0], MAX_KEY_UPGRADES_PER_PUBLISH as u64);
        assert!(
            failed_per_publish[2] < failed_per_publish[0],
            "failing entries back off instead of costing a window every publish: \
             {failed_per_publish:?}"
        );
    }

    /// #2581 review LOW-C: with more keyless unkeyable entries than
    /// MAX_KEY_UPGRADES_PER_PUBLISH, each publish attempts exactly one
    /// window and the next publish the next one — nothing starves, and once
    /// every entry is known unkeyable a publish reads nothing.
    #[tokio::test]
    async fn keyless_retries_advance_in_capped_windows() {
        enable_trained_layout();
        let tmp = tempfile::tempdir().unwrap();
        let total = MAX_KEY_UPGRADES_PER_PUBLISH + 4;
        for i in 0..total {
            std::fs::write(
                tmp.path().join(format!("legacy{i:02}.pax")),
                vec![7u8; 4096],
            )
            .unwrap();
        }
        let fs = local_fs().await;
        let dir_url = tmp.path().to_string_lossy().to_string();
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("PROXIMADB_PAX_WRITE_DIRECTORY_DECODE_KEYS", "0") };
        assert_eq!(
            publish_centroid_directory(&fs, &dir_url).await.unwrap(),
            Some(1)
        );
        unsafe { std::env::set_var("PROXIMADB_PAX_WRITE_DIRECTORY_DECODE_KEYS", "1") };
        let counters =
            Arc::new(proximadb_storage_filesystem_types::counting::GetCounters::default());
        let counting = proximadb_storage_filesystem_types::counting::CountingFileSystem::new(
            Arc::new(local_fs().await),
            counters.clone(),
        );
        let mut attempted = Vec::new();
        for _ in 0..3 {
            let before = range_reads_of(&counters);
            assert_eq!(
                publish_centroid_directory(&counting, &dir_url)
                    .await
                    .unwrap(),
                None
            );
            attempted.push(range_reads_of(&counters) - before);
        }
        assert_eq!(
            attempted,
            vec![MAX_KEY_UPGRADES_PER_PUBLISH as u64, 4, 0],
            "one header read per attempted entry: a capped window, then the rest, then none"
        );
    }

    /// #2581 review LOW-2: a keyless COVERED entry records no ETag, so its
    /// carried cells cannot be shown to describe the listed object (a
    /// same-size in-place rewrite keeps the size stamp). Such an entry is
    /// reloaded whole (cells + key), never given a fresh-ETag key on the
    /// carried cells. Stale coverage is planted directly: a keyless base
    /// generation whose cells no longer match the object.
    #[tokio::test]
    async fn a_keyless_covered_entry_is_reloaded_not_keyed_onto_carried_cells() {
        enable_trained_layout();
        let tmp = tempfile::tempdir().unwrap();
        write_segment(tmp.path(), "a.pax", 0);
        let fs = local_fs().await;
        let dir_url = tmp.path().to_string_lossy().to_string();
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("PROXIMADB_PAX_WRITE_DIRECTORY_DECODE_KEYS", "0") };
        assert_eq!(
            publish_centroid_directory(&fs, &dir_url).await.unwrap(),
            Some(1)
        );
        let truth = newest(&fs, &dir_url).await.remove(0).1;
        let mut stale = truth.clone();
        stale.generation = 2;
        stale.cells[0].centroid[0] += 1.0;
        fs.write_if_absent(
            &format!("{dir_url}/{}", object_name(2)),
            &stale.to_bytes().unwrap(),
            None,
        )
        .await
        .unwrap();
        assert_eq!(newest(&fs, &dir_url).await[0].0, 2, "stale base planted");

        unsafe { std::env::set_var("PROXIMADB_PAX_WRITE_DIRECTORY_DECODE_KEYS", "1") };
        assert_eq!(
            publish_centroid_directory(&fs, &dir_url).await.unwrap(),
            Some(3),
            "the keyless covered entry is reloaded"
        );
        let dir = newest(&fs, &dir_url).await.remove(0).1;
        assert!(dir.segments[0].decode_key.is_some(), "reloaded with a key");
        assert_eq!(dir.cells, truth.cells, "cells describe the live object");
        assert_eq!(dir.models, truth.models);
    }

    /// Post-#2535 review M1: a keyless base (written with the key gate off,
    /// as a pre-key directory or a transient key-read failure leaves it) is
    /// upgraded by the next publish once keys are written, though no segment
    /// changed; an entry that still cannot be keyed does not force a new
    /// generation. Negative control: with the gate off the keyless base is
    /// carried with zero segment reads.
    #[tokio::test]
    async fn a_keyless_base_entry_is_upgraded_to_a_keyed_one() {
        enable_trained_layout();
        let tmp = tempfile::tempdir().unwrap();
        write_segment(tmp.path(), "a.pax", 0);
        crate::storage::engines::sst::segment_format::write_pax_segment(
            &tmp.path().join("l0.pax"),
            &records(3, 300),
            "col",
            1,
            VectorQuant::RaBitQ,
            None,
            None,
        )
        .expect("write untrained segment");
        std::fs::write(tmp.path().join("garbage.pax"), b"not a segment").unwrap();
        let fs = local_fs().await;
        let dir_url = tmp.path().to_string_lossy().to_string();
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("PROXIMADB_PAX_WRITE_DIRECTORY_DECODE_KEYS", "0") };
        assert_eq!(
            publish_centroid_directory(&fs, &dir_url).await.unwrap(),
            Some(1)
        );
        let keyless = &newest(&fs, &dir_url).await[0].1;
        assert!(keyless.segments.iter().all(|s| s.decode_key.is_none()));

        // Negative control: gate still off ⇒ nothing to upgrade, no reads.
        let counters =
            Arc::new(proximadb_storage_filesystem_types::counting::GetCounters::default());
        let counting = proximadb_storage_filesystem_types::counting::CountingFileSystem::new(
            Arc::new(local_fs().await),
            counters.clone(),
        );
        assert_eq!(
            publish_centroid_directory(&counting, &dir_url)
                .await
                .unwrap(),
            None
        );
        assert_eq!(
            counters
                .range_reads
                .load(std::sync::atomic::Ordering::Relaxed),
            0,
            "gate off: keyless entries are carried without segment reads"
        );

        // Gate on: the unchanged live set is republished with keys attached.
        unsafe { std::env::set_var("PROXIMADB_PAX_WRITE_DIRECTORY_DECODE_KEYS", "1") };
        assert_eq!(
            publish_centroid_directory(&fs, &dir_url).await.unwrap(),
            Some(2),
            "keyless entries are retried, not carried keyless forever"
        );
        let keyed = &newest(&fs, &dir_url).await[0].1;
        let a = keyed.segments.iter().find(|s| s.name == "a.pax").unwrap();
        assert!(a.is_covered(), "coverage is carried, not dropped");
        assert!(a.decode_key.is_some(), "covered entry gained its key");
        let l0 = keyed.segments.iter().find(|s| s.name == "l0.pax").unwrap();
        assert!(l0.decode_key.is_some(), "untrained entry gained its key");
        let garbage = keyed
            .segments
            .iter()
            .find(|s| s.name == "garbage.pax")
            .unwrap();
        assert!(
            garbage.decode_key.is_none(),
            "unkeyable entry stays keyless"
        );

        // Only the unkeyable entry is left keyless: it is retried, but no new
        // generation is written for it.
        assert_eq!(
            publish_centroid_directory(&fs, &dir_url).await.unwrap(),
            None
        );
    }

    /// TD-PAXMETA-1 (ADR-098 D2): an untrained (flush-layout) coalesced
    /// segment is published UNCOVERED but WITH its zero-encoded decode key,
    /// whose footer facts equal the segment's own; a non-coalesced object
    /// stays keyless. A second publish finds nothing changed.
    #[tokio::test]
    async fn untrained_coalesced_segments_carry_zero_encoded_keys() {
        enable_trained_layout();
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("PROXIMADB_PAX_WRITE_DIRECTORY_DECODE_KEYS", "1") };
        let tmp = tempfile::tempdir().unwrap();
        // Flush-style L0: coalesced RaBitQ (the default write layout), no A0
        // trained — the exact shape the flush path publishes.
        crate::storage::engines::sst::segment_format::write_pax_segment(
            &tmp.path().join("l0.pax"),
            &records(0, 300),
            "col",
            1,
            VectorQuant::RaBitQ,
            None,
            None,
        )
        .expect("write untrained segment");
        std::fs::write(tmp.path().join("garbage.pax"), b"not a segment").unwrap();
        let fs = local_fs().await;
        let dir_url = tmp.path().to_string_lossy().to_string();

        // Review L1: the untrained segment costs exactly 2 ranged reads (header
        // prefix once, footer) — the prefix the A0 probe read is reused, not
        // fetched again (was 3). The garbage object is shorter than a prefix
        // and costs none.
        let counters =
            Arc::new(proximadb_storage_filesystem_types::counting::GetCounters::default());
        let counting = proximadb_storage_filesystem_types::counting::CountingFileSystem::new(
            Arc::new(local_fs().await),
            counters.clone(),
        );
        assert_eq!(
            publish_centroid_directory(&counting, &dir_url)
                .await
                .unwrap(),
            Some(1)
        );
        assert_eq!(
            counters
                .range_reads
                .load(std::sync::atomic::Ordering::Relaxed),
            2,
            "untrained segment: prefix + footer, the prefix read once"
        );
        let dir = &newest(&fs, &dir_url).await[0].1;
        let l0 = dir
            .segments
            .iter()
            .find(|s| s.name == "l0.pax")
            .expect("untrained segment stamped");
        assert!(!l0.is_covered(), "no A0 ⇒ not addressable");
        let key = l0.decode_key.as_ref().expect("untrained decode key");
        assert!(
            key.rabitq_header.is_empty() && key.a0_seed == 0 && key.a0_trained_on == 0,
            "zero-encoded A0 fields"
        );
        // The key's facts equal the segment's own footer.
        let bytes = fs.read(&format!("{dir_url}/l0.pax")).await.unwrap();
        let real = SegmentFooterIndex::locate_in_segment(&bytes)
            .expect("footer locates")
            .expect("coalesced footer present");
        assert_eq!(key.row_count, real.row_count);
        assert_eq!(key.row_count, 300);
        assert_eq!(key.has_f32_tier, real.has_f32_tier);
        assert_eq!(key.embed_quant_tag, real.embed_quant_tag);
        assert_eq!(key.blocks, real.blocks);
        assert_eq!(key.block_stats, real.block_stats);
        // A legacy/garbage object stays uncovered AND keyless.
        let garbage = dir
            .segments
            .iter()
            .find(|s| s.name == "garbage.pax")
            .expect("garbage stamped");
        assert!(!garbage.is_covered() && garbage.decode_key.is_none());

        // Nothing changed: no new generation.
        assert_eq!(
            publish_centroid_directory(&fs, &dir_url).await.unwrap(),
            None
        );
    }
}
