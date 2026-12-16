//! Durable, bounded relational record storage — TD-USUB-1 slice 2a.
//!
//! [`MemtableRecordStorage`](crate::services::MemtableRecordStorage) is a `DashMap`
//! with no flush, evict, spill or compact path, so a long-lived relational table
//! grows the heap for the life of the process (ADR-094 defect **a**). Slice 1 made
//! that growth visible and boundable; this slice makes it *recoverable* by giving
//! the store somewhere to put rows.
//!
//! # What this slice does and does not claim
//!
//! It bounds resident memory **within a process run** — which is the operational
//! failure mode, because the process is OOM-killed long before it is restarted.
//!
//! It does **not** bound the heap *across* restarts, and saying otherwise would be
//! overclaiming: the canonical WAL is still authoritative and replay repopulates
//! the memtable in full. Making the bound survive a restart requires WAL
//! truncation, which is slice 2b and is gated on ADR-094's truncation rule
//! (truncate only below the minimum LSN durably committed in a catalog-referenced
//! segment).
//!
//! Keeping truncation out is what makes this slice **unable to lose data**:
//! recovery is byte-for-byte what it is today, and a segment is a read-side
//! representation of rows the WAL already made durable. If every segment were
//! deleted, the store would still be correct after replay.
//!
//! # Why it is a read-merge, not a spill
//!
//! `DirectWalTableRecordStore::ensure_unique_index_built` builds UNIQUE/PK
//! enforcement by **scanning the partition store**. A store that evicted rows
//! without serving them back would therefore silently stop catching duplicate
//! keys — a correctness regression disguised as a memory optimisation. So reads
//! here are a merge over `memtable ∪ segments`, with:
//!
//! * the **memtable winning** over any segment copy (it is strictly newer), and
//! * a **newer segment winning** over an older one, and
//! * **tombstones suppressing** a segment copy entirely.
//!
//! # Why tombstones exist at all
//!
//! The memtable hard-deletes (`records.remove(oid)`). A segment cannot: it is
//! immutable. So once a row has been flushed, deleting it means recording a
//! tombstone that suppresses it on read — and that tombstone has to survive the
//! Parquet round trip, which is exactly what TD-USUB-11's reserved
//! `__proxima_valid_to_ns` system column exists for. Without it a deleted row
//! would read back live.
//!
//! # Composition
//!
//! Segments are read back through [`read_segment_records`], the canonical
//! mixed-format router — which can decode Parquet only because TD-USUB-5 added
//! the `PAR1` arm and the `RecordReader` seam. Encoding uses the canonical
//! system-column encoder from TD-USUB-11. No decoder or encoder is hand-rolled
//! here.
//!
//! # Default OFF
//!
//! With no flush threshold configured this never writes a segment and behaves
//! exactly like the plain memtable, so enabling nothing changes nothing.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result};
use async_trait::async_trait;
use dashmap::DashMap;
use proximadb_records::{
    ProximaRecord, RecordKey, RecordScan, RecordScanOptions, RecordScanPredicate, RecordScanView,
    RecordStore, RecordStoreResult,
};
use proximadb_storage_common::id_index::BloomFilter;
use proximadb_storage_common::parquet_write_policy::{ParquetLayoutHints, ParquetWritePolicy};
use proximadb_storage_common::proxima_arrow::{
    SYS_COL_OID, column_materializable, infer_proxima_schema,
    proxima_records_to_record_batch_with_residual, records_not_round_tripping,
};
use proximadb_storage_common::proxima_parquet::record_batches_to_parquet_bytes;
use proximadb_storage_common::proxima_schema::ProximaSchema;
use proximadb_storage_filesystem_types::FileSystem;

use crate::storage::engines::sst::segment_format::read_segment_records;

mod chunked_scan;

/// Flush threshold: resident records after which the memtable is written to a
/// segment. Default ON
/// ([`DEFAULT_SPILL_MAX_RESIDENT`](crate::services::storage_format::DEFAULT_SPILL_MAX_RESIDENT));
/// `0` or `off` ⇒ **never flush** (the plain memtable). See
/// [`crate::services::storage_format`].
pub const SPILL_MAX_RESIDENT_ENV: &str = "PROXIMADB_RELATIONAL_SPILL_MAX_RESIDENT";

/// Read the configured flush threshold. `None` ⇒ never flush.
///
/// An unparsable value keeps the default rather than reading as "flush on
/// every write" — a typo must not turn every insert into an object write.
///
/// Read at every partition construction rather than cached in a `OnceLock`: the
/// gate must be observable per store, and a process-lifetime cache is what made
/// the TD-USUB-6 residual-tail benchmark measure the same mode twice.
pub(crate) fn configured_flush_threshold() -> Option<usize> {
    crate::services::storage_format::default_on_gate(
        SPILL_MAX_RESIDENT_ENV,
        crate::services::storage_format::DEFAULT_SPILL_MAX_RESIDENT,
    )
    .map(|n| usize::try_from(n).unwrap_or(usize::MAX))
}

/// Backlog cap, as a multiple of the flush threshold, at which
/// [`SpillRecordStorage::admit_writes`] refuses new writes. Writes trigger a
/// flush at the threshold, so a backlog this far past it means flushes are
/// failing.
///
/// A soft bound: writers admitted together, and one large batch, overshoot
/// it. WAL replay at boot is not admitted at all — it must apply what is
/// durable — so with the object store down a restart holds the WAL's whole
/// unflushed tail resident.
const BACKLOG_FACTOR: usize = 4;

/// How long after a failed flush the post-write path waits before trying
/// again. With the object store down, every write retrying — and waiting out —
/// a doomed flush would turn one outage into a stall of every writer.
const FLUSH_RETRY_BACKOFF: std::time::Duration = std::time::Duration::from_secs(1);

/// A write refused before it was made durable: the partition's backlog is at
/// its cap and its flushes are failing. Nothing was written; retryable.
/// pgwire reports it as SQLSTATE 53000.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct SpillBacklogFull(pub String);

/// The spill's counters, registered once per process.
struct SpillMetrics {
    /// Rows a flush held back because they did not read back identically
    /// through the segment encoding. Expected to stay 0; anything else is a
    /// codec defect.
    rows_held: prometheus::IntCounter,
    /// Threshold flushes that failed. The rows and tombstones they carried
    /// stay resident and the WAL is retained until a flush succeeds.
    flush_failures: prometheus::IntCounter,
    /// Writes refused before they were made durable because a partition's
    /// backlog reached its cap with flushes failing.
    writes_refused: prometheus::IntCounter,
}

fn spill_metrics() -> &'static SpillMetrics {
    static METRICS: std::sync::OnceLock<SpillMetrics> = std::sync::OnceLock::new();
    METRICS.get_or_init(|| {
        let counter = |name: &str, help: &str| {
            prometheus::register_int_counter!(name, help).unwrap_or_else(|_| {
                prometheus::IntCounter::new(format!("{name}_fallback"), "fallback")
                    .unwrap_or_else(|_| unreachable!("valid counter metric descriptor"))
            })
        };
        SpillMetrics {
            rows_held: counter(
                "proximadb_spill_rows_held_total",
                "Spill rows held resident because they did not round-trip through the segment encoding",
            ),
            flush_failures: counter(
                "proximadb_spill_flush_failures_total",
                "Spill threshold flushes that failed (their rows stay resident; the WAL is retained)",
            ),
            writes_refused: counter(
                "proximadb_spill_writes_refused_total",
                "Writes refused because a spill partition's backlog reached its cap",
            ),
        }
    })
}

/// One resident row: the value, the write that produced it, and that write's
/// WAL LSN, stored together so a single map insert replaces all three.
///
/// **Why the generation (TD-USUB-15).** `flush` snapshots the memtable, PUTs
/// the snapshot, then evicts what it wrote. `upsert_record` does not take
/// `flush_guard`, so a newer value for a snapshotted oid can land during the
/// PUT. Evicting by KEY then discarded that newer value: reads fell back to the
/// flushed copy, and with nothing resident `min_unflushed_lsn` answered "no
/// constraint" — under WAL truncation, a permanent, silent loss. Eviction is
/// therefore `remove_if(generation == snapshotted generation)`: only the value
/// this flush made durable is evicted, atomically per key. A generation, not
/// `updated_at_ns` or record equality: the caller supplies timestamps (two
/// writes can share one), and `ProximaRecord` equality is neither cheap nor a
/// statement about which write it was.
///
/// **Why the LSN lives here (it used to be a separate `oid → LSN` map).** Two
/// maps cannot be updated as one step, and each ordering of the two inserts
/// left a window: a flush evicting between them either dropped the new write's
/// LSN (untracked, fail closed until the next flush) or kept an LSN for a row
/// that was no longer resident (pinning truncation forever, since no later
/// flush would iterate it). Bundled, the snapshot, the eviction and the LSN
/// association are one per-key operation.
///
/// The LSN is kept off `ProximaRecord` so the central record type is untouched
/// and the LSN never has to survive the Parquet round trip: once a row is in a
/// segment it is durable there and stops constraining truncation, which is
/// exactly when its `Resident` is evicted. `None` means the write came through
/// plain `upsert_record` with no prior LSN for the oid, which is why
/// `min_unflushed_lsn` refuses to answer while any resident row is untracked.
#[derive(Debug, Clone)]
struct Resident {
    record: ProximaRecord,
    generation: u64,
    lsn: Option<u64>,
}

/// The table's current catalog schema, asked for at each flush (so an
/// `ALTER TABLE` is picked up by the next segment). `None` when the store does
/// not know it yet — a partition created by WAL replay before any write.
#[derive(Clone)]
pub struct SpillSchemaSource(Arc<dyn Fn() -> Option<ProximaSchema> + Send + Sync>);

impl SpillSchemaSource {
    pub fn new(source: impl Fn() -> Option<ProximaSchema> + Send + Sync + 'static) -> Self {
        Self(Arc::new(source))
    }
}

impl std::fmt::Debug for SpillSchemaSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SpillSchemaSource")
    }
}

/// What a point probe needs to rule a segment out without reading it: the oid
/// range (a flush writes its rows oid-sorted) and a Bloom filter over every oid
/// the segment holds, its persisted tombstones included (TD-USUB-21).
///
/// Without it, a probe for an oid in no segment — every INSERT's existence
/// check — read and decoded every segment of the partition, so a bulk load
/// decoded about `n²/2` rows. With it, such a probe reads nothing (bar a ~1 %
/// false positive per segment). About 1.2 bytes per row, held per segment.
struct SegmentKeyFilter {
    /// `None` for a segment with no rows: it holds no oid.
    range: Option<(String, String)>,
    bloom: BloomFilter,
}

/// The range only: the Bloom bits are ~79 KB per segment.
impl std::fmt::Debug for SegmentKeyFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SegmentKeyFilter")
            .field("range", &self.range)
            .finish_non_exhaustive()
    }
}

impl SegmentKeyFilter {
    const FALSE_POSITIVE_RATE: f64 = 0.01;

    fn from_oids<'a>(oids: impl Iterator<Item = &'a str> + Clone) -> Self {
        let count = oids.clone().count();
        // `max(1)`: a zero-capacity filter has no bits to index.
        let mut bloom = BloomFilter::new(count.max(1), Self::FALSE_POSITIVE_RATE);
        let mut range: Option<(&str, &str)> = None;
        for oid in oids {
            bloom.insert(oid);
            range = Some(match range {
                None => (oid, oid),
                Some((lo, hi)) => (lo.min(oid), hi.max(oid)),
            });
        }
        Self {
            range: range.map(|(lo, hi)| (lo.to_string(), hi.to_string())),
            bloom,
        }
    }

    /// `false` only when the segment certainly holds no row for `oid`.
    fn may_contain(&self, oid: &str) -> bool {
        self.range
            .as_ref()
            .is_some_and(|(lo, hi)| lo.as_str() <= oid && oid <= hi.as_str())
            && self.bloom.contains(oid)
    }
}

/// A relational record store that keeps recent rows resident and flushes older
/// ones to durable Parquet segments, serving reads as a merge over both.
#[derive(Debug)]
pub struct SpillRecordStorage {
    /// Resident rows. Always strictly newer than any segment copy.
    memtable: DashMap<String, Resident>,
    /// Oids deleted after having been flushed, each with the LSN of the WAL
    /// entry that deleted it (`None`: applied through plain `delete_record`,
    /// untracked). Suppresses the segment copy on read; cleared for an oid that
    /// is re-inserted, and once a flush persists it.
    tombstones: DashMap<String, Option<u64>>,
    /// Source of [`Resident::generation`]: bumped by every write to the
    /// memtable, so two writes of one oid never share a generation.
    next_generation: AtomicU64,
    /// Flushed segment paths, oldest first. Later entries shadow earlier ones.
    segments: parking_lot::RwLock<Vec<String>>,
    /// Per-segment probe filters, keyed by path (TD-USUB-21). Inserted by
    /// `flush` before it publishes the path, built on first probe for a
    /// discovered segment, cleared with the segments by a purge. A path absent
    /// here is never assumed empty: the filter is built from the segment itself.
    /// About 1.2 bytes per flushed row, held for as long as the segment is.
    key_filters: DashMap<String, Arc<SegmentKeyFilter>>,
    /// Serializes `flush` against any other structural mutation of the
    /// segment set — today `delete_record` and `purge_durable_objects`.
    ///
    /// **Why a lock held across object I/O (TD-USUB-13).** `flush` publishes in
    /// three steps that were not atomic: snapshot the memtable, write the
    /// object, then push the path to `segments`. `delete_record` decides whether
    /// to record a tombstone from `!segments.is_empty()`. A delete landing
    /// between the snapshot and the push therefore saw an empty segment list on
    /// a partition's first flush, recorded **no tombstone**, and reported
    /// success — while flush went on to write that row into the segment from its
    /// pre-delete snapshot. The row came back live, with no WAL truncation
    /// involved (mandate #16a).
    ///
    /// `tokio::sync::Mutex`, not `parking_lot`: the critical section spans an
    /// `await` on the object write, and a blocking mutex held across an await
    /// stalls the whole runtime thread.
    ///
    /// **Not the cheapest possible fix, chosen deliberately.** TD-USUB-13 lists
    /// a finer-grained alternative (publish the in-flight oid set under a short
    /// lock, release before the I/O, and have `delete_record` consult it). That
    /// avoids holding anything across the write, but it admits a tombstone for a
    /// row whose flush then *fails* — and a spurious tombstone now pins WAL
    /// truncation forever, because `min_unflushed_lsn` fails closed on any
    /// tombstone. Serializing is obviously correct and introduces no such state;
    /// the spill path has no production caller yet, so the contention it costs is
    /// currently zero and should be *measured* before trading correctness
    /// obviousness for it (mandate #6).
    flush_guard: tokio::sync::Mutex<()>,
    /// Set by `purge_durable_objects` (under `flush_guard`), cleared by the next
    /// write to this partition. While set, `flush` writes nothing (TD-USUB-22).
    ///
    /// A DROP purges a partition and then removes it from the store's map, but
    /// a caller that took its handle earlier — the truncator's lag flush, which
    /// holds handles across awaits — can still call `flush` after the purge,
    /// and would write the dropped table's resident rows back into the prefix
    /// the purge just emptied, where a re-created table or the next restart
    /// adopts them. A dropped partition gets no further writes, so the flag
    /// stays set and such a flush is a no-op. A LIVE partition whose prefix a
    /// purge reconciled keeps its resident rows (still retained in the WAL) and
    /// flushes normally again after its next write.
    purged_since_write: std::sync::atomic::AtomicBool,
    /// Count of segment writes whose outcome this store never learned, each of
    /// which may have left an ORPHAN: a durable, canonically-named object that is
    /// not in `segments`.
    ///
    /// Two ways to get one, and the second is why this is not a "write failed"
    /// flag. `write_if_absent` can return `Err` *after* the object landed (a
    /// retried PUT, a timeout) — but the flush future can also be **dropped**
    /// mid-PUT (a cancelled request task, a `timeout` wrapper, an aborted
    /// `JoinHandle`), and then no error is ever returned and no code after the
    /// `await` runs. A flag set on the error path cannot see that case at all.
    ///
    /// So the counter is raised BEFORE the PUT is issued and lowered only on the
    /// success path: a cancellation leaves it raised by construction.
    ///
    /// A counter rather than a bool, because a bool cannot be cleared correctly.
    /// Clearing on success would discard the suspicion raised by an EARLIER
    /// cancelled or failed write — a later successful flush does not reconcile a
    /// previous orphan. `saturating_add`/`saturating_sub` via `try_update`, not
    /// `fetch_add`: atomics bypass `overflow-checks`, and a wrap from `MAX` to 0
    /// would silently clear the refusal.
    ///
    /// Why that is unsafe for truncation, and why nothing else catches it:
    /// `delete_record` only records a tombstone when `segments` is non-empty,
    /// and `ensure_discovered` is a `OnceCell` that never re-lists once it has
    /// succeeded. So after a failed first flush, a DELETE of a row the orphan
    /// holds records NO tombstone, the memtable removal reports success, and
    /// `min_unflushed_lsn` answers "no constraint". Under slice 2b that discards
    /// the DELETE's WAL entry; on restart discovery finds the orphan — a
    /// perfectly parseable name — holding the row LIVE, and the deleted row
    /// resurrects permanently.
    ///
    /// Today this is self-correcting only because nothing truncates. So the flag
    /// makes `min_unflushed_lsn` refuse (mandate #1) rather than leave slice 2b
    /// resting on that. It is never zeroed except by `purge_durable_objects`,
    /// which deletes the whole prefix: re-listing cannot clear it, because the
    /// `OnceCell` will not re-run. Conservative with no cost on the live path —
    /// it blocks only truncation, never reads or writes. See TD-USUB-18.
    unresolved_segment_writes: AtomicU64,
    /// Resident-row count after which a write triggers a flush. `None` ⇒ never.
    flush_threshold: Option<usize>,
    filesystem: Arc<dyn FileSystem>,
    /// Directory under which this partition's segments are written. Callers build
    /// it with `DrPathBuilder`; this store never constructs a raw path itself.
    base_path: String,
    /// Monotonic segment counter, **resumed from durable state** by
    /// [`Self::ensure_discovered`] before the first flush.
    ///
    /// Resumption is what keeps names fresh across instances that share a
    /// `base_path` **sequentially** — a process restart, or a
    /// `drop_partition_state` eviction whose next access rebuilds the partition
    /// after the old store is gone. A store that started this counter at 0
    /// regardless would re-issue a live segment's name.
    ///
    /// It does NOT make names fresh across instances that are **concurrently
    /// live**, and that case is reachable: `drop_partition_state` only removes
    /// the map entry, so a caller still holding the old `Arc` keeps writing
    /// while the next access builds a second store over the same prefix.
    /// Discovery runs once per store, so both can resume to the same number and
    /// both issue it. There the guarantee is `write_if_absent`, which fails the
    /// loser's flush rather than letting it destroy a segment — a lost write
    /// surfaced as an error, not silent corruption (mandate #1). The removed
    /// per-instance UUID nonce was collision-free in that case; this is a
    /// deliberate trade of concurrent-writer tolerance for a segment set whose
    /// ORDER is recoverable from a listing, which the nonce made impossible and
    /// on which all three read paths depend. Single-writer-per-partition is the
    /// design (one store per `(tenant, collection)` per process, one process per
    /// WAL), so the traded-away case is already outside it.
    ///
    /// This replaces the per-instance UUID nonce that previously bought the same
    /// freshness: a nonce makes names unique but leaves them **unordered**,
    /// because a lexicographic sort of `spill-{uuid}-{seq}` sorts on the random
    /// nonce. All three read paths depend on segment order (newest wins), so a
    /// nonce-named set cannot be recovered from a listing — only its membership
    /// can. A resumed, zero-padded counter delivers freshness *and* order, which
    /// is why `src/graph/cold_segment_store.rs` — the precedent TD-USUB-1
    /// names — uses one.
    next_segment: AtomicU64,
    /// Guards [`Self::ensure_discovered`] so the listing runs at most once per
    /// store, and so concurrent first-touches cannot both populate `segments`.
    discovered: tokio::sync::OnceCell<()>,
    /// When the last threshold flush failed; cleared by the next that succeeds.
    /// Spaces retries out by [`FLUSH_RETRY_BACKOFF`].
    flush_failed_at: parking_lot::Mutex<Option<std::time::Instant>>,
    /// Set while a threshold flush runs: one at a time, so writers past the
    /// threshold skip it instead of queueing on `flush_guard` behind a slow,
    /// failing one, each to run its own.
    threshold_flush_running: std::sync::atomic::AtomicBool,
    /// Tenant this partition belongs to, used to stamp a SYNTHESISED tombstone
    /// record at flush time.
    ///
    /// `None` is the default because EVERY construction site in this module is a
    /// test that never persists a tombstone — the single production site is
    /// `record_store.rs`'s `new_spilling` factory, which always supplies one — so
    /// widening the constructor signature would be churn without safety.
    ///
    /// Stated as a SHAPE, without a count, on purpose. This one number was
    /// wrong four times running — "32", then "38", then "43 of 44", then "all
    /// but one" — each correct only until the next round added a test, and the
    /// last two were written by corrections that announced the earlier ones. A
    /// number in a doc comment is read as fact and ages silently. "Every site
    /// here is a test; the production site is `new_spilling`" cannot.
    ///
    /// `with_tenant` normalises `""` to `None`, so there is ONE unusable shape
    /// rather than two — `ProximaRecord::matches_tenant` treats an empty
    /// `tenant_id` as matching ANY tenant, which is worse than no stamp.
    ///
    /// What happens when it is `None`: `flush` persists the resident rows but
    /// NOT the tombstones, leaving them in `tombstones` so `min_unflushed_lsn`
    /// keeps refusing. It does not fail the flush — that would propagate through
    /// `upsert_record`'s `?` and abort WAL replay (see `flush`).
    ///
    /// The one deliberate `Some("")` is [`Self::untenanted`]: the partition
    /// that holds untenanted rows (`tenant_key(None)`, the normal key on a
    /// single-tenant server). Its live rows already carry `""`, so a
    /// `""`-stamped tombstone adds no exposure the rows did not already have —
    /// and suppression works by oid plus `is_dead`, not by tenant. Without it
    /// that partition could never persist a delete, so the factory had to hand
    /// it an unbounded memtable and single-tenant servers got no heap bound.
    /// `with_tenant("")` still normalises to `None`: an accidental empty tenant
    /// stays the refusing shape; only the explicit opt-in is not.
    tenant_id: Option<String>,
    /// The warehouse Parquet layout every segment is written with (ADR-097 S3):
    /// row-group cap, page index, declared sort, Bloom filters — the same policy
    /// MATERIALIZE uses, so a Layer A segment is a spec-layout lakehouse file
    /// rather than an Arrow-default blob. Read from the environment at
    /// construction; see [`Self::with_write_policy`].
    write_policy: ParquetWritePolicy,
    /// Where the catalog schema comes from; see [`Self::encode_schema`].
    schema_source: Option<SpillSchemaSource>,
}

impl SpillRecordStorage {
    // There is deliberately no `new(filesystem, base_path)` convenience
    // constructor. It existed, had zero callers anywhere in the tree, and
    // produced precisely the store `new_spilling`'s factory refuses to build: an
    // env-configured threshold with `tenant_id: None`, which cannot persist a
    // tombstone and so accumulates them while `min_unflushed_lsn` refuses. A
    // public, untested, unused constructor for the one shape production treats
    // as unconstructible is a foot-gun, not a convenience. Use
    // `with_flush_threshold(..).with_tenant(..)`; production goes through
    // `new_spilling`, which reads `configured_flush_threshold()` itself.

    /// Create a store with an explicit flush threshold — used by tests and by
    /// callers that configure the bound directly rather than through the
    /// environment.
    pub fn with_flush_threshold(
        filesystem: Arc<dyn FileSystem>,
        base_path: impl Into<String>,
        flush_threshold: Option<usize>,
    ) -> Self {
        Self {
            memtable: DashMap::new(),
            tombstones: DashMap::new(),
            next_generation: AtomicU64::new(0),
            segments: parking_lot::RwLock::new(Vec::new()),
            key_filters: DashMap::new(),
            flush_guard: tokio::sync::Mutex::new(()),
            unresolved_segment_writes: AtomicU64::new(0),
            purged_since_write: std::sync::atomic::AtomicBool::new(false),
            flush_threshold,
            filesystem,
            base_path: base_path.into(),
            next_segment: AtomicU64::new(0),
            discovered: tokio::sync::OnceCell::new(),
            flush_failed_at: parking_lot::Mutex::new(None),
            threshold_flush_running: std::sync::atomic::AtomicBool::new(false),
            tenant_id: None,
            write_policy: ParquetWritePolicy::from_env(),
            schema_source: None,
        }
    }

    /// Encode segments with the table's catalog schema (see
    /// [`Self::encode_schema`]).
    pub fn with_schema_source(mut self, source: SpillSchemaSource) -> Self {
        self.schema_source = Some(source);
        self
    }

    /// The schema a segment is encoded with: the catalog schema when known —
    /// its declared types (DECIMAL, TIMESTAMP, …) are ones inference cannot
    /// produce — with every prop the catalog lacks appended as inferred, so a
    /// column the catalog does not (yet) list is still written. Without a
    /// catalog schema, inference alone.
    ///
    /// Catalog columns whose type has no Arrow materialization (`Uuid`,
    /// `Jsonb`, `Symbol`, …) are DROPPED here rather than passed through:
    /// `build_column` errors on them unconditionally, and that error would
    /// brick the flush — the memtable would never shrink and every
    /// subsequent write to the partition would fail (the exact "worse than
    /// having no heap bound" shape). Props on a dropped column are carried
    /// by the segment's residual column instead (see `flush`). Props on a
    /// *deleted* catalog column are re-added by the inferred loop under an
    /// inferred type; the residual keeps them exact either way.
    fn encode_schema(&self, records: &[ProximaRecord]) -> ProximaSchema {
        let inferred = infer_proxima_schema(records);
        let Some(mut schema) = self.schema_source.as_ref().and_then(|source| (source.0)()) else {
            return inferred;
        };
        schema
            .columns
            .retain(|c| !c.is_deleted && column_materializable(&c.data_type));
        for column in inferred.columns {
            if !schema.columns.iter().any(|c| c.name == column.name) {
                schema.columns.push(column);
            }
        }
        // Every segment column is nullable, whatever the catalog declares: a
        // segment also carries the synthesised tombstones, which have no props,
        // so a NOT NULL column (a primary key) would fail the whole batch — and
        // with it the DELETE or INSERT whose write triggered the flush. A live
        // row's value still round-trips (the flush verifies it), and a scan
        // serves rows under the catalog schema, not the segment's.
        for column in &mut schema.columns {
            column.nullable = true;
        }
        schema
    }

    /// Override the Parquet layout policy (tests, A/B measurement).
    pub fn with_write_policy(mut self, write_policy: ParquetWritePolicy) -> Self {
        self.write_policy = write_policy;
        self
    }

    /// Attach the tenant this partition belongs to, so a tombstone-only flush
    /// can stamp the synthesised record. Required before a tombstone can be
    /// persisted; see the `tenant_id` field.
    pub fn with_tenant(mut self, tenant_id: impl Into<String>) -> Self {
        // Normalise `""` to `None` rather than storing it as "set". The
        // production factory derives the tenant from `tenant_key` / the WAL
        // entry's `tenant_id`, both `unwrap_or_default()` — so `""` is a real
        // input here, and `matches_tenant` treats an empty `tenant_id` as
        // matching ANY tenant. Keeping the two unusable shapes as one value
        // means every consumer has one case to handle, not two.
        self.tenant_id = Some(tenant_id.into()).filter(|t| !t.is_empty());
        self
    }

    /// Mark this store as the UNTENANTED partition: tombstones are persisted
    /// stamped `""`, like the partition's own rows. See the `tenant_id` field
    /// for why this is safe for exactly that partition and nowhere else.
    pub fn untenanted(mut self) -> Self {
        self.tenant_id = Some(String::new());
        self
    }

    /// Resident (unflushed) row count. This is the number the heap bound applies
    /// to — NOT the logical row count of the table.
    pub fn resident_len(&self) -> usize {
        self.memtable.len()
    }

    /// Number of durable segments this store knows about.
    ///
    /// Sync, so it cannot itself discover: before any path that calls
    /// `ensure_discovered` has run, this reports only what THIS instance
    /// flushed, not what the prefix holds. Callers that need the durable count
    /// should touch a read path first.
    pub fn segment_count(&self) -> usize {
        self.segments.read().len()
    }

    /// The configured flush threshold, if any.
    pub fn flush_threshold(&self) -> Option<usize> {
        self.flush_threshold
    }

    /// Candidate segment objects for this partition, as paths under this
    /// store's own prefix.
    ///
    /// These are CANDIDATES, not a verified set: a listing can propose an object
    /// that is not ours (see below), and the guarantee is about where a returned
    /// path can point, not about whether something lives there.
    ///
    /// The one place that interprets a listing, shared by discovery and purge so
    /// the rule lives once (mandate #12).
    ///
    /// # Why a listing cannot simply be trusted
    ///
    /// Only the local backend — and HDFS, whose `LISTSTATUS` is also
    /// directory-scoped, though the factory never constructs it — lists a
    /// *directory* (`read_dir`, non-recursive). A directory-scoped backend is
    /// the safe case; the hazard below is the prefix-scoped ones.
    /// The object stores list by key prefix and **recursively**, and GCS passes
    /// the prefix through raw with no trailing delimiter
    /// (`ListObjectsRequest { prefix }`). So a partition at `…/order` would also
    /// see `…/orders/…` — a different table's objects, whose basenames parse as
    /// perfectly good segment names.
    ///
    /// # The two properties that make this safe
    ///
    /// **1. Correctness comes from canonical reconstruction, not from the
    /// listing.** A returned path is always under `{base_path}/`, and for a
    /// parseable name it is exactly `{base_path}/{spill_segment_name(seq)}`,
    /// rebuilt from the sequence rather than from the listing. (The legacy arm
    /// is the one exception: a name with no sequence has only its basename to
    /// identify it, so that is re-rooted under our prefix instead. `entry.name`
    /// is a bare basename on every backend, so it cannot contain a `/` and
    /// cannot escape the prefix — the *where* guarantee holds for both arms,
    /// which is what the rest of this argument needs.) So
    /// a candidate that is not in fact ours cannot name another table's object:
    /// it names a path under OUR prefix, which either holds our segment or holds
    /// nothing. Reading it then fails loudly with not-found; purge deletes only
    /// paths under our own prefix and tolerates absence. The failure mode is an
    /// error, never a wrong answer (mandate #1), and that is what round 1's
    /// `entry.url`-deleting purge got wrong: it deleted the *listing's* path.
    ///
    /// **2. Availability comes from scoping the listing.** `list` is called with
    /// a trailing delimiter, which is what keeps GCS's raw prefix from matching a
    /// sibling table. Without it, a sibling's segment at a sequence we lack
    /// becomes a canonical path that does not exist, and every read of this
    /// partition fails — correct, but useless. The delimiter is a no-op
    /// elsewhere, though for a reason worth stating precisely: `ObjPath::from`
    /// splits on `/` and drops empty segments (`Path::from("a/b/") == "a/b"`),
    /// so our delimiter is DISCARDED before it reaches S3/Azure — those two are
    /// scoped because `object_store` re-appends a delimiter itself when listing
    /// a prefix. That is upstream behaviour this repo does not pin, so if it
    /// ever changed, S3/Azure would acquire the sibling-prefix availability
    /// problem and no test here would catch it (the local-backend double cannot
    /// model it). GCS keeps our delimiter verbatim, which is the backend this
    /// call is for. `read_dir` ignores it.
    ///
    /// Note what is deliberately NOT done: membership is not decided by
    /// comparing the listing's location against `base_path`. Those two strings
    /// come from different places — `base_path` is whatever the caller passed,
    /// `DirEntry::url` is reconstructed by the backend — and they disagree in
    /// real configurations (a bare-relative `base_path`, the shape
    /// `DrPathBuilder` emits, against a `root_dir`-anchored local filesystem;
    /// S3/Azure percent-encoding characters `DrPathBuilder::validate_id` permits
    /// in an identifier). A mismatch would have skipped **our own** segments,
    /// which is silent loss.
    ///
    /// Nor is membership probed with `exists`, which is unreliable in BOTH
    /// directions. False negative: every backend collapses a transport failure
    /// into `Ok(false)` (`aws_s3`/`azure_blob`/`gcs_store` are
    /// `Ok(head(..).is_ok())`, and `std::path::Path::exists` is false on
    /// `EACCES`/`EIO` too), so one throttled HEAD would read as "not ours" — and
    /// because discovery is a `OnceCell`, that answer would stick for the
    /// store's lifetime. False positive: `UnifiedCachingFilesystem::exists`
    /// returns `Ok(true)` on any metadata-cache hit, and `put_negative` inserts
    /// an ordinary entry, so a path confirmed ABSENT reads back as PRESENT for
    /// the next 60s. An oracle that errs both ways cannot decide membership.
    async fn list_partition_objects(&self) -> Result<Vec<PartitionObject>> {
        let prefix = self.base_path.trim_end_matches('/').to_string();
        // Trailing delimiter: see property 2 above.
        let entries = match self.filesystem.list(&format!("{prefix}/")).await {
            Ok(entries) => entries,
            // A partition that never flushed has no prefix at all: the common
            // case, not an error. BOTH `is_absent` arms are needed — the local
            // backend reports a missing directory as `Io(ErrorKind::NotFound)`
            // from `read_dir`, not the typed `NotFound` variant.
            Err(err) if is_absent(&err) => return Ok(Vec::new()),
            Err(err) => {
                return Err(anyhow::anyhow!(
                    "spill: list segment prefix '{prefix}' failed: {err}"
                ));
            }
        };

        let mut objects: Vec<PartitionObject> = Vec::new();
        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        for entry in entries {
            if entry.metadata.is_directory {
                continue;
            }
            // Basename only. A recursive listing reports whole keys, and `name`
            // is already `key.rsplit('/').next()` on the object stores.
            let name = entry.name.rsplit('/').next().unwrap_or(&entry.name);
            if !is_spill_segment(name) {
                // A wrapper filesystem that rewrites names on write but not on
                // `list` would otherwise make every segment invisible here.
                // Silent loss plus a permanently failing flush — refuse instead.
                if is_mangled_spill_segment(name) {
                    return Err(anyhow::anyhow!(
                        "spill: segment '{name}' under '{prefix}' carries an extra extension, so \
                         a filesystem wrapper is rewriting object names without un-mangling \
                         `list` (see TD-ENCFS-1); refusing to serve this partition rather than \
                         report it empty"
                    ));
                }
                continue;
            }
            let seq = parse_spill_seq(name);
            let path = match seq {
                Some(seq) => format!("{prefix}/{}", spill_segment_name(seq)),
                // A legacy name carries no sequence to rebuild from, so its
                // basename is the only locator. Still re-rooted under OUR
                // prefix, so the guarantee above holds; only purge consumes it.
                None => format!("{prefix}/{name}"),
            };
            // A paginated listing can repeat a key, and two candidates can map
            // to one canonical path.
            //
            // This is a COST guard, not a correctness one, and mutation testing
            // is what established the difference: removing it changes no
            // observable behaviour, because `ensure_discovered` independently
            // refuses a path already in `segments` and purge tolerates a
            // second delete of the same object as absent. What it buys is
            // avoiding the duplicate work before those backstops see it.
            if !seen.insert(path.clone()) {
                continue;
            }
            objects.push(PartitionObject { path, seq });
        }
        Ok(objects)
    }

    /// Populate `segments` from durable state and resume `next_segment` past it,
    /// so a store built over a prefix an earlier instance wrote serves that
    /// instance's rows instead of ignoring them — and never reuses a name.
    ///
    /// Runs at most once per store, lazily. It must precede the FIRST path whose
    /// answer depends on the segment list, not merely the first read:
    /// `delete_record` decides whether to record a tombstone from
    /// `!segments.is_empty()`, so a delete that ran before discovery would skip
    /// the tombstone and a later discovery would then expose the flushed copy —
    /// a resurrection. Hence the call at the head of every such path.
    ///
    /// **Order comes from the names, not from a durable list.** Each name
    /// carries its sequence, and discovery sorts on the parsed value. That is
    /// deliberate: a segment written but not yet recorded anywhere is still
    /// found, and still ordered correctly. A design that took order from a
    /// catalog-side list instead would make the window between "object landed"
    /// and "list updated" a silent-data-loss window once the WAL is truncated
    /// (slice 2b).
    ///
    /// Scope: this recovers segments under a prefix the caller already knows.
    /// It does NOT let recovery *find* that prefix — WAL replay carries no
    /// namespace, so the prefix itself still has to come from the catalog. See
    /// `DirectTableRecordWriter::new_spilling` and TD-USUB-1.
    ///
    /// **Never call this while holding `flush_guard`**: it acquires the guard
    /// itself, so a caller that already held it would wait on the `OnceCell`
    /// while the initializer waits on the guard — a permanent hang. Every caller
    /// is correct today (`flush` and `delete_record` discover *before* taking
    /// it; `purge_durable_objects` never discovers), and after the first success
    /// the cell short-circuits without touching the guard, so the window is the
    /// first call only. `tokio::sync::Mutex` exposes no ownership query, so
    /// neither a `debug_assert` nor a type-state can enforce this — hence prose.
    ///
    /// Why the guard is taken at all: `purge_durable_objects` CLEARS `segments`
    /// under it, so a discovery whose listing ran before a concurrent purge
    /// would otherwise publish paths the purge had already deleted. It is NOT
    /// needed against `flush` — `flush` is the only other writer of `segments`
    /// and it discovers first, so the list is provably empty inside the
    /// initializer. An earlier version of this comment gave the flush race as
    /// the reason, which was wrong.
    async fn ensure_discovered(&self) -> Result<()> {
        self.discovered
            .get_or_try_init(|| async {
                // Exclusive with `purge_durable_objects`, which CLEARS
                // `segments` under this same guard. Without it a discovery whose
                // listing ran before a concurrent purge could publish paths the
                // purge has already deleted, after the purge emptied the list.
                //
                // NOT needed against `flush`: `flush` is the only writer of
                // `segments` and it discovers first, so `segments` is provably
                // empty whenever this closure runs. An earlier version of this
                // comment claimed the flush race as the reason, which was wrong
                // — the guard is load-bearing, for purge.
                let _exclusive = self.flush_guard.lock().await;
                // Complete an interrupted DROP before adopting anything under
                // the prefix (TD-USUB-1 item i). Runs before the listing and
                // before any flush of this store, so a recreated table's first
                // segment cannot be written while a marker still names that
                // path — which is what makes deleting the recorded paths safe
                // now that segment names are resumed counters, not nonces.
                self.drain_purge_obligation().await?;
                let objects = self.list_partition_objects().await?;

                let mut found: Vec<(u64, String)> = Vec::with_capacity(objects.len());
                for object in objects {
                    // Segment-shaped but unparseable: FAIL, do not skip
                    // (mandate #1). Skipping would drop a durable segment out of
                    // the merge silently — rows held only in that segment would
                    // read as absent, and a DELETE of such a row would record no
                    // tombstone. Without a sequence this store cannot establish
                    // the order its read paths require, so it refuses to serve
                    // rather than serve a subset. `purge_durable_objects` still
                    // reclaims the object, so a DROP is the way out.
                    let Some(seq) = object.seq else {
                        return Err(anyhow::anyhow!(
                            "spill: segment '{}' has an unrecognized name; refusing to serve \
                             this partition from a segment set whose order cannot be \
                             established",
                            object.path
                        ));
                    };
                    found.push((seq, object.path));
                }

                found.sort_by_key(|(seq, _)| *seq);
                // `checked_add`, not `seq + 1`: the sequence comes from a
                // FILENAME, so `spill-ffffffffffffffff.parquet` — a corrupt or
                // hostile object under the prefix — would otherwise overflow.
                // That panics in debug (mandate #4) and WRAPS in release, and a
                // wrap resumes at 0, straight onto live segment names (mandate
                // #1). Exhaustion is an explicit refusal instead.
                let resume = match found.last() {
                    Some((seq, _)) => match seq.checked_add(1) {
                        Some(next) => next,
                        None => {
                            return Err(anyhow::anyhow!(
                                "spill: segment sequence space exhausted under '{}' (highest \
                                 segment is {seq}); refusing to serve rather than reuse a live \
                                 segment name",
                                self.base_path.trim_end_matches('/')
                            ));
                        }
                    },
                    None => 0,
                };

                {
                    let mut segments = self.segments.write();
                    for (_, path) in found {
                        // Defense-in-depth, not a guard against an observed
                        // case: `flush` is the only other writer of `segments`
                        // and it discovers first, so this list is provably empty
                        // here. Kept because a duplicate entry would silently
                        // double the reads a segment costs, at the price of one
                        // short linear scan run once per store.
                        if !segments.contains(&path) {
                            segments.push(path);
                        }
                    }
                }
                // `fetch_max`, not `store`: defense-in-depth, so a counter that
                // somehow already advanced past `resume` is never rewound onto a
                // name it already used.
                self.next_segment.fetch_max(resume, Ordering::SeqCst);
                Ok(())
            })
            .await
            .map(|_| ())
    }

    /// Write every resident row to a fresh durable segment and clear the
    /// memtable. A no-op only when nothing is resident AND no tombstone is pending.
    ///
    /// Tombstones are PERSISTED by this flush as synthesised records, and the
    /// snapshotted ones are cleared from memory only after the write commits.
    /// (They used to be retained indefinitely because nothing made them durable
    /// — which is what blocked WAL truncation.) A tombstone still suppresses
    /// copies in *older* segments; the suppression now comes from the persisted
    /// record in the newest segment rather than from the in-memory set.
    pub async fn flush(&self) -> Result<Option<String>> {
        // BEFORE the guard: `ensure_discovered` takes it. Also before the
        // `fetch_add` below, which is what makes this flush's name fresh with
        // respect to an earlier instance's segments.
        self.ensure_discovered().await?;
        // Held for the WHOLE publish — snapshot, write, push, evict — so no
        // delete can observe the pre-push segment list for a row this flush is
        // about to make durable (TD-USUB-13). See `flush_guard`.
        let _publish = self.flush_guard.lock().await;
        // Purged and not written since: possibly a dropped partition's stale
        // handle, so write nothing (see `purged_since_write`).
        if self.purged_since_write.load(Ordering::SeqCst) {
            return Ok(None);
        }
        // The RESIDENT rows, kept separate from what gets written. These are the
        // only rows this flush may evict from the memtable afterwards.
        //
        // Each carries the generation it was snapshotted at, which is what the
        // post-commit eviction compares against (TD-USUB-15).
        let residents: Vec<Resident> = self
            .memtable
            .iter()
            .map(|entry| entry.value().clone())
            .collect();

        // Snapshot the tombstones to PERSIST in this segment, alongside the
        // resident rows. Snapshotting matters for the same reason the record
        // snapshot does: a delete arriving mid-flush must not be cleared by this
        // flush, because its tombstone is not in the object this flush publishes
        // (TD-USUB-13's shape).
        let tombstoned: Vec<String> = self
            .tombstones
            .iter()
            .map(|oid| oid.key().clone())
            .collect();

        // Whether this flush may persist those tombstones.
        //
        // No `filter(!is_empty)` here: `tenant_id` is private, `with_tenant`
        // normalises an accidental `""` to `None`, and the only `Some("")` is
        // the explicit `untenanted()` opt-in, which must persist. The reasons —
        // `ProximaRecord::matches_tenant` treats an EMPTY `tenant_id` as
        // matching ANY tenant, which is harmless only for the partition whose
        // rows are themselves untenanted — live on the `tenant_id` field
        // (mandate #12).
        //
        // An unusable tenant must NOT fail the flush. The production factory
        // derives the tenant from `tenant_key`/the WAL entry, both of which are
        // `unwrap_or_default()` — i.e. `""` for an untenanted partition — so
        // refusing the whole flush would propagate through `upsert_record`'s `?`
        // and make EVERY subsequent write to that partition fail, defeat the
        // heap bound this store exists to enforce, and abort `replay_wal_entries`
        // into a restart crash loop. Refusing the *tombstone* is correct;
        // refusing the *flush* converts a correctness guard into an outage.
        //
        // Dropping them from this flush's snapshot is what keeps it safe: they
        // stay in `self.tombstones`, so `min_unflushed_lsn` keeps the WAL from
        // the earliest of their delete LSNs (or refuses, for an untracked one) —
        // the entry that reconstructs each delete is retained — while the
        // resident rows still become durable.
        // ONE binding, deliberately: the write below and the post-commit clear
        // must not be able to drift apart. Before this they were two separate
        // conditions (`tenant.is_none()` cleared the local list; `tenant.is_some()`
        // gated the write) that happened to be complementary, coupled only by a
        // prose comment. Deriving both from this single value makes "cleared from
        // memory" and "written to the object" the same set by construction.
        let tombstone_tenant: Option<String> = self.tenant_id.clone();
        let tombstoned: Vec<String> = if tombstone_tenant.is_some() {
            tombstoned
        } else {
            if !tombstoned.is_empty() {
                tracing::warn!(
                    tombstones = tombstoned.len(),
                    path = %self.base_path.trim_end_matches('/'),
                    "spill: not persisting tombstone(s) — the store has no non-empty tenant, \
                     and an unattributed record must not enter a tenant-scoped segment. They \
                     stay in memory, so `min_unflushed_lsn` keeps retaining the WAL from \
                     their deletes. Construct the store with `with_tenant`."
                );
            }
            Vec::new()
        };

        // An oid that is BOTH resident and tombstoned is AMBIGUOUS, and this
        // flush must not resolve it — in either direction.
        //
        // How it arises (TD-USUB-16): `upsert_record` does `tombstones.remove`
        // then `memtable.insert` WITHOUT the guard, so a fully-guarded
        // `delete_record` can run in parallel between those two statements. Both
        // calls return Ok to their clients, and the store is left holding a live
        // row and a tombstone for one oid.
        //
        // Why neither side may win. The authoritative order is the WAL's LSN
        // order — and a tombstone's LSN can be `None` (a plain `delete_record`)
        // and a resident row's too, so this store cannot always tell which
        // operation came later. An earlier
        // draft picked the tombstone, reasoning that `get_record` consults
        // `tombstones` first so "absent" is already the answer being served. That
        // was wrong, and the way it was wrong is worth keeping: the post-commit
        // eviction loop iterates `residents`, so suppressing the live row from
        // the object while still evicting it DESTROYED an acknowledged INSERT —
        // and dropping its LSN association removed the very `tracked <
        // resident` signal that was failing closed for it, so slice 2b would then
        // discard the WAL entry too. A committed row in no segment, no memtable
        // and no WAL.
        //
        // So the oid is simply not flushed: no row written, nothing evicted,
        // nothing cleared. It stays in memory, where the tombstone keeps
        // `min_unflushed_lsn` retaining its delete's WAL entry, or refusing when
        // that is untracked (mandate #1). This also removes
        // TD-USUB-16's inconsistency at the source: no segment ever holds a live
        // and a dead row for one oid.
        //
        // The exits, all three of them: an `upsert_record` of that same oid
        // (which clears the tombstone), `delete_record`'s already-suppressed
        // branch (which removes a resident copy that is itself dead), and
        // `purge_durable_objects` on DROP. Plus replay, which applies the WAL in
        // LSN order and is the only thing that can decide the ORDER rather than
        // just clear the state.
        //
        // Until one of those happens the partition cannot compute a truncation
        // point at all — fail-closed with no bound and no metric, which is
        // TD-USUB-19. The durable fix is to carry the LSN with the tombstone so
        // the order becomes knowable; then this block resolves the race instead
        // of refusing it.
        let resident_oids: std::collections::HashSet<&str> =
            residents.iter().map(|r| r.record.oid.as_str()).collect();
        let ambiguous: std::collections::HashSet<String> = tombstoned
            .iter()
            .filter(|oid| resident_oids.contains(oid.as_str()))
            .cloned()
            .collect();
        if !ambiguous.is_empty() {
            tracing::warn!(
                oids = ambiguous.len(),
                path = %self.base_path.trim_end_matches('/'),
                "spill: not flushing oid(s) that are both resident and tombstoned — a concurrent \
                 upsert and delete left an order this store cannot resolve. They stay in memory, \
                 holding back WAL truncation, until a later write or WAL replay resolves them. \
                 See TD-USUB-16."
            );
        }

        // What this flush actually handles: everything except the ambiguous oids.
        // `evicting` is also exactly the set the post-commit loop may evict, so
        // "evicted" implies "written" by construction.
        let evicting: Vec<Resident> = residents
            .iter()
            .filter(|r| !ambiguous.contains(&r.record.oid))
            .cloned()
            .collect();

        // Every value the typed columns cannot reproduce exactly — a nested
        // object, an integer in a float column, a second embedding, a value of
        // a type with no Arrow column — goes into the segment's residual column
        // (TD-USUB-6's rule), so every row is writable. What is still checked
        // is the codec itself: each row is encoded and decoded, and one that
        // does not come back identical is HELD — not written, not evicted, its
        // LSN still pinning the WAL entry that rebuilds it — and counted, since
        // that is a defect to fix, not a data shape to live with.
        let candidates: Vec<ProximaRecord> = evicting.iter().map(|r| r.record.clone()).collect();
        let schema = self.encode_schema(&candidates);
        let lossy: std::collections::HashSet<usize> =
            records_not_round_tripping(&candidates, &schema)
                .context("spill: verify the segment encoding round-trips")?
                .into_iter()
                .collect();
        let (evicting, held): (Vec<(usize, Resident)>, Vec<(usize, Resident)>) = evicting
            .into_iter()
            .enumerate()
            .partition(|(i, _)| !lossy.contains(i));
        let evicting: Vec<Resident> = evicting.into_iter().map(|(_, r)| r).collect();
        if let Some((_, example)) = held.first() {
            spill_metrics().rows_held.inc_by(held.len() as u64);
            tracing::error!(
                rows = held.len(),
                example_oid = %example.record.oid,
                path = %self.base_path.trim_end_matches('/'),
                "spill: holding row(s) resident — they do not read back identically \
                 through the segment encoding (a codec defect). They keep \
                 `min_unflushed_lsn` pinned."
            );
        }
        let persisting: Vec<&String> = tombstoned
            .iter()
            .filter(|oid| !ambiguous.contains(*oid))
            .collect();

        // A partition holding ONLY tombstones must still write: that is the
        // whole point of persisting them. Before this, an empty memtable
        // returned early and a durable delete could never become durable.
        //
        // Keyed off what will actually be WRITTEN, not off the raw snapshots: a
        // flush whose every oid is ambiguous has nothing to publish, and must not
        // emit an empty object or burn a segment name.
        if evicting.is_empty() && persisting.is_empty() {
            return Ok(None);
        }

        // What goes into the segment: `evicting` (the resident rows this flush
        // may make durable) plus one synthesised record per `persisting`
        // tombstone. Both already exclude the ambiguous oids — see the ambiguity
        // block above, which is where the reasoning lives.
        //
        // `written` MUST stay a separate list from `evicting`, which is the
        // subtle part. The post-commit loop evicts `memtable[oid]` for
        // everything IT iterates, and that is only correct for rows that came
        // from the memtable. If the synthesised tombstones were appended to the
        // eviction list, then an `upsert` landing after the snapshot — which
        // clears the tombstone and inserts the row, and does NOT take
        // `flush_guard` — would have its fresh row evicted by this flush. That
        // loses a live row.
        //
        // Do NOT reintroduce a rule that picks a winner between a resident row
        // and its own tombstone. An earlier version of this comment said the
        // tombstone wins and that the resident row "is still evicted (it is in
        // `residents`)"; that combination destroyed an acknowledged INSERT and
        // flipped truncation fail-open. The ambiguity block above explains why
        // this store cannot resolve that race at all.
        let mut written: Vec<ProximaRecord> = evicting.iter().map(|r| r.record.clone()).collect();

        // `persisting` is empty whenever the tenant is unusable, because
        // `tombstoned` is — both derive from the one binding above.
        if let Some(tenant_id) = tombstone_tenant.as_deref() {
            // A SYNTHESISED record, because `tombstones` holds oids only — the
            // live copy this suppresses may exist solely in an older segment, so
            // there is no record to copy. `valid_to_ns = Some(0)` is the
            // canonical tombstone marker that `is_dead` reads; TD-USUB-11 is the
            // precedent for not assuming a synthesised record round-trips, hence
            // the round-trip test.
            // `ProximaRecord::tombstone`, NOT a hand-rolled literal, per
            // mandate #12 — the primitive already existed.
            //
            // Be precise about what that buys, because an earlier version of
            // this comment overclaimed: in the PERSISTED record it currently
            // buys nothing. `tombstone()` differs from
            // `{oid, tenant_id, valid_to_ns: Some(0), ..Default::default()}`
            // only in `origin`, `method` and the two timestamps — and `origin`/
            // `method` are not in `SYSTEM_COLUMNS`, so the round-trip drops them
            // (TD-USUB-17), while `Default` already stamps both timestamps with
            // `now_ns`. The two artefacts are therefore identical on disk.
            //
            // It is still the right call: the in-memory value is correct, so the
            // day the writer learns to carry `origin`/`method` this record
            // becomes `is_tombstone_at` with no edit here — which is what slice
            // 2c's compaction needs, since a record that is dead but not
            // recognisably a tombstone is exactly what survives a compaction
            // meant to drop it.
            let now = now_ns();
            written.reserve(persisting.len());
            for &oid in &persisting {
                written.push(ProximaRecord {
                    tenant_id: tenant_id.to_string(),
                    ..ProximaRecord::tombstone(oid.clone(), now)
                });
            }
        }

        // Parquet is self-describing, so the segment carries its own schema and
        // read-back needs no catalog lookup. `with_system_columns` is what keeps
        // identity and `valid_to_ns` intact (TD-USUB-11).
        // `written`, not `residents`: the segment carries the synthesised
        // tombstones too, under the `schema` chosen above. A propless tombstone
        // mixed with full rows is fine — its columns are simply null.
        //
        // Ordered by oid: a flush writes ONE row per oid (residents are a map;
        // a tombstone is persisted only for an oid with no resident row — the
        // ambiguity block), so the order carries no meaning and sorting loses
        // nothing. It makes the oid column's row-group and page min/max exact,
        // which the declared sort below tells every reader.
        written.sort_unstable_by(|a, b| a.oid.cmp(&b.oid));
        let key_filter = SegmentKeyFilter::from_oids(written.iter().map(|r| r.oid.as_str()));
        let batch = proxima_records_to_record_batch_with_residual(&written, &schema)
            .context("spill: encode resident records and tombstones to Arrow")?;
        // Stamp Iceberg top-level `PARQUET:field_id` metadata on every column
        // (1..=N for user columns, `SYSTEM_FIELD_ID_BASE + idx` for hidden
        // `__proxima_*` system columns) so spill Parquet segments carry
        // Iceberg-compatible field IDs while keeping system columns out of the
        // user column ID space.
        let file_schema =
            proximadb_storage_common::parquet_multipart::iceberg_field_id_schema(&batch.schema());
        let batch = batch
            .with_schema(file_schema.clone())
            .context("spill: attach Iceberg field ids to Arrow batch")?;
        let writer_properties = self.write_policy.writer_properties(
            &batch,
            &ParquetLayoutHints {
                sort_columns: vec![SYS_COL_OID.to_string()],
            },
        );
        // The file schema MUST be the stamped batch schema, not `schema`: it
        // carries both the reserved system columns and the Iceberg field IDs,
        // and writing under the bare user schema would silently drop them —
        // which is exactly the identity/tombstone loss this store depends on
        // not happening.
        let bytes = record_batches_to_parquet_bytes(&[batch], file_schema, Some(writer_properties))
            .context("spill: encode Arrow batch to parquet bytes")?;

        // `next_segment` was resumed past every durable segment by
        // `ensure_discovered` at the top of this method, so this number is fresh
        // with respect to objects an earlier instance wrote at the same path —
        // not merely fresh within this process. See the `next_segment` field.
        let seq = self.next_segment.fetch_add(1, Ordering::SeqCst);
        let path = format!(
            "{}/{}",
            self.base_path.trim_end_matches('/'),
            spill_segment_name(seq)
        );

        // `create_dirs`: a local-filesystem backend creates the parent only when
        // asked (`local.rs` gates it on this flag), and a partition's base path
        // is fresh by construction — nothing has created
        // `…/{tenant}/{collection}/` before the first flush. Object-store
        // backends ignore it: keys are flat (ADR-036).
        //
        // Not caught until this store was wired behind the partition factory:
        // its own tests hand it a `tempdir()` that already exists, so they
        // exercised the flush MECHANISM while never exercising the path a real
        // caller supplies.
        //
        // `write_if_absent`, NOT `write` with `overwrite: false`. A segment is
        // immutable and the name above is fresh by construction — so a collision
        // is a bug, and it must fail loudly rather than destroy a durable segment
        // (mandate #1: fail closed, never silently wrong).
        //
        // `FileOptions::overwrite` would NOT deliver that: only the local backend
        // consults it. `aws_s3`/`azure_blob`/`gcs_store` all ignore it in `write`
        // and issue an unconditional PUT, so on exactly the deployments that
        // matter the "fail loudly" guarantee would be absent while the code
        // claimed it. `write_if_absent` is this codebase's designated commit
        // primitive — a real conditional create (`PutMode::Create` on S3,
        // `create_new(true)` locally), whose trait doc requires implementations
        // "must not emulate it with a racy exists-then-write", and whose default
        // impl errors rather than silently downgrading.
        //
        // This CANNOT wedge a retry, so do not "fix" it back to `write`: `seq` is
        // taken by `fetch_add` ABOVE, so a failed flush consumes its number and
        // the next attempt uses a new one. A name is never reused. The cost is
        // that a write which failed *after* the object landed leaves an orphan —
        // inherent to ADR-062 fresh-name discipline, and strictly better than
        // overwriting a live segment.
        let options = crate::storage::persistence::filesystem::FileOptions {
            create_dirs: true,
            overwrite: false,
            ..Default::default()
        };
        // Raised BEFORE the PUT, so a flush future dropped mid-write — a
        // cancelled request task, a `timeout` wrapper, an aborted `JoinHandle` —
        // leaves it raised without any code having to run afterwards. An `Err`
        // return likewise leaves it raised, because the object may have landed
        // anyway. Only the success path below lowers it. See the field doc and
        // TD-USUB-18.
        let _ =
            self.unresolved_segment_writes
                .try_update(Ordering::SeqCst, Ordering::SeqCst, |v| {
                    Some(v.saturating_add(1))
                });
        self.filesystem
            .write_if_absent(&path, &bytes, Some(options))
            .await
            .map_err(|e| anyhow::anyhow!("spill: write segment '{path}' failed: {e}"))?;
        // Resolved: the object is durable AND this store knows its path, which it
        // publishes into `segments` immediately below.
        let _ =
            self.unresolved_segment_writes
                .try_update(Ordering::SeqCst, Ordering::SeqCst, |v| {
                    Some(v.saturating_sub(1))
                });

        // Only drop the resident rows AFTER the segment is durable. A crash
        // before this point simply leaves them resident, and the WAL replays
        // them regardless — the store cannot lose a row either way.
        // The filter first: a probe that sees the path finds it ready.
        self.key_filters.insert(path.clone(), Arc::new(key_filter));
        self.segments.write().push(path.clone());
        // `evicting`, which is `residents` minus the ambiguous oids — so every
        // row this removes from the memtable is in the object that just landed.
        // NOT `written` (which also holds the synthesised tombstones): evicting by
        // that set would remove a row a concurrent `upsert` re-inserted after the
        // snapshot. NOT the raw `residents` either: that evicted ambiguous rows
        // this flush deliberately did not write, destroying an acknowledged
        // INSERT and dropping the `tracked < resident` signal protecting it.
        //
        // And only if the resident value is STILL the one written: an upsert
        // landing during the PUT replaced it with a newer generation, which is
        // in no segment and must stay resident, LSN and all (TD-USUB-15). An
        // evicted row is durable in the segment, so its WAL entry stops
        // constraining truncation — that is what makes `min_unflushed_lsn`
        // advance.
        for resident in &evicting {
            self.memtable.remove_if(&resident.record.oid, |_, current| {
                current.generation == resident.generation
            });
        }

        // Clear ONLY the snapshotted tombstones, and only now that the segment
        // holding them is durable. This is what makes `min_unflushed_lsn`
        // correct with no change to it: the set now holds exactly the
        // UNPERSISTED tombstones, so its existing fail-closed arm ("a tombstone
        // is memory-only") means precisely "a delete is not yet durable".
        //
        // Safe to clear because read-time suppression now comes from the
        // persisted record in the NEWEST segment: `merged_records` lets it
        // overwrite the older live copy before `is_dead` filters it, and
        // `get_record`/`delete_record` take the first hit newest-first. That
        // last one only became true in #1953's round-7 fix — before it,
        // `delete_record` filtered dead rows within a segment and continued to
        // an older one, so clearing here would have resurrected the row.
        // `persisting`, for the same reason: an ambiguous oid's tombstone was
        // not written, so clearing it would lose the delete.
        for &oid in &persisting {
            self.tombstones.remove(oid);
        }
        Ok(Some(path))
    }

    /// Where a purge records the exact paths it is deleting. Not spill-shaped,
    /// so discovery and purge listings never treat it as a segment.
    fn purge_obligation_path(&self) -> String {
        format!(
            "{}/{PURGE_OBLIGATION_NAME}",
            self.base_path.trim_end_matches('/')
        )
    }

    /// Read the purge obligation under this prefix: `None` when there is none.
    /// Anything other than a clean read and parse is an error — reading a
    /// damaged marker as "no obligation" would let the dropped rows serve.
    async fn load_purge_obligation(&self) -> Result<Option<PurgeObligation>> {
        let path = self.purge_obligation_path();
        match self.filesystem.read(&path).await {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map(Some)
                .with_context(|| format!("spill: parse purge obligation '{path}'")),
            Err(err) if is_absent(&err) => Ok(None),
            Err(err) => Err(anyhow::anyhow!(
                "spill: read purge obligation '{path}' failed: {err}"
            )),
        }
    }

    /// Record (or extend) the purge obligation with `paths`. A marker left by an
    /// earlier failed purge is merged, not replaced: its paths are still owed.
    async fn record_purge_obligation(&self, paths: &[String]) -> Result<()> {
        let mut obligation = self.load_purge_obligation().await?.unwrap_or_default();
        obligation.version = PURGE_OBLIGATION_VERSION;
        for path in paths {
            if !obligation.paths.contains(path) {
                obligation.paths.push(path.clone());
            }
        }
        let bytes =
            serde_json::to_vec_pretty(&obligation).context("spill: serialize purge obligation")?;
        let path = self.purge_obligation_path();
        let options = crate::storage::persistence::filesystem::FileOptions {
            create_dirs: true,
            overwrite: true,
            ..Default::default()
        };
        self.filesystem
            .write(&path, &bytes, Some(options))
            .await
            .map_err(|e| anyhow::anyhow!("spill: write purge obligation '{path}' failed: {e}"))
    }

    async fn clear_purge_obligation(&self) -> Result<()> {
        let path = self.purge_obligation_path();
        match self.filesystem.delete(&path).await {
            Ok(()) => Ok(()),
            Err(err) if is_absent(&err) => Ok(()),
            Err(err) => Err(anyhow::anyhow!(
                "spill: delete purge obligation '{path}' failed: {err}"
            )),
        }
    }

    /// Finish a purge an earlier store at this prefix recorded but did not
    /// complete: delete exactly the recorded paths, then the marker. Every
    /// recorded path must be one of THIS prefix's spill objects; anything else
    /// is refused rather than deleted, so a damaged or foreign marker cannot
    /// turn into a delete of someone else's data. Fails closed: the caller
    /// (discovery) then refuses to serve until a later attempt succeeds.
    async fn drain_purge_obligation(&self) -> Result<()> {
        let Some(obligation) = self.load_purge_obligation().await? else {
            return Ok(());
        };
        let prefix = format!("{}/", self.base_path.trim_end_matches('/'));
        for path in &obligation.paths {
            let name = path.strip_prefix(&prefix).unwrap_or("");
            if name.is_empty() || name.contains('/') || !is_spill_segment(name) {
                return Err(anyhow::anyhow!(
                    "spill: purge obligation under '{prefix}' names '{path}', which is not a \
                     spill segment of this partition; refusing to delete it or to serve"
                ));
            }
        }
        for path in &obligation.paths {
            match self.filesystem.delete(path).await {
                Ok(()) => {}
                Err(err) if is_absent(&err) => {}
                Err(err) => {
                    return Err(anyhow::anyhow!(
                        "spill: completing an interrupted purge failed at '{path}': {err}"
                    ));
                }
            }
        }
        self.clear_purge_obligation().await?;
        tracing::warn!(
            prefix = %prefix,
            objects = obligation.paths.len(),
            "spill: completed an interrupted DROP purge before serving this partition"
        );
        Ok(())
    }

    /// The one delete path: `lsn` is the deleting WAL entry's, kept with the
    /// tombstone this may record (see [`RecordStore::delete_record_at_lsn`]).
    ///
    /// Tombstones count toward the flush threshold like resident rows, so a
    /// delete-heavy workload flushes (and so lets truncation advance) too.
    /// This delete's own flush runs only after its answer is known: flushing
    /// first would put the tombstone in the newest segment, and the segment
    /// probe would then report a removed live row as absent. (A CONCURRENT
    /// flush can still do that; the answer is advisory — callers apply the
    /// delete either way.)
    ///
    /// The flush is best effort ([`Self::flush_after_write`]).
    async fn delete_tracked(&self, key: &RecordKey, lsn: Option<u64>) -> Result<bool> {
        self.purged_since_write.store(false, Ordering::SeqCst);
        let removed = self.delete_unflushed(key, lsn).await?;
        self.flush_after_write().await;
        Ok(removed)
    }

    /// The flush a write triggers, best effort. The write is already applied
    /// and its WAL entry durable, so a failed flush loses nothing — the row or
    /// tombstone stays resident and keeps the WAL from its LSN (and a segment
    /// write of unknown outcome makes `min_unflushed_lsn` refuse until a purge
    /// or restart reconciles it). Turning a done write into an error would make
    /// the caller skip its index maintenance and the rest of its batch, and
    /// report a durable write as failed. The backlog this leaves is bounded
    /// before the next write is made durable, by [`RecordStore::admit_writes`].
    async fn flush_after_write(&self) {
        self.threshold_flush_best_effort("after a write").await;
    }

    /// [`Self::flush_if_over_threshold`], logging and counting a failure
    /// instead of returning it. `when` names the caller in the log.
    async fn threshold_flush_best_effort(&self, when: &str) {
        if let Err(error) = self.flush_if_over_threshold().await {
            spill_metrics().flush_failures.inc();
            tracing::warn!(
                error = %format!("{error:#}"),
                path = %self.base_path.trim_end_matches('/'),
                backlog = self.backlog(),
                "spill: flush {when} failed; what it carried stays resident, so the WAL is \
                 retained until a flush succeeds (or, after a segment write of unknown \
                 outcome, until a purge or restart reconciles it)"
            );
        }
    }

    async fn delete_unflushed(&self, key: &RecordKey, lsn: Option<u64>) -> Result<bool> {
        // One instant for both liveness decisions below (the resident copy and
        // the segment probe), so they cannot disagree about the same row — the
        // same property `get_record` states for its two arms.
        let now_ns = now_ns();
        // BEFORE the guarded block below, for two reasons: `ensure_discovered`
        // takes the same guard, and the `has_segments` decision it guards is
        // only correct once discovery has run.
        self.ensure_discovered().await?;
        // Exclusive with `flush` (TD-USUB-13): `has_segments` below and the
        // tombstone insert must not straddle a flush's `segments.push`, or a row
        // that flush is mid-way through making durable gets no tombstone and
        // comes back live. Scoped so the guard is released before the segment
        // READS at the end of this method — those are idempotent and need no
        // exclusion.
        let (was_resident, resident_was_dead, has_segments) = {
            let _exclusive = self.flush_guard.lock().await;

            // Already suppressed: nothing live to remove, so report false even
            // if a stale segment copy still exists on disk.
            // Its tombstone keeps the LSN it already has: the earliest WAL
            // entry that reconstructs this deletion (or `None`, untracked).
            if self.tombstones.contains_key(&key.oid) {
                self.memtable.remove(&key.oid);
                return Ok(false);
            }

            // Remove unconditionally, and distinguish THREE states rather than
            // two: absent, resident-and-live, resident-and-dead.
            //
            // Collapsing the last two into one `false` was a real defect: a dead
            // resident copy then fell through to the segment probe below, where a
            // stale LIVE copy of the same oid reported that this DELETE removed a
            // row — while `get_record` and `merged_records`, on identical state,
            // both report the row absent. Mandate #16a names affected-row counts.
            let removed = self.memtable.remove(&key.oid);
            let resident_was_dead = removed
                .as_ref()
                .is_some_and(|(_, resident)| resident.record.is_dead(now_ns));
            let was_resident = removed.is_some() && !resident_was_dead;
            let has_segments = !self.segments.read().is_empty();

            // A row already written to an immutable segment cannot be removed,
            // so it is suppressed instead. Inside the guard with the
            // `has_segments` read: deciding and acting on that decision as one
            // step is what makes the reasoning local, rather than depending on
            // the separate argument that flush's snapshot could no longer
            // contain this oid.
            if has_segments {
                self.tombstones.insert(key.oid.clone(), lsn);
            }
            // The `remove` above also dropped the row's LSN (it lives in the
            // `Resident`), so its INSERT stops constraining truncation. The
            // DELETE's own LSN is a separate matter: if the row had been
            // flushed, the tombstone above is the only in-memory evidence of the
            // deletion, so `min_unflushed_lsn` retains the WAL from its LSN —
            // or refuses outright when the delete came without one.

            (was_resident, resident_was_dead, has_segments)
        };

        // Report truthfully whether a live row went away. The segment read is
        // paid ONLY when the answer is not already known from the memtable.
        if was_resident {
            return Ok(true);
        }
        // The memtable is strictly newer than any segment, so a dead resident
        // copy means the row is dead: do not consult the segments, exactly as
        // `get_record` does not. The tombstone inserted above is what keeps the
        // older live segment copy suppressed, so returning here cannot resurrect
        // it.
        if resident_was_dead {
            return Ok(false);
        }
        if !has_segments {
            return Ok(false);
        }
        // Newest segment first, and the FIRST hit is authoritative — the same
        // rule `get_record` states and `merged_records` implements. A dead hit
        // means the row is gone; it does NOT mean an older segment should be
        // consulted for a live copy.
        //
        // Getting this wrong is subtle, and an earlier version of this commit
        // did: it filtered dead rows *within* each segment and then CONTINUED to
        // an older one, so a row dead in the newest segment and live in an older
        // one reported that this DELETE removed it — while `get_record` and
        // `merged_records`, on identical state, both reported it absent.
        // Filtering per-segment answers "does this segment hold a live copy",
        // which is the wrong question; the right one is "what does the newest
        // segment holding this oid say".
        match self.newest_segment_copy(&key.oid).await {
            Ok(found) => Ok(found.is_some_and(|found| !found.is_dead(now_ns))),
            // The delete is applied (the removal and tombstone above) and, on
            // the write path, already durable; only its advisory answer rests
            // on this read. Failing here would fail a done delete — and make
            // the caller skip its index maintenance.
            Err(error) => {
                tracing::warn!(
                    error = %format!("{error:#}"),
                    "spill: segment read for a delete's answer failed; the delete stands, \
                     reported as removing no row"
                );
                Ok(false)
            }
        }
    }

    /// The one memtable write path: value, fresh generation and LSN replace the
    /// resident entry in a single insert (see [`Resident`]).
    ///
    /// A plain `upsert_record` (`lsn == None`) of an oid that is already
    /// tracked keeps that LSN. It is a lower bound on this write's own WAL
    /// entry, so retaining from it also retains the new write — the same answer
    /// the separate LSN map used to give, which a plain upsert never touched.
    async fn upsert_resident(
        &self,
        record: ProximaRecord,
        lsn: Option<u64>,
    ) -> Result<ProximaRecord> {
        self.purged_since_write.store(false, Ordering::SeqCst);
        // Re-inserting a previously deleted oid must clear its tombstone, or the
        // new row would stay invisible behind the suppression of the old one.
        self.tombstones.remove(&record.oid);
        let generation = self.next_generation.fetch_add(1, Ordering::SeqCst);
        match self.memtable.entry(record.oid.clone()) {
            dashmap::mapref::entry::Entry::Occupied(mut current) => {
                let lsn = lsn.or(current.get().lsn);
                current.insert(Resident {
                    record: record.clone(),
                    generation,
                    lsn,
                });
            }
            dashmap::mapref::entry::Entry::Vacant(slot) => {
                slot.insert(Resident {
                    record: record.clone(),
                    generation,
                    lsn,
                });
            }
        }

        self.flush_after_write().await;
        Ok(record)
    }

    /// The buffered state a flush drains: resident rows plus the tombstones a
    /// flush can persist. A store with no tenant cannot persist tombstones (see
    /// `flush`), so they do not count there: counting state no flush can drain
    /// would flush on every write.
    fn backlog(&self) -> usize {
        let tombstones = if self.tenant_id.is_some() {
            self.tombstones.len()
        } else {
            0
        };
        self.memtable.len() + tombstones
    }

    /// Flush once the backlog reaches the threshold — unless another threshold
    /// flush is already running, or the last one failed less than
    /// [`FLUSH_RETRY_BACKOFF`] ago, in which case this skips it (the backlog
    /// stays resident and the WAL retained).
    async fn flush_if_over_threshold(&self) -> Result<()> {
        let Some(threshold) = self.flush_threshold else {
            return Ok(());
        };
        if self.backlog() < threshold {
            return Ok(());
        }
        if self
            .flush_failed_at
            .lock()
            .is_some_and(|failed_at| failed_at.elapsed() < FLUSH_RETRY_BACKOFF)
        {
            return Ok(());
        }
        /// Clears the flag however the flush ends, cancellation included — a
        /// flag left set would stop threshold flushes for good.
        struct Running<'a>(&'a std::sync::atomic::AtomicBool);
        impl Drop for Running<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        if self
            .threshold_flush_running
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Ok(());
        }
        let _running = Running(&self.threshold_flush_running);
        match self.flush().await {
            Ok(_) => *self.flush_failed_at.lock() = None,
            Err(error) => {
                *self.flush_failed_at.lock() = Some(std::time::Instant::now());
                return Err(error);
            }
        }
        Ok(())
    }

    /// Decode one segment back to records through the canonical mixed-format
    /// router (TD-USUB-5), which detects `PAR1` and dispatches to the Parquet
    /// `RecordReader`.
    async fn read_segment(&self, path: &str) -> Result<Vec<ProximaRecord>> {
        let bytes = self
            .filesystem
            .read(path)
            .await
            .map_err(|e| anyhow::anyhow!("spill: read segment '{path}' failed: {e}"))?;
        read_segment_records(&bytes, &[], &[], None)
            .with_context(|| format!("spill: decode segment '{path}'"))
    }

    /// The probe filter of the segment at `path`, built from the segment on
    /// first use when this process did not write it (a discovered segment).
    async fn key_filter(&self, path: &str) -> Result<Arc<SegmentKeyFilter>> {
        if let Some(filter) = self.key_filters.get(path) {
            return Ok(filter.clone());
        }
        let records = self.read_segment(path).await?;
        let filter = Arc::new(SegmentKeyFilter::from_oids(
            records.iter().map(|r| r.oid.as_str()),
        ));
        // Insert-if-absent: a filter already there (a concurrent probe's, or
        // flush's) is never replaced by one built from an earlier read.
        Ok(self
            .key_filters
            .entry(path.to_string())
            .or_insert(filter)
            .clone())
    }

    /// The newest segment copy of `oid`, live or dead, or `None` when no
    /// segment holds it. Newest segment first and the FIRST hit is
    /// authoritative (see `get_record`). A segment whose filter rules the oid
    /// out is not read (TD-USUB-21).
    async fn newest_segment_copy(&self, oid: &str) -> Result<Option<ProximaRecord>> {
        let paths = self.segments.read().clone();
        for path in paths.iter().rev() {
            if !self.key_filter(path).await?.may_contain(oid) {
                continue;
            }
            if let Some(found) = self
                .read_segment(path)
                .await?
                .into_iter()
                .find(|r| r.oid == oid)
            {
                return Ok(Some(found));
            }
        }
        Ok(None)
    }

    /// The segment list, the resident rows and the tombstones, taken TOGETHER
    /// under the segments read lock.
    ///
    /// `flush` pushes its segment under the write lock and only afterwards
    /// evicts the rows and clears the tombstones it wrote, so with the lock held
    /// every row is in a listed segment or in the resident snapshot, and every
    /// delete is in a listed segment or in the tombstone snapshot. Snapshotting
    /// the memtable after the (awaited) segment reads instead let a flush land
    /// in between: its rows were in neither, and its persisted deletes in
    /// neither — a scan lost rows and could resurrect deleted ones.
    async fn view(&self) -> Result<RecordScanView> {
        self.ensure_discovered().await?;
        let segments = self.segments.read();
        Ok(RecordScanView {
            resident: self
                .memtable
                .iter()
                .map(|entry| entry.value().record.clone())
                .collect(),
            tombstones: self
                .tombstones
                .iter()
                .map(|oid| oid.key().clone())
                .collect(),
            segments: segments.clone(),
        })
    }

    /// Every live row, newest-wins: segments oldest→newest, then the memtable on
    /// top, with tombstoned oids removed — [`Self::view`] resolved in memory.
    ///
    /// Known cost, stated rather than hidden: this reads every segment on every
    /// scan. Bounding that is compaction plus a per-segment oid index — slice 2c.
    /// It is acceptable here only because the path is default-OFF.
    async fn merged_records(&self) -> Result<Vec<ProximaRecord>> {
        let view = self.view().await?;
        let mut merged: std::collections::HashMap<String, ProximaRecord> =
            std::collections::HashMap::new();

        for path in &view.segments {
            for record in self.read_segment(path).await? {
                merged.insert(record.oid.clone(), record);
            }
        }
        for record in view.resident {
            merged.insert(record.oid.clone(), record);
        }
        for oid in &view.tombstones {
            merged.remove(oid);
        }
        // Mandate #16a: apply the canonical dead-record predicate at this read
        // boundary. `ProximaRecord::is_dead` covers both the `Some(0)` tombstone
        // and a TTL-expired `valid_to_ns`.
        //
        // LOAD-BEARING, not defence-in-depth. It was the latter before this
        // store persisted tombstones — nothing on the relational path wrote a
        // dead record into a segment, so the in-memory set was the whole of
        // suppression. Now `flush` writes synthesised `valid_to_ns == Some(0)`
        // records and CLEARS the in-memory entry post-commit, so from that moment
        // the only thing suppressing a deleted row is this predicate applied to a
        // row read back out of a segment. The headline test
        // (`a_tombstone_only_flush_persists_and_suppresses_across_instances`,
        // which scans a FRESH instance whose tombstone set is empty) passes
        // because of this line and nothing else. Deleting it resurrects every
        // flushed delete.
        //
        // The overlap with the in-memory removal above is still correct and still
        // encouraged by the mandate: the predicate is idempotent.
        let now_ns = now_ns();
        Ok(merged
            .into_values()
            .filter(|r| !r.is_dead(now_ns))
            .collect())
    }
}

#[async_trait]
impl RecordStore for SpillRecordStorage {
    async fn upsert_record(&self, record: ProximaRecord) -> RecordStoreResult<ProximaRecord> {
        self.upsert_resident(record, None).await
    }

    async fn upsert_record_at_lsn(
        &self,
        record: ProximaRecord,
        lsn: u64,
    ) -> RecordStoreResult<ProximaRecord> {
        self.upsert_resident(record, Some(lsn)).await
    }

    /// Admission, before anything is durable:
    ///
    /// 1. Run discovery now. The apply step's delete needs it, and a LIST that
    ///    fails there would fail a write that is already durable.
    /// 2. Refuse while the backlog is at [`BACKLOG_FACTOR`] × the flush
    ///    threshold AND flushes are failing. At the cap this first retries the
    ///    overdue flush (subject to the retry backoff). A backlog over the cap
    ///    with flushes succeeding — rows a flush must keep resident — is not a
    ///    failure this refusal could resolve, so it admits.
    async fn admit_writes(&self) -> RecordStoreResult<()> {
        self.ensure_discovered().await?;
        let Some(threshold) = self.flush_threshold.filter(|threshold| *threshold > 0) else {
            return Ok(());
        };
        let cap = threshold.saturating_mul(BACKLOG_FACTOR);
        if self.backlog() < cap {
            return Ok(());
        }
        self.threshold_flush_best_effort("overdue at the backlog cap")
            .await;
        let backlog = self.backlog();
        if backlog < cap || self.flush_failed_at.lock().is_none() {
            return Ok(());
        }
        spill_metrics().writes_refused.inc();
        Err(SpillBacklogFull(format!(
            "spill partition '{}' holds {backlog} unflushed rows and tombstones (cap {cap}) \
             because its flushes are failing; refusing new writes until a flush succeeds \
             (nothing was written; retry)",
            self.base_path.trim_end_matches('/')
        ))
        .into())
    }

    /// Minimum LSN among resident (unflushed) rows.
    ///
    /// Deliberately does NOT call `ensure_discovered`, and must not: it reads
    /// only the resident LSNs and `tombstones`, both in memory, and discovery adds
    /// to neither — it adds *flushed* segments, whose rows are by definition no
    /// longer resident and no longer constrain truncation. Adding the call would
    /// be harmless but misleading about what this answer depends on.
    ///
    /// **Fails closed when any resident row is untracked.** A row written through
    /// plain `upsert_record` has no LSN association, so a minimum computed over
    /// the tracked set alone would silently exclude it — and a caller truncating
    /// below that minimum would discard the only durable copy of that row. When
    /// the counts disagree this therefore returns an error rather than a number:
    /// the consumer's correct response is to not truncate.
    ///
    /// `Ok(None)` means genuinely nothing resident, i.e. no constraint.
    async fn min_unflushed_lsn(&self) -> RecordStoreResult<Option<u64>> {
        // A tombstone in this set is treated as NOT YET DURABLE, so the WAL
        // entry that recreates it cannot be discarded. Since `flush` now
        // persists tombstones and clears the snapshotted ones post-commit,
        // "present in the set" normally means "not yet in a segment".
        //
        // The converse does NOT hold, and the asymmetry is deliberate: a repeat
        // DELETE of an oid whose tombstone is already durable re-inserts one
        // here (`delete_record` inserts whenever segments exist, without
        // checking that the oid is in any of them), so this can retain WAL for
        // a delete that IS durable. That is conservative — it retains more WAL,
        // never less — which is the only direction that is safe. See TD-USUB-14.
        //
        // A minimum over resident rows ALONE would be actively wrong:
        //
        //   row inserted @10 -> flushed (association dropped)
        //   row deleted  @20 -> tombstone in memory only, nothing resident
        //   -> a minimum over resident rows says "no constraint"
        //   -> truncation discards @20
        //   -> restart: replay never sees the delete, the segment still holds the
        //      row live, and the DELETED ROW RESURRECTS (mandate #16a).
        //
        // So each tombstone carries its delete's LSN and joins the minimum
        // (here: 20 stays). A tombstone without one — applied through plain
        // `delete_record` — makes the question unanswerable, and this refuses.
        // A failed segment write may have left an orphan that `segments` does
        // not list, which silently disables tombstone recording (see the
        // `unresolved_segment_writes` field). Refuse first: while that count is
        // nonzero, no answer here is trustworthy.
        let unresolved = self.unresolved_segment_writes.load(Ordering::SeqCst);
        if unresolved > 0 {
            return Err(anyhow::anyhow!(
                "spill: cannot compute a safe truncation point — {} segment write(s) under '{}' \
                 have an unknown outcome (failed, or cancelled mid-PUT) and may have left an \
                 object this store does not list, so a DELETE of a row it holds would record no \
                 tombstone. Purge or restart the partition to reconcile the prefix. Do not \
                 truncate. See TD-USUB-18.",
                unresolved,
                self.base_path.trim_end_matches('/')
            ));
        }
        // A memory-only tombstone is retained from its delete's LSN. One
        // applied without an LSN leaves the floor unknowable: refuse.
        let tombstone_lsns: Vec<u64> = self.tombstones.iter().filter_map(|e| *e.value()).collect();
        if tombstone_lsns.len() < self.tombstones.len() {
            return Err(anyhow::anyhow!(
                "spill: cannot compute a safe truncation point — {} of {} tombstone(s) not yet \
                 persisted into a segment carry no WAL LSN (deleted through `delete_record` \
                 instead of `delete_record_at_lsn`), so the WAL entries that reconstruct them \
                 must be retained. Flush to persist them, then re-ask. Do not truncate.",
                self.tombstones.len() - tombstone_lsns.len(),
                self.tombstones.len()
            ));
        }
        let tombstone_floor = tombstone_lsns.into_iter().min();
        let resident = self.memtable.len();
        if resident == 0 {
            return Ok(tombstone_floor);
        }
        let lsns: Vec<u64> = self.memtable.iter().filter_map(|e| e.value().lsn).collect();
        let tracked = lsns.len();
        if tracked < resident {
            return Err(anyhow::anyhow!(
                "spill: cannot compute a safe truncation point — {} resident row(s) but only {} \
                 carry a WAL LSN. Rows written through `upsert_record` instead of \
                 `upsert_record_at_lsn` are untracked, and a minimum over the tracked subset \
                 would exclude them. Do not truncate.",
                resident,
                tracked
            ));
        }
        Ok(lsns.into_iter().chain(tombstone_floor).min())
    }

    /// TD-DML-3: [`Self::get_record`] without the dead-copy filter. A
    /// tombstoned oid is still absent (DELETE removed it); a resident or
    /// segment copy that `is_dead` (TTL-expired) is returned so the caller can
    /// tell "dead" from "absent". Newest copy wins, as in `get_record`.
    async fn get_record_including_dead(
        &self,
        key: &RecordKey,
    ) -> RecordStoreResult<Option<ProximaRecord>> {
        self.ensure_discovered().await?;
        if self.tombstones.contains_key(&key.oid) {
            return Ok(None);
        }
        // Resident copies are `record`-shaped since the bound-memtable change;
        // dead copies are intentionally returned (see the doc comment above).
        if let Some(entry) = self.memtable.get(&key.oid) {
            return Ok(Some(entry.value().record.clone()));
        }
        let paths = self.segments.read().clone();
        for path in paths.iter().rev() {
            if let Some(found) = self
                .read_segment(path)
                .await?
                .into_iter()
                .find(|r| r.oid == key.oid)
            {
                return Ok(Some(found));
            }
        }
        Ok(None)
    }

    async fn get_record(&self, key: &RecordKey) -> RecordStoreResult<Option<ProximaRecord>> {
        self.ensure_discovered().await?;
        if self.tombstones.contains_key(&key.oid) {
            return Ok(None);
        }
        let now_ns = now_ns();
        if let Some(entry) = self.memtable.get(&key.oid) {
            // The MEMTABLE is a read boundary too (mandate #16a). #1952 applied
            // the predicate to the segment arms and this commit added the third
            // one in `delete_record`; both left the resident copies unfiltered,
            // so a row written already-dead and never flushed read back live.
            // The memtable is strictly newer than any segment, so a dead
            // resident copy means the row is dead — return None rather than
            // falling through to a stale segment copy.
            let record = entry.value().record.clone();
            return Ok((!record.is_dead(now_ns)).then_some(record));
        }
        // Newest segment first: a later flush shadows an earlier copy.
        // `now_ns` is taken once above and reused, so the memtable and segment
        // arms judge liveness against the same instant.
        // Mandate #16a here too. Newest segment first, so the first hit is
        // authoritative: a dead hit means the row is GONE, not that an older
        // segment should be consulted for a live copy.
        Ok(self
            .newest_segment_copy(&key.oid)
            .await?
            .filter(|found| !found.is_dead(now_ns)))
    }

    async fn delete_record(&self, key: &RecordKey) -> RecordStoreResult<bool> {
        self.delete_tracked(key, None).await
    }

    async fn delete_record_at_lsn(&self, key: &RecordKey, lsn: u64) -> RecordStoreResult<bool> {
        self.delete_tracked(key, Some(lsn)).await
    }

    /// Delete every spill segment under this partition's prefix.
    ///
    /// Deletes by **listing the prefix**, not by walking the in-memory
    /// `segments` list, and that difference is the point: `base_path` is derived
    /// deterministically from `(tenant, collection)`, so the prefix also holds
    /// segments written by *earlier* store instances at the same path — a prior
    /// process, or an instance discarded by `drop_partition_state`. Those are
    /// invisible to this instance's list and would survive a DROP forever.
    ///
    /// A missing prefix is success, not failure: a partition that never flushed
    /// has nothing to delete, and a re-drop must not error (the contract requires
    /// idempotence). Every other I/O error propagates — reporting success for a
    /// failed delete would leave data the tenant cannot reach or remove.
    async fn purge_durable_objects(&self) -> RecordStoreResult<()> {
        // Exclusive with `flush` for the same reason as `delete_record`
        // (TD-USUB-13): purge lists the prefix and deletes what it finds, so a
        // concurrent flush could publish a segment *after* the listing and leave
        // an object the purge was supposed to remove — orphaned, with the
        // partition about to be dropped and nothing left to reference it.
        let _exclusive = self.flush_guard.lock().await;

        // Shared with discovery, which is what makes this safe on the object
        // stores: a listing is by key prefix and recursive there, and GCS passes
        // the prefix through raw, so dropping table `order` would otherwise
        // delete table `orders`' segments — round 1's defect was deleting the
        // LISTING's path. `list_partition_objects` returns paths rebuilt
        // canonically under our own prefix, so a candidate that is not ours
        // names a path that holds nothing and the delete below tolerates its
        // absence. See that method.
        let objects = self.list_partition_objects().await?;

        // Intent before action (TD-USUB-1 item i): record the EXACT paths this
        // purge is about to delete, so a failure or crash part-way leaves
        // positive evidence for the next store at this prefix to finish the
        // job — instead of orphaned segments that a same-name re-creation
        // would adopt as its own rows. Exact paths, never "re-list and delete":
        // a re-listing would also delete the recreated table's segments.
        if !objects.is_empty() {
            let paths: Vec<String> = objects.iter().map(|o| o.path.clone()).collect();
            self.record_purge_obligation(&paths).await?;
        }

        for object in &objects {
            match self.filesystem.delete(&object.path).await {
                Ok(()) => {}
                // Already gone: either a retry of a partially-completed purge,
                // or a candidate the listing proposed that was never ours (a
                // sibling prefix bled in by a raw-prefix LIST — the canonical
                // path under OUR prefix simply holds nothing). Deleting nothing
                // is the correct outcome in both cases, and the contract
                // requires idempotence, so this must not fail the DROP.
                Err(err) if is_absent(&err) => {}
                Err(err) => {
                    return Err(anyhow::anyhow!(
                        "spill: delete segment '{}' during purge failed: {err}",
                        object.path
                    ));
                }
            }
        }

        // Only after the objects are gone: a crash midway leaves the remaining
        // objects still listed under the prefix, so a retry finds and removes
        // them. An empty prefix takes this path too (the contract requires
        // idempotence), and BOTH pieces of state are cleared on every path so an
        // orphan reaper calling purge standalone cannot leave a store whose
        // segments are gone while its tombstones survive.
        // Every recorded path is gone; the obligation is discharged.
        self.clear_purge_obligation().await?;
        self.segments.write().clear();
        self.key_filters.clear();
        self.tombstones.clear();
        // Resident rows stay (a purge may reconcile a LIVE partition's prefix),
        // but no flush writes them until the next write: under `flush_guard`, so
        // a flush in progress completes first and is purged with the rest.
        self.purged_since_write.store(true, Ordering::SeqCst);
        // The prefix has been reconciled by deletion, so any orphan an
        // unresolved write left is gone too — this is the one path that can zero
        // the counter (see the `unresolved_segment_writes` field; re-listing
        // cannot, because `ensure_discovered`'s `OnceCell` will not re-run).
        self.unresolved_segment_writes.store(0, Ordering::SeqCst);
        Ok(())
    }

    /// F1: a BUFFERED store must override this, or a caller holding the store as
    /// `Arc<dyn RecordStorage>` gets the trait's no-op default and cannot make
    /// the buffer durable at a checkpoint or graceful shutdown.
    ///
    /// This was missing, and the omission was load-bearing: `min_unflushed_lsn`
    /// tells the operator to "flush to persist them, then re-ask", and through
    /// the only production seam that instruction silently did nothing. The sole
    /// path that could reach the inherent `flush` was `upsert_record` crossing
    /// the resident threshold — i.e. a delete could only become durable by
    /// writing MORE rows, so a delete-then-idle partition pinned the WAL
    /// forever. `ColdGraphSegmentStore` is the precedent: inherent flush plus
    /// this override, pinned by a dyn-dispatch test.
    ///
    /// The inherent method returns the published path; the trait contract is
    /// `()`, so the path is dropped here.
    async fn flush(&self) -> RecordStoreResult<()> {
        SpillRecordStorage::flush(self).await.map(|_| ())
    }
}

/// Wall clock in nanoseconds, for the canonical dead-record predicate.
pub(crate) fn now_ns() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as i64)
        .unwrap_or(0)
}

/// `true` when a `list` error means "this path does not exist" rather than a real
/// failure.
///
/// How each backend reports a missing prefix, checked rather than assumed:
///
/// * **local** — `Io(ErrorKind::NotFound)`, straight out of `read_dir`. This is
///   the case that matters: without it, an ordinary DROP of a table that never
///   spilled would fail.
/// * **S3 / Azure / GCS** — no error at all. They stream a listing and yield
///   `Ok(vec![])` for a prefix with no keys, so this predicate is never consulted
///   (flat keyspace: there is no directory to be missing).
/// * **HDFS** — `Network("HDFS list error: 404 …")`. Deliberately **not** matched:
///   classifying it would mean string-matching a status code out of a message,
///   and for a *deletion* path the conservative failure is the right one. Treating
///   an unrecognised list error as absence would silently skip deleting objects
///   that are really there. The cost is that DROP of a never-spilled table on HDFS
///   reports a purge failure; HDFS is not in `SUPPORTED_SURFACE.adoc` and the
///   filesystem factory never constructs it, so nothing reaches this today.
///
/// Erring toward "real failure" is the safe direction here: a false *absence*
/// loses data silently, a false *failure* is loud and recorded.
pub(crate) fn is_absent(err: &proximadb_storage_filesystem_types::FilesystemError) -> bool {
    use proximadb_storage_filesystem_types::FilesystemError;
    match err {
        FilesystemError::NotFound(_) => true,
        FilesystemError::Io(io) => io.kind() == std::io::ErrorKind::NotFound,
        _ => false,
    }
}

/// One candidate segment object for a partition, as a path under that
/// partition's prefix.
///
/// The PATH is always directly under the prefix; the listing entry that proposed
/// it need not have been — a recursive listing can report an object nested
/// deeper, and its basename is indistinguishable from one of ours. That is safe
/// by construction rather than by filtering: see `list_partition_objects`. `seq` is `None` for a spill-shaped name carrying no parseable
/// sequence (e.g. the superseded nonce scheme).
struct PartitionObject {
    /// Canonical path, built the way `flush` builds it — never a listing-derived
    /// string.
    path: String,
    seq: Option<u64>,
}

/// Name of the purge-obligation marker under a partition prefix
/// (TD-USUB-1 item i). Deliberately not spill-shaped.
const PURGE_OBLIGATION_NAME: &str = "purge-obligation.json";
const PURGE_OBLIGATION_VERSION: u32 = 1;

/// The exact objects a DROP's purge set out to delete. Positive evidence: the
/// drain deletes these paths and nothing else.
#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
struct PurgeObligation {
    version: u32,
    paths: Vec<String>,
}

/// Filename prefix and extension of a spill segment.
const SPILL_PREFIX: &str = "spill-";
const SPILL_SUFFIX: &str = ".parquet";

/// Width of the hex sequence in a segment name: fixed, so a lexicographic sort
/// of segment names equals their numeric order (`spill-10` after `spill-9`).
///
/// Note what this does and does not buy TODAY. Discovery sorts numerically on
/// the parsed sequence, so current ordering does not depend on the padding; what
/// the fixed width is load-bearing for is `parse_spill_seq`, which REJECTS any
/// other width, so an unpadded name becomes a hard error rather than a
/// mis-ordered segment. The padding is kept because it makes that rejection
/// meaningful and keeps the names correct for any future consumer that orders a
/// listing directly, which is cheap insurance — not because anything sorts
/// lexicographically now.
const SPILL_SEQ_HEX_WIDTH: usize = 16;

/// Name of the segment carrying sequence `seq`.
fn spill_segment_name(seq: u64) -> String {
    format!(
        "{SPILL_PREFIX}{seq:0width$x}{SPILL_SUFFIX}",
        width = SPILL_SEQ_HEX_WIDTH
    )
}

/// Sequence encoded in a segment's name, or `None` if the name is not one this
/// store could have written.
///
/// Strict where [`is_spill_segment`] is permissive, and the asymmetry is
/// deliberate — see that function. A caller that needs ORDER (discovery) must
/// treat `None` on a segment-shaped name as an error rather than skipping it;
/// a caller that needs only RECLAMATION (purge) is right to be permissive.
fn parse_spill_seq(name: &str) -> Option<u64> {
    let name = name.rsplit('/').next()?;
    let hex = name
        .strip_prefix(SPILL_PREFIX)?
        .strip_suffix(SPILL_SUFFIX)?;
    // Reject any other width: accepting a short name would admit a sequence
    // whose lexicographic order disagrees with its numeric order, which is the
    // one property the name exists to carry.
    if hex.len() != SPILL_SEQ_HEX_WIDTH {
        return None;
    }
    // Require the ALLOWED class, do not enumerate disallowed ones. An earlier
    // version rejected uppercase and stopped there, which did NOT deliver the
    // injectivity it claimed: `from_str_radix` also accepts a leading `+`, so
    // `spill-+00000000000000f.parquet` parsed to 15 — sixteen bytes, no
    // uppercase, both checks passed — exactly as
    // `spill-000000000000000f.parquet` does. Two objects claiming one sequence,
    // and a set holding both has no defined order. Worse for the ordering
    // property, `+` is 0x2B and sorts BEFORE `0` (0x30), so such a name sorts
    // ahead of sequence 0 while carrying 15.
    //
    // `spill_segment_name` emits exactly `[0-9a-f]`, so that is the whole
    // alphabet a name this store wrote can use; anything else is not ours.
    if !hex
        .bytes()
        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return None;
    }
    u64::from_str_radix(hex, 16).ok()
}

/// `true` for a name that is a spill segment with one extra extension appended —
/// the shape a non-transparent wrapper filesystem produces.
///
/// `EncryptedFilesystem` appends its `encrypted_extension` (default `.enc`) to
/// every `read`/`write`/`write_if_absent`/`delete`/`exists` path, but its `list`
/// WAS a bare passthrough that did not un-mangle what it returned (fixed in
/// `fc6fefe32`; see the note below). So a segment
/// written as `spill-{seq}.parquet` is listed as `spill-{seq}.parquet.enc`.
///
/// Without this detector that name is simply not spill-shaped, and the
/// consequences are silent: discovery finds nothing, so every flushed row reads
/// as absent and `delete_record` records no tombstone; `resume` restarts at 0,
/// so the next flush collides with the underlying object and `write_if_absent`
/// fails permanently; and purge reclaims nothing while reporting success. The
/// wrapper is the layer at fault (TD-ENCFS-1), so this store refuses to serve
/// rather than pretend the partition is empty.
///
/// **That wrapper was fixed in `fc6fefe32`, so this detector is now redundant
/// defence-in-depth rather than a live mitigation.** It is kept deliberately: it
/// would still trip on a future wrapper that renames objects on write without
/// un-mangling `list`, which is a silent-emptiness failure this store cannot
/// otherwise distinguish from a genuinely empty partition.
///
/// Scope, stated so it is not mistaken for general: this detects ONE extra
/// dot-separated extension, which is the only reachable shape today
/// (`maybe_wrap_with_encryption` uses `EncryptedFilesystem::new`, i.e. the
/// hardcoded `.enc`). A two-dot extension (`.enc.v2`) or a dotless one (`enc`)
/// would evade it and restore the silent empty-partition failure.
/// `with_extension` has no callers, so neither is reachable — but this is
/// brittle to a one-line configuration change, which is a further reason the
/// fix belongs in the wrapper (TD-ENCFS-1), not here.
fn is_mangled_spill_segment(name: &str) -> bool {
    if !name.starts_with(SPILL_PREFIX) {
        return false;
    }
    match name.rfind('.') {
        Some(dot) => is_spill_segment(&name[..dot]),
        None => false,
    }
}

/// A provider inventory may expose the physical encrypted filename.
pub(crate) fn is_physical_spill_key(name: &str) -> bool {
    !name.contains('/') && (is_spill_segment(name) || is_mangled_spill_segment(name))
}

/// `true` for an object this store wrote — `spill-{seq}.parquet`.
///
/// Matched by prefix and extension rather than by parsing the name, and
/// deliberately narrow: the prefix belongs to this partition, but refusing to
/// delete anything that does not look like our own output means a path
/// misconfiguration cannot turn a DROP into a delete of someone else's objects.
///
/// Deliberately PERMISSIVE relative to [`parse_spill_seq`]: purge must reclaim
/// every object this store could have written, including one left by an older
/// naming scheme, or a DROP leaks it forever.
fn is_spill_segment(name: &str) -> bool {
    name.starts_with(SPILL_PREFIX) && name.ends_with(SPILL_SUFFIX)
}

#[async_trait]
impl RecordScan for SpillRecordStorage {
    async fn scan_view(&self) -> RecordStoreResult<RecordScanView> {
        self.view().await
    }

    async fn scan_records(&self, limit: usize) -> RecordStoreResult<Vec<ProximaRecord>> {
        Ok(self
            .merged_records()
            .await?
            .into_iter()
            .take(limit)
            .collect())
    }

    async fn scan_records_with_options(
        &self,
        options: RecordScanOptions,
    ) -> RecordStoreResult<Vec<ProximaRecord>> {
        let limit = options.limit.unwrap_or(usize::MAX);
        Ok(self
            .merged_records()
            .await?
            .into_iter()
            .filter(|record| options.matches_record(record))
            .take(limit)
            .collect())
    }

    async fn scan_records_filtered(
        &self,
        options: RecordScanOptions,
        predicate: Option<&RecordScanPredicate<'_>>,
    ) -> RecordStoreResult<Vec<ProximaRecord>> {
        let limit = options.limit.unwrap_or(usize::MAX);
        Ok(self
            .merged_records()
            .await?
            .into_iter()
            .filter(|record| options.matches_record(record) && predicate.is_none_or(|p| p(record)))
            .take(limit)
            .collect())
    }

    /// Bounded-memory k-way merge over the oid-sorted segments; see
    /// `chunked_scan`.
    fn scan_record_chunks(
        self: Arc<Self>,
        options: RecordScanOptions,
        chunk_rows: usize,
    ) -> proximadb_records::chunked::RecordChunkStream<'static> {
        self.chunked_scan(options, chunk_rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proximadb_records::ProximaTreeNode;

    use crate::storage::persistence::filesystem::local::{LocalConfig, LocalFileSystem};

    /// Back the store with the REAL `LocalFileSystem` over a unique tempdir
    /// rather than a mock: the segment round trip is the thing under test, so it
    /// should go through a genuine write/read rather than a map that cannot fail
    /// the way a filesystem can.
    ///
    /// The tempdir is leaked deliberately (mandate #17c) — the store holds an
    /// `Arc<dyn FileSystem>` that outlives this helper's frame.
    async fn store(threshold: Option<usize>) -> SpillRecordStorage {
        let dir = tempfile::tempdir().expect("tempdir");
        let base = dir.path().to_string_lossy().to_string();
        std::mem::forget(dir);
        let fs = LocalFileSystem::new(LocalConfig::default())
            .await
            .expect("local filesystem");
        SpillRecordStorage::with_flush_threshold(Arc::new(fs), base, threshold)
    }

    /// Count segment objects directly on disk, independent of what the store
    /// believes it has — the only way to tell deletion from forgetting.
    fn segment_files_on_disk(base: &str) -> usize {
        std::fs::read_dir(base)
            .map(|entries| {
                entries
                    .flatten()
                    .filter(|e| is_spill_segment(&e.file_name().to_string_lossy()))
                    .count()
            })
            .unwrap_or(0)
    }

    /// DROP must DELETE the objects, not merely forget them.
    ///
    /// Asserted on the filesystem rather than through `segment_count()`: clearing
    /// the in-memory list is exactly the bug this guards against, so a test that
    /// trusted the store's own bookkeeping would pass while every object survived.
    #[tokio::test]
    async fn purge_deletes_the_objects_not_just_the_bookkeeping() -> Result<()> {
        let dir = tempfile::tempdir().expect("tempdir");
        let base = dir.path().to_string_lossy().to_string();
        std::mem::forget(dir);
        let fs = Arc::new(
            LocalFileSystem::new(LocalConfig::default())
                .await
                .expect("local filesystem"),
        );
        let s = SpillRecordStorage::with_flush_threshold(fs, base.clone(), Some(2));

        for i in 0..6 {
            s.upsert_record(record(&format!("o{i}"), "open")).await?;
        }
        let before = segment_files_on_disk(&base);
        assert!(before > 0, "precondition: the store must have flushed");

        s.purge_durable_objects().await?;

        assert_eq!(
            segment_files_on_disk(&base),
            0,
            "purge must delete every segment object (had {before})"
        );
        assert_eq!(
            s.segment_count(),
            0,
            "purge must also clear the tracked list"
        );
        Ok(())
    }

    /// Purge must reclaim segments written by an EARLIER store instance at the
    /// same prefix — the orphans a restart or a `drop_partition_state` eviction
    /// leaves behind, which the current instance never knew about.
    ///
    /// This is why purge lists the prefix instead of walking `self.segments`.
    #[tokio::test]
    async fn purge_reclaims_orphans_from_a_previous_instance() -> Result<()> {
        let dir = tempfile::tempdir().expect("tempdir");
        let base = dir.path().to_string_lossy().to_string();
        std::mem::forget(dir);
        let fs = Arc::new(
            LocalFileSystem::new(LocalConfig::default())
                .await
                .expect("local filesystem"),
        );

        // Instance 1 flushes, then goes away without purging (restart / eviction).
        {
            let first = SpillRecordStorage::with_flush_threshold(fs.clone(), base.clone(), Some(2));
            for i in 0..4 {
                first
                    .upsert_record(record(&format!("a{i}"), "open"))
                    .await?;
            }
            assert!(first.segment_count() > 0, "precondition: first flushed");
        }
        let orphans = segment_files_on_disk(&base);
        assert!(orphans > 0, "precondition: orphaned objects exist");

        // Instance 2 at the same prefix has an EMPTY segment list.
        let second = SpillRecordStorage::with_flush_threshold(fs, base.clone(), Some(2));
        assert_eq!(
            second.segment_count(),
            0,
            "precondition: the new instance knows nothing of the orphans"
        );

        second.purge_durable_objects().await?;

        assert_eq!(
            segment_files_on_disk(&base),
            0,
            "purge must delete orphans it never tracked (had {orphans})"
        );
        Ok(())
    }

    /// The minimum is over RESIDENT rows only, and it ADVANCES as rows flush.
    ///
    /// This is the quantity ADR-094's truncation rule needs. Asserted as a
    /// minimum over an unordered set rather than a prefix, because that is what
    /// a `DashMap` keyed by oid can honestly report.
    #[tokio::test]
    async fn min_unflushed_lsn_tracks_resident_rows_and_advances_on_flush() -> Result<()> {
        let s = store(Some(3)).await;
        assert_eq!(s.min_unflushed_lsn().await?, None, "nothing resident");

        // LSNs deliberately out of insertion order: the answer must be the
        // minimum, not the first or last seen.
        s.upsert_record_at_lsn(record("o1", "open"), 70).await?;
        s.upsert_record_at_lsn(record("o2", "open"), 50).await?;
        assert_eq!(s.min_unflushed_lsn().await?, Some(50));

        // Third insert crosses the threshold -> flush -> all three become durable
        // in a segment, so none of their LSNs constrains the WAL any more.
        s.upsert_record_at_lsn(record("o3", "open"), 90).await?;
        assert!(s.segment_count() > 0, "precondition: flushed");
        assert_eq!(
            s.min_unflushed_lsn().await?,
            None,
            "flushed rows must stop pinning the WAL"
        );

        // A later write re-establishes a constraint at its own LSN.
        s.upsert_record_at_lsn(record("o4", "open"), 120).await?;
        assert_eq!(s.min_unflushed_lsn().await?, Some(120));
        Ok(())
    }

    /// The minimum is NOT the high-water mark — the distinction the TD's warning
    /// is about.
    ///
    /// A high-water scheme would stamp the segment with the largest LSN it had
    /// seen and let the WAL truncate below it, discarding the entry for a row
    /// that is still only resident. Here row `keep` sits at a LOWER LSN than an
    /// already-flushed row, so a high-water answer (90) and the correct answer
    /// (40) differ — and truncating at 90 would lose `keep`.
    #[tokio::test]
    async fn min_unflushed_lsn_is_not_the_high_water_mark() -> Result<()> {
        let s = store(Some(2)).await;
        s.upsert_record_at_lsn(record("a", "open"), 80).await?;
        s.upsert_record_at_lsn(record("b", "open"), 90).await?;
        assert!(s.segment_count() > 0, "precondition: a and b flushed");

        // Resident, and OLDER than everything already durable.
        s.upsert_record_at_lsn(record("keep", "open"), 40).await?;

        assert_eq!(
            s.min_unflushed_lsn().await?,
            Some(40),
            "the answer must be the resident minimum, not the 90 a high-water \
             scheme would report"
        );
        Ok(())
    }

    /// An untracked resident row makes the question unanswerable, and that must
    /// FAIL rather than return a minimum that excludes it (mandate #1).
    ///
    /// A row inserted through plain `upsert_record` carries no LSN. Reporting
    /// `Some(60)` here would invite a caller to truncate past the untracked
    /// row's WAL entry — the only durable copy of it.
    #[tokio::test]
    async fn min_unflushed_lsn_fails_closed_when_a_resident_row_is_untracked() -> Result<()> {
        let s = store(None).await;
        s.upsert_record_at_lsn(record("tracked", "open"), 60)
            .await?;
        s.upsert_record(record("untracked", "open")).await?;

        let err = s
            .min_unflushed_lsn()
            .await
            .expect_err("an untracked resident row must not yield a minimum");
        let msg = err.to_string();
        assert!(
            msg.contains("Do not truncate"),
            "the error must tell the caller what to do, got: {msg}"
        );
        Ok(())
    }

    /// An in-memory tombstone must make the truncation point UNANSWERABLE.
    ///
    /// This is the resurrection path (mandate #16a), and the reason a minimum
    /// over resident rows alone is not enough: the row is durable in a segment,
    /// so nothing is resident and a naive answer is "no constraint" — but the
    /// only durable evidence of the DELETE is its WAL entry. Truncating past it
    /// brings the row back on restart.
    #[tokio::test]
    async fn min_unflushed_lsn_fails_closed_while_a_tombstone_is_memory_only() -> Result<()> {
        let s = store(Some(2)).await;
        s.upsert_record_at_lsn(record("x", "open"), 10).await?;
        s.upsert_record_at_lsn(record("y", "open"), 11).await?;
        assert!(s.segment_count() > 0, "precondition: flushed to a segment");
        assert_eq!(
            s.min_unflushed_lsn().await?,
            None,
            "precondition: nothing resident once flushed"
        );

        // Delete a FLUSHED row: suppressed by an in-memory tombstone only.
        s.delete_record(&RecordKey::new("x".to_string())).await?;

        let err = s
            .min_unflushed_lsn()
            .await
            .expect_err("a memory-only tombstone must not yield a minimum");
        let msg = err.to_string();
        assert!(
            msg.contains("tombstone") && msg.contains("Do not truncate"),
            "the error must name the cause and the action, got: {msg}"
        );
        Ok(())
    }

    /// Deleting a resident row releases its LSN — it is no longer durable-pending.
    #[tokio::test]
    async fn delete_releases_the_lsn_constraint() -> Result<()> {
        let s = store(None).await;
        s.upsert_record_at_lsn(record("gone", "open"), 30).await?;
        s.upsert_record_at_lsn(record("stays", "open"), 55).await?;
        assert_eq!(s.min_unflushed_lsn().await?, Some(30));

        s.delete_record(&RecordKey::new("gone".to_string())).await?;
        assert_eq!(
            s.min_unflushed_lsn().await?,
            Some(55),
            "a deleted row must stop pinning the WAL"
        );
        Ok(())
    }

    /// TD-USUB-22: after a purge, a flush writes nothing until the partition is
    /// written again — a dropped partition's stale handle (the truncator's lag
    /// flush racing a DROP) cannot write the dropped rows back into the prefix,
    /// while a live partition resumes flushing after its next write.
    #[tokio::test]
    async fn a_purged_partition_is_not_flushed_until_written_again() -> Result<()> {
        let (fs, base) = fs_and_base().await;
        let s = SpillRecordStorage::with_flush_threshold(fs, base.clone(), None)
            .with_tenant("tenant-a");
        s.upsert_record(record("a", "open")).await?;
        s.upsert_record(record("b", "open")).await?;
        s.purge_durable_objects().await?;
        assert_eq!(s.flush().await?, None, "a purged partition writes nothing");
        assert_eq!(segment_files_on_disk(&base), 0);

        s.upsert_record(record("c", "open")).await?;
        assert!(s.flush().await?.is_some(), "a write ends the purge's hold");
        assert_eq!(segment_files_on_disk(&base), 1);
        Ok(())
    }

    /// Purge is idempotent: a partition that never flushed, and a re-drop, are
    /// both success. The contract says so, and `drop_table_records` propagates
    /// errors — so a spurious failure here would make DROP TABLE fail outright.
    #[tokio::test]
    async fn purge_is_idempotent_and_tolerates_a_missing_prefix() -> Result<()> {
        let s = store(Some(2)).await;
        // Never flushed: the prefix may not even exist.
        s.purge_durable_objects().await?;
        s.purge_durable_objects().await?;

        for i in 0..4 {
            s.upsert_record(record(&format!("o{i}"), "open")).await?;
        }
        s.purge_durable_objects().await?;
        s.purge_durable_objects().await?;
        Ok(())
    }

    /// Mandate #16a: a record that arrives from a segment already carrying a
    /// tombstone `valid_to_ns` must NOT read back as live.
    ///
    /// The store's own suppression is an in-memory set, so it only covers rows
    /// this process deleted. This drives the other way in: a record that is
    /// already dead when it is written, so nothing is in `tombstones` and only
    /// the canonical predicate can catch it. That is the shape a durable
    /// tombstone will take once segments are discoverable (TD-USUB-1), and the
    /// shape a TTL'd row would take today on any path that sets `valid_to_ns`.
    ///
    /// Asserted through BOTH read surfaces, because they filter independently.
    #[tokio::test]
    async fn a_dead_record_from_a_segment_does_not_read_back_live() -> Result<()> {
        let s = store(Some(2)).await;

        // `live` is an ordinary row; `gone` is already a tombstone when written.
        s.upsert_record(record("live", "open")).await?;
        let mut dead = record("gone", "open");
        dead.valid_to_ns = Some(0);
        s.upsert_record(dead).await?;

        // Threshold 2 ⇒ both were flushed into a segment, and the in-memory
        // tombstone set is empty because nothing was deleted through this store.
        assert!(s.segment_count() > 0, "precondition: flushed to a segment");
        assert_eq!(
            s.resident_len(),
            0,
            "precondition: nothing resident, so reads come from the segment"
        );

        assert!(
            s.get_record(&RecordKey::new("gone".to_string()))
                .await?
                .is_none(),
            "a dead record from a segment must not be returned by get_record"
        );
        let scanned = s.scan_records(usize::MAX).await?;
        assert!(
            !scanned.iter().any(|r| r.oid == "gone"),
            "a dead record from a segment must not appear in a scan: {:?}",
            scanned.iter().map(|r| &r.oid).collect::<Vec<_>>()
        );
        assert!(
            scanned.iter().any(|r| r.oid == "live"),
            "the live row must still be readable"
        );
        Ok(())
    }

    /// TD-USUB-13: a delete that lands mid-flush must not resurrect the row.
    ///
    /// Sequence, made deterministic by `BarrierFs`:
    ///
    ///   1. two rows cross the flush threshold, so `flush()` runs and parks
    ///      inside the object write — AFTER snapshotting the memtable, BEFORE
    ///      pushing to `segments`;
    ///   2. a delete for one of those rows runs in that window;
    ///   3. the write is released and the flush completes, publishing a segment
    ///      built from the PRE-delete snapshot.
    ///
    /// Without serialization the delete saw an empty segment list, recorded no
    /// tombstone, and reported success — and the row came back live from the
    /// segment flush then published. No WAL truncation involved (mandate #16a).
    ///
    /// Asserts the OBSERVABLE property — the row is gone from both `get_record`
    /// and a scan — not the presence of a tombstone, so a different fix (an
    /// in-flight oid set, say) still satisfies it.
    /// A scan racing a flush loses no row and resurrects no delete. The scan
    /// parks inside its first segment read; a flush then lands — pushing a
    /// segment with a resident row and a persisted delete, evicting the row
    /// and clearing the tombstone. Snapshotting the memtable and tombstones
    /// only after the segment reads (the pre-fix order) returned the deleted
    /// row and missed the flushed one.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_scan_racing_a_flush_loses_no_row_and_resurrects_no_delete() -> Result<()> {
        let dir = tempfile::tempdir().expect("tempdir");
        let base = dir.path().to_string_lossy().to_string();
        std::mem::forget(dir);
        let reached = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let fs = Arc::new(BarrierFs {
            inner: LocalFileSystem::new(LocalConfig::default())
                .await
                .expect("local filesystem"),
            reached: reached.clone(),
            release: release.clone(),
            armed: std::sync::atomic::AtomicBool::new(false),
            fail_writes: std::sync::atomic::AtomicBool::new(false),
            park_reads: std::sync::atomic::AtomicBool::new(false),
        });
        let store = Arc::new(
            SpillRecordStorage::with_flush_threshold(fs.clone(), base, None)
                .with_tenant("tenant-a"),
        );
        RecordStore::upsert_record_at_lsn(store.as_ref(), record("old", "open"), 1).await?;
        RecordStore::upsert_record_at_lsn(store.as_ref(), record("gone", "open"), 2).await?;
        store.flush().await?.expect("segment 1");
        store
            .delete_record(&RecordKey::new("gone".to_string()))
            .await?;
        RecordStore::upsert_record_at_lsn(store.as_ref(), record("fresh", "open"), 4).await?;

        fs.park_reads
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let scan = {
            let store = store.clone();
            tokio::spawn(async move { RecordScan::scan_records(store.as_ref(), 100).await })
        };
        reached.notified().await;
        store.flush().await?.expect("segment 2 lands mid-scan");
        release.notify_one();

        let mut oids: Vec<String> = scan
            .await
            .expect("scan task")?
            .into_iter()
            .map(|r| r.oid)
            .collect();
        oids.sort();
        assert_eq!(oids, ["fresh", "old"], "no row lost, no delete resurrected");
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn delete_during_a_flush_does_not_resurrect_the_row() -> Result<()> {
        let dir = tempfile::tempdir().expect("tempdir");
        let base = dir.path().to_string_lossy().to_string();
        std::mem::forget(dir);

        let reached = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let fs = Arc::new(BarrierFs {
            inner: LocalFileSystem::new(LocalConfig::default())
                .await
                .expect("local filesystem"),
            reached: reached.clone(),
            release: release.clone(),
            armed: std::sync::atomic::AtomicBool::new(true),
            fail_writes: std::sync::atomic::AtomicBool::new(false),
            park_reads: std::sync::atomic::AtomicBool::new(false),
        });

        // Threshold 2: the second insert triggers the flush that parks.
        let store = Arc::new(SpillRecordStorage::with_flush_threshold(fs, base, Some(2)));

        let writer = {
            let store = store.clone();
            tokio::spawn(async move {
                store.upsert_record(record("keep", "open")).await?;
                // This one crosses the threshold and parks inside the write.
                store.upsert_record(record("victim", "open")).await?;
                Ok::<(), anyhow::Error>(())
            })
        };

        // Wait until the flush is genuinely parked mid-write.
        reached.notified().await;

        // The delete MUST be a separate task. Awaiting it here would deadlock
        // once the fix is in: `delete_record` blocks on the same guard the
        // parked `flush` holds, so this task would never reach the release
        // below. That deadlock is the fix working — "a delete during a flush"
        // is exactly what serialization makes impossible — so the test has to
        // let the delete queue rather than wait for it.
        let deleter = {
            let store = store.clone();
            tokio::spawn(async move {
                store
                    .delete_record(&RecordKey::new("victim".to_string()))
                    .await
            })
        };

        // Give an UNSERIALIZED delete the chance to slip into the window. With
        // the fix it is parked on the guard and this elapses; without the fix it
        // completes here, inside the flush, which is the defect being pinned.
        // Either way the assertions below are the same, so this bounds nothing
        // but how long the window stays open.
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;

        release.notify_one();
        writer.await.expect("writer task").expect("writer result");
        let deleted = deleter.await.expect("deleter task")?;
        assert!(deleted, "the delete must report that a live row went away");

        // The row must be gone by every read path.
        assert!(
            store
                .get_record(&RecordKey::new("victim".to_string()))
                .await?
                .is_none(),
            "deleted row resurrected via get_record from the segment flush published"
        );
        let scanned = store.scan_records(usize::MAX).await?;
        assert!(
            !scanned.iter().any(|r| r.oid == "victim"),
            "deleted row resurrected in a scan: {:?}",
            scanned.iter().map(|r| &r.oid).collect::<Vec<_>>()
        );
        assert!(
            scanned.iter().any(|r| r.oid == "keep"),
            "the surviving row must still be readable"
        );
        Ok(())
    }

    /// A filesystem that pauses inside `write_if_absent` until released.
    ///
    /// This is the only way to open TD-USUB-13's window deterministically: the
    /// race needs a delete to land between `flush`'s memtable snapshot and its
    /// `segments.push`, and the gap between them is exactly one object write.
    /// Timing-based attempts (a "slow enough" real write) would be flaky, and a
    /// test-only hook in the production path would be worse.
    ///
    /// Deliberately local and lock-free of process-global state: no env arming
    /// and no `OnceLock`, because a process-lifetime gate is what made the
    /// TD-USUB-6 benchmark measure the same mode twice. The barrier is passed in
    /// by `Arc`, so each test owns its own.
    #[derive(Debug)]
    struct BarrierFs {
        inner: LocalFileSystem,
        /// Signalled by the FS when a write has arrived and is parked.
        reached: Arc<tokio::sync::Notify>,
        /// Awaited by the FS; signalled by the test to let the write proceed.
        release: Arc<tokio::sync::Notify>,
        /// Only the FIRST write parks; later ones pass through, so `flush`'s
        /// eviction and any follow-up work cannot deadlock.
        armed: std::sync::atomic::AtomicBool,
        /// Fail every `write_if_absent` while set, modelling a PUT that errored —
        /// possibly *after* the object landed, which is the orphan case
        /// `unresolved_segment_writes` exists for. Lives on this double rather than in a
        /// third full `FileSystem` wrapper: `BarrierFs` already intercepts
        /// `write_if_absent` and delegates everything else, and a third copy of
        /// that delegation block would be mandate-#12 duplication.
        fail_writes: std::sync::atomic::AtomicBool,
        /// Park the FIRST `read` (same `reached`/`release` handshake) — the
        /// window inside a scan between its snapshot and its segment reads.
        park_reads: std::sync::atomic::AtomicBool,
    }

    impl BarrierFs {
        /// A double that only fails writes — no parking.
        async fn failing() -> Self {
            Self {
                inner: LocalFileSystem::new(LocalConfig::default())
                    .await
                    .expect("local filesystem"),
                reached: Arc::new(tokio::sync::Notify::new()),
                release: Arc::new(tokio::sync::Notify::new()),
                armed: std::sync::atomic::AtomicBool::new(false),
                fail_writes: std::sync::atomic::AtomicBool::new(true),
                park_reads: std::sync::atomic::AtomicBool::new(false),
            }
        }
    }

    #[async_trait]
    impl FileSystem for BarrierFs {
        async fn write_if_absent(
            &self,
            path: &str,
            data: &[u8],
            options: Option<proximadb_storage_filesystem_types::FileOptions>,
        ) -> proximadb_storage_filesystem_types::FsResult<()> {
            if self.fail_writes.load(std::sync::atomic::Ordering::SeqCst) {
                return Err(
                    proximadb_storage_filesystem_types::FilesystemError::Network(
                        "injected write failure".to_string(),
                    ),
                );
            }
            if self.armed.swap(false, std::sync::atomic::Ordering::SeqCst) {
                self.reached.notify_one();
                self.release.notified().await;
            }
            self.inner.write_if_absent(path, data, options).await
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        async fn read(&self, path: &str) -> proximadb_storage_filesystem_types::FsResult<Vec<u8>> {
            if self
                .park_reads
                .swap(false, std::sync::atomic::Ordering::SeqCst)
            {
                self.reached.notify_one();
                self.release.notified().await;
            }
            self.inner.read(path).await
        }
        async fn write(
            &self,
            path: &str,
            data: &[u8],
            options: Option<proximadb_storage_filesystem_types::FileOptions>,
        ) -> proximadb_storage_filesystem_types::FsResult<()> {
            self.inner.write(path, data, options).await
        }
        async fn append(
            &self,
            path: &str,
            data: &[u8],
        ) -> proximadb_storage_filesystem_types::FsResult<()> {
            self.inner.append(path, data).await
        }
        async fn delete(&self, path: &str) -> proximadb_storage_filesystem_types::FsResult<()> {
            self.inner.delete(path).await
        }
        async fn exists(&self, path: &str) -> proximadb_storage_filesystem_types::FsResult<bool> {
            self.inner.exists(path).await
        }
        async fn metadata(
            &self,
            path: &str,
        ) -> proximadb_storage_filesystem_types::FsResult<
            proximadb_storage_filesystem_types::FsFileMetadata,
        > {
            self.inner.metadata(path).await
        }
        async fn list(
            &self,
            path: &str,
        ) -> proximadb_storage_filesystem_types::FsResult<
            Vec<proximadb_storage_filesystem_types::DirEntry>,
        > {
            self.inner.list(path).await
        }
        async fn create_dir(&self, path: &str) -> proximadb_storage_filesystem_types::FsResult<()> {
            self.inner.create_dir(path).await
        }
        async fn create_dir_all(
            &self,
            path: &str,
        ) -> proximadb_storage_filesystem_types::FsResult<()> {
            self.inner.create_dir_all(path).await
        }
        async fn copy(
            &self,
            from: &str,
            to: &str,
        ) -> proximadb_storage_filesystem_types::FsResult<()> {
            self.inner.copy(from, to).await
        }
        async fn move_file(
            &self,
            from: &str,
            to: &str,
        ) -> proximadb_storage_filesystem_types::FsResult<()> {
            self.inner.move_file(from, to).await
        }
        fn filesystem_type(&self) -> &'static str {
            self.inner.filesystem_type()
        }
        async fn sync(&self) -> proximadb_storage_filesystem_types::FsResult<()> {
            self.inner.sync().await
        }
        async fn open_file(
            &self,
            path: &str,
            create: bool,
        ) -> proximadb_storage_filesystem_types::FsResult<
            Box<dyn proximadb_storage_filesystem_types::FilesystemFile>,
        > {
            self.inner.open_file(path, create).await
        }
    }

    /// A filesystem that reproduces the OBJECT-STORE listing contract on top of
    /// the local backend, so the hazard it creates is testable without GCS.
    ///
    /// Local `list` is `read_dir`: directory-scoped and non-recursive, so it can
    /// never return a foreign object. The object stores list by KEY PREFIX and
    /// recursively, and GCS passes the prefix through raw with no trailing
    /// delimiter — so a partition at `…/order` also sees `…/orders/…`. This
    /// double injects exactly those entries, shaped the way the real backends
    /// shape them: `name` is a bare basename (`key.rsplit('/').next()`) and
    /// `url` is the full location.
    #[derive(Debug)]
    struct ListInjectFs {
        inner: LocalFileSystem,
        /// Entries returned ONLY when the listed path lacks a trailing
        /// delimiter — modelling GCS's raw prefix, where `…/order` also matches
        /// `…/orders/…`. Scoping the listing is what makes these disappear, so a
        /// test that relies on them is testing that we scope.
        inject_unscoped: Vec<proximadb_storage_filesystem_types::DirEntry>,
        /// Entries returned regardless — modelling a RECURSIVE listing, which
        /// returns keys nested below the prefix even when correctly scoped.
        inject_always: Vec<proximadb_storage_filesystem_types::DirEntry>,
    }

    impl ListInjectFs {
        fn entry(url: &str) -> proximadb_storage_filesystem_types::DirEntry {
            proximadb_storage_filesystem_types::DirEntry {
                name: url.rsplit('/').next().unwrap_or(url).to_string(),
                url: url.to_string(),
                metadata: proximadb_storage_filesystem_types::FsFileMetadata::default(),
            }
        }
    }

    #[async_trait]
    impl FileSystem for ListInjectFs {
        async fn list(
            &self,
            path: &str,
        ) -> proximadb_storage_filesystem_types::FsResult<
            Vec<proximadb_storage_filesystem_types::DirEntry>,
        > {
            let mut entries = self.inner.list(path).await?;
            entries.extend(self.inject_always.iter().cloned());
            if !path.ends_with('/') {
                entries.extend(self.inject_unscoped.iter().cloned());
            }
            Ok(entries)
        }
        async fn write_if_absent(
            &self,
            path: &str,
            data: &[u8],
            options: Option<proximadb_storage_filesystem_types::FileOptions>,
        ) -> proximadb_storage_filesystem_types::FsResult<()> {
            self.inner.write_if_absent(path, data, options).await
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        async fn read(&self, path: &str) -> proximadb_storage_filesystem_types::FsResult<Vec<u8>> {
            self.inner.read(path).await
        }
        async fn write(
            &self,
            path: &str,
            data: &[u8],
            options: Option<proximadb_storage_filesystem_types::FileOptions>,
        ) -> proximadb_storage_filesystem_types::FsResult<()> {
            self.inner.write(path, data, options).await
        }
        async fn append(
            &self,
            path: &str,
            data: &[u8],
        ) -> proximadb_storage_filesystem_types::FsResult<()> {
            self.inner.append(path, data).await
        }
        async fn delete(&self, path: &str) -> proximadb_storage_filesystem_types::FsResult<()> {
            self.inner.delete(path).await
        }
        async fn exists(&self, path: &str) -> proximadb_storage_filesystem_types::FsResult<bool> {
            self.inner.exists(path).await
        }
        async fn metadata(
            &self,
            path: &str,
        ) -> proximadb_storage_filesystem_types::FsResult<
            proximadb_storage_filesystem_types::FsFileMetadata,
        > {
            self.inner.metadata(path).await
        }
        async fn create_dir(&self, path: &str) -> proximadb_storage_filesystem_types::FsResult<()> {
            self.inner.create_dir(path).await
        }
        async fn create_dir_all(
            &self,
            path: &str,
        ) -> proximadb_storage_filesystem_types::FsResult<()> {
            self.inner.create_dir_all(path).await
        }
        async fn copy(
            &self,
            from: &str,
            to: &str,
        ) -> proximadb_storage_filesystem_types::FsResult<()> {
            self.inner.copy(from, to).await
        }
        async fn move_file(
            &self,
            from: &str,
            to: &str,
        ) -> proximadb_storage_filesystem_types::FsResult<()> {
            self.inner.move_file(from, to).await
        }
        fn filesystem_type(&self) -> &'static str {
            self.inner.filesystem_type()
        }
        async fn sync(&self) -> proximadb_storage_filesystem_types::FsResult<()> {
            self.inner.sync().await
        }
        async fn open_file(
            &self,
            path: &str,
            create: bool,
        ) -> proximadb_storage_filesystem_types::FsResult<
            Box<dyn proximadb_storage_filesystem_types::FilesystemFile>,
        > {
            self.inner.open_file(path, create).await
        }
    }

    fn record(oid: &str, status: &str) -> ProximaRecord {
        let mut r = ProximaRecord {
            oid: oid.to_string(),
            tenant_id: "tenant-a".to_string(),
            ..Default::default()
        };
        r.props.insert(
            "status".to_string(),
            ProximaTreeNode::Value(proximadb_data_model::ProximaValue::String(
                status.to_string(),
            )),
        );
        r
    }

    /// The headline: a tombstone becomes DURABLE, and suppresses its flushed row
    /// for a store that only learns of the segments by discovery.
    ///
    /// Before this, `flush` early-returned on an empty memtable, so a partition
    /// holding only tombstones persisted nothing — a durable delete could never
    /// become durable, which is why TD-USUB-1 ordered discovery before this.
    #[tokio::test]
    async fn a_tombstone_only_flush_persists_and_suppresses_across_instances() -> Result<()> {
        let (fs, base) = fs_and_base().await;

        let first = SpillRecordStorage::with_flush_threshold(fs.clone(), base.clone(), None)
            .with_tenant("tenant-a");
        first.upsert_record(record("gone", "open")).await?;
        first.upsert_record(record("stays", "open")).await?;
        first.flush().await?; // segment 0: both rows live
        assert!(
            first
                .delete_record(&RecordKey::new("gone".to_string()))
                .await?,
            "deleting a flushed row reports a removal"
        );
        assert_eq!(first.resident_len(), 0, "nothing resident: tombstone only");

        // The flush that previously could not happen.
        let path = first
            .flush()
            .await?
            .expect("a tombstone-only flush must publish a segment");
        assert!(
            path.ends_with(&spill_segment_name(1)),
            "second segment: {path}"
        );
        drop(first);

        // A NEW instance: everything it knows comes from discovery, so the
        // suppression must be carried by the persisted record, not memory.
        let second =
            SpillRecordStorage::with_flush_threshold(fs, base, None).with_tenant("tenant-a");
        assert!(
            second
                .get_record(&RecordKey::new("gone".to_string()))
                .await?
                .is_none(),
            "the persisted tombstone must suppress the flushed row after a restart"
        );
        let survivors: Vec<String> = second
            .scan_records(usize::MAX)
            .await?
            .into_iter()
            .map(|r| r.oid)
            .collect();
        assert_eq!(
            survivors,
            vec!["stays".to_string()],
            "only the untouched row"
        );
        assert!(
            !second
                .delete_record(&RecordKey::new("gone".to_string()))
                .await?,
            "and delete_record must agree it is already gone"
        );
        Ok(())
    }

    /// The synthesised record must survive the Parquet round-trip with its
    /// marker AND its tenant.
    ///
    /// TD-USUB-11 is the precedent for not assuming this: Parquet silently
    /// dropped `valid_to_ns` there and resurrected tombstones. A synthesised
    /// record is the case most likely to lose a field, since it carries almost
    /// nothing else.
    #[tokio::test]
    async fn a_persisted_tombstone_round_trips_its_marker_and_tenant() -> Result<()> {
        let (fs, base) = fs_and_base().await;
        let store = SpillRecordStorage::with_flush_threshold(fs.clone(), base.clone(), None)
            .with_tenant("tenant-a");
        store.upsert_record(record("k", "open")).await?;
        store.flush().await?;
        store
            .delete_record(&RecordKey::new("k".to_string()))
            .await?;
        let path = store.flush().await?.expect("tombstone segment");

        // Read the object back through the same decoder the store uses.
        let decoded = store.read_segment(&path).await?;
        let tomb = decoded
            .iter()
            .find(|r| r.oid == "k")
            .expect("the tombstone record must be in the segment");
        assert_eq!(
            tomb.valid_to_ns,
            Some(0),
            "the tombstone marker must survive the round-trip"
        );
        assert_eq!(
            tomb.tenant_id, "tenant-a",
            "and so must the tenant, so the record is attributable"
        );
        assert!(
            tomb.is_dead(now_ns()),
            "and the canonical predicate must agree it is dead"
        );
        // What does NOT survive, pinned deliberately. `ProximaRecord::tombstone`
        // sets `origin: Some("delete")` and `method: Some("tombstone")`, but the
        // system-columns round-trip drops BOTH — established by reading them
        // back here, not assumed.
        //
        // That matters because `is_tombstone_at` requires
        // `origin == Some("delete")`, and production compaction identifies
        // tombstones with THAT predicate rather than `is_dead`. So a persisted
        // spill tombstone is dead but not recognisably a tombstone, and
        // compaction would not drop it: TD-USUB-17, a stated gate on slice 2c.
        //
        // Asserted as the CURRENT behaviour so that teaching the writer to carry
        // these fields makes this test fail loudly and prompts revisiting that
        // TD, rather than silently changing what compaction sees.
        assert_eq!(
            tomb.origin, None,
            "the round-trip is known to drop `origin` (TD-USUB-17); if it now \
             survives, compaction's view changed — revisit that TD"
        );
        assert_eq!(tomb.method, None, "same for `method` (TD-USUB-17)");
        assert!(
            !tomb.is_tombstone_at(now_ns()),
            "so it is NOT recognisable via `is_tombstone_at`, which is exactly \
             why slice 2c cannot rely on that predicate for spill tombstones"
        );
        assert!(
            tomb.created_at_ns > 0 && tomb.updated_at_ns > 0,
            "the tombstone carries a REAL timestamp — this is the retention clock \
             slice 2c reclaims against, and nothing else reads it, so without this \
             assertion stamping 0 would pass every test"
        );
        Ok(())
    }

    /// An unusable tenant refuses the TOMBSTONE but not the FLUSH.
    ///
    /// Both unusable shapes are covered, because they reach the store by
    /// different routes: `None` is a store built without a tenant, and
    /// `Some("")` is what the production factory actually supplies for an
    /// untenanted partition (`tenant_key` and the WAL entry's `tenant_id` are
    /// both `unwrap_or_default()`). `with_tenant` normalises the second to the
    /// first so there is one case, not two.
    ///
    /// Failing the flush here would be an outage, not a safeguard: `?` in
    /// `upsert_record` would make every later write to the partition fail, and
    /// `replay_wal_entries` would abort into a restart crash loop. So the
    /// resident rows MUST become durable, the tombstone MUST stay in memory, and
    /// `min_unflushed_lsn` MUST keep refusing — same safety, no liveness cost.
    #[tokio::test]
    async fn an_unusable_tenant_refuses_the_tombstone_but_not_the_flush() -> Result<()> {
        for tenant in [None, Some("")] {
            let (fs, base) = fs_and_base().await;
            let mut store = SpillRecordStorage::with_flush_threshold(fs, base, None);
            if let Some(t) = tenant {
                store = store.with_tenant(t);
            }
            store.upsert_record(record("k", "open")).await?;
            store.flush().await?;
            store
                .delete_record(&RecordKey::new("k".to_string()))
                .await?;

            // A live row that must still reach durability on this flush.
            store.upsert_record(record("live", "open")).await?;
            let published = store.flush().await?;
            assert!(
                published.is_some(),
                "the flush must still publish the resident rows; tenant = {tenant:?}"
            );
            assert_eq!(
                store.resident_len(),
                0,
                "residents must be evicted, so the heap bound still holds; tenant = {tenant:?}"
            );

            // The tombstone was NOT persisted, so it must still be in memory and
            // must still block truncation.
            let err = RecordStore::min_unflushed_lsn(&store)
                .await
                .expect_err("an unpersisted tombstone must still refuse truncation");
            assert!(
                err.to_string().contains("not yet persisted into a segment"),
                "tenant = {tenant:?}, got: {err}"
            );

            // And the delete is still observed, via the in-memory tombstone.
            assert!(
                store
                    .get_record(&RecordKey::new("k".to_string()))
                    .await?
                    .is_none(),
                "the deleted row must stay absent; tenant = {tenant:?}"
            );
        }
        Ok(())
    }

    /// `with_tenant("")` must not register as "set": `matches_tenant` treats an
    /// empty `tenant_id` as matching ANY tenant, so a blank stamp is worse than
    /// no stamp.
    #[tokio::test]
    async fn with_tenant_normalises_an_empty_tenant_to_none() -> Result<()> {
        let (fs, base) = fs_and_base().await;
        let store = SpillRecordStorage::with_flush_threshold(fs, base, None).with_tenant("");
        assert_eq!(store.tenant_id, None);
        Ok(())
    }

    /// F1: the buffer must be flushable through the TRAIT, which is the only way
    /// a production caller holds this store (`Arc<dyn RecordStorage>`).
    ///
    /// Without the override the trait default returns `Ok(())` and does nothing,
    /// so `min_unflushed_lsn`'s "flush to persist them, then re-ask" was an
    /// instruction no caller could carry out.
    #[tokio::test]
    async fn flush_through_the_record_store_trait_makes_the_buffer_durable() -> Result<()> {
        let (fs, base) = fs_and_base().await;
        let store: Arc<dyn RecordStore> = Arc::new(
            SpillRecordStorage::with_flush_threshold(fs.clone(), base.clone(), None)
                .with_tenant("tenant-a"),
        );
        store.upsert_record(record("k", "open")).await?;

        // Through the trait — a no-op default would leave the row memory-only.
        store.flush().await?;

        // A fresh instance sees it only if the segment really was published.
        let reopened =
            SpillRecordStorage::with_flush_threshold(fs, base, None).with_tenant("tenant-a");
        assert!(
            reopened
                .get_record(&RecordKey::new("k".to_string()))
                .await?
                .is_some(),
            "a trait-dispatched flush must publish a segment"
        );
        Ok(())
    }

    /// A flush with NOTHING but ambiguous oids publishes no object and burns no
    /// segment name.
    ///
    /// The sibling test deliberately adds an unrelated row so the flush still
    /// publishes, which means it reaches the same state under either form of the
    /// early-return guard — reverting that guard to
    /// `residents.is_empty() && tombstoned.is_empty()` passes it. This is the
    /// case that separates them: under the old guard the flush would write a
    /// zero-row Parquet object and consume a `next_segment` number for it, and
    /// nothing would notice.
    #[tokio::test]
    async fn an_all_ambiguous_flush_publishes_nothing() -> Result<()> {
        let (fs, base) = fs_and_base().await;
        let store = SpillRecordStorage::with_flush_threshold(fs.clone(), base.clone(), None)
            .with_tenant("tenant-a");

        // One real flush first, so a tombstone is recordable at all.
        store.upsert_record(record("seed", "open")).await?;
        store.flush().await?;
        let segments_before = store.segment_count();
        let on_disk_before = segment_files_on_disk(&base);

        // The ONLY unflushed state is one ambiguous oid.
        store.memtable.insert(
            "k".to_string(),
            Resident {
                record: ProximaRecord {
                    tenant_id: "tenant-a".to_string(),
                    ..record("k", "v2")
                },
                generation: u64::MAX,
                lsn: None,
            },
        );
        store.tombstones.insert("k".to_string(), None);

        assert!(
            store.flush().await?.is_none(),
            "an all-ambiguous flush has nothing to publish and must return Ok(None)"
        );
        assert_eq!(
            store.segment_count(),
            segments_before,
            "it must not register a segment"
        );
        assert_eq!(
            segment_files_on_disk(&base),
            on_disk_before,
            "and must not write an object — a zero-row segment is still an object"
        );
        // The state is untouched, so truncation still refuses.
        assert!(
            RecordStore::min_unflushed_lsn(&store).await.is_err(),
            "the unresolved oid must still keep truncation fail-closed"
        );
        Ok(())
    }

    /// An oid that is BOTH resident and tombstoned is NOT flushed at all, and
    /// keeps failing truncation closed.
    ///
    /// TD-USUB-16's state, constructed directly rather than raced for: on a
    /// multi-thread runtime `upsert_record`'s unguarded `tombstones.remove` /
    /// `memtable.insert` pair can straddle a complete guarded `delete_record`, so
    /// the flush snapshot sees one oid in both sets. Both calls returned Ok to
    /// their clients.
    ///
    /// The authoritative order is the WAL's, and `tombstones` carries no LSN — so
    /// this store cannot resolve it and must not try. An earlier draft let the
    /// tombstone win; because the post-commit loop evicted by `residents`, that
    /// DESTROYED the acknowledged INSERT and dropped the `tracked < resident`
    /// signal that was failing closed for it, so slice 2b would have discarded
    /// its WAL entry too.
    ///
    /// So: nothing written, nothing evicted, nothing cleared, truncation refused.
    /// The row survives in memory for a later write or for replay to resolve.
    #[tokio::test]
    async fn an_oid_both_resident_and_tombstoned_is_not_flushed_and_stays_fail_closed() -> Result<()>
    {
        let (fs, base) = fs_and_base().await;
        let store = SpillRecordStorage::with_flush_threshold(fs.clone(), base.clone(), None)
            .with_tenant("tenant-a");

        // A flush first, so a tombstone is recordable at all; then build the
        // interleaved state and add an unrelated row so the flush still publishes.
        store.upsert_record(record("k", "v1")).await?;
        store.flush().await?;
        store.memtable.insert(
            "k".to_string(),
            Resident {
                record: ProximaRecord {
                    tenant_id: "tenant-a".to_string(),
                    ..record("k", "v2")
                },
                generation: u64::MAX,
                lsn: None,
            },
        );
        store.tombstones.insert("k".to_string(), None);
        RecordStore::upsert_record_at_lsn(&store, record("other", "open"), 9).await?;

        let path = store
            .flush()
            .await?
            .expect("the unrelated row must still publish");

        // The ambiguous oid appears in the object in NEITHER form.
        let rows = store.read_segment(&path).await?;
        assert!(
            !rows.iter().any(|r| r.oid == "k"),
            "the ambiguous oid must not be written in either form; got {:?}",
            rows.iter().map(|r| r.oid.as_str()).collect::<Vec<_>>()
        );
        assert!(
            rows.iter().any(|r| r.oid == "other"),
            "while the unambiguous row is persisted as usual"
        );

        // And nothing about it was discarded: the row is still resident, the
        // tombstone still set, so truncation still refuses.
        assert!(
            store.memtable.contains_key("k"),
            "the acknowledged INSERT must still exist — it is durable nowhere else"
        );
        assert!(
            store.tombstones.contains_key("k"),
            "and the DELETE must still be pending — it reached no object"
        );
        let err = RecordStore::min_unflushed_lsn(&store)
            .await
            .expect_err("an unresolved oid must keep truncation fail-closed");
        assert!(
            err.to_string().contains("not yet persisted into a segment"),
            "got: {err}"
        );

        // A later write to that oid is what resolves it: `upsert_record` clears
        // the tombstone, so the next flush persists the row normally.
        RecordStore::upsert_record_at_lsn(&store, record("k", "v3"), 10).await?;
        let path2 = store.flush().await?.expect("the resolved row must publish");
        let rows2 = store.read_segment(&path2).await?;
        let k = rows2
            .iter()
            .find(|r| r.oid == "k")
            .expect("the resolved row must now be in the object");
        assert!(status_is(k, "v3"), "with its latest value");
        assert_eq!(
            RecordStore::min_unflushed_lsn(&store).await.ok(),
            Some(None),
            "and truncation is computable again once nothing is unresolved"
        );
        Ok(())
    }

    /// A flush future DROPPED mid-PUT must also fail truncation closed.
    ///
    /// This is the case an error-path flag cannot see, and the reason the counter
    /// is raised BEFORE the write rather than set on `Err`: a cancelled request
    /// task, a `tokio::time::timeout`, or an aborted `JoinHandle` drops the
    /// future inside `write_if_absent`, so nothing is returned and NO code after
    /// the `await` runs — while the object may well have landed. Setting the
    /// counter only on `Err` leaves it at 0 here, `min_unflushed_lsn` answers
    /// "no constraint", and slice 2b discards a DELETE whose row the orphan still
    /// holds live.
    ///
    /// `BarrierFs` parks the first write so the abort lands strictly inside the
    /// PUT window.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_flush_cancelled_mid_put_fails_truncation_closed() -> Result<()> {
        let dir = tempfile::tempdir().expect("tempdir");
        let base = dir.path().to_string_lossy().to_string();
        std::mem::forget(dir);

        let reached = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let fs = Arc::new(BarrierFs {
            inner: LocalFileSystem::new(LocalConfig::default())
                .await
                .expect("local filesystem"),
            reached: reached.clone(),
            release: release.clone(),
            armed: std::sync::atomic::AtomicBool::new(true),
            fail_writes: std::sync::atomic::AtomicBool::new(false),
            park_reads: std::sync::atomic::AtomicBool::new(false),
        });
        let store = Arc::new(
            SpillRecordStorage::with_flush_threshold(fs, base, None).with_tenant("tenant-a"),
        );
        RecordStore::upsert_record_at_lsn(store.as_ref(), record("k", "open"), 7).await?;

        // Park a flush inside `write_if_absent`, then abort it there. `release`
        // is never signalled, so the future is dropped mid-PUT.
        let flushing = {
            let store = store.clone();
            tokio::spawn(async move { store.flush().await.map(|_| ()) })
        };
        reached.notified().await;
        flushing.abort();
        assert!(
            flushing.await.is_err(),
            "the task must have been cancelled, not completed"
        );

        let err = RecordStore::min_unflushed_lsn(store.as_ref())
            .await
            .expect_err("a PUT of unknown outcome must refuse truncation");
        assert!(
            err.to_string().contains("unknown outcome"),
            "the error must name the cause; got: {err}"
        );

        // A LATER SUCCESSFUL FLUSH MUST NOT CLEAR THE SUSPICION. This is what
        // makes the counter a counter: a success lowers its OWN raise
        // (`saturating_sub(1)`), it does not reset the field. Replacing that with
        // `store(0)` passes every other test in this file, because no other test
        // performs a second successful flush while the count is raised — and it
        // re-opens TD-USUB-18 exactly: flush #1 cancelled mid-PUT leaves a
        // possible orphan, flush #2 succeeds, truncation is permitted, and slice
        // 2b discards a DELETE whose row the unlisted orphan still holds live.
        store
            .upsert_record(record("later", "open"))
            .await
            .expect("a later write must still be accepted");
        store
            .flush()
            .await
            .expect("and a later flush must still succeed");
        let err = RecordStore::min_unflushed_lsn(store.as_ref())
            .await
            .expect_err("the earlier unresolved PUT must still refuse truncation");
        assert!(
            err.to_string().contains("unknown outcome"),
            "a successful flush must lower only its own raise, not reset the counter; got: {err}"
        );
        Ok(())
    }

    /// F3: a segment write that fails may have left an orphan this store does not
    /// list, which silently disables tombstone recording — so truncation must
    /// refuse until the prefix is reconciled.
    #[tokio::test]
    async fn a_failed_write_fails_truncation_closed_until_purge() -> Result<()> {
        let dir = tempfile::tempdir().expect("tempdir");
        let base = dir.path().to_string_lossy().to_string();
        std::mem::forget(dir);
        let failing = Arc::new(BarrierFs::failing().await);
        let store = SpillRecordStorage::with_flush_threshold(failing.clone(), base, None)
            .with_tenant("tenant-a");
        // `_at_lsn`, so the row is TRACKED: an untracked resident row fails
        // `min_unflushed_lsn` closed on its own pre-existing arm (#1950), which
        // would mask the one thing this test is about.
        RecordStore::upsert_record_at_lsn(&store, record("k", "open"), 7).await?;
        assert!(
            store.flush().await.is_err(),
            "the write is rigged to fail, so the flush must fail"
        );

        let err = RecordStore::min_unflushed_lsn(&store)
            .await
            .expect_err("a possible orphan must refuse truncation");
        assert!(
            err.to_string().contains("may have left an object"),
            "the error must name the cause; got: {err}"
        );

        // Purge reconciles the prefix by deleting it, which is the one path that
        // may clear the flag.
        failing
            .fail_writes
            .store(false, std::sync::atomic::Ordering::SeqCst);
        RecordStore::purge_durable_objects(&store).await?;
        // The row is still resident and tracked, so the answer is its LSN — the
        // orphan refusal is gone and no OTHER arm has silently taken its place,
        // which `is_ok()` alone would not establish.
        assert_eq!(
            RecordStore::min_unflushed_lsn(&store).await.ok(),
            Some(Some(7)),
            "after a purge the prefix is reconciled, so truncation is computable again"
        );
        Ok(())
    }

    /// A segment that mixes props-carrying resident rows with a synthesised
    /// (propless) tombstone must encode, and must read back with both intact.
    ///
    /// Untested by construction until now: every other tombstone test here is
    /// tombstone-ONLY, so the schema union of a propless record against rows that
    /// carry props was never exercised. It matters more than it looks — a failure
    /// in `infer_proxima_schema`/`proxima_records_to_record_batch_with_system_columns`
    /// happens AFTER the tombstone snapshot and propagates through
    /// `upsert_record`'s `?`, so it would surface as "every write to this
    /// partition fails", not as "one flush failed".
    #[tokio::test]
    async fn a_segment_mixing_props_rows_and_a_tombstone_round_trips_both() -> Result<()> {
        let (fs, base) = fs_and_base().await;
        let store = SpillRecordStorage::with_flush_threshold(fs.clone(), base.clone(), None)
            .with_tenant("tenant-a");

        // Flush once so a later DELETE records a tombstone rather than just
        // removing a resident row.
        store.upsert_record(record("gone", "open")).await?;
        store.flush().await?;
        store
            .delete_record(&RecordKey::new("gone".to_string()))
            .await?;

        // Now a flush whose segment carries BOTH: a props-bearing resident and
        // the propless synthesised tombstone.
        store.upsert_record(record("kept", "open")).await?;
        let path = store
            .flush()
            .await?
            .expect("a flush with a resident and a tombstone must publish");

        let rows = store.read_segment(&path).await?;
        assert_eq!(rows.len(), 2, "both records must be in the one segment");
        let kept = rows
            .iter()
            .find(|r| r.oid == "kept")
            .expect("the resident row must survive the mixed encode");
        assert!(
            status_is(kept, "open"),
            "and keep its props — a schema union that dropped them would be silent"
        );
        let tomb = rows
            .iter()
            .find(|r| r.oid == "gone")
            .expect("the tombstone must survive the mixed encode");
        assert!(
            tomb.is_dead(now_ns()),
            "and still read as dead via the canonical predicate"
        );

        // And the read surface agrees: one live row, the deleted one absent.
        let live = RecordScan::scan_records(&store, 100).await?;
        assert_eq!(live.len(), 1);
        assert_eq!(live[0].oid, "kept");
        Ok(())
    }

    /// `min_unflushed_lsn` fails closed while a tombstone is memory-only and
    /// releases once it is durable — with NO change to that function.
    ///
    /// That is the point: clearing persisted tombstones post-commit makes
    /// "present in the set" mean exactly "not yet durable", so the existing
    /// fail-closed arm already expresses the right rule.
    #[tokio::test]
    async fn min_unflushed_lsn_releases_once_the_tombstone_is_durable() -> Result<()> {
        let (fs, base) = fs_and_base().await;
        let store =
            SpillRecordStorage::with_flush_threshold(fs, base, None).with_tenant("tenant-a");
        store.upsert_record_at_lsn(record("k", "open"), 10).await?;
        store.flush().await?;
        store
            .delete_record(&RecordKey::new("k".to_string()))
            .await?;

        assert!(
            store.min_unflushed_lsn().await.is_err(),
            "a memory-only tombstone must fail closed: the delete is not durable"
        );

        store.flush().await?.expect("tombstone segment");

        assert_eq!(
            store.min_unflushed_lsn().await?,
            None,
            "once the tombstone is durable nothing constrains truncation"
        );
        Ok(())
    }

    /// A delete applied at its WAL LSN retains the WAL from that LSN instead of
    /// refusing: the floor joins the resident rows' minimum, and an untracked
    /// tombstone beside it still refuses.
    #[tokio::test]
    async fn a_tracked_tombstone_is_a_floor_not_a_refusal() -> Result<()> {
        let (fs, base) = fs_and_base().await;
        let store =
            SpillRecordStorage::with_flush_threshold(fs, base, None).with_tenant("tenant-a");
        for (oid, lsn) in [("a", 10), ("b", 11), ("c", 12)] {
            store.upsert_record_at_lsn(record(oid, "open"), lsn).await?;
        }
        store.flush().await?;

        assert!(
            store
                .delete_record_at_lsn(&RecordKey::new("a".to_string()), 20)
                .await?,
            "a live flushed row went away"
        );
        assert_eq!(store.min_unflushed_lsn().await?, Some(20));
        store.upsert_record_at_lsn(record("d", "open"), 30).await?;
        assert_eq!(store.min_unflushed_lsn().await?, Some(20), "min of both");

        // A repeat delete keeps the earliest LSN that reconstructs it.
        store
            .delete_record_at_lsn(&RecordKey::new("a".to_string()), 40)
            .await?;
        assert_eq!(store.min_unflushed_lsn().await?, Some(20));

        store
            .delete_record(&RecordKey::new("b".to_string()))
            .await?;
        assert!(
            store.min_unflushed_lsn().await.is_err(),
            "an untracked tombstone still refuses"
        );

        store.flush().await?.expect("tombstone segment");
        assert_eq!(store.min_unflushed_lsn().await?, None);
        let live: std::collections::BTreeSet<String> = RecordScan::scan_records(&store, 100)
            .await?
            .into_iter()
            .map(|r| r.oid)
            .collect();
        assert_eq!(live, ["c".to_string(), "d".to_string()].into());
        Ok(())
    }

    /// Tombstones count toward the flush threshold, so a delete-only workload
    /// drains to segments too — and each delete still reports the live row it
    /// removed, because the flush runs after the answer.
    #[tokio::test]
    async fn tombstones_count_toward_the_flush_threshold() -> Result<()> {
        let (fs, base) = fs_and_base().await;
        let store =
            SpillRecordStorage::with_flush_threshold(fs, base, Some(3)).with_tenant("tenant-a");
        for (oid, lsn) in [("a", 1), ("b", 2), ("c", 3)] {
            store.upsert_record_at_lsn(record(oid, "open"), lsn).await?;
        }
        assert_eq!(store.segment_count(), 1, "three rows reached the threshold");

        for (oid, lsn) in [("a", 4), ("b", 5)] {
            assert!(
                store
                    .delete_record_at_lsn(&RecordKey::new(oid.to_string()), lsn)
                    .await?
            );
        }
        assert_eq!(
            store.segment_count(),
            1,
            "two tombstones: under the threshold"
        );
        assert_eq!(store.min_unflushed_lsn().await?, Some(4));

        assert!(
            store
                .delete_record_at_lsn(&RecordKey::new("c".to_string()), 6)
                .await?,
            "the third delete removed a live row, flush or not"
        );
        assert_eq!(store.segment_count(), 2, "the third tombstone flushed");
        assert_eq!(store.min_unflushed_lsn().await?, None);
        assert!(RecordScan::scan_records(&store, 100).await?.is_empty());
        Ok(())
    }

    /// An `upsert` of a TOMBSTONED oid landing after the flush snapshot must not
    /// be evicted by that flush.
    ///
    /// This pins the bug this change nearly introduced. The post-commit loop
    /// evicts `memtable[oid]` for everything it iterates, which is sound only
    /// for rows that CAME from the memtable. The first draft appended the
    /// synthesised tombstones to that same list — so an `upsert` of a
    /// tombstoned oid landing after the snapshot (it clears the tombstone and
    /// inserts, and does NOT take `flush_guard`) would have had its fresh row
    /// evicted. A live row, lost.
    ///
    /// **Scope.** This covers the TOMBSTONED oid only — `residents` is empty
    /// here, since `k` was flushed and then deleted. The RESIDENT half (an oid
    /// whose value changes mid-flush) is TD-USUB-15, pinned by
    /// `an_upsert_of_a_resident_oid_during_the_put_is_not_evicted`.
    #[tokio::test]
    async fn an_upsert_of_a_tombstoned_oid_after_the_snapshot_is_not_evicted() -> Result<()> {
        let dir = tempfile::tempdir().expect("tempdir");
        let base = dir.path().to_string_lossy().to_string();
        std::mem::forget(dir);

        let reached = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let fs = Arc::new(BarrierFs {
            inner: LocalFileSystem::new(LocalConfig::default())
                .await
                .expect("local filesystem"),
            reached: reached.clone(),
            release: release.clone(),
            armed: std::sync::atomic::AtomicBool::new(false),
            fail_writes: std::sync::atomic::AtomicBool::new(false),
            park_reads: std::sync::atomic::AtomicBool::new(false),
        });
        let store = Arc::new(
            SpillRecordStorage::with_flush_threshold(fs.clone(), base, None)
                .with_tenant("tenant-a"),
        );

        // Flush a live row, then delete it so a tombstone is pending.
        store.upsert_record(record("k", "v1")).await?;
        store.flush().await?;
        store
            .delete_record(&RecordKey::new("k".to_string()))
            .await?;

        // Arm the barrier so the NEXT write (the tombstone flush) parks.
        fs.armed.store(true, std::sync::atomic::Ordering::SeqCst);
        let flusher = {
            let store = store.clone();
            tokio::spawn(async move { store.flush().await.map(|_| ()) })
        };
        reached.notified().await; // the tombstone flush is parked mid-write

        // Re-insert while the flush is parked: this clears the tombstone and
        // puts a fresh row in the memtable, AFTER the snapshot was taken.
        // `upsert_record` does not take `flush_guard`, so it proceeds.
        store.upsert_record(record("k", "v2")).await?;

        release.notify_one();
        flusher.await.expect("join")?;

        // The fresh row must still be there.
        let got = store
            .get_record(&RecordKey::new("k".to_string()))
            .await?
            .expect("the row re-inserted during the flush must survive");
        assert!(
            status_is(&got, "v2"),
            "and it must be the NEW value, not the flushed one"
        );
        Ok(())
    }

    /// TD-USUB-15: a NEW VALUE for a RESIDENT oid written while the flush is
    /// parked in its PUT must survive the flush, with its own LSN.
    ///
    /// The resident mirror of the tombstoned test above. Before the fix the
    /// post-commit loop evicted by key: `v2` (written after the snapshot, into
    /// no segment) was discarded, reads fell back to the flushed `v1`, and with
    /// nothing resident `min_unflushed_lsn` answered `Ok(None)` — under WAL
    /// truncation, `v2`'s WAL entry would then be discarded too and the row
    /// permanently `v1`. Mutation check: an unconditional
    /// `self.memtable.remove(&resident.record.oid)` in that loop fails all three
    /// assertions.
    #[tokio::test]
    async fn an_upsert_of_a_resident_oid_during_the_put_is_not_evicted() -> Result<()> {
        let dir = tempfile::tempdir().expect("tempdir");
        let base = dir.path().to_string_lossy().to_string();
        std::mem::forget(dir);

        let reached = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let fs = Arc::new(BarrierFs {
            inner: LocalFileSystem::new(LocalConfig::default())
                .await
                .expect("local filesystem"),
            reached: reached.clone(),
            release: release.clone(),
            armed: std::sync::atomic::AtomicBool::new(false),
            fail_writes: std::sync::atomic::AtomicBool::new(false),
            park_reads: std::sync::atomic::AtomicBool::new(false),
        });
        let store = Arc::new(
            SpillRecordStorage::with_flush_threshold(fs.clone(), base, None)
                .with_tenant("tenant-a"),
        );

        RecordStore::upsert_record_at_lsn(store.as_ref(), record("a", "v1"), 10).await?;

        // Park the flush inside its PUT, AFTER it snapshotted `a:v1`.
        fs.armed.store(true, std::sync::atomic::Ordering::SeqCst);
        let flusher = {
            let store = store.clone();
            tokio::spawn(async move { store.flush().await })
        };
        reached.notified().await;

        // `upsert_record` takes no `flush_guard`, so this lands mid-PUT.
        RecordStore::upsert_record_at_lsn(store.as_ref(), record("a", "v2"), 20).await?;

        release.notify_one();
        let path = flusher.await.expect("join")?.expect("the flush publishes");

        // The flushed object holds v1, as snapshotted ...
        let rows = store.read_segment(&path).await?;
        assert!(
            rows.iter().any(|r| r.oid == "a" && status_is(r, "v1")),
            "the segment holds the snapshotted value"
        );
        // ... and v2, which is in no segment, is still resident and served.
        assert_eq!(store.resident_len(), 1, "v2 must stay resident");
        let got = store
            .get_record(&RecordKey::new("a".to_string()))
            .await?
            .expect("the row must still exist");
        assert!(status_is(&got, "v2"), "reads must serve the NEW value");
        // And truncation is still pinned at v2's LSN, not released.
        assert_eq!(
            RecordStore::min_unflushed_lsn(store.as_ref()).await?,
            Some(20),
            "v2's WAL entry is its only durable copy, so it must constrain truncation"
        );

        // The next flush makes v2 durable and releases the constraint.
        store.flush().await?.expect("v2 publishes");
        assert_eq!(store.resident_len(), 0);
        assert_eq!(RecordStore::min_unflushed_lsn(store.as_ref()).await?, None);
        let got = store
            .get_record(&RecordKey::new("a".to_string()))
            .await?
            .expect("row");
        assert!(status_is(&got, "v2"));
        Ok(())
    }

    /// A plain `upsert_record` of a tracked oid keeps the earlier LSN: it is a
    /// lower bound on the new write's own WAL entry, so truncation stays safe —
    /// the behaviour of the separate LSN map this replaced (TD-USUB-15).
    #[tokio::test]
    async fn a_plain_upsert_of_a_tracked_oid_keeps_its_lsn() -> Result<()> {
        let s = store(None).await;
        RecordStore::upsert_record_at_lsn(&s, record("a", "v1"), 7).await?;
        s.upsert_record(record("a", "v2")).await?;
        assert_eq!(RecordStore::min_unflushed_lsn(&s).await?, Some(7));
        // An untracked oid still fails closed.
        s.upsert_record(record("b", "v1")).await?;
        assert!(RecordStore::min_unflushed_lsn(&s).await.is_err());
        Ok(())
    }

    /// TD-USUB-1 item i: a completed purge leaves neither segments nor its
    /// obligation marker behind.
    #[tokio::test]
    async fn a_completed_purge_leaves_no_obligation_marker() -> Result<()> {
        let (fs, base) = fs_and_base().await;
        let store = SpillRecordStorage::with_flush_threshold(fs.clone(), base.clone(), None)
            .with_tenant("tenant-a");
        store.upsert_record(record("a", "v1")).await?;
        store.flush().await?;
        store.upsert_record(record("b", "v1")).await?;
        store.flush().await?;
        assert_eq!(segment_files_on_disk(&base), 2);

        RecordStore::purge_durable_objects(&store).await?;
        assert_eq!(segment_files_on_disk(&base), 0);
        assert!(
            !std::path::Path::new(&base)
                .join(PURGE_OBLIGATION_NAME)
                .exists(),
            "a discharged obligation must not linger"
        );
        Ok(())
    }

    /// TD-USUB-1 item i: a purge interrupted after recording its obligation
    /// (the state a crash or a failed delete leaves) is COMPLETED by the next
    /// store at that prefix before it serves anything — and the recreated
    /// table's own segment, which reuses the first recorded NAME, survives,
    /// because the drain runs before that store can write.
    ///
    /// Mutation check: removing the `drain_purge_obligation` call from
    /// discovery serves the dropped rows `a` and `b`.
    #[tokio::test]
    async fn an_interrupted_purge_is_completed_before_the_next_store_serves() -> Result<()> {
        let (fs, base) = fs_and_base().await;
        let dropped = SpillRecordStorage::with_flush_threshold(fs.clone(), base.clone(), None)
            .with_tenant("tenant-a");
        dropped.upsert_record(record("a", "v1")).await?;
        dropped.flush().await?;
        dropped.upsert_record(record("b", "v1")).await?;
        dropped.flush().await?;
        // The purge recorded its intent, then died before deleting anything.
        let paths: Vec<String> = dropped.segments.read().clone();
        assert_eq!(paths.len(), 2);
        dropped.record_purge_obligation(&paths).await?;
        drop(dropped);

        // The recreated table's store at the same prefix.
        let recreated = SpillRecordStorage::with_flush_threshold(fs.clone(), base.clone(), None)
            .with_tenant("tenant-a");
        for oid in ["a", "b"] {
            assert!(
                recreated
                    .get_record(&RecordKey::new(oid.to_string()))
                    .await?
                    .is_none(),
                "dropped row '{oid}' must not serve in the recreated table"
            );
        }
        assert_eq!(
            segment_files_on_disk(&base),
            0,
            "the recorded paths were deleted"
        );
        assert!(
            !std::path::Path::new(&base)
                .join(PURGE_OBLIGATION_NAME)
                .exists()
        );

        // Its first segment reuses sequence 0 — a name the obligation recorded.
        recreated.upsert_record(record("new", "v1")).await?;
        let path = recreated.flush().await?.expect("publishes");
        assert_eq!(path, paths[0], "the reissued name is one the marker held");
        drop(recreated);

        let next_boot = SpillRecordStorage::with_flush_threshold(fs, base.clone(), None)
            .with_tenant("tenant-a");
        assert!(
            next_boot
                .get_record(&RecordKey::new("new".to_string()))
                .await?
                .is_some(),
            "the recreated table's own segment must survive"
        );
        Ok(())
    }

    /// A damaged marker, or one naming anything but this prefix's own spill
    /// segments, fails closed: the partition refuses to serve and nothing is
    /// deleted.
    #[tokio::test]
    async fn a_damaged_or_foreign_purge_obligation_fails_closed() -> Result<()> {
        for marker in [
            b"{ not json".to_vec(),
            br#"{"version":1,"paths":["/etc/passwd"]}"#.to_vec(),
        ] {
            let (fs, base) = fs_and_base().await;
            let writer = SpillRecordStorage::with_flush_threshold(fs.clone(), base.clone(), None)
                .with_tenant("tenant-a");
            writer.upsert_record(record("a", "v1")).await?;
            writer.flush().await?;
            drop(writer);
            std::fs::write(
                std::path::Path::new(&base).join(PURGE_OBLIGATION_NAME),
                &marker,
            )?;

            let reader = SpillRecordStorage::with_flush_threshold(fs, base.clone(), None)
                .with_tenant("tenant-a");
            assert!(
                reader
                    .get_record(&RecordKey::new("a".to_string()))
                    .await
                    .is_err(),
                "a marker this store cannot trust must refuse service"
            );
            assert_eq!(segment_files_on_disk(&base), 1, "and delete nothing");
        }
        Ok(())
    }

    /// A value the segment schema has no column for is written exactly through
    /// the residual — never as NULL, and no longer held. Inference has no
    /// column type for a DECIMAL prop, so without a catalog schema this row
    /// used to stay in memory pinning the WAL floor until a write supplied one.
    #[tokio::test]
    async fn a_value_inference_cannot_type_is_written_exactly_through_the_residual() -> Result<()> {
        let (fs, base) = fs_and_base().await;
        let store = SpillRecordStorage::with_flush_threshold(fs.clone(), base.clone(), None)
            .with_tenant("tenant-a");
        let price = ProximaTreeNode::Value(proximadb_data_model::ProximaValue::Decimal(
            "12.50".to_string(),
        ));
        let mut priced = record("priced", "open");
        priced.props.insert("price".to_string(), price.clone());
        RecordStore::upsert_record_at_lsn(&store, record("plain", "open"), 1).await?;
        RecordStore::upsert_record_at_lsn(&store, priced, 2).await?;

        store.flush().await?.expect("both rows publish");
        assert_eq!(store.resident_len(), 0, "nothing held");
        assert_eq!(
            RecordStore::min_unflushed_lsn(&store).await.ok(),
            Some(None),
            "both rows are durable"
        );
        let fresh = SpillRecordStorage::with_flush_threshold(fs, base, None);
        let served = fresh
            .get_record(&RecordKey::new("priced".to_string()))
            .await?
            .expect("read back from the segment");
        assert_eq!(served.props.get("price"), Some(&price), "exact, not NULL");
        Ok(())
    }

    /// With the catalog schema the declared types are written — DECIMAL and
    /// TIMESTAMP, which inference cannot produce — and read back exactly, and a
    /// prop the catalog does not list is still written, inferred.
    #[tokio::test]
    async fn a_catalog_schema_writes_typed_columns_and_keeps_unlisted_props() -> Result<()> {
        use proximadb_data_model::{ProximaType, ProximaValue, TimeUnit};
        use proximadb_storage_common::proxima_schema::ProximaColumn;

        let (fs, base) = fs_and_base().await;
        let catalog = ProximaSchema::from_columns(
            "orders".to_string(),
            vec![
                ProximaColumn::new(1, "status", ProximaType::String),
                ProximaColumn::new(
                    2,
                    "price",
                    ProximaType::Decimal {
                        precision: 10,
                        scale: 2,
                    },
                ),
                ProximaColumn::new(3, "at", ProximaType::Timestamp(TimeUnit::Millisecond)),
            ],
            vec![1],
        );
        let store = SpillRecordStorage::with_flush_threshold(fs.clone(), base.clone(), None)
            .with_tenant("tenant-a")
            .with_schema_source(SpillSchemaSource::new(move || Some(catalog.clone())));
        let mut row = record("o1", "open");
        for (key, value) in [
            ("price", ProximaValue::Decimal("12.50".to_string())),
            (
                "at",
                ProximaValue::Timestamp(1_700_000_000_000, TimeUnit::Millisecond),
            ),
            (
                "note",
                ProximaValue::String("not in the catalog".to_string()),
            ),
        ] {
            row.props
                .insert(key.to_string(), ProximaTreeNode::Value(value));
        }
        RecordStore::upsert_record_at_lsn(&store, row.clone(), 1).await?;
        store.flush().await?.expect("publishes");
        assert_eq!(store.resident_len(), 0, "nothing held back");
        assert_eq!(
            RecordStore::min_unflushed_lsn(&store).await.ok(),
            Some(None)
        );

        // A fresh instance (no schema source) reads the segment back exactly.
        let fresh = SpillRecordStorage::with_flush_threshold(fs, base, None);
        let back = fresh
            .get_record(&RecordKey::new("o1".to_string()))
            .await?
            .expect("flushed row");
        for key in ["status", "price", "at", "note"] {
            assert_eq!(back.props.get(key), row.props.get(key), "prop `{key}`");
        }
        Ok(())
    }

    /// A segment is a warehouse-layout Parquet file (ADR-097 S3): written with
    /// `ParquetWritePolicy` — row-group cap, page index, declared sort — and
    /// ordered by oid, so the oid column's row-group min/max is exact. The
    /// policy changes the layout only: every row reads back unchanged.
    #[tokio::test]
    async fn segments_are_written_with_the_warehouse_layout_policy() -> Result<()> {
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
        use parquet::file::reader::{FileReader, SerializedFileReader};
        use parquet::file::serialized_reader::ReadOptionsBuilder;

        let (fs, base) = fs_and_base().await;
        let store = SpillRecordStorage::with_flush_threshold(fs.clone(), base.clone(), None)
            .with_tenant("tenant-a")
            .with_write_policy(ParquetWritePolicy {
                row_group_rows: 4,
                data_page_rows: 2,
                ..ParquetWritePolicy::default()
            });
        // Inserted out of order; the segment must come out sorted.
        let oids = ["k5", "k1", "k9", "k3", "k7", "k2", "k8", "k4", "k6", "k0"];
        for oid in oids {
            RecordStore::upsert_record(&store, record(oid, "open")).await?;
        }
        store.flush().await?.expect("publishes");

        let path = std::fs::read_dir(&base)?
            .flatten()
            .map(|e| e.path())
            .find(|p| is_spill_segment(&p.file_name().unwrap_or_default().to_string_lossy()))
            .expect("one segment on disk");

        let reader = SerializedFileReader::new_with_options(
            std::fs::File::open(&path)?,
            ReadOptionsBuilder::new().with_page_index().build(),
        )?;
        let meta = reader.metadata();
        assert_eq!(meta.num_row_groups(), 3, "10 rows at 4 per row group");
        assert!(
            meta.page_index()
                .is_some_and(|index| index.has_column_indexes()),
            "page index written"
        );
        let oid_column = meta
            .file_metadata()
            .schema_descr()
            .columns()
            .iter()
            .position(|c| c.name() == SYS_COL_OID)
            .expect("oid system column");
        for row_group in meta.row_groups() {
            let sorting = row_group.sorting_columns().expect("sort declared");
            assert_eq!(sorting[0].column_idx as usize, oid_column);
            assert!(!sorting[0].descending);
        }

        let mut written = Vec::new();
        for batch in
            ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(&path)?)?.build()?
        {
            let batch = batch?;
            let column = batch
                .column_by_name(SYS_COL_OID)
                .expect("oid column")
                .as_any()
                .downcast_ref::<arrow::array::StringArray>()
                .expect("utf8 oids");
            written.extend(column.iter().flatten().map(str::to_string));
        }
        let mut sorted = written.clone();
        sorted.sort();
        assert_eq!(written, sorted, "rows are ordered by oid");

        let fresh = SpillRecordStorage::with_flush_threshold(fs, base, None);
        let mut served: Vec<String> = RecordScan::scan_records(&fresh, 100)
            .await?
            .into_iter()
            .map(|r| r.oid)
            .collect();
        served.sort();
        assert_eq!(served, sorted, "every row reads back");
        Ok(())
    }

    /// The explicit untenanted partition persists its deletes, so its
    /// tombstones leave memory and truncation is no longer blocked forever —
    /// while an accidental empty tenant (`with_tenant("")`) still refuses.
    #[tokio::test]
    async fn an_untenanted_partition_persists_its_deletes() -> Result<()> {
        let (fs, base) = fs_and_base().await;
        let store =
            SpillRecordStorage::with_flush_threshold(fs.clone(), base.clone(), None).untenanted();
        let untenanted_record = |oid: &str| ProximaRecord {
            tenant_id: String::new(),
            ..record(oid, "open")
        };
        RecordStore::upsert_record_at_lsn(&store, untenanted_record("k"), 1).await?;
        store.flush().await?;
        store
            .delete_record(&RecordKey::new("k".to_string()))
            .await?;
        RecordStore::upsert_record_at_lsn(&store, untenanted_record("live"), 3).await?;
        store.flush().await?.expect("publishes");

        assert_eq!(
            RecordStore::min_unflushed_lsn(&store).await.ok(),
            Some(None),
            "the delete is durable, so nothing constrains truncation"
        );
        drop(store);

        // A fresh instance over the prefix serves the delete from the segment.
        let fresh = SpillRecordStorage::with_flush_threshold(fs, base, None).untenanted();
        assert!(
            fresh
                .get_record(&RecordKey::new("k".to_string()))
                .await?
                .is_none(),
            "the persisted tombstone suppresses the flushed row"
        );
        assert!(
            fresh
                .get_record(&RecordKey::new("live".to_string()))
                .await?
                .is_some()
        );
        Ok(())
    }

    /// Default (no threshold) never writes a segment — enabling nothing changes
    /// nothing, so the shipped behaviour is the plain memtable's.
    #[tokio::test]
    async fn default_never_flushes() -> Result<()> {
        let s = store(None).await;
        for i in 0..50 {
            s.upsert_record(record(&format!("o{i}"), "open")).await?;
        }
        assert_eq!(s.segment_count(), 0);
        assert_eq!(s.resident_len(), 50);
        assert_eq!(s.scan_records(usize::MAX).await?.len(), 50);
        Ok(())
    }

    /// TWO stores at the SAME base path must not destroy each other's segments.
    ///
    /// This is the shape the partition factory now creates: `base_path` is a pure
    /// function of `(tenant, collection)`, so a restart — or a
    /// `drop_partition_state` eviction followed by the next access — builds a
    /// second store over the first one's objects with its counter back at 0.
    /// A store that did not resume its counter would re-issue sequence 0, and
    /// the first store's durable rows would be gone — silently, if the write
    /// were an unconditional overwrite. Two things now prevent that: the resumed
    /// counter makes the name fresh, and `write_if_absent` fails loudly if that
    /// reasoning is ever wrong. (This doc previously described the superseded
    /// `spill-{uuid}-{seq:010}` naming and a `write` with `options: None`;
    /// neither exists any more.)
    ///
    /// Asserts the observable property (both stores' segments survive and stay
    /// readable), not the file-naming scheme, so a different uniqueness strategy
    /// still passes.
    #[tokio::test]
    async fn two_stores_sharing_a_base_path_do_not_overwrite_segments() -> Result<()> {
        let dir = tempfile::tempdir().expect("tempdir");
        let shared = dir.path().to_string_lossy().to_string();
        std::mem::forget(dir);
        let fs = Arc::new(
            LocalFileSystem::new(LocalConfig::default())
                .await
                .expect("local filesystem"),
        );

        let first = SpillRecordStorage::with_flush_threshold(fs.clone(), shared.clone(), Some(2));
        for i in 0..4 {
            first
                .upsert_record(record(&format!("a{i}"), "open"))
                .await?;
        }
        assert!(first.segment_count() > 0, "first store must have flushed");
        let first_rows = first.scan_records(usize::MAX).await?.len();

        // A SECOND store over the same path, counter back at 0.
        let second = SpillRecordStorage::with_flush_threshold(fs, shared, Some(2));
        for i in 0..4 {
            second
                .upsert_record(record(&format!("b{i}"), "open"))
                .await?;
        }
        assert!(second.segment_count() > 0, "second store must have flushed");

        // The first store's rows must still be readable: its segments were not
        // clobbered by the second store's writes.
        assert_eq!(
            first.scan_records(usize::MAX).await?.len(),
            first_rows,
            "the second store overwrote the first store's segments"
        );
        Ok(())
    }

    /// A partition's base path does NOT exist before its first flush, and a
    /// local-filesystem backend will not create it on write.
    ///
    /// Every other test here uses `store()`, which hands over a `tempdir()` the
    /// harness already created — so they exercise the flush mechanism while
    /// never exercising the path a real caller supplies. This one points the
    /// store at a nested path that does not exist, which is what the partition
    /// factory produces (`…/{tenant}/{collection}`), and is the shape that
    /// failed when slice 2a was first wired behind it.
    #[tokio::test]
    async fn flush_creates_a_base_path_that_does_not_exist_yet() -> Result<()> {
        let dir = tempfile::tempdir().expect("tempdir");
        let nested = format!(
            "{}/tenant-a/orders",
            dir.path().to_string_lossy().trim_end_matches('/')
        );
        std::mem::forget(dir);
        assert!(
            !std::path::Path::new(&nested).exists(),
            "precondition: the partition path must NOT exist yet"
        );

        let fs = LocalFileSystem::new(LocalConfig::default())
            .await
            .expect("local filesystem");
        let s = SpillRecordStorage::with_flush_threshold(Arc::new(fs), nested, Some(2));

        for i in 0..6 {
            s.upsert_record(record(&format!("o{i}"), "open")).await?;
        }

        assert!(s.segment_count() > 0, "the store must have flushed");
        assert_eq!(
            s.scan_records(usize::MAX).await?.len(),
            6,
            "every row must survive a flush into a freshly created directory"
        );
        Ok(())
    }

    /// Flushing bounds RESIDENT memory while every row stays readable — the
    /// actual point of the slice.
    #[tokio::test]
    async fn flush_bounds_residency_without_losing_rows() -> Result<()> {
        let s = store(Some(10)).await;
        for i in 0..35 {
            s.upsert_record(record(&format!("o{i:02}"), "open")).await?;
        }
        assert!(
            s.segment_count() >= 3,
            "expected flushes, got {}",
            s.segment_count()
        );
        assert!(
            s.resident_len() < 10,
            "resident set must stay under the threshold, got {}",
            s.resident_len()
        );

        let all = s.scan_records(usize::MAX).await?;
        assert_eq!(
            all.len(),
            35,
            "every row must still be visible after flushing"
        );
        for i in 0..35 {
            let oid = format!("o{i:02}");
            assert!(
                s.get_record(&RecordKey::new(oid.clone())).await?.is_some(),
                "flushed row {oid} must still be fetchable"
            );
        }
        Ok(())
    }

    /// **The resurrection test.** Deleting a row that has already been flushed
    /// must keep it deleted — the segment is immutable, so only a tombstone can
    /// suppress it. This is the failure TD-USUB-11's `valid_to_ns` round trip and
    /// this tombstone set exist to prevent.
    #[tokio::test]
    async fn delete_after_flush_does_not_resurrect() -> Result<()> {
        let s = store(Some(4)).await;
        for i in 0..8 {
            s.upsert_record(record(&format!("o{i}"), "open")).await?;
        }
        assert!(
            s.segment_count() >= 1,
            "row must actually have been flushed"
        );

        let key = RecordKey::new("o1".to_string());
        assert!(
            s.get_record(&key).await?.is_some(),
            "precondition: o1 is live"
        );
        assert!(
            s.delete_record(&key).await?,
            "deleting a flushed row reports true"
        );

        assert!(
            s.get_record(&key).await?.is_none(),
            "a deleted flushed row must NOT come back from the segment"
        );
        let all = s.scan_records(usize::MAX).await?;
        assert!(
            !all.iter().any(|r| r.oid == "o1"),
            "scan must not resurrect the deleted row"
        );
        assert_eq!(all.len(), 7);

        // Deleting again reports false — there is no longer a live row.
        assert!(!s.delete_record(&key).await?);
        Ok(())
    }

    /// `scan_view` lists each part where a reader merging them itself needs it:
    /// flushed rows behind a segment path, newer writes resident, and a delete of
    /// a flushed row as a memory tombstone until a flush persists it — after
    /// which it is only in the newest segment, as a dead row.
    #[tokio::test]
    async fn scan_view_exposes_segments_residents_and_tombstones() -> Result<()> {
        let s = store(None).await.with_tenant("tenant-a");
        s.upsert_record(record("a", "open")).await?;
        s.upsert_record(record("b", "open")).await?;
        let first = s.flush().await?.expect("segment 1");
        s.delete_record(&RecordKey::new("a".to_string())).await?;
        s.upsert_record(record("c", "open")).await?;

        let view = RecordScan::scan_view(&s).await?;
        assert_eq!(view.segments, vec![first.clone()]);
        let resident: Vec<&str> = view.resident.iter().map(|r| r.oid.as_str()).collect();
        assert_eq!(resident, ["c"]);
        assert_eq!(view.tombstones, ["a"]);

        let second = s.flush().await?.expect("segment 2");
        let view = RecordScan::scan_view(&s).await?;
        assert_eq!(view.segments, vec![first, second.clone()], "oldest first");
        assert!(view.resident.is_empty() && view.tombstones.is_empty());
        let newest = s.read_segment(&second).await?;
        assert!(
            newest.iter().any(|r| r.oid == "a" && r.is_dead(now_ns())),
            "the delete now lives in the newest segment"
        );
        Ok(())
    }

    /// A tombstone has no props, so under a catalog schema with a NOT NULL
    /// column (any primary key) its segment row is NULL there. The flush that
    /// persists it must still succeed — it runs inside the DELETE or INSERT whose
    /// write crossed the threshold, so failing it fails that statement.
    #[tokio::test]
    async fn a_tombstone_flushes_under_a_catalog_schema_with_a_not_null_column() -> Result<()> {
        let mut status = proximadb_storage_common::proxima_schema::ProximaColumn::new(
            1,
            "status",
            proximadb_data_model::ProximaType::String,
        );
        status.nullable = false;
        let schema = ProximaSchema::from_columns("orders".to_string(), vec![status], vec![1]);
        let s = store(None)
            .await
            .with_tenant("tenant-a")
            .with_schema_source(SpillSchemaSource::new(move || Some(schema.clone())));
        s.upsert_record(record("a", "open")).await?;
        s.upsert_record(record("b", "open")).await?;
        s.flush().await?.expect("rows flushed");
        s.delete_record(&RecordKey::new("a".to_string())).await?;
        s.flush().await?.expect("the tombstone flushes");
        let oids: Vec<String> = s
            .scan_records(usize::MAX)
            .await?
            .into_iter()
            .map(|r| r.oid)
            .collect();
        assert_eq!(oids, ["b"]);
        Ok(())
    }

    /// Re-inserting a deleted oid must clear the tombstone, or the new row would
    /// stay invisible behind the suppression of the old one.
    #[tokio::test]
    async fn reinsert_after_delete_clears_the_tombstone() -> Result<()> {
        let s = store(Some(4)).await;
        for i in 0..8 {
            s.upsert_record(record(&format!("o{i}"), "open")).await?;
        }
        let key = RecordKey::new("o1".to_string());
        assert!(s.delete_record(&key).await?);
        assert!(s.get_record(&key).await?.is_none());

        s.upsert_record(record("o1", "reopened")).await?;
        let back = s
            .get_record(&key)
            .await?
            .expect("re-inserted row must be visible");
        assert!(matches!(
            back.props.get("status"),
            Some(ProximaTreeNode::Value(proximadb_data_model::ProximaValue::String(s))) if s == "reopened"
        ));
        Ok(())
    }

    /// The memtable is strictly newer than any segment, so an update after a
    /// flush must shadow the stale segment copy — never merge behind it.
    #[tokio::test]
    async fn update_after_flush_shadows_the_segment_copy() -> Result<()> {
        let s = store(Some(4)).await;
        for i in 0..4 {
            s.upsert_record(record(&format!("o{i}"), "open")).await?;
        }
        assert_eq!(s.segment_count(), 1);
        assert_eq!(s.resident_len(), 0);

        s.upsert_record(record("o0", "closed")).await?;
        let got = s
            .get_record(&RecordKey::new("o0".to_string()))
            .await?
            .unwrap();
        assert!(
            matches!(
                got.props.get("status"),
                Some(ProximaTreeNode::Value(proximadb_data_model::ProximaValue::String(v))) if v == "closed"
            ),
            "the newer resident value must win over the flushed one"
        );

        // And exactly once in a scan — no duplicate from the segment.
        let all = s.scan_records(usize::MAX).await?;
        assert_eq!(all.iter().filter(|r| r.oid == "o0").count(), 1);
        assert_eq!(all.len(), 4);
        Ok(())
    }

    /// **The UNIQUE/PK trap.** `ensure_unique_index_built` builds duplicate-key
    /// enforcement by SCANNING the partition store. If a flushed row vanished
    /// from `scan_records`, duplicate detection would silently stop working — so
    /// the scan must return flushed rows, and this asserts it at the exact shape
    /// the index builder relies on.
    #[tokio::test]
    async fn scan_returns_flushed_rows_so_unique_enforcement_still_sees_them() -> Result<()> {
        let s = store(Some(5)).await;
        for i in 0..20 {
            s.upsert_record(record(&format!("o{i:02}"), "open")).await?;
        }
        assert!(s.segment_count() >= 3);
        assert!(s.resident_len() < 5, "most rows are no longer resident");

        // The index builder's shape: one unbounded scan must yield every oid.
        let scanned = s.scan_records(usize::MAX).await?;
        let mut oids: Vec<&str> = scanned.iter().map(|r| r.oid.as_str()).collect();
        oids.sort_unstable();
        let expected: Vec<String> = (0..20).map(|i| format!("o{i:02}")).collect();
        assert_eq!(
            oids,
            expected.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
            "a scan that misses flushed rows would silently break UNIQUE/PK enforcement"
        );
        Ok(())
    }

    /// Identity and tenant survive the flush round trip — the fidelity TD-USUB-11
    /// added the system columns for, exercised end-to-end through a real segment.
    #[tokio::test]
    async fn flushed_rows_keep_identity_and_tenant() -> Result<()> {
        let s = store(Some(2)).await;
        s.upsert_record(record("order-7", "open")).await?;
        s.upsert_record(record("order-8", "open")).await?;
        assert_eq!(s.segment_count(), 1);

        let got = s
            .get_record(&RecordKey::new("order-7".to_string()))
            .await?
            .expect("flushed row must be fetchable");
        assert_eq!(
            got.oid, "order-7",
            "oid must survive the segment round trip"
        );
        assert_eq!(got.tenant_id, "tenant-a", "tenant must survive it too");
        Ok(())
    }

    /// Default ON; `0`/`off` disables; an invalid threshold keeps the default,
    /// never "flush on every write".
    #[test]
    fn the_threshold_defaults_on_and_never_reads_a_typo_as_flush_every_write() {
        let default = crate::services::storage_format::DEFAULT_SPILL_MAX_RESIDENT as usize;
        // SAFETY: single-threaded unit test mutating process env, cleared below.
        unsafe { std::env::remove_var(SPILL_MAX_RESIDENT_ENV) };
        assert_eq!(configured_flush_threshold(), Some(default), "unset");
        for off in ["0", "off"] {
            unsafe { std::env::set_var(SPILL_MAX_RESIDENT_ENV, off) };
            assert_eq!(configured_flush_threshold(), None, "{off:?}");
        }
        for bad in ["-1", "abc", ""] {
            unsafe { std::env::set_var(SPILL_MAX_RESIDENT_ENV, bad) };
            assert_eq!(configured_flush_threshold(), Some(default), "{bad:?}");
        }
        unsafe { std::env::set_var(SPILL_MAX_RESIDENT_ENV, "256") };
        assert_eq!(configured_flush_threshold(), Some(256));
        unsafe { std::env::remove_var(SPILL_MAX_RESIDENT_ENV) };
    }
    /// Pins the NAME FORMAT: a lexicographic sort of segment names equals their
    /// numeric order.
    ///
    /// Note what this does not claim. Discovery sorts numerically on the parsed
    /// sequence, so today's ordering does not depend on the padding — an earlier
    /// version of this comment said it did, which was false of the shipped code.
    /// The fixed width is load-bearing for `parse_spill_seq`, which rejects any
    /// other width, and this test keeps the names correct for any future
    /// consumer that orders a listing directly. It fails if
    /// `spill_segment_name` stops padding.
    #[test]
    fn segment_names_sort_in_sequence_order() {
        let seqs: Vec<u64> = (0..40).chain([255, 256, 4095, 4096, u64::MAX]).collect();
        let names: Vec<String> = seqs.iter().map(|q| spill_segment_name(*q)).collect();
        let mut sorted = names.clone();
        sorted.sort();
        assert_eq!(
            sorted, names,
            "lexicographic order of segment names must equal sequence order"
        );
    }

    /// `parse_spill_seq` is the strict counterpart of the permissive
    /// `is_spill_segment`, and the asymmetry is the point: purge must reclaim the
    /// legacy nonce-shaped name, while discovery must refuse to assign it an
    /// order it does not carry.
    #[test]
    fn segment_names_round_trip_and_reject_non_canonical() {
        for seq in [0u64, 1, 9, 10, 16, 255, 4096, u64::MAX] {
            let name = spill_segment_name(seq);
            assert_eq!(parse_spill_seq(&name), Some(seq), "{name} must round-trip");
            assert!(
                is_spill_segment(&name),
                "{name} must match the purge filter"
            );
            assert_eq!(
                parse_spill_seq(&format!("tenant/coll/{name}")),
                Some(seq),
                "a full path must parse by its final component"
            );
        }

        for bad in [
            "spill-9.parquet",                 // unpadded
            "spill-000000000000000.parquet",   // 15 digits
            "spill-00000000000000000.parquet", // 17 digits
            "spill-.parquet",                  // no sequence
            "spill-zzzzzzzzzzzzzzzz.parquet",  // not hex
            "other-0000000000000001.parquet",  // not our prefix
            "spill-0000000000000001.txt",      // not our extension
            "spill-00000000000000FF.parquet",  // uppercase: not injective
            "spill-00000000000000Ff.parquet",  // mixed case
            // `from_str_radix` accepts a leading sign, so a name outside the
            // `[0-9a-f]` alphabet could claim a sequence another name already
            // owns. `+` also sorts BEFORE `0`, so it breaks the ordering
            // property too. An earlier guard rejected uppercase and stopped
            // there, which did not deliver the injectivity it claimed.
            "spill-+00000000000000f.parquet", // leading plus: parses to 15
            "spill-+000000000000000.parquet", // leading plus: parses to 0
            "spill--00000000000000f.parquet", // leading minus
            "spill- 00000000000000f.parquet", // leading space
            "spill-0x0000000000000f.parquet", // radix prefix
            "spill-0000000000000_0f.parquet", // underscore separator
        ] {
            assert_eq!(parse_spill_seq(bad), None, "{bad} must not parse");
        }

        // The property those rejections exist for: no two accepted names may
        // claim one sequence. Checked directly, because an earlier guard
        // satisfied its own tests while failing this.
        for seq in [0u64, 15, 255, 4096, u64::MAX] {
            let canonical = spill_segment_name(seq);
            for candidate in [
                format!("spill-+{:015x}.parquet", seq),
                format!("spill-{:015X}.parquet", seq),
                format!("spill-{:016X}.parquet", seq),
            ] {
                if candidate == canonical {
                    continue;
                }
                assert_ne!(
                    parse_spill_seq(&candidate),
                    Some(seq),
                    "{candidate} must not claim the sequence {canonical} owns"
                );
            }
        }

        // The legacy nonce shape: still reclaimable by purge, never orderable.
        let legacy = "spill-deadbeefcafe-0000000001.parquet";
        assert!(
            is_spill_segment(legacy),
            "purge must still reclaim a legacy-named segment or DROP leaks it"
        );
        assert_eq!(
            parse_spill_seq(legacy),
            None,
            "a nonce-named segment carries no recoverable order"
        );
    }

    /// Build a filesystem over a fresh leaked tempdir, returning both.
    async fn fs_and_base() -> (Arc<dyn FileSystem>, String) {
        let dir = tempfile::tempdir().expect("tempdir");
        let base = dir.path().to_string_lossy().to_string();
        std::mem::forget(dir);
        let fs = LocalFileSystem::new(LocalConfig::default())
            .await
            .expect("local filesystem");
        (Arc::new(fs) as Arc<dyn FileSystem>, base)
    }

    fn status_is(record: &ProximaRecord, expected: &str) -> bool {
        matches!(
            record.props.get("status"),
            Some(ProximaTreeNode::Value(proximadb_data_model::ProximaValue::String(v)))
                if v == expected
        )
    }

    /// A store built over a prefix an earlier instance wrote serves that
    /// instance's rows, and resolves a key to the value in the NEWEST segment.
    ///
    /// Asserting the newest value — not merely the row count — is what makes
    /// this a test of recovered ORDER rather than recovered membership. Reverse
    /// the sort and the row count still passes while `k` reads `old`.
    #[tokio::test]
    async fn discovery_recovers_segment_set_and_order() -> Result<()> {
        let (fs, base) = fs_and_base().await;

        let first = SpillRecordStorage::with_flush_threshold(fs.clone(), base.clone(), None);
        first.upsert_record(record("k", "old")).await?;
        first.upsert_record(record("p", "keep")).await?;
        first.flush().await?;
        first.upsert_record(record("k", "new")).await?;
        first.flush().await?;
        assert_eq!(first.segment_count(), 2, "two segments are needed to order");
        drop(first);

        // A second instance with nothing in memory: everything it serves came
        // from discovery.
        let second = SpillRecordStorage::with_flush_threshold(fs, base, None);
        let got = second
            .get_record(&RecordKey::new("k".to_string()))
            .await?
            .expect("a flushed row must be visible to a new instance");
        assert!(
            status_is(&got, "new"),
            "get_record must resolve to the newest segment's value"
        );

        let all = second.scan_records(usize::MAX).await?;
        assert_eq!(all.len(), 2, "the merge must dedup `k` across segments");
        let merged_k = all
            .iter()
            .find(|r| r.oid == "k")
            .expect("`k` must survive the merge");
        assert!(
            status_is(merged_k, "new"),
            "the merge must take the newest segment's value for `k`"
        );
        Ok(())
    }

    /// Discovery resumes `next_segment` past every durable segment, so a second
    /// instance's first flush cannot reuse a live name.
    ///
    /// This is the guarantee the removed per-instance UUID nonce used to buy.
    /// Break the resume and this fails either way: `write_if_absent` rejects the
    /// duplicate name (loud), or — if that backstop were also removed — the
    /// first instance's rows vanish from the third instance's merge (silent).
    #[tokio::test]
    async fn discovery_resumes_the_sequence_across_instances() -> Result<()> {
        let (fs, base) = fs_and_base().await;

        let first = SpillRecordStorage::with_flush_threshold(fs.clone(), base.clone(), None);
        first.upsert_record(record("a0", "open")).await?;
        first.upsert_record(record("a1", "open")).await?;
        first.flush().await?;
        drop(first);

        let second = SpillRecordStorage::with_flush_threshold(fs.clone(), base.clone(), None);
        second.upsert_record(record("b0", "open")).await?;
        second.flush().await?;
        assert_eq!(
            second.segment_count(),
            2,
            "the second instance must have discovered the first's segment \
             alongside its own"
        );
        drop(second);

        let third = SpillRecordStorage::with_flush_threshold(fs, base.clone(), None);
        let all = third.scan_records(usize::MAX).await?;
        let mut oids: Vec<String> = all.into_iter().map(|r| r.oid).collect();
        oids.sort();
        assert_eq!(
            oids,
            vec!["a0".to_string(), "a1".to_string(), "b0".to_string()],
            "no instance's segment may be clobbered by a later one"
        );
        assert_eq!(
            segment_files_on_disk(&base),
            2,
            "two distinct objects must exist on disk"
        );
        Ok(())
    }

    /// A segment-shaped object whose name carries no sequence must make the
    /// partition FAIL rather than serve the rest of the set.
    ///
    /// Skipping it would be silently wrong twice over: rows held only in that
    /// segment read as absent, and `delete_record` would see a shorter segment
    /// list and could skip a tombstone it needs. Order cannot be established
    /// over a set with an unplaceable member, so the store refuses to serve.
    #[tokio::test]
    async fn discovery_fails_closed_on_an_unrecognized_segment_name() -> Result<()> {
        let (fs, base) = fs_and_base().await;

        let first = SpillRecordStorage::with_flush_threshold(fs.clone(), base.clone(), None);
        first.upsert_record(record("k", "old")).await?;
        first.flush().await?;
        drop(first);

        // An object under our prefix that `is_spill_segment` claims but
        // `parse_spill_seq` cannot place — e.g. one written by the superseded
        // nonce scheme.
        std::fs::write(
            format!(
                "{}/spill-deadbeefcafe-0000000001.parquet",
                base.trim_end_matches('/')
            ),
            b"not a parquet file",
        )
        .expect("write unparseable segment");

        let second = SpillRecordStorage::with_flush_threshold(fs, base, None);
        let err = second
            .scan_records(usize::MAX)
            .await
            .expect_err("an unplaceable segment must fail the read, not be skipped");
        let msg = err.to_string();
        assert!(
            msg.contains("unrecognized name"),
            "the error must name the cause; got: {msg}"
        );
        Ok(())
    }

    /// The resurrection guard for the `delete_record` call site.
    ///
    /// `delete_record` decides whether to record a tombstone from
    /// `!segments.is_empty()`. A delete that is a new instance's FIRST operation
    /// would, without discovery ahead of it, see an empty segment list, skip the
    /// tombstone, and then a later read would discover the flushed copy and
    /// serve the deleted row. Remove `ensure_discovered` from `delete_record`
    /// and this test fails.
    #[tokio::test]
    async fn a_delete_as_the_first_touch_still_suppresses_a_flushed_row() -> Result<()> {
        let (fs, base) = fs_and_base().await;

        let first = SpillRecordStorage::with_flush_threshold(fs.clone(), base.clone(), None);
        first.upsert_record(record("k", "old")).await?;
        first.upsert_record(record("p", "keep")).await?;
        first.flush().await?;
        drop(first);

        let second = SpillRecordStorage::with_flush_threshold(fs, base, None);
        // FIRST operation on this instance is the delete — nothing has read, so
        // nothing else could have populated the segment list.
        //
        // The return value is checked LAST, deliberately. Asserting it here
        // would short-circuit the run on a weaker symptom ("reported it removed
        // nothing") and the test would never reach the claim it is named for.
        let reported_removal = second
            .delete_record(&RecordKey::new("k".to_string()))
            .await?;

        assert!(
            second
                .get_record(&RecordKey::new("k".to_string()))
                .await?
                .is_none(),
            "the deleted row must not come back from the segment"
        );
        let survivors: Vec<String> = second
            .scan_records(usize::MAX)
            .await?
            .into_iter()
            .map(|r| r.oid)
            .collect();
        assert_eq!(
            survivors,
            vec!["p".to_string()],
            "only the untouched row may survive the merge"
        );
        assert!(
            reported_removal,
            "deleting a flushed row must also report that it removed something"
        );
        Ok(())
    }
    /// A sequence read from a FILENAME must not overflow when resumed.
    ///
    /// `spill-ffffffffffffffff.parquet` is a well-formed name carrying
    /// `u64::MAX`, so a naive `seq + 1` panics in debug and WRAPS in release —
    /// and a wrap resumes at 0, straight onto live segment names. Exhaustion is
    /// an explicit refusal instead (mandates #1 and #4).
    #[tokio::test]
    async fn discovery_refuses_an_exhausted_sequence_rather_than_overflowing() -> Result<()> {
        let (fs, base) = fs_and_base().await;
        std::fs::write(
            format!(
                "{}/{}",
                base.trim_end_matches('/'),
                spill_segment_name(u64::MAX)
            ),
            b"not a parquet file",
        )
        .expect("write max-sequence segment");

        let store = SpillRecordStorage::with_flush_threshold(fs, base, None);
        let err = store
            .scan_records(usize::MAX)
            .await
            .expect_err("an exhausted sequence must refuse, not overflow or wrap");
        let msg = err.to_string();
        assert!(
            msg.contains("sequence space exhausted"),
            "the error must name the cause; got: {msg}"
        );
        Ok(())
    }

    /// Build `{tmp}/order` (ours) and `{tmp}/orders` (a sibling table), with one
    /// real segment object in each, plus a filesystem whose `list` injects the
    /// sibling the way a recursive/raw-prefix object-store LIST would.
    async fn bleeding_pair() -> (Arc<ListInjectFs>, String, String) {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().to_string_lossy().to_string();
        std::mem::forget(dir);
        let ours = format!("{root}/order");
        let sibling = format!("{root}/orders");
        std::fs::create_dir_all(&ours).expect("mkdir ours");
        std::fs::create_dir_all(&sibling).expect("mkdir sibling");
        // The sibling's object has a PERFECTLY VALID segment name — that is the
        // whole point: its basename is indistinguishable from one of ours.
        //
        // Sequence 5, NOT 0: our own first flush takes 0, and an implementation
        // that decided membership from the basename would then produce the same
        // canonical path for both and dedup the sibling away, so these tests
        // would pass while the defect was present. A distinct sequence makes the
        // adoption observable.
        let sibling_object = format!("{sibling}/{}", spill_segment_name(5));
        std::fs::write(&sibling_object, b"sibling table's segment").expect("write sibling");
        let inner = LocalFileSystem::new(LocalConfig::default())
            .await
            .expect("local filesystem");
        let fs = Arc::new(ListInjectFs {
            inner,
            inject_unscoped: vec![ListInjectFs::entry(&format!("file://{sibling_object}"))],
            inject_always: Vec::new(),
        });
        (fs, ours, sibling_object)
    }

    /// A sibling prefix's objects must be IGNORED, not adopted.
    ///
    /// The object stores list by key prefix and recursively, and GCS passes the
    /// prefix through raw, so a partition at `…/order` also sees `…/orders/…`.
    /// Deciding membership from the basename would re-root another table's
    /// object under our prefix: every read of `order` would then fail on a key
    /// that does not exist, and `delete_record` would see a spurious
    /// `has_segments` and tombstone a never-flushed row — which pins
    /// `min_unflushed_lsn` fail-closed forever.
    #[tokio::test]
    async fn discovery_ignores_objects_from_a_sibling_prefix() -> Result<()> {
        let (fs, ours, _sibling) = bleeding_pair().await;

        let first = SpillRecordStorage::with_flush_threshold(fs.clone(), ours.clone(), None);
        first.upsert_record(record("k", "ours")).await?;
        first.flush().await?;
        drop(first);

        let second = SpillRecordStorage::with_flush_threshold(fs, ours, None);
        let all = second.scan_records(usize::MAX).await?;
        assert_eq!(
            all.len(),
            1,
            "only this partition's own segment may be discovered"
        );
        assert_eq!(all[0].oid, "k");
        assert_eq!(
            second.segment_count(),
            1,
            "the sibling table's object must not enter the segment list"
        );
        Ok(())
    }

    /// Purge must reclaim a LEGACY-named segment — the flag day's escape hatch.
    ///
    /// The rename to `spill-{seq:016x}` ships with no migration: a partition
    /// holding `spill-{uuid}-{seq}` objects refuses every read, because the
    /// order of such a set cannot be established. That is tolerable ONLY because
    /// a DROP reclaims them, which is why `is_spill_segment` stays permissive
    /// (prefix+suffix) where `parse_spill_seq` is strict. Tighten
    /// `is_spill_segment` to agree with `parse_spill_seq` and those objects leak
    /// forever — so this test is what makes that asymmetry load-bearing rather
    /// than incidental.
    ///
    /// Claimed in `ENV_GATE_REGISTRY` and in TD-USUB-1; untested until now.
    #[tokio::test]
    async fn purge_reclaims_a_legacy_named_segment() -> Result<()> {
        let (fs, base) = fs_and_base().await;
        let legacy = format!(
            "{}/spill-deadbeefcafe-0000000001.parquet",
            base.trim_end_matches('/')
        );
        std::fs::write(&legacy, b"a segment written under the previous naming")
            .expect("write legacy segment");

        let store = SpillRecordStorage::with_flush_threshold(fs, base.clone(), None);
        // Captured, not asserted yet: reads must refuse while the object is
        // there (the flag day), but asserting it HERE would short-circuit the
        // run on that symptom and the test would never reach the escape hatch
        // it exists to pin. Checked last.
        let read_refused = store.scan_records(usize::MAX).await.is_err();

        store.purge_durable_objects().await?;

        assert!(
            !std::path::Path::new(&legacy).exists(),
            "purge must reclaim the legacy-named segment, or a DROP leaks it forever"
        );
        assert_eq!(segment_files_on_disk(&base), 0);
        assert!(
            read_refused,
            "a legacy-named segment must also make reads refuse"
        );
        Ok(())
    }

    /// A RESIDENT row that is already dead must not read back live, and
    /// deleting it must report no removal.
    ///
    /// The memtable is a read boundary like the segments are (mandate #16a).
    /// #1952 filtered the two segment arms and this commit added the third in
    /// `delete_record`'s probe — all three only ever see FLUSHED copies. The
    /// resident copies were left unfiltered, and
    /// `a_dead_record_from_a_segment_does_not_read_back_live` cannot catch it
    /// because it flushes first. With the threshold unset nothing flushes, so
    /// this exercises the memtable alone.
    #[tokio::test]
    async fn a_dead_resident_record_is_neither_read_nor_counted_as_deleted() -> Result<()> {
        let s = store(None).await;
        let mut dead = record("gone", "open");
        dead.valid_to_ns = Some(0);
        s.upsert_record(dead).await?;
        s.upsert_record(record("live", "open")).await?;
        assert_eq!(s.segment_count(), 0, "precondition: nothing flushed");
        assert_eq!(s.resident_len(), 2, "precondition: both rows resident");

        assert!(
            s.get_record(&RecordKey::new("gone".to_string()))
                .await?
                .is_none(),
            "a dead resident row must not read back live"
        );
        assert!(
            s.get_record(&RecordKey::new("live".to_string()))
                .await?
                .is_some(),
            "and a live resident row must still be served"
        );
        assert_eq!(
            s.scan_records(usize::MAX).await?.len(),
            1,
            "the scan already filtered it; get_record must agree"
        );
        assert!(
            !s.delete_record(&RecordKey::new("gone".to_string())).await?,
            "deleting an already-dead resident row must report no removal"
        );
        Ok(())
    }

    /// A DEAD resident copy over a LIVE segment copy: every surface must agree
    /// the row is gone, including `delete_record`'s return value.
    ///
    /// This is the state the resident filter was added for and did not cover.
    /// `was_resident` collapsed "absent" and "resident but dead" into one
    /// `false`, so the dead copy fell through to the segment probe, found the
    /// stale LIVE copy, and reported that the DELETE removed a row — while
    /// `get_record` and `merged_records`, on the same state, both reported it
    /// absent. Neither earlier test could reach it:
    /// `a_dead_resident_record_is_neither_read_nor_counted_as_deleted` never
    /// flushes (so it exits on `!has_segments`), and
    /// `deleting_an_already_dead_segment_row_reports_no_removal` puts the dead
    /// copy in the SEGMENT with nothing resident.
    #[tokio::test]
    async fn a_dead_resident_copy_shadows_a_live_segment_copy_on_every_surface() -> Result<()> {
        let s = store(Some(2)).await;
        // Flush a LIVE `k` into a segment.
        s.upsert_record(record("k", "live-in-segment")).await?;
        s.upsert_record(record("filler", "open")).await?;
        assert!(
            s.segment_count() > 0,
            "precondition: `k` is flushed and live"
        );
        assert_eq!(s.resident_len(), 0, "precondition: nothing resident");

        // Now a DEAD resident copy of the same oid.
        let mut dead = record("k", "dead-resident");
        dead.valid_to_ns = Some(0);
        s.upsert_record(dead).await?;

        let key = RecordKey::new("k".to_string());
        assert!(
            s.get_record(&key).await?.is_none(),
            "get_record must not serve the stale live segment copy"
        );
        assert!(
            !s.scan_records(usize::MAX)
                .await?
                .iter()
                .any(|r| r.oid == "k"),
            "the scan must agree the row is gone"
        );
        assert!(
            !s.delete_record(&key).await?,
            "delete_record must agree too — not re-count the row from the segment"
        );

        // AFTER the delete, too. Without this the test cannot distinguish a
        // correct early return from one that skipped the tombstone: moving the
        // `tombstones.insert` below `resident_was_dead`'s return would resurrect
        // the live segment copy here, and every other assertion would still
        // pass.
        assert!(
            s.get_record(&key).await?.is_none(),
            "the live segment copy must stay suppressed after the delete"
        );
        assert!(
            !s.scan_records(usize::MAX)
                .await?
                .iter()
                .any(|r| r.oid == "k"),
            "and must not reappear in a scan"
        );
        Ok(())
    }

    /// A row DEAD in the newest segment and LIVE in an older one is gone, on
    /// every surface including `delete_record`'s count.
    ///
    /// Newest-segment-first is only authoritative if the FIRST hit decides. An
    /// earlier version of this commit filtered dead rows within each segment and
    /// then continued to an older one, so this state made `delete_record` report
    /// a removal while `get_record` and `merged_records` reported the row
    /// absent — the same cross-surface disagreement, one layer out from the
    /// resident case above.
    #[tokio::test]
    async fn a_row_dead_in_the_newest_segment_is_gone_despite_a_live_older_copy() -> Result<()> {
        let s = store(None).await;
        s.upsert_record(record("x", "live")).await?;
        s.upsert_record(record("keep", "live")).await?;
        s.flush().await?; // segment 0: x LIVE
        let mut dead = record("x", "expired");
        dead.valid_to_ns = Some(0);
        s.upsert_record(dead).await?;
        s.flush().await?; // segment 1 (newest): x DEAD
        assert_eq!(s.segment_count(), 2, "precondition: two segments hold `x`");
        assert_eq!(s.resident_len(), 0, "precondition: nothing resident");

        let key = RecordKey::new("x".to_string());
        assert!(
            s.get_record(&key).await?.is_none(),
            "the newest segment's dead copy is authoritative"
        );
        assert!(
            !s.scan_records(usize::MAX)
                .await?
                .iter()
                .any(|r| r.oid == "x"),
            "the merge must agree"
        );
        assert!(
            !s.delete_record(&key).await?,
            "delete_record must not consult an OLDER segment for a live copy"
        );
        Ok(())
    }

    /// Two listing entries proposing ONE canonical path must collapse to one
    /// segment, not two reads of the same object.
    ///
    /// A paginated listing can repeat a key, and a foreign object whose basename
    /// matches one of ours maps to the path our own segment already occupies.
    /// The other sibling/nested tests deliberately pick sequences 5 and 7 to
    /// AVOID collapsing, so none of them reaches this state.
    ///
    /// Pins the OBSERVABLE property, and deliberately does not claim to isolate
    /// one mechanism: TWO independent layers deliver it — the `seen` set in
    /// `list_partition_objects` and `ensure_discovered`'s refusal of a path
    /// already in `segments` — so removing either alone leaves this passing.
    /// Mutation testing is what established that, and the `seen` comment now
    /// says it is a cost guard rather than a correctness one.
    #[tokio::test]
    async fn two_entries_proposing_one_canonical_path_collapse_to_one_segment() -> Result<()> {
        let dir = tempfile::tempdir().expect("tempdir");
        let base = dir.path().to_string_lossy().to_string();
        std::mem::forget(dir);
        // Flush with a PLAIN filesystem first. The double injects on every
        // listing, so injecting before the flush would have the first store
        // adopt a sequence-0 path that does not exist yet and flush to 1
        // instead — the duplicate must name a REAL object to model a repeated
        // listing page.
        let plain = Arc::new(
            LocalFileSystem::new(LocalConfig::default())
                .await
                .expect("local filesystem"),
        ) as Arc<dyn FileSystem>;
        let first = SpillRecordStorage::with_flush_threshold(plain, base.clone(), None);
        first.upsert_record(record("k", "ours")).await?;
        let written = first
            .flush()
            .await?
            .expect("the flush must publish a segment");
        drop(first);
        assert!(
            written.ends_with(&spill_segment_name(0)),
            "precondition: the flush took sequence 0, got {written}"
        );

        let inner = LocalFileSystem::new(LocalConfig::default())
            .await
            .expect("local filesystem");
        let fs = Arc::new(ListInjectFs {
            inner,
            inject_unscoped: Vec::new(),
            // The same real object, reported a second time.
            inject_always: vec![ListInjectFs::entry(&format!("file://{written}"))],
        });

        let second = SpillRecordStorage::with_flush_threshold(fs, base, None);
        let all = second.scan_records(usize::MAX).await?;
        assert_eq!(all.len(), 1, "the row must appear once, not twice");
        assert_eq!(
            second.segment_count(),
            1,
            "one object must yield one segment entry, however often it is listed"
        );
        Ok(())
    }

    /// A wrapper filesystem that renames objects on write but not on `list`
    /// must make the partition REFUSE, not look empty.
    ///
    /// `EncryptedFilesystem` appends its `encrypted_extension` (default `.enc`)
    /// to every read/write/delete/exists path while its `list` passes names
    /// through unchanged, so a segment written as `spill-{seq}.parquet` is
    /// listed as `spill-{seq}.parquet.enc` (TD-ENCFS-1). Without the detector
    /// that name is simply not spill-shaped and the consequences are all
    /// silent: discovery finds nothing, so flushed rows read as absent and
    /// `delete_record` records no tombstone; `resume` restarts at 0 so the next
    /// flush collides with the underlying object forever; purge reclaims
    /// nothing while reporting success.
    #[tokio::test]
    async fn a_wrapper_mangled_segment_name_refuses_rather_than_reading_empty() -> Result<()> {
        let dir = tempfile::tempdir().expect("tempdir");
        let base = dir.path().to_string_lossy().to_string();
        std::mem::forget(dir);
        // Exactly what the encryption wrapper's `list` would report.
        let mangled = format!(
            "{}/{}.enc",
            base.trim_end_matches('/'),
            spill_segment_name(3)
        );
        std::fs::write(&mangled, b"an encrypted segment").expect("write mangled segment");
        let inner = LocalFileSystem::new(LocalConfig::default())
            .await
            .expect("local filesystem");
        let fs = Arc::new(ListInjectFs {
            inner,
            inject_unscoped: Vec::new(),
            inject_always: Vec::new(),
        });

        let store = SpillRecordStorage::with_flush_threshold(fs, base, None);
        let err = store.scan_records(usize::MAX).await.expect_err(
            "a mangled segment name must refuse the read, not report an empty partition",
        );
        let msg = err.to_string();
        assert!(
            msg.contains("rewriting object names"),
            "the error must name the cause; got: {msg}"
        );
        Ok(())
    }

    /// Canonical reconstruction alone must protect a foreign object, with no
    /// help from listing scope.
    ///
    /// The sibling tests cannot show this: scoping and canonical reconstruction
    /// are independent protections and either one suffices, so neither mutation
    /// alone makes them fail. Here the foreign entry is injected into even a
    /// correctly SCOPED listing — the conservative assumption that a backend may
    /// report a key we did not expect — so the only thing standing between purge
    /// and another table's object is that the path it deletes is rebuilt under
    /// OUR prefix.
    ///
    /// Mutate the path source to the listing's own url and this fails.
    #[tokio::test]
    async fn purge_never_deletes_a_path_outside_its_own_prefix() -> Result<()> {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().to_string_lossy().to_string();
        std::mem::forget(dir);
        let ours = format!("{root}/order");
        let foreign_dir = format!("{root}/orders");
        std::fs::create_dir_all(&ours).expect("mkdir ours");
        std::fs::create_dir_all(&foreign_dir).expect("mkdir foreign");
        // Sequence 5, distinct from our own flush at 0, so it cannot be deduped.
        let foreign = format!("{foreign_dir}/{}", spill_segment_name(5));
        std::fs::write(&foreign, b"another table's segment").expect("write foreign");
        let inner = LocalFileSystem::new(LocalConfig::default())
            .await
            .expect("local filesystem");
        let fs = Arc::new(ListInjectFs {
            inner,
            inject_unscoped: Vec::new(),
            // Returned even for a scoped listing.
            inject_always: vec![ListInjectFs::entry(&format!("file://{foreign}"))],
        });

        let store = SpillRecordStorage::with_flush_threshold(fs, ours.clone(), None);
        store.upsert_record(record("k", "ours")).await?;
        store.flush().await?;
        assert_eq!(segment_files_on_disk(&ours), 1);

        store.purge_durable_objects().await?;

        assert!(
            std::path::Path::new(&foreign).exists(),
            "purge deleted a path OUTSIDE its own prefix: {foreign}"
        );
        assert_eq!(
            segment_files_on_disk(&ours),
            0,
            "and must still delete its own segment"
        );
        Ok(())
    }

    /// Purge must not delete a sibling prefix's objects.
    ///
    /// Same listing hazard as above, with the worse consequence: on GCS,
    /// dropping table `order` would DELETE table `orders`' segments. Asserts
    /// the sibling's bytes survive, not merely that purge reported success.
    #[tokio::test]
    async fn purge_only_deletes_objects_under_its_own_prefix() -> Result<()> {
        let (fs, ours, sibling_object) = bleeding_pair().await;

        let store = SpillRecordStorage::with_flush_threshold(fs, ours.clone(), None);
        store.upsert_record(record("k", "ours")).await?;
        store.flush().await?;
        assert_eq!(segment_files_on_disk(&ours), 1);

        store.purge_durable_objects().await?;

        assert_eq!(
            segment_files_on_disk(&ours),
            0,
            "purge must delete this partition's own segments"
        );
        assert!(
            std::path::Path::new(&sibling_object).exists(),
            "purge deleted ANOTHER table's segment: {sibling_object}"
        );
        Ok(())
    }

    /// Deleting a row whose only segment copy is already DEAD must report that
    /// it removed nothing.
    ///
    /// `delete_record`'s segment probe is the THIRD segment-read boundary, and
    /// #1952 applied the canonical dead-record predicate at the other two
    /// (`merged_records`, `get_record`) while missing this one. Without the
    /// filter the probe counts a tombstoned/expired row as present and DELETE
    /// reports a wrong affected-row count — a count/stats surface mandate #16a
    /// names explicitly.
    #[tokio::test]
    async fn deleting_an_already_dead_segment_row_reports_no_removal() -> Result<()> {
        let s = store(Some(2)).await;
        let mut dead = record("gone", "open");
        dead.valid_to_ns = Some(0);
        s.upsert_record(dead).await?;
        s.upsert_record(record("other", "open")).await?;
        assert!(s.segment_count() > 0, "precondition: flushed to a segment");
        assert_eq!(s.resident_len(), 0, "precondition: nothing resident");

        assert!(
            !s.delete_record(&RecordKey::new("gone".to_string())).await?,
            "an already-dead segment row must not be reported as removed"
        );
        Ok(())
    }

    /// A spill-named object nested BELOW the prefix fails the read LOUDLY.
    ///
    /// A recursive listing returns it even when correctly scoped, and its
    /// basename is indistinguishable from one of ours — so it is proposed as a
    /// candidate. What keeps that safe is canonical reconstruction: the path
    /// built from its sequence points under OUR prefix, where nothing lives, so
    /// the read fails with not-found instead of serving a foreign object's
    /// bytes. Wrong-and-loud, never wrong-and-silent (mandate #1).
    ///
    /// Nothing writes nested spill names today; this pins the failure DIRECTION
    /// if anything ever does.
    #[tokio::test]
    async fn a_nested_spill_named_object_fails_the_read_rather_than_being_served() -> Result<()> {
        let dir = tempfile::tempdir().expect("tempdir");
        let base = dir.path().to_string_lossy().to_string();
        std::mem::forget(dir);
        let nested_dir = format!("{base}/sub");
        std::fs::create_dir_all(&nested_dir).expect("mkdir nested");
        // Sequence 7, distinct from our own flush, so it cannot be deduped away.
        let nested = format!("{nested_dir}/{}", spill_segment_name(7));
        std::fs::write(&nested, b"not ours").expect("write nested");
        let inner = LocalFileSystem::new(LocalConfig::default())
            .await
            .expect("local filesystem");
        let fs = Arc::new(ListInjectFs {
            inner,
            inject_unscoped: Vec::new(),
            // Returned even for a scoped listing: that is what "recursive" means.
            inject_always: vec![ListInjectFs::entry(&format!("file://{nested}"))],
        });

        let store = SpillRecordStorage::with_flush_threshold(fs, base, None);
        store.upsert_record(record("k", "ours")).await?;
        store.flush().await?;

        let err = store
            .scan_records(usize::MAX)
            .await
            .expect_err("an adopted foreign candidate must fail the read, not be served");
        let msg = err.to_string();
        assert!(
            msg.contains("read segment") || msg.contains("decode segment"),
            "the failure must be a read of OUR canonical path, not a decode of \
             the foreign object; got: {msg}"
        );
        assert!(
            std::path::Path::new(&nested).exists(),
            "and the foreign object is never touched"
        );
        Ok(())
    }

    /// OUR OWN segments must be found when the listing spells their location
    /// differently from the `base_path` we were given.
    ///
    /// This is the regression test for the dangerous direction. `base_path` is a
    /// caller string; `DirEntry::url` is reconstructed by the backend, and they
    /// disagree in real configurations — notably a bare-relative `base_path`
    /// (the shape `DrPathBuilder` emits) against a `root_dir`-anchored local
    /// filesystem, which reports an absolute `file://…` url because `local.rs`
    /// takes its relative branch only for a path literally starting `./`.
    ///
    /// An implementation that decided membership by comparing those two strings
    /// would skip every one of our segments and return Ok: reads would report
    /// flushed rows as absent, `delete_record` would record no tombstone, and
    /// purge would delete nothing and report success. Silent loss, with no
    /// fail-closed arm firing — which is why membership is not decided by
    /// comparing those two strings at all. A candidate's path is rebuilt
    /// canonically instead, so a spelling difference cannot hide our own
    /// segments.
    #[tokio::test]
    async fn discovery_finds_our_segments_when_the_listing_spells_them_differently() -> Result<()> {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().to_path_buf();
        std::mem::forget(dir);
        let inner = LocalFileSystem::new(LocalConfig {
            root_dir: Some(root.clone()),
            ..LocalConfig::default()
        })
        .await
        .expect("local filesystem with a root_dir");
        let fs = Arc::new(inner) as Arc<dyn FileSystem>;

        // Bare-relative, no leading `./` — the shape `DrPathBuilder` emits.
        let base = "data/tenant-a/ns1/orders".to_string();

        let first = SpillRecordStorage::with_flush_threshold(fs.clone(), base.clone(), None);
        first.upsert_record(record("k", "old")).await?;
        first.flush().await?;
        first.upsert_record(record("k", "new")).await?;
        first.flush().await?;
        drop(first);

        let second = SpillRecordStorage::with_flush_threshold(fs.clone(), base.clone(), None);
        assert_eq!(
            second.segment_count(),
            0,
            "nothing discovered before the first read"
        );
        let got = second
            .get_record(&RecordKey::new("k".to_string()))
            .await?
            .expect("our own flushed row must be discovered despite the url spelling");
        assert!(
            status_is(&got, "new"),
            "and must resolve to the newest segment"
        );
        assert_eq!(second.segment_count(), 2, "both our segments must be found");

        // Purge must find them too — the same membership rule decides both.
        second.purge_durable_objects().await?;
        let on_disk = root.join(&base);
        assert_eq!(
            segment_files_on_disk(&on_disk.to_string_lossy()),
            0,
            "purge must delete our segments, not silently report success"
        );
        Ok(())
    }

    /// Discovery changes what an ORPHANED segment costs, and this pins the
    /// premise that makes it so.
    ///
    /// The partition prefix is a pure function of `(tenant, collection)`, and
    /// with `PROXIMADB_WAL_OBJECT_ID_KEY` default-OFF the collection key is the
    /// bare table NAME — so a table dropped and recreated under the same name
    /// reuses its predecessor's prefix. DROP purges the prefix first
    /// (`purge_durable_objects`), so this is reachable only when that purge
    /// failed or crashed part-way: TD-USUB-1's open deletion-obligation item.
    ///
    /// Before discovery that window cost wasted storage. With discovery, a
    /// surviving object is found and SERVED — a dropped table's rows appearing
    /// in a recreated one. The mechanism is not wrong; its precondition is.
    /// Hence the obligation marker + drain is a correctness prerequisite for
    /// enabling the spill gate, not hygiene to be done later.
    ///
    /// Asserts the premise (a second store over the same prefix serves what the
    /// first left) rather than asserting resurrection as desired behaviour.
    #[tokio::test]
    async fn an_unpurged_prefix_is_served_to_the_next_store_at_that_path() -> Result<()> {
        let (fs, base) = fs_and_base().await;

        let dropped = SpillRecordStorage::with_flush_threshold(fs.clone(), base.clone(), None);
        dropped.upsert_record(record("leftover", "old")).await?;
        dropped.flush().await?;
        // NOTE: no `purge_durable_objects` — standing in for a purge that failed
        // or a crash before it ran. The live DROP path does call it.
        drop(dropped);
        assert_eq!(
            segment_files_on_disk(&base),
            1,
            "the orphaned object must still be on disk for this to mean anything"
        );

        let recreated = SpillRecordStorage::with_flush_threshold(fs, base, None);
        let served = recreated.scan_records(usize::MAX).await?;
        assert_eq!(
            served.len(),
            1,
            "discovery serves whatever the prefix holds — which is why the \
             prefix must be empty before it is reused (TD-USUB-1 open item: \
             deletion-obligation marker + drain)"
        );
        Ok(())
    }

    /// A flush that fails after a write was applied must not fail the write:
    /// its caller already made it durable and goes on to maintain indexes and
    /// apply the rest of its batch. The backlog that leaves is bounded before
    /// the NEXT write is made durable: at `BACKLOG_FACTOR` × the threshold,
    /// `admit_writes` retries the overdue flush and refuses only while it still
    /// fails — and admits again once one succeeds.
    #[tokio::test]
    async fn a_failed_flush_keeps_the_write_and_admission_bounds_the_backlog() -> Result<()> {
        let dir = tempfile::tempdir().expect("tempdir");
        let base = dir.path().to_string_lossy().to_string();
        let failing = Arc::new(BarrierFs::failing().await);
        let threshold = 2;
        let store =
            SpillRecordStorage::with_flush_threshold(failing.clone(), base, Some(threshold))
                .with_tenant("tenant-a");
        let cap = threshold * BACKLOG_FACTOR;
        for i in 0..cap {
            RecordStore::admit_writes(&store).await?;
            RecordStore::upsert_record_at_lsn(
                &store,
                record(&format!("k{i}"), "open"),
                i as u64 + 1,
            )
            .await
            .expect("a failed flush must not fail the applied write");
        }
        RecordStore::delete_record_at_lsn(&store, &RecordKey::new("k0".to_string()), 100)
            .await
            .expect("nor an applied delete");
        assert!(
            store
                .get_record(&RecordKey::new("k1".to_string()))
                .await?
                .is_some(),
            "the writes stand, resident"
        );
        assert_eq!(store.backlog(), cap - 1);
        RecordStore::upsert_record_at_lsn(&store, record("k0", "open"), 101).await?;
        assert_eq!(store.backlog(), cap);

        let err = RecordStore::admit_writes(&store)
            .await
            .expect_err("at the cap with flushes failing, refuse before anything is durable");
        assert!(
            err.downcast_ref::<SpillBacklogFull>().is_some(),
            "a typed, retryable refusal: {err}"
        );
        assert_eq!(
            RecordStore::min_unflushed_lsn(&store).await.ok(),
            None,
            "a failed segment write still keeps truncation closed"
        );

        // The object store recovers: admission retries the overdue flush (the
        // retry backoff cleared, as if it had elapsed) and admits again.
        failing
            .fail_writes
            .store(false, std::sync::atomic::Ordering::SeqCst);
        *store.flush_failed_at.lock() = None;
        RecordStore::admit_writes(&store).await?;
        assert_eq!(store.backlog(), 0, "the flush drained the backlog");
        assert!(
            store
                .get_record(&RecordKey::new("k3".to_string()))
                .await?
                .is_some(),
            "and the rows read back from the segment"
        );
        drop(dir);
        Ok(())
    }
    /// TD-USUB-21: a probe for an oid no segment holds — every INSERT's
    /// existence check — reads no segment. The segment files are removed from
    /// under the store, so any read would fail: the absent oid must still
    /// answer cleanly, and a flushed oid must still go to its segment.
    #[tokio::test]
    async fn a_probe_for_an_absent_oid_reads_no_segment() -> Result<()> {
        let (fs, base) = fs_and_base().await;
        let s = SpillRecordStorage::with_flush_threshold(fs, base.clone(), Some(4));
        for i in 0..12 {
            s.upsert_record(record(&format!("o{i:02}"), "open")).await?;
        }
        assert!(s.segment_count() >= 3, "precondition: several segments");
        for path in s.segments.read().iter() {
            std::fs::remove_file(path)?;
        }

        // Out of every segment's oid range, and inside it but never written.
        for absent in ["zz", "o05x"] {
            assert!(
                s.get_record(&RecordKey::new(absent.to_string()))
                    .await?
                    .is_none()
            );
            assert!(!s.delete_record(&RecordKey::new(absent.to_string())).await?);
        }
        // A flushed oid passes its segment's filter and reads the segment.
        assert!(
            s.get_record(&RecordKey::new("o05".to_string()))
                .await
                .is_err(),
            "a flushed oid must still be looked up in its segment"
        );
        Ok(())
    }

    /// TD-USUB-21: a segment this process did not write gets its filter from
    /// the segment itself, tombstones included — a persisted tombstone in the
    /// newest segment still shadows the live copy in an older one.
    #[tokio::test]
    async fn a_discovered_segment_filter_keeps_tombstones_authoritative() -> Result<()> {
        let (fs, base) = fs_and_base().await;
        // A tenant, so the flush persists the tombstone (see `with_tenant`).
        let first = SpillRecordStorage::with_flush_threshold(fs.clone(), base.clone(), None)
            .with_tenant("tenant-a");
        first.upsert_record(record("a", "open")).await?;
        first.upsert_record(record("b", "open")).await?;
        first.flush().await?;
        first
            .delete_record(&RecordKey::new("a".to_string()))
            .await?;
        first.upsert_record(record("c", "open")).await?;
        first.flush().await?;
        assert_eq!(first.segment_count(), 2);
        drop(first);

        let second =
            SpillRecordStorage::with_flush_threshold(fs, base, None).with_tenant("tenant-a");
        async fn get(s: &SpillRecordStorage, oid: &str) -> Result<Option<ProximaRecord>> {
            Ok(s.get_record(&RecordKey::new(oid.to_string())).await?)
        }
        assert!(
            get(&second, "a").await?.is_none(),
            "the persisted tombstone shadows `a`"
        );
        assert!(
            get(&second, "b")
                .await?
                .is_some_and(|r| status_is(&r, "open"))
        );
        assert!(get(&second, "c").await?.is_some());
        assert!(get(&second, "zz").await?.is_none());
        assert_eq!(second.key_filters.len(), 2, "one filter per segment");
        Ok(())
    }

    /// TD-USUB-21: the filter a flush builds holds the tombstones it persists.
    /// With only the OLDER segment's file removed, a tombstone in the newest
    /// segment answers on its own; a filter that left it out would skip the
    /// newest segment and fail reading the removed one.
    #[tokio::test]
    async fn a_flushed_tombstone_is_in_its_segment_filter() -> Result<()> {
        let (fs, base) = fs_and_base().await;
        let s = SpillRecordStorage::with_flush_threshold(fs, base, None).with_tenant("tenant-a");
        s.upsert_record(record("a", "open")).await?;
        s.flush().await?;
        s.delete_record(&RecordKey::new("a".to_string())).await?;
        s.upsert_record(record("b", "open")).await?;
        s.flush().await?;
        let oldest = s.segments.read()[0].clone();
        std::fs::remove_file(&oldest)?;
        assert!(
            s.get_record(&RecordKey::new("a".to_string()))
                .await?
                .is_none(),
            "the newest segment's tombstone is authoritative"
        );
        Ok(())
    }

    #[test]
    fn a_key_filter_never_rules_out_an_oid_it_holds() {
        let oids: Vec<String> = (0..5_000).map(|i| format!("t:row:{i:019}")).collect();
        let filter = SegmentKeyFilter::from_oids(oids.iter().map(String::as_str));
        assert!(oids.iter().all(|oid| filter.may_contain(oid)));
        // Past the range: ruled out by the bounds alone.
        assert!(!filter.may_contain("t:row:9999999999999999999"));
        assert!(!filter.may_contain("a"));
        // An empty segment holds nothing.
        assert!(!SegmentKeyFilter::from_oids(std::iter::empty()).may_contain("x"));
    }

    #[tokio::test]
    async fn spill_parquet_stamps_iceberg_field_ids_and_is_mixed_read_safe() -> Result<()> {
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
        use proximadb_storage_common::parquet_multipart::SYSTEM_FIELD_ID_BASE;
        use proximadb_storage_common::proxima_arrow::{
            SYS_COL_RESIDUAL, SYS_COL_VALID_TO_NS, SYSTEM_COLUMNS,
        };

        let (fs, base) = fs_and_base().await;
        let store = SpillRecordStorage::with_flush_threshold(fs.clone(), base.clone(), None)
            .with_tenant("tenant-a");

        // Segment 0: live rows including one with a nested residual prop.
        let mut with_residual = record("r_res", "open");
        let mut nested = proximadb_records::ProximaTree::new();
        nested.insert(
            "inner".to_string(),
            ProximaTreeNode::Value(proximadb_data_model::ProximaValue::String(
                "kept".to_string(),
            )),
        );
        with_residual
            .props
            .insert("meta".to_string(), ProximaTreeNode::Object(nested));

        store.upsert_record(record("r_del", "open")).await?;
        store.upsert_record(record("r_upd", "v1")).await?;
        store.upsert_record(with_residual).await?;
        let seg0_path = store.flush().await?.expect("segment 0 flushed");

        // Segment 1: update r_upd and persist a tombstone for r_del.
        store.upsert_record(record("r_upd", "v2")).await?;
        assert!(
            store
                .delete_record(&RecordKey::new("r_del".to_string()))
                .await?
        );
        let seg1_path = store.flush().await?.expect("segment 1 flushed");

        // Inspect both flushed Parquet files: every column (user + system) must
        // carry PARQUET:field_id in both the Arrow schema and Parquet metadata.
        for (idx, seg_path) in [&seg0_path, &seg1_path].iter().enumerate() {
            let raw = std::fs::read(seg_path)?;
            let builder = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(raw))?;
            let arrow_schema = builder.schema().clone();
            let parquet_cols = builder.metadata().file_metadata().schema_descr().columns();

            assert_eq!(
                arrow_schema.fields().len(),
                parquet_cols.len(),
                "segment {idx}: top-level flat Parquet schema expected"
            );

            let mut saw_oid = false;
            let mut saw_valid_to = false;
            let mut saw_residual = false;
            for (col_idx, (field, pq_col)) in arrow_schema
                .fields()
                .iter()
                .zip(parquet_cols.iter())
                .enumerate()
            {
                let expected_id = match SYSTEM_COLUMNS.iter().position(|c| c == field.name()) {
                    Some(sys_idx) => SYSTEM_FIELD_ID_BASE + sys_idx as i64,
                    None => (col_idx + 1) as i64,
                };
                if field.name() == SYS_COL_OID {
                    saw_oid = true;
                }
                if field.name() == SYS_COL_VALID_TO_NS {
                    saw_valid_to = true;
                }
                if field.name() == SYS_COL_RESIDUAL {
                    saw_residual = true;
                }
                let md_id = field.metadata().get("PARQUET:field_id").unwrap_or_else(|| {
                    panic!(
                        "segment {idx}: missing PARQUET:field_id on {}",
                        field.name()
                    )
                });
                assert_eq!(
                    md_id,
                    &expected_id.to_string(),
                    "segment {idx}: Arrow PARQUET:field_id mismatch on {}",
                    field.name()
                );
                let basic = pq_col.self_type().get_basic_info();
                assert!(
                    basic.has_id(),
                    "segment {idx}: Parquet physical column {} missing field_id",
                    field.name()
                );
                assert_eq!(
                    basic.id() as i64,
                    expected_id,
                    "segment {idx}: Parquet physical field_id mismatch on {}",
                    field.name()
                );
            }
            assert!(saw_oid, "segment {idx}: must carry {SYS_COL_OID}");
            assert!(
                saw_valid_to,
                "segment {idx}: must carry {SYS_COL_VALID_TO_NS}"
            );
            if idx == 0 {
                assert!(
                    saw_residual,
                    "segment 0 must carry {SYS_COL_RESIDUAL} for nested prop"
                );
            }
        }

        // Fresh store round-trip: live rows, updates, tombstones, and residual props.
        drop(store);
        let reopened =
            SpillRecordStorage::with_flush_threshold(fs, base, None).with_tenant("tenant-a");
        assert!(
            reopened
                .get_record(&RecordKey::new("r_del".to_string()))
                .await?
                .is_none(),
            "tombstoned row must stay suppressed after reopen"
        );
        let upd = reopened
            .get_record(&RecordKey::new("r_upd".to_string()))
            .await?
            .expect("updated row present");
        assert!(status_is(&upd, "v2"), "updated value must win");
        let res = reopened
            .get_record(&RecordKey::new("r_res".to_string()))
            .await?
            .expect("residual row present");
        assert!(status_is(&res, "open"));
        assert!(
            matches!(
                res.props.get("meta"),
                Some(ProximaTreeNode::Object(map))
                    if matches!(
                        map.get("inner"),
                        Some(ProximaTreeNode::Value(proximadb_data_model::ProximaValue::String(s)))
                            if s == "kept"
                    )
            ),
            "residual nested prop must round-trip intact"
        );

        // Mixed-read-safe: a legacy spill Parquet segment written WITHOUT
        // PARQUET:field_id must still read back cleanly alongside newly stamped segments.
        let (legacy_fs, legacy_base) = fs_and_base().await;
        let legacy_records = vec![record("leg_keep", "old"), record("leg_del", "old")];
        let legacy_schema = infer_proxima_schema(&legacy_records);
        let legacy_batch =
            proxima_records_to_record_batch_with_residual(&legacy_records, &legacy_schema)?;
        let legacy_arrow_schema = legacy_batch.schema();
        assert!(
            legacy_arrow_schema
                .fields()
                .iter()
                .all(|f| !f.metadata().contains_key("PARQUET:field_id")),
            "precondition: legacy batch has no PARQUET:field_id"
        );
        let legacy_bytes =
            record_batches_to_parquet_bytes(&[legacy_batch], legacy_arrow_schema, None)?;
        let legacy_seg_path = format!(
            "{}/{}",
            legacy_base.trim_end_matches('/'),
            spill_segment_name(0)
        );
        std::fs::write(&legacy_seg_path, &legacy_bytes)?;

        let mixed = SpillRecordStorage::with_flush_threshold(legacy_fs, legacy_base, None)
            .with_tenant("tenant-a");
        let keep = mixed
            .get_record(&RecordKey::new("leg_keep".to_string()))
            .await?
            .expect("legacy segment row must read back cleanly");
        assert!(status_is(&keep, "old"));

        // Delete one legacy row and add a new row, then flush a stamped segment.
        assert!(
            mixed
                .delete_record(&RecordKey::new("leg_del".to_string()))
                .await?
        );
        mixed.upsert_record(record("new_row", "fresh")).await?;
        let new_seg_path = mixed.flush().await?.expect("new stamped segment flushed");
        let new_raw = std::fs::read(&new_seg_path)?;
        let new_builder = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(new_raw))?;
        assert!(
            new_builder
                .schema()
                .fields()
                .iter()
                .all(|f| f.metadata().contains_key("PARQUET:field_id")),
            "newly flushed segment alongside legacy segment must carry PARQUET:field_id"
        );
        assert!(
            mixed
                .get_record(&RecordKey::new("leg_del".to_string()))
                .await?
                .is_none(),
            "tombstone in stamped segment must suppress row in legacy segment"
        );
        assert!(
            mixed
                .get_record(&RecordKey::new("leg_keep".to_string()))
                .await?
                .is_some_and(|r| status_is(&r, "old"))
        );
        assert!(
            mixed
                .get_record(&RecordKey::new("new_row".to_string()))
                .await?
                .is_some_and(|r| status_is(&r, "fresh"))
        );
        Ok(())
    }
}
