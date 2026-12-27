// Copyright (C) 2025 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! # PAX-native OLAP split reader (TD-OLAP-1 slice 1)
//!
//! Bridges ProximaDB's canonical PAX block reader ([`PaxBlockReader`], with its
//! hierarchical prune stack — zone maps, bloom, tenant/time/column-stat) to
//! DataFusion's vectorized execution by emitting Arrow `RecordBatch`es through
//! the [`SplitReader`] seam. This is the structural differentiator ADR-052
//! invariant 2 names: the **PAX-native scan** that co-designs ANN and OLAP on
//! one geometry (the same `PaxBlockReader` the vector path uses).
//!
//! ## Scope (slice 1) — and the architectural boundary it respects
//!
//! Per the block-format crate mandate and ADR-033, **pure relational OLAP stays
//! on Parquet/Iceberg** (the team's TD-OLAP-3/6 path). This reader is **not** a
//! replacement for that — it is the scan for the **hybrid vector+OLAP wedge**
//! (vectors force PAX; scan the relational stripes alongside) and for
//! LSM-resident PAX data not yet materialized to Parquet. Slice 1 delivers the
//! relational-stripe → Arrow bridge + the canonical prune stack; vector-stripe
//! decode (`decode_f32_vec_stripe`) and the hybrid-query integration are slice 2
//! — at which point the wedge value materializes.
//!
//! ## SOLID / co-design
//! * **OCP** — the 7th `SplitReader` impl behind the frozen seam; no existing
//!   path is modified (the ad-hoc `SstBlockStream` stub is left untouched;
//!   consolidating it onto `PaxBlockReader` is slice 3).
//! * **SRP** — the prune stack STAYS in `PaxBlockReader`; this reader owns only
//!   byte-load → open → conservative prune check → typed-stripe decode → Arrow.
//! * **Default-off** — gated by `PROXIMADB_DF_PAX_READER` (mirrors
//!   `PROXIMADB_DF_RUNTIME_FILTER_PRUNE`). NOT wired into any TableProvider /
//!   `route_select` (route flip is slice 2, gated on the TD-OLAP-4 ledger, per
//!   ADR-052 observe→ingest→act).

use std::collections::HashMap;
use std::sync::{Arc, OnceLock, atomic::AtomicU8, atomic::Ordering};

use arrow_array::builder::{Float32Builder, ListBuilder};
use arrow_array::{
    ArrayRef, BinaryArray, FixedSizeListArray, Float32Array, Float64Array, Int64Array, RecordBatch,
    StringArray,
};
use arrow_schema::{DataType, Field, SchemaRef};
use async_trait::async_trait;
use datafusion::error::{DataFusionError, Result as DFResult};
use datafusion::execution::SendableRecordBatchStream;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use futures::stream;
use tracing::trace;

use proximadb_block_format::{
    BLOCK_FOOTER_SIZE, BlockFooter, BlockLayout, BlockZoneSource, ColumnRole, PaxBlockReader,
    metadata_ranges,
};
use proximadb_storage_common::format_splits::{ScalarPredicate, ScalarValue};
use proximadb_storage_common::pax_block::{
    BlockIndexEntry, PaxSegmentScanner, ScanPredicate, SegmentIndex,
};
use proximadb_storage_common::segment_layout::{
    SEG_HEADER_PREFIX_LEN, SEG_LAYOUT_VERSION, SegmentFooterIndex, SegmentHeaderPrefix,
    is_coalesced_segment,
};

use crate::observability::io_trace;

use crate::datafusion::physical_filter_translate::pruning_predicates;
use crate::datafusion::proxima_scan_exec::{EmptyRecordBatchStream, SplitReader};
use crate::datafusion::proxima_table_provider::EngineType;
use crate::storage::formats::FileSplit;
use crate::storage::persistence::filesystem::FilesystemFactory;

mod text_projection;
pub(super) use text_projection::TextProjectionCache;

/// An env-read boolean gate, cached on first read, with a test-only override.
///
/// `cargo test --lib` runs every unit test in ONE process, so a test that
/// flips the gate through the environment cannot win the `OnceLock` race —
/// whichever caller reads first pins the value process-wide. Tests therefore
/// pin the gate directly via the `set_for_tests` seam (and serialize on the
/// `#[serial]` env-gate lock); production callers keep read-once env
/// semantics. `Ordering::Relaxed` suffices: the gate is advisory routing,
/// never a synchronization edge.
struct EnvGate {
    env_key: &'static str,
    /// 0 = consult the cached env value, 1 = forced off, 2 = forced on.
    test_override: AtomicU8,
    cached: OnceLock<bool>,
}

impl EnvGate {
    const fn new(env_key: &'static str) -> Self {
        Self {
            env_key,
            test_override: AtomicU8::new(0),
            cached: OnceLock::new(),
        }
    }

    fn enabled(&self) -> bool {
        match self.test_override.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => *self.cached.get_or_init(|| {
                std::env::var(self.env_key)
                    .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                    .unwrap_or(false)
            }),
        }
    }

    /// Test-only pin of the gate for the rest of this process. A test that
    /// pins MUST hold the `#[serial]` env-gate lock for its whole body so it
    /// cannot interleave with a test pinning or reading a different value.
    #[cfg(test)]
    fn set_for_tests(&self, enabled: Option<bool>) {
        let code = match enabled {
            Some(false) => 1,
            Some(true) => 2,
            None => 0,
        };
        self.test_override.store(code, Ordering::Relaxed);
    }
}

static PAX_READER_GATE: EnvGate = EnvGate::new("PROXIMADB_DF_PAX_READER");
static PAX_RANGED_GATE: EnvGate = EnvGate::new("PROXIMADB_DF_PAX_RANGED");

/// `true` when the PAX-native OLAP scan is opted in (TD-OLAP-1 slice 1).
/// Default OFF — **do not enable in production until slice 2 dispatch is
/// wired** (see the TD-OLAP-1 slice-2 design record): with the gate ON the
/// scheduler STAMPS `DataFusionLocal` for pax-backed OLAP shapes, but the
/// dispatch block still requires `parquet_backed`, so Volcano serves while
/// the cost model attributes Volcano's measured costs to DataFusion cells
/// (attribution poisoning). Flipping this default is gated on the slice-2
/// requirements (WAL-delta reconciliation, path reconciliation,
/// `pax_backed` predicate refinement), not on the storage layout (which
/// defaulted to row-group Region D on 2026-08-28).
pub fn pax_reader_enabled() -> bool {
    PAX_READER_GATE.enabled()
}

/// `true` when the PAX-native reader should fetch a segment via **ranged reads**
/// (index-zone prune → `read_ranges` of surviving blocks only) instead of one
/// whole-file read (TD-DOC-PUSHDOWN-1). Default OFF — mixed-read-safe: falls back
/// to the whole-file path for any segment without a locatable v2 zone index, and
/// the whole-file path stays the default until the ranged path is baked (ADR-052
/// observe→flip). Gate: `PROXIMADB_DF_PAX_RANGED`.
pub fn pax_ranged_read_enabled() -> bool {
    PAX_RANGED_GATE.enabled()
}

/// Test-only: pin [`pax_ranged_read_enabled`] for this process (see
/// [`EnvGate`]). Hold the `#[serial]` env-gate lock while pinned.
#[cfg(test)]
pub(crate) fn set_pax_ranged_gate_for_tests(enabled: Option<bool>) {
    PAX_RANGED_GATE.set_for_tests(enabled);
}

/// Test-only: pin [`pax_reader_enabled`] for this process (see [`EnvGate`]).
#[cfg(test)]
pub(crate) fn set_pax_reader_gate_for_tests(enabled: Option<bool>) {
    PAX_READER_GATE.set_for_tests(enabled);
}

/// Smallest possible segment tail (`[body_len u32][PAXZ][SEGMENT_MAGIC 8]` at
/// minimum) — below this a file cannot carry a locatable index, so skip ranged.
const SEGMENT_INDEX_TRAILER_MIN: u64 = 16;

/// Initial tail suffix GET size when locating the segment index; grown ×4 on a
/// short suffix. 8 KiB holds a typical segment's index (~93 B/block ⇒ ~85 blocks)
/// in one GET while staying a small fraction of a modest segment — a large,
/// many-block segment grows one extra step (rare, cheap vs the body reads).
const RANGED_INITIAL_SUFFIX: u64 = 8 * 1024;

/// PAX-native OLAP split reader. Loads a PAX **segment** and iterates its blocks
/// via the canonical [`PaxSegmentScanner`] (each yielded block is a
/// [`PaxBlockReader`]), applies zone-map/bloom pruning from the pushed filters,
/// then decodes the projected relational stripes into one Arrow `RecordBatch`
/// per surviving block.
#[derive(Debug)]
pub struct PaxSplitReader {
    schema: SchemaRef,
    filesystem_factory: Arc<FilesystemFactory>,
    /// Column NAME (DataFusion/SQL-facing) → PAX `column_id`. The prune +
    /// decode APIs of `PaxBlockReader` key on `column_id: i32`.
    name_to_col_id: HashMap<String, i32>,
    /// Translated once at construction from the resolved physical filters.
    /// Empty ⇒ no pruning (correctness-safe). AND-semantics at `block_pruned`.
    prune_predicates: Vec<(String, ScalarPredicate)>,
    /// TD-OLAP-1 Test 2.3: Tenant ID for predicate filtering (optional).
    /// When set, blocks are pruned at scan time if tenant hash doesn't match.
    tenant_id: Option<String>,
    /// TD-OLAP-1 Test 2.3: Time range for predicate filtering (optional).
    /// When set, blocks are pruned if they don't overlap with [from_ns, to_ns].
    time_range: Option<(i64, i64)>,
    pub(super) text_cache: Option<Arc<TextProjectionCache>>,
}

impl PaxSplitReader {
    /// Construct a reader for `schema`, resolving filter→column-id pruning at
    /// build time. `filters` are the resolved physical filters (logical `Expr`s
    /// must be lowered to physical first — the caller's job in slice 2 routing;
    /// pass empty for the decode-only / test path).
    ///
    /// TD-OLAP-1 Test 2.3: `tenant_id` and `time_range` enable tenant/time
    /// predicate filtering at the storage layer. When `None`, no filtering is
    /// applied (backward-compatible with `ScanPredicate::default()`).
    pub fn new(
        schema: SchemaRef,
        filesystem_factory: Arc<FilesystemFactory>,
        name_to_col_id: HashMap<String, i32>,
        filters: Vec<Arc<dyn PhysicalExpr>>,
        tenant_id: Option<String>,
        time_range: Option<(i64, i64)>,
    ) -> Self {
        let mut prune_predicates = Vec::new();
        for f in &filters {
            prune_predicates.extend(pruning_predicates(f));
        }
        Self {
            schema,
            filesystem_factory,
            name_to_col_id,
            prune_predicates,
            tenant_id,
            time_range,
            text_cache: None,
        }
    }

    /// Whole-file read of the split's PAX bytes — the default path and the
    /// mixed-read-safe fallback for segments without a locatable v2 zone index.
    /// The pruning ranged path (fetch only surviving blocks) is [`Self::load_ranged`],
    /// engaged by `PROXIMADB_DF_PAX_RANGED` (TD-DOC-PUSHDOWN-1).
    async fn load_bytes(&self, split: &FileSplit) -> DFResult<Vec<u8>> {
        self.filesystem_factory
            .read_resident(&split.file_path)
            .await
            .map_err(|e| {
                DataFusionError::Execution(format!(
                    "PAX scan: read of {} failed: {e}",
                    split.file_path
                ))
            })
    }

    /// Ranged read (TD-DOC-PUSHDOWN-1): locate the segment index from a small tail
    /// suffix, prune blocks against the **index zone summary** (no block body GET),
    /// then `read_ranges` only the SURVIVING blocks and decode each to Arrow.
    ///
    /// NOTE: `read_ranges` issues one physical GET per surviving block unless
    /// the filesystem carries a range-coalescing policy (default: none). The
    /// byte win below is real; the request count is not reduced by batching
    /// alone. This
    /// is the byte-read win the whole-file [`Self::load_bytes`] path leaves on the
    /// table: a temporal/canonical-column predicate prunes whole blocks off the
    /// wire (`bytes_read` < segment, `range_gets` > 0), reusing the SAME
    /// [`BlockZoneSource`] prune logic as the decode path.
    ///
    /// Returns `Ok(None)` — signalling the caller to fall back to the whole-file
    /// path — when the segment has no locatable/zone-bearing index (legacy v1
    /// segments, tiny single-block segments), so it is mixed-read-safe with no
    /// flag-day.
    ///
    /// Two prune stages (TD-DOC-PUSHDOWN-1): **Stage A** prunes against the index
    /// zone summary (canonical columns, no per-block GET); **Stage B** — engaged only
    /// when a predicate targets a shredded/user column the summary can't evaluate —
    /// range-reads each surviving block's footer/metadata (NOT its body) into a
    /// [`BlockLayout`] and prunes on ALL columns, so a `props__<key>`-pruned block
    /// costs only its footer, never its body.
    pub(crate) async fn load_ranged(
        &self,
        split: &FileSplit,
        out_schema: &SchemaRef,
    ) -> DFResult<Option<Vec<RecordBatch>>> {
        let path = &split.file_path;
        // TD-USUB-8: prefer the object size the PLANNER already knows. The
        // segment locators get it free from `list()`, so the `HEAD` below is a
        // dependent round trip spent rediscovering a number we were handed —
        // and it is the first of the four in the cold-read chain, which nothing
        // else can start without. `None` ⇒ fall back to the HEAD (external or
        // hand-built splits that never carried a size).
        let len = match split.object_size {
            Some(size) => size,
            None => match self.filesystem_factory.object_size_resident(path).await {
                Ok(size) => size,
                Err(_) => return Ok(None), // no cheap size → fall back
            },
        };
        if len < SEGMENT_INDEX_TRAILER_MIN {
            return Ok(None);
        }

        // TD-USUB-8 slice 1: consult the GLOBAL SegmentIndexCache before paying
        // for the index at all.
        //
        // `RangedSegmentReader::open_with_cache` has skipped these reads for a
        // while, but only `record_store.rs` ever called it — this DataFusion lane
        // built its own `metadata` → prefix → footer sequence and re-paid the
        // whole chain on every read. The cache, the key type, and the stored type
        // (`SegmentIndex`) all already existed; nothing was wired.
        //
        // Safe to key on path alone because a PAX segment is IMMUTABLE once
        // written: flush and compaction emit fresh names rather than overwriting,
        // so a path never denotes different bytes. (The tenant is also already in
        // the path via `DrPathBuilder`; the tenant key below is for the cache's
        // own per-tenant fair-share accounting, not for isolation.)
        let cache_key = {
            let tenant: &str = self.tenant_id.as_deref().unwrap_or("");
            proximadb_cache::CacheKey::new(tenant, proximadb_cache::CacheKind::SegmentIndex, path)
        };
        let index_cache = crate::services::record_store::segment_index_cache();
        if let Some(cache) = index_cache.as_ref()
            && let Some(cached) = cache.get(&cache_key).await
        {
            // Warm: the prefix + footer (or the tail-probe loop) are skipped
            // entirely — two dependent round trips removed from this read.
            return self
                .load_ranged_with_index(split, (*cached).clone(), out_schema)
                .await;
        }

        // TD-PAXMETA-1 (ADR-098 D2.4): a segment whose collection-directory
        // entry carries a decode key bound to THIS object (the split's listed
        // size + ETag) takes its block table and per-RG zone stats from the
        // key — the same values the v4 footer holds, copied at publish — so a
        // cold read pays no prefix/footer round trip. Any miss (gate off, no
        // listed directory, no entry, stale binding) falls through to the
        // object's own metadata below, unchanged. The key-derived index is not
        // admitted to the SegmentIndexCache: the directory is itself the
        // cache, and only object-derived metadata is cached as the object's.
        if let Some(index) = self.directory_index(split, len).await {
            return self.load_ranged_with_index(split, index, out_schema).await;
        }

        // TD-PAXRG-1: a v4 row-group segment DECLARES its index (the coalesced
        // footer + per-RG MinMax stats) in the header-prefix — no PAXZ tail
        // probe. One small GET decides; the footer renders as the layout-neutral
        // `SegmentIndex` the prune/fetch stages below already consume.
        let prefix_len = (SEG_HEADER_PREFIX_LEN as u64).min(len);
        let prefix = self
            .filesystem_factory
            .read_range_resident(path, 0, prefix_len)
            .await
            .map_err(|e| DataFusionError::Execution(format!("PAX ranged header read: {e}")))?;
        let v4_index: Option<SegmentIndex> = if is_coalesced_segment(&prefix) {
            match SegmentHeaderPrefix::parse(&prefix) {
                Ok(h) if h.layout_version == SEG_LAYOUT_VERSION && h.footer_len > 0 => {
                    let body = self
                        .filesystem_factory
                        .read_range_resident(path, h.footer_off, h.footer_len)
                        .await
                        .map_err(|e| {
                            DataFusionError::Execution(format!("PAX ranged v4 footer read: {e}"))
                        })?;
                    SegmentFooterIndex::parse(&body).ok().map(|footer| {
                        let blocks = footer
                            .blocks
                            .iter()
                            .zip(&footer.block_stats)
                            .map(|(entry, stats)| BlockIndexEntry {
                                offset: entry.offset,
                                size: entry.size,
                                zone: stats.as_ref().map(|s| s.zone.clone()),
                                footer_stats: None,
                            })
                            .collect();
                        SegmentIndex { blocks }
                    })
                }
                _ => None,
            }
        } else {
            None
        };
        if let Some(v4_index) = v4_index {
            // Populate the cache so the next read of this immutable segment skips
            // the prefix + footer reads above.
            if let Some(cache) = index_cache.as_ref() {
                // Weight = the index's own footprint proxy (block count), so the
                // cache's fair-share accounting reflects what it is holding.
                let weight = v4_index.blocks.len().max(1) as u32;
                cache
                    .insert(
                        cache_key.clone(),
                        weight,
                        std::sync::Arc::new(v4_index.clone()),
                    )
                    .await;
            }
            // Fall through to the shared prune + ranged-fetch stages with the
            // v4 index (boxed to keep the async-block sizing uniform).
            return self
                .load_ranged_with_index(split, v4_index, out_schema)
                .await;
        }

        // Probe the tail for the segment index, growing ×4 on a short suffix. Every
        // physical read (here and below) is accounted by the filesystem layer's own
        // io_trace hooks (`record_range_gets` + `record_bytes_read`), so this method
        // records none itself — it would double-count.
        let mut probe = RANGED_INITIAL_SUFFIX.min(len);
        let index = loop {
            let start = len - probe;
            let suffix = self
                .filesystem_factory
                .read_range_resident(path, start, probe)
                .await
                .map_err(|e| DataFusionError::Execution(format!("PAX ranged tail read: {e}")))?;
            match SegmentIndex::locate_in_suffix(&suffix) {
                Ok(Some(idx)) => break idx,
                Ok(None) if probe < len => probe = (probe.saturating_mul(4)).min(len),
                // No index found even reading the whole file, or a corrupt tail:
                // fall back to the whole-file path (which surfaces real errors).
                Ok(None) | Err(_) => return Ok(None),
            }
        };
        // Cache the probed index too. An earlier draft populated the cache only
        // on the v4 branch, which left the legacy PAXZ path — the one this
        // fixture and every pre-v4 segment take — re-probing the tail on every
        // read. The probe is the more expensive of the two to repeat: it grows
        // x4 on a short suffix, so a miss can cost several dependent reads.
        if let Some(cache) = index_cache.as_ref() {
            let weight = index.blocks.len().max(1) as u32;
            cache
                .insert(
                    cache_key.clone(),
                    weight,
                    std::sync::Arc::new(index.clone()),
                )
                .await;
        }
        self.load_ranged_with_index(split, index, out_schema).await
    }

    /// TD-PAXMETA-1 (ADR-098 D2.4): the segment's [`SegmentIndex`] rebuilt from
    /// its collection-directory decode key, or `None` to keep today's path.
    ///
    /// Follows the `PROXIMADB_PAX_READ_DIRECTORY_DECODE_KEYS` discipline: the
    /// gate must be on, the collection directory must be the one the latest
    /// listing reported (`note_listing`, called by the segment locators), and
    /// the entry must match the split's listed `(size, ETag)` — an object
    /// rewritten since the directory was published never matches. Only a
    /// v4 (coalesced) header prefix is accepted, the same condition the
    /// footer branch below requires.
    async fn directory_index(&self, split: &FileSplit, len: u64) -> Option<SegmentIndex> {
        use crate::storage::engines::sst::centroid_directory_reader as reader;
        if !(reader::centroid_directory_read_enabled()
            && reader::directory_decode_keys_read_enabled())
        {
            return None;
        }
        let (dir_url, name) = split.file_path.rsplit_once('/')?;
        let fs = self.filesystem_factory.get_filesystem(dir_url).ok()?;
        let dir = reader::load_directory(fs.as_ref(), dir_url).await?;
        let entry = dir.segments.iter().find(|s| s.name == name)?;
        if !entry.key_matches_listing(Some(len), split.etag.as_deref()) {
            return None;
        }
        let key = entry.decode_key.as_ref()?;
        match SegmentHeaderPrefix::parse(&key.header_prefix) {
            Ok(h) if h.layout_version == SEG_LAYOUT_VERSION && h.footer_len > 0 => {}
            _ => return None,
        }
        if key.block_stats.len() != key.blocks.len() {
            return None;
        }
        let blocks = key
            .blocks
            .iter()
            .zip(&key.block_stats)
            .map(|(entry, stats)| BlockIndexEntry {
                offset: entry.offset,
                size: entry.size,
                zone: stats.as_ref().map(|s| s.zone.clone()),
                footer_stats: None,
            })
            .collect();
        Some(SegmentIndex { blocks })
    }

    /// Shared ranged stages (TD-PAXRG-1): prune + fetch, layout-agnostic —
    /// `index` is either the PAXZ v2 trailer (v1/v3 segments) or the v4
    /// footer's block table rendered with per-RG zone summaries.
    async fn load_ranged_with_index(
        &self,
        split: &FileSplit,
        index: SegmentIndex,
        out_schema: &SchemaRef,
    ) -> DFResult<Option<Vec<RecordBatch>>> {
        let path = &split.file_path;
        // Stage A — prune against the index zone summary (canonical columns; v1
        // entries carry no zone ⇒ conservatively keep). No per-block GET.
        let mut stage_a: Vec<&BlockIndexEntry> = Vec::new();
        for entry in &index.blocks {
            let pruned = match &entry.zone {
                Some(zone) => self.pruned_by(zone as &dyn BlockZoneSource),
                None => false,
            };
            if !pruned {
                stage_a.push(entry);
            }
        }
        io_trace::record_op_str("fetch_pax_ranged");

        // Stage B — shredded/user-column prune (Layer 2). Only when a predicate targets
        // a column the index summary can't evaluate: range-read each survivor's footer +
        // metadata into a `BlockLayout` (carries every column's bounds) and prune on ALL
        // columns before its body is fetched. A pruned block costs only its footer.
        // (io_trace `bytes_read`/`range_gets` accrue automatically per `read_range`.)
        let kept: Vec<&BlockIndexEntry> = if self.needs_footer_prune() {
            let mut kept = Vec::new();
            for entry in stage_a {
                match self
                    .block_layout_ranged(path, entry.offset, entry.size as u64)
                    .await
                {
                    Ok(layout) => {
                        if self.pruned_by(&layout as &dyn BlockZoneSource) {
                            continue; // pruned on a user column — never fetch the body
                        }
                        kept.push(entry);
                    }
                    // Footer read/parse failed ⇒ conservatively keep (decode re-prunes).
                    Err(_) => kept.push(entry),
                }
            }
            kept
        } else {
            stage_a
        };

        if kept.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let projection = self.text_cache.as_ref().and_then(|cache| {
            let [field] = out_schema.fields().as_ref() else {
                return None;
            };
            if field.data_type() != &DataType::Utf8 {
                return None;
            }
            let column = *self.name_to_col_id.get(field.name())?;
            let key = TextProjectionCache::key(self.tenant_id.as_deref(), split, column);
            Some((cache, key, column))
        });
        if let Some((cache, key, _)) = &projection
            && let Some(batches) = cache
                .read(key, &self.filesystem_factory, path, &kept, out_schema)
                .await?
        {
            return Ok(Some(batches));
        }
        let ranges: Vec<std::ops::Range<u64>> = kept
            .iter()
            .map(|e| {
                e.offset
                    .checked_add(u64::from(e.size))
                    .map(|end| e.offset..end)
                    .ok_or_else(|| DataFusionError::Execution("PAX block range overflow".into()))
            })
            .collect::<DFResult<_>>()?;
        let bufs = self
            .filesystem_factory
            .read_ranges_prefetch_resident(path, ranges)
            .await
            .map_err(|e| DataFusionError::Execution(format!("PAX ranged block read: {e}")))?;
        if bufs.len() != kept.len() {
            return Err(DataFusionError::Execution(
                "PAX block range count mismatch".into(),
            ));
        }
        let mut stripes = Vec::new();
        let mut batches = Vec::with_capacity(bufs.len());
        for (buf, entry) in bufs.iter().zip(&kept) {
            if buf.len() != entry.size as usize {
                return Err(DataFusionError::Execution(
                    "PAX block range length mismatch".into(),
                ));
            }
            let reader = PaxBlockReader::open(buf).map_err(|e| {
                DataFusionError::Execution(format!(
                    "PAX block at byte {} cannot be read: {e}",
                    entry.offset
                ))
            })?;
            if reader.header().block_size != entry.size {
                return Err(DataFusionError::Execution(
                    "PAX block size differs from its index entry".into(),
                ));
            }
            if !self.in_scope(&reader)? {
                continue;
            }
            // Defence-in-depth: the index summary prunes on canonical columns only;
            // re-run the full prune on the decoded block (idempotent, cheap).
            if self.block_pruned(&reader) {
                continue;
            }
            if let Some((_, _, column)) = &projection
                && let Some(descriptor) = reader
                    .verified_text_stripe(*column)
                    .map_err(|e| DataFusionError::Execution(format!("PAX text descriptor: {e}")))?
            {
                stripes.push(text_projection::Stripe {
                    offset: entry.offset,
                    size: entry.size,
                    descriptor,
                });
            }
            let arrays: Vec<ArrayRef> = out_schema
                .fields()
                .iter()
                .map(|f| self.decode_column(&reader, f))
                .collect::<DFResult<_>>()?;
            let batch = RecordBatch::try_new(out_schema.clone(), arrays).map_err(|e| {
                DataFusionError::Execution(format!("PAX ranged batch build failed: {e}"))
            })?;
            batches.push(batch);
        }
        if let Some((cache, key, _)) = projection
            && stripes.len() == kept.len()
        {
            cache.remember(key, stripes).await;
        }
        Ok(Some(batches))
    }

    /// `true` when any prune predicate targets a column the index zone summary does
    /// NOT carry (a shredded/user column, or a non-summarized canonical column) — the
    /// case where a per-block footer read (Stage B) can prune beyond the index summary.
    /// When every predicate is on a summarized canonical column, Stage A suffices and
    /// no footer GETs are issued.
    fn needs_footer_prune(&self) -> bool {
        self.prune_predicates.iter().any(|(name, _)| {
            self.name_to_col_id
                .get(name)
                .is_some_and(|&cid| !is_canonical_zone_col(cid))
        })
    }

    /// Range-read one block's footer + metadata extent (NO stripe/body bytes) and
    /// assemble a [`BlockLayout`] — per-block statistics carrying EVERY column's bounds
    /// (incl. shredded user columns), so a body-free prune can run. Mirrors
    /// `RangedSegmentReader::build_block_layout` in the `FilesystemFactory` world:
    /// one GET for the trailing footer, one for the contiguous metadata extent (both
    /// accounted by the filesystem layer's io_trace hooks).
    async fn block_layout_ranged(
        &self,
        path: &str,
        block_offset: u64,
        block_size: u64,
    ) -> DFResult<BlockLayout> {
        let footer_start = block_size - BLOCK_FOOTER_SIZE as u64;
        let tail = self
            .filesystem_factory
            .read_range_resident(path, block_offset + footer_start, BLOCK_FOOTER_SIZE as u64)
            .await
            .map_err(|e| DataFusionError::Execution(format!("PAX footer read: {e}")))?;
        let footer = BlockFooter::from_bytes(&tail)
            .map_err(|e| DataFusionError::Execution(format!("PAX footer parse: {e}")))?;
        // The col-meta / vparam / rgdir regions are contiguous below the footer; one
        // ranged read of [meta_start, footer_start) covers them (no stripe bytes).
        let mr = metadata_ranges(&footer, block_size);
        let mut meta_start = mr.col_meta.start;
        if let Some(r) = &mr.vparam {
            meta_start = meta_start.min(r.start);
        }
        if let Some(r) = &mr.rgdir {
            meta_start = meta_start.min(r.start);
        }
        let meta_buf = if footer_start > meta_start {
            self.filesystem_factory
                .read_range_resident(path, block_offset + meta_start, footer_start - meta_start)
                .await
                .map_err(|e| DataFusionError::Execution(format!("PAX meta read: {e}")))?
        } else {
            Vec::new()
        };
        let col_meta = slice_meta(&meta_buf, meta_start, &mr.col_meta)?;
        let vparam = match &mr.vparam {
            Some(r) => Some(slice_meta(&meta_buf, meta_start, r)?),
            None => None,
        };
        let rgdir = match &mr.rgdir {
            Some(r) => Some(slice_meta(&meta_buf, meta_start, r)?),
            None => None,
        };
        BlockLayout::assemble(footer, col_meta, vparam, rgdir)
            .map_err(|e| DataFusionError::Execution(format!("PAX assemble layout: {e}")))
    }

    /// Core decode (no I/O): segment bytes → [`PaxSegmentScanner`] → per-block
    /// prune → decode → one `RecordBatch` per surviving block. Pure / SRP
    /// boundary so the bridge + prune stack can be exercised without a filesystem.
    ///
    /// Real `.pax` files are *segments* (`[blocks][index][SEGMENT_MAGIC]`); a bare
    /// `PaxBlockReader::open(whole_file)` CRC-fails on them, so the segment
    /// scanner is mandatory (slice 1.5 fix to #706).
    fn decode_segment(&self, bytes: &[u8], out_schema: &SchemaRef) -> DFResult<Vec<RecordBatch>> {
        let mut scanner =
            PaxSegmentScanner::from_bytes(bytes.to_vec(), ScanPredicate::default())
                .map_err(|e| DataFusionError::Execution(format!("PAX segment open failed: {e}")))?;
        let mut batches = Vec::new();
        while let Some(reader) = scanner
            .try_next_block()
            .map_err(|e| DataFusionError::Execution(format!("PAX block open failed: {e}")))?
        {
            if !self.in_scope(&reader)? {
                continue;
            }
            if self.block_pruned(&reader) {
                trace!("PAX scan: block pruned by zone map");
                continue;
            }
            let arrays: Vec<ArrayRef> = out_schema
                .fields()
                .iter()
                .map(|f| self.decode_column(&reader, f))
                .collect::<DFResult<_>>()?;
            let batch = RecordBatch::try_new(out_schema.clone(), arrays)
                .map_err(|e| DataFusionError::Execution(format!("PAX batch build failed: {e}")))?;
            batches.push(batch);
        }
        Ok(batches)
    }

    // The catalog must authorize the immutable split set. A hash can exclude
    // a block but cannot resolve mixed rows. Never cache or emit such a block
    // for a scoped reader. Catalog-stamped segments may omit the tenant stripe.
    fn in_scope(&self, reader: &PaxBlockReader<'_>) -> DFResult<bool> {
        if self
            .time_range
            .is_some_and(|(from, to)| !reader.time_overlaps(from, to))
        {
            return Ok(false);
        }
        let Some(tenant) = self.tenant_id.as_deref() else {
            return Ok(true);
        };
        if !reader.tenant_matches(proximadb_block_format::fnv1a_hash(tenant)) {
            return Ok(false);
        }
        if reader.header().tenant_id_hash == 0 {
            return Err(DataFusionError::Execution(
                "PAX ambiguous tenant in scoped scan".into(),
            ));
        }
        if let Some(ids) = reader
            .decode_str_stripe_checked(proximadb_block_format::col_id::TENANT_ID)
            .map_err(|e| DataFusionError::Execution(format!("PAX tenant stripe: {e}")))?
            && (ids.len() != reader.row_count() as usize
                || ids.iter().any(|id| id.as_deref() != Some(tenant)))
        {
            return Err(DataFusionError::Execution(
                "PAX inconsistent tenant stripe".into(),
            ));
        }
        Ok(true)
    }

    /// AND-semantics prune over any [`BlockZoneSource`] (a decoded [`PaxBlockReader`]
    /// or the index [`BlockZoneSummary`]): returns `true` if ANY conjunctive
    /// predicate provably excludes the block. Unknown column/operator ⇒ no prune.
    fn pruned_by(&self, src: &dyn BlockZoneSource) -> bool {
        self.prune_predicates.iter().any(|(name, pred)| {
            let Some(&cid) = self.name_to_col_id.get(name) else {
                return false; // unknown column → cannot prune
            };
            !block_may_contain(src, cid, pred)
        })
    }

    /// AND-semantics block prune on a decoded block. Unrecognized column/operator
    /// ⇒ no prune.
    fn block_pruned(&self, reader: &PaxBlockReader) -> bool {
        self.pruned_by(reader)
    }

    /// Decode one column by its DataFusion field (name → PAX column_id → typed stripe).
    /// The target Arrow type is type-directed for the `props` tail: a `Utf8` field
    /// reconstructs the document JSON object from the msgpack tail (the `documents()`
    /// surface, TD-DOC-PUSHDOWN-1); a `Binary` field emits the raw msgpack bytes.
    ///
    /// TD-OLAP-1 Test 2.4: Vector stripe decode for f32 vectors (ColumnRole::Vector).
    fn decode_column(&self, reader: &PaxBlockReader, field: &Field) -> DFResult<ArrayRef> {
        let name = field.name();
        let cid = *self
            .name_to_col_id
            .get(name)
            .ok_or_else(|| DataFusionError::Execution(format!("PAX: no column_id for {name}")))?;
        let meta = reader
            .column_metas()
            .iter()
            .find(|m| m.column_id == cid)
            .ok_or_else(|| {
                DataFusionError::Execution(format!("PAX: column {name} (id {cid}) not in block"))
            })?;
        // TypeId bytes (proximadb_codec): I64=0x03, F64=0x02, F32=0x01;
        // 0xff = variable-length (string/bytes).
        Ok(match (meta.data_type_id, meta.role) {
            (0x03, _) => Arc::new(Int64Array::from(decode_i64(reader, cid, name)?)),
            (0x02, _) => Arc::new(Float64Array::from(decode_f64(reader, cid, name)?)),
            (0xff, ColumnRole::Props) if field.data_type() == &DataType::Utf8 => {
                Arc::new(StringArray::from(decode_props_json(reader, cid, name)?))
            }
            (0xff, ColumnRole::Props) => {
                Arc::new(BinaryArray::from_iter(decode_bytes(reader, cid, name)?))
            }
            (0xff, ColumnRole::Vector) => {
                // TD-OLAP-1 Test 2.4: f32 vector stripe decode
                // Strict, and the cause is carried: a RaBitQ stripe written with a
                // rotation this build rejects must reach the caller as the re-ingest
                // instruction rather than as a generic "decode failed".
                let vectors = reader
                    .decode_f32_vec_stripe_strict(cid)
                    .map_err(|cause| {
                        DataFusionError::Execution(format!(
                            "PAX: vector column {name} (id {cid}) cannot be read: {cause:#}"
                        ))
                    })?
                    .ok_or_else(|| {
                        DataFusionError::Execution(format!(
                            "PAX: vector column {name} (id {cid}) is absent"
                        ))
                    })?;
                Arc::new(Self::decode_f32_vectors_to_arrow(
                    vectors,
                    field.data_type(),
                )?)
            }
            (0xff, _) => Arc::new(StringArray::from(decode_str(reader, cid, name)?)),
            (other, _) => {
                return Err(DataFusionError::NotImplemented(format!(
                    "PAX data_type_id {other:#x} for {name} (slice 1 covers i64/f64/str/bytes; \
                     f32 vector decode is now implemented)"
                )));
            }
        })
    }

    /// TD-OLAP-1 Test 2.4: Convert f32 vector data to Arrow arrays.
    ///
    /// Takes `Vec<Option<Vec<f32>>>` from `PaxBlockReader::decode_f32_vec_stripe`
    /// and converts it to the appropriate Arrow array type (List<Float32> or
    /// FixedSizeList<Float32>).
    fn decode_f32_vectors_to_arrow(
        vectors: Vec<Option<Vec<f32>>>,
        target_type: &DataType,
    ) -> DFResult<ArrayRef> {
        match target_type {
            DataType::List(field) if matches!(*field.data_type(), DataType::Float32) => {
                // Variable-length vectors: List<Float32>
                let mut builder = ListBuilder::new(Float32Builder::new());
                for vec_opt in vectors {
                    if let Some(vec) = vec_opt {
                        builder.values().append_slice(&vec);
                        builder.append(true);
                    } else {
                        builder.append(false);
                    }
                }
                Ok(Arc::new(builder.finish()))
            }
            DataType::FixedSizeList(field, size)
                if matches!(*field.data_type(), DataType::Float32) =>
            {
                // Fixed-size vectors: FixedSizeList<Float32, N>
                let mut values = Vec::new();

                for vec_opt in &vectors {
                    if let Some(vec) = vec_opt {
                        if vec.len() != *size as usize {
                            return Err(DataFusionError::Execution(format!(
                                "Vector size mismatch: expected {}, got {}",
                                size,
                                vec.len()
                            )));
                        }
                        values.extend_from_slice(vec);
                    } else {
                        return Err(DataFusionError::Execution(
                            "Null vectors not supported in FixedSizeList".to_string(),
                        ));
                    }
                }

                let values_array = Arc::new(Float32Array::from(values));
                Ok(Arc::new(FixedSizeListArray::new(
                    field.clone(),
                    *size,
                    values_array,
                    None, // nulls
                )))
            }
            _ => Err(DataFusionError::Execution(format!(
                "Unsupported target type for vectors: {}",
                target_type
            ))),
        }
    }
}

#[async_trait]
impl SplitReader for PaxSplitReader {
    async fn read_split(
        &self,
        split: &FileSplit,
        projection: Option<&[usize]>,
        _batch_size: usize,
    ) -> DFResult<SendableRecordBatchStream> {
        let out_schema = match projection {
            Some(idx) => Arc::new(
                self.schema
                    .project(idx)
                    .map_err(|e| DataFusionError::Execution(format!("projection: {e}")))?,
            ),
            None => self.schema.clone(),
        };
        // Ranged path (default-OFF): prune whole blocks off the wire via the index
        // zone summary, fetch only survivors. Falls back to the whole-file read for
        // any segment without a locatable v2 zone index (mixed-read-safe).
        let of_segment = |e: DataFusionError| {
            DataFusionError::Execution(format!("PAX scan of {}: {e}", split.file_path))
        };
        let batches = match if pax_ranged_read_enabled() {
            self.load_ranged(split, &out_schema)
                .await
                .map_err(of_segment)?
        } else {
            None
        } {
            Some(batches) => batches,
            None => {
                let bytes = self.load_bytes(split).await?;
                self.decode_segment(&bytes, &out_schema)
                    .map_err(of_segment)?
            }
        };
        if batches.is_empty() {
            Ok(Box::pin(EmptyRecordBatchStream::new(out_schema)))
        } else {
            Ok(Box::pin(RecordBatchStreamAdapter::new(
                out_schema,
                stream::iter(batches.into_iter().map(Ok)),
            )))
        }
    }

    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn engine_type(&self) -> EngineType {
        // No `Pax` variant exists (PAX is the SST block format); slice 2 may add one.
        EngineType::Sst
    }

    fn supports_filter_pushdown(&self) -> bool {
        true
    }

    fn supports_projection_pushdown(&self) -> bool {
        true
    }
}

// ---- free helpers (no `&self`, reusable / testable in isolation) ----

fn decode_i64(reader: &PaxBlockReader, cid: i32, name: &str) -> DFResult<Vec<Option<i64>>> {
    reader.decode_i64_stripe(cid).ok_or_else(|| {
        DataFusionError::Execution(format!("PAX: i64 decode failed for {name} (id {cid})"))
    })
}

fn decode_f64(reader: &PaxBlockReader, cid: i32, name: &str) -> DFResult<Vec<Option<f64>>> {
    reader.decode_f64_stripe(cid).ok_or_else(|| {
        DataFusionError::Execution(format!("PAX: f64 decode failed for {name} (id {cid})"))
    })
}

fn decode_str(reader: &PaxBlockReader, cid: i32, name: &str) -> DFResult<Vec<Option<String>>> {
    reader.decode_str_stripe(cid).ok_or_else(|| {
        DataFusionError::Execution(format!("PAX: str decode failed for {name} (id {cid})"))
    })
}

fn decode_bytes(reader: &PaxBlockReader, cid: i32, name: &str) -> DFResult<Vec<Option<Vec<u8>>>> {
    reader.decode_bytes_stripe(cid).ok_or_else(|| {
        DataFusionError::Execution(format!("PAX: bytes decode failed for {name} (id {cid})"))
    })
}

/// Decode the `props` tail (msgpack-serialized [`proximadb_records::ProximaTree`] per row)
/// into JSON-object strings — the `documents()` surface (TD-DOC-PUSHDOWN-1). Reuses the SAME
/// `ProximaTree → JSON` mapping the in-memory document scan uses (`proxima_tree_to_json_map`),
/// so a document read is identical whether served by the PAX scan or the MemTable path. A row
/// whose msgpack fails to parse yields an empty object (defensive; never panics).
fn decode_props_json(
    reader: &PaxBlockReader,
    cid: i32,
    name: &str,
) -> DFResult<Vec<Option<String>>> {
    use proximadb_records::ProximaTree;
    Ok(decode_bytes(reader, cid, name)?
        .into_iter()
        .map(|opt| {
            opt.map(|bytes| match rmp_serde::from_slice::<ProximaTree>(&bytes) {
                Ok(tree) => {
                    let map: serde_json::Map<String, serde_json::Value> =
                        crate::core::search::sql_value_filter::proxima_tree_to_json_map(&tree)
                            .into_iter()
                            .collect();
                    serde_json::to_string(&serde_json::Value::Object(map)).unwrap_or_default()
                }
                Err(_) => "{}".to_string(),
            })
        })
        .collect())
}

/// `true` iff the block MAY contain a row satisfying `pred` (i.e. NOT pruned).
/// Conservative: any unrecognized shape returns `true` (cannot prune). Operates on
/// any [`BlockZoneSource`] so the SAME logic prunes a decoded block AND the
/// index-only zone summary of the ranged read path.
fn block_may_contain(src: &dyn BlockZoneSource, cid: i32, pred: &ScalarPredicate) -> bool {
    use ScalarPredicate as P;
    use ScalarValue as V;
    match pred {
        // Point equality → i64 zone point / f64 degenerate range / string bloom+hash.
        P::Equal(V::Int64(v)) => src.may_contain_i64(cid, *v),
        P::Equal(V::Float64(v)) => src.range_overlaps_f64(cid, *v, *v),
        P::Equal(V::String(s)) => src.may_contain_str(cid, s),
        // i64 ranges: Gt/GtEq ⇒ [v, MAX]; Lt/LtEq ⇒ [MIN, v]; Between ⇒ [lo, hi].
        P::GreaterThan(V::Int64(v)) | P::GreaterThanOrEqual(V::Int64(v)) => {
            src.range_overlaps_i64(cid, *v, i64::MAX)
        }
        P::LessThan(V::Int64(v)) | P::LessThanOrEqual(V::Int64(v)) => {
            src.range_overlaps_i64(cid, i64::MIN, *v)
        }
        P::Between(V::Int64(lo), V::Int64(hi)) => src.range_overlaps_i64(cid, *lo, *hi),
        // f64 ranges.
        P::GreaterThan(V::Float64(v)) | P::GreaterThanOrEqual(V::Float64(v)) => {
            src.range_overlaps_f64(cid, *v, f64::INFINITY)
        }
        P::LessThan(V::Float64(v)) | P::LessThanOrEqual(V::Float64(v)) => {
            src.range_overlaps_f64(cid, f64::NEG_INFINITY, *v)
        }
        P::Between(V::Float64(lo), V::Float64(hi)) => src.range_overlaps_f64(cid, *lo, *hi),
        // NotEqual / IsNull / IsNotNull / In / Bool / Null / type-mismatched ⇒ cannot prune.
        _ => true,
    }
}

/// `true` for the canonical columns whose bounds the index [`BlockZoneSummary`]
/// carries inline (so Stage A can prune them with no per-block GET). Predicates on
/// any other column need the Stage-B footer read to prune.
fn is_canonical_zone_col(cid: i32) -> bool {
    use proximadb_block_format::col_id;
    matches!(
        cid,
        col_id::CREATED_AT
            | col_id::UPDATED_AT
            | col_id::VALID_FROM
            | col_id::VALID_TO
            | col_id::EDGE_WEIGHT
    )
}

/// Slice a block-relative metadata `range` from a buffer that begins at block-relative
/// `base`. Bounds-checked so a corrupt footer offset is a clean error, not a panic
/// (mirrors `RangedSegmentReader::slice_meta`).
fn slice_meta<'a>(buf: &'a [u8], base: u64, range: &std::ops::Range<u64>) -> DFResult<&'a [u8]> {
    let start = (range.start.saturating_sub(base)) as usize;
    let end = (range.end.saturating_sub(base)) as usize;
    buf.get(start..end).ok_or_else(|| {
        DataFusionError::Execution(format!(
            "PAX meta slice {range:?} outside buffer (base {base}, len {})",
            buf.len()
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::logical_expr::Operator;
    use datafusion::physical_expr::expressions::{BinaryExpr, col, lit};
    use proximadb_block_format::{VectorQuant, col_id};
    use proximadb_records::ProximaRecord;

    use crate::storage::engines::sst::segment_format::write_pax_segment;

    fn record(oid: &str, tenant: &str, ts: i64) -> ProximaRecord {
        ProximaRecord {
            oid: oid.into(),
            tenant_id: tenant.into(),
            created_at_ns: ts,
            updated_at_ns: ts,
            ..Default::default()
        }
    }

    /// Write a REAL `.pax` segment (`[blocks][index][SEGMENT_MAGIC]`) with two
    /// records and return its bytes. This is the live SST format — a bare
    /// `PaxBlockReader::open(whole_file)` CRC-fails on it (the #706 latent bug
    /// this slice fixes).
    fn segment_bytes(r1: i64, r2: i64) -> Vec<u8> {
        let records = vec![record("r1", "t", r1), record("r2", "t", r2)];
        let tmp = tempfile::tempdir().expect("tempdir");
        let path = tmp.path().join("seg.pax");
        write_pax_segment(&path, &records, "col", 0, VectorQuant::Auto, None, None)
            .expect("write_pax_segment");
        std::fs::read(&path).expect("read segment back")
    }

    /// `[created_at]` schema + its name→column_id map.
    fn created_at_schema() -> (SchemaRef, HashMap<String, i32>) {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "created_at",
            DataType::Int64,
            true,
        )]));
        let map = HashMap::from([(String::from("created_at"), col_id::CREATED_AT)]);
        (schema, map)
    }

    async fn new_reader(
        schema: SchemaRef,
        map: HashMap<String, i32>,
        filters: Vec<Arc<dyn PhysicalExpr>>,
    ) -> PaxSplitReader {
        let fs = Arc::new(FilesystemFactory::create_default().await.unwrap());
        PaxSplitReader::new(schema, fs, map, filters, None, None)
    }

    #[tokio::test]
    async fn decodes_real_segment_to_arrow() {
        // The segment's block has a created_at zone map of [1000, 3000].
        let bytes = segment_bytes(1000, 3000);
        let (schema, map) = created_at_schema();
        let reader = new_reader(schema.clone(), map, vec![]).await;

        let batches = reader.decode_segment(&bytes, &schema).unwrap();
        assert_eq!(batches.len(), 1, "one block ⇒ one batch");
        let batch = &batches[0];
        assert_eq!(batch.num_rows(), 2);
        let ca = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(ca.value(0), 1000);
        assert_eq!(ca.value(1), 3000);
    }

    /// Flatten the `created_at` column of a batch set into a sorted `Vec<i64>` for
    /// order-independent row-set comparison.
    fn collect_created_at(batches: &[RecordBatch]) -> Vec<i64> {
        let mut v = Vec::new();
        for b in batches {
            let ca = b
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("created_at is Int64");
            for i in 0..b.num_rows() {
                v.push(ca.value(i));
            }
        }
        v.sort_unstable();
        v
    }

    /// Write a MULTI-block `.pax` segment (`n` rows, `created_at = (i+1)*1000`, a
    /// tiny target block so each block spans a small disjoint `created_at` range)
    /// and return its discovered [`FileSplit`] + on-disk size.
    async fn multiblock_split(
        dir: &std::path::Path,
        n: i64,
        target_block: usize,
        fs: &Arc<FilesystemFactory>,
    ) -> (crate::storage::formats::FileSplit, u64) {
        let records: Vec<_> = (0..n)
            .map(|i| record(&format!("r{i:04}"), "t", (i + 1) * 1000))
            .collect();
        let path = dir.join("seg.pax");
        write_pax_segment(
            &path,
            &records,
            "col",
            0,
            VectorQuant::Auto,
            Some(target_block),
            None, // destination_url
        )
        .expect("write_pax_segment");
        let file_len = std::fs::metadata(&path).unwrap().len();
        let base = format!("{}", dir.display());
        let splits =
            crate::datafusion::engine_adapters::pax_segment_locator::discover_pax_segments(
                &base, fs,
            )
            .await
            .unwrap();
        let split = splits
            .into_iter()
            .find(|s| s.file_path.ends_with("seg.pax"))
            .expect("discovered seg.pax split");
        (split, file_len)
    }

    /// TD-USUB-8 slices 1–2: the second read of an immutable segment must not
    /// re-fetch its index, and the saving is a fixed DEPTH ratchet.
    ///
    /// `FooterCache`/`SegmentIndexCache` and `open_with_cache` already existed,
    /// but only `record_store.rs` used them — this lane rebuilt the index from
    /// the object on every read.
    ///
    /// The assertion is `cold - warm == 3`, not `warm < cold`: the gap IS the
    /// index-acquisition cost, and those reads are strictly dependent, so a
    /// comparison against a moving target would not catch a regression. See
    /// `docs/_internal/status/PAX_DATAFUSION_READ_DEPTH_2026_09_27.adoc`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn warm_read_skips_the_index_fetch() {
        // 8 MiB pool, 4 MiB per-tenant ceiling — ample for one segment index.
        crate::services::record_store::init_segment_caches(
            proximadb_cache::CacheBudget::new(8 << 20, 4 << 20),
            None,
        );

        let tmp = tempfile::tempdir().expect("tempdir");
        let fs = Arc::new(FilesystemFactory::create_default().await.unwrap());
        let (split, _len) = multiblock_split(tmp.path(), 200, 400, &fs).await;
        let (schema, map) = created_at_schema();
        let reader = PaxSplitReader::new(schema.clone(), fs.clone(), map, vec![], None, None);

        let cold = io_trace::scope(async {
            reader
                .load_ranged(&split, &schema)
                .await
                .unwrap()
                .expect("ranged path");
            io_trace::snapshot().expect("scope active").range_gets
        })
        .await;

        let warm = io_trace::scope(async {
            reader
                .load_ranged(&split, &schema)
                .await
                .unwrap()
                .expect("ranged path");
            io_trace::snapshot().expect("scope active").range_gets
        })
        .await;

        // TD-USUB-8 slice 2 — DEPTH RATCHET, printed for the evidence artifact.
        //
        // Read the difference, not the totals. The warm/cold gap is the
        // index-acquisition cost, and those reads are STRICTLY DEPENDENT: the
        // header prefix must return before the probe can start, and each probe
        // iteration before the next. Nothing can be fetched until they finish, so
        // they sit on the critical path and set latency.
        //
        // The remaining reads are per-surviving-block stripe fetches. They depend
        // on the index but not on each other, so they are a WIDTH concern
        // (addressed by range coalescing), not depth. Reporting the saving as a
        // percentage of total requests would measure the wrong thing — ADR-033
        // ranks DEPTH above WIDTH for exactly this reason.
        // `saturating_sub`, not `-`: both are u64, and a regression that made a
        // warm read COSTLIER than a cold one would panic with "attempt to
        // subtract with overflow" before printing — losing exactly the
        // diagnostic a future reader needs. Saturating to 0 still fails the
        // assertion, but fails it legibly.
        let index_acquisition = cold.saturating_sub(warm);
        println!(
            "DEPTH cold_range_gets={cold} warm_range_gets={warm} index_acquisition={index_acquisition}"
        );
        assert_eq!(
            index_acquisition, 3,
            "index acquisition should cost exactly 3 dependent reads for this v2 \
             fixture (header prefix + 2 probe iterations), and a warm read should \
             pay none of them. A change here means the index-acquisition path \
             changed — re-derive it rather than adjusting the number: this is the \
             DEPTH term ADR-033 ranks dominant. cold={cold} warm={warm}"
        );
    }

    /// TD-PAXMETA-1 (ADR-098 D2.4) — DEPTH pin modeled on
    /// `warm_read_skips_the_index_fetch`: a COLD read of a segment whose
    /// collection-directory decode key is bound to the listed object pays no
    /// index-acquisition round trip — it costs exactly what a SegmentIndexCache
    /// warm read costs (`cold - warm == 0`). Negative control: the same split
    /// with an ETag the key did not record (the object was rewritten) is not
    /// trusted; it falls back to the v4 header-prefix + footer reads (2
    /// dependent GETs on top of the warm cost). Rows are identical on every arm.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[serial_test::serial]
    async fn directory_key_cold_read_skips_the_index_fetch() {
        use crate::storage::engines::sst::centroid_directory_publisher::publish_centroid_directory;
        use crate::storage::engines::sst::centroid_directory_reader::load_directory;
        use crate::storage::engines::sst::segment_format::write_pax_segment_compacted;
        use proximadb_records::EmbeddingCell;

        const GATES: [(&str, &str); 5] = [
            ("PROXIMADB_PAX_COALESCED_RABITQ", "1"),
            ("PROXIMADB_PAX_WRITE_A0_TRAIN", "1"),
            ("PROXIMADB_IVF_K", "4"),
            ("PROXIMADB_PAX_WRITE_DIRECTORY_DECODE_KEYS", "1"),
            ("PROXIMADB_PAX_READ_DIRECTORY_DECODE_KEYS", "1"),
        ];
        // SAFETY: nextest runs each test in its own process; #[serial] keeps
        // the gate world private in the shared `cargo test --lib` process.
        unsafe {
            for (gate, value) in GATES {
                std::env::set_var(gate, value);
            }
        }
        crate::services::record_store::init_segment_caches(
            proximadb_cache::CacheBudget::new(8 << 20, 4 << 20),
            None,
        );

        let tmp = tempfile::tempdir().expect("tempdir");
        let records: Vec<_> = (0..300i64)
            .map(|i| {
                let mut r = record(&format!("r{i:04}"), "t", (i + 1) * 1000);
                r.embeddings.push(EmbeddingCell::new_fp32(
                    "",
                    "dense",
                    16,
                    (0..16usize)
                        .map(|d| (((i as usize * 131 + d * 17) % 251) as f32) * 0.01)
                        .collect(),
                ));
                r
            })
            .collect();
        write_pax_segment_compacted(
            &tmp.path().join("seg.pax"),
            &records,
            "col",
            1,
            VectorQuant::RaBitQ,
            VectorQuant::Sq8,
            true,
            Some(16 * 1024),
            None,
        )
        .expect("write coalesced segment");
        let fs = Arc::new(FilesystemFactory::create_default().await.unwrap());
        let base = format!("{}", tmp.path().display());
        let dir_fs = fs.get_filesystem(&base).unwrap();
        assert_eq!(
            publish_centroid_directory(dir_fs.as_ref(), &base)
                .await
                .unwrap(),
            Some(1),
            "the directory publishes generation 1"
        );
        // The locator's LIST records the directory generation and the split's
        // (size, ETag) binding.
        let split = crate::datafusion::engine_adapters::pax_segment_locator::discover_pax_segments(
            &base, &fs,
        )
        .await
        .unwrap()
        .into_iter()
        .find(|s| s.file_path.ends_with("seg.pax"))
        .expect("discovered seg.pax split");
        // Steady state: the directory is loaded once per collection
        // generation, not per read — pre-warm it outside the measurement.
        load_directory(dir_fs.as_ref(), &base)
            .await
            .expect("published directory loads");

        let (schema, map) = created_at_schema();
        let reader = PaxSplitReader::new(schema.clone(), fs.clone(), map, vec![], None, None);
        let measure = |split: crate::storage::formats::FileSplit| {
            let reader = &reader;
            let schema = schema.clone();
            async move {
                io_trace::scope(async move {
                    let batches = reader
                        .load_ranged(&split, &schema)
                        .await
                        .unwrap()
                        .expect("ranged path");
                    let gets = io_trace::snapshot().expect("scope active").range_gets;
                    (gets, collect_created_at(&batches))
                })
                .await
            }
        };

        // 1. Directory-covered cold read (the SegmentIndexCache is empty for
        //    this path: the directory path does not populate it).
        let (dir_cold, dir_rows) = measure(split.clone()).await;
        // 2. Negative control: a stale binding falls back to the object's own
        //    v4 metadata (prefix + footer), which then populates the cache.
        let stale = split.clone().with_etag(Some("rewritten".into()));
        let (stale_cold, stale_rows) = measure(stale.clone()).await;
        // 3. Cache-warm read: no index acquisition at all.
        let (warm, warm_rows) = measure(stale).await;

        unsafe {
            for (gate, _) in GATES {
                std::env::remove_var(gate);
            }
        }
        println!(
            "DEPTH directory_cold_range_gets={dir_cold} stale_cold_range_gets={stale_cold} \
             warm_range_gets={warm}"
        );
        assert_eq!(dir_rows.len(), 300, "every row decodes");
        assert_eq!(
            dir_rows, stale_rows,
            "the directory index changes no result"
        );
        assert_eq!(dir_rows, warm_rows);
        assert_eq!(
            stale_cold.saturating_sub(warm),
            2,
            "negative control: a stale ETag is not trusted — the v4 fallback pays \
             the header prefix + footer reads. stale_cold={stale_cold} warm={warm}"
        );
        assert_eq!(
            dir_cold.saturating_sub(warm),
            0,
            "a directory-covered cold read pays no index acquisition (cold - warm == 0). \
             dir_cold={dir_cold} warm={warm}"
        );
        assert_eq!(dir_cold, warm);
    }

    /// Caching must not change what is returned. Same segment, same predicate,
    /// cold vs warm — identical rows.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cached_index_returns_identical_rows() {
        crate::services::record_store::init_segment_caches(
            proximadb_cache::CacheBudget::new(8 << 20, 4 << 20),
            None,
        );

        let tmp = tempfile::tempdir().expect("tempdir");
        let fs = Arc::new(FilesystemFactory::create_default().await.unwrap());
        let (split, _len) = multiblock_split(tmp.path(), 200, 400, &fs).await;
        let (schema, map) = created_at_schema();
        let filter: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col("created_at", schema.as_ref()).unwrap(),
            Operator::GtEq,
            lit(150_000i64),
        ));
        let reader = PaxSplitReader::new(schema.clone(), fs.clone(), map, vec![filter], None, None);

        let first = collect_created_at(
            &reader
                .load_ranged(&split, &schema)
                .await
                .unwrap()
                .expect("ranged"),
        );
        let second = collect_created_at(
            &reader
                .load_ranged(&split, &schema)
                .await
                .unwrap()
                .expect("ranged"),
        );
        assert_eq!(first, second, "a cached index must not change results");
        assert!(
            !first.is_empty(),
            "precondition: the filter matches something"
        );
    }

    /// The P-Pushdown gate (TD-DOC-PUSHDOWN-1): a selective predicate makes the
    /// ranged reader fetch only surviving blocks — `bytes_read < whole segment`
    /// with `range_gets > 0` — AND returns EXACTLY the rows the whole-file path
    /// would (block-level pruning parity).
    #[tokio::test]
    async fn ranged_read_prunes_blocks_off_the_wire() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let fs = Arc::new(FilesystemFactory::create_default().await.unwrap());
        let (split, file_len) = multiblock_split(tmp.path(), 200, 400, &fs).await;

        let (schema, map) = created_at_schema();
        // created_at >= 150_000 ⇒ only the upper ~quarter of blocks survive; the
        // lower blocks are pruned from the index zone summary before any body GET.
        let filter: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col("created_at", schema.as_ref()).unwrap(),
            Operator::GtEq,
            lit(150_000i64),
        ));
        let reader = PaxSplitReader::new(schema.clone(), fs.clone(), map, vec![filter], None, None);

        let (ranged_rows, snap) = io_trace::scope(async {
            let batches = reader
                .load_ranged(&split, &schema)
                .await
                .unwrap()
                .expect("v2 zone index present ⇒ ranged path taken (not a fallback)");
            let rows = collect_created_at(&batches);
            (rows, io_trace::snapshot().expect("io_trace scope active"))
        })
        .await;

        assert!(
            snap.range_gets > 0,
            "ranged GETs issued: {}",
            snap.range_gets
        );
        assert!(
            snap.bytes_read < file_len,
            "ranged bytes_read {} must be < whole segment {file_len}",
            snap.bytes_read
        );

        // Parity vs the whole-file path on the SAME filter.
        let disk_path = split
            .file_path
            .strip_prefix("file://")
            .unwrap_or(&split.file_path);
        let whole = std::fs::read(disk_path).expect("read segment back");
        let baseline_rows = collect_created_at(&reader.decode_segment(&whole, &schema).unwrap());
        assert!(
            !ranged_rows.is_empty(),
            "some upper blocks survive the filter"
        );
        assert_eq!(
            ranged_rows, baseline_rows,
            "ranged rows must equal whole-file rows (block-prune parity)"
        );
    }

    /// Write a MULTI-block SHREDDED `.pax` segment: each record carries a props
    /// `age = (i+1)*1000` shredded to a typed i64 user column (`USER_BASE`), tiny target
    /// block ⇒ blocks span disjoint age ranges. Returns the discovered split + size.
    async fn multiblock_shredded_split(
        dir: &std::path::Path,
        n: i64,
        target_block: usize,
        fs: &Arc<FilesystemFactory>,
    ) -> (crate::storage::formats::FileSplit, u64) {
        use proximadb_block_format::{BlockCompression, BlockMode};
        use proximadb_data_model::ProximaValue as PV;
        use proximadb_records::ProximaTreeNode as Node;
        use proximadb_storage_common::pax_block::PaxSegmentWriter;

        let path = dir.join("shred.pax");
        let mut w = PaxSegmentWriter::new(
            &path,
            BlockMode::Pax,
            BlockCompression::None,
            "col",
            0,
            0, // embedding_count — pure document/relational segment (no vectors)
            Some(target_block),
        )
        .with_shred_spec(vec![("age".to_string(), col_id::USER_BASE)]);
        for i in 0..n {
            let mut rec = record(&format!("r{i:04}"), "t", (i + 1) * 1000);
            rec.props
                .insert("age".into(), Node::Value(PV::Int64((i + 1) * 1000)));
            w.add_record(&rec).unwrap();
        }
        w.finish().unwrap();
        let file_len = std::fs::metadata(&path).unwrap().len();
        let base = format!("{}", dir.display());
        let splits =
            crate::datafusion::engine_adapters::pax_segment_locator::discover_pax_segments(
                &base, fs,
            )
            .await
            .unwrap();
        let split = splits
            .into_iter()
            .find(|s| s.file_path.ends_with("shred.pax"))
            .expect("discovered shred.pax split");
        (split, file_len)
    }

    /// Layer 2 (TD-DOC-PUSHDOWN-1): a predicate on a SHREDDED user column — which the
    /// index zone summary cannot evaluate — prunes block BODIES via the per-block footer
    /// read (Stage B). `bytes_read < whole segment` with `range_gets > 0`, rows identical
    /// to the whole-file path.
    #[tokio::test]
    async fn ranged_footer_prune_skips_bodies_on_user_column() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let fs = Arc::new(FilesystemFactory::create_default().await.unwrap());
        // Realistically LARGE blocks (~130 rows/block): per-block metadata is a small
        // fraction of the body, so pruning a block's body off the wire is a clear net
        // win over the footer read — the regime real document segments live in.
        let (split, file_len) = multiblock_shredded_split(tmp.path(), 2000, 16384, &fs).await;

        let schema = Arc::new(Schema::new(vec![Field::new("age", DataType::Int64, true)]));
        let map = HashMap::from([(String::from("age"), col_id::USER_BASE)]);
        // age = (i+1)*1000 ∈ [1000, 2_000_000]; keep only the top ~25% of blocks.
        let filter: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col("age", schema.as_ref()).unwrap(),
            Operator::GtEq,
            lit(1_500_000i64),
        ));
        let reader = PaxSplitReader::new(schema.clone(), fs.clone(), map, vec![filter], None, None);
        assert!(
            reader.needs_footer_prune(),
            "a shredded user-column predicate must engage Stage B footer pruning"
        );

        let (rows, snap) = io_trace::scope(async {
            let batches = reader
                .load_ranged(&split, &schema)
                .await
                .unwrap()
                .expect("v2 zone index present ⇒ ranged path taken");
            (collect_created_at(&batches), io_trace::snapshot().unwrap())
        })
        .await;

        assert!(
            snap.range_gets > 0,
            "ranged GETs issued: {}",
            snap.range_gets
        );
        assert!(
            snap.bytes_read < file_len,
            "footer-prune bytes_read {} must be < whole segment {file_len} (user-column pruning)",
            snap.bytes_read
        );

        let disk = split
            .file_path
            .strip_prefix("file://")
            .unwrap_or(&split.file_path);
        let whole = std::fs::read(disk).expect("read segment back");
        let baseline = collect_created_at(&reader.decode_segment(&whole, &schema).unwrap());
        assert!(!rows.is_empty(), "some upper age blocks survive the filter");
        assert_eq!(
            rows, baseline,
            "footer-prune rows must equal whole-file rows (user-column prune parity)"
        );
    }

    #[tokio::test]
    async fn zone_map_prunes_disjoint_block() {
        let bytes = segment_bytes(1000, 3000);
        let (schema, map) = created_at_schema();

        // `created_at >= 4000` — disjoint from [1000, 3000] ⇒ block prunes ⇒ no batches.
        let ge_4000: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col("created_at", schema.as_ref()).unwrap(),
            Operator::GtEq,
            lit(4000i64),
        ));
        let reader = new_reader(schema.clone(), map, vec![ge_4000]).await;
        assert!(
            reader.decode_segment(&bytes, &schema).unwrap().is_empty(),
            "block [1000,3000] must prune under created_at >= 4000"
        );

        // `created_at <= 500` — disjoint ⇒ prune.
        let le_500: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col("created_at", schema.as_ref()).unwrap(),
            Operator::LtEq,
            lit(500i64),
        ));
        let reader = new_reader(schema.clone(), created_at_schema().1, vec![le_500]).await;
        assert!(
            reader.decode_segment(&bytes, &schema).unwrap().is_empty(),
            "block [1000,3000] must prune under created_at <= 500"
        );

        // `created_at >= 2000` — overlaps [1000, 3000] ⇒ NOT pruned ⇒ ≥1 batch.
        let ge_2000: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            col("created_at", schema.as_ref()).unwrap(),
            Operator::GtEq,
            lit(2000i64),
        ));
        let reader = new_reader(schema.clone(), created_at_schema().1, vec![ge_2000]).await;
        assert!(
            !reader.decode_segment(&bytes, &schema).unwrap().is_empty(),
            "block [1000,3000] must NOT prune under created_at >= 2000 (overlaps)"
        );
    }

    #[tokio::test]
    async fn empty_filter_set_never_prunes() {
        let bytes = segment_bytes(1000, 3000);
        let (schema, map) = created_at_schema();
        let reader = new_reader(schema.clone(), map, vec![]).await;
        // No predicates ⇒ never pruned, regardless of data.
        assert!(!reader.decode_segment(&bytes, &schema).unwrap().is_empty());
    }
}
