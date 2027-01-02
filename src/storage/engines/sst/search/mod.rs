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

//! SST Engine Search Module
//!
//! Contains search operations and coordination logic for the SST engine.
//! This module implements the three-stage filtering pipeline:
//! 1. Bloom filter stage - eliminate non-matching SST files
//! 2. Row filter stage - filter records within SST files
//! 3. Vector stage - compute distances for remaining candidates
//!
//! The module provides:
//! - Main unified search implementation
//! - Direct search fallback for simple queries
//! - Search coordination and optimization
//! - File discovery and routing logic

#[cfg(test)] // TD-SCANDEG-1 #4: test-only; production uses search_vectors_unified
pub mod coordinator;
pub(crate) mod deferred;
mod newer_copies;
pub mod operations;
pub mod optimizer;

use crate::storage::engines::sst::segment_io::ResidentRangeRead as _;
use crate::storage::engines::sst::shortlist_policy::{ShortlistOverride, ShortlistPolicy};
use anyhow::Result;
use futures::future::join_all;

/// TD-RDSTRAT-13 PR-B: records the cascade umbrella wall on drop, so every
/// exit path (returns, `?`) attributes. Pairs with the four stage timers.
struct UmbrellaTimer {
    started: std::time::Instant,
}

impl UmbrellaTimer {
    fn new(started: std::time::Instant) -> Self {
        Self { started }
    }
}

impl Drop for UmbrellaTimer {
    fn drop(&mut self) {
        let us = self.started.elapsed().as_micros() as u64;
        crate::observability::io_trace::record_cascade_total_us(us);
        crate::storage::engines::sst::metrics::record_cascade_total_us(us);
    }
}

/// TD-PAXDIR-2 (L1): a process-wide listing cache — how long a collection's
/// discovered segment set is reused before the next query re-LISTs. Default
/// 30 s; `PROXIMADB_SEGMENT_LISTING_CACHE_MS=0` disables (kill value, every
/// query pays one LIST as before); a flush or compaction publish
/// invalidates the affected collection immediately, so read-after-write
/// correctness does not depend on the TTL (which bounds only cross-pod
/// staleness — the same contract as the centroid directory recheck).
pub fn segment_listing_cache_ttl() -> Option<std::time::Duration> {
    const DEFAULT_MS: u64 = 30_000;
    match std::env::var("PROXIMADB_SEGMENT_LISTING_CACHE_MS")
        .ok()
        .as_deref()
        .map(str::trim)
        .map(str::parse::<u64>)
    {
        Some(Ok(0)) => None,
        Some(Ok(ms)) => Some(std::time::Duration::from_millis(ms)),
        _ => Some(std::time::Duration::from_millis(DEFAULT_MS)),
    }
}

/// TD-PAXDIR-2 (L1): cross-query segment listing cache. Each entry holds the
/// discovered file set and the instant it was fetched; entries expire by TTL
/// and are invalidated by flush/compaction publishes (see
/// [`invalidate_segment_listing_cache`]).
static SEGMENT_LISTING_CACHE: std::sync::OnceLock<std::sync::Mutex<SegmentListingCache>> =
    std::sync::OnceLock::new();

/// Bounded like the centroid directory cache (MAX_CACHED_DIRECTORIES).
const MAX_CACHED_SEGMENT_LISTINGS: usize = 1024;

/// The cross-query listing cache state. `generation` increments on every
/// invalidation so a LIST that raced a publish cannot insert a stale
/// snapshot after the invalidation already fired.
#[derive(Default)]
struct SegmentListingCache {
    entries: std::collections::HashMap<
        crate::storage::persistence::filesystem::DirectoryCacheIdentity,
        (std::time::Instant, Vec<DiscoveredSstFile>),
    >,
    generation: u64,
}

fn segment_listing_cache() -> &'static std::sync::Mutex<SegmentListingCache> {
    SEGMENT_LISTING_CACHE.get_or_init(Default::default)
}

/// The listing cache's generation: read it before a LIST whose result is
/// cached afterwards.
pub(crate) fn segment_listing_generation() -> u64 {
    segment_listing_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .generation
}

/// Cache one directory's live segments as of `listed_at`, the instant before
/// their LIST was sent; the TTL runs from there. Skipped when an invalidation
/// fired since `generation_at_read` (a publish retired the entry during the LIST
/// and this snapshot is already stale), and when the cached entry is from a later
/// LIST: another server's publish does not invalidate here, so an older listing
/// could hide a segment this server has already served.
fn cache_segment_listing(
    cache_key: Option<crate::storage::persistence::filesystem::DirectoryCacheIdentity>,
    generation_at_read: u64,
    listed_at: std::time::Instant,
    files: &[DiscoveredSstFile],
) {
    let Some(cache_key) = cache_key else { return };
    if segment_listing_cache_ttl().is_none() {
        return;
    }
    let mut guard = segment_listing_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.generation != generation_at_read
        || guard
            .entries
            .get(&cache_key)
            .is_some_and(|(cached_at, _)| *cached_at > listed_at)
    {
        return;
    }
    // Bounded: drop an arbitrary entry at the cap.
    if guard.entries.len() >= MAX_CACHED_SEGMENT_LISTINGS
        && let Some(key) = guard.entries.keys().next().cloned()
    {
        guard.entries.remove(&key);
    }
    guard.entries.insert(cache_key, (listed_at, files.to_vec()));
}

/// Invalidate a collection's cached segment listing (called by the flush and
/// compaction publish paths). `storage_url` is the collection data directory.
pub(crate) fn invalidate_segment_listing_cache(
    filesystem: &crate::storage::persistence::filesystem::FilesystemFactory,
    storage_url: &str,
) {
    let identity = filesystem
        .directory_cache_identity(storage_url)
        .ok()
        .flatten();
    let mut cache = segment_listing_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match identity {
        Some(key) if key.namespace == 0 => {
            cache.entries.remove(&key);
        }
        // Remote factories can bind different endpoints. Conservatively retire
        // remote entries across factories so same-store writers using another
        // factory cannot leave stale listings; no endpoint equivalence guessed.
        Some(_) => cache.entries.retain(|key, _| key.namespace == 0),
        None => cache.entries.clear(),
    }
    cache.generation = cache.generation.wrapping_add(1);
}

/// Publication can become durable inside an awaited backend/coordinator call.
/// Retire discovery snapshots when the enclosing attempt exits, including
/// cancellation after the output moved but before cleanup completed. This does
/// not fence backend I/O that finishes after its future has been dropped.
#[must_use]
pub(crate) struct SegmentListingPublicationGuard<'a> {
    filesystem: &'a crate::storage::persistence::filesystem::FilesystemFactory,
    directory: String,
}

impl<'a> SegmentListingPublicationGuard<'a> {
    pub(crate) fn new(
        filesystem: &'a crate::storage::persistence::filesystem::FilesystemFactory,
        directory: &str,
    ) -> Self {
        Self {
            filesystem,
            directory: directory.to_owned(),
        }
    }
}

impl Drop for SegmentListingPublicationGuard<'_> {
    fn drop(&mut self) {
        invalidate_segment_listing_cache(self.filesystem, &self.directory);
    }
}

/// Clear every cached listing (tests that assert exact wave counts need the
/// LIST to fire).
#[cfg(test)]
pub(crate) fn clear_segment_listing_cache_for_tests() {
    let mut cache = segment_listing_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    cache.entries.clear();
    cache.generation += 1;
}

tokio::task_local! {
    /// TD-PAXDIR-1 D7: one query's segment listing, by storage URL. Bound by
    /// [`scope_discovery_memo`] around a search, so the Adaptive-mode vector
    /// count and the scan share one LIST (the P5b gate run measured them as
    /// two sequential round trips on every query). Within one query both see
    /// the same segment set.
    static DISCOVERY_MEMO: DiscoveryMemo;
}

#[derive(Default)]
struct DiscoveryMemo {
    listings: std::sync::Mutex<
        std::collections::HashMap<
            crate::storage::persistence::filesystem::DirectoryCacheIdentity,
            Vec<DiscoveredSstFile>,
        >,
    >,
    /// The segments whose reading failed.
    unread: std::sync::Mutex<Vec<String>>,
}

/// Run one search with a per-query discovery memo (see [`DISCOVERY_MEMO`]).
async fn scope_discovery_memo<F: std::future::Future>(search: F) -> F::Output {
    DISCOVERY_MEMO
        .scope(
            Default::default(),
            super::query_body::QueryBodies::default().scope(search),
        )
        .await
}

/// [`scope_discovery_memo`], also returning the segments the search could not read.
async fn scope_search<T>(search: impl std::future::Future<Output = T>) -> (T, Vec<String>) {
    scope_discovery_memo(async {
        let result = search.await;
        let unread = DISCOVERY_MEMO.with(|memo| {
            let mut unread = memo
                .unread
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::mem::take(&mut *unread)
        });
        (result, unread)
    })
    .await
}

/// The live segment data files in one LIST of a collection data directory:
/// Published `.sst` / `.arrow` / `.pax` files, minus any input whose retirement is
/// pending (TD-COMPACT-13 — superseded segments stop serving the moment the
/// obligation is recorded). Shared by search discovery and the TD-TIER-1
/// residency inventory so both agree on what "live" means.
pub(crate) fn live_segment_files(
    data_url: &str,
    entries: Vec<proximadb_storage_filesystem_types::DirEntry>,
    pending: &std::collections::HashSet<String>,
) -> Vec<DiscoveredSstFile> {
    let mut files = Vec::new();
    for entry in entries {
        if !crate::storage::common::compaction_orchestrator::StagingDetector
            .is_published_entry(data_url, &entry)
        {
            continue;
        }
        if pending.contains(&entry.url) {
            tracing::debug!(
                url = %entry.url,
                "TD-COMPACT-13: filtering pending-retirement segment from discovery"
            );
            continue;
        }
        if entry.name.ends_with(".sst")
            || entry.name.ends_with(".arrow")
            || entry.name.ends_with(".pax")
        {
            // TD-RDSTRAT-13 C3: carry the list-time object size so the
            // search path can skip the per-segment HEAD. `0` means the
            // backend did not report a size — record `None` and let the
            // reader fall back to a real stat; never guess.
            files.push(DiscoveredSstFile {
                size_bytes: (entry.metadata.size > 0).then_some(entry.metadata.size),
                etag: entry.metadata.etag.clone(),
                url: entry.url,
            });
        }
    }
    files
}

/// TD-RDSTRAT-13 C3: a discovered segment plus the size the listing already
/// reported. `size_bytes` lets the read path skip the per-segment HEAD (one
/// billed metadata op per segment per query); `None` means the backend did
/// not report a size and the reader must stat.
#[derive(Clone)]
pub(crate) struct DiscoveredSstFile {
    pub url: String,
    pub size_bytes: Option<u64>,
    /// The listing's ETag, when the backend reports one (TD-PAXDIR-1 D6
    /// binds a directory decode key to it).
    pub etag: Option<String>,
}

/// TD-SEARCH-2 S2: process-wide in-flight cold-scan counter — the input to
/// the adaptive morsel degree. Incremented per `fallback_to_direct_search`
/// (the segment-scan path; memtable/index serves don't burn scan CPU).
pub static INFLIGHT_SCANS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// RAII guard for [`INFLIGHT_SCANS`].
pub struct ScanGuard;

impl ScanGuard {
    pub fn enter() -> Self {
        INFLIGHT_SCANS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        ScanGuard
    }
}

impl Drop for ScanGuard {
    fn drop(&mut self) {
        INFLIGHT_SCANS.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// TD-SEARCH-2 S2: the adaptive intra-file morsel degree —
/// `clamp(cores / inflight_scans, 1, cores)`. A lone cold query spreads its
/// RaBitQ rank across every core (minimum latency); at high concurrency each
/// query degrades toward sequential (maximum throughput, no oversubscription:
/// total CPU workers ≈ cores regardless of load).
///
/// `PROXIMADB_SEARCH_MORSEL_DEGREE`: unset/`0` = adaptive, `1` = off
/// (sequential rank), `n` = fixed n workers (clamped to cores).
pub fn morsel_degree() -> usize {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    if let Ok(v) = std::env::var("PROXIMADB_SEARCH_MORSEL_DEGREE")
        && let Ok(n) = v.trim().parse::<usize>()
        && n > 0
    {
        return n.min(cores);
    }
    let inflight = INFLIGHT_SCANS
        .load(std::sync::atomic::Ordering::Relaxed)
        .max(1);
    // Measured posture (2026-07-25, 1M/3-segment cold A/B sweeps): the lone-
    // query win is stable and reproducible — c=1 cold 5.8→10.4 QPS, mean
    // 174→96 ms (all cores on one rank) — while every mid/high-concurrency
    // configuration tried (cores/inflight, cores/(inflight+1)) was inside the
    // box's ±30% run-to-run throughput variance, with regressions observed in
    // matched pairs. So the default engages morsels ONLY when this scan is
    // alone in flight; any concurrency runs the sequential (baseline) rank —
    // zero throughput risk. Operators can force a fixed degree via
    // `PROXIMADB_SEARCH_MORSEL_DEGREE` for latency-first deployments.
    if inflight == 1 { cores } else { 1 }
}

/// `PROXIMADB_SEARCH_PARALLEL_FILES`, when set to a parsable degree.
fn env_parallel_override() -> Option<u16> {
    std::env::var("PROXIMADB_SEARCH_PARALLEL_FILES")
        .ok()
        .and_then(|v| v.trim().parse::<u16>().ok())
}

/// TD-SEARCH-2: resolve the inter-file search parallelism degree.
///
/// Config field `search_parallel_files` (from `[storage.optimization]` in TOML):
/// - `0` (default) → 50% of CPU cores (wise default — leaves cores for flush/compaction/gRPC)
/// - `1` → sequential (no parallelism; for debugging)
/// - `n > 1` → n parallel workers on the test-only ARC entry; on the production
///   entry (`direct_search_with`) any degree > 1 only enables parallelism, and
///   every live file is then driven concurrently via `join_all` — the value
///   does NOT bound the fan-out there (TD-SCANDEG-1)
///
/// Hot-path override: `PROXIMADB_SEARCH_PARALLEL_FILES` env var takes precedence
/// over the config field — operators can tune without a restart.
fn resolve_search_parallelism(config_value: u16) -> u16 {
    // Env override (hot-path tuning)
    if let Some(n) = env_parallel_override() {
        return resolve_parallel_degree(n);
    }
    // Production has no in-flight back-off (TD-SCANDEG-1); the S2b division
    // lives in the test-only arc caller, so this function is identical in
    // test and release builds.
    resolve_parallel_degree(config_value)
}

/// S2b (test-only arc entry): the auto degree divided by in-flight searches.
#[cfg(test)]
fn resolve_arc_search_parallelism(config_value: u16) -> u16 {
    let base = resolve_search_parallelism(config_value);
    if config_value == 0 && env_parallel_override().is_none() {
        adaptive_degree(
            base,
            IN_FLIGHT_SEARCHES.load(std::sync::atomic::Ordering::Relaxed),
        )
    } else {
        base
    }
}

fn resolve_parallel_degree(requested: u16) -> u16 {
    let cores = std::thread::available_parallelism()
        .map(|n| u16::try_from(n.get()).unwrap_or(u16::MAX))
        .unwrap_or(4);
    // Advisory ceiling: 2× logical cores (I/O-bound search oversubscription —
    // workers wait on object-store GETs, so extra workers use idle CPU).
    let ceiling = cores.saturating_mul(2);
    match requested {
        0 => (cores / 2).max(1),            // 0 = half the cores (wise default)
        _ => requested.min(ceiling).max(1), // clamp to [1, 2×cores]
    }
}
// TD-SEARCH-2 S2b: process-global count of concurrent searches. The auto
// parallel degree divides by this (cores/2 / in_flight). Only the test-only ARC
// entry increments it; on the production entry it stays 0, so this division
// never applies to real traffic (TD-SCANDEG-1). Explicit config/env values
// bypass the adaptive cap.
#[cfg(test)]
static IN_FLIGHT_SEARCHES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// S2b: adaptive degree formula - pure for unit-testing. Divides base by the
/// in-flight count, floored at 1.
#[cfg(test)]
fn adaptive_degree(base: u16, in_flight: usize) -> u16 {
    (base / (in_flight.max(1) as u16)).max(1)
}

/// S2b: RAII guard - increments on acquire, decrements on drop. Lives for the
/// search scope so every exit path (return, ?, unwind) decrements correctly.
#[cfg(test)] // TD-SCANDEG-1 #4: test-only; production uses search_vectors_unified
struct InFlightSearchGuard;
#[cfg(test)] // TD-SCANDEG-1 #4: test-only; production uses search_vectors_unified
impl InFlightSearchGuard {
    fn acquire() -> Self {
        IN_FLIGHT_SEARCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self
    }
}
#[cfg(test)] // TD-SCANDEG-1 #4: test-only; production uses search_vectors_unified
impl Drop for InFlightSearchGuard {
    fn drop(&mut self) {
        IN_FLIGHT_SEARCHES.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

use std::collections::HashMap;
use tracing::{debug, info, trace, warn}; // TD-SEARCH-2: concurrent inter-file scan

#[cfg(test)]
use crate::core::search::bounded_queue::BoundedPriorityQueue;
use crate::core::search::results::OptimizedSearchRecord;
use crate::storage::engines::core::formats::arrow_block::ArrowBlockReader;
use crate::storage::engines::sst::{SstEngine, SstError};
use crate::storage::traits::{StorageQueryContext, UnifiedStorageFormat};
use proximadb_distance_kernel::DistanceMetric;
use proximadb_filter_expression::FilterExpression;
use proximadb_index_traits::{
    IndexHybridQuery, IndexMetadataFilter, IndexSearchEffort, IndexVectorQuery,
};

/// One SST per-file candidate paired with its exact nanosecond MVCC version
/// key when known (populated by `search_pax_file_exact`, non-deferred
/// `try_pax_cascade`, and `deferred::DeferredRehydrate::resolve_with_versions`).
type VersionedCandidate = (OptimizedSearchRecord, Option<proximadb_records::VersionKey>);

/// Per-segment scan result: scored live candidates and, from a scan that read every row, the
/// segment's newest-copy MVCC index (including tombstones from vectorless
/// `L0_recovery_*.pax` segments) for cross-segment resolution (TD-SST-1). `None`: the scan
/// returned its best rows only, so the merge asks the segment for copies of its hits (TD-SST-2).
#[derive(Default)]
struct SegmentScanOutput {
    candidates: Vec<VersionedCandidate>,
    versions: Option<proximadb_records::NewestVersionIndex>,
    dead_oid_count: usize,
}

impl SegmentScanOutput {
    fn from_plain(records: Vec<OptimizedSearchRecord>) -> Self {
        Self {
            candidates: records.into_iter().map(|r| (r, None)).collect(),
            versions: None,
            dead_oid_count: 0,
        }
    }

    fn from_versioned(candidates: Vec<VersionedCandidate>) -> Self {
        Self {
            candidates,
            versions: None,
            dead_oid_count: 0,
        }
    }
}

struct DirectSearchOutcome {
    results: Vec<OptimizedSearchRecord>,
    suppressed_any: bool,
    /// Every segment together had fewer rows to offer than were asked for.
    exhausted: bool,
    dead_oid_count: usize,
}

/// Fallback version key reconstructed from an `OptimizedSearchRecord`'s ms
/// metadata when an exact nanosecond `VersionKey` was not attached (legacy
/// `.sst` / `.arrow` paths).
fn version_key_from_hit(hit: &OptimizedSearchRecord) -> proximadb_records::VersionKey {
    proximadb_records::VersionKey {
        updated_at_ns: hit
            .updated_at
            .filter(|&ms| ms != 0)
            .or(hit.timestamp)
            .unwrap_or(i64::MIN)
            .saturating_mul(1_000_000),
        tombstone: hit.valid_to_ns == Some(0),
        version: u64::from(hit.version.unwrap_or(0)),
    }
}

/// How many candidates a search asks for at most when cross-segment
/// tombstone/MVCC suppression leaves it fewer than `k` rows.
const MAX_MVCC_OVERFETCH_K: usize = 4096;

/// Select the top `capacity` candidates by descending score (matching
/// [`BoundedPriorityQueue`]), preserving each candidate's attached `VersionKey`.
fn select_top_versioned(
    mut candidates: Vec<VersionedCandidate>,
    capacity: usize,
) -> Vec<VersionedCandidate> {
    if capacity == 0 {
        return Vec::new();
    }
    candidates.sort_by(|(a, _), (b, _)| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    candidates.truncate(capacity);
    candidates
}

/// Per-segment directory choices for one query, keyed by segment URL.
pub(in crate::storage::engines::sst) type DirectoryChoices = std::collections::HashMap<
    String,
    std::sync::Arc<crate::storage::engines::sst::centroid_directory_reader::DirectoryChoice>,
>;

#[cfg(test)] // TD-SCANDEG-1 #4: test-only; production uses search_vectors_unified
pub use coordinator::SearchCoordinator;
pub use operations::SearchOperations;
pub use optimizer::SearchOptimizer;

/// What a finished rebuild tells the queries that waited for it: the text of the
/// one error the rebuild returns, if it returned one.
type AxisRebuildOutcome = std::result::Result<(), String>;
type AxisRebuildReceiver = tokio::sync::watch::Receiver<Option<AxisRebuildOutcome>>;

/// TD-112: the lazy rebuilds in flight in this process, by collection, so that
/// several cold queries racing for one collection run one rebuild and share its
/// outcome. The index itself knows which segments it holds, not this map. A
/// permit removes its entry on drop, so a cancelled or
/// panicking rebuild cannot leave a stale one.
static AXIS_REBUILDS: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<String, AxisRebuildReceiver>>,
> = std::sync::OnceLock::new();

fn axis_rebuilds()
-> std::sync::MutexGuard<'static, std::collections::HashMap<String, AxisRebuildReceiver>> {
    AXIS_REBUILDS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

struct AxisRebuildPermit {
    collection_id: String,
    outcome: tokio::sync::watch::Sender<Option<AxisRebuildOutcome>>,
}

impl AxisRebuildPermit {
    /// Hand the outcome to the queries waiting for this rebuild.
    fn finish(self, result: &Result<()>) {
        let outcome = result.as_ref().map(|_| ()).map_err(|e| format!("{e:#}"));
        self.outcome.send_replace(Some(outcome));
    }
}

impl Drop for AxisRebuildPermit {
    fn drop(&mut self) {
        axis_rebuilds().remove(&self.collection_id);
    }
}

enum AxisRebuildTurn {
    /// This query runs the rebuild.
    Run(AxisRebuildPermit),
    /// Another query ran it while this one waited.
    Finished(AxisRebuildOutcome),
}

/// Take the collection's rebuild, or wait for the one in flight. An index that
/// is being rebuilt holds only part of the collection, so a query must not
/// search it meanwhile. When the running rebuild is dropped before it finishes
/// (its query was cancelled), one of the waiting queries takes over.
async fn axis_rebuild_turn(collection_id: &str) -> AxisRebuildTurn {
    loop {
        let mut running = {
            let mut in_flight = axis_rebuilds();
            match in_flight.get(collection_id) {
                Some(running) => running.clone(),
                None => {
                    let (outcome, receiver) = tokio::sync::watch::channel(None);
                    in_flight.insert(collection_id.to_string(), receiver);
                    return AxisRebuildTurn::Run(AxisRebuildPermit {
                        collection_id: collection_id.to_string(),
                        outcome,
                    });
                }
            }
        };
        if let Ok(finished) = running.wait_for(Option::is_some).await
            && let Some(outcome) = finished.as_ref()
        {
            return AxisRebuildTurn::Finished(outcome.clone());
        }
    }
}

/// ADR-030 / TD-158: attribute an SST vector-search query's compute time to KRU
/// on **any** exit path (the search has several early returns — exact-scan,
/// orchestrated, direct). On drop it records the elapsed millis to the active
/// per-query I/O trace under the given engine label; `record_compute_ms` no-ops
/// outside an `io_trace` scope, so internal/test callers are unaffected.
struct ComputeMsGuard {
    engine: &'static str,
    started: std::time::Instant,
}

impl ComputeMsGuard {
    fn new(engine: &'static str) -> Self {
        Self {
            engine,
            started: std::time::Instant::now(),
        }
    }
}

impl Drop for ComputeMsGuard {
    fn drop(&mut self) {
        crate::observability::io_trace::record_compute_ms(
            self.engine,
            self.started.elapsed().as_millis() as u64,
        );
    }
}

/// TD-165: the exact-vs-approximate route is a *cost* decision, and for a cloud DB
/// the dominant term is bytes read from object storage, not vectors or CPU. An
/// `Adaptive` search takes the exact brute-force segment scan when the whole scan
/// fits one efficient ranged GET (`N · dim · 4 bytes ≤` this budget) — cheaper than
/// rebuilding a cold in-memory index, which would read the same bytes anyway, and
/// 100% recall. Above the budget the persisted/approximate index is used. 64 MiB is
/// a conservative single-ranged-read size; full storage-class-aware tuning (object
/// store round-trips vs local NVMe bandwidth) is config-driven follow-up. See
/// `docs/12-design/EXACT_VS_ANN_ROUTING_COST_MODEL_2026_06_26.adoc`.
// TODO(serverless follow-up): source this from config per storage class.
const EXACT_SCAN_MAX_BYTES: usize = 64 * 1024 * 1024;

/// A segment's contribution to the Adaptive exact gate's row count.
enum SegmentCountFact {
    /// Countable and exact-scannable: this many rows.
    Rows(usize),
    /// A PAX segment without exact f32 authority: the collection cannot be
    /// exact-scanned at all.
    Lossy,
    /// Not countable (legacy PAX, unknown format, read error): contributes 0.
    Unknown,
}

/// What the Adaptive exact gate needs from a PAX segment footer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PaxFooterFacts {
    row_count: usize,
    /// The segment carries authoritative f32 values (`has_f32_tier`), so an
    /// exact scan over it is permitted.
    exact_authority: bool,
}

/// Footer facts of immutable PAX segment objects, keyed by object URL
/// (see `SstEngine::pax_footer_facts`).
static PAX_FOOTER_FACTS: once_cell::sync::Lazy<dashmap::DashMap<String, PaxFooterFacts>> =
    once_cell::sync::Lazy::new(dashmap::DashMap::new);

/// The `.pax` segments found coarse by reading them whole (segments never
/// change), so that a query over them does not read them again.
static COARSE_PAX_SEGMENTS: once_cell::sync::Lazy<dashmap::DashMap<String, ()>> =
    once_cell::sync::Lazy::new(dashmap::DashMap::new);
const PAX_FOOTER_FACTS_CACHE_MAX: usize = 100_000;
/// Bound on concurrent footer/header reads in `segment_vector_count`.
const FOOTER_FACTS_CONCURRENCY: usize = 32;

/// TD-PAXMETA-1 (ADR-098 D2): the collection-level facts the segment
/// directory serves for one segment — the same fields [`PaxFooterFacts`]
/// reads a footer for, plus the row total the rebuild-coverage scan counts
/// block by block. Served only for entries whose `(size, ETag)` binding
/// matches the listing the caller already holds; every other segment keeps
/// the per-segment footer path unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DirectorySegmentFacts {
    row_count: usize,
    has_f32_tier: bool,
}

/// ADR-028: resolve the collection's `index_policy` into the exact-scan decision
/// inputs for the SST adaptive route. Returns `(byte_budget, pin_exact)`:
///
/// * `pin_exact` — the owner set `mode = "exact"`, so the adaptive route must
///   scan exactly at any N (the 100%-recall SLA).
/// * `byte_budget` — a non-zero `byte_budget` override, else the storage-class
///   default `EXACT_SCAN_MAX_BYTES`.
///
/// Pure + total so it is unit-testable without a live collection. Query-time
/// precedence (per-query `SearchMode` over policy) is enforced by the caller: this
/// only refines the `Adaptive` (no explicit per-query intent) arm.
pub(crate) fn resolve_exact_budget(
    policy: Option<&crate::proto::proximadb_v1::IndexPolicy>,
) -> (usize, bool) {
    match policy {
        Some(p) => {
            let pin_exact = p.mode.trim().eq_ignore_ascii_case("exact");
            let budget = if p.byte_budget > 0 {
                p.byte_budget as usize
            } else {
                EXACT_SCAN_MAX_BYTES
            };
            (budget, pin_exact)
        }
        None => (EXACT_SCAN_MAX_BYTES, false),
    }
}

/// Whether an `Adaptive` search over `count` vectors scans them all: the scan
/// fits `byte_budget` and the count is within the request's `threshold`. An
/// unknown count (0) does not qualify.
pub(crate) fn exact_scan_fits(
    count: usize,
    dimension: usize,
    byte_budget: usize,
    threshold: usize,
) -> bool {
    let scan_bytes = count.saturating_mul(dimension.max(1)).saturating_mul(4);
    count > 0 && scan_bytes <= byte_budget && count <= threshold
}

/// Whether `collection`'s f32 tier may make its segments an Adaptive
/// exact-scan authority: only when the collection explicitly asked for the
/// tier (tag, env, declared fp32), or its base column is itself exact
/// (`RawF32`). A tier the default wrote, or one the collection has since
/// opted out of, stays storage-only.
fn f32_tier_exact_route_eligible(collection: &crate::proto::proximadb_v1::Collection) -> bool {
    use crate::storage::engines::sst::flush::{
        resolve_pax_f32_tier_decision, resolve_pax_vector_quant,
    };
    let quant = resolve_pax_vector_quant(Some(collection));
    quant == proximadb_block_format::VectorQuant::RawF32
        || resolve_pax_f32_tier_decision(Some(collection), quant).explicitly_requested()
}

/// ADR-104 D4: what the collection's `IndexPolicy` names for the shortlist — its
/// multiplier and its coarse-probe count. An absent policy, or a `0` on the wire, names
/// nothing.
fn collection_shortlist_override(
    collection: &crate::proto::proximadb_v1::Collection,
) -> ShortlistOverride {
    let policy = collection
        .config
        .as_ref()
        .and_then(|c| c.index_policy.as_ref());
    ShortlistOverride::new(
        policy.map_or(0, |p| p.shortlist_multiplier),
        policy.map_or(0, |p| p.nprobe),
    )
}

/// ADR-104 D4: what the request names for the shortlist. Its coarse-probe count rides the
/// typed search mode, `SearchMode::Approximate { nprobe }`: the cascade reads that count
/// where it used to ignore it.
fn request_shortlist_override(params: &crate::core::search::SearchParams) -> ShortlistOverride {
    let coarse_nprobe = match &params.search_mode {
        crate::core::search::SearchMode::Approximate { nprobe } => nprobe
            .and_then(|n| u32::try_from(n).ok())
            .and_then(std::num::NonZeroU32::new),
        _ => None,
    };
    ShortlistOverride {
        multiplier: params
            .shortlist_multiplier
            .and_then(std::num::NonZeroU32::new),
        coarse_nprobe,
    }
}

/// The query's shortlist policy (ADR-104 D4): what the request names, else what the
/// collection names, else the engine's own rules.
fn shortlist_policy_for(ctx: &StorageQueryContext) -> ShortlistPolicy {
    ShortlistPolicy::resolve(
        request_shortlist_override(&ctx.search_params),
        collection_shortlist_override(&ctx.collection),
    )
}

impl SstEngine {
    /// TD-165: best-effort total vector count across a collection's segments, read
    /// cheaply from each segment header (8-byte prefix + the bincode header — no
    /// data blocks). Feeds the small-collection exact-recall gate. Returns 0 on any
    /// error or for non-`SST1` segments (Arrow/PAX), so the gate then falls through
    /// to the normal approximate/orchestrated path.
    async fn segment_vector_count(&self, storage_url: &str) -> usize {
        let files = match self.discover_sstable_files(storage_url).await {
            Ok(files) => files,
            Err(_) => return 0,
        };
        // TD-PAXMETA-1 (ADR-098 D2): collection-level facts come from the
        // segment directory first — zero per-segment GETs for the segments it
        // covers with a matching (size, ETag) binding. A segment without a
        // matching entry keeps its footer read below (exactly today's path).
        let directory = self.directory_segment_facts(storage_url, &files).await;
        // Concurrent waves: footer facts / legacy headers for every segment are
        // independent reads, so a cold first query pays ~one round trip of
        // latency per `FOOTER_FACTS_CONCURRENCY` segments, not one per segment
        // (PAX spec study TE-P2, change #6; TD-PAXMETA-1 removes the reads).
        let mut total = 0usize;
        for chunk in files.chunks(FOOTER_FACTS_CONCURRENCY) {
            let counts = join_all(chunk.iter().map(|f| async {
                match directory.as_ref().and_then(|d| d.get(&f.url)) {
                    // Same semantics as the footer path: an exact scan needs
                    // authoritative f32 values in EVERY segment, so one lossy
                    // segment keeps the whole collection on the cascade.
                    Some(facts) if !facts.has_f32_tier => SegmentCountFact::Lossy,
                    Some(facts) => SegmentCountFact::Rows(facts.row_count),
                    None => self.segment_count_fact(f, files.len() == 1).await,
                }
            }))
            .await;
            for count in counts {
                match count {
                    // An exact scan needs authoritative f32 values in EVERY
                    // segment: one lossy (RaBitQ/SQ8-only) segment would make
                    // `search_pax_file_exact` refuse the scan. So the whole
                    // collection reads as "uncounted" (0) and Adaptive stays on
                    // the cascade — the pre-existing behaviour for such data.
                    SegmentCountFact::Lossy => return 0,
                    SegmentCountFact::Rows(rows) => total = total.saturating_add(rows),
                    SegmentCountFact::Unknown => {}
                }
            }
        }
        total
    }

    /// One segment's contribution to `segment_vector_count`.
    async fn segment_count_fact(&self, file: &DiscoveredSstFile, single: bool) -> SegmentCountFact {
        let url = &file.url;
        if url.ends_with(".pax") {
            match self
                .pax_footer_facts(url, if single { file.size_bytes } else { None })
                .await
            {
                Some(facts) if !facts.exact_authority => SegmentCountFact::Lossy,
                Some(facts) => SegmentCountFact::Rows(facts.row_count),
                None => SegmentCountFact::Unknown,
            }
        } else {
            match self.legacy_sst_entry_count(url).await {
                Ok(Some(rows)) => SegmentCountFact::Rows(rows),
                _ => SegmentCountFact::Unknown,
            }
        }
    }

    /// Footer facts of a coalesced PAX segment — `row_count` and whether it
    /// carries the exact f32 tier — read once per object and then served from
    /// [`PAX_FOOTER_FACTS`]. Segment objects are immutable (compaction writes new
    /// ones), so a URL's facts never change: the two ranged reads are paid once
    /// per segment, not per query. `None` for a legacy (non-coalesced) PAX
    /// segment or any read error — the gate then treats that segment as
    /// uncounted, as before (TD-SEAM-11).
    async fn pax_footer_facts(&self, url: &str, listed: Option<u64>) -> Option<PaxFooterFacts> {
        if let Some(facts) = PAX_FOOTER_FACTS.get(url) {
            return Some(*facts);
        }
        // On a directory miss, the same bounded object can serve admission
        // and the eventual exact or ANN scorer. Keep the normal footer path
        // for unreadable/legacy inputs, old snapshots and busy reservations.
        let body = if listed.is_some_and(super::segment_format::whole_query_body_eligible)
            && let Ok(fs) = self.filesystem().get_filesystem(url)
        {
            super::segment_format::small_query_body(fs.as_ref(), url, listed).await
        } else {
            None
        };
        let footer = match body {
            Some(Ok(bytes)) => super::segment_format::checked_complete_footer(&bytes)
                .ok()
                .flatten()?,
            _ => super::segment_format::read_coalesced_segment_footer(&self.filesystem_port(), url)
                .await
                .ok()
                .flatten()?,
        };
        let facts = PaxFooterFacts {
            row_count: usize::try_from(footer.row_count).ok()?,
            exact_authority: footer.has_f32_tier || footer.row_count == 0 || footer.embed_dim == 0,
        };

        if PAX_FOOTER_FACTS.len() >= PAX_FOOTER_FACTS_CACHE_MAX {
            // Bounded: entries for compacted-away segments are never read again,
            // so a full reset only costs a re-read of live segments.
            PAX_FOOTER_FACTS.clear();
        }
        PAX_FOOTER_FACTS.insert(url.to_string(), facts);
        Some(facts)
    }

    /// TD-PAXMETA-1 (ADR-098 D2): per-segment collection facts served from
    /// the collection segment directory — everything [`PaxFooterFacts`]
    /// reads a footer for — for every discovered file whose directory entry
    /// matches the listing's `(size, ETag)` binding. `None` when the
    /// decode-key read gate is off or there is no usable directory; a file
    /// simply absent from the returned map keeps today's per-segment path.
    /// The directory is a projection (ADR-098 D2.3): never authoritative,
    /// only a cache validated against the listing here.
    async fn directory_segment_facts(
        &self,
        storage_url: &str,
        files: &[DiscoveredSstFile],
    ) -> Option<HashMap<String, DirectorySegmentFacts>> {
        use crate::storage::engines::sst::centroid_directory_reader as reader;
        if !(reader::centroid_directory_read_enabled()
            && reader::directory_decode_keys_read_enabled())
        {
            return None;
        }
        let fs = self.filesystem().get_filesystem(storage_url).ok()?;
        let dir = reader::load_directory(fs.as_ref(), storage_url).await?;
        // Post-#2535 review L2: one name index per call, not a linear scan
        // of the directory per discovered file.
        let by_name = dir.segment_indices_by_name();
        let mut facts = HashMap::with_capacity(files.len());
        for file in files {
            let Some(name) = file.url.rsplit('/').next() else {
                continue;
            };
            let Some(entry) = by_name.get(name).and_then(|&idx| dir.segments.get(idx)) else {
                continue;
            };
            if !entry.key_matches_listing(file.size_bytes, file.etag.as_deref()) {
                continue;
            }
            let Some(key) = entry.decode_key.as_ref() else {
                continue;
            };
            if let Ok(row_count) = usize::try_from(key.row_count) {
                facts.insert(
                    file.url.clone(),
                    DirectorySegmentFacts {
                        row_count,
                        has_f32_tier: key.has_f32_tier,
                    },
                );
            }
        }
        Some(facts)
    }

    /// Read the count carried by a legacy `SST1` header.
    ///
    /// Current PAX files expose no useful count through this legacy header, so
    /// their durable suffix is enough to return `None` without a paid magic
    /// probe. Unknown/non-PAX paths still sniff the header for mixed-format
    /// safety.
    async fn legacy_sst_entry_count(&self, file_path: &str) -> Result<Option<usize>> {
        use crate::storage::engines::sst::SstableHeader;

        if file_path.ends_with(".pax") {
            return Ok(None);
        }
        let fs = self.filesystem().get_filesystem(file_path)?;
        let prefix = fs.read_range_resident(file_path, 0, 8).await?;
        if prefix.len() < 8 || &prefix[0..4] != b"SST1" {
            return Ok(None);
        }
        let header_len = u32::from_le_bytes([prefix[4], prefix[5], prefix[6], prefix[7]]) as u64;
        let header_data = fs.read_range_resident(file_path, 8, header_len).await?;
        let header: SstableHeader = bincode::deserialize(&header_data)?;
        Ok(Some(header.entry_count as usize))
    }

    /// TD-165: exact brute-force search over the collection's segment(s), bypassing
    /// any approximate index. Forces `prune_config.force_exact` so neither the
    /// centroid file-pruning nor the Z-order block-pruning can drop the true NN —
    /// the same guarantee the index-less embedded path already provides.
    async fn execute_exact_segment_scan(
        &self,
        ctx: &StorageQueryContext,
        collection_id: &str,
        storage_url: &str,
        query_vector: &[f32],
        k: usize,
        distance_metric: DistanceMetric,
        filter_expression: Option<&FilterExpression>,
    ) -> Result<Vec<OptimizedSearchRecord>> {
        let exact_params = Self::force_exact_params(ctx.search_params.as_ref());
        let exact_ctx = StorageQueryContext {
            search_params: std::sync::Arc::new(exact_params),
            collection: ctx.collection.clone(),
            metadata: ctx.metadata.clone(),
            user_context: ctx.user_context.clone(),
            tenant_context: ctx.tenant_context.clone(),
        };
        self.fallback_to_direct_search(
            &exact_ctx,
            collection_id,
            storage_url,
            query_vector,
            k,
            distance_metric,
            filter_expression,
            true, // include_vectors
            true, // include_metadata
        )
        .await
    }

    /// Build the effective exact-search contract from caller parameters.
    /// `want_exact_search` may resolve Adaptive to exact; both the mode-driven
    /// file pruner and the block/cascade gates must see that same resolution.
    fn force_exact_params(
        params: &crate::core::search::SearchParams,
    ) -> crate::core::search::SearchParams {
        let mut exact = params.clone();
        exact.search_mode = crate::core::search::SearchMode::Exact;
        exact.block_prune.force_exact = true;
        exact
    }

    /// PAX RaBitQ→SQ8 cascade attempt for a `.pax` segment — the co-designed
    /// approximate read path (P3 C.2: metadata pre-prune → RaBitQ candidate rank
    /// → SQ8 rerank, full f32 never decoded). Returns `Ok(Some)` when the cascade
    /// served, or `Ok(None)`/`Err` when it doesn't apply (segment isn't PAX, has no
    /// RaBitQ-coded embedding, or a transient I/O error). The caller falls back to
    /// the generic materialize-and-score scan in all of those cases, so this is
    /// additive and mixed-read-safe.
    ///
    /// **Metric gate.** Serves only Euclidean collections — the cascade's rerank is
    /// L2-validated (recall 0.932 @ N=100k). Other metrics stay on the generic scan
    /// until the cascade is metric-generalized + re-validated (follow-up).
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(feature = "cold-deletion-vectors"), allow(unused_variables))]
    async fn try_pax_cascade(
        &self,
        sstable_path: &str,
        query_vector: &[f32],
        filter_expression: Option<&FilterExpression>,
        strict_security_filter: Option<&FilterExpression>,
        k: usize,
        distance_metric: DistanceMetric,
        collection_id: &str,
        collection_root: &str,
        snapshot_lsn: u64,
        known_size: Option<u64>,
        deferred: Option<&deferred::DeferredRehydrate>,
        shortlist: ShortlistPolicy,
        filter_context: &crate::core::search::sql_value_filter::FilterContext,
    ) -> anyhow::Result<Option<Vec<VersionedCandidate>>> {
        // PR-D L4: one top-k block stash per segment cascade, shared by its
        // Region-D OID resolve and its rehydration (one block wave, not two).
        let return_factor = deferred
            .and_then(deferred::DeferredRehydrate::polish_factor)
            .unwrap_or(1);
        crate::storage::engines::sst::segment_format::scope_topk_stash(
            return_factor,
            // On the heap: held by value, this future sits in every frame up to
            // the search's entry, which then needs more than a thread's default
            // 2 MiB stack in a debug build.
            Box::pin(async move {
                // TD-RDSTRAT-13 PR-B: umbrella wall over the whole cascade — the four
                // stage timers (probe rank, Region-B, Region-D, rehydrate) decompose
                // this span; their sum vs this value names any unattributed remainder.
                let cascade_started = std::time::Instant::now();
                let _cascade_umbrella = UmbrellaTimer::new(cascade_started);
                use proximadb_block_format::RankMetric;
                // Map the query metric to a cascade rank metric. Euclidean + Cosine
                // carry the SIFT-ratchet recall validation; DotProduct is also routed
                // (`should_try_pax_cascade`) and mapped, but its filtered-recall
                // validation is the TD-FPRUNE-1 filtered-ratchet follow-up — exotic
                // metrics stay on the generic scan.
                let Some(rank_metric) = (match distance_metric {
                    DistanceMetric::Euclidean => Some(RankMetric::L2),
                    DistanceMetric::Cosine => Some(RankMetric::Cosine),
                    DistanceMetric::DotProduct => Some(RankMetric::DotProduct),
                    _ => None,
                }) else {
                    return Ok(None);
                };
                let fs = self
                    .filesystem()
                    .get_filesystem(sstable_path)
                    .map_err(|e| anyhow::anyhow!("opening PAX segment {sstable_path}: {e}"))?;

                // ADR-062 / TD-RDSTRAT-6: a coalesced-RaBitQ segment takes the
                // scan-then-rerank path — one RaBitQ-region GET (keep=100% rank) + one
                // footer GET + a few coalesced survivor-block GETs. Detected by the 4 B
                // `SEG_HEADER_MAGIC` head; a legacy segment (PBLK head) falls through to
                // the in-block RaBitQ cascade below (mixed-read). Any I/O error / `None`
                // also falls through (safe degradation, never an incorrect result).
                //
                // Filtered queries: with the ADR-089 P1 gate ON (the default), a
                // Stage-F metadata pre-scan builds a row allow-set and the cascade
                // ranks ONLY matching rows (row-accurate — same `evaluate_filter_proxima`
                // semantics as the exact path). Gate OFF (kill-switch
                // `PROXIMADB_PAX_FILTERED_CASCADE=0`), a non-coalesced segment, or any
                // stage-F failure routes the filtered query past the cascade to the
                // exact materialize-and-rank path below.
                {
                    use crate::storage::engines::sst::segment_format::{
                        pax_filtered_cascade_enabled, pax_filtered_row_allow_with_security,
                        rabitq_search_segment_coalesced_allowed,
                    };
                    // ADR-089 / TD-FPRUNE-1 P1: a filtered query builds a predicate
                    // row allow-set from the Region-D metadata (Stage F) and runs the
                    // cascade restricted to matching rows — instead of declining into
                    // the whole-object exact scan. Default-ON env gate (flipped
                    // 2026-08-31, see `pax_filtered_cascade_enabled`); any stage-F
                    // failure or a non-coalesced segment falls back to the exact path
                    // (fail-safe, never an incorrect result).
                    let restricted =
                        filter_expression.is_some() || strict_security_filter.is_some();
                    let row_allow = match restricted {
                        true if pax_filtered_cascade_enabled() => {
                            match pax_filtered_row_allow_with_security(
                                fs.as_ref(),
                                sstable_path,
                                filter_expression,
                                strict_security_filter,
                                self.segment_invariants_cache.as_deref(),
                                known_size,
                                filter_context,
                            )
                            .await
                            {
                                Ok(Some((allow, _stats))) if allow.is_empty() => {
                                    // Provably zero matching rows in THIS segment —
                                    // an empty per-file result (other segments/WAL
                                    // still contribute via the caller's merge).
                                    return Ok(Some(Vec::new()));
                                }
                                Ok(Some((allow, _stats))) => Some(allow),
                                Ok(None) => None, // non-coalesced → exact fallback
                                Err(e) => {
                                    tracing::warn!(
                                        "stage-F row allow-set failed for {sstable_path} \
                                 (falling back to exact scan): {e}"
                                    );
                                    None
                                }
                            }
                        }
                        _ => None,
                    };
                    // ADR-065: call the coalesced path directly — it reads the 56 B
                    // header-prefix internally (cached) + returns Ok(None) for a non-
                    // coalesced segment, so no separate 4 B magic-detection GET is needed
                    // (collapses the redundant offset-0 prefix read the FS trace found).
                    if !restricted || row_allow.is_some() {
                        // Boxed: the cascade future is large, and it is awaited
                        // under one of two scopes below.
                        let search = Box::pin(rabitq_search_segment_coalesced_allowed(
                            fs.as_ref(),
                            sstable_path,
                            query_vector,
                            k,
                            // ADR-104 D4: the survivor pool is the query's shortlist policy.
                            shortlist,
                            rank_metric,
                            self.segment_invariants_cache.as_deref(),
                            self.survivor_cache.as_deref(),
                            row_allow.as_ref(),
                            known_size,
                        ));
                        // O1: with a deferred table, stop after the rerank — the
                        // OIDs come from rehydrating the merged winners.
                        let coalesced_hits = if deferred.is_some() {
                            crate::storage::engines::sst::segment_format::scope_deferred_topk_oids(
                                search,
                            )
                            .await?
                        } else {
                            search.await?
                        };
                        if let Some(hits) = coalesced_hits {
                            // TD-DELVEC-1 WI-4 slice 2: merge-on-read on the RaBitQ ANN
                            // path — warm this segment's deletion vector, then drop hits
                            // whose row position (`CascadeHit::position`, the global row
                            // index the coalesced scan scored = the space the DV keys on)
                            // is deleted as of the scan's snapshot LSN. A cold delete is
                            // invisible on the cascade path too. Best-effort: no DV store
                            // or a load failure ⇒ no skipping (degraded, not a query
                            // failure). Under the default build this filter is cfg'd out.
                            #[cfg(feature = "cold-deletion-vectors")]
                            let hits = if let Some(dv) = self.deletion_vector_store.as_ref() {
                                let _ = dv.load(sstable_path).await;
                                let mut kept = Vec::with_capacity(hits.len());
                                for h in hits {
                                    if !dv
                                        .is_deleted_as_of(sstable_path, h.position, snapshot_lsn)
                                        .await
                                    {
                                        kept.push(h);
                                    }
                                }
                                kept
                            } else {
                                hits
                            };
                            if let Some(deferred) = deferred {
                                debug!(
                                    target: deferred::TRACE_TARGET,
                                    path = sstable_path,
                                    candidates = hits.len(),
                                    "segment cascade: OID resolve deferred to the merge"
                                );
                                crate::observability::io_trace::record_vector_ann_proof();
                                return Ok(Some(
                                    hits.iter()
                                        .map(|h| {
                                            (
                                                deferred.placeholder(
                                                    sstable_path,
                                                    h,
                                                    &distance_metric,
                                                ),
                                                None,
                                            )
                                        })
                                        .collect(),
                                ));
                            }
                            // TD-FPRUNE-1 top-k rehydration: the exact path this cascade
                            // replaces returns full record metadata (props); the cascade
                            // ranks from codes and knows only id+score+vector. Fetch the
                            // k winners' records (position-selective, bounded by the hit
                            // set) so the filtered response keeps the same shape as the
                            // exact path. A row that cannot be read fails the cascade: a
                            // hit without its properties would look like a row that has none.
                            let positions: Vec<u32> = hits.iter().map(|h| h.position).collect();
                            let rehydrated =
                        crate::storage::engines::sst::segment_format::read_records_by_positions(
                            fs.as_ref(),
                            sstable_path,
                            &positions,
                            &[],
                            &[],
                            None,
                            self.segment_invariants_cache.as_deref(),
                        )
                        .await?;
                            let mut records = Vec::with_capacity(hits.len());
                            for (h, full) in hits.into_iter().zip(rehydrated) {
                                let full = row_at(full, h.position, sstable_path)?;
                                let sim = proximadb_distance_kernel::engine::SimilarityResult::new(
                                    h.distance,
                                    distance_metric,
                                )
                                .normalized_score;
                                let mut r = OptimizedSearchRecord::new(h.oid, sim);
                                // `new` leaves `similarity: None`, and the response
                                // boundary displays `similarity.unwrap_or(0.0)` — set
                                // it so cascade hits don't render as score 0.0.
                                r.similarity = Some(sim);
                                if let Some(v) = h.vector {
                                    r = r.add_vector(v);
                                }
                                r.metadata =
                                    proximadb_records::conversions::proxima_tree_to_value_map(
                                        &full.props,
                                    );
                                r.vector_id = Some(full.oid.clone());
                                // Mandate 16a + MVCC: carry the version and
                                // validity of the PERSISTED copy so the
                                // service merge can (a) drop a TTL-expired
                                // row via `is_dead` and (b) order this copy
                                // against unflushed WAL versions by freshness
                                // instead of by source priority.
                                stamp_persisted_version(&mut r, &full);
                                records.push((r, Some(full.version_key())));
                            }
                            crate::observability::io_trace::record_vector_ann_proof();
                            return Ok(Some(records));
                        }
                    }
                }

                // The legacy in-block RaBitQ cascade (whole-read / striped / centroid-prune)
                // was superseded by coalesced scan-then-rerank (ADR-062 / TD-RDSTRAT-6) and
                // removed. A non-coalesced RaBitQ segment (none exist after the #1024
                // default-on flip) or a filtered query falls through to the caller's exact
                // materialize-and-rank path (`search_pax_file_exact`) — safe degradation,
                // never an incorrect result.
                let _ = (collection_id, collection_root);
                Ok(None)
            }),
        )
        .await
    }

    // pax_rabitq_pool_for_top_k moved to segment_format.rs (PR2: adaptive M,
    // now scales with the segment's row count N via region.n_rows()).

    /// Main unified search implementation with orchestration
    ///
    /// This is the primary search entry point that implements intelligent
    /// search routing and the three-stage filtering pipeline.
    pub async fn search_vectors_unified(
        &self,
        ctx: &StorageQueryContext,
    ) -> Result<Vec<OptimizedSearchRecord>> {
        // TD-CACHEC-1: scope survivor-cache reads of THIS search future to its
        // catalog collection id. Here, not in the trait impl, so callers
        // holding a concrete `SstEngine` (inherent method wins) are covered
        // too. An unidentified context is left unattributed.
        let collection_id = ctx.collection_id();
        let search = self.search_live_segments(ctx);
        if collection_id.is_empty() {
            return search.await;
        }
        crate::storage::engines::sst::survivor_range_cache::with_read_collection(
            collection_id,
            search,
        )
        .await
    }

    /// How often a search is tried when segments it listed are gone.
    const SEARCH_ATTEMPTS: usize = 3;

    /// One search over segments that a compaction, here or on another server, may
    /// replace while it runs. Compaction publishes its output before it deletes its
    /// inputs, so a search that could not read a segment, because it is gone, runs
    /// again on a new listing. A segment that is still there keeps the search's own
    /// answer: a new listing would not help.
    async fn search_live_segments(
        &self,
        ctx: &StorageQueryContext,
    ) -> Result<Vec<OptimizedSearchRecord>> {
        for _ in 0..Self::SEARCH_ATTEMPTS {
            let (result, unread) = scope_search(self.search_vectors_unified_inner(ctx)).await;
            let gone = join_all(unread.iter().map(|url| self.is_gone(url))).await;
            if !gone.contains(&true) {
                if let (Err(error), false) = (&result, unread.is_empty()) {
                    crate::storage::engines::sst::metrics::UNREADABLE_SEGMENT_SEARCHES.inc();
                    warn!(collection = ctx.collection_id(), %error, "SST search failed");
                }
                return result;
            }
            if let Some(directory) = ctx.collection_storage_path() {
                invalidate_segment_listing_cache(self.filesystem(), &directory);
            }
            tracing::debug!(?unread, "a listed segment is gone; searching again");
        }
        crate::storage::engines::sst::metrics::UNREADABLE_SEGMENT_SEARCHES.inc();
        anyhow::bail!("SST search: compaction kept replacing the segments being read")
    }

    async fn is_gone(&self, url: &str) -> bool {
        match self.filesystem().get_filesystem(url) {
            Ok(fs) => matches!(fs.exists(url).await, Ok(false)),
            Err(_) => false,
        }
    }

    async fn search_vectors_unified_inner(
        &self,
        ctx: &StorageQueryContext,
    ) -> Result<Vec<OptimizedSearchRecord>> {
        let _search_start = std::time::Instant::now();
        // ADR-030 / TD-158: attribute this query's SST compute to KRU on any exit
        // path (records the elapsed time to the active io_trace on drop).
        let _compute_guard = ComputeMsGuard::new("sst");

        // Track metadata access for cache optimization
        if let Some(orch) = self.orchestrator() {
            (**orch).pattern_tracker().track_access_async(
                format!("{}::sst::metadata", ctx.collection_id()),
                crate::storage::cache::orchestrator::CacheType::Metadata,
            );
        }

        // Extract search parameters from context
        let collection_id = ctx.collection_id();
        let storage_url = ctx
            .collection_storage_path()
            .ok_or_else(|| SstError::InvalidArgument("No storage URL in context".into()))?;
        let query_vector = ctx
            .query_vector()
            .ok_or_else(|| SstError::InvalidArgument("No query vector in context".into()))?;
        let k = ctx.top_k();
        let distance_metric = ctx.distance_metric();
        let filter_expression = ctx.search_params.filter_expression.as_ref();
        let cache_policy = self.vector_cache_policy();

        info!(
            "🚀 SST: Starting unified search for collection {} with {} dimensions",
            collection_id,
            query_vector.len()
        );

        // TD-165: route exact-vs-approximate by the query's `SearchMode` intent —
        // the orchestrated index path below otherwise ignores it, so an `Exact`
        // query (the default) silently received approximate results, and a cold
        // HNSW rebuild was observed excluding the true NN from its candidate pool
        // entirely (f32-rerank cannot recover a candidate that was never surfaced).
        //   - `Exact`        → exact segment scan (honor the 100% contract).
        //   - `Approximate`  → orchestrated index (caller accepted the recall trade).
        //   - `Adaptive{t}`  → exact when the scan fits one ranged GET (cost gate)
        //                      and within the per-query count cap `t`, else index.
        // The cost gate is dim-aware (bytes = N·dim·4), not a flat vector count.
        // `segment_vector_count` is read only for `Adaptive`, and only the exact arm
        // is taken here — which also skips the multi-second cold AXIS rebuild below.
        // See `docs/12-design/EXACT_VS_ANN_ROUTING_COST_MODEL_2026_06_26.adoc`.
        // ADR-028 precedence: an explicit per-query `SearchMode` (Exact/Approximate)
        // wins outright; the default `Adaptive` arm defers to the collection
        // `index_policy` (mode=exact pin, or a byte_budget override) and then the
        // cost-derived auto-default.
        let want_exact = self
            .want_exact_search(ctx, query_vector, &storage_url)
            .await;
        if want_exact {
            info!(
                "🎯 SST: exact segment scan for collection {} (SearchMode honored; cost-gated) — guaranteed recall (TD-165)",
                collection_id
            );
            let result = self
                .execute_exact_segment_scan(
                    ctx,
                    collection_id,
                    &storage_url,
                    query_vector,
                    k,
                    distance_metric,
                    filter_expression,
                )
                .await;
            if result.is_ok() {
                Self::record_completed_vector_access(
                    ctx,
                    &storage_url,
                    query_vector.len(),
                    k,
                    filter_expression.is_some(),
                    crate::observability::io_trace::VectorAccessPath::Exact,
                    cache_policy,
                );
            }
            return result;
        }

        let ann_proofs_before = crate::observability::io_trace::vector_ann_proof_count();

        // Determine search strategy based on context
        // Co-design search routing: the collection's index_configs is authoritative.
        // - Empty index_configs → use_axis_indexes=false → co-designed PAX scan
        //   (RaBitQ + SQ8 + A0 coarse-probe from object storage). The segment IS
        //   the index; no in-memory HNSW/IVF is built or queried.
        // - HNSW/IVF in index_configs → use_axis_indexes=true → AXIS in-memory
        //   search (hot/streaming, low-latency path).
        //
        // The global AXIS manager being registered (has_axis_manager=true) does NOT
        // force AXIS on collections that didn't ask for it — that was the pre-fix
        // bug (OR logic → AXIS intercepted every collection → 8.6GB RSS + 1.76%
        // recall for co-design collections whose PAX scan was never exercised).
        let use_orchestration = self.use_orchestrated_search(ctx);
        let mut axis_coverage = None;

        if use_orchestration {
            debug!("🔍 SST: AXIS manager is available for HNSW/IVF search");
            // TD-112: if the in-memory AXIS index is absent (e.g. after a
            // restart), rebuild it from the durable SST segments before
            // searching, so post-flush recall does not silently degrade to a
            // brute-force segment scan.
            axis_coverage = self
                .ensure_axis_index_from_sst(collection_id, &storage_url)
                .await?;
        }

        let result = if let Some(axis_coverage) = axis_coverage {
            // Use advanced orchestration when available
            self.execute_orchestrated_search(
                ctx,
                collection_id,
                &storage_url,
                query_vector,
                k,
                distance_metric,
                filter_expression,
                axis_coverage,
            )
            .await
        } else {
            // Use direct search for simple queries
            self.execute_direct_search(
                ctx,
                collection_id,
                &storage_url,
                query_vector,
                k,
                distance_metric,
                filter_expression,
            )
            .await
        };
        if result.is_ok()
            && crate::observability::io_trace::vector_ann_proof_count() > ann_proofs_before
        {
            Self::record_completed_vector_access(
                ctx,
                &storage_url,
                query_vector.len(),
                k,
                filter_expression.is_some(),
                crate::observability::io_trace::VectorAccessPath::Ann,
                cache_policy,
            );
        }
        result
    }

    /// TD-112: lazily rebuild a collection's AXIS index from its durable SST
    /// segments when the in-memory index is absent.
    ///
    /// AXIS indexes are in-memory; after a restart they are empty and — for HNSW,
    /// or IVF flushed in sub-train-threshold batches — are not persisted, so
    /// post-flush search would silently degrade to a brute-force segment scan.
    /// This reads the flushed records back from the segments and re-indexes them
    /// through the same `handle_flushed_vectors` hook the flush path uses,
    /// covering every index type (unlike the IVF-only persist+cold-load path).
    /// At most one potentially expensive rebuild runs for a collection at a
    /// time: a query that arrives meanwhile waits for it and shares its outcome.
    ///
    /// Returns the index's coverage of the current segments
    /// (`IndexMetrics::segment_coverage`), `None` when it holds only a part of
    /// them and must not answer alone (TD-SEARCH-5). The one error is a segment
    /// that has to be re-ingested (TD-QTIER-2).
    async fn ensure_axis_index_from_sst(
        &self,
        collection_id: &str,
        storage_url: &str,
    ) -> Result<Option<u64>> {
        let Some(axis) = self.axis_manager() else {
            return Ok(None);
        };
        // WAL replay and new rows also fill the index, so how many rows it holds
        // says nothing about the segments (#1126, TD-SEARCH-5).
        let Ok(files) = self.discover_sstable_files(storage_url).await else {
            return Ok(None);
        };
        let segments: Vec<&str> = files.iter().map(|file| file.url.as_str()).collect();
        if let Some(coverage) = axis.segment_coverage(collection_id, &segments).await {
            return Ok(Some(coverage));
        }
        // A failure is not sticky: only the queries that waited see it, and a
        // later query retries.
        match axis_rebuild_turn(collection_id).await {
            AxisRebuildTurn::Run(permit) => {
                let result = self
                    .rebuild_axis_index_from_sst(axis.as_ref(), collection_id, storage_url, &files)
                    .await;
                permit.finish(&result);
                result?;
            }
            AxisRebuildTurn::Finished(outcome) => outcome.map_err(anyhow::Error::msg)?,
        }
        Ok(axis.segment_coverage(collection_id, &segments).await)
    }

    /// The rebuild itself; [`Self::ensure_axis_index_from_sst`] decides when.
    /// A rebuild that could not run to its end leaves the segments uncovered.
    async fn rebuild_axis_index_from_sst(
        &self,
        axis: &dyn proximadb_index_traits::IndexEngine,
        collection_id: &str,
        storage_url: &str,
        files: &[DiscoveredSstFile],
    ) -> Result<()> {
        // `read_all_records` does not read Arrow segments.
        if files.iter().any(|file| file.url.ends_with(".arrow")) {
            return Ok(());
        }
        // M1-3 cold-read recall: if EVERY durable segment is a RaBitQ-PAX segment
        // WITHOUT an f32 tier (the default write format), rebuilding AXIS from it
        // would index COARSE RaBitQ-reconstructed vectors (block-format reader.rs:
        // "RaBitQ is a search representation; reconstruction is coarse") → ~0.46
        // recall — WORSE than letting the cold search fall through to the RaBitQ
        // cascade (~0.93, which ranks the RaBitQ codes properly via
        // `try_pax_cascade`). Skip the lossy rebuild; the dispatch fallback
        // reaches the cascade for `.pax` Euclidean/Cosine. Any exact-readable
        // segment (RawF32/SQ8/RaBitQ-with-tier/`.sst`/`.arrow`) breaks the
        // `all()` check and rebuilds normally (exact AXIS). See
        // `pax_segment_is_coarse_rabitq_without_f32_tier`.
        if self
            .all_segments_coarse_rabitq_pax_without_f32_tier(storage_url, files)
            .await
        {
            tracing::info!(
                "M1-3 cold-read: RaBitQ-PAX without f32 tier for '{collection_id}' ({} segments) \
                 — skipping coarse AXIS rebuild; cold reads use the RaBitQ cascade",
                files.len()
            );
            return Ok(());
        }

        // Read all records from the durable SST segments via the storage trait's
        // `read_all_records` (UnifiedSSTReader::read_batch). The per-segment
        // `read_segment_records` / `read_all_records_for_compaction` path returned
        // EMPTY for a single ProximaBlocks segment (its `apply_strategy` produced
        // 0 data blocks from the minimal compaction context), which left the AXIS
        // store unrepopulated after an index-store loss (TD-184).
        let records = match self
            .read_all_records(collection_id, Some(storage_url))
            .await
        {
            Ok(r) => r,
            Err(e) if Self::scan_needs_reingest(&e) => {
                return Err(anyhow::anyhow!(
                    "collection '{collection_id}' cannot be indexed: {e:#}"
                ));
            }
            Err(e) => {
                tracing::warn!(
                    "TD-112 rebuild: read_all_records failed for '{collection_id}': {e}"
                );
                return Ok(());
            }
        };
        if records.is_empty() {
            return Ok(());
        }

        // Segments arrive in no version order, and the index keeps the last copy
        // it is given.
        let records = proximadb_records::keep_newest_by(
            records,
            |record| record.oid.as_str(),
            proximadb_records::ProximaRecord::version_key,
        );
        let count = records.len();
        match axis
            .handle_flushed_vectors(
                collection_id,
                records,
                files.iter().map(|f| f.url.clone()).collect::<Vec<_>>(),
            )
            .await
        {
            Ok(()) => {
                tracing::info!(
                    "TD-112: rebuilt AXIS index for '{collection_id}' from {count} vectors across {} segments",
                    files.len()
                );
                Ok(())
            }
            Err(e) => {
                tracing::warn!(
                    "TD-112 rebuild: AXIS rebuild-from-SST failed for '{collection_id}': {e}"
                );
                Ok(())
            }
        }
    }

    /// True iff EVERY file in `files` is a `.pax` segment whose `EMBED_BASE` is
    /// RaBitQ-coded with no f32 tier (no exact data: an index rebuilt from it
    /// would be coarse), so the rebuild is skipped and cold reads use the RaBitQ
    /// cascade. Any other file, or a read error, returns `false`.
    ///
    /// TD-PAXMETA-1 (ADR-098 D2): a directory-covered segment whose entry
    /// records the exact f32 tier answers this with no read — a segment WITH
    /// the tier rebuilds exact, which is the `false` this guard returns for
    /// "RaBitQ with an f32 tier". An entry WITHOUT the tier keeps today's
    /// whole-object byte probe (the directory does not record the block-level
    /// embed quant the predicate keys on), so the directory never changes the
    /// guard's answer, it only removes reads it can prove unnecessary. Pinned
    /// by `directory_facts_answer_collection_questions_with_zero_gets`.
    async fn all_segments_coarse_rabitq_pax_without_f32_tier(
        &self,
        storage_url: &str,
        files: &[DiscoveredSstFile],
    ) -> bool {
        use crate::storage::engines::sst::segment_format::pax_segment_is_coarse_rabitq_without_f32_tier;
        let directory = self.directory_segment_facts(storage_url, files).await;
        for file in files {
            if !file.url.ends_with(".pax") {
                return false; // legacy `.sst` / `.arrow` → exact-readable → rebuild
            }
            if directory
                .as_ref()
                .and_then(|d| d.get(file.url.as_str()))
                .is_some_and(|facts| facts.has_f32_tier)
            {
                return false; // exact tier recorded → rebuild exact, no read
            }
            if COARSE_PAX_SEGMENTS.contains_key(&file.url) {
                continue;
            }
            let Ok(fs) = self.filesystem().get_filesystem(&file.url) else {
                return false; // can't open → don't skip; let the rebuild try
            };
            let Ok(bytes) = fs.read_resident(&file.url).await else {
                return false;
            };
            if !pax_segment_is_coarse_rabitq_without_f32_tier(&bytes) {
                return false; // RawF32/SQ8/RaBitQ-with-tier → rebuild exact
            }
            if COARSE_PAX_SEGMENTS.len() >= PAX_FOOTER_FACTS_CACHE_MAX {
                COARSE_PAX_SEGMENTS.clear(); // bounded, as `PAX_FOOTER_FACTS` is
            }
            COARSE_PAX_SEGMENTS.insert(file.url.clone(), ());
        }
        !files.is_empty()
    }

    async fn read_pax_body(&self, path: &str) -> Result<std::sync::Arc<Vec<u8>>> {
        if let Some(bytes) = super::query_body::get(path) {
            return Ok(bytes);
        }
        super::staged_write::read_object_bytes(&self.filesystem_port(), path)
            .await
            .map(std::sync::Arc::new)
            .map_err(|e| anyhow::anyhow!("read pax segment {path}: {e}"))
    }

    /// Read all records from one SST segment, dispatching on the engine's block
    /// format (an engine writes a single format, so no per-file detection).
    async fn read_segment_records(
        &self,
        file: &str,
        format: crate::storage::engines::sst::block_format::BlockFormat,
    ) -> Result<Vec<proximadb_records::ProximaRecord>> {
        use crate::storage::engines::sst::block_format::BlockFormat;
        match format {
            BlockFormat::ArrowBlock => {
                // Cloud URLs download to a scratch file for the path-based reader
                // (defect-6 read class); local paths pass through.
                let seg = crate::storage::engines::sst::staged_write::LocalizedSegment::fetch(
                    &self.filesystem_port(),
                    file,
                )
                .await?;
                let reader = ArrowBlockReader::open(seg.path())
                    .map_err(|e| anyhow::anyhow!("open arrow segment {file}: {e}"))?;
                reader
                    .read_all()
                    .map_err(|e| anyhow::anyhow!("read arrow segment {file}: {e}"))
            }
            BlockFormat::ProximaBlocks => {
                self.sstable_reader()
                    .read_all_records_for_compaction(&[file.to_string()])
                    .await
            }
            BlockFormat::PaxBlock => {
                // P3: read a PAX segment via the mixed-format primitive (magic-detected,
                // reuses PaxSegmentScanner). Best-effort schema keys (empty) for now.
                let bytes = self.read_pax_body(file).await?;
                // tenant_ctx None: the AXIS rebuild indexes vectors per-collection and
                // does not consume record.tenant_id. (Deriving the owning tenant from
                // the DrPathBuilder segment path is a follow-up for when the
                // tenant-column-drop flag is enabled end-to-end.)
                crate::storage::engines::sst::segment_format::read_segment_records(
                    &bytes,
                    &[],
                    &[],
                    None,
                )
            }
        }
    }

    /// Execute orchestrated search with intelligent routing
    ///
    /// This method uses the AXIS manager for HNSW/IVF-based approximate search
    /// when available, falling back to direct search otherwise.
    async fn execute_orchestrated_search(
        &self,
        ctx: &StorageQueryContext,
        collection_id: &str,
        storage_url: &str,
        query_vector: &[f32],
        k: usize,
        distance_metric: DistanceMetric,
        filter_expression: Option<&FilterExpression>,
        axis_coverage: u64,
    ) -> Result<Vec<OptimizedSearchRecord>> {
        info!("🎯 SST: Using orchestrated search strategy");

        // Check if AXIS manager is available for HNSW/IVF search
        if let Some(axis_manager) = self.axis_manager() {
            info!(
                "🔗 SST: AXIS manager available, attempting HNSW index search for collection {}",
                collection_id
            );

            // Convert filter expression to index metadata filters
            let index_filters = Self::convert_filter_to_index(filter_expression);

            // Build hybrid query for the index trait
            let hybrid_query = IndexHybridQuery {
                collection_id: collection_id.to_string(),
                vector_query: Some(IndexVectorQuery::Dense {
                    vector: query_vector.to_vec(),
                    similarity_threshold: 0.0,
                }),
                metadata_filters: index_filters,
                id_filters: Vec::new(),
                top_k: k,
                include_expired: false,
                // Thread the accuracy-vs-latency knob into the index query so the
                // warm HNSW/IVF path honors `exact`/`approximate`/`approximate:N`
                // (mapped to HNSW `ef` / IVF `nprobe`). `None` ⇒ index default.
                search_effort: ctx
                    .search_params
                    .search_mode
                    .to_search_effort()
                    .map(|effort| match effort {
                        crate::core::search::SearchEffort::Exact => IndexSearchEffort::Exact,
                        crate::core::search::SearchEffort::Approximate { hint } => {
                            IndexSearchEffort::Approximate { hint }
                        }
                    }),
            };

            // Execute AXIS query (HNSW or IVF based on index type).
            //
            // Phase timer surfaces what fraction of the warm-path
            // latency is the actual AXIS walk vs the surrounding
            // dispatch (HybridQuery construction above, result
            // conversion below, outer get-or-create-via-OnceLock).
            // Empirically (10K × 128d cosine) the AXIS walk itself
            // is ~1 ms; the rest is dispatch + conversion overhead.
            let axis_start = std::time::Instant::now();
            match axis_manager.query(hybrid_query).await {
                Ok(axis_results) => {
                    let axis_us = axis_start.elapsed().as_micros() as u64;
                    info!(
                        "✅ SST: AXIS HNSW search completed in {:?} - found {} candidates",
                        std::time::Duration::from_micros(axis_us),
                        axis_results.results.len()
                    );
                    tracing::info!(
                        target: "sst_warm_phase",
                        phase = "axis_query",
                        elapsed_us = axis_us,
                        n_results = axis_results.results.len(),
                        "phase done"
                    );
                    tracing::info!(
                        target: "axis_diag",
                        site = "execute_orchestrated_search.result",
                        n_results = axis_results.results.len(),
                        top1_id = axis_results.results.first().map(|r| r.vector_id.as_str()).unwrap_or(""),
                        top1_raw_similarity = ?axis_results.results.first().map(|r| r.similarity),
                        "AXIS query returned — values are raw ScoredResult.similarity, no further normalization is applied before returning to caller"
                    );

                    // Convert AXIS results to OptimizedSearchRecord
                    let convert_start = std::time::Instant::now();
                    let results: Vec<OptimizedSearchRecord> = axis_results
                        .results
                        .into_iter()
                        .take(k)
                        .map(|scored| OptimizedSearchRecord {
                            id: scored.vector_id.to_string(),
                            vector_id: Some(scored.vector_id.to_string()),
                            score: scored.similarity,
                            similarity: Some(scored.similarity),
                            vector: None, // AXIS doesn't return vectors by default
                            valid_to_ns: scored.valid_to_ns(), // TTL (TD-QCACHE-TTL-1)
                            ..Default::default()
                        })
                        .collect();
                    let convert_us = convert_start.elapsed().as_micros() as u64;
                    tracing::info!(
                        target: "sst_warm_phase",
                        phase = "axis_result_convert",
                        elapsed_us = convert_us,
                        n_results = results.len(),
                        "phase done"
                    );

                    // A flush may have cleared the index under this query.
                    let still_covered = match self.discover_sstable_files(storage_url).await {
                        Ok(files) => {
                            let segments: Vec<&str> =
                                files.iter().map(|file| file.url.as_str()).collect();
                            axis_manager
                                .segment_coverage(collection_id, &segments)
                                .await
                                == Some(axis_coverage)
                        }
                        Err(_) => false,
                    };
                    if results.is_empty() || !still_covered {
                        info!("⚠️ SST: AXIS cannot answer alone, falling back to direct search");
                        return self
                            .fallback_to_direct_search(
                                ctx,
                                collection_id,
                                storage_url,
                                query_vector,
                                k,
                                distance_metric,
                                filter_expression,
                                true,
                                true,
                            )
                            .await;
                    }

                    crate::observability::io_trace::record_vector_ann_proof();
                    return Ok(results);
                }
                Err(e) => {
                    warn!(
                        "⚠️ SST: AXIS query failed ({}), falling back to direct search",
                        e
                    );
                }
            }
        } else {
            debug!("🔍 SST: AXIS manager not available, using direct search");
        }

        // Fall back to direct search if AXIS is unavailable or failed
        self.fallback_to_direct_search(
            ctx,
            collection_id,
            storage_url,
            query_vector,
            k,
            distance_metric,
            filter_expression,
            true, // include_vectors
            true, // include_metadata
        )
        .await
    }

    /// Convert FilterExpression to AXIS MetadataFilter format
    fn convert_filter_to_index(
        filter_expression: Option<&FilterExpression>,
    ) -> Vec<IndexMetadataFilter> {
        // Canonical converter (redundancy pass 3): the six per-engine copies
        // had drifted — only SST mapped Contains/StartsWith/EndsWith/Like/
        // Between. See proximadb_filter_expression::to_index_metadata_filters.
        proximadb_filter_expression::to_index_metadata_filters(filter_expression)
    }

    /// Execute direct search without orchestration
    async fn execute_direct_search(
        &self,
        ctx: &StorageQueryContext,
        collection_id: &str,
        storage_url: &str,
        query_vector: &[f32],
        k: usize,
        distance_metric: DistanceMetric,
        filter_expression: Option<&FilterExpression>,
    ) -> Result<Vec<OptimizedSearchRecord>> {
        info!("🔍 SST: Using direct search strategy");

        self.fallback_to_direct_search(
            ctx,
            collection_id,
            storage_url,
            query_vector,
            k,
            distance_metric,
            filter_expression,
            true, // include_vectors
            true, // include_metadata
        )
        .await
    }

    /// Fallback direct search implementation
    ///
    /// This method implements a simplified but efficient search that:
    /// 1. Discovers relevant SSTable files
    /// 2. Searches each file using the unified reader
    /// 3. Combines and ranks results
    pub async fn fallback_to_direct_search(
        &self,
        ctx: &StorageQueryContext,
        collection_id: &str,
        storage_url: &str,
        query_vector: &[f32],
        top_k: usize,
        distance_metric: DistanceMetric,
        filter_expression: Option<&FilterExpression>,
        include_vectors: bool,
        include_metadata: bool,
    ) -> Result<Vec<OptimizedSearchRecord>> {
        // O1 (as in `fallback_to_direct_search_arc`): rehydrate only the
        // merged winners; an unresolvable winner re-runs per segment.
        let mut deferred = deferred::maybe_new(
            collection_id,
            top_k,
            &ctx.collection,
            query_vector,
            distance_metric,
        );
        let mut use_deferred = deferred.is_some();
        let mut fetch_k = top_k;
        let mut retried_overfetch = false;
        loop {
            let current_deferred = deferred.take().or_else(|| {
                use_deferred
                    .then(|| {
                        deferred::maybe_new(
                            collection_id,
                            fetch_k,
                            &ctx.collection,
                            query_vector,
                            distance_metric,
                        )
                    })
                    .flatten()
            });
            let retryable = current_deferred.is_some();
            // Boxed: the scan future is large and this loop may run it twice.
            let attempt = Box::pin(self.direct_search_with(
                current_deferred,
                ctx,
                collection_id,
                storage_url,
                query_vector,
                fetch_k,
                top_k,
                distance_metric,
                filter_expression,
                include_vectors,
                include_metadata,
            ))
            .await;
            if let Err(e) = &attempt
                && deferred::retry_due(retryable, e)
            {
                deferred::note_retry(collection_id, e);
                use_deferred = false;
                continue;
            }
            let outcome = attempt?;
            // TD-SST-1: if cross-segment tombstones / MVCC supersession
            // dropped candidates and left fewer than `top_k` live results, search
            // again for more, four times as many each time and past the known
            // dead OIDs, or as many as the bound allows, while the segments have
            // more to offer: at most six more passes. The first widening runs even when
            // the segments seemed exhausted, because a larger `k` also widens the
            // approximate shortlist (zero extra work with no suppressions).
            if outcome.suppressed_any
                && outcome.results.len() < top_k
                && !(retried_overfetch && outcome.exhausted)
            {
                let target = top_k
                    .saturating_add(outcome.dead_oid_count.max(top_k))
                    .max(fetch_k.saturating_mul(4))
                    .min(MAX_MVCC_OVERFETCH_K);
                if target > fetch_k {
                    fetch_k = target;
                    retried_overfetch = true;
                    continue;
                }
            }
            return Ok(outcome.results);
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn direct_search_with(
        &self,
        deferred: Option<std::sync::Arc<deferred::DeferredRehydrate>>,
        ctx: &StorageQueryContext,
        collection_id: &str,
        storage_url: &str,
        query_vector: &[f32],
        fetch_k: usize,
        final_k: usize,
        distance_metric: DistanceMetric,
        filter_expression: Option<&FilterExpression>,
        include_vectors: bool,
        include_metadata: bool,
    ) -> Result<DirectSearchOutcome> {
        let shortlist = shortlist_policy_for(ctx);
        tracing::debug!(
            "[SST] Starting direct search for collection {}, storage_url: {}",
            collection_id,
            storage_url
        );

        // TD-DELVEC-1 WI-4: capture the scan's snapshot LSN once per direct-scan
        // invocation for merge-on-read deletion-vector filtering in
        // `search_pax_file_exact`. Captured at this convergence point — every route
        // that reaches a `.pax` exact read funnels through here (exact segment scan,
        // orchestrated AXIS fallback, and plain direct search) — so cold deletes are
        // hidden uniformly across all of them. A later capture is strictly correct
        // for slice 1's "hide deletes" goal (a larger LSN surfaces more deletes to
        // the filter). Falls back to u64::MAX (see all deletes) when no freshness
        // source is wired.
        #[cfg(feature = "cold-deletion-vectors")]
        let snapshot_lsn = match self.freshness_lsn_source_ref() {
            Some(src) => src.current_lsn(collection_id).await,
            None => u64::MAX,
        };
        #[cfg(not(feature = "cold-deletion-vectors"))]
        let snapshot_lsn: u64 = u64::MAX;

        let mut all_candidates: Vec<VersionedCandidate> = Vec::new();
        let mut global_versions = proximadb_records::NewestVersionIndex::new();
        let mut total_dead_oids: usize = 0;

        // Phase 7.2 warm-path profiling: emit per-phase elapsed
        // timings under the dedicated `sst_warm_phase` target so a
        // bench-side tracing layer can aggregate without touching
        // unrelated logs. These calls cost one `Instant::now()` per
        // phase boundary — negligible at search granularity.
        let discovery_start = std::time::Instant::now();

        // Discover SSTable files for this collection with optional centroid pruning
        // When SearchMode is Approximate, uses centroid-based IVF-style optimization
        tracing::debug!(storage_url = %storage_url, "Discovering SSTable files");
        let search_mode = &ctx.search_params.search_mode;

        // **Honor SearchMode::Exact (2026-05-30)**: when the caller
        // asked for an exact search, force `prune_config.force_exact = true`
        // so the sqrt-based centroid block pruning doesn't silently
        // drop recall. Without this override, an Exact search at 100K
        // (where the SST has ≥100 blocks) keeps only `sqrt(num_blocks)`
        // blocks via centroid distance — measured 5% recall vs true
        // brute force on random data. Customers asking for `Exact` get
        // approximate results otherwise.
        //
        // Reconciled + measured 2026-06-28 (TD-096 S1): the 5% was this
        // Exact-pre-override path; with the override, Exact no longer
        // collapses. Approximate recall at scale (sqrt pruning keeps
        // sqrt(num_blocks) blocks — see the block-skip unit tests in
        // block_pruning.rs) is measured in
        // docs/_internal/status/TD_096_S1_RECALL_RECONCILIATION_2026_06_28.adoc.
        //
        // For `SearchMode::Approximate` and `SearchMode::Adaptive` the
        // caller's `block_prune` config flows through unchanged.
        let prune_config_owned;
        let prune_config: &crate::core::search::BlockPruneConfig =
            if matches!(search_mode, crate::core::search::SearchMode::Exact)
                && !ctx.search_params.block_prune.force_exact
            {
                prune_config_owned = crate::core::search::BlockPruneConfig {
                    force_exact: true,
                    ..ctx.search_params.block_prune.clone()
                };
                &prune_config_owned
            } else {
                &ctx.search_params.block_prune
            };
        let sstable_files = self
            .discover_sstable_files_with_centroid_pruning(
                storage_url,
                query_vector,
                distance_metric,
                search_mode,
                prune_config,
            )
            .await?;
        // TD-PAXDIR-1 D7: the server's StorageEngine search reaches this
        // fan-out, not the Arc one, so the collection centroid directory is
        // planned here too (the P5b gate run found every "directory on" query
        // on this path with the directory dark). Same preconditions and the
        // same per-segment scope as `fallback_to_direct_search_arc`.
        // ADR-042: a filtered query plans on the directory's per-block prune
        // stats instead (segments no block of which can match are skipped).
        let effective_filter =
            filter_expression.or(ctx.search_params.strict_security_filter.as_ref());
        let directory_cells = self
            .directory_choices(
                storage_url,
                &sstable_files,
                query_vector,
                fetch_k,
                distance_metric,
                effective_filter,
                prune_config.force_exact,
                shortlist_policy_for(ctx),
            )
            .await;
        // Every live segment, the skipped ones too: a skipped one may hold a newer copy.
        let mut unreported: Vec<String> = sstable_files.iter().map(|f| f.url.clone()).collect();
        let live_segments = unreported.len();
        let sstable_files: Vec<DiscoveredSstFile> = sstable_files
            .into_iter()
            .filter(|f| {
                directory_cells
                    .get(&f.url)
                    .is_none_or(|c| c.keeps_segment())
            })
            .collect();
        let discovery_us = discovery_start.elapsed().as_micros() as u64;
        tracing::info!(
            target: "sst_warm_phase",
            phase = "discovery",
            elapsed_us = discovery_us,
            file_count = sstable_files.len(),
            "phase done"
        );
        tracing::debug!(
            "[SST] Discovered {} SSTable files (search_mode={:?})",
            sstable_files.len(),
            search_mode
        );
        for (i, file) in sstable_files.iter().enumerate() {
            tracing::trace!(index = i, file = %file.url, "Discovered SSTable file");
        }

        debug!(
            "🔍 SST: Found {} SSTable files for collection {}",
            sstable_files.len(),
            collection_id
        );

        // Search each SSTable file with block-level pruning. Reuse the
        // SearchMode::Exact-aware prune_config from above so the
        // per-file scan also honors `force_exact` when the caller
        // asked for an exact search.
        // TD-SEARCH-2 S2: count this scan in-flight for the lifetime of the
        // per-file work — the adaptive morsel degree divides cores by it.
        let _scan_guard = ScanGuard::enter();
        let scan_start = std::time::Instant::now();

        // TD-SEARCH-2: inter-file parallel search. The degree is config/env-driven:
        //   search_parallel_files = 0 → 50% of CPU cores (wise default)
        //   search_parallel_files = 1 → sequential
        //   search_parallel_files = N → enables parallelism; this entry then
        //   drives EVERY live file concurrently via join_all (N does not bound
        //   the fan-out here — TD-SCANDEG-1)
        // Hot-path override: PROXIMADB_SEARCH_PARALLEL_FILES env takes precedence.
        let file_count = u16::try_from(sstable_files.len()).unwrap_or(u16::MAX);
        let parallel_degree = resolve_search_parallelism(self.config().search_parallel_files)
            .min(file_count)
            .max(1);

        let enable_parallel = parallel_degree > 1;

        if enable_parallel {
            tracing::info!(
                file_count = sstable_files.len(),
                parallel_degree,
                "TD-SEARCH-2: parallel inter-file scan"
            );

            // Build per-file futures (borrow &self — no 'static needed).
            let file_futures = sstable_files.iter().map(|discovered| {
                let sstable_path = discovered.url.as_str();
                let known_size = discovered.size_bytes;
                let filter_owned = filter_expression.cloned();
                let strict_security = ctx.search_params.strict_security_filter.as_ref();
                let strict_security_owned = strict_security.cloned();
                let directory_choice = directory_cells.get(sstable_path).cloned();
                let deferred = deferred.clone();
                // TD-PAXDIR-1 D7: concurrent scans polled in one task each
                // get their own wave unit (`io_trace::scope_concurrent_unit`).
                crate::observability::io_trace::scope_concurrent_unit(async move {
                    let result: Result<SegmentScanOutput, String> = async {
                        // PAX cascade
                        let pax_cascade: Option<Vec<VersionedCandidate>> =
                            if Self::should_try_pax_cascade(
                                sstable_path,
                                distance_metric,
                                prune_config,
                            ) {
                                Self::cascade_or_fallback(
                                    crate::storage::engines::sst::segment_format::scope_directory_cells(
                                        directory_choice,
                                        self.try_pax_cascade(
                                            sstable_path,
                                            query_vector,
                                            filter_expression,
                                            strict_security,
                                            fetch_k,
                                            distance_metric,
                                            collection_id,
                                            storage_url,
                                            snapshot_lsn,
                                            known_size,
                                            deferred.as_deref(),
                                            shortlist, &ctx.filter_context()),
                                    ),
                                    sstable_path,
                                )
                                .await
                                .map_err(|e| e.to_string())?
                            } else {
                                None
                            };

                        let search_result: Result<SegmentScanOutput> =
                            if let Some(records) = pax_cascade {
                                Ok(SegmentScanOutput::from_versioned(records))
                            } else if sstable_path.ends_with(".arrow") {
                                self.search_arrow_file(
                                    sstable_path,
                                    query_vector,
                                    filter_owned.clone(),
                                    strict_security_owned.clone(),
                                    fetch_k,
                                    distance_metric, &ctx.filter_context())
                                .await
                                .map(SegmentScanOutput::from_plain)
                            } else if sstable_path.ends_with(".pax") {
                                self.search_pax_file_exact(
                                    sstable_path,
                                    query_vector,
                                    filter_owned.clone(),
                                    strict_security_owned.clone(),
                                    fetch_k,
                                    distance_metric,
                                    snapshot_lsn,
                                    prune_config.force_exact, &ctx.filter_context())
                                .await
                            } else {
                                self.sstable_reader()
                                    .search_with_filter_and_pruning(
                                        crate::storage::engines::sst::readers::sst_query_engine::SstFileSearchRequest {
                                            file_path: sstable_path,
                                            query_vector,
                                            filter: filter_owned.clone(),
                                            strict_security_filter: strict_security_owned.clone(),
                                            k: fetch_k,
                                            distance_metric,
                                            collection: Some(&*ctx.collection),
                                            block_prune: prune_config,
                                        },
                                    )
                                    .await
                                    .map(SegmentScanOutput::from_plain)
                            };

                        search_result.map_err(|e| format!("{sstable_path}: {e}"))
                    }
                    .await;
                    (sstable_path, result)
                })
            });

            let results = join_all(file_futures).await;
            for (path, result) in results {
                match result {
                    Ok(file_output) => {
                        debug!(
                            file = path,
                            n = file_output.candidates.len(),
                            dead = file_output.dead_oid_count,
                            "SST parallel per-file result"
                        );
                        all_candidates.extend(file_output.candidates);
                        if let Some(versions) = file_output.versions {
                            global_versions.merge(versions);
                            unreported.retain(|url| url != path);
                        }
                        total_dead_oids =
                            total_dead_oids.saturating_add(file_output.dead_oid_count);
                    }
                    Err(e) => {
                        return Err(Self::unreadable_segment(path, &e));
                    }
                }
            }
        } else {
            // Sequential fallback (single file or flag explicitly off)
            for (file_idx, discovered) in sstable_files.iter().enumerate() {
                let sstable_path = discovered.url.as_str();
                let known_size = discovered.size_bytes;
                trace!(
                    "SST: Searching file [{}/{}]: {} (force_exact={})",
                    file_idx + 1,
                    sstable_files.len(),
                    sstable_path,
                    prune_config.force_exact
                );

                // PAX RaBitQ→SQ8 cascade (PAX Phase 2 read-side wiring): try it first
                // for `.pax` segments under a validated metric (Euclidean or Cosine).
                // The generic dispatch below handles every other case — `.arrow`, legacy
                // `.sst`, AND `.pax` under Dot/other metrics or any cascade miss
                // (not-PAX / no RaBitQ / error) — so this is additive and mixed-read-safe.
                let pax_cascade: Option<Vec<VersionedCandidate>> =
                    if Self::should_try_pax_cascade(sstable_path, distance_metric, prune_config) {
                        match Self::cascade_or_fallback(
                            crate::storage::engines::sst::segment_format::scope_directory_cells(
                                directory_cells.get(sstable_path).cloned(),
                                self.try_pax_cascade(
                                    sstable_path,
                                    query_vector,
                                    filter_expression,
                                    ctx.search_params.strict_security_filter.as_ref(),
                                    fetch_k,
                                    distance_metric,
                                    collection_id,
                                    storage_url,
                                    snapshot_lsn,
                                    known_size,
                                    deferred.as_deref(),
                                    shortlist,
                                    &ctx.filter_context(),
                                ),
                            ),
                            sstable_path,
                        )
                        .await?
                        {
                            Some(records) => {
                                debug!(
                                    file = %sstable_path,
                                    n = records.len(),
                                    "SST per-file result source=pax_cascade"
                                );
                                Some(records)
                            }
                            None => None,
                        }
                    } else {
                        None
                    };

                // Dispatch based on file format (Arrow vs ProximaBlocks); the PAX
                // cascade short-circuits above when it applies.
                let search_result: Result<SegmentScanOutput> = if let Some(records) = pax_cascade {
                    Ok(SegmentScanOutput::from_versioned(records))
                } else if sstable_path.ends_with(".arrow") {
                    // Use ArrowBlockReader for Arrow format files
                    self.search_arrow_file(
                        sstable_path,
                        query_vector,
                        filter_expression.cloned(),
                        ctx.search_params.strict_security_filter.clone(),
                        fetch_k,
                        distance_metric,
                        &ctx.filter_context(),
                    )
                    .await
                    .map(SegmentScanOutput::from_plain)
                } else if sstable_path.ends_with(".pax") {
                    // A `.pax` segment the RaBitQ cascade did not cover (non-L2/Cosine
                    // metric, non-RaBitQ quant, or a cascade miss/error). Exact
                    // materialize-and-rank via the mixed-format reader so `.pax` is
                    // searchable under every metric/quant — this is what makes the PAX
                    // write-default flip safe (otherwise the ProximaBlocks-only
                    // `sstable_reader` below would fail to decode a `.pax` file).
                    self.search_pax_file_exact(
                        sstable_path,
                        query_vector,
                        filter_expression.cloned(),
                        ctx.search_params.strict_security_filter.clone(),
                        fetch_k,
                        distance_metric,
                        snapshot_lsn,
                        prune_config.force_exact,
                        &ctx.filter_context(),
                    )
                    .await
                } else {
                    // Use SSTable reader for ProximaBlocks format
                    // Choose execution strategy based on flags (TD-041, TD-039, TD-031)
                    let use_parallel_morsels =
                        ctx.search_params.enable_parallel_morsels.unwrap_or(false);
                    let use_vectorized = ctx
                        .search_params
                        .enable_vectorized_execution
                        .unwrap_or(false);
                    let use_pipeline = ctx.search_params.enable_pipeline_execution.unwrap_or(false);

                    let req =
                        crate::storage::engines::sst::readers::sst_query_engine::SstFileSearchRequest {
                            file_path: sstable_path,
                            query_vector,
                            filter: filter_expression.cloned(),
                            strict_security_filter: ctx.search_params.strict_security_filter.clone(),
                            k: fetch_k,
                            distance_metric,
                            collection: Some(&*ctx.collection),
                            block_prune: prune_config,
                        };
                    let legacy = if use_pipeline {
                        trace!("SST: Using pipeline-based execution path (TD-031)");
                        self.sstable_reader()
                            .search_with_pipeline_execution(req)
                            .await
                    } else if use_parallel_morsels {
                        trace!("SST: Using parallel morsel execution path (TD-039)");
                        self.sstable_reader()
                            .search_with_filter_parallel_morsels(req, None)
                            .await
                    } else if use_vectorized {
                        trace!("SST: Using vectorized execution path (TD-041)");
                        self.sstable_reader()
                            .search_with_filter_vectorized(req)
                            .await
                    } else {
                        trace!("SST: Using scalar execution path");
                        self.sstable_reader()
                            .search_with_filter_and_pruning(req)
                            .await
                    };
                    legacy.map(SegmentScanOutput::from_plain)
                };

                match search_result {
                    Ok(file_output) => {
                        debug!(
                            file = %sstable_path,
                            n = file_output.candidates.len(),
                            dead = file_output.dead_oid_count,
                            "SST per-file result (post-dispatch)"
                        );
                        all_candidates.extend(file_output.candidates);
                        if let Some(versions) = file_output.versions {
                            global_versions.merge(versions);
                            unreported.retain(|url| url != sstable_path);
                        }
                        total_dead_oids =
                            total_dead_oids.saturating_add(file_output.dead_oid_count);
                    }
                    Err(e) => {
                        return Err(Self::unreadable_segment(sstable_path, &e));
                    }
                }
            } // end sequential fallback
        } // end if enable_parallel / else

        let scan_us = scan_start.elapsed().as_micros() as u64;
        let candidate_count_before_merge = all_candidates.len();
        tracing::info!(
            target: "sst_warm_phase",
            phase = "per_file_scan",
            elapsed_us = scan_us,
            file_count = sstable_files.len(),
            candidate_count = candidate_count_before_merge,
            "phase done"
        );

        let merge_start = std::time::Instant::now();
        let merge_cap = deferred::merge_capacity(deferred.as_deref(), fetch_k);
        let mut merged_candidates = select_top_versioned(all_candidates, merge_cap);
        // Merge timing excludes the deferred rehydrate: it is the winners'
        // I/O, not the merge (the deferred debug logs carry its own timings).
        let merge_us = merge_start.elapsed().as_micros() as u64;
        if let Some(deferred) = &deferred {
            merged_candidates = deferred
                .resolve_with_versions(self, merged_candidates, &directory_cells)
                .await
                .map_err(anyhow::Error::new)?;
        }

        // The segments that did not report every row are asked for newer copies of the hits.
        // Only a PAX segment has an id index.
        if live_segments > 1 {
            unreported.retain(|url| url.ends_with(".pax"));
            let failed = self
                .observe_newer_copies(
                    &unreported,
                    &merged_candidates,
                    deferred.as_deref(),
                    &directory_cells,
                    &mut global_versions,
                )
                .await;
            if let Some((path, error)) = failed.into_iter().next() {
                return Err(Self::unreadable_segment(&path, &error));
            }
        }

        // Cross-segment MVCC resolution + canonical dead-record filter
        // (TD-SST-1 / mandate 16a): observe every resolved candidate into the
        // cross-segment version index, drop older copies shadowed by a newer
        // live version or tombstone in any segment (including recovery-replayed
        // tombstone-only PAX segments), drop dead winners, and dedup by OID.
        let now_ns = proximadb_kernel::time::now_unix_ns();
        for (hit, key) in &merged_candidates {
            let version_key = key.unwrap_or_else(|| version_key_from_hit(hit));
            global_versions.observe(&hit.id, version_key);
        }
        let mut suppressed_any = false;
        let exhausted = merged_candidates.len() < fetch_k;
        let mut positions: HashMap<String, usize> = HashMap::with_capacity(merged_candidates.len());
        let mut all_candidates: Vec<OptimizedSearchRecord> =
            Vec::with_capacity(merged_candidates.len());
        for (hit, key) in merged_candidates {
            let version_key = key.unwrap_or_else(|| version_key_from_hit(&hit));
            if !global_versions.is_newest(&hit.id, &version_key) || hit.is_dead(now_ns) {
                suppressed_any = true;
                continue;
            }
            if let Some(&pos) = positions.get(&hit.id) {
                suppressed_any = true;
                if hit.score > all_candidates[pos].score {
                    all_candidates[pos] = hit;
                }
            } else {
                positions.insert(hit.id.clone(), all_candidates.len());
                all_candidates.push(hit);
            }
        }
        all_candidates.truncate(final_k);

        tracing::info!(
            target: "sst_warm_phase",
            phase = "topk_merge",
            elapsed_us = merge_us,
            candidate_count = candidate_count_before_merge,
            "phase done"
        );
        tracing::debug!(candidate_count = all_candidates.len(), "Before filtering");

        // Filter results based on include flags
        let filter_start = std::time::Instant::now();
        self.filter_search_results(&mut all_candidates, include_vectors, include_metadata);
        let filter_us = filter_start.elapsed().as_micros() as u64;
        tracing::info!(
            target: "sst_warm_phase",
            phase = "result_filter",
            elapsed_us = filter_us,
            "phase done"
        );
        tracing::debug!(filtered_count = all_candidates.len(), "After filtering");

        info!(
            "🏁 SST: Direct search completed - Collection: {}, Results: {}/{}",
            collection_id,
            all_candidates.len(),
            final_k
        );

        Ok(DirectSearchOutcome {
            results: all_candidates,
            suppressed_any,
            exhausted,
            dead_oid_count: total_dead_oids,
        })
    }

    /// TD-SEARCH-2 S2: the exact-vs-approximate routing decision, extracted
    /// from `search_vectors_unified` so the multi-core `_arc` entry reuses the
    /// identical logic (no behavior drift between the two entry points).
    async fn want_exact_search(
        &self,
        ctx: &StorageQueryContext,
        query_vector: &[f32],
        storage_url: &str,
    ) -> bool {
        use crate::core::search::SearchMode;
        match &ctx.search_params.search_mode {
            SearchMode::Approximate { .. } => false,
            SearchMode::Exact => true,
            SearchMode::Adaptive { threshold } => {
                let policy = ctx
                    .collection
                    .config
                    .as_ref()
                    .and_then(|c| c.index_policy.as_ref());
                let (byte_budget, pin_exact) = resolve_exact_budget(policy);
                if pin_exact {
                    // Owner pinned exact — always brute-force, any N.
                    true
                } else if !f32_tier_exact_route_eligible(&ctx.collection) {
                    // A tier the DEFAULT wrote is storage-only (exact
                    // compaction, retraining and point reads); it must not
                    // move a small collection's queries from the cascade to a
                    // whole-segment exact scan, nor may a later opt-out. Only
                    // an explicit request (or a RawF32 base) keeps the
                    // small-collection exact route below.
                    false
                } else {
                    let count = self.segment_vector_count(storage_url).await;
                    exact_scan_fits(count, query_vector.len(), byte_budget, *threshold)
                }
            }
        }
    }

    /// Emit one successful, physically attributable vector access. The
    /// requested mode remains separate from `actual_path`: Adaptive and
    /// Approximate may fall back to exact, and such ambiguous executions must
    /// never warm an ANN cost cell without an engagement proof.
    fn vector_cache_policy(&self) -> crate::observability::io_trace::VectorCachePolicy {
        crate::observability::io_trace::VectorCachePolicy::from_tiers(
            self.segment_invariants_cache.is_some(),
            self.survivor_cache.is_some(),
        )
    }

    fn record_completed_vector_access(
        ctx: &StorageQueryContext,
        storage_url: &str,
        dimensions: usize,
        top_k: usize,
        has_filter: bool,
        actual_path: crate::observability::io_trace::VectorAccessPath,
        cache_policy: crate::observability::io_trace::VectorCachePolicy,
    ) {
        use crate::core::search::SearchMode;
        use crate::observability::io_trace::{
            VectorAccessPath, VectorAccessTrace, VectorSearchIntent, VectorShortlistTrace,
            VectorStorageScope,
        };

        let requested_mode = match &ctx.search_params.search_mode {
            SearchMode::Exact => VectorSearchIntent::Exact,
            SearchMode::Approximate { .. } => VectorSearchIntent::Approximate,
            SearchMode::Adaptive { .. } => VectorSearchIntent::Adaptive,
        };
        // ADR-104 D4: the shortlist an approximate access ran with — its pool and where
        // that came from, and the probe's width — so a measured access says what it cost.
        // An exact scan keeps no shortlist, whatever the policy named, and reports none:
        // its cost cell must not split on a value it never used.
        let shortlist = (actual_path == VectorAccessPath::Ann).then(|| {
            let policy = shortlist_policy_for(ctx);
            VectorShortlistTrace {
                multiplier: policy.multiplier().map(std::num::NonZeroU32::get),
                source: policy.source_for(top_k).to_string(),
                coarse_nprobe: policy.coarse_nprobe().map(std::num::NonZeroU32::get),
            }
        });
        crate::observability::io_trace::record_vector_access(VectorAccessTrace {
            engine: "sst".to_string(),
            dimensions: dimensions as u64,
            top_k: top_k as u64,
            has_filter,
            requested_mode,
            actual_path,
            storage_scope: VectorStorageScope::from_storage_url(storage_url),
            cache_policy,
            shortlist,
        });
    }

    /// TD-SEARCH-2 S2 / TD-SHAPE-1 S5: whether to use the AXIS in-memory
    /// orchestration path (extracted; reused by `_arc`). `use_axis_indexes` is
    /// authoritative — a registered global AXIS manager does NOT force AXIS on
    /// co-designed collections (ADR-070).
    ///
    /// Declines AXIS orchestration whenever a strict ABAC row-security filter
    /// is active or the filter contains non-conjunctive (`Or`/`Not`) operators
    /// (matching `VectorOperationsService`), preventing AXIS from dropping
    /// `Or`/`Not`, ranking hidden rows, starving `top_k`, or emitting empty
    /// metadata.
    fn use_orchestrated_search(&self, ctx: &StorageQueryContext) -> bool {
        ctx.metadata.use_axis_indexes
            && self.axis_manager().is_some()
            && ctx.search_params.strict_security_filter.is_none()
            && ctx
                .search_params
                .filter_expression
                .as_ref()
                .is_none_or(crate::services::operations::vectors::filter_the_index_can_answer)
    }

    /// TD-SEARCH-2 S2: per-file scan with the full format dispatch (PAX
    /// cascade → Arrow → exact-PAX → ProximaBlocks reader with
    /// pipeline/morsel/vectorized/scalar). A `&self` helper so the multi-core
    /// `tokio::spawn` path can call it via a cloned `Arc<SstEngine>` (`&*arc`)
    /// — `tokio::spawn` needs `'static`, which a borrowing `&self` closure is not.
    #[cfg(test)] // TD-SCANDEG-1 #4: test-only; production uses search_vectors_unified
    #[allow(clippy::too_many_arguments)]
    async fn scan_single_file(
        &self,
        sstable_path: &str,
        collection: &proximadb_proto::proximadb_v1::Collection,
        query_vector: &[f32],
        filter_expression: Option<&FilterExpression>,
        strict_security_filter: Option<&FilterExpression>,
        k: usize,
        distance_metric: DistanceMetric,
        collection_id: &str,
        storage_url: &str,
        prune_config: &crate::core::search::BlockPruneConfig,
        use_pipeline: bool,
        use_parallel_morsels: bool,
        use_vectorized: bool,
        known_size: Option<u64>,
        deferred: Option<&deferred::DeferredRehydrate>,
        shortlist: ShortlistPolicy,
    ) -> Result<Vec<OptimizedSearchRecord>> {
        // TD-DELVEC-1 WI-4: capture the scan's snapshot LSN once per single-file
        // scan (the parallel/arc path's per-file entry) for merge-on-read filtering
        // in `search_pax_file_exact`. See `fallback_to_direct_search` for the
        // rationale; u64::MAX (see all deletes) when no freshness source is wired.
        #[cfg(feature = "cold-deletion-vectors")]
        let snapshot_lsn = match self.freshness_lsn_source_ref() {
            Some(src) => src.current_lsn(collection_id).await,
            None => u64::MAX,
        };
        #[cfg(not(feature = "cold-deletion-vectors"))]
        let snapshot_lsn: u64 = u64::MAX;

        // PAX RaBitQ→SQ8 cascade first for `.pax` under a validated metric.
        let pax_cascade: Option<Vec<VersionedCandidate>> =
            if Self::should_try_pax_cascade(sstable_path, distance_metric, prune_config) {
                Self::cascade_or_fallback(
                    self.try_pax_cascade(
                        sstable_path,
                        query_vector,
                        filter_expression,
                        strict_security_filter,
                        k,
                        distance_metric,
                        collection_id,
                        storage_url,
                        snapshot_lsn,
                        known_size,
                        deferred,
                        shortlist,
                        &crate::storage::traits::collection_filter_context(collection),
                    ),
                    sstable_path,
                )
                .await?
            } else {
                None
            };

        if let Some(records) = pax_cascade {
            return Ok(records.into_iter().map(|(r, _)| r).collect());
        }

        // Generic dispatch by extension / execution flag.
        if sstable_path.ends_with(".arrow") {
            self.search_arrow_file(
                sstable_path,
                query_vector,
                filter_expression.cloned(),
                strict_security_filter.cloned(),
                k,
                distance_metric,
                &crate::storage::traits::collection_filter_context(collection),
            )
            .await
        } else if sstable_path.ends_with(".pax") {
            self.search_pax_file_exact(
                sstable_path,
                query_vector,
                filter_expression.cloned(),
                strict_security_filter.cloned(),
                k,
                distance_metric,
                snapshot_lsn,
                prune_config.force_exact,
                &crate::storage::traits::collection_filter_context(collection),
            )
            .await
            .map(|out| out.candidates.into_iter().map(|(r, _)| r).collect())
        } else {
            let req =
                crate::storage::engines::sst::readers::sst_query_engine::SstFileSearchRequest {
                    file_path: sstable_path,
                    query_vector,
                    filter: filter_expression.cloned(),
                    strict_security_filter: strict_security_filter.cloned(),
                    k,
                    distance_metric,
                    collection: Some(collection),
                    block_prune: prune_config,
                };
            if use_pipeline {
                self.sstable_reader()
                    .search_with_pipeline_execution(req)
                    .await
            } else if use_parallel_morsels {
                self.sstable_reader()
                    .search_with_filter_parallel_morsels(req, None)
                    .await
            } else if use_vectorized {
                self.sstable_reader()
                    .search_with_filter_vectorized(req)
                    .await
            } else {
                self.sstable_reader()
                    .search_with_filter_and_pruning(req)
                    .await
            }
        }
    }

    /// Central exactness gate for the approximate PAX cascade. Both direct
    /// implementations call this helper so sequential and multi-core scans
    /// cannot drift on the correctness contract.
    fn should_try_pax_cascade(
        sstable_path: &str,
        distance_metric: DistanceMetric,
        prune_config: &crate::core::search::BlockPruneConfig,
    ) -> bool {
        !prune_config.force_exact
            && sstable_path.ends_with(".pax")
            && Self::is_pax_cascade_metric(distance_metric)
    }

    /// Metrics the PAX RaBitQ cascade ranks; every other metric scans exactly.
    pub(in crate::storage::engines::sst) fn is_pax_cascade_metric(
        distance_metric: DistanceMetric,
    ) -> bool {
        matches!(
            distance_metric,
            DistanceMetric::Euclidean | DistanceMetric::Cosine | DistanceMetric::DotProduct
        )
    }

    /// Whether a scan error is a condition of the data rather than of this
    /// read: the segment's RaBitQ codes were written by a rotation this build
    /// does not apply (TD-QTIER-2). No fallback ranks such a segment — the
    /// generic scan would rank it from another tier, or rebuild records the
    /// rebuild refuses — so every search mode returns it to the caller, with
    /// the re-ingest instruction, instead of falling back or dropping the
    /// segment. The whole chain is read, so context added on the way up does
    /// not hide the cause.
    fn scan_needs_reingest(error: &dyn std::fmt::Display) -> bool {
        proximadb_codec::functions::rotation::is_reingest_required(&format!("{error:#}"))
    }

    /// The cascade's answer for one segment: a re-ingest error goes back to the
    /// caller, any other error is logged and leaves the segment to the generic
    /// scan. One rule for every caller, so none can fall back on the one error it
    /// must return.
    async fn cascade_or_fallback<T>(
        cascade: impl std::future::Future<Output = anyhow::Result<Option<T>>> + Send,
        sstable_path: &str,
    ) -> anyhow::Result<Option<T>> {
        match cascade.await {
            Err(error) if Self::scan_needs_reingest(&error) => {
                // One message, not a context: the surfaces print an error
                // without its chain, and the instruction must reach the caller.
                Err(anyhow::anyhow!("segment {sstable_path}: {error:#}"))
            }
            Err(error) => {
                warn!(
                    file = %sstable_path,
                    error = %error,
                    "PAX cascade unavailable; falling back to generic scan"
                );
                Ok(None)
            }
            answered => answered,
        }
    }

    /// A listed segment that cannot be read fails the search, in every search
    /// mode: an answer without its rows would look complete, and be cached as if
    /// it were. [`Self::search_live_segments`] starts over when the segment is
    /// gone, which it learns from the note made here.
    fn unreadable_segment(sstable_path: &str, error: &dyn std::fmt::Display) -> anyhow::Error {
        if Self::scan_needs_reingest(error) {
            return anyhow::anyhow!("SST search cannot rank segment '{sstable_path}': {error:#}");
        }
        let _ = DISCOVERY_MEMO.try_with(|memo| {
            memo.unread
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(sstable_path.to_string())
        });
        anyhow::anyhow!("SST search cannot read segment '{sstable_path}': {error:#}")
    }

    /// The collection segment directory's per-segment choices for one query,
    /// keyed by segment URL (empty map = unused): the ADR-042 filtered plan
    /// for a filtered query, the TD-PAXDIR-1 D2 A0 cell choice otherwise.
    /// Segments whose choice does not keep them are not scanned.
    pub(crate) async fn directory_choices(
        &self,
        storage_url: &str,
        files: &[DiscoveredSstFile],
        query: &[f32],
        k: usize,
        distance_metric: DistanceMetric,
        filter_expression: Option<&FilterExpression>,
        force_exact: bool,
        shortlist: ShortlistPolicy,
    ) -> DirectoryChoices {
        match filter_expression {
            Some(filter) => {
                self.filtered_directory_choices(storage_url, files, filter)
                    .await
            }
            None => {
                self.centroid_directory_cells(
                    storage_url,
                    files,
                    query,
                    k,
                    distance_metric,
                    force_exact,
                    shortlist,
                )
                .await
            }
        }
    }

    /// ADR-042 / TD-PAXMETA-1: plan a FILTERED query on the collection segment
    /// directory's per-block prune statistics
    /// ([`reader::plan_filtered_segments`]). Unused (empty map) unless both
    /// directory read gates are on and the prune-stats kill switch
    /// (`PROXIMADB_PAX_READ_BLOCK_PRUNE_STATS_DISABLE`) is unset. Skipping a
    /// segment is sound on every scan route (cascade or exact): a segment
    /// with no block that can match contributes no row, exactly as an empty
    /// Stage-F allow-set or the exact path's per-record filter would.
    async fn filtered_directory_choices(
        &self,
        storage_url: &str,
        files: &[DiscoveredSstFile],
        filter: &FilterExpression,
    ) -> DirectoryChoices {
        use crate::storage::engines::sst::centroid_directory_reader as reader;
        if !(reader::centroid_directory_read_enabled()
            && reader::directory_decode_keys_read_enabled()
            && crate::storage::engines::sst::segment_format::block_prune_stats_read_enabled())
        {
            return Default::default();
        }
        let Some(dir) = self.loaded_centroid_directory(storage_url).await else {
            return Default::default();
        };
        let (choices, counts) = reader::plan_filtered_segments(
            &dir,
            files
                .iter()
                .map(|f| (f.url.as_str(), f.size_bytes, f.etag.as_deref())),
            filter,
        );
        crate::observability::io_trace::record_pax_directory_filter_prune(
            counts.segments_planned,
            counts.segments_pruned,
            counts.blocks_total,
            counts.blocks_pruned,
        );
        tracing::debug!(
            storage_url,
            segments_planned = counts.segments_planned,
            segments_pruned = counts.segments_pruned,
            blocks_total = counts.blocks_total,
            blocks_pruned = counts.blocks_pruned,
            "ADR-042: filtered query planned on the segment directory"
        );
        choices
    }

    /// The collection's centroid directory, when its storage can be opened and the
    /// directory read.
    async fn loaded_centroid_directory(
        &self,
        storage_url: &str,
    ) -> Option<std::sync::Arc<proximadb_storage_common::centroid_directory::PaxCentroidDirectory>>
    {
        use crate::storage::engines::sst::centroid_directory_reader as reader;
        let fs = self.filesystem().get_filesystem(storage_url).ok()?;
        reader::load_directory(fs.as_ref(), storage_url).await
    }

    /// TD-PAXDIR-1 D2: the collection centroid directory's per-segment A0
    /// cell choice for this query, keyed by segment URL (empty map = unused).
    ///
    /// Skipping a segment is only sound when every planned segment really
    /// runs the A0 coarse probe, so the directory is unused unless: the read
    /// gate is on; the query is unfiltered and not exact; its metric takes the
    /// PAX cascade (others scan exactly, and a skipped segment would lose
    /// rows); the coarse probe is enabled (its kill-switch means "scan every
    /// cell"); and no per-segment probe count is named — neither the operator's
    /// `PROXIMADB_PAX_READ_COARSE_NPROBE` nor one the query or its collection carries
    /// (ADR-104 D4).
    pub(crate) async fn centroid_directory_cells(
        &self,
        storage_url: &str,
        files: &[DiscoveredSstFile],
        query: &[f32],
        k: usize,
        distance_metric: DistanceMetric,
        filtered_or_exact: bool,
        shortlist: ShortlistPolicy,
    ) -> DirectoryChoices {
        use crate::storage::engines::sst::centroid_directory_reader as reader;
        if filtered_or_exact
            || !Self::is_pax_cascade_metric(distance_metric)
            || !reader::centroid_directory_read_enabled()
            || !crate::storage::engines::sst::segment_format::coarse_probe_enabled()
            || std::env::var_os("PROXIMADB_PAX_READ_COARSE_NPROBE").is_some()
            // ADR-104 D4: a count the query names is a per-segment probe count too.
            || shortlist.coarse_nprobe().is_some()
        {
            return Default::default();
        }
        let Some(dir) = self.loaded_centroid_directory(storage_url).await else {
            return Default::default();
        };
        reader::plan_segments(
            &dir,
            files
                .iter()
                .map(|f| (f.url.as_str(), f.size_bytes, f.etag.as_deref())),
            query,
            k,
            shortlist,
        )
        .unwrap_or_default()
    }

    /// TD-SEARCH-2 S2: multi-core direct search. Same semantics as
    /// `fallback_to_direct_search` but each per-file scan runs on its own tokio
    /// worker via `tokio::spawn`, gated by a per-query `Semaphore(degree)`, so a
    /// single query uses `degree` cores for the CPU-bound per-file work. Arc
    /// receiver: each task clones `Arc<SstEngine>` + owned inputs and calls
    /// `scan_single_file` via `&*arc`. Recall-neutral (independent per-file
    /// scans + order-independent `BoundedPriorityQueue` merge). `degree == 1` /
    /// single file stays sequential (no spawn overhead).
    #[cfg(test)] // TD-SCANDEG-1 #4: test-only; production uses search_vectors_unified
    pub async fn fallback_to_direct_search_arc(
        self: std::sync::Arc<Self>,
        ctx: &StorageQueryContext,
        collection_id: &str,
        storage_url: &str,
        query_vector: &[f32],
        k: usize,
        distance_metric: DistanceMetric,
        filter_expression: Option<&FilterExpression>,
        include_vectors: bool,
        include_metadata: bool,
    ) -> Result<Vec<OptimizedSearchRecord>> {
        // O1: resolve OIDs and rehydrate after the merge. A winner that
        // cannot be resolved re-runs the search on the per-segment path (the
        // second pass takes no deferred table), so a deferred placeholder
        // never reaches the caller.
        let mut deferred = deferred::maybe_new(
            collection_id,
            k,
            &ctx.collection,
            query_vector,
            distance_metric,
        );
        loop {
            let retryable = deferred.is_some();
            // Boxed: the scan future is large and this loop may run it twice.
            let attempt = Box::pin(std::sync::Arc::clone(&self).direct_search_arc_with(
                ctx,
                collection_id,
                storage_url,
                query_vector,
                k,
                distance_metric,
                filter_expression,
                include_vectors,
                include_metadata,
                deferred.take(),
            ))
            .await;
            if let Err(e) = &attempt
                && deferred::retry_due(retryable, e)
            {
                deferred::note_retry(collection_id, e);
                continue;
            }
            return attempt;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg(test)] // TD-SCANDEG-1 #4: test-only; production uses search_vectors_unified
    async fn direct_search_arc_with(
        self: std::sync::Arc<Self>,
        ctx: &StorageQueryContext,
        collection_id: &str,
        storage_url: &str,
        query_vector: &[f32],
        k: usize,
        distance_metric: DistanceMetric,
        filter_expression: Option<&FilterExpression>,
        include_vectors: bool,
        include_metadata: bool,
        deferred: Option<std::sync::Arc<deferred::DeferredRehydrate>>,
    ) -> Result<Vec<OptimizedSearchRecord>> {
        let shortlist = shortlist_policy_for(ctx);
        use crate::storage::engines::sst::segment_format::scope_directory_cells;
        // --- discover (mirrors fallback_to_direct_search) ---
        let search_mode = &ctx.search_params.search_mode;
        let prune_config_owned;
        let prune_config: &crate::core::search::BlockPruneConfig =
            if matches!(search_mode, crate::core::search::SearchMode::Exact)
                && !ctx.search_params.block_prune.force_exact
            {
                prune_config_owned = crate::core::search::BlockPruneConfig {
                    force_exact: true,
                    ..ctx.search_params.block_prune.clone()
                };
                &prune_config_owned
            } else {
                &ctx.search_params.block_prune
            };
        let mut sstable_files = self
            .discover_sstable_files_with_centroid_pruning(
                storage_url,
                query_vector,
                distance_metric,
                search_mode,
                prune_config,
            )
            .await?;
        // TD-PAXDIR-1 D2: segments the collection centroid directory plans
        // carry their selected A0 cells; those that own none are skipped.
        // ADR-042: a filtered query plans on the directory's prune stats.
        let effective_filter =
            filter_expression.or(ctx.search_params.strict_security_filter.as_ref());
        let directory_cells = self
            .directory_choices(
                storage_url,
                &sstable_files,
                query_vector,
                k,
                distance_metric,
                effective_filter,
                prune_config.force_exact,
                shortlist_policy_for(ctx),
            )
            .await;
        sstable_files.retain(|f| {
            directory_cells
                .get(&f.url)
                .is_none_or(|c| c.keeps_segment())
        });

        let file_count = u16::try_from(sstable_files.len()).unwrap_or(u16::MAX);
        let degree = resolve_arc_search_parallelism(self.config().search_parallel_files)
            .min(file_count)
            .max(1);

        let use_pipeline = ctx.search_params.enable_pipeline_execution.unwrap_or(false);
        let use_parallel_morsels = ctx.search_params.enable_parallel_morsels.unwrap_or(false);
        let use_vectorized = ctx
            .search_params
            .enable_vectorized_execution
            .unwrap_or(false);

        // One clone per query; Arc::clone per task.
        let query_arc: std::sync::Arc<[f32]> = std::sync::Arc::from(query_vector);
        let collection = std::sync::Arc::clone(&ctx.collection);
        let filter_owned = filter_expression.cloned();
        let strict_security_owned = ctx.search_params.strict_security_filter.clone();
        // `tokio::task_local!` does not propagate through the per-file spawns.
        // Capture once and rebind in each child so physical I/O and ANN proof
        // counters remain part of this query's measured cost.
        let trace_handle = crate::observability::io_trace::current_handle();

        let mut all_candidates = Vec::new();

        if degree > 1 {
            tracing::info!(
                file_count = sstable_files.len(),
                parallel_degree = degree,
                "TD-SEARCH-2 S2: multi-core (tokio::spawn) inter-file scan"
            );
            // Cap in-flight scans at `degree` so file_count >> cores does not
            // oversubscribe; the runtime worker pool backpressures cross-query.
            let sem = std::sync::Arc::new(tokio::sync::Semaphore::new(degree as usize));
            let mut handles: Vec<(
                String,
                tokio::task::JoinHandle<Result<Vec<OptimizedSearchRecord>>>,
            )> = Vec::with_capacity(sstable_files.len());
            for discovered in sstable_files {
                let DiscoveredSstFile {
                    url: path,
                    size_bytes: known_size,
                    ..
                } = discovered;
                // Gate concurrency: await a permit before spawning (bound at degree).
                let permit = std::sync::Arc::clone(&sem).acquire_owned().await?;
                let engine = std::sync::Arc::clone(&self);
                let collection = std::sync::Arc::clone(&collection);
                let query = std::sync::Arc::clone(&query_arc);
                let filter = filter_owned.clone();
                let strict_security = strict_security_owned.clone();
                let cid = collection_id.to_string();
                let url = storage_url.to_string();
                let prune = prune_config.clone();
                let bodies = super::query_body::QueryBodies::current();
                let trace = trace_handle.clone();
                let scan_path = path.clone();
                let cells = directory_cells.get(&path).cloned();
                let deferred = deferred.clone();
                handles.push((
                    path,
                    tokio::spawn(async move {
                        let _permit = permit; // released on task drop
                        // TD-CACHEC-1: task-locals do not cross `tokio::spawn`,
                        // and this scan's PAX cascade performs the survivor-cache
                        // reads — re-bind the collection scope INSIDE the child
                        // (same pattern as the io_trace handle below) so every
                        // per-file lookup on this Arc/coordinator route is
                        // attributed to this scan's collection. The production
                        // entry joins per-file futures in-task and inherits the
                        // outer scope; only THIS spawned route needs the re-bind.
                        crate::storage::engines::sst::survivor_range_cache::with_read_collection(
                            &cid,
                            async {
                                // `engine` is `Arc<SstEngine>`; method-call auto-derefs to `&self`.
                                let scan = engine.scan_single_file(
                                    &scan_path,
                                    &collection,
                                    &query[..],
                                    filter.as_ref(),
                                    strict_security.as_ref(),
                                    k,
                                    distance_metric,
                                    &cid,
                                    &url,
                                    &prune,
                                    use_pipeline,
                                    use_parallel_morsels,
                                    use_vectorized,
                                    known_size,
                                    deferred.as_deref(),
                                    shortlist,
                                );
                                let scan = bodies.scope(scope_directory_cells(cells, scan));
                                if let Some(trace) = trace {
                                    crate::observability::io_trace::scope_with_handle(trace, scan)
                                        .await
                                } else {
                                    scan.await
                                }
                            },
                        )
                        .await
                    }),
                ));
            }
            // A segment that cannot be read fails the search, and so does a panic.
            for (path, h) in handles {
                match h.await {
                    Ok(Ok(recs)) => all_candidates.extend(recs),
                    Ok(Err(e)) => {
                        return Err(Self::unreadable_segment(&path, &e));
                    }
                    Err(join_err) => {
                        return Err(anyhow::anyhow!(
                            "SST S2: per-file scan task panicked: {join_err}"
                        ));
                    }
                }
            }
        } else {
            // degree == 1 / single file: sequential, no spawn overhead.
            // TD-CACHEC-1: the Arc/coordinator entry has no outer collection
            // scope (only the spawn site re-binds), so the in-parent scans of
            // THIS branch need the scope too — a single-file host or
            // single-core degree must attribute the same as the spawned path.
            // One scope around the loop: every file here shares the search's
            // collection id (mirrors the spawned branch's single re-bind).
            crate::storage::engines::sst::survivor_range_cache::with_read_collection(
                collection_id,
                async {
                    for discovered in &sstable_files {
                        let scan = self.scan_single_file(
                            &discovered.url,
                            &collection,
                            &query_arc[..],
                            filter_owned.as_ref(),
                            strict_security_owned.as_ref(),
                            k,
                            distance_metric,
                            collection_id,
                            storage_url,
                            prune_config,
                            use_pipeline,
                            use_parallel_morsels,
                            use_vectorized,
                            discovered.size_bytes,
                            deferred.as_deref(),
                            shortlist,
                        );
                        let cells = directory_cells.get(&discovered.url).cloned();
                        match scope_directory_cells(cells, scan).await {
                            Ok(recs) => all_candidates.extend(recs),
                            Err(e) => return Err(Self::unreadable_segment(&discovered.url, &e)),
                        }
                    }
                    anyhow::Ok(())
                },
            )
            .await?;
        }

        // --- merge + finalize (mirrors fallback_to_direct_search) ---
        let mut priority_queue =
            BoundedPriorityQueue::new(deferred::merge_capacity(deferred.as_deref(), k));
        for candidate in all_candidates {
            priority_queue.try_insert(candidate);
        }
        let mut all_candidates = priority_queue.into_sorted_vec();
        if let Some(deferred) = &deferred {
            all_candidates = deferred
                .resolve(&self, all_candidates, &directory_cells)
                .await
                .map_err(anyhow::Error::new)?;
        }
        self.filter_search_results(&mut all_candidates, include_vectors, include_metadata);
        Ok(all_candidates)
    }

    /// TD-SEARCH-2 S2: Arc-receiver entry — NOT the production entry: it is
    /// reached only through `SearchCoordinator` (test-constructed) and tests;
    /// production goes through `search_vectors_unified` (TD-SCANDEG-1). Same routing as
    /// `search_vectors_unified` (reuses `want_exact_search` +
    /// `use_orchestrated_search`), but the direct-search branch dispatches to
    /// the multi-core `fallback_to_direct_search_arc`. Exact + orchestrated
    /// branches delegate to the existing `&self` methods (no spawn needed:
    /// exact is a single segment; orchestrated is in-memory AXIS).
    #[cfg(test)] // TD-SCANDEG-1 #4: test-only; production uses search_vectors_unified
    pub async fn search_vectors_unified_arc(
        self: std::sync::Arc<Self>,
        ctx: &StorageQueryContext,
    ) -> Result<Vec<OptimizedSearchRecord>> {
        scope_discovery_memo(self.search_vectors_unified_arc_inner(ctx)).await
    }

    #[cfg(test)] // TD-SCANDEG-1 #4: test-only; production uses search_vectors_unified
    async fn search_vectors_unified_arc_inner(
        self: std::sync::Arc<Self>,
        ctx: &StorageQueryContext,
    ) -> Result<Vec<OptimizedSearchRecord>> {
        let _compute_guard = ComputeMsGuard::new("sst");
        let _in_flight_guard = InFlightSearchGuard::acquire(); // S2b: adaptive degree

        if let Some(orch) = self.orchestrator() {
            (**orch).pattern_tracker().track_access_async(
                format!("{}::sst::metadata", ctx.collection_id()),
                crate::storage::cache::orchestrator::CacheType::Metadata,
            );
        }

        let collection_id = ctx.collection_id();
        let storage_url = ctx
            .collection_storage_path()
            .ok_or_else(|| SstError::InvalidArgument("No storage URL in context".into()))?;
        let query_vector = ctx
            .query_vector()
            .ok_or_else(|| SstError::InvalidArgument("No query vector in context".into()))?;
        let k = ctx.top_k();
        let distance_metric = ctx.distance_metric();
        let filter_expression = ctx.search_params.filter_expression.as_ref();
        let cache_policy = self.vector_cache_policy();

        if self
            .want_exact_search(ctx, query_vector, &storage_url)
            .await
        {
            let result = self
                .execute_exact_segment_scan(
                    ctx,
                    collection_id,
                    &storage_url,
                    query_vector,
                    k,
                    distance_metric,
                    filter_expression,
                )
                .await;
            if result.is_ok() {
                Self::record_completed_vector_access(
                    ctx,
                    &storage_url,
                    query_vector.len(),
                    k,
                    filter_expression.is_some(),
                    crate::observability::io_trace::VectorAccessPath::Exact,
                    cache_policy,
                );
            }
            return result;
        }

        let ann_proofs_before = crate::observability::io_trace::vector_ann_proof_count();

        let mut axis_coverage = None;
        if self.use_orchestrated_search(ctx) {
            axis_coverage = self
                .ensure_axis_index_from_sst(collection_id, &storage_url)
                .await?;
        }
        let result = if let Some(axis_coverage) = axis_coverage {
            self.execute_orchestrated_search(
                ctx,
                collection_id,
                &storage_url,
                query_vector,
                k,
                distance_metric,
                filter_expression,
                axis_coverage,
            )
            .await
        } else {
            // Multi-core direct search (S2).
            self.fallback_to_direct_search_arc(
                ctx,
                collection_id,
                &storage_url,
                query_vector,
                k,
                distance_metric,
                filter_expression,
                true,
                true,
            )
            .await
        };
        if result.is_ok()
            && crate::observability::io_trace::vector_ann_proof_count() > ann_proofs_before
        {
            Self::record_completed_vector_access(
                ctx,
                &storage_url,
                query_vector.len(),
                k,
                filter_expression.is_some(),
                crate::observability::io_trace::VectorAccessPath::Ann,
                cache_policy,
            );
        }
        result
    }

    /// Discover SSTable files with optional centroid-based pruning (LanceDB-inspired IVF optimization)
    ///
    /// When `search_mode` is Approximate, this method:
    /// 1. Loads headers from all SST files to get centroids
    /// 2. Computes distance from query to each centroid
    /// 3. Returns only the top nprobe files (closest centroids to query)
    /// 4. This can skip 80-90% of files for large datasets
    async fn discover_sstable_files_with_centroid_pruning(
        &self,
        storage_url: &str,
        query_vector: &[f32],
        distance_metric: proximadb_distance_kernel::DistanceMetric,
        search_mode: &crate::core::search::SearchMode,
        prune_config: &crate::core::search::BlockPruneConfig, // [AGENT_FIX] New parameter
    ) -> Result<Vec<DiscoveredSstFile>> {
        use crate::core::search::SearchMode;

        // First get all files
        let all_files = self.discover_sstable_files(storage_url).await?;

        // [AGENT_FIX] Use the configured min_keep value instead of a hardcoded number.
        let min_keep = prune_config.min_keep.max(1);

        // OPTIMIZATION: Skip file-level pruning for small datasets where overhead exceeds benefit.
        // Loading centroids from each file header and computing distances has significant I/O
        // and CPU overhead. Only worth it when we have many files to prune.
        use crate::storage::engines::core::constants::pruning;
        if all_files.len() < pruning::MIN_FILES_FOR_PRUNING {
            tracing::debug!(
                "SST file pruning skipped: {} files < {} threshold (overhead would exceed benefit)",
                all_files.len(),
                pruning::MIN_FILES_FOR_PRUNING
            );
            return Ok(all_files);
        }

        // For exact mode or small datasets (<= min_keep), search all files
        if matches!(search_mode, SearchMode::Exact) || all_files.len() <= min_keep {
            if !matches!(search_mode, SearchMode::Exact) {
                tracing::warn!(
                    "Fewer than or equal to `min_keep` ({}) SST files, forcing exact search.",
                    min_keep
                );
            }
            return Ok(all_files);
        }

        // Only Approximate and large-dataset Adaptive searches should use centroid pruning.
        if !matches!(
            search_mode,
            SearchMode::Approximate { .. } | SearchMode::Adaptive { .. }
        ) {
            tracing::warn!(
                "Search mode is neither 'Approximate' nor 'Adaptive', forcing exact search by returning all files."
            );
            return Ok(all_files);
        }

        if let SearchMode::Adaptive { threshold } = search_mode {
            let estimated_dataset_size = all_files.len() * 1000;
            if estimated_dataset_size < *threshold {
                tracing::debug!(
                    "Adaptive SST pruning skipped: estimated dataset size {} < threshold {}",
                    estimated_dataset_size,
                    threshold
                );
                return Ok(all_files);
            }
        }

        // Calculate effective nprobe based on search mode and number of files
        let nprobe = search_mode.effective_nprobe(all_files.len(), all_files.len() * 1000); // Estimate 1000 vectors per file

        // If nprobe >= number of files, search all
        if nprobe >= all_files.len() {
            return Ok(all_files);
        }

        // The prune REQUIRES complete ranking input, and the refuse decision
        // is decidable from URL suffixes alone for two file families: a
        // `.pax` segment can never resolve a header centroid (the suffix
        // fast path returns Ok(None) by design), and a `.arrow` segment
        // fails the SST1 magic check. Deciding BEFORE the loop (#2439
        // review F2) keeps a mixed collection from paying two ranged reads
        // per legacy `.sst` file per query for a ranking the guard below
        // would then discard.
        if all_files
            .iter()
            .any(|f| f.url.ends_with(".pax") || f.url.ends_with(".arrow"))
        {
            tracing::debug!(
                "SST centroid prune skipped: collection contains PAX/Arrow segments that \
                 cannot resolve a header centroid; searching all files. PAX probe selection \
                 is the Region-A0 directory's job."
            );
            return Ok(all_files);
        }

        // Load headers and compute centroid distances. `resolved` counts the
        // files that produced a REAL, dimension-matched distance — a file
        // that yields no usable centroid (dimension mismatch, absent
        // centroid, read error) is NOT rankable, and ranking it at any
        // sentinel value sorts it as closest-possible. A file set that is
        // not fully resolved therefore cannot be ranked: the pre-fix code
        // pushed 0.0 for such files, so a mixed collection put every
        // unresolved file AHEAD of every genuinely ranked one, evicting the
        // best-ranked legacy files — and an all-PAX collection tied at 0.0,
        // keeping an input-order subset unrelated to the query (recorded,
        // until TD-ANNPRUNE-1, as a justified prune). PAX probe selection
        // belongs to the trained Region-A0 centroid directory
        // (`centroid_directory_nprobe_for`), which runs downstream of
        // discovery; this legacy header-centroid prune must not pretend to
        // substitute for it.
        let mut file_distances: Vec<(String, f32)> = Vec::new();
        let mut resolved = 0usize;

        for file_path in &all_files {
            match self.load_sst_header_centroid(&file_path.url).await {
                Ok(Some((centroid, _max_distance_to_centroid))) => {
                    if centroid.len() == query_vector.len() {
                        // Compute distance from query to file centroid
                        let distance = self.compute_centroid_distance(
                            query_vector,
                            &centroid,
                            distance_metric,
                        );
                        file_distances.push((file_path.url.clone(), distance));
                        resolved += 1;
                    }
                    // Dimension mismatch: unrankable — leave it out and let
                    // the completeness guard refuse the prune.
                }
                Ok(None) => {
                    // No centroid: unrankable — same.
                }
                Err(e) => {
                    tracing::warn!("Failed to load centroid from {}: {}", file_path.url, e);
                    // Unrankable — same.
                }
            }
        }

        // A SINGLE unresolved file always refuses the prune (resolved counts
        // strictly below the file count); the mixed collection is where the
        // pre-fix 0.0 eviction was sharpest, but the guard owes nothing to
        // that asymmetry — a partial ranking is not a weaker prune, it is an
        // arbitrary one (TD-ANNPRUNE-1). Reaching the sort therefore
        // guarantees every entry in `file_distances` is a real, ranked
        // distance.
        if resolved < all_files.len() {
            tracing::debug!(
                "SST centroid prune skipped: {}/{} files resolved a real centroid distance; \
                 searching all files. PAX probe selection is the Region-A0 directory's job.",
                resolved,
                all_files.len()
            );
            return Ok(all_files);
        }

        // Sort by distance (ascending - closest first for similarity search)
        file_distances.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

        // Return top nprobe files (carrying the list-time sizes through).
        let selected_urls: std::collections::HashSet<&str> = file_distances
            .iter()
            .take(nprobe)
            .map(|(path, _)| path.as_str())
            .collect();
        let selected_files: Vec<DiscoveredSstFile> = all_files
            .iter()
            .filter(|f| selected_urls.contains(f.url.as_str()))
            .cloned()
            .collect();

        if selected_files.len() < all_files.len() {
            crate::observability::io_trace::record_vector_ann_proof();
        }

        debug!(
            "🎯 SST Centroid pruning: selected {}/{} files (nprobe={})",
            selected_files.len(),
            all_files.len(),
            nprobe
        );

        Ok(selected_files)
    }

    /// Load centroid from SST header for partition-aware search
    async fn load_sst_header_centroid(&self, file_path: &str) -> Result<Option<(Vec<f32>, f32)>> {
        use crate::storage::engines::sst::SstableHeader;

        // Discovery already classifies current PAX segments by their durable
        // `.pax` suffix. PAX has its partitioning model in Region A0, not in a
        // legacy SST1 header centroid, so probing its first 8 bytes can only
        // return `None`. Avoid one paid ranged GET per PAX segment per query.
        // Unknown and legacy paths still take the magic-sniff path below,
        // preserving mixed-format reads.
        if file_path.ends_with(".pax") {
            return Ok(None);
        }

        let fs = self.filesystem().get_filesystem(file_path)?;

        // Read just the first part of the file to get header
        // Format: SST1 (4 bytes) + header_len (4 bytes) + header data
        let header_prefix = fs.read_range_resident(file_path, 0, 8).await?;

        // A truncated or empty non-PAX segment (a crash-created 0-7 byte
        // .sst/.arrow) returns a short read on a local backend — indexing
        // into it panicked the query task (#2439 review F1; the sibling
        // legacy_sst_entry_count guards the same way). Treat it as
        // unresolved: the caller's completeness guard refuses the prune.
        if header_prefix.len() < 8 {
            tracing::debug!(
                segment = %file_path,
                prefix_bytes = header_prefix.len(),
                "segment too short for an SST1 header prefix; treating as unresolved"
            );
            return Ok(None);
        }

        // Verify magic — a coalesced segment (PXH1, ADR-065) has no legacy SST1
        // centroid; return None cleanly (no error) so partition-aware search skips it.
        if &header_prefix[0..4] != b"SST1" {
            return Ok(None);
        }

        let header_len = u32::from_le_bytes([
            header_prefix[4],
            header_prefix[5],
            header_prefix[6],
            header_prefix[7],
        ]) as usize;

        // Read header data
        let header_data = fs
            .read_range_resident(file_path, 8, header_len as u64)
            .await?;

        // Deserialize header
        let header: SstableHeader = bincode::deserialize(&header_data)
            .map_err(|e| anyhow::anyhow!("Failed to deserialize SST header: {}", e))?;

        // Return centroid and max_distance if available
        if let Some(centroid) = header.centroid {
            let max_dist = header.max_distance_to_centroid.unwrap_or(f32::MAX);
            Ok(Some((centroid, max_dist)))
        } else {
            Ok(None)
        }
    }

    /// Compute distance from query to centroid
    fn compute_centroid_distance(
        &self,
        query: &[f32],
        centroid: &[f32],
        metric: proximadb_distance_kernel::DistanceMetric,
    ) -> f32 {
        use proximadb_distance_kernel::DistanceMetric;

        match metric {
            DistanceMetric::Euclidean => {
                let mut sum = 0.0f32;
                for (q_val, c_val) in query.iter().zip(centroid.iter()) {
                    let diff = q_val - c_val;
                    sum += diff * diff;
                }
                sum.sqrt()
            }
            DistanceMetric::Cosine | DistanceMetric::DotProduct => {
                // For cosine/IP, we want to maximize similarity
                // Return 1 - cosine_similarity as "distance"
                let mut dot = 0.0f32;
                let mut norm_q = 0.0f32;
                let mut norm_c = 0.0f32;
                for (q_val, c_val) in query.iter().zip(centroid.iter()) {
                    dot += q_val * c_val;
                    norm_q += q_val * q_val;
                    norm_c += c_val * c_val;
                }
                let denom = (norm_q * norm_c).sqrt();
                if denom > 0.0 {
                    1.0 - (dot / denom)
                } else {
                    1.0
                }
            }
            _ => {
                // Default to Euclidean for other metrics
                let mut sum = 0.0f32;
                for (q_val, c_val) in query.iter().zip(centroid.iter()) {
                    let diff = q_val - c_val;
                    sum += diff * diff;
                }
                sum.sqrt()
            }
        }
    }

    /// Discover SSTable files for a collection.
    ///
    /// `pub(crate)` so the flush path can reuse it for the L0 compaction
    /// trigger (TD-114) without duplicating segment discovery.
    pub(crate) async fn discover_sstable_files(
        &self,
        storage_url: &str,
    ) -> Result<Vec<DiscoveredSstFile>> {
        // TD-PAXDIR-1 D7: within one search, reuse its first listing, whole. A
        // segment retired since then is still listed: its replacement is not in
        // this listing, so without it its rows would be missing.
        let cache_key = self
            .filesystem()
            .directory_cache_identity(storage_url)
            .ok()
            .flatten();
        let memo_key = cache_key.clone();
        if let Some(memo_key) = &memo_key
            && let Ok(Some(files)) = DISCOVERY_MEMO.try_with(|memo| {
                memo.listings
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get(memo_key)
                    .cloned()
            })
        {
            return Ok(files);
        }
        // TD-PAXDIR-2 (L1): a live cross-query listing avoids the LIST entirely.
        // One that names a segment retired since is not used: it may lack the
        // replacement. A new LIST has it, and leaves the retired segment out.
        let (generation_at_read, cached_files) = {
            let cache = segment_listing_cache();
            let mut guard = cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // Prune expired entries opportunistically (bounded memory).
            if guard.entries.len() > MAX_CACHED_SEGMENT_LISTINGS {
                let ttl = segment_listing_cache_ttl();
                guard
                    .entries
                    .retain(|_, (at, _)| ttl.is_some_and(|t| at.elapsed() < t));
            }
            let generation = guard.generation;
            let files = cache_key
                .as_ref()
                .and_then(|key| guard.entries.get(key))
                .filter(|(at, _)| segment_listing_cache_ttl().is_some_and(|t| at.elapsed() < t))
                .map(|(_, f)| f.clone());
            (generation, files)
        };
        let cached_files = cached_files.filter(|files| {
            let pending = crate::storage::engines::sst::retirement_ledger::pending_paths();
            !files.iter().any(|file| pending.contains(&file.url))
        });
        let files = if let Some(files) = cached_files {
            files
        } else {
            let listed_at = std::time::Instant::now();
            let files = self.discover_sstable_files_listed(storage_url).await?;
            cache_segment_listing(cache_key, generation_at_read, listed_at, &files);
            files
        };
        if let Some(memo_key) = memo_key {
            let _ = DISCOVERY_MEMO.try_with(|memo| {
                memo.listings
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(memo_key, files.clone())
            });
        }
        Ok(files)
    }

    /// One LIST of the collection data directory (see
    /// [`Self::discover_sstable_files`]).
    async fn discover_sstable_files_listed(
        &self,
        storage_url: &str,
    ) -> Result<Vec<DiscoveredSstFile>> {
        tracing::debug!(
            "[SST] discover_sstable_files called with storage_url: {}",
            storage_url
        );

        let mut files = Vec::new();

        // storage_url is already the correct data directory path from collection_storage_path()
        // No need to parse and reconstruct - use it directly
        let data_url = storage_url;

        // List files in the collection directory
        let fs = self.filesystem().get_filesystem(data_url)?;
        tracing::debug!("[SST] Got filesystem for data_url: {}", data_url);

        // Handle case where directory doesn't exist yet (e.g., before first flush)
        let entries = match fs.list(data_url).await {
            Ok(entries) => {
                tracing::debug!("[SST] Found {} entries in {}", entries.len(), data_url);
                entries
            }
            Err(e) if e.to_string().contains("No such file or directory") => {
                tracing::warn!("[SST] Directory doesn't exist yet: {}", data_url);
                return Ok(files);
            }
            Err(e) => {
                tracing::error!("[SST] Failed to list directory {}: {:?}", data_url, e);
                return Err(anyhow::anyhow!(
                    "Failed to list directory {}: {}",
                    data_url,
                    e
                ));
            }
        };

        files.extend(Self::live_segments_of_listing(fs.as_ref(), data_url, entries).await);

        tracing::debug!(
            "[SST] Discovered {} .sst files in {}",
            files.len(),
            data_url
        );
        Ok(files)
    }

    /// Take over a listing of `data_url` another step already fetched: record
    /// what discovery records from one, and cache its live segments.
    /// `generation_at_read` is [`segment_listing_generation`] from before that
    /// LIST, so a publish that raced it keeps the listing out of the cache.
    pub(crate) async fn adopt_segment_listing(
        &self,
        fs: &dyn crate::storage::persistence::filesystem::FileSystem,
        data_url: &str,
        listing: super::centroid_directory_publisher::DirectoryListing,
        generation_at_read: u64,
    ) -> Vec<DiscoveredSstFile> {
        let files = Self::live_segments_of_listing(fs, data_url, listing.entries).await;
        let cache_key = self
            .filesystem()
            .directory_cache_identity(data_url)
            .ok()
            .flatten();
        cache_segment_listing(cache_key, generation_at_read, listing.listed_at, &files);
        files
    }

    /// The live segments in one listing of `data_url`, after recording its
    /// retirement sidecar and its newest centroid directory.
    async fn live_segments_of_listing(
        fs: &dyn crate::storage::persistence::filesystem::FileSystem,
        data_url: &str,
        entries: Vec<proximadb_storage_filesystem_types::DirEntry>,
    ) -> Vec<DiscoveredSstFile> {
        // TD-COMPACT-13: the data dir is a reconciler-sweep target (its
        // retire-pending obligations drain on the worker), and any input whose
        // delete failed is filtered from the live set here — superseded
        // segments stop serving the moment the obligation is recorded.
        //
        // When the listing already reveals `retire-pending.json`, refresh from
        // storage so an already-running pod picks up obligations recorded later
        // by a peer pod (zero extra GETs when the sidecar is absent).
        let has_retire_sidecar = entries
            .iter()
            .any(|e| e.name == "retire-pending.json" || e.url.ends_with("/retire-pending.json"));
        if has_retire_sidecar {
            crate::storage::engines::sst::retirement_ledger::refresh_pending_from_fs(fs, data_url)
                .await;
        } else {
            crate::storage::engines::sst::retirement_ledger::register_collection_dir_with_fs(
                fs, data_url,
            )
            .await;
        }
        let pending = crate::storage::engines::sst::retirement_ledger::pending_paths();
        // TD-PAXDIR-1 D2: the same LIST locates the newest centroid directory.
        if crate::storage::engines::sst::centroid_directory_reader::centroid_directory_read_enabled(
        ) {
            crate::storage::engines::sst::centroid_directory_reader::note_listing(
                data_url, &entries,
            );
        }
        live_segment_files(data_url, entries, &pending)
    }

    /// Parse storage URL to extract base URL and collection ID
    #[allow(dead_code)]
    fn parse_storage_url(&self, storage_url: &str) -> Result<(String, String)> {
        // Fallback: assume storage_url is base_url/collection_id format
        if let Some(last_slash) = storage_url.rfind('/') {
            let base = &storage_url[..last_slash];
            let collection = &storage_url[last_slash + 1..];
            Ok((base.to_string(), collection.to_string()))
        } else {
            Err(
                SstError::InvalidArgument(format!("Invalid storage URL format: {}", storage_url))
                    .into(),
            )
        }
    }

    /// Filter search results based on include flags
    #[expect(clippy::ptr_arg)] // Accepting &mut Vec for API compatibility
    fn filter_search_results(
        &self,
        results: &mut Vec<OptimizedSearchRecord>,
        include_vectors: bool,
        include_metadata: bool,
    ) {
        if !include_vectors {
            for result in results.iter_mut() {
                result.vector = None;
            }
        }

        if !include_metadata {
            for result in results.iter_mut() {
                result.metadata = HashMap::new();
            }
        }
    }

    /// List SSTable files for search in a specific directory
    pub async fn list_sstable_files_for_search(&self, data_dir: &str) -> Result<Vec<String>> {
        let mut sstable_files = Vec::new();

        // Use filesystem to list files directly
        if let Ok(mut entries) = tokio::fs::read_dir(data_dir).await {
            while let Some(entry) = entries.next_entry().await? {
                if let Some(name) = entry.file_name().to_str()
                    && (name.ends_with(".sst")
                        || name.ends_with(".arrow")
                        || name.ends_with(".pax"))
                {
                    sstable_files.push(format!("{}/{}", data_dir, name));
                }
            }
        }

        debug!(
            "📋 Listed {} SSTable files in {}",
            sstable_files.len(),
            data_dir
        );
        Ok(sstable_files)
    }

    /// Evaluate caller + strict ABAC filters and score a single record against
    /// `query_vector` for exhaustive segment readers (`.arrow` and exact `.pax`).
    fn score_filtered_record(
        record: &proximadb_records::ProximaRecord,
        query_vector: &[f32],
        filter_expression: Option<&FilterExpression>,
        strict_security_filter: Option<&FilterExpression>,
        distance_computer: &proximadb_distance_kernel::engine::UnifiedDistanceCompute,
        distance_metric: DistanceMetric,
        filter_context: &crate::core::search::sql_value_filter::FilterContext,
    ) -> Option<OptimizedSearchRecord> {
        use proximadb_distance_kernel::engine::SimilarityResult;
        use std::sync::Arc;

        if let Some(filter_expr) = filter_expression
            && !crate::core::search::sql_value_filter::evaluate_filter_on_record(
                filter_expr,
                record,
                filter_context,
            )
        {
            return None;
        }
        if let Some(security_expr) = strict_security_filter
            && !crate::core::search::sql_value_filter::evaluate_filter_proxima_type_strict(
                security_expr,
                &record.props,
            )
        {
            return None;
        }
        let embedding = record.embeddings.first()?;
        if embedding.values.is_empty() {
            return None;
        }
        let raw_distance = distance_computer.distance(query_vector, &embedding.as_fp32_cow());
        let similarity_result = SimilarityResult::new(raw_distance, distance_metric);
        let metadata = proximadb_records::conversions::proxima_tree_to_value_map(&record.props);

        Some(OptimizedSearchRecord {
            id: record.oid.clone(),
            vector_id: Some(record.oid.clone()),
            score: similarity_result.normalized_score,
            similarity: Some(similarity_result.normalized_score),
            vector: Some(Arc::new(embedding.values.to_fp32_owned())),
            metadata,
            ..Default::default()
        })
    }

    /// Search within an Arrow format file
    ///
    /// Uses ArrowBlockReader to read and search through Arrow IPC files,
    /// providing the same interface as SSTable searches for seamless integration.
    async fn search_arrow_file(
        &self,
        arrow_path: &str,
        query_vector: &[f32],
        filter_expression: Option<FilterExpression>,
        strict_security_filter: Option<FilterExpression>,
        limit: usize,
        distance_metric: DistanceMetric,
        filter_context: &crate::core::search::sql_value_filter::FilterContext,
    ) -> Result<Vec<OptimizedSearchRecord>> {
        use proximadb_distance_kernel::engine::UnifiedDistanceCompute;

        debug!("🏹 Searching Arrow file: {}", arrow_path);

        // Cloud URLs download to a scratch file for the path-based reader
        // (defect-6 read class); local paths pass through.
        let seg = crate::storage::engines::sst::staged_write::LocalizedSegment::fetch(
            &self.filesystem_port(),
            arrow_path,
        )
        .await?;

        // Open the Arrow file reader
        let reader = ArrowBlockReader::open(seg.path())
            .map_err(|e| anyhow::anyhow!("Failed to open Arrow file {}: {}", arrow_path, e))?;

        // Read all records from the Arrow file
        let records = reader
            .read_all()
            .map_err(|e| anyhow::anyhow!("Failed to read Arrow file {}: {}", arrow_path, e))?;

        trace!("🏹 Arrow file contains {} records", records.len());

        // Create distance computer with the specified metric
        let distance_computer = UnifiedDistanceCompute::new(distance_metric);

        // Score all matching records
        let mut candidates: Vec<OptimizedSearchRecord> =
            Vec::with_capacity(records.len().min(limit));

        for record in &records {
            if let Some(hit) = Self::score_filtered_record(
                record,
                query_vector,
                filter_expression.as_ref(),
                strict_security_filter.as_ref(),
                &distance_computer,
                distance_metric,
                filter_context,
            ) {
                candidates.push(hit);
            }
        }

        // Sort by score descending (higher normalized_score = more similar = better)
        candidates.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        candidates.truncate(limit);

        debug!("🏹 Arrow search found {} candidates", candidates.len());
        Ok(candidates)
    }

    /// Exact materialize-and-rank search over a `.pax` segment that the RaBitQ
    /// cascade did not cover — a non-L2/Cosine metric (Dot / inner-product /
    /// exotic), a non-RaBitQ quant (RawF32 / SQ8), or a cascade miss/error. The
    /// segment is decoded back to `ProximaRecord`s via the mixed-format reader
    /// (`segment_format::read_segment_records`, magic-detected) and ranked by
    /// exhaustive distance for the requested metric, so a `.pax` file is searchable
    /// under EVERY metric and quant for approximate/adaptive callers. An explicit
    /// exact request additionally requires raw-f32 authority and fails loudly
    /// before ranking when the segment is lossy. This is the property that makes the PAX
    /// write-default flip safe: the L2/Cosine fast path still takes the RaBitQ
    /// cascade; everything else falls here instead of hitting the
    /// ProximaBlocks-only `sstable_reader` (which cannot decode `.pax`). Recall
    /// is exact for `RawF32` or an exact-f32 tier; lossy `RaBitQ`/`SQ8` values
    /// remain valid only for callers that accepted approximate semantics.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(feature = "cold-deletion-vectors"), allow(unused_variables))]
    async fn search_pax_file_exact(
        &self,
        pax_path: &str,
        query_vector: &[f32],
        filter_expression: Option<FilterExpression>,
        strict_security_filter: Option<FilterExpression>,
        limit: usize,
        distance_metric: DistanceMetric,
        snapshot_lsn: u64,
        require_exact_authority: bool,
        filter_context: &crate::core::search::sql_value_filter::FilterContext,
    ) -> Result<SegmentScanOutput> {
        use proximadb_distance_kernel::engine::UnifiedDistanceCompute;

        debug!("📦 Exact PAX scan: {}", pax_path);

        let bytes = self.read_pax_body(pax_path).await?;
        if require_exact_authority
            && crate::storage::engines::sst::segment_format::pax_segment_has_vector_rows(&bytes)
            && !crate::storage::engines::sst::segment_format::pax_segment_has_exact_vector_authority(
                &bytes,
            )
        {
            // A segment that is damaged or has to be re-ingested cannot be decoded,
            // with an exact tier or without; say that, not that a setting would help.
            if let Err(e) = crate::storage::engines::sst::segment_format::read_segment_records(
                &bytes,
                &[],
                &[],
                None,
            ) {
                anyhow::bail!("decode pax segment {pax_path}: {e:#}");
            }
            anyhow::bail!(
                "exact vector search requires authoritative raw-f32 values, but PAX segment \
                 '{pax_path}' is lossy; enable the collection's pax_f32_tier or use \
                 SearchMode::Approximate"
            );
        }
        let records = crate::storage::engines::sst::segment_format::read_segment_records(
            &bytes,
            &[],
            &[],
            None,
        )
        .map_err(|e| anyhow::anyhow!("decode pax segment {pax_path}: {e}"))?;
        trace!(
            "📦 PAX segment {} decoded to {} records",
            pax_path,
            records.len()
        );

        // TD-DELVEC-1 WI-4: warm this segment's deletion vector (lazy-load the
        // `.dv`) so merge-on-read can skip deleted positions below. Best-effort —
        // a load failure just means no skipping for this segment (the tombstone
        // still provides read-coherence via is_record_dead until the DV is the
        // sole mechanism).
        #[cfg(feature = "cold-deletion-vectors")]
        if let Some(dv) = &self.deletion_vector_store {
            let _ = dv.load(pax_path).await;
        }

        let now_ns = proximadb_kernel::time::now_unix_ns();
        let distance_computer = UnifiedDistanceCompute::new(distance_metric);
        let mut versions = proximadb_records::NewestVersionIndex::new();
        let mut dead_oids: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut scored: Vec<(OptimizedSearchRecord, proximadb_records::VersionKey)> =
            Vec::with_capacity(records.len().min(limit));

        for (pos, record) in records.iter().enumerate() {
            // TD-DELVEC-1 WI-4: merge-on-read — skip positions whose deletion
            // vector bit is set as of the scan's snapshot LSN (captured by the
            // caller at the direct-scan convergence point). A cold delete is
            // invisible here.
            #[cfg(feature = "cold-deletion-vectors")]
            if let Some(dv) = &self.deletion_vector_store
                && dv
                    .is_deleted_as_of(pax_path, pos as u32, snapshot_lsn)
                    .await
            {
                continue;
            }

            // TD-SST-1 / mandate 16a: observe EVERY decoded row (tombstones,
            // TTL-expired rows, and rows that fail the metadata filter) BEFORE
            // filtering or skipping vectorless rows so a newer tombstone or
            // update in this segment suppresses older live copies in sibling
            // segments across both exact and approximate scans.
            let version_key = record.version_key();
            versions.observe(&record.oid, version_key);
            if record.is_dead(now_ns) {
                dead_oids.insert(record.oid.clone());
                continue;
            }

            if let Some(mut hit) = Self::score_filtered_record(
                record,
                query_vector,
                filter_expression.as_ref(),
                strict_security_filter.as_ref(),
                &distance_computer,
                distance_metric,
                filter_context,
            ) {
                stamp_persisted_version(&mut hit, record);
                scored.push((hit, version_key));
            }
        }

        // Keep only rows that are still newest within this segment (drops live
        // rows superseded by a later tombstone/version in the same file).
        let candidates = select_top_versioned(
            scored
                .into_iter()
                .filter(|(hit, key)| versions.is_newest(&hit.id, key))
                .map(|(hit, key)| (hit, Some(key)))
                .collect(),
            limit,
        );

        debug!(
            "📦 Exact PAX scan found {} candidates ({} dead OIDs observed)",
            candidates.len(),
            dead_oids.len()
        );
        Ok(SegmentScanOutput {
            candidates,
            versions: Some(versions),
            dead_oid_count: dead_oids.len(),
        })
    }
}

/// The row of a hit. A hit without its row would look like a row that has no
/// properties.
fn row_at(
    row: Option<proximadb_records::ProximaRecord>,
    position: u32,
    segment: &str,
) -> Result<proximadb_records::ProximaRecord> {
    row.ok_or_else(|| anyhow::anyhow!("{segment}: no record at position {position}"))
}

/// Copy the MVCC/validity facts of a persisted record onto a storage search
/// hit (mandate 16a + freshness merge). Without them a storage hit looked LIVE
/// and infinitely old: a TTL-expired flushed row could never be dropped by the
/// service's `is_dead` filter, and the WAL↔storage merge had to fall back to
/// source priority (which lets a stale retained tombstone hide a newer flushed
/// re-insert). Units mirror the WAL hit builder: ms for `timestamp` /
/// `updated_at`, secs for display-only `expires_at`, ns for `valid_to_ns`.
fn stamp_persisted_version(
    hit: &mut OptimizedSearchRecord,
    record: &proximadb_records::ProximaRecord,
) {
    hit.version = Some(record.record_version as u32);
    hit.timestamp = Some(record.created_at_ns / 1_000_000);
    hit.updated_at = Some(record.updated_at_ns / 1_000_000);
    hit.valid_to_ns = record.valid_to_ns;
    hit.expires_at = record.valid_to_ns.map(|ns| ns / 1_000_000_000);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::engines::sst::SstConfig;

    #[test]
    fn a_hit_without_its_row_is_an_error() {
        assert!(row_at(Some(Default::default()), 7, "a.pax").is_ok());
        let error = row_at(None, 7, "a.pax").unwrap_err().to_string();
        assert_eq!(error, "a.pax: no record at position 7");
    }

    #[test]
    fn live_segments_exclude_flat_staging_entries() {
        use proximadb_storage_filesystem_types::DirEntry;

        let live = "gs://segments/tenant/collection/data/L0_20260802T010203_deadbeef.pax";
        let staged = "gs://segments/tenant/collection/data/__flush/L0_20260802T010203_deadbeef.pax";
        let staged_attempt = "gs://segments/tenant/collection/data/__flush/attempt-id/L0_20260802T010203_deadbeef.pax";
        let sibling = "gs://segments/tenant/collection/data-other/L0_20260802T010203_deadbeef.pax";
        let entries: Vec<_> = [staged, staged_attempt, sibling, live]
            .into_iter()
            .map(|url| DirEntry {
                name: "L0_20260802T010203_deadbeef.pax".into(),
                url: url.into(),
                metadata: Default::default(),
            })
            .collect();
        for scheme in ["gs", "gcs"] {
            let files = live_segment_files(
                &format!("{scheme}://segments/tenant/collection/data/"),
                entries.clone(),
                &Default::default(),
            );
            assert_eq!(files.len(), 1);
            assert_eq!(files[0].url, live);
        }
    }

    /// TD-PAXDIR-2 (L1): the cross-query listing cache TTL — env parsing,
    /// default, and the kill value.
    #[test]
    fn segment_listing_cache_ttl_from_env() {
        // SAFETY: nextest process-per-test isolation.
        unsafe { std::env::remove_var("PROXIMADB_SEGMENT_LISTING_CACHE_MS") };
        assert_eq!(
            segment_listing_cache_ttl(),
            Some(std::time::Duration::from_millis(30_000))
        );
        unsafe { std::env::set_var("PROXIMADB_SEGMENT_LISTING_CACHE_MS", "0") };
        assert_eq!(segment_listing_cache_ttl(), None);
        unsafe { std::env::set_var("PROXIMADB_SEGMENT_LISTING_CACHE_MS", "5000") };
        assert_eq!(
            segment_listing_cache_ttl(),
            Some(std::time::Duration::from_millis(5_000))
        );
        unsafe { std::env::remove_var("PROXIMADB_SEGMENT_LISTING_CACHE_MS") };
    }

    /// TD-PAXDIR-2 (L1): invalidation removes the entry.
    #[tokio::test]
    async fn segment_listing_cache_invalidation_removes_entry() -> anyhow::Result<()> {
        let filesystem = FilesystemFactory::create(Default::default()).await?;
        let dir = tempfile::tempdir()?;
        let path = dir.path().to_string_lossy();
        let key = filesystem
            .directory_cache_identity(&path)?
            .expect("local identity");
        segment_listing_cache()
            .lock()
            .expect("cache")
            .entries
            .insert(key.clone(), (std::time::Instant::now(), Vec::new()));
        invalidate_segment_listing_cache(&filesystem, &format!("file://{path}/"));
        assert!(
            !segment_listing_cache()
                .lock()
                .expect("cache")
                .entries
                .contains_key(&key)
        );
        Ok(())
    }

    #[tokio::test]
    async fn segment_listing_cache_preserves_relative_path_namespaces() -> anyhow::Result<()> {
        use crate::observability::io_trace;
        use crate::storage::persistence::filesystem::{FilesystemConfig, local::LocalConfig};

        // SAFETY: nextest gives this test its own process; the value is pinned
        // before constructing the engine or starting any background workers.
        unsafe { std::env::set_var("PROXIMADB_SEGMENT_LISTING_CACHE_MS", "300000") };
        let cwd = std::env::current_dir()?;
        let cwd_collection = tempfile::Builder::new()
            .prefix(".listing-relative-")
            .tempdir_in(&cwd)?;
        let relative = cwd_collection
            .path()
            .file_name()
            .expect("unique fixture name")
            .to_string_lossy()
            .into_owned();
        let root = tempfile::tempdir()?;
        let rooted_collection = root.path().join(&relative);
        std::fs::create_dir_all(&rooted_collection)?;
        std::fs::write(rooted_collection.join("rooted.pax"), b"rooted")?;
        std::fs::write(cwd_collection.path().join("cwd.pax"), b"cwd")?;
        let filesystem = Arc::new(
            FilesystemFactory::create(FilesystemConfig {
                local: Some(LocalConfig {
                    root_dir: Some(root.path().to_path_buf()),
                    ..Default::default()
                }),
                ..Default::default()
            })
            .await?,
        );
        let engine = SstEngine::new_with_config(
            SstConfig::default(),
            filesystem,
            Arc::new(UnifiedDistanceCompute::default()),
        )
        .await?;
        let check = |directory: String, name: &'static str, lists: u64| {
            let engine = &engine;
            async move {
                io_trace::scope(async {
                    let files = engine.discover_sstable_files(&directory).await?;
                    assert_eq!(files.len(), 1);
                    assert_eq!(files[0].url.rsplit('/').next(), Some(name));
                    assert_eq!(io_trace::snapshot().expect("listing trace").list_ops, lists);
                    Ok::<_, anyhow::Error>(())
                })
                .await
            }
        };
        check(format!("./{relative}"), "rooted.pax", 1).await?;
        let listing = engine.discover_sstable_files(&relative).await?;
        let listed_fs = engine.filesystem().get_filesystem(&listing[0].url)?;
        assert_eq!(listed_fs.read_resident(&listing[0].url).await?, b"rooted");
        check(relative.clone(), "rooted.pax", 0).await?;
        let relative_url = format!("file://{relative}");
        check(relative_url.clone(), "cwd.pax", 1).await?;
        check(relative_url.clone(), "cwd.pax", 0).await?;
        invalidate_segment_listing_cache(engine.filesystem(), &format!("{relative_url}/"));
        check(relative.clone(), "rooted.pax", 0).await?;
        check(relative_url, "cwd.pax", 1).await?;

        // Absolute aliases are safe even with a configured root, and share
        // invalidation in both directions without collapsing relative keys.
        let absolute = rooted_collection.to_string_lossy().into_owned();
        check(absolute.clone(), "rooted.pax", 0).await?;
        let absolute_url = format!("file://{absolute}/");
        check(absolute_url.clone(), "rooted.pax", 0).await?;
        invalidate_segment_listing_cache(engine.filesystem(), &absolute_url);
        check(absolute, "rooted.pax", 1).await?;
        check(relative.clone(), "rooted.pax", 0).await?;

        // Legacy ledgers retain file://./ references, while LIST now returns
        // absolute URLs. A warm listing that names a pending input is listed
        // anew, once, and agrees with the residency inventory, regardless of root_dir.
        use crate::storage::engines::sst::{retirement_ledger, segment_io};
        let legacy_input = format!("file://./{relative}/cwd.pax");
        retirement_ledger::record_pending(
            cwd_collection.path(),
            &cwd_collection.path().join("output.pax"),
            std::slice::from_ref(&legacy_input),
        )
        .await?;
        // Simulate a fresh process loading the raw durable obligation.
        retirement_ledger::mark_drained(std::slice::from_ref(&legacy_input));
        retirement_ledger::register_collection_dir(cwd_collection.path()).await;
        let directory = format!("file://./{relative}");
        io_trace::scope(async {
            for _ in 0..2 {
                assert!(engine.discover_sstable_files(&directory).await?.is_empty());
                let trace = io_trace::snapshot().expect("warm listing trace");
                assert_eq!(trace.list_ops, 1);
            }
            Ok::<_, anyhow::Error>(())
        })
        .await?;
        let fs = engine.filesystem().get_filesystem(&directory)?;
        assert!(
            segment_io::live_segments(fs.as_ref(), &directory)
                .await?
                .is_empty()
        );
        assert!(
            segment_io::residency_objects(fs.as_ref(), &directory)
                .await?
                .is_empty()
        );
        check(relative, "rooted.pax", 0).await?;
        invalidate_segment_listing_cache(engine.filesystem(), &directory);
        assert!(engine.discover_sstable_files(&directory).await?.is_empty());
        assert_eq!(
            retirement_ledger::load_ledger(cwd_collection.path())
                .await?
                .pending[0]
                .inputs,
            vec![legacy_input.clone()],
            "snapshot aliases must not rewrite durable deletion obligations"
        );
        retirement_ledger::mark_drained(&[legacy_input]);
        Ok(())
    }

    use crate::storage::persistence::filesystem::FilesystemFactory;
    use proximadb_data_model::ProximaValue;
    use proximadb_distance_kernel::engine::UnifiedDistanceCompute;
    use serial_test::serial;
    use std::sync::Arc;

    /// TD-SEARCH-2 S2b: the adaptive degree formula divides the base degree
    /// by the in-flight query count, floored at 1 (never 0).
    #[test]
    fn s2b_adaptive_degree_divides_by_in_flight() {
        assert_eq!(adaptive_degree(4, 1), 4, "1 in-flight: full degree");
        assert_eq!(adaptive_degree(4, 2), 2, "2 in-flight: halved");
        assert_eq!(adaptive_degree(4, 4), 1, "4 in-flight: quartered");
        assert_eq!(adaptive_degree(4, 8), 1, "8 in-flight: floored at 1");
        assert_eq!(adaptive_degree(4, 0), 4, "0 in-flight: treated as 1");
    }

    /// A file-backed SST engine (unique leaked tempdir, compaction effectively
    /// off so every flush stays its own file) and a matching collection.
    async fn file_backed_test_engine(
        cid: &str,
        dim: usize,
        block_format: Option<&str>,
    ) -> (SstEngine, crate::proto::proximadb_v1::Collection) {
        use crate::proto::proximadb_v1::{
            Collection, CollectionConfig, StorageAssignment, StorageConfig,
        };
        use crate::storage::persistence::filesystem::FilesystemConfig;
        let temp_dir = tempfile::TempDir::new().unwrap();
        let base = temp_dir.path().to_str().unwrap().to_string();
        std::mem::forget(temp_dir); // keep dir for the engine's lifetime
        let mut fs_config = FilesystemConfig::default();
        fs_config.default_fs = Some(format!("file://{}", base));
        let filesystem = Arc::new(FilesystemFactory::create(fs_config).await.unwrap());
        let mut sst_config = SstConfig::default();
        if let Some(f) = block_format {
            sst_config.block_format = f.to_string();
        }
        sst_config.compaction_threshold = 100;
        let distance_compute = Arc::new(UnifiedDistanceCompute::default());
        let engine = SstEngine::new_with_config(sst_config, filesystem, distance_compute)
            .await
            .unwrap();
        let collection = Collection {
            id: cid.to_string(),
            config: Some(CollectionConfig {
                name: cid.to_string(),
                dimension: dim as u32,
                storage_config: Some(StorageConfig::default()),
                ..Default::default()
            }),
            storage_assignment: Some(StorageAssignment {
                primary_path: base.clone(),
                base_location: base,
                ..Default::default()
            }),
            ..Default::default()
        };
        (engine, collection)
    }

    /// The f32 tier written by the DEFAULT is storage-only: Adaptive keeps a
    /// small all-tiered collection on the ANN cascade. A collection that asks
    /// for the tier (`pax_f32_tier:on`) keeps today's small-collection exact
    /// route.
    #[tokio::test]
    async fn default_f32_tier_does_not_move_adaptive_to_exact() {
        use crate::core::search::{SearchMode, SearchParams};
        use crate::storage::traits::{FlushParameters, StorageQueryContext, StorageQueryMetadata};
        use proximadb_records::{EmbeddingCell, ProximaRecord};
        // SAFETY: nextest process-per-test isolation.
        unsafe { std::env::remove_var("PROXIMADB_PAX_F32_TIER") };
        let dim = 16usize;
        let mut routes = Vec::new();
        // Cases: the default tier; an explicit request; an opt-out set AFTER
        // default-tiered flushes (the segments keep the tier, and the route
        // must not flip to exact).
        for (tag, tag_after_flush) in [
            (None, None),
            (Some("pax_f32_tier:on"), None),
            (None, Some("pax_f32_tier:off")),
        ] {
            let cid = format!("f32_route_{}_{}", tag.is_some(), tag_after_flush.is_some());
            let (engine, mut collection) = file_backed_test_engine(&cid, dim, Some("pax")).await;
            if let (Some(tag), Some(config)) = (tag, collection.config.as_mut()) {
                config.tags.push(tag.to_string());
            }
            let records: Vec<ProximaRecord> = (0..300usize)
                .map(|i| ProximaRecord {
                    oid: format!("r{i}"),
                    record_version: 1,
                    embeddings: vec![EmbeddingCell::new_fp32(
                        "test",
                        "dense_vector",
                        dim as u32,
                        (0..dim)
                            .map(|j| ((i * 7 + j) as f32 * 0.01).sin())
                            .collect(),
                    )],
                    ..ProximaRecord::default()
                })
                .collect();
            let flushed = engine
                .do_flush(&FlushParameters {
                    collection_id: Some(cid.clone()),
                    vector_records: records,
                    force: true,
                    synchronous: true,
                    collection_config: Some(collection.clone()),
                    ..Default::default()
                })
                .await
                .unwrap();
            assert!(flushed.success);
            if let (Some(tag), Some(config)) = (tag_after_flush, collection.config.as_mut()) {
                config.tags.push(tag.to_string());
            }
            let query: Vec<f32> = (0..dim).map(|j| (j as f32 * 0.01).sin()).collect();
            let ctx = StorageQueryContext {
                search_params: Arc::new(SearchParams {
                    vector: Some(query.clone()),
                    top_k: Some(10),
                    search_mode: SearchMode::Adaptive { threshold: 100_000 },
                    ..Default::default()
                }),
                collection: Arc::new(collection.clone()),
                metadata: StorageQueryMetadata {
                    collection_id: cid.clone(),
                    ..Default::default()
                },
                user_context: None,
                tenant_context: None,
            };
            let storage_url = ctx.collection_storage_path().expect("storage path");
            assert!(
                engine.segment_vector_count(&storage_url).await > 0,
                "both flushes carry the tier, so the segments count as exact authority"
            );
            routes.push(engine.want_exact_search(&ctx, &query, &storage_url).await);
        }
        assert_eq!(
            routes,
            vec![false, true, false],
            "default tier: cascade; requested tier: exact; later opt-out: cascade"
        );
    }

    /// TD-SEARCH-2 S2: multi-core (`tokio::spawn`) inter-file search is
    /// recall-neutral vs sequential. Flushes 3 batches → 3 files (no compaction),
    /// then runs the SAME query through `search_vectors_unified_arc` at degree=1
    /// (sequential) and degree=4 (multi-core spawn) and asserts the returned
    /// id-sets agree. Process-per-test isolation (nextest) makes the env-set safe.
    #[tokio::test]
    #[serial]
    async fn s2_multicore_arc_matches_sequential() {
        use crate::core::search::SearchParams;
        use crate::storage::traits::{FlushParameters, StorageQueryContext, StorageQueryMetadata};
        use proximadb_records::{EmbeddingCell, ProximaRecord};

        let dim = 64usize;
        let cid = "s2_multicore_test";
        // keep 3 files (no compaction) → degree > 1
        let (engine, collection) = file_backed_test_engine(cid, dim, Some("ArrowBlock")).await;

        let mk_rec = |idx: usize| {
            let id = format!("b_{}", idx);
            let ts_ns = (idx as i64).saturating_mul(1_000_000);
            ProximaRecord {
                oid: id.clone(),
                local_id: Some(id),
                created_at_ns: ts_ns,
                updated_at_ns: ts_ns,
                record_version: 1,
                embeddings: vec![EmbeddingCell::new_fp32(
                    "test",
                    "dense_vector",
                    dim as u32,
                    (0..dim)
                        .map(|j| ((idx as f32) * 0.1 + (j as f32) * 0.01).sin())
                        .collect(),
                )],
                ..ProximaRecord::default()
            }
        };

        // Flush 3 batches → 3 files.
        for b in 0..3u32 {
            let start = (b as usize) * 25;
            let recs: Vec<ProximaRecord> = (start..start + 25).map(mk_rec).collect();
            let params = FlushParameters {
                collection_id: Some(cid.to_string()),
                vector_records: recs,
                force: true,
                synchronous: true,
                collection_config: Some(collection.clone()),
                ..Default::default()
            };
            let r = engine.do_flush(&params).await.unwrap();
            assert!(r.success, "flush batch {} failed", b);
        }

        // Query vector = idx 0's pattern (guaranteed present); SearchParams.vector is Vec<f32>.
        let query: Vec<f32> = (0..dim).map(|j| ((j as f32) * 0.01).sin()).collect();
        let mk_ctx = || StorageQueryContext {
            search_params: Arc::new(SearchParams {
                vector: Some(query.clone()),
                top_k: Some(10),
                filters: None,
                filter_expression: None,
                ..Default::default()
            }),
            collection: Arc::new(collection.clone()),
            metadata: StorageQueryMetadata {
                collection_id: cid.to_string(),
                ..Default::default()
            },
            user_context: None,
            tenant_context: None,
        };

        let engine_arc = Arc::new(engine);

        // degree=1 (sequential — exercises fallback_to_direct_search_arc's else branch).
        // SAFETY: nextest runs each test in its own process; no other thread is
        // reading this env var concurrently. Sets the inter-file parallel degree.
        unsafe { std::env::set_var("PROXIMADB_SEARCH_PARALLEL_FILES", "1") };
        let ids_seq: std::collections::HashSet<String> = engine_arc
            .clone()
            .search_vectors_unified_arc(&mk_ctx())
            .await
            .unwrap()
            .iter()
            .map(|r| r.id.clone())
            .collect();

        // degree=4 (multi-core — exercises the tokio::spawn + Semaphore path).
        // SAFETY: same as above — process-per-test isolation.
        unsafe { std::env::set_var("PROXIMADB_SEARCH_PARALLEL_FILES", "4") };
        let ids_par: std::collections::HashSet<String> = engine_arc
            .search_vectors_unified_arc(&mk_ctx())
            .await
            .unwrap()
            .iter()
            .map(|r| r.id.clone())
            .collect();

        assert!(!ids_seq.is_empty(), "should find the query's own vector");
        assert_eq!(
            ids_seq, ids_par,
            "multi-core (degree=4) must return the same id-set as sequential (degree=1)"
        );
    }

    /// Mandate 16a (R3): a TTL-expired row that was flushed into a PAX segment
    /// must never come back from storage looking LIVE. Before the fix the exact
    /// path materialized it with `valid_to_ns: None` (so the service merge's
    /// `is_dead` could never drop it) and the cascade hit build never copied
    /// `valid_to_ns` from the rehydrated record. Covers both the default
    /// (Adaptive → exact on a small bed) and the Approximate (cascade) modes.
    #[tokio::test]
    async fn ttl_expired_pax_rows_never_return_live() {
        use crate::core::search::SearchParams;
        use crate::storage::traits::{FlushParameters, StorageQueryContext, StorageQueryMetadata};
        use proximadb_records::{EmbeddingCell, ProximaRecord};

        let dim = 16usize;
        let cid = "ttl_expired_pax";
        let (engine, collection) = file_backed_test_engine(cid, dim, None).await;
        let now_ns = proximadb_kernel::time::now_unix_ns();
        // The expired row is the EXACT query vector, so it is the top hit
        // whenever it is (wrongly) treated as live.
        let query: Vec<f32> = (0..dim).map(|j| (j as f32) * 0.05).collect();
        let mut recs: Vec<ProximaRecord> = (0..40usize)
            .map(|idx| {
                let id = format!("live_{idx}");
                ProximaRecord {
                    oid: id.clone(),
                    local_id: Some(id),
                    created_at_ns: 1_000,
                    updated_at_ns: 1_000,
                    record_version: 1,
                    embeddings: vec![EmbeddingCell::new_fp32(
                        "test",
                        "dense_vector",
                        dim as u32,
                        (0..dim)
                            .map(|j| 5.0 + (idx * dim + j) as f32 * 0.01)
                            .collect(),
                    )],
                    ..ProximaRecord::default()
                }
            })
            .collect();
        recs.push(ProximaRecord {
            oid: "expired".to_string(),
            local_id: Some("expired".to_string()),
            created_at_ns: 1_000,
            updated_at_ns: 1_000,
            record_version: 1,
            // TTL elapsed one hour ago (not a tombstone: valid_to_ns != 0).
            valid_to_ns: Some(now_ns - 3_600_000_000_000),
            embeddings: vec![EmbeddingCell::new_fp32(
                "test",
                "dense_vector",
                dim as u32,
                query.clone(),
            )],
            ..ProximaRecord::default()
        });
        let params = FlushParameters {
            collection_id: Some(cid.to_string()),
            vector_records: recs,
            force: true,
            synchronous: true,
            collection_config: Some(collection.clone()),
            ..Default::default()
        };
        assert!(
            engine.do_flush(&params).await.unwrap().success,
            "flush failed"
        );

        let engine = Arc::new(engine);
        for mode in [
            None,
            Some(proximadb_search_types::search_params::SearchMode::Approximate { nprobe: None }),
        ] {
            let mut sp = SearchParams {
                vector: Some(query.clone()),
                top_k: Some(5),
                ..Default::default()
            };
            if let Some(m) = mode.clone() {
                sp.search_mode = m;
            }
            let ctx = StorageQueryContext {
                search_params: Arc::new(sp),
                collection: Arc::new(collection.clone()),
                metadata: StorageQueryMetadata {
                    collection_id: cid.to_string(),
                    ..Default::default()
                },
                user_context: None,
                tenant_context: None,
            };
            // TD-SCANDEG-1 #5: the PRODUCTION entry (`search_vectors_unified`
            // -> `direct_search_with`) as well as the test-only arc entry.
            for arc_entry in [false, true] {
                let results = if arc_entry {
                    engine.clone().search_vectors_unified_arc(&ctx).await
                } else {
                    engine.search_vectors_unified(&ctx).await
                }
                .unwrap();
                assert!(
                    !results.is_empty(),
                    "{mode:?} arc_entry={arc_entry}: live rows must be found"
                );
                for r in &results {
                    if r.id == "expired" {
                        assert!(
                            r.is_dead(now_ns),
                            "{mode:?} arc_entry={arc_entry}: an expired PAX row came back \
                             LIVE (valid_to_ns={:?}) — the service merge cannot drop it",
                            r.valid_to_ns
                        );
                    }
                }
            }
        }
    }

    /// A record with a `half = idx % 2` prop and the given vector.
    fn half_tagged_record(
        idx: usize,
        dim: usize,
        version: u64,
        vector: Vec<f32>,
    ) -> proximadb_records::ProximaRecord {
        let id = format!("r{idx}");
        let mut rec = proximadb_records::ProximaRecord {
            oid: id.clone(),
            local_id: Some(id),
            created_at_ns: 1_000 + idx as i64,
            updated_at_ns: 1_000 + idx as i64,
            record_version: version,
            embeddings: vec![proximadb_records::EmbeddingCell::new_fp32(
                "test",
                "dense_vector",
                dim as u32,
                vector,
            )],
            ..proximadb_records::ProximaRecord::default()
        };
        rec.props.insert(
            "half".to_string(),
            proximadb_records::ProximaTreeNode::Value(proximadb_records::ProximaValue::Int64(
                (idx % 2) as i64,
            )),
        );
        rec
    }

    async fn flush_into(
        engine: &SstEngine,
        cid: &str,
        collection: &crate::proto::proximadb_v1::Collection,
        records: Vec<proximadb_records::ProximaRecord>,
    ) {
        let params = crate::storage::traits::FlushParameters {
            collection_id: Some(cid.to_string()),
            vector_records: records,
            force: true,
            synchronous: true,
            collection_config: Some(collection.clone()),
            ..Default::default()
        };
        assert!(engine.do_flush(&params).await.unwrap().success);
    }

    fn half_is_one() -> proximadb_filter_expression::FilterExpression {
        proximadb_filter_expression::FilterExpression::Comparison {
            field: "half".to_string(),
            operator: proximadb_filter_expression::ComparisonOperator::Equals,
            value: serde_json::json!(1),
        }
    }

    /// An Approximate-mode vector query context.
    fn approximate_ctx(
        cid: &str,
        collection: &crate::proto::proximadb_v1::Collection,
        query: &[f32],
        top_k: u16,
        filter: Option<proximadb_filter_expression::FilterExpression>,
    ) -> crate::storage::traits::StorageQueryContext {
        crate::storage::traits::StorageQueryContext {
            search_params: Arc::new(crate::core::search::SearchParams {
                vector: Some(query.to_vec()),
                top_k: Some(top_k),
                filter_expression: filter,
                search_mode: proximadb_search_types::search_params::SearchMode::Approximate {
                    nprobe: None,
                },
                ..Default::default()
            }),
            collection: Arc::new(collection.clone()),
            metadata: crate::storage::traits::StorageQueryMetadata {
                collection_id: cid.to_string(),
                ..Default::default()
            },
            user_context: None,
            tenant_context: None,
        }
    }

    /// PR-D L4: an Approximate (cascade) query outside any directory scope
    /// reads its top-k Region-D blocks ONCE — the OID resolve fetches them
    /// whole and stashes them, and the rehydration takes them (zero `Rehyd`
    /// GETs) — instead of an OID wave plus a second rehydrate wave of the same
    /// blocks. Covers a filtered query too (the hand-off used to be disabled
    /// under a filter).
    #[tokio::test]
    async fn cascade_rehydrate_reuses_the_top_k_block_fetch() {
        use crate::storage::engines::sst::segment_format::CacheTier;

        // The per-segment OID resolve + rehydrate path (O1 kill switch); the
        // deferred path is pinned by `deferred_rehydrate_matches_per_segment`.
        // SAFETY: nextest process-per-test isolation.
        unsafe { std::env::set_var("PROXIMADB_PAX_READ_DEFERRED_REHYDRATE", "0") };
        let dim = 16usize;
        let cid = "topk_stash";
        let (engine, collection) = file_backed_test_engine(cid, dim, None).await;
        let recs = (0..60usize)
            .map(|idx| {
                let vector = (0..dim).map(|j| (idx * dim + j) as f32 * 0.01).collect();
                half_tagged_record(idx, dim, 1, vector)
            })
            .collect();
        flush_into(&engine, cid, &collection, recs).await;

        let engine = Arc::new(engine);
        let query: Vec<f32> = (0..dim).map(|j| (7 * dim + j) as f32 * 0.01).collect();
        for filter in [None, Some(half_is_one())] {
            let ctx = approximate_ctx(cid, &collection, &query, 5, filter.clone());
            let (results, snap) = crate::observability::io_trace::scope(async {
                let results = engine
                    .clone()
                    .search_vectors_unified_arc(&ctx)
                    .await
                    .unwrap();
                (results, crate::observability::io_trace::snapshot())
            })
            .await;
            let snap = snap.expect("io_trace scope");
            assert!(!results.is_empty(), "filter={filter:?}: hits");
            // The stashed blocks really rehydrated the rows: every hit carries
            // its metadata (a swallowed rehydrate error would leave none), and
            // filtered hits satisfy the predicate.
            for r in &results {
                let half = r.metadata.get("half").unwrap_or_else(|| {
                    panic!("filter={filter:?}: hit {} was not rehydrated: {r:?}", r.id)
                });
                if filter.is_some() {
                    assert_eq!(
                        half,
                        &proximadb_records::ProximaValue::Int64(1),
                        "hit {} violates the filter",
                        r.id
                    );
                }
            }
            assert!(
                snap.rehydrate_us > 0 && snap.tier_get_ops[CacheTier::ResultPayload as usize] > 0,
                "filter={filter:?}: the cascade resolved OIDs and rehydrated: {:?}",
                snap.tier_get_ops
            );
            assert_eq!(
                snap.tier_get_ops[CacheTier::Rehydrate as usize],
                0,
                "filter={filter:?}: rehydration must reuse the top-k block fetch: {:?}",
                snap.tier_get_ops
            );
        }
    }

    /// O1: a winner that cannot be rehydrated is a `DeferredResolveError`
    /// (the caller's retry trigger), never a placeholder handed back.
    #[tokio::test]
    async fn deferred_resolve_fails_closed_on_an_unreadable_winner() {
        use crate::storage::engines::sst::segment_format::CascadeHit;
        let (engine, _collection) = file_backed_test_engine("deferred_fail", 8, None).await;
        let table = deferred::DeferredRehydrate::new();
        let hit = CascadeHit {
            oid: String::new(),
            distance: 0.5,
            vector: None,
            position: 0,
        };
        let placeholder =
            table.placeholder("/nonexistent/seg.pax", &hit, &DistanceMetric::Euclidean);
        let passthrough = OptimizedSearchRecord::new("real-id".to_string(), 0.1);
        let err = table
            .resolve(&engine, vec![placeholder, passthrough], &HashMap::new())
            .await
            .expect_err("an unreadable segment cannot resolve");
        let err = anyhow::Error::new(err);
        assert!(
            err.downcast_ref::<deferred::DeferredResolveError>()
                .is_some(),
            "the retry loop recognizes the error: {err}"
        );
    }

    /// TD-CACHEC-1: the SST engine's production search entry (the
    /// `UnifiedStorageFormat` trait impl every search kernel reaches) scopes
    /// its survivor-cache reads to the catalog collection id.
    #[tokio::test]
    async fn trait_search_entry_attributes_survivor_reads_to_its_collection() {
        let dim = 16usize;
        let cid = "cachec1_trait_entry";
        let (engine, collection) = file_backed_test_engine(cid, dim, None).await;
        let recs = (0..120usize)
            .map(|idx| {
                let vector = (0..dim)
                    .map(|j| ((idx * 7 + j * 3) % 97) as f32 * 0.01)
                    .collect();
                half_tagged_record(idx, dim, 1, vector)
            })
            .collect();
        flush_into(&engine, cid, &collection, recs).await;
        let query: Vec<f32> = (0..dim).map(|j| (j * 5 % 97) as f32 * 0.01).collect();
        let ctx = approximate_ctx(cid, &collection, &query, 10, None);
        crate::observability::io_trace::instrument_with_stable_tenant(
            Some("t".to_string()),
            Some(910_005),
            "test",
            async {
                for _ in 0..2 {
                    proximadb_storage_traits::UnifiedStorageFormat::search_vectors_unified(
                        &engine, &ctx,
                    )
                    .await
                    .expect("search");
                }
            },
        )
        .await;
        let total: u64 = ["hot", "l2", "cold"]
            .iter()
            .map(|o| {
                crate::storage::engines::sst::survivor_range_cache::tests::collection_reads(
                    "910005", cid, o,
                )
            })
            .sum();
        assert!(
            total > 0,
            "survivor reads of a trait-entry search must be attributed to its collection"
        );
    }

    /// TD-CACHEC-1: the SPAWNED inter-file route attributes too.
    /// `tokio::task_local!` does not cross `tokio::spawn`, and only the
    /// Arc/coordinator entry (`search_vectors_unified_arc` →
    /// `fallback_to_direct_search_arc`, TD-SEARCH-2 S2) spawns per-file scan
    /// tasks — the production entry joins them in-task. This ratchet drives
    /// the Arc entry with two flushed segment files and
    /// `PROXIMADB_SEARCH_PARALLEL_FILES=4`, so the survivor-cache reads run
    /// inside the spawned children; a regression to the un-bound behavior
    /// keeps this counter at zero. Process-per-test isolation (nextest) makes
    /// the env-set safe, as in `s2_multicore_arc_matches_sequential`.
    #[tokio::test]
    #[serial]
    async fn spawned_inter_file_route_attributes_survivor_reads_to_its_collection() {
        let dim = 16usize;
        let cid = "cachec1_spawned_route";
        let (engine, collection) = file_backed_test_engine(cid, dim, None).await;
        for batch in 0..2usize {
            let recs: Vec<_> = (0..120usize)
                .map(|idx| {
                    let vector = (0..dim)
                        .map(|j| (((batch * 120 + idx) * 7 + j * 3) % 97) as f32 * 0.01)
                        .collect();
                    half_tagged_record(batch * 120 + idx, dim, 1, vector)
                })
                .collect();
            flush_into(&engine, cid, &collection, recs).await;
        }
        let engine = std::sync::Arc::new(engine);
        let query: Vec<f32> = (0..dim).map(|j| (j * 5 % 97) as f32 * 0.01).collect();
        let ctx = approximate_ctx(cid, &collection, &query, 10, None);
        // Deferred rehydrate resolves the merged winners IN-PARENT (after the
        // per-file join), so its reads would satisfy the attribution assert
        // even if the spawn site forgot to re-bind the scope. Kill it so
        // rehydration happens per-segment INSIDE the spawned tasks — the
        // assert then counts ONLY spawn-side reads, which is the regression
        // this test exists to catch.
        // SAFETY: nextest runs each test in its own process; no other thread
        // reads these env vars concurrently. Forces the inter-file spawn
        // route regardless of the host core count.
        // Restore the process env after the search so a same-process `cargo
        // test` run (the CLAUDE.md fallback; nextest needs none of this) does
        // not leak the forced degree / disabled rehydrate into later tests —
        // the O1 oracle below pins the rehydration shape these two would
        // break. RESTORES, not removes: an ambient PROXIMADB_SEARCH_PARALLEL_
        // FILES (a documented query-time override) must survive the test.
        struct EnvGuard(Option<String>, Option<String>);
        impl EnvGuard {
            unsafe fn force(parallel: &str, deferred: &str) -> Self {
                let prev_parallel = std::env::var("PROXIMADB_SEARCH_PARALLEL_FILES").ok();
                let prev_deferred = std::env::var("PROXIMADB_PAX_READ_DEFERRED_REHYDRATE").ok();
                std::env::set_var("PROXIMADB_SEARCH_PARALLEL_FILES", parallel);
                std::env::set_var("PROXIMADB_PAX_READ_DEFERRED_REHYDRATE", deferred);
                Self(prev_parallel, prev_deferred)
            }
        }
        impl Drop for EnvGuard {
            fn drop(&mut self) {
                unsafe {
                    match &self.0 {
                        Some(v) => std::env::set_var("PROXIMADB_SEARCH_PARALLEL_FILES", v),
                        None => std::env::remove_var("PROXIMADB_SEARCH_PARALLEL_FILES"),
                    }
                    match &self.1 {
                        Some(v) => std::env::set_var("PROXIMADB_PAX_READ_DEFERRED_REHYDRATE", v),
                        None => std::env::remove_var("PROXIMADB_PAX_READ_DEFERRED_REHYDRATE"),
                    }
                }
            }
        }
        let _env_guard = unsafe { EnvGuard::force("4", "0") };
        let engine_for_spawn = engine.clone();
        crate::observability::io_trace::instrument_with_stable_tenant(
            Some("t".to_string()),
            Some(910_006),
            "test",
            async {
                engine_for_spawn
                    .search_vectors_unified_arc(&ctx)
                    .await
                    .expect("search");
            },
        )
        .await;
        drop(_env_guard);
        let reads = |outcome: [&str; 3]| -> u64 {
            outcome
                .iter()
                .map(|o| {
                    crate::storage::engines::sst::survivor_range_cache::tests::collection_reads(
                        "910006", cid, o,
                    )
                })
                .sum()
        };
        let total_spawned = reads(["hot", "l2", "cold"]);
        assert!(
            total_spawned > 0,
            "survivor reads on the spawned inter-file route must be attributed to the collection"
        );
        // degree == 1 on the SAME Arc entry: the sequential branch runs its
        // scans in-parent and must attribute too — pin both shapes of the route.
        let guard = unsafe { EnvGuard::force("1", "0") };
        crate::observability::io_trace::instrument_with_stable_tenant(
            Some("t".to_string()),
            Some(910_006),
            "test",
            async {
                engine
                    .search_vectors_unified_arc(&ctx)
                    .await
                    .expect("sequential search");
            },
        )
        .await;
        drop(guard);
        let total_sequential = reads(["hot", "l2", "cold"]);
        assert!(
            total_sequential > total_spawned,
            "survivor reads on the sequential Arc branch must be attributed as well"
        );
    }

    /// Every `.pax` file below `dir`, in a stable order.
    fn pax_files_under(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
        let mut found = Vec::new();
        let mut stack = vec![dir.to_path_buf()];
        while let Some(current) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&current) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some_and(|ext| ext == "pax") {
                    found.push(path);
                }
            }
        }
        found.sort();
        found
    }

    /// Rewrite every RaBitQ seed stored in `bytes` to the legacy seed base and
    /// return how many there were. The two bases differ in bit 63 of the seed
    /// and a column id occupies the low 32 bits, so a seed is any eight bytes
    /// whose high 32 bits are the current base's.
    fn reseed_window(bytes: &mut [u8]) -> usize {
        use proximadb_block_format::coalesced_rabitq::RABITQ_SEED_BASE;
        let mut rewritten = 0;
        for offset in 0..bytes.len().saturating_sub(7) {
            let seed = u64::from_le_bytes(bytes[offset..offset + 8].try_into().expect("8 bytes"));
            if (seed ^ RABITQ_SEED_BASE) >> 32 == 0 {
                bytes[offset..offset + 8].copy_from_slice(&(seed ^ (1u64 << 63)).to_le_bytes());
                rewritten += 1;
            }
        }
        rewritten
    }

    /// Turn the segment at `path` into the file a build before the structured
    /// rotation leaves, as far as a reader can tell: every stored seed carries
    /// the legacy base, and what verifies the bytes still verifies them. An
    /// in-block segment checks each block's body, so each block's checksum is
    /// stamped again; a coalesced segment's Region A header is not inside a
    /// checksummed block. Returns how many seeds were rewritten.
    fn reseed_as_legacy(path: &std::path::Path) -> usize {
        use proximadb_block_format::{BLOCK_MAGIC, BlockHeader, HEADER_SIZE};
        let mut bytes = std::fs::read(path).expect("read the segment");
        let mut rewritten = 0;
        let mut offset = 0usize;
        while bytes.len() >= offset + HEADER_SIZE
            && bytes[offset..offset + BLOCK_MAGIC.len()] == BLOCK_MAGIC[..]
        {
            let Ok(header) = BlockHeader::from_bytes(&bytes[offset..offset + HEADER_SIZE]) else {
                break;
            };
            let end = offset + header.block_size as usize;
            if end > bytes.len() {
                break;
            }
            let seeds = reseed_window(&mut bytes[offset..end]);
            if seeds > 0 {
                // The checksum covers the block body and sits at header bytes
                // 18..22; stamp it again over the reseeded body.
                let mut crc = crc32fast::Hasher::new();
                crc.update(&bytes[offset + HEADER_SIZE..end]);
                bytes[offset + 18..offset + 22].copy_from_slice(&crc.finalize().to_le_bytes());
            }
            rewritten += seeds;
            offset = end;
        }
        if offset == 0 {
            rewritten += reseed_window(&mut bytes[..]);
        }
        std::fs::write(path, &bytes).expect("rewrite the segment");
        rewritten
    }

    /// Search `cid` by `metric`: approximately, or exactly when `exact` is set.
    async fn search_rotation_collection(
        engine: &SstEngine,
        cid: &str,
        collection: &crate::proto::proximadb_v1::Collection,
        query: &[f32],
        metric: DistanceMetric,
        exact: bool,
    ) -> anyhow::Result<Vec<OptimizedSearchRecord>> {
        let mut ctx = approximate_ctx(cid, collection, query, 10, None);
        if exact {
            std::sync::Arc::make_mut(&mut ctx.search_params).search_mode =
                proximadb_search_types::search_params::SearchMode::Exact;
        }
        std::sync::Arc::make_mut(&mut ctx.search_params).distance_metric = Some(metric);
        ctx.metadata.distance_metric = metric;
        engine.search_vectors_unified(&ctx).await
    }

    /// The collection's flushed segments.
    fn flushed_segments(
        collection: &crate::proto::proximadb_v1::Collection,
    ) -> Vec<std::path::PathBuf> {
        use crate::storage::engines::sst::staged_write::StagedSegmentWrite;
        let assignment = collection.storage_assignment.as_ref();
        let root = &assignment.expect("storage assignment").primary_path;
        let root = StagedSegmentWrite::local_path_of(root).expect("a local collection");
        pax_files_under(std::path::Path::new(root))
    }

    /// The collection's one flushed segment: its path and its file name.
    fn flushed_segment(
        collection: &crate::proto::proximadb_v1::Collection,
    ) -> (std::path::PathBuf, String) {
        let segments = flushed_segments(collection);
        assert_eq!(segments.len(), 1, "one flushed segment: {segments:?}");
        let name = segments[0]
            .file_name()
            .expect("a file name")
            .to_string_lossy()
            .into_owned();
        (segments[0].clone(), name)
    }

    /// Records for the legacy-rotation tests: `count` tagged vectors of `dim`.
    fn legacy_rotation_records(
        count: usize,
        dim: usize,
        stride: usize,
    ) -> Vec<proximadb_records::ProximaRecord> {
        (0..count)
            .map(|idx| {
                let vector = (0..dim)
                    .map(|d| ((idx * stride + d * 3) % 97) as f32 * 0.01)
                    .collect();
                half_tagged_record(idx, dim, 1 + (idx % 3) as u64, vector)
            })
            .collect()
    }

    /// Drop what the flush cached of a segment that a test then rewrote, as a
    /// restart would: segments never change, so the engine trusts its copy.
    fn forget_flushed_copy(engine: &SstEngine, segment: &std::path::Path) {
        let cache = engine.segment_invariants_cache.as_deref();
        let path = segment.to_str().expect("a UTF-8 path");
        assert!(cache.expect("cache").get(path).is_some(), "cached at flush");
        cache.expect("cache").invalidate(path);
    }

    /// Flush `records` into a fresh collection `cid` and return the engine, the
    /// collection, its one segment and the query.
    async fn flushed_rotation_collection(
        cid: &str,
        dim: usize,
        records: Vec<proximadb_records::ProximaRecord>,
    ) -> (
        SstEngine,
        crate::proto::proximadb_v1::Collection,
        std::path::PathBuf,
        Vec<f32>,
    ) {
        let (engine, collection) = file_backed_test_engine(cid, dim, Some("pax")).await;
        flush_into(&engine, cid, &collection, records).await;
        let (segment, _) = flushed_segment(&collection);
        let query: Vec<f32> = (0..dim).map(|d| (d * 5 % 97) as f32 * 0.01).collect();
        (engine, collection, segment, query)
    }

    /// What a search over the collection answers, as text: its row count, or
    /// the error as the network surfaces print it, without its chain.
    async fn search_outcome(
        engine: &SstEngine,
        cid: &str,
        collection: &crate::proto::proximadb_v1::Collection,
        query: &[f32],
        metric: DistanceMetric,
        exact: bool,
    ) -> String {
        match search_rotation_collection(engine, cid, collection, query, metric, exact).await {
            Ok(records) => format!("{} rows", records.len()),
            Err(error) => error.to_string(),
        }
    }

    /// An approximate search by each of two metrics: the one the cascade ranks
    /// with, and one it declines so the generic scan answers. With what a segment
    /// this build wrote answers.
    const BOTH_METRICS: [(DistanceMetric, &str); 2] = [
        (DistanceMetric::Euclidean, "10 rows"),
        (DistanceMetric::Manhattan, "10 rows"),
    ];

    /// TD-QTIER-2, the coalesced layout. A segment whose codes carry the legacy
    /// rotation is refused by a search that would rank those codes, and still
    /// answers a search that reads none: an exact request ranks the stored f32
    /// vectors, and a metric the cascade does not rank with is answered by the
    /// generic scan from the same vectors. The seed is rewritten before any
    /// search reads the segment, as when a pre-change segment is first opened;
    /// the same rows, unrewritten, answer through the same engine build.
    #[tokio::test]
    async fn a_legacy_rotation_is_refused_by_approximate_search_in_the_coalesced_layout() {
        let dim = 16usize;
        let records = legacy_rotation_records(240, dim, 7);
        let (control, control_collection, control_segment, query) =
            flushed_rotation_collection("legacy_rotation_control", dim, records.clone()).await;
        assert_eq!(
            std::fs::read(&control_segment).expect("read the segment")[..4],
            b"PXH1"[..],
            "the flushed segment is coalesced"
        );
        for (metric, wanted) in BOTH_METRICS {
            assert_eq!(
                search_outcome(
                    &control,
                    "legacy_rotation_control",
                    &control_collection,
                    &query,
                    metric,
                    false
                )
                .await,
                wanted,
                "{metric:?}, control"
            );
        }

        let cid = "legacy_rotation_coalesced";
        let (legacy, legacy_collection, legacy_segment, _) =
            flushed_rotation_collection(cid, dim, records).await;
        let rewritten = reseed_as_legacy(&legacy_segment);
        assert!(rewritten >= 1, "the segment stores its seed");
        forget_flushed_copy(&legacy, &legacy_segment);
        for (metric, exact, wanted) in [
            (DistanceMetric::Euclidean, true, "10 rows"),
            (DistanceMetric::Manhattan, false, "10 rows"),
        ] {
            assert_eq!(
                search_outcome(&legacy, cid, &legacy_collection, &query, metric, exact).await,
                wanted,
                "{metric:?}, exact = {exact}"
            );
        }
        let outcome = search_outcome(
            &legacy,
            cid,
            &legacy_collection,
            &query,
            DistanceMetric::Euclidean,
            false,
        )
        .await;
        assert!(outcome.contains("re-ingest required"), "{outcome}");
        assert!(
            outcome.contains(
                legacy_segment
                    .file_name()
                    .expect("name")
                    .to_string_lossy()
                    .as_ref()
            ),
            "the error names the segment: {outcome}"
        );
    }

    /// A search whose listing names a segment that a compaction, say on another
    /// server, has replaced since: it answers from the replacement, exact or not.
    #[tokio::test]
    async fn a_search_survives_the_replacement_of_a_segment_it_listed() {
        let dim = 16usize;
        for exact in [false, true] {
            let cid = if exact { "replaced_exact" } else { "replaced" };
            let (engine, collection) = file_backed_test_engine(cid, dim, Some("pax")).await;
            for batch in legacy_rotation_records(480, dim, 7).chunks(240) {
                flush_into(&engine, cid, &collection, batch.to_vec()).await;
            }
            let query: Vec<f32> = (0..dim).map(|d| (d * 5 % 97) as f32 * 0.01).collect();
            let ctx = approximate_ctx(cid, &collection, &query, 10, None);
            let directory = ctx.collection_storage_path().expect("a directory");
            let listed = engine.discover_sstable_files(&directory).await;
            assert_eq!(listed.expect("list").len(), 2, "now in the listing cache");
            for (n, segment) in flushed_segments(&collection).iter().enumerate() {
                let replacement = segment.with_file_name(format!("L1_replacement_{n}.pax"));
                std::fs::rename(segment, replacement).expect("replace");
            }
            let metric = DistanceMetric::Euclidean;
            assert_eq!(
                search_outcome(&engine, cid, &collection, &query, metric, exact).await,
                "10 rows",
                "exact = {exact}"
            );
        }
    }

    /// A segment that is there but cannot be read is an error in every search
    /// mode, at once, and the listing stays cached. One that stays gone from
    /// under every listing (here a link to nothing) ends in an error.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_search_starts_over_only_for_a_segment_that_is_gone() {
        let cases = [
            (false, false, "SST search cannot read segment"),
            (false, true, "SST search cannot read segment"),
            (true, false, "compaction kept replacing the segments"),
        ];
        for (n, (gone, exact, expected)) in cases.into_iter().enumerate() {
            let cid = format!("unread_{n}");
            let (engine, collection) = file_backed_test_engine(&cid, 16, Some("pax")).await;
            for batch in legacy_rotation_records(480, 16, 7).chunks(240) {
                flush_into(&engine, &cid, &collection, batch.to_vec()).await;
            }
            let segment = &flushed_segments(&collection)[0];
            if gone {
                std::fs::remove_file(segment).expect("remove");
                std::os::unix::fs::symlink("nothing", segment).expect("link");
            } else {
                std::fs::write(segment, b"no segment").expect("overwrite");
                forget_flushed_copy(&engine, segment);
            }
            let query = [0.3; 16];
            let metric = DistanceMetric::Euclidean;
            use crate::storage::engines::sst::metrics::UNREADABLE_SEGMENT_SEARCHES;
            // The second time shows that the failure is not remembered as an answer.
            for _ in 0..2 {
                let failures = UNREADABLE_SEGMENT_SEARCHES.get();
                let outcome =
                    search_outcome(&engine, &cid, &collection, &query, metric, exact).await;
                assert!(outcome.contains(expected), "{expected}: {outcome}");
                assert!(UNREADABLE_SEGMENT_SEARCHES.get() > failures, "{expected}");
            }

            let ctx = approximate_ctx(&cid, &collection, &query, 10, None);
            let directory = ctx.collection_storage_path().expect("a directory");
            let identity = engine.filesystem().directory_cache_identity(&directory);
            let key = identity.expect("identity").expect("a cached directory");
            let cache = segment_listing_cache().lock().expect("listing cache");
            assert_eq!(cache.entries.contains_key(&key), !gone, "{expected}");
        }
    }

    /// A compaction whose inputs could not be deleted: they are pending, and its
    /// output is live. No listing may lack both.
    #[tokio::test]
    async fn a_listing_never_lacks_a_retired_segment_and_its_replacement() {
        let cid = "retired";
        let (engine, collection) = file_backed_test_engine(cid, 16, Some("pax")).await;
        flush_into(
            &engine,
            cid,
            &collection,
            legacy_rotation_records(64, 16, 7),
        )
        .await;
        let segment = flushed_segment(&collection).0;
        let ctx = approximate_ctx(cid, &collection, &[0.3; 16], 10, None);
        let directory = ctx.collection_storage_path().expect("a directory");
        let list = || async {
            let files = engine.discover_sstable_files(&directory).await;
            let urls = files.expect("list").into_iter().map(|file| file.url);
            urls.collect::<Vec<_>>()
        };
        let retired = scope_discovery_memo(async {
            let first = list().await;
            assert_eq!(first.len(), 1);
            std::fs::copy(&segment, segment.with_file_name("L1_output.pax")).expect("publish");
            crate::storage::engines::sst::retirement_ledger::mark_pending(&first);
            assert_eq!(list().await, first, "one listing per search");
            first
        })
        .await;
        let next = list().await;
        assert!(
            next.len() == 1 && next[0].ends_with("L1_output.pax"),
            "{next:?}"
        );
        crate::storage::engines::sst::retirement_ledger::mark_drained(&retired);
    }

    /// A lookup by id decodes only the segments whose id map holds the id (item 28).
    /// The rows of the other segment are destroyed here and its id map is not, so a
    /// lookup that decodes it fails.
    #[tokio::test]
    async fn a_lookup_by_id_decodes_only_a_segment_that_holds_the_id() {
        let cid = "key_read";
        let (engine, collection) = file_backed_test_engine(cid, 768, Some("pax")).await;
        let records = legacy_rotation_records(800, 768, 7);
        let (first, second) = records.split_at(400);
        flush_into(&engine, cid, &collection, first.to_vec()).await;
        let other = flushed_segments(&collection)[0].clone();
        flush_into(&engine, cid, &collection, second.to_vec()).await;
        let mut bytes = std::fs::read(&other).expect("segment");
        assert!(
            bytes.len() > 1 << 20,
            "not read whole on sight: {}",
            bytes.len()
        );
        bytes[..64 * 1024].fill(0);
        std::fs::write(&other, bytes).expect("overwrite");
        forget_flushed_copy(&engine, &other);

        let assignment = collection.storage_assignment.as_ref();
        let identity =
            crate::storage::trait_components::path_resolver::typed_identity_from_storage_assignment(
                assignment,
            );
        let base = &assignment.expect("storage assignment").base_location;
        let lookup = |id: String| {
            let ids = [id];
            let (engine, identity) = (&engine, identity.clone());
            async move { engine.point_lookup(cid, base, &ids, identity).await }
        };
        let found = lookup(second[5].oid.clone()).await.expect("lookup");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].oid, second[5].oid);
        assert!(
            lookup("nowhere".to_string())
                .await
                .expect("lookup")
                .is_empty()
        );
        // The segment that does hold the id is read, and its damage is not hidden.
        assert!(lookup(first[5].oid.clone()).await.is_err());
    }

    /// A lookup by id answers what a read of every segment, filtered by the ids, answers:
    /// both copies of an upserted row, a row beside its tombstone, and nothing for an
    /// id that no segment holds. The second pass is answered from the cached id maps.
    #[tokio::test]
    async fn a_lookup_by_id_answers_what_a_full_read_answers() {
        use proximadb_records::ProximaRecord;
        let cid = "key_read_equal";
        let (engine, collection) = file_backed_test_engine(cid, 768, Some("pax")).await;
        let records = legacy_rotation_records(1200, 768, 7);
        let (first, rest) = records.split_at(400);
        let (second, third) = rest.split_at(400);
        let mut second = second.to_vec();
        let mut upserted = first[3].clone();
        upserted.updated_at_ns += 1_000;
        upserted.record_version += 1;
        let mut deleted = first[7].clone();
        deleted.updated_at_ns += 1_000;
        deleted.valid_to_ns = Some(0);
        second.extend([upserted, deleted]);
        flush_into(&engine, cid, &collection, first.to_vec()).await;
        let good = flushed_segments(&collection)[0].clone();
        // One id twice in one file.
        second.push(second[5].clone());
        flush_into(&engine, cid, &collection, second.clone()).await;
        // A third segment in a layout that has no id map, and then a damaged map in the
        // second: both are read whole beside the segment whose map answers.
        let mut raw = collection.clone();
        raw.config.as_mut().expect("config").pax_vector_quant = Some("rawf32".to_string());
        let before = flushed_segments(&collection);
        flush_into(&engine, cid, &raw, third.to_vec()).await;
        let segments = flushed_segments(&collection);
        for segment in &segments {
            assert!(std::fs::metadata(segment).expect("segment").len() > 1 << 20);
        }
        let footer_of = |segment: &std::path::Path| {
            let bytes = std::fs::read(segment).expect("segment");
            proximadb_storage_common::segment_layout::SegmentFooterIndex::locate_in_segment(&bytes)
                .ok()
                .flatten()
        };
        let without_map = segments
            .iter()
            .find(|s| !before.contains(s))
            .expect("third");
        assert!(footer_of(without_map).is_none_or(|footer| footer.opr_len == 0));
        let damaged = before.iter().find(|s| **s != good).expect("second");
        let opr_off = footer_of(damaged).expect("footer").opr_off as usize;
        let mut bytes = std::fs::read(damaged).expect("segment");
        bytes[opr_off + 8] ^= 0xff;
        std::fs::write(damaged, bytes).expect("damage the map");
        forget_flushed_copy(&engine, damaged);

        let assignment = collection.storage_assignment.as_ref();
        let identity =
            crate::storage::trait_components::path_resolver::typed_identity_from_storage_assignment(
                assignment,
            );
        let base = &assignment.expect("storage assignment").base_location;
        let directory = crate::storage::trait_components::path_resolver::collection_data_path_typed(
            base,
            cid,
            crate::storage::trait_components::path_resolver::typed_path_identity(identity.clone()),
        );
        let every = engine
            .read_all_records(cid, Some(&directory))
            .await
            .expect("full read");
        let by_copy = |mut records: Vec<ProximaRecord>| {
            records.sort_by_key(|record| (record.oid.clone(), record.updated_at_ns));
            records
        };
        let of = |ids: &[&ProximaRecord]| -> Vec<String> {
            ids.iter().map(|record| record.oid.clone()).collect()
        };
        let mut mixed = of(&[&first[3], &first[7], &first[11], &second[5]]);
        mixed.extend(["nowhere".to_string(), first[11].oid.clone()]);
        mixed.push(third[9].oid.clone());
        let spread: Vec<String> = records.iter().step_by(37).map(|r| r.oid.clone()).collect();
        for (ids, copies) in [
            (of(&[&first[3]]), Some(2)),
            (of(&[&first[7]]), Some(2)),
            (of(&[&second[5]]), Some(2)),
            (mixed, Some(8)),
            (spread, None),
        ] {
            let expected: Vec<ProximaRecord> = every
                .iter()
                .filter(|record| ids.contains(&record.oid))
                .cloned()
                .collect();
            assert!(
                copies.is_none_or(|copies| copies == expected.len()),
                "{ids:?}"
            );
            let expected = by_copy(expected);
            for pass in 0..2 {
                let found = engine
                    .point_lookup(cid, base, &ids, identity.clone())
                    .await
                    .expect("lookup");
                assert_eq!(by_copy(found), expected, "pass {pass}: {ids:?}");
            }
        }
    }

    /// A segment whose id map had to make room in the cache is still ruled out by the
    /// filter that stays, without a read: here nothing of either segment can be read.
    #[tokio::test]
    async fn a_lookup_by_id_rules_a_segment_out_by_the_filter_that_stays() {
        use crate::storage::engines::sst::oid_resolver_cache::OidResolverCache;
        let cid = "key_read_filter";
        let (mut engine, collection) = file_backed_test_engine(cid, 768, Some("pax")).await;
        // Room for both filters and not for a map beside them: loading the second map
        // drops the first, and its filter stays.
        engine.oid_resolver_cache = Some(Arc::new(OidResolverCache::new(4096)));
        for rows in legacy_rotation_records(800, 768, 7).chunks(400) {
            flush_into(&engine, cid, &collection, rows.to_vec()).await;
        }
        let assignment = collection.storage_assignment.as_ref();
        let identity =
            crate::storage::trait_components::path_resolver::typed_identity_from_storage_assignment(
                assignment,
            );
        let base = &assignment.expect("storage assignment").base_location;
        let ids = ["nowhere".to_string()];
        let lookup = || engine.point_lookup(cid, base, &ids, identity.clone());
        assert!(lookup().await.expect("cold").is_empty());
        for segment in flushed_segments(&collection) {
            std::fs::write(&segment, b"no segment").expect("overwrite");
            forget_flushed_copy(&engine, &segment);
        }
        assert!(lookup().await.expect("from the filters").is_empty());
    }

    /// A segment without a map, or with a damaged one, is asked for it once: the next
    /// lookup sends the requests of a full read and no more.
    #[tokio::test]
    async fn a_lookup_by_id_asks_only_once_for_a_map_that_cannot_be_used() {
        use crate::observability::io_trace;
        let cid = "key_read_no_map";
        let (engine, mut collection) = file_backed_test_engine(cid, 768, Some("pax")).await;
        let records = legacy_rotation_records(800, 768, 7);
        let (first, second) = records.split_at(400);
        flush_into(&engine, cid, &collection, first.to_vec()).await;
        let damaged = flushed_segments(&collection)[0].clone();
        let mut bytes = std::fs::read(&damaged).expect("segment");
        let opr_off =
            proximadb_storage_common::segment_layout::SegmentFooterIndex::locate_in_segment(&bytes)
                .expect("footer")
                .expect("coalesced")
                .opr_off as usize;
        bytes[opr_off + 8] ^= 0xff;
        std::fs::write(&damaged, bytes).expect("damage the map");
        forget_flushed_copy(&engine, &damaged);
        collection.config.as_mut().expect("config").pax_vector_quant = Some("rawf32".to_string());
        flush_into(&engine, cid, &collection, second.to_vec()).await;

        let assignment = collection.storage_assignment.as_ref();
        let identity =
            crate::storage::trait_components::path_resolver::typed_identity_from_storage_assignment(
                assignment,
            );
        let base = &assignment.expect("storage assignment").base_location;
        let directory = crate::storage::trait_components::path_resolver::collection_data_path_typed(
            base,
            cid,
            crate::storage::trait_components::path_resolver::typed_path_identity(identity.clone()),
        );
        let requests = || {
            let trace = io_trace::snapshot().expect("active trace");
            trace.get_ops + trace.range_gets
        };
        let full = io_trace::scope(async {
            engine
                .read_all_records(cid, Some(&directory))
                .await
                .expect("full");
            requests()
        })
        .await;
        let ids = ["nowhere".to_string()];
        let mut sent = Vec::new();
        for _ in 0..2 {
            sent.push(
                io_trace::scope(async {
                    let found = engine.point_lookup(cid, base, &ids, identity.clone());
                    assert!(found.await.expect("lookup").is_empty());
                    requests()
                })
                .await,
            );
        }
        assert!(
            full > 0 && sent[0] > full,
            "the first lookup asks: {sent:?}, full {full}"
        );
        assert_eq!(sent[1], full, "the second lookup asks no more");
    }

    /// A lookup by id whose segments are replaced between its listing and its
    /// first read. Every request takes 100 ms, so 150 ms is between the two.
    #[tokio::test]
    async fn a_lookup_by_id_survives_the_replacement_of_a_segment_it_listed() {
        // SAFETY: nextest runs each test in its own process.
        unsafe { std::env::set_var("PROXIMADB_TEST_FS_LATENCY_MS", "100") };
        let cid = "replaced_lookup";
        let (engine, collection) = file_backed_test_engine(cid, 16, Some("pax")).await;
        let records = legacy_rotation_records(240, 16, 7);
        let ids = [records[5].oid.clone()];
        flush_into(&engine, cid, &collection, records).await;
        let segment = flushed_segment(&collection).0;
        let assignment = collection.storage_assignment.as_ref();
        let identity =
            crate::storage::trait_components::path_resolver::typed_identity_from_storage_assignment(
                assignment,
            );
        let base = &assignment.expect("storage assignment").base_location;
        let (found, ()) = tokio::join!(engine.point_lookup(cid, base, &ids, identity), async {
            tokio::time::sleep(std::time::Duration::from_millis(150)).await;
            let replacement = segment.with_file_name("L1_replacement.pax");
            std::fs::rename(&segment, replacement).expect("replace");
        });
        assert_eq!(found.expect("lookup").len(), 1);
    }

    /// TD-QTIER-2, a collection of which only one segment is legacy: the other
    /// two answer, so a dropped segment would leave a plausible partial result.
    /// Refused by the scan that runs the segments one after another, by the one
    /// that runs them concurrently, on both engine entries, filtered or not.
    #[tokio::test]
    async fn a_legacy_rotation_in_one_of_three_segments_refuses_the_search() {
        let dim = 16usize;
        for (cid, reseeded) in [
            ("legacy_rotation_mixed_control", false),
            ("legacy_rotation_mixed", true),
        ] {
            // Its own engine: a search caches a segment's control data, and the
            // segment has to be rewritten before anything reads it.
            let (engine, collection) = file_backed_test_engine(cid, dim, Some("pax")).await;
            for batch in legacy_rotation_records(720, dim, 7).chunks(240) {
                flush_into(&engine, cid, &collection, batch.to_vec()).await;
            }
            let engine = Arc::new(engine);
            let segments = flushed_segments(&collection);
            assert_eq!(segments.len(), 3, "{segments:?}");
            let query: Vec<f32> = (0..dim).map(|d| (d * 5 % 97) as f32 * 0.01).collect();
            let legacy = segments[1]
                .file_name()
                .expect("a file name")
                .to_string_lossy()
                .into_owned();

            if reseeded {
                assert!(reseed_as_legacy(&segments[1]) >= 1);
                forget_flushed_copy(&engine, &segments[1]);
            }
            for degree in ["1", "4"] {
                // SAFETY: nextest runs each test in its own process.
                unsafe { std::env::set_var("PROXIMADB_SEARCH_PARALLEL_FILES", degree) };
                for filter in [None, Some(half_is_one())] {
                    let ctx = approximate_ctx(cid, &collection, &query, 10, filter.clone());
                    for (entry, answer) in [
                        ("unified", engine.search_vectors_unified(&ctx).await),
                        ("arc", engine.clone().search_vectors_unified_arc(&ctx).await),
                    ] {
                        let case = format!(
                            "{entry}, degree {degree}, filtered {}, reseeded {reseeded}",
                            filter.is_some()
                        );
                        match answer {
                            Ok(rows) => {
                                assert!(!reseeded, "{case}: answered {} rows", rows.len());
                                assert_eq!(rows.len(), 10, "{case}");
                            }
                            Err(error) => {
                                let error = error.to_string();
                                assert!(
                                    reseeded
                                        && error.contains("re-ingest required")
                                        && error.contains(&legacy),
                                    "{case}: {error}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// A collection as a restart leaves it: 240 rows in one in-block segment, and
    /// an in-memory index that holds the 20 the WAL replayed. With its records
    /// and an approximate search that uses the index.
    #[cfg(feature = "axis")]
    async fn collection_with_a_partial_index(
        cid: &str,
        f32_tier: bool,
    ) -> (
        SstEngine,
        std::path::PathBuf,
        Vec<proximadb_records::ProximaRecord>,
        crate::storage::traits::StorageQueryContext,
    ) {
        partly_indexed_collection(cid, f32_tier, 240).await
    }

    /// [`collection_with_a_partial_index`] of `count` rows; the index holds 20.
    async fn partly_indexed_collection(
        cid: &str,
        f32_tier: bool,
        count: usize,
    ) -> (
        SstEngine,
        std::path::PathBuf,
        Vec<proximadb_records::ProximaRecord>,
        crate::storage::traits::StorageQueryContext,
    ) {
        in_block_rabitq_with_f32_tier();
        if !f32_tier {
            // SAFETY: nextest runs each test in its own process.
            unsafe { std::env::set_var("PROXIMADB_PAX_F32_TIER", "0") };
        }
        crate::storage::engines::sst::core::set_sst_axis_manager(Arc::new(
            crate::index::axis::management::manager::AxisManager::new(
                proximadb_index_types::AxisConfig::default(),
            )
            .await
            .expect("an index manager"),
        ));
        let dim = 16usize;
        let records = legacy_rotation_records(count, dim, 11);
        let (engine, collection, segment, query) =
            flushed_rotation_collection(cid, dim, records.clone()).await;
        engine
            .axis_manager()
            .expect("an index manager")
            .handle_flushed_vectors(cid, records[..20].to_vec(), Vec::new())
            .await
            .expect("seed the index as the WAL replay does");
        let mut ctx = approximate_ctx(cid, &collection, &query, 10, None);
        ctx.metadata.use_axis_indexes = true;
        (engine, segment, records, ctx)
    }

    /// TD-QTIER-2, a collection served by an in-memory index: after a restart
    /// the index holds what the WAL replayed and is rebuilt from the segments.
    /// When a segment cannot be rebuilt the search says so; it used to answer
    /// with the replayed rows only.
    #[cfg(feature = "axis")]
    #[tokio::test]
    async fn a_legacy_rotation_is_refused_when_the_in_memory_index_is_rebuilt() {
        let (engine, segment, _, ctx) =
            collection_with_a_partial_index("legacy_rotation_axis", true).await;
        assert!(reseed_as_legacy(&segment) >= 1, "the block stores its seed");
        // Together, so that all but one arrive while the rebuild runs: a query
        // that finds one running gets its outcome, not the replayed rows.
        let answers =
            futures::future::join_all((0..8).map(|_| engine.search_vectors_unified(&ctx))).await;
        for (n, answer) in answers.into_iter().enumerate() {
            let outcome = match answer {
                Ok(rows) => format!("{} rows", rows.len()),
                Err(error) => error.to_string(),
            };
            assert!(
                outcome.contains("cannot be indexed") && outcome.contains("re-ingest required"),
                "query {n}: {outcome}"
            );
        }
    }

    /// TD-SEARCH-5: the index is not rebuilt from segments that hold no exact
    /// vectors. The search then reads the segments; it used to answer with the
    /// rows the index happened to hold.
    #[cfg(feature = "axis")]
    #[tokio::test]
    async fn an_index_that_cannot_be_rebuilt_does_not_answer_for_the_segments() {
        let (engine, segment, records, mut ctx) =
            collection_with_a_partial_index("axis_coarse_segments", false).await;
        let found = |rows: Vec<OptimizedSearchRecord>| -> Vec<String> {
            rows.into_iter().map(|row| row.id).collect()
        };
        let with_index = found(engine.search_vectors_unified(&ctx).await.unwrap());
        ctx.metadata.use_axis_indexes = false;
        let from_segments = found(engine.search_vectors_unified(&ctx).await.unwrap());
        assert!(
            from_segments
                .iter()
                .any(|id| !records[..20].iter().any(|indexed| &indexed.oid == id)),
            "the segments hold nearer rows than the index: {from_segments:?}"
        );
        assert_eq!(with_index, from_segments);

        let storage_url = ctx.collection_storage_path().expect("storage path");
        let files = engine.discover_sstable_files(&storage_url).await.unwrap();
        std::fs::remove_file(segment).unwrap();
        assert!(
            engine
                .all_segments_coarse_rabitq_pax_without_f32_tier(&storage_url, &files)
                .await,
            "known from the first query, without a read"
        );
    }

    /// A rebuild reads the segments in name order, where a compacted segment
    /// (`L1_…`) comes after the newer flush (`L0_…`).
    #[cfg(feature = "axis")]
    #[tokio::test]
    async fn a_rebuilt_index_holds_the_newest_copy_when_it_is_read_first() {
        assert_a_rebuild_keeps_the_newest_copy("axis_newest_first", "L1_compacted.pax").await;
    }

    #[cfg(feature = "axis")]
    #[tokio::test]
    async fn a_rebuilt_index_holds_the_newest_copy_when_it_is_read_last() {
        assert_a_rebuild_keeps_the_newest_copy("axis_newest_last", "L0_0.pax").await;
    }

    /// `older` names the segment that holds the row's older copy.
    #[cfg(feature = "axis")]
    async fn assert_a_rebuild_keeps_the_newest_copy(cid: &str, older: &str) {
        let (engine, segment, records, mut ctx) = partly_indexed_collection(cid, true, 24).await;
        std::fs::rename(&segment, segment.with_file_name(older)).unwrap();
        // Few rows, so that the graph drops no link and finds each of them
        // (TD-HNSW-1).
        let query: Vec<f32> = (0..16).map(|d| [1.0, -1.0][d % 2]).collect();
        ctx = approximate_ctx(cid, &ctx.collection, &query, 10, None);
        ctx.metadata.use_axis_indexes = true;
        let mut moved = records[22].clone();
        moved.embeddings = vec![proximadb_records::EmbeddingCell::new_fp32(
            "",
            "dense",
            query.len() as u32,
            query,
        )];
        moved.record_version += 1;
        moved.updated_at_ns = moved
            .updated_at_ns
            .max(proximadb_kernel::time::now_unix_ns())
            + 1;
        flush_into(&engine, cid, &ctx.collection, vec![moved.clone()]).await;
        let storage_url = ctx.collection_storage_path().expect("storage path");
        invalidate_segment_listing_cache(engine.filesystem(), &storage_url);
        let files = engine.discover_sstable_files(&storage_url).await.unwrap();
        let segments: Vec<&str> = files.iter().map(|file| file.url.as_str()).collect();
        assert_eq!(segments.len(), 2, "{segments:?}");

        let rows = engine.search_vectors_unified(&ctx).await.unwrap();
        let axis = engine.axis_manager().expect("an index manager");
        assert!(axis.segment_coverage(cid, &segments).await.is_some());
        let found: Vec<_> = rows.iter().map(|row| (&row.id, row.score)).collect();
        assert_eq!(rows[0].id, moved.oid, "it moved onto the query: {found:?}");
    }

    /// An Arrow segment is not read by the rebuild, so it is never covered.
    #[cfg(feature = "axis")]
    #[tokio::test]
    async fn an_index_does_not_cover_an_arrow_segment() {
        let cid = "axis_arrow_segment";
        let (engine, segment, _, ctx) = collection_with_a_partial_index(cid, true).await;
        std::fs::write(segment.with_file_name("L0_old.arrow"), b"unread").unwrap();
        let storage_url = ctx.collection_storage_path().expect("storage path");
        invalidate_segment_listing_cache(engine.filesystem(), &storage_url);
        let files = engine.discover_sstable_files(&storage_url).await.unwrap();
        assert_eq!(files.len(), 2);
        let coverage = engine.ensure_axis_index_from_sst(cid, &storage_url).await;
        assert_eq!(coverage.unwrap(), None);
    }

    /// TD-SEARCH-5: an index cleared while it was being queried may have
    /// answered without the cleared rows, so its answer is not used.
    #[cfg(feature = "axis")]
    #[tokio::test]
    async fn an_index_cleared_under_a_query_does_not_answer_it() {
        let (engine, _, records, ctx) =
            collection_with_a_partial_index("axis_cleared_under_query", true).await;
        let indexed = |id: &String| records[..20].iter().any(|record| &record.oid == id);
        let cid = ctx.metadata.collection_id.as_str();
        let storage_url = ctx.collection_storage_path().expect("storage path");
        let query = ctx.search_params.vector.clone().expect("a query vector");
        let axis = engine.axis_manager().expect("an index manager");
        let files = engine.discover_sstable_files(&storage_url).await.unwrap();
        let segments: Vec<&str> = files.iter().map(|file| file.url.as_str()).collect();
        assert_eq!(axis.segment_coverage(cid, &segments).await, None, "cleared");
        let covered_before_the_query = 1;
        let ids: Vec<String> = engine
            .execute_orchestrated_search(
                &ctx,
                cid,
                &storage_url,
                &query,
                10,
                DistanceMetric::Euclidean,
                None,
                covered_before_the_query,
            )
            .await
            .unwrap()
            .into_iter()
            .map(|row| row.id)
            .collect();
        assert!(!ids.iter().all(indexed), "only indexed rows: {ids:?}");
    }

    /// Segments that hold superseded versions count more rows than the index
    /// counts ids. The index is rebuilt over them once; after that a query
    /// neither rebuilds it nor waits for a rebuild, until the segments change or
    /// the index loses rows.
    #[cfg(feature = "axis")]
    #[tokio::test]
    async fn an_index_rebuilt_over_superseded_rows_is_not_rebuilt_again() {
        let cid = "axis_coverage_superseded";
        let (engine, _, records, ctx) = collection_with_a_partial_index(cid, true).await;
        flush_into(&engine, cid, &ctx.collection, records[..40].to_vec()).await;
        let axis = engine.axis_manager().expect("an index manager");
        assert!(
            axis.registered_vector_count(cid).await < 240,
            "the index starts partial"
        );
        assert_eq!(engine.search_vectors_unified(&ctx).await.unwrap().len(), 10);
        assert_eq!(
            axis.registered_vector_count(cid).await,
            240,
            "the rebuild indexed every id once; the segments hold 280 rows"
        );

        // With a rebuild held open, a query that wants one is still waiting.
        let AxisRebuildTurn::Run(held) = axis_rebuild_turn(cid).await else {
            panic!("no rebuild is running");
        };
        let patience = std::time::Duration::from_secs(5);
        let covered = tokio::time::timeout(patience, engine.search_vectors_unified(&ctx)).await;
        assert!(covered.is_ok(), "a covered index is searched at once");

        flush_into(&engine, cid, &ctx.collection, records[..10].to_vec()).await;
        let mut changed = Box::pin(engine.search_vectors_unified(&ctx));
        assert!(
            tokio::time::timeout(patience, changed.as_mut())
                .await
                .is_err(),
            "new segments are not covered by the old rebuild"
        );
        drop(held);
        assert_eq!(changed.await.unwrap().len(), 10);

        // A cleared index is rebuilt over the same segments.
        axis.as_any()
            .downcast_ref::<crate::index::axis::management::manager::AxisManager>()
            .expect("the index manager")
            .clear_collection_vectors(cid)
            .await
            .unwrap();
        let AxisRebuildTurn::Run(_held) = axis_rebuild_turn(cid).await else {
            panic!("no rebuild is running");
        };
        assert!(
            tokio::time::timeout(patience, engine.search_vectors_unified(&ctx))
                .await
                .is_err(),
            "a cleared index is not covered"
        );
    }

    /// A rebuild whose query is cancelled leaves no outcome; the query waiting
    /// for it takes the rebuild over instead of waiting for ever or searching
    /// the partial index.
    #[tokio::test]
    async fn a_waiting_query_takes_over_a_cancelled_index_rebuild() {
        let cid = "axis_rebuild_takeover";
        let AxisRebuildTurn::Run(first) = axis_rebuild_turn(cid).await else {
            panic!("nothing else rebuilds this collection");
        };
        let mut waiting = Box::pin(axis_rebuild_turn(cid));
        assert!(
            futures::poll!(waiting.as_mut()).is_pending(),
            "a second query waits while the rebuild runs"
        );
        drop(first);
        let AxisRebuildTurn::Run(second) = waiting.await else {
            panic!("a cancelled rebuild has no outcome to share");
        };
        let mut waiting = Box::pin(axis_rebuild_turn(cid));
        assert!(futures::poll!(waiting.as_mut()).is_pending());
        second.finish(&Ok(()));
        assert!(matches!(waiting.await, AxisRebuildTurn::Finished(Ok(()))));
        assert!(
            matches!(axis_rebuild_turn(cid).await, AxisRebuildTurn::Run(_)),
            "an outcome is not remembered: the next query may rebuild"
        );
    }

    /// Write segments in the legacy in-block layout, with an exact tier.
    fn in_block_rabitq_with_f32_tier() {
        // SAFETY: nextest runs each test in its own process.
        unsafe {
            std::env::set_var("PROXIMADB_PAX_COALESCED_RABITQ", "0");
            std::env::set_var("PROXIMADB_PAX_VECTOR_QUANT", "rabitq");
            std::env::set_var("PROXIMADB_PAX_F32_TIER", "1");
        }
    }

    /// TD-QTIER-2, the legacy in-block layout. The cascade declines it, so every
    /// approximate search takes the generic scan, which cannot rebuild these
    /// records and returns that to the caller. The search used to drop the
    /// segment and answer with no row.
    #[tokio::test]
    async fn a_legacy_rotation_is_refused_by_approximate_search_in_the_in_block_layout() {
        in_block_rabitq_with_f32_tier();
        let dim = 16usize;
        let records = legacy_rotation_records(240, dim, 11);
        let (control, control_collection, control_segment, query) =
            flushed_rotation_collection("legacy_rotation_control_in_block", dim, records.clone())
                .await;
        assert_eq!(
            std::fs::read(&control_segment).expect("read the segment")[..4],
            b"PBLK"[..],
            "the flushed segment uses the in-block layout"
        );
        for (metric, wanted) in BOTH_METRICS {
            assert_eq!(
                search_outcome(
                    &control,
                    "legacy_rotation_control_in_block",
                    &control_collection,
                    &query,
                    metric,
                    false
                )
                .await,
                wanted,
                "{metric:?}, control"
            );
        }

        let cid = "legacy_rotation_in_block";
        let (legacy, legacy_collection, legacy_segment, _) =
            flushed_rotation_collection(cid, dim, records).await;
        let rewritten = reseed_as_legacy(&legacy_segment);
        assert!(rewritten >= 1, "the block stores its seed");
        for (metric, _) in BOTH_METRICS {
            let outcome =
                search_outcome(&legacy, cid, &legacy_collection, &query, metric, false).await;
            assert!(
                outcome.contains("re-ingest required"),
                "{metric:?}: {outcome}"
            );
            assert!(
                outcome.contains(
                    legacy_segment
                        .file_name()
                        .expect("name")
                        .to_string_lossy()
                        .as_ref()
                ),
                "{metric:?}, the error names the segment: {outcome}"
            );
        }
        let exact = search_outcome(
            &legacy,
            cid,
            &legacy_collection,
            &query,
            DistanceMetric::Euclidean,
            true,
        )
        .await;
        assert!(
            exact.contains("re-ingest required") && !exact.contains("pax_f32_tier"),
            "an exact request is told what to do, not to enable a tier: {exact}"
        );
    }

    /// O1 parity oracle: rehydrating only the merged winners returns exactly
    /// the per-segment path's results (ids, scores, metadata, persisted
    /// versions), filtered and unfiltered, across several segments; and it
    /// reads no Region-D OID ranges at all.
    #[tokio::test]
    async fn deferred_rehydrate_matches_per_segment() {
        use crate::storage::engines::sst::segment_format::CacheTier;

        let dim = 16usize;
        let cid = "deferred_rehydrate";
        let (engine, collection) = file_backed_test_engine(cid, dim, None).await;
        // Three flushes -> three segments, so each query merges S x k'.
        for batch in 0..3usize {
            let recs = (batch * 80..batch * 80 + 80)
                .map(|idx| {
                    let vector = (0..dim)
                        .map(|j| ((idx * 7 + j * 3) % 97) as f32 * 0.01)
                        .collect();
                    half_tagged_record(idx, dim, 1 + (idx % 3) as u64, vector)
                })
                .collect();
            flush_into(&engine, cid, &collection, recs).await;
        }
        let engine = Arc::new(engine);
        let query: Vec<f32> = (0..dim).map(|j| (j * 5 % 97) as f32 * 0.01).collect();
        type Seen = Vec<(String, f32, Option<String>, String, Option<u32>)>;
        let summarize = |results: &[OptimizedSearchRecord]| -> Seen {
            results
                .iter()
                .map(|r| {
                    let mut meta: Vec<String> = r
                        .metadata
                        .iter()
                        .map(|(k, v)| format!("{k}={v:?}"))
                        .collect();
                    meta.sort();
                    (
                        r.id.clone(),
                        r.score,
                        r.vector_id.clone(),
                        meta.join(","),
                        r.version,
                    )
                })
                .collect()
        };
        for filter in [None, Some(half_is_one())] {
            let ctx = approximate_ctx(cid, &collection, &query, 30, filter.clone());
            // Both search entry points: the REST/service path
            // (`search_vectors_unified` -> `fallback_to_direct_search`) and
            // the coordinator path (`search_vectors_unified_arc`).
            for arc_entry in [false, true] {
                let mut runs = Vec::new();
                for gate in ["0", "1"] {
                    // SAFETY: nextest process-per-test isolation.
                    unsafe { std::env::set_var("PROXIMADB_PAX_READ_DEFERRED_REHYDRATE", gate) };
                    let (results, snap) = crate::observability::io_trace::scope(async {
                        let results = if arc_entry {
                            engine.clone().search_vectors_unified_arc(&ctx).await
                        } else {
                            engine.search_vectors_unified(&ctx).await
                        }
                        .unwrap();
                        (results, crate::observability::io_trace::snapshot())
                    })
                    .await;
                    runs.push((summarize(&results), snap.expect("io_trace scope")));
                }
                let (per_segment, per_segment_io) = &runs[0];
                let (deferred, deferred_io) = &runs[1];
                let at = format!("filter={filter:?} arc_entry={arc_entry}");
                assert!(per_segment.len() >= 10, "{at}: hits {per_segment:?}");
                assert_eq!(deferred, per_segment, "{at}: deferred == per-segment");
                assert!(
                    deferred.iter().all(|(id, ..)| !id.starts_with('\u{0}')),
                    "{at}: no placeholder escapes"
                );
                assert!(
                    per_segment_io.tier_get_ops[CacheTier::ResultPayload as usize] > 0,
                    "{at}: the per-segment path resolves OIDs from Region D"
                );
                assert_eq!(
                    deferred_io.tier_get_ops[CacheTier::ResultPayload as usize],
                    0,
                    "{at}: deferred reads no Region-D OID ranges: {:?}",
                    deferred_io.tier_get_ops
                );
                assert!(
                    deferred_io.tier_get_ops[CacheTier::Rehydrate as usize] > 0,
                    "{at}: deferred rehydrates the winners"
                );
            }
        }
    }

    /// ADR-104 D7, mode 3. SQ8 keeps one affine scale per segment, so rows one
    /// step apart reconstruct to points that invert their true order: on an
    /// axis spanning 0..=1000 the step is about 3.92, `r0` (500.5) and ten
    /// decoys (501.4 to 501.6) quantize to 501.96, and `r1` (504) to 505.88. A
    /// query at 503 is nearest to `r1` as it is, and SQ8 ranks ten decoys ahead
    /// of it. An untagged collection therefore never sees `r1`; a collection
    /// tagged `pax_rerank_polish:4` keeps its best 4·k, re-scores them from the
    /// exact tier and returns the brute-force top-10 — reading the exact rows
    /// under the polish's own tier and rehydrating only the winners.
    #[tokio::test]
    async fn an_exact_polish_returns_the_exact_order_from_the_best_c_times_k() {
        use crate::storage::engines::sst::segment_format::CacheTier;

        let dim = 16usize;
        let cid = "exact_polish";
        let (engine, mut polished) = file_backed_test_engine(cid, dim, Some("pax")).await;
        let on_axis = |first: f32, second: f32| -> Vec<f32> {
            let mut vector = vec![0.0; dim];
            vector[0] = first;
            vector[1] = second;
            vector
        };
        // (row, vector): the pair SQ8 inverts, the range-setter, the decoys,
        // and rows whose codes and distances are all distinct.
        let mut rows: Vec<(usize, Vec<f32>)> = vec![
            (0, on_axis(500.5, 0.0)),
            (1, on_axis(504.0, 0.0)),
            (2, vec![1000.0; dim]),
        ];
        for decoy in 0..10usize {
            rows.push((3 + decoy, on_axis(501.6 - 0.02 * decoy as f32, 0.0)));
        }
        for step in 0..23usize {
            rows.push((
                13 + step,
                on_axis(
                    30.0 + 10.0 * step as f32,
                    if step % 3 == 0 { 30.0 } else { 0.0 },
                ),
            ));
        }
        for step in 0..22usize {
            rows.push((36 + step, on_axis(560.0 + 20.0 * step as f32, 0.0)));
        }
        let records: Vec<proximadb_records::ProximaRecord> = rows
            .iter()
            .map(|&(row, ref vector)| half_tagged_record(row, dim, 1, vector.clone()))
            .collect();
        flush_into(&engine, cid, &polished, records).await;
        let query = on_axis(503.0, 0.0);

        // The oracle: the exact top-10 by squared L2, ties by row.
        let brute_force = || -> Vec<String> {
            let mut order: Vec<(usize, f32)> = rows
                .iter()
                .map(|&(row, ref vector)| {
                    let distance: f32 = vector
                        .iter()
                        .zip(&query)
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum();
                    (row, distance)
                })
                .collect();
            order.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
            order
                .into_iter()
                .take(10)
                .map(|(row, _)| format!("r{row}"))
                .collect()
        };
        assert_eq!(
            brute_force()[..3],
            ["r1", "r3", "r4"],
            "the exact order starts with r1 and the nearest decoys"
        );

        async fn top(
            engine: &SstEngine,
            cid: &str,
            collection: &crate::proto::proximadb_v1::Collection,
            query: &[f32],
            metric: DistanceMetric,
        ) -> (
            Vec<String>,
            [u64; crate::observability::io_trace::PAX_TIER_COUNT],
        ) {
            let mut ctx = approximate_ctx(cid, collection, query, 10, None);
            std::sync::Arc::make_mut(&mut ctx.search_params).distance_metric = Some(metric);
            ctx.metadata.distance_metric = metric;
            crate::observability::io_trace::scope(async {
                let results = engine.search_vectors_unified(&ctx).await.unwrap();
                let trace = crate::observability::io_trace::snapshot().expect("io_trace scope");
                (
                    results.into_iter().map(|record| record.id).collect(),
                    trace.tier_get_ops,
                )
            })
            .await
        }

        // The control: SQ8's order. `r0` (which ties with the decoys as SQ8
        // sees them) and the decoys, rows 3 to 12, fill the top ten; `r1`
        // never reaches it.
        let (sq8, sq8_tiers) =
            top(&engine, cid, &polished, &query, DistanceMetric::Euclidean).await;
        assert_eq!(sq8.len(), 10, "{sq8:?}");
        let row_of = |id: &String| id.trim_start_matches('r').parse::<usize>().ok();
        assert!(
            sq8.iter()
                .all(|id| row_of(id).is_some_and(|row| row == 0 || (3..13).contains(&row))),
            "the control is the SQ8 order, r0 and the decoys ahead of r1: {sq8:?}"
        );
        assert!(
            sq8.iter().filter(|id| id.as_str() != "r0").count() >= 9,
            "at least nine decoys: {sq8:?}"
        );
        assert_eq!(sq8_tiers[CacheTier::Polish as usize], 0);

        let (dot, dot_tiers) =
            top(&engine, cid, &polished, &query, DistanceMetric::DotProduct).await;
        assert!(dot_tiers[CacheTier::Rehydrate as usize] > 0);
        polished
            .config
            .as_mut()
            .expect("collection config")
            .tags
            .push("pax_rerank_polish:4".to_string());
        let (exact, exact_tiers) =
            top(&engine, cid, &polished, &query, DistanceMetric::Euclidean).await;
        assert_eq!(
            exact,
            brute_force(),
            "the polished order is the exact order"
        );
        assert!(
            exact_tiers[CacheTier::Polish as usize] > 0,
            "the polish reads its rows under its own tier: {exact_tiers:?}"
        );
        assert_eq!(
            exact_tiers[CacheTier::ResultPayload as usize],
            0,
            "a polished query still defers the OID resolve: {exact_tiers:?}"
        );
        assert!(
            exact_tiers[CacheTier::Rehydrate as usize] > 0,
            "the winners are rehydrated: {exact_tiers:?}"
        );

        let (tagged_dot, tagged_dot_tiers) =
            top(&engine, cid, &polished, &query, DistanceMetric::DotProduct).await;
        assert_eq!(
            tagged_dot, dot,
            "dot product uses the same ordering with the tag"
        );
        assert_eq!(tagged_dot_tiers[CacheTier::Polish as usize], 0);
    }

    /// ADR-030 / TD-158: the SST `ComputeMsGuard` records elapsed compute to the
    /// active per-query I/O trace on drop, under the engine label — so the
    /// billing observer can attribute KRU to "sst". No-op outside a scope.
    #[tokio::test]
    async fn compute_ms_guard_records_to_active_io_trace() {
        use crate::observability::io_trace;
        let snap = io_trace::scope(async {
            {
                let _g = ComputeMsGuard::new("sst");
                tokio::time::sleep(std::time::Duration::from_millis(2)).await;
            } // guard drops here → records elapsed into the active trace
            io_trace::snapshot()
        })
        .await
        .expect("snapshot inside an active io_trace scope");
        assert!(
            snap.compute_ms.contains_key("sst"),
            "guard must record compute under the 'sst' engine label, got {:?}",
            snap.compute_ms
        );
        assert!(
            snap.total_compute_ms() >= 1,
            "elapsed compute must be >= 1ms after a 2ms sleep, got {}",
            snap.total_compute_ms()
        );
    }

    #[tokio::test]
    async fn test_parse_storage_url() {
        let engine = create_test_engine().await;

        // Test valid storage URL
        let (base, collection) = engine
            .parse_storage_url("file:///data/collections/test_collection")
            .unwrap();
        assert_eq!(base, "file:///data/collections");
        assert_eq!(collection, "test_collection");

        // Test invalid storage URL
        assert!(engine.parse_storage_url("invalid_url").is_err());
    }

    #[tokio::test]
    async fn pax_centroid_classification_does_not_probe_object() {
        let engine = create_test_engine().await;
        let missing_pax = "file:///definitely-missing/segment.pax";
        assert!(
            engine
                .load_sst_header_centroid(missing_pax)
                .await
                .unwrap()
                .is_none(),
            "PAX carries its partition model in A0 and must not pay an SST1 magic GET"
        );

        let missing_legacy = "file:///definitely-missing/segment.sst";
        assert!(
            engine
                .load_sst_header_centroid(missing_legacy)
                .await
                .is_err(),
            "unknown/legacy paths must retain the mixed-format magic sniff"
        );
    }

    /// TD-SEAM-11: the Adaptive exact gate reads a PAX segment's row count and
    /// exact-f32 authority from its footer (cached per immutable object), so a
    /// small collection WITH the f32 tier can take the exact scan, while a
    /// lossy (RaBitQ/SQ8-only) segment keeps the whole collection on the cascade.
    #[tokio::test]
    async fn pax_footer_facts_report_rows_and_exact_authority() {
        use crate::storage::engines::sst::segment_format::write_pax_segment_with_f32_tier;
        use proximadb_records::{EmbeddingCell, ProximaRecord};
        // Coalesced RaBitQ layout (the default write), env-pinned like the
        // segment_format tests.
        unsafe { std::env::set_var("PROXIMADB_PAX_COALESCED_RABITQ", "1") };
        let rec = |oid: &str, v: Vec<f32>| {
            let mut r = ProximaRecord {
                oid: oid.into(),
                tenant_id: "t".into(),
                ..Default::default()
            };
            r.embeddings
                .push(EmbeddingCell::new_fp32("", "dense", v.len() as u32, v));
            r
        };
        let records: Vec<_> = (0..5)
            .map(|i| rec(&format!("r{i}"), vec![i as f32, 1.0, -1.0, 0.5]))
            .collect();
        let dir = tempfile::tempdir().unwrap();
        let engine = create_test_engine().await;
        for (name, f32_tier) in [("exact.pax", true), ("lossy.pax", false)] {
            let path = dir.path().join(name);
            write_pax_segment_with_f32_tier(
                &path,
                &records,
                "col",
                1,
                proximadb_block_format::VectorQuant::RaBitQ,
                f32_tier,
                None,
                None,
            )
            .unwrap();
            let url = format!("file://{}", path.display());
            let facts = engine
                .pax_footer_facts(&url, None)
                .await
                .expect("coalesced footer facts");
            assert_eq!(facts.row_count, 5, "{name}");
            assert_eq!(facts.exact_authority, f32_tier, "{name}");
            // Served from the cache once read (the object is immutable).
            assert_eq!(PAX_FOOTER_FACTS.get(&url).map(|f| *f), Some(facts));
        }
    }

    // ---- TD-PAXMETA-1 (ADR-098 D2): collection-level facts from the segment
    // directory ----

    /// One test collection: an engine over a counting factory, `n_segments`
    /// segments — one trained (covered entry) plus untrained flush-layout
    /// segments (uncovered entries with zero-encoded keys), all carrying the
    /// exact-f32 tier so the Adaptive count arm sees `Rows` — and a published
    /// directory. Returns the engine, GET counters, the storage URL and the
    /// discovered files.
    async fn directory_facts_arm(
        id: &str,
        n_segments: usize,
    ) -> (
        SstEngine,
        std::sync::Arc<proximadb_storage_filesystem_types::counting::GetCounters>,
        String,
        Vec<DiscoveredSstFile>,
    ) {
        use crate::storage::engines::sst::centroid_directory_publisher::publish_centroid_directory;
        use crate::storage::engines::sst::segment_format::write_pax_segment_compacted;
        use crate::storage::persistence::filesystem::FilesystemConfig;
        use proximadb_records::{EmbeddingCell, ProximaRecord};

        const DIM: usize = 16;
        const ROWS: usize = 300;
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path().to_str().unwrap().to_string();
        // Keep the directory for the engine's lifetime (the engine and the
        // discovered URLs outlive this function).
        std::mem::forget(temp);
        let mut fs_config = FilesystemConfig::default();
        fs_config.default_fs = Some(format!("file://{base}"));
        let counters = std::sync::Arc::new(
            proximadb_storage_filesystem_types::counting::GetCounters::default(),
        );
        let mut factory = FilesystemFactory::create(fs_config).await.unwrap();
        factory.set_test_get_counters(std::sync::Arc::clone(&counters));
        let engine = SstEngine::new_with_config(
            SstConfig::default(),
            std::sync::Arc::new(factory),
            std::sync::Arc::new(UnifiedDistanceCompute::default()),
        )
        .await
        .unwrap();
        let collection = crate::proto::proximadb_v1::Collection {
            id: id.into(),
            config: Some(crate::proto::proximadb_v1::CollectionConfig {
                name: id.into(),
                dimension: DIM as u32,
                tags: vec!["compaction:off".into()],
                ..Default::default()
            }),
            storage_assignment: Some(crate::proto::proximadb_v1::StorageAssignment {
                base_location: base,
                ..Default::default()
            }),
            ..Default::default()
        };
        let ctx = StorageQueryContext::new(
            std::sync::Arc::new(crate::core::search::SearchParams::default()),
            std::sync::Arc::new(collection),
        );
        let storage_url = ctx.collection_storage_path().unwrap();
        tokio::fs::create_dir_all(&storage_url).await.unwrap();
        let records = |seed: usize| -> Vec<ProximaRecord> {
            (0..ROWS)
                .map(|i| {
                    let mut r = ProximaRecord {
                        oid: format!("s{seed}-{i}"),
                        record_version: 1,
                        ..Default::default()
                    };
                    r.embeddings.push(EmbeddingCell::new_fp32(
                        "",
                        "dense",
                        DIM as u32,
                        (0..DIM)
                            .map(|d| ((((i + seed) * 131 + d * 17) % 251) as f32) * 0.01)
                            .collect(),
                    ));
                    r
                })
                .collect()
        };
        for s in 0..n_segments {
            let path_buf = std::path::PathBuf::from(format!("{storage_url}/seg-{s}.pax"));
            let path = path_buf.as_path();
            if s == 0 {
                // Trained + exact tier: a COVERED directory entry with a key.
                write_pax_segment_compacted(
                    path,
                    &records(s),
                    id,
                    1,
                    proximadb_block_format::VectorQuant::RaBitQ,
                    proximadb_block_format::VectorQuant::Sq8,
                    true,
                    Some(16 * 1024),
                    None,
                )
                .unwrap();
            } else {
                // Untrained flush layout + exact tier: an UNCOVERED entry
                // carrying a zero-encoded key.
                crate::storage::engines::sst::segment_format::write_pax_segment_with_f32_tier(
                    path,
                    &records(s),
                    id,
                    1,
                    proximadb_block_format::VectorQuant::RaBitQ,
                    true,
                    None,
                    None,
                )
                .unwrap();
            }
        }
        let fs = engine.filesystem().get_filesystem(&storage_url).unwrap();
        assert_eq!(
            publish_centroid_directory(fs.as_ref(), &storage_url)
                .await
                .unwrap(),
            Some(1)
        );
        let files = engine.discover_sstable_files(&storage_url).await.unwrap();
        assert_eq!(files.len(), n_segments);
        // Steady state: the directory generation is loaded once per
        // collection, not per question — pre-warm it outside the measurement.
        crate::storage::engines::sst::centroid_directory_reader::load_directory(
            fs.as_ref(),
            &storage_url,
        )
        .await
        .expect("published directory loads");
        (engine, counters, storage_url, files)
    }

    /// TD-PAXMETA-1 (ADR-098 D2): with a valid directory, the collection-level
    /// questions (`segment_vector_count`, the coarse-RaBitQ guard) are answered with ZERO per-segment GETs, and the
    /// answers equal the footer path's. The coarse-RaBitQ parity is pinned
    /// directly against the byte predicate on the same segments' bytes.
    #[tokio::test]
    #[serial_test::serial]
    async fn directory_facts_answer_collection_questions_with_zero_gets() {
        // SAFETY: nextest runs each test in its own process; #[serial] keeps
        // the gate world private in the shared `cargo test --lib` process.
        unsafe {
            std::env::set_var("PROXIMADB_PAX_COALESCED_RABITQ", "1");
            std::env::set_var("PROXIMADB_PAX_WRITE_A0_TRAIN", "1");
            std::env::set_var("PROXIMADB_IVF_K", "4");
            std::env::set_var("PROXIMADB_PAX_WRITE_DIRECTORY_DECODE_KEYS", "1");
            std::env::set_var("PROXIMADB_PAX_READ_DIRECTORY_DECODE_KEYS", "1");
            std::env::set_var("PROXIMADB_PAX_READ_CENTROID_DIRECTORY", "1");
        }
        let (engine, counters, storage_url, files) = directory_facts_arm("dir-facts", 3).await;
        let before = counters.total_gets();

        // The coarse-RaBitQ guard's byte predicate, pinned on the same
        // segments the directory answers for: every segment here records the
        // exact f32 tier, and the byte path returns false for each — exactly
        // what the directory path returns without the read.
        for file in &files {
            let fs = engine.filesystem().get_filesystem(&file.url).unwrap();
            let bytes = fs.read_resident(&file.url).await.unwrap();
            assert!(
                !crate::storage::engines::sst::segment_format::pax_segment_is_coarse_rabitq_without_f32_tier(&bytes),
                "parity premise: the byte predicate is false for exact-tier {}",
                file.url
            );
        }
        let parity_reads = counters.total_gets() - before;

        let count = engine.segment_vector_count(&storage_url).await;
        let coarse = engine
            .all_segments_coarse_rabitq_pax_without_f32_tier(&storage_url, &files)
            .await;
        let measured_gets = counters.total_gets() - before - parity_reads;
        println!("PAXMETA directory_valid collection_question_gets={measured_gets}");

        assert_eq!(
            count, 900,
            "3 segments × 300 rows, every one exact-authority"
        );
        assert!(!coarse, "same answer as the byte predicate");
        assert_eq!(
            measured_gets, 0,
            "a valid directory answers collection-level questions with zero GETs"
        );

        // Negative control for the master READ kill-switch: with
        // PROXIMADB_PAX_READ_CENTROID_DIRECTORY off the same valid directory
        // is ignored, the count goes back to per-segment reads, and
        // the answer is unchanged. SAFETY: nextest runs each test in its own
        // process; restored below.
        unsafe { std::env::set_var("PROXIMADB_PAX_READ_CENTROID_DIRECTORY", "0") };
        let before_off = counters.total_gets();
        let count_off = engine.segment_vector_count(&storage_url).await;
        let off_gets = counters.total_gets() - before_off;
        unsafe { std::env::remove_var("PROXIMADB_PAX_READ_CENTROID_DIRECTORY") };
        assert_eq!(count_off, 900, "same answer without the directory");
        assert!(
            off_gets > 0,
            "master read kill-switch off: the directory must not serve ({off_gets} GETs)"
        );
    }

    /// Negative control: an entry whose key records an ETag the listing does
    /// not report (the object was rewritten) is NOT trusted — the consumers
    /// fall back to today's footer/whole-object reads, and the answers are
    /// unchanged.
    #[tokio::test]
    #[serial_test::serial]
    async fn stale_directory_entries_fall_back_to_footer_reads() {
        // SAFETY: see the test above.
        unsafe {
            std::env::set_var("PROXIMADB_PAX_COALESCED_RABITQ", "1");
            std::env::set_var("PROXIMADB_PAX_WRITE_A0_TRAIN", "1");
            std::env::set_var("PROXIMADB_IVF_K", "4");
            std::env::set_var("PROXIMADB_PAX_WRITE_DIRECTORY_DECODE_KEYS", "1");
            std::env::set_var("PROXIMADB_PAX_READ_DIRECTORY_DECODE_KEYS", "1");
            std::env::set_var("PROXIMADB_PAX_READ_CENTROID_DIRECTORY", "1");
        }
        let (engine, counters, storage_url, _arm_files) = directory_facts_arm("dir-stale", 2).await;
        // Plant generation 2 whose keys record an ETag ("rewritten") the local
        // listing never reports.
        let fs = engine.filesystem().get_filesystem(&storage_url).unwrap();
        let gen1 =
            crate::storage::engines::sst::centroid_directory_publisher::load_newest_directory(
                fs.as_ref(),
                &storage_url,
            )
            .await
            .unwrap();
        let mut planted = gen1.clone();
        planted.generation = 2;
        for segment in &mut planted.segments {
            if let Some(key) = segment.decode_key.as_mut() {
                key.object_etag = Some("rewritten".into());
            }
        }
        let url = format!(
            "{storage_url}/{}",
            proximadb_storage_common::centroid_directory::object_name(2)
        );
        fs.write_if_absent(&url, &planted.to_bytes().unwrap(), None)
            .await
            .unwrap();
        // A fresh discovery (the flush/compaction publish paths retire the
        // cached listing the same way) notices generation 2; the readers load it.
        invalidate_segment_listing_cache(engine.filesystem(), &storage_url);
        engine.discover_sstable_files(&storage_url).await.unwrap();
        crate::storage::engines::sst::centroid_directory_reader::load_directory(
            fs.as_ref(),
            &storage_url,
        )
        .await
        .expect("planted generation loads");

        let before = counters.total_gets();
        let count = engine.segment_vector_count(&storage_url).await;
        let gets = counters.total_gets() - before;
        println!("PAXMETA directory_stale fallback_gets={gets}");
        assert_eq!(count, 600, "the fallback still counts every row");
        assert!(
            gets > 0,
            "stale entries are not trusted: the footer path runs ({gets} GETs)"
        );
    }

    /// No directory at all: today's behavior, byte for byte — the footer
    /// reads happen and the answers are the same.
    #[tokio::test]
    #[serial_test::serial]
    async fn no_directory_keeps_the_footer_path() {
        // SAFETY: see the tests above.
        unsafe {
            std::env::set_var("PROXIMADB_PAX_COALESCED_RABITQ", "1");
            std::env::set_var("PROXIMADB_PAX_WRITE_A0_TRAIN", "1");
            std::env::set_var("PROXIMADB_IVF_K", "4");
            std::env::remove_var("PROXIMADB_PAX_WRITE_DIRECTORY_DECODE_KEYS");
            std::env::set_var("PROXIMADB_PAX_READ_DIRECTORY_DECODE_KEYS", "1");
            std::env::set_var("PROXIMADB_PAX_READ_CENTROID_DIRECTORY", "1");
        }
        // Build the arm, then delete the directory object before measuring.
        let (engine, counters, storage_url, _arm_files) = directory_facts_arm("dir-none", 2).await;
        let fs = engine.filesystem().get_filesystem(&storage_url).unwrap();
        fs.delete(&format!(
            "{storage_url}/{}",
            proximadb_storage_common::centroid_directory::object_name(1)
        ))
        .await
        .unwrap();
        // A fresh discovery sees no directory and forgets the loaded one.
        invalidate_segment_listing_cache(engine.filesystem(), &storage_url);
        engine.discover_sstable_files(&storage_url).await.unwrap();

        let before = counters.total_gets();
        let count = engine.segment_vector_count(&storage_url).await;
        let gets = counters.total_gets() - before;
        println!("PAXMETA no_directory segment_vector_count_gets={gets}");
        assert_eq!(count, 600);
        assert_eq!(gets, 4, "two footer reads (prefix + footer) per segment");
    }

    #[tokio::test]
    async fn pax_count_classification_does_not_probe_object() {
        let engine = create_test_engine().await;
        let missing_pax = "file:///definitely-missing/segment.pax";
        assert!(
            engine
                .legacy_sst_entry_count(missing_pax)
                .await
                .unwrap()
                .is_none(),
            "PAX has no legacy SST1 count and must not pay a magic GET"
        );

        let missing_legacy = "file:///definitely-missing/segment.sst";
        assert!(
            engine.legacy_sst_entry_count(missing_legacy).await.is_err(),
            "unknown/legacy count paths must retain the mixed-format magic sniff"
        );
    }

    #[tokio::test]
    async fn test_filter_search_results() {
        let engine = create_test_engine().await;
        let mut results = vec![
            create_test_search_result("id1", vec![1.0, 2.0], 0.5),
            create_test_search_result("id2", vec![3.0, 4.0], 0.3),
        ];

        // Test removing vectors
        engine.filter_search_results(&mut results, false, true);
        assert!(results[0].vector.is_none());
        assert!(results[1].vector.is_none());

        // Test removing metadata
        let mut results = vec![create_test_search_result("id1", vec![1.0, 2.0], 0.5)];
        engine.filter_search_results(&mut results, true, false);
        assert!(results[0].metadata.is_empty());
    }

    async fn create_test_engine() -> SstEngine {
        let config = SstConfig::default();
        let filesystem_config =
            crate::storage::persistence::filesystem::FilesystemConfig::default();
        let filesystem = Arc::new(FilesystemFactory::create(filesystem_config).await.unwrap());
        let distance_compute = Arc::new(UnifiedDistanceCompute::default());

        SstEngine::new_with_config(config, filesystem, distance_compute)
            .await
            .unwrap()
    }

    fn create_test_search_result(id: &str, values: Vec<f32>, score: f32) -> OptimizedSearchRecord {
        let mut record = OptimizedSearchRecord::default();
        record.id = id.to_string();
        record.score = score;
        record.vector = Some(Arc::new(values));
        record.metadata = {
            let mut metadata = HashMap::new();
            metadata.insert(
                "test_key".to_string(),
                ProximaValue::String("test_value".to_string()),
            );
            metadata
        };
        record
    }

    // ---- ADR-028 index_policy → exact-scan budget resolution ----

    use crate::proto::proximadb_v1::IndexPolicy;

    #[test]
    fn resolve_budget_none_uses_storage_class_default() {
        let (budget, pin_exact) = resolve_exact_budget(None);
        assert_eq!(budget, EXACT_SCAN_MAX_BYTES);
        assert!(!pin_exact);
    }

    #[test]
    fn resolve_budget_mode_exact_pins_exact() {
        let p = IndexPolicy {
            mode: "Exact".to_string(),
            ..Default::default()
        };
        let (_, pin_exact) = resolve_exact_budget(Some(&p));
        assert!(pin_exact, "mode=exact must pin exact regardless of N");
    }

    #[test]
    fn resolve_budget_nonzero_override_wins() {
        let p = IndexPolicy {
            mode: "auto".to_string(),
            byte_budget: 8 * 1024 * 1024,
            ..Default::default()
        };
        let (budget, pin_exact) = resolve_exact_budget(Some(&p));
        assert_eq!(budget, 8 * 1024 * 1024);
        assert!(!pin_exact);
    }

    #[test]
    fn resolve_budget_zero_override_falls_back_to_default() {
        let p = IndexPolicy {
            mode: "auto".to_string(),
            byte_budget: 0,
            ..Default::default()
        };
        let (budget, _) = resolve_exact_budget(Some(&p));
        assert_eq!(budget, EXACT_SCAN_MAX_BYTES);
    }

    /// A collection whose `IndexPolicy` names a multiplier and a probe count (`0` for
    /// either means it names none).
    fn collection_with_shortlist(
        multiplier: u32,
        coarse_nprobe: u32,
    ) -> std::sync::Arc<crate::proto::proximadb_v1::Collection> {
        std::sync::Arc::new(crate::proto::proximadb_v1::Collection {
            config: Some(crate::proto::proximadb_v1::CollectionConfig {
                index_policy: Some(IndexPolicy {
                    mode: "auto".to_string(),
                    nprobe: coarse_nprobe,
                    shortlist_multiplier: multiplier,
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        })
    }

    fn query(
        collection: std::sync::Arc<crate::proto::proximadb_v1::Collection>,
        search_mode: crate::core::search::SearchMode,
        shortlist_multiplier: Option<u32>,
    ) -> StorageQueryContext {
        StorageQueryContext::new(
            std::sync::Arc::new(crate::core::search::SearchParams {
                search_mode,
                shortlist_multiplier,
                ..Default::default()
            }),
            collection,
        )
    }

    fn count(named: Option<std::num::NonZeroU32>) -> Option<u32> {
        named.map(std::num::NonZeroU32::get)
    }

    #[test]
    fn shortlist_policy_takes_the_request_then_the_collection_then_the_engine() {
        use crate::core::search::SearchMode;
        let named = collection_with_shortlist(20, 8);

        let from_collection =
            shortlist_policy_for(&query(named.clone(), SearchMode::default(), None));
        assert_eq!(from_collection.source_for(10).to_string(), "collection");
        assert_eq!(from_collection.pool_for(10, 20_000), 200);
        assert_eq!(count(from_collection.coarse_nprobe()), Some(8));

        let from_request = shortlist_policy_for(&query(named, SearchMode::default(), Some(5)));
        assert_eq!(from_request.source_for(10).to_string(), "request");
        assert_eq!(from_request.pool_for(10, 20_000), 50);
        assert_eq!(
            count(from_request.coarse_nprobe()),
            Some(8),
            "the collection's count stands when the request names none"
        );
    }

    #[test]
    fn a_wire_zero_names_nothing_and_the_approximate_mode_is_a_probe_count() {
        use crate::core::search::SearchMode;
        let bare = collection_with_shortlist(0, 0);

        let zero = shortlist_policy_for(&query(bare.clone(), SearchMode::default(), Some(0)));
        assert_eq!(zero, ShortlistPolicy::LEGACY);
        assert!(
            matches!(
                zero.source_for(10),
                crate::storage::engines::sst::shortlist_policy::ShortlistSource::Environment
                    | crate::storage::engines::sst::shortlist_policy::ShortlistSource::Formula
            ),
            "an unnamed pool is the formula or an environment override of it"
        );

        let approximate = shortlist_policy_for(&query(
            bare,
            SearchMode::Approximate { nprobe: Some(16) },
            None,
        ));
        assert_eq!(count(approximate.coarse_nprobe()), Some(16));
        assert_eq!(approximate.multiplier(), None);
    }

    #[test]
    fn exact_prune_contract_blocks_every_pax_cascade_entry() {
        let approximate = crate::core::search::BlockPruneConfig::default();
        assert!(SstEngine::should_try_pax_cascade(
            "segment.pax",
            DistanceMetric::Euclidean,
            &approximate,
        ));

        let exact = crate::core::search::BlockPruneConfig {
            force_exact: true,
            ..Default::default()
        };
        for metric in [
            DistanceMetric::Euclidean,
            DistanceMetric::Cosine,
            DistanceMetric::DotProduct,
        ] {
            assert!(
                !SstEngine::should_try_pax_cascade("segment.pax", metric, &exact),
                "force_exact must dominate every ANN-compatible metric"
            );
        }
    }

    #[test]
    fn adaptive_route_resolved_exact_rewrites_every_pruning_control() {
        let caller = crate::core::search::SearchParams {
            search_mode: crate::core::search::SearchMode::Adaptive { threshold: 10_000 },
            block_prune: crate::core::search::BlockPruneConfig {
                force_exact: false,
                ..Default::default()
            },
            ..Default::default()
        };
        let effective = SstEngine::force_exact_params(&caller);
        assert!(matches!(
            effective.search_mode,
            crate::core::search::SearchMode::Exact
        ));
        assert!(effective.block_prune.force_exact);
        assert!(matches!(
            caller.search_mode,
            crate::core::search::SearchMode::Adaptive { .. }
        ));
        assert!(
            !caller.block_prune.force_exact,
            "caller intent stays immutable"
        );
    }

    // ---- TD-ANNPRUNE-1: the header-centroid prune requires complete
    // ranking input. Before the fix, the 0.0 pushed for an unresolved file
    // (no centroid / dimension mismatch / read error) sorted as
    // closest-possible: an all-PAX collection tied at 0.0 and take(nprobe)
    // kept an input-order lottery, and a mixed collection ranked every PAX
    // file ahead of every genuinely-ranked legacy one. ----

    /// Minimal SST1 file bytes carrying a header centroid, for the
    /// fully-resolved positive test. Layout mirrors `load_sst_header_centroid`:
    /// `SST1` + LE u32 header_len + bincode(SstableHeader).
    fn sst1_bytes_with_centroid(centroid: &[f32]) -> Vec<u8> {
        use crate::storage::engines::sst::SstableHeader;
        use crate::storage::engines::sst::readers::sst_query_engine::sstable_header_fixture::sstable_header;
        let header = SstableHeader {
            max_distance_to_centroid: Some(1.0),
            ..sstable_header(1, Some(centroid.to_vec()))
        };
        let body = bincode::serialize(&header).expect("SstableHeader must serialize for the test");
        let mut bytes = Vec::with_capacity(8 + body.len());
        bytes.extend_from_slice(b"SST1");
        bytes.extend_from_slice(&(body.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&body);
        bytes
    }

    async fn prune_test_engine()
    -> anyhow::Result<(crate::storage::engines::sst::SstEngine, tempfile::TempDir)> {
        use crate::storage::engines::sst::{SstConfig, SstEngine};
        use crate::storage::persistence::filesystem::FilesystemFactory;
        use proximadb_distance_kernel::engine::UnifiedDistanceCompute;
        use std::sync::Arc;

        let filesystem = Arc::new(FilesystemFactory::create(Default::default()).await?);
        let distance_compute = Arc::new(UnifiedDistanceCompute::default());
        let engine =
            SstEngine::new_with_config(SstConfig::default(), filesystem, distance_compute).await?;
        Ok((engine, tempfile::tempdir()?))
    }

    async fn prune_call(
        engine: &crate::storage::engines::sst::SstEngine,
        storage_url: &str,
    ) -> anyhow::Result<Vec<DiscoveredSstFile>> {
        use crate::core::search::{BlockPruneConfig, SearchMode};
        use proximadb_distance_kernel::DistanceMetric;

        // > MIN_FILES_FOR_PRUNING (10) files, Approximate with an explicit
        // nprobe < file count, so every guard above the resolution check
        // passes and the prune decision is reached.
        Ok(engine
            .discover_sstable_files_with_centroid_pruning(
                storage_url,
                &[1.0, 0.0, 0.0, 0.0],
                DistanceMetric::Euclidean,
                &SearchMode::Approximate { nprobe: Some(3) },
                &BlockPruneConfig {
                    force_exact: false,
                    ..Default::default()
                },
            )
            .await?)
    }

    /// All-PAX: every file resolves `Ok(None)` (the `.pax` suffix fast
    /// path), so resolved == 0 and the prune MUST be refused — all files
    /// returned. Before TD-ANNPRUNE-1 this kept an arbitrary 3.
    #[tokio::test]
    async fn all_pax_files_are_never_pruned_by_header_centroids() -> anyhow::Result<()> {
        let (engine, dir) = prune_test_engine().await?;
        for i in 0..12 {
            std::fs::write(dir.path().join(format!("L0_{i:03}.pax")), b"")?;
        }
        let url = format!("file://{}", dir.path().display());
        let selected = prune_call(&engine, &url).await?;
        assert_eq!(
            selected.len(),
            12,
            "an all-PAX collection cannot be ranked by header centroids; the prune must be refused"
        );
        Ok(())
    }

    /// Mixed PAX + unparseable-legacy: still not fully resolved, so the
    /// prune is refused. (The strongest pre-fix failure was a MIX of PAX
    /// and ranked files: the PAX 0.0s evicted the best-ranked legacy files.)
    #[tokio::test]
    async fn mixed_unresolved_files_are_never_pruned() -> anyhow::Result<()> {
        let (engine, dir) = prune_test_engine().await?;
        for i in 0..6 {
            std::fs::write(dir.path().join(format!("L0_p{i:03}.pax")), b"")?;
            // Valid SST1 headers — genuinely ranked files.
            std::fs::write(
                dir.path().join(format!("L0_s{i:03}.sst")),
                sst1_bytes_with_centroid(&[1.0, 0.0, 0.0, 0.0]),
            )?;
        }
        let url = format!("file://{}", dir.path().display());
        let selected = prune_call(&engine, &url).await?;
        assert_eq!(
            selected.len(),
            12,
            "a partially-resolved file set must not be pruned: unresolved 0.0s sort ahead of real distances and evict ranked files"
        );
        Ok(())
    }

    /// Dimension mismatch: a valid SST1 header whose centroid length differs
    /// from the query's is unrankable (the pre-fix 0.0 push ranked it
    /// closest-possible). One such file among ranked files refuses the prune
    /// (#2439 review F5: this branch of the guard was untested).
    #[tokio::test]
    async fn dimension_mismatch_files_are_never_pruned() -> anyhow::Result<()> {
        let (engine, dir) = prune_test_engine().await?;
        for i in 0..11 {
            std::fs::write(
                dir.path().join(format!("L0_{i:03}.sst")),
                sst1_bytes_with_centroid(&[1.0, (i as f32) * 0.1, 0.0, 0.0]),
            )?;
        }
        // The 12th carries a 3-dim centroid against a 4-dim query.
        std::fs::write(
            dir.path().join("L0_mismatch.sst"),
            sst1_bytes_with_centroid(&[1.0, 0.5, 0.0]),
        )?;
        let url = format!("file://{}", dir.path().display());
        let selected = prune_call(&engine, &url).await?;
        assert_eq!(
            selected.len(),
            12,
            "a dimension-mismatched centroid cannot be ranked against the query; the prune must be refused"
        );
        Ok(())
    }

    /// A truncated non-PAX segment (crash-created 0-7 byte .sst) must flow
    /// into the unresolved branch, not panic on the header-prefix slice —
    /// the pre-fix code indexed header_prefix[0..4] unconditionally
    /// (#2439 review F1; regression test for the length guard).
    #[tokio::test]
    async fn truncated_legacy_file_does_not_panic_and_refuses_prune() -> anyhow::Result<()> {
        let (engine, dir) = prune_test_engine().await?;
        for i in 0..11 {
            std::fs::write(
                dir.path().join(format!("L0_{i:03}.sst")),
                sst1_bytes_with_centroid(&[1.0, (i as f32) * 0.1, 0.0, 0.0]),
            )?;
        }
        // 3 bytes: shorter than the 8-byte magic+length prefix.
        std::fs::write(dir.path().join("L0_trunc.sst"), b"SST")?;
        let url = format!("file://{}", dir.path().display());
        let selected = prune_call(&engine, &url).await?;
        assert_eq!(
            selected.len(),
            12,
            "a truncated segment resolves no centroid; the prune must be refused, not panic"
        );
        Ok(())
    }

    /// Fully-resolved: the prune still works where it is honest. Guards
    /// against overcorrection — 12 valid SST1 headers, nprobe 3, expect 3.
    #[tokio::test]
    async fn fully_resolved_files_still_prune() -> anyhow::Result<()> {
        let (engine, dir) = prune_test_engine().await?;
        for i in 0..12 {
            let centroid = [1.0, (i as f32) * 0.1, 0.0, 0.0];
            std::fs::write(
                dir.path().join(format!("L0_{i:03}.sst")),
                sst1_bytes_with_centroid(&centroid),
            )?;
        }
        let url = format!("file://{}", dir.path().display());
        let selected = prune_call(&engine, &url).await?;
        assert_eq!(
            selected.len(),
            3,
            "a fully-resolved file set must still prune to nprobe"
        );
        Ok(())
    }

    #[cfg(feature = "axis")]
    #[tokio::test]
    async fn use_orchestrated_search_declines_strict_security_and_non_conjunctive_filters()
    -> anyhow::Result<()> {
        use proximadb_filter_expression::{ComparisonOperator, FilterExpression};

        let (engine, _dir) = prune_test_engine().await?;
        let axis_mgr = crate::index::axis::management::manager::AxisManager::new(
            proximadb_index_types::AxisConfig::default(),
        )
        .await?;
        crate::storage::engines::sst::core::set_sst_axis_manager(Arc::new(axis_mgr));
        assert!(engine.axis_manager().is_some());

        let eq = |val: &str| FilterExpression::Comparison {
            field: "dept".to_string(),
            operator: ComparisonOperator::Equals,
            value: serde_json::Value::String(val.to_string()),
        };

        let make_ctx = |filter: Option<FilterExpression>,
                        strict_security: Option<FilterExpression>| {
            let params = Arc::new(proximadb_search_types::search_params::UnifiedSearchParams {
                filter_expression: filter,
                strict_security_filter: strict_security,
                ..Default::default()
            });
            let mut ctx = crate::storage::traits::StorageQueryContext::new(
                params,
                Arc::new(proximadb_proto::proximadb_v1::Collection::default()),
            );
            ctx.metadata.use_axis_indexes = true;
            ctx
        };

        assert!(engine.use_orchestrated_search(&make_ctx(None, None)));
        assert!(engine.use_orchestrated_search(&make_ctx(Some(eq("eng")), None)));
        assert!(engine.use_orchestrated_search(&make_ctx(
            Some(FilterExpression::And(vec![eq("eng"), eq("ops")])),
            None
        )));
        assert!(
            !engine.use_orchestrated_search(&make_ctx(
                Some(FilterExpression::Or(vec![eq("eng"), eq("ops")])),
                None
            )),
            "Or filter must skip AXIS orchestration"
        );
        assert!(
            !engine.use_orchestrated_search(&make_ctx(
                Some(FilterExpression::Not(Box::new(eq("hr")))),
                None
            )),
            "Not filter must skip AXIS orchestration"
        );
        assert!(
            !engine.use_orchestrated_search(&make_ctx(Some(eq("eng")), Some(eq("eng")))),
            "strict_security_filter must skip AXIS orchestration even with conjunctive filter"
        );
        assert!(
            !engine.use_orchestrated_search(&make_ctx(None, Some(eq("eng")))),
            "strict_security_filter alone must skip AXIS orchestration"
        );
        Ok(())
    }
}

#[cfg(test)]
mod record_field_filter_tests {
    use super::*;
    use crate::storage::engines::core::formats::proximablocks::ProximaDataBlock;
    use proximadb_records::test_support::two_records_with_a_vector as two_records;

    /// A filtered field, the value asked, and how many of [`two_records`] it keeps for a
    /// collection that `t1` owns.
    const ID_AND_TENANT_CASES: [(&str, &str, usize); 3] = [
        ("id", "b", 1),
        ("tenant_id", "t1", 2),
        ("tenant_id", "t9", 0),
    ];

    #[test]
    fn a_scored_row_reads_the_record_s_own_id() {
        let compute = proximadb_distance_kernel::engine::UnifiedDistanceCompute::default();
        // `id` is the record's own; `tenant_id` is the owner the scorer was given.
        for (field, value, expected) in ID_AND_TENANT_CASES {
            let filter = proximadb_filter_expression::FilterExpression::equals(
                field,
                serde_json::json!(value),
            );
            let kept: Vec<String> = two_records()
                .iter()
                .filter_map(|record| {
                    SstEngine::score_filtered_record(
                        record,
                        &[1.0, 0.0],
                        Some(&filter),
                        None,
                        &compute,
                        DistanceMetric::Cosine,
                        &crate::core::search::sql_value_filter::FilterContext::owned_by("t1"),
                    )
                })
                .map(|hit| hit.id)
                .collect();
            assert_eq!(kept.len(), expected, "{field}={value}: {kept:?}");
            assert!(field != "id" || kept == [value], "{kept:?}");
        }
    }

    #[tokio::test]
    async fn a_block_search_reads_the_record_s_own_id() {
        use crate::storage::engines::core::formats::proximablocks::sst_io_layer::{
            SharedSstFormatReader, SstMmapStrategy,
        };
        use crate::storage::persistence::filesystem::{FilesystemConfig, FilesystemFactory};
        let factory = std::sync::Arc::new(
            FilesystemFactory::create(FilesystemConfig::default())
                .await
                .expect("filesystem factory"),
        );
        let reader = SharedSstFormatReader::new(
            factory.clone(),
            SstMmapStrategy {
                always_mmap: Vec::new(),
                conditional_mmap: Vec::new(),
                never_mmap: Vec::new(),
            },
            factory.get_filesystem("file://").expect("local filesystem"),
            "c".to_string(),
        );
        let blocks = [ProximaDataBlock::new(two_records(), Default::default())];
        // `id` is the record's own; `tenant_id` is the owner the search was given.
        for (field, value, expected) in ID_AND_TENANT_CASES {
            let filter = proximadb_filter_expression::FilterExpression::equals(
                field,
                serde_json::json!(value),
            );
            let hits = reader
                .search_blocks_with_predicate(
                    &blocks,
                    &[1.0, 0.0],
                    Some(&filter),
                    10,
                    DistanceMetric::Cosine,
                    &proximadb_distance_kernel::engine::UnifiedDistanceCompute::default(),
                    &crate::core::search::sql_value_filter::FilterContext::owned_by("t1"),
                )
                .await
                .expect("the search");
            let ids: Vec<String> = hits.into_iter().map(|hit| hit.id).collect();
            assert_eq!(ids.len(), expected, "{field}={value}: {ids:?}");
            assert!(field != "id" || ids == [value], "{ids:?}");
        }
    }
}
