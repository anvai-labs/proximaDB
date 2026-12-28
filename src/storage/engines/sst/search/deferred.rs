//! O1: resolve OIDs and rehydrate records after the cross-segment merge.
//!
//! Each coalesced segment's cascade returns its top-k′ rows. The engine merge
//! (`BoundedPriorityQueue`, score-only) keeps k′ of the S×k′, so resolving
//! OIDs and rehydrating records per segment, before the merge, paid for
//! (S−1)×k′ rows that were then discarded. Here a cascade returns only
//! `(position, distance)`; this table hands out placeholder records with the
//! same scores, the unchanged merge picks the winners, and only the winners
//! are rehydrated — grouped per segment, in parallel. The OID comes from the
//! rehydrated record.
//!
//! The merge sees exactly the scores it saw before, in the same insertion
//! order, so it selects the same rows. Any failure to resolve a winner is a
//! [`DeferredResolveError`]; the caller then re-runs the search on the
//! per-segment path, so a placeholder never reaches a caller.
//!
//! Under an exact final polish (ADR-104 D7, mode 3; `crate::storage::engines::sst::exact_polish`)
//! the merge keeps `c·k` rows instead of `k`, and before the winners are rehydrated
//! those rows are re-scored from the exact tier and cut to `k`: the cascade returns its
//! best `c·k` per segment, and only the `k` that survive the polish are rehydrated.
//!
//! Debugging: `RUST_LOG=proximadb::sst::deferred=debug` logs, per query, the
//! candidates deferred, the winners and segments resolved with timings, and
//! every failure. The `proximadb_pax_deferred_*` counters meter the same in
//! production (candidates − winners = rows never rehydrated).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use futures::future::join_all;
use proximadb_distance_kernel::DistanceMetric;
use proximadb_distance_kernel::engine::SimilarityResult;
use tracing::debug;

use crate::core::search::results::OptimizedSearchRecord;
use crate::proto::proximadb_v1::Collection;
use crate::storage::engines::sst::SstEngine;
use crate::storage::engines::sst::centroid_directory_reader::DirectoryChoice;
use crate::storage::engines::sst::exact_polish::{self, ExactPolish};
use crate::storage::engines::sst::segment_format::CascadeHit;

/// The tracing target of the deferred path.
pub(crate) const TRACE_TARGET: &str = "proximadb::sst::deferred";

// O1 kill switch: `PROXIMADB_PAX_READ_DEFERRED_REHYDRATE=0|off|false|no`
// resolves OIDs per segment before the merge, as before.
proximadb_config::env_kill_switch! {
    /// O1 deferred rehydration kill-switch; default ON.
    pub(crate) fn deferred_rehydrate_enabled() { gate: "PROXIMADB_PAX_READ_DEFERRED_REHYDRATE", default: true }
}

/// A fresh deferred table when O1 is on (`None` otherwise), carrying the
/// query's polish when the collection names one, and logging the query's
/// deferral mode. A polish needs the deferred path — there is no merged
/// shortlist to re-score without it — so with O1 switched off the tag names
/// nothing.
pub(crate) fn maybe_new(
    collection_id: &str,
    k: usize,
    collection: &Collection,
    query: &[f32],
    metric: DistanceMetric,
) -> Option<std::sync::Arc<DeferredRehydrate>> {
    // The shared result pipeline orders by scores of 24 bits. Large inner products
    // that differ little have the same score, so they can tie at the cut.
    let polish_factor = match metric {
        DistanceMetric::Euclidean | DistanceMetric::Cosine => {
            exact_polish::factor_for_collection(collection)
                .filter(|&factor| exact_polish::fits_query(k, factor, query.len()))
        }
        _ => None,
    };
    let table = deferred_rehydrate_enabled().then(|| {
        std::sync::Arc::new(DeferredRehydrate {
            polish: polish_factor.map(|factor| ExactPolish::new(factor, k, query, metric)),
            ..DeferredRehydrate::new()
        })
    });
    tracing::debug!(
        target: TRACE_TARGET,
        collection_id,
        deferred = table.is_some(),
        k,
        polish_factor,
        "vector search: deferred rehydrate mode"
    );
    table
}

/// Rows the cross-segment merge keeps for a query with this table (or none):
/// `k`, or `c·k` when the merged rows are re-scored by a polish.
pub(crate) fn merge_capacity(deferred: Option<&DeferredRehydrate>, k: usize) -> usize {
    ExactPolish::merge_capacity(k, deferred.and_then(DeferredRehydrate::polish_factor))
}

/// Whether `error` is a resolve failure a deferred attempt may retry on.
pub(crate) fn retry_due(retryable: bool, error: &anyhow::Error) -> bool {
    retryable && error.downcast_ref::<DeferredResolveError>().is_some()
}

/// Meter and log a deferred retry (a persistently bad block then shows up as
/// a climbing counter and doubled latency, not silence).
pub(crate) fn note_retry(collection_id: &str, error: &anyhow::Error) {
    crate::storage::engines::sst::metrics::PAX_DEFERRED_REHYDRATE_RETRIES.inc();
    tracing::warn!(
        target: TRACE_TARGET,
        collection_id,
        error = %error,
        "deferred rehydrate failed; re-running per segment"
    );
}

/// A deferred winner could not be resolved; the search must be re-run on the
/// per-segment path.
#[derive(Debug)]
pub(crate) struct DeferredResolveError(pub String);

impl std::fmt::Display for DeferredResolveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "deferred rehydrate: {}", self.0)
    }
}

impl std::error::Error for DeferredResolveError {}

/// One query's deferred cascade candidates.
pub(crate) struct DeferredRehydrate {
    /// Per-query placeholder-id prefix. It starts with NUL and carries a
    /// process-unique counter, and every placeholder must resolve to a table
    /// entry, so a real record id is never mistaken for one.
    prefix: String,
    hits: Mutex<Vec<(String, u32)>>,
    /// The ids, by segment, of the rows that [`Self::resolve_with_versions`] has read.
    resolved: Mutex<HashMap<String, HashSet<String>>>,
    /// The query's exact final polish, when the collection names one.
    polish: Option<ExactPolish>,
}

impl DeferredRehydrate {
    pub(crate) fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self {
            prefix: format!(
                "\u{0}pax-deferred-{}:",
                NEXT.fetch_add(1, Ordering::Relaxed)
            ),
            hits: Mutex::new(Vec::new()),
            resolved: Mutex::default(),
            polish: None,
        }
    }

    /// The polish factor `c` of a query carrying a polish; its cascade returns
    /// `c·k` rows per segment instead of `k`.
    pub(crate) fn polish_factor(&self) -> Option<u32> {
        self.polish.as_ref().map(ExactPolish::factor)
    }

    /// Whether the resolved records carry this segment's copy of a row; a segment holds one.
    pub(crate) fn has_resolved(&self, path: &str, id: &str) -> bool {
        let resolved = self.resolved.lock().unwrap_or_else(|p| p.into_inner());
        resolved.get(path).is_some_and(|ids| ids.contains(id))
    }

    /// A placeholder record for one cascade hit: the score the per-segment
    /// path would give it, and an id naming its table entry.
    pub(crate) fn placeholder(
        &self,
        path: &str,
        hit: &CascadeHit,
        metric: &DistanceMetric,
    ) -> OptimizedSearchRecord {
        let mut hits = self.hits.lock().unwrap_or_else(|p| p.into_inner());
        let index = hits.len();
        hits.push((path.to_string(), hit.position));
        let sim = SimilarityResult::new(hit.distance, *metric).normalized_score;
        let mut record = OptimizedSearchRecord::new(format!("{}{index}", self.prefix), sim);
        record.similarity = Some(sim);
        record
    }

    fn entry(&self, id: &str, hits: &[(String, u32)]) -> Option<Result<(String, u32), ()>> {
        let index = id.strip_prefix(&self.prefix)?;
        Some(
            index
                .parse::<usize>()
                .ok()
                .and_then(|i| hits.get(i).cloned())
                .ok_or(()),
        )
    }

    /// Group deferred cascade candidates by segment:
    /// path → (slot in `records`, row position).
    fn group_candidates(
        &self,
        records: &[OptimizedSearchRecord],
        hits: &[(String, u32)],
    ) -> Result<BTreeMap<String, Vec<(usize, u32)>>, DeferredResolveError> {
        let mut by_path: BTreeMap<String, Vec<(usize, u32)>> = BTreeMap::new();
        for (slot, record) in records.iter().enumerate() {
            match self.entry(&record.id, hits) {
                None => {}
                Some(Ok((path, position))) => {
                    by_path.entry(path).or_default().push((slot, position));
                }
                Some(Err(())) => {
                    return Err(DeferredResolveError(format!(
                        "deferred id {:?} has no candidate",
                        record.id
                    )));
                }
            }
        }
        Ok(by_path)
    }

    /// Read the exact tier's rows for each deferred candidate in `by_path` and give
    /// each record the score of its exact distance. A row without an exact
    /// vector — no Region C in its segment, or a clear validity bit — keeps
    /// the SQ8 score. Returns how many rows were re-scored.
    async fn rescore(
        &self,
        engine: &SstEngine,
        records: &mut [(OptimizedSearchRecord, Option<f32>)],
        by_path: BTreeMap<String, Vec<(usize, u32)>>,
        directory_cells: &HashMap<String, Arc<DirectoryChoice>>,
        polish: &ExactPolish,
    ) -> Result<usize, DeferredResolveError> {
        let remaining_bytes = AtomicU64::new(exact_polish::MAX_POLISH_READ_BYTES);
        let remaining_bytes = &remaining_bytes;
        let reads = by_path.into_iter().map(|(path, rows)| async move {
            let fs = engine
                .filesystem()
                .get_filesystem(&path)
                .map_err(|e| DeferredResolveError(format!("opening {path}: {e}")))?;
            let positions: Vec<u32> = rows.iter().map(|(_, position)| *position).collect();
            let read = exact_polish::read_exact_rows_by_positions(
                fs.as_ref(),
                &path,
                &positions,
                engine.segment_invariants_cache.as_deref(),
                Some(remaining_bytes),
            );
            let exact = crate::storage::engines::sst::segment_format::scope_directory_cells(
                directory_cells.get(&path).cloned(),
                read,
            )
            .await
            .map_err(|e| DeferredResolveError(format!("polishing {path}: {e}")))?;
            Ok::<_, DeferredResolveError>((path, rows, exact))
        });
        let mut rescored = 0usize;
        for read in join_all(reads).await {
            let (path, rows, exact) = read?;
            if exact.len() != rows.len() {
                return Err(DeferredResolveError(format!(
                    "{path}: {} exact rows for {} positions",
                    exact.len(),
                    rows.len()
                )));
            }
            for ((slot, _), row) in rows.into_iter().zip(exact) {
                let Some(exact) = row.as_deref().and_then(|row| polish.score(row)) else {
                    continue;
                };
                let (record, exact_distance) = records.get_mut(slot).ok_or_else(|| {
                    DeferredResolveError(format!("merged slot {slot} out of range"))
                })?;
                *exact_distance = Some(exact.distance);
                record.score = exact.normalized_score;
                record.similarity = Some(exact.normalized_score);
                rescored += 1;
            }
        }
        Ok(rescored)
    }

    /// Rehydrate the merged deferred winners in place. Records
    /// from non-cascade paths pass through unchanged. Each segment rehydrates
    /// inside its centroid-directory scope when the directory planned it, so
    /// it reuses the directory-decoded header and footer exactly as the
    /// per-segment path does (no cold header/footer GETs).
    #[cfg(test)]
    pub(crate) async fn resolve(
        &self,
        engine: &SstEngine,
        records: Vec<OptimizedSearchRecord>,
        directory_cells: &HashMap<String, Arc<DirectoryChoice>>,
    ) -> Result<Vec<OptimizedSearchRecord>, DeferredResolveError> {
        let pairs = records.into_iter().map(|r| (r, None)).collect();
        self.resolve_with_versions(engine, pairs, directory_cells)
            .await
            .map(|resolved| resolved.into_iter().map(|(r, _)| r).collect())
    }

    /// Rehydrate deferred cascade winners in place while carrying each record's
    /// exact nanosecond [`proximadb_records::VersionKey`] for cross-segment
    /// MVCC resolution (TD-SST-1). Non-deferred records keep their existing
    /// keys unchanged.
    pub(crate) async fn resolve_with_versions(
        &self,
        engine: &SstEngine,
        mut records: Vec<(OptimizedSearchRecord, Option<proximadb_records::VersionKey>)>,
        directory_cells: &HashMap<String, Arc<DirectoryChoice>>,
    ) -> Result<
        Vec<(OptimizedSearchRecord, Option<proximadb_records::VersionKey>)>,
        DeferredResolveError,
    > {
        let started = std::time::Instant::now();
        // `resolve` runs once per table, so the table is moved out, not copied.
        let hits = std::mem::take(&mut *self.hits.lock().unwrap_or_else(|p| p.into_inner()));
        crate::storage::engines::sst::metrics::PAX_DEFERRED_SEARCHES.inc();
        crate::storage::engines::sst::metrics::PAX_DEFERRED_CANDIDATES.inc_by(hits.len() as u64);
        // ADR-104 D7, mode 3: re-score the merged rows from the exact tier and
        // keep the best `k` of them before anything is rehydrated.
        if let Some(polish) = &self.polish {
            crate::storage::engines::sst::metrics::PAX_POLISH_SEARCHES.inc();
            let plain: Vec<OptimizedSearchRecord> =
                records.iter().map(|(r, _)| r.clone()).collect();
            let by_path = self.group_candidates(&plain, &hits)?;
            let mut keys_by_slot: Vec<Option<proximadb_records::VersionKey>> =
                records.iter().map(|(_, k)| *k).collect();
            let mut candidates = records
                .into_iter()
                .map(|(record, _)| (record, None))
                .collect::<Vec<_>>();
            let rescored = self
                .rescore(engine, &mut candidates, by_path, directory_cells, polish)
                .await?;
            crate::storage::engines::sst::metrics::PAX_POLISH_RESCORED.inc_by(rescored as u64);
            let winners = take_polished_winners_indexed(candidates, polish.k());
            records = winners
                .into_iter()
                .map(|(slot, rec)| {
                    let key = keys_by_slot.get_mut(slot).and_then(Option::take);
                    (rec, key)
                })
                .collect();
            debug!(
                target: TRACE_TARGET,
                factor = polish.factor(),
                k = polish.k(),
                merged = hits.len(),
                rescored,
                kept = records.len(),
                "exact final polish: merged rows re-scored from the exact tier"
            );
        }
        let plain: Vec<OptimizedSearchRecord> = records.iter().map(|(r, _)| r.clone()).collect();
        let by_path = self.group_candidates(&plain, &hits)?;
        let winners: usize = by_path.values().map(Vec::len).sum();
        debug!(
            target: TRACE_TARGET,
            candidates = hits.len(),
            merged = records.len(),
            winners,
            segments = by_path.len(),
            "deferred rehydrate: resolving merged winners"
        );
        let reads = by_path.into_iter().map(|(path, slots)| async move {
            let segment_started = std::time::Instant::now();
            let fs = engine
                .filesystem()
                .get_filesystem(&path)
                .map_err(|e| DeferredResolveError(format!("opening {path}: {e}")))?;
            let positions: Vec<u32> = slots.iter().map(|(_, position)| *position).collect();
            let read = crate::storage::engines::sst::segment_format::read_records_by_positions(
                fs.as_ref(),
                &path,
                &positions,
                &[],
                &[],
                None,
                engine.segment_invariants_cache.as_deref(),
            );
            let rehydrated = crate::storage::engines::sst::segment_format::scope_directory_cells(
                directory_cells.get(&path).cloned(),
                read,
            )
            .await
            .map_err(|e| DeferredResolveError(format!("rehydrating {path}: {e}")))?;
            debug!(
                target: TRACE_TARGET,
                path = %path,
                winners = slots.len(),
                elapsed_us = segment_started.elapsed().as_micros() as u64,
                "deferred rehydrate: segment resolved"
            );
            Ok::<_, DeferredResolveError>((path, slots, rehydrated))
        });
        for read in join_all(reads).await {
            let (path, slots, rehydrated) = read?;
            if rehydrated.len() != slots.len() {
                return Err(DeferredResolveError(format!(
                    "{path}: {} records for {} positions",
                    rehydrated.len(),
                    slots.len()
                )));
            }
            let mut ids = HashSet::with_capacity(slots.len());
            for ((slot, position), full) in slots.into_iter().zip(rehydrated) {
                let full = full.ok_or_else(|| {
                    DeferredResolveError(format!("{path}: no record at position {position}"))
                })?;
                // A row decodes an undecodable OID stripe as "": the
                // per-segment path rejected such a row ("produced no
                // identity"), so this path does too.
                if full.oid.is_empty() {
                    return Err(DeferredResolveError(format!(
                        "{path}: row at position {position} has no OID"
                    )));
                }
                let (record, version_key) = records.get_mut(slot).ok_or_else(|| {
                    DeferredResolveError(format!("merged slot {slot} out of range"))
                })?;
                record.id = full.oid.clone();
                record.metadata =
                    proximadb_records::conversions::proxima_tree_to_value_map(&full.props);
                record.vector_id = Some(full.oid.clone());
                super::stamp_persisted_version(record, &full);
                *version_key = Some(full.version_key());
                ids.insert(full.oid);
            }
            self.resolved
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .insert(path, ids);
        }
        if let Some((left, _)) = records.iter().find(|(r, _)| r.id.starts_with(&self.prefix)) {
            return Err(DeferredResolveError(format!(
                "placeholder {:?} left unresolved",
                left.id
            )));
        }
        crate::storage::engines::sst::metrics::PAX_DEFERRED_WINNERS.inc_by(winners as u64);
        debug!(
            target: TRACE_TARGET,
            winners,
            skipped_rehydrates = hits.len().saturating_sub(winners),
            elapsed_us = started.elapsed().as_micros() as u64,
            "deferred rehydrate: done"
        );
        Ok(records)
    }
}

fn take_polished_winners_indexed(
    candidates: Vec<(OptimizedSearchRecord, Option<f32>)>,
    k: usize,
) -> Vec<(usize, OptimizedSearchRecord)> {
    let mut indexed: Vec<(usize, OptimizedSearchRecord, Option<f32>)> = candidates
        .into_iter()
        .enumerate()
        .map(|(slot, (record, distance))| (slot, record, distance))
        .collect();
    indexed.sort_by(|(_, a, a_distance), (_, b, b_distance)| {
        // The bounded public score may round two distinct distances to the same
        // value. Prefer the closer exact row at the cut, then keep merge order.
        // A row without an exact distance loses such a tie to one that has it.
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                a_distance
                    .unwrap_or(f32::INFINITY)
                    .total_cmp(&b_distance.unwrap_or(f32::INFINITY))
            })
    });
    indexed
        .into_iter()
        .take(k)
        .map(|(slot, record, _)| (slot, record))
        .collect()
}

#[cfg(test)]
fn take_polished_winners(
    candidates: Vec<(OptimizedSearchRecord, Option<f32>)>,
    k: usize,
) -> Vec<OptimizedSearchRecord> {
    take_polished_winners_indexed(candidates, k)
        .into_iter()
        .map(|(_, record)| record)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_distance_breaks_a_tie_in_the_public_score_at_the_cut() {
        // An inner product above 2^24 scores 1.0, whatever it is; there the larger wins.
        for (metric, tie, worse, better) in [
            (DistanceMetric::Euclidean, 0.0, 2e-8, 1e-8),
            (DistanceMetric::DotProduct, 1.0, 1e8, 2e8),
        ] {
            let polish = ExactPolish::new(2, 1, &[tie], metric);
            let mut candidates = Vec::new();
            for (id, value) in [("worse", worse), ("better", better)] {
                let exact = polish.score(&[value]).expect("valid exact row");
                assert_eq!(exact.normalized_score, 1.0);
                let record = OptimizedSearchRecord::new(id.into(), exact.normalized_score);
                candidates.push((record, Some(exact.distance)));
            }
            let winners = take_polished_winners(candidates, 1);
            assert_eq!(winners[0].id, "better", "{metric:?}");
        }
    }
}
