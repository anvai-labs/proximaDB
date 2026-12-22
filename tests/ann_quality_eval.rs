//! ANN quality eval for the default PAX cascade (mandate #13; TD-QTIER-1).
//!
//! This is an eval, not a unit test. It scores the search a caller gets, on
//! the two axes the mandate names, and every threshold below is a ratchet:
//!
//! * **Output rubric** — is the result right? Recall@k against an exact oracle
//!   unfiltered and under filters of 1%, 12.5% and 50% selectivity; every hit
//!   satisfies the filter; every hit is a row of the corpus.
//! * **Trajectory rubric** — was the route sound? Every approximate query takes
//!   the ANN path; GETs and bytes per query stay inside a budget, cold and
//!   warm; a larger shortlist never lowers recall.
//!
//! It runs the production flush and the real search dispatch through the same
//! harness as the SIFT ratchets (`proximadb::bench::io_cost`). Thresholds are
//! RATCHETs: raise them, never lower them; the measured value sits beside each.
//!
//! Corpus: SIFT (env `PROXIMADB_SIFT_DATASET_DIR`; unset, the eval skips), first
//! `PROXIMADB_SIFT_N` rows (default 10,000) and `PROXIMADB_SIFT_QUERIES`
//! queries (default 100). Byte budgets scale with N from their 10k measurement.
//! The arms set engine gates before flushing; every test takes the harness's
//! process-wide leg lock first, so the file is safe under `cargo test` and
//! under nextest.

use anyhow::{Result, bail, ensure};
use proximadb::bench::io_cost::{self as harness, Corpus};
use proximadb::compute::distance_computation::DistanceMetric;
use std::path::PathBuf;

// RATCHET floors: raise, never lower. Measured values are recorded in
// TD-QTIER-1 and in the evidence ledger.
/// Recall@10, unfiltered, warm. Measured at 10k rows: see TD-QTIER-1.
const RECALL_AT_10_FLOOR: f64 = 0.90;
/// Recall@100, unfiltered, warm.
const RECALL_AT_100_FLOOR: f64 = 0.90;
/// Recall@10 under a filter, at every selectivity.
const FILTERED_RECALL_AT_10_FLOOR: f64 = 0.90;

// RATCHET budgets: lower them as the read plan improves, never raise them.
// Counts are deterministic for a corpus and a layout, so they are budgeted
// per 10k rows and scaled by N. The measured values are from 10k rows and
// 100 queries in the release build with `io-trace`, the form CI runs
// (2026-12-18); the record is
// docs/_internal/status/QUANT_MATRIX_EVIDENCE_2026_12_18.adoc.
/// Warm GETs per query. Measured: 1.0 unfiltered, 2.0 filtered.
const WARM_GETS_PER_10K: f64 = 3.0;
/// GETs for the first query after a flush. Measured: 3 unfiltered.
const COLD_GETS_PER_10K: f64 = 4.0;
/// Warm bytes per query, unfiltered, in bytes per 10k rows, with the engine's
/// survivor range cache armed. Measured: 737,472. With the cache disarmed every
/// warm query pays its own survivor fetch and the same cell reads 1,961,536, so
/// the trajectory leg requires the cache armed before it measures.
const WARM_BYTES_PER_10K: f64 = 1_600_000.0;
/// Warm bytes per query under a filter: the filter pass reads the row blocks.
/// Measured: 2,072,944 at 1% selectivity. The budget leaves about a quarter
/// of headroom for a runner whose block sizes differ from the measuring
/// machine's.
const FILTERED_WARM_BYTES_PER_10K: f64 = 2_600_000.0;
/// Bytes for the first query after a flush. Measured: 1,961,536 unfiltered
/// and 3,306,480 filtered; only the unfiltered leg is asserted.
const COLD_BYTES_PER_10K: f64 = 3_400_000.0;
/// A larger shortlist may lower recall by at most this much.
const SHORTLIST_MONOTONITY_TOLERANCE: f64 = 0.01;

const BASELINE_ROWS: usize = 10_000;
const METRIC: DistanceMetric = DistanceMetric::Euclidean;

/// The corpus, or `None` when no dataset is configured (the eval skips), unless
/// `PROXIMADB_RECALL_DATASET_REQUIRED` is set: then a missing corpus is an
/// error, so CI cannot pass by skipping.
fn corpus(partitions: Option<u32>) -> Result<Option<Corpus>> {
    let dir = std::env::var("PROXIMADB_SIFT_DATASET_DIR")
        .ok()
        .map(PathBuf::from);
    let loaded = Corpus::sift(
        dir.as_deref(),
        harness::env_usize("PROXIMADB_SIFT_N", BASELINE_ROWS),
        harness::env_usize("PROXIMADB_SIFT_QUERIES", 100),
        partitions,
    )?;
    let required = std::env::var("PROXIMADB_RECALL_DATASET_REQUIRED").is_ok_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on"
        )
    });
    if loaded.is_none() && required {
        bail!("PROXIMADB_RECALL_DATASET_REQUIRED is set and no SIFT corpus was found at {dir:?}");
    }
    Ok(loaded)
}

/// Byte budgets are measured per 10k rows and scale with N.
fn scale(n: usize) -> f64 {
    n as f64 / BASELINE_ROWS as f64
}

/// Flush at the engine's current gates, then measure the first query cold and,
/// after a warm-up, every query warm. The directory is dropped on return, after
/// the last query.
async fn measure(
    name: &str,
    corpus: &Corpus,
    top_k: usize,
) -> Result<(harness::CellAccumulator, harness::CellAccumulator, usize)> {
    let dir = tempfile::TempDir::new()?;
    let flushed = corpus
        .flush(
            METRIC,
            format!("file://{}", dir.path().join(name).display()),
            20_000,
        )
        .await?;
    let ground_truth = corpus.ground_truth(top_k, METRIC)?;
    let (cold, warm) =
        harness::cold_and_warm(&flushed, corpus, &ground_truth, top_k, METRIC).await?;
    // Output rubric, every leg: a returned hit is a row of the corpus.
    ensure!(
        cold.hits_outside_corpus() == 0 && warm.hits_outside_corpus() == 0,
        "{name}, top-{top_k}: {} cold and {} warm hits are not rows of the corpus",
        cold.hits_outside_corpus(),
        warm.hits_outside_corpus()
    );
    Ok((cold, warm, flushed.l0_segments))
}

/// Every query took the ANN path, and in every one of its `segments`.
fn assert_routes(
    accumulator: &harness::CellAccumulator,
    segments: usize,
    what: &str,
) -> Result<()> {
    let counts = accumulator.route_counts();
    let total: usize = counts.values().sum();
    let ann = counts.get("ann").copied().unwrap_or(0);
    ensure!(
        ann == total && ann > 0,
        "{what}: {ann} of {total} queries took the ANN path (routes: {counts:?})"
    );
    ensure!(
        accumulator.fewest_cascades() == segments as u64,
        "{what}: a query had {} segments answered by the cascade, of {segments}",
        accumulator.fewest_cascades()
    );
    Ok(())
}

/// Output rubric, unfiltered: recall@10 and recall@100 against the exact oracle,
/// and every hit a row of the corpus (checked in `measure`).
#[tokio::test]
async fn ann_quality_output_unfiltered_recall() -> Result<()> {
    let _serial = harness::serial_leg();
    let Some(corpus) = corpus(None)? else {
        eprintln!("skip: PROXIMADB_SIFT_DATASET_DIR is unset");
        return Ok(());
    };
    harness::set_gate("PROXIMADB_PAX_RABITQ_POOL", None);
    for (top_k, floor) in [(10usize, RECALL_AT_10_FLOOR), (100, RECALL_AT_100_FLOOR)] {
        let (_cold, warm, _) = measure("ann_quality_unfiltered", &corpus, top_k).await?;
        let recall = warm.recall_at_k();
        eprintln!(
            "unfiltered recall@{top_k} = {recall:.4} over {} queries (floor {floor})",
            warm.queries()
        );
        ensure!(
            recall >= floor,
            "unfiltered recall@{top_k} = {recall:.4} is below the floor {floor}"
        );
    }
    Ok(())
}

/// Output rubric, filtered: recall@10 at 1%, 12.5% and 50% selectivity, and
/// every hit inside the query's partition.
#[tokio::test]
async fn ann_quality_output_filtered_recall() -> Result<()> {
    let _serial = harness::serial_leg();
    harness::set_gate("PROXIMADB_PAX_RABITQ_POOL", None);
    for partitions in [100u32, 8, 2] {
        let Some(corpus) = corpus(Some(partitions))? else {
            eprintln!("skip: PROXIMADB_SIFT_DATASET_DIR is unset");
            return Ok(());
        };
        let (cold, warm, _) = measure("ann_quality_filtered", &corpus, 10).await?;
        ensure!(
            warm.filter_violations() == 0 && cold.filter_violations() == 0,
            "a hit crossed the filter boundary at {partitions} partitions"
        );
        let recall = warm.recall_at_k();
        eprintln!(
            "filtered (1/{partitions}) recall@10 = {recall:.4} over {} queries (floor {FILTERED_RECALL_AT_10_FLOOR})",
            warm.queries()
        );
        ensure!(
            recall >= FILTERED_RECALL_AT_10_FLOOR,
            "filtered recall at 1/{partitions} = {recall:.4} is below the floor {FILTERED_RECALL_AT_10_FLOOR}"
        );
    }
    Ok(())
}

/// Trajectory rubric: every approximate query takes the ANN path, and GETs and
/// bytes per query stay inside budget, cold and warm, unfiltered and filtered.
#[tokio::test]
async fn ann_quality_trajectory_route_and_io() -> Result<()> {
    let _serial = harness::serial_leg();
    harness::set_gate("PROXIMADB_PAX_RABITQ_POOL", None);
    // The warm budgets below were measured with the survivor range cache armed.
    harness::require_survivor_cache(true)?;
    let Some(unfiltered) = corpus(None)? else {
        eprintln!("skip: PROXIMADB_SIFT_DATASET_DIR is unset");
        return Ok(());
    };
    let n = unfiltered.base.len();
    let (cold, warm, segments) = measure("ann_quality_trajectory", &unfiltered, 10).await?;
    assert_routes(&warm, segments, "unfiltered, warm")?;
    eprintln!(
        "unfiltered I/O per query: cold {:.0} GETs / {:.0} bytes, warm {:.1} GETs / {:.0} bytes",
        cold.gets_per_query(),
        cold.bytes_per_query(),
        warm.gets_per_query(),
        warm.bytes_per_query()
    );
    ensure!(
        cold.gets_per_query() <= COLD_GETS_PER_10K * scale(n),
        "cold GETs per query {:.1} exceed the budget {:.1}",
        cold.gets_per_query(),
        COLD_GETS_PER_10K * scale(n)
    );
    ensure!(
        cold.bytes_per_query() <= COLD_BYTES_PER_10K * scale(n),
        "cold bytes per query {:.0} exceed the budget {:.0}",
        cold.bytes_per_query(),
        COLD_BYTES_PER_10K * scale(n)
    );
    ensure!(
        warm.gets_per_query() <= WARM_GETS_PER_10K * scale(n),
        "warm GETs per query {:.2} exceed the budget {:.1}",
        warm.gets_per_query(),
        WARM_GETS_PER_10K * scale(n)
    );
    ensure!(
        warm.bytes_per_query() <= WARM_BYTES_PER_10K * scale(n),
        "warm bytes per query {:.0} exceed the budget {:.0}",
        warm.bytes_per_query(),
        WARM_BYTES_PER_10K * scale(n)
    );

    let Some(filtered) = corpus(Some(100))? else {
        return Ok(());
    };
    let (cold, warm, segments) = measure("ann_quality_trajectory_filtered", &filtered, 10).await?;
    assert_routes(&warm, segments, "filtered, warm")?;
    ensure!(
        warm.filter_violations() == 0,
        "a hit crossed the filter boundary"
    );
    eprintln!(
        "filtered (1/100) I/O per query: cold {:.0} GETs / {:.0} bytes, warm {:.1} GETs / {:.0} bytes",
        cold.gets_per_query(),
        cold.bytes_per_query(),
        warm.gets_per_query(),
        warm.bytes_per_query()
    );
    ensure!(
        warm.gets_per_query() <= WARM_GETS_PER_10K * scale(n),
        "filtered warm GETs per query {:.2} exceed the budget {:.1}",
        warm.gets_per_query(),
        WARM_GETS_PER_10K * scale(n)
    );
    ensure!(
        warm.bytes_per_query() <= FILTERED_WARM_BYTES_PER_10K * scale(n),
        "filtered warm bytes per query {:.0} exceed the budget {:.0}",
        warm.bytes_per_query(),
        FILTERED_WARM_BYTES_PER_10K * scale(n)
    );
    Ok(())
}

/// Trajectory rubric: a larger shortlist never lowers recall by more than the
/// tolerance. One flushed corpus; every pool is warmed immediately before it is
/// measured, so the arms are equally warm.
#[tokio::test]
async fn ann_quality_trajectory_shortlist_is_monotone() -> Result<()> {
    let _serial = harness::serial_leg();
    let Some(corpus) = corpus(None)? else {
        eprintln!("skip: PROXIMADB_SIFT_DATASET_DIR is unset");
        return Ok(());
    };
    let n = corpus.base.len();
    let top_k = 10usize;
    harness::set_gate("PROXIMADB_PAX_RERANK_QUANT", Some("sq8"));
    harness::set_gate("PROXIMADB_PAX_RABITQ_POOL", None);
    let dir = tempfile::TempDir::new()?;
    let flushed = corpus
        .flush(
            METRIC,
            format!(
                "file://{}",
                dir.path().join("ann_quality_shortlist").display()
            ),
            20_000,
        )
        .await?;
    let ground_truth = corpus.ground_truth(top_k, METRIC)?;
    // Ascending and deduplicated: the check walks consecutive pairs.
    let pools: Vec<usize> = [top_k * 20, top_k * 100, 1000, n.div_ceil(100)]
        .into_iter()
        .filter(|pool| *pool >= top_k)
        .map(|pool| pool.min(n))
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    ensure!(pools.len() >= 2, "need two shortlist sizes to compare");
    fn pin_pool(pool: usize) {
        harness::set_gate("PROXIMADB_PAX_RABITQ_POOL", Some(&pool.to_string()));
    }
    let mut recalls = Vec::new();
    for pool in &pools {
        pin_pool(*pool);
        let warm = harness::measure_warm(&flushed, &corpus, &ground_truth, top_k, METRIC).await?;
        assert_routes(&warm, flushed.l0_segments, &format!("pool {pool}"))?;
        let recall = warm.recall_at_k();
        eprintln!(
            "shortlist {pool}: warm recall@10 = {recall:.4}, {:.1} GETs, {:.0} bytes per query",
            warm.gets_per_query(),
            warm.bytes_per_query()
        );
        recalls.push((*pool, recall));
    }
    harness::set_gate("PROXIMADB_PAX_RABITQ_POOL", None);
    for (smaller, larger) in recalls.windows(2).map(|pair| (pair[0], pair[1])) {
        ensure!(
            larger.1 + SHORTLIST_MONOTONITY_TOLERANCE >= smaller.1,
            "a larger shortlist lowered recall: pool {} = {:.4}, pool {} = {:.4}",
            smaller.0,
            smaller.1,
            larger.0,
            larger.1
        );
    }
    Ok(())
}
