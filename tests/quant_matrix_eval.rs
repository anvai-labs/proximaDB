//! Quantization evidence matrix — measured legs for the quantization program
//! (ADR-104, TD-QTIER-1).
//!
//! Every arm reports one JSON cell on an `IO_COST_JSON {..}` line through the
//! shared harness (`proximadb::bench::io_cost`), so a script can grep a run and
//! diff it against another. The legs are evals: run them explicitly with
//! `--ignored`, on a quiet machine, and transcribe the cells into the evidence
//! ledger. Nothing here is a service-level figure. The engine legs are thin
//! callers of the same library the user-facing `proximadb-ann-bench io-cost`
//! subcommand calls, so the two cannot drift apart.
//!
//! Engine legs (the production flush and the real search dispatch):
//!   `quant_matrix_pool_sweep_eval`      G2  shortlist size pinned per arm
//!   `quant_matrix_top_k_eval`               top-k 10 or 100, caches as shipped
//!   `quant_matrix_rerank_tier_eval`         does the rerank-tier gate reach the cascade?
//!   `quant_matrix_selectivity_eval`     G4  filter selectivity 1%, 12.5%, 50%, with
//!                                           the filter-column region off and on
//!   `quant_matrix_parquet_corpus_eval`      a Parquet corpus (for example the
//!                                           384-d Hacker News MiniLM export)
//!   `quant_matrix_two_plane[_compacted]_{eval,parquet}`  D5 one and two bit planes against the
//!                                           shortlist size, one flush each
//!   `quant_matrix_polish_eval` / `_parquet`  D7 the exact final polish of the top c·k
//!                                           (c = 2 and 4) against the SQ8 rerank
//!
//! In-memory recall probes (the codec alone, against a brute-force oracle; they
//! answer a go/no-go question and are never a performance claim):
//!   `quant_probe_polish`                    an exact final polish of the top c·k rows after
//!                                           the SQ8 rerank, against `c` (SIFT and Parquet)
//!   `quant_probe_prefix_recall`         G3  ranking on a prefix of the code
//!   `quant_probe_two_plane`                 a sign plane plus a magnitude plane
//!   `quant_probe_truncated_rerank`     G1  rerank from truncated f32 bit planes,
//!                                           on SIFT (Euclidean) and, through
//!                                           `..._parquet`, on the Parquet corpus (cosine)
//!   `quant_probe_pq_recall`                 product quantization on its own: codes
//!                                           against brute-force f32 (TD-QTIER-7)
//!
//! Cells carry a `cache` label. The first query after a flush pays for what
//! later queries find cached, so arms that are compared with each other are
//! measured `warm`, after an unmeasured warm-up pass; each leg also emits one
//! `cold` cell (the first query) as the reference, and cells say how many bytes
//! each cascade tier read.
//!
//! Cells also say whether the engine's survivor range cache was armed. It
//! serves a survivor range only to a query that repeats it, so a harness that
//! measures the same queries twice reads fewer survivor bytes the second time
//! whenever its distinct ranges fit the cache budget, and none fewer when they
//! do not. Legs whose arms differ in their survivor ranges (the shortlist
//! sweep, the rerank tiers, the filter region off and on) therefore refuse to
//! run unless the cache is disarmed with
//! `PROXIMADB_SURVIVOR_CACHE_BUDGET_MB=0`; the legs that report the shipped
//! configuration (`quant_matrix_top_k_eval`, the Parquet corpus) refuse to run
//! with it disarmed. Each leg is meant to run in a process of its own, because
//! the engine creates these caches once per process:
//!   PROXIMADB_SURVIVOR_CACHE_BUDGET_MB=0 cargo test --release --features io-trace \
//!       -p proximadb --test quant_matrix_eval quant_matrix_pool_sweep_eval \
//!       -- --ignored --exact --nocapture --test-threads=1
//!
//! Env knobs (test-only):
//!   PROXIMADB_SIFT_DATASET_DIR            dir holding the SIFT corpus (unset: skip)
//!   PROXIMADB_SIFT_N                      rows to insert (sweeps default to 100k)
//!   PROXIMADB_SIFT_QUERIES                query cap (default 100)
//!   PROXIMADB_SIFT_TOP_K                  top-k of the top-k leg (default 10)
//!   PROXIMADB_SURVIVOR_CACHE_BUDGET_MB    0 disarms the engine's survivor range cache
//!   PROXIMADB_QUANT_MATRIX_PARQUET        Parquet corpus path for the Parquet leg
//!   PROXIMADB_QUANT_MATRIX_PARQUET_ROWS   rows of it to insert (default 300,000)
//!
//! The arms change existing engine gates between flushes or between query loops,
//! when no search is in flight, and the in-memory probes read the pool gate through the
//! engine's own pool function. Every engine leg takes the harness's process-wide
//! leg lock first (`serial_leg`), the probes included (they read the pool gate through
//! the engine's pool function), so the file is safe under `cargo test` as well as under
//! nextest, which isolates each test in its own process. The checks that
//! need no dataset are unit tests of the harness library, where CI runs them.

use anyhow::{Context, Result, bail, ensure};
use proximadb::bench::io_cost::{
    self as harness, CellAccumulator, CellHeader, Corpus, Flushed, IoCostCell,
    rabitq_stage1_l2_score,
};
use proximadb::compute::distance_computation::DistanceMetric;
use proximadb::compute::distance_computation::engine::UnifiedDistanceCompute;
use proximadb::compute::quantization::{
    CodebookData, InMemoryCodebookStore, UnifiedQuantizationEngine,
};
use proximadb_block_format::{RankMetric, rank_lut};
use proximadb_codec::functions::rabitq::{
    RaBitQCode, RaBitQParams, RaBitQPlanes, encode, fit_params, rotate_query,
};
use proximadb_codec::functions::rotation::Rotation;
use rayon::prelude::*;
use std::collections::{BTreeSet, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

const DEFAULT_SWEEP_N: usize = 100_000;
const DEFAULT_PARQUET_ROWS: usize = 300_000;
/// The seed the production writers give the embedding column: the seed base
/// every RaBitQ writer XORs its column id with, XOR `col_id::EMBED_BASE`. The
/// rotation is deterministic from `(dim, seed)`, so a probe that encodes with
/// this seed ranks with the rotation the engine builds for the same column.
const PROBE_SEED: u64 = proximadb_block_format::coalesced_rabitq::RABITQ_SEED_BASE
    ^ proximadb_block_format::col_id::EMBED_BASE as u64;
const EUCLIDEAN: DistanceMetric = DistanceMetric::Euclidean;

// ---------------------------------------------------------------------------
// Harness glue
// ---------------------------------------------------------------------------

fn query_cap() -> usize {
    harness::env_usize("PROXIMADB_SIFT_QUERIES", 100)
}

fn top_k() -> usize {
    harness::env_usize("PROXIMADB_SIFT_TOP_K", 10)
}

/// SIFT with `partitions`, or `Ok(None)` when no dataset is configured.
fn load_sift(partitions: Option<u32>) -> Result<Option<Corpus>> {
    Corpus::sift(
        std::env::var("PROXIMADB_SIFT_DATASET_DIR")
            .ok()
            .map(PathBuf::from)
            .as_deref(),
        harness::env_usize("PROXIMADB_SIFT_N", DEFAULT_SWEEP_N),
        query_cap(),
        partitions,
    )
}

/// The Parquet corpus (columns `id` and `vector`) named by
/// `PROXIMADB_QUANT_MATRIX_PARQUET`, or `None` when it is not configured.
fn load_parquet_corpus() -> Result<Option<Corpus>> {
    let Some(path) = std::env::var("PROXIMADB_QUANT_MATRIX_PARQUET")
        .ok()
        .map(PathBuf::from)
    else {
        eprintln!("skip: PROXIMADB_QUANT_MATRIX_PARQUET is unset");
        return Ok(None);
    };
    Corpus::parquet(
        &path,
        "id",
        "vector",
        harness::env_usize("PROXIMADB_QUANT_MATRIX_PARQUET_ROWS", DEFAULT_PARQUET_ROWS),
        query_cap(),
        None,
    )
    .map(Some)
}

/// Flush `corpus` under `dir` at the engine's current gates.
async fn flushed(corpus: &Corpus, dir: &tempfile::TempDir, name: &str) -> Result<Flushed> {
    corpus
        .flush(
            EUCLIDEAN,
            format!("file://{}", dir.path().join(name).display()),
            20_000,
        )
        .await
}

/// Emit one cell as JSON and as a readable line.
fn emit_cell(header: CellHeader, accumulator: CellAccumulator) -> Result<IoCostCell> {
    let cell = accumulator.into_cell(header);
    ensure!(
        cell.hits_outside_corpus == 0,
        "{} of the returned hits are not rows of the corpus",
        cell.hits_outside_corpus
    );
    cell.emit()?;
    let tiers: Vec<(&String, f64)> = cell
        .tier_bytes_per_query
        .iter()
        .map(|(tier, bytes)| (tier, bytes / 1e6))
        .collect();
    eprintln!(
        "{corpus} N={n} {metric} top-{top_k} [{cache}, selectivity {selectivity:?}, \
         filter region {region:?}, pool {pool:?}]: recall {recall:.4} over {queries} queries; \
         {gets:.2} GETs/query, {mb:.2} MB/query, p50/p95 {p50}/{p95} us, route {route}; \
         MB/query by tier {tiers:?}; {segments:?} L0 segments, flush {flush_s:.1} s",
        corpus = cell.corpus,
        n = cell.corpus_n,
        metric = cell.metric,
        top_k = cell.top_k,
        cache = cell.cache.as_deref().unwrap_or("-"),
        selectivity = cell.filter_selectivity,
        region = cell.filter_region,
        pool = cell.pool_m,
        recall = cell.recall_at_k,
        queries = cell.queries,
        gets = cell.gets_per_query,
        mb = cell.bytes_per_query / 1e6,
        p50 = cell.p50_us,
        p95 = cell.p95_us,
        route = cell.route,
        segments = cell.l0_segments,
        flush_s = cell.flush_s.unwrap_or(0.0),
    );
    Ok(cell)
}

fn emit_probe(kind: &str, fields: serde_json::Value) -> Result<()> {
    let mut object = serde_json::Map::new();
    object.insert("probe".into(), serde_json::json!(kind));
    if let serde_json::Value::Object(inner) = fields {
        for (key, value) in inner {
            object.insert(key, value);
        }
    }
    println!(
        "PROBE_JSON {}",
        serde_json::to_string(&serde_json::Value::Object(object)).context("serialize probe")?
    );
    Ok(())
}

/// The labels every default SIFT arm shares.
fn default_arm(header: CellHeader) -> CellHeader {
    CellHeader {
        tier1: "rabitq".into(),
        rerank_tier: "sq8".into(),
        ..header
    }
}

/// The opening every SIFT engine leg shares: the process-wide leg lock (taken
/// before anything reads the environment), the survivor range cache in the state
/// the leg requires, and the corpus with no partitions. `None` when no dataset is
/// configured, which is a skip.
fn begin_sift_leg(
    survivor_cache_armed: bool,
) -> Result<Option<(harness::SerialLeg, usize, Corpus)>> {
    let serial = harness::serial_leg();
    harness::require_survivor_cache(survivor_cache_armed)?;
    let Some(corpus) = load_sift(None)? else {
        return Ok(None);
    };
    Ok(Some((serial, top_k(), corpus)))
}

/// What an in-memory probe starts from: the leg lock (a probe reads the pool
/// gate through the engine's own pool function) and the corpus. `None` when no
/// dataset is configured, which is a skip.
fn probe_corpus() -> Result<Option<(harness::SerialLeg, Corpus)>> {
    let serial = harness::serial_leg();
    let Some(corpus) = load_sift(None)? else {
        return Ok(None);
    };
    Ok(Some((serial, corpus)))
}

/// Measure one flushed arm and emit its cold cell, then (after a warm-up) its
/// warm cell. Returns the warm cell. `decorate` labels what the arm varies.
async fn emit_cold_and_warm(
    flushed: &Flushed,
    corpus: &Corpus,
    top_k: usize,
    metric: DistanceMetric,
    decorate: impl Fn(CellHeader) -> CellHeader,
) -> Result<IoCostCell> {
    let gt = corpus.ground_truth(top_k, metric)?;
    let (cold, warm) = harness::cold_and_warm(flushed, corpus, &gt, top_k, metric).await?;
    ensure!(
        cold.filter_violations() == 0 && warm.filter_violations() == 0,
        "a hit crossed the filter boundary"
    );
    emit_cell(
        decorate(harness::cell_header(corpus, flushed, top_k, metric, "cold")),
        cold,
    )?;
    emit_cell(
        decorate(harness::cell_header(corpus, flushed, top_k, metric, "warm")),
        warm,
    )
}

// ---------------------------------------------------------------------------
// Engine legs
// ---------------------------------------------------------------------------

/// G2. Recall, GETs and bytes against a shortlist size that is PINNED per arm.
///
/// The sweep recorded in TD-FPRUNE-1 varied the `k·mult` term, which at top-10
/// is always at or below the 1,000 floor, so its arms computed the same pool.
/// Here each arm sets `PROXIMADB_PAX_RABITQ_POOL`, which pins the survivors kept
/// from each segment; the engine reads it on every search, and the cell records
/// the per-segment pool it used. The default pool is reported first (its cold
/// cell too). The pinned sizes are 5, 20 and 100 times top-k, the 1,000 floor
/// and the default's own per-segment size. Every arm is warmed immediately
/// before it is measured, so no arm reads more or less because of the arm that
/// ran before it. The survivor range cache must be disarmed: with it armed the
/// default arm repeats the ranges of its own cold cell and warm-up and reads
/// no survivor bytes, which a smaller shortlist cannot.
#[tokio::test]
#[ignore = "eval: needs the SIFT corpus and a quiet machine; run with --ignored"]
async fn quant_matrix_pool_sweep_eval() -> Result<()> {
    let Some((_serial, top_k, corpus)) = begin_sift_leg(false)? else {
        return Ok(());
    };
    let n = corpus.base.len();
    harness::set_gate("PROXIMADB_PAX_RERANK_QUANT", Some("sq8"));
    let dir = tempfile::TempDir::new()?;
    let pin = |pool: Option<usize>| {
        harness::set_gate(
            "PROXIMADB_PAX_RABITQ_POOL",
            pool.map(|value| value.to_string()).as_deref(),
        );
    };
    pin(None);
    let flushed = flushed(&corpus, &dir, "quant_matrix_pool_sweep").await?;
    emit_cold_and_warm(&flushed, &corpus, top_k, EUCLIDEAN, default_arm).await?;

    // `None` is the default formula and is reported first, as the reference.
    let default_pool = harness::cell_header(&corpus, &flushed, top_k, EUCLIDEAN, "warm")
        .pool_m
        .unwrap_or(top_k);
    let pinned: BTreeSet<usize> = [5usize, 20, 100]
        .map(|mult| mult * top_k)
        .into_iter()
        .chain([1000, default_pool])
        .filter(|pool| *pool >= top_k)
        .map(|pool| pool.min(n))
        .collect();
    let mut arms = vec![None];
    arms.extend(pinned.into_iter().map(Some));
    let gt = corpus.ground_truth(top_k, EUCLIDEAN)?;
    for pool in arms {
        pin(pool);
        let header = harness::cell_header(&corpus, &flushed, top_k, EUCLIDEAN, "warm");
        eprintln!("arm pool per segment={:?}", header.pool_m);
        let warm = harness::measure_warm(&flushed, &corpus, &gt, top_k, EUCLIDEAN).await?;
        emit_cell(default_arm(header), warm)?;
    }
    pin(None);
    Ok(())
}

/// TD-QTIER-5 / ADR-104 D5: does a second bit plane give the sign plane's recall
/// for fewer bytes? One flush per code, each measured at the default shortlist
/// and at the same pinned sizes, so an arm of one code can be compared with any
/// arm of the other. The survivor range cache must be disarmed, as for the
/// shortlist sweep.
///
/// `compacted` measures the corpus after the engine merged its segments. The
/// shortlist is kept per segment, so a pinned size keeps fewer rows in all there,
/// and the sweep starts higher.
async fn measure_two_planes(
    corpus: &Corpus,
    top_k: usize,
    metric: DistanceMetric,
    compacted: bool,
) -> Result<()> {
    let mut multipliers = vec![None, Some(20), Some(10), Some(5), Some(2)];
    if compacted {
        multipliers.splice(1..1, [Some(500), Some(100), Some(50)]);
    }
    let gt = corpus.ground_truth(top_k, metric)?;
    harness::set_gate("PROXIMADB_PAX_RERANK_QUANT", Some("sq8"));
    for (tier1, tag) in [
        ("rabitq", "pax_rabitq_planes:1"),
        ("rabitq_two_plane", "pax_rabitq_planes:2"),
    ] {
        let dir = tempfile::TempDir::new()?;
        let base = format!("file://{}", dir.path().join(tier1).display());
        harness::set_gate("PROXIMADB_PAX_RABITQ_POOL", None);
        let flushed = if compacted {
            corpus
                .flush_and_compact(metric, base, 20_000, &[tag])
                .await?
        } else {
            corpus.flush_with_tags(metric, base, 20_000, &[tag]).await?
        };
        for multiplier in multipliers.iter().copied() {
            let pool = multiplier.map(|m: usize| (m * top_k).to_string());
            harness::set_gate("PROXIMADB_PAX_RABITQ_POOL", pool.as_deref());
            let header = harness::cell_header(corpus, &flushed, top_k, metric, "warm");
            let warm = harness::measure_warm(&flushed, corpus, &gt, top_k, metric).await?;
            let header = CellHeader {
                tier1: tier1.into(),
                rerank_tier: "sq8".into(),
                // After compaction the engine sizes its default from the rows of
                // the cells it probes, a count the harness does not see.
                pool_m: header.pool_m.filter(|_| pool.is_some() || !compacted),
                ..header
            };
            emit_cell(header, warm)?;
        }
    }
    harness::set_gate("PROXIMADB_PAX_RABITQ_POOL", None);
    Ok(())
}

#[tokio::test]
#[ignore = "eval: needs the SIFT corpus and a quiet machine; run with --ignored"]
async fn quant_matrix_two_plane_eval() -> Result<()> {
    two_planes_on_sift(false).await
}

#[tokio::test]
#[ignore = "eval: needs the SIFT corpus and a quiet machine; run with --ignored"]
async fn quant_matrix_two_plane_compacted_eval() -> Result<()> {
    two_planes_on_sift(true).await
}

async fn two_planes_on_sift(compacted: bool) -> Result<()> {
    let Some((_serial, top_k, corpus)) = begin_sift_leg(false)? else {
        return Ok(());
    };
    measure_two_planes(&corpus, top_k, EUCLIDEAN, compacted).await
}

#[tokio::test]
#[ignore = "eval: needs a Parquet corpus and a quiet machine; run with --ignored"]
async fn quant_matrix_two_plane_parquet() -> Result<()> {
    two_planes_on_parquet(false).await
}

#[tokio::test]
#[ignore = "eval: needs a Parquet corpus and a quiet machine; run with --ignored"]
async fn quant_matrix_two_plane_compacted_parquet() -> Result<()> {
    two_planes_on_parquet(true).await
}

async fn two_planes_on_parquet(compacted: bool) -> Result<()> {
    let _serial = harness::serial_leg();
    harness::require_survivor_cache(false)?;
    let Some(corpus) = load_parquet_corpus()? else {
        return Ok(());
    };
    measure_two_planes(&corpus, top_k(), DistanceMetric::Cosine, compacted).await
}

/// top-k 10 or 100 (`PROXIMADB_SIFT_TOP_K`) on a flush of its own, with the
/// engine's caches as shipped. This is the leg that reports the shipped
/// configuration; the other legs disarm the survivor range cache so that their
/// arms are comparable. Run it once per top-k, in a process per top-k.
#[tokio::test]
#[ignore = "eval: needs the SIFT corpus and a quiet machine; run with --ignored"]
async fn quant_matrix_top_k_eval() -> Result<()> {
    measure_default_sift(false).await
}

async fn measure_default_sift(with_polish: bool) -> Result<()> {
    let Some((_serial, top_k, corpus)) = begin_sift_leg(true)? else {
        return Ok(());
    };
    harness::set_gate("PROXIMADB_PAX_RERANK_QUANT", Some("sq8"));
    harness::set_gate("PROXIMADB_PAX_RABITQ_POOL", None);
    let dir = tempfile::TempDir::new()?;
    let flushed = flushed(&corpus, &dir, "quant_matrix_top_k").await?;
    measure_precision_arms(flushed, &corpus, top_k, EUCLIDEAN, with_polish).await
}

/// Does the rerank-tier gate reach the cascade? Each tier is a separate flush,
/// because the tier is chosen when the segment is written.
///
/// On the default coalesced layout it does not: Region B, which the cascade
/// reranks from, is always encoded as SQ8 (`finish_coalesced` in
/// `proximadb-storage-common/src/pax_block.rs`). The gate selects an in-block
/// stripe that the block-reader path uses. The leg therefore reports whether
/// the three arms read the same bytes. The recall a finer rerank tier would buy
/// is measured by `quant_probe_truncated_rerank`. The survivor range cache must
/// be disarmed: with it armed the first flush repeats its warm-up's ranges and
/// reads fewer survivor bytes than the second, for a reason that is not the tier.
#[tokio::test]
#[ignore = "eval: needs the SIFT corpus and a quiet machine; run with --ignored"]
async fn quant_matrix_rerank_tier_eval() -> Result<()> {
    let Some((_serial, top_k, corpus)) = begin_sift_leg(false)? else {
        return Ok(());
    };
    harness::set_gate("PROXIMADB_PAX_RABITQ_POOL", None);
    let gt = corpus.ground_truth(top_k, EUCLIDEAN)?;
    let dir = tempfile::TempDir::new()?;
    let tiers = ["sq8", "fp16", "f32"];
    let mut cells = Vec::new();
    for tier in tiers {
        harness::set_gate("PROXIMADB_PAX_RERANK_QUANT", Some(tier));
        let flushed = flushed(&corpus, &dir, &format!("quant_matrix_rerank_{tier}")).await?;
        harness::warm_up(&flushed, &corpus, top_k, EUCLIDEAN).await?;
        let warm = harness::measure_cell_against(&flushed, &corpus, &gt, top_k, EUCLIDEAN).await?;
        let header = CellHeader {
            rerank_tier: tier.into(),
            ..default_arm(harness::cell_header(
                &corpus, &flushed, top_k, EUCLIDEAN, "warm",
            ))
        };
        cells.push(emit_cell(header, warm)?);
    }
    // Bytes per query are the direct check: an FP16 Region B is twice SQ8's.
    let bytes: Vec<f64> = cells.iter().map(|cell| cell.bytes_per_query).collect();
    let recall: Vec<f64> = cells.iter().map(|cell| cell.recall_at_k).collect();
    let reaches_cascade = bytes.iter().any(|b| (b - bytes[0]).abs() > 1.0);
    eprintln!(
        "rerank-tier gate by tier {tiers:?}: bytes/query {bytes:?}, recall {recall:?}; \
         reaches the cascade = {reaches_cascade}"
    );
    emit_probe(
        "rerank_tier_gate",
        serde_json::json!({
            "corpus_n": corpus.base.len(),
            "top_k": top_k,
            "tiers": tiers,
            "bytes_per_query": bytes,
            "recall_at_k": recall,
            "reaches_cascade": reaches_cascade,
        }),
    )
}

/// Filter selectivity 1%, 12.5% and 50%: each query is restricted to its own
/// partition, and every hit must lie in it. G4. Every partition count is
/// flushed twice, identically except for the filter-column region's write gate
/// (`PROXIMADB_PAX_WRITE_FILTER_REGION`, off by default): the off arm answers the
/// filter from full row blocks, the on arm from the filter column alone. Recall
/// must be equal and every hit must satisfy the filter in both. The survivor
/// range cache must be disarmed, so that the two arms pay the same survivor
/// fetch and differ in the filter pass alone.
#[tokio::test]
#[ignore = "eval: needs the SIFT corpus and a quiet machine; run with --ignored"]
async fn quant_matrix_selectivity_eval() -> Result<()> {
    let _serial = harness::serial_leg();
    harness::require_survivor_cache(false)?;
    let top_k = top_k();
    harness::set_gate("PROXIMADB_PAX_RERANK_QUANT", Some("sq8"));
    harness::set_gate("PROXIMADB_PAX_RABITQ_POOL", None);
    let dir = tempfile::TempDir::new()?;
    for partitions in [100u32, 8, 2] {
        let Some(mut corpus) = load_sift(Some(partitions))? else {
            return Ok(());
        };
        // Both arms declare the column filterable, so the record mode is the
        // same; only the region's write gate differs.
        corpus.filterable = vec![harness::PARTITION_FIELD.to_string()];
        let selectivity = 1.0 / f64::from(partitions);
        let mut off_on = Vec::new();
        for filter_region in [false, true] {
            harness::set_gate(
                "PROXIMADB_PAX_WRITE_FILTER_REGION",
                filter_region.then_some("1"),
            );
            let flushed = flushed(
                &corpus,
                &dir,
                &format!("quant_matrix_selectivity_{partitions}_{filter_region}"),
            )
            .await?;
            let cell =
                emit_cold_and_warm(&flushed, &corpus, top_k, EUCLIDEAN, |header| CellHeader {
                    filter_selectivity: Some(selectivity),
                    filter_region: Some(filter_region),
                    ..default_arm(header)
                })
                .await?;
            off_on.push((cell.bytes_per_query, cell.recall_at_k));
        }
        harness::set_gate("PROXIMADB_PAX_WRITE_FILTER_REGION", None);
        eprintln!(
            "filter region at {partitions} partitions: warm (bytes/query, recall) off, on = {off_on:?}"
        );
        emit_probe(
            "filter_region",
            serde_json::json!({
                "corpus_n": corpus.base.len(),
                "top_k": top_k,
                "partitions": partitions,
                "selectivity": selectivity,
                "warm_off_on": off_on,
            }),
        )?;
    }
    Ok(())
}

/// A Parquet corpus (for example the 384-d Hacker News MiniLM export), read
/// with the same loader the user-facing tool uses. Columns `id` and `vector`;
/// the metric is cosine and the ground truth is a brute force over the rows.
#[tokio::test]
#[ignore = "eval: needs a Parquet corpus and a quiet machine; run with --ignored"]
async fn quant_matrix_parquet_corpus_eval() -> Result<()> {
    measure_default_parquet(false).await
}

async fn measure_default_parquet(with_polish: bool) -> Result<()> {
    let _serial = harness::serial_leg();
    harness::require_survivor_cache(true)?;
    let Some(corpus) = load_parquet_corpus()? else {
        return Ok(());
    };
    harness::set_gate("PROXIMADB_PAX_RERANK_QUANT", Some("sq8"));
    harness::set_gate("PROXIMADB_PAX_RABITQ_POOL", None);
    let metric = DistanceMetric::Cosine;
    let dir = tempfile::TempDir::new()?;
    let flushed = corpus
        .flush(
            metric,
            format!(
                "file://{}",
                dir.path().join("quant_matrix_parquet").display()
            ),
            20_000,
        )
        .await?;
    measure_precision_arms(flushed, &corpus, top_k(), metric, with_polish).await
}

/// The survivors a segment keeps, swept on a Parquet corpus: the engine's
/// default and the same pinned sizes, so that two builds are compared like with
/// like. The survivor range cache must be disarmed, as for the pool sweep.
///
/// `compacted` measures the corpus after the engine merged its segments into
/// one. The shortlist is kept per segment, so a pinned size keeps fewer rows in
/// all there.
async fn measure_shortlist(
    corpus: &Corpus,
    top_k: usize,
    metric: DistanceMetric,
    compacted: bool,
) -> Result<()> {
    let mut multipliers = vec![None, Some(20), Some(10), Some(5), Some(2)];
    if compacted {
        multipliers.splice(1..1, [Some(500), Some(100), Some(50)]);
    }
    let ground_truth = corpus.ground_truth(top_k, metric)?;
    harness::set_gate("PROXIMADB_PAX_RERANK_QUANT", Some("sq8"));
    harness::set_gate("PROXIMADB_PAX_RABITQ_POOL", None);
    let dir = tempfile::TempDir::new()?;
    let base = format!(
        "file://{}",
        dir.path().join("quant_matrix_shortlist").display()
    );
    let flushed = if compacted {
        corpus.flush_and_compact(metric, base, 20_000, &[]).await?
    } else {
        corpus.flush(metric, base, 20_000).await?
    };
    for multiplier in multipliers {
        let pool = multiplier.map(|multiplier: usize| (multiplier * top_k).to_string());
        harness::set_gate("PROXIMADB_PAX_RABITQ_POOL", pool.as_deref());
        let header = harness::cell_header(corpus, &flushed, top_k, metric, "warm");
        let warm = harness::measure_warm(&flushed, corpus, &ground_truth, top_k, metric).await?;
        let header = CellHeader {
            tier1: "rabitq".into(),
            rerank_tier: "sq8".into(),
            // After compaction the engine sizes its default from the rows of the
            // cells it probes, a count the harness does not see.
            pool_m: header.pool_m.filter(|_| pool.is_some() || !compacted),
            ..header
        };
        emit_cell(header, warm)?;
    }
    harness::set_gate("PROXIMADB_PAX_RABITQ_POOL", None);
    Ok(())
}

/// The shortlist sweep on a Parquet corpus (cosine), nine segments.
#[tokio::test]
#[ignore = "eval: needs a Parquet corpus and a quiet machine; run with --ignored"]
async fn quant_matrix_parquet_shortlist_eval() -> Result<()> {
    shortlist_on_parquet(false).await
}

async fn shortlist_on_parquet(compacted: bool) -> Result<()> {
    let _serial = harness::serial_leg();
    harness::require_survivor_cache(false)?;
    let Some(corpus) = load_parquet_corpus()? else {
        return Ok(());
    };
    measure_shortlist(&corpus, top_k(), DistanceMetric::Cosine, compacted).await
}

/// The shortlist sweep on a Parquet corpus (cosine) after a full compaction
/// into one segment.
#[tokio::test]
#[ignore = "eval: needs a Parquet corpus and a quiet machine; run with --ignored"]
async fn quant_matrix_parquet_shortlist_compacted_eval() -> Result<()> {
    shortlist_on_parquet(true).await
}

/// ADR-104 D7, mode 3: the exact final polish through the engine, on one
/// flush. The default cascade's SQ8 rerank first (its cold cell too), then a
/// collection that names a polish of the top `c·k` for `c` = 2 and 4 — the
/// in-memory probe's answers (`quant_probe_polish`). One flush serves every
/// arm: the polish changes nothing on disk, its tag is read when the query
/// runs, and its reads (the exact rows) are never cached, so a warmed arm pays
/// them in full. Every arm is warmed immediately before it is measured.
async fn measure_precision_arms(
    mut flushed: Flushed,
    corpus: &Corpus,
    top_k: usize,
    metric: DistanceMetric,
    with_polish: bool,
) -> Result<()> {
    use proximadb::storage::engines::sst::segment_format::CacheTier;

    emit_cold_and_warm(&flushed, corpus, top_k, metric, default_arm).await?;
    if !with_polish {
        return Ok(());
    }
    let ground_truth = corpus.ground_truth(top_k, metric)?;
    for factor in [2u32, 4] {
        flushed
            .collection
            .config
            .as_mut()
            .context("flushed collection needs a config")?
            .tags
            .push(format!("pax_rerank_polish:{factor}"));
        let warm = harness::measure_warm(&flushed, corpus, &ground_truth, top_k, metric).await?;
        ensure!(
            warm.tier_bytes(CacheTier::Polish) > 0,
            "the c={factor} arm did not read any Region C rows"
        );
        emit_cell(
            CellHeader {
                rerank_tier: format!("sq8+exact_polish_c{factor}"),
                ..default_arm(harness::cell_header(
                    corpus, &flushed, top_k, metric, "warm",
                ))
            },
            warm,
        )?;
    }
    Ok(())
}

/// The polish legs on SIFT (Euclidean), with the engine's caches as shipped.
#[tokio::test]
#[ignore = "eval: needs the SIFT corpus and a quiet machine; run with --ignored"]
async fn quant_matrix_polish_eval() -> Result<()> {
    measure_default_sift(true).await
}

/// The polish legs on the Parquet corpus (cosine), where the probe found `c`
/// = 4 worth more than 2.
#[tokio::test]
#[ignore = "eval: needs a Parquet corpus and a quiet machine; run with --ignored"]
async fn quant_matrix_polish_parquet() -> Result<()> {
    measure_default_parquet(true).await
}

// ---------------------------------------------------------------------------
// In-memory recall probes (no engine)
// ---------------------------------------------------------------------------

/// A way of scoring every code from a rotated query: the stage-1 scores, lower
/// is nearer. One probe compares several variants at equal shortlist sizes. A
/// variant may borrow from its probe (the code's dimension, for a prefix).
type ScoringVariant<'a> = dyn Fn(&Coded, &[f32]) -> Vec<f32> + 'a;

/// Every base vector under the production encoder and rotation, plus, when
/// asked for, the second bit plane the two-plane probe scores with.
struct Coded {
    params: RaBitQParams,
    rotation: Rotation,
    codes: Vec<RaBitQCode>,
    /// The same vectors as the engine's two-plane codes; empty when not requested.
    two_plane: Vec<RaBitQCode>,
    /// The metric of the probe's exact top-k and of the engine's stage-1 tables
    /// it ranks by ([`Self::engine_scores`]).
    metric: DistanceMetric,
}

impl Coded {
    fn encode(base: &[Vec<f32>], with_second_plane: bool, metric: DistanceMetric) -> Result<Self> {
        let dim = base.first().map_or(0, Vec::len);
        let refs: Vec<&[f32]> = base.iter().map(Vec::as_slice).collect();
        let params = fit_params(&refs, dim, PROBE_SEED);
        let rotation = Rotation::build(dim, PROBE_SEED)?;
        let codes = base
            .par_iter()
            .map(|vector| encode(vector, &params, &rotation))
            .collect();
        let two_plane = if with_second_plane {
            let params = RaBitQParams {
                seed: RaBitQPlanes::Two.mark_seed(params.seed),
                ..params.clone()
            };
            base.par_iter()
                .map(|vector| encode(vector, &params, &rotation))
                .collect()
        } else {
            Vec::new()
        };
        Ok(Self {
            params,
            rotation,
            codes,
            two_plane,
            metric,
        })
    }

    /// The exact top-`k` of `query`.
    fn truth(&self, corpus: &Corpus, query: &[f32], top_k: usize) -> Result<HashSet<usize>> {
        Ok(
            harness::brute_force_topk(&corpus.base, query, top_k, self.metric, |_| true)?
                .into_iter()
                .collect(),
        )
    }

    /// The exact top-`k` of `query` and the query's rotated form.
    fn prepare(
        &self,
        corpus: &Corpus,
        query: &[f32],
        top_k: usize,
    ) -> Result<(HashSet<usize>, Vec<f32>)> {
        Ok((
            self.truth(corpus, query, top_k)?,
            rotate_query(query, &self.params, &self.rotation)?,
        ))
    }

    /// Stage-1 scores (lower = nearer) of every code, from the engine's own
    /// tables for `query`: what the cascade ranks by under the probe's metric.
    fn engine_scores(&self, query: &[f32]) -> Result<Vec<f32>> {
        let metric = match self.metric {
            DistanceMetric::Euclidean => RankMetric::L2,
            DistanceMetric::Cosine => RankMetric::Cosine,
            DistanceMetric::DotProduct => RankMetric::DotProduct,
            other => bail!("the cascade does not rank by {other:?}"),
        };
        let lut = rank_lut(query, &self.params, &self.rotation, metric)?;
        Ok(self
            .codes
            .iter()
            .map(|code| match metric {
                RankMetric::L2 => lut.l2_rank_score(code),
                _ => lut.ip_rank_score(code),
            })
            .collect())
    }

    /// Stage-1 squared-L2 scores (lower = nearer) of every code, read on the
    /// first `dims` coordinates of the sign plane.
    fn l2_scores(&self, q_rotated: &[f32], dims: usize) -> Vec<f32> {
        self.codes
            .iter()
            .map(|code| rabitq_stage1_l2_score(code, q_rotated, dims))
            .collect()
    }

    /// Stage-1 squared-L2 scores of every two-plane code.
    fn scores_two_plane(&self, q_rotated: &[f32]) -> Vec<f32> {
        self.two_plane
            .iter()
            .map(|code| code.l2_rank_score(q_rotated))
            .collect()
    }
}

/// The `pool` rows a stage-1 ranking keeps.
fn shortlist(scores: &[f32], pool: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    if order.len() > pool {
        order.select_nth_unstable_by(pool, |a, b| scores[*a].total_cmp(&scores[*b]));
        order.truncate(pool);
    }
    order
}

/// How many of the `pool` best-scored rows are true neighbours.
fn hits_in(scores: &[f32], pool: usize, truth: &HashSet<usize>) -> usize {
    shortlist(scores, pool)
        .into_iter()
        .filter(|index| truth.contains(index))
        .count()
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len().max(1) as f64
}

/// Score every query with each variant and return, per pool and variant, the
/// mean recall@`top_k` of the variant's shortlist.
fn sweep(
    corpus: &Corpus,
    coded: &Coded,
    pools: &[usize],
    top_k: usize,
    variants: &[&ScoringVariant<'_>],
) -> Result<Vec<Vec<f64>>> {
    let mut samples = vec![vec![Vec::new(); variants.len()]; pools.len()];
    for query in &corpus.queries {
        let (truth, q_rotated) = coded.prepare(corpus, query, top_k)?;
        let scored: Vec<Vec<f32>> = variants
            .iter()
            .map(|score| score(coded, q_rotated.as_slice()))
            .collect();
        for (pool_index, pool) in pools.iter().enumerate() {
            for (variant, scores) in scored.iter().enumerate() {
                let recall = hits_in(scores, *pool, &truth) as f64 / top_k as f64;
                samples[pool_index][variant].push(recall);
            }
        }
    }
    Ok(samples
        .iter()
        .map(|per_pool| per_pool.iter().map(|values| mean(values)).collect())
        .collect())
}

/// One probe line per pool. `rows[i]` holds the recall columns of `pools[i]`,
/// named by `columns` in the emitted cell.
fn emit_probe_rows(
    kind: &str,
    corpus: &Corpus,
    top_k: usize,
    pools: &[usize],
    columns: &[&str],
    rows: &[Vec<f64>],
) -> Result<()> {
    for (pool, row) in pools.iter().zip(rows) {
        eprintln!("{kind} probe, pool {pool}: {row:?}");
        emit_probe(
            kind,
            serde_json::json!({
                "corpus_n": corpus.base.len(),
                "dim": corpus.dimension(),
                "top_k": top_k,
                "pool_m": pool,
                "recall_columns": columns,
                "recall_at_k": row,
            }),
        )?;
    }
    Ok(())
}

/// Run one probe end to end: score every query with each variant at every
/// shortlist size the harness evaluates, then print and emit its rows.
fn run_probe(
    kind: &str,
    corpus: &Corpus,
    coded: &Coded,
    columns: &[&str],
    variants: &[&ScoringVariant<'_>],
) -> Result<()> {
    let top_k = top_k();
    let pools = harness::probe_shortlist_sizes(top_k, corpus.base.len());
    let rows = sweep(corpus, coded, &pools, top_k, variants)?;
    emit_probe_rows(kind, corpus, top_k, &pools, columns, &rows)
}

/// G3. Recall of the exact top-`k` inside a shortlist chosen by the first
/// 1/2, 1/4 and 1/8 of the rotated code, against the whole code, at equal
/// shortlist sizes. Columns: recall from 1/1, 1/2, 1/4, 1/8 of the code. A
/// prefix is a random sketch of the whole vector only if the rotation mixes
/// every dimension; this measures whether that holds well enough to read a
/// fraction of the code bytes.
#[test]
#[ignore = "eval: needs the SIFT corpus and a quiet machine; run with --ignored"]
fn quant_probe_prefix_recall() -> Result<()> {
    let Some((_serial, corpus)) = probe_corpus()? else {
        return Ok(());
    };
    let coded = Coded::encode(&corpus.base, false, EUCLIDEAN)?;
    let dim = coded.params.dim;
    let whole = |coded: &Coded, q: &[f32]| coded.l2_scores(q, dim);
    let half = |coded: &Coded, q: &[f32]| coded.l2_scores(q, dim / 2);
    let quarter = |coded: &Coded, q: &[f32]| coded.l2_scores(q, dim / 4);
    let eighth = |coded: &Coded, q: &[f32]| coded.l2_scores(q, (dim / 8).max(8));
    run_probe(
        "prefix_recall",
        &corpus,
        &coded,
        &["whole", "half", "quarter", "eighth"],
        &[&whole, &half, &quarter, &eighth],
    )
}

/// Does a second bit plane (sign plus a magnitude class) rank better than the
/// sign plane alone at equal shortlist size? Columns: recall from the sign
/// plane, recall from both planes. The levels and the class boundary are the
/// Lloyd–Max quantizer of a standard normal, because a rotated unit residual's
/// coordinates behave that way; a per-vector factor corrects the estimator the
/// way the one-plane factor does. The second plane costs `dim/8` more bytes per
/// vector.
#[test]
#[ignore = "eval: needs the SIFT corpus and a quiet machine; run with --ignored"]
fn quant_probe_two_plane() -> Result<()> {
    let Some((_serial, corpus)) = probe_corpus()? else {
        return Ok(());
    };
    let coded = Coded::encode(&corpus.base, true, EUCLIDEAN)?;
    ensure!(!coded.two_plane.is_empty(), "second plane was requested");
    let dim = coded.params.dim;
    let one = |coded: &Coded, q: &[f32]| coded.l2_scores(q, dim);
    let both = |coded: &Coded, q: &[f32]| coded.scores_two_plane(q);
    run_probe(
        "two_plane",
        &corpus,
        &coded,
        &["sign_plane", "sign_and_magnitude"],
        &[&one, &both],
    )?;
    emit_probe(
        "two_plane",
        serde_json::json!({"extra_bytes_per_vector": dim.div_ceil(8)}),
    )
}

#[derive(Clone, Copy)]
enum Precision {
    Sq8,
    Fp16,
    Top1Byte,
    Top2Bytes,
    Exact,
}

/// The metric distance between the f32 `query` and a row of `corpus` as stored
/// at `precision`, with the query kept at f32. SQ8 here is the PAX rerank tier:
/// one affine scale over the whole corpus. The query's norm is constant for a
/// query, so cosine ranking needs only the stored row's norm.
fn distance_at_precision(
    corpus: &Corpus,
    metric: DistanceMetric,
) -> impl Fn(&[f32], usize, Precision) -> f32 + '_ {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for value in corpus.base.iter().flatten() {
        lo = lo.min(*value);
        hi = hi.max(*value);
    }
    let span = (hi - lo).max(1e-12);
    move |query: &[f32], row: usize, precision: Precision| -> f32 {
        let round = |value: f32| match precision {
            Precision::Sq8 => {
                ((value - lo) / span * 255.0).round().clamp(0.0, 255.0) / 255.0 * span + lo
            }
            Precision::Fp16 => half::f16::from_f32(value).to_f32(),
            Precision::Top1Byte => f32::from_bits(value.to_bits() & 0xFF00_0000),
            Precision::Top2Bytes => f32::from_bits(value.to_bits() & 0xFFFF_0000),
            Precision::Exact => value,
        };
        let mut squared = 0.0f32;
        let mut dot = 0.0f32;
        let mut norm = 0.0f32;
        for (&a, &b) in corpus.base[row].iter().zip(query.iter()) {
            let stored = round(a);
            squared += (stored - b) * (stored - b);
            dot += stored * b;
            norm += stored * stored;
        }
        match metric {
            DistanceMetric::Cosine => 1.0 - dot / norm.sqrt().max(1e-12),
            _ => squared,
        }
    }
}

/// `candidates` in ascending order of `score`.
fn ranked_by(candidates: &[usize], score: impl Fn(usize) -> f32) -> Vec<usize> {
    let mut ranked: Vec<(usize, f32)> = candidates.iter().map(|row| (*row, score(*row))).collect();
    ranked.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
    ranked.into_iter().map(|(row, _)| row).collect()
}

/// How many true neighbours are in the first `top_k` of `ranked`.
fn true_in_top_k(ranked: &[usize], top_k: usize, is_true: &impl Fn(&usize) -> bool) -> usize {
    ranked.iter().take(top_k).filter(|row| is_true(row)).count()
}

/// Visit each query's RaBitQ shortlist at every requested pool size.
fn visit_probe_shortlists(
    corpus: &Corpus,
    metric: DistanceMetric,
    top_k: usize,
    pools: &[usize],
    mut evaluate: impl FnMut(usize, &[f32], &[usize], &HashSet<usize>),
) -> Result<()> {
    let coded = Coded::encode(&corpus.base, false, metric)?;
    for query in &corpus.queries {
        let truth = coded.truth(corpus, query, top_k)?;
        let scores = coded.engine_scores(query)?;
        for (index, &pool) in pools.iter().enumerate() {
            evaluate(index, query, &shortlist(&scores, pool), &truth);
        }
    }
    Ok(())
}

fn mean_probe_samples(samples: &[Vec<Vec<f64>>]) -> Vec<Vec<f64>> {
    samples
        .iter()
        .map(|per_pool| per_pool.iter().map(|values| mean(values)).collect())
        .collect()
}

/// G1. Does reranking from a finer stored precision than SQ8 buy recall? A
/// shortlist is chosen by the one-plane code; inside it, rows are re-ranked by
/// metric distances computed from each stored precision, with the query kept at
/// f32. Columns, after the shortlist's own recall: "sq8" (the PAX rerank tier:
/// one affine scale over the whole corpus), "fp16", "top_1_byte" (sign, top
/// exponent bits, one mantissa bit), "top_2_bytes" (bfloat16), "exact".
fn truncated_rerank_probe(corpus: &Corpus, metric: DistanceMetric) -> Result<()> {
    let top_k = top_k();
    let distance = distance_at_precision(corpus, metric);
    let variants = [
        ("sq8", Precision::Sq8),
        ("fp16", Precision::Fp16),
        ("top_1_byte", Precision::Top1Byte),
        ("top_2_bytes", Precision::Top2Bytes),
        ("exact", Precision::Exact),
    ];
    let pools = harness::probe_shortlist_sizes(top_k, corpus.base.len());
    // One recall sample per pool per column: the shortlist, then each variant.
    let mut samples = vec![vec![Vec::new(); variants.len() + 1]; pools.len()];
    visit_probe_shortlists(
        corpus,
        metric,
        top_k,
        &pools,
        |pool_index, query, candidates, truth| {
            let is_true = |row: &usize| truth.contains(row);
            samples[pool_index][0]
                .push(candidates.iter().filter(|row| is_true(row)).count() as f64 / top_k as f64);
            for (variant, (_, precision)) in variants.iter().enumerate() {
                let mut reranked: Vec<(usize, f32)> = candidates
                    .iter()
                    .map(|row| (*row, distance(query, *row, *precision)))
                    .collect();
                reranked.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
                let found = reranked
                    .iter()
                    .take(top_k)
                    .filter(|(row, _)| is_true(row))
                    .count();
                samples[pool_index][variant + 1].push(found as f64 / top_k as f64);
            }
        },
    )?;
    let rows = mean_probe_samples(&samples);
    let mut columns = vec!["shortlist"];
    columns.extend(variants.iter().map(|(name, _)| *name));
    eprintln!(
        "truncated-rerank probe ({metric:?}) columns: {}",
        columns.join(", ")
    );
    emit_probe_rows("truncated_rerank", corpus, top_k, &pools, &columns, &rows)
}

/// The `c` of an exact final polish: the `c·k` rows the SQ8 rerank ranks
/// highest are re-scored from the exact tier.
const POLISH_FACTORS: [usize; 5] = [1, 2, 4, 8, 16];

/// G1, the step after it: an exact final polish re-scores, from the exact tier,
/// the rows the SQ8 rerank ranks highest, and reads one exact row for every row
/// it re-scores. How many rows does it take to recover what SQ8 loses? A
/// shortlist is chosen by the one-plane code and ranked by SQ8; the best `c·k`
/// are re-ranked by the exact distance and cut to `k`. Columns: recall from the
/// SQ8 ranking alone, then with a polish of the top `c·k` for each `c` in
/// `POLISH_FACTORS`, then with the whole shortlist re-ranked exactly.
fn polish_probe(corpus: &Corpus, metric: DistanceMetric) -> Result<()> {
    let top_k = top_k();
    let distance = distance_at_precision(corpus, metric);
    let pools = harness::probe_shortlist_sizes(top_k, corpus.base.len());
    let mut columns = vec!["sq8".to_string()];
    columns.extend(
        POLISH_FACTORS
            .iter()
            .map(|factor| format!("polish_c{factor}")),
    );
    columns.push("polish_all".to_string());
    let mut samples = vec![vec![Vec::new(); columns.len()]; pools.len()];
    visit_probe_shortlists(
        corpus,
        metric,
        top_k,
        &pools,
        |pool_index, query, candidates, truth| {
            let is_true = |row: &usize| truth.contains(row);
            let by_sq8 = ranked_by(candidates, |row| distance(query, row, Precision::Sq8));
            let by_exact = ranked_by(&by_sq8, |row| distance(query, row, Precision::Exact));
            samples[pool_index][0]
                .push(true_in_top_k(&by_sq8, top_k, &is_true) as f64 / top_k as f64);
            // The polish keeps the first `kept` of the SQ8 order and ranks them
            // by the exact distance: the exact order of a prefix of `by_sq8`.
            let mut prefix: Vec<usize> = Vec::new();
            for (column, factor) in POLISH_FACTORS.iter().enumerate() {
                let kept = (factor * top_k).min(by_sq8.len());
                prefix.extend(by_sq8[prefix.len()..kept].iter().copied());
                let order = ranked_by(&prefix, |row| distance(query, row, Precision::Exact));
                samples[pool_index][column + 1]
                    .push(true_in_top_k(&order, top_k, &is_true) as f64 / top_k as f64);
            }
            let last = columns.len() - 1;
            samples[pool_index][last]
                .push(true_in_top_k(&by_exact, top_k, &is_true) as f64 / top_k as f64);
        },
    )?;
    let rows = mean_probe_samples(&samples);
    eprintln!("polish probe ({metric:?}) columns: {}", columns.join(", "));
    let names: Vec<&str> = columns.iter().map(String::as_str).collect();
    emit_probe_rows("polish", corpus, top_k, &pools, &names, &rows)
}

/// Product quantization as the unified engine ships it (TD-QTIER-7 part 2),
/// on its own and in memory — no storage engine, no scan, no rerank. The
/// codebook is trained by `UnifiedQuantizationEngine::train_pq_codebook` on
/// the first [`PQ_TRAINING_ROWS`] rows (one k-means per subspace, 256
/// centroids, 8 subspaces of 16 coordinates on SIFT), every row is encoded by
/// `quantize_to_pq` (nearest centroid), and each query is ranked over every
/// row by the distance kernel's asymmetric lookup tables (Euclidean, SIFT's
/// metric). Recall@10 is the overlap of that ranking with the exact top-10
/// (`Corpus::ground_truth`). Also reports the bytes a vector occupies as codes
/// and the encode time per vector (wall time over all cores, and on one
/// thread), so the ledger row carries the compression and the cost beside the
/// recall. A recall probe: it is never a performance claim, and the k-means
/// start is unseeded, so two runs may differ by about a hundredth.
#[tokio::test]
#[ignore = "eval: needs the SIFT corpus and a quiet machine; run with --ignored"]
async fn quant_probe_pq_recall() -> Result<()> {
    let _serial = harness::serial_leg();
    let Some(corpus) = load_sift(None)? else {
        return Ok(());
    };
    pq_recall_probe(&corpus, EUCLIDEAN).await
}

/// Rows the PQ codebook is trained on: the engine's documented sample size.
const PQ_TRAINING_ROWS: usize = 10_000;
/// Subspaces per vector: the NOVA default of 8 segments, 16 coordinates each
/// on SIFT, one byte per code.
const PQ_SUBSPACES: usize = 8;
const PQ_BITS: u8 = 8;
/// Rows the single-thread encode timing covers.
const PQ_SEQUENTIAL_ENCODE_ROWS: usize = 10_000;

async fn pq_recall_probe(corpus: &Corpus, metric: DistanceMetric) -> Result<()> {
    let top_k = top_k();
    let rows = corpus.base.len();
    ensure!(
        rows >= PQ_TRAINING_ROWS,
        "PQ recall needs at least {PQ_TRAINING_ROWS} rows, got {rows}"
    );
    ensure!(
        rows > top_k,
        "PQ recall needs more than {top_k} rows, got {rows}"
    );
    let dimension = corpus.dimension();
    ensure!(
        dimension.is_multiple_of(PQ_SUBSPACES),
        "the probe assumes {PQ_SUBSPACES} subspaces split the {dimension} coordinates evenly"
    );

    let distance_compute = Arc::new(UnifiedDistanceCompute::new(metric));
    let store = Arc::new(InMemoryCodebookStore::new());
    let engine = UnifiedQuantizationEngine::new(distance_compute.clone(), store);
    let codebook_id = "pq_recall_probe";

    let train_started = std::time::Instant::now();
    engine
        .train_pq_codebook(
            &corpus.base[..PQ_TRAINING_ROWS],
            PQ_SUBSPACES,
            PQ_BITS,
            codebook_id,
        )
        .await
        .context("train the PQ codebook")?;
    let train_s = train_started.elapsed().as_secs_f64();

    // The synchronous encoder finds the codebook training left in the engine.
    let encode_started = std::time::Instant::now();
    let codes: Vec<Vec<u8>> = corpus
        .base
        .par_iter()
        .map(|vector| engine.quantize_to_pq(vector, codebook_id, PQ_SUBSPACES, PQ_BITS as u32))
        .collect::<Result<Vec<_>>>()
        .context("encode the corpus")?;
    let encode_s = encode_started.elapsed().as_secs_f64();

    // The per-vector encode cost on one thread, for the first
    // `PQ_SEQUENTIAL_ENCODE_ROWS` rows (the figure above is wall time over
    // all cores).
    let sequential_rows = PQ_SEQUENTIAL_ENCODE_ROWS.min(rows);
    let sequential_started = std::time::Instant::now();
    for vector in &corpus.base[..sequential_rows] {
        engine.quantize_to_pq(vector, codebook_id, PQ_SUBSPACES, PQ_BITS as u32)?;
    }
    let sequential_us = sequential_started.elapsed().as_secs_f64() * 1e6 / sequential_rows as f64;

    let codebook = engine
        .codebook(codebook_id)
        .await
        .context("reload the codebook")?;
    let CodebookData::ProductQuantization { centroids, .. } = &codebook.data else {
        bail!("the trained codebook is not a product-quantization one");
    };
    ensure!(
        centroids
            .iter()
            .all(|subspace| subspace.len() == 1 << PQ_BITS),
        "every subspace must have {} centroids",
        1 << PQ_BITS
    );
    let views: Vec<Vec<&[f32]>> = centroids
        .iter()
        .map(|subspace| subspace.iter().map(Vec::as_slice).collect())
        .collect();
    let views = Arc::new(views);

    // One query per rayon task; each ranks every row by its codes (eight
    // lookups a row), then the top-k is compared with the exact set.
    let truth = corpus.ground_truth(top_k, metric)?;
    let compute = distance_compute.clone();
    let hits: Vec<usize> = truth
        .par_iter()
        .zip(&corpus.queries)
        .map(|(truth, query)| -> Result<usize> {
            let tables = compute.pq_distance_tables(query, &views, &metric)?;
            let mut scored = Vec::with_capacity(codes.len());
            for (row, row_codes) in codes.iter().enumerate() {
                let raw = tables.distance(row_codes)?;
                scored.push((
                    row,
                    if metric == DistanceMetric::DotProduct {
                        -raw
                    } else {
                        raw
                    },
                ));
            }
            let pivot = top_k.min(scored.len() - 1);
            scored.select_nth_unstable_by(pivot, |a, b| a.1.total_cmp(&b.1));
            Ok(scored[..top_k]
                .iter()
                .filter(|(row, _)| truth.contains(&corpus.ids[*row]))
                .count())
        })
        .collect::<Result<Vec<_>>>()?;
    let recall = hits.iter().sum::<usize>() as f64 / (top_k as f64 * hits.len() as f64);

    let code_bytes = PQ_SUBSPACES * PQ_BITS.div_ceil(8) as usize;
    let codebook_bytes: usize = centroids
        .iter()
        .map(|subspace| subspace.iter().map(|c| c.len()).sum::<usize>())
        .sum::<usize>()
        * std::mem::size_of::<f32>();
    eprintln!(
        "pq-recall probe: N={rows} dim={dimension} m={PQ_SUBSPACES} k={} metric={metric:?} top-{top_k}: \\
         recall@{top_k} {recall:.4} over {} queries; {code_bytes} bytes/vector (f32 {}); \\
         encode {encode_s:.2} s wall for all rows, {:.2} us/vector on one thread; \
         train {train_s:.1} s on {PQ_TRAINING_ROWS} rows; codebook {} KiB",
        1 << PQ_BITS,
        hits.len(),
        dimension * 4,
        sequential_us,
        codebook_bytes / 1024,
    );
    emit_probe(
        "pq_recall",
        serde_json::json!({
            "corpus_n": rows,
            "dim": dimension,
            "subspaces": PQ_SUBSPACES,
            "centroids_per_subspace": 1 << PQ_BITS,
            "bits_per_code": PQ_BITS,
            "metric": format!("{metric:?}"),
            "top_k": top_k,
            "queries": hits.len(),
            "recall_at_k": recall,
            "bytes_per_vector": code_bytes,
            "f32_bytes_per_vector": dimension * 4,
            "encode_wall_s": encode_s,
            "encode_us_per_vector_single_thread": sequential_us,
            "train_s": train_s,
            "training_rows": PQ_TRAINING_ROWS,
            "codebook_bytes": codebook_bytes,
        }),
    )
}

/// G1 on SIFT (Euclidean).
#[test]
#[ignore = "eval: needs the SIFT corpus and a quiet machine; run with --ignored"]
fn quant_probe_truncated_rerank() -> Result<()> {
    let Some((_serial, corpus)) = probe_corpus()? else {
        return Ok(());
    };
    truncated_rerank_probe(&corpus, EUCLIDEAN)
}

/// G1 on real embeddings: the same probe on the Parquet corpus (cosine). SQ8's
/// error is relative to the corpus's value range, so SIFT's answer does not
/// transfer to normalised embeddings.
#[test]
#[ignore = "eval: needs a Parquet corpus and a quiet machine; run with --ignored"]
fn quant_probe_truncated_rerank_parquet() -> Result<()> {
    let _serial = harness::serial_leg();
    let Some(corpus) = load_parquet_corpus()? else {
        return Ok(());
    };
    truncated_rerank_probe(&corpus, DistanceMetric::Cosine)
}

/// The polish curve on SIFT (Euclidean): recall against the number of rows an
/// exact final polish re-scores.
#[test]
#[ignore = "eval: needs the SIFT corpus and a quiet machine; run with --ignored"]
fn quant_probe_polish() -> Result<()> {
    let Some((_serial, corpus)) = probe_corpus()? else {
        return Ok(());
    };
    polish_probe(&corpus, EUCLIDEAN)
}

/// The polish curve on real embeddings (the Parquet corpus, cosine).
#[test]
#[ignore = "eval: needs a Parquet corpus and a quiet machine; run with --ignored"]
fn quant_probe_polish_parquet() -> Result<()> {
    let _serial = harness::serial_leg();
    let Some(corpus) = load_parquet_corpus()? else {
        return Ok(());
    };
    polish_probe(&corpus, DistanceMetric::Cosine)
}
