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
//!
//! In-memory recall probes (the codec alone, against a brute-force oracle; they
//! answer a go/no-go question and are never a performance claim):
//!   `quant_probe_prefix_recall`         G3  ranking on a prefix of the code
//!   `quant_probe_two_plane`                 a sign plane plus a magnitude plane
//!   `quant_probe_truncated_rerank`     G1  rerank from truncated f32 bit planes,
//!                                           on SIFT (Euclidean) and, through
//!                                           `..._parquet`, on the Parquet corpus (cosine)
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
//! when no search is in flight. nextest isolates each test in its own process.

use anyhow::{Context, Result, ensure};
use proximadb::bench::io_cost::{
    self as harness, CellAccumulator, CellHeader, Corpus, Flushed, IoCostCell,
};
use proximadb::compute::distance_computation::DistanceMetric;
use proximadb_codec::functions::rabitq::{
    RaBitQCode, RaBitQParams, encode, fit_params, rotate_query,
};
use proximadb_codec::functions::rotation::Rotation;
use rayon::prelude::*;
use std::collections::{BTreeSet, HashSet};
use std::path::PathBuf;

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
    cell.emit()?;
    let tiers: Vec<(&String, f64)> = cell
        .tier_bytes_per_query
        .iter()
        .map(|(tier, bytes)| (tier, bytes / 1e6))
        .collect();
    eprintln!(
        "{corpus} N={n} {metric} top-{top_k} [{cache}, selectivity {selectivity:?}, \
         filter region {region:?}, pool {pool:?}]: recall {recall:.4} over {queries} queries; \
         {gets:.2} GETs/query, {mib:.2} MiB/query, p50/p95 {p50}/{p95} us, route {route}; \
         MiB/query by tier {tiers:?}; {segments:?} L0 segments, flush {flush_s:.1} s",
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
        mib = cell.bytes_per_query / 1e6,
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

/// Fail unless the engine's survivor range cache is in the state this leg
/// needs (see the module doc). The cache is created once per process, so the
/// check reads the gate the engine read, not a setting of this test.
fn require_survivor_cache(armed: bool) -> Result<()> {
    ensure!(
        harness::survivor_cache_armed() == armed,
        "this leg needs the engine's survivor range cache {}: run it with PROXIMADB_SURVIVOR_CACHE_BUDGET_MB={}",
        if armed { "armed" } else { "disarmed" },
        if armed {
            "unset or a positive budget"
        } else {
            "0"
        },
    );
    Ok(())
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
    require_survivor_cache(false)?;
    let top_k = top_k();
    let Some(corpus) = load_sift(None)? else {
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

/// top-k 10 or 100 (`PROXIMADB_SIFT_TOP_K`) on a flush of its own, with the
/// engine's caches as shipped. This is the leg that reports the shipped
/// configuration; the other legs disarm the survivor range cache so that their
/// arms are comparable. Run it once per top-k, in a process per top-k.
#[tokio::test]
#[ignore = "eval: needs the SIFT corpus and a quiet machine; run with --ignored"]
async fn quant_matrix_top_k_eval() -> Result<()> {
    require_survivor_cache(true)?;
    let top_k = top_k();
    let Some(corpus) = load_sift(None)? else {
        return Ok(());
    };
    harness::set_gate("PROXIMADB_PAX_RERANK_QUANT", Some("sq8"));
    harness::set_gate("PROXIMADB_PAX_RABITQ_POOL", None);
    let dir = tempfile::TempDir::new()?;
    let flushed = flushed(&corpus, &dir, "quant_matrix_top_k").await?;
    emit_cold_and_warm(&flushed, &corpus, top_k, EUCLIDEAN, default_arm).await?;
    Ok(())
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
    require_survivor_cache(false)?;
    let top_k = top_k();
    let Some(corpus) = load_sift(None)? else {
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
    require_survivor_cache(false)?;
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
    require_survivor_cache(true)?;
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
    emit_cold_and_warm(&flushed, &corpus, top_k(), metric, default_arm).await?;
    Ok(())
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
    /// (magnitude-class bits, per-vector factor) for every vector; empty when
    /// not requested.
    second_plane: Vec<(Vec<u8>, f32)>,
    /// The metric the probe ranks by. It selects the stage-1 estimator the
    /// engine uses for that metric: L2 or the inner-product proxy (cosine).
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
        let second_plane = if with_second_plane {
            let scale = 1.0 / (dim as f32).sqrt();
            base.par_iter()
                .map(|vector| second_plane_of(vector, &params, &rotation, scale))
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        Ok(Self {
            params,
            rotation,
            codes,
            second_plane,
            metric,
        })
    }

    /// The exact top-`k` of `query` and the query's rotated form.
    fn prepare(
        &self,
        corpus: &Corpus,
        query: &[f32],
        top_k: usize,
    ) -> Result<(HashSet<usize>, Vec<f32>)> {
        let truth = harness::brute_force_topk(&corpus.base, query, top_k, self.metric, |_| true)?
            .into_iter()
            .collect();
        Ok((truth, rotate_query(query, &self.params, &self.rotation)?))
    }

    /// Stage-1 scores (lower = nearer) of every code, read on the first `dims`
    /// coordinates of the sign plane.
    fn scores(&self, q_rotated: &[f32], dims: usize) -> Vec<f32> {
        self.codes
            .iter()
            .map(|code| self.rank_score(code, q_rotated, dims))
            .collect()
    }

    /// Stage-1 scores of every code from both planes (L2 estimator only: the
    /// two-plane probe runs on SIFT).
    fn scores_two_plane(&self, q_rotated: &[f32]) -> Vec<f32> {
        let (inner, outer) = lloyd_max_levels(self.params.dim);
        self.codes
            .iter()
            .zip(&self.second_plane)
            .map(|(code, (plane, factor))| {
                let mut acc = 0.0f32;
                for (coordinate, &q) in q_rotated.iter().enumerate() {
                    let in_byte = 1u8 << (coordinate % 8);
                    let sign = if code.bits[coordinate / 8] & in_byte != 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    let magnitude = if plane[coordinate / 8] & in_byte != 0 {
                        outer
                    } else {
                        inner
                    };
                    acc += sign * magnitude * q;
                }
                let r = code.dist_to_centroid;
                r * r - 2.0 * r * acc * factor
            })
            .collect()
    }

    /// The cascade's stage-1 ranking score for a code read on `dims`
    /// coordinates: the L2 estimator, or for cosine the inner-product proxy
    /// (`ip_rank_score`) negated so that lower is nearer.
    fn rank_score(&self, code: &RaBitQCode, q_rotated: &[f32], dims: usize) -> f32 {
        let r = code.dist_to_centroid;
        match self.metric {
            DistanceMetric::Cosine => -r * prefix_ip(code, q_rotated, dims),
            _ => r * r - 2.0 * r * prefix_ip(code, q_rotated, dims),
        }
    }
}

/// Lloyd–Max levels for a standard normal, scaled to a unit vector's coordinates.
fn lloyd_max_levels(dim: usize) -> (f32, f32) {
    let scale = 1.0 / (dim as f32).sqrt();
    (0.4528 * scale, 1.5104 * scale)
}

/// The magnitude class of every rotated coordinate and the vector's factor
/// `1/⟨x̄, x̂₂⟩`, computed exactly as an encoder would store them.
fn second_plane_of(
    vector: &[f32],
    params: &RaBitQParams,
    rotation: &Rotation,
    scale: f32,
) -> Result<(Vec<u8>, f32)> {
    let dim = params.dim;
    let residual: Vec<f32> = vector
        .iter()
        .zip(&params.centroid)
        .map(|(&a, &b)| a - b)
        .collect();
    let norm = residual.iter().map(|x| x * x).sum::<f32>().sqrt();
    let unit: Vec<f32> = if norm > 1e-12 {
        residual.iter().map(|x| x / norm).collect()
    } else {
        vec![0.0; dim]
    };
    let (inner, outer) = lloyd_max_levels(dim);
    let boundary = 0.9817 * scale;
    let rotated = rotation.apply(&unit)?;
    let mut bits = vec![0u8; dim.div_ceil(8)];
    let mut agreement = 0.0f32;
    for (index, value) in rotated.iter().enumerate() {
        let is_outer = value.abs() >= boundary;
        if is_outer {
            bits[index / 8] |= 1u8 << (index % 8);
        }
        agreement += value.abs() * if is_outer { outer } else { inner };
    }
    let factor = if agreement > 1e-6 {
        1.0 / agreement
    } else {
        0.0
    };
    Ok((bits, factor))
}

/// `⟨x̄, q̃⟩` estimated from the first `dims` coordinates of the code: the
/// production `binary_dot` restricted to a prefix. The `1/√D` stays that of the
/// whole dimension because each code coordinate is `±1/√D`.
fn prefix_ip(code: &RaBitQCode, q_rotated: &[f32], dims: usize) -> f32 {
    let inv_sqrt_d = 1.0 / (q_rotated.len() as f32).sqrt();
    let mut acc = 0.0f32;
    for index in 0..dims.min(q_rotated.len()) {
        let sign = if code.bits[index / 8] & (1u8 << (index % 8)) != 0 {
            1.0
        } else {
            -1.0
        };
        acc += sign * q_rotated[index];
    }
    acc * inv_sqrt_d * code.inv_factor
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

/// Shortlist sizes a probe evaluates, deduplicated and clamped to `[top_k, n]`.
fn probe_pools(top_k: usize, n: usize) -> Vec<usize> {
    [10usize, 50]
        .into_iter()
        .map(|mult| mult * top_k)
        .chain([1000, n.div_ceil(100)])
        .filter(|pool| *pool >= top_k)
        .map(|pool| pool.min(n))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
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

/// One probe line per pool. `rows[i]` holds the recall columns of `pools[i]`.
fn emit_probe_rows(
    kind: &str,
    corpus: &Corpus,
    top_k: usize,
    pools: &[usize],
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
                "recall_at_k": row,
            }),
        )?;
    }
    Ok(())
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
    let top_k = top_k();
    let Some(corpus) = load_sift(None)? else {
        return Ok(());
    };
    let coded = Coded::encode(&corpus.base, false, EUCLIDEAN)?;
    let dim = coded.params.dim;
    let whole = |coded: &Coded, q: &[f32]| coded.scores(q, dim);
    let half = |coded: &Coded, q: &[f32]| coded.scores(q, dim / 2);
    let quarter = |coded: &Coded, q: &[f32]| coded.scores(q, dim / 4);
    let eighth = |coded: &Coded, q: &[f32]| coded.scores(q, (dim / 8).max(8));
    let pools = probe_pools(top_k, corpus.base.len());
    let rows = sweep(
        &corpus,
        &coded,
        &pools,
        top_k,
        &[&whole, &half, &quarter, &eighth],
    )?;
    emit_probe_rows("prefix_recall", &corpus, top_k, &pools, &rows)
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
    let top_k = top_k();
    let Some(corpus) = load_sift(None)? else {
        return Ok(());
    };
    let coded = Coded::encode(&corpus.base, true, EUCLIDEAN)?;
    ensure!(!coded.second_plane.is_empty(), "second plane was requested");
    let dim = coded.params.dim;
    let one = |coded: &Coded, q: &[f32]| coded.scores(q, dim);
    let both = |coded: &Coded, q: &[f32]| coded.scores_two_plane(q);
    let pools = probe_pools(top_k, corpus.base.len());
    let rows = sweep(&corpus, &coded, &pools, top_k, &[&one, &both])?;
    emit_probe_rows("two_plane", &corpus, top_k, &pools, &rows)?;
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

/// G1. Does reranking from a finer stored precision than SQ8 buy recall? A
/// shortlist is chosen by the one-plane code; inside it, rows are re-ranked by
/// metric distances computed from each stored precision, with the query kept at
/// f32. Columns, after the shortlist's own recall: "sq8" (the PAX rerank tier:
/// one affine scale over the whole corpus), "fp16", "top_1_byte" (sign, top
/// exponent bits, one mantissa bit), "top_2_bytes" (bfloat16), "exact".
fn truncated_rerank_probe(corpus: &Corpus, metric: DistanceMetric) -> Result<()> {
    let top_k = top_k();
    let coded = Coded::encode(&corpus.base, false, metric)?;
    let dim = coded.params.dim;
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for value in corpus.base.iter().flatten() {
        lo = lo.min(*value);
        hi = hi.max(*value);
    }
    let span = (hi - lo).max(1e-12);
    let round = |precision: Precision, value: f32| match precision {
        Precision::Sq8 => {
            ((value - lo) / span * 255.0).round().clamp(0.0, 255.0) / 255.0 * span + lo
        }
        Precision::Fp16 => half::f16::from_f32(value).to_f32(),
        Precision::Top1Byte => f32::from_bits(value.to_bits() & 0xFF00_0000),
        Precision::Top2Bytes => f32::from_bits(value.to_bits() & 0xFFFF_0000),
        Precision::Exact => value,
    };
    // Squared L2 and 1 − cosine between the f32 `query` and a row as stored at
    // `precision`. The query's norm is constant for a query, so cosine ranking
    // needs only the stored row's norm.
    let distance = |query: &[f32], row: usize, precision: Precision| -> f32 {
        let mut squared = 0.0f32;
        let mut dot = 0.0f32;
        let mut norm = 0.0f32;
        for (&a, &b) in corpus.base[row].iter().zip(query.iter()) {
            let stored = round(precision, a);
            squared += (stored - b) * (stored - b);
            dot += stored * b;
            norm += stored * stored;
        }
        match metric {
            DistanceMetric::Cosine => 1.0 - dot / norm.sqrt().max(1e-12),
            _ => squared,
        }
    };
    let variants = [
        ("sq8", Precision::Sq8),
        ("fp16", Precision::Fp16),
        ("top_1_byte", Precision::Top1Byte),
        ("top_2_bytes", Precision::Top2Bytes),
        ("exact", Precision::Exact),
    ];
    let pools = probe_pools(top_k, corpus.base.len());
    // One recall sample per pool per column: the shortlist, then each variant.
    let mut samples = vec![vec![Vec::new(); variants.len() + 1]; pools.len()];
    for query in &corpus.queries {
        let (truth, q_rotated) = coded.prepare(corpus, query, top_k)?;
        let scores = coded.scores(&q_rotated, dim);
        for (pool_index, pool) in pools.iter().enumerate() {
            let candidates = shortlist(&scores, *pool);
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
        }
    }
    let rows: Vec<Vec<f64>> = samples
        .iter()
        .map(|per_pool| per_pool.iter().map(|values| mean(values)).collect())
        .collect();
    eprintln!(
        "truncated-rerank probe ({metric:?}) columns: shortlist, {}",
        variants
            .iter()
            .map(|(name, _)| *name)
            .collect::<Vec<_>>()
            .join(", ")
    );
    emit_probe_rows("truncated_rerank", corpus, top_k, &pools, &rows)
}

/// G1 on SIFT (Euclidean).
#[test]
#[ignore = "eval: needs the SIFT corpus and a quiet machine; run with --ignored"]
fn quant_probe_truncated_rerank() -> Result<()> {
    let Some(corpus) = load_sift(None)? else {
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
    let Some(corpus) = load_parquet_corpus()? else {
        return Ok(());
    };
    truncated_rerank_probe(&corpus, DistanceMetric::Cosine)
}

// ---------------------------------------------------------------------------
// Helper checks without a dataset
// ---------------------------------------------------------------------------

#[test]
fn quant_matrix_helpers_are_consistent() -> Result<()> {
    // 10·k = 100, 50·k = 500, the 1,000 floor, and 1% of 100k = 1,000 (deduplicated).
    assert_eq!(probe_pools(10, 100_000), vec![100, 500, 1000]);
    // Never below top_k, never above the corpus.
    assert_eq!(probe_pools(600, 1_000), vec![1000]);
    // An unconfigured dataset is a skip, not an error.
    assert!(matches!(Corpus::sift(None, 10, 10, None), Ok(None)));
    let missing = std::path::Path::new("/nonexistent/quant-matrix");
    assert!(matches!(
        Corpus::sift(Some(missing), 10, 10, None),
        Ok(None)
    ));
    // The prefix estimator on the whole code is the production estimator.
    let base = vec![vec![0.25, -1.0, 3.5, -0.125], vec![2.0, 2.0, -2.0, 1.0]];
    let coded = Coded::encode(&base, false, EUCLIDEAN)?;
    let query = [1.0f32, 0.5, -0.25, 2.0];
    let q = rotate_query(&query, &coded.params, &coded.rotation)?;
    for (code, scored) in coded.codes.iter().zip(coded.scores(&q, 4)) {
        // The two estimators sum in a different order, so compare relatively.
        let production = code.l2_rank_score(&q);
        assert!((scored - production).abs() <= 1e-4 * production.abs().max(1.0));
    }
    Ok(())
}
