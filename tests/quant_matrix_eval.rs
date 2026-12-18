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
//!   `quant_matrix_top_k_eval`               top-k 10 and 100
//!   `quant_matrix_rerank_tier_eval`         does the rerank-tier gate reach the cascade?
//!   `quant_matrix_selectivity_eval`         filter selectivity 1%, 12.5%, 50%
//!   `quant_matrix_parquet_corpus_eval`      a Parquet corpus (for example the
//!                                           384-d Hacker News MiniLM export)
//!
//! In-memory recall probes (the codec alone, against a brute-force oracle; they
//! answer a go/no-go question and are never a performance claim):
//!   `quant_probe_prefix_recall`         G3  ranking on a prefix of the code
//!   `quant_probe_two_plane`                 a sign plane plus a magnitude plane
//!   `quant_probe_truncated_rerank`     G1  rerank from truncated f32 bit planes
//!
//! Cells carry a `cache` label. The first query after a flush pays for what
//! later queries find cached, so arms that are compared with each other are
//! measured `warm`, after an unmeasured warm-up pass; the sweep also emits one
//! `cold` cell (the first query) as the reference.
//!
//! Env knobs (test-only):
//!   PROXIMADB_SIFT_DATASET_DIR            dir holding the SIFT corpus (unset: skip)
//!   PROXIMADB_SIFT_N                      rows to insert (sweeps default to 100k)
//!   PROXIMADB_SIFT_QUERIES                query cap (default 100)
//!   PROXIMADB_SIFT_TOP_K                  top-k for the single-cell legs (default 10)
//!   PROXIMADB_QUANT_MATRIX_PARQUET        Parquet corpus path for the Parquet leg
//!   PROXIMADB_QUANT_MATRIX_PARQUET_ROWS   rows of it to insert (default 300,000)
//!
//! The arms change two existing engine gates in-process, between flushes or
//! between query loops while no search is in flight:
//! `PROXIMADB_PAX_RERANK_QUANT` (read at flush) and `PROXIMADB_PAX_RABITQ_POOL`
//! (read on every search). nextest isolates each test in its own process.

use anyhow::{Context, Result, ensure};
use proximadb::bench::io_cost::{self as harness, CellAccumulator, CellHeader, Corpus, IoCostCell};
use proximadb::compute::distance_computation::DistanceMetric;
use proximadb::storage::engines::sst::segment_format::pax_rabitq_pool_for_top_k;
use proximadb_codec::functions::rabitq::{
    RaBitQCode, RaBitQParams, apply_rotation, build_rotation, encode, fit_params, rotate_query,
};
use rayon::prelude::*;
use std::collections::{BTreeSet, HashSet};
use std::path::PathBuf;

const DEFAULT_SWEEP_N: usize = 100_000;
const FLUSH_BATCH: usize = 20_000;
const DEFAULT_PARQUET_ROWS: usize = 300_000;
const SIFT_DIM: usize = 128;
/// Any constant: the rotation is deterministic from `(dim, seed)`, so a probe
/// only needs the same seed for every vector and query.
const PROBE_SEED: u64 = 0x5EED_1234_ABCD_0000;

// ---------------------------------------------------------------------------
// Harness glue
// ---------------------------------------------------------------------------

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(default)
}

fn sift_dir() -> Option<PathBuf> {
    std::env::var("PROXIMADB_SIFT_DATASET_DIR")
        .ok()
        .map(PathBuf::from)
}

/// SIFT with `partitions`, or `Ok(None)` when no dataset is configured.
fn load_sift(partitions: Option<u32>) -> Result<Option<Corpus>> {
    Corpus::sift(
        sift_dir().as_deref(),
        env_usize("PROXIMADB_SIFT_N", DEFAULT_SWEEP_N),
        env_usize("PROXIMADB_SIFT_QUERIES", 100),
        partitions,
    )
}

fn storage_base(dir: &tempfile::TempDir, name: &str) -> String {
    format!("file://{}", dir.path().join(name).display())
}

/// Emit one cell as JSON and as a readable line.
fn emit_cell(header: CellHeader, accumulator: CellAccumulator) -> Result<IoCostCell> {
    let cell = accumulator.into_cell(header);
    cell.emit()?;
    eprintln!(
        "recall@{} = {:.4} over {} queries; GETs/query = {:.1}, bytes/query = {:.0}, \
         p50/p95 = {}/{} us; route = {}, pool = {:?}, tier1 = {}, rerank = {}, \
         selectivity = {:?}, filter violations = {}, cache = {:?}, flush = {:?} s",
        cell.top_k,
        cell.recall_at_k,
        cell.queries,
        cell.gets_per_query,
        cell.bytes_per_query,
        cell.p50_us,
        cell.p95_us,
        cell.route,
        cell.pool_m,
        cell.tier1,
        cell.rerank_tier,
        cell.filter_selectivity,
        cell.filter_violations,
        cell.cache,
        cell.flush_s,
    );
    Ok(cell)
}

/// Set or clear an engine gate for the next arm. Called between flushes or
/// between query loops, when no engine thread is reading the environment;
/// nextest runs one test per process.
fn set_gate(name: &str, value: Option<&str>) {
    unsafe {
        match value {
            Some(value) => std::env::set_var(name, value),
            None => std::env::remove_var(name),
        }
    }
}

fn sift_header(top_k: usize, n: usize, cache: &str) -> CellHeader {
    CellHeader {
        corpus: "sift".into(),
        corpus_n: n,
        dim: SIFT_DIM,
        metric: "euclidean".into(),
        top_k,
        tier1: "rabitq".into(),
        cache: Some(cache.into()),
        ..Default::default()
    }
}

/// The pool the engine will use for the arm about to run. The engine reads its
/// gates on every call, so this reports a pinned pool when one is set and the
/// default formula otherwise.
fn effective_pool(top_k: usize, n: usize) -> usize {
    pax_rabitq_pool_for_top_k(top_k, n)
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
        serde_json::to_string(&serde_json::Value::Object(object))
            .context("serialize probe output")?
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Engine legs
// ---------------------------------------------------------------------------

/// G2. Recall, GETs and bytes against a shortlist size that is PINNED per arm.
///
/// The sweep recorded in TD-FPRUNE-1 varied the `k·mult` term, which at top-10
/// is always at or below the 1,000 floor, so its arms computed the same pool.
/// Here each arm sets `PROXIMADB_PAX_RABITQ_POOL`; the engine reads it on every
/// search, and the cell records the pool that was actually used. One cold cell
/// is emitted first; every arm is then measured warm.
#[tokio::test]
#[ignore = "eval: needs the SIFT corpus and a quiet machine; run with --ignored"]
async fn quant_matrix_pool_sweep_eval() -> Result<()> {
    let top_k = env_usize("PROXIMADB_SIFT_TOP_K", 10);
    let Some(corpus) = load_sift(None)? else {
        return Ok(());
    };
    let n = corpus.base.len();
    let metric = DistanceMetric::Euclidean;
    set_gate("PROXIMADB_PAX_RERANK_QUANT", Some("sq8"));
    set_gate("PROXIMADB_PAX_RABITQ_POOL", None);
    let dir = tempfile::TempDir::new()?;
    let flushed = corpus
        .flush(
            metric,
            storage_base(&dir, "quant_matrix_pool_sweep"),
            FLUSH_BATCH,
        )
        .await?;
    let gt = corpus.ground_truth(top_k, metric)?;
    eprintln!(
        "pool sweep: N={n}, top_k={top_k}, flush {:.1} s",
        flushed.flush_s
    );

    // Cold reference: the first query as it finds the cache after the flush.
    let cold = harness::measure_first_query(&flushed, &corpus, &gt, top_k, metric).await?;
    let mut header = sift_header(top_k, n, "cold");
    header.rerank_tier = "sq8".into();
    header.pool_m = Some(effective_pool(top_k, n));
    header.flush_s = Some(flushed.flush_s);
    eprintln!("arm cold (first query, default pool)");
    emit_cell(header, cold)?;

    // Every arm below is measured warm, so the arms compare with each other.
    harness::warm_up(&flushed, &corpus, top_k, metric).await?;

    // `None` is the default formula and is reported first, as the reference.
    let pinned: BTreeSet<usize> = [5usize, 20, 100]
        .into_iter()
        .map(|mult| mult.saturating_mul(top_k))
        .chain([1000, n.div_ceil(100)])
        .filter(|pool| *pool >= top_k)
        .map(|pool| pool.min(n))
        .collect();
    let mut arms: Vec<Option<usize>> = vec![None];
    arms.extend(pinned.into_iter().map(Some));
    for pool in arms {
        set_gate(
            "PROXIMADB_PAX_RABITQ_POOL",
            pool.map(|value| value.to_string()).as_deref(),
        );
        let used = effective_pool(top_k, n);
        eprintln!("arm pool={used}");
        let accumulator =
            harness::measure_cell_against(&flushed, &corpus, &gt, top_k, metric).await?;
        let mut header = sift_header(top_k, n, "warm");
        header.rerank_tier = "sq8".into();
        header.pool_m = Some(used);
        header.flush_s = Some(flushed.flush_s);
        emit_cell(header, accumulator)?;
    }
    Ok(())
}

/// top-k 10 and 100 on one flushed corpus at the default shortlist, warm.
#[tokio::test]
#[ignore = "eval: needs the SIFT corpus and a quiet machine; run with --ignored"]
async fn quant_matrix_top_k_eval() -> Result<()> {
    let Some(corpus) = load_sift(None)? else {
        return Ok(());
    };
    let n = corpus.base.len();
    let metric = DistanceMetric::Euclidean;
    set_gate("PROXIMADB_PAX_RERANK_QUANT", Some("sq8"));
    set_gate("PROXIMADB_PAX_RABITQ_POOL", None);
    let dir = tempfile::TempDir::new()?;
    let flushed = corpus
        .flush(
            metric,
            storage_base(&dir, "quant_matrix_top_k"),
            FLUSH_BATCH,
        )
        .await?;
    for top_k in [10usize, 100] {
        let gt = corpus.ground_truth(top_k, metric)?;
        let cold = harness::measure_first_query(&flushed, &corpus, &gt, top_k, metric).await?;
        let mut header = sift_header(top_k, n, "cold");
        header.rerank_tier = "sq8".into();
        header.pool_m = Some(effective_pool(top_k, n));
        header.flush_s = Some(flushed.flush_s);
        emit_cell(header, cold)?;
        harness::warm_up(&flushed, &corpus, top_k, metric).await?;
        let accumulator =
            harness::measure_cell_against(&flushed, &corpus, &gt, top_k, metric).await?;
        let mut header = sift_header(top_k, n, "warm");
        header.rerank_tier = "sq8".into();
        header.pool_m = Some(effective_pool(top_k, n));
        header.flush_s = Some(flushed.flush_s);
        emit_cell(header, accumulator)?;
    }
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
/// is measured by `quant_probe_truncated_rerank`.
#[tokio::test]
#[ignore = "eval: needs the SIFT corpus and a quiet machine; run with --ignored"]
async fn quant_matrix_rerank_tier_eval() -> Result<()> {
    let top_k = env_usize("PROXIMADB_SIFT_TOP_K", 10);
    let Some(corpus) = load_sift(None)? else {
        return Ok(());
    };
    let n = corpus.base.len();
    let metric = DistanceMetric::Euclidean;
    set_gate("PROXIMADB_PAX_RABITQ_POOL", None);
    let gt = corpus.ground_truth(top_k, metric)?;
    let dir = tempfile::TempDir::new()?;
    let tiers = ["sq8", "fp16", "f32"];
    let mut bytes_per_query = Vec::new();
    let mut recall = Vec::new();
    for tier in tiers {
        set_gate("PROXIMADB_PAX_RERANK_QUANT", Some(tier));
        let flushed = corpus
            .flush(
                metric,
                storage_base(&dir, &format!("quant_matrix_rerank_{tier}")),
                FLUSH_BATCH,
            )
            .await?;
        harness::warm_up(&flushed, &corpus, top_k, metric).await?;
        let accumulator =
            harness::measure_cell_against(&flushed, &corpus, &gt, top_k, metric).await?;
        let mut header = sift_header(top_k, n, "warm");
        header.rerank_tier = tier.into();
        header.pool_m = Some(effective_pool(top_k, n));
        header.flush_s = Some(flushed.flush_s);
        let cell = emit_cell(header, accumulator)?;
        bytes_per_query.push(cell.bytes_per_query);
        recall.push(cell.recall_at_k);
    }
    // Bytes per query are the direct check: an FP16 Region B is twice SQ8's.
    let reaches_cascade = bytes_per_query
        .iter()
        .any(|bytes| (bytes - bytes_per_query[0]).abs() > 1.0);
    let identical_recall = recall.windows(2).all(|pair| pair[0] == pair[1]);
    eprintln!(
        "rerank-tier gate: bytes/query by tier = {bytes_per_query:?}, recall = {recall:?}; \
         reaches the cascade = {reaches_cascade}"
    );
    emit_probe(
        "rerank_tier_gate",
        serde_json::json!({
            "corpus": "sift", "corpus_n": n, "top_k": top_k, "tiers": tiers,
            "bytes_per_query": bytes_per_query, "recall_at_k": recall,
            "reaches_cascade": reaches_cascade, "identical_recall": identical_recall,
        }),
    )?;
    Ok(())
}

/// Filter selectivity 1%, 12.5% and 50%: each query is restricted to its own
/// partition, and every hit must lie in it. G4. Every partition count is
/// flushed twice, identically except for the filter-column region's write gate
/// (`PROXIMADB_PAX_WRITE_FILTER_REGION`, off by default): the off arm answers the
/// filter from full row blocks, the on arm from the filter column alone. Recall
/// must be equal and every hit must satisfy the filter in both.
#[tokio::test]
#[ignore = "eval: needs the SIFT corpus and a quiet machine; run with --ignored"]
async fn quant_matrix_selectivity_eval() -> Result<()> {
    let top_k = env_usize("PROXIMADB_SIFT_TOP_K", 10);
    let metric = DistanceMetric::Euclidean;
    set_gate("PROXIMADB_PAX_RERANK_QUANT", Some("sq8"));
    set_gate("PROXIMADB_PAX_RABITQ_POOL", None);
    let dir = tempfile::TempDir::new()?;
    for partitions in [100u32, 8, 2] {
        let Some(base_corpus) = load_sift(Some(partitions))? else {
            return Ok(());
        };
        let gt = base_corpus.ground_truth(top_k, metric)?;
        let mut warm_bytes = Vec::new();
        let mut warm_recall = Vec::new();
        for filter_region in [false, true] {
            // Both arms declare the column filterable, so the record mode is
            // the same; only the region's write gate differs.
            let mut corpus = base_corpus.clone();
            corpus.filterable = vec![harness::PARTITION_FIELD.to_string()];
            set_gate(
                "PROXIMADB_PAX_WRITE_FILTER_REGION",
                filter_region.then_some("1"),
            );
            let n = corpus.base.len();
            let flushed = corpus
                .flush(
                    metric,
                    storage_base(
                        &dir,
                        &format!("quant_matrix_selectivity_{partitions}_{filter_region}"),
                    ),
                    FLUSH_BATCH,
                )
                .await?;
            let header_for = |cache: &str| CellHeader {
                filter_selectivity: Some(1.0 / f64::from(partitions)),
                filter_region: Some(filter_region),
                flush_s: Some(flushed.flush_s),
                ..sift_header(top_k, n, cache)
            };
            let cold = harness::measure_first_query(&flushed, &corpus, &gt, top_k, metric).await?;
            ensure!(
                cold.filter_violations() == 0,
                "a cold hit leaked across the filter boundary ({partitions} partitions, \
                 filter region {filter_region})"
            );
            emit_cell(header_for("cold"), cold)?;
            harness::warm_up(&flushed, &corpus, top_k, metric).await?;
            let accumulator =
                harness::measure_cell_against(&flushed, &corpus, &gt, top_k, metric).await?;
            ensure!(
                accumulator.filter_violations() == 0,
                "a hit leaked across the filter boundary ({partitions} partitions, \
                 filter region {filter_region})"
            );
            let cell = emit_cell(header_for("warm"), accumulator)?;
            warm_bytes.push(cell.bytes_per_query);
            warm_recall.push(cell.recall_at_k);
        }
        set_gate("PROXIMADB_PAX_WRITE_FILTER_REGION", None);
        eprintln!(
            "filter region, {partitions} partitions: warm bytes/query off/on = {warm_bytes:?}, \
             recall = {warm_recall:?}"
        );
        emit_probe(
            "filter_region",
            serde_json::json!({
                "corpus": "sift", "top_k": top_k, "partitions": partitions,
                "selectivity": 1.0 / f64::from(partitions),
                "warm_bytes_per_query": warm_bytes, "recall_at_k": warm_recall,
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
    let Some(path) = std::env::var("PROXIMADB_QUANT_MATRIX_PARQUET")
        .ok()
        .map(PathBuf::from)
    else {
        eprintln!("skip: PROXIMADB_QUANT_MATRIX_PARQUET is unset");
        return Ok(());
    };
    set_gate("PROXIMADB_PAX_RERANK_QUANT", Some("sq8"));
    set_gate("PROXIMADB_PAX_RABITQ_POOL", None);
    let top_k = env_usize("PROXIMADB_SIFT_TOP_K", 10);
    let metric = DistanceMetric::Cosine;
    let corpus = Corpus::parquet(
        &path,
        "id",
        "vector",
        env_usize("PROXIMADB_QUANT_MATRIX_PARQUET_ROWS", DEFAULT_PARQUET_ROWS),
        env_usize("PROXIMADB_SIFT_QUERIES", 100),
        None,
    )?;
    let n = corpus.base.len();
    let dir = tempfile::TempDir::new()?;
    let flushed = corpus
        .flush(
            metric,
            storage_base(&dir, "quant_matrix_parquet"),
            FLUSH_BATCH,
        )
        .await?;
    let gt = corpus.ground_truth(top_k, metric)?;
    let header_for = |cache: &str| CellHeader {
        corpus: corpus.name.clone(),
        corpus_n: n,
        dim: corpus.dimension(),
        metric: "cosine".into(),
        top_k,
        tier1: "rabitq".into(),
        rerank_tier: "sq8".into(),
        pool_m: Some(effective_pool(top_k, n)),
        flush_s: Some(flushed.flush_s),
        cache: Some(cache.into()),
        ..Default::default()
    };
    let cold = harness::measure_first_query(&flushed, &corpus, &gt, top_k, metric).await?;
    emit_cell(header_for("cold"), cold)?;
    harness::warm_up(&flushed, &corpus, top_k, metric).await?;
    let accumulator = harness::measure_cell_against(&flushed, &corpus, &gt, top_k, metric).await?;
    emit_cell(header_for("warm"), accumulator)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// In-memory recall probes (no engine)
// ---------------------------------------------------------------------------

/// Shortlist sizes a probe evaluates, deduplicated and clamped to `[top_k, n]`.
fn probe_pools(top_k: usize, n: usize) -> Vec<usize> {
    [10usize, 50]
        .into_iter()
        .map(|mult| mult.saturating_mul(top_k))
        .chain([1000, n.div_ceil(100)])
        .filter(|pool| *pool >= top_k)
        .map(|pool| pool.min(n))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// Codes for every base vector, under the production encoder and rotation.
fn encode_all(base: &[Vec<f32>]) -> (RaBitQParams, Vec<f32>, Vec<RaBitQCode>) {
    let dim = base.first().map_or(0, Vec::len);
    let refs: Vec<&[f32]> = base.iter().map(Vec::as_slice).collect();
    let params = fit_params(&refs, dim, PROBE_SEED);
    let rotation = build_rotation(dim, PROBE_SEED);
    let codes = base
        .par_iter()
        .map(|vector| encode(vector, &params, &rotation))
        .collect();
    (params, rotation, codes)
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

/// The L2 ranking score the cascade's stage 1 uses (lower = nearer), for a code
/// scored on `dims` coordinates.
fn rank_score(code: &RaBitQCode, q_rotated: &[f32], dims: usize) -> f32 {
    let r = code.dist_to_centroid;
    r * r - 2.0 * r * prefix_ip(code, q_rotated, dims)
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

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

fn exact_top_k(corpus: &Corpus, query: &[f32], top_k: usize) -> Result<HashSet<usize>> {
    Ok(harness::brute_force_topk(
        &corpus.base,
        query,
        top_k,
        DistanceMetric::Euclidean,
        |_| true,
    )?
    .into_iter()
    .collect())
}

/// G3. Recall of the exact top-`k` inside a shortlist chosen by the first
/// 1/2, 1/4 and 1/8 of the rotated code, against the whole code, at equal
/// shortlist sizes. A prefix is a random sketch of the whole vector only if the
/// rotation mixes every dimension; this measures whether that holds well enough
/// to read a fraction of the code bytes.
#[test]
#[ignore = "eval: needs the SIFT corpus and a quiet machine; run with --ignored"]
fn quant_probe_prefix_recall() -> Result<()> {
    let top_k = env_usize("PROXIMADB_SIFT_TOP_K", 10);
    let Some(corpus) = load_sift(None)? else {
        return Ok(());
    };
    let n = corpus.base.len();
    let (params, rotation, codes) = encode_all(&corpus.base);
    let dim = params.dim;
    let pools = probe_pools(top_k, n);
    let fractions = [1usize, 2, 4, 8];
    // recall[pool][fraction], one sample per query.
    let mut recall: Vec<Vec<Vec<f64>>> = pools
        .iter()
        .map(|_| fractions.iter().map(|_| Vec::new()).collect())
        .collect();
    for query in &corpus.queries {
        let truth = exact_top_k(&corpus, query, top_k)?;
        let q_rotated = rotate_query(query, &params, &rotation);
        for (pool_index, pool) in pools.iter().enumerate() {
            for (fraction_index, fraction) in fractions.iter().enumerate() {
                let dims = (dim / fraction).max(8);
                let scores: Vec<f32> = codes
                    .iter()
                    .map(|code| rank_score(code, &q_rotated, dims))
                    .collect();
                let hits = shortlist(&scores, *pool)
                    .into_iter()
                    .filter(|index| truth.contains(index))
                    .count();
                recall[pool_index][fraction_index].push(hits as f64 / top_k as f64);
            }
        }
    }
    for (pool_index, pool) in pools.iter().enumerate() {
        let recalls: Vec<f64> = recall[pool_index]
            .iter()
            .map(|values| mean(values))
            .collect();
        eprintln!(
            "prefix probe: pool={pool} recall@{top_k} by code fraction (1/1, 1/2, 1/4, 1/8) = {recalls:?}"
        );
        emit_probe(
            "prefix_recall",
            serde_json::json!({
                "corpus": "sift", "corpus_n": n, "dim": dim, "top_k": top_k, "pool_m": pool,
                "code_fractions": fractions, "recall_at_k": recalls,
            }),
        )?;
    }
    Ok(())
}

/// Does a second bit plane (sign plus a magnitude class) rank better than the
/// sign plane alone at equal shortlist size? The two levels and the class
/// boundary are the Lloyd–Max quantizer of a standard normal, scaled by `√D`,
/// because a rotated unit residual's coordinates behave that way. A per-vector
/// factor corrects the estimator exactly as the one-plane factor does.
#[test]
#[ignore = "eval: needs the SIFT corpus and a quiet machine; run with --ignored"]
fn quant_probe_two_plane() -> Result<()> {
    let top_k = env_usize("PROXIMADB_SIFT_TOP_K", 10);
    let Some(corpus) = load_sift(None)? else {
        return Ok(());
    };
    let n = corpus.base.len();
    let (params, rotation, codes) = encode_all(&corpus.base);
    let dim = params.dim;
    let scale = 1.0 / (dim as f32).sqrt();
    let (inner, outer, boundary) = (0.4528 * scale, 1.5104 * scale, 0.9817 * scale);

    // Second plane and its per-vector factor, computed as the encoder would.
    let planes: Vec<(Vec<u8>, f32)> = corpus
        .base
        .par_iter()
        .map(|vector| {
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
            let rotated = apply_rotation(&rotation, &unit);
            let mut bits = vec![0u8; dim.div_ceil(8)];
            let mut agreement = 0.0f32;
            for (index, value) in rotated.iter().enumerate() {
                let is_outer = value.abs() >= boundary;
                if is_outer {
                    bits[index / 8] |= 1u8 << (index % 8);
                }
                // ⟨x̄, x̂₂⟩ = Σ |x̄_i| · level_i: the same per-vector correction
                // the one-plane encoder stores as `inv_factor`.
                agreement += value.abs() * if is_outer { outer } else { inner };
            }
            let factor = if agreement > 1e-6 {
                1.0 / agreement
            } else {
                0.0
            };
            (bits, factor)
        })
        .collect();

    let two_plane_ip = |index: usize, q_rotated: &[f32]| -> f32 {
        let code = &codes[index];
        let mut acc = 0.0f32;
        for (coordinate, &q) in q_rotated.iter().enumerate() {
            let in_byte = 1u8 << (coordinate % 8);
            let sign = if code.bits[coordinate / 8] & in_byte != 0 {
                1.0
            } else {
                -1.0
            };
            let magnitude = if planes[index].0[coordinate / 8] & in_byte != 0 {
                outer
            } else {
                inner
            };
            acc += sign * magnitude * q;
        }
        acc * planes[index].1
    };

    let pools = probe_pools(top_k, n);
    let mut one: Vec<Vec<f64>> = pools.iter().map(|_| Vec::new()).collect();
    let mut two: Vec<Vec<f64>> = pools.iter().map(|_| Vec::new()).collect();
    for query in &corpus.queries {
        let truth = exact_top_k(&corpus, query, top_k)?;
        let q_rotated = rotate_query(query, &params, &rotation);
        let scores_one: Vec<f32> = codes
            .iter()
            .map(|code| rank_score(code, &q_rotated, dim))
            .collect();
        let scores_two: Vec<f32> = codes
            .iter()
            .enumerate()
            .map(|(index, code)| {
                let r = code.dist_to_centroid;
                r * r - 2.0 * r * two_plane_ip(index, &q_rotated)
            })
            .collect();
        for (pool_index, pool) in pools.iter().enumerate() {
            let count = |scores: &[f32]| {
                shortlist(scores, *pool)
                    .into_iter()
                    .filter(|index| truth.contains(index))
                    .count() as f64
                    / top_k as f64
            };
            one[pool_index].push(count(&scores_one));
            two[pool_index].push(count(&scores_two));
        }
    }
    for (pool_index, pool) in pools.iter().enumerate() {
        let (one_plane, two_planes) = (mean(&one[pool_index]), mean(&two[pool_index]));
        eprintln!(
            "two-plane probe: pool={pool} recall@{top_k} one-plane = {one_plane:.4}, two-plane = {two_planes:.4}"
        );
        emit_probe(
            "two_plane",
            serde_json::json!({
                "corpus": "sift", "corpus_n": n, "dim": dim, "top_k": top_k, "pool_m": pool,
                "recall_one_plane": one_plane, "recall_two_plane": two_planes,
                "extra_bytes_per_vector": dim.div_ceil(8),
            }),
        )?;
    }
    Ok(())
}

/// G1. Does reranking from a finer stored precision than SQ8 buy recall? A
/// shortlist is chosen by the one-plane code; inside it, rows are re-ranked by
/// distances computed from each stored precision, with the query kept at f32.
/// "sq8" mirrors the PAX rerank tier (one affine scale over the whole corpus),
/// "top_1_byte" keeps the sign, the top exponent bits and one mantissa bit,
/// "top_2_bytes" is bfloat16, "fp16" is half precision, "exact" is f32.
#[test]
#[ignore = "eval: needs the SIFT corpus and a quiet machine; run with --ignored"]
fn quant_probe_truncated_rerank() -> Result<()> {
    let top_k = env_usize("PROXIMADB_SIFT_TOP_K", 10);
    let Some(corpus) = load_sift(None)? else {
        return Ok(());
    };
    let n = corpus.base.len();
    let (params, rotation, codes) = encode_all(&corpus.base);
    let dim = params.dim;
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for value in corpus.base.iter().flatten() {
        lo = lo.min(*value);
        hi = hi.max(*value);
    }
    let span = (hi - lo).max(1e-12);
    #[derive(Clone, Copy)]
    enum Precision {
        Sq8,
        Fp16,
        Top1Byte,
        Top2Bytes,
        Exact,
    }
    let round = |precision: Precision, value: f32| -> f32 {
        match precision {
            Precision::Sq8 => {
                ((value - lo) / span * 255.0).round().clamp(0.0, 255.0) / 255.0 * span + lo
            }
            Precision::Fp16 => half::f16::from_f32(value).to_f32(),
            Precision::Top1Byte => f32::from_bits(value.to_bits() & 0xFF00_0000),
            Precision::Top2Bytes => f32::from_bits(value.to_bits() & 0xFFFF_0000),
            Precision::Exact => value,
        }
    };
    let variants = [
        ("sq8", Precision::Sq8),
        ("fp16", Precision::Fp16),
        ("top_1_byte", Precision::Top1Byte),
        ("top_2_bytes", Precision::Top2Bytes),
        ("exact", Precision::Exact),
    ];

    let pools = probe_pools(top_k, n);
    let names: Vec<&str> = std::iter::once("shortlist")
        .chain(variants.iter().map(|(name, _)| *name))
        .collect();
    let mut recall: Vec<[Vec<f64>; 6]> = pools
        .iter()
        .map(|_| std::array::from_fn(|_| Vec::new()))
        .collect();
    for query in &corpus.queries {
        let truth = exact_top_k(&corpus, query, top_k)?;
        let q_rotated = rotate_query(query, &params, &rotation);
        let scores: Vec<f32> = codes
            .iter()
            .map(|code| rank_score(code, &q_rotated, dim))
            .collect();
        for (pool_index, pool) in pools.iter().enumerate() {
            let candidates = shortlist(&scores, *pool);
            recall[pool_index][0].push(
                candidates
                    .iter()
                    .filter(|index| truth.contains(index))
                    .count() as f64
                    / top_k as f64,
            );
            for (variant, (_, precision)) in variants.iter().enumerate() {
                let mut reranked: Vec<(usize, f32)> = candidates
                    .iter()
                    .map(|index| {
                        let distance: f32 = corpus.base[*index]
                            .iter()
                            .zip(query.iter())
                            .map(|(&a, &b)| {
                                let stored = round(*precision, a);
                                (stored - b) * (stored - b)
                            })
                            .sum();
                        (*index, distance)
                    })
                    .collect();
                if reranked.len() > top_k {
                    reranked.select_nth_unstable_by(top_k, |a, b| a.1.total_cmp(&b.1));
                    reranked.truncate(top_k);
                }
                let hits = reranked
                    .iter()
                    .filter(|(index, _)| truth.contains(index))
                    .count();
                recall[pool_index][variant + 1].push(hits as f64 / top_k as f64);
            }
        }
    }
    for (pool_index, pool) in pools.iter().enumerate() {
        let recalls: Vec<f64> = recall[pool_index]
            .iter()
            .map(|values| mean(values))
            .collect();
        eprintln!(
            "truncated-rerank probe: pool={pool} recall@{top_k} {} = {recalls:?}",
            names.join("/")
        );
        emit_probe(
            "truncated_rerank",
            serde_json::json!({
                "corpus": "sift", "corpus_n": n, "dim": dim, "top_k": top_k, "pool_m": pool,
                "variants": names, "recall_at_k": recalls,
            }),
        )?;
    }
    Ok(())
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
    Ok(())
}
