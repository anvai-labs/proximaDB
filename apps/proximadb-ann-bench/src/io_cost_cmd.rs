// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! `proximadb-ann-bench io-cost`: one cell of the quantization evidence matrix
//! on a corpus the caller chooses (TD-VECEVAL-1, TD-QTIER-1).
//!
//! The subcommand flushes the corpus through the production path and runs the
//! real search dispatch, both through the shared harness library
//! (`proximadb::bench::io_cost`). That is the same parser, oracle and I/O trace
//! the CI recall ratchets use, so a number measured here and a number CI gates
//! on cannot come from different code.
//!
//! It prints one `IO_COST_JSON {..}` line (the machine-readable cell) followed by
//! a readable summary on stderr. A cell is a measurement on one machine, not a
//! service-level figure; a performance claim cites a `measured` ledger entry.

use anyhow::{Context, Result, bail, ensure};
use proximadb::bench::io_cost::{self as harness, CellHeader, Corpus};
use proximadb::compute::distance_computation::DistanceMetric;
use std::path::{Path, PathBuf};

const FLUSH_BATCH: usize = 20_000;

/// Arguments after the `io-cost` word.
#[derive(Debug, Default)]
pub struct IoCostArgs {
    /// A TEXMEX directory holding `sift_base.fvecs`, `sift_query.fvecs` and
    /// (optionally) `sift_groundtruth.ivecs`.
    pub sift_dir: Option<PathBuf>,
    /// A Parquet file with an id column and a vector column.
    pub parquet: Option<PathBuf>,
    pub id_column: Option<String>,
    pub vector_column: Option<String>,
    /// Rows to insert.
    pub rows: Option<usize>,
    /// Queries to run.
    pub queries: Option<usize>,
    pub top_k: Option<usize>,
    /// Pin the survivor pool (`PROXIMADB_PAX_RABITQ_POOL`).
    pub pool: Option<usize>,
    /// Tier-2 rerank precision (`PROXIMADB_PAX_RERANK_QUANT`).
    pub rerank: Option<String>,
    /// Tier-1 codec (`PROXIMADB_PAX_VECTOR_QUANT`).
    pub quant: Option<String>,
    /// Restrict every query to its own partition of this many.
    pub filter_partitions: Option<u32>,
}

fn take<'a>(argv: &'a [String], index: &mut usize, name: &str) -> Result<&'a str> {
    *index += 1;
    argv.get(*index)
        .map(String::as_str)
        .with_context(|| format!("{name} needs a value"))
}

fn parse_usize(value: &str, name: &str) -> Result<usize> {
    let parsed: usize = value
        .parse()
        .with_context(|| format!("{name} must be a positive integer, got {value:?}"))?;
    ensure!(parsed > 0, "{name} must be positive, got {value:?}");
    Ok(parsed)
}

fn one_of(value: &str, name: &str, allowed: &[&str]) -> Result<String> {
    ensure!(
        allowed.contains(&value),
        "{name} must be one of {}, got {value:?}",
        allowed.join(", ")
    );
    Ok(value.to_string())
}

impl IoCostArgs {
    pub fn parse_from(argv: &[String]) -> Result<Self> {
        let mut args = Self::default();
        let mut index = 0usize;
        while index < argv.len() {
            match argv[index].as_str() {
                "--sift-dir" => {
                    args.sift_dir = Some(PathBuf::from(take(argv, &mut index, "--sift-dir")?));
                }
                "--parquet" => {
                    args.parquet = Some(PathBuf::from(take(argv, &mut index, "--parquet")?));
                }
                "--id-column" => {
                    args.id_column = Some(take(argv, &mut index, "--id-column")?.to_string());
                }
                "--vector-column" => {
                    args.vector_column =
                        Some(take(argv, &mut index, "--vector-column")?.to_string());
                }
                "--rows" => {
                    args.rows = Some(parse_usize(take(argv, &mut index, "--rows")?, "--rows")?);
                }
                "--queries" => {
                    args.queries = Some(parse_usize(
                        take(argv, &mut index, "--queries")?,
                        "--queries",
                    )?);
                }
                "--top-k" => {
                    args.top_k = Some(parse_usize(take(argv, &mut index, "--top-k")?, "--top-k")?);
                }
                "--pool" => {
                    args.pool = Some(parse_usize(take(argv, &mut index, "--pool")?, "--pool")?);
                }
                "--rerank" => {
                    args.rerank = Some(one_of(
                        take(argv, &mut index, "--rerank")?,
                        "--rerank",
                        &["sq8", "fp16", "f32"],
                    )?);
                }
                "--quant" => {
                    args.quant = Some(one_of(
                        take(argv, &mut index, "--quant")?,
                        "--quant",
                        &["rabitq", "sq8", "rawf32"],
                    )?);
                }
                "--filter-partitions" => {
                    let value = take(argv, &mut index, "--filter-partitions")?;
                    let partitions: u32 = value.parse().with_context(|| {
                        format!("--filter-partitions must be a positive integer, got {value:?}")
                    })?;
                    ensure!(partitions > 0, "--filter-partitions must be positive");
                    args.filter_partitions = Some(partitions);
                }
                "--help" | "-h" => {
                    print_help();
                    std::process::exit(0);
                }
                other => {
                    bail!("unknown argument {other:?}; run `proximadb-ann-bench io-cost --help`")
                }
            }
            index += 1;
        }
        match (&args.sift_dir, &args.parquet) {
            (Some(_), Some(_)) => bail!("pass either --sift-dir or --parquet, not both"),
            (None, None) => bail!("pass --sift-dir <DIR> or --parquet <FILE>"),
            _ => {}
        }
        Ok(args)
    }
}

pub fn print_help() {
    println!("ProximaDB ANN-Benchmarks Runner: io-cost");
    println!();
    println!("USAGE:");
    println!("  proximadb-ann-bench io-cost --sift-dir <DIR> [OPTIONS]");
    println!("  proximadb-ann-bench io-cost --parquet <FILE> [OPTIONS]");
    println!();
    println!("Flushes a corpus through the production path, runs the real search");
    println!("dispatch, and prints one IO_COST_JSON cell plus a summary.");
    println!();
    println!("OPTIONS:");
    println!(
        "  --sift-dir <DIR>          TEXMEX directory (sift_base.fvecs, sift_query.fvecs, optional sift_groundtruth.ivecs)"
    );
    println!("  --parquet <FILE>          Parquet corpus; metric is cosine");
    println!("  --id-column <NAME>        Parquet id column [default: id]");
    println!("  --vector-column <NAME>    Parquet vector column [default: vector]");
    println!("  --rows <N>                Rows to insert [default: 100000]");
    println!("  --queries <N>             Queries to run [default: 100]");
    println!("  --top-k <K>               Results per query [default: 10]");
    println!("  --pool <M>                Pin the survivor pool (PROXIMADB_PAX_RABITQ_POOL)");
    println!("  --rerank <TIER>           Rerank tier: sq8, fp16, f32 (default: the engine's)");
    println!(
        "  --quant <CODEC>           Tier-1 codec: rabitq, sq8, rawf32 (default: the engine's)"
    );
    println!("  --filter-partitions <P>   Restrict each query to its own partition of P");
}

/// Set or clear an engine gate. Called before the engine exists, on the main
/// thread, so no other thread is reading the environment.
fn set_gate(name: &str, value: Option<&str>) {
    // SAFETY: single-threaded start-up; the engine is created afterwards.
    unsafe {
        match value {
            Some(value) => std::env::set_var(name, value),
            None => std::env::remove_var(name),
        }
    }
}

fn work_dir() -> Result<PathBuf> {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "proximadb-ann-bench-io-cost-{}-{unique}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir)
        .with_context(|| format!("create the work directory {}", dir.display()))?;
    Ok(dir)
}

/// Load the corpus, or explain what is missing.
fn load_corpus(args: &IoCostArgs) -> Result<(Corpus, DistanceMetric)> {
    let rows = args.rows.unwrap_or(100_000);
    let queries = args.queries.unwrap_or(100);
    if let Some(dir) = args.sift_dir.as_deref() {
        let corpus =
            Corpus::sift(Some(dir), rows, queries, args.filter_partitions)?.with_context(|| {
                format!(
                    "no SIFT corpus under {} (expected sift_base.fvecs)",
                    dir.display()
                )
            })?;
        return Ok((corpus, DistanceMetric::Euclidean));
    }
    let path: &Path = args
        .parquet
        .as_deref()
        .context("pass --sift-dir <DIR> or --parquet <FILE>")?;
    let corpus = Corpus::parquet(
        path,
        args.id_column.as_deref().unwrap_or("id"),
        args.vector_column.as_deref().unwrap_or("vector"),
        rows,
        queries,
        args.filter_partitions,
    )?;
    Ok((corpus, DistanceMetric::Cosine))
}

/// Run one cell and print it.
pub async fn run(args: IoCostArgs) -> Result<()> {
    // The engine reads these at flush time (codec, rerank tier) and on every
    // search (pool), so they are set before any engine exists.
    set_gate("PROXIMADB_PAX_VECTOR_QUANT", args.quant.as_deref());
    set_gate("PROXIMADB_PAX_RERANK_QUANT", args.rerank.as_deref());
    set_gate(
        "PROXIMADB_PAX_RABITQ_POOL",
        args.pool.map(|pool| pool.to_string()).as_deref(),
    );

    let (corpus, metric) = load_corpus(&args)?;
    let top_k = args.top_k.unwrap_or(10);
    let n = corpus.base.len();
    ensure!(n > 0, "the corpus has no rows");
    ensure!(
        n > top_k,
        "the corpus has {n} rows, which cannot answer top-{top_k}"
    );

    let work = work_dir()?;
    let storage_base = format!("file://{}", work.join("corpus").display());
    let flushed = corpus.flush(metric, storage_base, FLUSH_BATCH).await?;
    let pool =
        proximadb::storage::engines::sst::segment_format::pax_rabitq_pool_for_top_k(top_k, n);
    let accumulator = harness::measure_cell(&flushed, &corpus, top_k, metric).await?;
    let cell = accumulator.into_cell(CellHeader {
        corpus: corpus.name.clone(),
        corpus_n: n,
        dim: corpus.dimension(),
        metric: format!("{metric:?}").to_lowercase(),
        top_k,
        tier1: args.quant.clone().unwrap_or_else(|| "default".into()),
        rerank_tier: args.rerank.clone().unwrap_or_else(|| "default".into()),
        pool_m: Some(pool),
        filter_selectivity: args.filter_partitions.map(|count| 1.0 / f64::from(count)),
        flush_s: Some(flushed.flush_s),
        ..Default::default()
    });
    cell.emit()?;
    eprintln!(
        "io-cost: {} rows x {} dims, {} queries, top-{}: recall = {:.4}, GETs/query = {:.1}, \
         bytes/query = {:.0}, p50/p95 = {}/{} us, route = {}, pool = {}, flush = {:.1} s",
        cell.corpus_n,
        cell.dim,
        cell.queries,
        cell.top_k,
        cell.recall_at_k,
        cell.gets_per_query,
        cell.bytes_per_query,
        cell.p50_us,
        cell.p95_us,
        cell.route,
        cell.pool_m
            .map_or_else(|| "?".to_string(), |pool| pool.to_string()),
        cell.flush_s.unwrap_or(0.0),
    );
    let _ = std::fs::remove_dir_all(&work);
    ensure!(
        cell.filter_violations == 0,
        "{} hit(s) crossed the filter boundary",
        cell.filter_violations
    );
    Ok(())
}
