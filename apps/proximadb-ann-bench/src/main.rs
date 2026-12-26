// ANN-Benchmarks runner for ProximaDB
//
// The `io-cost` command measures recall and I/O cost. Every other invocation
// reaches the ANN-benchmarks runner, which does not measure and returns an error.
// Usage:
//   cargo run -p proximadb-ann-bench -- io-cost --help

use std::path::PathBuf;
use std::process;

use anyhow::Result;
use proximadb::bench::{ANNBenchConfig, ANNBenchmarksRunner, BuildParams, SearchParams};

mod io_cost_cmd;

fn main() -> Result<()> {
    // `io-cost` is the recall-and-I/O-cost subcommand (TD-VECEVAL-1, TD-QTIER-1);
    // everything else is the ANN-benchmarks runner.
    let argv: Vec<String> = std::env::args().collect();
    if argv.get(1).map(String::as_str) == Some("io-cost") {
        let args = io_cost_cmd::IoCostArgs::parse_from(&argv[2..])?;
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()?;
        return runtime.block_on(io_cost_cmd::run(args));
    }
    let args = parse_args();

    let runner = ANNBenchmarksRunner::new(ANNBenchConfig {
        dataset: args.dataset,
        algorithm: args.algorithm,
        dataset_path: args.dataset_path,
        k: args.k,
        runs: args.runs,
        build_params: args.build_params,
        search_params: args.search_params,
    });

    // The runner has no index build and no query run: `run` returns the error
    // that says so, and nothing is printed or exported as a result.
    runner.run().map_err(|e| anyhow::anyhow!("{}", e))?;
    Ok(())
}

/// Command-line arguments
struct Args {
    dataset: String,
    algorithm: String,
    dataset_path: PathBuf,
    k: usize,
    runs: usize,
    build_params: BuildParams,
    search_params: SearchParams,
}

/// Parse command-line arguments
fn parse_args() -> Args {
    let mut dataset = "sift".to_string();
    let mut algorithm = "hnsw".to_string();
    let mut dataset_path = PathBuf::from("/data/ann_benchmarks");
    let mut k = 10;
    let mut runs = 100;
    let mut m: Option<usize> = None;
    let mut ef_construction: Option<usize> = None;
    let mut ef_search: Option<usize> = None;
    let mut nlist: Option<usize> = None;
    let mut nprobe: Option<usize> = None;

    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;

    let parse_arg = |args: &[String], idx: usize, flag: &str| -> usize {
        let Some(raw) = args.get(idx + 1) else {
            eprintln!("Missing value for {flag}");
            print_help();
            process::exit(1);
        };
        match raw.parse() {
            Ok(v) => v,
            Err(_) => {
                eprintln!("Invalid {flag} value: {raw}");
                print_help();
                process::exit(1);
            }
        }
    };

    while i < args.len() {
        match args[i].as_str() {
            "--dataset" => {
                dataset = args[i + 1].clone();
                i += 2;
            }
            "--algorithm" => {
                algorithm = args[i + 1].clone();
                i += 2;
            }
            "--dataset-path" => {
                dataset_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--k" => {
                k = parse_arg(&args, i, "--k");
                i += 2;
            }
            "--runs" => {
                runs = parse_arg(&args, i, "--runs");
                i += 2;
            }
            "--m" => {
                m = Some(parse_arg(&args, i, "--m"));
                i += 2;
            }
            "--ef-construction" => {
                ef_construction = Some(parse_arg(&args, i, "--ef-construction"));
                i += 2;
            }
            "--ef-search" => {
                ef_search = Some(parse_arg(&args, i, "--ef-search"));
                i += 2;
            }
            "--nlist" => {
                nlist = Some(parse_arg(&args, i, "--nlist"));
                i += 2;
            }
            "--nprobe" => {
                nprobe = Some(parse_arg(&args, i, "--nprobe"));
                i += 2;
            }
            "--help" => {
                print_help();
                process::exit(0);
            }
            _ => {
                eprintln!("Unknown argument: {}", args[i]);
                print_help();
                process::exit(1);
            }
        }
    }

    Args {
        dataset,
        algorithm,
        dataset_path,
        k,
        runs,
        build_params: BuildParams {
            m,
            ef_construction,
            nlist,
            ..Default::default()
        },
        search_params: SearchParams {
            ef_search,
            nprobe,
            ..Default::default()
        },
    }
}

/// Print help message
fn print_help() {
    println!("ProximaDB ANN-Benchmarks Runner");
    println!();
    println!("The runner mode does not measure: it returns an error. Use `io-cost` (below).");
    println!();
    println!("USAGE:");
    println!("  ann-benchmarks [OPTIONS]");
    println!();
    println!("OPTIONS:");
    println!("  --dataset <NAME>         Dataset name (sift, gist, mnist, deep1b) [default: sift]");
    println!(
        "  --algorithm <NAME>       Algorithm name (hnsw, ivf, annoy, flat, lsh, pq, diskann) [default: hnsw]"
    );
    println!("  --dataset-path <PATH>    Path to dataset files [default: /data/ann_benchmarks]");
    println!("  --k <N>                  Number of neighbors [default: 10]");
    println!("  --runs <N>               Number of query runs [default: 100]");
    println!();
    println!("  --m <N>                  HNSW M parameter (graph degree)");
    println!("  --ef-construction <N>    HNSW ef-construction parameter");
    println!("  --ef-search <N>          HNSW ef-search parameter");
    println!("  --nlist <N>              IVF number of centroids");
    println!("  --nprobe <N>             IVF number of centroids to probe");
    println!();
    println!("  --help                   Print this help message");
    println!();
    println!("IO-COST SUBCOMMAND (recall and I/O cost on a corpus you choose):");
    println!(
        "  proximadb-ann-bench io-cost --sift-dir <DIR> [--rows N] [--pool M] [--rerank sq8|fp16|f32]"
    );
    println!("  proximadb-ann-bench io-cost --parquet <FILE> [--top-k K]");
    println!("  (proximadb-ann-bench io-cost --help lists every option)");
    println!();
}
