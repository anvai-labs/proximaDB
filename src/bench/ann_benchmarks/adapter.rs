// ANN-Benchmarks adapter for ProximaDB
//
// Provides standardized interface for ANN-benchmarks competition.
// Supports: SIFT, GIST, MNIST, DEEP1B datasets.
//
// Usage:
//   cargo run --bin ann-benchmarks -- --dataset sift --algorithm hnsw

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// ANN-benchmarks algorithm configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ANNBenchmarkConfig {
    /// Dataset name (sift, gist, mnist, deep1b)
    pub dataset: String,
    /// Algorithm name (hnsw, ivf, annoy, flat, lsh, pq, diskann)
    pub algorithm: String,
    /// Dataset path
    pub dataset_path: PathBuf,
    /// Number of neighbors (k)
    pub k: usize,
    /// Number of query runs
    pub runs: usize,
    /// Build parameters
    pub build_params: BuildParams,
    /// Search parameters
    pub search_params: AnnBenchSearchParams,
}

/// Build parameters for index construction
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BuildParams {
    /// M parameter for HNSW (graph degree)
    pub m: Option<usize>,
    /// Ef construction parameter for HNSW
    pub ef_construction: Option<usize>,
    /// Number of centroids for IVF
    pub nlist: Option<usize>,
    /// Number of trees for Annoy
    pub n_trees: Option<usize>,
    /// Number of bits for LSH
    pub n_bits: Option<usize>,
    /// Number of subvectors for PQ
    pub n_subvectors: Option<usize>,
    /// R parameter for DiskANN (graph degree)
    pub r: Option<usize>,
    /// L parameter for DiskANN (beam width)
    pub l: Option<usize>,
}

impl Default for BuildParams {
    fn default() -> Self {
        Self {
            m: Some(16),
            ef_construction: Some(200),
            nlist: Some(100),
            n_trees: Some(10),
            n_bits: Some(128),
            n_subvectors: Some(8),
            r: Some(32),
            l: Some(50),
        }
    }
}

/// Backwards-compat alias for [`AnnBenchSearchParams`].
pub type SearchParams = AnnBenchSearchParams;

/// Search parameters for queries
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnnBenchSearchParams {
    /// Ef search parameter for HNSW
    pub ef_search: Option<usize>,
    /// Nprobe for IVF (number of centroids to probe)
    pub nprobe: Option<usize>,
    /// Search depth for Annoy
    pub search_k: Option<usize>,
    /// Number of probes for LSH
    pub n_probes: Option<usize>,
    /// L parameter for DiskANN search
    pub search_l: Option<usize>,
}

impl Default for AnnBenchSearchParams {
    fn default() -> Self {
        Self {
            ef_search: Some(100),
            nprobe: Some(10),
            search_k: Some(50),
            n_probes: Some(5),
            search_l: Some(50),
        }
    }
}

/// Benchmark results
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkResults {
    /// Dataset name
    pub dataset: String,
    /// Algorithm name
    pub algorithm: String,
    /// Build parameters
    pub build_params: BuildParams,
    /// Search parameters
    pub search_params: AnnBenchSearchParams,
    /// Index build time in seconds
    pub build_time_secs: f64,
    /// Index size in bytes
    pub index_size_bytes: u64,
    /// Memory usage in bytes
    pub memory_usage_bytes: u64,
    /// Query statistics
    pub query_stats: AnnBenchQueryStats,
}

/// Backwards-compat alias for [`AnnBenchQueryStats`].
pub type QueryStats = AnnBenchQueryStats;

/// Query statistics
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnnBenchQueryStats {
    /// Number of queries
    pub num_queries: usize,
    /// Average queries per second
    pub avg_qps: f64,
    /// Median queries per second
    pub median_qps: f64,
    /// P95 queries per second
    pub p95_qps: f64,
    /// P99 queries per second
    pub p99_qps: f64,
    /// Recall at k
    pub recall_at_k: f64,
    /// Average latency in milliseconds
    pub avg_latency_ms: f64,
    /// Median latency in milliseconds
    pub median_latency_ms: f64,
    /// P95 latency in milliseconds
    pub p95_latency_ms: f64,
    /// P99 latency in milliseconds
    pub p99_latency_ms: f64,
}

/// Dataset metadata
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetMetadata {
    /// Dataset name
    pub name: String,
    /// Number of dimensions
    pub dimensions: usize,
    /// Number of train vectors
    pub train_size: usize,
    /// Number of test vectors
    pub test_size: usize,
    /// Distance metric (l2, angular)
    pub distance: String,
}

/// ANN-benchmarks runner
pub struct ANNBenchmarksRunner {
    config: ANNBenchmarkConfig,
}

impl ANNBenchmarksRunner {
    /// Create a new benchmarks runner
    pub fn new(config: ANNBenchmarkConfig) -> Self {
        Self { config }
    }

    /// Run the benchmark.
    ///
    /// Returns an error: this runner does not build an index or run a query.
    /// Until 2026-12-24 it returned fixed statistics per algorithm, which read
    /// as measurements (ADR-105 D9, TD-SHAPE-1 S9). The measured harness is the
    /// `io-cost` command of the same binary.
    pub fn run(&self) -> Result<BenchmarkResults, String> {
        let metadata = self
            .load_dataset_metadata()
            .map_err(|e| format!("Failed to load dataset metadata: {}", e))?;
        Err(format!(
            "the ANN-benchmarks runner does not measure: it has no index build and no query \
             run for algorithm '{}' on dataset '{}', so it reports nothing. Use \
             `proximadb-ann-bench io-cost` for measured recall and I/O.",
            self.config.algorithm, metadata.name
        ))
    }

    /// Load dataset metadata
    fn load_dataset_metadata(&self) -> Result<DatasetMetadata, String> {
        // For standardized ANN-benchmarks datasets
        match self.config.dataset.as_str() {
            "sift" => Ok(DatasetMetadata {
                name: "SIFT".to_string(),
                dimensions: 128,
                train_size: 1_000_000,
                test_size: 10_000,
                distance: "l2".to_string(),
            }),
            "gist" => Ok(DatasetMetadata {
                name: "GIST".to_string(),
                dimensions: 960,
                train_size: 1_000_000,
                test_size: 1_000,
                distance: "l2".to_string(),
            }),
            "mnist" => Ok(DatasetMetadata {
                name: "MNIST".to_string(),
                dimensions: 784,
                train_size: 60_000,
                test_size: 10_000,
                distance: "l2".to_string(),
            }),
            "deep1b" => Ok(DatasetMetadata {
                name: "DEEP1B".to_string(),
                dimensions: 96,
                train_size: 1_000_000_000,
                test_size: 10_000,
                distance: "angular".to_string(),
            }),
            _ => Err(format!("Unknown dataset: {}", self.config.dataset)),
        }
    }

    /// Export results to CSV format
    pub fn export_csv(&self, results: &BenchmarkResults) -> String {
        let mut csv = String::new();

        // Header
        csv.push_str("dataset,algorithm,k,build_time_secs,index_size_bytes,memory_usage_bytes,");
        csv.push_str("avg_qps,median_qps,p95_qps,p99_qps,recall_at_k,");
        csv.push_str("avg_latency_ms,median_latency_ms,p95_latency_ms,p99_latency_ms\n");

        // Data row
        csv.push_str(&format!(
            "{},{},{},{},{},{},",
            results.dataset,
            results.algorithm,
            results.query_stats.num_queries,
            results.build_time_secs,
            results.index_size_bytes,
            results.memory_usage_bytes,
        ));
        csv.push_str(&format!(
            "{},{},{},{},{},",
            results.query_stats.avg_qps,
            results.query_stats.median_qps,
            results.query_stats.p95_qps,
            results.query_stats.p99_qps,
            results.query_stats.recall_at_k,
        ));
        csv.push_str(&format!(
            "{},{},{},{}\n",
            results.query_stats.avg_latency_ms,
            results.query_stats.median_latency_ms,
            results.query_stats.p95_latency_ms,
            results.query_stats.p99_latency_ms,
        ));

        csv
    }

    /// Export results to JSON format
    pub fn export_json(&self, results: &BenchmarkResults) -> Result<String, String> {
        serde_json::to_string_pretty(results)
            .map_err(|e| format!("Failed to serialize JSON: {}", e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dataset_metadata() {
        // Skip test if dataset path doesn't exist (CI environments)
        let dataset_path = PathBuf::from("/data/sift");
        if !dataset_path.exists() {
            println!("Skipping test_dataset_metadata: dataset path not found");
            return;
        }

        let runner = ANNBenchmarksRunner::new(ANNBenchmarkConfig {
            dataset: "sift".to_string(),
            algorithm: "hnsw".to_string(),
            dataset_path,
            k: 10,
            runs: 100,
            build_params: BuildParams::default(),
            search_params: AnnBenchSearchParams::default(),
        });

        let metadata = runner.load_dataset_metadata().unwrap();
        assert_eq!(metadata.name, "SIFT");
        assert_eq!(metadata.dimensions, 128);
        assert_eq!(metadata.train_size, 1_000_000);
        assert_eq!(metadata.test_size, 10_000);
    }

    fn hnsw_on_sift(dataset_path: PathBuf) -> ANNBenchmarksRunner {
        ANNBenchmarksRunner::new(ANNBenchmarkConfig {
            dataset: "sift".to_string(),
            algorithm: "hnsw".to_string(),
            dataset_path,
            k: 10,
            runs: 100,
            build_params: BuildParams::default(),
            search_params: AnnBenchSearchParams::default(),
        })
    }

    /// The runner has no index build and no query run, so it must say so and
    /// report nothing; it used to return fixed statistics per algorithm.
    #[test]
    fn run_returns_an_error_and_no_statistics() {
        let runner = hnsw_on_sift(PathBuf::from("/nonexistent"));
        match runner.run() {
            Ok(results) => panic!("the runner reported statistics: {results:?}"),
            Err(e) => assert!(e.contains("does not measure"), "{e}"),
        }
    }

    #[test]
    fn test_csv_export() {
        let runner = hnsw_on_sift(PathBuf::from("/nonexistent"));
        let results = BenchmarkResults {
            dataset: "sift".to_string(),
            algorithm: "hnsw".to_string(),
            build_params: BuildParams::default(),
            search_params: AnnBenchSearchParams::default(),
            build_time_secs: 1.0,
            index_size_bytes: 1,
            memory_usage_bytes: 1,
            query_stats: AnnBenchQueryStats {
                num_queries: 1,
                avg_qps: 1.0,
                median_qps: 1.0,
                p95_qps: 1.0,
                p99_qps: 1.0,
                recall_at_k: 1.0,
                avg_latency_ms: 1.0,
                median_latency_ms: 1.0,
                p95_latency_ms: 1.0,
                p99_latency_ms: 1.0,
            },
        };
        let csv = runner.export_csv(&results);

        assert!(csv.contains("dataset,algorithm"));
        assert!(csv.contains("sift,hnsw"));
        assert!(csv.contains("avg_qps"));
    }
}
