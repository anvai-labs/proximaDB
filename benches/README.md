# ProximaDB Benchmarks

Comprehensive benchmark suite for ProximaDB performance validation and competitor comparison.

## Overview

This benchmark suite provides:

1. **Recall and I/O cost** - the `io-cost` command of `proximadb-ann-bench`, the harness behind the measured quantization figures. The ANN-benchmarks runner in the same binary does not measure and returns an error (see Results)
2. **Competitor Comparisons** - via the vendored VectorDBBench (see below; the old fabricated harness is removed)
3. **Storage Engine Benchmarks** - Performance tests for the storage engines

## Quick Start

### Prerequisites

```bash
# Install Rust (1.88+)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# Install ProximaDB
cargo install --path .

# Download benchmark datasets
mkdir -p /data/ann_benchmarks
cd /data/ann_benchmarks

# SIFT (1M vectors, 128D, L2)
wget http://ann-benchmarks.com/sift-128-euclidean.hdf5

# GIST (1M vectors, 960D, L2)
wget http://ann-benchmarks.com/gist-960-euclidean.hdf5

# MNIST (60K vectors, 784D, L2)
wget http://ann-benchmarks.com/mnist-784-euclidean.hdf5
```

### Competitor comparisons

The former `proximadb-vectordb-compare` harness has been **removed**. Despite
its CLI accepting `--competitors qdrant,weaviate,milvus,pinecone` and this
README instructing readers to start those databases in Docker, the harness
never connected to any of them — every competitor function returned
hardcoded "representative results" (fixed QPS/recall/build-time literals).
A comparison harness that fabricates its comparison is worse than none: it
manufactures confidence exactly where measurement is supposed to live, and
it is part of how an 8× vector-read gap to LanceDB went unnoticed until an
external consumer measured it (#1690).

For real competitor comparisons use upstream
[VectorDBBench](https://github.com/zilliztech/VectorDBBench) (real clients,
including LanceDB; writing a ProximaDB client for it is the missing piece —
an earlier vendored copy was removed from this tree years ago), and register
every resulting claim in `BENCHMARK_EVIDENCE.toml` with the exact command and
environment, per the evidence-ledger rules.

## Results

### ANN-Benchmarks Results

The ANN-benchmarks runner (`src/bench/ann_benchmarks/adapter.rs`) does not measure: it has no
index build and no query run, and it returns an error that says so. Until 2026-12-24 it returned
fixed statistics per algorithm. Use `proximadb-ann-bench io-cost` for measured recall and I/O.

### Performance Documentation

`docs/10-quality/benchmarks/PERFORMANCE.md` carries no results: its tables were removed on
2026-12-22 and the page says why. Measured, dated results are in
`docs/_internal/roadmap/BENCHMARK_EVIDENCE.toml`.

## Benchmark Datasets

### Standard Datasets

| Dataset | Vectors | Dimensions | Metric | Download |
|---------|---------|------------|--------|----------|
| SIFT | 1,000,000 | 128 | L2 | http://ann-benchmarks.com/sift-128-euclidean.hdf5 |
| GIST | 1,000,000 | 960 | L2 | http://ann-benchmarks.com/gist-960-euclidean.hdf5 |
| MNIST | 60,000 | 784 | L2 | http://ann-benchmarks.com/mnist-784-euclidean.hdf5 |
| DEEP1B | 1,000,000,000 | 96 | Angular | Contact ANN-benchmarks |

### Synthetic Datasets

For quick testing, synthetic datasets can be generated:

```bash
# Generate 100K random vectors (128D)
python scripts/generate_vectors.py --count 100000 --dimensions 128 --output /data/test_100k.hdf5
```

## Storage Engine Benchmarks

To benchmark individual storage engines:

```bash
# SST engine
cargo test --bench sst_engine -- --nocapture


# All engines
cargo test --benches -- --nocapture
```

## Contributing

When adding new benchmarks:

1. Follow ANN-benchmarks methodology
2. Document hardware specifications
3. Provide reproducibility instructions
4. Include comparison with baseline
5. Register every resulting figure in `docs/_internal/roadmap/BENCHMARK_EVIDENCE.toml` with its command, hardware, date and build

## References

- ANN-Benchmarks: https://ann-benchmarks.com
- VectorDBBench: https://github.com/qdrant/vector-db-benchmark
- HNSW Paper: https://arxiv.org/abs/1603.09320
- DiskANN Paper: https://arxiv.org/abs/1905.02235

## License

Apache-2.0

## Contact

For questions or issues:
- GitHub: https://github.com/anvai-labs/proximaDB/issues
- Email: vijay@anvaiops.com
