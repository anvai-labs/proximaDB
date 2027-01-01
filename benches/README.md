# ProximaDB Benchmarks

## Overview

This benchmark suite provides:

1. **Recall and I/O cost** - the `io-cost` command of `proximadb-ann-bench`, the harness behind the measured quantization figures. The ANN-benchmarks runner in the same binary does not measure and returns an error (see Results)
2. **Storage Engine Benchmarks** - Performance tests for the storage engines

## Quick Start

### Prerequisites

```bash
# Rust: the version in rust-toolchain.toml is installed by rustup
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

cargo run --release -p proximadb-ann-bench -- io-cost --help

# The io-cost harness reads a TEXMEX SIFT directory (.fvecs files, --sift-dir)
# or a Parquet file with id and vector columns (--parquet)
```

### Comparisons with other systems

None is kept here. The former `proximadb-vectordb-compare` was removed because it returned fixed
numbers and connected to no other system (#1690). Use upstream
[VectorDBBench](https://github.com/zilliztech/VectorDBBench), for which a ProximaDB client is still
to be written, and register every result in the evidence ledger.

## Results

### ANN-Benchmarks Results

The ANN-benchmarks runner (`src/bench/ann_benchmarks/adapter.rs`) does not measure: it has no
index build and no query run, and it returns an error that says so. Until 2026-12-24 it returned
fixed statistics per algorithm. Use `proximadb-ann-bench io-cost` for measured recall and I/O.

### Performance Documentation

`docs/10-quality/benchmarks/PERFORMANCE.md` carries no results: its tables were removed on
2026-12-22 and the page says why. Measured, dated results are in
`docs/_internal/roadmap/BENCHMARK_EVIDENCE.toml`.

## Storage engine benchmarks

```bash
cargo bench --bench bench_04_storage_unified
cargo bench                                    # all of them; this takes long
```

These measure single parts on one machine. They are not evidence for an end-to-end claim.

## Contributing

When adding new benchmarks:

1. Follow ANN-benchmarks methodology
2. Document hardware specifications
3. Provide reproducibility instructions
4. Include comparison with baseline
5. Register every resulting figure in `docs/_internal/roadmap/BENCHMARK_EVIDENCE.toml` with its command, hardware, date and build

## References

- ANN-Benchmarks: https://ann-benchmarks.com
- VectorDBBench: https://github.com/zilliztech/VectorDBBench
- HNSW Paper: https://arxiv.org/abs/1603.09320
- DiskANN Paper: https://arxiv.org/abs/1905.02235

## License

Apache-2.0

## Contact

For questions or issues:
- GitHub: https://github.com/anvai-labs/proximaDB/issues
- Email: vijay@anvaiops.com
