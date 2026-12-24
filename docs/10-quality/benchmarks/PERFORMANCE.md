# ProximaDB Performance Benchmarks

> **This page carries no results.** Its result tables were removed on 2026-12-22 (ADR-105 §6).
> Measured, dated results are in the evidence ledger
> (`docs/_internal/roadmap/BENCHMARK_EVIDENCE.toml`) and in `docs/SUPPORTED_SURFACE.adoc`.
> Cite those.

## What was here, and why it was removed

This page was first committed on 2026-04-07 (its own changelog entry was dated 2025-02-25). It
carried:

- QPS, recall, latency, index-size and build-time tables for HNSW, IVF and DiskANN indexes on
  SIFT, GIST and a one-billion-vector DEEP1B set, with a hardware description;
- a per-engine latency and size table that included the removed VIPER and SWIFT engines, and a
  table of engine recommendations;
- comparison tables against Qdrant, Weaviate, Milvus and Pinecone;
- a statement that the results had been submitted to the ANN-Benchmarks leaderboard and
  verified by it.

None of it had an entry in the evidence ledger, and the page cited no dated run artifact. In all
six blocks that gave an average, a median and a P95 QPS, the median was 1.1 times the average and
the P95 0.8 times the average. Those are the ratios the harness's query-statistics path produces:
it returns fixed values per algorithm and its source marks them as a placeholder
(`src/bench/ann_benchmarks/adapter.rs`, "For now, return placeholder statistics"). The page's
absolute figures were not that path's output: it returns 5,000 QPS and 0.95 recall for HNSW,
and the page said 5,234 and 94.8%. The tables followed its rule without coming from a recorded
run. The engine
serves no DiskANN index (`src/index/diskann` was removed on 2026-05-28, `c42810148`; the roadmap lists DiskANN
after gate G4). The per-engine table was labelled a historical measurement and named no run.

The project's rule is that a number without a ledger entry is not a claim
(`docs/current/VISION.adoc`, "Measure, don't assert"). The earlier text is in git history.

## Where results come from now

- **Measured results:** `docs/_internal/roadmap/BENCHMARK_EVIDENCE.toml`, one dated entry per
  claim, and the rows of `docs/SUPPORTED_SURFACE.adoc` that cite it.
- **Comparison with other systems:** the neutral context-corridor harness
  (`docs/10-quality/benchmarks/CONTEXT_CORRIDOR_BENCHMARK.adoc`, TD-CTXCORR-1). It makes no
  cross-system claim until every adapter runs under the same integrity gates; see its
  "Publication gate" section.
- **Engine choice:** the support contract, not a benchmark table. SST is the only Supported
  engine and the default; HELIX and NOVA are Beta; RAPTOR is experimental; VIPER and SWIFT are
  removed. See `docs/SUPPORTED_SURFACE.adoc` (Storage Engine Matrix).

## The ANN-benchmarks harness

The harness (`apps/proximadb-ann-bench`, `src/bench/ann_benchmarks/`, `benches/README.md`) is
still in the tree. Its runner returned fixed values per algorithm; since 2026-12-24 it returns an
error that says it does not measure (TD-SHAPE-1, slice S9). The `io-cost` command of the same
binary is the measured harness.
