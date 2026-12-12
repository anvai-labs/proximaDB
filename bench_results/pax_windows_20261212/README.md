# PAX read windows on SIFT

See [workload decisions and cost model](WORKLOADS.md) for the resident shortlist, output-sensitive reranking and price sensitivity experiments.

The figures here record the [earlier planner](https://github.com/anvai-labs/proximaDB/tree/a9c457c4b891ee4cca69e4a1a0ae8a7fc2de6158/bench_results/pax_windows_20261212).
For current bounded growth on uniformly spaced inputs see the
[uniform gap replay](../pax_payload_20261212/CLOUD.md#dense-budget-accounting).
The tight exact arm can now spend budget that a span break previously left unused.

## Decision

Enable bounded growth as an experiment on pruned Arrow reads. Retain the existing defaults. Start with four concurrent physical reads and a byte ceiling derived from the surviving projection. Prefer adjacent reads for sparse reranking. A larger GET may save one request at the cost of fetching many unrelated vectors.

The DataFusion PAX adapter calls the filesystem factory for uncovered ranges. In that path, set `PROXIMADB_FS_READ_RANGES_COALESCE_GAP` to the maximum gap in bytes and optionally `PROXIMADB_FS_READ_RANGES_COALESCE_MAX` to tighten the backend span limit. The new `PROXIMADB_FS_READ_RANGES_GROWTH_BYTES` limits **total** gap bytes per batch after pruning. Zero permits only adjacency and overlap. An absent or malformed budget preserves serial factory behavior. Without a gap policy the factory delegates as before. Explicit growth uses the existing `PROXIMADB_READ_RANGES_INFLIGHT` bound. Encrypted waves use the backend's batch reader so they do not decrypt one whole object per concurrent request.

For irregular inputs the shared planner prioritizes short eligible gaps, checks the actual window size at merge time, and retains one mapping per logical input. A window that reaches the span limit may leave budget unused on this path. Duplicate and overlapping selections cannot offset the accounting for unrelated bytes. Per-wave extra bytes exclude requested content, transfer framing and retries. The total memory limit also needs the projected payload, concurrent waves and result buffers.

## Reproduce

Use the first 100,000 vectors and 32 queries of SIFT1M in fvecs format. From the repository root run the following three times, saving each CSV separately.

```sh
RAYON_NUM_THREADS=4 cargo run --locked --release -p proximadb-storage-common --example pax_windows -- "$HOME/sift1m"
```

The raw trial CSVs contain 960 measurements across ten arms. Each arm has 32 distinct queries repeated three times. The table gives mean calls and bytes, median and nearest-rank p95 microseconds across the 96 observations. Each physical range produces one object_store InMemory get_range. The timer includes planning, fetching with buffered width four, decoding, L2 scoring and top ten selection. It excludes shortlist creation, network, SST, cache, retries, object metadata and production buffer copies. The loop rotates arm order. Concurrent compilation on this WSL host makes precise timing ratios exploratory.

| Route | Policy | GETs | Bytes | Median µs | p95 µs |
|---|---|---:|---:|---:|---:|
| Filtered exact | Adjacent | 391 | 49,602,560 | 6,524.5 | 6,846 |
| Filtered exact | Tight | 225 | 50,282,496 | 6,501.5 | 7,242 |
| Filtered exact | Budget | 49 | 51,003,392 | 6,448 | 6,725 |
| Filtered exact | Fixed | 49 | 51,003,392 | 6,477 | 6,763 |
| Filtered exact | Budget and CPU threshold | 49 | 51,003,392 | 2,198 | 2,552 |
| ANN rerank | Adjacent | 127.06 | 65,536 | 35 | 89 |
| ANN rerank | Tight | 126.16 | 66,064 | 35 | 89 |
| ANN rerank | Budget | 122 | 78,928 | 34 | 89 |
| ANN rerank | Fixed | 85.53 | 1,164,976 | 27 | 81 |
| ANN rerank | Budget and CPU threshold | 122 | 78,928 | 34 | 91 |

Each arm uses a 1 MiB span and 64 KiB gap limit. The wave budget is zero, 1/64 of selected bytes, 1/4, or unlimited for adjacent, tight, budget and fixed. The CPU arm uses the quarter budget and parallelizes chunks only above 8 MiB. Only exact activates Rayon here. This parallel scoring code is confined to the example.

**Exact** selects 248 of each 256 contiguous rows, preserving the filter even when a GET covers excluded rows. All exact rankings matched the independently scored filtered reference. Fixed already achieves 49 GETs here. The quarter budget permits all those merges. Tight demonstrates the cost of a binding budget.

**ANN** uses the production PAX SQ8 region encoder and decoder to shortlist 128 candidates using 112 of 128 dimensions, then fetches full f32 rows from the test stripe. This controlled proxy isolates sparse reads from the production RaBitQ cascade. All policies returned identical rankings, with 316 of 320 exhaustive neighbors recovered per trial (98.75% recall@10). The fixed policy reads 17.8 times the adjacent bytes. The quarter budget reduces those bytes by 93.2% but increases calls relative to fixed. The production SST Region A/B/D read planners remain independent.

## What transfers from a lakehouse

1. [Parquet page indexes](https://parquet.apache.org/docs/file-format/pageindex/) separate value-based pruning from row-to-offset lookup. Keep both in the PAX tail directory. Resolve predicates to stable row ordinals before requesting vector and payload stripes. Missing bounds, null ambiguity or a metric without a safe bound must retain the block for exact search. Centroid distance alone cannot prove exact exclusion.
2. [Iceberg snapshots and manifests](https://iceberg.apache.org/spec/) separate table membership from file layout. A single PAX segment can internalize its directory and zone maps, but cannot alone publish a consistent collection across compaction. Pin generation, visibility and delete masks before pruning. Key cached directory and payload data by immutable identity and tenant. Late materialization must preserve Arrow nulls, duplicate selections and row order.
3. [pgdatalake's reader](https://github.com/anvai-labs/pgdatalake/blob/fc52c15ea8d/src/backend/access/lakehouse/core/pgdatalake-core/src/parquet.rs) can expand after a second pull because projected pages have continuation. Sparse ANN candidate IDs do not imply continuation. Spend budget only between selected extents. Issue independent requests in bounded waves, then use a separate CPU limit for decode. Measure cancellations and retained memory before adopting speculative read-ahead.
4. [Turbopuffer's architecture](https://turbopuffer.com/docs/architecture) minimizes dependent object-store trips around centroid routing. Compare cold request rounds and warm NVMe hits as separate cohorts. [Notion](https://www.notion.com/help/notion-ai-security-practices) describes the application workload. Evaluate end-to-end permission-filtered retrieval, freshness and source attribution there. Neither comparison is established by this microbenchmark.

Before changing SST defaults, benchmark actual segment reads on the same provider with a cold process, warm directory, warm NVMe, compaction, concurrent writes and filtered misses. Pair each query with exhaustive filtered truth. Record recall, p50/p95/p99, successful and failed GETs, bytes, round trips, peak memory, CPU and cost per million verified queries. Hold data distribution, consistency, filters, top-k and recall targets fixed for any comparison with a hosted service.
