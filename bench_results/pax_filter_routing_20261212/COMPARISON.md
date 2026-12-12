# What would qualify a faster, cheaper search claim?

Evidence reviewed 2026-12-12. **No matched hosted comparison has been run.** The results identify which work to remove and what to measure next.

## External latency references

| Service | Published workload | p50 | p95 | p99 |
|---|---|---:|---:|---:|
| [Turbopuffer, warm](https://turbopuffer.com/) | 10M documents, 1024 dimensions, 8 QPS, k=10 | 14 ms | — | 27 ms |
| [Turbopuffer, cold](https://turbopuffer.com/) | Same published table | 874 ms | — | 1,686 ms |
| [AWS S3 Vectors](https://aws.amazon.com/blogs/machine-learning/selecting-a-vector-store-for-amazon-bedrock-knowledge-bases/) | 1,000,413 Wikipedia chunks, Titan v2 1024d FP32, cosine, k=50, 100 questions, embedding excluded | 294 ms | 395 ms | 506 ms |

Turbopuffer reports p90 of 17 ms warm and 1,214 ms cold. Its [architecture page](https://turbopuffer.com/docs/architecture) attributes the same median figures to 1M documents. Use the explicit 10M benchmark table as a target and remeasure. [S3 Vectors documentation](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-query.html) describes subsecond cold service and warm latency as low as 100 ms. This is not a median or tail guarantee. The vendors used different workloads.

An existing [ProximaDB server soak](https://github.com/anvai-labs/proximaDB/blob/44a5d4cdb/docs/history/evidence/TIER1_SC6_2C_MULTI_TENANT_SOAK_2026_11_06.adoc) reported warm p50/p99 of 32.85/69.68 and 40.19/60.95 ms with zero object GETs in two performance collections. That used 300k SIFT rows per collection at 128 dimensions with global truth restricted to each slice. Recompute exact filtered ground truth for each future comparison. The warm result illustrates a CPU or service-path problem even after eliminating object requests.

## Local scan controls

The [release experiment](EVIDENCE.md#reproduce) measures exhaustive fused SQ8 L2 and tiled top-k selection on deterministic 1024-dimensional byte codes with four pinned logical CPUs. One warmup, 16 timed queries per size repeated in three processes. No truth, reranking, filters, I/O, queuing, authentication, embedding or serialization. Sample p95 is nearest rank over 48 observations.

| Codes | k | p50 | p95 |
|---:|---:|---:|---:|
| 1,000,000 | 50 | 35.74 ms | 48.12 ms |
| 10,000,000 | 10 | 312.70 ms | 432.33 ms |

Reading 10.24 GB of codes in 14 ms needs about 731 GB/s before any other work. At the observed scan rate, a linear estimate allows about 4.5% of the codes in 14 ms or 2.2% in 7 ms. Scattered probes may be slower. The 1M result leaves room to test a 100 ms service target, but compares different algorithms, distances, recall and execution boundaries. The 100k layout test visited 13.9% of rows at 16 probes. It cannot establish an achievable 10M probe fraction.

## Which design lessons transfer?

- [Turbopuffer ANN v3](https://turbopuffer.com/blog/ann-v3) uses hierarchical centroids, a memory hierarchy and RaBitQ with full-precision refinement. Its [native filtering design](https://turbopuffer.com/blog/native-filtering) associates attribute index hits with clusters and local IDs. Compare per-cell counts and exact masks with the current block summaries. [Namespace affinity](https://turbopuffer.com/docs/architecture) motivates measuring cache locality and cold starts independently.
- [AWS enhanced filtering](https://aws.amazon.com/blogs/aws/amazon-s3-vectors-now-supports-metadata-pre-filtering-for-higher-recall-on-filtered-searches/) resolves predicates first. Its [filter contract](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-metadata-filtering.html) does not establish a physical hierarchy, quantizer or ANN algorithm. Benchmark the documented behavior and record the index mode.
- [RemoteANN](https://arxiv.org/abs/2610.25172) reports up to 16.1× fewer requests against its study baselines at a 97% target. Test reordering within and across clusters together with range merging and NVMe caching. This ratio does not transfer to ProximaDB.
- [RaBitQ-SSD](https://arxiv.org/abs/2610.02652) suggests hot prefixes and overlapped refinement. [ConStore](https://arxiv.org/abs/2610.21676) motivates grouping co-retrieved payloads. Measure speculative bytes wasted, cache eviction and p99. Probabilistic ANN bounds cannot certify an exact result.
- [Filtered ANN as a Phase Transition](https://arxiv.org/abs/2606.16341) and [learning-based query planning](https://arxiv.org/abs/2602.17914) motivate checking near decision boundaries with skew and correlation. [SIEVE](https://arxiv.org/abs/2507.11907) supports testing specialized indexes for reused predicates. Compare against a simple measured rule before training a planner.

## Cost screen

Apply the [existing model](../pax_windows_20261212/parity.py) with 4,112 logical bytes per vector (FP32 × 1024 and a 16-byte key), one index, no metadata and small returned IDs. Use [S3 Vectors example rates](https://aws.amazon.com/s3/pricing/) and [Turbopuffer Launch](https://turbopuffer.com/pricing) with its [queried byte tiers](https://turbopuffer.com/docs/pricing-log). These are illustrative USD per million queries. AWS includes requests and processed data with responses within its allowance. Turbopuffer includes only the queried-data component, excluding returned bytes and the monthly minimum. Use these estimates as engineering limits.

| Rows | S3 Vectors | Turbopuffer scan | Cost ceiling at 30% gross margin on lower reference |
|---:|---:|---:|---:|
| 1M | $10.73 | $4.11 | $2.88 |
| 10M | $78.04 | $33.82 | $23.68 |

At [$0.40 per million Standard GETs](https://aws.amazon.com/blogs/storage/run-spark-31-faster-and-optimize-compute-costs-with-amazon-emr/), the 1M ceiling fits about 7.2 GETs per query **before** any compute or storage. On four busy CPUs the 1M median scan alone at an assumed $0.04 per vCPU-hour would use about $1.59/M if every request cost the median. Use measured CPU-seconds and actual utilization for cost projections. A 920-range plan billed as separate GETs would cost $368/M in requests alone. Page counts are not automatically GET counts.

## Qualification before a public comparison

Run matched clients against paid endpoints and a deployed ProximaDB service in the same region. Reuse identical vectors, key sizes, queries, freshness guarantees, metrics, k and projected bytes. Include 1M and 10M, one hot namespace and many cold ones, 8 QPS and a saturation sweep. Report errors and deadline misses. Rotate runs and separate cache fills. Use at least 10,000 distinct queries for primary latency distributions. Include 0.1%, 1%, 10% and broad predicates with correlated and anti-correlated filters, updates and deletes.

Report p50/p95/p99, throughput, recall@k against independent exact filtered truth, fill, per-tenant tails and confidence intervals. Record read requests, retries, bytes and CPU per query, idle reservations, memory, replication, storage, ingestion, compaction, transfer, endpoint, support and plan minimums. Compare total monthly cost at the same quality, freshness and throughput. Publish only the workload and range supported by measured evidence.
