# Picking a read path by output, demand and locality

**Engineering decision, 2026-12-12.** Keep the current production format. Evaluate one optional precision layer over the same immutable SQ8 ordinals for ranked IDs. For a busy index serving distances, measure a resident f32 cache first. Require an explicit output contract. Never turn an exact search into ANN or return a lower bound as a score.

## Reproduce the decision

Run the first two commands three times, saving stdout as `sift-{1,2,3}.csv` and `rotate-{1,2,3}.csv` in this directory. The last commands use the checked-in trials and Python's standard library.

```sh
cargo run --locked --release -p proximadb-storage-common --example pax_windows -- "$HOME/sift1m" --workloads
cargo run --locked --release -p proximadb-storage-common --example pax_windows -- "$HOME/sift1m" --workloads --rotate
cd bench_results/pax_windows_20261212
python3 -B -m unittest
python3 parity.py
python3 parity.py --output scores --memory-mib 32
python3 parity.py --millions 0.1
python3 parity.py --output ids --other-gets 1 --extra-waves 1 --overhead 0.10
```

## What the user asks for

| Experience | Contract and planner decision | User-visible fallback |
|---|---|---|
| Victor suggests runbooks | ANN ranked IDs, top 10, observed recall floor. First apply allowed scope and visibility. Fetch titles only for winners. | Include the cost of title lookups. Never serve a cached row after access or snapshot changes. |
| CtrlStep decision with an audit receipt | If the decision requires an exact nearest match, scan every eligible row or prove exclusions. Pin data and record metric, generation, predicate and order. | Use filtered exact. An exact distance on an ANN candidate does not certify the set of candidates. |
| Interactive score threshold or reranker | Require original distances within the shortlist. Prefer a hot f32 cache. | Fetch every ambiguous raw vector. Admit a slower queue only with explicit user policy. |
| pgdatalake backfill or large filtered scan | Prune first, share contiguous reads, project columns late, cap CPU and bytes separately. | Defer or split by snapshot if over budget. Do not silently reduce recall. |
| Rarely used tenant | Keep a compact directory, charge cold starts to the workload and evict by bytes saved per second of tenancy. | Show cold latency and the absence of a qualified warm plan. Avoid pinning every trial. |

Proposed console controls are **results** (IDs, distances or payload), **quality** (exact or ANN with a recall target), **p95 target**, **monthly queries** and **memory limit**. Explain the chosen path with measured recall, memory, projected p95, cost headroom and sample age. Keep low-level gap knobs out of the signup flow. Show an explicit unqualified state if no plan fits. The CLI covers warm ANN for IDs and distances. The other rows describe the next integration gates.

## Measurements

Same 100k x 128 SIFT sample as the [range experiment](README.md), 32 queries repeated three times per corpus, 128 candidates and scalar f32 top 10. Each trial also uses a normalized Walsh-Hadamard transform of the same base and queries as a quantization stress test. The transform preserves full L2 in real arithmetic but changes the 112-dimensional prefix. Recompute truth for each corpus. These are two views of one dataset.

| Resident strategy | Data MiB¹ | SIFT mean raw GETs | Rotated mean raw GETs | Rotated p95 GETs | Rotated mean raw bytes |
|---|---:|---:|---:|---:|---:|
| SQ8, fetch all candidates | 13.7 | 122.00 | 121.50 | 125 | 79,632 |
| SQ8 + bound, distances | 14.1 | 19.25 | 72.78 | 107 | 44,768 |
| SQ8 + bound, IDs | 14.1 | 18.56 | 72.66 | 106 | 44,592 |
| Refined, distances | 26.7 | 9.97 | 10.03 | 11 | 5,200 |
| Refined, IDs | 26.7 | 0.28 | 1.09 | 4 | 560 |
| SQ8 + full f32, either | 62.6 | 0 | 0 | 0 | 0 |

¹ Data layout estimate with a 16-byte key per row, exclusive of scratch memory, metadata, replicas and allocator overhead. The harness holds all arms and reference data concurrently. The fine layer replaces the coarse error array for this estimate. Raw GETs count actual InMemory object_store range calls against the f32 stripe after the resident shortlist, excluding cache fill. With refined IDs, 29 of 32 queries on original SIFT and 19 of 32 on rotated SIFT needed zero raw GETs per trial.

All six paths matched the ordered f32 shortlist rerank for every query. Recall@10 against exhaustive search was 98.75% and 100% respectively. The production fused SQ8 L2 kernel reduced median resident prefix scoring and selection from 8.15 to 1.33 ms on SIFT and 8.31 to 1.42 ms rotated. No shortlist membership changes were observed. The fused kernel always ran second. Cache warmth, concurrent builds, scalar summation order and this small query set limit inference. The hosted services were not benchmarked.

### One million vectors under contention

Use the same release commands with `RAYON_NUM_THREADS=4` and add `--million`. Save the six files with an additional `million-` prefix. This mode alternates serial and parallel fused scoring first across query IDs. The parallel scan retains 128 rows per 8,192-row tile and reduces those candidates in the same distance and ID order. Any globally qualifying row must first qualify within its tile. Every ordered shortlist matched its serial counterpart.

| 1M view | Recall@10 | Full → refined ID GETs | Refined distance GETs | Serial → tiled scan median | Tiled scan p95 |
|---|---:|---:|---:|---:|---:|
| SIFT | 98.125% | 125.03 → 0.375 | 10.00 | 15.72 → 7.15 ms | 37.86 ms |
| Rotated | 100% | 125.06 → 1.563 | 10.13 | 21.20 → 18.61 ms | 50.84 ms |

This run shared a 16-vCPU WSL host with builds. The median improved while the tail missed a 10 ms target. Do not promise a latency service level on these samples. Reserve workers only with available capacity, bound active tiles and back off to one worker when queued. Measure a dedicated host before choosing admission thresholds.

```sh
python3 parity.py --million --memory-mib 650 --deadline-ms 50
python3 parity.py --million --memory-mib 650 --tiled --millions 10 --deadline-ms 10
```

Both scenarios return no qualifying candidate. With a million monthly queries, a 267 MiB refined cache alone costs about $0.95/M under the assumptions below. The 626 MiB full cache costs about $2.23/M before CPU. In the second scenario the model charges four workers for the measured parallel scan time and one for reranking. Higher usage amortizes RAM, but cannot resolve the observed latency tail. Next test the existing coarse directory and selective cell residency before spending more on parallel scans. The older [wire study](../../docs/history/evidence/PAX_SIFT_SCALE_REQUESTS_2026_11_22.adoc) also found a discovery LIST per cold query. Include that cost when a pinned immutable directory is unavailable.

### Why it works

1. Scan the resident SQ8 prefix with the existing fused kernel. For the experiment, score all 100k rows to isolate reranking. Production coarse routing should reduce this work. Preserve the original candidates.
2. Store the maximum absolute reconstruction error per row rounded outward. A second, optional signed byte per dimension captures the residual with a per-row scale and a new bound. Reconstruct only shortlisted rows. No new on-disk PAX region is required to evaluate it.
3. Enclose each f32 coordinate and accumulate lower and upper squared distances in the same order as the reference. Exclude only lower bounds strictly greater than the kth upper bound. Keep ties. For ID-only ranking, disjoint intervals with guaranteed membership can use an internal order key. Distances require a collapsed interval or an original row.
4. Batch remaining ranges under the same 25% overread limit. Empty waves issue no calls. Missing proof must fall back to original rows. Never transfer these bounds to cosine, inner product, a different decoder or a reassociated reduction without new proofs and tests.

## Economic screen

Price references checked 2026-12-12. Model one 100k-row index, f32x128, a 16-byte key, no metadata, 10 small results. This is a **query-only engineering budget**, excluding ingestion, recurring disk storage and account minimums.

- [AWS S3 Vectors](https://aws.amazon.com/s3/pricing/) in US East uses $2.50 per million queries plus $0.004, $0.002 and $0.0004 per processed TiB for the first 100k, next 9.9M and subsequent rows. Small responses here fall inside the allowance. The model gives **$2.692/M**. A narrower filter alone does not shrink the index used for billing.
- [Turbopuffer Launch](https://turbopuffer.com/pricing) uses a 1.28 GB query floor and marginal discounts above 32 and 128 GB. At $1 per decimal PB the scan alone gives **$1.28/M** here. Returned bytes and the $16 monthly plan minimum are excluded. Do not interpret this floor as a customer invoice.
- [S3 Standard requests](https://aws.amazon.com/blogs/storage/run-spark-31-faster-and-optimize-compute-costs-with-amazon-emr/) cost $0.40 per million GETs in this scenario. Assume $0.04/vCPU-hour, $0.005/GiB-hour and 730 warm hours. These are editable inputs. Mean single-threaded wall time approximates busy CPU. A 30% gross margin against the lower query reference leaves **$0.896/M** to cover all costs.

At one million monthly queries, the modeled allocation for refined IDs is **$0.225/M** on SIFT and **$0.551/M** rotated. Warm full f32 costs **$0.240–0.241/M** for either output. Refined distances cost **$4.10–4.13/M**. The default 64 MiB cap favors refined IDs on SIFT and full f32 on rotated SIFT. With a 32 MiB cap and distances, neither qualifies. At 100k queries/month even refined IDs cost $1.08–1.41/M. Low utilization reverses the decision.

The p95 column adds an assumed 4 ms per four-wide request wave to each local observation and takes nearest rank. No measured WAN latency is implied. Specify additional GETs and dependent waves separately. Add amortized cold fills, transfer, metadata, compaction, replicas, idle reservations, payload reads and the service overhead before business use. A single additional GET consumes $0.40/M, more than the rotated refined-ID headroom. The model selects a candidate only within the specified budgets. It does not demonstrate provider parity.

## Integration and launch gates

Keep refinement in a disposable cache keyed by tenant, immutable object/version, column, row order, encoding and decoder version. Account for memory before allocation and cancel obsolete fills. Rebuild alongside compaction, then publish through the snapshot transaction. Invalidate on deletion or changed visibility. Reuse existing PAX A0, same-wave Region B and Arrow projection mechanisms. Avoid another object per row or an external manifest per block. Collect low-cardinality counters for output, route, cache tier, fallbacks, waves, bytes, CPU, cache-fill amortization and exactness.

The production decision requires paired cold and warm S3 runs across 128/768/1536 dimensions and skewed multi-tenant traffic, concurrent ingest, restart, filtered misses and realistic embeddings. Compare the same region, stored data, output, metric, freshness and recall with both services. Publish throughput at fixed p95/p99, failures and full monthly bills alongside peak memory. Qualify exact separately against exhaustive filtered truth. Keep internal physical costs in shadow metering. Do not bill users for retries, extra cache misses or compaction.
