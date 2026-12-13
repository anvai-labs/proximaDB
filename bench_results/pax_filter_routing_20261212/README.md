# Choosing a PAX metadata index for filtered vector search

**Decision for the next prototype** — Keep each PAX segment self-describing. Extend the existing collection directory (PXCD) with compact page locations and selective posting lists. Route a query by both the eligible rows and their physical distribution. Use the existing per-segment path when a directory entry cannot be trusted.

This is an experiment on ProximaDB `0c6a01617`. It changes no writer, production planner, format version, defaults or service promises. [Raw measurements, controls and reproduction](EVIDENCE.md) and [external baselines and cost limits](COMPARISON.md) explain how to test this proposal.

## Reuse the hierarchy already present

[Iceberg](https://iceberg.apache.org/spec/#manifests) uses JSON table metadata, snapshots and a hierarchy of immutable manifests. The adopted v1–v3 formats use manifest lists with partition summaries and Avro manifests with file metrics. [Scan planning](https://iceberg.apache.org/spec/#scan-planning) uses conservative exclusion, including delete-file handling. The [v4 draft](https://iceberg.apache.org/spec/#version-4-metadata-structure-and-representation) describes an adaptive tree with Parquet root and leaf manifests. It is under development. [Puffin](https://iceberg.apache.org/puffin-spec/) is an optional container for additional statistics and indexes. None of this requires traversing a remote B-tree for each lookup.

The useful [Parquet page index](https://parquet.apache.org/docs/file-format/pageindex/) idea is to separate predicate values from physical offsets. Filter one column, carry surviving ordinals across projections, then resolve where the required bytes live. A collection can have this logical hierarchy without a chain of dependent object requests.

- [PXCD v3](../../crates/storage/proximadb-storage-common/src/centroid_directory.rs) already projects per-segment models, A0 cells, extents and optional decode keys, including filter facts.
- [The reader](../../src/storage/engines/sst/centroid_directory_reader.rs) plans unfiltered ANN globally. Its filtered path validates size and optional ETag, evaluates block summaries in memory and can drop whole segments. Surviving segments can use local filtered coarse probes. A segment with no trustworthy entry must still be considered.
- [Existing block statistics](../../crates/storage/proximadb-storage-common/src/block_prune_stats.rs) distinguish absent fields, nulls and types. They use bounds, complete small distinct sets (up to eight values, at most 32 encoded bytes each) and optional string Blooms. MessagePack encodes individual distinct values. [Segment layout](../../crates/storage/proximadb-storage-common/src/segment_layout.rs) already provides a local recovery path.

### Proposed read path

```mermaid
flowchart TD
    Q[Query, principal, metric, quality, projection] --> S[Pin live segments, visibility and fresh writes]
    S --> D[Cached PXCD generation]
    D -->|Valid entry| F[Segment and block exclusions]
    D -->|Stale or absent| L[Read local segment directory]
    F --> M[Intersect exact predicates, visibility and cell membership]
    L --> M
    M --> X{Result contract}
    X -->|Exact| E[Cover all eligible rows or prove exclusions]
    X -->|ANN| A[Probe eligible cells and choose shortlist width]
    A --> B[Optional RaBitQ then SQ8 or direct SQ8]
    B --> R[Refine with original vectors as required]
    E --> R
    R --> P[Merge with fresh rows, check visibility, project payload]
```

Treat the directory as a rebuildable projection of the pinned live set. Bind each membership or offset page to immutable object identity, generation, field ID, vector space, metric and model. Keep tombstones, duplicate versions, fresh unindexed segments and WAL-visible rows in the same query snapshot. Internal ordinals can change on compaction. Stable result IDs must survive a rewrite. Never reuse a mask across authorization scopes. Missing statistics retain candidates. Missing authorization must deny access.

For small collections keep the entire directory resident. Grow to a sorted root with byte offsets into independently readable leaves only when measured working-set size or rewrite cost warrants it. Cache by immutable identity and publish a new generation only after all referenced bytes are durable. Pin old generations until readers finish. Benchmark directory misses, metadata bytes and rewrite cost before imposing another network dependency.

## Pick the index by predicate

| Operation | Resident representation | Persistence and tradeoff |
|---|---|---|
| Ordinal → cell, page, byte extent | Direct arrays indexed by dense local ID | Fixed-width little-endian offsets at restart points. Constant time, wasteful for sparse external IDs. |
| Sparse sorted key or time interval | Sorted key and offset arrays with binary search and sequential scan | Compact immutable ranges. Use a mutable B-tree in a write buffer when ordered updates actually matter. Avoid one remote fetch per tree level. |
| Exact repeated key → local ordinal | Optional hash map on hot dictionary keys | Rebuild in RAM. No range order. Do not serialize bucket layout, pointers or hash seeds. |
| Numeric/time range | Per-page min, max, type and null counts | Comparison semantics must match the evaluator. Unordered data with broad bounds defeats pruning. |
| Tiny enum | Complete typed value set | Never truncate the set and then infer absence. |
| Repeated equality or IN | Dictionary → sorted page IDs for rare terms, bitmaps for dense terms, optional intra-cell row postings | Exact membership supports AND/OR. Use per-term density and measured reuse. Account for dictionary, offsets and update cost. A page hit still requires row filtering. |
| Cold sparse string equality | Bounded [Bloom filter](https://parquet.apache.org/docs/file-format/bloomfilter/) after bounds | A negative can exclude. A positive still needs verification. Cannot answer ranges, counts, row positions or authorization. |
| Vector distance | Cell model, extents, eligible counts, conservative metric bounds where valid | Probe order is approximate. Exact exclusion requires a proof for the actual metric and scoring kernel. |

With 391 pages and a shared dense dictionary, a dense per-term bitmap needs 49 bytes. A sorted page list with 16-bit IDs and one 4-byte start offset costs about `4 + 2m` bytes for `m` pages, excluding a shared end offset, tags and alignment. Switch near 23 pages in this representation. For larger shards compare run containers and compressed bitmaps with measured intersections. Never truncate page IDs to fit a local type.

**First writer experiment to promote** — Budget the entire statistics table. PXCD v3 [omits tables over 65,536 bytes](../../crates/storage/proximadb-storage-common/src/centroid_directory.rs#L142). In the single-column, 391-page fixture with 129 distinct strings per page, a 160-byte Bloom reduced matches in the footer to 18.92 pages per query but grew the table to 74,306 bytes. The directory would retain all 391 pages. Limiting each filter to **128 bytes** instead produced 61,794 bytes and 23.83 directory candidates versus 385.50 with today's writer. This is a workload example. A second field could consume the remaining budget.

Reserve base statistics first, then choose per-field bytes by expected avoided work and reuse. For a streaming writer, put every observed key in the chosen filter, including the key that crosses a distinct-count limit. Drop the entire optional summary when saturated. When re-encoding at a different size, replay all keys or use a separately validated folding scheme. Never truncate a populated bitmap. At 92 of 100 possible terms per page the present Bloom saves only 30.21 pages relative to bounds. A dense exact page bitmap there costs just 4,900 additional bytes with shared term IDs. Test multiple fields, huge cardinalities, mixed types, nulls, missing fields, rewrites and corrupted or stale summaries before deployment.

## Choose serialization separately

Keep small configuration and diagnostic properties in JSON and use Protobuf for typed RPCs. Preserve the existing binary directory envelope, stable field IDs, lengths, version and checksum. Store fixed-width roots in memory. For large cold numeric leaves evaluate the existing Parquet delta codec first. Use independently indexed blocks, with a plain fallback for high-entropy columns. Do not compress the entire directory into one stream if a query usually needs a few leaves. Keep Avro for Iceberg v1–v3 exchange. Use MessagePack for small heterogeneous values where a per-field schema is unsuitable.

[Byte measurements](EVIDENCE.md#wire-footprint) found only 0.13 bytes per irregular entry between custom indexed deltas and Parquet delta encoding. A new decoder would need to win on CPU, projection, request count or tail latency before adoption. Do not change existing PXCD readers based on a six-integer fixture.

## Plan by workload

1. Resolve scope, valid versions, projection and predicate. Track surviving segments, page runs, cells, rows, cache hits and confidence. Use per-cell matching counts for ANN expansion. Fetch exact local row masks only for relevant cells. A metadata match on a page cannot identify its matching rows.
2. Estimate bytes, number of dependent request waves, CPU and tail exposure for each valid plan. A 1% contiguous filter took one planned f32 range, a scattered 1% took 920. For scattered reads compare bounded range growth and a broad contiguous scan against resident compressed codes. Group reads only within a compatible object and generation. Restrict speculative prefetch to a byte and concurrency budget and cancel when enough evidence arrives.
3. For exact L2, order groups by a lower bound. A full-space enclosing ball gives `max(0, ||q-c||₂ − r)`. Skip only if the conservative lower bound strictly exceeds the current kth eligible distance in matching units. Equality, unknown bounds and rounding uncertainty retain the group. Use original FP32 when that is the contract. A separately proven reconstruction interval can avoid some reads for IDs. Distances require exact scores. Do not reuse approximate PCA radii, probabilistic RaBitQ error or cosine/dot bounds as this proof.
4. For ANN use cell-first routing on large broad searches. On sparse masks compare direct SQ8 and direct FP32 with a cascade. Widen probes and rerank when near-cutoff ambiguity, poor fill or observed recall warrants it. A full top-k list alone cannot establish recall. Compare against a sample of filtered exact ground truth. Never turn an exact request into ANN to meet a deadline.
5. Physically group hot rows by cell then by a common filter within each security boundary for mixed workloads. Prefer tenant-first for predominantly isolated traffic. Group payload, FP32, SQ8 and RaBitQ into **separately readable stripes** in the same segment. Add FP16 only for an explicit precision contract or a measured gain. Fetch titles and other regular columns for final IDs. Return planner counters in an authorized query trace without exposing other tenants' statistics.

### Product checks

Victor retrieval favors scoped ANN with projected snippets. CtrlStep audit decisions can require exact IDs and a pinned generation. A pgdatalake backfill favors columnar scans and bulk reads. Show AnvaiOps users the result contract, estimated and observed pages, bytes, cache misses, range requests, latency and sampled recall. Keep low-level knobs out of signup. These are suggested validation workloads.
