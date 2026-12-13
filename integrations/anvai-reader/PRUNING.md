# Choosing Parquet evidence for native Iceberg scans

**Decision, 13 December 2026.** Pay for optional reads only on the surviving
objects and only for a predicate that can use them. Compare both requests
and bytes with ordinary projected decoding. Keep one implementation in the
[shared reader](https://github.com/anvai-labs/pgdatalake/blob/lakehouse-dev/specs/lakehouse/modules/02g-predicate-evidence.md).
ProximaDB, PostgreSQL and embedded callers own binding, permission checks,
a correct residual and their respective visibility contracts.

## What is enabled

The [native adapter](README.md#bound-scan-predicates) accepts bound, signed
32-bit and 64-bit comparisons, positive short lists and closed intervals.
The shared reader uses compatible identity partitions, file bounds and
group bounds. It can try one packed split-block Bloom read for an eligible
equality or list. It picks the first such conjunct. The current limits are
2 to 1,024 surviving groups, consecutive known lengths, at most 64 KiB and
at most a quarter of the compressed predicate column. Those are admission
limits. They do not predict benefit. An offset without a length remains
readable without probing.

The remaining strategies below are qualification requirements. The page
and dictionary experiments use separate diagnostic readers. They do not
change the normal SQL dispatcher, enable page skipping, introduce an
index service or extend eligibility for managed cuts.

## Invariant and order of work

For the admitted snapshot, every visible occurrence satisfying the original
predicate must survive. A false positive costs work. A false negative loses
a row. Verify this over multisets, including duplicates, equality deletes,
position deletes and deletion vectors.

1. Authorize, pin and validate the projection, field IDs, types, schema
   evolution and required delete inventory even for a predicted empty result.
   Stop on lost access, changed identity, required metadata or decoding
   failure, a failed storage request or an applicable integrity error.
2. Use already available [Iceberg evidence](https://iceberg.apache.org/spec/).
   Plan by partition spec ID. An inclusive transform projection may reject
   a manifest or file only if every relevant row is excluded. For equality,
   evaluate the exact versioned bucket transform if supported. A matching
   bucket proves nothing about membership. For time or truncate transforms,
   keep boundary partitions. Evolved specs require independent binding.
   Never remove items needed to resolve pending managed tombstones.
3. Read only necessary fields including residual and delete keys. Reuse
   immutable, authorized footer bytes. Prefer signed, compatible group
   bounds before auxiliary I/O. Split offsets locate work. They do not
   prove coverage. Missing evidence leaves the region available for other
   valid tests. One unknown does not cancel an independent exclusion.
4. Rank applicable evidence on the remaining groups using the operator
   table and costs below. Skip a proposed read when ordinary decoding wins.
   A negative proof ends work on that region. A possible match or an
   unavailable auxiliary section passes control to the next useful test.
5. Map surviving row spans to each projected leaf by original row number,
   merge economical byte ranges, apply required deletes and recheck the
   complete expression. Defer wide payloads only where the saved I/O and
   CPU exceed the cost of a second pass. Keep the row identity through
   every mask. Run exact or approximate vector search with the appropriate
   filtered candidate set before final ranking.

### Operator decisions

| Bound expression | First evidence to try after admission | Optional work on survivors | When evidence runs out |
| --- | --- | --- | --- |
| Equality, positive IN, = ANY | Typed partition tuple, compatible bounds and a binary search on sorted unique literals | Use an affordable negative Bloom proof for scattered values, complete resident dictionaries for sparse domains, page bounds for clustered values | Any possible key keeps the region. Positive lists with NULL, casts or more than 64 inputs stay local in this adapter. |
| <, <=, >, >=, BETWEEN | Compare with the opposite endpoint, preserving inclusion and literal direction | Search ordered page boundaries or scan unordered page bounds. Skip Bloom for a general interval | Retain boundary pages and evaluate exact comparisons |
| IS NULL, IS NOT NULL | Exact count on a flat leaf with a proven logical row count | Null-page flags and proven defaults for missing fields | Unknown count or repeated path stays local |
| !=, NOT IN, NOT BETWEEN, IS DISTINCT FROM | A proven singleton or interval fully covered by the excluded set can sometimes reject ordinary values | Only a full SQL truth-table proof may use nulls, NaNs or complement | Never invert Bloom membership or negate a lossy mask |
| AND, OR, NOT | One impossible child excludes AND. All branches must be impossible to exclude OR | Intersect or union aligned row spans, cap expression size | No partial OR or negated hint. Current adapter declines an unsupported conjunction as a unit |
| Prefix, LIKE, regex, text search | A literal prefix with proven byte ordering may give a half-open interval | Compatible page bounds or complete dictionary, with residual | Locale rules, escapes, normalization and absent successors require explicit treatment |
| Spatial, nested paths, variant | Only proven necessary bounding-box or typed-path predicates | Reconcile nested definition levels, shredded and residual values, coordinate system and wraparound | Exact host evaluation, including SQL NULL versus missing and JSON null |
| Top-k, joins and dynamic filters | Only constraints legally necessary at the input before the join or limit | A complete build-side set or a monotone bound can guide a separately proven strategy | No early top-k cutoff based on estimates, no lost outer rows, no unqualified ANN recall claim |

### Logical and physical compatibility

| Type family | Proof required before extending the signed path |
| --- | --- |
| Signed, unsigned, narrow integers and booleans | Match annotation, order, exact width and sign extension. Hash the stored physical bytes. A promoted INT32 still has a four-byte hash input. Do not infer a signed integer from its physical type. |
| Decimal and fixed length bytes | Prove scale, precision, sign and lossless comparison. Decimal byte arrays use a different representation from fixed-width physical integers. Do not hash one encoding as another. |
| Date, time, timestamp, duration, interval | Bind epochs, units and UTC adjustment. Handle ambiguous local times. No generic order for INT96 or interval bytes. |
| Float16, float32 and float64 | Check declared column order and host behavior for both zeros, infinities and NaNs. Missing NaN counts are unknown. Treat unordered comparisons and multiple encodings of equal values conservatively, including Bloom probes. |
| Binary, UTF-8, UUID, enum, JSON and BSON | Establish byte ordering, padding and host equality. SQL enum order need not match label bytes. Native JSON comparisons cannot assume serialized order. |
| Struct, list, map, variant, geometry, geography and unknown annotations | Bind each leaf by stable identity and logical semantics. Repeated values can span multiple physical entries. A missing typed variant leaf may still have an unshredded value. Unknown semantics cannot prove exclusion. |

[Parquet logical types](https://parquet.apache.org/docs/file-format/types/logicaltypes/),
[variant shredding](https://github.com/apache/parquet-format/blob/apache-parquet-format-2.14.0/VariantShredding.md)
and [the tagged Thrift definitions](https://github.com/apache/parquet-format/blob/apache-parquet-format-2.14.0/src/main/thrift/parquet.thrift)
are the comparator and serialization references. The
[2.14.0 release](https://parquet.apache.org/blog/2026/09/11/2.14.0/)
and [feature table](https://parquet.apache.org/docs/file-format/versions/)
distinguish a format capability from what a writer actually emits.
FileMetaData.version does not identify the release. Inspect each chunk.

### Representations and marginal cost

* Keep the host translator separate from the reader. Use a closed operator
  enum, a typed field binding, bounded arrays for conjunctions and sorted
  deduplicated literals. One lower-bound search tests interval intersection.
  A hash set cannot answer that question efficiently. Bind the physical
  comparator once. Keep branching out of the per-row loop.
* A proof answers **excluded**, **possible** or **unknown**. Keep execution
  errors separate. Each provider consumes immutable metadata and returns
  a decision or a bounded read proposal. Let the authorized range reader
  handle I/O, caching and accounting. A cost estimate never proves absence.
* Prefer compact ordered intervals for clustered survivors, a bitmap for
  fragmented pages and shared row selections for projection. Require
  monotone offsets, valid extents, correct page counts and row boundaries.
  The [column index](https://parquet.apache.org/docs/file-format/pageindex/)
  describes page bounds. The offset index maps pages to rows and bytes.
  Different columns may use different page sizes. An offset index alone
  can locate known rows but cannot exclude a value.
* Group and page bounds may conservatively enclose actual values. Current
  group pruning requires exact endpoints. Relax that only with comparator
  and truncation tests. Legacy signed statistics, modern logical ordering,
  missing column order and IEEE total ordering need distinct checks.
  Missing null counts are unknown. Use byte-size and repetition histograms
  for sizing. Never derive exact logical row counts from repeated values.
* The [Bloom specification](https://parquet.apache.org/docs/file-format/bloomfilter/)
  permits negative membership tests. A possible match requires rechecking.
  For k absent keys each with false-positive rate p, the independence
  approximation for a surviving group is 1 − (1 − p)^k. At 1% and k = 64
  that is about 47%. Correlated keys and shared blocks require calibration.
* For a dictionary miss, first establish complete data-page coverage via
  encoding statistics. The [encoding list](https://parquet.apache.org/docs/file-format/data-pages/encodings/)
  alone cannot distinguish a plain dictionary page from fallback data
  pages. A dictionary used for decoding is also a required input to that
  decoder. Loss of an optional exclusion proof never licenses ignoring a
  required dictionary. Data Page V2 levels, byte stream split and preview
  ALP affect decoding and CPU choices. They supply no independent exclusion.
* [Puffin](https://iceberg.apache.org/puffin-spec/) can carry statistics
  and deletion vectors. Treat required deletes as visibility inputs.
  Estimated distinct counts and sketches can rank strategies only.
  Any external exact index must bind to the same immutable file, snapshot,
  field IDs, schema and coverage. Ignore an unqualified auxiliary index.

For each alternative, compute the change in requests, transferred bytes,
decompression, decoding, memory pressure and critical-path time after
accounting for cached ranges. Drop dominated plans. With a calibrated
bytes-per-extra-request value B, merging a gap g saves one request at
the cost of g more bytes. Merge when g < B within the memory, concurrency
and object limits. Compare the resulting plan against the full projected
read too. For a probe, weight saved work by its conditional probability
given prior exclusions. Recompute after every stage. Maintain independent
latency and monetary comparisons when their objectives differ.

Record action and skip reason, operator family, physical and logical type,
input list size bucket, surviving regions, optional bytes and requests,
cache hits, decode rows and residual rows. Never log predicate literals
or customer paths. A measured increase on dense inputs is a required
negative control for each policy change.

## Qualification evidence

**Original Garage snapshot.** SF1 store_sales at 675993968650022677 has
2,880,404 rows in 11 files. All 253 chunks had statistics, dictionary
pages and dictionary-only data-page encoding masks. None had a Bloom
offset, column index or offset index. The [native drill](README.md#paired-garage-example)
reduced ticket range requests from 68 to 14. Quantity stayed at 46.
Each arm also made 11 whole requests. Those gains come from existing
file layout and bounds.

**Dictionary diagnostic.** The 121 signed INT64 dictionaries matched the
distinct non-null values independently decoded by PyArrow. For each
file compute 1 − distinct/(max − min + 1). Raise to k for k independent
uniform draws with replacement inside the bounds, then average over files.
This estimates the probability that all keys are absent after bounds.
It is a sensitivity analysis. The workload distribution remains unmeasured.

| Key | One literal | Four literals | 64 literals | Total dictionary bytes |
| --- | ---: | ---: | ---: | ---: |
| ss_quantity | 0% | 0% | 0% | 1,804 |
| ss_ticket_number | 0% | 0% | 0% | 245,087 |
| ss_customer_sk | 80.375% | 41.734% | <0.001% | 655,074 |
| ss_cdemo_sk | 98.870% | 95.558% | 48.335% | 855,401 |

Prioritize a complete dictionary or packed Bloom study on sparse customer
keys. A tiny quantity dictionary still adds no exclusion after its bounds.

**Page diagnostic.** A separate Arrow Rust 60.1.0 experiment used 65,536
generated rows, differently sized key and position pages, limits 512
through 16,384 by powers of two, ordered and permuted keys, indexed and
unindexed files, plain, Snappy and Zstd compression settings, four
predicates and two read modes. All 576 scans matched the exact rows and
positions. For Zstd with 512-row key pages, equality read 146,279 vs
8,428 unique bytes on ordered keys and 214,033 vs 220,185 on permuted
keys. These counts cover the local metadata and data ranges.

**Separate SF1 replay.** Re-encode two signed columns per file with
PyArrow 20, Zstd, one group per file, a 16 KiB page target and 512-row
writer batches. Vary dictionary encoding and within-file order. Use Arrow
Rust to compare group-only scans and page selection with the same residual
and exact ordered pairs. Replay required regions against isolated Garage
objects, checking each response against source bytes. Fetch a cold 4 KiB
suffix per file, any missing index regions, then data. Count only replay
GETs and returned bytes. The replay knows file sizes and excludes catalog
work, fixture writes and deletes. It is distinct from production scanning.

| Dictionary enabled, input order unless specified | Group only | Page spans | Merge gaps up to 64 KiB | Merge gaps up to 256 KiB |
| --- | ---: | ---: | ---: | ---: |
| ticket = 220000 | 12 / 355,441 | 14 / 100,547 | 12 / 148,688 | 12 / 148,688 |
| ticket > 216000 | 13 / 669,706 | 15 / 422,928 | 14 / 466,650 | 13 / 669,706 |
| ticket IN (216000, 220000, 224000, 236000) | 13 / 669,706 | 22 / 190,400 | 15 / 300,109 | 13 / 612,565 |
| quantity > 90 | 22 / 3,498,802 | 22 / 3,498,802 | 22 / 3,498,802 | 22 / 3,498,802 |
| quantity > 90, quantity order | 22 / 5,730,091 | 33 / 1,496,862 | 33 / 1,496,862 | 33 / 1,496,862 |

Cells give requests / bytes. Across 96 plans the replay verified 2,189
ranged responses and 168,202,332 bytes. Sorting by quantity increased the
ticket range group-only cost to 1,074,733 bytes and eliminated page savings
on that query. Avoid global writer or coalescing defaults from this sample.
Measure realistic predicate frequencies, compression, cache state, cold and
warm latency distributions, delete workloads and provider charges first.

## Related work and next qualification gates

[DataFusion pruning](https://datafusion.apache.org/blog/2025/03/20/parquet-pruning/)
and [late materialization](https://datafusion.apache.org/blog/2025/03/21/parquet-pushdown/)
separate region pruning from row filtering. [Extensible Data Skipping](https://arxiv.org/abs/2009.08150)
motivates independent conservative metadata evaluators.
[Metadata-based NDV estimation](https://arxiv.org/abs/2603.24606) is useful
for costing. [Filtered lakehouse vector search](https://arxiv.org/abs/2608.05441)
motivates measuring file exclusions before per-file ANN.

Next qualify cached page spans against original physical deletes, cross-column
page alignment, malformed and absent indexes, independent writers and
storage refusal. Then compare dictionary and Bloom policies for the sparse
keys against the same projected baseline. Measure separate projection and
late-materialization costs. For vectors, compute filtered recall@k and
top-k completeness against exact search under the same pin. The scalar
evidence does not establish vector recall, end-to-end SQL latency or cloud
price parity.
