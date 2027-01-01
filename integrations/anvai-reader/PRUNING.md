# Choosing Parquet evidence for native Iceberg scans

**Decision, 13 December 2026.** Pay for optional reads only on the surviving
objects and only for a predicate that can use them. Compare both requests
and bytes with ordinary projected decoding. Keep one implementation in the
[shared reader](https://github.com/anvai-labs/pgdatalake/blob/45bcee8cf28f1e1f27f36b20a9d357da0f999fff/specs/lakehouse/modules/02g-predicate-evidence.md).
ProximaDB, PostgreSQL and embedded callers own binding, permission checks,
a correct residual and their respective visibility contracts.

## What is enabled

The [native adapter](README.md#bound-scan-predicates) accepts bound, signed
32-bit and 64-bit comparisons, positive short lists and closed intervals.
The shared reader uses compatible identity partitions, file bounds and
group bounds. At #925 the reader can probe split-block Bloom filters for
up to two eligible equality or list conditions on distinct columns. It
prefers the condition covering the most groups, then the fewest requests,
then the first in input order. For 1 to 1,024 surviving groups, it can
combine or split reads under an 8 MiB file budget. Each read costs at most
a quarter of the covered column's compressed payload. See the
[request limits](https://github.com/anvai-labs/pgdatalake/blob/45bcee8cf28f1e1f27f36b20a9d357da0f999fff/specs/lakehouse/modules/02g-predicate-evidence.md#implemented-optional-bloom-strategy)
for the minimum payload and gap rules. A missing offset or length leaves
the group undecided.

The shared reader itself decides more than this adapter can send. Since
pgdatalake #604, #611 and #615 its PostgreSQL host sends comparisons of
dates, timestamps and decimals, since #594 it orders text in every collation
that compares by bytes, and since #592 the reader filters whole Arrow
columns before it converts their rows. An embedded caller can pass `IntegerPredicate` only,
and only to restrict coverage, so none of these comparisons reach a ProximaDB
scan. They need a wider hint type in the reader before this adapter can
translate more; pgdatalake's roadmap has that part of the reader among its
frozen tracks. The native operator keeps evaluating the original expression
in either case. #604 and #611 also alter which
[position deletes apply](README.md#answers-that-changed-with-pin-624).

The remaining strategies below are qualification requirements. The page
and dictionary experiments use separate diagnostic readers. They do not
change the normal SQL dispatcher, enable page skipping, introduce an
index service or extend eligibility for managed cuts.

## Completed source coverage

The reader reports the data tasks considered and selected once per
completed recorded open when it received a nonempty integer restriction.
An absent filter report can mean the adapter never offered one or declined
translation. Use the adapter's binding outcome separately. A reader decline
keeps every task. A bound restriction may also keep every task. Count row
groups only in files actually opened. A skipped file contributes no groups.
Report missing completion separately from a successful read with zero
candidates. Keep exact residuals, request meters and provider bytes independent.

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

[Reproduction commands, standalone Rust probes and original counts](qualification/parquet/README.md)
cover the dictionary and page diagnostics below. The offline check computes
requests and bytes from the recorded spans without object-store access.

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

## Query vocabulary and legal filter movement

A comparison is only one part of a query. Before looking for evidence in
a file, determine which relation supplies each input, which rows can be
removed and which values, errors, cardinalities and duplicates are
observable. A predicate may reach the scan only when it is a necessary
condition for retaining an input row. The caller supplies that proof.
The native reader adapter does not rewrite the operator tree.

### Inventory checked against Rust declarations

The inventory test parses the four source modules with a development-only
dependency. Each row below covers the named enum's top-level variants.
A change to these lists requires review. This checks names, not the
semantics of fields, operators, functions or SQL syntax. A declared
variant is neither a promise of SQL support nor permission to prune.

| Host enum | Declared variants |
| --- | --- |
| LogicalNode | Scan, Filter, Project, Join, Aggregate, Sort, Limit, Distinct, AssertMaxOneRow, Union, SetOp, Values, CteBind, CteRef |
| PhysicalPlan | Scan, Filter, Project, Join, Aggregate, Sort, Limit, Distinct, AssertMaxOneRow, Union, SetOp, Values |
| ScanAccess | FullScan, PkLookup, PkLookupBatch, SecondaryLookup |
| JoinKind | Inner, Left, Right, Full, Cross, Semi, Anti, AntiNullAware |
| SetOpKind | Intersect, Except |
| AggregateExpr | Count, Sum, Avg, Min, Max, StringAgg, Custom |
| AlgebraExpr | Pure, Sub |
| SubqueryExpr | Scalar, Exists, In |
| Expr | Column, Literal, Cast, BinaryOp, UnaryOp, IsNull, Between, In, Like, Case, Coalesce, NullIf, FuncCall |
| BinaryOp | Plus, Minus, Mul, Div, Mod, Eq, NotEq, Lt, LtEq, Gt, GtEq, And, Or, Concat |
| UnaryOp | Neg, Not |
| ProximaType | Boolean, Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64, Float16, Float32, Float64, Decimal, String, Symbol, Binary, Date, Time, Timestamp, TimestampTz, Interval, Duration, Uuid, ULID, Json, Jsonb, Array, Map, Struct, DenseVector, SparseVector, BinaryVector, Point, GeographyPoint, Null |
| ProximaValue | Boolean, Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64, Float16, Float32, Float64, Decimal, String, Symbol, Binary, Date, Time, Timestamp, TimestampTz, Uuid, ULID, Json, Jsonb, Array, Map, Struct, DenseVector, SparseVector, BinaryVector, Null |
| TimeUnit | Second, Millisecond, Microsecond, Nanosecond |
| VectorElement | Float16, BFloat16, Float32, Float64, Int8 |

Interval, Duration, Point and GeographyPoint are declared types with
no same-named scalar value variant here. A wire mapping is insufficient
to infer a scalar representation. Likewise, arbitrary functions, custom
aggregates, parameter bindings and nested element types are open families.
Require explicit capabilities for equality, duplicate equivalence,
hashing, ordering, grouping, casts, aggregation and physical decoding.
Never derive one capability from the existence of another.

### Relational boundary decisions

These are preconditions for a planner rule. They do not enable additional
rules. Assume deterministic, total expressions with equivalent evaluation
and no barrier, masking or policy changes. Rebind ordinals after each
projection and compare against stable identities. Preserve required errors
and three-valued behavior throughout.

| Operation | Candidate transformation | Counterexample or required gate |
| --- | --- | --- |
| Selection, projection, rename | Compose necessary filters and substitute a direct alias by lineage | An expression, ambiguous name or lossy cast needs its own proof. Keep filter, delete, grouping and ordering keys live. |
| Arithmetic, unary negation, CAST, CASE, COALESCE, NULLIF and functions | Invert a proven monotone mapping in its exact domain, rounding outward | Overflow, division by zero, different evaluation of a branch, volatility and non-injective casts can change results or errors |
| Inner and cross join | Push single-input restrictions. Rebind right-side ordinals. For an equijoin only, transfer compatible key restrictions when justified | Mixed expressions, incompatible equality, casts or correlated inputs stay above |
| Left or right outer join | WHERE on the preserved side may move down. An ON term on the null-supplying side may restrict that input | Filtering the preserved input by its ON condition loses unmatched rows. Pushing a nullable-side WHERE alone can invent matches. A null-rejecting conversion to inner join needs a separate proof. |
| Full outer join | Keep both sides until the join or prove a legal reduction first | Both sides can emit unmatched rows. Mark both outputs nullable. |
| Semi, anti and NULL-aware anti | Output only the left schema. A left WHERE condition may move. A definitive miss can discard a semi candidate | A miss can **qualify** an anti row. NOT IN also depends on an empty right side and UNKNOWN comparisons. Do not replace it with ordinary anti join. |
| Grouping and HAVING | A necessary predicate on grouping keys may move when every relevant grouping set contains them | COUNT(*) counts rows, COUNT(x) excludes nulls. Preserve DISTINCT, aggregate FILTER, ordered inputs and the single group of an empty global aggregate. A HAVING SUM condition cannot remove individual inputs. |
| DISTINCT and set operators | Distribute a deterministic filter on the common output domain into correctly rebound branches when equivalent on duplicate classes | Do not project away duplicate keys before duplicate elimination. Respect ALL multiplicities and common-type coercions on both sides. |
| Sort, limit, offset and ties | A plain order may survive a legal restriction. A local top-k can only propose candidates for a global merge with a compatible total order | Never move a later filter below a row cap. OFFSET requires earlier rows. WITH TIES can cross partitions. Physical file ordering alone proves no global SQL order. |
| Windows, ranking, frames and QUALIFY-like filters | A condition retaining whole partitions for every involved window can be considered | Removing rows within a partition changes ranks, peers or frames. No window variant in the listed plan enums. |
| Scalar or correlated subquery, lateral expansion, EXISTS, ANY and ALL | Preserve correlation scope, multiplicity, empty-input identities and null behavior | A scalar subquery must still fail on multiple rows. Do not filter below AssertMaxOneRow. Relational division needs its universal quantifier, including the empty divisor. |
| Shared CTE, recursion, VALUES and unnest | Restrict one consumer independently or prove a condition covers every consumer | A single consumer's filter cannot constrain a shared producer. Preserve recursive fixed points, row expansion, ordinality and outer null extension. |

See PostgreSQL's [join and grouping rules](https://www.postgresql.org/docs/current/queries-table-expressions.html),
[row and array comparisons](https://www.postgresql.org/docs/current/functions-comparisons.html),
[subquery expressions](https://www.postgresql.org/docs/current/functions-subquery.html)
and [SELECT evaluation](https://www.postgresql.org/docs/current/sql-select.html).
These are semantic oracles for comparison tests. They do not imply feature
parity with PostgreSQL.

### Local and parallel set operations

The [relational executor](../../crates/query/proximadb-relational-executor/src/lib.rs)
already concatenates UNION ALL, tracks distinct UNION keys in a hash set
and counts right-hand keys while streaming the left side for INTERSECT
and EXCEPT. The native Arrow lowering currently declines Union and SetOp.
The [shuffle implementation](../../crates/query/proximadb-query/src/distributed/shuffle.rs)
is a separate component. Its existence does not establish partitioning,
transport or retry guarantees for this relational plan.

Use the common, coerced **entire output row** as the default group key.
Set duplicate comparison groups corresponding NULLs together. Join equality
and WHERE use different truth rules. A shorter partition key is legal if
equal full rows always have the same owner. A shorter comparison key alone
cannot establish duplicate equality. Treat MINUS as the EXCEPT concept
where the dialect provides that alias. Do not infer parser support.

| Operation for one key appearing L and R times | DISTINCT output count | ALL output count |
| --- | ---: | ---: |
| UNION | 1 if L + R > 0 | L + R |
| INTERSECT | 1 if L > 0 and R > 0 | min(L, R) |
| EXCEPT | 1 if L > 0 and R = 0 | max(L − R, 0) |

1. **Concatenate** independent UNION ALL inputs. Preserve duplicate rows.
   Apply required ordering or limits at the appropriate global boundary.
2. **Merge sorted runs** when both inputs share an order whose equality
   classes match SQL duplicate comparison. Advance two cursors. Consume
   entire equal runs, including runs crossing batches, and apply the
   count table. Handle unmatched tails. Two already sorted inputs cost
   O(n + m) comparisons and bounded state for the key and counters.
   A k-way union can use a heap. Account for sorting and spill if
   compatible order is absent.
3. **Hash and count** for unsorted data fitting the budget. Preaggregate
   counts per side when duplicates make this cheaper. Partition or spill
   when needed. A dense, bounded integer domain may justify a bitmap plus
   a NULL slot for DISTINCT. ALL needs counts. A Bloom miss can avoid
   a lookup but cannot certify equality or determine multiplicity.
4. **Exchange by key** only if independent workers could see the same
   duplicate class. Reuse compatible partitioning, otherwise repartition
   both sides to matching owners or gather for a single final reduce.
   Range partitions must keep equal runs together or reconcile boundaries.
   A hash exchange need not preserve order. Merge ordered streams or
   re-sort locally before using two cursors. Balance skew by reducing
   per-side counts first. Never subtract counts locally before a global
   EXCEPT ALL reduction. A left occurrence on one worker and a matching
   right occurrence on another already falsify that shortcut.
5. **Prove equivalence** of comparison, hash, range partitioning and
   duplicate grouping per admitted type. Current row keys use float bits,
   decimal strings and tagged time units. Signed zero, NaN payloads,
   equivalent decimal spellings, time units and collations need explicit
   qualification. Unsupported nested or vector keys stay outside this
   strategy. An unproven comparator must not select a merge plan.

Require bounded queues, cancellation, spill accounting and exactly-once
contribution of each input partition on retries before distributed rollout.
For validation compare both orders of EXCEPT, empty sides, repeated NULLs,
skew, mixed integer widths, cross-batch runs and shuffled partitions to
[PostgreSQL set semantics](https://www.postgresql.org/docs/current/queries-union.html).
Do not interpret pruning a page bitmap as performing SQL duplicate
elimination. Physical positions are distinct even for identical values.

### Local algorithm experiment

In the [standalone Rust diagnostic](qualification/sets/README.md),
two-cursor merge, hash counts, a streaming
right-count probe and a four-bucket partitioned merge matched PostgreSQL 19
on 1,200 multiset results. Inputs included empty sides, two-column NULL
combinations, signed extrema and repeated runs. There were 100 pairs,
both operand orders and six DISTINCT or ALL cases. Each worker simulation
routed by the first key field and compared the complete row locally.
This tests ownership correctness without network or retry behavior.

Median milliseconds over nine optimized local iterations with 200,000 rows
per side, one varying integer and one constant NULL. A sorted merge receives
ordered inputs for free. The second arm pays to copy and sort both inputs.
The streaming hash arm builds a distinct set for UNION or consumes
right-side counts while probing unsorted left rows for ALL. Results include
output construction. No arm requires final SQL ordering.

| Key domain | Operation | Presorted merge | Copy, sort and merge | Streaming hash |
| ---: | --- | ---: | ---: | ---: |
| 100 | UNION DISTINCT | 0.31 | 13.94 | 6.11 |
| 100 | INTERSECT ALL | 0.82 | 16.01 | 6.71 |
| 100 | EXCEPT ALL | 0.28 | 8.78 | 6.88 |
| 1,000,000 | UNION DISTINCT | 2.93 | 16.66 | 41.71 |
| 1,000,000 | INTERSECT ALL | 2.90 | 16.10 | 36.14 |
| 1,000,000 | EXCEPT ALL | 2.83 | 16.34 | 34.90 |

Do not price sorting at zero on unordered inputs. Run local merge and
bounded hash qualification first. Add key exchange only for plans that
require cross-worker reconciliation. These are prototype timings under
a concurrent development workload, without Arrow conversion, SQL or
network cost. They do not establish a production crossover threshold.

### When to parallelize a set operation

Two more [local-thread controls](qualification/sets/threads.csv) passed the
same PostgreSQL 19 oracle for 1,200 multisets. One splits ordered slices at
shared lower bounds and runs two cursors per range. The other counts
unordered rows locally and routes the per-key counts to a final owner.
For example, a key with (L, R) of (3, 0) on one worker and (0, 2) on
another has global INTERSECT ALL multiplicity 2 and EXCEPT ALL multiplicity
1. Finalizing independently and concatenating would give 0 and 3.

Median INTERSECT ALL times in ms over nine samples on this host, 200,000
rows per side. The first three timings have identical presorted input.
The last column counts partial records sent by a separate unsorted
four-worker reduction. It does not measure bytes or network throughput.

| Workload | Serial | 4 ranges requested | 8 ranges requested | Largest 4-way range | Pairs routed by 4 senders |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100 keys | 0.415 | 1.510 | 1.916 | 103,711 | 400 |
| 1,000,000 possible keys | 2.657 | 1.035 | 0.875 | 100,661 | 380,878 |
| 90% identical NULL pair | 0.873 | 1.956 | 1.895 | 400,000 | 39,815 |

Use a local merge first. Estimate imbalance from both sets of split
positions before scheduling. For the last case all pivots coincide and the
single remaining task pays scheduling and assembly costs. Run that range
inline. For the sparse case, the four-worker UNION DISTINCT took 3.052 ms
versus 2.947 ms serially, while EXCEPT ALL took 1.868 ms versus 2.705 ms.
Include expected output volume in the choice. A reusable exchange should
accept the required keys from GROUP BY, DISTINCT or a set operator and
reuse a compatible distribution. A scan's file or row-group boundaries
provide no such guarantee. These controls do not enable parallel set
operators in the native engine.
