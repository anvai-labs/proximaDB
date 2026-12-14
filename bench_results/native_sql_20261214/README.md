# Native published SQL through PGWire, 14 December 2026

**448 native completions, 448 matching Describe results, zero
fallbacks and zero native failures.** Of the 448, 446 matched their
primary SQL references. Two matched alternate SQL and independent
integer calculations. The SF10 PostgreSQL reference gate remains open.
That leaves three of four strict workload blocks green.

This is a local functional test derived from TPC-DS and TPC-H. The
results cannot be compared with published TPC benchmark results. The
[qualification ledger](qualification/statements.csv) preserves each
attempt with SQL and output hashes. Its [summary](qualification/summary.json)
binds the four runs to the tested executable, reader, input publications,
plans and receipts. The [reproduction instructions](../../integrations/anvai-reader/qualification/native-sql/README.md)
include reference generation, the separate failure controls and offline
verification.

The [separate Garage study](garage/README.md) used the same release.
It measured a single projected column on the two DS scales. Combining
packed manifests and a warm range cache cut SF10 full-scan GETs from
1,343 to 126. Inventory reuse alone saved zero requests.

## Results by scale and SQL dialect

The 99 TPC-DS templates have two representations. The PostgreSQL variant
splits 14, 23, 24 and 39 into two statements each. That gives 202 inputs
for the same 99 templates. TPC-H adds 22 templates, for 224 statements
per scale. A row in the match column counts a statement once even where
two reference engines were checked. Wire checks compare column names
and PostgreSQL type OIDs using Parse and Describe.

| Scale | Suite | Native | Direct matches | Supplemental matches | Wire matches | Output rows | Client seconds |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | px99 | 99 | 99 | 0 | 99 | 11,850 | 153.740 |
| 1 | pg103 | 103 | 103 | 0 | 103 | 11,775 | 150.531 |
| 1 | h22 | 22 | 22 | 0 | 22 | 20,086 | 33.261 |
| 10 | px99 | 99 | 99 | 0 | 99 | 37,390 | 1392.539 |
| 10 | pg103 | 103 | 101 | 2 | 103 | 38,221 | 1436.796 |
| 10 | h22 | 22 | 22 | 0 | 22 | 30,228 | 370.660 |

The two SF10 exceptions are `pg103.001` (template 1) and `pg103.085`
(template 81). These correlated returns queries compare a customer's
total against 1.2 times the group mean. The PostgreSQL references
cancelled at the statement deadline. The [independent calculation](../../integrations/anvai-reader/qualification/native-sql/derive_fee.py)
reads the pinned Iceberg columns, groups integer cents, checks the
rounding boundary, preserves NULL handling and applies the state filter
at the appropriate stage. Both formulas also reproduced the SF1 PostgreSQL
answers. Each SF10 native result contains 100 rows. The strict report
returns failure for the missing PostgreSQL answers. Do not relabel the
timeouts or mix successes from different native binaries.

## What was measured

* The tested release source was `a3b4659182a2c6daf5cbc1dbb7824592baf268a1`.
  Both scales used the same executable and AnvaiReader
  revision `06df1ddb89b076b3aae2f19b67e26b927db82207`.
* The default-off `native-sql-tiles` feature ran through ProximaDB's
  loopback PGWire endpoint. A new `psql -X -w -q --csv` client submitted
  each locked statement once, sequentially. Planning and Describe do
  not issue a second execution. Receipts name the actual completion
  backend and match the normalized SQL digest. There is no credit for
  a planned native route or for a fallback.
* DataFusion supplies parsing, planning and expression kernels.
  ProximaDB schedules and executes the supported operators. AnvaiReader
  scans immutable local Iceberg v2 inputs. DuckDB 1.4.4 generated the data
  and provided Arrow answers for `px99` and `h22`. Stock PostgreSQL 19
  supplied row descriptions and the `pg103` and `h22` value references.
  At SF1, `pg103.014` and `pg103.015` used the completed hash-join
  reference profile after initial reference timeouts.
* The comparison checks multiplicity, NULLs and required ordering with
  ties. Integer and decimal reference fields use decimal comparison.
  Floating-point Arrow references allow `1e-9` relative and absolute
  tolerance even for native NUMERIC. Generated VARCHAR fields use TEXT
  in the Describe reference to match the test catalog.
* The [SF1 controls](controls/identity.json) used the same executable.
  All 69 [extended protocol comparisons](controls/controls.jsonl) passed,
  including binary and NULL cases. Twelve [unsupported statements](controls/declined.jsonl)
  returned `0A000` during Parse. [Revoking access](controls/revoke.json)
  returned `42501` without a successful receipt. Restoring access let
  the same prepared handle run again.

## How precise are the answer checks?

At each scale, 31 `px99` queries had 104 NUMERIC output positions
with floating-point Arrow references. The separate PostgreSQL 19
comparison verified those exact decimals on the same snapshots at
[SF1](qualification/exact-sf1.json) and [SF10](qualification/exact-sf10.json).
It checks numeric equality, including NULLs, multiplicity and required
order. The extra comparisons use the saved native answers. Six NUMERIC
positions in four TPC-H statements have a PostgreSQL comparison as well.

After PostgreSQL reached its deadline on the two returns queries, a
[second SQL oracle](qualification/alternate-sf10.json) ran the unchanged
statements once in DuckDB 1.4.4 over the same Iceberg snapshots. All 100
rows per query agreed, including headers, exact cell strings and order.
This supplements the two integer proofs. It cannot replace a PostgreSQL
result for the strict gate.

The full workload checks headers and results through simple-query
`psql` and measures type OIDs with a separate Describe. It does not
capture the OIDs on the simple-query DataRow connection. The extended
controls compare both the prepared and executed types plus the exact
binary or text payload on their own statements.

## What changed across the reader rebase?

The [earlier release](before_rebase/summary.json) at
`2c864b2ade707a6e669b8efe9566ef3a4f1a4d40` pinned AnvaiReader
`3a4f80a17d2a3242c2bc0c8156b1c1cba935b84e`. The rebuilt host uses
`06df1ddb89b076b3aae2f19b67e26b927db82207`. The subsequent PostgreSQL
planner update in [pgdatalake #328](https://github.com/anvai-labs/pgdatalake/pull/328)
did not change the reader sources or the 103 SQL inputs. The rebuilt pin and #328
share the same `pgdatalake-core` tree at
`02df081b806ada7e8a698edc8062cf2eb62f9f3a`.

Compare the [pre-rebase statements](before_rebase/statements.csv) to
the [rebuilt statements](qualification/statements.csv) by scale and
statement key. All 448 output hashes and every ledger column other
than elapsed seconds agree. The timed passes overlapped, so use this
comparison to check result stability. Neither run used Garage or
borrowed any successful rows from the other.

## Baseline and scan work

The [previous ledger](baseline/statements.csv) and [baseline summary](baseline/summary.json)
come from `4cc46d8367f1c200707df4c24d764df22647f75c`. They have the
same 446 direct matches and two independent matches, but lack live
description and reference binding. All four baseline blocks remain
unverified. Baseline seconds are included for orientation. Client times
include connection, serialization and transfer. The machine also ran
other work. A single pass on this host cannot establish a speedup.

| Scale | Suite | Baseline s | Scans | With safe hint | Arrow GiB delivered | Largest tracked reservation MiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | px99 | 125.500 | 880 | 222 | 21.75 | 612.36 |
| 1 | pg103 | 137.009 | 930 | 237 | 22.67 | 617.34 |
| 1 | h22 | 31.280 | 87 | 3 | 5.83 | 198.74 |
| 10 | px99 | 1451.375 | 880 | 222 | 206.42 | 6266.33 |
| 10 | pg103 | 1483.997 | 930 | 237 | 217.22 | 6259.36 |
| 10 | h22 | 397.490 | 87 | 3 | 58.32 | 2637.06 |

A hint indicates eligibility. These counters cannot establish physical
pruning or storage traffic. Arrow bytes count deliveries across repeated
scans before downstream processing. Reservation counters exclude host
and allocator overhead. The configured limits were 12 GiB per query and
two million result rows. The local host used an AMD Ryzen 9 7950X and
Rust 1.100.

| Scale | Family | Tables | Rows | Parquet files | Row groups | Parquet bytes |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | TPC-DS | 24 | 19,557,579 | 56 | 331 | 356,480,804 |
| 1 | TPC-H | 8 | 8,661,245 | 29 | 145 | 291,049,343 |
| 10 | TPC-DS | 24 | 191,500,208 | 362 | 3,092 | 3,875,543,041 |
| 10 | TPC-H | 8 | 86,586,082 | 247 | 1,406 | 3,119,563,425 |

The [design](../../docs/12-design/ADAPTIVE_QUERY_EXECUTION_2026_12_14.adoc)
keeps a separate gate for object-store performance. For those experiments,
hold the data files fixed, distinguish packing from validation and data
caching, measure every provider attempt and test revocation and snapshot
changes across statements. The local SQL timings do not establish
production isolation, general SQL compatibility or a cloud pricing claim.
