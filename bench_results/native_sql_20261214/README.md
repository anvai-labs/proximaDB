# Native published SQL through PGWire, 14 December 2026

**448 native completions, 448 matching result descriptions, zero
fallbacks, zero native failures.** Direct references agree on 446
statements. The other two agree with independent calculations. The strict
SF10 TPC-DS gate remains open because the original PostgreSQL value
references for those two statements hit their 1,800 second limits.

This is a local functional test derived from TPC-DS and TPC-H. The
results cannot be compared with published TPC benchmark results. The
[qualification ledger](qualification/statements.csv) preserves each
attempt with SQL and output hashes. Its [summary](qualification/summary.json)
binds the four runs to the tested executable, reader, input publications,
plans and receipts. The [reproduction instructions](../../integrations/anvai-reader/qualification/native-sql/README.md)
include reference generation, the separate failure controls and offline
verification.

## Results by scale and SQL dialect

The 99 TPC-DS templates have two representations. The PostgreSQL variant
splits 14, 23, 24 and 39 into two statements each. That gives 202 inputs
for the same 99 templates. TPC-H adds 22 templates, for 224 statements
per scale. A row in the match column counts a statement once even where
two reference engines were checked. Wire checks compare column names
and PostgreSQL type OIDs using Parse and Describe.

| Scale | Suite | Native | Direct matches | Independent only | Wire matches | Output rows | Client seconds |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | px99 | 99 | 99 | 0 | 99 | 11,850 | 119.416 |
| 1 | pg103 | 103 | 103 | 0 | 103 | 11,775 | 125.420 |
| 1 | h22 | 22 | 22 | 0 | 22 | 20,086 | 28.791 |
| 10 | px99 | 99 | 99 | 0 | 99 | 37,390 | 1243.612 |
| 10 | pg103 | 103 | 101 | 2 | 103 | 38,221 | 1451.329 |
| 10 | h22 | 22 | 22 | 0 | 22 | 30,228 | 361.586 |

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

* The tested release source was `be8581017565a4600b497e3a55792c5da9714b3a`.
  Subsequent private type renames and documentation are outside that
  executable's fingerprint. Both scales used the same AnvaiReader
  revision `3a4f80a17d2a3242c2bc0c8156b1c1cba935b84e`.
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
  All 26 [extended protocol comparisons](controls/controls.jsonl) passed,
  including binary and NULL cases. Two [unsupported statements](controls/declined.jsonl)
  returned `0A000` during Parse. [Revoking access](controls/revoke.json)
  returned `42501` without a successful receipt. Restoring access let
  the same prepared handle run again.

## How precise are the answer checks?

At **each scale**, 104 of the 618 `px99` output positions across 31
statements returned NUMERIC over PGWire and had only floating-point
Arrow answers. A match there establishes agreement within the tolerance.
It cannot certify the last decimal places. Six of the 76 `h22` positions
across four statements also have floating-point Arrow references. These
six have a separate matching PostgreSQL comparison. The `pg103` value
checks use PostgreSQL and, for the two timed-out references, the separate
integer calculations above. The [summary](qualification/summary.json)
enumerates the affected one-based positions in `arrow_comparisons`. A
strict block requires all designated direct references under their own
comparison rules.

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
