# Parquet decode batch experiment on local Garage

On 2026-12-16, 144 of 144 timed statements matched their expected values.
The 64 timed ProximaDB statements all produced native completion evidence.
This experiment isolates a narrow BIGINT projection from TPC-DS store_sales.
It does not measure the complete TPC-DS suite.

## Elapsed seconds

One observation per cell and statement. Totals sum eight statements. First
is COUNT/MIN/MAX. Next three sums the three following unfiltered aggregates.
The remaining time covers two selective filters, a self join and an empty
result. A dash indicates the DuckDB control used its own defaults.

| Route | Target rows | SF1 total | SF10 total | SF10 first | SF10 next three |
|---|---:|---:|---:|---:|---:|
| PG18 pg_duckdb 1.2.2 | — | 1.097 | 5.362 | 1.136 | 3.506 |
| PG19 FDW 1.5-fdw | 1,024 | 2.135 | 20.983 | 4.993 | 14.705 |
| PG19 FDW | 8,192 | 3.334 | 22.263 | 5.025 | 15.866 |
| PG19 FDW | 32,768 | 2.925 | 21.719 | 4.862 | 15.259 |
| PG19 FDW | 131,072 | 2.933 | 21.826 | 5.154 | 15.195 |
| ProximaDB native | 1,024 | 5.828 | 59.256 | 51.089 | 7.626 |
| ProximaDB native | 8,192 | 5.362 | 55.191 | 50.278 | 4.405 |
| ProximaDB native | 32,768 | 5.517 | 51.805 | 47.813 | 3.549 |
| ProximaDB native | 131,072 | 5.220 | 52.950 | 49.468 | 3.031 |

## Interpretation

The PG19 FDW rows used their existing `budgeted` GUC default. ProximaDB's
native rows used the reader's historical `off` policy. The current inherited
`budgeted` native policy needs a fresh timing matrix; the correctness and
physical-batch observations remain historical evidence for that earlier revision.

Keep 1,024 by default. At SF10 the first native scan made 2,069 range
requests at all four settings and each subsequent full scan made 248.
Investigate first-touch range latency and per-file work before tuning decode
further. Larger pulls accelerated repeated native aggregates in this sample.
The first native scan's peak reservation went from 90,248 to 11,534,472
bytes between the endpoints. This is a receipt counter, not process RSS.
The stock FDW saw no aggregate improvement across eight queries. It still
fills PostgreSQL tuple slots. The samples cannot isolate Arrow sharing from
row conversion or establish a statistically reliable winner.

Separate instrumented builds counted physical batches in both readers.
The SF1 scan of 2,880,404 rows in 13 files went from 2,817 to 25 batches.
The SF10 scan of 28,800,991 rows in 123 files went from 28,168 to 245.
Both routes reached 131,072 rows per full batch. Never infer the physical
batch count from range requests.

## Method

Use the [Garage host](README.md#decode-batch-experiments) and the published
store_sales snapshot at each scale. Expose ss_ticket_number as BIGINT in
sales on all routes. Use the same snapshot ID, fixture digest, SQL and
expected scalar rows. Follow this order once per fresh server and setting.

```sql
select count(*) as n, min(ss_ticket_number) as lo, max(ss_ticket_number) as hi from sales;
select count(*) as n, count(ss_ticket_number) as present, min(ss_ticket_number) as lo, max(ss_ticket_number) as hi, sum(ss_ticket_number) as total from sales;
select sum(ss_ticket_number) as total from sales;
select sum(ss_ticket_number) as total, count(*) as n from sales;
select count(*) as n, sum(ss_ticket_number) as total from sales where ss_ticket_number between 10 and 20;
select count(*) as n from sales a join sales b on a.ss_ticket_number=b.ss_ticket_number where a.ss_ticket_number between 10 and 20 and b.ss_ticket_number between 10 and 20;
select count(*) as n from sales where ss_ticket_number in (1,20,90);
select count(*) as n from sales where ss_ticket_number < -1;
```

Use one fresh psql process per statement and time through receiving CSV,
including client startup. Check native receipts and SQL hashes. Check the
two PostgreSQL plans with EXPLAIN after timing. Disable JIT on PostgreSQL
and parallel gather on FDW. The DuckDB control uses a duckdb.query view of
iceberg_scan. ProximaDB retains inventory and range caches across connections
with serial cold manifests. PostgreSQL uses new backends. Garage and OS
caches were not flushed. Other compilation ran concurrently. These results
compare deployment paths on one shared machine and include cache asymmetry.

The timed candidate used a local Cargo override of the same reader source
as Git revision 8d43658717fd6329cbfa8aeb12e5837af7085d85. The FDW used
Arrow 60.1 and the native host used 60.2. A separate locked release build
from that Git revision reproduced all 16 answers, native receipt payloads
and range counts at 131,072. Exclude those checks and instrumentation from
the timings above. The subsequent upstream change at 686a67d9157 only
expands a reader regression test.

A separate verification used compact reader 07c14299ef306deb608b25837ae29d41f5add910.
Both FDW and ProximaDB reproduced all eight answers at both scales on a
fresh publication at 131,072. Native receipt payloads and range counts
matched. A separate PostgreSQL cursor check changed the target after
FETCH 1 in each direction. The open scan retained its original target and
the next scan adopted the new setting.

Do not extrapolate unchanged request counts to other layouts. An independent
two-column FDW test with three 65,536-row groups and a 31-row tail saw
17 ranges at 1,024 rows and 48 at 131,072. Continued-group windows require
the first group to cover the target. Measure both bytes and requests.
