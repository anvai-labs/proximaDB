# Native PGWire scan attribution on Garage

**A short list of qualifying files can still be expensive to read.**
In the SF10 cold ticket scan, changing the writer's page row limit
reduced GETs from 2,192 to 1,343 at fixed file and row group counts.
Treat page geometry and request scheduling as separate inputs to the
scan cost model.

## Scope and measurement

The [qualification host](../../integrations/anvai-reader/qualification/native-sql/README.md#match-each-garage-meter-to-its-sql-attempt)
ran on loopback with reader `e68d49bbdd518ca3fa5fa893feac9573771d479d`,
the shared admission owner and a private local journal. A new psql
client sent each SQL statement once per arm. Each arm used a fresh
process. The baseline crosses two manifest layouts, decoded inventory
reuse on or off and in-memory range retention on or off. Read the
[previous trial](../native_sql_20261214/garage/validators/README.md)
separately. These are local request counts for one projected column on
generated store sales. They cannot establish cloud latency or price.

Each successful attempt has one start, one conversion and one native
receipt. Each opened source has a separate meter paired to the same
attempt and run number, including each side of the join. The five
answers per arm must match an independent reading of the ticket
values. A revoked grant before the fifth statement yields no receipt
or provider IO. The restored grant is checked again. The separate
mismatched-validator probe must fail on one range with no successful
data read. Keep that failed probe outside the success totals.

## Baseline

The baseline produced 80 native answers and 96 successful opening
meters across both scales. Four writer controls and ten window controls
added 70 answers and 84 meters. For each scale and statement, every
experiment matched the same SQL digest, CSV digest and total candidate
count. Ten additional short reads appear only in the reader table.
Neither the short reads nor these aggregate controls extend the full
TPC-DS reference ledger.

[Scan records](scans.csv) contain one line per successful, fully consumed
opening. Use experiment, scale, layout, inventory flag, range flag,
query and opening together. Add request counts across the two join lines
but count the repeated statement total and result digest once. A blank
file count means that no filter observation was available. Preserve the
private journal and raw meters separately. This export omits the private
identifiers used during validation.

| Scale | Manifests | Cold GETs | Warm GETs | Warm range predicate | Warm self-join |
|---|---:|---:|---:|---:|---:|
| SF1 | 13 | 222 | 28 | 16 | 32 |
| SF1 | 1 | 210 | 16 | 4 | 8 |
| SF10 | 123 | 2,192 | 248 | 126 | 252 |
| SF10 | 1 | 2,070 | 126 | 4 | 8 |

These rows use range retention. Packing manifests reduced SF10 metadata
GETs from 125 to three per opening. Warm ranges still need a conditional
validation for each selected data file. The range predicate selected one
of 123 files and pruned three of the four row groups examined in that
file. Both sides of the self-join made their own access checks and
requests. None of these measurements identifies page pruning.

## Writer control

The original and republished SF1 files under PyArrow 20.0.0 each
required 139 cold GETs. The controlled comparison below holds PyArrow
at 23.0.1. It uses fragmented manifests, inventory reuse and a fresh
range cache. All counts include metadata. The ticket column has one
dictionary page per group in addition to the data pages shown.

| Scale | Max rows per page | Files | Groups | Data pages | Cold GETs | Warm GETs |
|---|---:|---:|---:|---:|---:|---:|
| SF1 | 20,000 | 13 | 49 | 181 | 222 | 28 |
| SF1 | 65,536 | 13 | 49 | 49 | 139 | 28 |
| SF10 | 20,000 | 123 | 490 | 1,822 | 2,192 | 248 |
| SF10 | 65,536 | 123 | 490 | 490 | 1,343 | 248 |

The SF10 compressed ticket chunks grew from 8,196,824 to 8,373,238
bytes at the larger cap. Those sizes exclude other columns, metadata
and transport overhead. A data page and a range request have different
boundaries. Never estimate page exclusions by subtracting GET totals.

## Reproduction

Use the two Python environments and fresh paths in the
[Garage procedure](../../integrations/anvai-reader/qualification/native-sql/README.md#garage-qualification).
Source data came from the previous SF1 and SF10 Iceberg fixtures.
Republish the source Parquet files in sorted path order through
`prepare.publish` using single-threaded DuckDB 1.4.4 views and
PyIceberg 0.10.0. Verify the schema, row counts and footer writer
version before uploading. Run SF1 first and pass `--scan-coverage` to
`garage_pg.py`. Use a fresh Garage node per publication.

For the diagnostic page control only, set the PyArrow ParquetWriter
keyword `max_rows_per_page=65536` in the isolated publisher process.
Keep the configured row group at 65,536 rows, Zstandard compression
and the 64 MiB Iceberg target. Leave all other writer settings
unchanged. Count pages by walking the ticket column with the Rust
Parquet page reader over every row group. Run `--smoke --scan-coverage`
for each writer variant. No default writer setting changes here.

## Reader control

A diagnostic build of the same host exposed the existing reader's
`RunReadOptions::with_read_window_growth` in a disposable adapter copy.
The checked-in adapter retains its original behavior. The only runtime
variable in this comparison was the window policy. Each scale used
one PyArrow 23.0.1 publication with default page sizes. Each mode
started a new process with inventory and range caches enabled, using
the fragmented layout. Compare the full scan on cold ranges with a
second, separate experiment that stops after one row on cold ranges.

| Window mode | Cold GETs SF1 | Cold GETs SF10 | LIMIT 1 GETs SF1 | LIMIT 1 GETs SF10 |
|---|---:|---:|---:|---:|
| Off | 222 | 2,192 | 19 | 129 |
| On | 127 | 1,221 | 19 | 129 |
| Auto | 129 | 1,223 | 19 | 129 |
| Budgeted | 129 | 1,223 | 19 | 129 |
| Bulk | 128 | 1,222 | 18 | 128 |

All five modes recorded 28 warm GETs at SF1 and 248 at SF10. The warm
range predicate used 16 and 126 respectively. For the SF10 cold scan
`On` avoided 971 requests (44.3%). `Auto` avoided 969 and defers growth
until a scan continues. Prioritize `Auto` for a wider test with object
response bytes, cancellation, wide projections and concurrent tenants.
A difference of two requests cannot determine which policy uses less
memory or performs best. Keep the shared reader responsible for deciding
which ranges to combine. Avoid adding a second cache to SQL dispatch.

For the short read, submit `SELECT ss_ticket_number FROM sales LIMIT 1`
once through psql per fresh host. Expect one SQL result, one start and
conversion pair, and one request meter with matching attempt and run.
All ten returned one row from a 1,024-row batch. No opening reported
consumed EOF. The stop control measures cancellation separately from a
fully drained read. The query has no ordering guarantee.

To repeat the five-mode control, use a private build of the pinned
adapter and choose the mode on the trusted host, outside SQL. In
`NativeRun::begin`, apply the option after constructing the pruning
request and preserve the remaining admission, schema and cache setup.

```rust
let mut options = self
    .limits()
    .with_integer_pruning(std::mem::take(&mut self.pruning))
    .with_read_window_growth(mode);
```

For each mode run the smoke arm with coverage enabled and a new output
directory. Keep the short-read experiment on a separate publication.
Keep the live grant checks, file validators, attempt journal and meters
enabled throughout. The diagnostic is separate from the baseline and
does not set a production default.

## Overlapping identical statements

Two clients scanning a cold snapshot both fetched manifests. A single
retained inventory entry did not prevent simultaneous cold reads.
The [pair control](../../integrations/anvai-reader/qualification/native-sql/README.md#check-overlapping-identical-selects)
used the fragmented layout, inventory and range reuse, the pinned reader
above and a fresh loopback Garage process for the trial. Each scale ran
on a fresh host. Both clients submitted the same full ticket aggregate
as the serial cold control using the same principal. Both starts committed
before either conversion. Every result matched the independent calculation
and both CSV files at each scale matched byte for byte.

| Scale | Reader run | Rows | Groups examined | Grant checks | Metadata GETs | Data GETs | Total GETs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SF1 | 1 | 2,880,404 | 49 | 5,643 | 15 | 207 | 222 |
| SF1 | 2 | 2,880,404 | 49 | 5,643 | 15 | 205 | 220 |
| SF10 | 1 | 28,800,991 | 490 | 56,345 | 125 | 2,063 | 2,188 |
| SF10 | 2 | 28,800,991 | 490 | 56,345 | 125 | 2,065 | 2,190 |

Each opening had one live resolution, one meter, one authorized EOF
and zero failed requests. The host observed one inventory fill and zero
inventory hits at each scale. Data GETs include file validations.
The totals of 442 and 4,378 GETs measure requests on the two pairs.
They cannot identify which byte ranges were fetched twice. Keep client
timing out of performance comparisons for this unoptimized build.

Next, compare independent misses with coalescing identical in-flight
ranges at the reader cache. Record validated object version, range and
physical request ownership privately. Verify each caller's grant and
snapshot independently. Cancel a waiter and a producer separately and
refuse partial publication. Reconcile one physical charge per request
with each waiter's logical consumption. Keep repeated mandatory
validations separate from shareable misses.
