# Budgeting Parquet reads for native PGWire

**Test Budgeted next under a shared admission limit.** On SF10 the
six-column cold aggregate avoided 10,782 GETs and 6,931,172 origin bytes
relative to Off. The narrow aggregate avoided 969 GETs at a cost of
114,286 extra bytes, about 118 bytes per GET avoided. Keep Off as the
production default until memory pressure, cancellation and fairness
have been measured in a shared host.

## What changed with query shape

These are single local measurements on published Iceberg store sales
using the pinned reader, fragmented manifests and a fresh server for
each cold scan. Each total includes metadata. One row in the
[export](measurements.csv) represents one SQL statement, including
both inputs of a self-join.

| Scale | Columns | Off GETs | Auto GETs | On GETs | Budgeted GETs | Off bytes | Budgeted bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| SF1 | 1 | 222 | 129 | 127 | 129 | 1,101,566 | 1,120,508 |
| SF1 | 6 | 1,680 | 1,668 | 1,668 | 633 | 15,133,821 | 14,477,124 |
| SF10 | 1 | 2,192 | 1,223 | 1,221 | 1,223 | 10,886,853 | 11,001,139 |
| SF10 | 6 | 16,891 | 16,769 | 16,769 | 6,109 | 206,318,493 | 199,387,321 |

The pinned reader's
[window rules](https://github.com/anvai-labs/pgdatalake/blob/e68d49bbdd518ca3fa5fa893feac9573771d479d/src/backend/access/lakehouse/core/pgdatalake-core/src/parquet.rs)
explain the width effect. Ordinary growth covers up to four leaves.
Six leaves qualify for six 512 KiB slots with Budgeted. Auto can still
change footer reads even when projected chunks cannot grow. Keep that
decision in the reader. SQL only knows the projected schema, predicate
and expected consumption before opening the file.

The cold SF10 wide query returned the same row count and six sums.
Off took 195.49 seconds and Budgeted 85.12 seconds on this machine.
These are psql observations under variable load in debug builds. The
elapsed column includes the harness call, output and receipt read. Jobs
shared the machine and separate Garage fixtures. Do not extrapolate a
latency distribution, throughput improvement, provider bill or TPC score.

## Why packing matters more for selective reads

All cold filter arms evaluate `ss_ticket_number BETWEEN 10 AND 20`.
On SF10 the reader selected one of 123 files, pruned three of four row
groups and delivered 65,536 candidate rows. Native SQL returned 145
matches with a ticket sum of 2,198. The six-column control compared
all sums to an independent Arrow scan. Changing manifest layout retained
the same data and query under a separately published snapshot.

| SF10, six columns | Admission GETs | Other GETs | Total GETs | Origin bytes |
|---|---:|---:|---:|---:|
| Off, fragmented cold | 125 | 37 | 162 | 1,262,744 |
| Budgeted, fragmented cold | 125 | 30 | 155 | 1,251,965 |
| Budgeted, packed cold | 3 | 30 | 33 | 562,542 |
| Budgeted, packed warm | 3 | 1 | 4 | 10,369 |

Packing removed 122 requests before the data scan. The warm query
changed the aggregate output order, checked the grant again, resolved
the snapshot again and retained conditional validation. The remaining
four reads are meaningful. Skipping them solely because the cache has
data would lose the freshness proof. Separate publisher layout work
from reader window tuning.

The wide SF10 warm aggregate delivered 206,780,602 bytes from memory
with Off and 198,597,350 with Budgeted. Both used 248 GETs and 519,843
origin bytes. With this fixture, warm memory deliveries equal the
preceding cold range payload plus any in-scan memory deliveries.
The verifier checks this separately for each cold/warm and packed/repeat
pair. Delivered bytes measure reuse and can count the same data twice.
They cannot tell us how much memory remains occupied.

## Stop, overlap and memory controls

- Fresh `LIMIT 1` reads returned one row after delivery of 1,024 rows.
  These unordered results check early termination. They do not establish
  a deterministic first row. All 16 lacked a consumed EOF. On spent
  8,981 more bytes than Off for the single column at each scale with
  identical GET counts. A client disconnect during a read remains open.
- For each scale, Off, Auto and Budgeted also ran the same single-column
  cold aggregate on two fresh hosts against one Garage. Both clients
  matched the serial answer. The measured statement intervals overlap.
  This tests concurrent demand on storage. Each process owns its own
  caches, meter, grant and admission budget.
- The SF10 six-column cold process high-water marks were 3,731,604 KiB
  for Off and 3,734,712 KiB for Budgeted. Pre-query RSS was 3,453,668
  and 3,454,392 KiB respectively. Linux VmHWM is cumulative for the
  process. It includes server startup. A difference of 3,108 KiB across
  two processes cannot establish window residency. The reported native
  peak reservation was 352,984 bytes for both and covers a narrower scope.
  Measure reader reservations, active windows and retained cache bytes
  separately before changing defaults.

## Evidence contract

The [verifier](verify.py) checks the complete matrix, consistency of
result digests, overlap, counters and expected pruning geometry from the
sanitized CSV. Run from this directory with Python 3.12.

```sh
python3 -m unittest -v
python3 verify.py
```

The 108 statements include 16 early stops, 12 concurrent clients and
eight self-joins. Keep the SQL reference, shape and attempt checks in
the live harness. The exported hashes allow comparisons across arms.
They cannot independently authenticate the source or establish the
correct SQL answer. This experiment does not change the TPC-DS ledger.

`whole`, `range` and `stream` count completed reader operations.
Each opening used two bounded metadata streams, both recorded as range
GETs by the S3 meter. Origin bytes sum consumed bodies across those
three categories. They exclude transport overhead and cache hits.
`arrow_bytes` measures a different quantity after decoding. Blank
observations are unavailable. Join totals sum the two file and group
observations and use one process delta. The per-opening admission byte
split is ambiguous for joins. Only single openings report that split.
`rss_kib` is read before each call, `hwm_kib` afterward. All byte
counts except these two KiB fields use bytes. Each answer digest covers
the complete psql CSV including its header and output order.

## Reproduction and limits

Use qualification host
[1b9d405b4](https://github.com/anvai-labs/proximaDB/tree/1b9d405b4e7f7cf7e73dd5059be052bd6eebc0a3/integrations/anvai-reader/qualification/native-sql)
from #2679. The engine base was `afc30bbe8021634b157ca2256f3ff2265791dde6`.
Keep the pinned reader `e68d49bbdd518ca3fa5fa893feac9573771d479d` and
the host lock unchanged. The Python checks in this directory use only
the standard library. Acquisition requires the original development
environment and local data. Never publish the private logs.

1. Follow the [writer and publication procedure](https://github.com/anvai-labs/proximaDB/blob/1b9d405b4e7f7cf7e73dd5059be052bd6eebc0a3/bench_results/native_sql_20261215/README.md#reproduction)
   with PyArrow 23.0.1 defaults, 65,536-row groups and Garage v1.1.0
   on loopback. Use the existing checked bridge outside `192.168.1.0/24`.
   The fragmented and packed layouts use the first and last published
   pins respectively. Republishing the same Parquet data gives a fresh
   table identity. Preserve the publisher validators for each run.
2. In disposable copies of the adapter and host, set the existing
   `with_read_window_growth` option **after** `with_integer_pruning`.
   Pass the selected mode from the trusted harness. For the wider copy,
   enroll the six nullable BIGINT columns in `extract.query_text` order
   with Parquet and Iceberg IDs 1, 3, 4, 7, 10 and 11. Require exactly
   that projection and matching transport. Keep the validator proof,
   grant checks, inventory cache (32 MiB), in-memory ranges (256 MiB)
   and SQL result-cache bypass. Build with `cargo build --locked` and
   dev debug symbols disabled.
3. Use the [serial Garage controls](https://github.com/anvai-labs/proximaDB/blob/1b9d405b4e7f7cf7e73dd5059be052bd6eebc0a3/integrations/anvai-reader/qualification/native-sql/README.md#match-each-garage-meter-to-its-sql-attempt)
   with scan coverage. Use `extract.query_text(columns, query)` for the
   exact statements. Compare aggregates to scans of the original pinned
   fixture via PyIceberg and Arrow, independent of the PGWire transport.
   Keep the denied bind, restored grant, mismatched validator and journal
   controls on the narrow smoke path. Exclude rejected operations from
   the successful SQL matrix.
4. In the host read closure take `reader::storage::origin_snapshot()` at
   admission and again just after `sink.s3`. Log one `IO_BYTES ` JSON line
   on stderr per run. Include `run`, `admission` (sum of the three
   cumulative byte counters at admission) and the final six cumulative
   counters named in `verify.COUNTERS`. Include the three byte counters
   from `delivery` named in `verify.DELIVERY`. The fixture uses memory
   only. Map `*_gets` to the matching
   operation names. Never reset process counters mid-arm. Before and
   after each psql call sample the host PID via Linux procfs. Record
   `key`, `start`, `end` (monotonic nanoseconds), `rss` and `hwm`
   in `mem.jsonl`. Record timestamps for both clients on the same clock.
5. For each of Off, Auto, On and Budgeted use independent output roots
   for narrow, wide and filtered controls. Run SF1 before SF10. The
   narrow `<mode>-<scale>/pin-1-inventory-1-ranges-1` process executes
   cold, warm, selective, join and restored in order. The wide
   `<mode>-<scale>/full` process executes cold and warm. Give each width
   its own new `short` sibling process. For narrow Off, Auto and Budgeted,
   start fresh `client1` and `client2` siblings together using a barrier.
   Separate filter roots use `<width>/<mode>-<scale>/filtered`. Budgeted
   alone adds `<width>/Budgeted-<scale>/packed` with packed then repeat
   on one host. Save output as `<query>.csv` next to the original
   `receipts.jsonl`, `meters.jsonl`, `server.err` and `mem.jsonl`.
6. Run `python3 extract.py ROOT... > fresh.csv` on those private roots.
   The extractor rejects partial matrices and checks the packed answer
   against its reordered repeat before export. A repeat digest by itself
   has no peer in the public CSV. Treat the exact 2,048-byte validation
   probes, two bounded streams, selected rows and groups as fixture
   properties. Requalify the checks if the writer, layout or reader changes.
