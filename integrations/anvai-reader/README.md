# ProximaDB native Iceberg scan with the embedded Anvai reader

This optional Rust package attaches one already authorized, committed
Iceberg run to ProximaDB's native `ExecutionOperator` and `Pipeline`. It
pins pgdatalake-core at 22a818acf20906b2fc246b33d5d1aedc19c69885. It builds
as a separate workspace so ordinary ProximaDB and server builds do not
download the PostgreSQL source tree.

Use this path for a published Iceberg snapshot. The embedded reader owns
field-ID projection, position and equality deletes, the live grant checks,
retained-buffer accounting and its existing range cache. A PostgreSQL
managed cut can include unpublished rows. This adapter has no PostgreSQL
snapshot or delta reader. Keep that request in the managed PostgreSQL host.
SQL dispatch, PAX and the existing ProximaDB object-store scan remain
unchanged. No deployment setting redirects existing queries to this package.

## Bind an input

1. At the trusted host, validate and recover the run request and committed
   record, pinned identity, effective principal and access generation.
   Prevalidate the expected Arrow schema, including names, nullability,
   order, types and field-ID metadata. An unfiltered empty input has no
   batch to compare. With a bound hint the reader checks the transport
   projection even if pruning eliminates every group.
   Supply an engine-owned work permit and restrict simultaneous scans.
2. Construct `AnvaiReaderScan::new(schema, outstanding_batches, retained_bytes,
   move |host| ...)`. Move the permit and enrolled values into the callback.
   Use `host.local` for a Linux immutable directory or `host.catalog` with a
   metered PublishedTable and scoped REST/S3 credentials. The reader checks
   authorization before and after every pull. Supply a real current-grant
   callback. Governed access requiring a row policy or mask must use a
   separately qualified route. The fixture callbacks only model direct grants.
3. Put the scan first in `proximadb_execution_contracts::Pipeline::new`.
   Pass an empty input stream. A blocking reader worker starts on the first
   demand, waits for each subsequent pull and never prefetches an output
   batch. Dropping the stream signals cooperative cancellation. The worker
   can remain alive until an in-flight operation observes cancellation. The
   producer's buffer reservations follow Arrow array clones. Release batches
   before pulling again with a one-slot limit.
4. Treat errors and cancellations as failed attempts. Discard uncommitted
   results even if earlier batches were valid. Commit results only after
   successful EOF and host-level arbitration. Create a fresh operator with
   a new authorization check for every retry. Each callback may open once,
   even when that attempt fails. A second open is rejected before checking
   grants or acquiring a provider. Schema mismatches and disconnected
   consumers return errors to the host. Zero-column projections are
   declined because their Arrow clones cannot carry the retention charge.

The two runnable host examples are [Linux directory](tests/published.rs)
and [metered catalog](tests/garage.rs). The adapter exposes the exact reader
dependency as `proximadb_anvai_reader::reader`.

## Bound scan predicates

See the [evidence and fallback design](PRUNING.md) for operator coverage,
qualification results and experimental strategies.

For an authorized physical scan with an exact filter, the host can call
`scan.with_scan_filter(predicate)` before installing the source. Use the
bound expression for that input in its transport order and retain exactly
that expression in the native plan. Only use a restriction valid at this
scan, before any limit, join or aggregate. The adapter has no authority
to move filters through those operators. It performs no SQL parsing.

The adapter admits a conjunction of at most 64 signed integer column
conditions against non-null literals of the same width. It handles ordered
comparisons and equality in either direction, inclusive BETWEEN, and
positive IN with 1 to 64 terms. It validates
ordinal, name, type, nullability and positive Iceberg field ID. Unsupported
expressions, including mixed types and OR, keep all coverage. Verify the
ordered projection during admission and again against the
pinned transport schema before opening any data task.
The reader can then skip impossible files and row groups on both catalog
and local runs. A packed optional Bloom probe can further narrow eligible
equality and IN scans. Delete membership, grant checks and the exact residual
stay mandatory even for zero matches. Treat any execution refusal as a
failed attempt on this route.

## Reproduce

Run inside this directory. The Linux fixture uses the pgdatalake checkout
resolved by Cargo and Python with pyarrow and avro. The native reader CI
workflow runs the controls and Linux fixture for adapter and contract changes. The catalog drill additionally needs
boto3, pyiceberg and the local SF1 Garage fixture. Supply its approved
test credentials through the parent process. Never put credentials into
the input record or the fixture JSON.

```bash
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --lib --test controls
python3 tests/fixture.py
python3 tests/garage.py "$SNAPSHOT_INVENTORY" "$GARAGE_LOOPBACK_PORT" ss_quantity
python3 tests/garage.py "$SNAPSHOT_INVENTORY" "$GARAGE_LOOPBACK_PORT" ss_ticket_number
```

The scripts run the environment-dependent Rust tests explicitly. The
local fixture compares projected rows to the producer vector over two
schema generations and deletes, checks revocation and retained allocations,
and exercises error handling after the final batch. The Garage drill serves
one metadata pointer from a loopback catalog stub, compares row count and
column sum with independent PyIceberg reads at the same snapshot, and
requires zero S3 calls on denial. This qualifies the native input path.
Full SQL lowering, service resource arbitration, commercial metering and
cross-request disk reuse require separate qualification.

### Paired Garage example

In each arm, use the same projection, pin and strict greater-than residual.
The comparator first reads all groups. The second arm supplies the same
restriction to the reader. The signed S3 meter counts attempts, including
metadata, separately from the loopback catalog. Each arm gets a new source
and meter. A separate full scan verifies the original population. The
negative grant control must issue zero S3 requests.

SF1 store_sales snapshot `675993968650022677` contained 2,880,404 rows
in 11 data files. Both arms matched PyIceberg for count and sum.

| Predicate | Matching rows | Sum | Whole GETs each | Range GETs before | Range GETs after |
| --- | ---: | ---: | ---: | ---: | ---: |
| ss_quantity > 90 | 275,801 | 26,337,516 | 11 | 46 | 46 |
| ss_ticket_number > 216000 | 287,862 | 65,636,295,658 | 11 | 68 | 14 |

Every file spanned quantities 1 through 100. Only two files could contain
the requested ticket numbers. The ticket drill expects this clustering.
Do not use its reduction assertion on arbitrarily rewritten SF1 data.
The paired comparison measures requests. It does not establish an elapsed
time, cost or hosted S3 performance guarantee.
