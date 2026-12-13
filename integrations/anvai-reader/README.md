# ProximaDB native Iceberg scan with the embedded Anvai reader

This optional Rust package attaches one already authorized, committed
Iceberg run to ProximaDB's native `ExecutionOperator` and `Pipeline`. It
pins pgdatalake-core at 585c9f2da563e0297a5069205125897e32eacc87. It builds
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
   order, types and field-ID metadata. Empty inputs have no batch to compare.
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
cargo test --locked --test controls
python3 tests/fixture.py
python3 tests/garage.py "$SNAPSHOT_INVENTORY" "$GARAGE_LOOPBACK_PORT"
```

The scripts run the environment-dependent Rust tests explicitly. The
local fixture compares projected rows to the producer vector over two
schema generations and deletes, checks revocation and retained allocations,
and exercises error handling after the final batch. The Garage drill serves
one metadata pointer from a loopback catalog stub, compares row count and
quantity sum with independent PyIceberg reads at the same snapshot, and
requires zero S3 calls on denial. This qualifies the native input path.
Full SQL lowering, service resource arbitration, commercial metering and
cross-request disk reuse require separate qualification.
