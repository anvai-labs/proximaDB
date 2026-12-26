# Native SQL qualification through PGWire

This local test host exercises the ProximaDB server with a published Iceberg
binding. One native execution produces one completion receipt, tied to the
normalized SQL digest and the captured output. The host runs on loopback with
a disposable catalog and an in-process test grant. Keep it on a trusted
development machine. It has no production identity service.

The [native delivery comparison](DELIVERY.md) exercises PGWire and the optional
loopback Flight reader separately from the corpus.

The fixed workload is derived from TPC-DS and TPC-H. Its results cannot be
compared with published TPC-DS or TPC-H benchmark results.

| Suite | Inputs per scale | Value and order reference |
| --- | ---: | --- |
| `px99` | 99 | DuckDB 1.4.4 Arrow answers for the 99 TPC-DS templates |
| `pg103` | 103 | PostgreSQL 19 on the pgdatalake dialect, with two parts each for 14, 23, 24 and 39 |
| `h22` | 22 | Both DuckDB Arrow and PostgreSQL 19 on the 22 TPC-H templates |

The current shared-default reader has [complete native PGWire evidence](SHARED_DEFAULT.md)
for both scales, with the two SF10 reference timeouts reported separately.

The two DS suites express the same 99 templates in different SQL. There are
121 distinct templates and 224 input statements per scale. A suite position
such as `pg103.085` is an ordinal. Use `index.csv` from the corpus tool to map
it to its template. Each suite must be complete.

Use the original source checkout and matching binary when replaying a
saved run. The report labels the Reader using this checkout's corpus
pin. A binary digest alone cannot recover a historical Reader revision.

## What runs

1. The corpus tool checks locally supplied SQL against the
   [statement hashes](../../../../scripts/bench/sql_corpus.lock.json).
   Fixture preparation publishes immutable local Iceberg v2 snapshots from
   generated tables. DuckDB generates data and reference answers and checks
   result sets. It never executes the measured native statements.
2. Stock PostgreSQL provides column descriptions on empty tables and
   separate value references on populated tables. Describe maps generated
   `VARCHAR` to `TEXT`, as does the native test catalog. The value reference
   retains `VARCHAR`. Names and OIDs are checked independently of values.
3. The qualification host enrolls the bindings, including table UUID, snapshot,
   schema and metadata SHA-256. Planning and extended-protocol Describe run
   without submitting the workload for execution. Each statement is then
   submitted once by a separate `psql -X -w -q --csv` process. One host
   serves each suite family and scale. The native path uses DataFusion for
   SQL planning and Arrow expressions, ProximaDB for scheduling and executing
   operators, and the pinned AnvaiReader for published scans. A fallback
   earns no native credit.
4. The runner compares row multiplicity, values and ordering with ties.
   Integer and decimal reference fields use decimal arithmetic. A floating
   Arrow reference uses `1e-9` absolute and relative tolerance even for a
   native NUMERIC. The PostgreSQL comparison uses planned output types.
   The receipt, SQL, columns,
   binary, binding file, plans and original outputs are checked again by
   offline replay. These hashes detect drift within the local experiment.
   They do not authenticate an untrusted report.

## Prepare the workstation

Use a 64-bit Linux host, Python 3.12, the repository Rust toolchain, the
normal server build prerequisites, and a stock PostgreSQL 19 installation
with `initdb`, `postgres`, `pg_ctl`, `psql` and its libraries. Run as a
non-root user. Use a large disk for `target` and scratch. Leave room for
the source database, Parquet, the temporary PostgreSQL cluster, spill and
both Rust build graphs. The SF10 generator materializes one full table at
a time. The 12 GiB query reservation budget and two million result row cap
do not bound the RSS of the generator, allocator or test client.

Start at the ProximaDB root. Set `STOCK19` to the PostgreSQL installation
prefix. Set `PGDATALAKE` to a clean pgdatalake checkout at the reader
revision used for these SQL inputs. The qualification tools read that
revision from the adapter Cargo manifest. Both lockfiles must resolve it
with the embedded feature set. The separate SQL digest lock still guards
the contents of every statement. Use the corresponding source checkout
when replaying an older run.

```bash
set -eu -o pipefail
umask 077
repo=$PWD
qualification=$repo/integrations/anvai-reader/qualification/native-sql
run=$repo/target/native-qualification
mkdir -p "$run"
reader=$(PYTHONPATH="$repo/scripts/bench" python3.12 -c 'import sql_corpus; print(sql_corpus.READER)')
test "$(git -C "$PGDATALAKE" rev-parse HEAD)" = "$reader"
"$STOCK19/bin/postgres" --version
python3.12 -m venv "$run/venv"
py=$run/venv/bin/python
"$py" -m pip install -r "$qualification/requirements.txt"
"$py" -c 'import duckdb; duckdb.install_extension("tpch"); duckdb.install_extension("tpcds")'
"$py" "$repo/scripts/bench/sql_corpus.py" \
    --postgres "$PGDATALAKE/scripts/perf/tpcds/queries99" --output "$run/sql"

export CARGO_TARGET_DIR=$repo/target/native-qualification-build
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=24
export CARGO_PROFILE_RELEASE_OPT_LEVEL=2 CARGO_PROFILE_RELEASE_DEBUG=0
export CARGO_PROFILE_RELEASE_PANIC=unwind CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=6
export RUSTFLAGS="-C codegen-units=16"
cd "$qualification"
cargo build --locked --release
cargo test --locked --release
binary=$CARGO_TARGET_DIR/release/proximadb-native-qualify
sha256sum "$binary"
STOCK19="$STOCK19" "$py" -m unittest discover -s .
```

For a disconnected build preinstall the signed DuckDB extensions and
dependencies. The fixture requires the specified versions and disables
automatic extension installation.

## Create references and run SF1 before SF10

Use unique output paths. The harness refuses to overwrite an existing
execution or fixture. PostgreSQL runs in a private cluster on a local Unix
socket. The DS reference uses hash or merge joins where possible. H uses
indexes and allows nested loops. Exact settings are recorded in
[oracle.py](oracle.py). These references establish semantics. They are
unsuitable as a speed comparison.

```bash
prepare_scale() {
    family=$1
    scale=$2
    fixture=$run/$family
    "$py" prepare.py "$run/sql" "$fixture" "$family" "$scale"
    if [ "$scale" = 1 ]; then
        "$py" pg_schema.py "$STOCK19" "$fixture" "$fixture/stock.jsonl"
    fi
    "$py" oracle.py "$STOCK19" "$fixture" "$scale" "$run/pg-scratch"
}

verify_scale() {
    family=$1
    scale=$2
    fixture=$run/$family
    out=$fixture/native-sf$scale
    "$py" runner.py "$fixture" "$out" "$binary" "$STOCK19" "$scale" \
        "$fixture/stock.jsonl" --timeout 1800
    "$py" report.py "$fixture" "$out" "$binary" "$scale" "$out/replay.json"
}

prepare_scale tpcds 1
prepare_scale tpch 1
"$py" controls.py "$run/tpcds" "$run/controls" "$binary" "$STOCK19"
verify_scale tpcds 1
verify_scale tpch 1
```

The controls use the extended protocol to test parameter typing, binary
and text formats, NULL, numeric precision, errors and a live permission
change on an already prepared handle. A denied request must produce
SQLSTATE `42501` with no successful completion. The same handle must work
again after access is restored.

After both SF1 suites pass, run `prepare_scale tpcds 10` and
`prepare_scale tpch 10`, then `verify_scale tpcds 10` and
`verify_scale tpch 10`. Reuse prepared fixtures and reference results when
the executable changes. Give each new binary a separate output directory.
Never concatenate successful rows from multiple binaries.

## Inspect a published plan through PostgreSQL clients

On an opt-in server with a published host attached, use the same enrolled
caller and catalog as SELECT. In the isolated SF1 fixture, try these as
separate statements.

```sql
EXPLAIN SELECT s_store_sk FROM store WHERE s_store_sk < 5;
EXPLAIN ANALYZE SELECT s_store_sk FROM store WHERE s_store_sk < 5;
```

The outer result has one `QUERY PLAN` JSONB field. `compute_route` identifies
`Native(Published)`. In `plan` mode the server checks the binding and prepares
the query without opening an input stream. In `analyze` mode it consumes the
same prepared object once and returns an `actual` object with output rows,
elapsed microseconds through row conversion and the aggregate receipt.
Timing excludes planning and outbound delivery. The portal's row count
limits this one JSONB row. The inner read retains the host limits.
Describe reports the outer JSONB schema. The inner query determines
parameter types. A parameterized prepared inspection that changes
binding mode after a search path or catalog change fails with `0A000`.
Prepare it again under the intended path. Invalid `FORMAT` and `SERIALIZE`
values fail with `42601` before execution. The profile always uses JSONB.

`plan.version` is 1. `plan.nodes` is the physical tree in preorder with
zero-based IDs, parent IDs, operator families and advertised partitions.
Scans include a field count and `hint_offered`. A hint can still be
declined. A union can advertise multiple partitions while the scheduler
drains its children serially. `plan.shape_sha256` hashes the compact JSON
tuple of version and ordered nodes. Literals, SQL, table names and private
paths are excluded. Different queries can share it. Use it to compare
shapes only. It cannot identify a bound snapshot, grant or execution.
An inspection over 4,096 nodes fails before the first scan. Ordinary SELECT
does not generate this profile.

For a separate control outside the workload ledger, use the variables
defined above and a fresh output directory.

```sh
"$py" inspect_plans.py "$run/tpcds" "$run/plan-controls" "$binary" "$STOCK19"
"$py" inspect_plans.py "$run/tpcds" "$run/plan-controls-10" "$binary" "$STOCK19" --scale 10
```

This exercises simple psql, binary extended Describe and one-row Execute,
repeated inputs, digest recomputation, parenthesized unions, changed search
paths, integer bounds, mixed-binding refusals, malformed options, live grant
revocation and recovery. The customer probes compare a direct range, a
computed range and an out-of-range key. All three execute once per scale.
A reader grant is checked again on every attempt. Match each analyzed
receipt to its executed SQL digest. For the typed probe, verify the
substituted integer casts and the single new completion before testing
overflow. The overflow rejection must leave the receipt file unchanged.
The local `--plan` tool remains a separate developer preview and can contain
literals. Keep it private. See the
[plan evidence gates](../../../../docs/10-quality/td/TD-NPLAN-1-native-plan-evidence.adoc)
for durable attempts, per-node timings and policy evaluation.

## Recover native execution attempts

Run the following separate control with the same local SF1 bindings and
fresh output. It starts the loopback host twice. Each process gets a
new receipt stream and shares the same private attempt database.

```sh
"$py" attempts.py "$run/tpcds" "$run/attempt-controls" "$binary" "$STOCK19"
```

The host accepts `[--garage] [--attempts DB] PINS RECEIPTS PG REST GRPC FLIGHT`.
Supply a literal file path in a private operator-owned directory on a local
filesystem with reliable locking. URI names and memory databases are refused.
Do not let a SQL client choose the database. Its contents include private
timings and pseudonymous ownership. Do not publish the file. Keep this
option off for timed comparisons unless every cell measures the same IO.

One owner retains the SQLite writer lock. Each start precedes binding,
and the outcome follows conversion or failure. On restart, unresolved
starts receive one incomplete terminal. Recovery never emits a successful
receipt. Denied access remains denied even after a previous conversion.
The test matches successful receipt `attempt_id` fields to the private log,
checks that two rejected queries remain separate and verifies prior rows
survive restart. This single-principal fixture requires one owner across
both processes, including denied attempts. The journal itself can hold
different owners for different attempts. Each successful terminal and
its paired receipt must agree on the filter binding counts. The plain
EXPLAIN controls produce no execution entry.

For the inspection and restart controls, require at least as many input
rows as output rows even when all evidence agrees. Scans, filters and
projections cannot expand rows here. For UNION ALL, sum the inputs across
both scans. Keep this check local to these fixtures. A join can multiply
rows and an aggregate can produce a row with no inputs.
The database is append-only at the application layer. Retention and
rotation are manual while the host is stopped. A write failure fails the
request. Inspect failed and incomplete attempts before retrying.
These controls establish neither client delivery nor billable usage.

### Interrupt the journal writer

On Unix, run the following from this directory. The ordinary qualification
host test job already includes this test. It needs no catalog or SF1 data.

```sh
cargo test --locked process_loss_fences_the_terminal
```

A child process holds the real journal and two private attempts. While
it is idle between transactions, the parent checks that a second owner
cannot take over. The parent sends SIGKILL at a synchronized point in
each run. Only the test build uses the SQLite commit hook.

| Kill point | SELECT | Other owner's ANALYZE |
|---|---|---|
| Inside the conversion commit hook | Incomplete on reopen | Incomplete on reopen |
| After commit returns, before collecting coverage | Original conversion retained | Incomplete on reopen |

The test inspects SQLite before adapter recovery, then checks two reopens,
late writes and a fresh attempt. The scan handle is a fixture. The test
does not run SQL, infer delivery, or establish remote worker recovery.
Use the SF1 restart control above for the PGWire and receipt checks.

## Distinguish a reference timeout from a native failure

`oracle.py` preserves every reference attempt and exits unsuccessfully
when a statement times out. Inspect the JSON for each failed statement
before continuing. The 1,800 second ceiling applies to each statement.
A native timeout stops the run so a late receipt cannot be misattributed.
Other failures, missing receipts, fallbacks, type differences and incorrect
answers remain separate.

Two expensive correlated PostgreSQL reference queries have an optional
independent calculation over the pinned Iceberg inputs. It verifies
integer cents and the strict threshold, including NULL groups and the
ordering of the state filters. It checks its input metadata and SQL hashes.
For the SF10 DS fixture use the following commands before native execution
if `pg103.001` or `pg103.085` exceeded the reference limit.

```bash
fixture=$run/tpcds
mkdir -p "$fixture/independent"
"$py" derive_fee.py "$fixture/sf10-bindings.json" "$fixture/independent/fee-sf10.csv"
"$py" derive_fee.py "$fixture/sf10-bindings.json" "$fixture/independent/catalog-sf10.csv" --catalog
```

An `independent_match` preserves the original PostgreSQL timeout. The strict
gate still exits unsuccessfully. Inspect `summary.json` and `live-checks.jsonl`.
Use `report.py` with a fresh destination to recheck the original files
without executing any workload statement. Keep all provenance files and
the original executable together with the fixture.

## Check exact decimals and alternate references

For each scale, `precision.py` selects every `px99` statement with a
NUMERIC result compared against a floating Arrow field. It loads the
pinned snapshots into stock PostgreSQL and runs each selected statement
once there. It compares the saved native output with that answer, including
the complete row, order and duplicates. It checks decimals by value. The
extended protocol controls separately require the exact text and binary
representation, including the scale.

`alternate.py` applies only when the SF10 PostgreSQL attempts on both
returns queries timed out and the two independent derivations matched.
It runs the byte-identical SQL once in DuckDB on those snapshots and
requires exact equality of the labels and ordered, unrounded cell strings,
including NULLs. No alternate answer changes a strict gate or serves as
evidence of a ProximaDB execution. The offline alternate verifier does not
resubmit statements. A targeted rerun creates separate live evidence without
changing the original corpus or timeout status. The input digests and the attempted
engine remain separate in both supplemental files.

```bash
fixture=$run/tpcds
for scale in 1 10; do
    "$py" precision.py "$fixture" "$fixture/native-sf$scale" "$binary" \
        "$fixture/pg-num-sf$scale" "$run/precision-sf$scale.json" "$scale" \
        --capture "$STOCK19" --scratch "$run/pg-scratch"
done
"$py" alternate.py "$fixture" "$fixture/native-sf10" "$binary" \
    "$fixture/alternate-sf10" "$run/alternate.json" --capture
```

Capture once per immutable fixture. For another binary, pass its native
output directory, binary and a fresh JSON destination. Keep the saved
reference directory and omit the capture and scratch options. The exact
decimal capture records a digest for every answer CSV and its PostgreSQL
status file. Keep the original capture digest separately. Replay
verifies the receipt and input digests without submitting SQL to either
server. Keep supplemental reports beside the matching ledger.

### Bind independent answers

A fresh fixture needs independent answers bound to its own snapshot IDs
before either the corpus or the targeted rerun can record `independent_match`.
Run `derive_fee.py` once per fixture. Both paths below require it; without
the bound answers the verifier rejects the result after the queries have
already run.

Run the two `derive_fee.py` commands from the earlier block if the answers
are not already bound. They open their outputs exclusively, so skip them for
a fixture that already carries the answers.

For the pre-run path, follow the main SF10 procedure above. The runner then
compares the two statements against the bound answers and records
`independent_match`.

```bash
# Post-run: create separate live evidence for only the two timeout queries.
"$py" alternate_returns.py "$fixture" "$fixture/native-returns" \
    "$binary" "$STOCK19" "$fixture/alternate-returns" \
    "$run/alternate-returns.json" --timeout 1800
```

The workload driver obtains each type OID in an independent Describe. Simple-query
`psql --csv` records labels and values, without the raw RowDescription
OIDs. The extended-protocol controls verify both Describe and Execute OIDs
on their own SQL statements.

## Export a portable ledger

Record the full Git revision at build time and keep the binary immutable.
After both scales finish, verify all four runs again and write a small
redacted inventory. This command takes no server connection. Use the
actual source revision of the tested executable.

```bash
"$py" ledger.py "$run/tpcds" "$run/tpch" "$binary" "$run/ledger" \
    --revision "$SOURCE_REVISION"
```

The CSV keeps all 448 attempts, including failures. The JSON contains
per-run digests and counts, plus a SHA-256 fingerprint of sorted relative
file names and file digests under the fresh publication roots. The
fingerprint covers the actual local fixture bytes at export. It cannot
replace a provider version or an authenticated snapshot during a read.
Recreating the fixture can generate fresh UUIDs. Compare content hashes
only between runs over the same publication. The export may succeed with
incomplete comparisons. Check the four `strict` flags separately.

Each live block includes `arrow_comparisons`. The one-based output
positions in `numeric_with_float_reference` identify native NUMERIC
fields compared to approximate Arrow answers. Repeated field names are
safe because positions are taken from the corresponding wire description.
`numeric_without_postgres_match` counts those positions with no successful
second PostgreSQL check. `unclassified` lists missing descriptions or
missing references. A strict match establishes agreement under the
reference comparison policy. It cannot establish exact decimal equality
against a floating-point oracle.

## Interpret the counters

`seconds` measures client wall time including connection, transfer and CSV
formatting. `peak_reserved` records the largest tracked query reservation.
`delivered_arrow_bytes` counts materialized scan output before downstream
operators. `hinted_scans` counts scan opens supplied with a safe predicate.
The live run format is 4. Each offered stream contributes once to
`filter_bindings`. The reader reports `bound` when it translated the
entire offered restriction, or `declined` when it retained full coverage
after a binding failure. Sources without that evidence contribute
`unreported`. The sum must equal `hinted_scans`. An unfiltered scan
contributes zero to all three. The original SQL filter still runs.
Earlier sealed runs remain replayable. Missing measurements stay blank in
the exported CSV.
None of these counters measures bytes transferred by an object store or proves
physical pruning. This local host opens files under the enrolled directory.
Use the [catalog integration](../../tests/garage.rs) for object request
accounting and cache experiments. Qualify cold starts, cache state, tenant
isolation and remote request cost separately.

## Verify physical scan coverage

Use the prepared local TPC-DS customer tables and a fresh output directory
per scale. The control runs seven distinct positions through psql, including
one intentional repeat of the range after a short read. It never appends to
the workload ledger.

```bash
"$py" scan_proof.py "$run/tpcds" "$run/scan-proof-1" "$binary" "$STOCK19" 1 &&
"$py" scan_proof.py "$run/tpcds" "$run/scan-proof-10" "$binary" "$STOCK19" 10
```

The local host's `--scan-coverage DB` option requires exclusive use of a
private journal. By default it records up to two simultaneous attempts
with up to two openings each. The [waiter control](#observe-three-simultaneous-waiters)
records up to four attempts with one opening each. Both modes share four
stream permits, eight outstanding batches and a 64 MiB retained Arrow
limit. The journal rolls back excess starts before commit.
A blocking worker can wait up to five seconds while all
stream permits are in use. This is a snapshot check. Another worker
may take the last permit before the reader opens. The reader enforces
capacity atomically and can refuse that open without retry. Each attempt releases its
temporary state on failure, cancellation or after the receipt callback.
A lost terminal remains incomplete in the journal. Restart with a fresh
receipt file and retain the original journal for recovery checks.
Keep raw receipts and the database private.

`scan_coverage` appears only on this private receipt beside the attempt ID.
Each array slot corresponds to one opening in order. A null slot means
the consumer did not reach authorized EOF. A completed scan can have a
null filter when file selection counts are unavailable. A completed miss
carries zero selected files and zero examined groups. The verifier checks
the exact typed counts against the prepared fixture layout, the SQL digest,
native route, result multiset, journal owner, attempt pair and conversion.
The summary excludes labels from the input data and all attempt IDs.
A different physical layout needs a new expectation. Keep page counts,
provider requests, transport delivery and workload timing separate.

## Garage qualification

Keep this experiment separate from the full local workload. It reuses
only the published `store_sales` files. The native host requires an
explicit `--garage` argument and a loopback endpoint. The driver reads
the pinned local ticket column independently with PyIceberg. It checks
the ordered digest against the publication, then checks aggregate answers
through `psql` on two Iceberg snapshots. The snapshots change manifest
packing and retain the same data files. The driver freezes the fixture
before starting any host. Each host verifies its SHA-256 and opens only
the requested snapshot and manifest-list digest. The private fixture
records the endpoint and a strong tag for every unique live data URI.
`garage_publish.py` uses the locked reader's Iceberg publisher with a
create-only PUT callback. It takes each tag from that single-part PUT
response. No later HEAD, SQL client or cache entry supplies a tag. Keep
the frozen publication private. Its local SHA-256 detects changes during
this run. Hosted enrollment still requires independent authentication.

The driver and loopback host limit the encoded fixture to 64 KiB before
parsing. Both reject duplicate URIs and more than 256 data entries. The
driver checks the original before making a negative control and bounds
subsequent reads for digest checks. The host sets the required policy on
each new scan with a 32 KiB limit for
owned evidence strings. These bounds cover the measured SF10 fixture
(123 files and 14,079 encoded bytes). They apply to this fixed test
publication. They are separate from the inventory, range and Arrow budgets.
Larger deployments must budget their own publications and concurrency.

Start from the shell used above after preparing both DS scales. Use the
[reader publisher](https://github.com/anvai-labs/pgdatalake/tree/345f0db7b942d9243a17c36d2a2292e6349df359/scripts/perf/published_inventory)
at the locked revision. It requires Docker and a bridge outside
`192.168.1.0/24`. Use a private directory and keep the credentials, raw
host logs and server inputs local. Run inside a subshell so the disposable
node gets cleaned up after either success or failure.

```bash
(
    set -euo pipefail
    umask 077
    tools=$PGDATALAKE/scripts/perf/published_inventory
    trial=$run/garage-sql
    mkdir "$trial"
    python3.12 -m venv "$trial/publisher-venv"
    publisher_py=$trial/publisher-venv/bin/python
    "$publisher_py" -m pip install -r "$tools/requirements.txt"
    cd "$tools"
    docker pull "$("$publisher_py" -c 'from garage_fixture import IMAGE; print(IMAGE)')"
    "$publisher_py" garage_fixture.py start "$trial/garage"
    trap '"$publisher_py" "$tools/garage_fixture.py" stop "$trial/garage"' EXIT
    for sf in 1 10; do
        metadata=$("$py" - "$run/tpcds/sf$sf-bindings.json" <<'PY'
import json, sys
from urllib.parse import unquote, urlsplit
with open(sys.argv[1]) as stream:
    pin = json.load(stream)["store_sales"]
uri = urlsplit(pin["metadata_uri"])
assert uri.scheme == "file" and not uri.netloc
print(unquote(uri.path))
PY
        )
        PYTHONPATH="$tools${PYTHONPATH:+:$PYTHONPATH}" \
            "$publisher_py" "$qualification/garage_publish.py" "$metadata" \
            "$trial/layout-${sf}a" "$trial/garage/client.json" "$sf"
        "$py" "$qualification/garage_pg.py" "$run/tpcds" "$trial" \
            "$binary" "$STOCK19" "$trial/measure-$sf" "$sf"
    done
)
```

Each scale first runs a separate negative control. Supply incorrect tags
on a new packed-snapshot host with both caches absent. Require successful
metadata admission followed by one refused range (4xx), no successful
data reads, no retry, no answer and no completion. This attempt has its
own files under `mismatch/` and is excluded from timed comparisons.

Each scale then has eight measurement hosts. Cross fragmented and packed layouts
with a 32 MiB inventory owner on or off and a 256 MiB in-memory range
owner on or off. Use four concurrent manifest validations and a 2 KiB
prefix probe where eligible. Each host measures one cold aggregate, one
different full scan, a range, a two-scan self-join and a membership query
after restoring the grant. A denied statement must return `42501` without
a scan meter or completion. Each admitted scan must check its live grant,
resolve metadata once and own an independent signed-request meter.

The fixture has no deletes. Admission here must read the pointer, the
manifest list and every child before any data pull. A cold inventory uses
whole child GETs. A hit validates each child with a range GET. Compare
these separately with data GETs. A warm full scan with the range owner
must validate each file once. The selected tickets fit in one file in
this layout. The driver rejects a changed layout that violates these
assumptions. Keep the exact SQL residual in the native plan.

`identity.json` and `summary.jsonl` contain the measurement inputs
and per-statement receipts. Require 40 native answers and 48 scan meters
per scale. The `--smoke` option stops after one arm. These single observations
measure request behavior in a disposable node. The resolver is local,
the client measures end-to-end time, and only the separate reader trial
measures transferred payload bytes. Do not convert the timings into cloud
latency or billing claims.

### Compare cold manifest windows on Garage

After publishing each scale in the loop above, run this command with a
fresh output directory while the same Garage instance is available.

```sh
"$py" "$qualification/garage_pg.py" "$run/tpcds" "$trial" \
    "$binary" "$STOCK19" "$trial/windows-$sf" "$sf" \
    --scan-coverage --compare-cold-window
```

Use every published layout, with 13, 4 and 1 manifests at SF1 and
123, 31, 8, 2 and 1 at SF10. The host always enables both caches.
For each layout run four fresh processes in serial, window, window,
serial order. Only the reader's cold manifest setting changes. A shared
window permits up to four whole child reads and 1 MiB of declared
payload per inventory owner. The reader falls back to serial demand
when fewer than two fit. Warm validation has its own limit of four.
The optional meter field `cold_manifest_window` records the configured
limits. It cannot tell how many requests overlapped.

Require all five answers, six scan meters and one denied bind per host.
Check the journal and compare each repetition with the first for the
same snapshot, CSV digests, native receipts, scan coverage and metadata
and data request counts. The validator mismatch control runs once per
scale. Smoke mode cannot establish this comparison.

Only a complete pass writes `cold-windows.json`. Compare `cold_open_us`
for the first stream separately from `cold_seconds` for the first SQL
statement. The `gets` total covers the five successful statements.
Cold refers to a fresh reader process. Garage and OS caches can remain
warm. Two observations per setting are a regression check. A default
policy still needs repeated measurements under contention.

### Match each Garage meter to its SQL attempt

For a separate serial experiment, append `--scan-coverage` to the
original `measure-$sf` command in the [Garage qualification loop](#garage-qualification).
Keep all raw files private. The caller
supplies the same two isolated Python environments. This mode enables
the local journal and reader budget described under
[physical scan coverage](#verify-physical-scan-coverage). Journal writes
are inside client elapsed time. Keep these observations in a separate
directory from timing runs. The wrong-validator control runs on its
own host without instrumentation.

Each successful meter carries the attempt UUID and a positive run number.
The matching private receipt has one `{run, eof}` entry per source.
Match by both identifiers within each host. The two sides of the
self-join can report meters in either order. Require both to consume
authorized EOF. The full scans require 49 examined groups at SF1 and 490
at SF10. Each filtered opening selects one file and prunes three of four
groups. The statement must report 65,536 candidates for a single scan
or 131,072 in total for the self-join. That total cannot establish
per-side cardinality. These are fixture expectations. Change the layout only in a separate experiment.

After shutdown, reconcile five native receipts and six meters with the
private journal. The additional denied bind must have its own failed
terminal and no receipt or requests. Recheck the files for late changes
before including that arm in the summary. A null EOF, mismatched identity,
extra meter, inconsistent journal or range policy violation fails the
control. Cold and uncached GET totals are measurements within the bounds
in `validate_data`. They can vary with page layout. The resulting
counts are observations from a loopback S3 fixture. Page counts, bytes
transferred and billable provider charges need separate measurements.

## Check overlapping identical SELECTs

After each Garage publication above and before stopping Garage, run the
following from the same environment. Use SF1 first, then SF10. Supply
a new output directory for each arm.

```bash
"$py" "$qualification/concurrent_proof.py" "$run/tpcds" "$trial" \
    "$binary" "$STOCK19" "$sf" "$trial/overlap-$sf"
```

Two independent psql clients submit the same aggregate against the same
snapshot and principal with inventory and range reuse enabled. Check each
CSV against the Parquet reference. After shutdown require two starts
before either terminal, both native conversions, two full scans and
separate grant checks, resolutions and successful request meters. Failure
to overlap fails this control. The ordinal in the private coverage array
is the opening index within an attempt. The positive run number belongs
to the host. Neither is a client ID. The query digest is identical and
cannot disambiguate executions. The control matches evidence by attempt
and run without claiming which client owns which UUID.

Read `verified.json` only after a successful exit. GET counts are totals
across both scans. Shared inventory counters may advance during either
scan. Do not interpret these as per-attempt cache hits, charges, physical
parallelism, inter-tenant isolation or fair scheduling.

## Check two local principals

Use the same publication and binary as the overlap control. Start a new
host for each scale. Run SF1 first and stop on any failed check.

```bash
"$py" "$qualification/concurrent_proof.py" "$run/tpcds" "$trial" \
    "$binary" "$STOCK19" "$sf" "$trial/principals-$sf" --paired
```

`--garage-pair`, `--garage-waiters` and `--garage-pressure` enroll a second subject and
require `--scan-coverage DB`. On this disposable loopback host the two
startup names are trust assertions in the same default tenant. They do
not establish authentication.
The reader shares immutable inputs and cache handles. Each binding checks
its own live grant at bind, scan and each reader callback. A private slot
in each meter identifies the bound source. Join it to the journal by
attempt UUID and verify both event owners against the corresponding v1
scope digest. In the paired trial either subject can start or finish first.

Prime the fragmented layout with one full aggregate from `postgres`.
Require cold manifest and data reads. Next run that aggregate concurrently
under `postgres` and `reader_peer`. Both must hit the inventory and perform
only the expected validation requests. Require identical grant counts across full scans. For the pinned 1,024-row
Parquet batch size, check at least seven admission checks plus two for
every batch and two for EOF. File boundaries can add batches. A count
alone cannot prove the timing of a callback. The peer has had no prior read,
so its first warm scan is the control for shared physical reuse.

After both concurrent conversions, open another peer connection and send the host
`peer-off` on stdin. Execute the identical SQL there and require SQLSTATE
`42501`, a denied binding terminal and no new scan meter or result receipt.
The original principal then repeats the full aggregate. Require the same
answer, a fresh resolution, live grants, a warm inventory hit and exactly
one data validation range per file. This is revocation between statements.
Cancellation during a miss, hosted identity and fairness are separate tests.

In paired mode `verified.json` counts requests for four successful reads.
Timings list the primer, the two concurrent clients in submission order
and the survivor.
Keep raw meters and journal owner digests private.

## Interrupt an active range miss

Use the same synthetic SF1 and SF10 input pins and qualification binary
as the Garage controls. Put the pinned pgdatalake publisher on the search
path and install its boto3 dependency in the qualification environment.
Only the Iceberg layout generator runs from that module. The range fixture
serves the published files on loopback without contacting cloud storage.

```bash
"$py" -m pip install boto3==1.41.5
tools=$PGDATALAKE/scripts/perf/published_inventory
for sf in 1 10; do
    for mode in revoke cancel; do
        PYTHONPATH="$tools" "$py" "$qualification/active_miss.py" \
            "$run/tpcds" "$run/active-$mode-$sf" "$binary" "$STOCK19" "$sf" "$mode"
    done
done
```

Use PyArrow to locate the first row group's `ss_ticket_number` chunk.
The fixture sends headers and half the body for the first GET contained
in that chunk. It passes the Parquet trailer and footer through intact.
Once bytes are in flight, revoke the second
subject through the paired host or send that session a PostgreSQL
CancelRequest. Require an execution cancellation and SQLSTATE `57014`
before the fixture closes the incomplete response. A fresh statement
denied at binding instead returns `42501` in the preceding control.

A response header can count as a successful GET even with an incomplete
body. Keep the failed attempt's physical requests, require no result
receipt, and wait for the failed read to flush its meter before starting
the primary.
The meter does not certify thread exit or the release of all reservations.
The first independent full scan must request the exact interrupted range
again and match the pinned Parquet aggregate. The next scan must validate
its grant, inventory and files and reuse the completed data. Require all
requests to reconcile to the three private meters. The synthetic origin
controls interruption timing only. Run the separate Garage control for
real signed storage access. Neither control measures hosted performance,
authentication, or fairness under load.

## Compare two cold range readers

Use the [interruption setup](#interrupt-an-active-range-miss) above, including
the pinned publisher, stock PostgreSQL 19 client and both store sales inputs.

```bash
for sf in 1 10; do
    PYTHONPATH="$tools" "$py" "$qualification/shared_miss.py" \
        "$run/tpcds" "$run/shared-$sf" "$binary" "$STOCK19" "$sf"
done
```

This control starts two fresh hosts in sequence against one frozen loopback
publication. Each uses prefix validation, a 32 MiB inventory and a 256 MiB
memory range cache with no disk tier. The first uses ordinary cache probes.
Only the second sets `coalesce: true` in the private Garage input. The host
rejects that setting without both caches, both local grants and scan coverage.
Omit the field to restore the ordinary reader on the next host start.

1. The `reader_peer` query opens cold. After reading the trailer and footer,
   hold half the first 8 KiB ticket column response.
2. Start the same SELECT as `postgres`. Observe a second complete set of
   metadata requests and the conditional 2 KiB prefix for that file. Leave
   the first transfer open for another 100 ms in both arms, then finish it.
3. Require a second GET of the held range during that interval in the probe
   arm and only one GET overall in the sharing arm. Reject overlapping
   transfers even when widened or split. A scheduling delay or
   a bounded fallback that defeats this contrast fails the experiment.
   Keep the trace for diagnosis. Do not discard an unsuccessful trial.
4. Check both CSV answers against the independent Parquet aggregate.
   Reconcile journal owners, live grant checks, resolution, native receipts,
   run IDs, full EOF coverage and both request meters after each host exits.

`verified.json` lists GETs in launch order. Each arm's private
`requests.json` separates the first client's requests, the follower's
requests while the first is blocked, and traffic after release. Keep all
raw artifacts local. On failure inspect the incomplete phases, unassigned
requests and expiry flag. Only the final `verified.json` certifies both arms.
The paired total must reconcile to the origin.
Requests after release can interleave, so use the meters for per-opening
totals. Use the [opening meter](#interpret-range-waits-by-opening) to
distinguish a wait from a later cache hit. The GET contrast establishes
neither a latency percentile nor a reduction in billed requests. These
local identities share a tenant.

## Interrupt a shared producer

Use the [active range setup](#interrupt-an-active-range-miss). Keep the
[successful pair](#compare-two-cold-range-readers) and serial interruption
as separate controls. The optional `--overlap` flag uses two local subjects
in the same tenant and enables the qualification host's shared range cache.

```bash
for sf in 1 10; do
    for timing in probe retry; do
        for mode in revoke cancel; do
            PYTHONPATH="$tools" "$py" "$qualification/active_miss.py" \
                "$run/tpcds" "$run/loss-$timing-$mode-$sf" "$binary" \
                "$STOCK19" "$sf" "$mode" --overlap "$timing"
        done
    done
done
```

Hold half of the first 8 KiB ticket range for `reader_peer`. Start the
same query as `postgres` and wait for the origin to accept the second
client's independent conditional file probe. Take a sample immediately
before initiating cancellation or revocation.

| Timing | Expected traffic at the sample |
| --- | --- |
| `probe` | No second GET of the held bytes after a 30 ms observation window following the probe |
| `retry` | A second GET for the exact range has arrived while the first is incomplete |

The sample precedes the cancellation signal. In the first case the retry
can start while cancellation is in progress. Check waiter registration
separately in the [opening meter](#interpret-range-waits-by-opening). A
missed observation window fails the trial.

Keep the two responses independent. Require SQLSTATE `57014` with no
successful receipt for the producer before closing its incomplete response.
Release the retry only after the failed meter is visible. Require the
surviving query and its warm repeat to match the independent aggregate,
including separate live grants, inventory validation, request meters and
native EOF receipts. Require survivor requests for every published data file.
The origin must write the complete body of exactly one retry of the held
range. Reject widened or split transfers overlapping those bytes. A successful
write alone cannot prove that the client consumed the data.

The overlap trace has four phases in `arm/requests.json`. They cover the
producer alone, traffic up to the sample, the rest of the survivor's scan
and the warm repeat. Meter totals in `verified.json` follow the three
attempts in launch order. A failed control keeps partial trace evidence
when available. These measurements do not establish fairness, authenticated
cross-tenant access, resource reclamation or hosted performance.

## Interpret range waits by opening

Only the private sharing arm emits `range_waits` in each meter row. Use the
same attempt ID, run and grant slot as for the S3 counters. The host creates
one [reader wait meter](https://github.com/anvai-labs/pgdatalake/pull/373)
after checking the grant for an opening. Tasks in that opening share its
view of the cache. The producer, survivor and warm repeat each get a fresh
meter. Neither the payload cache nor the reservation table is copied.

The origin trace alone cannot distinguish a wait from a later hit. Require
the second opening of a healthy shared pair to record a successful cache
recheck after at least one admitted wait. This applies to the whole scan.
Other files can race after release. Do not assign that count to a particular
GET or calculate saved bytes from it. For each completed opening, exclude
metadata reads and the first validation GET per file. Every missed recheck
needs one of the remaining GETs. A timeout can still lead to a hit.

For the interruption control only one miss can be contested. Reject activity
on the producer and warm repeat. Check the survivor against this table.

| Boundary | Reader counters | Independent evidence |
| --- | --- | --- |
| Probe | One join, one notification and one recheck miss | Producer cancelled and exact retry body written |
| Retry after a wait | One join, one timeout and one recheck miss | Retry reached the origin while the producer was blocked |
| Retry after expiry | One expired reservation, zero joins and zero rechecks | Late caller made an independent request |

In all these runs require zero pending, abandoned and capacity-limited
observations at completion. Each admitted waiter must retire and recheck.
A missed window, including a timeout at the probe boundary, fails the
contrast. Preserve the trace even when the SQL answers match. Other workloads
can legitimately stop between notification and recheck. A timeout can also
race with a successful fill. Use the reader's own outcome and separate
request meter instead of inferring one from the other.

`elapsed_us` sums retired wait intervals. Concurrent intervals overlap and
short waits can round to zero. Keep this private diagnostic separate from
query latency, grant accounting and physical GET charges.

## Observe three simultaneous waiters

Use the [active range setup](#interrupt-an-active-range-miss). Run the
[paired control](#compare-two-cold-range-readers) separately. Give every
trial a fresh output directory.

```bash
for sf in 1 10; do
    PYTHONPATH="$tools" "$py" "$qualification/wait_group.py" \
        "$run/tpcds" "$run/group-$sf" "$binary" "$STOCK19" "$sf"
done
```

The private `--garage-waiters` host requires scan coverage, an attempt
journal, two local grant slots, both caches and coalescing. It admits four
recorded attempts instead of the usual two. The shared admission budget
stays at four streams, eight batches and 64 MiB. Each client opens one
scan. The host tests verify rollback of a fifth start and
admit a fresh start after one attempt retires. Other modes keep the
two-attempt control.

1. Start one `reader_peer` query. Pause its first footer response after
   the trailer. Launch three `postgres` clients and hold the responses to
   their three independent prefix probes. Complete the footer. Hold half
   of the producer's first 8 KiB ticket column response, then finish the
   three probes. This stages the metadata work outside the reservation
   interval. It does not measure uncoordinated client arrivals.
2. Send `observe` to the host over its private stdin. Under a stable
   set of active attempts, read all three follower meters twice. Each
   must report exactly one cumulative join and one pending subscription
   on both passes. The join count cannot decrease. A retired subscriber
   would need a second join to be pending again. The three intervals
   therefore overlap between passes.
3. Release as soon as the host reports the three run and attempt IDs.
   The controller releases on failure too. The five-second observation
   limit leaves the reader's 250 ms deadline unchanged. A late sample
   fails this test. Keep the origin trace even on a failed contrast.
4. Require three independent metadata reads per object and three prefix
   probes while the footer is held. Allow only the producer column
   request until release. Reject any further transfer overlapping the
   held bytes. At each registered file length, count exactly four
   initial checks across the clients. Each is a final eight-byte trailer
   or a conditional 2 KiB prefix. At least one must fetch the trailer.
   Require every admitted wait to retire by notification and hit on
   recheck. This stricter control fails on timeout or independent fallback.
5. Reconcile the four overlapping journal starts, live IDs, grant checks,
   physical meters, native receipts, EOF and CSV results against Parquet.
   Use `shared/waiting.json`, `shared/file_sizes.json`,
   `shared/requests.json` and `verified.json`
   with the per-attempt records. Never infer simultaneous admission from
   the completed scans alone.

The first column is the only contested interval at observation in this
fixture. The reader meter does not export object keys. This test does
not measure general scheduler fairness, a billing rate or isolation
between authenticated tenants.

## Interrupt a producer with three waiters

Use the [four-client setup](#observe-three-simultaneous-waiters). Keep the
healthy run as a separate control. The optional mode selects the same
live PGWire intervention as the [single survivor](#interrupt-a-shared-producer).

```bash
for sf in 1 10; do
    for mode in revoke cancel; do
        PYTHONPATH="$tools" "$py" "$qualification/wait_group.py" \
            "$run/tpcds" "$run/loss-$mode-$sf" "$binary" "$STOCK19" "$sf" \
            --mode "$mode"
    done
done
```

The producer uses a libpq connection so the controller can revoke its
local grant or cancel the query. Each survivor and the warm repeat use
stock psql. Stage the three independent file probes and observe all three
pending subscriptions exactly as in the healthy trial. Keep the original
response incomplete. Require SQLSTATE `57014`, a failed producer meter and
an execution cancellation in the journal. The producer must have no
successful conversion. Its partial transfer remains a physical request.

The pinned reader wakes subscribers when the producer retires. Each
subscriber rechecks the validated cache. Hold every retry until all three
have arrived and the producer failure is visible. This deliberately prevents
one retry from filling the cache before another subscriber rechecks.
Each follower must record one miss after notification. Require every
other admitted wait to hit on recheck, with no timeout or bypass.

The seven chronological phases in `shared/requests.json` are the cold
metadata and footer, three sets of metadata and prefix probes, the held
column, an empty observation window, three exact retries, remaining
survivor traffic and the fresh warm scan. Reject partial or widened retries.
Check the three complete retry body writes against `retry_writes` in
`verified.json`. The first file has four independent initial validations.
Only the three survivors validate later files before the warm scan.
Charge each successful attempt its own provider total. The interleaved
origin log alone cannot assign a retry to a client.

Launch the fifth query after all three survivors finish. Require another
grant sequence, distinct attempt and full scan. The warm scan must check
the same metadata ranges and one 2 KiB prefix per file without another
column read. Compare all four surviving CSV outputs with Parquet. This
test measures forced contention in one tenant. It does not estimate the
prevalence of duplicate retries or prove fairness under pressure.

## Compare selective reads across manifest layouts

Use the same pinned publisher, Python environment, fresh SF1 and SF10
store sales fixtures and PostgreSQL 19 client as the active range controls.
The loopback origin uses the published Iceberg objects. It answers each
conditional GET immediately. Keep both the frozen fixture and raw evidence
private.

```bash
tools=$PGDATALAKE/scripts/perf/published_inventory
for sf in 1 10; do
    PYTHONPATH="$tools" "$py" "$qualification/manifest_sweep.py" \
        "$run/tpcds" "$run/layout-$sf" "$binary" "$STOCK19" "$sf" || exit 1
done
```

For each scale publish one table with distinct pinned manifest lists over
the same Parquet files. Start a fresh host for each snapshot with both
inventory and range caching enabled. Test widths of 1, 4 and 13 files per
manifest at SF1 and 1, 4, 16, 64 and 123 at SF10. Keep the reader and its
window policy fixed.

1. Run a cold `BETWEEN 10 AND 20` aggregate over `ss_ticket_number`.
   Require every child manifest, a Parquet trailer and footer, and exactly
   the first row group's ticket chunk with no gaps or overlaps.
2. Run the filtered self-join with two warm openings. Require a fresh
   resolution, admission count, one data probe and an EOF receipt per
   opening. The origin sees both sources together. Each successive
   data probe must follow another complete set of metadata validations.
   The trace cannot assign a particular child path to a join side.
3. Revoke access and require a denied bind with SQLSTATE `42501`. Check
   for zero new origin reads, meters or successful conversions. Restore
   access and run the warm `IN (1,20,90)` count.

For each admitted scan require native execution, a bound predicate, one
selected file and three pruned groups out of four. Check the statement
total of 65,536 candidate rows for a single scan or 131,072 for the join.
Check the exact SQL residual against an independent Arrow calculation.
Reconcile per-statement origin ranges with the published lengths, request
meters and journal. Compare answer hashes and Parquet request counts and
bytes across layouts. Only a complete scale produces `verified.json`.
The byte counts sum the object intervals served by the local origin.
They exclude HTTP overhead, decoding and memory consumption.

### Observed request counts on 2026-12-16

Local qualification against ProximaDB `1fac3d15e` with pgdatalake
`fd70b9dd0`, PostgreSQL 19 clients and the locked debug host. Totals
include the metadata requests for every opening. A self-join has two.

| Scale | Files per manifest | Child manifests | Cold BETWEEN GETs | Warm join GETs | Restored IN GETs |
|---|---:|---:|---:|---:|---:|
| SF1 | 1 | 13 | 21 | 32 | 16 |
| SF1 | 4 | 4 | 12 | 14 | 7 |
| SF1 | 13 | 1 | 9 | 8 | 4 |
| SF10 | 1 | 123 | 131 | 252 | 126 |
| SF10 | 4 | 31 | 39 | 68 | 34 |
| SF10 | 16 | 8 | 16 | 22 | 11 |
| SF10 | 64 | 2 | 10 | 10 | 5 |
| SF10 | 123 | 1 | 9 | 8 | 4 |

Each layout returned 145 matches and a sum of 2,198, a join count of
1,959 and a restored count of 40. At SF10 the cold Parquet read stayed
at six requests and 34,613 bytes. Packing 64 files per manifest reduced
cold metadata from 789,972 to 106,203 bytes. A single manifest used
100,549 bytes. These observations cover a fixed publication without
deletes. Measure rewrite cost and cache pressure before choosing a width.
They establish no cloud latency or billing rate.

## Verify single-stream admission through PGWire

Use the same pinned publisher, prepared Iceberg fixtures and PostgreSQL
19 tools as the selective manifest sweep. Give each scale a new output
directory. Keep attempt IDs, owner digests and storage configuration private.

```bash
tools=$PGDATALAKE/scripts/perf/published_inventory
for sf in 1 10; do
    PYTHONPATH="$tools" "$py" "$qualification/stream_pressure.py" \
        "$run/tpcds" "$run/pressure-$sf" "$binary" "$STOCK19" "$sf" || exit 1
done
```

The loopback-only `--garage-pressure` mode shares one AnvaiReader stream
permit between two local subjects. It requires `--scan-coverage DB` and
keeps two journal slots so the second attempt can reach the reader. The
normal eight-batch and 64 MiB retention ceilings stay in place. Only this
control bypasses the test host's prior-worker handoff wait. The reader
still checks grants and owns the admission decision.

For each pinned manifest list, use a fresh host and the same ticket-range
aggregate for all three attempts.

1. Start `reader_peer` through psql. Hold the first 8 KiB column response
   after sending half its bytes.
2. Submit the same query on a live `postgres` connection. Before releasing
   the response, require the failed attempt to own no receipt, metadata
   resolution or provider request. Check the private reader refusal,
   independent grant checks and one occupied stream. A generic wire
   error alone cannot establish admission pressure.
3. Release the response, require the peer's correct aggregate and retry
   on the same libpq connection. Require a fresh grant, snapshot resolution,
   inventory validation and one warm Parquet probe. Both successful
   openings must reach EOF and report zero retained batches, bytes and
   active streams after the reader returns.

These are observations at controlled pauses. They do not track peaks,
establish fairness or measure total server memory. The local names are
trust assertions within a single tenant. Other qualification profiles
and production limits stay unchanged.

## Decode batch experiments

For a direct host launch set `PROXIMADB_ANVAI_BATCH_ROWS=8192` in the
environment of `proximadb-native-qualify`. Both local and Garage source
enrollment validate the setting. An unset value selects 1,024. The allowed
range ends at 131,072. Invalid input fails enrollment. This setting is
specific to this qualification executable. The general server has no
corresponding SQL SET command.

The standard runner constructs a clean child environment. For a dedicated
experiment set `host.env["PROXIMADB_ANVAI_BATCH_ROWS"] = str(rows)` on the
GarageServer instance before entering `host.running()`. Use a fresh host
per setting, freeze a single fixture per scale, and check the SQL digest,
answer and native completion for every statement. Separate an initial scan
from subsequent scans in that process. Count physical batches in a separate
instrumented build. Receipt scan counts and object-store requests count
different operations. For the PostgreSQL control use the same published
snapshot and set `lakehouse.decode_batch_rows` before opening the FDW scan.

## Parquet read windows

Set `PROXIMADB_ANVAI_WINDOW_GROWTH` in the environment of
`proximadb-native-qualify` to override the embedded reader at enrollment.
The supported values are `off`, `on`, `auto`, `budgeted` and `bulk`. Omit the
variable to inherit the reader's choice. Unknown values, empty strings
and extra whitespace fail enrollment. This is a trusted host preference.
SQL clients cannot change it. The standard Python driver builds a clean
child environment from a whitelist that omits the variable, so one exported
in an operator shell is dropped and the host inherits `budgeted`. It reaches a
host only through `garage_pg.py --compare-read-windows`, which runs each
mode on a fresh Garage host and also fixes `PROXIMADB_ANVAI_BATCH_ROWS` at
8,192; through `concurrent_proof.py --budgeted`, which selects `budgeted`;
or through a direct launch of the host binary with the variable set, the
only route for a local scan.

See [qualification and results](READ_WINDOWS.md) for fresh process controls,
the corresponding PostgreSQL setting, and the scope of the byte counters.

### Qualification host inventory settings

In the private Garage host input, `inventory` still selects the arm.
Optional `inventory_ttl_ms` and `inventory_max_bytes` override the shared
I/O preferences. The host caps inventory payload at 32 MiB per owner.
Omission inherits the I/O lifetime of ten seconds. A zero value bypasses.
The fixed Garage comparison explicitly requests 60 seconds because it
checks warm hits across several statements and a revocation. This is a
qualification preference only. The reader still verifies each open.
The cold-window and coalescing comparisons require effective retention.
A host that expects a warm observation must finish within the selected
lifetime or record a miss. This does not change SQL clients or range policy.
