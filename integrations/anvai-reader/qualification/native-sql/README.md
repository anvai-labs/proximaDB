# Native SQL qualification through PGWire

This local test host exercises the ProximaDB server with a published Iceberg
binding. One native execution produces one completion receipt, tied to the
normalized SQL digest and the captured output. The host runs on loopback with
a disposable catalog and an in-process test grant. Keep it on a trusted
development machine. It has no production identity service.

The fixed workload is derived from TPC-DS and TPC-H. Its results cannot be
compared with published TPC-DS or TPC-H benchmark results.

| Suite | Inputs per scale | Value and order reference |
| --- | ---: | --- |
| `px99` | 99 | DuckDB 1.4.4 Arrow answers for the 99 TPC-DS templates |
| `pg103` | 103 | PostgreSQL 19 on the pgdatalake dialect, with two parts each for 14, 23, 24 and 39 |
| `h22` | 22 | Both DuckDB Arrow and PostgreSQL 19 on the 22 TPC-H templates |

The two DS suites express the same 99 templates in different SQL. There are
121 distinct templates and 224 input statements per scale. A suite position
such as `pg103.085` is an ordinal. Use `index.csv` from the corpus tool to map
it to its template. Each suite must be complete.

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
revision used for these SQL inputs.

```bash
set -eu -o pipefail
umask 077
repo=$PWD
qualification=$repo/integrations/anvai-reader/qualification/native-sql
run=$repo/target/native-qualification
mkdir -p "$run"
test "$(git -C "$PGDATALAKE" rev-parse HEAD)" = 3a4f80a17d2a3242c2bc0c8156b1c1cba935b84e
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
evidence of a ProximaDB execution. The input digests and the attempted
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
server. Keep supplemental reports beside the matching ledger. The workload
driver obtains each type OID in an independent Describe. Simple-query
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
Neither counter measures bytes transferred by an object store or proves
physical pruning. This local host opens files under the enrolled directory.
Use the [catalog integration](../../tests/garage.rs) for object request
accounting and cache experiments. Qualify cold starts, cache state, tenant
isolation and remote request cost separately.
