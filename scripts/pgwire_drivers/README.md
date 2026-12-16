# pgwire driver-compatibility probes

Real PostgreSQL drivers against the pgwire port, compared with PostgreSQL
14.25 answering the same statements. Nothing here runs in CI: the drivers come
from pip, Go modules and a Maven jar. The wire-level answers (the
ParameterDescription OIDs, Describe kinds and ParameterStatus values) are
ratcheted in Rust by `tests/pgwire_parameter_inference_e2e.rs`, which reads the
same PostgreSQL 14.25 fixture (`fixture_postgresql_14_25.json`) these scripts
recorded.

## Why

A driver that sends Parse with no parameter OIDs — asyncpg, pgx — encodes each
value by the OID the server reports in ParameterDescription. A server that
types every open parameter as `text` makes asyncpg refuse an integer argument
client-side (`DataError: invalid input for query argument $1: 1 (expected str,
got int)`) and pgx fail (`unable to encode 1 into text format for text (OID
25): cannot find encode plan`). psycopg2 (client-side interpolation),
psycopg 3 and JDBC (both declare an OID per parameter) never see the problem:
they are the controls that must keep working.

## Files

| File | What it is |
| --- | --- |
| `pgwire_probe.py` | The raw frontend protocol, standard library only. Records, per statement, the ParameterDescription OIDs, whether Describe answers NoData or a RowDescription, and the SQLSTATE of a refused Parse/Bind/Execute; the ParameterStatus values sent at startup; and the message sequence of no-result statements on both protocols. `--compare` diffs two documents. |
| `fixture_postgresql_14_25.json` | `pgwire_probe.py`'s document for PostgreSQL 14.25 (Homebrew `postgresql@14/14.25`), the oracle. |
| `matrix.tsv` | The case list every driver executes (`driver_matrix.py --write-matrix` regenerates it from `pgwire_probe.py`'s cases): name, kind, parameter types, SQL. |
| `driver_matrix.py` | Runs the matrix with asyncpg 0.31.0, psycopg2 2.9.12 or psycopg 3.3.10; `--compare` diffs outcome files. |
| `pgx/` | A Go module that runs the matrix with pgx v5.7.5 (`go run .`). |
| `jdbc/PgwireJdbcProbe.java` | Runs the matrix with pgjdbc 42.7.5. |
| `fixture_postgresql_14_25_drivers/*.tsv` | Each driver's outcomes on PostgreSQL 14.25, to compare against without a PostgreSQL install. |

## Run it

Two servers: PostgreSQL 14.25 (the oracle) on 55432 and a ProximaDB server
(`[api] pg_port`) on 55433, both with user `postgres`.

```bash
cd scripts/pgwire_drivers
python3 -m venv /tmp/pgwire_drivers_venv
/tmp/pgwire_drivers_venv/bin/pip install asyncpg==0.31.0 "psycopg[binary]==3.3.10" psycopg2-binary==2.9.12
curl -sSo /tmp/pgwire_jdbc/postgresql-42.7.5.jar https://repo.maven.apache.org/maven2/org/postgresql/postgresql/42.7.5/postgresql-42.7.5.jar
javac -d /tmp/pgwire_jdbc/classes jdbc/PgwireJdbcProbe.java

# 1. The wire: ParameterDescription OIDs, Describe kinds, ParameterStatus.
python3 -I pgwire_probe.py --port 55433 --json /tmp/prox.json
python3 -I pgwire_probe.py --compare fixture_postgresql_14_25.json /tmp/prox.json

# 2. The drivers, each against both servers.
for d in asyncpg psycopg2 psycopg3; do
  /tmp/pgwire_drivers_venv/bin/python driver_matrix.py --driver $d --run-id 424242 \
      --dsn postgresql://postgres@127.0.0.1:55433/postgres > /tmp/prox_$d.tsv
done
(cd pgx && go run . -dsn postgres://postgres@127.0.0.1:55433/postgres -run-id 1424242 > /tmp/prox_pgx.tsv)
java -cp /tmp/pgwire_jdbc/postgresql-42.7.5.jar:/tmp/pgwire_jdbc/classes PgwireJdbcProbe \
    jdbc:postgresql://127.0.0.1:55433/postgres?user=postgres matrix.tsv 424242 > /tmp/prox_jdbc.tsv

# 3. Compare with PostgreSQL 14.25 (run the same commands against port 55432 to
#    refresh the fixtures, or use the committed ones).
python3 driver_matrix.py --compare fixture_postgresql_14_25_drivers/asyncpg.tsv /tmp/prox_asyncpg.tsv
python3 driver_matrix.py --compare fixture_postgresql_14_25_drivers/pgx.tsv /tmp/prox_pgx.tsv
python3 driver_matrix.py --compare fixture_postgresql_14_25_drivers/jdbc.tsv /tmp/prox_jdbc.tsv
```

`pgwire_probe.py` needs no driver: `python3 -I pgwire_probe.py` works with the
system Python.

## What is compared

* `pgwire_probe.py --compare`: the ParameterDescription OIDs of every statement
  (195 inference cases: casts, operators, `IN`/`BETWEEN`/`CASE`, clauses,
  column comparisons, INSERT/UPDATE/DELETE), the Describe kind for every
  no-result and result statement on both protocols, the SQLSTATE of every
  refusal (PostgreSQL refuses `1 + $1::text` at Parse with 42883; a server
  whose analyzer does not model operator existence refuses it at Execute with
  the same code — the same answer), and the eight ParameterStatus parameters
  PostgreSQL sends that the server did not. Result cells are recorded but not
  compared: how a float or a timestamp is rendered is a separate concern.
* `driver_matrix.py --compare`: per driver and case, `ok`, `error:<SQLSTATE>` for
  a server refusal, or `error:<exception class>` for a refusal the driver
  raised on its own. A driver-side refusal is the expected outcome wherever
  PostgreSQL types a parameter differently from the value the case binds
  (`SELECT $1` with an `int`: PostgreSQL reports `text`, and asyncpg, pgx and
  JDBC refuse the value before sending it).

## Known differences from PostgreSQL 14.25 on this server

* `CREATE TABLE` refuses a `BYTEA` column, so `bytes` is exercised through the
  `SELECT` shapes only; the shared table `probe_types` has seven columns.
* A cast to a type the server has no `PgType` for (`char`, `time`, `interval`)
  reports PostgreSQL's OID and binds the value as text; the engine refuses the
  cast itself.
* A parameter whose type only an array, `ANY($1)` or a function with several
  overloads (`date_trunc`, `extract`) would name is left open and refused with
  42P18 where PostgreSQL deduces `int4[]` or 42725.
