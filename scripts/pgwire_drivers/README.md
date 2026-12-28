# pgwire driver-compatibility probes

Real PostgreSQL drivers against the pgwire port, compared with the latest
stable PostgreSQL — 19.0 today — answering the same statements. The fixtures
were first taken from PostgreSQL 14.25 and regenerated from 19.0 on
2026-12-16 by owner decision; the two oracles differ in one answer only (the
startup parameter set, below). Nothing here runs in CI: the drivers come
from pip, Go modules and a Maven jar. The wire-level answers (the
ParameterDescription OIDs, Describe kinds and ParameterStatus values) are
ratcheted in Rust by `tests/pgwire_parameter_inference_e2e.rs`, which reads the
same PostgreSQL 19.0 fixture (`fixture_postgresql.json`) these scripts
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
| `fixture_postgresql.json` | `pgwire_probe.py`'s document for the oracle, PostgreSQL 19.0 (Homebrew `postgresql@19/19.0`; its `server_version` is in the file). |
| `matrix.tsv` | The case list every driver executes (`driver_matrix.py --write-matrix` regenerates it from `pgwire_probe.py`'s cases): name, kind, parameter types, SQL. |
| `driver_matrix.py` | Runs the matrix with asyncpg 0.31.0, psycopg2 2.9.12 or psycopg 3.3.10; `--compare` diffs outcome files. |
| `pgx/` | A Go module that runs the matrix with pgx v5.9.2 (`go run .`; the version in `pgx/go.mod`, bumped from v5.7.5 by #2737 on 2026-12-18). The recorded pgx outcomes in `fixture_postgresql_drivers/pgx.tsv` were taken at v5.7.5 (2026-12-16) and have not been re-measured at v5.9.2. |
| `jdbc/PgwireJdbcProbe.java` | Runs the matrix with pgjdbc 42.7.5. |
| `fixture_postgresql_drivers/*.tsv` | Each driver's outcomes on PostgreSQL 19.0 (a first `#` line names the oracle), to compare against without a PostgreSQL install. |

## Run it

Two servers: PostgreSQL 19.0 (the oracle; `pg_oracle.sh init|start` in the
pgwire notes creates it) on 55434 and a ProximaDB server (`[api] pg_port`) on
55433, both with user `postgres`. Every script takes the port; nothing is
hard-coded.

```bash
cd scripts/pgwire_drivers
python3 -m venv /tmp/pgwire_drivers_venv
/tmp/pgwire_drivers_venv/bin/pip install asyncpg==0.31.0 "psycopg[binary]==3.3.10" psycopg2-binary==2.9.12
curl -sSo /tmp/pgwire_jdbc/postgresql-42.7.5.jar https://repo.maven.apache.org/maven2/org/postgresql/postgresql/42.7.5/postgresql-42.7.5.jar
javac -d /tmp/pgwire_jdbc/classes jdbc/PgwireJdbcProbe.java

# 1. The wire: ParameterDescription OIDs, Describe kinds, ParameterStatus.
python3 -I pgwire_probe.py --port 55433 --json /tmp/prox.json
python3 -I pgwire_probe.py --compare fixture_postgresql.json /tmp/prox.json

# 2. The drivers, each against both servers.
for d in asyncpg psycopg2 psycopg3; do
  /tmp/pgwire_drivers_venv/bin/python driver_matrix.py --driver $d --run-id 424242 \
      --dsn postgresql://postgres@127.0.0.1:55433/postgres > /tmp/prox_$d.tsv
done
(cd pgx && go run . -dsn postgres://postgres@127.0.0.1:55433/postgres -run-id 1424242 \
    -matrix ../matrix.tsv > /tmp/prox_pgx.tsv)
java -cp /tmp/pgwire_jdbc/postgresql-42.7.5.jar:/tmp/pgwire_jdbc/classes PgwireJdbcProbe \
    jdbc:postgresql://127.0.0.1:55433/postgres?user=postgres matrix.tsv 424242 > /tmp/prox_jdbc.tsv

# 3. Compare with PostgreSQL 19.0 (run the same commands against port 55434 to
#    refresh the fixtures, or use the committed ones; a refreshed driver
#    fixture gets a first `# oracle: …` line).
python3 driver_matrix.py --compare fixture_postgresql_drivers/asyncpg.tsv /tmp/prox_asyncpg.tsv
python3 driver_matrix.py --compare fixture_postgresql_drivers/pgx.tsv /tmp/prox_pgx.tsv
python3 driver_matrix.py --compare fixture_postgresql_drivers/jdbc.tsv /tmp/prox_jdbc.tsv
```

`pgwire_probe.py` needs no driver: `python3 -I pgwire_probe.py` works with the
system Python.

## What is compared

* The startup ParameterStatus set: PostgreSQL 19.0 sends fifteen parameters; the server sends fourteen. The one it does not send is `is_superuser` (no role attribute to read). `search_path` is `public` where PostgreSQL says `"$user", public`: the server has one namespace and no per-user schema, and `SHOW search_path` answers the same. `scram_iterations` is 4096, the count the server hashes SCRAM verifiers with (PostgreSQL's default too).
* `pgwire_probe.py --compare`: the ParameterDescription OIDs of every statement
  (211 inference cases: casts, operators, `IN`/`BETWEEN`/`CASE`, clauses,
  an integer literal by its width, a unary plus, column comparisons,
  INSERT/UPDATE/DELETE, EXPLAIN),
  the Describe kind for every
  no-result and result statement on both protocols, the SQLSTATE of every
  refusal (PostgreSQL refuses `1 + $1::text` at Parse with 42883; a server
  whose analyzer does not model operator existence refuses it at Execute with
  the same code — the same answer), and every startup ParameterStatus
  PostgreSQL sends that the server does not (one: `is_superuser`). Result
  cells are recorded but not compared: how a float or a timestamp is rendered is a separate concern.
* `driver_matrix.py --compare`: per driver and case, `ok`, `error:<SQLSTATE>` for
  a server refusal, or `error:<exception class>` for a refusal the driver
  raised on its own. A driver-side refusal is the expected outcome wherever
  PostgreSQL types a parameter differently from the value the case binds
  (`SELECT $1` with an `int`: PostgreSQL reports `text`, and asyncpg, pgx and
  JDBC refuse the value before sending it). A write case (`insert:`, `update:`,
  `delete:`) also compares the command tag the driver reports — the rows the
  statement touched: `delete:after_minus` binds -5 to
  `DELETE … WHERE big > 0-$1 AND id = $2`, which PostgreSQL answers `DELETE 0`
  (the seed row passes `big > 0-(-5)` and the fresh id matches nothing); a
  server that writes the value as `0--5` opens a comment, drops the id
  predicate, and answers `DELETE 1`.

## Known differences from PostgreSQL 19.0 on this server

Measured with `pgwire_probe.py --compare` and `driver_matrix.py --compare`.
Where the server cannot deduce a parameter's type as PostgreSQL deduces it,
it refuses the statement at Parse (42P18) rather than guess. One exception
is a column whose type the server itself has no PostgreSQL twin for: a
parameter compared with or written into it takes the type the server
describes that column with (its RowDescription type), which is the type the
server binds and stores it as:

| column | PostgreSQL 19.0 | this server |
|---|---|---|
| `jsonb` | 3802 `jsonb` | 114 `json` |
| `varchar(n)` | 1043 `varchar` | 25 `text` |
| `char(n)` | 1042 `bpchar` | 25 `text` |
| `time` | 1083 `time` | 25 `text` |

A driver encodes the value by the OID it is told, so the value arrives in the
form the server reads. The cases are listed, each with its reason, in the
corpus files below; the rest of this list is elsewhere in the server.

The ParameterDescription corpus. `src/network/postgres/testdata/param_inference_pg19_corpus.tsv`
holds the 416 statements of the PR #2727 review (on `probe_types` and on a
table with quoted mixed-case names, `"Users"("userName", "createdAt")`) and
`param_inference_pg19_grid.tsv` a generated grid of operators, the function
table, aggregates and statement shapes, each with PostgreSQL 19.0's answer to
Parse with no declared types (the OIDs, or the SQLSTATE of its refusal) and a
status, `match` or `limit` with its reason. The unit test
`param_inference::tests::the_corpus_answers_as_postgresql_19_does_or_is_a_known_limit`
replays both against the server's inference: a WRONG OID (both answer OIDs,
and they differ) fails it, so does a `match` that stops matching or a `limit`
that starts to (promote it); each file's case count and limit count are
pinned (416 and 45, 1468 and 226), and the limit count only falls. `parameter_corpus.py record --port <PostgreSQL>` re-records
the answers; `parameter_corpus.py compare --port 5433` asks a running server.
Most limits are statements PostgreSQL refuses at Parse for a reason the server
does not check there (operator or function existence, column existence,
grouping, a literal's input syntax); it refuses them later or answers them.
The rest are shapes the server refuses with 42P18 where PostgreSQL types the
parameter:

* The older single-table read path refuses a CAST in WHERE (`WHERE fl = $1::float8`,
  `WHERE u = $1::uuid`): `0A000: legacy single-table SELECT cannot serve this CAST
  in WHERE`. The same shapes without a cast (`WHERE fl = $1`) answer as PostgreSQL.
* The engine refuses `'<uuid>'::uuid` (`0A000: Unsupported CAST from Utf8 to
  FixedSizeBinary(16)`), with or without a parameter, so `SELECT $1::uuid` fails
  after the parameter is typed 2950 and bound; `WHERE u = $1` works.
* The analyzer does not model operator existence: `1 + $1::text` is refused at
  Execute with the same 42883 PostgreSQL refuses at Parse, and `WHERE id = 'x'`
  (psycopg2 interpolation) answers no rows where PostgreSQL refuses 22P02.
* `INSERT … RETURNING` and `SELECT sum(id) FROM t` are described with zero columns
  on the write and legacy paths (`T 0`; PostgreSQL `T 1`).
* `VALUES (…)`, `DECLARE … CURSOR`, a JOIN, a CTE or a subquery are refused or
  described with zero columns; `CLOSE` of a cursor that does not exist is accepted.
* `CREATE TABLE` refuses a `BYTEA` column, so `bytes` is exercised through the
  `SELECT` shapes only; the shared table `probe_types` has seven columns.
* The legacy read path matches no row for a TIMESTAMP column predicate
  (`WHERE ts = '2024-01-02 03:04:05'` answers nothing, bound or written; the value reads back
  correctly), and the write path refuses a timestamp text with a UTC offset (JDBC's text form,
  `2024-01-02 03:04:05-06`: `XX000: Insert failed: Invalid timestamp format`).
* Inside a transaction (the buffered model, ADR-018 P2.D) a write's CommandComplete reports 0 rows and the row is not visible to the connection until COMMIT applies it; PostgreSQL reports the rows it touched and shows them at once (`BEGIN; UPDATE … WHERE id = 7` → PostgreSQL `UPDATE 1`, server `UPDATE 0`, the row updated after COMMIT). The write-tag comparison shows it for the psycopg drivers, which run the matrix in transactions (`update:set_and_where`); `INSERT … RETURNING` over the simple protocol answers `INSERT 0 1` and no row (the zero-column RETURNING shape above).
* DDL inside a transaction is refused (`0A000: transactional DDL is not supported
  yet (ADR-018 P2.D)`), so the psycopg drivers run the matrix setup in autocommit.
* The write path (`UPDATE`, `DELETE`) evaluates a predicate operand that is a literal only. A negative number parameter after a minus is written as `big > 0- -5` (never `0--5`, a comment that would drop the rest of the statement), and that arithmetic operand is refused with `42601: Parse error: Unsupported expression in VALUES` where PostgreSQL answers `UPDATE 0` / `DELETE 0`; no row is touched, and the read path evaluates the same predicate (`SELECT` answers `SELECT 0`). A hand-written `WHERE big > 1+1` is refused the same way.
* The legacy single-table read path refuses some shapes at Describe after typing their parameters as PostgreSQL does: `OFFSET` and a nonstandard `LIMIT` (`… WHERE id = $1 LIMIT $1 OFFSET $1`, int4), a projection expression (`SELECT $1 FROM probe_types WHERE name = $1`, text; `SELECT $1 + 1 FROM probe_types WHERE id = $1`, int4), an ORDER BY expression (`… WHERE id = $1 ORDER BY $1`, int4) and a SELECT modifier (`SELECT DISTINCT $1 FROM probe_types`, text): `0A000: legacy single-table SELECT cannot serve …`. The e2e pins these five with their OIDs and reasons.
* A cast to a type the server has no `PgType` for (`char`, `time`, `interval`)
  reports PostgreSQL's OID and binds the value as text; the engine refuses the
  cast itself.
* A pgvector distance (`<->`, `<=>`, `<#>`, `<~>`, `<%>`) is double precision
  and its open operand takes the vector column's type, which the server
  describes and binds as text (PostgreSQL with pgvector reports `vector`, an
  extension type the server does not have).
* Typed as PostgreSQL types them: `= ANY($1)` (the array type of the other
  operand, `int4[]` for `id = ANY($1)`), array casts and `ARRAY[…]`, row
  constructors, set operations, `IN`/`ANY`/`ALL` with a subquery, correlated
  subqueries (outer scopes), CTEs and derived tables with their column types,
  aggregates (`HAVING count(*) > $1` is int8), window frames (`ROWS $1
  PRECEDING` is int8), `FETCH FIRST $1 ROWS ONLY` (int8), datetime arithmetic,
  `^`, multi-column `SET`, money and the network types; an ambiguous
  overload (`date_trunc('day', $1)`, `extract(year from $1)`, `sum($1)`) is
  refused with PostgreSQL's 42725, DETAIL and HINT.
* Refused with 42P18 where PostgreSQL types the parameter (known limits, listed
  with their reasons in the corpus files): `BETWEEN SYMMETRIC` (the SQL parser
  does not read it); in the grid, polymorphic and set-returning functions
  (`width_bucket`, `generate_series`), ordered-set aggregates, `WITH RECURSIVE`,
  `LATERAL`, array concatenation, `substring(x FOR n)`, `regtype`, `$2 - $1::text`
  (jsonb minus text), a `money` or `inet` array, money arithmetic and aggregates,
  network-address operators and functions (`<<`, `inet + int8`, `host($1)`),
  and a table function or an unknown table in FROM. A parameter that only
  such a context would type is refused even when PostgreSQL would answer.
* Not refused where PostgreSQL refuses (known limits): a reference read
  before its parameter was typed and never coerced, such as
  `$1 IS NULL OR id = $1` (PostgreSQL 42P08 "could not determine data type",
  the server int4), and `$1 IN (id, big)` (PostgreSQL compares with each
  column in turn, 42P08; the server types the list's common type, int8). A
  row (`VALUES ($1, $1)` into int4 and int8 columns) and a SET list
  (`SET id = $1, big = $1`) are read whole before they are coerced, and refused
  with 42P08 as PostgreSQL refuses them.
* Schemas and names: `KNOWN_DIFFERENCES` in `tests/pgwire_schema_names_e2e.rs`
  lists the statements of `tests/fixtures/pgwire_schema_corpus.tsv` that answer
  differently, each with this server's answer and the reason.
* The catalog relations (`information_schema.tables`/`columns`, `pg_class`,
  `pg_namespace`): PostgreSQL types `WHERE table_name = $1` as `name` (19);
  the server refuses it (42P18), because its catalog emulation answers those
  relations wrongly for a bound value (`information_schema` returns no rows,
  `pg_class` ignores the predicate, `pg_namespace` does not exist), and a
  typed parameter would only make a wrong answer look right.
* A missing table or column: PostgreSQL 42P01 / 42703, the server 42P18 (it
  does not check existence at Parse).
* A refusal carries PostgreSQL's SQLSTATE, message, DETAIL and HINT but no
  `P` (position) field.
* A bound `LIMIT` that is negative, out of bigint's range, NaN or infinite
  is refused with 0A000 where PostgreSQL answers 2201W or 22003, and an
  integer one written `0x3` or `1_0` (which PostgreSQL reads) with 22P02. A
  bigint `LIMIT $1` bound as the text `'2.5'` is refused with PostgreSQL's
  22P02.
* A statement with an open parameter that neither SQL dialect reads is refused
  at Parse with 42601 and the parser's reason (PostgreSQL refuses a statement
  it cannot parse so; it may type one the parser does not read, such as
  `BETWEEN SYMMETRIC`).
* SQLAlchemy 2.0 with psycopg 2 and `use_native_hstore=False`: `inspect.get_columns`
  raises `TypeError: INTEGER() takes no arguments`. The inspector's `pg_attribute`
  query (saved by `--compare` runs; see the PR) is answered with `''` in `name`,
  `table_name`, `comment`, `default` and `collation` where PostgreSQL gives values
  or NULL, with each column twice and in type order instead of `attnum` order —
  the catalog read path (`psql_shaped_columns` in
  `crates/binding/proximadb-catalog-introspection`), where SQLAlchemy builds
  `INTEGER(collation='')` from the empty string.
