#!/usr/bin/env python3
"""Run the driver-compatibility matrix with real PostgreSQL drivers.

Each case of `matrix.tsv` is executed the way an application writes it — one
`execute` with Python values — and the outcome is written as one TSV line:

    driver  case  outcome  detail

`outcome` is `ok`, or `error:<SQLSTATE>` for a server refusal, or
`error:<exception class>` for a refusal the driver raised on its own (asyncpg
refusing to encode an `int` for a parameter the server typed as text). That
normalization is what two servers are compared on (`--compare`): the raw
ParameterDescription OIDs are `pgwire_probe.py`'s to compare; this script
compares what a driver makes of them.

Three drivers, all released against PostgreSQL 14:

* asyncpg 0.31.0 sends Parse with no parameter OIDs and encodes each value by
  the OID the server reports — the driver that fails when every open
  parameter is reported as text.
* psycopg2 2.9.12 interpolates parameters client-side (mogrify), so it never
  sees ParameterDescription: the control that must keep working.
* psycopg 3.3.10 sends the extended protocol with the OID of each Python
  value: a declared-type control.

    driver_matrix.py --driver asyncpg  --dsn postgresql://postgres@127.0.0.1:55432/postgres > pg_asyncpg.tsv
    driver_matrix.py --driver asyncpg  --dsn postgresql://postgres@127.0.0.1:55433/postgres > prox_asyncpg.tsv
    driver_matrix.py --compare pg_asyncpg.tsv prox_asyncpg.tsv

`matrix.tsv` is regenerated with `--write-matrix` from the same case list
`pgwire_probe.py` runs, so the raw probe and the drivers exercise one matrix.
The Go (pgx) and Java (JDBC) programs read the same file.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import datetime as dt
import pathlib
import sys
import uuid
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pgwire_probe as probe  # noqa: E402  (the matrix lives there)

MATRIX = HERE / "matrix.tsv"

# The value of each parameter type, as a driver binds it.
VALUES: dict[str, Any] = {
    "integer": 7,
    "bigint": 5_000_000_000,
    "float": 2.5,
    "boolean": True,
    "text": "héllo wörld 日本語",
    "text_quote": "O'Reilly \"x\" \\ it's",
    "text_multibyte": "héllo wörld 日本語 🙂",
    "timestamp": dt.datetime(2024, 1, 2, 3, 4, 5),
    "uuid": uuid.UUID("6f9097c1-4c5a-4b9f-8a6e-2d3f1b0c9e11"),
    "bytes": base64.b16decode("0001FF204E554C2D66726565"),
    "integer_negative": -5,
}

# DML cases: the parameters each takes, in order (the SELECT cases take one,
# named by the type after the colon).
DML_PARAMS: dict[str, list[str]] = {
    "plus:two_params": ["integer", "integer"],
    "insert:all_columns": ["integer", "bigint", "float", "boolean", "text", "timestamp", "uuid"],
    "insert:two_columns": ["integer", "text_quote"],
    "insert:returning": ["integer", "text_multibyte"],
    "update:set_and_where": ["text_quote", "bigint", "integer"],
    "delete:where": ["integer"],
    # The seed row (big 10) passes `big > 0-(-5)`; the fresh id deletes nothing.
    "delete:after_minus": ["integer_negative", "integer_dml"],
}

# The case name's suffix of a one-parameter SELECT names its value.
PARAMETER_OF: dict[str, str] = {
    "integer": "integer",
    "bigint": "bigint",
    "float": "float",
    "boolean": "boolean",
    "text": "text",
    "timestamp": "timestamp",
    "uuid": "uuid",
    "bytes": "bytes",
    "quote": "text_quote",
    "multibyte": "text_multibyte",
}

# The row every DML case finds: the `integer` value picks `id`.
SEED_ID = 7

# The psycopg drivers write a parameter as `%s`; the matrix is written with
# `$N` as the wire protocol and every other driver names it.
PSYCOPG_PLACEHOLDER = {"$1": "%s", "$2": "%s", "$3": "%s", "$4": "%s", "$5": "%s", "$6": "%s", "$7": "%s", "$8": "%s"}


def driver_cases() -> list[tuple[str, str, list[str]]]:
    """(name, sql, parameter types) for every matrix case a driver executes."""
    cases: list[tuple[str, str, list[str]]] = []
    for case in probe.type_cases():
        name, sql = case["name"], case["sql"]
        if name in DML_PARAMS:
            params = list(DML_PARAMS[name])
        elif "oid" in case:
            params = [PARAMETER_OF[name.rsplit(":", 1)[-1]]]
        else:
            continue
        if name.startswith(("insert:", "delete:")) and params[0] == "integer":
            # Every run starts from the seed row: an INSERT takes a fresh id,
            # and a DELETE removes a row that is not the seed's.
            params[0] = "integer_dml"
        cases.append((name, sql, params))
    return cases


def value_of(parameter: str, run_id: int) -> Any:
    """`integer_dml` is a fresh id per DML case: an INSERT must neither hit
    the seed's id nor an earlier case's."""
    if parameter == "integer_dml":
        return run_id
    return VALUES[parameter]


def write_matrix() -> str:
    lines = ["name\tkind\tparams\tsql"]
    for name, sql, params in driver_cases():
        kind = "select" if sql.lstrip().upper().startswith("SELECT") else "dml"
        lines.append("\t".join([name, kind, ",".join(params), sql]))
    return "\n".join(lines) + "\n"


def read_matrix(path: pathlib.Path) -> list[tuple[str, str, list[str], str]]:
    rows = []
    for line in path.read_text().splitlines()[1:]:
        name, kind, params, sql = line.split("\t")
        rows.append((name, kind, [p for p in params.split(",") if p], sql))
    return rows


def outcome(error: BaseException) -> str:
    """A server refusal by its SQLSTATE; a refusal the driver raised itself
    (asyncpg has no encoder for the value at the server's OID) by its class.
    A driver-side asyncpg error carries the class default `22000` and no
    severity; a server error carries both."""
    severity = getattr(error, "severity", None) or getattr(
        getattr(error, "diag", None), "severity", None
    )
    state = getattr(error, "sqlstate", None) or getattr(error, "pgcode", None)
    if state and severity:
        return f"error:{state}"
    kind = type(error)
    return f"error:{kind.__module__}.{kind.__qualname__}"


def setup_statements() -> list[str]:
    return [
        f"DROP TABLE IF EXISTS {probe.TABLE}",
        probe.CREATE_TABLE,
        f"INSERT INTO {probe.TABLE} (id, big, fl, flag, name, ts, u) VALUES "
        f"({SEED_ID}, 10, 1.5, true, 'seed', '2024-01-01 00:00:00', "
        "'6f9097c1-4c5a-4b9f-8a6e-2d3f1b0c9e11')",
    ]


def for_psycopg(sql: str) -> str:
    for written, replacement in PSYCOPG_PLACEHOLDER.items():
        sql = sql.replace(written, replacement)
    return sql


def emit(driver: str, name: str, result: str, detail: str) -> None:
    print("\t".join([driver, name, result, detail.replace("\t", " ").replace("\n", " ")[:160]]))


async def run_asyncpg(dsn: str, run_id: int) -> int:
    import asyncpg

    conn = await asyncpg.connect(dsn)
    try:
        for statement in setup_statements():
            await conn.execute(statement)
        for index, (name, sql, params) in enumerate(
            [(n, s, p) for n, _, p, s in read_matrix(MATRIX)]
        ):
            values = [value_of(p, run_id + index) for p in params]
            try:
                if sql.lstrip().upper().startswith("SELECT"):
                    rows = await conn.fetch(sql, *values)
                    detail = repr([tuple(r.values()) for r in rows[:1]])
                else:
                    detail = await conn.execute(sql, *values)
                emit("asyncpg", name, "ok", detail)
            except Exception as error:  # noqa: BLE001 — the outcome is the measurement
                emit("asyncpg", name, outcome(error), f"{type(error).__name__}: {error}")
    finally:
        await conn.close()
    return 0


def run_psycopg2(dsn: str, run_id: int) -> int:
    import psycopg2
    import psycopg2.extras

    # psycopg2 adapts no `uuid.UUID` until its adapter is registered.
    psycopg2.extras.register_uuid()
    conn = psycopg2.connect(dsn)
    # The DDL of the setup runs in autocommit: ProximaDB refuses DDL inside a
    # transaction (ADR-018 P2.D), PostgreSQL does not.
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            for statement in setup_statements():
                cur.execute(statement)
        conn.autocommit = False
        for index, (name, sql, params) in enumerate(
            [(n, s, p) for n, _, p, s in read_matrix(MATRIX)]
        ):
            values = [value_of(p, run_id + index) for p in params]
            try:
                with conn.cursor() as cur:
                    cur.execute(for_psycopg(sql), values)
                    if cur.description:
                        detail = repr(cur.fetchall()[:1])
                    else:
                        detail = cur.statusmessage
                conn.commit()
                emit("psycopg2", name, "ok", detail)
            except Exception as error:  # noqa: BLE001
                conn.rollback()
                emit("psycopg2", name, outcome(error), f"{type(error).__name__}: {error}")
    finally:
        conn.close()
    return 0


def run_psycopg3(dsn: str, run_id: int) -> int:
    import psycopg

    with psycopg.connect(dsn) as conn:
        # The DDL of the setup runs in autocommit: ProximaDB refuses DDL
        # inside a transaction (ADR-018 P2.D), PostgreSQL does not.
        conn.autocommit = True
        for statement in setup_statements():
            conn.execute(statement)
        conn.autocommit = False
        for index, (name, sql, params) in enumerate(
            [(n, s, p) for n, _, p, s in read_matrix(MATRIX)]
        ):
            values = [value_of(p, run_id + index) for p in params]
            try:
                with conn.cursor() as cur:
                    cur.execute(for_psycopg(sql), values)
                    if cur.description:
                        detail = repr(cur.fetchall()[:1])
                    else:
                        detail = cur.statusmessage
                conn.commit()
                emit("psycopg3", name, "ok", detail)
            except Exception as error:  # noqa: BLE001
                conn.rollback()
                emit("psycopg3", name, outcome(error), f"{type(error).__name__}: {error}")
    return 0


def compare(paths: list[pathlib.Path]) -> int:
    """The outcomes that differ from the first file's, per driver and case.
    A write case (`insert:`, `update:`, `delete:`) also compares its command
    tag, the detail the driver reports: how many rows the statement touched."""

    def load(path: pathlib.Path) -> dict[tuple[str, str], str]:
        results = {}
        for line in path.read_text().splitlines():
            # A committed fixture starts with a `#` line naming its oracle.
            if not line.strip() or line.startswith("#"):
                continue
            driver, name, result, detail = line.split("\t", 3)
            if name.startswith(("insert:", "update:", "delete:")):
                result = f"{result} {detail}"
            results[(driver, name)] = result
        return results

    oracle = load(paths[0])
    differences = 0
    for path in paths[1:]:
        other = load(path)
        for key, wanted in oracle.items():
            got = other.get(key)
            if got != wanted:
                differences += 1
                print(f"{key[0]} {key[1]}: {paths[0].name}={wanted} {path.name}={got}")
        for key in other:
            if key not in oracle:
                differences += 1
                print(f"{key[0]} {key[1]}: only in {path.name}")
    print(f"{differences} difference(s)")
    return 1 if differences else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--driver", choices=["asyncpg", "psycopg2", "psycopg3"])
    ap.add_argument("--dsn", help="libpq URL or key=value DSN")
    ap.add_argument("--write-matrix", action="store_true", help="rewrite matrix.tsv and exit")
    ap.add_argument("--compare", nargs="+", metavar="TSV", help="diff outcome files against the first")
    ap.add_argument("--run-id", type=int, default=None, help="the id DML cases insert (default: random)")
    args = ap.parse_args()

    if args.write_matrix:
        MATRIX.write_text(write_matrix())
        print(f"wrote {MATRIX}")
        return 0
    if args.compare:
        return compare([pathlib.Path(p) for p in args.compare])
    if not args.driver or not args.dsn:
        ap.error("--driver and --dsn are required")
    import secrets

    run_id = args.run_id or 1_000_000 + secrets.randbelow(1_000_000)
    if args.driver == "asyncpg":
        return asyncio.run(run_asyncpg(args.dsn, run_id))
    if args.driver == "psycopg2":
        return run_psycopg2(args.dsn, run_id)
    return run_psycopg3(args.dsn, run_id)


if __name__ == "__main__":
    sys.exit(main())
