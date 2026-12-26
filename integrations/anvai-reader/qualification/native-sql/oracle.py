"""Run the exact locked PostgreSQL reference set once in a private PG19 cluster.

Only this reference loader uses the DuckDB source for CSV export. psql
submits each comparison query to PostgreSQL. Failed statements stay failed.
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import duckdb
from evidence import csv_rows, sha, sql_corpus, workload
from pg_schema import columns, identifier, postgres
from prepare import check_counts, signature
from runner import commands, fresh, write_json

from report import require


def sql_options(suite):
    common = "-c statement_timeout=1800000 -c jit=off -c work_mem=256MB"
    joins = (
        " -c enable_nestloop=on -c random_page_cost=1.3"
        if suite == "h22"
        else " -c enable_nestloop=off"
    )
    return (
        common + joins + " -c join_collapse_limit=12 -c geqo=off"
        " -c max_parallel_workers_per_gather=3 -c extra_float_digits=3 -c temp_file_limit=5GB"
    )


def load(stock, env, scratch, db, tables, counts, indexed):
    def run(sql, stdin=None):
        return subprocess.run(
            [
                stock / "bin/psql",
                "-X",
                "-w",
                "-A",
                "-t",
                "-q",
                "-v",
                "ON_ERROR_STOP=1",
                "-c",
                sql,
            ],
            env=env,
            stdin=stdin,
            stdout=subprocess.PIPE,
            check=True,
        ).stdout

    for table, fields in tables.items():
        name = identifier(table)
        run(f"CREATE UNLOGGED TABLE {name} ({columns(fields, False)})")
        file = scratch / "table.csv"
        path = str(file).replace("'", "''")
        db.execute(
            f"COPY (SELECT * FROM {name}) TO '{path}' (FORMAT CSV, HEADER FALSE)"
        )
        with file.open("rb") as source:
            run(f"COPY {name} FROM STDIN WITH (FORMAT csv)", source)
        file.unlink()
        count = int(run(f"SELECT count(*) FROM {name}"))
        require(count == counts[table], "PostgreSQL load count")
        print("loaded", table, count, flush=True)
    if indexed:
        for target in [
            "lineitem(l_partkey,l_suppkey)",
            "lineitem(l_orderkey,l_suppkey)",
            "partsupp(ps_partkey,ps_suppkey)",
            "supplier(s_suppkey)",
            "orders(o_custkey)",
            "orders(o_orderkey)",
        ]:
            run("CREATE INDEX ON " + target)
    run("ANALYZE")


def execute(stock, env, out, scale, case):
    sql = case["sql"]
    require(sql_corpus.digest(sql.encode()) == case["sha"], "reference SQL drift")
    path = out / f"q{case['id']:03}.csv"
    start = time.monotonic()
    with path.open("xb") as dest:
        try:
            status = subprocess.run(
                commands(stock, sql),
                env=env,
                stdout=dest,
                stdin=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=1815,
            )
            ok = status.returncode == 0
            failure = status.stderr.decode(errors="replace")[:500]
        except subprocess.TimeoutExpired:
            ok = False
            failure = "client timeout after PostgreSQL statement deadline"
    info = {
        "id": case["id"],
        "suite": case["suite"],
        "sha": case["sha"],
        "reference": "PostgreSQL 19.local",
        "scale": scale,
        "settings": env["PGOPTIONS"],
        "s": time.monotonic() - start,
        "ok": ok,
    }
    if ok:
        header, rows = csv_rows(path)
        info.update(rows=len(rows), width=len(header), csv_sha=sha(path))
    else:
        info["error"] = failure
    write_json(path.with_suffix(".json"), info)
    return info


def run(stock, fixture, scale, scratch):
    stock = stock.resolve()
    inputs = workload(fixture)
    suite = "h22" if "h22.001" in inputs else "pg103"
    out = fixture / f"pg19-sf{scale}"
    pins = json.loads((fixture / f"sf{scale}-bindings.json").read_bytes())
    fresh(out)
    with postgres(stock, scratch) as (env, data):
        env["PGOPTIONS"] = sql_options(suite)
        with duckdb.connect(
            str(fixture / f"sf{scale}.duckdb"),
            read_only=True,
            config={"threads": 3, "memory_limit": "3GiB"},
        ) as db:
            tables, counts = signature(db)
            check_counts(sql_corpus.SETS[suite][0], scale, counts)
            require(
                tables == json.loads((fixture / "tables.json").read_bytes()),
                "source schema changed",
            )
            require(
                counts == {t: b["rows"] for t, b in pins.items()},
                "snapshot count changed",
            )
            load(stock, env, data, db, tables, counts, suite == "h22")
        failures = []
        for key, case in inputs.items():
            if case["suite"] != suite:
                continue
            result = execute(stock, env, out, scale, case)
            if not result["ok"]:
                failures.append(key)
            print(
                key, result["ok"], result.get("rows"), round(result["s"], 3), flush=True
            )
    require(not failures, f"failed reference statements {failures}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("scale", type=int, choices=(1, 10))
    parser.add_argument(
        "scratch", type=Path, help="large disposable local working directory"
    )
    args = parser.parse_args()
    run(args.stock, args.fixture, args.scale, args.scratch)
