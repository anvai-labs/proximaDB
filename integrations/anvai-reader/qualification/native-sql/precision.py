"""Optional exact checks on the px99 NUMERIC fields with floating Arrow answers.

Capture once in PostgreSQL from the pinned snapshots. Subsequent comparisons
read only the evidence, including results already produced by the native host.
Neither mode executes another statement against ProximaDB.
"""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import duckdb
from derive_fee import snapshot_reader
from evidence import compare_pg, csv_rows, key, lines, sha, workload
from ledger import floating_references
from oracle import execute, load, sql_options
from pg_schema import postgres
from prepare import check_counts
from runner import fresh, write_json

from report import plan_map, report, require


def verify_case(case, scale, fields, positions, source, output, digest, connection):
    path = source / f"q{case['id']:03}.csv"
    info = json.loads(path.with_suffix(".json").read_bytes())
    require(
        all(info[k] == case[k] for k in ("id", "suite", "sha"))
        and info["scale"] == scale
        and info["settings"] == sql_options("px99")
        and info["reference"] == "PostgreSQL 19.local",
        "wrong numeric reference",
    )
    require(sha(output) == digest, "changed native answer")
    require(
        positions
        and all(
            1 <= i <= len(fields)
            and fields[i - 1].rsplit(":", 1)[-1].startswith("Decimal")
            for i in positions
        ),
        "expected an exact native comparison",
    )
    row = {
        "key": key(case),
        "sql_sha256": case["sha"],
        "native_sha256": digest,
        "numeric_positions": positions,
    }
    if not info["ok"]:
        timeout = "statement timeout" in info.get("error", "")
        return dict(row, result="reference_timeout" if timeout else "reference_error")
    require(sha(path) == info["csv_sha"], "changed decimal reference")
    expected = csv_rows(path)
    require(
        len(expected[0]) == info["width"] and len(expected[1]) == info["rows"],
        "changed reference dimensions",
    )
    actual = csv_rows(output)
    outcome = compare_pg(case["sql"], fields, expected, actual, connection)
    return dict(
        row,
        reference_sha256=info["csv_sha"],
        rows=info["rows"],
        result=outcome if actual[0] == expected[0] else "labels",
    )


def capture_hashes(source, cases, keys):
    """Bind both the PostgreSQL status and the corresponding result."""
    return {
        name: sha(source / name)
        for key in keys
        for ext in ("json", "csv")
        for name in (f"q{cases[key]['id']:03}.{ext}",)
    }


def capture(root, scale, source, stock, scratch, cases, contract):
    pins = json.loads((root / f"sf{scale}-bindings.json").read_bytes())
    tables = json.loads((root / "tables.json").read_bytes())
    counts = {name: pin["rows"] for name, pin in pins.items()}
    check_counts("tpcds", scale, counts)
    require(tables.keys() == pins.keys(), "incomplete table inventory")
    fresh(source)
    stock = stock.resolve()
    with postgres(stock, scratch) as (env, data):
        env["PGOPTIONS"] = sql_options("px99")
        with ExitStack() as stack:
            # CSV conversion only. PostgreSQL alone executes the reference SQL.
            db = stack.enter_context(
                duckdb.connect(config={"threads": 3, "memory_limit": "3GiB"})
            )
            for name, schema in tables.items():
                fields = tuple(n for n, _, _ in schema)
                reader = stack.enter_context(snapshot_reader(pins[name], fields))
                require(
                    tuple(reader.schema.names) == fields,
                    "snapshot field order mismatch",
                )
                db.register(name, reader)
            load(stock, env, data, db, tables, counts, False)
        for name in contract["positions"]:
            info = execute(stock, env, source, scale, cases[name])
            print(name, info["ok"], info.get("rows"), round(info["s"], 3), flush=True)
    write_json(
        source / "inputs.json",
        {
            "inputs": contract,
            "files": capture_hashes(source, cases, contract["positions"]),
        },
    )


def run(root, output, binary, scale, source, dest, stock, scratch):
    cases = workload(root)
    arrow = root / f"sf{scale}-reference"
    replay = report(root, output, binary, scale, arrow)
    require(replay["reference_binding"] == "live", "unverified native run")
    selected = floating_references(
        arrow, lines(output / "native-schema.jsonl"), replay["records"], "px99"
    )
    require(not selected["unclassified"], "incomplete numeric reference inventory")
    positions = selected["numeric_with_float_reference"]
    require(bool(positions), "empty numeric coverage")
    contract = {
        "scale": scale,
        "assignments": replay["assignment_sha256"],
        "tables": sha(root / "tables.json"),
        "manifest": replay["arrow_manifest_sha256"],
        "positions": positions,
        "sql": {k: cases[k]["sha"] for k in positions},
    }
    if stock:
        capture(root, scale, source, stock, scratch or root, cases, contract)
    manifest = json.loads((source / "inputs.json").read_bytes())
    require(manifest["inputs"] == contract, "wrong inputs")
    require(
        manifest["files"] == capture_hashes(source, cases, positions),
        "different PostgreSQL capture",
    )
    plans = plan_map(lines(output / "plan-record.jsonl"), cases)
    records = {row["key"]: row for row in replay["records"]}
    with duckdb.connect(config={"threads": 1, "enable_external_access": False}) as conn:
        rows = [
            verify_case(
                cases[k],
                scale,
                plans[k]["schema"],
                indexes,
                source,
                output / f"{k}.csv",
                records[k]["output_sha256"],
                conn,
            )
            for k, indexes in positions.items()
        ]
    counts = {
        k: sum(len(r["numeric_positions"]) for r in rows if r["result"] == k)
        for k in sorted({r["result"] for r in rows})
    }
    write_json(
        dest,
        {
            "scale": scale,
            "binary": replay["binary_sha256"],
            "reference": "PostgreSQL 19.local",
            "assignments": contract["assignments"],
            "inputs": sha(source / "inputs.json"),
            "fields_by_statement_outcome": counts,
            "records": rows,
        },
    )
    print(len(rows), "statements", counts, flush=True)
    require(set(counts) == {"match"}, "incomplete or mismatching exact answers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "output", "binary", "source", "dest"):
        parser.add_argument(field, type=Path)
    parser.add_argument("scale", type=int, choices=(1, 10))
    parser.add_argument("--capture", type=Path, metavar="STOCK19")
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    run(
        args.root,
        args.output,
        args.binary,
        args.scale,
        args.source,
        args.dest,
        args.capture,
        args.scratch,
    )
