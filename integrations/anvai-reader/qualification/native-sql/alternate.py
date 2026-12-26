"""Verify only the two unchanged SF10 queries missing a PostgreSQL answer.

DuckDB supplies an additional result oracle. This offline verifier never
resubmits the statements to ProximaDB and never changes the strict PostgreSQL
verdict. A targeted rerun can create separate live evidence with
`alternate_returns.py`.
"""

import argparse
import json
from pathlib import Path
from threading import Timer

import duckdb
from derive_fee import CATALOG_SHA, FEE_SHA, snapshot_reader
from evidence import csv_rows, sha, workload
from runner import fresh, write_json

from report import report, require

TIMEOUTS = {"pg103.001": FEE_SHA, "pg103.085": CATALOG_SHA}
TABLES = (
    "catalog_returns",
    "customer",
    "customer_address",
    "date_dim",
    "store",
    "store_returns",
)


def permitted(row):
    refs = row["references"]
    require(
        row["key"] in TIMEOUTS
        and TIMEOUTS[row["key"]] == row["sql_sha256"]
        and row["route"] == "native"
        and row["metadata"] == "match"
        and refs.get("postgres", {}).get("result") == "reference_timeout"
        and refs.get("independent", {}).get("result") == "match"
        and row["result"] == "independent_match",
        "expected a verified native receipt, independent answer and original PostgreSQL timeout",
    )


def verify_answer(expected, answer):
    header, rows = expected
    require(bool(header) and bool(rows), "expected a nonempty answer")
    require(header == answer[0] and rows == answer[1], "alternate SQL answer differs")


def capture(root, source, cases, inputs):
    pins = json.loads((root / "sf10-bindings.json").read_bytes())
    tables = json.loads((root / "tables.json").read_bytes())
    fresh(source)
    with duckdb.connect(
        config={"threads": 3, "memory_limit": "6GiB", "enable_external_access": False}
    ) as db:
        for name in TABLES:
            fields = tuple(n for n, _, _ in tables[name])
            with snapshot_reader(pins[name], fields) as stream:
                require(tuple(stream.schema.names) == fields, "column order changed")
                db.register("input_stream", stream)
                db.execute(f"CREATE TEMP TABLE {name} AS SELECT * FROM input_stream")
                db.unregister("input_stream")
            count = db.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
            require(count == pins[name]["rows"], "snapshot row count changed")
        for key, digest in TIMEOUTS.items():
            require(cases[key]["sha"] == digest, "wrong SQL revision")
            deadline = Timer(1800, db.interrupt)
            deadline.start()
            try:
                cur = db.execute(cases[key]["sql"])
                header = [f[0] for f in cur.description]
                rows = [
                    [None if v is None else str(v) for v in row]
                    for row in cur.fetchall()
                ]
            finally:
                deadline.cancel()
                deadline.join()
            write_json(source / f"{key}.json", [header, rows])
    write_json(
        source / "capture.json",
        {
            "inputs": inputs,
            "outputs": {k: sha(source / f"{k}.json") for k in TIMEOUTS},
        },
    )


def verify(root, output, binary, source, dest, create=False):
    cases = workload(root)
    replay = report(root, output, binary, 10, root / "sf10-reference")
    require(replay["reference_binding"] == "live", "unverified native run")
    rows = {r["key"]: r for r in replay["records"] if r["key"] in TIMEOUTS}
    require(rows.keys() == TIMEOUTS.keys(), "missing native output")
    for row in rows.values():
        permitted(row)
    contract = {
        "scale": 10,
        "sql": TIMEOUTS,
        "assignments": replay["assignment_sha256"],
        "tables": sha(root / "tables.json"),
        "reference": f"DuckDB {duckdb.__version__}",
    }
    if create:
        capture(root, source, cases, contract)
    record = json.loads((source / "capture.json").read_bytes())
    require(record["inputs"] == contract, "different reference inputs")
    results = []
    for key, row in rows.items():
        expected = source / f"{key}.json"
        actual = output / f"{key}.csv"
        require(
            sha(expected) == record["outputs"][key]
            and sha(actual) == row["output_sha256"],
            "changed answer",
        )
        answer = json.loads(expected.read_bytes())
        verify_answer(answer, csv_rows(actual))
        results.append(
            {
                "key": key,
                "rows": len(answer[1]),
                "reference_sha256": sha(expected),
                "native_sha256": sha(actual),
                "references": row["references"],
                "alternate": "match",
            }
        )
        print(key, len(answer[1]), "ordered rows match", flush=True)
    write_json(
        dest, {**contract, "binary": replay["binary_sha256"], "records": results}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "output", "binary", "source", "dest"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--capture", action="store_true", dest="create")
    verify(**vars(parser.parse_args()))
