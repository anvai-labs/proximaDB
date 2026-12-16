#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Inventory the complete fixed query sets derived from TPC-H and TPC-DS.

Inputs are read locally. This tool never executes workload SQL. Template
inventory and fixed SQL are separate. Neither is an audited benchmark run.
"""

import argparse
import csv
import hashlib
import json
import re
import tomllib
from pathlib import Path


def reader_revision(dependency):
    """Report the revision requested by the native adapter. CI checks both locked builds."""
    rev = dependency.get("rev")
    if (dependency.get("git") != "https://github.com/anvai-labs/pgdatalake.git"
            or dependency.get("default-features") is not False
            or {"default", "host-integration"}.intersection(dependency.get("features", ()))
            or not isinstance(rev, str) or not re.fullmatch("[0-9a-f]{40}", rev)):
        raise ValueError("expected the embedded pgdatalake-core dependency at a full revision")
    return rev


DUCKDB = "1.4.4"
ADAPTER = Path(__file__).resolve().parents[2] / "integrations/anvai-reader/Cargo.toml"
READER = reader_revision(tomllib.loads(ADAPTER.read_text())["dependencies"]["pgdatalake-core"])
SETS = {"h22": ("tpch", 22), "px99": ("tpcds", 99), "pg103": ("tpcds", 99)}
SPLITS = {14, 23, 24, 39}
LOCK = Path(__file__).with_name("sql_corpus.lock.json")


def templates(suite):
    """Map a one-based stream position to template number and optional part."""
    if suite not in SETS:
        raise ValueError(f"unknown suite {suite}")
    return [
        (n, part)
        for n in range(1, SETS[suite][1] + 1)
        for part in (("a", "b") if suite == "pg103" and n in SPLITS else ("",))
    ]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def inventory(suite, cases, expected=None):
    ids = templates(suite)
    if [i for i, _ in cases] != list(range(1, len(ids) + 1)):
        raise ValueError(f"{suite} requires every position once in order")
    hashes = [digest(raw) for _, raw in cases]
    if len(set(hashes)) != len(hashes):
        raise ValueError(f"{suite} has duplicated SQL")
    if expected is not None and hashes != expected:
        raise ValueError(f"{suite} SQL changed from the reviewed lock file")
    result = []
    for (pos, raw), (template, part), h in zip(cases, ids, hashes, strict=True):
        if not raw.decode("utf-8").strip():
            raise ValueError(f"{suite}.{pos} is blank")
        result.append(
            {
                "suite": suite,
                "position": pos,
                "family": SETS[suite][0],
                "template": template,
                "part": part,
                "path": f"{suite}/q{template:02}{part}.sql",
                "sha256": h,
            }
        )
    return result


def read_postgres(directory):
    files = [directory / f"query{i}.sql" for i in range(1, 104)]
    if set(directory.glob("*.sql")) != set(files):
        raise ValueError(f"{directory} does not have the exact 103-file set")
    return [(i, name.read_bytes()) for i, name in enumerate(files, 1)]


def kit_inventory(family, directory):
    """Fingerprint optional user-provided base templates. Never run a generator."""
    count, pattern = {"h": (22, "{}.sql"), "ds": (99, "query{}.tpl")}[family]
    files = {}
    for n in range(1, count + 1):
        src = directory / pattern.format(n)
        if not src.is_file() or not (raw := src.read_bytes()).strip():
            raise ValueError(f"missing base template {src}")
        files[src.name] = digest(raw)
    if len(set(files.values())) != count:
        raise ValueError(f"{family} kit has duplicate base templates")
    return files


def read_duckdb():
    import duckdb

    if duckdb.__version__ != DUCKDB:
        raise ValueError(f"expected duckdb {DUCKDB}, got {duckdb.__version__}")
    with duckdb.connect(config={"autoinstall_known_extensions": False}) as db:
        for suite in ("h22", "px99"):
            family = SETS[suite][0]
            db.execute(f"LOAD {family}")
            rows = db.execute(
                f"SELECT query_nr, query FROM {family}_queries() ORDER BY query_nr"
            ).fetchall()
            yield suite, [(n, sql.encode()) for n, sql in rows]


def assemble(pg, output, kits):
    import pglast

    cases = dict(read_duckdb())
    cases["pg103"] = read_postgres(pg)
    pins = json.loads(LOCK.read_bytes())
    if set(pins) != set(SETS):
        raise ValueError("incomplete corpus lock")
    records = []
    for suite, stream in cases.items():
        records.extend(inventory(suite, stream, pins[suite]))
        for n, raw in stream:
            parsed = pglast.parse_sql(raw.decode())
            if len(parsed) != 1 or not isinstance(
                parsed[0].stmt, pglast.ast.SelectStmt
            ):
                raise ValueError(f"{suite}.{n} requires one SELECT")
    result = {
        "notice": (
            "This workload is derived from TPC-H and TPC-DS and is not comparable "
            "to published TPC-H or TPC-DS results."
        ),
        "sources": {"duckdb": DUCKDB, "pgdatalake": READER},
        "base_templates": kits,
        "statements": records,
    }
    output.mkdir(parents=True, exist_ok=False)
    for suite in cases:
        (output / suite).mkdir()
    for r in records:
        raw = cases[r["suite"]][r["position"] - 1][1]
        (output / r["path"]).write_bytes(raw)
    with (output / "index.csv").open("x", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    # Write the completion marker last. Partial output is never reusable.
    (output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--postgres",
        type=Path,
        required=True,
        help="pgdatalake scripts/perf/tpcds/queries99 directory",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--h-templates", type=Path, help="local qgen queries directory")
    parser.add_argument(
        "--ds-templates", type=Path, help="local dsqgen query_templates directory"
    )
    args = parser.parse_args()
    kits = {
        name: kit_inventory(name, folder)
        for name, folder in [("h", args.h_templates), ("ds", args.ds_templates)]
        if folder is not None
    }
    result = assemble(args.postgres, args.output, kits)
    print(result["notice"])
    for suite in SETS:
        print(suite, SETS[suite][1], "templates,", len(templates(suite)), "statements")
    print(args.output / "index.csv")


if __name__ == "__main__":
    main()
