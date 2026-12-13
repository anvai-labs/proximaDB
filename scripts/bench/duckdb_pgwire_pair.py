#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Matched psql diagnostics for isolated, pre-provisioned local test servers.

The caller provides private setup SQL for the same four immutable tables in
each database, verifies the actual backend independently and keeps servers
idle throughout. Each run opens a fresh session. Only scalar integers are
supported so a partial result, extra row or error invalidates the comparison.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

ORDER = ("pg", "px", "px", "pg")


TABLES = ("store_sales", "store", "date_dim", "item")


def columns(table):
    import base64

    import pyarrow as pa

    data = base64.b64decode(table["schema_ipc_base64"], validate=True)
    fields = pa.ipc.read_schema(pa.BufferReader(data))
    result = []
    for field in fields:
        t = field.type
        if pa.types.is_decimal(t):
            sql_type = f"decimal({t.precision},{t.scale})"
        else:
            sql_type = {
                "int32": "integer",
                "int64": "bigint",
                "date32[day]": "date",
                "string": "text",
            }[str(t)]
        result.append((field.name, sql_type))
    return result


def headers(tables, decode=columns):
    """Build both fresh-session registrations from the same trusted fixture."""
    pg, px, pins = [], [], {}
    for name in TABLES:
        matches = [t for t in tables if t["name"] == name]
        if len(matches) != 1:
            raise ValueError("need one binding per fixture table")
        table = matches[0]
        ice = table["iceberg"]
        root = ice["location"].rstrip("/")
        uri = ice["metadata_location"]
        snapshot = ice["snapshot_id"]
        if (
            type(snapshot) is not int
            or not 0 < snapshot < 2**63
            or not re.fullmatch(
                r"(?:file:///|s3://[A-Za-z0-9.-]+/)[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*",
                root,
            )
            or any(part in (".", "..") for part in root.split("/"))
            or not re.fullmatch(
                re.escape(root) + r"/metadata/[a-zA-Z0-9._-]+\.metadata\.json", uri
            )
        ):
            raise ValueError("invalid Iceberg pin")
        fields = decode(table)
        if not fields or any(
            not re.fullmatch("[a-z_][a-z_0-9]*", key) for key, _ in fields
        ):
            raise ValueError("unsupported field name")
        projection = ",".join(f"q['{key}']::{ty} AS {key}" for key, ty in fields)
        declaration = ",".join(f'"{key}" {ty}' for key, ty in fields)
        pg.append(
            f"""SELECT duckdb.raw_query($raw$CREATE TEMP VIEW "{name}" AS SELECT * FROM iceberg_scan('{uri}',snapshot_from_id={snapshot})$raw$);"""
        )
        pg.append(
            f"""CREATE TEMP VIEW "{name}" AS SELECT {projection} FROM duckdb.query('SELECT * FROM {name}') q;"""
        )
        px.append(
            f"""CREATE TABLE "{name}" ({declaration}) WITH (authority='external',format='iceberg',external_location='{root}',iceberg_metadata_location='{uri}');"""
        )
        pins[name] = {
            "snapshot_id": snapshot,
            "metadata_uri_sha256": hashlib.sha256(uri.encode()).hexdigest(),
            "schema_sha256": hashlib.sha256(declaration.encode()).hexdigest(),
        }
    return "\n".join(pg), "\n".join(px), pins


def queries():
    joins = (
        " JOIN item ON ss_item_sk=i_item_sk"
        " JOIN date_dim ON ss_sold_date_sk=d_date_sk"
        " JOIN store ON ss_store_sk=s_store_sk"
    )
    return [
        f"SELECT CAST(sum(ss_quantity) AS BIGINT) FROM store_sales{suffix} WHERE ss_item_sk%11={i};"
        for i in range(6)
        for suffix in ("", joins)
    ]


def parse(output, count):
    prefix, marker, rest = output.partition("BEGIN_PROBES\n")
    if not marker:
        raise ValueError("setup failed")
    times = re.compile(r"^Time: ([0-9]+(?:\.[0-9]+)?) ms(?: \([^\n]*\))?$", re.M)
    setup_times = times.findall(prefix)
    if not setup_times or len(setup_times) != sum(
        line.startswith("Time:") for line in prefix.splitlines()
    ):
        raise ValueError("missing or malformed setup SQL timing")
    setup = sum(map(float, setup_times))
    rows = rest.splitlines()
    if len(rows) != 3 * count:
        raise ValueError("incomplete run or unexpected output")
    values, latencies = [], []
    for i in range(count):
        name, value, timing = rows[3 * i : 3 * i + 3]
        match = times.fullmatch(timing)
        if name != f"Q{i}" or not match or not re.fullmatch(r"-?[0-9]+", value):
            raise ValueError(f"invalid response at probe {i}")
        values.append(int(value))
        latencies.append(float(match[1]))
    return {"setup_sql_ms": setup, "query_ms": latencies, "values": values}


def run(side, port, header, psql):
    sql = "".join(f"\\echo Q{i}\n{q}\n" for i, q in enumerate(queries()))
    payload = f"\\timing on\n{header}\n\\echo BEGIN_PROBES\n{sql}"
    args = [
        psql,
        "-Xqtw",
        "--csv",
        "-v",
        "ON_ERROR_STOP=1",
        "-h",
        "127.0.0.1",
        "-p",
        str(port),
        "-U",
        "postgres",
        "-d",
        "postgres",
        "-f",
        "-",
    ]
    env = {
        "PATH": os.environ["PATH"],
        "LC_ALL": "C",
        "PGSSLMODE": "disable",
        "PGCONNECT_TIMEOUT": "5",
    }
    password = os.getenv(side.upper() + "_BENCH_PASSWORD")
    if password:
        env["PGPASSWORD"] = password
    start = time.perf_counter_ns()
    proc = subprocess.run(
        args, env=env, text=True, capture_output=True, input=payload, timeout=180
    )
    wall = (time.perf_counter_ns() - start) / 1e6
    if proc.returncode:
        # A server error can echo the caller's private setup.
        raise ValueError(f"{side} psql failed with status {proc.returncode}")
    result = parse(proc.stdout, len(queries()))
    result.update(
        side=side,
        client_wall_ms=wall,
        other_client_ms=wall - result["setup_sql_ms"] - sum(result["query_ms"]),
        sql_sha256=hashlib.sha256(sql.encode()).hexdigest(),
    )
    return result


def validate(runs):
    if tuple(r["side"] for r in runs) != ORDER:
        raise ValueError("incomplete crossover")
    if any(
        r["sql_sha256"] != runs[0]["sql_sha256"]
        or len(r["values"]) != len(queries())
        or r["values"] != runs[0]["values"]
        for r in runs
    ):
        raise ValueError("SQL or exact answer mismatch")


def crossover(probe):
    runs = []
    for side in ORDER:
        try:
            runs.append(probe(side))
        except subprocess.TimeoutExpired:
            runs.append({"side": side, "failure": "timeout"})
        except (ValueError, OSError, subprocess.SubprocessError):
            # Do not copy the command, setup SQL, error text or credentials.
            runs.append({"side": side, "failure": "client_or_protocol"})
    good = all("failure" not in r for r in runs)
    if good:
        try:
            validate(runs)
        except ValueError:
            good = False
    # psql alone cannot prove matching snapshots, cache state or physical plans.
    return {
        "runs": runs,
        "complete_and_equal": good,
        "rankable": False,
        "evidence_needed": ["plans", "snapshot_ids", "resource_limits", "cache_state"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for side in ("pg", "px"):
        parser.add_argument(f"--{side}-port", type=int, required=True)
        parser.add_argument(f"--{side}-setup", type=Path, required=True)
    parser.add_argument(
        "--fixture", type=Path, help="build_open_table_tpc_fixture manifest.json"
    )
    parser.add_argument(
        "--px-second-port", type=int, help="second empty catalog for the crossover"
    )
    args = parser.parse_args()
    ports = [args.pg_port, args.px_port]
    if args.px_second_port is not None:
        ports.append(args.px_second_port)
    if len(set(ports)) != len(ports) or any(not 1 <= port <= 65535 for port in ports):
        parser.error("distinct valid loopback ports required")
    psql = shutil.which("psql")
    if not psql:
        parser.error("psql required")
    inputs = {
        s: (getattr(args, s + "_port"), getattr(args, s + "_setup").read_text())
        for s in set(ORDER)
    }
    pins = {}
    if args.fixture:
        if args.px_second_port is None:
            parser.error(
                "--fixture requires a distinct --px-second-port with a fresh catalog"
            )
        pg, px, pins = headers(json.loads(args.fixture.read_text())["tables"])
        for side, ddl in (("pg", pg), ("px", px)):
            port, setup = inputs[side]
            inputs[side] = (port, setup + "\n" + ddl)
    px_ports = iter([args.px_port, args.px_second_port or args.px_port])

    def measure(side):
        port, setup = inputs[side]
        return run(side, next(px_ports) if side == "px" else port, setup, psql)

    version = subprocess.check_output([psql, "--version"], text=True).strip()
    result = crossover(measure)
    print(
        json.dumps(
            {"psql": version, "queries": queries(), "declared_pins": pins, **result},
            indent=2,
        )
    )
    if not result["complete_and_equal"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
