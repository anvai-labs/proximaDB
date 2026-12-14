"""PostgreSQL 19 reference metadata. Parse and Describe only, no Execute."""

import argparse
import json
import os
import re
import subprocess
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from evidence import workload
from psycopg import pq


def identifier(name):
    if not re.fullmatch(r"[a-z_][a-z0-9_]*", name):
        raise ValueError("unexpected fixture identifier")
    return f'"{name}"'


def columns(fields, use_text=True):
    out = []
    for name, ty, _ in fields:
        if not re.fullmatch(
            r"DECIMAL\([0-9]+,[0-9]+\)|BIGINT|VARCHAR|INTEGER|DATE", ty
        ):
            raise ValueError(f"unexpected fixture type {ty}")
        out.append(
            identifier(name) + " " + ("TEXT" if use_text and ty == "VARCHAR" else ty)
        )
    return ", ".join(out)


@contextmanager
def postgres(stock, scratch):
    """Private temporary local cluster. No TCP listener or external database."""
    stock = stock.resolve()
    scratch = scratch.resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(dir=scratch) as data,
        tempfile.TemporaryDirectory() as socket,
    ):
        if len(socket) > 85 or "'" in socket:
            raise ValueError("use a short TMPDIR for private PostgreSQL sockets")
        env = {k: os.environ[k] for k in ("HOME", "PATH") if k in os.environ}
        env.update(
            PGUSER="pxlab",
            PGHOST=socket,
            PGPORT="58649",
            PGDATABASE="postgres",
            PGCONNECT_TIMEOUT="12",
            PGSSLMODE="disable",
            LC_ALL="C",
            LD_LIBRARY_PATH=str(stock / "lib"),
        )

        def command(program, *args):
            return subprocess.run(
                [stock / "bin" / program, *args],
                env=env,
                check=True,
                stdout=subprocess.PIPE,
            )

        version = command("postgres", "--version").stdout.decode().strip()
        if not re.search(r"\b19\.", version):
            raise ValueError("use a PostgreSQL 19 installation")
        root = Path(data)
        cluster = root / "cluster"
        command(
            "initdb",
            "-D",
            cluster,
            "-U",
            "pxlab",
            "--encoding=UTF8",
            "--no-locale",
            "--auth-local=trust",
            "--auth-host=reject",
            "--no-sync",
        )
        (cluster / "postgresql.auto.conf").write_text(f"""
listen_addresses = ''
port=58649
unix_socket_directories = '{socket}'
unix_socket_permissions = 0700
shared_buffers = '384MB'
max_wal_size = '512MB'
max_connections=8
max_worker_processes=6
max_parallel_workers=4
fsync=off
synchronous_commit=off
autovacuum=off
""")
        command("pg_ctl", "-D", cluster, "-l", root / "log", "-w", "start")
        try:
            yield env, root
        finally:
            command("pg_ctl", "-D", cluster, "-m", "fast", "-w", "stop")


@contextmanager
def connection(env):
    # Explicit connection strings keep this harness independent of ambient PG* variables.
    options = " ".join(
        f"{key[2:].lower() if key != 'PGDATABASE' else 'dbname'}={env[key]}"
        for key in ("PGUSER", "PGHOST", "PGPORT", "PGDATABASE", "PGSSLMODE")
    )
    conn = pq.PGconn.connect((options + " connect_timeout=15").encode())
    try:
        if conn.status != pq.ConnStatus.OK:
            raise RuntimeError(conn.error_message.decode())
        yield conn
    finally:
        conn.finish()


def describe(conn, cases):
    for k, q in cases.items():
        name = k.encode()
        row = {"key": k, "sha": q["sha"]}
        result = conn.prepare(name, q["sql"].encode())
        if result.status == pq.ExecStatus.COMMAND_OK:
            result = conn.describe_prepared(name)
        if result.status != pq.ExecStatus.COMMAND_OK:
            row["error"] = result.error_message.decode(errors="replace")[:320]
        else:
            row["names"] = [result.fname(i).decode() for i in range(result.nfields)]
            row["types"] = [result.ftype(i) for i in range(result.nfields)]
        yield row


def stock_describe(stock, fixture, dest):
    cases = workload(fixture)
    tables = json.loads((fixture / "tables.json").read_bytes())
    with postgres(stock, dest.parent) as (env, _), connection(env) as conn:
        for table, fields in tables.items():
            sql = f"CREATE TABLE {identifier(table)} ({columns(fields)})"
            result = conn.exec_(sql.encode())
            if result.status != pq.ExecStatus.COMMAND_OK:
                raise ValueError(result.error_message.decode())
        rows = list(describe(conn, cases))
    with dest.open("x") as f:
        for row in rows:
            print(json.dumps(row), file=f)
    print(
        Counter(
            (r["key"].split(".")[0], "error" if "error" in r else "described")
            for r in rows
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    stock_describe(args.stock, args.fixture, args.out)
