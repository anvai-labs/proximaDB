"""One native PGWire execution per locked statement, with offline verification."""

import argparse
import csv
import io
import json
import os
import socket
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from urllib.parse import unquote, urlparse

from evidence import NULL, lines, route, sha, workload
from pg_schema import columns, connection, describe, identifier

from report import (
    References,
    descriptions,
    plan_map,
    report,
    require,
    review,
    summary_status,
)


def publication_parser(description, output="output"):
    """Parse the common paths and scale for native publication trials."""
    parser = argparse.ArgumentParser(description=description)
    for name in ("root", output, "binary", "stock"):
        parser.add_argument(name, type=Path)
    parser.add_argument("scale", type=int, choices=(1, 10))
    return parser


def fresh(directory):
    directory.mkdir(parents=True, mode=0o700, exist_ok=False)


def write_json(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def append(path, data):
    with path.open("a") as stream:
        print(json.dumps(data, separators=(",", ":")), file=stream, flush=True)


def reserve_ports():
    with ExitStack() as stack:
        sockets = [stack.enter_context(socket.socket()) for _ in range(4)]
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        return [s.getsockname()[1] for s in sockets]


def port_environment(port):
    return {
        "PGHOST": "127.0.0.1",
        "PGPORT": str(port),
        "PGDATABASE": "default",
        "PGUSER": "postgres",
        "PGSSLMODE": "disable",
        "PGCONNECT_TIMEOUT": "15",
        "LC_ALL": "C",
        # Disable ambient password discovery, including libpq's home lookup.
        "PGPASSFILE": "/dev/null/no-passfile",
    }


def commands(stock, text):
    return [
        stock / "bin/psql",
        "-X",
        "-w",
        "-q",
        "--csv",
        "-v",
        "ON_ERROR_STOP=1",
        "-P",
        "pager=off",
        "-P",
        "null=" + NULL,
        "-c",
        text,
    ]


def psql(stock, port, text, timeout, *, user="postgres"):
    env = port_environment(port)
    env.update(PGUSER=user, LD_LIBRARY_PATH=str(stock / "lib"))
    start = time.monotonic()
    try:
        result = subprocess.run(
            commands(stock, text),
            stdin=subprocess.DEVNULL,
            env=env,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        return (
            result.returncode,
            result.stdout,
            result.stderr.decode(errors="replace"),
            time.monotonic() - start,
        )
    except subprocess.TimeoutExpired:
        return 124, b"", "client timeout", time.monotonic() - start


def qualification_sql(table, fields, pin, root):
    def local_path(name):
        u = urlparse(pin[name])
        if u.scheme != "file" or u.netloc or u.query or u.fragment:
            raise ValueError("require a local file URI")
        return Path(unquote(u.path)).resolve()

    base = local_path("published_root")
    file = local_path("metadata_uri")
    if base != root.resolve() / table or not file.is_relative_to(base / "metadata"):
        raise ValueError("unrecognized fixture origin")
    loc = pin["published_root"].replace("'", "''")
    uri = pin["metadata_uri"].replace("'", "''")
    return (
        f"CREATE TABLE {identifier(table)} ({columns(fields)}) WITH "
        f"(authority='external',format='iceberg',external_location='{loc}',"
        f"iceberg_metadata_location='{uri}')"
    )


class Server:
    """Serve only immutable test inputs. Server.run requires a serial client."""

    def __init__(self, fixture, output, binary, scale, stock):
        self.fixture = fixture.resolve()
        self.path = output.resolve()
        self.stock = stock.resolve()
        self.scale = scale
        self.binary = binary.resolve()
        self.pins = self.fixture / f"sf{scale}-bindings.json"
        self.root = self.fixture / f"sf{scale}-iceberg"
        self.receipts = self.path / "receipts.jsonl"
        self.ports = reserve_ports()
        self.port = self.ports[0]
        self.env = {
            k: os.environ[k]
            for k in ("HOME", "USER", "PATH", "TMPDIR")
            if k in os.environ
        }
        self.env.update(
            LC_ALL="C",
            RUST_MIN_STACK=str(24 << 20),
            RUST_BACKTRACE="1",
            RUST_LOG="warn",
            PROXIMADB_QUERY_RESULT_CACHE="0",
            PROXIMADB_EXTERNAL_TABLE_ROOTS=self.root.as_uri() + "/",
        )

    def preflight(self, cases):
        inputs = "".join(json.dumps(row) + "\n" for row in cases.values())
        result = subprocess.run(
            [self.binary, "--plan", self.pins],
            env=self.env,
            cwd=self.path,
            text=True,
            input=inputs,
            capture_output=True,
            timeout=300,
        )
        (self.path / "planning.log").write_text(result.stderr)
        result.check_returncode()
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        plans = plan_map(rows, cases)
        for key, plan in plans.items():
            require(plan["sha"] == cases[key]["sha"], "host plan fingerprint drift")
            append(self.path / "plan-record.jsonl", plan)
        return plans

    def register(self):
        tables = json.loads((self.fixture / "tables.json").read_bytes())
        pins = json.loads(self.pins.read_bytes())
        require(
            tables.keys() == pins.keys() and len(tables) in (8, 24),
            "fixture tables differ",
        )
        for table, fields in tables.items():
            ddl = qualification_sql(table, fields, pins[table], self.root)
            rc, _, err, seconds = psql(self.stock, self.port, ddl, 60)
            append(
                self.path / "registration.jsonl",
                {
                    "table": table,
                    "ddl": ddl,
                    "rc": rc,
                    "error": err,
                    "seconds": seconds,
                },
            )
            require(rc == 0, f"registration of {table} failed {err[:250]}")
        require(
            not self.receipts.stat().st_size, "registration unexpectedly ran a scan"
        )
        print("registered", len(tables), flush=True)

    def ready(self, child):
        deadline = time.monotonic() + 80
        while time.monotonic() < deadline:
            if child.poll() is not None:
                raise RuntimeError(
                    f"host exited with {child.returncode}, see server.err"
                )
            if b"SERVER_STARTED" in (self.path / "server.out").read_bytes():
                try:
                    with socket.create_connection(("127.0.0.1", self.port), timeout=1):
                        return
                except OSError:
                    pass
            time.sleep(0.1)
        raise TimeoutError("startup timeout")

    def command(self):
        return [self.binary, self.pins, self.receipts, *map(str, self.ports)]

    @contextmanager
    def running(self):
        args = self.command()
        with (
            (self.path / "server.out").open("xb") as out,
            (self.path / "server.err").open("xb") as err,
        ):
            child = subprocess.Popen(
                args,
                env=self.env,
                cwd=self.path,
                stdin=subprocess.PIPE,
                stdout=out,
                stderr=err,
            )
            try:
                self.ready(child)
                self.register()
                yield child
            finally:
                if child.stdin:
                    child.stdin.close()
                try:
                    child.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    child.terminate()
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                    raise
            require(
                not child.returncode, f"host shutdown failed with {child.returncode}"
            )

    def shapes(self, cases):
        with connection(port_environment(self.port)) as conn:
            native = list(describe(conn, cases))
        require(
            not self.receipts.stat().st_size, "Parse or Describe produced a receipt"
        )
        for row in native:
            append(self.path / "native-schema.jsonl", row)
        return descriptions(native, cases)

    def run(self, key, case, timeout):
        # Reserve a result slot before sending anything. A failure is final.
        path = self.path / (key + ".csv")
        with path.open("xb") as dest, self.receipts.open("rb") as host:
            host.seek(0, os.SEEK_END)
            rc, data, err, seconds = psql(self.stock, self.port, case["sql"], timeout)
            dest.write(data)
            evidence = [json.loads(line) for line in host]
        rows = list(csv.reader(io.StringIO(data.decode()), strict=True)) if data else []
        record = {
            "key": key,
            "sha": case["sha"],
            "rc": rc,
            "s": seconds,
            "error": err[:1800],
            "rows": max(0, len(rows) - 1),
            "columns": len(rows[0]) if rows else 0,
            "csv_sha": sha(path),
            "evidence": evidence,
        }
        append(self.path / "attempts.jsonl", record)
        print(
            key,
            route(record),
            round(seconds, 4),
            record["rows"],
            err[:160] if rc else "",
            flush=True,
        )
        return record


def run(fixture, output, binary, stock, scale, expected, arrow, timeout):
    require(1 <= timeout <= 1800, "requires a 1 to 1800 second statement limit")
    cases = workload(fixture)
    references = descriptions(lines(expected), cases)
    require(
        all("error" not in row for row in references.values()),
        "incomplete reference schema",
    )
    fresh(output)
    server = Server(fixture, output, binary, scale, stock)
    context = {
        "format": 4,
        "arrow_manifest": sha(arrow / "manifest.json"),
        "scale": scale,
        "program": sha(binary),
        "assignments": sha(server.pins),
        "port": server.port,
        "time": time.time(),
        "timeout_s": timeout,
        "stock_schema": sha(expected),
        "client": sha(stock / "bin/psql"),
    }
    write_json(output / "context.json", context)
    (output / "stock-schema.jsonl").write_bytes(expected.read_bytes())
    plans = server.preflight(cases)
    checks = References(fixture, scale, arrow)
    try:
        with server.running():
            shapes = server.shapes(cases)
            print(
                "planned",
                sum("error" not in r for r in plans.values()),
                "described",
                sum("error" not in r for r in shapes.values()),
                flush=True,
            )
            for key, case in cases.items():
                record = server.run(key, case, timeout)
                verdict = review(
                    case,
                    record,
                    plans[key],
                    output,
                    checks,
                    references[key],
                    shapes[key],
                )
                print(
                    "checked", key, verdict["result"], verdict["metadata"], flush=True
                )
                append(output / "live-checks.jsonl", verdict)
                if record["rc"] == 124:
                    # The cancelled client may leave an in-flight completion.
                    # Never attribute it to a later case.
                    raise TimeoutError(f"{key} timed out. Saved partial evidence")
    finally:
        checks.connection.close()
    write_json(
        output / "complete.json",
        {
            "count": len(cases),
            "context": sha(output / "context.json"),
            "live_checks": sha(output / "live-checks.jsonl"),
            "receipts": sha(server.receipts),
            "descriptions": sha(output / "native-schema.jsonl"),
            "plans": sha(output / "plan-record.jsonl"),
            "attempts": sha(output / "attempts.jsonl"),
        },
    )
    checked = report(fixture, output, binary, scale, arrow)
    write_json(output / "summary.json", checked)
    for row in checked["summary"]:
        print(json.dumps(row))
    return checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("stock", type=Path)
    parser.add_argument("scale", type=int, choices=(1, 10))
    parser.add_argument("expected_schema", type=Path)
    parser.add_argument("--arrow", type=Path)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    result = run(
        args.fixture,
        args.output,
        args.binary,
        args.stock,
        args.scale,
        args.expected_schema,
        args.arrow or args.fixture / f"sf{args.scale}-reference",
        args.timeout,
    )
    sys.exit(0 if summary_status(result["records"]) else 1)
