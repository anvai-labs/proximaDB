"""Check native attempt recovery on a separate, local SF1 fixture."""

import hashlib
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from uuid import UUID

from psycopg import pq

from controls import toggle
from evidence import route, same_json, valid_bindings
from inspect_plans import check_control_inputs, inspect_report
from pg_schema import connection
from runner import Server, port_environment, psql, require


class Audited(Server):
    def command(self):
        binary, *args = super().command()
        return [binary, "--attempts", self.path.parent / "attempts.db", *args]


def events(path):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return db.execute(
            "SELECT seq, owner, attempt, step, body, recorded_at FROM events ORDER BY seq"
        ).fetchall()


def attempt_pairs(data, prior, modes):
    """One serial control pass, with all prior committed rows immutable."""
    require(data[:len(prior)] == prior, "prior history changed")
    require(len(data) == len(prior) + 2 * len(modes), "incorrect event count")
    # This fixture uses one authenticated principal for the entire run, including
    # both processes. A matched start/end pair alone cannot prove continuity.
    principal = data[0][1]
    require(type(principal) is bytes and len(principal) == 32
            and all(type(row[1]) is bytes and row[1] == principal for row in data),
            "fixture owner changed")
    seen = {row[2] for row in prior}
    for i, mode in enumerate(modes):
        pos = len(prior) + i * 2
        first, last = data[pos:pos + 2]
        seq, owner, key, step, start, _ = first
        require(seq == pos + 1 and step == 0, "invalid start")
        require(last[:4] == (seq + 1, owner, key, 1), "invalid terminal")
        require(key not in seen, "reused attempt")
        seen.add(key)
        expected = "select" if mode == "denied" else mode
        require(json.loads(start) == {"event": "started", "mode": expected}, "start drift")
        finish = json.loads(last[4])
        yield str(UUID(bytes=key)), mode, finish


def verify(data, prior, receipts, sql_digest, wire):
    converted = []
    modes = ["select", "analyze", "denied", "select"]
    for identifier, mode, finish in attempt_pairs(data, prior, modes):
        if mode == "denied":
            require(finish == {"event": "failed", "reason": "denied", "stage": "binding"},
                    "wrong denial")
        else:
            require(set(finish) == {"event", "rows", "scans", "rows_read",
                                    "peak_reserved", "elapsed_us", "filter_bindings"},
                    "unexpected fields")
            require(finish["event"] == "converted" and finish["rows"] == 4
                    and finish["scans"] == 1, "wrong actuals")
            require(all(type(v) is int and v >= 0 for k, v in finish.items()
                        if k not in ("event", "filter_bindings")), "invalid actuals")
            require(valid_bindings(finish["filter_bindings"], 1)
                    and finish["filter_bindings"]["bound"] == 1, "expected one bound filter")
            converted.append((identifier, finish, mode))
    require(len(receipts) == len(converted), "missing or duplicate completion")
    for (identifier, finish, mode), row in zip(converted, receipts, strict=True):
        require(route({"rc": 0, "evidence": [row]}) == "native", "invalid receipt")
        require(row.get("attempt_id") == identifier and row.get("sql") == sql_digest,
                "unrelated completion")
        for field in ("scans", "rows_read", "peak_reserved", "filter_bindings"):
            require(row["receipt"][field] == finish[field], "counter drift")
        check_control_inputs(row["receipt"], finish["rows"])
        if mode == "analyze":
            require(same_json(wire, {"rows": finish["rows"], "elapsed_us": finish["elapsed_us"],
                                     "receipt": row["receipt"]}), "wire actuals differ")


def run(root, output, binary, stock):
    output = output.resolve()
    output.mkdir()
    journal = output / "attempts.db"
    sql = "SELECT s_store_sk AS private_alias FROM store WHERE s_store_sk < 5"
    prior = []
    for run_no in range(2):
        path = output / str(run_no)
        path.mkdir()
        server = Audited(root, path, binary, 1, stock)
        with server.running() as child:
            inspect_report(server, sql)
            rc, _, err, _ = psql(stock, server.port, sql, 60)
            require(rc == 0, f"PGWire control failed {err[:120]}")
            wire = inspect_report(server, sql, analyze=True)["actual"]
            with connection(port_environment(server.port)) as conn:
                toggle(server, child, False)
                try:
                    result = conn.exec_(sql.encode())
                    require(result.status == pq.ExecStatus.FATAL_ERROR
                            and result.error_field(pq.DiagnosticField.SQLSTATE) == b"42501",
                            "access denial lost")
                finally:
                    toggle(server, child, True)
            rc, _, _, _ = psql(stock, server.port, sql, 60)
            require(rc == 0, "fresh grant rejected")
        rows = events(journal)
        receipts = [json.loads(line) for line in server.receipts.read_bytes().splitlines()]
        verify(rows, prior, receipts, hashlib.sha256(sql.encode()).hexdigest(), wire)
        prior = rows
    print("Restart passed: 8 attempts, 6 native conversions, 2 denials, no replayed receipts")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
