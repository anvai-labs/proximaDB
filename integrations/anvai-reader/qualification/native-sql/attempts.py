"""Check native attempt recovery on a separate, local SF1 fixture."""

import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from uuid import UUID

from psycopg import pq

from controls import toggle
from pg_schema import connection
from runner import Server, port_environment, psql, require


class Audited(Server):
    def command(self):
        binary, *args = super().command()
        return [binary, "--attempts", self.path.parent / "attempts.db", *args]


def events(path):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        data = db.execute(
            "SELECT seq, owner, attempt, step, body FROM events ORDER BY seq"
        ).fetchall()
    attempts = {}
    for seq, owner, key, step, body in data:
        require(len(owner) == 32 and seq > 0, "unscoped event")
        pair = attempts.setdefault(str(UUID(bytes=key)), [])
        require(len(pair) == step, "duplicate or missing event")
        for token in ("postgres", "default", "private_alias", "s_store_sk", "s3://", "file://"):
            require(token not in body, "unexpected private text")
        pair.append(json.loads(body))
    return attempts


def run(root, output, binary, stock):
    output = output.resolve()
    output.mkdir()
    journal = output / "attempts.db"
    sql = "SELECT s_store_sk AS private_alias FROM store WHERE s_store_sk < 5"
    for run_no in range(2):
        path = output / str(run_no)
        path.mkdir()
        server = Audited(root, path, binary, 1, stock)
        with server.running() as child:
            for prefix in ("EXPLAIN ", "", "EXPLAIN ANALYZE "):
                rc, _, err, _ = psql(stock, server.port, prefix + sql, 60)
                require(rc == 0, f"PGWire control failed {err[:120]}")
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
        attempts = events(journal)
        require(len(attempts) == 4 * (run_no + 1), "incorrect number of attempts")
        if run_no:
            require(list(attempts.items())[:4] == prior, "prior history changed")
        prior = list(attempts.items())
        current = prior[-4:]
        for (identifier, pair), mode in zip(current, ["select", "analyze", "select", "select"]):
            start, finish = pair
            require(start == {"event": "started", "mode": mode}, "start drift")
            if identifier == current[2][0]:
                require(finish["event"] == "failed" and finish["reason"] == "denied"
                        and finish["stage"] == "binding", "wrong denial")
            else:
                require(finish["event"] == "converted" and finish["rows"] == 4
                        and finish["scans"] == 1, "wrong actuals")
        receipts = [json.loads(line) for line in server.receipts.read_bytes().splitlines()]
        require([r["attempt_id"] for r in receipts] == [current[i][0] for i in [0, 1, 3]],
                "missing, duplicate or unrelated completion")
        require(all(r["route"] == "native" for r in receipts), "unexpected fallback")
    print("Restart passed: 8 attempts, 6 native conversions, 2 denials, no replayed receipts")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
