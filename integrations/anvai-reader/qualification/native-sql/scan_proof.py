"""Isolated native scan proof for the pinned local customer fixtures."""

import csv
import hashlib
import io
import sys
from pathlib import Path

from attempts import attempt_pairs, events
from evidence import lines, route, same_json
from runner import Server, fresh, psql, require, write_json


class Observed(Server):
    def command(self):
        binary, *args = super().command()
        return [binary, "--scan-coverage", self.path / "attempts.db", *args]


def check_scans(event, expected):
    """Only these probes have a one-to-one bound offer to drained filter."""
    require(route({"rc": 0, "evidence": [event]}) == "native", "invalid native receipt")
    logical = event["receipt"]
    bound = sum(item is not None and item["filter"] is not None for item in expected)
    require(logical["scans"] == len(expected)
            and logical["hinted_scans"] == logical["filter_bindings"]["bound"] == bound,
            "scan binding drift")
    require(same_json(event.get("scan_coverage"), expected), "physical scan drift")


def drained(files, examined, pruned):
    selection = None
    if files is not None:
        selection = {"bound": True, "files_considered": files[0], "files_selected": files[1]}
    return {"filter": selection, "groups": {"examined": examined, "pruned": pruned}}


def probes(scale):
    # Fixed prepared cohorts. Different file or group geometry needs its own control.
    files, groups, selected_groups, total = {
        1: (1, 2, 2, 100_000), 10: (2, 8, 6, 500_000)
    }[scale]
    group_rows, first_batch = 65_536, 1_024
    direct = drained((files, 1), selected_groups, selected_groups - 1)
    base = "SELECT c_customer_sk FROM customer"
    short = base + " LIMIT 1"
    sql = base + " WHERE c_customer_sk BETWEEN 10 AND 20"
    keys = list(range(10, 21))
    yield "range", sql, keys, group_rows, [direct]
    yield "computed", base + " WHERE ABS(c_customer_sk) BETWEEN 10 AND 20", keys, total, [
        drained(None, groups, 0)]
    yield "miss", base + " WHERE c_customer_sk = 45187692", [], 0, [drained((files, 0), 0, 0)]
    yield "repeat", f"{sql} UNION ALL {sql}", keys * 2, group_rows * 2, [direct, direct]
    yield "stop", short, [], first_batch, [None]
    yield "mixed", f"({short}) UNION ALL ({sql})", keys, first_batch + group_rows, [None, direct]
    yield "resume", sql, keys, group_rows, [direct]


def check_keys(out, expected, coverage, scale):
    header, *rows = csv.reader(io.StringIO(out.decode()))
    require(header == ["c_customer_sk"], "wrong schema")
    keys = [int(key) for key, in rows]
    # LIMIT has no ORDER BY. Any single customer key is legal.
    for key in expected:
        keys.remove(key)
    require(len(keys) == coverage.count(None)
            and all(1 <= k <= {1: 100_000, 10: 500_000}[scale] for k in keys), "wrong keys")


def check_journal(data, receipts, counts):
    pairs = attempt_pairs(data, [], ["select"] * len(counts))
    for (identifier, _, terminal), receipt, rows in zip(pairs, receipts, counts, strict=True):
        check_conversion(identifier, terminal, receipt, rows)


def check_conversion(identifier, terminal, receipt, rows):
    require(receipt["attempt_id"] == identifier, "wrong attempt")
    elapsed = terminal.pop("elapsed_us")
    expected = {k: receipt["receipt"][k] for k in (
        "scans", "rows_read", "peak_reserved", "filter_bindings")}
    require(type(elapsed) is int and elapsed >= 0 and same_json(
        terminal, dict(expected, event="converted", rows=rows)), "wrong terminal")


def run(root, output, binary, stock, scale):
    cases = list(probes(scale))
    fresh(output)
    server = Observed(root, output, binary, scale, stock)
    summary = {}
    counts = []
    receipts = []
    with server.running():
        for index, (name, sql, keys, candidates, expected) in enumerate(cases):
            rc, out, error, _ = psql(server.stock, server.port, sql, 60)
            require(rc == 0, f"{name} failed: {error[:160]}")
            check_keys(out, keys, expected, scale)
            current = lines(server.receipts)
            require(len(current) == index + 1 and same_json(current[:-1], receipts),
                    "missing, duplicate or changed receipt")
            event = current[-1]
            receipts.append(event)
            require(event["sql"] == hashlib.sha256(sql.encode()).hexdigest(), "SQL drift")
            check_scans(event, expected)
            actual = event["receipt"]["rows_read"]
            require(actual == candidates, "candidate count drift")
            counts.append(len(keys) + expected.count(None))
            summary[name] = {"rows": counts[-1], "candidates": actual,
                             "scans": event["scan_coverage"]}
    require(same_json(lines(server.receipts), receipts), "receipt changed at shutdown")
    check_journal(events(server.path / "attempts.db"), receipts, counts)
    write_json(output / "summary.json", summary)
    print(f"SF{scale} passed {len(summary)} PGWire scan controls")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:5]), int(sys.argv[5]))
