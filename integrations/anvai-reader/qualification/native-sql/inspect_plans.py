"""Separate, local PGWire plan controls. Never append to a workload ledger."""

import argparse
import csv
import hashlib
import io
import json
import socket
import struct
from pathlib import Path

from psycopg import pq

from controls import toggle
from evidence import route, same_json
from pg_schema import connection
from runner import Server, port_environment, psql, require


def check_control_inputs(receipt, rows):
    """Only these scan/filter/projection and UNION ALL probes cannot expand rows."""
    require(receipt["rows_read"] >= rows, "too few input rows for projection control")


def check_actual(report, completion, *, rows, offers, sql):
    """Full-drain controls only. General plans can stop before opening every input."""
    require(report["compute_route"] == "Native(Published)" and report["mode"] == "analyze",
            "wrong analyzed route")
    require(route({"rc": 0, "evidence": [completion]}) == "native", "invalid completion")
    require(completion.get("sql") == hashlib.sha256(sql.encode()).hexdigest(), "SQL drift")
    actual = report["actual"]
    require(same_json(actual["receipt"], completion["receipt"]), "mismatched actuals")
    require(type(actual["rows"]) is int and actual["rows"] == rows
            and type(actual["elapsed_us"]) is int and actual["elapsed_us"] >= 0,
            "wrong actuals")
    flags = [n.get("hint_offered") for n in report["plan"]["nodes"] if n["operator"] == "scan"]
    receipt = completion["receipt"]
    check_control_inputs(receipt, rows)
    require(len(flags) == receipt["scans"] and all(type(x) is bool for x in flags)
            and sum(flags) == offers == receipt["filter_bindings"]["bound"]
            == receipt["hinted_scans"], "unbound physical filter")


def inspect_report(server, sql, analyze=False, rows=4, offers=1):
    prior = server.receipts.stat().st_size
    prefix = "EXPLAIN ANALYZE " if analyze else "EXPLAIN "
    rc, out, error, _ = psql(server.stock, server.port, prefix + sql, 60)
    require(rc == 0, f"inspection failed {error[:200]}")
    header, row = csv.reader(io.StringIO(out.decode()))
    require(header == ["QUERY PLAN"] and len(row) == 1, "unexpected result schema")
    report = json.loads(row[0])
    require(report["compute_route"] == "Native(Published)", "unexpected route")
    require(report["mode"] == ("analyze" if analyze else "plan"), "incorrect mode")
    plan = report["plan"]
    require(plan["version"] == 1 and len(plan["shape_sha256"]) == 64, "bad plan")
    nodes = plan["nodes"]
    material = json.dumps([plan["version"], nodes], separators=(",", ":")).encode()
    require(hashlib.sha256(material).hexdigest() == plan["shape_sha256"], "shape digest drift")
    require(nodes and nodes[0]["parent"] is None, "missing root")
    for i, n in enumerate(nodes):
        require(n["id"] == i and (i == 0 or 0 <= n["parent"] < i), "invalid edge")
        if n["operator"] == "scan":
            require(n["partitions"] == 1, "unexpected scan partition count")
    for text in ("private_alias", "s_store_sk", "45187692", "file://", "s3://"):
        require(text not in row[0], "unexpected disclosure")
    completed = server.receipts.read_bytes()[prior:].splitlines()
    if analyze:
        require(len(completed) == 1, "expected one completion")
        check_actual(report, json.loads(completed[0]), rows=rows, offers=offers, sql=sql)
    else:
        require("actual" not in report and not completed, "plain EXPLAIN ran query")
    return report


def inspect(server, sql, analyze=False, rows=4, offers=1):
    return inspect_report(server, sql, analyze, rows, offers)["plan"]


def binary_portal(server, sql, plan):
    """Execute returns one JSONB row even when the inner SELECT returns four."""
    def msg(tag, data):
        return tag + struct.pack("!I", 4 + len(data)) + data

    def responses(stream):
        while True:
            head = stream.read(5)
            require(len(head) == 5, "portal disconnected")
            tag, length = struct.unpack("!cI", head)
            require(4 <= length <= 1 << 20, "unbounded response")
            body = stream.read(length - 4)
            require(len(body) == length - 4 and tag != b"E", f"portal error {body[:100]!r}")
            if tag == b"Z":
                return
            yield tag, body

    prior = server.receipts.stat().st_size
    with socket.create_connection(("127.0.0.1", server.port), timeout=30) as client:
        with client.makefile("rb") as stream:
            startup = struct.pack("!I", 196608) + b"user\0postgres\0database\0default\0\0"
            client.sendall(msg(b"", startup))
            list(responses(stream))
            parse = b"\0EXPLAIN ANALYZE " + sql.encode() + b"\0\0\0"
            bind = b"\0\0" + struct.pack("!hhhh", 0, 0, 1, 1)
            client.sendall(
                msg(b"P", parse) + msg(b"D", b"S\0") + msg(b"B", bind)
                + msg(b"D", b"P\0") + msg(b"S", b"")
            )
            descriptions = [body for tag, body in responses(stream) if tag == b"T"]
            require(len(descriptions) == 2, "missing statement or portal description")
            for fmt, body in enumerate(descriptions):
                require(body.startswith(b"\0\1QUERY PLAN\0"), "unexpected schema")
                _, _, oid, _, _, code = struct.unpack("!IhIhih", body[-18:])
                require((oid, code) == (3802, fmt), "expected JSONB description")
            require(server.receipts.stat().st_size == prior, "Describe executed a read")
            client.sendall(msg(b"E", b"\0" + struct.pack("!I", 1)) + msg(b"S", b""))
            result = list(responses(stream))
            require([tag for tag, _ in result] == [b"D", b"C"], "unexpected Execute result")
            row = result[0][1]
            require(row[:2] == b"\0\1" and row[6] == 1, "binary JSONB version missing")
            require(struct.unpack("!i", row[2:6])[0] == len(row) - 6, "incorrect length")
            received = json.loads(row[7:])
            require(received["actual"]["rows"] == 4 and received["plan"] == plan,
                    "portal row limit reached the inner query")
            client.sendall(msg(b"X", b""))
    receipt, = server.receipts.read_bytes()[prior:].splitlines()
    check_actual(received, json.loads(receipt), rows=4, offers=1, sql=sql)


def typed_plan(server):
    # In text order '2' < '10' is false. With Int32 parameters it is true.
    sql = b"EXPLAIN ANALYZE SELECT s_store_sk FROM store WHERE s_store_sk < 5 AND $1 < $2"
    bound = ("SELECT s_store_sk FROM store WHERE s_store_sk < 5 AND "
             "CAST('2' AS INTEGER) < CAST('10' AS INTEGER)")
    before = server.receipts.read_bytes()
    with connection(port_environment(server.port)) as conn:
        answer = conn.exec_params(sql, [b"2", b"10"], [23, 23])
        require(answer.status == pq.ExecStatus.TUPLES_OK, f"parameter failure {answer.error_message!r}")
        wire = json.loads(answer.get_value(0, 0))
        completed = server.receipts.read_bytes()
        require(completed.startswith(before), "typed execution changed prior receipts")
        receipt, = completed[len(before):].splitlines()
        check_actual(wire, json.loads(receipt), rows=4, offers=1, sql=bound)
        overflow = conn.exec_params(sql, [b"2147483648", b"10"], [23, 23])
        require(overflow.status == pq.ExecStatus.FATAL_ERROR
                and overflow.error_field(pq.DiagnosticField.SQLSTATE) == b"22003",
                "bound integer overflow must fail before execution")
    require(server.receipts.read_bytes() == completed, "overflow changed receipts")


def changed_namespace(server):
    """A named statement parsed off the native route cannot inherit it at Execute."""
    sql = b"EXPLAIN ANALYZE SELECT s_store_sk FROM store WHERE s_store_sk < 5 AND $1 < $2"
    before = server.receipts.stat().st_size
    with connection(port_environment(server.port)) as conn:
        def path(name):
            result = conn.exec_(b"SET search_path TO " + name)
            require(result.status == pq.ExecStatus.COMMAND_OK, "failed to set path")
            require(conn.exec_(b"SHOW search_path").get_value(0, 0) == name, "wrong path")

        path(b"other")
        parsed = conn.prepare(b"other_path", sql, [23, 23])
        require(parsed.status == pq.ExecStatus.COMMAND_OK, "failed to prepare off route")
        path(b"public")
        for value in (b"2", b"2147483648"):
            result = conn.exec_prepared(b"other_path", [value, b"10"])
            require(result.status == pq.ExecStatus.FATAL_ERROR
                    and result.error_field(pq.DiagnosticField.SQLSTATE) == b"0A000",
                    "reprepare required after parameter binding mode changed")
        parsed = conn.prepare(b"public_path", sql, [23, 23])
        require(parsed.status == pq.ExecStatus.COMMAND_OK, "failed to prepare on route")
        path(b"other")
        result = conn.exec_prepared(b"public_path", [b"2", b"10"])
        require(result.status == pq.ExecStatus.FATAL_ERROR
                and result.error_field(pq.DiagnosticField.SQLSTATE) == b"0A000",
                "published parameters changed route")
    require(before == server.receipts.stat().st_size, "changed path ran query")


def refusals(server, child, sql):
    before = server.receipts.stat().st_size
    with connection(port_environment(server.port)) as conn:
        def deny(statement, state):
            result = conn.exec_(statement.encode())
            require(result.status == pq.ExecStatus.FATAL_ERROR
                    and result.error_field(pq.DiagnosticField.SQLSTATE) == state,
                    f"unexpected response for {statement[:80]}: {result.error_message[:140]!r}")

        for malformed in ("ANALYZESELECT 1 FROM store", "(ANALYZE nope) " + sql,
                          "(ANALYZE, FORMAT bogus) " + sql, "(ANALYZE, SERIALIZE bogus) " + sql):
            deny("EXPLAIN " + malformed, b"42601")
        for name in ("store", "public.store"):
            for pair in (f"{name} CROSS JOIN absent_relation", f"absent_relation CROSS JOIN {name}"):
                for prefix in ("EXPLAIN ", "EXPLAIN ANALYZE "):
                    deny(prefix + "SELECT * FROM " + pair, b"0A000")
        disabled = conn.exec_(("EXPLAIN (ANALYZE off) " + sql).encode())
        require(disabled.status == pq.ExecStatus.TUPLES_OK
                and json.loads(disabled.get_value(0, 0))["mode"] == "plan", "analyze off")
        toggle(server, child, False)
        try:
            for prefix in ("EXPLAIN ", "EXPLAIN ANALYZE "):
                deny(prefix + sql, b"42501")
        finally:
            toggle(server, child, True)
        restored = conn.exec_(("EXPLAIN " + sql).encode())
        require(restored.status == pq.ExecStatus.TUPLES_OK, "grant restoration failed")
    require(server.receipts.stat().st_size == before, "control ran query")


def run(root, output, binary, stock, scale=1):
    require(scale in (1, 10), "expected SF1 or SF10")
    output.mkdir()
    server = Server(root, output, binary, scale, stock)
    sql = "SELECT s_store_sk AS private_alias FROM store WHERE s_store_sk < 5"
    with server.running() as child:
        plan = inspect(server, sql)
        require(inspect(server, sql, True) == plan, "physical shape changed")
        require(inspect(server, sql.replace("< 5", "< 45187692")) == plan, "literal leaked")
        require(inspect(server, sql.replace("FROM store", "FROM public.store")) == plan,
                "different public alias")
        both = inspect(server, f"WITH x AS ({sql}) SELECT * FROM x UNION ALL SELECT * FROM x")
        scans = [n for n in both["nodes"] if n["operator"] == "scan"]
        require(len(scans) == 2 and all(n["hint_offered"] for n in scans), "CTE scans")
        require(any(n["operator"] == "union_all" and n["partitions"] == 2
                    for n in both["nodes"]), "missing union partitions")
        parenthesized = f"({sql}) UNION ALL {sql}"
        require(inspect(server, parenthesized) ==
                inspect(server, parenthesized, True, rows=8, offers=2), "set operation shape drift")
        for predicate, count, expected in [
            ("c_customer_sk BETWEEN 10 AND 20", 11, True),
            ("ABS(c_customer_sk) BETWEEN 10 AND 20", 11, False),
            ("c_customer_sk = 45187692", 0, True),
        ]:
            probe = "SELECT c_customer_sk FROM customer WHERE " + predicate
            profile = inspect(server, probe, True, rows=count, offers=int(expected))
            scan, = [n for n in profile["nodes"] if n["operator"] == "scan"]
            require(scan["hint_offered"] is expected, "unexpected filter offer")
        binary_portal(server, sql, plan)
        refusals(server, child, sql)
        typed_plan(server)
        changed_namespace(server)
    print("Native inspection passed including psql, binary portal and typed refusals")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture", "output", "binary", "stock"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--scale", type=int, default=1, choices=(1, 10))
    args = parser.parse_args()
    run(args.fixture, args.output, args.binary, args.stock, args.scale)
