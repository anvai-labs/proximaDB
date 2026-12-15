"""Supplement the psql run with isolated extended-protocol parity checks."""

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from evidence import route, sha
from pg_schema import connection, postgres
from psycopg import pq
from runner import Server, append, fresh, port_environment, require, write_json

from report import check_sql


@dataclass(frozen=True)
class Case:
    name: str
    expr: str
    oids: tuple = ()
    values: tuple = ()
    formats: tuple = ()
    binary: bool = False
    expected_error: str = ""
    table: str = "date_dim"
    unaliased: bool = False

    def sql(self):
        projection = self.expr if self.unaliased else f"{self.expr} AS v"
        return f"SELECT {projection} FROM {self.table} WHERE d_date_sk = 2450815"


def cases():
    ratio = "CAST(5 AS DECIMAL(7,2)) / $1"
    numeric = bytes.fromhex("0002000040000004000c0d48")
    yield Case("bigint", ratio, (20,), ((3).to_bytes(8, "big"),), (1,))
    yield Case("textbigint", ratio, (20,), (b"3",))
    yield Case("nullbig", ratio, (20,), (None,))
    yield Case("binarynum", "$1", (1700,), (numeric,), (1,), True)
    yield Case("textnum", "$1", (1700,), (b"-12.3400",))
    yield Case("varchar", "$1", (1043,), (b"abc",), unaliased=True)
    yield Case("varchar_inferred", "$1::varchar", (), (b"abc",))
    yield Case("varchar_nullif", "nullif($1,$1)", (1043,), (b"abc",))
    yield Case("positive_infinity", "$1", (701,), (b"Infinity",))
    yield Case("negative_infinity", "$1", (700,), (b"-Infinity",))
    yield Case("float_overflow", "'1e308'::float8 * 2::float8", expected_error="22003")
    yield Case(
        "float_underflow", "'1e-308'::float8 * '1e-308'::float8", expected_error="22003"
    )
    yield Case("trunc_scale", "trunc(2.5000,2)::text")
    yield Case("trunc_integral", "trunc(2.5,0)", binary=True)
    yield Case("case_scale", "(CASE WHEN d_date_sk=1 THEN 1.00 ELSE 2.0 END)::text")
    yield Case("coalesce_scale", "coalesce(2.0,1.00)")
    yield Case(
        "selected_scale",
        "v::text",
        table="(SELECT d_date_sk,CASE WHEN d_date_sk=1 THEN 1.00 ELSE 2.0 END AS v FROM date_dim) q",
    )
    yield Case(
        "window_varchar", "first_value(d_date_sk::varchar) OVER (ORDER BY d_date_sk)"
    )
    yield Case("varchar_greatest", "greatest('x'::varchar,'y'::varchar)")
    yield Case("float_zero_nullif", "nullif('-0'::float8,0::float8) IS NULL")
    yield Case(
        "float_zero_case", "CASE '-0'::float8 WHEN 0::float8 THEN true ELSE false END"
    )
    yield Case(
        "varchar_nested",
        "v",
        (1043,),
        (b"abc",),
        table="(SELECT d_date_sk,$1 AS v FROM date_dim) q",
    )
    yield Case(
        "varchar_union",
        "v",
        (1043,),
        (b"abc",),
        table="(SELECT d_date_sk,$1 AS v FROM date_dim UNION ALL SELECT d_date_sk,$1 AS v FROM date_dim WHERE false) q",
    )
    yield Case(
        "varchar_case",
        "CASE WHEN d_date_sk>0 THEN $1 ELSE $2 END",
        (1043, 1043),
        (b"abc", b"xyz"),
    )
    yield Case("varchar_coalesce", "coalesce($1,$2)", (1043, 1043), (None, b"abc"))
    yield Case("numeric_binary_scale", "5.0/3", binary=True)
    yield Case("numeric_scale", "5.0/3")
    yield Case("numeric_concat", "concat(5.0/3,'x')")
    yield Case("numeric_pipe", "(5.0/3)||'x'")
    yield Case("round_integral", "round(d_date_sk)")
    yield Case("round_integer_scale", "round(2,2)")
    yield Case("round_binary_scale", "round(2,2)", binary=True)
    yield Case("round_fraction_scale", "round(2.5,2)")
    yield Case("trunc_fraction_scale", "trunc(2.5,2)", binary=True)
    yield Case(
        "avg_division_scale",
        "(SELECT avg((d_date_sk-2450810)::numeric/3) FROM date_dim WHERE d_date_sk=2450815)",
    )
    yield Case("nan_equality", "'NaN'::float8 = '-NaN'::float8")
    yield Case(
        "nan_distinct",
        "(SELECT count(DISTINCT CASE WHEN d_date_sk=2450815 THEN 'NaN'::float8 ELSE '-NaN'::float8 END) FROM date_dim)",
    )
    derived = "(SELECT (d_date_sk-2450810)::numeric/3 AS x FROM date_dim WHERE d_date_sk IN (2450815,2450816)) q"
    yield Case(
        "decimal_join",
        f"(SELECT count(y) FROM {derived} JOIN (SELECT '1.6666666666666667'::text AS y FROM date_dim LIMIT 1) r ON x::text=y)",
    )
    yield Case(
        "decimal_group",
        f"(SELECT count(*) FROM (SELECT count(*) FROM {derived} GROUP BY (x/3)=0.55555555555555556667) g)",
    )
    yield Case(
        "varchar_casts",
        "$1::text AS a,$2::varchar AS b,($1) AS c",
        (1043, 25),
        (b"word", b"text"),
        binary=True,
        unaliased=True,
    )
    for oid, value in [
        (21, b"-32769"),
        (23, b"2147483648"),
        (20, b"9223372036854775808"),
    ]:
        yield Case(f"overflow_{oid}", "$1", (oid,), (value,), expected_error="22003")
    yield Case("decimal_text", "(5.0/3)::text")
    yield Case("fractional_seconds", "date_part('second', interval '1.25 seconds')")
    yield Case("float_round", "round(2.5::double precision)")
    yield Case(
        "distinct_keys",
        "(SELECT COUNT(DISTINCT CASE WHEN d_date_sk = 2450815 THEN -0.0::float8 "
        "ELSE 0.0::float8 END) FROM date_dim WHERE d_date_sk IN (2450815,2450816))",
    )
    yield Case(
        "average_scale",
        "(SELECT avg(v::numeric / 3) FROM (SELECT d_date_sk - 2450814 AS v "
        "FROM date_dim WHERE d_date_sk IN (2450815,2450816) UNION ALL "
        "SELECT 4 FROM date_dim WHERE d_date_sk = 2450815) q)",
    )
    yield Case("binout", "CAST(-12.3400 AS DECIMAL(7,4))", binary=True)
    yield Case("qualified", "d_date_sk", table="public.date_dim")
    yield Case("param_name", "$1", (23,), (b"3",), binary=True, unaliased=True)
    yield Case(
        "around_star",
        "$1,d.*,$2",
        (23, 23),
        (b"3", b"4"),
        binary=True,
        table="(SELECT d_date_sk FROM public.date_dim) d",
        unaliased=True,
    )
    yield Case(
        "same_type",
        "$1,$2",
        (23, 23),
        (b"1", b"2"),
        binary=True,
        table="public.date_dim",
        unaliased=True,
    )
    yield Case(
        "equal_values", "$1,$2", (23, 23), (b"7", b"7"), binary=True, unaliased=True
    )
    yield Case(
        "minus_overflow",
        "-(d_date_sk-2450815+'-9223372036854775808'::bigint)",
        expected_error="22003",
    )
    for kind, oid in [("missing", ()), ("unspecified", (0,)), ("known", (1700,))]:
        yield Case(
            "compare_" + kind, "CAST(1.00 AS DECIMAL(8,2)) = $1", oid, (b"1.001",)
        )
        yield Case("precision_" + kind, "$1::numeric", oid, (b"1.23456789123456789",))
    yield Case("bad_text", "$1::bigint", (20,), (b"z",), expected_error="22P02")
    yield Case(
        "short_binary", "$1::bigint", (20,), (b"z",), (1,), expected_error="08P01"
    )
    yield Case(
        "long_binary",
        "$1::bigint",
        (20,),
        (b"000000000",),
        (1,),
        expected_error="22P03",
    )
    yield Case("missing_bind", "$1::bigint", (20,), (), expected_error="08P01")
    yield Case("extra_bind", "d_date_sk", (), (b"1",), expected_error="08P01")
    yield Case("zero_divisor", "d_date_sk / $1", (20,), (b"0",), expected_error="22012")
    yield Case(
        "overflow",
        "d_date_sk + $1",
        (20,),
        (b"9223372036854775807",),
        expected_error="22003",
    )
    yield Case(
        "cardinality",
        "(SELECT d_date_sk FROM date_dim WHERE d_date_sk IN (2450815,2450816))",
        expected_error="21000",
    )


def details(result):
    return {
        "names": [result.fname(i).decode() for i in range(result.nfields)],
        "types": [result.ftype(i) for i in range(result.nfields)],
    }


def error(result, step):
    return {
        "step": step,
        "state": (result.error_field(pq.DiagnosticField.SQLSTATE) or b"").decode(),
        "why": result.error_message.decode(errors="replace")[:200],
    }


def prepare(conn, case):
    name = case.name.encode()
    res = conn.prepare(name, case.sql().encode(), case.oids)
    if res.status != pq.ExecStatus.COMMAND_OK:
        return error(res, "Parse")
    res = conn.describe_prepared(name)
    if res.status != pq.ExecStatus.COMMAND_OK:
        return error(res, "Describe")
    return {
        "descriptor": details(res),
        "params": [res.param_type(i) for i in range(res.nparams)],
    }


def execute(conn, case):
    res = conn.exec_prepared(
        case.name.encode(), case.values, case.formats or None, int(case.binary)
    )
    if res.status != pq.ExecStatus.TUPLES_OK:
        return error(res, "Bind/Execute")
    values = []
    for i in range(res.ntuples):
        for j in range(res.nfields):
            value = res.get_value(i, j)
            if value is not None:
                value = value.hex() if case.binary else value.decode()
            values.append(value)
    return {
        "result": details(res),
        "values": values,
        "format": [res.fformat(i) for i in range(res.nfields)],
    }


def query(conn, case):
    entry = prepare(conn, case)
    if "state" not in entry:
        entry.update(execute(conn, case))
    return entry


def agrees(case, ref, got, receipts):
    if case.expected_error:
        return (
            not receipts
            and ref.get("state") == case.expected_error == got.get("state")
            and ref["step"] == got["step"] == "Bind/Execute"
        )
    if route({"rc": 0, "evidence": receipts}) != "native":
        return False
    # Bound SQL includes typed literals. For statements without parameters
    # the host must have completed exactly the prepared text.
    if not case.values and not case.oids:
        check_sql(case.sql(), receipts[0])
    if (
        "state" in ref
        or "state" in got
        or ref["params"] != got["params"]
        or not (
            ref["descriptor"] == got["descriptor"] == ref["result"] == got["result"]
        )
        or ref["format"] != got["format"]
        or not ref["result"]["types"]
        or len(ref["values"]) != len(ref["result"]["types"])
        or len(got["values"]) != len(ref["result"]["types"])
    ):
        return False
    return ref["values"] == got["values"]


def reference(stock, out):
    with postgres(stock, out) as (env, _), connection(env) as conn:
        for sql in [
            b"CREATE TABLE date_dim(d_date_sk bigint)",
            b"INSERT INTO date_dim VALUES (2450815),(2450816)",
        ]:
            state = conn.exec_(sql)
            require(state.status == pq.ExecStatus.COMMAND_OK, "PostgreSQL setup failed")
        return {c.name: query(conn, c) for c in cases()}


def toggle(server, child, granted):
    change_grant(server, child, b"on" if granted else b"off")


def change_grant(server, child, command):
    path = server.path / "server.out"
    marker = b"GRANT_CHANGED"
    n = path.read_bytes().count(marker)
    child.stdin.write(command + b"\n")
    child.stdin.flush()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if path.read_bytes().count(marker) == n + 1:
            return
        time.sleep(0.025)
    raise TimeoutError("no local grant acknowledgment")


def revoked(server, child, conn, log):
    case = Case("live_grant", "d_date_sk")
    desc = prepare(conn, case)
    require("descriptor" in desc, "expected authorized prepared query")
    log.seek(0, 2)
    toggle(server, child, False)
    try:
        denied = execute(conn, case)
    finally:
        toggle(server, child, True)
    require(
        denied.get("state") == "42501" and not log.readlines(),
        "revocation needs permission denial",
    )
    success = execute(conn, case)
    rows = [json.loads(line) for line in log]
    require(
        success.get("values") == ["2450815"]
        and route({"rc": 0, "evidence": rows}) == "native",
        "grant restoration did not recover native access",
    )
    check_sql(case.sql(), rows[0])
    write_json(
        server.path / "revoke.json",
        {"denied": denied, "restored": success, "receipts": rows},
    )
    print(
        "prepared handle across revocation and restoration",
        denied["state"],
        "pass",
        flush=True,
    )


def unsupported(conn, log, out):
    # This host declines these shapes at Parse. A NoData description
    # would lose the typed route when the same handle is later bound.
    for case in (
        Case("unsupported_timestamp", "$1", (1114,), unaliased=True),
        Case("unsupported_stats", "stddev(DISTINCT d_date_sk) OVER ()"),
        Case("unsupported_caret", "2 ^ 3"),
        Case(
            "unsupported_interval_precision",
            "date_part('second',interval '59.9999997 seconds')",
        ),
        Case("unsupported_scale", "greatest(5.0/3,5.0/3)/3"),
        Case("unsupported_window_distinct", "count(DISTINCT d_date_sk) OVER ()"),
        Case("unsupported_time", "time '16:42:01.125'"),
        Case("unsupported_interval", "interval '1.23 seconds'"),
        Case("unsupported_timezone", "date_trunc('day', date '2020-01-01')"),
        Case("unsupported_date_hour", "extract(hour from date '2020-01-01')"),
        Case("unsupported_untyped_lag", "lag('abc') over(order by d_date_sk)"),
        Case(
            "unsupported_short_interval",
            "date_part('second',interval '0.9999 milliseconds')",
        ),
    ):
        log.seek(0, 2)
        result = prepare(conn, case)
        require(
            result.get("step") == "Parse"
            and result.get("state") == "0A000"
            and not log.readlines(),
            f"{case.name} lost the published route at Parse",
        )
        append(out / "declined.jsonl", {"name": case.name, "native": result})
        print(case.name, result["state"], "pass", flush=True)


def controls(fixture, out, binary, stock):
    fresh(out)
    server = Server(fixture, out, binary, 1, stock)
    write_json(
        out / "identity.json",
        {"program": sha(server.binary), "assignments": sha(server.pins)},
    )
    ref = reference(stock, out)
    verdicts = []
    with (
        server.running() as child,
        connection(port_environment(server.port)) as conn,
        server.receipts.open("rb") as log,
    ):
        for case in cases():
            log.seek(0, 2)
            got = query(conn, case)
            entries = [json.loads(line) for line in log]
            good = agrees(case, ref[case.name], got, entries)
            row = {
                "name": case.name,
                "sql": case.sql(),
                "stock": ref[case.name],
                "native": got,
                "receipts": entries,
                "ok": good,
            }
            append(out / "controls.jsonl", row)
            print(
                case.name,
                "pass" if good else "failed",
                got.get("state", ""),
                flush=True,
            )
            verdicts.append(good)
        revoked(server, child, conn, log)
        unsupported(conn, log, out)
    print("controls", sum(verdicts), "of", len(verdicts), flush=True)
    return all(verdicts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["fixture", "output", "binary", "stock"]:
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    sys.exit(0 if controls(args.fixture, args.output, args.binary, args.stock) else 1)
