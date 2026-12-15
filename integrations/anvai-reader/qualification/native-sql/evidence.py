"""Validation shared by the live runner and offline evidence replay."""

import csv
import datetime
import hashlib
import json
import math
from decimal import Decimal

import pglast
import pyarrow as pa
from pglast import ast
from shared_bench import check_order, sql_corpus

NULL = "__PX_NULL_a93ccf__"
TOLERANCE = 1e-9
COUNTERS = (
    "scans",
    "hinted_scans",
    "candidate_pairs",
    "fields",
    "rows_read",
    "delivered_arrow_bytes",
    "peak_reserved",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(row) for row in stream]


def key(row):
    return f"{row['suite']}.{row['id']:03}"


def statements(cases, pins):
    """The file order is fixed within each separately locked suite."""
    by_key = {}
    for suite, hashes in pins.items():
        group = [r for r in cases if r["suite"] == suite]
        if [r["id"] for r in group] != list(range(1, len(hashes) + 1)):
            raise ValueError(f"incomplete or reordered {suite}")
        if len(set(hashes)) != len(hashes):
            raise ValueError("duplicate SQL in lock")
        for row, digest in zip(group, hashes, strict=True):
            k = key(row)
            if sql_corpus.digest(row["sql"].encode()) != digest or row["sha"] != digest:
                raise ValueError(f"{k} differs from the fixed input")
            tree = pglast.parse_sql(row["sql"])
            if len(tree) != 1 or not isinstance(tree[0].stmt, ast.SelectStmt):
                raise ValueError(f"{k} requires exactly one SELECT")
            by_key[k] = row
    if not by_key or len(by_key) != len(cases):
        raise ValueError("wrong suites or duplicate statements")
    return by_key


def workload(root):
    cases = json.loads((root / "statements.json").read_bytes())
    suites = {x["suite"] for x in cases}
    if suites not in ({"h22"}, {"px99", "pg103"}):
        raise ValueError("require one complete H or DS corpus")
    lock = json.loads(sql_corpus.LOCK.read_bytes())
    return statements(
        cases, {s: lock[s] for s in ("px99", "pg103", "h22") if s in suites}
    )


def attempts_by_key(attempts, cases):
    out = {}
    for row in attempts:
        k = row["key"]
        if k in out or k not in cases or row["sha"] != cases[k]["sha"]:
            raise ValueError(f"duplicate, unexpected or unbound execution {k}")
        if not math.isfinite(row["s"]) or row["s"] < 0:
            raise ValueError(f"invalid duration {k}")
        out[k] = row
    if out.keys() != cases.keys():
        raise ValueError("missing executions")
    return out


BINDING_OUTCOMES = ("bound", "declined", "unreported")


def same_json(left, right):
    """Python equality silently accepts True for 1 and 0.0 for 0."""
    def canonical(value):
        return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))

    return canonical(left) == canonical(right)


def valid_bindings(counts, offered):
    """Each offered stream has one outcome. Binding says nothing about skipped IO."""
    return (
        isinstance(counts, dict)
        and counts.keys() == set(BINDING_OUTCOMES)
        and all(type(value) is int and value >= 0 for value in counts.values())
        and sum(counts.values()) == offered
    )


def route(row, *, require_bindings=True):
    """Classify the evidence independently of any runner-supplied verdict."""
    if row["rc"]:
        return "timeout" if row["rc"] == 124 else "error"
    evidence = row["evidence"]
    if not evidence:
        return "missing_receipt"
    if len(evidence) != 1:
        return "multiple_receipts"
    ev = evidence[0]
    if ev.get("route") != "native":
        return "fallback" if ev.get("route") else "conflict"
    if ev.get("backend") != "ProximaDB":
        return "conflict"
    receipt = ev.get("receipt", {})
    if not isinstance(receipt, dict) or any(
        type(receipt.get(k)) is not int or receipt[k] < 0 for k in COUNTERS
    ):
        return "conflict"
    if require_bindings or "filter_bindings" in receipt:
        if not valid_bindings(receipt.get("filter_bindings"), receipt["hinted_scans"]):
            return "conflict"
    scans = receipt["scans"]
    ops = receipt.get("operators", {})
    if (
        not scans
        or receipt["hinted_scans"] > scans
        or not isinstance(ops, dict)
        or ops.get("scan") != scans
        or any(type(v) is not int or v < 1 for v in ops.values())
    ):
        return "conflict"
    return "native"


def csv_rows(path):
    with path.open(newline="", encoding="utf8") as f:
        header, *rows = csv.reader(f, strict=True)
    if not header or any(len(r) != len(header) for r in rows):
        raise ValueError("result row width changed")
    return header, [[None if v == NULL else v for v in row] for row in rows]


def value(text, dtype):
    if text is None:
        return None
    if dtype.startswith(("Int", "UInt", "Decimal")):
        x = Decimal(text)
        if not x.is_finite():
            raise ValueError("invalid exact number")
        return x
    if dtype.startswith("Float"):
        return float(text)
    if dtype == "Date32":
        return datetime.date.fromisoformat(text)
    if dtype in ("Boolean", "Utf8", "Utf8View", "LargeUtf8"):
        return text
    raise ValueError(f"unsupported result type {dtype}")


def same(left, right):
    return all(
        math.isclose(a, b, rel_tol=TOLERANCE, abs_tol=TOLERANCE)
        if isinstance(a, float) and isinstance(b, float)
        else a == b
        for a, b in zip(left, right, strict=True)
    )


def order_keys(sql, header):
    """Compare the keys to the PostgreSQL sequence, allowing peer permutations."""
    order = pglast.parse_sql(sql)[0].stmt.sortClause or ()
    cols = []
    for item in order:
        expr = item.node
        if (
            isinstance(expr, ast.ColumnRef)
            and len(expr.fields) == 1
            and isinstance(expr.fields[0], ast.String)
        ):
            name = expr.fields[0].sval
            if header.count(name) != 1:
                return None
            cols.append(header.index(name))
        elif isinstance(expr, ast.A_Const) and isinstance(expr.val, ast.Integer):
            if not 1 <= expr.val.ival <= len(header):
                return None
            cols.append(expr.val.ival - 1)
        else:
            return None
    return cols


def compare_pg(sql, fields, expected, actual, connection):
    header, bottom = expected
    labels, top = actual
    if len(header) != len(labels) or len(header) != len(fields):
        return "columns"
    if len(bottom) != len(top):
        return "cardinality"
    types = [f.rsplit(":", 1)[-1] for f in fields]

    def typed(rows):
        return [
            tuple(value(s, t) for s, t in zip(row, types, strict=True)) for row in rows
        ]

    gold, observed = typed(bottom), typed(top)
    if all(same(x, y) for x, y in zip(gold, observed, strict=True)):
        return "match"

    # Keep duplicates and NULLs. Group exact values before comparing any floats.
    def sort_key(row):
        exact = tuple((v is not None, None if isinstance(v, float) else v) for v in row)
        return exact, tuple(v for v in row if isinstance(v, float))

    if not all(
        same(x, y)
        for x, y in zip(
            sorted(gold, key=sort_key), sorted(observed, key=sort_key), strict=True
        )
    ):
        return "values"
    cols = order_keys(sql, header)
    if cols is not None:
        for left, right in zip(gold, observed, strict=True):
            if not same([left[i] for i in cols], [right[i] for i in cols]):
                return "order"
        return "match"
    # Expression ordering is evaluated only over the collected result rows.
    if connection is None:
        return "order_unverified"
    schema = pa.schema(
        [
            pa.field(name, pa.array([row[i] for row in observed]).type)
            for i, name in enumerate(header)
        ]
    )
    _, error = check_order(connection, sql, schema, observed)
    return "order" if error else "match"
