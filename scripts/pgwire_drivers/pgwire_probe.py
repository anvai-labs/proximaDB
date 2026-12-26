#!/usr/bin/env python3
"""Raw PostgreSQL frontend-protocol probe for the driver-compatibility matrix.

No driver and no third-party package: this speaks the wire protocol itself so
that it reads exactly what a driver reads — the ParameterStatus messages at
startup, the ParameterDescription OIDs a Parse/Describe reports for `$N`
parameters the client did not type, whether Describe answers NoData or a
RowDescription, and the SQLSTATE of a refused Bind or Execute.

Two servers answer the same case list (one of them PostgreSQL 19.0, the
oracle), each run writes a JSON document, and `--compare` diffs them:

    python3 pgwire_probe.py --port 55432 --user postgres --json pg.json
    python3 pgwire_probe.py --port 5433 --json proximadb.json
    python3 pgwire_probe.py --compare pg.json proximadb.json

A case compares equal when the server reports the same ParameterDescription
OIDs for every statement, the same Describe kinds, and the same SQLSTATE (or
success) for every Bind/Execute. Result values are recorded for the eye but
not compared: how a cell is rendered (float and timestamp text) is a
separate concern from the protocol answers compared here.

Usage:
    pgwire_probe.py [--host H] [--port P] [--user U] [--database D] [--json OUT]
    pgwire_probe.py --compare ORACLE.json OTHER.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import socket
import struct
import sys
import uuid as uuid_module
from typing import Any

PROTOCOL_3_0 = 196608

OID_BOOL = 16
OID_BYTEA = 17
OID_INT8 = 20
OID_INT2 = 21
OID_INT4 = 23
OID_TEXT = 25
OID_FLOAT4 = 700
OID_FLOAT8 = 701
OID_VARCHAR = 1043
OID_DATE = 1082
OID_TIME = 1083
OID_TIMESTAMP = 1114
OID_TIMESTAMPTZ = 1184
OID_NUMERIC = 1700
OID_UUID = 2950
OID_JSONB = 3802
OID_UNKNOWN = 0

TABLE = "probe_types"
CREATE_TABLE = (
    f"CREATE TABLE {TABLE} (id INT PRIMARY KEY, big BIGINT, fl DOUBLE PRECISION, "
    "flag BOOLEAN, name TEXT, ts TIMESTAMP, u UUID)"
)
INSERT_ALL = (
    f"INSERT INTO {TABLE} (id, big, fl, flag, name, ts, u) "
    "VALUES ($1, $2, $3, $4, $5, $6, $7)"
)


class WireError(Exception):
    """The server refused something at the protocol level."""


class Conn:
    """One frontend connection: startup, then request/response by message."""

    def __init__(self, host: str, port: int, user: str, database: str) -> None:
        self.sock = socket.create_connection((host, port), timeout=60)
        body = struct.pack(">i", PROTOCOL_3_0)
        body += f"user\0{user}\0database\0{database}\0\0".encode()
        self.sock.sendall(struct.pack(">i", len(body) + 4) + body)
        self.startup = self.read_until_ready()
        auth = [body for tag, body in self.startup if tag == "R"]
        if not auth or struct.unpack(">i", auth[0])[0] != 0:
            raise WireError(f"startup refused: {self.startup}")
        self.parameter_status: dict[str, str] = {}
        for tag, body in self.startup:
            if tag == "S":
                name, at = read_cstr(body, 0)
                value, _ = read_cstr(body, at)
                self.parameter_status[name] = value

    def close(self) -> None:
        try:
            self.sock.sendall(b"X" + struct.pack(">i", 4))
        except OSError:
            pass
        self.sock.close()

    def send(self, tag: str, body: bytes) -> None:
        self.sock.sendall(tag.encode() + struct.pack(">i", len(body) + 4) + body)

    def read_message(self) -> tuple[str, bytes]:
        head = recv_exact(self.sock, 5)
        tag = chr(head[0])
        (length,) = struct.unpack(">i", head[1:5])
        return tag, recv_exact(self.sock, length - 4)

    def read_until_ready(self) -> list[tuple[str, bytes]]:
        messages: list[tuple[str, bytes]] = []
        while True:
            tag, body = self.read_message()
            messages.append((tag, body))
            if tag == "Z":
                return messages

    def simple(self, sql: str) -> list[tuple[str, bytes]]:
        self.send("Q", sql.encode() + b"\0")
        return self.read_until_ready()


def recv_exact(sock: socket.socket, n: int) -> bytes:
    data = bytearray()
    while len(data) < n:
        chunk = sock.recv(n - len(data))
        if not chunk:
            raise WireError("connection closed by server")
        data.extend(chunk)
    return bytes(data)


def cstr(text: str) -> bytes:
    return text.encode() + b"\0"


def read_cstr(body: bytes, at: int) -> tuple[str, int]:
    end = body.index(0, at)
    return body[at:end].decode("utf-8", "replace"), end + 1


def parse(name: str, sql: str, oids: list[int]) -> tuple[str, bytes]:
    body = cstr(name) + cstr(sql) + struct.pack(">h", len(oids))
    for oid in oids:
        body += struct.pack(">i", oid)
    return "P", body


def describe(kind: str, name: str = "") -> tuple[str, bytes]:
    return "D", kind.encode() + cstr(name)


def bind(
    portal: str,
    statement: str,
    values: list[bytes | None],
    param_format: int,
    result_format: int = 0,
) -> tuple[str, bytes]:
    body = cstr(portal) + cstr(statement)
    body += struct.pack(">h", 1) + struct.pack(">h", param_format)
    body += struct.pack(">h", len(values))
    for value in values:
        if value is None:
            body += struct.pack(">i", -1)
        else:
            body += struct.pack(">i", len(value)) + value
    body += struct.pack(">h", 1) + struct.pack(">h", result_format)
    return "B", body


def execute(portal: str = "", max_rows: int = 0) -> tuple[str, bytes]:
    return "E", cstr(portal) + struct.pack(">i", max_rows)


SYNC: tuple[str, bytes] = ("S", b"")


def error_code(messages: list[tuple[str, bytes]]) -> str | None:
    for tag, body in messages:
        if tag == "E":
            at = 0
            code = None
            message = None
            while body[at] != 0:
                field = chr(body[at])
                text, at = read_cstr(body, at + 1)
                if field == "C":
                    code = text
                elif field == "M":
                    message = text
            return f"{code}: {message}"
    return None


def parameter_oids(messages: list[tuple[str, bytes]]) -> list[int]:
    for tag, body in messages:
        if tag == "t":
            (count,) = struct.unpack(">h", body[:2])
            return list(struct.unpack(">" + "i" * count, body[2 : 2 + 4 * count]))
    return []


def describe_kinds(messages: list[tuple[str, bytes]]) -> list[str]:
    kinds = []
    for tag, body in messages:
        if tag == "T":
            (count,) = struct.unpack(">h", body[:2])
            kinds.append(f"T{count}")
        elif tag == "n":
            kinds.append("n")
    return kinds


def row_descriptions(messages: list[tuple[str, bytes]]) -> list[list[tuple[str, int]]]:
    rows = []
    for tag, body in messages:
        if tag != "T":
            continue
        (count,) = struct.unpack(">h", body[:2])
        at = 2
        fields = []
        for _ in range(count):
            name, at = read_cstr(body, at)
            # table OID (4), column number (2), type OID (4), size (2), modifier (4), format (2)
            (oid,) = struct.unpack(">i", body[at + 6 : at + 10])
            at += 18
            fields.append((name, oid))
        rows.append(fields)
    return rows


def data_rows(messages: list[tuple[str, bytes]]) -> list[list[bytes | None]]:
    rows = []
    for tag, body in messages:
        if tag != "D":
            continue
        (count,) = struct.unpack(">h", body[:2])
        at = 2
        cells: list[bytes | None] = []
        for _ in range(count):
            (length,) = struct.unpack(">i", body[at : at + 4])
            at += 4
            if length < 0:
                cells.append(None)
            else:
                cells.append(body[at : at + length])
                at += length
        rows.append(cells)
    return rows


def command_tags(messages: list[tuple[str, bytes]]) -> list[str]:
    return [read_cstr(body, 0)[0] for tag, body in messages if tag == "C"]


def tags(messages: list[tuple[str, bytes]]) -> list[str]:
    return [tag for tag, _ in messages]


def describe_statement(conn: Conn, sql: str, oids: list[int] | None = None) -> dict[str, Any]:
    """Parse + Describe(statement) + Sync: the parameter OIDs and the Describe answer."""
    conn.send(*parse("", sql, oids or []))
    conn.send(*describe("S"))
    conn.send(*SYNC)
    messages = conn.read_until_ready()
    described = row_descriptions(messages)
    return {
        "oids": parameter_oids(messages),
        "describe": describe_kinds(messages),
        "error": error_code(messages),
        "columns": [[name for name, _ in row] for row in described],
        "column_oids": [[oid for _, oid in row] for row in described],
    }


def bind_execute(conn: Conn, sql: str, values: list[bytes | None], fmt: int) -> dict[str, Any]:
    """Parse + Bind + Describe(portal) + Execute + Sync on the unnamed statement."""
    conn.send(*parse("", sql, []))
    conn.send(*bind("", "", values, fmt))
    conn.send(*describe("P"))
    conn.send(*execute())
    conn.send(*SYNC)
    messages = conn.read_until_ready()
    rows = data_rows(messages)
    return {
        "oids": parameter_oids(messages),
        "describe": describe_kinds(messages),
        "error": error_code(messages),
        "tags": command_tags(messages),
        "rows": [[None if c is None else c.decode("utf-8", "replace") for c in row] for row in rows],
    }


# --- binary encodings of the matrix values, as drivers send them -------------
# (PostgreSQL binary representations).


def binary(value: Any, oid: int) -> bytes:
    if oid == OID_INT4:
        return struct.pack(">i", value)
    if oid == OID_INT8:
        return struct.pack(">q", value)
    if oid == OID_FLOAT8:
        return struct.pack(">d", value)
    if oid == OID_BOOL:
        return b"\x01" if value else b"\x00"
    if oid == OID_TEXT:
        return value.encode()
    if oid == OID_TIMESTAMP:
        epoch = dt.datetime(2000, 1, 1)
        delta = dt.datetime.strptime(value, "%Y-%m-%d %H:%M:%S") - epoch
        return struct.pack(">q", delta // dt.timedelta(microseconds=1))
    if oid == OID_UUID:
        return uuid_module.UUID(value).bytes
    if oid == OID_BYTEA:
        return value
    raise ValueError(oid)


# --- the matrix ---------------------------------------------------------------

TYPES: list[tuple[str, int, Any, str]] = [
    # name, OID, binary value, text value
    ("integer", OID_INT4, 7, "7"),
    ("bigint", OID_INT8, 5000000000, "5000000000"),
    ("float", OID_FLOAT8, 2.5, "2.5"),
    ("boolean", OID_BOOL, True, "true"),
    ("text", OID_TEXT, "héllo wörld 日本語", "héllo wörld 日本語"),
    ("timestamp", OID_TIMESTAMP, "2024-01-02 03:04:05", "2024-01-02 03:04:05"),
    ("uuid", OID_UUID, "6f9097c1-4c5a-4b9f-8a6e-2d3f1b0c9e11", "6f9097c1-4c5a-4b9f-8a6e-2d3f1b0c9e11"),
    ("bytes", OID_BYTEA, b"\x00\x01\xff NUL-free", "\\x0001ff204e554c2d66726565"),
]

CASTS: dict[str, str] = {
    "integer": "int4",
    "bigint": "bigint",
    "float": "float8",
    "boolean": "boolean",
    "text": "text",
    "timestamp": "timestamp",
    "uuid": "uuid",
    "bytes": "bytea",
}

COLUMN_OF: dict[str, str] = {
    "integer": "id",
    "bigint": "big",
    "float": "fl",
    "boolean": "flag",
    "text": "name",
    "timestamp": "ts",
    "uuid": "u",
    # ProximaDB's CREATE TABLE refuses a BYTEA column: bytes are exercised
    # through the SELECT shapes only.
}


def type_cases() -> list[dict[str, Any]]:
    """Each type through each shape; `oid` is the type the value is encoded as."""
    cases: list[dict[str, Any]] = []
    for name, oid, binary_value, text_value in TYPES:
        cast = CASTS[name]
        shapes = [
            ("select_param", "SELECT $1"),
            ("select_cast", f"SELECT $1::{cast}"),
            ("select_one_plus_param", "SELECT 1 + $1"),
            ("select_one_plus_cast", f"SELECT 1 + $1::{cast}"),
            ("select_param_plus_one", "SELECT $1 + 1"),
        ]
        if name in COLUMN_OF:
            column = COLUMN_OF[name]
            shapes += [
                ("where_column_eq", f"SELECT id FROM {TABLE} WHERE {column} = $1"),
                ("where_column_eq_cast", f"SELECT id FROM {TABLE} WHERE {column} = $1::{cast}"),
                ("where_id_eq", f"SELECT id FROM {TABLE} WHERE id = $1"),
                ("where_id_eq_cast", f"SELECT id FROM {TABLE} WHERE id = $1::{cast}"),
                ("where_id_gt_order", f"SELECT id FROM {TABLE} WHERE id > $1 ORDER BY id"),
                ("where_id_gt_cast_order", f"SELECT id FROM {TABLE} WHERE id > $1::{cast} ORDER BY id"),
            ]
        for shape, sql in shapes:
            cases.append(
                {
                    "name": f"{shape}:{name}",
                    "sql": sql,
                    "oid": oid,
                    "text_value": text_value,
                    "binary_value": binary_value,
                }
            )
    for suffix, value in (
        ("quote", "O'Reilly \"x\" \\ it's"),
        ("multibyte", "héllo wörld 日本語 🙂"),
    ):
        for shape, sql in (("cast", "SELECT $1::text"), ("untyped", "SELECT $1")):
            cases.append(
                {
                    "name": f"{shape}:{suffix}",
                    "sql": sql,
                    "oid": OID_TEXT,
                    "text_value": value,
                    "binary_value": value,
                }
            )
    cases += [
        {"name": "plus:two_params", "sql": "SELECT $1 + $2", "oid": OID_INT4, "text_value": "1", "binary_value": 1},
        {"name": "insert:all_columns", "sql": INSERT_ALL},
        {"name": "insert:two_columns", "sql": f"INSERT INTO {TABLE} (id, name) VALUES ($1, $2)"},
        {"name": "insert:returning", "sql": f"INSERT INTO {TABLE} (id, name) VALUES ($1, $2) RETURNING id, name"},
        {"name": "update:set_and_where", "sql": f"UPDATE {TABLE} SET name = $1, big = $2 WHERE id = $3"},
        {"name": "delete:where", "sql": f"DELETE FROM {TABLE} WHERE id = $1"},
        # A negative parameter written after a minus: `0-(-5)` is 5, so the
        # seed row (big 10) passes and the id picks nothing: `DELETE 0`. A
        # server that writes the value as `0--5` opens a comment, drops the
        # `AND id = $2`, and deletes the seed row.
        {"name": "delete:after_minus", "sql": f"DELETE FROM {TABLE} WHERE big > 0-$1 AND id = $2"},
    ]
    return cases


def execute_matrix(conn: Conn) -> list[dict[str, Any]]:
    """Describe each case, then bind it the way a driver that encodes by the
    reported OID would: the value in its own type's binary form when the server
    reported that type, as UTF-8 when it reported text for a text value, and
    not at all when no encoder exists (what asyncpg and pgx refuse client-side)."""
    results = []
    for case in type_cases():
        entry: dict[str, Any] = {"name": case["name"], "sql": case["sql"]}
        described = describe_statement(conn, case["sql"])
        entry["oids"] = described["oids"]
        entry["describe"] = described["describe"]
        entry["parse_error"] = described["error"]
        entry["columns"] = described["column_oids"]
        if "oid" in case and described["error"] is None:
            for fmt, label in ((0, "text"), (1, "binary")):
                if described["oids"] == [case["oid"]]:
                    if fmt == 1:
                        value = case["binary_value"]
                        if not isinstance(value, (bytes, bytearray)):
                            value = binary(value, case["oid"])
                    else:
                        value = str(case["text_value"]).encode()
                elif described["oids"] == [OID_TEXT] and isinstance(case["binary_value"], str):
                    value = case["binary_value"].encode()
                else:
                    entry[label] = {"skipped": f"no encoder for {case['name'].rsplit(':', 1)[-1]} as OID {described['oids']}"}
                    continue
                entry[label] = bind_execute(conn, case["sql"], [value], fmt)
        results.append(entry)
    return results


def inference_cases() -> list[dict[str, Any]]:
    """Parse/Describe only: PostgreSQL's parameter OIDs (or SQLSTATE) for each statement.
    `declared` is the OID list a Parse message may carry."""
    cast: list[tuple[str, str]] = [
        ("int4", "SELECT $1::int4"),
        ("int", "SELECT $1::int"),
        ("integer", "SELECT $1::integer"),
        ("int2", "SELECT $1::int2"),
        ("smallint", "SELECT $1::smallint"),
        ("int8", "SELECT $1::int8"),
        ("bigint", "SELECT $1::bigint"),
        ("float4", "SELECT $1::float4"),
        ("real", "SELECT $1::real"),
        ("float8", "SELECT $1::float8"),
        ("double", "SELECT $1::double precision"),
        ("numeric", "SELECT $1::numeric"),
        ("decimal", "SELECT $1::decimal"),
        ("bool", "SELECT $1::bool"),
        ("boolean", "SELECT $1::boolean"),
        ("text", "SELECT $1::text"),
        ("varchar", "SELECT $1::varchar"),
        ("varchar_len", "SELECT $1::varchar(10)"),
        ("char", "SELECT $1::char"),
        ("bpchar", "SELECT $1::bpchar"),
        ("timestamp", "SELECT $1::timestamp"),
        ("timestamptz", "SELECT $1::timestamptz"),
        ("date", "SELECT $1::date"),
        ("time", "SELECT $1::time"),
        ("uuid", "SELECT $1::uuid"),
        ("bytea", "SELECT $1::bytea"),
        ("json", "SELECT $1::json"),
        ("jsonb", "SELECT $1::jsonb"),
        ("function", "SELECT CAST($1 AS integer)"),
        ("function_varchar", "SELECT CAST($1 AS varchar(5))"),
        ("repeat_same", "SELECT $1::int4, $1::integer"),
        ("repeat_conflict", "SELECT $1::int4, $1::text"),
        ("repeat_conflict_widths", "SELECT $1::int4, $1::int8"),
        ("then_bare", "SELECT $1::int4, $1"),
        ("into_column", f"INSERT INTO {TABLE} (id, name) VALUES ($1::int4, $2)"),
        ("into_column_conflict", f"INSERT INTO {TABLE} (id, name) VALUES ($1::text, $2)"),
        ("into_column_wider", f"INSERT INTO {TABLE} (id) VALUES ($1::bigint)"),
    ]
    cases: list[dict[str, Any]] = [{"name": f"cast_{n}", "sql": s} for n, s in cast]
    plain: list[tuple[str, str]] = [
        ("bare", "SELECT $1"),
        ("bare_two", "SELECT $1, $2"),
        ("bare_repeat", "SELECT $1, $1"),
        ("bare_then_cast", "SELECT $1, $1::int4"),
        ("bare_then_plus", "SELECT $1, $1 + 1"),
        ("plus_then_bare", "SELECT $1 + 1, $1"),
        ("cast_then_plus", "SELECT $1::int4, $1 + 1"),
        ("bare_other_cast_bare", "SELECT $1, $2::int4, $1"),
        ("paren_bare_then_cast", "SELECT ($1), $1::int4"),
        ("bare_is_null", "SELECT $1 IS NULL"),
        ("bare_is_not_null", "SELECT $1 IS NOT NULL"),
        ("plus_int", "SELECT 1 + $1"),
        ("plus_int_reverse", "SELECT $1 + 1"),
        ("plus_decimal", "SELECT $1 + 1.5"),
        ("plus_decimal_int", "SELECT $1 + 1.0"),
        ("plus_scientific", "SELECT $1 + 1e0"),
        ("plus_bigint", "SELECT $1 + 1::bigint"),
        ("plus_int2", "SELECT $1 + 1::int2"),
        ("plus_string", "SELECT $1 + '1'"),
        ("plus_param", "SELECT $1 + $2"),
        ("plus_param_cast", "SELECT $1 + $2::int4"),
        ("plus_param_then_cast", "SELECT $1 + $2, $1::int4"),
        ("plus_int2_int4", "SELECT $1::int2 + 1"),
        ("minus_int", "SELECT $1 - 1"),
        ("times_int", "SELECT $1 * 2"),
        ("divide_int", "SELECT $1 / 2"),
        ("modulo_int", "SELECT $1 % 2"),
        ("negate", "SELECT - $1"),
        ("eq_int", "SELECT $1 = 1"),
        ("eq_string", "SELECT $1 = 'x'"),
        ("eq_bool", "SELECT $1 = true"),
        ("eq_decimal", "SELECT $1 = 1.5"),
        ("eq_bigint", "SELECT $1 = 1::bigint"),
        ("eq_reverse", "SELECT 1 = $1"),
        ("eq_param", "SELECT $1 = $2"),
        ("eq_then_eq_other", "SELECT $1 = 1, $1 = 'x'"),
        ("eq_str_then_eq_int", "SELECT $1 = 'x', $1 = 1"),
        ("ne_int", "SELECT $1 <> 2"),
        ("ne_bang", "SELECT $1 != 2"),
        ("lt_int", "SELECT $1 < 5"),
        ("gt_string", "SELECT $1 > 'a'"),
        ("eq_now", "SELECT $1 = now()"),
        ("lt_now", "SELECT $1 < now()"),
        ("eq_current_date", "SELECT $1 = current_date"),
        ("plus_interval", "SELECT $1 + interval '1 day'"),
        ("and_bool", "SELECT $1 AND true"),
        ("or_bool", "SELECT $1 OR false"),
        ("not_param", "SELECT NOT $1"),
        ("is_distinct", "SELECT $1 IS DISTINCT FROM 1"),
        ("is_true", "SELECT $1 IS TRUE"),
        ("like", "SELECT $1 LIKE 'a%'"),
        ("ilike_param", "SELECT $1 ILIKE $2"),
        ("not_like", "SELECT $1 NOT LIKE 'a%'"),
        ("similar", "SELECT $1 SIMILAR TO 'a%'"),
        ("in_ints", "SELECT $1 IN (1, 2)"),
        ("in_mixed", "SELECT $1 IN (1, 2.5)"),
        ("in_param", "SELECT $1 IN ($2)"),
        ("in_strings", "SELECT $1 IN ('a', 'b')"),
        ("not_in_ints", "SELECT $1 NOT IN (1, 2)"),
        ("between_ints", "SELECT $1 BETWEEN 1 AND 10"),
        ("between_strings", "SELECT $1 BETWEEN 'a' AND 'b'"),
        ("not_between_ints", "SELECT $1 NOT BETWEEN 1 AND 10"),
        ("fn_lower", "SELECT lower($1)"),
        ("fn_upper", "SELECT upper($1)"),
        ("fn_trim", "SELECT trim($1)"),
        ("fn_length", "SELECT length($1)"),
        ("fn_char_length", "SELECT char_length($1)"),
        ("fn_substring", "SELECT substring($1, 1, 2)"),
        ("fn_abs", "SELECT abs($1)"),
        ("fn_round", "SELECT round($1)"),
        ("fn_floor", "SELECT floor($1)"),
        ("fn_coalesce_int", "SELECT coalesce($1, 1)"),
        ("fn_coalesce_params", "SELECT coalesce($1, $2)"),
        ("fn_coalesce_string", "SELECT coalesce($1, 'x')"),
        ("fn_date_trunc", "SELECT date_trunc('day', $1)"),
        ("fn_extract", "SELECT extract(year from $1)"),
        ("concat_string", "SELECT $1 || 'x'"),
        ("concat_int", "SELECT $1 || 1"),
        ("array_param", "SELECT ARRAY[$1]"),
        ("any_param", "SELECT 1 = ANY($1)"),
        ("where_bare", "SELECT 1 WHERE $1"),
        ("where_eq", "SELECT 1 WHERE $1 = 1"),
        ("where_is_true", "SELECT 1 WHERE $1 IS TRUE"),
        ("where_cast", "SELECT 1 WHERE $1::int = 1"),
        ("order_by_param", "SELECT 1 ORDER BY $1"),
        ("limit_param", "SELECT 1 LIMIT $1"),
        ("offset_param", "SELECT 1 OFFSET $1"),
        ("limit_offset_same_param", "SELECT 1 LIMIT $1 OFFSET $1"),
        ("limit_cast", "SELECT 1 LIMIT $1::int"),
        ("values_param", "VALUES ($1)"),
        ("values_after_int", "VALUES (1), ($1)"),
        ("values_after_string", "VALUES ('a'), ($1)"),
        ("values_two", "VALUES ($1, $2)"),
        ("case_when", "SELECT CASE WHEN $1 THEN 1 ELSE 2 END"),
        ("case_result", "SELECT CASE WHEN true THEN $1 ELSE 2 END"),
        ("case_result_text", "SELECT CASE WHEN true THEN $1 ELSE 'x' END"),
        ("case_result_reverse", "SELECT CASE WHEN true THEN 2 ELSE $1 END"),
        ("union_param", "SELECT $1 UNION SELECT 1"),
        ("union_param_reverse", "SELECT 1 UNION SELECT $1"),
        ("with_cte", f"WITH x AS (SELECT $1) SELECT * FROM x"),
        ("distinct", f"SELECT DISTINCT $1 FROM {TABLE}"),
        ("group_by", f"SELECT count(*) FROM {TABLE} GROUP BY $1"),
        ("having", f"SELECT id FROM {TABLE} GROUP BY id HAVING $1"),
        ("t_eq_id", f"SELECT id FROM {TABLE} WHERE id = $1"),
        ("t_eq_id_cast", f"SELECT id FROM {TABLE} WHERE id = $1::int4"),
        ("t_eq_id_bigcast", f"SELECT id FROM {TABLE} WHERE id = $1::bigint"),
        ("t_eq_big", f"SELECT id FROM {TABLE} WHERE big = $1"),
        ("t_eq_fl", f"SELECT id FROM {TABLE} WHERE fl = $1"),
        ("t_eq_flag", f"SELECT id FROM {TABLE} WHERE flag = $1"),
        ("t_eq_name", f"SELECT id FROM {TABLE} WHERE name = $1"),
        ("t_eq_ts", f"SELECT id FROM {TABLE} WHERE ts = $1"),
        ("t_eq_u", f"SELECT id FROM {TABLE} WHERE u = $1"),
        ("t_id_gt_param_order", f"SELECT id FROM {TABLE} WHERE id > $1 ORDER BY id"),
        ("t_id_gt_bigcast_order", f"SELECT id FROM {TABLE} WHERE id > $1::bigint ORDER BY id"),
        ("t_param_eq_id", f"SELECT id FROM {TABLE} WHERE $1 = id"),
        ("t_id_plus_one_eq", f"SELECT id FROM {TABLE} WHERE id + 1 = $1"),
        ("t_eq_param_plus_one", f"SELECT id FROM {TABLE} WHERE id = $1 + 1"),
        ("t_eq_and_eq", f"SELECT id FROM {TABLE} WHERE id = $1 AND big = $2"),
        ("t_name_and_gt", f"SELECT id FROM {TABLE} WHERE name = $1 AND id > $2"),
        ("t_id_in_params", f"SELECT id FROM {TABLE} WHERE id IN ($1, $2)"),
        ("t_id_between", f"SELECT id FROM {TABLE} WHERE id BETWEEN $1 AND $2"),
        ("t_name_like", f"SELECT id FROM {TABLE} WHERE name LIKE $1"),
        ("t_ts_lt", f"SELECT id FROM {TABLE} WHERE ts < $1"),
        ("t_where_then_bare", f"SELECT $1 FROM {TABLE} WHERE id = $1"),
        ("t_where_text_then_bare", f"SELECT $1 FROM {TABLE} WHERE name = $1"),
        ("t_bare_then_where", f"SELECT $1, id FROM {TABLE} WHERE id = $1"),
        ("t_eq_limit", f"SELECT id FROM {TABLE} WHERE id = $1 LIMIT $1"),
        ("t_alias_eq", f"SELECT a.id FROM {TABLE} a WHERE a.id = $1"),
        ("t_join_eq", f"SELECT a.id FROM {TABLE} a JOIN {TABLE} b ON a.id = b.id WHERE a.id = $1 AND b.big = $2"),
        ("t_join_bare", f"SELECT a.id FROM {TABLE} a JOIN {TABLE} b ON a.id = b.id WHERE big = $1"),
        ("t_limit", f"SELECT id FROM {TABLE} WHERE id = $1 LIMIT $2"),
        ("t_select_star", f"SELECT * FROM {TABLE} WHERE id = $1"),
        ("t_sum", f"SELECT sum(id) FROM {TABLE}"),
        ("t_count", f"SELECT count(*) FROM {TABLE}"),
        ("t_subquery_in", f"SELECT id FROM {TABLE} WHERE id IN (SELECT $1)"),
        ("t_exists", f"SELECT EXISTS (SELECT 1 FROM {TABLE} WHERE id = $1)"),
        ("ins_all", INSERT_ALL),
        ("ins_two", f"INSERT INTO {TABLE} (id, name) VALUES ($1, $2)"),
        ("ins_no_columns", f"INSERT INTO {TABLE} VALUES ($1, $2, $3, $4, $5, $6, $7)"),
        ("ins_returning", f"INSERT INTO {TABLE} (id, name) VALUES ($1, $2) RETURNING id, name"),
        ("ins_on_conflict", f"INSERT INTO {TABLE} (id, name) VALUES ($1, $2) ON CONFLICT (id) DO UPDATE SET name = EXCLUDED.name"),
        ("ins_select", f"INSERT INTO {TABLE} (id, name) SELECT $1, $2"),
        ("upd_set_where", f"UPDATE {TABLE} SET name = $1, big = $2 WHERE id = $3"),
        ("upd_returning", f"UPDATE {TABLE} SET name = $1 WHERE id = $2 RETURNING id"),
        ("del_where", f"DELETE FROM {TABLE} WHERE id = $1"),
        ("del_returning", f"DELETE FROM {TABLE} WHERE id = $1 RETURNING id"),
        # An integer literal types a parameter by its width (make_const: int4,
        # int8, numeric), a negative one by its negated value (doNegate).
        ("plus_int4_max", "SELECT $1 + 2147483647"),
        ("plus_int4_overflow", "SELECT $1 + 2147483648"),
        ("plus_int8_overflow", "SELECT $1 + 99999999999999999999"),
        ("eq_int4_min", "SELECT $1 = -2147483648"),
        ("eq_neg_int8", "SELECT $1 = -2147483649"),
        # A unary plus on an open parameter is resolved as an operator (701).
        ("unary_plus_param", "SELECT +$1"),
        ("unary_plus_limit", "SELECT 1 LIMIT +$1"),
        ("unary_plus_cast", "SELECT +$1::int4"),
        ("unary_plus_column", f"SELECT id FROM {TABLE} WHERE id = +$1"),
        # EXPLAIN analyzes the statement it explains: its parameters are typed.
        ("explain_cast", "EXPLAIN SELECT $1::int4"),
        ("explain_where", f"EXPLAIN SELECT id FROM {TABLE} WHERE id = $1"),
        ("explain_refused", "EXPLAIN SELECT $1 + $2"),
        # A minus written against the parameter: the literal before it types it.
        ("t_gt_minus_param", f"SELECT id FROM {TABLE} WHERE big > 0-$1"),
        ("del_minus_param", f"DELETE FROM {TABLE} WHERE big > 0-$1 AND id = $2"),
    ]
    cases += [{"name": n, "sql": s} for n, s in plain]
    declared: list[tuple[str, str, list[int]]] = [
        ("declared_int4_bare", "SELECT $1", [OID_INT4]),
        ("declared_int8_plus", "SELECT $1 + 1", [OID_INT8]),
        ("declared_int2_plus", "SELECT $1 + 1", [OID_INT2]),
        ("declared_text_eq_id", f"SELECT id FROM {TABLE} WHERE id = $1", [OID_TEXT]),
        ("declared_int8_eq_id", f"SELECT id FROM {TABLE} WHERE id = $1", [OID_INT8]),
        ("declared_unknown_int4_plus", "SELECT $1 + $2", [OID_UNKNOWN, OID_INT4]),
        ("declared_int4_unknown_plus", "SELECT $1 + $2", [OID_INT4, OID_UNKNOWN]),
        ("declared_int8_cast_int4", "SELECT $1::int4", [OID_INT8]),
        ("declared_int4_cast_text", "SELECT $1::text", [OID_INT4]),
        ("declared_bool_where", "SELECT 1 WHERE $1", [OID_INT4]),
        ("declared_int4_limit", "SELECT 1 LIMIT $1", [OID_INT4]),
        ("declared_int4_insert_name", f"INSERT INTO {TABLE} (id, name) VALUES ($1, $2)", [OID_INT4, OID_INT4]),
        ("declared_int4_in", f"SELECT id FROM {TABLE} WHERE id IN ($1, $2)", [OID_INT4, OID_INT4]),
        ("declared_first_only", f"SELECT id FROM {TABLE} WHERE id = $1 AND big = $2", [OID_INT4]),
    ]
    cases += [{"name": n, "sql": s, "declared": o} for n, s, o in declared]
    return cases


NO_RESULT_STATEMENTS: list[tuple[str, str, str]] = [
    # name, statement for the extended protocol, statement for the simple protocol
    ("set", "SET application_name = 'probe'", "SET application_name = 'probe'"),
    ("set_encoding", "SET client_encoding = 'UTF8'", "SET client_encoding = 'UTF8'"),
    ("create_table", f"CREATE TABLE nd_ext (id INT)", "CREATE TABLE nd_simple (id INT)"),
    ("drop_table", "DROP TABLE nd_ext", "DROP TABLE nd_simple"),
    ("insert_literal", f"INSERT INTO {TABLE} (id) VALUES (101)", f"INSERT INTO {TABLE} (id) VALUES (102)"),
    ("update_literal", f"UPDATE {TABLE} SET name = 'x' WHERE id = 101", f"UPDATE {TABLE} SET name = 'x' WHERE id = 102"),
    ("delete_literal", f"DELETE FROM {TABLE} WHERE id = 101", f"DELETE FROM {TABLE} WHERE id = 102"),
    ("begin", "BEGIN", "BEGIN"),
    ("commit", "COMMIT", "COMMIT"),
    ("rollback", "ROLLBACK", "ROLLBACK"),
    ("empty", "", ""),
    ("semicolon_only", ";", ";"),
    ("comment_only", "-- nothing", "-- nothing"),
    ("declare_cursor", "DECLARE probe_cursor CURSOR FOR SELECT 1", "DECLARE probe_cursor CURSOR FOR SELECT 1"),
    ("close_cursor", "CLOSE probe_cursor", "CLOSE probe_cursor"),
]

RESULT_STATEMENTS: list[tuple[str, str]] = [
    ("select_one", "SELECT 1"),
    ("show", "SHOW server_version"),
    ("version", "SELECT version()"),
    ("explain", "EXPLAIN SELECT 1"),
    ("values", "VALUES (1), (2)"),
    ("select_param", "SELECT $1::int4"),
]


def run(host: str, port: int, user: str, database: str) -> dict[str, Any]:
    conn = Conn(host, port, user, database)
    document: dict[str, Any] = {
        "parameter_status": conn.parameter_status,
        "startup_tags": tags(conn.startup),
    }
    try:
        conn.simple(f"DROP TABLE IF EXISTS {TABLE}, nd_ext, nd_simple")
        conn.simple(CREATE_TABLE)

        document["inference"] = []
        for case in inference_cases():
            entry = {"name": case["name"], "sql": case["sql"]}
            entry.update(describe_statement(conn, case["sql"], case.get("declared")))
            document["inference"].append(entry)

        document["matrix"] = execute_matrix(conn)

        document["no_result"] = []
        conn.simple(f"DROP TABLE IF EXISTS nd_ext, nd_simple")
        for name, sql, simple_sql in NO_RESULT_STATEMENTS:
            conn.simple("ROLLBACK")
            conn.send(*parse("", sql, []))
            conn.send(*describe("S"))
            conn.send(*bind("", "", [], 0))
            conn.send(*describe("P"))
            conn.send(*execute())
            conn.send(*SYNC)
            extended = conn.read_until_ready()
            conn.simple("ROLLBACK")
            simple = conn.simple(simple_sql)
            document["no_result"].append(
                {
                    "name": name,
                    "sql": sql,
                    "extended_tags": tags(extended),
                    "extended_describe": describe_kinds(extended),
                    "extended_error": error_code(extended),
                    "simple_tags": tags(simple),
                    "simple_error": error_code(simple),
                }
            )
            conn.simple("ROLLBACK")

        document["result_statements"] = []
        for name, sql in RESULT_STATEMENTS:
            oids = [OID_INT4] if "$1" in sql else []
            values = [b"7"] if "$1" in sql else []
            conn.send(*parse("", sql, oids))
            conn.send(*describe("S"))
            conn.send(*bind("", "", values, 0))
            conn.send(*describe("P"))
            conn.send(*execute())
            conn.send(*SYNC)
            messages = conn.read_until_ready()
            document["result_statements"].append(
                {
                    "name": name,
                    "sql": sql,
                    "extended_tags": tags(messages),
                    "extended_describe": describe_kinds(messages),
                    "extended_error": error_code(messages),
                }
            )
    finally:
        conn.close()
    return document


# The startup parameters PostgreSQL 19 sends; a server is compared on each
# one the oracle document carries (the list follows the oracle).
REQUIRED_PARAMETER_STATUS = [
    "application_name",
    "client_encoding",
    "DateStyle",
    "default_transaction_read_only",
    "in_hot_standby",
    "integer_datetimes",
    "IntervalStyle",
    "is_superuser",
    "scram_iterations",
    "search_path",
    "server_encoding",
    "server_version",
    "session_authorization",
    "standard_conforming_strings",
    "TimeZone",
]

COMPARED_KEYS = (
    "oids",
    "describe",
    "parse_error",
    "extended_describe",
)


def refusal(error: str | None) -> str:
    """The SQLSTATE of a refusal, or the empty string for success."""
    return (error or "").split(":")[0]


def matrix_outcome(entry: dict[str, Any]) -> tuple[str, str, str]:
    """How a server answered a matrix case: the Parse refusal's SQLSTATE, or
    the Bind/Execute refusal's SQLSTATE in the text and the binary format."""
    parse = refusal(entry.get("parse_error"))
    if parse:
        return ("parse", parse, parse)
    return (
        "execute",
        refusal(entry.get("text", {}).get("error")),
        refusal(entry.get("binary", {}).get("error")),
    )


def same_outcome(oracle: tuple[str, str, str], other: tuple[str, str, str]) -> bool:
    """PostgreSQL refuses `1 + $1::text` at Parse (42883); a server whose
    analyzer does not model operator existence refuses it at Execute with the
    same code. Either is the same answer; a success is not."""
    if oracle == other:
        return True
    return other[0] == "execute" and other[1] == oracle[1] == other[2]


def compare(oracle: dict[str, Any], other: dict[str, Any]) -> list[str]:
    """The protocol answers that differ between two servers, as text lines."""
    differences = []
    for name in oracle.get("parameter_status", {}):
        if name not in other.get("parameter_status", {}):
            differences.append(f"parameter_status: {name} not sent")
    for section in ("inference", "matrix", "no_result", "result_statements"):
        oracle_rows = {row["name"]: row for row in oracle.get(section, [])}
        other_rows = {row["name"]: row for row in other.get(section, [])}
        for name, row in oracle_rows.items():
            mine = other_rows.get(name)
            if mine is None:
                differences.append(f"{section}:{name}: missing")
                continue
            for key in COMPARED_KEYS:
                if key in row and row.get(key) != mine.get(key):
                    differences.append(
                        f"{section}:{name}: {key} postgresql={row.get(key)} server={mine.get(key)}"
                    )
            for key in ("extended_error", "simple_error"):
                if key in row and refusal(row.get(key)) != refusal(mine.get(key)):
                    differences.append(
                        f"{section}:{name}: {key} postgresql={row.get(key)} server={mine.get(key)}"
                    )
            if section == "matrix":
                wanted, got = matrix_outcome(row), matrix_outcome(mine)
                if not same_outcome(wanted, got):
                    differences.append(f"{section}:{name}: refusal postgresql={wanted} server={got}")
                for key in ("text", "binary"):
                    if key in row and key in mine and row[key].get("oids") != mine[key].get("oids"):
                        differences.append(
                            f"{section}:{name}: {key} oids postgresql={row[key].get('oids')} server={mine[key].get('oids')}"
                        )
    return differences


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5432)
    ap.add_argument("--user", default="postgres")
    ap.add_argument("--database", default="postgres")
    ap.add_argument("--json", help="write the answers to this file")
    ap.add_argument("--compare", nargs=2, metavar=("ORACLE", "OTHER"), help="diff two documents")
    args = ap.parse_args()

    if args.compare:
        with open(args.compare[0]) as f:
            oracle = json.load(f)
        with open(args.compare[1]) as f:
            other = json.load(f)
        differences = compare(oracle, other)
        for line in differences:
            print(line)
        print(f"{len(differences)} difference(s)")
        return 1 if differences else 0

    document = run(args.host, args.port, args.user, args.database)
    text = json.dumps(document, indent=1, ensure_ascii=False, default=repr)
    if args.json:
        with open(args.json, "w") as f:
            f.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
