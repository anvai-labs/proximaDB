#!/usr/bin/env python3
"""Record PostgreSQL's answers for WHERE predicates, writes and constants.

    predicate_corpus.py --postgresql PORT --server PORT

Runs every statement of the corpus on a PostgreSQL 19 and on a ProximaDB server
and writes `tests/fixtures/pgwire_predicate_corpus.tsv`, which
`the_recorded_postgresql_answers_hold` (tests/pgwire_sqlstate_e2e.rs) replays in
CI. The file starts with the CREATE and the INSERTs of the table, then an empty
line; after it one line is one case:

    kind <TAB> column <TAB> text <TAB> parameter type:text <TAB> PostgreSQL <TAB> server

`kind` is `where` (the text is a predicate: a SELECT, an UPDATE and a DELETE must
touch the same rows), `write` (the text is a value: an INSERT and an UPDATE must
store the same), `select` (the text is an expression), `read` (a predicate of an
aggregate query, which another engine answers), `condition` (the WHERE of an ON
CONFLICT DO UPDATE) or `assign` (the value it SETs). An answer is a list of ids, `=` and the value's text, `NULL`, or `!` and an SQLSTATE. The last field is
empty where the server agrees. It may hold a refusal, or the value a `write` or an
`assign` stored where PostgreSQL refuses the value's type; the replay test has a
ceiling for those. Any other answer that is not PostgreSQL's, and every one of a
predicate, stops this script and the replay test. The parameter text `\\N` is a NULL.
"""

import argparse
import pathlib
import re
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import pgwire_probe as wire  # noqa: E402

FIXTURE = pathlib.Path(__file__).parents[2] / "tests/fixtures/pgwire_predicate_corpus.tsv"
UUID = "a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11"
OIDS = {
    "timestamp": wire.OID_TIMESTAMP, "timestamptz": wire.OID_TIMESTAMPTZ, "date": wire.OID_DATE,
    "uuid": wire.OID_UUID, "int4": wire.OID_INT4, "int8": wire.OID_INT8, "float8": wire.OID_FLOAT8,
    "bool": wire.OID_BOOL, "int2": 21, "float4": wire.OID_FLOAT4, "numeric": wire.OID_NUMERIC,
    "text": wire.OID_TEXT, "unknown": 0, "varchar": wire.OID_VARCHAR, "time": wire.OID_TIME,
    "jsonb": wire.OID_JSONB, "bytea": wire.OID_BYTEA, "json": 114, "name": 19, "oid": 26,
    "money": 790, "bpchar": 1042, "interval": 1186, "timetz": 1266,
    "xml": 142, "inet": 869, "char": 18, "int4[]": 1007, "text[]": 1009,
}
COLUMNS = {
    "s": "SMALLINT", "i": "INT", "b": "BIGINT", "r": "REAL", "f": "DOUBLE PRECISION",
    "n": "NUMERIC(20,4)", "t": "TEXT", "o": "BOOLEAN", "d": "DATE", "ts": "TIMESTAMP",
    "tz": "TIMESTAMPTZ", "tm": "TIME", "u": "UUID", "v": "VARCHAR(10)",
}
CREATE = (
    "CREATE TABLE corpus (id INT PRIMARY KEY, hit INT, "
    + ", ".join(f"{name} {kind}" for name, kind in COLUMNS.items())
    + ")"
)
ROWS = {
    1: ["1", "1", "1", "1.5", "1.5", "1.5", "'a'", "true", "'2026-01-15'",
        "'2026-01-15 10:00:00.123'", "'2026-01-15 10:00:00.123+00'", "'10:00:00'", f"'{UUID}'", "'a  '"],
    2: ["-32768", "-2147483648", "-9223372036854775808", "-0.25", "'-Infinity'", "-7.0001", "''",
        "false", "'1999-12-31'", "'2026-01-15 05:00:00'", "'2026-01-15 05:00:00+00'", "'00:00:00'",
        "'00000000-0000-0000-0000-000000000000'", "'a'"],
    3: ["32767", "2147483647", "9223372036854775807", "3e38", "'Infinity'", "9007199254740993.5",
        "'2026-01-15'", "NULL", "'9999-12-31'", "'1969-12-31 23:59:59.999'",
        "'1969-12-31 23:59:59.999+00'", "'23:59:59.999'", "'ffffffff-ffff-ffff-ffff-ffffffffffff'",
        "''"],
    4: ["NULL"] * 14,
    5: ["10", "10", "9007199254740993", "0.1", "0.1", "10", "'10'", "true", "'2026-10-01'",
        "'2026-10-01 00:00:00'", "'2026-10-01 00:00:00+00'", "'01:02:03'",
        "'b0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11'", "'ab'"],
    **{key: [text if name == "t" else number if name in ("r", "f") else "NULL" for name in COLUMNS]
       for key, text, number in (
           (6, "'100%'", "'NaN'"), (7, "'a_b'", "NULL"),
           # Texts of constants: one digit or zero more is another text.
           (8, "'1.6666666666666667'", "2.5"), (9, "'10.0000000000000000'", "-2"), (10, "'100.0'", "NULL"),
           (11, "'7.1582430319392064e+16'", "NULL"), (12, "'-Infinity'", "NULL"), (13, "'0'", "0"))},
}
INTEGERS = ["1", "10", "-1", "0", "2.5", "1.0", "1e0", "'1'", "' 1 '", "'+1'", "'007'", "'1_0'",
            "'0xA'", "'1.0'", "''", "'x'", "32767", "32768", "2147483647", "2147483648",
            "-2147483648", "9223372036854775807", "9223372036854775808", "-9223372036854775809",
            "'9223372036854775808'", "NULL", "5 + 5", "1 - 2", "2147483647 + 1"]
FLOATS = ["1.5", "0.1", "1", "-0.25", "1e400", "-1e400", "1e-400", "1e308", "'1.5'", "' 1.5 '",
          "'Infinity'", "'-inf'", "'NaN'", "'1e400'", "'x'", "''", "'--5'", "'0x10'", "NULL"]
DATES = ["2026-01-15", "2026-1-5", "1999-12-31", "9999-12-31", "0001-01-01", "0000-01-01",
         "26-01-15", "1-1-1", "-2026-01-15", "+2026-01-15", "10000-01-01", "20260115",
         "2026-13-01", "2026-02-30", "2024-02-29", "2026-01-15 ", "2026-01-15x", "x", "", "0",
         "infinity", "2026-01-15+05", "2026-01-15 00:00:00", "2026-01-15 10:00:00"]
STAMPS = ["2026-01-15 10:00:00.123", "2026-01-15 10:00:00.123456", "2026-01-15 10:00:00.1230004",
          "2026-01-15T10:00:00.123", "2026-01-15 05:00:00", "2026-01-15 05:00", "2026-01-15 5:0:0",
          "2026-01-15  05:00:00", "2026-01-15 10:00:00+05", "2026-01-15 10:00:00 +05",
          "2026-01-15 10:00:00+0500", "2026-01-14 23:30:00-05:30", "2026-01-15 05:00:00Z",
          "2026-01-15 10:00:00+05:00:00", "2026-01-15 10:00:00+16", "2026-01-15 05:00:00 UTC",
          "2026-01-15 04:59:60", "2026-01-15 04:59:61", "2026-01-15 24:00:00",
          "2026-01-15 24:00:01", "2026-01-15 10:60:00", "2026-01-15 10", "2026-01-15",
          "1969-12-31 23:59:59.999", "infinity", "soon", "", "26-01-15 10:00:00"]
TIMES = ["10:00:00", "10:00", "1:2:3", "24:00:00", "24:00:01", "25:00", "10:60", "23:59:59.999",
         "23:59:60", "10:00:00.0005", "10:00:00+05", "100000", "10", "x", "", "10:00 AM"]
UUIDS = [UUID, UUID.upper(), "{" + UUID + "}", UUID.replace("-", ""),
         "a0ee-bc99-9c0b-4ef8-bb6d-6bb9-bd38-0a11", f" {UUID}", f"{UUID} ", f"urn:uuid:{UUID}",
         "{" + UUID, UUID[:-1], UUID + "-", "nope", ""]
BOOLEANS = ["true", "t", "T", "tru", "yes", "y", "on", "1", " true ", "false", "f", "fals", "no",
            "of", "off", "0", "o", "2", "", "maybe"]
TEXTS = ["'a'", "''", "' a'", "'A'", "'10'", "'2026-01-15'", "NULL"]


def quoted(texts):
    return ["'" + text + "'" for text in texts]


LITERALS = {
    "s": INTEGERS, "i": INTEGERS, "b": INTEGERS,
    "r": FLOATS + ["1e50", "3e38"], "f": FLOATS,
    "n": ["1.5", "1.50000", "10", "9007199254740993.5", "9007199254740993", "-7.0001", "1e0",
          "'1.5'", "' 10 '", "NULL", "0e10000000000"],
    "t": TEXTS, "o": quoted(BOOLEANS) + ["true", "FALSE", "NULL"],
    "d": quoted(DATES) + ["DATE '2026-01-15'", "NULL"],
    "ts": quoted(STAMPS) + [f"{kind} '2026-01-15 10:00:00+05'" for kind in ("TIMESTAMP", "TIMESTAMPTZ")]
          + ["DATE '2026-01-15'", "NULL"],
    "tm": quoted(TIMES) + ["NULL"], "u": quoted(UUIDS) + ["NULL"], "v": TEXTS + ["'a  '"],
}
LITERALS["tz"] = LITERALS["ts"]
# A cast is read as a value of its type: the spelling, a cast of a cast and a
# length all count.
NUMBER_CASTS = ["1.5::real", "0.1::real", "0.10::real", "CAST('1e-01' AS REAL)", "10::real",
                "3e38::real", "1e50::real", "- 0.250::real", "'x'::real", "0.1::float8",
                "0.10::float8", "CAST('0.1' AS DOUBLE PRECISION)", "1e400::float8",
                "'Infinity'::float8", "'NaN'::float8", "0.10::numeric::real", "1.5::real::float8",
                "0.1::real::float8", "0.1::float8::real", "9007199254740992::float8",
                "9007199254740993::float8", "10::numeric", "1.50::numeric", "1::smallint",
                "10::bigint", "2.5::int", "-7.0001::float8::numeric", "-7.0001::real::numeric", "1.5::float", "0.1::float(10)", "0.1::float(24)::float(25)", "NULL::float8", "0.1::real::numeric",
                "0.1::float8::numeric", "2.5::float8::int", "2.5::numeric::int", "'12'::varchar(1)::int",
                "'10'::text::float8", "'1.5'::text::numeric", "1.55::numeric(3,1)", "1.5::numeric(3,1)"]
TEXT_CASTS = ["'a'::text", "'ab'::varchar(1)", "'ab'::char(1)", "'ab'::char", "'a  '::char(3)",
              "'a  '::varchar(3)", "'10x'::varchar(2)", "CAST('100%x' AS VARCHAR(4))", "'a'::varchar",
              "10::text", "10.0::text", "105::varchar(2)", "NULL::text", "''::char(2)", "1e20::float8::text",
              "DATE '2026-01-15'::text", "TIMESTAMP '2026-01-15 05:00:00'::text", f"'{UUID}'::uuid::text"]
# One literal of every type, against every column.
EVERY_TYPE = ["DATE '2026-01-15'", "TIMESTAMP '2026-01-15 05:00:00'",
              "TIMESTAMPTZ '2026-01-15 05:00:00+00'", "TIME '10:00:00'", f"UUID '{UUID}'",
              "'2026-01-15'::date", "CAST('2026-01-15 05:00:00' AS TIMESTAMP)", f"'{UUID}'::uuid",
              "'10:00:00'::time", "DATE '2026-01-15'::text", f"'{UUID}'::uuid::text", "'a'::text", "1", "1.5", "1.5::float8", "1.5::real", "true",
              "'t'::boolean", "'maybe'::boolean"]
PATTERNS = ["'a'", "'a%'", "'%0%'", "'%\\%'", "'100\\%'", "'a_b'", "'a\\_b'", "'_'", "'%'", "''", "'a\\'",
            "'a!_b' ESCAPE '!'", "'100!%' ESCAPE '!'", "'a_b' ESCAPE ''", "'a\\_b' ESCAPE ''",
            "'a%b' ESCAPE '%'", "'a' ESCAPE 'xy'", "'a%x'::varchar(2)", "'a%'::text", "'a%'::char(4)",
            "NULL", "5", "DATE '2026-01-15'"]
# An IN list of two or more has one type, the column's among those it is chosen
# from; a list of one is an `=`. Every pair of these, against every column of the
# kind; the same constants stand beside a NULL in a BETWEEN.
NUMBER_LIST = ["0.1", "1", "'1'", "'1.0'", "2.5", "0.1::real", "1.5::float8", "NULL", "NULL::float8", "'x'",
               "9007199254740992"]
INSTANT_LIST = ["'2026-01-15'", "DATE '2026-01-15'", "TIMESTAMP '2026-01-15 05:00:00'",
                "TIMESTAMPTZ '2026-01-15 05:00:00+00'", "'2026-01-15 05:00:00+05'", "NULL", "NULL::date", "'x'"]
TEXT_LIST = ["'a'", "'a'::text", "'a'::varchar", "'a  '", "DATE '2026-01-15'", "1", "NULL", "NULL::int"]
LISTS = {
    **{column: NUMBER_LIST for column in "s i b r f n".split()},
    **{column: INSTANT_LIST for column in "d ts tz".split()}, "t": TEXT_LIST, "v": TEXT_LIST,
    "o": ["true", "'f'", "'x'", "1", "NULL", "NULL::boolean", "NULL::uuid"],
    "u": [f"'{UUID}'", f"UUID '{UUID}'", "'x'", "NULL", "NULL::uuid", "NULL::text", "'a'::text"],
    "tm": ["'10:00:00'", "TIME '00:00:00'", "'x'", "NULL", "NULL::time", "NULL::date"],
}
# A NULL has the type it is cast to: a column of another has no operator for it.
NULL_CASTS = ["smallint", "int", "bigint", "numeric", "real", "float8", "text", "varchar(3)", "boolean",
              "date", "time", "timestamp", "timestamptz", "uuid", "int::text", "date::int"]
NULL_PARAMETER = "\\N"
QUALIFIERS = ["corpus.id = 1", "public.corpus.id = 1", "CORPUS.id = 1", "other.id = 1",
              "other.corpus.id = 1", "id = 1::float8", "id = 1.0::real", "id = 1.5::float8",
              "id IN (1::float8, 2)", "id <> 1::float8", "id = 1.0::numeric", "id = '1'::int",
              "id = 1::float8 OR id = 3", "id = 1 OR other.i = 1", "1 = other.id", "other.t LIKE 'a'"]
WRITES = {
    "f": FLOATS + ["0.00011::real::numeric", "'-0'::numeric", "'NaN'::numeric", "'inf'::numeric", "-0.0", "'-0'", "(-0.0)::float8", "0.1::real", "0.10::real::float8", "1e50::real", "0.1::float8"],
    **{column: literals for column, literals in LITERALS.items() if column in "o d u".split()},
    # A NUMERIC with an exponent is rounded by its value.
    **{column: LITERALS[column] + ["'0.6'::numeric", "(-3156.66011)::real::numeric", "5e-2", "-8.1e-5", "5e-1", "0.0081e-2", "95e-3"] for column in "s i b".split()},
    "r": ["-0.0", "'-0'", "1.5", "0.1", "1e50", "1e-50", "1e400", "'x'", "'Infinity'", "NULL"],
    # A column keeps milliseconds: finer values are the debt note's.
    **{column: [text for text in LITERALS[column] if "123456" not in text and "1230004" not in text
                and ".0005" not in text] for column in ("ts", "tz", "tm")},
    "n": ["888909472::real", "135.896208::real", "123456789.123456789::float8", "1.5", "1.23455", "-1.23455", "1e3", "12345678901234567", "'1.5'", "'x'", "NULL"],
    "t": ["'ab'::varchar(1)", "'ab'::char(1)", "'a  '::char(3)", "'a  '::varchar(3)", "105::varchar(2)",
          "1.10::real", "0.1::real::float8", "'a'", "''", "7", "1.50", "1e3", "true", "DATE '2026-1-5'",
          "TIMESTAMP '2026-01-15 10:00:00+05'", "TIMESTAMPTZ '2026-01-15 10:00:00+05'", "NULL"],
}
# What an ON CONFLICT DO UPDATE sets beside every value of WRITES.
ASSIGNED = {
    "u": ["o.u", "excluded.u", "o.t", "NULLIF('x', 'y')", "CASE WHEN o.i = 1 THEN '%s' END" % UUID.upper(),
          "CASE WHEN o.i IS NULL THEN '%s' ELSE o.u END" % UUID.upper(), "COALESCE(o.u, '%s')" % UUID.upper(),
          "GREATEST(o.u, '%s')" % UUID.upper(), "'%s'::text" % UUID, "CAST('%s' AS UUID)" % UUID.upper()],
    "t": ["o.u", "o.u::text", "CASE WHEN o.i IS NULL THEN 'A' ELSE o.t END", "concat(o.u, 'x')",
          "concat(excluded.t, 'x')"],
    # no assignment cast: 42804
    "d": ["1", "1.5", "1::bigint", "'2026-01-15'::text", "true"],
    "ts": ["1", "1::numeric", "1::float8", "'2026-01-15'::text", "DATE '2026-01-15'"],
    "tz": ["1", "'2026-01-15'::text"], "tm": ["1", "'10:00'::text"],
    "n": ["'1'::text", "'1'"], "f": ["'1'::text"], "r": ["'1'::text"], "b": ["'1'::text"], "i": ["'1'::text", "'1'"],
    "s": ["'1'::text"], "o": ["'true'::text", "'true'"],
}
NEGATED_MINIMUM = ["-(-(9223372036854775808))", "- -9223372036854775808", "-(-9223372036854775808)",
                   "9223372036854775807 + 1.0"]
NUMERIC_CASTS = ["'inf'::numeric", "'nan'::numeric", "' 1.50 '::numeric", "'1_0'::numeric", "'0x1F'::numeric",
                 "'x'::numeric", "''::numeric", "true::numeric", "'Infinity'::float8::numeric",
                 "'NaN'::real::numeric", "'inf'::numeric::numeric", "-('Infinity'::numeric)", "-('NaN'::numeric)",
                 "- -'-inf'::numeric"]
PARAMETERS = {
    "timestamp": ["2026-01-15 10:00:00+05", "2026-01-15 05:00:00", "2026-01-15 10:00:00.123"],
    "timestamptz": ["2026-01-15 10:00:00+05", "2026-01-15 05:00:00", "2026-01-15 10:00:00.123+00"],
    "date": ["2026-01-15", "2026-1-5"],
    "uuid": [UUID.upper(), "{" + UUID + "}"],
    "int4": ["1", " 10 ", "0xA"], "int8": ["9007199254740993"], "float8": ["1.5", "Infinity"],
    "bool": ["t", "off"], "float4": ["0.1", "1.5"], "numeric": ["0.10", "1.50"],
}
# A parameter the client casts, declared and not.
CAST_PARAMETERS = [(column, cast, name, text)
                   for column, casts, texts in (
                       ("r", ("$1::real", "$1::float8", "CAST($1 AS DOUBLE PRECISION)"), ("1.5", "0.10")),
                       ("f", ("$1::real", "$1::float8", "CAST($1 AS DOUBLE PRECISION)"), ("1.5", "0.10")),
                       ("n", ("$1::float8", "$1::numeric"), ("1.5", "10")))
                   for cast in casts for text in texts for name in ("unknown", "float8", "numeric")
                   ] + [("t", cast, name, "ab") for cast in ("$1::varchar(1)", "$1::char(1)", "$1::text")
                        for name in ("unknown", "text")
                   ] + [("d", "$1::date", name, "2026-01-15") for name in ("unknown", "date")]
TYPED_COLUMNS = {
    "timestamp": ["d", "ts", "tz"], "timestamptz": ["d", "ts", "tz"], "date": ["d", "ts"], "uuid": ["u"],
    "int4": ["i", "b"], "int8": ["b"], "float8": ["f"], "bool": ["o"],
}
# A cast of a cast, alone and under arithmetic, on either side of the comparison:
# the inner one counts, whether or not the server reads it.
INNER_CASTS = ["2.45::numeric(2,1)", "2.45::numeric(4,2)", "12345::numeric(3)", "1::date", "'2026-01-15'::date",
               "'10:00'::time", "3::float(10)", "2.5::real", "2.5::float8", "'3'::text", "'3 '::char(2)",
               "'x'::text", "true", "NULL::date", "NULL::real", "NULL::text", "(7::real % 4)",
               "(1.5::float8 * 2)", "(1.5::real * 2.1::real)", "('NaN'::float8 / 0)", "(1.5::float8 / 0)",
               "'NaN'::numeric", "'1 day'::interval", "3::money"]
CASTS_OF_CASTS = [text for inner in INNER_CASTS for text in (
    f"{inner}::int", f"{inner}::bigint + 0", f"{inner}::numeric", f"{inner}::numeric + 0", f"{inner}::float8",
    f"-({inner}::int)")]
# A sign, and an operator beside a NULL: chosen by the types, before any value.
SIGNED = [f"{sign}({value})" for sign in "-+" for value in (
    "NULL::boolean", "NULL::date", "NULL::timestamp", "NULL::uuid", "NULL::time", "NULL::text", "NULL::int",
    "NULL::float8", "true", "DATE '2026-01-15'", "'a'::text", "- 'a'::text", "NULL", "1.5::float8", "'2'")]
BESIDE_A_NULL = ["NULL + 1", "NULL::int + 1", "NULL + NULL", "NULL + '1'", "NULL + 'a'::text", "NULL::text + 1",
                 "NULL::date + 1", "NULL::date::int + 1", "NULL % 1.5::float8", "NULL::float8 % 2", "NULL * 1.5::float8",
                 "1.5::float8 + '2'", "1.5::float8 + 1", "1.5::real * 2", "1e308::float8 * 10", "2.5 + 1.5::float8"] + [
    # The outer `%` shows the type the inner NULL has: a float has none.
    f"({left} {op} {right}) % 3"
    for op in "+*"
    for null in ("int2", "int8", "numeric", "real", "float8")
    for other in ("1::int2", "1.5", "1::real", "1::float8", "NULL", "NULL::real")
    for left, right in ((f"NULL::{null}", other), (other, f"NULL::{null}"))]
# A parameter of every type, on either side and listed: a type no literal of
# this server states among them.
DECLARED = [("float8", "NaN"), ("float8", "Infinity"), ("float4", "NaN"), ("float4", "-Infinity"), ("numeric", "NaN"),
            ("numeric", "x"), ("bool", "x"), ("time", "10:00"), ("interval", "1 day"), ("bpchar", "a"),
            ("bpchar", "a  "), ("name", "a"), ("oid", "1"), ("money", "1"), ("timetz", "10:00+00"), ("json", "1"),
            ("jsonb", "1"), ("bytea", "a"), ("text", "a"), ("varchar", "a"), ("int4", "1"), ("date", "2026-01-15")]
# A type the server has no value for, alone and under a cast.
UNREAD = [("xml", "10"), ("inet", ""), ("char", "1"), ("int4[]", "{1}"), ("text[]", "{a}")]
CASTS_OF_PARAMETERS = [("t", "text"), ("v", "varchar"), ("i", "int"), ("f", "float8"), ("n", "numeric"), ("d", "date"),
                       ("u", "uuid")]
UUID_IN_CAPITALS = ("uuid", UUID.upper())
# Arithmetic as text shows the scale of its result.
SCALED = ["10 / 1.0", "20 / 2.0", "1e1 * 1.0", "1e3 * 0.1", "10.0 / 1", "10::numeric", "10.0 - 0", "- 1.0 / -0.1", "20 % 11.0",
          "' 10 '::numeric", "+ ' 10 '::numeric", "' 10 '::float8::numeric", "10::float8::numeric", "10::real::numeric",
          "' 10 '::int", "10.4::int", "9.5 + 0.5", "1 / 3.0", "2.5 / 1.5",
          "71582430319392064::float8", "1314375936::real",
          "9007199254740993::real / 10", "99999.5 / (32768::float8 / 3)",
          "'-0.'::numeric", "'-0.'::numeric::float8", "'-0'::float8",
          "' -inf '::numeric", "'nan'::numeric", "5e-2::int", "'-8.1e-5'::numeric::int", "8.1e-5::float8::numeric::int"]
# A sign inside arithmetic.
SIGNED_OPERANDS = ["5 / +'2'", "3 % +'2'", "1 % +NULL", "+'1' + 9007199254740992", "- +'2'", "-(+(-9223372036854775808))",
                   "(1.0 % +('3'))", "((2 / 3.0) * 3)::int", "1 / 3.0 + 1 / 6.0", "4.5 / 3.0",
                   "NULL::smallint - '40000'", "NULL::int - '3000000000'", "'32768' % NULL::smallint",
                   "-('40000' * NULL::smallint)", "2::smallint - '32768'", "-(-9223372036854775808)",
                   "- -9223372036854775808", "1e-1001/1", "0/1e-16383", "'NaN'::numeric", "'-Infinity'::numeric", "1.5::float8 - 1e-400", "1e309 + 1.5::real", "1e-400 * NULL::float8"]
# `T 'text'` is the cast of its text, except that a CHAR states no length there;
# only a text may follow the name of a type.
TYPE_NAMES = ["NUMERIC", "SMALLINT", "INT", "BIGINT", "REAL", "DOUBLE PRECISION", "TEXT", "VARCHAR", "VARCHAR(2)",
              "CHARACTER VARYING", "CHAR", "CHARACTER", "CHAR(2)", "BOOLEAN", "DATE", "TIMESTAMP", "UUID"]
TYPED_TEXTS = ["'5'", "' 5 '", "'-1.50'", "'1_000'", "'0x1F'", "'inf'", "'abc'", "'ab  '", "''", "'true'",
               "'2026-01-15'", "'%s'" % UUID.upper(), "E'a\\x62c'", "$$5$$"]
AFTER_A_TYPE = [f"{name} {value}" for name in ("INT", "TEXT", "NUMERIC", "CHAR", "DATE")
                for value in ("5", "5.4", "true", "NULL", '"5"', "X'5'")]
OVERFLOW = "9223372036854775807 + 1"
CONDITIONS = ["true", "false", "NULL", "1 = 1", "1 = 2", "length('a') = 2"]
SELECTS = (
    [f"CASE WHEN {when} THEN 1 ELSE {other} END" for when in CONDITIONS for other in (OVERFLOW, "1/0")]
    + [f"CASE WHEN {when} THEN {then} ELSE 1 END" for when in CONDITIONS for then in (OVERFLOW, "1/0")]
    + [f"coalesce({first}, {other})" for first in ("1", "NULL", "NULLIF(1, 1)")
       for other in (OVERFLOW, "1/0")]
    + [f"{when} {word} {other} = 1" for when in ("true", "false", "length('a') = 2")
       for word in ("AND", "OR") for other in (OVERFLOW, "1/0")]
    + [f"{left} {operator} {right}" for left in ("2147483647", "9223372036854775807", "-7", "0")
       for operator in ("+", "-", "*", "/", "%") for right in ("1", "0", "-1", "2")]
)


def uuid_predicates():
    """A UUID beside every spelling of one, wherever an expression resolves the
    types of its operands together; `o` is the table."""
    capitals, braced = f"'{UUID.upper()}'", "'{%s}'" % UUID.upper()
    for u in (capitals, braced):
        for operator in ("=", "<>", "<", "<=", ">", ">="):
            yield f"o.u {operator} {u}"
            yield f"{u} {operator} o.u"
        yield f"o.u IN ({u}, NULL)"
        yield f"o.u NOT IN ({u})"
        yield f"{u} IN (o.u)"
        yield f"o.u BETWEEN {u} AND {u}"
        yield f"{u} NOT BETWEEN o.u AND o.u"
        yield f"CASE WHEN o.i = 1 THEN o.u ELSE {u} END = {u}"
        yield f"CASE WHEN o.i = 1 THEN {u} ELSE o.u END <> {u}"
        yield f"CASE WHEN o.i = 1 THEN NULL WHEN o.i = 10 THEN {u} ELSE o.u END = {u}"
        yield f"CASE WHEN o.i = 1 THEN {u} END = o.u"
        yield f"CASE o.u WHEN {u} THEN 1 ELSE 2 END = 1"
        yield f"COALESCE(o.u, {u}) = {u}"
        yield f"COALESCE({u}, o.u) <> o.u"
        yield f"NULLIF(o.u, {u}) IS NULL"
        yield f"NULLIF({u}, o.u) IS NULL"
        yield f"GREATEST(o.u, {u}) = {u}"
        yield f"LEAST({u}, o.u) <> o.u"
        yield f"GREATEST(NULL, o.u) = {u}"
        yield f"NOT (o.u = {u} OR o.i = 10)"
        yield f"o.u = {u}::uuid"
        yield f"{u}::uuid <> o.u"
        yield f"o.u::text = {u}"
        yield f"o.u = {u}::text"
        yield f"COALESCE(o.u, {u}::text) = o.u"
        yield f"o.u = o.t"
        yield f"o.u || 'x' = {u}"
    for u in ("'nope'", "''", "1", "true"):
        yield f"o.u = {u}"
        yield f"CASE WHEN o.i = 1 THEN o.u ELSE {u} END = o.u"
        yield f"GREATEST(o.u, {u}) = o.u"
    yield "o.u LIKE 'a%'"
    yield "o.u::text LIKE 'a%'"


def cases():
    for column, literals in LITERALS.items():
        for literal in literals:
            for predicate in (f"{column} = {literal}", f"{column} <> {literal}",
                              f"{column} < {literal}", f"{column} >= {literal}",
                              f"{literal} < {column}", f"{column} IN ({literal})",
                              f"{column} NOT IN ({literal})",
                              f"{column} BETWEEN {literal} AND {literal}"):
                yield "where", column, predicate, ""
        listed_with = LISTS[column]
        for at, first in enumerate(listed_with):
            for second in listed_with[at + 1:]:
                yield "where", column, f"{column} IN ({first}, {second})", ""
                yield "where", column, f"{column} NOT IN ({first}, {second})", ""
            yield "where", column, f"{column} BETWEEN {first} AND NULL OR id = 1", ""
            yield "where", column, f"{column} NOT BETWEEN NULL AND {first}", ""
        yield "where", column, f"{column} IN ({', '.join(listed_with[:3])}) OR id = 4", ""
        for kind in NULL_CASTS:
            yield "where", column, f"{column} = NULL::{kind} OR id = 1", ""
        for name in OIDS:
            yield "where", column, f"{column} = $1 OR id = 1", f"{name}:{NULL_PARAMETER}"
        casts = NUMBER_CASTS if column in "s i b r f n".split() else TEXT_CASTS if column in "t v".split() else []
        for literal in casts:
            for operator in ("=", "<>", "<"):
                yield "where", column, f"{column} {operator} {literal}", ""
        for literal in EVERY_TYPE:
            yield "where", column, f"{column} <> {literal}", ""
        for literal in EVERY_TYPE[1:3] + ["TIMESTAMP '2026-01-15 00:00:00'"] if column in "d ts tz".split() else []:
            for operator in ("=", "<", "<=", ">", ">="):
                yield "where", column, f"{column} {operator} {literal}", ""
            yield "where", column, f"{column} BETWEEN {literal} AND '2026-10-01'", ""
        yield "where", column, f"{column} IS NULL", ""
        yield "where", column, f"{column} IS NOT NULL", ""
    for pattern in PATTERNS:
        yield "where", "t", f"t LIKE {pattern}", ""
        yield "where", "t", f"t NOT LIKE {pattern}", ""
    for predicate in QUALIFIERS:
        yield "where", "id", predicate, ""
    for column, cast, name, text in CAST_PARAMETERS:
        for predicate in (f"{column} = {cast}", f"{column} <> {cast}", f"{column} BETWEEN {cast} AND {cast}"):
            yield "where", column, predicate, f"{name}:{text}"
    # A parameter of every type, against every column.
    for column in "i b n f t".split():
        for literal in CASTS_OF_CASTS + BESIDE_A_NULL:
            yield "where", column, f"{column} = {literal} OR id = 1", ""
            yield "where", column, f"{literal} <> {column}", ""
    for column in "i f t o d u".split():
        for literal in SIGNED:
            yield "where", column, f"{column} = {literal} OR id = 1", ""
    for column in "s i b n r f t".split():
        for literal in SIGNED_OPERANDS:
            yield "where", column, f"{column} = {literal} OR id = 1", ""
            yield "where", column, f"{column} <> {literal}", ""
    for column in ("t", "v"):
        for literal in SCALED:
            for operator in ("=", "<>"):
                yield "where", column, f"{column} {operator} ({literal})::text", ""
            yield "where", column, f"{column} IN (({literal})::varchar, 'a')", ""
    for name, text in DECLARED + UNREAD + [UUID_IN_CAPITALS]:
        for column, cast in CASTS_OF_PARAMETERS:
            yield "where", column, f"{column} = $1::{cast} OR id = 1", f"{name}:{text}"
            yield "where", column, f"$1::{cast} <> {column}", f"{name}:{text}"
            yield "where", column, f"{column} = $1::{cast} OR id = 1", f"{name}:{NULL_PARAMETER}"
    for name, text in DECLARED + UNREAD:
        for column in COLUMNS:
            for predicate in (f"$1 < {column}", f"$1 <= {column}", f"{column} <> $1", f"{column} IN ($1, NULL)"):
                yield "where", column, predicate, f"{name}:{text}"
        yield "where", "t", "t LIKE $1", f"{name}:{text}"
    for column, second in (("r", "0.1"), ("f", "0.1"), ("n", "1.5"), ("t", "'a'"), ("v", "'a'")):
        for name, text in DECLARED:
            yield "where", column, f"{column} IN ($1, {second})", f"{name}:{text}"
    for name, texts in PARAMETERS.items():
        for column in COLUMNS:
            if column not in TYPED_COLUMNS.get(name, []):
                yield "where", column, f"{column} <> $1", f"{name}:{texts[0]}"
    for name, texts in PARAMETERS.items():
        for column in TYPED_COLUMNS.get(name, []):
            for text in texts:
                for operator in ("=", "<>", "<", ">="):
                    yield "where", column, f"{column} {operator} $1", f"{name}:{text}"
                yield "write", column, "$1", f"{name}:{text}"
    for column, values in WRITES.items():
        for value in values:
            yield "write", column, value, ""
    for expression in SELECTS:
        yield "select", "", expression, ""
    for predicate in uuid_predicates():
        yield "read", "u", predicate, ""
        yield "condition", "u", predicate, ""
    for predicate in ("concat(o.u, 'x') = '%sx'" % UUID, "concat(o.u) = '%s'" % UUID, "concat('x', o.u) = 'x%s'" % UUID,
                      "length(concat(o.u, '')) = 36", "upper(concat(o.u, '')) = '%s'" % UUID.upper()):
        yield "read", "u", predicate, ""
        yield "condition", "u", predicate, ""
    for name in ("unknown", "uuid", "text"):
        for predicate in ("o.u = $1", "o.u <> $1", "o.u IN ($1)", "CASE WHEN o.i = 1 THEN o.u ELSE $1 END = $1",
                          "COALESCE(o.u, $1) = $1", "GREATEST(o.u, $1) = o.u"):
            yield "read", "u", predicate, f"{name}:{UUID.upper()}"
            yield "condition", "u", predicate, f"{name}:{UUID.upper()}"
        yield "assign", "u", "$1", f"{name}:{UUID.upper()}"
    for predicate in ("o.t = $1", "o.t <> $1", "COALESCE(o.t, $1) = $1", "o.i = $1", "o.d = $1", "o.o = $1"):
        for value in ("abc", "1", "2026-01-15", "true", NULL_PARAMETER):
            yield "condition", "t", predicate, f"text:{value}"
    # a declared type keeps its operators in an upsert's WHERE and beside an aggregate
    for name, value in (("uuid", UUID), ("date", "2026-01-15"), ("timestamp", "2026-01-15 10:00:00"),
                        ("timestamptz", "2026-01-15 10:00:00+00"), ("time", "10:00:00"), ("text", UUID), ("unknown", UUID)):
        for predicate in ("o.t = $1", "o.t <> $1", "o.t IN ($1)"):
            yield "read", "t", predicate, f"{name}:{value}"
            yield "condition", "t", predicate, f"{name}:{value}"
    # NaN is above every number, a stored one and a parameter
    for column in "f r i b".split():
        for literal in ("'NaN'::float8", "'Infinity'::float8", "1.5::float8"):
            for operator in ("=", "<>", "<", ">="):
                yield "read", column, f"o.{column} {operator} {literal}", ""
                yield "condition", column, f"o.{column} {operator} {literal}", ""
        for name in ("unknown", "float8", "float4") if column in "f r".split() else ("float8", "float4"):
            for text in ("NaN", "Infinity", "-Infinity", "1.5"):
                for predicate in (f"o.{column} = $1", f"o.{column} <> $1", f"o.{column} < $1", f"o.{column} >= $1",
                                  f"o.{column} BETWEEN $1 AND $1"):
                    yield "read", column, predicate, f"{name}:{text}"
                    yield "condition", column, predicate, f"{name}:{text}"
    # a NaN joins a NaN, in a hash join, a nested loop and a set of values
    for column in "f r".split():
        for equal in (f"b.{column} = o.{column}", f"b.{column} = o.{column} AND b.{column} >= o.{column}",
                      f"(b.{column} = o.{column} OR b.id = 99)"):
            for exists in ("EXISTS", "NOT EXISTS"):
                yield "read", column, f"{exists} (SELECT 1 FROM corpus b WHERE {equal})", ""
        for among in ("IN", "NOT IN"):
            yield "read", column, f"o.{column} {among} (SELECT b.{column} FROM corpus b WHERE b.{column} IS NOT NULL)", ""
            yield "read", column, f"o.{column} {among} (SELECT b.{column} FROM corpus b WHERE b.id <> 6 AND b.{column} IS NOT NULL)", ""
        # the greatest of a NaN and a number, in both orders
        for function in ("GREATEST", "LEAST"):
            for arguments in ("'NaN'::float8, o.%s", "o.%s, 'NaN'::float8", "o.%s, 1.5::float8, 'NaN'::float8"):
                for predicate in ("%s = 'NaN'::float8", "%s = 1.5::float8", "%s > 2::float8"):
                    text = predicate % f"{function}({arguments % column})"
                    yield "read", column, text, ""
                    yield "condition", column, text, ""
            for text in ("NaN", "1.5"):
                for value in (f"{function}($1, o.{column})", f"{function}(o.{column}, $1)",
                              f"{function}($1, 2.5::float8)", f"{function}('NaN'::float8, $1)"):
                    yield "assign", column, value, f"float8:{text}"
    # a CHAR's trailing blanks count in some places only, and a length cuts
    for predicate in ("o.t = 'a '::char(3)", "o.t = 'ab'::char(1)", "'a  ' = 'a'::char(3)", "'a '::char(2) = 'a'::char(3)",
                      "o.t::char(3) = 'a '", "o.t::char(1) = 'a'", "o.t || 'x '::char(3) = 'ax'", "o.t IN ('a '::char(3), 'x')",
                      "o.t BETWEEN 'a '::char(2) AND 'a '::char(2)", "length('a '::char(3)) = 1", "o.t = 'a '::character(4)",
                      "o.t = 'ab'::char", "o.t = 'a '::char(3)::text", "o.t = 'a '::varchar(3)::char(5)", "o.t LIKE 'a '::char(3)",
                      "COALESCE('a '::char(3), o.t) = 'a'", "CASE 'a '::char(3) WHEN 'a' THEN o.i = 1 ELSE false END",
                      "NULLIF('a '::char(3), 'a') IS NULL AND o.i = 1", "o.t = 'abc'::varchar(1)", "o.t = 'a '::varchar(3)",
                      "o.t = 'abc'::character varying(1)",
                      "o.i::char(1) = '1'", "o.t = NULL::char(3) OR o.i = 1", "o.v = 'a '::char(3)",
                      "o.v::char(5) = 'a'", "'a  '::char(3) LIKE 'a'", "o.t::char(3) LIKE 'a'",
                      "o.v::char(3) NOT LIKE '% '", "concat(o.v::char(3), '|') = 'a|'", "o.v::varchar(3) LIKE 'a  '",
                      "o.t::char(3) IN (SELECT t FROM corpus)",
                      "o.t IN (SELECT x FROM (SELECT 'a  '::char(3) AS x FROM corpus) q)"):
        yield "read", "t", predicate, ""
        yield "condition", "t", predicate, ""
    # a NULL is no text: the type is that of the other values
    for value in ("CASE WHEN i > 9 THEN NULL ELSE i END", "COALESCE(NULL, i)", "CASE WHEN i > 9 THEN NULL WHEN i > 0 THEN i END"):
        yield "read", "i", f"o.i < (SELECT max({value}) FROM corpus)", ""
        yield "read", "i", f"o.id IN (SELECT id FROM (SELECT id, {value} AS x FROM corpus) q WHERE x > 0)", ""
        yield "read", "i", f"o.i IN (SELECT {value} FROM corpus WHERE i < 10)", ""
        yield "read", "i", f"o.id IN (SELECT id FROM corpus GROUP BY id HAVING max({value}) > 1)", ""
        yield "read", "i", f"EXISTS (SELECT 1 FROM (SELECT id, {value} AS x FROM corpus) q WHERE q.x = o.i)", ""
        for length in ("varchar(5)", "text"):
            yield "read", "i", f"o.id IN (SELECT id FROM corpus WHERE ({value})::{length} = '1')", ""
            yield "read", "i", f"o.id IN (SELECT id FROM corpus WHERE ({value})::{length} IS NULL)", ""
            yield "read", "i", f"o.id IN (SELECT id FROM corpus GROUP BY id HAVING max(({value})::{length}) >= '1')", ""
    for column in COLUMNS:
        for value in (f"CASE WHEN i > 9 THEN NULL ELSE {column} END", f"COALESCE(NULL, {column})", f"NULLIF({column}, NULL)"):
            for text in ("text", "varchar(40)"):
                yield "read", column, f"o.id IN (SELECT id FROM corpus WHERE ({value})::{text} IS NULL)", ""
                yield "read", column, f"o.id IN (SELECT id FROM (SELECT id, {value} AS x FROM corpus) q WHERE x::{text} IS NOT NULL)", ""
    for value in ("CASE WHEN i > 9 THEN f ELSE s END", "CASE WHEN i > 9 THEN f ELSE n END", "COALESCE(i, s)", "COALESCE(f, r)"):
        for number in ("float8", "int"):
            if number == "int" and "n END" in value:
                continue  # two rows, two errors: the first row read decides
            yield "read", "f", f"o.id IN (SELECT id FROM corpus WHERE ({value})::{number} > 1)", ""
    # GREATEST and LEAST have the type of their arguments
    for function in ("GREATEST", "LEAST"):
        for predicate in (f"o.t = {function}(o.t, o.v)", f"o.t::text = {function}(o.t, 'b')", f"{function}(o.t, o.v) IN (o.t, 'a')",
                          f"COALESCE({function}(o.t, NULL), o.v) = o.t", f"{function}(o.t, 'a') BETWEEN 'a' AND o.v",
                          f"CASE WHEN o.i > 0 THEN {function}(o.t, o.v) ELSE o.t END = o.t", f"NULLIF({function}(NULL, o.t), o.t) IS NULL",
                          f"{function}(o.d, DATE '2026-01-20') = o.d", f"{function}(o.i, 7) = o.i", f"{function}(o.i, 7) = o.t"):
            yield "read", "t", predicate, ""
            yield "condition", "t", predicate, ""
        for value in (f"{function}(o.t, EXCLUDED.t)", f"COALESCE({function}(o.t, 'b'), o.v)", f"CASE WHEN o.i > 0 THEN {function}(o.t, 'b') ELSE o.t END"):
            yield "assign", "t", value, ""
        # a first value of NULL does not make an integer a text
        for a, b in (("CASE WHEN o.id = 1 THEN NULL ELSE o.i END", "NULL"), ("COALESCE(NULL, o.i)", "COALESCE(NULL, o.b)"),
                     ("CASE WHEN o.id = 1 THEN NULL ELSE o.i END", "CASE WHEN o.id = 1 THEN NULL ELSE o.b END"),
                     ("COALESCE(NULL, o.t)", "o.v"), ("NULLIF(o.t, 'b')", "upper(o.t)")):
            value = f"{function}({a}, {b})"
            for predicate in (f"{value}::text = '7'", f"{value}::text LIKE '1%'", f"{value}::text <> 'b'", f"length({value}::text) = 1",
                              f"COALESCE({value}, NULL)::text = '7'", f"{value} IS NULL"):
                yield "read", "t", predicate, ""
                yield "condition", "t", predicate, ""
            for text in (f"{value}::text", f"concat({value}::text, 'z')"):
                yield "assign", "t", text, ""
            yield "assign", "i", f"length({value}::text)", ""
        # the same through two derived tables, and of texts
        for x in ("CASE WHEN id = 1 THEN NULL ELSE i END", "COALESCE(NULL, i)", "CASE WHEN id = 1 THEN NULL ELSE b END", "t", "COALESCE(NULL, v)"):
            derived = f"(SELECT id, {function}(x, x) AS g FROM (SELECT id, {x} AS x FROM corpus) s) z"
            for where in ("z.g::text = '7'", "z.g::text LIKE '1%'", "z.g::text <> 'b'", "z.g::text IN (SELECT t FROM corpus)",
                          "z.g::text >= '1'", "length(z.g::text) = 1", "z.g IS NULL"):
                yield "read", "t", f"o.id IN (SELECT z.id FROM {derived} WHERE {where})", ""
            yield "read", "t", f"o.t IN (SELECT z.g::text FROM {derived})", ""
        yield "read", "t", f"o.id IN (SELECT z.id FROM (SELECT id, {function}(t, v) AS g FROM corpus) z WHERE z.g = 'b'::text)", ""
        # of columns on one side of a set operation and of none on the other
        for a, b in ((f"{function}(t, 'b')", f"{function}(id::text, 'b')"), (f"{function}(t, 'b')", f"{function}(upper(t), 'B')"),
                     (f"{function}(t, v)", f"{function}(t || 'x', v || 'y')"), (f"{function}(t, 'b')", f"{function}('c', 'b')"),
                     (f"CASE WHEN i > 9 THEN {function}(t || '', 'b') END", f"{function}(t, v)")):
            for operation in ("UNION ALL", "UNION", "INTERSECT", "EXCEPT"):
                for left, right in ((a, b), (b, a)):
                    combined = f"SELECT id, {left} AS x FROM corpus {operation} SELECT id, {right} FROM corpus"
                    yield "read", "t", f"o.id IN (SELECT id FROM ({combined}) q WHERE q.x = 'b')", ""
                    yield "read", "t", f"o.id IN (SELECT id FROM ({combined}) q WHERE q.x IS NULL)", ""
    # a quoted text is of the type of each value it is compared with
    other = "11111111-1111-1111-1111-111111111111"
    for constant in (UUID, UUID.upper(), other):
        for negation in ("", "NOT "):
            for items in (f"o.u, '{UUID.upper()}'", f"'{UUID.upper()}', o.u", f"o.u, '{UUID}'", "o.u, 'zz'", "o.u, NULL", "o.u, o.t",
                          "o.t, 'zz'", f"o.u, '{UUID.upper()}'::uuid", f"'{UUID.upper()}'::uuid, '{UUID}'", "COALESCE(o.u, NULL), 'b'"):
                yield "read", "u", f"'{constant}' {negation}IN ({items})", ""
                yield "condition", "u", f"'{constant}' {negation}IN ({items})", ""
            for low, high in (("o.u", f"'{UUID.upper()}'"), ("o.u", "'b'"), ("'0'", "o.u"), (f"'{UUID.upper()}'", "o.u"), ("NULL", "o.u"),
                              ("o.t", "o.u"), (f"'{UUID.upper()}'::uuid", "'zz'")):
                yield "read", "u", f"'{constant}' {negation}BETWEEN {low} AND {high}", ""
                yield "condition", "u", f"'{constant}' {negation}BETWEEN {low} AND {high}", ""
    # a parameter declared a UUID is one in an ON, a HAVING and a derived table
    for value in ("$1", "COALESCE($1, $1)", "COALESCE(NULL, $1)", "CASE WHEN a.i > 9 THEN $1 ELSE $1 END", "GREATEST($1, $1)", "NULLIF($1, NULL)"):
        for text in (UUID, UUID.upper(), other, NULL_PARAMETER):
            for predicate in (f"o.id IN (SELECT b.id FROM corpus a JOIN corpus b ON a.id = b.id AND {value} = b.u)",
                              f"o.id IN (SELECT b.id FROM corpus a LEFT JOIN corpus b ON b.u = {value})",
                              f"o.u IN (SELECT u FROM corpus a GROUP BY u, i HAVING u = {value})",
                              f"o.id IN (SELECT b.id FROM (SELECT id, {value} AS k FROM corpus a) q JOIN corpus b ON q.k = b.u)",
                              f"o.u IN (SELECT {value} FROM corpus a)"):
                yield "read", "u", predicate, f"uuid:{text}"
    # the text of a number is ordered as a text, also where its type is a guess (a decimal is not cast)
    for function in ("max", "min"):
        for value in ("CASE WHEN id = 1 THEN NULL ELSE n END", "COALESCE(NULL, n)", "CASE WHEN id = 1 THEN NULL ELSE i END"):
            yield "read", "t", f"o.id = 1 AND 'x' <> (SELECT {function}(({value})::text) FROM corpus)", ""
            for bound in ("'2'", "'10'", "'5'"):
                yield "read", "t", f"o.id = 1 AND {bound} < (SELECT {function}(({value})::text) FROM corpus)", ""
    # integers and floats of several types have one order, whatever the order of the rows
    for function in ("max", "min"):
        for value in ("CASE WHEN id > 2 THEN i ELSE 0::bigint END", "COALESCE(i, b)", "CASE WHEN id > 2 THEN f ELSE i END", "GREATEST(i, b)"):
            for column in ("b", "f"):
                yield "read", column, f"o.{column} = (SELECT {function}({value}) FROM corpus)", ""
                yield "read", column, f"o.{column} < (SELECT {function}({value}) FROM corpus)", ""
    # a UUID is written as its text is output, whatever takes it
    for cast in ("", "::text", "::uuid", "::uuid::text", "::text::uuid::text", "::varchar(20)"):
        for value, parameter in ((f"$1{cast}", "uuid:" + UUID.upper()), (f"'{UUID.upper()}'::uuid{cast}", "")):
            yield "write", "t", value, parameter
            yield "assign", "t", value, parameter
    for value in ("'nope'::uuid::text", "'nope'::uuid"):
        yield "write", "t", value, ""
    # a NULL parameter has its declared type
    for name in ("numeric", "time", "int8", "float8", "date"):
        for column in ("n", "f", "i"):
            for value in ("-$1", "-(-$1)", "-$1 + 1", f"COALESCE(-$1, o.{column})"):
                if name in ("numeric", "int8", "float8"):
                    yield "assign", column, value, f"{name}:{NULL_PARAMETER}"
    for predicate in ("o.tm = $1 OR o.i = 1", "o.tm IN ($1, '10:00') OR o.i = 1", "o.tm BETWEEN $1 AND $1 OR o.i = 1", "$1 IS NULL OR o.tm = $1"):
        yield "read", "tm", predicate, f"time:{NULL_PARAMETER}"
        yield "condition", "tm", predicate, f"time:{NULL_PARAMETER}"
    # a set operation gives a UUID column one type
    for value in ("CASE WHEN i > 9 THEN NULL ELSE u END", "COALESCE(NULL, u)", f"CASE WHEN i > 9 THEN '{UUID.upper()}' ELSE u END", "u"):
        for other in ("NULL", f"'{UUID.upper()}'", "'none'", "t", "u"):
            for operation in ("UNION ALL", "UNION", "INTERSECT", "EXCEPT"):
                for left, right in ((value, other), (other, value)):
                    combined = f"SELECT id, {left} AS x FROM corpus {operation} SELECT id, {right} FROM corpus"
                    yield "read", "u", f"o.id IN (SELECT id FROM ({combined}) q WHERE q.x = '{UUID}')", ""
                    yield "read", "u", f"o.id IN (SELECT id FROM ({combined}) q WHERE q.x IS NULL)", ""
    for value in ("NULL", f"'{UUID.upper()}'"):
        for starred in (f"SELECT *, CASE WHEN i > 9 THEN NULL ELSE u END AS x FROM corpus UNION ALL SELECT *, {value} FROM corpus",
                        f"SELECT a.*, {value} AS x, b.* FROM (SELECT id FROM corpus) a JOIN (SELECT id AS k FROM corpus) b ON a.id = b.k "
                        "UNION ALL SELECT id, COALESCE(NULL, u), id FROM corpus"):
            yield "read", "u", f"o.id IN (SELECT id FROM ({starred}) q WHERE q.x = '{UUID}')", ""
    three = "SELECT id, NULL AS x FROM corpus UNION ALL SELECT id, u FROM corpus UNION ALL SELECT id, NULL FROM corpus"
    yield "read", "u", f"o.id IN (SELECT id FROM ({three}) q WHERE q.x = '{UUID}')", ""
    # a parameter an upsert's SET only tests for NULL has any type
    for column, name, value in (("d", "date", "2026-07-07"), ("ts", "timestamp", "2026-07-07 10:00:00"), ("tz", "timestamptz", "2026-07-07 10:00:00+00"),
                                ("tm", "time", "10:00:00"), ("n", "numeric", "7.5"), ("u", "uuid", UUID), ("f", "float8", "7.5"),
                                ("i", "int4", "7"), ("v", "varchar", "abc"), ("o", "bool", "true")):
        for text in (value, NULL_PARAMETER):
            for assigned in (f"CASE WHEN $1 IS NOT NULL THEN $1 ELSE o.{column} END", f"CASE WHEN ($1) IS NULL THEN o.{column} ELSE $1 END"):
                yield "assign", column, assigned, f"{name}:{text}"
            for declared in (name, "unknown"):
                yield "assign", "i", "CASE WHEN $1 IS NULL THEN 1 ELSE 2 END", f"{declared}:{text}"
    # a text column and a number have no comparison, whatever the row holds
    for predicate in ("o.t = 7", "o.t < 1.5", "o.t = true", "o.t IN (7)", "o.t BETWEEN 1 AND 2", "o.t = o.i", "NULLIF(o.t, 7) IS NULL"):
        yield "read", "t", predicate, ""
        yield "condition", "t", predicate, ""
        yield "assign", "i", f"CASE WHEN {predicate} THEN 5 ELSE 6 END", ""
    # a parameter an upsert's SET compares keeps its type
    for name, value, other in (("date", "2026-7-9", "2026-07-09"), ("timestamp", "2026-07-07", "2026-07-07 00:00"),
                               ("timestamptz", "2026-07-07 10:00:00+00", "2026-07-07 10:00+00"), ("time", "10:00", "10:00:00"),
                               ("numeric", "7.50", "7.5"), ("bpchar", "a ", "a"), ("uuid", UUID.upper(), UUID),
                               ("float8", "7.50", "7.5"), ("int4", "7", "7"), ("bool", "t", "true"), ("text", "a", "a")):
        for declared in (name, "unknown"):
            for assigned in (f"CASE WHEN $1 = '{other}' THEN 5 ELSE 6 END", f"CASE WHEN $1 IN ('{other}') THEN 5 ELSE 6 END",
                             f"CASE $1 WHEN '{other}' THEN 5 ELSE 6 END", f"CASE WHEN $1 > '{other}' THEN 5 ELSE 6 END",
                             f"CASE WHEN NULLIF($1, '{other}') IS NULL THEN 5 ELSE 6 END", "CASE WHEN o.t = $1 THEN 5 ELSE 6 END"):
                yield "assign", "i", assigned, f"{declared}:{value}"
    for column, name, value in (("d", "date", "2026-10-01"), ("ts", "timestamp", "2026-10-01")):
        for assigned in ("LEAST($1, '2026-9-30')", "GREATEST($1, '2026-9-30')", "NULLIF($1, '2026-10-1')"):
            yield "assign", column, assigned, f"{name}:{value}"
    # "the new value if one is given", of every column's type
    for column, name, value in (("d", "date", "2026-07-07"), ("ts", "timestamp", "2026-07-07 10:00:00"),
                                ("ts", "date", "2026-07-07"), ("tz", "timestamptz", "2026-07-07 10:00:00+00"),
                                ("tm", "time", "10:00:00"), ("i", "int4", "7"), ("b", "int8", "7"), ("s", "int2", "7"),
                                ("n", "numeric", "7.5"), ("f", "float8", "7.5"), ("r", "float4", "7.5"),
                                ("o", "bool", "true"), ("v", "varchar", "abc"), ("u", "uuid", UUID)):
        for declared in (name, "unknown"):
            for text in (value, NULL_PARAMETER):
                for assigned in ("$1", f"COALESCE($1, o.{column})", f"CASE WHEN o.id > 0 THEN $1 ELSE o.{column} END"):
                    yield "assign", column, assigned, f"{declared}:{text}"
    for column in ("i", "b", "n", "f", "d", "o", "u", "t"):
        yield "assign", column, "('1'::text)", ""
        yield "assign", column, "(('1')::text)", ""
    # the column in parentheses, and the other spellings of a string constant
    for column, value in (("i", "1"), ("t", "'a'"), ("d", "'2026-01-15'"), ("u", f"'{UUID}'")):
        yield "where", column, f"({column}) = {value}", ""
        yield "where", column, f"({column}) IN ({value}) AND (id) > 0", ""
    for value in ("E'a'", "E'\\x61'", "$$a$$", "U&'\\0061'", "E'a_b'", "E'\\'a'"):
        yield "where", "t", f"t = {value}", ""
        yield "where", "t", f"t <> {value}", ""
        yield "where", "t", f"t LIKE {value}", ""
    yield "where", "i", "i = E'1'", ""
    yield "where", "i", "i <> E'x'", ""
    for value in ("abc", NULL_PARAMETER):
        yield "assign", "t", "$1", f"text:{value}"
        yield "assign", "t", "COALESCE($1, o.t)", f"text:{value}"
    yield "assign", "u", "$1", f"text:{NULL_PARAMETER}"
    yield "assign", "u", "$1", f"unknown:{NULL_PARAMETER}"
    for column in ("t", "n", "f", "r", "b", "i", "s"):
        for value in NEGATED_MINIMUM + NUMERIC_CASTS:
            yield "write", column, value, ""
            yield "assign", column, value, ""
    for value in NUMERIC_CASTS:
        for column in ("n", "f"):
            yield "where", column, f"{column} = {value}", ""
            yield "where", column, f"{column} <> {value}", ""
    for values in (WRITES, ASSIGNED):
        for column, texts in values.items():
            for value in texts:
                yield "assign", column, value, ""
    for name in TYPE_NAMES:
        for text in TYPED_TEXTS:
            literal = f"{name} {text}"
            for column in ("t", "i", "n"):
                yield "write", column, literal, ""
                yield "assign", column, literal, ""
                yield "where", column, f"{column} <> {literal}", ""
            yield "write", "t", f"({literal})::text", ""
            yield "where", "t", f"t = ({literal})::text", ""
            yield "where", "t", f"t NOT LIKE {literal}", ""
    for column in ("d", "ts", "tz", "tm"):
        for value in ("5", "5::int", "INT '5'", "BIGINT '5'"):
            yield "write", column, value, ""
            yield "assign", column, value, ""
    # A date constant in an upsert, beside what is no constant.
    for literal in ("DATE '2026-01-20'", "'2026-01-20'::date", "CAST('2026-01-20' AS DATE)"):
        for value in (f"CASE WHEN o.i > 0 THEN {literal} ELSE o.d END", f"COALESCE(o.d, {literal})", f"CASE WHEN o.id = 1 THEN o.d ELSE {literal} END"):
            yield "assign", "d", value, ""
        for predicate in (f"o.d < {literal}", f"o.d = {literal}", f"o.d >= {literal} OR o.id = 1", f"o.d BETWEEN {literal} AND DATE '9999-12-31'", f"o.d IN ({literal}, DATE '2026-01-15')"):
            yield "condition", "d", predicate, ""
    for name in ("TIME(0)", "TIME(3)", "TIME(6)"):
        for text in ("'10:00:00.7'", "'5:00'", "'10:00:00.123'", "'23:59:59.4'", "'xx'"):
            for column in ("tm", "t"):
                for value in (f"{name} {text}", f"{text}::{name}"):
                    yield "write", column, value, ""
                    yield "assign", column, value, ""
    for column in ("d", "ts", "tz", "tm"):
        for value in ("true::int", "(BOOLEAN 'on')::int"):
            yield "write", column, value, ""
            yield "assign", column, value, ""
    for name in ("TIMESTAMP(0)", "TIMESTAMP(3)", "TIMESTAMP(6)", "TIMESTAMP(0) WITH TIME ZONE"):
        for text in ("'2026-01-15 23:59:59'", "'2026-01-15 23:59:59.7'", "'2026-01-15 10:00:00.123456'", "'1999-12-31 23:59:59.5'"):
            for column in ("d", "ts", "tz", "t"):
                # A column keeps milliseconds (TD-PGWIRE-PARITY-2).
                if column in ("ts", "tz") and name == "TIMESTAMP(6)" and "123456" in text:
                    continue
                for value in (f"{name} {text}", f"CAST({text} AS {name})"):
                    yield "write", column, value, ""
    # A text its length cuts is a value of no other type, unless a cast gives it one.
    for text, length in (("2026-01-15", 2), ("10:00:00", 2), ("31x", 2), ("truex", 4), ("2026-01-15x", 10), ("abc", 2), ("5   ", 2)):
        for name in ("CHAR", "VARCHAR"):
            for column in ("i", "b", "f", "n", "o", "d", "ts", "t"):
                for value in (f"{name}({length}) '{text}'", f"'{text}'::{name}({length})"):
                    yield "write", column, value, ""
                    yield "assign", column, value, ""
    # Nor does a second cast to a text type, or a CASE or COALESCE around it.
    for value, columns in (("'31x'::varchar(2)", ("i", "n", "f", "t")), ("CHAR(2) '31x'", ("i", "n", "t")), ("12345::varchar(2)", ("i", "b", "t")),
                           ("'truex'::varchar(4)", ("o", "t")), ("'2026-01-15x'::varchar(10)", ("d", "ts", "t")), ("'10:00:00x'::varchar(8)", ("tm", "t"))):
        for column in columns:
            for cast in ("::text", "::varchar", "::varchar(20)", "::char(20)", "::bpchar"):
                yield "write", column, f"({value}){cast}", ""
                yield "assign", column, f"({value}){cast}", ""
            # The engine does not cut a number's text (TD-PGWIRE-PARITY-2).
            if column == "t" and value.startswith("1"):
                continue
            for outer in ("COALESCE({}, NULL)", "COALESCE(NULL, ({})::text)", "CASE WHEN o.i > 0 THEN {} END", "CASE WHEN o.i > 0 THEN NULL ELSE {} END"):
                yield "assign", column, outer.format(value), ""
    for value, column in (("'2026-01-15x'::varchar(10)::date", "d"), ("(CHAR(2) '31x')::int", "i"), ("'truex'::char(4)::boolean", "o"), ("'1.5x'::varchar(3)::numeric", "n")):
        yield "write", column, value, ""
        yield "assign", column, value, ""
    # A typed literal beside a parameter.
    for column, literal, name, text in (("i", "INT '1'", "int4", "10"), ("t", "CHAR 'a'", "text", "abc"), ("d", "DATE '2026-01-15'", "date", "1999-12-31"),
                                        ("n", "NUMERIC ' 1.5 '", "numeric", "10")):
        yield "where", column, f"{column} IN ({literal}, $1)", f"{name}:{text}"
        yield "where", column, f"{column} = $1 OR {column}::text = ({literal})::text", f"{name}:{text}"
        yield "where", "t", f"{column} <> $1 AND t NOT LIKE CHAR 'ab%'", f"{name}:{text}"
    for value in AFTER_A_TYPE:
        for column in ("i", "t"):
            yield "write", column, value, ""
            yield "assign", column, value, ""
            yield "where", column, f"{column} <> {value}", ""


class Side:
    """One server, holding the corpus table under a name of this worker's."""

    def __init__(self, port, database, worker=0):
        self.table = f"corpus_{worker}"
        self.connection = wire.Conn("127.0.0.1", port, "postgres", database)
        self.run("SET timezone = 'UTC'")
        self.run("DROP TABLE IF EXISTS corpus")
        self.must(CREATE)
        for key in ROWS:
            self.must(self.insert(key))

    @staticmethod
    def insert(key):
        names = ", ".join(COLUMNS)
        return f"INSERT INTO corpus (id, {names}) VALUES ({key}, {', '.join(ROWS[key])})"

    def run(self, sql, parameter=""):
        """The rows of a statement, or its SQLSTATE."""
        sql = re.sub(r"\bcorpus\b", self.table, sql, flags=re.IGNORECASE)
        if parameter:
            name, text = parameter.split(":", 1)
            value = None if text == NULL_PARAMETER else text.encode()
            for message in (wire.parse("", sql, [OIDS[name]]), wire.bind("", "", [value], 0),
                            wire.execute(), wire.SYNC):
                self.connection.send(*message)
            messages = self.connection.read_until_ready()
        else:
            messages = self.connection.simple(sql)
        refused = wire.error_code(messages)
        if refused is not None:
            return refused.split(":")[0]
        return [[None if cell is None else cell.decode() for cell in row]
                for row in wire.data_rows(messages)]

    def must(self, sql):
        answer = self.run(sql)
        if isinstance(answer, str):
            raise SystemExit(f"{sql}: {answer}")
        return answer

    def answer(self, kind, column, text, parameter):
        if kind == "select":
            rows = self.run(f"SELECT {text}")
            return "!" + rows if isinstance(rows, str) else shown(rows[0][0])
        if kind == "where":
            return self.where(text, parameter)
        if kind == "read":
            read = self.run(f"SELECT id, count(*) FROM corpus AS o WHERE {text} GROUP BY id", parameter)
            return "!" + read if isinstance(read, str) else listed(read)
        if kind == "condition":
            return self.condition(text, parameter)
        if kind == "assign":
            return self.assign(column, text, parameter)
        return self.write(column, text, parameter)

    def where(self, predicate, parameter):
        read = self.run(f"SELECT id FROM corpus WHERE {predicate}", parameter)
        answers = {"SELECT": "!" + read if isinstance(read, str) else listed(read)}
        self.must("UPDATE corpus SET hit = NULL WHERE id > 0")
        done = self.run(f"UPDATE corpus SET hit = 1 WHERE {predicate}", parameter)
        answers["UPDATE"] = "!" + done if isinstance(done, str) else listed(
            self.must("SELECT id FROM corpus WHERE hit = 1"))
        done = self.run(f"DELETE FROM corpus WHERE {predicate}", parameter)
        left = {int(row[0]) for row in self.must("SELECT id FROM corpus")}
        gone = [key for key in ROWS if key not in left]
        for key in gone:
            self.must(self.insert(key))
        if isinstance(done, str) and gone:
            raise SystemExit(f"DELETE … WHERE {predicate} answered {done} and took {gone}")
        answers["DELETE"] = "!" + done if isinstance(done, str) else listed([[key] for key in gone])
        return agreed(predicate, answers)

    def condition(self, predicate, parameter):
        """The rows an upsert of every row updates."""
        done = self.run(f"INSERT INTO corpus (id) VALUES {', '.join(f'({key})' for key in ROWS)} "
                        f"ON CONFLICT (id) DO UPDATE SET hit = 1 WHERE {named(predicate)}", parameter)
        marked = listed(self.must("SELECT id FROM corpus WHERE hit = 1"))
        self.must("UPDATE corpus SET hit = NULL WHERE id > 0")
        if isinstance(done, str) and marked:
            raise SystemExit(f"the upsert WHERE {predicate} answered {done} and updated {marked}")
        return "!" + done if isinstance(done, str) else marked

    def assign(self, column, value, parameter):
        self.must("INSERT INTO corpus (id) VALUES (108)")
        done = self.run("INSERT INTO corpus (id) VALUES (108) "
                        f"ON CONFLICT (id) DO UPDATE SET {column} = {named(value)}", parameter)
        stored = self.must(f"SELECT {column} FROM corpus WHERE id = 108")[0][0]
        self.must("DELETE FROM corpus WHERE id > 107")
        return "!" + done if isinstance(done, str) else shown(stored)

    def write(self, column, value, parameter):
        answers = {}
        for name, sql in (("INSERT", f"INSERT INTO corpus (id, {column}) VALUES (109, {value})"),
                          ("UPDATE", f"UPDATE corpus SET {column} = {value} WHERE id = 108")):
            self.must("INSERT INTO corpus (id) VALUES (108)")
            done = self.run(sql, parameter)
            key = 109 if name == "INSERT" else 108
            answers[name] = "!" + done if isinstance(done, str) else shown(
                self.must(f"SELECT {column} FROM corpus WHERE id = {key}")[0][0])
            self.must("DELETE FROM corpus WHERE id > 107")
        return agreed(value, answers)


def named(text):
    """An upsert's expression, its `o` the table: an INSERT reads no alias here."""
    return re.sub(r"\bo\.", "corpus.", text)


def shown(value):
    return "NULL" if value is None else "=" + value


def listed(rows):
    return ",".join(str(key) for key in sorted(int(row[0]) for row in rows))


def agreed(text, answers):
    """One answer where the statements of a case agree, else each its own."""
    return answers.popitem()[1] if len(set(answers.values())) == 1 else " ".join(
        f"{name}:{answer}" for name, answer in answers.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--postgresql", type=int, required=True)
    parser.add_argument("--postgresql-database", default="postgres")
    parser.add_argument("--server", type=int, required=True)
    parser.add_argument("--report", action="store_true", help="print the differences, write nothing")
    parser.add_argument("--jobs", type=int, default=6, help="connections to each server")
    options = parser.parse_args()

    def answers(worker, asked):
        reference = Side(options.postgresql, options.postgresql_database, worker)
        server = Side(options.server, "postgres", worker)
        found = [(reference.answer(*case), server.answer(*case)) for case in asked]
        for side in (reference, server):
            side.must("DROP TABLE corpus")
        return found

    asked = list(dict.fromkeys(cases()))
    with ThreadPoolExecutor(options.jobs) as workers:
        parts = list(workers.map(answers, range(options.jobs),
                                 [asked[worker::options.jobs] for worker in range(options.jobs)]))
    lines, wrong, refused, accepted = [], [], [], []
    for at, case in enumerate(asked):
        expected, got = parts[at % options.jobs][at // options.jobs]
        if got != expected:
            if got.startswith("!") and " " not in got:
                kind = refused
            elif case[0] in ("write", "assign") and expected == "!42804" and got.startswith(("=", "NULL")):
                kind = accepted
            else:
                kind = wrong
            kind.append((case, expected, got))
        lines.append("\t".join((*case, expected, "" if got == expected else got)))
    print(f"{len(lines)} cases, {len(refused)} refused or refused otherwise, "
          f"{len(accepted)} stored where PostgreSQL refuses, {len(wrong)} wrong")
    for (kind, column, text, parameter), expected, got in wrong + (accepted + refused if options.report else []):
        print(f"  {kind} {column} {text} {parameter}\n      PostgreSQL {expected}\n      server     {got}")
    if wrong:
        raise SystemExit("an accepted answer is not PostgreSQL's: nothing written")
    if not options.report:
        setup = [CREATE, *(Side.insert(key) for key in ROWS), ""]
        FIXTURE.write_text("\n".join(setup + lines) + "\n")


if __name__ == "__main__":
    main()
