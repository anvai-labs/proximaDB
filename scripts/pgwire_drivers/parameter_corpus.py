#!/usr/bin/env python3
"""Record and replay the ParameterDescription corpus.

The corpus files (src/network/postgres/testdata/param_inference_pg19_*.tsv)
hold one statement per line with PostgreSQL's answer to a Parse that declares
no parameter types followed by Describe(statement): the OIDs, `-` for none, or
`E:<SQLSTATE>` for a refusal. The unit test
`param_inference::tests::the_corpus_answers_as_postgresql_19_does_or_is_a_known_limit`
replays them against the server's inference; this script talks to live servers.

    # re-record PostgreSQL's answers (keeps each line's status and reason)
    parameter_corpus.py record --port 55434 CORPUS.tsv [...]

    # ask a running server and classify each case against the recorded answer
    parameter_corpus.py compare --port 5433 CORPUS.tsv [...]

Both servers need `probe_types(id int4, big int8, fl float8, flag bool,
name text, ts timestamp, u uuid)` and `"Users"(id int8, "userName" text,
"createdAt" timestamp)` (quoted mixed-case names); both modes create a missing
one.
A case is `match` (the same answer), `limit` (one side refuses where the other
answers, or both refuse with different SQLSTATEs) or `WRONG` (both report OIDs
and they differ): WRONG is never acceptable, since a driver encodes the value
by the OID it is told.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pgwire_probe as wire  # noqa: E402

PROBE_TABLES = [
    (
        "SELECT id FROM probe_types LIMIT 1",
        "CREATE TABLE probe_types (id INT, big BIGINT, fl DOUBLE PRECISION, flag BOOLEAN, "
        "name TEXT, ts TIMESTAMP, u UUID)",
    ),
    (
        'SELECT id FROM "Users" LIMIT 1',
        'CREATE TABLE "Users" (id BIGINT, "userName" TEXT, "createdAt" TIMESTAMP)',
    ),
]


def answer(conn: wire.Conn, sql: str) -> str:
    described = wire.describe_statement(conn, sql)
    if described["error"]:
        return "E:" + described["error"].split(":", 1)[0]
    oids = described["oids"]
    return ",".join(str(oid) for oid in oids) if oids else "-"


def classify(postgres: str, server: str) -> str:
    if postgres == server:
        return "match"
    if not postgres.startswith("E:") and not server.startswith("E:"):
        return "WRONG"
    return "limit"


def read_corpus(path: str) -> list[tuple[str, list[str]]]:
    lines: list[tuple[str, list[str]]] = []
    with open(path, encoding="utf-8") as corpus:
        for line in corpus:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                lines.append((line, []))
            else:
                lines.append((line, line.split("\t")))
    return lines


def record(conn: wire.Conn, path: str) -> int:
    changed = 0
    out = []
    for line, fields in read_corpus(path):
        if not fields:
            out.append(line)
            continue
        postgres, status, sql, *rest = fields
        recorded = answer(conn, sql)
        if recorded != postgres:
            changed += 1
            print(f"changed: {postgres} -> {recorded}  {sql}")
        out.append("\t".join([recorded, status, sql, *rest]))
    with open(path, "w", encoding="utf-8") as corpus:
        corpus.write("\n".join(out) + "\n")
    print(f"{path}: {changed} answers changed")
    return 0


def compare(conn: wire.Conn, path: str) -> int:
    counts = {"match": 0, "limit": 0, "WRONG": 0}
    drift = 0
    for _, fields in read_corpus(path):
        if not fields:
            continue
        postgres, status, sql, *_ = fields
        server = answer(conn, sql)
        kind = classify(postgres, server)
        counts[kind] += 1
        if kind == "WRONG" or kind != status:
            drift += 1
            print(f"{kind:5} (corpus: {status})  PostgreSQL {postgres}, server {server}  {sql}")
    print(f"{path}: {counts['match']} match, {counts['limit']} limit, {counts['WRONG']} WRONG, "
          f"{drift} differ from the corpus status")
    return 1 if counts["WRONG"] or drift else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["record", "compare"])
    parser.add_argument("corpus", nargs="+")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--user", default="postgres")
    parser.add_argument("--database", default="postgres")
    args = parser.parse_args()
    conn = wire.Conn(args.host, args.port, args.user, args.database)
    try:
        for check, create in PROBE_TABLES:
            if wire.error_code(conn.simple(check)) and wire.error_code(conn.simple(create)):
                print(f"could not run {create}", file=sys.stderr)
                return 2
        status = 0
        for path in args.corpus:
            status |= (record if args.mode == "record" else compare)(conn, path)
        return status
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
