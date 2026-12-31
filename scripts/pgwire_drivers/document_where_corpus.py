#!/usr/bin/env python3
"""Record PostgreSQL 19's answers for the WHERE of a SELECT on a document table.

    document_where_corpus.py [--port 55434]

Asks a PostgreSQL 19, the oracle, which ids each clause keeps on a table of four documents and
which SQLSTATE it answers each faulting statement by. It writes two files, the versioned lists
that two tests replay on a table made with `USING DOCUMENT`:
`the_where_of_a_select_on_a_document_table_is_postgresql_s`
(tests/document_json_pgwire_e2e.rs) over pgwire on a running server, and the unit tests of
src/network/postgres/document_select.rs without a server. The agreeing count only goes up: a
clause that leaves a list is a ratchet lost.

Both files start with the CREATE of the PostgreSQL table and its four INSERTs as comment lines.
After them one line is one clause:

    name <TAB> clause <TAB> clause for PostgreSQL <TAB> PostgreSQL's answer

`clause` is what follows `WHERE` in the statement sent to ProximaDB; a line whose clause is
empty has no WHERE. `\\n` in it is a line break. `clause for PostgreSQL` says the same on the
table `docw (id TEXT PRIMARY KEY, document JSONB)`, where `$.n` is `(document->>'n')::int`.

* `tests/fixtures/pgwire_document_where.tsv`: the answer is the list of the ids PostgreSQL keeps,
  in their order.
* `tests/fixtures/pgwire_document_where_errors.tsv`: the answer is the SQLSTATE PostgreSQL
  refuses the statement by.

The script stops when the oracle is not a PostgreSQL 19, when PostgreSQL answers an error
where rows are expected, or no row, and when it answers rows where an error is expected.
"""

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import pgwire_probe as wire  # noqa: E402

FIXTURES = pathlib.Path(__file__).parents[2] / "tests/fixtures"
ROWS_FILE = FIXTURES / "pgwire_document_where.tsv"
ERRORS_FILE = FIXTURES / "pgwire_document_where_errors.tsv"
HOST, USER, DATABASE = "127.0.0.1", "postgres", "postgres"
TABLE = "docw"
CREATE = f"CREATE TABLE {TABLE} (id TEXT PRIMARY KEY, document JSONB)"
DOCUMENTS = [
    ("a", {"n": 1, "t": "x", "s": "p AND q"}),
    ("b", {"n": 2, "t": "x", "s": "p"}),
    ("c", {"n": 3, "t": "y", "s": "q"}),
    ("d", {"n": 4, "t": "y", "s": "p AND q"}),
]
NUMBER = "(document->>'n')::int"
# name, the clause ProximaDB is sent, the clause PostgreSQL is sent.
CLAUSES = [
    ("equal", "$.n = 1", f"{NUMBER} = 1"),
    ("two comparisons", "$.n > 1 AND $.t = 'x'", f"{NUMBER} > 1 AND document->>'t' = 'x'"),
    ("or", "$.n = 1 OR $.n = 2", f"{NUMBER} = 1 OR {NUMBER} = 2"),
    ("and with or", "$.t = 'x' AND ($.n = 1 OR $.n = 3)", f"document->>'t' = 'x' AND ({NUMBER} = 1 OR {NUMBER} = 3)"),
    ("another column", "$.t = 'x' AND id = 'a'", "document->>'t' = 'x' AND id = 'a'"),
    ("only another column", "id = 'a'", "id = 'a'"),
    ("function", "$.t = 'x' AND length($.s) = 1", "document->>'t' = 'x' AND length(document->>'s') = 1"),
    ("reversed", "$.t = 'x' AND 2 = $.n", f"document->>'t' = 'x' AND 2 = {NUMBER}"),
    ("not", "$.t = 'x' AND NOT $.n = 1", f"document->>'t' = 'x' AND NOT {NUMBER} = 1"),
    ("quoted and", "$.s = 'p AND q'", "document->>'s' = 'p AND q'"),
    ("lower-case and", "$.t = 'x' and $.n = 1", f"document->>'t' = 'x' and {NUMBER} = 1"),
    ("line break", "$.t = 'x'\nAND $.n = 1", f"document->>'t' = 'x'\nAND {NUMBER} = 1"),
    ("in", "$.n IN (1,2)", f"{NUMBER} IN (1,2)"),
    ("between", "$.n BETWEEN 2 AND 3", f"{NUMBER} BETWEEN 2 AND 3"),
    ("is null", "$.nosuch IS NULL AND $.n = 1", f"document->>'nosuch' IS NULL AND {NUMBER} = 1"),
    ("arrow beside a path", "document->>'t' = 'x' AND $.n = 1", f"document->>'t' = 'x' AND {NUMBER} = 1"),
    ("arrow alone", "document->>'t' = 'x'", "document->>'t' = 'x'"),
    ("not equal", "$.n <> 1", f"{NUMBER} <> 1"),
    ("like", "$.t LIKE 'x%'", "document->>'t' LIKE 'x%'"),
    ("order by", "$.n > 2 ORDER BY id", f"{NUMBER} > 2 ORDER BY id"),
    ("limit and offset", "$.n > 0 LIMIT 1 OFFSET 3", f"{NUMBER} > 0 LIMIT 1 OFFSET 3"),
    ("no where", "", ""),
]
ERRORS = [
    ("a syntax error", "$.n =", f"{NUMBER} ="),
    ("a column the table does not have", "nosuch = 1", "nosuch = 1"),
    ("a WHERE that is a number", "1", "1"),
    ("a WHERE that is JSON", "document->'n'", "document->'n'"),
    ("a number added to a text", "$.n + $.t = 1", f"{NUMBER} + document->>'t' = 1"),
    ("a zero divisor", "$.n / 0 = 1", f"{NUMBER} / 0 = 1"),
    ("an overflow", "$.n + 9223372036854775807 = 1", f"{NUMBER} + 9223372036854775807 = 1"),
    ("an order by a place beyond the list", "$.n = 1 ORDER BY 4", f"{NUMBER} = 1 ORDER BY 4"),
]


def ask(conn, sql):
    """PostgreSQL's answer: the SQLSTATE and the message of its error, or `None`, and the rows."""
    answer = wire.bind_execute(conn, sql, [], 0)
    return answer["error"], [row[0] for row in answer["rows"]]


def escaped(text):
    return text.replace("\\", "\\\\").replace("\n", "\\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=55434, help="the oracle's port (default 55434)")
    args = parser.parse_args()
    conn = wire.Conn(HOST, args.port, USER, DATABASE)
    try:
        error, rows = ask(conn, "SELECT current_setting('server_version_num')::int / 10000")
        major = rows[0] if not error and rows else None
        if major != "19":
            raise SystemExit(f"the oracle on port {args.port} is not a PostgreSQL 19: {error or rows}")

        ask(conn, f"DROP TABLE IF EXISTS {TABLE}")
        error, _ = ask(conn, CREATE)
        if error:
            raise SystemExit(f"PostgreSQL refused {CREATE!r}: {error}")
        for name, document in DOCUMENTS:
            literal = "'" + json.dumps(document) + "'::jsonb"
            error, _ = ask(conn, f"INSERT INTO {TABLE} VALUES ('{name}', {literal})")
            if error:
                raise SystemExit(f"PostgreSQL refused the document {name}: {error}")

        table = [f"-- PostgreSQL 19's answers on: {CREATE}"]
        table += [f"--   ('{name}', '{json.dumps(document)}')" for name, document in DOCUMENTS]
        table.append("--")
        rows_lines = list(table)
        for name, clause, pg_clause in CLAUSES:
            where = f" WHERE {pg_clause}" if pg_clause else ""
            error, ids = ask(conn, f"SELECT id FROM {TABLE}{where}")
            if error:
                raise SystemExit(f"PostgreSQL refuses the clause {name}: {error}")
            if not ids:
                raise SystemExit(f"PostgreSQL answers no row for {name}: {ids}")
            rows_lines.append("\t".join([name, escaped(clause), escaped(pg_clause), " ".join(ids)]))
        ROWS_FILE.write_text("\n".join(rows_lines) + "\n")
        print(f"wrote {ROWS_FILE.name}: {len(CLAUSES)} clauses")

        errors_lines = list(table)
        for name, clause, pg_clause in ERRORS:
            error, ids = ask(conn, f"SELECT id FROM {TABLE} WHERE {pg_clause}")
            if not error:
                raise SystemExit(f"PostgreSQL answers rows for the clause {name}: {ids}")
            sqlstate = error.split(":")[0]
            errors_lines.append(
                "\t".join([name, escaped(clause), escaped(pg_clause), sqlstate])
            )
        ERRORS_FILE.write_text("\n".join(errors_lines) + "\n")
        print(f"wrote {ERRORS_FILE.name}: {len(ERRORS)} clauses")

        ask(conn, f"DROP TABLE {TABLE}")
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
