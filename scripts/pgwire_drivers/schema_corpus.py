"""Record PostgreSQL's answers to the statements about schemas and names.

    schema_corpus.py "host=127.0.0.1 port=55434 user=postgres"

Reads the statements of tests/fixtures/pgwire_schema_corpus.tsv (the first column), runs
them on one connection to a new database, and writes the answers back (the second column):
``ERROR <sqlstate>``, ``OK``, or the rows as sorted JSON. An empty line starts a new
connection. ``the_recorded_answers_about_schemas_hold`` in
tests/pgwire_schema_names_e2e.rs replays the file. To add a statement, write its line
without an answer and record again.
"""

import json
import pathlib
import sys

import psycopg

FIXTURE = (
    pathlib.Path(__file__).resolve().parents[2]
    / "tests/fixtures/pgwire_schema_corpus.tsv"
)
DATABASE = "schema_corpus"


def answer(connection: psycopg.Connection, statement: str) -> str:
    """The answer in the simple protocol, where every value is text."""
    result = connection.pgconn.exec_(statement.encode())
    if result.error_message:
        return "ERROR " + result.error_field(psycopg.pq.DiagnosticField.SQLSTATE).decode()
    if result.status != psycopg.pq.ExecStatus.TUPLES_OK:
        return "OK"
    rows = [
        [
            None if (cell := result.get_value(row, column)) is None else cell.decode()
            for column in range(result.nfields)
        ]
        for row in range(result.ntuples)
    ]
    return json.dumps(sorted(rows, key=json.dumps), ensure_ascii=False)


def main() -> None:
    """Record the fixture against the server that the arguments name."""
    server = sys.argv[1]
    with psycopg.connect(server, dbname="postgres", autocommit=True) as admin:
        admin.execute(f"DROP DATABASE IF EXISTS {DATABASE}")
        admin.execute(f"CREATE DATABASE {DATABASE}")
        recorded = []
        connection = psycopg.connect(server, dbname=DATABASE, autocommit=True)
        for line in FIXTURE.read_text().splitlines():
            statement = line.split("\t")[0]
            if not statement:
                connection.close()
                connection = psycopg.connect(server, dbname=DATABASE, autocommit=True)
                recorded.append("")
            else:
                recorded.append(f"{statement}\t{answer(connection, statement)}")
        connection.close()
        admin.execute(f"DROP DATABASE {DATABASE}")
    FIXTURE.write_text("\n".join(recorded) + "\n")
    print(f"{sum(1 for line in recorded if line)} statements")


if __name__ == "__main__":
    main()
