"""Local native result comparison. No external catalog or benchmark data."""

import argparse
import hashlib
import json
import statistics
import tempfile
import time
from collections import Counter
from pathlib import Path

import psycopg
import pyarrow as pa
import pyarrow.flight as flight
from pyiceberg.catalog.sql import SqlCatalog
from runner import Server, qualification_sql, require, write_json

QUERIES = {
    "rows": "SELECT id FROM sample",
    "empty": "SELECT id FROM sample WHERE id < 0",
    "total": "SELECT SUM(id) FROM sample",
}


class Delivery(Server):
    def command(self):
        return [
            self.binary,
            "--flight-queries",
            self.path / "queries.json",
            *super().command()[1:],
        ]

    def register(self):
        pin = json.loads(self.pins.read_text())["sample"]
        with self.connect() as db:
            db.execute(
                qualification_sql("sample", [("id", "BIGINT", False)], pin, self.root)
            )

    def connect(self):
        return psycopg.connect(
            host="127.0.0.1",
            port=self.port,
            user="postgres",
            dbname="default",
            sslmode="disable",
            autocommit=True,
            passfile=str(self.path / "unused"),
            connect_timeout=10,
            cursor_factory=psycopg.ClientCursor,
        )


def prepare(host, values):
    cat = SqlCatalog("lab", uri="sqlite:///:memory:", warehouse=host.root.as_uri())
    cat.create_namespace("demo")
    table = cat.create_table(
        "demo.sample",
        schema=pa.schema([("id", pa.int64())]),
        location=(host.root / "sample").as_uri(),
        properties={"format-version": "2"},
    )
    table.append(pa.table({"id": pa.array(values, type=pa.int64())}))
    raw = Path(table.metadata_location.removeprefix("file://")).read_bytes()
    meta = json.loads(raw)
    pin = {
        "root": str(host.root / "sample"),
        "published_root": meta["location"],
        "metadata_uri": table.metadata_location,
        "metadata_sha256": hashlib.sha256(raw).hexdigest(),
        "table_uuid": meta["table-uuid"],
        "snapshot_id": str(meta["current-snapshot-id"]),
        "schema_id": meta["current-schema-id"],
        "fields": meta["schemas"][0]["fields"],
        "rows": len(values),
    }
    write_json(host.pins, {"sample": pin})
    write_json(host.path / "queries.json", QUERIES)


def arrow_read(client, name):
    ticket = flight.Ticket(b"proxima.native.v1/" + name.encode())
    return client.do_get(
        ticket, options=flight.FlightCallOptions(timeout=20)
    ).read_all()


def refused(client, name):
    try:
        arrow_read(client, name)
    except flight.FlightUnauthorizedError:
        return
    raise AssertionError("expected permission denied")


def compare(host, values, trials):
    timings = {}
    groups = {
        "rows": values,
        "empty": [],
        "total": [sum(v for v in values if v is not None)],
    }
    with (
        host.running() as child,
        host.connect() as db,
        flight.connect(f"grpc://127.0.0.1:{host.ports[3]}") as client,
    ):
        refused(client, "not_registered")
        refused(client, "SELECT id FROM sample")
        for key, expected in groups.items():
            sql = QUERIES[key]
            for run in range(trials + 1):
                for arm in ("flight", "pgwire") if run % 2 else ("pgwire", "flight"):
                    start = time.perf_counter()
                    if arm == "flight":
                        table = arrow_read(client, key)
                        fetched = time.perf_counter()
                        require(table.num_columns == 1, "unexpected schema")
                        if key != "total":
                            require(
                                table.schema.field(0).type == pa.int64(),
                                "wrong ID type",
                            )
                        actual = table.column(0).to_pylist()
                    else:
                        cursor = db.execute(sql)
                        fetched = time.perf_counter()
                        actual = [row[0] for row in cursor]
                    end = time.perf_counter()
                    require(actual == expected, f"{arm} {key} value mismatch")
                    if run:
                        for stage, stop in (("received", fetched), ("python", end)):
                            timings.setdefault(f"{key}.{arm}.{stage}", []).append(
                                (stop - start) * 1000
                            )
        child.stdin.write(b"off\n")
        child.stdin.flush()
        for _ in range(100):
            if b"GRANT_CHANGED" in (host.path / "server.out").read_bytes():
                break
            time.sleep(0.02)
        else:
            raise TimeoutError("host did not revoke")
        refused(client, "rows")
    receipts = [json.loads(x) for x in host.receipts.read_text().splitlines()]
    require(len(receipts) == 2 * len(groups) * (trials + 1), "execution count")
    require(
        all(x["route"] == "native" and x["backend"] == "ProximaDB" for x in receipts),
        "unexpected fallback",
    )
    require(
        Counter(x["sql"] for x in receipts)
        == {
            hashlib.sha256(sql.encode()).hexdigest(): 2 * (trials + 1)
            for sql in QUERIES.values()
        },
        "missing or duplicate statement receipts",
    )
    return {
        "receipts": len(receipts),
        "rows": len(values),
        "samples_ms": timings,
        "median_ms": {key: statistics.median(xs) for key, xs in timings.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--rows", type=int, default=100000)
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()
    require(1 <= args.rows <= 1_000_000 and args.trials > 0, "invalid arguments")
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        host = Delivery(root, root, args.binary, 1, root)
        values = [None if i % 17 == 0 else i for i in range(1, args.rows + 1)]
        prepare(host, values)
        print(json.dumps(compare(host, values, args.trials)))
