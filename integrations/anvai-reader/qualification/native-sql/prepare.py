"""Generate local Iceberg inputs and reference answers in a fresh directory."""

import argparse
import json
from pathlib import Path
from urllib.parse import unquote, urlparse

import duckdb
import pyarrow
import pyiceberg
from evidence import sha, sql_corpus, workload
from pg_schema import columns, identifier
from pyiceberg.catalog.memory import InMemoryCatalog
from pyiceberg.table import StaticTable
from runner import fresh, write_json
from shared_bench import SUITES, export_queries

from report import require

# Counts for the pinned generator. The catalog binds each physical
# snapshot independently, even when two invocations have equal counts.
COUNTS = {
    ("tpcds", 1): ("store_sales", 2880404, 19557579),
    ("tpcds", 10): ("store_sales", 28800991, 191500208),
    ("tpch", 1): ("lineitem", 6001215, 8661245),
    ("tpch", 10): ("lineitem", 59986052, 86586082),
}


def check_counts(family, scale, counts):
    fact, expected, total = COUNTS[family, scale]
    require(
        len(counts) == SUITES[family][1]
        and counts.get(fact) == expected
        and sum(counts.values()) == total,
        "unexpected generator shape",
    )


def signature(db):
    schema, counts = {}, {}
    tables = db.execute("SHOW TABLES").fetchall()
    for (table,) in tables:
        name = identifier(table)
        schema[table] = [
            [n, t, True] for n, t, *_ in db.execute(f"DESCRIBE {name}").fetchall()
        ]
        columns(schema[table])
        counts[table] = db.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
    return schema, counts


def publish(db, catalog, base, name, fields, count):
    path = base / name
    require(not path.exists(), "immutable table already exists")
    batch = db.execute("SELECT * FROM " + identifier(name)).fetch_arrow_table()
    table = catalog.create_table(
        "fixture." + name,
        schema=batch.schema,
        location=path.as_uri(),
        properties={
            "format-version": "2",
            "write.parquet.row-group-limit": "65536",
            "write.target-file-size-bytes": "67108864",
            "write.parquet.compression-codec": "zstd",
        },
    )
    table.append(batch)
    del batch
    static = StaticTable.from_metadata(table.metadata_location)
    require(static.scan().count() == count, "snapshot row count changed")
    metadata_path = Path(unquote(urlparse(table.metadata_location).path))
    meta = json.loads(metadata_path.read_bytes())
    require(
        meta["format-version"] == 2 and len(meta["schemas"]) == 1, "requires Iceberg v2"
    )
    schema = meta["schemas"][0]
    require(
        [x["name"] for x in schema["fields"]] == [x[0] for x in fields], "column drift"
    )
    require(meta["location"] == path.as_uri(), "unexpected snapshot root")
    return {
        "root": str(path),
        "published_root": meta["location"],
        "metadata_uri": table.metadata_location,
        "metadata_sha256": sha(metadata_path),
        "table_uuid": meta["table-uuid"],
        "snapshot_id": str(meta["current-snapshot-id"]),
        "schema_id": schema["schema-id"],
        "fields": schema["fields"],
        "rows": count,
        "files": len(list(static.scan().plan_files())),
    }


def locked_sql(corpus, family):
    selected = ("px99", "pg103") if family == "tpcds" else ("h22",)
    statements = []
    for suite in selected:
        for i, (n, suffix) in enumerate(sql_corpus.templates(suite), 1):
            path = corpus / suite / f"q{n:02}{suffix}.sql"
            statements.append(
                {
                    "suite": suite,
                    "id": i,
                    "sql": path.read_bytes().decode(),
                    "sha": sha(path),
                }
            )
    return statements


def ensure(path, data):
    if path.exists():
        require(
            json.loads(path.read_bytes()) == data, f"{path.name} changed between scales"
        )
    else:
        write_json(path, data)


def check_reference_dependencies():
    requirements = Path(__file__).with_name("requirements.txt")
    pins = set(requirements.read_text(encoding="utf-8").splitlines())
    versions = {
        "duckdb": duckdb.__version__,
        "pyarrow": pyarrow.__version__,
        "pyiceberg[sql-sqlite]": pyiceberg.__version__,
    }
    for name, installed in versions.items():
        require(
            f"{name}=={installed}" in pins,
            f"{name} {installed} does not match requirements.txt",
        )
    require(
        duckdb.__version__ == sql_corpus.DUCKDB,
        f"the SQL corpus requires DuckDB {sql_corpus.DUCKDB}",
    )


def prepare(corpus, root, family, scale):
    check_reference_dependencies()
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    ensure(root / "statements.json", locked_sql(corpus, family))
    cases = workload(root)
    dbfile = root / f"sf{scale}.duckdb"
    base = root / f"sf{scale}-iceberg"
    ref = root / f"sf{scale}-reference"
    require(
        not any(p.exists() for p in (base, ref, dbfile)), "refuse to overwrite any run"
    )
    fresh(base)
    fresh(ref / "queries")
    fresh(ref / "answers")
    generator, _, queries = SUITES[family]
    settings = {
        "threads": 4,
        "memory_limit": "5GiB",
        "autoinstall_known_extensions": False,
    }
    with duckdb.connect(str(dbfile), config=settings) as db:
        db.execute("LOAD " + family)
        db.execute(f"CALL {generator}(sf={scale})")
    catalog = InMemoryCatalog("source", warehouse=base.as_uri())
    catalog.create_namespace("fixture")
    with duckdb.connect(str(dbfile), read_only=True, config=settings) as db:
        db.execute("LOAD " + family)
        schema, counts = signature(db)
        check_counts(family, scale, counts)
        ensure(root / "tables.json", schema)
        bindings = {}
        for name in sorted(schema):
            pin = publish(db, catalog, base, name, schema[name], counts[name])
            bindings[name] = pin
            print(name, pin["rows"], pin["files"], flush=True)
        write_json(root / f"sf{scale}-bindings.json", bindings)
        source = "px99" if family == "tpcds" else "h22"
        # Reject extension drift before submitting any reference SQL.
        for number, text in db.execute(
            f"SELECT query_nr,query FROM {family}_queries()"
        ).fetchall():
            require(
                cases[f"{source}.{number:03}"]["sql"] == text, "generator query drift"
            )
        rows = export_queries(db, family, queries, ref, 65536)
        for row in rows:
            row["answer_sha256"] = sha(ref / row["answer"])
        write_json(
            ref / "manifest.json",
            {
                "duckdb": duckdb.__version__,
                "suite": family,
                "sf": scale,
                "queries": rows,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "corpus", type=Path, help="directory produced by scripts/bench/sql_corpus.py"
    )
    parser.add_argument("fixture", type=Path)
    parser.add_argument("family", choices=("tpcds", "tpch"))
    parser.add_argument("scale", type=int, choices=(1, 10))
    args = parser.parse_args()
    prepare(args.corpus, args.fixture, args.family, args.scale)
