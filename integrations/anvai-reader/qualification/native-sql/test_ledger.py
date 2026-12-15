"""Control the scope and integrity of the portable, redacted statement ledger."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from evidence import sha
from ledger import floating_references, inventory, rows_for_suite, write_csv


class LedgerTest(unittest.TestCase):
    def test_arrow_numeric_comparison_follows_reference_type_and_ordinal(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            answer = root / "a.arrow"
            schema = pa.schema(
                [("x", pa.float64()), ("x", pa.decimal128(16, 2)), ("z", pa.float32())]
            )
            with pa.ipc.new_file(str(answer), schema):
                pass
            manifest = {
                "queries": [{"id": 1, "answer": "a.arrow", "sql_sha256": "sql"}]
            }
            (root / "manifest.json").write_text(json.dumps(manifest))
            wire = {"key": "px99.001", "sha": "sql", "types": [1700, 1700, 701]}
            record = {
                "key": "px99.001",
                "metadata": "match",
                "sql_sha256": "sql",
                "references": {"arrow": {"digest": sha(answer), "result": "match"}},
            }
            refs = floating_references(root, [wire], [record], "px99")
            self.assertEqual(refs["floating_fields"], 2)
            self.assertEqual(refs["numeric_with_float_reference"], {"px99.001": [1]})
            self.assertEqual(refs["numeric_without_postgres_match"], 1)
            record["references"]["postgres"] = {"result": "match"}
            self.assertEqual(
                floating_references(root, [wire], [record], "px99")[
                    "numeric_without_postgres_match"
                ],
                0,
            )
            for broken in [
                [],
                [wire, wire],
                [dict(wire, types=[1700])],
                [dict(wire, sha="other")],
            ]:
                with self.assertRaises(ValueError):
                    floating_references(root, broken, [record], "px99")
            answer.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                floating_references(root, [wire], [record], "px99")

    def test_snapshot_fingerprint_covers_file_contents_and_layout(self):
        with tempfile.TemporaryDirectory() as where:
            root = Path(where)
            table = root / "sf1-iceberg/t"
            table.mkdir(parents=True)
            data = table / "rows.parquet"
            meta = table / "meta.json"
            meta.write_text("{}")
            pin = {
                "root": str(table),
                "metadata_uri": meta.as_uri(),
                "metadata_sha256": sha(meta),
                "table_uuid": "one",
                "snapshot_id": "123",
                "schema_id": 0,
                "rows": 3,
                "files": 1,
            }
            (root / "sf1-bindings.json").write_text(json.dumps({"t": pin}))
            pq.write_table(pa.table({"x": [1, 2, 3]}), data, row_group_size=2)
            first = inventory(root, 1)
            self.assertEqual(first["row_groups"], 2)
            self.assertEqual(first["rows"], 3)
            self.assertEqual(first["files"], 1)
            self.assertNotIn(str(root), json.dumps(first))
            pq.write_table(pa.table({"x": [1, 2, 8]}), data, row_group_size=2)
            self.assertNotEqual(
                first["content_sha256"], inventory(root, 1)["content_sha256"]
            )
            pq.write_table(pa.table({"x": [1, 2]}), data, row_group_size=2)
            with self.assertRaisesRegex(ValueError, "dimensions"):
                inventory(root, 1)
            meta.write_text("other")
            with self.assertRaisesRegex(ValueError, "metadata"):
                inventory(root, 1)

    def test_splits_and_timeout_status_survive_export(self):
        direct = {"result": "reference_timeout"}
        answer = {"result": "match", "digest": "a" * 64}
        base = {
            "route": "native",
            "metadata": "match",
            "sql_sha256": "b" * 64,
            "seconds": 0.2,
            "output_sha256": "c" * 64,
            "result": "independent_match",
            "references": {"postgres": direct, "independent": answer},
        }
        records = [dict(base, key=f"pg103.{i:03}") for i in range(1, 104)]
        records[0]["filter_bindings"] = dict(bound=1, declined=0, unreported=2)
        rows = rows_for_suite(records, "pg103", 10)
        self.assertEqual(rows[0]["filter_bound"], 1)
        self.assertEqual(rows[0]["filter_declined"], 0)
        self.assertEqual(rows[0]["filter_unreported"], 2)
        self.assertEqual(rows[1]["filter_bound"], "")
        self.assertEqual(rows[13]["template"], "14a")
        self.assertEqual(rows[14]["template"], "14b")
        self.assertEqual(rows[84]["template"], "81")
        self.assertEqual(rows[-1]["template"], "99")
        self.assertEqual(rows[84]["postgres"], "reference_timeout")
        self.assertEqual(rows[84]["independent"], "match")
        with tempfile.TemporaryDirectory() as where:
            path = Path(where) / "evidence.csv"
            write_csv(path, rows)
            with path.open() as f:
                result = list(csv.DictReader(f))
            self.assertEqual(result[84]["key"], "pg103.085")
            with self.assertRaises(FileExistsError):
                write_csv(path, rows)
        for values in [records[:-1], records[::-1], records[:-1] + records[:1]]:
            with self.assertRaisesRegex(ValueError, "incomplete"):
                rows_for_suite(values, "pg103", 10)
