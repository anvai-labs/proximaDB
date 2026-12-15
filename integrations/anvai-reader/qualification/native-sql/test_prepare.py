"""Use a three-row synthetic source for fixture tests, outside the timed suites."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import duckdb
from pyiceberg.catalog.memory import InMemoryCatalog

from derive_fee import snapshot_rows
from prepare import check_counts, check_reference_dependencies, prepare, publish, signature


class PrepareTest(unittest.TestCase):
    def test_installed_reference_dependencies_match_the_generator(self):
        check_reference_dependencies()

    def test_prepare_rejects_an_unpinned_pyarrow_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "fixture"
            with patch("prepare.pyarrow.__version__", "0.0.0"):
                with self.assertRaisesRegex(
                    ValueError, "pyarrow 0[.]0[.]0 does not match requirements[.]txt"
                ):
                    prepare(Path(tmp) / "corpus", root, "tpch", 1)
            self.assertFalse(root.exists())

    def test_publish_pins_a_local_immutable_snapshot_and_decimal_type(self):
        with tempfile.TemporaryDirectory() as tmp, duckdb.connect() as db:
            base = Path(tmp)
            catalog = InMemoryCatalog("lab",warehouse=base.as_uri())
            catalog.create_namespace("fixture")
            db.execute("CREATE TABLE sample(k BIGINT, v DECIMAL(7,2))")
            db.execute("INSERT INTO sample VALUES (1,1.25),(2,-1.25),(3,NULL)")
            schema, counts = signature(db)
            info = publish(db, catalog, base, "sample", schema["sample"], counts["sample"])
            self.assertEqual(info["rows"],3)
            self.assertEqual(info["fields"][1]["type"],"decimal(7, 2)")
            self.assertEqual(sorted(snapshot_rows(info, ("k",))), [(1,), (2,), (3,)])
            with self.assertRaises(ValueError):
                publish(db,catalog,base,"sample",schema["sample"],3)

    def test_shape_uses_all_tables_and_both_cardinality_checks(self):
        counts = {f"demo{i}":1 for i in range(6)}
        counts.update({"lineitem":6001215,"other":2660024})
        check_counts("tpch", 1, counts)
        for bad in [{**counts,"other":3}, {**counts,"other":2660025,"lineitem":6001214},
                    {**counts,"extra":0}]:
            with self.assertRaises(ValueError):
                check_counts("tpch", 1, bad)
