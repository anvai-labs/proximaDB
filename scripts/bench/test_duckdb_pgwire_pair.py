# SPDX-License-Identifier: Apache-2.0
import unittest

from duckdb_pgwire_pair import parse, queries, validate


class PairTest(unittest.TestCase):
    def test_second_px_port_must_not_point_at_pg_without_a_fixture(self):
        from contextlib import redirect_stderr
        from io import StringIO
        from unittest.mock import patch

        from duckdb_pgwire_pair import main

        args = [
            "pair",
            "--pg-port",
            "5432",
            "--px-port",
            "5433",
            "--px-second-port",
            "5432",
            "--pg-setup",
            "pg",
            "--px-setup",
            "px",
        ]
        errors = StringIO()
        with (
            patch("sys.argv", args),
            redirect_stderr(errors),
            self.assertRaises(SystemExit),
        ):
            main()
        self.assertIn("distinct", errors.getvalue())

    def test_measure_header_and_all_output(self):
        out = "Time: 2.1 ms\nBEGIN_PROBES\nQ0\n102\nTime: 11 ms\nQ1\n-1\nTime: 3.2 ms\n"
        got = parse(out, 2)
        self.assertEqual(got["setup_sql_ms"], 2.1)
        self.assertEqual(got["values"], [102, -1])
        self.assertEqual(got["query_ms"], [11, 3.2])
        for bad in (out[:-13], out.replace("Q1", "Q0"), out.replace("102", "0\n102")):
            with self.assertRaises(ValueError):
                parse(bad, 2)

    def test_order_and_exact_answers(self):
        body = queries()
        self.assertEqual(len(body), len(set(body)))
        runs = [
            {"side": side, "values": list(range(len(body))), "sql_sha256": "same"}
            for side in ("pg", "px", "px", "pg")
        ]
        validate(runs)
        with self.assertRaises(ValueError):
            validate(runs[:-1])
        runs[1]["values"][3] += 1
        with self.assertRaises(ValueError):
            validate(runs)


class EvidenceTest(unittest.TestCase):
    def test_retain_failures_and_require_independent_verification(self):
        import subprocess

        from duckdb_pgwire_pair import crossover

        def probe(side):
            if side == "px":
                raise subprocess.TimeoutExpired("private setup", 20)
            return {"side": side, "sql_sha256": "same", "values": [1] * len(queries())}

        outcome = crossover(probe)
        self.assertFalse(outcome["complete_and_equal"])
        self.assertFalse(outcome["rankable"])
        self.assertEqual(len(outcome["runs"]), 4)
        self.assertEqual(outcome["runs"][1]["failure"], "timeout")
        self.assertNotIn("private setup", str(outcome))
        self.assertIn("values", outcome["runs"][3])

    def test_reject_missing_or_bad_header_timing(self):
        for prefix in ("", "Time: invalid ms\n", "Time: 1 ms\nTime: bad ms\n"):
            with self.assertRaises(ValueError):
                parse(prefix + "BEGIN_PROBES\nQ0\n1\nTime: 3 ms\n", 1)


class FixtureTest(unittest.TestCase):
    def test_manifest_derives_both_bindings_and_rejects_drift(self):
        from duckdb_pgwire_pair import headers

        tables = [
            {
                "name": name,
                "columns": [("x", "bigint")],
                "iceberg": {
                    "location": f"s3://bucket/{name}",
                    "metadata_location": f"s3://bucket/{name}/metadata/test.metadata.json",
                    "snapshot_id": i + 1,
                },
            }
            for i, name in enumerate(["item", "store_sales", "store", "date_dim"])
        ]
        pg, px, pins = headers(tables, lambda t: t["columns"])
        self.assertEqual(len(pins), 4)
        for table in tables:
            uri = table["iceberg"]["metadata_location"]
            self.assertIn(uri, pg)
            self.assertIn(uri, px)
            self.assertIn(
                "snapshot_from_id=" + str(table["iceberg"]["snapshot_id"]), pg
            )
        self.assertIn("::bigint", pg)
        with self.assertRaises(ValueError):
            headers(tables + tables[:1], lambda t: t["columns"])
        tables[0]["iceberg"]["metadata_location"] = (
            "s3://bucket/store/metadata/other.metadata.json"
        )
        with self.assertRaises(ValueError):
            headers(tables, lambda t: t["columns"])

    def test_builder_local_uri_and_ambiguous_paths(self):
        from duckdb_pgwire_pair import TABLES, headers

        tables = [
            {
                "name": n,
                "iceberg": {
                    "location": f"file:///data/iceberg/{n}",
                    "metadata_location": f"file:///data/iceberg/{n}/metadata/a.metadata.json",
                    "snapshot_id": 15,
                },
            }
            for n in TABLES
        ]
        pg, px, _ = headers(tables, lambda t: [("x", "bigint")])
        self.assertIn("file:///data/iceberg/store_sales/", pg)
        self.assertIn("file:///data/iceberg/store_sales/", px)
        for root in (
            "file://host/root",
            "file:///data/../root",
            "file:///data//root",
            "file:///data/./root",
        ):
            tables[0]["iceberg"].update(
                location=root, metadata_location=root + "/metadata/a.metadata.json"
            )
            with self.assertRaises(ValueError):
                headers(tables, lambda t: [("x", "bigint")])
