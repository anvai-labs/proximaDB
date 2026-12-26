"""Execution and metadata boundaries for the live single-pass harness."""
import argparse
import tempfile
import unittest
from pathlib import Path

from runner import commands, fresh, port_environment, publication_parser, qualification_sql
from report import descriptions, metadata_result, summary_status


class TransportTest(unittest.TestCase):
    def test_publication_arguments_preserve_paths_and_scale(self):
        for output in ("out", "output"):
            parser = publication_parser("check", output)
            paths = ["tables", "new run", "host", "stock19"]
            for scale in (1, 10):
                args = parser.parse_args([*paths, str(scale)])
                self.assertEqual(vars(args), {"root": Path(paths[0]), output: Path(paths[1]),
                                              "binary": Path(paths[2]), "stock": Path(paths[3]),
                                              "scale": scale})
            parser.exit_on_error = False
            with self.assertRaises(argparse.ArgumentError):
                parser.parse_args([*paths, "100"])

    def test_psql_receives_one_unmodified_query_without_a_user_profile(self):
        statement = "SELECT 'x;y' FROM t\n"
        cmd = commands(Path("/local"), statement)
        self.assertIn("-X", cmd)
        self.assertIn("-w", cmd)
        self.assertIn("--csv", cmd)
        self.assertEqual(cmd[-2:], ["-c", statement])
        self.assertEqual(cmd.count("-c"), 1)
        self.assertEqual(port_environment(5811)["PGHOST"], "127.0.0.1")

    def test_output_directory_cannot_be_reused_even_if_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results"
            fresh(path)
            with self.assertRaises(FileExistsError):
                fresh(path)

    def test_only_enrolled_local_fixture_inputs_are_accepted(self):
        columns = [("k", "INTEGER", True)]
        loc = "file:///data/ds/a"
        pin = {"published_root": loc, "metadata_uri": loc + "/metadata/p.json"}
        sql = qualification_sql("a", columns, pin, Path("/data/ds"))
        self.assertIn('CREATE TABLE "a"', sql)
        for new in [{"metadata_uri": "file:///unrelated"}, {"published_root": "s3://other"},
                    {"metadata_uri": loc + "/%2e%2e/other/p.json"}]:
            with self.assertRaises(ValueError):
                qualification_sql("a", columns, dict(pin, **new), Path("/data/ds"))


class DescriptorTest(unittest.TestCase):
    case = {"h22.001": {"sha": "7" * 64}}
    row = {"key": "h22.001", "sha": "7" * 64, "names": ["v", "v"], "types": [23, 1700]}

    def test_labels_types_and_psql_headers_are_independent_of_row_count(self):
        expected = self.row
        self.assertEqual(metadata_result(expected, self.row, ["v", "v"]), "match")
        for change, issue in [({"types": [23, 701]}, "type"),
                              ({"names": ["v", "w"]}, "label"),
                              ({"error": "unsupported"}, "describe_error")]:
            self.assertEqual(metadata_result(expected, dict(self.row, **change), ["v", "v"]), issue)
        self.assertEqual(metadata_result(expected, self.row, ["other", "v"]), "header")

    def test_descriptions_require_exact_inventory_and_query_identity(self):
        good = [self.row]
        self.assertEqual(descriptions(good, self.case), {"h22.001": self.row})
        for bad in [[], good * 2, [dict(self.row, sha="x")], [dict(self.row, types=[23])]]:
            with self.assertRaises(ValueError):
                descriptions(bad, self.case)

    def test_a_timeout_cannot_be_reported_as_postgres_parity(self):
        ok = {"result": "match", "metadata": "match"}
        self.assertTrue(summary_status([ok]))
        for bad in [{"result": "independent_match"}, {"metadata": "type"},
                    {"metadata": "unverified"}, {"result": "order_unverified"}]:
            self.assertFalse(summary_status([ok, dict(ok, **bad)]))
        self.assertFalse(summary_status([]))
