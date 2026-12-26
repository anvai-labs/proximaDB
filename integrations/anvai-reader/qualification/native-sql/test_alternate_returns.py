"""Check the targeted returns rerun without starting a database."""

from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import alternate
import alternate_returns
import report
import runner


class ReturnsRerunTest(unittest.TestCase):
    @contextmanager
    def mocked_returns(self, workloads=None):
        """Patch every collaborator and yield the runner and verifier mocks."""
        select = workloads or (lambda fixture: {})
        with (
            patch.object(runner, "workload", select),
            patch.object(report, "workload", select),
            patch.object(alternate, "workload", select),
            patch.object(runner, "run", return_value={"records": []}) as run,
            patch.object(alternate, "verify") as verify,
        ):
            yield run, verify

    def test_only_timeout_queries_and_matching_descriptions_reach_the_runner(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            descriptions = [
                {"key": "pg103.001", "sha": "one"},
                {"key": "pg103.002", "sha": "two"},
                {"key": "pg103.085", "sha": "eighty-five"},
            ]
            (root / "stock.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in descriptions)
            )
            cases = {row["key"]: row for row in descriptions}
            full_workload = lambda fixture: cases
            output = root / "native-returns"
            with self.mocked_returns(full_workload) as (run, verify):
                alternate_returns.run_returns(
                    root,
                    output,
                    Path("/binary"),
                    Path("/stock"),
                    root / "source",
                    root / "dest.json",
                    60,
                )
                filters = [module.workload for module in (runner, report, alternate)]

            run.assert_called_once()
            verify.assert_called_once_with(
                root,
                output,
                Path("/binary"),
                root / "source",
                root / "dest.json",
                create=True,
            )
            self.assertEqual(run.call_args.args[0], root)
            self.assertEqual(run.call_args.args[1], output)
            self.assertEqual(run.call_args.args[2], Path("/binary"))
            self.assertEqual(run.call_args.args[3], Path("/stock"))
            self.assertEqual(run.call_args.args[4], 10)
            self.assertEqual(run.call_args.args[6], root / "sf10-reference")
            self.assertEqual(run.call_args.args[7], 60)
            expected_stock = run.call_args.args[5]
            self.assertEqual(
                expected_stock,
                root / "native-returns-stock.jsonl",
            )
            self.assertEqual(
                [json.loads(line)["key"] for line in expected_stock.read_text().splitlines()],
                ["pg103.001", "pg103.085"],
            )
            for workload_filter in filters:
                self.assertEqual(
                    set(workload_filter(root)),
                    {"pg103.001", "pg103.085"},
                )

    def test_each_existing_destination_is_refused_before_any_live_run(self):
        cases = {
            "output": lambda root: root / "native-returns",
            "source": lambda root: root / "source",
            "dest": lambda root: root / "dest.json",
            "stock": lambda root: root / "native-returns-stock.jsonl",
        }
        for name, path_of in cases.items():
            with self.subTest(destination=name), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                (root / "stock.jsonl").write_text(
                    json.dumps({"key": "pg103.001", "sha": "one"}) + "\n"
                )
                existing = path_of(root)
                if name in ("output", "source"):
                    existing.mkdir()
                else:
                    existing.write_text("occupied\n")
                with self.mocked_returns() as (run, verify):
                    with self.assertRaises(SystemExit) as raised:
                        alternate_returns.run_returns(
                            root, root / "native-returns", Path("/binary"),
                            Path("/stock"), root / "source", root / "dest.json", 60,
                        )
                self.assertIn("refusing to overwrite", str(raised.exception))
                run.assert_not_called()
                verify.assert_not_called()
                stock = root / "native-returns-stock.jsonl"
                if name != "stock":
                    self.assertFalse(stock.exists())

    def test_missing_dest_parent_is_refused_before_any_live_run(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "stock.jsonl").write_text(
                json.dumps({"key": "pg103.001", "sha": "one"}) + "\n"
            )
            dest = root / "absent" / "dest.json"
            with self.mocked_returns() as (run, verify):
                with self.assertRaises(SystemExit) as raised:
                    alternate_returns.run_returns(
                        root, root / "native-returns", Path("/binary"),
                        Path("/stock"), root / "source", dest, 60,
                    )
            self.assertIn("missing directory", str(raised.exception))
            run.assert_not_called()
            verify.assert_not_called()
            self.assertFalse((root / "native-returns-stock.jsonl").exists())

    def test_missing_output_parent_is_created_like_runner_fresh(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "stock.jsonl").write_text(
                json.dumps({"key": "pg103.001", "sha": "one"}) + "\n"
            )
            output = root / "new-parent" / "native-returns"
            with self.mocked_returns() as (run, verify):
                alternate_returns.run_returns(
                    root, output, Path("/binary"), Path("/stock"),
                    root / "source", root / "dest.json", 60,
                )
            self.assertTrue((root / "new-parent").is_dir())
            stock = root / "new-parent" / "native-returns-stock.jsonl"
            self.assertEqual(run.call_args.args[5], stock)
            self.assertTrue(stock.exists())

    def test_filtered_stock_lines_are_byte_identical_to_the_corpus(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lines = [
                json.dumps({"key": "pg103.001", "sha": "one", "names": ["a"]}) + "\n",
                json.dumps({"key": "pg103.002", "sha": "two", "names": ["b"]}) + "\n",
                json.dumps({"key": "pg103.085", "sha": "eighty-five", "types": ["x"]}) + "\n",
            ]
            (root / "stock.jsonl").write_text("".join(lines))
            cases = {json.loads(line)["key"]: json.loads(line) for line in lines}
            with self.mocked_returns(lambda fixture: cases) as (run, verify):
                alternate_returns.run_returns(
                    root, root / "native-returns", Path("/binary"), Path("/stock"),
                    root / "source", root / "dest.json", 60,
                )
            written = run.call_args.args[5].read_text()
            self.assertEqual(written, lines[0] + lines[2])
