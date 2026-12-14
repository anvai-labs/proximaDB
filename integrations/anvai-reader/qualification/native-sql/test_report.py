"""Evidence replay must not silently replace the tested artifacts."""

import tempfile
import unittest
from pathlib import Path

from evidence import sha
from test_evidence import native

from report import check_context, check_sql, plan_map, validate_receipts


class ReplayTest(unittest.TestCase):
    def test_live_reference_set_is_immutable_during_replay(self):
        import copy
        import json

        from report import verify_live

        row = {
            "key": "px99.004",
            "result": "match",
            "references": {
                "arrow": {
                    "source": "DuckDB Arrow",
                    "digest": "a" * 64,
                    "result": "match",
                }
            },
        }
        with tempfile.TemporaryDirectory() as where:
            root = Path(where)
            path = root / "live-checks.jsonl"
            path.write_text(json.dumps(row) + "\n")
            digest = sha(path)
            verify_live(root, digest, [row])
            changed = copy.deepcopy(row)
            changed["references"]["arrow"]["digest"] = "b" * 64
            with self.assertRaisesRegex(ValueError, "differ"):
                verify_live(root, digest, [changed])
            path.write_text(json.dumps(changed) + "\n")
            with self.assertRaisesRegex(ValueError, "altered"):
                verify_live(root, digest, [changed])

    def test_fresh_manifest_requires_every_arrow_answer_digest(self):
        import json

        from report import References

        with tempfile.TemporaryDirectory() as where:
            root = Path(where)
            (root / "sf1-bindings.json").write_text("{}")
            (root / "q.arrow").write_bytes(b"example")
            query = {"answer": "q.arrow", "answer_sha256": sha(root / "q.arrow")}
            rows = [dict(query, id=i + 1) for i in range(22)]

            def manifest():
                (root / "manifest.json").write_text(
                    json.dumps(
                        {"suite": "tpch", "duckdb": "1.4.4", "sf": 1, "queries": rows}
                    )
                )

            manifest()
            refs = References(root, 1, root)
            refs.connection.close()
            del rows[0]["answer_sha256"]
            manifest()
            with self.assertRaisesRegex(ValueError, "Arrow reference"):
                References(root, 1, root)

    def test_reference_timeout_never_masks_an_independent_mismatch(self):
        from report import reference_result, summary_status

        refs = {"postgres": {"result": "reference_timeout"}}
        self.assertEqual(reference_result(refs), "reference_timeout")
        refs["independent"] = {"result": "order"}
        self.assertEqual(reference_result(refs), "independent_order")
        refs["independent"] = {"result": "match"}
        self.assertEqual(reference_result(refs), "independent_match")
        self.assertFalse(
            summary_status([{"result": "independent_match", "metadata": "match"}])
        )
        self.assertEqual(reference_result({"arrow": {"result": "match"}}), "match")
        with self.assertRaises(ValueError):
            reference_result({})
        with self.assertRaises(ValueError):
            reference_result({"independent": {"result": "match"}})

    def test_receipt_identifies_the_executed_sql_even_if_shapes_match(self):
        import hashlib

        receipt = {"sql": hashlib.sha256(b"SELECT a FROM t").hexdigest()}
        check_sql("  SELECT a FROM t ;\n", receipt)
        for text in ("SELECT b FROM t", "SELECT a FROM t UNION ALL SELECT a FROM t"):
            with self.assertRaises(ValueError):
                check_sql(text, receipt)
        with self.assertRaises(ValueError):
            check_sql("SELECT a FROM t", {})

    def test_result_is_bound_to_binary_scale_and_assignments(self):
        with tempfile.TemporaryDirectory() as where:
            root = Path(where)
            binary = root / "engine"
            binary.write_bytes(b"binary")
            (root / "sf1-bindings.json").write_text("{}")
            context = {
                "program": sha(binary),
                "scale": 1,
                "assignments": sha(root / "sf1-bindings.json"),
            }
            check_context(root, 1, context, binary)
            for overrides in [
                {"scale": 10},
                {"assignments": "0" * 64},
                {"program": "0" * 64},
            ]:
                with self.assertRaises(ValueError):
                    check_context(root, 1, dict(context, **overrides), binary)
            binary.write_bytes(b"replacement")
            with self.assertRaises(ValueError):
                check_context(root, 1, context, binary)

    def test_append_only_host_log_must_match_the_statement_intervals(self):
        attempt = native()
        validate_receipts([attempt], attempt["evidence"])
        for log in [[], attempt["evidence"] * 2, [{"backend": "Other"}]]:
            with self.assertRaises(ValueError):
                validate_receipts([attempt], log)

    def test_every_query_has_its_own_plan_record(self):
        expected = {"h22.001": {"sha": "1" * 64}}
        row = {"suite": "h22", "id": 1, "schema": ["id:Int64"], "plan": "example"}
        self.assertEqual(plan_map([row], expected), {"h22.001": row})
        for bad in [[], [row, row], [dict(row, id=3)], [dict(row, sha="2" * 64)]]:
            with self.assertRaises(ValueError):
                plan_map(bad, expected)
