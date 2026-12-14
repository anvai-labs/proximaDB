"""An approximate Arrow answer alone cannot prove decimal equality."""

import json
import tempfile
import unittest
from pathlib import Path

from evidence import sha, sql_corpus
from oracle import sql_options
from precision import capture_hashes, verify_case


class DecimalProof(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.reference = self.root / "q002.csv"
        self.result = self.root / "px99.002.csv"
        self.reference.write_text("k,a,a\n1,3.52,1\n2,7.00,1\n")
        self.result.write_text("k,a,a\n1,3.5200000000,1\n2,7,1\n")
        sql = "SELECT k, x AS a, y AS a FROM t ORDER BY k"
        self.case = {
            "suite": "px99",
            "id": 2,
            "sha": sql_corpus.digest(sql.encode()),
            "sql": sql,
        }
        self.info = {
            "id": 2,
            "suite": "px99",
            "sha": self.case["sha"],
            "scale": 1,
            "ok": True,
            "settings": sql_options("px99"),
            "reference": "PostgreSQL 19.local",
            "csv_sha": sha(self.reference),
            "width": 3,
            "rows": 2,
        }
        self.fields = ["k:Int64", "a:Decimal128(38, 10)", "a:Decimal128(38, 2)"]

    def check(self):
        self.reference.with_suffix(".json").write_text(json.dumps(self.info))
        return verify_case(
            self.case,
            1,
            self.fields,
            [2, 3],
            self.root,
            self.result,
            sha(self.result),
            None,
        )

    def test_one_part_in_ten_billion_is_a_real_difference(self):
        self.assertEqual(self.check()["result"], "match")
        self.result.write_text("k,a,a\n1,3.5200000001,1\n2,7,1\n")
        self.assertEqual(self.check()["result"], "values")
        self.result.write_text("k,a,a\n2,7,1\n1,3.52,1\n")
        self.assertEqual(self.check()["result"], "order")

    def test_tampering_hash_drift_wrong_width_and_type_cannot_pass(self):
        for name, value in [
            ("sha", "changed"),
            ("scale", 10),
            ("suite", "pg103"),
            ("csv_sha", "changed"),
            ("rows", 3),
            ("width", 2),
        ]:
            prev = self.info[name]
            self.info[name] = value
            with self.assertRaises(ValueError, msg=name):
                self.check()
            self.info[name] = prev
        self.fields[2] = "a:Float64"
        with self.assertRaises(ValueError):
            self.check()

    def test_deadline_is_never_scored_as_success(self):
        self.info.update(ok=False, error="statement timeout")
        self.assertEqual(self.check()["result"], "reference_timeout")

    def test_replacing_both_csv_and_descriptor_changes_capture(self):
        self.check()
        cases = {"px99.002": self.case}
        before = capture_hashes(self.root, cases, list(cases))
        self.reference.write_text("k,a,a\n1,3.53,1\n2,7,1\n")
        self.info["csv_sha"] = sha(self.reference)
        self.reference.with_suffix(".json").write_text(json.dumps(self.info))
        after = capture_hashes(self.root, cases, list(cases))
        self.assertNotEqual(before, after)
        self.assertEqual(set(after), {"q002.csv", "q002.json"})
