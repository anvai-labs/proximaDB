"""Evidence replay must not silently replace the tested artifacts."""
import tempfile
import unittest
from pathlib import Path

from report import check_context, validate_receipts, plan_map, check_sql
from evidence import sha
from test_evidence import native


class ReplayTest(unittest.TestCase):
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
            root=Path(where)
            binary=root/"engine"
            binary.write_bytes(b"binary")
            (root/"sf1-bindings.json").write_text("{}")
            context={"program":sha(binary),"scale":1,"assignments":sha(root/"sf1-bindings.json")}
            check_context(root,1,context,binary)
            for overrides in [{"scale":10},{"assignments":"0"*64},{"program":"0"*64}]:
                with self.assertRaises(ValueError):
                    check_context(root,1,dict(context,**overrides),binary)
            binary.write_bytes(b"replacement")
            with self.assertRaises(ValueError):
                check_context(root,1,context,binary)

    def test_append_only_host_log_must_match_the_statement_intervals(self):
        attempt=native()
        validate_receipts([attempt],attempt["evidence"])
        for log in [[],attempt["evidence"]*2,[{"backend":"Other"}]]:
            with self.assertRaises(ValueError):
                validate_receipts([attempt],log)

    def test_every_query_has_its_own_plan_record(self):
        expected={"h22.001":{"sha":"1"*64}}
        row={"suite":"h22","id":1,"schema":["id:Int64"],"plan":"example"}
        self.assertEqual(plan_map([row],expected),{"h22.001":row})
        for bad in [[],[row,row],[dict(row,id=3)],[dict(row,sha="2"*64)]]:
            with self.assertRaises(ValueError):
                plan_map(bad,expected)
