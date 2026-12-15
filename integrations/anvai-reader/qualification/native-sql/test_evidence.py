"""A result without accountable native execution cannot qualify."""
import copy
import unittest

from evidence import attempts_by_key, compare_pg, route, statements


def native():
    return {
        "key": "h22.001", "sha": "1" * 64, "rc": 0, "s": 0.1,
        "evidence": [{
            "route": "native", "backend": "ProximaDB",
            "receipt": {
                "operators": {"scan": 2}, "scans": 2, "hinted_scans": 1,
                "filter_bindings": {"bound": 1, "declined": 0, "unreported": 0},
                "fields": 5, "rows_read": 3, "candidate_pairs": 0,
                "delivered_arrow_bytes": 96, "peak_reserved": 128
            },
        }],
    }


class EvidenceTest(unittest.TestCase):
    def test_no_credit_for_fallback_failure_absence_or_duplicate(self):
        case = native()
        self.assertEqual(route(case), "native")
        for change, wanted in [
            ({"rc": 1}, "error"), ({"rc": 124}, "timeout"),
            ({"evidence": []}, "missing_receipt"),
            ({"evidence": case["evidence"] * 2}, "multiple_receipts"),
            ({"evidence": [{"route": "external-pinned","backend":"DataFusion"}]}, "fallback"),
            ({"evidence": [{"route": "native","backend":"DuckDB"}]}, "conflict"),
        ]:
            self.assertEqual(route(dict(case, **change)), wanted)

    def test_filter_outcomes_partition_offers_and_missing_evidence_is_legacy_only(self):
        case = native()
        receipt = case["evidence"][0]["receipt"]
        good = receipt.pop("filter_bindings")
        self.assertEqual(route(case), "conflict")
        self.assertEqual(route(case, require_bindings=False), "native")
        for key in good:
            receipt["filter_bindings"] = {k: int(k == key) for k in good}
            self.assertEqual(route(case), "native")
        for bad in [None, [], {}, {"bound": 1}, dict(good, stale=0), dict(good, bound=True),
                    dict(good, bound=1.0), dict(good, unreported=1), dict(good, bound=0),
                    dict(good, bound=2, declined=-1)]:
            receipt["filter_bindings"] = bad
            self.assertEqual(route(case), "conflict")
            self.assertEqual(route(case, require_bindings=False), "conflict")

    def test_refuse_counter_contradictions(self):
        case = native()
        for bad in [{"hinted_scans": 3}, {"scans": 0}, {"rows_read": -1},
                    {"operators": {"scan": 1}}, {"scans": True}]:
            row = copy.deepcopy(case)
            row["evidence"][0]["receipt"].update(bad)
            self.assertEqual(route(row), "conflict")

    def test_statements_must_match_the_entire_lock_and_one_select(self):
        import hashlib
        def stream(sql):
            return [{"suite":"h22","id":i+1,"sql":s,"sha":hashlib.sha256(s.encode()).hexdigest()}
                    for i,s in enumerate(sql)]
        good=stream(["SELECT 1","SELECT 2"])
        pins={"h22":[row["sha"] for row in good]}
        self.assertEqual(list(statements(good,pins)),["h22.001","h22.002"])
        for bad in [good[:1],good[::-1],[good[0]]*2,[dict(good[0],sql="SELECT 3"),good[1]]]:
            with self.assertRaises(ValueError):
                statements(bad,pins)
        for s in ["SELECT 1; SELECT 2","CREATE TABLE t(x INT)"]:
            bad=stream([s])
            with self.assertRaises(ValueError):
                statements(bad,{"h22":[bad[0]["sha"]]})

    def test_one_attempt_and_exact_sha(self):
        row=native()
        expected={row["key"]:{"sha":row["sha"]}}
        self.assertEqual(len(attempts_by_key([row],expected)),1)
        for bad in [[],[row,row],[dict(row,sha="0"*64)],[dict(row,key="h22.002")]]:
            with self.assertRaises(ValueError):
                attempts_by_key(bad,expected)

    def test_compare_values_nullability_multiplicity_and_peer_order(self):
        sql = "SELECT k, x FROM t ORDER BY k"
        fields=["k:Int32","x:Decimal128(38, 24)"]
        header=["k","x"]
        rows=[["1","0.10000000000000000001"],["1",None],["2","3"]]
        def check(got, shape=fields):
            return compare_pg(sql,shape,(header,rows),(header,got),None)
        self.assertEqual(check([rows[1],rows[0],rows[2]]), "match")
        self.assertEqual(check(rows[::-1]), "order")
        self.assertEqual(check([["1","0.10000000000000000002"],*rows[1:]]), "values")
        self.assertEqual(check([rows[0],rows[0],rows[-1]]), "values")
        self.assertEqual(check(rows[:-1]), "cardinality")
        self.assertEqual(check(rows,fields[:1]), "columns")
        with self.assertRaises(ValueError):
            check(rows, ["k:Float64","x:Unsupported"])

    def test_float_tolerance_never_applies_to_text(self):
        args=("SELECT x FROM t",["x:Float64"],(["x"],[["1"]]),(["x"],[["1.0000000001"]]),None)
        self.assertEqual(compare_pg(*args), "match")
        self.assertEqual(compare_pg(args[0],["x:Utf8"],*args[2:]), "values")
