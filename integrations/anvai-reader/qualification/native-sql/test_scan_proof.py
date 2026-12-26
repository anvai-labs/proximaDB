"""A logical offer or a stopped reader cannot substitute for consumed EOF."""

import unittest

from scan_proof import check_scans
from test_evidence import native


class ScanProofTest(unittest.TestCase):
    def test_mixed_openings_are_typed_ordered_and_complete(self):
        event = native()["evidence"][0]
        expected = [None, {"filter": {"bound": True, "files_considered": 2,
                                      "files_selected": 1},
                           "groups": {"examined": 6, "pruned": 5}}]
        event["scan_coverage"] = expected
        check_scans(event, expected)
        valid = expected[1]
        for bad in (
            [], [valid], [None, None], [valid, valid], [valid, None],
            [None, dict(valid, groups={"examined": 6, "pruned": 5.0})],
            [None, dict(valid, filter=dict(valid["filter"], files_selected=True))],
            [None, dict(valid, filter=dict(valid["filter"], bound=1))],
            [None, dict(valid, filter=None)], [None, dict(valid, path="unexpected")],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check_scans(dict(event, scan_coverage=bad), expected)
        event["receipt"]["filter_bindings"].update(bound=0, declined=1)
        with self.assertRaises(ValueError):
            check_scans(event, expected)

    def test_no_file_selected_still_needs_a_completed_observation(self):
        event = native()["evidence"][0]
        event["receipt"].update(scans=1, operators={"scan": 1})
        empty = [{"filter": {"bound": True, "files_considered": 1, "files_selected": 0},
                  "groups": {"examined": 0, "pruned": 0}}]
        for absent in ({}, {"scan_coverage": [None]}):
            with self.assertRaises(ValueError):
                check_scans(dict(event, **absent), empty)
        check_scans(dict(event, scan_coverage=empty), empty)

    def test_attempt_drift_and_wrong_terminal_are_rejected(self):
        from scan_proof import check_journal
        from test_attempts import batch
        data, receipts, _ = batch()
        receipt = receipts[0]
        check_journal(data[:2], [receipt], [4])
        for change, rows in (({"attempt_id": receipts[1]["attempt_id"]}, 4),
                             ({"receipt": dict(receipt["receipt"], rows_read=1)}, 4),
                             ({}, 3)):
            with self.subTest(change=change, rows=rows), self.assertRaises(ValueError):
                check_journal(data[:2], [dict(receipt, **change)], [rows])

    def test_unordered_limit_preserves_union_multiplicity(self):
        from scan_proof import check_keys
        header = b"c_customer_sk\n"
        check_keys(header + b"10\n11\n10\n", [10, 11], [None, {}], 1)
        for wrong in (b"10\n10\n10\n", b"10\n11\n", b"10\n11\n100001\n"):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                check_keys(header + wrong, [10, 11], [None, {}], 1)
