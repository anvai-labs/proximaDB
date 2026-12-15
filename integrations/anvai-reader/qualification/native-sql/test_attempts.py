"""Negative controls for the isolated native restart experiment."""

import copy
import json
import unittest
from uuid import UUID

from attempts import verify
from test_evidence import native


def batch(offset=0):
    rows, receipts = [], []
    for mode in ["select", "analyze", "denied", "select"]:
        seq = offset + len(rows) + 1
        key = UUID(int=seq)
        start = {"event": "started", "mode": "select" if mode == "denied" else mode}
        if mode == "denied":
            end = {"event": "failed", "stage": "binding", "reason": "denied"}
        else:
            row = native()["evidence"][0]
            row.update(attempt_id=str(key), sql="a" * 64)
            row["receipt"].update(scans=1, operators={"scan": 1}, rows_read=4)
            receipts.append(row)
            end = {"event": "converted", "rows": 4, "elapsed_us": 1, "scans": 1,
                   "rows_read": 4, "peak_reserved": 128,
                   "filter_bindings": {"bound": 1, "declined": 0, "unreported": 0}}
        for step, event in enumerate([start, end]):
            rows.append((seq + step, b"x" * 32, key.bytes, step, json.dumps(event), 100))
    return rows, receipts, {"rows": 4, "elapsed_us": 1,
                            "receipt": copy.deepcopy(receipts[1]["receipt"])}


class AttemptTest(unittest.TestCase):
    def test_single_principal_is_stable_within_and_across_restarts(self):
        first, first_receipts, first_wire = batch()
        later, later_receipts, later_wire = batch(len(first))
        for baseline, current, receipts, wire, positions in [
            ([], first, first_receipts, first_wire, (2, 3)),
            (first, later, later_receipts, later_wire, (0, 1)),
            (first, later, later_receipts, later_wire, range(len(later))),
        ]:
            changed = list(current)
            for i in positions:
                event = list(changed[i])
                event[1] = b"y" * 32
                changed[i] = tuple(event)
            with self.assertRaisesRegex(ValueError, "owner"):
                verify(baseline + changed, baseline, receipts, "a" * 64, wire)

    def test_control_rejects_too_few_inputs_even_when_all_copies_agree(self):
        from inspect_plans import check_actual

        for read in (0, 3):
            rows, receipts, wire = batch()
            terminal = list(rows[3])
            event = json.loads(terminal[4])
            event["rows_read"] = receipts[1]["receipt"]["rows_read"] = read
            wire["receipt"]["rows_read"] = read
            terminal[4] = json.dumps(event)
            rows[3] = tuple(terminal)
            with self.subTest(check="restart", read=read), self.assertRaisesRegex(
                ValueError, "input rows"
            ):
                verify(rows, [], receipts, "a" * 64, wire)
            control = dict(mode="analyze", compute_route="Native(Published)", actual=wire,
                           plan={"nodes": [dict(operator="scan", hint_offered=True)]})
            with self.subTest(check="wire", read=read), self.assertRaisesRegex(
                ValueError, "input rows"
            ):
                check_actual(control, receipts[1], rows=4, offers=1)

    def test_union_all_counts_inputs_across_scans(self):
        from inspect_plans import check_actual

        completion = native()["evidence"][0]
        receipt = completion["receipt"]
        receipt.update(rows_read=8, hinted_scans=2)
        receipt["filter_bindings"]["bound"] = 2
        control = dict(mode="analyze", compute_route="Native(Published)",
                       actual=dict(rows=8, elapsed_us=1, receipt=receipt),
                       plan={"nodes": [dict(operator="scan", hint_offered=True)] * 2})
        check_actual(control, completion, rows=8, offers=2)
        receipt["rows_read"] = 7
        with self.assertRaisesRegex(ValueError, "input rows"):
            check_actual(control, completion, rows=8, offers=2)

    def test_analyze_controls_require_binding_even_if_both_copies_agree(self):
        from inspect_plans import check_actual

        _, receipts, wire = batch()
        completion = receipts[1]
        control = dict(mode="analyze", compute_route="Native(Published)", actual=wire,
                       plan={"nodes": [dict(operator="scan", hint_offered=True)]})
        check_actual(control, completion, rows=4, offers=1)
        for data in (None, dict(bound=0, declined=1, unreported=0),
                     dict(bound=0, declined=0, unreported=1)):
            bad = copy.deepcopy(completion)
            if data is None:
                del bad["receipt"]["filter_bindings"]
            else:
                bad["receipt"]["filter_bindings"] = data
            same_bad = dict(control, actual=dict(wire, receipt=bad["receipt"]))
            with self.assertRaises(ValueError):
                check_actual(same_bad, bad, rows=4, offers=1)
        with self.assertRaises(ValueError):
            check_actual(control, dict(completion, route="fallback"), rows=4, offers=1)
        with self.assertRaises(ValueError):
            check_actual(control, completion, rows=4, offers=0)

    def test_analyze_response_must_match_that_attempt_and_receipt(self):
        rows, receipts, wire = batch()
        verify(rows, [], receipts, "a" * 64, wire)
        for bad in [None, {}, dict(wire, elapsed_us=True), dict(wire, rows=3),
                    dict(wire, elapsed_us=2), dict(wire, receipt={})]:
            with self.assertRaisesRegex(ValueError, "wire"):
                verify(rows, [], receipts, "a" * 64, bad)
        wire["receipt"]["filter_bindings"].update(bound=0, declined=1)
        with self.assertRaisesRegex(ValueError, "wire"):
            verify(rows, [], receipts, "a" * 64, wire)

    def test_reject_changed_binding_even_if_total_offers_match(self):
        rows, receipts, wire = batch()
        verify(rows, [], receipts, "a" * 64, wire)
        receipts[0]["receipt"]["filter_bindings"].update(bound=0, declined=1)
        with self.assertRaises(ValueError):
            verify(rows, [], receipts, "a" * 64, wire)
        rows, receipts, wire = batch()
        terminal = list(rows[1])
        event = json.loads(terminal[4])
        event["filter_bindings"]["bound"] = True
        terminal[4] = json.dumps(event)
        rows[1] = tuple(terminal)
        with self.assertRaises(ValueError):
            verify(rows, [], receipts, "a" * 64, wire)

    def test_reject_changed_prior_history_and_cross_owner_events(self):
        prior, _, _ = batch()
        rows, receipts, wire = batch(len(prior))
        verify(prior + rows, prior, receipts, "a" * 64, wire)
        for position, field, value in [(0, 0, 9), (1, 1, b"y" * 32), (0, 5, 101),
                                       (9, 1, b"y" * 32), (9, 3, 0), (8, 2, prior[0][2])]:
            changed = prior + rows
            item = list(changed[position])
            item[field] = value
            changed[position] = tuple(item)
            with self.assertRaises(ValueError):
                verify(changed, prior, receipts, "a" * 64, wire)

    def test_reject_missing_replayed_or_inconsistent_receipt(self):
        rows, good, wire = batch()
        for bad in [good[:-1], good + good[:1], good[::-1],
                    [dict(good[0], receipt={}), *good[1:]],
                    [dict(good[0], sql="b" * 64), *good[1:]]]:
            with self.assertRaises(ValueError):
                verify(rows, [], bad, "a" * 64, wire)
        for field in ("scans", "rows_read", "peak_reserved"):
            rows, bad, wire = batch()
            bad[0]["receipt"][field] += 1
            with self.assertRaises(ValueError):
                verify(rows, [], bad, "a" * 64, wire)
