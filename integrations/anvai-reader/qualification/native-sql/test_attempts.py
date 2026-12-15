"""Negative controls for the isolated native restart experiment."""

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
            row["receipt"].update(scans=1, operators={"scan": 1})
            receipts.append(row)
            end = {"event": "converted", "rows": 4, "elapsed_us": 1, "scans": 1,
                   "rows_read": 3, "peak_reserved": 128,
                   "filter_bindings": {"bound": 1, "declined": 0, "unreported": 0}}
        for step, event in enumerate([start, end]):
            rows.append((seq + step, b"x" * 32, key.bytes, step, json.dumps(event), 100))
    return rows, receipts


class AttemptTest(unittest.TestCase):
    def test_single_principal_is_stable_within_and_across_restarts(self):
        first, first_receipts = batch()
        later, later_receipts = batch(len(first))
        for baseline, current, receipts, positions in [
            ([], first, first_receipts, (2, 3)),
            (first, later, later_receipts, (0, 1)),
            (first, later, later_receipts, range(len(later))),
        ]:
            changed = list(current)
            for i in positions:
                event = list(changed[i])
                event[1] = b"y" * 32
                changed[i] = tuple(event)
            with self.assertRaisesRegex(ValueError, "owner"):
                verify(baseline + changed, baseline, receipts, "a" * 64)

    def test_reject_changed_binding_even_if_total_offers_match(self):
        rows, receipts = batch()
        verify(rows, [], receipts, "a" * 64)
        receipts[0]["receipt"]["filter_bindings"].update(bound=0, declined=1)
        with self.assertRaises(ValueError):
            verify(rows, [], receipts, "a" * 64)
        rows, receipts = batch()
        terminal = list(rows[1])
        event = json.loads(terminal[4])
        event["filter_bindings"]["bound"] = True
        terminal[4] = json.dumps(event)
        rows[1] = tuple(terminal)
        with self.assertRaises(ValueError):
            verify(rows, [], receipts, "a" * 64)

    def test_reject_changed_prior_history_and_cross_owner_events(self):
        prior, _ = batch()
        rows, receipts = batch(len(prior))
        verify(prior + rows, prior, receipts, "a" * 64)
        for position, field, value in [(0, 0, 9), (1, 1, b"y" * 32), (0, 5, 101),
                                       (9, 1, b"y" * 32), (9, 3, 0), (8, 2, prior[0][2])]:
            changed = prior + rows
            item = list(changed[position])
            item[field] = value
            changed[position] = tuple(item)
            with self.assertRaises(ValueError):
                verify(changed, prior, receipts, "a" * 64)

    def test_reject_missing_replayed_or_inconsistent_receipt(self):
        rows, good = batch()
        for bad in [good[:-1], good + good[:1], good[::-1],
                    [dict(good[0], receipt={}), *good[1:]],
                    [dict(good[0], sql="b" * 64), *good[1:]]]:
            with self.assertRaises(ValueError):
                verify(rows, [], bad, "a" * 64)
        for field in ("scans", "rows_read", "peak_reserved"):
            rows, bad = batch()
            bad[0]["receipt"][field] += 1
            with self.assertRaises(ValueError):
                verify(rows, [], bad, "a" * 64)
