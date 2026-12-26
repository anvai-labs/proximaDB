"""Negative controls for the local window experiment."""
import unittest
from extract import check_openings

from verify import audit, load, reconcile


def sample(run, gets):
    return dict(run=run, whole=0, whole_bytes=0, stream=2 * run,
                stream_bytes=100 * run, range=gets, range_bytes=1000 * gets,
                admission=None, memory_bytes=0, disk_bytes=0, handle_bytes=0)


def meter(run, attempt):
    return dict(run=run, attempt_id=attempt, bad=0, ranges=5, whole=0)


class Reconcile(unittest.TestCase):
    def setUp(self):
        self.meters = [meter(1, "a"), meter(2, "a")]
        self.samples = [sample(2, 6), sample(1, 4)]

    def check(self):
        return reconcile("a", [1, 2], self.meters, self.samples, {})

    def test_reversed_join_uses_process_delta_once(self):
        totals, metadata = self.check()
        self.assertEqual(totals["range_bytes"], 6000)
        self.assertIsNone(metadata)

    def test_missing_duplicate_foreign_and_retry(self):
        for change in (dict(run=1), dict(attempt_id="b"), dict(bad=1),
                       dict(ranges=6), dict(ranges=True)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.meters[1] = meter(2, "a") | change
                self.check()
        self.meters[1] = meter(2, "a")
        self.samples.pop()
        with self.assertRaises(ValueError):
            self.check()

    def test_reversed_snapshot_and_outside_admission(self):
        current = sample(2, 6) | dict(admission=3200)
        prior = sample(1, 3)
        for change in (dict(range_bytes=2000), dict(admission=3099),
                       dict(admission=6201), dict(whole_bytes=False)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                reconcile("a", [2], [meter(2, "a")], [current | change], prior)

    def test_snapshots_must_be_comparable(self):
        self.samples[1]["range_bytes"] = 7000
        with self.assertRaises(ValueError):
            self.check()


class Openings(unittest.TestCase):
    def setUp(self):
        self.meters = [dict(whole=0, open_whole=0, ranges=16, open_ranges=15,
                            grants=2, resolutions=1, ok=True, range_4xx=0)
                       for _ in range(2)]
        self.eof = [dict(filter=dict(bound=True, files_considered=13, files_selected=1),
                         groups=dict(examined=4, pruned=3)) for _ in range(2)]
        self.detail = dict(hinted_scans=2, filter_bindings=dict(bound=2, declined=0, unreported=0))

    def check(self):
        check_openings(1, "join", self.detail, self.eof, self.meters)

    def test_compensating_geometry(self):
        self.check()
        for a, b in zip(self.eof, (0, 2)):
            a["filter"]["files_selected"] = b
        with self.assertRaises(ValueError):
            self.check()

    def test_compensating_ranges(self):
        self.meters[0]["ranges"] -= 1
        self.meters[1]["ranges"] += 1
        with self.assertRaises(ValueError):
            self.check()

    def test_mistyped_filter_values(self):
        for field, value in (("bound", 1), ("files_selected", True)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.setUp()
                self.eof[0]["filter"][field] = value
                self.check()

    def test_declined_filter(self):
        self.detail["filter_bindings"]["declined"] = 1
        with self.assertRaises(ValueError):
            self.check()


class Matrix(unittest.TestCase):
    def setUp(self):
        self.rows = load()

    def test_matrix(self):
        audit(self.rows)

    def test_compensated_warm_request(self):
        row = next(r for r in self.rows if r["query"] == "warm")
        row["gets"] += 1
        row["range"] += 1
        row["range_bytes"] += 2048
        row["origin_bytes"] += 2048
        with self.assertRaises(ValueError):
            audit(self.rows)

    def test_missing_duplicate_wrong_or_extra(self):
        for rows in (self.rows[1:], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                audit(rows)
        for key, change in (
            ("cold", dict(gets=0)), ("cold", dict(origin_bytes=1)),
            ("cold", dict(admission_bytes=1)), ("warm", dict(admission_bytes=1)),
            ("warm", dict(memory_bytes=1)), ("repeat", dict(memory_bytes=0)),
            ("warm", dict(rows=0)), ("short", dict(eof=1)),
            ("join", dict(scans=1)), ("packed", dict(admission_gets=15)),
            ("packed", dict(answer="e"*64)), ("client2", dict(overlap_ns=0)),
            ("filtered", dict(considered=0)), ("filtered", dict(pruned=1)),
            ("filtered", dict(selected=2)), ("short", dict(examined=1)),
            ("cold", dict(answer="0"*64)), ("cold", dict(hwm_kib=1)),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                copy = [dict(row) for row in self.rows]
                next(row for row in copy if row["query"] == key).update(change)
                audit(copy)
