"""Two copies of the same SQL cannot be paired by digest or arrival time."""
import json
import unittest
from copy import deepcopy
from hashlib import sha256
from uuid import UUID

from concurrent_proof import verify
from scan_proof import drained
from test_evidence import native


class OverlapTest(unittest.TestCase):
    def setUp(self):
        starts, ends, receipts, meters = [], [], [], []
        for i in (1, 2):
            uid = UUID(int=i)
            owner = bytes(32)
            start = json.dumps(dict(event="started", mode="select"))
            starts.append((i, owner, uid.bytes, 0, start, 1))
            ev = native()["evidence"][0]
            ev.update(attempt_id=str(uid), sql=sha256(b"query").hexdigest(),
                      scan_coverage=[dict(run=i, eof=drained(None, 49, 0))])
            binding = dict(bound=0, declined=0, unreported=0)
            ev["receipt"].update(operators={"scan": 1}, scans=1, hinted_scans=0,
                                 filter_bindings=binding, peak_reserved=i)
            receipts.append(ev)
            terminal = dict(event="converted", scans=1, rows=1, rows_read=3,
                            peak_reserved=i, filter_bindings=binding, elapsed_us=1)
            ends.append((5-i, owner, uid.bytes, 1, json.dumps(terminal), 2))
            meters.append(dict(run=i, attempt_id=str(uid), ok=True, grants=137, resolutions=1,
                               open_us=10, open_whole=13 if i == 1 else 0, open_ranges=2 if i == 1 else 15,
                               whole=13 if i == 1 else 0, ranges=30 if i == 1 else 28,
                               bad=0, range_4xx=0, hit=i-1, fill=1))
        self.data = [starts + ends[::-1], receipts, meters[::-1]]

    def check(self, data):
        verify(*data, "query", 1, 3, 15)

    def test_requires_overlap_and_complete_bijection(self):
        self.check(self.data)
        for change in (
            lambda j, r, m: j.reverse(),
            lambda j, r, m: j.__setitem__(1, (2, bytes([1])*32, *j[1][2:])),
            lambda j, r, m: j.__setitem__(2, (3, *j[3][1:])),
            lambda j, r, m: r.__setitem__(1, r[0]),
            lambda j, r, m: r[0].update(sql="wrong"),
            lambda j, r, m: r[0].update(route="fallback"),
            lambda j, r, m: r[0]["receipt"].update(peak_reserved=2),
            lambda j, r, m: m[0].update(run=1),
            lambda j, r, m: m[0].update(grants=7),
            lambda j, r, m: m[0].update(fill=0),
            lambda j, r, m: m[0].update(hit=0),
            lambda j, r, m: m[1].update(hit=2),
            lambda j, r, m: m[0].update(open_ranges=2),
            lambda j, r, m: m[0].update(open_whole=15, whole=15, open_ranges=0),
            lambda j, r, m: m[0].update(ranges=27),
            lambda j, r, m: m[1].update(ranges=15),
            lambda j, r, m: m[1].update(whole=0, open_whole=0, open_ranges=15),
            lambda j, r, m: m.pop(),
        ):
            data = deepcopy(self.data)
            change(*data)
            with self.assertRaises(ValueError):
                self.check(data)
        j, r, m = deepcopy(self.data)
        m[0]["attempt_id"], m[1]["attempt_id"] = m[1]["attempt_id"], m[0]["attempt_id"]
        with self.assertRaises(ValueError):
            self.check([j, r, m])

    def test_serial_pair_fails_even_with_perfect_sequence_and_accounting(self):
        j, r, m = self.data
        serial = [(i, *row[1:]) for i, row in enumerate([j[0], j[3], j[1], j[2]], 1)]
        with self.assertRaisesRegex(ValueError, "no overlap"):
            self.check([serial, r, m])

    def test_both_clients_can_miss_inventory(self):
        self.data[2][0].update(hit=0, whole=13, open_whole=13, open_ranges=2)
        self.check(self.data)

    def test_a_hit_must_already_be_visible_in_its_own_snapshot(self):
        meters = self.data[2]
        meters[1].update(hit=1)
        self.check(self.data)  # Both can see the final shared total.
        meters[0].update(hit=0)
        with self.assertRaisesRegex(ValueError, "inventory"):
            self.check(self.data)
