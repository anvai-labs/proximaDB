"""Two copies of the same SQL cannot be paired by digest or arrival time."""
import json
import unittest
from copy import deepcopy
from hashlib import sha256
from uuid import UUID

from concurrent_proof import verify
from scan_proof import drained
from test_evidence import native


def samples(width=2):
    starts, ends, receipts, meters = [], [], [], []
    for i in range(1, width + 1):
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
        ends.append((2*width+1-i, owner, uid.bytes, 1, json.dumps(terminal), 2))
        meters.append(dict(run=i, attempt_id=str(uid), ok=True, grants=137, resolutions=1,
                           open_us=10, open_whole=13 if i == 1 else 0, open_ranges=2 if i == 1 else 15,
                           whole=13 if i == 1 else 0, ranges=30 if i == 1 else 28,
                           bad=0, range_4xx=0, hit=i-1, fill=1))
    return [starts + ends[::-1], receipts, meters[::-1]]


class OverlapTest(unittest.TestCase):
    def setUp(self):
        self.data = samples()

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

    def test_grants_must_cover_all_reader_pulls(self):
        for receipt in self.data[1]:
            receipt["receipt"]["rows_read"] = 65_537
        for i in (2, 3):
            row = self.data[0][i]
            terminal = dict(json.loads(row[4]), rows_read=65_537)
            self.data[0][i] = (*row[:4], json.dumps(terminal), row[5])
        for m in self.data[2]:
            m["grants"] = 139
        verify(*self.data, "query", 1, 65_537, 15)
        for m in self.data[2]:
            m["grants"] = 137
        with self.assertRaises(ValueError):
            verify(*self.data, "query", 1, 65_537, 15)

    def test_distinct_principals_are_bound_to_their_own_runs_and_revocation(self):
        from concurrent_proof import owner, verify_principals

        journal, receipts, meters = self.data
        for i, subject in enumerate(["postgres", "reader_peer"]):
            for pos in (i, 3-i):
                row = journal[pos]
                journal[pos] = (row[0], owner(subject), *row[2:])
            meters[1-i]["slot"] = i
        denied = json.dumps(dict(event="failed", reason="denied", stage="binding"))
        for n, user, end in [(5, "reader_peer", denied), (7, "postgres", journal[3][4])]:
            key = UUID(int=n).bytes
            journal.extend([(n, owner(user), key, 0, journal[0][4], 3),
                            (n+1, owner(user), key, 1, end, 4)])
        warm = deepcopy(receipts[0])
        warm["attempt_id"] = str(UUID(int=7))
        warm["scan_coverage"][0]["run"] = 3
        receipts.append(warm)
        meters.append(dict(meters[0], slot=0, run=3, attempt_id=warm["attempt_id"], hit=2))

        # Only the primary preloads the cache. The peer must be warm
        # on its first request even if it opens before the primary.
        seed = deepcopy(receipts[0])
        seed["attempt_id"] = str(UUID(int=8))
        receipts.insert(0, seed)
        for event in receipts[1:]:
            event["scan_coverage"][0]["run"] += 1
        meters.insert(0, dict(meters[1], attempt_id=seed["attempt_id"], hit=0))
        meters[2].update(whole=0, open_whole=0, open_ranges=15, ranges=28)
        for sample in meters[1:]:
            sample.update(run=sample["run"]+1, hit=2 if sample is not meters[-1] else 3)
        journal[:0] = [(0, owner("postgres"), UUID(int=8).bytes, step, journal[pos][4], 0)
                       for step, pos in [(0, 0), (1, 3)]]
        journal[:] = [(i, *row[1:]) for i, row in enumerate(journal, 1)]

        def check(j, r, m):
            verify_principals(j, r, m, "query", 1, 3, 15)

        check(journal, receipts, meters)
        for positions in [(0, 1), (2,), (3, 4), (6, 7), (8, 9), (2, 3, 4, 5)]:
            rows = list(journal)
            for pos in positions:
                row = rows[pos]
                other = owner("postgres") if row[1] == owner("reader_peer") else owner("reader_peer")
                rows[pos] = (row[0], other, *row[2:])
            with self.assertRaises(ValueError):
                check(rows, receipts, meters)
        for change in (
            lambda j, r, m: m[0].update(slot=1),
            lambda j, r, m: m[0].update(ranges=15),
            lambda j, r, m: m[1].update(grants=11),
            lambda j, r, m: m[1].update(slot=0),
            lambda j, r, m: m[1].update(slot=True),
            lambda j, r, m: m[1].update(ranges=29),
            lambda j, r, m: m[1].update(whole=13, open_whole=13, open_ranges=2),
            lambda j, r, m: m[2].update(hit=0),
            lambda j, r, m: m[3].update(slot=1),
            lambda j, r, m: m[3].update(hit=2),
            lambda j, r, m: m[3].update(grants=0),
            lambda j, r, m: m[3].update(ranges=29),
            lambda j, r, m: m.append(dict(m[3], attempt_id=str(UUID(int=5)))),
            lambda j, r, m: r[3].update(route="fallback"),
            lambda j, r, m: j.__setitem__(7, (*j[7][:4], j[9][4], 4)),
            lambda j, r, m: j.__setitem__(7, (*j[7][:2], j[3][2], *j[7][3:])),
        ):
            data = deepcopy(self.data)
            change(*data)
            with self.assertRaises(ValueError):
                check(*data)

    def test_cold_pair_binds_each_meter_to_its_own_attempt_and_grant(self):
        from concurrent_proof import owner
        from shared_miss import verify
        from test_active_miss import counters

        j, r, m = self.data
        for i in range(4):
            subject = "reader_peer" if i in (0, 3) else "postgres"
            j[i] = (j[i][0], owner(subject), *j[i][2:])
        m[0].update(slot=0)
        m[1].update(slot=1, hit=1)
        self.assertEqual(verify(j, r, m, "query", 1, 3, 13), [43, 28])
        observed = deepcopy(m)
        for sample in observed:
            sample["range_waits"] = counters()
        with self.assertRaises(ValueError):
            verify(j, r, observed, "query", 1, 3, 13, shared=True)
        observed[0]["range_waits"] = counters(joined=1, notified=1, recheck_hits=1)
        self.assertEqual(verify(j, r, observed, "query", 1, 3, 13, shared=True), [43, 28])
        with self.assertRaises(ValueError):
            verify(j, r, observed, "query", 1, 3, 13)
        # Each complete opening validates all 13 files itself. The follower
        # has only those probes. The first opening has 15 additional GETs.
        for i, spare in enumerate((0, 15)):
            case = deepcopy(observed)
            w = case[i]["range_waits"]
            w.update(joined=spare + 1, timed_out=spare + 1, notified=0,
                     recheck_hits=1, recheck_misses=spare)
            verify(j, r, case, "query", 1, 3, 13, shared=True)
            w.update(joined=spare + 2, timed_out=spare + 2, recheck_misses=spare + 1)
            with self.assertRaises(ValueError):
                verify(j, r, case, "query", 1, 3, 13, shared=True)
        observed[0]["range_waits"]["pending"] = 1
        with self.assertRaises(ValueError):
            verify(j, r, observed, "query", 1, 3, 13, shared=True)
        for mutate in (
            lambda j, r, m: m[0].update(slot=False),
            lambda j, r, m: m[1].update(slot=0),
            lambda j, r, m: m[0].update(hit=0),
            lambda j, r, m: m[0].update(grants=1),
            lambda j, r, m: m[1].update(whole=0, open_whole=0, open_ranges=15),
            lambda j, r, m: j.__setitem__(2, (3, j[0][1], *j[2][2:])),
            lambda j, r, m: r[0].update(route="fallback"),
        ):
            data = deepcopy(self.data)
            mutate(*data)
            with self.assertRaises(ValueError):
                verify(*data, "query", 1, 3, 13)


class TestPairedWindows(unittest.TestCase):
    def test_only_expected_settings_and_no_process_attribution(self):
        from concurrent_proof import paired_samples

        settings = dict(window_growth="budgeted", target_rows=1024)
        base = dict(run=1, read_settings=settings)
        self.assertEqual(paired_samples([base]), [dict(run=1)])
        self.assertIn("read_settings", base)
        for extra in [dict(read_settings=None), dict(process_bytes_at_finish={}),
                      dict(read_settings=dict(settings, window_growth="off")),
                      dict(read_settings=dict(settings, target_rows=8192))]:
            with self.assertRaises(ValueError):
                paired_samples([base, dict(base, **extra)])
