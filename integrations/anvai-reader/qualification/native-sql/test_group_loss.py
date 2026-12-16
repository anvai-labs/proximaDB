"""Require an interrupted producer, three independent retries and a warm repeat."""
import unittest
from copy import deepcopy

from active_origin import publication_keys
from concurrent_proof import owner
from test_active_miss import counters, evidence
from test_concurrent_proof import samples
from wait_group import traffic, verify


def group_loss():
    starts, receipts, meters = samples(5)
    ends = list(reversed(starts[5:]))
    records = starts[:4] + [ends[0], *ends[1:4][::-1], starts[4], ends[4]]
    for i, row in enumerate(records):
        scope = owner("reader_peer" if i in (0, 4) else "postgres")
        body = evidence()[0][1][4] if i == 4 else row[4]
        records[i] = (i+1, scope, row[2], row[3], body, row[5])
    live = []
    for m in meters:
        run = m["run"]
        m.update(slot=int(run == 1), hit=4 if run == 5 else 3, range_waits=counters())
        if 2 <= run <= 4:
            live.append([run, m["attempt_id"]])
            m.update(ranges=40, range_waits=counters(joined=3, notified=3, recheck_hits=2,
                                                    recheck_misses=1))
        if run == 1:
            m.update(grants=8, ok=False, ranges=5)
    return records, receipts[1:4][::-1]+receipts[4:], meters, live[::-1]


class GroupLoss(unittest.TestCase):
    def test_joins_failed_leader_survivors_and_warm_by_attempt(self):
        def check(args):
            return verify(*args, "query", 1, 3, 13, recovery=True)

        data = group_loss()
        self.assertEqual(check(data), [18, 40, 40, 40, 28])
        for change in (
            lambda j, r, m, w: j.__setitem__(4, (5, j[4][1], j[4][2], 1, j[5][4], 2)),
            lambda j, r, m, w: j.__setitem__(4, (5, j[5][1], *j[4][2:])),
            lambda j, r, m, w: j.__setitem__(8, (9, j[8][1], j[3][2], *j[8][3:])),
            lambda j, r, m, w: j.__setitem__(7, j[8]),
            lambda j, r, m, w: r.append(r[0]),
            lambda j, r, m, w: r[0].update(route="fallback"),
            lambda j, r, m, w: r[-1].update(attempt_id=r[0]["attempt_id"]),
            lambda j, r, m, w: w.pop(),
            lambda j, r, m, w: w[2].__setitem__(1, m[0]["attempt_id"]),
            lambda j, r, m, w: m[-1].update(grants=9),
            lambda j, r, m, w: m[-1].update(resolutions=0),
            lambda j, r, m, w: m[-1].update(resolutions=2),
            lambda j, r, m, w: m[-1].update(ok=True),
            lambda j, r, m, w: m[-1].update(range_waits=counters(expired=1)),
            lambda j, r, m, w: m[2].update(slot=1),
            lambda j, r, m, w: m[3].update(ranges=28),
            lambda j, r, m, w: m[3]["range_waits"].update(notified=2, timed_out=1),
            lambda j, r, m, w: m[2]["range_waits"].update(recheck_misses=0, recheck_hits=3),
            lambda j, r, m, w: m[1]["range_waits"].update(recheck_misses=2, recheck_hits=1),
            lambda j, r, m, w: m[0].update(ranges=29),
            lambda j, r, m, w: m[0].update(range_waits=counters(joined=1, notified=1, recheck_hits=1)),
            lambda j, r, m, w: m[0].update(hit=3),
        ):
            altered = deepcopy(data)
            change(*altered)
            with self.assertRaises(ValueError):
                check(altered)
        with self.assertRaises(ValueError):
            verify(*data, "query", 1, 3, 13)

    def test_retries_cannot_be_partial_early_or_charged_to_the_warm_run(self):
        data, meta = publication_keys(1, 13)
        first = sorted(data)[0]
        sizes = dict.fromkeys(data, 12008)
        held = (first, 3000, 11192)
        metadata = [(p, 0, 900) for p in sorted(meta)]
        cold = metadata + [(first, 12000, 12008), (first, 11192, 12000)]
        probes = metadata*3 + [(first, 0, 2048)]*3
        rest = [(p, 12000, 12008) for p in sorted(data)[1:] for _ in range(3)]
        rest += [(first, 11192, 11200)]*33
        warm = metadata + [(p, 0, 2048) for p in sorted(data)]
        phases = [cold, probes, [held], [], [held]*3, rest, warm]

        def check(parts, writes=3):
            traffic(parts, held, (3000, 11192), 1, 13, [18, 40, 40, 40, 28],
                    sizes, retry_writes=writes)

        check(phases)
        for writes in (2, 4, True):
            with self.assertRaises(ValueError):
                check(phases, writes)
        for change in (
            lambda p: p[3].append(p[4].pop()),
            lambda p: p[5].append(p[4].pop()),
            lambda p: p[4].__setitem__(1, (first, 2999, 11192)),
            lambda p: p[4].__setitem__(2, (first, 3000, 5000)),
            lambda p: p[5].__setitem__(0, held),
            lambda p: p[5].__setitem__(0, (p[5][0][0], 70, 78)),
            lambda p: p[6].__setitem__(-1, held),
            lambda p: p[6].__setitem__(-1, p[6][-2]),
            lambda p: p[6].__setitem__(0, p[6][1]),
            lambda p: p[6].__setitem__(0, (p[6][0][0], 0, 1)),
            lambda p: p[6].__setitem__(-1, (p[6][-1][0], False, 2048)),
            lambda p: p[1].__setitem__(0, (p[1][0][0], 0, 1)),
        ):
            altered = deepcopy(phases)
            change(altered)
            with self.assertRaises(ValueError):
                check(altered)
