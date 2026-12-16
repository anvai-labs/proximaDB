"""The held interval, the live subscriptions and the completions must agree."""
import unittest
from copy import deepcopy

from active_origin import publication_keys
from concurrent_proof import owner
from test_active_miss import counters
from test_concurrent_proof import samples
from wait_group import traffic, verify


def group():
    journal, receipts, meters = samples(4)
    for i, event in enumerate(journal):
        subject = "reader_peer" if i in (0, 7) else "postgres"
        journal[i] = event[:1] + (owner(subject),) + event[2:]
    live = []
    for m in reversed(meters):
        lead = m["run"] == 1
        m.update(slot=int(lead), hit=3, range_waits=counters() if lead else
                 counters(joined=1, notified=1, recheck_hits=1))
        if not lead:
            live.append([m["run"], m["attempt_id"]])
    return journal, receipts, meters, live


class WaitGroup(unittest.TestCase):
    def test_three_distinct_pending_attempts_must_all_finish(self):
        def check(args):
            return verify(*args, "query", 1, 3, 13)

        data = group()
        self.assertEqual(check(data), [43, 28, 28, 28])
        for change in (
            lambda j, r, m, w: w.pop(),
            lambda j, r, m, w: w.__setitem__(0, w[1]),
            lambda j, r, m, w: w[0].__setitem__(1, m[-1]["attempt_id"]),
            lambda j, r, m, w: w[1].__setitem__(0, 3.0),
            lambda j, r, m, w: j.__setitem__(3, j[4]),
            lambda j, r, m, w: j.__setitem__(1, (2, j[0][1], *j[1][2:])),
            lambda j, r, m, w: r[2].update(route="fallback"),
            lambda j, r, m, w: (m[-1].update(ranges=16), m[0].update(ranges=42)),
            lambda j, r, m, w: m[1].update(slot=1),
            lambda j, r, m, w: m[0].update(hit=2),
            lambda j, r, m, w: m[1].update(range_waits=counters()),
            lambda j, r, m, w: m[0]["range_waits"].update(notified=0, timed_out=1),
            lambda j, r, m, w: m[0]["range_waits"].update(recheck_misses=1, recheck_hits=0),
            lambda j, r, m, w: m[-1]["range_waits"].update(expired=1),
        ):
            changed = deepcopy(data)
            change(*changed)
            with self.assertRaises(ValueError):
                check(changed)

    def test_metadata_can_interleave_but_every_follower_probes(self):
        data, metadata = publication_keys(1, 13)
        sizes = dict.fromkeys(data, 12008)
        path = sorted(data)[0]
        held = (path, 3000, 11192)
        meta = [(p, 0, 900) for p in sorted(metadata)]
        first = meta + [(path, 12000, 12008), (path, 11192, 12000), held]
        probes = [(path, 0, 2048)] * 3
        blocked = meta + probes[:1] + meta * 2 + probes[1:]
        after = [(p, 12000, 12008) for p in sorted(data)[1:] for _ in range(4)]
        after += [(path, 11192, 11200)] * 13

        def check(a, b, c):
            traffic([a[:-1], b, [a[-1]], [], c], held, (3000, 11192), 1, 13, [43, 28, 28, 28], sizes)

        check(first, blocked, after)
        with self.assertRaises(ValueError):
            traffic([first[:-1], blocked, [held], after[:1], after[1:]],
                    held, (3000, 11192), 1, 13, [43, 28, 28, 28], sizes)
        for a, b, c in (
            (first, blocked[:-1] + [held], after),
            (first, blocked[1:] + [blocked[2]], after),
            (first, blocked, after[:-1]),
            (first, blocked, after[:-1] + [(path, 11191, 11200)]),
            (first, blocked, after[:-1] + [meta[0]]),
            (first, blocked, [(after[0][0], 6000, 6008)] * 4 + after[4:]),
            (meta + [(path, 11999, 12007), (path, 11192, 11999), held],
             blocked, after[:-1] + [(path, 12000, 12008)]),
            (first, blocked, [(after[0][0], 0, 2048)] + after[1:]),
            (first, blocked, [after[5]] + after[1:]),
            (first, blocked, after[:-1] + [(path, 9999, 9999)]),
            (first, blocked, after[:-1] + [(path, 12000, 12009)]),
            (first, blocked, after[:-1] + [(path, 0, 2048)]),
            (first, blocked, [after[5]] * len(after)),
        ):
            with self.assertRaises(ValueError):
                check(a, b, c)
