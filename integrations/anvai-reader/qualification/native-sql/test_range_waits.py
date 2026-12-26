"""Reader wait accounting is scoped to the run carrying the host meter."""
import unittest
from copy import deepcopy

from active_miss import verify
from shared_miss import take_waits
from test_active_miss import counters, evidence


class WaitEvidence(unittest.TestCase):
    def test_rechecks_are_independent_of_the_reason_for_waking(self):
        for values in (counters(), counters(joined=1, notified=1, recheck_misses=1),
                       counters(joined=1, timed_out=1, recheck_hits=1)):
            sample = dict(run=2, range_waits=values)
            self.assertEqual(take_waits(sample), values)
            self.assertEqual(sample, {"run": 2})
        for invalid in (None, {}, counters(extra=1), counters(joined=True),
                        counters(elapsed_us=-1), counters(elapsed_us=1),
                        counters(pending=1, joined=1), counters(abandoned=1, joined=1),
                        counters(notified=1), counters(recheck_hits=1),
                        counters(joined=1, timed_out=1), counters(limited=1)):
            with self.assertRaises(ValueError):
                take_waits({"range_waits": invalid})

    def test_only_the_survivor_can_wait_in_an_interruption(self):
        journal, receipts, meters = evidence()
        journal[1], journal[2] = (2, *journal[2][1:]), (3, *journal[1][1:])
        meters[0]["hit"] = 1
        for sample in meters:
            sample["range_waits"] = counters()
        for timing, values in (
            ("probe", counters(joined=1, notified=1, recheck_misses=1)),
            ("retry", counters(joined=1, timed_out=1, recheck_misses=1)),
            ("retry", counters(expired=1)),
        ):
            meters[1]["range_waits"] = values
            verify(journal, receipts, meters, "query", 1, 3, overlap=timing)
            for slot, bad in (
                (0, values), (2, values), (1, counters()), (1, None),
                (1, counters(joined=1, notified=1, recheck_hits=1)),
                (1, counters(joined=2, timed_out=2, recheck_misses=2)),
            ):
                changed = deepcopy(meters)
                changed[slot]["range_waits"] = bad
                with self.assertRaises(ValueError):
                    verify(journal, receipts, changed, "query", 1, 3, overlap=timing)
            with self.assertRaises(ValueError):
                verify(journal, receipts, meters, "query", 1, 3,
                       overlap="retry" if timing == "probe" else "probe")
