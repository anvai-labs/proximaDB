"""Physical evidence for two overlapping reads of one cold range."""
import unittest
from copy import deepcopy

from shared_miss import check_requests


class RequestsTest(unittest.TestCase):
    def setUp(self):
        base = "/published-inventory/scale-1a/"
        path = base + "data/000000.parquet"
        meta = [(base + "metadata/" + name, 0, 100) for name in
                ("table.metadata.json", "list-001.avro", "m-001-000000.avro")]
        self.held = (path, 3000, 11192)
        self.probe = (path, 0, 2048)
        self.phases = [meta + [(path, 19000, 19008), (path, 18000, 19000), self.held],
                       meta + [self.probe], [(path, 11192, 12000)]]

    def check(self, phases, shared, gets):
        return check_requests(phases, self.held, (3000, 12000), 1, 1, shared, gets)

    def test_physical_duplicate_has_to_precede_release(self):
        self.check(self.phases, True, [7, 4])
        self.phases[1].append(self.held)
        self.check(self.phases, False, [7, 5])
        with self.assertRaises(ValueError):
            self.check(self.phases, True, [7, 5])
        self.phases[1][-2:] = [self.held, self.probe]
        with self.assertRaises(ValueError):
            self.check(self.phases, False, [7, 5])
        self.phases[1][-2:] = [self.probe, self.held]
        self.phases[2].append(self.phases[1].pop())
        with self.assertRaises(ValueError):
            self.check(self.phases, False, [7, 5])

    def test_neither_matching_totals_nor_matching_ranges_are_enough(self):
        for change in (
            lambda p: p[1].__setitem__(0, p[1][1]),
            lambda p: p[1].__setitem__(-1, (self.held[0], 0, 2049)),
            lambda p: p[1].__setitem__(-1, ("other", 0, 2048)),
            lambda p: p[0].__setitem__(-2, self.probe),
            lambda p: p[2].__setitem__(0, self.held),
            lambda p: p[2].__setitem__(0, ("other", 1, 2)),
            lambda p: p[2].append(p[1].pop()),
            lambda p: p[0].reverse(),
        ):
            phases = deepcopy(self.phases)
            change(phases)
            with self.assertRaises(ValueError):
                self.check(phases, True, [7, 4])
        for gets in ([6, 4], [8, 3], [5, 6]):
            with self.assertRaises(ValueError):
                self.check(self.phases, True, gets)
