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

    def test_held_bytes_cannot_be_fetched_again_under_different_boundaries(self):
        path, start, stop = self.held
        for additional in (
            [(path, start, stop + 1)],
            [(path, start - 1, start + 1)],
            [(path, start, start + 4), (path, start + 4, stop)],
            [(path, stop - 1, stop)],
            [(path, 0, 19008)],
        ):
            for phase in (1, 2):
                for shared in (False, True):
                    phases = deepcopy(self.phases)
                    if not shared:
                        phases[1].append(self.held)
                    phases[phase].extend(additional)
                    with self.subTest(extra=additional, phase=phase, shared=shared):
                        with self.assertRaises(ValueError):
                            self.check(phases, shared, [7, len(phases[1]) + len(phases[2]) - 1])

    def test_timeout_keeps_partial_trace_without_certifying_the_arm(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from active_origin import RangeGate
        from shared_miss import trace

        with TemporaryDirectory() as folder:
            path = Path(folder)
            gate = RangeGate({self.held[0]: (3000, 12000)})
            gate.arm_pair()
            with self.assertRaises(TimeoutError):
                with trace(path, gate) as phases:
                    gate.claim(*self.held)
                    phases.append(gate.take_requests())
                    gate.claim(*self.probe)
                    raise TimeoutError
            saved = json.loads((path / "requests.json").read_bytes())
            self.assertIs(saved["verified"], False)
            self.assertEqual(saved["phases"], [[list(self.held)]])
            self.assertEqual(saved["unassigned"], [list(self.probe)])
