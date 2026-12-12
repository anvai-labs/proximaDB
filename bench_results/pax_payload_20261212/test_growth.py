import unittest

from growth import LIMITS, envelope, payload_points, vector_points


class GrowthTest(unittest.TestCase):
    def test_envelope_removes_dominated_and_unsupported_points(self):
        # Four requests cost 10 bytes, two cost 16, and one costs 24.
        points = {0: (4, 10), 1: (4, 11), 2: (3, 15), 3: (2, 16), 4: (1, 24)}
        self.assertEqual(envelope(points), [(0, 0), (3, 3), (4, 8)])

    def test_bracket_exact_boundaries(self):
        def probe(limit):
            if limit >= 100:
                return 1, 110
            if limit >= 30:
                return 2, 40
            return 3, 10

        points = payload_points(probe)
        self.assertEqual(envelope(points), [(0, 0), (30, 30), (100, 70)])
        self.assertTrue(set(LIMITS) <= set(points))

    def test_missing_or_unpaired_vectors_fail(self):
        with self.assertRaises(ValueError):
            vector_points([])
        rows = [
            {
                "query": q,
                "route": route,
                "policy": cap,
                "gets": 4,
                "bytes": 50,
                "hits_at_10": 10,
            }
            for q in range(32)
            for route in ("ann", "exact")
            for cap in LIMITS
        ]
        self.assertEqual(vector_points(rows)["ann"][0], (128, 1600))
        with self.assertRaises(ValueError):
            vector_points(rows + rows[:1])
        rows[1]["bytes"] = 1100
        with self.assertRaises(ValueError):
            vector_points(rows)
        rows[1]["bytes"] = 50
        rows[1]["hits_at_10"] = 9
        with self.assertRaises(ValueError):
            vector_points(rows)
