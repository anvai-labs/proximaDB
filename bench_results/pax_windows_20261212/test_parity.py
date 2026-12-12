# SPDX-License-Identifier: Apache-2.0
import unittest

import parity


class ParityTests(unittest.TestCase):
    def test_output_and_budget_are_hard_requirements(self):
        self.assertFalse(parity.eligible("fine_ids", "scores", 0.1, 0.2, 1, 2))
        self.assertFalse(parity.eligible("resident", "scores", 0.1, 0.2, 3, 2))
        self.assertFalse(parity.eligible("full", "ids", 0.3, 0.2, 1, 2))
        self.assertTrue(parity.eligible("resident", "ids", 0.1, 0.2, 1, 2))

    def test_four_concurrent_gets_and_one_dependent_wave(self):
        rows = [{"gets": "5", "fused_us": "1000", "fetch_decode_us": "500"}]
        self.assertEqual(parity.projected_p95(rows, 4, 1), 13.5)

    def test_parallel_worker_cost_is_distinct_from_elapsed_latency(self):
        row = {
            "fused_us": "1000",
            "tiled_us": "400",
            "workers": "4",
            "fetch_decode_us": "100",
            "gets": "0",
        }
        self.assertEqual(parity.busy_us(row, True), 1700)
        self.assertEqual(parity.busy_us(row, False), 1100)
        self.assertEqual(parity.projected_p95([row], 4, 0, True), 0.5)

    def test_s3_vectors_uses_per_index_tiers(self):
        self.assertAlmostEqual(parity.s3(250_000, 5.17 * 1024), 5.87, places=2)
        self.assertAlmostEqual(
            parity.s3(10_000_001, 4096) - parity.s3(10_000_000, 4096),
            0.0004 * 4096 * 1e6 / 2**40,
        )

    def test_query_floor_and_marginal_discounts(self):
        self.assertEqual(parity.tpuf(1000), 1.28)
        self.assertAlmostEqual(parity.tpuf(150 * 10**9), 32 + 96 * 0.2 + 22 * 0.04)

    def test_budget_does_not_hide_cpu_or_idle_cache(self):
        # 1M x 3.6ms = 1 vCPU-hour, plus two reads each, plus 1 GiB monthly.
        self.assertAlmostEqual(parity.cost(2, 3600, 2**30, 1, 0.1, 0.01), 8.2)

    def test_missing_or_drifted_query_must_fail(self):
        sample = [{"query": "0", "hits_at_10": "9"}]
        with self.assertRaises(ValueError):
            parity.check_pairs(sample, [])
        with self.assertRaises(ValueError):
            parity.check_pairs(sample, [{"query": "0", "hits_at_10": "8"}])
