#!/usr/bin/env python3
"""Tests for check_partial_td_ceiling.py.

Run: python3 -m unittest discover -s tests/scripts -p test_check_partial_td_ceiling.py
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "check_partial_td_ceiling", ROOT / "scripts" / "check_partial_td_ceiling.py"
)
guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guard)


class StatusParsing(unittest.TestCase):
    def test_the_three_status_spellings_are_read(self):
        self.assertTrue(guard.is_partial("= TD-X-1: t\n| Status | **Partial. PR-1 merged.**\n"))
        self.assertTrue(guard.is_partial("= TD-X-1: t\n:status: Partial\n"))
        self.assertTrue(guard.is_partial("= TD-X-1: t\n**Status:** Partially resolved\n"))

    def test_a_status_cell_on_the_next_line_and_decorated_values_are_read(self):
        self.assertTrue(guard.is_partial("= TD-X-1: t\n| Status\n| **Partial: #1 shipped**\n"))
        self.assertTrue(guard.is_partial("= TD-X-1: t\n| Status | *Partial*\n"))
        self.assertTrue(guard.is_partial("= TD-X-1: t\n| Status | \U0001F7E1 Partial\n"))
        self.assertTrue(guard.is_partial("= TD-X-1: t\n|Status|**Partial**\n"))

    def test_other_statuses_are_not_partial(self):
        for status in ("Open", "In progress — partial implementation", "Resolved", "Impartial"):
            self.assertFalse(guard.is_partial(f"= TD-X-1: t\n| Status | {status}\n"), status)

    def test_a_status_below_the_header_is_ignored(self):
        text = "= TD-X-1: t\n| Status | Open\n" + "filler\n" * 40 + "| Status | Partial\n"
        self.assertFalse(guard.is_partial(text))


class Ratchet(unittest.TestCase):
    def test_a_rise_fails_level_passes_and_a_fall_fails_until_the_ceiling_is_lowered(self):
        self.assertEqual(guard.check(3, 2)[0], 1)
        self.assertEqual(guard.check(2, 2)[0], 0)
        self.assertEqual(guard.check(1, 2)[0], 1)
        self.assertIn("below the ceiling", guard.check(1, 2)[1])
        self.assertIn("--mode baseline", guard.check(1, 2)[1])

    def test_one_more_partial_td_turns_the_count_red(self):
        with tempfile.TemporaryDirectory() as tmp:
            td_dir = Path(tmp)
            (td_dir / "TD-A-1-x.adoc").write_text("= TD-A-1: a\n| Status | Partial\n")
            (td_dir / "TD-B-1-x.adoc").write_text("= TD-B-1: b\n| Status | Open\n")
            ceiling = len(guard.partial_tds(td_dir))
            self.assertEqual(ceiling, 1)
            (td_dir / "TD-B-1-x.adoc").write_text("= TD-B-1: b\n| Status | **Partial.**\n")
            self.assertEqual(guard.check(len(guard.partial_tds(td_dir)), ceiling)[0], 1)

    def test_the_baseline_is_written_and_lowered_but_never_raised(self):
        with tempfile.TemporaryDirectory() as tmp:
            ceiling_file = Path(tmp) / "ceiling.json"
            self.assertEqual(guard.write_baseline(3, ceiling_file), 0)
            self.assertEqual(guard.read_ceiling(ceiling_file), 3)
            self.assertEqual(guard.write_baseline(4, ceiling_file), 1)
            self.assertEqual(guard.read_ceiling(ceiling_file), 3)
            self.assertEqual(guard.write_baseline(2, ceiling_file), 0)
            self.assertEqual(guard.read_ceiling(ceiling_file), 2)

    def test_the_tree_is_not_above_the_committed_ceiling(self):
        self.assertLessEqual(len(guard.partial_tds()), guard.read_ceiling())


if __name__ == "__main__":
    unittest.main()
