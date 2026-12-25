#!/usr/bin/env python3
"""Tests for check_env_gate_exit_rules.py.

Run: python3 -m unittest discover -s tests/scripts -p test_check_env_gate_exit_rules.py
"""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "check_env_gate_exit_rules", ROOT / "scripts" / "check_env_gate_exit_rules.py"
)
guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guard)


def registry(*rows: str) -> str:
    head = "== Lifecycle tiers\n\n| `PROXIMADB_NOT_A_ROW` | x | OFF | nothing | `a.rs`\n\n"
    table = "== Catalog (n live gates)\n\n|===\n| Variable | Semantic | Default | Tier; Owner | Declared in\n\n"
    tail = "|===\n\n== Retired names\n\n| `PROXIMADB_RETIRED` | x | OFF | nothing | `a.rs`\n"
    return head + table + "".join(row + "\n" for row in rows) + tail


def row(name: str, tier_cell: str) -> str:
    return f"| `{name}` | does `a|b` things | OFF | {tier_cell} | `src/a.rs`"


def empty() -> dict[str, set[str]]:
    return {kind: set() for kind in guard.KINDS}


class Parsing(unittest.TestCase):
    def test_only_rows_of_the_catalog_section_are_read(self):
        rows = guard.catalog_rows(registry(row("PROXIMADB_A", "eval; TD-X-1")))
        self.assertEqual(rows, {"PROXIMADB_A": "eval; TD-X-1"})

    def test_a_row_with_too_few_cells_lacks_a_tier(self):
        rows = guard.catalog_rows(registry("| `PROXIMADB_SHORT` | x | OFF"))
        self.assertEqual(guard.lacking(rows)["no_tier"], {"PROXIMADB_SHORT"})


class Rule(unittest.TestCase):
    def lacking(self, tier_cell: str) -> dict[str, set[str]]:
        return guard.lacking({"PROXIMADB_A": tier_cell})

    def test_a_complete_opt_in_row_lacks_nothing(self):
        self.assertEqual(self.lacking("opt-in; TD-X-1; decide by G2"), empty())
        self.assertEqual(self.lacking("**opt-in**; ADR-097 P2; decide by G4"), empty())

    def test_an_opt_in_row_needs_an_owner_and_a_gate(self):
        found = self.lacking("opt-in; —")
        self.assertEqual(found["no_owner"], {"PROXIMADB_A"})
        self.assertEqual(found["no_decide_by"], {"PROXIMADB_A"})
        self.assertEqual(self.lacking("opt-in; TD-X-1")["no_owner"], set())
        self.assertEqual(self.lacking("opt-in; TD-X-1")["no_decide_by"], {"PROXIMADB_A"})

    def test_a_gate_outside_g1_to_g4_does_not_count(self):
        for cell in ("opt-in; TD-X-1; decide by G5", "opt-in; TD-X-1; decide by GA"):
            self.assertEqual(self.lacking(cell)["no_decide_by"], {"PROXIMADB_A"}, cell)

    def test_an_issue_number_or_a_phase_is_not_an_owner(self):
        for cell in ("opt-in; #52; decide by G1", "eval; Phase 6b"):
            self.assertEqual(self.lacking(cell)["no_owner"], {"PROXIMADB_A"}, cell)

    def test_an_eval_row_needs_an_owner_and_no_gate(self):
        self.assertEqual(self.lacking("eval; TD-X-1"), empty())
        self.assertEqual(self.lacking("eval; —")["no_owner"], {"PROXIMADB_A"})

    def test_the_other_tiers_need_neither(self):
        for tier in ("kill-switch", "config-mirror", "test-only"):
            self.assertEqual(self.lacking(f"{tier}; —"), empty(), tier)

    def test_a_cell_that_does_not_start_with_a_tier_lacks_one(self):
        for cell in ("TD-X-1", "default; TD-X-1", "default-ON kill switch; TD-X-1", ""):
            found = self.lacking(cell)
            self.assertEqual(found["no_tier"], {"PROXIMADB_A"}, cell)
            self.assertEqual(found["no_owner"] | found["no_decide_by"], set(), cell)


class Baseline(unittest.TestCase):
    def test_a_listed_row_passes_and_an_unlisted_one_fails(self):
        found = empty()
        found["no_owner"] = {"PROXIMADB_OLD", "PROXIMADB_NEW"}
        baseline = empty()
        baseline["no_owner"] = {"PROXIMADB_OLD"}
        problems = guard.check(found, baseline)
        self.assertEqual(len(problems), 1)
        self.assertIn("PROXIMADB_NEW", problems[0])

    def test_a_listed_name_that_now_complies_fails_until_removed(self):
        baseline = empty()
        baseline["no_decide_by"] = {"PROXIMADB_FIXED"}
        problems = guard.check(empty(), baseline)
        self.assertEqual(len(problems), 1)
        self.assertIn("remove the name", problems[0])

    def test_the_writer_refuses_to_add_a_name_and_accepts_a_shorter_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "baseline.json"
            first = empty()
            first["no_tier"] = {"PROXIMADB_A", "PROXIMADB_B"}
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(guard.write_baseline(first, path), 0)
            grown = empty()
            grown["no_tier"] = {"PROXIMADB_A", "PROXIMADB_B", "PROXIMADB_C"}
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(guard.write_baseline(grown, path), 1)
            self.assertEqual(json.loads(path.read_text())["no_tier"], ["PROXIMADB_A", "PROXIMADB_B"])
            shorter = empty()
            shorter["no_tier"] = {"PROXIMADB_A"}
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(guard.write_baseline(shorter, path), 0)
            self.assertEqual(json.loads(path.read_text())["no_tier"], ["PROXIMADB_A"])


class Repository(unittest.TestCase):
    def test_the_registry_on_this_tree_meets_its_baseline(self):
        rows = guard.catalog_rows(guard.REGISTRY.read_text(encoding="utf-8"))
        self.assertGreater(len(rows), 300)
        self.assertEqual(guard.check(guard.lacking(rows), guard.read_baseline()), [])


if __name__ == "__main__":
    unittest.main()
