"""Contract tests for the duplication ratchet guards (scripts/dup_ratchet.py).

The aggregate ratchet must fail when duplication exceeds baseline + tolerance,
pass when comfortably under, and never silently pass on a missing baseline.
The per-clone gate must pass on the committed fingerprint baseline and fail as
soon as clones are absent from it (or the baseline is missing).
These run the real census (a few seconds each) — keep the count small.
"""

import json
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "dup_ratchet.py"
BASELINE = REPO / "docs" / "10-quality" / "DUP_RATCHET_BASELINE.json"
CLONE_BASELINE = REPO / "docs" / "10-quality" / "DUP_CLONE_BASELINE.json"


def run_mode(mode):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--mode", mode],
        capture_output=True,
        text=True,
        cwd=REPO,
    )


def run_check():
    return run_mode("check")


class DupRatchetContract(unittest.TestCase):
    def setUp(self):
        self.saved = BASELINE.read_text()

    def tearDown(self):
        BASELINE.write_text(self.saved)

    def _write_baseline(self, percentage):
        # Scale the line cap with the percentage: a "generous" baseline must be
        # generous on BOTH metrics, or the tree's real dup-line drift (e.g. a
        # PR merge-ref one line over the committed cap) fails a test that is
        # meant to be unfailable. Below 50% the cap is 0, which dup_ratchet.py
        # treats as absent (a falsy cap disables the line check), so the 0% test
        # exercises the percentage path alone. Do not "tighten" it to 1. Tests
        # that need a real line cap set it explicitly afterwards.
        doc = json.loads(self.saved)
        doc["percentage"] = percentage
        if "duplicated_lines" in doc:
            doc["duplicated_lines"] = 10**9 if percentage >= 50 else 0
        BASELINE.write_text(json.dumps(doc, indent=2) + "\n")

    def test_ratchet_fails_when_baseline_beats_reality(self):
        # A baseline of 0% makes any real duplication a regression.
        self._write_baseline(0.0)
        result = run_check()
        self.assertNotEqual(
            result.returncode, 0, "check must fail when current > baseline + tolerance"
        )
        self.assertIn("ratchet", result.stderr + result.stdout)

    def test_ratchet_passes_when_baseline_is_generous(self):
        # A 99% baseline cannot fail; the guard must pass (and stay fast).
        self._write_baseline(99.0)
        result = run_check()
        self.assertEqual(
            result.returncode, 0, f"check must pass under a generous baseline: {result.stderr}"
        )
        self.assertIn("OK", result.stdout)

    def test_ratchet_fails_on_absolute_lines_even_with_generous_pct(self):
        # The line metric must fire even when percentage is comfortably
        # under (the dilution case: a big clean import shrinks pct).
        self._write_baseline(99.0)
        doc = json.loads(BASELINE.read_text())
        doc["duplicated_lines"] = 1000
        BASELINE.write_text(json.dumps(doc, indent=2) + "\n")
        result = run_check()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("duplicated lines", result.stderr + result.stdout)

    def test_old_format_baseline_without_lines_key_passes(self):
        # Baselines predating the dual metric (no duplicated_lines) fall
        # back to percentage-only.
        self._write_baseline(99.0)
        doc = json.loads(BASELINE.read_text())
        doc.pop("duplicated_lines", None)
        BASELINE.write_text(json.dumps(doc, indent=2) + "\n")
        result = run_check()
        self.assertEqual(result.returncode, 0)

    def test_missing_baseline_fails_closed(self):
        BASELINE.unlink()
        result = run_check()
        self.assertNotEqual(result.returncode, 0, "missing baseline must fail, not pass")


class CloneGateContract(unittest.TestCase):
    """Per-clone gate: every exact clone's fingerprint must be in the committed baseline."""

    def setUp(self):
        self.saved = CLONE_BASELINE.read_text()

    def tearDown(self):
        CLONE_BASELINE.write_text(self.saved)

    def test_gate_passes_on_the_committed_baseline(self):
        result = run_mode("new-clones")
        self.assertEqual(
            result.returncode, 0, f"gate must pass on an unchanged tree: {result.stderr}"
        )
        self.assertIn("OK", result.stdout)

    def test_gate_fails_when_no_fingerprint_is_committed(self):
        # Against an empty baseline every clone is "new" — the state a PR is in
        # after adding a copy-paste. This is also the control for the test above:
        # it proves the gate can go red.
        CLONE_BASELINE.write_text(json.dumps({"version": 1, "fingerprints": {}}) + "\n")
        result = run_mode("new-clones")
        self.assertNotEqual(
            result.returncode, 0, "gate must fail when clones are absent from the baseline"
        )
        self.assertIn("dup-clone-baseline", result.stderr)

    def test_gate_fails_closed_on_a_missing_baseline(self):
        CLONE_BASELINE.unlink()
        result = run_mode("new-clones")
        self.assertNotEqual(result.returncode, 0, "missing baseline must fail, not pass")
        self.assertIn("dup-clone-baseline", result.stderr)


if __name__ == "__main__":
    unittest.main()
