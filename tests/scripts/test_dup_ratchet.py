"""Contract tests for the duplication ratchet guards (scripts/dup_ratchet.py).

The aggregate ratchet must fail when duplication exceeds baseline + tolerance,
pass when comfortably under, and never silently pass on a missing baseline.
The per-clone gate must pass on the committed fingerprint baseline and fail as
soon as a clone is not covered by it — absent, or more frequent than recorded
(or the baseline is missing), and a refresh must be additive unless pruning
is asked for.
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


def run_mode(mode, *extra):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--mode", mode, *extra],
        capture_output=True,
        text=True,
        cwd=REPO,
    )


def run_check():
    return run_mode("check")


def run_make(target, *variables):
    return subprocess.run(
        ["make", "-s", target, *variables],
        capture_output=True,
        text=True,
        cwd=REPO,
    )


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

    def test_gate_names_the_clones_when_one_is_not_in_the_baseline(self):
        # A baseline holding one unrelated fingerprint exercises the gate itself, not
        # the pre-check: every real clone is absent from it, so the scan must go red
        # and name the offending clones. This is the control for the test above and
        # the gate's teeth: with `--fail-on-new-clones` removed from the Makefile
        # target, the scan exits 0 and this test fails.
        CLONE_BASELINE.write_text(
            json.dumps({"version": 1, "fingerprints": {"0000000000000000": 1}}, indent=2) + "\n"
        )
        result = run_mode("new-clones")
        self.assertNotEqual(
            result.returncode, 0, "gate must fail when a clone is not covered by the baseline"
        )
        self.assertIn("new clones not in the baseline", result.stdout + result.stderr)
        self.assertIn("<->", result.stdout, "a failing gate must name the offending clones")

    def test_gate_fails_closed_on_an_empty_baseline(self):
        # Nothing committed means everything would count as new: refuse before scanning.
        CLONE_BASELINE.write_text(json.dumps({"version": 1, "fingerprints": {}}) + "\n")
        result = run_mode("new-clones")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("dup-clone-baseline", result.stderr)

    def test_gate_fails_closed_on_a_missing_baseline(self):
        CLONE_BASELINE.unlink()
        result = run_mode("new-clones")
        self.assertNotEqual(result.returncode, 0, "missing baseline must fail, not pass")
        self.assertIn("dup-clone-baseline", result.stderr)

    def _plant_unrelated_fingerprint(self):
        # Stands for a clone that lives on another open branch: the baseline is
        # seeded with the PRs that were open when the gate was introduced.
        document = json.loads(CLONE_BASELINE.read_text())
        document["fingerprints"]["f" * 16] = 1
        CLONE_BASELINE.write_text(json.dumps(document, indent=2) + "\n")

    def test_refresh_keeps_fingerprints_that_are_not_in_this_tree(self):
        # A refresh on one branch must not un-seed another. Control for this
        # test: the prune variant below drops the same fingerprint.
        self._plant_unrelated_fingerprint()
        result = run_mode("update-clone-baseline")
        self.assertEqual(result.returncode, 0, f"refresh must succeed: {result.stderr}")
        kept = json.loads(CLONE_BASELINE.read_text())["fingerprints"]
        self.assertIn("f" * 16, kept, "a refresh dropped a fingerprint that is not in this tree")
        self.assertIn("kept", result.stdout)

    def test_gate_fails_closed_on_an_empty_scan(self):
        # --fail-on-empty: a scan that analyses nothing must not read as "no new clones".
        result = run_make("dup-exact-scan", "JSCPD_IGNORE=**/*")
        self.assertNotEqual(result.returncode, 0, "an empty scan must fail, not pass")
        self.assertEqual(CLONE_BASELINE.read_text(), self.saved)

    def test_refresh_leaves_the_baseline_unchanged_when_the_scan_is_empty(self):
        # jscpd applies --update-baseline BEFORE it evaluates --fail-on-empty: an
        # empty scan rewrites the file to an empty map and then exits non-zero.
        # The refresh must put the committed bytes back.
        result = run_make("dup-clone-baseline", "JSCPD_IGNORE=**/*")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("left unchanged", result.stderr + result.stdout)
        self.assertEqual(CLONE_BASELINE.read_text(), self.saved)

    def test_gate_counts_occurrences_not_only_membership(self):
        # The baseline maps each fingerprint to how many times it occurs. A clone
        # whose fingerprint IS recorded is still new when it occurs more often
        # than recorded: a further copy of already-duplicated code.
        document = json.loads(self.saved)
        counted = next(key for key, count in document["fingerprints"].items() if count >= 2)
        document["fingerprints"][counted] = 1
        CLONE_BASELINE.write_text(json.dumps(document, indent=2) + "\n")
        self.assertIn(counted, json.loads(CLONE_BASELINE.read_text())["fingerprints"])
        result = run_mode("new-clones")
        self.assertNotEqual(
            result.returncode, 0, "an under-recorded occurrence count must fail the gate"
        )
        self.assertIn("more often than the baseline records", result.stderr + result.stdout)

    def test_refresh_with_prune_drops_fingerprints_that_left_the_tree(self):
        self._plant_unrelated_fingerprint()
        committed = len(json.loads(CLONE_BASELINE.read_text())["fingerprints"])
        result = run_mode("update-clone-baseline", "--prune")
        self.assertEqual(result.returncode, 0, f"pruning refresh must succeed: {result.stderr}")
        kept = json.loads(CLONE_BASELINE.read_text())["fingerprints"]
        self.assertNotIn("f" * 16, kept, "--prune must drop fingerprints that are not in this tree")
        # The floor follows the committed map instead of a fixed count. A prune keeps
        # this tree's own fingerprints, and the committed map holds those plus the
        # seeds of clones that live on other open branches — a few dozen. A prune that
        # returns a small fraction of the committed map did not see the tree. (The
        # fixed 8,000 this replaced went red the moment a dedup round took the tree
        # below it: 7,979 exact fingerprints after round 6.)
        self.assertGreater(
            len(kept), committed * 0.75, "pruning must keep this tree's own fingerprints"
        )
        self.assertIn("dropped", result.stdout)


if __name__ == "__main__":
    unittest.main()
