#!/usr/bin/env python3
"""Duplication ratchet guards (redundancy pass 3 follow-up).

Two gates over one jscpd census. The census configuration lives in the
Makefile (`JSCPD_CENSUS` / `JSCPD_IGNORE`); this script only runs the targets
and turns their result into a pass/fail with a remedy.

Aggregate ratchet — compares the duplication percentage and the duplicated-line
count against a committed baseline. Fails when either rises above its
tolerance, so the numbers can only go down (or the baseline must be
deliberately refreshed with a justifying PR). Modeled on the v1-proto-usage
baseline guards.

Per-clone gate — every EXACT clone must be covered by a committed baseline that
maps each clone fingerprint to how many times it occurs: a clone is NEW when
its fingerprint is absent from the baseline or occurs more often than the
baseline records. A new copy-paste therefore fails even while the aggregate cap
still has headroom (in practice the line cap binds long before the percentage
moves). Exact clones only: the AST-`similar` pairs jscpd emits are not stable
between runs. Fingerprints depend on neither a file's name nor its line
numbers, so renames and line shifts are free. A new clone therefore means one
of three things: a new copy-paste (including one more copy of code that is
already duplicated); an existing clone edited in lock-step in all its copies;
or an existing clone split or re-merged by an edit inside its span or by
deleting one of its copies. Only the first is a problem to fix; the other two,
and a justified first, are settled by refreshing the baseline in the same PR.
A failing run prints the offending clones.

A refresh is ADDITIVE: it records the fingerprints of this tree and keeps every
fingerprint already committed, including ones whose clones are not in this tree
(work that lives on another branch, or clones this branch removed). A count is
never raised above what this tree has, so removing a copy keeps the gate tight.
Several branches refresh in parallel here, and a wholesale rewrite on one of
them would un-seed the others. `--prune` is the deliberate way to drop
fingerprints whose clones are gone.

Modes:
    --mode check                  aggregate gate: compare against the baseline (CI gate)
    --mode report                 print the current aggregate numbers
    --mode update-baseline        rewrite the aggregate baseline with current numbers
    --mode new-clones             per-clone gate: fail on any exact clone that is absent
                                  from the fingerprint baseline (CI gate)
    --mode update-clone-baseline  add this tree's fingerprints to the baseline, then re-run
                                  the gate (--prune also drops fingerprints whose clones are
                                  no longer in this tree)
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

# Clone counts can wobble by a handful on trivial diffs (comment moves,
# renames); require a real regression before failing. Percentage alone is
# dilution-prone (a big clean import shrinks it); dup-lines alone is
# growth-prone (a big clean feature grows it) — gate on BOTH.
TOLERANCE_PERCENTAGE_POINTS = 0.05
TOLERANCE_DUP_LINES = 150

REPORT = Path("target/jscpd-report/jscpd-report.json")
BASELINE = Path("docs/10-quality/DUP_RATCHET_BASELINE.json")
CLONE_BASELINE = Path("docs/10-quality/DUP_CLONE_BASELINE.json")
NEW_CLONES_REPORT = Path("target/jscpd-report/new-clones.json")
NEW_CLONE_VERDICT = "new clones not in the baseline"
LISTED_CLONES = 40

NEW_CLONE_REMEDY = (
    "Each line above is a clone that is new to the baseline: its fingerprint is not recorded "
    "there, or it occurs more often than the baseline records. That happens when "
    "(1) a new copy-paste was introduced, including one more copy of code that is already "
    "duplicated — reuse the existing code instead; (2) an existing "
    "clone was edited in lock-step in all its copies; or (3) an existing clone was split or "
    "re-merged by an edit inside its span, or by deleting one of its copies. For (2) and (3), "
    "and for a justified (1), refresh the fingerprint baseline with `make dup-clone-baseline` "
    "in the same PR and say which case it was; the refresh reports how many fingerprints it added."
)


def show_tail(result: subprocess.CompletedProcess) -> None:
    print(result.stdout[-2000:])
    print(result.stderr[-2000:])


def run_census() -> dict:
    # `make dup-report` owns the census flags (JSCPD_CENSUS / JSCPD_IGNORE in the
    # Makefile); reuse it rather than maintaining a second flag list.
    result = subprocess.run(["make", "-s", "dup-report"], capture_output=True, text=True)
    if result.returncode != 0:
        show_tail(result)
        sys.exit(f"make dup-report failed with exit code {result.returncode}")
    if not REPORT.exists():
        sys.exit(f"expected jscpd JSON at {REPORT} (check the dup-report target)")
    return json.loads(REPORT.read_text())["statistics"]["total"]


def committed_fingerprints() -> dict:
    """The fingerprints in the committed per-clone baseline; fails closed on any defect."""
    fix = f"run `make dup-clone-baseline`"
    if not CLONE_BASELINE.exists():
        sys.exit(f"missing per-clone baseline {CLONE_BASELINE}; {fix} first")
    try:
        document = json.loads(CLONE_BASELINE.read_text())
        fingerprints = document["fingerprints"] if isinstance(document, dict) else None
    except (OSError, ValueError):
        sys.exit(f"unreadable per-clone baseline {CLONE_BASELINE}; {fix}")
    if not isinstance(fingerprints, dict):
        sys.exit(f"per-clone baseline {CLONE_BASELINE} has no fingerprint map; {fix}")
    if not fingerprints:
        sys.exit(
            f"per-clone baseline {CLONE_BASELINE} holds no fingerprints, so every clone would "
            f"count as new; {fix}"
        )
    return fingerprints


def read_fingerprints() -> dict:
    """The fingerprints in the baseline file, or {} when it is missing or unreadable."""
    try:
        document = json.loads(CLONE_BASELINE.read_text())
    except (OSError, ValueError):
        return {}
    fingerprints = document.get("fingerprints") if isinstance(document, dict) else None
    return fingerprints if isinstance(fingerprints, dict) else {}


def write_fingerprints(fingerprints: dict) -> None:
    """Write the baseline in jscpd's own format (sorted keys, two-space indent)."""
    CLONE_BASELINE.write_text(
        json.dumps({"version": 1, "fingerprints": dict(sorted(fingerprints.items()))}, indent=2)
        + "\n"
    )


def report_new_clones(claimed: int) -> int:
    """Print the clones the scan marked as new (the report is written even when it fails).

    `claimed` is the count in jscpd's own error line; it is what is reported when
    the JSON report cannot be read, so the headline never contradicts jscpd.
    """
    try:
        duplicates = json.loads(NEW_CLONES_REPORT.read_text())["duplicates"]
    except (OSError, ValueError, KeyError, TypeError):
        print(f"  (locations unavailable: {NEW_CLONES_REPORT} was not written or is unreadable)")
        return claimed
    new = [dup for dup in duplicates if dup.get("isNew")]
    new.sort(key=lambda dup: (dup["firstFile"]["name"], dup["firstFile"]["start"]))
    for dup in new[:LISTED_CLONES]:
        first, second = dup["firstFile"], dup["secondFile"]
        print(
            f"  {first['name']}:{first['start']}-{first['end']}"
            f"  <->  {second['name']}:{second['start']}-{second['end']}  ({dup['lines']} lines)"
        )
    if len(new) > LISTED_CLONES:
        print(f"  ... and {len(new) - LISTED_CLONES} more; the full list is in {NEW_CLONES_REPORT}")
    return len(new)


def run_clone_gate(update: bool, prune: bool = False) -> int:
    target = "dup-exact-baseline" if update else "dup-exact-scan"
    try:
        original = CLONE_BASELINE.read_bytes() if update and CLONE_BASELINE.exists() else None
    except OSError:
        # A directory or otherwise unreadable baseline path: there are no bytes
        # to restore, so a failed refresh removes it instead.
        original = None
    before = read_fingerprints() if update else None
    committed = None if update else committed_fingerprints()

    def restore() -> None:
        # jscpd applies --update-baseline BEFORE it evaluates --fail-on-empty, so
        # a failed (or interrupted) refresh may already have rewritten (or
        # emptied) the file. Put the original bytes back, whatever they were.
        if original is None:
            CLONE_BASELINE.unlink(missing_ok=True)
        else:
            CLONE_BASELINE.write_bytes(original)

    try:
        result = subprocess.run(["make", "-s", target], capture_output=True, text=True)
    except BaseException:
        # Ctrl-C after jscpd rewrote the file must not leave the rewrite behind.
        if update:
            restore()
        raise
    show_tail(result)

    if result.returncode != 0:
        if update:
            restore()
            sys.exit(
                f"make {target} failed with exit code {result.returncode}; the committed "
                f"baseline {CLONE_BASELINE} was left unchanged"
            )
        if NEW_CLONE_VERDICT not in result.stdout + result.stderr:
            # jscpd exits 1 for a scan that could not run as well; do not dress
            # that up as a verdict about the code.
            sys.exit(
                f"the exact-clone scan itself failed (exit code {result.returncode}), which is "
                "not a new-clone verdict — see the output above"
            )
        verdict = re.search(r"found (\d+) new clones", result.stdout + result.stderr)
        count = report_new_clones(int(verdict.group(1)) if verdict else 0)
        print(
            f"duplication new-clone ratchet: {count} exact clone(s) are new to the baseline "
            f"{CLONE_BASELINE} ({len(committed)} committed fingerprints)."
        )
        sys.exit(NEW_CLONE_REMEDY)
    if update:
        # jscpd rewrote the file from this tree alone. Restore the fingerprints that
        # were committed but are not in this tree unless the caller asked to prune.
        scanned = read_fingerprints()
        if not scanned:
            restore()
            sys.exit(
                "the exact-clone scan produced no fingerprints, so the baseline was left as it "
                "was; see the output above"
            )
        added = sorted(set(scanned) - set(before))
        raised = sorted(k for k in scanned if k in before and scanned[k] > before[k])
        lowered = sorted(k for k in scanned if k in before and scanned[k] < before[k])
        vanished = sorted(set(before) - set(scanned))
        if vanished and not prune:
            write_fingerprints({**before, **scanned})
        kept = "dropped" if prune else "kept (pass --prune to drop them)"
        print(
            f"per-clone baseline updated: {len(added)} fingerprint(s) added, "
            f"{len(raised)} occurrence count(s) raised, {len(lowered)} lowered, "
            f"{len(vanished)} no longer in this tree {kept}; {len(read_fingerprints())} "
            f"fingerprints committed ({CLONE_BASELINE}). Every added fingerprint and every "
            "raised count is a clone this PR must justify. Re-checking the gate..."
        )
        return run_clone_gate(update=False)
    print(f"OK (every exact clone is covered by the {len(committed)} committed fingerprints)")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=[
            "check",
            "report",
            "update-baseline",
            "new-clones",
            "update-clone-baseline",
        ],
        required=True,
    )
    parser.add_argument(
        "--prune",
        action="store_true",
        help="with --mode update-clone-baseline: also drop fingerprints whose clones are no "
        "longer in this tree",
    )
    args = parser.parse_args()
    if args.prune and args.mode != "update-clone-baseline":
        parser.error("--prune applies only to --mode update-clone-baseline")

    if args.mode in ("new-clones", "update-clone-baseline"):
        sys.exit(
            run_clone_gate(
                update=args.mode == "update-clone-baseline", prune=args.mode == "update-clone-baseline" and args.prune
            )
        )

    total = run_census()
    pct = total["percentage"]
    summary = (
        f"duplication {pct:.3f}%  clones={total['clones']}  "
        f"dup-lines={total['duplicatedLines']}  sources={total['sources']}"
    )

    if args.mode == "update-baseline":
        BASELINE.parent.mkdir(parents=True, exist_ok=True)
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        BASELINE.write_text(
            json.dumps(
                {
                    "percentage": round(pct, 4),
                    "clones": total["clones"],
                    "duplicated_lines": total["duplicatedLines"],
                    "recorded_at_commit": sha,
                    "note": "Refresh with `make dup-ratchet-baseline` only alongside a "
                    "justification for the increase (see docs/10-quality/"
                    "DUPLICATION_CENSUS_2026_10_20.md for methodology).",
                },
                indent=2,
            )
            + "\n"
        )
        print(f"baseline updated: {summary} ({BASELINE})")
        return

    if not BASELINE.exists():
        sys.exit(f"missing baseline {BASELINE}; run `make dup-ratchet-baseline` first")

    baseline_doc = json.loads(BASELINE.read_text())
    baseline_pct = baseline_doc["percentage"]
    baseline_lines = baseline_doc.get("duplicated_lines")
    limit = baseline_pct + TOLERANCE_PERCENTAGE_POINTS
    line_limit = (baseline_lines + TOLERANCE_DUP_LINES) if baseline_lines else None
    print(
        f"baseline {baseline_pct:.3f}%  limit {limit:.3f}%  current {summary}"
        + (f"  (line limit {line_limit})" if line_limit else "")
    )

    def fail(metric, current, cap):
        sys.exit(
            f"duplication ratchet: {metric} {current} exceeds the baseline cap {cap}.\n"
            "Refactor the introduced duplication, or (if the increase is deliberate "
            "and justified) refresh the baseline via `make dup-ratchet-baseline` "
            "in the same PR."
        )

    if args.mode == "check":
        if pct > limit:
            fail("duplication percentage", f"{pct:.3f}%", f"{limit:.3f}%")
        if line_limit and total["duplicatedLines"] > line_limit:
            fail("duplicated lines", total["duplicatedLines"], line_limit)
    print("OK" if args.mode == "check" else "(report-only)")


if __name__ == "__main__":
    main()
