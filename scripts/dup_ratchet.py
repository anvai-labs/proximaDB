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

Per-clone gate — every EXACT clone's fingerprint must be present in a committed
fingerprint baseline, so a new copy-paste fails even while the aggregate cap
still has headroom (in practice the line cap binds long before the percentage
moves). Exact clones only: the AST-`similar` pairs jscpd emits are not stable
between runs. Fingerprints depend on neither a file's name nor its line
numbers, so renames and line shifts are free. Deleting duplicated code can make
jscpd report a re-merged fragment as new; that is the one case besides a
deliberate new clone where refreshing the baseline in the same PR is expected.

Modes:
    --mode check                  aggregate gate: compare against the baseline (CI gate)
    --mode report                 print the current aggregate numbers
    --mode update-baseline        rewrite the aggregate baseline with current numbers
    --mode new-clones             per-clone gate: fail on any exact clone that is absent
                                  from the fingerprint baseline (CI gate)
    --mode update-clone-baseline  rewrite the fingerprint baseline, then re-run the gate
"""

import argparse
import json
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

NEW_CLONE_REMEDY = (
    "Refactor the introduced duplication to reuse the existing code, or (if the new clone "
    "is deliberate and justified) refresh the fingerprint baseline with `make dup-clone-baseline` "
    "in the same PR. A PR that only removes duplication can still trip this gate: jscpd may "
    "report a remaining fragment as new once its partner is gone. Refreshing is the expected "
    "fix for that case too; the refresh prints how many fingerprints were added and removed."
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


def committed_fingerprints() -> int:
    """Number of fingerprints in the committed per-clone baseline; fails closed."""
    if not CLONE_BASELINE.exists():
        sys.exit(
            f"missing per-clone baseline {CLONE_BASELINE}; run `make dup-clone-baseline` first"
        )
    try:
        fingerprints = json.loads(CLONE_BASELINE.read_text())["fingerprints"]
        count = len(fingerprints)
    except (OSError, ValueError, KeyError, TypeError):
        sys.exit(f"unreadable per-clone baseline {CLONE_BASELINE}; run `make dup-clone-baseline`")
    if not count:
        sys.exit(
            f"per-clone baseline {CLONE_BASELINE} holds no fingerprints, so every clone would "
            "count as new; run `make dup-clone-baseline`"
        )
    return count


def run_clone_gate(update: bool) -> int:
    target = "dup-exact-baseline" if update else "dup-exact-scan"
    if not update:
        committed_fingerprints()
    result = subprocess.run(["make", "-s", target], capture_output=True, text=True)
    show_tail(result)
    if result.returncode != 0:
        if update:
            sys.exit(f"make {target} failed with exit code {result.returncode}")
        sys.exit("duplication new-clone ratchet failed: exact clones are absent from the "
                 f"baseline {CLONE_BASELINE} (see the jscpd error above).\n" + NEW_CLONE_REMEDY)
    if update:
        # `show_tail` printed jscpd's own "N fingerprints added, M removed" line: the
        # ADDED count is what this PR must justify.
        print(
            f"per-clone baseline updated: {committed_fingerprints()} exact-clone fingerprints "
            f"({CLONE_BASELINE}); re-checking the gate against it..."
        )
        return run_clone_gate(update=False)
    print(f"OK (no exact clone outside the {committed_fingerprints()} committed fingerprints)")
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
    args = parser.parse_args()

    if args.mode in ("new-clones", "update-clone-baseline"):
        sys.exit(run_clone_gate(update=args.mode == "update-clone-baseline"))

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
