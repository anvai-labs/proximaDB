#!/usr/bin/env python3
"""Ratchet the number of Partial TDs (ADR-105 D3 and its ruling R5, TD-SHAPE-1 S3).

A fix does not move a TD from Open to Partial: the fixed part is resolved and
the remainder is filed as its own Open TD. This guard fails when the number of
Partial TDs differs from a committed ceiling.

WHAT IT COUNTS: per-file TDs under `docs/10-quality/td/` whose header (the
first 30 lines) gives a status that starts with "Partial" or "Partially", in
the `:status:` attribute, a `| Status |` table row (the value may be on the
next line) or a `**Status:**` label. A TD whose two status fields disagree is
counted if either says Partial.

WHAT IT DOES NOT DO:
* It does not read the archive, the four `.md` TDs or the legacy table in
  `TECHNICAL_DEBT.adoc`, which has Partial rows of its own.
* It does not count "In Progress" (owner, 2026-12-24: Partial only).
* It cannot tell which TD rose: a count that stays level while one TD closes
  and another becomes Partial passes.
* It cannot see a ceiling file edited by hand. `--mode baseline` refuses to
  raise the number, but a change to `PARTIAL_TD_CEILING.json` that raises it
  is for the reviewer to refuse; ADR-105 grants no exception.

A count below the ceiling fails too (owner, 2026-12-24): the change that
resolves a Partial TD lowers the ceiling with `--mode baseline`, so a later
rise cannot hide in the slack. Two changes that lower it to different numbers
conflict on the one line of the ceiling file. Two that write the SAME number
merge cleanly and leave the ceiling one too high: the guard then fails on the
merged tree, and the next change runs `--mode baseline` to correct it.

Modes: `no-regression` (default) fails when the count differs from the ceiling;
`baseline` writes the current count; `report` prints the files.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TD_DIR = ROOT / "docs" / "10-quality" / "td"
CEILING_FILE = ROOT / "docs" / "10-quality" / "PARTIAL_TD_CEILING.json"
STATUS = re.compile(
    r"^(?:\|\s*Status\s*\n?\s*\||\*\*Status:\*\*|:status:)"
    r"(?:[^\w|\n]|_)*(Partial(?:ly)?)\b",
    re.I | re.M,
)
HEAD_LINES = 30


def is_partial(text: str) -> bool:
    return bool(STATUS.search("\n".join(text.splitlines()[:HEAD_LINES])))


def partial_tds(td_dir: Path = TD_DIR) -> list[Path]:
    return [
        path
        for path in sorted(td_dir.glob("TD-*.adoc"))
        if is_partial(path.read_text(encoding="utf-8"))
    ]


def read_ceiling(ceiling_file: Path = CEILING_FILE) -> int:
    return int(json.loads(ceiling_file.read_text(encoding="utf-8"))["ceiling"])


def check(count: int, ceiling: int) -> tuple[int, str]:
    if count > ceiling:
        return 1, (
            f"Partial TD ceiling exceeded: {count} Partial TDs, ceiling {ceiling}.\n"
            "  A fix does not move a TD from Open to Partial (ADR-105 R5): resolve the\n"
            "  fixed part and file the remainder as its own Open TD.\n"
            "  Run with --mode report to list the Partial TDs."
        )
    if count < ceiling:
        return 1, (
            f"Partial TD count is {count}, below the ceiling of {ceiling}. Lower the ceiling "
            "in this change: python3 scripts/check_partial_td_ceiling.py --mode baseline"
        )
    return 0, f"Partial TD ceiling holds at {ceiling}"


def write_baseline(count: int, ceiling_file: Path) -> int:
    """Write the ceiling; refuse to raise an existing one."""
    if ceiling_file.exists() and count > read_ceiling(ceiling_file):
        print(
            f"refusing to raise the Partial TD ceiling from {read_ceiling(ceiling_file)} to "
            f"{count} (ADR-105 R5 grants no exception)",
            file=sys.stderr,
        )
        return 1
    ceiling_file.write_text(json.dumps({"ceiling": count}, indent=2) + "\n", encoding="utf-8")
    print(f"Partial TD ceiling written: {count}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--mode", choices=("no-regression", "baseline", "report"), default="no-regression"
    )
    args = parser.parse_args()
    found = partial_tds()
    if args.mode == "report":
        for path in found:
            print(path.relative_to(ROOT))
        print(f"{len(found)} Partial TDs")
        return 0
    if args.mode == "baseline":
        return write_baseline(len(found), CEILING_FILE)
    code, message = check(len(found), read_ceiling())
    print(message, file=sys.stderr if code else sys.stdout)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
