#!/usr/bin/env python3
"""Ratchet the number of Partial TDs (ADR-105 D3 and its ruling R5, TD-SHAPE-1 S3).

A fix does not move a TD from Open to Partial: the fixed part is resolved and
the remainder is filed as its own Open TD. This guard makes the count of
Partial TDs a ceiling that only goes down.

WHAT IT COUNTS: per-file TDs under `docs/10-quality/td/` (not the archive, not
the legacy table) whose status, read from the first 30 lines, starts with
"Partial" or "Partially".

WHAT IT DOES NOT DO: it does not count "In progress" (starting work is
legitimate), and it cannot tell which TD rose. A count that stays level while
one TD closes and another becomes Partial passes; review owns that case.

A tracker TD that lists slices is not covered by R5. If one becomes Partial,
raise the ceiling in the same change with `--mode baseline` and name the TD in
the pull request.

Modes: `no-regression` (default) fails when the count is above the ceiling;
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
    r"(?:\|\s*Status\s*\||\*\*Status:\*\*|^:status:)\s*(?:\*\*)?\s*(Partial(?:ly)?)\b",
    re.I,
)
HEAD_LINES = 30


def is_partial(text: str) -> bool:
    return any(STATUS.search(line) for line in text.splitlines()[:HEAD_LINES])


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
        return 0, (
            f"Partial TD count fell to {count} (ceiling {ceiling}). Lower the ceiling in "
            "this change: python3 scripts/check_partial_td_ceiling.py --mode baseline"
        )
    return 0, f"Partial TD ceiling holds at {ceiling}"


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
        CEILING_FILE.write_text(
            json.dumps({"ceiling": len(found)}, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Partial TD ceiling written: {len(found)}")
        return 0
    code, message = check(len(found), read_ceiling())
    print(message, file=sys.stderr if code else sys.stdout)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
