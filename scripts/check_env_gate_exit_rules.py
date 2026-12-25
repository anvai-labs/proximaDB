#!/usr/bin/env python3
"""CI guard: every row of the env-gate catalog says how the gate ends.

Reads the catalog table of docs/12-design/ENV_GATE_REGISTRY.adoc and applies the
exit rule the owner ruled on 2026-12-24 (ADR-105 section 3.2, TD-SHAPE-1 S12):

  * every row names one of the five lifecycle tiers first in its
    "Tier; Owner" cell;
  * an `opt-in` or `eval` row names an owning TD or ADR in that cell;
  * an `opt-in` row also says `decide by G1` (or G2, G3, G4): the roadmap gate
    at which the gate is made the default or removed.

An `eval` gate needs no gate name: it is deleted when its owning TD closes.

Rows that lacked a field when the rule landed are listed by name in
docs/12-design/ENV_GATE_EXIT_BASELINE.json. The guard fails when

  * a row lacks a field and is not listed (a new row must comply, and so must
    a listed row once its name is taken off the list);
  * a listed name no longer lacks the field or is no longer in the catalog
    (remove the name in the same change);
  * a line of the catalog table is not a row this guard can read, or a name
    has two rows.

The guard reads one tree. It cannot see a name added to the list by hand:
review refuses that, as it does a raised Partial-TD ceiling.

`--write-baseline` rewrites the list and refuses to add a name to an existing
one. `--report` prints the counts and names.

Exit 0 = clean; exit 1 = violations (listed).
"""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = ROOT / "docs/12-design/ENV_GATE_REGISTRY.adoc"
BASELINE = ROOT / "docs/12-design/ENV_GATE_EXIT_BASELINE.json"

KINDS = ("no_tier", "no_owner", "no_decide_by")
CATALOG_START = "== Catalog"
HEADER_ROW = "| Variable | "
VAR_RE = re.compile(r"PROXIMADB_[A-Z0-9_]+")
TIER_RE = re.compile(r"^\s*\**(eval|opt-in|kill-switch|config-mirror|test-only)(?![\w-])", re.I)
OWNER_RE = re.compile(r"\b(TD-[A-Z0-9]+|ADR-\d+)")
DECIDE_BY_RE = re.compile(r"\bdecide by G[1-4](?![\w\u2013-])")

MESSAGES = {
    "no_tier": "names no lifecycle tier (eval, opt-in, kill-switch, config-mirror, test-only) "
    "first in its Tier; Owner cell",
    "no_owner": "is opt-in or eval and names no owning TD or ADR",
    "no_decide_by": "is opt-in and does not say `decide by G1` (or G2, G3, G4)",
}


def catalog_rows(text: str) -> tuple[dict[str, str], list[str]]:
    """Map each catalog row's variable name to its "Tier; Owner" cell.

    Also returns the lines of the catalog table that are not a readable row,
    and the names that have two rows: either would hide a row from the rule.
    """
    rows: dict[str, str] = {}
    problems: list[str] = []
    in_catalog = False
    for number, line in enumerate(text.splitlines(), start=1):
        if line.startswith("== "):
            in_catalog = line.startswith(CATALOG_START)
            continue
        if not in_catalog or not line.startswith("|"):
            continue
        if line.startswith("|===") or line.startswith(HEADER_ROW):
            continue
        name = VAR_RE.search(line.split(" | ")[0]) if line.startswith("| `PROXIMADB_") else None
        if name is None:
            problems.append(
                f"registry line {number} is in the catalog table but does not start "
                "with \"| `PROXIMADB_\": the guard cannot read it as a row"
            )
            continue
        if name.group(0) in rows:
            problems.append(f"{name.group(0)} has two catalog rows (second at line {number})")
            continue
        cells = line[2:].split(" | ")
        # A row with fewer than four cells has no tier cell: it lacks a tier.
        rows[name.group(0)] = cells[3] if len(cells) >= 4 else ""
    return rows, problems


def lacking(rows: dict[str, str]) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {kind: set() for kind in KINDS}
    for name, cell in rows.items():
        tier = TIER_RE.match(cell)
        if tier is None:
            found["no_tier"].add(name)
            continue
        kind = tier.group(1).lower()
        if kind in ("opt-in", "eval") and not OWNER_RE.search(cell):
            found["no_owner"].add(name)
        if kind == "opt-in" and not DECIDE_BY_RE.search(cell):
            found["no_decide_by"].add(name)
    return found


def read_baseline(path: Path = BASELINE) -> dict[str, set[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {kind: set(data.get(kind, [])) for kind in KINDS}


def check(found: dict[str, set[str]], baseline: dict[str, set[str]]) -> list[str]:
    problems: list[str] = []
    for kind in KINDS:
        for name in sorted(found[kind] - baseline[kind]):
            problems.append(f"{name} {MESSAGES[kind]}")
        for name in sorted(baseline[kind] - found[kind]):
            problems.append(
                f"{name} is listed under {kind} in {BASELINE.name} but no longer lacks "
                "that field: remove the name from the list in this change"
            )
    return problems


def write_baseline(found: dict[str, set[str]], path: Path) -> int:
    """Write the list; refuse to add a name to an existing one."""
    if path.exists():
        old = read_baseline(path)
        added = {kind: sorted(found[kind] - old[kind]) for kind in KINDS}
        if any(added.values()):
            print("refusing to add names to the env-gate exit baseline:", file=sys.stderr)
            for kind in KINDS:
                for name in added[kind]:
                    print(f"  {kind}: {name}", file=sys.stderr)
            return 1
    data = {kind: sorted(found[kind]) for kind in KINDS}
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print("env-gate exit baseline written: " + counts(found))
    return 0


def counts(found: dict[str, set[str]]) -> str:
    return ", ".join(f"{kind} {len(found[kind])}" for kind in KINDS)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--report", action="store_true", help="print counts and names")
    action.add_argument("--write-baseline", action="store_true", help="rewrite the list")
    args = parser.parse_args()
    return run(args.report, args.write_baseline, REGISTRY, BASELINE)


def run(report: bool, write: bool, registry: Path, baseline: Path) -> int:
    rows, unreadable = catalog_rows(registry.read_text(encoding="utf-8"))
    if not rows:
        print(f"no catalog rows read from {registry}", file=sys.stderr)
        return 1
    found = lacking(rows)
    if report:
        for kind in KINDS:
            for name in sorted(found[kind]):
                print(f"{kind}: {name}")
        print(f"{len(rows)} catalog rows; {counts(found)}")
        return 0
    if write:
        return write_baseline(found, baseline)
    problems = unreadable + check(found, read_baseline(baseline))
    if problems:
        print(
            "Env-gate exit rule (docs/12-design/ENV_GATE_REGISTRY.adoc, 'How a gate ends'):",
            file=sys.stderr,
        )
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 1
    print(f"env-gate exit rule holds: {len(rows)} catalog rows; still to fill: {counts(found)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
