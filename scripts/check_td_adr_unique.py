#!/usr/bin/env python3
"""Guard against duplicate TD and ADR identifiers across the repo.

Concurrent agent sessions repeatedly collided on TD/ADR *numbers* — two sessions
off an old base both pick the same "next" number, discovered only at merge (or
silently coexisting, e.g. two `ADR-031-*.adoc`). Sequential numbering in a shared
space has no atomic allocator, so this is a CI **backstop**: it fails the PR the
moment a duplicate id appears in the tree. Because a rebased PR re-runs CI, branch
B's `ADR-037` collides with develop's `ADR-037` on rebase and is caught *before*
merge.

What it checks (all hard errors):
  1. No two ADR files share a number — `docs/12-design/adr/ADR-<NNN>-<slug>.adoc`.
  2. No two TDs share an id — across BOTH the legacy `TECHNICAL_DEBT.adoc` table
     rows (`| TD-… |`) AND the per-file TDs (`docs/10-quality/td/TD-<id>-…`), so a
     new per-file TD can't reuse a legacy id. Non-numeric topic-scoped ids
     (`TD-CAT-1`, `TD-SC-2`) and variants (`TD-162a-2`) compare as full tokens.

  3. An ADR numbered above 105 has a `Gate` row in its header table whose value
     starts with a roadmap gate (G1 to G4) or with `frozen work` (filing rule 9;
     ADR-105 D3, ruled 2026-12-24). ADRs up to 105 were filed before the rule and
     are not read; a free number at or below 105, or a lettered variant of one,
     is not read either, and review refuses it. An `ADR-*.adoc` file that is not
     named `ADR-<NNN>-<slug>.adoc` is an error.

What it warns (does not fail — the README index drift is a tracked backlog):
  4. An ADR file not listed in the ADR README index.

Exit 0 = unique and every new ADR has its `Gate` row; 1 = a duplicate or a missing
or wrong `Gate` row (or, with --strict, any warning).

Filing convention: see `docs/12-design/HOW_TO_FILE_TD_AND_ADR.adoc`.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADR_DIR = ROOT / "docs" / "12-design" / "adr"
ADR_README = ADR_DIR / "README.adoc"
TD_TABLE = ROOT / "docs" / "10-quality" / "TECHNICAL_DEBT.adoc"
TD_DIR = ROOT / "docs" / "10-quality" / "td"

# ADR filename: ADR-<digits><optional letter>-<slug>.adoc  → capture the number.
ADR_FILE_RE = re.compile(r"^ADR-(\d+[a-z]?)-.+\.adoc$")
# A TD id token: TD- followed by an alnum/hyphen run (TD-167, TD-162a-2, TD-CAT-1).
TD_ID_RE = re.compile(r"\bTD-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*\b")
# A TD id at the START of an AsciiDoc table cell: `| TD-... |` (the id column).
TD_ROW_RE = re.compile(r"^\|\s*(TD-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)\b")


# The last ADR filed before filing rule 9 asked for a `Gate` row.
LAST_ADR_WITHOUT_GATE_ROW = 105
GATE_LABEL_RE = re.compile(r"^\|\s*\**Gate\**\s*(?:\||$)")
# The value starts with the gate: `G1 (correct and durable)` passes, `not G1`,
# `G1–G4` and `G1.5` do not.
GATE_VALUE_RE = re.compile(r"^[`*_]*(?:G[1-4](?![\w\u2013-])(?!\.\d)|frozen work\b)", re.I)


def adr_header(text: str) -> list[str]:
    """The lines of an ADR up to the end of its first table or its first section."""
    header: list[str] = []
    delimiters = 0
    for line in text.splitlines():
        if line.startswith("== "):
            break
        header.append(line)
        if line.strip().startswith("|==="):
            delimiters += 1
            if delimiters == 2:
                break
    return header


def adr_gate_row(text: str) -> str | None:
    """The value cell of the header table's `Gate` row, or None when there is no such row.

    Reads `| Gate | value` and the form with the value cell alone on the next line.
    """
    lines = [line.strip() for line in adr_header(text)]
    for index, line in enumerate(lines):
        if GATE_LABEL_RE.match(line) is None:
            continue
        cells = line.split("|")[2:]
        if not cells and index + 1 < len(lines) and lines[index + 1].startswith("|"):
            cells = lines[index + 1].split("|")[1:]
        return cells[0].strip() if cells else ""
    return None


def adr_gate_errors() -> list[str]:
    errors: list[str] = []
    if not ADR_DIR.is_dir():
        return errors
    for p in sorted(ADR_DIR.glob("ADR-*.adoc")):
        m = ADR_FILE_RE.match(p.name)
        if m is None:
            errors.append(
                f"{p.name} is not named `ADR-<NNN>-<slug>.adoc`, so neither its number nor "
                "its `Gate` row can be checked — rename it."
            )
            continue
        if int(re.match(r"\d+", m.group(1)).group(0)) <= LAST_ADR_WITHOUT_GATE_ROW:
            continue
        value = adr_gate_row(p.read_text(encoding="utf-8"))
        accepted = "write it in the header table as `| Gate | G1` (or G2, G3, G4: the roadmap gate it advances) or `| Gate | frozen work` (filing rule 9)"
        if value is None:
            errors.append(f"{p.name} has no `Gate` row in its header table — {accepted}.")
        elif not GATE_VALUE_RE.match(value):
            errors.append(
                f"{p.name}: the `Gate` row says {value!r}; the value must start with the gate — {accepted}."
            )
    return errors


def adr_numbers() -> dict[str, list[str]]:
    """Map ADR number -> list of filenames declaring it (>1 ⇒ collision)."""
    by_num: dict[str, list[str]] = defaultdict(list)
    if not ADR_DIR.is_dir():
        return by_num
    for p in sorted(ADR_DIR.glob("ADR-*.adoc")):
        m = ADR_FILE_RE.match(p.name)
        if m:
            by_num[m.group(1)].append(p.name)
    return by_num


def td_ids() -> dict[str, list[str]]:
    """Map TD id -> list of sources declaring it (legacy table rows + per-file)."""
    by_id: dict[str, list[str]] = defaultdict(list)
    # Legacy monolithic table: one declaration per id-column row.
    # A row that links to its own per-file entry (`td/TD-181-….adoc`) is a
    # migration POINTER, not a second declaration (HOW_TO_FILE_TD_AND_ADR: the
    # legacy table migrates to per-file in batches; the row stays as a pointer).
    if TD_TABLE.is_file():
        lines = TD_TABLE.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            m = TD_ROW_RE.match(line)
            if m:
                row_text = line + (lines[i + 1] if i + 1 < len(lines) else "")
                if re.search(rf"td/(?:archive/)?{re.escape(m.group(1))}-[^\s`\[\]]+\.adoc", row_text):
                    continue
                by_id[m.group(1)].append(f"{TD_TABLE.name} (table row)")
    # Per-file TDs: the id is read from the file's first `= TD-<id>: ...` heading
    # (NOT the filename — a slug uses hyphens too, so `TD-167-foo` is ambiguous;
    # in the heading the id is delimited by `:`/space, matching how the legacy
    # table row and ADR titles declare their id). Filename is cosmetic.
    # Scan both active `docs/10-quality/td/` and `docs/10-quality/td/archive/` so
    # archived per-file TD ids stay unique and reserved forever.
    td_dirs = [TD_DIR]
    archive_dir = TD_DIR / "archive"
    if archive_dir.is_dir():
        td_dirs.append(archive_dir)
    for d in td_dirs:
        if not d.is_dir():
            continue
        # `.md` per-file TDs exist too (TD-SSO-2/3, TD-SPECRAT-1/2); before 2026-11-19
        # they escaped the uniqueness check entirely.
        for p in sorted([*d.glob("TD-*.adoc"), *d.glob("TD-*.md")]):
            if p.name.lower() == "readme.adoc":
                continue
            lines = p.read_text(encoding="utf-8").splitlines()
            heading = next((line for line in lines if line.startswith("= ")), "")
            if p.suffix == ".md" and not heading:
                # Markdown TDs may use `# TD-<ID>: title`. A `#` heading WITHOUT the
                # `:` after the id (`# TD-SEAM-14 S0 Audit`) names its parent TD and
                # is a companion document, not a declaration.
                md = next((line for line in lines if line.startswith("# ")), "")
                if re.match(r"^#\s+TD-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*:", md):
                    heading = md
            label = p.relative_to(TD_DIR).as_posix()
            m = TD_ID_RE.search(heading)
            if m:
                by_id[m.group(0)].append(label)
            else:
                # A per-file TD with no `= TD-…:` heading can't be uniqueness-checked.
                by_id[f"<no-id-heading:{label}>"].append(label)
    return by_id


def archived_td_ids() -> dict[str, str]:
    """TD ids closed into an archive register (`TECHNICAL_DEBT_CLOSED_*.adoc`).

    Archived ids are history, not live declarations: a reference to one is
    valid, but a NEW entry must never reuse one (rule 4: never reuse a number).
    """
    out: dict[str, str] = {}
    for p in sorted(TD_TABLE.parent.glob("TECHNICAL_DEBT_CLOSED_*.adoc")):
        for line in p.read_text(encoding="utf-8").splitlines():
            m = TD_ROW_RE.match(line)
            if m:
                out.setdefault(m.group(1), p.name)
    return out


def indexed_adrs() -> set[str]:
    """ADR filenames linked from the ADR README index."""
    if not ADR_README.is_file():
        return set()
    text = ADR_README.read_text(encoding="utf-8")
    return set(re.findall(r"ADR-\d+[a-z]?-[A-Za-z0-9._-]+\.adoc", text))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--strict",
        action="store_true",
        help="treat warnings (unindexed ADRs) as failures too",
    )
    args = ap.parse_args()

    errors: list[str] = []
    warnings: list[str] = []

    for num, files in sorted(adr_numbers().items()):
        if len(files) > 1:
            errors.append(
                f"ADR number {num} is used by {len(files)} files: {', '.join(files)} "
                f"— renumber to the next free ADR (scan {ADR_DIR.relative_to(ROOT)}/)."
            )

    for tid, sources in sorted(td_ids().items()):
        if len(sources) > 1:
            errors.append(
                f"TD id {tid} is declared {len(sources)}×: {', '.join(sources)} "
                f"— a TD id must be unique across the legacy table and the per-file dir."
            )

    archived = archived_td_ids()
    for tid, sources in sorted(td_ids().items()):
        if tid in archived:
            errors.append(
                f"TD id {tid} ({', '.join(sources)}) reuses an id closed into {archived[tid]} "
                f"— pick a new id; archived ids are reserved forever."
            )

    # A heading id that swallowed the filename slug (`= TD-SC-5-multi-pod-…:`)
    # registers as a different id than the one everyone cites, so a second
    # `TD-SC-5` would never collide. Ten entries carried this until 2026-11-19,
    # hiding a real duplicate (TD-181). Ids are uppercase/digit segments
    # (`TD-162a-3`, `TD-SEAM-12-F5`); a lowercase-word segment is a slug.
    for tid, sources in sorted(td_ids().items()):
        if tid.startswith("<"):
            continue  # companion doc without an id heading (e.g. an audit appendix)
        if any(re.match(r"^[a-z][a-z_]", seg) for seg in tid.split("-")[1:]):
            errors.append(
                f"TD heading id {tid!r} in {', '.join(sources)} contains a filename slug — "
                f"write the heading as `= TD-<ID>: <title>`."
            )

    errors.extend(adr_gate_errors())

    indexed = indexed_adrs()
    if indexed:  # only warn when an index exists to compare against
        for p in sorted(ADR_DIR.glob("ADR-*.adoc")):
            if p.name not in indexed:
                warnings.append(f"ADR file not listed in the README index: {p.name}")

    for w in warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    for e in errors:
        print(f"ERROR: {e}", file=sys.stderr)

    n_adr = sum(len(v) for v in adr_numbers().values())
    n_td = len(td_ids())
    print(
        f"checked {n_adr} ADR files, {n_td} TD ids — "
        f"{len(errors)} error(s), {len(warnings)} warning(s)."
    )

    if errors or (args.strict and warnings):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
