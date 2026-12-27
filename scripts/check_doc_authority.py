#!/usr/bin/env python3
"""Block customer-facing docs from contradicting the support contract.

The authoritative support contract is docs/SUPPORTED_SURFACE.adoc. Per ADR-105
D9.3 and TD-SHAPE-1 S8, this guard derives its retired graph engines,
experimental engines/transports, removed storage engines, supported engine
count, and pgwire tier directly by parsing docs/SUPPORTED_SURFACE.adoc — never
by hardcoding prose or stale engine lists. When a support-contract row changes,
the guard updates automatically with no script edit, and fails closed if the
support contract is missing or malformed.

Rules derived from docs/SUPPORTED_SURFACE.adoc:

  1. Retired graph engines (Current Matrix rows with tier Retired, e.g.
     PULSAR/QUASAR) may appear ONLY in allow-listed retirement/migration docs.
  2. Engine-count claims contradicting the parsed Storage Engine Matrix are
     rejected with a dynamically generated tier summary.
  3a. Experimental engines (Storage Engine Matrix rows with tier Experimental)
      and experimental transports listed in "Experimental in the current
      release" (e.g. Arrow Flight) require the word "experimental" in the same
      file.
  3b. Removed storage engines (Storage Engine Matrix rows with tier Removed,
      e.g. SWIFT, VIPER, CEDAR, SEQUOIA, CHRONO):
      - Any in-scope file mentioning a removed engine must carry a removal
        caveat ("removed", "retired", "deleted", "no longer exists", or "not
        supported").
      - Describing a removed engine as "experimental", "beta", "supported",
        "available", or behind `--features experimental-engines` FAILS across
        inline prose (including wrapped multi-line sentences and emphasis
        variants `*SWIFT*`/`**SWIFT**`/`` `SWIFT` ``), table rows (adjacent or
        non-adjacent columns, Markdown or AsciiDoc), and bullets under a
        non-removal tier heading. Historical/removal prose in the engine's own
        clause ("SWIFT was removed", "the removed SWIFT engine") passes cleanly.
  4. While pgwire's tier in Query Surfaces is not Supported, customer-facing
     docs (and the support contract itself) may not claim multi-statement
     transactions as a supported capability or recommend pgwire for
     transactional batches.

Exit 0 = clean, 1 = violation(s) found, 2 = usage error.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from support_contract import (  # noqa: E402
    SupportContract,
    _split_pipe_row,
    build_asciidoc_table_row_map,
    parse_support_contract,
)

ROOT = SCRIPT_DIR.parent
SUPPORT_AUTHORITY = ROOT / "docs/SUPPORTED_SURFACE.adoc"

# Customer-facing narrative docs in scope. Excludes the authority doc itself plus
# internal/design trees (_internal, 12-design, 06-internals).
SCOPE_GLOBS = [
    "README.adoc",
    "SUPPORTED_SURFACE.md",
    "docs/README.md",
    "docs/00-product/*.adoc",
    "docs/05-concepts/*.adoc",
    "docs/05-concepts/*.md",
    "docs/02-guides/*.md",
    "docs/01-quick-start/*.md",
    "docs/01-quick-start/*.adoc",
    "docs/03-api-reference/*.adoc",
]

# Pages that state an engine's tier but sit outside the narrative scope above.
# Only the stated-tier rule (3c) reads them; the other rules keep their scope.
TIER_ONLY_GLOBS = [
    "docs/04-operations/*.adoc",
    "docs/04-operations/*.md",
    "docs/10-quality/benchmarks/*.adoc",
    "docs/10-quality/benchmarks/*.md",
    "docs/06-internals/**/*.adoc",
    "docs/06-internals/**/*.md",
]

# In-scope files permitted to mention retired graph engines (retirement/migration context).
RETIRED_ALLOW = {
    Path("README.adoc"),
    Path("SUPPORTED_SURFACE.md"),
    Path("docs/05-concepts/graph-engines.adoc"),
    Path("docs/01-quick-start/architecture-basics.md"),
}

COUNT_RE = re.compile(r"\b(?:six|6)\s+storage[\s-]?engines?", re.IGNORECASE)
SUPPORTED_COUNT_RE = re.compile(
    r"\b(?:four|4|six|6)\s+supported\s+storage[\s-]?engines?", re.IGNORECASE
)
EXPERIMENTAL_MARKER_RE = re.compile(r"\bexperimental\b", re.IGNORECASE)
REMOVAL_MARKER_RE = re.compile(
    r"\b(?:removed|retired|deleted|no\s+longer\s+exists|not\s+supported)\b",
    re.IGNORECASE,
)

EMPH = r"(?:[*_`]*)"
STATUS_BADGE = r"(?:[⚠🟡✅]\ufe0f?)"
REMOVAL_BADGE = r"(?:❌\ufe0f?)"
NON_REMOVAL_TIER_WORDS = r"(?:experimental|beta|supported|available|production[- ]ready|opt-in)"
TABLE_CELL_NON_REMOVAL_RE = re.compile(
    rf"^\s*{EMPH}\s*(?:{STATUS_BADGE}\s*)?{EMPH}{NON_REMOVAL_TIER_WORDS}\b",
    re.IGNORECASE,
)
DEDICATED_REMOVAL_CELL_RE = re.compile(
    rf"^\s*(?:[*_`]\s*|{REMOVAL_BADGE}\s*)*(?:removed|retired|deleted)\b",
    re.IGNORECASE,
)
HEADING_RE = re.compile(r"^(?:={1,5}|#{1,5})\s+(.+?)\s*$")
HEADING_NON_REMOVAL_RE = re.compile(
    r"\b(?:experimental|beta|supported|available)\b", re.IGNORECASE
)
HEADING_REMOVAL_RE = re.compile(
    r"\b(?:removed|retired|deleted|deprecated)\b", re.IGNORECASE
)
BULLET_LINE_RE = re.compile(r"^(?:[*]{1,5}|[+-]|\.{1,5}|\d+\.)\s+")

# Split sentences/clauses on sentence boundaries and contrasting/subordinating
# conjunctions only — never on list commas ("Experimental: RAPTOR, SWIFT.").
CLAUSE_SPLIT_RE = re.compile(
    r"[.;\n]|,?\s+\b(?:while|whereas|but|unlike|although|though|because|since|when)\b",
    re.IGNORECASE,
)

PGWIRE_TRANSACTION_CLAIMS = {
    "multi-statement transaction support": re.compile(
        r"supports\s+multi-statement\s+transactions", re.IGNORECASE
    ),
    "pgwire-only transaction support": re.compile(
        r"multi-statement\s+transactions\s*\(BEGIN/COMMIT\)\s+remain\s+pgwire-only",
        re.IGNORECASE,
    ),
    "transactional batch recommendation": re.compile(
        r"use\s+pgwire\s+for\s+transactional\s+batches", re.IGNORECASE
    ),
    "README transaction capability": re.compile(
        r"Postgres\s+wire\s+protocol\s*\|\s*Supported\s*\|[^\n]*\btransactions\b",
        re.IGNORECASE,
    ),
}


@dataclass(frozen=True)
class DerivedRules:
    contract: SupportContract
    retired_re: re.Pattern[str] | None
    experimental_terms: dict[str, re.Pattern[str]]
    removed_engines: dict[str, re.Pattern[str]]
    tiered_engines: dict[str, str]
    supported_count: int
    has_removed_engines: bool
    pgwire_not_supported: bool
    pgwire_tier_display: str
    engine_summary: str


STATED_TIER_WORDS = {
    "supported": "supported",
    "production-ready": "supported",
    "production ready": "supported",
    "beta": "beta",
    "experimental": "experimental",
}
_TIER_ALT = r"(Supported|supported|[Pp]roduction[- ][Rr]eady|Beta|BETA|beta|Experimental|experimental)"
# Words that turn a statement into history. Before the statement they count only
# inside the same comma-separated part ("HELIX was demoted, NOVA is Beta" still
# states NOVA's tier); after it, "Beta until ..." and "Beta -> Experimental" do.
HISTORY_BEFORE_RE = re.compile(
    r"\b(?:demoted|formerly|previously|was|were|used to|no longer|shipped|released)\b",
    re.IGNORECASE,
)
HISTORY_AFTER_RE = re.compile(r"^\s*(?:until\b|before\b|then\b|→|->|=>)", re.IGNORECASE)
# The tier word must end the statement: "SST (experimental PQ region ...)" and
# "SST beta features" say something about a feature, not the engine's tier.
_TIER_END = (
    r"(?=\s*(?:[();,|.\"\]<:]|$|(?:[a-z-]+\s+){0,3}engine\b|tier\b|storage\b|and\b|—|–|-\s))"
)


def _stated_tier_patterns(eng: str) -> list[re.Pattern[str]]:
    name = (
        rf"(?<![A-Za-z0-9_-]){EMPH}(?i:{re.escape(eng)}){EMPH}"
        rf"(?:\s+(?:storage\s+)?(?:engine|collection))?{EMPH}"
    )
    badge = rf"(?:{STATUS_BADGE}\s*)?"
    return [
        # "NOVA (Beta)", "NOVA - Beta", "NOVA: Beta", "NOVA Beta;", "| NOVA | Beta"
        re.compile(rf"{name}\s*(?:\(|-|—|–|:|\|)?\s*{badge}{EMPH}{_TIER_ALT}{EMPH}{_TIER_END}"),
        # "(HELIX, Experimental)"
        re.compile(rf"\(\s*{name}\s*,\s*{badge}{EMPH}{_TIER_ALT}{EMPH}\s*\)"),
        # "NOVA is Beta", "NOVA is now a Beta engine", "NOVA and HELIX are Experimental"
        re.compile(
            rf"{name}(?:\s*(?:,|and|&)\s*{EMPH}[A-Z][A-Z0-9]+{EMPH})*\s+(?:is|are|remains?)\s+"
            rf"(?:now\s+|currently\s+|still\s+|in\s+)?(?:an?\s+|the\s+)?"
            rf"{badge}{EMPH}{_TIER_ALT}(?![A-Za-z-])"
        ),
    ]


def _find_stated_tier_mismatches(
    lines: list[str], eng: str, tier: str
) -> list[tuple[int, str]]:
    """Lines where a page states a tier for `eng` other than the contract's `tier`.

    Every line is read, diagram and code blocks included: a diagram label states
    a tier as plainly as a sentence does.
    """
    patterns = _stated_tier_patterns(eng)
    out: list[tuple[int, str]] = []
    cell_only = re.compile(
        rf"^\|\s*{EMPH}(?i:{re.escape(eng)}){EMPH}(?:\s+(?:engine|collection))?{EMPH}\s*$"
    )
    tier_cell = re.compile(rf"^\|\s*(?:{STATUS_BADGE}\s*)?{EMPH}{_TIER_ALT}(?![A-Za-z-])")
    for i, line in enumerate(lines):
        st = line.strip()
        stated: str | None = None
        # AsciiDoc row written one cell per line: "| NOVA" then "| Beta".
        if cell_only.match(st) and i + 1 < len(lines):
            m = tier_cell.match(lines[i + 1].strip())
            if m:
                stated = m.group(1)
        if stated is None:
            for clause in CLAUSE_SPLIT_RE.split(line):
                for rx in patterns:
                    m = rx.search(clause)
                    if not m:
                        continue
                    lead = clause[: m.start()].rsplit(",", 1)[-1][-40:]
                    if HISTORY_BEFORE_RE.search(lead) or HISTORY_BEFORE_RE.search(m.group(0)):
                        continue
                    if HISTORY_AFTER_RE.match(clause[m.end() :].lstrip(")* _`")):
                        continue
                    # Lowercase "supported" is the verb ("is supported by ...",
                    # "are supported.") unless a tier noun follows.
                    if m.group(1) == "supported" and not re.match(
                        r"\s*(?:engine|tier|storage)\b", clause[m.end() :]
                    ):
                        continue
                    stated = m.group(1)
                    break
                if stated:
                    break
        if stated is None:
            continue
        got = STATED_TIER_WORDS[stated.lower()]
        if got != tier:
            out.append((i + 1, stated))
    return out


def build_rules(contract: SupportContract) -> DerivedRules:
    """Derive all authority-guard rules from the parsed SupportContract."""
    retired = contract.retired_graph_engines()
    retired_re = (
        re.compile(r"\b(?:" + "|".join(re.escape(e) for e in retired) + r")\b")
        if retired
        else None
    )

    exp_terms: dict[str, re.Pattern[str]] = {}
    for eng in contract.experimental_storage_engines():
        exp_terms[eng] = re.compile(rf"\b{re.escape(eng)}\b")
    if contract.is_arrow_flight_experimental():
        exp_terms["Arrow Flight"] = re.compile(r"\bArrow\s+Flight\b")

    removed_engines = {
        eng: re.compile(rf"\b{re.escape(eng)}\b")
        for eng in contract.removed_storage_engines()
    }

    return DerivedRules(
        contract=contract,
        retired_re=retired_re,
        experimental_terms=exp_terms,
        removed_engines=removed_engines,
        tiered_engines={
            e.canonical_name: e.normalized_tier
            for e in contract.engines
            if e.normalized_tier in ("supported", "beta", "experimental")
        },
        supported_count=len(contract.supported_storage_engines()),
        has_removed_engines=bool(removed_engines),
        pgwire_not_supported=contract.pgwire_tier() != "supported",
        pgwire_tier_display=contract.pgwire_tier_display(),
        engine_summary=contract.format_engine_tier_summary(),
    )


def scope_files(root: Path = ROOT) -> list[Path]:
    seen: set[Path] = set()
    out: list[Path] = []
    for pat in SCOPE_GLOBS:
        for p in sorted(root.glob(pat)):
            if p.is_file() and p not in seen:
                seen.add(p)
                out.append(p)
    return out


def rel(p: Path, root: Path = ROOT) -> str:
    try:
        return str(p.relative_to(root))
    except ValueError:
        return str(p)


def _clauses_containing(text: str, eng: str) -> list[str]:
    rx = re.compile(rf"\b{re.escape(eng)}\b")
    return [c.strip() for c in CLAUSE_SPLIT_RE.split(text) if c.strip() and rx.search(c)]


def _is_clause_marked_removed(clause: str, eng: str) -> bool:
    """Return True if a single clause containing `eng` explicitly marks `eng` removed."""
    e = re.escape(eng)
    # Engine identifiers in multi-engine lists are matched case-sensitively so
    # lowercase pronouns/nouns ("they", "others") never act as list items.
    eng_tok = r"(?-i:[A-Z][A-Z0-9_-]*)"
    mid_item = rf"(?:,\s*|\s*/\s*|\s*&\s*){EMPH}{eng_tok}{EMPH}"
    final_item = rf"(?:,\s*and\s+|\s+and\s+|,\s*|\s*/\s*|\s*&\s*){EMPH}{eng_tok}{EMPH}"
    tail_list = rf"(?:{mid_item})*{final_item}"
    patterns = (
        # "the removed SWIFT engine", "removed *SWIFT*", "retired `VIPER`"
        # Disallow coordinating/subordinating conjunctions inside the 0-2 word gap so
        # "VIPER was removed and/because [the] SWIFT engine is experimental" never bridges.
        rf"\b(?:removed|retired|deleted|former)\b"
        rf"(?:\s+(?!and\b|or\b|nor\b|so\b|yet\b|now\b|because\b|since\b|when\b"
        rf"|experimental\b|beta\b|supported\b|available\b|opt-in\b)\w+){{0,2}}\s+{EMPH}{e}\b",
        # "SWIFT was removed", "The SWIFT engine was removed" (singular verb -> no list items)
        rf"\b{e}{EMPH}(?:\s+(?:storage\s+|vector\s+|graph\s+)?engines?)?\s+"
        rf"(?:was|is|has\s+been)\s+{EMPH}(?:removed|retired|deleted)\b",
        # "VIPER, SWIFT, and CEDAR were removed" (plural verb -> single coordinate list;
        # `, and` is only allowed before the final item, never before a second clause).
        rf"\b{e}{EMPH}(?:\s+(?:storage\s+|vector\s+|graph\s+)?engines?)?"
        rf"{tail_list}\s+"
        rf"(?:were|are|have\s+been)\s+{EMPH}(?:removed|retired|deleted)\b",
        # "VIPER and SWIFT were removed" when engine is at the end of a plural list
        rf"(?:{eng_tok}{EMPH}(?:,\s*|\s*/\s*|\s*&\s*))*?"
        rf"{eng_tok}{EMPH}(?:,\s*and\s+|\s+and\s+|,\s*|\s*/\s*|\s*&\s*){EMPH}{e}{EMPH}\s+"
        rf"(?:were|are|have\s+been)\s+{EMPH}(?:removed|retired|deleted)\b",
        # "VIPER, SWIFT and RAPTOR removed" / "SWIFT removed"
        rf"\b{e}{EMPH}(?:{tail_list})?\s+{EMPH}(?:removed|retired|deleted)\b",
        # "SWIFT (removed ...)" or "**SWIFT** - ❌ Removed" or "**SWIFT**: Removed"
        rf"\b{e}{EMPH}\s*(?:\(\s*|\s+[-–—]\s+|:\s*|\|\s*)(?:{REMOVAL_BADGE}\s*)?{EMPH}(?:removed|retired|deleted)\b",
    )
    return any(re.search(pat, clause, re.IGNORECASE) for pat in patterns)


def _clause_misclassifies_removed_engine(clause: str, eng: str) -> bool:
    """Return True if a single clause presents removed engine `eng` as live/experimental."""
    if _is_clause_marked_removed(clause, eng):
        return False

    e = re.escape(eng)
    list_item = (
        rf"(?:,\s*(?:and\s+)?|\s+and\s+|\s*/\s*|\s*&\s*)"
        rf"{EMPH}[A-Z][A-Z0-9_-]*{EMPH}(?:\s+(?:storage\s+|vector\s+|graph\s+)?engines?)?"
    )
    inline_patterns = (
        # "SWIFT is experimental", "The SWIFT engine is experimental",
        # "RAPTOR, SWIFT, and HELIX are experimental", "`SWIFT` is available"
        rf"\b{e}{EMPH}(?:\s+(?:storage\s+|vector\s+|graph\s+)?engines?)?"
        rf"(?:{list_item})*"
        rf"\s+(?:is|are|remains?|stays?)\s+(?:still\s+|currently\s+)?(?:an?\s+)?{EMPH}{NON_REMOVAL_TIER_WORDS}\b",
        # "SWIFT (experimental)", "**SWIFT** - Experimental", "**SWIFT**: *Experimental*",
        # "**SWIFT** - *⚠️ Experimental*", "| **SWIFT** | Experimental |"
        rf"\b{e}{EMPH}\s*(?:\(\s*|\s+[-–—]\s+|:\s*|\|\s*){EMPH}(?:{STATUS_BADGE}\s*)?{EMPH}{NON_REMOVAL_TIER_WORDS}\b",
        # Prefix adjective: "experimental SWIFT", "experimental *SWIFT* engine"
        rf"\b{EMPH}{NON_REMOVAL_TIER_WORDS}{EMPH}\s+(?:storage\s+|vector\s+|graph\s+)?(?:engines?\s+)?{EMPH}{e}\b",
        # List after prefix: "Experimental engines include RAPTOR, NOVA, and SWIFT"
        rf"\b{NON_REMOVAL_TIER_WORDS}\s+(?:storage\s+|vector\s+|graph\s+)?engines?\b[^.\n;]*\b{e}\b",
        # Label prefix: "Experimental: RAPTOR, SWIFT" / "Experimental: **RAPTOR**, **SWIFT**"
        rf"\b{NON_REMOVAL_TIER_WORDS}\s*:\s*[^.\n;]*\b{e}\b",
        # Feature-gating claim for a removed engine
        rf"\b{e}\b[^.\n;]*\bexperimental-engines\b",
    )
    return any(re.search(pat, clause, re.IGNORECASE) for pat in inline_patterns)


def _parse_logical_row_cells(row_lines: list[str]) -> list[str]:
    """Parse pipe-delimited cells across a multi-line logical table row."""
    cells: list[str] = []
    for raw in row_lines:
        st = raw.strip()
        if not st or st.startswith("//"):
            continue
        if st.startswith("|"):
            cells.extend(_split_pipe_row(raw))
        elif cells:
            cells[-1] = f"{cells[-1]} {st}".strip()
    return cells


def _cells_misclassify_engine(
    cells: list[str], eng: str, under_non_removal_heading: bool = False
) -> bool:
    """Evaluate a parsed list of table cells for a removed engine `eng`."""
    rx = re.compile(rf"\b{re.escape(eng)}\b")
    # Check explicit per-clause misclassifications FIRST so a row mixing a
    # removal clause and a live misclassification clause (e.g. "SWIFT was removed
    # in v1; SWIFT is experimental in v2") is never masked.
    for cell in cells:
        if rx.search(cell) and any(
            _clause_misclassifies_removed_engine(cl, eng)
            for cl in _clauses_containing(cell, eng)
        ):
            return True
    # If any dedicated cell in this row states Removed/Retired/Deleted, or the
    # engine's own clause marks it removed, the row describes removal.
    if any(DEDICATED_REMOVAL_CELL_RE.match(cell) for cell in cells):
        return False
    for cell in cells:
        if rx.search(cell) and any(
            _is_clause_marked_removed(cl, eng) for cl in _clauses_containing(cell, eng)
        ):
            return False
    if under_non_removal_heading:
        return True
    return any(
        not rx.search(cell) and TABLE_CELL_NON_REMOVAL_RE.match(cell)
        for cell in cells
    )


def _line_misclassifies_in_table(
    lines: list[str],
    line_idx_0: int,
    eng: str,
    table_row_map: dict[int, tuple[int, int]],
    under_non_removal_heading: bool = False,
) -> bool:
    """Check Markdown/AsciiDoc table rows (adjacent, non-adjacent, and wrapped cells)."""
    # 1. Inside a fenced AsciiDoc |=== ... |=== table: use the logical row span,
    #    covering both tier-before-engine and wrapped multi-line cell continuations.
    if line_idx_0 in table_row_map:
        r_lo, r_hi = table_row_map[line_idx_0]
        cells = _parse_logical_row_cells(lines[r_lo : r_hi + 1])
        return _cells_misclassify_engine(
            cells, eng, under_non_removal_heading=under_non_removal_heading
        )

    line = lines[line_idx_0]
    stripped = line.strip()
    if not stripped.startswith("|"):
        return False

    # 2. Single-line multi-column pipe row (e.g. Markdown table).
    cells = _split_pipe_row(line)
    if len(cells) >= 2:
        return _cells_misclassify_engine(
            cells, eng, under_non_removal_heading=under_non_removal_heading
        )

    # 3. Unfenced AsciiDoc multi-line row snippet (walk both backward and forward
    #    to the surrounding blank lines / fences, keeping wrapped cell continuations).
    lo = line_idx_0
    while lo > 0:
        prev = lines[lo - 1].strip()
        if not prev or prev == "|===" or HEADING_RE.match(prev):
            break
        lo -= 1
    hi = line_idx_0
    while hi + 1 < len(lines):
        nxt = lines[hi + 1].strip()
        if not nxt or nxt == "|===" or HEADING_RE.match(nxt):
            break
        hi += 1
    cells = _parse_logical_row_cells(lines[lo : hi + 1])
    return _cells_misclassify_engine(
        cells, eng, under_non_removal_heading=under_non_removal_heading
    )


def _is_block_boundary(line: str) -> bool:
    st = line.strip()
    if not st:
        return True
    if st in ("|===", "----", "====", "```") or st.startswith("```") or st.startswith("//"):
        return True
    if st.startswith("|") or HEADING_RE.match(st) or BULLET_LINE_RE.match(st):
        return True
    return False


def _find_removed_engine_misclassifications(
    lines: list[str], eng: str
) -> list[int]:
    """Return sorted 1-based line numbers where removed engine `eng` is misclassified."""
    rx = re.compile(rf"\b{re.escape(eng)}\b")
    bad_lines: set[int] = set()
    table_row_map = build_asciidoc_table_row_map(lines)

    # Track active section heading to catch bullets/tables under non-removal tier
    # headings, while skipping fenced code/literal blocks so `# comments` inside
    # code blocks never corrupt heading state.
    active_heading_is_non_removal = False
    in_fence = False
    fence_delim: str | None = None
    n = len(lines)
    i = 0
    while i < n:
        stripped = lines[i].strip()
        if in_fence:
            if (fence_delim == "```" and stripped.startswith("```")) or (
                fence_delim in ("----", "....") and stripped == fence_delim
            ):
                in_fence = False
                fence_delim = None
            i += 1
            continue
        if stripped.startswith("```"):
            in_fence = True
            fence_delim = "```"
            i += 1
            continue
        if stripped in ("----", "...."):
            in_fence = True
            fence_delim = stripped
            i += 1
            continue
        if stripped.startswith("//"):
            i += 1
            continue
        hm = HEADING_RE.match(stripped)
        if hm:
            title = hm.group(1)
            active_heading_is_non_removal = bool(
                HEADING_NON_REMOVAL_RE.search(title)
                and not HEADING_REMOVAL_RE.search(title)
            )
            if rx.search(stripped):
                for clause in _clauses_containing(stripped, eng):
                    if _clause_misclassifies_removed_engine(clause, eng):
                        bad_lines.add(i + 1)
                        break
            i += 1
            continue

        # Table lines (fenced AsciiDoc |=== rows including continuations, or Markdown rows).
        if i in table_row_map or (stripped.startswith("|") and stripped != "|==="):
            if rx.search(lines[i]):
                if _line_misclassifies_in_table(
                    lines,
                    i,
                    eng,
                    table_row_map,
                    under_non_removal_heading=active_heading_is_non_removal,
                ):
                    bad_lines.add(i + 1)
            i += 1
            continue

        # Bullet item (plus any wrapped continuation lines belonging to that bullet).
        if BULLET_LINE_RE.match(stripped):
            start = i
            j = i + 1
            while j < n and not _is_block_boundary(lines[j]):
                j += 1
            bullet_text = " ".join(ln.strip() for ln in lines[start:j])
            if rx.search(bullet_text):
                first_hit = next(
                    (k + 1 for k in range(start, j) if rx.search(lines[k])),
                    start + 1,
                )
                clauses = _clauses_containing(bullet_text, eng)
                if any(_clause_misclassifies_removed_engine(c, eng) for c in clauses):
                    bad_lines.add(first_hit)
                elif active_heading_is_non_removal and not any(
                    _is_clause_marked_removed(c, eng) for c in clauses
                ):
                    bad_lines.add(first_hit)
            i = j
            continue

        # Block delimiters / blank lines.
        if _is_block_boundary(lines[i]):
            i += 1
            continue

        # Contiguous prose paragraph (handles wrapped multi-line sentences).
        start = i
        j = i + 1
        while j < n and not _is_block_boundary(lines[j]):
            j += 1
        para_text = " ".join(ln.strip() for ln in lines[start:j])
        if rx.search(para_text):
            first_hit = next(
                (k + 1 for k in range(start, j) if rx.search(lines[k])),
                start + 1,
            )
            for clause in _clauses_containing(para_text, eng):
                if _clause_misclassifies_removed_engine(clause, eng):
                    bad_lines.add(first_hit)
                    break
        i = j

    return sorted(bad_lines)


def check_stated_tiers(p: Path, rules: DerivedRules, root: Path = ROOT) -> list[str]:
    """Rule 3c: a page that states a tier for an engine states the contract's tier."""
    try:
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return [f"{rel(p, root)}: could not read: {exc}"]
    return stated_tier_violations(rel(p, root), lines, rules)


def stated_tier_violations(rel_p: str, lines: list[str], rules: DerivedRules) -> list[str]:
    violations: list[str] = []
    for eng, tier in rules.tiered_engines.items():
        for line_no, stated in _find_stated_tier_mismatches(lines, eng, tier):
            violations.append(
                f"{rel_p}:{line_no}: states '{eng}' as '{stated}', but "
                f"docs/SUPPORTED_SURFACE.adoc says {tier.capitalize()} — "
                f"state the contract's tier or drop the tier"
            )
    return violations


def tier_only_files(root: Path = ROOT) -> list[Path]:
    in_scope = set(scope_files(root))
    seen: set[Path] = set()
    out: list[Path] = []
    for pat in TIER_ONLY_GLOBS:
        for p in sorted(root.glob(pat)):
            parts = {part.lower() for part in p.relative_to(root).parts}
            if "archive" in parts or "history" in parts:
                continue
            if p.is_file() and p not in seen and p not in in_scope:
                seen.add(p)
                out.append(p)
    return out


def check_file(p: Path, rules: DerivedRules, root: Path = ROOT) -> list[str]:
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return [f"{rel(p, root)}: could not read: {exc}"]
    lines = text.splitlines()
    rel_p = rel(p, root)
    violations: list[str] = []
    violations.extend(stated_tier_violations(rel_p, lines, rules))

    # Rule 1: retired graph engines only in allow-listed files.
    if rules.retired_re is not None and Path(rel_p) not in RETIRED_ALLOW:
        for i, line in enumerate(lines, start=1):
            for m in rules.retired_re.finditer(line):
                violations.append(
                    f"{rel_p}:{i}: retired engine '{m.group(0)}' — use ORION "
                    f"(allowed only in graph-engines/retirement docs)"
                )

    # Rule 2: storage engine count claims contradicting SUPPORTED_SURFACE.adoc.
    for i, line in enumerate(lines, start=1):
        if rules.supported_count <= 1 and SUPPORTED_COUNT_RE.search(line):
            violations.append(
                f"{rel_p}:{i}: claims multiple supported storage engines — "
                f"{rules.engine_summary}"
            )
        elif rules.has_removed_engines and COUNT_RE.search(line):
            violations.append(
                f"{rel_p}:{i}: claims '6/six storage engines' — "
                f"{rules.engine_summary}"
            )

    # Rule 3a: experimental terms require the 'experimental' caveat in the same file.
    has_exp_marker = bool(EXPERIMENTAL_MARKER_RE.search(text))
    for label, rx in rules.experimental_terms.items():
        first = next((i for i, line in enumerate(lines, start=1) if rx.search(line)), None)
        if first is not None and not has_exp_marker:
            violations.append(
                f"{rel_p}:{first}: '{label}' is experimental in docs/SUPPORTED_SURFACE.adoc "
                f"but the file lacks the 'experimental' caveat — mark it experimental or drop the mention"
            )

    # Rule 3b: removed storage engines (derived from SUPPORTED_SURFACE.adoc).
    # Must carry a removal caveat AND must NOT be presented as experimental/available.
    has_removal_marker = bool(REMOVAL_MARKER_RE.search(text))
    for eng, rx in rules.removed_engines.items():
        mention_lines = [i for i, line in enumerate(lines) if rx.search(line)]
        if not mention_lines:
            continue
        if not has_removal_marker:
            violations.append(
                f"{rel_p}:{mention_lines[0] + 1}: '{eng}' is a Removed storage engine "
                f"(docs/SUPPORTED_SURFACE.adoc) but the file lacks a removal caveat "
                f"('removed'/'retired'/'deleted') — mark it removed or drop the mention"
            )
        for line_no in _find_removed_engine_misclassifications(lines, eng):
            violations.append(
                f"{rel_p}:{line_no}: '{eng}' is a Removed storage engine "
                f"(docs/SUPPORTED_SURFACE.adoc), not experimental or available — "
                f"describe it as removed/retired or drop the mention"
            )

    # Rule 4: pgwire transaction claims while pgwire is not Supported.
    if rules.pgwire_not_supported:
        for label, rx in PGWIRE_TRANSACTION_CLAIMS.items():
            match = rx.search(text)
            if match is not None:
                line = text.count("\n", 0, match.start()) + 1
                violations.append(
                    f"{rel_p}:{line}: {label} claims more than the support contract — "
                    f"pgwire and its transaction control are {rules.pgwire_tier_display} "
                    f"until roadmap gate G4"
                )

    return violations


def run_check(
    root: Path = ROOT, contract_path: Path | None = None
) -> tuple[list[str], int]:
    authority = contract_path if contract_path is not None else root / "docs/SUPPORTED_SURFACE.adoc"
    try:
        contract = parse_support_contract(authority)
    except (OSError, ValueError) as exc:
        return [f"{rel(authority, root)}: invalid support contract (fail-closed): {exc}"], 0
    rules = build_rules(contract)

    files = scope_files(root)
    violations: list[str] = []
    for p in files:
        violations.extend(check_file(p, rules, root=root))
    for p in tier_only_files(root):
        violations.extend(check_stated_tiers(p, rules, root=root))

    if rules.pgwire_not_supported:
        authority_text = authority.read_text(encoding="utf-8", errors="replace")
        for label, rx in PGWIRE_TRANSACTION_CLAIMS.items():
            match = rx.search(authority_text)
            if match is not None:
                line = authority_text.count("\n", 0, match.start()) + 1
                violations.append(
                    f"{rel(authority, root)}:{line}: {label} claims more than the "
                    f"support contract's own tier — pgwire and its transaction control "
                    f"are {rules.pgwire_tier_display} until roadmap gate G4"
                )

    return violations, len(files)


def main() -> int:
    violations, checked = run_check(root=ROOT, contract_path=SUPPORT_AUTHORITY)

    if violations:
        print(
            "ERROR: customer-facing docs contradict the support contract "
            "(docs/SUPPORTED_SURFACE.adoc is the authority):",
            file=sys.stderr,
        )
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        print(
            "\nFix the doc, not the gate. See docs/SUPPORTED_SURFACE.adoc for the "
            "supported/beta/experimental/removed split.",
            file=sys.stderr,
        )
        return 1

    print(f"OK: doc-authority clean ({checked} in-scope docs checked).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
