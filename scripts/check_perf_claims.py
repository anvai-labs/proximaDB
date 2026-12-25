#!/usr/bin/env python3
"""Cross-check narrative-doc perf claims against docs/_internal/roadmap/BENCHMARK_EVIDENCE.toml.

The evidence ledger is the authority for perf claims (SUPPORTED_SURFACE:
"only status='measured' entries carry a dated artifact; do not quote a perf
figure as validated unless its ledger entry is measured"). validate_benchmark_evidence.py
checks the ledger's *internal* consistency (refs exist, status invariants). This
guard checks the *cross-doc* contract in three directions (ADR-105 D9.4,
TD-SHAPE-1 S8):

  1. FORWARD (stale-ref): each claim's `asserted_in` ref into a narrative doc
     (.adoc/.md) must actually contain the claim's number on/near the cited line.
     Catches docs that drifted past their refs (the number moved/was removed but
     the ledger still points at the old line).
  2. MEASURED-ONLY: every public directory — README, SUPPORTED_SURFACE,
     quick-start, guides, api-reference, operations, concepts,
     docs/10-quality/benchmarks, docs/06-internals, release-notes, and
     architecture-diagrams — may cite ONLY `measured` claims. `unverified` and
     `aspirational` claims belong in PRD/usecases/design/_internal, not public
     capability, benchmark, or internals docs.
  3. UNBACKED-NUMBERS (reverse scan): live docs under
     `docs/10-quality/benchmarks` and `docs/06-internals` are scanned for
     performance figures (latency, throughput/QPS, speedup/compression
     multipliers, recall figures, sub-millisecond claims). Every such figure
     must be backed by a `status = "measured"` entry in BENCHMARK_EVIDENCE.toml
     — either by citing a real `measured` claim ID in the same row/paragraph or
     by being targeted by a `measured` claim's `asserted_in` line reference.
     Dated superseded/historical banners (matching docs/history/ conventions)
     and explicit "what was removed / no longer carries" audit sections are
     handled without weakening live-claim enforcement.

Exit 0 = clean, 1 = violation(s), 2 = usage error.
"""

from __future__ import annotations

import re
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from support_contract import build_asciidoc_table_row_map, parse_reference  # noqa: E402
LEDGER_PATH = ROOT / "docs" / "_internal" / "roadmap" / "BENCHMARK_EVIDENCE.toml"

# Exact public files covered by MEASURED-ONLY.
PUBLIC_CAPABILITY_FILES = {
    "README.adoc",
    "SUPPORTED_SURFACE.md",
    "docs/SUPPORTED_SURFACE.adoc",
    "docs/README.md",
    "docs/index.md",
}

# Public directory prefixes covered by MEASURED-ONLY (ADR-105 D9.4: includes
# docs/10-quality/benchmarks and docs/06-internals).
# Excluded: docs/00-product (PRD/requirements), docs/11-usecases (targets),
# docs/12-design (design/ADRs), docs/_internal, docs/history, docs/10-quality/td,
# docs/current, docs/rfcs.
PUBLIC_CAPABILITY_PREFIXES = (
    "docs/01-quick-start/",
    "docs/02-guides/",
    "docs/03-api-reference/",
    "docs/04-operations/",
    "docs/05-concepts/",
    "docs/06-internals/",
    "docs/10-quality/benchmarks/",
    "docs/release-notes/",
    "docs/architecture-diagrams/",
)

# Directories scanned in reverse (doc -> ledger) for unbacked performance numbers
# (ADR-105 D9.4 / TD-SHAPE-1 S8).
UNBACKED_SCAN_DIRS = (
    "docs/10-quality/benchmarks",
    "docs/06-internals",
)

NUMBER_RE = re.compile(r"\d+")
WINDOW = 3  # lines of tolerance around the cited line for forward/reverse line refs
PARAGRAPH_RADIUS = 5  # max lines within the same non-blank paragraph/row for ID lookup

# Explicit dated superseding/historical admonition banner in the document header
# (first 20 lines), matching how ADR-105 §6 marked historical architecture pages.
SUPERSEDED_HEADER_RE = re.compile(
    r"^(?:WARNING|NOTE|IMPORTANT):\s*\*(?:Superseded|Historical\s+picture|Not\s+the\s+current\s+architecture)\b",
    re.IGNORECASE,
)

# Headings for sections whose sole purpose is documenting deleted unmeasured claims
# (e.g. BENCHMARKS.adoc "What this page no longer carries", PERFORMANCE.md
# "What was here, and why it was removed").
REMOVAL_AUDIT_HEADING_RE = re.compile(
    r"^(?P<marks>={1,5}|#{1,5})\s+(?P<title>.+?)\s*$"
)
REMOVAL_AUDIT_TITLE_RE = re.compile(
    r"(?:no\s+longer\s+carries|why\s+it\s+was\s+removed)", re.IGNORECASE
)

# Language-tagged code blocks skipped by the prose perf scanner. Plain/untagged
# fenced blocks are STILL scanned so benchmark tables in plain ``` blocks cannot
# evade the guard.
CODE_LANGS = {
    "rust", "rs", "python", "py", "bash", "sh", "zsh", "shell", "console",
    "toml", "sql", "json", "yaml", "yml", "go", "java", "kotlin",
    "ts", "typescript", "js", "javascript", "c", "cpp", "cxx", "h", "hpp",
    "proto", "protobuf", "dockerfile", "xml", "html", "css", "ini", "cmake",
    "make", "makefile", "diff", "patch", "http", "graphql", "cypher", "promql",
}
ASCIIDOC_SOURCE_RE = re.compile(r"^\[source\s*,\s*([A-Za-z0-9_+-]+)\s*\]$", re.IGNORECASE)
MD_FENCE_RE = re.compile(r"^```([A-Za-z0-9_+-]*)\s*$")

# Performance-claim patterns scanned on live prose and tables.
PERF_CLAIM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "latency/time figure",
        re.compile(
            r"(?<!\w)(?:<|>|<=|>=|~|≈)?\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?\s*"
            r"(?:ms|µs|μs|us|ns)\b"
            r"(?!\s*(?:timeout|interval|ttl|delay|backoff|window|budget|sleep|poll|"
            r"heartbeat|lease|grace|debounce|tick|check|retry|jitter|skew))",
            re.IGNORECASE,
        ),
    ),
    (
        "throughput/QPS figure",
        re.compile(
            r"\b\d+(?:[.,]\d+)?[KMB]?\+?(?:\s*(?:[-–]|to)\s*\d+(?:[.,]\d+)?[KMB]?)?\s*"
            r"(?:QPS|qps|ops/s|ops/sec|ops/second|vec/s|vectors/s|vectors/sec|"
            r"vectors/second|writes/s|writes/sec|writes/second|"
            r"reads/s|reads/sec|reads/second|inserts/s|inserts/sec|inserts/second|"
            r"edges/s|edges/sec|edges/second|queries/s|queries/sec|queries/second|"
            r"rows/s|rows/sec|rows/second|MB/s|GB/s|TB/s|"
            r"(?:vectors|queries|writes|reads|ops|operations|rows|records|requests|events)\s+per\s+second)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "speedup/multiplier claim",
        re.compile(
            r"\b\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?\s*[x×]\s*"
            r"(?:faster|slower|speedup|improvement|reduction|compression|smaller)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "percentage perf claim",
        re.compile(
            r"\b\d+(?:\.\d+)?(?:\s*[-–]\s*\d+(?:\.\d+)?)?%\s*"
            r"(?:faster|slower|speedup|storage\s+savings|memory\s+reduction|"
            r"storage\s+reduction|compression(?:\s+ratio)?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "recall figure",
        re.compile(
            r"(?:\b\d+(?:\.\d+)?%?\s*recall(?:@\d+)?\b"
            r"|\brecall(?:@\d+)?(?:\s*(?:of|at|is|=|:|~|≈|>=|>)\s*|\s+)\d+(?:\.\d+)?%?\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "I/O request-count figure",
        re.compile(
            r"\b\d+(?:[.,]\d+)?\s*(?:ranged?\s+)?GETs(?:/query|/q|\s+per\s+query)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "sub-millisecond/sub-microsecond claim",
        re.compile(r"\bsub-(?:millisecond|microsecond|ms|\d+\s*(?:ms|µs|μs|us))\b", re.IGNORECASE),
    ),
)

IDENTIFIER_RE = re.compile(r"\b[a-z][a-z0-9_]{3,}\b")


@dataclass(frozen=True)
class LedgerIndex:
    measured_ids: frozenset[str]
    non_measured_ids: frozenset[str]
    # Maps normalized relative path -> sorted list of line numbers cited by `measured` claims.
    measured_line_refs: dict[str, tuple[int, ...]]


def _is_capability(rel: str) -> bool:
    norm = rel.replace("\\", "/")
    if norm in PUBLIC_CAPABILITY_FILES:
        return True
    return any(norm.startswith(prefix) for prefix in PUBLIC_CAPABILITY_PREFIXES)


def _build_ledger_index(claims: list[dict]) -> LedgerIndex:
    measured_ids: set[str] = set()
    non_measured_ids: set[str] = set()
    refs_by_file: dict[str, list[int]] = {}
    for claim in claims:
        cid = claim.get("id")
        if claim.get("status") != "measured":
            if isinstance(cid, str) and cid:
                non_measured_ids.add(cid)
            continue
        if isinstance(cid, str) and cid:
            measured_ids.add(cid)
        for ref in claim.get("asserted_in", []) or []:
            if not isinstance(ref, str) or ":" not in ref:
                continue
            path_part, line_part = ref.rsplit(":", 1)
            if line_part.isdigit():
                norm = path_part.replace("\\", "/")
                refs_by_file.setdefault(norm, []).append(int(line_part))
    return LedgerIndex(
        measured_ids=frozenset(measured_ids),
        non_measured_ids=frozenset(non_measured_ids),
        measured_line_refs={k: tuple(sorted(v)) for k, v in refs_by_file.items()},
    )


def check_ref(
    claim_id: str,
    status: str,
    claim: str,
    ref: str,
    errors: list[str],
    root: Path = ROOT,
) -> None:
    file_path, line_no = parse_reference(ref, root=root)
    rel = ref.rsplit(":", 1)[0] if ":" in ref else ref

    # MEASURED-ONLY: only measured claims may be cited in public capability,
    # benchmark, or internals docs (ADR-105 D9.4).
    if status != "measured" and _is_capability(rel):
        errors.append(
            f"[{claim_id}] {status!r} claim cited in public doc {rel!r} — only "
            f"measured claims are citable in public docs (including "
            f"docs/10-quality/benchmarks and docs/06-internals). Measure it "
            f"(promote to status='measured' with an artifact) or move the "
            f"citation to an internal status record."
        )

    # FORWARD: only for narrative docs with a line number.
    if line_no is None or file_path.suffix not in (".adoc", ".md"):
        return
    if not file_path.exists():
        return  # validate_benchmark_evidence.py owns existence checks
    numbers = NUMBER_RE.findall(claim)
    if not numbers:
        return  # non-numeric claim (e.g. "sub-millisecond") — nothing to anchor
    try:
        lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return
    lo = max(0, line_no - 1 - WINDOW)
    hi = min(len(lines), line_no + WINDOW)
    window = "\n".join(lines[lo:hi])
    if not any(n in window for n in numbers):
        preview = lines[line_no - 1][:80] if 0 <= line_no - 1 < len(lines) else "<out of range>"
        errors.append(
            f"[{claim_id}] stale ref: {ref} does not contain the claim's number "
            f"({numbers}) within ±{WINDOW} lines — line says: {preview!r}. "
            f"Update the asserted_in line (or the doc) so the citation is accurate."
        )


def _has_superseded_header(lines: list[str]) -> bool:
    for line in lines[:20]:
        if SUPERSEDED_HEADER_RE.match(line.strip()):
            return True
    return False


LIST_ITEM_RE = re.compile(r"^(?:[*]{1,5}|[+-]|\.{1,5}|\d+\.)\s+")


def _paragraph_bounds(lines: list[str], idx0: int) -> tuple[int, int]:
    """Return inclusive (lo, hi) line indices of the contiguous prose paragraph or bullet."""
    def _is_hard_boundary(s: str) -> bool:
        st = s.strip()
        return (
            not st
            or st in ("|===", "----", "====", "....")
            or st.startswith("```")
            or st.startswith("//")
            or st.startswith(">")
            or st.startswith("= ")
            or st.startswith("# ")
            or st.startswith("==")
            or st.startswith("##")
            or st.startswith("|")
        )

    def _is_bullet(s: str) -> bool:
        return bool(LIST_ITEM_RE.match(s.strip()))

    if _is_hard_boundary(lines[idx0]):
        return idx0, idx0

    lo = idx0
    if not _is_bullet(lines[idx0]):
        while lo > max(0, idx0 - PARAGRAPH_RADIUS) and not _is_hard_boundary(lines[lo - 1]):
            if _is_bullet(lines[lo - 1]):
                lo -= 1
                break
            lo -= 1

    hi = idx0
    while hi + 1 < min(len(lines), idx0 + PARAGRAPH_RADIUS + 1):
        nxt = lines[hi + 1]
        if _is_hard_boundary(nxt) or _is_bullet(nxt):
            break
        hi += 1
    return lo, hi


def _is_backed_by_ledger(
    rel_p: str,
    lines: list[str],
    idx0: int,
    index: LedgerIndex,
    table_row_map: dict[int, tuple[int, int]],
) -> bool:
    line = lines[idx0]
    line_no = idx0 + 1

    # Reject any line citing a non-measured (unverified/aspirational) ledger ID,
    # even if a measured ID also appears on the same line.
    line_tokens = set(IDENTIFIER_RE.findall(line))
    if line_tokens & index.non_measured_ids:
        return False

    # Inside an AsciiDoc |=== table: only the same logical row (never neighboring
    # rows) may supply backing, including for wrapped multi-line cell continuations.
    if idx0 in table_row_map:
        r_lo, r_hi = table_row_map[idx0]
        row_text = "\n".join(
            ln for ln in lines[r_lo : r_hi + 1] if not ln.strip().startswith("//")
        )
        row_tokens = set(IDENTIFIER_RE.findall(row_text))
        if row_tokens & index.non_measured_ids:
            return False
        if row_tokens & index.measured_ids:
            return True
        for ref_line in index.measured_line_refs.get(rel_p, ()):
            if r_lo <= ref_line - 1 <= r_hi:
                return True
        return False

    # Standalone single-line pipe rows (e.g. Markdown tables) must carry their own
    # measured ledger ID or exact asserted_in line.
    if line.lstrip().startswith("|"):
        if line_tokens & index.measured_ids:
            return True
        return line_no in index.measured_line_refs.get(rel_p, ())

    # Prose paragraphs and individual bullets (never crossing blank lines,
    # headings, table fences, pipe rows, or neighboring list items).
    lo, hi = _paragraph_bounds(lines, idx0)
    block_tokens = set(IDENTIFIER_RE.findall("\n".join(lines[lo : hi + 1])))
    if block_tokens & index.non_measured_ids:
        return False
    if block_tokens & index.measured_ids:
        return True
    for ref_line in index.measured_line_refs.get(rel_p, ()):
        ref_idx0 = ref_line - 1
        if lo <= ref_idx0 <= hi and abs(ref_line - line_no) <= WINDOW:
            return True
    return False


def scan_doc_for_unbacked_claims(
    path: Path, rel_p: str, index: LedgerIndex
) -> list[str]:
    """Scan a single narrative doc for performance numbers lacking a measured ledger entry."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return [f"{rel_p}: could not read: {exc}"]

    lines = text.splitlines()
    if _has_superseded_header(lines):
        return []

    table_row_map = build_asciidoc_table_row_map(lines)
    violations: list[str] = []
    in_skipped_code = False
    code_delim: str | None = None
    pending_asciidoc_lang: str | None = None
    skip_section_level: int | None = None

    for idx0, line in enumerate(lines):
        stripped = line.strip()

        # Track AsciiDoc `[source,<lang>]` attribute lines immediately preceding `----`.
        if not in_skipped_code:
            src_m = ASCIIDOC_SOURCE_RE.match(stripped)
            if src_m:
                pending_asciidoc_lang = src_m.group(1).lower()
                continue

        # Track fenced code blocks (only skip language-tagged code blocks).
        if not in_skipped_code:
            md_m = MD_FENCE_RE.match(stripped)
            if md_m:
                lang = md_m.group(1).lower()
                if lang in CODE_LANGS:
                    in_skipped_code = True
                    code_delim = "```"
                pending_asciidoc_lang = None
                continue
            if stripped == "----":
                if pending_asciidoc_lang in CODE_LANGS:
                    in_skipped_code = True
                    code_delim = "----"
                pending_asciidoc_lang = None
                continue
            if stripped:
                pending_asciidoc_lang = None
        else:
            if (code_delim == "```" and stripped.startswith("```")) or (
                code_delim == "----" and stripped == "----"
            ):
                in_skipped_code = False
                code_delim = None
            continue

        # Track removal-audit sections ("What this page no longer carries" /
        # "What was here, and why it was removed") so they don't trigger on
        # descriptions of deleted claims while live sections (and live headings)
        # stay enforced.
        hd_m = REMOVAL_AUDIT_HEADING_RE.match(stripped)
        if hd_m:
            level = len(hd_m.group("marks"))
            title = hd_m.group("title")
            if skip_section_level is not None and level <= skip_section_level:
                skip_section_level = None
            if REMOVAL_AUDIT_TITLE_RE.search(title):
                skip_section_level = level
                continue
        if skip_section_level is not None:
            continue

        # Skip AsciiDoc comment lines.
        if stripped.startswith("//"):
            continue

        for label, rx in PERF_CLAIM_PATTERNS:
            m = rx.search(line)
            if m:
                if not _is_backed_by_ledger(rel_p, lines, idx0, index, table_row_map):
                    violations.append(
                        f"{rel_p}:{idx0 + 1}: unbacked {label} ({m.group(0)!r}) with no "
                        f"measured entry in BENCHMARK_EVIDENCE.toml — cite a status='measured' "
                        f"ledger claim ID on this row/paragraph or remove the unmeasured figure"
                    )
                break

    return violations


def run_check(
    root: Path = ROOT,
    ledger_path: Path | None = None,
    scan_dirs: tuple[str, ...] = UNBACKED_SCAN_DIRS,
) -> tuple[list[str], int, int, int]:
    """Run all three perf-claim checks. Returns (errors, checked_refs, claim_count, scanned_docs)."""
    lpath = ledger_path if ledger_path is not None else root / "docs/_internal/roadmap/BENCHMARK_EVIDENCE.toml"
    if not lpath.exists():
        return [f"Missing evidence ledger: {lpath}"], 0, 0, 0
    try:
        data = tomllib.loads(lpath.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        return [f"Invalid TOML in {lpath}: {exc}"], 0, 0, 0

    claims = data.get("claims")
    if not isinstance(claims, list) or not claims:
        return ["BENCHMARK_EVIDENCE.toml has no [[claims]]"], 0, 0, 0

    errors: list[str] = []
    seen_ids: set[str] = set()
    checked_refs = 0
    for idx, claim in enumerate(claims, start=1):
        claim_id = claim.get("id", f"<missing-id-{idx}>")
        if claim_id in seen_ids:
            continue  # validate_benchmark_evidence.py owns the duplicate-id check
        seen_ids.add(claim_id)
        status = claim.get("status", "")
        claim_text = claim.get("claim", "")
        for ref in claim.get("asserted_in", []) or []:
            if not isinstance(ref, str):
                continue
            check_ref(claim_id, status, claim_text, ref, errors, root=root)
            checked_refs += 1

    index = _build_ledger_index(claims)
    scanned_docs = 0
    for rel_dir in scan_dirs:
        base = root / rel_dir
        dir_scanned = 0
        if base.exists():
            for doc in sorted(base.rglob("*")):
                if not doc.is_file() or doc.suffix not in (".adoc", ".md"):
                    continue
                rel_p = str(doc.relative_to(root)).replace("\\", "/")
                dir_scanned += 1
                scanned_docs += 1
                errors.extend(scan_doc_for_unbacked_claims(doc, rel_p, index))
        if dir_scanned == 0:
            errors.append(
                f"Fail-closed: scanned 0 docs under configured scan_dir {rel_dir!r}"
            )

    return errors, checked_refs, len(seen_ids), scanned_docs


def main() -> int:
    errors, checked_refs, claim_count, scanned_docs = run_check(
        root=ROOT, ledger_path=LEDGER_PATH
    )
    if errors:
        print("Perf-claim cross-check failed:")
        for err in errors:
            print(f"- {err}")
        return 1

    print(
        f"OK: perf-claim cross-check clean — {checked_refs} doc refs across "
        f"{claim_count} claims verified; {scanned_docs} docs scanned in "
        f"{', '.join(UNBACKED_SCAN_DIRS)}."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
