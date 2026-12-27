#!/usr/bin/env python3
"""Parse docs/SUPPORTED_SURFACE.adoc into a structured support contract.

ADR-105 D9.3 ("A guard never pins a literal sentence"): documentation guards
derive engine tiers, capability tiers, retired names, and transport caveats
from this single parser rather than pinning hardcoded prose from
docs/SUPPORTED_SURFACE.adoc. When a support-contract row changes, every guard
that consumes this module updates automatically with no guard edit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT_PATH = ROOT / "docs" / "SUPPORTED_SURFACE.adoc"

SECTION_RE = re.compile(r"^(={2,4})\s+(.+?)\s*$")
BULLET_RE = re.compile(r"^\*\s+(.+)$")
ESCAPED_PIPE_PLACEHOLDER = "\x00PIPE\x00"


@dataclass(frozen=True)
class CapabilityRow:
    name: str
    tier: str
    normalized_tier: str
    scope: str
    constraints: str


@dataclass(frozen=True)
class EngineRow:
    name: str
    canonical_name: str
    tier: str
    normalized_tier: str
    purpose: str
    constraints: str


@dataclass(frozen=True)
class QuerySurfaceRow:
    surface: str
    languages: str
    use_for: str
    status: str
    normalized_tier: str


def normalize_tier(raw: str) -> str:
    """Map a tier/status cell from SUPPORTED_SURFACE.adoc to a canonical token."""
    text = raw.strip().lower()
    if not text:
        return "unknown"
    # Strip leading asciidoc emphasis markers.
    text = re.sub(r"^[*_`]+", "", text).strip()
    if text.startswith("supported"):
        return "supported"
    if text.startswith("beta"):
        return "beta"
    if text.startswith("experimental"):
        return "experimental"
    if text.startswith("removed"):
        return "removed"
    if text.startswith("retired"):
        return "retired"
    if text.startswith("planned"):
        return "planned"
    if text.startswith("not implemented") or text.startswith("not supported"):
        return "not_supported"
    if text.startswith("—") or text.startswith("--") or text.startswith("-"):
        return "non_engine"
    # Multi-tier cells (e.g. "UQL/Federated Beta; AQL Planned").
    if "beta" in text:
        return "beta"
    if "experimental" in text:
        return "experimental"
    if "removed" in text:
        return "removed"
    if "retired" in text:
        return "retired"
    return "unknown"


def normalize_engine_tier(raw: str) -> str:
    """Tier of a Storage Engine Matrix row: the cell must START with a known tier.

    The substring fallback of normalize_tier exists for multi-tier Query Surface
    cells only. For an engine it would read "Formerly Beta; now Experimental" as
    beta, and a typo as nothing at all, so both are rejected here.
    """
    text = re.sub(r"^[*_`]+", "", raw.strip().lower()).strip()
    for prefix, token in (
        ("supported", "supported"),
        ("beta", "beta"),
        ("experimental", "experimental"),
        ("removed", "removed"),
        ("retired", "retired"),
        ("planned", "planned"),
        ("not implemented", "not_supported"),
        ("not supported", "not_supported"),
        ("—", "non_engine"),
        ("--", "non_engine"),
        ("-", "non_engine"),
    ):
        if text.startswith(prefix):
            return token
    return "unknown"


def _strip_comment_blocks(text: str) -> str:
    """Drop AsciiDoc `////` comment blocks, keeping line numbers."""
    out: list[str] = []
    in_comment = False
    for line in text.splitlines():
        if line.strip() == "////":
            in_comment = not in_comment
            out.append("")
            continue
        out.append("" if in_comment else line)
    return "\n".join(out)


def _canonical_engine_name(raw_name: str) -> str:
    """Extract the leading engine identifier token (e.g. 'TST (TimeSeries)' -> 'TST')."""
    cleaned = re.sub(r"[*_`]", "", raw_name).strip()
    m = re.match(r"^([A-Za-z][A-Za-z0-9_-]*)", cleaned)
    if not m:
        return cleaned.upper()
    return m.group(1).upper()


def _split_pipe_row(raw_line: str) -> list[str]:
    """Split an AsciiDoc pipe row, stripping an empty trailing cell from a closing `|`."""
    safe = raw_line.replace(r"\|", ESCAPED_PIPE_PLACEHOLDER)
    stripped = safe.strip()
    parts = stripped.split("|")[1:]
    if len(parts) > 1 and stripped.endswith("|") and parts[-1].strip() == "":
        parts = parts[:-1]
    return [p.replace(ESCAPED_PIPE_PLACEHOLDER, "|").strip() for p in parts]


def _parse_asciidoc_tables(lines: list[str]) -> list[tuple[list[str], list[list[str]]]]:
    """Parse all |=== ... |=== tables within a section's lines.

    Handles both single-line rows (`| a | b | c`) and multi-line cell rows
    (`| a\\n| b\\n| c`), optional trailing `|`, escaped pipes (`\\|`), and rows
    with or without blank separator lines between them. Fails closed with
    ValueError if cell count is not a multiple of the header column count.
    """
    tables: list[tuple[list[str], list[list[str]]]] = []
    i = 0
    n = len(lines)
    while i < n:
        if lines[i].strip() != "|===":
            i += 1
            continue
        i += 1
        table_lines: list[str] = []
        while i < n and lines[i].strip() != "|===":
            table_lines.append(lines[i])
            i += 1
        i += 1  # consume closing |===

        # Find first non-empty line as header row to determine column count.
        header_idx = next(
            (idx for idx, ln in enumerate(table_lines) if ln.strip()), None
        )
        if header_idx is None:
            continue

        header_line = table_lines[header_idx].strip()
        if not header_line.startswith("|"):
            continue
        headers = _split_pipe_row(header_line)
        ncols = len(headers)
        if ncols == 0:
            continue

        # Parse remaining lines into cells.
        cells: list[str] = []
        for raw in table_lines[header_idx + 1 :]:
            stripped = raw.strip()
            if not stripped:
                continue
            if stripped.startswith("//"):
                continue
            if stripped.startswith("|"):
                cells.extend(_split_pipe_row(raw))
            elif cells:
                safe = raw.replace(r"\|", ESCAPED_PIPE_PLACEHOLDER)
                continuation = safe.replace(ESCAPED_PIPE_PLACEHOLDER, "|").strip()
                cells[-1] = f"{cells[-1]} {continuation}".strip()

        if len(cells) % ncols != 0:
            raise ValueError(
                f"Malformed AsciiDoc table with headers {headers!r}: "
                f"parsed {len(cells)} cells, which is not a multiple of {ncols} columns"
            )

        rows: list[list[str]] = []
        for start in range(0, len(cells), ncols):
            rows.append(cells[start : start + ncols])
        tables.append((headers, rows))
    return tables


def _split_sections(text: str) -> dict[str, list[str]]:
    """Split an AsciiDoc document into heading-title -> body lines."""
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in text.splitlines():
        m = SECTION_RE.match(line)
        if m:
            current = m.group(2).strip()
            sections.setdefault(current, [])
            continue
        if current is not None:
            sections[current].append(line)
    return sections


def _parse_bullets(lines: list[str]) -> list[str]:
    bullets: list[str] = []
    for raw in lines:
        stripped = raw.strip()
        m = BULLET_RE.match(stripped)
        if m:
            bullets.append(m.group(1).strip())
        elif bullets and stripped and not stripped.startswith("//") and not stripped.startswith("=="):
            bullets[-1] = f"{bullets[-1]} {stripped}".strip()
    return bullets


@dataclass(frozen=True)
class SupportContract:
    path: Path
    has_authority_hierarchy: bool
    capabilities: tuple[CapabilityRow, ...]
    engines: tuple[EngineRow, ...]
    query_surfaces: tuple[QuerySurfaceRow, ...]
    experimental_bullets: tuple[str, ...]

    def capability_by_prefix(self, prefix: str) -> CapabilityRow | None:
        needle = prefix.strip().lower()
        for row in self.capabilities:
            if row.name.lower().startswith(needle) or needle in row.name.lower():
                return row
        return None

    def engine(self, name: str) -> EngineRow | None:
        key = name.strip().upper()
        for row in self.engines:
            if row.canonical_name == key:
                return row
        return None

    def engines_with_tier(self, normalized_tier: str) -> list[str]:
        return [
            row.canonical_name
            for row in self.engines
            if row.normalized_tier == normalized_tier
        ]

    def supported_storage_engines(self) -> list[str]:
        return self.engines_with_tier("supported")

    def beta_storage_engines(self) -> list[str]:
        # Exclude infrastructure-only rows (e.g. EVENTLOG "Beta (infrastructure)").
        return [
            row.canonical_name
            for row in self.engines
            if row.normalized_tier == "beta"
            and "infrastructure" not in row.tier.lower()
        ]

    def experimental_storage_engines(self) -> list[str]:
        return self.engines_with_tier("experimental")

    def removed_storage_engines(self) -> list[str]:
        return self.engines_with_tier("removed")

    def retired_graph_engines(self) -> list[str]:
        """Extract retired engine names from Current Matrix retired rows."""
        names: list[str] = []
        for row in self.capabilities:
            if row.normalized_tier != "retired":
                continue
            for token in re.findall(r"\b[A-Z][A-Z0-9]{2,}\b", row.name):
                if token not in names:
                    names.append(token)
        return names

    def pgwire_tier(self) -> str:
        for row in self.query_surfaces:
            if "pgwire" in row.surface.lower():
                return row.normalized_tier
        return "unknown"

    def pgwire_tier_display(self) -> str:
        return self.pgwire_tier().capitalize()

    def is_arrow_flight_experimental(self) -> bool:
        return any("arrow flight" in b.lower() for b in self.experimental_bullets)

    def has_experimental_bullet(self, substring: str) -> bool:
        needle = substring.lower()
        return any(needle in b.lower() for b in self.experimental_bullets)

    def format_engine_tier_summary(self) -> str:
        """Render the current storage-engine tier summary from the parsed table."""
        parts: list[str] = []
        supported = self.supported_storage_engines()
        if supported:
            verb = "is" if len(supported) == 1 else "are"
            parts.append(f"{', '.join(supported)} {verb} Supported")
        beta = self.beta_storage_engines()
        if beta:
            verb = "is" if len(beta) == 1 else "are"
            parts.append(f"{', '.join(beta)} {verb} Beta")
        experimental = self.experimental_storage_engines()
        if experimental:
            verb = "is" if len(experimental) == 1 else "are"
            parts.append(f"{', '.join(experimental)} {verb} Experimental")
        removed = self.removed_storage_engines()
        if removed:
            verb = "is" if len(removed) == 1 else "are"
            parts.append(f"{', '.join(removed)} {verb} removed")
        return "; ".join(parts)


def parse_reference(ref: str, root: Path = ROOT) -> tuple[Path, int | None]:
    """Parse a `path` or `path:line` evidence reference relative to `root`."""
    if ":" in ref:
        path_part, line_part = ref.rsplit(":", 1)
        if line_part.isdigit():
            return root / path_part, int(line_part)
    return root / ref, None


COLS_ATTR_RE = re.compile(r'\bcols\s*=\s*"([^"]+)"')


def _parse_cols_attr(lines: list[str], start_fence: int) -> int | None:
    """Parse column count from an AsciiDoc `[cols="..."]` attribute above `|===`."""
    for idx in range(start_fence - 1, max(-1, start_fence - 6), -1):
        st = lines[idx].strip()
        if not st:
            break
        if st.startswith("//"):
            continue
        # Skip AsciiDoc block titles (e.g. `.Engines`) placed between `[cols=...]` and `|===`.
        if st.startswith(".") and not st.startswith("..") and len(st) > 1 and not st[1].isspace():
            continue
        if not (st.startswith("[") and st.endswith("]")):
            break
        m = COLS_ATTR_RE.search(st)
        if not m:
            continue
        spec = m.group(1).strip()
        if spec.isdigit():
            return int(spec)
        total = 0
        for part in spec.split(","):
            p = part.strip()
            if not p:
                continue
            mult = re.match(r"^(\d+)\*", p)
            total += int(mult.group(1)) if mult else 1
        if total > 0:
            return total
    return None


def build_asciidoc_table_row_map(lines: list[str]) -> dict[int, tuple[int, int]]:
    """Map every line index inside a |=== ... |=== table to its logical row's (start, end).

    Skips fenced code blocks (`----` / ```` ``` ````), supports single-line headers,
    multi-line AsciiDoc headers (with or without `[cols="..."]`), and 1-column
    tables. Does not flush prematurely on a full single-line row so that a wrapped
    non-pipe continuation line immediately following it remains part of that same
    logical row; the row flushes when a blank line, the next pipe row, or the
    closing |=== arrives.
    """
    row_map: dict[int, tuple[int, int]] = {}
    n = len(lines)
    i = 0
    in_code = False
    code_delim: str | None = None
    while i < n:
        stripped = lines[i].strip()
        if in_code:
            if (code_delim == "```" and stripped.startswith("```")) or (
                code_delim in ("----", "....") and stripped == code_delim
            ):
                in_code = False
                code_delim = None
            i += 1
            continue
        if stripped.startswith("```"):
            in_code = True
            code_delim = "```"
            i += 1
            continue
        if stripped in ("----", "...."):
            in_code = True
            code_delim = stripped
            i += 1
            continue

        if stripped != "|===":
            i += 1
            continue
        start_fence = i
        i += 1
        end_fence = n
        while i < n:
            if lines[i].strip() == "|===":
                end_fence = i
                i += 1
                break
            i += 1

        header_idx = next(
            (k for k in range(start_fence + 1, end_fence) if lines[k].strip().startswith("|")),
            None,
        )
        if header_idx is None:
            continue
        first_cells = len(_split_pipe_row(lines[header_idx]))
        if first_cells <= 0:
            continue

        cols_attr = _parse_cols_attr(lines, start_fence)
        header_end = header_idx
        if first_cells == 1:
            header_cells = 1
            limit = cols_attr if (cols_attr is not None and cols_attr >= 1) else None
            if limit != 1:
                k = header_idx + 1
                while k < end_fence:
                    st = lines[k].strip()
                    if not st:
                        break
                    if st.startswith("//"):
                        k += 1
                        continue
                    if st.startswith("|"):
                        c = len(_split_pipe_row(lines[k]))
                        if c == 1 and (limit is None or header_cells < limit):
                            header_cells += 1
                            header_end = k
                            k += 1
                            continue
                    break
            has_body_pipes = any(
                lines[m].strip().startswith("|")
                for m in range(header_end + 1, end_fence)
            )
            if cols_attr is None and not has_body_pipes:
                header_end = header_idx
                ncols = 1
            else:
                ncols = cols_attr if (cols_attr is not None and cols_attr > 0) else header_cells
        else:
            ncols = first_cells

        for h_idx in range(header_idx, header_end + 1):
            row_map[h_idx] = (header_idx, header_end)

        row_lines: list[int] = []
        row_cells = 0

        def _flush_row() -> None:
            nonlocal row_lines, row_cells
            if row_lines:
                span = (row_lines[0], row_lines[-1])
                for ln_idx in row_lines:
                    row_map[ln_idx] = span
            row_lines = []
            row_cells = 0

        for k in range(header_end + 1, end_fence):
            st = lines[k].strip()
            if not st:
                _flush_row()
                continue
            if st.startswith("//"):
                continue
            if st.startswith("|"):
                cell_count = len(_split_pipe_row(lines[k]))
                if row_cells >= ncols and row_lines:
                    _flush_row()
                row_lines.append(k)
                row_cells += cell_count
            else:
                # Wrapped continuation line inside an AsciiDoc table cell.
                row_lines.append(k)
        _flush_row()

    return row_map


def parse_support_contract(path: Path = DEFAULT_CONTRACT_PATH) -> SupportContract:
    """Load and parse docs/SUPPORTED_SURFACE.adoc into a SupportContract."""
    text = _strip_comment_blocks(path.read_text(encoding="utf-8"))
    sections = _split_sections(text)

    has_authority = "Authority Hierarchy" in sections

    # Current Matrix
    capabilities: list[CapabilityRow] = []
    for title, body in sections.items():
        if title == "Current Matrix":
            for headers, rows in _parse_asciidoc_tables(body):
                if len(headers) >= 4 and headers[0].lower() == "capability":
                    for r in rows:
                        capabilities.append(
                            CapabilityRow(
                                name=r[0],
                                tier=r[1],
                                normalized_tier=normalize_tier(r[1]),
                                scope=r[2],
                                constraints=r[3],
                            )
                        )

    # Storage Engine Matrix
    engines: list[EngineRow] = []
    for title, body in sections.items():
        if title.startswith("Storage Engine Matrix"):
            for headers, rows in _parse_asciidoc_tables(body):
                if len(headers) >= 4 and headers[0].lower() == "engine":
                    for r in rows:
                        engines.append(
                            EngineRow(
                                name=r[0],
                                canonical_name=_canonical_engine_name(r[0]),
                                tier=r[1],
                                normalized_tier=normalize_engine_tier(r[1]),
                                purpose=r[2],
                                constraints=r[3],
                            )
                        )

    # Query Surfaces
    query_surfaces: list[QuerySurfaceRow] = []
    for title, body in sections.items():
        if title.startswith("Query Surfaces"):
            for headers, rows in _parse_asciidoc_tables(body):
                if len(headers) >= 4 and headers[0].lower() == "surface":
                    for r in rows:
                        query_surfaces.append(
                            QuerySurfaceRow(
                                surface=r[0],
                                languages=r[1],
                                use_for=r[2],
                                status=r[3],
                                normalized_tier=normalize_tier(r[3]),
                            )
                        )

    # Experimental in the current release
    experimental_bullets: list[str] = []
    for title, body in sections.items():
        if title.startswith("Experimental in the current release"):
            experimental_bullets.extend(_parse_bullets(body))

    missing: list[str] = []
    if not has_authority:
        missing.append("'== Authority Hierarchy' section")
    if not capabilities:
        missing.append("'== Current Matrix' table")
    if not engines:
        missing.append("'== Storage Engine Matrix' table")
    if not query_surfaces:
        missing.append("'=== Query Surfaces' table")
    if not experimental_bullets:
        missing.append("'== Experimental in the current release' list")
    if missing:
        raise ValueError(
            f"Malformed support contract {path}: missing or empty {', '.join(missing)}"
        )

    # A row whose tier cannot be read would drop out of every rule silently.
    unreadable = [
        f"engine {e.name!r} tier {e.tier!r}" for e in engines if e.normalized_tier == "unknown"
    ]
    unreadable += [
        f"capability {c.name!r} tier {c.tier!r}"
        for c in capabilities
        if c.normalized_tier == "unknown"
    ]
    unreadable += [
        f"query surface {q.surface!r} status {q.status!r}"
        for q in query_surfaces
        if q.normalized_tier == "unknown"
    ]
    if unreadable:
        raise ValueError(
            f"Malformed support contract {path}: unreadable tier in {'; '.join(unreadable)}"
        )
    if not any("pgwire" in q.surface.lower() for q in query_surfaces):
        raise ValueError(
            f"Malformed support contract {path}: '=== Query Surfaces' has no pgwire row"
        )
    seen_engines: set[str] = set()
    for e in engines:
        if e.canonical_name in seen_engines:
            raise ValueError(
                f"Malformed support contract {path}: engine {e.canonical_name!r} has two rows"
            )
        seen_engines.add(e.canonical_name)

    return SupportContract(
        path=path,
        has_authority_hierarchy=has_authority,
        capabilities=tuple(capabilities),
        engines=tuple(engines),
        query_surfaces=tuple(query_surfaces),
        experimental_bullets=tuple(experimental_bullets),
    )
