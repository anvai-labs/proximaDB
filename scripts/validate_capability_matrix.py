#!/usr/bin/env python3
"""Validate docs/_internal/roadmap/CAPABILITY_MATRIX.toml.

Checks:
1. TOML parses.
2. Required top-level keys exist.
3. Capability statuses are in allowed set.
4. Evidence references point to existing files.
5. If line numbers are provided, they are within file bounds.
6. Cross-doc drift checks and maturity-contract reconciliation derived directly
   from docs/SUPPORTED_SURFACE.adoc (ADR-105 D9.3: no hardcoded prose pins for
   support-contract rows).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
import tomllib

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from support_contract import (  # noqa: E402
    SupportContract,
    parse_reference,
    parse_support_contract,
)

ALLOWED_STATUSES = {"planned", "partial", "complete"}
ROOT = SCRIPT_DIR.parent
MATRIX_PATH = ROOT / "docs" / "_internal" / "roadmap" / "CAPABILITY_MATRIX.toml"
CONTRACT_REL = Path("docs/SUPPORTED_SURFACE.adoc")

# Static non-tier drift checks that guard code/API deprecation contracts rather
# than support-contract tier rows.
STATIC_DRIFT_RULES = {
    "graph_legacy_route_deprecation": {
        "doc_rules": [
            {
                "path": "docs/03-api-reference/graph.adoc",
                "required_substrings": [
                    "Legacy Endpoint Deprecation And Migration",
                    "308 Permanent Redirect",
                    "Sunset: `Sunset: 2026-06-30`",
                    "`/api/v1/graph/nodes`",
                    "`/api/v1/graph/graphs/default/nodes`",
                ],
            },
            {
                "path": "crates/platform/proximadb-api/src/rest/canonical/graph.rs",
                "required_substrings": [
                    "Legacy compatibility routes (`/api/v1/graph/nodes`, `/api/v1/graph/edges`, etc.)",
                    "return `308 Permanent Redirect`",
                    "Sunset date: `2026-06-30`",
                ],
                "forbidden_substrings": [
                    "POST   /api/v1/graph/nodes           - Create node",
                    "POST   /api/v1/graph/edges           - Create edge",
                ],
            },
        ],
    },
}

# Non-tier operational invariants (not derived from SUPPORTED_SURFACE rows).
STATIC_OPERATIONAL_RULES = [
    # Precedence banners and non-tier statements that no row of the support
    # contract can supply. They were pinned before the guards were derived
    # from the contract and stay pinned; none of them names a tier of a row.
    {
        "path": "docs/00-product/PRD.adoc",
        "required_substrings": [
            "shippable/supported surface is defined by",
            "status today: not a Supported surface",
        ],
    },
    {
        "path": "docs/current/VISION.adoc",
        "required_substrings": [
            "This document states the *broad, durable vision*",
        ],
    },
    {
        "path": "docs/10-quality/TECHNICAL_DEBT.adoc",
        "required_substrings": [
            "Not a supported surface today (see SUPPORTED_SURFACE)",
        ],
    },
    {
        "path": "docs/06-internals/GRAPH_ENGINES_GUIDE.adoc",
        "required_substrings": [
            "Do not document, demo, or release-note PULSAR or QUASAR as product engines",
        ],
    },
    {
        # Keep a historical measurement distinct from the current PAX recall
        # acceptance floor; they come from different paths and evidence.
        "path": "README.adoc",
        "required_substrings": [
            "~97% (historical internal HNSW reference; not an SLA",
        ],
        "forbidden_substrings": [
            "~97% (HNSW, M=32; floor 0.975",
        ],
    },
    {
        # The shipped Docker config enables unified mode, so the maintained
        # Compose example must expose that port and must not publish pgwire
        # while pgwire binds loopback-only (TD-PGWIRE-CONTAINER-1).
        "path": "deploy/docker/docker-compose.yml",
        "required_substrings": [
            '"5678:5678"  # Unified REST + gRPC + Arrow Flight',
            "../../config/config.toml:/config/config.toml:ro",
            "# pgwire is NOT published",
            "TD-PGWIRE-CONTAINER-1",
        ],
        "forbidden_substrings": [
            '\n      - "5433:5433"',
        ],
    },
    {
        # REST /api/v3 is REMOVED — document ingest lives canonically at v2.
        "path": "src/network/rest/v2/documents.rs",
        "required_substrings": [
            "POST /api/v2/collections/{collection_id}/documents",
        ],
        "forbidden_substrings": [
            "/api/v3",
        ],
    },
]

# Mapping from bullet labels in docs/04-operations/production-readiness.adoc
# ("== Current Product Status") to their authoritative lookup in
# docs/SUPPORTED_SURFACE.adoc. Expected tiers are derived at runtime from the
# parsed contract — never hardcoded here (ADR-105 D9.3).
PRODUCTION_READINESS_SUBJECTS: tuple[tuple[str, str, str], ...] = (
    # (production-readiness bullet label, source kind: "engine"|"capability", lookup key)
    ("SST", "engine", "SST"),
    ("NOVA", "engine", "NOVA"),
    ("HELIX", "engine", "HELIX"),
    ("RAPTOR", "engine", "RAPTOR"),
    ("SWIFT", "engine", "SWIFT"),
    ("VIPER", "engine", "VIPER"),
    ("ORION graph operations", "capability", "ORION graph operations"),
    ("Federated SQL", "capability", "Federated SQL"),
    ("Document CRUD/query/aggregation", "capability", "Document CRUD"),
    ("Security runtime", "capability", "Security runtime"),
    ("Distributed cluster execution", "capability", "Distributed cluster execution"),
    ("PULSAR / QUASAR", "capability", "PULSAR and QUASAR"),
)

def _derived_forbidden_blanket_claims(contract: SupportContract) -> list[str]:
    """Derive forbidden blanket claims in production-readiness.adoc from contract tiers."""
    forbidden: list[str] = []

    def _cap_tier(prefix: str) -> str:
        row = contract.capability_by_prefix(prefix)
        return row.normalized_tier if row is not None else "unknown"

    if _cap_tier("ORION graph operations") != "supported":
        forbidden.append("**ORION** - ✅ Production Ready")
        forbidden.append("**Graph Query** - ✅ Production Ready")
    if contract.pgwire_tier() != "supported":
        forbidden.append("**SQL Query** - ✅ Production Ready")
    if _cap_tier("Document CRUD") != "supported":
        forbidden.append("**Document Query** - ✅ Production Ready")
    if _cap_tier("Security runtime") != "supported":
        forbidden.append("**JWT Authentication** - ✅ Production Ready")
    if _cap_tier("LangChain") != "supported":
        forbidden.append("**LangChain** - ✅ Production Ready")
    if _cap_tier("Distributed cluster execution") not in ("beta", "supported"):
        forbidden.append("**Cluster Mode** - ⚠️ Beta")
    for eng in contract.retired_graph_engines():
        forbidden.append(f"**{eng}** - ❌ Experimental")
        forbidden.append(f"**{eng}** - ⚠️ Experimental")
    return forbidden

TIER_MATCH_PATTERNS: dict[str, re.Pattern[str]] = {
    "not_supported": re.compile(
        r"\b(?:not\s+supported|not\s+implemented|not\s+production\s+ready)\b",
        re.IGNORECASE,
    ),
    "supported": re.compile(
        r"(?<!not\s)\b(?:supported|production\s+ready)\b", re.IGNORECASE
    ),
    "beta": re.compile(r"\bbeta\b", re.IGNORECASE),
    "experimental": re.compile(r"\bexperimental\b", re.IGNORECASE),
    "removed": re.compile(r"\bremoved\b", re.IGNORECASE),
    "retired": re.compile(r"\bretired\b", re.IGNORECASE),
    "planned": re.compile(r"\bplanned\b", re.IGNORECASE),
}

PROD_READINESS_BULLET_RE = re.compile(
    r"^\*\s+\*\*(?P<label>[^*]+)\*\*\s*[-–—]\s*(?P<rest>.+)$"
)


def evaluate_doc_rule(
    cap_id: str, rule: dict, errors: list[str], root: Path = ROOT
) -> None:
    doc_path_str = rule.get("path")
    if not isinstance(doc_path_str, str):
        errors.append(f"[{cap_id}] drift-check rule missing valid path")
        return

    doc_path = root / doc_path_str
    if not doc_path.exists():
        errors.append(f"[{cap_id}] drift-check document missing: {doc_path_str}")
        return

    try:
        content = doc_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        errors.append(f"[{cap_id}] drift-check document not UTF-8: {doc_path_str}")
        return

    for snippet in rule.get("forbidden_substrings", []):
        if snippet in content:
            errors.append(
                f"[{cap_id}] drift-check failed: found forbidden text '{snippet}' in {doc_path_str}"
            )

    for snippet in rule.get("required_substrings", []):
        if snippet not in content:
            errors.append(
                f"[{cap_id}] drift-check failed: missing required text '{snippet}' in {doc_path_str}"
            )


def _extract_section_body(content: str, heading_prefix: str) -> str:
    """Return text under an AsciiDoc level-2 heading (`== <heading_prefix>...`)."""
    lines = content.splitlines()
    in_section = False
    collected: list[str] = []
    for line in lines:
        if re.match(r"^==\s+", line):
            if in_section:
                break
            if line[3:].strip().lower().startswith(heading_prefix.lower()):
                in_section = True
                continue
        if in_section:
            collected.append(line)
    return "\n".join(collected)


def _parse_production_readiness_bullets(content: str) -> dict[str, str]:
    """Parse `* **<Label>** - <description>` entries in Current Product Status."""
    section = _extract_section_body(content, "Current Product Status")
    entries: dict[str, str] = {}
    for line in section.splitlines():
        m = PROD_READINESS_BULLET_RE.match(line.strip())
        if m:
            entries[m.group("label").strip()] = m.group("rest").strip()
    return entries


def _classify_bullet_tier(rest: str) -> str:
    """Extract the leading tier claim from a production-readiness bullet.

    Selects the tier with the earliest match offset in the leading clause so
    phrases like 'Experimental, soon to be removed' classify as 'experimental'.
    """
    head = re.split(r"[;(]", rest, maxsplit=1)[0]
    earliest: tuple[int, str] | None = None
    for tier in (
        "not_supported",
        "supported",
        "beta",
        "experimental",
        "removed",
        "retired",
        "planned",
    ):
        m = TIER_MATCH_PATTERNS[tier].search(head)
        if m is not None:
            pos = m.start()
            if earliest is None or pos < earliest[0]:
                earliest = (pos, tier)
    return earliest[1] if earliest is not None else "unknown"


def check_contract_derived_drift(
    capabilities_by_id: dict[str, dict],
    contract: SupportContract,
    root: Path,
    errors: list[str],
) -> None:
    """Check CAPABILITY_MATRIX capabilities against parsed SUPPORTED_SURFACE rows."""
    # 1. distributed_consensus_runtime: while not complete in capability matrix,
    #    SUPPORTED_SURFACE must not declare Distributed cluster execution Supported.
    cap = capabilities_by_id.get("distributed_consensus_runtime")
    if cap and cap.get("status") != "planned":
        row = contract.capability_by_prefix("Distributed cluster execution")
        if row is None:
            errors.append(
                "[distributed_consensus_runtime] docs/SUPPORTED_SURFACE.adoc is "
                "missing the 'Distributed cluster execution' Current Matrix row"
            )
        elif cap.get("status") != "complete" and row.normalized_tier == "supported":
            errors.append(
                "[distributed_consensus_runtime] capability is "
                f"{cap.get('status')!r} in CAPABILITY_MATRIX.toml but "
                "docs/SUPPORTED_SURFACE.adoc lists it as Supported"
            )

    # 2. mtls_identity_chain: while not complete, Security runtime in
    #    SUPPORTED_SURFACE must document mTLS and not claim Supported.
    cap = capabilities_by_id.get("mtls_identity_chain")
    if cap and cap.get("status") != "planned":
        row = contract.capability_by_prefix("Security runtime")
        if row is None:
            errors.append(
                "[mtls_identity_chain] docs/SUPPORTED_SURFACE.adoc is missing "
                "the 'Security runtime' Current Matrix row"
            )
        else:
            combined = f"{row.scope} {row.constraints}".lower()
            if "mtls" not in combined:
                errors.append(
                    "[mtls_identity_chain] 'Security runtime' row in "
                    "docs/SUPPORTED_SURFACE.adoc does not mention mTLS"
                )
            if cap.get("status") != "complete" and row.normalized_tier == "supported":
                errors.append(
                    "[mtls_identity_chain] capability is "
                    f"{cap.get('status')!r} in CAPABILITY_MATRIX.toml but "
                    "docs/SUPPORTED_SURFACE.adoc lists 'Security runtime' as Supported"
                )

    # 3. distributed_graph_engine_messaging: retired graph engines derived from
    #    SUPPORTED_SURFACE must not be marketed as production-ready in the guide.
    cap = capabilities_by_id.get("distributed_graph_engine_messaging")
    if cap and cap.get("status") != "planned":
        retired_graph = contract.retired_graph_engines()
        if not retired_graph:
            errors.append(
                "[distributed_graph_engine_messaging] docs/SUPPORTED_SURFACE.adoc "
                "has no Retired graph engine row in Current Matrix"
            )
        guide_rel = "docs/06-internals/GRAPH_ENGINES_GUIDE.adoc"
        guide_path = root / guide_rel
        if not guide_path.exists():
            errors.append(
                f"[distributed_graph_engine_messaging] drift-check document missing: {guide_rel}"
            )
        else:
            guide_text = guide_path.read_text(encoding="utf-8", errors="replace")
            guide_lower = guide_text.lower()
            for eng in retired_graph:
                if f"{eng.lower()} is production-ready" in guide_lower:
                    errors.append(
                        f"[distributed_graph_engine_messaging] {guide_rel} claims "
                        f"retired engine {eng} is production-ready"
                    )
                if eng not in guide_text or (
                    "retired" not in guide_lower and "removed" not in guide_lower
                ):
                    errors.append(
                        f"[distributed_graph_engine_messaging] {guide_rel} must "
                        f"state that {eng} is retired (per docs/SUPPORTED_SURFACE.adoc)"
                    )


def check_contract_derived_maturity(
    contract: SupportContract, root: Path, errors: list[str]
) -> None:
    """Reconcile downstream summary docs against tiers parsed from SUPPORTED_SURFACE."""
    # 1. Authority Hierarchy section must exist in SUPPORTED_SURFACE.adoc.
    if not contract.has_authority_hierarchy:
        errors.append(
            "[maturity_contract] docs/SUPPORTED_SURFACE.adoc is missing "
            "'== Authority Hierarchy'"
        )

    # 2. docs/04-operations/production-readiness.adoc — derive every tracked
    #    subject's expected tier directly from SupportContract (ADR-105 D9.3).
    pr_rel = "docs/04-operations/production-readiness.adoc"
    pr_path = root / pr_rel
    if not pr_path.exists():
        errors.append(f"[maturity_contract] missing document: {pr_rel}")
    else:
        pr_text = pr_path.read_text(encoding="utf-8", errors="replace")
        if "subordinate to" not in pr_text.lower() or "SUPPORTED_SURFACE.adoc" not in pr_text:
            errors.append(
                f"[maturity_contract] {pr_rel} must state it is subordinate to "
                "docs/SUPPORTED_SURFACE.adoc"
            )

        for forbidden in _derived_forbidden_blanket_claims(contract):
            if forbidden in pr_text:
                errors.append(
                    f"[maturity_contract] found forbidden blanket claim "
                    f"'{forbidden}' in {pr_rel} (contradicts docs/SUPPORTED_SURFACE.adoc)"
                )

        # If SWIFT and RAPTOR have different tiers in the contract, a merged
        # "**SWIFT / RAPTOR**" entry is invalid.
        swift_row = contract.engine("SWIFT")
        raptor_row = contract.engine("RAPTOR")
        if (
            swift_row is not None
            and raptor_row is not None
            and swift_row.normalized_tier != raptor_row.normalized_tier
        ):
            if "**SWIFT / RAPTOR**" in pr_text or "**RAPTOR / SWIFT**" in pr_text:
                errors.append(
                    f"[maturity_contract] {pr_rel} combines SWIFT "
                    f"({swift_row.tier}) and RAPTOR ({raptor_row.tier}) into one "
                    "bullet — their tiers differ in docs/SUPPORTED_SURFACE.adoc"
                )

        bullets = _parse_production_readiness_bullets(pr_text)
        for label, kind, lookup in PRODUCTION_READINESS_SUBJECTS:
            if kind == "engine":
                row = contract.engine(lookup)
                expected = row.normalized_tier if row is not None else None
                raw_tier = row.tier if row is not None else None
            else:
                row = contract.capability_by_prefix(lookup)
                expected = row.normalized_tier if row is not None else None
                raw_tier = row.tier if row is not None else None

            if expected is None or expected == "unknown":
                errors.append(
                    f"[maturity_contract] could not derive tier for {label!r} "
                    f"from {contract.path.name}"
                )
                continue

            if label not in bullets:
                errors.append(
                    f"[maturity_contract] {pr_rel} is missing a Current Product "
                    f"Status bullet for '**{label}**' (contract tier: {raw_tier})"
                )
                continue

            actual = _classify_bullet_tier(bullets[label])
            if actual != expected:
                errors.append(
                    f"[maturity_contract] {pr_rel} lists '**{label}**' as "
                    f"{actual!r} ({bullets[label][:60]!r}), contradicting "
                    f"docs/SUPPORTED_SURFACE.adoc tier {raw_tier!r} ({expected!r})"
                )

    # 3. docs/10-quality/TECHNICAL_DEBT.adoc — banner + derived tier anchors.
    td_rel = "docs/10-quality/TECHNICAL_DEBT.adoc"
    td_path = root / td_rel
    if not td_path.exists():
        errors.append(f"[maturity_contract] missing document: {td_rel}")
    else:
        td_text = td_path.read_text(encoding="utf-8", errors="replace")
        if "SUPPORTED_SURFACE.adoc" not in td_text or "implementation state" not in td_text.lower():
            errors.append(
                f"[maturity_contract] {td_rel} must carry the implementation-state "
                "vs SUPPORTED_SURFACE.adoc precedence banner"
            )
        tst_row = contract.capability_by_prefix("Time-series and event foundations")
        if tst_row is not None and tst_row.normalized_tier != "supported":
            expected_anchor = f"{tst_row.normalized_tier} today (see supported_surface)"
            if expected_anchor not in td_text.lower():
                errors.append(
                    f"[maturity_contract] {td_rel} is missing the derived "
                    f"'{tst_row.tier} today (see SUPPORTED_SURFACE)' anchor for "
                    "Time-series and event foundations"
                )
        if contract.has_experimental_bullet("external-table"):
            if "experimental today (see supported_surface)" not in td_text.lower():
                errors.append(
                    f"[maturity_contract] {td_rel} is missing the derived "
                    "'Experimental today (see SUPPORTED_SURFACE)' anchor for "
                    "external-table / catalog surfaces"
                )

    # 4. docs/00-product/PRD.adoc — precedence reference + derived TST/Event tier.
    prd_rel = "docs/00-product/PRD.adoc"
    prd_path = root / prd_rel
    if not prd_path.exists():
        errors.append(f"[maturity_contract] missing document: {prd_rel}")
    else:
        prd_text = prd_path.read_text(encoding="utf-8", errors="replace")
        if "SUPPORTED_SURFACE.adoc" not in prd_text:
            errors.append(
                f"[maturity_contract] {prd_rel} must reference docs/SUPPORTED_SURFACE.adoc "
                "as the support-tier authority"
            )
        tst_row = contract.capability_by_prefix("Time-series and event foundations")
        if tst_row is not None and tst_row.normalized_tier != "supported":
            expected_note = f"status today: {tst_row.normalized_tier}"
            if expected_note not in prd_text.lower():
                errors.append(
                    f"[maturity_contract] {prd_rel} is missing derived "
                    f"'status today: {tst_row.tier}' note matching SUPPORTED_SURFACE.adoc"
                )

    # 5. docs/current/VISION.adoc — must defer current-state claims to SUPPORTED_SURFACE.
    vision_rel = "docs/current/VISION.adoc"
    vision_path = root / vision_rel
    if not vision_path.exists():
        errors.append(f"[maturity_contract] missing document: {vision_rel}")
    else:
        vision_text = vision_path.read_text(encoding="utf-8", errors="replace")
        if "SUPPORTED_SURFACE.adoc" not in vision_text:
            errors.append(
                f"[maturity_contract] {vision_rel} must reference SUPPORTED_SURFACE.adoc "
                "for current-state claims"
            )


def validate_all(
    root: Path = ROOT,
    matrix_path: Path | None = None,
    contract_path: Path | None = None,
    include_static_rules: bool = True,
) -> list[str]:
    """Run capability-matrix and support-contract drift validation; return error list."""
    mpath = matrix_path if matrix_path is not None else root / "docs/_internal/roadmap/CAPABILITY_MATRIX.toml"
    cpath = contract_path if contract_path is not None else root / CONTRACT_REL

    if not mpath.exists():
        return [f"Missing matrix file: {mpath}"]
    if not cpath.exists():
        return [f"Missing support contract: {cpath}"]

    try:
        data = tomllib.loads(mpath.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        return [f"Invalid TOML in {mpath}: {exc}"]

    try:
        contract = parse_support_contract(cpath)
    except (OSError, ValueError) as exc:
        return [f"Invalid support contract {cpath} (fail-closed): {exc}"]
    errors: list[str] = []

    if "as_of_date" not in data:
        errors.append("Missing top-level key: as_of_date")
    if "capabilities" not in data or not isinstance(data["capabilities"], list):
        errors.append("Missing or invalid top-level key: capabilities")

    for idx, cap in enumerate(data.get("capabilities", []), start=1):
        cap_id = cap.get("id", f"<missing-id-{idx}>")
        status = cap.get("status")
        if status not in ALLOWED_STATUSES:
            errors.append(
                f"[{cap_id}] invalid status '{status}' (allowed: {sorted(ALLOWED_STATUSES)})"
            )

        evidence = cap.get("evidence", [])
        if not isinstance(evidence, list) or not evidence:
            errors.append(f"[{cap_id}] evidence must be a non-empty list")
            continue

        for ref in evidence:
            if not isinstance(ref, str):
                errors.append(f"[{cap_id}] evidence reference must be string: {ref!r}")
                continue
            file_path, line_no = parse_reference(ref, root=root)
            if not file_path.exists():
                errors.append(f"[{cap_id}] evidence file missing: {ref}")
                continue
            if line_no is not None:
                try:
                    line_count = len(file_path.read_text(encoding="utf-8").splitlines())
                except UnicodeDecodeError:
                    errors.append(f"[{cap_id}] evidence file not UTF-8 text: {ref}")
                    continue
                if line_no < 1 or line_no > line_count:
                    errors.append(
                        f"[{cap_id}] evidence line out of range: {ref} (max {line_count})"
                    )

    capabilities_by_id = {
        cap.get("id"): cap for cap in data.get("capabilities", []) if isinstance(cap, dict)
    }

    # Contract-derived cross-doc drift checks (ADR-105 D9.3).
    check_contract_derived_drift(capabilities_by_id, contract, root, errors)

    # Static non-tier drift checks (legacy route deprecation).
    if include_static_rules:
        for cap_id, rule in STATIC_DRIFT_RULES.items():
            cap = capabilities_by_id.get(cap_id)
            if not cap or cap.get("status") == "planned":
                continue
            for doc_rule in rule.get("doc_rules", []):
                evaluate_doc_rule(cap_id, doc_rule, errors, root=root)

    # Contract-derived maturity reconciliation (ADR-105 D9.3).
    check_contract_derived_maturity(contract, root, errors)

    # Static operational invariants (Docker compose, v3 removal, HNSW recall caveat).
    if include_static_rules:
        for rule in STATIC_OPERATIONAL_RULES:
            evaluate_doc_rule("maturity_contract", rule, errors, root=root)

    return errors


def main() -> int:
    errors = validate_all(root=ROOT, matrix_path=MATRIX_PATH)
    if errors:
        print("Capability matrix validation failed:")
        for err in errors:
            print(f"- {err}")
        return 1

    print("Capability matrix validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
