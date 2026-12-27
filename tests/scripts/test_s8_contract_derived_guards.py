#!/usr/bin/env python3
"""Unit and negative-control tests for TD-SHAPE-1 S8 (ADR-105 D9.3 & D9.4).

Covers:
  1. scripts/support_contract.py — structured parsing of docs/SUPPORTED_SURFACE.adoc.
  2. scripts/validate_capability_matrix.py — contract-derived pins (no hardcoded prose
     sentences; changing a support-contract row updates derived rules automatically).
  3. scripts/check_doc_authority.py — contract-derived rules + Rule 3b rejecting
     removed engines (SWIFT, VIPER, etc.) called "experimental" or "available".
  4. scripts/check_perf_claims.py — coverage of docs/10-quality/benchmarks and
     docs/06-internals, including negative controls for numbers with no ledger entry.

Run: python3 -m unittest discover -s tests/scripts -p test_s8_contract_derived_guards.py
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


support_contract = _load("support_contract")
validate_capability_matrix = _load("validate_capability_matrix")
check_doc_authority = _load("check_doc_authority")
check_perf_claims = _load("check_perf_claims")


MINIMAL_CONTRACT = """\
= ProximaDB Supported Surface Matrix

== Authority Hierarchy

|===
| Concern | Authority
| Product claims | This document
|===

=== Query Surfaces (which language goes where)

|===
| Surface | Language(s) | Use for | Status

| *pgwire* (PostgreSQL wire)
| ANSI *SQL*
| SQL clients
| {pgwire_tier} — SQL with transaction control
|===

== Current Matrix

|===
| Capability | Tier | Current Scope | Main Constraints

| Vector CRUD and search
| Supported
| Canonical REST v2 record operations.
| Single node.

| Federated SQL over function-backed sources
| {federated_tier}
| Function-backed sources.
| Frozen.

| Document CRUD, query, and aggregation
| {document_tier}
| WAL-backed collections.
| Convergence in progress.

| ORION graph operations
| {orion_tier}
| Node/edge CRUD and traversal.
| Projection runtime.

| Security runtime
| {security_tier}
| JWT, API key, and mTLS identity are wired.
| Revocation checking pending.

| PULSAR and QUASAR graph engine names
| Retired / Not supported
| Removed.
| Use ORION.

| Distributed cluster execution
| {cluster_tier}
| Reworded Raft consensus description without pinned legacy prose.
| Frozen.

| Time-series and event foundations
| {tst_tier}
| TST and Event sourcing.
| Packaging in progress.
|===

== Storage Engine Matrix (canonical inventory)

|===
| Engine | Tier | Purpose & wiring | Constraints / notes

| SST
| Supported
| Default engine.
| Safe default.

| VIPER
| Removed
| Wire value retained; factory rejects it.
| Do not reference except as removed.

| HELIX
| {helix_tier}
| Spatial-locality vector storage.
| Check recall first.

| NOVA
| {nova_tier}
| Columnar analytics engine.
| Known gaps.

| SWIFT
| {swift_tier}
| Wire value retained; factory rejects it.
| Do not reference except as retired.

| RAPTOR
| {raptor_tier}
| Experimental research engine.
| Do not market.

| ORION
| Beta
| Graph modality engine.
| Rebuildable projection.
|===

== Experimental in the current release (do not market as implemented)

* External-table execution (Iceberg / Delta / Hudi).
* Arrow Flight / gRPC service multiplexing as a customer-facing transport.
"""


def _render_contract(**overrides: str) -> str:
    defaults = {
        "pgwire_tier": "Beta",
        "federated_tier": "Beta",
        "document_tier": "Beta",
        "orion_tier": "Beta",
        "security_tier": "Beta",
        "cluster_tier": "Experimental",
        "tst_tier": "Beta",
        "helix_tier": "Experimental",
        "nova_tier": "Beta",
        "swift_tier": "Removed",
        "raptor_tier": "Experimental",
    }
    defaults.update(overrides)
    return MINIMAL_CONTRACT.format(**defaults)


def _write_temp_capability_repo(
    root: Path,
    *,
    contract_overrides: dict[str, str] | None = None,
    prod_readiness_helix_line: str = "* **HELIX** - ⚠️ Experimental",
    prod_readiness_swift_line: str = "* **SWIFT** - ❌ Removed",
    tst_anchor_tier: str = "Beta",
) -> None:
    (root / "docs/_internal/roadmap").mkdir(parents=True, exist_ok=True)
    (root / "docs/04-operations").mkdir(parents=True, exist_ok=True)
    (root / "docs/06-internals").mkdir(parents=True, exist_ok=True)
    (root / "docs/10-quality").mkdir(parents=True, exist_ok=True)
    (root / "docs/00-product").mkdir(parents=True, exist_ok=True)
    (root / "docs/current").mkdir(parents=True, exist_ok=True)

    (root / "docs/SUPPORTED_SURFACE.adoc").write_text(
        _render_contract(**(contract_overrides or {})), encoding="utf-8"
    )
    (root / "docs/06-internals/GRAPH_ENGINES_GUIDE.adoc").write_text(
        "ORION is the only graph runtime. PULSAR and QUASAR are retired.\n",
        encoding="utf-8",
    )
    (root / "docs/04-operations/production-readiness.adoc").write_text(
        f"""\
= Production Readiness

== Current Product Status

This status summary is subordinate to docs/SUPPORTED_SURFACE.adoc.

* **SST** - ✅ Supported storage engine.
* **NOVA** - 🟡 Beta alternate vector engine.
{prod_readiness_helix_line}
* **RAPTOR** - ⚠️ Experimental research engine.
{prod_readiness_swift_line}
* **VIPER** - ❌ Removed engine.
* **ORION graph operations** - 🟡 Beta.
* **Federated SQL** - 🟡 Beta.
* **Document CRUD/query/aggregation** - 🟡 Beta.
* **Security runtime** - 🟡 Beta.
* **Distributed cluster execution** - ⚠️ Experimental.
* **PULSAR / QUASAR** - ❌ Retired names.
""",
        encoding="utf-8",
    )
    (root / "docs/10-quality/TECHNICAL_DEBT.adoc").write_text(
        f"""\
= Technical Debt Register

This register tracks implementation state; SUPPORTED_SURFACE.adoc wins.
External catalogs are _Experimental today (see SUPPORTED_SURFACE)_.
TST/Event are _{tst_anchor_tier} today (see SUPPORTED_SURFACE)_.
""",
        encoding="utf-8",
    )
    (root / "docs/00-product/PRD.adoc").write_text(
        f"""\
= PRD

Authority: docs/SUPPORTED_SURFACE.adoc.
TST and Event (status today: {tst_anchor_tier}).
""",
        encoding="utf-8",
    )
    (root / "docs/current/VISION.adoc").write_text(
        "= Vision\n\nWhat may be claimed today is decided by SUPPORTED_SURFACE.adoc.\n",
        encoding="utf-8",
    )
    (root / "docs/_internal/roadmap/CAPABILITY_MATRIX.toml").write_text(
        """\
as_of_date = "2026-12-25"

[[capabilities]]
id = "distributed_consensus_runtime"
status = "partial"
evidence = ["docs/SUPPORTED_SURFACE.adoc:1"]

[[capabilities]]
id = "mtls_identity_chain"
status = "partial"
evidence = ["docs/SUPPORTED_SURFACE.adoc:1"]

[[capabilities]]
id = "distributed_graph_engine_messaging"
status = "complete"
evidence = ["docs/06-internals/GRAPH_ENGINES_GUIDE.adoc:1"]
""",
        encoding="utf-8",
    )


class SupportContractParserTests(unittest.TestCase):
    def test_parses_live_support_contract(self):
        # Structure only. Which tier a row has is the contract's to say: a test
        # that pinned it here would need an edit at every legitimate tier change.
        c = support_contract.parse_support_contract()
        self.assertTrue(c.has_authority_hierarchy)
        self.assertTrue(c.engines)
        self.assertTrue(c.capabilities)
        self.assertTrue(c.query_surfaces)
        self.assertTrue(c.experimental_bullets)
        names = [e.canonical_name for e in c.engines]
        self.assertEqual(len(names), len(set(names)), names)
        self.assertIn("SST", names)
        for row in list(c.engines) + list(c.capabilities) + list(c.query_surfaces):
            self.assertNotEqual(row.normalized_tier, "unknown", row)
        self.assertNotEqual(c.pgwire_tier(), "unknown")

    def test_missing_experimental_section_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            contract_path = Path(tmp) / "docs/SUPPORTED_SURFACE.adoc"
            contract_path.parent.mkdir(parents=True, exist_ok=True)
            rendered = _render_contract()
            self.assertIn("== Experimental in the current release", rendered)
            contract_path.write_text(
                rendered.replace(
                    "== Experimental in the current release", "== Something else"
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as ctx:
                support_contract.parse_support_contract(contract_path)
            self.assertIn("Experimental in the current release", str(ctx.exception))

    def test_unreadable_engine_tier_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            contract_path = Path(tmp) / "docs/SUPPORTED_SURFACE.adoc"
            contract_path.parent.mkdir(parents=True, exist_ok=True)
            # A typo must not drop the engine out of every rule.
            contract_path.write_text(
                _render_contract(swift_tier="Gone"), encoding="utf-8"
            )
            with self.assertRaises(ValueError) as ctx:
                support_contract.parse_support_contract(contract_path)
            self.assertIn("unreadable tier", str(ctx.exception))
            # A tier named after another word is not read by substring.
            contract_path.write_text(
                _render_contract(nova_tier="Formerly Beta; now Experimental"),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                support_contract.parse_support_contract(contract_path)

    def test_duplicate_engine_row_and_comment_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            contract_path = Path(tmp) / "docs/SUPPORTED_SURFACE.adoc"
            contract_path.parent.mkdir(parents=True, exist_ok=True)
            rendered = _render_contract()
            row = "| SWIFT\n| Removed\n"
            self.assertIn(row, rendered)
            # A commented-out row is not a row.
            commented = rendered.replace(
                row,
                "////\n| SWIFT\n| Experimental\n| x\n| y\n////\n\n" + row,
            )
            contract_path.write_text(commented, encoding="utf-8")
            c = support_contract.parse_support_contract(contract_path)
            self.assertEqual(c.engine("SWIFT").normalized_tier, "removed")
            # The same row twice is an error, not "first row wins".
            doubled = rendered.replace(
                row, "| SWIFT\n| Experimental\n| x\n| y\n\n" + row
            )
            contract_path.write_text(doubled, encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                support_contract.parse_support_contract(contract_path)
            self.assertIn("two rows", str(ctx.exception))

    def test_trailing_pipe_cells_are_stripped_cleanly(self):
        tables = support_contract._parse_asciidoc_tables(
            [
                "|===",
                "| Engine | Tier |",
                "| SST | Supported |",
                "| SWIFT | Removed |",
                "|===",
            ]
        )
        self.assertEqual(len(tables), 1)
        headers, rows = tables[0]
        self.assertEqual(headers, ["Engine", "Tier"])
        self.assertEqual(rows, [["SST", "Supported"], ["SWIFT", "Removed"]])

    def test_bare_empty_pipe_cell_is_preserved(self):
        self.assertEqual(support_contract._split_pipe_row("|"), [""])
        self.assertEqual(support_contract._split_pipe_row("|   "), [""])
        tables = support_contract._parse_asciidoc_tables(
            [
                "|===",
                "| Engine | Notes",
                "| SST",
                "|",
                "|===",
            ]
        )
        self.assertEqual(tables, [(["Engine", "Notes"], [["SST", ""]])])

    def test_unclosed_table_in_code_block_does_not_swallow_prose(self):
        lines = [
            "[source,asciidoc]",
            "----",
            "|===",
            "| Example only",
            "----",
            "Normal prose line after code block.",
        ]
        row_map = support_contract.build_asciidoc_table_row_map(lines)
        self.assertNotIn(5, row_map)

    def test_misaligned_table_cells_raise_value_error(self):
        with self.assertRaises(ValueError) as ctx:
            support_contract._parse_asciidoc_tables(
                [
                    "|===",
                    "| Engine | Tier | Purpose | Notes",
                    "| SST | Supported | Default | Safe",
                    "| SWIFT | Removed | Missing fourth cell",
                    "|===",
                ]
            )
        self.assertIn("not a multiple of 4", str(ctx.exception))

    def test_missing_or_renamed_section_heading_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            contract_path = root / "docs/SUPPORTED_SURFACE.adoc"
            contract_path.parent.mkdir(parents=True, exist_ok=True)
            # Rename 'Storage Engine Matrix' so the engine table is absent.
            broken = _render_contract().replace(
                "== Storage Engine Matrix (canonical inventory)",
                "== Renamed Engine Inventory",
            )
            contract_path.write_text(broken, encoding="utf-8")

            with self.assertRaises(ValueError) as ctx:
                support_contract.parse_support_contract(contract_path)
            self.assertIn("Storage Engine Matrix", str(ctx.exception))

            # check_doc_authority fails closed (non-empty violations).
            doc_violations, _ = check_doc_authority.run_check(
                root=root, contract_path=contract_path
            )
            self.assertTrue(
                any("fail-closed" in v for v in doc_violations), doc_violations
            )

            # validate_capability_matrix fails closed too.
            _write_temp_capability_repo(root)
            contract_path.write_text(broken, encoding="utf-8")
            cap_errors = validate_capability_matrix.validate_all(
                root=root, contract_path=contract_path, include_static_rules=False
            )
            self.assertTrue(
                any("fail-closed" in e for e in cap_errors), cap_errors
            )


class CapabilityMatrixContractDerivedTests(unittest.TestCase):
    def test_changing_support_contract_row_needs_no_guard_edit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Baseline passes with reworded scope prose (no literal sentence pins).
            _write_temp_capability_repo(root)
            errs = validate_capability_matrix.validate_all(
                root=root, include_static_rules=False
            )
            self.assertEqual(errs, [], f"Expected baseline clean, got: {errs}")

            # Change HELIX row in SUPPORTED_SURFACE.adoc from Experimental -> Beta
            # without updating production-readiness.adoc -> guard FAILS automatically.
            _write_temp_capability_repo(
                root,
                contract_overrides={"helix_tier": "Beta"},
                prod_readiness_helix_line="* **HELIX** - ⚠️ Experimental",
            )
            errs = validate_capability_matrix.validate_all(
                root=root, include_static_rules=False
            )
            self.assertTrue(
                any("HELIX" in e and "Beta" in e for e in errs),
                f"Expected derived HELIX mismatch error, got: {errs}",
            )

            # Update production-readiness.adoc to match the new contract row ->
            # guard PASSES with ZERO edits to validate_capability_matrix.py!
            _write_temp_capability_repo(
                root,
                contract_overrides={"helix_tier": "Beta"},
                prod_readiness_helix_line="* **HELIX** - 🟡 Beta",
            )
            errs = validate_capability_matrix.validate_all(
                root=root, include_static_rules=False
            )
            self.assertEqual(
                errs, [], f"Expected clean pass after matching contract change, got: {errs}"
            )

    def test_calling_removed_swift_experimental_in_prod_readiness_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_temp_capability_repo(
                root,
                prod_readiness_swift_line="* **SWIFT** - ⚠️ Experimental",
            )
            errs = validate_capability_matrix.validate_all(
                root=root, include_static_rules=False
            )
            self.assertTrue(
                any("SWIFT" in e and "Removed" in e for e in errs),
                f"Expected SWIFT tier mismatch error, got: {errs}",
            )

    def test_forbidden_blanket_claims_derive_from_contract_tiers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_temp_capability_repo(root)
            pr_path = root / "docs/04-operations/production-readiness.adoc"
            base = pr_path.read_text(encoding="utf-8")

            # While ORION graph operations is Beta, "**ORION** - ✅ Production Ready" fails.
            pr_path.write_text(base + "\n* **ORION** - ✅ Production Ready\n", encoding="utf-8")
            errs = validate_capability_matrix.validate_all(
                root=root, include_static_rules=False
            )
            self.assertTrue(
                any("**ORION** - ✅ Production Ready" in e for e in errs), errs
            )

            # Promote ORION graph operations -> Supported in SUPPORTED_SURFACE.adoc:
            # the blanket claim is no longer forbidden without editing the guard!
            _write_temp_capability_repo(
                root, contract_overrides={"orion_tier": "Supported"}
            )
            pr_text = pr_path.read_text(encoding="utf-8").replace(
                "* **ORION graph operations** - 🟡 Beta.",
                "* **ORION graph operations** - ✅ Supported.",
            )
            pr_path.write_text(
                pr_text + "\n* **ORION** - ✅ Production Ready\n", encoding="utf-8"
            )
            errs = validate_capability_matrix.validate_all(
                root=root, include_static_rules=False
            )
            self.assertEqual(errs, [], f"Expected clean pass after ORION promotion: {errs}")

    def test_classify_bullet_tier_uses_earliest_match_offset_and_handles_negation(self):
        self.assertEqual(
            validate_capability_matrix._classify_bullet_tier(
                "⚠️ Experimental, soon to be removed"
            ),
            "experimental",
        )
        self.assertEqual(
            validate_capability_matrix._classify_bullet_tier(
                "❌ Removed (formerly experimental)"
            ),
            "removed",
        )
        self.assertEqual(
            validate_capability_matrix._classify_bullet_tier("❌ Not supported"),
            "not_supported",
        )
        self.assertEqual(
            validate_capability_matrix._classify_bullet_tier("⚠️ Not production ready"),
            "not_supported",
        )
        self.assertEqual(
            validate_capability_matrix._classify_bullet_tier("Not implemented"),
            "not_supported",
        )
        self.assertEqual(
            validate_capability_matrix._classify_bullet_tier("✅ Supported storage engine"),
            "supported",
        )

    def test_negated_supported_claim_for_supported_engine_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_temp_capability_repo(root)
            pr_path = root / "docs/04-operations/production-readiness.adoc"
            pr_path.write_text(
                pr_path.read_text(encoding="utf-8").replace(
                    "* **SST** - ✅ Supported storage engine.",
                    "* **SST** - ❌ Not supported.",
                ),
                encoding="utf-8",
            )
            errs = validate_capability_matrix.validate_all(
                root=root, include_static_rules=False
            )
            self.assertTrue(
                any("SST" in e and "not_supported" in e for e in errs), errs
            )

    def test_live_tree_passes_capability_matrix(self):
        errs = validate_capability_matrix.validate_all(root=ROOT)
        self.assertEqual(errs, [], f"Live capability matrix failed: {errs}")


class DocAuthorityContractDerivedAndSwiftTests(unittest.TestCase):
    def _check_doc_text(
        self,
        doc_rel: str,
        doc_text: str,
        contract_overrides: dict[str, str] | None = None,
    ) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            contract_path = root / "docs/SUPPORTED_SURFACE.adoc"
            contract_path.parent.mkdir(parents=True, exist_ok=True)
            contract_path.write_text(
                _render_contract(**(contract_overrides or {})), encoding="utf-8"
            )
            target = root / doc_rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(doc_text, encoding="utf-8")
            violations, _ = check_doc_authority.run_check(
                root=root, contract_path=contract_path
            )
            return violations

    def test_negative_control_calling_swift_experimental_fails(self):
        # Every misclassification pattern is tested with an unrelated 'VIPER was removed.'
        # line in the same file AND asserts 'not experimental or available' so the
        # test cannot pass vacuously via the file-wide missing-removal-marker check.
        misclassification_cases = [
            "SWIFT is experimental and off by default.\n",
            "SWIFT (experimental) targets low-latency collections.\n",
            "**SWIFT** - Experimental engine.\n",
            "**SWIFT** - ⚠️ Experimental.\n",
            "**SWIFT** - *⚠️ Experimental* engine.\n",
            "VIPER was removed for experimental SWIFT.\n",
            "| SWIFT was removed in v1; SWIFT is experimental in v2 | ok |\n",
            "| SWIFT (removed in v1) | SWIFT is experimental in v2 |\n",
            "# Experimental Engines\n\n* **SWIFT** - fast in-memory engine.\n",
            '= Experimental Engines\n\n[cols="1,1,2",options="header"]\n.Engines\n|===\n| Engine\n| Tier\n| Notes\n| SWIFT\n| Experimental\n| Fast\n|===\n',
            "| **SWIFT** | Experimental | Fast in-memory engine |\n",
            "| **SWIFT** | ⚠️ Experimental | Fast engine |\n",
            "| **SWIFT**\n| Experimental\n| Fast in-memory engine\n",
            # Multi-line AsciiDoc table header with [cols="..."].
            '[cols="1,1,2",options="header"]\n|===\n| Engine\n| Tier\n| Notes\n\n| SWIFT\n| Experimental\n| Fast engine\n|===\n',
            # 1-column AsciiDoc tables (explicit [cols="1"] and implicit 1-col).
            '[cols="1"]\n|===\n| Engine\n| SWIFT is experimental\n|===\n',
            "|===\n| Engine\n| SWIFT is experimental\n|===\n",
            "Experimental engines include RAPTOR and SWIFT.\n",
            "Experimental engines include RAPTOR, NOVA, and SWIFT.\n",
            "RAPTOR, SWIFT, and HELIX are experimental.\n",
            "Experimental: RAPTOR, SWIFT.\n",
            "Experimental: **RAPTOR**, **SWIFT**.\n",
            "Enable SWIFT with --features experimental-engines.\n",
            "SWIFT is available for small datasets.\n",
            "SWIFT is experimental, while VIPER was removed.\n",
            "SWIFT is experimental, whereas VIPER was removed.\n",
            "VIPER was removed and SWIFT is experimental.\n",
            "VIPER was removed and the SWIFT engine is experimental.\n",
            "Use experimental SWIFT, and VIPER was removed.\n",
            "Use experimental SWIFT, and others were removed.\n",
            "Use experimental SWIFT, and they were removed.\n",
            "Use experimental SWIFT, and VIPER and CEDAR were removed.\n",
            "VIPER was removed because SWIFT is experimental.\n",
            "VIPER was removed since SWIFT is experimental.\n",
            "// SWIFT was removed in #2764\nSWIFT is experimental.\n",
            "*SWIFT* is *experimental* and off by default.\n",
            "`SWIFT` is `experimental`.\n",
            "**SWIFT**: Experimental engine.\n",
            "*SWIFT*: *Experimental* engine.\n",
            "The SWIFT engine is experimental.\n",
            "| SWIFT | In-memory | Experimental |\n",
            "| *SWIFT*\n| In-memory engine\n| *Experimental*\n",
            # Fenced AsciiDoc table: tier-before-engine order.
            "|===\n| Tier | Engine | Notes\n| *Experimental*\n| *SWIFT*\n| Fast engine\n|===\n",
            # Fenced AsciiDoc table: wrapped multi-line cell between engine and tier.
            "|===\n| Engine | Notes | Tier\n| *SWIFT*\n| Fast engine\n  with SIMD\n| *Experimental*\n|===\n",
            # Wrapped multi-line prose sentence.
            "The SWIFT engine\nis experimental and off by default.\n",
            # Bullet (and nested AsciiDoc bullet) and table row under a non-removal tier heading.
            "=== Experimental Engines\n\n* **SWIFT** - fast in-memory engine.\n",
            "=== Experimental Engines\n\n** **SWIFT** - fast in-memory engine.\n",
            "=== Experimental Engines\n\n| SWIFT | Fast in-memory engine |\n",
        ]
        for text in misclassification_cases:
            with self.subTest(text=text):
                doc_with_unrelated_removal = text + "\nVIPER was removed (ADR-093).\n"
                violations = self._check_doc_text(
                    "docs/02-guides/engines.md", doc_with_unrelated_removal
                )
                self.assertTrue(
                    any(
                        "SWIFT" in v and "not experimental or available" in v
                        for v in violations
                    ),
                    f"Expected non-vacuous SWIFT misclassification for {text!r}, got: {violations}",
                )

        # Missing-removal-marker check: mentioning SWIFT without any removal caveat fails
        # even when 'experimental' appears elsewhere in the file.
        violations = self._check_doc_text(
            "docs/02-guides/engines.md",
            "RAPTOR is experimental. Use SWIFT for small collections.\n",
        )
        self.assertTrue(
            any("SWIFT" in v and "lacks a removal caveat" in v for v in violations),
            violations,
        )

    def test_negative_control_calling_viper_available_or_experimental_fails(self):
        violations = self._check_doc_text(
            "docs/02-guides/engines.md",
            "VIPER is experimental and available for columnar workloads.\n",
        )
        self.assertTrue(
            any("VIPER" in v for v in violations),
            f"Expected VIPER violation, got: {violations}",
        )

    def test_positive_control_historical_removal_prose_for_swift_passes(self):
        prose = """\
=== Experimental Engine (RAPTOR) and the removed SWIFT engine

**RAPTOR is experimental and OFF by default.**
**SWIFT was removed on 2026-12-22 (#2764, ADR-096 §3).**
VIPER was retired (ADR-093 stage 3).

|===
| Surface | Tier
| Arrow Flight as a customer transport, RAPTOR (SWIFT was removed)
| Experimental
|===

| **SWIFT** | Removed | Supported alternative: SST |

=== Experimental Engines

* **RAPTOR** - experimental research engine.
* **SWIFT** - removed in #2764.
* VIPER, SWIFT, and CEDAR were removed.
| SWIFT | Removed in #2764 |
"""
        violations = self._check_doc_text("docs/05-concepts/storage-engines.adoc", prose)
        self.assertEqual(violations, [], f"Expected removal prose clean, got: {violations}")

        # Code-block comments (## Experimental setup) must not poison heading state.
        code_comment_doc = (
            "```bash\n## Experimental setup\necho hi\n```\n\n"
            "* SWIFT migration guide: see SST.\n\n"
            "SWIFT was removed in #2764.\n"
        )
        self.assertEqual(
            self._check_doc_text("docs/02-guides/engines.md", code_comment_doc),
            [],
        )

    def test_contract_row_change_updates_doc_authority_automatically(self):
        # 1. With HELIX = Experimental, mentioning HELIX without 'experimental' fails.
        v_exp = self._check_doc_text(
            "docs/02-guides/helix.md",
            "Use HELIX for clustered vector workloads.\n",
            contract_overrides={"helix_tier": "Experimental"},
        )
        self.assertTrue(any("HELIX" in v for v in v_exp), v_exp)

        # 2. Change HELIX -> Beta in SUPPORTED_SURFACE.adoc: the same doc now passes
        #    with NO edit to check_doc_authority.py!
        v_beta = self._check_doc_text(
            "docs/02-guides/helix.md",
            "Use HELIX for clustered vector workloads.\n",
            contract_overrides={"helix_tier": "Beta"},
        )
        self.assertEqual(v_beta, [], v_beta)

        # 3. Change RAPTOR -> Removed in SUPPORTED_SURFACE.adoc: calling RAPTOR
        #    experimental now fails automatically!
        v_rem = self._check_doc_text(
            "docs/02-guides/raptor.md",
            "RAPTOR is experimental and off by default.\n",
            contract_overrides={"raptor_tier": "Removed"},
        )
        self.assertTrue(any("RAPTOR" in v and "Removed" in v for v in v_rem), v_rem)

        # 4. Promote pgwire -> Supported in SUPPORTED_SURFACE.adoc: Rule 4 relaxes automatically.
        v_pg = self._check_doc_text(
            "docs/02-guides/sql.md",
            "pgwire supports multi-statement transactions.\n",
            contract_overrides={"pgwire_tier": "Supported"},
        )
        self.assertEqual(v_pg, [], v_pg)

    def test_stated_tier_must_match_the_contract(self):
        wrong = [
            ("docs/05-concepts/e.adoc", "|===\n| Engine\n| Tier\n\n| **NOVA**\n| Beta\n|===\n"),
            ("docs/01-quick-start/e.md", "| **NOVA** | Beta | Mixed workloads |\n"),
            ("docs/02-guides/e.md", "NOVA is a Beta engine, production-ready. RAPTOR is experimental.\n"),
            ("docs/02-guides/e.md", "NOVA is Beta and HELIX is Experimental (demoted 2026-12-24).\n"),
            ("docs/02-guides/e.md", "Choose NOVA (Beta) for mixed layouts; experimental engines exist.\n"),
            ("docs/02-guides/e.md", "NOVA is a Supported, production-ready engine. RAPTOR is experimental.\n"),
            # A page outside the narrative scope still may not state another tier.
            ("docs/04-operations/index.md", "| Mixed layout | NOVA collection | Beta; measure first |\n"),
            ("docs/10-quality/benchmarks/P.md", "SST is Supported; NOVA is Beta; RAPTOR is experimental.\n"),
            ("docs/10-quality/benchmarks/P.md", "NOVA is Beta in this benchmark.\n"),
            # Diagram labels state a tier too (both forms were live once).
            ("docs/05-concepts/e.adoc", "[mermaid]\n----\nC --> NOVA[\"NOVA (Beta)\"]\n----\nexperimental\n"),
            ("docs/01-quick-start/e.md", "```mermaid\nsubgraph E[\"(SST Supported; NOVA Beta; HELIX Experimental)\"]\n```\n"),
            ("docs/02-guides/e.md", "HELIX was demoted, NOVA is Beta. RAPTOR is experimental.\n"),
            ("docs/02-guides/e.md", "NOVA is now Beta. RAPTOR is experimental.\n"),
            ("docs/02-guides/e.md", "The NOVA storage engine remains Beta; experimental engines exist.\n"),
        ]
        for doc_rel, text in wrong:
            v = self._check_doc_text(
                doc_rel, text, contract_overrides={"nova_tier": "Experimental"}
            )
            self.assertTrue(
                any("states 'NOVA'" in x and "Experimental" in x for x in v), (text, v)
            )
            # The same page is right once the contract says Beta: no guard edit.
            if "Supported" in text.split("NOVA", 1)[1][:20]:
                continue
            v_beta = self._check_doc_text(
                doc_rel, text, contract_overrides={"nova_tier": "Beta"}
            )
            self.assertFalse(any("states 'NOVA'" in x for x in v_beta), (text, v_beta))

        right = [
            "NOVA is Experimental: measure it against SST first.\n",
            "NOVA and HELIX are Experimental.\n",
            "NOVA was Beta then; Experimental since 2026-12-26.\n",
            "NOVA (Experimental; demoted from Beta on 2026-12-26).\n",
            "NOVA is supported by the Python SDK as an experimental engine.\n",
            "HELIX and NOVA are supported as explicit opt-ins (experimental).\n",
            "NOVA (Beta until 2026-12-26, now Experimental).\n",
            "NOVA: Beta → Experimental (2026-12-26).\n",
            "Release 0.7.0 shipped NOVA (Beta); it is experimental now.\n",
            "NOVA (experimental zone-map pruning is off by default).\n",
            "NOVA: experimental quantization options exist.\n",
            "Unlike NOVA, Beta surfaces carry no SLA; experimental ones neither.\n",
        ]
        for text in right:
            v = self._check_doc_text(
                "docs/02-guides/e.md", text, contract_overrides={"nova_tier": "Experimental"}
            )
            self.assertFalse(any("states 'NOVA'" in x for x in v), (text, v))

    def test_live_tree_passes_doc_authority(self):
        violations, checked = check_doc_authority.run_check(root=ROOT)
        self.assertGreater(checked, 0)
        self.assertEqual(violations, [], f"Live doc-authority failed: {violations}")


MINIMAL_LEDGER = """\
as_of_date = "2026-12-25"

[[claims]]
id = "measured_sst_latency"
claim = "SST 4.4 ms average search latency at 97% recall@10"
metric = "search_latency_ms"
status = "measured"
asserted_in = ["docs/10-quality/benchmarks/BENCHMARKS.adoc:3"]
bench_source = "benches/test.rs"
bench_command = "cargo bench"
artifact = "docs/_internal/status/run.adoc"
hardware = "test"
date = "2026-12-25"
version = "0.7.0"

[[claims]]
id = "unverified_qps_claim"
claim = "100K+ QPS throughput"
metric = "qps"
status = "unverified"
asserted_in = ["{unverified_ref}"]
bench_source = "benches/test.rs"
"""


class PerfClaimsCoverageAndNegativeControlTests(unittest.TestCase):
    def _run_perf_fixture(
        self,
        files: dict[str, str],
        unverified_ref: str = "docs/_internal/status/run.adoc:1",
        seed_internals: bool = True,
    ) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "docs/_internal/roadmap/BENCHMARK_EVIDENCE.toml"
            ledger_path.parent.mkdir(parents=True, exist_ok=True)
            ledger_path.write_text(
                MINIMAL_LEDGER.format(unverified_ref=unverified_ref), encoding="utf-8"
            )
            (root / "docs/_internal/status").mkdir(parents=True, exist_ok=True)
            (root / "docs/_internal/status/run.adoc").write_text(
                "100K+ QPS remains unverified.\n", encoding="utf-8"
            )
            if seed_internals and not any(
                k.startswith("docs/06-internals/") for k in files
            ):
                p = root / "docs/06-internals/index.md"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("# Internals\n", encoding="utf-8")
            for rel_p, content in files.items():
                p = root / rel_p
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")
            errors, _, _, _ = check_perf_claims.run_check(
                root=root, ledger_path=ledger_path
            )
            return errors

    def test_negative_control_unbacked_number_in_benchmarks_turns_guard_red(self):
        errors = self._run_perf_fixture(
            {
                "docs/10-quality/benchmarks/BENCHMARKS.adoc": (
                    "= Benchmarks\n\n"
                    "|SST|4.4 ms average; 97% recall@10|`measured_sst_latency`\n"
                ),
                "docs/10-quality/benchmarks/NEW_RESULTS.md": (
                    "# New Results\n\n"
                    "Our engine achieves 5,000 QPS at 1.2 ms p99 latency.\n"
                ),
            }
        )
        self.assertTrue(
            any("NEW_RESULTS.md:3" in e and "unbacked" in e for e in errors),
            f"Expected unbacked-number error in docs/10-quality/benchmarks, got: {errors}",
        )

    def test_negative_control_unbacked_number_in_internals_turns_guard_red(self):
        errors = self._run_perf_fixture(
            {
                "docs/10-quality/benchmarks/BENCHMARKS.adoc": (
                    "= Benchmarks\n\n"
                    "|SST|4.4 ms average; 97% recall@10|`measured_sst_latency`\n"
                ),
                "docs/06-internals/deep-dives/custom-engine.adoc": (
                    "= Custom Engine\n\n"
                    "Delivers <1ms search latency and 10x faster scans with 99% recall@10.\n"
                ),
            }
        )
        self.assertTrue(
            any("custom-engine.adoc:3" in e and "unbacked" in e for e in errors),
            f"Expected unbacked-number error in docs/06-internals, got: {errors}",
        )

    def test_negative_control_citing_unverified_or_fake_id_still_fails(self):
        errors = self._run_perf_fixture(
            {
                "docs/10-quality/benchmarks/BENCHMARKS.adoc": (
                    "= Benchmarks\n\n"
                    "|SST|4.4 ms average; 97% recall@10|`measured_sst_latency`\n\n"
                    "|Fake|100K+ QPS|`unverified_qps_claim`\n\n"
                    "|Ghost|2.5 ms|`nonexistent_claim_id`\n"
                ),
            }
        )
        self.assertTrue(any("BENCHMARKS.adoc:5" in e for e in errors), errors)
        self.assertTrue(any("BENCHMARKS.adoc:7" in e for e in errors), errors)

    def test_negative_control_unverified_ledger_ref_into_benchmarks_or_internals_fails(self):
        for target_ref in (
            "docs/10-quality/benchmarks/EXTRA.adoc:1",
            "docs/06-internals/notes.adoc:1",
        ):
            with self.subTest(target_ref=target_ref):
                errors = self._run_perf_fixture(
                    {
                        "docs/10-quality/benchmarks/BENCHMARKS.adoc": (
                            "= Benchmarks\n\n"
                            "|SST|4.4 ms average; 97% recall@10|`measured_sst_latency`\n"
                        ),
                        target_ref.split(":")[0]: "Target throughput: 100K+ QPS.\n",
                    },
                    unverified_ref=target_ref,
                )
                self.assertTrue(
                    any("unverified_qps_claim" in e and "only measured claims" in e for e in errors),
                    f"Expected MEASURED-ONLY failure for {target_ref}, got: {errors}",
                )

    def test_positive_control_measured_citation_and_superseded_banner_pass(self):
        errors = self._run_perf_fixture(
            {
                "docs/10-quality/benchmarks/BENCHMARKS.adoc": (
                    "= Benchmarks\n\n"
                    "|SST|4.4 ms average; 97% recall@10|`measured_sst_latency`\n\n"
                    "== What this page no longer carries\n\n"
                    "* Removed old 5,000 QPS headline.\n"
                ),
                "docs/06-internals/storage/OLD_DESIGN.adoc": (
                    "= Old Design\n\n"
                    "WARNING: *Superseded 2026-12-22.* Replaced by ADR-094.\n\n"
                    "Old historical projection: 50x faster.\n"
                ),
                "docs/06-internals/deep-dives/live.adoc": (
                    "= Live Internals\n\n"
                    "Measured latency is 4.4 ms (`measured_sst_latency`).\n"
                ),
            }
        )
        self.assertEqual(errors, [], f"Expected clean pass, got: {errors}")

    def test_live_section_after_removal_audit_section_still_enforced(self):
        errors = self._run_perf_fixture(
            {
                "docs/10-quality/benchmarks/BENCHMARKS.adoc": (
                    "= Benchmarks\n\n"
                    "|SST|4.4 ms average; 97% recall@10|`measured_sst_latency`\n\n"
                    "== What this page no longer carries\n\n"
                    "* Old 5,000 QPS claim.\n\n"
                    "== Live Results\n\n"
                    "Now achieves 8,000 QPS!\n"
                ),
            }
        )
        self.assertTrue(
            any("BENCHMARKS.adoc:11" in e and "unbacked" in e for e in errors),
            f"Expected live section after removal audit to fail, got: {errors}",
        )

    def test_negative_control_adjacent_bullet_cannot_borrow_measured_id(self):
        errors = self._run_perf_fixture(
            {
                "docs/10-quality/benchmarks/BENCHMARKS.adoc": (
                    "= Benchmarks\n\n"
                    "|SST|4.4 ms average; 97% recall@10|`measured_sst_latency`\n"
                ),
                "docs/06-internals/bullets.adoc": (
                    "= Bullets\n\n"
                    "* SST latency is 4.4 ms (`measured_sst_latency`).\n"
                    "* NOVA latency is 1.2 ms.\n"
                    "** Nested SST latency is 4.4 ms (`measured_sst_latency`).\n"
                    "** Nested NOVA latency is 1.3 ms.\n"
                    ".. Ordered SST latency is 4.4 ms (`measured_sst_latency`).\n"
                    ".. Ordered NOVA latency is 1.4 ms.\n"
                ),
            }
        )
        self.assertTrue(any("bullets.adoc:4" in e and "unbacked" in e for e in errors), errors)
        self.assertTrue(any("bullets.adoc:6" in e and "unbacked" in e for e in errors), errors)
        self.assertTrue(any("bullets.adoc:8" in e and "unbacked" in e for e in errors), errors)

    def test_negative_control_wrapped_asciidoc_table_cell_cannot_borrow_previous_or_next_row(self):
        errors = self._run_perf_fixture(
            {
                "docs/10-quality/benchmarks/BENCHMARKS.adoc": (
                    "= Benchmarks\n\n"
                    "|SST|4.4 ms average; 97% recall@10|`measured_sst_latency`\n"
                ),
                "docs/06-internals/table.adoc": (
                    "= Table\n\n"
                    "|===\n"
                    "| Engine | Latency | Evidence\n"
                    "| SST | 4.4 ms | `measured_sst_latency`\n"
                    "| NOVA\n"
                    "| Measured\n"
                    "1.2 ms average\n"
                    "| none\n"
                    "|===\n"
                ),
                # Single-line unbacked row + wrapped continuation line followed by a backed row:
                # the continuation line MUST stay in the unbacked row and fail!
                "docs/06-internals/table_singleline_wrap_neg.adoc": (
                    "= Single-line Wrap Negative\n\n"
                    "|===\n"
                    "| Engine | Latency | Evidence\n"
                    "| NOVA | unmeasured | none\n"
                    "plus 1.2 ms overhead\n"
                    "| SST | 4.4 ms | `measured_sst_latency`\n"
                    "|===\n"
                ),
                # Single-line backed row + wrapped continuation line followed by an unbacked row:
                # the backed row's continuation line MUST pass, while the unbacked next row fails!
                "docs/06-internals/table_singleline_wrap_pos.adoc": (
                    "= Single-line Wrap Positive\n\n"
                    "|===\n"
                    "| Engine | Latency | Evidence\n"
                    "| SST | 4.4 ms | `measured_sst_latency`\n"
                    "with 7.3 ms p99\n"
                    "| NOVA | 2.1 ms | none\n"
                    "|===\n"
                ),
            }
        )
        self.assertTrue(any("table.adoc:8" in e and "unbacked" in e for e in errors), errors)
        self.assertTrue(
            any("table_singleline_wrap_neg.adoc:6" in e and "unbacked" in e for e in errors),
            errors,
        )
        self.assertFalse(
            any("table_singleline_wrap_pos.adoc:6" in e for e in errors),
            f"Backed row continuation line should pass, got: {errors}",
        )
        self.assertTrue(
            any("table_singleline_wrap_pos.adoc:7" in e and "unbacked" in e for e in errors),
            errors,
        )

    def test_negative_control_unverified_id_not_masked_by_measured_id_on_same_line(self):
        errors = self._run_perf_fixture(
            {
                "docs/10-quality/benchmarks/BENCHMARKS.adoc": (
                    "= Benchmarks\n\n"
                    "|SST|4.4 ms average; 97% recall@10|`measured_sst_latency`\n"
                ),
                "docs/06-internals/mixed_ids.adoc": (
                    "= Mixed IDs\n\n"
                    "Achieves 100K QPS (`unverified_qps_claim`; compare `measured_sst_latency`).\n"
                ),
            }
        )
        self.assertTrue(
            any("mixed_ids.adoc:3" in e and "unbacked" in e for e in errors),
            f"Expected unverified ID alongside measured ID to fail, got: {errors}",
        )

    def test_negative_control_extended_perf_patterns_and_fail_closed_zero_docs(self):
        errors = self._run_perf_fixture(
            {
                "docs/10-quality/benchmarks/BENCHMARKS.adoc": (
                    "= Benchmarks\n\n"
                    "|SST|4.4 ms average; 97% recall@10|`measured_sst_latency`\n"
                ),
                "docs/06-internals/patterns.adoc": (
                    "= Patterns\n\n"
                    "Delivers recall@10 0.995 on unmeasured data.\n\n"
                    "Sparse layout gives 70% memory reduction.\n\n"
                    "Sustains 200K queries per second.\n"
                ),
            }
        )
        self.assertTrue(any("patterns.adoc:3" in e for e in errors), errors)
        self.assertTrue(any("patterns.adoc:5" in e for e in errors), errors)
        self.assertTrue(any("patterns.adoc:7" in e for e in errors), errors)

        # Fail closed when scan_dirs finds zero docs.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "docs/_internal/roadmap/BENCHMARK_EVIDENCE.toml"
            ledger_path.parent.mkdir(parents=True, exist_ok=True)
            ledger_path.write_text(
                MINIMAL_LEDGER.format(unverified_ref="docs/_internal/status/run.adoc:1"),
                encoding="utf-8",
            )
            (root / "docs/_internal/status").mkdir(parents=True, exist_ok=True)
            (root / "docs/_internal/status/run.adoc").write_text(
                "100K+ QPS\n", encoding="utf-8"
            )
            (root / "docs/10-quality/benchmarks").mkdir(parents=True, exist_ok=True)
            zero_errors, _, _, scanned = check_perf_claims.run_check(
                root=root,
                ledger_path=ledger_path,
                scan_dirs=("docs/nonexistent_dir",),
            )
            self.assertEqual(scanned, 0)
            self.assertTrue(
                any("Fail-closed: scanned 0 docs" in e for e in zero_errors),
                zero_errors,
            )

        # Fail closed per scan_dir even when another scan_dir has docs.
        per_dir_errors = self._run_perf_fixture(
            {
                "docs/10-quality/benchmarks/BENCHMARKS.adoc": (
                    "= Benchmarks\n\n"
                    "|SST|4.4 ms average; 97% recall@10|`measured_sst_latency`\n"
                ),
            },
            seed_internals=False,
        )
        self.assertTrue(
            any("Fail-closed: scanned 0 docs" in e and "docs/06-internals" in e for e in per_dir_errors),
            per_dir_errors,
        )

    def test_single_column_asciidoc_tables_explicit_and_implicit(self):
        errors = self._run_perf_fixture(
            {
                "docs/10-quality/benchmarks/BENCHMARKS.adoc": (
                    "= Benchmarks\n\n"
                    "|SST|4.4 ms average; 97% recall@10|`measured_sst_latency`\n"
                ),
                "docs/06-internals/one_col_explicit.adoc": (
                    "= Explicit 1-Col\n\n"
                    '[cols="1"]\n'
                    "|===\n"
                    "| Notes\n"
                    "| SST 4.4 ms (`measured_sst_latency`)\n"
                    "| NOVA 1.2 ms\n"
                    "|===\n"
                ),
                "docs/06-internals/one_col_implicit.adoc": (
                    "= Implicit 1-Col\n\n"
                    "|===\n"
                    "| Notes\n"
                    "| SST 4.4 ms (`measured_sst_latency`)\n"
                    "| NOVA 1.3 ms\n"
                    "|===\n"
                ),
            }
        )
        self.assertFalse(any("one_col_explicit.adoc:6" in e for e in errors), errors)
        self.assertTrue(any("one_col_explicit.adoc:7" in e and "unbacked" in e for e in errors), errors)
        self.assertFalse(any("one_col_implicit.adoc:5" in e for e in errors), errors)
        self.assertTrue(any("one_col_implicit.adoc:6" in e and "unbacked" in e for e in errors), errors)

    def test_multiline_asciidoc_table_header_row_grouping(self):
        errors = self._run_perf_fixture(
            {
                "docs/10-quality/benchmarks/BENCHMARKS.adoc": (
                    "= Benchmarks\n\n"
                    "|SST|4.4 ms average; 97% recall@10|`measured_sst_latency`\n"
                ),
                "docs/06-internals/ml_header.adoc": (
                    "= Multi-line Header Table\n\n"
                    '[cols="1,1,2",options="header"]\n'
                    "|===\n"
                    "| Engine\n"
                    "| Latency\n"
                    "| Evidence\n\n"
                    "| SST\n"
                    "| 4.4 ms\n"
                    "| `measured_sst_latency`\n\n"
                    "| Mix\n"
                    "| 4.4 ms (`measured_sst_latency`)\n"
                    "| `unverified_qps_claim`\n\n"
                    "| NOVA\n"
                    "| 1.2 ms\n"
                    "| none\n"
                    "|===\n"
                ),
            }
        )
        # Row 1 (SST, line 10) is backed by `measured_sst_latency` on line 11 -> PASSES.
        self.assertFalse(
            any("ml_header.adoc:10" in e for e in errors),
            f"Backed multi-line-header row should pass, got: {errors}",
        )
        # Row 2 (Mix, line 14) carries `unverified_qps_claim` in cell 3 -> FAILS.
        self.assertTrue(
            any("ml_header.adoc:14" in e and "unbacked" in e for e in errors),
            f"Mixed measured+unverified multi-line-header row should fail, got: {errors}",
        )
        # Row 3 (NOVA, line 18) is unbacked -> FAILS.
        self.assertTrue(
            any("ml_header.adoc:18" in e and "unbacked" in e for e in errors),
            f"Unbacked multi-line-header row should fail, got: {errors}",
        )

    def test_negative_control_prose_cannot_borrow_measured_id_across_code_block_or_h1(self):
        errors = self._run_perf_fixture(
            {
                "docs/10-quality/benchmarks/BENCHMARKS.adoc": (
                    "= Benchmarks\n\n"
                    "|SST|4.4 ms average; 97% recall@10|`measured_sst_latency`\n"
                ),
                "docs/06-internals/boundaries.md": (
                    "# Heading (`measured_sst_latency`)\n"
                    "Achieves 1.2 ms latency.\n\n"
                    "```rust\n"
                    "// measured_sst_latency\n"
                    "```\n"
                    "Achieves 2.3 ms latency.\n"
                ),
                "docs/06-internals/boundaries.adoc": (
                    "= Heading (`measured_sst_latency`)\n"
                    "Achieves 3.4 ms latency.\n\n"
                    "[source,rust]\n"
                    "----\n"
                    "// measured_sst_latency\n"
                    "----\n"
                    "Achieves 4.5 ms latency.\n\n"
                    "// measured_sst_latency\n"
                    "Achieves 5.6 ms latency.\n\n"
                    "== Achieves 6.7 ms latency\n"
                    "Backed below (`measured_sst_latency`).\n"
                ),
                "docs/06-internals/live_headings.md": (
                    "# Achieves 7.8 ms latency\n"
                    "Backed below (`measured_sst_latency`).\n\n"
                    "## Achieves 8.9 ms latency\n"
                    "Backed below (`measured_sst_latency`).\n\n"
                    "## What was here, and why it was removed\n"
                    "Old 5,000 QPS claim.\n"
                    "# Live Section\n"
                    "New 8,000 QPS claim.\n\n"
                    "* Measured (`measured_sst_latency`).\n"
                    "> Achieves 1.2 ms.\n"
                ),
                "docs/06-internals/literal_block.adoc": (
                    "= Literal Block\n\n"
                    "....\n"
                    "measured_sst_latency\n"
                    "....\n"
                    "Achieves 1.2 ms.\n\n"
                    "....\n"
                    "|===\n"
                    "| Col1 | Col2\n"
                    "| measured_sst_latency | foo\n"
                    "....\n"
                    "Achieves 2.3 ms.\n\n"
                    "|===\n"
                    "| Engine | Latency\n"
                    "| NOVA\n"
                    "// TODO: measure like measured_sst_latency\n"
                    "| 3.4 ms\n"
                    "|===\n"
                ),
            }
        )
        self.assertTrue(any("boundaries.md:2" in e and "unbacked" in e for e in errors), errors)
        self.assertTrue(any("boundaries.md:7" in e and "unbacked" in e for e in errors), errors)
        self.assertTrue(any("boundaries.adoc:2" in e and "unbacked" in e for e in errors), errors)
        self.assertTrue(any("boundaries.adoc:8" in e and "unbacked" in e for e in errors), errors)
        self.assertTrue(any("boundaries.adoc:11" in e and "unbacked" in e for e in errors), errors)
        self.assertTrue(any("boundaries.adoc:13" in e and "unbacked" in e for e in errors), errors)
        self.assertTrue(any("live_headings.md:1" in e and "unbacked" in e for e in errors), errors)
        self.assertTrue(any("live_headings.md:4" in e and "unbacked" in e for e in errors), errors)
        self.assertTrue(any("live_headings.md:10" in e and "unbacked" in e for e in errors), errors)
        self.assertTrue(any("live_headings.md:13" in e and "unbacked" in e for e in errors), errors)
        self.assertTrue(any("literal_block.adoc:6" in e and "unbacked" in e for e in errors), errors)
        self.assertTrue(any("literal_block.adoc:13" in e and "unbacked" in e for e in errors), errors)
        self.assertTrue(any("literal_block.adoc:19" in e and "unbacked" in e for e in errors), errors)

    def test_live_tree_passes_perf_claims(self):
        errors, refs, claims, scanned = check_perf_claims.run_check(root=ROOT)
        self.assertGreater(refs, 0)
        self.assertGreater(claims, 0)
        self.assertGreater(scanned, 0)
        self.assertEqual(errors, [], f"Live perf-claims check failed: {errors}")


if __name__ == "__main__":
    unittest.main()
