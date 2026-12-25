"""Pins for the rules check_td_adr_unique.py gained in the ADR-098 reconciliation.

Each test builds a throwaway register (legacy table, archive, per-file dir, ADR dir)
and points the module at it, so the real docs tree is never read or written.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load():
    spec = importlib.util.spec_from_file_location("ctau", ROOT / "scripts" / "check_td_adr_unique.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RegisterFixture(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.td_dir = base / "td"
        self.adr_dir = base / "adr"
        self.td_dir.mkdir()
        self.adr_dir.mkdir()
        self.table = base / "TECHNICAL_DEBT.adoc"
        self.table.write_text("| TD-LIVE-1 | live row | HIGH | Open\n", encoding="utf-8")
        (base / "TECHNICAL_DEBT_CLOSED_2026_06_24.adoc").write_text(
            "| TD-007 | archived | Mar 2026 | done\n", encoding="utf-8"
        )
        self.mod = load()
        self.mod.TD_DIR, self.mod.TD_TABLE = self.td_dir, self.table
        self.mod.ADR_DIR, self.mod.ADR_README = self.adr_dir, self.adr_dir / "README.adoc"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def td(self, name: str, heading: str) -> None:
        (self.td_dir / name).write_text(heading + "\n\n|===\n| Status | Open\n|===\n", encoding="utf-8")

    def run_main(self) -> tuple[int, str]:
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            with unittest.mock.patch("sys.argv", ["check_td_adr_unique.py"]):
                code = self.mod.main()
        return code, err.getvalue()


class Register(RegisterFixture):
    def test_clean_register_passes(self) -> None:
        self.td("TD-NEW-1-x.adoc", "= TD-NEW-1: fine")
        self.assertEqual(self.run_main()[0], 0)

    def test_slug_polluted_heading_fails(self) -> None:
        self.td("TD-NEW-1-some-slug.adoc", "= TD-NEW-1-some-slug: title")
        code, err = self.run_main()
        self.assertEqual(code, 1)
        self.assertIn("filename slug", err)

    def test_reusing_an_archived_id_fails(self) -> None:
        self.td("TD-007-again.adoc", "= TD-007: reused")
        code, err = self.run_main()
        self.assertEqual(code, 1)
        self.assertIn("reuses an id closed into", err)

    def test_legacy_row_pointing_at_its_own_file_is_not_a_duplicate(self) -> None:
        self.table.write_text(
            "| TD-LIVE-1 | moved — see `td/TD-LIVE-1-moved.adoc` | HIGH | Partial\n", encoding="utf-8"
        )
        self.td("TD-LIVE-1-moved.adoc", "= TD-LIVE-1: moved")
        self.assertEqual(self.run_main()[0], 0)

    def test_legacy_row_without_pointer_is_a_duplicate(self) -> None:
        self.td("TD-LIVE-1-dup.adoc", "= TD-LIVE-1: dup")
        code, err = self.run_main()
        self.assertEqual(code, 1)
        self.assertIn("declared 2", err)

    def test_markdown_hash_heading_declares_an_id(self) -> None:
        self.td("TD-NEW-2-a.adoc", "= TD-NEW-2: first")
        self.td("TD-NEW-2-b.md", "# TD-NEW-2: duplicate in markdown")
        code, err = self.run_main()
        self.assertEqual(code, 1)
        self.assertIn("TD-NEW-2", err)

    def test_markdown_companion_without_colon_is_not_a_declaration(self) -> None:
        self.td("TD-NEW-3-a.adoc", "= TD-NEW-3: parent")
        self.td("TD-NEW-3-S0-AUDIT.md", "# TD-NEW-3 S0 Audit — companion")
        self.assertEqual(self.run_main()[0], 0)

    def test_archived_per_file_td_collides_with_active_td(self) -> None:
        archive_dir = self.td_dir / "archive"
        archive_dir.mkdir()
        (archive_dir / "TD-OLD-1-closed.adoc").write_text(
            "= TD-OLD-1: closed\n\n|===\n| Status | Resolved\n|===\n", encoding="utf-8"
        )
        self.td("TD-OLD-1-reused.adoc", "= TD-OLD-1: reused")
        code, err = self.run_main()
        self.assertEqual(code, 1)
        self.assertIn("TD-OLD-1", err)
        self.assertIn("archive/TD-OLD-1-closed.adoc", err)


class GateRow(RegisterFixture):
    def adr(self, number: str, header: str) -> None:
        (self.adr_dir / f"ADR-{number}-x.adoc").write_text(
            f"= ADR-{number}: x\n\n|===\n| Status | Proposed\n{header}|===\n\nbody\n", encoding="utf-8"
        )

    def test_adrs_up_to_105_need_no_gate_row(self) -> None:
        self.adr("105", "")
        self.adr("031a", "")
        self.assertEqual(self.run_main()[0], 0)

    def test_a_new_adr_without_a_gate_row_fails(self) -> None:
        self.adr("106", "")
        code, err = self.run_main()
        self.assertEqual(code, 1)
        self.assertIn("ADR-106-x.adoc has no `Gate` row", err)

    def test_a_gate_row_naming_a_roadmap_gate_or_frozen_work_passes(self) -> None:
        self.adr("106", "| Gate | G1 (correct and durable)\n")
        self.adr("107", "| Gate | G4\n")
        self.adr("108", "| Gate | Frozen work\n")
        self.adr("109", "| *Gate*\n| G2\n")
        self.adr("110a", "|Gate|G3\n")
        self.adr("111", "  | Gate | `G2`, then G3\n")
        self.adr("112", "| Gate | **frozen work** (ADR-105 D3)\n")
        self.adr("0113", "| Gate | G1.\n")
        self.assertEqual(self.run_main(), (0, ""))

    def test_a_gate_row_with_another_value_fails(self) -> None:
        values = (
            "G5", "the corridor gate", "", "G12", "not G1", "after G4", "G1\u2013G4", "G1.5",
            "Frozen", "not frozen work", "TBD (maybe G2)",
        )
        for offset, value in enumerate(values):
            self.adr(str(106 + offset), f"| Gate | {value}\n")
        code, err = self.run_main()
        self.assertEqual(code, 1)
        for offset in range(len(values)):
            self.assertIn(f"ADR-{106 + offset}-x.adoc: the `Gate` row says", err)

    def test_an_empty_gate_cell_does_not_borrow_the_next_row(self) -> None:
        self.adr("106", "| Gate |\n| Date | targets G1 soon\n")
        self.adr("107", "| Gate\n| Date | G1\n")
        code, err = self.run_main()
        self.assertEqual(code, 1)
        self.assertIn("ADR-106-x.adoc: the `Gate` row says ''", err)
        self.assertIn("ADR-107-x.adoc: the `Gate` row says 'Date'", err)

    def test_the_gate_label_is_exact(self) -> None:
        for number, row in (("106", "| gate | G1"), ("107", "| Corridor gate | G1"), ("108", "| Gate (rule 9) | G1")):
            self.adr(number, row + "\n")
        code, err = self.run_main()
        self.assertEqual(code, 1)
        for number in ("106", "107", "108"):
            self.assertIn(f"ADR-{number}-x.adoc has no `Gate` row", err)

    def test_a_misnamed_adr_file_is_an_error(self) -> None:
        for name in ("ADR-106.adoc", "ADR-106A-x.adoc", "ADR-SHAPE-1-x.adoc"):
            (self.adr_dir / name).write_text("= ADR: x\n", encoding="utf-8")
        code, err = self.run_main()
        self.assertEqual(code, 1)
        for name in ("ADR-106.adoc", "ADR-106A-x.adoc", "ADR-SHAPE-1-x.adoc"):
            self.assertIn(f"{name} is not named", err)

    def test_a_gate_row_outside_the_header_table_or_a_gateway_row_does_not_count(self) -> None:
        self.adr("106", "| Gateway | G1\n")
        self.adr("107", "")
        with (self.adr_dir / "ADR-107-x.adoc").open("a", encoding="utf-8") as f:
            f.write("\n|===\n| Gate | G1\n|===\n")
        (self.adr_dir / "ADR-108-x.adoc").write_text(
            "= ADR-108: x\n\n== Status\n\nProposed\n\n|===\n| Gate | G1\n|===\n", encoding="utf-8"
        )
        code, err = self.run_main()
        self.assertEqual(code, 1)
        for number in ("106", "107", "108"):
            self.assertIn(f"ADR-{number}-x.adoc has no `Gate` row", err)

    def test_a_long_header_table_is_read_to_its_end(self) -> None:
        self.adr("106", "".join(f"| Row{i} | x\n" for i in range(60)) + "| Gate | G3\n")
        self.assertEqual(self.run_main(), (0, ""))


import unittest.mock  # noqa: E402  (kept after the class for readability of the fixtures)

if __name__ == "__main__":
    unittest.main()
