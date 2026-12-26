# SPDX-License-Identifier: Apache-2.0
"""Run with python -m unittest discover -s scripts/bench -p test_sql_corpus.py."""

import json
import tomllib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import sql_corpus as c


class CorpusTests(unittest.TestCase):
    def test_evidence_requires_embedded_reader_at_a_full_revision(self):
        revision = "b" * 40
        spec = {"git": "https://github.com/anvai-labs/pgdatalake.git",
                "rev": revision, "default-features": False}
        self.assertEqual(c.reader_revision(spec), revision)
        for change in ({"rev": "develop"}, {"rev": "b" * 7}, {"rev": None},
                       {"git": "https://example.org/another.git"},
                       {"default-features": True}, {"features": ["host-integration"]},
                       {"features": ["default"]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                c.reader_revision({**spec, **change})
        del spec["default-features"]
        with self.assertRaises(ValueError):
            c.reader_revision(spec)

    def test_inventory_and_both_native_builds_share_one_reader(self):
        adapter = Path(__file__).resolve().parents[2] / "integrations/anvai-reader"
        dependency = tomllib.loads((adapter / "Cargo.toml").read_text())["dependencies"]["pgdatalake-core"]
        self.assertRegex(c.READER, r"^[0-9a-f]{40}\Z")
        self.assertEqual(dependency["rev"], c.READER)
        expected = f"git+{dependency['git']}?rev={c.READER}#{c.READER}"
        for host in (adapter, adapter / "qualification/native-sql"):
            packages = tomllib.loads((host / "Cargo.lock").read_text())["package"]
            self.assertEqual([p.get("source") for p in packages if p["name"] == "pgdatalake-core"],
                             [expected], host)

    def test_checked_in_lock_has_one_distinct_digest_per_statement(self):
        pins = json.loads(c.LOCK.read_bytes())
        self.assertEqual(set(pins), set(c.SETS))
        for suite, hashes in pins.items():
            with self.subTest(suite=suite):
                self.assertIsInstance(hashes, list)
                self.assertEqual(len(hashes), len(c.templates(suite)))
                self.assertEqual(len(set(hashes)), len(hashes))
                for digest in hashes:
                    self.assertRegex(digest, r"^[0-9a-f]{64}\Z")

    def test_four_double_statements_do_not_increase_template_count(self):
        rows = c.templates("pg103")
        self.assertEqual(len(rows), 103)
        self.assertEqual(len({n for n, _ in rows}), 99)
        for first, template in [(14, 14), (24, 23), (26, 24), (42, 39)]:
            self.assertEqual(
                rows[first - 1 : first + 1], [(template, "a"), (template, "b")]
            )
        self.assertEqual(rows[71], (68, ""))
        self.assertEqual(rows[86], (83, ""))
        self.assertEqual(rows[-1], (99, ""))
        self.assertEqual(c.templates("px99"), [(i, "") for i in range(1, 100)])
        self.assertEqual(c.templates("h22"), [(i, "") for i in range(1, 23)])
        with self.assertRaises(ValueError):
            c.templates("tpch-tiny")

    def test_no_subset_duplicates_substitution_or_reordering(self):
        for suite in ("h22", "px99", "pg103"):
            cases = [
                (i, f"SELECT {i}\n".encode())
                for i in range(1, len(c.templates(suite)) + 1)
            ]
            valid = c.inventory(suite, cases)
            self.assertEqual(len(valid), len(cases))
            for bad in [
                cases[:10],
                cases[:-1] + [cases[0]],
                cases + [(120, b"SELECT 0")],
                cases[:-1] + [(len(cases), cases[0][1])],
                [(1, b"  ")] + cases[1:],
                list(reversed(cases)),
            ]:
                with self.assertRaises(ValueError):
                    c.inventory(suite, bad)
            altered = [(1, b"SELECT 10000")] + cases[1:]
            with self.assertRaisesRegex(ValueError, "changed"):
                c.inventory(suite, altered, [q["sha256"] for q in valid])

    def test_extract_keeps_bytes_and_fails_on_renumbered_files(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            files = [folder / f"query{i}.sql" for i in range(1, 104)]
            for i, name in enumerate(files, 1):
                name.write_bytes(f"select {i}\r\n".encode())
            self.assertEqual(c.read_postgres(folder)[-1], (103, b"select 103\r\n"))
            files[0].rename(folder / "query01.sql")
            with self.assertRaisesRegex(ValueError, "file set"):
                c.read_postgres(folder)

    def test_official_template_checks_never_label_variants_as_coverage(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for family, count, pattern in [
                ("h", 22, "{}.sql"),
                ("ds", 99, "query{}.tpl"),
            ]:
                for n in range(1, count):
                    (root / pattern.format(n)).write_text(f"template {n}")
                (root / pattern.format("14a")).write_text("variant")
                with self.assertRaises(ValueError):
                    c.kit_inventory(family, root)
                (root / pattern.format(count)).write_text(f"template {count}")
                self.assertEqual(len(c.kit_inventory(family, root)), count)


if __name__ == "__main__":
    unittest.main()
