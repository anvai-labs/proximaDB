"""Negative controls for scripts/check_provider_store_factory.py (ADR-100 D1).

The guard must go red on a cloud client built outside the metered factory, must
not go red on test code, and its allow-list is pinned: widening it is a change
this test refuses until the test is changed with it.
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_provider_store_factory.py"
spec = importlib.util.spec_from_file_location("check_provider_store_factory", SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

FACTORY = "crates/storage/proximadb-object-store/src/provider_store.rs"
GCS_LEAF = "src/storage/persistence/filesystem/gcs_store.rs"


class ProviderStoreFactoryGuardTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.write(FACTORY, "let b = AmazonS3Builder::new();\n")
        self.write(GCS_LEAF, "// sdk\n")

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, rel, text):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def test_allow_list_is_pinned_to_the_factory(self):
        self.assertEqual(set(mod.ALLOWED), {FACTORY})
        self.assertEqual(set(mod.KNOWN_UNMETERED), {GCS_LEAF})

    def test_clean_tree_passes(self):
        self.assertEqual(mod.scan(self.root), [])

    def test_each_builder_outside_the_factory_fails(self):
        for snippet in (
            "let s = object_store::aws::AmazonS3Builder::from_env();",
            "let s = MicrosoftAzureBuilder::new();",
            "let s = GoogleCloudStorageBuilder::new();",
            "let (s, p) = object_store::parse_url(&url)?;",
            "let (s, p) = parse_url_opts(&url, opts)?;",
            "use object_store::{parse_url, path::Path};",
            "let b = b.with_http_connector(c);",
        ):
            with self.subTest(snippet=snippet):
                self.write("src/storage/engines/nova/nova_ranged_reader.rs", snippet + "\n")
                findings = mod.scan(self.root)
                self.assertEqual(len(findings), 1, findings)
                self.assertIn("nova_ranged_reader.rs:1", findings[0])

    def test_test_code_and_comments_are_skipped(self):
        self.write(
            "crates/x/src/lib.rs",
            "// AmazonS3Builder in a comment\n"
            "#[cfg(test)]\nmod tests;\n"
            "#[cfg(test)]\nmod t {\n    fn f() { let _ = MicrosoftAzureBuilder::new(); }\n}\n",
        )
        self.write("crates/x/tests/it.rs", "let _ = AmazonS3Builder::new();\n")
        self.write("crates/x/src/x_tests.rs", "let _ = AmazonS3Builder::new();\n")
        self.assertEqual(mod.scan(self.root), [])

    def test_a_mod_declaration_under_cfg_test_does_not_hide_the_next_lines(self):
        self.write(
            "crates/x/src/lib.rs",
            "#[cfg(test)]\nmod tests;\npub fn f() { let _ = AmazonS3Builder::new(); }\n",
        )
        self.assertEqual(len(mod.scan(self.root)), 1)

    def test_stale_known_unmetered_entry_fails(self):
        (self.root / GCS_LEAF).unlink()
        findings = mod.scan(self.root)
        self.assertTrue(any("stale exception" in f for f in findings), findings)


if __name__ == "__main__":
    unittest.main()
