from pathlib import Path
import re
import subprocess
import unittest
from unittest.mock import patch

from native_reader_ci import FIXTURE, HOST, LANES, READER, ROOT, pull_request_lanes, select_lanes


class NativeReaderCITest(unittest.TestCase):
    def test_python_fixture_change_skips_rust_builds(self):
        self.assertEqual(
            select_lanes([
                "integrations/anvai-reader/qualification/native-sql/requirements.txt",
                "integrations/anvai-reader/qualification/native-sql/prepare.py",
                "scripts/bench/verify_open_table_tpc_results.py",
            ]),
            {FIXTURE},
        )

    def test_standalone_changes_only_run_consumers(self):
        self.assertEqual(
            select_lanes(["integrations/anvai-reader/qualification/native-sql/src/main.rs"]),
            {FIXTURE, HOST},
        )
        self.assertEqual(
            select_lanes(["integrations/anvai-reader/src/lib.rs"]),
            {HOST, READER},
        )

    def test_adapter_pins_run_the_corpus_contract(self):
        for name in ("Cargo.toml", "Cargo.lock"):
            self.assertEqual(select_lanes(["integrations/anvai-reader/" + name]),
                             {FIXTURE, HOST, READER})
        self.assertEqual(select_lanes(["crates/other/Cargo.toml"]), {HOST})

    def test_rust_and_python_changes_are_combined(self):
        self.assertEqual(
            select_lanes([
                "src/network/postgres/protocol.rs",
                "integrations/anvai-reader/qualification/native-sql/test_prepare.py",
            ]),
            {ROOT, HOST, FIXTURE},
        )
        self.assertEqual(
            select_lanes(["crates/foundation/proximadb-relational-types/src/lib.rs"]),
            {ROOT, HOST, READER},
        )

    def test_native_flight_needs_both_builds(self):
        for path in ("src/network/arrow_ipc/service.rs", "src/network/arrow_ipc/service/native.rs"):
            self.assertEqual(select_lanes([path]), {ROOT, HOST})

    def test_workflow_and_cargo_inputs_require_all_checks(self):
        for path in (".github/workflows/native-reader.yml", "scripts/native_reader_ci.py", "Cargo.lock"):
            with self.subTest(path=path):
                self.assertEqual(select_lanes([path]), LANES)

    def test_untouched_lanes_stay_skipped(self):
        self.assertEqual(
            select_lanes(["integrations/anvai-reader/README.md", "clients/python/client.py"]),
            set(),
        )

    def test_reader_checks_sources_embedded_by_its_inventory(self):
        root = Path(__file__).resolve().parents[1]
        inventory = root / "integrations/anvai-reader/src/inventory.rs"
        literals = re.findall(r'include_str!\("([^"]+)"\)', inventory.read_text(encoding="utf-8"))
        self.assertTrue(literals)
        for relative in literals:
            path = (inventory.parent / relative).resolve().relative_to(root).as_posix()
            with self.subTest(path=path):
                self.assertIn(READER, select_lanes([path]))

    def test_native_route_dependencies_select_both_server_consumers(self):
        for path in (
            "src/services/ddl/pinned_external.rs",
            "src/core/config.rs",
            "crates/foundation/proximadb-config/src/lib.rs",
            "crates/foundation/proximadb-catalog-schema/src/lib.rs",
            "crates/foundation/proximadb-functions/src/lib.rs",
            "crates/query/proximadb-relational-engine/src/lib.rs",
            "crates/query/proximadb-relational-frontend/src/lib.rs",
            "crates/query/proximadb-relational-executor/src/lib.rs",
            "config/tier-config.json",
        ):
            with self.subTest(path=path):
                self.assertEqual(select_lanes([path]), {ROOT, HOST})

    def test_catalog_and_runtime_changes_run_their_host_consumer(self):
        for path in ("crates/control/proximadb-catalog/src/lib.rs",
                     "crates/platform/proximadb-runtime/src/lib.rs"):
            with self.subTest(path=path):
                self.assertEqual(select_lanes([path]), {ROOT, HOST})

    def test_nextest_config_selects_the_root_runner(self):
        self.assertEqual(select_lanes([".config/nextest.toml"]), {ROOT})

    def test_unknown_merge_tree_runs_all_checks(self):
        with patch("native_reader_ci.subprocess.check_output", return_value=b"head base"):
            self.assertEqual(pull_request_lanes(), LANES)
        with patch("native_reader_ci.subprocess.check_output", side_effect=subprocess.CalledProcessError(1, "git")):
            self.assertEqual(pull_request_lanes(), LANES)

    def test_merge_diff_sees_both_paths_of_a_rename(self):
        changes = (
            b"integrations/anvai-reader/qualification/native-sql/src/main.rs\0"
            b"integrations/anvai-reader/qualification/native-sql/prepare.py\0"
        )
        with patch("native_reader_ci.subprocess.check_output", side_effect=[b"head base feature", changes]) as git:
            self.assertEqual(pull_request_lanes(), {HOST, FIXTURE})
            self.assertIn("--no-renames", git.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
