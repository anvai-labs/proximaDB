"""The native Reader CI fast paths apply only to isolated inputs."""
import subprocess
import tempfile
import unittest
from pathlib import Path

from ci_native_reader import merge_scope, scope


class ReaderScope(unittest.TestCase):
    def test_decisions(self):
        reader = "integrations/anvai-reader/"
        host = reader + "qualification/native-sql/"
        for path in (host + "report.py", host + "requirements.txt", "scripts/bench/sql_corpus.py"):
            self.assertEqual(scope([path, host + "README.md"]), "validators")
        for path in (reader + "Cargo.toml", reader + "tests/cache_identity.py", host + "src/main.rs"):
            self.assertEqual(scope([path, host + "report.py"]), "adapter")
        for path in ("src/database.rs", "Cargo.toml", ".cargo/config.toml", "crates/new/lib.rs",
                     ".github/workflows/native-reader.yml", "unknown", "x\n" + host + "test.py"):
            self.assertEqual(scope([host + "report.py", path]), "all")

    def test_merge_includes_deleted_side_of_rename(self):
        with tempfile.TemporaryDirectory() as directory:
            def git(*args):
                return subprocess.check_output(
                    ["git", "-c", "user.name=Test", "-c", "user.email=test@example.org", *args],
                    cwd=directory, text=True,
                ).strip()

            git("init", "-q", "-b", "base")
            root = Path(directory)
            source = root / "lib.rs"
            source.write_text("fn example() {}")
            git("add", ".")
            git("commit", "-qm", "base")
            base = git("rev-parse", "HEAD")
            for branch in ("addition", "rename"):
                git("switch", "-qc", branch, base)
                validator = root / "scripts/bench/sql_corpus.py"
                validator.parent.mkdir(parents=True, exist_ok=True)
                if branch == "addition":
                    validator.write_text("# helper")
                else:
                    source.rename(validator)
                git("add", "-A")
                git("commit", "-qm", branch)
                head = git("rev-parse", "HEAD")
                git("switch", "-q", "--detach", base)
                git("merge", "-q", "--no-ff", "-m", "merge", head)
                expected = "all" if branch == "rename" else "validators"
                self.assertEqual(merge_scope(base, head, directory), expected)
                self.assertEqual(merge_scope(head, base, directory), "all")

    def test_uncertain_or_empty_runs_everything(self):
        self.assertEqual(scope([]), "all")
        self.assertEqual(scope(["scripts/ci_native_reader.py"]), "all")
        self.assertEqual(scope(["scripts/ci_native_reader_test.py"]), "all")
        self.assertEqual(scope(["integrations/anvai-reader/src/lib.rs",
                                "scripts/bench/sql_corpus.py", "docs/current/TRACKER.adoc"]),
                         "adapter")
        self.assertEqual(scope(["docs/current/TRACKER.adoc"]), "all")


if __name__ == "__main__":
    unittest.main()
