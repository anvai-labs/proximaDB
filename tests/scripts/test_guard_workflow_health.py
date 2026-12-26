#!/usr/bin/env python3
"""Executable negative controls for the branch-route guard health tripwire.

`scripts/check_guard_workflow_health.py` exists because the trusted
branch-route guard died outside every other check: GitHub refuses its trigger
event by default in public repositories, so each run ended in
`startup_failure` with zero jobs and nothing went red for 17 days. The tripwire
must (a) say DEAD only when the whole window is `startup_failure`, (b) never
call "could not read" dead, (c) fail rather than go blind when GitHub refuses
the read, and (d) stay wired into the `changes` job, which is where the read
permission already lives.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import re
import tempfile
import threading
import unittest
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_guard_workflow_health.py"
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"

SPEC = importlib.util.spec_from_file_location("check_guard_workflow_health", SCRIPT)
health = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(health)

ENV_KEYS = ("GH_TOKEN", "GITHUB_TOKEN", "GITHUB_ACTIONS", "GITHUB_REPOSITORY")


def run(conclusion: str, when: str = "2026-12-19T00:00:00Z", **extra) -> dict:
    return {"conclusion": conclusion, "created_at": when, "html_url": "u", **extra}


def failures(count: int) -> list[dict]:
    return [run("startup_failure", f"2026-12-19T00:{i:02d}:00Z") for i in range(count)]


def call_main(argv: list[str], fetch_result=None, fetch_error=None, ci: bool = False):
    """Run `main` offline with a canned read and a controlled environment."""

    def fake_fetch(*_args, **_kwargs):
        if fetch_error is not None:
            raise fetch_error
        return fetch_result or []

    env = {key: "" for key in ENV_KEYS}
    if ci:
        env["GITHUB_ACTIONS"] = "true"
    out = io.StringIO()
    with mock.patch.dict(os.environ, env, clear=False), contextlib.redirect_stdout(out):
        code = health.main(argv, fetch=fake_fetch)
    return code, out.getvalue()


class ClassifyTest(unittest.TestCase):
    def test_a_window_of_startup_failures_is_dead(self):
        verdict, summary = health.classify(failures(20))
        self.assertEqual(verdict, "dead")
        self.assertIn("all 20 most recent runs", summary)

    def test_one_started_run_in_the_window_is_alive(self):
        window = failures(19) + [run("success")]
        verdict, summary = health.classify(window)
        self.assertEqual(verdict, "alive")
        self.assertIn("1 success", summary)

    def test_a_real_failure_or_a_cancellation_counts_as_started(self):
        for conclusion in ("failure", "cancelled", "timed_out"):
            with self.subTest(conclusion=conclusion):
                verdict, _ = health.classify(failures(19) + [run(conclusion)])
                self.assertEqual(verdict, "alive")

    def test_a_run_still_in_progress_counts_as_started(self):
        verdict, _ = health.classify(failures(19) + [run(None)])
        self.assertEqual(verdict, "alive")

    def test_no_runs_is_unknown_not_dead(self):
        self.assertEqual(health.classify([])[0], "unknown")

    def test_too_few_failed_runs_is_unknown_not_dead(self):
        verdict, summary = health.classify(failures(3), min_runs=5)
        self.assertEqual(verdict, "unknown")
        self.assertIn("fewer than the 5 needed", summary)

    def test_min_runs_defaults_to_five_and_the_window_honours_it(self):
        self.assertEqual(health.DEFAULT_MIN_RUNS, 5)
        self.assertEqual(health.classify(failures(5))[0], "dead")


class MainTest(unittest.TestCase):
    def test_a_dead_guard_fails_and_names_both_causes_and_the_fix(self):
        code, out = call_main(["--repo", "o/r"], fetch_result=failures(20))
        self.assertEqual(code, 1, out)
        self.assertTrue(out.startswith("::error::"), out)
        self.assertIn("DEAD", out)
        self.assertIn("route policy is not being enforced", out)
        self.assertIn(health.POLICY_DOC, out)
        self.assertIn("actionlint", out)
        self.assertIn("Newest refused run: u", out)
        # One workflow-command line only: a second line would not be annotated.
        self.assertEqual(len(out.strip().splitlines()), 1, out)
        self.assertNotIn("%", out)

    def test_an_alive_guard_passes(self):
        code, out = call_main(
            ["--repo", "o/r"], fetch_result=failures(19) + [run("success")]
        )
        self.assertEqual(code, 0, out)
        self.assertIn("starts", out)

    def test_nothing_to_read_passes_with_a_notice(self):
        code, out = call_main(["--repo", "o/r"], fetch_result=[])
        self.assertEqual(code, 0, out)
        self.assertIn("::notice::", out)

    def test_a_refused_read_fails_instead_of_going_blind(self):
        for status in (401, 403):
            with self.subTest(status=status):
                error = health.ApiError(status, "Forbidden")
                code, out = call_main(["--repo", "o/r"], fetch_error=error)
                self.assertEqual(code, 1, out)
                self.assertIn("::error::", out)
                self.assertIn("actions: read", out)

    def test_a_transient_api_error_warns_and_passes(self):
        for error in (health.ApiError(500, "Server Error"), health.ApiError(0, "connection reset")):
            with self.subTest(error=str(error)):
                code, out = call_main(["--repo", "o/r"], fetch_error=error)
                self.assertEqual(code, 0, out)
                self.assertIn("::warning::", out)

    def test_ci_without_a_token_fails(self):
        code, out = call_main(["--repo", "o/r"], fetch_result=[], ci=True)
        self.assertEqual(code, 1, out)
        self.assertIn("no token", out)

    def test_no_repository_outside_ci_is_a_notice(self):
        code, out = call_main([])
        self.assertEqual(code, 0, out)
        self.assertIn("no repository", out)

    def test_the_read_asks_for_at_least_min_runs(self):
        seen = {}

        def spy(*args):
            seen["window"] = args[3]
            return []

        with mock.patch.dict(os.environ, {k: "" for k in ENV_KEYS}, clear=False):
            with contextlib.redirect_stdout(io.StringIO()):
                health.main(["--repo", "o/r", "--window", "3", "--min-runs", "7"], fetch=spy)
        self.assertEqual(seen["window"], 7)

    def test_a_guard_file_missing_from_the_checkout_fails_before_any_read(self):
        # The other way the guard dies with nothing else going red: its file is
        # renamed or removed. The old path then answers 404, which by itself
        # reads as "could not read" (a warning) -- so the file is checked first.
        code, out = call_main(
            ["--repo", "o/r", "--workflow", ".github/workflows/renamed-away.yml"],
            fetch_error=AssertionError("the API must not be asked"),
        )
        self.assertEqual(code, 1, out)
        self.assertIn("::error::guard health: there is no workflow at", out)
        self.assertIn(".github/workflows/renamed-away.yml", out)
        self.assertIn("renamed or removed", out)
        self.assertIn(health.POLICY_DOC, out)

    def test_the_guard_file_is_also_found_under_its_bare_name(self):
        # The API takes the file name alone; that must not read as a missing file.
        code, out = call_main(
            ["--repo", "o/r", "--workflow", "branch-route-guard.yml"],
            fetch_result=failures(19) + [run("success")],
        )
        self.assertEqual(code, 0, out)
        self.assertIn("starts", out)

    def test_outside_a_checkout_a_missing_file_is_not_held_against_the_guard(self):
        with tempfile.TemporaryDirectory() as elsewhere, contextlib.chdir(elsewhere):
            code, out = call_main(
                ["--repo", "o/r", "--workflow", ".github/workflows/nowhere.yml"],
                fetch_result=failures(19) + [run("success")],
            )
        self.assertEqual(code, 0, out)
        self.assertIn("starts", out)

    def test_a_value_cannot_end_the_workflow_command_or_start_another(self):
        # Runs, paths and API messages come from outside this script. A percent
        # or a newline in one of them must not split the command.
        poisoned = run("startup_failure", "2026-12-19T01:00:00Z", html_url="u%\n::error::x")
        code, out = call_main(["--repo", "o/r"], fetch_result=failures(19) + [poisoned])
        self.assertEqual(code, 1)
        self.assertEqual(len(out.strip().splitlines()), 1, out)
        self.assertIn("Newest refused run: u%25%0A::error::x.", out)
        self.assertEqual(
            health.command("warning", "100%\r\nsecond line"),
            "::warning::100%25%0D%0Asecond line",
        )


class WatchedPathTest(unittest.TestCase):
    def test_the_watched_file_is_the_one_the_route_policy_test_executes(self):
        # A rename must break both checks together, not leave this one watching
        # a path that no longer exists.
        import test_branch_promotion_policy as policy

        self.assertEqual(
            health.DEFAULT_WORKFLOW, policy.WORKFLOW.relative_to(policy.ROOT).as_posix()
        )
        self.assertTrue(policy.WORKFLOW.is_file())


class FetchTest(unittest.TestCase):
    """The real request builder against a local server (no network)."""

    @classmethod
    def setUpClass(cls):
        seen = {}

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802 - http.server API
                seen["path"] = self.path
                seen["accept"] = self.headers.get("Accept")
                seen["auth"] = self.headers.get("Authorization")
                if not self.path.startswith("/repos/"):
                    # What GitHub answers for a route it does not know.
                    body = json.dumps({"message": "Not Found"}).encode()
                    self.send_response(404)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                body = json.dumps({"total_count": 1, "workflow_runs": [run("success")]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                return

        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.seen = seen
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.root = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_the_workflow_is_one_escaped_path_segment(self):
        # Unescaped slashes are routed as extra segments and GitHub answers 404.
        runs = health.fetch_runs(
            "o/r", ".github/workflows/branch-route-guard.yml", "pull_request_target", 20,
            token="t", api_root=self.root,
        )
        path, _, query = self.seen["path"].partition("?")
        self.assertEqual(
            path,
            "/repos/o/r/actions/workflows/.github%2Fworkflows%2Fbranch-route-guard.yml/runs",
        )
        self.assertIn("event=pull_request_target", query)
        self.assertIn("per_page=20", query)
        self.assertEqual(len(runs), 1)
        self.assertEqual(self.seen["accept"], "application/vnd.github+json")
        self.assertEqual(self.seen["auth"], "Bearer t")

    def test_a_404_is_reported_as_an_api_error_with_its_status(self):
        with self.assertRaises(health.ApiError) as caught:
            health.fetch_runs(
                "o/r", "no-such.yml", "pull_request_target", 20,
                token="t", api_root=self.root + "/missing",
            )
        self.assertEqual(caught.exception.status, 404)

    def test_an_http_error_releases_its_socket_before_it_is_reported(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with self.assertRaises(health.ApiError):
                health.fetch_runs(
                    "o/r", "no-such.yml", "pull_request_target", 20,
                    token="t", api_root=self.root + "/missing",
                )
        leaked = [str(item.message) for item in caught if issubclass(item.category, ResourceWarning)]
        self.assertEqual(leaked, [], "an unread error response was left for the collector")


class CiWiringTest(unittest.TestCase):
    """The tripwire only works where the permission to read runs already is."""

    @classmethod
    def setUpClass(cls):
        text = CI_WORKFLOW.read_text(encoding="utf-8")
        cls.changes = job_block(text, "changes")
        cls.contract = job_block(text, "deterministic-commit-contract")

    def test_the_changes_job_runs_the_tripwire_with_the_job_token(self):
        self.assertIn("scripts/check_guard_workflow_health.py", self.changes)
        at = self.changes.index("run: python3 scripts/check_guard_workflow_health.py")
        step = self.changes[self.changes.rindex("- name:", 0, at) :]
        self.assertRegex(step, r"GH_TOKEN: \$\{\{ github\.token \}\}")
        # A failing `changes` already fails `CI Success` (#2043); never opt out.
        self.assertNotRegex(step, r"continue-on-error:\s*true")

    def test_the_changes_job_keeps_the_read_permission(self):
        self.assertRegex(
            self.changes,
            r"permissions:\n      contents: read\n      actions: read\n      pull-requests: read\n",
        )

    def test_the_negative_controls_run_in_ci(self):
        self.assertIn(
            "python3 -m unittest discover -s tests/scripts -p 'test_guard_workflow_health.py'",
            self.contract,
        )


def job_block(workflow: str, job_id: str) -> str:
    """Return one top-level job block (two-space indent under `jobs:`)."""
    start = re.search(rf"^  {re.escape(job_id)}:\s*$", workflow, flags=re.MULTILINE)
    if start is None:
        raise AssertionError(f"job `{job_id}` not found")
    rest = workflow[start.end() :]
    end = re.search(r"^  [A-Za-z0-9_-]+:\s*$", rest, flags=re.MULTILINE)
    return rest[: end.start()] if end else rest


if __name__ == "__main__":
    unittest.main()
