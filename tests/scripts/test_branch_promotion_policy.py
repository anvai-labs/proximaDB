#!/usr/bin/env python3
"""Executable negative controls for the trusted branch-route workflow."""

from __future__ import annotations

import json
import os
import subprocess
import textwrap
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/branch-route-guard.yml"
REPOSITORY = "anvai-labs/proximaDB"


def policy_script() -> str:
    """Extract the exact shell policy that GitHub Actions executes."""
    workflow = WORKFLOW.read_text(encoding="utf-8")
    start_marker = "          # branch-route-policy:start\n"
    end_marker = "          # branch-route-policy:end\n"
    start = workflow.index(start_marker) + len(start_marker)
    end = workflow.index(end_marker, start)
    return textwrap.dedent(workflow[start:end])


def run_route(
    base_ref: str,
    head_ref: str,
    head_repository: str = REPOSITORY,
    repository: str = REPOSITORY,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update(
        {
            "BASE_REF": base_ref,
            "HEAD_REF": head_ref,
            "HEAD_REPOSITORY": head_repository,
            "REPOSITORY": repository,
        }
    )
    return subprocess.run(
        ["bash", "-c", policy_script()],
        check=False,
        capture_output=True,
        env=env,
        text=True,
    )


class BranchPromotionPolicyTest(unittest.TestCase):
    def assert_allowed(self, base_ref: str, head_ref: str) -> None:
        result = run_route(base_ref, head_ref)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def assert_rejected(
        self,
        base_ref: str,
        head_ref: str,
        head_repository: str = REPOSITORY,
    ) -> None:
        result = run_route(base_ref, head_ref, head_repository)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_allowed_routes(self) -> None:
        for base_ref, head_ref in (
            ("develop", "feature/vector-filter"),
            ("develop", "fix/auth-failure"),
            ("develop", "debug/query-plan"),
            ("develop", "chore/ci-cleanup"),
            ("develop", "dependabot/cargo/sysinfo-0.39.6"),
            ("qa", "develop"),
            ("main", "qa"),
        ):
            with self.subTest(base_ref=base_ref, head_ref=head_ref):
                self.assert_allowed(base_ref, head_ref)

    def test_wrong_promotion_sources_are_rejected(self) -> None:
        for base_ref, head_ref in (
            ("qa", "feature/vector-filter"),
            ("qa", "promote/develop-to-qa-v030-r10"),
            ("qa", "main"),
            ("main", "develop"),
            ("main", "feature/vector-filter"),
            ("main", "promote/qa-to-main-v030-r10"),
        ):
            with self.subTest(base_ref=base_ref, head_ref=head_ref):
                self.assert_rejected(base_ref, head_ref)

    def test_fork_cannot_spoof_a_promotion_branch_name(self) -> None:
        for base_ref, head_ref in (("qa", "develop"), ("main", "qa")):
            with self.subTest(base_ref=base_ref, head_ref=head_ref):
                self.assert_rejected(
                    base_ref,
                    head_ref,
                    head_repository="untrusted-fork/proximaDB",
                )

    def test_reserved_and_unknown_routes_are_rejected(self) -> None:
        for base_ref, head_ref in (
            ("develop", "develop"),
            ("develop", "qa"),
            ("develop", "main"),
            ("development", "feature/vector-filter"),
            ("feature/integration", "fix/auth-failure"),
            ("", "feature/vector-filter"),
            ("develop", ""),
        ):
            with self.subTest(base_ref=base_ref, head_ref=head_ref):
                self.assert_rejected(base_ref, head_ref)

    def test_workflow_cannot_execute_pull_request_content(self) -> None:
        workflow = WORKFLOW.read_text(encoding="utf-8")
        self.assertIn("pull_request_target:", workflow)
        self.assertNotIn("    branches:", workflow)
        self.assertNotIn("    branches-ignore:", workflow)
        self.assertIn("permissions: {}", workflow)
        self.assertEqual(workflow.count("permissions:"), 1)
        self.assertEqual(workflow.count("        run: |"), 1)
        self.assertNotIn("uses:", workflow)
        for event_binding in (
            "BASE_REF: ${{ github.event.pull_request.base.ref }}",
            "HEAD_REF: ${{ github.event.pull_request.head.ref }}",
            "HEAD_REPOSITORY: ${{ github.event.pull_request.head.repo.full_name }}",
            "REPOSITORY: ${{ github.repository }}",
        ):
            self.assertIn(event_binding, workflow)
        self.assertNotIn("actions/checkout", workflow)
        self.assertNotIn("github.event.pull_request.head.sha", workflow)
        self.assertNotIn("github.head_ref", workflow)
        self.assertNotIn("github.base_ref", workflow)
        self.assertNotIn("${{", policy_script())
        self.assertNotIn("secrets.", workflow)
        self.assertNotIn("curl ", workflow)
        self.assertNotIn("wget ", workflow)
        self.assertNotIn("gh pr checkout", workflow)

    def test_workflow_names_the_policy_it_depends_on(self) -> None:
        # GitHub refuses `pull_request_target` by default in public repositories
        # (since 2026-12-02). Without the prerequisite in the header the next
        # reader sees a valid file and a `startup_failure` with nothing to go on.
        workflow = WORKFLOW.read_text(encoding="utf-8")
        header = workflow[: workflow.index("\non:\n")]
        self.assertIn("PREREQUISITE", header)
        self.assertIn("pull_request_target", header)
        self.assertIn("PROMOTION_PROCEDURE.adoc", header)
        procedure = (
            ROOT / "docs/04-operations/release/PROMOTION_PROCEDURE.adoc"
        ).read_text(encoding="utf-8")
        self.assertIn(WORKFLOW.relative_to(ROOT).as_posix(), procedure)
        self.assertIn("restrict_action_events", procedure)
        self.assertIn("scripts/check_guard_workflow_health.py", procedure)
        self.assertTrue(
            (ROOT / "scripts/check_guard_workflow_health.py").is_file(),
            "the procedure names a tripwire script that does not exist",
        )

    def test_documented_policy_request_is_the_shape_the_api_accepts(self) -> None:
        # The recreate command is a JSON body. The API takes `workflow_path` only with
        # BOTH of its arrays, and `gh api`'s -f / -F flags cannot send an empty one: the
        # flag form this replaced was refused (`422`, `Invalid property /conditions`).
        procedure = (
            ROOT / "docs/04-operations/release/PROMOTION_PROCEDURE.adoc"
        ).read_text(encoding="utf-8")
        body = json.loads(
            procedure.split("actions/policies --input - <<'JSON'\n", 1)[1].split(
                "\nJSON\n", 1
            )[0]
        )
        self.assertEqual(set(body), {"name", "enforcement", "conditions", "rules"})
        self.assertEqual(body["enforcement"], "active")
        self.assertEqual(
            body["conditions"],
            {
                "workflow_path": {
                    "include": [WORKFLOW.relative_to(ROOT).as_posix()],
                    "exclude": [],
                }
            },
        )
        self.assertEqual(
            body["rules"],
            [
                {
                    "type": "restrict_action_events",
                    "parameters": {"allowed_events": ["pull_request_target"]},
                }
            ],
        )


if __name__ == "__main__":
    unittest.main()
