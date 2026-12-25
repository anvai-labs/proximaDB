#!/usr/bin/env python3
"""Tests of frozen surfaces run in the qa->main lane only (ADR-105 D3, TD-SHAPE-1 S2).

The owner ruled on 2026-12-24 (ADR-105 §3.2) that the tests of frozen surfaces
leave the feat->develop and develop->qa lanes and run before a release. This
guard keeps them there.

WHAT IT CHECKS
  * Every integration target named in `scripts/frozen_surface_tests.txt`
    exists, is listed once, is executed by the job `rust-integration-test-frozen`
    of ci.yml, and is executed by NO other job of any workflow (by name, as a
    for-loop word, by path or through a glob such as `tests/*cluster*.rs`).
  * The `if:` of that job, and of the three jobs that test nothing but a
    frozen surface (connectors contract gates, Spark JNI smoke, MLflow
    conformance), is exactly the condition recorded in JOB_CONDITIONS below.
    Each runs at qa->main (`extensive`) or when the surface's own paths change:
    ruling R6 lets a fix into a frozen surface when a failing test shows the
    defect, and that test has to run on the fix's pull request.

  * No step of `rust-integration-test-frozen` carries its own `if:` or
    `continue-on-error`, and the job is in the needs of `ci-success`: a step
    that is skipped or allowed to fail, or a job outside the aggregator, runs
    the tests without gating anything.

WHAT IT DOES NOT CHECK
  * Whether the list is complete: a test of a frozen surface that is not
    listed runs wherever its lane puts it. Unit tests inside the crates and the
    Python and JVM suites are not read.
  * Execution it cannot see by name: a script or composite action that a step
    invokes, a matrix or shell variable that expands to a target, a nextest
    filter expression (`-E 'binary(...)'`), a quoted glob after `--test`, and a
    whole-package run with no `--test` at all. Workflows named `*.yaml`.
  * `run:` written as a flow mapping, with a quoted key, with an indentation
    indicator (`|2`) or as a multi-line plain scalar; a job header followed by
    a comment on the same line.
  * A command made unable to fail (`|| true`).
  * Whether the path filters behind `frozen_surface_changes`,
    `src_connectors`, `spark_jni` and `mlflow_changes` name only the surface's
    own paths.

Exit 0 = holds; 1 = a rule is broken; 2 = a file this guard needs is unreadable.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import check_ci_lane_coverage as lanes

ROOT = Path(__file__).resolve().parents[1]
LIST = ROOT / "scripts" / "frozen_surface_tests.txt"
WORKFLOWS_DIR = ROOT / ".github" / "workflows"
TESTS_DIR = ROOT / "tests"
FROZEN_JOB = "rust-integration-test-frozen"

EXTENSIVE = "needs.changes.outputs.extensive == 'true'"
JOB_CONDITIONS = {
    FROZEN_JOB: (
        "!inputs.skip_tests && needs.changes.outputs.test_tier == 'true' && "
        "needs.changes.outputs.rust == 'true' && "
        f"({EXTENSIVE} || needs.changes.outputs.frozen_surface_changes == 'true')"
    ),
    "connectors-contract-gates": f"{EXTENSIVE} || needs.changes.outputs.src_connectors == 'true'",
    "spark-jni-smoke": f"{EXTENSIVE} || needs.changes.outputs.spark_jni == 'true'",
    "mlflow-conformance": (
        "!inputs.skip_tests && needs.changes.outputs.test_tier == 'true' && "
        f"({EXTENSIVE} || needs.changes.outputs.mlflow_changes == 'true') && "
        "!contains(needs.changes.outputs.reused, ',mlflow-conformance,')"
    ),
}

JOB_HEADER_RE = re.compile(r"^  ([A-Za-z0-9_-]+):\s*$")
JOB_KEY_RE = re.compile(r"^    [A-Za-z0-9_-]+:")
# A key that skips a step or lets it fail, at step depth or deeper (the
# job-level `if:` sits at four spaces and is compared with JOB_CONDITIONS).
STEP_ESCAPE_RE = re.compile(r"^\s{6,}(?:-\s+)?(?:if|continue-on-error):")
AGGREGATOR_JOB = "ci-success"


def frozen_names(text: str) -> tuple[list[str], list[str]]:
    names: list[str] = []
    errors: list[str] = []
    for line in text.splitlines():
        name = line.split("#", 1)[0].strip()
        if not name:
            continue
        if name in names:
            errors.append(f"{name}: listed twice")
        names.append(name)
    return names, errors


def jobs_of(workflow_text: str) -> dict[str, list[str]]:
    """Job name -> its lines, for the top-level `jobs:` map of one workflow."""
    lines = workflow_text.splitlines()
    try:
        start = lines.index("jobs:")
    except ValueError:
        return {}
    jobs: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in lines[start + 1:]:
        if line and not line.startswith((" ", "#")):
            break
        header = JOB_HEADER_RE.match(line)
        if header:
            current = jobs.setdefault(header.group(1), [])
            continue
        if current is not None:
            current.append(line)
    return jobs


def job_condition(job_lines: list[str]) -> str:
    """The job-level `if:` as one line with single spaces; '' when it has none."""
    for index, line in enumerate(job_lines):
        if not line.startswith("    if:"):
            continue
        parts = [re.sub(r"^[|>][+-]?\s*$", "", line[len("    if:"):].strip())]
        for follow in job_lines[index + 1:]:
            if JOB_KEY_RE.match(follow):
                break
            parts.append(follow.strip())
        text = " ".join(part for part in parts if part and not part.startswith("#"))
        text = re.sub(r"\$\{\{\s*(.*?)\s*\}\}", r"\1", text)
        return re.sub(r"\s+", " ", text).strip()
    return ""


def job_runs(stem: str, job_lines: list[str]) -> bool:
    executable, _ = lanes.executable_run_lines(job_lines)
    text = "\n".join(executable)
    patterns = sorted(set(re.findall(r"(tests/[^\s'\";)]+)", text)))
    return lanes.is_covered(stem, f"{stem}.rs", text, patterns)


def check(names: list[str], workflows: dict[str, str], existing: set[str]) -> list[str]:
    errors: list[str] = []
    jobs = {
        (file_name, job): body
        for file_name, text in sorted(workflows.items())
        for job, body in jobs_of(text).items()
    }
    for name in names:
        if name not in existing:
            errors.append(f"{name}: no tests/{name}.rs (remove it from the list or fix the name)")
        runners = sorted(key for key, body in jobs.items() if job_runs(name, body))
        for file_name, job in runners:
            if (file_name, job) != ("ci.yml", FROZEN_JOB):
                errors.append(
                    f"{name}: executed by job `{job}` of {file_name}; a frozen-surface test "
                    f"runs only in `{FROZEN_JOB}`"
                )
        if ("ci.yml", FROZEN_JOB) not in runners:
            errors.append(f"{name}: not executed by `{FROZEN_JOB}` of ci.yml")
    frozen_body = jobs.get(("ci.yml", FROZEN_JOB), [])
    for line in frozen_body:
        if STEP_ESCAPE_RE.match(line):
            errors.append(
                f"job `{FROZEN_JOB}`: a step carries `{line.strip()}`; its steps run "
                "unconditionally and may not be allowed to fail"
            )
    if frozen_body and f"      - {FROZEN_JOB}" not in jobs.get(("ci.yml", AGGREGATOR_JOB), []):
        errors.append(f"job `{FROZEN_JOB}` is not in the needs of `{AGGREGATOR_JOB}`, so it gates nothing")
    for job, expected in JOB_CONDITIONS.items():
        body = jobs.get(("ci.yml", job))
        if body is None:
            errors.append(f"job `{job}` is missing from ci.yml")
            continue
        found = job_condition(body)
        if found != expected:
            errors.append(
                f"job `{job}`: its `if:` is not the recorded condition.\n"
                f"    found:    {found or '(none)'}\n"
                f"    expected: {expected}\n"
                "  A frozen surface is tested at qa->main or when its own paths change; change "
                "JOB_CONDITIONS in this guard only with the owner's ruling."
            )
    return errors


def main() -> int:
    try:
        names, errors = frozen_names(LIST.read_text(encoding="utf-8"))
        workflows = {path.name: path.read_text(encoding="utf-8") for path in WORKFLOWS_DIR.glob("*.yml")}
    except OSError as error:
        print(f"check_frozen_test_lanes: cannot read {error.filename}: {error.strerror}", file=sys.stderr)
        return 2
    if not names or "ci.yml" not in workflows:
        print("check_frozen_test_lanes: the list is empty or ci.yml is missing", file=sys.stderr)
        return 2
    errors += check(names, workflows, {path.stem for path in TESTS_DIR.glob("*.rs")})
    if errors:
        print("Frozen-surface test lanes check failed:", file=sys.stderr)
        for error in errors:
            print(f"  {error}", file=sys.stderr)
        return 1
    print(
        f"Frozen-surface test lanes hold: {len(names)} test targets run only in `{FROZEN_JOB}`; "
        f"{len(JOB_CONDITIONS)} job conditions match."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
