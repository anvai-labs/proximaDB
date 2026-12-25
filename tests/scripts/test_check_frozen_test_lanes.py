"""Tests for scripts/check_frozen_test_lanes.py (ADR-105 D3, TD-SHAPE-1 S2)."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import check_frozen_test_lanes as guard  # noqa: E402

FROZEN_IF = """\
    if: |
      !inputs.skip_tests &&
      needs.changes.outputs.test_tier == 'true' &&
      needs.changes.outputs.rust == 'true' &&
      (needs.changes.outputs.extensive == 'true' ||
       needs.changes.outputs.frozen_surface_changes == 'true')
"""


def workflow(frozen_if=FROZEN_IF, frozen_run="cargo test --test alpha_test", other_run="cargo test --test beta_test"):
    return f"""\
name: CI
jobs:
  other-lane:
    runs-on: ubuntu-24.04
    if: needs.changes.outputs.test_tier == 'true'
    steps:
      - name: other
        run: |
          {other_run}
  rust-integration-test-frozen:
    runs-on: ubuntu-24.04
{frozen_if}    steps:
      - name: frozen
        run: {frozen_run}
  connectors-contract-gates:
    if: |
      needs.changes.outputs.extensive == 'true' ||
      needs.changes.outputs.src_connectors == 'true'
    steps:
      - run: echo connectors
  spark-jni-smoke:
    # a comment between the key and the condition
    if: needs.changes.outputs.extensive == 'true' || needs.changes.outputs.spark_jni == 'true'
    steps:
      - run: echo spark
  mlflow-conformance:
    if: |
      !inputs.skip_tests &&
      needs.changes.outputs.test_tier == 'true' &&
      (needs.changes.outputs.extensive == 'true' ||
       needs.changes.outputs.mlflow_changes == 'true') &&
      !contains(needs.changes.outputs.reused, ',mlflow-conformance,')
    steps:
      - run: echo mlflow
  ci-success:
    needs:
      - other-lane
      - rust-integration-test-frozen
    steps:
      - run: echo done
"""


def errors(text, names=("alpha_test",), existing=("alpha_test", "beta_test", "alpha_cluster_test"), extra=None):
    workflows = {"ci.yml": text}
    workflows.update(extra or {})
    return guard.check(list(names), workflows, set(existing))


class FrozenTestLanes(unittest.TestCase):
    def test_the_expected_shape_passes(self):
        self.assertEqual(errors(workflow()), [])

    def test_a_frozen_test_named_in_another_job_fails(self):
        found = errors(workflow(other_run="cargo test --test alpha_test"))
        self.assertEqual(len(found), 1)
        self.assertIn("executed by job `other-lane` of ci.yml", found[0])

    def test_a_frozen_test_reached_through_a_glob_in_another_job_fails(self):
        run = 'for test_file in tests/*cluster*.rs; do cargo test --test "$(basename "$test_file" .rs)"; done'
        found = errors(
            workflow(other_run=run, frozen_run="cargo test --test alpha_cluster_test"),
            names=("alpha_cluster_test",),
        )
        self.assertEqual(len(found), 1)
        self.assertIn("executed by job `other-lane`", found[0])

    def test_a_frozen_test_as_a_for_loop_word_in_another_job_fails(self):
        run = "for test_name in beta_test alpha_test; do cargo test --test \"$test_name\"; done"
        self.assertIn("executed by job `other-lane`", errors(workflow(other_run=run))[0])

    def test_a_frozen_test_run_by_another_workflow_fails(self):
        other = "name: QA\njobs:\n  gate:\n    steps:\n      - run: cargo test --test alpha_test\n"
        found = errors(workflow(), extra={"qa-gate.yml": other})
        self.assertEqual(len(found), 1)
        self.assertIn("executed by job `gate` of qa-gate.yml", found[0])

    def test_a_frozen_test_missing_from_the_frozen_job_fails(self):
        found = errors(workflow(frozen_run="cargo test --test beta_test"))
        self.assertEqual(found, ["alpha_test: not executed by `rust-integration-test-frozen` of ci.yml"])

    def test_a_compile_only_or_commented_mention_does_not_count_as_running(self):
        self.assertEqual(errors(workflow(other_run="cargo test --test alpha_test --no-run")), [])
        self.assertEqual(errors(workflow(other_run="echo ok  # cargo test --test alpha_test")), [])
        found = errors(workflow(frozen_run="cargo test --test alpha_test --no-run"))
        self.assertIn("not executed by", found[0])

    def test_a_listed_name_without_a_test_file_fails(self):
        found = errors(workflow(), existing=("beta_test",))
        self.assertEqual(len(found), 1)
        self.assertIn("no tests/alpha_test.rs", found[0])

    def test_a_loosened_condition_on_the_frozen_job_fails(self):
        for loosened in (
            FROZEN_IF.replace("extensive", "medium_tier"),
            FROZEN_IF.replace("needs.changes.outputs.rust == 'true' &&", "needs.changes.outputs.rust == 'true' ||"),
            FROZEN_IF.replace("(needs.changes.outputs.extensive", "(needs.changes.outputs.sweep == 'true' || needs.changes.outputs.extensive"),
            "",
        ):
            found = errors(workflow(frozen_if=loosened))
            self.assertEqual(len(found), 1, loosened)
            self.assertIn("job `rust-integration-test-frozen`: its `if:` is not the recorded condition", found[0])

    def test_a_changed_condition_on_a_frozen_only_job_fails(self):
        text = workflow().replace(
            "needs.changes.outputs.extensive == 'true' ||\n      needs.changes.outputs.src_connectors",
            "needs.changes.outputs.openapi_spec == 'true' ||\n      needs.changes.outputs.src_connectors",
        )
        found = errors(text)
        self.assertEqual(len(found), 1)
        self.assertIn("job `connectors-contract-gates`", found[0])

    def test_a_missing_frozen_only_job_fails(self):
        text = workflow()
        start = text.index("  spark-jni-smoke:")
        text = text[:start] + text[text.index("  mlflow-conformance:"):]
        self.assertEqual(errors(text), ["job `spark-jni-smoke` is missing from ci.yml"])

    def test_a_step_of_the_frozen_job_that_is_skipped_or_may_fail_fails(self):
        for escape in ("        if: false", "        continue-on-error: true"):
            text = workflow().replace("      - name: frozen\n", f"      - name: frozen\n{escape}\n")
            found = errors(text)
            self.assertEqual(len(found), 1, escape)
            self.assertIn(f"a step carries `{escape.strip()}`", found[0])
        dashed = workflow().replace("      - name: frozen\n", "      - if: always()\n        name: frozen\n")
        self.assertIn("a step carries `- if: always()`", errors(dashed)[0])

    def test_the_frozen_job_outside_the_aggregator_fails(self):
        found = errors(workflow().replace("      - rust-integration-test-frozen\n", ""))
        self.assertEqual(found, ["job `rust-integration-test-frozen` is not in the needs of `ci-success`, so it gates nothing"])

    def test_the_condition_is_read_in_every_yaml_form(self):
        block = ["    runs-on: x", "    if: |", "      a == 'true' &&", "      # why", "      b == 'true'", "    steps:"]
        self.assertEqual(guard.job_condition(block), "a == 'true' && b == 'true'")
        self.assertEqual(guard.job_condition(["    if: ${{ a == 'true' }}", "    steps:"]), "a == 'true'")
        self.assertEqual(guard.job_condition(["    if: >-", "      a ==", "      'true'", "    needs: x"]), "a == 'true'")
        self.assertEqual(guard.job_condition(["    steps:", "      - if: step-level"]), "")

    def test_the_list_reader_drops_comments_and_reports_duplicates(self):
        names, found = guard.frozen_names("# head\nalpha_test  # surface\n\nbeta_test\nalpha_test\n")
        self.assertEqual(names, ["alpha_test", "beta_test", "alpha_test"])
        self.assertEqual(found, ["alpha_test: listed twice"])

    def test_the_tree_holds(self):
        self.assertEqual(guard.main(), 0)


if __name__ == "__main__":
    unittest.main()
