#!/usr/bin/env python3
"""Fail CI when the trusted branch-route guard can no longer start.

`.github/workflows/branch-route-guard.yml` is the only workflow on
`pull_request_target`, and it fails outside every other check: GitHub refuses
that event by default in public repositories (its default Actions event
policy), so without a repository policy that allows it the guard never creates
a job. Each refusal is recorded as a `startup_failure` run and nothing else
goes red. That is how the pull-request route policy went unenforced from
2026-12-02 to 2026-12-19 (604 refused runs) while every other check stayed
green. The policy that allows the event lives outside git, so a deleted policy,
a renamed workflow or another platform change would do the same again with no
commit to review.

WHAT THIS DOES, PRECISELY: lists the most recent runs of the guard workflow for
its event and fails when EVERY one of them is `startup_failure` (at least
--min-runs of them). A window that holds a success, a real failure, a
cancellation or a run still in progress means the guard starts, and this passes.
It also fails outright when the guard's file is missing from the checkout it
runs in: a renamed or removed guard is the other way it dies with nothing else
going red, and its old path would otherwise read as "could not read".

WHAT IT DOES NOT DO: prove the guard enforces anything. A guard that starts and
passes every pull request is "alive" here. Nor does it guess: with no runs to
read, or when the API answers with something other than an authorization
error, it warns and passes, because "could not read" is not "dead". An
authorization error is the exception and fails: a tripwire that cannot read the
runs would otherwise be blind forever. Read a green run of this step as "the
guard started recently", nothing more.

Exit 0 = the guard starts, or it could not be checked (warning); exit 1 = dead,
the guard's file is gone, or the check is misconfigured.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_WORKFLOW = ".github/workflows/branch-route-guard.yml"
DEFAULT_EVENT = "pull_request_target"
DEFAULT_WINDOW = 20
DEFAULT_MIN_RUNS = 5
API_ROOT = "https://api.github.com"
DEAD_CONCLUSION = "startup_failure"
POLICY_DOC = "docs/04-operations/release/PROMOTION_PROCEDURE.adoc"


class ApiError(Exception):
    """The runs could not be read. `status` is the HTTP status, 0 if none."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"HTTP {status}: {detail}" if status else detail)
        self.status = status


def fetch_runs(
    repo: str,
    workflow: str = DEFAULT_WORKFLOW,
    event: str = DEFAULT_EVENT,
    window: int = DEFAULT_WINDOW,
    token: str | None = None,
    api_root: str = API_ROOT,
) -> list[dict]:
    """Return the most recent `window` runs of `workflow` for `event`."""
    url = "{}/repos/{}/actions/workflows/{}/runs?{}".format(
        api_root.rstrip("/"),
        urllib.parse.quote(repo, safe="/"),
        # One path segment: the API takes the file name or the fully escaped
        # path. Unescaped slashes are routed as extra segments and return 404.
        urllib.parse.quote(workflow, safe=""),
        urllib.parse.urlencode({"event": event, "per_page": window}),
    )
    request = urllib.request.Request(url)
    request.add_header("Accept", "application/vnd.github+json")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as error:
        status, reason = error.code, error.reason or "no reason given"
        # The response holds a socket; release it before the error is reported.
        error.close()
        raise ApiError(status, reason) from None
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise ApiError(0, str(getattr(error, "reason", error))) from error
    except ValueError as error:
        raise ApiError(0, f"response was not JSON: {error}") from error
    return list(payload.get("workflow_runs") or [])


def classify(
    runs: list[dict], min_runs: int = DEFAULT_MIN_RUNS
) -> tuple[str, str]:
    """Map a window of run objects to a verdict and a one-line summary."""
    if not runs:
        return "unknown", "no runs recorded"
    if all(run.get("conclusion") == DEAD_CONCLUSION for run in runs):
        if len(runs) < min_runs:
            return (
                "unknown",
                f"only {len(runs)} runs recorded, all {DEAD_CONCLUSION} "
                f"(fewer than the {min_runs} needed to call the guard dead)",
            )
        oldest = min(run.get("created_at") or "" for run in runs)
        return (
            "dead",
            f"all {len(runs)} most recent runs ended in {DEAD_CONCLUSION} "
            f"(oldest in the window: {oldest or 'unknown'})",
        )
    counts: dict[str, int] = {}
    for run in runs:
        conclusion = run.get("conclusion") or "in progress"
        counts[conclusion] = counts.get(conclusion, 0) + 1
    summary = ", ".join(f"{count} {name}" for name, count in sorted(counts.items()))
    return "alive", f"last {len(runs)} runs: {summary}"


def command(kind: str, text: str) -> str:
    """One GitHub workflow command (`::kind::text`), with the text escaped.

    Runs, paths and API messages reach these commands from outside this script.
    Escaped, none of them can end the command or start another.
    """
    for raw, escaped in (("%", "%25"), ("\r", "%0D"), ("\n", "%0A")):
        text = text.replace(raw, escaped)
    return f"::{kind}::{text}"


def guard_file(workflow: str) -> bool | None:
    """Whether the guard's file is in the checkout this runs in.

    `None` when no checkout is visible from the current directory, so a script
    run from somewhere else is not mistaken for a missing guard.
    """
    workflows = os.path.join(".github", "workflows")
    for candidate in (workflow, os.path.join(workflows, os.path.basename(workflow))):
        if os.path.isfile(candidate):
            return True
    return False if os.path.isdir(workflows) else None


def gone_message(workflow: str) -> str:
    return (
        f"guard health: there is no workflow at {workflow} in this checkout, so nothing "
        "can enforce the pull-request route policy. If the guard was renamed or removed, "
        "point this check and the repository Actions policy at its new path "
        f"({POLICY_DOC}, section 'Where this lives')"
    )


def dead_message(workflow: str, summary: str, newest_url: str) -> str:
    where = f" Newest refused run: {newest_url}." if newest_url else ""
    return (
        f"The branch-route guard is DEAD: {summary} for {workflow}, with zero jobs on "
        "each, so the pull-request route policy is not being enforced. Causes, in "
        "order of likelihood: (1) no Actions event policy allows the trigger event for "
        "this file (GitHub blocks it by default in public repositories) - restore the "
        f"repository policy recorded in {POLICY_DOC}, section 'Where this lives'; "
        f"(2) the workflow file is invalid - run `actionlint {workflow}`.{where}"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", help="owner/name; defaults to $GITHUB_REPOSITORY")
    parser.add_argument("--workflow", default=DEFAULT_WORKFLOW)
    parser.add_argument("--event", default=DEFAULT_EVENT)
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--min-runs", type=int, default=DEFAULT_MIN_RUNS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, fetch=fetch_runs) -> int:
    args = parse_args(argv)
    repo = args.repo or os.environ.get("GITHUB_REPOSITORY")
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not repo:
        print(
            command(
                "notice",
                "guard health: no repository given (--repo or GITHUB_REPOSITORY)"
                " - not checked",
            )
        )
        return 0
    if not token and os.environ.get("GITHUB_ACTIONS") == "true":
        print(
            command(
                "error",
                "guard health: no token (GH_TOKEN / GITHUB_TOKEN) in CI, so the "
                f"runs of {args.workflow} cannot be read - pass the job token to this step",
            )
        )
        return 1
    # Before any read: a renamed or removed guard leaves this check watching a
    # path that no longer exists, and the API's 404 for it would read as
    # "could not read" (a warning).
    if guard_file(args.workflow) is False:
        print(command("error", gone_message(args.workflow)))
        return 1
    try:
        runs = fetch(
            repo, args.workflow, args.event, max(args.window, args.min_runs), token
        )
    except ApiError as error:
        if error.status in (401, 403):
            print(
                command(
                    "error",
                    "guard health: GitHub refused to list the runs of "
                    f"{args.workflow} ({error}). This check is blind without that read - "
                    "grant `actions: read` to the job that runs it",
                )
            )
            return 1
        print(
            command(
                "warning",
                f"guard health: could not read the runs of {args.workflow} "
                f"({error}) - not checked",
            )
        )
        return 0
    verdict, summary = classify(runs, args.min_runs)
    if verdict == "dead":
        newest = max(runs, key=lambda run: run.get("created_at") or "")
        print(
            command(
                "error", dead_message(args.workflow, summary, newest.get("html_url") or "")
            )
        )
        return 1
    if verdict == "unknown":
        print(
            command("notice", f"guard health: {summary} for {args.workflow} - not checked")
        )
        return 0
    print(f"guard health: {args.workflow} starts ({summary})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
