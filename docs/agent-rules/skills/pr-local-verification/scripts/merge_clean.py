#!/usr/bin/env python3
"""Merge a pull request that is green and clean, without waiting for a human approval.

Owner rule (2026-12-21): "if CI is green and review is clean then merge with admin
privileges, so we don't delay already clean and green PRs."

    merge_clean.sh <pr-number> <verified head> [--merge]

Without `--merge` the script only checks and prints its verdict: nothing is merged.
With `--merge`, and only when every check passes, it runs
`gh pr merge <pr> --merge --admin --match-head-commit <head>`.

Every condition is read from GitHub and from `origin` when the script runs, on the
PR's current head. A condition that fails refuses the merge with one line, and so
does a command that fails: a check that could not be made is not a check that passed.

Conditions, all required:
  1. the PR is open, is not a draft, and its base is `develop`;
  2. its remote head starts with the verified head (8 to 40 hex digits) and GitHub
     reports it `MERGEABLE`;
  3. `CI Success` passed and no check failed, is pending or was cancelled;
  4. it is not stale: the head contains the tip of `origin/develop`, or the PR is
     less than a day old at its base and changes no cross-cutting seam. A merge that
     is clean is merged, not rebased (owner policy, 2026-11-02); a PR that changes a
     seam is rebased whenever develop moved under it (CLAUDE.md mandate 20);
  5. the PR body's last `Review verdict:` line outside a code block is
     `CLEAR at <that head>`;
  6. the last review or comment posted on the PR is a CLEAR for that head: its first
     line is exactly `Adversarial review verdict at <head> — CLEAR` (a review that
     approved the head counts too). Anything posted after it — a finding, a request
     for changes, a note — blocks until a CLEAR is posted after that. No other
     wording is read as a verdict, so no wording can be mistaken for one;
  7. no other open PR into `develop` has its head inside this one.

`--admin` carries the merge past `develop`'s required review and is used for this
case only; any other use needs the owner's explicit word for that PR.
"""

import contextlib
import io
import json
import re
import subprocess
import sys
import time

BASE = "develop"
CI_CHECK = "CI Success"
REF_PREFIX = "refs/merge-clean/"
MIN_HEAD_DIGITS = 8
REBASE_WINDOW_HOURS = 24
MAX_OPEN_PRS = 1000

HEX = re.compile(r"[0-9a-f]+")
DIGITS = re.compile(r"[0-9]+")
# The one form in which a posted verdict is read (condition 6).
POSTED_CLEAR = re.compile(
    r"\**\s*Adversarial review verdict at `?(?P<head>[0-9a-f]{8,40})`?"
    r"\s*[—–-]\s*CLEAR\s*[.!]?\s*\**",
    re.IGNORECASE,
)
# The one line of a PR body that states the final verdict (condition 5).
BODY_VERDICT = re.compile(
    r"\s*(?:[-*]\s+)?\**\s*review verdict\**\s*:(.*)", re.IGNORECASE | re.DOTALL
)
BODY_CLEAR = re.compile(
    r"\s*clear\s+at\s+`?(?P<head>[0-9a-f]{8,40})`?[.!]?\s*\**\s*", re.IGNORECASE
)
# Paths a change to which can break consumers that still merge cleanly (mandate 20:
# proto definitions, port traits, workflow outputs, generated clients).
SEAM = re.compile(
    r"(?:^|/)proto/|\.github/workflows/|docs/openapi/|proximadb\.v1\.rs$"
    r"|[a-z_]*ports?\.rs$|(?:^|/)proximadb-[a-z-]+-ports/|^src/storage/traits/"
    r"|_generated/|(?:^|/)generated/"
)


class Refused(Exception):
    """A condition that does not hold; the message is the reason."""


def done_text(done, limit=400):
    """The message a failed command left: its error output, else its output."""
    text = done.stderr.strip() or done.stdout.strip() or "no output"
    return text[:limit]


def run(args, what, allow_failure=False):
    """Run a command; refuse with why it could not run, unless failure is allowed."""
    try:
        done = subprocess.run(
            args, capture_output=True, text=True, stdin=subprocess.DEVNULL
        )
    except OSError as error:
        raise Refused(f"cannot {what}: {error}") from error
    if done.returncode != 0 and not allow_failure:
        raise Refused(f"cannot {what}: {done_text(done)}")
    return done


def out(args, what, allow_failure=False):
    """A command's output without its end-of-line."""
    return run(args, what, allow_failure).stdout.strip()


def gh_json(args, what, allow_failure=False):
    """A `gh` command's output as JSON; output that is not JSON is a refusal."""
    done = run(["gh", *args], what, allow_failure=allow_failure)
    try:
        return json.loads(done.stdout)
    except ValueError as error:
        raise Refused(f"cannot {what}: {done_text(done, 200)}") from error


def api(path, what):
    """Every page of a REST listing: one that stops at page one is not a listing."""
    pages = gh_json(["api", "--paginate", "--slurp", path], what)
    return [item for page in pages for item in page]


def head_prefix(text):
    """The argument as a lower-case commit prefix, or refuse: it selects the merge."""
    prefix = text.lower()
    if not HEX.fullmatch(prefix) or not MIN_HEAD_DIGITS <= len(prefix) <= 40:
        raise Refused(
            f"the verified head must be {MIN_HEAD_DIGITS} to 40 hex digits, "
            f"not {text!r}"
        )
    return prefix


def pr_number(text):
    """The argument as a pull request number, or refuse."""
    if not DIGITS.fullmatch(text):
        raise Refused(f"the pull request number must be decimal digits, not {text!r}")
    return text


def first_line(body):
    """The first non-empty line of a review or a comment."""
    for line in (body or "").splitlines():
        if line.strip():
            return line.strip()
    return ""


def clears_line(line, head):
    """Whether a line is `Adversarial review verdict at <head> — CLEAR`, for this head."""
    found = POSTED_CLEAR.fullmatch(line)
    return bool(found and head.startswith(found.group("head").lower()))


def posts(reviews, comments):
    """Every review and comment as (when, kind, state, first line, commit), oldest first.

    A review counts when it was submitted and a comment when it was last edited, so
    an old post cannot be moved after a later one by being edited.
    """
    items = []
    for review in reviews:
        state = review.get("state")
        if state == "PENDING":
            raise Refused("an unsubmitted review is pending on the PR")
        items.append(
            (
                review.get("submitted_at") or "",
                "a review",
                state,
                first_line(review.get("body")),
                review.get("commit_id"),
            )
        )
    for comment in comments:
        items.append(
            (
                max(comment.get("created_at") or "", comment.get("updated_at") or ""),
                "a comment",
                None,
                first_line(comment.get("body")),
                None,
            )
        )
    return sorted(items, key=lambda item: item[0])


def is_clear(post, head):
    """Whether a post is a CLEAR for `head`: the line, or an approval made on it."""
    _, kind, state, line, commit = post
    if clears_line(line, head):
        return kind == "a comment" or state != "DISMISSED"
    return kind == "a review" and state == "APPROVED" and commit == head


def latest_word(items, head):
    """Refuse unless the last thing posted on the PR is a CLEAR for `head`."""
    if not items:
        raise Refused(
            "no review verdict is posted on the PR: it has no review and no comment"
        )
    clears = [post for post in items if is_clear(post, head)]
    if not clears:
        raise Refused(
            f"no CLEAR for {head[:9]} is posted: once every finding is settled, post "
            f'"Adversarial review verdict at {head[:9]} — CLEAR" as the first line '
            "of a review or a comment"
        )
    when = items[-1][0]
    later = [post for post in items if post[0] == when and not is_clear(post, head)]
    if later:
        kind, state, line = later[-1][1], later[-1][2], later[-1][3]
        raise Refused(
            f"posted after the latest CLEAR for this head: {kind}"
            + (f", {state}" if state else "")
            + f" at {when}: {line[:160]}"
        )
    return clears[-1], len(clears)


def body_head(body):
    """The head the PR body's last `Review verdict:` line clears, or None.

    A line inside a fenced code block is not the body's own word.
    """
    stated, fence = None, False
    for line in (body or "").splitlines():
        if line.lstrip().startswith("```"):
            fence = not fence
            continue
        if not fence and BODY_VERDICT.fullmatch(line):
            stated = BODY_VERDICT.fullmatch(line).group(1)
    found = BODY_CLEAR.fullmatch(stated) if stated is not None else None
    return found.group("head").lower() if found else None


def feature_list(rev, path):
    """The `[features]` section of a Cargo.toml at `rev`; empty when there is none."""
    shown = run(["git", "show", f"{rev}:{path}"], f"read {path} at {rev[:9]}", True)
    inside, section = False, []
    for line in shown.stdout.splitlines():
        text = line.strip()
        if text.startswith("["):
            inside = text.lower() == "[features]"
        elif inside and text:
            section.append(text)
    return "\n".join(section)


def seam_changed(base, head, path):
    """Whether a change to `path` between `base` and `head` touches a cross-cutting seam."""
    if SEAM.search(path) or path == "Cargo.lock":
        return True
    return path.endswith("Cargo.toml") and feature_list(base, path) != feature_list(
        head, path
    )


def check_pr(pr):
    """Condition 1, and which repository: read the PR; ask again while GitHub computes."""
    inside = out(
        ["git", "rev-parse", "--is-inside-work-tree"],
        "tell whether this is a git checkout",
    )
    if inside != "true":
        raise Refused("this directory is not inside a git checkout")
    repo = gh_json(
        ["repo", "view", "--json", "nameWithOwner"], "tell which repository this is"
    )["nameWithOwner"]
    fields = "state,isDraft,baseRefName,headRefOid,mergeable,title,body"
    view = gh_json(["pr", "view", pr, "--json", fields], "read the PR")
    for _ in range(3):
        if view.get("mergeable") != "UNKNOWN":
            break
        time.sleep(3)
        view = gh_json(["pr", "view", pr, "--json", fields], "read the PR")
    if view["state"] != "OPEN":
        raise Refused(f"the PR is {view['state']}")
    if view["isDraft"]:
        raise Refused("the PR is a draft")
    if view["baseRefName"] != BASE:
        raise Refused(f"the PR's base is {view['baseRefName']}, not {BASE}")
    return repo, view


def check_head(view, want):
    """Condition 2: the remote head is the verified head, and GitHub can merge it."""
    head = view["headRefOid"]
    if not head.startswith(want):
        raise Refused(
            f"the remote head {head[:9]} is not the verified head {want}: it moved "
            "after verification, or the verified head was never pushed"
        )
    if view["mergeable"] != "MERGEABLE":
        raise Refused(f"GitHub reports the PR as {view['mergeable']}, not MERGEABLE")
    return head


def check_ci(pr):
    """Condition 3: `CI Success` passed and every other check is settled."""
    what = "read the PR's checks"
    checks = gh_json(["pr", "checks", pr, "--json", "name,bucket"], what, True)
    if not isinstance(checks, list) or not checks:
        raise Refused(f"cannot {what}: the PR reports none")
    buckets = [(check.get("name"), check.get("bucket")) for check in checks]
    if (CI_CHECK, "pass") not in buckets:
        state = next((b for n, b in buckets if n == CI_CHECK), "absent")
        raise Refused(f"{CI_CHECK} is {state}, not pass")
    unsettled = sorted(
        f"{name} ({bucket})"
        for name, bucket in buckets
        if bucket not in ("pass", "skipping", "neutral")
    )
    if unsettled:
        raise Refused(f"checks that are not settled: {'; '.join(unsettled)[:400]}")
    return len(checks)


def check_not_stale(pr, head, fetch):
    """Condition 4, after fetching: CI's merge of this head still is the merge."""
    fetch(
        [("refs/heads/develop", "develop"), (f"refs/pull/{pr}/head", "head")],
        "fetch the PR's head and develop",
    )
    develop = f"{REF_PREFIX}{pr}/develop"
    resolved = out(["git", "rev-parse", f"{REF_PREFIX}{pr}/head"], "resolve the head")
    if resolved != head:
        raise Refused(f"refs/pull/{pr}/head is {resolved[:9]}, not {head[:9]}")
    contains = run(
        ["git", "merge-base", "--is-ancestor", develop, head],
        "compare with develop",
        True,
    ).returncode
    if contains == 0:
        return "the head contains origin/develop"
    if contains != 1:
        raise Refused(f"cannot compare the head with origin/develop: exit {contains}")

    # develop moved since the head was based on it. The PR's CI ran on the merge of
    # its head with develop as it was then, so that merge stands while the head is
    # young and changes no seam; otherwise the merge result was never built.
    base = out(["git", "merge-base", head, develop], "find the PR's base")
    behind = out(["git", "rev-list", "--count", f"{head}..{develop}"], "count commits")
    changed = out(["git", "diff", "--name-only", base, head], "list the PR's files")
    seams = [path for path in changed.splitlines() if seam_changed(base, head, path)]
    age = time.time() - int(
        out(["git", "show", "-s", "--format=%ct", base], "date the base")
    )
    if seams:
        raise Refused(
            f"develop moved by {behind} commit(s) and the PR changes a cross-cutting "
            f"seam ({', '.join(seams[:3])}): rebase, re-verify, push with a lease, "
            "wait for CI"
        )
    if age > REBASE_WINDOW_HOURS * 3600:
        raise Refused(
            f"the PR's base is {age / 3600:.0f} hours old, past the rebase-daily "
            f"window, and develop moved by {behind} commit(s): rebase, re-verify, "
            "push with a lease, wait for CI"
        )
    return (
        f"based {age / 3600:.0f} h ago; develop moved by {behind} commit(s) and the "
        "PR changes no cross-cutting seam"
    )


def check_contained(pr, head, fetch):
    """Condition 7: no other open PR's head is an ancestor of this head."""
    what = "list the open PRs"
    others = gh_json(
        [
            "pr",
            "list",
            "--state",
            "open",
            "--base",
            BASE,
            "--limit",
            str(MAX_OPEN_PRS),
            "--json",
            "number,headRefOid",
        ],
        what,
    )
    if len(others) >= MAX_OPEN_PRS:
        raise Refused(f"more than {MAX_OPEN_PRS} PRs are open into {BASE}")
    others = [other for other in others if other["headRefOid"] != head]
    if not others:
        return 0
    fetch(
        [
            (f"refs/pull/{other['number']}/head", f"other-{other['number']}")
            for other in others
        ],
        "fetch the other open PRs' heads",
    )
    for other in others:
        code = run(
            [
                "git",
                "merge-base",
                "--is-ancestor",
                f"{REF_PREFIX}{pr}/other-{other['number']}",
                head,
            ],
            f"compare with #{other['number']}",
            True,
        ).returncode
        if code not in (0, 1):
            raise Refused(f"cannot compare with #{other['number']}: exit {code}")
        if code == 0:
            raise Refused(
                f"it contains #{other['number']}, which is still open: "
                "merge that one first"
            )
    return len(others)


def merge_clean(pr, want, do_merge):
    """Check every condition on the PR's current head; merge only with `do_merge`."""
    want = head_prefix(want)
    pr = pr_number(pr)
    repo, view = check_pr(pr)
    head = check_head(view, want)
    checks = check_ci(pr)
    named = body_head(view.get("body"))
    if named is None or not head.startswith(named):
        raise Refused(
            'the PR body\'s last "Review verdict:" line is not "CLEAR at '
            f'<head>" naming {head[:9]}'
        )
    items = posts(
        api(f"repos/{repo}/pulls/{pr}/reviews", "read the PR's reviews"),
        api(f"repos/{repo}/issues/{pr}/comments", "read the PR's comments"),
    )
    verdict, clears = latest_word(items, head)
    refs = []

    def fetch(sources, what):
        refspecs = [f"+{source}:{REF_PREFIX}{pr}/{name}" for source, name in sources]
        refs.extend(refspec.rsplit(":", 1)[-1] for refspec in refspecs)
        run(["git", "fetch", "--quiet", "--no-tags", "origin", *refspecs], what)

    try:
        freshness = check_not_stale(pr, head, fetch)
        others = check_contained(pr, head, fetch)
    finally:
        for ref in reversed(refs):
            run(["git", "update-ref", "-d", ref], "remove a temporary ref", True)

    print(f"CHECK #{pr} {view['title']}")
    print(
        f"   head {head[:9]} is the verified head; {CI_CHECK} pass; "
        f"{checks} checks, none failed, pending or cancelled"
    )
    print(f"   {freshness}")
    print(f"   PR body: Review verdict: CLEAR at {named}")
    print(
        f"   last post on the PR: CLEAR for this head ({verdict[1]}"
        + (f", {verdict[2]}" if verdict[2] else "")
        + f", {verdict[0]}); {clears} CLEAR(s) posted"
    )
    print(f"   contains the head of no other open PR ({others} compared)")
    if not do_merge:
        print(f"MERGE READY #{pr}: dry run, nothing merged; add --merge to merge")
        return
    run(
        ["gh", "pr", "merge", pr, "--merge", "--admin", "--match-head-commit", head],
        f"merge #{pr}",
    )
    after = gh_json(
        ["pr", "view", pr, "--json", "state,mergeCommit"],
        "read the PR after the merge",
    )
    if after.get("state") != "MERGED":
        raise Refused(f"the merge was requested, but the PR is {after.get('state')}")
    merged_as = (after.get("mergeCommit") or {}).get("oid", "?")
    print(f"MERGED #{pr}: {head[:9]} is on {BASE} as {merged_as[:9]}")


def self_test():
    """The readers against the shapes they must refuse; prints how many cases ran."""
    head = "07795d8c9a26a6e30f217d7bfea556440c1692ce"
    ran = 0

    def expect(got, want):
        nonlocal ran
        ran += 1
        if got != want:
            raise AssertionError(f"got {got!r}, wanted {want!r}")

    def refuses(call, *args):
        nonlocal ran
        ran += 1
        try:
            call(*args)
        except Refused:
            return
        raise AssertionError(f"{call.__name__}{args!r} did not refuse")

    def review(state, line, at, commit=head):
        return {"state": state, "body": line, "submitted_at": at, "commit_id": commit}

    def comment(line, at, edited=None):
        return {"body": line, "created_at": at, "updated_at": edited or at}

    # Only the one line is a CLEAR, and only for the head it names.
    clear = "**Adversarial review verdict at `07795d8c9` — CLEAR**"
    for line in (
        clear,
        "Adversarial review verdict at 07795d8c9 — CLEAR",
        "**Adversarial review verdict at 07795D8C9 – CLEAR.**",
        "Adversarial review verdict at `07795d8c9a26` — CLEAR",
    ):
        expect(clears_line(line, head), True)
    for line in (
        "Adversarial review at 07795d8c9: the build is clean and the cache is clear "
        "on write; two P2 are open, do not merge.",
        "Review: not approved — fix the reader race first.",
        "Review: I approve the approach, but BLOCKED for now",
        "verdict at 07795d8c9 — round 1 CLEAR, round 2 BLOCKED",
        "— NOT\tCLEAR",
        "— NOT\u00a0CLEAR",
        "NOT_CLEAR",
        "> Adversarial review verdict at 07795d8c9 — CLEAR",
        "## Findings",
        "Verdict: 2 P1 open in the reader.",
        "Review: requested changes on the reader race.",
        "**Adversarial review verdict at `07795d8c9` — NOT CLEAR: no P1, two P2 open.**",
        "**Adversarial review verdict — BLOCKED at `07795d8c9`**",
        "VERDICT: CLEAR at 07795d8c9 — merge approved",
        "Adversarial review verdict at 07795d8c9 — CLEARLY fine",
        "Adversarial review verdict at 07795d8c9 — CLEAR, two P2 open",
        "Adversarial review verdict at 07795d8c9 — CLEAR: no findings",
        "**Adversarial review verdict at `6e0602bf6` — CLEAR**",
        "Adversarial review verdict at `07795d8` — CLEAR",
    ):
        expect(clears_line(line, head), False)

    # The last post must be the CLEAR.
    blocked = "**Adversarial review verdict — BLOCKED at `07795d8c9`**"
    notes = "**Adversarial review verdict at `07795d8c9` — NOT CLEAR: 2 P2 open.**"
    one, two = "2026-12-22T10:00:00Z", "2026-12-22T12:00:00Z"
    expect(
        latest_word(
            posts([review("COMMENTED", notes, one)], [comment(clear, two)]), head
        )[1],
        1,
    )
    expect(
        latest_word(
            posts(
                [review("CHANGES_REQUESTED", "Please fix.", one)], [comment(clear, two)]
            ),
            head,
        )[1],
        1,
    )
    expect(latest_word(posts([review("APPROVED", "LGTM", two)], []), head)[1], 1)
    for later in (
        [review("COMMENTED", blocked, two)],
        [review("CHANGES_REQUESTED", "Please fix the race in the reader.", two)],
        [
            review(
                "COMMENTED",
                "## Findings\n1. P1 in the reader.\n**Review verdict: NOT CLEAR at 07795d8c9**",
                two,
            )
        ],
        [review("DISMISSED", clear, two)],
    ):
        refuses(latest_word, posts(later, [comment(clear, one)]), head)
    for later in (
        [comment("Thanks — looking at the follow-up now.", two)],
        [comment("Adversarial review verdict at `6e0602bf6` — CLEAR", two)],
        [comment("```\n" + clear + "\n```", two)],
    ):
        refuses(latest_word, posts([], [comment(clear, one), *later]), head)
    # Only a refusal, no CLEAR at all.
    refuses(latest_word, posts([review("COMMENTED", blocked, two)], []), head)
    refuses(latest_word, posts([], [comment("Verdict: 2 P1 open.", two)]), head)
    refuses(latest_word, posts([], []), head)
    # An approval made on another commit is not a CLEAR of this head.
    refuses(
        latest_word,
        posts([review("APPROVED", "LGTM", two, commit="6e0602bf60")], []),
        head,
    )
    # Two posts in the same second: one of them not a CLEAR, so not clean.
    refuses(
        latest_word,
        posts([review("COMMENTED", blocked, two)], [comment(clear, two)]),
        head,
    )
    # An old comment edited after the CLEAR is a later post; an old review is not.
    refuses(
        latest_word,
        posts([], [comment(clear, one), comment("Round 1 notes.", one, two)]),
        head,
    )
    expect(
        latest_word(
            posts([review("COMMENTED", notes, one)], [comment(clear, two)]), head
        )[1],
        1,
    )
    refuses(posts, [review("PENDING", "", two)], [])

    # The body's last "Review verdict:" line outside a code block clears the head.
    expect(body_head("## Review\nReview verdict: CLEAR at `07795d8c9`\n"), "07795d8c9")
    expect(body_head("- **Review verdict**: CLEAR at 07795d8c9."), "07795d8c9")
    expect(
        body_head("Review verdict: CLEAR at `07795d8c9a26`\nmore text"), "07795d8c9a26"
    )
    for body in (
        "Review verdict: CLEAR at 07795d8c9\nReview verdict: BLOCKED at 07795d8c9",
        "Review verdict: **CLEAR at 07795d8c9**",
        "1. Review verdict: CLEAR at 07795d8c9",
        "Review verdict: CLEAR at 07795d8c9?",
        "Review verdict: CLEAR at `07795d8`",
        "Review verdict: CLEAR WITH NOTES at 07795d8c9",
        "The review returned CLEAR; all fixed or refuted.",
        "> Review verdict: CLEAR at 07795d8c9",
        "```\nReview verdict: CLEAR at 07795d8c9\n```",
        "## Summary\n```\nReview verdict: CLEAR at 07795d8c9",
    ):
        expect(body_head(body), None)

    # A cross-cutting seam, and only one.
    for path in (
        "proto/proximadb/v1/collection_types.proto",
        "crates/foundation/proximadb-proto/src/proximadb.v1.rs",
        ".github/workflows/ci.yml",
        "docs/openapi/proximadb-openapi.yaml",
        "src/storage/traits/mod.rs",
        "crates/query/proximadb-execution-contracts/src/ports.rs",
        "clients/python/src/proximadb_sdk/v1/_generated/rest.py",
        "Cargo.lock",
    ):
        expect(SEAM.search(path) is not None or path == "Cargo.lock", True)
    for path in (
        "src/storage/engines/sst/search/mod.rs",
        "tests/ann_quality_eval.rs",
        "Cargo.toml",
    ):
        expect(SEAM.search(path) is None, True)

    # The arguments select what is merged, so they cannot be empty, short or padded.
    expect(head_prefix("07795D8C9"), "07795d8c9")
    expect(head_prefix(head), head)
    expect(pr_number("2740"), "2740")
    for bad in ("", "6", "07795d8", "64dd2d673\n", "2740; echo INJECTED", "x" * 41):
        refuses(head_prefix, bad)
    for bad in ("", "２７４０", "2740\n", "-1", "27 40"):
        refuses(pr_number, bad)

    # Anything on the command line but `<pr> <head> [--merge]` is a usage error.
    with contextlib.redirect_stdout(io.StringIO()):
        expect(main(["2740", "abc12345", "--dry-run"]), 2)
        expect(main(["2740", "abc12345", "--merge", "extra"]), 2)
        expect(main(["--merge"]), 2)
        expect(main(["--", "2740", "abc12345"]), 2)

    print(f"SELF-TEST OK: {ran} cases")


def main(argv):
    """`<pr> <head> [--merge]`, or `--self-test`; 0, 1 (refused) or 2 (usage)."""
    usage = "usage: merge_clean.sh <pr-number> <verified head> [--merge]"
    if argv == ["--self-test"]:
        self_test()
        return 0
    flags = [arg for arg in argv if arg.startswith("-")]
    args = [arg for arg in argv if not arg.startswith("-")]
    if flags not in ([], ["--merge"]) or len(args) != 2:
        print(usage)
        return 2
    try:
        merge_clean(args[0], args[1], flags == ["--merge"])
    except Refused as reason:
        print(f"MERGE REFUSED #{args[0]}: {reason}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
