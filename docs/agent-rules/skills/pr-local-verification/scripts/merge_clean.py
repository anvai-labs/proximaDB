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
  2. its remote head is the verified head (at least eight hex digits of it);
  3. `CI Success` passed and no check failed, is pending or was cancelled;
  4. it is not stale: the head contains the tip of `origin/develop`;
  5. the PR body's last `Review verdict:` line is `CLEAR at <that head>`;
  6. the latest verdict posted on the PR (a review or a comment) is CLEAR and names
     that head, and nothing posted after it refuses: a review that requested changes,
     a NOT CLEAR or a BLOCKED;
  7. no other open PR's head is contained in this one.

How a posted verdict is read: from the first non-empty line of the review or the
comment when it says "review" or "verdict", or from a line that begins with the word
"verdict". The verdict is the first verdict word on that line, so "NOT CLEAR" is
never read as "CLEAR". A CLEAR counts for a head only when its line names the head
(a review also names it through the commit it was made on). Post it as
`Adversarial review verdict at <head> — CLEAR`.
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

HEX = re.compile(r"^[0-9a-f]+$")
# A commit name in a verdict line: eight to forty hex digits, not part of a longer word.
COMMIT = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{7,40}(?![0-9a-fA-F])")
# Words that refuse. "NOT CLEAR" starts before "CLEAR", so the leftmost match wins.
REFUSING = re.compile(
    r"\b(?:not[ \-]+(?:clear|clean)|blocked|changes[ \-]+requested"
    r"|request[ \-]+changes)\b",
    re.IGNORECASE,
)
PASSING = re.compile(r"\b(?:clear|clean|approved?|lgtm)\b", re.IGNORECASE)
STATED = re.compile(r"\b(?:review|verdict)\b", re.IGNORECASE)
VERDICT_FIRST = re.compile(r"\W*verdict\b", re.IGNORECASE)
# The one line in a PR body that states the final verdict.
BODY_LINE = re.compile(
    r"^\s*(?:[-*]\s+)?(?:\*\*)?review verdict(?:\*\*)?\s*:\s*(.+?)\s*(?:\*\*)?\s*$",
    re.IGNORECASE,
)
BODY_CLEAR = re.compile(r"^clear\s+at\s+`?([0-9a-f]{7,40})`?[.!]?$", re.IGNORECASE)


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
    prefix = (text or "").lower()
    if not HEX.match(prefix) or not MIN_HEAD_DIGITS <= len(prefix) <= 40:
        raise Refused(
            f"the verified head must be {MIN_HEAD_DIGITS} to 40 hex digits, "
            f"not {text!r}"
        )
    return prefix


def names_head(line, head):
    """Whether a verdict line names `head`, by a prefix long enough to be one."""
    return any(
        len(name) >= MIN_HEAD_DIGITS and head.startswith(name.lower())
        for name in COMMIT.findall(line or "")
    )


def line_verdict(line):
    """The verdict a line states: 'CLEAR', 'NOT CLEAR', or None when it states none."""
    refusing = REFUSING.search(line)
    passing = PASSING.search(line)
    if passing and not (refusing and refusing.start() < passing.start()):
        return "CLEAR"
    if refusing:
        return "NOT CLEAR"
    return None


def posted_verdict(body):
    """The verdict a review or a comment states, and the line that states it.

    A verdict line is the first non-empty line when it says "review" or "verdict",
    or any line that begins with the word "verdict". The verdict is the first
    verdict word on that line.
    """
    first = True
    for line in (body or "").splitlines():
        text = line.strip()
        if not text:
            continue
        stated = STATED.search(text) if first else VERDICT_FIRST.match(text)
        first = False
        if not stated:
            continue
        verdict = line_verdict(text)
        if verdict:
            return verdict, text
    return None


def posted_items(reviews, comments, head):
    """Every review and comment that states a verdict, oldest first.

    Each item is (when, verdict, names the head, what it is, its line). A review that
    requested changes refuses whatever its body says. A refusing item counts at the
    time it was last edited and a CLEAR at the time it was posted, so editing an old
    CLEAR cannot move it after a later refusal. A review GitHub dismissed is not a
    CLEAR; dismissed, it still refuses when its words refuse.
    """
    items = []
    for review in reviews:
        state = review.get("state")
        if state == "PENDING":
            raise Refused("an unsubmitted review is pending on the PR")
        found = posted_verdict(review.get("body"))
        verdict, line = found if found else (None, "")
        if state == "CHANGES_REQUESTED":
            verdict = "NOT CLEAR"
        elif state == "APPROVED" and verdict is None:
            verdict = "CLEAR"
        if verdict is None or (state == "DISMISSED" and verdict == "CLEAR"):
            continue
        named = review.get("commit_id") == head or names_head(line, head)
        items.append(
            (review.get("submitted_at"), verdict, named, f"a review, {state}", line)
        )
    for comment in comments:
        found = posted_verdict(comment.get("body"))
        if not found:
            continue
        verdict, line = found
        when = comment.get("created_at")
        if verdict != "CLEAR":
            when = max(when, comment.get("updated_at") or when)
        items.append((when, verdict, names_head(line, head), "a comment", line))
    return sorted(items, key=lambda item: item[0] or "")


def body_verdict(body):
    """The PR body's last `Review verdict:` line, without the label."""
    last = None
    for line in (body or "").splitlines():
        found = BODY_LINE.match(line)
        if found:
            last = found.group(1).strip()
    return last


def check_pr(pr):
    """Conditions 1 and 2: read the PR and confirm that its head is the verified one."""
    if not pr.isdigit():
        raise Refused(f"the pull request number must be digits, not {pr!r}")
    inside = run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        "tell whether this is a git checkout",
    ).stdout.strip()
    if inside != "true":
        raise Refused("this directory is not inside a git checkout")
    repo = gh_json(
        ["repo", "view", "--json", "nameWithOwner"], "tell which repository this is"
    )["nameWithOwner"]
    fields = "number,state,isDraft,baseRefName,headRefOid,mergeable,title,body"
    view = gh_json(["pr", "view", pr, "--json", fields], "read the PR")
    if view["state"] != "OPEN":
        raise Refused(f"the PR is {view['state']}")
    if view["isDraft"]:
        raise Refused("the PR is a draft")
    if view["baseRefName"] != BASE:
        raise Refused(f"the PR's base is {view['baseRefName']}, not {BASE}")
    # GitHub computes mergeability on demand: the first read after a change says
    # UNKNOWN. Ask again a few times; one that never answers is not a MERGEABLE.
    for _ in range(3):
        if view.get("mergeable") != "UNKNOWN":
            break
        time.sleep(3)
        view = gh_json(["pr", "view", pr, "--json", fields], "read the PR")
    return repo, view


def check_head(view, want):
    """Condition 2: the remote head is the verified head, and GitHub can merge it."""
    head = view["headRefOid"]
    if not head.startswith(want):
        raise Refused(
            f"the remote head {head[:9]} is not the verified head {want}: "
            "it moved after verification"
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


def check_body(view, head):
    """Condition 5: the body's last `Review verdict:` line clears this head."""
    stated = body_verdict(view.get("body"))
    found = BODY_CLEAR.match(stated or "")
    if not found or not head.startswith(found.group(1).lower()):
        raise Refused(
            'the PR body does not end with the line "Review verdict: CLEAR at '
            f'<head>" naming {head[:9]} (its last such line: {stated!r})'
        )
    return stated


def check_verdicts(repo, pr, head):
    """Condition 6: the latest posted verdict is a CLEAR that names this head."""
    reviews = api(f"repos/{repo}/pulls/{pr}/reviews", "read the PR's reviews")
    comments = api(f"repos/{repo}/issues/{pr}/comments", "read the PR's comments")
    items = posted_items(reviews, comments, head)
    if not items:
        raise Refused(
            "no review verdict is posted on the PR: no review and no comment states one"
        )
    when, verdict, named, kind, line = items[-1]
    if verdict != "CLEAR":
        raise Refused(
            f"the latest posted verdict is {verdict} ({kind}, {when}): {line[:160]}"
        )
    if not named:
        raise Refused(
            f"the latest CLEAR ({kind}, {when}) does not name the current head "
            f"{head[:9]}: post the verdict for that head"
        )
    return len(items), kind, when


def check_not_stale(pr, head, fetch):
    """Condition 4, after fetching: the head contains the tip of develop."""
    fetch(
        [("refs/heads/develop", "develop"), (f"refs/pull/{pr}/head", "head")],
        "fetch the PR's head and develop",
    )
    resolved = {
        name: run(
            ["git", "rev-parse", f"{REF_PREFIX}{pr}/{name}"], f"resolve {name}"
        ).stdout.strip()
        for name in ("develop", "head")
    }
    if resolved["head"] != head:
        raise Refused(
            f"refs/pull/{pr}/head is {resolved['head'][:9]}, not the PR head {head[:9]}"
        )
    behind = run(
        ["git", "rev-list", "--count", f"{head}..{REF_PREFIX}{pr}/develop"],
        "count the commits develop is ahead",
    ).stdout.strip()
    if behind != "0":
        raise Refused(
            f"develop moved: {behind} commit(s) of origin/develop are not in the "
            "head: rebase, re-verify, push with a lease, wait for CI"
        )
    return resolved["develop"]


def check_contained(pr, head, fetch):
    """Condition 7: no other open PR's head is an ancestor of this head."""
    others = gh_json(
        [
            "pr",
            "list",
            "--state",
            "open",
            "--base",
            BASE,
            "--limit",
            "500",
            "--json",
            "number,headRefOid",
        ],
        "list the open PRs",
    )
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
    repo, view = check_pr(pr)
    head = check_head(view, want)
    checks = check_ci(pr)
    stated = check_body(view, head)
    posted = check_verdicts(repo, pr, head)
    refs = []

    def fetch(sources, what):
        refspecs = [f"+{source}:{REF_PREFIX}{pr}/{name}" for source, name in sources]
        refs.extend(refspec.rsplit(":", 1)[-1] for refspec in refspecs)
        run(["git", "fetch", "--quiet", "--no-tags", "origin", *refspecs], what)

    try:
        develop = check_not_stale(pr, head, fetch)
        others = check_contained(pr, head, fetch)
    finally:
        for ref in reversed(refs):
            run(["git", "update-ref", "-d", ref], "remove a temporary ref", True)

    print(f"CHECK #{pr} {view['title']}")
    print(
        f"   head {head[:9]} is the verified head; {CI_CHECK} pass; "
        f"{checks} checks, none failed, pending or cancelled"
    )
    print(f"   contains origin/develop {develop[:9]}: not stale")
    print(f'   PR body: "Review verdict: {stated}"')
    print(
        f"   latest posted verdict: CLEAR ({posted[1]}, {posted[2]}); "
        f"{posted[0]} verdict(s) posted, none refusing after it"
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
    clear = "**Adversarial review verdict at `07795d8c9` — CLEAR**"
    blocked = "**Adversarial review verdict at `6e0602bf6` — NOT CLEAR: 2 P2 open.**"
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

    # A verdict word is a whole word, and the first one on the line is the verdict.
    expect(line_verdict("This CLEARLY needs work"), None)
    expect(line_verdict("Not clear"), "NOT CLEAR")
    expect(line_verdict("NOT-CLEAR"), "NOT CLEAR")
    expect(line_verdict("Round 1: CLEAR. Round 2: BLOCKED"), "CLEAR")
    expect(
        line_verdict("VERDICT: BLOCKED at 6e0602bf6. The rotation half is CLEAR"),
        "NOT CLEAR",
    )
    expect(line_verdict(blocked), "NOT CLEAR")
    expect(
        line_verdict("**Adversarial review verdict — BLOCKED at `6e0602bf6`**"),
        "NOT CLEAR",
    )
    expect(line_verdict("**Review of `a1ab43669` — NOT CLEAR.**"), "NOT CLEAR")
    expect(
        line_verdict("**Independent adversarial review — CLEAN — merge approved**"),
        "CLEAR",
    )
    expect(line_verdict("VERDICT: CLEAN — merge approved"), "CLEAR")

    # Only the first line, or a line that begins with "verdict", states a verdict.
    expect(posted_verdict("I read every file.\nThe owner approved it earlier."), None)
    expect(posted_verdict("SQL CLEAR command\nmore text"), None)
    expect(posted_verdict(blocked), ("NOT CLEAR", blocked))
    expect(
        posted_verdict("Long report.\nVerdict: CLEAR at `07795d8c9`"),
        ("CLEAR", "Verdict: CLEAR at `07795d8c9`"),
    )
    expect(
        posted_verdict("Round 1 was refused.\nVerdict: NOT CLEAR"),
        ("NOT CLEAR", "Verdict: NOT CLEAR"),
    )
    expect(posted_verdict("Verdict: NOT\nCLEAR"), None)

    # A CLEAR names the head by a prefix long enough to be one (eight digits or more).
    expect(names_head("CLEAR at `07795d8c9`", head), True)
    expect(names_head("CLEAR on 07795D8C9 for this PR", head), True)
    expect(names_head("Independent adversarial review — CLEAR", head), False)
    expect(names_head("CLEAR at `07795d8c`", head), True)
    expect(names_head("CLEAR at `07795d8`", head), False)
    expect(names_head("CLEAR at `6e0602bf6`", head), False)
    expect(names_head("the cache was cleared at 1234567890", head), False)

    def review(state, body, at, commit=head):
        return {"state": state, "body": body, "submitted_at": at, "commit_id": commit}

    def comment(body, at, edited=None):
        return {"body": body, "created_at": at, "updated_at": edited or at}

    # A review that requested changes refuses, whatever its body says.
    changes = review(
        "CHANGES_REQUESTED",
        "Please fix the race in the reader.",
        "2026-12-22T20:00:00Z",
    )
    expect(
        posted_items([changes], [comment(clear, "2026-12-22T19:00:00Z")], head)[-1][1],
        "NOT CLEAR",
    )
    # A refusal posted after a CLEAR is the latest verdict.
    later = review("COMMENTED", blocked, "2026-12-22T20:00:00Z")
    expect(
        posted_items([later], [comment(clear, "2026-12-22T19:00:00Z")], head)[-1][1],
        "NOT CLEAR",
    )
    # A CLEAR posted after a refusal is the latest one, and it names the head.
    earlier = review("COMMENTED", blocked, "2026-12-22T19:00:00Z")
    items = posted_items([earlier], [comment(clear, "2026-12-22T20:00:00Z")], head)
    expect(items[-1][1:3], ("CLEAR", True))
    # Editing an old refusal moves it later; editing an old CLEAR does not.
    items = posted_items(
        [],
        [
            comment(clear, "2026-12-22T19:00:00Z", "2026-12-22T23:00:00Z"),
            comment(blocked, "2026-12-22T20:00:00Z", "2026-12-22T22:00:00Z"),
        ],
        head,
    )
    expect(items[-1][1], "NOT CLEAR")
    # A CLEAR that names no head clears nothing here; a review is bound by the
    # commit it was made on.
    unbound = comment("Independent adversarial review — CLEAR", "2026-12-22T20:00:00Z")
    expect(posted_items([], [unbound], head)[-1][1:3], ("CLEAR", False))
    on_head = review(
        "COMMENTED",
        "Independent adversarial review — CLEAR",
        "2026-12-22T20:00:00Z",
    )
    expect(posted_items([on_head], [], head)[-1][2], True)
    other_head = review("APPROVED", "LGTM", "2026-12-22T20:00:00Z", commit="6e0602bf60")
    expect(posted_items([other_head], [], head)[-1][2], False)
    # A dismissed CLEAR is gone; dismissed, refusing words still refuse.
    expect(
        posted_items([review("DISMISSED", clear, "2026-12-22T20:00:00Z")], [], head), []
    )
    expect(
        posted_items([review("DISMISSED", blocked, "2026-12-22T20:00:00Z")], [], head)[
            -1
        ][1],
        "NOT CLEAR",
    )
    refuses(posted_items, [review("PENDING", "", "2026-12-22T20:00:00Z")], [], head)

    # The body's line, and only that line, states the final verdict.
    body = (
        "Round 1: CLEAR. Round 2: BLOCKED\n"
        "round 2 CLEAR WITH NOTES\n"
        "Review verdict: CLEAR at `07795d8c9`"
    )
    expect(body_verdict(body), "CLEAR at `07795d8c9`")
    twice = "Review verdict: CLEAR at 07795d8c9\nReview verdict: BLOCKED at 07795d8c9"
    expect(body_verdict(twice), "BLOCKED at 07795d8c9")
    expect(body_verdict("The review returned CLEAR WITH NOTES; all fixed."), None)
    expect(
        body_verdict("- **Review verdict**: CLEAR at 07795d8c9."), "CLEAR at 07795d8c9."
    )
    expect(BODY_CLEAR.match("CLEAR WITH NOTES at `07795d8c9`"), None)
    expect(BODY_CLEAR.match("CLEAR at `07795d8c9`").group(1), "07795d8c9")

    # The head argument selects what is merged, so it cannot be empty or short.
    expect(head_prefix("07795D8C9"), "07795d8c9")
    expect(head_prefix(head), head)
    for bad in ("", "6", "07795d8", "2740; echo INJECTED", "--web", "07795d8c9 x"):
        refuses(head_prefix, bad)
    # Anything on the command line but `<pr> <head> [--merge]` is a usage error.
    with contextlib.redirect_stdout(io.StringIO()):
        expect(main(["2740", "abc1234", "--dry-run"]), 2)
        expect(main(["2740", "abc1234", "--merge", "extra"]), 2)
        expect(main(["--merge"]), 2)

    print(f"SELF-TEST OK: {ran} cases")


def main(argv):
    """`<pr> <verified head> [--merge]`, or `--self-test`; 0, 1 (refused) or 2 (usage)."""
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
