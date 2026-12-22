#!/bin/bash
# Merge a pull request that is green and clean, without waiting for a human approval
# (owner rule, 2026-12-21). Every condition is checked on the PR's CURRENT head; if any
# fails, nothing is merged and the reason is printed.
#
#   usage: merge_clean.sh <pr-number> <verified head> [--dry-run]
#
# Conditions, all required:
#   - the PR is OPEN, not a draft, and its base is develop;
#   - its remote head is the head that was verified (the one the review and the gates ran on);
#   - `CI Success` passed and no check failed;
#   - the PR body states the review's final verdict, the word CLEAR (not as part of "NOT CLEAR");
#   - the PR is mergeable and merges onto the current develop without a conflict.
# Then: gh pr merge <pr> --merge --admin --match-head-commit <head>
# `--admin` is what carries the merge past develop's required review; it is used for this
# case only. Any other use of --admin needs the owner's explicit word for that PR.
set -u

[ $# -ge 2 ] || { echo "usage: merge_clean.sh <pr-number> <verified head> [--dry-run]"; exit 2; }
PR="$1"; WANT="$2"; DRY="${3:-}"
refuse() { echo "MERGE REFUSED #$PR: $*"; exit 1; }

command -v gh >/dev/null 2>&1 || refuse "gh is not installed"
command -v jq >/dev/null 2>&1 || refuse "jq is not installed"
git fetch origin --quiet 2>/dev/null

json() { gh pr view "$PR" --json "$1" 2>/dev/null; }
fields="number,state,isDraft,baseRefName,headRefOid,mergeable,mergeStateStatus,body,title"
view=$(json "$fields") || refuse "cannot read the PR"
get() { printf '%s' "$view" | jq -r "$1"; }
[ "$(get .state)" = "OPEN" ] || refuse "the PR is $(get .state)"
[ "$(get .isDraft)" = "false" ] || refuse "the PR is a draft"
[ "$(get .baseRefName)" = "develop" ] || refuse "the PR's base is $(get .baseRefName), not develop"
HEAD=$(get .headRefOid)
case "$HEAD" in "$WANT"*) ;; *) refuse "remote head ${HEAD:0:9} is not the verified head $WANT — it moved after verification" ;; esac
[ "$(get .mergeable)" = "MERGEABLE" ] || refuse "mergeable=$(get .mergeable)"

# 1. CI: `CI Success` passed and nothing failed. A skipped check is not a failure.
checks=$(gh pr checks "$PR" 2>/dev/null) || refuse "cannot read the PR's checks"
failed=$(printf '%s\n' "$checks" | awk -F'\t' '$2=="fail"{print $1}' | paste -sd ';' -)
[ -z "$failed" ] || refuse "failed check(s): $failed"
ci=$(printf '%s\n' "$checks" | awk -F'\t' '$1=="CI Success"{print $2}' | head -1)
[ "$ci" = "pass" ] || refuse "CI Success is ${ci:-absent}, not pass"
pending=$(printf '%s\n' "$checks" | awk -F'\t' '$2=="pending"{n++} END{print n+0}')
[ "$pending" -eq 0 ] || refuse "$pending check(s) still pending"

# 2. The review's verdict. Two sources, and both must say CLEAR:
#    (a) the PR body states it — the word CLEAR, not only as part of "NOT CLEAR";
#    (b) the latest verdict posted on the PR — over its reviews and comments, by time —
#        is CLEAR. A first review that said NOT CLEAR or BLOCKED counts as settled only
#        when a later review or comment says CLEAR (the outcome is attached to the PR);
#        the body's own text is not that later word, because a body is not dated.
body=$(get .body)
if ! printf '%s' "$body" | sed 's/NOT CLEAR//g' | grep -qE '(^|[^A-Za-z])CLEAR([^A-Za-z]|$)'; then
  refuse "the PR body does not state the review's final verdict (the word CLEAR, outside \"NOT CLEAR\"): the outcome of the adversarial review must be written there"
fi
repo=$(gh repo view --json nameWithOwner --jq .nameWithOwner 2>/dev/null) || refuse "cannot tell which repository this is"
verdicts=$(
  { gh api "repos/$repo/pulls/$PR/reviews"  --jq '.[] | [.submitted_at, .state, (.body // "")] | @tsv' 2>/dev/null
    gh api "repos/$repo/issues/$PR/comments" --jq '.[] | [.created_at, "COMMENT", .body] | @tsv' 2>/dev/null
  } | awk -F '\t' '{ v = $3; n = 0; while (match(v, /BLOCKED|NOT CLEAR|CLEAR/)) { n++; last = substr(v, RSTART, RLENGTH); v = substr(v, RSTART + RLENGTH) } if (n) print $1 "\t" $2 "\t" last }' | sort
)
[ -n "$verdicts" ] || refuse "no review verdict is posted on the PR: the adversarial review's outcome must be attached to it"
latest=$(printf '%s\n' "$verdicts" | tail -1)
latest_verdict=$(printf '%s' "$latest" | cut -f3)
latest_at=$(printf '%s' "$latest" | cut -f1)
[ "$latest_verdict" = "CLEAR" ] || refuse "the latest posted verdict is $latest_verdict ($latest_at), not CLEAR"
if printf '%s\n' "$verdicts" | awk -F '\t' -v at="$latest_at" '$2=="CHANGES_REQUESTED" && $1 >= at { bad = 1 } END { exit bad }'; then :; else
  refuse "a review requested changes at or after the latest CLEAR"
fi
verdict=CLEAR

# 3. Not stacked on an open PR: a PR that contains another open PR's commits is not merged
#    before that PR is merged (it would land that PR's unreviewed content).
head_is_local() { git cat-file -e "$1^{commit}" 2>/dev/null; }
head_is_local "$HEAD" || git fetch --quiet origin "$HEAD" 2>/dev/null
others=$(gh pr list --state open --base develop --limit 60 --json number,headRefOid --jq '.[] | select(.headRefOid != "'"$HEAD"'") | "\(.number) \(.headRefOid)"' 2>/dev/null)
while read -r num oid; do
  [ -n "$num" ] || continue
  if git fetch --quiet origin "pull/$num/head" >/dev/null 2>&1 && git merge-base --is-ancestor "$oid" "$HEAD" 2>/dev/null; then
    refuse "it contains #$num, which is still open — merge #$num first"
  fi
done <<< "$others"

# 4. Not stale: the verified head merges onto the current develop without a conflict.
if ! git merge-tree --write-tree origin/develop "$HEAD" >/dev/null 2>&1; then
  refuse "the head $(printf '%s' "$HEAD" | cut -c1-9) conflicts with the current develop — rebase and re-verify first"
fi
behind=$(git rev-list --count "$HEAD"..origin/develop 2>/dev/null || echo "?")
echo "MERGE READY #$PR: $(get .title)"
echo "   head ${HEAD:0:9} on develop $(git rev-parse --short=9 origin/develop), $behind commit(s) of develop not in the branch, no conflict"
echo "   CI Success pass, no failed check; review verdict in the body: $verdict; merge state: $(get .mergeStateStatus)"
if [ "$DRY" = "--dry-run" ]; then echo "   (dry run: not merged)"; exit 0; fi

gh pr merge "$PR" --merge --admin --match-head-commit "$HEAD" || refuse "gh pr merge failed"
git fetch origin --quiet 2>/dev/null
if git merge-base --is-ancestor "$HEAD" origin/develop 2>/dev/null; then
  echo "MERGED #$PR: ${HEAD:0:9} is on develop"
else
  echo "MERGED #$PR: merge requested for ${HEAD:0:9}; it is not on origin/develop yet (develop moved, or the merge is still being finalised)"
fi
