#!/bin/bash
# Build an integration base for work that must stack on branches which are not merged
# yet, without checking anything out: a new local branch whose tree is origin/develop
# plus every given ref, in the order given.
#
#   usage: stack_base.sh <new-branch> <ref> [<ref> ...] [--push]
#
# Nothing existing is moved. An invalid or existing branch name, or a ref that conflicts,
# is reported and nothing is created. Needs git >= 2.38 (`git merge-tree --write-tree`).
# Worktrees then start from the base with: scripts/worktree.sh new <type/topic> <base>
# (push it first). Once the stacked branches merge, rebase each dependent branch with
#   git rebase --onto origin/develop <old base> <branch>
set -u

[ $# -ge 2 ] || { echo "usage: stack_base.sh <new-branch> <ref> [<ref> ...] [--push]"; exit 2; }
NAME="$1"
shift
PUSH=0
REFS=()
for ref in "$@"; do
  if [ "$ref" = "--push" ]; then PUSH=1; else REFS+=("$ref"); fi
done
[ "${#REFS[@]}" -ge 1 ] || { echo "stack_base: no refs given"; exit 2; }
# A name git would read as an option, or that is not a valid branch name, is refused
# before it reaches `git branch`.
case "$NAME" in
  -*) echo "stack_base: invalid branch name: $NAME"; exit 2 ;;
esac
git check-ref-format --branch "$NAME" >/dev/null 2>&1 || { echo "stack_base: invalid branch name: $NAME"; exit 2; }
git show-ref --verify --quiet "refs/heads/$NAME" && { echo "stack_base: branch $NAME already exists"; exit 2; }
BASE="$(git rev-parse --verify -q origin/develop^{commit})" || { echo "stack_base: origin/develop not found (git fetch origin develop)"; exit 2; }
git merge-tree --write-tree "$BASE" "$BASE" >/dev/null 2>&1 \
  || { echo "stack_base: git merge-tree --write-tree is unavailable (needs git >= 2.38)"; exit 2; }

c="$BASE"
for ref in "${REFS[@]}"; do
  sha="$(git rev-parse --verify -q "$ref^{commit}")" || { echo "stack_base: $ref is not a commit"; exit 2; }
  if tree="$(git merge-tree --write-tree "$c" "$sha" 2>/dev/null)"; then
    c="$(git commit-tree "$tree" -p "$c" -p "$sha" -m "Merge branch '$ref' into $NAME")"
  else
    echo "stack_base: CONFLICT merging $ref — resolve that pair before stacking on both"
    exit 1
  fi
done
git branch -- "$NAME" "$c" || exit 1
echo "stack_base: $NAME = ${c:0:9} (develop $(git rev-parse --short=9 "$BASE") + ${#REFS[@]} ref(s))"
if [ "$PUSH" -eq 1 ]; then
  git push origin "$NAME" || exit 1
  echo "stack_base: pushed origin/$NAME"
fi
