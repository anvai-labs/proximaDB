#!/bin/bash
# Trial-merge branches onto origin/develop and run the duplication gates on each result,
# without touching any branch or worktree: each single branch, every pair, and the whole
# set. Two branches can each be MERGEABLE alone and still conflict with each other.
#
#   usage: trial_merge.sh <ref> [<ref> ...]
#          CHECK='<cargo check arguments>' trial_merge.sh ...   also compile-check each result
#   e.g.  CHECK='-p proximadb --lib --bins' trial_merge.sh feat/a feat/b feat/c
#
# The merges are made with plumbing (merge-tree + commit-tree), so only unreferenced
# trial commits are created; each result is checked out in a throwaway detached worktree.
# Prints ONE line per combination. Logs: /tmp/proxima-trial-merge/<n>.<kind>.log
set -u

OUT="${OUT:-/tmp/proxima-trial-merge}"
SLOT="$HOME/.claude/plans/notes/cargo_slot.sh"
[ $# -ge 1 ] || { echo "usage: trial_merge.sh <ref> [<ref> ...]"; exit 2; }
mkdir -p "$OUT"
rm -f "$OUT"/*.log 2>/dev/null

# Resolve every ref once; a name that does not exist is reported, not guessed.
REFS=()
for ref in "$@"; do
  git rev-parse --verify -q "$ref^{commit}" >/dev/null || { echo "TRIAL $ref: not a commit"; exit 2; }
  REFS+=("$ref")
done
BASE="$(git rev-parse --verify -q origin/develop^{commit})" || { echo "TRIAL: origin/develop not found (git fetch origin develop)"; exit 2; }

# Merge the given refs in order onto the base. On success sets TRIAL_COMMIT; on a
# conflict sets TRIAL_CONFLICT to the ref that conflicted and returns 1.
merge_refs() {
  local c tree ref sha
  c="$BASE"
  TRIAL_CONFLICT=""
  for ref in "$@"; do
    sha="$(git rev-parse --verify -q "$ref^{commit}")" || { TRIAL_CONFLICT="$ref (unresolved)"; return 1; }
    if tree="$(git merge-tree --write-tree "$c" "$sha" 2>/dev/null)"; then
      c="$(git commit-tree "$tree" -p "$c" -p "$sha" -m "trial merge")"
    else
      TRIAL_CONFLICT="$ref"
      return 1
    fi
  done
  TRIAL_COMMIT="$c"
}

report_conflict() {
  BAD=$((BAD + 1))
  printf 'TRIAL %-34s CONFLICT (%s)\n' "$1" "$TRIAL_CONFLICT"
}

check_result() {
  # check_result <label> <n>
  local label="$1" n="$2" tmp clones ratchet check="check skipped"
  tmp="$(mktemp -d "$OUT/tree.XXXXXX")"
  rmdir "$tmp"
  git worktree add --detach -q "$tmp" "$TRIAL_COMMIT" >/dev/null 2>&1 || { BAD=$((BAD + 1)); printf 'TRIAL %-34s WORKTREE_FAILED\n' "$label"; return; }
  ( cd "$tmp" && make dup-new-clones-check ) > "$OUT/$n.clones.log" 2>&1 && clones="clones OK" || clones="CLONES NEW"
  ( cd "$tmp" && make dup-ratchet-check ) > "$OUT/$n.ratchet.log" 2>&1 && ratchet="ratchet OK" || ratchet="RATCHET OVER"
  if [ -n "${CHECK:-}" ]; then
    if [ -x "$SLOT" ]; then
      ( cd "$tmp" && RUSTC_WRAPPER="${RUSTC_WRAPPER:-sccache}" "$SLOT" cargo check $CHECK ) > "$OUT/$n.check.log" 2>&1 \
        && check="check OK" || check="CHECK FAILED"
    else
      ( cd "$tmp" && cargo check $CHECK ) > "$OUT/$n.check.log" 2>&1 && check="check OK" || check="CHECK FAILED"
    fi
  fi
  git worktree remove --force "$tmp" >/dev/null 2>&1
  if [ "$clones" != "clones OK" ] || [ "$ratchet" != "ratchet OK" ] || [ "$check" = "CHECK FAILED" ]; then
    BAD=$((BAD + 1))
  fi
  printf 'TRIAL %-34s %s | %s | %s\n' "$label" "$clones" "$ratchet" "$check"
}

n=0
BAD=0
# Each single branch against develop.
for ref in "${REFS[@]}"; do
  n=$((n + 1))
  if merge_refs "$ref"; then check_result "$ref" "$n"; else report_conflict "$ref"; fi
done
# Every pair.
if [ "${#REFS[@]}" -ge 2 ]; then
  for ((i = 0; i < ${#REFS[@]}; i++)); do
    for ((j = i + 1; j < ${#REFS[@]}; j++)); do
      n=$((n + 1))
      if merge_refs "${REFS[$i]}" "${REFS[$j]}"; then
        check_result "${REFS[$i]} + ${REFS[$j]}" "$n"
      else
        report_conflict "${REFS[$i]} + ${REFS[$j]}"
      fi
    done
  done
fi
# The whole set.
if [ "${#REFS[@]}" -ge 3 ]; then
  n=$((n + 1))
  if merge_refs "${REFS[@]}"; then check_result "all ${#REFS[@]}" "$n"; else report_conflict "all ${#REFS[@]}"; fi
fi
echo "TRIAL_DONE — $BAD of $n combination(s) need attention; logs in $OUT"
[ "$BAD" -eq 0 ]
