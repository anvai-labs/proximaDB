#!/usr/bin/env bash
# Every tracked Cargo.lock agrees with its manifests.
#
# CI builds each workspace with --locked, one lane per workspace, so a
# dependency added to the root crate fails a path-dependent workspace's lane
# only after a full CI run (#2755: `socket2` added to the root crate, the lock
# of integrations/anvai-reader/qualification/native-sql was missing it). This
# runs the same resolution for every lock file, without building anything.
set -u
root="$(git rev-parse --show-toplevel)" || exit 2
command -v cargo >/dev/null || {
  echo "lockfiles-check: cargo is not on PATH; nothing was checked" >&2
  exit 2
}
failed=0
count=0
while IFS= read -r lock; do
  count=$((count + 1))
  dir="$root/$(dirname "$lock")"
  if out=$(cd "$dir" && cargo metadata --locked --format-version 1 2>&1 >/dev/null); then
    echo "  [OK]   $lock"
  else
    failed=$((failed + 1))
    echo "  [FAIL] $lock"
    printf '%s\n' "$out" | tail -4 | sed 's/^/         /'
    echo "         fix: (cd $(dirname "$lock") && cargo update -w --offline), then commit the lock"
  fi
done < <(git -C "$root" ls-files '*Cargo.lock')
if [ "$count" -eq 0 ]; then
  echo "lockfiles-check: no tracked Cargo.lock found" >&2
  exit 2
fi
if [ "$failed" -ne 0 ]; then
  echo "lockfiles-check: FAILED, $failed of $count lock file(s) disagree with their manifests" >&2
  exit 1
fi
echo "lockfiles-check: OK, $count lock file(s) agree with their manifests"
