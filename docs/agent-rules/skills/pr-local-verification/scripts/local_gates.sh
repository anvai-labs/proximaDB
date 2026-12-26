#!/bin/bash
# Run every deterministic local gate of a worktree and print ONE line per gate.
#
#   usage: local_gates.sh [worktree]        (default: the directory it is called from)
#
# The exit status is non-zero when any gate fails. Each gate's full log is kept under
# $LOGDIR (default /tmp/proximadb-local-gates/<worktree-name>/). A FAIL line carries the
# gate's last error lines, so the log is read only when needed.
set -u

W="${1:-$PWD}"
[ -d "$W/.git" ] || [ -f "$W/.git" ] || { echo "GATES FAIL: $W is not a git worktree"; exit 2; }
NAME="$(basename "$W")"
LOGDIR="${LOGDIR:-/tmp/proximadb-local-gates/$NAME}"
mkdir -p "$LOGDIR"

# The chain needs a python3 that imports yaml (qa-gate-summary-check) and a GNU base64 on
# PATH (release-evidence-contract-check runs test_release_smoke.py, whose Homebrew cases
# call `base64 -w0`, which the BSD/macOS base64 rejects). Find them once.
find_python() {
  local c
  for c in "${PYTHON:-}" python3 \
    /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 \
    /usr/local/bin/python3 /opt/homebrew/bin/python3; do
    [ -n "$c" ] && command -v "$c" >/dev/null 2>&1 || continue
    if "$c" -c 'import yaml' >/dev/null 2>&1; then command -v "$c"; return 0; fi
  done
  return 1
}
PY="$(find_python)" || {
  echo "GATES FAIL: no python3 here can 'import yaml' (install PyYAML, or set PYTHON=<path>)"
  exit 2
}
BINDIR="$LOGDIR/pybin"
GNUBIN="$LOGDIR/gnubin"
mkdir -p "$BINDIR" "$GNUBIN"
ln -sf "$PY" "$BINDIR/python3"
if ! base64 --version 2>/dev/null | grep -q GNU && command -v gbase64 >/dev/null 2>&1; then
  ln -sf "$(command -v gbase64)" "$GNUBIN/base64"
fi
if ! "$GNUBIN/base64" --version 2>/dev/null | grep -q GNU && ! base64 --version 2>/dev/null | grep -q GNU; then
  echo "WARN: no GNU base64 (gbase64) found; release-evidence-contract-check will fail on test_release_smoke.py"
fi
export PATH="$BINDIR:$GNUBIN:$PATH"
export PYTHON="$PY"

cd "$W" || exit 2
passed=0
failed=0
failed_names=()

gate() {
  # gate <name> <command...>
  local name="$1" log="$LOGDIR/$1.log" started code
  shift
  started=$(date +%s)
  "$@" > "$log" 2>&1
  code=$?
  if [ "$code" -eq 0 ]; then
    passed=$((passed + 1))
    printf 'PASS %s (%ss)\n' "$name" "$(( $(date +%s) - started ))"
  else
    failed=$((failed + 1))
    failed_names+=("$name")
    printf 'FAIL %s (%ss)\n' "$name" "$(( $(date +%s) - started ))"
    # The lines that say why: compiler errors, make failures, a gate's own ERROR line, and
    # the clone pairs the per-clone gate lists ("<file>:a-b  <->  <file>:c-d  (N lines)",
    # two spaces around the arrow). Anchored at line start so the output of passing tests
    # (which may contain the word FAIL) is not mistaken for the reason.
    grep -E '^[[:space:]]*(error(\[E[0-9]+])?:|make(\[[0-9]+\])?: \*\*\*|ERROR:|FAIL:|found [0-9]+ new|doc-references: NEW|NEW integration tests|[A-Za-z][A-Za-z -]*check failed|(tests|src|crates|clients|apps|scripts)/[^ ]+  <->  )' "$log" \
      | head -5 | cut -c1-200 | sed 's/^[[:space:]]*/     /'
  fi
}

# The repo's umbrella chain: fmt, qa-gate wiring, commit contract, docs claims, status
# freshness, document references, env gates, both duplication gates, the release-evidence
# contract, orphan files.
gate work-commit-check make work-commit-check
# Guards CI runs outside that chain (doc references and env gates are already in it).
gate td-adr-unique python3 scripts/check_td_adr_unique.py
# The rest of the Docs Validation job. A TD that names a deleted test failed there after
# every gate here had passed (PR #2760).
gate td-status-consistency python3 scripts/check_td_status_consistency.py
gate td-cited-tests python3 scripts/check_td_cited_tests.py
gate docs-site-coverage python3 scripts/check_docs_site_coverage.py
gate benchmark-evidence python3 scripts/validate_benchmark_evidence.py
gate perf-claims python3 scripts/check_perf_claims.py

echo "GATES: $passed passed, $failed failed${failed_names[*]:+ (failed: ${failed_names[*]})} — logs in $LOGDIR"
[ "$failed" -eq 0 ]
