# Playbook: local PR verification

Exact commands and the reason each rule exists. Read the section you need; nothing here
replaces the repo's guards, it runs them in the right order and prints one line each.

## 1. One build per edit batch

- A root-crate rebuild takes minutes and every test target links separately. Make every
  edit first, then build once.
- Fix every error in the compiler output before rebuilding. One cycle per slip (an
  unhandled `Result`, a missing `mut`, a `usize` passed as `u64`) is the expensive way.
- One cargo command at a time per worktree. If your machine has a build-slot wrapper — a
  script such as `cargo_slot.sh <command…>` that runs a command while holding one of N
  slots — put heavy cargo through it; for direct calls export `CARGO_INCREMENTAL=0` and,
  when `sccache` is installed, `RUSTC_WRAPPER=sccache`.
- **Cargo's `Fresh` is not evidence.** In this workspace build scripts rerun on every
  invocation, so a run re-checks dependency crates before it reaches yours (minutes), and
  the crate you changed can be reported `Fresh` without being re-linted. Look for the line
  `Checking <your crate> v…` in the log; if it is absent, the unit was not re-checked —
  use a fresh `CARGO_TARGET_DIR` for a definitive lint.

## 2. Lint and check what changed

```bash
cargo clippy -p <crate> --all-targets -- -D warnings                   # a touched leaf crate
cargo clippy -p proximadb --lib --bins --test <touched> -- -D warnings  # the root crate
cargo check -p <crate> --features <lane>                               # each feature lane touched
```

CI's clippy gate is `--lib --bins`; test targets are not linted by CI, so lint them
locally or they rot. Lints in targets this change does not touch are not this change's:
name them in the PR, do not fix them here.

## 3. Tests

```bash
cargo nextest run -p <crate> -E 'test(<module>)'                        # one process per test
RUST_MIN_STACK=67108864 cargo test -p proximadb --test <file> -- --nocapture
```

- `cargo test --lib` shares one process: tests that set environment variables interfere
  with one another and have failed that way, passing under nextest. Use nextest.
- An end-to-end test that starts in-process servers overflows the default 2 MiB test
  stack; `RUST_MIN_STACK` is why the line above carries it.
- Integration tests are flat in `tests/`, each file its own crate; shared fixtures live in
  `tests/common/` and are included with `#[path = "common/<file>.rs"] mod <name>;`.
  A new REST or pgwire test starts from the existing shared fixture `tests/common/pg_server.rs`
  (`TestPgServer::start()`, `rest_client()`, `unique_name`, `db()`) and does not copy
  server scaffolding: the fixture anchors the catalog to its own temp dir (`metadata_url`;
  without the anchor the CWD-relative default shares one catalog across processes and a
  fixed collection name answers 409 — TD-CONV-1), holds its port reservations, and shuts
  down on `Drop`. The per-clone gate fails a new copy of already-duplicated code.
- A new integration file must be executed by a CI lane
  (`scripts/check_ci_lane_coverage.py`). The storage lane runs `tests/*sst*.rs`,
  `tests/*storage*.rs` and `tests/*wal*.rs`; anything else needs a lane's run list.
- Wait for a condition with a bounded poll, not a fixed sleep: right after a flush a
  search can still be answered without touching storage.

## 4. Negative controls

A claim "fails without X" is written only after that probe went red, on that assertion.

1. Commit the real change first, so the probe cannot be mixed with it.
2. Copy the file(s) to change to `/tmp`, mutate ONE thing.
3. Run the test that should notice. Read it fail at the assertion you named.
4. Restore by copying the backup back, `cmp` both, run green again.
5. Never commit or stash while a probe is in the tree, and never leave a probe file under
   `tests/`: it trips `cargo fmt --check` and the per-clone gate.
   `git checkout -- <file>` restores the INDEX and can wipe unrelated unstaged work — copy.

A mechanism whose removal turns no test red is dead: delete it or make it observable.
Two mechanisms that each cover for the other are both unobservable — keep the one where
the value is used, and write the test so it sees that one.

## 5. The gates

```bash
scripts/local_gates.sh [worktree]        # one line per gate, logs under /tmp/proximadb-local-gates/
```

It runs `make work-commit-check` (fmt-check, the qa-gate wiring test, the deterministic
commit contract, branch-promotion policy, docs claims, design status, document references,
env gates, both duplication gates, the release-evidence contract, orphan files) and then
the three guards CI runs outside that chain: `scripts/check_td_adr_unique.py`,
`scripts/validate_benchmark_evidence.py`, `scripts/check_perf_claims.py`. All of them run
in CI; running them by hand before the first push is what keeps the first CI run clean.

- The chain needs a `python3` that imports `yaml` (`qa-gate-summary-check`) and a GNU
  `base64` first on PATH: `release-evidence-contract-check` runs `test_release_smoke.py`,
  whose Homebrew cases execute `scripts/release_homebrew_publish.sh`, which calls
  `base64 -w0`; the BSD/macOS `base64` rejects `-w0` with `invalid argument`. The script
  finds a suitable `python3`, and a `gbase64`, and says so when either is missing. When
  the chain stops at its first step, fix the environment — skipping the step is how a gate
  gets reported as run when it was not.
- The per-clone gate (`make dup-new-clones-check`) fails on a new copy of already-duplicated
  code (reuse instead), on an existing clone edited in lock-step in all its copies, and on
  a clone an edit split or re-merged. For the last two, and for a justified first,
  `make dup-clone-baseline` in the same PR and say which case. Where a helper is natural,
  collapse the twins: that is the cheaper end state.
- The per-clone baseline is additive: `make dup-clone-baseline` adds the tree's new
  fingerprints and keeps fingerprints whose clone has since left the tree; dropping those
  is the separate `make dup-clone-baseline-prune`.
- `check_doc_references.py` resolves ids and links against the TRACKED tree, so an
  untracked TD fails the pre-push hook until it is committed.
- The aggregate ratchet (`make dup-ratchet-check`) caps duplicated lines; extraction lowers it.

## 6. Contracts: proto, OpenAPI, SDKs

In this order, all in the same PR as the `.proto` change:

1. Edit the `.proto`.
2. Hand-edit the v1 mirror `crates/foundation/proximadb-proto/src/proto/proximadb.v1.rs`
   (`build.rs` regenerates v2 only).
3. Python stubs: generate into the SDK tree only, one file, with a generator pinned to the
   version the committed stubs name ("Protobuf Python Version:" in the file header), then
   `black`:
   ```bash
   python -m grpc_tools.protoc -Iproto --python_out=<tmp> proto/<pkg>/<name>.proto
   black -q --config clients/python/pyproject.toml <tmp>/<pkg>/<name>_pb2.py
   sed 's/^from proximadb\.<v> import/from proximadb_sdk.<v> import/' \
     <tmp>/<pkg>/<name>_pb2.py > clients/python/src/proximadb_sdk/<v>/<name>_pb2.py
   ```
   `clients/python/src/proximadb/<v>/*_pb2.py` are re-export shims of `proximadb_sdk.<v>`
   (written by `write_legacy_shims` in `clients/python/scripts/generate_protos.py`); they
   re-export `*`, so a message-only change leaves them alone. Writing a generated module
   over one re-creates the double tree the shims collapse. A service `.proto` whose RPCs
   changed also needs its `_pb2_grpc.py`, generated the same way. Never
   `make -C clients/python gen-proto`: it rewrites ~48 files. The drift tests
   (`clients/python/tests/unit/test_grpc_proto_drift.py`, `test_proto_schema_drift.py`)
   follow a shim to the canonical module; run them.
4. v2: `PROXIMADB_PROTO_REGEN=1 cargo build -p proximadb-proto`.
5. OpenAPI: `UPDATE_OPENAPI_SPEC=1 cargo test -p proximadb --test openapi_spec_gen`.
6. SDKs: `make gen-python-sdk gen-go-sdk gen-ts-sdk gen-rust-sdk` (set `PYTHON=<python 3.12>`;
   the TypeScript one needs `npm ci` in `clients/nodejs-embedded` first).
7. Prove it: `make proto-check` and `make verify-openapi-spec`.

A different generator version rewrites every stub it touches; the diff of a one-field
change is then tens of lines per stub, not thousands.

## 7. Sibling and stacked PRs

```bash
scripts/trial_merge.sh origin/<a> origin/<b> [<c> …]]     # each, every pair, the whole set
CHECK='-p proximadb --lib --bins' scripts/trial_merge.sh … # and compile-check each result
scripts/stack_base.sh feat/<program>-waveN-stack origin/<a> origin/<b> --push
scripts/worktree.sh new <type/topic> feat/<program>-waveN-stack
```

- `trial_merge.sh` merges by plumbing (only unreferenced trial commits), checks each result
  out in a throwaway worktree, and prints `CONFLICT (<ref>)` or
  `clones OK | ratchet OK | check OK`. Its exit status is non-zero when any combination
  needs attention. Its base is `origin/develop`: fetch first, and re-run when develop moves.
  It removes the throwaway worktree on exit or interrupt and uses `sccache` only when
  installed. Both `trial_merge.sh` and `stack_base.sh` need git ≥ 2.38
  (`merge-tree --write-tree`) and exit 2 with that message when it is absent.
- `stack_base.sh` refuses an existing branch and an invalid name; nothing existing is moved.
  The `scripts/worktree.sh` in the line above is the repository's own script, not this
  skill's.
- State the merge order in every body. GitHub's `MERGEABLE` is textual and per PR; two PRs
  can each be mergeable alone and conflict with each other.
- When the stacked branches merge, move each dependent branch with
  `git rebase --onto origin/develop <old base> <branch>`, then re-run the gates and the trial.

## 8. Observing instead of inferring

- When an end-to-end assertion fails, instrument before you explain: print the response,
  list the files the server wrote, repeat the request with a fresh input. Until then the
  record says "unverified".
- A cache between the request and the engine is the first suspect when an expected engine
  effect is missing. The query cache answers a repeated request with the earlier result
  (0 storage GETs, no engine section in the explain). `cache_result` in the plan trace is
  the *plan* cache's verdict.
- A REST v2 search with `debug: true` returns `explain.sections[]` and `search_plan_trace`
  (`object_store_gets`, `object_store_bytes_read`, `latency_ms`, `candidate_count`).
- Segment formats by their first four bytes: `PXH1` is a coalesced segment, `PBLK` a
  legacy block file.
- After a limit stop or a killed agent: read its notes and `git status` in its worktree,
  then finish by hand; do not rely on resuming it.

## 9. Merge when green and clean

```bash
scripts/merge_clean.sh <pr> <verified head> --dry-run   # the verdict; nothing is merged
scripts/merge_clean.sh <pr> <verified head>             # merge commit, --admin, this head only
```

Green and clean, and nothing less, merges without waiting for an approval (owner rule,
2026-12-21). "Clean" means every review of the current head is settled. Three things must hold. The
PR body states the zero-context review's verdict — the word `CLEAR`, not only as part of
"NOT CLEAR". The PR carries at least one posted verdict, as a review or a comment. And the
latest posted verdict is `CLEAR`: a first review that said NOT CLEAR or BLOCKED counts as
settled only when a later review or comment says CLEAR. A body is not dated, so it is not
the latest word — a BLOCKED posted after it blocks the merge until a CLEAR is posted after
that. A PR that contains another open PR's commits is not merged before that PR is merged.

The script refuses a head that moved after verification, a failed or pending check, a
conflict with `develop`, and a body without the verdict; each refusal is one line.
`--admin` carries the merge past `develop`'s required review and is used for this case only.
