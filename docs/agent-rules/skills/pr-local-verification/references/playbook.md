# Playbook: local PR verification

Exact commands and the reason each rule exists. Read the section you need; nothing here
replaces the repo's guards, it runs them in the right order and prints one line each.

## 1. One build per edit batch

- A root-crate rebuild takes minutes and every test target links separately. Make every
  edit first, then build once.
- Fix every error in the compiler output before rebuilding. One cycle per slip (an
  unhandled `Result`, a missing `mut`, a `usize` passed as `u64`) is the expensive way.
- One cargo command at a time per worktree. Where a build-slot helper exists
  (`~/.claude/plans/notes/cargo_slot.sh`), put heavy cargo through it; for direct calls
  export `RUSTC_WRAPPER=sccache CARGO_INCREMENTAL=0`.
- **Cargo's `Fresh` is not evidence.** On this workspace build scripts rerun on every
  invocation: about 120 dependency crates are re-checked (minutes) while the crate you
  changed can be reported `Fresh` and not be re-linted. Look for the line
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

- `cargo test --lib` shares one process: tests that set environment variables interfere.
  Three cascade tests failed that way and passed under nextest. Use nextest.
- An end-to-end test that starts in-process servers overflows the default 2 MiB test
  stack; `RUST_MIN_STACK` is why the line above carries it.
- Integration tests are flat in `tests/`, each file its own crate; shared fixtures live in
  `tests/common/` and are included with `#[path = "common/<file>.rs"] mod <name>;`.
  A new REST test starts from `in_process_server.rs` (`InProcessServer::start()`,
  `unique_collection_name`, `http`) and does not copy server scaffolding: the per-clone
  gate fails a new copy of already-duplicated code.
- A new integration file must be executed by a CI lane
  (`scripts/check_ci_lane_coverage.py`). The storage lane runs `tests/*sst*.rs`,
  `tests/*storage*.rs` and `tests/*wal*.rs`; anything else needs a lane's run list.
- The catalog outlives a test's temp directory: a fixed collection name answers 409 on
  the next run. `unique_collection_name(prefix)` (or the file's `unique_name`) fixes that.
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
commit contract, branch-promotion policy, docs claims, design status, both duplication
gates, the release-evidence contract, orphan files) and then the by-hand guards CI does
not run: `check_td_adr_unique.py`, `check_doc_references.py`, `check_env_gates.py`,
`validate_benchmark_evidence.py`, `check_perf_claims.py`.

- The chain needs a `python3` that imports `yaml` and a GNU `base64`; the script finds
  them or says so. When the chain stops at its first step, fix the environment — skipping
  the step is how a gate gets reported as run when it was not.
- The per-clone gate (`make dup-new-clones-check`) fails on a new copy of already-duplicated
  code (reuse instead), on an existing clone edited in lock-step in all its copies, and on
  a clone an edit split or re-merged. For the last two, and for a justified first,
  `make dup-clone-baseline` in the same PR and say which case. Where a helper is natural,
  collapse the twins: that is the cheaper end state.
- `check_doc_references.py` resolves ids and links against the TRACKED tree, so an
  untracked TD fails the pre-push hook until it is committed.
- The aggregate ratchet (`make dup-ratchet-check`) caps duplicated lines; extraction lowers it.

## 6. Contracts: proto, OpenAPI, SDKs

In this order, all in the same PR as the `.proto` change:

1. Edit the `.proto`.
2. Hand-edit the v1 mirror `crates/foundation/proximadb-proto/src/proto/proximadb.v1.rs`
   (`build.rs` regenerates v2 only).
3. Python stubs, per file, into both trees, with a generator pinned to the version the
   committed stubs name ("Protobuf Python Version:" in the file header), then `black`:
   ```bash
   python -m grpc_tools.protoc -Iproto --python_out=<tmp> proto/<pkg>/<name>.proto
   black -q --config clients/python/pyproject.toml <tmp>/<pkg>/<name>_pb2.py
   cp <tmp>/<pkg>/<name>_pb2.py clients/python/src/proximadb/<v>/<name>_pb2.py
   sed 's/^from proximadb\.<v> import/from proximadb_sdk.<v> import/' \
     <tmp>/<pkg>/<name>_pb2.py > clients/python/src/proximadb_sdk/<v>/<name>_pb2.py
   ```
   Never `make -C clients/python gen-proto`: it rewrites ~48 files and the shim tree.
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
