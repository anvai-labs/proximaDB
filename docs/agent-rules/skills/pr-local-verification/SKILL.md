---
name: pr-local-verification
description: Verify a ProximaDB PR locally in one pass — every deterministic gate, negative controls, trial merges of sibling and stacked PRs, and an integration base for work stacked on unmerged branches — before the first push and before marking ready. Use when a PR is about to be pushed or marked ready, when adding an integration test or a request-level search parameter, after an adversarial review returns findings, when PRs stack on unmerged work, or after a proto/OpenAPI change. Scripts print one line per step.
---

# Local PR verification: build once → gates → controls → trial merges

**Why this exists.** Every rule here was paid for once (quantization program,
2026-12-18→20): a gate reported as run that had not been (17 new clones surfaced a day
later); two PRs each `MERGEABLE` that conflicted with each other; a cause written into a
TD without being observed; an end-to-end test written blind to the defect it should have
caught. The scripts print one line per step, so verifying costs few tokens.

## Workflow

| # | Step | Tool |
|---|---|---|
| 0 | **Batch the edits, then build once.** Fix every error in the compiler output before rebuilding. | playbook §1 |
| 1 | **Lint and check exactly what changed**: `cargo clippy … -- -D warnings` on the touched targets (CI lints `--lib --bins`; lint the touched test targets too), and `cargo check` for the feature lanes you touch. | playbook §2 |
| 2 | **Tests, one process each** (nextest); end-to-end files with `--nocapture` and a large `RUST_MIN_STACK`. Run built binaries directly. | playbook §3 |
| 3 | **Every deterministic gate, one line each** — the repo's `work-commit-check` chain plus the by-hand guards. | `scripts/local_gates.sh [worktree]` |
| 4 | **Negative controls** for every "fails without X" claim: back up, mutate one thing, expect red on that assertion, restore, compare, green again. | playbook §4 |
| 5 | **Trial-merge sibling and stacked PRs**: each, every pair, the whole set. | `scripts/trial_merge.sh <ref> [<ref> …]` |
| 6 | **Stacking on unmerged work**: an integration base built by plumbing, nothing checked out. | `scripts/stack_base.sh <new-branch> <ref> …` |
| 7 | **Fresh zero-context adversarial review** as the first reviewer (mandate 20), then a PR body that names only gates whose output was read. | playbook §7 |

## Non-negotiables

- A gate named in a TD or a PR body without its log for that tree is an unverified claim.
- A sentence that explains behaviour cites the run that showed it, or says "unverified".
- When an expected engine effect is missing at a surface, suspect a cache first — the
  query cache answers a repeated request with no engine access — and re-run with a fresh input.
- A new integration-test file starts from `tests/common/in_process_server.rs`; it does not
  copy server scaffolding, and its collection names carry a timestamp.
- A new request-level parameter that changes a result joins the query-cache key
  (`QueryKey`; its callers are in `src/services/operations/vectors/legacy.rs`).
- One rule per field, where the value is used. Never commit or stash while a mutation
  probe is in the tree.

Exact commands, environment facts and the traps behind each rule: `references/playbook.md`.
