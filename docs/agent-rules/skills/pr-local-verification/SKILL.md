---
name: pr-local-verification
description: Verify a ProximaDB PR locally in one pass — every deterministic gate, negative controls, trial merges of sibling and stacked PRs, and an integration base for work stacked on unmerged branches — before the first push and before marking ready. Use when a PR is about to be pushed or marked ready, when adding an integration test or a request-level search parameter, after an adversarial review returns findings, when PRs stack on unmerged work, or after a proto/OpenAPI change. Scripts print one line per step.
---

# Local PR verification: build once → gates → controls → trial merges

**Why this exists.** Every rule here was paid for once (quantization program,
2026-12-18→20): a gate reported as run that had not been; two PRs each `MERGEABLE` that
conflicted with each other; a cause written into a TD without being observed; an
end-to-end test that started from a private copy of the server harness. The scripts print
one line per step, so verifying costs few tokens.

Paths written `scripts/…` below are inside this skill's directory — installed at
`~/.claude/skills/pr-local-verification/`, seeded at
`docs/agent-rules/skills/pr-local-verification/`. Pass the worktree as the argument; the
scripts do not assume a directory of their own.

## Workflow

| # | Step | Tool |
|---|---|---|
| 0 | **Batch the edits, then build once.** Fix every error in the compiler output before rebuilding. | playbook §1 |
| 1 | **Lint and check exactly what changed**: `cargo clippy … -- -D warnings` on the touched targets (CI lints `--lib --bins`; lint the touched test targets too), and `cargo check` for the feature lanes you touch. | playbook §2 |
| 2 | **Tests, one process each** (nextest); end-to-end files with `--nocapture` and a large `RUST_MIN_STACK`. Run built binaries directly. | playbook §3 |
| 3 | **Every deterministic gate, one line each** — `make work-commit-check` plus the three guards CI runs outside it. | `scripts/local_gates.sh <worktree>` |
| 4 | **Negative controls** for every "fails without X" claim: back up, mutate one thing, expect red on that assertion, restore, compare, green again. | playbook §4 |
| 5 | **Trial-merge sibling and stacked PRs**: each, every pair, the whole set. | `scripts/trial_merge.sh <ref> [<ref> …]` |
| 6 | **Stacking on unmerged work**: an integration base built by plumbing, nothing checked out. | `scripts/stack_base.sh <new-branch> <ref> …` |
| 7 | **Fresh zero-context adversarial review** as the first reviewer (mandate 20), its verdict posted where step 8 reads it; then a PR body that names only gates whose output was read and, once the review is CLEAR on the final head, states `Review verdict: CLEAR at <head>`. | playbook §9 |
| 8 | **Merge when green and clean**, without waiting for an approval (owner rule, 2026-12-21): CI green on the verified head, not stale, every review of that head settled. The script checks all of it first; only `--merge` merges. | `scripts/merge_clean.sh <pr> <verified head> [--merge]` · playbook §9 |

The rules themselves, their reasons and what each cost: `CLAUDE.md` mandate 21
(`GEMINI.md` 33; `AGENTS.md` "Verification economics"). Exact commands, environment facts
and the traps behind each rule: `references/playbook.md`. A PR is not clean while any
review of its current head has open findings — the owner's own review included.
