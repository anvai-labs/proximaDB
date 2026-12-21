// Copyright (C) 2025 ProximaDB
// SPDX-License-Identifier: Apache-2.0
# ProximaDB Duplication Census & Consolidation Program — Pass 3 (jscpd + LLM-grounded review)

**Date:** 2026-10-20 · **Base:** develop @ 7db68ea4d · **Method:** jscpd (Rust rewrite, npx) exact+Type-3 similarity over `rust,python`, then per-family LLM code review for verification and fix design.

## Relation to prior passes

- **Pass 1 → PR #2087 (group1):** 4 mechanical consolidations (canonical SqlValue decode, `StorageError::Serialization` merge, axis `SerializationError` enum merge, shared `now_unix_ms`). DONE.
- **Pass 2 → PRs #2091/#2093 (group2):** `TestPgServer` shared pgwire e2e harness; 26+ files converted. DONE.
- **This pass (pass 3):** full-codebase jscpd census (both languages, both clone kinds) + LLM verification of the top ~50 families, producing grouped, meaty-PR-sized follow-ups (per PR-sizing mandate).

## Scan configuration

The census configuration is defined once in the Makefile, next to the `dup-report`
target, and every `dup-*` target scans the same tree with it (the single source of
truth; an earlier `.jscpd.json` approach was never committed — the blanket `*.json`
gitignore dropped it — so b0b0b7696 moved the flags into the Makefile, and the
per-clone gate below hoisted them into two variables so they are not repeated per
target). `make dup-report` runs jscpd 5.4.3 with:

```
JSCPD_CENSUS := . --format rust,python,markdown,asciidoc --min-tokens 50 --similarity
JSCPD_IGNORE := **/target/**,**/node_modules/**,**/_generated/**,**/*_pb2*.py,third_party/**,
                crates/foundation/proximadb-proto/src/proto/**,data/**,bench-data/**,
                artifacts/**,metadata/**,log/**,**/.git/**,ui/**,roadmap/**,
                docs/history/planning/**
```

(The original pass-3 scan filtered the `*_pb2*.py` protobuf stubs at the
clustering step rather than in the scan; the flags now exclude them at
scan time — same effective methodology, one place.)

Generated code excluded: prost proto (`*.v*.rs`), OpenAPI-generated SDK (`**/_generated/**`),
protobuf python stubs (`*_pb2*.py`, filtered at clustering). License-header clone pairs filtered (411).

## Global numbers

| Metric | Value |
|---|---|
| Files scanned (rust+python) | 3,292 (2,538 rs + 754 py) |
| Total lines | 1,847,203 |
| Exact clone pairs (≥50 tokens) | 10,276 |
| Type-3 "similar" pairs (AST-normalized, ≥0.8) | 2,866 |
| Reported duplicated lines (jscpd total) | 163,450 (8.85%) |
| Non-boilerplate clone pairs clustered | 12,731 |
| **Duplication families (clustered)** | **5,352** |

Duplicated lines by code kind (family-weighted, `(k−1)·L`):
`prod 122,383` · `integration-test 46,438` · `generated 14,327` (excluded) · `test-code 13,828` ·
`client (handwritten SDK) 8,841` · `bench 7,502` · `example 2,590` · `demo 2,529` · `script 2,088`

Top hot files (most duplicated lines involved): src/services/dml/tests.rs (1750L),
sst/segment_format.rs (1672L), query/federated/mod.rs (1595L), sst/readers/tests.rs (1271L),
binding/proximadb-catalog-introspection/src/lib.rs (1227L), orion traversal.rs (1212L),
services/ddl/mod.rs (1058L), core/search/hybrid/fusion.rs (1034L), services/record_store.rs (1020L).

## Method for verification (LLM-grounded pass)

Each of the top ~50 families (selected by `dup_lines` and thematic coherence) was reviewed by a
fresh-context agent that read the actual code at every site (not just the jscpd fragment) and
returned: verdict (REAL / REAL-DRIFTED / PARTIAL / FALSE-POSITIVE / ALREADY-ADDRESSED),
drift evidence, root cause, recommended fix **as an engineering seam** (shared helper / trait +
generics / macro / enum dispatch / harness — not blind extraction to a common module), placement
honoring CI-enforced layering, size, risk, and supplemental jscpd-missed twins.

Verdict tables and per-family detail: see `reviews/batch-*-review.md` (sections below).

## Adjudicated verdicts (51 families, 9 review passes)

**Method correction:** jscpd's kind labels are file-level; reviewers found several "prod" families
entirely inside `#[cfg(test)]` modules (notably #3 — the catalog-introspection "fork" hypothesis
was DISPROVEN: the binding crate is the single canonical implementation and root is a 2-line
re-export; all 212 clone sites are test-preamble). Treat the `prod 122kL` figure as an upper bound;
block-level truth: roughly half of reviewed prod-labeled volume is inline test scaffolding.

Outcome mix: **4 FALSE-POSITIVE** (#6 license headers, #47 & #50 idiomatic `impl Default`/`Display`,
#9 dead file), **1 ALREADY-ADDRESSED** (#54 — canonical helper exists, ~20 call sites never
migrated), **~13 REAL-DRIFTED** (copies already diverged semantically), rest REAL.

| Family | Area | Verdict | Fix (seam) | Size/Risk |
|---|---|---|---|---|
| #19 | hybrid fusion.rs | **REAL-DRIFTED — live prod bug** | min-fold from `0.0`→`NEG_INFINITY` in comb_* /dempster_shafer, then `fuse_by_score(score, Combine)` extraction (~700→250L) | fix S / extract M |
| #13 | codec simd pfor | **REAL-DRIFTED — wire hazard** | SIMD PFor patches 8B vs baseline 12B, SIMD registered first; verify call sites, then mixed-read-safe alignment | M / med |
| #35s | audit storage | **prod hazard (supplemental)** | `store_audit_event` is an `Ok(())` placeholder silently dropping audit events → fail-fast | S |
| #46 | schema twins (4 builders + 2 enums) | **REAL-DRIFTED — worst structural drift** | staged: delete dead twins → converge on storage-common `ColumnarSchemaBuilder` + foundation proto enums, fail-loud lossy conversion, round-trip test | L / staged |
| #31 | engine filter→index converter | REAL-DRIFTED (live) | SST's 5 operator mappings (Contains/StartsWith/EndsWith/Like/Between) missing in 5 engines → shared fn in engines/core | S-M / low |
| #18 | engine extraction.rs | REAL-DRIFTED (live) | TD-DSEFF-1 perf fix in only 3/7 engines → template-method + `RecordSource` trait in trait_components | M |
| #62 | 2PC participants | REAL (prod) | `StagedOpLog<Op>` + `commit(txn, label, apply_fn)` | M / med-low |
| #127 | mlflow run store | REAL-DRIFTED (prod) | generic `ordered_payloads<T>`; error-suffix drift | S-M |
| #101 | embedded python.rs | REAL (prod) | 3 conversion helpers; `upsert_numpy` missing ids-count validation | S |
| #29 | metrics registration | REAL-DRIFTED | `register_counter_vec_safe` ×13 in 3 semantic forks → pub helpers in proximadb-metrics + `try_` variant (decide helix Option policy) | M / low |
| #41 | REST v2 twins | REAL-DRIFTED | delete 521-line unrouted v1 vestige in api crate; `collection_request()`/`map_collection_err()` in root v2 (string-match 404→500 hazard) | M / low-med |
| #11+#28 | progressive stages | REAL-DRIFTED but **prod-dead** | delete ~2,000-LOC chain (RL integration uncalled); RAPTOR SIMD batching + dead threshold documented if revived | M / low |
| #60/#9/#25 | orphaned test files | dead code | delete raptor/tests.rs, sst/readers/tests.rs (port its 4 z-order tests — only coverage of those fns), sst_flush_recovery_test.rs (985L dead fork) | S |
| #2/#23/#43/#26 | tests/ e2e pool | REAL | extend TestPgServer (`start_with`, randomize ports incl. fixed 5680, grpc/flight, `rest_client()`, `unique_name()`) → 5 conversion waves; 31/45 files lack TD-CONV-1 anchor (live flake class); api_v2 file vacuous (21 tests silently skip) | L / low-med |
| #38 | dml/tests.rs | REAL | module harness `setup_manager()/create_table()/make_dml()` (~1,200L) | M-L / low |
| #39 | engine query tests | REAL-DRIFTED | `SearchCtxBuilder` + generic `search_ids<E>` via port trait; keep drifted knobs explicit (2 qa-gate files) | M |
| #20/#12/#25/#36/#56 | unit-test scaffolding | REAL(-DRIFTED) | adopt helpers that already exist next door (create_test_coordinator, TestCollectionBuilder, flush_params, `run_format_benchmark<E>`, sst `test_support` mod) | M / low |
| #3/#122/#133/#33/#34/#58/#27+#45/#30 | inline cfg(test) preamble | REAL (test-only) | fixture fns in `src/testing.rs` / sibling tests.rs moves (federated mod.rs is 88% tests; segment_format tests start at 5084) | M / low |
| #57 | FS test doubles | REAL (mild drift) | `DelegatingFileSystem`/macro in proximadb-storage-filesystem-types (filesystem_type delegation drift) | S-M |
| #16/#37 | config/wire structs without Default | REAL (test-side tax ~1,200L) | additive `Default` impls/derives + fixtures | S-M / low |
| #22+#51 | bitpack/zigzag | REAL | `PackPrim` generic; delete zigzag private copies; byte-identical | S-M |
| #5 | codec width cores | REAL | `WirePrim`/macro width stamping (seam `functions/helpers.rs` exists, width never genericized); nova/parquet metadata cursor helper | M |
| #4 | GPU kernels | REAL | rocm = literal fork of opencl; shared `cpu_fallback.rs`; latent bits>16 truncation (feature-gated) | S-M |
| #54 | quantization wiring | ALREADY-ADDRESSED | migrate ~20 sites to `new_with_config` (benches silently use default metric) | S sweep |
| #10 | EmbeddingCell literals | REAL | `new_fp32` sweep (~150 sites, 151 files); guards documented invariant | M / low |
| #44/#71/#123/#70 | Python SDK | REAL(-DRIFTED) | client_v1 graph section = mandate #15 violation (raw `requests`) → delegate/delete; `_graph_shapes.py`; add `shortest_path` to codegen helpers + fold rest_async.py; one pooled executor | M |
| #17/#42 | Python scripts/benches | REAL | extend `corpus_io.py` (2/32 scripts use it today!) + adopt; `benchmarks/_harness.py` | M / low |
| #6/#47/#50 | — | FALSE-POSITIVE | license headers; idiomatic Default/Display impls | — |

**Dead/zombie inventory beyond families:** engine-core `ColumnarSchema` held only for a Debug impl;
viper `test_data_generator.rs` (700+L) compiled into prod (`pub mod`, not cfg(test));
tests/api_consistency_* POST to removed /api/v1 endpoints and pass because nothing listens;
16 `explain_err` fns byte-equal to harness `db_err`.

## Follow-on program (meaty, cohesive PRs per PR-sizing mandate)

0. **Repeat the census cheaply**: `make dup-report` (flags inline in the Makefile target; this pass's
   exact config); re-run per release train. Two guard ideas from findings: (a) orphaned-test-file
   reachability guard (three dead files found), (b) optional `scripts/check_license_headers.py`
   (headers do drift — one has a typo).
1. **PR-A — correctness quartet (fix-first, red tests)**: fusion min-fold (+ discriminating test —
   current test asserts a value that coincides under the bug); audit no-op fail-fast;
   `upsert_numpy` ids-count validation; mlflow error-suffix (rides #127 generic). Verify PFor
   SIMD/baseline reachability; if live → own mixed-read-safe PR + TD.
2. **PR-B — the big deletion**: progressive-stages chain (~2,000L), 3 orphaned test files (port
   z-order tests first), api-crate 521L vestige, zombie v1 tests, viper pub-mod → cfg(test),
   engine-core dead schema twin. Expect large −LOC, low risk.
3. **PR-C — engine drift harmonization**: shared filter→index converter (#31, behavior improvement
   for 5 engines), extraction template-method (#18), bulk-flush builders (#53),
   `select_blocks_by_centroid` triplication (jscpd-missed).
4. **PR-D — mechanical sweeps**: quantization `new_with_config` (#54), EmbeddingCell `new_fp32`
   (#10 prod sites), Default derives (#16/#37), metrics registration helpers (#29),
   bitpack/zigzag + codec width cores (#22/#51/#5, golden-byte tests prove byte-identical).
5. **PR-E — TestPgServer extension + wave 1** (pgwire stragglers + explain_err deletion), then
   waves: REST (#43) → Flight (randomize 5680 first) → gRPC → security-parameterized; separate PRs
   for dml/tests.rs harness (#38), engine_query builder (#39), api_v2 port (#26).
6. **PR-F — Python SDK + tooling**: client_v1 delegation, `_graph_shapes.py`, `shortest_path`
   codegen helper + rest_async fold, pooled executor; corpus_io adoption; `_harness.py`.
7. **PR-G — schema convergence (staged L)**: file TD first (drift already on the wire: Binary vs
   Utf8 codebook ids, ms vs µs timestamps, Map/List metadata under 3 names); stage 1 delete dead
   twins, stage 2 converge + round-trip ratchet.

Ordering rationale: correctness before deletion before consolidation; every PR group is
independently mergeable and touches disjoint file sets (no >2-PR overlap per SOLID mandate 17d).


## Repeatability

`make dup-report` replays this census (configuration in the Makefile's `JSCPD_CENSUS` /
`JSCPD_IGNORE`; reports land in `target/jscpd-report/`, gitignored). Re-run per release train and compare the
`total.percentage` figure — the hygiene ratchet. Method note: jscpd kind labels are file-level;
verify `#[cfg(test)]` span placement before counting a family as production duplication (half
the "prod"-labeled volume in this census was inline test scaffolding).

## Status of the findings (updated by PR-B)

- The dead-file classes this PR removes: the orphaned progressive-stages chain (11 files),
  sst/readers/tests.rs (z-order tests ported into block_pruning.rs first),
  raptor/tests.rs, the entire tests/integration/storage/ directory, the api-crate
  canonical/catalog.rs vestige, the viper readers/ test-data generator + its disabled
  consumers, and the engine-core ColumnarSchema twin.
- PR-A (#2100) landed the four drift-born correctness fixes (fusion folds, audit fail-closed,
  embedded ids parity, TD-CODEC-1 PFor pins).
- 2026-12-18 (dedup round 5) — the rest of the progressive-stages chain that #11 + #28 classed
  "prod-dead" is retired: the `storage::engines::universal` module (9 files), `core::search::`
  `engine_benchmarks`, `integrated_search_optimization` and `progressive_search_pipeline` with
  `optimization_tests.rs` (which also tested three surviving modules — each retains equivalent
  inline tests, so nothing lost its only coverage) and `examples/universal_adapter_demo.rs`
  — 14 files, 7,491 lines. By path,
  the only importers anywhere (benches and examples included) were the example and the test
  module; `UnifiedProgressiveSearchPipeline` was constructed only by an optimizer that nothing
  constructs, `StorageEngineBenchmark` by nothing. Rule applied: a file was deleted whole only
  when no non-test file imported any of its public items by path or by name, namesakes resolved
  to their definitions, and `cargo check -p proximadb --all-targets` stayed clean. Its only env
  gate, `PROXIMADB_FILTER_STRICT`, lost its reader and is pruned from the env-gate registry
  (TD-FILT-1 keeps the record). Still in place, pending the engine-retirement branch: the NOVA
  half of the chain (`nova/progressive_search.rs`, `streaming_search.rs`, `columnar_search.rs`).

## Planning-path migration (2026-10-26)

The owner-directed current/history split retains frozen historical planning snapshots in
`docs/history/planning/`, including seven files previously excluded under `roadmap/**`.
Those snapshots deliberately preserve original prose and may overlap the active contracts
extracted from them. The census excludes that historical planning directory; `docs/current/`,
historical evidence, all other documents and production code remain checked. The existing
percentage and duplicated-line thresholds are unchanged. Do not place active plans or source
code in history to bypass this guard; the current index and tracker own all open work.

The first migration census failed the duplicated-line cap because of this intentional overlap;
that is a scope change for frozen documentation, not a relaxed implementation threshold.

## Round 5 (2026-12-18): per-clone gate and census notes

Measured on develop @ `f0d47d60b` with jscpd 5.4.3: 11,660 clones, 132,561 duplicated lines, 6.043 %
(exact 9,219, similar 2,441; rust 116,499 lines, python 15,458, asciidoc 583, markdown 21).

**Two gates run in the `hygiene-check` CI job:**

- *Aggregate ratchet* — `make dup-ratchet-check`, unchanged: percentage and duplicated lines
  against `DUP_RATCHET_BASELINE.json`. In practice the line cap binds first (114 lines of headroom
  at the measurement): growth dilutes the percentage but not the line count, so an ordinary feature
  PR can trip the cap while the percentage still has slack.
- *Per-clone gate* — `make dup-new-clones-check`: every **exact** clone must be covered by
  `DUP_CLONE_BASELINE.json`, which maps each clone fingerprint to how many times it occurs
  (8,486 fingerprints: 8,444 from the census and 42 seeded, see below). A clone is new when its
  fingerprint is absent or occurs more often than recorded, so a new copy-paste fails even while
  the line cap has headroom. Refresh with `make dup-clone-baseline` only alongside a justification in the same PR.
  The refresh is additive — it adds this tree's fingerprints and reports how many were added,
  raised, lowered or are no longer in the tree; every added fingerprint and raised count is
  what the PR explains.

Properties established by experiment (the pass/fail ones are pinned in `tests/scripts/test_dup_ratchet.py`):

- Fingerprints depend on neither a file's name nor its line numbers: renames, `git mv`, and inserting
  lines before, after or between clones do not trip the gate.
- The `similar` (AST) set is **not stable between runs**. Totals repeat exactly, but 46–92 of the
  2,441 pairs differ between two identical scans — which pairs of a large equivalence class get
  emitted depends on scheduling. The `exact` set is stable (0 differing pairs). That is why the gate
  and its baseline use `--kind exact`; a baseline taken over `similar` reports dozens of "new" clones
  on an unchanged tree.
- A new clone has three causes, and the failing run prints the offending clones so the PR can
  tell them apart: (1) a new copy-paste, including one more copy of code that is already
  duplicated — the case the gate exists for; (2) an existing clone edited
  in lock-step in all its copies (maintenance that duplicated code forces, an IDE rename applied to a
  name present in several copies); (3) an existing clone split or re-merged by an edit inside its span
  or by deleting one of its copies — the shape a PR that only removes duplication is in. (2) and (3)
  are settled by refreshing the baseline in the same PR.
- A refresh that fails leaves the baseline byte-identical: jscpd applies `--update-baseline`
  before it evaluates `--fail-on-empty`, so an empty scan would otherwise empty the file.
- The floor is the census floor: 50 tokens, which is six lines of Rust. A shorter copy is not a clone
  to either gate.
- The baseline was **seeded with the PRs that were open when the gate was introduced** (#2723,
  #2738, #2739, #2740, #2741): their merge results added 42 exact-clone fingerprints, recorded up
  front, as their heads stood at the seeding, so that work which predated the gate was not
  blocked by it; later pushes to those branches are subject to the gate like any other work.
- A refresh is additive for the same reason: branches refresh in parallel here, and a wholesale
  rewrite on one of them would drop the seeds of the others. Fingerprints whose clones are gone
  stay in the baseline until someone prunes deliberately (`make dup-clone-baseline-prune`); an
  entry for a PR that never merges is inert until then.
- Known blind spots, shared with the aggregate ratchet: jscpd honours `.gitignore` even for tracked
  files (14 tracked sources are invisible to both gates), and it skips files larger than its default
  `--max-size` of 1 MB (`clients/rust/src/genrest.rs`).

**A channel the ratchet does not count.** `make dup-report-renamed` (advisory, not a gate) adds
`--ignore-identifiers` and reports copies that differ only in identifier names — on the same tree
14,013 renamed clones, about 153k lines beyond the census. (The census's "exact" already tolerates a
case-preserving rename of a type-like identifier; the renamed channel is about local names.) It is
the largest discovery channel for
renamed copies, and too noisy to gate: idiomatic `match` arms and `impl Default` bodies match.
`--max-gap-lines` was measured and finds nothing new on this tree. jscpd's `--dead-code` covers
Python, JavaScript and TypeScript only; for Rust it needs `cargo check --message-format=json` output.

**Reading the families.** Attach each clone fragment to its enclosing function and join functions
only through fragments of at least 12 lines; without that floor a five-line idiom chains hundreds of
unrelated functions into one "family". By path alone, about a third of the exact duplicated lines sit
in test, bench, example and demo code, and inline `#[cfg(test)]` spans add more — jscpd's per-file
labels cannot see those spans, so classify them before calling a family production duplication.
Licence headers and idiomatic `Default` / `Display` bodies are the largest "families" (about 4 % of the
census) and are not duplication worth chasing.

**Semantic and structural passes (Victor).** The Homebrew `victor` lacks the graph extras
(`victor graph index` aborts with "Install … pip install victor-ai[graph]"); use an environment that
has `victor_codegraph` and tree-sitter. `victor graph similar --mode semantic` embeds names,
docstrings and signatures — not bodies — so its families mean "the same operation in N layers", never
proof of equal bodies. `--mode structural` compares normalised bodies and finds small exact twins
below the token floor. The CLI returns at most 200 families per call: partition with `--scope` and
always take `--json` (the text report hard-wraps and elides members).

## Round 6 (2026-12-20): one server harness, shared fixtures, one object-store `FileSystem`

Measured on develop @ `a22307711` with jscpd 5.4.3: 11,438 clones, 128,413 duplicated lines, 5.889 %.
After this round: 11,060 clones (exact 8,678, similar 2,382), 122,884 duplicated lines,
5.643 %.

**What landed**

| Change | Before → after |
|---|---|
| Private in-process server harnesses under `tests/` | 39 → 3 (36 on `TestPgServer`; the auth fixture, the bake test and `pgwire_sqlstate_e2e.rs` keep theirs) |
| `services/dml/tests.rs` | 11,262 → 10,321 lines: 85 setup windows on three helpers |
| S3 / Azure object-store back-ends | 607 + 668 lines → 176 + 240, plus one shared implementation of 774 lines with its tests |
| Exact type twins | 6 collapsed to one definition + `pub use`; redundant type names 729 → 722 |
| Cold-path SST test scaffolding | 5 targets on `sst/tests/cold_support.rs` |
| Compaction fixtures | 2 more targets on `tests/common/sst_compaction_fixture.rs` |
| Embedded benchmark timing helpers | 4 scripts on `benchmarks/_harness.py` |

**What re-measuring changed.** Each item below was priced from the round-5 report and then verified on
the tree before any edit:

- *Twin types.* Of the 81 names with shape-similarity ≥ 0.8, 19 have exactly identical definitions
  (167 lines) and the other 62 are namesakes: `EdgeDirection` ×5 differs in variants and derives from
  copy to copy. Six of the 19 were collapsed.
- *Python adapters.* Compare methods with `ast` (docstring dropped), never with line heuristics: a
  line-based extractor stops at the first multi-line signature — its closing paren is indented four —
  and calls identical two-line prefixes "identical methods". `adapters/*.py` holds one 3-line twin;
  what the census counts there are signature blocks with different bodies. The adapter-mixin item was
  withdrawn.
- *Graph REST DTOs* (`proximadb-api/…/canonical/graph.rs` ↔ `src/graph/canonical/mod.rs`): drifted
  wire shapes — `BatchResults.errors` is `Vec<serde_json::Value>` on `/api/v2` and a typed `BatchError`
  on the gRPC path. Not duplication to fold; a contract decision.
- *Catalog back-ends.* No two share an operation body; `get_table` already goes through one wrapper.
- *"Identical helper" means the same bytes, or the difference is written down.* Three families above
  were the same statements with other bytes: private where the shared one is `pub`, a config built by
  struct literal in one file and by `Default` plus a field assignment in another, a constant in one
  file and a parameter in another. Each difference was read before it was absorbed, and a review
  caught one description of them that was wrong (no removed copy had been `pub`). The two cold-path
  helpers that differ in behaviour — `cold_cascade_merge`'s `collection` (dimension `DIM`, not 4) and
  `cold_recovery_reconcile`'s `make_engine` (it installs a `ConfigFallbackResolver`) — were left.

**A shared async harness boxes its start future.** `TestPgServer::start*` returns
`ServerStart<'a, T>` (`Pin<Box<dyn Future>>`). In a debug build the state machine that boots a server
is large, and each layer a test wraps the harness in (a per-file `start_server()`, a fixture builder)
embedded another copy of it in the test's own future, which lives on the test thread's small stack:
two layers overflowed 26 tests (`SIGABRT` 0.1 s in). The box is deliberately not `Send` — the boot
awaits a queue-crate future that holds tracing fields across an await — and carries `'a` so a hook may
borrow, as six existing callers do. One harness name in 36 files also made near-clones exact: test
bodies that differed only by their private harness are now identical, and the per-clone gate counts
them (below).

**A moved test must read the wiring, not its inputs.** The S3 and Azure back-ends are now one
`FileSystem` implementation over a per-back-end spec. Their old `parse_*` tests called a test-only
helper over the same constants the spec is built from, so every one of them would have stayed green
with the spec wired to the wrong schemes. The helper is gone; two tests build a back-end and read each
spec field back out through the code that uses it — the schemes through `split`, the listed scheme
through `list` itself, against an in-memory store. With a mis-wired field the test fails: the Azure
spec pointed at the S3 schemes fails on its first `abfs://` path, the S3 spec given Azure's error
words fails on the message, a swapped Azure type tag fails at `filesystem_type()`, and a `list` that
reports a hard-coded scheme fails on the listed URLs.

**Classifying failures needs the original files.** 27 tests failed on the first full run of the
migrated binaries. Swapping the unmodified files back into the same worktree separated one
pre-existing assertion failure from 26 regressions the migration had caused; a second control on two
more files showed their three failures were pre-existing as well. Those four still fail on develop
(`search_top_k_cap_e2e::wrong_dimension_is_a_client_error_on_every_search_route`, two in
`fp16_network_e2e`, one in `fp16_v2_insert_search_e2e`) and are not this round's.

**Left, with the reason**

| Item | Why it stays |
|---|---|
| `auth_failclosed_e2e`, `documents_convergence_bake` harnesses | not scaffolding: an auth fixture whose `config()` two tests use standalone; a restart that times `ProximaDB::new` |
| "realistic inventory" (`object_attribution.rs` ↔ `storage_listing.rs`) | a two-sided contract between two tests, each side in its own private types |
| `SyncPolicy` (ledger ↔ cks-local) | no dependency edge between the crates |
| `UuidValidator`, `QueryComplexityAnalyzer` | each copy has its own `impl` |
| `CollectionPermissions` | its `FieldLevelPermissions` may differ per crate |
| `OperatorErrorResponse` | an OpenAPI component; re-exporting renames a schema |
| `FilterCondition` | in `swift/mod.rs`, which the retirement branch owns |
| Private scalar L2 loops, `hash_string` / `hash_bytes` | not the same behaviour as the kernels (summation order, a length guard, a different hash) |
| `now_ns` in `txn_staging`, `record_store`, `datafusion/engine_adapters`, `network/grpc/v2/ledger_service`, `sst/compaction` | saturate at `i64::MAX`; the kernel's helper truncates |
| `query_cache::now_ns` | reads `chrono`, not `SystemTime` |
| `DmlService::select_primary_layout` (`dml/mod.rs`) | the body of `primary_layout` a fourth time; #2738 edits that file |
| `centroid_directory_search_test.rs`'s `collection` | dimension `DIM`, where the shared one is 4 |
| REST authz preamble ×3 (`authorize_operator` / `require_maintain` / `require_recall_admin`) | security-bearing; drift between copies would be an authorization inconsistency — its own PR with a security review |

Smaller copies noticed on the way, for a later round: about twenty inline
`SystemTime::now() … as_nanos() as i64` closures across crates that could call
`proximadb_kernel::time::now_unix_ns` (five in `proximadb-embedded`, which does not depend on the
kernel yet); `connect_grpc`, the gRPC connect-and-retry helper, defined identically in
`grpc_created_collection_e2e.rs` and `search_top_k_cap_e2e.rs` next to what is now an identical
`start_server`; `object_store_fs.rs` and `gcs_store.rs` still share the shape of a `FileSystem` over
an `ObjectStore`; and the eight-line back-end marker `aws_s3.rs` and `azure_blob.rs` each declare.

**Per-clone gate after a removal PR.** Against the baseline on develop the gate reports 159 clone
pairs (1,708 lines). Each was checked against develop with identifiers ignored (outside string
literals): in 98, at least nine lines in ten of both fragments already sat in the same files —
near-clones that are exact now, or clones whose edges moved; in 49, between half and nine in ten had
(the lines this round edited: a setup statement became a helper call in `dml/tests.rs`, a private
harness became the shared one); 12 have a side with fewer than half its lines on develop, in 11
cases because the code moved into a new shared file (`object_store_fs.rs`, `cold_support.rs`) and in
one case the back-end marker above. None is a new copy-paste.

The baseline was then rewritten from this tree (`make dup-clone-baseline-prune`): 143 fingerprints
added, 716 dropped because their clones are gone. A wholesale prune also drops the seeds of clones
that live only on open branches, so the baseline was re-seeded from the merge result of each PR open
at the time (#2723, #2738, #2739, #2740, #2741): 26 fingerprints, no count raised. Each merge result
was checked out and scanned like a CI checkout. The same check on this branch alone reproduces the
pruned baseline exactly, where an extracted archive of it does not (two fingerprints apart) — scan a
checkout, not a tarball. `test_dup_ratchet.py`'s prune floor now follows the committed map instead of
a fixed 8,000, which this round's 7,975 fingerprints had fallen below.
