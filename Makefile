# ProximaDB Build and Test Makefile

.PHONY: provider-store-factory-check collection-name-resolution-check env-gate-check ci-lane-coverage-check qa-gate-summary-check all clean build test test-python test-rust test-fast check-fast check-pkg test-pkg server-dev install-fast-tools benchmark release install help capability-matrix-check mvp-contract-check mvp-smoke-test context-benchmark-check workspace-boundaries-check tenant-path-check tenant-ingress-check catalog-seal-check deterministic-commit-contract-check branch-promotion-policy-check work-commit-check validated-commit-check workspace-rebuild-baseline panic-policy-report panic-policy-no-regression panic-policy-module-guard panic-policy-baseline silent-failure-report silent-failure-no-regression silent-failure-baseline capability-facade-report capability-facade-no-regression capability-facade-baseline type-name-ratchet-report type-name-ratchet-no-regression v1-proto-usage-report v1-proto-usage-no-regression v1-proto-usage-baseline hygiene-check proto-check verify-openapi-spec gen-go-sdk gen-ts-sdk gen-rust-sdk gen-python-sdk release-check query-conformance-check docs-claim-check design-status-check status-asof-check release-smoke release-evidence-contract-check cloud-emulator-test

# Default target
all: build test

PANIC_POLICY_BASELINE ?= docs/_internal/roadmap/PANIC_POLICY_BASELINE.json
PANIC_POLICY_ARTIFACT ?= artifacts/panic_policy/latest_metrics.json
PANIC_POLICY_CRITICAL_MODULES ?= network_rest,api_handlers,graph,query
V1_PROTO_USAGE_BASELINE ?= docs/_internal/roadmap/V1_PROTO_USAGE_BASELINE.json
V1_PROTO_USAGE_ARTIFACT ?= artifacts/v1_proto_usage/latest_metrics.json
PYTHON ?= python3

# Build targets
build:
	@echo "🔨 Building ProximaDB..."
	cargo build

build-release:
	@echo "🚀 Building ProximaDB (Release)..."
	cargo build --release

# The workspace's default-members select ONLY the root `proximadb` package,
# whose bins do NOT include `proximadb-server` (it lives in apps/). Every
# server target must therefore select the package explicitly, or cargo fails
# with "no bin target named `proximadb-server` in default-run packages".
build-server:
	@echo "🚀 Building ProximaDB Server (Optimized)..."
	cargo build --profile release-server -p proximadb-server --bin proximadb-server

# Test targets
test: test-rust test-python
	@echo "✅ All tests completed"

test-rust:
	@echo "🧪 Running Rust tests..."
	cargo test -p proximadb -p proximadb-embedded --verbose

test-integration:
	@echo "🔗 Running integration tests..."
	cargo test --test integration --verbose

# Fast iteration loop. Uses nextest (parallel, process-isolated) if installed;
# falls back to libtest with parallel --test-threads. Bypasses the
# RUST_TEST_THREADS=1 env in .cargo/config.toml (which is for integration tests).
# Fast iteration loop. Uses nextest (parallel, process-isolated) if installed;
# falls back to libtest SERIAL: the suite has tests that touch process-global
# statics (WAL registry, metadata provider, request-id counter) — the reason
# CI runs unit tests under nextest (mandate #11). A parallel in-process
# fallback reproduced exactly the cross-test deadlock nextest exists to
# prevent, so the fallback is serial by default; override with TEST_THREADS.
test-fast:
	@if command -v cargo-nextest >/dev/null 2>&1; then \
		echo "Running unit tests via nextest (profile=unit)..."; \
		cargo nextest run --lib --profile unit; \
	else \
		echo "nextest not installed; falling back to: cargo test --lib -- --test-threads=$${TEST_THREADS:-1}"; \
		echo "  install with: make install-fast-tools (recommended)"; \
		cargo test --lib -- --test-threads=$${TEST_THREADS:-1}; \
	fi

# Type-check only (no codegen, no link) for the tightest inner edit loop.
check-fast:
	@cargo check-fast

# ── Package-scoped inner loop (CI/build feedback 2026-11-20) ─────────────────
# The workspace's default-members select ONLY the root `proximadb` package, so
# the tight edit loop for workspace-member work is package-scoped. PKG=<crate>
# overrides the target. For a full pre-PR sweep use `make check` (fmt+clippy+
# tests) or `cargo check --locked --workspace --lib --bins --tests`.
#
#   make check-pkg                 # type-check root crate lib only
#   make check-pkg PKG=proximadb-storage
#   make test-pkg                  # nextest unit tests, isolated processes
#   make server-dev                # build + --help the real server binary
#
# (check-pkg checks the LIB target; bin-only crates — e.g. the apps/ packages
# — have no lib, use `cargo check -p <crate>` directly for those.)
PKG ?= proximadb

check-pkg:
	cargo check --locked -p $(PKG) --lib

test-pkg:
	cargo nextest run --locked -p $(PKG) --lib --profile unit --retries 0

server-dev:
	cargo build --locked -p proximadb-server --bin proximadb-server
	cargo run --locked -p proximadb-server --bin proximadb-server -- --help

# Install optional build-speed tools. Idempotent.
install-fast-tools:
	@if ! command -v cargo-nextest >/dev/null 2>&1; then \
		echo "Installing cargo-nextest..."; \
		cargo install cargo-nextest --locked; \
	else echo "cargo-nextest: already installed"; fi
	@if ! command -v cargo-watch >/dev/null 2>&1; then \
		echo "Installing cargo-watch..."; \
		cargo install cargo-watch --locked; \
	else echo "cargo-watch: already installed"; fi

test-python:
	@echo "🐍 Running Python tests..."
	cd clients/python && PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTHONPATH=$(PWD)/clients/python/src $(PYTHON) -m pytest -v

test-python-install:
	@echo "📦 Installing Python test dependencies..."
	cd clients/python && pip install -r tests/requirements.txt

# Benchmark targets
benchmark:
	@echo "📊 Running benchmarks..."
	cargo bench -p proximadb -p proximadb-embedded

benchmark-vector:
	@echo "📊 Running vector operation benchmarks..."
	cargo bench --bench vector_operations

benchmark-metadata:
	@echo "📊 Running metadata lifecycle benchmarks..."
	cargo bench --bench metadata_lifecycle

# Code quality targets
fmt:
	@echo "🎨 Formatting code..."
	cargo fmt

clippy:
	@echo "📎 Running clippy..."
	cargo clippy -- -D warnings

env-gate-check:
	@echo "🚪 Validating env-gate registry..."
	python3 scripts/check_env_gates.py
	python3 scripts/check_env_gate_exit_rules.py

ci-lane-coverage-check:
	@echo "🛬 Validating integration-test CI lane coverage..."
	python3 scripts/check_ci_lane_coverage.py
	python3 scripts/check_frozen_test_lanes.py

qa-gate-summary-check:
	@echo "🚦 Validating qa-gate.yml's required aggregate wiring (TD-CI-8 Pilot 4)..."
	python3 -m unittest discover -s tests/scripts -p 'test_qa_gate_summary.py'

release-build-features-check:
	@echo "📦 Validating what the release artifacts are compiled with..."
	python3 scripts/check_release_build_features.py

release-evidence-contract-check:
	@echo "🧾 Validating the release-evidence contract (release-smoke.yml)..."
	python3 scripts/check_release_smoke.py
	python3 -m unittest discover -s tests/scripts -p 'test_release_smoke.py'

orphan-rust-files-check:
	@echo "🧹 Checking for .rs files no build reaches..."
	python3 scripts/check_orphan_rust_files.py

hygiene-check:
	@echo "🧹 Running tracked artifact hygiene check..."
	@bad_files=$$(git ls-files | rg '(^|/)\.victor($$|/)|\.bak[0-9]*$$|\.disabled$$'); \
	if [ -n "$$bad_files" ]; then \
		echo "❌ Forbidden tracked artifacts detected:"; \
		echo "$$bad_files"; \
		exit 1; \
	fi; \
	echo "✅ No tracked artifact files detected."

check: fmt clippy test hygiene-check
	@echo "✅ Code quality checks passed"

capability-matrix-check:
	@echo "🧭 Validating capability matrix..."
	python3 scripts/validate_capability_matrix.py
	python3 -m unittest discover -s tests/scripts -p 'test_s8_contract_derived_guards.py'

mvp-contract-check:
	@echo "🎯 Validating the MVP trust corridor..."
	python3 scripts/check_mvp_trust_corridor.py

mvp-smoke-test:
	@echo "🧪 Testing the canonical v2 MVP smoke client..."
	python3 -m unittest discover -s tests/scripts -p 'test_mvp_smoke.py'

context-benchmark-check:
	@echo "📐 Validating the context-corridor benchmark contract..."
	python3 scripts/validate_context_benchmark.py
	python3 -m unittest discover -s tests/scripts -p 'test_context_corridor.py'

deterministic-commit-contract-check:
	@echo "🧷 Validating deterministic commit contract..."
	python3 scripts/check_deterministic_commit_contract.py
	python3 -m unittest discover -s tests/scripts -p 'test_deterministic_commit_contract.py'
	python3 -m unittest discover -s tests/scripts -p 'test_cloud_emulator_harness.py'
	python3 -m unittest discover -s tests/scripts -p 'test_multi_tenant_bed.py'

branch-promotion-policy-check:
	@echo "🌿 Validating pull-request branch routes..."
	python3 -m unittest discover -s tests/scripts -p 'test_branch_promotion_policy.py'

proto-check:
	@echo "🧬 Validating protobuf/OpenAPI contract drift..."
	cargo check -p proximadb-proto
	cd clients/python && $(PYTHON) -m pytest --confcutdir=tests/unit -q tests/unit/test_grpc_proto_drift.py tests/unit/test_proto_schema_drift.py tests/unit/test_openapi_contract.py

# TD-126 Phase 1: the OpenAPI spec is GENERATED from the annotated REST handlers
# (src/network/rest/openapi.rs), not hand-maintained. This regenerates it in
# memory and fails if it drifts from the committed docs/openapi/proximadb-openapi.yaml.
# Mirrors the proto-sync generated-artifact gate. Regenerate with:
#   UPDATE_OPENAPI_SPEC=1 cargo test -p proximadb --test openapi_spec_gen
.PHONY: dup-report dup-exact-scan dup-exact-baseline dup-report-renamed dup-ratchet-report dup-ratchet-check dup-ratchet-baseline dup-new-clones-check dup-clone-baseline dup-clone-baseline-prune
# One definition of the census configuration: every dup-* target below scans the same
# tree the same way and differs only in the clone KIND it reports and what it is compared
# against. Methodology: docs/10-quality/DUPLICATION_CENSUS_2026_10_20.md.
JSCPD_VERSION := 5.4.3
JSCPD_CENSUS := . --format rust,python,markdown,asciidoc --min-tokens 50 --similarity
# Frozen planning snapshots deliberately preserve source prose; do not charge their overlap
# with current contracts as new duplication. Current docs, evidence and code remain checked.
JSCPD_IGNORE := **/target/**,**/node_modules/**,**/_generated/**,**/*_pb2*.py,third_party/**,crates/foundation/proximadb-proto/src/proto/**,data/**,bench-data/**,artifacts/**,metadata/**,log/**,**/.git/**,ui/**,roadmap/**,docs/history/planning/**
DUP_CLONE_BASELINE := docs/10-quality/DUP_CLONE_BASELINE.json

dup-report: ## Copy/paste duplication census (jscpd) — report lands in target/jscpd-report/
	@echo " replaying the duplication census (census config: JSCPD_CENSUS / JSCPD_IGNORE here; see docs/10-quality/DUPLICATION_CENSUS_2026_10_20.md)"
	npx --yes jscpd@$(JSCPD_VERSION) $(JSCPD_CENSUS) \
		--reporters silent,json,markdown --output target/jscpd-report \
		--ignore "$(JSCPD_IGNORE)"

# Per-clone gate. Exact clones only: the AST-`similar` pairs jscpd emits are not stable
# between runs (which pairs get reported depends on scheduling), so a fingerprint taken
# over them would false-alarm on an unchanged tree. The JSON report is written even when
# the gate fails; scripts/dup_ratchet.py reads it to name the offending clones.
# --fail-on-empty: a scan that analyses nothing must not read as "no new clones".
dup-exact-scan: ## Exact-clone census against the per-clone fingerprint baseline — fails on any clone it does not cover
	npx --yes jscpd@$(JSCPD_VERSION) $(JSCPD_CENSUS) --reporters silent,json \
		--output target/jscpd-report --report-name new-clones \
		--ignore "$(JSCPD_IGNORE)" --kind exact --fail-on-empty \
		--baseline $(DUP_CLONE_BASELINE) --fail-on-new-clones 0

dup-exact-baseline: ## Rewrite the per-clone fingerprint baseline (with justification, same PR)
	npx --yes jscpd@$(JSCPD_VERSION) $(JSCPD_CENSUS) --reporters silent \
		--ignore "$(JSCPD_IGNORE)" --kind exact --fail-on-empty \
		--baseline $(DUP_CLONE_BASELINE) --update-baseline

dup-report-renamed: ## Advisory: Type-2 clones (renamed identifiers) that the ratchet census does not count
	@echo "🔍 renamed-identifier clone report (advisory, not a gate)..."
	npx --yes jscpd@$(JSCPD_VERSION) $(JSCPD_CENSUS) --reporters console,json \
		--output target/jscpd-report --report-name renamed \
		--ignore "$(JSCPD_IGNORE)" --ignore-identifiers

docs-semantics-report: ## Near-duplicate docs sections (advisory; tier-2 semantic report)
	@echo "📄 docs semantic near-duplicate report (deterministic TF-IDF; advisory only)..."
	python3 scripts/docs_semantic_report.py --top 20

dup-ratchet-report: ## Current duplication numbers (non-blocking)
	@echo "🧹 duplication ratchet report..."
	python3 scripts/dup_ratchet.py --mode report

dup-ratchet-check: ## Fail if duplication rose above baseline + tolerance
	@echo "🧹 duplication ratchet check..."
	python3 scripts/dup_ratchet.py --mode check

dup-ratchet-baseline: ## Refresh the duplication baseline (with justification, same PR)
	@echo "🧹 refreshing duplication baseline..."
	python3 scripts/dup_ratchet.py --mode update-baseline

dup-new-clones-check: ## Fail if any exact clone is not covered by the per-clone fingerprint baseline
	@echo "🧹 duplication new-clone check..."
	python3 scripts/dup_ratchet.py --mode new-clones

# Additive on purpose: a refresh on one branch must not drop the fingerprints of clones
# that live on another open branch (the baseline was seeded with the PRs open when the
# gate was introduced). Pruning is the deliberate, separate action.
dup-clone-baseline: ## Add this tree's exact-clone fingerprints to the baseline (with justification, same PR)
	@echo "🧹 adding this tree's fingerprints to the per-clone baseline..."
	python3 scripts/dup_ratchet.py --mode update-clone-baseline

dup-clone-baseline-prune: ## Rewrite the per-clone baseline to exactly this tree's fingerprints
	@echo "🧹 rewriting the per-clone fingerprint baseline from this tree alone..."
	python3 scripts/dup_ratchet.py --mode update-clone-baseline --prune

verify-openapi-spec:
	@echo "🧬 Validating OpenAPI spec ↔ handler drift (spec-from-code)..."
	cargo test -p proximadb --test openapi_spec_gen

# TD-126 Phase 2 (spec-driven SDK pilot, Go): the Go REST transport's wire
# plumbing (clients/go/proximadb/internal/genrest) is GENERATED from the
# published OpenAPI spec via oapi-codegen (pinned in clients/go/codegen/go.mod),
# behind a thin hand-written ergonomic facade (internal/rest/adapter.go). This
# regenerates the client; commit the result. The CI gate `go-sdk-codegen-drift`
# runs this and `git diff --exit-code`s the generated client — same pattern as
# verify-openapi-spec / the proto-sync gate.
gen-go-sdk:
	@echo "🧬 Generating Go REST transport from OpenAPI spec (TD-126 Phase 2)..."
	PYTHON=$(PYTHON) bash clients/go/codegen/gen.sh

# TD-126 Phase 4 (spec-driven SDK pilot, TypeScript): the TS REST transport's
# wire types (clients/nodejs-embedded/src/generated) are GENERATED from the
# published OpenAPI spec via openapi-typescript (pinned in the SDK package.json),
# driven by openapi-fetch behind a thin hand-written ergonomic facade
# (src/client.ts + src/transport.ts). This regenerates the types; commit the
# result. The CI gate `ts-sdk-codegen-drift` runs this and
# `git diff --exit-code`s the generated dir — same pattern as gen-go-sdk /
# verify-openapi-spec. openapi-typescript is 3.1-native, so no down-conversion.
gen-ts-sdk:
	@echo "🧬 Generating TypeScript REST transport from OpenAPI spec (TD-126 Phase 4)..."
	cd clients/nodejs-embedded && npm run gen-sdk

# TD-126 Phase 4 (spec-driven SDK, Rust): the Rust REST transport's wire
# plumbing (clients/rust/src/genrest.rs) is GENERATED from the published OpenAPI
# spec via progenitor (pinned in clients/rust/codegen/Cargo.toml), behind the
# unchanged hand-written ergonomic facade (clients/rust/src/client.rs). This
# regenerates the client; commit the result. The CI gate `rust-sdk-codegen-drift`
# runs this and `git diff --exit-code`s the generated client — same pattern as
# gen-go-sdk / verify-openapi-spec / the proto-sync gate.
gen-rust-sdk:
	@echo "🧬 Generating Rust REST transport from OpenAPI spec (TD-126 Phase 4)..."
	PYTHON=$(PYTHON) bash clients/rust/codegen/gen.sh

# TD-126 Phase 4 (spec-driven SDK, Python): the Python REST transport's wire
# plumbing (clients/python/src/proximadb_sdk/_generated/rest) is GENERATED from
# the published OpenAPI spec via openapi-python-client (pinned in
# clients/python/codegen/requirements.txt), behind the unchanged hand-written
# ergonomic facade (protocols/rest_sync.py). openapi-python-client is 3.1-native,
# so the published spec is consumed directly (no down-conversion). This
# regenerates the client; commit the result. The CI gate `python-sdk-codegen-drift`
# runs this and `git diff --exit-code`s the generated dir — same pattern as
# gen-go-sdk / gen-rust-sdk / verify-openapi-spec / the proto-sync gate.
gen-python-sdk:
	@echo "🧬 Generating Python REST transport from OpenAPI spec (TD-126 Phase 4)..."
	PYTHON=$(PYTHON) bash clients/python/codegen/gen.sh

workspace-boundaries-check:
	@echo "🧱 Validating workspace dependency boundaries..."
	python3 scripts/check_workspace_boundaries.py

tenant-path-check:
	@echo "🏢 Validating tenant path isolation guard..."
	python3 scripts/check_tenant_path_guard.py

catalog-seal-check:
	@echo "🔏 Validating Catalog::create_table seal (TD-CAT-7)..."
	python3 scripts/check_catalog_seal.py

tenant-ingress-check:
	@echo "Validating deployment-aware tenant ingress..."
	python3 scripts/check_tenant_ingress_contract.py

ownerless-create-check:
	@echo "Validating that every collection or catalog-row creation path is classified..."
	python3 scripts/check_ownerless_create_guard.py

provider-store-factory-check:
	@echo "Validating that every cloud object-store client is built by the metered factory (ADR-100)..."
	python3 scripts/check_provider_store_factory.py

collection-name-resolution-check:
	@echo "Validating that every system-scope collection lookup is listed (TD-COLLNAME-1)..."
	python3 scripts/check_collection_name_resolution.py --self-test
	python3 scripts/check_collection_name_resolution.py

work-commit-check: fmt-check qa-gate-summary-check deterministic-commit-contract-check branch-promotion-policy-check docs-claim-check design-status-check doc-references-check status-asof-check capability-matrix-check mvp-contract-check mvp-smoke-test context-benchmark-check workspace-boundaries-check tenant-path-check tenant-ingress-check ownerless-create-check collection-name-resolution-check provider-store-factory-check catalog-seal-check panic-policy-module-guard panic-policy-workspace-no-regression silent-failure-no-regression capability-facade-no-regression type-name-ratchet-no-regression partial-td-ceiling-check hygiene-check env-gate-check ci-lane-coverage-check dup-ratchet-check dup-new-clones-check release-build-features-check release-evidence-contract-check orphan-rust-files-check lockfiles-check
	@echo "✅ work-commit-check: deterministic architecture and commit guardrails passed"

# Every tracked Cargo.lock resolves with --locked (five workspaces; no build).
.PHONY: lockfiles-check
lockfiles-check:
	bash scripts/check_lockfiles.sh

validated-commit-check: work-commit-check
	@echo "✅ validated-commit-check: alias complete"

workspace-rebuild-baseline:
	@echo "⏱️ Measuring targeted workspace rebuild baseline..."
	python3 scripts/measure_workspace_rebuild.py --keep-going

silent-failure-report:
	@echo "🔇 Counting Python silent-failure sites..."
	python3 scripts/count_silent_failures.py --mode report

silent-failure-no-regression:
	@echo "🔇 Enforcing the Python silent-failure ratchet..."
	python3 scripts/count_silent_failures.py --mode no-regression

silent-failure-baseline:
	python3 scripts/count_silent_failures.py --mode baseline

capability-facade-report:
	@echo "🎭 Counting Rust capability-facade sites (TD-FACADE-1)..."
	python3 scripts/count_capability_facades.py --mode report

capability-facade-no-regression:
	@echo "🎭 Enforcing the Rust capability-facade ratchet (TD-FACADE-1)..."
	python3 scripts/count_capability_facades.py --mode no-regression

capability-facade-baseline:
	python3 scripts/count_capability_facades.py --mode baseline

.PHONY: partial-td-ceiling-check
partial-td-ceiling-check:
	@echo "Enforcing the Partial-TD ceiling (ADR-105 R5, TD-SHAPE-1 S3)..."
	python3 scripts/check_partial_td_ceiling.py

type-name-ratchet-report:
	python3 scripts/count_type_name_collisions.py --mode report

type-name-ratchet-no-regression:
	@echo "Enforcing the public type-name collision ratchet (TD-NAMING-1)..."
	python3 scripts/count_type_name_collisions.py --mode no-regression

panic-policy-report:
	@echo "🧯 WS-2 panic policy report (non-blocking)..."
	@mkdir -p artifacts/panic_policy
	bash scripts/count_panic_patterns.sh --mode report --baseline $(PANIC_POLICY_BASELINE) --format text --write $(PANIC_POLICY_ARTIFACT)

panic-policy-no-regression:
	@echo "🧯 WS-2 panic policy no-regression check..."
	@mkdir -p artifacts/panic_policy
	bash scripts/count_panic_patterns.sh --mode no-regression --baseline $(PANIC_POLICY_BASELINE) --format text --write $(PANIC_POLICY_ARTIFACT)

panic-policy-module-guard:
	@echo "🧯 WS-2 panic policy critical-module guard..."
	@mkdir -p artifacts/panic_policy
	bash scripts/count_panic_patterns.sh --mode module-guard --baseline $(PANIC_POLICY_BASELINE) --critical-modules $(PANIC_POLICY_CRITICAL_MODULES) --format text --write $(PANIC_POLICY_ARTIFACT)

panic-policy-baseline:
	@echo "🧯 Refreshing WS-2 panic policy baseline..."
	bash scripts/count_panic_patterns.sh --mode report --format json --write $(PANIC_POLICY_BASELINE)
	@echo "Updated baseline: $(PANIC_POLICY_BASELINE)"
	@$(MAKE) --no-print-directory baseline-merge-skew-warning ARTIFACT="$(PANIC_POLICY_BASELINE)" REVERIFY="make panic-policy-no-regression"

PANIC_POLICY_WORKSPACE_BASELINE ?= docs/_internal/roadmap/PANIC_POLICY_WORKSPACE_BASELINE.json

.PHONY: panic-policy-workspace-no-regression panic-policy-workspace-baseline

panic-policy-workspace-no-regression:
	@echo "🧯 WS-2 panic policy no-regression check (workspace scope)..."
	@mkdir -p artifacts/panic_policy
	bash scripts/count_panic_patterns.sh --scope workspace --mode no-regression \
	  --baseline $(PANIC_POLICY_WORKSPACE_BASELINE) --format text \
	  --write artifacts/panic_policy/panic_policy_workspace_no_regression.json

panic-policy-workspace-baseline:
	@echo "🧯 Refreshing the workspace panic policy baseline..."
	bash scripts/count_panic_patterns.sh --scope workspace --mode report --format json \
	  --write $(PANIC_POLICY_WORKSPACE_BASELINE)
	@echo "Updated baseline: $(PANIC_POLICY_WORKSPACE_BASELINE)"

# Shared post-refresh warning for every COMPUTED WHOLE-TREE SNAPSHOT baseline
# (v1-proto usage, panic policy, coverage). Not a gate — a reminder printed at the
# one moment it is actionable.
#
# WHY (real incident, 2026-08-05, PR #1431 -> #1436): #1431 refreshed the v1-proto
# floor 2913 -> 2770, a number computed on the tree at that moment. While it sat in
# review, #1424 merged and added one v1 reference. #1431 then merged carrying the
# now-stale 2770 while develop's truth was 2771, so every later src/-touching PR
# failed `2771 > 2770` — a false-positive red that blocked the queue until #1436
# regenerated the number. Both PRs were individually GREEN: CI validates a PR's own
# tree, and `required_status_checks.strict` is false on develop, so a green tick is
# a claim about the branch, not about the merge result.
#
# The trap is that these artifacts are snapshots of a GLOBAL property, so they are
# coupled to EVERY file. The usual rebase test — "does develop conflict with the
# files I touched?" — always answers "no" for a one-line JSON edit and is the wrong
# question. The right one: "did anything land under me that changes the number I
# froze?" Regenerate immediately before merge; do not trust a number computed hours
# earlier.
.PHONY: baseline-merge-skew-warning
baseline-merge-skew-warning:
	@echo ""
	@echo "⚠️  $(ARTIFACT) is a snapshot of a GLOBAL property of the whole tree."
	@echo "    It goes stale the moment ANY other PR lands a change to what it counts,"
	@echo "    and CI will NOT catch that: it validates your branch, not the merge result"
	@echo "    (develop does not require branches to be up to date)."
	@echo ""
	@echo "    Before merging, rebase on the latest develop, re-run this refresh, and verify:"
	@echo "        git fetch origin && git rebase origin/develop"
	@echo "        $(REVERIFY)"
	@echo ""
	@echo "    A floor left one below reality turns EVERY subsequent PR red (see #1431 -> #1436)."
	@echo ""

# TD-123: ratchet proximadb.v1 proto usage downward as the v1->v2 message-type
# migration proceeds. v1 proto is the legacy internal domain model; this gate
# fails on any net INCREASE so the migration only moves one direction. It does
# not migrate anything itself — it is the measurement gate TD-123 requires
# before the hard v1 removal (TD-121). Refresh the baseline only for intentional
# increases: `make v1-proto-usage-baseline`.
v1-proto-usage-report:
	@echo "🧹 TD-123 v1 proto usage report (non-blocking)..."
	@mkdir -p artifacts/v1_proto_usage
	python3 scripts/check_v1_proto_usage.py --mode report --baseline $(V1_PROTO_USAGE_BASELINE) --format text --write $(V1_PROTO_USAGE_ARTIFACT)

v1-proto-usage-no-regression:
	@echo "🧹 TD-123 v1 proto usage no-regression check..."
	@mkdir -p artifacts/v1_proto_usage
	python3 scripts/check_v1_proto_usage.py --mode no-regression --baseline $(V1_PROTO_USAGE_BASELINE) --format text --write $(V1_PROTO_USAGE_ARTIFACT)

v1-proto-usage-baseline:
	@echo "🧹 Refreshing TD-123 v1 proto usage baseline..."
	python3 scripts/check_v1_proto_usage.py --mode report --format json --write $(V1_PROTO_USAGE_BASELINE)
	@echo "Updated baseline: $(V1_PROTO_USAGE_BASELINE)"
	@$(MAKE) --no-print-directory baseline-merge-skew-warning ARTIFACT="$(V1_PROTO_USAGE_BASELINE)" REVERIFY="make v1-proto-usage-no-regression"

# Release targets. `release` deliberately does NOT start with `clean`: wiping
# target/ discards every prior build artifact and makes repeated release
# experiments pay the full cold build. Run `make clean` explicitly when you
# want a from-scratch build.
release: build-server test benchmark
	@echo "🎯 Release build completed successfully"
	@echo "📊 Release artifacts:"
	@ls -la target/release-server/proximadb-server 2>/dev/null || echo "Server binary not found"
	@ls -la target/release/proximadb-server 2>/dev/null || echo "Fallback to release binary"

# Release-cut gate: one command that must be green before the v0.2 release tag.
# Sequence is fail-fast — early steps (fmt, doc-claim, proto) are cheap.
release-check: work-commit-check proto-check release-smoke query-conformance-check build-server
	@echo "✅ release-check: all gates passed"

# Supported pgwire SQL must pass through the real wire protocol and router at
# release cut. QA runs the same ratchets on protected-branch promotion.
query-conformance-check:
	@echo "🔎 Running pgwire SQL conformance ratchets..."
	cargo test --test tpch_pgwire_e2e -- --nocapture --test-threads=1
	cargo test --test tpcds_pgwire_e2e -- --nocapture --test-threads=1
	@echo "✅ query-conformance-check green"

fmt-check:
	@echo "🎨 Checking formatting (cargo fmt --check)..."
	cargo fmt --check

# Fails if release-cut docs contain MVP-completion / production-readiness claims that
# exceed docs/SUPPORTED_SURFACE.adoc. The matched files in _archive/ and enterprise/
# marketing copy are intentionally excluded; everything else must reconcile.
docs-claim-check:
	@echo "📝 Checking release-facing docs for stale MVP/production claims..."
	@hits=$$(grep -rnE "96% complete|full cross-model query support|production[- ]ready MVP" docs/ \
		--exclude-dir=_archive --exclude-dir=enterprise --exclude-dir=business 2>/dev/null | \
		grep -v "Historical\|superseded\|Superseded\|MVP_RELEASE_READINESS"); \
	if [ -n "$$hits" ]; then \
		echo "❌ Release-facing docs still contain stale MVP/production claims:"; \
		echo "$$hits"; \
		echo ""; \
		echo "Either remove the claim, or tag the file as historical/superseded."; \
		exit 1; \
	fi; \
	echo "✅ No stale MVP/production claims in release-facing docs."
	@echo "📝 Checking that internal marketing copy is not referenced from public docs (TD-085)..."
	@xrefs=$$(grep -rnE "_internal/enterprise/|_internal/business/" docs/ \
		--exclude-dir=_internal --exclude-dir=_archive \
		--exclude=TECHNICAL_DEBT.adoc 2>/dev/null); \
	if [ -n "$$xrefs" ]; then \
		echo "❌ Public docs reference internal marketing copy:"; \
		echo "$$xrefs"; \
		echo ""; \
		echo "Files under docs/_internal/enterprise/ and docs/_internal/business/"; \
		echo "are sealed internal-only (TD-085). Move the referenced material out of"; \
		echo "those directories, or remove the reference from the public doc."; \
		echo "The Technical Debt Register is exempt from this rule (it tracks the work)."; \
		exit 1; \
	fi; \
	echo "✅ No public-doc references to internal marketing copy."

# Fails if the complete ADR/TD corpus cannot be structurally audited: every file
# has a parseable status, legacy TD rows use the controlled vocabulary, every ADR
# is indexed once, and the index/file lifecycle classes agree. Claim truth is
# covered by the freshness check below.
doc-references-check: ## Ratchet dead doc links + orphan TD/ADR ids (archived ids resolve)
	@echo "🔗 Checking documentation references (dead links, orphan TD/ADR ids)..."
	@python3 scripts/check_doc_references.py

design-status-check:
	@echo "📚 Checking ADR/TD status coverage and index agreement..."
	@python3 scripts/check_design_status_index.py

# Fails if a status-of-record doc (SYSTEM_MAP, ADR index, SUPPORTED_SURFACE) is missing its
# `// status-as-of:` tag or the tag is stale (default 60 days). The tag asserts the
# doc's current-state sections were re-verified against HEAD on that date — bump it
# only after re-verifying, never mechanically. Allowlist lives in the script (TD-DOCS-2).
status-asof-check:
	@echo "📅 Checking status-of-record docs for stale status-as-of tags..."
	@python3 scripts/check_status_as_of.py

# Minimum smoke battery for the release cut. Each entry must be a non-ignored test
# that exercises the canonical v2 record path or one of the diagnostic blocks
# whose contract v0.2 commits to.
release-smoke:
	@echo "🚦 Running release-smoke tests..."
	cargo test --lib route_health -- --test-threads=1
	cargo test --lib query_optimizer -- --test-threads=1
	cargo test --lib object_economy_directory -- --test-threads=1
	cargo test --lib vector_hints_from_search_plan_hints_preserves_ann_reason -- --test-threads=1
	cargo test --test graph_branch_merge_integration_test -- --test-threads=1
	cargo test --test grpc_hybrid_integration_test -- --test-threads=1
	cargo test --test release_smoke_v2 -- --test-threads=1 --nocapture
	@echo "✅ release-smoke green"

install: build-release
	@echo "📦 Installing ProximaDB..."
	cargo install --path . --force

# Development targets
dev: build test-rust
	@echo "🔧 Development build completed"

# `-p proximadb-server` is required: default-members select only the root
# package, which has no `proximadb-server` bin (see build-server).
server-start:
	@echo "🚀 Starting ProximaDB server..."
	cargo run -p proximadb-server --bin proximadb-server

server-start-release:
	@echo "🚀 Starting ProximaDB server (Release)..."
	cargo run --release -p proximadb-server --bin proximadb-server

# Clean targets
clean:
	@echo "🧹 Cleaning build artifacts..."
	cargo clean
	rm -rf tests/python/__pycache__/
	rm -rf tests/python/.pytest_cache/
	find . -name "*.pyc" -delete

# Documentation
docs:
	@echo "📚 Generating documentation..."
	cargo doc --open

# Docker targets (if needed)
docker-build:
	@echo "🐳 Building Docker image..."
	docker build -t proximadb:latest .

docker-run:
	@echo "🐳 Running ProximaDB in Docker..."
	docker run -p 5678:5678 proximadb:latest

# Performance testing
perf-test: build-release
	@echo "⚡ Running performance tests..."
	@echo "Starting server in background..."
	cargo run --release --bin proximadb-server &
	@echo "Waiting for server to start..."
	sleep 5
	@echo "Running performance test..."
	cd tests/python && python test_integration_comprehensive.py
	@echo "Stopping server..."
	pkill -f proximadb-server || true

# Full integration test with real server
integration-full: build-release
	@echo "🔗 Running full integration test..."
	@echo "Starting server..."
	cargo run --release --bin proximadb-server &
	@echo "Waiting for server to start..."
	sleep 5
	@echo "Running comprehensive tests..."
	cd tests/python && python -m pytest test_integration_comprehensive.py -v
	@echo "Stopping server..."
	pkill -f proximadb-server || true

# Cloud object-store emulator tier validation (TD-168/TD-173): Azurite/LocalStack/fake-gcs
# via Docker. The exact path the qa-gate CI job runs (single source of truth).
# Requires Docker, cargo-nextest, the AWS and Azure CLIs, and curl.
cloud-emulator-test:
	@echo "☁️  Validating object-store Cool tier against Azure/S3/GCS emulators..."
	@bash scripts/run_cloud_emulator_tests.sh

# Help target
help:
	@echo "ProximaDB Build Commands:"
	@echo ""
	@echo "Building:"
	@echo "  build              - Debug build"
	@echo "  build-release      - Release build"
	@echo "  build-server       - Optimized server build (release-server profile)"
	@echo "  server-dev         - Build + --help the real server binary (dev profile)"
	@echo ""
	@echo "Testing:"
	@echo "  test               - Run all tests"
	@echo "  test-rust          - Run Rust tests only"
	@echo "  test-python        - Run Python tests only"
	@echo "  check-pkg [PKG=]   - Type-check one package's lib (tight edit loop)"
	@echo "  test-pkg  [PKG=]   - nextest unit tests for one package"
	@echo "  test-integration   - Run integration tests"
	@echo "  perf-test          - Run performance tests with server"
	@echo "  integration-full   - Full integration test with real server"
	@echo ""
	@echo "Benchmarks:"
	@echo "  benchmark          - Run all benchmarks"
	@echo "  benchmark-vector   - Vector operation benchmarks"
	@echo "  benchmark-metadata - Metadata lifecycle benchmarks"
	@echo ""
	@echo "Code Quality:"
	@echo "  fmt                - Format code"
	@echo "  clippy             - Run linter"
	@echo "  check              - Format + lint + test"
	@echo "  hygiene-check      - Detect tracked backup/disabled/.victor artifacts"
	@echo "  capability-matrix-check - Validate docs/_internal/roadmap/CAPABILITY_MATRIX.toml"
	@echo "  deterministic-commit-contract-check - Validate retry-budget/test/docs guard wiring"
	@echo "  tenant-path-check  - Enforce DrPathBuilder tenant path guard"
	@echo "  tenant-ingress-check - Enforce deployment-aware tenant resolution at ingress"
	@echo "  work-commit-check  - Fast deterministic architecture guard before commit/push"
	@echo "  proto-check        - Validate generated proto crate and Python/OpenAPI contract drift"
	@echo "  verify-openapi-spec - Regenerate OpenAPI spec from handlers; fail on drift (TD-126)"
	@echo "  gen-go-sdk         - Regenerate the Go REST transport from the OpenAPI spec (TD-126 Phase 2)"
	@echo "  gen-ts-sdk         - Regenerate the TypeScript REST transport types from the OpenAPI spec (TD-126 Phase 4)"
	@echo "  gen-rust-sdk       - Regenerate the Rust REST transport from the OpenAPI spec (TD-126 Phase 4)"
	@echo "  gen-python-sdk     - Regenerate the Python REST transport from the OpenAPI spec (TD-126 Phase 4)"
	@echo "  panic-policy-report - WS-2 panic metrics report (non-blocking)"
	@echo "  panic-policy-no-regression - Fail on total panic-pattern regression"
	@echo "  panic-policy-module-guard - Fail on critical module panic regression"
	@echo "  panic-policy-baseline - Refresh panic-policy baseline artifact"
	@echo ""
	@echo "TD-123 v1 proto ratchet:"
	@echo "  v1-proto-usage-report - v1 proto usage metrics (non-blocking)"
	@echo "  v1-proto-usage-no-regression - Fail on v1 proto usage increase"
	@echo "  v1-proto-usage-baseline - Refresh v1 proto usage baseline"
	@echo ""
	@echo "Release:"
	@echo "  release            - Full release build with tests"
	@echo "  install            - Install ProximaDB system-wide"
	@echo ""
	@echo "Development:"
	@echo "  dev                - Quick development build"
	@echo "  server-start       - Start server (debug)"
	@echo "  server-start-release - Start server (release)"
	@echo ""
	@echo "Utilities:"
	@echo "  clean              - Clean all build artifacts"
	@echo "  docs               - Generate documentation"
	@echo "  help               - Show this help"
# ========================================
# TDD (Test-Driven Development) Commands
# ========================================

# Run TDD-specific tests
test-tdd:
	@echo "🧪 Running TDD tests..."
	cargo test --test tdd --verbose -- --test-threads=1 --nocapture

test-tdd-unit:
	@echo "🧪 Running TDD unit tests..."
	RUST_LOG=info cargo test --lib --verbose -- --test-threads=1 --nocapture

# Generate coverage report
test-coverage:
	@echo "📊 Generating coverage report..."
	cargo llvm-cov --lib --html --output-dir coverage
	@echo "📊 Coverage report: coverage/index.html"

# Check TDD methodology compliance
tdd-check:
	@echo "🔍 Checking TDD methodology compliance..."
	@echo "Test Count: $$(cargo test --lib --no-run --quiet 2>&1 | grep -o '[0-9]* tests' | grep -o '[0-9]*' || echo 0)"
	@echo "unwrap() calls (production): $$(grep -r '\.unwrap()' src/ --include='*.rs' | grep -v 'test' | grep -v '// OK:' | grep -v '// SAFETY:' | wc -l | xargs)"
	@echo "Target: <100"

# Install TDD pre-commit hook
install-tdd-hooks:
	@echo "📦 Installing TDD pre-commit hook..."
	@chmod +x .git/hooks/pre-commit.tdd
	@cp .git/hooks/pre-commit.tdd .git/hooks/pre-commit
	@echo "✓ TDD pre-commit hook installed"

# Install layering validation pre-commit hook
install-layering-hooks:
	@echo "Installing workspace layering validation pre-commit hook..."
	@chmod +x scripts/pre-commit-layering-hook.sh
	@ln -sf ../../scripts/pre-commit-layering-hook.sh .git/hooks/pre-commit
	@echo "✓ Layering validation pre-commit hook installed"
	@echo ""
	@echo "This hook will validate workspace layering before each commit."
	@echo "Run './scripts/check-layering.sh' manually to check for violations."

# Start TDD cycle for a new feature
tdd-start:
	@echo "Starting TDD cycle..."
	@echo ""
	@echo "1️⃣  Write failing test in tests/tdd/ or src/<module>/tests/"
	@echo "2️⃣  Run: make test-tdd-unit (should fail)"
	@echo "3️⃣  Implement feature to make test pass"
	@echo "4️⃣  Run: make test-tdd-unit (should pass)"
	@echo "5️⃣  Refactor while tests stay green"
	@echo ""
	@echo "Example workflow:"
	@echo "  1. Write test in src/core/search/hybrid/tests/fusion_test.rs"
	@echo "  2. Run: make test-tdd-unit core::search::hybrid"
	@echo "  3. Implement in src/core/search/hybrid/fusion.rs"
	@echo "  4. Run: make test-tdd-unit core::search::hybrid"
	@echo "  5. Refactor while tests stay green"

# Run TDD tests for specific module
test-tdd-module:
	@if [ -z "$(MODULE)" ]; then \
		echo "Usage: make test-tdd-module MODULE=<module_name>"; \
		echo "Example: make test-tdd-module MODULE=core::search::hybrid"; \
		exit 1; \
	fi
	@echo "🧪 Running TDD tests for $(MODULE)..."
	cargo test --lib $(MODULE) --verbose -- --test-threads=1 --nocapture

# Watch mode for TDD (requires cargo-watch)
test-watch:
	@echo "🔍 Running tests in watch mode..."
	@if command -v cargo-watch >/dev/null 2>&1; then \
		cargo watch -x 'test --lib --verbose'; \
	else \
		echo "❌ cargo-watch not installed. Install with: cargo install cargo-watch"; \
		exit 1; \
	fi

# TDD quality check (run before committing)
tdd-precommit:
	@echo "🔍 Running TDD pre-commit checks..."
	@$(MAKE) fmt-check
	@$(MAKE) clippy
	@$(MAKE) test-tdd-unit
	@echo "✅ All TDD pre-commit checks passed!"

# ── Documentation site (mkdocs + Material) ────────────────────────────────────
# These targets mirror what CI runs; CI invokes the two commands inline rather
# than calling `make`, so keep them in step (the docs-site workflow is
# path-filtered on this Makefile so a drift here re-runs it).
#
# Note that `--strict` alone is NOT a gate: it only escalates WARNINGs, and
# mkdocs ships link/nav checks at INFO — the `validation:` block in mkdocs.yml is
# what makes a broken link or a page missing from the nav fail. The class mkdocs
# cannot express at all (a link to an excluded file; a non-Markdown file served
# as raw source) is checked by scripts/check_docs_site_coverage.py, which is the
# merge-blocking half: it runs in ci.yml's `docs-validation`, while the strict
# build runs in the separate Docs Site workflow and is advisory.
.PHONY: docs-install docs-serve docs-build
docs-install:
	pip install -r requirements-docs.txt

docs-serve: ## Serve the user-facing docs site locally on :8000
	mkdocs serve

docs-build: ## Build the docs site, failing on broken links
	python3 scripts/check_docs_site_coverage.py
	mkdocs build --strict
