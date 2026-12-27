#!/usr/bin/env bash
# Spin up cloud object-store emulators (Azurite / LocalStack / fake-gcs-server) via
# Docker, create the test bucket+container, and run the #[ignore]d object-store
# tier integration tests against them — the TD-168 "validate the Cool tier on a
# real cloud API" check. Used by .github/workflows/qa-gate.yml (the develop→qa
# gate), .github/workflows/ci.yml (the develop early-detection job, --fast), and
# `make cloud-emulator-test` (local). Single source of truth so every CI path is
# exactly the locally-runnable path.
#
# Usage: run_cloud_emulator_tests.sh [--fast|--all|--restart|--qa|--mlflow-s3|--nightly|--sift-get-counts|--conformance]
#   --fast : run ONLY the cheap object-store tier tests (~3-5 min — compiles just
#            the small object-store crate, no main-crate compile, no OOM risk).
#            Used by the develop early-detection job so a tier regression is caught
#            on the introducing feat→develop PR.
#   --all  : (default) also run the focused cold-graph Azure contract and
#            the server-level mixed-tier placement proof.
#   --restart : Azurite restart recovery and library contracts
#            (TD-OBJSTORE-5 S1, ADR-063 D8 PR tier). Spawns the real
#            `proximadb-server` binary against an Azurite (adls://) prefix, SIGKILLs
#            it, and recovers catalog + WAL-replays collections on a fresh local
#            disk. Compiles the server binary, so it gets its OWN scope/job (kept
#            off --fast/--all's compile budget).
#   --restart [build-server|build-library|setup|test-server|test-library|cleanup STATE_DIR]
#            Split the restart proof into CI steps. With no phase, run all steps.
#   --sift-get-counts : ONLY Azurite, then the TD-PAXMETA-1 SIFT request-count
#            harness (tests/sift_pax_recall_ratchet_test.rs, `sift_get_counts_*`)
#            over adls:// with the flush-time directory publish OFF and ON
#            (each test pins PROXIMADB_PAX_WRITE_DIRECTORY_AT_FLUSH=0/1 itself;
#            the shipped default is ON, so OFF is the explicit kill switch).
#            Deterministic per-query GET / range-GET / LIST / HEAD counts only —
#            emulator latency is not evidence and is not reported. Needs
#            PROXIMADB_SIFT_DATASET_DIR. Summary lines are appended (JSON lines)
#            to $SIFT_GET_COUNTS_OUT (default target/sift-get-counts.jsonl).
#   --conformance : the conformance matrix (tests/conformance_e2e.rs): the cells on
#            local disk, then the ignored ones on the S3 emulator. One line per
#            cell goes to $CONFORMANCE_REPORT (default target/conformance.txt).
#
# Requires: Docker, Cargo, and the Azure CLI. --all, --qa, and --restart
# also use cargo-nextest. The scopes that start S3 and GCS also use the AWS CLI and curl.
#
# Azure + S3 are strict (PUT-with-tier must be accepted + round-trip). GCS is
# best-effort: the test itself skips on a fake-gcs/object_store incompatibility,
# so this script never fails on GCS alone.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# Scope selection (see header). --fast = object-store tier tests only; --all (default)
# adds the cold-payload azure round-trip, which compiles the full main crate.
SCOPE="all"
RESTART_PHASE=""
RESTART_STATE=""
if [ "${1:-}" = "--restart" ]; then
  SCOPE="restart"
  RESTART_PHASE="${2:-all}"
  case "$RESTART_PHASE:$#" in
    all:1) ;;
    build-server:3|build-library:3|setup:3|test-server:3|test-library:3|cleanup:3)
      [ -n "$3" ] || { echo "::error::missing restart state directory"; exit 2; }
      RESTART_STATE="$3"
      ;;
    *) echo "::error::invalid --restart phase or missing state directory"; exit 2 ;;
  esac
  set --
fi
for arg in "$@"; do
  case "$arg" in
    --fast) SCOPE="fast" ;;
    --all)  SCOPE="all" ;;
    --qa) SCOPE="qa" ;;
    --mlflow-s3) SCOPE="mlflow-s3" ;;
    --nightly) SCOPE="nightly" ;;
    --sift-get-counts) SCOPE="sift-get-counts" ;;
    --conformance) SCOPE="conformance" ;;
    *) echo "::error::unknown argument: $arg"; echo "usage: $0 [--fast|--all|--restart|--qa|--mlflow-s3|--nightly|--sift-get-counts|--conformance]"; exit 2 ;;
  esac
done
echo "==> Scope: $SCOPE"

CONTAINER_BUCKET="proximadb-test"
AZURITE_CONN="DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;AccountKey=Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/K1SZFPTOtr/KBHBeksoGMGw==;BlobEndpoint=http://127.0.0.1:10000/devstoreaccount1;"
# S3 emulator: LocalStack, pinned to the multi-architecture manifest digest of
# 4.0.3 (amd64 + arm64, verified against the registry).
#
# This is the THIRD source for the S3 emulator, and the history is the reason it
# is written down rather than rediscovered each time (TD-CI-6):
#   1. docker.io/minio/minio  -- stopped serving pulls after the OSS project was
#      archived.
#   2. quay.io/minio/minio    -- the last official AGPL image, pinned by digest.
#      Quay then closed anonymous access too: an unauthenticated manifest fetch
#      of that digest returns 401 UNAUTHORIZED, so `docker run` failed with
#      "unauthorized: access to the requested resource is not authorized" and
#      exit 125 before a single test ran. Deterministic -- re-running could not
#      fix it, and no pin of that repository works from an unauthenticated
#      runner.
#   3. LocalStack 4.0.3 -- anonymously pullable AND unlicensed. Note the version
#      pin is load-bearing, not incidental: LocalStack's current date-based
#      releases (e.g. 2026.09.1) are LICENSED and exit 55 with "License
#      activation failed" unless LOCALSTACK_AUTH_TOKEN is set. 4.0.3 is the
#      newest release verified to start with no credentials.
#
# Capabilities verified by running 4.0.3 locally rather than assumed, because
# this job's purpose is per-object ACCESS TIER behaviour (`x-amz-storage-class`,
# ADR-036) and an emulator that ignored the header would turn the tier
# assertions vacuously green:
#   * `--storage-class STANDARD_IA` accepted AND returned by head-object, so the
#     class actually PERSISTS -- MinIO never did this (see TECHNICAL_DEBT.adoc),
#     so the S3 tier test should stop best-effort-skipping `InvalidStorageClass`
#     and start asserting the round-trip.
#   * conditional create enforced: a second `PUT` with `If-None-Match: *` is
#     refused, which is what `write_if_absent` / `PutMode::Create` relies on.
#   * ranged reads: `Range: bytes=2-5` returns `206` with exactly those bytes --
#     the DEPTH-dominant path (ADR-033).
#
# The S3 surface is reached only through standard AWS env vars (endpoint, keys,
# region) and the `aws` CLI, so nothing outside this block is emulator-specific.
# Overridable so CI can point at the GHCR mirror (.github/workflows/mirror-ci-images.yml)
# while a local `make cloud-emulator-test` keeps working against the public source
# with no GHCR credentials. The default stays on the upstream registry, so this
# changes nothing until the mirror is populated and the override is set.
S3_EMULATOR_IMAGE="${PROXIMADB_CI_S3_EMULATOR_IMAGE:-localstack/localstack@sha256:17c2f79ca4e1f804eb912291a19713d4134806325ef0d21d4c1053161dfa72d0}"
# LocalStack serves every service on one edge port.
S3_EMULATOR_PORT=4566
# LocalStack accepts any credentials; these are the conventional placeholders.
S3_ACCESS_KEY=test
S3_SECRET_KEY=test
# Azurite and fake-gcs are pinned by digest for the same reason as the S3
# emulator, and this is not cosmetic symmetry: the Azure resident-tier read-back
# below is now a HARD failure on a required check, so it depends on an upstream
# image's `properties.blobTier` shape. Leaving that image floating on `:latest`
# would reproduce precisely the failure TD-CI-6 is about — an upstream image
# moves and a required check dies in a PR with no storage changes.
# Both verified multi-arch (amd64 + arm64) against their registries.
#
# Registry note: only the LocalStack and fake-gcs images are on Docker Hub, where
# anonymous pulls are rate-limited per IP across the runner fleet. Azurite comes
# from mcr.microsoft.com, which is unlimited and needs no auth -- it is the
# pattern the other two should follow. `mirror-ci-images.yml` copies all three
# into GHCR; set the PROXIMADB_CI_*_IMAGE overrides to use it.
AZURITE_IMAGE="${PROXIMADB_CI_AZURITE_IMAGE:-mcr.microsoft.com/azure-storage/azurite@sha256:830430c1da1a2d537e08f3e6764dd1f5ae00cf0346bcaf625b968ec3f0971fd5}"
FAKE_GCS_IMAGE="${PROXIMADB_CI_FAKE_GCS_IMAGE:-fsouza/fake-gcs-server@sha256:797ce226d62f947c009dc40246b30cfb456b8473d8241407f9d6f2c04e4d69ef}"

# $3 = attempts (2s apart), default 30. On timeout, dump the container's own log:
# without it a startup failure reports only "did not come up", which is the
# emulator equivalent of a silent failure — the first LocalStack attempt timed
# out and the log was the only way to tell "still booting" from "crashed".
diagnose() { # $1=container
  echo "::group::docker logs $1"
  docker logs --tail 80 "$1" 2>&1 || echo "  (no container '$1')"
  docker inspect -f 'state={{.State.Status}} exit={{.State.ExitCode}} oom={{.State.OOMKilled}}' "$1" 2>/dev/null || true
  echo "::endgroup::"
}

wait_port() { # $1=port $2=name $3=attempts (default 30)
  for _ in $(seq 1 "${3:-30}"); do
    (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null && { exec 3>&- ; echo "  $2 (:$1) up"; return 0; }
    sleep 2
  done
  echo "::error::$2 (:$1) did not come up"; diagnose "$2"; return 1
}

restart_build() {
  local suite="$1"
  shift
  mkdir -p -- "$RESTART_STATE"
  cargo metadata --locked --format-version 1 > "$RESTART_STATE/cargo.json"
  cargo nextest list "$@" --list-type binaries-only --message-format json > "$RESTART_STATE/$suite.json"
}

restart_build_server() {
  restart_build server -p proximadb-server --features azure --test object_store_restart_recovery
}

restart_build_library() {
  restart_build library -p proximadb --features azure --test object_store_library_contracts
}

restart_azurite_endpoint() {
  local host
  host="$(docker port "$1" 10000/tcp)" || return
  printf 'http://%s\n' "$host"
}

restart_setup() {
  local cid endpoint conn
  echo "==> Starting pinned Azurite (Docker)"
  docker run -d --rm --cidfile "$RESTART_STATE/azurite.cid" -p 127.0.0.1::10000 \
    "$AZURITE_IMAGE" azurite-blob --blobHost 0.0.0.0 --skipApiVersionCheck >/dev/null
  cid="$(cat "$RESTART_STATE/azurite.cid")"
  endpoint="$(restart_azurite_endpoint "$cid")"
  wait_port "${endpoint##*:}" "$cid"
  conn="${AZURITE_CONN/127.0.0.1:10000/${endpoint#http://}}"
  az storage container create --name "$CONTAINER_BUCKET" --connection-string "$conn" \
    --only-show-errors >/dev/null || { diagnose "$cid"; return 1; }
}

restart_test() {
  local suite="$1" cid
  # Reuse the exact outputs of the preceding builds. Running Cargo again here
  # can rebuild both package graphs as their feature unification changes.
  local -a run_args=(--cargo-metadata "$RESTART_STATE/cargo.json"
    --profile integration --run-ignored only --retries 0 --no-tests fail
    --success-output never)
  cid="$(cat "$RESTART_STATE/azurite.cid")"
  AZURITE_BLOB_STORAGE_URL="$(restart_azurite_endpoint "$cid")"
  export AZURITE_BLOB_STORAGE_URL
  export PROXIMADB_AZURE_EMULATOR=1 AZURE_STORAGE_USE_EMULATOR=true AZURE_ALLOW_HTTP=true
  export AZURE_STORAGE_ACCOUNT=devstoreaccount1 AZURE_STORAGE_ACCOUNT_NAME=devstoreaccount1
  export PROXIMADB_OBJECT_STORE_URL="adls://$CONTAINER_BUCKET/objstore-restart-recovery"
  case "$suite" in
    server)
      echo "==> TD-OBJSTORE-5 S1: full-server restart recovery over Azurite (adls://)"
      cargo nextest run "${run_args[@]}" --binaries-metadata "$RESTART_STATE/server.json"
      ;;
    library)
      echo "==> TD-CACHE-7, spill, and cold graph: object-store contracts over Azurite (adls://)"
      PROXIMADB_RELATIONAL_SPILL_MAX_RESIDENT=4 \
        cargo nextest run "${run_args[@]}" --binaries-metadata "$RESTART_STATE/library.json" \
        -E 'test(=warm_manifest_round_trips_on_object_store)
          | test(=a_missing_object_is_not_found_on_object_store)
          | test(=spill_segments_round_trip_on_object_store)
          | test(=placement_is_claimed_and_fenced_on_object_store)
          | test(=cold_graph_record_store_round_trips_on_real_azure)'
      ;;
  esac
}

restart_cleanup() {
  if [ -s "$RESTART_STATE/azurite.cid" ]; then
    docker rm -f "$(cat "$RESTART_STATE/azurite.cid")" >/dev/null || true
  fi
  rm -f -- "$RESTART_STATE/azurite.cid" "$RESTART_STATE/cargo.json" \
    "$RESTART_STATE/server.json" "$RESTART_STATE/library.json"
}

if [ "$SCOPE" = "restart" ]; then
  # The two integration targets compile the server and Azure library fixtures.
  # Serialize by default for the hosted runner's memory budget.
  export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-1}"
  case "$RESTART_PHASE" in
    build-server) restart_build_server ;;
    build-library) restart_build_library ;;
    setup) restart_setup ;;
    test-server) restart_test server ;;
    test-library) restart_test library ;;
    cleanup) restart_cleanup ;;
    all)
      RESTART_STATE="$(mktemp -d)"
      trap 'restart_cleanup; rmdir "$RESTART_STATE"' EXIT
      restart_build_server
      restart_build_library
      restart_setup
      restart_test server
      restart_test library
      ;;
  esac
  exit 0
fi

cleanup() { docker rm -f azurite s3-emulator fake-gcs >/dev/null 2>&1 || true; }
trap cleanup EXIT

s3_aws() {
  AWS_ACCESS_KEY_ID="$S3_ACCESS_KEY" \
    AWS_SECRET_ACCESS_KEY="$S3_SECRET_KEY" \
    AWS_DEFAULT_REGION=us-east-1 \
    aws --endpoint-url "http://127.0.0.1:$S3_EMULATOR_PORT" "$@"
}

create_s3_bucket() {
  for _ in $(seq 1 15); do
    if s3_aws s3api head-bucket --bucket "$CONTAINER_BUCKET" >/dev/null 2>&1; then
      echo "  s3 bucket already exists"
      return 0
    fi
    if s3_aws s3api create-bucket --bucket "$CONTAINER_BUCKET" >/dev/null 2>&1; then
      echo "  s3 bucket created"
      return 0
    fi
    sleep 2
  done
  echo "::error::failed to create or verify S3 bucket '$CONTAINER_BUCKET'"
  return 1
}

# The ONE Azurite launch, shared by the full emulator set and the Azurite-only
# --sift-get-counts scope.
start_azurite() {
  docker run -d --name azurite -p 127.0.0.1:10000:10000 \
    "$AZURITE_IMAGE" \
    azurite-blob --blobHost 0.0.0.0 --skipApiVersionCheck >/dev/null
}

# SERVICES=s3 is an ALLOW-LIST, not a startup-cost tweak: a service left out is
# REFUSED, not lazily started. Verified — with this set, `sts get-caller-identity`
# fails with "Service 'sts' is not enabled. Please check your 'SERVICES'
# configuration variable." Nothing here needs STS (the credentials are static),
# but a future need for STS/KMS will surface as an opaque failure rather than a
# slow start, so add it here rather than debugging the symptom.
#
# Deliberately NOT EAGER_SERVICE_LOADING: it defers the edge port opening, and
# readiness is established by `wait_s3` below — an actual S3 call.
start_s3() {
  docker run -d --name s3-emulator -p "127.0.0.1:$S3_EMULATOR_PORT:$S3_EMULATOR_PORT" \
    -e SERVICES=s3 \
    -e AWS_ACCESS_KEY_ID="$S3_ACCESS_KEY" -e AWS_SECRET_ACCESS_KEY="$S3_SECRET_KEY" \
    "$S3_EMULATOR_IMAGE" >/dev/null
}

# Readiness is an ACTUAL S3 CALL, not `/_localstack/health`. Measured locally:
# the health endpoint can return 200 while S3 still answers `NoSuchBucket` for a
# bucket that was just created, and in one run S3 was already serving before the
# health endpoint ever answered. Gating on it produced exactly the flake this
# check exists to prevent, so the gate is the operation the suite depends on.
wait_s3() {
  local error
  for _ in $(seq 1 60); do
    if error="$(s3_aws s3api list-buckets 2>&1 >/dev/null)"; then echo "  s3-emulator serving"; return 0; fi
    sleep 2
  done
  # The CLI itself may be what is broken: say what it said.
  echo "::error::s3-emulator never answered an S3 request: $error"; diagnose s3-emulator; return 1
}

if [ "$SCOPE" = "conformance" ]; then
  # nextest, not `cargo test`: the servers of one process share the write buffer,
  # so each cell needs a process of its own. Two at a time.
  conformance() {
    cargo nextest run --features aws --test conformance_e2e "$@"
  }
  # Build first: the compile peak never shares memory with the emulator.
  conformance --no-run
  RUN=(--test-threads 2 --retries 0 --no-fail-fast --no-tests fail)
  REPORT="${CONFORMANCE_REPORT:-$ROOT_DIR/target/conformance.txt}"
  mkdir -p "$(dirname "$REPORT")"; : > "$REPORT"
  export CONFORMANCE_REPORT="$REPORT"

  echo "==> Starting the S3 emulator (Docker)"
  cleanup
  start_s3
  wait_port "$S3_EMULATOR_PORT" s3-emulator 60
  wait_s3
  create_s3_bucket
  # Both columns run even when the first one fails. A cell that panics fails the
  # run and has no line in the report.
  status=0
  conformance "${RUN[@]}" || status=$?
  CONFORMANCE_S3_URL="s3://$CONTAINER_BUCKET/conformance-$$" \
    AWS_ENDPOINT="http://127.0.0.1:$S3_EMULATOR_PORT" AWS_ALLOW_HTTP=true \
    AWS_VIRTUAL_HOSTED_STYLE_REQUEST=false AWS_REGION=us-east-1 \
    AWS_ACCESS_KEY_ID="$S3_ACCESS_KEY" AWS_SECRET_ACCESS_KEY="$S3_SECRET_KEY" \
    conformance "${RUN[@]}" --run-ignored only || status=$?
  echo "==> Cells by column and verdict"
  awk '{ n[$1 " " $3]++ } END { for (k in n) print n[k], k }' "$REPORT" | sort -k2
  exit "$status"
fi

if [ "$SCOPE" = "sift-get-counts" ]; then
  # TD-PAXMETA-1: Azurite only (no LocalStack / fake-gcs pulls). Build FIRST,
  # before any container exists, so the compile peak (CARGO_BUILD_JOBS=1 —
  # 16 GB runners OOM on a parallel root-crate build) never shares memory
  # with the emulator.
  : "${PROXIMADB_SIFT_DATASET_DIR:?--sift-get-counts needs PROXIMADB_SIFT_DATASET_DIR}"
  SIFT_FEATURES="io-trace,azure"
  echo "==> TD-PAXMETA-1: build the SIFT request-count harness (--features $SIFT_FEATURES)"
  CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-1}" cargo test --release -p proximadb \
    --features "$SIFT_FEATURES" --test sift_pax_recall_ratchet_test --no-run

  echo "==> Starting Azurite (Docker)"
  cleanup
  start_azurite
  wait_port 10000 azurite
  # Hard failure here: without the container every write fails later with a
  # far less legible error.
  az storage container create --name "$CONTAINER_BUCKET" --connection-string "$AZURITE_CONN" >/dev/null \
    || { echo "::error::could not create Azurite container '$CONTAINER_BUCKET' (az CLI)"; exit 1; }
  export PROXIMADB_AZURE_EMULATOR=1 AZURE_STORAGE_USE_EMULATOR=true AZURE_ALLOW_HTTP=true
  export AZURE_STORAGE_ACCOUNT=devstoreaccount1 AZURE_STORAGE_ACCOUNT_NAME=devstoreaccount1
  export PROXIMADB_OBJECT_STORE_URL="adls://$CONTAINER_BUCKET/sift-get-counts"
  export PROXIMADB_RECALL_DATASET_REQUIRED=1
  OUT="${SIFT_GET_COUNTS_OUT:-$ROOT_DIR/target/sift-get-counts.jsonl}"
  mkdir -p "$(dirname "$OUT")"
  : > "$OUT"
  # Flush batches to measure: each gives exactly ceil(N / batch) segments, so
  # two points show the per-segment slope.
  for batch in ${SIFT_GET_COUNTS_BATCHES:-1000 500}; do
    for mode in off on; do
      echo "==> SIFT request counts: N=${PROXIMADB_SIFT_N:-10000} batch=$batch AT_FLUSH=$mode (Azurite adls://)"
      LOG="$(mktemp -t sift_get_counts.XXXXXX.log)"
      if PROXIMADB_SIFT_FLUSH_BATCH="$batch" CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-1}" \
        cargo test --release -p proximadb --features "$SIFT_FEATURES" \
        --test sift_pax_recall_ratchet_test -- --ignored --exact \
        "sift_get_counts_directory_at_flush_$mode" --nocapture --test-threads=1 > "$LOG" 2>&1; then
        status=0
      else
        status=$?
      fi
      cat "$LOG"
      # The summary line is the proof the test ran (a filter matching nothing
      # passes with zero tests).
      if ! grep -o 'SIFT_GET_COUNTS {.*}' "$LOG" | sed 's/^SIFT_GET_COUNTS //' >> "$OUT"; then
        echo "::error::no SIFT_GET_COUNTS summary for batch=$batch AT_FLUSH=$mode"
        exit 1
      fi
      [ "$status" -eq 0 ] || { echo "::error::SIFT request-count run failed (batch=$batch AT_FLUSH=$mode)"; exit "$status"; }
    done
  done
  echo "==> SIFT request counts written to $OUT"
  cat "$OUT"
  exit 0
fi

echo "==> Starting emulators (Docker)"
cleanup
start_azurite
start_s3
# fake-gcs listens on PORT 80 (host + container), not 4443: the 1.x SDK's HTTP
# client sends a Host header WITHOUT the port (asserted by google-cloud-gax-
# internal's own tests), fake-gcs echoes that Host verbatim into the resumable
# upload's Location header (public-host/-external-url lose to the echo), and
# the SDK PUTs to the Location verbatim — a nonstandard port is silently
# dropped and the upload dies on :80. Serving on the http default port makes
# the port-less URL resolve. TD-RUSTDEP-1.
docker run -d --name fake-gcs -p 127.0.0.1:80:80 \
  "$FAKE_GCS_IMAGE" -scheme http -port 80 >/dev/null

echo "==> Waiting for emulators"
wait_port 10000 azurite
wait_port "$S3_EMULATOR_PORT" s3-emulator 60
wait_port 80 fake-gcs
wait_s3

echo "==> Creating bucket/container '$CONTAINER_BUCKET'"
# S3 bucket (aws CLI)
create_s3_bucket
# Azurite container (az CLI)
az storage container create --name "$CONTAINER_BUCKET" --connection-string "$AZURITE_CONN" >/dev/null 2>&1 \
  || echo "  (azurite container exists / az CLI missing)"
# fake-gcs bucket (JSON API, no auth)
curl -sf -X POST "http://127.0.0.1:80/storage/v1/b?project=proximadb" \
  -H "Content-Type: application/json" -d "{\"name\":\"$CONTAINER_BUCKET\"}" >/dev/null 2>&1 \
  || echo "  (fake-gcs bucket exists)"

echo "==> Running object-store tier integration tests (scope: $SCOPE)"
# Azure (Azurite) + S3 (LocalStack) through the production from_url + env path; GCS via builder.
# Both emulator env vars are hoisted here (global) so EVERY Azure-touching test in
# every scope honors Azurite — including the --qa backend-contract test (#1129),
# which runs BEFORE the --qa restart section's own PROXIMADB_AZURE_EMULATOR export.
# The engine's azure_config_from_env reads PROXIMADB_AZURE_EMULATOR (not the
# object_store-convention AZURE_STORAGE_USE_EMULATOR); without it, the contract
# test built real Azure → OIDC "Identity not found" (the qa-gate failure).
export PROXIMADB_AZURE_EMULATOR=1 AZURE_STORAGE_USE_EMULATOR=true AZURE_ALLOW_HTTP=true
export AWS_ENDPOINT="http://127.0.0.1:$S3_EMULATOR_PORT" AWS_ALLOW_HTTP=true AWS_VIRTUAL_HOSTED_STYLE_REQUEST=false
export AWS_ACCESS_KEY_ID="$S3_ACCESS_KEY" AWS_SECRET_ACCESS_KEY="$S3_SECRET_KEY" AWS_REGION=us-east-1
export PROXIMADB_GCS_TEST_ENDPOINT=http://localhost:80
# The production root FileSystem GCS backend (contract tests) reads these:
export PROXIMADB_GCS_ENDPOINT=http://localhost:80 PROXIMADB_GCS_ANONYMOUS=1 GCP_PROJECT=proximadb

if [ "$SCOPE" = "qa" ]; then
  # TD-OBJSTORE-5 S3 (ADR-063 D8 QA tier): one cloud-full server build, then the
  # restart proofs per STRICT store — Azure (Azurite) first, then S3 (LocalStack) with
  # Azurite stopped so an S3 run that accidentally reaches Azure fails loudly
  # (cross-store isolation is part of the proof). The recall ratchet runs on ONE
  # strict backend (Azure): recall is a ranged-read/footer-fidelity check, not
  # the restart-correctness gate. Build BEFORE exercising emulators; jobs=1 for
  # the 16GB-runner OOM ceiling (same rationale as --all). Every step here links
  # the `proximadb` lib compiled WITHOUT cfg(test), so the builds genuinely do
  # share work -- which is why the MLflow `--lib` test was moved to its own
  # `--mlflow-s3` scope: that one needs the lib-test target and does not share.
  # The QA budget is a measured ratchet: record the cold-cache wall time in
  # TD-OBJSTORE-5 on the first run.
  echo "==> TD-OBJSTORE-5 QA tier: build server (cloud-full) before emulator runs"
  CARGO_BUILD_JOBS=1 cargo test -p proximadb-server --features cloud-full \
    --test object_store_restart_recovery --no-run

  # TD-OBJSTORE-5 S2: backend contract tests (moved from --restart to --qa for
  # compile efficiency). cloud-full (= aws+azure+gcp) is already built above;
  # this is a near-free incremental build + run. Emulators (Azurite/LocalStack/gcs)
  # are started by the setup trap before this scope runs.
  # Keep the offline TLS constructor regression in a fresh process so no prior
  # cloud client can install a provider and mask the embedded-caller failure.
  # This QA scope reuses the integration binary without building root lib tests.
  echo "==> QA tier: GCS HTTPS constructor initializes TLS without server startup"
  CARGO_BUILD_JOBS=1 cargo nextest run -p proximadb --features cloud-full \
    --test objstore_backend_contract_test \
    -E 'test(=gcs_https_constructor_initializes_crypto_provider)'

  echo "==> TD-OBJSTORE-5 S2: backend contract tests (Azure/S3 strict, GCS best-effort)"
  CARGO_BUILD_JOBS=1 cargo test -p proximadb --features cloud-full \
    --test objstore_backend_contract_test \
    -- --ignored --nocapture --test-threads=1

  echo "==> QA tier [1/2]: Azure (Azurite, adls://) — restart proofs + recall ratchet"
  export PROXIMADB_AZURE_EMULATOR=1 AZURE_STORAGE_USE_EMULATOR=true AZURE_ALLOW_HTTP=true
  export AZURE_STORAGE_ACCOUNT=devstoreaccount1 AZURE_STORAGE_ACCOUNT_NAME=devstoreaccount1
  PROXIMADB_OBJECT_STORE_URL="adls://$CONTAINER_BUCKET/qa-restart-azure" \
    CARGO_BUILD_JOBS=1 cargo test -p proximadb-server --features cloud-full \
    --test object_store_restart_recovery \
    -- --ignored --nocapture --test-threads=1

  # Keep the four contract cases on the same Azure endpoint and feature set
  # as the PR tier. A focused integration target links the production library.
  echo "==> QA tier: TD-CACHE-7/spill object-store library contracts (azure)"
  PROXIMADB_RELATIONAL_SPILL_MAX_RESIDENT=4 \
  PROXIMADB_OBJECT_STORE_URL="adls://$CONTAINER_BUCKET/qa-restart-azure" \
    CARGO_BUILD_JOBS=1 cargo nextest run -p proximadb --features azure \
    --test object_store_library_contracts \
    --run-ignored only --retries 0 --no-tests fail \
    -E 'test(=warm_manifest_round_trips_on_object_store)
      | test(=a_missing_object_is_not_found_on_object_store)
      | test(=spill_segments_round_trip_on_object_store)
      | test(=placement_is_claimed_and_fenced_on_object_store)'

  echo "==> QA tier: stopping Azurite (S3 must not be able to reach Azure)"
  docker rm -f azurite >/dev/null 2>&1 || true

  echo "==> QA tier [2/2]: S3 (LocalStack, s3://) — restart proofs"
  export AWS_ENDPOINT="http://127.0.0.1:$S3_EMULATOR_PORT" AWS_ALLOW_HTTP=true AWS_VIRTUAL_HOSTED_STYLE_REQUEST=false
  export AWS_ACCESS_KEY_ID="$S3_ACCESS_KEY" AWS_SECRET_ACCESS_KEY="$S3_SECRET_KEY" AWS_REGION=us-east-1
  # Both restart proofs; the recall ratchet runs on ONE strict backend (Azure),
  # so skip it here with --skip. (An older comment here claimed cargo takes
  # only ONE positional filter; it takes several — the tier gate below passes
  # three. --skip is used because it is an EXCLUSION, which a positional
  # filter cannot express.)
  PROXIMADB_OBJECT_STORE_URL="s3://$CONTAINER_BUCKET/qa-restart-s3" \
    CARGO_BUILD_JOBS=1 cargo test -p proximadb-server --features cloud-full \
    --test object_store_restart_recovery \
    -- --ignored --nocapture --test-threads=1 --skip cold_recall_ratchet

  echo "==> QA tier complete (Azure strict + S3 strict; GCS lives in --nightly)"
  exit 0
fi

if [ "$SCOPE" = "mlflow-s3" ]; then
  # TD-MLOPS-4 S1-remainder, split out of --qa (TD-OBJSTORE-5): the MLflow
  # artifact seam battery against the REAL S3 protocol (the lane's LocalStack).
  #
  # Why its own scope. An earlier comment here claimed this was "a near-free
  # incremental lib-test run" because cloud-full was already built. That was
  # wrong, and it is what put the --qa job over the 16GB runner ceiling: the
  # other --qa steps build INTEGRATION test targets, which link the `proximadb`
  # lib compiled WITHOUT cfg(test). `--lib` builds a different target entirely --
  # the lib-test, i.e. cfg(test) over ~779k LOC and ~7,100 inline tests. That is
  # the single largest codegen unit in the workspace, not an increment, so --qa
  # paid two near-cliff memory peaks and was evicted mid-compile
  # ("runner has received a shutdown signal") at 76 of its 90 allowed minutes,
  # twice in a row, having failed 6 of its last 8 runs.
  #
  # Splitting gives each peak its own fresh runner. It also puts this test where
  # it belongs: it proves an MLflow artifact seam, not object-store restart
  # correctness, and shares the --qa lane only because both want an S3 emulator.
  echo "==> TD-MLOPS-4 S1: MLflow S3 artifact seam conformance (LocalStack)"
  export AWS_ENDPOINT="http://127.0.0.1:$S3_EMULATOR_PORT" AWS_ALLOW_HTTP=true AWS_VIRTUAL_HOSTED_STYLE_REQUEST=false
  export AWS_ACCESS_KEY_ID="$S3_ACCESS_KEY" AWS_SECRET_ACCESS_KEY="$S3_SECRET_KEY" AWS_REGION=us-east-1
  PROXIMADB_MLFLOW_ARTIFACTS_TEST_URL="s3://$CONTAINER_BUCKET/mlflow-seam-conformance" \
    CARGO_BUILD_JOBS=1 cargo test -p proximadb --features cloud-full --lib \
    services::mlflow_artifact_s3::tests::s3_backend_passes_seam_conformance \
    -- --exact --nocapture
  echo "==> MLflow S3 artifact seam: PASS"
  exit 0
fi

if [ "$SCOPE" = "nightly" ]; then
  # TD-OBJSTORE-5 S4 (ADR-063 D8 nightly tier): GCS (fake-gcs) restart + recall,
  # BEST-EFFORT — fake-gcs/object_store incompatibilities are documented, so
  # failures warn and never block promotion (GCS is explicitly NOT called a gate
  # while warn-only). Runs on a schedule, off the promotion path.
  echo "==> TD-OBJSTORE-5 nightly tier: GCS (fake-gcs, gs://) — best-effort"
  export PROXIMADB_GCS_TEST_ENDPOINT=http://localhost:80
  export STORAGE_EMULATOR_HOST=http://localhost:80
  if PROXIMADB_OBJECT_STORE_URL="gs://$CONTAINER_BUCKET/nightly-restart-gcs" \
    CARGO_BUILD_JOBS=1 cargo test -p proximadb-server --features cloud-full \
    --test object_store_restart_recovery \
    -- --ignored --nocapture --test-threads=1; then
    echo "==> GCS nightly restart + recall: PASS"
  else
    echo "::warning::GCS nightly restart/recall failed (best-effort tier — file an issue, do not block)"
  fi
  exit 0
fi

cargo test -p proximadb-object-store --features aws,azure,gcp -- --ignored --nocapture \
  put_with_tier_accepted_by_azurite \
  put_with_tier_accepted_by_s3_emulator \
  put_with_tier_against_fake_gcs

if [ "$SCOPE" = "all" ]; then
  echo "==> TD-168: cold-graph Cool-tier payload round-trip over Azurite"
  CARGO_BUILD_JOBS=1 cargo nextest run -p proximadb --features azure \
    --test object_store_library_contracts --profile integration \
    --run-ignored only --retries 0 --no-tests fail \
    -E 'test(=cold_graph_record_store_round_trips_on_real_azure)'
fi

# ── Resident-tier read-back (the only thing that proves the tier was APPLIED) ──
#
# `object_store` 0.13 cannot surface the tier on read, so the Rust tests can only
# assert that a tiered PUT was ACCEPTED and round-trips — which a backend that
# silently swallows `x-amz-storage-class` also satisfies. These out-of-band reads
# are what close that gap.
#
# THE KEY IS RESOLVED BY LISTING, not spelled out, and that is load-bearing. The
# tests open their store with `from_url("s3://bucket/cold/probe-s3.bin")` and then
# write `Path::from("cold/probe-s3.bin")` into it — and object_store treats the
# URL's path as a PREFIX, so the object actually lands at
# `cold/probe-s3.bin/cold/probe-s3.bin`. The previous read-back queried the
# undoubled name, found nothing, and warned — so the "strong read-back" this job
# advertises had been VACUOUS since it was written. On the only arm that existed:
# Azure. The S3 arm is new, and it failed immediately for the same reason, which
# is how the Azure one came to light. Nobody noticed because it only warned.
# See TD-CI-7.
PROBE_SUFFIX="cold/probe-s3.bin"
echo "==> Strong read-back: confirm the S3 emulator persisted the Cool tier"
S3_KEY="$(s3_aws s3api list-objects-v2 --bucket "$CONTAINER_BUCKET" \
  --query "Contents[?ends_with(Key, '$PROBE_SUFFIX')].Key | [0]" --output text 2>/dev/null || echo "")"
if [ -z "$S3_KEY" ] || [ "$S3_KEY" = "None" ]; then
  echo "::error::no object ending in '$PROBE_SUFFIX' in bucket '$CONTAINER_BUCKET' — the tier \
test did not write its probe, so the tier cannot be verified"
  exit 1
fi
S3_CLASS="$(s3_aws s3api head-object --bucket "$CONTAINER_BUCKET" --key "$S3_KEY" \
  --query StorageClass --output text 2>/dev/null || echo "")"
echo "  s3 StorageClass($S3_KEY) = '${S3_CLASS:-<unset>}'"
if [ "$S3_CLASS" = "STANDARD_IA" ]; then
  echo "  S3 Cool tier persisted (STANDARD_IA)"
else
  # HARD failure: this is the only check on the S3 side that distinguishes "the
  # tier was applied" from "the header was swallowed" (ADR-036).
  echo "::error::the S3 emulator did not persist STANDARD_IA (got '${S3_CLASS:-<unset>}') — \
a tiered PUT that is accepted but not applied makes this job vacuous"
  exit 1
fi

echo "==> Strong read-back: confirm Azurite persisted the Cool tier"
AZ_BLOB="$(az storage blob list --container-name "$CONTAINER_BUCKET" \
  --connection-string "$AZURITE_CONN" --query "[?ends_with(name, 'cold/probe-azure.bin')].name | [0]" \
  -o tsv 2>/dev/null || echo "")"
TIER="$(az storage blob show --container-name "$CONTAINER_BUCKET" --name "${AZ_BLOB:-cold/probe-azure.bin}" \
  --connection-string "$AZURITE_CONN" --query properties.blobTier -o tsv 2>/dev/null || echo "")"
echo "  Azurite blobTier(${AZ_BLOB:-<not found>}) = '${TIER:-<unknown>}'"
if [ "$TIER" = "Cool" ]; then
  echo "  Cool tier persisted on a real Azure API"
elif ! command -v az >/dev/null 2>&1; then
  # A genuine skip, distinguished from a failure. This is the ONLY reason this
  # arm may stay quiet: `az` is not installed everywhere the script runs locally.
  echo "::warning::az CLI not installed — Azure resident tier not verified (install az, or \
run this in CI where it is preinstalled)"
else
  # HARD failure now. This arm was warn-only, and because it was ALSO querying a
  # key that never existed (TD-CI-7), it reported '<unknown>' on every run since
  # it was written — a check that could not fail, looking for a subject it could
  # not find. With the key resolved it genuinely reports `Cool`, so there is no
  # longer any reason for it to be unable to fail.
  echo "::error::Azurite did not report Cool tier (got '${TIER:-<unknown>}') for \
'${AZ_BLOB:-<not found>}' — the header was accepted but the resident tier was not applied"
  exit 1
fi

echo "==> Cloud emulator tier validation complete"

# ── TD-TIER-1 SC5: tier round-trip of a FLUSHED+COMPACTED segment (server path) ──
#
# The probes above prove a tiered PUT is APPLIED by the object store. This
# section proves the SERVER's write path (create → admission → flush plan →
# enqueue_due_compaction → tiered publish) puts the collection's configured
# tier on the COMPACTION OUTPUT (L1) while the L0 flush output stays at the
# account default — the tier mix at rest. `object_store` 0.13 cannot surface a
# tier on read (TD-CI-7), so the Rust test
# (compaction_output_carries_the_collection_tier_end_to_end) drives the real
# server against the emulator, asserts the L0/L1 mix structurally, and leaves
# the inventory in a manifest; the tier VALUES are asserted out-of-band below.
# One build (--features aws,azure), two arms (Azurite + LocalStack). GCS stays
# best-effort/nightly like every other tier read-back in this script.
#
# SCOPE-GATED away from --fast: this section compiles the full
# proximadb-server test target (~12.8GB peak rustc, 35-40m serialized — the
# same class the qa-gate job budgets 120m + sccache + swap for). The --fast PR
# job (ci.yml object-store-emulator-tests, 15m, read-only rust-cache, no
# sccache) exists precisely to avoid that compile; running the section there
# would kill the job mid-build on the very PR that adds it. Default/--all
# scope (the qa-gate cloud-emulator job + local `make cloud-emulator-test`)
# has the budget.
if [ "$SCOPE" = "fast" ]; then
  echo "==> TD-TIER-1 SC5 tier round-trip: skipped in --fast scope (heavy server-test build; runs in default/--all)"
else
TIER_MANIFEST="$(mktemp -t tier_roundtrip.XXXXXX.json)"
export PROXIMADB_TIER_ROUNDTRIP_MANIFEST="$TIER_MANIFEST"

tier_manifest_keys() { # $1 = "l0" | "l1" — full object keys (bucket stripped), one per line
  # HARD-FAILS on an extraction error or an empty set: a silent empty list
  # would make the read-back loops below iterate nothing and exit 0 — a check
  # that could not fail, looking for a subject it could not find (TD-CI-7).
  # The Rust test guarantees >=1 object of each class before writing the
  # manifest, so emptiness here means the harness itself broke.
  local keys
  keys="$(python3 -c '
import json, sys
manifest = json.load(open(sys.argv[1]))
field = sys.argv[2]
for url in manifest[field]:
    rest = url.split("://", 1)[1]
    print(rest.split("/", 1)[1])
' "$TIER_MANIFEST" "$1")" || {
    echo "::error::manifest key extraction for '$1' failed — the tier read-back cannot run"
    exit 1
  }
  if [ -z "$keys" ]; then
    echo "::error::manifest lists zero '$1' objects — the tier read-back would be vacuous"
    exit 1
  fi
  printf '%s\n' "$keys"
}

tier_roundtrip_run() { # $1 = label, $2 = PROXIMADB_OBJECT_STORE_URL
  echo "==> TD-TIER-1 SC5 tier round-trip ($1): armed-compaction output carries the collection tier"
  rm -f "$TIER_MANIFEST"
  # CARGO_BUILD_JOBS=1: same OOM discipline as the restart scope (a single
  # root-crate rustc peaks at ~12.8GB; the first arm pays the build, the
  # second reuses it).
  PROXIMADB_OBJECT_STORE_URL="$2" CARGO_BUILD_JOBS=1 cargo test -p proximadb-server \
    --features aws,azure --test object_store_restart_recovery \
    compaction_output_carries_the_collection_tier_end_to_end \
    -- --ignored --nocapture --test-threads=1 \
    || { echo "::error::tier round-trip test failed ($1)"; exit 1; }
  [ -s "$TIER_MANIFEST" ] || { echo "::error::tier round-trip ($1) wrote no manifest"; exit 1; }
}

tier_readback_azurite() {
  local failures=0 tier key
  while IFS= read -r key; do
    [ -n "$key" ] || continue
    tier="$(az storage blob show --container-name "$CONTAINER_BUCKET" --name "$key" \
      --connection-string "$AZURITE_CONN" --query properties.blobTier -o tsv 2>/dev/null || echo "")"
    echo "  blobTier($key) = '${tier:-<unknown>}'"
    if [ "$tier" != "Cool" ]; then
      echo "::error::compacted object '$key' is '${tier:-<unknown>}' — the collection tier never reached the compaction output"
      failures=$((failures + 1))
    fi
  done < <(tier_manifest_keys l1)
  while IFS= read -r key; do
    [ -n "$key" ] || continue
    tier="$(az storage blob show --container-name "$CONTAINER_BUCKET" --name "$key" \
      --connection-string "$AZURITE_CONN" --query properties.blobTier -o tsv 2>/dev/null || echo "")"
    echo "  blobTier($key) = '${tier:-<unknown>}' (L0 — must stay at the account default)"
    if [ "$tier" = "Cool" ]; then
      echo "::error::L0 object '$key' carries Cool — flush output must keep the account default (minimum-duration trap)"
      failures=$((failures + 1))
    fi
  done < <(tier_manifest_keys l0)
  [ "$failures" -eq 0 ] || exit 1
}

tier_readback_s3() {
  local failures=0 class key
  while IFS= read -r key; do
    [ -n "$key" ] || continue
    class="$(s3_aws s3api head-object --bucket "$CONTAINER_BUCKET" --key "$key" \
      --query StorageClass --output text 2>/dev/null || echo "")"
    echo "  StorageClass($key) = '${class:-<unknown>}'"
    if [ "$class" != "STANDARD_IA" ]; then
      echo "::error::compacted object '$key' is '${class:-<unknown>}' — the collection tier never reached the compaction output"
      failures=$((failures + 1))
    fi
  done < <(tier_manifest_keys l1)
  while IFS= read -r key; do
    [ -n "$key" ] || continue
    class="$(s3_aws s3api head-object --bucket "$CONTAINER_BUCKET" --key "$key" \
      --query StorageClass --output text 2>/dev/null || echo "")"
    echo "  StorageClass($key) = '${class:-<unknown>}' (L0 — must stay at the account default)"
    if [ "$class" = "STANDARD_IA" ]; then
      echo "::error::L0 object '$key' carries STANDARD_IA — flush output must keep the account default (minimum-duration trap)"
      failures=$((failures + 1))
    fi
  done < <(tier_manifest_keys l0)
  [ "$failures" -eq 0 ] || exit 1
}

# Arm 1 — Azurite (adls://): the production from_url + emulator env.
export PROXIMADB_AZURE_EMULATOR=1 AZURE_STORAGE_USE_EMULATOR=true AZURE_ALLOW_HTTP=true
export AZURE_STORAGE_ACCOUNT=devstoreaccount1 AZURE_STORAGE_ACCOUNT_NAME=devstoreaccount1
tier_roundtrip_run "Azurite adls" "adls://$CONTAINER_BUCKET/tier1-tier-roundtrip"
if command -v az >/dev/null 2>&1; then
  tier_readback_azurite
else
  echo "::warning::az CLI not installed — Azure tier round-trip not verified out-of-band"
fi

# Arm 2 — LocalStack (s3://): the factory's endpoint/path-style overrides.
export PROXIMADB_S3_ENDPOINT="http://127.0.0.1:$S3_EMULATOR_PORT" PROXIMADB_S3_FORCE_PATH_STYLE=true
export AWS_ACCESS_KEY_ID="$S3_ACCESS_KEY" AWS_SECRET_ACCESS_KEY="$S3_SECRET_KEY" AWS_DEFAULT_REGION=us-east-1
tier_roundtrip_run "LocalStack s3" "s3://$CONTAINER_BUCKET/tier1-tier-roundtrip"
tier_readback_s3

echo "==> TD-TIER-1 SC5 tier round-trip validation complete"
fi
