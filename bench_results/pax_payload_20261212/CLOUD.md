# PAX range reads on three local object stores

This experiment tests whether a growth budget buys enough fewer requests to
justify reading extra data. It replays the [local frontier](README.md) through
the Rust S3, Azure Blob and GCS adapters on Garage, Azurite and fake-gcs-server.
All three use the same unoptimized `cloud-full` test executable. It exercises
an opt-in DataFusion reader and a separate vector I/O trace. No production
defaults, storage format or query routing change.

## Results and policy implications

All 9,204 observations passed. Each emulator logged 266,748 data GETs, for
800,244 across the three backends. The planned GET counts and body bytes
agreed for every query. The following medians in milliseconds use width 16.
Each cell shows **zero growth / 1 MiB / unlimited growth**. Read each row
across budgets within one emulator. Different servers and SDKs on a shared
host cannot rank hosted providers.

| Local backend | ANN input | Dense exact input | Warm title | Full control |
|---|---:|---:|---:|---:|
| Garage | 379.56 / 275.71 / 267.80 | 739.72 / 358.77 / 171.51 | 90.04 / 7.78 / 7.91 | 9.26 / 8.85 / 9.23 |
| Azurite | 84.04 / 64.50 / 63.71 | 428.95 / 309.03 / 227.39 | 14.78 / 6.73 / 7.19 | 7.52 / 8.32 / 8.64 |
| Fake GCS | 27.24 / 19.78 / 19.34 | 150.04 / 107.86 / 90.61 | 4.88 / 2.22 / 2.30 | 3.10 / 3.33 / 3.21 |

The plans explain why one universal growth budget is a poor fit.

* **Sparse ANN.** At 1 MiB the mean falls from 127.06 to 87.81 GETs while
  bytes rise from 65,536 to 1,029,568. Removing the cap saves only 2.28
  more GETs at a further 135,408 bytes per query. Median times change by
  1–3% in that last step. The fixed full-read control also moves by several
  percent. Keep a cap and measure the value of each remaining gap against
  the cost of a request, cache pressure and provider concurrency.
* **Dense exact.** The three plans use 391, 167 and 49 GETs. Going from the
  middle to the last saves 118 GETs for just 483,328 additional bytes.
  Median times fall by 16–52%. The current planner can reproduce the
  uncapped plan with a bounded 1,597,440-byte budget on this object.
  Larger objects need their own gap distribution and in-flight memory cap.
* **Titles.** Zero growth fetches 1,915 bytes in 20 requests. It is slower
  here than the contiguous 812,313-byte full control. At 1 MiB the warm
  projection makes one request for 771,147 bytes. The same plan is possible
  at 769,232 bytes of growth. Consider packing adjacent title stripes, or
  choosing the contiguous read when predicted round trips dominate.
* **Concurrency.** With 1 MiB growth the single width-32 ANN pass on Garage
  reached 173.93 ms versus 275.71 ms at width 16. Azurite went from 64.50
  to 68.78 ms and fake GCS from 19.78 to 19.17 ms. Repeat with randomized
  width order and hosted workloads before increasing any default.

### Why the dense budget exceeds the bytes spent

A separate local call to `coalesce_ranges_budgeted` with the same dense mask
gave 55 GETs at 1.5 MiB and 49 GETs at 1,597,440 bytes. These intermediate
points are planner results only. The planner ranks 390 equal 4,096-byte gaps
by file order before it enforces the 1 MiB span. Every eighth gap crosses
that span and cannot merge. The unused allocation does not admit a later gap
outside the original cutoff.

To reproduce the count on this fixture, set
`m = min(390, floor(growth_bytes / 4096))`. The planner issues
`391 - m + floor(m / 8)` GETs. At 1 MiB it spends only 917,504 bytes.
Admitting all gaps spends 1,400,832 bytes. A follow-up should try returning
unused budget to later gaps and compare against this trace with the same
range order, span, memory bound and byte checks.

## What each measurement includes

* **Title.** The [256-document fixture](README.md#verified-payload-projection)
  has 20 blocks, 52 missing titles and wide bodies. Each sample creates a new
  split reader and times the read through collecting Arrow batches. The cold
  sample includes index discovery and verification. The full control reads
  surviving blocks with a warm index and no text cache. The warm projection
  reuses verified text descriptors under a 1 MiB metadata budget. Compare
  every batch, including order and nulls, to the local whole-file scan.
* **Sparse ANN rerank input.** For each of the first 32 SIFT queries,
  `pax_windows` selects 128 candidates from the first 100,000 base vectors
  using 112 dimensions of SQ8. Fetch their 128-dimensional f32 rows from a
  standalone 51,200,000-byte file. This times the retrieval of candidate
  values. It excludes candidate generation, reranking and recall computation.
* **Dense exact input.** Fetch the same file with a periodic predicate that
  keeps 248 out of each 256 rows and all of the final partial group. Repeat
  that fixed mask four times per setting, once every eight queries. This costs
  49,602,560 useful bytes. Search distance calculations are outside the timer.
  Both vector routes check every returned slice against the original bytes,
  in the original request order, after timing. They use the filesystem range
  planner directly. They do not exercise an end-to-end ANN or SST query.
* **Scope.** Setup, bucket operations, uploads, split discovery, LIST, HEAD
  and out-of-band checking are outside the data GET counts. Body byte totals
  exclude HTTP headers. A cold descriptor cache does not imply cold disk or a
  cold cloud service. The host was a shared Linux x86-64 WSL2 machine. Each
  emulator used three CPUs and tmpfs. The benchmark runs one store at a time.
  Local SDK, signing, scheduling, emulator CPU and serialization affect times.
  These data cannot establish hosted latency, cost or competitive parity.

## Controls

Use a 64 KiB maximum gap and 1 MiB physical span. The extra bytes allowed
across a wave start at zero, then double from 1 KiB to 1 MiB. A thirteenth
control removes only the growth bound with `u64::MAX`. Setting it explicitly
keeps the parallel path active. The absent setting selects a different path.
A concurrency limit bounds pending reads. It does not promise that all slots
are busy. Each setting starts fresh test processes to reset configuration.

Run three passes at width 16 in interleaved, reversed and rotated cap order,
then one sensitivity pass at width 32 in the reversed order. Each pass has
13 × 59 samples. Per setting, take one cold sample, then 11 full and 11 warm
reads in alternating pair order. Exclude the first pair from timing summaries
but retain it in the audit. Include all 32 sparse and four dense vector reads.
Medians pool the remaining samples at each width. Report nearest-rank p95
only for groups of at least 20. These are repeated observations on the same
fixtures. Treat small differences and the single width-32 pass as exploratory.

The runner identifies the fresh objects by child process ID and audits
actual data GET counts against container logs before publishing a CSV.
Azurite also logs HTTP 206 response lengths. Garage omits lengths. This
fake-gcs-server build logs `206 0` even when separate HTTP range probes
return 1, 76 and 8,192 bytes with matching Content-Length. For those two
stores body sizes come from the Rust trace. The GCS audit requires HTTP 206.
The verifier checks the trial matrix, nonzero timings, full and cold controls,
ANN growth bounds per query, stable counts and sizes across trials, equality per query across stores and
agreement with all 39 applicable points in `frontier.csv`.

## Reproduce

To validate the checked-in [observations](cloud_raw.csv.gz) and regenerate the
[summary](cloud_summary.csv) without Docker, Cargo or the SIFT corpus, run from
the repository root with Python 3.10 or newer.

```sh
set -e
bench=bench_results/pax_payload_20261212
mkdir -p target/pax-cloud
python3 -B "$bench/cloud_report.py" --raw "$bench/cloud_raw.csv.gz" --summary target/pax-cloud/recomputed.csv
diff -u "$bench/cloud_summary.csv" target/pax-cloud/recomputed.csv
(cd "$bench" && python3 -B -m unittest test_growth test_cloud_replay)
```

For fresh runs use Bash, Rust, Docker Engine on Linux, curl, sha256sum, the Azure CLI and
the [SIFT fvecs inputs](../pax_windows_20261212/README.md) under `$HOME/sift1m`.
The run used rustc 1.100.0 and Python 3.12.2. Run inside the repository with a
clean target directory for results. The test build deliberately disables
dependency optimizations to keep a single common test profile for all stores.
The example that prepares the inputs uses the release profile.

```sh
set -e
bench=bench_results/pax_payload_20261212
dir=target/pax-cloud
mkdir -p "$dir"
cargo build --release --locked -p proximadb-storage-common --example pax_windows
target/release/examples/pax_windows "$HOME/sift1m" --cloud-fixture >"$dir/shortlist.csv"
sha256sum "$dir"/{vectors.f32,shortlist.csv}
CARGO_INCREMENTAL=0 CARGO_TARGET_DIR=target/cloud-build CARGO_PROFILE_TEST_DEBUG=0 cargo --config 'profile.test.package."*".opt-level=0' --config 'profile.test.package.arrow.opt-level=0' --config 'profile.test.package.parquet.opt-level=0' --config 'profile.test.package.arrow-array.opt-level=0' --config 'profile.test.package.arrow-buffer.opt-level=0' test --locked -j 7 -p proximadb --lib --features cloud-full --no-run --message-format=json >"$dir/build.json"
exe=$(python3 -c 'import json,sys
for line in sys.stdin:
    item = json.loads(line)
    if item.get("executable") and item["target"]["name"] == "proximadb" and item["profile"]["test"]:
        print(item["executable"])' <"$dir/build.json")
test -x "$exe"
```

Expected SHA-256 digests for the unrotated inputs follow.

```text
d0ad618c42429e9e2261e37e7ecaf042af58e47117ad62d5935457e129d0ab21  vectors.f32
16306d7ad62b7bbf7a8c6c494504eb210c8534c547b1828b11705532ced22082  shortlist.csv
```

[cloud_lab.sh](cloud_lab.sh) pins the three images by digest, uses the
existing Docker bridge, binds loopback only and removes its own temporary
container and credentials on exit. It requires a local Docker engine that
retains access logs. Garage and Azurite use ephemeral host ports. The GCS
resumable upload path requires `127.0.0.2:80` to be free. The script leaves
an occupied port alone. No hosted accounts or cloud keys are needed.
Use fresh output folders on subsequent runs. A smoke run exercises the zero
budget on all routes. Sweep measurements go to a separate folder.

```sh
for store in fake-gcs azurite garage
do
    bash "$bench/cloud_lab.sh" smoke "$store" "$exe" "$dir/smoke"
    bash "$bench/cloud_lab.sh" sweep "$store" "$exe" "$dir/audited"
done
python3 -B "$bench/cloud_report.py" --trials "$dir/audited" --raw "$dir/new.csv.gz" --summary "$dir/new.csv"
diff -u <(cut -d, -f1-7 "$bench/cloud_summary.csv") <(cut -d, -f1-7 "$dir/new.csv")
```

The final comparison excludes timing fields. The observations contain only
numeric counters, trial labels, backend names and route names. No vector
values, request URLs or credentials are included.
