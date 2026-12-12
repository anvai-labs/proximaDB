# PAX range reads on three local object stores

This experiment tests whether a growth budget buys enough fewer requests to
justify reading extra data. It replays the [local frontier](README.md) through
the Rust S3, Azure Blob and GCS adapters on Garage, Azurite and fake-gcs-server.
All three use the same unoptimized `cloud-full` test executable. The capture uses the
uniform gap change applied to base `a9c457c4b`. It exercises
an opt-in DataFusion reader and a separate vector I/O trace. No production
defaults, storage format or query routing change.

## Results and policy implications

All 9,204 observations passed. Each emulator logged 265,740 data GETs, for
797,220 across the three backends. The planned GET counts and body bytes
agreed for every query. The following medians in milliseconds use width 16.
Each cell shows **zero growth / 1 MiB / unlimited growth**. Read each row
across budgets within one emulator. Different servers and SDKs on a shared
host cannot rank hosted providers.

| Local backend | ANN input | Dense exact input | Warm title | Full control |
|---|---:|---:|---:|---:|
| Garage | 379.75 / 277.67 / 271.69 | 713.43 / 313.03 / 172.50 | 90.05 / 7.84 / 7.88 | 8.88 / 8.92 / 8.97 |
| Azurite | 95.58 / 68.43 / 69.37 | 446.99 / 271.44 / 217.55 | 17.72 / 7.47 / 7.18 | 8.86 / 8.80 / 8.45 |
| Fake GCS | 26.40 / 18.96 / 18.21 | 139.49 / 93.58 / 77.20 | 4.70 / 1.92 / 1.62 | 3.00 / 2.94 / 2.67 |

The plans explain why one universal growth budget is a poor fit.

* **Sparse ANN.** At 1 MiB the mean falls from 127.06 to 87.81 GETs while
  bytes rise from 65,536 to 1,029,568. Removing the cap saves only 2.28
  more GETs at a further 135,408 bytes per query. The last step changes
  the median by less than 4% in either direction. The fixed full-read
  control also moves by several percent. Keep a cap and measure the value
  of each remaining gap against the cost of a request, cache pressure and
  provider concurrency.
* **Dense exact.** The three plans use 391, 135 and 49 GETs. Going from the
  middle to the last saves 86 GETs for 352,256 additional bytes.
  Median times fall by 18–45%. On this object the planner can reproduce
  the uncapped plan with a 1,400,832-byte growth limit.
  Larger objects need their own gap distribution and in-flight memory cap.
* **Titles.** Zero growth fetches 1,915 bytes in 20 requests. It is slower
  here than the contiguous 812,313-byte full control. At 1 MiB the warm
  projection makes one request for 771,147 bytes. The same plan is possible
  at 769,232 bytes of growth. Consider packing adjacent title stripes, or
  choosing the contiguous read when predicted round trips dominate.
* **Concurrency.** At 1 MiB growth the single width-32 ANN pass on Garage
  reached 167.84 ms versus 277.67 ms at width 16. Azurite went from 68.43
  to 68.93 ms and fake GCS from 18.96 to 18.74 ms. Repeat with randomized
  width order and hosted workloads before increasing any default.

### Dense budget accounting

With evenly spaced, disjoint extents, each successful join removes one GET
at the same byte cost. Extending a window through its longest feasible prefix
leaves the fewest extents for the next window. No shorter first window can
reduce the number of remaining windows. The planner therefore spends the
budget only on successful joins, without allocating or sorting gap candidates.
The caller still supplies the growth limit and maximum gap. Each merged
window must fit the physical span. Nonuniform, overlapping and touching
inputs retain the existing gap ranking. An absent policy retains the
identity plan. This change leaves defaults and concurrency unchanged.

In the periodic exact fixture each gap costs 4,096 bytes. At most eight
extents fit in a 1 MiB window. For `n` extents and budget `b`, the minimum
GET count is `max(ceil(n / 8), n - floor(b / 4096))`. This formula assumes
the fixture's 64 KiB gap ceiling and sizes. It does not apply to arbitrary
vector shortlists.

| Rows | Zero budget | Earlier 1 MiB | Current 1 MiB | Minimum GETs | First budget at minimum |
|---|---:|---:|---:|---:|---:|
| 100,000 | 391 | 167 | 135 | 49 | 1,400,832 B |
| 1,000,000 | 3,907 | 3,683 | 3,651 | 489 | 14,000,128 B |

The [earlier planner](https://github.com/anvai-labs/proximaDB/blob/a9c457c4b891ee4cca69e4a1a0ae8a7fc2de6158/bench_results/pax_payload_20261212/CLOUD.md)
admitted gaps in file order on price ties. At 1 MiB it admitted 256 gaps,
but every eighth hit the span limit. This left 128 KiB unused. Under the
same cap the new plan accepts 32 more joins. On 100,000 rows, body bytes
rise from 50,520,064 to 50,651,136. Moving from 167 to 135 requests saves
19.2%. On 1M rows the relative saving is 0.87%. Each extra join is worth
doing only if one saved GET justifies another 4 KiB under the workload's
latency, transfer and memory constraints.

Across the 3,328 local vector observations on both revisions, 768 dense
cases saved GETs and 896 were unchanged. All 1,664 ANN cases matched on
requests, bytes and top-ten hit counts. Across the three emulators, pairing
the [previous capture](https://github.com/anvai-labs/proximaDB/blob/a9c457c4b891ee4cca69e4a1a0ae8a7fc2de6158/bench_results/pax_payload_20261212/cloud_raw.csv.gz)
by backend, width, trial, limit, route and sequence showed 288 changed dense
samples and 8,916 unchanged plans. The net difference was 3,024 fewer GETs
for 12,386,304 additional body bytes. These totals describe this trial mix.
The two runs were separated in time. Attribute the count differences to
the planner and treat cross-run timing differences as observational.

Use `cargo test --locked -p proximadb-storage-filesystem-types uniform_gap_tests`
for the one-byte boundary, input mapping and exhaustive comparison with all
contiguous partitions on 43,740 small cases. For the vector comparison,
repeat [the frontier sweep](README.md#reproduce-the-frontier) on both revisions
and pair rows by corpus, query, route and growth limit. Compare GETs,
returned bytes and top-ten hits, excluding timings. Each run separately
checks ranking stability and the exact filtered oracle.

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
