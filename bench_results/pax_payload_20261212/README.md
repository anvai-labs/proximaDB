# PAX payload projection and Parquet metadata probes

Run from the repository root. The title, Bloom and Parquet fixtures are synthetic.
The vector sweep uses SIFT1M. These checks establish local read volume and
metadata coverage. They cannot establish provider latency,
request charges, competitive performance or recall.

The [three-store replay](CLOUD.md) repeats the title, ANN candidate and
dense exact reads against local Garage, Azurite and fake-gcs-server. It
compares returned data, server request counts and local timing separately.

## Parquet capabilities

Run with PyArrow 20.0.0 and DuckDB 1.4.4. With no arguments the script creates
three temporary files using two writers. Give it local files to inspect actual
exports. Each count represents column chunks advertising the feature.

```sh
python3 bench_results/pax_payload_20261212/inspect_parquet.py
python3 bench_results/pax_payload_20261212/inspect_parquet.py /path/to/export.parquet
```

Both columns are signed integers with 10,000 rows in five row groups.
`category` cycles through 30 values. `id` has 10,000 distinct values.

| Writer and configuration | Column | Chunks | Statistics | Dictionary | Column index | Offset index | Bloom offset | Bloom length |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| PyArrow, minimal | each | 5 | 0 | 0 | 0 | 0 | 0 | 0 |
| PyArrow, page index and statistics enabled | each | 5 | 5 | 5 | 5 | 5 | 0 | 0 |
| DuckDB, Bloom target 1% | category | 5 | 5 | 5 | 0 | 0 | 5 | 5 |
| DuckDB, Bloom target 1% | id | 5 | 5 | 0 | 0 | 0 | 0 | 0 |

A reader must check each chunk. The script checks metadata presence only.
It does not validate individual bounds, Bloom contents, data-page CRCs,
snapshot membership or execution by another engine. No Snowflake or Databricks
exports were supplied. See the [Parquet contract](../../docs/12-design/PAX_V3_UNIFIED_SUBSTRATE_SPEC_2026_09.adoc#payload-projection).

## PAX string Bloom saturation

```sh
cargo test --locked -p proximadb-block-format --test verified_text -- --nocapture
```

For each block the test inserts sequential `doc-` identifiers padded to eight
digits starting at zero. It probes 10,000 absent identifiers starting at
10,000. Every inserted ID must pass. The comparison holds the native three
salted probes constant and isolates the Bloom from min/max hash bounds. The
candidate uses 12 bits per distinct ID, clamped to 32–2,048 bytes.

| Distinct IDs | Writer bytes | Writer false positives | Candidate bytes | Candidate false positives |
|---:|---:|---:|---:|---:|
| 16 | 32 | 49 | 32 | 49 |
| 32 | 32 | 290 | 48 | 88 |
| 64 | 32 | 1,390 | 96 | 102 |
| 128 | 32 | 4,636 | 192 | 134 |
| 256 | 32 | 9,123 | 384 | 114 |
| 512 | 32 | 10,000 | 768 | 131 |
| 1,024 | 32 | 10,000 | 1,536 | 137 |
| 4,096 | 32 | 10,000 | 2,048 | 1,433 |

The current filter saturates early on this distribution. At 4,096 keys even
the candidate hits its cap. Prioritize frequently probed equality columns and
measure saved GETs against larger footer reads on skewed workloads before a
writer change. This experiment leaves block and segment formats unchanged.
The PXCD aggregate statistics cap does not size individual block Blooms.

## Verified payload projection

```sh
env -u PROXIMADB_FS_READ_RANGES_COALESCE_GAP cargo test --locked -p proximadb --lib verified_payload_projection -- --nocapture
```

The test writes 256 ordered documents with a 4,096-character body, a nullable
UTF-8 title and a missing column. It uses a 64 KiB block target, scalar LZ4 when
smaller, an immutable segment, a 1 MiB provider metadata budget and default
range coalescing. Each measured read constructs a new split reader. Cold reads
include index discovery. The control has a warm segment index and no projection
cache. Warm reads reuse verified stripe metadata. Counters come from the local
filesystem trace and include metadata reads. All three paths must produce the
same Arrow batches as a whole-file scan, including 52 missing titles.

The measurement covered 20 blocks. Each cell reports traced bytes / range
reads. Growth refers to the extra byte budget for bridging gaps within a wave.

| Gap policy | Growth | Cold | Control | Warm projection |
|---|---:|---:|---:|---:|
| Default, unset | — | 820,593 / 22 | 812,313 / 20 | 1,915 / 20 |
| Adjacent only, 0 B | — | 820,593 / 3 | 812,313 / 1 | 1,915 / 20 |
| 64 KiB | 64 KiB | 820,593 / 3 | 812,313 / 1 | 30,953 / 19 |
| 64 KiB | 128 KiB | 820,593 / 3 | 812,313 / 1 | 112,966 / 17 |

```sh
PROXIMADB_FS_READ_RANGES_COALESCE_GAP=0 cargo test --locked -p proximadb --lib verified_payload_projection -- --nocapture
for growth in 65536 131072
do
  PROXIMADB_FS_READ_RANGES_COALESCE_GAP=65536 PROXIMADB_FS_READ_RANGES_GROWTH_BYTES=$growth cargo test --locked -p proximadb --lib verified_payload_projection -- --nocapture
done
```

With default settings, warm reads saved 99.76% of the control bytes and zero
requests. Adjacent merging let the control read every block in one request.
The narrow plan then traded 19 extra requests for 810,398 fewer bytes. The
break-even cost of one request is approximately 42,653 bytes of read cost on
this fixture, ignoring CPU, concurrency and latency. For request-sensitive
storage, compare the two coalesced plans before choosing. Keep the provider
opt-in. Evaluate a contiguous run of frequently selected text stripes across
blocks on compacted segments before changing the layout.

## Growth sweep

The [frontier CSV](frontier.csv) reports totals for each workload. Divide by
the query count for means. Growth is the budget for otherwise unrequested
bytes across the whole wave. The maximum gap is 64 KiB. Each physical span
is at most 1 MiB. The unlimited control relaxes only the wave budget.

For each route, minimize `bytes + w × range_reads`. Here `w` is the cost of a
request expressed as equivalent bytes of transfer and processing. Calibrate
it per backend. Weights below are sensitivity examples. No provider price
or latency is assumed. The last CSV column gives the weight at which the
configuration becomes cheapest among tested policies, rounded to 0.001 bytes.
At a crossing either policy is optimal. Empty entries never win outright,
duplicate another policy or tie only at a crossing. The comparison excludes
cache residency, concurrency, memory pressure and tail latency.

* For the title fixture, halve the budget from 1 MiB to 1 KiB and add zero.
Bisect intervals where read counts change down to a single byte. This uses
the monotonicity of the fixture, where all selected ranges fit a single span.
The first merge costs 29,038 bytes. A 769,232-byte budget reaches one read
and transfers 771,147 bytes. No larger budget helps here. The final merge
is worth doing once a request costs at least 41,242 byte equivalents.
* Vector arms use the same grid with zero and unlimited controls. Run the
first 32 queries at 100,000 and 1,000,000 SIFT rows, each with original
coordinates and with a distance-preserving rotation. The in-memory object
store serves physical ranges. Every arm checks identical top-ten order
within its route. The ANN proxy uses 128 candidates selected from 112
dimensions of SQ8 followed by f32 reranking. It measures reranking I/O only.
* For the periodic exact predicate, each eliminated read costs 4,096 extra
bytes. Under the 1 MiB ceiling, prefer zero below that weight and 1 MiB
above it. The uncapped control consolidates even more requests. At one
million rows this gives 489 reads versus 3,651 at 1 MiB and 3,907 at zero.
At 100,000 rows those counts are 49, 135 and 391. The
[dense budget accounting](CLOUD.md#dense-budget-accounting) explains the
change from 3,683 and 167 reads at 1 MiB on the earlier planner.
* For ANN at one million original rows, 512 KiB to 1 MiB saves 20 requests
over 32 queries for 1,176,576 extra bytes. That step breaks even at
58,828.8 bytes per request. A lower weight may favor a much smaller budget.

### Reproduce the frontier

Use Python 3.10 or newer and SIFT fvecs files under `$HOME/sift1m`. This uses the same
loader and shortlist as the [window experiment](../pax_windows_20261212/README.md).
The comparison uses counts and bytes. The recorded microsecond field
is excluded. Optimizing only the example with `cargo rustc` is sufficient
for this check.

```sh
set -e
bench=bench_results/pax_payload_20261212
mkdir -p target
cargo test --locked -p proximadb --lib --no-run --message-format=json >target/projection-build.json
exe=$(python3 -c 'import json,sys
for line in sys.stdin:
    obj = json.loads(line)
    if obj.get("executable") and obj["target"]["name"] == "proximadb" and obj["profile"]["test"]:
        print(obj["executable"])' <target/projection-build.json)
test -x "$exe"
cargo build --release --locked -p proximadb-storage-common --example pax_windows
run_sweep() {
    target/release/examples/pax_windows "$HOME/sift1m" --growth-sweep "$@"
}
run_sweep >target/growth-sift.csv
run_sweep --rotate >target/growth-rotate.csv
run_sweep --million >target/growth-million.csv
run_sweep --million --rotate >target/growth-million-rotate.csv
python3 -B "$bench/growth.py" --projection "$exe" --vectors target/growth-sift.csv target/growth-rotate.csv target/growth-million.csv target/growth-million-rotate.csv --output target/frontier.csv
diff -u "$bench/frontier.csv" target/frontier.csv
(cd "$bench" && python3 -B -m unittest test_growth)
```
