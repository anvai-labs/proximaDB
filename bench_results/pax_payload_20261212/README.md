# PAX payload projection and Parquet metadata probes

Run from the repository root. All fixtures are synthetic. These checks establish
local read volume and metadata coverage. They cannot establish provider latency,
request charges, competitive performance or recall.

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
