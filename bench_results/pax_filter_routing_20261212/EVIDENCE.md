# PAX index and vector controls

These experiments isolate index lookup, page pruning, encoding size, vector ranking and scan cost. None issues S3 requests. [Design](README.md) · [External comparisons](COMPARISON.md).

## Metadata lookup

[lookup.csv](lookup.csv) reports median nanoseconds per operation across six release trials after a warm-up, rotating order. Each trial uses 262,144 deterministic keys, 65,536 immutable entries with key `3i+1` and byte offset `i × 131072`, half hits for point queries. Range queries sum up to 64 consecutive offsets. Each operation checks a paired aggregate. There is no construction, parsing, network access or concurrent mutation in the timer.

| Resident structure | Point ns | Range ns |
|---|---:|---:|
| Direct table with holes | 2.87 | — |
| Rust HashMap | 23.65 | — |
| Sorted slice | 29.46 | 77.56 |
| Rust BTreeMap | 50.64 | 129.84 |

The direct table spends 1.5 MiB on offsets including holes. Logical packed pairs take 768 KiB before padding. The dense table does not generalize to arbitrary 64-bit IDs. Rust BTreeMap is a memory-resident comparison, not a disk B+ tree benchmark.

## How much does a Bloom filter buy?

[prune.csv](prune.csv) tests real `BlockPruneStatsBuilder` bytes through parsing and `block_may_match` on 391 full pages of 256 rows. Each page gets a deterministic sample of different fixed-width strings from a dictionary. Query every dictionary key against every page. All 8,046,780 page/key pairs were checked against exact membership for each of the four summary strategies. No false negatives occurred.

| Terms | Distinct per page | True pages per term | Bounds only | Current footer | 160 B footer | Current total B | Fallback total B |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 4 | 0.38 | 233.08 | 0.38 | 0.38 | 25,431 | 25,431 |
| 4096 | 32 | 3.05 | 368.11 | 9.40 | 9.40 | 27,386 | 27,386 |
| 4096 | 128 | 12.22 | 385.44 | 18.70 | 18.70 | 74,306 | 74,306 |
| 4096 | 129 | 12.31 | 385.50 | 385.50 | 18.92 | 10,964 | 74,306 |
| 4096 | 256 | 24.44 | 388.31 | 388.31 | 57.94 | 10,964 | 74,306 |
| 100 | 92 | 359.72 | 390.13 | 359.92 | 359.92 | 56,711 | 56,711 |

The table above describes segment footer statistics. **PXCD omits a segment's entire serialized prune-statistics table above 64 KiB.** The experiment models [that gate](../../crates/storage/proximadb-storage-common/src/centroid_directory.rs#L286) for one segment of 391 pages using the live Rust constant. For a usable decode key without statistics, [the reader keeps every page](../../src/storage/engines/sst/centroid_directory_reader.rs#L203). Smaller segments or multiple columns change this outcome. These are projected directory counts, not a server trace.

| Distinct per page, 4096 possible | Current directory pages | 160 B cap | 128 B cap | Table with 128 B cap |
|---:|---:|---:|---:|---:|
| 128 | 391.00 | 391.00 | 23.51 | 61,794 B |
| 129 | 385.50 | 391.00 | 23.83 | 61,794 B |
| 256 | 388.31 | 391.00 | 77.62 | 61,794 B |

The 128-byte experiment rebuilds all oversized or missing Blooms from the complete key set, retaining the exact small sets and smaller filters. The 160-byte fallback fills a 160-byte filter with every distinct key when the current builder discards its Bloom. It uses the existing hash and probe functions and round-trips through the current parser. This models the final bytes, excluding the writer's transition cost. For the 129 case, exact sorted page lists would cost 117,266 additional bytes and exact bitmaps 200,704 plus the shared dictionary. These two sizes are arithmetic estimates. The exact page column is ground truth. A page decision is not a GET or an authorization decision.

## Wire footprint

[wire.csv](wire.csv) measures round-tripped bytes per entry for 65,536 synthetic page descriptors. All encodings carry the same page ID, byte offset, row count, lower bound, upper bound and null count. Regular data has fixed stride and simple bounds. Irregular data keeps the same ID sequence but varies page length, count, bounds and nulls. The third column of numbers is the irregular size after Zstd level 3 in KiB.

| Representation | Regular B | Irregular B | Irregular KiB compressed |
|---|---:|---:|---:|
| JSON objects | 112.87 | 112.25 | 1,773 |
| JSON arrays | 47.87 | 47.25 | 1,423 |
| MessagePack maps | 79.33 | 78.87 | 1,306 |
| MessagePack arrays | 26.33 | 25.87 | 1,233 |
| Protobuf repeated messages | 28.80 | 28.90 | 1,378 |
| Avro object container | 20.97 | 21.50 | 1,225 |
| Fixed-width rows | 24.00 | 24.00 | 1,100 |
| Fixed-width columns | 24.00 | 24.00 | 1,031 |
| Parquet plain | 28.19 | 28.19 | 1,051 |
| Parquet delta | 1.06 | 12.75 | 813 |
| Indexed delta prototype | 1.04 | 12.62 | 808 |

[Parquet](https://parquet.apache.org/docs/file-format/data-pages/encodings/) uses 4,096-row groups, no dictionaries and optional native page compression. Other encodings use one external Zstd stream for the compressed comparison. Avro includes its schema and random sync marker, so compressed bytes may vary. JSON objects repeat names. Arrays need a shared positional schema. Protobuf supports tagged schema changes. The custom variant includes a 32-bit offset directory and six streams per 256 records with an anchor, minimum delta and packed deviations. It omits production framing, identity and checksum. Uncompressed indexed leaves support seeking. A single compressed stream would sacrifice that property. No codec CPU winner is inferred.

## Layout and hierarchy

[layout.csv.gz](layout.csv.gz) uses the first 100k SIFT1M vectors, 32 queries, 128 global L2 cells from eight Lloyd updates, 256 rows per page and 16 pages per synthetic segment. Assign 100 balanced random tenant labels, independent of vectors. Repeat each query with all 100 filters and without a filter. Reorder identical rows nine ways. Stable original IDs break ties. This is a global offline model, separate from the server's per-segment PCA/A0. Tenant labels are synthetic predicates.

| Major then minor order | Pages after tenant min/max | Tenant pages with exact membership | Global ANN pages, 16 cells | Tenant ANN pages, 32 cells | Tenant ANN segments, 32 cells |
|---|---:|---:|---:|---:|---:|
| Source | 390.25 | 361.12 | 389.44 | 183.79 | 24.96 |
| Cell | 390.38 | 361.96 | 67.91 | 104.17 | 20.73 |
| Cell → tenant | 212.19 | 131.15 | 67.91 | 32.83 | 19.24 |
| Four tenant buckets → cell → tenant | 375.10 | 96.22 | 110.66 | 31.51 | 6.76 |
| Tenant → cell | 4.87 | 4.87 | 389.59 | 4.74 | 1.24 |

Means count distinct pages or segments containing eligible rows in the selected cells, assuming exact membership available. They exclude the cost of acquiring membership. Probe order and accuracy are invariant to layout. Within the selected cells use exhaustive distances against eligible top-10 truth. Global recall at 16 probes was 99.375%. Tenant recall was 95.07% at 16 and 99.77% at 32. The tenant-first exact scan touches 4.87 pages versus 4.74 for routing at 32 probes. Scanning all 1,000 eligible rows may be preferable there. The bucketed case highlights why minimizing pages alone can miss object fan-out.

Even with the final, true kth distance available in advance, coordinate bounds and full-space enclosing balls combined excluded only 0.125 of 391 pages on average in source order, and 63.91 in cell order for global queries. In cell → tenant order they excluded 60.78 globally but only 4.31 additional pages among 131.15 tenant pages. The experiment checks lower bounds against every member in float64. Exact production exclusion still needs conservative rounding for the actual kernel.

## Filtered ranking

[Release example](../../crates/storage/proximadb-storage-common/examples/pax_filter_routes.rs) uses the same 100k base rows and 32 queries. Three trials per view use nine arms over seven predicates. Each group of nine query/trial pairs gets a new deterministic permutation with balanced rotations. Each arm appears 10 or 11 times in each position per mask and view. The 12,096 records reuse the same queries. Each view recalculates exact filtered FP32 L2 truth with a deterministic ordinal tie-break. The second view applies a normalized Walsh–Hadamard transform to both sides. The original integer-valued SIFT coordinates happen to fit FP16. The transformed corpus stresses quantization.

| Mask | Direct SQ8 → FP32, 32 | Direct SQ8 → FP32, 128 | RaBitQ 256 → SQ8 → FP32, 32 | FP16 storage | Exact global top 1024 then filter |
|---|---:|---:|---:|---:|---:|
| 1% random | 100% | 100% | 100% | 100% | 95.31% |
| 1% nearest | 100% | 100% | 97.50% | 100% | 100% |
| 1% farthest | 56.56% | 97.81% | 32.19% | 100% | 0% |
| 1% farthest, rotated | 34.06% | 81.88% | 22.50% | 85.31% | 0% |

Rows show mean ID recall@10. Nearest and farthest predicates depend on exhaustive ranks and are deliberate adversarial examples. Counts of distance-equivalent ties are included in the raw files. Postfilter arms are quality controls, with zero as a timing sentinel. An eligible result set can be hard even when the predicate is applied first.

On the random 1% mask pooled median elapsed time was 312.5 µs for exact, 46 µs for direct SQ8 → 32 and 349 µs for [whole-region RaBitQ](../../crates/storage/proximadb-block-format/src/coalesced_rabitq.rs) → 256 → SQ8 → 32. When first in the sequence, their medians were 329, 215 and 585 µs respectively over only 10–11 observations each. Reuse of hot data strongly affects these numbers. Do not select a routing threshold from their ratios. The RaBitQ implementation visits all slots and sorts eligible scores. This comparison includes algorithm and implementation differences. It bypasses A0, mask construction, network and materialization. The `bounded_ids` control covers **every** eligible row with [SQ8 and signed residual intervals](../../crates/storage/proximadb-storage-common/examples/pax_windows/refine.rs), then scores ambiguous rows. It matched ordered exact IDs throughout. At 1% random its pooled median was 822.5 µs and averaged 0.0625 raw refinements. Rotated farthest needed 22.34. The extra resident layer costs 136 bytes per 128-dimensional row.

For geometry alone, plan reads of **all** eligible FP32 rows using 64 KiB maximum gap, 1 MiB maximum span and 25% extra bytes per batch. One contiguous 1,000-row mask touched 4 pages, 1 range and 512,000 bytes. The random 1,000-row mask touched 365 pages, 920 ranges and 640,000 bytes. Interleaving 256 FP16, 128 SQ8 and 24 RaBitQ bytes alongside each 512-byte vector increased those range counts to 687 and 944. These are plans shared across arms, not measured per-route reads. `packed_gets` assumes perfect reordering for that one predicate.

## Reproduce

Run `python3 bench_results/pax_filter_routing_20261212/summarize.py` on the committed files with the standard library. It checks trial coverage, determinism, control quality and layout pairing. To regenerate from the repository root, use Rust 1.100, Python 3.12 with NumPy 1.26.4, PyArrow 20.0.0, avro 1.10.2, protobuf 6.31.1, msgpack 1.0.3 and zstandard 0.23.0. The machine was a shared WSL VM on a Ryzen 9 7950X. Adjust CPU affinity to the host. The width control alone needs 10.24 GB of codes. Source files are external SIFT1M fvecs with SHA-256 `21f66e2975057b5728ba56de1c825bac4f4d89d596609ae985741c6242631816` (base) and `f7fc9be140accdfd64116c2fa2365ecdb69b8f084970c6b0532db5ff79ac8fdc` (queries).

```sh
set -eu
export CARGO_TARGET_DIR=target/leaf CARGO_INCREMENTAL=0 RAYON_NUM_THREADS=4
d=bench_results/pax_filter_routing_20261212
bin=target/leaf/release/examples
cargo test --locked --release -p proximadb-storage-common --lib --example pax_filter_routes --example pax_metadata_indexes
cargo build --locked --release -p proximadb-storage-common --example pax_filter_routes --example pax_metadata_indexes
taskset -c 8 "$bin/pax_metadata_indexes" >target/prune.csv
taskset -c 8 "$bin/pax_metadata_indexes" --lookup >target/lookup.csv
for t in 1 2 3; do
  for k in sift rotate; do
    taskset -c 8,10,12,14 "$bin/pax_filter_routes" "$HOME/sift1m" "--$k" "$t" >"target/route-$k-$t.csv"
  done
done
for t in 1 2 3; do
  taskset -c 8,10,12,14 "$bin/pax_filter_routes" --width >"target/width-$t.csv"
done
OPENBLAS_NUM_THREADS=2 python3 "$d/layout.py" "$HOME/sift1m" >target/layout.csv
python3 "$d/wire.py" >target/wire.csv
python3 "$d/summarize.py" target
```
