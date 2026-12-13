# Checking the Parquet diagnostics from 13 December 2026

This standalone measurement program operates on known flat, signed test
columns. Nothing in the server or native reader links it. The production
reader owns authorization, delete handling and conservative pruning.
These probes assume valid fixtures and do not implement those contracts.

## Offline checks

Run here. The first check requires only Python 3. The second rebuilds
the 576 synthetic scans with the locked Rust dependencies and compares
every result, including the negative controls.

```sh
python3 check_receipts.py
mkdir -p target
cargo run --locked >target/page.csv
diff -u receipts/page.csv target/page.csv
```

The generator pairs each ordinal i from 0 through 65,535 with i or
(40,503 × i) modulo 65,536. The position page limit is twice the key
page limit. The writer uses 256-row batches, no dictionary, and page or
chunk statistics depending on the index arm. The source lists the exact
literals. Each arm checks the complete sequence of qualifying pairs
against generated rows after the residual. Physical ranges only describe
these local reads.

## Rechecking the recorded SF1 plans

`receipts/inputs.csv` identifies 44 rewritten Parquet objects by length
and SHA-256 without publishing data, endpoints or credentials. The
`ranges.tsv` receipt contains half-open offsets by file, query, reader
mode and phase. Key 0 is ticket number and key 1 is quantity. Query
`gt` compares against the first cut, `eq` against the second, and
`in` uses all four. The cuts in `src/main.rs` are 216000, 220000,
224000 and 236000 for ticket and 90, 95, 96 and 99 for quantity.

`check_receipts.py` derives each plan's requests and returned bytes
from the spans. It first charges a 4 KiB suffix, clips the other reads
at its start, and merges adjacent metadata ranges. It unions data
ranges independently at each permitted gap. It compares all four
counters for each of 96 plans to `garage.csv`. This is offline
accounting of an earlier Garage replay. It cannot validate a provider
response or measure latency.

Rebuilding `sf.csv` and `ranges.tsv` requires the exact SF1 store_sales
snapshot 675993968650022677 and its original file enumeration. Use only
authorized local input copies. The 11 files have no applicable deletes.
Read each file separately with PyArrow 20, projecting ss_ticket_number
then ss_quantity as signed int64. Keep each file in input order and
also sort that file by ascending ss_quantity. Write both variants with
dictionary encoding disabled and enabled.

```python
for layout, values in (("input", table), ("by_quantity", table.sort_by([("ss_quantity", "ascending")]))):
    for dictionary in (False, True):
        pq.write_table(
            values, f"target/sf1/{layout}-{int(dictionary)}-{i}.parquet",
            row_group_size=values.num_rows, data_page_size=16384,
            compression="zstd", write_page_index=True, write_batch_size=512,
            use_dictionary=dictionary,
        )
```

Number the original scan tasks from 0 through 10 in ascending
`file.file_path` order before writing any layouts.
Check lengths and hashes first. Different writer versions, Arrow schema
metadata or file enumeration can change bytes and offsets.

```sh
python3 - <<'PY'
import csv, hashlib, pathlib
with open("receipts/inputs.csv") as f:
    for r in csv.DictReader(f):
        data = (pathlib.Path("target/sf1") / r["file"]).read_bytes()
        assert len(data) == int(r["bytes"])
        assert hashlib.sha256(data).hexdigest() == r["sha256"]
PY
cargo run --locked -- sf >target/sf.csv
diff -u receipts/sf.csv target/sf.csv
diff -u receipts/ranges.tsv ranges.tsv
```

## Original dictionary evidence

`encoding.csv` records 253 original chunks. For each original file,
use `cargo run --locked --bin inspect -- FILE` to print those six
columns without a header. `cargo run --locked --bin membership -- FILE`
writes each signed INT64 dictionary next to that disposable input as
`FILE.column_index`, in little-endian order. Only use scratch copies.
Compare the sorted distinct dictionary entries with sorted unique
non-null PyArrow values for the same column and verify both endpoints
against its statistics. The span is max − min + 1. The recorded
`dense.csv` supplies cardinalities, spans and byte counts for 121
dictionaries. The offline check recomputes all four miss probabilities.
The model assumes independent uniform draws inside the bounds.
