# Shared AnvaiReader default qualification

The native host inherits `Budgeted` through `RunReadOptions`. Raw pgdatalake
COW/rewrite and `ReadTaskOptions` defaults remain `Off`. An adapter unit test
proves an unset preference stays `None`; the upstream reader test proves that
`None` resolves to `Budgeted`. The upstream loopback fixture extends one file
to 65,536 extra rows in 16 groups and proves the physical default: unset
matches `Budgeted` and differs from `Off`. `Auto`, `On` and `Budgeted` read
identically on this fixture; `Bulk` differs from the inherited policy by
coalescing the first file's two touching ranges into one request. The adapter
unit test guards only the stored field; the physical proof is the ignored
loopback test, which runs locally and is not part of CI.

## Corpus results

| Scale | Corpus | Primary reference matches | Independent matches | Native statements | Metadata matches |
|---:|---|---:|---:|---:|---:|
| 1 | TPC-DS `px99` | 99 | 0 | 99 | 99 |
| 1 | TPC-DS `pg103` | 103 | 0 | 103 | 103 |
| 1 | TPC-H `h22` | 22 | 0 | 22 | 22 |
| 10 | TPC-DS `px99` | 99 | 0 | 99 | 99 |
| 10 | TPC-DS `pg103` | 101 | 2 | 103 | 103 |
| 10 | TPC-H `h22` | 22 | 0 | 22 | 22 |

All 448 statements completed through native PGWire. There were no native
fallbacks or native execution failures. The two SF10 independent matches are
`pg103.001` and `pg103.085`, whose PostgreSQL 19 references timed out when the
fixture was prepared. Their independent answers were derived by `derive_fee.py`
(Python integer arithmetic over the pinned Iceberg inputs) and bound before
this corpus, so the runner compared both native outputs against them directly
and recorded `independent_match` with matching metadata. Separately, the
offline `alternate.py` verifier matched the same native outputs against
DuckDB on the same snapshots, including labels, NULLs and unrounded values.
The strict SF10 TPC-DS gate remains non-green because those two primary
references are timeouts; they are not counted as primary matches.

A separate two-query control reran both statements through the ordinary runner
as an independent check. The [targeted summary](../../../../bench_results/shared_reader_default_20261217/returns-summary.json)
records 200 ordered rows and 2.128 seconds.

| Run | Sum of statement seconds | Result rows |
|---|---:|---:|
| SF1 TPC-DS | 281.194 | 23,625 |
| SF1 TPC-H | 33.074 | 20,086 |
| SF10 TPC-DS | 3,176.673 | 75,611 |
| SF10 TPC-H | 394.097 | 30,228 |

These are shared-workstation observations, not isolated latency or price claims.
The workload is derived from TPC-DS and TPC-H and cannot be compared with
published benchmark results.

## Evidence

The [committed ledger](../../../../bench_results/shared_reader_default_20261217/README.md)
contains all 448 statement receipts, run summaries, input inventories, the
alternate proof and loopback output. Its `SHA256SUMS` file verifies the
artifacts. The full run and the targeted returns control remain separate.

## Identity

Pinned reader: `345f0db7b942d9243a17c36d2a2292e6349df359` (pgdatalake #624),
which contains the merged shared-default change from pgdatalake #401
(`7869f9bc98efb390962591ac176e14fcd1a0c9a5`). The previous qualification
pinned `370fd2c40157563cc0f35c7a2dc69e6d4d3ccf4e`, the pre-merge #401 head.
ProximaDB code: `834ada91e3ec71194e5ed099488953421f890559` on develop
`24d5369c4c6edf85e207f59bd66c94ca152594ff`. The executable was built before
the final test-only rename in `lib.rs`; that change is confined to a
`#[cfg(test)]` module, so the compiled sources are identical. The ProximaDB
base moved 419 commits since the previous qualification, including the
aggregate `FILTER` fix (#2729). None of the 224 statements contains a `FILTER`
clause, so this corpus gives that fix no coverage. These timings do not
isolate any single change.
Native executable SHA-256:
`40b46ebf67e5191ac5d70d56bca9be199bba2eedb547320112ae61e4e6676367`.

| Scale | Corpus | Assignment SHA-256 | Arrow manifest SHA-256 |
|---:|---|---|---|
| 1 | TPC-DS | `092637fef7fb6ea38242060e2dd2d263acbed01c9ef416e1ad4029c78163b0cd` | `73badca42707852a1970f3daa65c49ec9c07c5030f547a9d7387f9c0b999b5c8` |
| 1 | TPC-H | `fd18a4d8b860862f37467c62273fe3144ff6444dcd58ad85398fa3d9e75026b9` | `509c8755e07bb74695ac3f6b64381aee078606987bb9d3c5c4de240d24ccf3f4` |
| 10 | TPC-DS | `f7e03eefed3248003fc9be90a20ef9ab0befa9c0455300716c9029b0f0857ffb` | `82921a91795c1b7b04ef0062974fe76140f9b6936d70209a54e04fc20c3a1918` |
| 10 | TPC-H | `8414dadf351b3397b188475db1f673a32915075f3de9cf2e13f3ec33d30bbd6d` | `d71fe826e98dfec2dd5567c65f94a81445b671a2b33ae7adb6c04c18b59eb863` |

The assignment and manifest identities equal the earlier run's because the
prepared fixtures and references were reused. Only the executable changed.

## Reproduce

Follow the fixture and locked-build procedure in [README.md](README.md). Reuse
prepared fixtures and references, and give the new executable fresh output
directories. For SF10, bind independent answers to the fixture's snapshot IDs
before running the corpus. `derive_fee.py` opens its outputs exclusively, so
run it once per fixture and skip it when the answers are already bound.

```sh
# Bind independent answers before the corpus (once per fixture).
mkdir -p "$run/tpcds/independent"
"$py" derive_fee.py "$run/tpcds/sf10-bindings.json" \
    "$run/tpcds/independent/fee-sf10.csv"
"$py" derive_fee.py "$run/tpcds/sf10-bindings.json" \
    "$run/tpcds/independent/catalog-sf10.csv" --catalog
"$py" runner.py "$run/tpcds" "$run/tpcds/native-rebased-sf10" \
    "$binary" "$STOCK19" 10 "$run/tpcds/stock.jsonl" --timeout 1800
# The following is a separate post-run control, not a pre-run step.
"$py" alternate_returns.py "$run/tpcds" \
    "$run/tpcds/native-rebased-sf10-returns-helper" "$binary" "$STOCK19" \
    "$run/tpcds/alternate-rebased-sf10-returns-helper" \
    "$run/alternate-rebased-returns-helper.json" --timeout 1800
```

The runner writes one native completion receipt per statement and checks values,
ordering, types and labels. The targeted helper filters the same workload and
stock descriptions to the two timeout queries, then invokes the ordinary runner
and alternate verifier. It does not weaken the primary reference timeout status.
