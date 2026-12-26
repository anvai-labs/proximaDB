# Parquet read windows over native PGWire

The reader can fetch a larger bounded range to satisfy later pulls.
An Arrow decode target controls how many rows a batch may contain. Vary
these independently. Bigger batches alone can leave the same object reads.

| Host value | Reader intent |
|---|---|
| omitted | Inherit the recorded reader default. The shared default is `budgeted`. The earlier `9d1a0129ed3` pin used `off`. |
| `off` | Explicitly keep ordinary windows even if the default changes. |
| `on` | Allow growth at open. |
| `auto` | Start conservatively and adapt to continued pulls. |
| `budgeted` | Adapt on continuation and divide the retained byte budget on wider projections. |
| `bulk` | Expect full consumption. Allow eligible first-file prefetch even if a client later stops. |

PostgreSQL fork and stock FDW share `lakehouse.read_window_growth`, which
defaults to `budgeted` at this revision. Set the same explicit value in both
hosts when comparing. The recorded Rust and embedded Python readers now inherit
the same policy as PostgreSQL. Equal policy names do not imply equal file plans, concurrency,
validation costs or continued-group coalescing. No session can change another
scan's preferences. The meter records requested policy and target rows.
It cannot prove which physical windows were eligible.

## Reproduce

Build the release host and publish both scales as in the
[Garage procedure](README.md#compare-cold-manifest-windows-on-garage).
Inside the live publication loop, after publishing each scale, run the
following on a dedicated node with fresh output directories.

```sh
"$py" "$qualification/garage_pg.py" "$run/tpcds" "$trial" \
    "$binary" "$STOCK19" "$trial/read-$sf" "$sf" \
    --scan-coverage --compare-read-windows
"$py" "$qualification/concurrent_proof.py" "$run/tpcds" "$trial" \
    "$binary" "$STOCK19" "$sf" "$trial/peers-$sf" --paired --budgeted
```

The serial comparison uses inventory and range caches, ordinary manifest
opens, shared admission and 8,192 target rows. Each layout gets one fresh
host per mode. The cold aggregate reads the ticket column for count, non-null
count, min, max and sum. Next come a warm sum and count, a selective range,
a self join, a denied bind and a restored membership filter. Compare the
answer to an independent snapshot scan. Require full native coverage, SQL
identity, journal conversions, equal metadata GET counts and equal logical
work across modes. Allow data requests to vary. A separate mismatched
validator control must fail before delivery. The paired test keeps the
1,024-row target and checks both overlapping owners, peer revocation and
continued access for the surviving principal.

Each line of `summary.jsonl` includes request counts and scan meters.
The opt-in serial diagnostic `process_bytes_at_finish` is cumulative across
a dedicated host. For each field, take the maximum across sibling scans and
subtract the preceding statement's maximum, starting at zero. Use
`byte_delta.whole + byte_delta.range + byte_delta.stream` for origin bytes.
Memory, disk and handle deliveries are separate. Never attribute process
totals to an individual scan, client or bill. Paired hosts exclude them.

## Local Garage results

One observation per statement and mode on a WSL development machine.
Cold means a fresh reader process. The object server and OS may be warm.
Other local builds can affect elapsed time. This checks one column in
`store_sales` at two manifest layouts. It cannot establish a service latency
or price, broad TPC-DS parity, or the best mode for early stops.

| SF | Manifests | Policy | Cold s | Metadata GETs | Data GETs | Total cold GETs | Cold origin bytes | Warm s | Warm GETs |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 13 | off | 4.611 | 15 | 207 | 222 | 1,101,383 | 0.152 | 28 |
| 1 | 13 | budgeted | 0.679 | 15 | 114 | 129 | 1,120,325 | 0.149 | 28 |
| 1 | 13 | bulk | 0.603 | 15 | 113 | 128 | 1,121,217 | 0.144 | 28 |
| 1 | 13 | auto | 0.699 | 15 | 114 | 129 | 1,120,325 | 0.156 | 28 |
| 1 | 13 | on | 0.646 | 15 | 112 | 127 | 1,120,325 | 0.174 | 28 |
| 1 | 1 | off | 4.641 | 3 | 207 | 210 | 1,033,583 | 0.197 | 16 |
| 1 | 1 | budgeted | 0.647 | 3 | 114 | 117 | 1,052,525 | 0.151 | 16 |
| 1 | 1 | bulk | 0.622 | 3 | 113 | 116 | 1,053,417 | 0.147 | 16 |
| 1 | 1 | auto | 0.682 | 3 | 114 | 117 | 1,052,525 | 0.172 | 16 |
| 1 | 1 | on | 0.621 | 3 | 112 | 115 | 1,052,525 | 0.193 | 16 |
| 10 | 123 | off | 48.072 | 125 | 2067 | 2192 | 10,889,604 | 1.404 | 248 |
| 10 | 123 | budgeted | 7.557 | 125 | 1098 | 1223 | 11,003,901 | 1.202 | 248 |
| 10 | 123 | bulk | 6.539 | 125 | 1097 | 1222 | 11,004,789 | 1.356 | 248 |
| 10 | 123 | auto | 6.537 | 125 | 1098 | 1223 | 11,003,901 | 1.422 | 248 |
| 10 | 123 | on | 6.753 | 125 | 1096 | 1221 | 11,003,901 | 1.420 | 248 |
| 10 | 1 | off | 47.005 | 3 | 2067 | 2070 | 10,200,181 | 0.999 | 126 |
| 10 | 1 | budgeted | 5.027 | 3 | 1098 | 1101 | 10,314,478 | 1.026 | 126 |
| 10 | 1 | bulk | 5.158 | 3 | 1097 | 1100 | 10,315,366 | 1.012 | 126 |
| 10 | 1 | auto | 5.369 | 3 | 1098 | 1101 | 10,314,478 | 1.087 | 126 |
| 10 | 1 | on | 5.594 | 3 | 1096 | 1099 | 10,314,478 | 1.048 | 126 |

Release executable SHA-256 was `cefe3173ef9fb184ff77f6c6cdd58fe1c96044608071f37d08b32e9f264d95eb`.
All 100 serial answers and 120 scan meters passed. Both paired trials passed.
At SF10 with 123 manifests, budgeted avoided 969 data GETs at a cost of
114,297 additional origin bytes. Packing into one manifest removed 122
metadata GETs independently. The auto and budgeted arms read identical
byte counts on this projection. Compare wider projections and partial
consumption before inferring an advantage of one over the other.

### Evidence identity for the historical table

The timed table above was produced from source
`b460e926034808055aff2f7282c7b45d3f084547` (reachable only from the
local `bench/reader-get-ladder` branch) with release executable SHA-256
`cefe3173ef9fb184ff77f6c6cdd58fe1c96044608071f37d08b32e9f264d95eb`.
The later review fixes in merged revision `9d058a215932a22c7d853b6eb170d2e1303d64c5`
changed environment-gate coverage and tests; they did not rerun this table.
The publication tickets and fixture digests of that run were not committed,
so the per-scale counts in that table cannot be re-derived from this
repository. Treat them as the recorded observation of that run.

The current shared-default pin is a later revision. Its qualification uses
new output directories and does not reuse these timings as its own evidence.
