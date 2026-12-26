# What avoided requests in the native PGWire trial?

The [publication validator follow-up](validators/README.md) repeats the
matrix with the isolated reader build, including cold conditional reads
and deliberately wrong validators. The results below use the earlier
immutable-key contract.

On the SF10 ticket projection, the second full scan used **126 GETs**
with packed manifests and warm data ranges, down from **1,343** with a
fragmented publication and no range reuse. Changing only the inventory
owner saved **zero GETs**. It changed how much metadata needed decoding
and how long admission took. Each child still had to be validated.

## Measured work

A fresh host ran each configuration on loopback Garage. The two layouts
share the same Parquet files and differ in how they group files into
child manifests. The two inventory settings give identical request counts
within each row. Each cell counts signed successful GETs in one statement.

| Scale | Child manifests | Range cache | Cold total | Warm metadata | Warm data | Warm total | BETWEEN total | Self-join total | Restored IN total |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 13 | off | 139 | 15 | 124 | 139 | 19 | 38 | 19 |
| 1 | 13 | on | 139 | 15 | 13 | 28 | 16 | 32 | 16 |
| 1 | 1 | off | 127 | 3 | 124 | 127 | 7 | 14 | 7 |
| 1 | 1 | on | 127 | 3 | 13 | 16 | 4 | 8 | 4 |
| 10 | 123 | off | 1,343 | 125 | 1,218 | 1,343 | 129 | 258 | 129 |
| 10 | 123 | on | 1,343 | 125 | 123 | 248 | 126 | 252 | 126 |
| 10 | 1 | off | 1,221 | 3 | 1,218 | 1,221 | 7 | 14 | 7 |
| 10 | 1 | on | 1,221 | 3 | 123 | 126 | 4 | 8 | 4 |

After the first full scan the range cache validated each selected file
once. Under the packed layout a warm selective scan needed one metadata
pointer, one list, one child and one data file. It delivered 65,536 rows
from a single group before the residual. The self-join opened both inputs
independently. Each side checked its grant, resolved the snapshot and
validated its own contributors.

With range caching on, the median admission times below cover the five
subsequent scan opens in each arm, including the two join inputs. The
cold scan is excluded. The readers validated up to four manifests in
parallel on inventory hits. The effect includes concurrency, validation,
network and decoding. Each warm statement timing is one observation.

| Scale | Children | Median open off / on (ms) | Warm statement off / on (s) |
| ---: | ---: | ---: | ---: |
| 1 | 13 | 30.601 / 18.347 | 0.411 / 0.398 |
| 1 | 1 | 10.749 / 9.935 | 0.401 / 0.377 |
| 10 | 123 | 186.652 / 71.710 | 3.454 / 3.655 |
| 10 | 1 | 12.127 / 10.737 | 3.206 / 3.147 |

Here off / on refers only to the decoded inventory. Shorter admission did
not reliably predict a faster full query. Compilations and other workload
checks ran concurrently. This small study supports testing publication
packing and bounded range reuse first. It does not identify a universal
packing width, establish a production SLA or measure cloud prices.
Use the [reader experiment](https://github.com/anvai-labs/pgdatalake/blob/06df1ddb89b076b3aae2f19b67e26b927db82207/specs/lakehouse/modules/fixtures/published-inventory-20261214/README.md)
for intermediate widths and transferred body bytes.

## Evidence and boundaries

* ProximaDB source `a3b4659182a2c6daf5cbc1dbb7824592baf268a1` with AnvaiReader
  `06df1ddb89b076b3aae2f19b67e26b927db82207`. Both scales used release
  SHA-256 `dc3d063102035a6211c9b6924e407934af127fccec77ed91462fe091701754cd`.
* [SF1 identity](sf1/identity.json) and [receipts](sf1/summary.jsonl)
  cover 2,880,404 rows. [SF10 identity](sf10/identity.json) and
  [receipts](sf10/summary.jsonl) cover 28,800,991 rows. Each scale has
  40 native answers across eight arms, 48 independent scan meters and
  eight deliberate denials. All returned aggregates matched independent
  PyIceberg calculations. No failed provider attempt was recorded.
* The [driver](../../../integrations/anvai-reader/qualification/native-sql/garage_pg.py)
  checks SQLSTATE `42501` and unchanged meter and receipt files before
  issuing each restored query. Denials are assertions in the harness.
  They are excluded from the completed-statement logs. The per-scan
  meter observes HTTP operations at the provider boundary. Internal
  client retries, catalog network latency and billing are outside it.
* [Reproduce the trial](../../../integrations/anvai-reader/qualification/native-sql/README.md#garage-qualification).
  This uses one published column, a local resolver, an in-memory range
  owner and a direct test grant. No delete files are present. The
  [two-origin fixture](../../../integrations/anvai-reader/tests/cache_identity.py)
  separately covers deletes, replacement, conditional failures, revocation,
  stale schema, cache pressure and spill. The complete SQL workloads use
  local Iceberg files. Their timings must remain separate.
