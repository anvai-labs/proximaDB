# Do publication validators add object requests?

The comparison covers the same ticket projection and cache settings
as the [immutable-key trial](../README.md). The new release supplies
the publication's strong ETag with the first range, even with no cache.
All 80 native answers, SQL hashes and per-statement GET counts agreed
with the previous run. A count includes metadata and data. The
comparison holds within this Garage fixture.

## Results

Each row crosses two inventory settings with two range settings.
The first full scan has cold ranges. The remaining request columns
show the next full scan and selective statements with ranges retained.
Both inventory settings produced identical GET counts. Admission time
reports the median over five warm scan opens with range retention,
first without inventory reuse and then with reuse.

| Scale | Child manifests | First GETs | Next GETs | BETWEEN GETs | Join GETs | Admission off / on (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 13 | 139 | 28 | 16 | 32 | 23.769 / 16.171 |
| 1 | 1 | 127 | 16 | 4 | 8 | 8.464 / 8.592 |
| 10 | 123 | 1,343 | 248 | 126 | 252 | 175.736 / 66.495 |
| 10 | 1 | 1,221 | 126 | 4 | 8 | 11.802 / 9.709 |

The two scales each have eight hosts, 40 measured statements and 48
independently metered scans, including both sides of each join.
Every answer matched an independent PyIceberg calculation. The host
rechecked grants and metadata on every open. Each host rejected one
revoked query with SQLSTATE `42501` and no new meter or completion.
These denials are harness assertions, separate from the measured rows.

Before each scale a fresh host with no caches received incorrect tags
for the packed publication. It read the table pointer, the list and
one manifest. It then recorded one failed range (4xx) and no successful
data reads. The client got no rows, and the host emitted no completion.
The meter aggregates 4xx responses. The separate loopback controls
check the exact 412 and a provider that incorrectly returns 206.

## Evidence

* [SF1 identity](sf1/identity.json), [successful statements](sf1/summary.jsonl)
  and [negative control](sf1/mismatch.json) cover 13 data files.
* [SF10 identity](sf10/identity.json), [successful statements](sf10/summary.jsonl)
  and [negative control](sf10/mismatch.json) cover 123 data files.
* ProximaDB source `6e2f94ec465d71f72633dcb2b80aaffa9b92f558` and
  embedded reader `9151b93f2abd4443ddfb1eea42927470de5620e8`.
  Both scales used release SHA-256
  `f70f7a731d49291c6d93517685911a6f383b3bef999cac5f407ea7191902db9c`.
* [Reproduce the experiment](../../../../integrations/anvai-reader/qualification/native-sql/README.md#garage-qualification).
  Fresh publications change UUIDs, checksums and endpoints. Private
  enrollment inputs, tags and credentials stay local. The fixture uses
  trusted loopback data, single-part PUTs and a local metadata resolver.
  Timings are observations on a shared machine. No cloud price, hosted
  latency or full-workload speedup follows from this experiment.
