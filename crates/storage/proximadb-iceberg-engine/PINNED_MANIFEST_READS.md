# Planning a pinned Iceberg snapshot on S3

An external table bind has to check the snapshot even when execution can reuse
Parquet data. A table with one manifest per data file puts many small reads on
the critical path. This change overlaps independent reads during that bind.
Each successful plan needs the same logical inputs. Physical attempts can
include retries, and invalid plans can terminate partway through a group.

## Scope and failure behavior

1. The caller still approves the table root. Check the metadata and assigned
   snapshot, then fetch and decode the full manifest list. Static assignments
   also check the schema ID up front. Catalog binds can fail on a missing
   current schema after reading the manifests.
2. Before dispatching any child GET, resolve **all** manifest references with
   the pinned reader's canonical URI checks. Reject a delete manifest in a
   pinned v2 list. That admission error can now precede a failure opening an
   earlier child.
3. A direct `s3://` factory handle can overlap four GETs per pinned v2 or
   v3 plan when every manifest declares a size from one byte through
   32 KiB. A missing `manifest_length` fails Avro decoding. A nonpositive
   or larger size keeps the whole list serial. Warehouse paths with legacy
   relative references, injected stores, local files, Azure and GCS also
   stay serial.
4. Finish a group on the caller's task before starting Avro decoding.
   Enforce the small-read limit on the reported response length and
   on collected bytes. Require both lengths to match. Factory S3 whole
   reads reject an unsolicited HTTP 206 or a Content-Range header,
   even with metering disabled. A plain 200 with no such signal needs
   an independent length or digest to detect a valid, shorter object.
   The manifest list itself has no independent length in this path.
   Explicit range reads retain their usual semantics. A response exceeding the small
   budget fails the concurrent plan. At most 128 KiB of raw manifest
   bodies accumulate per production group. This excludes transport
   buffers, the manifest list and decoded structures.
   For both serial and concurrent pinned reads, check each positive
   [Iceberg manifest length](https://iceberg.apache.org/spec/#manifest-lists)
   against the collected body before decoding. This detects a truncated
   multi-block Avro response even when its first block parses successfully
   and its HTTP length agrees with the prefix. A nonpositive declaration
   gives no independent length check. The warehouse reader keeps its
   existing behavior. A length check cannot detect same-size replacements.
5. Resolve data and deletion-vector references, verify sequence inheritance,
   reject duplicates and check applicability before returning the plan.
   This adds no manifest cache, reusable grant or detached worker.
   The first GET error in input order ends the stream. A decode error also
   stops the next group. Up to three later GETs in the same
   group may already have completed. Record dispatched attempts under their original
   owner, including cancellation before headers. Provider billing for those
   attempts is unknown. See [ADR-100](../../../docs/12-design/adr/ADR-100-provider-request-meter-at-the-http-boundary.adoc).

This covers the pinned Iceberg adapter used while opening a cataloged
external table. AnvaiReader's independent REST/S3 catalog walk, its
authorization and range cache, and the SQL execution engine remain separate.
A faster bind cannot be counted as fewer reader requests.

## Selecting the initial width

On 2026-12-14 UTC the lab read 120 distinct Avro manifests from a single
SF100 Iceberg snapshot on Garage v1.1.0 through an SSH forward. Each group
contained 24 small objects (about 149 kB total). Rotate the order of the
five widths once per group. The optimized release example verifies the
same ordered bytes on every pass. It does not install a billing sink.
The physical-attempt and cancellation checks use separate local fixtures.

| Maximum outstanding GETs | Median ms per group | Total ms for 120 |
| ---: | ---: | ---: |
| 1 | 80.617 | 397.523 |
| 2 | 47.256 | 240.225 |
| 4 | 32.646 | 161.646 |
| 8 | 28.403 | 143.890 |
| 16 | 29.976 | 157.145 |

Four cut the median by 59.5%. Eight was fastest, saving another
4.2 ms per group while doubling possible simultaneous responses. Four
limits extra requests on failure and competing work across concurrent
binds. Revisit it with representative provider, manifest size and tenant
concurrency measurements. There are five group samples per width.
The connection, origin and filesystem can be warm. This diagnostic
measures object reads only, excluding SQL, decoding and data scans.

An earlier prototype collected response headers ahead of the decoder.
On loopback with ten 1.2 MB manifests, 200,000 entries and a 250 ms
request timeout, two idle bodies required range retries while earlier
manifests decoded. That raised the GET count from 12 to 14. Keeping that
list serial restored 12 attempts at both 250 ms and three seconds. The
small-file tests also block one response to check that a slow decoder
never holds another response open.

## Reproduce

Choose a dedicated, approved S3 metadata prefix and 120 distinct Avro
manifest basenames from a single immutable list, one per line in
`manifests.txt`. Check the size of each object in advance (at most 32 KiB).
The example reads whole objects before checking size. Supply only
read access to this prefix through the normal provider configuration.
Each invocation issues 600 object GETs before retries. It writes no objects.

```sh
cargo run --locked --release -p proximadb-object-store --example ordered_get -- "$METADATA_PREFIX" < manifests.txt
cargo test --locked -p proximadb-object-store -p proximadb-iceberg-engine --all-features --all-targets
PROXIMADB_METER_STRICT_UNSCOPED=1 cargo nextest run --locked -p proximadb-object-store --retries 0
```

For each width take the median of the five `elapsed_us` observations and
divide by 1,000. Compare the per-group byte counts before reporting a ratio.
