# Who owns a published read?

**Decision for the native adapter.** AnvaiReader owns the published scan,
including delete application, pruning, range retention and cancellation.
The ProximaDB operator supplies the authorized run and forwards Arrow
batches. Keep portable IO in the embedded reader build. PostgreSQL,
embedded callers and ProximaDB must be able to use it without linking
one another. The current recorded cloud routes are direct S3 and REST
with S3 storage. Azure and GCS below are proposed integration targets.

## Reuse boundaries

```mermaid
flowchart TD
    P[PGWire or embedded plan] --> A[Live authorization and snapshot binding]
    A --> R[AnvaiReader inventory, deletes and pruning]
    R --> C[One range owner and admission budget]
    C --> D{Enrolled transport}
    D --> S[Reader signed S3 transport]
    D --> L[Reader local directory]
    D -. proposed host adapter .-> F[ProximaDB FileSystem conditional reads]
    F --> B[Existing cloud clients]
    X[Ordinary ProximaDB Parquet and PAX reads] --> H[Existing filesystem and its cache policy]
    H --> B
    H --> M[Local files, disk cache or mapping]
```

* Keep the existing [filesystem port](../../crates/storage/proximadb-storage-filesystem-types/src/lib.rs)
  for local, PAX and [Parquet](../../src/storage/persistence/filesystem/parquet_async_reader.rs)
  reads. It already plans grouped ranges and bounds concurrency.
  [LocalFileSystem](../../src/storage/persistence/filesystem/local.rs)
  supports mappings. [CachingFileSystem](../../src/storage/persistence/filesystem/caching_filesystem.rs)
  delegates mappings and can serve ranges from a disk entry keyed by path.
  Those paths remain useful for suitably immutable data.
* A recorded S3 scan with publication validators pins the table,
  schema, snapshot, manifest list,
  storage route, authorization domain and expected object identity.
  The current `read_range` returns bytes without the provider response
  evidence. Its default can fetch the entire object and slice it. A
  path-only cache hit or a HEAD followed by an unconditional GET cannot
  establish the identity of the bytes consumed. Keep these operations
  out of the mutable-key path.
* Give one layer ownership of decoded inventory and one layer ownership
  of data ranges per scan. For a reader-owned range cache, the proposed
  filesystem capability passes through the existing grant, metering,
  encryption and fault-injection decorators while bypassing path-only
  retention. No second SSD spool, prefetcher or byte cache. For a future
  host-owned cache, disable reader range retention and require equal
  identity, probe, cancellation and eviction guarantees. Inventory has
  its own budget and always precedes query-specific pruning.

## A narrow optional capability

Define a conditional range contract at the embedded reader boundary.
Implement it on the ProximaDB side with an adapter over the enrolled
filesystem handle. Avoid a dependency from the shared reader back to
ProximaDB. A provider can decline the capability. Regular reads keep
their existing semantics. A mutable publication requiring a condition
must stop if the provider cannot meet it.

1. Bind a private object handle after authorization. Include provider,
   endpoint or account, bucket or container, canonical key, expected
   length and a typed condition from the trusted publication. Distinguish
   reading the current representation conditionally from selecting a
   historical version. Never silently switch between the two.
2. Plan half-open byte intervals once. Reject overflow and out-of-bounds
   intervals before IO. Coalesce only within one handle, generation,
   principal and cancellation scope. Charge physical attempts, retries,
   extra bytes and failures at the transport. Account logical reads and
   cache hits separately. An empty interval consumes no provider request.
3. Require matching response identity, requested span, total length and
   body length from the same response. Fail on ambiguity, a full response
   to a partial request, denial, precondition failure or truncation.
   Retry only eligible transport errors within the original condition,
   deadline and budget. Invalidate the affected generation on mismatch.
4. Return an owned buffer or a shared slice such as `Bytes`. Retain the
   parent and its reservation until the last slice is released. Use
   existing local mappings only for immutable, lifetime-stable files.
   Fall back to bounded positional reads for mutable or unmappable files.
   Do not count decoding, decompression or conversion as zero-copy.
5. Keep credential refresh, policy changes, grant checks and snapshot
   invalidation above storage. On a warm read, recheck access before
   lookup and validate the candidate with the provider when required.
   Denial cannot leak cached bytes or invalidate another domain's data.

| Provider | Current object condition | Explicit historical selector | Special check |
| --- | --- | --- | --- |
| [S3](https://docs.aws.amazon.com/AmazonS3/latest/API/API_GetObject.html) | Strong ETag with `If-Match` | `versionId` where supported | Treat ETag as opaque. Check 206, exact span and returned tag. |
| [Azure Blob](https://learn.microsoft.com/en-us/rest/api/storageservices/get-blob) | [`If-Match`](https://learn.microsoft.com/en-us/rest/api/storageservices/specifying-conditional-headers-for-blob-service-operations) with the blob ETag | `versionid` where supported | Preserve the Azure token syntax. Do not apply S3 tag parsing. |
| [GCS](https://cloud.google.com/storage/docs/json_api/v1/objects/get) | Positive `ifGenerationMatch` | `generation` | Match object generation, never metageneration alone. Reject [transcoded full responses](https://cloud.google.com/storage/docs/transcoding). |

## Conditional range experiment on loopback

On December 14, 2026, the [pinned emulator images](../../scripts/run_cloud_emulator_tests.sh)
were started separately on disposable loopback endpoints. The Azure
Blob SDK was 12.25.1. The GCS test used the JSON API directly.
Create a new eight-byte object containing `abcdefgh`, save the PUT
validator and request bytes 2 through 4 inclusive. Replace its contents
with `ABCDEFGH` at the same key. Repeat using the old validator, then
the new one. No client cache or preliminary HEAD was involved.

| Provider and condition | Original | After replacement with old condition | With new condition |
| --- | --- | --- | --- |
| Azurite, blob ETag `If-Match` | 206, `cde`, matching tag | 412, no payload delivered | 206, `CDE`, matching tag |
| fake-gcs-server, `ifGenerationMatch` | 206, `cde`, matching generation | 206, `CDE`, **different generation** | 206, `CDE`, matching generation |

On a fresh GCS fixture, both `/storage/v1/b/{bucket}/o/part` and
`/download/storage/v1/b/{bucket}/o/part` with `alt=media` returned
the replacement for the stale precondition. The returned
`x-goog-generation` named the replacement and the span still matched
`bytes 2-4/8`. Selecting the old `generation` explicitly returned 404.
Reject a mismatched or absent generation before exposing or retaining
any bytes. This emulator cannot qualify server-side enforcement of the
GCS precondition. These observations do not test the hosted services
or establish Azure or GCS support in the native reader.

## Acceptance before enabling another provider

Run one contract suite across cold, hot, disk, eviction, restart and
disabled-cache cases. Include equal-length replacement, missing and
duplicate URIs, reordered manifests, ignored conditions, truncated
responses, concurrent revocation and recovery, changed snapshot and
cross-principal isolation. Run deterministic protocol fixtures first,
then Garage, Azurite and fake-gcs-server where supported. Record unsupported
emulator behavior separately. Require signed live-provider evidence
before claiming production support. Measure actual GETs, bytes, peak
retained memory, disk writes, allocations and cancellation latency. Keep
the tested S3 path available until an adapter matches its evidence.
