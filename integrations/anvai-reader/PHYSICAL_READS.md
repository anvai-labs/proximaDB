# Who owns a published read?

**Decision for the native adapter.** AnvaiReader owns the published scan,
including delete application, pruning, range retention and cancellation.
The ProximaDB operator supplies the authorized run and forwards Arrow
batches. Keep portable IO in the embedded reader build. PostgreSQL,
embedded callers and ProximaDB must be able to use it without linking
one another. The current recorded cloud routes are direct S3 and REST
with S3 storage. The ProximaDB filesystem and Parquet reader now offer
conditional S3, Azure and GCS reads. Enrolling this transport in the
embedded reader and qualifying Azure and GCS through PGWire remain open.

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
    Y[Opt-in ProximaDB Parquet scan] --> F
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
  of data ranges per scan. The ProximaDB capability passes through
  counting and fault injection and bypasses path-only retention. A
  decorator without proven support, including encryption, refuses the
  request. Never unwrap it to get at the underlying store. For a future
  host-owned cache, disable reader range retention and require equal
  identity, probe, cancellation and eviction guarantees. Inventory has
  its own budget and always precedes query-specific pruning.

## ProximaDB conditional read contract

After checking access and resolving a trusted publication, supply the
authorized filesystem handle and a [PinnedObject](../../crates/storage/proximadb-storage-filesystem-types/src/pinned.rs)
to `FileSystemParquetReader::new_pinned`. The handle owns the account,
endpoint and credentials. The pin carries the object URI, published
length and an opaque quoted ETag or positive GCS generation. Construct
a new reader per authorized scan. A pin does not confer access.

* The pin fixes the size. An unrelated footer passed to `with_metadata`
  is ignored. The reader reuses a validated footer within the scan.
  Any failed conditional read invalidates the scan and its clones,
  including their cached footers. Restart with fresh authorization and
  a new reader. The host still owns revocation and cancellation.
* The factory's gap, maximum merged bytes, growth budget and concurrency
  limits apply to Parquet waves. Without a factory policy, use the
  instance plan and decode concurrency. Each merged response owns its
  buffer. The returned `Bytes` slices share it until the last reference
  drops. A small slice can keep a larger allocation alive. This claim
  covers slicing only. There is no additional disk cache or prefetch.
* [S3 and Azure](../../crates/storage/proximadb-object-store/src/conditional.rs)
  use the existing provider store, signing, retry policy and meter. The
  standard SDK connector follows redirects internally. Each client lazily
  opens one additional HTTP pool for guarded GETs with redirects, implicit
  HTTP retries and transparent decoding disabled. Unsupported custom
  proxy, trust and default-header settings fail closed. A retry must
  repeat the guarded range. A changed suffix is refused before dispatch.
  S3 accepts the exact bucket and key in the path or an unambiguous AWS
  virtual host. Use path-style addressing on custom S3 endpoints. The
  signed target cannot add a historical selector. The metered authority
  and transport interpret deferred SDK boolean settings identically.
  Reject keys the ordinary SDK path constructor rewrites, including
  tilde and non-ASCII keys, until raw-key semantics agree across verbs.
* [GCS](../../src/storage/persistence/filesystem/gcs_store.rs) reuses
  the JSON client and credential source. A metered media GET exposes the
  status, byte interval and generation together. The object name occupies
  one escaped path component. The server may ignore the precondition,
  so an absent, ambiguous or different generation fails the read.
* Provider accounting observes dispatched attempts, including denials.
  The filesystem counter sees successful physical ranges and bytes,
  including merged gaps. Counting logical slices again would double bill.
  Cache hits and authorization decisions remain the scan owner's concern.

## Embedded adapter requirements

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

## ProximaDB Parquet verification

The [loopback tests](../../src/storage/persistence/filesystem/parquet_async_reader/pinned_wire_tests.rs)
write a unique nested key in each disposable bucket. They obtain a fixture
identity at publication, compare every decoded Arrow value, then change
the first four bytes without changing object length. They check separate
stale single and batched reads, read the new bytes with a fresh pin,
delete the object and retry. The publication lookup is outside the scan.

| Local fixture | Rows matched | Object bytes | Old pin, single and batch | Fresh pin | After delete |
| --- | ---: | ---: | --- | --- | --- |
| Garage 1.1.0 | 10,000 | 228,463 | Both refused | `DIFF` | Refused |
| Azurite | 10,000 | 228,463 | Both refused | `DIFF` | Refused |
| fake-gcs-server | 10,000 | 228,463 | Both refused | `DIFF` | Refused |

Run the first two commands without cloud accounts. Local socket tests
require loopback access. For the third command, use disposable emulators
on `http://127.0.0.1:<port>` with the following settings.

| Fixture | Required environment and setup |
| --- | --- |
| Garage | `AWS_ENDPOINT`, `AWS_REGION`, temporary `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`, existing bucket in `PROXIMADB_S3_TEST_BUCKET` |
| Azurite | `AZURITE_BLOB_STORAGE_URL` without the account path, default emulator account, existing `proximadb-test` container |
| fake-gcs-server | `PROXIMADB_GCS_ENDPOINT`, anonymous mode, existing `proximadb-test` bucket |

```sh
cargo test --locked -p proximadb-storage-filesystem-types -p proximadb-object-store --all-targets
cargo test --locked --features cloud-full --lib storage::persistence::filesystem::
PROXIMADB_FS_READ_RANGES_COALESCE_GAP=64 \
PROXIMADB_FS_READ_RANGES_GROWTH_BYTES=4096 \
PROXIMADB_READ_RANGES_INFLIGHT=4 \
cargo test --locked --features cloud-full --lib '::pinned_wire_tests::' -- --ignored --nocapture --test-threads=1
```

These checks cover the ProximaDB filesystem and Parquet path. They
establish neither hosted service latency nor a new native SQL route.

## Acceptance before enabling another provider in AnvaiReader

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
