# ProximaDB native Iceberg scan with the embedded Anvai reader

This optional Rust package attaches one already authorized, committed
Iceberg run to ProximaDB's native `ExecutionOperator` and `Pipeline`. It
pins pgdatalake-core at 45bcee8cf28f1e1f27f36b20a9d357da0f999fff
(`origin/lakehouse-dev`, #925). It builds
as a separate workspace so ordinary ProximaDB and server builds do not
download the PostgreSQL source tree.

Build this workspace and the PGWire qualification workspace separately.
Both consume the embedded reader with `default-features = false`.
Keep PostgreSQL host integration, publication and mutation APIs out of
these builds. Check the resolved feature set in each workspace with
`cargo tree --locked -p pgdatalake-core --depth 0 --format '{p} | {f}'`.
The fixture also checks the resolved adapter graph. A second dependency
can enable host features through Cargo feature unification.

Use this path for a published Iceberg snapshot. The embedded reader owns
field-ID projection, position and equality deletes, the live grant checks,
retained-buffer accounting and its existing range cache. A PostgreSQL
managed cut can include unpublished rows. This adapter has no PostgreSQL
snapshot or delta reader. Keep that request in the managed PostgreSQL host.
SQL dispatch, PAX and the existing ProximaDB object-store scan remain
unchanged. No deployment setting redirects existing queries to this package.

## Count visible rows

Use `AnvaiReaderScan::count_rows(open)` only for a direct unfiltered
`COUNT(*)` with an enrolled empty field list. The same opener, grant,
cache and validator rules apply. The first demand drains the Reader
under one retained slot and zero retained Arrow payload bytes. This is
a retention limit, not a bound on decoding or delete state. Keep the
Reader wrapper through each checked addition, including for duplicate
rows and rows with NULLs. Only a successful close after authorized EOF
yields one non-null Int64 field named `count` (zero for an empty input).
The host owns this scalar. Pull once more for completion evidence.
Discard the result on abandonment or failure.

A filter offer, even an unsupported hint, fails before opening a count
source. For predicates or `COUNT(column)`, request all required fields
through `new`, evaluate the exact residual and aggregate in the host.
This constructor leaves SQL planning and routing unchanged.

## Bind an input

1. At the trusted host, validate and recover the run request and committed
   record, pinned identity, effective principal and access generation.
   Prevalidate the expected Arrow schema, including names, nullability,
   order, types and field-ID metadata. The adapter supplies this
   schema when it opens a directory, REST or direct S3 scan. The reader
   checks the projection even when deletes or pruning leave no rows.
   The adapter also checks each batch before delivery.
   Supply an engine-owned work permit and restrict simultaneous scans.
2. Construct `AnvaiReaderScan::new(schema, outstanding_batches, retained_bytes,
   move |host| ...)`. Move the permit and enrolled values into the callback.
   Use `host.local` for a Linux immutable directory, `host.catalog` with a
   metered PublishedTable and scoped REST/S3 credentials, or `host.s3`
   with an enrolled `S3RunBinding` and a fresh metadata resolver.
   Give the S3 table a host-owned catalog identity and a separate meter
   per attempt. Use the admission callback to snapshot counters before
   the first pull. Admission can include delete reads. The reader checks
   authorization before and after every pull. Supply a real current-grant
   callback. Governed access requiring a row policy or mask must use a
   separately qualified route. The fixture callbacks only model direct grants.
3. Put the scan first in `proximadb_execution_contracts::Pipeline::new`.
   Pass an empty input stream. A blocking reader worker starts on the first
   demand, waits for each subsequent pull and never prefetches an output
   batch. Dropping the stream signals cooperative cancellation. The worker
   can remain alive until an in-flight operation observes cancellation. The
   producer's buffer reservations follow Arrow array clones. Release batches
   before pulling again with a one-slot limit.
4. Treat errors and cancellations as failed attempts. Discard uncommitted
   results even if earlier batches were valid. Commit results only after
   successful EOF and host-level arbitration. Create a fresh operator with
   a new authorization check for every retry. Each callback may open once,
   even when that attempt fails. A second open is rejected before checking
   grants or acquiring a provider. Schema mismatches and disconnected
   consumers return errors to the host. The projected source declines
   zero-column batches because their Arrow clones cannot carry the retention
   charge. Use the dedicated count source for an unfiltered row count.

The runnable examples cover a [Linux directory](tests/published.rs),
a [metered catalog](tests/garage.rs) and the
[PGWire native SQL qualification host](qualification/native-sql/README.md).
The adapter exposes the exact reader
dependency as `proximadb_anvai_reader::reader`.

## Sharing Reader capacity and observing completion

The embedding scheduler can attach one process-local owner to independent
directory, REST and direct S3 sources. Keep the engine work permit and
per-scan retention limits. Pick budgets from the workload and leave space
for decoding, host copies, validator maps, caches and operator spill.

```rust,ignore
use proximadb_anvai_reader::reader::published_reader::ReaderAdmission;

let owner = ReaderAdmission::new(4, 32, 256 << 20); // streams, batches, bytes
let scan = scan.with_reader_admission(&owner);
let completion = scan.completion(); // retain this handle before moving the scan
// After the source reports successful EOF, inspect completion.get().
```

The Reader checks the current grant and required evidence before taking
a slot, then opens the directory or catalog. Saturation fails the attempt
immediately. A parked cursor holds its slot until EOF, failure or worker
shutdown following cancellation. A retained Arrow slice can keep its
entire batch charged after close. Capacity ownership conveys no permission
to share cached data. Omitting the owner preserves per-scan limits.

`ScanCompletion::get()` is empty until the consumer receives successful
source EOF. The worker must finish the authorized read and the host opener
must return success first. Early drop, refusal and failed host finalization
leave it empty. A completed empty scan has evidence. Repeated inspection
returns the same counters without touching storage or holding a permit.
The worker drops its own batch reference before waking the receiver.
On schema rejection or cancellation before handoff, the worker releases
the unreturned batch and closes the Reader stream before waking the
consumer with the error. Previously delivered
slices keep their independent charges. Create a new source and handle
for every retry.

See [coverage interpretation](PRUNING.md#completed-source-coverage).
A completed source alone cannot certify the entire query, delivery to a
client or billable IO.

## Bound scan predicates

See the [evidence and fallback design](PRUNING.md) for operator coverage,
qualification results and experimental strategies.

For an authorized physical scan with an exact filter, the host can call
`scan.with_scan_filter(predicate)` before installing the source. Use the
bound expression for that input in its transport order and retain exactly
that expression in the native plan. Only use a restriction valid at this
scan, before any limit, join or aggregate. The adapter has no authority
to move filters through those operators. It performs no SQL parsing.

The adapter admits a conjunction of at most 64 signed integer column
conditions against non-null literals of the same width. It handles ordered
comparisons and equality in either direction, inclusive BETWEEN, and
positive IN with 1 to 64 terms. It validates
ordinal, name, type, nullability and positive Iceberg field ID. Unsupported
expressions, including mixed types and OR, keep all coverage. Verify the
ordered projection during admission and again against the
pinned transport schema before opening any data task.
The reader can then skip impossible files and row groups on both catalog
and local runs. A packed optional Bloom probe can further narrow eligible
equality and IN scans. Delete membership, grant checks and the exact residual
stay mandatory even for zero matches. Treat any execution refusal as a
failed attempt on this route.

## Reproduce

Run inside this directory. The Linux fixture uses the pgdatalake checkout
resolved by Cargo and Python with pyarrow and avro. The native reader CI
workflow runs the controls and Linux fixture for adapter and contract changes. The catalog drill additionally needs
boto3, pyiceberg and the local SF1 Garage fixture. Supply its approved
test credentials through the parent process. Never put credentials into
the input record or the fixture JSON.

```bash
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --lib --test controls --test published
python3 tests/fixture.py
python3 tests/garage.py "$SNAPSHOT_INVENTORY" "$GARAGE_LOOPBACK_PORT" ss_quantity
python3 tests/garage.py "$SNAPSHOT_INVENTORY" "$GARAGE_LOOPBACK_PORT" ss_ticket_number
```

The scripts run the environment-dependent Rust tests explicitly. The
local fixture compares projected rows to the producer vector over two
schema generations and deletes, checks revocation and retained allocations,
and exercises error handling after the final batch. The Garage drill serves
one metadata pointer from a loopback catalog stub, compares row count and
column sum with independent PyIceberg reads at the same snapshot, and
requires zero S3 calls on denial. This qualifies the native input path.
Full SQL lowering, service resource arbitration, commercial metering and
cross-request disk reuse require separate qualification.

### Paired Garage example

In each arm, use the same projection, pin and strict greater-than residual.
The comparator first reads all groups. The second arm supplies the same
restriction to the reader. The signed S3 meter counts attempts, including
metadata, separately from the loopback catalog. Each arm gets a new source
and meter. A separate full scan verifies the original population. The
negative grant control must issue zero S3 requests.

SF1 store_sales snapshot `675993968650022677` contained 2,880,404 rows
in 11 data files. Both arms matched PyIceberg for count and sum.

| Predicate | Matching rows | Sum | Whole GETs each | Range GETs before | Range GETs after |
| --- | ---: | ---: | ---: | ---: | ---: |
| ss_quantity > 90 | 275,801 | 26,337,516 | 11 | 46 | 46 |
| ss_ticket_number > 216000 | 287,862 | 65,636,295,658 | 11 | 68 | 14 |

Every file spanned quantities 1 through 100. Only two files could contain
the requested ticket numbers. The ticket drill expects this clustering.
Do not use its reduction assertion on arbitrarily rewritten SF1 data.
The paired comparison measures requests. It does not establish an elapsed
time, cost or hosted S3 performance guarantee.

See [physical read ownership](PHYSICAL_READS.md) for the existing local,
mapped and cached filesystem paths, the conditional range contract and
the proposed Azure Blob and GCS adapters.

## Answers that changed with pin #624

The step from #544 to #624 changes what a scan returns for two kinds of
tables. Read in the reader's source on 2026-12-25; no test here has such a
table yet ([TD-LAKEIO-6](../../docs/10-quality/td/TD-LAKEIO-6-reader-pin-624-untested-answers-and-hints.adoc)).

- **Position deletes in a format v2 table partitioned by a date, by
  `day()` or by a timestamp in microseconds.** A delete filed under another
  day or moment than its data file no longer removes rows. The rows it used
  to remove appear in scans and in `count_rows`. Integer and string
  partitions already worked this way. (#604, #611)
- **A partition value of type UUID or duration.** The reader refuses such a
  manifest entry. Before, it could read the fields after it wrongly, the row
  count included. A scan that answered can now stop with an error. (#619)

## Repeat a Reader pin change

Use the accepted adapter and the candidate on the same generated files.
Run from the candidate adapter directory with Python 3.12+, PyArrow,
avro-python3 and jsonschema. Supply a clean public checkout at the
candidate SHA and the previous ProximaDB checkout's adapter directory.

```sh
python3 tests/fixture.py "$PGDATALAKE"     --rollback-adapter "$PREVIOUS/integrations/anvai-reader"
```

The control persists the zero-column and projected assignments separately
with the public SQLite example. It discards the initial acknowledgements
and reopens the records without a resolver. Each attempt runs the actual
locked adapter tests in a new process with fresh grant checks. A revoked
or cancelled count must expose no partial result or completion. A retry
and the previous build must both match the same count and projected bag.
Changed request bytes and damaged records must fail before dispatch.

The local #473 → #475 → #473 run passed these checks with the previous
adapter at ProximaDB `c461ab5e871`. This exercises local assignment recovery
and reader rollback. Distributed retry arbitration, partial-count exchange
and changes to SQL routing need independent evidence.

## Same-file failure controls

From this adapter directory run `python3 tests/terminal.py /path/to/kit`
with PyArrow 20 and avro-python3 1.10.2. Use the verified
[Reader kit at pgdatalake #354](https://github.com/anvai-labs/pgdatalake/blob/c18d1caf7c5c841c12da4e5c947c106f58fb0bc7/specs/lakehouse/modules/reader-conformance.md)
or its source checkout. The local-reader job checks out just four fixture
inputs at that revision. Cargo builds the adapter with its own locked
Reader. The v1 vector is identical at both revisions.

The native Pipeline consumes a single two-group file through a loopback
S3 origin. The first batch contains exactly scores 0 through 1023. On
the next demand the harness either supplies a damaged page or cancels
while the second GET is held. The worker must report a decode error or
interruption respectively. In both cases the caller receives one redacted
error with no completion and all stream, batch and byte credits returned.
The cancellation must finish before the origin releases the request.

A repeated poll of the fused Pipeline must return no item, start no grant
check or storage request and leave completion absent. The underlying Rust
cursor has a separate sticky error contract, checked in pgdatalake.
Only a fresh process and operator on the intact input may deliver both
batches and record completion after EOF. This control covers a fresh open
of the same assignment. It cannot establish durable winner recovery,
provider abort latency or safe replay of an already published result.

## Recovering a recorded S3 validator sidecar

A blocking host can enforce [sidecar v1](https://github.com/anvai-labs/pgdatalake/blob/45bcee8cf28f1e1f27f36b20a9d357da0f999fff/specs/lakehouse/23-reader-reuse.md#recovering-recorded-s3-evidence--2026-12-14)
on either REST or identified direct S3. On publication, persist the
encoded bytes before committing their SHA-256 with the winning run and
alias, principal, route, generation and policy in the trusted run store.
Commit once. Never recover a digest from the untrusted sidecar location.

```rust
let scan = scan.require_data_validators(enrolled_limits)?
    .recover_data_validators(winner.digest, sidecar_file)?;
```

Reopen the exact source on every attempt. Supply a finite blocking reader
with host-managed timeouts, on a blocking thread before submitting the
scan. The adapter reads at most the Reader's wire ceiling plus one byte
and requires EOF. Budget the input buffer and decoded map separately.
An absent policy, repeated proof, read error, oversized input or mismatch
terminates construction before an operator is available. A host may still
use an already authenticated typed map. Neither path changes data access,
the live grant, inventory checks or conditional reads. A missing file or
pin must terminate a required run. Never rebuild the scan in optional
mode. A restored assignment must independently pass the host's freshness
and enrollment checks, even when the byte digest matches.

### Local recovery controls

Run `python3 tests/fixture.py --catalog-cache` from this adapter with
the locked dependencies. In both pinned tiers a publisher process
writes the sidecar. The fixture host saves the digest with the winning
test assignment before a separate native pipeline process reads it.
For the primary source's required reads and replacements the worker
receives only the reference and sidecar, with no inline fallback map.
The other controls include the typed API and the immutable policy.

On Linux on 2026-12-14 the unimplemented builder first failed to compile
with E0599. The completed REST and direct S3 runs each refused nine
attempts before provider I/O. Conditional reads refused same-length
replacement under cold, retained and absent owners. The directory
fixture also rejects duplicate proofs, a missing policy, a wrong digest
and a valid prefix followed by an I/O failure. Four independent mutations
failed the fixture when removing the acquisition cap, ignoring the
late error, substituting a zero digest or inventing a missing policy.

This exercises fresh native processes and a private synthetic host.
The tests do not qualify a deployed winner store, provider or failover
procedure. The native SQL fixture continues to use its typed publication.

## Binding an S3 publication to the original files

Select the policy from the trusted enrollment on **every attempt**,
including after a restart. For mutable S3 data, call
`scan.require_data_validators(limits)?` even if evidence recovery failed.
Supply recovered evidence separately with `scan.with_data_validators(proof)?`.
Each setting is single-use and either order works. Neither setting belongs
to a cache owner. Only an enrollment that enforces immutable keys can
omit the requirement. Never infer that policy from an absent map.

Use the reader's
[`S3DataValidators` contract](https://github.com/anvai-labs/pgdatalake/blob/45bcee8cf28f1e1f27f36b20a9d357da0f999fff/specs/lakehouse/23-reader-reuse.md#recorded-s3-data-validators).
The host authenticates the proof independently at publication, budgets
its file map and keeps it across restarts. Never reconstruct it from a
fresh HEAD or the cache. Bound acquisition and decoding before building
the map. The reader checks the live grant, required evidence, file count
and owned string capacity before consulting inventory or fetching metadata.
An absent map, a zero-entry map and an over-budget map are distinct.
The per-attempt limits exclude map nodes and allocator overhead. Hosts
must budget concurrent admissions separately.

Both REST and identified direct S3 opens pass the owned map into the
reader before pruning. The reader verifies the enrollment, generation,
storage endpoint, region, table UUID, snapshot, schema, list digest and
complete set of data URIs. It binds each read to the expected strong
validator even with no range owner. A failed condition ends the attempt.
There is no retry with a weaker read. Never expose the map via SQL or
share a cache owner across principals. Rotate the binding generation on
route or grant changes. The S3 provider must honor conditional reads and
assign distinct strong validators to distinct representations. Metadata,
manifests and deletes still require immutable sources. Local directories
reject S3 proof. Require one distinct URI per live file task at publication.
The [Garage qualification](qualification/native-sql/README.md#garage-qualification)
uses unique, create-only object keys and the ETags returned by Garage.
The [earlier measurements](../../bench_results/native_sql_20261214/garage/README.md)
used the immutable-key contract without publication tags.

## Optional published inventory and range reuse

Use separate budgets per authorization domain. Start with Anvai Lake I/O
`reader::InventoryPolicy::default()` and apply `with_overrides` from caller
through server and session. Apply mandatory limits with `constrained_by`
last. Omission inherits. The default ten seconds begins when the reader
starts the inventory attempt. Zero lifetime or capacity bypasses reuse.

Create one `reader::InventoryCache::from_policy` per authorization domain
and effective policy. Reuse it with `scan.with_inventory_cache(&inventory)`
for REST or direct S3. Passing a disabled owner clears a previous selection.
The byte-only `reader::InventoryCache::new(bytes)` retains the earlier
behavior without a time limit. `with_catalog_cache` still selects validated
Parquet ranges.

The inventory
holds unfiltered file tasks and ordered manifest paths alongside their
proofs. The embedded reader charges the paths against the inventory
budget. If a publication no longer fits, the scan can still run uncached.
On a verified hit, the reader skips decoding the same list again.
ProximaDB does not maintain a second path index. The inventory cannot
supply answers, grants or storage credentials. Bind it before the first
pull. A hit still needs a current
pointer, list, validated child manifests, the expected schema and a fresh
grant. The reader reapplies predicates and loads deletes for each scan.
A smaller manifest count reduces validation requests. Reusing decoded
tasks can reduce metadata payload at the same request count.
The [cold window comparison](qualification/native-sql/README.md#compare-cold-manifest-windows-on-garage)
uses a separate opt-in host setting for whole child reads on an
inventory miss. Configure the window before cloning the inventory so
all its scans share one budget. Normal cold reads remain serial.

The [Garage SQL drill](qualification/native-sql/README.md#garage-qualification)
varies packing and reuse separately and records signed request counts
and stream-open time. The upstream reader trial measures body bytes.

The host can create one bounded `reader::ReaderCache::new(memory_bytes, disk_bytes)`
for a single authorization domain and pass `scan.with_catalog_cache(&cache)`
to each new operator in that domain. Keep the owner alive across scans. Do
not share it across principals. Each fresh scan still verifies the assignment,
grant, snapshot, deletes and storage access. The optional handle is passed
only to REST and direct S3 catalog paths. Linux directory scans are unchanged.

The default owner validates a warm Parquet data file with one conditional byte. Hosts
that have measured high latency for tiny ranges can opt in per owner with
`reader::ReaderCache::new_with_probe(memory_bytes, disk_bytes, reader::ValidationProbe::Prefix2KiB)`.
This requests bytes 0 through 2047 only on data files larger than 2 KiB.
Smaller data files retain the one-byte check. The option leaves metadata
and delete reads unchanged. A warm data file still needs a complete
matching response. This option adds up to 2047 bytes per validation
and saves no requests.

Run `python3 tests/cache_loopback.py /path/to/pgdatalake` with the same
checkout used by Cargo. It runs the metered catalog adapter on a disposable
loopback fixture with a 1 MiB memory budget and no spill. Two independent
warm scans must each validate both Parquet data files with one conditional
byte apiece. The denied attempt must make zero storage requests. It then
opens a separate multi-group fixture once per read-window growth mode
without a cache owner. All modes must agree on rows and sum. The unset
scan must match `budgeted` and use fewer range requests than `off` in both
the reader meter and the served GET log. The first file distinguishes
`bulk` from the inherited policy.

Run `python3 tests/cache_identity.py /path/to/pgdatalake` to check identity
isolation across 32 operators using the same owners. Two synthetic S3
origins serve the same manifest and paths, with equal-size Parquet files
and different projected values under one shared ETag. The fixture also
changes the catalog endpoint, authority, binding ID or grant generation
one at a time while keeping the data identical. It checks cold and warm
requests per object, per-attempt fill and hit deltas, grant refusal,
stale schema rejection, invalidation of one manifest inventory after a
failed conditional read and continued reuse at the other origin,
conditional failure on an equal-size replacement, an HTTP 206 response
with an unexpected validator, provider refusal and independent recovery
of the affected file.

### Shared reader admission

Run `python3 tests/cache_identity.py /path/to/pgdatalake --shared` from
this directory. Use the reader checkout identified by the lock file.
The catalog cache profile below includes this control. It exercises
the native pipeline against a two-file Iceberg fixture on loopback.
Operators share the same pinned assignment, inventory and range caches.
Each has an independent grant callback, request meter and completion
handle. These operators run in a single reader test process.
It does not establish SQL tenant isolation or queue fairness.

Both passes share two stream slots. The first limits retention to one
batch and measures the bytes held by a one-element Arrow slice. The
second allows two batches but caps retained bytes at that measurement.
This distinguishes byte exhaustion from an occupied batch slot.

| Condition | Required outcome |
|---|---|
| Two live streams | A third fails before resolution or provider IO. |
| Consumer keeps a slice after stopping | The stream slot returns immediately after worker shutdown. The slice keeps its reservation until the last drop. |
| One worker paused after admission | A sibling drains both files once capacity returns. The paused worker can be cancelled without producing EOF. |
| First warm validation response paused after headers | Revoke the grant in one pass. In the other, drop demand and require the reader to report an interrupted read before the origin releases the byte. Neither may publish completion. |
| Grant revoked after a delivered batch | The next pull fails with no new provider IO. A fresh denied attempt also performs no provider IO. |
| Independent authorized retry | Both files receive conditional validation. All expected values including NULLs survive. All permits return. |

Each pass checks seven admissions and two refusals before IO. The
fixture serializes provider request groups while stream lifetimes
overlap. Each pass must record one inventory fill, six hits and no
invalidations. Request counts must match the fixture log. The byte
limit accounts for retained output buffers. Cache occupancy, read
windows and transport abort latency need separate measurements.

For a local comparison use the multi-group loopback test above. It runs
the same binary with the preference omitted, then with each explicit
policy. The shared admission fixture checks lifecycle and byte limits.
It cannot prove that windows grew.

### Full catalog cache profile

For the CI profile run `python3 tests/fixture.py --catalog-cache` on
Linux with a disk-backed TMPDIR and at least 1 GiB of free headroom.
The test locates the exact Cargo checkout. In addition to the memory
pass, four A/B/A/B opens with a 6 KiB resident limit and no spill must
all start cold. Repeat the 32 opens with 6 KiB resident plus 1 MiB disk.
Identical paths from different storage endpoints must retain their own
values across eviction and promotion. Only the file whose conditional
read failed should need refilling. Failure of this check can also mean
the temporary filesystem declined disk admission.

The same profile checks the default on padded files, the prefix option
on small files and the prefix option on padded files. Only the third
combination can request a wider validation range. A connection
closing halfway through a 206 response must stop that scan after one
attempt. The other origin must stay warm, and the next successful scan
must refill only the affected file.

The cache key belongs to the pinned reader. Do not key a second cache
by block number, file basename, query ID or local plan ID here. A new
operator supplies the current enrollment, catalog route, grant and
storage connection. The reader binds them to the pinned table, schema,
snapshot, manifest witness and complete object key before validating
the generation and looking up a byte range. A warm hit still contacts
storage. Active Arrow batch and queue limits remain per operator.

## Per-scan decode target

A host that binds a new scan can pass a server or session preference before
constructing the native pipeline. Validate at the configuration boundary.

```rust,ignore
use pgdatalake_core::published_reader::DecodeBatchRows;
let rows = DecodeBatchRows::new(8_192).expect("valid row target");
let scan = scan.with_decode_batch_rows(rows).with_reader_admission(&owner);
```

The default and minimum are 1,024 rows. The maximum is 131,072. The reader
can reduce the target for wide projections. A physical projection with a
bit-packed Boolean, missing, nested or variable-width column keeps the default. File boundaries, pruning and deletes can shorten
output. Keep byte and stream admission in place. A large pull can be refused
or delay first output and cancellation. The target does not select the
object-store request size or guarantee a cache hit. If a target exceeds the
first row group, the reader can decline continued-group windows and issue
more requests. Compare transferred bytes and range counts for the actual
layout. The reader keeps the same authorization and snapshot checks for
each new scan.

See [the native PGWire qualification host](qualification/native-sql/README.md#decode-batch-experiments)
for the process setting and experiment protocol.

## Per-scan read windows

Leave the window preference unset to inherit the recorded reader's default
(`Budgeted` at this pin). To override it, use the existing reader enum on a
fresh scan before execution.

```rust,ignore
use pgdatalake_core::published_reader::ReadWindowGrowth;
let scan = scan.with_read_window_growth(ReadWindowGrowth::Off);
```

The host supplies intent. AnvaiReader owns footer prefetch, eligibility,
retained window budgets and fallback. This adapter uses the published-read
entry point. Raw pgdatalake COW/rewrite handles and `ReadTaskOptions::default()`
remain `Off`; the adapter does not route through those internal paths. The
preference is independent of Arrow batch rows, manifest overlap, range caching
and grant checks. An explicit `Off` must survive any future change to the
inherited default.
See the [five-mode comparison](qualification/native-sql/READ_WINDOWS.md).

## Host execution contract

Assemble the live sources and call
`AnvaiReaderScan::reserve_inputs(&mut scans, &workers)` before moving any
of them into pipelines. Each host thread registers via `ReaderWorkers::serve`.
Wait for registration before admitting a group. A refusal leaves the
slice unchanged. Abort that attempt. A successful group keeps its unused
slots until the last undispatched scan or unpolled cursor starts or drops.
Close the pool before joining threads. Close signals all assigned jobs
and rejects late starts. The adapter checks a parked token every 25 ms.
In-flight reads and host callbacks still require cooperative cancellation.

Both locked workspaces advanced from pgdatalake `bb6da60ecf2` (#816) to
`033c0f8e562` (#897), then on 2027-01-01 to `45bcee8cf28` (#925).
The Linux #816 → #897 → #816 recovery check used ProximaDB
`e8cb18948` for rollback and recovered count and projection from the
same journal entries. The earlier #475 → #544 → #475 check used
`fd7a38c814b` as the
rollback target. That result does not cover #544 → #624, #624 → #788,
#788 → #792, #792 → #800, #800 → #816 or #897 → #925. CI does not
run the rollback check. The Linux Iceberg fixture uses `ctrlstep-graph = "=0.0.3"`
to release a join after both consumers accept EOF. The reader itself
also depends on that crate since #560, for a module this adapter does
not call. Neither the workflow service nor a global thread pool is
required.

The default dedicated thread and an explicitly reserved host worker run
the same pull loop. Reserve all simultaneous inputs before dispatch. A
busy, closed or partially started group must fail without fallback or
implicit replay. If a later dispatch fails, the host drops the sibling
cursors. A parked reader owns its worker until cancellation or close.
A token raised during an idle pull wait must release the worker even if
the consumer keeps its cursor. Worker shutdown and joining belong to
the host. Use a fresh scan and grant on a retry.

A projected batch transfers at handoff. A count requires a closed read.
Only consumer acceptance of successful EOF publishes proof. Keep worker
availability separate from data validity. Never wait for the worker to
exit while a synchronous consumer wake can still hold it. Keep physical
worker admission, retained Arrow credit and object I/O budgets independent.

### Optional host I/O runtime

Call `scan.with_io_runtime(&runtime)` before dispatch to select a shared
`reader::published_reader::ReaderIoRuntime` for recorded storage requests.
Construct it once with the host's Tokio builder. Use a multi-thread
runtime for independent background progress. Retain the owner while
draining readers and host tasks. Leave the option unset for the existing
blocking route. The adapter never selects the ambient runtime.

Execution capacity is separate. The synchronous reader, including grant
callbacks, stays outside the reactor on a dedicated or reserved thread.
This setting leaves REST pointer lookup and host resolution unchanged.
Run `python3 tests/cache_identity.py <pinned-checkout> --shared` with Python 3.12+
to check both routes. The test uses a current-thread reactor with no
external driver so an ignored runtime selection becomes observable.
