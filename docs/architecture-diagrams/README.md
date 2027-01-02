# ProximaDB Architecture Diagrams

Twelve diagrams of the system as the code has it. Each was drawn from the files on its
**Code** line, and `scripts/check_doc_references.py` fails when one of those files or names is gone.

What is Supported, Beta or Experimental is said only by
[SUPPORTED_SURFACE](../SUPPORTED_SURFACE.adoc). The map of every module is the
[system map](../12-design/SYSTEM_MAP_2026_05_30.adoc); the reasons are in the
[ADRs](../12-design/adr/README.adoc).

| | Diagram | Answers |
|---|---|---|
| 1 | [System](#1-system) | What are the parts? |
| 2 | [Interfaces and identity](#2-interfaces-and-identity) | How does a request get in, and as which tenant? |
| 3 | [Query routing](#3-query-routing) | Which executor serves a `SELECT`? |
| 4 | [Vector search](#4-vector-search) | Where do the results of a search come from? |
| 5 | [Write path](#5-write-path) | When is a write acknowledged, and where does it go then? |
| 6 | [Logs](#6-logs) | Which log holds which kind of write? |
| 7 | [Storage and files](#7-storage-and-files) | What lies on object storage, and under which key? |
| 8 | [Transactions](#8-transactions) | How does a `COMMIT` become one unit? |
| 9 | [Start and recovery](#9-start-and-recovery) | What happens before the first request? |
| 10 | [Catalog](#10-catalog) | Who knows the tables? |
| 11 | [Graph](#11-graph) | How is a graph kept and walked? |
| 12 | [Crates](#12-crates) | What may depend on what? |

## 1. System

```mermaid
flowchart TB
  SQL["psql, drivers, BI"] --> PG["PostgreSQL wire<br/>port 5433"]
  SDK["SDKs, services"] --> MUX["REST v2, gRPC v2, Arrow Flight<br/>port 5678"]
  AGENT["Agents"] --> MCP["MCP<br/>off unless a port is set"]
  EMB["Embedded library<br/>no server"]
  subgraph ENGINE[" "]
    SVC["Services<br/>records, SQL writes and DDL, collections,<br/>documents, graphs, logs and metrics"]
    Q["Queries<br/>ComputeScheduler picks the executor"]
    CAT["Catalog"]
    ST["Storage<br/>log, memory, files"]
  end
  PG & MUX & MCP --> SVC
  PG & MUX --> Q
  EMB --> SVC
  SVC & Q --> CAT
  SVC & Q --> ST
  ST --> OBJ[("Local disk or object storage<br/>S3, Azure Blob, GCS")]
```

**Code:** `src/network/multi_server.rs#MultiServer` · `src/network/shared_services.rs#SharedServices` · `src/network/mcp/backend.rs#EngineBackend` · `src/query/compute_scheduler.rs#ComputeScheduler` · `src/services/system_catalog.rs#SystemCatalog` · `src/database.rs#ProximaDB`

## 2. Interfaces and identity

```mermaid
flowchart LR
  P5678["Port 5678"] --> MX["Multiplexer"]
  MX --> REST["REST v2"] & GRPC["gRPC v2"] & FL["Arrow Flight"]
  P5433["Port 5433"] --> PGW["PostgreSQL wire"]
  REST & GRPC & FL --> AUTH["Credentials<br/>API key, JWT, OIDC"]
  PGW --> SCRAM["Trust or SCRAM-SHA-256"]
  AUTH & SCRAM --> TEN["Tenant<br/>the asserted tenant is compared<br/>with the authenticated one"]
  TEN -->|agree| CTX["TenantContext<br/>goes to every read and write"]
  TEN -->|differ| NO["403, PERMISSION_DENIED<br/>or SQLSTATE 28000"]
```

The tenant is the `X-Tenant-ID` header on REST, its metadata twin on gRPC and Flight, and the
`database` name on the PostgreSQL wire. A tenant named without credentials is accepted by default;
`[security.tenant] header_trust` changes that.

**Code:** `src/network/multiplex/mod.rs` · `src/network/middleware/tenant.rs` · `src/network/middleware/auth.rs` · `src/network/auth/oidc.rs` · `src/network/postgres/scram.rs` · `crates/foundation/proximadb-tenant/src/identity_trust.rs#HeaderTrustPolicy` · `crates/foundation/proximadb-tenant/src/identity_trust.rs#resolve_tenant_assertion`

## 3. Query routing

```mermaid
flowchart TB
  S["SELECT"] --> K{"Join, GROUP BY, aggregate, set<br/>operation, WITH or window function?"}
  K -->|"no, PostgreSQL wire"| OLD["Single-table reader<br/>over the live rows"]
  K -->|"no, REST"| P
  K -->|yes| P{"Every table published<br/>as Parquet?"}
  P -->|yes| DF["DataFusion<br/>over the Parquet files"]
  P -->|no| V["Native row executor<br/>over the live rows"]
```

`ALTER TABLE … MATERIALIZE` publishes a table as Parquet. With a single-column primary key, rows written
since then are merged in at read time; any other published table is read as of its last publication.
DataFusion can also read the live rows of unpublished tables, but only with
`PROXIMADB_NATIVE_TABLE_PROVIDER=1`; it is off by default. Without it, `WITH` and window functions over
the PostgreSQL wire need every table published, and are refused (`0A000`) otherwise.

**Code:** `src/query/compute_scheduler.rs#route_select_inner` · `src/query/table_write_plan.rs#ComputeBackend` · `src/network/postgres/relational_pipeline.rs` · `src/network/postgres/relational_pipeline.rs#query_engages_relational_engine` · `src/query/execution/native_table_provider.rs#native_table_provider_enabled` · `crates/query/proximadb-relational-frontend/src/lib.rs#lower_query` · `src/query/execution/datafusion_engine.rs` · `src/query/execution/engine.rs`

## 4. Vector search

```mermaid
flowchart TB
  Q["Search<br/>vector, top k, filter"] --> C{"Cached answer?<br/>for a Strong read only if nothing<br/>was written since"}
  C -->|yes| OUT["Results"]
  C -->|no| U["Unflushed rows<br/>exact distance"]
  C -->|no| F["Files of the collection's engine<br/>SST, HELIX or NOVA"]
  F --> A{"Mode"}
  A -->|exact| X["Every row"]
  A -->|approximate| I["Nearest cells by quantized codes,<br/>then the best again by more precise codes"]
  U & X & I --> M["Merge<br/>newest copy of a row wins,<br/>deleted and expired rows drop out"]
  M --> OUT
```

The engine is a property of the collection, chosen when it is created; SST is the default.

**Code:** `src/services/operations/vectors/legacy.rs#VectorOperationsService` · `src/storage/persistence/write_ahead_log/mod.rs#search_unflushed_vectors` · `crates/storage/proximadb-storage-traits/src/lib.rs#search_vectors_unified` · `src/storage/engines/sst/core.rs#SstEngine` · `src/storage/engines/helix/mod.rs#HelixEngine` · `src/storage/engines/nova/engine.rs#NovaEngine` · `crates/foundation/proximadb-search-types/src/search_params.rs#VectorFreshnessMode` · `crates/foundation/proximadb-records/src/lib.rs#is_record_dead`

## 5. Write path

```mermaid
sequenceDiagram
  participant C as Client
  participant S as Service
  participant M as Memory
  participant L as Log
  participant F as Files
  C->>S: insert, update, delete
  alt SQL table
    S->>L: append
    L-->>S: on disk
    S->>M: apply
  else collection with vectors
    S->>M: apply
    S->>L: append
    L-->>S: on disk
  end
  S->>S: drop cached answers for the table
  S-->>C: acknowledged
  Note over M,F: later, by size, age or log volume
  M->>F: flush to an immutable file
  F-->>L: free the log that the file covers
  F->>F: compaction merges files, drops dead rows
```

"On disk" is the default; the sync mode of the collection log can be set to less. A delete is a row
of its own (a tombstone) until compaction removes it and the copies it hides.

**Code:** `src/storage/persistence/write_ahead_log/mod.rs#WriteAheadLogManager` · `src/storage/auto_flush_driver.rs#AutoFlushDriver` · `src/storage/persistence/write_ahead_log/flush_policy.rs#FlushPolicy` · `src/storage/flush_materializer.rs#materialize_collection` · `src/query/cache/invalidation_coordinator.rs#CacheInvalidationCoordinator` · `src/storage/common/compaction_orchestrator.rs#CompactionCoordinator`

## 6. Logs

```mermaid
flowchart LR
  VW["Collections<br/>records with vectors"] --> VL["Log of the collection"] --> VF["SST, HELIX or NOVA files"]
  TW["SQL tables"] --> TL["Table log<br/>framed"] --> TF["Parquet row files"]
  CW["Catalog changes"] --> CL["Catalog log<br/>same frames, its own file"] --> CF["Catalog snapshot"]
  GW["Graphs"] --> GL["Graph log"] --> GF["Graph snapshots"]
  SW["Time series"] --> SL["Log of the tenant's series"]
  DW["Documents"] --> DL["Document log"]
  OW["Logs, metrics, traces"] --> OL["Observability log"]
```

The direction is one log for every kind of write (TD-WAL-2). Until then a new kind of write
uses one of these and adds none.

**Code:** `src/storage/persistence/write_ahead_log/wal_operations.rs#UnifiedWALOperation` · `src/storage/persistence/write_ahead_log/wal_operations.rs#SharedWalWriter` · `src/services/canonical_wal.rs` · `src/storage/document/service.rs#DocumentService` · `src/services/timeseries_service.rs` · `crates/modalities/proximadb-orion-engine/src/persistence.rs#OrionPersistence` · `src/observability/storage/mod.rs#observability_wal_dir` · `src/services/record_spill.rs#SpillRecordStorage`

## 7. Storage and files

```mermaid
flowchart TB
  B["DrPathBuilder<br/>data / tenant / namespace / table"] --> PAX["PAX files<br/>vectors, codes, properties<br/>SST and HELIX"]
  B --> PQ["Parquet files<br/>NOVA"]
  B --> ICE["Published tables<br/>Parquet with an Iceberg manifest"]
  K["Row file key<br/>tenant / table / spill-N.parquet"] --> ROW["Parquet row files<br/>SQL tables"]
  PAX & PQ & ICE & ROW --> FS["Filesystem layer<br/>ranged reads, caches,<br/>access tier, request metering"]
  FS --> D[("Local disk")]
  FS --> O[("S3, Azure Blob, GCS")]
  ICE -.-> EXT["Other engines<br/>through the Iceberg REST catalog"]
```

**Code:** `src/storage/trait_components/path_resolver.rs#DrPathBuilder` · `src/services/record_store.rs#spill_partition_key` · `crates/storage/proximadb-block-format` · `crates/storage/proximadb-storage-common/src/pax_block.rs#PaxSegmentScanner` · `crates/storage/proximadb-iceberg-engine` · `src/services/dml/mod.rs#materialize_table_to_parquet` · `src/storage/persistence/filesystem/caching_filesystem.rs#UnifiedCachingFilesystem` · `crates/storage/proximadb-storage-filesystem-types/src/lib.rs#ObjectAccessTier` · `crates/storage/proximadb-io-trace/src/io_trace.rs#IoTrace` · `src/network/rest/canonical/iceberg_rest_catalog.rs#IcebergRestState`

## 8. Transactions

```mermaid
sequenceDiagram
  participant C as Client
  participant T as Transaction
  participant S as Staging store
  participant L as Table log
  participant R as Tables
  C->>T: BEGIN, statements
  T->>T: lock the tables a statement writes
  T->>S: writes are kept here, reads see them
  C->>T: COMMIT
  T->>L: one frame with all writes, one checksum
  L-->>T: on disk
  T->>R: apply
  T-->>C: COMMIT
  Note over S,L: an error before the frame leaves nothing behind
```

A single `INSERT`, `UPDATE` or `DELETE` is a transaction of one. `TRUNCATE` and
`INSERT … SELECT` cannot join a transaction and run on their own. Savepoints and DDL inside a
transaction are refused (`0A000`).

**Code:** `src/services/atomic_txn.rs#AtomicStatement` · `src/services/txn_staging.rs#StagingTableRecordStore` · `src/services/record_store.rs#commit_atomic` · `src/services/canonical_wal.rs#FRAME_VERSION_GROUP`

## 9. Start and recovery

```mermaid
flowchart TB
  A["Server starts"] --> O["Own the data directory<br/>lock on this host; with a durable volume<br/>also a writer epoch on the object store"]
  O -->|another owner| X["Stop"]
  O --> C["Load the catalog<br/>snapshot, then its log"]
  C --> R["Replay the logs<br/>of collections and tables"]
  R -->|a log cannot be read| Y["Stop and name the file"]
  R --> W["Start flush and compaction"]
  W --> G["Load the graphs<br/>snapshot, then log"]
  G --> L["Open the ports"]
```

A collection, table or graph log that cannot be read stops the start:
[what to do then](../04-operations/unreadable-wal.md). The log of a tenant's time series is not part of
the start: it is read when the tenant first uses them, and a damaged entry is skipped with a warning.

**Code:** `apps/proximadb-server/src/storage_ownership.rs#StorageOwnershipLease` · `apps/proximadb-server/src/writer_epoch.rs#WriterEpochGuard` · `src/services/catalog_snapshot_store.rs#CatalogSnapshotStore` · `src/storage/log_replay.rs#replay` · `src/graph/service.rs#recover_all_graphs` · `src/storage/persistence/write_ahead_log/unreadable_wal.rs#UnreadableWalFiles` · `src/storage/engine.rs#StorageEngine`

## 10. Catalog

```mermaid
flowchart LR
  DDL["CREATE, ALTER, DROP<br/>SQL, REST, gRPC"] --> M["CatalogManager"]
  M --> SC["System catalog<br/>in memory"]
  SC --> LG["Catalog log<br/>one synced entry per change"]
  LG --> SN["Snapshot<br/>local disk or object storage"]
  SC --> ID["Permanent ids<br/>files are kept by id, not by name"]
  SC --> PGC["pg_catalog<br/>information_schema"]
  M -.-> EXT["External catalogs<br/>Iceberg REST, Glue, Unity, Polaris, Delta"]
```

**Code:** `crates/control/proximadb-catalog/src/manager.rs#CatalogManager` · `src/services/system_catalog.rs#SystemCatalog` · `src/services/catalog_snapshot_store.rs#LocalSnapshotStore` · `crates/control/proximadb-catalog/src/id_allocator.rs#IdAllocator` · `src/services/catalog_introspection.rs` · `crates/control/proximadb-catalog/src/iceberg.rs` · `crates/control/proximadb-catalog/src/glue.rs` · `crates/control/proximadb-catalog/src/unity.rs` · `crates/control/proximadb-catalog/src/polaris.rs` · `crates/control/proximadb-catalog/src/delta.rs`

## 11. Graph

```mermaid
flowchart LR
  W["Create or change<br/>a node or an edge"] --> T["Graph log"]
  T --> MP["Nodes and edges in memory<br/>label and property indexes"]
  MP --> CSR["Compact adjacency (CSR)"]
  MP --> SNAP["Snapshot"]
  Q["Traverse, shortest path,<br/>graph algorithms"] --> CSR
  Q --> MP
  SNAP & T --> REC["Rebuilt at a start"]
```

**Code:** `crates/modalities/proximadb-orion-engine/src/lib.rs#OrionGraphEngine` · `crates/modalities/proximadb-orion-engine/src/memory_pool.rs` · `crates/modalities/proximadb-orion-engine/src/index.rs` · `crates/modalities/proximadb-orion-engine/src/traversal.rs` · `crates/modalities/proximadb-orion-engine/src/algorithms` · `crates/modalities/proximadb-orion-engine/src/persistence.rs#OrionSnapshot` · `crates/storage/proximadb-storage-ports/src/lib.rs#GraphWalPort`

## 12. Crates

```mermaid
flowchart TB
  APP["apps<br/>server, tools"] --> ROOT["proximadb (src/)<br/>the main library, still the largest part"]
  ROOT --> PLAT["platform<br/>runtime, API, MCP"]
  ROOT --> CTL["control<br/>catalog, access policies, metrics"]
  ROOT --> MOD["modalities<br/>vector, graph, document, embedding, ranking"]
  ROOT --> QRY["query<br/>SQL frontend, planner, executor"]
  ROOT --> STO["storage<br/>files, object stores, ports"]
  PLAT & CTL & MOD & QRY & STO --> HOR["horizontal<br/>codecs, security, telemetry, queue"]
  HOR --> FND["foundation<br/>records, tenant, wire types, distances"]
```

The arrows show the intended direction. The exact rules, and the exceptions that are still allowed,
are in the checker.

**Code:** `scripts/check_workspace_boundaries.py` · `scripts/check-layering.sh` · `apps` · `crates/platform` · `crates/control` · `crates/modalities` · `crates/query` · `crates/storage` · `crates/horizontal` · `crates/foundation`

## Changing a diagram

Read the code first, draw what it does, and put the files and names you read on the **Code** line
(`path` or `path#Name`). Plans and targets belong in an ADR or the
[roadmap](../current/ROADMAP.adoc), not here. GitHub renders Mermaid in this page; no export is kept.
