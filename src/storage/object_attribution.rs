//! Pure attribution of an object-store key to its owner.
//!
//! TD-METERDIR-1 step 12, part 1. The daily listing reconciles every object
//! under the configured roots to exactly one tenant or to the operator. This
//! module is the decision: given one object's key in one bucket or
//! container, and a [`CatalogView`] the caller builds once, it says who owns
//! the object and why.
//!
//! # The four states
//!
//! | State | Meaning | Money |
//! |---|---|---|
//! | [`Attribution::Tenant`] | A tenant owns the object. | Billed to the tenant. |
//! | [`Attribution::Operator`] | The server's own data. | The operator's line. |
//! | [`Attribution::Unattributed`] | The scan established that **no tenant** owns it. | The operator's line, and it counts toward the operator-share alert. |
//! | [`Attribution::Unresolved`] | A record the scan needed was unavailable, or the inputs contradict each other. | Billing stops for that scan. |
//!
//! `Unattributed` and `Unresolved` are different states on purpose. The
//! first is a finding; the second is a gap. On a catalog read that
//! succeeded, a working deployment produces no `Unresolved` key: only a
//! contradictory catalog (`ConflictingOwners`, `DuplicateCollectionClaim`),
//! a contradictory configuration (`ConflictingBaseRoles`,
//! `AmbiguousContainer`) or a key under no configured base
//! (`NotUnderConfiguredRoot`) gives one. A failed read gives
//! `CatalogReadFailed` wherever the catalog was needed.
//!
//! # Billing is not deletion
//!
//! Attribution decides who pays. It never decides that an object may be
//! deleted: [`Attribution::may_delete_from_listing`] refuses every key, and
//! says why ([`DeletionRefusal`]). A catalog read is best-effort, so a live
//! collection the read missed looks exactly like a dropped collection's
//! leftover; billing such a key to the operator costs a tenant nothing,
//! deleting it would destroy the tenant's data. Drop cleanup (TD-METERDIR-1
//! step 11) deletes only objects recorded at drop time as belonging to the
//! dropped collection, never from a listing.
//!
//! # Rule table
//!
//! Keys are taken relative to the configured base they lie under. Every row
//! reads its layout through the inverse the builder exports; nothing here
//! formats or parses a key layout of its own.
//!
//! | # | Key under its base | State | Read through |
//! |---|---|---|---|
//! | 1 | `_operator/catalog/…` | Operator, `SystemCatalog` | `DrPathBuilder::parse_system_catalog_subprefix` |
//! | 1 | `_operator/leases/…`, `_catalog/leases/…` | Operator, `PartitionLease` | `PartitionLeaseStore::operator_rooted_prefix`, `DrPathBuilder::parse_partition_lease_prefix` |
//! | 1 | `_operator/…` | Operator, `OperatorPrefix` | `DrPathBuilder::parse_operator_subprefix` |
//! | 1 | `_control/…` | Operator, `ControlLog` | `writer_epoch::is_control_log_key` |
//! | 1 | `access.lock`, `leader.lock` (the last segment, at any depth) | Operator, `CoordinationLock` | `file_lock::is_coordination_lock_key` |
//! | 1 | `graph_collections.json` (the graph collection registry) | Operator, `GraphRegistry` | `GraphCollectionService::is_registry_key` |
//! | 1 | `auditlog/…` (the event-log audit directory) | Operator, `AuditLog` | `eventlog::is_audit_log_key` |
//! | 1 | (audit-storage base) `audit_{timestamp}_{id}.jsonl`, `audit_log_{timestamp}.jsonl` | Operator, `AuditLog` | `audit::storage::is_audit_storage_key` |
//! | 1 | `_syscat/…`, `metadata/…` (the native catalog's own files) | Operator, `FallbackCatalog` | `proximadb_catalog::native::is_native_catalog_key` |
//! | 1 | `global_manifest.log`, `manifest_{min}_{max}.jsonl`, `manifest_{min}_{max}_{id}.jsonl`, `checkpoint.state`, each also below `{id}/`, and `manifest-owner.id` | Operator, `GlobalManifest` | `parse_global_manifest_key`, `is_owner_file_key` |
//! | 1 | `_proximadb_spill_owner.json`, `_proximadb_spill_manifest.json` | Operator, `SpillMarker` | `spill_root_marker` |
//! | 2 | `document_wal/…`, `observability_wal/…` (shared WAL segments) | Unattributed, `SharedDocumentWal` / `SharedObservabilityWal` | `document::service::is_document_wal_key`, `observability::storage::is_observability_wal_key` |
//! | 2 | (collection store) `[tenants/{tenant}/]queue/queue/{collection}/…`, also with the empty segment `tenants/{tenant}//queue/…` or `/queue/…` a base recorded with a trailing slash gives (the AXIS event log) | catalog, by collection id | `storage_path::parse_event_log_key` |
//! | 2 | `graphs/{tenant}/{graph}/data/…`, `graphs/{tenant}/{graph}/snapshots/…` (the graph engine's own data, below the collection store) | Tenant, `NamedInKey`; `graphs/{graph}/…` (default tenant, bare id) → Unattributed, `DefaultTenantGraph` | `proximadb_orion_engine::persistence::parse_graph_storage_key` |
//! | 2 | `graph-cold-seg/…` | Unattributed, `GraphSegmentStore` | `cold_segment_store::is_segment_store_key` |
//! | 2 | `graph-cold/graph/{tenant}/{graph}/…` | Tenant, `NamedInKey`; a key that also reads as a default-tenant graph → Unattributed, `AmbiguousGraphScope` | `ColdGraphRecordStore::parse_key`, `ColdGraphRecordStore::key_has_ambiguous_scope` |
//! | 2 | `graph-cold/graph/{graph}/…` (default tenant, bare id) | Unattributed, `DefaultTenantGraph` | same |
//! | 2 | `mlflow_artifacts_v2/{len}/{hex}/…` | Tenant, `NamedInKey` | `mlflow_artifact_s3::parse_artifact_tenant_prefix` |
//! | 2 | (spill base) `{tenant}/{collection}/…` | Tenant, `NamedInKey` | `parse_spill_partition_key` |
//! | 2 | (queue base) `{topic}/{partition}/…` | Unattributed, `QueueObject` | `proximadb_queue::layout::parse_segment_key` |
//! | 2 | `data/{tenant}/…`, `accounts/{account}/{tenant}/…` | Tenant, `NamedInKey`; `data/default_tenant/…` (the record store's and MATERIALIZE's stand-in for "no tenant resolved"), except its `_metering`/`_trace`/`_cache` subtrees → Unattributed, `NoTenantResolved`; a segment that decodes to two admissible tenants → Unattributed, `AmbiguousTenantEncoding`; a key that also reads as a collection root below a nested store → Unattributed, `AmbiguousCollectionLocation` | `DrTenantSystemPath::parse_tenant_root`, `record_store::is_no_tenant_placeholder` |
//! | 3 | `[tenants/{t}/]accounts/{a}/{n}/{c}/…` (typed, the segments decoding as ids) | catalog; at the top of a base with a fourth segment and no claiming row → Unattributed, `AmbiguousTypedRoot` (never a drop leftover) | `DrCollectionPath::parse_typed_root_prefix` |
//! | 2 | (index-persistence base) `{collection}/ivf.bin` | Unattributed, `IndexPersistKeyAmbiguous`, on any read (the catalog is not consulted) | `storage_path::collection_of_index_persist_key` |
//! | 3 | (collection-WAL base) `{collection}/wal/…` | catalog, by collection id alone (no location to compare) | `WriteAheadLogDiskManager::collection_wal_url` |
//! | 3 | (collection store) `tenants/{t}/{id}/…`, `{id}/…`, `id` known to the catalog or decimal | catalog, by id | `StoragePath::split_collection_root` |
//! | 4 | anything else, at a collection store (the base itself, an empty segment, a first segment that is neither a known nor a decimal id) | read failed → Unresolved, `CatalogReadFailed`; read succeeded → Unattributed, `KeyNamesNoTenant` | — |
//! | 4 | `accounts/{6}/{3}/{6}/…` whose segments do not decode as ids | read failed at a collection store → Unresolved, `CatalogReadFailed`; otherwise Unattributed, `TypedShapeWithoutIdentity` | `DrCollectionPath::parse_typed_root_prefix`, `TypedRootKey::identity` |
//! | 4 | anything else, elsewhere | Unattributed, `KeyNamesNoTenant` | — |
//!
//! "catalog" in the table means, on a read that succeeded: one live row
//! claims the root, at the location its storage assignment records → Tenant,
//! `ClaimedByCatalog`; the row records no owner → Unattributed,
//! `OwnerAbsent`; the row's owner signals conflict → Unresolved,
//! `ConflictingOwners`; two rows claim the id or the typed root → Unresolved,
//! `DuplicateCollectionClaim`; the claiming row records another location
//! than the one the key lies under → Unattributed,
//! `CollectionLocationMismatch` (a row with no location to compare keeps its
//! claim at a collection store, for ids are unique, and nowhere else); no row claims it → Unattributed,
//! `DropLeftover`. On a failed read every such key is Unresolved,
//! `CatalogReadFailed`. A drop leftover is billed to the operator and never
//! deletable (see "Billing is not deletion"). A row's owner is read with
//! [`proximadb_tenant::collection_owner`] and nothing else: the repository's
//! one rule. The `tenant:<id>` tag records the owner; the `owner` field is an
//! owner only under the `tenant_isolated:true` flag; a row with neither
//! records no owner; when the signals disagree no tenant may resolve the row,
//! so billing does not guess either.
//!
//! Rules and limits beyond the table:
//!
//! * **A tenant named in the key is read from the key** — through rows 2,
//!   with two exceptions that name none. The record store and MATERIALIZE
//!   write `data/default_tenant/…` where no tenant was resolved: that
//!   placeholder is not a tenant, and the object is Unattributed,
//!   `NoTenantResolved`. A limit: the ingress admits a tenant literally
//!   named `default_tenant`, whose record-store bytes are billed to nobody
//!   (its `_metering`, `_trace` and `_cache` subtrees and its
//!   account-qualified keys still name it, for only a real tenant writes
//!   those). And the default tenant is not one case but two: its graph keeps
//!   a bare id and is Unattributed, `DefaultTenantGraph`, while
//!   `data/default/…` names the tenant `default`.
//!   The same two outcomes hold for the graph engine's own storage, which is
//!   not the cold store: production roots it at the graph's own storage
//!   location when it carries one, else the first storage location
//!   (`src/graph/service_engine_factory.rs:104-107`,
//!   `src/network/shared_services.rs:2348-2353`) and builds the engine with
//!   its WAL on (`src/graph/service_engine_factory.rs:127-139`,
//!   `src/graph/service.rs:1089`), so a named tenant's graph writes
//!   `graphs/{tenant}/{graph}/data/wal/…` and snapshots beside it
//!   (`crates/modalities/proximadb-orion-engine/src/persistence.rs`). The
//!   inverse beside those builders takes the longer id when two directory
//!   names follow each other (`graphs/data/data/data/…`), for the engine
//!   writes nothing but `wal/` below `data/`: the graph `data` of a tenant
//!   named `data`, never the default tenant's. The time-series engine keeps
//!   no key in a bucket: its WAL is a local path
//!   (`src/services/timeseries_service.rs:133`; an object-store metadata URL
//!   falls back to a local directory,
//!   `src/network/shared_services.rs:2557-2573`).
//!   The id must pass `validate_request_tenant`; a key whose tenant segment
//!   is `_operator`, `..` or empty names nobody and falls through.
//! * **The audit log is the server's own.** Production roots it at
//!   `{metadata_url}/auditlog` (`src/network/shared_services.rs:2522`) and it
//!   records who did what; it names no tenant, so it is the operator's. The
//!   AXIS event log is the collection's: the manager roots it at the
//!   collection's storage assignment, else at the first storage location
//!   (`get_queue_url`, `src/index/axis/eventlog/event_log_manager.rs:268`;
//!   `src/services/events/log.rs:60-65`, `src/network/shared_services.rs:1752-1755`),
//!   so at a collection store its key resolves through the catalog by
//!   collection id, at the location the row records, like any collection
//!   root. A base recorded with a trailing slash gives
//!   `tenants/{tenant}//queue/queue/…`: the one empty segment a builder
//!   emits is read through.
//! * **A shared file names nobody.** A directory of segments that holds every
//!   record of its kind cannot be split by key, so its objects are
//!   Unattributed with their own reasons, on the operator's line: the document
//!   service's shared WAL, `{metadata_url}/document_wal/wal_{index:08}.log`,
//!   and the observability store's, at `{metadata_url}/observability_wal/`.
//!   A document takes exactly one of two
//!   paths. (1) Its collection already exists as a vector collection: the
//!   insert takes the record route (`src/storage/document/service.rs:1137-1157`,
//!   then `src/api_handlers/record_ops_service.rs:1126-1149` and `:772`, the
//!   vector collection's own insert at `:808`) and is stored in that
//!   collection's own storage, first in its WAL under the write-buffer
//!   directory and, after a flush, under its root in the storage location,
//!   under keys the catalog claims by collection id: the owner's. (2) Its
//!   collection was created through the document surface (REST v2
//!   `/api/v2/document-collections/{collection}/documents`, gRPC `CreateDocument`,
//!   `CREATE TABLE … USING DOCUMENT`): the create provisions a canonical
//!   collection at dimension zero (`service.rs:992-999`), the collection service
//!   refuses that (`src/services/collection/manager.rs:1787-1792`), so the
//!   route never resolves the collection and every insert into it stays in the
//!   shared WAL (`service.rs:1159-1163`), one directory of segments that names
//!   no tenant and that no listing can split. The route is wired in production
//!   (`src/network/shared_services.rs:2615-2616`) and its gate is on when unset
//!   (`service.rs:154-172`); it is also not taken when the gate is off for the
//!   collection or no tenant context loads
//!   (`record_ops_service.rs:1186-1200`). The observability WAL has no such
//!   route. Until the layouts change or another source prices them, a scan
//!   reports those segments apart, and on the operator's line.
//! * **A collection root's owner is the catalog's, not the key's.** A legacy
//!   root names a collection id (`Collection.id`, the decimal `object_id`;
//!   the catalog's `get_table_by_object_id` is the same lookup) and a tenant
//!   that was resolved at create time. The tenant that owns the bytes is the
//!   one the claiming row records. A typed root carries no tenant at all.
//! * **A failed catalog read never produces `Unattributed` for a key the
//!   catalog was needed for.** Without the catalog the scan cannot tell a
//!   dropped collection from a live one; at a collection store or a
//!   collection-WAL base it cannot even say that a key is no collection
//!   root; and a tenant-named key that also reads as a collection root below
//!   a nested store is the catalog's to settle. Those are Unresolved,
//!   `CatalogReadFailed`. A key whose outcome needs no catalog (a
//!   tenant-named key, a shared segment, an index-persistence key, a key
//!   naming nothing outside a collection store) keeps its outcome. "Needed"
//!   is judged from what the scan can see: a failed read carries no rows, so
//!   a storage location never registered as a base, nested inside another,
//!   cannot be detected, and a tenant-named key under it keeps its tenant.
//!   Registering every storage location as a base is what makes that case
//!   Unresolved.
//! * **An index-persistence file is never billed to a tenant.** The root
//!   (`PROXIMADB_INDEX_PERSIST_URL`) is keyed by collection id on the SST
//!   flush path and by the registry id (`ext_<32 hex>`,
//!   `ExternalCollection::index_key`) for an external collection. Before
//!   2026-12-04 an external collection was keyed by its NAME, so the root may
//!   still hold such files, and a name can equal a collection id (an
//!   external collection named `77` wrote collection 77's key). The key
//!   cannot say which of these wrote it, so every `{collection}/ivf.bin`
//!   there is Unattributed, `IndexPersistKeyAmbiguous`, on any read: the
//!   catalog is not consulted. Index files are small, and the operator
//!   absorbs them. An index file outside the
//!   index-persistence base (`PROXIMADB_INDEX_CATALOG_PATHS`, or an explicit
//!   `projection.location`) is read by the layout it lies in, like any
//!   other key: below a collection root it is that root's
//!   (`…/indexes/{projection}/ivf.bin`), under `data/{tenant}/…` it names
//!   its tenant.
//!
//! One shape reads two ways. A key that starts with a typed root at the top
//! of its base, `accounts/{a}/{n}/{c}/{x}/…`, is also a string-resolved
//! account render, `accounts/{account}/{tenant}/{namespace}/{collection}/…`,
//! with `{n}` as the tenant. Every object of a typed collection created
//! without a tenant has this shape. The catalog decides: a live row that
//! claims the typed root owns the key, as for any claimed root (the row is
//! the evidence; the segment is a coincidence, for every three-character
//! base62 string is an admissible tenant id). With no claiming row it is
//! Unattributed, `AmbiguousTypedRoot`, naming both readings: it may be a
//! tenant's own data that only looks like a typed root, so it is billed to
//! nobody and is not a drop leftover. Below a tenant root, and for the bare
//! three-segment root, the key reads one way and the typed rule stands.
//! A typed-looking shape whose segments do not decode (`accounts/{6}/{3}/{6}/…` with an id
//! past its width's range) is no collection root, the tenant-root inverse
//! refuses its shape, and it names no tenant. It is Unattributed,
//! `TypedShapeWithoutIdentity`, on a good read, and Unresolved on a failed
//! one at a collection store, as for any key the catalog could not rule on.
//!
//! # Precedence
//!
//! The rows run in order and the first match decides:
//!
//! 1. **The server's own prefixes** win over any tenant the key names. A
//!    lease log `_operator/leases/{tenant}/{collection}/…` names a tenant and
//!    is still the server's: the lease registry is control-plane metadata.
//!    The audit log is the server's own record and is the server's as well,
//!    and so are two files that name no tenant at all: the graph collection
//!    registry, `graph_collections.json` below the metadata base (every
//!    graph collection of every tenant in one file;
//!    `registry_url`, `src/services/graph_collection.rs`), and the
//!    coordination lock a process takes in every local root it owns
//!    (`access.lock`, `leader.lock`;
//!    `crates/horizontal/proximadb-runtime-common/src/file_lock.rs`). The
//!    lock is a local file, so it is read only in a `file://` container, at
//!    the top of a base or below `write_buffer/` or `data/write_buffer/`,
//!    and first: a data-directory base covers the write-buffer root, whose
//!    lock would else be read as a tenant's, `data/write_buffer/access.lock`.
//!    Within the row the most specific reason wins (system catalog, then
//!    lease, then any operator subpath).
//!    Before row 1, a base of a single-writer role reads only its writer's
//!    layout: a spill base its partitions and markers, a queue base its
//!    segments, an index-persistence base `{collection}/ivf.bin`, and a
//!    collection store its event-log keys (resolved by collection id). After
//!    row 1, a collection-WAL base reads `{collection}/wal/…`, by id.
//! 2. **What the key alone settles**, with no catalog: the shared WAL
//!    segments, the graph engine's own storage, graph cold storage, MLflow
//!    artifacts, and the tenant-named prefixes.
//!    A typed-shaped `accounts/{a}/{n}/{c}` key is NOT read as
//!    `accounts/{account}/{tenant}/…`: the tenant-root inverse refuses the
//!    typed shape, so such a key goes to the catalog in step 3.
//! 3. **Collection roots through the catalog**: typed first, then legacy
//!    roots.
//! 4. **Nothing named it.**
//!
//! Matching is on segment boundaries everywhere (`tenants/abc/` never claims
//! `tenants/abcd/x`; `data/abc/` never claims `data/abcd/x`), and a key with
//! an empty segment matches nothing but the AXIS event log: its queue URL
//! keeps a trailing slash on a base recorded with one (`base//queue`), and
//! that one empty segment is the builder's own.
//!
//! # Bases
//!
//! A key is read relative to the longest configured base, in its container,
//! that it lies under. A [`BaseRole::CollectionStore`] base is the directory
//! whose direct children are collection roots: a `storage_locations` entry.
//! Pass each such entry as its own base, and each other root the server
//! writes (the global manifest's `{first data dir}/wal` among them, the
//! local-volume WAL root as [`BaseRole::CollectionWal`], and the security
//! audit storage as [`BaseRole::AuditLog`]). Two bases on one
//! directory under different roles both read the key; if they disagree it
//! is Unresolved, `ConflictingBaseRoles`. A bare listing container
//! (`az://container` or `s3://bucket`) is Unresolved, `AmbiguousContainer`,
//! as soon as any base names that container with what the bare spelling leaves
//! to the server's environment — an Azure account (`az://container@account`)
//! or a custom S3 endpoint (`s3://bucket@account.r2.cloudflarestorage.com`):
//! the listing does not say which account or endpoint the bare root was opened
//! with. Two different rows on one collection id or typed
//! root are Unresolved, `DuplicateCollectionClaim`; the same row listed
//! twice is one claim.
//!
//! Two container names are the engine's own, and no storage stack opens
//! either as a URL: `s3://bucket@account.r2.cloudflarestorage.com` (written
//! as a URL, the first stack opens a bucket literally named
//! `bucket@account.r2.cloudflarestorage.com`, and the crate reads the bucket
//! `account.r2.cloudflarestorage.com`) and `az://container@account` with a
//! bare account (the crate refuses it). They are what the engine calls a
//! container it read out of a URL the server does open. A root is to be
//! written in a spelling the server opens.
//!
//! **What the caller (step 12, part 2) must do** to keep those three
//! unreachable in a working deployment: list only the configured bases,
//! avoid overlapping roles whose readings disagree on keys in the same
//! directory, list Azure containers with their account (and never mix a bare
//! `s3://bucket` with an endpoint-qualified spelling of the same name), and
//! pass the catalog rows as the catalog holds them, each once.
//!
//! A base that is an ancestor of a collection store reads keys below the
//! store as tenant-named layouts. Two such readings are refused, as
//! Unattributed `AmbiguousCollectionLocation`: `data/tenants/{t}/{root}/…`
//! (whose tenant-named reading would bill a tenant called `tenants`), and a
//! key below a location a catalog row records, nested under the base. Any
//! other key below an unregistered store is read as the tenant-named layout
//! it matches: register every storage location.
//!
//! # Encoded keys
//!
//! A key is stored in the form the store's path layer gives it, and the two
//! storage stacks give it different forms:
//!
//! * **The leaf S3 and Azure backends encode once.** They build
//!   `object_store::path::Path::from(key)` for every get, put, delete and
//!   list. `Path::from` percent-encodes each segment: a fixed ASCII set
//!   (`\`, `{`, `^`, `}`, `%`, backtick, `]`, `"`, `>`, `[`, `~`, `<`, `#`,
//!   `|`, `\r`, `\n`, `*`, `?`), every non-ASCII byte, and a segment that is
//!   exactly `.` or `..`.
//! * **The leaf GCS backend stores the raw string.** It names objects itself.
//! * **The second stack encodes TWICE under a prefixed root.**
//!   `ProximaObjectStore::full_path` joins the store's base and the caller's
//!   path with `Path::from(format!("{base}/{path}"))`, on a path that is
//!   already encoded, so every `%` becomes `%25` whenever the base is not
//!   empty (under an empty base it encodes once). The server's reads go
//!   through the same wrapper, so this is consistent for the server; for a
//!   listing it is not.
//!
//! The listing can carry a plain, once-encoded, or twice-encoded tenant
//! segment, and a listing cannot tell which stack wrote a key: the raw GCS
//! path can contain literal percent escapes, and the prefixed object-store
//! adapter encodes already encoded paths again. Attribution considers all
//! three readings and, if more than one distinct admitted tenant is
//! possible, bills nobody: Unattributed, `AmbiguousTenantEncoding`. That
//! takes in every tenant id with a character the encoder escapes (a
//! non-ASCII id, `%`, `.`): such a tenant's tenant-named bytes are on the
//! operator's line. An id the encoder leaves alone reads one way. The graph
//! cold store, whose writer is known, is decoded at the depth it encodes
//! (once, twice under a prefixed base). Self-encoding layouts such as the
//! spill and MLflow identify their tenant without this extra decode.
//!
//! # Contract
//!
//! Pure: no I/O, no async, no clocks, no globals, no environment. The same
//! inputs give the same output, and the order of the rows and of the bases
//! never reaches it. Duplicate catalog identities and conflicting configured
//! roles are Unresolved. [`CatalogRead::Succeeded`] means the read
//! succeeded, nothing more: nothing here assumes the rows are a complete
//! inventory, which is why no outcome authorises a deletion.

use std::collections::{HashMap, HashSet};

use percent_encoding::percent_decode;
use proximadb_catalog::StoragePoolClass;
use proximadb_proto::proximadb_v1::Collection;
use proximadb_storage_common::storage_path::{
    CollectionRootKey, StoragePath, collection_of_index_persist_key, parse_event_log_key,
    strip_segment_prefix,
};
use proximadb_tenant::{CollectionOwner, collection_owner, validate_request_tenant};

use crate::cluster::partition_lease::PartitionLeaseStore;
use crate::cluster::writer_epoch;
use crate::core::stable_id::CollectionIdentity;
use crate::graph::cold_payload_store::ColdGraphRecordStore;
use crate::graph::cold_segment_store;
use crate::services::mlflow_artifact_s3;
use crate::services::record_store::parse_spill_partition_key;
use crate::services::spill_placement::spill_root_marker;
use crate::storage::persistence::write_ahead_log::manifest::{
    is_owner_file_key, parse_global_manifest_key,
};
use crate::storage::trait_components::path_resolver::{
    DrCollectionPath, DrPathBuilder, DrTenantSystemPath, has_empty_segment,
    typed_identity_from_storage_assignment,
};

// ─── The four states ──────────────────────────────────────────────────────

/// Who owns one object, and on what evidence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Attribution {
    /// A tenant owns the object.
    Tenant {
        tenant: String,
        evidence: TenantEvidence,
    },
    /// The server's own data.
    Operator { reason: OperatorReason },
    /// The scan established that no tenant owns the object. Goes on the
    /// operator's line.
    Unattributed { reason: UnattributedReason },
    /// A record the scan needed was unavailable. Stops billing from that scan.
    Unresolved { reason: UnresolvedReason },
}

impl Attribution {
    /// The tenant this attribution bills, if any.
    pub fn tenant_id(&self) -> Option<&str> {
        match self {
            Attribution::Tenant { tenant, .. } => Some(tenant),
            _ => None,
        }
    }

    /// `true` when the object belongs on the operator's line: the server's
    /// own data, or data the scan established no tenant owns.
    pub fn is_operator_line(&self) -> bool {
        matches!(
            self,
            Attribution::Operator { .. } | Attribution::Unattributed { .. }
        )
    }

    /// `true` when ownership could not be established and billing must stop
    /// for the scan.
    pub fn is_unresolved(&self) -> bool {
        matches!(self, Attribution::Unresolved { .. })
    }

    /// Whether a caller that found the object by listing may delete it on
    /// the strength of this attribution. Never: who pays for an object and
    /// whether it may be deleted are different questions. Attribution reads a
    /// listing and a best-effort catalog read, and neither proves an object
    /// is garbage — a live collection the read missed looks exactly like a
    /// dropped collection's leftover. Drop cleanup (TD-METERDIR-1 step 11)
    /// deletes only objects recorded at drop time as belonging to the
    /// dropped collection, never from a listing. The refusal says why.
    pub fn may_delete_from_listing(&self) -> Result<(), DeletionRefusal> {
        Err(match self {
            Attribution::Tenant { .. } | Attribution::Operator { .. } => DeletionRefusal::Owned,
            Attribution::Unattributed { .. } => DeletionRefusal::OwnershipUnverified,
            Attribution::Unresolved { .. } => DeletionRefusal::Unresolved,
        })
    }
}

/// Why [`Attribution::may_delete_from_listing`] refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeletionRefusal {
    /// A tenant or the server owns the object: deleting it is the owner's
    /// lifecycle (a drop, a retention policy), never a listing's.
    Owned,
    /// No owner was verified (a drop leftover among them). A listing cannot
    /// show that the object is garbage: only a record made at drop time can.
    OwnershipUnverified,
    /// The scan could not decide who owns the object.
    Unresolved,
}

/// Why a tenant owns an object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TenantEvidence {
    /// The key names the tenant: a layout whose builder is handed the tenant
    /// as the owner (tenant-system subtrees, the warehouse and record-store
    /// `data/{tenant}/…` roots, the spill, MLflow artifacts, a named
    /// tenant's graph).
    NamedInKey,
    /// A live catalog row claims the key's collection root and records this
    /// tenant as the collection's owner.
    ClaimedByCatalog {
        /// What names the claiming row: the `Collection.id` for a legacy
        /// root, the typed root for a typed one, the collection key an index
        /// file names.
        collection_id: String,
    },
}

/// Why an object is the server's own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OperatorReason {
    /// Under `_operator/`: the control plane, the io-trace sink, the warehouse trace.
    OperatorPrefix,
    /// `_operator/catalog/…`: the system catalog.
    SystemCatalog,
    /// `_syscat/…`: the fallback (native) catalog's own files.
    FallbackCatalog,
    /// `_operator/leases/…` (live) or `_catalog/leases/…` (declared): partition leases.
    PartitionLease,
    /// `_control/…`: the writer-epoch control log.
    ControlLog,
    /// The global WAL manifest's log, segments and checkpoint.
    GlobalManifest,
    /// The two root marker files of an object-store relational spill.
    SpillMarker,
    /// `auditlog/…` below the metadata base: the server's own record of who
    /// did what.
    AuditLog,
    /// `graph_collections.json` below the metadata base: the server's
    /// registry of every graph collection, every tenant's in one file.
    GraphRegistry,
    /// `access.lock` or `leader.lock`, the coordination lock a process takes
    /// in every local root it owns.
    CoordinationLock,
}

/// Why the scan established that no tenant owns an object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UnattributedReason {
    /// A collection root, legacy or typed, that no live collection claims,
    /// with the catalog read succeeded. Most likely what a dropped collection
    /// left behind, but a listing cannot prove it: the operator's line, and
    /// never deletable on this evidence ([`Attribution::may_delete_from_listing`]).
    DropLeftover,
    /// The key carries the placeholder the record store writes where no
    /// tenant was resolved (`data/default_tenant/…`). The placeholder is not
    /// a tenant, and nothing ties the object to one.
    NoTenantResolved,
    /// A key that reads two ways, as the typed root `accounts/{a}/{n}/{c}` of
    /// one collection and as the string-resolved account render
    /// `accounts/{account}/{tenant}/{namespace}/{collection}` with `{n}` as the
    /// tenant, which no live row claims on a catalog read that succeeded. It
    /// may be another tenant's data that only looks like a typed root, so it
    /// is billed to nobody. Names both readings.
    AmbiguousTypedRoot {
        /// The typed reading: the root as `DrCollectionPath::typed_root_prefix`
        /// emits it.
        typed_root: String,
        /// The string-resolved reading: the root as `DrCollectionPath::root_prefix`
        /// emits it for an account.
        account_render: String,
    },
    /// A live row claims the collection root, but the row's storage
    /// assignment records a different location than the one the key lies
    /// under. The object is not where that collection writes, so it is billed
    /// to nobody.
    CollectionLocationMismatch { collection_id: String },
    /// The key's tenant segment decodes to more than one admissible tenant,
    /// depending on how many times the writing stack encoded it (see
    /// "Encoded keys"). Billing never picks one.
    AmbiguousTenantEncoding,
    /// A graph payload key that reads both as a default-tenant graph and as a
    /// named tenant's graph.
    AmbiguousGraphScope,
    /// A key at a base that is an ancestor of a collection store: the key
    /// reads as a tenant-named layout and also as a collection root below a
    /// nested store (`data/tenants/{t}/{id}/…`, or a row's assignment nested
    /// under the base). Billing never picks one.
    AmbiguousCollectionLocation,
    /// A key under the index-persistence root, `{collection}/ivf.bin`. The
    /// root is keyed by collection id on the SST flush path and by an
    /// external collection's registry id (`ext_<32 hex>`) on the other;
    /// files written before 2026-12-04 by an external collection are keyed
    /// by its NAME, which is not validated, can equal a collection id, and is
    /// not scoped by tenant. The key cannot say which wrote it, so no such
    /// key is billed to a tenant, whatever the catalog says; the catalog is
    /// not consulted, and the outcome is the same on a failed read. Index
    /// files are small; the operator absorbs them.
    IndexPersistKeyAmbiguous,
    /// A live collection claims the root but records no owner: no tenant
    /// resolves the row, so its bytes are the operator's line.
    OwnerAbsent,
    /// A graph of the default tenant: its id stays bare and names no tenant.
    DefaultTenantGraph,
    /// The graph segment store packs every tenant's records into shared segments.
    GraphSegmentStore,
    /// A queue segment or sidecar: it names a topic and a partition, never a tenant.
    QueueObject,
    /// The key names no tenant and no collection root.
    KeyNamesNoTenant,
    /// A key shaped like a typed root at the top of its base,
    /// `accounts/{6}/{3}/{6}/…`, whose segments do not decode as ids. It is
    /// no collection root and names no tenant; the catalog is not consulted.
    TypedShapeWithoutIdentity,
    /// A segment of the shared document WAL (`document_wal/wal_{index:08}.log`):
    /// the documents of every collection the document surface created are in
    /// these files, whichever tenant's, and no key can split them. Not
    /// attributable per tenant; the operator's line until the layout changes
    /// or another source prices them.
    SharedDocumentWal,
    /// A segment of the shared observability WAL
    /// (`observability_wal/wal_{index:08}.log`): every trace is in these files
    /// and no key can split them. The operator's line, as above.
    SharedObservabilityWal,
}

/// What the scan needed and could not get.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UnresolvedReason {
    /// The catalog read the view was built from failed, and the key may be a
    /// collection root whose live owner only the catalog can confirm.
    CatalogReadFailed { error: String },
    /// A live row claims the root but its recorded owner signals name more
    /// than one tenant. No tenant may resolve such a row; the scan does not
    /// guess either.
    ConflictingOwners {
        /// What names the row: the `Collection.id`, or the collection key an
        /// index file names.
        collection_id: String,
        /// The tenants the signals name.
        tenants: Vec<String>,
    },
    /// Two catalog rows claim the same collection id or typed root: a
    /// corrupt catalog, which the scan cannot settle.
    DuplicateCollectionClaim { collection_id: String },
    /// Two bases configured on one directory under different roles read the
    /// key differently: a misconfigured root, which the scan cannot settle.
    ConflictingBaseRoles,
    /// A listing container without an Azure account (`az://container`) that
    /// matches configured bases of more than one account: no base can be
    /// chosen for the key.
    AmbiguousContainer,
    /// The key lies under no configured base in its container, so no rule
    /// was evaluated for it.
    NotUnderConfiguredRoot,
}

// ─── Inputs ───────────────────────────────────────────────────────────────

/// Whether the catalog read a [`CatalogView`] was built from succeeded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CatalogRead {
    /// The read succeeded. That is all it says: it does not claim the rows
    /// are a complete inventory, and nothing here relies on that. A root no
    /// row claims is billed to nobody (`DropLeftover`) and is never deletable
    /// on that evidence.
    Succeeded,
    /// The read failed: every key whose owner only the catalog can confirm
    /// is unresolved.
    Failed { error: String },
}

/// What the server writes under one configured base. Decides which shapes a
/// key there is read as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum BaseRole {
    /// A `storage_locations` entry: the directory whose direct children are
    /// collection roots (`{id}/…`, `tenants/{tenant}/{id}/…`, and the typed
    /// `accounts/{a}/{n}/{c}/…`). Tenant-system and operator prefixes may
    /// sit here too. Any other key here is a possible collection root, so
    /// the catalog read decides what it is.
    CollectionStore,
    /// The queue root (`PROXIMADB_QUEUE_ROOT`) or the queue object archive
    /// (`PROXIMADB_QUEUE_OBJECT_ARCHIVE`): `{topic}/{partition}/{segment}`.
    Queue,
    /// The global AXIS index persistence directory, separate from collection data.
    IndexPersistence,
    /// The local-volume WAL root (`wal_local_dir`, else `{data_dir}/wal`):
    /// `{collection_id}/wal/…` per collection
    /// (`WriteAheadLogDiskManager::collection_wal_url`), and the global
    /// manifest beside them. A collection's WAL is claimed by its id alone:
    /// the row records the storage location, never the WAL root, so there is
    /// no location to compare.
    CollectionWal,
    /// The relational spill root (`PROXIMADB_RELATIONAL_SPILL_URL`):
    /// `{tenant}/{collection}/spill-{seq}.parquet` and two marker files.
    RelationalSpill,
    /// The security audit log's storage (`security.audit.storage_backend`):
    /// one object per event (`audit_{timestamp}_{id}.jsonl`) or rotated local
    /// file (`audit_log_{timestamp}.jsonl`) directly under the base.
    AuditLog,
    /// Any other configured root, whose layouts are recognised by their
    /// shape alone: the warehouse root, the MLflow artifacts URL, the
    /// metadata URL, the control URL, the global manifest URL, the index
    /// trace sink URI, or the graph cold root.
    Other,
}

/// One configured object-store base, as the listing sees it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfiguredBase {
    /// The bucket or container, as the listing names it: `s3://bucket`,
    /// `az://container`, `gs://bucket`. One trailing `/` is tolerated; the
    /// scheme, DNS hosts (Azure accounts, R2 endpoints, HTTP/file hosts), an
    /// Azure container and a GCS bucket are folded to lower case, while an S3
    /// bucket and a path keep their case ([`normalize_container`]). An R2
    /// bucket carries its endpoint in its name
    /// (`s3://bucket@account.r2.cloudflarestorage.com`). That name is the
    /// engine's own: no storage stack opens it as a URL.
    pub container: String,
    /// This base's prefix inside the container, without surrounding slashes;
    /// empty for the container root.
    pub key_prefix: String,
    /// What the server writes here.
    pub role: BaseRole,
    /// Decoded URL path used by the object-store wrapper when different
    /// from the literal filesystem path.
    wrapper_prefix: Option<String>,
}

/// The container as the view stores it and as [`attribute`] compares it: one
/// trailing `/` off, except for a bare `scheme://`, which names no authority
/// (`file://` is the filesystem root). The one place the spellings of a
/// container are brought together.
///
/// A URL's scheme and DNS hosts (Azure storage accounts and Fabric hosts after
/// `@`, R2 endpoints after `@`, HTTP hosts, `file://` hosts) are folded to
/// lower case. So are an Azure container name and a GCS bucket name: those
/// are lower-case by the providers' rules (Microsoft Learn, container names:
/// "All letters in a container name must be lowercase"), so two spellings
/// that differ only in case can only be one container under two names. An S3
/// bucket name keeps its case, because S3-compatible and emulator stores are
/// case-sensitive, and `object_store` passes an opaque host as written. What
/// follows the authority keeps its case and its leading `/`.
pub fn normalize_container(container: &str) -> String {
    let container = match container.strip_suffix('/') {
        Some(authority) if !authority.ends_with(":/") => authority,
        _ => container,
    };
    let Some((scheme, rest)) = container.split_once("://") else {
        return proximadb_cache::canonical_location(container);
    };
    let scheme = scheme.to_ascii_lowercase();
    let (authority, path) = rest.split_once('/').unwrap_or((rest, ""));
    let (canonical_scheme, canonical_authority) = match scheme.as_str() {
        "s3" | "s3a" => {
            let auth = match authority.split_once('@') {
                Some((bucket, endpoint)) => {
                    format!("{bucket}@{}", endpoint.to_ascii_lowercase())
                }
                None => authority.to_string(),
            };
            ("s3", auth)
        }
        // An Azure container and a GCS bucket are lower-case by their
        // providers' rules, so their case folds with the scheme's: a
        // difference in case can only be one container under two names.
        "gs" | "gcs" => ("gs", authority.to_ascii_lowercase()),
        "az" | "azure" | "adl" | "adls" | "abfs" | "abfss" => {
            let auth = match authority.split_once('@') {
                Some((name, host)) => {
                    let host_lower = host.to_ascii_lowercase();
                    let account = azure_account_of_host(&host_lower).unwrap_or(host_lower);
                    format!("{}@{account}", name.to_ascii_lowercase())
                }
                None => authority.to_ascii_lowercase(),
            };
            ("az", auth)
        }
        "http" | "https" | "file" => (scheme.as_str(), authority.to_ascii_lowercase()),
        _ => (scheme.as_str(), authority.to_string()),
    };
    if path.is_empty() {
        format!("{canonical_scheme}://{canonical_authority}")
    } else {
        format!("{canonical_scheme}://{canonical_authority}/{path}")
    }
}

/// The storage account an Azure host names, as `MicrosoftAzureBuilder` reads
/// it (object_store 0.14.2, `azure/builder.rs:727-753`): the single label
/// before `.blob.core.windows.net`, `.dfs.core.windows.net`,
/// `.blob.fabric.microsoft.com` or `.dfs.fabric.microsoft.com`; or, for a
/// workspace's private endpoint (`{workspace}.z??.{dfs|blob|…}.fabric.microsoft.com`),
/// the two labels `{workspace}.{zone}`.
fn azure_account_of_host(host: &str) -> Option<String> {
    if let Some((account, suffix)) = host.split_once('.') {
        if matches!(
            suffix,
            "blob.core.windows.net"
                | "dfs.core.windows.net"
                | "blob.fabric.microsoft.com"
                | "dfs.fabric.microsoft.com"
        ) && !account.is_empty()
        {
            return Some(account.to_string());
        }
        // As the builder reads it, with no label boundary before `fabric`.
        if suffix.starts_with('z') && suffix.ends_with("fabric.microsoft.com") {
            let (zone, _) = suffix.split_once('.').unwrap_or((suffix, ""));
            if !account.is_empty() && !zone.is_empty() {
                return Some(format!("{account}.{zone}"));
            }
        }
    }
    None
}

fn container_matches(configured: &str, listed: &str) -> bool {
    if configured == listed {
        return true;
    }
    let bare = ["s3://", "az://"].into_iter().any(|scheme| {
        listed
            .strip_prefix(scheme)
            .is_some_and(|rest| !rest.is_empty() && !rest.contains(['/', '@']))
    });
    bare && configured
        .strip_prefix(listed)
        .is_some_and(|suffix| suffix.starts_with('@'))
}

/// What an `https` URL names, as `ObjectStoreScheme::parse` dispatches it
/// (object_store 0.14.2, `src/parse.rs:117-134`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HttpsCloud {
    /// Any other host: an `HttpStore` rooted at the URL before its path.
    Http,
    /// Amazon S3 or Cloudflare R2.
    S3,
    /// Azure Blob, Data Lake, or Fabric (`dfs`/`blob`).
    Azure,
}

fn https_cloud_url(url: &url::Url) -> Result<HttpsCloud, String> {
    let host = url
        .host_str()
        .filter(|host| !host.is_empty())
        .ok_or_else(|| "is not a URL the object-store crate opens: it names no host".to_string())?;
    if [
        "dfs.core.windows.net",
        "blob.core.windows.net",
        "dfs.fabric.microsoft.com",
        "blob.fabric.microsoft.com",
    ]
    .iter()
    .any(|suffix| host.ends_with(suffix))
    {
        return Ok(HttpsCloud::Azure);
    }
    if host.ends_with("amazonaws.com") || host.ends_with("r2.cloudflarestorage.com") {
        return Ok(HttpsCloud::S3);
    }
    Ok(HttpsCloud::Http)
}

/// First path segment, empty or not (`Url::path_segments().next()`).
fn first_segment(url: &url::Url) -> Option<&str> {
    url.path_segments().and_then(|mut segments| segments.next())
}

/// Path after the first segment (`strip_bucket` in `object_store::parse`).
fn after_first_segment(url: &url::Url) -> String {
    url.path()
        .strip_prefix('/')
        .and_then(|path| path.split_once('/'))
        .map(|(_, rest)| rest.to_string())
        .unwrap_or_default()
}

/// `AmazonS3Builder::parse_url` for an `https` host (object_store 0.14.2,
/// `aws/builder.rs:805-868`).
fn s3_https(url: &url::Url, host: &str) -> Result<(String, String), String> {
    let refused = || {
        format!(
            "is not a URL the object-store crate opens: `{host}` is not an S3 endpoint it reads"
        )
    };
    let labels: Vec<&str> = host.splitn(4, '.').collect();
    let (bucket_in_host, endpoint, strip_first) = match labels.as_slice() {
        // Path style: `s3.<region>.amazonaws.com` and dual-stack.
        ["s3", _, "amazonaws", "com"] => (None, None, true),
        ["s3", "dualstack", _, "amazonaws.com"] => (None, None, true),
        // Virtual hosted: `<bucket>.s3.amazonaws.com` and regional / dual-stack.
        [bucket, "s3", "amazonaws", "com"] if !bucket.is_empty() => {
            (Some(*bucket), None, host.starts_with("s3"))
        }
        [bucket, "s3", "dualstack", rest] if !bucket.is_empty() => {
            if !rest.ends_with(".amazonaws.com") {
                return Err(refused());
            }
            (Some(*bucket), None, host.starts_with("s3"))
        }
        [bucket, "s3", region, "amazonaws.com"] if !bucket.is_empty() && !region.is_empty() => {
            (Some(*bucket), None, host.starts_with("s3"))
        }
        // Cloudflare R2: `<account>.r2.cloudflarestorage.com` and jurisdictional.
        [account, "r2", "cloudflarestorage", "com"] if !account.is_empty() => (
            None,
            Some(format!("{account}.r2.cloudflarestorage.com")),
            true,
        ),
        [account, jurisdiction, "r2", "cloudflarestorage.com"]
            if !account.is_empty() && !jurisdiction.is_empty() =>
        {
            (
                None,
                Some(format!("{account}.{jurisdiction}.r2.cloudflarestorage.com")),
                true,
            )
        }
        _ => return Err(refused()),
    };
    let bucket = match bucket_in_host {
        Some(bucket) => bucket,
        // The builder's bucket is the first path segment, empty or not; empty,
        // it is no bucket, and the engine refuses the URL where the crate would
        // build a store with no bucket name.
        None => first_segment(url)
            .filter(|segment| !segment.is_empty())
            .ok_or_else(|| "names no bucket: an S3 endpoint is not a store".to_string())?,
    };
    let path = if strip_first {
        after_first_segment(url)
    } else {
        url.path()
            .strip_prefix('/')
            .unwrap_or_else(|| url.path())
            .to_string()
    };
    let container = match endpoint {
        Some(endpoint) => format!("s3://{bucket}@{endpoint}"),
        None => format!("s3://{bucket}"),
    };
    Ok((container, path))
}

/// `MicrosoftAzureBuilder::parse_url` for an `https` host (object_store 0.14.2,
/// `azure/builder.rs:758-808`).
fn azure_https(url: &url::Url, host: &str) -> Result<(String, String), String> {
    let refused = || {
        format!(
            "is not a URL the object-store crate opens: `{host}` is not an Azure endpoint it reads"
        )
    };
    let validate = |name: &str| {
        if name.is_empty() || name.contains('.') {
            Err(refused())
        } else {
            Ok(name.to_string())
        }
    };
    let raw_container = first_segment(url)
        .filter(|segment| !segment.is_empty())
        .ok_or_else(|| {
            "names no container: the server would take it from AZURE_CONTAINER_NAME, \
             which a URL does not carry"
                .to_string()
        })?;
    let (account, container) = match host.split_once('.') {
        // Workspace private link: `{workspace}.z??.{dfs|blob}.fabric.microsoft.com`.
        Some((workspace, rest))
            if !workspace.is_empty()
                && rest.starts_with('z')
                && (rest.ends_with(".dfs.fabric.microsoft.com")
                    || rest.ends_with(".blob.fabric.microsoft.com")) =>
        {
            let (zone, _) = rest.split_once('.').unwrap_or((rest, ""));
            (format!("{workspace}.{zone}"), validate(raw_container)?)
        }
        Some((account, "dfs.core.windows.net" | "blob.core.windows.net")) => {
            (validate(account)?, validate(raw_container)?)
        }
        Some((account, "dfs.fabric.microsoft.com" | "blob.fabric.microsoft.com")) => {
            // Fabric workspace names may contain dots (`azure/builder.rs:803`).
            (validate(account)?, raw_container.to_string())
        }
        _ => return Err(refused()),
    };
    Ok((
        format!("az://{container}@{account}"),
        after_first_segment(url),
    ))
}

impl ConfiguredBase {
    /// Normalize the two strings: the container through
    /// [`normalize_container`], all surrounding slashes off the prefix.
    pub fn new(
        container: impl Into<String>,
        key_prefix: impl Into<String>,
        role: BaseRole,
    ) -> Self {
        let container = normalize_container(&container.into());
        let key_prefix = key_prefix.into().trim_matches('/').to_string();
        Self {
            container,
            key_prefix,
            role,
            wrapper_prefix: None,
        }
    }

    /// Split an object-store URL the way a listing sees it.
    ///
    /// * `Ok(None)` when `url` names no location: a bare local path (no
    ///   `scheme://` and not `file:/`), or a bare scheme with neither
    ///   authority nor path (`s3://`, `file://`, `file:///`, `file:/`).
    /// * `Err(reason)` when the object-store crate's own URL parser or builder
    ///   refuses the URL (object_store 0.14.2: `parse.rs`, `aws/builder.rs`,
    ///   `azure/builder.rs`, `gcp/builder.rs`), and when a provider's `https`
    ///   URL names no bucket or container: an endpoint alone
    ///   (`https://s3.us-west-2.amazonaws.com`, `https://account.blob.core.windows.net`,
    ///   a Fabric one with no workspace), or a path-style S3 URL whose first
    ///   path segment is empty (the crate reads an empty bucket name there).
    ///   No directory is named, and the server would take the container from
    ///   its environment. (The Azure builder alone accepts a Fabric URL with
    ///   no workspace and leaves the container unset, `azure_test_parse_url`;
    ///   the engine does not.)
    /// * `Ok(Some(base))` otherwise, with query strings, fragments, userinfo
    ///   and ports stripped where the crate ignores them.
    ///
    /// The container of the base is the engine's name, not always a URL: for
    /// an R2 URL it is `s3://bucket@account.r2.cloudflarestorage.com`, and for
    /// `az://container@account` with a bare account it stays as written. No
    /// storage stack opens either as a URL (see the module docs).
    pub fn read_url(url: &str, role: BaseRole) -> Result<Option<Self>, String> {
        let is_file_one_slash = url
            .get(..6)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("file:/"));
        if !url.contains("://") && !is_file_one_slash {
            return Ok(None);
        }
        if url.starts_with("://") {
            return Ok(None);
        }
        let parsed =
            url::Url::parse(url).map_err(|error| format!("does not parse as a URL: {error}"))?;
        let scheme = parsed.scheme();
        let path = parsed.path();
        if scheme == "file" && parsed.host_str().is_none() {
            if path.is_empty() || path == "/" {
                return Ok(None);
            }
            let mut base = Self::new("file://", path, role);
            base.wrapper_prefix = object_store::path::Path::from_url_path(path)
                .ok()
                .map(|path| path.to_string())
                .filter(|path| path != &base.key_prefix);
            return Ok(Some(base));
        }

        let refused = |what: &str| format!("is not a URL the object-store crate opens: {what}");
        let require_host = || -> Result<Option<&str>, String> {
            match parsed.host_str().filter(|host| !host.is_empty()) {
                Some(host) => Ok(Some(host)),
                None if path.is_empty() || path == "/" => Ok(None),
                None => Err(refused("it names no bucket or container")),
            }
        };

        let (container, key_path, path_within_the_store): (String, String, Option<String>) =
            match scheme {
                "file" => match parsed.host_str().filter(|host| !host.is_empty()) {
                    Some(host) => (
                        format!("file://{host}"),
                        path.trim_start_matches('/').to_string(),
                        None,
                    ),
                    None => return Ok(None),
                },
                "s3" | "s3a" => {
                    let Some(bucket) = require_host()? else {
                        return Ok(None);
                    };
                    (
                        format!("s3://{bucket}"),
                        path.trim_start_matches('/').to_string(),
                        None,
                    )
                }
                "gs" | "gcs" => {
                    let Some(bucket) = require_host()? else {
                        return Ok(None);
                    };
                    (
                        format!("gs://{bucket}"),
                        path.trim_start_matches('/').to_string(),
                        None,
                    )
                }
                "adl" | "azure" => {
                    let Some(container) = require_host()? else {
                        return Ok(None);
                    };
                    if container.contains('.') {
                        return Err(refused(&format!("`{container}` is no container name")));
                    }
                    (
                        format!("az://{container}"),
                        path.trim_start_matches('/').to_string(),
                        None,
                    )
                }
                "az" | "adls" | "abfs" | "abfss" => {
                    let Some(host) = require_host()? else {
                        return Ok(None);
                    };
                    let container = if parsed.username().is_empty() {
                        if host.contains('.') {
                            return Err(refused(&format!("`{host}` is no container name")));
                        }
                        format!("az://{host}")
                    } else {
                        let name = parsed.username();
                        if name.contains('.') {
                            return Err(refused(&format!("`{name}` is no container name")));
                        }
                        let host_lower = host.to_ascii_lowercase();
                        let account = if scheme == "az" && !host_lower.contains('.') {
                            // Canonical engine spelling (`az://container@account`).
                            host_lower
                        } else {
                            azure_account_of_host(&host_lower).ok_or_else(|| {
                                refused(&format!("`{host}` names no account it reads"))
                            })?
                        };
                        format!("az://{name}@{account}")
                    };
                    (container, path.trim_start_matches('/').to_string(), None)
                }
                "https" => {
                    let Some(host) = require_host()? else {
                        return Ok(None);
                    };
                    match https_cloud_url(&parsed)? {
                        HttpsCloud::Http => (
                            parsed[..url::Position::BeforePath].to_string(),
                            path.trim_start_matches('/').to_string(),
                            None,
                        ),
                        HttpsCloud::S3 => {
                            let (container, key_path) = s3_https(&parsed, host)?;
                            (container, key_path.clone(), Some(key_path))
                        }
                        HttpsCloud::Azure => {
                            let (container, key_path) = azure_https(&parsed, host)?;
                            (container, key_path.clone(), Some(key_path))
                        }
                    }
                }
                "http" => {
                    let Some(_) = require_host()? else {
                        return Ok(None);
                    };
                    (
                        parsed[..url::Position::BeforePath].to_string(),
                        path.trim_start_matches('/').to_string(),
                        None,
                    )
                }
                // Any other scheme (`memory://`, custom schemes): kept as
                // configured so the listing reports what the store says of it.
                _ => {
                    let host = parsed.host_str().unwrap_or("");
                    let trimmed_path = path.trim_start_matches('/');
                    if host.is_empty() && trimmed_path.is_empty() {
                        return Ok(None);
                    }
                    (format!("{scheme}://{host}"), trimmed_path.to_string(), None)
                }
            };
        let mut base = Self::new(container, key_path, role);
        let path_of_the_url = path_within_the_store
            .map_or_else(|| Some(path.to_string()), |path| Some(format!("/{path}")));
        base.wrapper_prefix = path_of_the_url
            .as_deref()
            .and_then(|path| object_store::path::Path::from_url_path(path).ok())
            .map(|path| path.to_string())
            .filter(|path| path != &base.key_prefix);
        Ok(Some(base))
    }

    /// [`Self::read_url`] without the reason: `None` when the URL names no
    /// location and when the object-store crate refuses it.
    pub fn from_url(url: &str, role: BaseRole) -> Option<Self> {
        Self::read_url(url, role).ok().flatten()
    }

    fn physical_prefixes(&self) -> Vec<String> {
        let prefix = self.key_prefix.trim_matches('/');
        let once = object_store::path::Path::from(prefix).to_string();
        let twice = object_store::path::Path::from(once.as_str()).to_string();
        let wrapper = self.wrapper_prefix.clone().or_else(|| {
            object_store::path::Path::from_url_path(prefix)
                .ok()
                .map(|path| path.to_string())
        });
        let mut physical_prefixes = vec![prefix.to_string(), once];
        if normalize_container(&self.container) != "file://" {
            physical_prefixes.push(twice);
        }
        if let Some(decoded_prefix) = wrapper {
            physical_prefixes
                .push(object_store::path::Path::from(decoded_prefix.as_str()).to_string());
            physical_prefixes.push(decoded_prefix);
        }
        physical_prefixes
    }
}

// ─── The catalog view ─────────────────────────────────────────────────────

/// Everything the engine needs from the catalog, built once per scan.
///
/// Holds, per configured base, its container, prefix and role, and the
/// collection roots the catalog rows claim: legacy roots by collection id,
/// typed roots by the prefix the builder emits; an index-persistence key is
/// resolved through the legacy map, by collection id. Also whether the
/// catalog read succeeded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogView {
    catalog_read: CatalogRead,
    /// Sorted by container, then longest key prefix first, so the first
    /// match is the most specific base.
    bases: Vec<BaseIndex>,
    /// `Collection.id` → the owner its row records.
    legacy: HashMap<String, CatalogClaim>,
    /// Typed root, as `DrCollectionPath::typed_root_prefix` emits it → owner.
    typed: HashMap<String, CatalogClaim>,
    /// Every location a row's storage assignment records, as
    /// (container, key prefix): what tells a nested collection store apart.
    assignments: HashSet<(String, String)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct BaseIndex {
    container: String,
    key_prefix: String,
    role: BaseRole,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CollectionLocation {
    container: String,
    key_prefixes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CatalogClaim {
    Unique {
        collection_id: String,
        owner: CollectionOwner,
        location: Option<CollectionLocation>,
    },
    Duplicate,
}

/// Record one row's claim. The same row listed twice (same id, owner and
/// location) is one claim; two different rows on one key are a corrupt
/// catalog.
fn record_claim(claims: &mut HashMap<String, CatalogClaim>, key: String, claim: CatalogClaim) {
    claims
        .entry(key)
        .and_modify(|existing| {
            if *existing != claim {
                *existing = CatalogClaim::Duplicate;
            }
        })
        .or_insert(claim);
}

impl CatalogView {
    /// Build the view from the configured bases, the catalog's collection
    /// rows and the outcome of the read that produced them. Pure.
    ///
    /// A row contributes its legacy root under its `id`, its typed root when
    /// its storage assignment carries the typed triple (registered whether or
    /// not `PROXIMADB_TYPED_PATHS` is on: a restart can flip which layout is
    /// written, so both can hold objects). Its owner is whatever
    /// [`proximadb_tenant::collection_owner`] reads off it. Bases with the same
    /// location preserve distinct writer roles. Duplicate catalog claims
    /// remain unresolved. Nothing else is needed: the view is built the same
    /// way in tests and in production.
    pub fn build(
        bases: &[ConfiguredBase],
        rows: &[Collection],
        catalog_read: CatalogRead,
    ) -> CatalogView {
        let mut view = CatalogView {
            catalog_read,
            bases: Vec::with_capacity(bases.len()),
            legacy: HashMap::new(),
            typed: HashMap::new(),
            assignments: HashSet::new(),
        };
        for base in bases {
            let container = normalize_container(&base.container);
            for key_prefix in base.physical_prefixes() {
                let index = BaseIndex {
                    container: container.clone(),
                    key_prefix,
                    role: base.role,
                };
                if !view.bases.contains(&index) {
                    view.bases.push(index);
                }
            }
        }
        // Longest prefix first within a container, and a final tie-break on
        // the prefix text, so the order of the input never reaches the view.
        view.bases.sort_by(|a, b| {
            a.container
                .cmp(&b.container)
                .then(b.key_prefix.len().cmp(&a.key_prefix.len()))
                .then(a.key_prefix.cmp(&b.key_prefix))
                .then(a.role.cmp(&b.role))
        });
        for row in rows {
            let claim = CatalogClaim::Unique {
                collection_id: row.id.clone(),
                owner: collection_owner(row),
                location: row.storage_assignment.as_ref().and_then(|assignment| {
                    let base = ConfiguredBase::from_url(
                        &assignment.base_location,
                        BaseRole::CollectionStore,
                    )?;
                    Some(CollectionLocation {
                        key_prefixes: base.physical_prefixes(),
                        container: base.container,
                    })
                }),
            };
            if let CatalogClaim::Unique {
                location: Some(location),
                ..
            } = &claim
            {
                for prefix in &location.key_prefixes {
                    view.assignments
                        .insert((location.container.clone(), prefix.clone()));
                }
            }
            if !row.id.is_empty() {
                record_claim(&mut view.legacy, row.id.clone(), claim.clone());
            }
            if let Some(identity) =
                typed_identity_from_storage_assignment(row.storage_assignment.as_ref())
                && let Some(root) =
                    DrPathBuilder::build_from_identity(identity, StoragePoolClass::default())
                        .typed_root_prefix()
            {
                record_claim(&mut view.typed, root, claim);
            }
        }
        view
    }

    /// The outcome of the catalog read this view was built from.
    pub fn catalog_read(&self) -> &CatalogRead {
        &self.catalog_read
    }

    /// The most specific configured base `key` lies under in `container`,
    /// and the key relative to it. `None` when no base of that container
    /// covers the key.
    fn base_for<'a>(&'a self, container: &str, key: &'a str) -> Option<(&'a BaseIndex, &'a str)> {
        let container = normalize_container(container);
        self.bases
            .iter()
            .filter(|base| container_matches(&base.container, &container))
            .filter_map(|base| {
                if base.key_prefix.is_empty() {
                    return Some((base, key));
                }
                strip_segment_prefix(key, &base.key_prefix).map(|rel| (base, rel))
            })
            .max_by_key(|(base, _)| base.key_prefix.len())
    }

    /// `true` when a tenant-named key at this base also reads as a collection
    /// root below a nested collection store: the common
    /// `data/tenants/{t}/{id}/…` shape at a parent of the store (whose
    /// tenant-named reading would bill a tenant called `tenants`), or a key
    /// below a location a catalog row's storage assignment records, nested
    /// under this base.
    fn has_competing_collection_layout(&self, base: &BaseIndex, rel: &str) -> bool {
        if let Some(below) = rel.strip_prefix("data/tenants/")
            && let Some((_, suffix)) = below.split_once('/')
            && (collection_root(BaseRole::CollectionStore, suffix, self).is_some()
                || parse_event_log_key(suffix).is_some())
        {
            return true;
        }
        rel.match_indices('/').any(|(end, _)| {
            let (parent, remaining) = (&rel[..end], &rel[end + 1..]);
            if collection_root(BaseRole::CollectionStore, remaining, self).is_none()
                && parse_event_log_key(remaining).is_none()
            {
                return false;
            }
            let prefix = if base.key_prefix.is_empty() {
                parent.to_string()
            } else {
                format!("{}/{parent}", base.key_prefix)
            };
            self.assignments.contains(&(base.container.clone(), prefix))
        })
    }

    /// Decide a collection root the catalog may claim. `collection_id` names
    /// the claiming row in the evidence.
    fn claim(&self, root: CollectionRootRef<'_>, base: &BaseIndex) -> Attribution {
        if let CatalogRead::Failed { error } = &self.catalog_read {
            return Attribution::Unresolved {
                reason: UnresolvedReason::CatalogReadFailed {
                    error: error.clone(),
                },
            };
        }
        match root {
            CollectionRootRef::Typed {
                identity,
                parent,
                account_render_collection,
            } => {
                let typed_root =
                    DrPathBuilder::build_from_identity(identity, StoragePoolClass::default())
                        .typed_root_prefix()
                        .unwrap_or_default();
                if let Some(collection) = account_render_collection {
                    let (account, tenant, namespace) = identity.path_segments();
                    let account_render = DrPathBuilder::build_from_parts_with_account(
                        Some(&account),
                        &tenant,
                        &namespace,
                        collection,
                        StoragePoolClass::default(),
                    );
                    // Two readings and no claiming row: the scan has
                    // established that no tenant owns the key, which may be
                    // another tenant's data that only looks like a typed
                    // root. Never a drop leftover. A claiming row is the
                    // evidence, and the second segment a coincidence.
                    if let Ok(account_render) = account_render
                        && !self.typed.contains_key(&typed_root)
                    {
                        return unattributed_key(UnattributedReason::AmbiguousTypedRoot {
                            typed_root,
                            account_render: account_render.root_prefix(),
                        });
                    }
                }
                let claim = self.typed.get(&typed_root);
                // The row that claims the typed root also claims its id: a
                // second row with that id is a corrupt catalog.
                if let Some(CatalogClaim::Unique { collection_id, .. }) = claim
                    && let Some(CatalogClaim::Duplicate) = self.legacy.get(collection_id)
                {
                    return Attribution::Unresolved {
                        reason: UnresolvedReason::DuplicateCollectionClaim {
                            collection_id: collection_id.clone(),
                        },
                    };
                }
                Self::decide(claim, &typed_root, Some((base, parent)))
            }
            CollectionRootRef::LegacyId {
                collection_id,
                parent,
            } => Self::decide(
                self.legacy.get(collection_id),
                collection_id,
                Some((base, parent)),
            ),
        }
    }

    /// A collection's WAL under the local-volume WAL root: the catalog by id,
    /// with no location to compare (see [`BaseRole::CollectionWal`]).
    fn claim_wal(&self, collection_id: &str) -> Attribution {
        if let CatalogRead::Failed { error } = &self.catalog_read {
            return Attribution::Unresolved {
                reason: UnresolvedReason::CatalogReadFailed {
                    error: error.clone(),
                },
            };
        }
        Self::decide(self.legacy.get(collection_id), collection_id, None)
    }

    fn decide(
        claim: Option<&CatalogClaim>,
        collection_id: &str,
        scope: Option<(&BaseIndex, &str)>,
    ) -> Attribution {
        // No live row claims the root, on a read that succeeded: most likely
        // a dropped collection's leftover. Billed to nobody, and never
        // deletable on this evidence (`may_delete_from_listing`).
        let Some(claim) = claim else {
            return unattributed_key(UnattributedReason::DropLeftover);
        };
        let CatalogClaim::Unique {
            owner, location, ..
        } = claim
        else {
            return Attribution::Unresolved {
                reason: UnresolvedReason::DuplicateCollectionClaim {
                    collection_id: collection_id.to_string(),
                },
            };
        };
        // The row records where the collection writes; an object of that id
        // anywhere else is not that collection's. A row that records no
        // location it can be checked against keeps its claim at a collection
        // store, for ids are unique, and nowhere else: at a base of another
        // role nothing places the collection there.
        if let Some((base, parent)) = scope {
            let parent = parent.trim_end_matches('/');
            let here = match location.as_ref() {
                Some(location) => {
                    location.container == base.container
                        && location.key_prefixes.iter().any(|prefix| {
                            if base.key_prefix.is_empty() {
                                prefix == parent
                            } else {
                                strip_segment_prefix(prefix, &base.key_prefix) == Some(parent)
                            }
                        })
                }
                None => base.role == BaseRole::CollectionStore,
            };
            if !here {
                return unattributed_key(UnattributedReason::CollectionLocationMismatch {
                    collection_id: collection_id.to_string(),
                });
            }
        }
        match owner {
            CollectionOwner::Tenant(tenant) => Attribution::Tenant {
                tenant: tenant.clone(),
                evidence: TenantEvidence::ClaimedByCatalog {
                    collection_id: collection_id.to_string(),
                },
            },
            CollectionOwner::Unattributed => Attribution::Unattributed {
                reason: UnattributedReason::OwnerAbsent,
            },
            CollectionOwner::Conflicting(tenants) => Attribution::Unresolved {
                reason: UnresolvedReason::ConflictingOwners {
                    collection_id: collection_id.to_string(),
                    tenants: tenants.clone(),
                },
            },
        }
    }
}

/// A collection root the catalog may claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CollectionRootRef<'a> {
    Typed {
        identity: CollectionIdentity,
        parent: &'a str,
        /// `Some` when the key also reads as the string-resolved account
        /// render: the typed root is at the top of the base and a fourth
        /// segment follows. The value is that fourth segment, the collection
        /// of the account reading (its tenant is the typed root's second
        /// segment).
        account_render_collection: Option<&'a str>,
    },
    LegacyId {
        collection_id: &'a str,
        parent: &'a str,
    },
}

// ─── The engine ───────────────────────────────────────────────────────────

/// Attribute one object.
///
/// `container` is the bucket or container as the listing names it and `key`
/// the object's key inside it. Pure; see the module docs for the rules.
///
/// A bare listing container (`az://container`, `s3://bucket`) is unresolved
/// (`AmbiguousContainer`) as soon as one base names that container with what
/// the bare spelling leaves to the server's environment: an Azure account or
/// a custom S3 endpoint (`s3://bucket@account.r2.cloudflarestorage.com`).
pub fn attribute(container: &str, key: &str, view: &CatalogView) -> Attribution {
    let listed = normalize_container(container);
    if (listed.starts_with("az://") || listed.starts_with("s3://"))
        && !listed.contains('@')
        && view
            .bases
            .iter()
            .any(|base| base.container != listed && container_matches(&base.container, &listed))
    {
        return Attribution::Unresolved {
            reason: UnresolvedReason::AmbiguousContainer,
        };
    }
    let Some((base, rel)) = view.base_for(container, key) else {
        return Attribution::Unresolved {
            reason: UnresolvedReason::NotUnderConfiguredRoot,
        };
    };
    let mut decision = None;
    let mut collection_store = false;
    for candidate in &view.bases {
        if !container_matches(&candidate.container, &listed)
            || candidate.key_prefix != base.key_prefix
        {
            continue;
        }
        collection_store |= candidate.role == BaseRole::CollectionStore;
        let attribution = attribute_in_base(candidate, rel, view);
        // A base whose role reads nothing here does not compete.
        if attribution == rule_four(candidate.role, view) {
            continue;
        }
        if decision
            .as_ref()
            .is_some_and(|earlier| earlier != &attribution)
        {
            return Attribution::Unresolved {
                reason: UnresolvedReason::ConflictingBaseRoles,
            };
        }
        decision = Some(attribution);
    }
    decision.unwrap_or_else(|| {
        rule_four(
            if collection_store {
                BaseRole::CollectionStore
            } else {
                base.role
            },
            view,
        )
    })
}

/// The tenant a key names, ignoring what the server claims for itself.
///
/// Reads the layouts whose builder is handed a tenant as the owner, and the
/// lease log, which names a tenant although it belongs to the server
/// ([`attribute`] settles that one in step 1). A typed-shaped key names no
/// tenant here. `None` when the key names no valid tenant.
pub fn tenant_named_in_key(rel: &str) -> Option<String> {
    match tenant_segment_attribution(tenant_key_segment(rel)?) {
        Attribution::Tenant { tenant, .. } => Some(tenant),
        _ => None,
    }
}

fn tenant_key_segment(rel: &str) -> Option<&str> {
    if has_empty_segment(rel) {
        return None;
    }
    if let Some(root) = DrTenantSystemPath::parse_tenant_root(rel) {
        return Some(root.tenant_id);
    }
    PartitionLeaseStore::parse_log_key(&PartitionLeaseStore::operator_rooted_prefix(), rel)
        .map(|lease| lease.tenant_id)
}

fn attribute_in_base(base: &BaseIndex, rel: &str, view: &CatalogView) -> Attribution {
    let role = base.role;
    let is_local = base.container == "file://";
    let prefixed = !base.key_prefix.is_empty();
    // The base itself: no layout reads it. That is rule four's question, not
    // a finding.
    if rel.is_empty() {
        return rule_four(role, view);
    }
    // The raw GCS writer can preserve the separator after a trailing slash.
    if role == BaseRole::CollectionStore
        && let Some(log) = parse_event_log_key(rel)
    {
        let relative = rel.strip_prefix('/').unwrap_or(rel);
        let parent = StoragePath::split_tenant_prefix(relative)
            .map_or("", |(_, below)| &relative[..relative.len() - below.len()]);
        return view.claim(
            CollectionRootRef::LegacyId {
                collection_id: log.collection_id,
                parent,
            },
            base,
        );
    }
    if has_empty_segment(rel) {
        return rule_four(role, view);
    }
    // This configured root belongs to one writer. Other writers' prefixes
    // can be valid tenant names in its partition layout.
    if role == BaseRole::RelationalSpill {
        if spill_root_marker(rel).is_some() {
            return Attribution::Operator {
                reason: OperatorReason::SpillMarker,
            };
        }
        if let Some(partition) = parse_spill_partition_key(rel)
            && admitted_tenant(&partition.tenant_id).is_some()
            && crate::services::record_spill::is_physical_spill_key(partition.rest)
        {
            return named(&partition.tenant_id);
        }
        return rule_four(role, view);
    }
    if role == BaseRole::Queue {
        return if proximadb_queue::layout::parse_segment_key(rel).is_some() {
            unattributed_key(UnattributedReason::QueueObject)
        } else {
            rule_four(role, view)
        };
    }
    // The index-persistence root: collection ids, external registry ids and
    // pre-change external names share one key space, so the key names
    // nobody, and the catalog is not consulted (see `IndexPersistKeyAmbiguous`).
    if role == BaseRole::IndexPersistence {
        return if collection_of_index_persist_key(rel).is_some() {
            unattributed_key(UnattributedReason::IndexPersistKeyAmbiguous)
        } else {
            rule_four(role, view)
        };
    }
    // The security audit log's storage: one object per event (object store) or
    // rotated JSONL file (local directory), directly under the base. Anything
    // else returns rule four so a shared directory falls through to its other
    // role without conflict.
    if role == BaseRole::AuditLog {
        return if crate::audit::storage::is_audit_storage_key(rel) {
            Attribution::Operator {
                reason: OperatorReason::AuditLog,
            }
        } else {
            rule_four(role, view)
        };
    }
    // 1. The server's own prefixes, most specific reason first.
    if let Some(reason) = operator_reason(rel, is_local) {
        return Attribution::Operator { reason };
    }
    // The local-volume WAL root: `{collection_id}/wal/…`, by id alone.
    if role == BaseRole::CollectionWal {
        return match rel.split_once('/') {
            Some((collection_id, rest))
                if rest.starts_with("wal/")
                    && (view.legacy.contains_key(collection_id)
                        || looks_like_collection_id(collection_id)) =>
            {
                view.claim_wal(collection_id)
            }
            _ => rule_four(role, view),
        };
    }
    // A scan of an ancestor may see a nested collection writer as a generic
    // DrPath key. Its namespace and table slots can contain the same IDs.
    // The other reading is a collection root, which only the catalog
    // settles: on a failed read the key is unresolved.
    if tenant_key_segment(rel).is_some() && view.has_competing_collection_layout(base, rel) {
        return match view.catalog_read() {
            CatalogRead::Failed { error } => Attribution::Unresolved {
                reason: UnresolvedReason::CatalogReadFailed {
                    error: error.clone(),
                },
            },
            CatalogRead::Succeeded => {
                unattributed_key(UnattributedReason::AmbiguousCollectionLocation)
            }
        };
    }
    // 2. What the key alone settles.
    if let Some(attribution) = key_settled(rel, prefixed) {
        return attribution;
    }
    // 3. Collection roots, through the catalog.
    if let Some(root) = collection_root(role, rel, view) {
        return view.claim(root, base);
    }
    // A key shaped like a typed root at the top of its base whose segments
    // do not decode as ids (`collection_root` skipped it for that reason).
    // No collection root and no tenant: rule four's question, its own finding.
    if DrCollectionPath::parse_typed_root_prefix(rel).is_some() {
        return rule_four_finding(role, view, UnattributedReason::TypedShapeWithoutIdentity);
    }
    // 4. Nothing named it.
    rule_four(role, view)
}

/// Step 4: nothing named the key. At a collection store that is a question
/// the catalog answers — an unclaimed, non-id-shaped first segment may still
/// be a collection the scan could not rule on — so a failed read leaves it
/// unresolved. Elsewhere, and once the read succeeded, it names no tenant.
fn rule_four(role: BaseRole, view: &CatalogView) -> Attribution {
    rule_four_finding(role, view, UnattributedReason::KeyNamesNoTenant)
}

/// Rule four with the finding the caller has already made about the key.
fn rule_four_finding(
    role: BaseRole,
    view: &CatalogView,
    finding: UnattributedReason,
) -> Attribution {
    match (role, view.catalog_read()) {
        (BaseRole::CollectionStore | BaseRole::CollectionWal, CatalogRead::Failed { error }) => {
            Attribution::Unresolved {
                reason: UnresolvedReason::CatalogReadFailed {
                    error: error.clone(),
                },
            }
        }
        _ => Attribution::Unattributed { reason: finding },
    }
}

/// Step 1: the server's own prefixes.
fn operator_reason(rel: &str, is_local: bool) -> Option<OperatorReason> {
    // The coordination lock file, whatever base it is read under and first of
    // all: a data-directory base covers the write-buffer root, whose lock
    // would else be read as a tenant's (`data/write_buffer/access.lock`).
    if is_local
        && (!rel.contains('/')
            || rel.starts_with("write_buffer/")
            || rel.starts_with("data/write_buffer/"))
        && proximadb_runtime_common::file_lock::is_coordination_lock_key(rel)
    {
        return Some(OperatorReason::CoordinationLock);
    }
    // The graph collection registry: the server's own record.
    if crate::services::graph_collection::GraphCollectionService::is_registry_key(rel) {
        return Some(OperatorReason::GraphRegistry);
    }
    if DrPathBuilder::parse_system_catalog_subprefix(rel).is_some() {
        return Some(OperatorReason::SystemCatalog);
    }
    if strip_segment_prefix(rel, &PartitionLeaseStore::operator_rooted_prefix()).is_some()
        || DrPathBuilder::parse_partition_lease_prefix(rel).is_some()
    {
        return Some(OperatorReason::PartitionLease);
    }
    if DrPathBuilder::parse_operator_subprefix(rel).is_some() {
        return Some(OperatorReason::OperatorPrefix);
    }
    if writer_epoch::is_control_log_key(rel) {
        return Some(OperatorReason::ControlLog);
    }
    // The fallback (native) catalog's own files: `_syscat/…` and the
    // name-keyed `metadata/…`.
    // The audit log: the server's own record.
    if crate::storage::engines::eventlog::is_audit_log_key(rel) {
        return Some(OperatorReason::AuditLog);
    }
    if proximadb_catalog::native::is_native_catalog_key(rel) {
        return Some(OperatorReason::FallbackCatalog);
    }
    // A manifest's objects lie in the folder its directory's id names (TD-WAL-8).
    let in_its_folder = rel
        .split_once('/')
        .filter(|(folder, _)| uuid::Uuid::parse_str(folder).is_ok())
        .map_or(rel, |(_, name)| name);
    if parse_global_manifest_key(in_its_folder).is_some() || is_owner_file_key(rel) {
        return Some(OperatorReason::GlobalManifest);
    }
    if spill_root_marker(rel).is_some() {
        return Some(OperatorReason::SpillMarker);
    }
    None
}

/// Step 2: what the key alone settles.
fn key_settled(rel: &str, prefixed: bool) -> Option<Attribution> {
    // Shared WAL segments, at whatever base the builders put them: the
    // documents of every collection the document surface created, or every
    // trace, in one directory of files. No key can split them, and the
    // catalog cannot either.
    if crate::storage::document::service::is_document_wal_key(rel) {
        return Some(Attribution::Unattributed {
            reason: UnattributedReason::SharedDocumentWal,
        });
    }
    if crate::observability::storage::is_observability_wal_key(rel) {
        return Some(Attribution::Unattributed {
            reason: UnattributedReason::SharedObservabilityWal,
        });
    }
    // The graph engine's own storage: a named tenant's graph is the
    // tenant's; the default tenant's, with a bare id, names none. Same two
    // outcomes as the cold payload store.
    if let Some(graph) = proximadb_orion_engine::persistence::parse_graph_storage_key(rel) {
        return Some(
            match crate::graph::unscoped_graph_id(graph.scoped_graph_id) {
                Some((Some(tenant), _)) => tenant_segment_attribution(tenant),
                Some((None, _)) => Attribution::Unattributed {
                    reason: UnattributedReason::DefaultTenantGraph,
                },
                None => Attribution::Unattributed {
                    reason: UnattributedReason::KeyNamesNoTenant,
                },
            },
        );
    }
    // Graph cold storage, the most specific prefix first.
    if cold_segment_store::is_segment_store_key(rel) {
        return Some(Attribution::Unattributed {
            reason: UnattributedReason::GraphSegmentStore,
        });
    }
    if ColdGraphRecordStore::key_has_ambiguous_scope(rel) {
        return Some(unattributed_key(UnattributedReason::AmbiguousGraphScope));
    }
    if let Some(key) = ColdGraphRecordStore::parse_key(rel) {
        return Some(match key.tenant_id {
            Some(tenant) => cold_graph_tenant(tenant, prefixed),
            None => unattributed_key(UnattributedReason::DefaultTenantGraph),
        });
    }
    // Under `graph-cold/` but not a key the store could have written.
    if ColdGraphRecordStore::is_key(rel) {
        return Some(Attribution::Unattributed {
            reason: UnattributedReason::KeyNamesNoTenant,
        });
    }
    // MLflow artifacts.
    if let Some((tenant, _)) = mlflow_artifact_s3::parse_artifact_tenant_prefix(rel)
        && admitted_tenant(&tenant).is_some()
    {
        return Some(named(&tenant));
    }
    // A tenant the key names outright — except the record store's
    // stand-in id for "no tenant was resolved", which is not a tenant.
    tenant_key_segment(rel).map(|segment| match tenant_segment_attribution(segment) {
        Attribution::Tenant { tenant, .. }
            if crate::services::record_store::is_no_tenant_placeholder(&tenant)
                && DrTenantSystemPath::parse_tenant_root(rel).is_some_and(|root| {
                    root.account_id.is_none()
                        && !matches!(
                            root.rest.split('/').next(),
                            Some("_metering" | "_trace" | "_cache")
                        )
                }) =>
        {
            unattributed_key(UnattributedReason::NoTenantResolved)
        }
        outcome => outcome,
    })
}

/// Step 3: the collection roots the catalog may claim.
fn collection_root<'a>(
    role: BaseRole,
    rel: &'a str,
    view: &CatalogView,
) -> Option<CollectionRootRef<'a>> {
    // A typed root below a tenant root, `tenants/{t}/accounts/{a}/{n}/{c}/…`,
    // reads one way.
    let typed_below_tenant = |key: &str| {
        DrCollectionPath::parse_typed_root_prefix(key)
            .and_then(|root| root.identity())
            .map(|identity| CollectionRootRef::Typed {
                identity,
                parent: &rel[..rel.len() - key.len()],
                account_render_collection: None,
            })
    };
    if let Some((_, below)) = StoragePath::split_tenant_prefix(rel)
        && let Some(root) = typed_below_tenant(below)
    {
        return Some(root);
    }
    // A typed root at the top of the base reads two ways once a fourth
    // segment follows it: `accounts/{a}/{n}/{c}/{collection}/…` is also the
    // string-resolved account render, with `{n}` as the tenant.
    if let Some(parsed) = DrCollectionPath::parse_typed_root_prefix(rel)
        && let Some(identity) = parsed.identity()
    {
        return Some(CollectionRootRef::Typed {
            identity,
            parent: "",
            account_render_collection: parsed.rest.split('/').next().filter(|s| !s.is_empty()),
        });
    }
    // Legacy roots are direct children of a collection store. The first
    // segment below a tenant root is a collection id when the catalog knows
    // it (any id shape a live row carries) or when it has the id shape every
    // collection minted since ADR-031 carries (decimal). Anything else is no
    // collection root and goes on to rule four.
    if role == BaseRole::CollectionStore
        && let Some(CollectionRootKey { collection_id, .. }) =
            StoragePath::split_collection_root(rel)
        && (view.legacy.contains_key(collection_id) || looks_like_collection_id(collection_id))
    {
        let parent = StoragePath::split_tenant_prefix(rel)
            .map_or("", |(_, below)| &rel[..rel.len() - below.len()]);
        return Some(CollectionRootRef::LegacyId {
            collection_id,
            parent,
        });
    }
    None
}

/// The cold payload writer always encodes its key once and encodes it again
/// when its object-store adapter has a base prefix.
fn cold_graph_tenant(segment: &str, prefixed: bool) -> Attribution {
    let depth = if prefixed { 2 } else { 1 };
    let mut decoded = segment.to_owned();
    for _ in 0..depth {
        let Ok(next) = percent_decode(decoded.as_bytes()).decode_utf8() else {
            return unattributed_key(UnattributedReason::KeyNamesNoTenant);
        };
        decoded = next.into_owned();
    }
    let mut encoded = decoded.clone();
    for _ in 0..depth {
        encoded = object_store::path::Path::from(encoded.as_str()).to_string();
    }
    if encoded != segment {
        return unattributed_key(UnattributedReason::AmbiguousTenantEncoding);
    }
    admitted_tenant(&decoded)
        .map(|tenant| named(&tenant))
        .unwrap_or_else(|| unattributed_key(UnattributedReason::KeyNamesNoTenant))
}

/// Both raw and encoded writer paths can reach the same configured base.
fn tenant_segment_attribution(segment: &str) -> Attribution {
    let mut candidates = Vec::new();
    let mut candidate = segment.to_string();
    for _ in 0..=2 {
        // Older writers encoded a tenant named "." as "%2E". Its keys
        // remain ambiguous with a literal "%2E" even after admission changes.
        if candidate == "." && candidate != segment {
            return unattributed_key(UnattributedReason::AmbiguousTenantEncoding);
        }
        if let Some(tenant) = admitted_tenant(&candidate)
            && !candidates.contains(&tenant)
        {
            candidates.push(tenant);
        }
        let Ok(decoded) = percent_decode(candidate.as_bytes()).decode_utf8() else {
            break;
        };
        if decoded == candidate
            || object_store::path::Path::from(decoded.as_ref()).as_ref() != candidate
        {
            break;
        }
        candidate = decoded.into_owned();
    }
    match candidates.as_slice() {
        [tenant] => named(tenant),
        [] => unattributed_key(UnattributedReason::KeyNamesNoTenant),
        _ => unattributed_key(UnattributedReason::AmbiguousTenantEncoding),
    }
}

fn unattributed_key(reason: UnattributedReason) -> Attribution {
    Attribution::Unattributed { reason }
}

/// The tenant id, when it is one the ingress would accept as a tenant. For an
/// id a layout has already decoded itself (MLflow's hex, the spill's `_XX`):
/// those are ASCII by construction and the store's encoder leaves them alone,
/// so decoding them again would misread a tenant that is itself an escape.
fn admitted_tenant(tenant: &str) -> Option<String> {
    validate_request_tenant(tenant)
        .ok()
        .map(|()| tenant.to_string())
}

/// `true` when `id` has the shape of a collection id: the decimal
/// `object_id` every collection minted since ADR-031 carries.
fn looks_like_collection_id(id: &str) -> bool {
    !id.starts_with('0') && id.bytes().all(|b| b.is_ascii_digit()) && id.parse::<u64>().is_ok()
}

fn named(tenant: &str) -> Attribution {
    Attribution::Tenant {
        tenant: tenant.to_string(),
        evidence: TenantEvidence::NamedInKey,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "axis")]
    use crate::index::axis::management::manager::AxisManager;

    use crate::cluster::partition_lease::PartitionLeaseStore as Lease;
    use crate::core::stable_id::CollectionIdentity;
    use crate::graph::cold_payload_store::ColdGraphRecordStore as Cold;
    use crate::graph::scoped_graph_id;
    use crate::metrics::metering_writer::ksu_snapshot_object_url;
    use crate::services::dml::resolve_materialize_prefix;
    use crate::services::mlflow_artifact_s3::artifact_tenant_prefix;
    use crate::services::record_store::spill_partition_key;
    use crate::services::spill_placement::{MANIFEST_HEAD, OWNER_MARKER};
    use crate::storage::persistence::write_ahead_log::manifest::{
        global_manifest_log_url, manifest_segment_url,
    };
    use crate::storage::trait_components::path_resolver::collection_data_path_typed;
    use proximadb_catalog::CatalogTableSchema;
    use proximadb_graph::record::{GraphEdgeKey, GraphNodeKey};
    use proximadb_proto::proximadb_v1::{CollectionConfig, StorageAssignment};

    #[cfg(feature = "axis")]
    use crate::index::axis::eventlog::event_log::{event_log_queue_url, event_log_state_path};
    use crate::observability::storage::{
        OBSERVABILITY_WAL_DIR, is_observability_wal_key, observability_wal_dir,
    };
    use crate::services::record_store::object_store_write_base_path;
    use crate::storage::document::service::{
        DOCUMENT_WAL_DIR, document_wal_dir, is_document_wal_key,
    };
    use crate::storage::persistence::write_ahead_log::wal_operations::{
        parse_wal_segment_index, wal_segment_name,
    };
    use crate::storage::tenant::TenantContext;

    /// (row name, key inside the bucket, what the engine must say)
    type Case = (&'static str, String, Attribution);

    const BUCKET: &str = "s3://b";
    /// A `storage_locations` entry: the directory collection roots are direct children of.
    const STORE: &str = "s3://b/data";
    const META: &str = "s3://b/meta";

    fn pc() -> StoragePoolClass {
        StoragePoolClass::default()
    }

    fn base(url: &str, role: BaseRole) -> ConfiguredBase {
        ConfiguredBase::from_url(url, role).unwrap()
    }

    /// A catalog row as `list_collections` hands it over. An owner is recorded
    /// the way create records it (`proximadb_tenant::stamp_collection_owner`:
    /// the `tenant:` tag, the `tenant_isolated:true` flag and the `owner`
    /// field, written together). `None` leaves the row with no owner signal.
    fn row(
        id: &str,
        name: &str,
        owner: Option<&str>,
        location: &str,
        typed: Option<(u32, u16, u32)>,
    ) -> Collection {
        let mut config = CollectionConfig {
            name: name.to_string(),
            ..CollectionConfig::default()
        };
        if let Some(owner) = owner {
            proximadb_tenant::stamp_collection_owner(&mut config, owner);
        }
        Collection {
            id: id.to_string(),
            config: Some(config),
            storage_assignment: Some(StorageAssignment {
                base_location: location.to_string(),
                typed_account_id: typed.map(|t| t.0),
                typed_namespace_id: typed.map(|t| u32::from(t.1)),
                typed_collection_id: typed.map(|t| t.2),
                ..StorageAssignment::default()
            }),
            ..Collection::default()
        }
    }

    fn bases() -> Vec<ConfiguredBase> {
        vec![
            base(STORE, BaseRole::CollectionStore),
            // The global manifest's fallback location: the first data directory + `/wal`.
            base("s3://b/data/wal", BaseRole::Other),
            base("s3://b/warehouse", BaseRole::Other),
            base("s3://b/mlflow", BaseRole::Other),
            base(META, BaseRole::Other),
            base("s3://b/control", BaseRole::Other),
            base("s3://b/idx", BaseRole::IndexPersistence),
            base("s3://b/graph", BaseRole::Other),
            base("s3://b/spill", BaseRole::RelationalSpill),
            base("s3://b/queue", BaseRole::Queue),
            base("s3://b/queue-archive", BaseRole::Queue),
        ]
    }

    fn rows() -> Vec<Collection> {
        vec![
            row(
                "77",
                "orders",
                Some("owner-acme"),
                "s3://b/data/tenants/key-acme",
                Some((7, 5, 9)),
            ),
            // A live collection whose row records no owner.
            row("88", "docs", None, "s3://b/data/tenants/key-b", None),
            // Two tenants' collections with one name: an index file keyed by
            // that name cannot be attributed to either.
            row("99", "shared", Some("owner-c"), "s3://b/data", None),
            row("100", "shared", Some("owner-d"), "s3://b/data", None),
            row(
                "101",
                "wide",
                Some("owner-e"),
                "s3://b/data/tenants/key-e",
                Some((u32::MAX, u16::MAX, u32::MAX)),
            ),
        ]
    }

    fn view() -> CatalogView {
        CatalogView::build(&bases(), &rows(), CatalogRead::Succeeded)
    }

    fn failed_view() -> CatalogView {
        CatalogView::build(
            &bases(),
            &[],
            CatalogRead::Failed {
                error: "catalog: connection refused".to_string(),
            },
        )
    }

    /// The bucket-relative key of the object at the full URL.
    fn key(url: impl AsRef<str>) -> String {
        url.as_ref()
            .strip_prefix(&format!("{BUCKET}/"))
            .unwrap()
            .to_string()
    }

    /// The bucket-relative key of the object `below` the base URL `at`.
    fn under(at: &str, below: &str) -> String {
        key(format!("{}/{below}", at.trim_end_matches('/')))
    }

    /// `{store}/tenants/{tenant}/{id}/data`, as the collection manager's create builds it.
    fn legacy_dir(tenant_in_key: &str, id: &str) -> String {
        collection_data_path_typed(
            &StoragePath::tenant_root_path(STORE, tenant_in_key),
            id,
            None,
        )
    }

    /// The typed root of `identity`, from the builder that emits it.
    fn typed_root(identity: CollectionIdentity) -> String {
        DrPathBuilder::build_from_identity(identity, pc())
            .typed_root_prefix()
            .unwrap()
    }

    fn tenant(t: &str, evidence: TenantEvidence) -> Attribution {
        Attribution::Tenant {
            tenant: t.to_string(),
            evidence,
        }
    }
    fn named(t: &str) -> Attribution {
        tenant(t, TenantEvidence::NamedInKey)
    }
    fn operator(r: OperatorReason) -> Attribution {
        Attribution::Operator { reason: r }
    }
    fn unattributed(r: UnattributedReason) -> Attribution {
        Attribution::Unattributed { reason: r }
    }
    fn claimed(t: &str, id: &str) -> Attribution {
        tenant(
            t,
            TenantEvidence::ClaimedByCatalog {
                collection_id: id.to_string(),
            },
        )
    }

    fn cold_oid(tenant: &str, graph: &str) -> String {
        GraphNodeKey::new(scoped_graph_id(tenant, graph).unwrap(), "n1").canonical_oid()
    }

    /// One positive case per rule-table row, each key built by that row's own builder.
    fn positive_cases() -> Vec<Case> {
        let identity = CollectionIdentity {
            account_id: 7,
            namespace_id: 5,
            collection_id: 9,
        };
        let wide = CollectionIdentity {
            account_id: u32::MAX,
            namespace_id: u16::MAX,
            collection_id: u32::MAX,
        };
        // The record store's root for a write that resolved no tenant.
        let no_tenant = object_store_write_base_path(
            &CatalogTableSchema::new("orders").with_object_id(4242),
            None,
        )
        .unwrap();
        assert_eq!(no_tenant, "data/default_tenant/ns_default/4242/");
        #[cfg(feature = "axis")]
        let ivf = |collection: &str| {
            key(
                crate::index::axis::management::manager::AxisManager::index_persist_key(
                    "s3://b/idx",
                    collection,
                ),
            )
        };
        // Nothing is pushed without the `axis` feature.
        #[cfg_attr(not(feature = "axis"), allow(unused_mut))]
        let mut cases = vec![
            (
                "operator prefix: the io-trace sink",
                under(
                    META,
                    &format!(
                        "{}2026-11-29/part-0.jsonl.zst",
                        DrPathBuilder::operator_subprefix("io_trace").unwrap()
                    ),
                ),
                operator(OperatorReason::OperatorPrefix),
            ),
            (
                "system catalog: the snapshot blob",
                key(format!(
                    "{META}/{}",
                    DrPathBuilder::system_catalog_snapshot_relpath()
                )),
                operator(OperatorReason::SystemCatalog),
            ),
            (
                "partition lease under the live operator prefix",
                under(
                    META,
                    &format!(
                        "{}/v00000000000000000000.manifest",
                        Lease::log_prefix("_operator/leases", "acme", "77")
                    ),
                ),
                operator(OperatorReason::PartitionLease),
            ),
            (
                "fallback catalog: an oid-keyed object file",
                under(META, "_syscat/objects/77.json"),
                operator(OperatorReason::FallbackCatalog),
            ),
            (
                "control log: a slot",
                under(
                    "s3://b/control",
                    &format!(
                        "{}/v00000000000000000001.manifest",
                        writer_epoch::control_log_prefix("dep-7")
                    ),
                ),
                operator(OperatorReason::ControlLog),
            ),
            (
                "global manifest: the log",
                key(global_manifest_log_url("s3://b/data/wal")),
                operator(OperatorReason::GlobalManifest),
            ),
            (
                "global manifest: a segment in a directory's folder",
                under(
                    "s3://b/data/wal",
                    "6f1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d/manifest_00000000000000000001_00000000000000000999.jsonl",
                ),
                operator(OperatorReason::GlobalManifest),
            ),
            (
                "global manifest: the id of the directory",
                under(META, "manifest-owner.id"),
                operator(OperatorReason::GlobalManifest),
            ),
            (
                "global manifest: a segment",
                key(manifest_segment_url("s3://b/data/wal", 1, 999)),
                operator(OperatorReason::GlobalManifest),
            ),
            (
                "global manifest: the checkpoint",
                key(
                    crate::storage::persistence::write_ahead_log::manifest::global_checkpoint_url(
                        "s3://b/data/wal",
                    ),
                ),
                operator(OperatorReason::GlobalManifest),
            ),
            (
                "spill marker: the owner file",
                under("s3://b/spill", OWNER_MARKER),
                operator(OperatorReason::SpillMarker),
            ),
            (
                "spill marker: the manifest head",
                under("s3://b/spill", MANIFEST_HEAD),
                operator(OperatorReason::SpillMarker),
            ),
            (
                "shared WAL: a document WAL segment below the metadata base",
                under(
                    META,
                    &format!("{}/{}", DOCUMENT_WAL_DIR, wal_segment_name(0)),
                ),
                unattributed(UnattributedReason::SharedDocumentWal),
            ),
            (
                "shared WAL: an observability WAL segment below the warehouse root",
                under(
                    "s3://b/warehouse",
                    &format!("{}/{}", OBSERVABILITY_WAL_DIR, wal_segment_name(7)),
                ),
                unattributed(UnattributedReason::SharedObservabilityWal),
            ),
            (
                "audit log: a sequence-keyed event",
                under(META, "auditlog/partition_00000/event_0000000001.bin"),
                operator(OperatorReason::AuditLog),
            ),
            (
                "graph collection registry",
                under(META, "graph_collections.json"),
                operator(OperatorReason::GraphRegistry),
            ),
            (
                "a cloud object may have a coordination lock's name",
                under(STORE, "access.lock"),
                unattributed(UnattributedReason::KeyNamesNoTenant),
            ),
            (
                "cloud tenant paths may resemble a local write-buffer lock",
                under(STORE, "data/write_buffer/access.lock"),
                named("write_buffer"),
            ),
            (
                "graph segment store: the index",
                under("s3://b/graph", "graph-cold-seg/index.bin"),
                unattributed(UnattributedReason::GraphSegmentStore),
            ),
            (
                "graph segment store: a segment",
                under("s3://b/graph", "graph-cold-seg/seg-0000000000000001.gcseg"),
                unattributed(UnattributedReason::GraphSegmentStore),
            ),
            (
                "graph cold storage: a named tenant's node",
                under(
                    "s3://b/graph",
                    &Cold::key_for(&cold_oid("acme", "kg")).to_string(),
                ),
                named("acme"),
            ),
            (
                "graph cold storage: the default tenant's bare id",
                under(
                    "s3://b/graph",
                    &Cold::key_for(&cold_oid(proximadb_tenant::DEFAULT_TENANT, "kg")).to_string(),
                ),
                unattributed(UnattributedReason::DefaultTenantGraph),
            ),
            // The graph engine's own storage, below the collection store.
            (
                "graph engine storage: a named tenant's WAL",
                under(STORE, "graphs/acme/kg1/data/wal/wal_00000000.log"),
                named("acme"),
            ),
            (
                "graph engine storage: a named tenant's snapshot",
                under(
                    STORE,
                    "graphs/acme/kg1/snapshots/graph_acme/kg1_snapshot_20260102_030405.bin.zst",
                ),
                named("acme"),
            ),
            (
                "graph engine storage: the default tenant's bare id",
                under(STORE, "graphs/kg0/data/wal/wal_00000000.log"),
                unattributed(UnattributedReason::DefaultTenantGraph),
            ),
            // Two directory names in a row: the graph `data` of a tenant
            // named `data`, not the default tenant's graph `data`.
            (
                "graph engine storage: two directory names name the tenant `data`",
                under(STORE, "graphs/data/data/data/wal/wal_00000000.log"),
                named("data"),
            ),
            (
                "mlflow artifacts",
                under(
                    "s3://b/mlflow",
                    &format!(
                        "{}/exp/run/metrics/x",
                        artifact_tenant_prefix("acme").unwrap()
                    ),
                ),
                named("acme"),
            ),
            (
                "relational spill: a partition segment",
                under(
                    "s3://b/spill",
                    &format!(
                        "{}/spill-0000000000000001.parquet",
                        spill_partition_key("acme", "orders")
                    ),
                ),
                named("acme"),
            ),
            (
                "queue: a segment",
                under(
                    "s3://b/queue",
                    &proximadb_queue::layout::segment_key("events", 3, 7),
                ),
                unattributed(UnattributedReason::QueueObject),
            ),
            (
                "queue: an uploaded sidecar",
                under(
                    "s3://b/queue",
                    &format!(
                        "{}.uploaded",
                        proximadb_queue::layout::segment_key("events", 3, 7)
                    ),
                ),
                unattributed(UnattributedReason::QueueObject),
            ),
            (
                "queue: the object archive",
                under(
                    "s3://b/queue-archive",
                    &proximadb_queue::layout::segment_key("events", 0, 0),
                ),
                unattributed(UnattributedReason::QueueObject),
            ),
            (
                "tenant system: a metering snapshot",
                key(ksu_snapshot_object_url(STORE, None, "acme", 1).unwrap()),
                named("acme"),
            ),
            (
                "tenant system: a catalog shard",
                under(
                    META,
                    &format!(
                        "{}v00000000000000000000.manifest",
                        DrPathBuilder::system_catalog_tenant_shard_manifests_subprefix("acme")
                            .unwrap()
                    ),
                ),
                named("acme"),
            ),
            (
                "warehouse table",
                under(
                    "s3://b/warehouse",
                    &format!(
                        "{}/data/x.parquet",
                        resolve_materialize_prefix("acme", "ns_1", None, pc(), "orders").unwrap()
                    ),
                ),
                named("acme"),
            ),
            (
                "record store: the DrPath legacy render",
                under(
                    STORE,
                    &format!(
                        "{}segments/x.pax",
                        DrPathBuilder::build_from_parts("acme", "ns_1", "orders", pc())
                            .unwrap()
                            .root_prefix()
                    ),
                ),
                named("acme"),
            ),
            (
                "record store: the DrPath account render",
                under(
                    STORE,
                    &format!(
                        "{}segments/x.pax",
                        DrPathBuilder::build_from_parts_with_account(
                            Some("acct"),
                            "acme",
                            "ns_1",
                            "orders",
                            pc()
                        )
                        .unwrap()
                        .root_prefix()
                    ),
                ),
                named("acme"),
            ),
            (
                "legacy collection root: the catalog's owner, not the tenant in the key",
                key(format!("{}/x.pax", legacy_dir("key-acme", "77"))),
                claimed("owner-acme", "77"),
            ),
            (
                "legacy collection root: a create with no tenant",
                key(format!(
                    "{}/x.pax",
                    collection_data_path_typed(STORE, "99", None)
                )),
                claimed("owner-c", "99"),
            ),
            (
                "typed root below a tenant root",
                key(format!(
                    "{}/x.pax",
                    collection_data_path_typed(
                        &StoragePath::tenant_root_path(STORE, "key-acme"),
                        "77",
                        Some(identity)
                    )
                )),
                claimed("owner-acme", &typed_root(identity)),
            ),
            (
                "typed root at the widest ids",
                key(format!(
                    "{}/x.pax",
                    collection_data_path_typed(
                        &StoragePath::tenant_root_path(STORE, "key-e"),
                        "101",
                        Some(wide)
                    )
                )),
                claimed("owner-e", &typed_root(wide)),
            ),
            (
                "a live root whose row records no owner",
                key(format!("{}/x.pax", legacy_dir("key-b", "88"))),
                unattributed(UnattributedReason::OwnerAbsent),
            ),
            (
                "unverified legacy root",
                key(format!("{}/x.pax", legacy_dir("key-gone", "123456"))),
                unattributed(UnattributedReason::DropLeftover),
            ),
            (
                "the fallback catalog: its namespace index",
                under(META, "metadata/namespaces.json"),
                operator(OperatorReason::FallbackCatalog),
            ),
            (
                "the fallback catalog: a legacy table file",
                under(META, "metadata/tables/default/orders.json"),
                operator(OperatorReason::FallbackCatalog),
            ),
            (
                "the fallback catalog: the pre-rename object index",
                under(META, "metadata/object_index.json"),
                operator(OperatorReason::FallbackCatalog),
            ),
            (
                "record store: written where no tenant was resolved",
                under(STORE, &format!("{no_tenant}data/x.parquet")),
                unattributed(UnattributedReason::NoTenantResolved),
            ),
        ];
        // The index-persistence rows need the AXIS manager, which exists only
        // with the `axis` feature.
        #[cfg(feature = "axis")]
        {
            cases.push((
                "event log: a named tenant's collection",
                under(
                    STORE,
                    &event_log_state_path(
                        &event_log_queue_url("s3://b/data/tenants/key-acme"),
                        "77",
                    )["s3://b/data/".len()..],
                ),
                claimed("owner-acme", "77"),
            ));
            cases.push((
                "event log: a collection whose base names no tenant, by id",
                under(
                    STORE,
                    &event_log_state_path(&event_log_queue_url("s3://b/data"), "99")
                        ["s3://b/data/".len()..],
                ),
                claimed("owner-c", "99"),
            ));
            cases.push((
                "event log: a base recorded with a trailing slash still names the tenant",
                under(
                    STORE,
                    &event_log_state_path(
                        &event_log_queue_url("s3://b/data/tenants/key-acme/"),
                        "77",
                    )["s3://b/data/".len()..],
                ),
                claimed("owner-acme", "77"),
            ));
            cases.push((
                "index persistence: keyed by a live collection's id, never billed",
                ivf("77"),
                unattributed(UnattributedReason::IndexPersistKeyAmbiguous),
            ));
            cases.push((
                "index persistence: keyed by a name, which no live id claims",
                ivf("orders"),
                unattributed(UnattributedReason::IndexPersistKeyAmbiguous),
            ));
        }
        cases
    }

    #[test]
    fn every_rule_table_row_attributes_its_own_key() {
        let view = view();
        let cases = positive_cases();
        // One per row of the rule table in the module docs, plus the second
        // object of the rows that have two. A dropped row fails here.
        assert_eq!(
            cases.len(),
            if cfg!(feature = "axis") { 49 } else { 44 },
            "the rule-table test lost or gained rows"
        );
        for (name, key, expected) in &cases {
            assert_eq!(attribute(BUCKET, key, &view), *expected, "{name}: {key}");
            // And the state is the one the table says: never unresolved on a good read.
            assert!(
                !attribute(BUCKET, key, &view).is_unresolved(),
                "{name}: {key}"
            );
        }
    }

    /// One near miss per row. Each must fall through to what the NEXT rule
    /// says, and never be claimed by the row it resembles.
    #[test]
    fn every_near_miss_falls_through_to_the_next_rule() {
        let view = view();
        let none = unattributed(UnattributedReason::KeyNamesNoTenant);
        let cases: Vec<Case> = vec![
            (
                "operator prefix",
                under(META, "_operatorx/io_trace/x"),
                none.clone(),
            ),
            (
                "operator: the bare root",
                under(META, "_operator"),
                none.clone(),
            ),
            (
                "system catalog falls to the operator prefix",
                under(META, "_operator/catalogue/x"),
                operator(OperatorReason::OperatorPrefix),
            ),
            (
                "lease prefix falls to the operator prefix",
                under(META, "_operator/leasesx/acme/77/_manifests/x"),
                operator(OperatorReason::OperatorPrefix),
            ),
            (
                "control log",
                under("s3://b/control", "_controlx/dep-7/writer/x"),
                none.clone(),
            ),
            (
                "fallback catalog",
                under(META, "_syscatx/index.json"),
                none.clone(),
            ),
            (
                "audit log: a directory that merely shares the name",
                under(META, "auditlogx/partition_00000/event_0000000001.bin"),
                none.clone(),
            ),
            (
                "graph collection registry: a name that merely starts like it",
                under(META, "graph_collections.jsonx"),
                none.clone(),
            ),
            (
                "coordination lock file: a name that merely ends like it",
                under(STORE, "access.lock.bak"),
                none.clone(),
            ),
            (
                "shared WAL: a directory that merely shares the name",
                under(META, "document_walx/wal_00000000.log"),
                none.clone(),
            ),
            (
                "a tenant named `metadata`, under `data/`",
                under(META, "data/metadata/x"),
                named("metadata"),
            ),
            (
                "`_syscat` below a tenant is that tenant's shard",
                under(
                    META,
                    "data/acme/_syscat/shard/v00000000000000000000.manifest",
                ),
                named("acme"),
            ),
            (
                "global manifest log",
                under("s3://b/data/wal", "global_manifest.log.bak"),
                none.clone(),
            ),
            (
                "global manifest segment: one number",
                under("s3://b/data/wal", "manifest_00000000000000000001.jsonl"),
                none.clone(),
            ),
            (
                "global manifest checkpoint: a backup copy",
                under("s3://b/data/wal", "checkpoint.state.bak"),
                none.clone(),
            ),
            (
                "spill marker",
                under("s3://b/spill", "_proximadb_spill_owner.json.bak"),
                none.clone(),
            ),
            (
                "graph segment store",
                under("s3://b/graph", "graph-cold-segx/index.bin"),
                none.clone(),
            ),
            (
                "graph cold storage: not a node or edge marker",
                under("s3://b/graph", "graph-cold/graph/acme/kg/nodes/n1"),
                none.clone(),
            ),
            (
                "graph engine storage: an unknown directory",
                under(STORE, "graphs/acme/kg1/other/wal/wal_00000000.log"),
                none.clone(),
            ),
            (
                "mlflow: another root",
                under("s3://b/mlflow", "mlflow_artifacts_v3/4/61636d65/x"),
                none.clone(),
            ),
            (
                "mlflow: a length that does not match the hex",
                under("s3://b/mlflow", "mlflow_artifacts_v2/5/61636d65/x"),
                none.clone(),
            ),
            (
                "spill partition: a lowercase escape",
                under("s3://b/spill", "a_2fb/y/z"),
                none.clone(),
            ),
            (
                "queue: not a segment",
                under("s3://b/queue", "events/3/x"),
                none.clone(),
            ),
            (
                "tenant-named prefix",
                under(STORE, "datax/acme/x"),
                none.clone(),
            ),
            (
                "legacy root: a longer id is not the live id",
                key(format!("{}/x.pax", legacy_dir("key-acme", "770"))),
                unattributed(UnattributedReason::DropLeftover),
            ),
            (
                "typed root one digit too long falls to the tenant-named rule",
                under(STORE, "accounts/000007/005/0000090/data"),
                named("005"),
            ),
            (
                "typed root one digit too short falls to the tenant-named rule",
                under(STORE, "accounts/000007/005/00000/data"),
                named("005"),
            ),
            (
                "index persistence: another file name",
                under("s3://b/idx", "77/ivf.json"),
                none.clone(),
            ),
        ];
        assert_eq!(cases.len(), 28, "the near-miss test lost or gained rows");
        for (name, key, expected) in &cases {
            assert_eq!(attribute(BUCKET, key, &view), *expected, "{name}: {key}");
        }
    }

    #[test]
    fn prefixes_match_on_segment_boundaries_only() {
        let view = view();
        // `tenants/abc/` must not claim `tenants/abcd/x`: a legacy root is
        // decided by its whole id segment, never by a tenant prefix. Here the
        // id belongs to nobody, whoever the tenant segment names.
        for key_tenant in ["abc", "abcd", "key-acme"] {
            assert_eq!(
                attribute(
                    BUCKET,
                    &key(format!("{}/x.pax", legacy_dir(key_tenant, "770"))),
                    &view
                ),
                unattributed(UnattributedReason::DropLeftover),
                "{key_tenant}"
            );
        }
        // `data/abc/` must not claim `data/abcd/x`.
        assert_eq!(tenant_named_in_key("data/abcd/x").as_deref(), Some("abcd"));
        assert_eq!(
            attribute(
                BUCKET,
                &under(STORE, "data/abcd/_metering/storage/snapshot-1.json"),
                &view
            ),
            named("abcd")
        );
        assert_eq!(tenant_named_in_key("datax/abcd/x"), None);
        assert_eq!(
            tenant_named_in_key("accounts/acme/abcd/x").as_deref(),
            Some("abcd")
        );
        assert_eq!(
            tenant_named_in_key("accounts/acme/abcdx").as_deref(),
            Some("abcdx")
        );
        // A configured base ends on a boundary too: `datax/…` is not under `data/…`.
        assert_eq!(
            attribute(BUCKET, "datax/tenants/key-acme/77/x.pax", &view),
            Attribution::Unresolved {
                reason: UnresolvedReason::NotUnderConfiguredRoot
            }
        );
        // An id that is a byte prefix of a live one is a whole other segment.
        assert_eq!(
            attribute(
                BUCKET,
                &key(format!("{}/x.pax", legacy_dir("key-acme", "7"))),
                &view
            ),
            unattributed(UnattributedReason::DropLeftover)
        );
    }

    #[test]
    fn an_invalid_tenant_segment_names_nobody() {
        let view = view();
        for hostile in ["_operator", "_metering", "_x", "..", "a b", ""] {
            let key = format!("data/{hostile}/x");
            assert_eq!(tenant_named_in_key(&key), None, "{hostile:?}");
            assert_eq!(
                attribute(BUCKET, &under(STORE, &key), &view),
                unattributed(UnattributedReason::KeyNamesNoTenant),
                "{hostile:?}"
            );
            // Nor through the account render, nor the spill, nor MLflow, nor a graph.
            assert_eq!(
                tenant_named_in_key(&format!("accounts/acme/{hostile}/x")),
                None,
                "{hostile:?}"
            );
            let spill = spill_partition_key(hostile, "orders");
            assert_eq!(
                attribute(
                    BUCKET,
                    &under(
                        "s3://b/spill",
                        &format!("{spill}/spill-0000000000000001.parquet")
                    ),
                    &view
                ),
                unattributed(UnattributedReason::KeyNamesNoTenant),
                "{hostile:?}"
            );
            if artifact_tenant_prefix(hostile).is_ok() {
                let prefix = artifact_tenant_prefix(hostile).unwrap();
                assert_eq!(
                    attribute(BUCKET, &under("s3://b/mlflow", &prefix), &view),
                    unattributed(UnattributedReason::KeyNamesNoTenant),
                    "{hostile:?}"
                );
            }
        }
        // The guard is the ingress one: `..` and a leading `_` are refused there.
        assert!(validate_request_tenant("..").is_err());
        assert!(validate_request_tenant("_x").is_err());
        assert!(validate_request_tenant("acme").is_ok());
    }

    #[test]
    fn operator_prefix_beats_the_tenant_the_key_names() {
        let view = view();
        // A lease log names a tenant and a collection…
        let lease = format!(
            "{}/v00000000000000000000.manifest",
            Lease::log_prefix("_operator/leases", "acme", "77")
        );
        assert_eq!(tenant_named_in_key(&lease).as_deref(), Some("acme"));
        // …and is still the server's own, read relative to its base.
        assert_eq!(
            attribute(BUCKET, &under(META, &lease), &view),
            operator(OperatorReason::PartitionLease)
        );
        // The most specific reason wins inside step 1.
        assert_eq!(
            attribute(
                BUCKET,
                &under(META, "_operator/catalog/system-catalog.wal"),
                &view
            ),
            operator(OperatorReason::SystemCatalog)
        );
        assert_eq!(
            attribute(
                BUCKET,
                &under(META, "_operator/catalog/_manifests/v1.snapshot"),
                &view
            ),
            operator(OperatorReason::SystemCatalog)
        );
        // The declared lease base, which has no writer today, is read the same.
        assert_eq!(
            attribute(
                BUCKET,
                &under(
                    META,
                    "_catalog/leases/acme/77/_manifests/v00000000000000000000.manifest"
                ),
                &view
            ),
            operator(OperatorReason::PartitionLease)
        );
        // A tenant cannot be named under the operator root: `_` is refused.
        assert_eq!(tenant_named_in_key("_operator/acme/x"), None);
    }

    #[test]
    fn catalog_decides_collection_roots() {
        let succeeded = view();
        let failed = failed_view();
        let identity = CollectionIdentity {
            account_id: 7,
            namespace_id: 5,
            collection_id: 9,
        };

        // The owner is the catalog's, not the tenant in the key.
        let legacy = key(format!("{}/x.pax", legacy_dir("key-acme", "77")));
        assert_eq!(
            attribute(BUCKET, &legacy, &succeeded),
            claimed("owner-acme", "77")
        );
        assert_ne!(
            attribute(BUCKET, &legacy, &succeeded).tenant_id(),
            Some("key-acme")
        );

        // A typed root is claimed through the catalog, with no tenant in the key at all.
        let typed = key(format!(
            "{}/x.pax",
            collection_data_path_typed(
                &StoragePath::tenant_root_path(STORE, "key-acme"),
                "77",
                Some(identity)
            )
        ));
        assert_eq!(
            attribute(BUCKET, &typed, &succeeded),
            claimed("owner-acme", &typed_root(identity))
        );
        // The same key with the catalog read failed: unresolved, stating what was unavailable.
        assert_eq!(
            attribute(BUCKET, &typed, &failed),
            Attribution::Unresolved {
                reason: UnresolvedReason::CatalogReadFailed {
                    error: "catalog: connection refused".to_string()
                }
            }
        );

        // A drop leftover with the catalog read succeeding: the operator's
        // line, and never deletable on this evidence.
        let leftover = key(format!("{}/x.pax", legacy_dir("key-gone", "123456")));
        assert_eq!(
            attribute(BUCKET, &leftover, &succeeded),
            unattributed(UnattributedReason::DropLeftover)
        );
        assert!(attribute(BUCKET, &leftover, &succeeded).is_operator_line());
        assert!(!attribute(BUCKET, &leftover, &succeeded).is_unresolved());
        // …and the same key with the catalog read failed: unresolved, which
        // is NOT the operator's line, and stops billing.
        let unresolved = attribute(BUCKET, &leftover, &failed);
        assert!(unresolved.is_unresolved());
        assert!(!unresolved.is_operator_line());
        assert_eq!(unresolved.tenant_id(), None);

        // On a failed read nothing at a collection store is settled.
        for key in [
            "data/tenants/key-acme/77/wal/x.log",
            "data/77/wal/x.log",
            "data/accounts/000007/005/000009/data/x.pax",
        ] {
            let got = attribute(BUCKET, key, &failed);
            assert!(got.is_unresolved(), "{key}: {got:?}");
        }
        // …except what the key alone settles or the server claims for itself.
        assert_eq!(
            attribute(BUCKET, &under(STORE, "data/acme/x"), &failed),
            named("acme")
        );
        assert_eq!(
            attribute(BUCKET, &under(META, "_syscat/index.json"), &failed),
            operator(OperatorReason::FallbackCatalog)
        );
        assert_eq!(
            attribute(BUCKET, "data/tenants/key-acme/77/wal/x.log", &succeeded),
            claimed("owner-acme", "77")
        );

        // An index-persistence file is never billed to a tenant: its key
        // cannot tell a collection id from an external collection's key (a
        // registry id, or a name for a file written before 2026-12-04; the
        // AXIS manager exists only with the `axis` feature).
        #[cfg(feature = "axis")]
        {
            let shared = key(
                crate::index::axis::management::manager::AxisManager::index_persist_key(
                    "s3://b/idx",
                    "shared",
                ),
            );
            assert_eq!(
                attribute(BUCKET, &shared, &succeeded),
                unattributed(UnattributedReason::IndexPersistKeyAmbiguous)
            );
        }

        // A live collection whose row records no owner is the operator's line,
        // not the default tenant's.
        let absent = key(format!("{}/x.pax", legacy_dir("key-b", "88")));
        assert_eq!(
            attribute(BUCKET, &absent, &succeeded),
            unattributed(UnattributedReason::OwnerAbsent)
        );
        assert_eq!(attribute(BUCKET, &absent, &succeeded).tenant_id(), None);
        // A blank `owner` field with no tag records no owner either (create
        // never stamps a blank tenant; this row is built by hand).
        let blank_row = Collection {
            id: "5".to_string(),
            config: Some(CollectionConfig {
                name: "blank".to_string(),
                owner: Some("  ".to_string()),
                ..CollectionConfig::default()
            }),
            storage_assignment: Some(StorageAssignment {
                base_location: "s3://b/data".to_string(),
                ..StorageAssignment::default()
            }),
            ..Collection::default()
        };
        assert_eq!(collection_owner(&blank_row), CollectionOwner::Unattributed);
        let blank = CatalogView::build(&bases(), &[blank_row], CatalogRead::Succeeded);
        assert_eq!(
            attribute(BUCKET, &under(STORE, "5/x"), &blank),
            unattributed(UnattributedReason::OwnerAbsent)
        );
    }

    #[test]
    fn graph_rules_name_a_tenant_only_for_a_named_tenant() {
        let view = view();
        let edge = |tenant: &str| {
            GraphEdgeKey::new(scoped_graph_id(tenant, "kg").unwrap(), "e1").canonical_oid()
        };
        assert_eq!(
            attribute(
                BUCKET,
                &under("s3://b/graph", &Cold::key_for(&edge("acme")).to_string()),
                &view
            ),
            named("acme")
        );
        assert_eq!(edge("ABC"), "graph/ABC/kg/edge/e1");
        assert_eq!(
            attribute(
                BUCKET,
                &under("s3://b/graph", &Cold::key_for(&edge("ABC")).to_string()),
                &view
            ),
            named("ABC")
        );
        // The default tenant's graph names none; so does the segment store.
        assert_eq!(
            attribute(
                BUCKET,
                &under("s3://b/graph", "graph-cold/graph/kg/node/n1"),
                &view
            ),
            unattributed(UnattributedReason::DefaultTenantGraph)
        );
        assert_eq!(
            attribute(
                BUCKET,
                &under("s3://b/graph", "graph-cold-seg/seg-0000000000000000.gcseg"),
                &view
            ),
            unattributed(UnattributedReason::GraphSegmentStore)
        );
        // In production the cold store is rooted at the first storage location
        // (`shared_services.rs`), so its keys arrive under a collection root's
        // base. The graph rules read by shape at any base, ahead of the catalog.
        assert_eq!(
            attribute(BUCKET, &under(STORE, "graph-cold/graph/kg/node/n1"), &view),
            unattributed(UnattributedReason::DefaultTenantGraph)
        );
        assert_eq!(
            attribute(
                BUCKET,
                &under(STORE, &Cold::key_for(&edge("acme")).to_string()),
                &view
            ),
            named("acme")
        );
        assert_eq!(
            attribute(
                BUCKET,
                &under(STORE, "graph-cold-seg/seg-0000000000000000.gcseg"),
                &view
            ),
            unattributed(UnattributedReason::GraphSegmentStore)
        );
        // These rules never consult the catalog: a failed read changes nothing.
        assert_eq!(
            attribute(
                BUCKET,
                &under("s3://b/graph", "graph-cold/graph/kg/node/n1"),
                &failed_view()
            ),
            unattributed(UnattributedReason::DefaultTenantGraph)
        );
        assert_eq!(
            attribute(
                BUCKET,
                &under(STORE, "graph-cold-seg/index.bin"),
                &failed_view()
            ),
            unattributed(UnattributedReason::GraphSegmentStore)
        );
    }

    #[test]
    fn the_longest_configured_base_wins_and_an_uncovered_key_is_unresolved() {
        let view = view();
        // `s3://b/data/wal` is longer than `s3://b/data`, so the manifest
        // file is read against it, and not as a collection root `wal` under
        // the store (which a failed catalog read would leave unresolved).
        assert_eq!(
            attribute(BUCKET, "data/wal/global_manifest.log", &failed_view()),
            operator(OperatorReason::GlobalManifest)
        );
        assert_eq!(
            attribute(
                BUCKET,
                "data/wal/manifest_00000000000000000000_00000000000000000005.jsonl",
                &view
            ),
            operator(OperatorReason::GlobalManifest)
        );
        // Under no configured base.
        for (container, key) in [
            (BUCKET, "elsewhere/tenants/key-acme/77/x.pax"),
            (BUCKET, "tenants/key-acme/77/x.pax"),
            ("s3://other", "data/tenants/key-acme/77/x.pax"),
        ] {
            assert_eq!(
                attribute(container, key, &view),
                Attribution::Unresolved {
                    reason: UnresolvedReason::NotUnderConfiguredRoot
                },
                "{container} {key}"
            );
        }
        // A trailing slash on the container is tolerated.
        assert_eq!(
            attribute("s3://b/", "data/tenants/key-acme/77/x.pax", &view),
            claimed("owner-acme", "77")
        );
        // The base itself is not an object, and neither is an empty-segment key.
        assert_eq!(
            attribute(BUCKET, "data", &view),
            unattributed(UnattributedReason::KeyNamesNoTenant)
        );
        assert_eq!(
            attribute(BUCKET, "data/tenants//77/x", &view),
            unattributed(UnattributedReason::KeyNamesNoTenant)
        );
    }

    #[test]
    fn bases_and_urls_normalize() {
        let other = BaseRole::Other;
        assert_eq!(
            ConfiguredBase::from_url("s3://bucket/a/b", other),
            Some(ConfiguredBase::new("s3://bucket", "a/b", other))
        );
        assert_eq!(
            ConfiguredBase::from_url("s3://bucket", other),
            Some(ConfiguredBase::new("s3://bucket/", "", other))
        );
        assert_eq!(
            ConfiguredBase::from_url("az://container/p/", BaseRole::Queue),
            Some(ConfiguredBase::new(
                "az://container",
                "/p/",
                BaseRole::Queue
            ))
        );
        assert_eq!(
            ConfiguredBase::from_url("file:///x/y", other),
            Some(ConfiguredBase::new("file://", "x/y", other))
        );
        // The same directory spelled with one slash and with `localhost`:
        // one base, as the object-store crate opens them. Another authority
        // is a listing's container of its own.
        for same in ["file:/x/y", "file://localhost/x/y", "file://LOCALHOST/x/y"] {
            assert_eq!(
                ConfiguredBase::from_url(same, other),
                Some(ConfiguredBase::new("file://", "x/y", other)),
                "{same}"
            );
        }
        assert_eq!(
            ConfiguredBase::from_url("file://srv/x/y", other),
            Some(ConfiguredBase::new("file://srv", "x/y", other))
        );
        for none in [
            "bucket/a",
            "://bucket",
            "s3://",
            "s3:///",
            "",
            "file:/",
            "file://localhost",
        ] {
            assert_eq!(ConfiguredBase::from_url(none, other), None, "{none:?}");
        }
        assert_eq!(ConfiguredBase::new("s3://", "", other).container, "s3://");
        // A generic root miss does not compete with a concrete queue claim.
        let twice = CatalogView::build(
            &[
                base("s3://b/dup", BaseRole::Other),
                base("s3://b/dup/", BaseRole::Queue),
            ],
            &[],
            CatalogRead::Succeeded,
        );
        assert_eq!(
            attribute(BUCKET, "dup/events/3/0000000007.qseg", &twice),
            unattributed(UnattributedReason::QueueObject)
        );
    }

    /// An `https` URL of a cloud provider names its bucket or container in
    /// its path or in the first label of its host, and is one base with the
    /// `scheme://` spelling of that bucket or container. Read as a container
    /// of its own, the `https` spelling of a bucket was listed beside it and
    /// every object under both was totalled twice. The URL forms are the ones
    /// the object-store crate accepts (`src/parse.rs`, 0.14.2).
    ///
    /// Fails without that reading at the first `assert_eq!`.
    #[test]
    fn https_cloud_urls_are_the_base_of_their_scheme_spelling() {
        let other = BaseRole::Other;
        for (url, container, prefix) in [
            (
                "https://s3.us-west-2.amazonaws.com/bucket/a/b",
                "s3://bucket",
                "a/b",
            ),
            (
                "https://s3.dualstack.us-west-2.amazonaws.com/bucket/a",
                "s3://bucket",
                "a",
            ),
            (
                "https://bucket.s3.us-west-2.amazonaws.com/a/b",
                "s3://bucket",
                "a/b",
            ),
            ("https://bucket.s3.amazonaws.com/a", "s3://bucket", "a"),
            (
                "https://bucket.s3.dualstack.us-west-2.amazonaws.com/a",
                "s3://bucket",
                "a",
            ),
            (
                "https://bucket.s3.us-west-2.amazonaws.com",
                "s3://bucket",
                "",
            ),
            (
                "https://account.r2.cloudflarestorage.com/bucket/a",
                "s3://bucket@account.r2.cloudflarestorage.com",
                "a",
            ),
            (
                "https://account.eu.r2.cloudflarestorage.com/bucket/a",
                "s3://bucket@account.eu.r2.cloudflarestorage.com",
                "a",
            ),
            (
                "https://account.blob.core.windows.net/container/a/b",
                "az://container@account",
                "a/b",
            ),
            (
                "https://account.dfs.core.windows.net/container/a",
                "az://container@account",
                "a",
            ),
            (
                "https://Account.Blob.Core.Windows.Net/Container/a",
                "az://container@account",
                "a",
            ),
            (
                "https://account.blob.fabric.microsoft.com/container/a",
                "az://container@account",
                "a",
            ),
            (
                "https://workspace.z28.dfs.fabric.microsoft.com/container/a",
                "az://container@workspace.z28",
                "a",
            ),
        ] {
            assert_eq!(
                ConfiguredBase::from_url(url, other),
                Some(ConfiguredBase::new(container, prefix, other)),
                "{url}"
            );
        }
        // The `scheme://` spellings of those buckets and containers are the
        // same bases.
        for (https, scheme) in [
            (
                "https://bucket.s3.us-west-2.amazonaws.com/a",
                "s3://bucket/a",
            ),
            (
                "https://s3.us-west-2.amazonaws.com/bucket/a",
                "s3a://bucket/a",
            ),
            (
                "https://account.blob.core.windows.net/container/a",
                "abfss://container@account.dfs.core.windows.net/a",
            ),
        ] {
            assert_eq!(
                ConfiguredBase::from_url(https, other),
                ConfiguredBase::from_url(scheme, other),
                "{https}"
            );
        }
        // Two spellings that differ only in the case of the scheme or DNS host
        // are one base, while bucket and container names keep their case.
        for (first, second) in [
            ("S3://bucket/a", "s3://bucket/a"),
            ("s3A://bucket/a", "s3a://bucket/a"),
            (
                "abfss://Data@Account.dfs.core.windows.net/x",
                "https://account.blob.core.windows.net/Data/x",
            ),
            (
                "AZ://Container@Account.dfs.core.windows.net/x",
                "az://Container@account/x",
            ),
            ("GS://Bucket/x", "gs://Bucket/x"),
        ] {
            let first = ConfiguredBase::from_url(first, other).expect("a base");
            let second = ConfiguredBase::from_url(second, other).expect("a base");
            assert_eq!(first.container, second.container, "{first:?} {second:?}");
            assert_eq!(first.key_prefix, second.key_prefix, "{first:?} {second:?}");
        }
        assert_eq!(
            ConfiguredBase::from_url("FILE:///x/y", other),
            Some(ConfiguredBase::new("file://", "x/y", other))
        );
        // Any other host is an HTTP store rooted at the host, as before.
        assert_eq!(
            ConfiguredBase::from_url("https://example.com/a/b", other),
            Some(ConfiguredBase::new("https://example.com", "a/b", other))
        );
        // A provider's endpoint with no bucket or container in the URL:
        // no store opens it.
        for none in [
            "https://s3.us-west-2.amazonaws.com",
            "https://account.r2.cloudflarestorage.com",
            "https://account.blob.core.windows.net",
        ] {
            assert_eq!(ConfiguredBase::from_url(none, other), None, "{none:?}");
        }
    }

    /// The same inputs give the same output, and the order of the catalog
    /// rows and of the bases never reaches the result while ids are unique
    /// no global state, clock or iteration order is consulted. Duplicate
    /// collection IDs are still a corrupt catalog input.
    #[test]
    fn attribution_is_deterministic_and_input_order_independent() {
        let first = view();
        let mut reversed_rows = rows();
        reversed_rows.reverse();
        let mut reversed_bases = bases();
        reversed_bases.reverse();
        let second = CatalogView::build(&bases(), &reversed_rows, CatalogRead::Succeeded);
        let third = CatalogView::build(&reversed_bases, &rows(), CatalogRead::Succeeded);
        assert_eq!(first, second);
        assert_eq!(first, third);
        assert_eq!(*first.catalog_read(), CatalogRead::Succeeded);
        let a = row("42", "x", Some("owner-1"), "s3://b/data", None);
        let b = row("42", "x", Some("owner-2"), "s3://b/data", None);
        let key = "data/42/x";
        let a_then_b =
            CatalogView::build(&bases(), &[a.clone(), b.clone()], CatalogRead::Succeeded);
        let b_then_a = CatalogView::build(&bases(), &[b, a], CatalogRead::Succeeded);
        assert_eq!(a_then_b, b_then_a);
        let duplicate = Attribution::Unresolved {
            reason: UnresolvedReason::DuplicateCollectionClaim {
                collection_id: "42".into(),
            },
        };
        assert_eq!(attribute(BUCKET, key, &a_then_b), duplicate);
        assert_eq!(attribute(BUCKET, key, &b_then_a), duplicate);

        let failed = || CatalogRead::Failed {
            error: "catalog: connection refused".to_string(),
        };
        let twice = |roles: [BaseRole; 2]| {
            CatalogView::build(
                &[base(STORE, roles[0]), base(STORE, roles[1])],
                &[],
                failed(),
            )
        };
        let key = "data/orders/x";
        assert_eq!(
            attribute(
                BUCKET,
                key,
                &twice([BaseRole::CollectionStore, BaseRole::Other])
            ),
            Attribution::Unresolved {
                reason: UnresolvedReason::CatalogReadFailed {
                    error: "catalog: connection refused".to_string()
                }
            }
        );
        assert_eq!(
            attribute(
                BUCKET,
                key,
                &twice([BaseRole::Other, BaseRole::CollectionStore])
            ),
            Attribution::Unresolved {
                reason: UnresolvedReason::CatalogReadFailed {
                    error: "catalog: connection refused".to_string()
                }
            }
        );
        assert_eq!(
            failed_view().catalog_read().clone(),
            CatalogRead::Failed {
                error: "catalog: connection refused".to_string()
            }
        );

        let mut keys: Vec<String> = positive_cases()
            .into_iter()
            .map(|(_, key, _)| key)
            .collect();
        keys.extend([
            "data/tenants/key-acme/77/wal/x.log".to_string(),
            "nothing/here".to_string(),
            "data/acme/x".to_string(),
        ]);
        for key in &keys {
            let expected = attribute(BUCKET, key, &first);
            assert_eq!(expected, attribute(BUCKET, key, &first), "{key}");
            for other in [&second, &third] {
                assert_eq!(expected, attribute(BUCKET, key, other), "{key}");
            }
        }
    }

    #[test]
    fn typed_roots_are_registered_from_the_row_whatever_the_typed_paths_gate_says() {
        // The view reads the typed triple off the row; it never reads the
        // environment, so both layouts claim their objects on any boot.
        let identity = CollectionIdentity {
            account_id: 7,
            namespace_id: 5,
            collection_id: 9,
        };
        let view = view();
        assert_eq!(typed_root(identity), "accounts/000007/005/000009/");
        assert_eq!(
            attribute(
                BUCKET,
                &format!("data/tenants/key-acme/{}wal/x.log", typed_root(identity)),
                &view
            ),
            claimed("owner-acme", &typed_root(identity))
        );
        // A row with no typed triple claims no typed root: unclaimed, on a good read, a leftover.
        assert_eq!(
            attribute(
                BUCKET,
                "data/tenants/key-b/accounts/000000/001/000088/x",
                &view
            ),
            unattributed(UnattributedReason::DropLeftover)
        );
    }

    /// The owner of a claimed root is read with the repository's one rule,
    /// `proximadb_tenant::collection_owner`, not off the `owner` field alone:
    /// the `tenant:<id>` tag records the owner, the `owner` field is one only
    /// under `tenant_isolated:true`, and conflicting signals resolve to no
    /// tenant. The three inputs the review ran.
    #[test]
    fn a_rows_owner_is_read_with_the_repositorys_one_rule() {
        let legacy = key(format!("{}/x.pax", legacy_dir("key-acme", "77")));
        let typed = format!(
            "data/tenants/key-acme/{}x.pax",
            typed_root(CollectionIdentity {
                account_id: 7,
                namespace_id: 5,
                collection_id: 9
            })
        );
        #[cfg(feature = "axis")]
        let index = key(
            crate::index::axis::management::manager::AxisManager::index_persist_key(
                "s3://b/idx",
                "77",
            ),
        );

        // 1. The `tenant:` tag alone records the owner.
        let mut tagged = row(
            "77",
            "orders",
            None,
            "s3://b/data/tenants/key-acme",
            Some((7, 5, 9)),
        );
        tagged.config.as_mut().unwrap().tags = vec!["tenant:owner-acme".to_string()];
        assert_eq!(
            collection_owner(&tagged),
            CollectionOwner::Tenant("owner-acme".to_string())
        );
        let view = CatalogView::build(&bases(), &[tagged], CatalogRead::Succeeded);
        assert_eq!(
            attribute(BUCKET, &legacy, &view),
            claimed("owner-acme", "77")
        );
        assert_eq!(
            attribute(BUCKET, &typed, &view),
            claimed("owner-acme", "accounts/000007/005/000009/")
        );
        // The index-persistence file of the same id is never the row's.
        #[cfg(feature = "axis")]
        assert_eq!(
            attribute(BUCKET, &index, &view),
            unattributed(UnattributedReason::IndexPersistKeyAmbiguous)
        );

        // 2. An `owner` field without the isolation flag is a display value,
        //    not ownership: no tenant resolves the row, neither the named one
        //    nor the default. Its bytes are the operator's line.
        let mut display = row("77", "orders", None, "s3://b/data/tenants/key-acme", None);
        display.config.as_mut().unwrap().owner = Some("globex".to_string());
        assert_eq!(collection_owner(&display), CollectionOwner::Unattributed);
        assert!(!proximadb_tenant::collection_visible_to(
            &display,
            Some("globex")
        ));
        let view = CatalogView::build(&bases(), &[display], CatalogRead::Succeeded);
        let got = attribute(BUCKET, &legacy, &view);
        assert_eq!(got, unattributed(UnattributedReason::OwnerAbsent));
        assert_ne!(got.tenant_id(), Some("globex"));
        assert!(got.is_operator_line());

        // 3. Conflicting signals: no tenant may resolve the row, so the scan
        //    does not guess either. Unresolved, naming the row and the tenants.
        let mut conflicting = row(
            "77",
            "orders",
            None,
            "s3://b/data/tenants/key-acme",
            Some((7, 5, 9)),
        );
        {
            let config = conflicting.config.as_mut().unwrap();
            config.tags = vec![
                "tenant:owner-acme".to_string(),
                proximadb_tenant::ownership::TENANT_ISOLATED_TAG.to_string(),
            ];
            config.owner = Some("globex".to_string());
        }
        assert_eq!(
            collection_owner(&conflicting),
            CollectionOwner::Conflicting(vec!["globex".to_string(), "owner-acme".to_string()])
        );
        assert!(!proximadb_tenant::collection_visible_to(
            &conflicting,
            Some("owner-acme")
        ));
        let view = CatalogView::build(&bases(), &[conflicting], CatalogRead::Succeeded);
        let expected = Attribution::Unresolved {
            reason: UnresolvedReason::ConflictingOwners {
                collection_id: "77".to_string(),
                tenants: vec!["globex".to_string(), "owner-acme".to_string()],
            },
        };
        assert_eq!(attribute(BUCKET, &legacy, &view), expected);
        assert!(attribute(BUCKET, &legacy, &view).is_unresolved());
        assert!(!attribute(BUCKET, &legacy, &view).is_operator_line());
        #[cfg(feature = "axis")]
        assert_eq!(
            attribute(BUCKET, &index, &view),
            unattributed(UnattributedReason::IndexPersistKeyAmbiguous)
        );
        assert_eq!(
            attribute(BUCKET, &typed, &view),
            Attribution::Unresolved {
                reason: UnresolvedReason::ConflictingOwners {
                    collection_id: "accounts/000007/005/000009/".to_string(),
                    tenants: vec!["globex".to_string(), "owner-acme".to_string()],
                }
            }
        );

        // An index file keyed by a name is nobody's file, whoever is named
        // like it and under how many owners: no index-persistence key is billed.
        #[cfg(feature = "axis")]
        let both = vec![
            row("91", "shared", Some("owner-c"), "s3://b/data", None),
            row("92", "shared", Some("owner-c"), "s3://b/data", None),
            row("93", "split", Some("owner-c"), "s3://b/data", None),
            row("94", "split", Some("owner-d"), "s3://b/data", None),
        ];
        #[cfg(feature = "axis")]
        let view = CatalogView::build(&bases(), &both, CatalogRead::Succeeded);
        #[cfg(feature = "axis")]
        let file = |name: &str| {
            key(
                crate::index::axis::management::manager::AxisManager::index_persist_key(
                    "s3://b/idx",
                    name,
                ),
            )
        };
        #[cfg(feature = "axis")]
        {
            let unclaimed = unattributed(UnattributedReason::IndexPersistKeyAmbiguous);
            assert_eq!(attribute(BUCKET, &file("shared"), &view), unclaimed);
            assert_eq!(attribute(BUCKET, &file("split"), &view), unclaimed);
        }
    }

    /// Rule four. A key under a collection-store base that is no collection
    /// root — not an operator prefix, not a tenant-named layout, not a typed
    /// root, not an index file, not an id the catalog knows or a decimal id —
    /// is unresolved while the catalog read failed, because the scan cannot
    /// rule on it, and names no tenant once the read succeeded. The same for
    /// a key with an empty segment and for the bare base.
    #[test]
    fn a_key_at_a_collection_store_that_is_no_collection_root_waits_for_the_catalog() {
        let unresolved = Attribution::Unresolved {
            reason: UnresolvedReason::CatalogReadFailed {
                error: "catalog: connection refused".to_string(),
            },
        };
        for key in [
            "data/some-other-object",
            "data/tenants/key-acme/notes.txt",
            "data/logs/segment-0001.log",
            "data/tenants//77/x.pax",
            "data/tenants/77//x.pax",
            "data",
        ] {
            let failed = attribute(BUCKET, key, &failed_view());
            assert_eq!(failed, unresolved, "{key}");
            assert!(failed.is_unresolved(), "{key}");
            assert!(!failed.is_operator_line(), "{key}");
            let ok = attribute(BUCKET, key, &view());
            assert_eq!(
                ok,
                unattributed(UnattributedReason::KeyNamesNoTenant),
                "{key}"
            );
        }
        // A canonical collection ID needs positive catalog or retirement evidence.
        for key in ["data/tenants/key-acme/770/x.pax", "data/770/x.pax"] {
            assert_eq!(attribute(BUCKET, key, &failed_view()), unresolved, "{key}");
            assert_eq!(
                attribute(BUCKET, key, &view()),
                unattributed(UnattributedReason::DropLeftover),
                "{key}"
            );
        }
        // …and a non-decimal id is a root when a live row carries it.
        let legacy_id = CatalogView::build(
            &bases(),
            &[row(
                "legacy-1",
                "orders",
                Some("owner-acme"),
                "s3://b/data",
                None,
            )],
            CatalogRead::Succeeded,
        );
        assert_eq!(
            attribute(BUCKET, "data/legacy-1/x.pax", &legacy_id),
            claimed("owner-acme", "legacy-1")
        );
        // Elsewhere a failed read changes nothing: the key simply names no tenant.
        assert_eq!(
            attribute(
                BUCKET,
                &under("s3://b/warehouse", "other/x"),
                &failed_view()
            ),
            unattributed(UnattributedReason::KeyNamesNoTenant)
        );
    }

    /// A key that starts with a typed root at the top of its base reads two
    /// ways: as the typed root of collection (a, n, c), or as the
    /// string-resolved account render with `n` as the tenant. A live row that
    /// claims the typed root, at the location it records, owns the key; with
    /// no claiming row it is Unattributed, naming both readings, and never a
    /// drop leftover. A row is the owner only at the location its storage
    /// assignment records; two rows with one id are a corrupt catalog.
    #[test]
    fn typed_roots_two_readings_locations_and_duplicate_rows() {
        let identity = CollectionIdentity {
            account_id: 7,
            namespace_id: 5,
            collection_id: 9,
        };
        let root = typed_root(identity);
        let render = DrPathBuilder::build_from_parts_with_account(
            Some("000007"),
            "005",
            "000009",
            "orders",
            pc(),
        )
        .unwrap()
        .root_prefix();
        assert_eq!(render, format!("{root}orders/"));
        let ambiguous = Attribution::Unattributed {
            reason: UnattributedReason::AmbiguousTypedRoot {
                typed_root: root.clone(),
                account_render: render.clone(),
            },
        };
        let mut configured = bases();
        configured.push(base("s3://b/other-store", BaseRole::CollectionStore));
        configured.push(base("s3://other/data", BaseRole::CollectionStore));
        let available = CatalogView::build(&configured, &rows(), CatalogRead::Succeeded);
        let same_location = CatalogView::build(
            &configured,
            &[row(
                "77",
                "orders",
                Some("owner-acme"),
                STORE,
                Some((7, 5, 9)),
            )],
            CatalogRead::Succeeded,
        );
        let empty = CatalogView::build(&configured, &[], CatalogRead::Succeeded);
        let mismatch = Attribution::Unattributed {
            reason: UnattributedReason::CollectionLocationMismatch {
                collection_id: root.clone(),
            },
        };
        // A typed collection created without a tenant writes at the top of
        // its store, and every object below its root has a fourth segment.
        let key = under(STORE, &format!("{render}data/x.parquet"));
        assert_eq!(
            attribute(BUCKET, &key, &same_location),
            claimed("owner-acme", &root)
        );
        assert_eq!(attribute(BUCKET, &key, &empty), ambiguous);
        assert!(attribute(BUCKET, &key, &empty).is_operator_line());
        assert_ne!(
            attribute(BUCKET, &key, &empty),
            unattributed(UnattributedReason::DropLeftover)
        );
        // The claiming row records the tenant root `key-acme`: not here.
        assert_eq!(attribute(BUCKET, &key, &available), mismatch);
        // At a base of another role the claiming row is never at home.
        let on_warehouse = under("s3://b/warehouse", &format!("{render}data/x.parquet"));
        assert_eq!(attribute(BUCKET, &on_warehouse, &empty), ambiguous);
        assert_eq!(attribute(BUCKET, &on_warehouse, &same_location), mismatch);
        // The claiming row's owner happens to be the second segment: still
        // the row's owner, read off the row.
        let same = CatalogView::build(
            &configured,
            &[row("55", "orders", Some("005"), STORE, Some((7, 5, 9)))],
            CatalogRead::Succeeded,
        );
        assert_eq!(attribute(BUCKET, &key, &same), claimed("005", &root));
        let failed = CatalogView::build(
            &configured,
            &[],
            CatalogRead::Failed {
                error: "down".into(),
            },
        );
        assert!(attribute(BUCKET, &key, &failed).is_unresolved());

        let assigned_typed = format!("data/tenants/key-acme/{root}wal/x.log");
        let assigned_legacy = "data/tenants/key-acme/77/data/x.pax";
        assert_eq!(
            attribute(BUCKET, &assigned_typed, &available),
            claimed("owner-acme", &root)
        );
        assert_eq!(
            attribute(BUCKET, assigned_legacy, &available),
            claimed("owner-acme", "77")
        );

        for (container, key, id) in [
            (
                BUCKET,
                format!("other-store/tenants/key-acme/{root}wal/x.log"),
                root.as_str(),
            ),
            (
                BUCKET,
                format!("data/tenants/key-b/{root}wal/x.log"),
                root.as_str(),
            ),
            (BUCKET, under(STORE, &root), root.as_str()),
            (BUCKET, "data/77/data/x.pax".into(), "77"),
            (
                BUCKET,
                "other-store/tenants/key-acme/77/data/x.pax".into(),
                "77",
            ),
            ("s3://other", assigned_legacy.into(), "77"),
        ] {
            assert_eq!(
                attribute(container, &key, &available),
                Attribution::Unattributed {
                    reason: UnattributedReason::CollectionLocationMismatch {
                        collection_id: id.into()
                    },
                },
                "{container}/{key}"
            );
        }
        assert_eq!(
            attribute(BUCKET, &under(STORE, &root), &same_location),
            claimed("owner-acme", &root)
        );

        let partial = CatalogView::build(
            &configured,
            &rows(),
            CatalogRead::Failed {
                error: "incomplete inventory".into(),
            },
        );
        for key in [
            assigned_typed.as_str(),
            assigned_legacy,
            "data/tenants/key-b/88/data/x.pax",
        ] {
            assert_eq!(
                attribute(BUCKET, key, &partial),
                Attribution::Unresolved {
                    reason: UnresolvedReason::CatalogReadFailed {
                        error: "incomplete inventory".into()
                    }
                }
            );
        }

        let conflicting_ids = CatalogView::build(
            &configured,
            &[
                row(
                    "77",
                    "orders",
                    Some("owner-acme"),
                    "s3://b/data/tenants/key-acme",
                    Some((7, 5, 9)),
                ),
                row(
                    "77",
                    "other",
                    Some("different"),
                    "s3://b/data/tenants/key-b",
                    Some((7, 5, 10)),
                ),
            ],
            CatalogRead::Succeeded,
        );
        assert_eq!(
            attribute(BUCKET, &assigned_typed, &conflicting_ids),
            Attribution::Unresolved {
                reason: UnresolvedReason::DuplicateCollectionClaim {
                    collection_id: "77".into()
                },
            }
        );
        let mut duplicate = rows();
        duplicate.push(row(
            "178",
            "other",
            Some("different"),
            STORE,
            Some((7, 5, 9)),
        ));
        let duplicate = CatalogView::build(&configured, &duplicate, CatalogRead::Succeeded);
        assert_eq!(
            attribute(BUCKET, &assigned_typed, &duplicate),
            Attribution::Unresolved {
                reason: UnresolvedReason::DuplicateCollectionClaim {
                    collection_id: root
                },
            }
        );
    }

    #[test]
    fn a_typed_shaped_key_that_is_no_identity_names_no_tenant() {
        // `web` decodes past u16; `500000` decodes past u32.
        for shape in [
            "accounts/000007/web/000009/orders/data/x.parquet",
            "accounts/500000/005/000009/orders/data/x.parquet",
            "accounts/000007/web/000009/",
        ] {
            assert!(
                DrCollectionPath::parse_typed_root_prefix(shape).is_some(),
                "{shape}"
            );
            assert!(
                DrCollectionPath::parse_typed_root_prefix(shape)
                    .and_then(|root| root.identity())
                    .is_none(),
                "{shape}"
            );
            let got = attribute(BUCKET, &under(STORE, shape), &view());
            assert_eq!(
                got,
                unattributed(UnattributedReason::TypedShapeWithoutIdentity),
                "{shape}"
            );
            assert!(got.is_operator_line(), "{shape}");
            assert_eq!(got.tenant_id(), None, "{shape}");
            let failed = attribute(BUCKET, &under(STORE, shape), &failed_view());
            assert!(failed.is_unresolved(), "{shape}");
            assert_eq!(
                failed,
                Attribution::Unresolved {
                    reason: UnresolvedReason::CatalogReadFailed {
                        error: "catalog: connection refused".to_string()
                    }
                },
                "{shape}"
            );
            // At a base of any other role the read does not matter.
            let on_warehouse = under("s3://b/warehouse", shape);
            for v in [&view(), &failed_view()] {
                assert_eq!(
                    attribute(BUCKET, &on_warehouse, v),
                    unattributed(UnattributedReason::TypedShapeWithoutIdentity),
                    "{shape}"
                );
            }
        }
        // `acme01`, `web`, `ns0001` are themselves 6, 3 and 6 characters wide:
        // typed-shaped without an identity, the same finding.

        assert!(
            DrCollectionPath::parse_typed_root_prefix("accounts/acme01/web/ns0001/x").is_some()
        );
        assert_eq!(
            attribute(
                BUCKET,
                &under("s3://b/warehouse", "accounts/acme01/web/ns0001/x"),
                &view()
            ),
            unattributed(UnattributedReason::TypedShapeWithoutIdentity)
        );
        // The control: the same ids at other widths are a tenant root.
        assert_eq!(
            attribute(
                BUCKET,
                &under("s3://b/warehouse", "accounts/acme/web/ns/x"),
                &view()
            ),
            named("web")
        );
    }

    /// A `file://` root matches in `attribute`, with and without its trailing
    /// slash. `from_url` gives its container as `file://`; the comparison used
    /// to strip that to `file:/`, so nothing under such a root was ever read.
    #[test]
    fn a_file_root_matches_with_and_without_its_trailing_slash() {
        let mut roots = bases();
        roots.push(base("file:///x/data", BaseRole::Other));
        roots.push(base("file:///x/documents", BaseRole::Other));
        roots.push(base("file:///x/store/", BaseRole::CollectionStore));
        let mut collections = rows();
        collections[0]
            .storage_assignment
            .as_mut()
            .unwrap()
            .base_location = "file:///x/store/tenants/key-acme".into();
        let view = CatalogView::build(&roots, &collections, CatalogRead::Succeeded);
        let shared = unattributed(UnattributedReason::SharedDocumentWal);
        for container in ["file://", "file:///"] {
            for key in [
                "x/data/document_wal/wal_00000000.log",
                "x/documents/document_wal/wal_00000000.log",
            ] {
                assert_eq!(
                    attribute(container, key, &view),
                    shared,
                    "{container} {key}"
                );
            }
            // A collection store on a file root is read like any other.
            assert_eq!(
                attribute(container, "x/store/tenants/key-acme/77/x.pax", &view),
                claimed("owner-acme", "77"),
                "{container}"
            );
            assert_eq!(
                attribute(container, "x/store/data/acme/x", &view),
                named("acme"),
                "{container}"
            );
        }
        // The spelling the comparison must never produce again.
        assert_eq!(
            attribute("file:/", "x/data/document_wal/wal_00000000.log", &view),
            Attribution::Unresolved {
                reason: UnresolvedReason::NotUnderConfiguredRoot
            }
        );
        // A container with an authority, with and without the slash.
        let mut host = bases();
        host.push(base("file://srv/x/data", BaseRole::Other));
        let view = CatalogView::build(&host, &rows(), CatalogRead::Succeeded);
        for container in ["file://srv", "file://srv/"] {
            assert_eq!(
                attribute(container, "x/data/document_wal/wal_00000000.log", &view),
                shared,
                "{container}"
            );
        }
        assert_eq!(
            ConfiguredBase::from_url("file:///x/data", BaseRole::Other),
            Some(ConfiguredBase::new("file://", "x/data", BaseRole::Other))
        );
    }

    /// Two shapes that name no tenant and were read as one, and the native
    /// catalog's own `metadata/` files, which came back unattributed and are
    /// the server's.
    #[test]
    fn the_placeholder_tenant_the_default_tenant_and_the_native_catalogs_files() {
        let view = view();
        // The record store's placeholder for "no tenant was resolved" is not a
        // tenant: the warehouse writes the same one.
        let record_store = object_store_write_base_path(
            &CatalogTableSchema::new("orders").with_object_id(4242),
            None,
        )
        .unwrap();
        let warehouse = resolve_materialize_prefix(
            crate::services::dml::DEFAULT_TENANT_PLACEHOLDER,
            "ns_1",
            None,
            pc(),
            "orders",
        )
        .unwrap();
        assert!(record_store.starts_with("data/default_tenant/"));
        assert!(warehouse.starts_with("data/default_tenant/"));
        for (base_url, path) in [
            (STORE, format!("{record_store}data/x.parquet")),
            ("s3://b/warehouse", format!("{warehouse}/data/x.parquet")),
        ] {
            let key = under(base_url, &path);
            let got = attribute(BUCKET, &key, &view);
            assert_eq!(
                got,
                unattributed(UnattributedReason::NoTenantResolved),
                "{key}"
            );
            assert_eq!(got.tenant_id(), None, "{key}");
            assert!(got.is_operator_line(), "{key}");
            assert!(!got.is_unresolved(), "{key}");
            // The placeholder is ASCII: the store's encoder leaves it alone.
            assert_eq!(encoded(&key), key);
        }
        let tenant = "default_tenant";
        let reserved = DrPathBuilder::build_tenant_system(None, tenant).unwrap();
        for prefix in [
            reserved.metering_subprefix(),
            reserved.trace_subprefix(),
            reserved.cache_subprefix(),
        ] {
            assert_eq!(
                attribute(BUCKET, &under(STORE, &format!("{prefix}snapshot")), &view),
                named(tenant)
            );
        }
        let account = DrPathBuilder::build_from_parts_with_account(
            Some("acct"),
            tenant,
            "ns_1",
            "orders",
            pc(),
        )
        .unwrap()
        .root_prefix();
        assert_eq!(
            attribute(
                BUCKET,
                &under(STORE, &format!("{account}data/x.parquet")),
                &view
            ),
            named(tenant)
        );
        // The diagnostic still reports the segment literally.
        assert_eq!(
            tenant_named_in_key("data/default_tenant/x").as_deref(),
            Some("default_tenant")
        );
        // The default tenant proper is a tenant …
        assert_eq!(
            attribute(BUCKET, &under(STORE, "data/default/x"), &view),
            named("default")
        );
        // … while its graph keeps a bare id and names none.
        let bare = Cold::key_for(
            &GraphNodeKey::new(
                scoped_graph_id(proximadb_tenant::DEFAULT_TENANT, "kg").unwrap(),
                "n1",
            )
            .canonical_oid(),
        )
        .to_string();
        assert_eq!(
            attribute(BUCKET, &under(STORE, &bare), &view),
            unattributed(UnattributedReason::DefaultTenantGraph)
        );

        // The native catalog's own files are the server's, whatever the
        // catalog read says and at which base the catalog is rooted.
        for key in [
            "_syscat/index.json",
            "metadata/namespaces.json",
            "metadata/object_index.json",
            "metadata/tables/default/orders.json",
            "metadata/tables/a/b/orders.json",
        ] {
            for v in [&view, &failed_view()] {
                assert_eq!(
                    attribute(BUCKET, &under(META, key), v),
                    operator(OperatorReason::FallbackCatalog),
                    "{key}"
                );
            }
            assert_eq!(
                attribute(BUCKET, &under(STORE, key), &view),
                operator(OperatorReason::FallbackCatalog),
                "{key}"
            );
        }
    }

    /// The shared WAL segments. Production writes the documents of every
    /// collection the document surface created to one directory of
    /// `wal_{index:08}.log` segments, and every trace to another. No key can
    /// split a file, so the segments belong to no tenant and the catalog is
    /// never asked.
    #[test]
    fn shared_wal_segments_belong_to_no_tenant() {
        // The builders, and their inverses.
        assert_eq!(DOCUMENT_WAL_DIR, "document_wal");
        assert_eq!(document_wal_dir("s3://b/meta"), "s3://b/meta/document_wal");
        assert_eq!(OBSERVABILITY_WAL_DIR, "observability_wal");
        assert_eq!(
            observability_wal_dir("/data/observability"),
            "/data/observability/observability_wal"
        );
        assert_eq!(wal_segment_name(0), "wal_00000000.log");
        assert_eq!(wal_segment_name(u32::MAX), "wal_4294967295.log");
        for index in [0u32, 7, 4294967295] {
            let name = wal_segment_name(index);
            assert_eq!(parse_wal_segment_index(&name), Some(index), "{name}");
            assert_eq!(
                parse_wal_segment_index(&format!("{}/{}", document_wal_dir("s3://b/meta"), name)),
                Some(index)
            );
        }
        assert_eq!(parse_wal_segment_index("wal_00000000.txt"), None);
        assert_eq!(
            parse_wal_segment_index("manifest_00000000000000000000.jsonl"),
            None
        );
        // Pinned: the writer's own parser is lenient on the width the builder
        // emits. `wal_0000000.log` (seven digits) reads back as segment 0. The
        // builder is injective; its inverse admits more than the builder writes.
        // The WAL's discovery depends on that parser, so it is not tightened
        // here; the attribution rule keys on the directory, not the name.
        assert_eq!(parse_wal_segment_index("wal_0000000.log"), Some(0));
        assert_eq!(parse_wal_segment_index("wal_0.log"), Some(0));
        for key in [
            "document_wal",
            "document_wal/",
            "document_wal/wal_00000000.log",
        ] {
            assert!(is_document_wal_key(key), "{key}");
        }
        for key in [
            "",
            "document_walx/wal_00000000.log",
            "data/document_wal/x",
            "x/document_wal",
            "/document_wal",
            "observability_wal/wal_00000000.log",
        ] {
            assert!(!is_document_wal_key(key), "{key:?}");
        }
        assert!(is_observability_wal_key(
            "observability_wal/wal_00000001.log"
        ));
        assert!(!is_observability_wal_key("document_wal/wal_00000001.log"));
        assert!(!is_observability_wal_key("observability_walx/x"));

        // Where production puts them: below the metadata URL.
        let document = format!(
            "{}/{}",
            document_wal_dir("s3://b/meta"),
            wal_segment_name(0)
        );
        let observability = format!(
            "{}/{}",
            observability_wal_dir("s3://b/ops"),
            wal_segment_name(1)
        );
        assert_eq!(document, "s3://b/meta/document_wal/wal_00000000.log");
        assert_eq!(
            observability,
            "s3://b/ops/observability_wal/wal_00000001.log"
        );
        // The fixture configures no `ops` base, so one is added here: part 2
        // registers each root the server writes to.
        let mut with_ops = bases();
        with_ops.push(base("s3://b/ops", BaseRole::Other));
        let view = CatalogView::build(&with_ops, &rows(), CatalogRead::Succeeded);
        let failed = CatalogView::build(
            &with_ops,
            &[],
            CatalogRead::Failed {
                error: "catalog: connection refused".to_string(),
            },
        );
        for (key, reason) in [
            (key(document), UnattributedReason::SharedDocumentWal),
            (
                key(observability),
                UnattributedReason::SharedObservabilityWal,
            ),
        ] {
            for v in [&view, &failed] {
                let got = attribute(BUCKET, &key, v);
                assert_eq!(got, unattributed(reason.clone()), "{key}");
                assert!(got.is_operator_line(), "{key}");
                assert!(!got.is_unresolved(), "{key}");
                assert_eq!(got.tenant_id(), None, "{key}");
            }
            assert_eq!(tenant_named_in_key(&key), None, "{key}");
        }
        // The same layouts under a storage location or a warehouse root: the
        // rule keys on the layout, not on the base.
        for base_url in [STORE, "s3://b/warehouse"] {
            assert_eq!(
                attribute(
                    BUCKET,
                    &under(base_url, &format!("{DOCUMENT_WAL_DIR}/wal_00000000.log")),
                    &view
                ),
                unattributed(UnattributedReason::SharedDocumentWal)
            );
        }
        // A tenant literally named `document_wal` keeps its own data.
        assert_eq!(
            attribute(BUCKET, &under(STORE, "data/document_wal/x"), &view),
            named("document_wal")
        );
    }

    /// An index-persistence file is never billed to a tenant, with the real
    /// `AxisManager` writing the files. The SST flush path keys the manager
    /// by the collection id; the external-collection service now keys it by
    /// the registry id (`ext_<32 hex>`), but a file it wrote before
    /// 2026-12-04 is keyed by the spec's NAME, which nothing validates: an
    /// external collection named `77` wrote the very key collection 77 does,
    /// and the key cannot say which. With a live row 77 owned by acme, the
    /// file is still not acme's. Unattributed
    /// with its own reason, on a good read and on a failed one alike (the
    /// catalog is not consulted).
    #[cfg(feature = "axis")]
    #[tokio::test]
    async fn an_index_persistence_file_is_never_billed_to_a_tenant() {
        use crate::index::AxisConfig;
        use crate::storage::persistence::filesystem::FilesystemFactory;
        use proximadb_records::EmbeddingCell;
        use std::sync::Arc;
        let idx = tempfile::tempdir().expect("tempdir");
        let url = format!("file://{}", idx.path().display());
        let mut manager = AxisManager::new(AxisConfig::default())
            .await
            .expect("axis manager");
        manager.set_filesystem_factory(Arc::new(
            FilesystemFactory::create_default()
                .await
                .expect("filesystem factory"),
        ));
        manager.set_index_persist_url(url.clone());
        let batch = |prefix: &str| {
            (0..40usize)
                .map(|i| {
                    let mut x = vec![0.0f32; 8];
                    x[i % 8] = 1.0;
                    x[(i / 8 + 1) % 8] += 0.5;
                    proximadb_records::ProximaRecord {
                        oid: format!("{prefix}{i}"),
                        tenant_id: "t1".to_string(),
                        embeddings: vec![EmbeddingCell::new_fp32("t", "dense_vector", 8, x)],
                        ..Default::default()
                    }
                })
                .collect::<Vec<_>>()
        };
        // Collection 77's own file, then a pre-2026-12-04 external
        // collection named `77` (the service then keyed by name), then
        // another external key and a dropped id.
        for keyed_by in ["77", "77", "ext_docs", "78"] {
            assert!(
                manager
                    .rebuild_and_swap_ivf_index(keyed_by, &batch(keyed_by))
                    .await
                    .expect("rebuild"),
                "{keyed_by}"
            );
        }
        drop(manager);
        fn walk(root: &std::path::Path, dir: &std::path::Path, out: &mut Vec<String>) {
            let Ok(entries) = std::fs::read_dir(dir) else {
                return;
            };
            for entry in entries.flatten() {
                if entry.path().is_dir() {
                    walk(root, &entry.path(), out);
                } else {
                    out.push(
                        entry
                            .path()
                            .strip_prefix(root)
                            .expect("below the root")
                            .to_string_lossy()
                            .into_owned(),
                    );
                }
            }
        }
        let mut written = Vec::new();
        walk(idx.path(), idx.path(), &mut written);
        written.sort();
        assert_eq!(written, ["77/ivf.bin", "78/ivf.bin", "ext_docs/ivf.bin"]);
        // The key as a `file://` store holds it: the path below the scheme,
        // without its leading slash.
        let root = idx
            .path()
            .to_string_lossy()
            .strip_prefix('/')
            .unwrap_or("")
            .to_string();
        let base = ConfiguredBase::from_url(&url, BaseRole::IndexPersistence).unwrap();
        let bases = std::slice::from_ref(&base);
        let rows = vec![row("77", "orders", Some("owner-acme"), "s3://b/data", None)];
        let good = CatalogView::build(bases, &rows, CatalogRead::Succeeded);
        let failed = CatalogView::build(
            bases,
            &rows,
            CatalogRead::Failed {
                error: "catalog: connection refused".to_string(),
            },
        );
        let ambiguous = unattributed(UnattributedReason::IndexPersistKeyAmbiguous);
        for rel in &written {
            let key = format!("{root}/{rel}");
            let found = attribute("file://", &key, &good);
            eprintln!("axis manager wrote {rel} -> {found:?}");
            assert_eq!(found, ambiguous, "{rel}");
            assert_ne!(found.tenant_id(), Some("owner-acme"), "{rel}");
            assert_eq!(attribute("file://", &key, &failed), ambiguous, "{rel}");
        }
    }

    /// Two server files that name no tenant are the operator's, through the
    /// builders' own inverses: the graph collection registry, one file below
    /// the metadata base, and the coordination lock, one file in every local
    /// root a process owns. The lock is read first and at any depth: below a
    /// data-directory base its key starts like a tenant's.
    #[tokio::test]
    async fn the_registry_and_the_coordination_lock_are_the_servers() {
        use crate::services::graph_collection::GraphCollectionService;
        use proximadb_runtime_common::file_lock::{
            AccessMode, FileLockManager, is_coordination_lock_key,
        };
        assert_eq!(
            GraphCollectionService::REGISTRY_FILE,
            "graph_collections.json"
        );
        for (base, expected) in [
            ("s3://b/meta", "s3://b/meta/graph_collections.json"),
            ("s3://b/meta/", "s3://b/meta/graph_collections.json"),
            ("/srv/meta", "/srv/meta/graph_collections.json"),
        ] {
            assert_eq!(GraphCollectionService::registry_url(base), expected);
            assert!(GraphCollectionService::is_registry_key(
                "graph_collections.json"
            ));
            assert!(GraphCollectionService::is_registry_key(
                "graph_collections.json.tmp"
            ));
            for no in [
                "",
                "graph_collections",
                "graph_collections.jsonx",
                "x/graph_collections.json",
            ] {
                assert!(!GraphCollectionService::is_registry_key(no), "{no:?}");
            }
        }
        let view = view();
        for key in ["graph_collections.json", "graph_collections.json.tmp"] {
            for v in [&view, &failed_view()] {
                assert_eq!(
                    attribute(BUCKET, &under(META, key), v),
                    operator(OperatorReason::GraphRegistry),
                    "{key}"
                );
            }
        }
        assert_eq!(
            attribute(BUCKET, &under(META, "graph_collections.jsonx"), &view),
            unattributed(UnattributedReason::KeyNamesNoTenant)
        );

        // The lock, with the real manager: it creates the file in the root.
        let data = tempfile::tempdir().expect("tempdir");
        let lock = FileLockManager::acquire(data.path(), AccessMode::Exclusive).expect("lock");
        let root = data
            .path()
            .to_string_lossy()
            .strip_prefix('/')
            .unwrap_or("")
            .to_string();
        let mut written = Vec::new();
        for entry in std::fs::read_dir(data.path()).expect("read dir").flatten() {
            written.push(
                entry
                    .path()
                    .strip_prefix(data.path())
                    .expect("below the root")
                    .to_string_lossy()
                    .into_owned(),
            );
        }
        written.sort();
        assert_eq!(written, ["access.lock"]);
        let base = ConfiguredBase::from_url(
            &format!("file://{}", data.path().display()),
            BaseRole::CollectionStore,
        )
        .unwrap();
        let bases = std::slice::from_ref(&base);
        for v in [
            CatalogView::build(bases, &[], CatalogRead::Succeeded),
            CatalogView::build(
                bases,
                &[],
                CatalogRead::Failed {
                    error: "catalog: connection refused".to_string(),
                },
            ),
        ] {
            assert_eq!(
                attribute("file://", &format!("{root}/access.lock"), &v),
                operator(OperatorReason::CoordinationLock)
            );
        }
        drop(lock);
        assert!(is_coordination_lock_key("data/write_buffer/access.lock"));
        assert!(!is_coordination_lock_key("access.lock.bak"));
        assert_eq!(
            attribute(
                BUCKET,
                &under(STORE, "data/write_buffer/access.lock"),
                &view
            ),
            named("write_buffer")
        );
        assert_eq!(
            attribute(BUCKET, &under(STORE, "access.lock"), &view),
            unattributed(UnattributedReason::KeyNamesNoTenant)
        );
        // What merely ends like it is no lock file.
        let none = unattributed(UnattributedReason::KeyNamesNoTenant);
        assert_eq!(
            attribute(BUCKET, &under(STORE, "access.lock.bak"), &view),
            none
        );
        // And the tenant-named rule is untouched for a real tenant.
        assert_eq!(
            attribute(BUCKET, &under(STORE, "data/write_buffer/77/x.pax"), &view),
            named("write_buffer")
        );
    }

    /// A base recorded with a trailing slash gives `base//queue`, so the
    /// event log's key carries one empty segment. It is the builder's own,
    /// and the key still names its tenant: the empty-segment guard must not
    /// hide it. The keys come from the builders, as the queue writes them.
    #[cfg(feature = "axis")]
    #[test]
    fn an_event_log_base_recorded_with_a_trailing_slash_still_names_its_tenant() {
        use crate::index::axis::eventlog::event_log::{event_log_queue_url, event_log_state_path};
        let view = view();
        let named_key = |collection: &str| {
            event_log_state_path(
                &event_log_queue_url("s3://b/data/tenants/key-acme/"),
                collection,
            )["s3://b/data/".len()..]
                .to_string()
        };
        assert_eq!(
            named_key("77"),
            "tenants/key-acme//queue/queue/77/state.json"
        );
        assert_eq!(
            attribute(BUCKET, &under(STORE, &named_key("77")), &view),
            claimed("owner-acme", "77")
        );
        assert_eq!(
            attribute(BUCKET, &under("s3://b/warehouse", &named_key("77")), &view),
            unattributed(UnattributedReason::KeyNamesNoTenant)
        );
        // A tenant the ingress would refuse names nobody.
        assert_eq!(
            attribute(
                BUCKET,
                &under(STORE, "tenants/_op//queue/queue/77/state.json"),
                &view
            ),
            Attribution::Unattributed {
                reason: UnattributedReason::CollectionLocationMismatch {
                    collection_id: "77".into()
                },
            }
        );
        // A location recorded with a trailing slash: the bare key is resolved
        // by collection id at a collection store, as the unslashed one is.
        let bare = event_log_state_path(&event_log_queue_url("s3://b/data/"), "99");
        assert_eq!(bare, "s3://b/data//queue/queue/99/state.json");
        let bare = key(&bare);
        assert_eq!(bare, "data//queue/queue/99/state.json");
        assert_eq!(attribute(BUCKET, &bare, &view), claimed("owner-c", "99"));
        assert_eq!(
            attribute(BUCKET, &bare, &failed_view()),
            Attribution::Unresolved {
                reason: UnresolvedReason::CatalogReadFailed {
                    error: "catalog: connection refused".to_string()
                }
            }
        );
        assert_eq!(
            attribute(BUCKET, &under("s3://b/warehouse", &bare), &view),
            unattributed(UnattributedReason::KeyNamesNoTenant)
        );
        assert_eq!(
            attribute(
                BUCKET,
                &under(STORE, "/tenants/key-acme/queue/queue/77/state.json"),
                &view
            ),
            claimed("owner-acme", "77")
        );
        // A second empty segment is nobody's key.
        for none in [
            "tenants/key-acme///queue/queue/77/state.json",
            "//queue/queue/77/state.json",
        ] {
            assert_eq!(
                attribute(BUCKET, &under(STORE, none), &view),
                unattributed(UnattributedReason::KeyNamesNoTenant),
                "{none}"
            );
        }
    }

    /// The graph engine's own storage, reproduced with the real engine: a
    /// named tenant's graph is the tenant's; the default tenant's, with a
    /// bare id, names none. The keys are the files the engine wrote, read
    /// through a `file://` base.
    #[tokio::test]
    async fn the_graph_engine_storage_names_its_tenant() {
        use crate::graph::OrionGraphEngine;
        use proximadb_graph_model::Node;
        let tmp = tempfile::tempdir().expect("tempdir");
        let base_url = format!("file://{}", tmp.path().display());
        let node = |id: &str| Node {
            id: id.to_string(),
            labels: vec!["T".to_string()],
            properties: std::collections::HashMap::new(),
            embedding: None,
            created_at_ms: 0,
            updated_at_ms: 0,
        };
        fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            let Ok(entries) = std::fs::read_dir(dir) else {
                return;
            };
            for entry in entries.flatten() {
                if entry.path().is_dir() {
                    walk(&entry.path(), out);
                } else {
                    out.push(entry.path());
                }
            }
        }
        let mut written = Vec::new();
        for scoped in ["acme/kg1", "kg0"] {
            let engine = OrionGraphEngine::with_persistence_for_graph(
                scoped.to_string(),
                base_url.clone(),
                true,
                crate::graph::unified_wal_factory(),
            )
            .await
            .expect("engine with persistence");
            engine.create_node(node("n1")).await.expect("node");
            // A snapshot. For a scoped graph id on a `file://` base
            // `save_snapshot` fails: the file name embeds the id's `/`, so the
            // write lands in a directory nobody creates
            // (`crates/modalities/proximadb-orion-engine/src/persistence.rs:625`,
            // older code; found while building this step). So this test
            // snapshots the default tenant's graph only; a named tenant's
            // snapshot stays a constructed key in the rule table.
            if let Some(persistence) = engine.persistence().cloned() {
                if let Err(error) = persistence.save_snapshot(&engine, 1).await {
                    eprintln!("save_snapshot for {scoped} failed: {error}");
                }
            }
            let dir = tmp.path().join("graphs").join(scoped);
            let mut found = Vec::new();
            walk(&dir, &mut found);
            assert!(
                !found.is_empty(),
                "the engine wrote under {}",
                dir.display()
            );
            assert!(
                found
                    .iter()
                    .any(|p| p.to_string_lossy().contains("/data/wal/")),
                "the engine's WAL is under data/wal"
            );
            written.extend(found);
        }
        let store = ConfiguredBase::from_url(&base_url, BaseRole::CollectionStore).unwrap();
        assert_eq!(store.container, "file://");
        let view = CatalogView::build(std::slice::from_ref(&store), &[], CatalogRead::Succeeded);
        // The key as a `file://` store holds it: the path below the scheme,
        // without its leading slash.
        let root = tmp
            .path()
            .to_string_lossy()
            .strip_prefix('/')
            .unwrap_or("")
            .to_string();
        for path in written {
            let key = path.to_string_lossy();
            let key = key.strip_prefix('/').unwrap_or(&key);
            let rel = key.strip_prefix(&root).unwrap_or(key);
            assert!(rel.starts_with("/graphs/"), "{rel}");
            let expected = if rel.starts_with("/graphs/acme/") {
                named("acme")
            } else {
                unattributed(UnattributedReason::DefaultTenantGraph)
            };
            let found = attribute("file://", key, &view);
            eprintln!("graph engine wrote {rel} -> {found:?}");
            assert_eq!(found, expected, "{rel}");
            assert!(!found.is_unresolved(), "{rel}");
        }
    }

    /// The audit log is the server's own record. The AXIS event log is the
    /// collection's: its key names the tenant when the collection's base
    /// does, and otherwise it is resolved by collection id, like a legacy
    /// root, with the same guard for what may be an id.
    #[cfg(feature = "axis")]
    #[test]
    fn the_audit_log_is_the_servers_and_the_event_log_is_the_collections() {
        use crate::index::axis::eventlog::event_log::event_log_events_dir;
        let view = view();
        let audit = operator(OperatorReason::AuditLog);
        for key in [
            "auditlog",
            "auditlog/partition_00000/event_0000000001.bin",
            "auditlog/acme-user/event_0000000002.bin",
            "auditlog/entity_acme_user/snapshot_0000000100.json",
        ] {
            for v in [&view, &failed_view()] {
                assert_eq!(attribute(BUCKET, &under(META, key), v), audit, "{key}");
            }
        }
        let none = unattributed(UnattributedReason::KeyNamesNoTenant);
        for key in [
            "auditlogx/partition_00000/event_0000000001.bin",
            "x/auditlog/event_0000000001.bin",
            "audit",
            "",
        ] {
            assert_eq!(attribute(BUCKET, &under(META, key), &view), none, "{key:?}");
        }

        // The event log belongs to the row with a verified physical assignment.
        let queue = event_log_queue_url("s3://b/data/tenants/key-acme");
        assert_eq!(queue, "s3://b/data/tenants/key-acme/queue");
        let named_key = |collection: &str| {
            event_log_state_path(&queue, collection)["s3://b/data/".len()..].to_string()
        };
        assert_eq!(
            named_key("77"),
            "tenants/key-acme/queue/queue/77/state.json"
        );
        assert_eq!(
            attribute(BUCKET, &under(STORE, &named_key("77")), &view),
            claimed("owner-acme", "77")
        );
        assert_eq!(
            attribute(BUCKET, &under("s3://b/warehouse", &named_key("77")), &view),
            none
        );
        let events = event_log_events_dir(&queue, "77");
        let events = events["s3://b/data/".len()..].to_string();
        assert_eq!(events, "tenants/key-acme/queue/queue/77/events/");
        let first = format!("{}0001.bin", &events);
        assert_eq!(
            attribute(BUCKET, &under(STORE, &first), &view),
            claimed("owner-acme", "77")
        );
        // A different tenant prefix cannot claim the live collection.
        assert_eq!(
            attribute(
                BUCKET,
                &under(STORE, "tenants/_op/queue/queue/77/state.json"),
                &view
            ),
            Attribution::Unattributed {
                reason: UnattributedReason::CollectionLocationMismatch {
                    collection_id: "77".into()
                },
            }
        );
        // A single `queue` is not the layout: the id is read as `queue`, which
        // is no collection id, so the key names nobody.
        assert_eq!(
            attribute(
                BUCKET,
                &under(STORE, "tenants/key-acme/queue/77/state.json"),
                &view
            ),
            none
        );

        // A base that names no tenant: by collection id, as a legacy root.
        let bare = |collection: &str| {
            event_log_state_path(&event_log_queue_url("s3://b/data"), collection)
                ["s3://b/data/".len()..]
                .to_string()
        };
        assert_eq!(bare("77"), "queue/queue/77/state.json");
        assert_eq!(
            attribute(BUCKET, &under(STORE, &bare("99")), &view),
            claimed("owner-c", "99")
        );
        assert_eq!(
            attribute(BUCKET, &under(STORE, &bare("78")), &view),
            unattributed(UnattributedReason::DropLeftover)
        );
        assert_eq!(
            attribute(BUCKET, &under(STORE, &bare("78")), &failed_view()),
            Attribution::Unresolved {
                reason: UnresolvedReason::CatalogReadFailed {
                    error: "catalog: connection refused".to_string()
                }
            }
        );
        // Not an id and no live row: not a collection root; rule four.
        assert_eq!(
            attribute(BUCKET, &under(STORE, &bare("orders")), &view),
            unattributed(UnattributedReason::DropLeftover)
        );
        // The bare shape is a collection root at a collection store only.
        assert_eq!(
            attribute(BUCKET, &under("s3://b/warehouse", &bare("77")), &view),
            none
        );
    }

    // ── Encoded keys (see "Encoded keys" in the module docs) ───────────────

    /// The form a key takes on the store: `object_store::path::Path::from`
    /// percent-encodes each segment. Both stacks reach S3 and Azure through
    /// it; the leaf GCS backend stores the raw string instead.
    fn encoded(key: &str) -> String {
        object_store::path::Path::from(key.to_string()).to_string()
    }

    /// The ASCII characters `object_store` escapes that the ingress and
    /// `DrPathBuilder::validate_id` both let a tenant hold. Each is wrapped
    /// in `a…b` to exercise the encoding of ordinary tenant segments.
    fn encoded_ascii_tenants() -> Vec<String> {
        let mut tenants = Vec::new();
        for ch in [
            '{', '^', '}', '%', '`', ']', '"', '>', '[', '~', '<', '#', '|', '*', '?',
        ] {
            tenants.push(format!("a{ch}b"));
        }
        tenants
    }

    /// The record store, the warehouse and the tenant-system subtrees build
    /// `data/{tenant}/…` (or `accounts/{account}/{tenant}/…`) through
    /// `DrPathBuilder`, which admits ASCII ids only. For every admitted id the
    /// store's encoder changes, the engine names the tenant that was written,
    /// from the encoded key and from the raw one alike.
    #[test]
    fn a_tenant_read_from_a_drpath_key_survives_the_stores_encoder() {
        let view = view();
        let mut tenants = encoded_ascii_tenants();
        tenants.push("acme".to_string());
        for tenant in &tenants {
            let legacy = DrPathBuilder::build_from_parts(tenant, "ns_1", "orders", pc())
                .unwrap()
                .root_prefix();
            let account = DrPathBuilder::build_from_parts_with_account(
                Some("acct"),
                tenant,
                "ns_1",
                "orders",
                pc(),
            )
            .unwrap()
            .root_prefix();
            let system = DrPathBuilder::build_tenant_system(None, tenant)
                .unwrap()
                .metering_subprefix();
            let record_store = object_store_write_base_path(
                &CatalogTableSchema::new("orders").with_object_id(4242),
                Some(&TenantContext::for_tenant_id(tenant)),
            )
            .unwrap();
            let warehouse =
                resolve_materialize_prefix(tenant, "ns_1", None, pc(), "orders").unwrap();
            let paths = [
                (STORE, format!("{legacy}segments/x.pax")),
                (STORE, format!("{account}segments/x.pax")),
                (STORE, format!("{system}storage/snapshot-1.json")),
                (STORE, format!("{record_store}data/x.parquet")),
                ("s3://b/warehouse", format!("{warehouse}/data/x.parquet")),
            ];
            for (base_url, path) in &paths {
                let on_store = encoded(path);
                // The encoder must have changed the key, or this case proves nothing.
                assert_eq!(on_store.contains('%'), tenant != "acme", "{path}");
                for (form, key) in [("raw", path.clone()), ("encoded", on_store)] {
                    let got = attribute(BUCKET, &under(base_url, &key), &view);
                    let expected = if form == "encoded" && tenant != "acme" {
                        Attribution::Unattributed {
                            reason: UnattributedReason::AmbiguousTenantEncoding,
                        }
                    } else {
                        named(tenant)
                    };
                    assert_eq!(got, expected, "{form}: {base_url}/{key}");
                }
                assert_eq!(
                    tenant_named_in_key(&encoded(&format!("{system}x"))),
                    (tenant == "acme").then(|| tenant.clone()),
                    "{tenant:?}"
                );
            }
        }
    }

    /// A named tenant's graph key is built through the segment encoder
    /// (`ColdGraphRecordStore::key_for`, which is `Path::from`). The graph
    /// guard admits non-ASCII ids too. From the once-encoded key and from the
    /// raw one, the engine names the tenant that was written. This does NOT
    /// exercise `ProximaObjectStore::full_path`, which the cold store's write
    /// passes through next and which encodes a second time under a prefixed
    /// root: see "Encoded keys" and the collision test below.
    #[test]
    fn a_tenant_read_from_a_graph_key_survives_the_stores_encoder() {
        let view = view();
        let mut tenants = encoded_ascii_tenants();
        tenants.extend(["acme", "é", "中", "tenant-é"].map(str::to_string));
        for tenant in &tenants {
            let oid =
                GraphNodeKey::new(scoped_graph_id(tenant, "kg").unwrap(), "n1").canonical_oid();
            let raw = format!("graph-cold/{oid}");
            let on_store = Cold::key_for(&oid).to_string();
            // The store's key is the segment encoder's form of the raw key
            // (`key_for` does not pass `full_path`; a prefixed store would
            // encode it again).
            assert_eq!(on_store, encoded(&raw), "{tenant:?}");
            assert_eq!(on_store.contains('%'), tenant != "acme", "{tenant:?}");
            let prefixed =
                proximadb_object_store::ProximaObjectStore::from_url("memory:///graph").unwrap();
            let physical = prefixed.full_path(&Cold::key_for(&oid)).to_string();
            assert_eq!(
                attribute(BUCKET, &physical, &view),
                named(tenant),
                "{physical}"
            );
        }
    }

    /// The layouts that encode the tenant themselves — MLflow's length and
    /// hex, the spill's `_XX` — are ASCII by construction: for every id they
    /// admit, the built key holds no `%`, the store's encoder leaves it
    /// byte-identical, and the engine names the tenant from either form.
    #[test]
    fn self_encoding_layouts_are_unchanged_by_the_stores_encoder() {
        let view = view();
        let mut tenants = encoded_ascii_tenants();
        // `a%20b` and `a%5Fb` are valid escape sequences: a second decode would
        // turn them into `a b` (refused) and `a_b` (another tenant).
        tenants.extend(["acme", "é", "中", "a b", "a/b", "a%20b", "a%5Fb"].map(str::to_string));
        for tenant in &tenants {
            let admitted = validate_request_tenant(tenant).is_ok();
            let mlflow = artifact_tenant_prefix(tenant).unwrap();
            assert!(!mlflow.contains('%'), "{tenant:?}");
            let mlflow_path = format!("{mlflow}/exp/run/x");
            assert_eq!(encoded(&mlflow_path), mlflow_path, "{tenant:?}");
            let spill_path = format!(
                "{}/spill-0000000000000001.parquet",
                spill_partition_key(tenant, "orders")
            );
            assert!(!spill_path.contains('%'), "{tenant:?}");
            assert_eq!(encoded(&spill_path), spill_path, "{tenant:?}");
            for (base_url, path) in [
                ("s3://b/mlflow", mlflow_path.as_str()),
                ("s3://b/spill", spill_path.as_str()),
            ] {
                for key in [path.to_string(), encoded(path)] {
                    let got = attribute(BUCKET, &under(base_url, &key), &view);
                    if admitted {
                        assert_eq!(got, named(tenant), "{base_url}/{key}");
                    } else {
                        // An id the ingress refuses names nobody, whatever wrote it.
                        assert_eq!(
                            got,
                            unattributed(UnattributedReason::KeyNamesNoTenant),
                            "{base_url}/{key}"
                        );
                    }
                    assert!(!got.is_unresolved(), "{base_url}/{key}");
                }
            }
        }
    }

    #[test]
    fn raw_and_encoded_tenant_keys_fail_closed_when_they_collide() {
        let view = view();
        let expected = Attribution::Unattributed {
            reason: UnattributedReason::AmbiguousTenantEncoding,
        };
        for key in ["data/%25C3%25A9/x", "data/%C3%A9/x"] {
            assert_eq!(attribute(BUCKET, &under(STORE, key), &view), expected);
        }
        let once = object_store::path::Path::from("graph-cold/graph/é/kg/node/n1");
        let prefixed =
            proximadb_object_store::ProximaObjectStore::from_url("memory:///data").unwrap();
        let on_store = prefixed.full_path(&once).to_string();
        assert_eq!(on_store, "data/graph-cold/graph/%25C3%25A9/kg/node/n1");
        assert_eq!(attribute(BUCKET, &on_store, &view), named("é"));
    }

    #[test]
    fn provider_aliases_match_the_container_names_used_by_list() {
        for (configured, listed) in [
            ("s3a://b/root", "s3://b"),
            ("gcs://b/root", "gs://b"),
            ("abfs://b/root", "az://b"),
            ("azure://b/root", "az://b"),
            ("adls://b/root", "az://b"),
            ("adl://b/root", "az://b"),
            (
                "abfss://b@account.dfs.core.windows.net/root",
                "az://b@account",
            ),
            ("gcs://b/root", "gs://b"),
        ] {
            let base = ConfiguredBase::from_url(configured, BaseRole::Other).unwrap();
            let view = CatalogView::build(&[base], &[], CatalogRead::Succeeded);
            assert_eq!(attribute(listed, "root/data/acme/x", &view), named("acme"));
        }
    }

    #[test]
    fn an_unqualified_azure_container_cannot_choose_between_accounts() {
        let first =
            ConfiguredBase::from_url("abfss://b@first.dfs.core.windows.net/root", BaseRole::Other)
                .unwrap();
        let second = ConfiguredBase::from_url(
            "abfss://b@second.dfs.core.windows.net/root",
            BaseRole::Other,
        )
        .unwrap();
        let view = CatalogView::build(&[first, second], &[], CatalogRead::Succeeded);
        assert_eq!(
            attribute("az://b", "root/data/acme/x", &view),
            Attribution::Unresolved {
                reason: UnresolvedReason::AmbiguousContainer
            }
        );
        assert_eq!(
            attribute("az://b@first", "root/data/acme/x", &view),
            named("acme")
        );
    }

    #[test]
    fn a_qualified_azure_listing_can_use_its_configured_nested_root() {
        let parent = ConfiguredBase::from_url("az://b/root", BaseRole::Other).unwrap();
        let nested = ConfiguredBase::from_url(
            "abfss://b@first.dfs.core.windows.net/root/spill",
            BaseRole::RelationalSpill,
        )
        .unwrap();
        for bases in [[parent.clone(), nested.clone()], [nested, parent]] {
            let view = CatalogView::build(&bases, &[], CatalogRead::Succeeded);
            assert_eq!(
                attribute(
                    "az://b",
                    "root/spill/acme/orders/spill-0000000000000001.parquet",
                    &view
                ),
                Attribution::Unresolved {
                    reason: UnresolvedReason::AmbiguousContainer
                }
            );
            assert_eq!(
                attribute(
                    "az://b@first",
                    "root/spill/acme/orders/spill-0000000000000001.parquet",
                    &view
                ),
                named("acme")
            );
        }
    }

    #[test]
    fn azure_catalog_claims_require_the_physical_account() {
        let row = row(
            "77",
            "orders",
            Some("owner-acme"),
            "abfss://b@first.dfs.core.windows.net/root",
            None,
        );
        let unqualified = CatalogView::build(
            &[base("az://b/root", BaseRole::CollectionStore)],
            std::slice::from_ref(&row),
            CatalogRead::Succeeded,
        );
        assert_eq!(
            attribute("az://b", "root/77/data/x.pax", &unqualified),
            Attribution::Unattributed {
                reason: UnattributedReason::CollectionLocationMismatch {
                    collection_id: "77".into()
                },
            }
        );
        let qualified = CatalogView::build(
            &[
                base("az://b@first/root", BaseRole::CollectionStore),
                base("az://b@second/root", BaseRole::CollectionStore),
            ],
            &[row],
            CatalogRead::Succeeded,
        );
        assert_eq!(
            attribute("az://b@first", "root/77/data/x.pax", &qualified),
            claimed("owner-acme", "77")
        );
        assert_eq!(
            attribute("az://b@second", "root/77/data/x.pax", &qualified),
            Attribution::Unattributed {
                reason: UnattributedReason::CollectionLocationMismatch {
                    collection_id: "77".into()
                },
            }
        );
    }

    #[test]
    fn spill_root_uses_its_writer_layout_for_reserved_shaped_tenants() {
        let base = ConfiguredBase::from_url("s3://b/spill", BaseRole::RelationalSpill).unwrap();
        let view = CatalogView::build(&[base], &[], CatalogRead::Succeeded);
        for tenant in ["metadata", "auditlog", "graph-cold", "graph-cold-seg"] {
            let key = format!("spill/{tenant}/orders/spill-0000000000000001.parquet");
            assert_eq!(attribute("s3://b", &key, &view), named(tenant));
        }
    }

    #[test]
    fn graph_payload_does_not_choose_between_bare_and_scoped_readings() {
        let view = view();
        for marker in ["node", "edge"] {
            let key = format!("graph-cold/graph/acme/{marker}/{marker}/n");
            assert_eq!(
                attribute(BUCKET, &under("s3://b/graph", &key), &view),
                Attribution::Unattributed {
                    reason: UnattributedReason::AmbiguousGraphScope
                }
            );
        }
    }

    #[test]
    fn root_collisions_are_order_independent() {
        let spill = ConfiguredBase::from_url("s3://b/shared", BaseRole::RelationalSpill).unwrap();
        let storage = ConfiguredBase::from_url("s3://b/shared", BaseRole::CollectionStore).unwrap();
        for bases in [[spill.clone(), storage.clone()], [storage, spill]] {
            let view = CatalogView::build(&bases, &[], CatalogRead::Succeeded);
            assert_eq!(
                attribute(
                    "s3://b",
                    "shared/metadata/orders/spill-0000000000000001.parquet",
                    &view
                ),
                Attribution::Unresolved {
                    reason: UnresolvedReason::ConflictingBaseRoles
                }
            );
        }
    }

    #[test]
    fn ancestor_inventory_does_not_bill_a_nested_collection_as_a_tenant_path() {
        let ancestor = base("s3://b", BaseRole::CollectionStore);
        let key = "data/tenants/key-acme/77/data/x.pax";
        // On a good read the two readings are a finding; on a failed read the
        // collection-root reading is the catalog's to settle: unresolved.
        let good = CatalogView::build(
            std::slice::from_ref(&ancestor),
            &rows(),
            CatalogRead::Succeeded,
        );
        assert_eq!(
            attribute(BUCKET, key, &good),
            Attribution::Unattributed {
                reason: UnattributedReason::AmbiguousCollectionLocation
            }
        );
        let failed = CatalogView::build(
            std::slice::from_ref(&ancestor),
            &rows(),
            CatalogRead::Failed {
                error: "incomplete".into(),
            },
        );
        assert_eq!(
            attribute(BUCKET, key, &failed),
            Attribution::Unresolved {
                reason: UnresolvedReason::CatalogReadFailed {
                    error: "incomplete".into()
                }
            }
        );
        // At an ancestor of another role, the same.
        let other = base("s3://b", BaseRole::Other);
        let failed_other = CatalogView::build(
            std::slice::from_ref(&other),
            &[],
            CatalogRead::Failed {
                error: "incomplete".into(),
            },
        );
        assert!(attribute(BUCKET, key, &failed_other).is_unresolved());
        let nested = row(
            "42",
            "nested",
            Some("other-owner"),
            "s3://b/data/acme",
            None,
        );
        let nested_view = CatalogView::build(
            std::slice::from_ref(&ancestor),
            &[nested],
            CatalogRead::Succeeded,
        );
        // Without the row the nested store is invisible, and the key reads
        // only as the tenant-named layout: the caller registers every
        // storage location as a base of its own (see "Bases").
        let no_rows = CatalogView::build(&[ancestor], &[], CatalogRead::Succeeded);
        for key in [
            "data/acme/42/data/x.pax",
            "data/acme/42/wal/wal_0.log",
            "data/acme/42/write_buffer/wal_0.log",
        ] {
            assert_eq!(
                attribute(BUCKET, key, &nested_view),
                Attribution::Unattributed {
                    reason: UnattributedReason::AmbiguousCollectionLocation
                },
                "{key}"
            );
            assert_eq!(attribute(BUCKET, key, &no_rows), named("acme"), "{key}");
        }
        // A MATERIALIZEd table, keyed by its object id, is the tenant-named
        // layout `data/{tenant}/{namespace}/{oid}/…`, never a nested store.
        assert_eq!(
            attribute(
                BUCKET,
                "data/acme/ns_default/4242/data/part-0.parquet",
                &nested_view
            ),
            named("acme")
        );
    }

    #[test]
    fn persisted_axis_layouts_stay_recognizable_without_the_writer_feature() {
        let catalog = view();
        assert_eq!(
            attribute(
                BUCKET,
                "data/tenants/key-acme/queue/queue/77/state.json",
                &catalog
            ),
            claimed("owner-acme", "77")
        );
        assert_eq!(
            attribute(BUCKET, "data/queue/queue/99/state.json", &catalog),
            claimed("owner-c", "99")
        );
        assert_eq!(
            attribute(BUCKET, "idx/77/ivf.bin", &catalog),
            unattributed(UnattributedReason::IndexPersistKeyAmbiguous)
        );
        // An index file outside the index-persistence root is read by the
        // layout it lies in, like any other key there.
        for key in ["data/123/ivf.bin", "data/123/projection/ivf.bin"] {
            assert_eq!(
                attribute(BUCKET, key, &catalog),
                unattributed(UnattributedReason::DropLeftover),
                "{key}"
            );
        }
        assert_eq!(
            attribute(
                BUCKET,
                "data/tenants/key-acme/77/indexes/projection/ivf.bin",
                &catalog
            ),
            claimed("owner-acme", "77")
        );
        assert_eq!(
            attribute(
                BUCKET,
                "data/graphs/acme/kg/snapshots/projection/ivf.bin",
                &catalog
            ),
            named("acme")
        );
        for topic in ["metadata", "auditlog", "document_wal", "graph-cold-seg"] {
            let relative = proximadb_queue::layout::segment_key(topic, 0, 1);
            assert_eq!(
                attribute(BUCKET, &format!("queue/{relative}"), &catalog),
                unattributed(UnattributedReason::QueueObject)
            );
        }
    }

    /// Every `{collection}/ivf.bin` under the index-persistence base is
    /// Unattributed, `IndexPersistKeyAmbiguous`: whether a live collection
    /// has that id, another is named like it, the row records no owner, or
    /// the catalog read failed. The catalog is never consulted there.
    #[test]
    fn an_index_persistence_key_is_never_billed_whatever_the_catalog_says() {
        let store = ConfiguredBase::from_url("s3://b/index", BaseRole::IndexPersistence).unwrap();
        let ambiguous = unattributed(UnattributedReason::IndexPersistKeyAmbiguous);
        let rows = vec![
            row("77", "ordinary", Some("acme"), "s3://b/data", None),
            row("91", "77", Some("globex"), "s3://b/data", None),
            row("79", "x", None, "s3://b/data", None),
        ];
        for read in [
            CatalogRead::Succeeded,
            CatalogRead::Failed {
                error: "down".into(),
            },
        ] {
            let view = CatalogView::build(std::slice::from_ref(&store), &rows, read);
            for name in ["77", "79", "ext_docs", "123456"] {
                let key = format!("index/{name}/ivf.bin");
                assert_eq!(attribute("s3://b", &key, &view), ambiguous, "{key}");
            }
            // Anything else at that base is rule four's, which reads nothing.
            assert_eq!(
                attribute("s3://b", "index/77/ivf.json", &view),
                unattributed(UnattributedReason::KeyNamesNoTenant)
            );
        }
    }

    #[test]
    fn raw_percent_literals_and_encoded_root_prefixes_are_supported() {
        let base = ConfiguredBase::from_url("gs://b/root~", BaseRole::Other).unwrap();
        let view = CatalogView::build(&[base], &[], CatalogRead::Succeeded);
        assert_eq!(
            attribute("gs://b", "root%7E/data/%41/x", &view),
            named("%41")
        );
        assert_eq!(
            attribute("gs://b", "root~/data/%c3%a9/x", &view),
            named("%c3%a9")
        );
    }

    #[test]
    fn physical_cold_root_is_derived_from_the_wrapper_base() {
        let base =
            ConfiguredBase::from_url("gs://b/root%41~?inventory=query", BaseRole::Other).unwrap();
        let view = CatalogView::build(&[base], &[], CatalogRead::Succeeded);
        let wrapper = proximadb_object_store::ProximaObjectStore::from_url(
            "memory:///root%41~?inventory=query",
        )
        .unwrap();
        let raw = Cold::key_for("graph/acme/kg/node/n");
        let physical = wrapper.full_path(&raw).to_string();
        assert_eq!(physical, "rootA%7E/graph-cold/graph/acme/kg/node/n");
        assert_eq!(attribute("gs://b", &physical, &view), named("acme"));
    }

    #[test]
    fn graph_payload_can_share_the_basename_of_a_local_lock() {
        let view = view();
        assert_eq!(
            attribute(
                BUCKET,
                &under("s3://b/graph", "graph-cold/graph/acme/kg/node/access.lock"),
                &view
            ),
            named("acme")
        );
        assert_eq!(
            attribute(
                BUCKET,
                &under("s3://b/graph", "graph-cold/graph/_kg/node/node/n"),
                &view
            ),
            unattributed(UnattributedReason::DefaultTenantGraph)
        );
    }

    #[test]
    fn tenant_and_path_guard_reject_dot_segments() {
        let view = view();
        for (key, reason) in [
            ("data/%2E/x", UnattributedReason::AmbiguousTenantEncoding),
            ("data/./x", UnattributedReason::KeyNamesNoTenant),
        ] {
            assert_eq!(
                attribute(BUCKET, &under(STORE, key), &view),
                Attribution::Unattributed { reason }
            );
        }
        assert_eq!(
            attribute(BUCKET, &under(STORE, "data/sales.us/x"), &view),
            named("sales.us")
        );
        assert!(
            object_store_write_base_path(
                &CatalogTableSchema::new("orders").with_object_id(4242),
                Some(&TenantContext::for_tenant_id("."))
            )
            .is_err()
        );
        assert!(validate_request_tenant(".").is_err());
        assert!(DrPathBuilder::validate_id("tenant_id", ".").is_err());
        assert!(scoped_graph_id(".", "kg").is_err());
        assert!(validate_request_tenant("sales.us").is_ok());
        assert!(DrPathBuilder::validate_id("tenant_id", "sales.us").is_ok());
    }

    /// A row whose storage assignment records no location that parses as a
    /// URL (none at all, or a bare path) keeps its claim: ids are unique,
    /// and there is no recorded location to contradict the key. A row that
    /// records a location claims only there.
    #[test]
    fn a_row_without_a_comparable_location_keeps_its_claim() {
        let key = key(format!("{}/x.pax", legacy_dir("key-acme", "77")));
        let mut no_assignment = row("77", "orders", Some("owner-acme"), STORE, None);
        no_assignment.storage_assignment = None;
        let bare_path = row("77", "orders", Some("owner-acme"), "/srv/pdb/d1", None);
        for row in [no_assignment, bare_path] {
            let view = CatalogView::build(&bases(), &[row], CatalogRead::Succeeded);
            assert_eq!(attribute(BUCKET, &key, &view), claimed("owner-acme", "77"));
        }
        let elsewhere = CatalogView::build(
            &bases(),
            &[row("77", "orders", Some("owner-acme"), STORE, None)],
            CatalogRead::Succeeded,
        );
        assert_eq!(
            attribute(BUCKET, &key, &elsewhere),
            unattributed(UnattributedReason::CollectionLocationMismatch {
                collection_id: "77".into()
            })
        );
    }

    /// A typed claim from a row whose storage assignment is a bare path
    /// (no location to compare) is accepted only at a collection store. At a
    /// base of another role nothing places the collection there: a key of
    /// the account-render shape under the warehouse is not billed to the
    /// typed row's owner.
    #[test]
    fn a_location_less_typed_row_claims_only_at_a_collection_store() {
        let victim = row(
            "31",
            "orders",
            Some("victim"),
            "/srv/pdb/d1",
            Some((1, 2, 3)),
        );
        let view = CatalogView::build(&bases(), &[victim], CatalogRead::Succeeded);
        let root = typed_root(CollectionIdentity {
            account_id: 1,
            namespace_id: 2,
            collection_id: 3,
        });
        assert_eq!(root, "accounts/000001/002/000003/");
        let on_warehouse = under("s3://b/warehouse", &format!("{root}orders/data/x.parquet"));
        let got = attribute(BUCKET, &on_warehouse, &view);
        assert_eq!(
            got,
            unattributed(UnattributedReason::CollectionLocationMismatch {
                collection_id: root.clone()
            })
        );
        assert_ne!(got.tenant_id(), Some("victim"));
        assert_eq!(
            attribute(BUCKET, &under(STORE, &format!("{root}data/x.pax")), &view),
            claimed("victim", &root)
        );
    }

    /// The same row listed twice is one claim, not a corrupt catalog; two
    /// rows on one id that differ in owner or location still are.
    #[test]
    fn the_same_row_listed_twice_is_one_claim() {
        let acme = row(
            "77",
            "orders",
            Some("owner-acme"),
            "s3://b/data/tenants/key-acme",
            None,
        );
        let key = key(format!("{}/x.pax", legacy_dir("key-acme", "77")));
        let twice = CatalogView::build(
            &bases(),
            &[acme.clone(), acme.clone()],
            CatalogRead::Succeeded,
        );
        assert_eq!(attribute(BUCKET, &key, &twice), claimed("owner-acme", "77"));
        // Rows that differ only where billing does not look (a name) give
        // the same claim; a different owner is a different row.
        let mut renamed = acme.clone();
        renamed.config.as_mut().unwrap().name = "renamed".into();
        let same = CatalogView::build(&bases(), &[acme.clone(), renamed], CatalogRead::Succeeded);
        assert_eq!(attribute(BUCKET, &key, &same), claimed("owner-acme", "77"));
        let other = row(
            "77",
            "orders",
            Some("owner-b"),
            "s3://b/data/tenants/key-acme",
            None,
        );
        let two = CatalogView::build(&bases(), &[acme, other], CatalogRead::Succeeded);
        assert_eq!(
            attribute(BUCKET, &key, &two),
            Attribution::Unresolved {
                reason: UnresolvedReason::DuplicateCollectionClaim {
                    collection_id: "77".into()
                }
            }
        );
    }

    /// Who pays and whether a listing may delete are separate questions. A
    /// drop leftover is billed to the operator AND refused for deletion: a
    /// listing cannot tell a dropped collection's leftover from a live
    /// collection the catalog read missed. No attribution authorises a
    /// deletion.
    #[test]
    fn a_drop_leftover_is_billed_to_the_operator_and_never_deletable() {
        let leftover = key(format!("{}/x.pax", legacy_dir("key-gone", "123456")));
        let got = attribute(BUCKET, &leftover, &view());
        assert_eq!(got, unattributed(UnattributedReason::DropLeftover));
        assert!(got.is_operator_line());
        assert!(!got.is_unresolved());
        assert_eq!(
            got.may_delete_from_listing(),
            Err(DeletionRefusal::OwnershipUnverified)
        );
        // Every other state is refused too, each with its reason.
        let live = key(format!("{}/x.pax", legacy_dir("key-acme", "77")));
        assert_eq!(
            attribute(BUCKET, &live, &view()).may_delete_from_listing(),
            Err(DeletionRefusal::Owned)
        );
        assert_eq!(
            attribute(
                BUCKET,
                &under(META, "auditlog/partition_00000/e.bin"),
                &view()
            )
            .may_delete_from_listing(),
            Err(DeletionRefusal::Owned)
        );
        assert_eq!(
            attribute(BUCKET, &leftover, &failed_view()).may_delete_from_listing(),
            Err(DeletionRefusal::Unresolved)
        );
        for case in positive_cases() {
            assert!(
                attribute(BUCKET, &case.1, &view())
                    .may_delete_from_listing()
                    .is_err(),
                "{}",
                case.0
            );
        }
    }

    /// A server-like inventory, attributed against a view built the way
    /// production builds it (`CatalogView::build`, the read succeeded, no
    /// extra inputs). The coordination locks and the index-persistence files
    /// are written by the real lock manager and the real AXIS manager; every
    /// other key comes from the path builder its production writer calls.
    /// On a good read nothing is unresolved, every key gets the owner the
    /// table below says, and no key is billed to a tenant that does not own
    /// it. On a failed read every key only the catalog can settle is
    /// unresolved.
    #[cfg(feature = "axis")]
    #[tokio::test]
    async fn a_realistic_inventory_is_billable_and_bills_only_owners() {
        use crate::index::AxisConfig;
        use crate::index::axis::eventlog::event_log::event_log_events_dir;
        use crate::services::graph_collection::GraphCollectionService;
        use crate::storage::persistence::filesystem::FilesystemFactory;
        use crate::storage::trait_components::path_resolver::{
            collection_index_path_typed, collection_wal_path_typed,
        };
        use proximadb_orion_engine::persistence::{graph_data_dir, graph_snapshots_dir};
        use proximadb_records::EmbeddingCell;
        use proximadb_runtime_common::file_lock::{AccessMode, FileLockManager};
        use std::sync::Arc;

        let tmp = tempfile::tempdir().expect("tempdir");
        let root = tmp.path().display().to_string();
        let url = |sub: &str| format!("file://{root}/{sub}");
        // A `file://` store holds the key as the path below the scheme.
        let fkey = |full: &str| {
            full.strip_prefix("file:///")
                .expect("a file url")
                .to_string()
        };
        let data_dir = format!("file://{root}");
        let store = url("d1");
        let metadata = url("metadata");
        let warehouse = url("warehouse");
        let wal = url("wal");
        let index_root = url("axis_indexes");
        let spill = url("spill");
        let queue = url("queue");
        let mlflow = url("mlflow");
        let bases = vec![
            base(&data_dir, BaseRole::Other),
            base(&store, BaseRole::CollectionStore),
            base(&metadata, BaseRole::Other),
            base(&warehouse, BaseRole::Other),
            base(&wal, BaseRole::CollectionWal),
            base(&index_root, BaseRole::IndexPersistence),
            base(&spill, BaseRole::RelationalSpill),
            base(&queue, BaseRole::Queue),
            base(&mlflow, BaseRole::Other),
        ];

        // The rows as the collection manager's create records them: the
        // tenant root as the storage assignment, the owner stamped.
        let acme_base = StoragePath::tenant_root_path(&store, "acme");
        let globex_base = StoragePath::tenant_root_path(&store, "globex");
        let globex_id = CollectionIdentity {
            account_id: 3,
            namespace_id: 4,
            collection_id: 102,
        };
        let plain_id = CollectionIdentity {
            account_id: 3,
            namespace_id: 1,
            collection_id: 103,
        };
        let dropped_typed = CollectionIdentity {
            account_id: 3,
            namespace_id: 1,
            collection_id: 199,
        };
        let rows = vec![
            row("101", "orders", Some("acme"), &acme_base, None),
            row(
                "102",
                "events",
                Some("globex"),
                &globex_base,
                Some((3, 4, 102)),
            ),
            // Created without a tenant: no owner, the store itself as base.
            row("103", "notes", None, &store, Some((3, 1, 103))),
            row("105", "plain", None, &store, None),
        ];
        let good = CatalogView::build(&bases, &rows, CatalogRead::Succeeded);
        let failed = CatalogView::build(
            &bases,
            &[],
            CatalogRead::Failed {
                error: "catalog: connection refused".into(),
            },
        );

        // The real writers: the coordination lock in two local roots, and
        // AXIS index persistence for a live id, an external collection's
        // name and a dropped id.
        for dir in ["d1", "write_buffer"] {
            std::fs::create_dir_all(tmp.path().join(dir)).expect("mkdir");
        }
        let store_lock =
            FileLockManager::acquire(&tmp.path().join("d1"), AccessMode::Exclusive).expect("lock");
        let buffer_lock =
            FileLockManager::acquire(&tmp.path().join("write_buffer"), AccessMode::Exclusive)
                .expect("lock");
        let mut axis = AxisManager::new(AxisConfig::default())
            .await
            .expect("axis manager");
        axis.set_filesystem_factory(Arc::new(
            FilesystemFactory::create_default()
                .await
                .expect("filesystem factory"),
        ));
        axis.set_index_persist_url(index_root.clone());
        for keyed_by in ["101", "ext_docs", "104"] {
            let batch = (0..40usize)
                .map(|i| {
                    let mut x = vec![0.0f32; 8];
                    x[i % 8] = 1.0;
                    x[(i / 8 + 1) % 8] += 0.5;
                    proximadb_records::ProximaRecord {
                        oid: format!("{keyed_by}{i}"),
                        tenant_id: "acme".to_string(),
                        embeddings: vec![EmbeddingCell::new_fp32("t", "dense_vector", 8, x)],
                        ..Default::default()
                    }
                })
                .collect::<Vec<_>>();
            assert!(
                axis.rebuild_and_swap_ivf_index(keyed_by, &batch)
                    .await
                    .expect("rebuild")
            );
        }
        drop(axis);
        let mut written = Vec::new();
        for dir in [
            tmp.path().join("d1"),
            tmp.path().join("write_buffer"),
            tmp.path().join("axis_indexes"),
        ] {
            for entry in walkdir_files(&dir) {
                written.push(fkey(&format!("file://{}", entry.display())));
            }
        }
        written.sort();
        let lock_keys: Vec<_> = written
            .iter()
            .filter(|k| k.ends_with(".lock"))
            .cloned()
            .collect();
        assert_eq!(lock_keys.len(), 2, "{written:?}");

        let claimed_101 = claimed("acme", "101");
        // The local-volume WAL, through the disk manager's own builder.
        let wal_disk = crate::storage::persistence::write_ahead_log::disk_manager::WriteAheadLogDiskManager::new(
            Arc::new(
                FilesystemFactory::create_default()
                    .await
                    .expect("filesystem factory"),
            ),
            &wal,
        );
        let globex_root = typed_root(globex_id);
        let no_tenant = object_store_write_base_path(
            &CatalogTableSchema::new("orders").with_object_id(4242),
            None,
        )
        .unwrap();
        let acme_sql = object_store_write_base_path(
            &CatalogTableSchema::new("orders").with_object_id(4242),
            Some(&TenantContext::for_tenant_id("acme")),
        )
        .unwrap();
        let placeholder = crate::services::dml::DEFAULT_TENANT_PLACEHOLDER;
        let materialize = |t: &str, segment: &str| {
            resolve_materialize_prefix(t, "ns_default", None, pc(), segment).unwrap()
        };
        let mut inventory: Vec<(&str, String, Attribution)> = vec![
            // A tenant's vector collection: flush, WAL, index dir, event log.
            (
                "vector flush segment",
                fkey(&format!(
                    "{}/seg-1.pax",
                    collection_data_path_typed(&acme_base, "101", None)
                )),
                claimed_101.clone(),
            ),
            (
                "vector collection WAL segment",
                fkey(&format!(
                    "{}/{}",
                    collection_wal_path_typed(&acme_base, "101", None),
                    wal_segment_name(0)
                )),
                claimed_101.clone(),
            ),
            (
                "vector collection index dir",
                fkey(&format!(
                    "{}/hnsw.bin",
                    collection_index_path_typed(&acme_base, "101", None)
                )),
                claimed_101.clone(),
            ),
            (
                "event log state",
                fkey(&event_log_state_path(
                    &event_log_queue_url(&acme_base),
                    "101",
                )),
                claimed_101.clone(),
            ),
            (
                "event log event",
                fkey(&format!(
                    "{}0001.bin",
                    event_log_events_dir(&event_log_queue_url(&acme_base), "101")
                )),
                claimed_101.clone(),
            ),
            // A tenant's typed collection.
            (
                "typed collection segment",
                fkey(&format!(
                    "{}/seg-1.pax",
                    collection_data_path_typed(&globex_base, "102", Some(globex_id))
                )),
                claimed("globex", &globex_root),
            ),
            // Created without a tenant: typed (with the fourth segment every
            // object below its root has) and legacy. Claimed, no owner.
            (
                "no-tenant typed collection segment",
                fkey(&format!(
                    "{}/seg-1.pax",
                    collection_data_path_typed(&store, "103", Some(plain_id))
                )),
                unattributed(UnattributedReason::OwnerAbsent),
            ),
            (
                "no-tenant legacy collection segment",
                fkey(&format!(
                    "{}/seg-1.pax",
                    collection_data_path_typed(&store, "105", None)
                )),
                unattributed(UnattributedReason::OwnerAbsent),
            ),
            // A dropped collection's leftovers: drop deletes no file.
            (
                "dropped collection segment",
                fkey(&format!(
                    "{}/seg-1.pax",
                    collection_data_path_typed(&acme_base, "104", None)
                )),
                unattributed(UnattributedReason::DropLeftover),
            ),
            (
                "dropped collection event log",
                fkey(&event_log_state_path(
                    &event_log_queue_url(&acme_base),
                    "104",
                )),
                unattributed(UnattributedReason::DropLeftover),
            ),
            (
                "dropped typed collection created without a tenant",
                fkey(&format!(
                    "{}/seg-1.pax",
                    collection_data_path_typed(&store, "199", Some(dropped_typed))
                )),
                unattributed(UnattributedReason::AmbiguousTypedRoot {
                    typed_root: typed_root(dropped_typed),
                    account_render: format!("{}data/", typed_root(dropped_typed)),
                }),
            ),
            // Plain SQL tables, through the record store.
            (
                "SQL table, no tenant resolved",
                fkey(&format!("{warehouse}/{no_tenant}data/part-0.parquet")),
                unattributed(UnattributedReason::NoTenantResolved),
            ),
            (
                "SQL table of a tenant",
                fkey(&format!("{warehouse}/{acme_sql}data/part-0.parquet")),
                named("acme"),
            ),
            // MATERIALIZE by object id, and by name as before 0.8.1.
            (
                "MATERIALIZE, no tenant",
                fkey(&format!(
                    "{warehouse}/{}/data/p.parquet",
                    materialize(placeholder, "orders")
                )),
                unattributed(UnattributedReason::NoTenantResolved),
            ),
            (
                "MATERIALIZE metadata of a tenant",
                fkey(&format!(
                    "{warehouse}/{}/metadata/v1.metadata.json",
                    materialize("acme", "orders")
                )),
                named("acme"),
            ),
            (
                "MATERIALIZE by object id, of a tenant",
                fkey(&format!(
                    "{warehouse}/{}/data/p.parquet",
                    materialize("acme", "4242")
                )),
                named("acme"),
            ),
            (
                "MATERIALIZE by object id, no tenant",
                fkey(&format!(
                    "{warehouse}/{}/data/p.parquet",
                    materialize(placeholder, "4242")
                )),
                unattributed(UnattributedReason::NoTenantResolved),
            ),
            // Documents: into a vector collection they are its keys above;
            // created through the document surface, the shared WAL.
            (
                "shared document WAL",
                fkey(&format!(
                    "{}/{}",
                    document_wal_dir(&metadata),
                    wal_segment_name(0)
                )),
                unattributed(UnattributedReason::SharedDocumentWal),
            ),
            // The graph engine and the cold payload store.
            (
                "graph engine WAL of a tenant",
                fkey(&format!(
                    "{}/wal/{}",
                    graph_data_dir(&store, &scoped_graph_id("acme", "kg").unwrap()),
                    wal_segment_name(0)
                )),
                named("acme"),
            ),
            (
                "graph engine snapshot of a tenant",
                fkey(&format!(
                    "{}/snapshot-1.bin",
                    graph_snapshots_dir(&store, &scoped_graph_id("acme", "kg").unwrap())
                )),
                named("acme"),
            ),
            (
                "graph engine WAL of the default tenant",
                fkey(&format!(
                    "{}/wal/{}",
                    graph_data_dir(&store, "kg0"),
                    wal_segment_name(0)
                )),
                unattributed(UnattributedReason::DefaultTenantGraph),
            ),
            (
                "graph cold payload of a tenant",
                fkey(&format!(
                    "{store}/{}",
                    Cold::key_for(&cold_oid("acme", "kg"))
                )),
                named("acme"),
            ),
            // The local-volume WAL (`{data_dir}/wal/{id}/wal/…`): by id.
            (
                "local-volume WAL manifest of a tenant's collection",
                fkey(&wal_disk.manifest_url("101")),
                claimed_101.clone(),
            ),
            (
                "local-volume WAL segment of a tenant's collection",
                fkey(&format!(
                    "{}{}",
                    wal_disk.collection_wal_url("101"),
                    wal_segment_name(0)
                )),
                claimed_101.clone(),
            ),
            (
                "local-volume WAL of a dropped collection",
                fkey(&wal_disk.manifest_url("104")),
                unattributed(UnattributedReason::DropLeftover),
            ),
            // The spill, the queue, MLflow, observability, the catalog shard.
            (
                "relational spill partition of a tenant",
                fkey(&format!(
                    "{spill}/{}/spill-0000000000000001.parquet",
                    spill_partition_key("acme", "orders")
                )),
                named("acme"),
            ),
            (
                "relational spill owner marker",
                fkey(&format!("{spill}/{OWNER_MARKER}")),
                operator(OperatorReason::SpillMarker),
            ),
            (
                "queue segment",
                fkey(&format!(
                    "{queue}/{}",
                    proximadb_queue::layout::segment_key("events", 3, 7)
                )),
                unattributed(UnattributedReason::QueueObject),
            ),
            (
                "MLflow artifact of a tenant",
                fkey(&format!(
                    "{mlflow}/{}/exp/run/metrics/x",
                    artifact_tenant_prefix("acme").unwrap()
                )),
                named("acme"),
            ),
            (
                "shared observability WAL",
                fkey(&format!(
                    "{}/{}",
                    observability_wal_dir(&metadata),
                    wal_segment_name(0)
                )),
                unattributed(UnattributedReason::SharedObservabilityWal),
            ),
            (
                "catalog shard manifest of a tenant",
                fkey(&format!(
                    "{metadata}/{}v00000000000000000000.manifest",
                    DrPathBuilder::system_catalog_tenant_shard_manifests_subprefix("acme").unwrap()
                )),
                named("acme"),
            ),
            // The server's own.
            (
                "audit log",
                fkey(&format!(
                    "{metadata}/auditlog/partition_00000/event_0000000001.bin"
                )),
                operator(OperatorReason::AuditLog),
            ),
            (
                "graph registry",
                fkey(&GraphCollectionService::registry_url(&metadata)),
                operator(OperatorReason::GraphRegistry),
            ),
            (
                "global WAL manifest log",
                fkey(&global_manifest_log_url(&wal)),
                operator(OperatorReason::GlobalManifest),
            ),
            (
                "global WAL manifest segment",
                fkey(&manifest_segment_url(&wal, 1, 999)),
                operator(OperatorReason::GlobalManifest),
            ),
            (
                "metering snapshot of a tenant",
                fkey(&ksu_snapshot_object_url(&store, None, "acme", 1).unwrap()),
                named("acme"),
            ),
            // PROXIMADB_INDEX_CATALOG_PATHS: the index under the catalog's
            // own layout, string-resolved (names its tenant) and typed (the
            // typed root sits outside the row's recorded tenant root).
            (
                "catalog-path index, string-resolved",
                fkey(&format!(
                    "{store}/{}ivf.bin",
                    DrPathBuilder::build_from_parts("acme", "ns_1", "orders", pc())
                        .unwrap()
                        .resolve_index_location("vec", None)
                )),
                named("acme"),
            ),
            (
                "catalog-path index, typed",
                fkey(&format!(
                    "{store}/{}ivf.bin",
                    DrPathBuilder::build_from_identity(globex_id, pc())
                        .resolve_index_location("vec", None)
                )),
                unattributed(UnattributedReason::CollectionLocationMismatch {
                    collection_id: globex_root.clone(),
                }),
            ),
        ];
        for key in &written {
            let expected = if key.ends_with(".lock") {
                operator(OperatorReason::CoordinationLock)
            } else {
                // Collection 101's file included: never billed.
                assert!(key.ends_with("/ivf.bin"), "{key}");
                unattributed(UnattributedReason::IndexPersistKeyAmbiguous)
            };
            inventory.push(("written by a real writer", key.clone(), expected));
        }
        drop(store_lock);
        drop(buffer_lock);

        // Each owner is billed only for its own keys.
        let owners = ["acme", "globex"];
        for (what, key, expected) in &inventory {
            let got = attribute("file://", key, &good);
            assert_eq!(&got, expected, "{what}: {key}");
            assert!(!got.is_unresolved(), "{what}: {key}");
            if let Some(tenant) = got.tenant_id() {
                assert!(owners.contains(&tenant), "{what}: {key}");
            }
            assert!(got.may_delete_from_listing().is_err(), "{what}: {key}");
            // The kept refinements a working deployment never reaches.
            assert!(
                !matches!(
                    got,
                    Attribution::Unattributed {
                        reason: UnattributedReason::AmbiguousTenantEncoding
                            | UnattributedReason::AmbiguousGraphScope
                            | UnattributedReason::AmbiguousCollectionLocation
                    }
                ),
                "{what}: {key}"
            );
            // On a failed read, whatever the catalog settles is unresolved.
            let catalog_settled = matches!(
                expected,
                Attribution::Tenant {
                    evidence: TenantEvidence::ClaimedByCatalog { .. },
                    ..
                } | Attribution::Unattributed {
                    reason: UnattributedReason::DropLeftover
                        | UnattributedReason::OwnerAbsent
                        | UnattributedReason::AmbiguousTypedRoot { .. }
                        | UnattributedReason::CollectionLocationMismatch { .. }
                }
            );
            let on_failed = attribute("file://", key, &failed);
            assert_eq!(on_failed.is_unresolved(), catalog_settled, "{what}: {key}");
        }
        for owner in owners {
            assert!(
                inventory
                    .iter()
                    .any(|(_, key, _)| attribute("file://", key, &good).tenant_id() == Some(owner)),
                "{owner} is billed for something"
            );
        }
        assert_eq!(inventory.len(), 43, "{inventory:#?}");
    }

    /// Microsoft Fabric names one container three ways: by the Data Lake or
    /// Blob host (`a.dfs.fabric.microsoft.com`, `a.blob.fabric.microsoft.com`)
    /// and through a workspace's private link (`ws.z28.…`). The object-store
    /// crate reads the account off the host in every one of them, so the
    /// `abfss` spelling and the `https` spelling of one container are one base.
    ///
    /// Fails without the Fabric hosts in `normalize_container` at the first
    /// `assert_eq!(first.container, container)`: the `abfss` spelling kept
    /// `a.dfs.fabric.microsoft.com` for its account, beside the `https`
    /// spelling's `a`, and an object under both was totalled twice.
    #[test]
    fn fabric_spellings_of_one_container_are_one_base() {
        let other = BaseRole::Other;
        for (scheme_form, https_form, container) in [
            (
                "abfss://c@a.dfs.fabric.microsoft.com/d1",
                "https://a.dfs.fabric.microsoft.com/c/d1",
                "az://c@a",
            ),
            (
                "abfss://c@a.blob.fabric.microsoft.com/d1",
                "https://a.blob.fabric.microsoft.com/c/d1",
                "az://c@a",
            ),
            (
                "abfss://c@ws.z28.dfs.fabric.microsoft.com/d1",
                "https://ws.z28.dfs.fabric.microsoft.com/c/d1",
                "az://c@ws.z28",
            ),
            (
                "abfss://c@ws.z28.blob.fabric.microsoft.com/d1",
                "https://ws.z28.blob.fabric.microsoft.com/c/d1",
                "az://c@ws.z28",
            ),
        ] {
            let first = ConfiguredBase::from_url(scheme_form, other).expect("a base");
            let second = ConfiguredBase::from_url(https_form, other).expect("a base");
            assert_eq!(first.container, container, "{scheme_form}");
            assert_eq!(first, second, "{scheme_form} and {https_form}");
            assert_eq!(first.key_prefix, "d1", "{scheme_form}");
        }
    }

    /// A Cloudflare R2 bucket belongs to one account: the same bucket name
    /// under another account, or on Amazon S3, is another bucket. The
    /// object-store crate opens an R2 URL against the account's endpoint, so
    /// the account is part of the container's name.
    ///
    /// Fails without the account in the name at
    /// `assert_eq!(one.container, "s3://prod@acct1.r2.cloudflarestorage.com")`:
    /// both accounts' URLs read as `s3://prod`, one base covered both, and
    /// the listing of the second was never asked for.
    #[test]
    fn two_r2_accounts_with_one_bucket_name_are_two_containers() {
        let other = BaseRole::Other;
        let one = ConfiguredBase::from_url("https://acct1.r2.cloudflarestorage.com/prod/x", other)
            .expect("a base");
        let two = ConfiguredBase::from_url("https://acct2.r2.cloudflarestorage.com/prod/x", other)
            .expect("a base");
        assert_eq!(one.container, "s3://prod@acct1.r2.cloudflarestorage.com");
        assert_ne!(one.container, two.container);
        assert_eq!(two.container, "s3://prod@acct2.r2.cloudflarestorage.com");
        let jurisdiction =
            ConfiguredBase::from_url("https://acct1.eu.r2.cloudflarestorage.com/prod/x", other)
                .expect("a base");
        assert_eq!(
            jurisdiction.container,
            "s3://prod@acct1.eu.r2.cloudflarestorage.com"
        );
        let amazon = ConfiguredBase::from_url("https://prod.s3.us-west-2.amazonaws.com/x", other)
            .expect("a base");
        assert_eq!(amazon.container, "s3://prod");
        assert_ne!(amazon.container, one.container);
    }

    /// A URL is read without what does not name its store or its directory: a
    /// query string, a fragment, userinfo and a port. The object-store crate
    /// reads a bucket or container off the host and the key off the path, and
    /// reads none of those. `normalize_container` keeps the slash that follows
    /// an authority.
    ///
    /// Fails without that reading at the first `assert_eq!`: the query, the
    /// user and the port were kept in the key or the container. Fails without
    /// the slash at the `("s3://Bucket/sub", "s3://Bucket/sub")` row of
    /// `assert_eq!(normalize_container(container), expected, "{container}")`,
    /// which returned `s3://bucketsub`.
    #[test]
    fn a_url_is_read_without_its_query_fragment_userinfo_and_port() {
        let other = BaseRole::Other;
        for (dressed, plain) in [
            ("s3://b/collections?foo=bar", "s3://b/collections"),
            ("s3://b/collections#fragment", "s3://b/collections"),
            ("s3://user@b/collections", "s3://b/collections"),
            ("s3://b:443/collections", "s3://b/collections"),
            (
                "https://account.blob.core.windows.net/container/a?sv=2022-11-02&sig=x",
                "https://account.blob.core.windows.net/container/a",
            ),
            (
                "https://account.dfs.core.windows.net/container/a?sv=1&sig=x#y",
                "https://account.blob.core.windows.net/container/a",
            ),
            (
                "https://s3.us-west-2.amazonaws.com/bucket/a?x=1",
                "s3://bucket/a",
            ),
            ("az://container/p?x=1", "az://container/p"),
        ] {
            let dressed = ConfiguredBase::from_url(dressed, other).expect("a base");
            let plain = ConfiguredBase::from_url(plain, other).expect("a base");
            assert_eq!(dressed, plain, "{dressed:?} and {plain:?}");
            assert!(
                !dressed.key_prefix.contains(['?', '#', '@', ':']),
                "{dressed:?}"
            );
        }
        for (container, expected) in [
            ("s3://Bucket/sub", "s3://Bucket/sub"),
            ("s3://Bucket", "s3://Bucket"),
            ("file:///srv/x", "file:///srv/x"),
            ("az://c@a.dfs.core.windows.net/x", "az://c@a/x"),
        ] {
            assert_eq!(normalize_container(container), expected, "{container}");
        }
    }

    /// A URL's scheme is case-insensitive and the server opens `S3://b` as
    /// `s3://b`. A bucket is not: S3-compatible stores keep the case of a
    /// bucket name, and the object-store crate passes it as written, so
    /// `s3://MyBucket` and `s3://mybucket` are two buckets. An Azure account,
    /// container or GCS bucket spelled in another case is the same name: those
    /// names are lowercase by the providers' own rules, so no two of them
    /// differ only in case.
    ///
    /// Fails without the scheme's folding at
    /// `assert_eq!(upper, lower)`; fails with the bucket folded too at
    /// `assert_eq!(kept.container, "s3://MyBucket")`.
    #[test]
    fn a_scheme_is_folded_an_s3_bucket_keeps_its_case() {
        let other = BaseRole::Other;
        let upper = ConfiguredBase::from_url("S3://MyBucket/a", other).expect("a base");
        let lower = ConfiguredBase::from_url("s3://MyBucket/a", other).expect("a base");
        assert_eq!(upper, lower);
        let kept = ConfiguredBase::from_url("s3://MyBucket/a", other).expect("a base");
        assert_eq!(kept.container, "s3://MyBucket");
        let other_case = ConfiguredBase::from_url("s3://mybucket/a", other).expect("a base");
        assert_ne!(kept.container, other_case.container);
        for (container, expected) in [
            (
                "AZ://Container@Account.dfs.core.windows.net/x",
                "az://container@account/x",
            ),
            ("ADLS://Ops/x", "az://ops/x"),
            ("GS://Bucket/x", "gs://bucket/x"),
            ("az://Container@Account", "az://container@account"),
            ("gcs://Bucket/x", "gs://bucket/x"),
        ] {
            assert_eq!(normalize_container(container), expected, "{container}");
        }
        // An Azure container and a GCS bucket are lower-case by their
        // providers' rules, so their case folds with the scheme's; a path
        // keeps its case.
        assert_eq!(
            normalize_container("gs://Bucket"),
            normalize_container("gs://bucket")
        );
        assert_eq!(
            normalize_container("az://Container"),
            normalize_container("az://container")
        );
        assert_eq!(normalize_container("az://c@a/D1/x"), "az://c@a/D1/x");
        assert_eq!(
            ConfiguredBase::from_url("https://Account.Blob.Core.Windows.Net/Container/a", other),
            ConfiguredBase::from_url("abfss://Container@Account.dfs.core.windows.net/a", other)
        );
    }

    /// Two spellings of one Azure container or one GCS bucket that differ
    /// only in case are one container. Those names are lower-case by their
    /// providers' rules, so a difference in case can only be one container
    /// under two names, listed twice. An S3 bucket keeps its case:
    /// S3-compatible stores are case-sensitive, and two buckets that differ
    /// only in case are two.
    ///
    /// Fails with the container's case kept at the first
    /// `assert_eq!(first, second)`, and with an S3 bucket folded at
    /// `assert_ne!`.
    #[test]
    fn a_container_that_cannot_differ_in_case_is_one_container() {
        let store = BaseRole::CollectionStore;
        for (first, second, container) in [
            ("az://C@a/d1", "az://c@a/d1", "az://c@a"),
            (
                "az://C@a/d1",
                "abfss://c@a.dfs.core.windows.net/d1",
                "az://c@a",
            ),
            (
                "abfss://C@A.dfs.core.windows.net/d1",
                "https://a.blob.core.windows.net/c/d1",
                "az://c@a",
            ),
            ("ADLS://Ops/d1", "az://ops/d1", "az://ops"),
            ("gs://B/d1", "gs://b/d1", "gs://b"),
            ("GCS://B/d1", "gs://b/d1", "gs://b"),
        ] {
            let first = ConfiguredBase::from_url(first, store).expect("a base");
            let second = ConfiguredBase::from_url(second, store).expect("a base");
            assert_eq!(first, second, "{first:?} and {second:?}");
            assert_eq!(first.container, container);
        }
        // An S3 bucket keeps its case, and so does a path.
        assert_ne!(
            ConfiguredBase::from_url("s3://B/d1", store),
            ConfiguredBase::from_url("s3://b/d1", store)
        );
        assert_eq!(
            ConfiguredBase::from_url("gs://b/D1", store)
                .expect("a base")
                .key_prefix,
            "D1"
        );
        // A listing's container spelled in either case is the configured one.
        let view = CatalogView::build(
            &[ConfiguredBase::from_url("az://c@a/d1", store).expect("a base")],
            &[],
            CatalogRead::Succeeded,
        );
        assert_eq!(
            attribute("az://C@a", "d1/data/acme/t/x.pax", &view),
            named("acme")
        );
        assert_eq!(
            attribute("AZ://C@A", "d1/data/acme/t/x.pax", &view),
            named("acme")
        );
    }

    /// The host grammar is the object-store crate's (0.14.2: `parse.rs` and
    /// the S3 and Azure builders). What its builders refuse, the engine
    /// refuses: no store opens such a URL, so no key of it can be attributed.
    ///
    /// Fails without the builder's order at the first row
    /// (`s3.s3.us-west-2.amazonaws.com` is the bucket `s3`, virtual hosted; it
    /// was read path style, as bucket `a`), and without the refusals at
    /// `assert_eq!(ConfiguredBase::from_url(refused, other), None, …)`: each
    /// was a base of its own.
    #[test]
    fn the_host_grammar_is_the_object_store_builders() {
        let other = BaseRole::Other;
        for (url, container, prefix) in [
            // The bucket named `s3`, virtual hosted: the crate's own reading
            // (`parse.rs` strips the first segment when the host starts with
            // `s3`, and `aws/builder.rs` reads `bucket = "s3"`).
            ("https://s3.s3.us-west-2.amazonaws.com/a", "s3://s3", ""),
            // `parse.rs` routes `onelake.fabric.microsoft.com` and non-Fabric
            // hosts to `HttpStore`, not Azure.
            (
                "https://ws.z28.onelake.fabric.microsoft.com/c/a",
                "https://ws.z28.onelake.fabric.microsoft.com",
                "c/a",
            ),
            (
                "https://x.z.evilfabric.microsoft.com/c/a",
                "https://x.z.evilfabric.microsoft.com",
                "c/a",
            ),
        ] {
            assert_eq!(
                ConfiguredBase::from_url(url, other),
                Some(ConfiguredBase::new(container, prefix, other)),
                "{url}"
            );
        }
        for refused in [
            // Not Amazon's endpoint: no label boundary before `amazonaws.com`.
            "https://s3.evilamazonaws.com/a",
            "https://b.s3.evilamazonaws.com/a",
            // Five labels: the builder has no pattern for them.
            "https://b.s3.foo.bar.amazonaws.com/a",
            // The global endpoint, path style: three labels.
            "https://s3.amazonaws.com/bucket/a",
            "https://acct.x.y.r2.cloudflarestorage.com/b",
            // An empty first path segment: the builder reads the empty segment
            // as the bucket and would build a store with no bucket name.
            "https://s3.us-west-2.amazonaws.com//a",
            "https://account.r2.cloudflarestorage.com//b",
            // An endpoint with no bucket or container in the URL: the server
            // would take the container from its environment.
            "https://s3.us-west-2.amazonaws.com",
            "https://s3.dualstack.us-west-2.amazonaws.com",
            "https://account.r2.cloudflarestorage.com",
            "https://account.blob.core.windows.net",
            "https://account.dfs.core.windows.net",
            "https://a.b.c.dfs.core.windows.net/c",
            "https://acct.r2.cloudflarestorage.com",
            // A Fabric endpoint with no workspace in the URL. The builder
            // accepts it and leaves the container unset
            // (`azure/builder.rs`, `azure_test_parse_url`); no directory is
            // named.
            "https://account.blob.fabric.microsoft.com",
            "https://account.dfs.fabric.microsoft.com",
            "https://onelake.dfs.fabric.microsoft.com",
            // A workspace's private endpoint with no container in the URL.
            "https://workspace.z28.dfs.fabric.microsoft.com",
            "https://workspace.z28.blob.fabric.microsoft.com",
            // No bucket, a dotted container, an account the builder refuses.
            "s3:///a",
            "az://a.b",
            "abfss://c@a.example.com/p",
        ] {
            assert_eq!(
                ConfiguredBase::from_url(refused, other),
                None,
                "{refused:?}"
            );
        }
    }

    /// A bucket spelled bare (`s3://prod`) beside a spelling that carries its
    /// endpoint (`https://acct.r2.cloudflarestorage.com/prod`) may be that
    /// bucket: a bare `s3://` URL takes its endpoint from the server's
    /// environment, which a URL does not show. The listing of the bare
    /// spelling is unresolved, as a bare Azure container beside a qualified
    /// one is; the listing that carries its endpoint is read.
    ///
    /// Fails without the rule at the first `assert_eq!`: the bare listing was
    /// attributed like the other, and had the two been one bucket every object
    /// under both would have been totalled twice.
    #[test]
    fn a_bare_beside_an_endpoint_spelling_of_one_bucket_is_ambiguous() {
        let store = BaseRole::CollectionStore;
        let bare = ConfiguredBase::from_url("s3://prod/collections", store).expect("a base");
        let r2 = ConfiguredBase::from_url(
            "https://acct.r2.cloudflarestorage.com/prod/collections",
            store,
        )
        .expect("a base");
        let view = CatalogView::build(&[bare.clone(), r2], &[], CatalogRead::Succeeded);
        assert_eq!(
            attribute("s3://prod", "collections/77/seg.pax", &view),
            Attribution::Unresolved {
                reason: UnresolvedReason::AmbiguousContainer
            }
        );
        assert_eq!(
            attribute(
                "s3://prod@acct.r2.cloudflarestorage.com",
                "collections/77/seg.pax",
                &view
            ),
            unattributed(UnattributedReason::DropLeftover)
        );
        // Amazon's own spellings of a bucket carry no endpoint of their own:
        // they are the bare spelling.
        let amazon =
            ConfiguredBase::from_url("https://prod.s3.us-west-2.amazonaws.com/collections", store)
                .expect("a base");
        assert_eq!(amazon, bare);
        let view = CatalogView::build(&[amazon], &[], CatalogRead::Succeeded);
        assert_eq!(
            attribute("s3://prod", "collections/77/seg.pax", &view),
            unattributed(UnattributedReason::DropLeftover)
        );
    }

    /// An object of the security audit's storage is the server's own at a
    /// base of the audit role: the keys its writers form,
    /// `audit_{timestamp}_{id}.jsonl` on an object store and
    /// `audit_log_{timestamp}.jsonl` on a local disk, directly under the base.
    /// At the role of any other directory the same key named no tenant and no
    /// collection, and went on the operator's line as unattributed, counted
    /// toward the operator-share alert. A key of another layout under the
    /// audit role reads nothing, so a directory it shares with another root
    /// is read under that root's role.
    ///
    /// Fails without the role at the first `assert_eq!`.
    #[test]
    fn an_audit_object_at_the_audit_root_is_the_servers() {
        let audit = base("s3://ops-logs/audit", BaseRole::AuditLog);
        let view = CatalogView::build(std::slice::from_ref(&audit), &[], CatalogRead::Succeeded);
        let own = operator(OperatorReason::AuditLog);
        for key in [
            "audit/audit_20261208_101500.123_7ce9f1a2.jsonl",
            "audit/audit_log_20261208_101500.jsonl",
        ] {
            assert_eq!(attribute("s3://ops-logs", key, &view), own, "{key}");
        }
        // Not an object of the audit's: nothing is read under this role.
        let none = unattributed(UnattributedReason::KeyNamesNoTenant);
        for key in [
            "audit/audit_.jsonl",
            "audit/audit_x.jsonl",
            "audit/auditx.jsonl",
            "audit/other/audit_20261208_101500.123_7ce9f1a2.jsonl",
            "audit/data/acme/x",
        ] {
            assert_eq!(attribute("s3://ops-logs", key, &view), none, "{key}");
        }
        // A directory the audit storage shares with a root of another role:
        // the audit's objects are the server's, and the rest is that role's.
        let shared = [
            base("s3://ops-logs/audit", BaseRole::AuditLog),
            base("s3://ops-logs/audit", BaseRole::Other),
        ];
        let both = CatalogView::build(&shared, &[], CatalogRead::Succeeded);
        assert_eq!(
            attribute(
                "s3://ops-logs",
                "audit/audit_20261208_101500.123_7ce9f1a2.jsonl",
                &both
            ),
            own
        );
        assert_eq!(
            attribute("s3://ops-logs", "audit/data/acme/x", &both),
            named("acme")
        );
    }

    /// Every regular file below `dir`, recursively.
    fn walkdir_files(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
        let mut out = Vec::new();
        let Ok(entries) = std::fs::read_dir(dir) else {
            return out;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                out.extend(walkdir_files(&path));
            } else {
                out.push(path);
            }
        }
        out
    }
}
