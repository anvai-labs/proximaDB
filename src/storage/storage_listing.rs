//! The daily storage listing: every object under every configured object-store
//! root, totalled per tenant.
//!
//! TD-METERDIR-1 step 12, part 2, slice a. The storage bill comes from a daily
//! listing of the object-store roots the server writes to. This module lists
//! them, hands each key to the attribution engine
//! ([`crate::storage::object_attribution`]) and totals the bytes. It decides
//! who pays for nothing itself: every key's owner is the engine's decision.
//!
//! # Pure, with injected inputs
//!
//! The library reaches nothing on its own. The caller supplies the roots
//! ([`StorageRoots`]), the listing ([`Lister`]; [`ObjectStoreLister`] wraps the
//! object-store crate in production, tests inject an in-memory one), the
//! catalog rows and the outcome of the read that produced them
//! ([`CatalogInput`]), and the clock. Nothing here opens a catalog, resolves a
//! tenant or persists a result. The environment is read through the injected
//! lookup alone, with one thing beside it: the production lister opens each
//! store through the object-store crate, and that crate takes its
//! credentials and options from the process environment. There is no schedule
//! and no endpoint in this slice.
//!
//! # The roots
//!
//! [`StorageRoots::from_config`] names every root the TD names, each with the
//! engine's role for it. "Read" is where the server takes the root from, and
//! "written under it by" the builder whose production writer was followed to
//! confirm it: every registered root was confirmed that way, and nothing
//! unconfirmed is registered.
//!
//! | Root | Read at | Role | Written under it by |
//! |---|---|---|---|
//! | each `storage_locations[i].url` | `src/core/config.rs:926`; `src/network/shared_services.rs:1301` (WAL directories), `:1754` (event log), `:2349` (graph) | [`BaseRole::CollectionStore`] | the collection create, `StoragePath::tenant_root_path` (`src/services/collection/manager.rs:1926-1930`); the typed and legacy path builders; below the first entry, the metering snapshot (`src/database.rs:416`, `src/metrics/metering_writer.rs:179`) |
//! | `storage.metadata_url` | `src/core/config.rs:929` | [`BaseRole::Other`] | the graph registry (`src/services/graph_collection.rs:161`), the shared document WAL (`src/storage/document/service.rs:2503`), the observability WAL (`src/observability/storage/mod.rs:44`), the tenant catalog shard (`src/storage/trait_components/path_resolver.rs:1523`) |
//! | `storage.wal_config.write_buffer_directory` | `src/core/config.rs:1293` | [`BaseRole::Other`] | the first data directory when no storage location is set (`src/core/config.rs:1518`); the coordination lock (`apps/proximadb-server/src/storage_ownership.rs:99`) |
//! | the WAL root: `PROXIMADB_WAL_LOCAL_DIR`, else `wal_local_dir`, else `file://{data_dir}/wal` in `local_volume` | `src/storage/persistence/write_ahead_log/mod.rs:133`, `:152`; the default at `write_ahead_log/config.rs:142` | [`BaseRole::CollectionWal`] | `WriteAheadLogDiskManager::collection_wal_url` and `manifest_url` (`write_ahead_log/disk_manager.rs:175`, `:220`) |
//! | `wal_config.global_manifest_url`, else `{first data directory}/wal` | `src/core/config.rs:1297`; `write_ahead_log/manifest/mod.rs`, `open` | [`BaseRole::Other`] | the global WAL manifest's log, segments and checkpoint, in `{id}/` below it, the id being that of the data directory (`write_ahead_log/manifest/service.rs:45`, `:51`, `:57`) |
//! | the warehouse root: `PROXIMADB_WAREHOUSE_ROOT_URL`, else `file://{data_dir}/warehouse` | `src/network/shared_services.rs:132-186` (the variable at `:141`) | [`BaseRole::Other`] | the record store (`src/services/record_store.rs:678`), MATERIALIZE (`src/services/dml/mod.rs:350`) |
//! | the queue root and the object archive: `PROXIMADB_QUEUE_ROOT`, `PROXIMADB_QUEUE_OBJECT_ARCHIVE`, else `[queue]` | `src/core/config.rs:412`, `:418` | [`BaseRole::Queue`] | `proximadb_queue::layout::segment_key` (`crates/horizontal/proximadb-queue/src/layout.rs:59`) |
//! | the trace sink: `PROXIMADB_IO_TRACE_SINK_OBJECT_STORE_URI`, else `[observability.io_trace_sink].object_store_uri` | `src/core/config.rs:306` | [`BaseRole::Other`] | `src/observability/io_trace_sink.rs:298`, `io_trace_warehouse.rs:124` |
//! | the relational spill: `PROXIMADB_RELATIONAL_SPILL_URL` | `src/services/spill_placement.rs:61`, `:495`, `:530` | [`BaseRole::RelationalSpill`] | `spill_partition_key` (`src/services/record_store.rs:461`) |
//! | index persistence: `PROXIMADB_INDEX_PERSIST_URL`, else `{data_dir}/axis_indexes` | `src/network/shared_services.rs:1662` (the default at `:1664`) | [`BaseRole::IndexPersistence`] | `index_persist_key` (`src/index/axis/management/manager.rs:700`) |
//! | MLflow artifacts: `PROXIMADB_MLFLOW_ARTIFACTS_URL` | `src/network/rest/mlflow/mod.rs:49` | [`BaseRole::Other`] | `artifact_tenant_prefix` (`src/services/mlflow_artifact_s3.rs:50`) |
//! | the writer-epoch control log: `[oltp.durable_volume].control_url`, else `PROXIMADB_OLTP_CONTROL_URL` | `src/core/config.rs:103`, `:134` | [`BaseRole::Other`] | `control_log_prefix` (`src/cluster/writer_epoch.rs:56`) |
//! | the audit log's storage, whenever one is configured: `security.audit.storage_backend` | `src/audit/logger.rs:242-274` | [`BaseRole::AuditLog`] | `ObjectStoreAuditStorage::store_audit_event` (`src/audit/storage.rs`): one object per event, `audit_{timestamp}_{id}.jsonl`; on a local disk `FileAuditStorage`'s `audit_log_{timestamp}.jsonl` |
//!
//! Three of these resolvers read the environment inside `src/core/config.rs`
//! (`QueueRuntimeConfig::resolve`, `IoTraceSinkConfig::try_resolve`,
//! `OltpConfig::resolve_durable_volume`), so they cannot take an injected
//! lookup; `from_config` folds the same env-over-TOML precedence for those
//! three and for the WAL root, and cites the line of each. A blank value is
//! unset to `from_config`; the queue and trace-sink resolvers keep it as an
//! empty string.
//!
//! A local directory is the operator's disk, not object storage. A `file://`
//! root and an absolute local path are skipped unless
//! [`ScanOptions::include_file_roots`] is set; a relative local path is never
//! listed. A `file` URL is refused with its reason when the server's storage
//! would not agree on the directory it names. One with an authority
//! (`file://./metadata`, the configuration's built-in default) is a path
//! relative to the working directory or a share on another machine, which the
//! object-store crate does not open. Every other spelling is refused too,
//! because the server's two storage stacks read it differently: one written
//! with a single slash (`file:/srv/x`) or with `localhost`
//! (`file://localhost/x`) is `/srv/x` and `/x` to the object-store crate, and
//! a path relative to the working directory to the filesystem factory; so is
//! one whose scheme is not lower case (`FILE:///srv/x`), which the factory
//! reads off its text as written (`FilesystemFactory::resolve_path`). A
//! listing cannot say which directory any of them names. A `file` URL is
//! listable only as it is written `file:///`, with no `%` in its path and no
//! empty segment: the first stack writes `%64` as written where the crate
//! decodes it to `d`, and the walk names the files of `file:///srv//x`
//! `srv/x/…` where the engine reads the root as `srv//x`. A value no object store opens,
//! one the object-store crate's own builder refuses, is refused the same way
//! ([`ConfiguredBase::read_url`]). Nothing configured is dropped silently:
//! every root appears exactly once in a scan, either in
//! [`StorageScanResult::roots`] or in [`StorageScanResult::skipped`] with its
//! reason.
//!
//! A skipped root is not always harmless. A refused value no object store
//! opens is a blocker whatever the options. When local roots are included, a
//! local root the scan cannot list is a blocker too: the scan was asked for
//! those roots, and their bytes would be in no total. A server started without
//! an absolute `-d` has such roots: `file://./data/…` and
//! `./data/write_buffer` are the built-in defaults, and the scan lists none of
//! them and says so. One started with an absolute `-d` has none: every
//! built-in default is then an absolute path or a `file:///` URL.
//!
//! # Pages and requests
//!
//! A listing request returns a bounded page (1,000 objects on S3), so
//! [`Lister::list`] returns a [`ListedPage`] and the scan follows
//! `next` until a page has none. The production store does its own paging:
//! `ProximaObjectStore::list` drains the stream the `object_store` crate
//! paginates internally (`crates/storage/proximadb-object-store/src/lib.rs:554-565`),
//! so [`ObjectStoreLister`] returns the whole root as one page and the scan
//! never pages twice. A local directory is not listed through a store: the
//! production lister walks it itself and follows no symbolic link, where the
//! crate's own lister follows them. Like the crate's, the walk skips an entry
//! removed while it reads the directory (the server writes and removes
//! temporary files under its roots while it runs) and a file whose name ends
//! in `#` and digits, and it fails the root at a file the crate can give no
//! key (a name with a control character), naming the file: the crate fails
//! its listing there, and dropping the file would bill the root without its
//! bytes. The walk runs on a blocking thread. The crate's paging inside one call is
//! not bounded by [`ScanOptions::max_pages_per_directory`], which counts the
//! requests made through the [`Lister`]. Consequently the request count in a result is the number
//! of listing requests made **through the [`Lister`]**: exact for a lister
//! whose page is one request, and a lower bound on the provider's own requests
//! with [`ObjectStoreLister`], where one call is at least one request. A
//! lister that repeats a continuation it already returned fails its root
//! instead of looping, and so does one whose continuations never end: a
//! directory is followed for at most [`ScanOptions::max_pages_per_directory`]
//! requests ([`DEFAULT_MAX_PAGES_PER_DIRECTORY`] unless set), and the root
//! fails at the limit.
//!
//! The scan holds what it lists in memory. The production lister returns a
//! whole root as one page, and the scan keeps the key of every object it has
//! totalled, so that an object under two roots is counted once. A scan of ten
//! million keys is several gigabytes of memory. Streaming is not built here.
//!
//! # What makes a scan billable
//!
//! [`StorageScanResult::billable`] is `true` exactly when [`StorageScanResult::blockers`]
//! is empty. A blocker is a root that failed to list (the other roots are still
//! totalled), a failed catalog read, an unresolved key (a record the scan
//! needed was unavailable, two roles read the key differently, or a bare
//! container may be another base's), a root the scan was asked for and cannot
//! list, a collection the catalog records at a location no listed root covers,
//! or a scan that listed no root at all. An unattributed key is not a blocker: the scan
//! established no tenant owns it, and it goes on the operator's line. A root
//! that lists nothing is not a blocker either: a collection with nothing
//! flushed has no object. The coverage check against an independent inventory
//! (slice b) is what tells an empty root from a mistyped prefix.
//!
//! `billable` says the totals are complete for the roots the scan was given.
//! It does not say every byte a tenant owns is in them. Two shapes the scan
//! knows of are not, and neither is a blocker: a graph's storage root, which
//! is taken from the request that creates the graph and is no configured root
//! (`src/graph/service_engine_factory.rs:104-107`), and a collection's vector
//! WAL before its flush (`{write-buffer directory}/wal/{collection id}/wal/…`),
//! a key shape the engine does not read, which lands on the operator's line.
//! Nor does it say every byte written outside the roots is reported: the scan
//! is told of no index projection's location
//! (`CatalogIndexLocationResolver`, `src/network/shared_services.rs:1670-1682`),
//! and index files written under one are in no total. All three are recorded
//! in TD-METERDIR-1.
//!
//! The scan lists **directories**, not configuration entries: entries that
//! name one directory are listed once and reported together under their
//! sources. Two of them may give one directory two roles: the shipped presets
//! do (`storage_locations[0]` is the data directory, so the global WAL
//! manifest's base and the WAL root are one directory). The engine reads each
//! key under both roles and answers one way, or returns `ConflictingBaseRoles`,
//! which is an unresolved key; the roles alone block nothing. An object under a root nested inside another is counted once.
//! A local file is told by its device, inode, size and last modification as
//! well as its key (an inode of `0` tells nothing), so a root that is a
//! symbolic link to another root (`data_dir=/data` beside
//! `file:///mnt/data`, `/data` a link to `/mnt/data`), or a hard link, counts
//! the file once. Every copy is read before the file is totalled: copies the
//! engine reads alike are one file, and the others go on the duplicates
//! line; copies it reads two ways (a link from the audit logs' storage into
//! a collection store, a hard link between two tenants' directories) are an
//! unresolved key, `LinkedCopiesDisagree`, which blocks the scan. Which copy
//! is listed first decides nothing. Each root keeps its
//! configured spelling: the catalog's locations are compared with it, so
//! resolving the link would put every collection of a server whose data
//! directory sits under a link (`/tmp` on macOS) outside its location.
//! Every object a root returned is totalled, including those a page brought
//! in before a later page failed, and the result carries the identity a
//! reader can check: the sum of the roots' objects minus
//! [`StorageScanResult::duplicates`] equals [`StorageScanResult::total`].
//! With [`ObjectStoreLister`] a root is one page, so a listing that fails
//! midway gives the root nothing: the root fails with no objects, which is a
//! blocker.
//!
//! A bucket's `https` spellings are that bucket:
//! `https://bucket.s3.<region>.amazonaws.com/a`,
//! `https://s3.<region>.amazonaws.com/bucket/a` and `s3://bucket/a` are one
//! directory, because the engine reads a cloud `https` URL as the object-store
//! crate reads it, and so are the spellings of one Azure container
//! (`abfss://container@account.dfs.fabric.microsoft.com/d` and
//! `https://account.blob.fabric.microsoft.com/d`). Two S3 buckets that differ
//! only in the case of their names are two, because S3-compatible stores keep
//! the case; an Azure container or a GCS bucket spelled in another case is
//! one, because those names are lower-case by the providers' rules. A
//! Cloudflare R2 URL keeps its account in its container's name: the same
//! bucket name under another account is another bucket. That name
//! (`s3://bucket@account.r2.cloudflarestorage.com`) is the engine's own, as
//! `az://container@account` is for an Azure container: no storage stack opens
//! either as a URL, so a root is to be written in a spelling the server
//! opens. A bucket or container spelled bare
//! (`s3://bucket`, `az://container`) beside a spelling that carries what the
//! bare one leaves to the server's environment (an R2 endpoint, an Azure
//! account) may be that bucket or container, and the engine refuses the bare
//! listing as `AmbiguousContainer`, so the scan is not billable. Name every
//! Azure root with its account, and spell an R2 bucket one way.
//!
//! The endpoint a bare `s3://` URL is opened against is not in the URL, and
//! the server's two storage stacks do not read it alike. The first stack, the
//! one the server writes through, builds its store from the environment and
//! then sets the endpoint `PROXIMADB_S3_ENDPOINT` names when it is set, the
//! region `PROXIMADB_S3_REGION` names, and path-style addressing when
//! `PROXIMADB_S3_FORCE_PATH_STYLE` is set
//! (`FilesystemFactory::aws_s3_config_from_env`, `aws_s3.rs`). The lister
//! this module uses is the second stack: `store_for_url` hands the process
//! environment to the object-store crate, which reads `AWS_ENDPOINT` (and
//! `AWS_ENDPOINT_URL`, `AWS_ENDPOINT_URL_S3`) and none of the
//! `PROXIMADB_S3_*` variables. Where the two disagree, a bare root is opened
//! by the lister against another endpoint than the one written under: the
//! listing fails, which is a blocker, or it lists a bucket of the same name
//! elsewhere. The scan does not read `PROXIMADB_S3_ENDPOINT`.
//!
//! A collection can be given a location of its creator's choosing when it is
//! created, and nothing confines that choice to the configured roots. The
//! catalog records where each collection is, so the scan checks every row
//! against the directories it lists: a location none of them covers is
//! reported in [`StorageScanResult::uncovered_locations`] and is a blocker, because
//! its bytes are in no total and a reader could not tell that from a tenant
//! that has none. With local roots included, a local location no listing can
//! address (a path relative to the working directory) is reported the same way,
//! and so is a location no object store opens.
//!
//! # Not built here
//!
//! The independent inventory and the 5% coverage check, the comparison with
//! the live counter, the daily schedule, and the operator endpoint and
//! metrics. The listing is an operator's read of every tenant's key names and
//! sizes: it names no tenant, is billed to none, and the lister refuses any
//! directory the configuration does not name.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use proximadb_object_store::ProximaObjectStore;
use proximadb_proto::proximadb_v1::Collection;
use serde::{Deserialize, Serialize};
use url::Url;

use crate::core::Config;
use crate::network::shared_services::resolve_warehouse_root;
use crate::services::spill_placement::{SPILL_URL_ENV, canonical_spill_url};
use crate::storage::object_attribution::{
    Attribution, BaseRole, CatalogRead, CatalogView, ConfiguredBase, OperatorReason,
    UnattributedReason, UnresolvedReason, attribute, normalize_container,
};
use crate::storage::persistence::write_ahead_log::config::{
    DurabilityMode, resolve_durability_mode,
};

/// The environment variables [`StorageRoots::from_config`] consults through
/// its injected lookup, in the order it consults them. This module adds none.
pub const ENVIRONMENT_KEYS: &[&str] = &[
    "PROXIMADB_WAL_LOCAL_DIR",
    "PROXIMADB_WAL_DURABILITY_MODE",
    "PROXIMADB_WAREHOUSE_ROOT_URL",
    "PROXIMADB_QUEUE_ROOT",
    "PROXIMADB_QUEUE_OBJECT_ARCHIVE",
    "PROXIMADB_IO_TRACE_SINK_OBJECT_STORE_URI",
    "PROXIMADB_RELATIONAL_SPILL_URL",
    "PROXIMADB_INDEX_PERSIST_URL",
    "PROXIMADB_MLFLOW_ARTIFACTS_URL",
    "PROXIMADB_OLTP_DURABLE_VOLUME",
    "PROXIMADB_OLTP_CONTROL_URL",
];

/// How many unresolved keys are recorded per reason, for the operator to
/// inspect. The objects and bytes of a reason are always exact.
const MAX_UNSOLVED_KEYS_PER_REASON: usize = 8;

// ─── The roots ─────────────────────────────────────────────────────────────

/// The engine's [`BaseRole`], as plain serializable data. The role decides
/// which key layouts a base is read as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ListingRootRole {
    /// A `storage_locations` entry: the directory whose direct children are
    /// collection roots.
    CollectionStore,
    /// The queue root or the queue object archive.
    Queue,
    /// The global AXIS index persistence directory.
    IndexPersistence,
    /// A WAL root: `{collection_id}/wal/…` per collection, the global manifest
    /// beside them.
    CollectionWal,
    /// The relational spill root.
    RelationalSpill,
    /// The security audit log's storage.
    AuditLog,
    /// Any other configured root, read by the shapes of its keys.
    Other,
}

impl From<BaseRole> for ListingRootRole {
    fn from(role: BaseRole) -> Self {
        match role {
            BaseRole::CollectionStore => Self::CollectionStore,
            BaseRole::Queue => Self::Queue,
            BaseRole::IndexPersistence => Self::IndexPersistence,
            BaseRole::CollectionWal => Self::CollectionWal,
            BaseRole::RelationalSpill => Self::RelationalSpill,
            BaseRole::AuditLog => Self::AuditLog,
            BaseRole::Other => Self::Other,
        }
    }
}

/// What kind of storage a configured root names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RootKind {
    /// An object store: the subject of the bill.
    ObjectStore,
    /// A `file://` URL: the operator's disk. Listed only when asked.
    File,
    /// A local path with no `scheme://`. Listed only when asked, and only
    /// when the path is absolute: a relative one names a directory the scan
    /// cannot resolve.
    LocalPath,
    /// A URL that names no directory a listing can address (`file://`, an
    /// empty value), or that no store opens ([`StorageRoot::problem`]).
    /// Never listed.
    NotALocation,
}

/// One configured root, as the configuration names it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StorageRoot {
    /// Where the value came from: a config key, an environment variable, or
    /// the derivation that produced it.
    pub source: String,
    /// The root as configured, verbatim.
    pub url: String,
    /// What the server writes here, in the engine's terms.
    pub role: BaseRole,
    /// What kind of storage the URL names.
    pub kind: RootKind,
    /// The container and key prefix a listing addresses, or `None` when the
    /// URL names none. An absolute local path has one: the `file:///` root
    /// it names.
    pub base: Option<ConfiguredBase>,
    /// Why a configured value was rejected, when it was.
    pub problem: Option<String>,
}

impl StorageRoot {
    /// Classify one root. The URL is kept as written and read trimmed.
    pub fn new(source: impl Into<String>, url: impl Into<String>, role: BaseRole) -> Self {
        let url = url.into();
        let trimmed = url.trim();
        // A `file` URL is refused when the server's storage would not agree on
        // the directory it names.
        if let Some(problem) = refused_file_url(trimmed) {
            return Self::rejected(source, url, role, problem);
        }
        // An absolute local path is the `file:///` root it names.
        let as_file_url: Option<String> = if trimmed.contains("://") {
            None
        } else if std::path::Path::new(trimmed).is_absolute() {
            Url::from_file_path(trimmed)
                .ok()
                .map(|parsed| parsed.to_string())
        } else {
            None
        };
        let read = ConfiguredBase::read_url(as_file_url.as_deref().unwrap_or(trimmed), role);
        match read {
            Err(problem) => Self::rejected(source, url, role, problem),
            Ok(base) => {
                let is_file = Url::parse(trimmed).is_ok_and(|parsed| parsed.scheme() == "file");
                let kind = match &base {
                    Some(_) if as_file_url.is_some() => RootKind::LocalPath,
                    Some(_) if is_file => RootKind::File,
                    Some(_) => RootKind::ObjectStore,
                    None if is_file || trimmed.contains("://") => RootKind::NotALocation,
                    None => RootKind::LocalPath,
                };
                Self {
                    source: source.into(),
                    url,
                    role,
                    kind,
                    base,
                    problem: None,
                }
            }
        }
    }

    /// Why a root the scan skipped cannot be listed, where that keeps a scan
    /// from being billable. `None` for a root the caller left out (a local
    /// root unless `file_roots_included`) and for one that names no location
    /// (`file://`, an empty value); for every other skipped root, the reason.
    fn unlistable(&self, file_roots_included: bool) -> Option<String> {
        let trimmed = self.url.trim();
        let is_file = Url::parse(trimmed).is_ok_and(|parsed| parsed.scheme() == "file");
        match self.kind {
            RootKind::ObjectStore | RootKind::File => None,
            // An absolute local path with local roots included is listed, and
            // never reaches this; a relative one cannot be resolved.
            RootKind::LocalPath if trimmed.is_empty() => None,
            RootKind::LocalPath => file_roots_included.then(|| {
                "a path relative to the working directory: the scan cannot say which \
                 directory it names"
                    .to_string()
            }),
            RootKind::NotALocation => match &self.problem {
                None => None,
                Some(problem) if is_file => file_roots_included.then(|| problem.clone()),
                Some(problem) => Some(problem.clone()),
            },
        }
    }

    /// A configured value the server would refuse at the root's own reader.
    fn rejected(
        source: impl Into<String>,
        url: impl Into<String>,
        role: BaseRole,
        problem: String,
    ) -> Self {
        Self {
            source: source.into(),
            url: url.into(),
            role,
            kind: RootKind::NotALocation,
            base: None,
            problem: Some(problem),
        }
    }
}

/// Why a `file` URL names no directory the scan can list, when it does not.
///
/// One with an authority is a path relative to the working directory
/// (`file://./metadata`, the configuration's built-in default) or a share on
/// another machine (`file://server/share`): the object-store crate opens
/// neither. One written with a single slash (`file:/srv/x`) or with
/// `localhost` (`file://localhost/x`) the server's two storage stacks read
/// differently: `/srv/x` and `/x` to the object-store crate
/// (`ObjectStoreScheme::parse`), a path relative to the working directory to
/// the filesystem factory (`FilesystemFactory::resolve_path`). A listing
/// cannot say which directory it names. A `file` URL that names no directory
/// at all (`file://`, `file:///`, `file:/`) is no one's root and is not
/// refused.
fn refused_file_url(trimmed: &str) -> Option<String> {
    let parsed = Url::parse(trimmed)
        .ok()
        .filter(|parsed| parsed.scheme() == "file")?;
    if let Some(host) = parsed.host_str().filter(|host| !host.is_empty()) {
        return Some(format!(
            "a file URL with an authority (`{host}`) names a path relative to the working \
             directory or a share on another machine, which the object-store crate does not \
             open; name an absolute path (file:///srv/pdb/metadata)"
        ));
    }
    if parsed.path().is_empty() || parsed.path() == "/" {
        return None;
    }
    if let Some(path) = trimmed.strip_prefix("file://")
        && path.starts_with('/')
    {
        if path.contains('%') {
            Some(
                "a file URL whose path holds `%`: the first storage stack writes `%64` as \
                 written and the object-store crate decodes it to `d`, so the two name two \
                 directories; write the path without an escape"
                    .to_string(),
            )
        } else if path.contains("//") {
            Some(
                "a file URL with an empty segment (`//`): the walk names its files without \
                 it while the engine reads the root with it, so no file would be under its \
                 root; write each separator once"
                    .to_string(),
            )
        } else {
            None
        }
    } else {
        Some(
            "a file URL not written `file:///`, in lower case: the server's two storage \
             stacks read it differently (`/srv/x` and `/x` to the object-store crate, a path \
             relative to the working directory to the filesystem factory, which strips \
             `file://` as written and keeps the scheme's case), so a listing cannot say \
             which directory it names; write it `file:///srv/x`"
                .to_string(),
        )
    }
}

/// Called with each entry of a local walk before the walk reads the entry's
/// type: a test removes the entry here to stand for a file the server removes
/// while the walk runs. `None` in production.
type BeforeEntry = Option<Arc<dyn Fn(&std::path::Path) + Send + Sync>>;

/// A local directory's root, from its `file:///` URL.
fn local_root(url: &str) -> Result<Opened, String> {
    let parsed = Url::parse(url).map_err(|error| format!("does not parse as a URL: {error}"))?;
    let root = parsed
        .to_file_path()
        .map_err(|_| "a file URL with an authority names no path of this machine".to_string())?;
    if !root.is_absolute() {
        return Err("names no absolute path".to_string());
    }
    Ok(Opened::Local { root })
}

/// Every regular file below a local root, as the object-store crate's lister
/// would name and measure it, with no symbolic link followed and none listed.
/// A key is the file's path from the filesystem root, the local container.
fn walk_local(
    root: &std::path::Path,
    before_entry: &BeforeEntry,
) -> Result<Vec<ListedObject>, String> {
    let mut objects = Vec::new();
    walk_directory(root, before_entry, &mut objects)?;
    Ok(objects)
}

/// One directory of a local walk. An entry removed while the walk reads it
/// is skipped, as the object-store crate skips it (`local.rs`,
/// `convert_entry` and `convert_walkdir_result` take `NotFound` for nothing):
/// the server writes and removes temporary files under its roots while it
/// runs. Any other error fails the walk and names the path it was read at.
fn walk_directory(
    directory: &std::path::Path,
    before_entry: &BeforeEntry,
    objects: &mut Vec<ListedObject>,
) -> Result<(), String> {
    let failed =
        |path: &std::path::Path, error: std::io::Error| format!("{}: {error}", path.display());
    let gone = |error: &std::io::Error| error.kind() == std::io::ErrorKind::NotFound;
    // A directory that does not exist lists empty, as it does through the
    // crate: a root the server has not created yet is no failed root.
    let entries = match std::fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) if gone(&error) => return Ok(()),
        Err(error) => return Err(failed(directory, error)),
    };
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(error) if gone(&error) => continue,
            Err(error) => return Err(failed(directory, error)),
        };
        let path = entry.path();
        if let Some(hook) = before_entry {
            hook(&path);
        }
        // The type of an entry of `read_dir` is read without traversing a
        // symbolic link.
        let kind = match entry.file_type() {
            Ok(kind) => kind,
            Err(error) if gone(&error) => continue,
            Err(error) => return Err(failed(&path, error)),
        };
        if kind.is_symlink() {
            continue;
        }
        if kind.is_dir() {
            walk_directory(&path, before_entry, objects)?;
        } else if kind.is_file() {
            let Some(key) = local_key(&path)? else {
                continue;
            };
            let metadata = match entry.metadata() {
                Ok(metadata) => metadata,
                Err(error) if gone(&error) => continue,
                Err(error) => return Err(failed(&path, error)),
            };
            objects.push(ListedObject {
                key,
                bytes: metadata.len(),
                file: file_identity(&metadata),
            });
        }
    }
    Ok(())
}

/// The device, inode and last modification of a local file.
#[cfg(unix)]
fn file_identity(metadata: &std::fs::Metadata) -> Option<LocalFile> {
    use std::os::unix::fs::MetadataExt;
    Some(LocalFile {
        device: metadata.dev(),
        inode: metadata.ino(),
        modified: (metadata.mtime(), metadata.mtime_nsec()),
    })
}

/// No identity where the platform gives none: a file is then told by its key.
#[cfg(not(unix))]
fn file_identity(_metadata: &std::fs::Metadata) -> Option<LocalFile> {
    None
}

/// The key the object-store crate's lister gives a local file: its path from
/// the filesystem root, as the crate's `Path`. `Ok(None)` for a file the
/// crate skips, one whose name ends in `#` and digits (`is_valid_file_path`,
/// `local.rs`). A file the crate can give no key (a name with a control
/// character, or not UTF-8) fails the crate's listing, and fails the walk
/// here: dropping it would bill the root without its bytes.
fn local_key(path: &std::path::Path) -> Result<Option<String>, String> {
    let unnamed = |why: String| {
        format!(
            "{}: the object-store crate gives this file no key ({why}), and fails the listing",
            path.display()
        )
    };
    let url = Url::from_file_path(path).map_err(|()| unnamed("not a file URL".to_string()))?;
    let key = object_store::path::Path::from_url_path(url.path())
        .map_err(|error| unnamed(error.to_string()))?;
    let Some(name) = key.filename() else {
        return Err(unnamed("no file name".to_string()));
    };
    if let Some((_, suffix)) = name.split_once('#')
        && !suffix.is_empty()
        && suffix.bytes().all(|byte| byte.is_ascii_digit())
    {
        return Ok(None);
    }
    Ok(Some(key.to_string()))
}

/// Every root the configuration names, in the order [`StorageRoots::from_config`]
/// collects them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StorageRoots {
    /// The roots.
    pub roots: Vec<StorageRoot>,
}

impl StorageRoots {
    /// Name every root the server is configured to write to, each with the
    /// engine's role for it.
    ///
    /// `env` supplies the environment: the caller passes a lookup over
    /// [`std::env::var`], a test a table. A blank value is unset. Values the
    /// root's own reader validates are validated by that reader
    /// ([`canonical_spill_url`]): a value it refuses is kept as a root with a
    /// `problem` and no base, so it is reported rather than dropped. The
    /// warehouse root's resolver ([`resolve_warehouse_root`]) refuses nothing
    /// to its caller: an override it rejects is replaced by the default, which
    /// is then the root the server writes under and the root named here. A
    /// value no object store opens — one the object-store crate's own builder
    /// refuses — is kept with that reason too ([`ConfiguredBase::read_url`]).
    ///
    /// Several entries may name one directory (the shipped presets put the
    /// global WAL manifest and a collection's WAL in one): the directory is
    /// listed once, and the engine reads each key under every role it is
    /// given there ([`scan`]).
    pub fn from_config(config: &Config, env: &dyn Fn(&str) -> Option<String>) -> Self {
        // A blank value is unset; anything else is passed on as read.
        let lookup = |key: &str| env(key).filter(|value| !value.trim().is_empty());
        let storage = &config.storage;
        let wal = &storage.wal_config;
        let data_dir = config.server.data_dir.display().to_string();
        let mut roots = Vec::new();

        for (index, location) in storage.storage_locations.iter().enumerate() {
            roots.push(StorageRoot::new(
                format!("storage.storage_locations[{index}].url"),
                location.url.clone(),
                BaseRole::CollectionStore,
            ));
        }
        roots.push(StorageRoot::new(
            "storage.metadata_url",
            storage.metadata_url.clone(),
            BaseRole::Other,
        ));
        roots.push(StorageRoot::new(
            "storage.wal_config.write_buffer_directory",
            wal.write_buffer_directory.clone(),
            BaseRole::Other,
        ));

        // The WAL root, as the WAL writer's ladder folds it: an explicit root
        // (`PROXIMADB_WAL_LOCAL_DIR` > TOML, trimmed, trailing slashes
        // dropped, blank unset: `write_ahead_log/mod.rs:133-143`), else the
        // `{data_dir}/wal` default when the resolved mode is `local_volume`
        // (`write_ahead_log/config.rs:142`), else none: in
        // `object_store_serverless` a collection's WAL lies under its
        // catalog base. The boot stamp wins when the database applied one.
        let clean = |value: &str| {
            let value = value.trim().trim_end_matches('/').to_string();
            (!value.is_empty()).then_some(value)
        };
        let explicit = lookup("PROXIMADB_WAL_LOCAL_DIR")
            .and_then(|value| clean(&value))
            .map(|dir| ("PROXIMADB_WAL_LOCAL_DIR", dir))
            .or_else(|| {
                wal.wal_local_dir
                    .as_deref()
                    .and_then(clean)
                    .map(|dir| ("storage.wal_config.wal_local_dir", dir))
            });
        let explicit_dir = explicit.as_ref().map(|(_, dir)| dir.as_str());
        let resolution = match &wal.resolved_durability {
            Some(stamped) => stamped.clone(),
            None => {
                let declared = lookup("PROXIMADB_WAL_DURABILITY_MODE")
                    .and_then(|value| DurabilityMode::parse(&value))
                    .or(wal.durability_mode);
                resolve_durability_mode(
                    declared,
                    explicit_dir,
                    &wal.write_buffer_directory,
                    Some(&config.server.data_dir),
                )
            }
        };
        let wal_root = resolution.effective_wal_root(explicit_dir);
        let wal_source = match &explicit {
            Some((source, _)) => source.to_string(),
            // Reached only with a root, which is then the default.
            None => "default: file://{data_dir}/wal (local_volume, no explicit root)".to_string(),
        };
        if let Some(url) = wal_root {
            roots.push(StorageRoot::new(wal_source, url, BaseRole::CollectionWal));
        }

        // The global WAL manifest's base: the explicit location, else the
        // first data directory with `/wal` (`manifest/mod.rs`, `open`).
        // The first data directory is `storage_locations[0]`, else the write
        // buffer directory (`shared_services.rs:1301-1320`).
        let first_data_directory = storage
            .storage_locations
            .first()
            .map(|location| location.url.clone())
            .unwrap_or_else(|| wal.write_buffer_directory.clone());
        let manifest = match wal.global_manifest_url.as_deref() {
            Some(url) => StorageRoot::new(
                "storage.wal_config.global_manifest_url",
                url,
                BaseRole::Other,
            ),
            None => StorageRoot::new(
                "derived: the first data directory + /wal \
                 (storage.storage_locations[0].url, else \
                 storage.wal_config.write_buffer_directory)",
                format!("{}/wal", first_data_directory.trim_end_matches('/')),
                BaseRole::Other,
            ),
        };
        roots.push(manifest);

        // The warehouse root, through the one resolver every server caller
        // uses (`shared_services.rs:132-186`): the override, or the default.
        let warehouse = resolve_warehouse_root(&config.server.data_dir, |key: &str| lookup(key));
        roots.push(StorageRoot::new(
            if warehouse.from_override {
                "PROXIMADB_WAREHOUSE_ROOT_URL"
            } else {
                "default: file://{data_dir}/warehouse"
            },
            warehouse.url,
            BaseRole::Other,
        ));

        // The queue root and archive, env over TOML (`config.rs:412-420`). No
        // root anywhere means the queue is off and the archive is not read.
        let queue_root = lookup("PROXIMADB_QUEUE_ROOT")
            .map(|root| ("PROXIMADB_QUEUE_ROOT", root))
            .or_else(|| {
                config
                    .queue
                    .as_ref()
                    .and_then(|queue| queue.root.clone())
                    .map(|root| ("[queue].root", root))
            });
        if let Some((source, root)) = queue_root {
            roots.push(StorageRoot::new(source, root, BaseRole::Queue));
            let archive = lookup("PROXIMADB_QUEUE_OBJECT_ARCHIVE")
                .map(|url| ("PROXIMADB_QUEUE_OBJECT_ARCHIVE", url))
                .or_else(|| {
                    config
                        .queue
                        .as_ref()
                        .and_then(|queue| queue.object_archive.clone())
                        .map(|url| ("[queue].object_archive", url))
                });
            if let Some((source, url)) = archive {
                roots.push(StorageRoot::new(source, url, BaseRole::Queue));
            }
        }

        // The trace sink's object store, env over TOML (`config.rs:306-308`).
        // Collected whenever it is configured, enabled or not: segments
        // written while it was enabled remain in the bucket.
        let trace_sink = lookup("PROXIMADB_IO_TRACE_SINK_OBJECT_STORE_URI")
            .map(|url| ("PROXIMADB_IO_TRACE_SINK_OBJECT_STORE_URI", url))
            .or_else(|| {
                config
                    .observability
                    .as_ref()
                    .and_then(|observability| observability.io_trace_sink.as_ref())
                    .and_then(|sink| sink.object_store_uri.clone())
                    .map(|url| ("[observability.io_trace_sink].object_store_uri", url))
            });
        if let Some((source, url)) = trace_sink {
            roots.push(StorageRoot::new(source, url, BaseRole::Other));
        }

        // The relational spill, canonicalized by its own reader
        // (`spill_placement.rs:495`).
        if let Some(raw) = lookup(SPILL_URL_ENV) {
            match canonical_spill_url(&raw) {
                Ok(url) => {
                    roots.push(StorageRoot::new(
                        SPILL_URL_ENV,
                        url,
                        BaseRole::RelationalSpill,
                    ));
                }
                Err(error) => {
                    roots.push(StorageRoot::rejected(
                        SPILL_URL_ENV,
                        raw,
                        BaseRole::RelationalSpill,
                        format!("{SPILL_URL_ENV}: {error}"),
                    ));
                }
            }
        }

        // Index persistence: the override, else `{data_dir}/axis_indexes`
        // (`shared_services.rs:1662-1665`).
        let index_persistence = lookup("PROXIMADB_INDEX_PERSIST_URL")
            .map(|url| ("PROXIMADB_INDEX_PERSIST_URL", url))
            .unwrap_or_else(|| {
                (
                    "default: {data_dir}/axis_indexes",
                    format!("file://{}/axis_indexes", data_dir.trim_end_matches('/')),
                )
            });
        roots.push(StorageRoot::new(
            index_persistence.0,
            index_persistence.1,
            BaseRole::IndexPersistence,
        ));

        // MLflow artifacts (`rest/mlflow/mod.rs:49`).
        if let Some(url) = lookup("PROXIMADB_MLFLOW_ARTIFACTS_URL") {
            roots.push(StorageRoot::new(
                "PROXIMADB_MLFLOW_ARTIFACTS_URL",
                url,
                BaseRole::Other,
            ));
        }

        // The writer-epoch control log exists only with a durable volume
        // (`config.rs:116-137`): its URL, env over TOML.
        let volume = config
            .oltp
            .as_ref()
            .and_then(|oltp| oltp.durable_volume.clone());
        let volume_configured =
            volume.is_some() || lookup("PROXIMADB_OLTP_DURABLE_VOLUME").is_some();
        let control_url = lookup("PROXIMADB_OLTP_CONTROL_URL")
            .map(|url| ("PROXIMADB_OLTP_CONTROL_URL", url))
            .or_else(|| {
                volume
                    .as_ref()
                    .and_then(|volume_config| volume_config.control_url.clone())
                    .map(|url| ("[oltp.durable_volume].control_url", url))
            });
        if let Some((source, url)) = control_url.filter(|_| volume_configured) {
            roots.push(StorageRoot::new(source, url, BaseRole::Other));
        }

        // The audit log's storage, whenever one is configured: the server
        // writes one object per event under it (`src/audit/logger.rs:242-274`,
        // `src/audit/storage.rs`, `ObjectStoreAuditStorage::object_url`), and
        // what was written while audit logging was on, or before security was
        // turned off, remains. The bill is for what exists. A local audit
        // directory is a root too, skipped unless local roots are asked for
        // like every other. The server refuses to start on the two backends
        // it does not implement (`logger.rs`): nothing is written under them.
        if let Some(audit) = config.security.as_ref().map(|security| &security.audit) {
            let storage = match &audit.storage_backend {
                crate::security::AuditStorageBackend::File { directory } => Some(directory.clone()),
                crate::security::AuditStorageBackend::S3 { bucket, .. } => {
                    Some(format!("s3://{bucket}/audit"))
                }
                crate::security::AuditStorageBackend::Database { .. }
                | crate::security::AuditStorageBackend::Combined { .. } => None,
            };
            if let Some(url) = storage {
                roots.push(StorageRoot::new(
                    "security.audit.storage_backend",
                    url,
                    BaseRole::AuditLog,
                ));
            }
        }

        Self { roots }
    }
}

/// One directory the configuration names, with every entry that names it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Directory {
    container: String,
    key_prefix: String,
    /// The URLs of the entries that name the directory, each once, in the
    /// order they were configured: a store is opened by the first that opens.
    urls: Vec<String>,
    sources: Vec<String>,
    roles: Vec<ListingRootRole>,
}

impl Directory {
    /// Group the roots that name a directory by `(container, key prefix)`,
    /// in that order.
    fn index<'a>(
        roots: impl IntoIterator<Item = &'a StorageRoot>,
    ) -> BTreeMap<(String, String), Self> {
        let mut directories: BTreeMap<(String, String), Self> = BTreeMap::new();
        for root in roots {
            let Some(base) = &root.base else {
                continue;
            };
            let directory = directories
                .entry((base.container.clone(), base.key_prefix.clone()))
                .or_insert_with(|| Self {
                    container: base.container.clone(),
                    key_prefix: base.key_prefix.clone(),
                    urls: Vec::new(),
                    sources: Vec::new(),
                    roles: Vec::new(),
                });
            let trimmed = root.url.trim();
            let url = if root.kind == RootKind::LocalPath {
                Url::from_file_path(trimmed)
                    .map(|parsed| parsed.to_string())
                    .unwrap_or_else(|()| trimmed.to_string())
            } else {
                trimmed.to_string()
            };
            if !directory.urls.contains(&url) {
                directory.urls.push(url);
            }
            directory.sources.push(root.source.clone());
            let role = ListingRootRole::from(root.role);
            if !directory.roles.contains(&role) {
                directory.roles.push(role);
            }
        }
        for directory in directories.values_mut() {
            directory.roles.sort();
        }
        directories
    }
}

// ─── Listing ───────────────────────────────────────────────────────────────

/// One listed object: its key in its container and its size in bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListedObject {
    /// The key inside the container, as the store lists it.
    pub key: String,
    /// The object's size in bytes.
    pub bytes: u64,
    /// A local file's identity, which tells one file listed under two keys
    /// (a root that is a symbolic link to another root, a hard link) from two
    /// files. `None` for an object in an object store, which is told by its
    /// key alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<LocalFile>,
}

/// A local file as the walk read it. With the file's size, it tells one file
/// listed under two keys from two files, and from a file that took the inode
/// of one removed while the scan ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LocalFile {
    /// The device the file is stored on.
    pub device: u64,
    /// Its inode on that device. An inode of `0` names no file: a file with
    /// it is told by its key alone.
    pub inode: u64,
    /// Its last modification, as seconds and nanoseconds since the Unix epoch.
    pub modified: (i64, i64),
}

/// An opaque continuation a lister issues for the rest of a listing.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PageToken(pub String);

/// What one listing request returned.
///
/// A request returns a bounded page, so a root with more objects than one
/// request returns is listed completely by following [`ListedPage::next`].
/// A lister whose store pages internally returns the whole root as one page
/// and no continuation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListedPage {
    /// The objects this request returned.
    pub objects: Vec<ListedObject>,
    /// The continuation for the rest of the root, or `None` when this page
    /// is the last.
    pub next: Option<PageToken>,
}

/// Why a listing request failed, or why the scan stopped following one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ListError {
    /// The store could not be reached or refused the listing.
    Store {
        /// What the store reported.
        message: String,
    },
    /// The lister refuses the directory: no configured root names it.
    RootNotConfigured {
        /// The container that was asked for.
        container: String,
        /// The prefix that was asked for.
        key_prefix: String,
    },
    /// The lister returns whole roots and issues no continuations, so it
    /// cannot serve one.
    ContinuationUnsupported {
        /// The container that was asked for.
        container: String,
        /// The prefix that was asked for.
        key_prefix: String,
    },
    /// The lister returned a continuation it had already returned. The scan
    /// stops rather than list the root in a circle.
    RepeatedContinuation {
        /// The repeated continuation.
        token: String,
    },
    /// The lister kept issuing continuations, and the scan stopped at the
    /// page limit it was given.
    PageLimit {
        /// The directory's container.
        container: String,
        /// The directory's prefix.
        key_prefix: String,
        /// The limit that was reached.
        pages: u64,
    },
}

/// Lists one directory of one container. The scan's only I/O.
///
/// `container` is the bucket or container as the listing names it and
/// `prefix` the directory's prefix inside it, without surrounding slashes.
/// Every returned key must lie under that prefix; a key under no configured
/// root comes back from the attribution engine unresolved and makes the scan
/// unbillable.
#[async_trait]
pub trait Lister: Send + Sync {
    /// The first page of the listing of one directory.
    async fn list(&self, container: &str, prefix: &str) -> Result<ListedPage, ListError>;

    /// The page a continuation names. Called only with a token this lister
    /// issued for the same directory.
    async fn list_next(
        &self,
        container: &str,
        prefix: &str,
        from: &PageToken,
    ) -> Result<ListedPage, ListError>;
}

/// What the production [`Lister`] lists one directory with.
#[derive(Clone)]
enum Opened {
    /// A store the object-store crate opened for the directory's URL.
    Store(Arc<ProximaObjectStore>),
    /// A local directory: it is walked, and no store opens it.
    Local { root: std::path::PathBuf },
}

/// The production [`Lister`]: one opened store, or one local directory, per
/// configured directory.
///
/// An object-store directory is listed through `ProximaObjectStore`, which
/// pages internally and returns the whole root
/// (`proximadb-object-store/src/lib.rs:554-565`): one call and one page, and a
/// continuation is never issued. A local directory (`file:///`) is walked
/// here with `std::fs::read_dir`, whose entry type is read without traversing
/// a symbolic link. The crate's own lister follows links (`local.rs`,
/// `follow_links(true)`), so a link to a directory outside the root added its
/// bytes, and a second link to one file counted the file again under its
/// second path. A link is skipped here, be it to a directory or to a file,
/// and so is an entry that is neither a regular file nor a directory. A
/// directory that does not exist lists empty, as it does through the crate.
/// A directory whose store cannot be opened is not dropped: every request
/// for it fails with what the store reported, and the scan records the root
/// as failed. A directory no root names is refused.
#[derive(Clone)]
pub struct ObjectStoreLister {
    stores: HashMap<(String, String), Result<Opened, String>>,
    before_entry: BeforeEntry,
}

impl std::fmt::Debug for ObjectStoreLister {
    /// The directories the lister serves, in order, and for each whether
    /// it opened. The stores themselves do not implement `Debug`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut directories: Vec<&(String, String)> = self.stores.keys().collect();
        directories.sort();
        f.debug_struct("ObjectStoreLister")
            .field(
                "directories",
                &directories
                    .iter()
                    .map(|key| match &self.stores[key] {
                        Ok(_) => format!("{}/{}", key.0, key.1),
                        Err(error) => format!("{}/{}: {error}", key.0, key.1),
                    })
                    .collect::<Vec<_>>(),
            )
            .finish()
    }
}

impl ObjectStoreLister {
    /// Open a store for every object-store directory these roots name, and
    /// take every local one as the directory its URL names. Never fails: a
    /// directory that cannot be opened is kept as its error.
    pub fn open(roots: &StorageRoots) -> Self {
        Self::open_with(roots, |url| {
            ProximaObjectStore::from_url(url)
                .map(Arc::new)
                .map_err(|error| error.to_string())
        })
    }

    /// [`Self::open`] with the store's opener given: an object-store
    /// directory is opened by the first of its URLs that opens. Several
    /// configuration entries can name one directory, and the server does not
    /// open every spelling of it (`store_for_url` reads its `adls://` and
    /// `gcs://` aliases with a case-sensitive prefix while the engine folds
    /// the scheme), so the first entry's spelling may be one the store
    /// refuses. A local directory is not opened: it is walked.
    fn open_with(
        roots: &StorageRoots,
        open: impl Fn(&str) -> Result<Arc<ProximaObjectStore>, String>,
    ) -> Self {
        let stores = Directory::index(roots.roots.iter())
            .into_values()
            .map(|directory| {
                let opened = if directory.container == "file://" {
                    directory
                        .urls
                        .iter()
                        .find_map(|url| local_root(url).ok())
                        .ok_or_else(|| {
                            "a local directory no URL names as a path of this machine".to_string()
                        })
                } else {
                    let mut opened = Err("the directory names no URL".to_string());
                    for url in &directory.urls {
                        opened = open(url);
                        if opened.is_ok() {
                            break;
                        }
                    }
                    opened.map(Opened::Store)
                };
                ((directory.container, directory.key_prefix), opened)
            })
            .collect();
        Self {
            stores,
            before_entry: None,
        }
    }

    fn opened_for(&self, container: &str, prefix: &str) -> Result<Opened, ListError> {
        let key = (
            normalize_container(container),
            prefix.trim_matches('/').to_string(),
        );
        match self.stores.get(&key) {
            None => Err(ListError::RootNotConfigured {
                container: key.0,
                key_prefix: key.1,
            }),
            Some(Err(message)) => Err(ListError::Store {
                message: message.clone(),
            }),
            Some(Ok(opened)) => Ok(opened.clone()),
        }
    }
}

#[async_trait]
impl Lister for ObjectStoreLister {
    async fn list(&self, container: &str, prefix: &str) -> Result<ListedPage, ListError> {
        let objects = match self.opened_for(container, prefix)? {
            Opened::Store(store) => store
                .list(None)
                .await
                .map_err(|error| ListError::Store {
                    message: error.to_string(),
                })?
                .into_iter()
                .map(|meta| ListedObject {
                    key: meta.location.to_string(),
                    bytes: meta.size,
                    file: None,
                })
                .collect(),
            Opened::Local { root } => {
                // The walk reads the filesystem with blocking calls: it runs
                // where blocking does not stall the runtime's workers.
                let before_entry = self.before_entry.clone();
                let shown = root.display().to_string();
                tokio::task::spawn_blocking(move || walk_local(&root, &before_entry))
                    .await
                    .map_err(|error| ListError::Store {
                        message: format!("{shown}: the walk stopped: {error}"),
                    })?
                    .map_err(|message| ListError::Store { message })?
            }
        };
        Ok(ListedPage {
            objects,
            next: None,
        })
    }

    async fn list_next(
        &self,
        container: &str,
        prefix: &str,
        _from: &PageToken,
    ) -> Result<ListedPage, ListError> {
        Err(ListError::ContinuationUnsupported {
            container: normalize_container(container),
            key_prefix: prefix.trim_matches('/').to_string(),
        })
    }
}

// ─── The result ────────────────────────────────────────────────────────────

/// Objects and their bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Line {
    /// The number of objects.
    pub objects: u64,
    /// Their size in bytes.
    pub bytes: u64,
}

impl Line {
    fn of(bytes: u64) -> Self {
        Self { objects: 1, bytes }
    }
}

impl std::ops::AddAssign for Line {
    fn add_assign(&mut self, other: Self) {
        // Saturating: a total is summed over every object of every root, and
        // a wrapped byte count would be a bill of the wrong size, not an
        // error. A saturated total is not flagged: it takes 2^64 bytes, more
        // than any store holds.
        self.objects = self.objects.saturating_add(other.objects);
        self.bytes = self.bytes.saturating_add(other.bytes);
    }
}

impl std::ops::Add for Line {
    type Output = Self;
    fn add(mut self, other: Self) -> Self {
        self += other;
        self
    }
}

impl std::iter::Sum for Line {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::default(), |sum, line| sum + line)
    }
}

/// Why an object is the server's own, as plain data: the engine's
/// [`OperatorReason`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OperatorCode {
    /// Under `_operator/`.
    OperatorPrefix,
    /// The system catalog.
    SystemCatalog,
    /// The fallback (native) catalog's own files.
    FallbackCatalog,
    /// Partition leases.
    PartitionLease,
    /// The writer-epoch control log.
    ControlLog,
    /// The global WAL manifest.
    GlobalManifest,
    /// The object-store spill's two marker files.
    SpillMarker,
    /// The audit log.
    AuditLog,
    /// The graph collection registry.
    GraphRegistry,
    /// A coordination lock file.
    CoordinationLock,
}

impl OperatorCode {
    fn of(reason: &OperatorReason) -> Self {
        match reason {
            OperatorReason::OperatorPrefix => Self::OperatorPrefix,
            OperatorReason::SystemCatalog => Self::SystemCatalog,
            OperatorReason::FallbackCatalog => Self::FallbackCatalog,
            OperatorReason::PartitionLease => Self::PartitionLease,
            OperatorReason::ControlLog => Self::ControlLog,
            OperatorReason::GlobalManifest => Self::GlobalManifest,
            OperatorReason::SpillMarker => Self::SpillMarker,
            OperatorReason::AuditLog => Self::AuditLog,
            OperatorReason::GraphRegistry => Self::GraphRegistry,
            OperatorReason::CoordinationLock => Self::CoordinationLock,
        }
    }
}

/// Why the scan established that no tenant owns an object, as plain data: the
/// engine's [`UnattributedReason`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnattributedCode {
    /// A collection root no live collection claims.
    DropLeftover,
    /// The record store's stand-in for a write that resolved no tenant.
    NoTenantResolved,
    /// A typed root that also reads as an account render, claimed by no row.
    AmbiguousTypedRoot,
    /// A claimed collection root at a location the row does not record.
    CollectionLocationMismatch,
    /// A tenant segment that decodes to more than one admissible tenant.
    AmbiguousTenantEncoding,
    /// A graph payload that reads as two tenants' graphs.
    AmbiguousGraphScope,
    /// A key that reads as tenant-named and as a nested collection root.
    AmbiguousCollectionLocation,
    /// A file under the index-persistence root: never billed to a tenant.
    IndexPersistKeyAmbiguous,
    /// A live collection whose row records no owner.
    OwnerAbsent,
    /// A graph of the default tenant.
    DefaultTenantGraph,
    /// The graph segment store's shared segments.
    GraphSegmentStore,
    /// A queue segment or sidecar.
    QueueObject,
    /// The key names no tenant and no collection root.
    KeyNamesNoTenant,
    /// A typed-shaped key whose segments do not decode as ids.
    TypedShapeWithoutIdentity,
    /// A segment of the shared document WAL.
    SharedDocumentWal,
    /// A segment of the shared observability WAL.
    SharedObservabilityWal,
}

impl UnattributedCode {
    fn of(reason: &UnattributedReason) -> Self {
        match reason {
            UnattributedReason::DropLeftover => Self::DropLeftover,
            UnattributedReason::NoTenantResolved => Self::NoTenantResolved,
            UnattributedReason::AmbiguousTypedRoot { .. } => Self::AmbiguousTypedRoot,
            UnattributedReason::CollectionLocationMismatch { .. } => {
                Self::CollectionLocationMismatch
            }
            UnattributedReason::AmbiguousTenantEncoding => Self::AmbiguousTenantEncoding,
            UnattributedReason::AmbiguousGraphScope => Self::AmbiguousGraphScope,
            UnattributedReason::AmbiguousCollectionLocation => Self::AmbiguousCollectionLocation,
            UnattributedReason::IndexPersistKeyAmbiguous => Self::IndexPersistKeyAmbiguous,
            UnattributedReason::OwnerAbsent => Self::OwnerAbsent,
            UnattributedReason::DefaultTenantGraph => Self::DefaultTenantGraph,
            UnattributedReason::GraphSegmentStore => Self::GraphSegmentStore,
            UnattributedReason::QueueObject => Self::QueueObject,
            UnattributedReason::KeyNamesNoTenant => Self::KeyNamesNoTenant,
            UnattributedReason::TypedShapeWithoutIdentity => Self::TypedShapeWithoutIdentity,
            UnattributedReason::SharedDocumentWal => Self::SharedDocumentWal,
            UnattributedReason::SharedObservabilityWal => Self::SharedObservabilityWal,
        }
    }
}

/// What the scan needed and could not get, as plain data: the engine's
/// [`UnresolvedReason`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnresolvedCode {
    /// The catalog read failed and only the catalog settles the key.
    CatalogReadFailed,
    /// A live row's owner signals name more than one tenant.
    ConflictingOwners,
    /// Two catalog rows claim one collection id or typed root.
    DuplicateCollectionClaim,
    /// Two configured roles read the key differently.
    ConflictingBaseRoles,
    /// An Azure container that matches configured bases of two accounts.
    AmbiguousContainer,
    /// The key lies under no configured root.
    NotUnderConfiguredRoot,
    /// One local file listed under several keys (a root that is a symbolic
    /// link to another root, a hard link) that the engine reads two ways: as
    /// two tenants', or as a tenant's and the server's.
    LinkedCopiesDisagree,
}

impl UnresolvedCode {
    fn of(reason: &UnresolvedReason) -> Self {
        match reason {
            UnresolvedReason::CatalogReadFailed { .. } => Self::CatalogReadFailed,
            UnresolvedReason::ConflictingOwners { .. } => Self::ConflictingOwners,
            UnresolvedReason::DuplicateCollectionClaim { .. } => Self::DuplicateCollectionClaim,
            UnresolvedReason::ConflictingBaseRoles => Self::ConflictingBaseRoles,
            UnresolvedReason::AmbiguousContainer => Self::AmbiguousContainer,
            UnresolvedReason::NotUnderConfiguredRoot => Self::NotUnderConfiguredRoot,
        }
    }
}

/// One unresolved key, kept for the operator to inspect.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnresolvedKey {
    /// The container the key lies in.
    pub container: String,
    /// The key.
    pub key: String,
    /// The object's size in bytes.
    pub bytes: u64,
    /// Why ownership could not be established.
    pub reason: UnresolvedCode,
    /// The engine's reason with its detail, as text.
    pub detail: String,
}

/// The operator's line: the server's own data, and what the scan established
/// no tenant owns.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OperatorLine {
    /// Every object on the line.
    pub line: Line,
    /// The server's own data, by reason.
    pub owned: BTreeMap<OperatorCode, Line>,
    /// What no tenant owns, by reason. Counts toward the operator-share alert.
    pub unattributed: BTreeMap<UnattributedCode, Line>,
}

/// The keys whose ownership could not be established.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnresolvedLine {
    /// Every unresolved object.
    pub line: Line,
    /// By reason. The objects and bytes here are exact.
    pub by_reason: BTreeMap<UnresolvedCode, Line>,
    /// The first few unresolved keys of each reason, for inspection.
    pub keys: Vec<UnresolvedKey>,
}

/// Why billing must not proceed from a scan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Blocker {
    /// Keys whose ownership could not be established.
    UnresolvedKey {
        /// Why.
        reason: UnresolvedCode,
        /// How many objects.
        objects: u64,
        /// Their bytes.
        bytes: u64,
    },
    /// A root failed to list. Its objects are missing from the totals.
    RootFailed {
        /// The root's container.
        container: String,
        /// The root's prefix.
        key_prefix: String,
        /// The configuration entries that name the root.
        sources: Vec<String>,
        /// What the listing reported.
        error: ListError,
    },
    /// The catalog read failed.
    CatalogReadFailed {
        /// What the read reported.
        error: String,
    },
    /// The catalog records a collection at a location that no root listed in
    /// this scan covers. The scan did not list it, so its bytes are in no
    /// total.
    UncoveredLocation {
        /// The location as the row records it.
        location: String,
        /// The ids of the collections recorded there.
        collections: Vec<String>,
    },
    /// No root was listed, so the scan vouches for nothing.
    NothingListed,
    /// A root the scan was asked for and cannot list: a local path relative
    /// to the working directory or a `file://` URL the server's storage would
    /// not agree on, when local roots are included, or a value of any other
    /// kind no object store opens, whatever the options. Its bytes would be
    /// in no total of a billable scan.
    UnlistableRoot {
        /// Where the value came from.
        source: String,
        /// The root as configured.
        url: String,
        /// Why the scan cannot list it.
        reason: String,
    },
}

/// A storage location the catalog records for a collection that no root
/// listed in the scan covers.
///
/// A collection may be given a location of its creator's choosing when it is
/// created (`CollectionService::create_collection_inner` takes
/// `storage_config.storage_path`), and nothing confines that choice to the
/// configured roots. The bytes under such a location are in no total, and no
/// reader of the result can tell that from a tenant that simply has none.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct UncoveredLocation {
    /// The location as the row records it.
    pub location: String,
    /// The bucket or container, as the listing names it. `None` when the
    /// location names no directory a listing can address: a path relative to
    /// the working directory.
    pub container: Option<String>,
    /// The prefix inside the container, empty for the container root. `None`
    /// with `container`.
    pub key_prefix: Option<String>,
    /// The ids of the collections recorded there, each once.
    pub collections: Vec<String>,
}

/// The outcome of the catalog read a scan was given, as plain data.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum CatalogState {
    /// The read succeeded. It does not claim the rows are complete.
    Succeeded,
    /// The read failed.
    Failed {
        /// What the read reported.
        error: String,
    },
}

/// What the scan was told about the catalog.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogReport {
    /// Whether the read succeeded, and what a failed read reported. Flattened
    /// into this report: `{"state": "failed", "error": "…", "rows": 0}`.
    #[serde(flatten)]
    pub state: CatalogState,
    /// How many collection rows the scan was given.
    pub rows: usize,
}

/// How one listed root fared.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum RootState {
    /// Every page was listed.
    Listed,
    /// A request failed. The objects received before it are still totalled
    /// and counted below.
    Failed {
        /// What the listing reported.
        error: ListError,
    },
}

/// A directory the scan listed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScannedRoot {
    /// The bucket or container, as the listing names it.
    pub container: String,
    /// The directory's prefix inside it; empty for the container root.
    pub key_prefix: String,
    /// Every configuration entry that names the directory.
    pub sources: Vec<String>,
    /// The roles those entries give it, sorted.
    pub roles: Vec<ListingRootRole>,
    /// The listing requests the scan made for this directory.
    pub requests: u64,
    /// Every object the listing returned, including those under a root
    /// nested inside this one.
    pub objects: u64,
    /// Their bytes.
    pub bytes: u64,
    /// Whether the listing completed. Flattened into the root:
    /// `{"state": "listed", …}` or `{"state": "failed", "error": "…", …}`.
    #[serde(flatten)]
    pub state: RootState,
}

/// Why a configured root was not listed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkipReason {
    /// A `file://` root: the operator's disk, not object storage. Listed
    /// only when [`ScanOptions::include_file_roots`] is set.
    FileRoot,
    /// A local path with no `scheme://`. Listed only when local roots are asked
    /// for, and only when it is absolute ([`ScanOptions::include_file_roots`]).
    LocalPath,
    /// A URL that names no directory a listing can address, or one no object
    /// store opens (`SkippedRoot::detail`).
    NotALocation,
}

/// A configured root the scan did not list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkippedRoot {
    /// Where the value came from.
    pub source: String,
    /// The root as configured.
    pub url: String,
    /// The role the configuration gives it.
    pub role: ListingRootRole,
    /// Why it was not listed.
    pub reason: SkipReason,
    /// What its reader refused about it, when something did.
    pub detail: Option<String>,
}

/// What a scan was asked to list.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScanOptions {
    /// List local roots too: `file://` URLs and absolute local paths. Off: the
    /// bill is for object storage, and a local directory is the operator's
    /// disk. Tests and local-disk deployments turn it on.
    pub include_file_roots: bool,
    /// The most listing requests the scan makes for one directory before it
    /// fails that root. `None` is [`DEFAULT_MAX_PAGES_PER_DIRECTORY`]. A lister
    /// that keeps issuing continuations never has the scan loop.
    pub max_pages_per_directory: Option<u64>,
}

/// The most listing requests a scan makes for one directory unless asked
/// otherwise. A page holds at least one object, so this admits a million
/// objects under one prefix, and a billion where a page holds a thousand (S3
/// returns 1,000).
pub const DEFAULT_MAX_PAGES_PER_DIRECTORY: u64 = 1_000_000;

/// The catalog rows a scan is given, and the outcome of the read that
/// produced them.
///
/// The caller passes each collection row once, as the catalog holds it. On a
/// failed read it passes the failure; whatever rows it also passes are then
/// not consulted for a key the catalog settles.
#[derive(Debug, Clone)]
pub struct CatalogInput<'a> {
    /// The collection rows.
    pub rows: &'a [Collection],
    /// Whether the read that produced them succeeded.
    pub read: CatalogRead,
}

/// The result of one scan: the totals, and what a bill needs to trust them.
///
/// Every object the scan listed is totalled exactly once, under the tenant
/// the attribution engine names, on the operator's line, or as unresolved.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageScanResult {
    /// When the scan started.
    pub started_at: DateTime<Utc>,
    /// When the scan finished.
    pub finished_at: DateTime<Utc>,
    /// `true` exactly when `blockers` is empty.
    pub billable: bool,
    /// Why the scan must not be billed from.
    pub blockers: Vec<Blocker>,
    /// What the scan was asked to list.
    pub options: ScanOptions,
    /// What the scan was told about the catalog.
    pub catalog: CatalogReport,
    /// The directories the scan listed, by container then prefix.
    pub roots: Vec<ScannedRoot>,
    /// The configured roots it did not list, and why.
    pub skipped: Vec<SkippedRoot>,
    /// Locations the catalog records for collections that no root listed in
    /// this scan covers. Each is a blocker.
    pub uncovered_locations: Vec<UncoveredLocation>,
    /// The listing requests the scan made through the lister, over every
    /// root and every page. With [`ObjectStoreLister`] each is at least one
    /// provider request.
    pub requests: u64,
    /// Every distinct object the scan listed.
    pub total: Line,
    /// The objects a root returned that another root had already returned.
    /// The sum of the roots' objects minus these is `total`.
    pub duplicates: Line,
    /// Each tenant's objects and bytes.
    pub tenants: BTreeMap<String, Line>,
    /// The operator's line.
    pub operator: OperatorLine,
    /// The keys whose ownership could not be established.
    pub unresolved: UnresolvedLine,
}

// ─── The scan ──────────────────────────────────────────────────────────────

/// The running totals of one scan.
#[derive(Default)]
struct Totals {
    seen: HashSet<(String, String)>,
    /// The local files listed, by identity and size, each with every key it
    /// was listed under: a local file is totalled once all of them are read
    /// ([`Totals::finish`]).
    files: BTreeMap<(LocalFile, u64), Vec<(String, String)>>,
    total: Line,
    duplicates: Line,
    tenants: BTreeMap<String, Line>,
    operator: OperatorLine,
    unresolved: UnresolvedLine,
    sampled: HashMap<UnresolvedCode, usize>,
}

/// The line an attribution puts bytes on: what two copies of one file must
/// agree on.
#[derive(Debug, PartialEq, Eq)]
enum Reading {
    Tenant(String),
    Operator(OperatorCode),
    Unattributed(UnattributedCode),
    Unresolved(UnresolvedCode),
}

impl Reading {
    fn of(attribution: &Attribution) -> Self {
        match attribution {
            Attribution::Tenant { tenant, .. } => Self::Tenant(tenant.clone()),
            Attribution::Operator { reason } => Self::Operator(OperatorCode::of(reason)),
            Attribution::Unattributed { reason } => {
                Self::Unattributed(UnattributedCode::of(reason))
            }
            Attribution::Unresolved { reason } => Self::Unresolved(UnresolvedCode::of(reason)),
        }
    }
}

impl Totals {
    /// Take one listed object: once per physical key, and a local file once
    /// whatever its keys. An object in an object store is totalled here; a
    /// local file is held until every key it is listed under is known.
    fn add(&mut self, container: &str, object: &ListedObject, view: &CatalogView) {
        if !self
            .seen
            .insert((container.to_string(), object.key.clone()))
        {
            self.duplicates += Line::of(object.bytes);
            return;
        }
        if let Some(file) = object.file.filter(|file| file.inode != 0) {
            self.files
                .entry((file, object.bytes))
                .or_default()
                .push((container.to_string(), object.key.clone()));
            return;
        }
        let attribution = attribute(container, &object.key, view);
        self.count(container, &object.key, object.bytes, attribution);
    }

    /// Total the local files, each once, read under every key it was listed
    /// under. Copies the engine reads alike are one file, totalled once, and
    /// the others go on the duplicates line. Copies it reads two ways are an
    /// unresolved key, as a key two configured roles read differently is:
    /// which copy was listed first decides nothing.
    fn finish(&mut self, view: &CatalogView) {
        for ((_, bytes), mut copies) in std::mem::take(&mut self.files) {
            copies.sort();
            for _ in 1..copies.len() {
                self.duplicates += Line::of(bytes);
            }
            let readings: Vec<Attribution> = copies
                .iter()
                .map(|(container, key)| attribute(container, key, view))
                .collect();
            let (Some((container, key)), Some(first)) = (copies.first(), readings.first()) else {
                continue;
            };
            let first = Reading::of(first);
            if readings.iter().all(|reading| Reading::of(reading) == first) {
                if let Some(attribution) = readings.into_iter().next() {
                    self.count(container, key, bytes, attribution);
                }
            } else {
                let detail = copies
                    .iter()
                    .zip(&readings)
                    .map(|((container, key), reading)| format!("{container}/{key}: {reading:?}"))
                    .collect::<Vec<_>>()
                    .join("; ");
                self.total += Line::of(bytes);
                self.unresolve(
                    container,
                    key,
                    bytes,
                    UnresolvedCode::LinkedCopiesDisagree,
                    detail,
                );
            }
        }
    }

    /// Total one object on the line its attribution names.
    fn count(&mut self, container: &str, key: &str, bytes: u64, attribution: Attribution) {
        self.total += Line::of(bytes);
        match attribution {
            Attribution::Tenant { tenant, .. } => {
                *self.tenants.entry(tenant).or_default() += Line::of(bytes);
            }
            Attribution::Operator { reason } => {
                *self
                    .operator
                    .owned
                    .entry(OperatorCode::of(&reason))
                    .or_default() += Line::of(bytes);
                self.operator.line += Line::of(bytes);
            }
            Attribution::Unattributed { reason } => {
                *self
                    .operator
                    .unattributed
                    .entry(UnattributedCode::of(&reason))
                    .or_default() += Line::of(bytes);
                self.operator.line += Line::of(bytes);
            }
            Attribution::Unresolved { reason } => {
                self.unresolve(
                    container,
                    key,
                    bytes,
                    UnresolvedCode::of(&reason),
                    format!("{reason:?}"),
                );
            }
        }
    }

    /// Put one object's bytes on the unresolved line under `code`, and keep
    /// the key while fewer than [`MAX_UNSOLVED_KEYS_PER_REASON`] are kept for
    /// it.
    fn unresolve(
        &mut self,
        container: &str,
        key: &str,
        bytes: u64,
        code: UnresolvedCode,
        detail: String,
    ) {
        *self.unresolved.by_reason.entry(code).or_default() += Line::of(bytes);
        self.unresolved.line += Line::of(bytes);
        let sampled = self.sampled.entry(code).or_default();
        if *sampled < MAX_UNSOLVED_KEYS_PER_REASON {
            *sampled += 1;
            self.unresolved.keys.push(UnresolvedKey {
                container: container.to_string(),
                key: key.to_string(),
                bytes,
                reason: code,
                detail,
            });
        }
    }
}

/// The locations the catalog records for collections that no directory the
/// scan lists covers, by location, each with the collections recorded there.
///
/// A location is covered when some listed directory is the whole of its
/// container or a prefix of it at a segment boundary: then every key under
/// the location was listed. A location the rows cannot vouch for (the read
/// failed) is not looked for: the failed read is its own blocker.
///
/// On an object store, a location is always looked for. On a local disk it is
/// looked for only when the caller asked for local roots
/// (`file_roots_included`), for then its bytes are totalled like any other:
/// a local location no listing can address — a path relative to the working
/// directory, a `file://` URL the server's storage would not agree on — is
/// reported like one no listed directory covers, with no directory to its
/// name. Without the opt-in nothing on a local disk is totalled, and nothing
/// on one is looked for.
fn uncovered_locations(
    catalog: &CatalogInput<'_>,
    directories: &BTreeMap<(String, String), Directory>,
    file_roots_included: bool,
) -> Vec<UncoveredLocation> {
    let mut uncovered: BTreeMap<String, UncoveredLocation> = BTreeMap::new();
    if !matches!(catalog.read, CatalogRead::Succeeded) {
        return Vec::new();
    }
    for row in catalog.rows {
        let Some(assignment) = &row.storage_assignment else {
            continue;
        };
        if assignment.base_location.trim().is_empty() {
            continue;
        }
        let recorded = StorageRoot::new(
            "collection row",
            &assignment.base_location,
            BaseRole::CollectionStore,
        );
        let local = recorded.kind == RootKind::File
            || recorded.kind == RootKind::LocalPath
            || Url::parse(assignment.base_location.trim())
                .is_ok_and(|parsed| parsed.scheme() == "file");
        if local && !file_roots_included {
            continue;
        }
        let Some(base) = &recorded.base else {
            // A location no listing can address.
            let location = recorded.url.trim().to_string();
            let entry = uncovered
                .entry(location.clone())
                .or_insert_with(|| UncoveredLocation {
                    location,
                    container: None,
                    key_prefix: None,
                    collections: Vec::new(),
                });
            if !row.id.is_empty() && !entry.collections.contains(&row.id) {
                entry.collections.push(row.id.clone());
            }
            continue;
        };
        let covered = directories.keys().any(|(container, prefix)| {
            *container == base.container
                && (prefix.is_empty()
                    || base.key_prefix == *prefix
                    || base.key_prefix.starts_with(&format!("{prefix}/")))
        });
        if covered {
            continue;
        }
        let location = recorded.url.trim().to_string();
        let entry = uncovered
            .entry(location.clone())
            .or_insert_with(|| UncoveredLocation {
                location,
                container: Some(base.container.clone()),
                key_prefix: Some(base.key_prefix.clone()),
                collections: Vec::new(),
            });
        if !row.id.is_empty() && !entry.collections.contains(&row.id) {
            entry.collections.push(row.id.clone());
        }
    }
    uncovered.into_values().collect()
}

/// List one directory to its last page, totalling every object it returns.
///
/// No more than `max_pages` listing requests are made for the directory: a
/// lister whose continuations never end fails it at that limit. The counters
/// saturate: a total is never a wrapped number.
async fn list_directory(
    lister: &dyn Lister,
    directory: &Directory,
    report: &mut ScannedRoot,
    view: &CatalogView,
    totals: &mut Totals,
    max_pages: u64,
) -> Result<(), ListError> {
    let mut continuation: Option<PageToken> = None;
    let mut returned: HashSet<PageToken> = HashSet::new();
    loop {
        if report.requests >= max_pages {
            return Err(ListError::PageLimit {
                container: directory.container.clone(),
                key_prefix: directory.key_prefix.clone(),
                pages: max_pages,
            });
        }
        // A request that fails was still made.
        report.requests = report.requests.saturating_add(1);
        let page = match &continuation {
            None => {
                lister
                    .list(&directory.container, &directory.key_prefix)
                    .await?
            }
            Some(from) => {
                lister
                    .list_next(&directory.container, &directory.key_prefix, from)
                    .await?
            }
        };
        for object in &page.objects {
            report.objects = report.objects.saturating_add(1);
            report.bytes = report.bytes.saturating_add(object.bytes);
            totals.add(&directory.container, object, view);
        }
        match page.next {
            None => return Ok(()),
            Some(token) => {
                if !returned.insert(token.clone()) {
                    return Err(ListError::RepeatedContinuation { token: token.0 });
                }
                continuation = Some(token);
            }
        }
    }
}

/// List every root, total each object's bytes per tenant, and say whether the
/// result may be billed from.
///
/// See the module docs for the roots, the paging and the blockers. `now` is
/// read twice: at the start and at the finish.
pub async fn scan(
    roots: &StorageRoots,
    lister: &dyn Lister,
    catalog: CatalogInput<'_>,
    mut now: impl FnMut() -> DateTime<Utc> + Send,
    options: ScanOptions,
) -> StorageScanResult {
    let started_at = now();
    let catalog_report = CatalogReport {
        state: match &catalog.read {
            CatalogRead::Succeeded => CatalogState::Succeeded,
            CatalogRead::Failed { error } => CatalogState::Failed {
                error: error.clone(),
            },
        },
        rows: catalog.rows.len(),
    };
    let mut result = StorageScanResult {
        started_at,
        finished_at: started_at,
        billable: false,
        blockers: Vec::new(),
        options,
        catalog: catalog_report,
        roots: Vec::new(),
        skipped: Vec::new(),
        uncovered_locations: Vec::new(),
        requests: 0,
        total: Line::default(),
        duplicates: Line::default(),
        tenants: BTreeMap::new(),
        operator: OperatorLine::default(),
        unresolved: UnresolvedLine::default(),
    };

    // Every configured root is listed or skipped with its reason.
    let mut listed: Vec<&StorageRoot> = Vec::new();
    for root in &roots.roots {
        let reason = match root.kind {
            RootKind::ObjectStore => None,
            // A local path is a directory the scan can list only when it is
            // absolute (`StorageRoot::base`); a relative one is skipped, and
            // says so below.
            RootKind::File | RootKind::LocalPath
                if options.include_file_roots && root.base.is_some() =>
            {
                None
            }
            RootKind::File => Some(SkipReason::FileRoot),
            RootKind::LocalPath => Some(SkipReason::LocalPath),
            RootKind::NotALocation => Some(SkipReason::NotALocation),
        };
        match reason {
            Some(reason) => {
                result.skipped.push(SkippedRoot {
                    source: root.source.clone(),
                    url: root.url.clone(),
                    role: ListingRootRole::from(root.role),
                    reason,
                    detail: root.problem.clone(),
                });
                // Skipped is not always harmless: a root the scan was asked
                // for and cannot list keeps the scan from being billable.
                if let Some(why) = root.unlistable(options.include_file_roots) {
                    result.blockers.push(Blocker::UnlistableRoot {
                        source: root.source.clone(),
                        url: root.url.clone(),
                        reason: why,
                    });
                }
            }
            None => listed.push(root),
        }
    }

    // The view is built from every configured base, as the engine requires.
    // A directory several entries name under different roles is listed once
    // and read under every role: the engine answers one way per key, or
    // `ConflictingBaseRoles`, which is an unresolved key and a blocker.
    let bases: Vec<ConfiguredBase> = roots
        .roots
        .iter()
        .filter_map(|root| root.base.clone())
        .collect();
    let view = CatalogView::build(&bases, catalog.rows, catalog.read.clone());

    let mut totals = Totals::default();
    let directories = Directory::index(listed);
    let uncovered = uncovered_locations(&catalog, &directories, options.include_file_roots);
    for ((container, key_prefix), directory) in directories {
        let mut report = ScannedRoot {
            container: container.clone(),
            key_prefix: key_prefix.clone(),
            sources: directory.sources.clone(),
            roles: directory.roles.clone(),
            requests: 0,
            objects: 0,
            bytes: 0,
            state: RootState::Listed,
        };
        let max_pages = options
            .max_pages_per_directory
            .unwrap_or(DEFAULT_MAX_PAGES_PER_DIRECTORY);
        if let Err(error) = list_directory(
            lister,
            &directory,
            &mut report,
            &view,
            &mut totals,
            max_pages,
        )
        .await
        {
            report.state = RootState::Failed { error };
        }
        result.requests = result.requests.saturating_add(report.requests);
        result.roots.push(report);
    }
    totals.finish(&view);

    for root in &result.roots {
        if let RootState::Failed { error } = &root.state {
            result.blockers.push(Blocker::RootFailed {
                container: root.container.clone(),
                key_prefix: root.key_prefix.clone(),
                sources: root.sources.clone(),
                error: error.clone(),
            });
        }
    }
    if let CatalogRead::Failed { error } = &catalog.read {
        result.blockers.push(Blocker::CatalogReadFailed {
            error: error.clone(),
        });
    }
    for location in &uncovered {
        result.blockers.push(Blocker::UncoveredLocation {
            location: location.location.clone(),
            collections: location.collections.clone(),
        });
    }
    for (reason, line) in &totals.unresolved.by_reason {
        result.blockers.push(Blocker::UnresolvedKey {
            reason: *reason,
            objects: line.objects,
            bytes: line.bytes,
        });
    }
    if result.roots.is_empty() {
        result.blockers.push(Blocker::NothingListed);
    }

    result.total = totals.total;
    result.duplicates = totals.duplicates;
    result.tenants = totals.tenants;
    result.operator = totals.operator;
    result.unresolved = totals.unresolved;
    result.uncovered_locations = uncovered;
    result.billable = result.blockers.is_empty();
    result.finished_at = now();
    result
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::core::config::{
        DurableVolumeConfig, IoTraceSinkConfig, OltpConfig, QueueRuntimeConfig, StorageLocation,
    };
    use crate::core::stable_id::CollectionIdentity;
    use crate::graph::cold_payload_store::ColdGraphRecordStore as Cold;
    use crate::graph::scoped_graph_id;
    use crate::index::axis::eventlog::event_log::{
        event_log_events_dir, event_log_queue_url, event_log_state_path,
    };
    use crate::index::axis::management::manager::AxisManager;
    use crate::metrics::metering_writer::ksu_snapshot_object_url;
    use crate::observability::storage::observability_wal_dir;
    use crate::services::dml::{DEFAULT_TENANT_PLACEHOLDER, resolve_materialize_prefix};
    use crate::services::graph_collection::GraphCollectionService;
    use crate::services::mlflow_artifact_s3::artifact_tenant_prefix;
    use crate::services::record_store::{object_store_write_base_path, spill_partition_key};
    use crate::services::spill_placement::OWNER_MARKER;
    use crate::storage::document::service::document_wal_dir;
    use crate::storage::object_attribution::TenantEvidence;
    use crate::storage::persistence::filesystem::FilesystemFactory;
    use crate::storage::persistence::write_ahead_log::config::DurabilityMode as WalDurabilityMode;
    use crate::storage::persistence::write_ahead_log::disk_manager::WriteAheadLogDiskManager;
    use crate::storage::persistence::write_ahead_log::manifest::{
        global_manifest_log_url, manifest_segment_url,
    };
    use crate::storage::persistence::write_ahead_log::wal_operations::wal_segment_name;
    use crate::storage::tenant::TenantContext;
    use crate::storage::trait_components::path_resolver::{
        DrPathBuilder, collection_data_path_typed, collection_index_path_typed,
        collection_wal_path_typed,
    };
    use proximadb_catalog::{CatalogTableSchema, StoragePoolClass};
    use proximadb_graph::record::GraphNodeKey;
    use proximadb_orion_engine::persistence::{graph_data_dir, graph_snapshots_dir};
    use proximadb_proto::proximadb_v1::{CollectionConfig, StorageAssignment};
    use proximadb_runtime_common::file_lock::{AccessMode, FileLockManager};
    use proximadb_storage_common::storage_path::StoragePath;

    const BUCKET: &str = "s3://b";

    // ─── Helpers ──────────────────────────────────────────────────────────

    fn root(source: &str, url: &str, role: BaseRole) -> StorageRoot {
        StorageRoot::new(source, url, role)
    }

    fn roots(list: Vec<StorageRoot>) -> StorageRoots {
        StorageRoots { roots: list }
    }

    fn succeeded(rows: &[Collection]) -> CatalogInput<'_> {
        CatalogInput {
            rows,
            read: CatalogRead::Succeeded,
        }
    }

    fn named(t: &str) -> Attribution {
        Attribution::Tenant {
            tenant: t.to_string(),
            evidence: TenantEvidence::NamedInKey,
        }
    }
    fn operator(r: OperatorReason) -> Attribution {
        Attribution::Operator { reason: r }
    }
    fn unattributed(r: UnattributedReason) -> Attribution {
        Attribution::Unattributed { reason: r }
    }
    fn claimed(t: &str, id: &str) -> Attribution {
        Attribution::Tenant {
            tenant: t.to_string(),
            evidence: TenantEvidence::ClaimedByCatalog {
                collection_id: id.to_string(),
            },
        }
    }

    /// A catalog row as the collection manager's create records it.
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

    /// An in-memory store: the exact objects it holds, in pages of
    /// `page_size`, with roots it fails on a given page.
    struct MemoryLister {
        objects: BTreeMap<(String, String), u64>,
        page_size: usize,
        failures: HashMap<(String, String), (usize, String)>,
        pages_served: Mutex<HashMap<(String, String), usize>>,
        calls: AtomicU64,
    }

    impl MemoryLister {
        fn new() -> Self {
            Self {
                objects: BTreeMap::new(),
                page_size: usize::MAX,
                failures: HashMap::new(),
                pages_served: Mutex::new(HashMap::new()),
                calls: AtomicU64::new(0),
            }
        }
        fn with_page_size(page_size: usize) -> Self {
            Self {
                page_size,
                ..Self::new()
            }
        }
        fn put(&mut self, key: &str, bytes: u64) {
            self.objects
                .insert((BUCKET.to_string(), key.to_string()), bytes);
        }
        fn fail(&mut self, prefix: &str, page: usize, message: &str) {
            self.failures.insert(
                (BUCKET.to_string(), prefix.to_string()),
                (page, message.to_string()),
            );
        }
        fn calls(&self) -> u64 {
            self.calls.load(Ordering::Relaxed)
        }

        fn serve(
            &self,
            container: &str,
            prefix: &str,
            after: Option<&str>,
        ) -> Result<ListedPage, ListError> {
            let key = (
                normalize_container(container),
                prefix.trim_matches('/').to_string(),
            );
            let page_index = {
                let mut served = self.pages_served.lock().expect("pages served");
                let index = *served.get(&key).unwrap_or(&0);
                *served.entry(key.clone()).or_insert(0) = index + 1;
                index
            };
            if let Some((page, message)) = self.failures.get(&key)
                && *page == page_index
            {
                return Err(ListError::Store {
                    message: message.clone(),
                });
            }
            let under = |entry_key: &String| {
                key.1.is_empty()
                    || entry_key == &key.1
                    || entry_key.starts_with(&format!("{}/", key.1))
            };
            let mut keys: Vec<&String> = self
                .objects
                .keys()
                .filter(|(entry_container, entry_key)| {
                    entry_container == &key.0 && under(entry_key)
                })
                .map(|(_, entry_key)| entry_key)
                .filter(|entry_key| after.is_none_or(|after| entry_key.as_str() > after))
                .collect();
            keys.sort();
            let more = keys.len() > self.page_size;
            keys.truncate(self.page_size);
            let next = if more {
                keys.last().map(|last| PageToken((*last).clone()))
            } else {
                None
            };
            Ok(ListedPage {
                objects: keys
                    .into_iter()
                    .map(|entry_key| ListedObject {
                        key: entry_key.clone(),
                        bytes: self.objects[&(key.0.clone(), entry_key.clone())],
                        file: None,
                    })
                    .collect(),
                next,
            })
        }
    }

    #[async_trait]
    impl Lister for MemoryLister {
        async fn list(&self, container: &str, prefix: &str) -> Result<ListedPage, ListError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.serve(container, prefix, None)
        }
        async fn list_next(
            &self,
            container: &str,
            prefix: &str,
            from: &PageToken,
        ) -> Result<ListedPage, ListError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.serve(container, prefix, Some(&from.0))
        }
    }

    /// A lister that always answers with one object and the same
    /// continuation: a root it would list forever.
    struct CircleLister {
        calls: AtomicU64,
    }

    #[async_trait]
    impl Lister for CircleLister {
        async fn list(&self, _container: &str, _prefix: &str) -> Result<ListedPage, ListError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(ListedPage {
                objects: vec![ListedObject {
                    key: "d1/77/again.pax".to_string(),
                    bytes: 3,
                    file: None,
                }],
                next: Some(PageToken("again".to_string())),
            })
        }
        async fn list_next(
            &self,
            _container: &str,
            _prefix: &str,
            _from: &PageToken,
        ) -> Result<ListedPage, ListError> {
            self.list(_container, _prefix).await
        }
    }

    fn tick_clock() -> impl FnMut() -> DateTime<Utc> + Send {
        let ticks = AtomicU64::new(0);
        move || {
            DateTime::<Utc>::UNIX_EPOCH
                + std::time::Duration::from_secs(ticks.fetch_add(1, Ordering::Relaxed))
        }
    }

    /// The typed root of `identity`, from the builder that emits it.
    fn typed_root(identity: CollectionIdentity) -> String {
        DrPathBuilder::build_from_identity(identity, StoragePoolClass::default())
            .typed_root_prefix()
            .expect("a typed root")
    }

    /// (what the object is, its bucket-relative key, what the engine must
    /// say of it), with the attribution each row's own builder settles.
    type Item<'a> = (&'a str, String, Attribution);

    /// The engine's realistic inventory, on an object-store bucket: every
    /// key from the builder its production writer calls, and the owner the
    /// engine's own test `a_realistic_inventory_is_billable_and_bills_only_owners`
    /// holds it to. The coordination locks are left out: they are local
    /// files, read only in a `file://` container, and are listed by the
    /// object-store lister's test below.
    async fn realistic_inventory() -> (Vec<StorageRoot>, Vec<Collection>, Vec<Item<'static>>) {
        let store = format!("{BUCKET}/d1");
        let metadata = format!("{BUCKET}/meta");
        let warehouse = format!("{BUCKET}/warehouse");
        let wal = format!("{BUCKET}/wal");
        let index_root = format!("{BUCKET}/axis_indexes");
        let spill = format!("{BUCKET}/spill");
        let queue = format!("{BUCKET}/queue");
        let mlflow = format!("{BUCKET}/mlflow");
        let bases = vec![
            root("bucket", BUCKET, BaseRole::Other),
            root("store", &store, BaseRole::CollectionStore),
            root("metadata", &metadata, BaseRole::Other),
            root("warehouse", &warehouse, BaseRole::Other),
            root("wal", &wal, BaseRole::CollectionWal),
            root("index root", &index_root, BaseRole::IndexPersistence),
            root("spill", &spill, BaseRole::RelationalSpill),
            root("queue", &queue, BaseRole::Queue),
            root("mlflow", &mlflow, BaseRole::Other),
        ];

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
            row("103", "notes", None, &store, Some((3, 1, 103))),
            row("105", "plain", None, &store, None),
        ];

        let fkey = |full: &str| {
            full.strip_prefix(&format!("{BUCKET}/"))
                .expect("a bucket url")
                .to_string()
        };
        let claimed_101 = claimed("acme", "101");
        let wal_disk = WriteAheadLogDiskManager::new(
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
        let materialize = |t: &str, segment: &str| {
            resolve_materialize_prefix(t, "ns_default", None, StoragePoolClass::default(), segment)
                .expect("a materialize prefix")
        };
        let inventory: Vec<Item<'static>> = vec![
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
            // Created without a tenant: claimed, no owner.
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
            // MATERIALIZE, by name and by object id.
            (
                "MATERIALIZE, no tenant",
                fkey(&format!(
                    "{warehouse}/{}/data/p.parquet",
                    materialize(DEFAULT_TENANT_PLACEHOLDER, "orders")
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
                    materialize(DEFAULT_TENANT_PLACEHOLDER, "4242")
                )),
                unattributed(UnattributedReason::NoTenantResolved),
            ),
            // Documents created through the document surface: the shared WAL.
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
                    graph_data_dir(&store, &scoped_graph_id("acme", "kg").expect("a scoped id")),
                    wal_segment_name(0)
                )),
                named("acme"),
            ),
            (
                "graph engine snapshot of a tenant",
                fkey(&format!(
                    "{}/snapshot-1.bin",
                    graph_snapshots_dir(
                        &store,
                        &scoped_graph_id("acme", "kg").expect("a scoped id")
                    )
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
            // The WAL root (`{root}/{id}/wal/…`): by id.
            (
                "WAL manifest of a tenant's collection",
                fkey(&wal_disk.manifest_url("101")),
                claimed_101.clone(),
            ),
            (
                "WAL segment of a tenant's collection",
                fkey(&format!(
                    "{}{}",
                    wal_disk.collection_wal_url("101"),
                    wal_segment_name(0)
                )),
                claimed_101.clone(),
            ),
            (
                "WAL of a dropped collection",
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
                    artifact_tenant_prefix("acme").expect("an artifact prefix")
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
                    DrPathBuilder::system_catalog_tenant_shard_manifests_subprefix("acme")
                        .expect("a shard prefix")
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
                fkey(&ksu_snapshot_object_url(&store, None, "acme", 1).expect("a snapshot url")),
                named("acme"),
            ),
            // An index under the catalog's own layout, string-resolved and typed.
            (
                "catalog-path index, string-resolved",
                fkey(&format!(
                    "{store}/{}ivf.bin",
                    DrPathBuilder::build_from_parts(
                        "acme",
                        "ns_1",
                        "orders",
                        StoragePoolClass::default()
                    )
                    .expect("a collection path")
                    .resolve_index_location("vec", None)
                )),
                named("acme"),
            ),
            (
                "catalog-path index, typed",
                fkey(&format!(
                    "{store}/{}ivf.bin",
                    DrPathBuilder::build_from_identity(globex_id, StoragePoolClass::default())
                        .resolve_index_location("vec", None)
                )),
                unattributed(UnattributedReason::CollectionLocationMismatch {
                    collection_id: globex_root.clone(),
                }),
            ),
        ];
        // Index persistence, through the manager's own key builder: a live
        // id, an external collection's name, and a dropped id. None is
        // ever billed to a tenant.
        let mut inventory = inventory;
        for keyed_by in ["101", "ext_docs", "104"] {
            inventory.push((
                "index persistence file",
                fkey(&AxisManager::index_persist_key(&index_root, keyed_by)),
                unattributed(UnattributedReason::IndexPersistKeyAmbiguous),
            ));
        }
        (bases, rows, inventory)
    }

    fn cold_oid(tenant: &str, graph: &str) -> String {
        GraphNodeKey::new(scoped_graph_id(tenant, graph).expect("a scoped id"), "n1")
            .canonical_oid()
    }

    /// What the scan must total for the inventory, computed from the labels
    /// alone, never through the engine.
    struct Expected {
        /// Each tenant's line on a read that succeeded.
        tenants: BTreeMap<String, Line>,
        /// The keys that name their tenant in the key: all a failed read
        /// leaves on a tenant's line.
        named_tenants: BTreeMap<String, Line>,
        /// The operator's line on a read that succeeded.
        operator: Line,
        /// The operator's line on a failed read: the server's own data and
        /// the unattributed keys the catalog was not needed for.
        operator_on_failed_read: Line,
        /// The keys only the catalog settles: unresolved on a failed read.
        catalog_settled: Line,
    }

    fn expected_of(inventory: &[(String, u64, &Attribution)]) -> Expected {
        let mut expected = Expected {
            tenants: BTreeMap::new(),
            named_tenants: BTreeMap::new(),
            operator: Line::default(),
            operator_on_failed_read: Line::default(),
            catalog_settled: Line::default(),
        };
        for (_, bytes, label) in inventory {
            let line = Line::of(*bytes);
            let catalog_settled = matches!(
                label,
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
            match label {
                Attribution::Tenant { tenant, evidence } => {
                    *expected.tenants.entry(tenant.clone()).or_default() += line;
                    if matches!(evidence, TenantEvidence::NamedInKey) {
                        *expected.named_tenants.entry(tenant.clone()).or_default() += line;
                    }
                }
                Attribution::Operator { .. } | Attribution::Unattributed { .. } => {
                    expected.operator += line;
                    if !catalog_settled {
                        expected.operator_on_failed_read += line;
                    }
                }
                Attribution::Unresolved { .. } => {}
            }
            if catalog_settled {
                expected.catalog_settled += line;
            }
        }
        expected
    }

    /// Put the inventory in the store under distinct sizes, and pair every
    /// key with its size and label.
    fn load<'a>(
        lister: &mut MemoryLister,
        inventory: &'a [Item<'static>],
    ) -> Vec<(String, u64, &'a Attribution)> {
        inventory
            .iter()
            .enumerate()
            .map(|(index, (_, key, label))| {
                let bytes = 64 * (index as u64 + 1);
                lister.put(key, bytes);
                (key.clone(), bytes, label)
            })
            .collect()
    }

    /// The line of the inventory's keys that carry one label.
    fn line_of(listed: &[(String, u64, &Attribution)], label: &Attribution) -> Line {
        listed
            .iter()
            .filter(|(_, _, each)| *each == label)
            .map(|(_, bytes, _)| Line::of(*bytes))
            .sum()
    }

    // ─── The totals ───────────────────────────────────────────────────────

    /// The totals are exact on a realistic inventory: each tenant is billed
    /// the sum of its own objects' bytes, the operator's line is everything
    /// else, nothing is counted twice although every key arrives under the
    /// bucket root and again under its own root, and the scan is billable.
    ///
    /// Fails without correct attribution or totalling at
    /// `assert_eq!(scan.tenants, expected.tenants)` and the operator and
    /// total assertions beside it; fails without deduplication at
    /// `assert_eq!(scan.total, Line { objects: listed.len() as u64, … })` and at
    /// `scan.duplicates`, which must account for every second arrival.
    #[tokio::test]
    async fn totals_are_exact_on_a_realistic_inventory() {
        let (bases, rows, inventory) = realistic_inventory().await;
        assert_eq!(inventory.len(), 41, "the inventory grew or shrank");
        let mut lister = MemoryLister::new();
        let listed = load(&mut lister, &inventory);
        let expected = expected_of(&listed);

        let scan = scan(
            &roots(bases),
            &lister,
            succeeded(&rows),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;

        assert_eq!(
            scan.tenants, expected.tenants,
            "each tenant pays its own objects"
        );
        assert_eq!(
            scan.operator.line, expected.operator,
            "the operator pays the rest"
        );
        assert_eq!(scan.unresolved, UnresolvedLine::default());
        assert_eq!(
            scan.total,
            Line {
                objects: listed.len() as u64,
                bytes: listed.iter().map(|(_, bytes, _)| *bytes).sum(),
            }
        );
        // Every object is on exactly one line.
        let lines: Line = scan.tenants.values().copied().sum::<Line>()
            + scan.operator.line
            + scan.unresolved.line;
        assert_eq!(lines, scan.total, "nothing is counted twice or lost");
        // The identity a reader can check: what the roots returned is what
        // was totalled plus the repeats.
        let returned: Line = scan
            .roots
            .iter()
            .map(|root| Line {
                objects: root.objects,
                bytes: root.bytes,
            })
            .sum();
        assert_eq!(returned, scan.total + scan.duplicates);
        assert_eq!(
            scan.duplicates.objects,
            listed.len() as u64,
            "every key arrives twice"
        );
        assert!(scan.billable, "{:?}", scan.blockers);
        assert_eq!(scan.blockers, Vec::new());
        assert!(scan.started_at < scan.finished_at);
        // Two tenants are billed, and only they.
        assert_eq!(
            scan.tenants.keys().cloned().collect::<Vec<_>>(),
            vec!["acme".to_string(), "globex".to_string()]
        );
        assert_eq!(scan.tenants["acme"].objects, 18);
        assert_eq!(scan.tenants["globex"].objects, 1);
        // The per-reason splits sum to their line.
        let owned_line: Line = scan.operator.owned.values().copied().sum();
        let unattributed_line: Line = scan.operator.unattributed.values().copied().sum();
        assert_eq!(owned_line + unattributed_line, scan.operator.line);
        // Three index-persistence files, one of them a live collection's:
        // never billed to a tenant, on the operator's line by reason.
        assert_eq!(
            scan.operator
                .unattributed
                .get(&UnattributedCode::IndexPersistKeyAmbiguous),
            Some(&line_of(
                &listed,
                &unattributed(UnattributedReason::IndexPersistKeyAmbiguous)
            ))
        );
        assert_eq!(
            scan.operator.unattributed[&UnattributedCode::IndexPersistKeyAmbiguous].objects,
            3
        );
        assert_eq!(
            scan.operator.owned.get(&OperatorCode::GlobalManifest),
            Some(&line_of(&listed, &operator(OperatorReason::GlobalManifest)))
        );
        assert_eq!(
            scan.operator.owned[&OperatorCode::GlobalManifest].objects,
            2
        );
        // Nine directories, each with its own count and one request.
        assert_eq!(scan.roots.len(), 9);
        assert_eq!(scan.requests, 9);
        assert!(
            scan.roots
                .iter()
                .all(|root| root.requests == 1 && root.state == RootState::Listed)
        );
        assert_eq!(
            scan.catalog,
            CatalogReport {
                state: CatalogState::Succeeded,
                rows: 4
            }
        );
    }

    /// An object under a root nested inside another root is counted once.
    ///
    /// Fails without deduplication at `assert_eq!(scan.tenants.get("acme"), …)`:
    /// the object would be billed twice.
    #[tokio::test]
    async fn an_object_under_a_nested_root_is_counted_once() {
        let bases = roots(vec![
            root("bucket", BUCKET, BaseRole::Other),
            root("store", "s3://b/d1", BaseRole::CollectionStore),
        ]);
        let mut lister = MemoryLister::new();
        lister.put("d1/data/acme/t/x.pax", 10);
        lister.put("d1/data/globex/t/y.pax", 7);
        let scan = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert_eq!(
            scan.tenants.get("acme"),
            Some(&Line {
                objects: 1,
                bytes: 10
            })
        );
        assert_eq!(scan.total.objects, 2);
        // Both roots returned both objects: two arrivals are repeats.
        assert_eq!(scan.duplicates.objects, 2);
        assert_eq!(scan.roots.len(), 2);
        assert_eq!(scan.roots[0].key_prefix, "");
        assert_eq!(scan.roots[1].key_prefix, "d1");
        assert!(scan.billable, "{:?}", scan.blockers);
    }

    /// An unresolved key makes the scan unbillable and is reported with its
    /// reason and its bytes.
    ///
    /// Fails without the blocker at `assert_eq!(scan.blockers, …)` and
    /// `assert!(!scan.billable)`; without the report at
    /// `assert_eq!(scan.unresolved.by_reason, …)` and the key it names.
    #[tokio::test]
    async fn an_unresolved_key_makes_the_scan_unbillable() {
        let bases = roots(vec![root("store", "s3://b/d1", BaseRole::CollectionStore)]);
        // Two different rows on one id: a corrupt catalog.
        let rows = vec![
            row("77", "orders", Some("acme"), "s3://b/d1", None),
            row("77", "orders-2", Some("globex"), "s3://b/d1", None),
        ];
        let mut lister = MemoryLister::new();
        lister.put("d1/77/seg-1.pax", 500);
        lister.put("d1/data/acme/t/x.pax", 9);
        let scan = scan(
            &bases,
            &lister,
            succeeded(&rows),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert!(!scan.billable);
        assert_eq!(
            scan.blockers,
            vec![Blocker::UnresolvedKey {
                reason: UnresolvedCode::DuplicateCollectionClaim,
                objects: 1,
                bytes: 500,
            }]
        );
        assert_eq!(
            scan.unresolved.by_reason,
            BTreeMap::from([(
                UnresolvedCode::DuplicateCollectionClaim,
                Line {
                    objects: 1,
                    bytes: 500
                }
            )])
        );
        assert_eq!(scan.unresolved.keys.len(), 1);
        assert_eq!(scan.unresolved.keys[0].key, "d1/77/seg-1.pax");
        assert_eq!(scan.unresolved.keys[0].bytes, 500);
        assert_eq!(scan.unresolved.keys[0].container, BUCKET);
        assert_eq!(
            scan.unresolved.keys[0].reason,
            UnresolvedCode::DuplicateCollectionClaim
        );
        // The key is on nobody's line.
        assert_eq!(
            scan.tenants.get("acme"),
            Some(&Line {
                objects: 1,
                bytes: 9
            })
        );
        assert!(scan.tenants.get("globex").is_none());
        assert_eq!(scan.total.objects, 2);
    }

    /// A root that fails to list does not abort the other roots, and makes
    /// the scan unbillable with that root named.
    ///
    /// Fails without the blocker at `assert_eq!(scan.blockers, …)`, which
    /// names the queue root and the store's message; without the isolation
    /// at `assert_eq!(scan.tenants["acme"], …)`, the other root's total.
    #[tokio::test]
    async fn a_root_that_fails_to_list_does_not_abort_the_others() {
        let bases = roots(vec![
            root("store", "s3://b/d1", BaseRole::CollectionStore),
            root("queue", "s3://b/queue", BaseRole::Queue),
            root("spill", "s3://b/spill", BaseRole::RelationalSpill),
        ]);
        let mut lister = MemoryLister::new();
        lister.put("d1/data/acme/t/x.pax", 10);
        lister.put("queue/events/0/0000000000.qseg", 4);
        lister.put("spill/acme/orders/spill-0000000000000001.parquet", 6);
        lister.fail("queue", 0, "AccessDenied");
        let scan = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert!(!scan.billable);
        assert_eq!(
            scan.blockers,
            vec![Blocker::RootFailed {
                container: BUCKET.to_string(),
                key_prefix: "queue".to_string(),
                sources: vec!["queue".to_string()],
                error: ListError::Store {
                    message: "AccessDenied".to_string()
                },
            }]
        );
        // The other roots are still totalled.
        assert_eq!(
            scan.tenants["acme"],
            Line {
                objects: 2,
                bytes: 16
            }
        );
        assert_eq!(
            scan.total,
            Line {
                objects: 2,
                bytes: 16
            }
        );
        assert_eq!(scan.roots.len(), 3);
        assert_eq!(
            scan.roots[1].state,
            RootState::Failed {
                error: ListError::Store {
                    message: "AccessDenied".to_string()
                }
            }
        );
        assert_eq!(scan.roots[1].key_prefix, "queue");
        assert_eq!(scan.roots[1].requests, 1);
        assert_eq!(scan.roots[0].state, RootState::Listed);
        assert_eq!(scan.roots[2].state, RootState::Listed);
        assert_eq!(scan.requests, 3, "the failed request was still made");
    }

    /// A root that fails after its first page keeps what it listed, and
    /// still blocks billing.
    ///
    /// Fails without the mid-listing failure path at
    /// `assert_eq!(scan.roots[0].requests, 2)` and at the blocker.
    #[tokio::test]
    async fn a_root_that_fails_midway_keeps_what_it_listed() {
        let bases = roots(vec![root("store", "s3://b/d1", BaseRole::CollectionStore)]);
        let mut lister = MemoryLister::with_page_size(1);
        lister.put("d1/data/acme/t/a.pax", 1);
        lister.put("d1/data/acme/t/b.pax", 2);
        lister.put("d1/data/acme/t/c.pax", 3);
        lister.fail("d1", 1, "throttled");
        let scan = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert!(!scan.billable);
        assert_eq!(
            scan.blockers,
            vec![Blocker::RootFailed {
                container: BUCKET.to_string(),
                key_prefix: "d1".to_string(),
                sources: vec!["store".to_string()],
                error: ListError::Store {
                    message: "throttled".to_string()
                },
            }]
        );
        assert_eq!(scan.roots[0].requests, 2);
        assert_eq!(scan.roots[0].objects, 1);
        assert_eq!(
            scan.tenants["acme"],
            Line {
                objects: 1,
                bytes: 1
            }
        );
        assert_eq!(
            scan.total,
            Line {
                objects: 1,
                bytes: 1
            }
        );
    }

    /// A failed catalog read makes the scan unbillable: exactly the keys only
    /// the catalog settles are unresolved, and tenant-named keys keep their
    /// outcome.
    ///
    /// Fails without the blocker at
    /// `assert!(scan.blockers.contains(&Blocker::CatalogReadFailed { … }))`;
    /// without the split at `assert_eq!(scan.unresolved.line, …)` (the
    /// catalog-settled count) and `assert_eq!(scan.tenants, …)` (the
    /// tenant-named keys, unchanged).
    #[tokio::test]
    async fn a_failed_catalog_read_leaves_exactly_the_catalog_settled_keys_unresolved() {
        let (bases, _rows, inventory) = realistic_inventory().await;
        let mut lister = MemoryLister::new();
        let listed = load(&mut lister, &inventory);
        let expected = expected_of(&listed);
        let failed = CatalogInput {
            rows: &[],
            read: CatalogRead::Failed {
                error: "catalog: connection refused".to_string(),
            },
        };
        let scan = scan(
            &roots(bases),
            &lister,
            failed,
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert!(!scan.billable);
        assert!(scan.blockers.contains(&Blocker::CatalogReadFailed {
            error: "catalog: connection refused".to_string()
        }));
        // Only one unresolved reason on a failed read: the read.
        assert_eq!(
            scan.unresolved
                .by_reason
                .keys()
                .copied()
                .collect::<Vec<_>>(),
            vec![UnresolvedCode::CatalogReadFailed]
        );
        assert_eq!(scan.unresolved.line, expected.catalog_settled);
        assert_eq!(
            scan.unresolved.by_reason[&UnresolvedCode::CatalogReadFailed],
            expected.catalog_settled
        );
        // Exactly the catalog-settled keys: fifteen of the forty-one.
        assert_eq!(expected.catalog_settled.objects, 15);
        assert_eq!(scan.unresolved.keys.len(), 8, "a sample per reason, capped");
        // Tenant-named keys and the server's own keep their outcome.
        assert_eq!(
            scan.tenants, expected.named_tenants,
            "tenant-named keys keep their outcome"
        );
        assert_eq!(scan.operator.line, expected.operator_on_failed_read);
        // The lines still partition the inventory.
        let lines: Line = scan.tenants.values().copied().sum::<Line>()
            + scan.operator.line
            + scan.unresolved.line;
        assert_eq!(lines, scan.total);
        assert_eq!(
            scan.catalog,
            CatalogReport {
                state: CatalogState::Failed {
                    error: "catalog: connection refused".to_string()
                },
                rows: 0
            }
        );
    }

    /// A `file://` root is skipped by default and scanned when asked. A
    /// local path with no scheme is too, when it is absolute: the server names
    /// its write buffer by one under an absolute data directory. A relative
    /// local path is never listed: the scan cannot say which directory it
    /// names, and asked for, it keeps the scan from being billable.
    ///
    /// Fails without the default skip at `assert_eq!(skipped.requests, 0)` and
    /// the skipped list; without the opt-in at `assert_eq!(included.requests, 2)`
    /// and `assert_eq!(included.tenants["acme"], …)`; without the empty-scan
    /// blocker at `assert_eq!(skipped.blockers, vec![Blocker::NothingListed])`;
    /// with the absolute path refused at
    /// `assert!(billable.blockers.is_empty(), "{:?}", billable.blockers)`.
    #[tokio::test]
    async fn a_file_root_is_skipped_by_default_and_scanned_when_asked() {
        let bases = roots(vec![
            root("store", "file:///srv/pdb/d1", BaseRole::CollectionStore),
            root("buffer", "/srv/pdb/write_buffer", BaseRole::Other),
            root("scratch", "./scratch", BaseRole::Other),
        ]);
        let mut lister = MemoryLister::new();
        lister.objects.insert(
            (
                "file://".to_string(),
                "srv/pdb/d1/data/acme/t/x.pax".to_string(),
            ),
            12,
        );

        let skipped = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert_eq!(skipped.requests, 0);
        assert!(skipped.roots.is_empty());
        let mut skipped_sources: Vec<(&str, SkipReason)> = skipped
            .skipped
            .iter()
            .map(|skipped| (skipped.source.as_str(), skipped.reason))
            .collect();
        skipped_sources.sort_by_key(|(source, _)| *source);
        assert_eq!(
            skipped_sources,
            vec![
                ("buffer", SkipReason::LocalPath),
                ("scratch", SkipReason::LocalPath),
                ("store", SkipReason::FileRoot),
            ]
        );
        assert_eq!(skipped.blockers, vec![Blocker::NothingListed]);

        let included = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions {
                include_file_roots: true,
                ..ScanOptions::default()
            },
        )
        .await;
        let mut directories = scan_directories(&included);
        directories.sort();
        assert_eq!(
            directories,
            vec![
                (
                    "file://".to_string(),
                    "srv/pdb/d1".to_string(),
                    vec!["store".to_string()]
                ),
                (
                    "file://".to_string(),
                    "srv/pdb/write_buffer".to_string(),
                    vec!["buffer".to_string()]
                ),
            ]
        );
        assert_eq!(included.skipped.len(), 1, "a relative path is never listed");
        assert_eq!(included.skipped[0].source, "scratch");
        assert_eq!(included.skipped[0].reason, SkipReason::LocalPath);
        // …and, asked for, it keeps the scan from being billable.
        assert_eq!(
            included.blockers,
            vec![Blocker::UnlistableRoot {
                source: "scratch".to_string(),
                url: "./scratch".to_string(),
                reason: "a path relative to the working directory: the scan cannot say which \
                         directory it names"
                    .to_string(),
            }]
        );
        assert!(!included.billable);
        // The other two local roots are scanned, as asked.
        assert_eq!(
            included.tenants["acme"],
            Line {
                objects: 1,
                bytes: 12
            }
        );
        assert_eq!(included.requests, 2);

        // Without the relative one, the scan is billable.
        let bases = roots(vec![
            root("store", "file:///srv/pdb/d1", BaseRole::CollectionStore),
            root("buffer", "/srv/pdb/write_buffer", BaseRole::Other),
        ]);
        let billable = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions {
                include_file_roots: true,
                ..ScanOptions::default()
            },
        )
        .await;
        assert!(billable.blockers.is_empty(), "{:?}", billable.blockers);
        assert!(billable.billable);
    }

    /// The request count equals the number of listing requests the lister
    /// made, including across pages.
    ///
    /// Fails without the count at `assert_eq!(scan.requests, 4)` and the
    /// per-root counts beside it.
    #[tokio::test]
    async fn the_request_count_equals_the_requests_the_lister_made() {
        let bases = roots(vec![
            root("store", "s3://b/d1", BaseRole::CollectionStore),
            root("queue", "s3://b/queue", BaseRole::Queue),
        ]);
        let mut lister = MemoryLister::with_page_size(2);
        for i in 0..5 {
            lister.put(&format!("d1/data/acme/t/{i}.pax"), 1 + i);
        }
        lister.put("queue/events/0/0000000000.qseg", 4);
        let scan = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert_eq!(scan.requests, 4, "three pages and one single page");
        assert_eq!(scan.requests, lister.calls());
        assert_eq!(scan.roots[0].requests, 3);
        assert_eq!(scan.roots[1].requests, 1);
        assert_eq!(scan.total.objects, 6);
        assert!(scan.billable, "{:?}", scan.blockers);
    }

    /// A listing with more objects than one page returns is listed
    /// completely.
    ///
    /// Fails without the page continuation at
    /// `assert_eq!(scan.total, Line {`: one page is 1,000.
    #[tokio::test]
    async fn a_listing_longer_than_one_page_is_listed_completely() {
        let bases = roots(vec![root("store", "s3://b/d1", BaseRole::CollectionStore)]);
        let mut lister = MemoryLister::with_page_size(1_000);
        for i in 0..2_500u64 {
            lister.put(&format!("d1/data/acme/t/{i:06}.pax"), i + 1);
        }
        let scan = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert_eq!(
            scan.total,
            Line {
                objects: 2_500,
                bytes: 2_500 * 2_501 / 2
            }
        );
        assert_eq!(scan.tenants["acme"], scan.total);
        assert_eq!(scan.roots[0].requests, 3);
        assert_eq!(scan.roots[0].state, RootState::Listed);
        assert_eq!(scan.duplicates, Line::default());
        assert!(scan.billable, "{:?}", scan.blockers);
    }

    /// A lister that repeats its continuation fails its root instead of
    /// being followed in a circle.
    ///
    /// Fails without the guard at
    /// `assert_eq!(lister.calls.load(Ordering::Relaxed), 2)` and at the
    /// blocker, which would never be reached.
    #[tokio::test]
    async fn a_repeated_continuation_fails_the_root() {
        let bases = roots(vec![root("store", "s3://b/d1", BaseRole::CollectionStore)]);
        let lister = CircleLister {
            calls: AtomicU64::new(0),
        };
        let scan = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert_eq!(lister.calls.load(Ordering::Relaxed), 2);
        assert!(!scan.billable);
        assert_eq!(
            scan.blockers,
            vec![Blocker::RootFailed {
                container: BUCKET.to_string(),
                key_prefix: "d1".to_string(),
                sources: vec!["store".to_string()],
                error: ListError::RepeatedContinuation {
                    token: "again".to_string()
                },
            }]
        );
        assert_eq!(scan.total.objects, 1, "the same key once");
    }

    // ─── The roots ────────────────────────────────────────────────────────

    fn loc(url: &str) -> StorageLocation {
        StorageLocation {
            url: url.to_string(),
            ..StorageLocation::default()
        }
    }

    fn full_config() -> Config {
        let mut config = Config::default();
        config.server.data_dir = PathBuf::from("/srv/pdb");
        config.storage.storage_locations = vec![loc("s3://b/collections"), loc("s3://b/cold")];
        config.storage.metadata_url = "s3://b/metadata".to_string();
        config.storage.wal_config.write_buffer_directory = "s3://b/write-buffer".to_string();
        config.storage.wal_config.global_manifest_url = Some("s3://b/manifest".to_string());
        config.storage.wal_config.wal_local_dir = Some("s3://b/wal".to_string());
        config.queue = Some(QueueRuntimeConfig {
            object_archive: Some("s3://b/queue-archive".to_string()),
            ..QueueRuntimeConfig::default()
        });
        config.observability = Some(crate::core::config::ObservabilityConfig {
            io_trace_sink: Some(IoTraceSinkConfig {
                object_store_uri: Some("s3://b/trace".to_string()),
                ..IoTraceSinkConfig::default()
            }),
        });
        config.oltp = Some(OltpConfig {
            durable_volume: Some(DurableVolumeConfig {
                root: "/mnt/vol".to_string(),
                deployment_id: Some("deployment".to_string()),
                control_url: Some("s3://b/control".to_string()),
                fence_check_interval_ms: 1_000,
            }),
            ..OltpConfig::default()
        });
        config
    }

    fn env_table(pairs: &[(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        let table: HashMap<&str, &str> = pairs.iter().copied().collect();
        move |key: &str| table.get(key).copied().map(str::to_string)
    }

    /// What `from_config` names: (source, url, role).
    type Named = (String, String, BaseRole);

    /// What a scan listed: each directory's container, prefix and the
    /// configuration entries that name it.
    fn scan_directories(scan: &StorageScanResult) -> Vec<(String, String, Vec<String>)> {
        scan.roots
            .iter()
            .map(|root| {
                (
                    root.container.clone(),
                    root.key_prefix.clone(),
                    root.sources.clone(),
                )
            })
            .collect()
    }

    fn named_roots(roots: &StorageRoots) -> Vec<Named> {
        roots
            .roots
            .iter()
            .map(|root| (root.source.clone(), root.url.clone(), root.role))
            .collect()
    }

    /// `from_config` names every root the TD names, each with the engine's
    /// role for it.
    ///
    /// Fails without a root or a role at `assert_eq!(named_roots(&roots), …)`.
    #[test]
    fn from_config_names_every_root_with_its_role() {
        let config = full_config();
        let env = env_table(&[
            ("PROXIMADB_WAREHOUSE_ROOT_URL", "s3://b/warehouse"),
            ("PROXIMADB_QUEUE_ROOT", "s3://b/queue"),
            ("PROXIMADB_INDEX_PERSIST_URL", "s3://b/axis"),
            ("PROXIMADB_MLFLOW_ARTIFACTS_URL", "s3://b/mlflow"),
            ("PROXIMADB_RELATIONAL_SPILL_URL", "s3://b/spill"),
        ]);
        let roots = StorageRoots::from_config(&config, &env);
        assert_eq!(
            named_roots(&roots),
            vec![
                (
                    "storage.storage_locations[0].url".to_string(),
                    "s3://b/collections".to_string(),
                    BaseRole::CollectionStore
                ),
                (
                    "storage.storage_locations[1].url".to_string(),
                    "s3://b/cold".to_string(),
                    BaseRole::CollectionStore
                ),
                (
                    "storage.metadata_url".to_string(),
                    "s3://b/metadata".to_string(),
                    BaseRole::Other
                ),
                (
                    "storage.wal_config.write_buffer_directory".to_string(),
                    "s3://b/write-buffer".to_string(),
                    BaseRole::Other
                ),
                (
                    "storage.wal_config.wal_local_dir".to_string(),
                    "s3://b/wal".to_string(),
                    BaseRole::CollectionWal
                ),
                (
                    "storage.wal_config.global_manifest_url".to_string(),
                    "s3://b/manifest".to_string(),
                    BaseRole::Other
                ),
                (
                    "PROXIMADB_WAREHOUSE_ROOT_URL".to_string(),
                    "s3://b/warehouse".to_string(),
                    BaseRole::Other
                ),
                (
                    "PROXIMADB_QUEUE_ROOT".to_string(),
                    "s3://b/queue".to_string(),
                    BaseRole::Queue
                ),
                (
                    "[queue].object_archive".to_string(),
                    "s3://b/queue-archive".to_string(),
                    BaseRole::Queue
                ),
                (
                    "[observability.io_trace_sink].object_store_uri".to_string(),
                    "s3://b/trace".to_string(),
                    BaseRole::Other
                ),
                (
                    "PROXIMADB_RELATIONAL_SPILL_URL".to_string(),
                    "s3://b/spill".to_string(),
                    BaseRole::RelationalSpill
                ),
                (
                    "PROXIMADB_INDEX_PERSIST_URL".to_string(),
                    "s3://b/axis".to_string(),
                    BaseRole::IndexPersistence
                ),
                (
                    "PROXIMADB_MLFLOW_ARTIFACTS_URL".to_string(),
                    "s3://b/mlflow".to_string(),
                    BaseRole::Other
                ),
                (
                    "[oltp.durable_volume].control_url".to_string(),
                    "s3://b/control".to_string(),
                    BaseRole::Other
                ),
            ]
        );
        assert!(
            roots
                .roots
                .iter()
                .all(|root| root.kind == RootKind::ObjectStore),
            "{:?}",
            roots.roots
        );
        assert_eq!(
            roots
                .roots
                .iter()
                .map(|root| root.base.as_ref().expect("a base").key_prefix.as_str())
                .collect::<Vec<_>>(),
            vec![
                "collections",
                "cold",
                "metadata",
                "write-buffer",
                "wal",
                "manifest",
                "warehouse",
                "queue",
                "queue-archive",
                "trace",
                "spill",
                "axis",
                "mlflow",
                "control"
            ]
        );
    }

    /// The environment wins over TOML for the roots read through both, the
    /// defaults are derived as the server derives them, and a root the server
    /// would not read is not named.
    ///
    /// Fails without the precedence at the env-over-TOML rows of
    /// `assert_eq!(urls(…), …)`; without a default at the derived rows
    /// (`derived: …`, `default: …`); without the control log's condition at
    /// `assert!(…any(|root| root.url == "s3://b/control-env"))` and its
    /// negative in the second half.
    #[test]
    fn from_config_applies_env_over_toml_and_derives_the_defaults() {
        let mut config = Config::default();
        config.server.data_dir = PathBuf::from("/srv/pdb");
        config.storage.storage_locations = vec![loc("s3://b/collections")];
        config.storage.metadata_url = "s3://b/metadata".to_string();
        config.storage.wal_config.write_buffer_directory = "/srv/pdb/write_buffer".to_string();
        config.storage.wal_config.wal_local_dir = Some("s3://b/wal-toml".to_string());
        config.queue = Some(QueueRuntimeConfig {
            root: Some("s3://b/queue-toml".to_string()),
            object_archive: Some("s3://b/archive-toml".to_string()),
            ..QueueRuntimeConfig::default()
        });
        config.observability = Some(crate::core::config::ObservabilityConfig {
            io_trace_sink: Some(IoTraceSinkConfig {
                object_store_uri: Some("s3://b/trace-toml".to_string()),
                ..IoTraceSinkConfig::default()
            }),
        });
        config.oltp = Some(OltpConfig {
            durable_volume: Some(DurableVolumeConfig {
                root: "/mnt/vol".to_string(),
                deployment_id: None,
                control_url: Some("s3://b/control-toml".to_string()),
                fence_check_interval_ms: 1_000,
            }),
            ..OltpConfig::default()
        });
        let env = env_table(&[
            ("PROXIMADB_WAL_LOCAL_DIR", "s3://b/wal-env/"),
            ("PROXIMADB_QUEUE_ROOT", "s3://b/queue-env"),
            (
                "PROXIMADB_IO_TRACE_SINK_OBJECT_STORE_URI",
                "s3://b/trace-env",
            ),
            ("PROXIMADB_OLTP_CONTROL_URL", "s3://b/control-env"),
            ("PROXIMADB_RELATIONAL_SPILL_URL", "s3://b/spill/../escape"),
        ]);
        let roots = StorageRoots::from_config(&config, &env);
        let named = named_roots(&roots);
        let urls = |source: &str| -> Vec<String> {
            named
                .iter()
                .filter(|(root_source, _, _)| root_source == source)
                .map(|(_, url, _)| url.clone())
                .collect()
        };
        // The environment wins over TOML.
        assert_eq!(urls("PROXIMADB_WAL_LOCAL_DIR"), vec!["s3://b/wal-env"]);
        assert_eq!(urls("PROXIMADB_QUEUE_ROOT"), vec!["s3://b/queue-env"]);
        assert_eq!(
            urls("PROXIMADB_IO_TRACE_SINK_OBJECT_STORE_URI"),
            vec!["s3://b/trace-env"]
        );
        assert_eq!(
            urls("PROXIMADB_OLTP_CONTROL_URL"),
            vec!["s3://b/control-env"]
        );
        // TOML fills what the environment leaves: the archive has no env here.
        assert_eq!(urls("[queue].object_archive"), vec!["s3://b/archive-toml"]);
        // Derived, as the server derives them.
        assert_eq!(
            urls(
                "derived: the first data directory + /wal (storage.storage_locations[0].url, else storage.wal_config.write_buffer_directory)"
            ),
            vec!["s3://b/collections/wal"]
        );
        assert_eq!(
            urls("default: file://{data_dir}/warehouse"),
            vec!["file:///srv/pdb/warehouse"]
        );
        assert_eq!(
            urls("default: {data_dir}/axis_indexes"),
            vec!["file:///srv/pdb/axis_indexes"]
        );
        // A spill URL the server refuses is kept with its problem.
        let spill = roots
            .roots
            .iter()
            .find(|root| root.source == SPILL_URL_ENV)
            .expect("the spill root");
        assert_eq!(spill.kind, RootKind::NotALocation);
        assert!(
            spill
                .problem
                .as_deref()
                .is_some_and(|problem| problem.contains(SPILL_URL_ENV))
        );
        assert!(spill.base.is_none());

        // The WAL root: an explicit one wins above. Without one, the
        // `{data_dir}/wal` default applies in local_volume and no root is
        // named in object_store_serverless.
        let mut local = config.clone();
        local.storage.wal_config.wal_local_dir = None;
        local.storage.wal_config.durability_mode = Some(WalDurabilityMode::LocalVolume);
        let no_wal_env = env_table(&[]);
        let roots = StorageRoots::from_config(&local, &no_wal_env);
        let wal_sources: Vec<&str> = roots
            .roots
            .iter()
            .filter(|root| root.role == BaseRole::CollectionWal)
            .map(|root| root.source.as_str())
            .collect();
        assert_eq!(
            wal_sources,
            vec!["default: file://{data_dir}/wal (local_volume, no explicit root)"]
        );
        let wal_root = roots
            .roots
            .iter()
            .find(|root| root.role == BaseRole::CollectionWal)
            .expect("the default WAL root");
        assert_eq!(wal_root.url, "file:///srv/pdb/wal");
        assert_eq!(wal_root.kind, RootKind::File);

        let mut serverless = local.clone();
        serverless.storage.wal_config.durability_mode =
            Some(WalDurabilityMode::ObjectStoreServerless);
        let roots = StorageRoots::from_config(&serverless, &no_wal_env);
        assert!(
            !roots
                .roots
                .iter()
                .any(|root| root.role == BaseRole::CollectionWal),
            "a collection's WAL lies under its catalog base in serverless"
        );
        // The control log exists only with a durable volume.
        let mut no_volume = config.clone();
        no_volume.oltp = None;
        let roots = StorageRoots::from_config(&no_volume, &env);
        assert!(
            !roots
                .roots
                .iter()
                .any(|root| root.url == "s3://b/control-env")
        );
        let with_env_volume = |key: &str| -> Option<String> {
            (key == "PROXIMADB_OLTP_DURABLE_VOLUME")
                .then(|| "/mnt/other".to_string())
                .or_else(|| env(key))
        };
        let roots = StorageRoots::from_config(&no_volume, &with_env_volume);
        assert!(
            roots
                .roots
                .iter()
                .any(|root| root.url == "s3://b/control-env")
        );
    }

    /// Every configured root appears exactly once in a scan: listed, or
    /// skipped with a reason. The fixture holds one root the scan skips, a
    /// local one, beside the object-store roots.
    ///
    /// Fails without the partition at `assert_eq!(sources, configured)`: a
    /// root the scan neither listed nor skipped is missing from both. Fails
    /// without the skipped list at `assert_eq!(scan.skipped[0].source, "local")`:
    /// with the local root dropped from it, the sum of the two lists is one
    /// short. (Until 2026-12-07 every root of the fixture was an object store,
    /// and the test passed with the skipped list emptied.)
    #[tokio::test]
    async fn every_configured_root_appears_exactly_once() {
        let config = full_config();
        let env = env_table(&[
            ("PROXIMADB_WAREHOUSE_ROOT_URL", "s3://b/warehouse"),
            ("PROXIMADB_INDEX_PERSIST_URL", "s3://b/axis"),
            ("PROXIMADB_QUEUE_ROOT", "s3://b/queue"),
            ("PROXIMADB_MLFLOW_ARTIFACTS_URL", "s3://b/mlflow"),
            ("PROXIMADB_RELATIONAL_SPILL_URL", "s3://b/spill"),
        ]);
        let mut roots = StorageRoots::from_config(&config, &env);
        roots
            .roots
            .push(root("local", "file:///srv/pdb/local", BaseRole::Other));
        let mut lister = MemoryLister::new();
        for root in &roots.roots {
            if let Some(base) = &root.base
                && root.kind == RootKind::ObjectStore
            {
                lister.objects.insert(
                    (base.container.clone(), format!("{}/x", base.key_prefix)),
                    1,
                );
            }
        }
        let scan = scan(
            &roots,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        // The one root the scan skips is the local one.
        assert_eq!(scan.skipped.len(), 1, "{:?}", scan.skipped);
        assert_eq!(scan.skipped[0].source, "local");
        assert_eq!(scan.skipped[0].reason, SkipReason::FileRoot);
        // One entry per directory, each carrying its source: the sum of the
        // two lists is the number of configured roots, none twice.
        let mut sources: Vec<String> = scan
            .roots
            .iter()
            .flat_map(|root| root.sources.iter().cloned())
            .chain(scan.skipped.iter().map(|root| root.source.clone()))
            .collect();
        sources.sort();
        let mut configured: Vec<String> =
            roots.roots.iter().map(|root| root.source.clone()).collect();
        configured.sort();
        assert_eq!(sources, configured);
        assert_eq!(scan.roots.len(), roots.roots.len() - 1);
        for root in &roots.roots {
            if root.kind != RootKind::ObjectStore {
                continue;
            }
            let base = root.base.as_ref().expect("a base");
            assert!(
                scan.roots
                    .iter()
                    .any(|scanned| scanned.container == base.container
                        && scanned.key_prefix == base.key_prefix
                        && scanned.sources.contains(&root.source)),
                "{}",
                root.source
            );
        }
        assert!(scan.billable, "{:?}", scan.blockers);
        assert_eq!(scan.total.objects, (roots.roots.len() - 1) as u64);
        assert_eq!(
            scan.operator.line, scan.total,
            "nothing names a tenant here"
        );
    }

    // ─── The production lister ────────────────────────────────────────────

    /// [`ObjectStoreLister`] lists a real local root completely and in one
    /// request, reads the sizes from the directory, and refuses a directory no
    /// root names.
    ///
    /// Fails without the root mapping at
    /// `assert_eq!(scan.total, Line {` (the first, with 15 bytes and the
    /// lock's) and without the fail-closed refusal at
    /// `assert_eq!(lister.list(BUCKET, "elsewhere").await, …)`.
    #[tokio::test]
    async fn the_production_lister_lists_a_real_local_root() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let root_path = tmp.path().canonicalize().expect("a canonical tempdir");
        let store_dir = root_path.join("d1");
        std::fs::create_dir_all(store_dir.join("sub")).expect("mkdir");
        std::fs::write(store_dir.join("a.bin"), [0u8; 10]).expect("write");
        std::fs::write(store_dir.join("sub").join("b.bin"), [0u8; 5]).expect("write");
        // A coordination lock, by the real lock manager.
        let lock = FileLockManager::acquire(&store_dir, AccessMode::Exclusive).expect("lock");
        let lock_bytes = std::fs::metadata(store_dir.join("access.lock"))
            .map(|meta| meta.len())
            .expect("the lock file");

        let bases = roots(vec![root(
            "store",
            &format!("file://{}", store_dir.display()),
            BaseRole::CollectionStore,
        )]);
        let lister = ObjectStoreLister::open(&bases);
        let scan = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions {
                include_file_roots: true,
                ..ScanOptions::default()
            },
        )
        .await;
        assert_eq!(
            scan.total,
            Line {
                objects: 3,
                bytes: 15 + lock_bytes
            }
        );
        assert_eq!(scan.roots.len(), 1);
        assert_eq!(scan.roots[0].requests, 1, "the store pages internally");
        assert_eq!(scan.roots[0].state, RootState::Listed);
        assert!(scan.billable, "{:?}", scan.blockers);
        // The real lock is the server's own.
        assert_eq!(
            scan.operator.owned.get(&OperatorCode::CoordinationLock),
            Some(&Line {
                objects: 1,
                bytes: lock_bytes
            })
        );
        // The page is whole: no continuation.
        let page = lister
            .list(
                "file://",
                &store_dir.display().to_string().trim_start_matches('/'),
            )
            .await
            .expect("a page");
        assert!(page.next.is_none());
        assert_eq!(page.objects.len(), 3);
        let mut sizes: Vec<u64> = page.objects.iter().map(|object| object.bytes).collect();
        sizes.sort_unstable();
        let mut expected = vec![5, 10, lock_bytes];
        expected.sort_unstable();
        assert_eq!(sizes, expected, "the sizes are the store's");
        let keys: Vec<&str> = page
            .objects
            .iter()
            .map(|object| object.key.as_str())
            .collect();
        assert!(
            keys.iter().any(|key| key.ends_with("/d1/sub/b.bin")),
            "a nested object is listed: {keys:?}"
        );
        // A directory no root names is refused.
        assert_eq!(
            lister.list(BUCKET, "elsewhere").await,
            Err(ListError::RootNotConfigured {
                container: BUCKET.to_string(),
                key_prefix: "elsewhere".to_string()
            })
        );
        assert_eq!(
            lister
                .list_next("file://", "srv", &PageToken("x".to_string()))
                .await,
            Err(ListError::ContinuationUnsupported {
                container: "file://".to_string(),
                key_prefix: "srv".to_string()
            })
        );
        // An absolute local path (no `file://` scheme, as `write_buffer_directory`
        // is configured) opens and lists through the production lister too.
        let bare_bases = roots(vec![root(
            "buffer",
            &store_dir.display().to_string(),
            BaseRole::Other,
        )]);
        let bare_lister = ObjectStoreLister::open(&bare_bases);
        let bare_scan = super::scan(
            &bare_bases,
            &bare_lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions {
                include_file_roots: true,
                ..ScanOptions::default()
            },
        )
        .await;
        assert!(bare_scan.billable, "{:?}", bare_scan.blockers);
        assert_eq!(
            bare_scan.total,
            Line {
                objects: 3,
                bytes: 15 + lock_bytes
            }
        );
        drop(lock);
    }

    /// The production lister opens an object-store directory by the first of
    /// its URLs that opens. Several configuration entries can name one
    /// directory, and the server does not open every spelling of it:
    /// `store_for_url` reads its `adls://` and `gcs://` aliases with a
    /// case-sensitive prefix, so an upper-case alias is a URL the object-store
    /// crate refuses, while the engine folds the scheme and merges it with the
    /// lower-case one. Opened by the first entry's spelling alone, such a
    /// directory failed.
    ///
    /// Fails without the retry at
    /// `assert_eq!(opened.roots[0].state, RootState::Listed)` and at
    /// `assert_eq!(opened.requests, 1)`; fails without the failure where no
    /// spelling opens at `assert_eq!(failed.roots[0].state, RootState::Failed {`
    ///
    /// A local directory is not opened at all: it is walked, whatever its
    /// spelling (`the_production_lister_does_not_follow_links_out_of_a_local_root`).
    #[tokio::test]
    async fn the_lister_opens_a_directory_by_whichever_of_its_spellings_opens() {
        // The premise: the crate refuses the upper-case alias outright.
        for refused in ["ADLS://ops/d", "GCS://b/d"] {
            assert!(
                object_store::ObjectStoreScheme::parse(&Url::parse(refused).expect("a URL"))
                    .is_err(),
                "{refused}"
            );
        }
        // One directory of one in-memory store, spelled with the alias in
        // upper case (the first entry) and as the engine names it.
        let first = "ADLS://ops/d";
        let second = "az://ops/d";
        let bases = roots(vec![
            root("oddly spelled", first, BaseRole::Other),
            root("plainly", second, BaseRole::Other),
        ]);
        assert_eq!(
            bases.roots[0]
                .base
                .as_ref()
                .map(|base| base.container.clone()),
            bases.roots[1]
                .base
                .as_ref()
                .map(|base| base.container.clone())
        );
        let lister = ObjectStoreLister::open_with(&bases, |url| {
            if url == first {
                Err("object-store url `ADLS://…`: unrecognised".to_string())
            } else {
                Ok(Arc::new(ProximaObjectStore::new(Arc::new(
                    object_store::memory::InMemory::new(),
                ))))
            }
        });
        let opened = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert_eq!(opened.roots.len(), 1, "{:?}", opened.roots);
        assert_eq!(opened.roots[0].state, RootState::Listed);
        assert_eq!(opened.requests, 1);
        assert_eq!(opened.total, Line::default());

        // No spelling of it opens: the directory fails, with the last error.
        let lister =
            ObjectStoreLister::open_with(&bases, |url| Err(format!("nothing opens {url}")));
        let failed = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert_eq!(
            failed.roots[0].state,
            RootState::Failed {
                error: ListError::Store {
                    message: format!("nothing opens {second}")
                }
            }
        );
        assert!(matches!(failed.blockers[..], [Blocker::RootFailed { .. }]));
        assert!(!failed.billable);
    }

    /// The result is plain data.
    ///
    /// Fails without serialization at `assert_eq!(value["billable"], …)`.
    #[tokio::test]
    async fn the_result_is_plain_data() {
        let bases = roots(vec![root("store", "s3://b/d1", BaseRole::CollectionStore)]);
        let mut lister = MemoryLister::new();
        lister.put("d1/77/seg-1.pax", 5);
        let scan = scan(
            &bases,
            &lister,
            CatalogInput {
                rows: &[],
                read: CatalogRead::Failed {
                    error: "down".to_string(),
                },
            },
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        let value = serde_json::to_value(&scan).expect("serializes");
        assert_eq!(value["billable"], serde_json::Value::Bool(false));
        assert_eq!(value["catalog"]["state"], "failed");
        assert_eq!(value["catalog"]["error"], "down");
        assert_eq!(value["requests"], 1);
        assert_eq!(value["total"]["objects"], 1);
        assert_eq!(
            value["roots"][0]["state"], "listed",
            "the root listed; the catalog did not"
        );
        assert_eq!(
            value["unresolved"]["by_reason"]["catalog_read_failed"]["bytes"],
            5
        );
        assert_eq!(value["unresolved"]["keys"][0]["key"], "d1/77/seg-1.pax");
        assert_eq!(value["blockers"][0]["kind"], "catalog_read_failed");
        assert_eq!(value["blockers"][0]["error"], "down");
        assert_eq!(value["blockers"][1]["kind"], "unresolved_key");
        assert_eq!(value["blockers"][1]["reason"], "catalog_read_failed");
        assert_eq!(value["blockers"][1]["bytes"], 5);
        assert_eq!(value["roots"][0]["roles"][0], "collection_store");
        assert_eq!(value["roots"][0]["sources"][0], "store");
        let text = serde_json::to_string(&scan).expect("serializes");
        assert!(text.contains("\"started_at\""));
        let back: StorageScanResult = serde_json::from_str(&text).expect("deserializes");
        assert_eq!(back, scan);
    }

    /// A collection the catalog records at a location no listed root covers is
    /// reported, and makes the scan unbillable: the scan did not list its
    /// bytes.
    ///
    /// Fails without the report at
    /// `assert_eq!(uncovered_scan.uncovered_locations, …)`; without the
    /// blocker at `uncovered_scan.blockers.contains(…)` and
    /// `assert!(!uncovered_scan.billable)`; without the coverage test at `assert!(covered_scan.uncovered_locations.is_empty())`
    /// for the rows under configured roots, which must leave the scan billable.
    #[tokio::test]
    async fn a_collection_recorded_outside_every_listed_root_is_reported_and_blocks_the_scan() {
        let bases = roots(vec![
            root("store", "s3://b/d1", BaseRole::CollectionStore),
            root("elsewhere", "s3://b/other", BaseRole::Other),
        ]);
        let mut lister = MemoryLister::new();
        lister.put("d1/77/seg-1.pax", 500);
        lister.put("other/x.bin", 11);

        // A row under a configured root, and one on the operator's disk: both
        // leave the scan billable.
        let covered = vec![
            row("77", "orders", Some("acme"), "s3://b/d1", None),
            row(
                "78",
                "local",
                Some("acme"),
                "file:///var/lib/proximadb/d",
                None,
            ),
        ];
        let covered_scan = scan(
            &bases,
            &lister,
            succeeded(&covered),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert!(covered_scan.billable, "{:?}", covered_scan.blockers);
        assert!(covered_scan.uncovered_locations.is_empty());

        // A row at a location of its creator's choosing: in another bucket,
        // and beside a configured root rather than under it.
        let rows = vec![
            row("77", "orders", Some("acme"), "s3://b/d1", None),
            row(
                "91",
                "brought",
                Some("globex"),
                "s3://tenant-bucket/globex/coll",
                None,
            ),
            row("92", "sibling", Some("acme"), "s3://b/d1x/coll", None),
            row("93", "sibling-2", Some("acme"), "s3://b/d1x/coll", None),
        ];
        let uncovered_scan = scan(
            &bases,
            &lister,
            succeeded(&rows),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert!(!uncovered_scan.billable);
        assert_eq!(
            uncovered_scan.uncovered_locations,
            vec![
                UncoveredLocation {
                    location: "s3://b/d1x/coll".to_string(),
                    container: Some("s3://b".to_string()),
                    key_prefix: Some("d1x/coll".to_string()),
                    collections: vec!["92".to_string(), "93".to_string()],
                },
                UncoveredLocation {
                    location: "s3://tenant-bucket/globex/coll".to_string(),
                    container: Some("s3://tenant-bucket".to_string()),
                    key_prefix: Some("globex/coll".to_string()),
                    collections: vec!["91".to_string()],
                },
            ]
        );
        assert!(
            uncovered_scan
                .blockers
                .contains(&Blocker::UncoveredLocation {
                    location: "s3://tenant-bucket/globex/coll".to_string(),
                    collections: vec!["91".to_string()],
                })
        );

        // The rows cannot vouch for anything after a failed read: that is its
        // own blocker, and nothing is looked for.
        let failed_read_scan = scan(
            &bases,
            &lister,
            CatalogInput {
                rows: &rows,
                read: CatalogRead::Failed {
                    error: "catalog unavailable".to_string(),
                },
            },
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert!(failed_read_scan.uncovered_locations.is_empty());
        assert!(
            failed_read_scan
                .blockers
                .contains(&Blocker::CatalogReadFailed {
                    error: "catalog unavailable".to_string()
                })
        );
    }
    /// The same key in two containers is two objects. A key is unique inside
    /// one container; two buckets can hold the same key (a second region's
    /// bucket, a replica), and each copy is billed.
    ///
    /// Fails without the container in the seen key at
    /// `assert_eq!(scan.tenants.get("acme"), …)`: the second copy would be
    /// counted as a repeat of the first.
    #[tokio::test]
    async fn the_same_key_in_two_containers_is_two_objects() {
        let bases = roots(vec![
            root("one", "s3://b1/d", BaseRole::CollectionStore),
            root("two", "s3://b2/d", BaseRole::CollectionStore),
        ]);
        let key = "d/data/acme/t/x.pax";
        let mut lister = MemoryLister::new();
        lister
            .objects
            .insert(("s3://b1".to_string(), key.to_string()), 500);
        lister
            .objects
            .insert(("s3://b2".to_string(), key.to_string()), 700);
        let scan = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert!(scan.billable, "{:?}", scan.blockers);
        assert_eq!(
            scan.total,
            Line {
                objects: 2,
                bytes: 1_200
            }
        );
        assert_eq!(scan.duplicates, Line::default());
        assert_eq!(
            scan.tenants.get("acme"),
            Some(&Line {
                objects: 2,
                bytes: 1_200
            })
        );
    }

    /// A lister whose every page is empty and carries a continuation it never
    /// issued before: the scan stops at the page limit and fails the root.
    ///
    /// Fails without the limit at `assert_eq!(scan.roots[0].requests, 3)`,
    /// and without the root failing at `assert!(!scan.billable)`.
    #[tokio::test]
    async fn a_lister_whose_continuations_never_end_fails_its_root_at_the_page_limit() {
        struct EndlessLister(AtomicU64);
        #[async_trait]
        impl Lister for EndlessLister {
            async fn list(&self, _container: &str, _prefix: &str) -> Result<ListedPage, ListError> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok(empty_page(self.0.load(Ordering::SeqCst)))
            }
            async fn list_next(
                &self,
                _container: &str,
                _prefix: &str,
                _from: &PageToken,
            ) -> Result<ListedPage, ListError> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok(empty_page(self.0.load(Ordering::SeqCst)))
            }
        }
        fn empty_page(n: u64) -> ListedPage {
            ListedPage {
                objects: Vec::new(),
                next: Some(PageToken(format!("continuation-{n}"))),
            }
        }

        let bases = roots(vec![root("store", "s3://b/d1", BaseRole::CollectionStore)]);
        let lister = EndlessLister(AtomicU64::new(0));
        let scan = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions {
                max_pages_per_directory: Some(3),
                ..ScanOptions::default()
            },
        )
        .await;
        assert_eq!(lister.0.load(Ordering::SeqCst), 3);
        assert_eq!(scan.roots[0].requests, 3);
        assert_eq!(
            scan.roots[0].state,
            RootState::Failed {
                error: ListError::PageLimit {
                    container: "s3://b".to_string(),
                    key_prefix: "d1".to_string(),
                    pages: 3,
                }
            }
        );
        assert_eq!(scan.requests, 3);
        assert!(!scan.billable);
        assert!(matches!(scan.blockers[..], [Blocker::RootFailed { .. }]));

        // Left at its default, the limit is a billion objects' worth of pages.
        let at_default = super::scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert!(matches!(
            at_default.roots[0].state,
            RootState::Failed {
                error: ListError::PageLimit { pages, .. }
            } if pages == DEFAULT_MAX_PAGES_PER_DIRECTORY
        ));
    }

    /// A `file://` URL that names no directory (`file://`, `file:///`) is
    /// skipped and reported like any other value that names no location; it
    /// is not listed and it is not dropped.
    ///
    /// Fails without the classification at
    /// `assert_eq!(scan.skipped.len(), 2)`: such a root was in neither list.
    #[tokio::test]
    async fn a_file_url_that_names_no_directory_is_skipped_not_lost() {
        let bases = roots(vec![
            root("root", "file://", BaseRole::Other),
            root("root-slash", "file:///", BaseRole::Other),
            root("dir", "file:///tmp/scan-roots/d", BaseRole::Other),
        ]);
        let lister = MemoryLister::new();
        let scan = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions {
                include_file_roots: true,
                ..ScanOptions::default()
            },
        )
        .await;
        assert_eq!(scan.skipped.len(), 2, "{:?}", scan.skipped);
        assert!(
            scan.skipped
                .iter()
                .all(|skipped| skipped.reason == SkipReason::NotALocation)
        );
        assert_eq!(scan.roots.len(), 1);
        assert_eq!(scan.roots[0].sources, vec!["dir".to_string()]);
        assert!(scan.billable, "{:?}", scan.blockers);
    }

    /// A location is covered when a listed directory is the whole container
    /// or lies at or above it. A listed directory below it covers only its
    /// own keys: keys under the location and beside that directory were not
    /// listed, so the location is reported, with the collections recorded
    /// there. A location that shares only the start of a listed directory's
    /// name (`p/q` and `p/qx`) is not covered either. A row with no id is
    /// reported at its location with no collection named.
    ///
    /// Fails when a listed directory below a location counts as covering it
    /// at the `s3://b/p` entry, and without the segment boundary at the
    /// `s3://b/p/qx` entry.
    #[tokio::test]
    async fn a_location_that_only_contains_a_listed_directory_is_uncovered() {
        let bases = roots(vec![root("store", "s3://b/p/q", BaseRole::CollectionStore)]);
        let lister = MemoryLister::new();
        let rows = vec![
            row("", "no-id", Some("acme"), "s3://b", None),
            row("76", "parent", Some("acme"), "s3://b/p", None),
            row("77", "orders", Some("acme"), "s3://b/p/q/", None),
            row("78", "sibling", Some("acme"), "s3://b/p/qx", None),
        ];
        let scan = scan(
            &bases,
            &lister,
            succeeded(&rows),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert_eq!(
            scan.uncovered_locations,
            vec![
                UncoveredLocation {
                    location: "s3://b".to_string(),
                    container: Some("s3://b".to_string()),
                    key_prefix: Some(String::new()),
                    collections: Vec::new(),
                },
                UncoveredLocation {
                    location: "s3://b/p".to_string(),
                    container: Some("s3://b".to_string()),
                    key_prefix: Some("p".to_string()),
                    collections: vec!["76".to_string()],
                },
                UncoveredLocation {
                    location: "s3://b/p/qx".to_string(),
                    container: Some("s3://b".to_string()),
                    key_prefix: Some("p/qx".to_string()),
                    collections: vec!["78".to_string()],
                },
            ]
        );
        assert!(!scan.billable);
    }

    /// One bucket under two spellings is one directory. A bucket's
    /// virtual-hosted `https` spelling (`https://b.s3.us-west-2.amazonaws.com/spill`)
    /// opens the bucket that `s3://b/spill` opens, with the same keys, and the
    /// engine reads the `https` URL as that bucket. Taken for a container of
    /// its own, it was listed beside the first, every object under it came
    /// back twice under two container names, and the scan totalled each twice
    /// with nothing to stop the bill.
    ///
    /// Fails without that reading at `assert_eq!(directories, ...)`: four
    /// directories, the spill root under a container of its own; at
    /// `assert_eq!(scan.requests, 3)`: four listings; and at
    /// `assert_eq!(scan.total, ...)`: four objects and 310 bytes for three and
    /// 210.
    #[tokio::test]
    async fn a_bucket_under_two_spellings_is_listed_once() {
        let bases = roots(vec![
            root("metadata", "s3://b", BaseRole::Other),
            root("store", "s3://b/collections", BaseRole::CollectionStore),
            root("spill", "s3://b/spill", BaseRole::RelationalSpill),
            root(
                "spill, by its https spelling",
                "https://b.s3.us-west-2.amazonaws.com/spill",
                BaseRole::RelationalSpill,
            ),
        ]);
        let mut lister = MemoryLister::new();
        lister.put("collections/77/seg.pax", 10);
        lister.put("data/acme/t/x.pax", 100);
        lister.put("spill/acme/c/spill-1.parquet", 100);
        // What a store for the `https` spelling holds, were the scan to take
        // it for a container of its own: the spill object, again.
        lister.objects.insert(
            (
                "https://b.s3.us-west-2.amazonaws.com".to_string(),
                "spill/acme/c/spill-1.parquet".to_string(),
            ),
            100,
        );
        let rows = vec![row(
            "77",
            "orders",
            Some("acme"),
            "s3://b/collections",
            None,
        )];
        let scan = scan(
            &bases,
            &lister,
            succeeded(&rows),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert!(scan.billable, "{:?}", scan.blockers);
        let mut directories = scan_directories(&scan);
        directories.sort();
        assert_eq!(
            directories,
            vec![
                (
                    "s3://b".to_string(),
                    String::new(),
                    vec!["metadata".to_string()]
                ),
                (
                    "s3://b".to_string(),
                    "collections".to_string(),
                    vec!["store".to_string()]
                ),
                (
                    "s3://b".to_string(),
                    "spill".to_string(),
                    vec![
                        "spill".to_string(),
                        "spill, by its https spelling".to_string()
                    ]
                ),
            ]
        );
        assert_eq!(scan.requests, 3, "three directories, three listings");
        // The bucket root lists everything; the two roots inside it list
        // their one object again, and those are the repeats.
        assert_eq!(scan.roots.iter().map(|root| root.objects).sum::<u64>(), 5);
        assert_eq!(
            scan.total,
            Line {
                objects: 3,
                bytes: 210
            }
        );
        assert_eq!(
            scan.duplicates,
            Line {
                objects: 2,
                bytes: 110
            }
        );
        assert_eq!(
            scan.tenants.get("acme"),
            Some(&Line {
                objects: 3,
                bytes: 210
            })
        );
        assert_eq!(scan.operator.line, Line::default());
    }

    /// A `file` URL is refused when the server's storage would not agree on
    /// the directory it names, and the scan says why instead of failing the
    /// root at the listing. One with an authority is a path relative to the
    /// working directory (`file://./metadata`, the configuration's built-in
    /// default) or a share on another machine (`file://server/share`): the
    /// object-store crate opens neither. One written with a single slash
    /// (`file:/srv/x`) or with `localhost` (`file://localhost/x`) the server's
    /// two storage stacks read differently: `/srv/x` and `/x` to the
    /// object-store crate, a path relative to the working directory to the
    /// filesystem factory. A listing cannot say which directory it names.
    /// Written with three slashes, the same directories are listed.
    ///
    /// Fails without the refusals at `assert_eq!(scan.skipped.len(), 4)` and
    /// at their details, without the blocker for a refused, asked-for root at
    /// `assert_eq!(refusals.len(), 4)`, and without the three-slash reading at
    /// `assert_eq!(directories, ...)`.
    #[tokio::test]
    async fn a_file_url_the_server_would_not_agree_on_is_refused() {
        let bases = roots(vec![
            root("metadata", "file://./metadata", BaseRole::Other),
            root("server", "file://server/share/x", BaseRole::Other),
            root("one-slash", "file:/srv/x", BaseRole::Other),
            root("localhost", "file://localhost/x", BaseRole::Other),
        ]);
        let scan = scan(
            &bases,
            &MemoryLister::new(),
            succeeded(&[]),
            tick_clock(),
            ScanOptions {
                include_file_roots: true,
                ..ScanOptions::default()
            },
        )
        .await;
        assert_eq!(scan.skipped.len(), 4, "{:?}", scan.skipped);
        assert!(scan.roots.is_empty(), "{:?}", scan.roots);
        let mut sources: Vec<&str> = scan
            .skipped
            .iter()
            .map(|skipped| skipped.source.as_str())
            .collect();
        sources.sort_unstable();
        assert_eq!(
            sources,
            vec!["localhost", "metadata", "one-slash", "server"]
        );
        for skipped in &scan.skipped {
            assert_eq!(skipped.reason, SkipReason::NotALocation);
            assert!(skipped.detail.is_some(), "{skipped:?}");
        }
        let detail = |source: &str| {
            scan.skipped
                .iter()
                .find(|skipped| skipped.source == source)
                .unwrap_or_else(|| panic!("{:?}", scan.skipped))
                .detail
                .clone()
                .unwrap_or_default()
        };
        for source in ["metadata", "server"] {
            assert!(
                detail(source).contains("file URL with an authority"),
                "{source}: {}",
                detail(source)
            );
        }
        // The two readings the other two refusals rest on.
        assert_eq!(
            FilesystemFactory::resolve_path("file://localhost/srv/x").expect("a path"),
            "localhost/srv/x"
        );
        assert_eq!(
            FilesystemFactory::resolve_path("file:/srv/x").expect("a path"),
            "file:/srv/x"
        );
        for url in ["file://localhost/srv/x", "file:/srv/x"] {
            let (scheme, path) =
                object_store::ObjectStoreScheme::parse(&Url::parse(url).expect("a URL"))
                    .expect("a local store");
            assert_eq!(scheme, object_store::ObjectStoreScheme::Local);
            assert_eq!(path.as_ref(), "srv/x", "{url}");
        }
        for source in ["one-slash", "localhost"] {
            assert!(
                detail(source).contains("two storage stacks"),
                "{source}: {}",
                detail(source)
            );
        }
        // The four were asked for, with local roots included: the scan cannot
        // list them, and is not billable.
        let refusals: Vec<&Blocker> = scan
            .blockers
            .iter()
            .filter(|blocker| matches!(blocker, Blocker::UnlistableRoot { .. }))
            .collect();
        assert_eq!(refusals.len(), 4, "{:?}", scan.blockers);
        assert!(!scan.billable);

        // Written with three slashes, the same directories are listed.
        let bases = roots(vec![
            root("three-slashes", "file:///srv/x", BaseRole::Other),
            root("localhost, three slashes", "file:///x", BaseRole::Other),
        ]);
        let mut lister = MemoryLister::new();
        lister.objects.insert(
            ("file://".to_string(), "srv/x/data/acme/t/x.pax".to_string()),
            5,
        );
        lister.objects.insert(
            ("file://".to_string(), "x/data/acme/t/x.pax".to_string()),
            7,
        );
        let second_scan = super::scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions {
                include_file_roots: true,
                ..ScanOptions::default()
            },
        )
        .await;
        let mut directories: Vec<(String, Vec<String>)> = second_scan
            .roots
            .iter()
            .map(|root| (root.key_prefix.clone(), root.sources.clone()))
            .collect();
        directories.sort();
        assert_eq!(
            directories,
            vec![
                ("srv/x".to_string(), vec!["three-slashes".to_string()]),
                (
                    "x".to_string(),
                    vec!["localhost, three slashes".to_string()]
                ),
            ]
        );
        assert!(
            second_scan
                .roots
                .iter()
                .all(|root| root.container == "file://")
        );
        assert_eq!(
            second_scan.total,
            Line {
                objects: 2,
                bytes: 12
            }
        );
        assert!(
            second_scan.blockers.is_empty(),
            "{:?}",
            second_scan.blockers
        );
    }

    /// With `file://` roots included, a collection the catalog records at a
    /// `file://` location no listed directory covers is reported like one on
    /// an object store: in that mode those bytes are totalled, so their
    /// absence must be said. Without the opt-in the location is not looked
    /// for, for nothing on a local disk is totalled.
    ///
    /// Fails without the opt-in reading at
    /// `assert_eq!(included.uncovered_locations, …)`.
    #[tokio::test]
    async fn a_file_location_no_listed_directory_covers_is_reported_when_file_roots_are_included() {
        let bases = roots(vec![root(
            "store",
            "file:///srv/pdb/d1",
            BaseRole::CollectionStore,
        )]);
        let lister = MemoryLister::new();
        let rows = vec![row(
            "77",
            "orders",
            Some("acme"),
            "file:///srv/elsewhere/77",
            None,
        )];

        let excluded = scan(
            &bases,
            &lister,
            succeeded(&rows),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert!(
            excluded.uncovered_locations.is_empty(),
            "{:?}",
            excluded.uncovered_locations
        );

        let included = scan(
            &bases,
            &lister,
            succeeded(&rows),
            tick_clock(),
            ScanOptions {
                include_file_roots: true,
                ..ScanOptions::default()
            },
        )
        .await;
        assert_eq!(
            included.uncovered_locations,
            vec![UncoveredLocation {
                location: "file:///srv/elsewhere/77".to_string(),
                container: Some("file://".to_string()),
                key_prefix: Some("srv/elsewhere/77".to_string()),
                collections: vec!["77".to_string()],
            }]
        );
        assert!(!included.billable);
    }

    /// A local root the scan was asked for and cannot list keeps the scan
    /// from being billable. Left out (no `include_file_roots`), a local root
    /// is skipped and is no blocker; a value that names no location never is.
    /// The server writes under such roots all the same: a server started
    /// without an absolute `-d` has them for every built-in default.
    ///
    /// Fails without the blocker at `assert_eq!(included.blockers, …)`, and
    /// without its two limits at `assert!(excluded.blockers.is_empty())` and
    /// `assert!(nothing.blockers.is_empty())`.
    #[tokio::test]
    async fn a_local_root_the_scan_was_asked_for_and_cannot_list_blocks_the_scan() {
        let bases = roots(vec![
            root("store", "s3://b/collections", BaseRole::CollectionStore),
            root("metadata", "file://./metadata", BaseRole::Other),
            root("buffer", "./data/write_buffer", BaseRole::Other),
        ]);
        let lister = MemoryLister::new();
        let excluded = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert_eq!(excluded.skipped.len(), 2, "{:?}", excluded.skipped);
        assert!(excluded.blockers.is_empty(), "{:?}", excluded.blockers);
        assert!(excluded.billable);

        let included = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions {
                include_file_roots: true,
                ..ScanOptions::default()
            },
        )
        .await;
        assert_eq!(included.skipped.len(), 2, "{:?}", included.skipped);
        let refusal = included.skipped[0]
            .detail
            .clone()
            .expect("the file URL's refusal says why");
        assert_eq!(
            included.blockers,
            vec![
                Blocker::UnlistableRoot {
                    source: "metadata".to_string(),
                    url: "file://./metadata".to_string(),
                    reason: refusal,
                },
                Blocker::UnlistableRoot {
                    source: "buffer".to_string(),
                    url: "./data/write_buffer".to_string(),
                    reason: "a path relative to the working directory: the scan cannot say \
                             which directory it names"
                        .to_string(),
                },
            ]
        );
        assert!(!included.billable);

        // A value that names no location is no one's root: `file://` and
        // `file:///` never block, and neither does an empty value.
        let nothing = roots(vec![
            root("store", "s3://b/collections", BaseRole::CollectionStore),
            root("root", "file://", BaseRole::Other),
            root("root-slash", "file:///", BaseRole::Other),
            root("blank", "  ", BaseRole::Other),
        ]);
        let nothing = scan(
            &nothing,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions {
                include_file_roots: true,
                ..ScanOptions::default()
            },
        )
        .await;
        assert_eq!(nothing.skipped.len(), 3, "{:?}", nothing.skipped);
        assert!(nothing.blockers.is_empty(), "{:?}", nothing.blockers);
        assert!(nothing.billable);
    }

    /// A value of an object-store root that its own reader refuses blocks the
    /// scan whatever the options: the spill resolver refuses a bucket root.
    ///
    /// Fails without the blocker at `let Some(Blocker::UnlistableRoot { .. }) = blocker else { panic!(…) }`.
    #[tokio::test]
    async fn a_refused_object_store_value_blocks_the_scan_whatever_the_options() {
        let config = full_config();
        let env = env_table(&[("PROXIMADB_RELATIONAL_SPILL_URL", "s3://b")]);
        let roots = StorageRoots::from_config(&config, &env);
        assert_eq!(
            roots
                .roots
                .iter()
                .filter(|root| root.source == "PROXIMADB_RELATIONAL_SPILL_URL")
                .count(),
            1
        );
        let lister = MemoryLister::new();
        for options in [
            ScanOptions::default(),
            ScanOptions {
                include_file_roots: true,
                ..ScanOptions::default()
            },
        ] {
            let scan = scan(&roots, &lister, succeeded(&[]), tick_clock(), options).await;
            let blocker = scan.blockers.iter().find(|blocker| matches!(
                blocker,
                Blocker::UnlistableRoot { source, .. } if source == "PROXIMADB_RELATIONAL_SPILL_URL"
            ));
            let Some(Blocker::UnlistableRoot { url, reason, .. }) = blocker else {
                panic!("{:?}", scan.blockers);
            };
            assert_eq!(url, "s3://b");
            assert!(reason.contains("names a bucket root"), "{reason}");
            assert!(!scan.billable);
        }
    }

    /// Two spellings of one bucket that differ only in the case of the scheme
    /// are one bucket: the server opens `S3://b` as `s3://b`. The engine kept
    /// the case, so the two were two directories and an object under both was
    /// totalled twice.
    ///
    /// Fails without the folding at `assert_eq!(scan.total, …)`: a store asked
    /// for `S3://b` as well lists the object it holds there, and the scan
    /// totalled two for one.
    #[tokio::test]
    async fn a_bucket_spelled_in_another_case_is_one_bucket() {
        let bases = roots(vec![
            root("metadata", "S3://b", BaseRole::Other),
            root("store", "s3://b/collections", BaseRole::CollectionStore),
        ]);
        let mut lister = MemoryLister::new();
        lister.put("collections/77/seg.pax", 10);
        // What a store asked for the bucket as `S3://b` holds: the same object.
        lister.objects.insert(
            ("S3://b".to_string(), "collections/77/seg.pax".to_string()),
            10,
        );
        let scan = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        let mut directories: Vec<(String, String)> = scan
            .roots
            .iter()
            .map(|root| (root.container.clone(), root.key_prefix.clone()))
            .collect();
        directories.sort();
        assert_eq!(
            directories,
            vec![
                ("s3://b".to_string(), String::new()),
                ("s3://b".to_string(), "collections".to_string()),
            ]
        );
        assert_eq!(
            scan.total,
            Line {
                objects: 1,
                bytes: 10
            }
        );
        assert_eq!(
            scan.duplicates,
            Line {
                objects: 1,
                bytes: 10
            }
        );
        assert!(scan.billable, "{:?}", scan.blockers);
    }

    /// Two Cloudflare R2 accounts with one bucket name are two buckets: the
    /// object-store crate opens an R2 URL against the account's endpoint. The
    /// engine named both `s3://prod`, the two roots were one directory, and
    /// the second account's objects were in no total while the scan stayed
    /// billable.
    ///
    /// Fails without the account in the container's name at
    /// `assert_eq!(directories, …)` (one directory) and at
    /// `assert_eq!(scan.total, …)`: no object.
    #[tokio::test]
    async fn two_accounts_with_one_bucket_name_are_listed_both() {
        let bases = roots(vec![
            root(
                "one",
                "https://acct1.r2.cloudflarestorage.com/prod/collections",
                BaseRole::CollectionStore,
            ),
            root(
                "two",
                "https://acct2.r2.cloudflarestorage.com/prod/collections",
                BaseRole::CollectionStore,
            ),
        ]);
        let mut lister = MemoryLister::new();
        lister.objects.insert(
            (
                "s3://prod@acct1.r2.cloudflarestorage.com".to_string(),
                "collections/77/seg.pax".to_string(),
            ),
            10,
        );
        lister.objects.insert(
            (
                "s3://prod@acct2.r2.cloudflarestorage.com".to_string(),
                "collections/78/seg.pax".to_string(),
            ),
            20,
        );
        let scan = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert!(scan.billable, "{:?}", scan.blockers);
        let mut directories: Vec<(String, String)> = scan
            .roots
            .iter()
            .map(|root| (root.container.clone(), root.key_prefix.clone()))
            .collect();
        directories.sort();
        assert_eq!(
            directories,
            vec![
                (
                    "s3://prod@acct1.r2.cloudflarestorage.com".to_string(),
                    "collections".to_string()
                ),
                (
                    "s3://prod@acct2.r2.cloudflarestorage.com".to_string(),
                    "collections".to_string()
                ),
            ]
        );
        assert_eq!(
            scan.total,
            Line {
                objects: 2,
                bytes: 30
            }
        );
        assert_eq!(scan.duplicates, Line::default());
    }

    /// A bucket spelled bare beside a spelling that carries its endpoint may
    /// be that one bucket: a bare `s3://` URL takes its endpoint from the
    /// server's environment. The scan cannot tell, so the listing of the bare
    /// spelling is unresolved and the scan is not billable.
    ///
    /// Fails without the rule at `assert_eq!(scan.blockers, …)`: the two were
    /// one directory, and had they been one bucket every object under both
    /// would have been totalled twice.
    #[tokio::test]
    async fn a_bare_bucket_beside_its_endpoint_spelling_is_ambiguous() {
        let bases = roots(vec![
            root("bare", "s3://prod/collections", BaseRole::CollectionStore),
            root(
                "r2",
                "https://acct.r2.cloudflarestorage.com/prod/collections",
                BaseRole::CollectionStore,
            ),
        ]);
        let mut lister = MemoryLister::new();
        lister.objects.insert(
            (
                "s3://prod".to_string(),
                "collections/77/seg.pax".to_string(),
            ),
            10,
        );
        lister.objects.insert(
            (
                "s3://prod@acct.r2.cloudflarestorage.com".to_string(),
                "collections/77/seg.pax".to_string(),
            ),
            10,
        );
        let scan = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert_eq!(
            scan.blockers,
            vec![Blocker::UnresolvedKey {
                reason: UnresolvedCode::AmbiguousContainer,
                objects: 1,
                bytes: 10,
            }]
        );
        assert!(!scan.billable);
    }

    /// A Microsoft Fabric container spelled by the Data Lake host and by the
    /// Blob host is one container. The engine kept the host in the `abfss`
    /// spelling's account and not in the `https` spelling's, so the two were
    /// two directories.
    ///
    /// Fails without the Fabric hosts at `assert_eq!(scan.roots.len(), 1)`
    /// and at `assert_eq!(scan.roots[0].sources, …)`.
    #[tokio::test]
    async fn a_fabric_container_under_its_two_spellings_is_listed_once() {
        let bases = roots(vec![
            root(
                "store",
                "abfss://c@a.dfs.fabric.microsoft.com/d1",
                BaseRole::CollectionStore,
            ),
            root(
                "store, by its https spelling",
                "https://a.blob.fabric.microsoft.com/c/d1",
                BaseRole::CollectionStore,
            ),
        ]);
        let mut lister = MemoryLister::new();
        lister.objects.insert(
            ("az://c@a".to_string(), "d1/data/acme/t/x.pax".to_string()),
            10,
        );
        let scan = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert!(scan.billable, "{:?}", scan.blockers);
        assert_eq!(scan.roots.len(), 1, "{:?}", scan.roots);
        assert_eq!(scan.roots[0].container, "az://c@a");
        assert_eq!(
            scan.roots[0].sources,
            vec![
                "store".to_string(),
                "store, by its https spelling".to_string()
            ]
        );
        assert_eq!(scan.requests, 1);
        assert_eq!(
            scan.total,
            Line {
                objects: 1,
                bytes: 10
            }
        );
    }

    /// A root spelled with a query string, a fragment, a user or a port is the
    /// root without them: the object-store crate reads none of those. Each was
    /// kept in the key or the container, so the dressed spelling was another
    /// directory.
    ///
    /// Fails without that reading at `assert_eq!(scan.roots.len(), 1)` and at
    /// `assert_eq!(scan.requests, 1)`.
    #[tokio::test]
    async fn a_root_dressed_with_a_query_a_fragment_a_user_or_a_port_is_the_root() {
        let bases = roots(vec![
            root("store", "s3://b/collections", BaseRole::CollectionStore),
            root(
                "query",
                "s3://b/collections?foo=bar",
                BaseRole::CollectionStore,
            ),
            root(
                "fragment",
                "s3://b/collections#x",
                BaseRole::CollectionStore,
            ),
            root("user", "s3://user@b/collections", BaseRole::CollectionStore),
            root("port", "s3://b:443/collections", BaseRole::CollectionStore),
        ]);
        let mut lister = MemoryLister::new();
        lister.put("collections/77/seg.pax", 10);
        let scan = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert!(scan.billable, "{:?}", scan.blockers);
        assert_eq!(scan.roots.len(), 1, "{:?}", scan.roots);
        assert_eq!(
            scan.roots[0].sources,
            vec![
                "store".to_string(),
                "query".to_string(),
                "fragment".to_string(),
                "user".to_string(),
                "port".to_string()
            ]
        );
        assert_eq!(scan.requests, 1);
        assert_eq!(scan.total.objects, 1);
        assert_eq!(scan.duplicates, Line::default());
    }

    /// Two buckets that differ only in the case of their names are two
    /// buckets: S3-compatible stores keep the case, and the server passes the
    /// name as written. The engine folded the bucket with the scheme, so the
    /// two were one directory and the first bucket's objects were in no total.
    ///
    /// Fails with the bucket folded at
    /// `assert_eq!(containers, vec!["s3://Bucket", "s3://bucket"])` and at
    /// `assert_eq!(scan.total, …)`: one object.
    #[tokio::test]
    async fn two_buckets_that_differ_only_in_case_are_listed_both() {
        let bases = roots(vec![
            root("one", "s3://Bucket/d", BaseRole::CollectionStore),
            root("two", "s3://bucket/d", BaseRole::CollectionStore),
        ]);
        let mut lister = MemoryLister::new();
        lister.objects.insert(
            ("s3://Bucket".to_string(), "d/data/acme/t/x.pax".to_string()),
            5,
        );
        lister.objects.insert(
            ("s3://bucket".to_string(), "d/data/acme/t/x.pax".to_string()),
            7,
        );
        let scan = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert!(scan.billable, "{:?}", scan.blockers);
        let mut containers: Vec<&str> = scan
            .roots
            .iter()
            .map(|root| root.container.as_str())
            .collect();
        containers.sort_unstable();
        assert_eq!(containers, vec!["s3://Bucket", "s3://bucket"]);
        assert_eq!(
            scan.total,
            Line {
                objects: 2,
                bytes: 12
            }
        );
        assert_eq!(
            scan.tenants.get("acme"),
            Some(&Line {
                objects: 2,
                bytes: 12
            })
        );
    }

    /// A value the object-store crate's builders refuse is refused by the
    /// scan, whatever the options: no store opens it, so nothing can be listed
    /// under it. Each was a root of its own, listed as empty.
    ///
    /// Fails without the refusal at `assert_eq!(refusals, vec![` for either
    /// options.
    #[tokio::test]
    async fn a_value_the_object_store_builders_refuse_blocks_the_scan_whatever_the_options() {
        let mut config = full_config();
        config.storage.storage_locations[0] = loc("https://s3.amazonaws.com/b/collections");
        config.storage.metadata_url = "https://account.blob.core.windows.net".to_string();
        let roots = StorageRoots::from_config(&config, &|_| None);
        let lister = MemoryLister::new();
        for options in [
            ScanOptions::default(),
            ScanOptions {
                include_file_roots: true,
                ..ScanOptions::default()
            },
        ] {
            let scan = scan(&roots, &lister, succeeded(&[]), tick_clock(), options).await;
            let mut refusals: Vec<(&str, &str)> = scan
                .skipped
                .iter()
                .filter(|skipped| skipped.detail.is_some())
                .map(|skipped| (skipped.source.as_str(), skipped.url.as_str()))
                .collect();
            refusals.sort_unstable();
            assert_eq!(
                refusals,
                vec![
                    (
                        "storage.metadata_url",
                        "https://account.blob.core.windows.net"
                    ),
                    (
                        "storage.storage_locations[0].url",
                        "https://s3.amazonaws.com/b/collections"
                    ),
                ]
            );
            for skipped in scan
                .skipped
                .iter()
                .filter(|skipped| skipped.detail.is_some())
            {
                let Blocker::UnlistableRoot {
                    source: refused_by,
                    reason,
                    ..
                } = scan
                    .blockers
                    .iter()
                    .find(|blocker| matches!(blocker, Blocker::UnlistableRoot { source, .. } if *source == skipped.source))
                    .unwrap_or_else(|| panic!("{:?}", scan.blockers))
                else {
                    panic!("{:?}", scan.blockers);
                };
                assert_eq!(refused_by, &skipped.source);
                assert!(!reason.is_empty());
            }
            assert!(!scan.billable);
        }
    }

    /// With local roots included, a collection the catalog records at a
    /// location no listing can address is reported like one at a location no
    /// listed directory covers: its bytes are in no total, and nothing would
    /// say so. A path relative to the working directory (`/srv/other/77` is
    /// not; `file://./other/78` is) — both spellings the collection create
    /// accepts. Without the opt-in a local disk is not billed, and the
    /// location is not looked for.
    ///
    /// Fails without the rule at `assert_eq!(reported, …)`: nothing was
    /// reported, and the scan was billable with both collections' bytes
    /// absent.
    #[tokio::test]
    async fn a_collection_at_a_local_location_no_listing_can_address_is_reported_when_local_roots_are_included()
     {
        let bases = roots(vec![root(
            "store",
            "file:///srv/pdb/d1",
            BaseRole::CollectionStore,
        )]);
        let lister = MemoryLister::new();
        let rows = vec![
            row("77", "orders", Some("acme"), "/srv/other/77", None),
            row("78", "brought", Some("globex"), "file://./other/78", None),
        ];
        let excluded = scan(
            &bases,
            &lister,
            succeeded(&rows),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert!(
            excluded.uncovered_locations.is_empty(),
            "{:?}",
            excluded.uncovered_locations
        );

        let included = scan(
            &bases,
            &lister,
            succeeded(&rows),
            tick_clock(),
            ScanOptions {
                include_file_roots: true,
                ..ScanOptions::default()
            },
        )
        .await;
        let reported: Vec<(String, Vec<String>)> = included
            .uncovered_locations
            .iter()
            .map(|location| (location.location.clone(), location.collections.clone()))
            .collect();
        assert_eq!(
            reported,
            vec![
                ("/srv/other/77".to_string(), vec!["77".to_string()]),
                ("file://./other/78".to_string(), vec!["78".to_string()]),
            ]
        );
        assert_eq!(included.blockers.len(), 2, "{:?}", included.blockers);
        assert!(
            included
                .blockers
                .iter()
                .all(|blocker| matches!(blocker, Blocker::UncoveredLocation { .. }))
        );
        assert!(!included.billable);
    }

    /// A local path is listed when local roots are asked for, as the directory
    /// it names — but only an absolute one. The server names its write buffer
    /// by a bare path under an absolute data directory (`config_loader.rs`),
    /// and the scan refused every bare path: with local roots included no
    /// server started with an absolute `-d` could be billed. A relative path
    /// still blocks: the scan cannot say which directory it names.
    ///
    /// Fails without the listing at `assert_eq!(directories, …)` and at
    /// `assert!(included.blockers.is_empty(), …)`; fails with a relative path
    /// listed at `assert_eq!(relative.blockers, …)`.
    #[tokio::test]
    async fn an_absolute_local_root_is_listed_when_local_roots_are_included() {
        // What the server derives for the write buffer under an absolute
        // data directory.
        let buffer = crate::core::config_loader::ConfigLoader::resolve_path_under(
            std::path::Path::new("/srv/pdb"),
            "./data/write_buffer",
        );
        assert_eq!(buffer, "/srv/pdb/data/write_buffer");
        let bases = roots(vec![
            root("store", "s3://b/collections", BaseRole::CollectionStore),
            root("buffer", &buffer, BaseRole::Other),
        ]);
        let mut lister = MemoryLister::new();
        lister.objects.insert(
            (
                "file://".to_string(),
                "srv/pdb/data/write_buffer/wal/77/wal/0001.bcwal".to_string(),
            ),
            3,
        );
        let excluded = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert_eq!(excluded.skipped.len(), 1, "{:?}", excluded.skipped);
        assert_eq!(excluded.skipped[0].reason, SkipReason::LocalPath);
        assert!(excluded.blockers.is_empty(), "{:?}", excluded.blockers);
        assert!(excluded.billable);

        let included = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions {
                include_file_roots: true,
                ..ScanOptions::default()
            },
        )
        .await;
        assert!(included.skipped.is_empty(), "{:?}", included.skipped);
        let mut directories: Vec<(String, String, Vec<String>)> = scan_directories(&included);
        directories.sort();
        assert_eq!(
            directories,
            vec![
                (
                    "file://".to_string(),
                    "srv/pdb/data/write_buffer".to_string(),
                    vec!["buffer".to_string()]
                ),
                (
                    "s3://b".to_string(),
                    "collections".to_string(),
                    vec!["store".to_string()]
                ),
            ]
        );
        assert_eq!(
            included.total,
            Line {
                objects: 1,
                bytes: 3
            }
        );
        assert!(included.blockers.is_empty(), "{:?}", included.blockers);

        // The built-in default of a server started without an absolute `-d`
        // names no directory the scan can resolve.
        let bases = roots(vec![
            root("store", "s3://b/collections", BaseRole::CollectionStore),
            root("buffer", "./data/write_buffer", BaseRole::Other),
        ]);
        let relative = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions {
                include_file_roots: true,
                ..ScanOptions::default()
            },
        )
        .await;
        assert_eq!(
            relative.blockers,
            vec![Blocker::UnlistableRoot {
                source: "buffer".to_string(),
                url: "./data/write_buffer".to_string(),
                reason: "a path relative to the working directory: the scan cannot say which \
                         directory it names"
                    .to_string(),
            }]
        );
    }

    /// A `file` URL that names no directory never blocks, however it is
    /// written: `file://`, `file:///` and `file:/` alike. `file:/` has the
    /// scheme with one slash, which a split on `://` does not see: it was
    /// taken for a bare local path, and blocked a scan that asked for local
    /// roots.
    ///
    /// Fails without the reading at `assert_eq!(scan.skipped[0].reason, …)`
    /// and at `assert!(scan.blockers.is_empty())`.
    #[tokio::test]
    async fn a_file_url_that_names_no_directory_never_blocks_however_it_is_written() {
        let bases = roots(vec![
            root("store", "s3://b/collections", BaseRole::CollectionStore),
            root("one slash", "file:/", BaseRole::Other),
        ]);
        let lister = MemoryLister::new();
        let scan = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions {
                include_file_roots: true,
                ..ScanOptions::default()
            },
        )
        .await;
        assert_eq!(scan.skipped.len(), 1, "{:?}", scan.skipped);
        assert_eq!(scan.skipped[0].source, "one slash");
        assert_eq!(scan.skipped[0].reason, SkipReason::NotALocation);
        assert!(scan.skipped[0].detail.is_none());
        assert!(scan.blockers.is_empty(), "{:?}", scan.blockers);
        assert!(scan.billable);
    }

    /// The audit log's storage is a root whenever one is configured, and its
    /// objects are the server's own. The server writes one object per event
    /// under it (`src/audit/storage.rs`, `ObjectStoreAuditStorage::object_url`),
    /// and objects written while audit logging was on remain after it is
    /// turned off: the bill is for what exists. A local audit directory is a
    /// root too, skipped unless local roots are asked for, like every other.
    ///
    /// Fails without the root at
    /// `assert_eq!(audit(&StorageRoots::from_config(&config, &no_env)), Some(…))`
    /// with
    /// logging off and with security off; with the gate on audit logging at
    /// the same two; without the local directory at
    /// `assert_eq!(local.kind, RootKind::LocalPath)`.
    #[test]
    fn the_audit_logs_storage_is_a_root_whenever_one_is_configured() {
        use crate::security::AuditStorageBackend;
        type Named = (String, String, String);
        let audit = |roots: &StorageRoots| -> Option<Named> {
            roots
                .roots
                .iter()
                .find(|root| root.source == "security.audit.storage_backend")
                .map(|root| {
                    let base = root.base.as_ref().expect("an object-store root");
                    (
                        root.url.clone(),
                        base.container.clone(),
                        base.key_prefix.clone(),
                    )
                })
        };
        let no_env = |_: &str| None;

        // No security configuration: no root.
        let mut config = full_config();
        assert!(config.security.is_none());
        assert!(audit(&StorageRoots::from_config(&config, &no_env)).is_none());

        // A local directory: a root, skipped unless local roots are asked for.
        let mut security = crate::security::SecurityConfig::default();
        security.audit.storage_backend = AuditStorageBackend::File {
            directory: "/srv/pdb/audit".to_string(),
        };
        config.security = Some(security.clone());
        let local = StorageRoots::from_config(&config, &no_env)
            .roots
            .into_iter()
            .find(|root| root.source == "security.audit.storage_backend")
            .expect("the local audit directory is a root");
        assert_eq!(local.kind, RootKind::LocalPath);
        assert_eq!(local.url, "/srv/pdb/audit");

        // A bucket, with audit logging off.
        security.audit.enable_audit_logging = false;
        security.audit.storage_backend = AuditStorageBackend::S3 {
            bucket: "ops-logs".to_string(),
            region: "us-east-1".to_string(),
        };
        config.security = Some(security.clone());
        assert_eq!(
            audit(&StorageRoots::from_config(&config, &no_env)),
            Some((
                "s3://ops-logs/audit".to_string(),
                "s3://ops-logs".to_string(),
                "audit".to_string()
            ))
        );

        // With security off altogether.
        security.enabled = false;
        config.security = Some(security.clone());
        assert_eq!(
            audit(&StorageRoots::from_config(&config, &no_env)),
            Some((
                "s3://ops-logs/audit".to_string(),
                "s3://ops-logs".to_string(),
                "audit".to_string()
            ))
        );

        // A directory on an object store, named with either spelling.
        security.audit.storage_backend = AuditStorageBackend::File {
            directory: "adls://ops/audit".to_string(),
        };
        config.security = Some(security.clone());
        assert_eq!(
            audit(&StorageRoots::from_config(&config, &no_env)),
            Some((
                "adls://ops/audit".to_string(),
                "az://ops".to_string(),
                "audit".to_string()
            ))
        );
        security.audit.storage_backend = AuditStorageBackend::File {
            directory: "https://ops.blob.core.windows.net/logs/audit".to_string(),
        };
        config.security = Some(security);
        assert_eq!(
            audit(&StorageRoots::from_config(&config, &no_env)),
            Some((
                "https://ops.blob.core.windows.net/logs/audit".to_string(),
                "az://logs@ops".to_string(),
                "audit".to_string()
            ))
        );
    }

    /// An audit object is the server's own, on the operator's audit line. The
    /// root had the role of any other directory, and the engine, which knows
    /// the event log's `auditlog/` keys and not the security audit's
    /// `audit_{timestamp}_{id}.jsonl`, put it with what no tenant owns —
    /// counted toward the operator-share alert.
    ///
    /// Fails without the role at
    /// `assert_eq!(scan.operator.owned.get(&OperatorCode::AuditLog), Some(…))`.
    #[tokio::test]
    async fn an_audit_object_is_on_the_operators_audit_line() {
        use crate::security::AuditStorageBackend;
        let mut config = full_config();
        let mut security = crate::security::SecurityConfig::default();
        security.audit.storage_backend = AuditStorageBackend::S3 {
            bucket: "ops-logs".to_string(),
            region: "us-east-1".to_string(),
        };
        config.security = Some(security);
        let roots = StorageRoots::from_config(&config, &|_| None);
        let mut lister = MemoryLister::new();
        // The key `ObjectStoreAuditStorage::object_url` writes.
        lister.objects.insert(
            (
                "s3://ops-logs".to_string(),
                "audit/audit_20261208_101500.123_7ce9f1a2.jsonl".to_string(),
            ),
            400,
        );
        let scan = scan(
            &roots,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert!(scan.billable, "{:?}", scan.blockers);
        assert_eq!(
            scan.operator.owned.get(&OperatorCode::AuditLog),
            Some(&Line {
                objects: 1,
                bytes: 400
            })
        );
        assert!(
            scan.operator.unattributed.is_empty(),
            "{:?}",
            scan.operator.unattributed
        );
        assert_eq!(scan.tenants, BTreeMap::new());
    }

    /// An audit bucket that names no bucket is refused and blocks the scan:
    /// the server cannot open `s3:///audit`, and nothing is written under it.
    /// The engine read it as the container `s3://`.
    ///
    /// Fails without the refusal at `assert_eq!(scan.blockers.len(), 1)`.
    #[tokio::test]
    async fn an_audit_bucket_that_names_no_bucket_is_refused() {
        use crate::security::AuditStorageBackend;
        let mut config = full_config();
        let mut security = crate::security::SecurityConfig::default();
        security.audit.storage_backend = AuditStorageBackend::S3 {
            bucket: String::new(),
            region: "us-east-1".to_string(),
        };
        config.security = Some(security);
        let roots = StorageRoots::from_config(&config, &|_| None);
        let lister = MemoryLister::new();
        let scan = scan(
            &roots,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert_eq!(scan.blockers.len(), 1, "{:?}", scan.blockers);
        let Blocker::UnlistableRoot { source, url, .. } = &scan.blockers[0] else {
            panic!("{:?}", scan.blockers);
        };
        assert_eq!(source, "security.audit.storage_backend");
        assert_eq!(url, "s3:///audit");
        assert!(!scan.billable);
    }

    /// The shipped presets put a collection's WAL and the global WAL manifest
    /// in one directory: `storage_locations[0]` is the data directory, so the
    /// manifest's base (`{first data directory}/wal`) is the WAL root
    /// (`{data_dir}/wal`). Two entries, two roles, one directory. The scan
    /// blocked on the roles alone, so no server on a preset could be billed
    /// with local roots included. The engine reads a key under both roles and
    /// answers one way: the directory is listed once and the scan is billable
    /// for all three presets.
    ///
    /// Fails with the roles a blocker at `assert!(scan.billable, …)` for each
    /// preset; fails without the two entries as one directory at
    /// `assert_eq!(wal_directories.len(), 1)`.
    // The configuration loader blocks in place on the runtime it runs on
    // (`tokio::task::block_in_place`), which the current-thread runtime
    // refuses.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_shipped_presets_put_the_wal_and_the_manifest_in_one_directory_the_scan_can_bill() {
        let tmp = tempfile::tempdir().expect("tempdir");
        for preset in [
            "config/production.toml",
            "config/minimal.toml",
            "config/simple-config.toml",
        ] {
            let config = if preset == "config/production.toml" {
                // `config/production.toml`'s `[security.authentication]` lacks
                // a legacy `sso` field on develop; load its real `[server]`
                // and `[storage]` through `ConfigLoader` and attach its real
                // `[security.audit]` storage backend.
                let raw = std::fs::read_to_string(preset)
                    .unwrap_or_else(|error| panic!("{preset}: {error}"));
                let mut doc: toml::Value =
                    toml::from_str(&raw).unwrap_or_else(|error| panic!("{preset}: {error}"));
                let audit_backend: crate::security::AuditStorageBackend = doc
                    .get("security")
                    .and_then(|sec| sec.get("audit"))
                    .and_then(|audit| audit.get("storage_backend"))
                    .cloned()
                    .expect("production.toml sets security.audit.storage_backend")
                    .try_into()
                    .expect("parse production.toml audit storage_backend");
                if let Some(table) = doc.as_table_mut() {
                    table.remove("security");
                }
                let copy = tmp.path().join("production.toml");
                std::fs::write(&copy, toml::to_string(&doc).expect("serialize"))
                    .expect("write temp preset");
                let mut loaded = crate::core::config_loader::ConfigLoader::load_with_defaults(
                    copy.to_string_lossy().as_ref(),
                )
                .unwrap_or_else(|error| panic!("{preset}: {error}"));
                let mut sec = crate::security::SecurityConfig::default();
                sec.audit.storage_backend = audit_backend;
                loaded.security = Some(sec);
                loaded
            } else {
                crate::core::config_loader::ConfigLoader::load_with_defaults(preset)
                    .unwrap_or_else(|error| panic!("{preset}: {error}"))
            };
            let roots = StorageRoots::from_config(&config, &|_| None);
            let data_dir = config.server.data_dir.display().to_string();
            let wal_prefix = format!("{}/wal", data_dir.trim_start_matches('/'));
            let mut lister = MemoryLister::new();
            // What the WAL root holds: a collection's WAL, the global
            // manifest's log and one of its segments.
            lister.objects.insert(
                (
                    "file://".to_string(),
                    format!("{wal_prefix}/77/wal/0001.bcwal"),
                ),
                3,
            );
            let wal_url = format!("file://{data_dir}/wal");
            for url in [
                global_manifest_log_url(&wal_url),
                manifest_segment_url(&wal_url, 1, 999),
            ] {
                let key = url
                    .strip_prefix(&format!("file://{data_dir}/wal/"))
                    .unwrap_or_else(|| panic!("{preset}: {url}"));
                assert!(!key.is_empty(), "{preset}: {url}");
                lister
                    .objects
                    .insert(("file://".to_string(), format!("{wal_prefix}/{key}")), 2);
            }
            let rows = vec![row(
                "77",
                "orders",
                Some("acme"),
                &format!("file://{data_dir}"),
                None,
            )];
            let scan = scan(
                &roots,
                &lister,
                succeeded(&rows),
                tick_clock(),
                ScanOptions {
                    include_file_roots: true,
                    ..ScanOptions::default()
                },
            )
            .await;
            assert!(scan.billable, "{preset}: {:?}", scan.blockers);
            let wal_directories: Vec<&ScannedRoot> = scan
                .roots
                .iter()
                .filter(|root| root.key_prefix == wal_prefix && root.container == "file://")
                .collect();
            assert_eq!(wal_directories.len(), 1, "{preset}: {:?}", scan.roots);
            assert_eq!(
                wal_directories[0].roles,
                vec![ListingRootRole::CollectionWal, ListingRootRole::Other],
                "{preset}"
            );
            assert_eq!(wal_directories[0].objects, 3, "{preset}");
            assert_eq!(
                scan.tenants.get("acme"),
                Some(&Line {
                    objects: 1,
                    bytes: 3
                }),
                "{preset}: the collection's WAL is its owner's"
            );
        }
    }

    /// Two roles on one directory are decided by the engine, key by key: a
    /// key both roles read the same way is attributed, and one they read
    /// differently is unresolved and blocks the scan. The directory is listed
    /// once and reported under every entry that names it. The scan used to
    /// block on the roles alone.
    ///
    /// Fails without the per-key decision at `assert!(result.billable, …)`;
    /// fails without the engine's disagreement at
    /// `assert_eq!(conflict.blockers, …)`.
    #[tokio::test]
    async fn two_roles_on_one_directory_are_decided_key_by_key() {
        let bases = roots(vec![
            root(
                "collections",
                "s3://b/collections",
                BaseRole::CollectionStore,
            ),
            root("wal", "s3://b/wal", BaseRole::CollectionWal),
            root("manifest", "s3://b/wal", BaseRole::Other),
            root("manifest too", "s3://b/wal/", BaseRole::Other),
        ]);
        let mut lister = MemoryLister::new();
        lister.put("wal/77/wal/0001.bcwal", 3);
        let mut manifest_objects = 0;
        for url in [
            global_manifest_log_url("s3://b/wal"),
            manifest_segment_url("s3://b/wal", 1, 999),
        ] {
            lister
                .objects
                .insert((BUCKET.to_string(), url["s3://b/".len()..].to_string()), 2);
            manifest_objects += 1;
        }
        let rows = vec![row(
            "77",
            "orders",
            Some("acme"),
            "s3://b/collections",
            None,
        )];
        let result = super::scan(
            &bases,
            &lister,
            succeeded(&rows),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert!(result.billable, "{:?}", result.blockers);
        assert_eq!(result.requests, 2, "two directories, two listings");
        let wal_root = result
            .roots
            .iter()
            .find(|root| root.key_prefix == "wal")
            .expect("the wal directory");
        assert_eq!(wal_root.requests, 1, "one directory, one listing");
        assert_eq!(
            wal_root.sources,
            vec![
                "wal".to_string(),
                "manifest".to_string(),
                "manifest too".to_string()
            ]
        );
        assert_eq!(
            wal_root.roles,
            vec![ListingRootRole::CollectionWal, ListingRootRole::Other]
        );
        assert_eq!(lister.calls(), 2);
        assert_eq!(
            result.tenants.get("acme"),
            Some(&Line {
                objects: 1,
                bytes: 3
            })
        );
        assert_eq!(
            result.operator.owned.get(&OperatorCode::GlobalManifest),
            Some(&Line {
                objects: manifest_objects,
                bytes: 2 * manifest_objects
            })
        );

        // A key the two roles read differently: a collection's WAL, at a
        // directory that is also a collection store. The WAL root claims the
        // collection by its id; the store finds the row's location elsewhere.
        let conflict = super::scan(
            &roots(vec![
                root(
                    "collections",
                    "s3://b/collections",
                    BaseRole::CollectionStore,
                ),
                root("wal", "s3://b/wal", BaseRole::CollectionWal),
                root("store", "s3://b/wal", BaseRole::CollectionStore),
            ]),
            &lister,
            succeeded(&rows),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert_eq!(
            conflict.blockers,
            vec![Blocker::UnresolvedKey {
                reason: UnresolvedCode::ConflictingBaseRoles,
                objects: 1,
                bytes: 3
            }]
        );
        assert!(!conflict.billable);
    }

    /// A byte total saturates. The sums are over every object of every root,
    /// and a wrapped `u64` would be a bill of the wrong size with no error to
    /// show for it.
    ///
    /// Fails without the saturating sums at `assert_eq!(scan.total, …)` and
    /// at `assert_eq!(scan.roots[0], …)`: the additions overflow.
    #[tokio::test]
    async fn byte_totals_saturate_rather_than_wrap() {
        let bases = roots(vec![root("store", "s3://b/d1", BaseRole::CollectionStore)]);
        let mut lister = MemoryLister::new();
        lister.put("d1/data/acme/t/a.pax", u64::MAX);
        lister.put("d1/data/acme/t/b.pax", 10);
        let scan = super::scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert!(scan.billable, "{:?}", scan.blockers);
        assert_eq!(
            scan.total,
            Line {
                objects: 2,
                bytes: u64::MAX
            }
        );
        assert_eq!(
            scan.tenants.get("acme"),
            Some(&Line {
                objects: 2,
                bytes: u64::MAX
            })
        );
        assert_eq!(
            scan.roots[0],
            ScannedRoot {
                container: BUCKET.to_string(),
                key_prefix: "d1".to_string(),
                sources: vec!["store".to_string()],
                roles: vec![ListingRootRole::CollectionStore],
                requests: 1,
                objects: 2,
                bytes: u64::MAX,
                state: RootState::Listed,
            }
        );
    }

    /// A collection the catalog records at a location no object store opens is
    /// reported whatever the options, like one at a location no listed
    /// directory covers: no store can hold its bytes, and a scan that stayed
    /// billable would say a tenant with data has none.
    ///
    /// Fails without the rule at `assert_eq!(reported, …)` for both options.
    #[tokio::test]
    async fn a_collection_recorded_where_no_store_opens_is_reported_whatever_the_options() {
        let bases = roots(vec![root("store", "s3://b/d1", BaseRole::CollectionStore)]);
        let lister = MemoryLister::new();
        let rows = vec![row(
            "77",
            "orders",
            Some("acme"),
            "https://s3.amazonaws.com/tenant/coll",
            None,
        )];
        for options in [
            ScanOptions::default(),
            ScanOptions {
                include_file_roots: true,
                ..ScanOptions::default()
            },
        ] {
            let scan = super::scan(&bases, &lister, succeeded(&rows), tick_clock(), options).await;
            let reported: Vec<(String, Option<String>, Option<String>, Vec<String>)> = scan
                .uncovered_locations
                .iter()
                .map(|location| {
                    (
                        location.location.clone(),
                        location.container.clone(),
                        location.key_prefix.clone(),
                        location.collections.clone(),
                    )
                })
                .collect();
            assert_eq!(
                reported,
                vec![(
                    "https://s3.amazonaws.com/tenant/coll".to_string(),
                    None,
                    None,
                    vec!["77".to_string()]
                )],
                "{options:?}"
            );
            assert_eq!(
                scan.blockers,
                vec![Blocker::UncoveredLocation {
                    location: "https://s3.amazonaws.com/tenant/coll".to_string(),
                    collections: vec!["77".to_string()],
                }],
                "{options:?}"
            );
            assert!(!scan.billable);
        }
    }

    /// A `file` URL is listable only as it is written `file:///`, in lower
    /// case. The first storage stack reads a local URL off its text: it strips
    /// `file://` as written and keeps the scheme's case, so `FILE:///srv/x` is
    /// a path relative to the working directory there. The object-store crate
    /// lower-cases the scheme and lists `/srv/x`. The scan listed `/srv/x`,
    /// found nothing, and stayed billable with the server's bytes in no total.
    ///
    /// Fails without the refusal at `assert_eq!(skipped.len(), 2)` and at
    /// `assert_eq!(refusals, vec!["mixed", "upper"], …)`.
    #[tokio::test]
    async fn a_file_url_not_written_file_slash_slash_slash_is_refused() {
        // The two readings the refusal rests on.
        assert_eq!(
            FilesystemFactory::resolve_path("FILE:///srv/x").expect("a path"),
            "FILE:///srv/x",
            "the first stack does not strip an upper-case scheme: a relative path"
        );
        let (scheme, path) =
            object_store::ObjectStoreScheme::parse(&Url::parse("FILE:///srv/x").expect("a URL"))
                .expect("a local store");
        assert_eq!(scheme, object_store::ObjectStoreScheme::Local);
        assert_eq!(path.as_ref(), "srv/x", "the crate lower-cases the scheme");

        let bases = roots(vec![
            root("store", "s3://b/collections", BaseRole::CollectionStore),
            root("upper", "FILE:///srv/x", BaseRole::Other),
            root("mixed", "File:///srv/y", BaseRole::Other),
            root("lower", "file:///srv/z", BaseRole::Other),
        ]);
        let mut lister = MemoryLister::new();
        lister.objects.insert(
            ("file://".to_string(), "srv/z/data/acme/t/x.pax".to_string()),
            10,
        );
        let dressed = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions {
                include_file_roots: true,
                ..ScanOptions::default()
            },
        )
        .await;
        let mut skipped: Vec<(&str, Option<String>)> = dressed
            .skipped
            .iter()
            .map(|skipped| (skipped.source.as_str(), skipped.detail.clone()))
            .collect();
        skipped.sort_by_key(|(source, _)| *source);
        assert_eq!(skipped.len(), 2, "{:?}", dressed.skipped);
        assert_eq!(skipped[0].0, "mixed");
        assert_eq!(skipped[1].0, "upper");
        for (source, detail) in &skipped {
            let detail = detail.as_deref().unwrap_or_default();
            assert!(detail.contains("two storage stacks"), "{source}: {detail}");
            assert!(detail.contains("file:///srv/x"), "{source}: {detail}");
        }
        let mut directories = scan_directories(&dressed);
        directories.sort();
        assert_eq!(
            directories,
            vec![
                (
                    "file://".to_string(),
                    "srv/z".to_string(),
                    vec!["lower".to_string()]
                ),
                (
                    "s3://b".to_string(),
                    "collections".to_string(),
                    vec!["store".to_string()]
                ),
            ]
        );
        assert_eq!(dressed.total.objects, 1);
        let mut refusals: Vec<&str> = dressed
            .blockers
            .iter()
            .filter_map(|blocker| match blocker {
                Blocker::UnlistableRoot { source, .. } => Some(source.as_str()),
                _ => None,
            })
            .collect();
        refusals.sort_unstable();
        assert_eq!(refusals, vec!["mixed", "upper"], "{:?}", dressed.blockers);
        assert!(!dressed.billable);

        // Left out, like every local root, they are no blocker.
        let excluded = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions::default(),
        )
        .await;
        assert!(excluded.blockers.is_empty(), "{:?}", excluded.blockers);
    }

    /// Two spellings of one Azure container or one GCS bucket that differ only
    /// in case are one directory. The engine kept the container's case, so
    /// the two were two directories and a store that answers both spellings
    /// had every object under it totalled twice. An S3 bucket keeps its case
    /// (`two_buckets_that_differ_only_in_case_are_listed_both`).
    ///
    /// Fails with the case kept at `assert_eq!(scan.roots.len(), 1)` and at
    /// `assert_eq!(scan.total, …)`: two objects for one.
    #[tokio::test]
    async fn two_spellings_of_one_container_that_differ_only_in_case_are_listed_once() {
        for (first, second, container, prefix) in [
            ("az://C@a/d1", "az://c@a/d1", "az://c@a", "d1"),
            ("gs://B/d1", "gs://b/d1", "gs://b", "d1"),
        ] {
            let bases = roots(vec![
                root("upper", first, BaseRole::CollectionStore),
                root("lower", second, BaseRole::CollectionStore),
            ]);
            let key = format!("{prefix}/data/acme/t/x.pax");
            let mut lister = MemoryLister::new();
            // What a store that answers either spelling lists: the same
            // object under both.
            let container_of = |url: &str| {
                let (scheme, rest) = url.split_once("://").expect("a URL");
                let (authority, _) = rest.split_once('/').unwrap_or((rest, ""));
                format!("{scheme}://{authority}")
            };
            let upper_container = container_of(first);
            let lower_container = container_of(second);
            lister
                .objects
                .insert((upper_container.to_string(), key.clone()), 10);
            lister
                .objects
                .insert((lower_container.to_string(), key.clone()), 10);
            let scan = scan(
                &bases,
                &lister,
                succeeded(&[]),
                tick_clock(),
                ScanOptions::default(),
            )
            .await;
            assert!(scan.billable, "{first}: {:?}", scan.blockers);
            assert_eq!(scan.roots.len(), 1, "{first}: {:?}", scan.roots);
            assert_eq!(scan.roots[0].container, container, "{first}");
            assert_eq!(scan.requests, 1, "{first}: one directory, one listing");
            assert_eq!(
                scan.total,
                Line {
                    objects: 1,
                    bytes: 10
                },
                "{first}"
            );
            assert_eq!(scan.duplicates, Line::default(), "{first}");
        }
    }

    /// The production lister does not follow a symbolic link out of a local
    /// root. The object-store crate's own lister follows links, so a link to a
    /// directory outside the root added its bytes, and a second link to one
    /// file counted the file again (a repeat is told by its key, and the two
    /// paths are two keys). A broken link is nothing. A local root that does
    /// not exist lists empty.
    ///
    /// Fails with links followed at `assert_eq!(first_scan.total, …)`: three
    /// objects and 2,000,010 bytes.
    #[tokio::test]
    async fn the_production_lister_does_not_follow_links_out_of_a_local_root() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let base = tmp.path().canonicalize().expect("a canonical tempdir");
        let root_path = base.join("d1");
        let outside = base.join("outside");
        std::fs::create_dir_all(root_path.join("a")).expect("mkdir root");
        std::fs::create_dir_all(&outside).expect("mkdir outside");
        std::fs::write(root_path.join("a").join("1.bin"), [0u8; 10]).expect("write");
        std::fs::write(outside.join("big.bin"), [0u8; 1_000_000]).expect("write");
        std::os::unix::fs::symlink(&outside, root_path.join("link")).expect("a directory link");
        std::os::unix::fs::symlink(outside.join("big.bin"), root_path.join("flink"))
            .expect("a file link");
        std::os::unix::fs::symlink(base.join("nowhere"), root_path.join("broken"))
            .expect("a broken link");

        let bases = roots(vec![root(
            "store",
            &format!("file://{}", root_path.display()),
            BaseRole::Other,
        )]);
        let lister = ObjectStoreLister::open(&bases);
        let first_scan = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions {
                include_file_roots: true,
                ..ScanOptions::default()
            },
        )
        .await;
        assert!(first_scan.billable, "{:?}", first_scan.blockers);
        assert_eq!(first_scan.roots[0].state, RootState::Listed);
        assert_eq!(
            first_scan.total,
            Line {
                objects: 1,
                bytes: 10
            }
        );

        // With the directory the link points to a root of its own, its file
        // is listed once, under that root.
        let both = roots(vec![
            root(
                "store",
                &format!("file://{}", root_path.display()),
                BaseRole::Other,
            ),
            root(
                "outside",
                &format!("file://{}", outside.display()),
                BaseRole::Other,
            ),
        ]);
        let lister = ObjectStoreLister::open(&both);
        let both_scan = scan(
            &both,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions {
                include_file_roots: true,
                ..ScanOptions::default()
            },
        )
        .await;
        assert!(both_scan.billable, "{:?}", both_scan.blockers);
        assert_eq!(
            both_scan.total,
            Line {
                objects: 2,
                bytes: 1_000_010
            }
        );
        assert_eq!(both_scan.duplicates, Line::default());

        // A local root that does not exist lists empty and is no blocker.
        let missing = roots(vec![root(
            "missing",
            &format!("file://{}/nowhere", base.display()),
            BaseRole::Other,
        )]);
        let lister = ObjectStoreLister::open(&missing);
        let missing_scan = scan(
            &missing,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions {
                include_file_roots: true,
                ..ScanOptions::default()
            },
        )
        .await;
        assert!(missing_scan.billable, "{:?}", missing_scan.blockers);
        assert_eq!(missing_scan.roots[0].state, RootState::Listed);
        assert_eq!(missing_scan.total, Line::default());
    }

    /// The scan of one local root, with local roots included.
    async fn scan_local(urls: &[String], lister: &ObjectStoreLister) -> StorageScanResult {
        let bases = roots(
            urls.iter()
                .enumerate()
                .map(|(index, url)| root(&format!("r{index}"), url, BaseRole::Other))
                .collect(),
        );
        scan(
            &bases,
            lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions {
                include_file_roots: true,
                ..ScanOptions::default()
            },
        )
        .await
    }

    /// A local file the object-store crate cannot name fails its root, as it
    /// fails the crate's listing: a name with a control character is no key
    /// (`object_store::path::Path::from_url_path` refuses it), and dropping
    /// the file would bill a root without its bytes. The error names the
    /// file. A name ending in `#` and digits is skipped, as the crate skips
    /// it (`is_valid_file_path`): `x#1` is no object, `x#1a` and `x#` are.
    ///
    /// Fails with an unnamed file skipped at `assert!(!named.billable, …)`.
    #[tokio::test]
    async fn a_local_file_the_crate_cannot_name_fails_its_root() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let base = tmp.path().canonicalize().expect("a canonical tempdir");
        let directory = base.join("d");
        std::fs::create_dir_all(&directory).expect("mkdir");
        std::fs::write(directory.join("plain.bin"), [0u8; 10]).expect("write");
        std::fs::write(directory.join("x#1"), [0u8; 5]).expect("write");
        std::fs::write(directory.join("x#1a"), [0u8; 3]).expect("write");
        std::fs::write(directory.join("x#"), [0u8; 2]).expect("write");
        let url = format!("file://{}", directory.display());
        let bases = roots(vec![root("r0", &url, BaseRole::Other)]);
        let plain = scan_local(&[url.clone()], &ObjectStoreLister::open(&bases)).await;
        assert!(plain.billable, "{:?}", plain.blockers);
        assert_eq!(
            plain.total,
            Line {
                objects: 3,
                bytes: 15
            }
        );

        std::fs::write(directory.join("tab\tname"), [0u8; 7]).expect("write");
        let named = scan_local(&[url.clone()], &ObjectStoreLister::open(&bases)).await;
        assert!(!named.billable, "{:?}", named.total);
        match named.blockers.as_slice() {
            [
                Blocker::RootFailed {
                    error: ListError::Store { message },
                    ..
                },
            ] => assert!(message.contains("tab\tname"), "{message}"),
            other => panic!("one failed root expected: {other:?}"),
        }
    }

    /// A file or a directory removed while the walk reads its directory is
    /// skipped, as the object-store crate skips it (`local.rs`,
    /// `convert_entry` and `convert_walkdir_result` take `NotFound` for
    /// nothing): the server writes and removes temporary files under its
    /// roots while it runs, and one of them must not fail the root.
    ///
    /// Fails with a removed entry failing the walk at
    /// `assert!(churned.billable, …)`.
    #[tokio::test]
    async fn an_entry_removed_while_the_walk_reads_it_is_skipped() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let base = tmp.path().canonicalize().expect("a canonical tempdir");
        let directory = base.join("d");
        std::fs::create_dir_all(directory.join("sub")).expect("mkdir");
        std::fs::write(directory.join("keep.bin"), [0u8; 10]).expect("write");
        std::fs::write(directory.join("gone.bin"), [0u8; 7]).expect("write");
        std::fs::write(directory.join("sub").join("inner.bin"), [0u8; 4]).expect("write");
        let url = format!("file://{}", directory.display());
        let bases = roots(vec![root("r0", &url, BaseRole::Other)]);
        let mut lister = ObjectStoreLister::open(&bases);
        let gone = directory.join("gone.bin");
        let sub = directory.join("sub");
        lister.before_entry = Some(Arc::new(move |path: &std::path::Path| {
            if path == gone {
                std::fs::remove_file(path).expect("remove a file");
            } else if path == sub {
                std::fs::remove_dir_all(path).expect("remove a directory");
            }
        }));
        let churned = scan_local(&[url], &lister).await;
        assert!(churned.billable, "{:?}", churned.blockers);
        assert_eq!(
            churned.total,
            Line {
                objects: 1,
                bytes: 10
            }
        );
    }

    /// A local root that is a symbolic link to another configured root names
    /// the same files, and each is counted once: `data_dir=/data` beside
    /// `file:///mnt/data`, with `/data` a link to `/mnt/data`. The repeat is
    /// told by the file's device and inode, not its key, for the two
    /// spellings give it two keys; it goes on the duplicates line. Each
    /// root keeps its configured spelling, which the catalog's locations are
    /// compared with. A hard link is one file too.
    ///
    /// Fails with repeats told by key alone at `assert_eq!(aliased.total, …)`:
    /// four objects and 60 bytes.
    #[tokio::test]
    async fn a_root_that_is_a_link_to_another_root_is_counted_once() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let base = tmp.path().canonicalize().expect("a canonical tempdir");
        let real = base.join("d1");
        std::fs::create_dir_all(real.join("b")).expect("mkdir");
        std::fs::write(real.join("a.bin"), [0u8; 10]).expect("write");
        std::fs::write(real.join("b").join("c.bin"), [0u8; 20]).expect("write");
        let alias = base.join("alias");
        std::os::unix::fs::symlink(&real, &alias).expect("a directory link");
        let urls = [
            format!("file://{}", alias.display()),
            format!("file://{}", real.display()),
        ];
        let bases = roots(
            urls.iter()
                .enumerate()
                .map(|(index, url)| root(&format!("r{index}"), url, BaseRole::Other))
                .collect(),
        );
        let aliased = scan_local(&urls, &ObjectStoreLister::open(&bases)).await;
        assert!(aliased.billable, "{:?}", aliased.blockers);
        assert_eq!(
            aliased.total,
            Line {
                objects: 2,
                bytes: 30
            }
        );
        assert_eq!(
            aliased.duplicates,
            Line {
                objects: 2,
                bytes: 30
            }
        );

        std::fs::hard_link(real.join("a.bin"), real.join("h.bin")).expect("a hard link");
        let one = [format!("file://{}", real.display())];
        let single = roots(vec![root("r0", &one[0], BaseRole::Other)]);
        let linked = scan_local(&one, &ObjectStoreLister::open(&single)).await;
        assert_eq!(
            linked.total,
            Line {
                objects: 2,
                bytes: 30
            }
        );
        assert_eq!(linked.duplicates, Line::of(10));
    }

    /// A `file:///` URL whose path holds `%` or an empty segment is refused.
    /// The first stack writes `%64` as written while the object-store crate
    /// decodes it to `d`: two directories. `file:///srv//x` is one directory
    /// to both, but the walk names its files `srv/x/…` while the engine
    /// reads the root as `srv//x`, so no file would be under its root.
    ///
    /// Fails without the refusal at `assert_eq!(percent.kind, …)`.
    #[test]
    fn a_file_url_with_a_percent_or_an_empty_segment_is_refused() {
        assert_eq!(
            FilesystemFactory::resolve_path("file:///srv/%64").expect("a path"),
            "/srv/%64",
            "the first stack keeps the escape"
        );
        assert_eq!(
            Url::parse("file:///srv/%64")
                .expect("a URL")
                .to_file_path()
                .expect("a path"),
            std::path::PathBuf::from("/srv/d"),
            "the crate decodes it"
        );
        let percent = StorageRoot::new("p", "file:///srv/%64", BaseRole::Other);
        assert_eq!(percent.kind, RootKind::NotALocation);
        assert!(
            percent.problem.as_deref().unwrap_or_default().contains('%'),
            "{:?}",
            percent.problem
        );
        let empty = StorageRoot::new("e", "file:///srv//x", BaseRole::Other);
        assert_eq!(empty.kind, RootKind::NotALocation);
        assert!(
            empty
                .problem
                .as_deref()
                .unwrap_or_default()
                .contains("empty segment"),
            "{:?}",
            empty.problem
        );
        let plain = StorageRoot::new("q", "file:///srv/x", BaseRole::Other);
        assert_eq!(plain.kind, RootKind::File);
    }

    /// The scan of local roots, each with its role.
    async fn scan_local_roles(urls: &[(String, BaseRole)]) -> StorageScanResult {
        let bases = roots(
            urls.iter()
                .enumerate()
                .map(|(index, (url, role))| root(&format!("r{index}"), url, *role))
                .collect(),
        );
        scan(
            &bases,
            &ObjectStoreLister::open(&bases),
            succeeded(&[]),
            tick_clock(),
            ScanOptions {
                include_file_roots: true,
                ..ScanOptions::default()
            },
        )
        .await
    }

    /// One file under two roots that read it two ways is unresolved, and the
    /// scan is blocked, whichever root is listed first: a collection store
    /// and, through a symbolic link to it, the audit logs' storage. Every
    /// copy of a file is read before the file is totalled; the copies agree,
    /// or the file is a key two readings disagree on.
    ///
    /// Fails with the copy listed first attributed at
    /// `assert!(!linked.billable, …)`.
    #[tokio::test]
    async fn one_file_read_two_ways_through_a_link_is_unresolved_whatever_the_order() {
        let mut outcomes = Vec::new();
        for (real_name, alias_name) in [("z_real", "a_alias"), ("a_real", "z_alias")] {
            let tmp = tempfile::tempdir().expect("tempdir");
            let base = tmp.path().canonicalize().expect("a canonical tempdir");
            let real = base.join(real_name);
            std::fs::create_dir_all(real.join("data/acme/t")).expect("mkdir");
            std::fs::write(real.join("data/acme/t/x.pax"), [0u8; 10]).expect("write");
            let alias = base.join(alias_name);
            std::os::unix::fs::symlink(&real, &alias).expect("a directory link");
            let linked = scan_local_roles(&[
                (
                    format!("file://{}", real.display()),
                    BaseRole::CollectionStore,
                ),
                (format!("file://{}", alias.display()), BaseRole::AuditLog),
            ])
            .await;
            assert!(!linked.billable, "{real_name}: {:?}", linked.tenants);
            assert_eq!(linked.unresolved.line, Line::of(10), "{real_name}");
            assert_eq!(linked.duplicates, Line::of(10), "{real_name}");
            assert!(
                linked
                    .blockers
                    .iter()
                    .any(|blocker| format!("{blocker:?}").contains("LinkedCopiesDisagree")),
                "{real_name}: {:?}",
                linked.blockers
            );
            outcomes.push((
                linked.total,
                linked.tenants,
                linked.operator.line,
                linked.unresolved.line,
            ));
        }
        assert_eq!(outcomes[0], outcomes[1]);
    }

    /// A hard link between two tenants' directories is one file two tenants'
    /// keys name: it is unresolved, not billed to the copy the walk reaches
    /// first. A hard link inside one tenant's directory is that tenant's
    /// file, counted once.
    ///
    /// Fails with the copy listed first attributed at
    /// `assert!(!crossed.billable, …)`.
    #[tokio::test]
    async fn a_hard_link_between_two_tenants_is_unresolved() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let base = tmp.path().canonicalize().expect("a canonical tempdir");
        let store = base.join("d");
        std::fs::create_dir_all(store.join("data/acme/t")).expect("mkdir");
        std::fs::create_dir_all(store.join("data/globex/t")).expect("mkdir");
        std::fs::write(store.join("data/acme/t/x.pax"), [0u8; 10]).expect("write");
        std::fs::hard_link(
            store.join("data/acme/t/x.pax"),
            store.join("data/acme/t/y.pax"),
        )
        .expect("a hard link inside one tenant");
        let url = format!("file://{}", store.display());
        let within = scan_local_roles(&[(url.clone(), BaseRole::CollectionStore)]).await;
        assert!(within.billable, "{:?}", within.blockers);
        assert_eq!(within.tenants.get("acme"), Some(&Line::of(10)));
        assert_eq!(within.duplicates, Line::of(10));

        std::fs::hard_link(
            store.join("data/acme/t/x.pax"),
            store.join("data/globex/t/x.pax"),
        )
        .expect("a hard link to another tenant");
        let crossed = scan_local_roles(&[(url, BaseRole::CollectionStore)]).await;
        assert!(!crossed.billable, "{:?}", crossed.tenants);
        assert!(crossed.tenants.is_empty(), "{:?}", crossed.tenants);
        assert_eq!(crossed.unresolved.line, Line::of(10));
        assert_eq!(
            crossed.duplicates,
            Line {
                objects: 2,
                bytes: 20
            }
        );
    }

    /// A lister that serves fixed objects, one page per directory.
    struct FixedLister(BTreeMap<(String, String), Vec<ListedObject>>);

    #[async_trait]
    impl Lister for FixedLister {
        async fn list(&self, container: &str, prefix: &str) -> Result<ListedPage, ListError> {
            Ok(ListedPage {
                objects: self
                    .0
                    .get(&(container.to_string(), prefix.trim_matches('/').to_string()))
                    .cloned()
                    .unwrap_or_default(),
                next: None,
            })
        }

        async fn list_next(
            &self,
            container: &str,
            prefix: &str,
            _from: &PageToken,
        ) -> Result<ListedPage, ListError> {
            Err(ListError::ContinuationUnsupported {
                container: container.to_string(),
                key_prefix: prefix.to_string(),
            })
        }
    }

    /// A local file is one file under two keys only when its device, inode,
    /// size and last modification all agree: a file that took the inode of
    /// one removed while the scan ran differs in size or time, and is
    /// another file. An inode of `0` names no file, and two files with it are
    /// two.
    ///
    /// Fails with a file told without its last modification at
    /// `assert_eq!(scan.total, …)`: four objects and 30 bytes.
    #[tokio::test]
    async fn a_local_file_is_its_device_inode_size_and_modification() {
        let file = |inode: u64, modified: i64| {
            Some(LocalFile {
                device: 1,
                inode,
                modified: (modified, 0),
            })
        };
        let object = |key: &str, bytes: u64, file: Option<LocalFile>| ListedObject {
            key: key.to_string(),
            bytes,
            file,
        };
        let lister = FixedLister(BTreeMap::from([
            (
                ("file://".to_string(), "a".to_string()),
                vec![object("a/x", 10, file(5, 100))],
            ),
            (
                ("file://".to_string(), "b".to_string()),
                vec![
                    object("b/y", 10, file(5, 100)),
                    object("b/z", 12, file(5, 100)),
                    object("b/w", 10, file(5, 200)),
                    object("b/u", 4, file(0, 100)),
                    object("b/v", 4, file(0, 100)),
                ],
            ),
        ]));
        let bases = roots(vec![
            root("a", "file:///a", BaseRole::Other),
            root("b", "file:///b", BaseRole::Other),
        ]);
        let scan = scan(
            &bases,
            &lister,
            succeeded(&[]),
            tick_clock(),
            ScanOptions {
                include_file_roots: true,
                ..ScanOptions::default()
            },
        )
        .await;
        assert!(scan.billable, "{:?}", scan.blockers);
        assert_eq!(
            scan.total,
            Line {
                objects: 5,
                bytes: 40
            }
        );
        assert_eq!(scan.duplicates, Line::of(10));
    }
}
