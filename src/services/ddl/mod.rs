//! DDL (Data Definition Language) Service
//!
//! Provides SQL DDL operations that integrate with the catalog system:
//! - CREATE TABLE / CREATE COLLECTION
//! - DROP TABLE / DROP COLLECTION
//! - ALTER TABLE (schema evolution)
//! - CREATE INDEX / DROP INDEX
//! - CREATE NAMESPACE / DROP NAMESPACE

pub(crate) mod pinned_delta;
pub(crate) mod pinned_external;
pub(crate) mod pinned_iceberg;
pub(crate) mod pinned_ndjson;

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Result, anyhow};
use proximadb_catalog::relational::{RelationalConstraintKind, RelationalConstraintViolation};
use proximadb_catalog::sql_name::{CollectionName, DEFAULT_SCHEMA, Part, SqlName, shown_schema};
use proximadb_catalog::{
    CatalogAuthorityMode, CatalogColumn, CatalogIndex, CatalogIndexType, CatalogPhysicalFormat,
    CatalogProjection, CatalogProjectionKind, CatalogSchemaEvolution, CatalogStorageLayout,
    CatalogStorageLayoutKind, CatalogStorageSpecialization, CatalogTableSchema,
    CatalogWorkloadProfile, ColumnConstraint, ProjectionFreshness, RelationalCapabilities,
    SchemaChange,
};
use proximadb_data_model::ProximaType;
use tracing::{error, info};

use self::pinned_external::PinnedExternalFormat;
use crate::catalog::CatalogManager;
use crate::services::dml::column_default;

/// Count of `DROP TABLE`s whose record-tier purge failed, leaving durable objects
/// behind with no catalog entry referencing them.
///
/// This exists because the purge is **structurally** best-effort: the catalog drop
/// commits first, so by the time a purge failure is known the table is already
/// gone and nothing will ever retry it. The objects are then unreachable — they
/// bill the tenant and they are not deleted, under a statement whose contract is
/// deletion. A log line alone cannot carry that; a counter can be alerted on.
///
/// Mirrors the Iceberg-publish-failure counter (TD-USUB-9), including its
/// lazy-and-tolerant registration: observability must never take down a DDL path,
/// so a construction error yields `None` and a duplicate registration leaves a
/// working-but-unexported counter. No panicking expect — this is `src/` (mandate #4).
///
/// **This counter is a smoke alarm, not a fix.** Guaranteed cleanup needs an
/// orphan reaper that can find these objects without a catalog entry; see
/// TD-USUB-1.
static RECORD_PURGE_FAILURES: std::sync::LazyLock<Option<prometheus::IntCounter>> =
    std::sync::LazyLock::new(|| {
        let counter = prometheus::IntCounter::new(
            "proximadb_record_tier_purge_failures_total",
            "DROP TABLE record-tier purges that failed, orphaning durable objects",
        )
        .ok()?;
        let _ = prometheus::register(Box::new(counter.clone()));
        Some(counter)
    });

/// DDL Statement types
#[derive(Debug, Clone)]
pub enum DdlStatement {
    /// CREATE TABLE [IF NOT EXISTS] table_name (columns...)
    CreateTable {
        /// Name of the table to create.
        table_name: String,
        /// Column definitions for the new table.
        columns: Vec<DdlColumnDefinition>,
        /// Table-level relational constraints.
        constraints: Vec<TableConstraint>,
        /// When `true`, silently succeeds if the table already exists.
        if_not_exists: bool,
        /// Additional table-level properties (e.g., storage options).
        properties: HashMap<String, String>,
    },
    /// DROP TABLE [IF EXISTS] table_name
    DropTable {
        /// Name of the table to drop.
        table_name: String,
        /// The name was quoted: another case of it is another table.
        /// When `true`, silently succeeds if the table does not exist.
        if_exists: bool,
        /// When `true`, also removes all underlying data files.
        purge: bool,
    },
    /// ALTER TABLE table_name ADD COLUMN / DROP COLUMN / etc.
    AlterTable {
        /// Name of the table to alter.
        table_name: String,
        /// Schema changes to apply.
        changes: Vec<AlterTableChange>,
    },
    /// `ALTER TABLE <name> MATERIALIZE` — ProximaDB extension: publish the table's
    /// current rows as a Parquet snapshot on object storage and mark it
    /// Parquet-backed, so OLAP SELECTs over it route to DataFusion.
    MaterializeTable {
        /// Name of the table to materialize.
        name: String,
    },
    /// `COMPACT TABLE <name> [FULL]` — operator compaction (TD-COMPACT-14).
    /// FULL collapses toward
    /// `[storage.compaction_config] full_target_segments`. Mutates no schema.
    CompactTable { name: String, full: bool },
    /// CREATE INDEX [IF NOT EXISTS] index_name ON table_name (columns)
    CreateIndex {
        /// Name of the index to create.
        index_name: String,
        /// Table on which the index is created.
        table_name: String,
        /// Columns included in the index.
        columns: Vec<String>,
        /// Index algorithm and its configuration.
        index_type: IndexType,
        /// When `true`, silently succeeds if the index already exists.
        if_not_exists: bool,
    },
    /// DROP INDEX [IF EXISTS] index_name ON table_name
    DropIndex {
        /// Name of the index to drop.
        index_name: String,
        /// Table that owns the index.
        table_name: String,
        /// When `true`, silently succeeds if the index does not exist.
        if_exists: bool,
    },
    /// CREATE NAMESPACE | SCHEMA [IF NOT EXISTS] name
    CreateNamespace {
        /// Hierarchical namespace path components.
        namespace: Vec<Part>,
        /// When `true`, silently succeeds if the namespace already exists.
        if_not_exists: bool,
        /// Additional namespace-level properties.
        properties: HashMap<String, String>,
    },
    /// DROP NAMESPACE | SCHEMA [IF EXISTS] name [, ...]
    DropNamespace {
        /// The path components of each namespace.
        namespaces: Vec<Vec<Part>>,
        /// When `true`, silently succeeds if the namespace does not exist.
        if_exists: bool,
        /// When `true`, also drops all tables contained in the namespace.
        cascade: bool,
    },
    /// CREATE COLLECTION (ProximaDB-specific)
    CreateCollection {
        /// Name of the vector collection to create.
        collection_name: String,
        /// Vector dimensionality for this collection.
        dimension: u32,
        /// Optional storage engine override (e.g., "HELIX", "NOVA").
        engine: Option<String>,
        /// When `true`, silently succeeds if the collection already exists.
        if_not_exists: bool,
        /// Additional collection-level properties.
        properties: HashMap<String, String>,
    },
    /// `CREATE RANK PROFILE [IF NOT EXISTS] name AS '<toml>'` (ProximaDB-specific).
    ///
    /// Lowers to [`crate::services::RankProfileStore::install`] with the
    /// caller-provided TOML body; the spec is re-validated + compiled into
    /// the live `RankServices` registry before the DDL response is sent.
    CreateRankProfile {
        /// Profile name (catalog key).
        name: String,
        /// Raw TOML body of the profile spec.
        spec_toml: String,
        /// When `true`, silently succeeds (without bumping version) if the
        /// profile already exists.
        if_not_exists: bool,
    },
    /// `DROP RANK PROFILE [IF EXISTS] name` (ProximaDB-specific).
    ///
    /// Lowers to [`crate::services::RankProfileStore::remove`].
    DropRankProfile {
        /// Profile name to remove.
        name: String,
        /// When `true`, silently succeeds if the profile does not exist.
        if_exists: bool,
    },
    /// `CREATE [OR REPLACE] FUNCTION name(params) RETURNS ty AS '<expr>'` (F5) — a
    /// SQL-expression-bodied scalar user function. The body is lowered to an engine-neutral
    /// `Expr` and registered in the shared function registry, so it runs on BOTH the Volcano
    /// and DataFusion engines without per-engine reimplementation.
    CreateFunction {
        /// Function name (registry key).
        name: String,
        /// Parameters in order: `(name, type)`. Parameter `i` is referenced in the body as
        /// column ordinal `i`.
        params: Vec<(String, ProximaType)>,
        /// Declared return type.
        return_ty: ProximaType,
        /// Raw SQL body — a scalar expression over the parameters.
        body: String,
        /// `CREATE OR REPLACE`: when `false`, fail if the name is already registered.
        or_replace: bool,
    },
}

/// Backwards-compat alias for [`DdlColumnDefinition`].
pub type ColumnDefinition = DdlColumnDefinition;

/// Column definition for CREATE TABLE
#[derive(Debug, Clone)]
pub struct DdlColumnDefinition {
    /// Column name.
    pub name: String,
    /// SQL data type of the column.
    pub data_type: SqlDataType,
    /// Whether the column accepts NULL values.
    pub nullable: bool,
    /// SQL expression used as the column's default value, if any.
    pub default_value: Option<String>,
    /// Optional human-readable description of the column.
    pub comment: Option<String>,
    /// Whether this column is part of the primary key.
    pub primary_key: bool,
    /// An option of the column this server does not support, as the statement wrote it.
    /// `CREATE TABLE IF NOT EXISTS` may answer that the table is there before the column
    /// list is read; a table that is made is refused the statement with it.
    pub unsupported_option: Option<String>,
}

/// SQL data types
#[derive(Debug, Clone)]
pub enum SqlDataType {
    /// SQL BOOLEAN type.
    Boolean,
    /// 8-bit signed integer (TINYINT).
    TinyInt,
    /// 16-bit signed integer (SMALLINT).
    SmallInt,
    /// 32-bit signed integer (INT).
    Int,
    /// 64-bit signed integer (BIGINT).
    BigInt,
    /// 32-bit IEEE 754 floating-point (FLOAT).
    Float,
    /// 64-bit IEEE 754 floating-point (DOUBLE).
    Double,
    /// Fixed-precision decimal number.
    Decimal {
        /// Total number of significant digits.
        precision: u32,
        /// Number of digits after the decimal point.
        scale: u32,
    },
    /// Variable-length character string.
    Varchar {
        /// Optional maximum number of characters.
        max_length: Option<u32>,
    },
    /// Unbounded text string.
    Text,
    /// Fixed-size binary data.
    Binary,
    /// Variable-size binary large object.
    Blob,
    /// Calendar date (year, month, day).
    Date,
    /// Time of day (hours, minutes, seconds).
    Time,
    /// Timestamp without time zone.
    Timestamp,
    /// Timestamp with time zone.
    TimestampTz,
    /// Universally unique identifier (UUID).
    Uuid,
    /// JSON document.
    Json,
    /// Binary JSON document.
    Jsonb,
    /// Dense vector type: VECTOR(dimension)
    Vector {
        /// Number of dimensions in the vector.
        dimension: u32,
    },
    /// Sparse vector: SPARSE_VECTOR(dimension)
    SparseVector {
        /// Number of dimensions in the sparse vector.
        dimension: u32,
    },
    /// Binary vector: BINARY_VECTOR(dimension)
    BinaryVector {
        /// Number of dimensions in the binary vector.
        dimension: u32,
    },
}

/// ALTER TABLE change types
#[derive(Debug, Clone)]
pub enum AlterTableChange {
    /// ADD COLUMN column_def
    AddColumn(DdlColumnDefinition),
    /// DROP COLUMN column_name
    DropColumn(String),
    /// RENAME COLUMN old_name TO new_name
    RenameColumn {
        /// Current name of the column.
        old_name: String,
        /// New name for the column.
        new_name: String,
    },
    /// RENAME TO new_name: the same table under another name, in the same schema. The
    /// name is [`SqlName`]'s text form, so it keeps its quotes.
    RenameTable {
        /// The table's new name, alone.
        new_name: String,
    },
    /// ALTER COLUMN column_name SET DATA TYPE type
    ChangeType {
        /// Name of the column whose type is being changed.
        column_name: String,
        /// New SQL data type for the column.
        new_type: SqlDataType,
    },
    /// ALTER COLUMN column_name SET NOT NULL / DROP NOT NULL
    SetNullable {
        /// Name of the column to modify.
        column_name: String,
        /// New nullability setting (`true` = allow NULL, `false` = NOT NULL).
        nullable: bool,
    },
    /// ALTER COLUMN column_name SET DEFAULT value / DROP DEFAULT
    SetDefault {
        /// Name of the column to modify.
        column_name: String,
        /// New default value expression, or `None` to drop the default.
        default_value: Option<String>,
    },
    /// COMMENT ON COLUMN column_name IS 'comment'
    SetComment {
        /// Name of the column to annotate.
        column_name: String,
        /// Human-readable description to attach to the column.
        comment: String,
    },
    /// Move column position: FIRST or AFTER another_column
    MoveColumn {
        /// Name of the column to reposition.
        column_name: String,
        /// Target position within the column list.
        position: ColumnPosition,
    },
    /// ADD CONSTRAINT
    AddConstraint {
        /// Optional name for the new constraint.
        constraint_name: Option<String>,
        /// Constraint definition to add.
        constraint: TableConstraint,
    },
    /// DROP CONSTRAINT
    DropConstraint {
        /// Name of the constraint to remove.
        constraint_name: String,
    },
    /// PROMOTE PROPS KEY key TYPE type — promote a high-frequency props key to a typed column.
    /// The column is named `props__<key>` and stored in the next available ID ≥ 100.
    PromotePropsKey {
        key: String,
        column_type: SqlDataType,
        comment: Option<String>,
    },
    /// SET (key = 'value') — table-level option, e.g. `props_auto_promotion = 'enabled'`.
    SetTableOption { key: String, value: String },
}

/// Column position for ALTER TABLE ... MODIFY
#[derive(Debug, Clone)]
pub enum ColumnPosition {
    /// Move column to first position
    First,
    /// Move column after specified column
    After(String),
}

/// Whether a statement may rewrite the rows of a table. The rewrite of rows by an ALTER
/// TABLE belongs to 0.8.1 for the PostgreSQL protocol only (TD-DDL-1): a surface that passes
/// [`RowRewrite::Refused`] gets `0A000` for a statement that would change a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowRewrite {
    /// The statement may rewrite rows.
    Allowed,
    /// A statement that would rewrite a row is refused.
    Refused,
}

/// The live rows of a table after a change was applied to each in memory.
struct FilledRecords {
    /// Every live row, as the statement leaves it.
    rows: Vec<proximadb_records::ProximaRecord>,
    /// Where in `rows` each row the change touched is.
    changed: Vec<usize>,
}

/// The UNIQUE constraints an ALTER TABLE adds, each with the name PostgreSQL gives its index:
/// the constraint's own name, or the table and the columns with `_key`.
fn added_uniques(changes: &[AlterTableChange], table: &str) -> Vec<(String, Vec<String>)> {
    changes
        .iter()
        .filter_map(|change| match change {
            AlterTableChange::AddConstraint {
                constraint_name,
                constraint: TableConstraint::Unique { columns },
            } => Some((
                constraint_name
                    .clone()
                    .unwrap_or_else(|| format!("{table}_{}_key", columns.join("_"))),
                columns.clone(),
            )),
            _ => None,
        })
        .collect()
}

/// A UNIQUE over `columns` holds for `rows`: no two of them hold the same values in those
/// columns (NULL never conflicts, as in SQL). A row's key is the one every write checks a
/// UNIQUE by, `record_unique_tuple`. Else PostgreSQL's `23505` for an index it cannot build.
fn unique_holds(
    rows: &[proximadb_records::ProximaRecord],
    index: &str,
    columns: &[String],
    primary_key: Option<&str>,
) -> Result<()> {
    let mut seen = std::collections::HashSet::new();
    for record in rows {
        let Some(tuple) =
            crate::services::record_store::record_unique_tuple(record, columns, primary_key)
        else {
            continue;
        };
        if !seen.insert(tuple.clone()) {
            return Err(RelationalConstraintViolation::new(
                RelationalConstraintKind::Unique,
                format!(
                    "could not create unique index \"{index}\"\nDETAIL:  Key ({})=({}) is duplicated.",
                    columns.join(", "),
                    tuple.join(", ")
                ),
            )
            .into());
        }
    }
    Ok(())
}

/// Table-level constraint for ALTER TABLE
#[derive(Debug, Clone)]
pub enum TableConstraint {
    /// UNIQUE constraint
    Unique {
        /// Columns that must be unique together.
        columns: Vec<String>,
    },
    /// CHECK constraint
    Check {
        /// SQL boolean expression that each row must satisfy.
        expression: String,
    },
    /// FOREIGN KEY constraint
    ForeignKey {
        /// Columns in this table that form the foreign key.
        columns: Vec<String>,
        /// Referenced table name.
        references_table: String,
        /// Columns in the referenced table.
        references_columns: Vec<String>,
        /// `ON DELETE` referential action, if specified.
        on_delete: Option<proximadb_catalog::ReferentialAction>,
        /// `ON UPDATE` referential action, if specified.
        on_update: Option<proximadb_catalog::ReferentialAction>,
    },
}

/// Index types for CREATE INDEX
#[derive(Debug, Clone)]
pub enum IndexType {
    /// B-tree index (default for scalar columns)
    BTree,
    /// Hash index
    Hash,
    /// Full-text search index
    FullText,
    /// GIN index for JSONB/document projection columns
    Gin,
    /// HNSW vector index (default for vector columns)
    Hnsw {
        /// Maximum number of bi-directional links per node (`M` parameter).
        m: Option<u32>,
        /// Size of the dynamic candidate list during construction.
        ef_construction: Option<u32>,
    },
    /// IVF vector index
    Ivf {
        /// Number of Voronoi cells (inverted lists).
        nlist: Option<u32>,
    },
    /// Product quantization
    Pq {
        /// Number of sub-quantizers.
        m: Option<u32>,
        /// Bits per sub-quantizer code.
        nbits: Option<u32>,
    },
}

/// Result of a DDL operation
#[derive(Debug, Clone)]
pub struct DdlResult {
    /// Was the operation successful?
    pub success: bool,
    /// Number of affected objects (tables, indexes, etc.)
    pub affected_count: u32,
    /// Message describing the result
    pub message: String,
    /// Warnings (if any)
    pub warnings: Vec<String>,
    /// Whether pgwire should provision a collection for the resolved table.
    pub(crate) provision_backing_collection: bool,
    /// The files of dropped tables, being deleted: see [`Self::finished`].
    storage_removals:
        Vec<futures::future::Shared<proximadb_runtime::service_ports::StorageRemoval>>,
}

/// A namespace that is there, and the tables that go with it.
struct NamespaceToDrop {
    catalog: Arc<dyn proximadb_catalog::Catalog>,
    namespace: Vec<String>,
    name: String,
    tables: Vec<proximadb_catalog::TableIdentifier>,
}

/// The schema of the database system that `schema` names: it has no entry in the catalog.
fn system_schema(schema: &[Part]) -> Option<&'static str> {
    let [part] = schema else {
        return None;
    };
    ["information_schema", "pg_catalog"]
        .into_iter()
        .find(|name| part.matches(name))
}

impl DdlResult {
    /// Create a successful DDL result
    pub fn success(message: impl Into<String>) -> Self {
        Self {
            success: true,
            affected_count: 1,
            message: message.into(),
            warnings: Vec::new(),
            provision_backing_collection: false,
            storage_removals: Vec::new(),
        }
    }

    /// Create a result indicating an object already exists
    pub fn already_exists(object_type: &str, name: &str) -> Self {
        Self {
            success: true,
            affected_count: 0,
            message: format!("{} '{}' already exists", object_type, name),
            warnings: Vec::new(),
            provision_backing_collection: false,
            storage_removals: Vec::new(),
        }
    }

    /// Create a result indicating an object was not found
    pub fn not_found(object_type: &str, name: &str) -> Self {
        Self {
            success: true,
            affected_count: 0,
            message: format!("{} '{}' does not exist", object_type, name),
            warnings: Vec::new(),
            provision_backing_collection: false,
            storage_removals: Vec::new(),
        }
    }

    /// Add a warning to this result
    pub fn with_warning(mut self, warning: impl Into<String>) -> Self {
        self.warnings.push(warning.into());
        self
    }

    /// Wait until the files of dropped tables are deleted. The log names what is
    /// left; the client is told that something is, without the storage's URL. A
    /// caller that holds the table's lock releases it first.
    pub async fn finished(mut self) -> Self {
        let mut kept = 0;
        for removal in std::mem::take(&mut self.storage_removals) {
            for left in removal.await {
                error!("a drop left files: {left}");
                kept += 1;
            }
        }
        if kept > 0 {
            self.warnings
                .push("not every file was deleted: the server's log names the rest".to_string());
        }
        self
    }
}

/// DDL Service for executing DDL statements
/// Capability to materialize a table to a Parquet snapshot on object storage (the
/// warehouse publish op behind `ALTER TABLE … MATERIALIZE`).
///
/// Injected into [`DdlService`] so the DDL path can trigger materialization without
/// `DdlService` depending on `DmlService` or an object-store bridge directly. The
/// implementor (boot-wired with a configured warehouse store) scans the table's
/// current rows, writes the snapshot, and flips the catalog layout. Returns the
/// published object-store location.
#[async_trait::async_trait]
pub trait TableMaterializer: Send + Sync {
    /// Materialize `table_name`'s current rows; returns the published location.
    ///
    /// `tenant` is the request/connection tenant (TD-064). It scopes the table
    /// snapshot and the tenant-isolated object prefix; `None` means single-tenant
    /// / embedded mode. Threading it (vs the old hardcoded `None`) is what makes
    /// warehouse materialization tenant-isolated (TD-113).
    ///
    /// `fence` is re-checked immediately before the publication commits (P2.4): a
    /// MATERIALIZE can outlive the write lease it started under, and a displaced
    /// pod must not advance the published snapshot.
    async fn materialize(
        &self,
        table_name: &str,
        tenant: Option<&str>,
        fence: &dyn PublishFence,
    ) -> Result<String>;
}

/// Summary of one operator compaction (`COMPACT TABLE ... [FULL]`), as
/// reported by the engine's `CompactionResult.engine_metrics`. Fields the
/// engine did not report stay `None`.
#[derive(Debug, Clone, serde::Serialize)]
pub struct CompactSummary {
    pub collection_id: String,
    pub full: bool,
    /// The provenance fields, EMBEDDED rather than hand-copied (#2418 review
    /// round 16).
    pub metrics: crate::storage::traits::FullCompactionMetrics,
}

impl CompactSummary {
    /// Map the engine metrics keys written by the SST FULL branch; a plain
    /// (non-full) pass reports none of them.
    pub fn from_result(
        collection_id: &str,
        full: bool,
        result: &crate::storage::traits::CompactionResult,
    ) -> Self {
        // The single extraction point shared with REST and Flight.
        let metrics = result.full_compaction_metrics();
        Self {
            collection_id: collection_id.to_string(),
            full,
            metrics,
        }
    }
}

/// Operator compaction capability for `COMPACT TABLE ... [FULL]`
/// (TD-COMPACT-14). Injected into [`DdlService`] so the DDL path can trigger
/// compaction without depending on the vector engine directly — the same
/// pattern as [`TableMaterializer`].
#[async_trait::async_trait]
pub trait CollectionCompactor: Send + Sync {
    /// Compact `table` (name or id), scoped to `tenant`. `full` requests the
    /// cross-level collapse. Fails when the table does not exist for the
    /// tenant.
    async fn compact(
        &self,
        tenant: Option<&str>,
        table: &str,
        full: bool,
    ) -> Result<CompactSummary>;
}

/// The authority a publisher re-checks immediately before it commits a new
/// snapshot (P2.4 fenced advance). `Err` means this process may no longer
/// publish the table — typically its write lease moved to another pod.
#[async_trait::async_trait]
pub trait PublishFence: Send + Sync {
    async fn check(&self) -> Result<()>;
}

/// No fence: embedded and single-pod deployments, where no other process
/// publishes the table.
pub struct NoPublishFence;

#[async_trait::async_trait]
impl PublishFence for NoPublishFence {
    async fn check(&self) -> Result<()> {
        Ok(())
    }
}

/// The DDL write-lease check as a [`PublishFence`].
struct LeasePublishFence<'a> {
    ddl: &'a DdlService,
    tenant: Option<&'a str>,
    table: &'a str,
}

#[async_trait::async_trait]
impl PublishFence for LeasePublishFence<'_> {
    async fn check(&self) -> Result<()> {
        self.ddl
            .check_lease_for_write(self.tenant, self.table)
            .await
    }
}

pub struct DdlService {
    /// Catalog manager for metadata operations
    catalog_manager: Arc<CatalogManager>,
    /// Optional table materializer. Required for `ALTER TABLE … MATERIALIZE`;
    /// absent for paths without a configured warehouse object store (those get a
    /// clean error when the statement is issued).
    materializer: Option<Arc<dyn TableMaterializer>>,
    /// Optional collection compactor. Required for `COMPACT TABLE`; absent
    /// for paths without the vector engine wired (clean error on use).
    collection_compactor: Option<Arc<dyn CollectionCompactor>>,
    /// Optional rank-profile catalog. Required for `CREATE RANK PROFILE` /
    /// `DROP RANK PROFILE`; absent for embedded paths that never see those
    /// statements.
    rank_profile_store: Option<Arc<dyn crate::services::RankProfileStore>>,
    /// Optional rank-services singleton. When present, `CREATE RANK PROFILE`
    /// also compiles + installs the profile into the live registry so SQL
    /// `RERANK(...)` sees it immediately without waiting for the next boot.
    rank_services: Option<Arc<crate::network::rest::canonical::rank::RankServices>>,
    /// Optional durable function catalog (F5). When present, `CREATE FUNCTION`
    /// persists the definition so it is re-registered after a restart; absent
    /// for embedded/test paths (the in-process registration still happens).
    function_store: Option<Arc<dyn crate::services::FunctionStore>>,
    /// Partition-lease manager for per-collection write authority. When present
    /// (alongside a registry + pod id), collection/table-scoped DDL consults the
    /// lease before executing so writes are split-brain-free. `None` ⇒ inert.
    partition_lease_manager: Option<Arc<crate::cluster::partition_lease::PartitionLeaseManager>>,
    /// Primary-pod registry for write routing; the in-memory fallback consulted
    /// by the lease check (and the authority when no lease manager is attached).
    primary_pod_registry: Option<Arc<crate::cluster::primary_pod_registry::PrimaryPodRegistry>>,
    /// This pod's identity for write-routing comparisons.
    self_pod_id: Option<String>,
    /// Canonical table-record store (shared with DML). When present, `DROP
    /// TABLE` also purges the table's record rows + WAL partition so a table
    /// recreated with the same name starts empty (SQL-row record oids are the
    /// PK text — without the purge the first re-INSERT hits INSERT_CONFLICT,
    /// or scans silently serve the dropped rows). Absent ⇒ warn-only legacy.
    record_store: Option<Arc<dyn crate::services::record_store::TableRecordStore>>,
    /// The collection service. `DROP TABLE` hands it the collection behind the
    /// table, whose files it deletes.
    collections: Option<Arc<dyn proximadb_runtime::CollectionPort>>,
    /// Shared filesystem factory for retiring ProximaDB-owned prefixes (such as
    /// warehouse publications or derived caches) when a table has no backing
    /// collection or is dropped through a catalog surface (ADR-106 D1).
    filesystem_factory: Option<Arc<crate::storage::persistence::filesystem::FilesystemFactory>>,
}

impl DdlService {
    /// Create a new DDL service
    pub fn new(catalog_manager: Arc<CatalogManager>) -> Self {
        Self {
            catalog_manager,
            materializer: None,
            collection_compactor: None,
            rank_profile_store: None,
            rank_services: None,
            function_store: None,
            partition_lease_manager: None,
            primary_pod_registry: None,
            self_pod_id: None,
            record_store: None,
            collections: None,
            filesystem_factory: None,
        }
    }

    /// Attach the collection service, so that `DROP TABLE` deletes the files of
    /// the collection behind the table.
    pub fn with_collections(
        mut self,
        collections: Arc<dyn proximadb_runtime::CollectionPort>,
    ) -> Self {
        self.collections = Some(collections);
        self
    }

    /// Return the provided `DdlService` when wired, else a default instance over
    /// `catalog_manager`. Shared by REST catalog and Iceberg REST states.
    pub fn or_default(
        wired: Option<&Arc<Self>>,
        catalog_manager: &Arc<CatalogManager>,
    ) -> Arc<Self> {
        wired
            .cloned()
            .unwrap_or_else(|| Arc::new(Self::new(Arc::clone(catalog_manager))))
    }

    /// Attach the shared filesystem factory so `DROP TABLE` / `DROP NAMESPACE CASCADE`
    /// retire owned warehouse/derived prefixes on any configured store (local or S3/GCS/Azure).
    pub fn with_filesystem_factory(
        mut self,
        filesystem_factory: Arc<crate::storage::persistence::filesystem::FilesystemFactory>,
    ) -> Self {
        self.filesystem_factory = Some(filesystem_factory);
        self
    }

    /// Mutable variant of [`Self::with_filesystem_factory`] for builders that
    /// attach the filesystem factory after constructing `DdlService`.
    pub fn set_filesystem_factory(
        &mut self,
        filesystem_factory: Arc<crate::storage::persistence::filesystem::FilesystemFactory>,
    ) {
        self.filesystem_factory = Some(filesystem_factory);
    }

    /// Attach the table materializer. Required by `ALTER TABLE … MATERIALIZE`;
    /// callers that don't wire it get a clean error when that statement is issued.
    /// Attach the operator compaction capability (`COMPACT TABLE ...`).
    pub fn with_collection_compactor(mut self, compactor: Arc<dyn CollectionCompactor>) -> Self {
        self.collection_compactor = Some(compactor);
        self
    }

    pub fn with_materializer(mut self, materializer: Arc<dyn TableMaterializer>) -> Self {
        self.materializer = Some(materializer);
        self
    }

    /// Attach the canonical table-record store (the SAME instance DML uses) so
    /// `DROP TABLE` can purge the table's record rows and WAL partition.
    pub fn with_record_store(
        mut self,
        record_store: Arc<dyn crate::services::record_store::TableRecordStore>,
    ) -> Self {
        self.record_store = Some(record_store);
        self
    }

    /// Attach the durable function catalog (F5). When present, every successful
    /// `CREATE FUNCTION` is persisted so it survives a restart (boot re-registers it).
    pub fn with_function_store(mut self, store: Arc<dyn crate::services::FunctionStore>) -> Self {
        self.function_store = Some(store);
        self
    }

    /// Attach the rank-profile catalog. Required by `CREATE RANK PROFILE` /
    /// `DROP RANK PROFILE`; callers that don't wire it will get a clean error
    /// message when those statements are issued.
    pub fn with_rank_profile_store(
        mut self,
        store: Arc<dyn crate::services::RankProfileStore>,
    ) -> Self {
        self.rank_profile_store = Some(store);
        self
    }

    /// Attach the live `RankServices` registry. When present, every
    /// successful `CREATE RANK PROFILE` is compiled + installed into the
    /// in-process registry so SQL `RERANK(...)` picks up the change without
    /// requiring a server restart.
    pub fn with_rank_services(
        mut self,
        services: Arc<crate::network::rest::canonical::rank::RankServices>,
    ) -> Self {
        self.rank_services = Some(services);
        self
    }

    /// Attach the partition-lease manager for per-collection write authority.
    /// When the lease system is on (a future registered gate; none exists yet), the
    /// `SharedServices` composition root attaches this so collection/table-scoped
    /// DDL consults the lease before executing. Inert by default.
    pub fn with_partition_lease_manager(
        mut self,
        manager: Arc<crate::cluster::partition_lease::PartitionLeaseManager>,
    ) -> Self {
        self.partition_lease_manager = Some(manager);
        self
    }

    /// Wire the complete write-lease authority onto an already-assembled DDL
    /// service. Pgwire builds rank/materializer decorators per connection, so a
    /// mutating setter avoids rebuilding the service and dropping those handles.
    pub fn set_write_lease_authority(
        &mut self,
        manager: Arc<crate::cluster::partition_lease::PartitionLeaseManager>,
        registry: Arc<crate::cluster::primary_pod_registry::PrimaryPodRegistry>,
        self_pod_id: String,
    ) {
        self.partition_lease_manager = Some(manager);
        self.primary_pod_registry = Some(registry);
        self.self_pod_id = Some(self_pod_id);
    }

    /// Attach the primary-pod registry used for write-routing decisions.
    pub fn with_primary_pod_registry(
        mut self,
        registry: Arc<crate::cluster::primary_pod_registry::PrimaryPodRegistry>,
    ) -> Self {
        self.primary_pod_registry = Some(registry);
        self
    }

    /// Attach this pod's identity for write-routing comparisons.
    pub fn with_self_pod_id(mut self, pod_id: String) -> Self {
        self.self_pod_id = Some(pod_id);
        self
    }

    /// Consult the write lease before a collection/table-scoped DDL.
    ///
    /// Returns `Ok(())` when the write is allowed, or when lease enforcement is
    /// not wired (registry or pod-id is `None`). The lease manager is optional:
    /// present ⇒ lease acquire/renew; absent ⇒ in-memory registry lookup only.
    /// Returns `Err` naming the target pod when another pod holds authority.
    ///
    /// `SystemCatalog` generation-fences catalog snapshot publication, but it
    /// does not fence external side effects such as a Parquet MATERIALIZE write.
    /// The renewable partition lease is therefore the authority for these
    /// table-scoped operations; the post-operation check detects displacement
    /// before success/catalog-cache publication.
    async fn check_lease_for_write(&self, tenant: Option<&str>, collection_id: &str) -> Result<()> {
        // One lease for one table, however the statement spells it.
        let collection = self
            .catalog_manager
            .collection_name_of(collection_id, tenant)
            .await?;
        self.check_lease_of(tenant, &collection).await
    }

    async fn check_lease_of(
        &self,
        tenant: Option<&str>,
        collection: &CollectionName,
    ) -> Result<()> {
        // The shared write-lease authority (src/services/write_lease.rs): the
        // same logic the live delete publisher consults before its successor
        // CAS (the fence contract's gate 4), extracted so DDL and DML cannot
        // drift on who may publish.
        crate::services::write_lease::WriteLeaseAuthority::new(
            self.partition_lease_manager.clone(),
            self.primary_pod_registry.clone(),
            self.self_pod_id.clone(),
        )
        .check("DDL", tenant, collection)
        .await
    }

    /// Execute a DDL statement
    ///
    /// This is the main entry point for DDL operations. It dispatches to the appropriate
    /// handler based on the statement type.
    /// Execute a DDL statement (single-tenant / unscoped).
    pub async fn execute(&self, statement: DdlStatement) -> Result<DdlResult> {
        self.execute_scoped(statement, None).await
    }

    /// Execute a DDL statement within a tenant scope (TD-064). The tenant
    /// scopes table-targeting DDL (CREATE/DROP/ALTER TABLE, CREATE/DROP INDEX)
    /// and explicit namespace creation onto the same tenant-prefixed catalog
    /// namespace the DML path resolves, so a tenant's CREATE-then-INSERT
    /// address one schema row. `None` ⇒ single-tenant, identical to the legacy
    /// path.
    pub async fn execute_scoped(
        &self,
        statement: DdlStatement,
        tenant: Option<&str>,
    ) -> Result<DdlResult> {
        self.execute_scoped_as(statement, tenant, RowRewrite::Allowed)
            .await
    }

    /// As [`Self::execute_scoped`], and says whether the statement may rewrite the rows of a
    /// table ([`RowRewrite`]).
    pub async fn execute_scoped_as(
        &self,
        statement: DdlStatement,
        tenant: Option<&str>,
        row_rewrite: RowRewrite,
    ) -> Result<DdlResult> {
        match statement {
            DdlStatement::CreateTable {
                table_name,
                columns,
                constraints,
                if_not_exists,
                properties,
            } => {
                self.check_lease_for_write(tenant, &table_name).await?;
                self.create_table(
                    &table_name,
                    columns,
                    constraints,
                    if_not_exists,
                    properties,
                    tenant,
                )
                .await
            }
            DdlStatement::DropTable {
                table_name,
                if_exists,
                purge,
            } => self.drop_table(&table_name, if_exists, purge, tenant).await,
            DdlStatement::AlterTable {
                table_name,
                changes,
            } => {
                self.check_lease_for_write(tenant, &table_name).await?;
                self.alter_table(&table_name, changes, tenant, row_rewrite)
                    .await
            }
            DdlStatement::CompactTable { name, full } => {
                Self::ensure_name_not_internal(&name)?;
                self.check_lease_for_write(tenant, &name).await?;
                let compactor = self.collection_compactor.as_ref().ok_or_else(|| {
                    anyhow!(
                        "COMPACT TABLE requires the vector compaction capability \
                         (no collection compactor is wired)"
                    )
                })?;
                let summary = compactor.compact(tenant, &name, full).await?;
                self.check_lease_for_write(tenant, &name).await?;
                let before = summary
                    .metrics
                    .segments_before
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "?".to_string());
                let after = summary
                    .metrics
                    .segments_after
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "?".to_string());
                // TD-COMPACT-15: measured I/O + why the loop stopped — the
                // provenance an operator needs to trust the message.
                let io_note = match (summary.metrics.bytes_read, summary.metrics.bytes_written) {
                    // Only state a duration that was MEASURED: unwrap_or(0)
                    // printed a fabricated "in 0ms" as provenance whenever a
                    // path set the byte counters but not the clock (now
                    // reachable, since the metrics extractor falls back to the
                    // canonical top-level byte fields).
                    (Some(read), Some(written)) => match summary.metrics.duration_ms {
                        Some(ms) => format!(", {read} read / {written} written in {ms}ms"),
                        None => format!(", {read} read / {written} written"),
                    },
                    _ => String::new(),
                };
                let stop_note = match (&summary.metrics.stop_reason, summary.metrics.reached_target)
                {
                    (Some(reason), _) => format!(" (stopped: {reason})"),
                    (None, Some(false)) => " (stopped before target)".to_string(),
                    _ => String::new(),
                };
                Ok(DdlResult::success(format!(
                    "Compacted table '{name}' (full={full}): {before} -> {after} segments \
                     in {} passes{stop_note}{io_note}",
                    summary.metrics.passes.unwrap_or(0),
                )))
            }
            DdlStatement::MaterializeTable { name } => {
                Self::ensure_name_not_internal(&name)?;
                self.check_lease_for_write(tenant, &name).await?;
                let materializer = self.materializer.as_ref().ok_or_else(|| {
                    anyhow!(
                        "ALTER TABLE … MATERIALIZE requires a configured warehouse object \
                         store (no table materializer is wired)"
                    )
                })?;
                // MATERIALIZE can outlive a lease TTL. The fence is re-checked
                // just before the snapshot commits, so a displaced pod cannot
                // advance it; revalidating after also keeps a takeover during
                // the catalog flip from reporting success.
                let fence = LeasePublishFence {
                    ddl: self,
                    tenant,
                    table: &name,
                };
                let location = materializer.materialize(&name, tenant, &fence).await?;
                self.check_lease_for_write(tenant, &name).await?;
                // TD-OLAP-4: a re-MATERIALIZE republishes the base at this
                // location, so any cached table-OPEN discovery (schema/splits/
                // sizes) for it is now stale — drop it so reads re-discover.
                #[cfg(feature = "datafusion-integration")]
                crate::datafusion::engine_adapters::table_open_cache::invalidate_location(
                    &location,
                );
                Ok(DdlResult::success(format!(
                    "Materialized table '{name}' to '{location}'"
                )))
            }
            DdlStatement::CreateIndex {
                index_name,
                table_name,
                columns,
                index_type,
                if_not_exists,
            } => {
                self.check_lease_for_write(tenant, &table_name).await?;
                let result = self
                    .create_index(
                        &index_name,
                        &table_name,
                        columns,
                        index_type,
                        if_not_exists,
                        tenant,
                    )
                    .await?;
                self.check_lease_for_write(tenant, &table_name).await?;
                Ok(result)
            }
            DdlStatement::DropIndex {
                index_name,
                table_name,
                if_exists,
            } => {
                self.check_lease_for_write(tenant, &table_name).await?;
                let result = self
                    .drop_index(&index_name, &table_name, if_exists, tenant)
                    .await?;
                self.check_lease_for_write(tenant, &table_name).await?;
                Ok(result)
            }
            DdlStatement::CreateNamespace {
                namespace,
                if_not_exists,
                properties,
            } => {
                self.create_namespace(&namespace, if_not_exists, properties, tenant)
                    .await
            }
            DdlStatement::DropNamespace {
                namespaces,
                if_exists,
                cascade,
            } => {
                self.drop_namespaces(&namespaces, if_exists, cascade, tenant)
                    .await
            }
            DdlStatement::CreateCollection {
                collection_name,
                dimension,
                engine,
                if_not_exists,
                properties,
            } => {
                self.create_collection(
                    &collection_name,
                    dimension,
                    engine,
                    if_not_exists,
                    properties,
                    tenant,
                )
                .await
            }
            DdlStatement::CreateRankProfile {
                name,
                spec_toml,
                if_not_exists,
            } => {
                self.create_rank_profile(&name, &spec_toml, if_not_exists)
                    .await
            }
            DdlStatement::CreateFunction {
                name,
                params,
                return_ty,
                body,
                or_replace,
            } => {
                self.create_function(&name, params, return_ty, &body, or_replace)
                    .await
            }
            DdlStatement::DropRankProfile { name, if_exists } => {
                self.drop_rank_profile(&name, if_exists).await
            }
        }
    }

    // ========================
    // Rank Profile Operations
    // ========================

    /// Install (or replace) a rank profile in the durable catalog and the
    /// live `RankServices` registry. Requires both
    /// `with_rank_profile_store(...)` and `with_rank_services(...)` to have
    /// been wired; otherwise returns a clean error so SQL clients see a
    /// readable failure rather than a panic.
    async fn create_rank_profile(
        &self,
        name: &str,
        spec_toml: &str,
        if_not_exists: bool,
    ) -> Result<DdlResult> {
        use proximadb_rank_profile::{CompiledRankProfile, dsl::parse_single};

        let store = self.rank_profile_store.as_ref().ok_or_else(|| {
            anyhow!(
                "CREATE RANK PROFILE: rank-profile catalog is not configured on this DDL service"
            )
        })?;
        let services = self.rank_services.as_ref().ok_or_else(|| {
            anyhow!(
                "CREATE RANK PROFILE: rank-services registry is not configured on this DDL service"
            )
        })?;

        if if_not_exists && store.get(name).await?.is_some() {
            return Ok(DdlResult::already_exists("RANK PROFILE", name));
        }

        // Validate + compile up-front so the operator gets a clear parse /
        // validation error before anything is persisted to the catalog.
        let spec = parse_single(name, spec_toml)
            .map_err(|e| anyhow!("CREATE RANK PROFILE '{}': invalid spec: {}", name, e))?;
        let compiled = CompiledRankProfile::compile(spec, services.blueprint_factory.clone())
            .map_err(|e| {
                // Record the failure for ops dashboards before bubbling up.
                services.record_profile_reload_error(name);
                anyhow!("CREATE RANK PROFILE '{}': compile failed: {}", name, e)
            })?;

        store
            .install(name, spec_toml.to_string(), None, None)
            .await
            .map_err(|e| {
                anyhow!(
                    "CREATE RANK PROFILE '{}': catalog write failed: {}",
                    name,
                    e
                )
            })?;

        services.install_profile(compiled);

        info!(profile = %name, "Created rank profile");
        Ok(DdlResult::success(format!("CREATE RANK PROFILE {}", name)))
    }

    /// Remove a rank profile from the durable catalog and the live
    /// `RankServices` registry.
    async fn drop_rank_profile(&self, name: &str, if_exists: bool) -> Result<DdlResult> {
        let store = self.rank_profile_store.as_ref().ok_or_else(|| {
            anyhow!("DROP RANK PROFILE: rank-profile catalog is not configured on this DDL service")
        })?;

        let removed = store
            .remove(name)
            .await
            .map_err(|e| anyhow!("DROP RANK PROFILE '{}': catalog delete failed: {}", name, e))?;
        if !removed {
            if if_exists {
                return Ok(DdlResult::not_found("RANK PROFILE", name));
            }
            return Err(anyhow!("Rank profile '{}' does not exist", name));
        }

        if let Some(services) = self.rank_services.as_ref() {
            services.profile_registry.remove(name);
        }

        info!(profile = %name, "Dropped rank profile");
        Ok(DdlResult::success(format!("DROP RANK PROFILE {}", name)))
    }

    /// `CREATE [OR REPLACE] FUNCTION` (F5): lower the SQL body to an engine-neutral `Expr`
    /// (parameters as ordinals) and register a SQL-expression-bodied scalar in the shared
    /// function registry, so the user function runs on BOTH engines (Volcano dispatch +
    /// DataFusion `ScalarUDF` adapter) reusing native machinery — not a bespoke interpreter.
    async fn create_function(
        &self,
        name: &str,
        params: Vec<(String, ProximaType)>,
        return_ty: ProximaType,
        body: &str,
        or_replace: bool,
    ) -> Result<DdlResult> {
        let key = name.to_ascii_lowercase();
        if !or_replace
            && proximadb_functions::builtins()
                .lookup_scalar(&key)
                .is_some()
        {
            return Err(anyhow!(
                "function '{name}' already exists (use CREATE OR REPLACE FUNCTION)"
            ));
        }
        let stored = crate::services::StoredFunction {
            name: key.clone(),
            params,
            return_ty,
            body: body.to_string(),
            created_at_ms: proximadb_kernel::time::now_unix_ms(),
        };
        // Register live (this also validates the body via the shared frontend lowering) ...
        crate::services::function_store::register_stored_function(&stored)
            .map_err(|e| anyhow!("CREATE FUNCTION {name}: {e}"))?;
        // ... and persist to the durable catalog when one is configured, so it survives a
        // restart (boot recovery replays the catalog through `register_stored_function`).
        if let Some(store) = &self.function_store {
            store
                .put(stored)
                .await
                .map_err(|e| anyhow!("CREATE FUNCTION {name}: persisting to catalog: {e}"))?;
        }
        info!(function = %name, "Created SQL function");
        Ok(DdlResult::success(format!("Function '{name}' created")))
    }

    // ========================
    // Table Operations
    // ========================

    /// Create a new table with the given columns and properties in the catalog.
    async fn create_table(
        &self,
        table_name: &str,
        columns: Vec<DdlColumnDefinition>,
        constraints: Vec<TableConstraint>,
        if_not_exists: bool,
        properties: HashMap<String, String>,
        tenant: Option<&str>,
    ) -> Result<DdlResult> {
        // TD-METERDIR-1 step 14: on a multi-tenant server a table is created
        // only for a request that learned its tenant. The tenant is the row's
        // namespace (`resolve_table_scoped`); no owner is written.
        self.catalog_manager
            .require_resolved_tenant(tenant, &format!("table '{table_name}'"))?;
        let resolved = self
            .catalog_manager
            .resolve_table_scoped(table_name, tenant)
            .await;
        // The name is held by an entry this tenant may not see: creating it is
        // refused exactly as for a name that already exists.
        if let Err(error) = &resolved
            && proximadb_catalog::TableNotVisible::is(error)
        {
            if if_not_exists {
                return Ok(DdlResult::already_exists("Table", table_name));
            }
            return Err(Self::table_is_taken(table_name));
        }
        let (catalog, table_id) = resolved?;
        Self::ensure_not_internal_graph_namespace(&table_id.namespace)?;

        // Check if table exists
        if catalog.table_exists(&table_id).await? {
            if if_not_exists {
                let schema = catalog.get_table(&table_id).await?;
                let mut result = DdlResult::already_exists("Table", table_name);
                result.provision_backing_collection = !is_catalog_only_external_table(&schema);
                return Ok(result);
            } else {
                return Err(Self::table_is_taken(table_name));
            }
        }

        // `CREATE TABLE IF NOT EXISTS` of a table that is there is answered above, before
        // the column list is read, as PostgreSQL does. A table that is made is refused an
        // option that would be dropped.
        for column in &columns {
            if let Some(option) = &column.unsupported_option {
                return Err(RelationalConstraintViolation::new(
                    RelationalConstraintKind::FeatureNotSupported,
                    format!(
                        "column \"{}\": {option} is not supported on a column",
                        column.name
                    ),
                )
                .into());
            }
        }

        // Build catalog schema
        let mut schema =
            self.build_catalog_schema(&table_id.name, columns, constraints, properties)?;
        let declared = schema.relational_capabilities.constraints.iter_mut();
        self.bind_references(declared.collect(), tenant, Some(&table_id))
            .await?;
        let provision_backing_collection = !is_catalog_only_external_table(&schema);

        Self::ensure_schema_of(catalog.as_ref(), &table_id, tenant).await?;

        // Create the table
        catalog.create_table(&table_id, schema).await?;

        info!(table = %table_name, "Created table");
        let mut result = DdlResult::success(format!("Created table '{}'", table_name));
        result.provision_backing_collection = provision_backing_collection;
        Ok(result)
    }

    /// `ALTER TABLE … RENAME TO new_name`: the same table under another name, in the same
    /// schema. Its rows, indexes and constraints stay; the entry's name changes, and
    /// with it the name of the collection behind the table.
    async fn rename_table(
        &self,
        catalog: &Arc<dyn proximadb_catalog::Catalog>,
        table_id: &proximadb_catalog::TableIdentifier,
        table_name: &str,
        new_name: &str,
        tenant: Option<&str>,
    ) -> Result<DdlResult> {
        let new = SqlName::parse(new_name)?;
        if new.parts().len() != 1 {
            return Err(RelationalConstraintViolation::new(
                RelationalConstraintKind::SyntaxError,
                format!("improper relation name \"{}\"", new_name.replace('"', "")),
            )
            .into());
        }
        let spelled = |name: &str| name.replace('"', "");
        let mut to = table_id.clone();
        to.name = new.table().text.clone();
        if to == *table_id {
            // PostgreSQL renames a table to the name it has with success.
            return Ok(DdlResult::success(format!(
                "Table '{}' is already named '{}'",
                spelled(table_name),
                to.name
            )));
        }
        // The new name is not another table's in this schema, whichever way that table's
        // name is written: an unquoted name stands for one in another case too.
        let mut taken: Option<String> = None;
        for other in Self::tables_in(catalog.as_ref(), &table_id.namespace).await? {
            if other.name != table_id.name && new.table().matches(&other.name) {
                taken = Some(other.name.clone());
                break;
            }
        }
        if let Some(taken) = taken {
            return Err(Self::table_is_taken(&taken));
        }
        let mut replacement = catalog.get_table(table_id).await?;
        replacement.name = to.name.clone();
        // A table made over pgwire has a collection of its own, and its entry is
        // that collection's. A drop, and every other read by the collection's name,
        // finds the entry under its new key only while the two names agree: the
        // collection is named as the table is, below the tenant.
        if replacement.properties.contains_key("collection.id") {
            let name = SqlName::of_collection(&to, CatalogManager::own_tenant(tenant))?;
            replacement
                .properties
                .insert("collection.name".to_string(), name.to_string());
        }
        catalog
            .rename_table_with_schema(table_id, &to, Some(replacement))
            .await?;
        // A plan cached under either name is about a name that changed.
        if let Some(tenant_id) = table_id.namespace.first() {
            let registry = crate::catalog::CorpusVersionRegistry::global();
            registry.bump(tenant_id, &table_id.name).await;
            registry.bump(tenant_id, &to.name).await;
        }
        info!(table = %table_name, new_name = %to.name, "Renamed table");
        Ok(DdlResult::success(format!(
            "Renamed table '{}' to '{}'",
            spelled(table_name),
            to.name
        )))
    }

    /// Drop a table from the catalog, optionally purging its data.
    async fn drop_table(
        &self,
        table_name: &str,
        if_exists: bool,
        purge: bool,
        tenant: Option<&str>,
    ) -> Result<DdlResult> {
        let manager = &self.catalog_manager;
        let resolved = manager.resolve_table_scoped(table_name, tenant).await;
        // An entry this tenant may not see is answered exactly as a missing one.
        if let Err(error) = &resolved
            && proximadb_catalog::TableNotVisible::is(error)
            && if_exists
        {
            return Ok(DdlResult::not_found("Table", table_name));
        }
        let (catalog, table_id) = resolved?;
        Self::ensure_not_internal_graph_namespace(&table_id.namespace)?;

        // Check if table exists
        if !catalog.table_exists(&table_id).await? {
            if if_exists {
                return Ok(DdlResult::not_found("Table", table_name));
            } else {
                return Err(anyhow!("Table '{}' does not exist", table_name));
            }
        }

        self.drop_entry(&catalog, &table_id, purge, tenant).await
    }

    async fn check_drop_lease(
        &self,
        table_id: &proximadb_catalog::TableIdentifier,
        tenant: Option<&str>,
    ) -> Result<()> {
        let own = CatalogManager::own_tenant(tenant);
        let collection = CollectionName::of_table(table_id, own)?;
        self.check_lease_of(Some(own), &collection).await
    }

    /// Drop one catalog table through the unified ADR-106 D1 coordinator.
    ///
    /// Shared by SQL `DROP TABLE`, Catalog REST `DELETE /api/v2/catalogs/{catalog}/tables/{table}`,
    /// and Iceberg REST `DELETE /iceberg/v1/namespaces/{ns}/tables/{table}`.
    /// Returns `(false, DdlResult::not_found(...))` when the table does not exist.
    pub async fn drop_catalog_table(
        &self,
        catalog: &Arc<dyn proximadb_catalog::Catalog>,
        table_id: &proximadb_catalog::TableIdentifier,
        purge: bool,
        tenant: Option<&str>,
    ) -> Result<(bool, DdlResult)> {
        self.drop_catalog_table_as_read(catalog, table_id, None, purge, tenant)
            .await
    }

    /// Variant of [`Self::drop_catalog_table`] that pins `expected_object_id`
    /// when the caller pre-resolved the table schema (closing the TOCTOU window
    /// if the table is dropped and recreated before the drop commits).
    pub async fn drop_catalog_table_as_read(
        &self,
        catalog: &Arc<dyn proximadb_catalog::Catalog>,
        table_id: &proximadb_catalog::TableIdentifier,
        expected_object_id: Option<u64>,
        purge: bool,
        tenant: Option<&str>,
    ) -> Result<(bool, DdlResult)> {
        Self::ensure_not_internal_graph_namespace(&table_id.namespace)?;
        if !catalog.table_exists(table_id).await? {
            return Ok((false, DdlResult::not_found("Table", &table_id.name)));
        }
        // Mirror `drop_catalog_namespace`: when an operator REST surface omits
        // an explicit tenant, derive it from the default catalog's leading
        // namespace segment (or the external namespace's `tenant_id`) so write
        // leases, record-tier purges, and billing stay tenant-scoped.
        let derived_tenant = if tenant.is_none() {
            let own = self.catalog_manager.default_catalog().await?;
            if Arc::ptr_eq(&own, catalog) {
                table_id.namespace.first().cloned()
            } else {
                catalog
                    .get_namespace(&table_id.namespace)
                    .await
                    .ok()
                    .and_then(|ns| ns.tenant_id)
            }
        } else {
            None
        };
        let effective_tenant = tenant.or(derived_tenant.as_deref());
        let result = self
            .drop_entry_with_expected_id(
                catalog,
                table_id,
                expected_object_id,
                purge,
                effective_tenant,
            )
            .await?;
        Ok((true, result))
    }

    /// Spawn detached prefix retirement for non-collection tables (e.g.
    /// materialized warehouse publications or derived prefixes) inside
    /// `io_trace` billing scope using the shared `src/storage/retirement`
    /// primitive.
    async fn spawn_owned_prefix_retirement(
        &self,
        table_name: &str,
        prefixes: Vec<String>,
        owner: Option<String>,
        tenant: Option<&str>,
    ) -> Result<proximadb_runtime::service_ports::StorageRemoval> {
        let filesystem_factory = match &self.filesystem_factory {
            Some(factory) => Arc::clone(factory),
            None => Arc::new(
                crate::storage::persistence::filesystem::FilesystemFactory::create_default()
                    .await?,
            ),
        };
        let table_name = table_name.to_string();
        let tenant_key = tenant.map(str::to_string);
        let handle = tokio::spawn(async move {
            // Post-commit metadata corpus-version bump inside the detached task
            // so a client disconnect cannot skip cache invalidation.
            let version_tenant = tenant_key
                .as_deref()
                .or(owner.as_deref())
                .unwrap_or(proximadb_catalog::DEFAULT_CORPUS_VERSION_TENANT);
            let _ = crate::catalog::CorpusVersionRegistry::global()
                .bump(version_tenant, &table_name)
                .await;

            crate::storage::retirement::retire_dropped_prefixes_scoped(
                filesystem_factory,
                prefixes,
                owner,
            )
            .await
        });
        Ok(Box::pin(async move {
            match handle.await {
                Ok(failures) => failures,
                Err(error) => vec![format!("the removal of the table's files stopped: {error}")],
            }
        }))
    }

    /// Remove one table's entry, its rows, and every ProximaDB-owned storage
    /// prefix decided by [`proximadb_catalog::decide_drop`] (ADR-106 D1 & D3).
    async fn drop_entry(
        &self,
        catalog: &Arc<dyn proximadb_catalog::Catalog>,
        table_id: &proximadb_catalog::TableIdentifier,
        purge: bool,
        tenant: Option<&str>,
    ) -> Result<DdlResult> {
        self.drop_entry_with_expected_id(catalog, table_id, None, purge, tenant)
            .await
    }

    async fn drop_entry_with_expected_id(
        &self,
        catalog: &Arc<dyn proximadb_catalog::Catalog>,
        table_id: &proximadb_catalog::TableIdentifier,
        expected_object_id: Option<u64>,
        purge: bool,
        tenant: Option<&str>,
    ) -> Result<DdlResult> {
        let table_name = table_id.name.as_str();
        // Every drop of a table comes through here: none passes the write lease by.
        self.check_drop_lease(table_id, tenant).await?;
        // Read BEFORE the catalog drop: the drop policy and record purge key
        // off the schema's stable identity, authority modes, and owned prefixes.
        let dropped_schema = catalog.get_table(table_id).await?;
        if let Some(expected) = expected_object_id {
            anyhow::ensure!(
                dropped_schema.object_id == Some(expected),
                "Table '{table_name}' was dropped or replaced meanwhile"
            );
        }
        // The properties of another catalog's table are its client's: whatever
        // they say, they name no collection or prefix owned by this server.
        let kind = catalog.catalog_type();
        let own = Arc::ptr_eq(catalog, &self.catalog_manager.default_catalog().await?)
            && (kind == "native" || kind.starts_with("oltp"));
        let decision = proximadb_catalog::decide_drop(&dropped_schema, own, purge);
        let collection = if own {
            crate::storage::metadata::collection_mapping::collection_from_catalog_schema(
                table_id,
                &dropped_schema,
            )?
        } else {
            None
        };

        let mut result = DdlResult::success(format!("Dropped table '{}'", table_name));
        if let (Some(collection), Some(collections)) = (&collection, &self.collections) {
            let removal = collections.drop_as_read(collection).await?;
            result
                .storage_removals
                .push(futures::FutureExt::shared(removal));
        } else {
            // No purge is passed on to the catalog backend: deletion is driven
            // solely by `decision.delete_prefixes`.
            anyhow::ensure!(
                catalog
                    .drop_table_as_read(table_id, dropped_schema.object_id)
                    .await?,
                "Table '{table_name}' was dropped or replaced meanwhile"
            );
            let delete_prefixes: Vec<String> = decision
                .delete_prefixes
                .iter()
                .map(|p| p.prefix.clone())
                .collect();
            if !delete_prefixes.is_empty() {
                let owner = match proximadb_tenant::collection_entry_owner(
                    dropped_schema.properties.get("owner").map(String::as_str),
                    dropped_schema.properties.get("tags").map(String::as_str),
                ) {
                    proximadb_tenant::CollectionOwner::Tenant(t) => Some(t),
                    _ => tenant.map(str::to_string),
                };
                let removal = self
                    .spawn_owned_prefix_retirement(table_name, delete_prefixes, owner, tenant)
                    .await?;
                result
                    .storage_removals
                    .push(futures::FutureExt::shared(removal));
            } else if let Some(collection) = &collection {
                error!(table = %table_name, collection = %collection.id, "no collection service: the files of a dropped table stay");
                result = result.with_warning(format!(
                    "not deleted: the files of collection {}",
                    collection.id
                ));
            }
        }
        if !own {
            result = result.with_warning(format!(
                "not deleted: files of catalog '{}' belong to another system",
                catalog.name()
            ));
        } else {
            for warning in decision.summary_warnings {
                info!(table = %table_name, "{warning}");
                result = result.with_warning(warning);
            }
        }

        // TD-CONV-2: purge the record tier so a table recreated with the same
        // name starts empty. Best-effort — the catalog drop already committed;
        // stores without drop support warn (trait default).
        //
        // TD-USUB-1: this purge now also DELETES a spilled partition's durable
        // objects, which changes what a failure here costs. It is no longer only
        // "a recreated table may see dropped rows" — it is objects left in the
        // bucket that nothing references, billing the tenant, after a statement
        // that reported success.
        //
        // Still not fatal, and deliberately so: the catalog drop above has already
        // committed, so returning an error would report failure for a table that
        // IS gone and send the client into a retry that finds nothing. What the
        // failure must not be is invisible — hence `error!` plus a counter an
        // operator can alert on (the TD-USUB-9 pattern). Guaranteed cleanup needs
        // an orphan reaper, which is recorded on TD-USUB-1 rather than faked here.
        if let Some(record_store) = &self.record_store
            && let Err(e) = record_store
                .drop_table_records(
                    &dropped_schema,
                    tenant
                        .map(crate::storage::tenant::context::TenantContext::for_tenant_id)
                        .as_ref(),
                )
                .await
        {
            if let Some(counter) = RECORD_PURGE_FAILURES.as_ref() {
                counter.inc();
            }
            error!(
                table = %table_name,
                error = %e,
                "record-tier purge after DROP TABLE failed: a recreated table may see dropped rows, \
                 and any spilled segment objects are now orphaned (no catalog entry references \
                 them, so nothing will retry this)"
            );
        }

        info!(table = %table_name, purge = purge, "Dropped table");
        Ok(result)
    }

    /// Every live row of the table, as the record store holds it. Empty without a record
    /// store. `vectors` says whether each row's vectors are read with it.
    async fn live_records(
        &self,
        schema: &proximadb_catalog::CatalogTableSchema,
        table_id: &str,
        vectors: bool,
        tenant: Option<&str>,
    ) -> Result<Vec<proximadb_records::ProximaRecord>> {
        use crate::services::record_store::TableRecordScanRequest;
        let Some(store) = &self.record_store else {
            return Ok(Vec::new());
        };
        let tenant_context =
            tenant.map(crate::storage::tenant::context::TenantContext::for_tenant_id);
        let records = store
            .scan_records(
                schema,
                TableRecordScanRequest {
                    filter: None,
                    table_id: table_id.to_string(),
                    limit: None,
                    include_vector: vectors,
                    include_props: true,
                },
                tenant_context.as_ref(),
                #[cfg(feature = "abac-policy")]
                &proximadb_abac::ReadContext::system(
                    proximadb_abac::SystemReadReason::Compaction,
                    "ddl::live_records",
                ),
            )
            .await?;
        let now_ns = chrono::Utc::now().timestamp_nanos_opt().unwrap_or(i64::MAX);
        Ok(records
            .into_iter()
            .filter(|record| !record.is_dead(now_ns))
            .collect())
    }

    /// The live rows of the table with a change applied to each, in memory: nothing is
    /// written. Every live row loses its value of each column of `reset`, or gets the
    /// column's DEFAULT. `rows` holds them all as the statement leaves them.
    async fn filled_records(
        &self,
        schema: &proximadb_catalog::CatalogTableSchema,
        table_id: &str,
        reset: &column_default::ColumnReset,
        tenant: Option<&str>,
    ) -> Result<FilledRecords> {
        let mut rows = self.live_records(schema, table_id, true, tenant).await?;
        let now_ns = chrono::Utc::now().timestamp_nanos_opt().unwrap_or(i64::MAX);
        let mut changed = Vec::new();
        for (at, record) in rows.iter_mut().enumerate() {
            if reset.apply(record)? {
                record.record_version = record.record_version.saturating_add(1);
                record.updated_at_ns = now_ns;
                changed.push(at);
            }
        }
        Ok(FilledRecords { rows, changed })
    }

    /// Write each changed row as an Update through the record store, in chunks. Returns the
    /// number of rows rewritten.
    async fn write_changed_records(
        &self,
        schema: &proximadb_catalog::CatalogTableSchema,
        what: &str,
        records: &FilledRecords,
        tenant: Option<&str>,
    ) -> Result<usize> {
        use crate::services::record_store::{TableRecordMutation, TableRecordMutationKind};
        let Some(store) = &self.record_store else {
            return Ok(0);
        };
        let tenant_context =
            tenant.map(crate::storage::tenant::context::TenantContext::for_tenant_id);
        for chunk in records.changed.chunks(512) {
            let mutations: Vec<_> = chunk
                .iter()
                .map(|at| {
                    TableRecordMutation::new(
                        TableRecordMutationKind::Update,
                        records.rows[*at].clone(),
                    )
                })
                .collect();
            let result = store
                .write_mutations(schema, mutations, tenant_context.as_ref())
                .await?;
            if !result.success {
                return Err(anyhow!(
                    "rewriting {} of table '{}' failed: {}",
                    what,
                    schema.name,
                    result.errors.first().cloned().unwrap_or_default()
                ));
            }
        }
        let rewritten = records.changed.len();
        if rewritten > 0 {
            info!(table = %schema.name, rows = rewritten, columns = %what, "rewrote column values");
        }
        Ok(rewritten)
    }

    /// Every live row loses its value of each column of `reset`, or gets the column's DEFAULT
    /// (TD-DML-3). Returns the number of rows rewritten.
    async fn reset_column_values(
        &self,
        schema: &proximadb_catalog::CatalogTableSchema,
        table_id: &str,
        reset: &column_default::ColumnReset,
        tenant: Option<&str>,
    ) -> Result<usize> {
        let records = self.filled_records(schema, table_id, reset, tenant).await?;
        let names: Vec<_> = reset.columns().iter().map(|c| c.name.as_str()).collect();
        self.write_changed_records(schema, &names.join(", "), &records, tenant)
            .await
    }

    /// The catalog and the identifier of the table a statement names. A table of an internal
    /// graph namespace, or one that is not there, refuses the statement.
    async fn named_table(
        &self,
        table_name: &str,
        tenant: Option<&str>,
    ) -> Result<(
        std::sync::Arc<dyn proximadb_catalog::Catalog>,
        proximadb_catalog::TableIdentifier,
    )> {
        let (catalog, table_id) = self
            .catalog_manager
            .resolve_table_scoped(table_name, tenant)
            .await?;
        Self::ensure_not_internal_graph_namespace(&table_id.namespace)?;
        if !catalog.table_exists(&table_id).await? {
            return Err(anyhow!(
                "Table '{}' does not exist",
                table_name.replace('"', "")
            ));
        }
        Ok((catalog, table_id))
    }

    /// Holds off the record API's writes of a table whose rows a statement rewrites. The
    /// SQL writes wait for the table's operation lock, which the caller holds.
    async fn hold_row_writes(
        &self,
        schema: &proximadb_catalog::CatalogTableSchema,
        rewrites: bool,
    ) -> Result<crate::services::record_store::RowWritesHeld> {
        match &self.record_store {
            Some(store) if rewrites => store.hold_row_writes(schema).await,
            _ => Ok(None),
        }
    }

    /// Apply schema evolution changes (add/drop columns, rename, etc.) to an existing table.
    async fn alter_table(
        &self,
        table_name: &str,
        changes: Vec<AlterTableChange>,
        tenant: Option<&str>,
        row_rewrite: RowRewrite,
    ) -> Result<DdlResult> {
        let (catalog, table_id) = self.named_table(table_name, tenant).await?;
        let schema = catalog.get_table(&table_id).await?;
        if schema.storage_layouts.iter().any(is_pinned_external_layout) {
            return Err(anyhow!(
                "Pinned external table '{}' is read-only",
                table_name
            ));
        }

        // RENAME TO is a statement of its own, as in PostgreSQL.
        if let Some(new_name) = changes.iter().find_map(|change| match change {
            AlterTableChange::RenameTable { new_name } => Some(new_name),
            _ => None,
        }) {
            if changes.len() != 1 {
                return Err(RelationalConstraintViolation::new(
                    RelationalConstraintKind::SyntaxError,
                    "RENAME TO cannot be combined with other actions".to_string(),
                )
                .into());
            }
            return self
                .rename_table(&catalog, &table_id, table_name, new_name, tenant)
                .await;
        }

        // TD-DML-3: a dropped column's values must never come back. Rows keep
        // a column's value as a prop keyed by its name, so (a) before a column
        // is ADDed, any prop of that name on existing rows is a stale value of
        // an earlier, dropped column — remove it first: a pre-existing row reads
        // the new column's DEFAULT, else NULL, as in PostgreSQL; (b) after a DROP, the
        // dropped values are purged so they are not retained. (a) is the
        // correctness guarantee and fails the ALTER if it cannot complete;
        // (b) is retention hygiene and is logged, not fatal (the catalog
        // change has committed).
        // A column the statement drops and adds again is one it adds: its old values go
        // with the fill below, and it is not purged afterwards.
        let added_names: Vec<String> = changes
            .iter()
            .filter_map(|change| match change {
                AlterTableChange::AddColumn(column) => Some(column.name.clone()),
                _ => None,
            })
            .collect();
        let dropped: Vec<String> = changes
            .iter()
            .filter_map(|change| match change {
                AlterTableChange::DropColumn(name) if !added_names.contains(name) => {
                    Some(name.clone())
                }
                _ => None,
            })
            .collect();
        // An added column is filled and a dropped one purged by reading the rows and
        // writing them back: a write in between would be lost, so from here to the end of
        // the statement none is taken.
        let rewrites = !(added_names.is_empty() && dropped.is_empty());
        let _writes_held = self.hold_row_writes(&schema, rewrites).await?;
        // The DEFAULTs the statement declares, each for the column it names.
        let defaults: Vec<(String, String)> = changes
            .iter()
            .filter_map(|change| match change {
                AlterTableChange::AddColumn(column) => column
                    .default_value
                    .as_ref()
                    .map(|text| (column.name.clone(), text.clone())),
                AlterTableChange::SetDefault {
                    column_name,
                    default_value,
                } => default_value
                    .as_ref()
                    .map(|text| (column_name.clone(), text.clone())),
                _ => None,
            })
            .collect();
        // A change that is refused rewrites nothing: the schema the statement makes is
        // built on a copy first, with the function that applies it for real.
        let uniques = added_uniques(&changes, &schema.name);
        let mut evolution = self.build_schema_evolution(changes)?;
        let declared = evolution
            .changes
            .iter_mut()
            .filter_map(|change| match change {
                SchemaChange::AddConstraint { constraint, .. } => Some(constraint),
                _ => None,
            });
        self.bind_references(declared.collect(), tenant, None)
            .await?;
        let evolved = proximadb_catalog::schema::apply_evolution(&schema, &evolution)?;
        // A DEFAULT is read against the schema the statement makes: a SET DEFAULT is
        // taken with the TYPE the same statement gives the column.
        for (name, text) in &defaults {
            if let Some(column) = evolved.columns.iter().find(|column| &column.name == name) {
                column_default::check(column, text)?;
            }
        }
        // Each added column's DEFAULT fills the rows, read from the column as every later
        // statement sees them. The rows are filled in memory first: nothing is written before
        // the statement is known to go through.
        let filled = if added_names.is_empty() {
            None
        } else {
            Some(
                self.filled_records(
                    &evolved,
                    &table_id.name,
                    &column_default::ColumnReset::of(
                        evolved
                            .columns
                            .iter()
                            .filter(|column| added_names.contains(&column.name))
                            .cloned(),
                    ),
                    tenant,
                )
                .await?,
            )
        };
        // A surface that does not rewrite rows refuses a statement that would change one
        // (TD-DDL-1).
        if row_rewrite == RowRewrite::Refused
            && filled
                .as_ref()
                .is_some_and(|filled| !filled.changed.is_empty())
        {
            return Err(RelationalConstraintViolation::new(
                RelationalConstraintKind::FeatureNotSupported,
                format!(
                    "ALTER TABLE would rewrite the rows of table '{table_name}': not supported \
                     over REST and gRPC yet (TD-DDL-1); run the statement over the \
                     PostgreSQL protocol"
                ),
            )
            .into());
        }
        // A UNIQUE the statement adds must hold for the rows as the statement leaves them.
        // PostgreSQL refuses with 23505 and changes nothing.
        if !uniques.is_empty() {
            let primary_key = crate::services::record_store::schema_oid_key_column(&schema);
            let read;
            let rows = match &filled {
                Some(filled) => &filled.rows,
                None => {
                    read = self
                        .live_records(&schema, &table_id.name, false, tenant)
                        .await?;
                    &read
                }
            };
            for (name, columns) in &uniques {
                unique_holds(rows, name, columns, primary_key.as_deref())?;
            }
        }
        // The rows are written, then the definition changes.
        if let Some(records) = &filled {
            let names: Vec<_> = added_names.iter().map(String::as_str).collect();
            self.write_changed_records(&evolved, &names.join(", "), records, tenant)
                .await?;
        }

        // Apply evolution
        catalog.evolve_schema(&table_id, evolution).await?;

        if !dropped.is_empty() {
            let schema = catalog.get_table(&table_id).await?;
            let reset = column_default::ColumnReset::of(
                dropped
                    .into_iter()
                    .map(|name| CatalogColumn::new(0, name, ProximaType::String)),
            );
            if let Err(e) = self
                .reset_column_values(&schema, &table_id.name, &reset, tenant)
                .await
            {
                error!(
                    table = %table_name,
                    error = %e,
                    "purging dropped column values failed; they are retained until the column \
                     name is re-added (which purges them first)"
                );
            }
        }

        // Bump corpus_version: a schema change definitionally
        // invalidates cached plans — predicate types may shift,
        // new columns add predicate surface, dropped columns
        // invalidate predicates against them. Same tenant-extraction
        // convention as create_index/drop_index (namespace[0]).
        if let Some(tenant_id) = table_id.namespace.first() {
            let version = crate::catalog::CorpusVersionRegistry::global()
                .bump(tenant_id, &table_id.name)
                .await;
            tracing::debug!(
                table = %table_name,
                tenant = %tenant_id,
                version,
                "🔄 corpus_version bumped after evolve_schema"
            );
        }

        info!(table = %table_name, "Altered table");
        Ok(DdlResult::success(format!(
            "Altered table '{}'",
            table_name
        )))
    }

    // ========================
    // Index Operations
    // ========================

    /// Create a new index on the specified table columns with the given type.
    async fn create_index(
        &self,
        index_name: &str,
        table_name: &str,
        columns: Vec<String>,
        index_type: IndexType,
        if_not_exists: bool,
        tenant: Option<&str>,
    ) -> Result<DdlResult> {
        let (catalog, table_id) = self.named_table(table_name, tenant).await?;

        // Check if index already exists
        let existing_indexes = catalog.list_indexes(&table_id).await?;
        if existing_indexes.iter().any(|idx| idx.name == index_name) {
            if if_not_exists {
                return Ok(DdlResult::already_exists("Index", index_name));
            } else {
                return Err(anyhow!(
                    "Index '{}' already exists on table '{}'",
                    index_name,
                    table_name
                ));
            }
        }

        // Convert index type
        let catalog_index_type = self.convert_index_type(&index_type);

        // Build index with properties
        let mut index = CatalogIndex::new(index_name.to_string(), columns, catalog_index_type);
        index.properties = self.get_index_properties(&index_type);

        // Create the index
        catalog.create_index(&table_id, index).await?;

        // Bump corpus_version: a new index changes which routes the
        // planner can pick (e.g. an HNSW index unlocks a different
        // route choice than the lexical-only path). Extract tenant
        // from namespace[0] per the catalog convention (tenant_id is
        // the first namespace segment in multi-tenant tables); skip
        // when the table isn't tenant-scoped.
        if let Some(tenant_id) = table_id.namespace.first() {
            let version = crate::catalog::CorpusVersionRegistry::global()
                .bump(tenant_id, &table_id.name)
                .await;
            tracing::debug!(
                index = %index_name,
                table = %table_name,
                tenant = %tenant_id,
                version,
                "🔄 corpus_version bumped after create_index"
            );
        }

        info!(index = %index_name, table = %table_name, "Created index");
        Ok(DdlResult::success(format!(
            "Created index '{}' on table '{}'",
            index_name, table_name
        )))
    }

    /// Remove an existing index from the specified table.
    async fn drop_index(
        &self,
        index_name: &str,
        table_name: &str,
        if_exists: bool,
        tenant: Option<&str>,
    ) -> Result<DdlResult> {
        let (catalog, table_id) = self
            .catalog_manager
            .resolve_table_scoped(table_name, tenant)
            .await?;
        Self::ensure_not_internal_graph_namespace(&table_id.namespace)?;

        // Check if table exists
        if !catalog.table_exists(&table_id).await? {
            return Err(anyhow!("Table '{}' does not exist", table_name));
        }

        // Check if index exists
        let existing_indexes = catalog.list_indexes(&table_id).await?;
        if !existing_indexes.iter().any(|idx| idx.name == index_name) {
            if if_exists {
                return Ok(DdlResult::not_found("Index", index_name));
            } else {
                return Err(anyhow!(
                    "Index '{}' does not exist on table '{}'",
                    index_name,
                    table_name
                ));
            }
        }

        // Drop the index
        catalog.drop_index(&table_id, index_name).await?;

        // Bump corpus_version — dropping an index changes the
        // available routes (FullPrecisionGraph → forced when the
        // quantized index is gone, etc.). Same tenant-extraction
        // convention as create_index.
        if let Some(tenant_id) = table_id.namespace.first() {
            let version = crate::catalog::CorpusVersionRegistry::global()
                .bump(tenant_id, &table_id.name)
                .await;
            tracing::debug!(
                index = %index_name,
                table = %table_name,
                tenant = %tenant_id,
                version,
                "🔄 corpus_version bumped after drop_index"
            );
        }

        info!(index = %index_name, table = %table_name, "Dropped index");
        Ok(DdlResult::success(format!(
            "Dropped index '{}' from table '{}'",
            index_name, table_name
        )))
    }

    // ========================
    // Namespace Operations
    // ========================

    fn ensure_not_internal_graph_namespace(namespace: &[String]) -> Result<()> {
        if proximadb_catalog::is_internal_graph_namespace(namespace) {
            anyhow::bail!(
                "namespace '{}' is reserved for internal system metadata and cannot be modified via DDL",
                namespace.join(".")
            );
        }
        Ok(())
    }

    /// The reserved-level check for a statement that carries a name: on its parts, so
    /// that a quoted level is the level it names.
    fn ensure_name_not_internal(name: &str) -> Result<()> {
        let name = proximadb_catalog::sql_name::SqlName::parse(name)?;
        let levels: Vec<String> = name.parts().iter().map(|part| part.text.clone()).collect();
        Self::ensure_not_internal_graph_namespace(&levels[..levels.len() - 1])
    }

    /// A schema as SQL calls it, for a message.
    fn schema_name(namespace: &[String], tenant: Option<&str>) -> String {
        // A namespace resolved for a caller has the tenant above the schema.
        let own = CatalogManager::own_tenant(tenant);
        let below_tenant = usize::from(namespace.len() > 1 && namespace[0] == own);
        match &namespace[below_tenant..] {
            [one] => shown_schema(one).to_string(),
            levels => levels.join("."),
        }
    }

    /// Whether `namespace` is a tenant's `public`. The first table in it makes its entry,
    /// so a statement that needs it, or drops it, finds it also without one.
    fn is_default_schema(namespace: &[String], tenant: Option<&str>) -> bool {
        let own = CatalogManager::own_tenant(tenant);
        matches!(namespace, [level, schema] if level == own && schema == DEFAULT_SCHEMA)
    }

    fn no_such_schema(name: &str) -> anyhow::Error {
        RelationalConstraintViolation::new(
            RelationalConstraintKind::UndefinedSchema,
            format!("schema \"{name}\" does not exist"),
        )
        .into()
    }

    /// A table of that name is there: PostgreSQL's 42P07.
    fn table_is_taken(name: &str) -> anyhow::Error {
        RelationalConstraintViolation::new(
            RelationalConstraintKind::DuplicateTable,
            format!("relation \"{}\" already exists", name.replace('"', "")),
        )
        .into()
    }

    fn schema_exists(name: &str) -> anyhow::Error {
        RelationalConstraintViolation::new(
            RelationalConstraintKind::DuplicateSchema,
            format!("schema \"{name}\" already exists"),
        )
        .into()
    }

    /// A table or collection is made in a schema that exists. The default one gets its entry
    /// with the first table: clients create tables without a schema of their own.
    async fn ensure_schema_of(
        catalog: &dyn proximadb_catalog::Catalog,
        table_id: &proximadb_catalog::TableIdentifier,
        tenant: Option<&str>,
    ) -> Result<()> {
        let namespace = &table_id.namespace;
        if catalog.namespace_exists(namespace).await? {
            return Ok(());
        }
        if !Self::is_default_schema(namespace, tenant) {
            let name = Self::schema_name(namespace, tenant);
            return Err(RelationalConstraintViolation::new(
                RelationalConstraintKind::UndefinedSchema,
                format!("schema \"{name}\" does not exist; run CREATE SCHEMA {name} first"),
            )
            .into());
        }
        // Record the owning tenant on the namespace (TD-113) so it is DR-addressable and
        // the warehouse path resolver can assert tenant ownership / route by storage pool.
        catalog
            .create_namespace_for_tenant(namespace, HashMap::new(), tenant)
            .await?;
        Ok(())
    }

    /// Create a new namespace (schema grouping) in the default catalog.
    async fn create_namespace(
        &self,
        schema: &[Part],
        if_not_exists: bool,
        properties: HashMap<String, String>,
        tenant: Option<&str>,
    ) -> Result<DdlResult> {
        // TD-METERDIR-1 step 14: a namespace is created only for a request that
        // learned its tenant on a multi-tenant server.
        let written: Vec<_> = schema.iter().map(|part| part.text.as_str()).collect();
        self.catalog_manager
            .require_resolved_tenant(tenant, &format!("namespace '{}'", written.join(".")))?;
        if let Some(part) = schema.last()
            && let Some(start) = part.text.get(..3)
            && (start == "pg_" || (!part.quoted && start.eq_ignore_ascii_case("pg_")))
        {
            return Err(RelationalConstraintViolation::new(
                RelationalConstraintKind::ReservedName,
                format!(
                    "unacceptable schema name \"{}\": the prefix \"pg_\" is reserved for system schemas",
                    part.text
                ),
            )
            .into());
        }
        if let Some(system) = system_schema(schema) {
            if if_not_exists {
                return Ok(DdlResult::already_exists("Namespace", system));
            }
            return Err(Self::schema_exists(system));
        }
        // As written: `"Shop"` and `shop` are two schemas.
        let (catalog, namespace) = self.catalog_manager.key_of_schema(schema, tenant).await?;
        Self::ensure_not_internal_graph_namespace(&namespace)?;
        let name = Self::schema_name(&namespace, tenant);

        let has_entry = catalog.namespace_exists(&namespace).await?;
        if has_entry && if_not_exists {
            return Ok(DdlResult::already_exists("Namespace", &name));
        }
        if has_entry {
            return Err(Self::schema_exists(&name));
        }

        // Create the namespace. In a tenant-scoped request, persist the owning
        // tenant so downstream DrPathBuilder users can fail closed on
        // cross-tenant materialize/read paths instead of treating the namespace
        // as legacy/unowned.
        match tenant {
            Some(tenant) if !tenant.is_empty() => {
                catalog
                    .create_namespace_for_tenant(&namespace, properties, Some(tenant))
                    .await?;
            }
            _ => {
                catalog.create_namespace(&namespace, properties).await?;
            }
        }

        info!(namespace = %namespace.join("."), "Created namespace");
        Ok(DdlResult::success(format!("Created namespace '{name}'")))
    }

    /// The tables of exactly `namespace`: a listing may answer with more.
    async fn tables_in(
        catalog: &dyn proximadb_catalog::Catalog,
        namespace: &[String],
    ) -> Result<Vec<proximadb_catalog::TableIdentifier>> {
        let mut tables = catalog.list_tables(namespace).await?;
        tables.retain(|table| table.namespace == namespace);
        Ok(tables)
    }

    /// The tables that a `DROP SCHEMA … CASCADE` drops, as SQL calls them: its caller locks
    /// them and clears their cached results, as for a `DROP TABLE`. None for any other
    /// statement, and none in a schema that does not exist: the drop itself reports that.
    pub async fn tables_of_cascade(
        &self,
        statement: &DdlStatement,
        tenant: Option<&str>,
    ) -> Result<Vec<String>> {
        let DdlStatement::DropNamespace {
            namespaces,
            cascade: true,
            ..
        } = statement
        else {
            return Ok(Vec::new());
        };
        let mut names = Vec::new();
        for schema in namespaces {
            let manager = &self.catalog_manager;
            let (catalog, namespace) = manager.resolve_schema_scoped(schema, tenant).await?;
            if !catalog.namespace_exists(&namespace).await? {
                continue;
            }
            // SQL names a table in a nested namespace only after its catalog.
            // The schema is one of the tenant's: its first level is the tenant.
            let levels = &namespace[1..];
            let nested_in = (levels.len() > 1).then(|| catalog.name());
            for table in Self::tables_in(catalog.as_ref(), &namespace).await? {
                let parts = nested_in
                    .into_iter()
                    .chain(levels.iter().map(String::as_str))
                    .chain([table.name.as_str()]);
                names.push(SqlName::exact(parts)?.to_string());
            }
        }
        Ok(names)
    }

    /// What a drop of `namespace`, called `name`, removes. An error if it holds something
    /// that stays: a table without `cascade`, or another namespace.
    async fn namespace_to_drop(
        catalog: Arc<dyn proximadb_catalog::Catalog>,
        namespace: Vec<String>,
        name: String,
        cascade: bool,
    ) -> Result<NamespaceToDrop> {
        // Some catalogs ignore the parent that a listing is asked for.
        let namespaces = catalog.list_namespaces(Some(&namespace)).await?;
        let holds_namespace = namespaces.iter().any(|other| {
            other.levels.len() > namespace.len() && other.levels.starts_with(&namespace)
        });
        let tables = Self::tables_in(catalog.as_ref(), &namespace).await?;
        if holds_namespace || (!cascade && !tables.is_empty()) {
            let what = if holds_namespace {
                "another namespace".to_string()
            } else {
                format!("{} table(s)", tables.len())
            };
            return Err(RelationalConstraintViolation::new(
                RelationalConstraintKind::DependentObjects,
                format!("cannot drop schema \"{name}\": it holds {what}"),
            )
            .into());
        }
        Ok(NamespaceToDrop {
            catalog,
            namespace,
            name,
            tables,
        })
    }

    /// Drop namespaces of the default catalog, with `cascade` also the tables that lie in
    /// exactly these. Nothing is dropped when one of them is missing, or holds something
    /// that stays.
    async fn drop_namespaces(
        &self,
        schemas: &[Vec<Part>],
        if_exists: bool,
        cascade: bool,
        tenant: Option<&str>,
    ) -> Result<DdlResult> {
        let mut found: Vec<NamespaceToDrop> = Vec::new();
        let mut missing = Vec::new();
        for schema in schemas {
            if let Some(system) = system_schema(schema) {
                return Err(RelationalConstraintViolation::new(
                    RelationalConstraintKind::DependentObjects,
                    format!(
                        "cannot drop schema {system} because it is required by the database system"
                    ),
                )
                .into());
            }
            let manager = &self.catalog_manager;
            let (catalog, namespace) = manager.resolve_schema_scoped(schema, tenant).await?;
            Self::ensure_not_internal_graph_namespace(&namespace)?;
            let name = Self::schema_name(&namespace, tenant);
            if !catalog.namespace_exists(&namespace).await? {
                if !if_exists && !Self::is_default_schema(&namespace, tenant) {
                    return Err(Self::no_such_schema(&name));
                }
                missing.push(name);
            } else if found.iter().all(|other| other.namespace != namespace) {
                found.push(Self::namespace_to_drop(catalog, namespace, name, cascade).await?);
            }
        }
        if found.is_empty() {
            return Ok(DdlResult::not_found("Namespace", &missing.join(", ")));
        }
        self.drop_found(&found, tenant).await
    }

    /// Drop one namespace of any registered catalog and the tables in it: the operator's
    /// drop over REST, whose namespace is the catalog's own key. The rows of a table in
    /// ProximaDB's catalog belong to the tenant that the namespace's entry names.
    pub async fn drop_catalog_namespace(
        &self,
        catalog: &str,
        namespace: Vec<String>,
    ) -> Result<DdlResult> {
        Self::ensure_not_internal_graph_namespace(&namespace)?;
        let catalog = self.catalog_manager.get_catalog(catalog).await?;
        let name = namespace.join(".");
        if !catalog.namespace_exists(&namespace).await? {
            return Ok(DdlResult::not_found("Namespace", &name));
        }
        // Our own catalog keys a namespace under its tenant; the entry need not name it.
        let own = self.catalog_manager.default_catalog().await?;
        let tenant = if std::sync::Arc::ptr_eq(&own, &catalog) {
            namespace.first().cloned()
        } else {
            catalog.get_namespace(&namespace).await?.tenant_id
        };
        let found = Self::namespace_to_drop(catalog, namespace, name, true).await?;
        self.drop_found(&[found], tenant.as_deref()).await
    }

    /// Each table by [`Self::drop_entry`], then its namespace. An error names what is
    /// gone by then.
    async fn drop_found(
        &self,
        found: &[NamespaceToDrop],
        tenant: Option<&str>,
    ) -> Result<DdlResult> {
        let stopped = |what: String, dropped: &[String], error: anyhow::Error| {
            let gone = if dropped.is_empty() {
                "nothing was dropped before it".to_string()
            } else {
                format!("dropped before it: {}", dropped.join(", "))
            };
            let text = format!("the drop stopped at {what} ({gone}): {error:#}");
            error.context(text)
        };
        let mut dropped: Vec<String> = Vec::new();
        let mut result = DdlResult::success(String::new());
        // Refused before the first table goes, not half way.
        for table in found.iter().flat_map(|one| &one.tables) {
            self.check_drop_lease(table, tenant).await?;
        }
        for one in found {
            for table in &one.tables {
                let what = format!("table {}.{}", one.name, table.name);
                // Namespace cascade runs without setting PURGE (ADR-106 D1:
                // recorded ProximaDB-owned prefixes including publications are
                // deleted; external data stays with a non-purge warning).
                match self.drop_entry(&one.catalog, table, false, tenant).await {
                    Ok(table) => {
                        result.warnings.extend(table.warnings);
                        result.storage_removals.extend(table.storage_removals);
                    }
                    Err(error) => return Err(stopped(what, &dropped, error)),
                }
                dropped.push(what);
            }
            let what = format!("schema {}", one.name);
            // Never a cascade of the catalog's own: a table that came meanwhile stops it.
            if let Err(error) = one.catalog.drop_namespace(&one.namespace, false).await {
                return Err(stopped(what, &dropped, error));
            }
            dropped.push(what);
        }
        info!(?dropped, "Dropped namespaces");
        result.message = format!("Dropped {}", dropped.join(", "));
        result.affected_count = found.len() as u32;
        Ok(result)
    }

    // ========================
    // Collection Operations (ProximaDB-specific)
    // ========================

    /// Create a ProximaDB vector collection with auto-generated HNSW index.
    async fn create_collection(
        &self,
        collection_name: &str,
        dimension: u32,
        engine: Option<String>,
        if_not_exists: bool,
        mut properties: HashMap<String, String>,
        tenant: Option<&str>,
    ) -> Result<DdlResult> {
        // TD-METERDIR-1 step 14: on a multi-tenant server a collection is
        // created only for a request that learned its tenant.
        self.catalog_manager
            .require_resolved_tenant(tenant, &format!("collection '{collection_name}'"))?;
        let resolved = self
            .catalog_manager
            .resolve_table_scoped(collection_name, tenant)
            .await;
        if let Err(error) = &resolved
            && proximadb_catalog::TableNotVisible::is(error)
        {
            if if_not_exists {
                return Ok(DdlResult::already_exists("Collection", collection_name));
            }
            return Err(anyhow!("Collection '{}' already exists", collection_name));
        }
        let (catalog, table_id) = resolved?;
        Self::ensure_not_internal_graph_namespace(&table_id.namespace)?;

        // Check if collection exists
        if catalog.table_exists(&table_id).await? {
            if if_not_exists {
                return Ok(DdlResult::already_exists("Collection", collection_name));
            } else {
                return Err(anyhow!("Collection '{}' already exists", collection_name));
            }
        }

        // Add ProximaDB-specific properties
        properties.insert("type".to_string(), "vector_collection".to_string());
        properties.insert("dimension".to_string(), dimension.to_string());
        if let Some(eng) = engine {
            properties.insert("engine".to_string(), eng);
        }

        // Build schema with standard vector collection columns
        let columns = vec![
            DdlColumnDefinition {
                name: "id".to_string(),
                data_type: SqlDataType::Varchar {
                    max_length: Some(255),
                },
                nullable: false,
                default_value: None,
                comment: Some("Vector record ID".to_string()),
                primary_key: true,
                unsupported_option: None,
            },
            DdlColumnDefinition {
                name: "vector".to_string(),
                data_type: SqlDataType::Vector { dimension },
                nullable: false,
                default_value: None,
                comment: Some("Vector embedding".to_string()),
                primary_key: false,
                unsupported_option: None,
            },
            DdlColumnDefinition {
                name: "metadata".to_string(),
                data_type: SqlDataType::Json,
                nullable: true,
                default_value: None,
                comment: Some("JSON metadata".to_string()),
                primary_key: false,
                unsupported_option: None,
            },
            DdlColumnDefinition {
                name: "timestamp".to_string(),
                data_type: SqlDataType::Timestamp,
                nullable: true,
                default_value: None,
                comment: Some("Creation timestamp".to_string()),
                primary_key: false,
                unsupported_option: None,
            },
        ];

        let schema = self.build_catalog_schema(&table_id.name, columns, Vec::new(), properties)?;

        Self::ensure_schema_of(catalog.as_ref(), &table_id, tenant).await?;
        // Create the collection/table
        catalog.create_table(&table_id, schema).await?;

        // Auto-create HNSW index on vector column
        let index = CatalogIndex::new(
            format!("{}_vector_hnsw", table_id.name),
            vec!["vector".to_string()],
            CatalogIndexType::Hnsw,
        );
        catalog.create_index(&table_id, index).await?;

        info!(collection = %collection_name, dimension = dimension, "Created collection");
        Ok(DdlResult::success(format!(
            "Created collection '{}' with dimension {}",
            collection_name, dimension
        )))
    }

    // ========================
    // Helper Methods
    // ========================

    /// Build a `CatalogTableSchema` from column definitions and table properties.
    fn build_catalog_schema(
        &self,
        table_name: &str,
        columns: Vec<DdlColumnDefinition>,
        constraints: Vec<TableConstraint>,
        properties: HashMap<String, String>,
    ) -> Result<CatalogTableSchema> {
        // System-written properties (a collection's record, its owner) are
        // never client-settable.
        proximadb_catalog::table_properties::ensure_no_reserved_table_properties(&properties)?;
        // The FOURTH door: `CREATE TABLE … WITH (…)` and `create_collection`
        // land here. Without this, a policy typo was stored verbatim and
        // inert at create while the identical key through
        // `ALTER TABLE … SET` was rejected — the accepted-but-inert split
        // the single boundary exists to close.
        if let Err(error) = proximadb_storage_common::validate_policy_properties(&properties) {
            anyhow::bail!("invalid table property: {error}");
        }
        let mut schema = CatalogTableSchema::new(table_name);
        schema.properties = properties;

        let mut primary_key_cols = Vec::new();
        let mut has_json = false;
        let mut has_vector = false;

        for (idx, col) in columns.into_iter().enumerate() {
            let (data_type, col_properties) = self.sql_to_catalog_type(&col.data_type)?;
            has_json |= matches!(data_type, ProximaType::Json);
            has_vector |= matches!(
                data_type,
                ProximaType::DenseVector { .. }
                    | ProximaType::SparseVector { .. }
                    | ProximaType::BinaryVector { .. }
            );

            let catalog_col = CatalogColumn {
                id: idx as i32 + 1,
                object_id: None,
                name: col.name.clone(),
                data_type,
                nullable: col.nullable,
                default_value: col.default_value,
                comment: col.comment,
                properties: col_properties,
                is_deleted: false,
                original_id: None,
            };
            if let Some(text) = &catalog_col.default_value {
                column_default::check(&catalog_col, text)?;
            }

            if col.primary_key {
                primary_key_cols.push(col.name);
            }

            schema = schema.with_column(catalog_col);
        }

        if !primary_key_cols.is_empty() {
            schema = schema.with_primary_key(primary_key_cols);
        }

        let relational_capabilities =
            self.build_relational_capabilities(&schema.primary_key, constraints);
        if relational_capabilities.has_enforced_semantics() {
            schema = schema.with_relational_capabilities(relational_capabilities);
        }

        schema
            .properties
            .entry("schema_kind".to_string())
            .or_insert_with(|| match (has_json, has_vector) {
                (true, true) => "mixed_relational_document_vector".to_string(),
                (true, false) => "relational_document".to_string(),
                (false, true) => "relational_vector".to_string(),
                (false, false) => "relational".to_string(),
            });

        // Honor `WITH (canonical_embedding_precision = '<fp32|fp16|bf16|int8|uint8>')`
        // on CREATE TABLE so pgwire SQL DDL clients can opt into a
        // non-fp32 collection. The property name matches what the
        // proto / REST handler expose. Same string-label dispatch as
        // `apply_proto_enum_workarounds` in
        // `crates/platform/proximadb-api/src/rest/canonical/catalog.rs` so
        // mixed-protocol clients see consistent semantics. Unknown
        // values fall back to Fp32 with a warn-level trace rather
        // than failing the CREATE — the legacy fp32 path is the
        // safe default.
        if let Some(raw) = schema.properties.get("canonical_embedding_precision") {
            use proximadb_records::EmbeddingScalarType as P;
            let normalised = raw.trim().to_ascii_lowercase();
            let stripped = normalised
                .strip_prefix("embedding_precision_")
                .unwrap_or(&normalised);
            let target = match stripped {
                "fp32" | "f32" | "float32" | "" => Some(P::Fp32),
                "fp16" | "f16" | "float16" | "half" => Some(P::Fp16),
                "bf16" | "bfloat16" | "brain_float16" => Some(P::Bf16),
                "int8" | "i8" | "int8_scalar" => Some(P::Int8Scalar),
                "uint8" | "u8" | "uint8_scalar" => Some(P::UInt8Scalar),
                _ => {
                    tracing::warn!(
                        raw = %raw,
                        table = %table_name,
                        "CREATE TABLE WITH (canonical_embedding_precision=...): \
                         unrecognized value; defaulting to fp32"
                    );
                    None
                }
            };
            if let Some(t) = target {
                schema.canonical_embedding_precision = t;
            }
        }

        self.apply_storage_profile(&mut schema, has_json, has_vector)?;

        Ok(schema)
    }

    fn apply_storage_profile(
        &self,
        schema: &mut CatalogTableSchema,
        has_json: bool,
        has_vector: bool,
    ) -> Result<()> {
        let profile = schema
            .properties
            .get("workload")
            .or_else(|| schema.properties.get("workload_profile"))
            .or_else(|| schema.properties.get("profile"))
            .and_then(|value| CatalogWorkloadProfile::parse(value))
            .unwrap_or_else(|| infer_workload_profile(has_json, has_vector));

        let specialization = schema
            .properties
            .get("layout")
            .or_else(|| schema.properties.get("storage_layout"))
            .or_else(|| schema.properties.get("specialization"))
            .or_else(|| schema.properties.get("storage_engine"))
            .and_then(|value| CatalogStorageSpecialization::parse(value))
            .unwrap_or_else(|| default_specialization_for_workload(profile, has_json, has_vector));

        schema.workload_profile = profile;
        schema.storage_specialization = specialization;
        schema
            .properties
            .insert("workload_profile".to_string(), profile.as_str().to_string());
        schema.properties.insert(
            "storage_specialization".to_string(),
            specialization.as_str().to_string(),
        );
        normalize_route_knob_properties(schema);

        schema.storage_layouts = vec![primary_layout_for_specialization(specialization, profile)];

        add_specialty_projection_layouts(schema, has_json, has_vector);
        apply_projection_freshness_options(schema);
        add_open_table_layouts(schema)?;

        Ok(())
    }

    /// Bind each declared FOREIGN KEY to the table its name denotes now.
    async fn bind_references(
        &self,
        constraints: Vec<&mut ColumnConstraint>,
        tenant: Option<&str>,
        created: Option<&proximadb_catalog::TableIdentifier>,
    ) -> Result<()> {
        for constraint in constraints {
            if let ColumnConstraint::ForeignKey {
                references_table,
                references_object_id,
                ..
            } = constraint
            {
                *references_object_id = self
                    .catalog_manager
                    .bind_reference(references_table, tenant, created)
                    .await?;
            }
        }
        Ok(())
    }

    fn build_relational_capabilities(
        &self,
        primary_key: &[String],
        constraints: Vec<TableConstraint>,
    ) -> RelationalCapabilities {
        let mut capabilities = RelationalCapabilities {
            primary_key: primary_key.to_vec(),
            ..Default::default()
        };

        for constraint in constraints {
            match constraint {
                TableConstraint::Unique { columns } => {
                    let index_name = format!("unique_{}", columns.join("_"));
                    let index = CatalogIndex::new(index_name, columns, CatalogIndexType::BTree);
                    capabilities.unique_indexes.push(index);
                }
                TableConstraint::Check { expression } => {
                    capabilities
                        .constraints
                        .push(ColumnConstraint::Check { expression });
                }
                TableConstraint::ForeignKey {
                    columns,
                    references_table,
                    references_columns,
                    on_delete,
                    on_update,
                } => {
                    capabilities.constraints.push(ColumnConstraint::ForeignKey {
                        columns,
                        references_table,
                        references_object_id: None,
                        references_columns,
                        on_delete,
                        on_update,
                    });
                }
            }
        }

        capabilities
    }

    /// Convert a SQL data type to its catalog equivalent and extract type properties.
    fn sql_to_catalog_type(
        &self,
        sql_type: &SqlDataType,
    ) -> Result<(ProximaType, HashMap<String, String>)> {
        use proximadb_data_model::{TimeUnit, VectorElement};
        let mut properties = HashMap::new();

        let catalog_type = match sql_type {
            SqlDataType::Boolean => ProximaType::Boolean,
            SqlDataType::TinyInt => ProximaType::Int8,
            SqlDataType::SmallInt => ProximaType::Int16,
            SqlDataType::Int => ProximaType::Int32,
            SqlDataType::BigInt => ProximaType::Int64,
            SqlDataType::Float => ProximaType::Float32,
            SqlDataType::Double => ProximaType::Float64,
            SqlDataType::Decimal { precision, scale } => {
                properties.insert("precision".to_string(), precision.to_string());
                properties.insert("scale".to_string(), scale.to_string());
                // The declared precision/scale ARE the type: Arrow (`Decimal128`),
                // Parquet and Iceberg (`decimal(p,s)`) all derive from them. A
                // precision above Decimal128's 38 digits is held at 38 (the
                // declared value stays in the column properties).
                if *scale > *precision {
                    return Err(anyhow!(
                        "DECIMAL({precision},{scale}): scale must not exceed precision"
                    ));
                }
                let precision = (*precision).clamp(1, 38) as u8;
                ProximaType::Decimal {
                    precision,
                    scale: (*scale).min(precision as u32) as u8,
                }
            }
            SqlDataType::Varchar { max_length } => {
                if let Some(len) = max_length {
                    properties.insert("max_length".to_string(), len.to_string());
                }
                ProximaType::String
            }
            SqlDataType::Text => ProximaType::String,
            SqlDataType::Binary | SqlDataType::Blob => ProximaType::Binary,
            SqlDataType::Date => ProximaType::Date,
            SqlDataType::Time => ProximaType::Time(TimeUnit::Nanosecond),
            SqlDataType::Timestamp => ProximaType::Timestamp(TimeUnit::Nanosecond),
            SqlDataType::TimestampTz => ProximaType::TimestampTz(TimeUnit::Nanosecond),
            SqlDataType::Uuid => ProximaType::Uuid,
            SqlDataType::Json => {
                properties.insert("json_encoding".to_string(), "json".to_string());
                ProximaType::Json
            }
            SqlDataType::Jsonb => {
                properties.insert("json_encoding".to_string(), "jsonb".to_string());
                ProximaType::Json
            }
            SqlDataType::Vector { dimension } => {
                properties.insert("dimension".to_string(), dimension.to_string());
                // Dimensionless placeholder; real dimension lives in properties.
                ProximaType::DenseVector {
                    element: VectorElement::Float32,
                    dim: 0,
                }
            }
            SqlDataType::SparseVector { dimension } => {
                properties.insert("dimension".to_string(), dimension.to_string());
                ProximaType::SparseVector {
                    element: VectorElement::Float32,
                }
            }
            SqlDataType::BinaryVector { dimension } => {
                properties.insert("dimension".to_string(), dimension.to_string());
                ProximaType::BinaryVector { dim: 0 }
            }
        };

        Ok((catalog_type, properties))
    }

    /// Translate ALTER TABLE changes into a `CatalogSchemaEvolution` for the catalog layer.
    /// The schema it makes is had from `schema::apply_evolution`, which also refuses
    /// what the catalog refuses.
    fn build_schema_evolution(
        &self,
        changes: Vec<AlterTableChange>,
    ) -> Result<CatalogSchemaEvolution> {
        let mut schema_changes = Vec::new();

        for change in changes {
            let catalog_change = match change {
                AlterTableChange::AddColumn(col) => {
                    let (data_type, _properties) = self.sql_to_catalog_type(&col.data_type)?;
                    if col.default_value.is_some()
                        && matches!(data_type, ProximaType::DenseVector { .. })
                    {
                        return Err(RelationalConstraintViolation::new(
                            RelationalConstraintKind::FeatureNotSupported,
                            format!(
                                "ADD COLUMN \"{}\": a DEFAULT is not supported for a new \
                                 vector column",
                                col.name
                            ),
                        )
                        .into());
                    }
                    SchemaChange::AddColumn {
                        name: col.name,
                        data_type,
                        nullable: col.nullable,
                        default_value: col.default_value,
                        comment: col.comment,
                        after: None,
                    }
                }
                AlterTableChange::DropColumn(name) => SchemaChange::DropColumn { name },
                AlterTableChange::RenameColumn { old_name, new_name } => {
                    SchemaChange::RenameColumn { old_name, new_name }
                }
                AlterTableChange::ChangeType {
                    column_name,
                    new_type,
                } => {
                    let (data_type, _) = self.sql_to_catalog_type(&new_type)?;
                    SchemaChange::ChangeType {
                        name: column_name,
                        new_type: data_type,
                    }
                }
                AlterTableChange::SetNullable {
                    column_name,
                    nullable,
                } => {
                    if nullable {
                        SchemaChange::MakeNullable { name: column_name }
                    } else {
                        // Now we support SET NOT NULL via MakeNotNullable
                        SchemaChange::MakeNotNullable { name: column_name }
                    }
                }
                AlterTableChange::SetDefault {
                    column_name,
                    default_value,
                } => {
                    if let Some(val) = default_value {
                        SchemaChange::SetDefault {
                            name: column_name,
                            default_value: val,
                        }
                    } else {
                        SchemaChange::DropDefault { name: column_name }
                    }
                }
                AlterTableChange::SetComment {
                    column_name,
                    comment,
                } => SchemaChange::UpdateComment {
                    name: column_name,
                    comment,
                },
                AlterTableChange::MoveColumn {
                    column_name,
                    position,
                } => SchemaChange::MoveColumn {
                    name: column_name,
                    after: match position {
                        ColumnPosition::First => None,
                        ColumnPosition::After(col) => Some(col),
                    },
                },
                AlterTableChange::AddConstraint {
                    constraint_name,
                    constraint,
                } => {
                    let catalog_constraint = match constraint {
                        TableConstraint::Unique { columns } => ColumnConstraint::Unique { columns },
                        TableConstraint::Check { expression } => {
                            ColumnConstraint::Check { expression }
                        }
                        TableConstraint::ForeignKey {
                            columns,
                            references_table,
                            references_columns,
                            on_delete,
                            on_update,
                        } => ColumnConstraint::ForeignKey {
                            columns,
                            references_table,
                            references_object_id: None,
                            references_columns,
                            on_delete,
                            on_update,
                        },
                    };
                    SchemaChange::AddConstraint {
                        constraint_name,
                        constraint: catalog_constraint,
                    }
                }
                AlterTableChange::DropConstraint { constraint_name } => {
                    SchemaChange::DropConstraint { constraint_name }
                }
                AlterTableChange::PromotePropsKey {
                    key,
                    column_type,
                    comment,
                } => {
                    let (catalog_type, _) = self.sql_to_catalog_type(&column_type)?;
                    SchemaChange::PromotePropsKey {
                        key,
                        column_type: catalog_type,
                        comment,
                    }
                }
                AlterTableChange::SetTableOption { key, value } => {
                    // Validate EVERY policy family at SET time through the
                    // one boundary (`validate_policy_properties`): cache.*
                    // (TD-COMPACT-2b), compaction.* (TD-COMPACT-15) and
                    // probe.* (TD-RDSTRAT-14). A typo fails here instead of
                    // being stored and silently doing nothing, and a fourth
                    // family cannot be half-wired — it is one line in that
                    // function, not a new arm in every door.
                    let mut candidate = std::collections::HashMap::new();
                    candidate.insert(key.clone(), value.clone());
                    if let Err(error) =
                        proximadb_storage_common::validate_policy_properties(&candidate)
                    {
                        anyhow::bail!("invalid table property: {error}");
                    }
                    SchemaChange::SetTableOption { key, value }
                }
                // `alter_table` answers a RENAME before it comes here.
                AlterTableChange::RenameTable { .. } => {
                    anyhow::bail!("RENAME TO cannot be combined with other actions")
                }
            };
            schema_changes.push(catalog_change);
        }

        Ok(CatalogSchemaEvolution {
            changes: schema_changes,
        })
    }

    /// Map a SQL-level index type to its catalog enum variant.
    fn convert_index_type(&self, index_type: &IndexType) -> CatalogIndexType {
        match index_type {
            IndexType::BTree => CatalogIndexType::BTree,
            IndexType::Hash => CatalogIndexType::Hash,
            IndexType::FullText => CatalogIndexType::FullText,
            IndexType::Gin => CatalogIndexType::Gin,
            IndexType::Hnsw { .. } => CatalogIndexType::Hnsw,
            IndexType::Ivf { .. } => CatalogIndexType::Ivf,
            IndexType::Pq { .. } => CatalogIndexType::Pq,
        }
    }

    /// Extract type-specific properties (e.g., m, ef_construction, nlist) from an index type.
    fn get_index_properties(&self, index_type: &IndexType) -> HashMap<String, String> {
        let mut props = HashMap::new();

        match index_type {
            IndexType::Hnsw { m, ef_construction } => {
                if let Some(m_val) = m {
                    props.insert("m".to_string(), m_val.to_string());
                }
                if let Some(ef) = ef_construction {
                    props.insert("ef_construction".to_string(), ef.to_string());
                }
            }
            IndexType::Ivf { nlist: Some(n) } => {
                props.insert("nlist".to_string(), n.to_string());
            }
            IndexType::Ivf { .. } => {}
            IndexType::Pq { m, nbits } => {
                if let Some(m_val) = m {
                    props.insert("m".to_string(), m_val.to_string());
                }
                if let Some(nb) = nbits {
                    props.insert("nbits".to_string(), nb.to_string());
                }
            }
            _ => {}
        }

        props
    }
}

fn infer_workload_profile(has_json: bool, has_vector: bool) -> CatalogWorkloadProfile {
    match (has_json, has_vector) {
        (true, true) => CatalogWorkloadProfile::Mixed,
        (false, true) => CatalogWorkloadProfile::Vector,
        (true, false) => CatalogWorkloadProfile::Document,
        (false, false) => CatalogWorkloadProfile::Htap,
    }
}

fn default_specialization_for_workload(
    profile: CatalogWorkloadProfile,
    has_json: bool,
    has_vector: bool,
) -> CatalogStorageSpecialization {
    match profile {
        CatalogWorkloadProfile::Oltp => CatalogStorageSpecialization::PaxOltp,
        CatalogWorkloadProfile::Olap => CatalogStorageSpecialization::PaxOlap,
        CatalogWorkloadProfile::Htap | CatalogWorkloadProfile::Mixed => {
            CatalogStorageSpecialization::PaxRowFamily
        }
        CatalogWorkloadProfile::Vector if has_vector => CatalogStorageSpecialization::VectorAnn,
        CatalogWorkloadProfile::Document if has_json => CatalogStorageSpecialization::DocumentJson,
        CatalogWorkloadProfile::Graph => CatalogStorageSpecialization::GraphTopology,
        CatalogWorkloadProfile::Observability => {
            CatalogStorageSpecialization::ObservabilityTimeSeries
        }
        CatalogWorkloadProfile::Vector | CatalogWorkloadProfile::Document => {
            CatalogStorageSpecialization::PaxRowFamily
        }
    }
}

fn primary_layout_for_specialization(
    specialization: CatalogStorageSpecialization,
    profile: CatalogWorkloadProfile,
) -> CatalogStorageLayout {
    let mut layout = match specialization {
        CatalogStorageSpecialization::PaxOltp => {
            CatalogStorageLayout::proxima_authoritative_pax("primary")
        }
        CatalogStorageSpecialization::PaxOlap => {
            CatalogStorageLayout::proxima_authoritative_pax("primary")
        }
        CatalogStorageSpecialization::LsmWriteOptimized => {
            CatalogStorageLayout::internal("primary", CatalogStorageLayoutKind::LsmRecord)
        }
        CatalogStorageSpecialization::ColumnarAnalytics => {
            CatalogStorageLayout::internal("primary", CatalogStorageLayoutKind::Columnar)
        }
        CatalogStorageSpecialization::ExternalOpenTable => CatalogStorageLayout {
            name: "primary".to_string(),
            authority: CatalogAuthorityMode::FederatedRead,
            layout_kind: CatalogStorageLayoutKind::ExternalTable,
            physical_format: CatalogPhysicalFormat::External("unknown".to_string()),
            write_mode: proximadb_catalog::CatalogWriteMode::ReadOnly,
            snapshot_semantics: Some("external-snapshot".to_string()),
            policy_enforced_in_proxima: false,
            ..Default::default()
        },
        CatalogStorageSpecialization::GenericRelational
        | CatalogStorageSpecialization::PaxRowFamily
        | CatalogStorageSpecialization::VectorAnn
        | CatalogStorageSpecialization::DocumentJson
        | CatalogStorageSpecialization::GraphTopology
        | CatalogStorageSpecialization::ObservabilityTimeSeries => {
            CatalogStorageLayout::proxima_authoritative_pax("primary")
        }
    };

    match specialization {
        CatalogStorageSpecialization::PaxOltp => {
            layout.properties.insert("pax_mode".into(), "Oltp".into());
        }
        CatalogStorageSpecialization::PaxOlap => {
            layout.properties.insert("pax_mode".into(), "Olap".into());
        }
        CatalogStorageSpecialization::PaxRowFamily
        | CatalogStorageSpecialization::VectorAnn
        | CatalogStorageSpecialization::DocumentJson
        | CatalogStorageSpecialization::GraphTopology
        | CatalogStorageSpecialization::ObservabilityTimeSeries
        | CatalogStorageSpecialization::GenericRelational => {
            layout.properties.insert("pax_mode".into(), "Pax".into());
        }
        CatalogStorageSpecialization::LsmWriteOptimized => {
            layout.physical_format = CatalogPhysicalFormat::Sst;
            layout.snapshot_semantics = Some("mvcc-lsm".to_string());
        }
        CatalogStorageSpecialization::ColumnarAnalytics => {
            layout.physical_format = CatalogPhysicalFormat::ProximaBlock;
            layout.snapshot_semantics = Some("mvcc-columnar".to_string());
        }
        CatalogStorageSpecialization::ExternalOpenTable => {}
    }

    layout
        .properties
        .insert("workload_profile".into(), profile.as_str().into());
    layout.properties.insert(
        "storage_specialization".into(),
        specialization.as_str().into(),
    );
    layout
}

fn add_specialty_projection_layouts(
    schema: &mut CatalogTableSchema,
    has_json: bool,
    has_vector: bool,
) {
    if has_vector
        || matches!(
            schema.storage_specialization,
            CatalogStorageSpecialization::VectorAnn
        )
    {
        schema
            .storage_layouts
            .push(CatalogStorageLayout::specialty_projection(
                "vector_ann",
                CatalogStorageLayoutKind::VectorAnn,
                CatalogPhysicalFormat::ProximaBlock,
            ));
        schema.projections.push(CatalogProjection {
            name: "vector_ann".to_string(),
            kind: CatalogProjectionKind::VectorAnn,
            physical_format: CatalogPhysicalFormat::ProximaBlock,
            rebuild_source: "primary".to_string(),
            freshness: ProjectionFreshness::BoundedLag,
            freshness_state: Default::default(),
            max_lag_ms: Some(1_000),
            source_range: None,
            last_included_position: None,
            rebuild_rto: Some(proximadb_catalog::RebuildRtoSpec::hnsw_benchmarked()),
            rebuildable: true,
            invalidation_policy: Some("mark-stale".to_string()),
            policy_boundary: Some("engine-enforced".to_string()),
            lossy: true,
            benchmark_gate: Some("hybrid-vector-smoke".to_string()),
            support_status: "experimental".to_string(),
            location: None,
            tier: None,
            properties: HashMap::new(),
        });
    }

    if has_json
        || matches!(
            schema.storage_specialization,
            CatalogStorageSpecialization::DocumentJson
        )
    {
        schema
            .storage_layouts
            .push(CatalogStorageLayout::specialty_projection(
                "json_path",
                CatalogStorageLayoutKind::Columnar,
                CatalogPhysicalFormat::ProximaBlock,
            ));
        schema.projections.push(CatalogProjection {
            name: "json_path".to_string(),
            kind: CatalogProjectionKind::JsonPath,
            physical_format: CatalogPhysicalFormat::ProximaBlock,
            rebuild_source: "primary".to_string(),
            freshness: ProjectionFreshness::Lazy,
            freshness_state: Default::default(),
            max_lag_ms: None,
            source_range: None,
            last_included_position: None,
            rebuild_rto: None,
            rebuildable: true,
            invalidation_policy: Some("mark-stale".to_string()),
            policy_boundary: Some("engine-enforced".to_string()),
            lossy: false,
            benchmark_gate: Some("json-path-smoke".to_string()),
            support_status: "experimental".to_string(),
            location: None,
            tier: None,
            properties: HashMap::new(),
        });
    }

    match schema.storage_specialization {
        CatalogStorageSpecialization::GraphTopology => {
            schema
                .storage_layouts
                .push(CatalogStorageLayout::specialty_projection(
                    "graph_topology",
                    CatalogStorageLayoutKind::GraphTopology,
                    CatalogPhysicalFormat::GraphAr,
                ));
        }
        CatalogStorageSpecialization::ObservabilityTimeSeries => {
            schema
                .storage_layouts
                .push(CatalogStorageLayout::specialty_projection(
                    "time_series",
                    CatalogStorageLayoutKind::TimeSeriesBlock,
                    CatalogPhysicalFormat::ProximaBlock,
                ));
        }
        _ => {}
    }
}

fn normalize_route_knob_properties(schema: &mut CatalogTableSchema) {
    if let Some(route) = first_property(
        schema,
        &["compute_route", "preferred_compute_route", "compute"],
    ) {
        schema
            .properties
            .insert("compute_route".to_string(), canonical_option_value(&route));
    }

    if let Some(partitioning) = first_property(
        schema,
        &["partitioning", "partition_key", "distribution_key"],
    ) {
        schema
            .properties
            .insert("partitioning".to_string(), partitioning);
    }

    if let Some(isolation) = first_property(
        schema,
        &["isolation_profile", "isolation", "transaction_profile"],
    ) {
        schema
            .properties
            .insert("isolation_profile".to_string(), isolation.clone());
        if schema.relational_capabilities.transaction_profile.is_none() {
            schema.relational_capabilities.transaction_profile = Some(isolation);
        }
    }

    if let Some(freshness) = first_property(
        schema,
        &["freshness_sla", "projection_freshness", "freshness"],
    ) {
        schema
            .properties
            .insert("freshness_sla".to_string(), freshness);
    }

    if let Some(policy_boundary) =
        first_property(schema, &["policy_boundary", "rls_boundary", "policy"])
    {
        schema
            .properties
            .insert("policy_boundary".to_string(), policy_boundary);
    }

    if let Some(authority) = first_property(schema, &["authority_mode", "authority", "ownership"])
        .and_then(|value| parse_authority_mode(&value))
    {
        schema.properties.insert(
            "authority_mode".to_string(),
            authority.ownership_mode_name().to_string(),
        );
    }
}

fn apply_projection_freshness_options(schema: &mut CatalogTableSchema) {
    let Some(freshness) = first_property(schema, &["projection_freshness", "freshness"]) else {
        return;
    };
    let Some(freshness) = parse_projection_freshness(&freshness) else {
        return;
    };
    let max_lag_ms = first_property(schema, &["projection_max_lag_ms", "max_lag_ms"])
        .and_then(|value| value.parse::<i64>().ok());

    for projection in &mut schema.projections {
        projection.freshness = freshness;
        if max_lag_ms.is_some() {
            projection.max_lag_ms = max_lag_ms;
        }
    }
}

/// External Parquet and pinned Iceberg scans resolve their files through the
/// relational catalog. A collection would allocate an unused native engine.
pub(crate) fn is_catalog_only_external_table(schema: &CatalogTableSchema) -> bool {
    schema
        .storage_layouts
        .iter()
        .any(is_catalog_only_external_layout)
}

pub(crate) fn is_pinned_external_layout(layout: &CatalogStorageLayout) -> bool {
    PinnedExternalFormat::for_layout(layout).is_some()
}

fn is_catalog_only_external_layout(layout: &CatalogStorageLayout) -> bool {
    is_pinned_external_layout(layout)
        || (layout.physical_format == CatalogPhysicalFormat::Parquet
            && matches!(
                layout.authority,
                CatalogAuthorityMode::ExternalAuthoritative | CatalogAuthorityMode::FederatedRead
            ))
}

fn add_open_table_layouts(schema: &mut CatalogTableSchema) -> Result<()> {
    let Some(format) = schema
        .properties
        .get("open_table_format")
        .or_else(|| schema.properties.get("table_format"))
        .or_else(|| schema.properties.get("format"))
        .and_then(|value| parse_physical_format(value))
    else {
        return Ok(());
    };

    let location = schema
        .properties
        .get("location")
        .or_else(|| schema.properties.get("external_location"))
        .or_else(|| schema.properties.get("path"))
        .cloned()
        .unwrap_or_default();

    let ownership = schema
        .properties
        .get("ownership")
        .or_else(|| schema.properties.get("authority"))
        .or_else(|| schema.properties.get("authority_mode"))
        .and_then(|value| parse_authority_mode(value))
        .unwrap_or(CatalogAuthorityMode::ProjectionPublication);

    // Path Isolation (CRITICAL mandate): a table that reads an operator/tenant
    // supplied external `location` reaches outside `DrPathBuilder`'s
    // `data/{tenant}/{namespace}/…` tree. Gate it fail-closed behind an operator
    // allowlist of URI-prefix roots (`PROXIMADB_EXTERNAL_TABLE_ROOTS`) so a
    // tenant cannot point a table at an arbitrary path. The publication
    // authorities below synthesize an internal `proximadb://…` location and are
    // exempt; only the externally-located authorities are validated.
    let reads_external_location = matches!(
        ownership,
        CatalogAuthorityMode::ExternalAuthoritative
            | CatalogAuthorityMode::ImportedSnapshot
            | CatalogAuthorityMode::FederatedRead
    );
    if reads_external_location && !external_location_allowed(&location) {
        return Err(anyhow!(
            "external table '{}': location '{}' is not within an allowlisted root — \
             set PROXIMADB_EXTERNAL_TABLE_ROOTS to a comma-separated list of permitted \
             URI-prefix roots to opt in (Path Isolation, fail-closed default)",
            schema.name,
            location
        ));
    }

    let mut layout = match ownership {
        CatalogAuthorityMode::ExternalAuthoritative => {
            if location.is_empty() {
                return Err(anyhow!(
                    "External authoritative table '{}' requires LOCATION or external_location",
                    schema.name
                ));
            }
            CatalogStorageLayout::external_authoritative("external", format, location)
        }
        CatalogAuthorityMode::ImportedSnapshot => {
            if location.is_empty() {
                return Err(anyhow!(
                    "Imported snapshot table '{}' requires LOCATION or external_location",
                    schema.name
                ));
            }
            CatalogStorageLayout::imported_snapshot("imported_snapshot", format, location)
        }
        CatalogAuthorityMode::FederatedRead => {
            if location.is_empty() {
                return Err(anyhow!(
                    "Federated table '{}' requires LOCATION or external_location",
                    schema.name
                ));
            }
            CatalogStorageLayout::federated_read("federated", format, location)
        }
        CatalogAuthorityMode::InternalCanonical
        | CatalogAuthorityMode::ProximaAuthoritative
        | CatalogAuthorityMode::ExportedPublication
        | CatalogAuthorityMode::ProjectionPublication
        | CatalogAuthorityMode::RebuildableProjection => {
            let publication_location = if location.is_empty() {
                format!("proximadb://{}/publications/open_table", schema.name)
            } else {
                location
            };
            CatalogStorageLayout::projection_publication("open_table", format, publication_location)
        }
    };

    let pinned = PinnedExternalFormat::for_layout(&layout);
    if let Some(format) = pinned {
        format.copy_options_and_validate(&mut layout, schema)?;
    }

    if let Some(snapshot) = schema
        .properties
        .get("snapshot_semantics")
        .or_else(|| schema.properties.get("snapshot"))
    {
        layout.snapshot_semantics = Some(snapshot.clone());
    }
    if let Some(refresh) = schema
        .properties
        .get("refresh")
        .or_else(|| schema.properties.get("refresh_mode"))
    {
        layout.properties.insert("refresh".into(), refresh.clone());
    }
    if let Some(schema_mode) = schema.properties.get("schema_mode") {
        layout
            .properties
            .insert("schema_mode".into(), schema_mode.clone());
    }
    if is_catalog_only_external_layout(&layout) {
        layout.write_mode = proximadb_catalog::CatalogWriteMode::ReadOnly;
    }
    if let Some(format) = pinned {
        layout.snapshot_semantics = Some(format.snapshot_semantics().into());
        layout.policy_enforced_in_proxima = false;
    }

    schema.storage_layouts.push(layout);
    Ok(())
}

/// Fail-closed allowlist for external `location`s (Path Isolation mandate).
///
/// `pub(crate)` because external COLLECTIONS
/// (`POST /api/v2/external-collections`) need the same decision: that surface
/// shipped with no allowlist at all and would stat or enumerate any host path.
/// One gate and one predicate for both, rather than a second near-miss gate --
/// see the ENV_GATE_REGISTRY note on `PROXIMADB_IVF2` vs `PROXIMADB_IVF2_PROBE`.
///
/// A location is permitted only when the operator has set
/// `PROXIMADB_EXTERNAL_TABLE_ROOTS` to a comma-separated list of URI-prefix roots
/// and the location falls under one of them. Empty/unset allowlist ⇒ every
/// external location is rejected (the feature is off by default). Locations
/// containing `..` are always rejected (no traversal-escape). Matching is on a
/// path boundary — a root `file:///data/ext` matches `file:///data/ext/a.parquet`
/// but NOT `file:///data/ext-evil/…`.
pub(crate) fn external_location_allowed(location: &str) -> bool {
    external_location_root(location).is_some()
}

pub(crate) fn external_location_root(location: &str) -> Option<String> {
    let loc = location.trim();
    if loc.is_empty() || loc.contains("..") {
        return None;
    }
    let roots = std::env::var("PROXIMADB_EXTERNAL_TABLE_ROOTS").ok()?;
    roots
        .split(',')
        .map(str::trim)
        .filter(|root| !root.is_empty())
        .filter_map(|root| {
            // Normalize the root's trailing slash so `file:///x/` and `file:///x`
            // both denote the same directory: a location is allowed when it IS
            // the root or sits strictly beneath it (path boundary).
            let root_norm = root.trim_end_matches('/');
            (loc == root_norm || loc.starts_with(&format!("{root_norm}/"))).then_some(root_norm)
        })
        .max_by_key(|root| root.len())
        .map(str::to_owned)
}

fn parse_physical_format(value: &str) -> Option<CatalogPhysicalFormat> {
    Some(match value.trim().to_ascii_lowercase().as_str() {
        "proximablock" | "proxima_block" | "pax" => CatalogPhysicalFormat::ProximaBlock,
        "sst" | "lsm" => CatalogPhysicalFormat::Sst,
        "arrow" | "arrow_ipc" => CatalogPhysicalFormat::Arrow,
        "csv" => CatalogPhysicalFormat::Csv,
        "json" | "jsonl" | "jsonlines" => CatalogPhysicalFormat::Json,
        "xml" => CatalogPhysicalFormat::Xml,
        "avro" => CatalogPhysicalFormat::Avro,
        "parquet" => CatalogPhysicalFormat::Parquet,
        "orc" => CatalogPhysicalFormat::Orc,
        "iceberg" => CatalogPhysicalFormat::Iceberg,
        "delta" | "deltalake" => CatalogPhysicalFormat::Delta,
        "hudi" => CatalogPhysicalFormat::Hudi,
        "graphar" => CatalogPhysicalFormat::GraphAr,
        other if !other.is_empty() => CatalogPhysicalFormat::External(other.to_string()),
        _ => return None,
    })
}

fn parse_authority_mode(value: &str) -> Option<CatalogAuthorityMode> {
    match value.trim().to_ascii_lowercase().as_str() {
        "proxima"
        | "proximadb"
        | "internal"
        | "canonical"
        | "proxima_authoritative"
        | "proximaauthoritative" => Some(CatalogAuthorityMode::ProximaAuthoritative),
        "projection"
        | "publication"
        | "projection_publication"
        | "projectionpublication"
        | "export" => Some(CatalogAuthorityMode::ProjectionPublication),
        "import" | "imported" | "imported_snapshot" | "importedsnapshot" => {
            Some(CatalogAuthorityMode::ImportedSnapshot)
        }
        "external" | "external_authoritative" | "externalauthoritative" => {
            Some(CatalogAuthorityMode::ExternalAuthoritative)
        }
        "federated" | "federated_read" | "federatedread" => {
            Some(CatalogAuthorityMode::FederatedRead)
        }
        _ => None,
    }
}

fn parse_projection_freshness(value: &str) -> Option<ProjectionFreshness> {
    match value.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "sync" | "synchronous" => Some(ProjectionFreshness::Synchronous),
        "bounded" | "bounded_lag" | "boundedlag" => Some(ProjectionFreshness::BoundedLag),
        "lazy" | "async" | "asynchronous" => Some(ProjectionFreshness::Lazy),
        "manual" | "explicit" => Some(ProjectionFreshness::Manual),
        _ => None,
    }
}

fn first_property(schema: &CatalogTableSchema, keys: &[&str]) -> Option<String> {
    keys.iter()
        .find_map(|key| schema.properties.get(*key).cloned())
}

fn canonical_option_value(value: &str) -> String {
    value.trim().to_ascii_lowercase().replace('_', "-")
}

#[cfg(all(test, feature = "axis"))]
mod embedded_read_tests;
#[cfg(all(test, feature = "axis"))]
mod row_rewrite_tests;

#[cfg(test)]
pub(crate) async fn test_ddl_with_in_memory_s3() -> (
    tempfile::TempDir,
    Arc<CatalogManager>,
    Arc<object_store::memory::InMemory>,
    Arc<DdlService>,
) {
    use crate::storage::persistence::filesystem::object_store_fs::test_support::over_store;
    let dir = tempfile::tempdir().unwrap();
    let manager = Arc::new(CatalogManager::new());
    manager
        .create_native_catalog("default", &format!("file://{}", dir.path().display()))
        .await
        .unwrap();
    manager.set_default_catalog("default").await.unwrap();
    let store = Arc::new(object_store::memory::InMemory::new());
    let mut factory = crate::storage::persistence::filesystem::FilesystemFactory::create_default()
        .await
        .unwrap();
    factory.register_test_backend("s3", Arc::new(over_store(store.clone())));
    let ddl = Arc::new(DdlService::new(manager.clone()).with_filesystem_factory(Arc::new(factory)));
    (dir, manager, store, ddl)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ddl_result_success() {
        let result = DdlResult::success("Operation completed");
        assert!(result.success);
        assert_eq!(result.affected_count, 1);
    }

    /// The client learns that files are left, and not where the storage is.
    #[tokio::test]
    async fn a_client_is_told_of_files_left_without_the_storage_url() {
        let dropped = |left: &[&str]| {
            let left = left.iter().map(|text| text.to_string()).collect();
            let removal: proximadb_runtime::service_ports::StorageRemoval =
                Box::pin(async move { left });
            let mut result = DdlResult::success("Dropped");
            result
                .storage_removals
                .push(futures::FutureExt::shared(removal));
            result
        };
        assert!(dropped(&[]).finished().await.warnings.is_empty());
        let left = dropped(&["s3://bucket/data/acme/7: denied"])
            .finished()
            .await;
        let [warning] = left.warnings.as_slice() else {
            panic!("one warning: {:?}", left.warnings);
        };
        assert!(warning.contains("not every file"), "{warning}");
        assert!(!warning.contains("bucket"), "{warning}");
    }

    // --- DDL write-lease enforcement (check_lease_for_write, ADR-032) ---
    // The lease manager is optional; these exercise the in-memory registry path
    // (manager = None), which is the routing fallback consult_for_write_leased
    // uses when no manager is attached.
    fn lease_ddl() -> DdlService {
        DdlService::new(std::sync::Arc::new(CatalogManager::new()))
    }

    /// A `CollectionCompactor` that records the call and returns a canned
    /// summary (the engine loop is covered by the `full_compaction_*` tests
    /// in `src/storage/flush_materializer.rs`).
    struct RecordingCompactor {
        calls: std::sync::Mutex<Vec<(Option<String>, String, bool)>>,
    }

    #[async_trait::async_trait]
    impl CollectionCompactor for RecordingCompactor {
        async fn compact(
            &self,
            tenant: Option<&str>,
            table: &str,
            full: bool,
        ) -> anyhow::Result<CompactSummary> {
            self.calls
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push((tenant.map(str::to_string), table.to_string(), full));
            Ok(CompactSummary {
                collection_id: table.to_string(),
                full,
                metrics: crate::storage::traits::FullCompactionMetrics {
                    segments_before: Some(3),
                    segments_after: Some(1),
                    passes: Some(2),
                    reached_target: Some(true),
                    ..Default::default()
                },
            })
        }
    }

    #[tokio::test]
    async fn compact_table_without_capability_errors_cleanly() {
        let ddl = lease_ddl();
        let error = ddl
            .execute_scoped(
                DdlStatement::CompactTable {
                    name: "inv".to_string(),
                    full: true,
                },
                None,
            )
            .await
            .expect_err("no compactor wired");
        assert!(
            error.to_string().contains("vector compaction capability"),
            "actionable error: {error:#}"
        );
    }

    #[tokio::test]
    async fn compact_table_runs_the_capability_and_reports_the_summary() {
        let compactor = std::sync::Arc::new(RecordingCompactor {
            calls: std::sync::Mutex::new(Vec::new()),
        });
        let ddl = lease_ddl().with_collection_compactor(compactor.clone());
        for (full, expected_fragment) in [
            (true, "3 -> 1 segments in 2 passes"),
            (false, "3 -> 1 segments in 2 passes"),
        ] {
            let result = ddl
                .execute_scoped(
                    DdlStatement::CompactTable {
                        name: "inv".to_string(),
                        full,
                    },
                    Some("tenant-a"),
                )
                .await
                .expect("compact executes");
            assert!(result.success);
            assert!(
                result.message.contains(expected_fragment),
                "summary rides the message: {}",
                result.message
            );
        }
        let calls = compactor
            .calls
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        assert_eq!(
            calls,
            vec![
                (Some("tenant-a".to_string()), "inv".to_string(), true),
                (Some("tenant-a".to_string()), "inv".to_string(), false),
            ],
            "the tenant and mode flow to the capability"
        );
    }

    #[tokio::test]
    async fn check_lease_for_write_is_noop_when_not_wired() {
        // No registry / pod id attached ⇒ inert; every DDL is allowed.
        let ddl = lease_ddl();
        ddl.check_lease_for_write(Some("tenant-a"), "coll-1")
            .await
            .expect("inert when lease not wired");
    }

    #[tokio::test]
    async fn check_lease_for_write_allows_when_self_is_primary() {
        use crate::cluster::primary_pod_registry::{AssignmentReason, PrimaryPodRegistry};
        let registry = std::sync::Arc::new(PrimaryPodRegistry::new());
        registry.assign("tenant-a", "coll-1", "pod-self", AssignmentReason::Create);
        let ddl = lease_ddl()
            .with_primary_pod_registry(registry)
            .with_self_pod_id("pod-self".to_string());
        ddl.check_lease_for_write(Some("tenant-a"), "coll-1")
            .await
            .expect("allowed when self holds the binding");
    }

    #[tokio::test]
    async fn every_spelling_of_a_table_asks_for_one_lease() {
        use crate::cluster::primary_pod_registry::{AssignmentReason, PrimaryPodRegistry};
        let registry = std::sync::Arc::new(PrimaryPodRegistry::new());
        registry.assign("tenant-a", "orders", "pod-other", AssignmentReason::Create);
        let ddl = lease_ddl()
            .with_primary_pod_registry(registry)
            .with_self_pod_id("pod-self".to_string());
        for name in ["orders", r#""orders""#, "public.orders"] {
            let checked = ddl.check_lease_for_write(Some("tenant-a"), name).await;
            let refused = checked.expect_err(name).to_string();
            assert!(refused.contains("pod-other"), "{name}: {refused}");
        }
    }

    #[tokio::test]
    async fn check_lease_for_write_rejects_misrouted_ddl() {
        use crate::cluster::primary_pod_registry::{AssignmentReason, PrimaryPodRegistry};
        let registry = std::sync::Arc::new(PrimaryPodRegistry::new());
        registry.assign("tenant-a", "coll-1", "pod-other", AssignmentReason::Create);
        let ddl = lease_ddl()
            .with_primary_pod_registry(registry)
            .with_self_pod_id("pod-self".to_string());
        let err = ddl
            .check_lease_for_write(Some("tenant-a"), "coll-1")
            .await
            .expect_err("misrouted DDL must be rejected");
        let msg = format!("{err}");
        assert!(msg.contains("misrouted"), "unexpected error: {msg}");
        assert!(
            msg.contains("pod-other"),
            "error should name the target pod: {msg}"
        );
    }

    #[tokio::test]
    async fn materialize_and_index_arms_all_apply_the_lease_gate() {
        use crate::cluster::primary_pod_registry::{AssignmentReason, PrimaryPodRegistry};
        let registry = std::sync::Arc::new(PrimaryPodRegistry::new());
        registry.assign("tenant-a", "coll-1", "pod-other", AssignmentReason::Create);
        let ddl = lease_ddl()
            .with_primary_pod_registry(registry)
            .with_self_pod_id("pod-self".to_string());

        let statements = [
            DdlStatement::MaterializeTable {
                name: "coll-1".to_string(),
            },
            DdlStatement::CreateIndex {
                index_name: "idx".to_string(),
                table_name: "coll-1".to_string(),
                columns: vec!["id".to_string()],
                index_type: IndexType::BTree,
                if_not_exists: false,
            },
            DdlStatement::DropIndex {
                index_name: "idx".to_string(),
                table_name: "coll-1".to_string(),
                if_exists: false,
            },
        ];

        for statement in statements {
            let err = ddl
                .execute_scoped(statement, Some("tenant-a"))
                .await
                .expect_err("every table-scoped arm must reject a foreign lease");
            assert!(err.to_string().contains("pod-other"), "{err}");
        }
    }

    struct LeaseTakeoverMaterializer {
        contender: std::sync::Arc<crate::cluster::partition_lease::PartitionLeaseManager>,
    }

    #[async_trait::async_trait]
    impl TableMaterializer for LeaseTakeoverMaterializer {
        async fn materialize(
            &self,
            table_name: &str,
            tenant: Option<&str>,
            fence: &dyn PublishFence,
        ) -> Result<String> {
            let future_ms = chrono::Utc::now().timestamp_millis() + 100;
            assert!(
                self.contender
                    .acquire(tenant.unwrap_or("default"), table_name, future_ms)
                    .await?,
                "the second pod should acquire after the first lease expires"
            );
            // The publisher's pre-commit check sees the takeover, so nothing is
            // published by the displaced pod.
            fence.check().await?;
            Ok("file:///tmp/materialized".to_string())
        }
    }

    #[tokio::test]
    async fn materialize_revalidates_after_lease_expiry_and_takeover() {
        use crate::cluster::partition_lease::{PartitionLeaseManager, PartitionLeaseStore};
        use crate::cluster::primary_pod_registry::PrimaryPodRegistry;
        use object_store::memory::InMemory;
        use proximadb_object_store::ProximaObjectStore;

        let backing: std::sync::Arc<dyn object_store::ObjectStore> =
            std::sync::Arc::new(InMemory::new());
        let store = std::sync::Arc::new(PartitionLeaseStore::new(
            ProximaObjectStore::new(backing),
            "_operator/leases",
        ));
        let registry_a = std::sync::Arc::new(PrimaryPodRegistry::new());
        let registry_b = std::sync::Arc::new(PrimaryPodRegistry::new());
        let manager_a = std::sync::Arc::new(PartitionLeaseManager::new(
            store.clone(),
            registry_a.clone(),
            "pod-a",
            10,
        ));
        let manager_b =
            std::sync::Arc::new(PartitionLeaseManager::new(store, registry_b, "pod-b", 10));
        let ddl = lease_ddl()
            .with_primary_pod_registry(registry_a)
            .with_self_pod_id("pod-a".to_string())
            .with_partition_lease_manager(manager_a)
            .with_materializer(std::sync::Arc::new(LeaseTakeoverMaterializer {
                contender: manager_b,
            }));

        let err = ddl
            .execute_scoped(
                DdlStatement::MaterializeTable {
                    name: "coll-1".to_string(),
                },
                Some("tenant-a"),
            )
            .await
            .expect_err("the pre-commit publish fence must detect the takeover");
        assert!(err.to_string().contains("pod-b"), "{err}");
    }

    #[tokio::test]
    async fn check_lease_for_write_with_manager_acquires_and_allows() {
        // With a PartitionLeaseManager attached (the production wiring when the
        // lease system is on), check_lease_for_write acquires the lease and
        // allows the write when there is no contention — the manager-attached
        // path the registry-only tests above do not cover.
        use crate::cluster::partition_lease::{PartitionLeaseManager, PartitionLeaseStore};
        use crate::cluster::primary_pod_registry::PrimaryPodRegistry;
        use object_store::memory::InMemory;
        use proximadb_object_store::ProximaObjectStore;

        let backing: std::sync::Arc<dyn object_store::ObjectStore> =
            std::sync::Arc::new(InMemory::new());
        let store = PartitionLeaseStore::new(ProximaObjectStore::new(backing), "_operator/leases");
        let registry = std::sync::Arc::new(PrimaryPodRegistry::new());
        let manager = std::sync::Arc::new(PartitionLeaseManager::new(
            std::sync::Arc::new(store),
            registry.clone(),
            "pod-self",
            10_000,
        ));
        let ddl = lease_ddl()
            .with_primary_pod_registry(registry)
            .with_self_pod_id("pod-self".to_string())
            .with_partition_lease_manager(manager);
        ddl.check_lease_for_write(Some("tenant-a"), "coll-1")
            .await
            .expect("manager acquires the lease (no contention) => Allow");
    }

    // External-location allowlist (Path Isolation, fail-closed). Serialized on
    // the shared env-gate lock: this test sets AND clears the process env var,
    // which the plain `cargo test --lib` runner shares across all tests.
    #[test]
    #[serial_test::serial]
    fn external_location_allowlist_is_fail_closed_and_boundary_aware() {
        // Unset ⇒ everything rejected (feature off by default).
        unsafe { std::env::remove_var("PROXIMADB_EXTERNAL_TABLE_ROOTS") };
        assert!(!external_location_allowed("file:///data/ext/a.parquet"));

        unsafe {
            std::env::set_var(
                "PROXIMADB_EXTERNAL_TABLE_ROOTS",
                "file:///data/ext/, s3://bucket/warehouse/",
            )
        };
        // Within an allowlisted root.
        assert!(external_location_allowed("file:///data/ext/a.parquet"));
        assert!(external_location_allowed(
            "s3://bucket/warehouse/hits/part-0.parquet"
        ));
        // Exact-root match is allowed.
        assert!(external_location_allowed("file:///data/ext"));
        // Path-boundary escape must NOT match a prefix of a sibling dir.
        assert!(!external_location_allowed(
            "file:///data/ext-evil/secret.parquet"
        ));
        // Outside any root.
        assert!(!external_location_allowed("file:///etc/passwd"));
        // Traversal is always rejected, even under an allowlisted root.
        assert!(!external_location_allowed(
            "file:///data/ext/../../etc/passwd"
        ));
        // Empty is rejected.
        assert!(!external_location_allowed("  "));

        unsafe { std::env::remove_var("PROXIMADB_EXTERNAL_TABLE_ROOTS") };
    }

    #[test]
    fn test_ddl_result_already_exists() {
        let result = DdlResult::already_exists("Table", "users");
        assert!(result.success);
        assert_eq!(result.affected_count, 0);
        assert!(result.message.contains("already exists"));
    }

    #[test]
    fn test_column_definition() {
        let col = DdlColumnDefinition {
            name: "id".to_string(),
            data_type: SqlDataType::BigInt,
            nullable: false,
            default_value: None,
            comment: Some("Primary key".to_string()),
            primary_key: true,
            unsupported_option: None,
        };

        assert_eq!(col.name, "id");
        assert!(!col.nullable);
        assert!(col.primary_key);
    }

    #[test]
    fn test_sql_data_types() {
        let vector_type = SqlDataType::Vector { dimension: 768 };
        match vector_type {
            SqlDataType::Vector { dimension } => assert_eq!(dimension, 768),
            _ => panic!("Expected Vector type"),
        }
    }

    #[test]
    fn test_sql_to_catalog_type_maps_json_and_jsonb_to_json_catalog_type() {
        let service = DdlService::new(Arc::new(CatalogManager::new()));

        let mapping_inputs = [SqlDataType::Json, SqlDataType::Jsonb];

        for sql_type in mapping_inputs {
            let (catalog_type, props) = service
                .sql_to_catalog_type(&sql_type)
                .expect("mapping json/jsonb should succeed");
            assert_eq!(catalog_type, ProximaType::Json);
            assert_eq!(props.len(), 1, "json/jsonb should preserve encoding");
        }
    }

    #[tokio::test]
    async fn test_agentic_pgwire_ddl_executes_into_catalog_schema() {
        let (_temp_dir, manager, service) = service_in_its_own_directory().await;

        service
            .execute(DdlStatement::CreateNamespace {
                namespace: vec!["default".into()],
                if_not_exists: true,
                properties: HashMap::new(),
            })
            .await
            .expect("create default namespace");

        let parser = crate::query::sql_frontend::SqlFrontendParser::new();
        let create_table = parser
            .parse_ddl(
                "CREATE TABLE IF NOT EXISTS \"agent_store\" (
                    \"record_id\" TEXT NOT NULL,
                    \"tenant_id\" TEXT NOT NULL,
                    \"payload\" JSONB NOT NULL DEFAULT '{}'::jsonb,
                    \"metadata\" JSONB NOT NULL DEFAULT '{}'::jsonb,
                    \"embedding\" VECTOR(384),
                    PRIMARY KEY (\"record_id\")
                ) WITH (
                    storage_engine = 'SST',
                    layout = 'hybrid',
                    xcatalog_namespace = 'agentic.demo',
                    schema_kind = 'agentic_mixed'
                );",
            )
            .expect("parse create table")
            .expect("ddl statement");
        service
            .execute(create_table)
            .await
            .expect("execute create table");

        for index_sql in [
            "CREATE INDEX idx_agent_store_payload_gin ON agent_store USING GIN (payload);",
            "CREATE INDEX idx_agent_store_embedding_hnsw ON agent_store USING HNSW (embedding);",
        ] {
            let statement = parser
                .parse_ddl(index_sql)
                .expect("parse create index")
                .expect("index ddl statement");
            service
                .execute(statement)
                .await
                .expect("execute create index");
        }

        let (catalog, table_id) = manager
            .resolve_table("agent_store")
            .await
            .expect("resolve table");
        let schema = catalog.get_table(&table_id).await.expect("get schema");

        assert_eq!(schema.primary_key, vec!["record_id".to_string()]);
        assert_eq!(
            schema.properties.get("storage_engine").map(String::as_str),
            Some("SST")
        );
        assert_eq!(
            schema.properties.get("layout").map(String::as_str),
            Some("hybrid")
        );
        assert_eq!(
            schema
                .properties
                .get("xcatalog_namespace")
                .map(String::as_str),
            Some("agentic.demo")
        );
        assert_eq!(
            schema.properties.get("schema_kind").map(String::as_str),
            Some("agentic_mixed")
        );

        let payload = schema
            .columns
            .iter()
            .find(|column| column.name == "payload")
            .expect("payload column");
        assert_eq!(payload.data_type, ProximaType::Json);
        assert_eq!(
            payload.properties.get("json_encoding").map(String::as_str),
            Some("jsonb")
        );

        let embedding = schema
            .columns
            .iter()
            .find(|column| column.name == "embedding")
            .expect("embedding column");
        assert_eq!(
            embedding.data_type,
            ProximaType::DenseVector {
                element: proximadb_data_model::VectorElement::Float32,
                dim: 0
            }
        );
        assert_eq!(
            embedding.properties.get("dimension").map(String::as_str),
            Some("384")
        );

        let indexes = catalog.list_indexes(&table_id).await.expect("list indexes");
        assert!(
            indexes
                .iter()
                .any(|index| index.index_type == CatalogIndexType::Gin)
        );
        assert!(
            indexes
                .iter()
                .any(|index| index.index_type == CatalogIndexType::Hnsw)
        );
    }

    /// TD-METERDIR-1 step 14: on a multi-tenant server the DDL creates nothing
    /// for a request that learned no tenant, and nothing becomes the default
    /// tenant's by silence. A named tenant's row sits in the tenant's
    /// namespace, which is its isolation; no owner is written.
    #[tokio::test]
    async fn ownerless_ddl_is_refused_on_a_multi_tenant_server() {
        let (_temp_dir, manager, ddl) = service_in_its_own_directory().await;
        assert!(
            manager.set_tenant_deployment_mode(proximadb_tenant::TenantDeploymentMode::MultiTenant)
        );
        let create_table = || {
            crate::query::sql_frontend::SqlFrontendParser::new()
                .parse_ddl("CREATE TABLE orders (id INT PRIMARY KEY)")
                .expect("parse")
                .expect("a DDL statement")
        };

        for (statement, what) in [
            (create_table(), "table 'orders'"),
            (
                DdlStatement::CreateNamespace {
                    namespace: vec!["analytics".into()],
                    if_not_exists: false,
                    properties: HashMap::new(),
                },
                "namespace 'analytics'",
            ),
            (
                DdlStatement::CreateCollection {
                    collection_name: "vectors".to_string(),
                    dimension: 8,
                    engine: None,
                    if_not_exists: false,
                    properties: HashMap::new(),
                },
                "collection 'vectors'",
            ),
        ] {
            // No tenant, or a blank one: `resolve_table_scoped` reads both as unscoped.
            for unresolved in [None, Some(""), Some("  ")] {
                let error = ddl
                    .execute_scoped(statement.clone(), unresolved)
                    .await
                    .expect_err("a request that learned no tenant is refused");
                let message = format!("{error:#}");
                assert!(
                    message.contains(&format!("TENANT_REQUIRED: cannot create {what}")),
                    "{message}"
                );
            }
        }
        let catalog = manager.default_catalog().await.expect("default catalog");
        for absent in [
            proximadb_catalog::TableIdentifier::new(vec!["default".to_string()], "orders"),
            proximadb_catalog::TableIdentifier::new(vec!["default".to_string()], "vectors"),
        ] {
            assert!(!catalog.table_exists(&absent).await.expect("table_exists"));
        }
        assert!(
            !catalog
                .namespace_exists(&["analytics".to_string()])
                .await
                .expect("namespace_exists")
        );

        // A named tenant's row is in the tenant's namespace and records no owner.
        ddl.execute_scoped(create_table(), Some("acmecorp"))
            .await
            .expect("a named tenant creates its table");
        let (catalog, id) = manager
            .resolve_table_scoped("orders", Some("acmecorp"))
            .await
            .expect("resolve in the tenant's scope");
        assert_eq!(id.namespace, vec!["acmecorp", "default"]);
        let row = catalog.get_table(&id).await.expect("row");
        assert!(!row.properties.contains_key("owner"));
    }

    /// Without a multi-tenant mode nothing changes: a request that learned no
    /// tenant creates what the default tenant reads.
    #[tokio::test]
    async fn ownerless_ddl_is_the_default_tenants_without_a_multi_tenant_mode() {
        let (_temp_dir, manager, ddl) = service_in_its_own_directory().await;
        let statement = crate::query::sql_frontend::SqlFrontendParser::new()
            .parse_ddl("CREATE TABLE orders (id INT PRIMARY KEY)")
            .expect("parse")
            .expect("a DDL statement");
        ddl.execute_scoped(statement, None)
            .await
            .expect("unscoped create");
        ddl.execute_scoped(
            DdlStatement::CreateNamespace {
                namespace: vec!["analytics".into()],
                if_not_exists: false,
                properties: HashMap::new(),
            },
            None,
        )
        .await
        .expect("unscoped namespace");

        let catalog = manager.default_catalog().await.expect("default catalog");
        assert!(
            catalog
                .table_exists(&proximadb_catalog::collection_keys::collection_key(
                    "orders", "default"
                ))
                .await
                .expect("table_exists")
        );
        assert!(
            catalog
                .namespace_exists(&["default".into(), "analytics".into()])
                .await
                .expect("namespace_exists")
        );
    }

    /// TD-METERDIR-1 step 14: `created_by` names the operator a row was
    /// created for, and a `tenant:` tag is ownership. A tenant that could set
    /// either through SQL would move its own bytes to another line in the
    /// storage listing, so the SQL door refuses them like `owner`.
    #[tokio::test]
    async fn created_by_and_ownership_are_refused_on_the_sql_door() {
        let (_temp_dir, manager, ddl) = service_in_its_own_directory().await;
        let statement = DdlStatement::CreateTable {
            table_name: "claimed".to_string(),
            columns: vec![DdlColumnDefinition {
                name: "id".to_string(),
                data_type: SqlDataType::BigInt,
                nullable: false,
                default_value: None,
                comment: None,
                primary_key: true,
                unsupported_option: None,
            }],
            constraints: Vec::new(),
            if_not_exists: false,
            properties: HashMap::from([
                ("created_by".to_string(), "operator".to_string()),
                ("owner".to_string(), "acme".to_string()),
                ("tags".to_string(), "tenant:acme".to_string()),
            ]),
        };
        let refused = ddl
            .execute_scoped(statement, Some("acme"))
            .await
            .expect_err("reserved properties are refused");
        let message = format!("{refused:#}");
        for key in ["created_by", "owner", "tags"] {
            assert!(message.contains(key), "{key} must be named: {message}");
        }
        assert!(
            !manager
                .default_catalog()
                .await
                .expect("catalog")
                .table_exists(&proximadb_catalog::TableIdentifier::new(
                    vec!["acme".to_string(), "default".to_string()],
                    "claimed",
                ))
                .await
                .expect("table_exists"),
            "a refused create writes nothing"
        );
    }

    #[tokio::test]
    async fn scoped_create_namespace_records_owning_tenant() {
        let (_temp_dir, manager, ddl) = service_in_its_own_directory().await;

        create_schema_for(&ddl, "acmecorp").await;

        let catalog = manager.default_catalog().await.expect("default catalog");
        let ns = catalog
            .get_namespace(&["acmecorp".to_string(), "analytics".to_string()])
            .await
            .expect("get tenant-scoped namespace");

        assert_eq!(ns.tenant_id.as_deref(), Some("acmecorp"));
        assert!(ns.namespace_id.is_some());
        assert!(ns.is_dr_addressable(), "namespace must be DR-addressable");
    }

    /// `CREATE SCHEMA analytics` for a tenant, through the service.
    async fn create_schema_for(ddl: &DdlService, tenant: &str) {
        ddl.execute_scoped(
            DdlStatement::CreateNamespace {
                namespace: vec!["analytics".into()],
                if_not_exists: false,
                properties: HashMap::new(),
            },
            Some(tenant),
        )
        .await
        .expect("tenant-scoped create namespace");
    }

    /// A DDL service over a catalog in a directory of its own: the setup of the tests of this
    /// module. The directory lives as long as the first of the three answers.
    async fn service_in_its_own_directory() -> (tempfile::TempDir, Arc<CatalogManager>, DdlService)
    {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let manager = Arc::new(CatalogManager::new());
        manager
            .create_native_catalog("native", temp_dir.path().to_string_lossy().as_ref())
            .await
            .expect("native catalog");
        let ddl = DdlService::new(manager.clone());
        (temp_dir, manager, ddl)
    }

    async fn run(ddl: &DdlService, sql: &str) -> DdlStatement {
        let parsed = crate::query::sql_frontend::SqlFrontendParser::new().parse_ddl(sql);
        let statement = parsed.expect("parse").expect("a DDL statement");
        ddl.execute(statement.clone()).await.expect(sql);
        statement
    }

    #[tokio::test]
    async fn a_cascade_without_a_tenant_names_its_tables_below_the_default_tenant() {
        let (_temp_dir, _manager, ddl) = service_in_its_own_directory().await;
        run(&ddl, "CREATE SCHEMA shop").await;
        run(&ddl, "CREATE TABLE shop.orders (id INT PRIMARY KEY)").await;
        let drop = crate::query::sql_frontend::SqlFrontendParser::new()
            .parse_ddl("DROP SCHEMA shop CASCADE")
            .expect("parse")
            .expect("a DDL statement");
        let names = ddl.tables_of_cascade(&drop, None).await.expect("names");
        assert_eq!(names, [r#""shop"."orders""#]);
    }

    /// The operator's drop of a tenant's namespace asks that tenant's write lease, though
    /// the namespace's entry names no tenant.
    #[tokio::test]
    async fn a_namespace_drop_over_rest_is_the_drop_of_its_tenant() {
        use crate::cluster::primary_pod_registry::{AssignmentReason, PrimaryPodRegistry};

        let (_temp_dir, manager, ddl) = service_in_its_own_directory().await;
        let namespace = vec!["acme".to_string(), "shop".to_string()];
        let catalog = manager.default_catalog().await.expect("catalog");
        catalog
            .create_namespace(&namespace, Default::default())
            .await
            .expect("namespace");
        let statement = crate::query::sql_frontend::SqlFrontendParser::new()
            .parse_ddl("CREATE TABLE shop.x (id INT PRIMARY KEY)")
            .expect("parse")
            .expect("a DDL statement");
        ddl.execute_scoped(statement, Some("acme"))
            .await
            .expect("create");
        let registry = std::sync::Arc::new(PrimaryPodRegistry::new());
        registry.assign("acme", "shop.x", "pod-other", AssignmentReason::Create);
        let ddl = ddl
            .with_primary_pod_registry(registry)
            .with_self_pod_id("pod-self".to_string());
        let error = ddl
            .drop_catalog_namespace("native", namespace.clone())
            .await
            .expect_err("another pod holds the table");
        assert!(error.to_string().contains("misrouted"), "{error:#}");
        let left = catalog.list_tables(&namespace).await.expect("list");
        assert_eq!(left.len(), 1, "{left:?}");
    }

    #[tokio::test]
    async fn a_rename_without_a_tenant_names_the_collection_as_the_table() {
        let (_temp_dir, manager, ddl) = service_in_its_own_directory().await;
        run(&ddl, "CREATE TABLE orders (id INT PRIMARY KEY)").await;
        let catalog = manager.default_catalog().await.expect("catalog");
        let (_, orders) = manager.resolve_table("orders").await.expect("orders");
        // As a table made over pgwire: it has a collection of its own.
        for (key, value) in [("collection.id", "7"), ("collection.name", "orders")] {
            let written = catalog.set_table_property(&orders, key, value).await;
            written.expect("record the collection");
        }
        run(&ddl, "ALTER TABLE orders RENAME TO sales").await;
        let (_, sales) = manager.resolve_table("sales").await.expect("sales");
        let renamed = catalog.get_table(&sales).await.expect("entry");
        assert_eq!(
            renamed
                .properties
                .get("collection.name")
                .map(String::as_str),
            Some("sales")
        );
    }

    /// `DROP SCHEMA … CASCADE` and the REST namespace drop ask for the same lease as
    /// `DROP TABLE`, for every table before the first goes.
    #[tokio::test]
    async fn a_namespace_drop_without_the_lease_of_one_table_removes_nothing() {
        use crate::cluster::primary_pod_registry::{AssignmentReason, PrimaryPodRegistry};

        let (_temp_dir, manager, ddl) = service_in_its_own_directory().await;
        run(&ddl, "CREATE SCHEMA shop").await;
        run(&ddl, "CREATE TABLE shop.a_first (id INT PRIMARY KEY)").await;
        run(&ddl, "CREATE TABLE shop.b_second (id INT PRIMARY KEY)").await;
        let registry = std::sync::Arc::new(PrimaryPodRegistry::new());
        registry.assign(
            "default",
            "shop.b_second",
            "pod-other",
            AssignmentReason::Create,
        );
        let ddl = ddl
            .with_primary_pod_registry(registry)
            .with_self_pod_id("pod-self".to_string());
        let cascade = crate::query::sql_frontend::SqlFrontendParser::new()
            .parse_ddl("DROP SCHEMA shop CASCADE")
            .expect("parse")
            .expect("a DDL statement");
        let error = ddl
            .execute(cascade)
            .await
            .expect_err("another pod holds one table");
        assert!(error.to_string().contains("misrouted"), "{error:#}");
        let namespace = vec!["default".to_string(), "shop".to_string()];
        let error = ddl
            .drop_catalog_namespace("native", namespace.clone())
            .await
            .expect_err("another pod holds one table");
        assert!(error.to_string().contains("misrouted"), "{error:#}");
        let catalog = manager.default_catalog().await.expect("catalog");
        let left = catalog.list_tables(&namespace).await.expect("list");
        assert_eq!(left.len(), 2, "{left:?}");
    }

    /// `CREATE SCHEMA` and `DROP SCHEMA` answer as PostgreSQL does, and a refused drop
    /// drops nothing.
    #[tokio::test]
    async fn schemas_are_created_and_dropped_as_in_postgresql() {
        let (_temp_dir, _manager, ddl) = service_in_its_own_directory().await;
        let parser = crate::query::sql_frontend::SqlFrontendParser::new();
        for (sql, expected) in [
            ("CREATE SCHEMA shop", "OK"),
            ("CREATE SCHEMA shop", "42P06"),
            ("CREATE SCHEMA \"Blog\"", "OK"),
            ("CREATE SCHEMA blog", "OK"),
            ("DROP SCHEMA BLOG", "3F000"),
            ("DROP SCHEMA \"Blog\", blog", "OK"),
            ("CREATE SCHEMA IF NOT EXISTS shop", "OK"),
            // `public` has its entry from the first table on, or from here.
            ("DROP SCHEMA public CASCADE", "OK"),
            ("CREATE SCHEMA public", "OK"),
            ("CREATE SCHEMA public", "42P06"),
            ("CREATE SCHEMA IF NOT EXISTS public", "OK"),
            ("CREATE SCHEMA pg_mine", "42939"),
            ("CREATE SCHEMA IF NOT EXISTS pg_catalog", "42939"),
            ("CREATE SCHEMA information_schema", "42P06"),
            ("CREATE SCHEMA IF NOT EXISTS information_schema", "OK"),
            ("DROP SCHEMA information_schema CASCADE", "2BP01"),
            ("DROP SCHEMA pg_catalog", "2BP01"),
            ("CREATE TABLE nosuch.t (id INT PRIMARY KEY)", "3F000"),
            ("CREATE TABLE shop.t (id INT PRIMARY KEY)", "OK"),
            ("CREATE TABLE t (id INT PRIMARY KEY)", "OK"),
            ("DROP SCHEMA shop", "2BP01"),
            ("DROP SCHEMA shop, nosuch CASCADE", "3F000"),
            // The table is still there: the drops above dropped nothing.
            ("DROP SCHEMA shop RESTRICT", "2BP01"),
            ("CREATE NAMESPACE shop.inner", "OK"),
            ("DROP SCHEMA shop CASCADE", "2BP01"),
            ("DROP NAMESPACE shop.inner", "OK"),
            ("DROP SCHEMA \"SHOP\" CASCADE", "3F000"),
            ("DROP SCHEMA SHOP CASCADE", "OK"),
            ("DROP SCHEMA shop", "3F000"),
            ("DROP SCHEMA IF EXISTS shop CASCADE", "OK"),
            // The schema named like the tenant is not the tenant itself.
            ("DROP SCHEMA acmecorp CASCADE", "3F000"),
            ("DROP SCHEMA public", "2BP01"),
            ("DROP SCHEMA public CASCADE", "OK"),
            ("CREATE TABLE t (id INT PRIMARY KEY)", "OK"),
            ("CREATE SCHEMA public", "42P06"),
            ("DROP TABLE t", "OK"),
            ("DROP SCHEMA public", "OK"),
        ] {
            let statement = parser.parse_ddl(sql).expect(sql).expect("a DDL statement");
            let answer = match ddl.execute_scoped(statement, Some("acmecorp")).await {
                Ok(_) => "OK",
                Err(error) => {
                    proximadb_catalog::relational::find_relational_constraint_violation(&error)
                        .unwrap_or_else(|| panic!("{sql}: {error:#}"))
                        .sqlstate()
                }
            };
            assert_eq!(answer, expected, "{sql}");
        }

        // A collection made by the DDL service follows the rule of a table.
        for (collection_name, expected) in [("nosuch.docs", Some("3F000")), ("docs", None)] {
            let statement = DdlStatement::CreateCollection {
                collection_name: collection_name.to_string(),
                dimension: 2,
                engine: None,
                if_not_exists: false,
                properties: HashMap::new(),
            };
            let made = ddl.execute_scoped(statement, Some("acmecorp")).await;
            let code = made.err().map(|error| {
                assert!(
                    error.to_string().contains("CREATE SCHEMA nosuch"),
                    "{error}"
                );
                proximadb_catalog::relational::find_relational_constraint_violation(&error)
                    .expect("a typed error")
                    .sqlstate()
            });
            assert_eq!(code, expected, "{collection_name}");
        }
    }

    #[tokio::test]
    async fn scoped_drop_namespace_uses_tenant_prefixed_namespace() {
        let (_temp_dir, manager, ddl) = service_in_its_own_directory().await;

        create_schema_for(&ddl, "acmecorp").await;

        ddl.execute_scoped(
            DdlStatement::DropNamespace {
                namespaces: vec![vec!["analytics".into()]],
                if_exists: false,
                cascade: false,
            },
            Some("acmecorp"),
        )
        .await
        .expect("tenant-scoped drop namespace");

        let catalog = manager.default_catalog().await.expect("default catalog");
        assert!(
            !catalog
                .namespace_exists(&["acmecorp".to_string(), "analytics".to_string()])
                .await
                .expect("namespace_exists"),
            "tenant-scoped DROP NAMESPACE must remove the tenant-prefixed namespace"
        );
    }

    #[tokio::test]
    async fn test_pgwire_table_options_shape_oltp_olap_htap_and_open_table_layouts() {
        let (_temp_dir, manager, service) = service_in_its_own_directory().await;

        let parser = crate::query::sql_frontend::SqlFrontendParser::new();
        let create_table = parser
            .parse_ddl(
                "CREATE TABLE facts (
                    id BIGINT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    payload JSONB,
                    embedding VECTOR(4)
                ) WITH (
                    workload = 'htap',
                    layout = 'pax',
                    compute_route = 'datafusion-local',
                    partitioning = 'tenant_id,bucket',
                    isolation = 'snapshot-isolation',
                    freshness_sla = '5s',
                    projection_freshness = 'bounded_lag',
                    projection_max_lag_ms = 250,
                    policy_boundary = 'engine-enforced',
                    open_table_format = 'iceberg',
                    ownership = 'projection',
                    location = 's3://warehouse/facts',
                    refresh = 'manual'
                );",
            )
            .expect("parse create table")
            .expect("ddl statement");

        service
            .execute(create_table)
            .await
            .expect("execute create table");

        let (catalog, table_id) = manager.resolve_table("facts").await.expect("resolve table");
        let schema = catalog.get_table(&table_id).await.expect("get schema");

        assert_eq!(schema.workload_profile, CatalogWorkloadProfile::Htap);
        assert_eq!(
            schema.storage_specialization,
            CatalogStorageSpecialization::PaxRowFamily
        );
        assert_eq!(
            schema.properties.get("compute_route").map(String::as_str),
            Some("datafusion-local")
        );
        assert_eq!(
            schema.properties.get("partitioning").map(String::as_str),
            Some("tenant_id,bucket")
        );
        assert_eq!(
            schema
                .relational_capabilities
                .transaction_profile
                .as_deref(),
            Some("snapshot-isolation")
        );
        assert_eq!(
            schema.properties.get("freshness_sla").map(String::as_str),
            Some("5s")
        );
        assert_eq!(
            schema.properties.get("policy_boundary").map(String::as_str),
            Some("engine-enforced")
        );
        assert!(
            schema
                .storage_layouts
                .iter()
                .any(|layout| layout.name == "primary"
                    && layout.layout_kind == CatalogStorageLayoutKind::Pax)
        );
        assert!(
            schema
                .storage_layouts
                .iter()
                .any(|layout| layout.name == "vector_ann"
                    && layout.layout_kind == CatalogStorageLayoutKind::VectorAnn)
        );
        assert!(
            schema
                .storage_layouts
                .iter()
                .any(|layout| layout.name == "json_path"
                    && layout.layout_kind == CatalogStorageLayoutKind::Columnar)
        );
        assert!(schema.storage_layouts.iter().any(|layout| {
            layout.name == "open_table"
                && layout.authority == CatalogAuthorityMode::ProjectionPublication
                && layout.physical_format == CatalogPhysicalFormat::Iceberg
                && layout.location.as_deref() == Some("s3://warehouse/facts")
        }));
        assert!(schema.projections.iter().any(|projection| {
            projection.name == "vector_ann"
                && projection.freshness == ProjectionFreshness::BoundedLag
                && projection.max_lag_ms == Some(250)
        }));
    }

    #[tokio::test]
    async fn test_pgwire_options_can_select_sst_for_legacy_vector_specialty() {
        let (_temp_dir, manager, service) = service_in_its_own_directory().await;

        let parser = crate::query::sql_frontend::SqlFrontendParser::new();
        let create_table = parser
            .parse_ddl(
                "CREATE TABLE vec_sst (
                    id TEXT PRIMARY KEY,
                    embedding VECTOR(8)
                ) WITH (
                    workload = 'vector',
                    storage_engine = 'sst'
                );",
            )
            .expect("parse create table")
            .expect("ddl statement");

        service
            .execute(create_table)
            .await
            .expect("execute create table");

        let (catalog, table_id) = manager
            .resolve_table("vec_sst")
            .await
            .expect("resolve table");
        let schema = catalog.get_table(&table_id).await.expect("get schema");

        assert_eq!(schema.workload_profile, CatalogWorkloadProfile::Vector);
        assert_eq!(
            schema.storage_specialization,
            CatalogStorageSpecialization::LsmWriteOptimized
        );
        assert!(schema.storage_layouts.iter().any(|layout| {
            layout.name == "primary"
                && layout.layout_kind == CatalogStorageLayoutKind::LsmRecord
                && layout.physical_format == CatalogPhysicalFormat::Sst
        }));
        assert!(
            schema
                .storage_layouts
                .iter()
                .any(|layout| layout.name == "vector_ann")
        );
    }

    // ── canonical_embedding_precision via WITH (...) properties ───────────────
    //
    // pgwire SQL clients write
    //   CREATE TABLE t (...) WITH (canonical_embedding_precision = 'fp16')
    // which lands on DdlStatement::CreateTable.properties. The handler
    // path tested below is what `apply_proto_enum_workarounds` is for
    // the REST/gRPC route, and what
    // `services::collection::manager.rs::catalog_schema_from_collection`
    // is for the proto CollectionConfig path.

    async fn create_with_precision_property(value: &str) -> proximadb_records::EmbeddingScalarType {
        let manager = Arc::new(CatalogManager::new());
        // Unique tempdir per test (SOLID test-hygiene mandate 17c): the four
        // precision-variant tests run as THREADS under plain `cargo test`, and
        // a shared /tmp catalog path made whoever created it second panic —
        // a schedule-sensitive flake. Leak the dir: the catalog outlives this fn.
        let tmp = tempfile::tempdir().expect("tempdir");
        let url = format!("file://{}", tmp.path().display());
        std::mem::forget(tmp);
        manager
            .create_native_catalog("default", &url)
            .await
            .expect("create catalog");
        let service = DdlService::new(manager.clone());

        let mut properties = HashMap::new();
        properties.insert(
            "canonical_embedding_precision".to_string(),
            value.to_string(),
        );

        let stmt = DdlStatement::CreateTable {
            table_name: format!(
                "ddl_precision_{}_{}",
                value.replace('-', "_"),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ),
            columns: vec![DdlColumnDefinition {
                name: "id".to_string(),
                data_type: SqlDataType::BigInt,
                nullable: false,
                default_value: None,
                comment: None,
                primary_key: true,
                unsupported_option: None,
            }],
            constraints: vec![],
            if_not_exists: false,
            properties,
        };

        let table_name = match &stmt {
            DdlStatement::CreateTable { table_name, .. } => table_name.clone(),
            _ => unreachable!(),
        };

        service.execute(stmt).await.expect("execute create table");

        let (catalog, table_id) = manager
            .resolve_table(&table_name)
            .await
            .expect("resolve table");
        catalog
            .get_table(&table_id)
            .await
            .expect("get schema")
            .canonical_embedding_precision
    }

    #[tokio::test]
    async fn create_table_with_canonical_embedding_precision_fp16() {
        assert_eq!(
            create_with_precision_property("fp16").await,
            proximadb_records::EmbeddingScalarType::Fp16
        );
    }

    #[tokio::test]
    async fn create_table_with_canonical_embedding_precision_bf16() {
        assert_eq!(
            create_with_precision_property("bf16").await,
            proximadb_records::EmbeddingScalarType::Bf16
        );
    }

    #[tokio::test]
    async fn create_table_with_canonical_embedding_precision_int8() {
        assert_eq!(
            create_with_precision_property("int8").await,
            proximadb_records::EmbeddingScalarType::Int8Scalar
        );
    }

    #[tokio::test]
    async fn create_table_with_canonical_embedding_precision_uint8() {
        assert_eq!(
            create_with_precision_property("uint8").await,
            proximadb_records::EmbeddingScalarType::UInt8Scalar
        );
    }

    #[tokio::test]
    async fn create_table_with_canonical_embedding_precision_screaming_label() {
        // The proto-generated SCREAMING form ("EMBEDDING_PRECISION_FP16")
        // should normalize the same way as "fp16".
        assert_eq!(
            create_with_precision_property("EMBEDDING_PRECISION_FP16").await,
            proximadb_records::EmbeddingScalarType::Fp16
        );
    }

    #[tokio::test]
    async fn create_table_with_canonical_embedding_precision_aliases() {
        // SDKs and users send a variety of shorthand — accept all.
        assert_eq!(
            create_with_precision_property("f16").await,
            proximadb_records::EmbeddingScalarType::Fp16
        );
        assert_eq!(
            create_with_precision_property("half").await,
            proximadb_records::EmbeddingScalarType::Fp16
        );
        assert_eq!(
            create_with_precision_property("float16").await,
            proximadb_records::EmbeddingScalarType::Fp16
        );
    }

    #[tokio::test]
    async fn create_table_unknown_precision_value_falls_back_to_fp32_silently() {
        // Don't fail CREATE TABLE on a typo — log a warn and use the
        // legacy fp32 path. This matches the proto enum behavior
        // (Unspecified → Fp32 default).
        assert_eq!(
            create_with_precision_property("bogus_precision").await,
            proximadb_records::EmbeddingScalarType::Fp32
        );
    }

    #[tokio::test]
    async fn create_table_without_precision_property_defaults_to_fp32() {
        // No WITH option set → legacy fp32 (no behavior change for
        // existing CREATE TABLE statements).
        let manager = Arc::new(CatalogManager::new());
        // Unique tempdir (mandate 17c) — see create_with_precision_property.
        let tmp = tempfile::tempdir().expect("tempdir");
        let url = format!("file://{}", tmp.path().display());
        std::mem::forget(tmp);
        manager
            .create_native_catalog("default", &url)
            .await
            .expect("create catalog");
        let service = DdlService::new(manager.clone());

        let stmt = DdlStatement::CreateTable {
            table_name: format!(
                "ddl_precision_default_{}",
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ),
            columns: vec![DdlColumnDefinition {
                name: "id".to_string(),
                data_type: SqlDataType::BigInt,
                nullable: false,
                default_value: None,
                comment: None,
                primary_key: true,
                unsupported_option: None,
            }],
            constraints: vec![],
            if_not_exists: false,
            properties: HashMap::new(),
        };

        let table_name = match &stmt {
            DdlStatement::CreateTable { table_name, .. } => table_name.clone(),
            _ => unreachable!(),
        };

        service.execute(stmt).await.expect("execute create table");

        let (catalog, table_id) = manager.resolve_table(&table_name).await.expect("resolve");
        let schema = catalog.get_table(&table_id).await.expect("get schema");
        assert_eq!(
            schema.canonical_embedding_precision,
            proximadb_records::EmbeddingScalarType::Fp32
        );
    }

    // ─────────────────────────────────────────────────────────────────
    // CREATE / DROP RANK PROFILE (commit 4/5 of R-7c production wiring)
    // ─────────────────────────────────────────────────────────────────

    fn rank_pipeline_for_tests() -> (
        Arc<dyn crate::services::RankProfileStore>,
        Arc<crate::network::rest::canonical::rank::RankServices>,
    ) {
        use crate::core::search::hybrid::FusionStrategy;
        use crate::network::rest::canonical::rank::{
            HybridCoordinatorAdapter, MockRangeCandidateProvider, RankServices,
        };
        use crate::services::record_store::TableWalAppender;
        use crate::services::{CanonicalWalRankProfileStore, MemoryTableWalAppender};

        // In-memory rank-profile store backed by `MemoryTableWalAppender` so
        // the DDL service can install + remove profiles without a temp dir.
        let appender: Arc<dyn TableWalAppender> = Arc::new(MemoryTableWalAppender::new());
        let store: Arc<dyn crate::services::RankProfileStore> =
            Arc::new(CanonicalWalRankProfileStore::new(appender));

        // RankServices with a fixed-range candidate provider so the
        // `with_rank_services` builder has a working stub to attach. The
        // candidates aren't exercised by these DDL tests; only the registry
        // + blueprint factory matter.
        let candidates: Arc<dyn crate::network::rest::canonical::rank::CandidateProvider> =
            Arc::new(MockRangeCandidateProvider::default());
        // The HybridCoordinatorAdapter isn't used here but matches the
        // production wiring shape so the test stays close to production.
        let _adapter = Arc::new(HybridCoordinatorAdapter::new(
            FusionStrategy::ReciprocalRank { k: 60 },
            Arc::new(NoopHybridBackend),
        ));
        let services = Arc::new(RankServices::new(candidates));
        (store, services)
    }

    struct NoopHybridBackend;

    #[async_trait::async_trait]
    impl crate::network::rest::canonical::rank::HybridSearchBackend for NoopHybridBackend {
        async fn scope_collection(
            &self,
            collection: &str,
            _request_tenant: &str,
        ) -> proximadb_rank_core::RankResult<String> {
            Ok(collection.to_string())
        }
        async fn bm25_search(
            &self,
            _collection: &str,
            _query: &str,
        ) -> proximadb_rank_core::RankResult<Vec<crate::core::search::hybrid::BM25Result>> {
            Ok(Vec::new())
        }

        async fn vector_search(
            &self,
            _collection: &str,
            _vector: &[f32],
        ) -> proximadb_rank_core::RankResult<Vec<crate::core::search::hybrid::VectorResult>>
        {
            Ok(Vec::new())
        }
    }

    const VALID_PROFILE_TOML: &str = "[first_phase]\nexpression = \"1.0\"\nheap_size = 50\n";
    const BROKEN_PROFILE_TOML: &str = "[first_phase]\nexpression = \"definitely_not_a_feature(\\\"missing\\\")\"\nheap_size = 50\n";

    #[tokio::test]
    async fn create_rank_profile_installs_into_store_and_registry() {
        let (store, services) = rank_pipeline_for_tests();
        let ddl = DdlService::new(Arc::new(CatalogManager::new()))
            .with_rank_profile_store(store.clone())
            .with_rank_services(services.clone());

        let result = ddl
            .execute(DdlStatement::CreateRankProfile {
                name: "basic".to_string(),
                spec_toml: VALID_PROFILE_TOML.to_string(),
                if_not_exists: false,
            })
            .await
            .expect("CREATE RANK PROFILE should succeed");
        assert!(result.success);
        assert_eq!(result.message, "CREATE RANK PROFILE basic");

        assert!(store.get("basic").await.unwrap().is_some());
        assert!(services.profile_registry.get("basic").is_some());
    }

    #[tokio::test]
    async fn create_rank_profile_if_not_exists_is_idempotent() {
        let (store, services) = rank_pipeline_for_tests();
        let ddl = DdlService::new(Arc::new(CatalogManager::new()))
            .with_rank_profile_store(store.clone())
            .with_rank_services(services.clone());

        ddl.execute(DdlStatement::CreateRankProfile {
            name: "idempotent".to_string(),
            spec_toml: VALID_PROFILE_TOML.to_string(),
            if_not_exists: false,
        })
        .await
        .unwrap();
        let first = store.get("idempotent").await.unwrap().unwrap();

        let result = ddl
            .execute(DdlStatement::CreateRankProfile {
                name: "idempotent".to_string(),
                spec_toml: VALID_PROFILE_TOML.to_string(),
                if_not_exists: true,
            })
            .await
            .expect("IF NOT EXISTS should not error on existing");
        assert!(result.success);
        assert_eq!(result.affected_count, 0);

        let second = store.get("idempotent").await.unwrap().unwrap();
        assert_eq!(
            first.version, second.version,
            "IF NOT EXISTS must not bump version when the profile already exists"
        );
    }

    #[tokio::test]
    async fn create_rank_profile_rejects_uncompilable_spec_without_persisting() {
        let (store, services) = rank_pipeline_for_tests();
        let ddl = DdlService::new(Arc::new(CatalogManager::new()))
            .with_rank_profile_store(store.clone())
            .with_rank_services(services.clone());

        let err = ddl
            .execute(DdlStatement::CreateRankProfile {
                name: "broken".to_string(),
                spec_toml: BROKEN_PROFILE_TOML.to_string(),
                if_not_exists: false,
            })
            .await
            .expect_err("CREATE RANK PROFILE with unresolvable feature must fail");
        assert!(err.to_string().contains("compile failed"));

        // Catalog must NOT contain a partial install.
        assert!(
            store.get("broken").await.unwrap().is_none(),
            "uncompilable profile must not be written to the catalog"
        );
        assert!(services.profile_registry.get("broken").is_none());
    }

    #[tokio::test]
    async fn create_rank_profile_without_store_returns_clean_error() {
        let ddl = DdlService::new(Arc::new(CatalogManager::new()));
        let err = ddl
            .execute(DdlStatement::CreateRankProfile {
                name: "x".to_string(),
                spec_toml: VALID_PROFILE_TOML.to_string(),
                if_not_exists: false,
            })
            .await
            .expect_err("DDL service without rank store should reject the statement");
        assert!(err.to_string().contains("not configured"));
    }

    #[tokio::test]
    async fn drop_rank_profile_removes_from_store_and_registry() {
        let (store, services) = rank_pipeline_for_tests();
        let ddl = DdlService::new(Arc::new(CatalogManager::new()))
            .with_rank_profile_store(store.clone())
            .with_rank_services(services.clone());

        ddl.execute(DdlStatement::CreateRankProfile {
            name: "doomed".to_string(),
            spec_toml: VALID_PROFILE_TOML.to_string(),
            if_not_exists: false,
        })
        .await
        .unwrap();

        let result = ddl
            .execute(DdlStatement::DropRankProfile {
                name: "doomed".to_string(),
                if_exists: false,
            })
            .await
            .unwrap();
        assert!(result.success);
        assert_eq!(result.message, "DROP RANK PROFILE doomed");
        assert!(store.get("doomed").await.unwrap().is_none());
        assert!(services.profile_registry.get("doomed").is_none());
    }

    #[tokio::test]
    async fn drop_rank_profile_if_exists_is_noop_for_missing() {
        let (store, services) = rank_pipeline_for_tests();
        let ddl = DdlService::new(Arc::new(CatalogManager::new()))
            .with_rank_profile_store(store)
            .with_rank_services(services);

        let result = ddl
            .execute(DdlStatement::DropRankProfile {
                name: "ghost".to_string(),
                if_exists: true,
            })
            .await
            .expect("IF EXISTS must not error on missing profile");
        assert!(result.success);
        assert_eq!(result.affected_count, 0);
    }

    #[tokio::test]
    async fn drop_rank_profile_without_if_exists_errors_for_missing() {
        let (store, services) = rank_pipeline_for_tests();
        let ddl = DdlService::new(Arc::new(CatalogManager::new()))
            .with_rank_profile_store(store)
            .with_rank_services(services);

        let err = ddl
            .execute(DdlStatement::DropRankProfile {
                name: "ghost".to_string(),
                if_exists: false,
            })
            .await
            .expect_err("DROP without IF EXISTS must fail for missing profile");
        assert!(err.to_string().contains("does not exist"));
    }

    #[tokio::test]
    async fn create_function_registers_sql_bodied_scalar() {
        // F5 slice 3: CREATE FUNCTION lowers the body and registers a SQL-bodied scalar in the
        // shared registry — so the user function is then dispatchable (and runs on both engines).
        let ddl = DdlService::new(Arc::new(CatalogManager::new()));
        ddl.execute(DdlStatement::CreateFunction {
            name: "triple".to_string(),
            params: vec![("x".to_string(), ProximaType::Int64)],
            return_ty: ProximaType::Int64,
            body: "x * 3".to_string(),
            or_replace: false,
        })
        .await
        .expect("CREATE FUNCTION triple");

        use proximadb_data_model::ProximaValue;
        let def = proximadb_functions::builtins()
            .lookup_scalar("triple")
            .expect("triple registered");
        let out = (def.kernel)(&[ProximaValue::Int64(7)]).expect("triple eval");
        assert_eq!(out, ProximaValue::Int64(21));

        // Re-creating without OR REPLACE fails.
        assert!(
            ddl.execute(DdlStatement::CreateFunction {
                name: "triple".to_string(),
                params: vec![("x".to_string(), ProximaType::Int64)],
                return_ty: ProximaType::Int64,
                body: "x * 4".to_string(),
                or_replace: false,
            })
            .await
            .is_err()
        );
    }

    #[test]
    fn create_function_persists_to_durable_catalog() {
        // F5: with a durable catalog attached, CREATE FUNCTION persists the definition (so boot
        // recovery can re-register it) in addition to the live registration.
        //
        // Hang-prone under the multi-threaded `#[tokio::test]` runtime (CI worker-thread
        // shutdown race) — runs on an isolated single-threaded runtime with a bounded
        // timeout via `test_runtime` (see CLAUDE.md #11 streaming-hang flake).
        crate::query::execution::test_runtime::run_with_timeout(30, async {
            use crate::services::canonical_wal::FramedTableWalAppender;
            let dir = tempfile::tempdir().unwrap();
            let appender = Arc::new(
                FramedTableWalAppender::open(dir.path().join("fns.wal"))
                    .await
                    .unwrap(),
            );
            let store = Arc::new(crate::services::CanonicalWalFunctionStore::new(appender));
            let ddl =
                DdlService::new(Arc::new(CatalogManager::new())).with_function_store(store.clone());

            ddl.execute(DdlStatement::CreateFunction {
                name: "quad".to_string(),
                params: vec![("x".to_string(), ProximaType::Int64)],
                return_ty: ProximaType::Int64,
                body: "x * 4".to_string(),
                or_replace: false,
            })
            .await
            .expect("CREATE FUNCTION quad");

            use crate::services::FunctionStore;
            let persisted = store.list_all().await.unwrap();
            assert_eq!(persisted.len(), 1);
            assert_eq!(persisted[0].name, "quad");
            assert_eq!(persisted[0].body, "x * 4");
        });
    }

    /// Every DDL statement answers a quoted reserved name as it answers the unquoted one.
    #[tokio::test]
    async fn a_reserved_name_is_reserved_however_it_is_quoted() {
        let dir = tempfile::tempdir().unwrap();
        let manager = Arc::new(CatalogManager::new());
        let path = dir.path().to_str().unwrap();
        manager
            .create_native_catalog("default", path)
            .await
            .unwrap();
        manager.set_default_catalog("default").await.unwrap();
        let ddl = DdlService::new(manager);
        let parser = crate::query::sql_frontend::SqlFrontendParser::new();

        let mut controls = 0;
        for statement in [
            "CREATE SCHEMA {s}",
            "DROP SCHEMA {s} CASCADE",
            "CREATE TABLE {s}.t (id BIGINT PRIMARY KEY)",
            "DROP TABLE {s}.t",
            "ALTER TABLE {s}.t ADD COLUMN c TEXT",
            "ALTER TABLE {s}.t MATERIALIZE",
            "COMPACT TABLE {s}.t",
        ] {
            for reserved in ["__graph_collections", "pg_x", "information_schema"] {
                let mut answers = Vec::new();
                // The last is a schema that is not reserved, new for each case.
                controls += 1;
                for written in [
                    reserved.to_string(),
                    format!(r#""{reserved}""#),
                    format!("nosuch{controls}"),
                ] {
                    let sql = statement.replace("{s}", &written);
                    let parsed = parser.parse_ddl(&sql).expect(&sql).expect(&sql);
                    let answer = ddl.execute_scoped(parsed, Some("acme")).await;
                    let answer = match answer {
                        Ok(done) => format!("done: {done:?}"),
                        Err(refused) => format!("refused: {refused}"),
                    };
                    let answer = answer.replace(['"', '\\'], "");
                    answers.push(answer.replace(&written.replace('"', ""), "S"));
                }
                let case = format!("{statement} on {reserved}");
                assert_eq!(answers[0], answers[1], "{case}");
                // `pg_` is refused on CREATE SCHEMA, `information_schema` on both. The
                // graphs' level is hidden from DROP and ALTER TABLE: not there.
                let hidden = ["DROP TABLE", "ALTER TABLE {s}.t ADD"];
                if (reserved == "__graph_collections"
                    && !hidden.iter().any(|start| statement.starts_with(start)))
                    || statement.starts_with("CREATE SCHEMA")
                    || (statement.starts_with("DROP SCHEMA") && reserved == "information_schema")
                {
                    assert_ne!(answers[0], answers[2], "{case}");
                }
            }
        }
    }

    #[tokio::test]
    async fn ddl_refuses_internal_graph_namespace_and_reserved_graph_properties() {
        let dir = tempfile::tempdir().unwrap();
        let manager = Arc::new(CatalogManager::new());
        manager
            .create_native_catalog("default", dir.path().to_str().unwrap())
            .await
            .unwrap();
        manager.set_default_catalog("default").await.unwrap();
        let ddl = DdlService::new(manager.clone());

        // Creating or dropping `__graph_collections` namespace via DDL is refused.
        assert!(
            ddl.execute_scoped(
                DdlStatement::CreateNamespace {
                    namespace: vec![proximadb_catalog::GRAPH_COLLECTIONS_NAMESPACE.into()],
                    if_not_exists: false,
                    properties: HashMap::new(),
                },
                Some("acme"),
            )
            .await
            .is_err()
        );
        assert!(
            ddl.execute_scoped(
                DdlStatement::DropNamespace {
                    namespaces: vec![vec![proximadb_catalog::GRAPH_COLLECTIONS_NAMESPACE.into()]],
                    if_exists: true,
                    cascade: true,
                },
                Some("acme"),
            )
            .await
            .is_err()
        );

        // However the name is quoted: the reserved level is read from its parts.
        let quoted = format!(r#""{}".t"#, proximadb_catalog::GRAPH_COLLECTIONS_NAMESPACE);
        for statement in [
            DdlStatement::CompactTable {
                name: quoted.clone(),
                full: false,
            },
            DdlStatement::MaterializeTable {
                name: quoted.clone(),
            },
        ] {
            let refused = ddl.execute_scoped(statement, Some("acme")).await;
            let refused = refused.expect_err(&quoted).to_string();
            assert!(refused.contains("reserved"), "{refused}");
        }

        let id_col = || DdlColumnDefinition {
            name: "id".to_string(),
            data_type: SqlDataType::BigInt,
            nullable: false,
            default_value: None,
            comment: None,
            primary_key: true,
            unsupported_option: None,
        };

        // Creating a table inside `__graph_collections` is refused.
        assert!(
            ddl.execute_scoped(
                DdlStatement::CreateTable {
                    table_name: format!(
                        "{}.hijack",
                        proximadb_catalog::GRAPH_COLLECTIONS_NAMESPACE
                    ),
                    columns: vec![id_col()],
                    constraints: vec![],
                    if_not_exists: false,
                    properties: HashMap::new(),
                },
                Some("acme"),
            )
            .await
            .is_err()
        );

        // Setting reserved `graph.*` properties via CREATE TABLE / ALTER TABLE is refused.
        let mut graph_props = HashMap::new();
        graph_props.insert(
            "graph.metadata_json".to_string(),
            r#"{"graph_id":"victim/prod"}"#.to_string(),
        );
        let create_err = ddl
            .execute_scoped(
                DdlStatement::CreateTable {
                    table_name: "ordinary".to_string(),
                    columns: vec![id_col()],
                    constraints: vec![],
                    if_not_exists: false,
                    properties: graph_props,
                },
                Some("acme"),
            )
            .await
            .expect_err("CREATE TABLE with graph.metadata_json must be refused");
        assert!(
            create_err.to_string().contains("graph.metadata_json"),
            "unexpected error: {create_err}"
        );

        // Create clean table then verify ALTER TABLE SET ('graph.metadata_json' = ...) is refused.
        ddl.execute_scoped(
            DdlStatement::CreateTable {
                table_name: "ordinary".to_string(),
                columns: vec![id_col()],
                constraints: vec![],
                if_not_exists: false,
                properties: HashMap::new(),
            },
            Some("acme"),
        )
        .await
        .expect("clean CREATE TABLE succeeds");

        let alter_err = ddl
            .execute_scoped(
                DdlStatement::AlterTable {
                    table_name: "ordinary".to_string(),
                    changes: vec![AlterTableChange::SetTableOption {
                        key: "graph.metadata_json".to_string(),
                        value: r#"{"graph_id":"victim/prod"}"#.to_string(),
                    }],
                },
                Some("acme"),
            )
            .await
            .expect_err("ALTER TABLE setting graph.metadata_json must be refused");
        assert!(
            alter_err.to_string().contains("graph.metadata_json"),
            "unexpected error: {alter_err}"
        );
    }

    /// ADR-106 D1 & D3:
    /// 1. Dropping a table with a recorded warehouse publication removes the
    ///    publication prefix with zero false "not deleted" warnings.
    /// 2. Dropping an external table with a recorded derived backing prefix
    ///    keeps the outside location, emits a D3 warning, and empties the
    ///    derived prefix.
    /// 3. `DROP NAMESPACE ... CASCADE` removes child tables' owned files too.
    #[tokio::test]
    async fn adr_106_sql_drop_table_and_namespace_cascade_follow_decide_drop() {
        use object_store::ObjectStoreExt;
        use proximadb_catalog::{
            CatalogAuthorityMode, CatalogPhysicalFormat, CatalogStorageLayout, OwnedPrefixKind,
            OwnedStoragePrefix, TableIdentifier,
        };

        let (_dir, manager, store, ddl) = super::test_ddl_with_in_memory_s3().await;
        let catalog = manager.default_catalog().await.unwrap();

        let create_tbl = |name: &str| {
            let ddl = Arc::clone(&ddl);
            let sql = format!("CREATE TABLE {name} (id BIGINT PRIMARY KEY)");
            async move {
                let stmt = crate::query::sql_frontend::SqlFrontendParser::new()
                    .parse_ddl(&sql)
                    .unwrap()
                    .unwrap();
                ddl.execute_scoped(stmt, Some("acme")).await.unwrap();
            }
        };

        // 1. Table with recorded WarehousePublication prefix.
        create_tbl("published_sales").await;
        let pub_id = TableIdentifier::new(
            vec!["acme".to_string(), "default".to_string()],
            "published_sales",
        );
        let pub_prefix = "s3://wh/data/acme/ns_default/pub1";
        catalog
            .set_storage_layouts(
                &pub_id,
                vec![
                    CatalogStorageLayout::proxima_authoritative_pax("primary"),
                    CatalogStorageLayout::projection_publication(
                        "parquet-snapshot",
                        CatalogPhysicalFormat::Parquet,
                        format!("{pub_prefix}/data"),
                    ),
                ],
            )
            .await
            .unwrap();
        catalog
            .record_owned_prefix(
                &pub_id,
                OwnedStoragePrefix::new(
                    pub_prefix,
                    CatalogAuthorityMode::ProjectionPublication,
                    OwnedPrefixKind::WarehousePublication,
                ),
            )
            .await
            .unwrap();
        store
            .put(
                &"data/acme/ns_default/pub1/data/part0.parquet".into(),
                "p".into(),
            )
            .await
            .unwrap();
        store
            .put(
                &"data/acme/ns_default/pub1/metadata/v1.metadata.json".into(),
                "{}".into(),
            )
            .await
            .unwrap();

        let drop_pub = ddl
            .execute_scoped(
                DdlStatement::DropTable {
                    table_name: "published_sales".to_string(),
                    if_exists: false,
                    purge: false,
                },
                Some("acme"),
            )
            .await
            .unwrap()
            .finished()
            .await;
        assert!(
            drop_pub.warnings.is_empty(),
            "warnings: {:?}",
            drop_pub.warnings
        );
        assert!(
            store
                .head(&"data/acme/ns_default/pub1/data/part0.parquet".into())
                .await
                .is_err(),
            "published Parquet data must be deleted"
        );
        assert!(
            store
                .head(&"data/acme/ns_default/pub1/metadata/v1.metadata.json".into())
                .await
                .is_err(),
            "published Iceberg metadata must be deleted"
        );

        // 2. External table with derived backing prefix + purge=true.
        create_tbl("ext_orders").await;
        let ext_id = TableIdentifier::new(
            vec!["acme".to_string(), "default".to_string()],
            "ext_orders",
        );
        catalog
            .set_storage_layouts(
                &ext_id,
                vec![CatalogStorageLayout::external_authoritative(
                    "external",
                    CatalogPhysicalFormat::Parquet,
                    "s3://wh/lake/orders",
                )],
            )
            .await
            .unwrap();
        catalog
            .record_owned_prefix(
                &ext_id,
                OwnedStoragePrefix::new(
                    "s3://wh/own/acme/99",
                    CatalogAuthorityMode::RebuildableProjection,
                    OwnedPrefixKind::CollectionRoot,
                ),
            )
            .await
            .unwrap();
        store
            .put(&"lake/orders/a.parquet".into(), "external".into())
            .await
            .unwrap();
        store
            .put(&"own/acme/99/data/L0.pax".into(), "derived".into())
            .await
            .unwrap();

        let drop_ext = ddl
            .execute_scoped(
                DdlStatement::DropTable {
                    table_name: "ext_orders".to_string(),
                    if_exists: false,
                    purge: true,
                },
                Some("acme"),
            )
            .await
            .unwrap()
            .finished()
            .await;
        assert!(
            drop_ext
                .warnings
                .iter()
                .any(|w| w.contains("s3://wh/lake/orders") && w.contains("purge ignored")),
            "expected D3 warning naming external location, got {:?}",
            drop_ext.warnings
        );
        assert!(
            store.head(&"lake/orders/a.parquet".into()).await.is_ok(),
            "external data must never be deleted even with PURGE"
        );
        assert!(
            store.head(&"own/acme/99/data/L0.pax".into()).await.is_err(),
            "derived backing prefix must be emptied on external table drop"
        );

        // 3. DROP NAMESPACE ... CASCADE deletes child table's owned files.
        ddl.execute_scoped(
            DdlStatement::CreateNamespace {
                namespace: vec!["analytics".into()],
                if_not_exists: false,
                properties: HashMap::new(),
            },
            Some("acme"),
        )
        .await
        .unwrap();
        create_tbl("analytics.child_tbl").await;
        let child_id = TableIdentifier::new(
            vec!["acme".to_string(), "analytics".to_string()],
            "child_tbl",
        );
        catalog
            .record_owned_prefix(
                &child_id,
                OwnedStoragePrefix::new(
                    "s3://wh/own/acme/child1",
                    CatalogAuthorityMode::ProximaAuthoritative,
                    OwnedPrefixKind::CollectionRoot,
                ),
            )
            .await
            .unwrap();
        store
            .put(&"own/acme/child1/data/L0.pax".into(), "child".into())
            .await
            .unwrap();

        let drop_ns = ddl
            .execute_scoped(
                DdlStatement::DropNamespace {
                    namespaces: vec![vec!["analytics".into()]],
                    if_exists: false,
                    cascade: true,
                },
                Some("acme"),
            )
            .await
            .unwrap()
            .finished()
            .await;
        assert!(drop_ns.success);
        assert!(
            !catalog.table_exists(&child_id).await.unwrap(),
            "child table must be removed"
        );
        assert!(
            store
                .head(&"own/acme/child1/data/L0.pax".into())
                .await
                .is_err(),
            "DROP NAMESPACE CASCADE must delete child table files"
        );
    }
}
