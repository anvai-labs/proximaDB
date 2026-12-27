//! DML (Data Manipulation Language) Service
//!
//! Provides SQL DML operations that integrate with the catalog and storage system:
//! - INSERT INTO ... VALUES (...)
//! - UPDATE ... SET ... WHERE ...
//! - DELETE FROM ... WHERE ...
//! - UPSERT / INSERT ... ON CONFLICT ...
//!
//! ## Cross-Model Transactions (TD-133)
//!
//! For atomic multi-modal writes (node + embedding + edges), use the
//! [`CrossModelTransactionCoordinator`](crate::services::transaction::CrossModelTransactionCoordinator):
//!
//! ```ignore
//! // Coordinator is constructed with a graph engine, record store, and the
//! // embedding collection id (see CrossModelTransactionCoordinator::new).
//! let result = coordinator
//!     .write_symbol_atomically(node, embedding, edges, &tenant_ctx)
//!     .await?;
//!
//! match result {
//!     TransactionOutcome::Committed { node_oid } => {
//!         println!("Symbol committed: {}", node_oid);
//!     }
//!     TransactionOutcome::RolledBack { reason } => {
//!         eprintln!("Transaction rolled back: {}", reason);
//!     }
//!     TransactionOutcome::Disabled => {
//!         // Fall back to legacy separate-write path
//!     }
//! }
//! ```
//!
//! The coordinator is behind the `PROXIMADB_CROSS_MODEL_TX_ENABLED` flag and
//! provides atomicity guarantees across graph and vector storage engines.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
#[cfg(feature = "abac-policy")]
use proximadb_abac::{ReadContext, SystemReadReason};
#[cfg(feature = "abac-policy")]
use proximadb_catalog::fc_metamodel::{SubjectId, Target};
use proximadb_catalog::{
    CatalogColumn, CatalogStorageLayout, CatalogTableSchema, CatalogTableStatistics,
    relational::{
        CatalogRow, RelationalConstraintKind, RelationalConstraintViolation,
        RelationalMutationKind, RelationalRecordOptions, RelationalWriteProfile,
        encode_primary_key_tuple, find_relational_constraint_violation, split_primary_key_tuple,
    },
};
use proximadb_data_model::ProximaType;
use proximadb_data_model::ProximaValue;
use proximadb_records::{EmbeddingCell, ProximaRecord, ProximaTreeNode};
use proximadb_relational_types::ExprError;
use proximadb_runtime::PortIdentity;
use tracing::{debug, info, warn};

use self::like_pattern::LikeMatcher;
use crate::catalog::CatalogManager;
use crate::cluster::partition_lease::{DmlLockGuard, DmlLockScope, DmlLockService, LockIntent};
use crate::core::float_text::{float4_text, float8_text};
use crate::query::execution::ExecutionControls;
use crate::query::table_write_executor::{
    DataFusionTableWriteExecutor, NativeTableWriteExecutor, ParentTableResolver,
    PlannedOnlyTableWriteExecutor, ResolvedParentTable, TableRecordStoreSourceReader,
    TableWriteExecutionRequest, TableWriteExecutionStatus, TableWriteExecutor,
};
use crate::query::table_write_plan::{
    ConflictPolicy, CopyIntoPlan, DistributionMode, DmlWritePlanRequest, DmlWritePlanner,
    LogicalTableRef, ReadSource, RoutedExecutionPlan, TableWriteRouteExplanation,
    WriteIntentOverrides, WriteMode,
};
use crate::services::layer_a_snapshot::LayerARowAccess;
use crate::services::operations::VectorOps;
use crate::services::operations::vectors::RichSearchResult;
use crate::services::record_store::{
    CatalogRoutingTableRecordStore, DirectWalTableRecordStore, ObjectStoreIcebergRecordStore,
    ObjectStoreVectorRecordStore, TableRecordGetRequest, TableRecordMutation,
    TableRecordMutationKind, TableRecordScanRequest, TableRecordStore, TableRecordStoreRoute,
    VectorOpsTableRecordStore, proxima_value_to_unique_text,
};
use crate::services::{
    WriteDurabilityRequirement, WriteIntent, WriteLane, WriteLaneDecision, WriteLaneRouter,
    WriteOperationKind,
};
use crate::storage::tenant::context::TenantContext;
use crate::storage::trait_components::path_resolver::DrPathBuilder;
use proximadb_catalog::TableIdentifier;
use proximadb_catalog::table_properties::is_collection;
use proximadb_data_model::numeric_order::DecimalRef;
use proximadb_data_model::value_order::order_within_kind;
use proximadb_storage_common::object_store_bridge::ObjectStoreBridge;
use proximadb_storage_common::parquet_multipart::MultipartParquetWriter;
use proximadb_storage_common::parquet_write_policy::{ParquetLayoutHints, ParquetWritePolicy};
use proximadb_storage_common::proxima_arrow::{proxima_records_to_record_batch, unnamed_vector};

/// Count of Iceberg snapshot publishes that failed during `ALTER TABLE …
/// MATERIALIZE` (TD-USUB-9).
///
/// This exists so an interop publish failure is **alertable** rather than living
/// only in a log line. The publish is deliberately non-fatal — the Parquet data
/// and catalog layout are correct without it — so a counter is the signal that
/// tells an operator the Iceberg manifests have drifted from the published data.
///
/// Registered lazily and tolerantly, exactly like the relational memtable gauge:
/// observability must never take down a write path, so a construction error
/// yields `None` and a duplicate registration leaves a working-but-unexported
/// counter. No panicking expect — this is `src/` production code (mandate #4).
static ICEBERG_PUBLISH_FAILURES: std::sync::LazyLock<Option<prometheus::IntCounter>> =
    std::sync::LazyLock::new(|| {
        let counter = prometheus::IntCounter::new(
            "proximadb_warehouse_iceberg_publish_failures_total",
            "Iceberg snapshot publishes that failed during warehouse materialization",
        )
        .ok()?;
        let _ = prometheus::register(Box::new(counter.clone()));
        Some(counter)
    });

/// Which plan each committed or advanced MATERIALIZE took — `rewrite`,
/// `append`, `incremental_dv` or `unchanged`: the publication-cost dimension
/// the incremental path moves (O(table) rewrites vs O(delta) publications),
/// and how tests prove which path ran. Same registration posture as the
/// failure counters.
static MATERIALIZE_PLANS: std::sync::LazyLock<Option<prometheus::IntCounterVec>> =
    std::sync::LazyLock::new(|| {
        let counter = prometheus::IntCounterVec::new(
            prometheus::Opts::new(
                "proximadb_warehouse_materialize_plans_total",
                "MATERIALIZE publications by the plan they took",
            ),
            &["plan"],
        )
        .ok()?;
        let _ = prometheus::register(Box::new(counter.clone()));
        Some(counter)
    });

fn count_materialize_plan(plan: &str) {
    if let Some(counter) = MATERIALIZE_PLANS.as_ref() {
        counter.with_label_values(&[plan]).inc();
    }
}

/// Live-delete publications that refused or failed (the fence gap the
/// contract's best-effort-with-accounting phase 3 leaves behind: the WAL
/// delete stands, the published view stays stale until the next full
/// publication). Same registration posture as the materialize counter.
static LIVE_DELETE_PUBLISH_FAILURES: std::sync::LazyLock<Option<prometheus::IntCounter>> =
    std::sync::LazyLock::new(|| {
        let counter = prometheus::IntCounter::new(
            "proximadb_warehouse_live_delete_publish_failures_total",
            "Live-delete deletion-vector publications that failed or refused (fence gaps)",
        )
        .ok()?;
        let _ = prometheus::register(Box::new(counter.clone()));
        Some(counter)
    });

/// Placeholder tenant used by warehouse materialization when no `TenantContext`
/// reaches it. This path does NOT yet enforce tenant isolation (see the note in
/// [`DmlService::materialize_table_to_parquet`]); the placeholder is named and
/// centralized so the gap is greppable and the eventual fix has one call site.
pub(crate) const DEFAULT_TENANT_PLACEHOLDER: &str = "default_tenant";

// The single-tenant default namespace id now lives on the path contract
// (DrPathBuilder, ADR-074 S1) — the local const duplicate was removed so the
// default has ONE source.

/// Resolve the tenant-isolated object prefix (no trailing `/`) for a warehouse
/// snapshot: the single canonical **DrPath** layout
/// `data/{tenant}/{namespace_id}/{table}` via [`DrPathBuilder::build_from_parts`]
/// (rename-stable opaque ids; per-segment validated — tenant, namespace_id, AND
/// table are all injection-guarded by `validate_id`).
///
/// There is exactly one layout. Every namespace carries a `namespace_id` — real
/// namespaces get one at create (`NativeCatalog`), and the embedded / single-tenant
/// path uses the well-known [`DrPathBuilder::DEFAULT_NAMESPACE_ID`] (`ns_default`), the same id the
/// record-store write path already uses. The caller resolves `namespace_id`
/// (real-or-`ns_default`) and passes it here, so single-tenant is just a degenerate
/// multi-tenant — no legacy `data/{tenant}/{ns.join}/{table}` fork, no special case.
///
/// If the namespace carries an explicit owning `tenant_id` that differs from the
/// request `tenant_id`, the materialize is refused (cross-tenant).
/// ADR-031: master gate for keying the materialized object PATH by the stable
/// `object_id` instead of the mutable table name (default OFF). Mixed-read-safe
/// WITHOUT a read fallback: the materialized `location` is persisted per-table in
/// the catalog storage layout, so tables published before the flip keep their
/// name-path and tables (re)published after it get the oid-path — each read uses
/// its own stored location. A re-materialize is a full atomic snapshot, so the
/// first post-flip publish is complete at the oid-path (the old name-path files
/// are orphaned, never read). Independent of the WAL/memtable gate (separate
/// physical layer), mirroring the per-layer catalog gate `PROXIMADB_CATALOG_OBJECT_ID_PATHS`.
fn materialize_object_id_paths_enabled() -> bool {
    std::env::var("PROXIMADB_MATERIALIZE_OBJECT_ID_PATHS")
        .ok()
        .is_some_and(|v| matches!(v.as_str(), "1" | "true" | "on" | "yes"))
}

/// The object-path segment for a materialized table: the stable `object_id`
/// (decimal text) when oid paths are on AND the table carries one, else the bare
/// name (legacy). Pure (gate passed in) so it unit-tests without the process env.
fn materialize_path_segment(table: &str, object_id: Option<u64>, oid_paths: bool) -> String {
    if oid_paths && let Some(oid) = object_id {
        return oid.to_string();
    }
    table.to_string()
}

/// TD-OLAP-6: resolve the cluster key for a materialized publication.
///
/// Precedence: the explicit `cluster_key` table property (must name an
/// existing column, else it is ignored — never a materialize failure), then
/// the first DATE / TIMESTAMP / TIMESTAMPTZ column, else no clustering.
pub(crate) fn resolve_cluster_key(schema: &CatalogTableSchema) -> Option<String> {
    if let Some(explicit) = schema.properties.get("cluster_key") {
        if schema.columns.iter().any(|c| &c.name == explicit) {
            return Some(explicit.clone());
        }
        tracing::warn!(
            "cluster_key property '{explicit}' names no column of '{}' — ignoring",
            schema.name
        );
    }
    schema
        .columns
        .iter()
        .find(|c| {
            matches!(
                c.data_type,
                ProximaType::Date | ProximaType::Timestamp(_) | ProximaType::TimestampTz(_)
            )
        })
        .map(|c| c.name.clone())
}

/// TD-OLAP-2 (A2): fold the materialized records into per-column HLL sketches
/// and publish them to the ADR-037 resident statistics registry, keyed by the
/// table name — the SAME key `ObjectStoreParquetTable::statistics()` passes to
/// `statistics_from_splits` as `collection` (and the empty-delta OLAP-merge
/// fast path falls back to that same reader, so the read-mostly benchmark path
/// is covered). `statistics_from_splits` then overlays
/// `distinct_count = Inexact(ndv)` from the registry, giving DataFusion's
/// `EnforceDistribution` rule the NDV it needs to estimate join cardinality
/// and choose a PARTITIONED (multi-core) hash-join build instead of falling
/// back to a single-partition build when `distinct_count` is `Absent` (the
/// measured 100-700× gap vs DuckDB at SF=0.1).
///
/// This is the proper fix for the reverted A1 `num_rows`-as-NDV proxy, which
/// overestimated low-cardinality columns (e.g. `l_returnflag` NDV=2 → proxy=
/// 60K) and selected an exploding intermediate join plan at SF=0.01. The HLL
/// carries the TRUE per-column distinct count (±~2% standard error at a fixed
/// 16 KB/column).
///
/// Co-design (TD-OLAP-2 / ADR-037): the dominant cost term moved here is
/// COMPUTE (the single-threaded join build), and the lever is 1 core → N cores
/// by feeding the optimizer its missing input — accurate NDV. The sketch is
/// computed at the write boundary, chunk by chunk as the rows stream to the
/// Parquet writer, so it adds ZERO scans: O(rows × cols) HLL
/// inserts (~1 s at SF=0.1 = 600 K rows × 16 cols), acceptable for a
/// materialize DDL.
///
/// Mixed-read-safe + best-effort: the registry is in-memory and a miss degrades
/// to `Absent` (the pre-A2 behavior), never a wrong answer. The summary is
/// REPLACED (`put`, not `update`) on each materialize because materialize is a
/// full-overwrite snapshot — the old records are gone, so the old sketches must
/// not survive. (The SST flush path for vector collections is a follow-on; the
/// DF/OLAP join path only reads parquet-backed tables, which are always
/// materialized, so this seam covers the join-parallelism goal.)
///
/// Streaming: the per-column HLL sketches fold one chunk at a time, so a
/// bounded-memory MATERIALIZE never holds the table.
pub(crate) struct NdvAccumulator {
    summary: crate::core::statistics::StatisticsSummary,
    /// `(name, type-name)` per column. The type name only feeds
    /// `is_numeric_type` (quantile tracking); the HLL distinct count is type-
    /// agnostic (`canonical_string` keys every value), so NDV is correct even
    /// for types outside the numeric set.
    cols: Vec<(String, serde_json::Value)>,
    rows: u64,
}

impl NdvAccumulator {
    pub(crate) fn new(table_name: &str, tenant: Option<&str>, schema: &CatalogTableSchema) -> Self {
        Self {
            summary: crate::core::statistics::StatisticsSummary::new(
                crate::core::statistics::table_statistics_key(tenant, table_name),
            ),
            cols: schema
                .columns
                .iter()
                .map(|c| {
                    (
                        c.name.clone(),
                        serde_json::Value::String(format!("{:?}", c.data_type)),
                    )
                })
                .collect(),
            rows: 0,
        }
    }

    pub(crate) fn observe(&mut self, records: &[ProximaRecord]) {
        use proximadb_search_types::sql_value_filter::proxima_value_to_filter_literal;
        self.rows += records.len() as u64;
        for rec in records {
            for (name, ty) in &self.cols {
                // NULL/absent/object nodes observe as `None` (counted in the null rate, not the HLL).
                let json_val = rec.props.get(name).and_then(|node| match node {
                    ProximaTreeNode::Value(v) => Some(proxima_value_to_filter_literal(v)),
                    _ => None,
                });
                self.summary.observe_field(name, ty, json_val.as_ref());
            }
        }
    }

    pub(crate) fn publish(mut self) {
        self.summary.set_record_count(self.rows);
        crate::core::statistics::statistics_registry().put(self.summary);
    }
}

/// TD-USUB-4: merge `incoming` into `existing` by layout `name`, rather than
/// replacing the whole list.
///
/// `MATERIALIZE` published with `set_storage_layouts(&id, vec![layout])`, which
/// **discards every other layout a table had**. A table could therefore hold exactly
/// one physical representation, which makes cost-based routing across representations
/// *inexpressible* — the router cannot choose between alternatives the catalog has no
/// way to record (ADR-094 Decision 2).
///
/// `CatalogStorageLayout::name` is documented as the stable layout identifier, so it
/// is the upsert key: re-publishing the same layout replaces it in place (no
/// duplicates on repeat `MATERIALIZE`), while a layout of a different name is
/// preserved.
///
/// Order is stable — the replaced layout keeps its original position, and a genuinely
/// new one is appended — so a reader that treats the first match as the default sees
/// no reordering churn across republications.
pub(crate) fn upsert_storage_layout(
    mut existing: Vec<CatalogStorageLayout>,
    incoming: CatalogStorageLayout,
) -> Vec<CatalogStorageLayout> {
    if let Some(slot) = existing.iter_mut().find(|l| l.name == incoming.name) {
        *slot = incoming;
    } else {
        existing.push(incoming);
    }
    existing
}

pub(crate) fn resolve_materialize_prefix(
    tenant_id: &str,
    namespace_id: &str,
    namespace_tenant_id: Option<&str>,
    storage_pool_class: proximadb_catalog::StoragePoolClass,
    table: &str,
    table_object_id: Option<u64>,
) -> Result<String> {
    if let Some(owner) = namespace_tenant_id
        && owner != tenant_id
    {
        return Err(anyhow!(
            "refusing materialize: namespace is owned by tenant {owner:?} but the request \
                 tenant is {tenant_id:?} (cross-tenant materialize)"
        ));
    }
    // The path segment is the stable object_id (gate on + present) or the name. Both
    // materialize call sites route through here, so the primary snapshot and the
    // warehouse bulk-append target always agree on the key (a divergence would write
    // appended rows to a path the published `location` doesn't point at).
    let segment = materialize_path_segment(
        table,
        table_object_id,
        materialize_object_id_paths_enabled(),
    );
    let resolved =
        DrPathBuilder::build_from_parts(tenant_id, namespace_id, &segment, storage_pool_class)
            .map_err(|e| anyhow!("refusing materialize: DrPathBuilder rejected path: {e}"))?;
    // root_prefix() carries a trailing '/'; the caller appends `/data/...`.
    Ok(resolved.root_prefix().trim_end_matches('/').to_string())
}

/// Comparison operators supported by the lightweight catalog-table SELECT path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelationalSelectPredicateOperator {
    Equal,
    NotEqual,
    LessThan,
    LessThanOrEqual,
    GreaterThan,
    GreaterThanOrEqual,
}

impl RelationalSelectPredicateOperator {
    /// The operator as PostgreSQL writes it in an operator message.
    fn symbol(self) -> &'static str {
        match self {
            Self::Equal => "=",
            Self::NotEqual => "<>",
            Self::LessThan => "<",
            Self::LessThanOrEqual => "<=",
            Self::GreaterThan => ">",
            Self::GreaterThanOrEqual => ">=",
        }
    }
}

/// Predicate condition for simple relational scans: over the statement's
/// literals as a facade writes it, and over values once it is resolved against
/// the catalog ([`RelationalSelectPredicate`]).
#[derive(Debug, Clone)]
pub enum RelationalSelectPredicateCondition<Literal = SqlValueLiteral> {
    Comparison {
        operator: RelationalSelectPredicateOperator,
        literal: Literal,
    },
    In {
        literals: Vec<Literal>,
        negated: bool,
    },
    Like {
        pattern: LikeMatcher,
        negated: bool,
    },
    IsNull {
        negated: bool,
    },
}

/// Catalog-resolved predicate used by simple pgwire relational scans.
#[derive(Debug, Clone)]
pub struct RelationalSelectPredicate {
    pub column: proximadb_catalog::CatalogColumn,
    /// Each value is the one the literal has for the column's type.
    pub condition: RelationalSelectPredicateCondition<ProximaValue>,
}

/// Resolved boolean predicate tree for UPDATE/DELETE `WHERE` evaluation. Leaves
/// are the same catalog-resolved [`RelationalSelectPredicate`] used by SELECT;
/// the And/Or/Not nodes let UPDATE/DELETE honor full boolean `WHERE` clauses
/// (OR, nested groups, NOT BETWEEN) while reusing the exact same catalog-aware
/// leaf comparison (`eval_predicate_leaf`, PK-by-oid resolution).
#[derive(Debug, Clone)]
enum RelationalPredicateTree {
    Leaf(Box<RelationalSelectPredicate>),
    And(Vec<RelationalPredicateTree>),
    Or(Vec<RelationalPredicateTree>),
}

impl RelationalPredicateTree {
    /// Number of leaf (column) predicates in the tree — used as the
    /// `predicate_count` route-metadata signal for tree-driven SELECTs (the
    /// tree analogue of the flat path's `predicates.len()`).
    fn leaf_count(&self) -> usize {
        match self {
            Self::Leaf(_) => 1,
            Self::And(children) | Self::Or(children) => children.iter().map(Self::leaf_count).sum(),
        }
    }
}

/// A predicate's value as the storage pushdown filter reads it, where that
/// filter represents the comparison faithfully. Decimals, floats, dates, times
/// and UUIDs are held in a form its JSON-valued zone maps do not compare.
fn pushdown_literal(value: &ProximaValue) -> Option<serde_json::Value> {
    match value {
        ProximaValue::Int64(value) => Some(serde_json::Value::from(*value)),
        ProximaValue::String(text) => Some(serde_json::Value::String(text.clone())),
        ProximaValue::Boolean(value) => Some(serde_json::Value::String(value.to_string())),
        _ => None,
    }
}

/// Lower a resolved [`RelationalPredicateTree`] to a canonical `FilterExpression`
/// for **block/row-group pushdown** in the object-store vector store. Only the
/// operators the zone-map pruner can use are converted; the row-exact closure
/// still filters, so this is purely a coarse pre-filter.
///
/// Soundness (no false negatives when used for pruning): an unconvertible `AND`
/// conjunct is dropped (only weakens pruning); an `OR` with any unconvertible
/// branch returns `None` (cannot soundly prune); `NOT` and unsupported operators
/// (`!=`, `NOT IN`, `LIKE`, `IS NULL`) return `None`.
fn predicate_tree_to_filter_expression(
    tree: &RelationalPredicateTree,
    table_schema: &CatalogTableSchema,
) -> Option<proximadb_filter_expression::FilterExpression> {
    use proximadb_filter_expression::{ComparisonOperator as FxOp, FilterExpression as Fx};
    match tree {
        RelationalPredicateTree::Leaf(pred)
            if !collection_columns::can_push_down(&pred.column, table_schema) =>
        {
            None
        }
        RelationalPredicateTree::Leaf(pred) => {
            let field = pred.column.name.clone();
            match &pred.condition {
                RelationalSelectPredicateCondition::Comparison { operator, literal } => {
                    let op = match operator {
                        RelationalSelectPredicateOperator::Equal => FxOp::Equals,
                        RelationalSelectPredicateOperator::LessThan => FxOp::LessThan,
                        RelationalSelectPredicateOperator::LessThanOrEqual => FxOp::LessThanOrEqual,
                        RelationalSelectPredicateOperator::GreaterThan => FxOp::GreaterThan,
                        RelationalSelectPredicateOperator::GreaterThanOrEqual => {
                            FxOp::GreaterThanOrEqual
                        }
                        RelationalSelectPredicateOperator::NotEqual => return None,
                    };
                    Some(Fx::Comparison {
                        field,
                        operator: op,
                        value: pushdown_literal(literal)?,
                    })
                }
                RelationalSelectPredicateCondition::In {
                    literals,
                    negated: false,
                } => Some(Fx::Comparison {
                    field,
                    operator: FxOp::In,
                    value: serde_json::Value::Array(
                        literals
                            .iter()
                            .map(pushdown_literal)
                            .collect::<Option<Vec<_>>>()?,
                    ),
                }),
                _ => None,
            }
        }
        RelationalPredicateTree::And(children) => {
            let parts: Vec<_> = children
                .iter()
                .filter_map(|child| predicate_tree_to_filter_expression(child, table_schema))
                .collect();
            if parts.is_empty() {
                None
            } else {
                Some(Fx::And(parts))
            }
        }
        RelationalPredicateTree::Or(children) => {
            // Every disjunct must convert, else a block matching the dropped
            // branch could be wrongly skipped.
            let parts: Option<Vec<_>> = children
                .iter()
                .map(|child| predicate_tree_to_filter_expression(child, table_schema))
                .collect();
            parts.map(Fx::Or)
        }
    }
}

/// The WHERE of a vector search over a table.
pub enum VectorRowFilter<Columns = WhereClause> {
    All(Vec<Self>),
    Any(Vec<Self>),
    /// Conditions on columns, read as every other SELECT of the table reads
    /// them.
    Columns(Columns),
    /// A comparison of a path into a JSON column.
    Path(proximadb_filter_expression::FilterExpression),
}

impl VectorRowFilter {
    /// The filter with its columns and their constants resolved.
    fn resolve(
        self,
        columns: &impl Fn(WhereClause) -> Result<RelationalPredicateTree>,
    ) -> Result<VectorRowFilter<RelationalPredicateTree>> {
        let each = |parts: Vec<Self>| {
            parts
                .into_iter()
                .map(|part| part.resolve(columns))
                .collect::<Result<Vec<_>>>()
        };
        Ok(match self {
            Self::All(parts) => VectorRowFilter::All(each(parts)?),
            Self::Any(parts) => VectorRowFilter::Any(each(parts)?),
            Self::Columns(predicate) => VectorRowFilter::Columns(columns(predicate)?),
            Self::Path(comparison) => VectorRowFilter::Path(comparison),
        })
    }
}

impl VectorRowFilter<RelationalPredicateTree> {
    /// Whether the row of `columns` satisfies the filter.
    fn holds(&self, columns: &[CatalogColumn], row: &[ProximaValue]) -> bool {
        match self {
            Self::All(parts) => parts.iter().all(|part| part.holds(columns, row)),
            Self::Any(parts) => parts.iter().any(|part| part.holds(columns, row)),
            Self::Columns(tree) => DmlService::tree_holds(tree, &|predicate| {
                let cell = columns
                    .iter()
                    .position(|column| column.name == predicate.column.name)
                    .and_then(|at| row.get(at))
                    .filter(|value| !matches!(value, ProximaValue::Null))
                    .map(|value| {
                        DmlService::typed_cell(std::borrow::Cow::Borrowed(value), &predicate.column)
                    });
                DmlService::condition_holds(cell, &predicate.condition)
            }),
            Self::Path(comparison) => {
                let props = columns
                    .iter()
                    .zip(row)
                    .map(|(column, value)| {
                        (column.name.clone(), ProximaTreeNode::Value(value.clone()))
                    })
                    .collect();
                crate::core::search::sql_value_filter::evaluate_filter_proxima(comparison, &props)
            }
        }
    }
}

/// Syntax-level predicate input from a SQL/protocol facade.
///
/// DML resolves this against xCatalog before route selection or evaluation.
#[derive(Debug, Clone)]
pub struct RelationalSelectPredicateInput {
    pub column_name: String,
    pub condition: RelationalSelectPredicateCondition,
}

/// Read access path selected for a simple relational SELECT.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelationalSelectAccessPath {
    PrimaryKeyLookup,
    /// TD-127: a single-column equality / `IN`-list on a non-PK secondary-indexed
    /// column was answered by probing the OLTP secondary index for candidate oids
    /// (each re-checked against the full predicate) instead of a full scan.
    SecondaryIndexLookup,
    TableScan,
}

/// Catalog and route metadata for a simple relational SELECT.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelationalSelectRouteMetadata {
    pub access_path: RelationalSelectAccessPath,
    pub authority_mode: String,
    pub workload_profile: String,
    pub storage_specialization: String,
    pub policy_boundary: String,
    pub predicate_count: usize,
    pub projected_column_count: usize,
    pub limit: Option<usize>,
}

/// Catalog-resolved result for a simple relational SELECT.
#[derive(Debug, Clone)]
pub struct RelationalSelectResult {
    pub selected_columns: Vec<CatalogColumn>,
    pub route_metadata: RelationalSelectRouteMetadata,
    pub rows: Vec<Vec<ProximaValue>>,
}

/// DML Statement types
#[derive(Debug, Clone)]
pub enum DmlStatement {
    /// INSERT INTO table (columns) VALUES (values), ...
    Insert {
        /// Target table name.
        table_name: String,
        /// Column names in insertion order.
        columns: Vec<String>,
        /// Rows to insert; each inner `Vec` is one row of values.
        values: Vec<Vec<SqlValueLiteral>>,
    },
    /// UPDATE table SET col = val, ... WHERE condition
    Update {
        /// Target table name.
        table_name: String,
        /// Column-value pairs to set.
        assignments: Vec<(String, SqlValueLiteral)>,
        /// Optional filter restricting which rows are updated.
        where_clause: Option<WhereClause>,
    },
    /// DELETE FROM table WHERE condition
    Delete {
        /// Target table name.
        table_name: String,
        /// Optional filter restricting which rows are deleted.
        where_clause: Option<WhereClause>,
    },
    /// INSERT INTO ... ON CONFLICT [target] DO NOTHING | DO UPDATE SET ...
    Upsert {
        /// Target table name.
        table_name: String,
        /// Column names in insertion order.
        columns: Vec<String>,
        /// Rows to insert or update; each inner `Vec` is one row of values.
        values: Vec<Vec<SqlValueLiteral>>,
        /// The conflict target and action (TD-DML-3).
        on_conflict: OnConflictClause,
    },
    /// INSERT INTO target SELECT ... FROM source.
    InsertSelect {
        /// Logical copy/write plan for the statement.
        plan: CopyIntoPlan,
        /// Optional target column list.
        columns: Vec<String>,
    },
    /// INSERT OVERWRITE target SELECT ... FROM source.
    InsertOverwrite {
        /// Logical overwrite plan for the statement.
        plan: CopyIntoPlan,
        /// Optional target column list.
        columns: Vec<String>,
    },
}

impl DmlStatement {
    /// Stamp the protocol caller onto the statement's `ON CONFLICT` clause
    /// (TD-DML-3): under `abac-policy` a `DO UPDATE` may only rewrite a
    /// conflicting row the caller can SEE, and a clause with no caller is
    /// treated as an internal statement. Every surface that executes a parsed
    /// upsert for a caller — pgwire DML, pgwire `EXPLAIN ANALYZE`, the SQL
    /// authority's write dispatch and its `EXPLAIN ANALYZE` — calls this ONE
    /// helper (TD-SPINE-6 round 4: the EXPLAIN ANALYZE paths skipped it).
    /// A non-upsert statement is unchanged.
    pub fn stamp_on_conflict_caller(
        &mut self,
        caller: Option<proximadb_runtime::OwnedPortIdentity>,
    ) {
        if let Self::Upsert { on_conflict, .. } = self {
            on_conflict.caller_identity = caller;
        }
    }

    /// Return the logical target table for all DML variants.
    pub fn target_table_name(&self) -> &str {
        match self {
            Self::Insert { table_name, .. }
            | Self::Update { table_name, .. }
            | Self::Delete { table_name, .. }
            | Self::Upsert { table_name, .. } => table_name,
            Self::InsertSelect { plan, .. } | Self::InsertOverwrite { plan, .. } => {
                &plan.target.name
            }
        }
    }
}

/// TD-DML-3: which unique constraint(s) arbitrate an `INSERT … ON CONFLICT`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OnConflictTarget {
    /// No target: a conflict on ANY unique constraint (PRIMARY KEY or UNIQUE)
    /// triggers the action. PostgreSQL allows this for `DO NOTHING` only; the
    /// MySQL `ON DUPLICATE KEY UPDATE` spelling also lowers here.
    AnyUnique,
    /// `ON CONFLICT (col, …)`: the unique constraint over exactly these columns
    /// (order-insensitive). No such constraint is SQLSTATE 42P10.
    Columns(Vec<String>),
    /// `ON CONFLICT ON CONSTRAINT name`. An unknown name is SQLSTATE 42704.
    Constraint(String),
}

/// One item of a DML `RETURNING` list. A `RETURNING` row is read off the
/// statement's own write, so the items are the target table's columns: `*` is
/// every column in catalog order. PostgreSQL allows any SELECT expression
/// here; expressions are not evaluated yet (a list naming one is refused).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReturningItem {
    /// `*` or `<target>.*`: every column of the target table, in catalog order.
    Wildcard,
    /// A column of the target table. `source` is the column as written; `output`
    /// is the RowDescription name — the alias when given, else the identifier
    /// as PostgreSQL folds it (an unquoted one lowercased).
    Column { source: String, output: String },
}

impl ReturningItem {
    /// Parse a `RETURNING` list; `target` is the name the statement gives its
    /// target table — the alias when it has one, else the table name — which
    /// the qualifier of a `target.*` or `target.col` must match.
    pub fn parse_list(items: &[sqlparser::ast::SelectItem], target: &str) -> Result<Vec<Self>> {
        items.iter().map(|item| Self::parse(item, target)).collect()
    }

    fn parse(item: &sqlparser::ast::SelectItem, target: &str) -> Result<Self> {
        use sqlparser::ast::{
            Expr as SqlExpr, Ident, ObjectNamePart, SelectItem, SelectItemQualifiedWildcardKind,
        };
        let target = target.rsplit('.').next().unwrap_or(target);
        let names_target = |ident: &Ident| ident.value.eq_ignore_ascii_case(target);
        // PostgreSQL folds an unquoted identifier to lowercase; a quoted one
        // keeps its spelling.
        let folded = |ident: &Ident| {
            if ident.quote_style.is_none() {
                ident.value.to_lowercase()
            } else {
                ident.value.clone()
            }
        };
        // `target.col` / `col`: the qualifier, when there is one, must name
        // the target table (PostgreSQL: 42P01, "missing FROM-clause entry").
        let column = |parts: &[Ident], output: &dyn Fn(&Ident) -> String| -> Result<Self> {
            let Some(last) = parts.last() else {
                anyhow::bail!("invalid RETURNING list: {parts:?}");
            };
            if parts.len() > 1 && !parts[..parts.len() - 1].iter().any(names_target) {
                return Err(missing_from_clause_entry(&parts[parts.len() - 2].value));
            }
            Ok(Self::Column {
                source: last.value.clone(),
                output: output(last),
            })
        };
        match item {
            SelectItem::Wildcard(_) => Ok(Self::Wildcard),
            SelectItem::QualifiedWildcard(SelectItemQualifiedWildcardKind::ObjectName(name), _)
                if name.0.last().is_some_and(|part| match part {
                    ObjectNamePart::Identifier(ident) => names_target(ident),
                    _ => false,
                }) =>
            {
                Ok(Self::Wildcard)
            }
            SelectItem::QualifiedWildcard(SelectItemQualifiedWildcardKind::ObjectName(name), _) => {
                match name.0.last() {
                    Some(ObjectNamePart::Identifier(ident)) => {
                        Err(missing_from_clause_entry(&ident.value))
                    }
                    _ => Err(anyhow!("invalid RETURNING list: {name}")),
                }
            }
            SelectItem::UnnamedExpr(SqlExpr::Identifier(ident)) => Ok(Self::Column {
                source: ident.value.clone(),
                output: folded(ident),
            }),
            SelectItem::UnnamedExpr(SqlExpr::CompoundIdentifier(parts)) => column(parts, &folded),
            SelectItem::ExprWithAlias {
                expr: SqlExpr::Identifier(ident),
                alias,
            } => Ok(Self::Column {
                source: ident.value.clone(),
                output: folded(alias),
            }),
            SelectItem::ExprWithAlias {
                expr: SqlExpr::CompoundIdentifier(parts),
                alias,
            } => column(parts, &|_| folded(alias)),
            other => Err(ReturningUnsupported(format!(
                "RETURNING expressions other than column references of the target table are not supported yet ({other})"
            ))
            .into()),
        }
    }
}

/// A table's definition as a transaction found it when it took the table's
/// lock. Not every writer of the catalog takes that lock, so COMMIT compares.
pub struct LockedTableDefinition {
    catalog: Arc<dyn proximadb_catalog::Catalog>,
    table_id: TableIdentifier,
    schema: CatalogTableSchema,
}

impl LockedTableDefinition {
    /// Fails when the table was dropped, recreated or its columns changed:
    /// the staged rows were built for a definition that is gone.
    pub async fn ensure_unchanged(&self) -> Result<()> {
        let same = self.catalog.table_exists(&self.table_id).await? && {
            let current = self.catalog.get_table(&self.table_id).await?;
            current.object_id == self.schema.object_id
                && current.primary_key == self.schema.primary_key
                && current.columns.len() == self.schema.columns.len()
                && current
                    .columns
                    .iter()
                    .zip(&self.schema.columns)
                    .all(|(now, then)| {
                        now.name == then.name
                            && now.data_type == then.data_type
                            && now.nullable == then.nullable
                            && now.is_deleted == then.is_deleted
                    })
        };
        if same {
            return Ok(());
        }
        Err(
            crate::services::txn_staging::TxnSerializationConflict(format!(
                "table '{}' was dropped or altered during the transaction",
                self.table_id.name
            ))
            .into(),
        )
    }
}

/// A `RETURNING` list PostgreSQL accepts and this server does not evaluate
/// (an expression, a subquery): valid SQL, refused as a feature not supported.
#[derive(Debug)]
pub struct ReturningUnsupported(pub String);

impl std::fmt::Display for ReturningUnsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ReturningUnsupported {}

/// The columns a `RETURNING` list describes for one table, resolved against
/// the catalog: `*` expanded, every column looked up.
#[derive(Debug, Clone)]
pub struct ReturningShape {
    pub table_schema: CatalogTableSchema,
    /// `(RowDescription name, the catalog column it reads)`, in list order.
    pub columns: Vec<(String, CatalogColumn)>,
}

/// TD-DML-3: what `INSERT … ON CONFLICT` does with a conflicting row.
#[derive(Debug, Clone)]
pub enum OnConflictAction {
    /// Skip the proposed row; the existing row is left unchanged.
    DoNothing,
    /// Update the existing row. Values and the optional `WHERE` are evaluated
    /// against the EXISTING row, with `EXCLUDED.col` naming the proposed row.
    DoUpdate {
        /// `SET column = expression` pairs, in statement order.
        assignments: Vec<(String, sqlparser::ast::Expr)>,
        /// Optional `WHERE` gating the update (false/NULL ⇒ row not updated).
        selection: Option<Box<sqlparser::ast::Expr>>,
    },
}

/// TD-DML-3: the `ON CONFLICT` clause of an `INSERT`.
#[derive(Debug, Clone)]
pub struct OnConflictClause {
    /// Which unique constraint(s) arbitrate.
    pub target: OnConflictTarget,
    /// What happens to a conflicting row.
    pub action: OnConflictAction,
    /// Qualifier naming the existing row in `DO UPDATE` expressions: the
    /// `INSERT INTO t AS alias` alias when given, else the table name.
    pub target_qualifier: String,
    /// The caller the statement runs for, when the protocol knows one. Under
    /// `abac-policy` a `DO UPDATE` must be able to SEE the conflicting row
    /// (PostgreSQL: the UPDATE `USING` policy, else 42501). Set by the
    /// protocol surface after parsing; `None` ⇒ an internal statement.
    pub caller_identity: Option<proximadb_runtime::OwnedPortIdentity>,
}

/// TD-DML-3: a `DO UPDATE` bound against the table — each expression lowered
/// to the canonical relational [`proximadb_relational_types::Expr`] over the
/// row `existing ++ proposed` (see `lower_on_conflict_expr`).
struct BoundOnConflictUpdate {
    assignments: Vec<(String, BoundAssignment)>,
    selection: Option<proximadb_relational_types::Expr>,
    /// The columns of `existing`, and of `proposed`.
    schema: proximadb_relational_types::RelationalSchema,
}

/// Whether an expression is a cast as written, through parentheses.
fn is_written_cast(expr: &sqlparser::ast::Expr) -> bool {
    match expr {
        sqlparser::ast::Expr::Nested(inner) => is_written_cast(inner),
        _ => matches!(expr, sqlparser::ast::Expr::Cast { .. }),
    }
}

/// Whether a value `expr` can have is a constant text that its length cuts
/// (`COALESCE('31x'::varchar(2), '7')`): a text to its column, not untyped.
fn yields_cut_text(expr: &sqlparser::ast::Expr) -> bool {
    use sqlparser::ast::{Expr, FunctionArg, FunctionArgExpr, FunctionArguments};
    match expr {
        Expr::Nested(inner) => yields_cut_text(inner),
        Expr::Case {
            conditions,
            else_result,
            ..
        } => {
            conditions.iter().any(|when| yields_cut_text(&when.result))
                || else_result.as_deref().is_some_and(yields_cut_text)
        }
        Expr::Function(function) => {
            let name = function.name.to_string().to_ascii_lowercase();
            let values = match name.as_str() {
                "coalesce" | "greatest" | "least" => usize::MAX,
                "nullif" => 1,
                _ => 0,
            };
            matches!(&function.args, FunctionArguments::List(list)
            if list.args.iter().take(values).any(|arg| matches!(
                arg,
                FunctionArg::Unnamed(FunctionArgExpr::Expr(value)) if yields_cut_text(value)
            )))
        }
        Expr::Cast { .. } => matches!(
            DmlService::constant_dml_literal(expr),
            Some(Ok(SqlValueLiteral::Text(_)))
        ),
        _ => false,
    }
}

/// Whether `expr` is a cast to a character type.
fn is_written_text(expr: &sqlparser::ast::Expr) -> bool {
    use sqlparser::ast::Expr;
    match expr {
        Expr::Nested(inner) => is_written_text(inner),
        Expr::Cast { data_type, .. } => {
            crate::query::sql_frontend::parser::is_character_type(data_type)
        }
        _ => false,
    }
}

/// A quoted text or a NULL as written, which takes the type of its column.
fn is_untyped_literal(expr: &sqlparser::ast::Expr) -> bool {
    use sqlparser::ast::{Expr, Value};
    match expr {
        Expr::Nested(inner) => is_untyped_literal(inner),
        Expr::Value(value) => {
            matches!(value.value, Value::SingleQuotedString(_) | Value::Null)
        }
        _ => false,
    }
}

// The relational evaluator represents fractional SQL literals as doubles.
// Keep a NUMERIC operand exact until the integer side has evaluated.
enum BoundAssignment {
    /// The value as the column stores it.
    Constant(ProximaValue),
    Scalar(proximadb_relational_types::Expr),
    Decimal {
        expression: Box<sqlparser::ast::Expr>,
        ordinals: Vec<usize>,
    },
}

/// TD-DML-3: an existing row read for UPDATE / DO UPDATE / arbitration.
#[derive(Clone)]
enum ExistingRow {
    /// The full canonical envelope — preserves the TTL, every vector column
    /// and every non-column prop across an update.
    Envelope(Box<ProximaRecord>),
    /// The `get_by_key` projection, for stores without envelope reads (lossy).
    Projection(RichSearchResult),
}

impl ExistingRow {
    /// The row's oid (its identity).
    fn id(&self) -> &str {
        match self {
            Self::Envelope(record) => &record.oid,
            Self::Projection(projection) => &projection.id,
        }
    }
}

/// TD-DML-3: whether a key holds a row (mandate #16a: dead rows hold nothing).
enum RowState {
    Live(ExistingRow),
    Dead,
    Absent,
}

/// SQL value literals for DML operations
#[derive(Debug, Clone)]
pub enum SqlValueLiteral {
    /// NULL value
    Null,
    /// Boolean literal
    Boolean(bool),
    /// Integer literal
    Integer(i64),
    /// Float literal
    Float(f64),
    /// Float literal of REAL width (a `CAST(… AS REAL)`, how Bind writes a
    /// float4-typed parameter): rendered by the float4 output function and
    /// already a REAL, where a double of the same text would double-round.
    Float32(f32),
    /// Exact numeric token, kept until a predicate's column type is known.
    NumericText(String),
    /// String literal
    String(String),
    /// Text of a TEXT-typed operand — `CAST('x' AS TEXT)`, how Bind writes a
    /// text-typed parameter into a WHERE. Compared as text; against a column
    /// of another type there is no operator (42883), where an untyped string
    /// literal would have been read as the column's type.
    Text(String),
    /// Text a date, time or UUID literal or cast states the type of (`DATE
    /// '2026-01-15'`), in a WHERE. It has an operator with a column of its own
    /// kind only (42883), where the untyped string is read as the column's.
    Typed {
        /// The type the literal states.
        data_type: ProximaType,
        /// Its text, as that type prints it.
        text: String,
    },
    /// A NULL a cast or a parameter states the type of, in a WHERE: no row
    /// satisfies it, and a column of another type has no operator for it.
    TypedNull(ProximaType),
    /// Binary data (hex or base64 encoded)
    Binary(Vec<u8>),
    /// Array literal (for vectors)
    Array(Vec<SqlValueLiteral>),
    /// JSON object
    Json(serde_json::Value),
    /// Parameter placeholder ($1, $2, etc.)
    Parameter(usize),
    /// Column reference (for UPDATE SET col = other_col)
    Column(String),
    /// DEFAULT keyword
    Default,
    /// Function call (e.g., NOW(), CURRENT_TIMESTAMP)
    Function {
        /// SQL function name (case-insensitive).
        name: String,
        /// Arguments passed to the function.
        args: Vec<SqlValueLiteral>,
    },
}

/// WHERE clause for UPDATE/DELETE
#[derive(Debug, Clone)]
pub struct WhereClause {
    /// Individual conditions that make up the clause.
    pub conditions: Vec<Condition>,
    /// How conditions are combined (AND / OR).
    pub operator: LogicalOperator,
}

/// Condition in WHERE clause
#[derive(Debug, Clone)]
pub enum Condition {
    /// Simple comparison: column op value
    Comparison {
        /// Column name to compare.
        column: String,
        /// Comparison operator to apply.
        operator: ComparisonOperator,
        /// Right-hand side value.
        value: SqlValueLiteral,
    },
    /// IN list: column IN (values)
    In {
        /// Column name to test.
        column: String,
        /// Set of values to test membership against.
        values: Vec<SqlValueLiteral>,
        /// When `true`, the condition is `NOT IN`.
        negated: bool,
    },
    /// BETWEEN: column BETWEEN low AND high
    Between {
        /// Column name to test.
        column: String,
        /// Lower bound (inclusive).
        low: SqlValueLiteral,
        /// Upper bound (inclusive).
        high: SqlValueLiteral,
        /// When `true`, the condition is `NOT BETWEEN`.
        negated: bool,
    },
    /// IS NULL / IS NOT NULL
    IsNull {
        /// Column name to test.
        column: String,
        /// When `true`, the condition is `IS NOT NULL`.
        negated: bool,
    },
    /// LIKE pattern match
    Like {
        /// Column name to test.
        column: String,
        /// The LIKE pattern (supports `%` and `_` wildcards) with the type
        /// PostgreSQL gives it; `None` for a NULL pattern, which makes LIKE
        /// and NOT LIKE unknown.
        /// Text, or a literal `~~` has no operator for; a NULL is no pattern.
        pattern: SqlValueLiteral,
        /// The character that makes the one after it stand for itself: a
        /// backslash unless an `ESCAPE` says otherwise, `None` for `ESCAPE ''`.
        escape: Option<char>,
        /// When `true`, the condition is `NOT LIKE`.
        negated: bool,
    },
    /// Nested conditions with AND/OR
    Nested {
        /// Inner conditions to combine.
        conditions: Vec<Condition>,
        /// Logical operator applied to inner conditions.
        operator: LogicalOperator,
    },
}

/// The type PostgreSQL gives a literal; `None` for an untyped one (a quoted
/// string, a bare NULL), which takes the type of what it meets.
fn literal_type(literal: &SqlValueLiteral) -> Option<ProximaType> {
    let integer = |value: i64| match i32::try_from(value) {
        Ok(_) => ProximaType::Int32,
        Err(_) => ProximaType::Int64,
    };
    match literal {
        SqlValueLiteral::Text(_) => Some(ProximaType::String),
        SqlValueLiteral::Boolean(_) => Some(ProximaType::Boolean),
        SqlValueLiteral::Float(_) => Some(ProximaType::Float64),
        SqlValueLiteral::Float32(_) => Some(ProximaType::Float32),
        SqlValueLiteral::Integer(value) => Some(integer(*value)),
        SqlValueLiteral::NumericText(text) => Some(text.trim().parse().map_or(NUMERIC, integer)),
        SqlValueLiteral::Typed { data_type, .. } | SqlValueLiteral::TypedNull(data_type) => {
            Some(data_type.clone())
        }
        _ => None,
    }
}

/// `numeric`, of no stated precision.
pub(crate) const NUMERIC: ProximaType = ProximaType::Decimal {
    precision: 38,
    scale: 9,
};

/// The name operator resolution has for a literal's type.
fn literal_type_name(literal: &SqlValueLiteral) -> String {
    literal_type(literal).map_or_else(|| "unknown".to_string(), |ty| pg_type_name(&ty))
}

/// Where a number type stands in PostgreSQL's implicit casts, each type
/// casting to those above it.
fn number_rank(ty: &ProximaType) -> Option<u8> {
    Some(match ty {
        ProximaType::Int8 | ProximaType::Int16 => 0,
        ProximaType::Int32 => 1,
        ProximaType::Int64 => 2,
        ProximaType::Decimal { .. } => 3,
        ProximaType::Float32 => 4,
        ProximaType::Float64 => 5,
        _ => return None,
    })
}

/// [`number_rank`] for dates and timestamps.
fn instant_rank(ty: &ProximaType) -> Option<u8> {
    Some(match ty {
        ProximaType::Date => 0,
        ProximaType::Timestamp(_) => 1,
        ProximaType::TimestampTz(_) => 2,
        _ => return None,
    })
}

/// Whether PostgreSQL compares values of these two types: numbers with
/// numbers, dates with timestamps, any other type with itself.
pub(crate) fn types_compare(a: &ProximaType, b: &ProximaType) -> bool {
    (number_rank(a).is_some() && number_rank(b).is_some())
        || (instant_rank(a).is_some() && instant_rank(b).is_some())
        || matches!(
            (a, b),
            (ProximaType::String, ProximaType::String)
                | (ProximaType::Boolean, ProximaType::Boolean)
                | (ProximaType::Time(_), ProximaType::Time(_))
                | (ProximaType::Uuid, ProximaType::Uuid)
        )
}

/// A NUMERIC token's exponent as written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DecimalExponent<'a> {
    /// No exponent.
    None,
    /// `e` followed by a sign and digits.
    Digits { digits: &'a str, negative: bool },
}

/// A NUMERIC token's parts: its sign, integer and fraction digits (each all
/// digits, not both empty) and its exponent as written — `None` when the text
/// is not `[sign] digits[.digits][e[sign]digits]`. The exponent stays text so
/// that a reader may treat one too wide for an i64 as it will.
#[allow(clippy::type_complexity)]
fn decimal_token_parts(text: &str) -> Option<(bool, &str, &str, DecimalExponent<'_>)> {
    let (negative, rest) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text.strip_prefix('+').unwrap_or(text)),
    };
    let (mantissa, exponent) = match rest.find(['e', 'E']) {
        Some(at) => {
            let exponent = &rest[at + 1..];
            let (negative, digits) = match exponent.strip_prefix('-') {
                Some(digits) => (true, digits),
                None => (false, exponent.strip_prefix('+').unwrap_or(exponent)),
            };
            if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
                return None;
            }
            (&rest[..at], DecimalExponent::Digits { digits, negative })
        }
        None => (rest, DecimalExponent::None),
    };
    let (integer_part, fraction_part) = match mantissa.split_once('.') {
        Some((integer_part, fraction_part)) => (integer_part, fraction_part),
        None => (mantissa, ""),
    };
    if (integer_part.is_empty() && fraction_part.is_empty())
        || !integer_part.bytes().all(|byte| byte.is_ascii_digit())
        || !fraction_part.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    Some((negative, integer_part, fraction_part, exponent))
}

/// The exponent as an i64; `None` when it does not fit one.
fn exponent_i64(exponent: DecimalExponent<'_>) -> Option<i64> {
    match exponent {
        DecimalExponent::None => Some(0),
        DecimalExponent::Digits { digits, negative } => {
            let value = digits.parse::<i64>().ok()?;
            if negative {
                value.checked_neg()
            } else {
                Some(value)
            }
        }
    }
}

/// 42883 for an operator PostgreSQL has no candidate for: `operator does not
/// exist: <left> <operator> <right>`.
pub(crate) fn undefined_operator(left: &str, operator: &str, right: &str) -> anyhow::Error {
    RelationalConstraintViolation::new(
        RelationalConstraintKind::UndefinedFunction,
        format!("operator does not exist: {left} {operator} {right}"),
    )
    .into()
}

/// 42P01 for a column or `t.*` qualified with a name the statement's table does
/// not have.
pub(crate) fn missing_from_clause_entry(name: &str) -> anyhow::Error {
    RelationalConstraintViolation::new(
        RelationalConstraintKind::MissingFromClauseEntry,
        format!("missing FROM-clause entry for table \"{name}\""),
    )
    .into()
}

/// 42883 for a sign before a value of a type that has none (`- date`).
pub(crate) fn undefined_sign(sign: &str, ty: &ProximaType) -> anyhow::Error {
    RelationalConstraintViolation::new(
        RelationalConstraintKind::UndefinedFunction,
        format!("operator does not exist: {sign} {}", pg_type_name(ty)),
    )
    .into()
}

/// The PostgreSQL name of a type in an operator message, as
/// `pg_column_type_name` says it; a type that does not name is written as its
/// own (lower-cased) name.
fn pg_type_name(ty: &ProximaType) -> String {
    pg_column_type_name(ty)
        .map(str::to_string)
        .unwrap_or_else(|| format!("{ty:?}").to_lowercase())
}

/// Comparison operators
#[derive(Debug, Clone, Copy)]
pub enum ComparisonOperator {
    /// `=`
    Equal,
    /// `<>` or `!=`
    NotEqual,
    /// `<`
    LessThan,
    /// `<=`
    LessThanOrEqual,
    /// `>`
    GreaterThan,
    /// `>=`
    GreaterThanOrEqual,
}

impl ComparisonOperator {
    /// The same comparison with its operands exchanged (`c < col` is
    /// `col > c`); the equalities are their own mirror.
    pub(crate) fn mirrored(self) -> Self {
        match self {
            Self::Equal | Self::NotEqual => self,
            Self::LessThan => Self::GreaterThan,
            Self::LessThanOrEqual => Self::GreaterThanOrEqual,
            Self::GreaterThan => Self::LessThan,
            Self::GreaterThanOrEqual => Self::LessThanOrEqual,
        }
    }
}

/// Logical operators for combining conditions
#[derive(Debug, Clone, Copy)]
pub enum LogicalOperator {
    /// All conditions must be satisfied (SQL `AND`).
    And,
    /// At least one condition must be satisfied (SQL `OR`).
    Or,
}

/// Result of a DML operation
#[derive(Debug, Clone)]
pub struct DmlResult {
    /// Was the operation successful?
    pub success: bool,
    /// Number of rows affected
    pub rows_affected: u64,
    /// Message describing the result
    pub message: String,
    /// Execution time in microseconds
    pub execution_time_us: u64,
    /// Warnings (if any)
    pub warnings: Vec<String>,
    /// Inserted IDs (for INSERT operations)
    pub inserted_ids: Vec<String>,
    /// The rows a `RETURNING` clause describes, in the order the statement
    /// touched them: the stored rows for INSERT and UPSERT, the new images
    /// for UPDATE, the rows as they were for DELETE. Populated only by
    /// [`DmlService::execute_scoped_returning`]; empty otherwise, so an
    /// ordinary write never copies its rows.
    pub returned_records: Vec<ProximaRecord>,
}

impl DmlResult {
    /// Create a successful DML result
    pub fn success(rows_affected: u64, message: impl Into<String>) -> Self {
        Self {
            success: true,
            rows_affected,
            message: message.into(),
            execution_time_us: 0,
            warnings: Vec::new(),
            inserted_ids: Vec::new(),
            returned_records: Vec::new(),
        }
    }

    /// Set the execution time for this result
    pub fn with_execution_time(mut self, time_us: u64) -> Self {
        self.execution_time_us = time_us;
        self
    }

    /// Set the inserted IDs for this result
    pub fn with_inserted_ids(mut self, ids: Vec<String>) -> Self {
        self.inserted_ids = ids;
        self
    }

    /// Set the rows a `RETURNING` clause describes (see [`Self::returned_records`]).
    pub fn with_returned_records(mut self, records: Vec<ProximaRecord>) -> Self {
        self.returned_records = records;
        self
    }

    /// Add a warning to this result
    pub fn with_warning(mut self, warning: impl Into<String>) -> Self {
        self.warnings.push(warning.into());
        self
    }
}

/// `CatalogManager`-backed [`ParentTableResolver`] so the native INSERT-SELECT
/// executor can resolve FOREIGN KEY parent tables (TD-110). Resolution failures
/// surface as `Err`; a resolvable-but-missing parent surfaces as `Ok(None)`,
/// which the executor reports as a reference violation — matching the
/// row-by-row `DmlService::enforce_foreign_keys` behavior.
struct CatalogManagerParentResolver {
    catalog_manager: Arc<CatalogManager>,
}

impl CatalogManagerParentResolver {
    fn new(catalog_manager: Arc<CatalogManager>) -> Self {
        Self { catalog_manager }
    }
}

#[async_trait::async_trait]
impl ParentTableResolver for CatalogManagerParentResolver {
    async fn resolve_parent_table(
        &self,
        references_table: &str,
        tenant: Option<&str>,
    ) -> Result<Option<ResolvedParentTable>> {
        let (parent_catalog, parent_table_id) = self
            .catalog_manager
            .resolve_table_scoped(references_table, tenant)
            .await
            .map_err(|err| {
                anyhow!("FOREIGN KEY references table '{references_table}' which cannot be resolved: {err}")
            })?;
        if !parent_catalog.table_exists(&parent_table_id).await? {
            return Ok(None);
        }
        let schema = parent_catalog.get_table(&parent_table_id).await?;
        Ok(Some(ResolvedParentTable {
            schema,
            table_id_name: parent_table_id.name.clone(),
        }))
    }
}

/// Which row-producing statement `enforce_row_write_constraints` runs for
/// (TD-DML-1): INSERT and `INSERT … ON CONFLICT` share one enforcement
/// sequence and differ only in the rows the statement rewrites in place.
#[derive(Debug, Clone, Copy)]
enum RowWriteConstraintMode<'a> {
    /// Every record is a new row: a live PK holder is a duplicate (23505).
    Insert,
    /// TD-DML-3: records whose oid is in `updated` are existing rows rewritten
    /// by `DO UPDATE` (their PK is already held; their old UNIQUE values are
    /// vacated); every other record is a new row, exactly as for `Insert`.
    OnConflict {
        updated: &'a std::collections::HashSet<String>,
    },
}

mod collection_columns;

/// DML Service for executing DML statements
pub struct DmlService {
    /// Catalog manager for metadata operations
    catalog_manager: Arc<CatalogManager>,
    /// Canonical table-record store for DML mutations.
    record_store: Arc<dyn TableRecordStore>,
    /// Routed table-write executor for INSERT SELECT / OVERWRITE / CTAS / MERGE.
    table_write_executor: Arc<dyn TableWriteExecutor>,
    /// Optional tenant-scoped DML lock service. When absent, DML executes with
    /// the legacy local behavior.
    dml_lock_service: Option<Arc<DmlLockService>>,
    /// F2 (ADR-072 D3/D5): when present, composite-PK uniqueness is enforced by a
    /// fenced `put_if_absent` at write time instead of the check-then-act
    /// `get_by_key` probe. `None` (the default) keeps the legacy probe path;
    /// a store is wired only at the composition root under the `oltp-integrity`
    /// feature, so default builds are behaviorally unchanged.
    conditional_key_store: Option<Arc<dyn proximadb_storage_ports::ConditionalKeyStore>>,
    /// The write-lease authority the live delete publisher consults
    /// immediately before its successor CAS (the visibility fence contract's
    /// phase-3 lease, gate 4: a pod that lost its lease cannot publish).
    /// `None` (the default) ⇒ no lease check — embedded and single-pod
    /// deployments, the same posture as DDL's inert wiring.
    publish_lease: Option<Arc<crate::services::write_lease::WriteLeaseAuthority>>,
    /// FA-c Phase 2: optional ABAC enforcer. When present (behind `abac-policy`)
    /// and a client subject is supplied at a read boundary, relational scans
    /// filter rows by the subject's policy. Absent by default.
    #[cfg(feature = "abac-policy")]
    abac_enforcer: Option<Arc<crate::security::rls::AbacEnforcer>>,
    /// ADR-095 D3 transaction fork: the table op-locks the COMMIT routine holds
    /// for the whole commit. `Some` ⇒ statements must NOT re-acquire them (the
    /// registry is non-reentrant) and any table outside the set fails closed —
    /// never written without its lock. `None` ⇒ acquire per statement (legacy).
    held_op_locks: Option<Arc<std::collections::HashSet<TableIdentifier>>>,
    /// ADR-095 review F8: in a transaction fork, catalog-statistics bumps are
    /// queued here instead of applied, so a transaction that fails at COMMIT
    /// never moves row counts / min-max / NDV. `None` ⇒ apply immediately.
    deferred_stats: Option<Arc<parking_lot::Mutex<Vec<DeferredStatBump>>>>,
    /// Transaction fork only: live-delete publications waiting for the commit.
    deferred_live_deletes: Option<Arc<parking_lot::Mutex<Vec<DeferredLiveDelete>>>>,
    /// ADR-095 review (S4a) F5: in a transaction fork, the cross-pod DML lease
    /// guards a statement took are RETAINED here instead of released when the
    /// statement finishes staging. The commit task releases them only after the
    /// durable write, preserving the TD-110 guarantee that a cascade's child
    /// leases are held across the parent's write. `None` ⇒ release immediately.
    retained_dml_guards: Option<Arc<parking_lot::Mutex<Vec<DmlLockGuard>>>>,
}

/// One write statement's effect on its table's catalog statistics: every
/// family the write path maintains, carried together, so a statement is ONE
/// read-modify-write of the statistics record — one `get_statistics`, one
/// `update_statistics`, hence one catalog commit.
///
/// The families fold in the order they were committed one at a time before
/// (row count, NULL counts, min/max, NDV) with the same arithmetic; the NDV cap
/// reads the row count the first step just wrote, which is what the separate
/// NDV commit used to read back.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct StatisticsDelta {
    /// Signed change to the table's row count: inserted rows, minus deleted rows.
    pub row_delta: i64,
    /// `(column, NULL values this statement wrote for it)` — INSERT only; a
    /// table's NULL counts only grow.
    pub null_counts: Vec<(String, u64)>,
    /// `column → (minimum, maximum)` of the statement's values, as the sortable
    /// strings of [`DmlService::value_to_minmax_string`]; merged into the
    /// table's widening bounds.
    pub column_minmax: HashMap<String, (String, String)>,
    /// `column → distinct values in this statement`: an additive estimate into
    /// the table's `distinct_count`.
    pub column_ndv: HashMap<String, u64>,
}

impl StatisticsDelta {
    /// A row-count change alone: a DELETE, an UPSERT's inserted rows, the
    /// rows of a fast-lane record batch.
    fn rows(row_delta: i64) -> Self {
        Self {
            row_delta,
            ..Default::default()
        }
    }

    /// Fold this statement into the table's statistics record, stamping it
    /// `now_ms`. Pure: the read and the write around it belong to the caller.
    fn apply_to(&self, stats: &mut CatalogTableStatistics, now_ms: i64) {
        // 1. Row count, saturating at both ends.
        stats.row_count = if self.row_delta >= 0 {
            stats.row_count.saturating_add(self.row_delta as u64)
        } else {
            stats
                .row_count
                .saturating_sub(self.row_delta.unsigned_abs())
        };
        // 2. NULL counts. A column without a NULL in this statement gets no entry.
        for (column, null_delta) in &self.null_counts {
            if *null_delta > 0 {
                let column_stats = stats.column_stats.entry(column.clone()).or_default();
                column_stats.null_count = Some(
                    column_stats
                        .null_count
                        .unwrap_or(0)
                        .saturating_add(*null_delta),
                );
            }
        }
        // 3. Min/max: the table's bounds only widen.
        for (column, (batch_min, batch_max)) in &self.column_minmax {
            let column_stats = stats.column_stats.entry(column.clone()).or_default();
            column_stats.min_value = Some(match column_stats.min_value.take() {
                Some(existing) if existing <= *batch_min => existing,
                _ => batch_min.clone(),
            });
            column_stats.max_value = Some(match column_stats.max_value.take() {
                Some(existing) if existing >= *batch_max => existing,
                _ => batch_max.clone(),
            });
        }
        // 4. NDV: the batch's distinct count added to the table's estimate,
        //    capped at the row count as just updated (never below one).
        let row_count_cap = stats.row_count.max(1);
        for (column, batch_ndv) in &self.column_ndv {
            let column_stats = stats.column_stats.entry(column.clone()).or_default();
            let new_ndv = column_stats
                .distinct_count
                .unwrap_or(0)
                .saturating_add(*batch_ndv);
            column_stats.distinct_count = Some(new_ndv.min(row_count_cap));
        }
        stats.last_analyzed_ms = Some(now_ms);
    }
}

/// A statement's [`StatisticsDelta`] captured during a staged transaction,
/// applied by [`DmlService::apply_deferred_stats`] only once the commit is
/// durable.
#[derive(Debug, Clone)]
pub struct DeferredStatBump {
    table: String,
    /// The tenant the write acted as; the table resolves within it.
    tenant: Option<String>,
    delta: StatisticsDelta,
}

/// The rows a transaction's DELETE statements removed from one table, to be
/// published by [`DmlService::publish_deferred_live_deletes`] only once the
/// commit is durable.
#[derive(Debug, Clone)]
pub struct DeferredLiveDelete {
    table_id: TableIdentifier,
    /// The name the first statement used; it resolves within `tenant`.
    table: String,
    tenant: Option<String>,
    oids: Vec<String>,
}

/// ADR-025: `DmlService` is the authoritative post-snapshot delta source for the
/// OLAP read-merge — it owns both the canonical-WAL change-feed and the live
/// point-read path, so the merge reconciles the cold Parquet base against exactly
/// the state any pgwire write produced.
#[async_trait::async_trait]
impl crate::query::execution::olap_delta_merge::OlapDeltaSource for DmlService {
    async fn changed_oids_since(
        &self,
        table: &str,
        snapshot_lsn: u64,
        tenant: Option<&str>,
    ) -> anyhow::Result<Vec<String>> {
        // Tenant-isolated canonical-WAL change-feed after the snapshot LSN; each
        // ChangeRow.key is the canonical record oid (= PK text). The feed is scoped
        // by tenant_id (the WAL collection_id is not tenant-unique under name-keying).
        //
        // ADR-031 O2 (mixed-read-safe dual-read): a table's WAL entries may be keyed
        // by the bare name (legacy) OR the stable object_id (post-cutover), so we
        // union both. With the object_id-first design this is the path that lets the
        // tenant predicate drop out at O4 (object_id is globally unique).
        let object_id = match self.resolve_select_table(table, tenant).await {
            Ok((schema, _)) => schema.object_id,
            Err(_) => None,
        };
        self.changed_oids_under(table, object_id, snapshot_lsn, tenant)
            .await
    }

    async fn current_records(
        &self,
        table: &str,
        oids: &[String],
        tenant: Option<&str>,
    ) -> anyhow::Result<(CatalogTableSchema, Vec<ProximaRecord>)> {
        let tenant_ctx = tenant.map(TenantContext::for_tenant_id);
        let (schema, _table_id) = self.resolve_select_table(table, tenant).await?;
        let col_names: Vec<String> = schema.columns.iter().map(|c| c.name.clone()).collect();
        let mut records = Vec::with_capacity(oids.len());
        for oid in oids {
            // get_by_key applies the canonical dead-record predicate, so a deleted
            // or TTL-expired oid yields None and contributes no append.
            if let Some(row) = self
                .point_lookup_relational(table, oid, tenant_ctx.as_ref())
                .await?
            {
                records.push(Self::value_row_to_relational_record(oid, &col_names, row));
            }
        }
        Ok((schema, records))
    }
}

/// TD-USUB-2: native relational rows for DataFusion registration.
///
/// Rows come from [`DmlService::scan_table_relational`], which resolves the ABAC row
/// filter itself — a `Denied` subject yields zero rows, `Restricted(p)` applies the
/// predicate, and an identity/storage tenant mismatch errors. So the rows returned here
/// are already governed; registering them adds no enforcement bypass.
#[async_trait::async_trait]
impl crate::query::execution::native_table_provider::NativeTableSource for DmlService {
    async fn full_table_records(
        &self,
        table: &str,
        tenant: Option<&str>,
        identity: PortIdentity<'_>,
        row_cap: usize,
    ) -> anyhow::Result<Option<(CatalogTableSchema, Vec<ProximaRecord>)>> {
        let tenant_ctx = tenant.map(TenantContext::for_tenant_id);
        // Fetch one MORE than the cap so an over-cap table is detected exactly rather
        // than silently truncated — a truncated scan is a wrong answer, which is
        // strictly worse than declining (mandate #1: fail closed, never silently wrong).
        let (schema, rows) = self
            .scan_table_relational(
                table,
                None,
                None,
                Some(row_cap.saturating_add(1)),
                tenant_ctx.as_ref(),
                identity,
            )
            .await?;
        if rows.len() > row_cap {
            tracing::debug!(
                target: "proximadb::compute_route",
                table,
                row_cap,
                "native table exceeds the registration row cap; declining to register"
            );
            return Ok(None);
        }
        let col_names: Vec<String> = schema.columns.iter().map(|c| c.name.clone()).collect();
        let records: Vec<ProximaRecord> = rows
            .into_iter()
            .enumerate()
            .map(|(i, row)| Self::value_row_to_relational_record(&i.to_string(), &col_names, row))
            .collect();
        Ok(Some((schema, records)))
    }

    async fn layer_a_snapshot(
        &self,
        table: &str,
        tenant: Option<&str>,
        identity: PortIdentity<'_>,
    ) -> anyhow::Result<Option<crate::services::layer_a_snapshot::NativeLayerASnapshot>> {
        use crate::services::layer_a_snapshot::NativeLayerASnapshot;
        let tenant_ctx = tenant.map(TenantContext::for_tenant_id);
        let (schema, _table_id, access) = self
            .relational_read_prelude(table, tenant_ctx.as_ref(), identity)
            .await?;
        // Denied: the table is empty for this caller, and no partition is read.
        let Some(access) = access else {
            return Ok(Some(NativeLayerASnapshot {
                schema,
                snapshot: None,
                access: LayerARowAccess::Unrestricted,
            }));
        };
        let Some(snapshot) = self
            .record_store
            .layer_a_snapshot(
                &schema,
                tenant_ctx.as_ref(),
                #[cfg(feature = "abac-policy")]
                &ReadContext::system(SystemReadReason::Statistics, "dml [CLIENT-PLACEHOLDER]"),
            )
            .await?
        else {
            return Ok(None);
        };
        Ok(Some(NativeLayerASnapshot {
            schema,
            snapshot: Some(snapshot),
            access,
        }))
    }
}

/// What a transaction statement's op-lock set must cover beyond its target
/// table ([`DmlService::transaction_op_lock_set`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TxnLockScope {
    /// INSERT / UPSERT, or an UPDATE of no UNIQUE column: the target only.
    Target,
    /// DELETE: the ON DELETE cascade closure.
    DeleteCascade,
    /// UPDATE / UPSERT writing these columns (empty = every column, as an
    /// UPSERT's whole-row replace does): the children referencing any of them
    /// through a UNIQUE set (TD-RELIDEQ-2, ON UPDATE NO ACTION).
    UpdateColumns(Vec<String>),
}

/// The schema of a table a catalog listing named, `None` when it was dropped
/// since: a DELETE reads every table for its foreign keys, and one dropped by
/// another connection meanwhile references nothing.
async fn listed_table(
    catalog: &dyn crate::catalog::Catalog,
    id: &crate::catalog::TableIdentifier,
) -> Result<Option<CatalogTableSchema>> {
    match catalog.get_table(id).await {
        Ok(schema) => Ok(Some(schema)),
        Err(_) if !catalog.table_exists(id).await? => Ok(None),
        Err(error) => Err(error),
    }
}

impl TxnLockScope {
    /// What `statement`'s locks must cover.
    pub fn for_statement(statement: &DmlStatement) -> Self {
        match statement {
            DmlStatement::Delete { .. } => Self::DeleteCascade,
            DmlStatement::Update { assignments, .. } => Self::UpdateColumns(
                assignments
                    .iter()
                    .map(|(column, _)| column.clone())
                    .collect(),
            ),
            // An UPSERT replaces the whole row: every column is written.
            DmlStatement::Upsert { .. } => Self::UpdateColumns(Vec::new()),
            _ => Self::Target,
        }
    }
}

/// TD-110 / TD-RELIDEQ-2: the child tables (anywhere in the tenant's namespace
/// subtree) whose FOREIGN KEY references `parent_id`'s declared key or one of
/// its UNIQUE sets, in full and in order. Self-references are excluded.
async fn child_references(
    catalog_manager: &CatalogManager,
    catalog: &Arc<dyn crate::catalog::Catalog>,
    parent_id: &crate::catalog::TableIdentifier,
    parent_schema: &CatalogTableSchema,
    tenant: Option<&str>,
) -> Result<Vec<ChildReference>> {
    // Nothing can reference a table with neither a declared key nor a UNIQUE
    // set — skip the tenant-wide catalog walk (review m3).
    if crate::services::record_store::schema_declared_primary_key_columns(parent_schema).is_empty()
        && crate::services::record_store::schema_unique_column_sets(parent_schema).is_empty()
    {
        return Ok(Vec::new());
    }
    // TD-110 S3: enumerate candidate children across the tenant's WHOLE
    // namespace subtree (not just the parent's namespace), so a child living
    // in another namespace whose FK references this parent is found. Scoped
    // to the tenant (`Some([tenant])`) to keep child discovery intra-tenant;
    // cross-tenant children are never enumerated. The per-child reference
    // match below still requires the FK to resolve to THIS parent (name AND
    // namespace), so a same-named table in another namespace never matches.
    let tenant_scope = tenant.map(|t| vec![t.to_string()]);
    let sibling_ids = catalog
        .list_all_tables_in_scope(tenant_scope.as_deref())
        .await?;
    let mut out = Vec::new();
    for child_id in sibling_ids {
        if child_id.name == parent_id.name && child_id.namespace == parent_id.namespace {
            continue; // Self-referencing FK on the same table: out of scope.
        }
        let Some(child_schema) = listed_table(catalog.as_ref(), &child_id).await? else {
            continue;
        };
        for constraint in &child_schema.relational_capabilities.constraints {
            let proximadb_catalog::ColumnConstraint::ForeignKey {
                columns,
                references_table,
                references_columns,
                on_delete,
                on_update,
            } = constraint
            else {
                continue;
            };
            if columns.len() != references_columns.len() {
                continue; // Malformed FK (mismatched arities): skip.
            }
            // Does this FK reference `parent_id`? Resolve under the SAME
            // tenant scope so cross-tenant FKs never match.
            let Ok((_, referenced_id)) = catalog_manager
                .resolve_table_scoped(references_table, tenant)
                .await
            else {
                continue;
            };
            if referenced_id.name != parent_id.name
                || referenced_id.namespace != parent_id.namespace
            {
                continue;
            }
            // Only FKs referencing the parent's full declared key or a full
            // UNIQUE set (in order) are enforced (TD-RELIDEQ-2).
            let Some(referenced_key) = crate::services::referential::resolve_referenced_key(
                parent_schema,
                references_columns,
            ) else {
                continue;
            };
            out.push(ChildReference {
                child_id: child_id.clone(),
                child_schema: child_schema.clone(),
                fk_columns: columns.clone(),
                references_columns: references_columns.clone(),
                referenced_key,
                on_delete: *on_delete,
                on_update: *on_update,
            });
        }
    }
    Ok(out)
}

/// TD-110 / TD-RELIDEQ-2: a child table's FOREIGN KEY onto a parent, and how
/// its referenced columns identify the parent row.
struct ChildReference {
    child_id: crate::catalog::TableIdentifier,
    child_schema: CatalogTableSchema,
    fk_columns: Vec<String>,
    references_columns: Vec<String>,
    referenced_key: crate::services::referential::ReferencedKey,
    on_delete: Option<proximadb_catalog::ReferentialAction>,
    on_update: Option<proximadb_catalog::ReferentialAction>,
}

impl DmlService {
    /// Create a new DML service
    pub fn new(catalog_manager: Arc<CatalogManager>, vector_ops: Arc<VectorOps>) -> Self {
        Self::with_record_store(
            catalog_manager,
            Arc::new(CatalogRoutingTableRecordStore::with_vector_compatibility(
                vector_ops,
            )),
        )
    }

    /// Create a DML service over an explicit canonical table-record store.
    pub fn with_record_store(
        catalog_manager: Arc<CatalogManager>,
        record_store: Arc<dyn TableRecordStore>,
    ) -> Self {
        Self::with_record_store_and_table_write_executor(
            catalog_manager,
            record_store,
            Arc::new(PlannedOnlyTableWriteExecutor::new()),
        )
    }

    /// Create a DML service with the native direct canonical writer enabled.
    ///
    /// Mutable Proxima-owned relational/OLTP/HTAP tables route through
    /// `DirectWalTableRecordStore` into canonical WAL plus the `RecordStorage`
    /// row/delta spine. OLAP/open-format publication is a projection of that
    /// state unless xCatalog declares an explicit external authority. Legacy
    /// vector/LSM-specialized tables still route through the VectorOps
    /// compatibility adapter until those formats are retired or migrated.
    pub fn with_direct_record_storage(
        catalog_manager: Arc<CatalogManager>,
        vector_ops: Arc<VectorOps>,
        canonical_store: Arc<DirectWalTableRecordStore>,
    ) -> Self {
        let legacy_store = Arc::new(VectorOpsTableRecordStore::new(vector_ops));
        let routed_store: Arc<dyn TableRecordStore> = Arc::new(
            // Temporary wiring during migration: canonical acts as the native
            // row/delta path, legacy acts as the vector-specialized path. The
            // canonical store is shared across all pgwire connections so its
            // per-(tenant, collection) partitions hold one authoritative state.
            CatalogRoutingTableRecordStore::new(
                canonical_store,
                legacy_store.clone(),
                legacy_store,
            ),
        );
        let source_reader = Arc::new(TableRecordStoreSourceReader::new(routed_store.clone()));
        // TD-110: thread a catalog lookup port so the native INSERT-SELECT path
        // enforces FOREIGN KEY references like the row-by-row INSERT/UPDATE path.
        let parent_resolver: Arc<dyn ParentTableResolver> =
            Arc::new(CatalogManagerParentResolver::new(catalog_manager.clone()));
        let table_write_executor = Arc::new(
            NativeTableWriteExecutor::new(source_reader, routed_store.clone())
                .with_parent_table_resolver(parent_resolver),
        );

        Self::with_record_store_and_table_write_executor(
            catalog_manager,
            routed_store,
            table_write_executor,
        )
    }

    /// Create a DML service with the decoupled object-store routes enabled.
    ///
    /// Relational/analytics table writes route to the Parquet/Iceberg object
    /// store path, vector-specialized writes route to the PAX/vector object
    /// store path, and legacy vector/LSM tables keep the VectorOps adapter.
    pub fn with_object_store_bridge(
        catalog_manager: Arc<CatalogManager>,
        vector_ops: Arc<VectorOps>,
        bridge: Arc<dyn ObjectStoreBridge>,
    ) -> Self {
        let iceberg_store = Arc::new(ObjectStoreIcebergRecordStore::new(bridge.clone()));
        let vector_store = Arc::new(ObjectStoreVectorRecordStore::new(bridge.clone()));
        let legacy_store = Arc::new(VectorOpsTableRecordStore::new(vector_ops));
        let routed_store: Arc<dyn TableRecordStore> = Arc::new(
            CatalogRoutingTableRecordStore::new(iceberg_store, vector_store, legacy_store),
        );
        let source_reader = Arc::new(TableRecordStoreSourceReader::new(routed_store.clone()));
        let table_write_executor = Arc::new(
            DataFusionTableWriteExecutor::new(source_reader, routed_store.clone())
                .with_object_store_bridge(bridge),
        );

        Self::with_record_store_and_table_write_executor(
            catalog_manager,
            routed_store,
            table_write_executor,
        )
    }

    /// Create a DML service over explicit DML and table-write executors.
    pub fn with_record_store_and_table_write_executor(
        catalog_manager: Arc<CatalogManager>,
        record_store: Arc<dyn TableRecordStore>,
        table_write_executor: Arc<dyn TableWriteExecutor>,
    ) -> Self {
        Self {
            catalog_manager,
            record_store,
            table_write_executor,
            dml_lock_service: None,
            conditional_key_store: None,
            publish_lease: None,
            #[cfg(feature = "abac-policy")]
            abac_enforcer: None,
            held_op_locks: None,
            deferred_stats: None,
            deferred_live_deletes: None,
            retained_dml_guards: None,
        }
    }

    /// ADR-095 D3: a copy of this service for executing one transaction's
    /// statements against `record_store` (the staging store) while the caller
    /// holds `held_op_locks`. Everything else (catalog, DML leases, ABAC) is
    /// shared. The table-write executor is kept but never reached from a fork:
    /// INSERT … SELECT is refused inside a transaction and otherwise runs
    /// directly, through [`Self::holding_op_locks`] (it would bypass staging).
    pub fn fork_for_transaction(
        &self,
        record_store: Arc<dyn TableRecordStore>,
        held_op_locks: std::collections::HashSet<TableIdentifier>,
    ) -> Self {
        Self {
            catalog_manager: self.catalog_manager.clone(),
            record_store,
            table_write_executor: self.table_write_executor.clone(),
            dml_lock_service: self.dml_lock_service.clone(),
            conditional_key_store: self.conditional_key_store.clone(),
            publish_lease: self.publish_lease.clone(),
            #[cfg(feature = "abac-policy")]
            abac_enforcer: self.abac_enforcer.clone(),
            held_op_locks: Some(Arc::new(held_op_locks)),
            deferred_stats: Some(Arc::new(parking_lot::Mutex::new(Vec::new()))),
            deferred_live_deletes: Some(Arc::new(parking_lot::Mutex::new(Vec::new()))),
            retained_dml_guards: Some(Arc::new(parking_lot::Mutex::new(Vec::new()))),
        }
    }

    /// This service for one write that cannot stage: the same record store and
    /// the same immediate effects, but the caller holds `held_op_locks` for the
    /// whole write ([`crate::services::atomic_txn::LockedDirectWrite`]).
    pub fn holding_op_locks(
        &self,
        held_op_locks: std::collections::HashSet<TableIdentifier>,
    ) -> Self {
        let mut service = self.fork_for_transaction(self.record_store.clone(), held_op_locks);
        service.deferred_stats = None;
        service.deferred_live_deletes = None;
        service.retained_dml_guards = None;
        service
    }

    /// A transaction fork ([`Self::fork_for_transaction`]) for a connection
    /// that drives its statements one at a time: the lock set is not known at
    /// `BEGIN`, so each statement may grow it. This is the same fork over the
    /// same staged record store, the same deferred-statistics queue and the
    /// same retained guards, holding `held_op_locks` instead of the set it
    /// was forked with. `self` must be a transaction fork.
    pub fn refork_with_held_op_locks(
        &self,
        held_op_locks: std::collections::HashSet<TableIdentifier>,
    ) -> Self {
        debug_assert!(
            self.held_op_locks.is_some(),
            "refork_with_held_op_locks is defined for a transaction fork only"
        );
        let mut fork = self.fork_for_transaction(self.record_store.clone(), held_op_locks);
        fork.deferred_stats = self.deferred_stats.clone();
        fork.deferred_live_deletes = self.deferred_live_deletes.clone();
        fork.retained_dml_guards = self.retained_dml_guards.clone();
        fork
    }

    /// Drain the statistics bumps this transaction fork queued (empty when not
    /// a fork). Hand them to [`Self::apply_deferred_stats`] after the commit is
    /// durable; drop them if it fails.
    pub fn take_deferred_stats(&self) -> Vec<DeferredStatBump> {
        self.deferred_stats
            .as_ref()
            .map(|queue| std::mem::take(&mut *queue.lock()))
            .unwrap_or_default()
    }

    /// Drain the live-delete publications this transaction fork queued (empty
    /// when not a fork). Hand them to [`Self::publish_deferred_live_deletes`]
    /// after the commit is durable; drop them if it fails.
    pub fn take_deferred_live_deletes(&self) -> Vec<DeferredLiveDelete> {
        self.deferred_live_deletes
            .as_ref()
            .map(|queue| std::mem::take(&mut *queue.lock()))
            .unwrap_or_default()
    }

    /// Publish what a committed transaction deleted, one successor for each
    /// table, while the caller still holds the table locks and DML leases.
    /// `max_lsn` is the highest LSN of the commit: its records are one WAL
    /// group, so no other write lies between a tombstone and it.
    pub async fn publish_deferred_live_deletes(
        &self,
        deletes: Vec<DeferredLiveDelete>,
        max_lsn: Option<u64>,
    ) {
        for delete in deletes {
            self.publish_live_deletes(
                &delete.table_id,
                &delete.table,
                &delete.oids,
                delete.tenant.as_deref(),
                max_lsn,
            )
            .await;
        }
    }

    /// Drain the DML lease guards this transaction fork retained; release them
    /// after the commit is durable (or on failure).
    pub fn take_retained_dml_guards(&self) -> Vec<DmlLockGuard> {
        self.retained_dml_guards
            .as_ref()
            .map(|guards| std::mem::take(&mut *guards.lock()))
            .unwrap_or_default()
    }

    /// End-of-statement handling for DML lease guards: release them now, or —
    /// in a transaction fork — retain them until the durable commit.
    async fn finish_dml_guards(&self, guards: impl IntoIterator<Item = DmlLockGuard>) {
        match &self.retained_dml_guards {
            Some(retained) => retained.lock().extend(guards),
            None => {
                for guard in guards {
                    guard.release().await;
                }
            }
        }
    }

    /// Apply the statistics each statement of a committed transaction queued,
    /// in statement order: one read-modify-write commit per statement.
    /// Best-effort, like every statistics update (planner-only, never data).
    pub async fn apply_deferred_stats(&self, bumps: Vec<DeferredStatBump>) {
        for DeferredStatBump {
            table,
            tenant,
            delta,
        } in bumps
        {
            self.apply_statistics_delta(&table, tenant.as_deref(), delta)
                .await;
        }
    }

    /// Whether a fenced `ConditionalKeyStore` is wired (`oltp-integrity`). Its
    /// claims live in a second log, so a transaction cannot commit atomically
    /// with it yet (TD-PGOLTP-3) — callers fail closed.
    pub fn has_conditional_key_store(&self) -> bool {
        self.conditional_key_store.is_some()
    }

    /// Whether the open transaction staged a write to this table that only
    /// reads through this service see ([`TableRecordStore::has_staged_writes_for`]).
    pub fn has_staged_writes_for(
        &self,
        table_schema: &CatalogTableSchema,
        tenant_context: Option<&TenantContext>,
    ) -> bool {
        self.record_store
            .has_staged_writes_for(table_schema, tenant_context)
    }

    /// Whether one unit can hold a write to `table_name` and to what `scope`
    /// adds: their record stores commit atomically
    /// ([`TableRecordStore::supports_atomic_commit_for`]), and no key claims
    /// are kept outside the unit ([`Self::has_conditional_key_store`]). A table
    /// that does not exist is left for the statement to report.
    pub async fn supports_atomic_commit(
        &self,
        table_name: &str,
        tenant_context: Option<&TenantContext>,
        scope: TxnLockScope,
    ) -> Result<bool> {
        if self.has_conditional_key_store() {
            return Ok(false);
        }
        let tables = self
            .transaction_op_lock_set(&[(table_name.to_string(), tenant_context.cloned(), scope)])
            .await?;
        Ok(self
            .locked_table_definitions(table_name, tenant_context, &tables)
            .await?
            .iter()
            .all(|table| self.record_store.supports_atomic_commit_for(&table.schema)))
    }

    /// The op-lock set a transaction touching `tables` must hold: each table
    /// plus what its statement walks ([`TxnLockScope`]), resolved in each
    /// entry's tenant scope.
    pub async fn transaction_op_lock_set(
        &self,
        tables: &[(String, Option<TenantContext>, TxnLockScope)],
    ) -> Result<std::collections::HashSet<TableIdentifier>> {
        let mut set = std::collections::HashSet::new();
        // Only DELETE walks the ON DELETE cascade closure, and only an UPDATE of
        // a UNIQUE column its referencing children; everything else holds just
        // its target (`ensure_held` fails closed if that is ever too small).
        // Skipping the walk avoids a tenant-wide catalog scan per statement
        // (review S4a F7).
        for (table_name, tenant_context, scope) in tables {
            let (catalog, table_id) = self
                .catalog_manager
                .resolve_table_scoped(
                    table_name,
                    tenant_context.as_ref().map(|t| t.tenant_id.as_str()),
                )
                .await?;
            if !matches!(scope, TxnLockScope::Target) && catalog.table_exists(&table_id).await? {
                let schema = catalog.get_table(&table_id).await?;
                match scope {
                    TxnLockScope::Target => {}
                    TxnLockScope::DeleteCascade => {
                        for (namespace, name) in self
                            .discover_cascade_child_set(
                                &catalog,
                                &table_id,
                                &schema,
                                tenant_context.as_ref(),
                            )
                            .await?
                        {
                            set.insert(TableIdentifier { namespace, name });
                        }
                    }
                    TxnLockScope::UpdateColumns(columns) => {
                        for child in self
                            .children_referencing_columns(
                                &catalog,
                                &table_id,
                                &schema,
                                columns,
                                tenant_context.as_ref(),
                            )
                            .await?
                        {
                            set.insert(child.child_id);
                        }
                    }
                }
            }
            set.insert(table_id);
        }
        Ok(set)
    }

    /// The current definition of each of `tables`, read while the caller holds
    /// their op-locks. All of them live in the catalog `table_name` resolves in.
    /// A table that does not exist has none: the statement reports it.
    pub async fn locked_table_definitions(
        &self,
        table_name: &str,
        tenant_context: Option<&TenantContext>,
        tables: &std::collections::HashSet<TableIdentifier>,
    ) -> Result<Vec<LockedTableDefinition>> {
        let (catalog, _) = self
            .catalog_manager
            .resolve_table_scoped(table_name, tenant_context.map(|t| t.tenant_id.as_str()))
            .await?;
        let mut definitions = Vec::with_capacity(tables.len());
        for table_id in tables {
            if catalog.table_exists(table_id).await? {
                let schema = catalog.get_table(table_id).await?;
                definitions.push(LockedTableDefinition {
                    catalog: catalog.clone(),
                    table_id: table_id.clone(),
                    schema,
                });
            }
        }
        Ok(definitions)
    }

    /// Acquire a transaction's whole op-lock set, in the registry's deterministic
    /// order (the same order cascade DELETE uses, so no lock-order inversion).
    pub async fn acquire_transaction_op_locks(
        &self,
        tables: &std::collections::HashSet<TableIdentifier>,
    ) -> Result<Vec<tokio::sync::OwnedSemaphorePermit>> {
        self.catalog_manager
            .op_locks()
            .acquire_sorted(tables.iter().cloned().collect())
            .await
    }

    /// Acquire `table_id`'s op-lock, or — in a transaction fork — confirm the
    /// caller already holds it (fail closed otherwise).
    async fn op_lock(
        &self,
        table_id: &TableIdentifier,
    ) -> Result<Option<tokio::sync::OwnedSemaphorePermit>> {
        match &self.held_op_locks {
            Some(held) => {
                Self::ensure_held(held, std::slice::from_ref(table_id))?;
                Ok(None)
            }
            None => {
                let tables = vec![table_id.clone()];
                Ok(self.wait_for_op_locks(tables).await?.pop())
            }
        }
    }

    /// Sorted multi-table form of [`Self::op_lock`].
    async fn op_locks_sorted(
        &self,
        tables: Vec<TableIdentifier>,
    ) -> Result<Vec<tokio::sync::OwnedSemaphorePermit>> {
        match &self.held_op_locks {
            Some(held) => {
                Self::ensure_held(held, &tables)?;
                Ok(Vec::new())
            }
            None => self.wait_for_op_locks(tables).await,
        }
    }

    /// The op-locks of a write that no pgwire session bounds (REST, gRPC,
    /// embedded). An open pgwire transaction holds its tables until it ends, so
    /// the wait ends after [`CONNECTION_LOCK_WAIT`] with a retryable conflict,
    /// before anything is read or written.
    ///
    /// [`CONNECTION_LOCK_WAIT`]: crate::services::atomic_txn::CONNECTION_LOCK_WAIT
    async fn wait_for_op_locks(
        &self,
        tables: Vec<TableIdentifier>,
    ) -> Result<Vec<tokio::sync::OwnedSemaphorePermit>> {
        let mut names: Vec<_> = tables.iter().map(|table| table.name.clone()).collect();
        names.sort();
        let locks = self.catalog_manager.op_locks().acquire_sorted(tables);
        match tokio::time::timeout(crate::services::atomic_txn::CONNECTION_LOCK_WAIT, locks).await {
            Ok(permits) => permits,
            Err(_) => Err(crate::core::errors::ProximaDBError::DmlLockConflict {
                resource: format!("{} (an open transaction has written it)", names.join(", ")),
                holder: None,
            }
            .into()),
        }
    }

    /// INSERT … SELECT reads its source with a system context, so a caller
    /// under a row or column access policy could copy what the policy hides
    /// into a table they may read: refused (TD-INSSEL-1).
    pub(crate) fn refuse_governed_copy(
        &self,
        statement: &DmlStatement,
        caller: PortIdentity<'_>,
    ) -> Result<()> {
        #[cfg(feature = "abac-policy")]
        if matches!(
            statement,
            DmlStatement::InsertSelect { .. } | DmlStatement::InsertOverwrite { .. }
        ) && self.relational_abac_required(caller)
        {
            return Err(RelationalConstraintViolation::new(
                RelationalConstraintKind::FeatureNotSupported,
                "INSERT … SELECT is not supported for a caller under a row or column access policy yet (TD-INSSEL-1)",
            )
            .into());
        }
        #[cfg(not(feature = "abac-policy"))]
        let _ = (statement, caller);
        Ok(())
    }

    fn ensure_held(
        held: &std::collections::HashSet<TableIdentifier>,
        tables: &[TableIdentifier],
    ) -> Result<()> {
        if let Some(missing) = tables.iter().find(|table| !held.contains(*table)) {
            return Err(anyhow!(
                "transaction commit does not hold the operation lock for table '{}' \
                 (its lock set changed while committing); refusing to write it unlocked",
                missing.name
            ));
        }
        Ok(())
    }

    /// F2 (ADR-072 D3/D5): wire a fenced `ConditionalKeyStore` so composite-PK
    /// uniqueness is enforced atomically at write time rather than by the
    /// check-then-act probe. Injected at the composition root under the
    /// `oltp-integrity` feature; absent by default.
    pub fn with_conditional_key_store(
        mut self,
        store: Arc<dyn proximadb_storage_ports::ConditionalKeyStore>,
    ) -> Self {
        self.conditional_key_store = Some(store);
        self
    }

    /// Wire the write-lease authority the live delete publisher consults
    /// before its successor CAS (the fence contract's gate 4). The SAME
    /// authority value DDL consults, so the publication lanes cannot
    /// disagree about who may publish.
    pub fn with_publish_lease(
        mut self,
        lease: Arc<crate::services::write_lease::WriteLeaseAuthority>,
    ) -> Self {
        self.publish_lease = Some(lease);
        self
    }

    /// Mutating setter for the publish lease — pgwire builds a fresh
    /// per-connection `DmlService` and attaches the authority after
    /// assembly (mirroring `DdlService::set_write_lease_authority`); the
    /// connection owns the Arc uniquely, so `Arc::get_mut` applies.
    pub fn set_publish_lease(
        &mut self,
        lease: Arc<crate::services::write_lease::WriteLeaseAuthority>,
    ) {
        self.publish_lease = Some(lease);
    }

    /// TD-DML-3: the fenced-store identity of a primary-key tuple, scoped by
    /// the SESSION tenant (the partition the row lives in). DML records carry
    /// an empty `tenant_id`, so keying on the record alone made two tenants'
    /// same-named tables share one PK fence.
    fn cks_identity(
        tenant_context: Option<&TenantContext>,
        record_tenant: &str,
        table: &str,
        values: &[ProximaValue],
    ) -> Result<proximadb_storage_ports::Identity> {
        let tenant = tenant_context
            .map(|tc| tc.tenant_id.as_str())
            .filter(|tenant| !tenant.is_empty())
            .unwrap_or(record_tenant);
        Ok(proximadb_storage_ports::Identity::from_bytes(
            proximadb_data_model::key_codec::encode_identity(tenant, table, values)?,
        ))
    }

    /// TD-DML-3: startup reconciliation of fenced PK claims against the record
    /// store (run after WAL replay) — releases every claim whose row does not
    /// exist and whose write is provably not durable, or whose table no longer
    /// exists. A claim that cannot be routed or checked is kept (fail closed).
    /// Returns the number of claims released. No-op without a CKS or when the
    /// CKS backend cannot enumerate its claims.
    pub async fn reconcile_conditional_key_claims(&self) -> Result<usize> {
        let Some(cks) = &self.conditional_key_store else {
            return Ok(0);
        };
        let Some(claims) = cks.live_claims().await? else {
            return Ok(0);
        };
        let mut released = 0usize;
        for (id, oid) in claims {
            let Ok((tenant, table)) =
                proximadb_data_model::key_codec::decode_identity_scope(id.as_bytes())
            else {
                continue;
            };
            let tenant_scope = (!tenant.is_empty()).then_some(tenant.as_str());
            let Ok((catalog, table_id)) = self
                .catalog_manager
                .resolve_table_scoped(&table, tenant_scope)
                .await
            else {
                continue;
            };
            let release = match catalog.table_exists(&table_id).await {
                Ok(false) => true,
                Ok(true) => {
                    let schema = catalog.get_table(&table_id).await?;
                    let tenant_context = tenant_scope.map(TenantContext::for_tenant_id);
                    matches!(
                        self.row_state(&schema, &table_id, &oid.0, tenant_context.as_ref())
                            .await?,
                        RowState::Absent
                    ) && self
                        .record_store
                        .durable_row_write(&schema, &oid.0, tenant_context.as_ref())
                        .await?
                        != Some(true)
                }
                Err(_) => false,
            };
            if release {
                cks.tombstone(&id, proximadb_storage_ports::Generation(0))
                    .await?;
                released += 1;
            }
        }
        if released > 0 {
            info!(
                released,
                "released fenced PK claims whose rows do not exist"
            );
        }
        Ok(released)
    }

    /// TD-DML-3 (`abac-policy`): a `DO UPDATE` may only rewrite a conflicting
    /// row the caller can see (PostgreSQL's UPDATE `USING` check, 42501).
    #[cfg(feature = "abac-policy")]
    fn check_on_conflict_update_visible(
        &self,
        identity: Option<&proximadb_runtime::OwnedPortIdentity>,
        table_schema: &CatalogTableSchema,
        existing: &ExistingRow,
    ) -> Result<()> {
        use crate::security::rls::AbacScanResult;
        let Some(identity) = identity else {
            return Ok(()); // internal statement: no caller policy applies
        };
        let denied = || -> anyhow::Error {
            RelationalConstraintViolation::new(
                RelationalConstraintKind::InsufficientPrivilege,
                format!(
                    "new row violates row-level security policy (USING expression) for table \"{}\": ON CONFLICT DO UPDATE cannot update a conflicting row the caller cannot see",
                    table_schema.name
                ),
            )
            .into()
        };
        match self.abac_row_filter(identity.as_borrowed(), table_schema) {
            None | Some(AbacScanResult::Unrestricted) => Ok(()),
            Some(AbacScanResult::Denied(_)) => Err(denied()),
            Some(AbacScanResult::Restricted(visible)) => {
                let admitted = match existing {
                    ExistingRow::Envelope(record) => visible(record),
                    ExistingRow::Projection(projection) => {
                        let mut record = ProximaRecord {
                            oid: projection.id.clone(),
                            ..ProximaRecord::default()
                        };
                        for (key, value) in &projection.props {
                            record
                                .props
                                .insert(key.clone(), ProximaTreeNode::Value(value.clone()));
                        }
                        visible(&record)
                    }
                };
                if admitted { Ok(()) } else { Err(denied()) }
            }
        }
    }

    /// T4.1: Get the canonical table-record store.
    ///
    /// Provides access to the record store for components that need direct
    /// read/write access to table records, such as the `RelationalExpander`
    /// in the cross-modal fusion seam (F-D).
    pub fn record_store(&self) -> Arc<dyn TableRecordStore> {
        self.record_store.clone()
    }

    /// Attach the tenant-scoped DML lock service.
    pub fn with_dml_lock_service(mut self, dml_lock_service: Arc<DmlLockService>) -> Self {
        self.dml_lock_service = Some(dml_lock_service);
        self
    }

    /// FA-c Phase 2: wire an ABAC enforcer so relational scans filter rows by the
    /// requesting subject's policy. Behind `abac-policy`; absent (no enforcement)
    /// by default. The enforcer is a self-contained policy (holds authority +
    /// predicate store + epochs + bindings).
    #[cfg(feature = "abac-policy")]
    pub fn with_abac_enforcer(mut self, enforcer: Arc<crate::security::rls::AbacEnforcer>) -> Self {
        self.abac_enforcer = Some(enforcer);
        self
    }

    /// Attach the process-shared ABAC enforcer after construction.
    ///
    /// The pgwire protocol builds its per-connection DML façade only after the
    /// socket is accepted, so it cannot use the consuming builder without
    /// rebuilding other already-attached dependencies. The composition root
    /// calls this exactly once while its `Arc<DmlService>` is still unique.
    #[cfg(feature = "abac-policy")]
    pub fn set_abac_enforcer(&mut self, enforcer: Arc<crate::security::rls::AbacEnforcer>) {
        self.abac_enforcer = Some(enforcer);
    }

    /// TD-ABAC-10c: whether row-level enforcement is armed on this service.
    ///
    /// Read-paths that CANNOT enforce (they lack the row-filter wiring
    /// [`Self::abac_row_filter`] feeds) use this to fail closed rather than
    /// serve unenforced rows — see the legacy single-table SELECT fallback in
    /// the pgwire protocol. Deliberately not "enforce here too": a second
    /// enforcement implementation for the same rows is the drift seam ADR-087
    /// exists to remove.
    #[cfg(feature = "abac-policy")]
    pub fn has_abac_enforcer(&self) -> bool {
        self.abac_enforcer.is_some()
    }

    async fn write_record_mutations(
        &self,
        table_schema: &CatalogTableSchema,
        mutations: Vec<TableRecordMutation>,
        tenant_context: Option<&TenantContext>,
    ) -> Result<crate::services::record_store::TableRecordWriteResult> {
        self.record_store
            .write_mutations(table_schema, mutations, tenant_context)
            .await
    }

    /// Execute a DML statement (single-tenant / unscoped).
    pub async fn execute(&self, statement: DmlStatement) -> Result<DmlResult> {
        self.execute_scoped(statement, None).await
    }

    /// Execute a DML statement within a tenant scope (TD-064). The tenant
    /// context selects the catalog schema row (via `resolve_table_scoped`) and
    /// the record partition (threaded into `write_mutations` / FK / unique
    /// checks). `None` ⇒ single-tenant, identical to the legacy path.
    pub async fn execute_scoped(
        &self,
        statement: DmlStatement,
        tenant_context: Option<&TenantContext>,
    ) -> Result<DmlResult> {
        self.execute_scoped_inner(statement, tenant_context, false)
            .await
    }

    /// [`Self::execute_scoped`] for a statement with a `RETURNING` clause: the
    /// same execution, and the result also carries the rows the clause
    /// describes ([`DmlResult::returned_records`]).
    pub async fn execute_scoped_returning(
        &self,
        statement: DmlStatement,
        tenant_context: Option<&TenantContext>,
    ) -> Result<DmlResult> {
        self.execute_scoped_inner(statement, tenant_context, true)
            .await
    }

    async fn execute_scoped_inner(
        &self,
        statement: DmlStatement,
        tenant_context: Option<&TenantContext>,
        capture_returned: bool,
    ) -> Result<DmlResult> {
        let start = std::time::Instant::now();

        let result = match statement {
            DmlStatement::Insert {
                table_name,
                columns,
                values,
            } => {
                self.execute_insert(
                    &table_name,
                    &columns,
                    values,
                    tenant_context,
                    capture_returned,
                )
                .await?
            }
            DmlStatement::Update {
                table_name,
                assignments,
                where_clause,
            } => {
                self.execute_update(
                    &table_name,
                    assignments,
                    where_clause,
                    tenant_context,
                    capture_returned,
                )
                .await?
            }
            DmlStatement::Delete {
                table_name,
                where_clause,
            } => {
                self.execute_delete(&table_name, where_clause, tenant_context, capture_returned)
                    .await?
            }
            DmlStatement::Upsert {
                table_name,
                columns,
                values,
                on_conflict,
            } => {
                self.execute_upsert(
                    &table_name,
                    &columns,
                    values,
                    &on_conflict,
                    tenant_context,
                    capture_returned,
                )
                .await?
            }
            DmlStatement::InsertSelect { plan, columns }
            | DmlStatement::InsertOverwrite { plan, columns } => {
                if capture_returned {
                    return Err(RelationalConstraintViolation::new(
                        RelationalConstraintKind::FeatureNotSupported,
                        "INSERT ... SELECT with RETURNING is not supported",
                    )
                    .into());
                }
                // TD-113 family: thread the connection tenant so the target table
                // resolves within the tenant scope and the bulk-append writes into
                // the tenant's partition (was `None` → cross-tenant / unscoped).
                self.plan_table_write(&plan, &columns, tenant_context)
                    .await?
            }
        };

        Ok(result.with_execution_time(start.elapsed().as_micros() as u64))
    }

    /// TD-064 write-authz gate: does `table_name` resolve to an existing table
    /// within the tenant scope? pgwire uses this pre-execute to deny cross-tenant
    /// writes with `42P01` (relation does not exist) — never leaking existence of
    /// another tenant's table.
    pub async fn table_visible_for_tenant(
        &self,
        table_name: &str,
        tenant: Option<&str>,
    ) -> Result<bool> {
        let (catalog, table_id) = self
            .catalog_manager
            .resolve_table_scoped(table_name, tenant)
            .await?;
        catalog.table_exists(&table_id).await
    }

    async fn acquire_table_dml_lock(
        &self,
        table_id: &TableIdentifier,
        tenant_context: Option<&TenantContext>,
        intent: LockIntent,
    ) -> Result<Option<DmlLockGuard>> {
        let Some(lock_service) = &self.dml_lock_service else {
            return Ok(None);
        };

        let tenant_id = tenant_context
            .map(|tc| tc.tenant_id.as_str())
            .unwrap_or(DEFAULT_TENANT_PLACEHOLDER);
        let namespace_id = Self::dml_lock_namespace_id(table_id, tenant_context);
        let scope = DmlLockScope::Table {
            schema_name: namespace_id.clone(),
            table_name: table_id.name.clone(),
        };

        let guard = lock_service
            .acquire_dml_lock_guard_with_clock(
                tenant_id,
                Some(namespace_id.as_str()),
                scope,
                intent,
                Self::now_unix_ms,
            )
            .await;
        match guard {
            Ok(g) => Ok(Some(g)),
            Err(e) => {
                // A lock conflict → typed ProximaDBError so protocol layers can
                // map it (pgwire SQLSTATE 55P03 / gRPC ABORTED). Walk the chain
                // (anyhow downcast_ref only sees the top error) to find the
                // cluster-local conflict detail.
                use crate::cluster::partition_lease::DmlLockAcquireError;
                if let Some(conflict) = e
                    .chain()
                    .find_map(|s| s.downcast_ref::<DmlLockAcquireError>())
                {
                    let (resource, holder) = conflict.resource_holder();
                    return Err(crate::core::errors::ProximaDBError::DmlLockConflict {
                        resource,
                        holder,
                    }
                    .into());
                }
                // Non-conflict failure — propagate with context.
                Err(e).with_context(|| {
                    format!(
                        "acquiring DML lock for tenant '{tenant_id}', namespace '{namespace_id}', table '{}'",
                        table_id.name
                    )
                })
            }
        }
    }

    fn dml_lock_namespace_id(
        table_id: &TableIdentifier,
        tenant_context: Option<&TenantContext>,
    ) -> String {
        let namespace = if let Some(tenant) = tenant_context {
            table_id
                .namespace
                .strip_prefix(std::slice::from_ref(&tenant.tenant_id))
                .unwrap_or(table_id.namespace.as_slice())
        } else {
            table_id.namespace.as_slice()
        };

        if namespace.is_empty() {
            DrPathBuilder::DEFAULT_NAMESPACE_ID.to_string()
        } else {
            namespace.join(".")
        }
    }

    /// Scan current visible records for a cataloged table through the shared
    /// table-record store boundary.
    pub async fn scan_table_records(
        &self,
        table_name: &str,
        limit: Option<usize>,
    ) -> Result<(CatalogTableSchema, Vec<ProximaRecord>)> {
        self.scan_table_records_with_predicates(table_name, limit, &[])
            .await
    }

    /// Scan current visible records and apply simple catalog-shaped predicates
    /// behind the DML/catalog boundary.
    pub async fn scan_table_records_with_predicates(
        &self,
        table_name: &str,
        limit: Option<usize>,
        predicates: &[RelationalSelectPredicateInput],
    ) -> Result<(CatalogTableSchema, Vec<ProximaRecord>)> {
        self.select_table_records(table_name, limit, predicates)
            .await
    }

    /// CDC change-feed (P2): row-level changes for `table_name` with WAL sequence number
    /// strictly greater than `since_lsn`, oldest first, for the table `tenant` owns.
    ///
    /// The table is resolved within `tenant`'s namespace first; `Ok(None)` when it
    /// is not visible to `tenant` (absent and another tenant's table look the same).
    /// The feed then keeps only WAL entries written by `tenant`, across the table's
    /// partition keys (stable object id and legacy bare name). Entries written
    /// before tenant stamping (no `tenant_id`) belong to the default tenant.
    /// A table in the vector store has no feed: `NoChangeFeed`.
    pub async fn changes_since_for_tenant(
        &self,
        table_name: &str,
        tenant: &str,
        since_lsn: u64,
    ) -> Result<Option<Vec<crate::services::record_store::ChangeRow>>> {
        if tenant.is_empty() {
            return Ok(None);
        }
        let is_default = tenant == proximadb_tenant::DEFAULT_TENANT;
        // The resolved table must sit in the tenant's own namespace.
        match self
            .catalog_manager
            .resolve_table_scoped(table_name, Some(tenant))
            .await
        {
            Ok((_, id)) if id.namespace.first().map(String::as_str) == Some(tenant) => {}
            _ => return Ok(None),
        }
        let schema = match self.resolve_select_table(table_name, Some(tenant)).await {
            Ok((schema, _)) => schema,
            Err(error) => {
                tracing::debug!(table = %table_name, %error, "change feed: table not visible to tenant");
                return Ok(None);
            }
        };
        // An empty answer would say that nothing changed.
        if TableRecordStoreRoute::for_schema(&schema) != TableRecordStoreRoute::RelationalStorage {
            return Err(crate::services::record_store::NoChangeFeed {
                table: table_name.to_string(),
            }
            .into());
        }
        let (primary, legacy) = crate::services::record_store::memtable_partition_keys(&schema);
        let mut keys = vec![primary];
        keys.extend(legacy);
        let mut tenants = vec![Some(tenant)];
        if is_default {
            tenants.push(None);
        }
        let mut seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        for key in &keys {
            for scope in &tenants {
                for row in self
                    .record_store
                    .read_changes_since_scoped(key, *scope, since_lsn)
                    .await?
                {
                    if seen.insert(row.lsn) {
                        out.push(row);
                    }
                }
            }
        }
        out.sort_by_key(|row| row.lsn);
        Ok(Some(out))
    }

    /// Select current visible records and resolve projection columns inside the
    /// DML/catalog boundary.
    pub async fn select_table_records_with_projection(
        &self,
        table_name: &str,
        projection_column_names: &[String],
        limit: Option<usize>,
        predicates: &[RelationalSelectPredicateInput],
        tenant_context: Option<&TenantContext>,
    ) -> Result<RelationalSelectResult> {
        let (table_schema, table_id_name) = self
            .resolve_select_table(table_name, tenant_context.map(|t| t.tenant_id.as_str()))
            .await?;
        Self::ensure_native_select_layout(&table_schema)?;
        let selected_columns =
            Self::resolve_select_projection(&table_schema, projection_column_names)?;
        let predicates = Self::resolve_select_predicates(&table_schema, predicates)?;
        let (access_path, records) = self
            .select_table_records_with_resolved_predicates(
                &table_schema,
                &table_id_name,
                limit,
                &predicates,
                tenant_context,
            )
            .await?;
        let rows = Self::project_select_rows(&records, &table_schema, &selected_columns)?;
        let route_metadata = Self::select_route_metadata(
            &table_schema,
            &selected_columns,
            predicates.len(),
            limit,
            access_path,
        );

        Ok(RelationalSelectResult {
            selected_columns,
            route_metadata,
            rows,
        })
    }

    /// The columns a legacy single-table SELECT returns, resolved exactly as
    /// [`Self::select_table_records_with_projection_where`] and
    /// [`Self::select_table_records_with_projection`] resolve them, without
    /// scanning a row. pgwire's extended protocol uses it to answer
    /// `Describe` with the shape `Execute` will stream (TD-PGEXT-1).
    pub async fn describe_select_columns(
        &self,
        table_name: &str,
        projection_column_names: &[String],
        tenant: Option<&str>,
    ) -> Result<Vec<CatalogColumn>> {
        let (table_schema, _) = self.resolve_select_table(table_name, tenant).await?;
        Self::resolve_select_projection(&table_schema, projection_column_names)
    }

    /// Resolve a `RETURNING` list against `table_name`'s columns, in the
    /// caller's tenant scope: the shape Describe reports and the rows are
    /// projected by. A column the table does not have is an error (PostgreSQL
    /// 42703).
    pub async fn returning_shape(
        &self,
        table_name: &str,
        items: &[ReturningItem],
        tenant: Option<&TenantContext>,
    ) -> Result<ReturningShape> {
        let (table_schema, _) = self
            .resolve_select_table(table_name, tenant.map(|t| t.tenant_id.as_str()))
            .await?;
        let mut columns = Vec::new();
        for item in items {
            match item {
                ReturningItem::Wildcard => {
                    for column in &table_schema.columns {
                        columns.push((column.name.clone(), column.clone()));
                    }
                }
                ReturningItem::Column { source, output } => columns.push((
                    output.clone(),
                    Self::resolve_select_column(&table_schema, source).cloned()?,
                )),
            }
        }
        Ok(ReturningShape {
            table_schema,
            columns,
        })
    }

    /// The rows a statement wrote ([`DmlResult::returned_records`]) projected
    /// onto a resolved `RETURNING` list, in record order.
    pub fn project_returning(
        records: &[ProximaRecord],
        shape: &ReturningShape,
    ) -> Result<Vec<Vec<ProximaValue>>> {
        let selected: Vec<CatalogColumn> = shape
            .columns
            .iter()
            .map(|(_, column)| column.clone())
            .collect();
        records
            .iter()
            .map(|record| Self::project_one_record(record, &shape.table_schema, &selected))
            .collect()
    }

    /// Select current visible records for a catalog table using the same faithful
    /// boolean [`WhereClause`] IR that UPDATE/DELETE use — so OR / mixed-AND-OR /
    /// grouped SELECT predicates push into the scan instead of degrading to a full
    /// table scan. `where_clause = None` means no `WHERE` (scan all, capped by limit).
    ///
    /// This converges the pgwire SELECT WHERE path onto [`RelationalPredicateTree`]
    /// (built by [`Self::where_clause_to_predicate_tree`]) and reuses the exact
    /// OR-safe PK fast-path ([`Self::extract_pk_candidate_ids`]) + tree evaluator
    /// ([`Self::eval_predicate_tree`]) that drive UPDATE/DELETE. The flat
    /// [`Self::select_table_records_with_projection`] is retained unchanged for
    /// callers that still pass a flat predicate Vec.
    pub async fn select_table_records_with_projection_where(
        &self,
        table_name: &str,
        projection_column_names: &[String],
        limit: Option<usize>,
        where_clause: Option<&WhereClause>,
        tenant_context: Option<&TenantContext>,
    ) -> Result<RelationalSelectResult> {
        self.select_table_records_with_checked_where(
            table_name,
            projection_column_names,
            limit,
            where_clause,
            &[],
            tenant_context,
        )
        .await
    }

    pub(crate) async fn select_table_records_with_checked_where(
        &self,
        table_name: &str,
        projection_column_names: &[String],
        limit: Option<usize>,
        where_clause: Option<&WhereClause>,
        quoted_predicate_columns: &[String],
        tenant_context: Option<&TenantContext>,
    ) -> Result<RelationalSelectResult> {
        let (table_schema, table_id_name) = self
            .resolve_select_table(table_name, tenant_context.map(|t| t.tenant_id.as_str()))
            .await?;
        for name in quoted_predicate_columns {
            if Self::select_column_index(&table_schema.columns, name, false).is_none() {
                return Err(anyhow!(
                    "Column '{}' does not exist in table '{}'",
                    name,
                    table_schema.name
                ));
            }
        }
        Self::ensure_native_select_layout(&table_schema)?;
        let selected_columns =
            Self::resolve_select_projection(&table_schema, projection_column_names)?;

        let (access_path, records, predicate_count) = match where_clause {
            Some(where_clause) => {
                let tree = self.where_clause_to_predicate_tree(where_clause, &table_schema)?;
                let predicate_count = tree.leaf_count();
                let (access_path, records) = self
                    .select_table_records_with_tree(
                        &table_schema,
                        &table_id_name,
                        limit,
                        where_clause,
                        &tree,
                        tenant_context,
                    )
                    .await?;
                (access_path, records, predicate_count)
            }
            None => {
                // No WHERE: scan all rows up to the limit (no predicate pushed).
                let records = self
                    .record_store
                    .scan_records_filtered(
                        &table_schema,
                        TableRecordScanRequest {
                            filter: None,
                            table_id: table_id_name.clone(),
                            limit,
                            include_vector: true,
                            include_props: true,
                        },
                        None,
                        tenant_context,
                        #[cfg(feature = "abac-policy")]
                        &ReadContext::system(
                            SystemReadReason::Statistics,
                            "dml [CLIENT-PLACEHOLDER]",
                        ),
                    )
                    .await?;
                (RelationalSelectAccessPath::TableScan, records, 0)
            }
        };

        let rows = Self::project_select_rows(&records, &table_schema, &selected_columns)?;
        let route_metadata = Self::select_route_metadata(
            &table_schema,
            &selected_columns,
            predicate_count,
            limit,
            access_path,
        );

        Ok(RelationalSelectResult {
            selected_columns,
            route_metadata,
            rows,
        })
    }

    /// Resolve a catalog table's schema for the relational pipeline (PATH B).
    /// Used by the pipeline's schema-only prefetch (the sync `CatalogLookup`
    /// can't await xCatalog), so the actual rows can be fetched lazily per scan.
    pub async fn resolve_relational_schema(
        &self,
        table_name: &str,
        tenant: Option<&str>,
    ) -> Result<CatalogTableSchema> {
        let (table_schema, _table_id_name) = self.resolve_select_table(table_name, tenant).await?;
        Ok(table_schema)
    }

    pub(crate) async fn resolve_relational_schema_exact(
        &self,
        sql_name: &str,
        tenant: Option<&str>,
    ) -> Result<CatalogTableSchema> {
        let (catalog, table_id) = self
            .catalog_manager
            .resolve_table_scoped_exact(sql_name, tenant)
            .await?;
        catalog.get_table(&table_id).await
    }

    /// FA-c Phase 2: resolve the ABAC row filter for a relational scan. Returns
    /// `None` when enforcement does not apply (no enforcer wired, or no client
    /// subject — e.g. an internal read). Otherwise resolves the subject's
    /// authorization against the held policy; the caller short-circuits a
    /// denied result to zero rows and AND-combines `Restricted` into the user
    /// predicate. Fail-closed: a legacy table lacking stable object/namespace
    /// ids, or a tenant without a stable id, yields `Denied`.
    #[cfg(feature = "abac-policy")]
    pub(crate) fn relational_abac_required(&self, identity: PortIdentity<'_>) -> bool {
        !matches!(
            proximadb_tenant::read_enforcement_composition(
                self.abac_enforcer.is_some(),
                identity.subject.is_some(),
                identity.tenant_stable_id.is_some(),
                identity.auth_class,
            ),
            proximadb_tenant::ReadEnforcementComposition::Passthrough
        )
    }

    #[cfg(feature = "abac-policy")]
    fn abac_row_filter(
        &self,
        identity: PortIdentity<'_>,
        table_schema: &CatalogTableSchema,
    ) -> Option<crate::security::rls::AbacScanResult> {
        match proximadb_tenant::read_enforcement_composition(
            self.abac_enforcer.is_some(),
            identity.subject.is_some(),
            identity.tenant_stable_id.is_some(),
            identity.auth_class,
        ) {
            proximadb_tenant::ReadEnforcementComposition::Passthrough => return None,
            proximadb_tenant::ReadEnforcementComposition::DenyMissingStableId => {
                tracing::warn!(
                    target: "proximadb::tenant_audit",
                    subject = identity.subject,
                    auth_class = %identity.auth_class,
                    table = table_schema.name,
                    "ABAC denied a relational subject whose tenant has no stable policy key"
                );
                return Some(crate::security::rls::AbacScanResult::Denied(
                    proximadb_abac::DenyReason::NoApplicablePolicy,
                ));
            }
            proximadb_tenant::ReadEnforcementComposition::ResolvePolicy => {}
        }
        let enforcer = self.abac_enforcer.as_ref()?;
        let subject = SubjectId(identity.subject?.to_string());
        // Enforcer + client subject are present ⇒ enforce. Fail-closed: a legacy
        // table lacking stable object/namespace ids, or an unknown tenant stable
        // id, denies rather than reading unfiltered.
        let (Some(namespace), Some(table)) =
            (table_schema.stable_namespace_id, table_schema.object_id)
        else {
            return Some(crate::security::rls::AbacScanResult::Denied(
                proximadb_abac::DenyReason::NoApplicablePolicy,
            ));
        };
        let tenant = identity.tenant_stable_id?;
        // B3: build the Target fallibly. `table` is a u64 catalog object id but
        // `Target.table` is u32, and `scope_covers` matches with `==` — a
        // truncating `as u32` could WRAP an id onto a different, legitimately
        // bound table and authorize this read under someone else's policy.
        // Fold the unrepresentable case into the same fail-closed deny the
        // missing-id case above already uses.
        let Some(target) = Target::try_from_object_ids(namespace, table) else {
            return Some(crate::security::rls::AbacScanResult::Denied(
                proximadb_abac::DenyReason::NoApplicablePolicy,
            ));
        };
        Some(enforcer.predicate_for(&subject, tenant, target))
    }

    /// Resolve a Parquet-backed table's ABAC policy for governed DataFusion
    /// execution.
    ///
    /// Returns:
    /// * `Ok(Some(policy))` — enforceable on DataFusion (`Unrestricted`,
    ///   `Restricted(FilterExpression)`, or `Denied`).
    /// * `Ok(None)` — ABAC enforcement does not apply (passthrough).
    /// * `Err(())` — policy carries column-level masking/forbids that the
    ///   DataFusion Parquet path does not enforce; caller MUST fail closed
    ///   (decline DataFusion and fall back to Volcano).
    #[cfg(feature = "abac-policy")]
    pub(crate) fn resolve_parquet_abac_policy(
        &self,
        identity: PortIdentity<'_>,
        table_schema: &CatalogTableSchema,
    ) -> std::result::Result<Option<crate::query::execution::engine::ParquetTableAbacPolicy>, ()>
    {
        use crate::query::execution::engine::ParquetTableAbacPolicy;
        use crate::security::rls::RelationalAbacDecision;

        match proximadb_tenant::read_enforcement_composition(
            self.abac_enforcer.is_some(),
            identity.subject.is_some(),
            identity.tenant_stable_id.is_some(),
            identity.auth_class,
        ) {
            proximadb_tenant::ReadEnforcementComposition::Passthrough => return Ok(None),
            proximadb_tenant::ReadEnforcementComposition::DenyMissingStableId => {
                tracing::warn!(
                    target: "proximadb::tenant_audit",
                    subject = identity.subject,
                    auth_class = %identity.auth_class,
                    table = table_schema.name,
                    "ABAC denied a governed Parquet read whose tenant has no stable policy key"
                );
                return Ok(Some(ParquetTableAbacPolicy::Denied));
            }
            proximadb_tenant::ReadEnforcementComposition::ResolvePolicy => {}
        }
        let Some(enforcer) = self.abac_enforcer.as_ref() else {
            return Ok(None);
        };
        let Some(subject_str) = identity.subject else {
            return Ok(None);
        };
        // Match `relational_read_prelude`: governed subjects must carry a
        // non-empty tenant string as well as stable ids.
        if identity.tenant_id.is_none_or(str::is_empty) {
            return Ok(Some(ParquetTableAbacPolicy::Denied));
        }
        let (Some(namespace), Some(table)) =
            (table_schema.stable_namespace_id, table_schema.object_id)
        else {
            return Ok(Some(ParquetTableAbacPolicy::Denied));
        };
        let Some(tenant) = identity.tenant_stable_id else {
            return Ok(Some(ParquetTableAbacPolicy::Denied));
        };
        let Some(target) = Target::try_from_object_ids(namespace, table) else {
            return Ok(Some(ParquetTableAbacPolicy::Denied));
        };
        let subject = SubjectId(subject_str.to_string());
        match enforcer.relational_decision_for(&subject, tenant, target) {
            RelationalAbacDecision::Unrestricted => Ok(Some(ParquetTableAbacPolicy::Unrestricted)),
            RelationalAbacDecision::Restricted(expr) => {
                Ok(Some(ParquetTableAbacPolicy::Restricted(expr)))
            }
            RelationalAbacDecision::Denied(_) => Ok(Some(ParquetTableAbacPolicy::Denied)),
            RelationalAbacDecision::ColumnMasked => Err(()),
        }
    }

    /// Every visible record of a relational table as a bounded-memory, ordered
    /// chunk stream (P2.4): strictly ascending `oid`, each once, chunks of at
    /// most `chunk_rows`, the caller's ABAC row access applied per chunk. Returns
    /// the resolved catalog schema with it. Records keep their real `oid`;
    /// project them with [`Self::project_one_record`] for column-ordered values.
    pub async fn scan_table_records_chunked(
        &self,
        table_name: &str,
        chunk_rows: usize,
        tenant_context: Option<&TenantContext>,
        identity: PortIdentity<'_>,
    ) -> Result<(
        CatalogTableSchema,
        proximadb_records::chunked::RecordChunkStream<'static>,
    )> {
        let (table_schema, table_id_name, access) = self
            .relational_read_prelude(table_name, tenant_context, identity)
            .await?;
        let Some(access) = access else {
            let empty: proximadb_records::chunked::RecordChunkStream<'static> =
                Box::pin(futures::stream::empty());
            return Ok((table_schema, empty));
        };
        let chunks = self.record_store.clone().scan_records_chunked(
            table_schema.clone(),
            TableRecordScanRequest {
                filter: None,
                table_id: table_id_name,
                limit: None,
                include_vector: true,
                include_props: true,
            },
            chunk_rows,
            tenant_context.cloned(),
        );
        let chunks = match access {
            LayerARowAccess::Unrestricted => chunks,
            LayerARowAccess::Restricted(keep) => {
                proximadb_records::chunked::filter_chunks(chunks, move |r| keep(r))
            }
        };
        Ok((table_schema, chunks))
    }

    /// The governed-read prelude every relational read of a catalog table runs
    /// before touching rows: the identity/storage tenant cross-check, table
    /// resolution, and the ABAC row filter (FA-c Phase 2).
    ///
    /// Returns the schema, the resolved table id, and the caller's row access —
    /// `None` when the subject is denied every row. Shared by
    /// [`Self::scan_table_relational`] and the Layer A snapshot, so the
    /// streaming provider cannot drift from the materialized scan on who may
    /// see what.
    async fn relational_read_prelude(
        &self,
        table_name: &str,
        tenant_context: Option<&TenantContext>,
        identity: PortIdentity<'_>,
    ) -> Result<(CatalogTableSchema, String, Option<LayerARowAccess>)> {
        if identity.subject.is_some() {
            let identity_tenant = identity.tenant_id.ok_or_else(|| {
                anyhow!("governed relational identity is missing its tenant string")
            })?;
            let storage_tenant = tenant_context.ok_or_else(|| {
                anyhow!("governed relational identity is missing its storage tenant context")
            })?;
            if identity_tenant != storage_tenant.tenant_id {
                return Err(anyhow!(
                    "relational identity/storage tenant mismatch: identity '{}' != partition '{}'",
                    identity_tenant,
                    storage_tenant.tenant_id
                ));
            }
            if let Some(storage_stable_id) = storage_tenant.tenant_stable_id
                && identity.tenant_stable_id != Some(storage_stable_id)
            {
                return Err(anyhow!(
                    "relational identity/storage stable-id mismatch for tenant '{}'",
                    identity_tenant
                ));
            }
        }
        let (table_schema, table_id_name) = self
            .resolve_select_table(table_name, tenant_context.map(|t| t.tenant_id.as_str()))
            .await?;
        Self::ensure_native_select_layout(&table_schema)?;
        #[cfg(feature = "abac-policy")]
        let access = match self.abac_row_filter(identity, &table_schema) {
            None | Some(crate::security::rls::AbacScanResult::Unrestricted) => {
                Some(LayerARowAccess::Unrestricted)
            }
            Some(crate::security::rls::AbacScanResult::Restricted(p)) => {
                Some(LayerARowAccess::Restricted(p))
            }
            Some(crate::security::rls::AbacScanResult::Denied(_)) => None,
        };
        #[cfg(not(feature = "abac-policy"))]
        let access = {
            let _ = identity;
            Some(LayerARowAccess::Unrestricted)
        };
        Ok((table_schema, table_id_name, access))
    }

    /// Scan a catalog table for the relational pipeline (PATH B), pushing the
    /// caller's row predicate + limit into the record-store scan and projecting
    /// matching records into `output_columns` order (or all columns when `None`).
    ///
    /// The predicate is `Expr`-agnostic: callers pass a closure over a FULL row
    /// (all columns in `schema.columns` order — matching how the relational
    /// `Expr` binds its column ordinals), so the relational reader can supply
    /// `|row| expr.eval(row) == true` without coupling DmlService to the algebra
    /// crate. `MemtableRecordStorage::scan_records_filtered` iterate-filters and
    /// early-stops at `limit`, so only matching rows are cloned/materialized.
    pub async fn scan_table_relational(
        &self,
        table_name: &str,
        output_columns: Option<&[String]>,
        full_row_predicate: Option<
            &(dyn Fn(&[ProximaValue]) -> Result<bool, ExprError> + Send + Sync),
        >,
        limit: Option<usize>,
        tenant_context: Option<&TenantContext>,
        identity: PortIdentity<'_>,
    ) -> Result<(CatalogTableSchema, Vec<Vec<ProximaValue>>)> {
        let (table_schema, table_id_name, access) = self
            .relational_read_prelude(table_name, tenant_context, identity)
            .await?;
        // Full column set — predicates are evaluated against a complete row.
        let full_selected = Self::every_column(&table_schema)?;
        // Output column set the caller wants emitted (defaults to all columns).
        let output_selected = match output_columns {
            Some(cols) => Self::resolve_select_projection(&table_schema, cols)?,
            None => full_selected.clone(),
        };

        // FA-c Phase 2: a denied (or fail-closed) subject sees zero rows.
        let abac_pred = match access {
            None => return Ok((table_schema, Vec::new())),
            Some(LayerARowAccess::Unrestricted) => None,
            Some(LayerARowAccess::Restricted(p)) => Some(p),
        };

        // Push the predicate INTO the store scan: project each record to a full
        // row and apply the caller's full-row predicate. The scan-predicate API is
        // `Fn(&ProximaRecord) -> bool` (no error channel), so a predicate eval error
        // is captured here and surfaced after the scan as a hard error — NEVER
        // coerced to `false` (which would silently drop rows). ADR-043 Invariant 1:
        // a predicate the engine cannot evaluate fails loudly so the OLAP route can
        // serve it, instead of returning a silently-wrong empty result.
        let pred_err: std::sync::Mutex<Option<ExprError>> = std::sync::Mutex::new(None);
        let record_pred = |record: &ProximaRecord| -> bool {
            match Self::project_one_record(record, &table_schema, &full_selected) {
                Ok(full_row) => match full_row_predicate {
                    Some(p) => match p(&full_row) {
                        Ok(keep) => keep,
                        Err(e) => {
                            let mut slot = pred_err.lock().unwrap_or_else(|p| p.into_inner());
                            if slot.is_none() {
                                *slot = Some(e);
                            }
                            false
                        }
                    },
                    None => true,
                },
                Err(_) => false,
            }
        };
        // FA-c Phase 2: AND-combine the ABAC row filter with the user predicate.
        let combined_pred = move |record: &ProximaRecord| -> bool {
            record_pred(record) && abac_pred.as_ref().is_none_or(|p| p(record))
        };
        let predicate: Option<&proximadb_records::RecordScanPredicate<'_>> = Some(&combined_pred);

        let records = self
            .record_store
            .scan_records_filtered(
                &table_schema,
                TableRecordScanRequest {
                    filter: None,
                    table_id: table_id_name.clone(),
                    limit,
                    include_vector: true,
                    include_props: true,
                },
                predicate,
                tenant_context,
                #[cfg(feature = "abac-policy")]
                &ReadContext::system(SystemReadReason::Statistics, "dml [CLIENT-PLACEHOLDER]"),
            )
            .await?;

        if let Some(e) = pred_err.lock().unwrap_or_else(|p| p.into_inner()).take() {
            // The typed error stays in the chain: its PostgreSQL class —
            // 22003 an overflow, 22012 a zero divisor — reaches the wire.
            return Err(anyhow::Error::new(e).context("predicate evaluation failed"));
        }

        let rows = Self::project_select_rows(&records, &table_schema, &output_selected)?;
        Ok((table_schema, rows))
    }

    /// Execute an exact vector search against a catalog table's authoritative
    /// `TableRecordStore` state.
    ///
    /// SQL tables with vector columns keep their rows in the relational primary
    /// store; the vector layout is a rebuildable projection. Searching the
    /// legacy vector WAL here would therefore read a different authority and can
    /// return a false empty result immediately after a successful SQL INSERT.
    /// `Ok(None)` means the identifier is not a catalog table, allowing the query
    /// router to try the native collection authority instead.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_table_vectors_exact(
        &self,
        table_name: &str,
        vector_column: &str,
        query_vector: &[f32],
        top_k: usize,
        filter: Option<Result<VectorRowFilter>>,
        metric: proximadb_distance_types::DistanceMetric,
        metadata_columns: Option<&[String]>,
        tenant_context: Option<&TenantContext>,
        identity: PortIdentity<'_>,
        controls: &ExecutionControls,
    ) -> Result<Option<Vec<proximadb_search_types::results::OptimizedSearchRecord>>> {
        let started = std::time::Instant::now();
        if top_k == 0 {
            return Err(anyhow!("vector-search top_k must be greater than zero"));
        }
        if query_vector.iter().any(|value| !value.is_finite()) {
            return Err(anyhow!("vector-search query components must be finite"));
        }
        let tenant = tenant_context.map(|context| context.tenant_id.as_str());
        let (catalog, table_id) = self
            .catalog_manager
            .resolve_table_scoped(table_name, tenant)
            .await?;
        if !catalog.table_exists(&table_id).await? {
            return Ok(None);
        }
        let schema = catalog.get_table(&table_id).await?;
        let vector_index = schema
            .columns
            .iter()
            .position(|column| column.name.eq_ignore_ascii_case(vector_column))
            .ok_or_else(|| {
                anyhow!(
                    "vector column '{}' does not exist on table '{}'",
                    vector_column,
                    table_name
                )
            })?;
        let vector_schema = &schema.columns[vector_index];
        if !matches!(vector_schema.data_type, ProximaType::DenseVector { .. }) {
            return Err(anyhow!(
                "ORDER BY vector operator requires a dense-vector column; '{}.{}' is {:?}",
                table_name,
                vector_column,
                vector_schema.data_type
            ));
        }
        if let Some(expected) = vector_schema
            .properties
            .get("dimension")
            .and_then(|value| value.parse::<usize>().ok())
            && expected != query_vector.len()
        {
            return Err(anyhow!(
                "query vector has dimension {}, but '{}.{}' requires {}",
                query_vector.len(),
                table_name,
                vector_column,
                expected
            ));
        }
        if let Some(columns) = metadata_columns {
            for column in columns {
                if !schema
                    .columns
                    .iter()
                    .any(|candidate| candidate.name.eq_ignore_ascii_case(column))
                {
                    return Err(anyhow!(
                        "column '{}' does not exist on table '{}'",
                        column,
                        table_name
                    ));
                }
            }
        }

        let filter_columns = schema.columns.clone();
        let filter = filter
            .transpose()?
            .map(|filter| {
                filter
                    .resolve(&|predicate| self.where_clause_to_predicate_tree(&predicate, &schema))
            })
            .transpose()?;
        let filter_predicate = |row: &[ProximaValue]| -> Result<bool, ExprError> {
            Ok(filter
                .as_ref()
                .is_none_or(|filter| filter.holds(&filter_columns, row)))
        };
        let (scan_schema, rows) = self
            .scan_table_relational(
                table_name,
                None,
                Some(&filter_predicate),
                None,
                tenant_context,
                identity,
            )
            .await?;
        let scanned_rows = rows.len();

        let id_columns = if scan_schema.primary_key.is_empty() {
            scan_schema
                .columns
                .iter()
                .find(|column| {
                    column.name.eq_ignore_ascii_case("id")
                        || column.name.eq_ignore_ascii_case("record_id")
                })
                .map(|column| vec![column.name.clone()])
                .ok_or_else(|| {
                    anyhow!(
                        "vector-search table '{}' has no record identifier",
                        table_name
                    )
                })?
        } else {
            scan_schema.primary_key.clone()
        };
        let id_indices = id_columns
            .iter()
            .map(|id_column| {
                scan_schema
                    .columns
                    .iter()
                    .position(|column| column.name.eq_ignore_ascii_case(id_column))
                    .ok_or_else(|| {
                        anyhow!(
                            "identifier column '{}' is absent from scan schema",
                            id_column
                        )
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        let kernel_metric = kernel_distance_metric(metric);
        let distance =
            proximadb_distance_kernel::engine::UnifiedDistanceCompute::new(kernel_metric);
        let mut results = proximadb_search_types::bounded_queue::BoundedPriorityQueue::new(top_k);
        for (row_index, row) in rows.into_iter().enumerate() {
            if row_index % 256 == 0 {
                controls.check_cancelled().map_err(|error| anyhow!(error))?;
            }
            let vector = match row.get(vector_index) {
                Some(ProximaValue::DenseVector(vector)) => vector,
                Some(ProximaValue::Null) | None => continue,
                Some(other) => {
                    return Err(anyhow!(
                        "vector column '{}.{}' produced non-vector value {:?}",
                        table_name,
                        vector_column,
                        other
                    ));
                }
            };
            if vector.len() != query_vector.len() {
                return Err(anyhow!(
                    "stored vector in '{}.{}' has dimension {}, expected {}",
                    table_name,
                    vector_column,
                    vector.len(),
                    query_vector.len()
                ));
            }
            if vector.iter().any(|value| !value.is_finite()) {
                return Err(anyhow!(
                    "stored vector in '{}.{}' contains a non-finite component",
                    table_name,
                    vector_column
                ));
            }
            let semantic = distance.calculate_distance(query_vector, vector, &kernel_metric);
            if !results.would_accept(semantic.normalized_score) {
                continue;
            }
            let id_values = id_indices
                .iter()
                .map(|index| {
                    row.get(*index).cloned().ok_or_else(|| {
                        anyhow!("identifier column is absent from vector-search row")
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let id = encode_primary_key_tuple(&id_values)?;
            let metadata = scan_schema
                .columns
                .iter()
                .zip(&row)
                .filter(|(column, _)| {
                    !matches!(
                        column.data_type,
                        ProximaType::DenseVector { .. }
                            | ProximaType::SparseVector { .. }
                            | ProximaType::BinaryVector { .. }
                    )
                })
                .filter(|(column, _)| {
                    metadata_columns.is_none_or(|requested| {
                        requested
                            .iter()
                            .any(|name| column.name.eq_ignore_ascii_case(name))
                    })
                })
                .map(|(column, value)| (column.name.clone(), value.clone()))
                .collect();
            results.try_insert(proximadb_search_types::results::OptimizedSearchRecord {
                id: id.clone(),
                vector_id: Some(id),
                score: semantic.normalized_score,
                similarity: Some(semantic.normalized_score),
                vector: None,
                semantic_similarity: Some(semantic),
                metadata,
                ..Default::default()
            });
        }
        controls.check_cancelled().map_err(|error| anyhow!(error))?;
        let results = results.into_sorted_vec();
        debug!(
            target: "proximadb::query_route",
            authority = "catalog_table",
            route = "exact_vector_scan",
            table = table_name,
            vector_column,
            scanned_rows,
            returned_rows = results.len(),
            elapsed_us = started.elapsed().as_micros() as u64,
            "completed catalog-table vector search"
        );
        Ok(Some(results))
    }

    /// Build a relational `ProximaRecord` from a full column-ordered value row:
    /// every non-NULL column lands in `props` keyed by name (the warehouse
    /// materializer's record shape). Shared by `MATERIALIZE` (cold base) and the
    /// ADR-025 OLAP read-merge (live appends) so both encode identically through
    /// `proxima_records_to_record_batch`.
    /// ADR-097 P3.1: `record` as the relational row native SQL serves — every
    /// catalog column materialized in `props` (the shape
    /// `proxima_records_to_record_batch` expects), built exactly as
    /// [`NativeTableSource::full_table_records`] builds it, so the streaming
    /// Layer A provider and the materialized path cannot disagree on a value.
    ///
    /// `None` when the row cannot be projected (an unparsable primary-key oid),
    /// which `scan_table_relational`'s predicate likewise treats as no match.
    /// `col_names` is `schema`'s column names, in order.
    ///
    /// [`NativeTableSource::full_table_records`]: crate::query::execution::native_table_provider::NativeTableSource::full_table_records
    #[cfg_attr(not(feature = "datafusion-integration"), allow(dead_code))]
    pub(crate) fn relational_record_for(
        record: &ProximaRecord,
        schema: &CatalogTableSchema,
        col_names: &[String],
    ) -> Option<ProximaRecord> {
        let row = Self::project_one_record(record, schema, &schema.columns).ok()?;
        Some(Self::value_row_to_relational_record(
            &record.oid,
            col_names,
            row,
        ))
    }

    pub(crate) fn value_row_to_relational_record(
        oid: &str,
        col_names: &[String],
        row: Vec<ProximaValue>,
    ) -> ProximaRecord {
        let mut rec = ProximaRecord {
            oid: oid.to_string(),
            ..Default::default()
        };
        for (name, value) in col_names.iter().zip(row) {
            if !matches!(value, ProximaValue::Null) {
                rec.props
                    .insert(name.clone(), ProximaTreeNode::Value(value));
            }
        }
        rec
    }

    /// Materialize a relational table's current rows as a Parquet snapshot on object
    /// storage and flip its catalog storage layout to `Parquet` /
    /// `ProjectionPublication`, so the OLAP router's `catalog_table_is_parquet_backed`
    /// check passes and SELECTs over the table route to DataFusion.
    ///
    /// This is the explicit-publish half of the dual-path design (course-correction
    /// §6 P3): OLTP rows stay authoritative in RecordStorage; this publishes a
    /// read-optimized Parquet projection of the current snapshot. It is triggered
    /// explicitly (e.g. `ALTER TABLE … MATERIALIZE`), not on every write.
    ///
    /// `bridge` is the object store to write into; `warehouse_root_url` is the URL the
    /// OLAP reader reopens that same physical store from, so the published
    /// `location = {warehouse_root_url}/{tenant-isolated prefix}/data` resolves back to
    /// the data files the snapshot's Iceberg manifest names. Returns the published
    /// `location`.
    ///
    /// P2.4: a full rewrite in bounded memory. The rows stream from an ordered,
    /// chunked scan; the cluster-key sort spills past its memory budget; the output
    /// is multi-part (`{generation}-{nnnnn}.parquet`, sized by
    /// `ParquetWritePolicy::target_file_*`); the Iceberg snapshot names exactly
    /// those parts and is committed BEFORE the catalog layout flips, so no reader
    /// is ever pointed at a generation without a manifest. Files of generations
    /// older than the previous version are then deleted.
    pub async fn materialize_table_to_parquet(
        &self,
        bridge: &dyn ObjectStoreBridge,
        warehouse_root_url: &str,
        table_name: &str,
        tenant_context: Option<&TenantContext>,
    ) -> Result<String> {
        self.materialize_table_to_parquet_fenced(
            bridge,
            warehouse_root_url,
            table_name,
            tenant_context,
            &crate::services::ddl::NoPublishFence,
        )
        .await
    }

    /// [`Self::materialize_table_to_parquet`] with a fenced advance (P2.4):
    ///
    /// * one publication per table at a time in this process (a per-table
    ///   publish lock held from before the snapshot LSN is captured to after the
    ///   catalog flip);
    /// * the Iceberg parent version is read before the scan, so a publication
    ///   that another process committed meanwhile makes this commit's
    ///   create-only CAS lose (an error, never a silent overwrite);
    /// * `fence` is re-checked immediately before that commit;
    /// * the catalog flip is forward-only: it never replaces a layout that
    ///   already records a newer Iceberg metadata version.
    pub async fn materialize_table_to_parquet_fenced(
        &self,
        bridge: &dyn ObjectStoreBridge,
        warehouse_root_url: &str,
        table_name: &str,
        tenant_context: Option<&TenantContext>,
        fence: &dyn crate::services::ddl::PublishFence,
    ) -> Result<String> {
        // ADR-100 D3 (PR-2 review F4): the publication is the TABLE's work, so
        // it runs under the table's owner — the namespace's tenant, else the
        // tenant the publication is resolved for — whichever tenant issued the
        // statement (an administrator materializing another tenant's table used
        // to bill that tenant's writes to the administrator, and its metadata GC
        // read the ambient request tenant). Detached from any request it used to
        // run unscoped. A table nobody owns stays `ownerless_collection`.
        let scope_tenant = tenant_context.map(|tc| tc.tenant_id.as_str());
        let owner = self.materialize_owner(table_name, scope_tenant).await?;
        crate::observability::io_trace::with_collection_scope(
            owner.as_deref(),
            "bg:materialize",
            self.materialize_table_scoped(
                bridge,
                warehouse_root_url,
                table_name,
                tenant_context,
                fence,
            ),
        )
        .await
    }

    /// ADR-100 D3: the owner of a table's publication (see
    /// [`Self::materialize_table_to_parquet_fenced`]): the namespace's tenant
    /// when the catalog records one, else the tenant scope the publication is
    /// resolved for.
    async fn materialize_owner(
        &self,
        table_name: &str,
        scope_tenant: Option<&str>,
    ) -> Result<Option<String>> {
        let (catalog, table_id) = self
            .catalog_manager
            .resolve_table_scoped(table_name, scope_tenant)
            .await?;
        Ok(catalog
            .get_namespace(&table_id.namespace)
            .await
            .ok()
            .and_then(|namespace| namespace.tenant_id)
            .or_else(|| scope_tenant.map(str::to_string)))
    }

    async fn materialize_table_scoped(
        &self,
        bridge: &dyn ObjectStoreBridge,
        warehouse_root_url: &str,
        table_name: &str,
        tenant_context: Option<&TenantContext>,
        fence: &dyn crate::services::ddl::PublishFence,
    ) -> Result<String> {
        use futures::{SinkExt, StreamExt};

        // Serialized per RESOLVED table with every other publisher (the live
        // delete publisher, the bulk-append lane): see `publish_lock`.
        let (_, publishing_id) = self
            .catalog_manager
            .resolve_table_scoped(table_name, tenant_context.map(|t| t.tenant_id.as_str()))
            .await?;
        let _publishing = materialize_stream::publish_lock(&publishing_id).await;

        // ADR-025: capture the snapshot LSN BEFORE scanning, so any write landing
        // during/after the scan has a strictly greater LSN and is caught by the OLAP
        // read-merge delta (`read_changes_since(.., snapshot_lsn)`). The capture also
        // pins the WAL above that LSN until the catalog records it below (TD-SEAM-12):
        // until then nothing else stops truncation from removing that delta.
        let snapshot = self.record_store.capture_snapshot_lsn(table_name).await?;
        let snapshot_lsn = snapshot.lsn;

        // 1. The table's current rows as an ordered, bounded chunk stream (P2.4):
        //    nothing below holds more than a chunk of records at once.
        let (schema, chunks) = self
            .scan_table_records_chunked(
                table_name,
                materialize_stream::scan_chunk_rows(),
                tenant_context,
                PortIdentity::anonymous(),
            )
            .await?;

        // 2. TD-OLAP-6: cluster the snapshot by the table's cluster key before
        //    publication, so Parquet row groups carry tight min/max bounds and
        //    zone-map / runtime-filter pruning can actually skip (the snapshot
        //    scan otherwise discards row order — every row group spans the whole
        //    domain, measured 0% skip in TPC_PERF_GATE_EVIDENCE_V2_2026_07_04).
        //    Key resolution: explicit `cluster_key` table property, else the
        //    first DATE/TIMESTAMP column (the dominant analytical access shape).
        //    Ordering is reader-neutral (mixed-read-safe); NULL keys sort last.
        let cluster_col = resolve_cluster_key(&schema);

        // 3. Tenant-isolated object prefix (DrPathBuilder mandate: data/{tenant}/{ns}/{table}).
        //    NOTE (tracked tech-debt): this path does NOT yet route through
        //    `DrPathBuilder::build`. The native catalog leaves `namespace_id`/`tenant_id`
        //    unset (pending the P0.5 backfill), so the builder would fail-closed here, and
        //    the DDL `TableMaterializer` trait does not yet thread a `TenantContext`
        //    (production callers pass `None` -> `DEFAULT_TENANT_PLACEHOLDER`). Until that
        //    multi-layer fix lands, isolation on this path is best-effort. We still apply
        //    DrPathBuilder's canonical per-segment validation so a crafted tenant /
        //    namespace / table id cannot inject `..` or path separators into the prefix.
        let scope_tenant = tenant_context.map(|tc| tc.tenant_id.as_str());
        let tenant_id = scope_tenant.unwrap_or(DEFAULT_TENANT_PLACEHOLDER);
        // Resolve the table under the SAME tenant scope the snapshot scan used: a
        // tenant-scoped table lives under a tenant-prefixed namespace, so the
        // unscoped resolve would look in `default` and miss it.
        let (catalog, table_id) = self
            .catalog_manager
            .resolve_table_scoped(table_name, scope_tenant)
            .await?;
        // Best-effort namespace metadata (looked up by the FULL scoped namespace):
        // supplies the rename-stable `namespace_id` (DrPath layout) and the owning
        // `tenant_id` (cross-tenant assertion). A miss (embedded / single-tenant with
        // no catalog namespace) uses the well-known `ns_default`.
        let ns_meta = catalog.get_namespace(&table_id.namespace).await.ok();
        let prefix = resolve_materialize_prefix(
            tenant_id,
            ns_meta
                .as_ref()
                .and_then(|n| n.namespace_id.as_deref())
                .unwrap_or(DrPathBuilder::DEFAULT_NAMESPACE_ID),
            ns_meta.as_ref().and_then(|n| n.tenant_id.as_deref()),
            ns_meta
                .as_ref()
                .map(|n| n.storage_pool_class)
                .unwrap_or_default(),
            &schema.name,
            schema.object_id,
        )?;

        // 4. Stream the rows into generation-named parts under `{prefix}/data/`, in
        //    the CATALOG-AUTHORITATIVE schema (not record inference) so the files'
        //    columns/types/nullability match the catalog exactly — including
        //    all-null columns inference would drop. Each chunk is projected to the
        //    full column set (a row that cannot be projected is skipped, as the
        //    relational scan does), folded into the NDV sketches, encoded, and
        //    handed to the sort/writer side over a bounded channel.
        //    The Iceberg parent is fixed BEFORE the rows are read, and the parts are
        //    named for the version this publication commits as (see
        //    `generation_stem`): if another publisher commits meanwhile, the commit
        //    below loses its create-only CAS rather than racing GC.
        let metadata_prefix = format!("{prefix}/metadata");
        let parent = bridge.latest_metadata_version(&metadata_prefix).await?;
        // Native state is not synchronized with externally published DVs: a
        // rewrite whose native read predates the DVs would resurrect hidden
        // rows. The ONE safe relaxation (the visibility fence contract's
        // guarantee 1): the rewrite may proceed when the DV parent IS the
        // publication that recorded the layout's (metadata version, snapshot
        // LSN) pair — the live delete publisher's own output — and the
        // captured LSN is at or above the recorded one: every DV'd oid's
        // tombstone is visible in the native read, so the rewritten parts
        // cannot contain it. Any other DV parent (vectors published
        // externally, or a publication whose layout flip did not land)
        // leaves the recorded pair stale, and the refusal stands.
        if let Some(version) = parent
            && let parent_snapshot = bridge
                .read_iceberg_snapshot_files(&metadata_prefix, version)
                .await?
            && !parent_snapshot.deletion_vectors.is_empty()
        {
            let recorded = catalog
                .get_table(&table_id)
                .await
                .ok()
                .and_then(|t| materialize_stream::recorded_publication(&t.storage_layouts));
            let synchronized = recorded.is_some_and(|(recorded_version, recorded_lsn)| {
                recorded_version == version && snapshot_lsn >= recorded_lsn
            });
            // Gate 5 (crash-gap recovery — the contract's "recovery is the
            // LAYOUT FLIP, not a re-publication"): a publication whose CAS
            // landed but whose flip was lost leaves the recorded pair one
            // version behind and every later publication refusing forever.
            // The adoption invariant (round-1 review, finding 4 — the
            // stem is a MINTER proof, not a publication-identity proof): a
            // `dv-live-*` Puffin is minted ONLY by this publisher's
            // `write_deletion_vectors` call, and every vector it holds was
            // published under the contract's phase ordering — phase 2 (the
            // WAL tombstones) durable BEFORE the CAS that named it. A
            // snapshot REFERENCE to such a Puffin can be acquired later
            // (MATERIALIZE's append path re-carries DV manifests by
            // reference; an external conformant engine could too), but the
            // referenced vectors' deaths are WAL-durable regardless — so a
            // rewrite captured now scans them dead in native state and
            // adoption cannot resurrect. An external parent carrying ONLY
            // its own (non-dv-live) vectors keeps the refusal. The
            // incremental MATERIALIZE's `dv-mat-*` vectors qualify by the
            // superseded-version argument instead (see `is_self_minted_dv`):
            // native state holds every hidden row's newer version.
            // Round-3 review (MAJOR-1): the predicate is ALL, not ANY — a
            // MIXED parent (our dv-live vector re-referenced beside a
            // foreign engine's own positional deletes) must keep the
            // refusal: the foreign deletes have no WAL tombstones, so the
            // adoption rewrite would resurrect them. Every legitimate
            // adoption case carries ONLY dv-live vectors (this publisher's
            // own snapshots mint exactly one unioned Puffin; the gate-3
            // competitor and DV-manifest re-carries reference dv-live
            // entries only).
            let ours_orphaned = parent_snapshot
                .deletion_vectors
                .iter()
                .all(|dv| materialize_stream::is_self_minted_dv(&dv.puffin_file));
            // The version-matched case (recorded == parent, captured LSN
            // below the recorded one — the same store-global inflight floor
            // can lower THIS capture) is adoption-safe by the identical
            // argument: the parent is ours, its tombstones are durable.
            let ours_recorded =
                recorded.is_some_and(|(recorded_version, _)| recorded_version == version);
            if !synchronized {
                if !(ours_orphaned || ours_recorded) {
                    anyhow::bail!(
                        "MATERIALIZE {table_name}: published snapshot has deletion vectors \
                         and the native state is not synchronized with them (the DV parent \
                         is not the recorded publication, or the captured LSN {snapshot_lsn} \
                         predates its snapshot_lsn); native-state synchronization is \
                         required before republication"
                    );
                }
                info!(
                    table = %table_name,
                    parent_version = version,
                    "MATERIALIZE: adopting the orphaned live-delete publication (its layout \
                     flip was lost; its tombstones are durable by the fence's phase \
                     ordering)"
                );
            }
        }
        let successor = parent.map_or(0, |p| p.saturating_add(1));
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0);
        let stem = materialize_stream::generation_stem(successor);

        // P2.4 slice 2: an insert-only republication appends its new rows as
        // extra parts and carries the published files into the next snapshot,
        // instead of rewriting the table (see `materialize_append`).
        let mut carried: Vec<object_store::path::Path> = Vec::new();
        let mut appended_rows: Option<Vec<ProximaRecord>> = None;
        // Incremental update/delete (`AppendPlan::Delta`): the successor's
        // deletion vectors, planned before any part is written.
        let mut dv_plan: Option<materialize_dv_plan::DvPlan> = None;
        if let (Some(previous), Some(max_rows)) =
            (parent, materialize_append::configured_append_max_rows())
        {
            let location = Self::published_location(warehouse_root_url, &prefix);
            match self
                .plan_append(
                    bridge,
                    &catalog,
                    &table_id,
                    &schema,
                    &location,
                    &metadata_prefix,
                    previous,
                    snapshot_lsn,
                    scope_tenant,
                    max_rows,
                    &materialize_stream::with_oid_field(
                        proxima_records_to_record_batch(&[], &schema)?.schema(),
                    ),
                )
                .await
            {
                Ok((materialize_append::AppendPlan::Append(oids), files)) => {
                    use crate::query::execution::olap_delta_merge::OlapDeltaSource;
                    match <Self as OlapDeltaSource>::current_records(
                        self,
                        table_name,
                        &oids,
                        scope_tenant,
                    )
                    .await
                    {
                        // Every new row was deleted again: nothing to publish,
                        // and the published files are exact as of now.
                        Ok((_, rows)) if rows.is_empty() => {
                            self.advance_snapshot_lsn(
                                &catalog,
                                &table_id,
                                previous,
                                snapshot_lsn,
                                &location,
                                fence,
                            )
                            .await?;
                            count_materialize_plan("unchanged");
                            return Ok(location);
                        }
                        Ok((_, rows)) => {
                            carried = files;
                            appended_rows = Some(rows);
                        }
                        Err(e) => warn!(
                            table = %table_name,
                            "MATERIALIZE: reading the appended rows failed, rewriting: {e:#}"
                        ),
                    }
                }
                Ok((
                    materialize_append::AppendPlan::Delta {
                        oids,
                        suspect_files,
                        file_rows,
                    },
                    files,
                )) => {
                    match self
                        .plan_incremental_delta(
                            bridge,
                            table_name,
                            &metadata_prefix,
                            previous,
                            &files,
                            &oids,
                            &suspect_files,
                            &file_rows,
                            scope_tenant,
                        )
                        .await
                    {
                        // Nothing to publish: no live after-image and no
                        // published position to hide (the probe's candidates
                        // were Bloom false positives, or every change was an
                        // insert-then-delete) — the files are exact as of now.
                        Ok(Some((rows, plan))) if rows.is_empty() && plan.rewrite.is_empty() => {
                            self.advance_snapshot_lsn(
                                &catalog,
                                &table_id,
                                previous,
                                snapshot_lsn,
                                &location,
                                fence,
                            )
                            .await?;
                            count_materialize_plan("unchanged");
                            return Ok(location);
                        }
                        Ok(Some((rows, plan))) => {
                            carried = files;
                            appended_rows = Some(rows);
                            dv_plan = Some(plan);
                        }
                        Ok(None) => {
                            info!(
                                table = %table_name,
                                "MATERIALIZE: full rewrite (deleted rows over the compaction bound)"
                            );
                        }
                        Err(e) => warn!(
                            table = %table_name,
                            "MATERIALIZE: incremental delta planning failed, rewriting: {e:#}"
                        ),
                    }
                }
                Ok((materialize_append::AppendPlan::Unchanged, _)) => {
                    // Nothing changed since the published snapshot: its files are
                    // exact as of now, so only its LSN moves up (which also lets
                    // WAL truncation pass the old one).
                    self.advance_snapshot_lsn(
                        &catalog,
                        &table_id,
                        previous,
                        snapshot_lsn,
                        &location,
                        fence,
                    )
                    .await?;
                    count_materialize_plan("unchanged");
                    return Ok(location);
                }
                Ok((materialize_append::AppendPlan::Rewrite(reason), _)) => {
                    info!(table = %table_name, "MATERIALIZE: full rewrite ({reason})");
                }
                Err(e) => {
                    warn!(table = %table_name, "MATERIALIZE: append plan failed, rewriting: {e:#}");
                }
            }
        }
        let delta_without_rows =
            dv_plan.is_some() && appended_rows.as_ref().is_some_and(|rows| rows.is_empty());
        let data_dir = format!("{prefix}/data");
        let full_columns = Self::resolve_select_projection(&schema, &[])?;
        let col_names: Vec<String> = full_columns.iter().map(|c| c.name.clone()).collect();
        let table_arrow_schema = proxima_records_to_record_batch(&[], &schema)?.schema();
        let arrow_schema = materialize_stream::with_oid_field(table_arrow_schema);
        // The cluster sort is declared as Parquet `sorting_columns`, and the
        // warehouse write policy adds the page index + spec SBBF Bloom filters.
        let sort_columns: Vec<String> = cluster_col.iter().cloned().collect();
        let mut writer = MultipartParquetWriter::new(
            bridge,
            data_dir.as_str(),
            stem.as_str(),
            arrow_schema.clone(),
            ParquetWritePolicy::from_env(),
            ParquetLayoutHints {
                sort_columns: sort_columns.clone(),
            },
        );
        let mut ndv = NdvAccumulator::new(
            table_name,
            tenant_context.map(|t| t.tenant_id.as_str()),
            &schema,
        );
        let (tx, rx) = futures::channel::mpsc::channel::<Result<arrow_array::RecordBatch>>(2);
        let appending = appended_rows.is_some();
        let produce = async {
            let mut tx = tx;
            // An append writes only the new rows, already projected; NDV
            // sketches over them alone would understate the table, so the
            // previous publication's stay (see below).
            if let Some(rows) = appended_rows {
                for records in rows.chunks(materialize_stream::scan_chunk_rows().max(1)) {
                    let batch = materialize_stream::with_oid_column(
                        proxima_records_to_record_batch(records, &schema)?,
                        records.iter().map(|r| r.oid.as_str()),
                        arrow_schema.clone(),
                    )?;
                    if tx.send(Ok(batch)).await.is_err() {
                        break;
                    }
                }
                return anyhow::Ok(());
            }
            let mut chunks = chunks;
            while let Some(chunk) = chunks.next().await {
                let records: Vec<ProximaRecord> = chunk?
                    .iter()
                    .filter_map(|record| {
                        Self::project_one_record(record, &schema, &full_columns)
                            .ok()
                            .map(|row| {
                                Self::value_row_to_relational_record(&record.oid, &col_names, row)
                            })
                    })
                    .collect();
                if records.is_empty() {
                    continue;
                }
                ndv.observe(&records);
                let batch = materialize_stream::with_oid_column(
                    proxima_records_to_record_batch(&records, &schema)?,
                    records.iter().map(|r| r.oid.as_str()),
                    arrow_schema.clone(),
                )?;
                if tx.send(Ok(batch)).await.is_err() {
                    break; // the writer side failed; its error is reported
                }
            }
            anyhow::Ok(())
        };
        let consume = async {
            let mut batches = match &cluster_col {
                Some(column) => {
                    materialize_stream::sort_batches(rx.boxed(), arrow_schema.clone(), column)?
                }
                None => rx.boxed(),
            };
            while let Some(batch) = batches.next().await {
                writer.write(&batch?).await?;
            }
            anyhow::Ok(())
        };
        if let Err(e) = futures::try_join!(produce, consume) {
            let _ = writer.abort().await;
            return Err(e);
        }
        let mut parts = writer.finish().await?;
        // A delete-only delta wrote no after-image: `finish` still emits one
        // empty part, which would only cost a file toward the compaction cap.
        if delta_without_rows {
            let empty: Vec<object_store::path::Path> =
                parts.iter().map(|p| p.path.clone()).collect();
            Self::delete_parts(bridge, &empty).await;
            parts.clear();
        }
        let part_keys: Vec<object_store::path::Path> =
            parts.iter().map(|p| p.path.clone()).collect();
        // The snapshot names the carried (already published) files too. Only
        // `part_keys` are this publication's own: a failure deletes only those.
        let snapshot_keys: Vec<object_store::path::Path> =
            carried.iter().chain(part_keys.iter()).cloned().collect();

        // 5. Commit the spec-shaped Iceberg snapshot (Avro manifest + manifest list +
        //    TableMetadata under `{prefix}/metadata`) naming exactly these parts,
        //    BEFORE the catalog flip. ProximaDB's own readers select files from this
        //    manifest (they no longer list `data/`), and so do external Iceberg
        //    engines, so a failure here fails the MATERIALIZE: the parts are
        //    removed and the previous publication stays current.
        let iceberg_fields = proximadb_storage_common::object_store_bridge::iceberg_snapshot_fields(
            &schema.to_arrow_schema(),
        );
        let table_uuid =
            proximadb_storage_common::object_store_bridge::deterministic_table_uuid(&prefix);
        // The Iceberg table `location` is the table ROOT (`data/` and `metadata/` are
        // its children), unlike the catalog layout location below, which is the
        // directory of the data files.
        let table_root = format!("{}/{prefix}", warehouse_root_url.trim_end_matches('/'));
        // Incremental delta: write the touched files' complete vectors into one
        // new Puffin (create-only), named by this publication's generation.
        let mut dv_written: Vec<
            proximadb_storage_common::object_store_bridge::IcebergSnapshotDeletion,
        > = Vec::new();
        let dv_puffin: Option<object_store::path::Path> = match &dv_plan {
            Some(plan) if !plan.rewrite.is_empty() => {
                let key =
                    object_store::path::Path::from(format!("{data_dir}/dv-mat-{stem}.puffin"));
                match bridge
                    .write_deletion_vector_positions(&key, &plan.rewrite)
                    .await
                {
                    Ok(written) => {
                        dv_written = written;
                        Some(key)
                    }
                    Err(e) => {
                        Self::delete_parts(bridge, &part_keys).await;
                        return Err(anyhow!(
                            "MATERIALIZE {table_name}: writing the deletion vectors: {e}"
                        ));
                    }
                }
            }
            _ => None,
        };
        // This publication's own objects: a failure deletes only these.
        let own_keys: Vec<object_store::path::Path> =
            part_keys.iter().cloned().chain(dv_puffin.clone()).collect();
        // Fenced advance: the authority to publish is re-checked right before the
        // commit, which is the point after which the new snapshot is visible.
        if let Err(e) = fence.check().await {
            Self::delete_parts(bridge, &own_keys).await;
            return Err(e.context(format!(
                "MATERIALIZE {table_name}: publish fence refused the commit"
            )));
        }
        // P2.4 slice 3b: an APPEND (carried non-empty) must carry the parent
        // snapshot's deletion vectors into the new one — a snapshot that names
        // the carried files without their vectors resurrects every deleted row.
        // A full rewrite from a DV parent proceeds only when the entry guard
        // finds it synchronized (or adopts our own orphan); it never carries.
        let carried_deletes: Vec<
            proximadb_storage_common::object_store_bridge::IcebergSnapshotDeletion,
        > = if let Some(plan) = &dv_plan {
            // Untouched parent vectors by reference, plus the new Puffin's.
            plan.carry.iter().cloned().chain(dv_written).collect()
        } else if carried.is_empty() {
            Vec::new()
        } else {
            match parent {
                Some(previous) => {
                    bridge
                        .read_iceberg_snapshot_files(&metadata_prefix, previous)
                        .await
                        .map_err(|e| {
                            anyhow!("MATERIALIZE {table_name}: reading carried deletes: {e}")
                        })?
                        .deletion_vectors
                }
                None => Vec::new(),
            }
        };
        // Round-5 triage (finding 5): the snapshot id must advance past the
        // parent's CURRENT SNAPSHOT id, not just the clock — a live-delete
        // publication in the same millisecond would otherwise fail the
        // engine's advancement check once (client-retryable, but avoidable).
        // Unparseable parent metadata reads as 0 and the engine's own
        // advancement check remains the backstop.
        let parent_snap_id = match parent {
            Some(version) => bridge
                .read_table_metadata(&metadata_prefix, version)
                .await
                .ok()
                .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
                .and_then(|meta| proximadb_iceberg_engine::current_snapshot_id_of(&meta))
                .unwrap_or_else(|| {
                    tracing::debug!(
                        "MATERIALIZE: the parent snapshot id was unreadable; minting from \
                         the clock (the engine's advancement check backstops)"
                    );
                    0
                }),
            None => 0,
        };
        let snapshot_id = now_ms.max(parent_snap_id.saturating_add(1));
        let committed = if carried_deletes.is_empty() {
            bridge
                .publish_iceberg_files(
                    &snapshot_keys,
                    parent,
                    &metadata_prefix,
                    &table_uuid,
                    &table_root,
                    &iceberg_fields,
                    snapshot_id,
                    now_ms, // timestamp ms
                    proximadb_storage_common::object_store_bridge::iceberg_publishes_v3(
                        &iceberg_fields,
                        parent.is_none(),
                    ),
                )
                .await
        } else {
            bridge
                .publish_iceberg_files_deleting(
                    &snapshot_keys,
                    &carried_deletes,
                    parent,
                    &metadata_prefix,
                    &table_uuid,
                    &table_root,
                    &iceberg_fields,
                    snapshot_id,
                    now_ms,
                )
                .await
        };
        let version = match committed {
            Ok(version) => version,
            Err(e) => {
                if let Some(counter) = ICEBERG_PUBLISH_FAILURES.as_ref() {
                    counter.inc();
                }
                // The error may have come after the commit landed: only parts that
                // no version names are deleted.
                match materialize_stream::check_commit(
                    bridge,
                    &metadata_prefix,
                    successor,
                    &part_keys,
                    dv_puffin.as_ref(),
                )
                .await
                {
                    materialize_stream::CommitCheck::Landed(version) => {
                        warn!(
                            table = %table_name,
                            version,
                            "MATERIALIZE: the Iceberg commit reported an error but landed: {e}"
                        );
                        version
                    }
                    check => {
                        if check == materialize_stream::CommitCheck::NotLanded {
                            Self::delete_parts(bridge, &own_keys).await;
                        }
                        return Err(anyhow!(
                            "MATERIALIZE {table_name}: Iceberg snapshot commit failed; the \
                             previous publication stays current: {e}"
                        ));
                    }
                }
            }
        };

        // A Delta plan whose candidates were all Bloom false positives wrote no
        // vector: it was an append carrying the parent's vectors.
        count_materialize_plan(if dv_puffin.is_some() {
            "incremental_dv"
        } else if appending {
            "append"
        } else {
            "rewrite"
        });

        // 6. Flip the catalog layout to a published Parquet projection at the location.
        // ADR-059 first-principles: the `location` is the directory where the
        // data files are IMMEDIATE children (Hive/Unity/Polaris model) — NOT the
        // table base dir with a `data/` subpath.
        let location = Self::published_location(warehouse_root_url, &prefix);
        let layout = CatalogStorageLayout {
            name: "parquet-snapshot".to_string(),
            authority: proximadb_catalog::CatalogAuthorityMode::ProjectionPublication,
            physical_format: proximadb_catalog::CatalogPhysicalFormat::Parquet,
            location: Some(location.clone()),
            // ADR-025: record the snapshot LSN so the OLAP read-merge can reconcile
            // this cold base against post-snapshot writes (`read_changes_since`).
            properties: std::collections::HashMap::from([
                ("snapshot_lsn".to_string(), snapshot_lsn.to_string()),
                // Forward-only flips compare this (see `layout_is_newer`).
                (
                    materialize_stream::METADATA_VERSION_PROPERTY.to_string(),
                    version.to_string(),
                ),
            ]),
            ..Default::default()
        };
        // TD-USUB-4: additive publication. Read the table's current layouts and upsert
        // this one by name, instead of replacing the list. Passing `vec![layout]` here
        // dropped every other representation the table had, which is what made
        // cost-based routing across representations inexpressible (ADR-094 Decision 2).
        //
        // Read fresh from the catalog rather than reusing the pre-write `schema`, so a
        // layout added between the snapshot scan and here is not lost.
        //
        // Forward-only (P2.4): a publication whose commit was overtaken — another
        // publisher committed a later metadata version and already flipped the
        // catalog to it — must not move the layout (and its `snapshot_lsn`) back.
        //
        // TD-SPINE-3 (deferred LOW): a failed read is NOT "no existing layouts" —
        // that would defeat the forward-only check for a stale below-tip commit,
        // and writing this layout alone would drop other representations'. The
        // read is retried (3 attempts, short exponential backoff) so a transient
        // error does not cost the flip. If every attempt fails, the flip, the NDV
        // publish and this run's GC are skipped and MATERIALIZE returns an error
        // naming the committed version — the same state (and the same Err) a
        // failed layout write leaves, like a crash between commit and flip: readers open the
        // Iceberg tip V (they LIST the latest metadata) while the layout records
        // V-1 and its snapshot_lsn. Without deletion vectors the OLAP merge stays
        // exact; a table whose base carries deletion vectors fails closed — merged
        // OLAP reads refuse ("nonempty WAL delta cannot be ordered against a
        // deletion-vector snapshot") — until a later MATERIALIZE flips. That
        // MATERIALIZE is a full rewrite (the layout is not the latest snapshot).
        let flip_read = proximadb_resilience::RetryPolicy::exponential_backoff(
            2,
            std::time::Duration::from_millis(50),
        );
        let mut flip_read_failure = None;
        let existing_layouts = match flip_read.execute(|| catalog.get_table(&table_id)).await {
            Ok(schema) => Some(schema.storage_layouts),
            Err(proximadb_resilience::RetryError::RetriesExhausted {
                attempts,
                last_error,
            }) => {
                warn!(
                    table = %table_name,
                    version,
                    attempts,
                    "MATERIALIZE: catalog read before the flip failed: {last_error:#}"
                );
                flip_read_failure = Some((attempts, last_error));
                None
            }
        };
        let overtaken = match materialize_stream::plan_catalog_flip(existing_layouts, layout) {
            materialize_stream::CatalogFlip::Flip(layouts) => {
                catalog.set_storage_layouts(&table_id, layouts).await?;
                false
            }
            materialize_stream::CatalogFlip::Overtaken => {
                info!(
                    table = %table_name,
                    version,
                    "MATERIALIZE: a newer publication already flipped the catalog; keeping it"
                );
                true
            }
            materialize_stream::CatalogFlip::LayoutsUnreadable => {
                // Reported as an error, like a failed layout write: the
                // publication is committed but not yet the table's layout.
                let (attempts, cause) = match flip_read_failure {
                    Some((attempts, cause)) => (attempts, cause),
                    None => (0, anyhow!("the catalog read returned no layouts")),
                };
                return Err(cause.context(format!(
                    "MATERIALIZE {table_name}: committed Iceberg metadata v{version}, but the \
                     catalog could not be read to flip the table's layout after {attempts} \
                     attempts; the layout still records the previous publication. The table \
                     stays readable, but if it carries deletion vectors its merged OLAP reads \
                     are refused until the layout is flipped: re-run MATERIALIZE once the \
                     catalog is reachable (it reconciles with a full rewrite; no data is lost)"
                )));
            }
        };
        // The catalog now records `snapshot_lsn`; published snapshots hold the WAL
        // truncation floor from here on.
        drop(snapshot);

        // 6b. TD-OLAP-2 (A2): publish per-column NDV sketches (HLL), folded chunk by
        //     chunk during the scan, to the ADR-037 resident statistics registry,
        //     keyed by table name. The DF reader's `statistics()` overlays
        //     `distinct_count` from this registry, so `EnforceDistribution` can
        //     pick a partitioned (multi-core) join build. Only after the commit +
        //     catalog flip, so stats describe data that actually landed — and not
        //     when the flip was overtaken, so they never replace the newer
        //     publication's.
        if !overtaken && !appending {
            ndv.publish();
        }

        // 7. Garbage-collect generations older than the retained window
        //    (PROXIMADB_MATERIALIZE_GC_RETAINED_GENERATIONS, default 3
        //    generations INCLUDING this one). Best
        //    effort: a leftover file is unreferenced (readers select from the
        //    manifest), so a failure here only costs storage until the next run.
        //    Puffins are kept by the same rule as data files: anything the
        //    committed or the previous snapshot's vectors name survives. Every
        //    vector is carried only from the parent, so a Puffin the committed
        //    snapshot names by reference is also in `keep_older`; keeping
        //    the committed set too is defence in depth, not the only guard.
        let keep_current: std::collections::HashSet<String> = snapshot_keys
            .iter()
            .chain(carried_deletes.iter().map(|v| &v.puffin_file))
            .map(|p| p.to_string())
            .collect();
        // F8: keep files for N generations (default 3, floor 2), not just V
        // and V−1 — a reader pinned two quick MATERIALIZEs back was losing
        // files mid-scan. Walk the metadata versions downward from the parent;
        // if any retained version cannot be read, skip GC this round. A read
        // failure cannot prove its files are unreferenced, even if its metadata
        // may have been pruned externally.
        let retained = materialize_append::gc_retained_generations();
        let mut keep_older: std::collections::HashSet<String> = Default::default();
        if let Some(previous) = parent {
            // `retained` counts TOTAL generations including the committed V;
            // retained_versions enumerates the OLDER ones, newest-first, and
            // includes version 0 (the first commit) — pinned by its own test.
            for v in materialize_append::retained_versions(previous, retained) {
                match bridge
                    .read_iceberg_snapshot_files(&metadata_prefix, v)
                    .await
                {
                    Ok(snapshot) => keep_older.extend(
                        snapshot
                            .data_files
                            .iter()
                            .chain(snapshot.deletion_vectors.iter().map(|x| &x.puffin_file))
                            .map(|p| p.to_string()),
                    ),
                    Err(e) => {
                        // An incomplete keep-set could delete data or Puffins
                        // still in use by a reader pinned within the window.
                        warn!(table = %table_name, version = v, "MATERIALIZE GC skipped: retained generation unreadable: {e}");
                        return Ok(location);
                    }
                }
            }
        }
        // F15 (TD-LIVEDEL-1) rides the SAME GC pass: self-minted dv-live
        // Puffins are collected by lease (grace) once unreferenced, in the
        // single listing above — an adopted dv-live is in the keep sets by
        // exact key. See gc_older_generations.
        let dv_live_grace = materialize_append::dv_live_gc_grace();
        let dv_live_now_ns: i64 = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as i64)
            .unwrap_or_default();
        match materialize_stream::gc_older_generations(
            bridge,
            &object_store::path::Path::from(data_dir.as_str()),
            &keep_current,
            &keep_older,
            &stem,
            dv_live_grace,
            dv_live_now_ns,
        )
        .await
        {
            Ok(deleted) => debug!(table = %table_name, version, deleted, "MATERIALIZE GC"),
            Err(e) => warn!(table = %table_name, "MATERIALIZE GC incomplete: {e}"),
        }
        // 7b. ADR-098 D4.2 / TD-SPINE-3: the same window for Iceberg metadata.
        //     Older `metadata.json` documents (never the tip) and the manifests
        //     and manifest lists no retained version reaches go too — under
        //     `metadata_prefix` only (DrPathBuilder-derived), clock-free, and
        //     best effort: a failure here never fails the publication.
        if !proximadb_iceberg_engine::retention::metadata_gc_disabled() {
            // ADR-100 D3 (PR-2 review F4): the GC inherits the publication's
            // owner scope (opened by `materialize_table_to_parquet_fenced`). It
            // used to read the AMBIENT request tenant, which billed another
            // tenant's GC to whoever issued the statement.
            match bridge
                .gc_iceberg_metadata(&metadata_prefix, version, retained)
                .await
            {
                Ok(report) => {
                    if let Some(reason) = &report.skipped {
                        debug!(table = %table_name, version, "MATERIALIZE metadata GC skipped: {reason}");
                    } else {
                        debug!(
                            table = %table_name,
                            version,
                            deleted = report.deleted,
                            failed = report.failed,
                            "MATERIALIZE metadata GC"
                        );
                    }
                }
                Err(e) => warn!(table = %table_name, "MATERIALIZE metadata GC incomplete: {e}"),
            }
        }

        Ok(location)
    }

    /// The oids written to a table since `snapshot_lsn`: the union of its
    /// name-keyed (legacy) and object_id-keyed (ADR-031) canonical-WAL feeds.
    /// The name key is not namespace-unique, so the union can include another
    /// table's oids; a superset is sound for every caller (they re-read rows).
    async fn changed_oids_under(
        &self,
        name_key: &str,
        object_id: Option<u64>,
        snapshot_lsn: u64,
        tenant: Option<&str>,
    ) -> Result<Vec<String>> {
        let mut oids: std::collections::HashSet<String> = self
            .record_store
            .read_changes_since_scoped(name_key, tenant, snapshot_lsn)
            .await?
            .into_iter()
            .map(|c| c.key)
            .collect();
        if let Some(oid) = object_id {
            let oid_key = oid.to_string();
            if oid_key != name_key {
                for c in self
                    .record_store
                    .read_changes_since_scoped(&oid_key, tenant, snapshot_lsn)
                    .await?
                {
                    oids.insert(c.key);
                }
            }
        }
        Ok(oids.into_iter().collect())
    }

    /// The catalog `location` of a publication under `prefix`: the directory its
    /// data files are immediate children of.
    fn published_location(warehouse_root_url: &str, prefix: &str) -> String {
        format!("{}/{prefix}/data", warehouse_root_url.trim_end_matches('/'))
    }

    /// Move the published layout's `snapshot_lsn` up to `snapshot_lsn` without a
    /// new Iceberg version: for a republication that found nothing to publish,
    /// whose files are therefore exact as of that LSN. Fenced like a commit.
    async fn advance_snapshot_lsn(
        &self,
        catalog: &Arc<dyn proximadb_catalog::Catalog>,
        table_id: &TableIdentifier,
        previous: u64,
        snapshot_lsn: u64,
        location: &str,
        fence: &dyn crate::services::ddl::PublishFence,
    ) -> Result<()> {
        fence
            .check()
            .await
            .map_err(|e| e.context("MATERIALIZE: publish fence refused the snapshot advance"))?;
        let mut layouts = catalog.get_table(table_id).await?.storage_layouts;
        // Only the publication this run planned against: if another one has
        // flipped the layout since, its LSN describes its own files.
        // Bound to the location too: the recorded pair is trusted by the OLAP
        // merge for the files AT this location, and a version number means
        // nothing against another location's metadata log.
        if let Some(layout) = layouts.iter_mut().find(|l| {
            l.name == "parquet-snapshot"
                && l.location.as_deref() == Some(location)
                && l.properties
                    .get(materialize_stream::METADATA_VERSION_PROPERTY)
                    .and_then(|v| v.parse::<u64>().ok())
                    == Some(previous)
        }) {
            layout
                .properties
                .insert("snapshot_lsn".to_string(), snapshot_lsn.to_string());
            catalog.set_storage_layouts(table_id, layouts).await?;
        }
        Ok(())
    }

    /// Whether a republication of `table` can append (P2.4 slice 2). Every
    /// condition below must hold, or the plan is a full rewrite:
    ///
    /// * the table's writes reach a change feed this service reads
    ///   (`has_change_feed`): an empty feed proves nothing otherwise;
    /// * the catalog layout is this publication's (`location`), names the
    ///   latest Iceberg version (`previous`), and its `snapshot_lsn` is not
    ///   ahead of the one just captured;
    /// * every file of that snapshot has exactly the columns this publication
    ///   writes, the hidden oid column included;
    /// * the oids written since its `snapshot_lsn` are all new.
    ///
    /// Returns the plan and the snapshot's files (the ones an append carries).
    #[allow(clippy::too_many_arguments)]
    async fn plan_append(
        &self,
        bridge: &dyn ObjectStoreBridge,
        catalog: &Arc<dyn proximadb_catalog::Catalog>,
        table_id: &TableIdentifier,
        schema: &CatalogTableSchema,
        location: &str,
        metadata_prefix: &str,
        previous: u64,
        captured_lsn: u64,
        tenant: Option<&str>,
        max_rows: usize,
        expected: &arrow_schema::Schema,
    ) -> Result<(
        materialize_append::AppendPlan,
        Vec<object_store::path::Path>,
    )> {
        use materialize_append::AppendPlan;
        if !self.record_store.has_change_feed(schema) {
            return Ok((
                AppendPlan::Rewrite("the table's writes have no change feed"),
                Vec::new(),
            ));
        }
        let layouts = catalog.get_table(table_id).await?.storage_layouts;
        let Some(layout) = layouts.iter().find(|l| l.name == "parquet-snapshot") else {
            return Ok((AppendPlan::Rewrite("no published layout"), Vec::new()));
        };
        if layout.location.as_deref() != Some(location) {
            return Ok((
                AppendPlan::Rewrite("the published layout is at another location"),
                Vec::new(),
            ));
        }
        let version = layout
            .properties
            .get(materialize_stream::METADATA_VERSION_PROPERTY)
            .and_then(|v| v.parse::<u64>().ok());
        if version != Some(previous) {
            return Ok((
                AppendPlan::Rewrite("the catalog layout is not the latest snapshot"),
                Vec::new(),
            ));
        }
        let Some(snapshot_lsn) = layout
            .properties
            .get("snapshot_lsn")
            .and_then(|v| v.parse::<u64>().ok())
        else {
            return Ok((AppendPlan::Rewrite("no snapshot LSN"), Vec::new()));
        };
        if snapshot_lsn > captured_lsn {
            return Ok((
                AppendPlan::Rewrite("the published snapshot LSN is ahead of the WAL"),
                Vec::new(),
            ));
        }
        // Delete-aware (P2.4 slice 3b): a snapshot carrying deletion vectors
        // cannot be probed file-list-only — a DV-hidden oid would look present
        // and be classified an update. The publication entry point refuses
        // this case until native-state synchronization is available.
        let snapshot = bridge
            .read_iceberg_snapshot_files(metadata_prefix, previous)
            .await
            .map_err(|e| anyhow!("reading the published snapshot: {e}"))?;
        // With the incremental gate, a DV-carrying parent is planned exactly:
        // a probed oid that a vector hides still classifies as possibly
        // published, which routes it to the Delta plan, and the exact scan +
        // per-file union make re-marking an already-hidden position a no-op.
        let incremental = materialize_append::incremental_dv_enabled();
        if snapshot.has_deletions() && !incremental {
            return Ok((
                AppendPlan::Rewrite("the published snapshot carries deletion vectors"),
                Vec::new(),
            ));
        }
        let files = snapshot.data_files;
        if let Some(reason) = materialize_append::parts_fallback_reason(files.len()) {
            return Ok((AppendPlan::Rewrite(reason), Vec::new()));
        }
        let Some(published) =
            materialize_append::PublishedOids::read(bridge, &files, expected).await?
        else {
            return Ok((
                AppendPlan::Rewrite(
                    "a published file has other columns (schema change, or written before the \
                     hidden oid column)",
                ),
                Vec::new(),
            ));
        };
        // Keyed exactly as the writes are (`wal_collection_id`), from the schema
        // in hand: re-resolving the bare name would look in the `default`
        // namespace and could miss every object_id-keyed write.
        let changed = self
            .changed_oids_under(&schema.name, schema.object_id, snapshot_lsn, tenant)
            .await?;
        Ok((
            materialize_append::classify(changed, &published, max_rows, incremental),
            files,
        ))
    }

    /// The I/O half of an incremental update/delete (`AppendPlan::Delta`):
    /// the exact old positions of the changed oids in the suspect files, the
    /// parent's vectors (only the touched ones decoded), the planned successor
    /// vectors, and the changed oids' live after-images. `Ok(None)` when the
    /// successor would carry more deleted rows than the compaction bounds
    /// allow — the caller rewrites (compacts) instead.
    ///
    /// Recording the captured LSN over this successor is sound even though
    /// the after-images are read now (after the capture): every oid changed
    /// since the parent's LSN is in `oids`; an oid not in it is exact in the
    /// parent's files at the capture; one that changed again after the
    /// capture is in the reader's delta and is suppressed and re-read.
    #[allow(clippy::too_many_arguments)]
    async fn plan_incremental_delta(
        &self,
        bridge: &dyn ObjectStoreBridge,
        table_name: &str,
        metadata_prefix: &str,
        previous: u64,
        files: &[object_store::path::Path],
        oids: &[String],
        suspect_files: &[object_store::path::Path],
        file_rows: &HashMap<object_store::path::Path, u64>,
        tenant: Option<&str>,
    ) -> Result<Option<(Vec<ProximaRecord>, materialize_dv_plan::DvPlan)>> {
        use crate::query::execution::olap_delta_merge::OlapDeltaSource;

        let asked: Vec<&str> = oids.iter().map(String::as_str).collect();
        let fresh: std::collections::BTreeMap<object_store::path::Path, Vec<u64>> = bridge
            .published_oid_positions(suspect_files, &asked)
            .await
            .map_err(|e| anyhow!("mapping changed oids to published positions: {e}"))?
            .into_iter()
            .map(|found| (found.file, found.positions))
            .collect();
        let parent = bridge
            .read_iceberg_snapshot_files(metadata_prefix, previous)
            .await
            .map_err(|e| anyhow!("reading the parent's deletion vectors: {e}"))?
            .deletion_vectors;
        let mut decoded = HashMap::new();
        for vector in materialize_dv_plan::touched_parent_vectors(&parent, &fresh) {
            let positions = bridge
                .read_deletion_vector_positions(vector)
                .await
                .map_err(|e| anyhow!("decoding the parent vector of {}: {e}", vector.data_file))?;
            decoded.insert(vector.data_file.clone(), positions);
        }
        let plan = materialize_dv_plan::plan_deletion_vectors(
            files, &parent, &fresh, &decoded, file_rows,
        )?;
        let total_rows: u64 = file_rows.values().sum();
        if !materialize_dv_plan::within_compaction_bounds(&plan, total_rows) {
            return Ok(None);
        }
        let (_, rows) =
            <Self as OlapDeltaSource>::current_records(self, table_name, oids, tenant).await?;
        Ok(Some((rows, plan)))
    }

    /// Remove the parts of a publication that failed to commit (best effort:
    /// they are unreferenced either way).
    async fn delete_parts(bridge: &dyn ObjectStoreBridge, parts: &[object_store::path::Path]) {
        let store = bridge.inner_store();
        for part in parts {
            let _ = object_store::ObjectStoreExt::delete(
                store.as_ref(),
                &bridge.object_store_path(part),
            )
            .await;
        }
    }

    /// Point-lookup a single relational row by primary key, projected into the
    /// FULL `schema.columns` order (the executor re-applies any projection).
    ///
    /// Extends the canonical [`DmlService`]; the OLTP point-read fast path for the
    /// relational pipeline (PATH B) — the storage-side backing for
    /// `ScanAccess::PkLookup`. Single-column PK only (`get_by_key` keys on
    /// `record.oid`, matching the SELECT PK fast-path's `primary_key.first()`).
    /// ADR-018 Phase 2 (pgwire SQL parity); TD-076. Reuses the exact primitives the
    /// SELECT PK fast-path uses (`get_by_key` + `rich_result_to_record`).
    pub async fn point_lookup_relational(
        &self,
        table_name: &str,
        key: &str,
        tenant_context: Option<&TenantContext>,
    ) -> Result<Option<Vec<ProximaValue>>> {
        let (table_schema, table_id_name, full_selected) =
            self.resolve_full_rows(table_name, tenant_context).await?;
        match self
            .record_by_key(
                &table_schema,
                &table_id_name,
                key.to_string(),
                tenant_context,
            )
            .await?
        {
            Some(record) => {
                let row = Self::project_one_record(&record, &table_schema, &full_selected)?;
                Ok(Some(row))
            }
            None => Ok(None),
        }
    }

    /// TD-128: discrete multi-key OLTP point-read for the Volcano relational
    /// pipeline. Resolves each PK in `keys` via [`TableRecordStore::get_by_key`]
    /// (which applies the canonical dead-record filter — invariant #16), and
    /// returns the FULL projected row for every key that hits a live record.
    /// Missing / dead keys are simply absent — the result is NOT positionally
    /// aligned with `keys`. Single-column PK only (mirrors
    /// [`Self::point_lookup_relational`]); reuses the same `get_by_key` path the
    /// legacy native DML PK fast-path uses.
    pub async fn point_lookup_batch_relational(
        &self,
        table_name: &str,
        keys: &[String],
        tenant_context: Option<&TenantContext>,
    ) -> Result<Vec<Vec<ProximaValue>>> {
        let (table_schema, table_id_name, full_selected) =
            self.resolve_full_rows(table_name, tenant_context).await?;
        let mut rows = Vec::with_capacity(keys.len());
        for key in keys {
            let record = self
                .record_store
                .get_by_key(
                    &table_schema,
                    TableRecordGetRequest {
                        table_id: table_id_name.clone(),
                        key: key.clone(),
                        include_vector: true,
                        include_props: true,
                    },
                    tenant_context,
                    #[cfg(feature = "abac-policy")]
                    &ReadContext::system(SystemReadReason::Statistics, "dml [CLIENT-PLACEHOLDER]"),
                )
                .await?;
            if let Some(rich) = record {
                let record = Self::rich_result_to_record(rich);
                rows.push(Self::project_one_record(
                    &record,
                    &table_schema,
                    &full_selected,
                )?);
            }
        }
        Ok(rows)
    }

    /// TD-127: secondary-index point-read for the Volcano relational pipeline.
    /// Probes the store's single-column non-PK hash index for the rows whose
    /// `column` value (canonical text) is in `values`, then returns the FULL
    /// projected row for each live candidate. Reuses the exact
    /// [`TableRecordStore::lookup_secondary`] + [`TableRecordStore::get_by_key`]
    /// path the legacy native DML secondary fast-path uses (so both agree on
    /// which columns are indexed and on dead-record filtering — invariant #16).
    ///
    /// Returns `Ok(None)` when the store has no built index for `column` (the
    /// caller falls back to a full scan); `Ok(Some(rows))` (possibly empty) when
    /// the index answered. The index only NARROWS — the caller's residual filter
    /// re-checks every candidate.
    pub async fn secondary_lookup_relational(
        &self,
        table_name: &str,
        column: &str,
        values: &[String],
        tenant_context: Option<&TenantContext>,
    ) -> Result<Option<Vec<Vec<ProximaValue>>>> {
        let (table_schema, table_id_name) = self
            .resolve_select_table(table_name, tenant_context.map(|t| t.tenant_id.as_str()))
            .await?;
        let value_set: std::collections::HashSet<String> = values.iter().cloned().collect();
        let Some(candidate_oids) = self
            .record_store
            .lookup_secondary(&table_schema, column, &value_set, tenant_context)
            .await?
        else {
            return Ok(None);
        };
        let full_selected = Self::every_column(&table_schema)?;
        let mut rows = Vec::with_capacity(candidate_oids.len());
        for oid in candidate_oids {
            let record = self
                .record_store
                .get_by_key(
                    &table_schema,
                    TableRecordGetRequest {
                        table_id: table_id_name.clone(),
                        key: oid,
                        include_vector: true,
                        include_props: true,
                    },
                    tenant_context,
                    #[cfg(feature = "abac-policy")]
                    &ReadContext::system(SystemReadReason::Statistics, "dml [CLIENT-PLACEHOLDER]"),
                )
                .await?;
            if let Some(rich) = record {
                let record = Self::rich_result_to_record(rich);
                rows.push(Self::project_one_record(
                    &record,
                    &table_schema,
                    &full_selected,
                )?);
            }
        }
        Ok(Some(rows))
    }

    /// Records-returning, limit-honoring twin of [`Self::resolve_matching_ids`] for
    /// the SELECT path: PK fast-path (OR-safe via [`Self::extract_pk_candidate_ids`],
    /// re-checked against the full tree) else a predicate scan with the limit pushed in.
    async fn select_table_records_with_tree(
        &self,
        table_schema: &CatalogTableSchema,
        table_id_name: &str,
        limit: Option<usize>,
        where_clause: &WhereClause,
        tree: &RelationalPredicateTree,
        tenant_context: Option<&TenantContext>,
    ) -> Result<(RelationalSelectAccessPath, Vec<ProximaRecord>)> {
        if let Some(records) = self
            .records_found_by_key(
                table_schema,
                table_id_name,
                limit,
                where_clause,
                tree,
                tenant_context,
            )
            .await?
        {
            return Ok((RelationalSelectAccessPath::PrimaryKeyLookup, records));
        }

        // TD-127 secondary-index fast-path: a single-column equality / IN-list on
        // a non-PK secondary-indexed column → probe the index for candidate oids,
        // then re-check each against the FULL tree (the index only narrows; the
        // tree still decides). `None` from `lookup_secondary` (no built index /
        // kill-switch) falls through to the scan below.
        if let Some((column, values)) =
            self.extract_secondary_index_probe(where_clause, table_schema)?
        {
            let value_set: std::collections::HashSet<String> = values.into_iter().collect();
            if let Some(candidate_oids) = self
                .record_store
                .lookup_secondary(table_schema, &column, &value_set, tenant_context)
                .await?
            {
                let cap = limit.unwrap_or(usize::MAX);
                let mut records = Vec::new();
                for oid in candidate_oids {
                    if records.len() >= cap {
                        break;
                    }
                    let Some(record) = self
                        .record_by_key(table_schema, table_id_name, oid, tenant_context)
                        .await?
                    else {
                        continue;
                    };
                    if Self::eval_predicate_tree(&record, tree, table_schema) {
                        records.push(record);
                    }
                }
                return Ok((RelationalSelectAccessPath::SecondaryIndexLookup, records));
            }
        }

        // No usable PK predicate: push the full tree into the store scan + limit.
        let pred = |record: &ProximaRecord| Self::eval_predicate_tree(record, tree, table_schema);
        let predicate: Option<&proximadb_records::RecordScanPredicate<'_>> = Some(&pred);
        let records = self
            .record_store
            .scan_records_filtered(
                table_schema,
                TableRecordScanRequest {
                    // Block/row-group pushdown for object-store vector tables; the
                    // `predicate` closure remains the row-exact authority.
                    filter: predicate_tree_to_filter_expression(tree, table_schema),
                    table_id: table_id_name.to_string(),
                    limit,
                    include_vector: true,
                    include_props: true,
                },
                predicate,
                tenant_context,
                #[cfg(feature = "abac-policy")]
                &ReadContext::system(SystemReadReason::Statistics, "dml [CLIENT-PLACEHOLDER]"),
            )
            .await?;
        Ok((RelationalSelectAccessPath::TableScan, records))
    }

    /// Select current visible records for simple catalog-table reads.
    ///
    /// This is the relational read routing boundary for pgwire's current
    /// compatibility SELECT path: it chooses point lookup when catalog-shaped
    /// predicates contain primary-key equality, otherwise it uses the
    /// table-record scan contract.
    pub async fn select_table_records(
        &self,
        table_name: &str,
        limit: Option<usize>,
        predicates: &[RelationalSelectPredicateInput],
    ) -> Result<(CatalogTableSchema, Vec<ProximaRecord>)> {
        // Not on the pgwire tenant read path (pgwire SELECT uses the
        // `_with_projection*` methods); resolve unscoped.
        let (table_schema, table_id_name) = self.resolve_select_table(table_name, None).await?;
        let predicates = Self::resolve_select_predicates(&table_schema, predicates)?;
        let (_, records) = self
            .select_table_records_with_resolved_predicates(
                &table_schema,
                &table_id_name,
                limit,
                &predicates,
                None,
            )
            .await?;
        Ok((table_schema, records))
    }

    /// Resolve a table name to its canonical collection id (`table_id.name`) —
    /// the key the write/flush path stamps statistics under (so an EXPLAIN
    /// statistics lookup uses the same key). `None` if the table can't be
    /// resolved. Used by the relational EXPLAIN selectivity disclosure (TD-174).
    pub(crate) async fn resolve_collection_id(
        &self,
        table_name: &str,
        tenant: Option<&str>,
    ) -> Option<String> {
        self.resolve_select_table(table_name, tenant)
            .await
            .ok()
            .map(|(_, collection_id)| collection_id)
    }

    fn every_column(table_schema: &CatalogTableSchema) -> Result<Vec<CatalogColumn>> {
        let names: Vec<String> = table_schema
            .columns
            .iter()
            .map(|column| column.name.clone())
            .collect();
        Self::resolve_select_projection(table_schema, &names)
    }

    /// [`Self::resolve_select_table`], with every column of the table selected.
    async fn resolve_full_rows(
        &self,
        table_name: &str,
        tenant_context: Option<&TenantContext>,
    ) -> Result<(CatalogTableSchema, String, Vec<CatalogColumn>)> {
        let (table_schema, table_id_name) = self
            .resolve_select_table(table_name, tenant_context.map(|t| t.tenant_id.as_str()))
            .await?;
        let full_selected = Self::every_column(&table_schema)?;
        Ok((table_schema, table_id_name, full_selected))
    }

    async fn resolve_select_table(
        &self,
        table_name: &str,
        tenant: Option<&str>,
    ) -> Result<(CatalogTableSchema, String)> {
        let (catalog, table_id) = self
            .catalog_manager
            .resolve_table_scoped(table_name, tenant)
            .await?;

        if !catalog.table_exists(&table_id).await? {
            return Err(anyhow!("Table '{table_name}' does not exist"));
        }

        Ok((catalog.get_table(&table_id).await?, table_id.name.clone()))
    }

    fn ensure_native_select_layout(schema: &CatalogTableSchema) -> Result<()> {
        if schema
            .storage_layouts
            .iter()
            .any(crate::services::ddl::is_pinned_external_layout)
        {
            return Err(anyhow!("external table requires the pinned read route"));
        }
        Ok(())
    }

    fn ensure_writable_layout(schema: &CatalogTableSchema) -> Result<()> {
        if crate::services::ddl::is_catalog_only_external_table(schema) {
            return Err(anyhow!("external file tables are read-only"));
        }
        Ok(())
    }

    async fn select_table_records_with_resolved_predicates(
        &self,
        table_schema: &CatalogTableSchema,
        table_id_name: &str,
        limit: Option<usize>,
        predicates: &[RelationalSelectPredicate],
        tenant_context: Option<&TenantContext>,
    ) -> Result<(RelationalSelectAccessPath, Vec<ProximaRecord>)> {
        if let Some(primary_key_value) = Self::primary_key_lookup_value(table_schema, predicates) {
            let record = self
                .record_store
                .get_by_key(
                    table_schema,
                    TableRecordGetRequest {
                        table_id: table_id_name.to_string(),
                        key: primary_key_value,
                        include_vector: true,
                        include_props: true,
                    },
                    tenant_context,
                    #[cfg(feature = "abac-policy")]
                    &ReadContext::system(SystemReadReason::Statistics, "dml [CLIENT-PLACEHOLDER]"),
                )
                .await?;
            return Ok((
                RelationalSelectAccessPath::PrimaryKeyLookup,
                record
                    .map(Self::rich_result_to_record)
                    .filter(|record| {
                        Self::record_matches_select_predicates(record, predicates, table_schema)
                    })
                    .into_iter()
                    .take(limit.unwrap_or(usize::MAX))
                    .collect(),
            ));
        }

        // Push the resolved `WHERE` predicate + limit INTO the scan so the store
        // filters during iteration and stops at the limit — instead of cloning
        // the whole table (embeddings included) and filtering in memory here.
        let pred = |record: &ProximaRecord| {
            Self::record_matches_select_predicates(record, predicates, table_schema)
        };
        let predicate: Option<&proximadb_records::RecordScanPredicate<'_>> =
            if predicates.is_empty() {
                None
            } else {
                Some(&pred)
            };
        let records = self
            .record_store
            .scan_records_filtered(
                table_schema,
                TableRecordScanRequest {
                    filter: None,
                    table_id: table_id_name.to_string(),
                    limit,
                    include_vector: true,
                    include_props: true,
                },
                predicate,
                tenant_context,
                #[cfg(feature = "abac-policy")]
                &ReadContext::system(SystemReadReason::Statistics, "dml [CLIENT-PLACEHOLDER]"),
            )
            .await?;

        Ok((RelationalSelectAccessPath::TableScan, records))
    }

    /// Explain table-to-table write routing without executing the write
    /// (unscoped resolution — single-tenant/legacy callers and tests; the
    /// request surfaces call [`Self::explain_table_write_with_overrides`] with
    /// the caller's tenant).
    pub async fn explain_table_write(
        &self,
        statement: DmlStatement,
    ) -> Result<TableWriteRouteExplanation> {
        self.explain_table_write_with_overrides(statement, None, None)
            .await
    }

    /// Plan the write and then execute it, returning the route explanation enriched with actual
    /// wall-clock time and rows written. Used for `EXPLAIN ANALYZE <DML>`.
    ///
    /// TD-SPINE-6 round 2 (HIGH-2): the ANALYZED write executes **within the
    /// caller's tenant scope** — previously `self.execute(...)` ran unscoped
    /// (`execute_scoped(statement, None)`), so a tenant's `EXPLAIN (ANALYZE)
    /// <DML>` could mutate another tenant's (unscoped) rows. `None` keeps the
    /// legacy single-tenant semantics. Round 3: the PLANNING step resolves
    /// within the same tenant too (it resolved unscoped).
    pub async fn explain_analyze_table_write(
        &self,
        statement: DmlStatement,
        tenant_context: Option<&TenantContext>,
    ) -> Result<TableWriteRouteExplanation> {
        let mut explanation = self
            .explain_table_write_with_overrides(statement.clone(), None, tenant_context)
            .await?;
        let t0 = std::time::Instant::now();
        let result = self.execute_scoped(statement, tenant_context).await?;
        let elapsed_us = t0.elapsed().as_micros() as u64;
        explanation.execution_elapsed_us = Some(elapsed_us);
        explanation.execution_rows_written = Some(result.rows_affected);
        Ok(explanation)
    }

    /// Explain table-to-table write routing with protocol/session write intent
    /// hints, resolving the target (and source) table within `tenant_context`
    /// (TD-SPINE-6 round 3, L7: planning resolved UNSCOPED, so a tenant's
    /// `EXPLAIN <DML>` disclosed whether another tenant's table exists).
    /// `None` keeps the legacy unscoped resolution.
    pub async fn explain_table_write_with_overrides(
        &self,
        statement: DmlStatement,
        write_intent_overrides: Option<&WriteIntentOverrides>,
        tenant_context: Option<&TenantContext>,
    ) -> Result<TableWriteRouteExplanation> {
        let tenant = tenant_context.map(|context| context.tenant_id.as_str());
        match statement {
            DmlStatement::InsertSelect { plan, columns }
            | DmlStatement::InsertOverwrite { plan, columns } => {
                let routed = self
                    .route_table_write_plan_with_overrides(
                        &plan,
                        &columns,
                        write_intent_overrides,
                        tenant,
                    )
                    .await?;
                Ok(routed.route_explanation())
            }
            // VALUES-based DML: synthesize a CopyIntoPlan for route planning.
            // ReadSource::QuerySql acts as a sentinel for inline-values writes;
            // the row count hint drives bulk-vs-WAL lane selection.
            DmlStatement::Insert {
                table_name,
                columns,
                values,
            } => {
                let row_count = values.len() as u64;
                let plan = CopyIntoPlan::insert_select(LogicalTableRef::new(&table_name), "VALUES");
                let mut overrides = write_intent_overrides.cloned().unwrap_or_default();
                overrides.row_count_hint = Some(row_count);
                let plan = CopyIntoPlan {
                    write_mode: WriteMode::InsertOnly,
                    ..plan
                };
                let routed = self
                    .route_table_write_plan_with_overrides(
                        &plan,
                        &columns,
                        Some(&overrides),
                        tenant,
                    )
                    .await?;
                Ok(routed.route_explanation())
            }
            DmlStatement::Upsert {
                table_name,
                columns,
                values,
                ..
            } => {
                let row_count = values.len() as u64;
                let mut overrides = write_intent_overrides.cloned().unwrap_or_default();
                overrides.row_count_hint = Some(row_count);
                let plan = CopyIntoPlan {
                    source: ReadSource::QuerySql("VALUES".to_string()),
                    target: LogicalTableRef::new(&table_name),
                    write_mode: WriteMode::Upsert,
                    conflict_policy: ConflictPolicy::Upsert,
                    distribution: DistributionMode::Auto,
                };
                let routed = self
                    .route_table_write_plan_with_overrides(
                        &plan,
                        &columns,
                        Some(&overrides),
                        tenant,
                    )
                    .await?;
                Ok(routed.route_explanation())
            }
            DmlStatement::Update { table_name, .. } => {
                let plan = CopyIntoPlan {
                    source: ReadSource::QuerySql("UPDATE".to_string()),
                    target: LogicalTableRef::new(&table_name),
                    write_mode: WriteMode::Upsert,
                    conflict_policy: ConflictPolicy::Upsert,
                    distribution: DistributionMode::Auto,
                };
                let routed = self
                    .route_table_write_plan_with_overrides(
                        &plan,
                        &[],
                        write_intent_overrides,
                        tenant,
                    )
                    .await?;
                Ok(routed.route_explanation())
            }
            DmlStatement::Delete { table_name, .. } => {
                let plan = CopyIntoPlan {
                    source: ReadSource::QuerySql("DELETE".to_string()),
                    target: LogicalTableRef::new(&table_name),
                    write_mode: WriteMode::Append,
                    conflict_policy: ConflictPolicy::Error,
                    distribution: DistributionMode::Auto,
                };
                let routed = self
                    .route_table_write_plan_with_overrides(
                        &plan,
                        &[],
                        write_intent_overrides,
                        tenant,
                    )
                    .await?;
                Ok(routed.route_explanation())
            }
        }
    }

    /// Resolve catalog metadata and route table-to-table writes before execution.
    async fn plan_table_write(
        &self,
        plan: &CopyIntoPlan,
        target_columns: &[String],
        tenant_context: Option<&TenantContext>,
    ) -> Result<DmlResult> {
        if !matches!(plan.source, ReadSource::CatalogTable { .. }) {
            return Err(RelationalConstraintViolation::new(
                RelationalConstraintKind::FeatureNotSupported,
                "INSERT ... SELECT supports only SELECT * FROM one table",
            )
            .into());
        }
        let (table_schema, target_stats) = self
            .resolve_table_metadata(
                &plan.target.qualified_name(),
                tenant_context.map(|tc| tc.tenant_id.as_str()),
            )
            .await?;
        Self::ensure_writable_layout(&table_schema)?;
        // The declared names, as INSERT resolves them.
        let mut declared = Vec::with_capacity(target_columns.len());
        for column in target_columns {
            let column = Self::resolve_declared_column_name(column, &table_schema)?;
            if declared.contains(&column) {
                return Err(RelationalConstraintViolation::new(
                    RelationalConstraintKind::DuplicateColumn,
                    format!("column \"{column}\" specified more than once"),
                )
                .into());
            }
            declared.push(column);
        }
        let target_columns = declared.as_slice();
        let (_catalog, target_table_id) = self
            .catalog_manager
            .resolve_table_scoped(
                &plan.target.qualified_name(),
                tenant_context.map(|tc| tc.tenant_id.as_str()),
            )
            .await?;
        let dml_lock_guard = self
            .acquire_table_dml_lock(&target_table_id, tenant_context, LockIntent::Write)
            .await?;
        // Held from the key checks to the write, as INSERT holds it.
        let _op_lock = self.op_lock(&target_table_id).await?;
        let source_metadata = self
            .resolve_table_write_source_metadata(
                plan,
                tenant_context.map(|tc| tc.tenant_id.as_str()),
            )
            .await?;
        let source_schema = source_metadata.as_ref().map(|(schema, _)| schema);
        if let Some(schema) = source_schema {
            Self::ensure_native_select_layout(schema)?;
        }
        let source_stats = source_metadata.as_ref().map(|(_, stats)| stats);
        // The bulk-append lane must refuse above a DV-carrying parent BEFORE
        // the executor writes any Parquet (a commit-time refusal strands the
        // parts; review finding 1). Tenant-scoped like the write itself.
        let parent_has_deletes = self
            .published_parent_has_deletes(
                &plan.target.qualified_name(),
                tenant_context.map(|tc| tc.tenant_id.as_str()),
            )
            .await;
        let mut routed = self.route_table_write_with_schemas(
            plan,
            target_columns,
            &table_schema,
            Some(&target_stats),
            source_schema,
            source_stats,
            None,
            parent_has_deletes,
        )?;
        // The bulk lane commits a warehouse successor without the catalog
        // layout flip, so it must be serialized with every publisher that
        // writes deletion vectors (default-ON incremental MATERIALIZE, the live
        // delete publisher): those hold the publish lock, NOT the DML lock this
        // statement holds. Under the publish lock, re-read the parent — a
        // MATERIALIZE that committed vectors since the unlocked read demotes
        // this statement to the WAL lane — and hold the lock through the
        // commit. WAL-lane writes never take it.
        let _publishing = if routed.write_lane_decision.lane == WriteLane::BulkAppendCommit {
            let guard = materialize_stream::publish_lock(&target_table_id).await;
            if self
                .published_parent_has_deletes(
                    &plan.target.qualified_name(),
                    tenant_context.map(|tc| tc.tenant_id.as_str()),
                )
                .await
            {
                // Demoted to the WAL lane, which needs no publish lock:
                // release it rather than block MATERIALIZE for the statement.
                drop(guard);
                routed = self.route_table_write_with_schemas(
                    plan,
                    target_columns,
                    &table_schema,
                    Some(&target_stats),
                    source_schema,
                    source_stats,
                    None,
                    true,
                )?;
                None
            } else {
                Some(guard)
            }
        } else {
            None
        };

        // Fold the namespace/DrPath-aware prefix into the warehouse bulk-append write
        // so its object layout matches the materialize path
        // (`data/{tenant}/{namespace}/{table}`) instead of the flat
        // `data/{tenant}/tables/{name}` fallback the executor derives without
        // namespace context. Only for the bulk-append lane, only under a tenant
        // scope, and only when no location is already pinned (a materialize-set
        // primary-layout location keeps precedence in the executor → no
        // double-prefix). Set on the local, non-persisted schema copy.
        let mut table_schema = table_schema;
        let mut warehouse_prefix: Option<String> = None;
        if routed.write_lane_decision.lane == WriteLane::BulkAppendCommit
            && let Some(prefix) = self
                .resolve_warehouse_object_prefix(
                    &plan.target.qualified_name(),
                    tenant_context.map(|tc| tc.tenant_id.as_str()),
                    table_schema.object_id,
                )
                .await?
        {
            // The prefix keys part placement when nothing is pinned (a
            // materialize-set layout keeps precedence → no double-prefix), and
            // ALWAYS keys the engine metadata log: one log per table, at the
            // same root-relative prefix MATERIALIZE publishes under — the only
            // correct key for a scheme-carrying layout URL (TD-SEAM-1 slice 2).
            if table_schema.location.is_none() {
                table_schema.location = Some(prefix.clone());
            }
            warehouse_prefix = Some(prefix);
        }

        let execution = self
            .table_write_executor
            .execute(TableWriteExecutionRequest {
                target_schema: &table_schema,
                source_schema,
                target_columns,
                routed_plan: routed,
                tenant_context,
                warehouse_prefix: warehouse_prefix.as_deref(),
            })
            .await?;

        match execution.status {
            TableWriteExecutionStatus::Completed => {
                // After the write: the new row count, and the corpus version
                // that retires plans cached for the old one.
                self.bump_row_count_stats(
                    &plan.target.qualified_name(),
                    tenant_context.map(|tc| tc.tenant_id.as_str()),
                    execution.rows_written as i64,
                )
                .await;
                if let Some(guard) = dml_lock_guard {
                    guard.release().await;
                }
                Ok(DmlResult::success(
                    execution.rows_written,
                    format!("Table write completed through {}", execution.route_summary),
                ))
            }
            TableWriteExecutionStatus::PlannedOnly => Err(anyhow!(
                "INSERT ... SELECT and INSERT OVERWRITE execution is not implemented yet; planned route: {}, guards={:?}",
                execution.route_summary,
                execution.guards
            )),
        }
    }

    /// The bulk-append lane must not run above a DV-carrying published parent
    /// (the visibility fence contract's FORBID decision; adversarial review
    /// finding 1): that lane commits a successor without the publish lock and
    /// never records the catalog layout flip, so it would strand every later
    /// publication's (version, LSN) pairing — and after any later WAL delete,
    /// every read of a nonempty delta against the DV base refuses, permanently.
    /// `false` when the table has no published layout or parent snapshot (the
    /// common OLTP case — two catalog reads and no object-store I/O); read
    /// failures demote to the WAL lane (fail-closed), which is always safe.
    ///
    /// Serialization: the bulk lane re-reads this under the table's publish
    /// lock (`materialize_stream::publish_lock`, keyed on the resolved table)
    /// and holds that lock through its commit, so in one process neither a
    /// MATERIALIZE (which does NOT take the DML lock) nor the live delete
    /// publisher can commit vectors between this read and the bulk commit.
    /// Residual: publishers in ANOTHER process are not covered by an
    /// in-process lock; their CAS against the bulk commit is the contract's
    /// gate 3 (race forcing + the lease fence) — see
    /// PUBLICATION_WAL_VISIBILITY_FENCE_2026_10_27.adoc.
    async fn published_parent_has_deletes(&self, table_name: &str, tenant: Option<&str>) -> bool {
        use proximadb_iceberg_engine::IcebergObjectStoreBridge;
        use proximadb_storage_common::object_store_bridge::ObjectStoreBridge as _;

        let Ok((catalog, table_id)) = self
            .catalog_manager
            .resolve_table_scoped(table_name, tenant)
            .await
        else {
            return false; // routing fails on the missing table anyway
        };
        let Ok(table) = catalog.get_table(&table_id).await else {
            return false;
        };
        let Some(location) = table
            .storage_layouts
            .iter()
            .find(|l| l.name == "parquet-snapshot")
            .and_then(|l| l.location.clone())
        else {
            return false; // not published: nothing to carry, nothing to fence
        };
        let Some(table_root) = location
            .trim_end_matches('/')
            .strip_suffix("/data")
            .map(str::to_string)
        else {
            return false;
        };
        let metadata_prefix = "metadata".to_string();
        let Ok(bridge) = IcebergObjectStoreBridge::from_url(&table_root) else {
            warn!(table = %table_name, "bulk-lane eligibility: bridge open failed; demoting");
            return true;
        };
        let version = match bridge.latest_metadata_version(&metadata_prefix).await {
            Ok(Some(version)) => version,
            Ok(None) => return false, // no parent: the first publication carries nothing
            Err(e) => {
                warn!(table = %table_name, error = %e, "bulk-lane eligibility: metadata read failed; demoting");
                return true;
            }
        };
        match bridge
            .read_iceberg_snapshot_files(&metadata_prefix, version)
            .await
        {
            Ok(snapshot) => !snapshot.deletion_vectors.is_empty(),
            Err(e) => {
                warn!(table = %table_name, error = %e, "bulk-lane eligibility: snapshot read failed; demoting");
                true
            }
        }
    }

    async fn route_table_write_plan_with_overrides(
        &self,
        plan: &CopyIntoPlan,
        target_columns: &[String],
        write_intent_overrides: Option<&WriteIntentOverrides>,
        tenant: Option<&str>,
    ) -> Result<RoutedExecutionPlan> {
        let target_table_name = plan.target.qualified_name();
        // Route/EXPLAIN planning resolves within the caller's tenant (round 3,
        // L7) — the same scope the execution path `plan_table_write` uses, so
        // EXPLAIN never discloses another tenant's table.
        let (table_schema, target_stats) = self
            .resolve_table_metadata(&target_table_name, tenant)
            .await?;
        let source_metadata = self
            .resolve_table_write_source_metadata(plan, tenant)
            .await?;
        let source_schema = source_metadata.as_ref().map(|(schema, _)| schema);
        let source_stats = source_metadata.as_ref().map(|(_, stats)| stats);
        // Computed once per statement, before routing: the lane decision must
        // refuse the bulk path for a DV-carrying parent BEFORE the executor
        // writes any Parquet (a commit-time refusal would strand the parts).
        let parent_has_deletes = self
            .published_parent_has_deletes(&target_table_name, tenant)
            .await;
        self.route_table_write_with_schemas(
            plan,
            target_columns,
            &table_schema,
            Some(&target_stats),
            source_schema,
            source_stats,
            write_intent_overrides,
            parent_has_deletes,
        )
    }

    async fn resolve_table_metadata(
        &self,
        table_name: &str,
        tenant: Option<&str>,
    ) -> Result<(CatalogTableSchema, CatalogTableStatistics)> {
        // Resolve within the tenant scope (TD-064/TD-113) so a tenant-scoped target
        // table is addressed in the tenant's namespace, not the default one.
        let (catalog, table_id) = self
            .catalog_manager
            .resolve_table_scoped(table_name, tenant)
            .await?;

        if !catalog.table_exists(&table_id).await? {
            return Err(anyhow!("Table '{table_name}' does not exist"));
        }

        let schema = catalog.get_table(&table_id).await?;
        let stats = catalog.get_statistics(&table_id).await.unwrap_or_default();
        Ok((schema, stats))
    }

    /// Resolve the tenant/namespace/DrPath-aware object base prefix for a warehouse
    /// bulk-append target (`data/{tenant}/{namespace}/{table}`), so an
    /// `INSERT ... SELECT` lands under the SAME object layout the materialize path
    /// publishes instead of the flat `data/{tenant}/tables/{name}` fallback the
    /// executor derives when it has no namespace context. Returns `None` when there
    /// is no tenant scope (single-tenant / embedded keeps the legacy fallback).
    ///
    /// Reuses the canonical [`resolve_materialize_prefix`] so the DrPath-vs-legacy
    /// layout selection (by `namespace_id`), the cross-tenant ownership assertion, and
    /// per-segment injection validation stay single-sourced with the materialize path.
    /// The
    /// caller sets this on the (local, non-persisted) target-schema `location`,
    /// where the executor consumes it at second priority — a materialize-set primary
    /// layout location still wins, so this never double-prefixes a published table.
    async fn resolve_warehouse_object_prefix(
        &self,
        table_name: &str,
        tenant: Option<&str>,
        object_id: Option<u64>,
    ) -> Result<Option<String>> {
        let Some(tenant_id) = tenant.filter(|t| !t.is_empty()) else {
            return Ok(None);
        };
        let (catalog, table_id) = self
            .catalog_manager
            .resolve_table_scoped(table_name, Some(tenant_id))
            .await?;
        // Namespace metadata supplies the rename-stable `namespace_id` (DrPath layout)
        // and the owning `tenant_id` (cross-tenant assertion). A miss (embedded /
        // single-tenant with no catalog namespace) uses the well-known `ns_default`.
        let ns_meta = catalog.get_namespace(&table_id.namespace).await.ok();
        // The object_id keys the path in lockstep with the primary materialize so
        // bulk-appended rows land under the SAME prefix the published `location`
        // points at (a miss here would orphan them from reads). It comes from the
        // caller's schema — the SAME value MATERIALIZE keyed with — not a re-fetch:
        // a failed re-fetch would degrade this path to name-keying while the
        // materialize log stays id-keyed, forking the table's engine log.
        let prefix = resolve_materialize_prefix(
            tenant_id,
            ns_meta
                .as_ref()
                .and_then(|n| n.namespace_id.as_deref())
                .unwrap_or(DrPathBuilder::DEFAULT_NAMESPACE_ID),
            ns_meta.as_ref().and_then(|n| n.tenant_id.as_deref()),
            ns_meta
                .as_ref()
                .map(|n| n.storage_pool_class)
                .unwrap_or_default(),
            &table_id.name,
            object_id,
        )?;
        Ok(Some(prefix))
    }

    fn route_table_write_with_schemas(
        &self,
        plan: &CopyIntoPlan,
        target_columns: &[String],
        target_schema: &CatalogTableSchema,
        target_stats: Option<&CatalogTableStatistics>,
        source_schema: Option<&CatalogTableSchema>,
        source_stats: Option<&CatalogTableStatistics>,
        write_intent_overrides: Option<&WriteIntentOverrides>,
        parent_has_deletes: bool,
    ) -> Result<RoutedExecutionPlan> {
        DmlWritePlanner::default().plan(DmlWritePlanRequest {
            target_schema,
            published_parent_has_deletes: parent_has_deletes,
            target_stats,
            source_schema,
            source_stats,
            write_intent_overrides,
            plan,
            target_columns,
        })
    }

    fn route_row_dml_write_intent(
        table_schema: &CatalogTableSchema,
        operation_kind: WriteOperationKind,
        row_count: usize,
    ) -> (WriteIntent, WriteLaneDecision) {
        let mut intent = WriteIntent::new(table_schema.name.clone(), operation_kind)
            .with_durability(WriteDurabilityRequirement::WalRequired)
            .with_row_count_hint(row_count as u64);

        if operation_kind.requires_row_level_mvcc() {
            intent = intent.with_row_level_semantics(true);
        }

        let decision = WriteLaneRouter::new().route(&intent);
        (intent, decision)
    }

    fn trace_row_dml_write_lane(intent: &WriteIntent, decision: &WriteLaneDecision) {
        debug!(
            table = %intent.target_table,
            operation = ?intent.operation_kind,
            durability = ?intent.durability,
            write_lane = ?decision.lane,
            guards = ?decision.required_guards,
            rejected_lanes = ?decision.rejected_lanes,
            "Routed row-level DML write intent"
        );
    }

    /// Strip a leading table qualifier (`t.col` / alias `k.col` → `col`). On a
    /// single-table SELECT the qualifier is unambiguous, so the unqualified suffix
    /// is the column name to resolve against the schema.
    fn unqualified_column(name: &str) -> &str {
        name.rsplit('.').next().unwrap_or(name)
    }

    /// TD-OLAP-18: resolve a SQL column spelling to the table's DECLARED name —
    /// an exact match keeps its own spelling; otherwise a unique
    /// case-insensitive match resolves (ambiguous case-variants stay
    /// unresolved, mirroring the frontend's fold semantics). Anything else is
    /// the same "does not exist" error the validators raise.
    fn resolve_declared_column_name(
        raw: &str,
        table_schema: &CatalogTableSchema,
    ) -> Result<String> {
        let bare = Self::unqualified_column(raw);
        let matches: Vec<&CatalogColumn> = table_schema
            .columns
            .iter()
            .filter(|column| column.name.eq_ignore_ascii_case(bare))
            .collect();
        match matches.as_slice() {
            [declared] => Ok(declared.name.clone()),
            _ => Err(anyhow!(
                "Column '{}' does not exist in table '{}'",
                bare,
                table_schema.name
            )),
        }
    }

    fn resolve_select_column<'a>(
        table_schema: &'a CatalogTableSchema,
        name: &str,
    ) -> Result<&'a CatalogColumn> {
        let bare = Self::unqualified_column(name);
        Self::select_column_index(&table_schema.columns, bare, true)
            .map(|index| &table_schema.columns[index])
            .ok_or_else(|| {
                anyhow!(
                    "Column '{}' does not exist in table '{}'",
                    name,
                    table_schema.name
                )
            })
    }

    fn resolve_select_predicates(
        table_schema: &CatalogTableSchema,
        predicates: &[RelationalSelectPredicateInput],
    ) -> Result<Vec<RelationalSelectPredicate>> {
        predicates
            .iter()
            .map(|predicate| {
                let column = Self::resolve_select_column(table_schema, &predicate.column_name)?;
                // `~~` is defined for text only: a LIKE on a column of any
                // other type has no operator (42883). The text reader, which
                // reads the pattern from the statement's text, sees every
                // pattern as an untyped `unknown`.
                if let RelationalSelectPredicateCondition::Like { negated, .. } =
                    &predicate.condition
                    && !matches!(column.data_type, ProximaType::String)
                {
                    return Err(undefined_operator(
                        &pg_type_name(&column.data_type),
                        if *negated { "!~~" } else { "~~" },
                        "unknown",
                    ));
                }
                let condition = match &predicate.condition {
                    RelationalSelectPredicateCondition::Comparison { operator, literal } => {
                        RelationalSelectPredicateCondition::Comparison {
                            operator: *operator,
                            literal: Self::comparison_value(column, operator.symbol(), literal)?,
                        }
                    }
                    RelationalSelectPredicateCondition::In { literals, negated } => {
                        RelationalSelectPredicateCondition::In {
                            literals: Self::list_operands(column, literals)?
                                .into_iter()
                                .map(|value| value.ok_or_else(|| anyhow!("NULL in an IN list")))
                                .collect::<Result<_>>()?,
                            negated: *negated,
                        }
                    }
                    RelationalSelectPredicateCondition::Like { pattern, negated } => {
                        RelationalSelectPredicateCondition::Like {
                            pattern: pattern.clone(),
                            negated: *negated,
                        }
                    }
                    RelationalSelectPredicateCondition::IsNull { negated } => {
                        RelationalSelectPredicateCondition::IsNull { negated: *negated }
                    }
                };
                Ok(RelationalSelectPredicate {
                    column: column.clone(),
                    condition,
                })
            })
            .collect()
    }

    /// Resolve a selected catalog name exactly, then allow a unique folded
    /// match for callers using an unquoted identifier.
    pub(crate) fn select_column_index(
        columns: &[CatalogColumn],
        name: &str,
        allow_folded: bool,
    ) -> Option<usize> {
        if let Some(index) = columns.iter().position(|column| column.name == name) {
            return Some(index);
        }
        if !allow_folded {
            return None;
        }
        let mut folded = columns
            .iter()
            .enumerate()
            .filter_map(|(index, column)| column.name.eq_ignore_ascii_case(name).then_some(index));
        let candidate = folded.next()?;
        folded.next().is_none().then_some(candidate)
    }

    fn resolve_select_projection(
        table_schema: &CatalogTableSchema,
        projection_column_names: &[String],
    ) -> Result<Vec<CatalogColumn>> {
        if projection_column_names.is_empty() {
            return Ok(table_schema.columns.clone());
        }

        projection_column_names
            .iter()
            .map(|column_name| Self::resolve_select_column(table_schema, column_name).cloned())
            .collect()
    }

    fn select_route_metadata(
        table_schema: &CatalogTableSchema,
        selected_columns: &[CatalogColumn],
        predicate_count: usize,
        limit: Option<usize>,
        access_path: RelationalSelectAccessPath,
    ) -> RelationalSelectRouteMetadata {
        RelationalSelectRouteMetadata {
            access_path,
            authority_mode: Self::select_authority_mode(table_schema),
            workload_profile: table_schema.workload_profile.as_str().to_string(),
            storage_specialization: table_schema.storage_specialization.as_str().to_string(),
            policy_boundary: Self::select_policy_boundary(table_schema),
            predicate_count,
            projected_column_count: selected_columns.len(),
            limit,
        }
    }

    fn select_authority_mode(table_schema: &CatalogTableSchema) -> String {
        Self::select_primary_layout(table_schema)
            .map(|layout| layout.authority.ownership_mode_name().to_string())
            .unwrap_or_else(|| "ProximaAuthoritative".to_string())
    }

    fn select_policy_boundary(table_schema: &CatalogTableSchema) -> String {
        if let Some(boundary) = table_schema
            .properties
            .get("policy_boundary")
            .or_else(|| table_schema.properties.get("rls_boundary"))
        {
            return boundary.clone();
        }

        match Self::select_primary_layout(table_schema) {
            Some(layout) if layout.policy_enforced_in_proxima => "engine-enforced".to_string(),
            Some(layout) if layout.authority.is_external_authoritative() => {
                "external-policy".to_string()
            }
            Some(_) => "unsupported".to_string(),
            None => "engine-enforced".to_string(),
        }
    }

    fn select_primary_layout(table_schema: &CatalogTableSchema) -> Option<&CatalogStorageLayout> {
        table_schema
            .storage_layouts
            .iter()
            .rev()
            .find(|layout| layout.name == "primary")
            .or_else(|| table_schema.storage_layouts.first())
    }

    fn primary_key_lookup_value(
        table_schema: &CatalogTableSchema,
        predicates: &[RelationalSelectPredicate],
    ) -> Option<String> {
        let primary_key = table_schema.primary_key.first()?;
        predicates.iter().find_map(|predicate| {
            if predicate.column.name.as_str() != primary_key {
                return None;
            }
            let RelationalSelectPredicateCondition::Comparison {
                operator: RelationalSelectPredicateOperator::Equal,
                literal,
            } = &predicate.condition
            else {
                return None;
            };
            Self::key_text(&Self::stored_form(literal)?)
        })
    }

    fn rich_result_to_record(result: RichSearchResult) -> ProximaRecord {
        let embeddings = if result.vector.is_empty() {
            Vec::new()
        } else {
            vec![EmbeddingCell::new_fp32(
                "default",
                "vector",
                result.vector.len() as u32,
                result.vector,
            )]
        };

        ProximaRecord {
            oid: result.id.clone(),
            local_id: Some(result.id),
            props: result
                .props
                .into_iter()
                .map(|(key, value)| (key, ProximaTreeNode::Value(value)))
                .collect(),
            embeddings,
            record_version: result.version.map(u64::from).unwrap_or_default(),
            created_at_ns: result.created_at_ns,
            updated_at_ns: result.updated_at_ns,
            origin: result.source,
            ..ProximaRecord::default()
        }
    }

    fn project_select_rows(
        records: &[ProximaRecord],
        table_schema: &CatalogTableSchema,
        selected_columns: &[CatalogColumn],
    ) -> Result<Vec<Vec<ProximaValue>>> {
        records
            .iter()
            .map(|record| Self::project_one_record(record, table_schema, selected_columns))
            .collect()
    }

    /// Project a single record into `selected_columns` order. Extracted so the
    /// relational-pipeline scan can project per-record inside a scan-filter
    /// closure (predicate evaluation against a full row) without batching.
    fn project_one_record(
        record: &ProximaRecord,
        table_schema: &CatalogTableSchema,
        selected_columns: &[CatalogColumn],
    ) -> Result<Vec<ProximaValue>> {
        let primary_key = table_schema.primary_key.first().map(String::as_str);
        selected_columns
            .iter()
            .map(|column| {
                Self::record_column_value_for_select(record, column, primary_key, table_schema)
            })
            .collect()
    }

    fn record_column_value_for_select(
        record: &ProximaRecord,
        column: &CatalogColumn,
        primary_key: Option<&str>,
        table_schema: &CatalogTableSchema,
    ) -> Result<ProximaValue> {
        if let Some(value) = collection_columns::read(record, column, table_schema) {
            return Ok(value);
        }
        if let Some(proximadb_records::ProximaTreeNode::Value(value)) =
            record.props.get(&column.name)
        {
            return Ok(value.clone());
        }
        if primary_key.is_some_and(|primary_key| column.name == primary_key) {
            return Self::primary_key_string_to_proxima_value(
                &column.name,
                &record.oid,
                table_schema,
            );
        }
        if let Some(embedding) = unnamed_vector(record, column, &table_schema.columns) {
            return Ok(ProximaValue::DenseVector(embedding.values.to_fp32_owned()));
        }
        Ok(ProximaValue::Null)
    }

    /// Evaluate simple catalog-shaped predicates against a canonical record.
    pub fn record_matches_select_predicates(
        record: &ProximaRecord,
        predicates: &[RelationalSelectPredicate],
        table_schema: &CatalogTableSchema,
    ) -> bool {
        predicates
            .iter()
            .all(|predicate| Self::eval_predicate_leaf(record, predicate, table_schema))
    }

    /// Evaluate a single catalog-resolved leaf predicate against a record
    /// (catalog-type-aware comparison, PK resolved via `record.oid`). Shared by
    /// the flat SELECT matcher and the UPDATE/DELETE predicate tree.
    fn eval_predicate_leaf(
        record: &ProximaRecord,
        predicate: &RelationalSelectPredicate,
        table_schema: &CatalogTableSchema,
    ) -> bool {
        Self::condition_holds(
            Self::record_column_value_for_predicate(record, &predicate.column, table_schema),
            &predicate.condition,
        )
    }

    /// Whether a cell, as a predicate compares it, satisfies a condition.
    fn condition_holds(
        cell: Option<std::borrow::Cow<'_, ProximaValue>>,
        condition: &RelationalSelectPredicateCondition<ProximaValue>,
    ) -> bool {
        // A NULL column value is `None`: unknown, which no comparison, IN or
        // LIKE answers true — negated or not — and which `IS NULL` names.
        let Some(value) = cell else {
            return matches!(
                condition,
                RelationalSelectPredicateCondition::IsNull { negated: false }
            );
        };
        match condition {
            RelationalSelectPredicateCondition::IsNull { negated } => *negated,
            RelationalSelectPredicateCondition::Comparison { operator, literal } => {
                order_within_kind(&value, literal)
                    .is_some_and(|ordering| operator_accepts(*operator, ordering))
            }
            // `x IN (…, NULL)` is true only through its other values, and
            // `x NOT IN (…, NULL)` is never true: both are settled where the
            // predicate tree is built, so a leaf's list holds values only.
            RelationalSelectPredicateCondition::In { literals, negated } => {
                // Every literal has the kind of the column, so a stored value
                // of another kind has no answer to either form.
                let orders: Option<Vec<_>> = literals
                    .iter()
                    .map(|literal| order_within_kind(&value, literal))
                    .collect();
                orders.is_some_and(|orders| {
                    orders.iter().any(|ordering| ordering.is_eq()) != *negated
                })
            }
            // A NULL pattern never reaches a leaf (the tree lowers it to an
            // empty OR), and LIKE is refused on every column but a text one.
            RelationalSelectPredicateCondition::Like { pattern, negated } => {
                matches!(value.as_ref(), ProximaValue::String(text)
                    if pattern.matches(text) != *negated)
            }
        }
    }

    /// Recursively evaluate a boolean predicate tree against a record.
    fn eval_predicate_tree(
        record: &ProximaRecord,
        tree: &RelationalPredicateTree,
        table_schema: &CatalogTableSchema,
    ) -> bool {
        Self::tree_holds(tree, &|predicate| {
            Self::eval_predicate_leaf(record, predicate, table_schema)
        })
    }

    fn tree_holds(
        tree: &RelationalPredicateTree,
        leaf: &impl Fn(&RelationalSelectPredicate) -> bool,
    ) -> bool {
        match tree {
            RelationalPredicateTree::Leaf(predicate) => leaf(predicate),
            RelationalPredicateTree::And(children) => {
                children.iter().all(|child| Self::tree_holds(child, leaf))
            }
            RelationalPredicateTree::Or(children) => {
                children.iter().any(|child| Self::tree_holds(child, leaf))
            }
        }
    }

    /// Resolve and evaluate syntax-level predicate inputs for tests and simple
    /// read adapters that already have a catalog schema.
    pub fn record_matches_select_predicate_inputs(
        record: &ProximaRecord,
        table_schema: &CatalogTableSchema,
        predicates: &[RelationalSelectPredicateInput],
    ) -> Result<bool> {
        let predicates = Self::resolve_select_predicates(table_schema, predicates)?;
        Ok(Self::record_matches_select_predicates(
            record,
            &predicates,
            table_schema,
        ))
    }

    /// A record's cell as a predicate compares it, or `None` for a NULL — an
    /// absent column or a NULL value — which no scalar predicate answers true
    /// and `IS NULL` names. The empty string is a value like any other.
    ///
    /// A primary key lives in the record's `oid` as text, and a UUID is stored
    /// as text: both are read as their column's literals are. Text the column's
    /// type does not read stays text, which compares with no value of the type.
    fn record_column_value_for_predicate<'a>(
        record: &'a ProximaRecord,
        column: &CatalogColumn,
        table_schema: &CatalogTableSchema,
    ) -> Option<std::borrow::Cow<'a, ProximaValue>> {
        use std::borrow::Cow;

        if let Some(value) = collection_columns::read(record, column, table_schema) {
            return (!matches!(value, ProximaValue::Null))
                .then(|| Self::typed_cell(Cow::Owned(value), column));
        }
        let stored = match record.props.get(&column.name) {
            Some(ProximaTreeNode::Value(ProximaValue::Null)) => return None,
            Some(ProximaTreeNode::Value(value)) => Cow::Borrowed(value),
            _ if table_schema.primary_key.first() == Some(&column.name) => {
                Cow::Owned(ProximaValue::String(record.oid.clone()))
            }
            _ => return None,
        };
        Some(Self::typed_cell(stored, column))
    }

    /// A stored cell in its column's type (see
    /// [`Self::record_column_value_for_predicate`]).
    fn typed_cell<'a>(
        stored: std::borrow::Cow<'a, ProximaValue>,
        column: &CatalogColumn,
    ) -> std::borrow::Cow<'a, ProximaValue> {
        // A collection's record may hold a value of another kind than its
        // column declares, as REST received it: `5` in a text field, `1` in a
        // boolean one. SQL shows the text of it, and that is what compares.
        let text = match (&column.data_type, stored.as_ref()) {
            (ProximaType::String, ProximaValue::String(_))
            | (ProximaType::Boolean, ProximaValue::Boolean(_)) => return stored,
            (_, ProximaValue::String(text)) => text.clone(),
            (ProximaType::String | ProximaType::Boolean, other) => match other {
                ProximaValue::Float32(value) => float4_text(*value),
                ProximaValue::Float64(value) => float8_text(*value),
                other => proxima_value_to_unique_text(other),
            },
            _ => return stored,
        };
        if matches!(column.data_type, ProximaType::String) {
            return std::borrow::Cow::Owned(ProximaValue::String(text));
        }
        let literal = SqlValueLiteral::String(text);
        Self::comparison_value(column, "=", &literal).map_or(stored, std::borrow::Cow::Owned)
    }

    /// The value `literal` has where it is compared with `column`, by the
    /// rules PostgreSQL resolves `column operator literal` with: a quoted
    /// string is read by the column type's input function, and any other
    /// literal keeps its own type, for which an operator exists (`integer =
    /// numeric`) or does not (42883). Read once, where the predicate is
    /// resolved, so a literal the type cannot read is refused before any row
    /// is.
    fn comparison_value(
        column: &CatalogColumn,
        operator: &str,
        literal: &SqlValueLiteral,
    ) -> Result<ProximaValue> {
        use proximadb_data_model::TimeUnit::Microsecond;

        let no_operator = || {
            undefined_operator(
                &pg_type_name(&column.data_type),
                operator,
                &literal_type_name(literal),
            )
        };
        let invalid_text = |text: &str| -> anyhow::Error {
            RelationalConstraintViolation::new(
                RelationalConstraintKind::InvalidTextRepresentation,
                format!(
                    "invalid input syntax for type {}: \"{text}\"",
                    pg_type_name(&column.data_type)
                ),
            )
            .into()
        };
        // The operator is chosen by the two types, before any value is read.
        if literal_type(literal).is_some_and(|ty| !types_compare(&ty, &column.data_type)) {
            return Err(no_operator());
        }
        // Text its type or, untyped, the column's type reads.
        let read_as = match literal {
            SqlValueLiteral::Typed { data_type, text } => Some((data_type, text)),
            SqlValueLiteral::String(text) => Some((&column.data_type, text)),
            _ => None,
        };
        if let Some((data_type, text)) = read_as {
            if let Some(value) = input_text::temporal_microseconds(data_type, text) {
                let value = value?;
                return Ok(match data_type {
                    ProximaType::Date => ProximaValue::Date(i32::try_from(
                        value.div_euclid(input_text::DAY_MICROSECONDS),
                    )?),
                    ProximaType::Time(_) => ProximaValue::Time(value, Microsecond),
                    ProximaType::Timestamp(_) => ProximaValue::Timestamp(value, Microsecond),
                    _ => ProximaValue::TimestampTz(value, Microsecond),
                });
            }
            return match &column.data_type {
                ProximaType::String => Ok(ProximaValue::String(text.clone())),
                ProximaType::Boolean => pg_boolean_input(text)
                    .map(ProximaValue::Boolean)
                    .ok_or_else(|| invalid_text(text)),
                ProximaType::Int8
                | ProximaType::Int16
                | ProximaType::Int32
                | ProximaType::Int64 => {
                    Self::integer_input(text, &column.data_type).map(ProximaValue::Int64)
                }
                ProximaType::Float32 | ProximaType::Float64 => {
                    Self::literal_to_column_float(literal, &column.data_type)
                }
                ProximaType::Decimal { .. } => {
                    let number = pg_trim_space(text);
                    DecimalRef::parse(number)
                        .map(|_| ProximaValue::Decimal(number.to_string()))
                        .ok_or_else(|| invalid_text(text))
                }
                ProximaType::Uuid => proximadb_data_model::parse_uuid_text(text)
                    .map(ProximaValue::Uuid)
                    .ok_or_else(|| invalid_text(text)),
                ProximaType::Json
                    if column.properties.get("json_encoding").map(String::as_str)
                        != Some("jsonb") =>
                {
                    Err(undefined_operator("json", operator, "unknown"))
                }
                _ => Err(RelationalConstraintViolation::new(
                    RelationalConstraintKind::FeatureNotSupported,
                    format!(
                        "comparing column \"{}\" with a constant is not supported",
                        column.name
                    ),
                )
                .into()),
            };
        }
        let float_column = matches!(
            column.data_type,
            ProximaType::Float32 | ProximaType::Float64
        );
        match literal {
            SqlValueLiteral::Text(text) => Ok(ProximaValue::String(text.clone())),
            SqlValueLiteral::Boolean(value) => Ok(ProximaValue::Boolean(*value)),
            // A number against a float column is a double: one no double
            // holds is refused (`f < 1e400` was true of every row).
            SqlValueLiteral::Integer(_) | SqlValueLiteral::NumericText(_) if float_column => {
                Self::literal_to_column_float(literal, &ProximaType::Float64)
            }
            // A float is compared as a double, whatever number the column is.
            SqlValueLiteral::Float32(value) => Ok(ProximaValue::Float64(f64::from(*value))),
            SqlValueLiteral::Float(value) => Ok(ProximaValue::Float64(*value)),
            // Exact against an integer or a NUMERIC column. An integer against a
            // NUMERIC one is a NUMERIC, as PostgreSQL promotes it: the column
            // may store it as `3.00`, which no key or index probe for `3` finds.
            SqlValueLiteral::Integer(value)
                if matches!(column.data_type, ProximaType::Decimal { .. }) =>
            {
                Ok(ProximaValue::Decimal(value.to_string()))
            }
            SqlValueLiteral::Integer(value) => Ok(ProximaValue::Int64(*value)),
            // A WHERE's number arrives as its token: `7` is an integer, so
            // `id = 7` is a key lookup and no scan.
            SqlValueLiteral::NumericText(text) => Ok(text
                .parse()
                .ok()
                .filter(|_| !matches!(column.data_type, ProximaType::Decimal { .. }))
                .map_or_else(|| ProximaValue::Decimal(text.clone()), ProximaValue::Int64)),
            _ => Err(anyhow!("Unsupported value type in a comparison")),
        }
    }

    /// [`Self::comparison_value`], or `None` for a NULL the operator takes.
    fn comparison_operand(
        column: &CatalogColumn,
        operator: &str,
        literal: &SqlValueLiteral,
    ) -> Result<Option<ProximaValue>> {
        match literal {
            SqlValueLiteral::Null => Ok(None),
            SqlValueLiteral::TypedNull(ty) if types_compare(ty, &column.data_type) => Ok(None),
            _ => Self::comparison_value(column, operator, literal).map(Some),
        }
    }

    /// The values of an `IN` list. PostgreSQL gives a list of two or more one
    /// type, the highest of its elements' and the column's, and reads each
    /// element as that: in `r IN (0.1, 0.5)` on a REAL column `0.1` is the
    /// real, where `r = 0.1` compares doubles. A list of types that do not
    /// compare is an `=` each, one of which has no operator.
    fn list_operands(
        column: &CatalogColumn,
        literals: &[SqlValueLiteral],
    ) -> Result<Vec<Option<ProximaValue>>> {
        let stated: Vec<ProximaType> = literals.iter().filter_map(literal_type).collect();
        let highest = |rank: fn(&ProximaType) -> Option<u8>| {
            let types = || stated.iter().chain([&column.data_type]);
            types()
                .all(|ty| rank(ty).is_some())
                .then(|| types().max_by_key(|ty| rank(ty)).cloned())
                .flatten()
        };
        let common = (literals.len() > 1)
            .then(|| highest(number_rank).or_else(|| highest(instant_rank)))
            .flatten();
        let Some(common) = common else {
            return literals
                .iter()
                .map(|literal| Self::comparison_operand(column, "=", literal))
                .collect();
        };
        let list = CatalogColumn {
            data_type: common,
            ..column.clone()
        };
        literals
            .iter()
            .map(|literal| {
                Ok(match (&list.data_type, literal) {
                    (_, SqlValueLiteral::Null | SqlValueLiteral::TypedNull(_)) => None,
                    (ProximaType::Float32, _) => {
                        match Self::literal_to_column_float(literal, &list.data_type)? {
                            ProximaValue::Float32(real) => {
                                Some(ProximaValue::Float64(f64::from(real)))
                            }
                            value => Some(value),
                        }
                    }
                    // Untyped text is read as the list's type, not the column's.
                    (_, SqlValueLiteral::String(_)) => {
                        Some(Self::comparison_value(&list, "=", literal)?)
                    }
                    (ProximaType::Float64, _) => {
                        Some(Self::literal_to_column_float(literal, &list.data_type)?)
                    }
                    _ => Some(Self::comparison_value(column, "=", literal)?),
                })
            })
            .collect()
    }

    /// Text read by an integer type's input function: 22P02 for text that is
    /// not an integer, 22003 past the type's width.
    fn integer_input(text: &str, data_type: &ProximaType) -> Result<i64> {
        let (min, max) = match data_type {
            ProximaType::Int8 | ProximaType::Int16 => (i64::from(i16::MIN), i64::from(i16::MAX)),
            ProximaType::Int32 => (i64::from(i32::MIN), i64::from(i32::MAX)),
            _ => (i64::MIN, i64::MAX),
        };
        let name = pg_type_name(data_type);
        let (kind, message) = match pg_integer_input(text) {
            IntegerInput::Value(value) if (min..=max).contains(&value) => return Ok(value),
            IntegerInput::Value(_) | IntegerInput::OutOfRange => (
                RelationalConstraintKind::NumericValueOutOfRange,
                format!("value \"{text}\" is out of range for type {name}"),
            ),
            IntegerInput::Invalid => (
                RelationalConstraintKind::InvalidTextRepresentation,
                format!("invalid input syntax for type {name}: \"{text}\""),
            ),
        };
        Err(RelationalConstraintViolation::new(kind, message).into())
    }

    /// The one value a column equal to `value` stores, for the kinds that have
    /// one: `None` where equal values are stored in several forms (a NUMERIC's
    /// scale, the unit of a time) or in none (`1.5` in an integer column). A
    /// key or an index is probed only by it.
    fn stored_form(value: &ProximaValue) -> Option<ProximaValue> {
        match value {
            ProximaValue::Int64(_) | ProximaValue::String(_) | ProximaValue::Boolean(_) => {
                Some(value.clone())
            }
            ProximaValue::Uuid(bytes) => {
                Some(ProximaValue::String(proximadb_data_model::uuid_text(bytes)))
            }
            _ => None,
        }
    }

    /// The text a stored value is keyed by in a record's `oid`.
    fn key_text(value: &ProximaValue) -> Option<String> {
        proximadb_catalog::relational::encode_primary_key_tuple(std::slice::from_ref(value)).ok()
    }

    /// [`Self::stored_form`] of each value a WHERE's `=` or `IN` accepts, or
    /// `None` when one has none. A literal the column cannot read probes
    /// nothing here: the predicate tree refuses it.
    fn probe_values(
        column: &CatalogColumn,
        literals: &[SqlValueLiteral],
    ) -> Option<Vec<ProximaValue>> {
        Self::list_operands(column, literals)
            .ok()?
            .iter()
            .flatten()
            .map(Self::stored_form)
            .collect()
    }

    async fn resolve_table_write_source_metadata(
        &self,
        plan: &CopyIntoPlan,
        tenant: Option<&str>,
    ) -> Result<Option<(CatalogTableSchema, CatalogTableStatistics)>> {
        let ReadSource::CatalogTable { table, .. } = &plan.source else {
            return Ok(None);
        };

        let source_table_name = table.qualified_name();
        // Resolve the SELECT source within the tenant scope (TD-064/TD-113) so a
        // tenant reads its own source table, not the default namespace's.
        let (catalog, table_id) = self
            .catalog_manager
            .resolve_table_scoped(&source_table_name, tenant)
            .await?;
        if !catalog.table_exists(&table_id).await? {
            return Err(anyhow!("Table '{source_table_name}' does not exist"));
        }

        let schema = catalog.get_table(&table_id).await?;
        let stats = catalog.get_statistics(&table_id).await.unwrap_or_default();
        Ok(Some((schema, stats)))
    }

    /// Execute INSERT statement
    async fn execute_insert(
        &self,
        table_name: &str,
        columns: &[String],
        values: Vec<Vec<SqlValueLiteral>>,
        tenant_context: Option<&TenantContext>,
        capture_returned: bool,
    ) -> Result<DmlResult> {
        let (catalog, table_id) = self
            .resolve_existing_table(table_name, tenant_context)
            .await?;

        // Get table schema for column mapping
        let table_schema = catalog.get_table(&table_id).await?;
        Self::ensure_writable_layout(&table_schema)?;
        let dml_lock_guard = self
            .acquire_table_dml_lock(&table_id, tenant_context, LockIntent::Write)
            .await?;
        // TD-110 S1: non-reentrant in-process operation lock for this table,
        // held for the whole INSERT. Pairs with the same lock a cascading
        // parent DELETE takes on its child set, so a child INSERT concurrent
        // with a parent DELETE serializes (blocks) rather than orphaning.
        let _op_lock = self.op_lock(&table_id).await?;
        let (write_intent, write_lane_decision) = Self::route_row_dml_write_intent(
            &table_schema,
            WriteOperationKind::Insert,
            values.len(),
        );
        Self::trace_row_dml_write_lane(&write_intent, &write_lane_decision);

        // Compute per-column null counts before consuming values (for T8 column stats).
        let null_counts_per_column: Vec<u64> = (0..columns.len())
            .map(|idx| {
                values
                    .iter()
                    .filter(|row| {
                        row.get(idx)
                            .is_none_or(|v| matches!(v, SqlValueLiteral::Null))
                    })
                    .count() as u64
            })
            .collect();

        // Convert SQL literals into canonical ProximaRecord envelopes.
        let mut records = Vec::new();
        let mut inserted_ids = Vec::new();

        for row in values {
            let record = Self::build_mutation_record(
                columns,
                &row,
                &table_schema,
                RelationalMutationKind::Insert,
            )?;
            inserted_ids.push(record.oid.clone());
            records.push(record);
        }

        // TD-110 / TD-DML-1: PRIMARY KEY (fenced CKS claim or point probe),
        // secondary UNIQUE and FOREIGN KEY — the ONE enforcement sequence every
        // row-producing DML shares (UPSERT runs the same one). CHECK / NOT NULL /
        // types were already enforced row-locally by `CatalogRow::validate`.
        let pk_claims = self
            .enforce_row_write_constraints(
                &table_schema,
                &table_id,
                &records,
                RowWriteConstraintMode::Insert,
                tenant_context,
            )
            .await?;

        // Compute per-column min/max and NDV from the canonical record props before moving records
        // into mutations. Only orderable types (String, integers) tracked for min/max; floats and
        // booleans are additionally included in the NDV pass.
        let column_minmax = Self::compute_column_minmax_from_records(&records);
        let column_ndv = Self::compute_column_ndv_from_records(&records);

        // Insert canonical records through the table-record boundary. The current
        // implementation may adapt to legacy vector paths behind that trait.
        let num_records = records.len();
        // RETURNING describes the rows as stored: taken before the records
        // move into mutations, and only when a clause asks for them.
        let returned_records = capture_returned.then(|| records.clone());
        let mutations = records
            .into_iter()
            .map(|record| TableRecordMutation::new(TableRecordMutationKind::Insert, record))
            .collect::<Vec<_>>();
        // PK claims are released when the store says nothing became durable:
        // a store-reported rejection (`Ok(!success)`) or an `Err` marked
        // `RejectedBeforeAppend` (validation / health / pre-append reads). Any
        // other `Err` may follow a durable WAL append (e.g. the memtable-full
        // bail), so the claim is kept (fail closed) — and reconciled lazily on
        // the next claim of the key, or by the startup sweep, once the durable
        // log provably lacks the row.
        let batch_result = match self
            .write_record_mutations(&table_schema, mutations, tenant_context)
            .await
        {
            Ok(batch_result) => batch_result,
            Err(error) => {
                if crate::services::record_store::is_rejected_before_append(&error) {
                    self.release_pk_claims(&table_schema, &pk_claims).await;
                }
                return Err(error);
            }
        };
        if !batch_result.success {
            self.release_pk_claims(&table_schema, &pk_claims).await;
            let detail = batch_result
                .errors
                .first()
                .cloned()
                .unwrap_or_else(|| "unknown error".to_string());
            // A store-level key conflict is a duplicate primary key: keep it typed
            // so every surface reports 23505, even if a pre-check missed it.
            if let Some(conflict) = batch_result.key_conflict() {
                return Err(conflict.into());
            }
            return Err(anyhow!("Insert failed: {detail}"));
        }

        info!(
            table = %table_name,
            rows = num_records,
            "Inserted rows"
        );

        // One statement, one statistics commit: every family this write moved.
        let stats_tenant = tenant_context.map(|t| t.tenant_id.as_str());
        let statistics_delta = StatisticsDelta {
            row_delta: num_records as i64,
            null_counts: columns
                .iter()
                .cloned()
                .zip(null_counts_per_column)
                .filter(|(_, nulls)| *nulls > 0)
                .collect(),
            column_minmax,
            column_ndv,
        };
        self.apply_statistics_delta(table_name, stats_tenant, statistics_delta)
            .await;

        let result =
            DmlResult::success(num_records as u64, format!("Inserted {} rows", num_records))
                .with_inserted_ids(inserted_ids)
                .with_returned_records(returned_records.unwrap_or_default());
        self.finish_dml_guards(dml_lock_guard).await;
        Ok(result)
    }

    /// Execute UPDATE statement
    ///
    /// Note: UPDATE operations require full table scan with WHERE clause evaluation.
    /// For vector databases, updates are typically done by delete + insert.
    async fn execute_update(
        &self,
        table_name: &str,
        assignments: Vec<(String, SqlValueLiteral)>,
        where_clause: Option<WhereClause>,
        tenant_context: Option<&TenantContext>,
        capture_returned: bool,
    ) -> Result<DmlResult> {
        let (catalog, table_id, table_schema) = self
            .resolve_writable_table(table_name, tenant_context)
            .await?;
        // PostgreSQL validates the SET expressions at plan time, before the
        // WHERE is known to match anything: a value outside the column's type
        // is 22003 even when no row would change. NULL keeps its own
        // nullability check below (per row); a column reference is value-ized
        // per row as well.
        for (column, value) in &assignments {
            if matches!(value, SqlValueLiteral::Null | SqlValueLiteral::Column(_)) {
                continue;
            }
            let value = Self::effective_insert_literal(column, value, &table_schema)?;
            Self::literal_to_proxima_value_for_column(column, &value, &table_schema)?;
        }
        let dml_lock_guard = self
            .acquire_table_dml_lock(&table_id, tenant_context, LockIntent::Write)
            .await?;
        // TD-RELIDEQ-2: hold the children that reference an assigned column
        // through a UNIQUE set (TD-110 S1 op-lock with the target, sorted).
        let assigned: Vec<String> = assignments
            .iter()
            .map(|(column, _)| column.clone())
            .collect();
        let (referencing_children, _op_locks, child_dml_locks) = self
            .lock_unique_referencing_children(
                &catalog,
                &table_id,
                &table_schema,
                &assigned,
                tenant_context,
            )
            .await?;
        let ids_to_update = if let Some(ref wc) = where_clause {
            self.resolve_matching_ids(&table_schema, &table_id.name, wc, tenant_context)
                .await?
        } else {
            return Err(anyhow!("UPDATE without WHERE clause is not allowed"));
        };
        if ids_to_update.is_empty() {
            self.finish_dml_guards(dml_lock_guard.into_iter().chain(child_dml_locks))
                .await;
            return Ok(DmlResult::success(0, "No rows matched WHERE clause"));
        }
        let (write_intent, write_lane_decision) = Self::route_row_dml_write_intent(
            &table_schema,
            WriteOperationKind::Update,
            ids_to_update.len(),
        );
        Self::trace_row_dml_write_lane(&write_intent, &write_lane_decision);
        Self::validate_update_assignments(&assignments, &table_schema)?;

        let mut records = Vec::new();
        let mut old_rows = Vec::new();
        let mut warnings = Vec::new();
        for record_id in &ids_to_update {
            // TD-DML-3: the full envelope (TTL, every vector column) where the
            // store serves one; a dead row is not updated (mandate #16a).
            let RowState::Live(existing) = self
                .row_state(&table_schema, &table_id, record_id, tenant_context)
                .await?
            else {
                warnings.push(format!(
                    "Record '{}' was not found in table '{}'",
                    record_id, table_schema.name
                ));
                continue;
            };

            if !referencing_children.is_empty() {
                old_rows.push(Self::existing_row_record(existing.clone()));
            }
            records.push(self.build_updated_proxima_record(
                existing,
                &assignments,
                &table_schema,
            )?);
        }

        if records.is_empty() {
            self.finish_dml_guards(dml_lock_guard.into_iter().chain(child_dml_locks))
                .await;
            return Ok(DmlResult::success(0, "No rows matched WHERE clause"));
        }

        // TD-110: enforce non-PK UNIQUE constraints on UPDATE. The rows' NEW
        // values must not collide with OTHER rows (or each other). The updated
        // rows are excluded so a row keeping or vacating its own unique value is
        // not flagged as a self-conflict. (PK is immutable on UPDATE — rejected by
        // validate_update_assignments — so only non-PK UNIQUE sets apply here.)
        // TD-RELIDEQ-2: only a declared single-column key is read from the oid.
        let primary_key = crate::services::record_store::schema_oid_key_column(&table_schema);
        let candidate_sets =
            Self::build_unique_candidate_sets(&table_schema, &records, primary_key.as_deref())?;
        if !candidate_sets.is_empty() {
            let exclude_oids: std::collections::HashSet<String> =
                records.iter().map(|record| record.oid.clone()).collect();
            if let Some(conflict) = self
                .record_store
                .check_unique_conflict(
                    &table_schema,
                    &table_id.name,
                    primary_key.as_deref(),
                    &candidate_sets,
                    &exclude_oids,
                    tenant_context,
                )
                .await?
            {
                return Err(Self::unique_violation(&table_schema, &conflict));
            }
        }

        // TD-110: an UPDATE may change a FOREIGN KEY column — re-verify references.
        self.enforce_foreign_keys(&table_schema, &records, tenant_context)
            .await?;
        // TD-RELIDEQ-2: … and may change a value children reference.
        self.enforce_update_referential_actions(
            &table_schema,
            &referencing_children,
            &old_rows,
            &records,
            tenant_context,
        )
        .await?;

        let updated_count = records.len();
        // RETURNING describes the NEW image of each updated row.
        let returned_records = capture_returned.then(|| records.clone());
        let mutations = records
            .into_iter()
            .map(|record| TableRecordMutation::new(TableRecordMutationKind::Update, record))
            .collect::<Vec<_>>();
        let batch_result = self
            .write_record_mutations(&table_schema, mutations, tenant_context)
            .await?;
        if !batch_result.success {
            return Err(anyhow!(
                "Update failed: {}",
                batch_result
                    .errors
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "unknown error".to_string())
            ));
        }

        info!(
            table = %table_name,
            rows = updated_count,
            "Updated rows"
        );

        let mut result = DmlResult::success(
            updated_count as u64,
            format!("Updated {} rows", updated_count),
        );
        result.warnings = warnings;
        result.returned_records = returned_records.unwrap_or_default();
        self.finish_dml_guards(dml_lock_guard.into_iter().chain(child_dml_locks))
            .await;
        Ok(result)
    }

    /// Resolve `table_name` in the caller's tenant scope, load its schema and
    /// refuse a layout that cannot be written: the prologue UPDATE and DELETE
    /// share.
    async fn resolve_writable_table(
        &self,
        table_name: &str,
        tenant_context: Option<&TenantContext>,
    ) -> Result<(
        Arc<dyn proximadb_catalog::Catalog>,
        TableIdentifier,
        CatalogTableSchema,
    )> {
        let (catalog, table_id) = self
            .resolve_existing_table(table_name, tenant_context)
            .await?;

        let table_schema = catalog.get_table(&table_id).await?;
        Self::ensure_writable_layout(&table_schema)?;
        Ok((catalog, table_id, table_schema))
    }

    /// Execute DELETE statement
    ///
    /// Note: DELETE by ID is the primary supported operation.
    /// Resolve `table_name` in the caller's tenant scope, failing when the table
    /// does not exist.
    async fn resolve_existing_table(
        &self,
        table_name: &str,
        tenant_context: Option<&TenantContext>,
    ) -> Result<(Arc<dyn proximadb_catalog::Catalog>, TableIdentifier)> {
        let (catalog, table_id) = self
            .catalog_manager
            .resolve_table_scoped(table_name, tenant_context.map(|t| t.tenant_id.as_str()))
            .await?;
        if !catalog.table_exists(&table_id).await? {
            return Err(anyhow!("Table '{table_name}' does not exist"));
        }
        Ok((catalog, table_id))
    }

    /// Whether the live incremental delete publisher is armed (default OFF;
    /// the fence contract's activation rung). Unset ⇒ the delete is a pure
    /// WAL delete and the published view goes stale until the next full
    /// publication, exactly as before the writer slice.
    fn live_delete_publisher_enabled() -> bool {
        std::env::var_os("PROXIMADB_LIVE_DELETE_PUBLISHER").is_some_and(|v| {
            matches!(
                v.to_string_lossy().trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
    }

    /// TD-USUB-10 3c — the fence contract's phase 3: publish a deletion-vector
    /// successor for the oids a DELETE just tombstoned. Best-effort-with-
    /// accounting per the contract (docs/12-design/PUBLICATION_WAL_VISIBILITY_FENCE_2026_10_27.adoc): phase 2 (the
    /// WAL write) has already committed when this runs, so a failure here
    /// leaves the fence gap open (WAL dead, published stale) — it is logged
    /// and counted, never returned as a delete error. Synchronous phase 3
    /// (the lock-lifetime choice the slice states).
    ///
    /// In a transaction fork nothing is durable yet, so the rows are queued for
    /// [`Self::publish_deferred_live_deletes`], together with what earlier
    /// statements deleted from the table: a publication is refused when the
    /// table changed in a row that it does not publish.
    async fn publish_live_deletes(
        &self,
        table_id: &TableIdentifier,
        table_name: &str,
        deleted_oids: &[String],
        tenant_id: Option<&str>,
        max_tombstone_lsn: Option<u64>,
    ) {
        if deleted_oids.is_empty() || !Self::live_delete_publisher_enabled() {
            return;
        }
        if let Some(queue) = &self.deferred_live_deletes {
            let mut queue = queue.lock();
            match queue.iter_mut().find(|queued| {
                queued.table_id == *table_id && queued.tenant.as_deref() == tenant_id
            }) {
                Some(queued) => queued.oids.extend_from_slice(deleted_oids),
                None => queue.push(DeferredLiveDelete {
                    table_id: table_id.clone(),
                    table: table_name.to_string(),
                    tenant: tenant_id.map(str::to_string),
                    oids: deleted_oids.to_vec(),
                }),
            }
            return;
        }
        Self::settle_live_delete_publication(
            table_name,
            self.publish_live_deletes_inner(table_name, deleted_oids, tenant_id, max_tombstone_lsn),
        )
        .await;
    }

    /// Run a publication whose rows are already durable: an error or a panic in
    /// it is logged and counted, and never reaches the write it follows.
    /// Returns whether it succeeded.
    async fn settle_live_delete_publication(
        table_name: &str,
        publication: impl std::future::Future<Output = anyhow::Result<()>>,
    ) -> bool {
        use futures::FutureExt as _;
        let result = std::panic::AssertUnwindSafe(publication)
            .catch_unwind()
            .await
            .unwrap_or_else(|_| Err(anyhow!("the publisher panicked")));
        if let Err(e) = &result {
            if let Some(counter) = LIVE_DELETE_PUBLISH_FAILURES.as_ref() {
                counter.inc();
            }
            warn!(
                table = %table_name,
                "live-delete publication refused (the WAL delete stands; the fence gap stays open until the next publication): {e:#}"
            );
        }
        result.is_ok()
    }

    async fn publish_live_deletes_inner(
        &self,
        table_name: &str,
        deleted_oids: &[String],
        tenant_id: Option<&str>,
        max_tombstone_lsn: Option<u64>,
    ) -> anyhow::Result<()> {
        use crate::query::execution::olap_delta_merge::OlapDeltaSource as _;
        use proximadb_iceberg_engine::IcebergObjectStoreBridge;
        use proximadb_iceberg_engine::deletion_vector::PositionDeletes;
        use proximadb_storage_common::object_store_bridge::ObjectStoreBridge as _;

        // COST (stated per the co-design mandate, and the contract): a live
        // delete reads the ENTIRE __proxima_oid column of every published
        // file and decodes every parent vector — O(published oid bytes) of
        // I/O, synchronously under the DML locks. The footer/sidecar index
        // (TD-FPRUNE-1 pattern) is the follow-up that removes it.
        let (catalog, table_id) = self
            .catalog_manager
            .resolve_table_scoped(table_name, tenant_id)
            .await
            .map_err(|e| anyhow!("live delete: resolving the table: {e}"))?;
        let table = catalog
            .get_table(&table_id)
            .await
            .map_err(|e| anyhow!("live delete: catalog read: {e}"))?;
        let Some(layout) = table
            .storage_layouts
            .iter()
            .find(|l| l.name == "parquet-snapshot")
        else {
            return Ok(()); // no published layout: a pure WAL delete
        };
        // The layout location is the DATA directory ({table_root}/data); the
        // engine's metadata log and every working consumer live at the TABLE
        // ROOT (round-1 review caught the no-op: a bridge rooted at the data
        // dir with a full-URL key finds nothing).
        let data_location = layout
            .location
            .clone()
            .ok_or_else(|| anyhow!("the published layout has no location"))?;
        let Some(table_root) = data_location
            .trim_end_matches('/')
            .strip_suffix("/data")
            .map(str::to_string)
        else {
            return Ok(()); // not a parquet-snapshot location shape
        };
        let bridge = IcebergObjectStoreBridge::from_url(&table_root)
            .map_err(|e| anyhow!("live delete: opening the bridge: {e}"))?;
        // Bridge-relative, matching engine_metadata_at_root / every consumer.
        let metadata_prefix = "metadata".to_string();

        // The recorded fence LSN must sit at or above EVERY published
        // tombstone (the contract's load-bearing rule). A fresh capture
        // ALONE does not guarantee that (round-4 review, MAJOR-1): the
        // capture subtracts the STORE-GLOBAL inflight floor, which a
        // concurrent write on ANY other table can lower below this table's
        // just-applied tombstones — recording that would durably refuse
        // every OLAP read (nonempty delta against the DV base). The clamp
        // uses the batch's max durable LSN, the contract's sanctioned
        // alternative; both bounds are at or below the WAL head, and the
        // completeness precondition below keeps the base a complete state
        // at the max of them.
        // Round-5 triage (finding 1): a missing max-LSN binding must REFUSE,
        // not silently degrade the clamp — `unwrap_or(0)` would re-open the
        // round-4 harm (recording below the tombstones) whenever the
        // appender skipped the LSN association (count mismatch) or a store
        // forgets to bind it. Unreachable on the production wiring (the
        // WAL-backed store always binds; count mismatches poison the store),
        // but the refusal is cheap and the failure mode it prevents is the
        // worst class.
        let max_tombstone_lsn = max_tombstone_lsn.ok_or_else(|| {
            anyhow!(
                "live delete: the tombstone batch reported no LSN binding; cannot \
                 prove a fence LSN at or above the published tombstones; leaving \
                 the fence gap open"
            )
        })?;
        let fence_lsn = self
            .record_store
            .capture_snapshot_lsn(table_name)
            .await
            .map_err(|e| anyhow!("live delete: capturing the fence LSN: {e}"))?
            .lsn
            .max(max_tombstone_lsn);

        // The fence: the publish lock FIRST (the parent read and the commit
        // both inside it — round-1 review: reading the parent outside the
        // lock makes CAS loss the common case), one bounded retry on a lost
        // race (re-read the parent, re-map: positions are file-relative and
        // the file set is parent-dependent).
        let _guard = materialize_stream::publish_lock(&table_id).await;
        for _attempt in 0..2 {
            let Some(parent) = bridge
                .latest_metadata_version(&metadata_prefix)
                .await
                .map_err(|e| anyhow!("live delete: latest version: {e}"))?
            else {
                return Ok(()); // nothing published yet: nothing to fence
            };
            // The parent's own table-uuid and location: the successor must
            // carry them VERBATIM (a re-derived uuid diverges from the log —
            // round-1 review's spec-violation finding).
            let parent_json_bytes = bridge
                .read_table_metadata(&metadata_prefix, parent)
                .await
                .map_err(|e| anyhow!("live delete: parent metadata: {e}"))?;
            let parent_meta: serde_json::Value = serde_json::from_slice(&parent_json_bytes)
                .map_err(|e| anyhow!("live delete: parsing the parent metadata: {e}"))?;
            let parent_uuid = parent_meta
                .get("table-uuid")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("the parent metadata has no table-uuid"))?
                .to_string();
            let parent_location = parent_meta
                .get("location")
                .and_then(|v| v.as_str())
                .unwrap_or(&table_root)
                .to_string();

            // The publication this fence produces must be a COMPLETE state at
            // fence_lsn (the contract's recorded-snapshot_lsn rule): the
            // OLAP delta-merge serves a DV-carrying base bare only when
            // NOTHING changed after the recorded LSN, so any oid that changed
            // since the parent's capture — other than the tombstones this
            // delete is publishing — would be in neither the base nor the
            // replayed delta: hidden from both views. Refuse instead (the
            // WAL delete stands; the next full publication reconciles). The
            // parent must also BE the publication the layout recorded: an
            // externally published parent's capture LSN is unknown.
            let recorded = materialize_stream::recorded_publication(
                &catalog
                    .get_table(&table_id)
                    .await
                    .map_err(|e| anyhow!("live delete: layout re-read: {e}"))?
                    .storage_layouts,
            );
            let Some((recorded_version, recorded_lsn)) = recorded else {
                anyhow::bail!(
                    "live delete: the layout records no (metadata version, \
                     snapshot LSN) pair for the parent publication; leaving \
                     the fence gap open"
                );
            };
            if recorded_version != parent {
                anyhow::bail!(
                    "live delete: the parent publication v{parent} is not the layout's \
                     recorded v{recorded_version} (an external publication owns \
                     the parent; its capture LSN is unknown); leaving the fence gap \
                     open"
                );
            }
            let deleted: std::collections::HashSet<&str> =
                deleted_oids.iter().map(String::as_str).collect();
            let changed: Vec<String> = self
                .changed_oids_since(table_name, recorded_lsn, tenant_id)
                .await
                .map_err(|e| anyhow!("live delete: the changed-set read: {e}"))?;
            // The changed-set proves completeness only if every write
            // reaches the feed (round-3 finding 8, made unconditional by
            // round 4: in the nonempty-and-exactly-deleted leg the proof
            // silently assumed it) — else the precondition is vacuous and
            // publishing could hide rows from both views.
            {
                let (schema, _) = self
                    .resolve_select_table(table_name, tenant_id)
                    .await
                    .map_err(|e| anyhow!("live delete: schema resolve: {e}"))?;
                if !self.record_store.has_change_feed(&schema) {
                    anyhow::bail!(
                        "live delete: cannot prove the changed-set is complete \
                         (no change feed for this table); leaving the fence gap \
                         open"
                    );
                }
            }
            // The feed is name-keyed (legacy entries union a bare-name
            // partition that is not namespace-unique), so this filter runs on
            // a SUPERSET: a same-named table's oid can refuse a state that is
            // actually complete. That direction is the safe one — filtering
            // it down would risk publishing an incomplete state.
            let unexpected: Vec<String> = changed
                .into_iter()
                .filter(|oid| !deleted.contains(oid.as_str()))
                .collect();
            if !unexpected.is_empty() {
                anyhow::bail!(
                    "live delete: {} oid(s) changed since the parent snapshot that this \
                     delete is not publishing (e.g. {:?}); publishing would hide \
                     them from both views; leaving the fence gap open until the \
                     next full publication",
                    unexpected.len(),
                    unexpected.iter().take(3).collect::<Vec<_>>()
                );
            }
            // The completeness check above compares KEYS — the change feed
            // drops the op — so a DELETE followed by a re-INSERT of the same
            // oid (both before the fence capture) passes it, and its vector
            // would hide a row that is LIVE in the WAL. Every oid this fence
            // publishes must be dead NOW; one that came back refuses (the
            // next full publication reconciles). Closed in production only by
            // the DML lock service, which the fail-open wiring can lack. It
            // also covers an oid that was only ever WAL-side (inserted,
            // deleted and re-inserted since the parent): published nowhere,
            // it would otherwise be in neither the base nor the delta. COST:
            // O(deleted oids) point lookups, under the publish and DML locks.
            let (_, revived) = self
                .current_records(table_name, deleted_oids, tenant_id)
                .await
                .map_err(|e| anyhow!("live delete: the liveness re-read: {e}"))?;
            if !revived.is_empty() {
                anyhow::bail!(
                    "live delete: {} deleted oid(s) are live again (re-inserted before the \
                     fence); publishing their vectors would hide live rows; leaving the \
                     fence gap open until the next full publication",
                    revived.len()
                );
            }

            // The delete-aware snapshot: its vectors are the set the
            // successor must carry forward.
            let snapshot = bridge
                .read_iceberg_snapshot_with_deletes(&metadata_prefix, parent)
                .await
                .map_err(|e| anyhow!("live delete: snapshot read: {e}"))?;
            let files: Vec<object_store::path::Path> = snapshot.data_files.clone();
            if files.is_empty() {
                return Ok(());
            }
            let oid_strs: Vec<&str> = deleted_oids.iter().map(String::as_str).collect();
            let mapping = bridge
                .published_positions_of(&files, &oid_strs)
                .await
                .map_err(|e| anyhow!("live delete: position mapping: {e}"))?;
            if mapping.per_file.is_empty() {
                return Ok(()); // never-published oids only: WAL-only rows
            }
            // Round-5 triage (finding 4) placed this guard before the
            // position mapping; round-2 review (MINOR-3) moved it AFTER the
            // never-published early return — a WAL-only delete on a drifted
            // table must stay a benign no-op, not a counted fence gap. It
            // still precedes the Puffin write, so a drifted table never
            // orphans a Puffin; it does pay the O(published oid bytes)
            // mapping once per refused delete — correctness of the gap
            // accounting over the micro-cost.
            let view_fields =
                proximadb_storage_common::object_store_bridge::iceberg_snapshot_fields(
                    &table.to_arrow_schema(),
                );
            // Review round 3 (finding 3), hoisted: the successor carries the PARENT's
            // files but derives its schema from the CURRENT catalog schema —
            // field ids are positional, so a post-publication ALTER
            // (DROP/ADD COLUMN) renumbers every following id and external
            // readers would resolve the carried files' columns to the wrong
            // ids. Refuse when the derived names no longer match the parent's
            // recorded schema (a re-MATERIALIZE republishes first); a parent
            // metadata with no parsable schema also refuses — fail-closed.
            let parent_field_names: Option<Vec<String>> = parent_meta
                .get("schemas")
                .and_then(|schemas| schemas.as_array())
                .and_then(|schemas| {
                    let id = parent_meta
                        .get("current-schema-id")
                        .and_then(|v| v.as_i64())?;
                    schemas
                        .iter()
                        .find(|sc| sc.get("schema-id").and_then(|v| v.as_i64()) == Some(id))
                        .and_then(|sc| sc.get("fields").and_then(|f| f.as_array()))
                        .map(|fields| {
                            fields
                                .iter()
                                .filter_map(|f| f.get("name").and_then(|n| n.as_str()))
                                .map(String::from)
                                .collect()
                        })
                });
            let derived_names: Vec<String> = view_fields.iter().map(|f| f.name.clone()).collect();
            let schema_matches_parent = parent_field_names
                .clone()
                .is_some_and(|names| names == derived_names);
            if !schema_matches_parent {
                anyhow::bail!(
                    "live delete: the catalog schema drifted from the parent \
                     publication (or the parent schema is unparsable): derived \
                     fields {derived_names:?} vs the parent's {parent_field_names:?}; \
                     re-MATERIALIZE to republish the new schema first"
                );
            }
            let (engine_fields, _) =
                proximadb_iceberg_engine::iceberg_fields_of(&view_fields, false);

            // Gate 4, first check (the fence contract's phase-3 lease): after
            // every benign no-op return (nothing published, no files, only
            // never-published oids, schema drift) and before ANY publication
            // I/O — the gate-3 hook's competitor commit and the Puffin write
            // — so a pod already displaced orphans nothing, and WAL-only
            // deletes on a displaced pod stay uncounted no-ops (#2275
            // review, finding 2).
            if let Some(lease) = &self.publish_lease {
                lease
                    .check("live delete", tenant_id, table_name)
                    .await
                    .map_err(|e| anyhow!("live delete: the publish lease refused: {e:#}"))?;
            }
            // Gate 3's forcing hook (test-only, deterministic): on the first
            // attempt, commit a LEGITIMATE no-change successor from this
            // parent (the same files, the parent's vectors re-carried) and
            // record its layout flip — exactly the state a concurrent
            // publisher that completed first leaves behind. `continue` re-
            // enters the loop; the real CAS then loses the successor slot to
            // the injected competitor and the bounded retry exercises the
            // re-read/re-map/re-union path for real (no race, no sleeps).
            if _attempt == 0
                && cfg!(debug_assertions)
                && std::env::var_os("PROXIMADB_TEST_FENCE_INJECT_COMPETITOR")
                    .is_some_and(|v| v == "1")
            {
                let now_ms = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_millis() as i64)
                    .unwrap_or_default();
                let competitor_id = now_ms.max(
                    proximadb_iceberg_engine::current_snapshot_id_of(&parent_meta)
                        .unwrap_or(0)
                        .saturating_add(1),
                );
                // Re-carry the parent's vectors in their MANIFEST form
                // (IcebergSnapshotDeletion — what the deleting publish takes),
                // not the decoded form the union below uses.
                let parent_manifest = bridge
                    .read_iceberg_snapshot_files(&metadata_prefix, parent)
                    .await
                    .map_err(|e| anyhow!("live delete: FENCE TEST competitor parent read: {e}"))?;
                let competitor_version = bridge
                    .publish_iceberg_files_deleting(
                        &files,
                        &parent_manifest.deletion_vectors,
                        Some(parent),
                        &metadata_prefix,
                        &parent_uuid,
                        &parent_location,
                        &view_fields,
                        competitor_id,
                        now_ms,
                    )
                    .await
                    .map_err(|e| anyhow!("live delete: FENCE TEST competitor injection: {e:#}"))?;
                // Round-2 review (MINOR-2): the competitor is a complete
                // state only at the PARENT's recorded LSN — the state a real
                // winning publisher leaves. Recording a fresh capture here
                // would claim completeness ABOVE the delete's tombstones
                // while the killed rows are live-and-un-DV'd in the
                // competitor: an orderable-looking wrong state until the
                // retry lands.
                let hook_lsn = recorded_lsn;
                let mut layouts = catalog
                    .get_table(&table_id)
                    .await
                    .map_err(|e| anyhow!("live delete: FENCE TEST competitor layout read: {e}"))?
                    .storage_layouts;
                if let Some(l) = layouts.iter_mut().find(|l| {
                    l.name == "parquet-snapshot"
                        && l.location.as_deref() == Some(data_location.as_str())
                }) {
                    l.properties.insert(
                        materialize_stream::METADATA_VERSION_PROPERTY.to_string(),
                        competitor_version.to_string(),
                    );
                    l.properties
                        .insert("snapshot_lsn".to_string(), hook_lsn.to_string());
                    catalog
                        .set_storage_layouts(&table_id, layouts)
                        .await
                        .map_err(|e| {
                            anyhow!("live delete: FENCE TEST competitor layout flip: {e}")
                        })?;
                }
                // Fall through WITHOUT re-reading: the attempt's stale
                // parent makes the REAL CAS below fire against the slot the
                // competitor took — the engine's AlreadyExists("moved past")
                // path the retry's error detection matches on, exercised for
                // real (round-1 review, finding 3: a `continue` here would
                // test only the re-read mechanics, never the loss branch).
                warn!(
                    table = %table_name,
                    competitor_version,
                    "FENCE TEST: injected a competing successor; the real CAS below must \
                     LOSE the slot and the bounded retry must re-map from the new parent"
                );
            }

            // Per-file DV UNION (guarantee 1): the parent's vectors plus
            // this delete's positions, and the parent's vectors re-carried
            // untouched — a writer publishing only its own positions
            // resurrects every previously deleted row.
            let mut all_entries: Vec<(object_store::path::Path, PositionDeletes)> = Vec::new();
            for file_positions in &mapping.per_file {
                let mut positions = PositionDeletes::new();
                for p in &file_positions.positions {
                    positions.insert(*p as u64);
                }
                for parent_dv in &snapshot.deletion_vectors {
                    if parent_dv.data_file == file_positions.file {
                        let decoded = bridge
                            .read_deletion_vector(parent_dv)
                            .await
                            .map_err(|e| anyhow!("live delete: decoding a parent vector: {e}"))?;
                        for p in decoded.positions() {
                            positions.insert(p);
                        }
                    }
                }
                all_entries.push((file_positions.file.clone(), positions));
            }
            let touched: std::collections::HashSet<_> =
                mapping.per_file.iter().map(|m| m.file.clone()).collect();
            for parent_dv in &snapshot.deletion_vectors {
                if !touched.contains(&parent_dv.data_file) {
                    let decoded = bridge
                        .read_deletion_vector(parent_dv)
                        .await
                        .map_err(|e| anyhow!("live delete: decoding a parent vector: {e}"))?;
                    all_entries.push((parent_dv.data_file.clone(), decoded));
                }
            }
            let borrowed: Vec<(object_store::path::Path, &PositionDeletes)> =
                all_entries.iter().map(|(f, d)| (f.clone(), d)).collect();
            // The snapshot id shares MATERIALIZE's millisecond scale — the
            // engine requires a successor id to EXCEED its parent's, and a
            // nanosecond-scale id would starve every later MATERIALIZE of a
            // valid id — bumped past the parent snapshot when the clock does
            // not move, so two publications in one millisecond stay
            // monotone. The Puffin key keeps nanoseconds: object keys carry
            // no ordering constraint, only uniqueness, and ns keeps
            // same-millisecond deletes from silently sharing a file.
            let now_ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as i64)
                .unwrap_or_default();
            let now_ns = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as i64)
                .unwrap_or_default();
            let parent_snap_id =
                proximadb_iceberg_engine::current_snapshot_id_of(&parent_meta).unwrap_or(0);
            let snapshot_id = now_ms.max(parent_snap_id.saturating_add(1));
            let puffin_key =
                object_store::path::Path::from(format!("data/dv-live-{now_ns}.puffin"));
            let metas = bridge
                .write_deletion_vectors(&puffin_key, &borrowed)
                .await
                .map_err(|e| anyhow!("live delete: writing the vectors: {e}"))?;

            // Gate 4b (F15 review, finding 1c): HEAD the minted Puffin
            // before the CAS. The dv-live GC's grace lease protects a
            // publisher between mint and commit, but a publisher stalled
            // LONGER than the grace would otherwise commit a dangling
            // reference — every later DV read would fail stickily. One stat
            // converts that into the contract's accepted fence-gap failure:
            // this publish refuses loudly, the fence stays unrecorded, and
            // the swept Puffin is a harmless orphan.
            bridge
                .object_size(&puffin_key)
                .await
                .map_err(|e| {
                    anyhow!("live delete: the minted Puffin vanished before commit (GC lease expired or external deletion): {e}")
                })?;

            // Gate 4, second check — IMMEDIATELY before the CAS. The check is
            // point-in-time (no token reaches the CAS), so its protection is
            // the window between it and the commit; the first check alone
            // left the O(published oid bytes) mapping inside that window, and
            // a pod displaced mid-mapping could publish onto an unchanged
            // parent (#2275 review, finding 1). The CAS stops forks, not a
            // displaced pod. A lease lost between the Puffin PUT and this
            // check orphans that Puffin — the contract's accepted "crash
            // mid-phase 3" posture.
            if let Some(lease) = &self.publish_lease {
                lease
                    .check("live delete", tenant_id, table_name)
                    .await
                    .map_err(|e| anyhow!("live delete: the publish lease refused: {e:#}"))?;
            }
            match bridge
                .publish_iceberg_files_with_deletes(
                    &files,
                    &metas,
                    Some(parent),
                    &metadata_prefix,
                    &parent_uuid,
                    &parent_location,
                    &engine_fields,
                    snapshot_id,
                    now_ms,
                )
                .await
            {
                Ok(version) => {
                    // Gate 5's fault point (test-only, the crash matrix's
                    // CAS-landed/flip-lost window): armed, the publication
                    // stands and the layout flip is SKIPPED — the state a pod
                    // crash between the two leaves. Recovery is the guard's
                    // orphan adoption above (a later MATERIALIZE re-records);
                    // reads stay correct through the metadata log.
                    if cfg!(debug_assertions)
                        && std::env::var_os("PROXIMADB_TEST_FENCE_CRASH_BEFORE_FLIP")
                            .is_some_and(|v| v == "1")
                    {
                        warn!(
                            table = %table_name,
                            version,
                            "FENCE TEST FAULT: skipping the layout flip after the successor \
                             CAS (crash-gap simulation)"
                        );
                        return Ok(());
                    }
                    // The contract's recorded snapshot_lsn (load-bearing): a
                    // value at or above every published tombstone, flipped
                    // into the layout forward-only like MATERIALIZE's. The
                    // catalog is re-read here on purpose: the layout map is
                    // read-modify-write, so the flip must start from the
                    // freshest state, not the pre-lock snapshot above.
                    let mut layouts = catalog
                        .get_table(&table_id)
                        .await
                        .map_err(|e| anyhow!("live delete: layout re-read: {e}"))?
                        .storage_layouts;
                    // Bound to the location this publication resolved: a
                    // rename racing this delete (the publish lock is keyed by
                    // name) must not get this log's version recorded against
                    // another location's files.
                    match layouts.iter_mut().find(|l| {
                        l.name == "parquet-snapshot"
                            && l.location.as_deref() == Some(data_location.as_str())
                    }) {
                        Some(l) => {
                            // Forward-only (review finding 7): an external
                            // flip could have recorded a NEWER version between
                            // our commit and this re-read — never move the
                            // layout (and its snapshot_lsn) back.
                            let recorded_version = l
                                .properties
                                .get(materialize_stream::METADATA_VERSION_PROPERTY)
                                .and_then(|v| v.parse::<u64>().ok())
                                .unwrap_or(0);
                            if version < recorded_version {
                                if let Some(counter) = LIVE_DELETE_PUBLISH_FAILURES.as_ref() {
                                    counter.inc();
                                }
                                warn!(
                                    table = %table_name,
                                    version,
                                    recorded_version,
                                    "live delete: a newer publication already flipped the \
                                     catalog; keeping it (the publication stands, the fence \
                                     gap stays open until it is recorded)"
                                );
                            } else {
                                l.properties.insert(
                                    materialize_stream::METADATA_VERSION_PROPERTY.to_string(),
                                    version.to_string(),
                                );
                                l.properties
                                    .insert("snapshot_lsn".to_string(), fence_lsn.to_string());
                                catalog
                                    .set_storage_layouts(&table_id, layouts)
                                    .await
                                    .map_err(|e| anyhow!("live delete: the layout flip: {e}"))?;
                                info!(
                                    table = %table_name,
                                    version,
                                    files = files.len(),
                                    vectors = metas.len(),
                                    "live delete crossed the visibility fence"
                                );
                            }
                        }
                        None => {
                            if let Some(counter) = LIVE_DELETE_PUBLISH_FAILURES.as_ref() {
                                counter.inc();
                            }
                            // The layout vanished between the publication and
                            // the flip (review finding 7): never claim the
                            // fence closed. The publication stands; the gap
                            // stays open until the next publication records a
                            // layout (fail-closed, like the crash gap).
                            warn!(
                                table = %table_name,
                                version,
                                "live delete: the parquet-snapshot layout vanished before \
                                 the flip; the publication stands, the fence gap stays open"
                            );
                        }
                    }
                    return Ok(());
                }
                Err(e) => {
                    let msg = format!("{e}");
                    if msg.contains("moved past") || msg.contains("AlreadyExists") {
                        warn!(
                            table = %table_name,
                            "live delete lost the successor race; retrying from the new parent: {e}"
                        );
                        continue; // the bounded retry re-maps from the new parent
                    }
                    return Err(anyhow!("live delete: the successor commit: {e}"));
                }
            }
        }
        Err(anyhow!(
            "live delete: lost the successor race twice; the fence gap stays open until \
             the next publication"
        ))
    }

    async fn execute_delete(
        &self,
        table_name: &str,
        where_clause: Option<WhereClause>,
        tenant_context: Option<&TenantContext>,
        capture_returned: bool,
    ) -> Result<DmlResult> {
        self.execute_delete_rows(
            table_name,
            where_clause,
            false,
            tenant_context,
            capture_returned,
        )
        .await
    }

    /// `TRUNCATE`: delete every row of `table_name`, resolved within
    /// `tenant_context`, through the same path (locks, referential actions,
    /// tombstones, statistics) as a DELETE.
    pub async fn truncate_table(
        &self,
        table_name: &str,
        tenant_context: Option<&TenantContext>,
    ) -> Result<DmlResult> {
        self.execute_delete_rows(table_name, None, true, tenant_context, false)
            .await
    }

    /// DELETE rows matching `where_clause`, or — only when `all_rows` is set
    /// (TRUNCATE) — every row. A DELETE with neither is refused.
    async fn execute_delete_rows(
        &self,
        table_name: &str,
        where_clause: Option<WhereClause>,
        all_rows: bool,
        tenant_context: Option<&TenantContext>,
        capture_returned: bool,
    ) -> Result<DmlResult> {
        let (catalog, table_id, table_schema) = self
            .resolve_writable_table(table_name, tenant_context)
            .await?;
        if where_clause.is_none() && !all_rows {
            return Err(anyhow!(
                "DELETE without WHERE clause is not allowed. Use WHERE primary key IN (...) to delete specific rows."
            ));
        }
        let dml_lock_guard = self
            .acquire_table_dml_lock(&table_id, tenant_context, LockIntent::Write)
            .await?;

        // TD-110 S1: lock the transitive child set for the FULL critical section
        // (reading the rows to delete → cascade scan → child mutations → parent
        // tombstone). The rows are read only under the locks: a statement that
        // waited here deletes what its WHERE matches after the writer it waited
        // for, not what it matched before. Two layers:
        //   • in-process op-locks (`TableOpLockRegistry`, non-reentrant, blocking):
        //     serialize concurrent CONNECTIONS on a single (embedded) pod. The
        //     durable DML locks are pod-level + re-entrant, so without this an
        //     intra-pod child INSERT during the parent DELETE could orphan.
        //   • durable DML write locks (cross-pod, non-blocking): serialize the same
        //     section across pods; a conflict surfaces as a typed `DmlLockConflict`
        //     (pgwire 55P03 / gRPC ABORTED) for client retry.
        // Acquired in deterministic (namespace, name) order (op-locks block, so the
        // global order avoids self-deadlock). Guards are bound to the end of this
        // function — released only after the parent tombstone is written.
        let child_closure = self
            .discover_cascade_child_set(&catalog, &table_id, &table_schema, tenant_context)
            .await?;
        let mut op_lock_tables: Vec<TableIdentifier> = child_closure
            .iter()
            .map(|(namespace, name)| TableIdentifier {
                namespace: namespace.clone(),
                name: name.clone(),
            })
            .collect();
        op_lock_tables.push(table_id.clone()); // parent is in the critical section too
        let _cascade_op_locks = self.op_locks_sorted(op_lock_tables).await?;
        let cascade_child_dml_locks = self
            .acquire_cascade_child_dml_locks(&child_closure, tenant_context)
            .await?;

        // Get IDs to delete based on WHERE clause
        let ids_to_delete = if let Some(ref wc) = where_clause {
            self.resolve_matching_ids(&table_schema, &table_id.name, wc, tenant_context)
                .await?
        } else {
            self.record_store
                .scan_records_filtered(
                    &table_schema,
                    TableRecordScanRequest {
                        filter: None,
                        table_id: table_id.name.clone(),
                        limit: None,
                        include_vector: false,
                        include_props: false,
                    },
                    None,
                    tenant_context,
                    #[cfg(feature = "abac-policy")]
                    &ReadContext::system(SystemReadReason::Statistics, "dml truncate"),
                )
                .await?
                .into_iter()
                .map(|record| record.oid)
                .collect()
        };

        if ids_to_delete.is_empty() {
            self.finish_dml_guards(dml_lock_guard.into_iter().chain(cascade_child_dml_locks))
                .await;
            return Ok(DmlResult::success(0, "No rows matched WHERE clause"));
        }

        // RETURNING describes each deleted row AS IT WAS: read under the locks
        // held above, before this statement's first write (a referential
        // action may still change child rows, never these).
        let returned_records = if capture_returned {
            self.existing_row_images(&table_schema, &table_id, &ids_to_delete, tenant_context)
                .await?
        } else {
            Vec::new()
        };

        // TD-110: apply ON DELETE referential actions (RESTRICT/CASCADE/SET NULL)
        // BEFORE removing the parent rows — RESTRICT may abort the DELETE, and
        // CASCADE/SET NULL mutate child tables in the same tenant scope.
        self.enforce_delete_referential_actions(
            &catalog,
            &table_id,
            &table_schema,
            &ids_to_delete,
            tenant_context,
        )
        .await?;

        let (write_intent, write_lane_decision) = Self::route_row_dml_write_intent(
            &table_schema,
            WriteOperationKind::Delete,
            ids_to_delete.len(),
        );
        Self::trace_row_dml_write_lane(&write_intent, &write_lane_decision);

        let now_ns = chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0);
        let tombstones = ids_to_delete
            .iter()
            .map(|id| Self::build_delete_tombstone_record(id, &table_schema, now_ns))
            .collect::<Result<Vec<_>>>()?;
        // F5: capture the fenced-store PK identities from these tombstone records
        // (same insert-path builder → matching tenant_id + typed PK), applied
        // after the record store confirms the delete. Full PK tuple (TD-DML-2).
        let cks_tombstone_ids: Vec<proximadb_storage_ports::Identity> =
            if self.conditional_key_store.is_some()
                && Self::table_declares_primary_key(&table_schema)
            {
                // TD-DML-2: composite PKs are fenced on their full tuple, so
                // their deletes must release the full-tuple identity too.
                let pk_cols = Self::primary_key_columns(&table_schema);
                tombstones
                    .iter()
                    .filter_map(|rec| {
                        let pk_values = Self::record_primary_key_values(rec, &pk_cols)?;
                        Self::cks_identity(
                            tenant_context,
                            &rec.tenant_id,
                            &table_schema.name,
                            &pk_values,
                        )
                        .ok()
                    })
                    .collect()
            } else {
                Vec::new()
            };
        let deleted_count = ids_to_delete.len();
        let mutations = tombstones
            .into_iter()
            .map(|record| TableRecordMutation::new(TableRecordMutationKind::Delete, record))
            .collect::<Vec<_>>();
        let batch_result = self
            .write_record_mutations(&table_schema, mutations, tenant_context)
            .await?;
        if !batch_result.success {
            return Err(anyhow!(
                "Delete failed: {}",
                batch_result
                    .errors
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "unknown error".to_string())
            ));
        }

        // TD-USUB-10 3c, the visibility fence contract's phase 3: publish the
        // deletion-vector successor (best-effort; the WAL write above is the
        // authority and already stands). Default OFF.
        let deleted_oids: Vec<String> = ids_to_delete.to_vec();
        self.publish_live_deletes(
            &table_id,
            table_name,
            &deleted_oids,
            tenant_context.map(|t| t.tenant_id.as_str()),
            batch_result.max_lsn,
        )
        .await;

        // F5 (ADR-072): keep the fenced ConditionalKeyStore consistent with the
        // delete — tombstone each removed row's PK Identity so FK existence
        // (`cks.get`, the insert-path slice) and PK re-insert (`put_if_absent`)
        // reflect the deletion. Without it a deleted parent stays "live": a child
        // FK to it would wrongly succeed, and re-inserting the same PK would
        // wrongly conflict. The identities are derived from the SAME tombstone
        // records above (which go through the insert-path record builder), so the
        // `tenant_id` + typed PK tuple match the CKS registration exactly
        // (single- and multi-column PKs alike — TD-DML-2).
        if let Some(cks) = &self.conditional_key_store {
            for id in &cks_tombstone_ids {
                cks.tombstone(id, proximadb_storage_ports::Generation(0))
                    .await?;
            }
        }

        info!(
            table = %table_name,
            rows = deleted_count,
            "Deleted rows"
        );

        self.bump_row_count_stats(
            table_name,
            tenant_context.map(|t| t.tenant_id.as_str()),
            -(deleted_count as i64),
        )
        .await;

        let result = DmlResult::success(
            deleted_count as u64,
            format!("Deleted {} rows", deleted_count),
        )
        .with_returned_records(returned_records);
        self.finish_dml_guards(dml_lock_guard.into_iter().chain(cascade_child_dml_locks))
            .await;
        Ok(result)
    }

    /// The rows behind `ids` as they are stored now, in `ids` order — the
    /// images a `DELETE … RETURNING` describes. A row that is no longer live
    /// (dead or absent by the time it is read) is left out, as a row the
    /// DELETE then does not delete.
    async fn existing_row_images(
        &self,
        table_schema: &CatalogTableSchema,
        table_id: &TableIdentifier,
        ids: &[String],
        tenant_context: Option<&TenantContext>,
    ) -> Result<Vec<ProximaRecord>> {
        let mut records = Vec::with_capacity(ids.len());
        for id in ids {
            if let RowState::Live(existing) = self
                .row_state(table_schema, table_id, id, tenant_context)
                .await?
            {
                records.push(Self::existing_row_record(existing));
            }
        }
        Ok(records)
    }

    /// The canonical record of a live row, whichever form the store served.
    fn existing_row_record(existing: ExistingRow) -> ProximaRecord {
        match existing {
            ExistingRow::Envelope(record) => *record,
            ExistingRow::Projection(projection) => Self::rich_result_to_record(projection),
        }
    }

    /// Execute `INSERT … ON CONFLICT [target] DO NOTHING | DO UPDATE` with
    /// PostgreSQL semantics (TD-DML-3).
    ///
    /// Rows are arbitrated one at a time, in statement order, against the
    /// committed table AND the rows this statement already wrote (a later row
    /// sees an earlier one, as in PostgreSQL):
    ///
    /// * no conflict on an arbiter → the row is inserted;
    /// * conflict + `DO NOTHING` → the row is skipped, the holder untouched;
    /// * conflict + `DO UPDATE` → the holder's assignments are evaluated
    ///   against it (`EXCLUDED` = proposed row); a false `WHERE` skips it; a
    ///   holder this statement already inserted or updated is 21000.
    ///
    /// The surviving inserts and updates then run the ONE TD-DML-1 enforcement
    /// sequence (PK claim for new rows, UNIQUE on every written row excluding
    /// the updated rows' own old values, FK), and are written as one batch.
    /// CHECK / NOT NULL ran row-locally when each row was built — on the
    /// proposed row (as PostgreSQL does before arbitration) and on every
    /// post-update row.
    #[allow(clippy::too_many_arguments)]
    async fn execute_upsert(
        &self,
        table_name: &str,
        columns: &[String],
        values: Vec<Vec<SqlValueLiteral>>,
        on_conflict: &OnConflictClause,
        tenant_context: Option<&TenantContext>,
        capture_returned: bool,
    ) -> Result<DmlResult> {
        let (catalog, table_id) = self
            .resolve_existing_table(table_name, tenant_context)
            .await?;

        // Get table schema
        let table_schema = catalog.get_table(&table_id).await?;
        Self::ensure_writable_layout(&table_schema)?;
        // Bind the clause before taking any lock: a bad target or expression
        // is a statement error, not a write.
        let arbiters = Self::resolve_conflict_arbiters(&table_schema, &on_conflict.target)?;
        let bound_update = match &on_conflict.action {
            OnConflictAction::DoNothing => None,
            OnConflictAction::DoUpdate {
                assignments,
                selection,
            } => Some(self.bind_on_conflict_update(
                &table_schema,
                &on_conflict.target_qualifier,
                assignments,
                selection.as_deref(),
            )?),
        };

        let dml_lock_guard = self
            .acquire_table_dml_lock(&table_id, tenant_context, LockIntent::Write)
            .await?;
        // TD-DML-1: the same non-reentrant in-process op-lock INSERT holds (see
        // execute_insert) — the constraint probes below and the write must not
        // interleave with a concurrent writer or a cascading parent DELETE.
        // TD-RELIDEQ-2: a replaced row can change a UNIQUE value children
        // reference, so the referencing children are held too. An UPSERT
        // replaces the WHOLE row — a column missing from its list is written as
        // NULL/default — so every column counts as written (`&[]`).
        let (referencing_children, _op_locks, child_dml_locks) = self
            .lock_unique_referencing_children(
                &catalog,
                &table_id,
                &table_schema,
                &[],
                tenant_context,
            )
            .await?;
        let (write_intent, write_lane_decision) = Self::route_row_dml_write_intent(
            &table_schema,
            WriteOperationKind::Upsert,
            values.len(),
        );
        Self::trace_row_dml_write_lane(&write_intent, &write_lane_decision);

        // Rows this statement writes, in order, with their mutation kind.
        let mut written: Vec<(ProximaRecord, TableRecordMutationKind)> = Vec::new();
        // Oids this statement inserted or updated (a DO UPDATE hitting one is 21000).
        let mut touched: std::collections::HashSet<String> = std::collections::HashSet::new();
        // Committed rows rewritten by DO UPDATE (their stored image is stale).
        let mut updated: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut inserted_ids = Vec::new();

        for row in values {
            let (proposed, proposed_values) = Self::build_mutation_record_with_values(
                columns,
                &row,
                &table_schema,
                RelationalMutationKind::Insert,
            )?;
            let holder = self
                .find_conflict_holder(
                    &table_schema,
                    &table_id,
                    &arbiters,
                    &proposed,
                    &written,
                    &updated,
                    tenant_context,
                )
                .await?;
            let Some((holder_oid, holder_row)) = holder else {
                touched.insert(proposed.oid.clone());
                inserted_ids.push(proposed.oid.clone());
                written.push((proposed, TableRecordMutationKind::Insert));
                continue;
            };
            let Some(update) = &bound_update else {
                continue; // DO NOTHING
            };
            if touched.contains(&holder_oid) {
                return Err(RelationalConstraintViolation::new(
                    RelationalConstraintKind::UpsertAffectsRowTwice,
                    format!(
                        "ON CONFLICT DO UPDATE command cannot affect row a second time: row '{}' of table '{}' was already inserted or updated by this statement",
                        holder_oid, table_schema.name
                    ),
                )
                .into());
            }
            // A committed holder was read (live) during arbitration; an
            // in-statement holder was already answered by the 21000 check.
            let existing = holder_row.ok_or_else(|| {
                anyhow!(
                    "ON CONFLICT DO UPDATE: conflicting row '{}' of table '{}' is no longer visible",
                    holder_oid,
                    table_schema.name
                )
            })?;
            let existing_values = Self::existing_row_values(&existing, &table_schema)?;
            let mut eval_row: proximadb_relational_types::RelationalRow = table_schema
                .columns
                .iter()
                .map(|column| {
                    existing_values
                        .get(&column.name)
                        .cloned()
                        .unwrap_or(ProximaValue::Null)
                })
                .chain(table_schema.columns.iter().map(|column| {
                    proposed_values
                        .get(&column.name)
                        .cloned()
                        .unwrap_or(ProximaValue::Null)
                }))
                .collect();
            for row in eval_row.chunks_mut(table_schema.columns.len().max(1)) {
                proximadb_relational_types::read_uuid_cells(&update.schema, row);
            }
            let funcs = proximadb_functions::builtins();
            if let Some(selection) = &update.selection {
                let verdict = selection
                    .eval(&eval_row, funcs)
                    .map_err(|e| Self::expr_error("ON CONFLICT DO UPDATE WHERE", e))?;
                // Three-valued logic: NULL and false both leave the row alone.
                if !matches!(verdict, ProximaValue::Boolean(true)) {
                    continue;
                }
            }
            // PostgreSQL RLS: DO UPDATE requires the caller to see the
            // conflicting row (UPDATE USING); otherwise 42501.
            #[cfg(feature = "abac-policy")]
            self.check_on_conflict_update_visible(
                on_conflict.caller_identity.as_ref(),
                &table_schema,
                &existing,
            )?;
            let mut assigned = Vec::with_capacity(update.assignments.len());
            let mut assigned_timestamp_ns = None;
            for (column_name, assignment) in &update.assignments {
                let eval = |expr: &proximadb_relational_types::Expr| {
                    expr.eval(&eval_row, funcs).map_err(|e| {
                        Self::expr_error(&format!("ON CONFLICT DO UPDATE SET {column_name}"), e)
                    })
                };
                let value = match assignment {
                    BoundAssignment::Constant(value) => value.clone(),
                    BoundAssignment::Scalar(expr) => {
                        self.coerce_assigned_value(column_name, eval(expr)?, &table_schema)?
                    }
                    BoundAssignment::Decimal {
                        expression,
                        ordinals,
                    } => {
                        let result =
                            Self::evaluate_decimal_assignment(expression, ordinals, &eval_row)?;
                        Self::literal_to_proxima_value_for_column(
                            column_name,
                            &result,
                            &table_schema,
                        )?
                    }
                };
                if column_name == "timestamp" {
                    assigned_timestamp_ns = match &value {
                        ProximaValue::Timestamp(
                            ms,
                            proximadb_data_model::TimeUnit::Millisecond,
                        )
                        | ProximaValue::TimestampTz(
                            ms,
                            proximadb_data_model::TimeUnit::Millisecond,
                        ) => Some(ms.saturating_mul(1_000_000)),
                        _ => assigned_timestamp_ns,
                    };
                }
                assigned.push((column_name.clone(), value));
            }
            let record = Self::updated_record_from_values(
                &existing,
                existing_values,
                assigned,
                assigned_timestamp_ns,
                &table_schema,
            )?;
            touched.insert(holder_oid.clone());
            updated.insert(holder_oid);
            written.push((record, TableRecordMutationKind::Update));
        }

        if written.is_empty() {
            self.finish_dml_guards(dml_lock_guard.into_iter().chain(child_dml_locks))
                .await;
            return Ok(DmlResult::success(0, "Inserted 0 rows, updated 0 rows"));
        }

        // TD-DML-1: the shared integrity sequence over exactly the rows this
        // statement writes — new rows as INSERT, DO UPDATE rows as in-place
        // rewrites (UNIQUE probe excludes their own old values).
        let (records, kinds): (Vec<ProximaRecord>, Vec<TableRecordMutationKind>) =
            written.into_iter().unzip();
        // RETURNING describes every row the statement wrote: a new row as
        // stored, a DO UPDATE row as updated. (DO NOTHING writes, and so
        // returns, nothing.)
        let returned_records = capture_returned.then(|| records.clone());

        // TD-RELIDEQ-2: ON UPDATE NO ACTION for the rows being replaced — the
        // live rows at these oids. Checked BEFORE the integrity sequence below,
        // which may claim keys in the fenced CKS and releases them only on its
        // own failure: a rejection here must leave no claim behind.
        if !referencing_children.is_empty() {
            let oids: Vec<String> = records.iter().map(|record| record.oid.clone()).collect();
            let old_rows = self
                .fetch_rows_by_oid(&table_schema, &table_id.name, &oids, tenant_context)
                .await?;
            self.enforce_update_referential_actions(
                &table_schema,
                &referencing_children,
                &old_rows,
                &records,
                tenant_context,
            )
            .await?;
        }
        let pk_claims = self
            .enforce_row_write_constraints(
                &table_schema,
                &table_id,
                &records,
                RowWriteConstraintMode::OnConflict { updated: &updated },
                tenant_context,
            )
            .await?;

        let inserted_count = inserted_ids.len();
        let updated_count = updated.len();
        let mutations = records
            .into_iter()
            .zip(kinds)
            .map(|(record, kind)| TableRecordMutation::new(kind, record))
            .collect::<Vec<_>>();
        // PK claims are released when the store says nothing became durable:
        // a store-reported rejection (`Ok(!success)`) or an `Err` marked
        // `RejectedBeforeAppend` (validation / health / pre-append reads). Any
        // other `Err` may follow a durable WAL append (e.g. the memtable-full
        // bail), so the claim is kept (fail closed) — and reconciled lazily on
        // the next claim of the key, or by the startup sweep, once the durable
        // log provably lacks the row.
        let batch_result = match self
            .write_record_mutations(&table_schema, mutations, tenant_context)
            .await
        {
            Ok(batch_result) => batch_result,
            Err(error) => {
                if crate::services::record_store::is_rejected_before_append(&error) {
                    self.release_pk_claims(&table_schema, &pk_claims).await;
                }
                return Err(error);
            }
        };
        if !batch_result.success {
            self.release_pk_claims(&table_schema, &pk_claims).await;
            let detail = batch_result
                .errors
                .first()
                .cloned()
                .unwrap_or_else(|| "unknown error".to_string());
            if batch_result.error_code.as_deref() == Some("INSERT_CONFLICT") {
                return Err(RelationalConstraintViolation::new(
                    RelationalConstraintKind::Unique,
                    format!("duplicate key value violates primary key: {detail}"),
                )
                .into());
            }
            return Err(anyhow!("Upsert failed: {detail}"));
        }

        info!(
            table = %table_name,
            inserted = inserted_count,
            updated = updated_count,
            "INSERT ON CONFLICT applied"
        );

        // Only inserted rows grow the table; updated and skipped rows do not.
        self.bump_row_count_stats(
            table_name,
            tenant_context.map(|t| t.tenant_id.as_str()),
            inserted_count as i64,
        )
        .await;

        let result = DmlResult::success(
            (inserted_count + updated_count) as u64,
            format!("Inserted {inserted_count} rows, updated {updated_count} rows"),
        )
        .with_inserted_ids(inserted_ids)
        .with_returned_records(returned_records.unwrap_or_default());
        self.finish_dml_guards(dml_lock_guard.into_iter().chain(child_dml_locks))
            .await;
        Ok(result)
    }

    /// TD-DML-3: [`Self::resolve_declared_column_name`] with the PostgreSQL
    /// SQLSTATE for an unknown column (42703).
    fn resolve_declared_column_typed(
        raw: &str,
        table_schema: &CatalogTableSchema,
    ) -> Result<String> {
        Self::resolve_declared_column_name(raw, table_schema).map_err(|e| {
            RelationalConstraintViolation::new(
                RelationalConstraintKind::UndefinedColumn,
                e.to_string(),
            )
            .into()
        })
    }

    /// TD-DML-3: a write-expression evaluation error with the SQLSTATE
    /// PostgreSQL raises for the same failure (22012 / 22003 / 42804 / 42883 /
    /// 42846); any
    /// other evaluator error stays untyped.
    fn expr_error(context: &str, error: proximadb_relational_types::ExprError) -> anyhow::Error {
        use proximadb_relational_types::ExprError;
        let kind = match &error {
            ExprError::DivisionByZero => Some(RelationalConstraintKind::DivisionByZero),
            ExprError::InvalidTextRepresentation { .. } => {
                Some(RelationalConstraintKind::InvalidTextRepresentation)
            }
            ExprError::ArithmeticOverflow | ExprError::IntegerOverflow(_) => {
                Some(RelationalConstraintKind::NumericValueOutOfRange)
            }
            ExprError::TypeMismatch { .. } => Some(RelationalConstraintKind::DatatypeMismatch),
            ExprError::OperatorNotDefined { .. } | ExprError::UnaryOperatorNotDefined { .. } => {
                Some(RelationalConstraintKind::UndefinedFunction)
            }
            ExprError::UnsupportedCast { .. } => Some(RelationalConstraintKind::CannotCoerce),
            _ => None,
        };
        let message = format!("{context}: {error}");
        match kind {
            Some(kind) => RelationalConstraintViolation::new(kind, message).into(),
            None => anyhow!(message),
        }
    }

    /// TD-DML-3: the unique column sets that arbitrate an `ON CONFLICT`, each
    /// in catalog order (the order the record-store UNIQUE index is keyed by).
    /// The PRIMARY KEY set, when present, is first.
    fn resolve_conflict_arbiters(
        table_schema: &CatalogTableSchema,
        target: &OnConflictTarget,
    ) -> Result<Vec<Vec<String>>> {
        let pk_columns = Self::primary_key_columns(table_schema);
        let same_set = |a: &[String], b: &[String]| {
            a.len() == b.len() && a.iter().all(|column| b.contains(column))
        };
        let mut all: Vec<Vec<String>> = Vec::new();
        if !pk_columns.is_empty() {
            all.push(pk_columns.clone());
        }
        for set in crate::services::record_store::schema_unique_column_sets(table_schema) {
            if !all.iter().any(|known| same_set(known, &set)) {
                all.push(set);
            }
        }

        match target {
            OnConflictTarget::AnyUnique => Ok(all),
            OnConflictTarget::Columns(requested) => {
                let requested = requested
                    .iter()
                    .map(|column| Self::resolve_declared_column_typed(column, table_schema))
                    .collect::<Result<Vec<_>>>()?;
                let matching: Vec<Vec<String>> = all
                    .into_iter()
                    .filter(|set| same_set(set, &requested))
                    .collect();
                if matching.is_empty() {
                    return Err(RelationalConstraintViolation::new(
                        RelationalConstraintKind::NoMatchingConflictTarget,
                        format!(
                            "there is no unique or exclusion constraint matching the ON CONFLICT specification ({}) on table '{}'",
                            requested.join(", "),
                            table_schema.name
                        ),
                    )
                    .into());
                }
                Ok(matching)
            }
            OnConflictTarget::Constraint(name) => {
                let table = &table_schema.name;
                let named = |set: &[String]| -> bool {
                    let default_name = if same_set(set, &pk_columns) {
                        format!("{table}_pkey")
                    } else {
                        format!("{table}_{}_key", set.join("_"))
                    };
                    default_name.eq_ignore_ascii_case(name)
                        || table_schema
                            .relational_capabilities
                            .unique_indexes
                            .iter()
                            .any(|index| {
                                index.name.eq_ignore_ascii_case(name)
                                    && same_set(&index.columns, set)
                            })
                };
                match all.into_iter().find(|set| named(set)) {
                    Some(set) => Ok(vec![set]),
                    None => Err(RelationalConstraintViolation::new(
                        RelationalConstraintKind::UndefinedConstraint,
                        format!("constraint \"{name}\" for table \"{table}\" does not exist"),
                    )
                    .into()),
                }
            }
        }
    }

    /// TD-DML-3: bind a `DO UPDATE` against the table — resolve each SET target
    /// to a declared, non-PK column and lower every expression with the
    /// canonical relational frontend (`lower_on_conflict_expr`), the same
    /// lowering and evaluator SELECT uses.
    fn bind_on_conflict_update(
        &self,
        table_schema: &CatalogTableSchema,
        target_qualifier: &str,
        assignments: &[(String, sqlparser::ast::Expr)],
        selection: Option<&sqlparser::ast::Expr>,
    ) -> Result<BoundOnConflictUpdate> {
        if assignments.is_empty() {
            return Err(anyhow!(
                "ON CONFLICT DO UPDATE requires at least one assignment"
            ));
        }
        let relational_schema = proximadb_relational_types::RelationalSchema::new(
            table_schema
                .columns
                .iter()
                .map(|column| {
                    proximadb_relational_types::ColumnInfo::new(
                        column.name.clone(),
                        column.data_type.clone(),
                        column.nullable,
                    )
                })
                .collect(),
        );
        let lower = |expr: &sqlparser::ast::Expr| {
            proximadb_relational_frontend::lower_on_conflict_expr(
                expr,
                target_qualifier,
                &relational_schema,
            )
            .map_err(|e| {
                let message = format!("ON CONFLICT DO UPDATE expression `{expr}`: {e}");
                match &e {
                    proximadb_relational_frontend::FrontendError::ColumnNotFound(_) => {
                        RelationalConstraintViolation::new(
                            RelationalConstraintKind::UndefinedColumn,
                            message,
                        )
                        .into()
                    }
                    // PostgreSQL: an unqualified name the target and the
                    // proposed row both carry names two rows.
                    proximadb_relational_frontend::FrontendError::AmbiguousColumn(name) => {
                        RelationalConstraintViolation::new(
                            RelationalConstraintKind::AmbiguousColumn,
                            format!("column reference \"{name}\" is ambiguous"),
                        )
                        .into()
                    }
                    proximadb_relational_frontend::FrontendError::InvalidUuid(_) => {
                        RelationalConstraintViolation::new(
                            RelationalConstraintKind::InvalidTextRepresentation,
                            e.to_string(),
                        )
                        .into()
                    }
                    proximadb_relational_frontend::FrontendError::InvalidLiteral(reason) => {
                        RelationalConstraintViolation::new(
                            RelationalConstraintKind::InvalidTextRepresentation,
                            reason.as_str(),
                        )
                        .into()
                    }
                    proximadb_relational_frontend::FrontendError::Type(reason) => {
                        RelationalConstraintViolation::new(
                            RelationalConstraintKind::DatatypeMismatch,
                            reason.as_str(),
                        )
                        .into()
                    }
                    proximadb_relational_frontend::FrontendError::UndefinedOperator(_) => {
                        RelationalConstraintViolation::new(
                            RelationalConstraintKind::UndefinedFunction,
                            e.to_string(),
                        )
                        .into()
                    }
                    proximadb_relational_frontend::FrontendError::Unsupported(_) => {
                        RelationalConstraintViolation::new(
                            RelationalConstraintKind::FeatureNotSupported,
                            message,
                        )
                        .into()
                    }
                    _ => anyhow!(message),
                }
            })
        };
        let primary_key_columns = Self::primary_key_columns(table_schema);
        let mut bound = Vec::with_capacity(assignments.len());
        for (target, expr) in assignments {
            let column_name = Self::resolve_declared_column_typed(target, table_schema)?;
            if primary_key_columns.contains(&column_name) {
                return Err(RelationalConstraintViolation::new(
                    RelationalConstraintKind::FeatureNotSupported,
                    format!(
                        "ON CONFLICT DO UPDATE cannot modify primary key column '{column_name}'"
                    ),
                )
                .into());
            }
            // `SET col = DEFAULT` — the column's declared default — and a
            // constant numeric expression (`SET fl = 2.5`, `-7`,
            // `3000000000`, `2.5::int`, `5 / 2.0`) are assigned as INSERT
            // assigns them: the NUMERIC token rounds half AWAY from zero into
            // an integer column, a value past the type is 22003, a float cast
            // rounds half to even. Lowered through the frontend instead, `2.5`
            // is a double — half to even, 2 where PostgreSQL stores 3.
            let is_default = matches!(
                expr,
                sqlparser::ast::Expr::Identifier(ident)
                    if ident.quote_style.is_none() && ident.value.eq_ignore_ascii_case("DEFAULT")
            );
            let column = Self::resolve_select_column(table_schema, &column_name)?;
            let mismatch = |found: &str| -> anyhow::Error {
                RelationalConstraintViolation::new(
                    RelationalConstraintKind::DatatypeMismatch,
                    format!(
                        "column \"{column_name}\" is of type {} but expression is of type {found}",
                        pg_type_name(&column.data_type)
                    ),
                )
                .into()
            };
            // The type decides, not the row's value: a text expression that is
            // NULL for this row is refused as well. Of the other types' columns
            // only a written cast is known to be text: the engine names a CASE
            // over a date and a quoted text by its first branch.
            let scalar = types_compare(&column.data_type, &column.data_type);
            let no_text = column.data_type == ProximaType::Uuid
                || (scalar && column.data_type != ProximaType::String && is_written_cast(expr));
            if no_text
                && !is_default
                && !is_untyped_literal(expr)
                // The engine has no CHAR: the cast itself says it is a text.
                && (is_written_text(expr)
                    || lower(expr).is_ok_and(|value| value.result_type() == ProximaType::String))
            {
                return Err(mismatch("text"));
            }
            if column.data_type != ProximaType::String && yields_cut_text(expr) {
                return Err(mismatch("text"));
            }
            let constant = if is_default {
                Some(Ok(Self::effective_insert_literal(
                    &column_name,
                    &SqlValueLiteral::Default,
                    table_schema,
                )?))
            } else {
                Self::constant_dml_literal(expr)
            };
            let lowered = match constant {
                // No number is a date or a time.
                Some(Ok(literal))
                    if !is_default
                        && (instant_rank(&column.data_type).is_some()
                            || matches!(column.data_type, ProximaType::Time(_)))
                        && literal_type(&literal).is_some_and(|ty| number_rank(&ty).is_some()) =>
                {
                    return Err(mismatch(&literal_type_name(&literal)));
                }
                Some(Ok(literal)) => {
                    BoundAssignment::Constant(Self::literal_to_proxima_value_for_column(
                        &column_name,
                        &literal,
                        table_schema,
                    )?)
                }
                // A typed error the fold produced (22012 division by zero,
                // 22003 out of range, 22P02 bad text): PostgreSQL's own.
                Some(Err(error)) => return Err(error),
                None => {
                    let folded = Self::fold_assignment_casts(expr)?;
                    Self::bind_assignment_arithmetic(folded, &lower)?
                }
            };
            bound.push((column_name, lowered));
        }
        let selection = selection.map(lower).transpose()?;
        Ok(BoundOnConflictUpdate {
            assignments: bound,
            selection,
            schema: relational_schema,
        })
    }

    // Retain the cast's type, but replace a constant input with its already
    // rounded integer. This works inside CASE and column-dependent expressions.
    fn fold_assignment_casts(expr: &sqlparser::ast::Expr) -> Result<sqlparser::ast::Expr> {
        use sqlparser::ast::{Expr, Value};
        use std::ops::ControlFlow;
        let mut folded = expr.clone();
        let result = sqlparser::ast::visit_expressions_mut(&mut folded, |node| {
            if matches!(node, Expr::Cast { .. }) {
                match Self::constant_dml_literal(node) {
                    Some(Err(e)) => return ControlFlow::Break(e),
                    Some(Ok(SqlValueLiteral::Integer(n))) => {
                        if let Expr::Cast { expr, .. } = node {
                            **expr = Expr::Value(Value::Number(n.to_string(), false).into());
                        }
                    }
                    _ => {}
                }
            }
            ControlFlow::Continue(())
        });
        match result {
            ControlFlow::Break(error) => Err(error),
            ControlFlow::Continue(()) => Ok(folded),
        }
    }

    // Resolve references with the same frontend as scalar assignments. Only
    // integer-column arithmetic with a fractional token needs deferred folding.
    fn bind_assignment_arithmetic(
        sql: sqlparser::ast::Expr,
        lower: &impl Fn(&sqlparser::ast::Expr) -> Result<proximadb_relational_types::Expr>,
    ) -> Result<BoundAssignment> {
        use sqlparser::ast::{BinaryOperator as Op, Expr, Value};
        use std::ops::ControlFlow;
        let lowered = lower(&sql)?;
        let mut ordinals = Vec::new();
        let mut decimal = false;
        let eligible = sqlparser::ast::visit_expressions(&sql, |node| {
            match node {
                Expr::Identifier(_) | Expr::CompoundIdentifier(_) => {
                    let Ok(proximadb_relational_types::Expr::Column(col)) = lower(node) else {
                        return ControlFlow::Break(());
                    };
                    if !matches!(
                        col.ty,
                        ProximaType::Int16 | ProximaType::Int32 | ProximaType::Int64
                    ) {
                        return ControlFlow::Break(());
                    }
                    ordinals.push(col.ordinal);
                }
                Expr::Value(v) => {
                    if let Value::Number(text, _) = &v.value {
                        decimal |= text.contains(['.', 'e', 'E']);
                    }
                }
                Expr::Nested(_)
                | Expr::UnaryOp { .. }
                | Expr::Cast { .. }
                | Expr::BinaryOp {
                    op: Op::Plus | Op::Minus | Op::Multiply | Op::Divide | Op::Modulo,
                    ..
                } => {}
                _ => return ControlFlow::Break(()),
            }
            ControlFlow::Continue(())
        });
        if eligible.is_continue() && decimal && !ordinals.is_empty() {
            Ok(BoundAssignment::Decimal {
                expression: Box::new(sql),
                ordinals,
            })
        } else {
            Ok(BoundAssignment::Scalar(lowered))
        }
    }

    // Substitute typed AST values, never SQL strings. Both visitors enumerate
    // the same leaves in order. Fail closed if a bound column is unavailable.
    fn evaluate_decimal_assignment(
        sql: &sqlparser::ast::Expr,
        ordinals: &[usize],
        row: &[ProximaValue],
    ) -> Result<SqlValueLiteral> {
        use sqlparser::ast::{CastKind, DataType, Expr, Value};
        use std::ops::ControlFlow;
        let mut expression = sql.clone();
        let mut positions = ordinals.iter();
        let result = sqlparser::ast::visit_expressions_mut(&mut expression, |node| {
            if matches!(node, Expr::Identifier(_) | Expr::CompoundIdentifier(_)) {
                let (value, data_type) = match positions.next().and_then(|i| row.get(*i)) {
                    Some(ProximaValue::Null) => {
                        *node = Expr::Value(Value::Null.into());
                        return ControlFlow::Continue(());
                    }
                    Some(ProximaValue::Int16(v)) => (v.to_string(), DataType::SmallInt(None)),
                    Some(ProximaValue::Int32(v)) => (v.to_string(), DataType::Integer(None)),
                    Some(ProximaValue::Int64(v)) => (v.to_string(), DataType::BigInt(None)),
                    _ => return ControlFlow::Break(()),
                };
                *node = Expr::Cast {
                    kind: CastKind::Cast,
                    data_type,
                    format: None,
                    expr: Box::new(Expr::Value(Value::Number(value, false).into())),
                };
            }
            ControlFlow::Continue(())
        });
        if result.is_break() || positions.next().is_some() {
            return Err(anyhow!("invalid integer binding in ON CONFLICT assignment"));
        }
        crate::query::sql_frontend::SqlFrontendParser::new()
            .convert_expr_to_dml_literal(&expression)
    }

    /// A constant expression in a `DO UPDATE SET` expression — `2.5`, `-7`,
    /// `+3000000000`, `2.5::int`, `CAST(2.5 AS int)`, `5 / 2.0` — folded with
    /// INSERT's exact NUMERIC semantics by the DML parser. `Some(Ok(..))` for
    /// a literal the fold produced, `Some(Err(..))` for a typed fold error
    /// (22012 / 22003 / 22P02), `None` for anything else (column references,
    /// function calls, unsupported arithmetic), which the frontend lowers.
    fn constant_dml_literal(expr: &sqlparser::ast::Expr) -> Option<Result<SqlValueLiteral>> {
        let parser = crate::query::sql_frontend::SqlFrontendParser::new();
        match parser.convert_expr_to_dml_literal(expr) {
            Ok(
                literal @ (SqlValueLiteral::Integer(_)
                | SqlValueLiteral::NumericText(_)
                | SqlValueLiteral::Float(_)
                | SqlValueLiteral::Float32(_)
                | SqlValueLiteral::Boolean(_)
                | SqlValueLiteral::String(_)
                | SqlValueLiteral::Text(_)
                | SqlValueLiteral::Null
                | SqlValueLiteral::Array(_)),
            ) => Some(Ok(literal)),
            // A column / function / DEFAULT / parameter is not constant
            // here — but a `CASE` / `COALESCE` around a constant float cast
            // still carries a cast the float input function reads (`$1` is
            // `CAST('1e-400' AS DOUBLE PRECISION)` after Bind).
            Ok(_) => Self::constant_float_cast_error(expr, &parser),
            Err(error) if find_relational_constraint_violation(&error).is_some() => {
                Some(Err(error))
            }
            Err(_) => Self::constant_float_cast_error(expr, &parser),
        }
    }

    /// The float cast inside a `DO UPDATE SET` expression that is not
    /// constant itself (`CASE …`, `COALESCE(…)`): every `CAST(… AS float)`
    /// is read with the DML parser's float input function, so a token it
    /// refuses (`1e-400` is 22003, `x` 22P02) is returned rather than
    /// lowered to a stored 0 or Infinity by the relational frontend.
    fn constant_float_cast_error(
        expr: &sqlparser::ast::Expr,
        parser: &crate::query::sql_frontend::SqlFrontendParser,
    ) -> Option<Result<SqlValueLiteral>> {
        let mut failure = None;
        let _: std::ops::ControlFlow<()> = sqlparser::ast::visit_expressions(expr, |node| {
            if matches!(node, sqlparser::ast::Expr::Cast { .. })
                && let Err(error) = parser.convert_expr_to_dml_literal(node)
                && find_relational_constraint_violation(&error).is_some()
            {
                failure = Some(error);
                return std::ops::ControlFlow::Break(());
            }
            std::ops::ControlFlow::Continue(())
        });
        failure.map(Err)
    }

    /// TD-DML-3: coerce an evaluated `DO UPDATE` value to its column's type.
    /// Text goes through the SAME literal coercion INSERT uses (DATE,
    /// TIMESTAMP, JSON, DECIMAL text); other scalars through the relational
    /// `cast_value`; NULL and non-scalar values (vectors, JSON documents,
    /// arrays) pass through for `CatalogRow::validate` to type-check.
    fn coerce_assigned_value(
        &self,
        column_name: &str,
        value: ProximaValue,
        table_schema: &CatalogTableSchema,
    ) -> Result<ProximaValue> {
        let Some(column) = table_schema
            .columns
            .iter()
            .find(|column| column.name == column_name)
        else {
            return Err(anyhow!("Column '{column_name}' does not exist"));
        };
        match value {
            ProximaValue::Null
            | ProximaValue::Json(_)
            | ProximaValue::Jsonb(_)
            | ProximaValue::DenseVector(_)
            | ProximaValue::SparseVector { .. }
            | ProximaValue::BinaryVector(_)
            | ProximaValue::Array(_)
            | ProximaValue::Map(_)
            | ProximaValue::Struct(_) => Ok(value),
            // Stored as its text, whatever column takes it.
            ProximaValue::Uuid(bytes)
                if matches!(column.data_type, ProximaType::Uuid | ProximaType::String) =>
            {
                Ok(ProximaValue::String(proximadb_data_model::uuid_text(&bytes)))
            }
            ProximaValue::String(text)
                if !matches!(column.data_type, ProximaType::String) =>
            {
                Self::literal_to_proxima_value_for_column(
                    column_name,
                    &SqlValueLiteral::String(text.clone()),
                    table_schema,
                )
                .map_err(|e| {
                    // Text read as its column's type keeps the SQLSTATE that
                    // reading gave it (22003 for a number out of range).
                    if find_relational_constraint_violation(&e).is_some() {
                        return e;
                    }
                    RelationalConstraintViolation::new(
                        RelationalConstraintKind::InvalidTextRepresentation,
                        format!(
                            "invalid input syntax for type {:?} of column '{column_name}': \"{text}\" ({e})",
                            column.data_type
                        ),
                    )
                    .into()
                })
            }
            // An assignment whose value has the wrong type is PostgreSQL's
            // 42804 ("column is of type X but expression is of type Y"); bad
            // text for the column type stays 22P02.
            other => proximadb_relational_types::cast_value(&other, &column.data_type).map_err(
                |e| {
                    // A value outside the column's type is 22003, as PostgreSQL
                    // raises it ("integer out of range"), not a type mismatch.
                    if matches!(
                        e,
                        proximadb_relational_types::ExprError::ArithmeticOverflow
                            | proximadb_relational_types::ExprError::IntegerOverflow(_)
                    ) {
                        let message = match column.data_type {
                            ProximaType::Int8 => "tinyint out of range".to_string(),
                            ProximaType::Int16 => "smallint out of range".to_string(),
                            ProximaType::Int32 => "integer out of range".to_string(),
                            ProximaType::Int64 => "bigint out of range".to_string(),
                            // PostgreSQL quotes the value for REAL:
                            // `"1e300" is out of range for type real`.
                            ProximaType::Float32 => format!(
                                "\"{}\" is out of range for type real",
                                Self::display_proxima_value(&other)
                            ),
                            _ => "value out of range".to_string(),
                        };
                        return RelationalConstraintViolation::new(
                            RelationalConstraintKind::NumericValueOutOfRange,
                            message,
                        )
                        .into();
                    }
                    let message = format!(
                        "ON CONFLICT DO UPDATE: column '{column_name}' is of type {:?} but the expression is {other:?}: {e}",
                        column.data_type
                    );
                    let kind = match e {
                        proximadb_relational_types::ExprError::InvalidTextRepresentation {
                            ..
                        } => RelationalConstraintKind::InvalidTextRepresentation,
                        _ => RelationalConstraintKind::DatatypeMismatch,
                    };
                    RelationalConstraintViolation::new(kind, message).into()
                },
            ),
        }
    }

    /// TD-DML-3: the oid of the row `proposed` conflicts with on any of the
    /// `arbiters`, or `None`. Rows this statement already wrote are checked
    /// first (they hold the current value of their keys); committed rows are
    /// probed next, excluding rows a DO UPDATE rewrote (their stored image is
    /// stale). A NULL in an arbiter column never conflicts.
    #[allow(clippy::too_many_arguments)]
    async fn find_conflict_holder(
        &self,
        table_schema: &CatalogTableSchema,
        table_id: &TableIdentifier,
        arbiters: &[Vec<String>],
        proposed: &ProximaRecord,
        written: &[(ProximaRecord, TableRecordMutationKind)],
        updated: &std::collections::HashSet<String>,
        tenant_context: Option<&TenantContext>,
    ) -> Result<Option<(String, Option<ExistingRow>)>> {
        use crate::services::record_store::{UniqueCandidateSet, record_unique_tuple};

        // TD-RELIDEQ-2: declared-key semantics. A keyless table's id/record_id
        // fallback is NOT the oid — an ON CONFLICT target on it arbitrates by
        // its column VALUE (the unique-index tuple), never the generated oid.
        let primary_key = crate::services::record_store::schema_oid_key_column(table_schema);
        let pk_columns =
            crate::services::record_store::schema_declared_primary_key_columns(table_schema);
        for arbiter in arbiters {
            let is_pk = arbiter.len() == pk_columns.len()
                && arbiter.iter().all(|column| pk_columns.contains(column));
            // The PK tuple IS the oid (composite-aware, TD-DML-2).
            let tuple_of = |record: &ProximaRecord| {
                if is_pk {
                    Some(vec![record.oid.clone()])
                } else {
                    record_unique_tuple(record, arbiter, primary_key.as_deref())
                }
            };
            let Some(tuple) = tuple_of(proposed) else {
                continue;
            };
            if let Some((holder, _)) = written
                .iter()
                .find(|(record, _)| tuple_of(record).as_ref() == Some(&tuple))
            {
                return Ok(Some((holder.oid.clone(), None)));
            }
            if is_pk {
                if updated.contains(&proposed.oid) {
                    continue; // its current image is in `written`, checked above
                }
                // Mandate #16a: a dead (tombstoned / TTL-expired) holder holds
                // nothing — only a LIVE row arbitrates.
                if let RowState::Live(existing) = self
                    .row_state(table_schema, table_id, &proposed.oid, tenant_context)
                    .await?
                {
                    return Ok(Some((proposed.oid.clone(), Some(existing))));
                }
            } else {
                let sets = [UniqueCandidateSet {
                    columns: arbiter.clone(),
                    candidates: std::iter::once(tuple).collect(),
                }];
                if let Some(conflict) = self
                    .record_store
                    .check_unique_conflict(
                        table_schema,
                        &table_id.name,
                        primary_key.as_deref(),
                        &sets,
                        updated,
                        tenant_context,
                    )
                    .await?
                {
                    // Re-validate the indexed holder: only a LIVE row
                    // arbitrates. (The index probe already skips dead owners
                    // it can see; this also covers stores without one. A
                    // holder that is not live here is not a conflict for THIS
                    // arbiter — the enforcement probe still fails closed.)
                    if let RowState::Live(existing) = self
                        .row_state(table_schema, table_id, &conflict.oid, tenant_context)
                        .await?
                    {
                        return Ok(Some((conflict.oid, Some(existing))));
                    }
                }
            }
        }
        Ok(None)
    }

    /// TD-DML-3: the current state of the row keyed `key` — LIVE (with its
    /// full envelope where the store serves one), DEAD (tombstoned or
    /// TTL-expired, mandate #16a) or ABSENT. Stores without envelope reads
    /// fall back to `get_by_key` (which cannot tell dead from live).
    async fn row_state(
        &self,
        table_schema: &CatalogTableSchema,
        table_id: &TableIdentifier,
        key: &str,
        tenant_context: Option<&TenantContext>,
    ) -> Result<RowState> {
        use crate::services::record_store::RecordEnvelopeLookup;
        match self
            .record_store
            .get_record_envelope(table_schema, key, tenant_context)
            .await?
        {
            RecordEnvelopeLookup::Live(record) => Ok(RowState::Live(ExistingRow::Envelope(record))),
            RecordEnvelopeLookup::Dead => Ok(RowState::Dead),
            RecordEnvelopeLookup::Absent => Ok(RowState::Absent),
            RecordEnvelopeLookup::Unsupported => Ok(
                match self
                    .record_store
                    .get_by_key(
                        table_schema,
                        TableRecordGetRequest {
                            table_id: table_id.name.clone(),
                            key: key.to_string(),
                            include_vector: true,
                            include_props: true,
                        },
                        tenant_context,
                        #[cfg(feature = "abac-policy")]
                        &ReadContext::system(
                            SystemReadReason::ForeignKeyResolution,
                            "dml::row_state",
                        ),
                    )
                    .await?
                {
                    Some(projection) => RowState::Live(ExistingRow::Projection(projection)),
                    None => RowState::Absent,
                },
            ),
        }
    }

    // ========================
    // Helper Methods
    // ========================

    /// Current wall-clock time in milliseconds since the Unix epoch, used to mark
    /// `CatalogTableStatistics.last_analyzed_ms` after a stats update so the planner
    /// can detect stale statistics via `CatalogTableStatistics::is_stale`.
    fn now_unix_ms() -> i64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as i64
    }

    /// Apply one statement's statistics delta to its table: ONE read, ONE
    /// mutation, ONE catalog commit, ONE corpus-version bump.
    ///
    /// In a transaction fork the delta is queued as a [`DeferredStatBump`]
    /// instead, for [`Self::apply_deferred_stats`] once the commit is durable.
    /// Errors are non-fatal: they are logged as warnings and do not fail the
    /// operation.
    ///
    /// The read-modify-write runs under the table's statistics lock
    /// ([`CatalogManager::modify_statistics`]). A DML statement already holds
    /// the table's op-lock, but a fast-lane record batch holds no lock while it
    /// bumps the same record: unlocked, two writers read the same statistics and
    /// whichever writes last drops the other's increment. The lock is taken
    /// here, after the data write, and covers the statistics only.
    async fn apply_statistics_delta(
        &self,
        table_name: &str,
        tenant: Option<&str>,
        delta: StatisticsDelta,
    ) {
        if let Some(queue) = &self.deferred_stats {
            queue.lock().push(DeferredStatBump {
                table: table_name.to_string(),
                tenant: tenant.map(str::to_string),
                delta,
            });
            return;
        }
        let Ok((catalog, table_id)) = self
            .catalog_manager
            .resolve_table_scoped(table_name, tenant)
            .await
        else {
            return;
        };
        let now_ms = Self::now_unix_ms();
        let applied = self
            .catalog_manager
            .modify_statistics(&catalog, &table_id, |stats| delta.apply_to(stats, now_ms))
            .await;
        match applied {
            Ok(()) => Self::bump_corpus_version_for_stats(&table_id).await,
            Err(e) => {
                warn!(table = %table_name, error = %e, "Failed to update statistics after DML")
            }
        }
    }

    /// Increment or decrement the row count in catalog statistics after a successful write.
    /// Errors are non-fatal: they are logged as warnings and do not fail the operation.
    /// Called by DML paths and by fast-lane (gRPC/REST/Arrow Flight) write paths for
    /// collections that are registered as relational tables in xCatalog.
    pub(crate) async fn bump_row_count_stats(
        &self,
        table_name: &str,
        tenant: Option<&str>,
        delta: i64,
    ) {
        self.apply_statistics_delta(table_name, tenant, StatisticsDelta::rows(delta))
            .await;
    }

    /// Bump the process-wide corpus_version after a successful stats
    /// refresh so cached planner outputs invalidate against the new
    /// selectivity numbers. Extracts tenant from `namespace[0]` per
    /// the catalog convention; skips when the table isn't
    /// tenant-scoped.
    async fn bump_corpus_version_for_stats(table_id: &crate::catalog::TableIdentifier) {
        let Some(tenant_id) = table_id.namespace.first() else {
            return;
        };
        let version = crate::catalog::CorpusVersionRegistry::global()
            .bump(tenant_id, &table_id.name)
            .await;
        tracing::debug!(
            table = %table_id.name,
            tenant = %tenant_id,
            version,
            "🔄 corpus_version bumped after stats refresh"
        );
    }

    /// Convert a `ProximaValue` to a lexicographically sortable string for min/max tracking.
    /// Returns `None` for types without natural total order (Null, Float, Binary, Vector, etc.).
    fn value_to_minmax_string(value: &ProximaValue) -> Option<String> {
        match value {
            // Integers: zero-padded with explicit sign for correct lex order.
            ProximaValue::Int8(v) => Some(format!("{:+020}", *v as i64)),
            ProximaValue::Int16(v) => Some(format!("{:+020}", *v as i64)),
            ProximaValue::Int32(v) => Some(format!("{:+020}", *v as i64)),
            ProximaValue::Int64(v) => Some(format!("{:+020}", v)),
            // Strings: use directly (lexicographic order is natural for text columns).
            ProximaValue::String(s) => Some(s.clone()),
            // Dates/timestamps stored in ISO 8601 are naturally sortable.
            ProximaValue::Date(d) => Some(format!("{d}")),
            // Floats, Null, Binary, Vector, Struct, etc.: skip.
            _ => None,
        }
    }

    /// Compute per-column min/max sortable strings from a record batch before the records
    /// are consumed. Returns a map of column → (min_string, max_string).
    fn compute_column_minmax_from_records(
        records: &[ProximaRecord],
    ) -> HashMap<String, (String, String)> {
        let mut minmax: HashMap<String, (String, String)> = HashMap::new();
        for record in records {
            for (col, node) in record.props.iter() {
                let ProximaTreeNode::Value(val) = node else {
                    continue;
                };
                let Some(s) = Self::value_to_minmax_string(val) else {
                    continue;
                };
                match minmax.get_mut(col) {
                    Some((min, max)) => {
                        if s < *min {
                            *min = s.clone();
                        }
                        if s > *max {
                            *max = s;
                        }
                    }
                    None => {
                        minmax.insert(col.clone(), (s.clone(), s));
                    }
                }
            }
        }
        minmax
    }

    /// Convert a `ProximaValue` to a string key suitable for distinct-value counting.
    /// Covers a wider set than `value_to_minmax_string` (includes Float, Bool).
    fn value_to_ndv_key(value: &ProximaValue) -> Option<String> {
        match value {
            ProximaValue::Int8(v) => Some(format!("{v}")),
            ProximaValue::Int16(v) => Some(format!("{v}")),
            ProximaValue::Int32(v) => Some(format!("{v}")),
            ProximaValue::Int64(v) => Some(format!("{v}")),
            ProximaValue::Float32(v) => Some(format!("{v}")),
            ProximaValue::Float64(v) => Some(format!("{v}")),
            ProximaValue::String(s) => Some(s.clone()),
            ProximaValue::Boolean(b) => Some(if *b { "1" } else { "0" }.to_string()),
            ProximaValue::Date(d) => Some(format!("{d}")),
            _ => None,
        }
    }

    /// Count distinct values per column in a batch.
    /// Returns a map of column → distinct count within this batch.
    fn compute_column_ndv_from_records(records: &[ProximaRecord]) -> HashMap<String, u64> {
        // HLL sketch per column instead of an exact HashSet<String> holding
        // EVERY distinct value (unbounded memory for high-cardinality
        // columns on large batches). The consumer (`StatisticsDelta::apply_to`)
        // already merges batches additively as an estimate — "seed NDV
        // before ANALYZE" — so the sketch's small relative error is within
        // the design's approximation.
        use crate::core::statistics::sketches::HyperLogLog;
        let mut sketches: HashMap<String, HyperLogLog> = HashMap::new();
        for record in records {
            for (col, node) in record.props.iter() {
                let ProximaTreeNode::Value(val) = node else {
                    continue;
                };
                let Some(key) = Self::value_to_ndv_key(val) else {
                    continue;
                };
                sketches
                    .entry(col.clone())
                    .or_default()
                    .insert_bytes(key.as_bytes());
            }
        }
        sketches
            .into_iter()
            .map(|(col, sketch)| (col, sketch.estimate()))
            .collect()
    }

    /// Validate a batch of `ProximaRecord`s against the xCatalog schema for `collection_name`.
    ///
    /// Designed for fast-lane REST/gRPC/Arrow Flight writes that arrive as pre-built records
    /// rather than SQL literals. Silently skips validation if the collection is not registered
    /// as a relational table (non-relational collections remain unrestricted). Returns `Err`
    /// containing the column constraint violation message on the first failing record.
    pub async fn validate_record_batch_against_schema(
        &self,
        collection_name: &str,
        tenant: Option<&str>,
        records: &[ProximaRecord],
    ) -> Result<()> {
        let Ok((catalog, table_id)) = self
            .catalog_manager
            .resolve_table_scoped(collection_name, tenant)
            .await
        else {
            return Ok(());
        };
        let Ok(table_schema) = catalog.get_table(&table_id).await else {
            return Ok(());
        };
        // v2 record API path: skip relational schema validation for records that are
        // vector-shaped (carry ≥1 embedding cell) OR document-facade records (labelled
        // `document`, ADR-009 convergence). Both are v2 record-API shapes — a vector ingest
        // or a schemaless NF² document projection — NOT SQL DML rows. Relational schema
        // constraints (`reject_unknown_columns`, missing-required-column, type strictness)
        // reject perfectly valid vector-API batches — including ones that carry filter/doc
        // metadata in `props` — because the auto-registered schema is `id` + `vector` only
        // and treats anything else as unknown. Document records are the vectorless case: a
        // metadata-only document has no embedding but must not be validated against the
        // vector-collection's relational schema. (Vector path reconciled 2026-05-28 for the
        // v0.2 v2 INSERT→SEARCH gap; document label added for ADR-009.)
        let all_records_are_v2_record_api = !records.is_empty()
            && records.iter().all(|r| {
                !r.embeddings.is_empty()
                    || r.labels.contains(proximadb_document::DOCUMENT_RECORD_LABEL)
            });
        if all_records_are_v2_record_api {
            return Ok(());
        }
        // Determine which schema column (if any) maps to the record's canonical
        // identifier (`oid`). Auto-registered vector-collection schemas declare
        // either `id` or `record_id` for this — line up with the same convention
        // used in `dml_field_mapping` below. Without this projection, REST/gRPC
        // v2 INSERT records (whose OID lives outside `props`) fail validation
        // with "Missing required column 'id'" even though the OID was provided.
        let id_column_name: Option<String> = table_schema
            .columns
            .iter()
            .find(|c| c.name == "id" || c.name == "record_id")
            .map(|c| c.name.clone());
        let profile = RelationalWriteProfile::fast_lane();
        for record in records {
            let mut values: HashMap<String, ProximaValue> = record
                .props
                .iter()
                .filter_map(|(k, node)| {
                    if let proximadb_records::ProximaTreeNode::Value(v) = node {
                        Some((k.clone(), v.clone()))
                    } else {
                        None
                    }
                })
                .collect();
            if let Some(id_col) = id_column_name.as_ref() {
                values
                    .entry(id_col.clone())
                    .or_insert_with(|| ProximaValue::String(record.oid.clone()));
            }
            CatalogRow::validate(&table_schema, values, &profile).with_context(|| {
                format!(
                    "record '{}' violates schema '{}'",
                    record.oid, collection_name
                )
            })?;
        }
        Ok(())
    }

    /// Build a canonical ProximaRecord from catalog schema and SQL literals.
    fn build_mutation_record(
        columns: &[String],
        values: &[SqlValueLiteral],
        table_schema: &CatalogTableSchema,
        mutation_kind: RelationalMutationKind,
    ) -> Result<ProximaRecord> {
        Self::build_mutation_record_with_values(columns, values, table_schema, mutation_kind)
            .map(|(record, _)| record)
    }

    /// [`Self::build_mutation_record`], also returning the row's typed column
    /// values keyed by declared column name (provided values plus DEFAULTs).
    /// TD-DML-3 uses them as the `EXCLUDED` row of `ON CONFLICT DO UPDATE`.
    fn build_mutation_record_with_values(
        columns: &[String],
        values: &[SqlValueLiteral],
        table_schema: &CatalogTableSchema,
        mutation_kind: RelationalMutationKind,
    ) -> Result<(ProximaRecord, HashMap<String, ProximaValue>)> {
        // `INSERT INTO t VALUES (...)` without an explicit column
        // list is standard SQL — the values are mapped to the table's
        // declared columns in order. Synthesize the column list
        // here when it's empty so the validation + per-column
        // mapping below behaves uniformly. The arity check then
        // catches actual mismatches (too many/few values vs the
        // schema's column count) with a clearer error.
        let synthesized: Vec<String>;
        let columns: &[String] = if columns.is_empty() && !values.is_empty() {
            synthesized = table_schema
                .columns
                .iter()
                .map(|c| c.name.clone())
                .collect();
            &synthesized
        } else {
            columns
        };
        // TD-OLAP-18: normalize the provided spellings to the DECLARED column
        // names (exact match keeps its spelling; otherwise a unique
        // case-insensitive match resolves — same fold semantics as the read
        // path and the SELECT predicate/projection resolvers above). Every
        // downstream step (validation, per-column literal typing, row_values
        // keys, default-fill, CatalogRow::validate) is then keyed by declared
        // names, exactly as if the query had spelled them that way.
        let folded: Vec<String>;
        let columns: &[String] = if columns
            .iter()
            .all(|c| table_schema.columns.iter().any(|sc| &sc.name == c))
        {
            columns
        } else {
            folded = columns
                .iter()
                .map(|c| Self::resolve_declared_column_name(c, table_schema))
                .collect::<Result<_>>()?;
            &folded
        };
        if columns.len() != values.len() {
            return Err(anyhow!(
                "Column count ({}) doesn't match value count ({})",
                columns.len(),
                values.len()
            ));
        }

        Self::validate_insert_columns(columns, values, table_schema)?;

        let mut row_values = HashMap::new();
        let mut created_at_ns = None;

        for (col, val) in columns.iter().zip(values.iter()) {
            let effective_value = Self::effective_insert_literal(col, val, table_schema)?;
            let proxima_value =
                Self::literal_to_proxima_value_for_column(col, &effective_value, table_schema)?;

            row_values.insert(col.clone(), proxima_value.clone());

            if col == "timestamp" {
                created_at_ns = Self::literal_to_timestamp(
                    &effective_value,
                    Self::column_type(col, table_schema),
                )?
                .map(|timestamp_ms| timestamp_ms.saturating_mul(1_000_000));
                continue;
            }
        }

        for column in &table_schema.columns {
            if columns.iter().any(|provided| provided == &column.name) {
                continue;
            }
            let Some(default_value) = &column.default_value else {
                continue;
            };
            let default_literal = Self::parse_default_literal(default_value)?;
            let proxima_value = Self::literal_to_proxima_value_for_column(
                &column.name,
                &default_literal,
                table_schema,
            )?;
            row_values.insert(column.name.clone(), proxima_value.clone());
        }

        let typed_values = row_values.clone();
        let catalog_row =
            CatalogRow::validate(table_schema, row_values, &RelationalWriteProfile::oltp())?;
        let mut record = catalog_row.to_mutation_record(
            table_schema,
            mutation_kind,
            RelationalRecordOptions {
                method: Some(Self::mutation_method(mutation_kind).to_string()),
                created_at_ns,
                ..RelationalRecordOptions::default()
            },
        )?;
        if is_collection(table_schema) {
            let row = std::mem::take(&mut record.props);
            let values = row.into_iter().filter_map(|(name, node)| match node {
                ProximaTreeNode::Value(value) => Some((name, value)),
                ProximaTreeNode::Object(_) => None,
            });
            collection_columns::assign(&mut record.props, values, table_schema)?;
            if !collection_columns::has_vector(&typed_values, table_schema) {
                record.embeddings.clear();
            }
        }
        Ok((record, typed_values))
    }

    fn mutation_method(kind: RelationalMutationKind) -> &'static str {
        match kind {
            RelationalMutationKind::Insert => "sql_insert",
            RelationalMutationKind::Upsert => "sql_upsert",
            RelationalMutationKind::Update => "sql_update",
            RelationalMutationKind::Delete => "sql_delete",
        }
    }

    /// Build a canonical tombstone record for a primary-key-targeted DELETE.
    /// Composite-PK aware (TD-110 S2): the `key_value` is the
    /// `\u{1f}`-joined encoded PK tuple; it is split into per-column values and
    /// each is parsed by the type-aware `primary_key_string_to_proxima_value`.
    fn build_delete_tombstone_record(
        key_value: &str,
        table_schema: &CatalogTableSchema,
        now_ns: i64,
    ) -> Result<ProximaRecord> {
        // TD-RELIDEQ-1: a table with no declared key addresses its rows by
        // `oid` (here `key_value`); there is no key tuple to decode.
        if !Self::table_declares_primary_key(table_schema) {
            let row = CatalogRow {
                table: table_schema.name.clone(),
                values: HashMap::new(),
            };
            return row.to_mutation_record(
                table_schema,
                RelationalMutationKind::Delete,
                RelationalRecordOptions {
                    method: Some("sql_delete".to_string()),
                    origin: Some("delete".to_string()),
                    created_at_ns: Some(now_ns),
                    updated_at_ns: Some(now_ns),
                    valid_to_ns: Some(0),
                    include_vector_embeddings: false,
                    record_id: Some(key_value.to_string()),
                    ..RelationalRecordOptions::default()
                },
            );
        }
        let primary_key_columns = Self::primary_key_columns(table_schema);
        if primary_key_columns.is_empty() {
            return Err(anyhow!(
                "Table '{}' has no primary key/id column for DELETE",
                table_schema.name
            ));
        }
        let parts = split_primary_key_tuple(key_value);
        if parts.len() != primary_key_columns.len() {
            return Err(anyhow!(
                "DELETE key '{}' for table '{}' decoded to {} part(s) but its primary key \
                 ({}) has {} column(s)",
                key_value,
                table_schema.name,
                parts.len(),
                primary_key_columns.join(", "),
                primary_key_columns.len()
            ));
        }
        let mut key_values = HashMap::with_capacity(primary_key_columns.len());
        for (column, part) in primary_key_columns.iter().zip(parts.iter()) {
            let value = Self::primary_key_string_to_proxima_value(column, part, table_schema)?;
            key_values.insert(column.clone(), value);
        }
        let catalog_row = CatalogRow::validate_primary_key(table_schema, key_values)?;

        catalog_row.to_mutation_record(
            table_schema,
            RelationalMutationKind::Delete,
            RelationalRecordOptions {
                method: Some("sql_delete".to_string()),
                origin: Some("delete".to_string()),
                created_at_ns: Some(now_ns),
                updated_at_ns: Some(now_ns),
                valid_to_ns: Some(0),
                include_vector_embeddings: false,
                ..RelationalRecordOptions::default()
            },
        )
    }

    fn primary_key_string_to_proxima_value(
        column_name: &str,
        key_value: &str,
        table_schema: &CatalogTableSchema,
    ) -> Result<ProximaValue> {
        let Some(column) = table_schema
            .columns
            .iter()
            .find(|column| column.name == column_name)
        else {
            return Ok(ProximaValue::String(key_value.to_string()));
        };

        match &column.data_type {
            ProximaType::Int8 => key_value
                .parse::<i8>()
                .map(ProximaValue::Int8)
                .map_err(|e| anyhow!("Invalid primary key value '{}': {}", key_value, e)),
            ProximaType::Int16 => key_value
                .parse::<i16>()
                .map(ProximaValue::Int16)
                .map_err(|e| anyhow!("Invalid primary key value '{}': {}", key_value, e)),
            ProximaType::Int32 => key_value
                .parse::<i32>()
                .map(ProximaValue::Int32)
                .map_err(|e| anyhow!("Invalid primary key value '{}': {}", key_value, e)),
            ProximaType::Int64 => key_value
                .parse::<i64>()
                .map(ProximaValue::Int64)
                .map_err(|e| anyhow!("Invalid primary key value '{}': {}", key_value, e)),
            ProximaType::Uuid => Ok(ProximaValue::String(key_value.to_string())),
            ProximaType::String => Ok(ProximaValue::String(key_value.to_string())),
            other => Err(anyhow!(
                "Primary key column '{}' with type {:?} is not supported for DELETE key extraction",
                column_name,
                other
            )),
        }
    }

    fn validate_insert_columns(
        columns: &[String],
        values: &[SqlValueLiteral],
        table_schema: &CatalogTableSchema,
    ) -> Result<()> {
        for column in columns {
            if !table_schema
                .columns
                .iter()
                .any(|schema_column| schema_column.name == *column)
            {
                return Err(anyhow!(
                    "Column '{}' does not exist in table '{}'",
                    column,
                    table_schema.name
                ));
            }
        }

        for schema_column in &table_schema.columns {
            if schema_column.nullable || schema_column.default_value.is_some() {
                continue;
            }
            let Some(position) = columns
                .iter()
                .position(|column| column == &schema_column.name)
            else {
                return Err(RelationalConstraintViolation::new(
                    RelationalConstraintKind::NotNull,
                    format!(
                        "Column '{}' is required for table '{}'",
                        schema_column.name, table_schema.name
                    ),
                )
                .into());
            };
            if values.get(position).is_some_and(Self::literal_is_null) {
                return Err(RelationalConstraintViolation::new(
                    RelationalConstraintKind::NotNull,
                    format!(
                        "Column '{}' cannot be NULL for table '{}'",
                        schema_column.name, table_schema.name
                    ),
                )
                .into());
            }
        }

        Ok(())
    }

    fn validate_update_assignments(
        assignments: &[(String, SqlValueLiteral)],
        table_schema: &CatalogTableSchema,
    ) -> Result<()> {
        if assignments.is_empty() {
            return Err(anyhow!("UPDATE requires at least one assignment"));
        }

        let declared_key =
            crate::services::record_store::schema_declared_primary_key_columns(table_schema);
        for (column_name, value) in assignments {
            let Some(column) = table_schema
                .columns
                .iter()
                .find(|column| column.name == *column_name)
            else {
                return Err(anyhow!(
                    "Column '{}' does not exist in table '{}'",
                    column_name,
                    table_schema.name
                ));
            };
            if declared_key.iter().any(|key| key == column_name) {
                return Err(RelationalConstraintViolation::new(
                    RelationalConstraintKind::FeatureNotSupported,
                    format!("UPDATE cannot modify primary key column '{column_name}'"),
                )
                .into());
            }
            if Self::literal_is_null(value) && !column.nullable {
                return Err(anyhow!(
                    "Column '{}' cannot be NULL for table '{}'",
                    column.name,
                    table_schema.name
                ));
            }
            if matches!(value, SqlValueLiteral::Default) && column.default_value.is_none() {
                return Err(anyhow!("Column '{}' has no DEFAULT value", column_name));
            }
        }

        Ok(())
    }

    fn build_updated_proxima_record(
        &self,
        existing: ExistingRow,
        assignments: &[(String, SqlValueLiteral)],
        table_schema: &CatalogTableSchema,
    ) -> Result<ProximaRecord> {
        let row_values = Self::existing_row_values(&existing, table_schema)?;
        let mut assigned = Vec::with_capacity(assignments.len());
        let mut assigned_timestamp_ns = None;
        for (column_name, value) in assignments {
            let effective_value = Self::effective_insert_literal(column_name, value, table_schema)?;
            let proxima_value = Self::literal_to_proxima_value_for_column(
                column_name,
                &effective_value,
                table_schema,
            )?;
            if column_name == "timestamp"
                && let Some(timestamp_ms) = Self::literal_to_timestamp(
                    &effective_value,
                    Self::column_type(column_name, table_schema),
                )?
            {
                assigned_timestamp_ns = Some(timestamp_ms.saturating_mul(1_000_000));
            }
            assigned.push((column_name.clone(), proxima_value));
        }
        Self::updated_record_from_values(
            &existing,
            row_values,
            assigned,
            assigned_timestamp_ns,
            table_schema,
        )
    }

    /// The ONE "apply assignments to an existing row" step shared by UPDATE
    /// and `ON CONFLICT DO UPDATE` (TD-DML-3): overlay the already-typed
    /// `assigned` values on the existing row's values, re-validate the whole
    /// row (CHECK / NOT NULL / types) and envelope it as an Update with a
    /// bumped record version.
    fn updated_record_from_values(
        existing: &ExistingRow,
        mut row_values: HashMap<String, ProximaValue>,
        assigned: Vec<(String, ProximaValue)>,
        assigned_timestamp_ns: Option<i64>,
        table_schema: &CatalogTableSchema,
    ) -> Result<ProximaRecord> {
        let mut created_at_ns = match existing {
            ExistingRow::Envelope(record) => Some(record.created_at_ns),
            ExistingRow::Projection(projection) => projection
                .timestamp
                .map(|timestamp_ms| timestamp_ms.saturating_mul(1_000_000)),
        };
        let record_version = match existing {
            ExistingRow::Envelope(record) => Some(record.record_version.saturating_add(1)),
            ExistingRow::Projection(projection) => {
                projection.version.map(|version| version as u64 + 1)
            }
        };
        // TD-MEMTABLE-MVCC-1 residual (a): stamp FULL nanoseconds, matching
        // the INSERT path (which inherits full ns from ProximaRecord::default
        // via to_proxima_record). The old millisecond truncation made an
        // INSERT followed by an UPDATE within the same millisecond order the
        // UPDATE as OLDER under every ns-first comparator — the update was
        // invisible until another write.
        let updated_at_ns = chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0);
        if let Some(timestamp_ns) = assigned_timestamp_ns {
            created_at_ns = Some(timestamp_ns);
        }
        row_values.extend(assigned.iter().cloned());
        let has_vector = collection_columns::has_vector(&row_values, table_schema);

        let catalog_row =
            CatalogRow::validate(table_schema, row_values, &RelationalWriteProfile::oltp())?;
        let mut record = catalog_row.to_mutation_record(
            table_schema,
            RelationalMutationKind::Update,
            RelationalRecordOptions {
                method: Some("sql_dml_update".to_string()),
                created_at_ns,
                updated_at_ns: Some(updated_at_ns),
                record_version,
                // TD-RELIDEQ-1: a keyless row keeps its oid (ignored when the
                // table declares a key, whose value is the oid).
                record_id: Some(existing.id().to_owned()),
                ..RelationalRecordOptions::default()
            },
        )?;
        let existing_id = existing.id();
        // TD-DML-3: an update rewrites THIS row. A table with no primary key
        // has no key to re-derive the identity from (`to_proxima_record` would
        // mint a fresh `<table>:row:<ns>` oid, so the Update targeted a row
        // that does not exist); pin the identity to the row being updated.
        // For a keyed table the re-derived oid MUST already equal it — a
        // mismatch means a PK column changed, which UPDATE / DO UPDATE reject
        // up front; refuse rather than write a row whose identity and key
        // columns disagree.
        if !Self::primary_key_columns(table_schema).is_empty() && record.oid != existing_id {
            return Err(anyhow!(
                "update of row '{}' in table '{}' re-derived a different key '{}'; refusing to rewrite the row's identity",
                existing_id,
                table_schema.name,
                record.oid
            ));
        }
        record.oid = existing_id.to_string();
        record.local_id = Some(existing_id.to_string());
        // TD-DML-3: carry the envelope fields that are not columns, so an
        // update does not silently clear them — the TTL / validity window,
        // the tenant stamp and the row-level security envelope. Props are
        // rebuilt from the DECLARED columns only: an undeclared prop is a
        // dropped column's stale value (carrying it would let a later ADD
        // COLUMN resurrect it).
        if let ExistingRow::Envelope(previous) = existing {
            // A collection's record is more than its declared columns (metadata
            // the schema does not name, labels, refs): the new version is the
            // previous record with the assigned values laid over it.
            if is_collection(table_schema) {
                let assigns_vector = assigned.iter().any(|(name, _)| {
                    table_schema.columns.iter().any(|column| {
                        column.name == *name
                            && matches!(column.data_type, ProximaType::DenseVector { .. })
                    })
                });
                let mut props = previous.props.clone();
                collection_columns::assign(&mut props, assigned, table_schema)?;
                return Ok(ProximaRecord {
                    props,
                    embeddings: match (assigns_vector, has_vector) {
                        (true, true) => record.embeddings,
                        (true, false) => Vec::new(),
                        (false, _) => previous.embeddings.clone(),
                    },
                    record_version: record.record_version,
                    created_at_ns: record.created_at_ns,
                    updated_at_ns: record.updated_at_ns,
                    method: record.method,
                    tid: record.tid,
                    sequence: record.sequence,
                    ..previous.as_ref().clone()
                });
            }
            record.valid_from_ns = previous.valid_from_ns;
            record.valid_to_ns = previous.valid_to_ns;
            if record.tenant_id.is_empty() {
                record.tenant_id = previous.tenant_id.clone();
            }
            record.permitted_principals = previous.permitted_principals.clone();
            record.rls_policy_id = previous.rls_policy_id.clone();
        }
        Ok(record)
    }

    /// TD-DML-3: the existing row's typed column values. From a full
    /// envelope they are the stored column props (every PK column and every
    /// vector column exactly as written); a collection's record keeps its key and
    /// vector outside its props, so there they are what SELECT reads. From a
    /// `get_by_key` projection they are reconstructed (lossy: one embedding, PK
    /// decoded from the key).
    fn existing_row_values(
        existing: &ExistingRow,
        table_schema: &CatalogTableSchema,
    ) -> Result<HashMap<String, ProximaValue>> {
        match existing {
            ExistingRow::Envelope(record) if is_collection(table_schema) => {
                let values = Self::project_one_record(record, table_schema, &table_schema.columns)?;
                Ok(table_schema
                    .columns
                    .iter()
                    .map(|column| column.name.clone())
                    .zip(values)
                    .filter(|(_, value)| !matches!(value, ProximaValue::Null))
                    .collect())
            }
            ExistingRow::Envelope(record) => Ok(table_schema
                .columns
                .iter()
                .filter_map(|column| match record.props.get(&column.name) {
                    Some(ProximaTreeNode::Value(value)) => {
                        Some((column.name.clone(), value.clone()))
                    }
                    _ => None,
                })
                .collect()),
            ExistingRow::Projection(projection) => {
                Self::row_values_from_existing(projection, table_schema)
            }
        }
    }

    fn row_values_from_existing(
        existing: &RichSearchResult,
        table_schema: &CatalogTableSchema,
    ) -> Result<HashMap<String, ProximaValue>> {
        // TD-DML-3: the oid is the ENCODED PK tuple — one `\u{1f}`-joined part
        // per PK column (TD-110 S2). Decoding it into the FIRST PK column only
        // (the pre-TD-DML-3 behaviour) put the whole tuple into that column, so
        // every UPDATE / DO UPDATE of a composite-PK row rewrote a different,
        // non-existent key.
        // TD-RELIDEQ-2: DECLARED keys only — a keyless table's id/record_id
        // fallback column must not receive the generated oid as its value.
        let primary_key_columns =
            crate::services::record_store::schema_declared_primary_key_columns(table_schema);
        // A single-column key is the whole oid — its value may itself contain
        // the separator, so it is never split.
        let primary_key_parts: Vec<&str> = if primary_key_columns.len() <= 1 {
            vec![existing.id.as_str()]
        } else {
            split_primary_key_tuple(&existing.id)
        };
        if !primary_key_columns.is_empty() && primary_key_parts.len() != primary_key_columns.len() {
            return Err(anyhow!(
                "row key '{}' of table '{}' decoded to {} part(s) but its primary key ({}) has {} column(s)",
                existing.id,
                table_schema.name,
                primary_key_parts.len(),
                primary_key_columns.join(", "),
                primary_key_columns.len()
            ));
        }
        let mut row_values = HashMap::new();

        for column in &table_schema.columns {
            if let Some(position) = primary_key_columns.iter().position(|pk| pk == &column.name) {
                row_values.insert(
                    column.name.clone(),
                    Self::primary_key_string_to_proxima_value(
                        &column.name,
                        primary_key_parts.get(position).copied().unwrap_or_default(),
                        table_schema,
                    )?,
                );
                continue;
            }

            if matches!(column.data_type, ProximaType::DenseVector { .. }) {
                if existing.vector.is_empty() && column.nullable {
                    row_values.insert(column.name.clone(), ProximaValue::Null);
                } else {
                    row_values.insert(
                        column.name.clone(),
                        ProximaValue::DenseVector(existing.vector.clone()),
                    );
                }
                continue;
            }

            if column.name == "timestamp" {
                if let Some(timestamp_ms) = existing.timestamp {
                    row_values.insert(
                        column.name.clone(),
                        match &column.data_type {
                            ProximaType::TimestampTz(_) => ProximaValue::TimestampTz(
                                timestamp_ms,
                                proximadb_data_model::TimeUnit::Millisecond,
                            ),
                            _ => ProximaValue::Timestamp(
                                timestamp_ms,
                                proximadb_data_model::TimeUnit::Millisecond,
                            ),
                        },
                    );
                }
                continue;
            }

            if let Some(value) = existing.props.get(&column.name) {
                row_values.insert(column.name.clone(), value.clone());
            }
        }

        Ok(row_values)
    }

    fn literal_is_null(value: &SqlValueLiteral) -> bool {
        matches!(value, SqlValueLiteral::Null)
    }

    fn primary_key_column(table_schema: &CatalogTableSchema) -> Option<String> {
        // Shared with the record-store index (TD-110 Slice C) so candidate and
        // indexed tuples derive their PK column identically.
        crate::services::record_store::schema_primary_key_column(table_schema)
    }

    /// TD-110 S2: all primary-key columns (composite-aware), in catalog order.
    /// Used by the composite-FK "references parent PK" check and the composite-PK
    /// tombstone decode. Shared with the record-store layer for parity.
    fn primary_key_columns(table_schema: &CatalogTableSchema) -> Vec<String> {
        crate::services::record_store::schema_primary_key_columns(table_schema)
    }

    /// TD-110: the column sets that carry a UNIQUE guarantee — cataloged unique
    /// indexes plus inline `UNIQUE (...)` column constraints. Delegates to the
    /// shared store-layer helper so DmlService candidates and the store's index
    /// enforce exactly the same sets.
    #[allow(dead_code)] // store-layer parity helper; wired by upcoming slice
    fn unique_column_sets(table_schema: &CatalogTableSchema) -> Vec<Vec<String>> {
        crate::services::record_store::schema_unique_column_sets(table_schema)
    }

    /// The record's typed PK tuple, one value per `pk_columns` entry in order —
    /// the input `encode_identity` keys the fenced ConditionalKeyStore on.
    /// `None` when any PK column is absent or non-scalar.
    fn record_primary_key_values(
        record: &ProximaRecord,
        pk_columns: &[String],
    ) -> Option<Vec<ProximaValue>> {
        pk_columns
            .iter()
            .map(|column| match record.props.get(column) {
                Some(ProximaTreeNode::Value(value)) => Some(value.clone()),
                _ => None,
            })
            .collect()
    }

    /// The typed 23505 error for a secondary-UNIQUE conflict (shared by the
    /// INSERT/UPSERT enforcement sequence and UPDATE).
    fn unique_violation(
        table_schema: &CatalogTableSchema,
        conflict: &crate::services::record_store::UniqueConflict,
    ) -> anyhow::Error {
        RelationalConstraintViolation::new(
            RelationalConstraintKind::Unique,
            format!(
                "duplicate key value violates unique constraint on ({}) for table '{}': ({}) already exists",
                conflict.columns.join(", "),
                table_schema.name,
                conflict.tuple.join(", ")
            ),
        )
        .into()
    }

    /// TD-DML-1: the ONE pre-write integrity sequence for row-producing DML
    /// (INSERT and every UPSERT spelling). Runs, in order:
    ///
    /// 1. PRIMARY KEY — within-statement repeat, then per row the F2 fenced
    ///    `ConditionalKeyStore::put_if_absent` claim when wired (ADR-072 D3),
    ///    else the point `get_by_key` probe;
    /// 2. secondary UNIQUE — `build_unique_candidate_sets` +
    ///    `check_unique_conflict` (TD-110);
    /// 3. FOREIGN KEY — `enforce_foreign_keys` (TD-110).
    ///
    /// CHECK / NOT NULL / type constraints are row-local and already ran in
    /// `CatalogRow::validate` when the records were built.
    ///
    /// Returns the fenced PK claims this call made, so the caller can release
    /// them if the subsequent `write_mutations` is rejected before anything is
    /// durable ([`Self::release_pk_claims`]).
    /// If a later step of THIS sequence rejects the statement, the claims are
    /// released here, so a rejected statement leaves no claimed-but-rowless key.
    async fn enforce_row_write_constraints(
        &self,
        table_schema: &CatalogTableSchema,
        table_id: &TableIdentifier,
        records: &[ProximaRecord],
        mode: RowWriteConstraintMode<'_>,
        tenant_context: Option<&TenantContext>,
    ) -> Result<Vec<proximadb_storage_ports::Identity>> {
        let mut fresh_claims: Vec<proximadb_storage_ports::Identity> = Vec::new();
        let outcome = self
            .enforce_row_write_constraints_inner(
                table_schema,
                table_id,
                records,
                mode,
                tenant_context,
                &mut fresh_claims,
            )
            .await;
        match outcome {
            Ok(_) => Ok(fresh_claims),
            Err(error) => {
                self.release_pk_claims(table_schema, &fresh_claims).await;
                Err(error)
            }
        }
    }

    /// Release fenced PK claims this statement made (`cks.tombstone`) when the
    /// statement is known NOT to have landed — rejected by a later integrity
    /// step, or rejected by the store before anything is durable
    /// (`write_mutations` returning `Ok(!success)`, TD-DML-3) — so no
    /// claimed-but-rowless key is left to spuriously reject the next INSERT of
    /// it. Never called for an `Err` from `write_mutations` (durability
    /// unknown; fail closed). No-op without a CKS.
    async fn release_pk_claims(
        &self,
        table_schema: &CatalogTableSchema,
        claims: &[proximadb_storage_ports::Identity],
    ) {
        let Some(cks) = &self.conditional_key_store else {
            return;
        };
        for id in claims {
            if let Err(release_err) = cks
                .tombstone(id, proximadb_storage_ports::Generation(0))
                .await
            {
                warn!(
                    table = %table_schema.name,
                    error = %release_err,
                    "failed to release a fenced PK claim after a rejected write"
                );
            }
        }
    }

    async fn enforce_row_write_constraints_inner(
        &self,
        table_schema: &CatalogTableSchema,
        table_id: &TableIdentifier,
        records: &[ProximaRecord],
        mode: RowWriteConstraintMode<'_>,
        tenant_context: Option<&TenantContext>,
        fresh_claims: &mut Vec<proximadb_storage_ports::Identity>,
    ) -> Result<Vec<bool>> {
        let mut pk_live = vec![false; records.len()];

        // TD-110 Slice B: PRIMARY KEY — reject a key that repeats within this
        // statement OR (INSERT) already exists as a committed row. Composite-PK
        // aware (TD-DML-2): the fenced identity is built from the FULL PK tuple.
        let pk_columns = Self::primary_key_columns(table_schema);
        if !pk_columns.is_empty() {
            let pk_column = pk_columns.join(", ");
            let mut batch_keys: std::collections::HashSet<&str> = std::collections::HashSet::new();
            for (index, record) in records.iter().enumerate() {
                let key = record.oid.as_str();
                if !batch_keys.insert(key) {
                    // ON CONFLICT arbitration (execute_upsert) already turned
                    // every in-statement repeat on an arbiter into a skip, an
                    // update or 21000, so a repeat reaching here is a new row
                    // colliding on a NON-arbiter PK: a duplicate, as in INSERT.
                    return Err(RelationalConstraintViolation::new(
                        RelationalConstraintKind::Unique,
                        format!(
                            "duplicate key value violates primary key '{}' on table '{}': '{}' appears more than once in this INSERT",
                            pk_column, table_schema.name, key
                        ),
                    )
                    .into());
                }
                // TD-DML-3: a DO UPDATE rewrites a row that holds its PK (read
                // under the op-lock); the PK is immutable, so there is nothing
                // to claim.
                if let RowWriteConstraintMode::OnConflict { updated } = mode
                    && updated.contains(key)
                {
                    pk_live[index] = true;
                    continue;
                }
                // F2 (ADR-072 D3): when a fenced ConditionalKeyStore is wired,
                // claim the PK atomically (oid == primary_key_string, so the row
                // is keyed by its own PK) — a live holder means the key exists.
                // Otherwise fall back to the legacy check-then-act `get_by_key`
                // probe. The op-lock is held by the caller for cascade ordering
                // (D3). NB: the claim and the later `write_mutations` row write
                // are not yet a single atomic apply — that is the D11
                // append-only-MVCC follow-up.
                // TD-RELIDEQ-1: CKS fences the DECLARED key's value. A keyless
                // table's identity is its oid (a generated id), so claiming by
                // the `id`/`record_id` fallback value would fence an identity
                // nothing ever releases — take the legacy probe instead.
                let is_live = if let Some(cks) = self
                    .conditional_key_store
                    .as_ref()
                    .filter(|_| Self::table_declares_primary_key(table_schema))
                {
                    use proximadb_storage_ports::{Generation, Oid, PutOutcome};
                    // Key on the F0 typed, order-preserving codec built from the
                    // row's typed PK tuple (every PK column, in catalog order —
                    // TD-DML-2) and its tenant/keyspace scope — not the legacy
                    // oid string (ADR-072 D9).
                    let pk_values = Self::record_primary_key_values(record, &pk_columns)
                        .ok_or_else(|| {
                            anyhow!(
                                "primary key ({}) missing from record for '{}' on table '{}'",
                                pk_column,
                                key,
                                table_schema.name
                            )
                        })?;
                    let id = Self::cks_identity(
                        tenant_context,
                        &record.tenant_id,
                        &table_schema.name,
                        &pk_values,
                    )?;
                    match cks
                        .put_if_absent(&id, &Oid(key.to_string()), Generation(0))
                        .await?
                    {
                        // A held claim normally means a live row. TD-DML-3:
                        // * the holder row is DEAD (TTL-expired) — it occupies
                        //   nothing; the key is free and the existing claim
                        //   covers the new row;
                        // * the holder row is ABSENT — a claim left by a crash
                        //   or an ambiguous write failure. Reconcile lazily:
                        //   only when the store's DURABLE log provably holds no
                        //   live write of the key is the claim released and
                        //   re-taken; otherwise it stays a conflict (fail
                        //   closed — the row may reappear on replay).
                        PutOutcome::Conflict { .. } => {
                            match self
                                .row_state(table_schema, table_id, key, tenant_context)
                                .await?
                            {
                                RowState::Live(_) => true,
                                RowState::Dead => false,
                                RowState::Absent => {
                                    if self
                                        .record_store
                                        .durable_row_write(table_schema, key, tenant_context)
                                        .await?
                                        == Some(false)
                                    {
                                        cks.tombstone(&id, Generation(0)).await?;
                                        match cks
                                            .put_if_absent(
                                                &id,
                                                &Oid(key.to_string()),
                                                Generation(0),
                                            )
                                            .await?
                                        {
                                            PutOutcome::Committed { .. } => {
                                                fresh_claims.push(id);
                                                false
                                            }
                                            PutOutcome::Conflict { .. } => true,
                                        }
                                    } else {
                                        true
                                    }
                                }
                            }
                        }
                        PutOutcome::Committed { .. } => {
                            fresh_claims.push(id);
                            false
                        }
                    }
                } else {
                    // The tenant's partition — the one this INSERT writes.
                    // Probing with `None` looked in the default partition,
                    // missed the existing row in every tenant-scoped session,
                    // and let the duplicate surface later as an untyped store
                    // conflict (42P01 instead of 23505). Only a LIVE row is a
                    // duplicate (mandate #16a, TD-DML-3).
                    matches!(
                        self.row_state(table_schema, table_id, key, tenant_context)
                            .await?,
                        RowState::Live(_)
                    )
                };
                if is_live {
                    return Err(RelationalConstraintViolation::new(
                        RelationalConstraintKind::Unique,
                        format!(
                            "duplicate key value violates primary key '{}' on table '{}': '{}' already exists",
                            pk_column, table_schema.name, key
                        ),
                    )
                    .into());
                }
                pk_live[index] = is_live;
            }
        }

        // TD-110: secondary UNIQUE constraints/indexes — within-statement dedup +
        // cross-existing probe (O(1) on index-backed stores, Slice C). INSERT
        // TD-RELIDEQ-2: only a declared single-column key is read from the oid.
        // excludes nothing (every row is new). ON CONFLICT excludes the rows its
        // DO UPDATE rewrites: an updated row vacates its old UNIQUE values
        // (exactly as UPDATE excludes its target rows), so the probe checks the
        // POST-update row against every OTHER row.
        // TD-RELIDEQ-2 (a14d02e76): only a DECLARED single-column key is read
        // from the oid — the id/record_id fallback is an ordinary column, and a
        // composite key's oid is the whole tuple. The store-side unique index
        // keys the same way, so candidates must too.
        let primary_key = crate::services::record_store::schema_oid_key_column(table_schema);
        let candidate_sets =
            Self::build_unique_candidate_sets(table_schema, records, primary_key.as_deref())?;
        if !candidate_sets.is_empty() {
            let exclude_oids: std::collections::HashSet<String> = match mode {
                RowWriteConstraintMode::Insert => std::collections::HashSet::new(),
                RowWriteConstraintMode::OnConflict { updated } => updated.clone(),
            };
            if let Some(conflict) = self
                .record_store
                .check_unique_conflict(
                    table_schema,
                    &table_id.name,
                    primary_key.as_deref(),
                    &candidate_sets,
                    &exclude_oids,
                    tenant_context,
                )
                .await?
            {
                return Err(Self::unique_violation(table_schema, &conflict));
            }
        }

        // TD-110: FOREIGN KEY references (same-partition cross-table).
        self.enforce_foreign_keys(table_schema, records, tenant_context)
            .await?;

        Ok(pk_live)
    }

    /// TD-110: build the per-set candidate tuples for `records`, rejecting a tuple
    /// that repeats within this statement (NULL tuples exempt). Shared by INSERT
    /// and UPDATE; the caller passes the result to `check_unique_conflict`.
    fn build_unique_candidate_sets(
        table_schema: &CatalogTableSchema,
        records: &[ProximaRecord],
        primary_key: Option<&str>,
    ) -> Result<Vec<crate::services::record_store::UniqueCandidateSet>> {
        // Shared with the INSERT-SELECT native executor so every write path
        // builds UNIQUE candidates identically (TD-110).
        crate::services::record_store::build_unique_candidate_sets(
            table_schema,
            records,
            primary_key,
        )
    }

    /// Maximum CASCADE recursion depth (TD-110 S1). Bounds N-level cascades so a
    /// pathological (or accidentally wide) FK graph cannot exhaust the stack or
    /// spin; a chain this deep is almost certainly a schema error, so it trips a
    /// typed error rather than running.
    const MAX_CASCADE_DEPTH: u32 = 16;

    /// TD-110: enforce ON DELETE referential actions for the rows about to be
    /// removed from `parent_table_id`. For every sibling table in the same
    /// namespace whose single-column FK references this parent's primary key,
    /// apply the catalogued action to the referencing child rows:
    ///   * `NO ACTION` / `RESTRICT` (and absent-action default) → reject the
    ///     DELETE (error) if any referencing child rows remain.
    ///   * `CASCADE` → delete the referencing child rows, **recursing** into
    ///     their children so N-level chains cascade fully (S1).
    ///   * `SET NULL` → clear the child FK column on the referencing rows.
    ///   * `SET DEFAULT` → rejected as unsupported.
    ///
    /// S1: before any mutation, discover the transitive child closure and acquire
    /// DML write locks on it in deterministic `(namespace, name)` order — this
    /// closes the TOCTOU (a concurrent child `INSERT` after the restrict-check /
    /// cascade-scan would orphan) and avoids deadlock between concurrent DELETEs
    /// over overlapping child sets. The parent table's lock is already held by
    /// `execute_delete` for the duration of this call. CASCADE recursion carries
    /// a `recursion_stack` (cycle detection — a cyclic CASCADE chain is a schema
    /// error and is rejected) and a depth guard (`MAX_CASCADE_DEPTH`). Composite
    /// FKs and self-references are skipped; cross-namespace/deferrable semantics
    /// are out of scope. All child resolution is scoped to the SAME
    /// `tenant_context` as the parent DELETE (FKs are intra-tenant).
    async fn enforce_delete_referential_actions(
        &self,
        parent_catalog: &Arc<dyn crate::catalog::Catalog>,
        parent_table_id: &crate::catalog::TableIdentifier,
        parent_schema: &CatalogTableSchema,
        deleted_keys: &[String],
        tenant_context: Option<&TenantContext>,
    ) -> Result<()> {
        // Reject a cyclic CASCADE chain up front, before any mutation, so the
        // error leaves nothing partially deleted. The transitive write locks
        // (in-process op-locks + durable DML locks) for the child set are
        // acquired by the caller, `execute_delete`, and held across this cascade
        // AND the subsequent parent-tombstone write — closing the cross-table
        // TOCTOU for the full critical section (cross-pod via the durable locks,
        // intra-pod via the non-reentrant op-locks).
        self.assert_no_cascade_cycle(
            parent_catalog,
            parent_table_id,
            parent_schema,
            tenant_context,
        )
        .await?;

        self.enforce_delete_referential_actions_inner(
            parent_catalog,
            parent_table_id,
            parent_schema,
            deleted_keys,
            None,
            tenant_context,
            std::collections::HashSet::new(),
            0,
        )
        .await
    }

    /// TD-110 S1: acquire the cross-pod DML write locks for the transitive child
    /// set (a `BTreeSet`, so already in deterministic `(namespace, name)` order)
    /// to close the cross-table TOCTOU across pods. Non-blocking: a conflict
    /// surfaces as a typed `ProximaDBError::DmlLockConflict` (pgwire 55P03 / gRPC
    /// ABORTED) for client retry, and already-acquired guards are released first
    /// so no lock is leaked. Returns an empty vec when no DML lock service is
    /// configured (embedded/test paths — intra-pod serialization is then provided
    /// by the in-process op-locks).
    async fn acquire_cascade_child_dml_locks(
        &self,
        child_set: &std::collections::BTreeSet<(Vec<String>, String)>,
        tenant_context: Option<&TenantContext>,
    ) -> Result<Vec<DmlLockGuard>> {
        if self.dml_lock_service.is_none() || child_set.is_empty() {
            return Ok(Vec::new());
        }
        // BTreeSet iterates in sorted (namespace, name) order — acquire in that
        // order so concurrent DELETEs over overlapping child sets can't deadlock.
        let mut guards: Vec<DmlLockGuard> = Vec::with_capacity(child_set.len());
        for (namespace, name) in child_set {
            let lock_target = TableIdentifier {
                namespace: namespace.clone(),
                name: name.clone(),
            };
            match self
                .acquire_table_dml_lock(&lock_target, tenant_context, LockIntent::Write)
                .await
            {
                Ok(Some(guard)) => guards.push(guard),
                Ok(None) => {} // No lock service configured → locking is a no-op.
                Err(e) => {
                    for guard in guards {
                        guard.release().await;
                    }
                    return Err(e);
                }
            }
        }
        Ok(guards)
    }

    /// TD-110: the child tables (anywhere in the tenant's namespace subtree —
    /// cross-namespace within the tenant, S3) whose (single- or multi-column) FK
    /// references `parent_id`'s full primary key, with the FK columns and action.
    /// Factored out so both the discovery pass and the recursive worker share one
    /// copy of the FK-matching logic. Self-references are excluded; only FKs that
    /// reference the parent's FULL PK (in order) are returned — partial / non-PK
    /// references remain unsupported (S2 scope). TD-RELIDEQ-2: "PK" is the
    /// DECLARED key; an FK may also reference a parent UNIQUE set (the SQL
    /// rule), which is how a keyless parent is referenced.
    async fn child_tables_referencing(
        &self,
        catalog: &Arc<dyn crate::catalog::Catalog>,
        parent_id: &crate::catalog::TableIdentifier,
        parent_schema: &CatalogTableSchema,
        tenant_context: Option<&TenantContext>,
    ) -> Result<Vec<ChildReference>> {
        child_references(
            &self.catalog_manager,
            catalog,
            parent_id,
            parent_schema,
            tenant_context.map(|t| t.tenant_id.as_str()),
        )
        .await
    }

    /// TD-110 S1: the transitive closure of child tables reachable from
    /// `parent_id` via any FK on its declared key or a UNIQUE set (any action,
    /// see [`child_references`]). Used
    /// to size the DML write-lock set before the cascade. Cycle- and
    /// diamond-safe (each table visited once); excludes the parent itself.
    async fn discover_cascade_child_set(
        &self,
        catalog: &Arc<dyn crate::catalog::Catalog>,
        parent_id: &crate::catalog::TableIdentifier,
        parent_schema: &CatalogTableSchema,
        tenant_context: Option<&TenantContext>,
    ) -> Result<std::collections::BTreeSet<(Vec<String>, String)>> {
        let mut result: std::collections::BTreeSet<(Vec<String>, String)> =
            std::collections::BTreeSet::new();
        let mut visited: std::collections::HashSet<(Vec<String>, String)> =
            std::collections::HashSet::new();
        visited.insert((parent_id.namespace.clone(), parent_id.name.clone()));
        let mut frontier: Vec<(crate::catalog::TableIdentifier, CatalogTableSchema)> =
            vec![(parent_id.clone(), parent_schema.clone())];
        while let Some((tid, schema)) = frontier.pop() {
            for ChildReference {
                child_id,
                child_schema,
                ..
            } in self
                .child_tables_referencing(catalog, &tid, &schema, tenant_context)
                .await?
            {
                let key = (child_id.namespace.clone(), child_id.name.clone());
                if visited.insert(key.clone()) {
                    result.insert(key);
                    frontier.push((child_id, child_schema));
                }
                // Already visited (cycle / diamond) → skip; the cascade itself
                // is guarded by the recursion stack + depth limit.
            }
        }
        Ok(result)
    }

    /// TD-110 S1: detect a CASCADE cycle reachable from `parent_id` BEFORE any
    /// lock or mutation, so a cyclic CASCADE chain (a schema error) is rejected
    /// cleanly with no partial deletion. DFS over CASCADE edges only — RESTRICT
    /// / SET NULL don't recurse, so they can't form a cascade cycle. `gray` =
    /// on the current DFS path (a repeat ⇒ cycle); `black` = fully explored
    /// (skip). The recursion-stack check in the inner worker stays as a
    /// defense-in-depth backstop.
    async fn assert_no_cascade_cycle(
        &self,
        catalog: &Arc<dyn crate::catalog::Catalog>,
        parent_id: &crate::catalog::TableIdentifier,
        parent_schema: &CatalogTableSchema,
        tenant_context: Option<&TenantContext>,
    ) -> Result<()> {
        let mut gray: std::collections::HashSet<(Vec<String>, String)> =
            std::collections::HashSet::new();
        let mut black: std::collections::HashSet<(Vec<String>, String)> =
            std::collections::HashSet::new();
        Box::pin(self.assert_no_cascade_cycle_visit(
            catalog,
            parent_id,
            parent_schema,
            tenant_context,
            &mut gray,
            &mut black,
        ))
        .await
    }

    async fn assert_no_cascade_cycle_visit(
        &self,
        catalog: &Arc<dyn crate::catalog::Catalog>,
        id: &crate::catalog::TableIdentifier,
        schema: &CatalogTableSchema,
        tenant_context: Option<&TenantContext>,
        gray: &mut std::collections::HashSet<(Vec<String>, String)>,
        black: &mut std::collections::HashSet<(Vec<String>, String)>,
    ) -> Result<()> {
        let key = (id.namespace.clone(), id.name.clone());
        if black.contains(&key) {
            return Ok(());
        }
        if gray.contains(&key) {
            return Err(anyhow!(
                "ON DELETE cascade cycle detected at table '{}.{}': cyclic CASCADE chains are not supported",
                id.namespace.join("."),
                id.name
            ));
        }
        gray.insert(key.clone());
        for ChildReference {
            child_id,
            child_schema,
            on_delete,
            ..
        } in self
            .child_tables_referencing(catalog, id, schema, tenant_context)
            .await?
        {
            if matches!(
                on_delete,
                Some(proximadb_catalog::ReferentialAction::Cascade)
            ) {
                Box::pin(self.assert_no_cascade_cycle_visit(
                    catalog,
                    &child_id,
                    &child_schema,
                    tenant_context,
                    gray,
                    black,
                ))
                .await?;
            }
        }
        gray.remove(&key);
        black.insert(key);
        Ok(())
    }

    /// The rows of `child`'s table whose FOREIGN KEY values reference one of
    /// `referenced` — parent keys in
    /// [`crate::services::referential::parent_referenced_key_text`] form, which
    /// [`crate::services::referential::child_reference_text`] matches for both
    /// key and UNIQUE references, single- and multi-column. MATCH SIMPLE: a
    /// child with any NULL, absent or non-scalar FK column references nothing.
    async fn find_referencing_rows(
        &self,
        child: &ChildReference,
        parent_schema: &CatalogTableSchema,
        referenced: &std::collections::HashSet<String>,
        tenant_context: Option<&TenantContext>,
    ) -> Result<Vec<ProximaRecord>> {
        let pred = |record: &ProximaRecord| {
            crate::services::referential::record_key_values(record, &child.fk_columns)
                .and_then(|values| {
                    crate::services::referential::child_reference_text(
                        &values,
                        child.referenced_key,
                        &child.references_columns,
                        parent_schema,
                    )
                })
                .is_some_and(|text| referenced.contains(&text))
        };
        let predicate: Option<&proximadb_records::RecordScanPredicate<'_>> = Some(&pred);
        self.record_store
            .scan_records_filtered(
                &child.child_schema,
                TableRecordScanRequest {
                    filter: None,
                    table_id: child.child_id.name.clone(),
                    limit: None,
                    include_vector: true,
                    include_props: true,
                },
                predicate,
                tenant_context,
                #[cfg(feature = "abac-policy")]
                &ReadContext::system(
                    SystemReadReason::ForeignKeyResolution,
                    "dml::referencing_check",
                ),
            )
            .await
    }

    /// TD-RELIDEQ-2: the op-locks (and cross-pod DML locks) for a write that
    /// may change `assigned` columns: the target plus every child referencing
    /// one of them through a UNIQUE set, acquired in the same sorted order as
    /// DELETE's cascade set (non-reentrant op-locks; no lock inversion). Holding
    /// the children keeps a child row referencing an old value from slipping in
    /// mid-statement. Returns those children for the ON UPDATE check.
    async fn lock_unique_referencing_children(
        &self,
        catalog: &Arc<dyn crate::catalog::Catalog>,
        table_id: &TableIdentifier,
        table_schema: &CatalogTableSchema,
        assigned: &[String],
        tenant_context: Option<&TenantContext>,
    ) -> Result<(
        Vec<ChildReference>,
        Vec<tokio::sync::OwnedSemaphorePermit>,
        Vec<DmlLockGuard>,
    )> {
        let children = self
            .children_referencing_columns(catalog, table_id, table_schema, assigned, tenant_context)
            .await?;
        let child_set: std::collections::BTreeSet<(Vec<String>, String)> = children
            .iter()
            .map(|child| {
                (
                    child.child_id.namespace.clone(),
                    child.child_id.name.clone(),
                )
            })
            .collect();
        let mut tables: Vec<TableIdentifier> = child_set
            .iter()
            .map(|(namespace, name)| TableIdentifier {
                namespace: namespace.clone(),
                name: name.clone(),
            })
            .collect();
        tables.push(table_id.clone());
        let op_locks = self.op_locks_sorted(tables).await?;
        let dml_locks = self
            .acquire_cascade_child_dml_locks(&child_set, tenant_context)
            .await?;
        Ok((children, op_locks, dml_locks))
    }

    /// TD-RELIDEQ-2: the direct children whose FOREIGN KEY references, through
    /// a UNIQUE set, a column in `assigned` — the children an UPDATE of those
    /// columns can orphan. Empty without a catalog scan when no assigned column
    /// is in a UNIQUE set (the common UPDATE); a primary-key reference never
    /// qualifies (the key is immutable on UPDATE).
    async fn children_referencing_columns(
        &self,
        catalog: &Arc<dyn crate::catalog::Catalog>,
        table_id: &crate::catalog::TableIdentifier,
        table_schema: &CatalogTableSchema,
        assigned: &[String],
        tenant_context: Option<&TenantContext>,
    ) -> Result<Vec<ChildReference>> {
        // An empty column list (INSERT … VALUES without one) writes every column.
        let writes = |column: &str| {
            assigned.is_empty() || assigned.iter().any(|a| a.eq_ignore_ascii_case(column))
        };
        let touches_unique = crate::services::record_store::schema_unique_column_sets(table_schema)
            .iter()
            .flatten()
            .any(|column| writes(column));
        if !touches_unique {
            return Ok(Vec::new());
        }
        Ok(self
            .child_tables_referencing(catalog, table_id, table_schema, tenant_context)
            .await?
            .into_iter()
            .filter(|child| {
                child.referenced_key == crate::services::referential::ReferencedKey::Unique
                    && child.references_columns.iter().any(|column| writes(column))
            })
            .collect())
    }

    /// TD-RELIDEQ-2: ON UPDATE NO ACTION for UNIQUE references — reject an
    /// UPDATE that removes a referenced value children still use. Values the
    /// statement removes but also re-creates (A→B alongside C→A) stay
    /// referenced, as in PostgreSQL's end-of-statement check.
    async fn enforce_update_referential_actions(
        &self,
        table_schema: &CatalogTableSchema,
        referencing_children: &[ChildReference],
        old_rows: &[ProximaRecord],
        new_rows: &[ProximaRecord],
        tenant_context: Option<&TenantContext>,
    ) -> Result<()> {
        for child in referencing_children {
            let key_texts = |rows: &[ProximaRecord]| -> std::collections::HashSet<String> {
                rows.iter()
                    .filter_map(|row| {
                        crate::services::referential::parent_referenced_key_text(
                            row,
                            child.referenced_key,
                            &child.references_columns,
                            table_schema,
                        )
                    })
                    .collect()
            };
            let after = key_texts(new_rows);
            let removed: std::collections::HashSet<String> = key_texts(old_rows)
                .into_iter()
                .filter(|text| !after.contains(text))
                .collect();
            if removed.is_empty() {
                continue;
            }
            let referencing = self
                .find_referencing_rows(child, table_schema, &removed, tenant_context)
                .await?;
            if referencing.is_empty() {
                continue;
            }
            // Only NO ACTION / RESTRICT are implemented; a declared CASCADE /
            // SET NULL / SET DEFAULT must not be silently enforced as NO ACTION.
            if let Some(
                action @ (proximadb_catalog::ReferentialAction::Cascade
                | proximadb_catalog::ReferentialAction::SetNull
                | proximadb_catalog::ReferentialAction::SetDefault),
            ) = child.on_update
            {
                return Err(anyhow!(
                    "ON UPDATE {action:?} on table '{}' (FOREIGN KEY {}) is not supported",
                    child.child_id.name,
                    child.fk_columns.join(", ")
                ));
            }
            {
                return Err(RelationalConstraintViolation::new(
                    RelationalConstraintKind::ForeignKey,
                    format!(
                        "changing ({}) on table '{}' violates FOREIGN KEY ({}) on table '{}': {} referencing row(s) still use the old value (ON UPDATE NO ACTION)",
                        child.references_columns.join(", "),
                        table_schema.name,
                        child.fk_columns.join(", "),
                        child.child_id.name,
                        referencing.len()
                    ),
                )
                .into());
            }
        }
        Ok(())
    }

    /// TD-RELIDEQ-2: the live rows behind `oids` (props included), for ON
    /// DELETE matching on a UNIQUE reference. A row that is already gone has
    /// nothing left to reference it and is skipped.
    async fn fetch_rows_by_oid(
        &self,
        table_schema: &CatalogTableSchema,
        table_id: &str,
        oids: &[String],
        tenant_context: Option<&TenantContext>,
    ) -> Result<Vec<ProximaRecord>> {
        let mut rows = Vec::with_capacity(oids.len());
        for oid in oids {
            if let Some(row) = self
                .record_store
                .get_by_key(
                    table_schema,
                    TableRecordGetRequest {
                        table_id: table_id.to_string(),
                        key: oid.clone(),
                        include_vector: false,
                        include_props: true,
                    },
                    tenant_context,
                    #[cfg(feature = "abac-policy")]
                    &ReadContext::system(
                        SystemReadReason::ForeignKeyResolution,
                        "dml::referential_action",
                    ),
                )
                .await?
            {
                rows.push(Self::rich_result_to_record(row));
            }
        }
        Ok(rows)
    }

    /// TD-110 S1: recursive worker that applies ON DELETE actions for one level
    /// and, for CASCADE, descends into the deleted children. `ancestors` is the
    /// set of `(namespace, table)` on the path from the root EXCLUDING the
    /// current table — a repeat of the current table on the path is a cycle.
    /// Diamond topologies (one table reached via two parents) are NOT cycles:
    /// the first cascade tombstones the rows, so a later reach scans empty and
    /// naturally skips (idempotent tombstones).
    async fn enforce_delete_referential_actions_inner(
        &self,
        catalog: &Arc<dyn crate::catalog::Catalog>,
        table_id: &crate::catalog::TableIdentifier,
        table_schema: &CatalogTableSchema,
        deleted_keys: &[String],
        deleted_rows: Option<&[ProximaRecord]>,
        tenant_context: Option<&TenantContext>,
        ancestors: std::collections::HashSet<(Vec<String>, String)>,
        depth: u32,
    ) -> Result<()> {
        let self_key = (table_id.namespace.clone(), table_id.name.clone());
        if ancestors.contains(&self_key) {
            return Err(anyhow!(
                "ON DELETE cascade cycle detected at table '{}.{}': cyclic CASCADE chains are not supported",
                table_id.namespace.join("."),
                table_id.name
            ));
        }
        if depth >= Self::MAX_CASCADE_DEPTH {
            return Err(anyhow!(
                "ON DELETE cascade exceeded the maximum depth of {} at table '{}' — likely a schema error",
                Self::MAX_CASCADE_DEPTH,
                table_id.name
            ));
        }
        let deleted_oids: std::collections::HashSet<String> =
            deleted_keys.iter().cloned().collect();
        // TD-RELIDEQ-2: a UNIQUE reference matches children against the deleted
        // rows' referenced VALUES, not their oids. Below the top level the rows
        // are passed in (they are already tombstoned); at the top level the
        // parent rows are still live and are read once, on first need.
        let mut fetched_rows: Option<Vec<ProximaRecord>> = None;

        for child in self
            .child_tables_referencing(catalog, table_id, table_schema, tenant_context)
            .await?
        {
            let deleted: std::collections::HashSet<String> = match child.referenced_key {
                crate::services::referential::ReferencedKey::PrimaryKey => deleted_oids.clone(),
                crate::services::referential::ReferencedKey::Unique => {
                    let rows: &[ProximaRecord] = match deleted_rows {
                        Some(rows) => rows,
                        None => {
                            if fetched_rows.is_none() {
                                fetched_rows = Some(
                                    self.fetch_rows_by_oid(
                                        table_schema,
                                        &table_id.name,
                                        deleted_keys,
                                        tenant_context,
                                    )
                                    .await?,
                                );
                            }
                            fetched_rows.as_deref().unwrap_or(&[])
                        }
                    };
                    rows.iter()
                        .filter_map(|row| {
                            crate::services::referential::parent_referenced_key_text(
                                row,
                                child.referenced_key,
                                &child.references_columns,
                                table_schema,
                            )
                        })
                        .collect()
                }
            };
            if deleted.is_empty() {
                continue;
            }
            let referencing = self
                .find_referencing_rows(&child, table_schema, &deleted, tenant_context)
                .await?;
            if referencing.is_empty() {
                continue;
            }
            let ChildReference {
                child_id,
                child_schema,
                fk_columns,
                on_delete,
                ..
            } = child;

            match on_delete {
                None
                | Some(proximadb_catalog::ReferentialAction::Restrict)
                | Some(proximadb_catalog::ReferentialAction::NoAction) => {
                    return Err(RelationalConstraintViolation::new(
                        RelationalConstraintKind::ForeignKey,
                        format!(
                            "DELETE on table '{}' violates FOREIGN KEY ({}) on table '{}': {} referencing row(s) remain (ON DELETE NO ACTION)",
                            table_id.name,
                            fk_columns.join(", "),
                            child_id.name,
                            referencing.len()
                        ),
                    )
                    .into());
                }
                Some(proximadb_catalog::ReferentialAction::Cascade) => {
                    let now_ns = chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0);
                    // The child OIDs being tombstoned become the deleted-key set
                    // for the next cascade level (grandchildren, etc.).
                    let child_deleted_keys: Vec<String> = referencing
                        .iter()
                        .map(|record| record.oid.clone())
                        .collect();
                    let tombstones = referencing
                        .iter()
                        .map(|record| {
                            Self::build_delete_tombstone_record(&record.oid, &child_schema, now_ns)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let cascaded = tombstones.len();
                    let mutations = tombstones
                        .into_iter()
                        .map(|record| {
                            TableRecordMutation::new(TableRecordMutationKind::Delete, record)
                        })
                        .collect::<Vec<_>>();
                    let result = self
                        .write_record_mutations(&child_schema, mutations, tenant_context)
                        .await?;
                    if !result.success {
                        return Err(anyhow!(
                            "ON DELETE CASCADE failed for child table '{}': {:?}",
                            child_id.name,
                            result.errors
                        ));
                    }
                    self.bump_row_count_stats(
                        &child_id.name,
                        tenant_context.map(|t| t.tenant_id.as_str()),
                        -(cascaded as i64),
                    )
                    .await;
                    // Recurse so grandchildren (and deeper) cascade too. Locks
                    // for the whole closure are already held by the entry. The
                    // call is boxed because async recursion requires it (the
                    // future's size is otherwise unbounded); the depth guard
                    // bounds the recursion to `MAX_CASCADE_DEPTH`.
                    if !child_deleted_keys.is_empty() {
                        let mut child_ancestors = ancestors.clone();
                        child_ancestors.insert(self_key.clone());
                        Box::pin(self.enforce_delete_referential_actions_inner(
                            catalog,
                            &child_id,
                            &child_schema,
                            &child_deleted_keys,
                            Some(&referencing),
                            tenant_context,
                            child_ancestors,
                            depth + 1,
                        ))
                        .await?;
                    }
                }
                Some(proximadb_catalog::ReferentialAction::SetNull) => {
                    // Nulling the FK columns is an UPDATE of the child: when they
                    // are a UNIQUE set referenced in turn, NO ACTION applies to
                    // the grandchildren (locked with the cascade closure).
                    let previous = referencing.clone();
                    let mut updated = Vec::with_capacity(referencing.len());
                    for mut record in referencing {
                        // Null ALL FK columns (standard SET NULL on a composite FK).
                        for fk_col in &fk_columns {
                            record
                                .props
                                .insert(fk_col.clone(), ProximaTreeNode::Value(ProximaValue::Null));
                        }
                        updated.push(record);
                    }
                    let grandchildren = self
                        .children_referencing_columns(
                            catalog,
                            &child_id,
                            &child_schema,
                            &fk_columns,
                            tenant_context,
                        )
                        .await?;
                    self.enforce_update_referential_actions(
                        &child_schema,
                        &grandchildren,
                        &previous,
                        &updated,
                        tenant_context,
                    )
                    .await?;
                    let mutations = updated
                        .into_iter()
                        .map(|record| {
                            TableRecordMutation::new(TableRecordMutationKind::Update, record)
                        })
                        .collect::<Vec<_>>();
                    let result = self
                        .write_record_mutations(&child_schema, mutations, tenant_context)
                        .await?;
                    if !result.success {
                        return Err(anyhow!(
                            "ON DELETE SET NULL failed for child table '{}': {:?}",
                            child_id.name,
                            result.errors
                        ));
                    }
                }
                Some(proximadb_catalog::ReferentialAction::SetDefault) => {
                    return Err(anyhow!(
                        "ON DELETE SET DEFAULT on table '{}' (FOREIGN KEY {}) is not supported",
                        child_id.name,
                        fk_columns.join(", ")
                    ));
                }
            }
        }
        Ok(())
    }

    /// TD-110: enforce FOREIGN KEY references for `records` against parent tables
    /// in the same partition (cross-table state the row-local catalog validator
    /// cannot check). Supported shape: a single- or multi-column FK referencing
    /// the parent's FULL declared key (point lookup on the encoded key, or the
    /// CKS) or one of its UNIQUE sets (the parent's unique index), in order
    /// (TD-RELIDEQ-2). MATCH SIMPLE: any NULL/absent FK column exempts the row.
    /// Any other referenced column set is cleanly rejected.
    async fn enforce_foreign_keys(
        &self,
        table_schema: &CatalogTableSchema,
        records: &[ProximaRecord],
        tenant_context: Option<&TenantContext>,
    ) -> Result<()> {
        for constraint in &table_schema.relational_capabilities.constraints {
            let proximadb_catalog::ColumnConstraint::ForeignKey {
                columns,
                references_table,
                references_columns,
                ..
            } = constraint
            else {
                continue;
            };
            if columns.len() != references_columns.len() {
                return Err(anyhow!(
                    "FOREIGN KEY ({}) on table '{}' has mismatched column counts ({} local vs {} referenced)",
                    columns.join(", "),
                    table_schema.name,
                    columns.len(),
                    references_columns.len()
                ));
            }
            let fk_columns = columns;

            let (parent_catalog, parent_table_id) = self
                .catalog_manager
                .resolve_table_scoped(references_table, tenant_context.map(|t| t.tenant_id.as_str()))
                .await
                .map_err(|err| {
                    anyhow!(
                        "FOREIGN KEY ({}) on table '{}' references table '{}' which cannot be resolved: {err}",
                        fk_columns.join(", "),
                        table_schema.name,
                        references_table
                    )
                })?;
            if !parent_catalog.table_exists(&parent_table_id).await? {
                return Err(anyhow!(
                    "FOREIGN KEY ({}) on table '{}' references missing table '{}'",
                    fk_columns.join(", "),
                    table_schema.name,
                    references_table
                ));
            }
            let parent_schema = parent_catalog.get_table(&parent_table_id).await?;
            // TD-RELIDEQ-2: the referenced columns must be the parent's
            // DECLARED primary key (the row oid) or one of its UNIQUE sets
            // (props values), in order. A keyless parent's `id` is an ordinary
            // column — referenceable only through a UNIQUE constraint.
            let Some(referenced_key) = crate::services::referential::resolve_referenced_key(
                &parent_schema,
                references_columns,
            ) else {
                return Err(anyhow!(
                    "FOREIGN KEY ({}) REFERENCES {}({}) on table '{}' must reference the parent's primary key ({}) or a UNIQUE constraint, in full and in order",
                    fk_columns.join(", "),
                    references_table,
                    references_columns.join(", "),
                    table_schema.name,
                    Self::declared_key_display(&parent_schema)
                ));
            };

            for record in records {
                // MATCH SIMPLE: any NULL, absent, or non-scalar FK column →
                // exempt (no reference required).
                let Some(values) =
                    crate::services::referential::record_key_values(record, fk_columns)
                else {
                    continue;
                };
                let key = encode_primary_key_tuple(&values)?;
                // F5 (ADR-072): when the fenced ConditionalKeyStore is wired,
                // resolve FK existence against the SAME store that fences the
                // parent's PK uniqueness (its `get` was designed for exactly this
                // — "foreign-key existence checks (phase 2) ride this method"),
                // instead of a check-then-act probe on the record store. This
                // makes the child-insert see the authoritative uniqueness index
                // and closes the TOCTOU with a concurrent parent delete. The
                // parent claim is keyed on the full declared-key tuple (TD-DML-2),
                // so single- and multi-column FKs both resolve through the CKS.
                // Only a primary-key reference is fenced there; a UNIQUE
                // reference resolves through the parent's unique index.
                let referenced_exists = if let Some(cks) =
                    self.conditional_key_store.as_ref().filter(|_| {
                        referenced_key == crate::services::referential::ReferencedKey::PrimaryKey
                    }) {
                    let id = Self::cks_identity(
                        tenant_context,
                        &record.tenant_id,
                        &parent_schema.name,
                        &values,
                    )?;
                    // TD-DML-3: a claim is necessary but not sufficient — a
                    // claim whose row is absent (left by a failed write) or
                    // dead (TTL-expired) is no parent.
                    cks.get(&id).await?.is_some()
                        && matches!(
                            self.row_state(&parent_schema, &parent_table_id, &key, tenant_context)
                                .await?,
                            RowState::Live(_)
                        )
                } else {
                    crate::services::referential::referenced_parent_exists(
                        self.record_store.as_ref(),
                        &parent_schema,
                        &parent_table_id.name,
                        referenced_key,
                        references_columns,
                        &values,
                        tenant_context,
                        #[cfg(feature = "abac-policy")]
                        &ReadContext::system(
                            SystemReadReason::ForeignKeyResolution,
                            "dml::fk_check",
                        ),
                    )
                    .await?
                };
                if !referenced_exists {
                    return Err(RelationalConstraintViolation::new(
                        RelationalConstraintKind::ForeignKey,
                        format!(
                            "FOREIGN KEY ({}) on table '{}' violates reference: '{}' is not present in {}({})",
                            fk_columns.join(", "),
                            table_schema.name,
                            key,
                            references_table,
                            references_columns.join(", ")
                        ),
                    )
                    .into());
                }
            }
        }
        Ok(())
    }

    async fn record_by_key(
        &self,
        table_schema: &CatalogTableSchema,
        table_id_name: &str,
        key: String,
        tenant_context: Option<&TenantContext>,
    ) -> Result<Option<ProximaRecord>> {
        let found = self
            .record_store
            .get_by_key(
                table_schema,
                TableRecordGetRequest {
                    table_id: table_id_name.to_string(),
                    key,
                    include_vector: true,
                    include_props: true,
                },
                tenant_context,
                #[cfg(feature = "abac-policy")]
                &ReadContext::system(SystemReadReason::Statistics, "dml [CLIENT-PLACEHOLDER]"),
            )
            .await?;
        Ok(found.map(Self::rich_result_to_record))
    }

    /// The rows a `WHERE` that pins the primary key selects, fetched by key, or `None` when
    /// they have to be scanned for.
    ///
    /// Only sound under a top-level conjunction: `extract_pk_candidate_ids` returns nothing
    /// under a top-level OR, so `id = 5 OR status = 'x'` scans. Each candidate is re-checked
    /// against the FULL tree before it counts as a match.
    async fn records_found_by_key(
        &self,
        table_schema: &CatalogTableSchema,
        table_id_name: &str,
        limit: Option<usize>,
        where_clause: &WhereClause,
        tree: &RelationalPredicateTree,
        tenant_context: Option<&TenantContext>,
    ) -> Result<Option<Vec<ProximaRecord>>> {
        let candidates = self.extract_pk_candidate_ids(where_clause, table_schema)?;
        if candidates.is_empty() {
            return Ok(None);
        }
        // TD-RELIDEQ-1: with no declared key the "key" is the `id`/`record_id`
        // fallback, which equals the record oid only for collections written
        // through the record API. A keyless pgwire row has a generated oid, so a
        // miss there proves nothing: fall through to the predicate scan.
        let key_is_declared = Self::table_declares_primary_key(table_schema);
        let mut fallback_key_missed = false;
        let mut records = Vec::new();
        for key in candidates {
            if limit.is_some_and(|limit| records.len() >= limit) {
                break;
            }
            let Some(record) = self
                .record_by_key(table_schema, table_id_name, key, tenant_context)
                .await?
            else {
                fallback_key_missed |= !key_is_declared;
                continue;
            };
            if Self::eval_predicate_tree(&record, tree, table_schema) {
                records.push(record);
            }
        }
        Ok((!fallback_key_missed).then_some(records))
    }

    /// Resolve the canonical OIDs of the rows an UPDATE/DELETE `WHERE` clause
    /// targets, honoring the FULL predicate (any catalog column), not just the
    /// primary key. Reuses the same predicate evaluator + scan push-down as
    /// SELECT, so mixed `pk = x AND col = y` no longer mutates rows that fail the
    /// non-PK part (the prior silent bug), and non-PK `WHERE` now works.
    async fn resolve_matching_ids(
        &self,
        table_schema: &CatalogTableSchema,
        table_id_name: &str,
        where_clause: &WhereClause,
        tenant_context: Option<&TenantContext>,
    ) -> Result<Vec<String>> {
        let tree = self.where_clause_to_predicate_tree(where_clause, table_schema)?;

        if let Some(records) = self
            .records_found_by_key(
                table_schema,
                table_id_name,
                None,
                where_clause,
                &tree,
                tenant_context,
            )
            .await?
        {
            return Ok(records.into_iter().map(|record| record.oid).collect());
        }

        // No PK predicate: push the full predicate tree into the store scan.
        let pred = |record: &ProximaRecord| Self::eval_predicate_tree(record, &tree, table_schema);
        let predicate: Option<&proximadb_records::RecordScanPredicate<'_>> = Some(&pred);
        let records = self
            .record_store
            .scan_records_filtered(
                table_schema,
                TableRecordScanRequest {
                    filter: predicate_tree_to_filter_expression(&tree, table_schema),
                    table_id: table_id_name.to_string(),
                    limit: None,
                    include_vector: true,
                    include_props: true,
                },
                predicate,
                tenant_context,
                #[cfg(feature = "abac-policy")]
                &ReadContext::system(SystemReadReason::Statistics, "dml [CLIENT-PLACEHOLDER]"),
            )
            .await?;
        Ok(records.into_iter().map(|record| record.oid).collect())
    }

    /// Extract primary-key `=`/`IN` candidate OIDs from a WHERE clause. Returns
    /// an empty Vec (NOT an error) when the clause has no usable PK predicate, so
    /// the caller can fall back to a predicate scan. Candidates are still
    /// re-checked against the full predicate by [`Self::resolve_matching_ids`].
    /// TD-127: extract a single-column equality / non-negated `IN`-list on a
    /// secondary-indexed non-PK column from `where_clause`, returning
    /// `(column, value-texts)` to probe the OLTP secondary index. Value text is
    /// rendered through the SAME [`proxima_value_to_unique_text`] the index uses,
    /// so the probe text matches the indexed text exactly. Returns `None` (scan
    /// fallback) when no such leaf exists.
    ///
    /// OR-safety: only sound under a top-level conjunction — `name = 'x' OR ...`
    /// would under-bound the match set — mirroring [`Self::extract_pk_candidate_ids`].
    fn extract_secondary_index_probe(
        &self,
        where_clause: &WhereClause,
        table_schema: &CatalogTableSchema,
    ) -> Result<Option<(String, Vec<String>)>> {
        if matches!(where_clause.operator, LogicalOperator::Or) && where_clause.conditions.len() > 1
        {
            return Ok(None);
        }
        let indexed = crate::services::record_store::schema_secondary_index_columns(table_schema);
        if indexed.is_empty() {
            return Ok(None);
        }
        // The text an index entry equal to the literal has: the index renders
        // stored values the same way.
        let probe_texts = |name: &str, literals: &[SqlValueLiteral]| {
            let column = table_schema
                .columns
                .iter()
                .find(|column| column.name == name && indexed.contains(&column.name))?;
            Self::probe_values(column, literals)
                .map(|values| values.iter().map(proxima_value_to_unique_text).collect())
        };
        for condition in &where_clause.conditions {
            let (column, texts): (_, Option<Vec<String>>) = match condition {
                Condition::Comparison {
                    column,
                    operator: ComparisonOperator::Equal,
                    value,
                } => (column, probe_texts(column, std::slice::from_ref(value))),
                Condition::In {
                    column,
                    values,
                    negated: false,
                } => (column, probe_texts(column, values)),
                _ => continue,
            };
            if let Some(texts) = texts.filter(|texts| !texts.is_empty()) {
                return Ok(Some((column.clone(), texts)));
            }
        }
        Ok(None)
    }

    /// Whether the table declares a primary key. Without one,
    /// `schema_primary_key_column` falls back to a column named `id` or
    /// `record_id`, which is NOT the record oid for a keyless relational row
    /// (TD-RELIDEQ-1).
    fn table_declares_primary_key(table_schema: &CatalogTableSchema) -> bool {
        !crate::services::record_store::schema_declared_primary_key_columns(table_schema).is_empty()
    }

    /// The declared primary key for error messages; `none` for a keyless table.
    fn declared_key_display(table_schema: &CatalogTableSchema) -> String {
        let columns =
            crate::services::record_store::schema_declared_primary_key_columns(table_schema);
        if columns.is_empty() {
            "none".to_string()
        } else {
            columns.join(", ")
        }
    }

    fn extract_pk_candidate_ids(
        &self,
        where_clause: &WhereClause,
        table_schema: &CatalogTableSchema,
    ) -> Result<Vec<String>> {
        // Only sound under a top-level conjunction: under OR a PK leaf does not
        // bound the match set (`id = 5 OR status = 'x'` matches any id), so force
        // the full scan path. A PK leaf nested under an inner OR yields no
        // top-level candidate below → also scans.
        if matches!(where_clause.operator, LogicalOperator::Or) && where_clause.conditions.len() > 1
        {
            return Ok(Vec::new());
        }
        // The fast-path builds single-key `get_by_key` candidates, which is only
        // sound for a single-column PK. A composite PK would yield a partial
        // candidate (one column's value) that never matches the encoded oid, so
        // return empty and let `resolve_matching_ids` use the predicate scan
        // (which evaluates the full WHERE, incl. every PK column, from props).
        if Self::primary_key_columns(table_schema).len() != 1 {
            return Ok(Vec::new());
        }
        let Some(primary_key_column) = Self::primary_key_column(table_schema) else {
            return Ok(Vec::new());
        };
        let Some(key) = table_schema
            .columns
            .iter()
            .find(|column| column.name == primary_key_column)
        else {
            return Ok(Vec::new());
        };
        let key_texts = |literals: &[SqlValueLiteral]| -> Vec<String> {
            Self::probe_values(key, literals)
                .and_then(|values| values.iter().map(Self::key_text).collect())
                .unwrap_or_default()
        };
        let mut ids = Vec::new();
        for condition in &where_clause.conditions {
            match condition {
                Condition::Comparison {
                    column,
                    operator: ComparisonOperator::Equal,
                    value,
                } if column == &primary_key_column => {
                    ids.extend(key_texts(std::slice::from_ref(value)));
                }
                Condition::In {
                    column,
                    values,
                    negated: false,
                } if column == &primary_key_column => ids.extend(key_texts(values)),
                _ => {}
            }
        }
        ids.sort_unstable();
        ids.dedup();
        Ok(ids)
    }

    /// Convert an UPDATE/DELETE `WhereClause` into a resolved boolean predicate
    /// tree. Columns are resolved against the catalog ONCE here (so per-record
    /// evaluation is infallible); supports AND/OR/nested/BETWEEN/NOT BETWEEN.
    fn where_clause_to_predicate_tree(
        &self,
        where_clause: &WhereClause,
        table_schema: &CatalogTableSchema,
    ) -> Result<RelationalPredicateTree> {
        self.combine_conditions(
            &where_clause.conditions,
            where_clause.operator,
            table_schema,
        )
    }

    /// Combine a list of conditions with the given logical operator.
    #[allow(clippy::expect_used)] // infallible: guarded by len==1 check above
    fn combine_conditions(
        &self,
        conditions: &[Condition],
        operator: LogicalOperator,
        table_schema: &CatalogTableSchema,
    ) -> Result<RelationalPredicateTree> {
        if conditions.is_empty() {
            return Err(anyhow!("WHERE clause has no conditions for UPDATE/DELETE"));
        }
        let mut children = conditions
            .iter()
            .map(|condition| self.condition_to_predicate_tree(condition, table_schema))
            .collect::<Result<Vec<_>>>()?;
        if children.len() == 1
            && let Some(single) = children.pop()
        {
            return Ok(single);
        }
        Ok(match operator {
            LogicalOperator::And => RelationalPredicateTree::And(children),
            LogicalOperator::Or => RelationalPredicateTree::Or(children),
        })
    }

    /// Lower one `Condition` into a resolved predicate tree node. `BETWEEN`
    /// expands to `>= low AND <= high` (negated → `Not`); `Nested` recurses.
    fn condition_to_predicate_tree(
        &self,
        condition: &Condition,
        table_schema: &CatalogTableSchema,
    ) -> Result<RelationalPredicateTree> {
        let leaf = |column: &CatalogColumn, condition| {
            RelationalPredicateTree::Leaf(Box::new(RelationalSelectPredicate {
                column: column.clone(),
                condition,
            }))
        };
        // A comparison with NULL is NULL, which no row satisfies. The WHERE
        // grammar here has no NOT above a comparison (NOT BETWEEN is expanded
        // below), so "never true" is that answer: an empty OR.
        let never = || RelationalPredicateTree::Or(Vec::new());
        // Every constant is read, and its operator found, before a NULL settles
        // the condition: `i IN ('x', NULL)` is 22P02, `t = NULL::date` 42883.
        let comparison = |column: &CatalogColumn,
                          operator: RelationalSelectPredicateOperator,
                          literal: &SqlValueLiteral|
         -> Result<RelationalPredicateTree> {
            Ok(
                match Self::comparison_operand(column, operator.symbol(), literal)? {
                    Some(literal) => leaf(
                        column,
                        RelationalSelectPredicateCondition::Comparison { operator, literal },
                    ),
                    None => never(),
                },
            )
        };
        match condition {
            Condition::Comparison {
                column,
                operator,
                value,
            } => comparison(
                Self::resolve_select_column(table_schema, column)?,
                Self::map_comparison_operator(*operator),
                value,
            ),
            Condition::In {
                column,
                values,
                negated,
            } => {
                let column = Self::resolve_select_column(table_schema, column)?;
                let values = Self::list_operands(column, values)?;
                // `x IN (…, NULL)` is true only through its other values, and
                // `x NOT IN (…, NULL)` is never true.
                let has_null = values.iter().any(Option::is_none);
                let literals: Vec<_> = values.into_iter().flatten().collect();
                if has_null && (*negated || literals.is_empty()) {
                    return Ok(never());
                }
                Ok(leaf(
                    column,
                    RelationalSelectPredicateCondition::In {
                        literals,
                        negated: *negated,
                    },
                ))
            }
            Condition::Like {
                column,
                pattern,
                escape,
                negated,
            } => {
                // `~~` is defined for text only: on a column of any other
                // type there is no operator (42883), whatever the pattern —
                // a NULL pattern included, as PostgreSQL resolves the
                // operator before it folds. The legacy reader used to
                // evaluate it (`i LIKE '1'` matched, and a compound
                // `NOT LIKE NULL OR …` deleted every row).
                let column_type = Self::resolve_select_column(table_schema, column)?;
                let operator = if *negated { "!~~" } else { "~~" };
                match pattern {
                    // A NULL pattern makes LIKE and NOT LIKE unknown.
                    SqlValueLiteral::Null | SqlValueLiteral::TypedNull(ProximaType::String)
                        if matches!(column_type.data_type, ProximaType::String) =>
                    {
                        Ok(never())
                    }
                    SqlValueLiteral::String(text) | SqlValueLiteral::Text(text)
                        if matches!(column_type.data_type, ProximaType::String) =>
                    {
                        Ok(leaf(
                            column_type,
                            RelationalSelectPredicateCondition::Like {
                                pattern: LikeMatcher::with_escape(text, *escape)?,
                                negated: *negated,
                            },
                        ))
                    }
                    // No operator for a column of another type, nor for a
                    // pattern of another type (`text ~~ integer`).
                    _ => Err(undefined_operator(
                        &pg_type_name(&column_type.data_type),
                        operator,
                        &literal_type_name(pattern),
                    )),
                }
            }
            Condition::IsNull { column, negated } => Ok(leaf(
                Self::resolve_select_column(table_schema, column)?,
                RelationalSelectPredicateCondition::IsNull { negated: *negated },
            )),
            Condition::Between {
                column,
                low,
                high,
                negated,
            } => {
                use RelationalSelectPredicateOperator as Op;

                let column = Self::resolve_select_column(table_schema, column)?;
                // `low <= col AND col <= high`. NOT BETWEEN is its two sides
                // (`col < low OR col > high`), NOT `Not(between)`: inverting the
                // AND would make a NULL column value, false through both
                // bounds, evaluate true, where `NOT BETWEEN` is NULL. A NULL
                // bound leaves the first never true and the second its other
                // side.
                Ok(if *negated {
                    RelationalPredicateTree::Or(vec![
                        comparison(column, Op::LessThan, low)?,
                        comparison(column, Op::GreaterThan, high)?,
                    ])
                } else {
                    RelationalPredicateTree::And(vec![
                        comparison(column, Op::GreaterThanOrEqual, low)?,
                        comparison(column, Op::LessThanOrEqual, high)?,
                    ])
                })
            }
            Condition::Nested {
                conditions,
                operator,
            } => self.combine_conditions(conditions, *operator, table_schema),
        }
    }

    fn map_comparison_operator(operator: ComparisonOperator) -> RelationalSelectPredicateOperator {
        match operator {
            ComparisonOperator::Equal => RelationalSelectPredicateOperator::Equal,
            ComparisonOperator::NotEqual => RelationalSelectPredicateOperator::NotEqual,
            ComparisonOperator::LessThan => RelationalSelectPredicateOperator::LessThan,
            ComparisonOperator::LessThanOrEqual => {
                RelationalSelectPredicateOperator::LessThanOrEqual
            }
            ComparisonOperator::GreaterThan => RelationalSelectPredicateOperator::GreaterThan,
            ComparisonOperator::GreaterThanOrEqual => {
                RelationalSelectPredicateOperator::GreaterThanOrEqual
            }
        }
    }

    fn effective_insert_literal(
        column_name: &str,
        value: &SqlValueLiteral,
        table_schema: &CatalogTableSchema,
    ) -> Result<SqlValueLiteral> {
        if !matches!(value, SqlValueLiteral::Default) {
            return Ok(value.clone());
        }

        let Some(column) = table_schema
            .columns
            .iter()
            .find(|column| column.name == column_name)
        else {
            return Err(anyhow!("Column '{}' does not exist", column_name));
        };
        let Some(default_value) = &column.default_value else {
            return Err(anyhow!("Column '{}' has no DEFAULT value", column_name));
        };

        Self::parse_default_literal(default_value)
    }

    fn parse_default_literal(default_value: &str) -> Result<SqlValueLiteral> {
        let without_cast = default_value
            .split_once("::")
            .map(|(value, _)| value)
            .unwrap_or(default_value)
            .trim();
        let trimmed = without_cast
            .strip_prefix('(')
            .and_then(|value| value.strip_suffix(')'))
            .unwrap_or(without_cast)
            .trim();

        if trimmed.eq_ignore_ascii_case("NULL") {
            return Ok(SqlValueLiteral::Null);
        }
        if trimmed.eq_ignore_ascii_case("TRUE") {
            return Ok(SqlValueLiteral::Boolean(true));
        }
        if trimmed.eq_ignore_ascii_case("FALSE") {
            return Ok(SqlValueLiteral::Boolean(false));
        }
        if trimmed.eq_ignore_ascii_case("NOW()")
            || trimmed.eq_ignore_ascii_case("CURRENT_TIMESTAMP")
            || trimmed.eq_ignore_ascii_case("CURRENT_TIMESTAMP()")
        {
            return Ok(SqlValueLiteral::Function {
                name: "CURRENT_TIMESTAMP".to_string(),
                args: Vec::new(),
            });
        }

        if let Some(unquoted) = Self::unquote_sql_string(trimmed) {
            let value = unquoted?;
            if (value.starts_with('{') || value.starts_with('['))
                && let Ok(json) = serde_json::from_str(&value)
            {
                return Ok(SqlValueLiteral::Json(json));
            }
            return Ok(SqlValueLiteral::String(value));
        }

        if let Ok(value) = trimmed.parse::<i64>() {
            return Ok(SqlValueLiteral::Integer(value));
        }
        // A wider number keeps its exact text (see `convert_value_to_dml_literal`).
        if is_number_like(trimmed) {
            return Ok(SqlValueLiteral::NumericText(trimmed.to_string()));
        }
        if (trimmed.starts_with('{') || trimmed.starts_with('['))
            && let Ok(json) = serde_json::from_str(trimmed)
        {
            return Ok(SqlValueLiteral::Json(json));
        }

        Ok(SqlValueLiteral::String(trimmed.to_string()))
    }

    fn unquote_sql_string(value: &str) -> Option<Result<String>> {
        if !(value.len() >= 2 && value.starts_with('\'') && value.ends_with('\'')) {
            return None;
        }

        let mut output = String::new();
        let mut chars = value[1..value.len() - 1].chars().peekable();
        while let Some(ch) = chars.next() {
            if ch == '\'' {
                if chars.peek() == Some(&'\'') {
                    chars.next();
                    output.push('\'');
                } else {
                    return Some(Err(anyhow!("Invalid SQL string literal: {}", value)));
                }
            } else {
                output.push(ch);
            }
        }
        Some(Ok(output))
    }

    /// Convert SqlValueLiteral to string
    fn literal_to_string(val: &SqlValueLiteral) -> Result<String> {
        match val {
            // A NUMERIC token assigned to TEXT is rendered by the numeric
            // output function (`1e3` → `1000`, `5e-1` → `0.5`, `0e1` → `0`),
            // never verbatim; a quoted string keeps its exact text.
            SqlValueLiteral::NumericText(s) => {
                Ok(Self::numeric_output_text(s).unwrap_or_else(|| s.clone()))
            }
            SqlValueLiteral::String(s) | SqlValueLiteral::Text(s) => Ok(s.clone()),
            SqlValueLiteral::Integer(i) => Ok(i.to_string()),
            // A float value assigned to TEXT is rendered by its float output
            // function (float8out / float4out: shortest round-trip digits).
            SqlValueLiteral::Float(f) => Ok(float8_text(*f)),
            SqlValueLiteral::Float32(f) => Ok(float4_text(*f)),
            SqlValueLiteral::Boolean(b) => Ok(b.to_string()),
            SqlValueLiteral::Null => Err(anyhow!("Cannot convert NULL to string")),
            _ => Err(anyhow!("Unsupported value type for string conversion")),
        }
    }

    /// Convert SqlValueLiteral to vector — the ONE non-finite policy:
    /// every query boundary rejects inf/NaN literals, so persisting one
    /// here writes a poison row no query can ever express.
    fn literal_to_vector(val: &SqlValueLiteral) -> Result<Vec<f32>> {
        let ensure_finite = |f: f32| {
            if f.is_finite() {
                Ok(f)
            } else {
                Err(anyhow!("vector elements must be finite"))
            }
        };
        match val {
            SqlValueLiteral::Array(arr) => {
                // NOTE: empty vectors are permitted on the WRITE path (a
                // schema DEFAULT '[]' is legal config; every QUERY boundary
                // rejects empty — the asymmetry is deliberate, develop-
                // compatible, and avoids breaking whole tables).
                arr.iter()
                    .map(|v| match v {
                        SqlValueLiteral::Float(f) => ensure_finite(*f as f32),
                        SqlValueLiteral::Float32(f) => ensure_finite(*f),
                        SqlValueLiteral::Integer(i) => ensure_finite(*i as f32),
                        _ => Err(anyhow!("Vector elements must be numeric")),
                    })
                    .collect()
            }
            SqlValueLiteral::String(value) => {
                // Lazy iterator (an intermediate Vec cost ~36KB per
                // 1536-dim row on the INSERT coercion path); emptiness is
                // checked on the RESULT.
                value
                    .trim()
                    .trim_start_matches('[')
                    .trim_end_matches(']')
                    .split(',')
                    .filter(|part| !part.trim().is_empty())
                    .map(|part| {
                        let f = part
                            .trim()
                            .parse::<f32>()
                            .map_err(|e| anyhow!("Invalid vector element '{}': {}", part, e))?;
                        ensure_finite(f)
                    })
                    .collect()
            }
            _ => Err(anyhow!("Vector column expects array value")),
        }
    }

    /// A literal as the milliseconds a timestamp column of `data_type` keeps
    /// (a TIMESTAMP ignores a written zone; any other type is read as an
    /// instant).
    fn literal_to_timestamp(val: &SqlValueLiteral, data_type: &ProximaType) -> Result<Option<i64>> {
        const INSTANT: ProximaType =
            ProximaType::TimestampTz(proximadb_data_model::TimeUnit::Millisecond);
        match val {
            SqlValueLiteral::Null => Ok(None),
            SqlValueLiteral::Integer(i) => Ok(Some(*i)),
            SqlValueLiteral::String(text) => {
                let data_type = match data_type {
                    ProximaType::Timestamp(_) => data_type,
                    _ => &INSTANT,
                };
                input_text::temporal_microseconds(data_type, text)
                    .transpose()
                    .map(|value| value.map(|micros| micros.div_euclid(1_000)))
            }
            SqlValueLiteral::Function { name, .. } if name.eq_ignore_ascii_case("NOW") => {
                Ok(Some(chrono::Utc::now().timestamp_millis()))
            }
            _ => Err(anyhow!("Invalid timestamp value")),
        }
    }

    /// The type of a named column; text where the table has none of the name.
    fn column_type<'a>(name: &str, table_schema: &'a CatalogTableSchema) -> &'a ProximaType {
        table_schema
            .columns
            .iter()
            .find(|column| column.name == name)
            .map_or(&ProximaType::String, |column| &column.data_type)
    }

    /// A UUID's text in the one form it is stored and keyed by.
    fn uuid_text(text: &str) -> Result<String> {
        proximadb_data_model::parse_uuid_text(text)
            .map(|bytes| proximadb_data_model::uuid_text(&bytes))
            .ok_or_else(|| {
                RelationalConstraintViolation::new(
                    RelationalConstraintKind::InvalidTextRepresentation,
                    format!("invalid input syntax for type uuid: \"{text}\""),
                )
                .into()
            })
    }

    fn literal_to_proxima_value_for_column(
        column_name: &str,
        val: &SqlValueLiteral,
        table_schema: &CatalogTableSchema,
    ) -> Result<ProximaValue> {
        let Some(column) = table_schema
            .columns
            .iter()
            .find(|column| column.name == column_name)
        else {
            return Self::literal_to_proxima_value(val);
        };

        // A boolean for a column of another type is PostgreSQL's 42804 on
        // every write path; a string column alone takes it, as an assignment
        // cast to text.
        if matches!(val, SqlValueLiteral::Boolean(_))
            && !matches!(column.data_type, ProximaType::Boolean | ProximaType::String)
            && let Some(column_type) = pg_column_type_name(&column.data_type)
        {
            return Err(datatype_mismatch(column_name, column_type, "boolean"));
        }
        // So is a typed text for a column of any type but text.
        if matches!(val, SqlValueLiteral::Text(_))
            && !matches!(column.data_type, ProximaType::String)
        {
            let column_type = pg_type_name(&column.data_type);
            return Err(datatype_mismatch(column_name, &column_type, "text"));
        }

        match &column.data_type {
            ProximaType::Boolean => match val {
                SqlValueLiteral::Boolean(value) => Ok(ProximaValue::Boolean(*value)),
                SqlValueLiteral::Null if column.nullable => Ok(ProximaValue::Null),
                // An untyped quoted text is read by boolean's input function
                // (`'true'`, `'1'`, `' off '`), as PostgreSQL reads it.
                SqlValueLiteral::String(text) => match pg_boolean_input(text) {
                    Some(value) => Ok(ProximaValue::Boolean(value)),
                    None => Err(RelationalConstraintViolation::new(
                        RelationalConstraintKind::InvalidTextRepresentation,
                        format!("invalid input syntax for type boolean: \"{text}\""),
                    )
                    .into()),
                },
                // A number for a boolean column is 42804, as PostgreSQL's is.
                SqlValueLiteral::Integer(value) => Err(datatype_mismatch(
                    column_name,
                    "boolean",
                    if i32::try_from(*value).is_ok() {
                        "integer"
                    } else {
                        "bigint"
                    },
                )),
                SqlValueLiteral::NumericText(_) => {
                    Err(datatype_mismatch(column_name, "boolean", "numeric"))
                }
                SqlValueLiteral::Float(_) => Err(datatype_mismatch(
                    column_name,
                    "boolean",
                    "double precision",
                )),
                SqlValueLiteral::Float32(_) => {
                    Err(datatype_mismatch(column_name, "boolean", "real"))
                }
                _ => Err(anyhow!("Column '{}' expects boolean", column_name)),
            },
            ProximaType::Int8 | ProximaType::Int16 | ProximaType::Int32 | ProximaType::Int64 => {
                if matches!(val, SqlValueLiteral::Null) && column.nullable {
                    return Ok(ProximaValue::Null);
                }
                Self::literal_to_column_integer(val, &column.data_type)
            }
            ProximaType::Float32 | ProximaType::Float64 => {
                if matches!(val, SqlValueLiteral::Null) && column.nullable {
                    return Ok(ProximaValue::Null);
                }
                Self::literal_to_column_float(val, &column.data_type)
            }
            ProximaType::String | ProximaType::Uuid => {
                if matches!(val, SqlValueLiteral::Null) && column.nullable {
                    return Ok(ProximaValue::Null);
                }
                let text = Self::literal_to_string(val)?;
                if matches!(column.data_type, ProximaType::Uuid) {
                    Self::uuid_text(&text)
                } else {
                    Ok(text)
                }
                .map(ProximaValue::String)
            }
            ProximaType::Json => {
                let json = match val {
                    SqlValueLiteral::Json(value) => value.clone(),
                    SqlValueLiteral::String(value) => serde_json::from_str(value).map_err(|e| {
                        anyhow!("Column '{}' expects valid JSON/JSONB: {}", column_name, e)
                    })?,
                    SqlValueLiteral::Null if column.nullable => serde_json::Value::Null,
                    _ => Self::literal_to_json(val)?,
                };
                if column.properties.get("json_encoding").map(String::as_str) == Some("jsonb") {
                    Ok(ProximaValue::Jsonb(json))
                } else {
                    Ok(ProximaValue::Json(json))
                }
            }
            ProximaType::DenseVector { .. } => {
                if matches!(val, SqlValueLiteral::Null) && column.nullable {
                    Ok(ProximaValue::Null)
                } else {
                    Self::literal_to_vector(val).map(ProximaValue::DenseVector)
                }
            }
            ProximaType::Binary | ProximaType::BinaryVector { .. } => match val {
                SqlValueLiteral::Binary(value) => Ok(ProximaValue::Binary(value.clone())),
                SqlValueLiteral::Null if column.nullable => Ok(ProximaValue::Null),
                _ => Err(anyhow!("Column '{}' expects binary", column_name)),
            },
            ProximaType::Date => {
                if matches!(val, SqlValueLiteral::Null) && column.nullable {
                    return Ok(ProximaValue::Null);
                }
                Self::literal_to_date_days(val).map(ProximaValue::Date)
            }
            ProximaType::Time(_) => {
                if matches!(val, SqlValueLiteral::Null) && column.nullable {
                    return Ok(ProximaValue::Null);
                }
                let milliseconds = match val {
                    SqlValueLiteral::String(text) => {
                        input_text::temporal_microseconds(&column.data_type, text)
                            .transpose()?
                            .map(|micros| match micros.div_euclid(1_000) {
                                // Arrow and Parquet hold a time below 24:00.
                                86_400_000 => Err(RelationalConstraintViolation::new(
                                    RelationalConstraintKind::FeatureNotSupported,
                                    "storing the time 24:00:00 is not supported",
                                )),
                                milliseconds => Ok(milliseconds),
                            })
                            .transpose()?
                    }
                    _ => None,
                };
                milliseconds
                    .map_or_else(|| Self::literal_to_i64(val), Ok)
                    .map(|value| {
                        ProximaValue::Time(value, proximadb_data_model::TimeUnit::Millisecond)
                    })
            }
            ProximaType::Timestamp(_) => {
                Self::literal_to_timestamp(val, &column.data_type).map(|value| {
                    value
                        .map(|timestamp| {
                            ProximaValue::Timestamp(
                                timestamp,
                                proximadb_data_model::TimeUnit::Millisecond,
                            )
                        })
                        .unwrap_or(ProximaValue::Null)
                })
            }
            ProximaType::TimestampTz(_) => {
                Self::literal_to_timestamp(val, &column.data_type).map(|value| {
                    value
                        .map(|timestamp| {
                            ProximaValue::TimestampTz(
                                timestamp,
                                proximadb_data_model::TimeUnit::Millisecond,
                            )
                        })
                        .unwrap_or(ProximaValue::Null)
                })
            }
            ProximaType::Decimal { precision, scale } => {
                if matches!(val, SqlValueLiteral::Null) && column.nullable {
                    return Ok(ProximaValue::Null);
                }
                // Store the canonical text at the declared scale (`12.5` →
                // `12.50` for DECIMAL(10,2)) so every read path — pgwire rows,
                // Parquet `Decimal128`, Iceberg — agrees, and reject a value
                // that is not a number or overflows the declared precision.
                // Numeric literals reach here as f64 (exact to 15 significant
                // digits; TD-SEAM-1 residual for wider decimals).
                let text = match val {
                    SqlValueLiteral::Float(value) if value.is_finite() => {
                        crate::core::pg_numeric::float8_digits(*value)
                    }
                    SqlValueLiteral::Float32(value) if value.is_finite() => {
                        crate::core::pg_numeric::float4_digits(*value)
                    }
                    other => Self::literal_to_string(other)?,
                };
                // A numeric token's form is read first, as PostgreSQL's
                // numeric input reads it (`0e10000000000` is beyond the
                // format, not 0). Quoted text is read as before.
                if let SqlValueLiteral::NumericText(token) = val
                    && Self::numeric_literal_overflows(token)
                {
                    return Err(Self::numeric_format_overflow());
                }
                proximadb_storage_common::proxima_arrow::canonical_decimal_text(
                    &text, *precision, *scale,
                )
                .map(ProximaValue::Decimal)
                .ok_or_else(|| {
                    let (kind, message) = if DecimalRef::parse(&text).is_some() {
                        (
                            RelationalConstraintKind::NumericValueOutOfRange,
                            format!(
                                "numeric field overflow: \"{text}\" does not fit \
                                 NUMERIC({precision},{scale})"
                            ),
                        )
                    } else {
                        (
                            RelationalConstraintKind::InvalidTextRepresentation,
                            format!("invalid input syntax for type numeric: \"{text}\""),
                        )
                    };
                    RelationalConstraintViolation::new(kind, message).into()
                })
            }
            ProximaType::SparseVector { .. } => Err(anyhow!(
                "Sparse vector DML literal lowering is not implemented for column '{}'",
                column_name
            )),
            // Richer ProximaType variants (unsigned ints, Float16, Symbol,
            // Jsonb, Array, Map, Struct, Interval, Duration, ULID, geo, Null)
            // are not produced by the SQL/catalog type surface; reject DML
            // literal lowering for them rather than silently coercing.
            other => Err(anyhow!(
                "Column '{}' has type {:?} which is not supported for DML literal lowering",
                column_name,
                other
            )),
        }
    }

    fn literal_to_proxima_value(val: &SqlValueLiteral) -> Result<ProximaValue> {
        match val {
            SqlValueLiteral::Null | SqlValueLiteral::TypedNull(_) => Ok(ProximaValue::Null),
            SqlValueLiteral::Boolean(value) => Ok(ProximaValue::Boolean(*value)),
            SqlValueLiteral::Integer(value) => Ok(ProximaValue::Int64(*value)),
            SqlValueLiteral::Float(value) => Ok(ProximaValue::Float64(*value)),
            SqlValueLiteral::Float32(value) => Ok(ProximaValue::Float32(*value)),
            SqlValueLiteral::NumericText(value) => Ok(ProximaValue::Decimal(value.clone())),
            SqlValueLiteral::String(text)
            | SqlValueLiteral::Text(text)
            | SqlValueLiteral::Typed { text, .. } => Ok(ProximaValue::String(text.clone())),
            SqlValueLiteral::Binary(value) => Ok(ProximaValue::Binary(value.clone())),
            SqlValueLiteral::Json(value) => Ok(ProximaValue::Json(value.clone())),
            SqlValueLiteral::Array(values) => values
                .iter()
                .map(Self::literal_to_proxima_value)
                .collect::<Result<Vec<_>>>()
                .map(ProximaValue::Array),
            SqlValueLiteral::Function { name, .. }
                if name.eq_ignore_ascii_case("NOW")
                    || name.eq_ignore_ascii_case("CURRENT_TIMESTAMP") =>
            {
                Ok(ProximaValue::TimestampTz(
                    chrono::Utc::now().timestamp_millis(),
                    proximadb_data_model::TimeUnit::Millisecond,
                ))
            }
            SqlValueLiteral::Default => Err(anyhow!("DEFAULT value is not supported yet")),
            SqlValueLiteral::Parameter(_) => {
                Err(anyhow!("Unbound parameter in literal conversion"))
            }
            SqlValueLiteral::Column(_) => {
                Err(anyhow!("Column reference not supported in value context"))
            }
            SqlValueLiteral::Function { name, .. } => Err(anyhow!("Unsupported function: {name}")),
        }
    }

    /// Shared lexical validation for arithmetic, integer assignment and text output.
    pub(crate) fn decimal_token(text: &str) -> Option<(bool, &str, &str, i64)> {
        let (negative, integer_part, fraction_part, exponent) = decimal_token_parts(text)?;
        Some((
            negative,
            integer_part,
            fraction_part,
            exponent_i64(exponent)?,
        ))
    }

    /// Whether a NUMERIC literal's written form is beyond PostgreSQL's numeric
    /// format — 22003 `value overflows numeric format`, which PostgreSQL
    /// raises at parse analysis before any column or cast reads the value:
    /// an exponent of 2^30 or more in magnitude (`0e10000000000`, where
    /// `0e1000000000` is `0`), a display scale past 16383 digits (`1.0e-16383`),
    /// or a nonzero value with more than 131072 integer digits (`1e131072`,
    /// where `0.1e131072` and `0.01e131073` are `1e131071`). Zero is zero
    /// whatever a positive exponent within the format says.
    pub(crate) fn numeric_literal_overflows(text: &str) -> bool {
        let Some((_, integer_part, fraction_part, exponent)) = decimal_token_parts(text) else {
            return false;
        };
        // An exponent too wide for an i64 is beyond the format, whatever its digits.
        let Some(exponent) = exponent_i64(exponent) else {
            return true;
        };
        if exponent.unsigned_abs() >= 1 << 30 {
            return true;
        }
        let scale = i64::try_from(fraction_part.len()).ok();
        if scale
            .and_then(|digits| digits.checked_sub(exponent))
            .is_some_and(|scale| scale > 16_383)
        {
            return true;
        }
        let digits = format!("{integer_part}{fraction_part}");
        if digits.bytes().all(|byte| byte == b'0') {
            return false;
        }
        // The value's integer digits: the decimal point's position in the
        // digit string (the integer part's width, shifted by the exponent)
        // less the digits before its first significant one.
        let Some(point) = i64::try_from(integer_part.len())
            .ok()
            .and_then(|width| width.checked_add(exponent))
        else {
            return true;
        };
        let leading_zeros = i64::try_from(digits.bytes().take_while(|byte| *byte == b'0').count())
            .unwrap_or(i64::MAX);
        point - leading_zeros > 131_072
    }

    /// 22003 for a NUMERIC literal beyond the numeric format.
    pub(crate) fn numeric_format_overflow() -> anyhow::Error {
        RelationalConstraintViolation::new(
            RelationalConstraintKind::NumericValueOutOfRange,
            "value overflows numeric format",
        )
        .into()
    }

    /// Assign a literal to an integer column as PostgreSQL does: a value
    /// outside the column's type is 22003 (never wrapped into range), a
    /// fractional number rounds half away from zero (`2.5` → 3, as a NUMERIC
    /// literal does), and text is read as `int4in` reads it — surrounding
    /// whitespace ignored, anything else that is not an integer 22P02.
    /// The exact parts of a NUMERIC literal token — `[sign] digits[.digits]
    /// [e[sign]digits]` — with the fraction already rounded half away from
    /// zero, as PostgreSQL's NUMERIC → integer assignment does. `None` when
    /// the text is not that shape or the magnitude exceeds i128 (no integer
    /// column this serves can hold it).
    pub(crate) fn exact_decimal_parts(text: &str) -> Option<(i128, bool)> {
        let (negative, integer_part, fraction_part, exponent) = Self::decimal_token(text)?;
        // Shift the decimal point by the exponent: a positive exponent
        // appends zeros, a negative one moves digits into the fraction.
        let shift = i64::try_from(fraction_part.len())
            .ok()?
            .checked_sub(exponent)?;
        let mut digits = format!("{integer_part}{fraction_part}");
        // Zero is zero whatever its exponent says (`0e200`): no shift of it
        // can leave i128, and it rounds to 0.
        if digits.bytes().all(|byte| byte == b'0') {
            return Some((0, negative));
        }
        let (integer_text, fraction_text) = if shift <= 0 {
            if shift < -100 {
                return None;
            }
            digits.push_str(&"0".repeat(usize::try_from(-shift).ok()?));
            (digits.as_str(), "")
        } else if let Some(at) = usize::try_from(shift).ok().and_then(|shift| {
            if shift <= digits.len() {
                Some(digits.len() - shift)
            } else {
                None
            }
        }) {
            let (integer_text, fraction_text) = digits.split_at(at);
            (integer_text, fraction_text)
        } else {
            // A zero comes between the point and the first digit (`5e-2`): the
            // value is below 0.1.
            return Some((0, negative));
        };
        let integer_text = if integer_text.is_empty() {
            "0"
        } else {
            integer_text
        };
        let mut magnitude: i128 = integer_text.parse().ok()?;
        if !fraction_text.is_empty() && fraction_text.as_bytes()[0] >= b'5' {
            magnitude = magnitude.checked_add(1)?;
        }
        Some((magnitude, negative))
    }

    /// The numeric output function's text of an exact NUMERIC token
    /// (`[sign] digits[.digits][e[sign]digits]`): the value in plain decimal
    /// notation, no exponent (`1e3` → `1000`, `5e-1` → `0.5`, `0e1` → `0`,
    /// `2.5e2` → `250`, `.0e5` → `0`), keeping the token's fractional scale
    /// (`2.50` stays `2.50`). `None` when the token is not that shape or the
    /// expansion is absurdly wide (a sign of a hostile exponent).
    pub(crate) fn numeric_output_text(text: &str) -> Option<String> {
        let (negative, integer_part, fraction_part, exponent) = Self::decimal_token(text)?;
        let digits = format!("{integer_part}{fraction_part}");
        // The output scale: the token's fraction digits less its exponent
        // (`2.50` keeps two, `2.50e1` one, `1e3` none), never below zero.
        let scale = i64::try_from(fraction_part.len())
            .ok()?
            .checked_sub(exponent)?;
        // Zero is zero whatever its exponent says (`0e200`, `.0e5` are `0`),
        // rendered at the output scale (`0.0` is `0.0`).
        if digits.bytes().all(|byte| byte == b'0') {
            if scale <= 0 {
                return Some("0".to_string());
            }
            let scale = usize::try_from(scale).ok()?;
            if scale > 10_000 {
                return None;
            }
            return Some(format!("0.{}", "0".repeat(scale)));
        }
        // The decimal point's position in `digits`: `integer_part.len()` digits
        // before it, shifted by the exponent.
        let point = i64::try_from(integer_part.len()).ok()? + exponent;
        // A hostile exponent (`1e999999999`) must not build a string of that
        // length; the caller keeps the token verbatim instead.
        if !(-10_000..=10_000).contains(&point) {
            return None;
        }
        let mut out = String::with_capacity(digits.len() + 4);
        if negative {
            out.push('-');
        }
        if point <= 0 {
            out.push_str("0.");
            out.extend(std::iter::repeat_n('0', usize::try_from(-point).ok()?));
            out.push_str(&digits);
        } else {
            let point = usize::try_from(point).ok()?;
            // The integer part's leading zeros are not printed (`0.5e1` is 5).
            let integer = if point >= digits.len() {
                let mut integer = digits.clone();
                integer.extend(std::iter::repeat_n('0', point - digits.len()));
                integer
            } else {
                digits[..point].to_string()
            };
            let integer = integer.trim_start_matches('0');
            out.push_str(if integer.is_empty() { "0" } else { integer });
            if point < digits.len() {
                out.push('.');
                out.push_str(&digits[point..]);
            }
        }
        Some(out)
    }

    fn literal_to_column_integer(val: &SqlValueLiteral, ty: &ProximaType) -> Result<ProximaValue> {
        let (type_name, min, max) = match ty {
            ProximaType::Int8 => ("tinyint", i64::from(i8::MIN), i64::from(i8::MAX)),
            ProximaType::Int16 => ("smallint", i64::from(i16::MIN), i64::from(i16::MAX)),
            ProximaType::Int32 => ("integer", i64::from(i32::MIN), i64::from(i32::MAX)),
            ProximaType::Int64 => ("bigint", i64::MIN, i64::MAX),
            other => return Err(anyhow!("{other:?} is not an integer type")),
        };
        let out_of_range = |message: String| -> anyhow::Error {
            RelationalConstraintViolation::new(
                RelationalConstraintKind::NumericValueOutOfRange,
                message,
            )
            .into()
        };
        let type_out_of_range = || out_of_range(format!("{type_name} out of range"));
        let from_float = |number: f64| -> Result<i64> {
            // A float4/float8 value assigned to an integer column rounds
            // half to EVEN (PostgreSQL's float→int assignment is `rint`):
            // 2.5 → 2, 3.5 → 4, 0.5 → 0. A NUMERIC literal never reaches
            // this arm — it is the exact text below, which rounds half away
            // from zero as NUMERIC does.
            let rounded = number.round_ties_even();
            if rounded.is_finite()
                && (-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0).contains(&rounded)
            {
                // In range, checked above: the cast is exact.
                Ok(rounded as i64)
            } else {
                Err(type_out_of_range())
            }
        };
        let value = match val {
            SqlValueLiteral::Integer(value) => *value,
            SqlValueLiteral::Float(value) => from_float(*value)?,
            SqlValueLiteral::Float32(value) => from_float(f64::from(*value))?,
            SqlValueLiteral::NumericText(text) => {
                // The exact NUMERIC token (the parser keeps it as text
                // precisely because an f64 parse wrapped -9223372036854775809
                // into i64::MIN and lost the .5 of 4611686018427387904.5).
                // PostgreSQL reads it as NUMERIC and rounds half away from
                // zero; a magnitude beyond i128 cannot fit any integer type
                // here and is refused.
                let (magnitude, negative) =
                    Self::exact_decimal_parts(text.trim()).ok_or_else(type_out_of_range)?;
                let signed = if negative { -magnitude } else { magnitude };
                let value = i64::try_from(signed).map_err(|_| type_out_of_range())?;
                if value < min || value > max {
                    return Err(type_out_of_range());
                }
                value
            }
            SqlValueLiteral::String(text) => {
                let text_out_of_range = || {
                    out_of_range(format!(
                        "value \"{text}\" is out of range for type {type_name}"
                    ))
                };
                let value = match pg_trim_space(text).parse::<i64>() {
                    Ok(value) => value,
                    Err(error)
                        if matches!(
                            error.kind(),
                            std::num::IntErrorKind::PosOverflow
                                | std::num::IntErrorKind::NegOverflow
                        ) =>
                    {
                        return Err(text_out_of_range());
                    }
                    Err(_) => {
                        return Err(RelationalConstraintViolation::new(
                            RelationalConstraintKind::InvalidTextRepresentation,
                            format!("invalid input syntax for type {type_name}: \"{text}\""),
                        )
                        .into());
                    }
                };
                if value < min || value > max {
                    return Err(text_out_of_range());
                }
                value
            }
            SqlValueLiteral::Null => return Err(anyhow!("Cannot convert NULL to integer")),
            _ => return Err(anyhow!("Expected integer literal")),
        };
        Ok(match ty {
            ProximaType::Int8 => {
                ProximaValue::Int8(i8::try_from(value).map_err(|_| type_out_of_range())?)
            }
            ProximaType::Int16 => {
                ProximaValue::Int16(i16::try_from(value).map_err(|_| type_out_of_range())?)
            }
            ProximaType::Int32 => {
                ProximaValue::Int32(i32::try_from(value).map_err(|_| type_out_of_range())?)
            }
            _ => ProximaValue::Int64(value),
        })
    }

    /// Whether a numeric token's mantissa is all zeros (`0e200`, `0.0e10`,
    /// `-0e-400`): such a value is zero whatever its exponent says, so it is
    /// never an underflow and no shift of it can leave i128.
    fn mantissa_is_zero(text: &str) -> bool {
        let mantissa = text.split(['e', 'E']).next().unwrap_or(text);
        mantissa
            .bytes()
            .all(|byte| !byte.is_ascii_digit() || byte == b'0')
    }

    /// Assign a literal to a REAL / DOUBLE PRECISION column as PostgreSQL
    /// does: text is read with surrounding whitespace ignored (22P02 when it
    /// is not a number), and a finite value the type cannot hold — one that
    /// would become infinity or, being non-zero, zero — is 22003, never stored
    /// rounded to `inf` or `0`. A NUMERIC token is quoted in the message
    /// (float4in / float8in); a float value — a `CAST(… AS float8)` — gets
    /// float84's own `value out of range: overflow|underflow`.
    fn literal_to_column_float(val: &SqlValueLiteral, ty: &ProximaType) -> Result<ProximaValue> {
        let type_name = match ty {
            ProximaType::Float32 => "real",
            ProximaType::Float64 => "double precision",
            other => return Err(anyhow!("{other:?} is not a floating-point type")),
        };
        let invalid = |text: &str| -> anyhow::Error {
            RelationalConstraintViolation::new(
                RelationalConstraintKind::InvalidTextRepresentation,
                format!("invalid input syntax for type {type_name}: \"{text}\""),
            )
            .into()
        };
        let parse = |text: &str| -> Result<f64> {
            pg_trim_space(text)
                .parse::<f64>()
                .map_err(|_| invalid(text))
        };
        let out_of_range = |message: String| -> anyhow::Error {
            RelationalConstraintViolation::new(
                RelationalConstraintKind::NumericValueOutOfRange,
                message,
            )
            .into()
        };
        let quoted_out_of_range = || {
            out_of_range(format!(
                "\"{}\" is out of range for type {type_name}",
                Self::literal_display(val)
            ))
        };
        // A REAL literal is parsed as f32 straight from the text: an f64
        // first parse double-rounds values within 1 ulp of the f32 overflow
        // threshold (`3.4028235677973366e38`, which PostgreSQL stores as
        // FLT_MAX, became infinity here).
        if matches!(ty, ProximaType::Float32)
            && let SqlValueLiteral::NumericText(text) = val
        {
            let real = text.trim().parse::<f32>().map_err(|_| invalid(text))?;
            if (real.is_infinite() && !names_infinity(text))
                || (real == 0.0 && !Self::mantissa_is_zero(text))
            {
                return Err(quoted_out_of_range());
            }
            // A NUMERIC has no negative zero: `-0.0 + 0.0` is `0.0`.
            return Ok(ProximaValue::Float32(real + 0.0));
        }
        // A REAL-width float is already one.
        if matches!(ty, ProximaType::Float32)
            && let SqlValueLiteral::Float32(real) = val
        {
            return Ok(ProximaValue::Float32(*real));
        }
        let text = match val {
            SqlValueLiteral::NumericText(text) | SqlValueLiteral::String(text) => Some(text),
            _ => None,
        };
        let value = match val {
            SqlValueLiteral::Float(value) => *value,
            // PostgreSQL rounds int8 → float the same way.
            SqlValueLiteral::Integer(value) => *value as f64,
            SqlValueLiteral::Float32(value) => f64::from(*value),
            SqlValueLiteral::NumericText(text) => parse(text)? + 0.0,
            SqlValueLiteral::String(text) => parse(text)?,
            SqlValueLiteral::Null => return Err(anyhow!("Cannot convert NULL to float")),
            _ => return Err(anyhow!("Expected numeric literal")),
        };
        // `inf`/`infinity`/`nan` words (any case, optional sign) are the
        // float input function's own spellings and name a value; a float
        // value that carries one (an explicit cast) is kept in either width.
        // A number (`1e309`, `'1e400'`) that parses to a
        // non-finite value is 22003, and so is a non-zero value that
        // underflows to zero (`1e-400`), as float8in / float4in raise it.
        let spelled_non_finite = match val {
            SqlValueLiteral::Float(_) | SqlValueLiteral::Float32(_) => true,
            SqlValueLiteral::String(text) | SqlValueLiteral::NumericText(text) => {
                value.is_nan() || names_infinity(text)
            }
            _ => false,
        };
        if !value.is_finite() && !spelled_non_finite {
            return Err(quoted_out_of_range());
        }
        if value == 0.0 && text.is_some_and(|text| !Self::mantissa_is_zero(text)) {
            return Err(quoted_out_of_range());
        }
        if matches!(ty, ProximaType::Float64) {
            return Ok(ProximaValue::Float64(value));
        }
        // A double narrowing to REAL: overflow and underflow are 22003 with
        // float84's message; a NUMERIC text (parsed as f64 above only when
        // it is a String) is quoted instead.
        let real = value as f32;
        if (value.is_finite() && real.is_infinite()) || (value != 0.0 && real == 0.0) {
            return Err(match val {
                SqlValueLiteral::Float(_)
                | SqlValueLiteral::Float32(_)
                | SqlValueLiteral::Integer(_) => out_of_range(if real.is_infinite() {
                    "value out of range: overflow".to_string()
                } else {
                    "value out of range: underflow".to_string()
                }),
                _ => quoted_out_of_range(),
            });
        }
        Ok(ProximaValue::Float32(real))
    }

    /// The text of a `ProximaValue`, as an error message quotes it.
    fn display_proxima_value(value: &ProximaValue) -> String {
        match value {
            ProximaValue::Int8(value) => value.to_string(),
            ProximaValue::Int16(value) => value.to_string(),
            ProximaValue::Int32(value) => value.to_string(),
            ProximaValue::Int64(value) => value.to_string(),
            ProximaValue::Float32(value) => value.to_string(),
            ProximaValue::Float64(value) => value.to_string(),
            ProximaValue::String(value) => value.clone(),
            other => format!("{other:?}"),
        }
    }

    /// The text of a numeric literal, as an error message quotes it.
    fn literal_display(val: &SqlValueLiteral) -> String {
        match val {
            SqlValueLiteral::Integer(value) => value.to_string(),
            SqlValueLiteral::Float(value) => value.to_string(),
            SqlValueLiteral::Float32(value) => value.to_string(),
            SqlValueLiteral::NumericText(text) | SqlValueLiteral::String(text) => text.clone(),
            other => format!("{other:?}"),
        }
    }

    fn literal_to_i64(val: &SqlValueLiteral) -> Result<i64> {
        match val {
            SqlValueLiteral::Integer(value) => Ok(*value),
            SqlValueLiteral::NumericText(text) => {
                let (magnitude, negative) = Self::exact_decimal_parts(text).ok_or_else(|| {
                    RelationalConstraintViolation::new(
                        RelationalConstraintKind::NumericValueOutOfRange,
                        "bigint out of range".to_string(),
                    )
                })?;
                let signed = if negative { -magnitude } else { magnitude };
                i64::try_from(signed).map_err(|_| {
                    RelationalConstraintViolation::new(
                        RelationalConstraintKind::NumericValueOutOfRange,
                        "bigint out of range".to_string(),
                    )
                    .into()
                })
            }
            SqlValueLiteral::String(value) => value
                .parse()
                .map_err(|e| anyhow!("Invalid integer literal '{}': {}", value, e)),
            SqlValueLiteral::Null => Err(anyhow!("Cannot convert NULL to integer")),
            _ => Err(anyhow!("Expected integer literal")),
        }
    }

    /// Coerce a DML literal to a DATE stored as days since the Unix epoch.
    /// Accepts an integer (already a day count) or an ISO-8601 `YYYY-MM-DD`
    /// string (the form `DATE '1995-02-15'` literals lower to), whose time of
    /// day, where it has one, is dropped. Parsing to a
    /// real day count — rather than stuffing the string in — keeps the column a
    /// true Date32 through materialization, so DataFusion compares it correctly
    /// against `DATE '...'` predicates.
    fn literal_to_date_days(val: &SqlValueLiteral) -> Result<i32> {
        match val {
            SqlValueLiteral::Integer(value) => i32::try_from(*value).map_err(|_| {
                RelationalConstraintViolation::new(
                    RelationalConstraintKind::NumericValueOutOfRange,
                    format!("date day count {value} out of range"),
                )
                .into()
            }),
            SqlValueLiteral::String(text) => input_text::date_days(text),
            SqlValueLiteral::Null => Err(anyhow!("Cannot convert NULL to date")),
            _ => Err(anyhow!(
                "Expected date literal (integer days or 'YYYY-MM-DD')"
            )),
        }
    }

    /// Convert SqlValueLiteral to JSON value
    fn literal_to_json(val: &SqlValueLiteral) -> Result<serde_json::Value> {
        // Allow recursive calls - this is intentional for array processing
        let _ = val; // Suppress unused warning while implementation is pending
        match val {
            SqlValueLiteral::Null => Ok(serde_json::Value::Null),
            SqlValueLiteral::Boolean(b) => Ok(serde_json::Value::Bool(*b)),
            SqlValueLiteral::Integer(i) => Ok(serde_json::Value::Number((*i).into())),
            SqlValueLiteral::Float(f) => serde_json::Number::from_f64(*f)
                .map(serde_json::Value::Number)
                .ok_or_else(|| anyhow!("Invalid float value")),
            SqlValueLiteral::Float32(f) => serde_json::Number::from_f64(f64::from(*f))
                .map(serde_json::Value::Number)
                .ok_or_else(|| anyhow!("Invalid float value")),
            SqlValueLiteral::String(s) | SqlValueLiteral::Text(s) => {
                Ok(serde_json::Value::String(s.clone()))
            }
            // A NUMERIC token too wide for i64: parse exactly (an f64 parse
            // would lose `4611686018427387904.5` to `…904`).
            SqlValueLiteral::NumericText(text) => {
                let number = text
                    .trim()
                    .parse::<serde_json::Number>()
                    .map_err(|e| anyhow!("Invalid number '{text}' for JSON: {e}"))?;
                Ok(serde_json::Value::Number(number))
            }
            SqlValueLiteral::Json(j) => Ok(j.clone()),
            SqlValueLiteral::Array(arr) => {
                let json_arr: Result<Vec<_>> = arr.iter().map(Self::literal_to_json).collect();
                Ok(serde_json::Value::Array(json_arr?))
            }
            _ => Err(anyhow!("Cannot convert to JSON")),
        }
    }
}

/// Adapts [`DmlService`] + an object-store bridge into the DDL-layer
/// [`TableMaterializer`](crate::services::ddl::TableMaterializer) capability, so
/// `ALTER TABLE … MATERIALIZE` can run without `DdlService` depending on the DML
/// service or object storage directly. Boot wires one of these (with the configured
/// warehouse store) into the `DdlService`.
pub struct DmlTableMaterializer {
    dml: Arc<DmlService>,
    bridge: Arc<dyn ObjectStoreBridge>,
    warehouse_root_url: String,
}

impl DmlTableMaterializer {
    /// Build a materializer over `dml`, writing snapshots into `bridge` and publishing
    /// catalog locations rooted at `warehouse_root_url` (the URL the OLAP reader reopens
    /// the same store from).
    pub fn new(
        dml: Arc<DmlService>,
        bridge: Arc<dyn ObjectStoreBridge>,
        warehouse_root_url: impl Into<String>,
    ) -> Self {
        Self {
            dml,
            bridge,
            warehouse_root_url: warehouse_root_url.into(),
        }
    }
}

#[async_trait::async_trait]
impl crate::services::ddl::TableMaterializer for DmlTableMaterializer {
    async fn materialize(
        &self,
        table_name: &str,
        tenant: Option<&str>,
        fence: &dyn crate::services::ddl::PublishFence,
    ) -> Result<String> {
        // Thread the request/connection tenant (TD-113) so the snapshot is scoped
        // and the object prefix is tenant-isolated instead of landing under the
        // DEFAULT_TENANT_PLACEHOLDER. Empty tenant ⇒ None (single-tenant/embedded).
        let tenant_ctx = tenant
            .filter(|t| !t.is_empty())
            .map(TenantContext::for_tenant_id);
        self.dml
            .materialize_table_to_parquet_fenced(
                &*self.bridge,
                &self.warehouse_root_url,
                table_name,
                tenant_ctx.as_ref(),
                fence,
            )
            .await
    }
}

pub(crate) mod input_text;
pub(crate) mod insert_select;
pub mod like_pattern;
mod materialize_append;
mod materialize_dv_plan;
mod materialize_stream;
/// The (metadata version, snapshot LSN) pair a table's `parquet-snapshot`
/// layout records — shared with the OLAP read merge, which serves a
/// deletion-vector base only when the base IS that recorded publication.
#[cfg(feature = "datafusion-integration")]
pub(crate) use materialize_stream::recorded_publication;

/// The distance-kernel metric that computes a catalog `DistanceMetric`.
pub(crate) fn kernel_distance_metric(
    metric: proximadb_distance_types::DistanceMetric,
) -> proximadb_distance_kernel::DistanceMetric {
    use proximadb_distance_kernel::DistanceMetric as Kernel;
    use proximadb_distance_types::DistanceMetric as Catalog;
    match metric {
        Catalog::L2 => Kernel::Euclidean,
        Catalog::Cosine => Kernel::Cosine,
        Catalog::InnerProduct => Kernel::DotProduct,
        Catalog::L1 => Kernel::Manhattan,
    }
}

/// Whether `text` has the shape of a numeric literal (`12`, `-12.5`, `1e3`),
/// for column DEFAULTs: a wider number keeps its exact text instead of going
/// through an f64.
fn is_number_like(text: &str) -> bool {
    let rest = text.strip_prefix(['+', '-']).unwrap_or(text);
    let mantissa = match rest.find(['e', 'E']) {
        Some(at) => {
            let exponent = rest[at + 1..]
                .strip_prefix(['+', '-'])
                .unwrap_or(&rest[at + 1..]);
            if exponent.is_empty() || !exponent.bytes().all(|byte| byte.is_ascii_digit()) {
                return false;
            }
            &rest[..at]
        }
        None => rest,
    };
    let (integer_part, fraction_part) = match mantissa.split_once('.') {
        Some((integer_part, fraction_part)) => (integer_part, fraction_part),
        None => (mantissa, ""),
    };
    let any_digit = !integer_part.is_empty() || !fraction_part.is_empty();
    any_digit
        && integer_part.bytes().all(|byte| byte.is_ascii_digit())
        && fraction_part.bytes().all(|byte| byte.is_ascii_digit())
}

/// Whether a text is one of the words the float input functions read as an
/// infinity, in any case and with a sign.
pub(crate) fn names_infinity(text: &str) -> bool {
    let word = pg_trim_space(text).trim_start_matches(['+', '-']);
    word.eq_ignore_ascii_case("inf") || word.eq_ignore_ascii_case("infinity")
}

/// `text` without the surrounding white space PostgreSQL's numeric input
/// functions (`int4in`, `float8in`, …) skip: C `isspace`, so the vertical tab
/// too, which `str::trim_ascii` keeps.
pub(crate) fn pg_trim_space(text: &str) -> &str {
    text.trim_matches(|c| matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0B' | '\x0C'))
}

/// How PostgreSQL's integer input functions (`int2in`, `int4in`, `int8in`;
/// `numutils.c`) read a text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IntegerInput {
    /// The value, within bigint.
    Value(i64),
    /// Well-formed but beyond bigint (`99999999999999999999`,
    /// `0x1_0000_0000_0000_0000`): out of range for every integer type.
    OutOfRange,
    /// Not an integer's text.
    Invalid,
}

/// Read `text` as PostgreSQL's integer input functions do: the surrounding
/// white space [`pg_trim_space`] skips, an optional sign, then digits —
/// decimal, or with a `0x` / `0o` / `0b` prefix (either case) hexadecimal,
/// octal or binary — that a single `_` may separate wherever a digit, or the
/// prefix, precedes it and a digit follows (`1_000`, `0x1_F`, `0x_7fff` are
/// 1000, 31 and 32767; `1_`, `_1`, `1__000`, `0x`, `1e3`, `2.5` are not
/// integers' text). A parameter's text, and a cast operand, read this way
/// (`'1_000'::int4` is 1000).
pub(crate) fn pg_integer_input(text: &str) -> IntegerInput {
    let Some((negative, magnitude)) = pg_integer_parts(text) else {
        return IntegerInput::Invalid;
    };
    let signed = magnitude
        .and_then(|magnitude| i128::try_from(magnitude).ok())
        .map(|magnitude| if negative { -magnitude } else { magnitude });
    match signed.and_then(|value| i64::try_from(value).ok()) {
        Some(value) => IntegerInput::Value(value),
        None => IntegerInput::OutOfRange,
    }
}

/// The sign and the magnitude of an integer's text, by the grammar of
/// [`pg_integer_input`]; the magnitude is `None` beyond 128 bits. `None` for
/// what is not an integer's text.
fn pg_integer_parts(text: &str) -> Option<(bool, Option<u128>)> {
    let trimmed = pg_trim_space(text);
    let (negative, rest) = match trimmed.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, trimmed.strip_prefix('+').unwrap_or(trimmed)),
    };
    let (base, digits): (u32, &[u8]) = match rest.as_bytes() {
        [b'0', b'x' | b'X', rest @ ..] => (16, rest),
        [b'0', b'o' | b'O', rest @ ..] => (8, rest),
        [b'0', b'b' | b'B', rest @ ..] => (2, rest),
        _ => (10, rest.as_bytes()),
    };
    let mut magnitude = Some(0_u128);
    // An underscore may follow a digit, or the radix prefix, and a digit
    // follows it.
    let mut may_underscore = base != 10;
    let mut ends_in_digit = false;
    for &byte in digits {
        if byte == b'_' && may_underscore {
            may_underscore = false;
            ends_in_digit = false;
            continue;
        }
        let value = char::from(byte).to_digit(base)?;
        magnitude = magnitude
            .and_then(|magnitude| magnitude.checked_mul(u128::from(base)))
            .and_then(|magnitude| magnitude.checked_add(u128::from(value)));
        may_underscore = true;
        ends_in_digit = true;
    }
    ends_in_digit.then_some((negative, magnitude))
}

/// The decimal spelling of a number's text as PostgreSQL's NUMERIC input
/// function (`numeric_in`) reads it: a `_` between two digits is dropped
/// (`1_000.5` is 1000.5) and a `0x`, `0o` or `0b` integer is written in decimal.
/// `None` for what is no number, for a word (`NaN`, `inf`), and for a radix
/// integer beyond 128 bits, which PostgreSQL reads.
pub(crate) fn pg_numeric_input(text: &str) -> Option<String> {
    let text = pg_trim_space(text);
    if DmlService::decimal_token(text).is_some() {
        return Some(text.to_string());
    }
    if let Some((negative, magnitude)) = pg_integer_parts(text) {
        let sign = if negative { "-" } else { "" };
        return magnitude.map(|magnitude| format!("{sign}{magnitude}"));
    }
    let bytes = text.as_bytes();
    let digit = |at: Option<usize>| {
        at.and_then(|at| bytes.get(at))
            .is_some_and(u8::is_ascii_digit)
    };
    let separates = |(at, _): (usize, &str)| digit(at.checked_sub(1)) && digit(at.checked_add(1));
    let plain = text
        .match_indices('_')
        .all(separates)
        .then(|| text.replace('_', ""))?;
    DmlService::decimal_token(&plain).is_some().then_some(plain)
}

/// Read `text` as PostgreSQL's boolean input function (`boolin`) does: the
/// surrounding white space skipped, `true`, `yes`, `on` and `1` true and
/// `false`, `no`, `off` and `0` false, in any case and by any prefix that
/// names one of them (`o` does not); `None` for anything else
/// (22P02). An untyped quoted text assigned to a boolean column and a cast to
/// boolean both read this way.
pub(crate) fn pg_boolean_input(text: &str) -> Option<bool> {
    match pg_trim_space(text).to_ascii_lowercase().as_str() {
        "t" | "tr" | "tru" | "true" | "y" | "ye" | "yes" | "on" | "1" => Some(true),
        "f" | "fa" | "fal" | "fals" | "false" | "n" | "no" | "of" | "off" | "0" => Some(false),
        _ => None,
    }
}

/// Whether `value operator literal` holds for the order of the two.
fn operator_accepts(
    operator: RelationalSelectPredicateOperator,
    ordering: std::cmp::Ordering,
) -> bool {
    match operator {
        RelationalSelectPredicateOperator::Equal => ordering.is_eq(),
        RelationalSelectPredicateOperator::NotEqual => ordering.is_ne(),
        RelationalSelectPredicateOperator::LessThan => ordering.is_lt(),
        RelationalSelectPredicateOperator::LessThanOrEqual => ordering.is_le(),
        RelationalSelectPredicateOperator::GreaterThan => ordering.is_gt(),
        RelationalSelectPredicateOperator::GreaterThanOrEqual => ordering.is_ge(),
    }
}

/// The PostgreSQL name of a column's type as a `datatype_mismatch` message
/// says it (`column "i" is of type integer but expression is of type boolean`);
/// `None` for a type this does not name, whose own arm reports.
fn pg_column_type_name(ty: &ProximaType) -> Option<&str> {
    proximadb_relational_types::pg_type_name(ty)
}

/// PostgreSQL's 42804 for a literal of another type assigned to `column`.
fn datatype_mismatch(column_name: &str, column_type: &str, expression: &str) -> anyhow::Error {
    RelationalConstraintViolation::new(
        RelationalConstraintKind::DatatypeMismatch,
        format!("column \"{column_name}\" is of type {column_type} but expression is of type {expression}"),
    )
    .into()
}

#[cfg(test)]
mod tests;
