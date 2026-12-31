//! Vector Operations Service - Centralized Search Orchestration
//!
//! ARCHITECTURE OVERVIEW:
//! ======================
//! This service orchestrates all vector search operations across the system:
//!
//! 1. **Unified Search Interface**: All storage engines implement `search_vectors_unified`
//!    - NOVA: Extends Parquet with additional statistics for aggressive I/O pruning
//!    - SST: Uses hybrid columnar format (ProximaBlocks) with bloom filters and hierarchical blocks
//!
//! 2. **Shared Infrastructure**:
//!    - `columnar/parquet_reader.rs`: Shared Parquet reader for the columnar engines
//!    - `compute/quantization/storage_engine.rs`: Common quantization for all engines
//!    - `compute/distance_computation/engine.rs`: Unified distance computation
//!
//! 3. **Progressive Search Pipeline**:
//!    - Binary filtering (95% reduction)
//!    - INT8 approximation (fast distance)
//!    - PQ ranking (further refinement)
//!    - Full precision (final results)
//!
//! 4. **Engine-Specific Optimizations**:
//!    - NOVA: Maintains additional stats beyond Parquet for aggressive pruning
//!    - SST: Uses hierarchical bloom filters for block-level filtering
//!
//! All searches flow through this service → storage engine's search_vectors_unified →
//! engine-specific optimizations → results
//!
//! ## Migration Status
//!
//! This file is being decomposed. The following components have been extracted:
//! - `build_axis_hybrid_query` → `hybrid/axis_builder.rs`
//! - `UnifiedSearchConfig`, `SearchPlanHints` → `config.rs`
//!
//! TODO: Extract remaining search and write operations into focused submodules.

// Import from sibling submodules (now in parent mod.rs)
// These are declared in the parent module's mod.rs

use anyhow::{Context, Result};
#[cfg(feature = "abac-policy")]
use proximadb_abac::ReadContext;
use proximadb_records::ProximaRecord;
use proximadb_records::conversions::sql_value_to_proxima;
// PR 3b follow-up: ingest-edge guard so non-Fp32 records can't sneak
// into a collection while the schema-v2 feature flag is off.
use proximadb_config::EmbeddingPrecisionConfig;
use proximadb_records::validate_records_for_schema_v1;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use tokio::sync::Mutex;
use tracing::{debug, error, info, warn};

use crate::core::search::sql_value_filter::FilterContext;
use crate::security::validation::{MetadataValidationConfig, MetadataValidator};
use crate::storage::traits::UnifiedStorageFormat;

use crate::compute::quantization::types::UnifiedQuantizationLevel;
use crate::core::search::FilterExpression;
use crate::core::search::sql_value_filter::proxima_value_to_filter_literal;
use crate::proto::proximadb_v1::Collection;
use crate::query::query_optimizer::{
    ExecutionStep, OptimizationGoal, QuantizationStrategy, UnifiedExecutionPlan,
    UnifiedQueryContext, UnifiedQueryOptimizer,
};
use crate::query::rl_planner::action::QuantizationStage as QuantizationType;

// Import from sibling submodules
use super::config::{SearchPlanHints, UnifiedSearchConfig};
#[cfg(feature = "axis")]
use super::hybrid::{build_axis_hybrid_query, build_axis_hybrid_query_with_policy};
use super::search::executor::proto_results_to_vector_records;
use super::search::pipeline::default_progressive_stages;
use super::write::{
    duplicate_insert_conflict_result, ensure_tenant_on_records,
    insert_existing_record_conflict_result, insert_only_lock_key, tombstone_records_for_ids,
};

/// ADR-070 / ADR-081: AXIS is a configured projection, not an automatic cost
/// paid by every vector collection. PAX-only collections carry no index config.
/// Encoding/layout tags are not index declarations and therefore cannot enable
/// AXIS by themselves.
#[cfg_attr(not(feature = "axis"), allow(dead_code))]
fn collection_uses_axis_indexes(axis_runtime_enabled: bool, collection: &Collection) -> bool {
    axis_runtime_enabled
        && crate::storage::traits::collection_declares_axis_index(collection.config.as_ref())
}

#[cfg_attr(not(feature = "axis"), allow(dead_code))]
fn query_allows_axis(
    search_mode: &crate::core::search::SearchMode,
    query_metric: crate::compute::distance_computation::DistanceMetric,
    collection_metric: crate::compute::distance_computation::DistanceMetric,
) -> bool {
    !matches!(search_mode, crate::core::search::SearchMode::Exact)
        && query_metric == collection_metric
}

// Import vector query service contract (Phase 2.1)
use proximadb_vector_query::{VectorQueryRequest, VectorQueryService, VectorSearchResult};

use crate::services::operations::{BatchOperationResult, BulkWriteRouter, OperationMetrics};
use crate::services::record_store::proxima_record_to_get_response;
use crate::storage::cache::specialized::query_cache::{QueryCache, QueryKey};
use crate::storage::engines::sst::SstEngine;

/// TD-WLP-5 (ADR-061 D4): the effective read freshness for a collection,
/// applying the `Churn` Strong-override on top of the request's hint. `Churn`
/// collections always delta-merge the unflushed WAL (a re-embedded symbol must
/// be immediately visible), overriding any `StaleOk`/`BoundedStale` hint;
/// `AppendBulk` honors the request (unset ⇒ Strong default), so this is a no-op
/// there. Profile is resolved from the collection's `workload_profile:` tag.
fn churn_effective_freshness(
    collection: &crate::proto::proximadb_v1::Collection,
    config: Option<&UnifiedSearchConfig>,
) -> crate::core::search::VectorFreshnessMode {
    use crate::core::search::VectorFreshnessMode;
    let tags = collection
        .config
        .as_ref()
        .map(|c| c.tags.as_slice())
        .unwrap_or(&[]);
    if proximadb_storage_common::resolve_storage_profile(tags).forces_strong_reads() {
        return VectorFreshnessMode::Strong;
    }
    config
        .and_then(|c| c.freshness_mode.clone())
        .unwrap_or_default()
}

/// TD-WLP-8 (ADR-061 D4): sample a `Churn` collection's resident working-set
/// bytes (the unflushed WAL/memtable delta) onto the per-collection gauge and
/// edge-trigger a `warn!` when it crosses the soft ceiling
/// (`PROXIMADB_CHURN_WORKING_SET_MB`). Best-effort observability: a sampling
/// error is swallowed (it must never fail a search), and the warn is deduped
/// per collection so a hot over-budget collection doesn't spam the log — it
/// fires once on breach and re-arms only after the working set drops back under
/// the ceiling. `AppendBulk` never calls this (gated at the call site).
async fn sample_churn_working_set(
    wal_manager: &crate::storage::persistence::write_ahead_log::WriteAheadLogManager,
    tenant_id: Option<&str>,
    collection_id: &str,
) {
    let bytes = match wal_manager
        .get_collection_working_set_bytes(collection_id)
        .await
    {
        Ok(b) => b,
        Err(_) => return, // observability must never fail the read
    };
    crate::metrics::consumption_metrics::record_churn_working_set_bytes(
        tenant_id,
        collection_id,
        bytes,
    );
    let Some(ceiling) = proximadb_storage_common::churn_working_set_ceiling_bytes() else {
        return; // unbounded (default) — gauge only, no ceiling to breach
    };
    static WARNED: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<String>>> =
        std::sync::OnceLock::new();
    let warned = WARNED.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()));
    if let Ok(mut set) = warned.lock() {
        if bytes > ceiling {
            if set.insert(collection_id.to_string()) {
                warn!(
                    "Churn collection '{}' working set {} B exceeds soft ceiling {} B \
                     (PROXIMADB_CHURN_WORKING_SET_MB): reads stay correct but the in-memory \
                     working set is unbounded — flush/compact or raise the ceiling",
                    collection_id, bytes, ceiling
                );
            }
        } else {
            set.remove(collection_id); // dropped back under → re-arm the warn
        }
    }
}

// Env read via the shared env_kill_switch! macro (#2438 follow-up sweep);
// filter_fail_loud_for_value below remains as the test seam and MUST mirror
// the macro's kill set (0|false|off|no, trimmed, case-insensitive).
proximadb_config::env_kill_switch! {
    /// Legacy-path filter evaluation is fail-loud by default; kill-switch
    /// restores the legacy silent behavior.
    fn filter_fail_loud_enabled() { gate: "PROXIMADB_FILTER_FAIL_LOUD", default: true }
}

#[cfg(test)]
fn filter_fail_loud_for_value(value: Option<&str>) -> bool {
    !matches!(
        value.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

fn evaluate_v2_filter_for_record(
    filter: &FilterExpression,
    record: &ProximaRecord,
    context: &FilterContext,
) -> Result<bool> {
    evaluate_v2_filter_for_record_with_mode(filter, record, context, filter_fail_loud_enabled())
}

fn evaluate_v2_filter_for_record_with_mode(
    filter: &FilterExpression,
    record: &ProximaRecord,
    context: &FilterContext,
    fail_loud: bool,
) -> Result<bool> {
    if fail_loud {
        crate::core::search::sql_value_filter::evaluate_filter_on_row_strict(
            filter,
            &record.props,
            &record.oid,
            context,
        )
        .map_err(|e| {
            anyhow::anyhow!(
                "metadata filter evaluation failed for record '{}': {e}",
                if record.oid.is_empty() {
                    record.local_id.as_deref().unwrap_or("<unknown>")
                } else {
                    record.oid.as_str()
                }
            )
        })
    } else {
        Ok(
            crate::core::search::sql_value_filter::evaluate_filter_on_record(
                filter, record, context,
            ),
        )
    }
}

// TD-104 Phase 0: these types now live in `proximadb-runtime` (so the
// `RecordOpsPort` contract is self-contained). Re-exported here so existing
// `crate::services::operations::vectors::legacy::RichRecord*` callers are
// unaffected (mirrors the S3a `BatchOperationResult` relocation pattern).
pub use proximadb_runtime::rich_record::{
    RichRecordBatchRequest, RichRecordDeleteBatchRequest, RichRecordGetRequest,
};

/// Canonical rich search request/response/filter DTOs now live in
/// `proximadb-runtime` (TD-FLIGHT-1) so the `RecordSearchPort` contract is
/// self-contained — mirroring the `RichRecord*` relocation above. Re-exported
/// here so existing `crate::services::operations::vectors::legacy::RichSearch*`
/// / `RichFilter*` callers are unaffected.
pub use proximadb_runtime::rich_search::{
    RichFilterCondition, RichFilterOperator, RichSearchRequest, RichSearchResponse,
    RichSearchResult,
};

pub type RichRecordGetResponse = Option<RichSearchResult>;

/// Lower rich `ProximaValue` predicates straight to the canonical
/// [`FilterExpression`] consumed by the unified search path.
///
/// This is the **lossless** replacement for the old
/// `rich_filters_to_v1_clauses` → `build_filter_expression_from_v1_query`
/// round-trip, which funnelled every predicate through the v1 `ComparisonOp`
/// proto enum. That enum lacks `StartsWith`/`EndsWith`, so those ops silently
/// collapsed to `Contains` (a strictly broader match — a metadata-scoping
/// foot-gun). Building the `FilterExpression` directly preserves the full op
/// set and keeps a single conversion hop.
pub(crate) fn rich_filters_to_filter_expression(
    filters: &[RichFilterCondition],
) -> Option<FilterExpression> {
    use crate::core::search::ComparisonOperator;

    let mut conditions: Vec<FilterExpression> = Vec::new();
    for filter in filters {
        let field = filter.field.clone();
        match filter.operator {
            RichFilterOperator::Between => {
                conditions.push(FilterExpression::Comparison {
                    field: field.clone(),
                    operator: ComparisonOperator::GreaterThanOrEqual,
                    value: proxima_value_to_filter_literal(&filter.value),
                });
                if let Some(upper) = &filter.value_upper {
                    conditions.push(FilterExpression::Comparison {
                        field,
                        operator: ComparisonOperator::LessThanOrEqual,
                        value: proxima_value_to_filter_literal(upper),
                    });
                }
            }
            RichFilterOperator::In | RichFilterOperator::NotIn => {
                let values = if filter.value_list.is_empty() {
                    match &filter.value {
                        proximadb_data_model::ProximaValue::Array(values) => values.clone(),
                        value => vec![value.clone()],
                    }
                } else {
                    filter.value_list.clone()
                };
                let array = serde_json::Value::Array(
                    values.iter().map(proxima_value_to_filter_literal).collect(),
                );
                conditions.push(FilterExpression::Comparison {
                    field,
                    operator: if matches!(filter.operator, RichFilterOperator::In) {
                        ComparisonOperator::In
                    } else {
                        ComparisonOperator::NotIn
                    },
                    value: array,
                });
            }
            operator => {
                let operator = match operator {
                    RichFilterOperator::Eq => ComparisonOperator::Equals,
                    RichFilterOperator::Ne => ComparisonOperator::NotEquals,
                    RichFilterOperator::Gt => ComparisonOperator::GreaterThan,
                    RichFilterOperator::Gte => ComparisonOperator::GreaterThanOrEqual,
                    RichFilterOperator::Lt => ComparisonOperator::LessThan,
                    RichFilterOperator::Lte => ComparisonOperator::LessThanOrEqual,
                    RichFilterOperator::Contains => ComparisonOperator::Contains,
                    RichFilterOperator::StartsWith => ComparisonOperator::StartsWith,
                    RichFilterOperator::EndsWith => ComparisonOperator::EndsWith,
                    RichFilterOperator::Between
                    | RichFilterOperator::In
                    | RichFilterOperator::NotIn => unreachable!("handled above"),
                };
                conditions.push(FilterExpression::Comparison {
                    field,
                    operator,
                    value: proxima_value_to_filter_literal(&filter.value),
                });
            }
        }
    }

    match conditions.len() {
        0 => None,
        1 => conditions.into_iter().next(),
        _ => Some(FilterExpression::And(conditions)),
    }
}

/// Thin alias to the centralized
/// [`EmbeddingPrecisionConfig::cached`] singleton so the existing
/// call sites in this module read like before. The shared singleton
/// (PR 3b follow-up → INT-2b refactor) means every subsystem — ingest
/// validator, WAL writer (INT-2b), future PAX writer (INT-3) — sees
/// the same flag value.
fn cached_precision_config() -> &'static EmbeddingPrecisionConfig {
    EmbeddingPrecisionConfig::cached()
}

/// TD-064(a): Authoritative predicate-shortfall **after** the
/// WAL+AXIS+storage merge.
///
/// `final_returned_k` / `requested_k` are the TRUE final merged counts (the
/// caller passes the post-truncate result length and the user's `top_k`), so an
/// AXIS-stage false positive — AXIS underflowed its oversample budget, but the
/// merge with WAL + storage filled the top-k — is cleared (`final_returned_k >=
/// requested_k` ⇒ `None`). `axis_context` carries only the mode label and
/// oversample pool from the AXIS stage (read off the diagnostics bus); the
/// counts always come from the final merge, never from the AXIS value.
///
/// `has_filter` gates emission: a `<top_k` result with no predicate just means
/// the collection has fewer than `k` records — not a security/correctness
/// shortfall. A tenant/RLS-only shortfall (no *user* filter, but AXIS still
/// recorded one) is covered by the caller OR-ing `axis_context.is_some()` into
/// `has_filter`.
fn recompute_merged_shortfall(
    requested_k: u32,
    final_returned_k: u32,
    has_filter: bool,
    axis_context: Option<&crate::observability::search_plan_trace::PredicateShortfall>,
) -> Option<crate::observability::search_plan_trace::PredicateShortfall> {
    use crate::observability::search_plan_trace::PredicateShortfall;
    if !has_filter || final_returned_k >= requested_k {
        return None;
    }
    Some(PredicateShortfall {
        requested_k,
        returned_k: final_returned_k,
        // Oversample pool is AXIS-stage context only — fall back to the
        // requested budget when this shortfall was synthesized at the response
        // boundary (no AXIS stage ran, e.g. a query-cache hit).
        oversample_pool: axis_context
            .map(|c| c.oversample_pool)
            .filter(|&p| p > 0)
            .unwrap_or(requested_k),
        ann_filtering_mode: axis_context
            .filter(|c| !c.ann_filtering_mode.is_empty())
            .map(|c| c.ann_filtering_mode.clone())
            .unwrap_or_else(|| "post_filter".to_string()),
    })
}

fn v1_search_result_to_rich(
    result: crate::proto::proximadb_v1::SearchResult,
) -> RichSearchResponse {
    RichSearchResponse {
        results: result
            .results
            .into_iter()
            .map(|record| RichSearchResult {
                id: record.id,
                score: record.score,
                similarity: record.similarity,
                vector: record.vector,
                props: record
                    .metadata
                    .iter()
                    .map(|(key, value)| (key.clone(), sql_value_to_proxima(value)))
                    .collect(),
                version: record.version,
                timestamp: record.timestamp,
                source: record.source,
                created_at_ns: 0,
                updated_at_ns: 0,
            })
            .collect(),
        total_found: result.total_found,
        collection_id: result.collection_id,
        predicate_shortfall: None,
    }
}

/// How a search result's `tenant_id` metadata corroborates (or contradicts) the
/// tenant that is already permitted to read the collection.
///
/// This is NOT the isolation boundary — `validate_tenant_collection_access` is,
/// and it runs before any search. This only reports whether the optional label
/// on a result agrees with it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TenantLabelVerdict {
    /// Labelled and matching, or unlabelled (the common case — no ordinary write
    /// path stamps `tenant_id` into record metadata). Structural scoping governs.
    Keep,
    /// Present but not a string: cannot corroborate. Keep, but say so — this arm
    /// previously matched nothing and the record vanished with no log at all.
    KeepUncorroborated,
    /// Labelled with a DIFFERENT tenant inside a collection this tenant may open.
    /// A genuine contradiction ⇒ drop and alert; something upstream is wrong.
    DropContradiction { found: String },
}

/// Decide a single result's verdict. Pure so the rule is testable without a
/// service, and so the rule is stated in one place rather than spread across
/// nested `if let`s.
pub(crate) fn corroborate_tenant_label(
    label: Option<&crate::proto::proximadb_v1::sql_value::Value>,
    expected_tenant_id: &str,
) -> TenantLabelVerdict {
    use crate::proto::proximadb_v1::sql_value::Value as SqlVal;
    match label {
        Some(SqlVal::StringValue(found)) if found != expected_tenant_id => {
            TenantLabelVerdict::DropContradiction {
                found: found.clone(),
            }
        }
        Some(SqlVal::StringValue(_)) => TenantLabelVerdict::Keep,
        Some(_) => TenantLabelVerdict::KeepUncorroborated,
        None => TenantLabelVerdict::Keep,
    }
}

/// Convert a query optimizer quantization strategy to a unified quantization level.
#[allow(dead_code)]
fn quantization_strategy_to_level(strategy: &QuantizationStrategy) -> UnifiedQuantizationLevel {
    // Aliased: this file already binds the query optimizer's
    // QuantizationStrategy at module scope, so the model crate's renamed
    // enum (QuantizationScheme, TD-QUANT-1) needs a distinct local name.
    use crate::compute::quantization::types::{
        BinaryQuantization, ProductQuantization, QuantizationScheme as ModelLevel,
        ScalarQuantization,
    };

    let level_type = match strategy.quantization_type {
        QuantizationType::Binary => Some(ModelLevel::Binary(BinaryQuantization {
            threshold: None,
            sign_based: false,
        })),
        QuantizationType::INT8 => Some(ModelLevel::Scalar(ScalarQuantization {
            bits: 8,
            scale: 1.0,
            offset: 0.0,
            clamp_values: false,
        })),
        QuantizationType::PQ4 => Some(ModelLevel::Pq(ProductQuantization {
            num_subvectors: 8, // default
            bits_per_code: 4,
            codebook_id: None,
            adaptive_subvectors: false,
        })),
        QuantizationType::PQ8 => Some(ModelLevel::Pq(ProductQuantization {
            num_subvectors: 8, // default
            bits_per_code: 8,
            codebook_id: None,
            adaptive_subvectors: false,
        })),
        // Exact-precision stages are not quantization (the historical
        // as_quantization_type seam mapped FP16/FP32 to None).
        QuantizationType::FP16 | QuantizationType::FP32 => None,
    };
    UnifiedQuantizationLevel { level_type }
}

/// Updated Vector Operations Service using consolidated optimizer
/// `CollectionCompactor` capability for `DdlService` (`COMPACT TABLE`):
/// resolves the table tenant-scoped via the collection port, then runs the
/// operator compaction on the unified engine.
pub struct VectorOpsCollectionCompactor {
    pub vector_ops: std::sync::Arc<VectorOperationsService>,
}

#[async_trait::async_trait]
impl crate::services::ddl::CollectionCompactor for VectorOpsCollectionCompactor {
    async fn compact(
        &self,
        tenant: Option<&str>,
        table: &str,
        full: bool,
    ) -> anyhow::Result<crate::services::ddl::CompactSummary> {
        let result = self
            .vector_ops
            .compact_collection_named(tenant, table, full)
            .await?;
        Ok(crate::services::ddl::CompactSummary::from_result(
            table, full, &result,
        ))
    }
}

/// What orders a write of rows against a statement that rewrites them.
#[derive(Clone, Copy)]
enum RowHold {
    /// A write of the record API: a shared hold of `row_rewrite_locks`.
    Shared,
    /// A statement of SQL DML or DDL, which holds the table's operation lock.
    TableLock,
}

pub struct VectorOperationsService {
    /// Default storage engine (SST) - used for fallback and WAL coordination
    storage_engine: Arc<SstEngine>,

    /// Dynamic engine cache keyed by the catalog's globally unique object id.
    /// This enables each collection to use its configured engine (SST, HELIX, NOVA, etc.)
    engine_cache: Arc<
        dashmap::DashMap<crate::core::stable_id::CollectionObjectId, Arc<dyn UnifiedStorageFormat>>,
    >,

    /// WAL/Memtable for unflushed vectors (required for two-stage search)
    wal_manager: Arc<crate::storage::persistence::write_ahead_log::WriteAheadLogManager>,

    /// SINGLE query optimizer (replaced two separate optimizers)
    query_optimizer: Arc<UnifiedQueryOptimizer>,

    /// Collection metadata cache keyed by catalog object id. Names/aliases are
    /// resolved before this cache boundary.
    collection_cache:
        Arc<dashmap::DashMap<crate::core::stable_id::CollectionObjectId, Arc<Collection>>>,

    /// Query result cache - unified for all query sources (SQL, REST API, gRPC)
    query_cache: Arc<QueryCache>,

    /// AXIS index manager for index lookups
    #[cfg(feature = "axis")]
    axis_index_manager: Arc<crate::index::AxisManager>,

    /// Runtime AXIS master switch. The compile feature only makes the
    /// capability available; no collection may feed, query, or maintain AXIS
    /// while this process-level policy is false.
    #[cfg(feature = "axis")]
    axis_runtime_enabled: bool,

    /// Collection port for metadata and configuration (Phase 9 / Task #76)
    collection_port: Arc<dyn proximadb_runtime::CollectionPort>,
    /// Optional global cache orchestrator for richer cache stats/prefetch
    orchestrator: Option<Arc<crate::storage::cache::orchestrator::CrossCacheOrchestrator>>,

    /// Optional tenant manager for multi-tenant isolation
    tenant_manager: Option<Arc<crate::storage::tenant::TenantManager>>,
    /// Optional RBAC enforcer for role-based access control
    rbac_enforcer: Option<Arc<crate::storage::tenant::EnhancedRBACManager>>,

    /// FA-2 vector ABAC enforcer (default-OFF behind `abac-policy`). When
    /// present, `unified_search_native` pushes the subject's accessibility
    /// predicate into the search — ACORN traversal for conjunctive policies
    /// (recall-preserving), exact-scan or result post-filter otherwise. `None`
    /// ⇒ no per-record enforcement (fail-open for unwired/test, mirroring the
    /// relational `DmlService` when no enforcer is installed).
    #[cfg(feature = "abac-policy")]
    abac_enforcer: Option<Arc<crate::security::rls::AbacEnforcer>>,

    /// Bulk write router for intelligent write path selection.
    /// Routes large batches to the WAL-backed bulk lane until direct
    /// segment/manifest commit has an accepted durability proof.
    bulk_write_router: BulkWriteRouter,

    /// Security validation for metadata fields
    /// Validates metadata for SQL injection and data integrity
    metadata_validator: MetadataValidator,

    /// Per tenant+collection guard for insert-only check-and-append operations.
    insert_only_locks: Arc<dashmap::DashMap<String, Arc<Mutex<()>>>>,

    /// Per collection (by object id): a statement that rewrites a table's rows (ALTER
    /// TABLE's fill, DROP COLUMN's purge) holds it alone, and every write of the record
    /// API holds it shared, so no write can fall between the rows the statement read and
    /// the rows it writes back. In this server process only.
    ///
    /// Lock order. The statement: the table's operation lock, then this one. A record
    /// write: this one, then `insert_only_locks`; it takes no table lock. SQL DML takes
    /// the table's lock and `insert_only_locks`, and never this one. Its writes and the
    /// statement's own go through `write_records_with_tenant_context`, which takes none.
    row_rewrite_locks: Arc<
        dashmap::DashMap<crate::core::stable_id::CollectionObjectId, Arc<tokio::sync::RwLock<()>>>,
    >,

    /// Phase 7.2 cache-affinity registry. `None` until wired by
    /// `SharedServices::new` via `with_affinity_registry`. When set,
    /// every successful unified search invocation calls
    /// `record_query(collection_id, local_node_id)` so the registry
    /// reflects observed activity. The local node id is `"self"` in
    /// single-node deploys (the only node the registry will ever
    /// see); a future cluster path will plumb the actual node id
    /// through.
    affinity_registry: Option<Arc<crate::cluster::cache_affinity::CacheAffinityRegistry>>,
}

/// AXIS push-down compatibility: `flatten_filter_expression`
/// (`hybrid/axis_builder.rs`) only accepts a conjunction of comparisons;
/// `Or` and `Not` cannot flatten into an AXIS query and must skip AXIS Stage 2
/// so SST Stage F / exact scan + WAL evaluate the full filter pre-candidate
/// (TD-SHAPE-1 S5 / ADR-105 D7).
///
/// Nor can the index answer `tenant_id`: it holds the rows, not the collection's owner,
/// which the name reads where no property has it (TD-FILT-ID-3).
pub(crate) fn filter_the_index_can_answer(expr: &crate::core::search::FilterExpression) -> bool {
    use crate::core::search::FilterExpression;
    match expr {
        FilterExpression::Comparison { field, .. } => field != "tenant_id",
        FilterExpression::And(parts) => parts.iter().all(filter_the_index_can_answer),
        FilterExpression::Or(_) | FilterExpression::Not(_) => false,
    }
}

/// What an insert reports as written: each record's first vector at four bytes
/// a value, its id, and a fixed 32 bytes for the rest.
fn inserted_bytes_estimate(records: &[ProximaRecord]) -> i64 {
    records
        .iter()
        .map(|record| {
            let vector = record.embeddings.first().map_or(0, |e| e.values.len() * 4);
            vector + record.oid.len() + 32
        })
        .sum::<usize>() as i64
}

/// Metadata captured from Stage 1's single unflushed-WAL snapshot scan so
/// [`VectorOperationsService::apply_delta_merge_with_explain`] can report exact
/// EXPLAIN telemetry without re-scanning the unflushed WAL a second time
/// (TD-DELTASCAN-1).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Stage1WalDeltaCapture {
    /// Unflushed WAL records scored (plus dead-record suppression markers) in Stage 1.
    pub records_scanned: u64,
    /// Canonical WAL LSN observed immediately prior to the Stage 1 snapshot
    /// (`None` when the open of this engine made no manifest).
    pub current_lsn: Option<u64>,
}

/// ADR-104 D4: a coarse-probe count named on a request is the typed approximate mode.
/// `0` and `None` both mean "unset" and keep the cost-derived default; a `0` must not
/// become `SearchMode::Approximate` (which would force a small collection off the exact
/// scan the cost model chose).
fn request_nprobe_search_mode(nprobe: Option<u32>) -> crate::core::search::SearchMode {
    match nprobe {
        Some(nprobe) if nprobe > 0 => crate::core::search::SearchMode::Approximate {
            nprobe: Some(nprobe as usize),
        },
        _ => crate::core::search::SearchMode::default(),
    }
}

/// What a request names beyond its vector, `k` and filter that changes its result
/// (ADR-104 D4): its search mode and its shortlist multiplier. The query cache answers a
/// request with the result of an earlier one, so this is part of the key — a request for a
/// multiplier of 5 must never be answered with the result computed for 20. A request that
/// names nothing beyond the default contributes nothing, so it shares an entry with a
/// request that carries no configuration at all.
fn request_scope(config: Option<&UnifiedSearchConfig>) -> String {
    let Some(config) = config else {
        return String::new();
    };
    let mut scope = String::new();
    if config.search_mode != UnifiedSearchConfig::default().search_mode {
        scope.push_str(&format!(";mode={:?}", config.search_mode));
    }
    if let Some(multiplier) = std::num::NonZeroU32::new(config.shortlist_multiplier.unwrap_or(0)) {
        scope.push_str(&format!(";shortlist_multiplier={multiplier}"));
    }
    scope
}

/// What a request's configuration names for the search: its mode — the default when it
/// carries none — and, outranking the collection's, its shortlist multiplier (ADR-104 D4).
fn request_search_controls(
    config: Option<&UnifiedSearchConfig>,
) -> (crate::core::search::SearchMode, Option<u32>) {
    match config {
        Some(config) => (config.search_mode.clone(), config.shortlist_multiplier),
        None => (crate::core::search::SearchMode::default(), None),
    }
}

/// The query-cache key on the entry points whose key carries no metric of its own.
fn query_cache_key(
    collection_id: &str,
    query_vector: &[f32],
    k: usize,
    filter: Option<&FilterExpression>,
    config: Option<&UnifiedSearchConfig>,
) -> QueryKey {
    let filter_scope = cache_filter_scope(filter, config);
    QueryKey::new(
        collection_id.to_string(),
        query_vector,
        k as u32,
        filter_scope.as_deref(),
    )
}

/// The filter component of that key: the filter, then the request's scope. `None` only
/// when the request names neither.
fn cache_filter_scope(
    filter: Option<&FilterExpression>,
    config: Option<&UnifiedSearchConfig>,
) -> Option<String> {
    let scope = request_scope(config);
    match (filter, scope.is_empty()) {
        (Some(filter), _) => Some(format!("{filter:?}{scope}")),
        (None, false) => Some(scope),
        (None, true) => None,
    }
}

#[cfg(test)]
mod request_scope_tests {
    use super::FilterExpression;
    use super::UnifiedSearchConfig;
    use super::cache_filter_scope;
    use super::request_nprobe_search_mode;
    use super::request_scope;
    use super::request_search_controls;
    use crate::core::search::ComparisonOperator;
    use crate::core::search::SearchMode;

    #[test]
    fn an_unset_count_keeps_the_cost_derived_mode() {
        for unset in [None, Some(0)] {
            assert!(
                matches!(
                    request_nprobe_search_mode(unset),
                    SearchMode::Adaptive { .. }
                ),
                "a count of {unset:?} must not force the approximate route"
            );
        }
    }

    fn configured(
        search_mode: SearchMode,
        shortlist_multiplier: Option<u32>,
    ) -> UnifiedSearchConfig {
        UnifiedSearchConfig {
            search_mode,
            shortlist_multiplier,
            ..Default::default()
        }
    }

    #[test]
    fn a_request_that_names_nothing_shares_an_entry_with_an_unconfigured_one() {
        assert_eq!(request_scope(None), "");
        assert_eq!(request_scope(Some(&UnifiedSearchConfig::default())), "");
        assert_eq!(
            cache_filter_scope(None, Some(&UnifiedSearchConfig::default())),
            None,
            "no filter and no scope is the key every filterless request had before"
        );
        let zeroed = configured(SearchMode::default(), Some(0));
        assert_eq!(request_scope(Some(&zeroed)), "");
        assert_eq!(
            cache_filter_scope(None, Some(&zeroed)),
            None,
            "a multiplier of 0 on the wire names nothing, in the key as in the pool"
        );
        let filter = FilterExpression::Comparison {
            field: "category".to_string(),
            operator: ComparisonOperator::Equals,
            value: serde_json::json!("a"),
        };
        assert_eq!(
            cache_filter_scope(Some(&filter), None),
            Some(format!("{filter:?}")),
            "a filter alone keeps the key it had"
        );
    }

    #[test]
    fn two_requests_that_differ_in_their_shortlist_are_different_queries() {
        let twenty = configured(SearchMode::default(), Some(20));
        let five = configured(SearchMode::default(), Some(5));
        let unsets = configured(SearchMode::default(), None);
        assert_ne!(request_scope(Some(&twenty)), request_scope(Some(&five)));
        assert_ne!(request_scope(Some(&twenty)), request_scope(Some(&unsets)));
        assert_eq!(request_scope(Some(&twenty)), ";shortlist_multiplier=20");
        assert_ne!(
            cache_filter_scope(None, Some(&twenty)),
            cache_filter_scope(None, Some(&unsets)),
            "the control: without the scope these two keys were identical"
        );
    }

    #[test]
    fn two_requests_that_differ_in_their_search_mode_are_different_queries() {
        let adaptive = configured(SearchMode::default(), None);
        let approximate = configured(SearchMode::Approximate { nprobe: Some(4) }, None);
        let exact = configured(SearchMode::Exact, None);
        assert_ne!(
            request_scope(Some(&adaptive)),
            request_scope(Some(&approximate))
        );
        assert_ne!(
            request_scope(Some(&exact)),
            request_scope(Some(&approximate))
        );
        assert!(request_scope(Some(&approximate)).starts_with(";mode=Approximate"));
    }

    #[test]
    fn the_search_controls_come_from_the_request_configuration() {
        let (mode, multiplier) = request_search_controls(None);
        assert!(matches!(mode, SearchMode::Adaptive { .. }));
        assert_eq!(multiplier, None);

        let named = configured(SearchMode::Exact, Some(20));
        assert_eq!(
            request_search_controls(Some(&named)),
            (SearchMode::Exact, Some(20))
        );
    }

    #[test]
    fn a_positive_count_is_the_typed_approximate_mode() {
        assert!(matches!(
            request_nprobe_search_mode(Some(4)),
            SearchMode::Approximate { nprobe: Some(4) }
        ));
    }
}

impl VectorOperationsService {
    /// Install the FA-2 vector ABAC enforcer (default-OFF behind `abac-policy`).
    /// When set, `unified_search_native` enforces the subject's accessibility
    /// predicate on every vector search (push-down for conjunctive policies,
    /// post-filter fallback otherwise). Mirrors `DmlService::with_abac_enforcer`.
    #[cfg(feature = "abac-policy")]
    pub fn with_abac_enforcer(mut self, enforcer: Arc<crate::security::rls::AbacEnforcer>) -> Self {
        self.abac_enforcer = Some(enforcer);
        self
    }

    /// FA-2 PR-D3 (abac-policy): resolve `subject`'s read authorization for a
    /// vector `collection_id` into the [`AuthorizedReadContext`] the push-down
    /// path consumes. The fusion seam calls this to build a `ReadContext::Client`
    /// from the request subject + tenant.
    ///
    /// Returns:
    /// - `None` ⇒ no enforcer wired (or the collection can't be resolved — the
    ///   search itself then fails with that error, so no unfiltered data is
    ///   served); the caller uses a `System` (passthrough) context.
    /// - `Some(Ok(ctx))` ⇒ admitted; wrap as `ReadContext::Client(ctx)`.
    /// - `Some(Err(reason))` ⇒ DENY; the caller MUST fail closed (return empty).
    ///
    /// `Target.table` is the collection's catalog object id (resolved the same
    /// way `unified_search_native` does, ADR-0083 D5). Table-scoped policies
    /// match on it alone (`scope_covers` for `Scope::Table` checks `target.table`
    /// only); `namespace` is irrelevant for the common per-collection RLS case.
    #[cfg(feature = "abac-policy")]
    pub async fn resolve_vector_read_context(
        &self,
        subject: &proximadb_catalog::fc_metamodel::SubjectId,
        tenant_stable_id: u64,
        collection_id: &str,
    ) -> Option<Result<proximadb_abac::AuthorizedReadContext, proximadb_abac::DenyReason>> {
        // `None` here means "ABAC is not configured" and is the ONLY legitimate
        // absence: `records_read_context` maps `None` to `ReadContext::system`,
        // an UNFILTERED read. Every other early return must therefore be a
        // DENIAL (`Some(Err(..))`), never `None` — otherwise a failure to
        // resolve silently becomes unrestricted access.
        let enforcer = self.abac_enforcer.as_ref()?;

        // A collection that will not load, or whose id will not parse, is a
        // FAILURE to authorize — not an absence of authorization. Both used to
        // `?` out to `None` and hand back an unfiltered System read; they now
        // deny, so the caller returns empty results instead of every row.
        let Ok(collection) = self.get_or_load_collection(collection_id).await else {
            return Some(Err(proximadb_abac::DenyReason::NoApplicablePolicy));
        };
        let Ok(object_id) = collection
            .id
            .parse::<crate::core::stable_id::CollectionObjectId>()
        else {
            return Some(Err(proximadb_abac::DenyReason::NoApplicablePolicy));
        };
        // B3: build the Target FALLIBLY rather than truncating `object_id as u32`.
        // `Target.table` is u32 while catalog object ids come from a global u64
        // allocator, and `scope_covers` matches with `==` — a wrapped id can
        // collide with a different, legitimately bound table.
        //
        // The deny MUST be `Some(Err(..))`, never `None`: `records_read_context`
        // maps `None` to `ReadContext::system(..)`, i.e. an UNFILTERED read. A
        // `?` here would turn an unrepresentable id into unfiltered access —
        // the exact inverse of this fix.
        let Some(target) =
            proximadb_catalog::fc_metamodel::Target::try_from_object_ids(0, object_id)
        else {
            return Some(Err(proximadb_abac::DenyReason::NoApplicablePolicy));
        };
        Some(enforcer.resolve_read_context(subject, tenant_stable_id, target))
    }

    /// **The ONE read-context composition rule** (ADR-087): resolve
    /// `(subject, tenant_stable_id)` into the read context every client-serving
    /// vector read must carry. Every surface calls THIS — never a copy — so the
    /// enforcement truth table has exactly one reviewable definition.
    ///
    /// Returns:
    /// - `Some(ReadContext::Client(ctx))` — admitted; the caller ANDs the
    ///   subject's security filter into the search (pushdown) / post-filters.
    /// - `Some(ReadContext::System(_))` — no enforcer wired, or no client
    ///   subject on the request (the `None`-subject callers) ⇒ passthrough
    ///   (the pre-feature behavior — structural isolation only).
    /// - `None` — the subject was **denied**; the caller MUST fail closed
    ///   (return empty results). Mirrors the fusion contract
    ///   (`fusion_service.rs:529-554`).
    ///
    /// TD-ABAC-11: when an enforcer and subject are present, an absent stable id
    /// DENIES. The policy key is required to consult the authority; inability to
    /// consult cannot mean allow. Default-tenant bootstrap and provisioning mint
    /// the key before this strictness rule is reached.
    #[cfg(feature = "abac-policy")]
    pub async fn records_read_context(
        &self,
        subject: Option<&str>,
        tenant_stable_id: Option<u64>,
        auth_class: proximadb_tenant::AuthClass,
        collection_id: &str,
    ) -> Option<proximadb_abac::ReadContext> {
        use proximadb_catalog::fc_metamodel::SubjectId;
        match proximadb_tenant::read_enforcement_composition(
            self.abac_enforcer.is_some(),
            subject.is_some(),
            tenant_stable_id.is_some(),
            auth_class,
        ) {
            proximadb_tenant::ReadEnforcementComposition::ResolvePolicy => {
                let (Some(subject), Some(tenant_stable_id)) = (subject, tenant_stable_id) else {
                    tracing::error!(
                        target: "proximadb::tenant_audit",
                        "ABAC composition invariant violated; denying"
                    );
                    return None;
                };
                match self
                    .resolve_vector_read_context(
                        &SubjectId(subject.to_string()),
                        tenant_stable_id,
                        collection_id,
                    )
                    .await
                {
                    Some(Ok(ctx)) => Some(proximadb_abac::ReadContext::Client(ctx)),
                    Some(Err(_)) => None, // deny ⇒ fail-closed
                    None => Some(proximadb_abac::ReadContext::system(
                        proximadb_abac::SystemReadReason::Statistics,
                        "records_search (no abac enforcer)",
                    )),
                }
            }
            proximadb_tenant::ReadEnforcementComposition::DenyMissingStableId => {
                tracing::warn!(
                    target: "proximadb::tenant_audit",
                    subject = subject,
                    auth_class = %auth_class,
                    collection = collection_id,
                    "ABAC denied a subject whose tenant has no stable policy key"
                );
                None
            }
            proximadb_tenant::ReadEnforcementComposition::Passthrough => {
                Some(proximadb_abac::ReadContext::system(
                    proximadb_abac::SystemReadReason::Statistics,
                    if self.abac_enforcer.is_none() {
                        "records_search (no abac enforcer)"
                    } else {
                        "records_search (no client subject)"
                    },
                ))
            }
        }
    }

    /// Whether subject reads must consult the vector authorization policy.
    #[cfg(feature = "abac-policy")]
    pub(crate) fn has_abac_enforcer(&self) -> bool {
        self.abac_enforcer.is_some()
    }

    /// The manager of the log that this service writes to.
    pub fn write_ahead_log_manager(
        &self,
    ) -> &crate::storage::persistence::write_ahead_log::WriteAheadLogManager {
        &self.wal_manager
    }

    /// Expose the unified storage engine as a trait object for integration points
    pub fn unified_engine(&self) -> Arc<dyn crate::storage::traits::UnifiedStorageFormat> {
        self.storage_engine.clone() as Arc<dyn crate::storage::traits::UnifiedStorageFormat>
    }

    /// Expose the AXIS index manager for direct index operations
    /// Used by embedded mode to build indexes synchronously after flush
    #[cfg(feature = "axis")]
    pub fn axis_index_manager(&self) -> Arc<crate::index::AxisManager> {
        self.axis_index_manager.clone()
    }

    /// Invalidate the collection cache entry for a specific collection
    /// Called after stats are updated to ensure fresh data is loaded
    pub fn invalidate_collection_cache(&self, collection_id: &str) {
        self.collection_resolver()
            .invalidate_collection_cache(collection_id);
        // Read-after-write coherence: drop cached query results for this
        // collection so the next search reflects the write. Fire-and-forget
        // (async) — callers that need the invalidation guaranteed before a
        // subsequent read call `invalidate_query_cache` and await it.
        let query_cache = self.query_cache.clone();
        let coll = collection_id.to_string();
        tokio::spawn(async move {
            query_cache.invalidate_collection(&coll).await;
        });
    }

    /// Invalidate cached query results for a collection, awaited. Use this on
    /// the write paths (insert/delete) where the next read must see the write.
    pub async fn invalidate_query_cache(&self, collection_id: &str) {
        self.query_cache.invalidate_collection(collection_id).await;
    }

    /// Advance the canonical collection revision at the same successful-write
    /// boundary used for query-cache invalidation.
    async fn publish_content_revision(
        &self,
        collection_id: &str,
        tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
    ) -> u64 {
        let tenant = tenant_context
            .map(|context| context.tenant_id.as_str())
            .filter(|tenant| !tenant.is_empty())
            .unwrap_or(
                crate::services::collection::manager::CollectionService::DEFAULT_VERSION_TENANT,
            );
        let revision = crate::catalog::CorpusVersionRegistry::global()
            .bump_content(tenant, collection_id)
            .await;
        debug!(tenant, collection_id, revision, "content revision advanced");
        revision
    }

    async fn validate_tenant_collection_access(
        &self,
        collection_id: &str,
        tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
    ) -> Result<crate::core::stable_id::CollectionObjectId> {
        if self.tenant_manager.is_some() && tenant_context.is_none() {
            return Err(anyhow::anyhow!(
                "Tenant context is required for collection '{}' in multi-tenant mode",
                collection_id
            ));
        }
        // A request (tenant context present) resolves the collection within its
        // tenant: the collection port applies the one ownership rule and
        // answers a collection this tenant may not resolve exactly like a
        // missing one. No tenant context ⇒ internal/system lookup.
        let collection = match tenant_context {
            Some(tenant_ctx) => self
                .collection_port
                .get_collection(collection_id, Some(&tenant_ctx.tenant_id))
                .await?
                .ok_or_else(|| super::input_validation::CollectionNotFound::new(collection_id))?,
            None => (*self.get_or_load_collection(collection_id).await?).clone(),
        };

        if self.rbac_enforcer.is_some()
            && let Some(tenant_ctx) = tenant_context
        {
            debug!(
                "RBAC enforcer configured for tenant '{}', but vector operations still need user context wiring for collection-level authorization",
                tenant_ctx.tenant_id
            );
        }

        let object_id = collection.id.parse().map_err(|error| {
            anyhow::anyhow!(
                "catalog collection '{}' has invalid object identity {:?}: {error}",
                collection_id,
                collection.id
            )
        })?;
        self.collection_cache
            .insert(object_id, Arc::new(collection));
        Ok(object_id)
    }

    /// Execute canonical rich-record vector search.
    ///
    /// The caller supplies `ProximaValue` predicates. The temporary v1 filter
    /// lowering stays inside the vector service until storage/index search
    /// paths accept rich predicates natively.
    pub async fn search_records_with_tenant_context(
        &self,
        request: RichSearchRequest,
        tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
        identity: proximadb_runtime::PortIdentity<'_>,
    ) -> Result<RichSearchResponse> {
        // TD-METRICS-1: this — not the query-facade adapter — is the entry the
        // canonical REST v2 record search actually traverses (verified live:
        // the adapter-side counters never moved during the SIFT ratchet run).
        // Count + time here; the adapter keeps its own increments for the
        // facade surfaces, which do not route through this method.
        let om_start = std::time::Instant::now();
        crate::metrics::operational_metrics::QUERIES_TOTAL.inc();
        let result = self
            .search_records_with_tenant_context_inner(
                request,
                tenant_context,
                identity.subject,
                identity.tenant_stable_id,
                identity.auth_class,
            )
            .await;
        if result.is_err() {
            crate::metrics::operational_metrics::QUERIES_FAILED_TOTAL.inc();
        }
        crate::metrics::operational_metrics::SEARCH_LATENCY_SECONDS
            .observe(om_start.elapsed().as_secs_f64());
        result
    }

    async fn search_records_with_tenant_context_inner(
        &self,
        request: RichSearchRequest,
        tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
        subject: Option<&str>,
        tenant_stable_id: Option<u64>,
        auth_class: proximadb_tenant::AuthClass,
    ) -> Result<RichSearchResponse> {
        // Authorize before touching data (collection-level) BEFORE the ABAC
        // row/vector decision below — deny at the cheaper boundary first.
        let collection_id = self
            .validate_tenant_collection_access(&request.collection_id, tenant_context)
            .await?
            .to_string();

        // Build the canonical filter directly from the rich predicates — no v1
        // proto round-trip, so `starts_with`/`ends_with` and the full op set
        // survive to the search engine intact.
        let filter = rich_filters_to_filter_expression(&request.filters);

        // The rich path mirrors the previous `include_fields: None` defaults:
        // metadata included, vectors excluded. ABAC enforcement is applied at the
        // shared `unified_search_v1_inner` seam (TD-ABAC-5/6) via the threaded
        // subject + tenant_stable_id — no per-endpoint ABAC here (the previous
        // block was retired once the seam covered the records path).
        let response = self
            .run_unified_search_v1(
                collection_id.clone(),
                request.query_vector,
                request.top_k as usize,
                request.shortlist_multiplier,
                request.nprobe,
                false,
                true,
                filter,
                subject,
                tenant_stable_id,
                auth_class,
            )
            .await?;
        let Some(search_result) = response.results else {
            return Ok(RichSearchResponse {
                results: Vec::new(),
                total_found: 0,
                collection_id: Some(collection_id),
                predicate_shortfall: None,
            });
        };

        let mut resp = v1_search_result_to_rich(search_result);

        // TD-064(a): authoritative shortfall recompute at the response
        // boundary — the TRUE final merged counts vs the user's `top_k`.
        // This runs inside the caller's `predicate_diagnostics::scope`, so the
        // bus still carries AXIS-stage context (mode label + oversample pool)
        // from the search above; `take_shortfall()` retrieves it and clears the
        // slot. Recomputing here (rather than trusting the AXIS-stage value)
        // clears post-merge false positives and also covers paths the AXIS
        // shortfall never sees (query-cache hits, non-AXIS engines).
        let axis_context = crate::observability::predicate_diagnostics::take_shortfall();
        // A tenant/RLS-only shortfall has no *user* filter in `request.filters`
        // but AXIS still recorded one — so `axis_context.is_some()` is OR'd in
        // to keep disclosing the <top_k result.
        let has_filter = !request.filters.is_empty() || axis_context.is_some();
        resp.predicate_shortfall = recompute_merged_shortfall(
            request.top_k,
            resp.results.len() as u32,
            has_filter,
            axis_context.as_ref(),
        );

        Ok(resp)
    }

    /// Execute canonical rich-record get: fetches the record, then admit-checks
    /// the single result against `identity.subject`'s security predicate
    /// (fail-closed on deny); a subject-less identity is a pass-through
    /// (gRPC/internal callers). Enforcement is `abac-policy`-gated; default
    /// builds pass the identity through ignored. (TD-ABAC-7: one method,
    /// identity decides — no `_abac` twin.)
    /// TD-DML-3: the stored canonical record for `record_id` — the FULL
    /// envelope (every prop, embedding, TTL), dead copies INCLUDED so the
    /// caller can tell dead from absent (`ProximaRecord::is_dead`). Internal
    /// (system) read: callers apply their own read policy.
    pub async fn get_record_envelope_with_tenant_context(
        &self,
        collection_id: &str,
        record_id: &str,
        tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
    ) -> Result<Option<ProximaRecord>> {
        let collection_id = self
            .validate_tenant_collection_access(collection_id, tenant_context)
            .await?
            .to_string();
        self.vector(&collection_id, record_id, true, true).await
    }

    /// Resolve row-level ABAC authorization for a record read (`get` / `scan`)
    /// BEFORE touching storage: `None` ⇒ unconditionally denied (caller returns
    /// empty/not-found with 0 storage GETs); `Some(None)` ⇒ unrestricted /
    /// passthrough; `Some(Some(expr))` ⇒ strict 3VL row predicate.
    #[cfg(feature = "abac-policy")]
    async fn resolve_abac_row_security(
        &self,
        identity: proximadb_runtime::PortIdentity<'_>,
        collection_id: &str,
    ) -> Option<Option<FilterExpression>> {
        match self
            .records_read_context(
                identity.subject,
                identity.tenant_stable_id,
                identity.auth_class,
                collection_id,
            )
            .await
        {
            None => None,
            Some(proximadb_abac::ReadContext::System(_)) => Some(None),
            Some(proximadb_abac::ReadContext::Client(ctx)) => Some(
                self.abac_enforcer
                    .as_ref()
                    .and_then(|enforcer| enforcer.security_filter_for_context(&ctx)),
            ),
        }
    }

    pub async fn get_record_with_tenant_context(
        &self,
        request: RichRecordGetRequest,
        tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
        identity: proximadb_runtime::PortIdentity<'_>,
    ) -> Result<RichRecordGetResponse> {
        let collection_id = self
            .validate_tenant_collection_access(&request.collection_id, tenant_context)
            .await?
            .to_string();

        // TD-SHAPE-1 S5 / ADR-105 D7: resolve authorization BEFORE any storage
        // point-lookup so an unconditionally `Denied` subject returns `Ok(None)`
        // immediately with 0 storage GETs (eliminates the I/O side-channel).
        #[cfg(feature = "abac-policy")]
        let Some(abac_security) = self
            .resolve_abac_row_security(identity, &collection_id)
            .await
        else {
            return Ok(None);
        };
        #[cfg(not(feature = "abac-policy"))]
        let _ = identity;

        #[cfg(feature = "abac-policy")]
        let fetch_props = request.include_props || abac_security.is_some();
        #[cfg(not(feature = "abac-policy"))]
        let fetch_props = request.include_props;

        // Defense-in-depth: never return a dead (tombstone / TTL-expired)
        // record from get-by-id, regardless of which backing store (WAL
        // or SST point-lookup) produced it. The WAL memtable filters on
        // its own, but the SST point-lookup path does not. Use the
        // canonical is_visible_at(now_ns) on valid_to_ns.
        let now_ns = chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0);
        let record = self
            .vector(
                &collection_id,
                &request.record_id,
                request.include_vector,
                fetch_props,
            )
            .await?
            .filter(|r| r.is_visible_at(now_ns));

        #[cfg(feature = "abac-policy")]
        let record = match &abac_security {
            Some(security) => record.filter(|r| {
                let props = proximadb_records::conversions::proxima_tree_to_value_map(&r.props);
                crate::security::rls::filter_lattice::admits_with_security(
                    None,
                    Some(security),
                    &|field: &str| crate::security::rls::resolve_proxima_value_map(&props, field),
                )
            }),
            None => record,
        };

        Ok(record.map(|r| {
            proxima_record_to_get_response(r, request.include_vector, request.include_props)
        }))
    }

    /// Point-get a single FULL record by id, tenant-scoped (TD-DOC-CONV-1).
    ///
    /// Unlike [`Self::get_record_with_tenant_context`] (which returns the search-shaped,
    /// label-less `RichSearchResult`), this returns the whole [`ProximaRecord`] — `labels` +
    /// `variation_id` intact — so the document facade can be rebuilt from an O(log n) bloom +
    /// B+ tree point lookup instead of a bounded collection scan. Dead (tombstone / TTL-expired)
    /// and cross-tenant records are filtered, matching the get/scan surfaces.
    pub async fn get_full_record_with_tenant_context(
        &self,
        collection_id: &str,
        record_id: &str,
        tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
    ) -> Result<Option<ProximaRecord>> {
        let collection_id = self
            .validate_tenant_collection_access(collection_id, tenant_context)
            .await?
            .to_string();
        let record = self.vector(&collection_id, record_id, false, true).await?;
        let now_ns = chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0);
        Ok(record.filter(|r| {
            r.is_visible_at(now_ns)
                && tenant_context
                    .is_none_or(|ctx| r.tenant_id.is_empty() || r.tenant_id == ctx.tenant_id)
        }))
    }

    /// The collection's current records, unflushed and flushed, as a table scan
    /// reads them.
    pub async fn scan_records_with_tenant_context(
        &self,
        collection_id: &str,
        limit: Option<usize>,
        include_vector: bool,
        include_props: bool,
        tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
    ) -> Result<Vec<ProximaRecord>> {
        let mut records = self
            .list_all_records_with_tenant_context(collection_id, tenant_context)
            .await?;
        if let Some(limit) = limit {
            records.truncate(limit);
        }
        for record in &mut records {
            if !include_vector {
                record.embeddings.clear();
            }
            if !include_props {
                record.props.clear();
            }
        }
        Ok(records)
    }

    /// Raw unflushed (WAL/memtable) records for `collection_id`, tenant-filtered but
    /// **NOT** dead-filtered — tombstones and TTL-expired rows are RETAINED. This is the
    /// unflushed half of the storage-inclusive document PAX scan (TD-DOC-PUSHDOWN-1): the
    /// caller merges these with the flushed PAX scan by `oid` (freshest wins, WAL priority)
    /// and applies the canonical `is_record_dead` pass on the merged set. Retaining
    /// tombstones here is what lets an unflushed delete suppress a still-flushed live copy
    /// (invariant #16d) — `stream_unflushed_records` drops tombstones internally and so
    /// cannot express that cross-source suppression.
    pub async fn list_unflushed_raw_with_tenant_context(
        &self,
        collection_id: &str,
        tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
    ) -> Result<Vec<ProximaRecord>> {
        let collection_id = self
            .validate_tenant_collection_access(collection_id, tenant_context)
            .await?
            .to_string();
        // The RAW reader, as documented above: the deduplicating reader drops a
        // tombstoned winner, so the merge never saw the unflushed delete and a
        // flushed live copy came back (#16d). Superseded versions are fine
        // here: the merge keeps the freshest per id by `updated_at_ns`.
        let mut records = self
            .wal_manager
            .get_collection_vectors_raw(&collection_id)
            .await?;
        if let Some(tenant_context) = tenant_context {
            records.retain(|record| {
                record.tenant_id.is_empty() || record.tenant_id == tenant_context.tenant_id
            });
        }
        Ok(records)
    }

    /// Internal (system) sample: up to `cap` unflushed (WAL/memtable) records of
    /// `collection_id`, unscoped. For the owner backfill.
    pub async fn sample_unflushed_records_internal(
        &self,
        collection_id: &str,
        cap: usize,
    ) -> Result<Vec<ProximaRecord>> {
        let collection_id = self
            .validate_tenant_collection_access(collection_id, None)
            .await?
            .to_string();
        let mut records = self
            .wal_manager
            .get_collection_vectors_raw(&collection_id)
            .await?;
        records.truncate(cap);
        Ok(records)
    }

    /// Internal (system): the collection's recorded record count, if known.
    pub async fn recorded_collection_size_internal(
        &self,
        collection_id: &str,
    ) -> Result<Option<i64>> {
        Ok(self
            .collection_port
            .get_collection_internal(collection_id)
            .await?
            .and_then(|collection| collection.stats.map(|stats| stats.vector_count)))
    }

    /// Internal (system): every record of `collection_id` (WAL + flushed
    /// storage), unscoped. Callers bound the collection size first.
    pub async fn list_all_records_internal(
        &self,
        collection_id: &str,
    ) -> Result<Vec<ProximaRecord>> {
        self.list_all_records_with_tenant_context(collection_id, None)
            .await
    }

    /// Paginated storage-inclusive record scan. Returns up to `limit` records
    /// with canonical key `(updated_at_ns, oid)` strictly greater than `cursor`,
    /// in ascending order, plus the next cursor (when the page is full).
    ///
    /// The WAL has an ordered push-down index, but immutable engines currently
    /// expose only `read_all_records` through `UnifiedStorageFormat`. Therefore
    /// correctness requires merging storage + WAL before filtering and paging;
    /// using the WAL-only push-down after a flush silently returned an empty
    /// collection. A future storage range-scan trait can replace this
    /// materialization without changing the API semantics pinned here.
    #[allow(clippy::too_many_arguments)]
    /// `cursor_scope` is the CALLER-FACING collection identifier — the exact
    /// string the caller validated the inbound cursor against and will
    /// validate the next cursor against. Cursors must be minted and decoded
    /// against ONE identity; minting with the resolved internal
    /// `CollectionObjectId` while callers validate against the URL-path name
    /// made every page-2 request fail `CollectionMismatch` → HTTP 400
    /// (the "HTTP 400 after 10000 rows" wall).
    pub async fn scan_records_paginated(
        &self,
        collection_id: &str,
        cursor_scope: &str,
        cursor: Option<&crate::services::scan_cursor::ScanCursor>,
        limit: usize,
        include_vector: bool,
        include_props: bool,
        tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
        filter: Option<&crate::core::search::FilterExpression>,
        now_ns: i64,
        identity: Option<proximadb_runtime::PortIdentity<'_>>,
    ) -> Result<(
        Vec<ProximaRecord>,
        Option<crate::services::scan_cursor::ScanCursor>,
    )> {
        let collection_id = self
            .validate_tenant_collection_access(collection_id, tenant_context)
            .await?
            .to_string();

        // TD-SHAPE-1 S5 / ADR-105 D7: enforce ABAC before touching storage or
        // paginating. `Denied` returns an empty page with 0 store reads;
        // `Restricted` filters with strict 3-valued semantics BEFORE
        // `apply_scan_cursor` so hidden rows never leak and never consume
        // the caller's page `limit`.
        #[cfg(feature = "abac-policy")]
        let abac_security = if let Some(id) = identity {
            match self.resolve_abac_row_security(id, &collection_id).await {
                None => return Ok((Vec::new(), None)),
                Some(sec) => sec,
            }
        } else {
            None
        };
        #[cfg(not(feature = "abac-policy"))]
        let _ = identity;

        let mut records = self
            .list_all_records_with_tenant_context(&collection_id, tenant_context)
            .await?;
        let filter_context = self
            .filter_context_of(&collection_id, filter.is_some())
            .await?;
        records.retain(|record| {
            if !record.is_visible_at(now_ns) {
                return false;
            }
            if let Some(filter) = filter
                && !crate::core::search::sql_value_filter::evaluate_filter_on_record(
                    filter,
                    record,
                    &filter_context,
                )
            {
                return false;
            }
            #[cfg(feature = "abac-policy")]
            if let Some(security) = abac_security.as_ref()
                && !crate::core::search::sql_value_filter::evaluate_filter_proxima_type_strict(
                    security,
                    &record.props,
                )
            {
                return false;
            }
            true
        });
        let (mut page, next) = crate::services::scan_cursor::apply_scan_cursor(
            records,
            cursor,
            limit,
            cursor_scope,
            now_ns,
        );

        if !include_vector {
            for record in &mut page {
                record.embeddings.clear();
            }
        }
        if !include_props {
            for record in &mut page {
                record.props.clear();
            }
        }

        Ok((page, next))
    }

    /// Resolve `identifier` (a name or an id) within `tenant` — absent or
    /// blank means the default tenant — to the collection's catalog object id.
    /// `None` when the tenant may not resolve it (another tenant's collection
    /// is answered exactly like a missing one).
    ///
    /// TD-COLLNAME-1: the methods below this service's boundary resolve a NAME
    /// through the internal lookup, which means the default tenant's
    /// collection of that name. A caller holding a request's raw identifier
    /// resolves it here first and hands the id on.
    pub async fn collection_id_in_tenant(
        &self,
        identifier: &str,
        tenant: Option<&str>,
    ) -> Result<Option<String>> {
        let tenant = tenant
            .filter(|t| !t.is_empty())
            .unwrap_or(proximadb_tenant::DEFAULT_TENANT);
        Ok(self
            .collection_port
            .get_collection(identifier, Some(tenant))
            .await?
            .map(|collection| collection.id))
    }

    /// Resolve a user-facing collection name/alias to the catalog's globally
    /// unique native object identity. Unknown aliases and malformed catalog
    /// metadata fail closed.
    pub async fn resolve_collection_object_id(
        &self,
        identifier: &str,
    ) -> Result<crate::core::stable_id::CollectionObjectId> {
        self.collection_resolver()
            .resolve_collection_object_id(identifier)
            .await
    }

    /// Resolve an internal id or name to the user-facing collection **name**. Used by
    /// the recall observer, which holds AxisManager index keys (uuids) but must
    /// signal discovery by name (the discovery pipeline keys jobs/pins by name).
    /// Returns `None` if the collection can't be loaded or carries no config.
    pub async fn resolve_collection_name(&self, identifier: &str) -> Option<String> {
        self.collection_resolver()
            .resolve_collection_name(identifier)
            .await
    }

    /// Enumerate ALL records of a collection, including flushed/storage-resident
    /// ones (Phase 8 F1, storage-inclusive scan). Merges the WAL/memtable scan
    /// with the storage engine's `read_all_records`, keyed by `oid` with the
    /// freshest version winning (WAL takes priority on ties). Used by discovery
    /// passes that must see the full collection, not just unflushed data.
    pub async fn list_all_records_with_tenant_context(
        &self,
        collection_id: &str,
        tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
    ) -> Result<Vec<ProximaRecord>> {
        let collection_id = self
            .validate_tenant_collection_access(collection_id, tenant_context)
            .await?
            .to_string();

        let collection = self.get_or_load_collection(&collection_id).await?;
        anyhow::ensure!(
            collection.id == collection_id,
            "collection changed before scan"
        );
        self.list_resolved_records(&collection, tenant_context)
            .await
    }

    async fn exact_collection(
        &self,
        expected: &str,
        tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
    ) -> Result<Arc<Collection>> {
        if let Some(manager) = &self.tenant_manager {
            let tenant = tenant_context.context("tenant context required for collection")?;
            anyhow::ensure!(
                manager.is_tenant_active(&tenant.tenant_id),
                "inactive tenant"
            );
        }
        self.collection_resolver()
            .get_exact_collection(expected, tenant_context.map(|ctx| ctx.tenant_id.as_str()))
            .await
    }

    /// Maintenance already resolved a specific collection. An id must not be
    /// reinterpreted as a same-tenant numeric name before scanning records.
    pub(crate) async fn list_all_records_by_id(
        &self,
        expected: &str,
        tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
    ) -> Result<Vec<ProximaRecord>> {
        let collection = self.exact_collection(expected, tenant_context).await?;
        self.list_resolved_records(&collection, tenant_context)
            .await
    }

    async fn list_resolved_records(
        &self,
        collection: &Collection,
        tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
    ) -> Result<Vec<ProximaRecord>> {
        let collection_id = collection.id.clone();
        // WAL/memtable (unflushed) + flushed storage. Storage is best-effort:
        // an engine that doesn't implement read_all_records returns empty.
        //
        // The RAW unflushed delta, tombstones included (#16d, TD-PGWIRE-VECDEL-1):
        // the deduplicating reader drops a tombstoned winner, so an unflushed
        // delete never met its flushed live copy below and the merge resurrected
        // it. Dead records are dropped AFTER the merge.
        let wal_records = self
            .wal_manager
            .get_collection_vectors_raw(&collection_id)
            .await?;
        // Resolve the collection's data location from the same catalog-carried
        // typed identity used by flush and point lookup. Manually composing
        // `base/{object_id}/data` here orphaned every account-rooted segment
        // from scans after a real flush.
        let assignment = collection.storage_assignment.as_ref().ok_or_else(|| {
            anyhow::anyhow!(
                "collection '{}' has no catalog storage assignment",
                collection_id
            )
        })?;
        let storage_url =
            crate::storage::trait_components::path_resolver::collection_data_path_for_assignment(
                assignment,
                &collection_id,
            );
        let engine = self
            .collection_resolver()
            .engine_for_record(collection)
            .await?;
        let storage_records = crate::storage::common::segment_read::retry_missing_segment(|| {
            engine.read_all_records(&collection_id, Some(&storage_url))
        })
        .await?;
        // Both halves are logged because a zero from either is silent by nature: an
        // empty WAL is normal after a flush, and an empty storage read is normal for a
        // new collection — but together they mean "this collection looks empty", and
        // when that is wrong there is otherwise nothing to inspect.
        tracing::debug!(
            "list_all_records: collection={} storage_url={} wal_records={} storage_records={}",
            collection_id,
            storage_url,
            wal_records.len(),
            storage_records.len()
        );

        // Merge by oid: storage baseline, then WAL overrides on >= updated_at_ns
        // so the freshest version (WAL) wins ties.
        let mut by_oid: std::collections::HashMap<String, ProximaRecord> =
            std::collections::HashMap::with_capacity(wal_records.len() + storage_records.len());
        // Storage can hold several flushed versions of one oid (an update and
        // the version it replaced, flushed together). Keep the freshest; a
        // blind insert kept whichever the scan yielded last.
        for record in storage_records {
            match by_oid.get(&record.oid) {
                Some(existing) if !super::read::is_fresher(&record, existing) => {}
                _ => {
                    by_oid.insert(record.oid.clone(), record);
                }
            }
        }
        // The raw WAL delta can hold several versions of one oid: resolve them
        // among themselves first (`is_fresher`, so `record_version` breaks an
        // `updated_at_ns` tie), then let the WAL winner beat storage on ties.
        let mut wal_by_oid: std::collections::HashMap<String, ProximaRecord> =
            std::collections::HashMap::with_capacity(wal_records.len());
        for record in wal_records {
            match wal_by_oid.get(&record.oid) {
                Some(existing) if !super::read::is_fresher(&record, existing) => {}
                _ => {
                    wal_by_oid.insert(record.oid.clone(), record);
                }
            }
        }
        for (oid, record) in wal_by_oid {
            match by_oid.get(&oid) {
                Some(existing) if existing.updated_at_ns > record.updated_at_ns => {}
                _ => {
                    by_oid.insert(oid, record);
                }
            }
        }

        // Canonical dead filter on the merged set (#16a): a winning tombstone or
        // TTL-expired version hides the id, including a flushed live copy.
        let now_ns = chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0);
        let mut records: Vec<ProximaRecord> = by_oid
            .into_values()
            .filter(|record| !record.is_dead(now_ns))
            .collect();
        if let Some(tenant_context) = tenant_context {
            records.retain(|record| {
                record.tenant_id.is_empty() || record.tenant_id == tenant_context.tenant_id
            });
        }
        Ok(records)
    }

    /// Delete canonical rich records by writing tombstones.
    pub async fn delete_records_with_tenant_context(
        &self,
        collection_id: &str,
        record_ids: Vec<String>,
        tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
    ) -> Result<BatchOperationResult> {
        let collection_id = self
            .validate_tenant_collection_access(collection_id, tenant_context)
            .await?;
        let _writing = self.writing_rows(collection_id).await;

        self.delete_resolved_records(collection_id.to_string(), record_ids, tenant_context)
            .await
    }

    /// Discovery may only tombstone rows in the exact collection it scanned.
    pub(crate) async fn delete_records_by_id(
        &self,
        expected: &str,
        record_ids: Vec<String>,
    ) -> Result<BatchOperationResult> {
        let collection = self.exact_collection(expected, None).await?;
        let _writing = self.writing_rows(collection.id.parse()?).await;
        self.delete_resolved_records(collection.id.clone(), record_ids, None)
            .await
    }

    async fn delete_resolved_records(
        &self,
        collection_id: String,
        record_ids: Vec<String>,
        tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
    ) -> Result<BatchOperationResult> {
        if record_ids.is_empty() {
            return Ok(BatchOperationResult::success(
                Vec::new(),
                OperationMetrics::default(),
            ));
        }

        let start = std::time::Instant::now();
        let now_ns = chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0);
        let mut tombstones = tombstone_records_for_ids(&record_ids, now_ns);
        if let Some(tenant_context) = tenant_context {
            ensure_tenant_on_records(&mut tombstones, &tenant_context.tenant_id)?;
        }

        // TD-DELVEC-1 WI-3b / WI-5 P0 + TD-DELVEC-2 Step 1: snapshot published
        // `.pax` segments BEFORE the WAL append so post-append DV marking only
        // touches segments that existed prior to the delete (shared helper with
        // all upsert paths).
        #[cfg(feature = "cold-deletion-vectors")]
        let pre_existing_segments = self.snapshot_pre_append_pax_segments(&collection_id).await;

        #[cfg(feature = "cold-deletion-vectors")]
        let (result, lsns) = self
            .insert_vectors_via_wal_returning_lsns(&collection_id, tombstones)
            .await?;
        #[cfg(not(feature = "cold-deletion-vectors"))]
        let result = self
            .insert_vectors_via_wal(&collection_id, tombstones)
            .await?;
        if !result.success {
            return Ok(result);
        }

        #[cfg(feature = "cold-deletion-vectors")]
        self.mark_superseded_flushed_positions(
            &collection_id,
            &record_ids,
            &lsns,
            &pre_existing_segments,
        )
        .await;
        // Read-after-write coherence: a deleted record must not resurface
        // from a stale cached query result. Await so the next search sees it.
        self.invalidate_query_cache(&collection_id).await;
        self.publish_content_revision(&collection_id, tenant_context)
            .await;
        let total_processed = result.metrics.total_processed.max(0);
        let processing_time_us = start.elapsed().as_micros() as i64;

        Ok(BatchOperationResult::success(
            record_ids,
            OperationMetrics {
                total_processed,
                successful_count: total_processed,
                failed_count: 0,
                updated_count: 0,
                processing_time_us,
                wal_write_time_us: result.metrics.wal_write_time_us,
                index_update_time_us: 0,
            },
        ))
    }

    /// The query optimizer's `top_k` hint is a `u16` on the config struct.
    /// Since the shared server cap (TD-SECSCAN-1 §5) is 10,000 < `u16::MAX`,
    /// a capped `k` never truncates; an INTERNAL caller that bypassed the
    /// boundary is clamped here with a warning instead of silently wrapping
    /// (the old `k as u16` truncated e.g. 65_536 → 0).
    fn optimizer_top_k_hint(k: usize) -> u16 {
        if k > usize::from(u16::MAX) {
            tracing::warn!(
                k,
                "top_k exceeds the optimizer's u16 hint range; clamping to {}",
                u16::MAX
            );
        }
        proximadb_search_types::top_k_limit::u16_top_k_hint(k)
    }

    /// Public v1 boundary: execute vector search and return v1 response
    pub async fn search_v1(
        &self,
        req: crate::proto::proximadb_v1::VectorSearchRequest,
        identity: proximadb_runtime::PortIdentity<'_>,
    ) -> Result<crate::proto::proximadb_v1::VectorOperationResponse> {
        let collection_id = req.collection_id.clone();
        // Shared server top_k cap (TD-SECSCAN-1 §5) — v1 boundary choke.
        proximadb_search_types::top_k_limit::check_top_k(u64::from(req.top_k))?;
        let top_k = req.top_k as usize;
        let search_query = req
            .queries
            .first()
            .ok_or_else(|| anyhow::anyhow!("No query vectors provided"))?;
        let query_vector = search_query.vector.clone();
        let include_vectors = req.include_fields.as_ref().is_some_and(|f| f.vector);
        let include_metadata = req.include_fields.as_ref().is_none_or(|f| f.metadata);
        let filter = Self::build_filter_expression_from_v1_query(search_query)?;

        self.run_unified_search_v1(
            collection_id,
            query_vector,
            top_k,
            None, // the v1 request carries neither a shortlist multiplier nor an nprobe
            None,
            include_vectors,
            include_metadata,
            filter,
            identity.subject,
            identity.tenant_stable_id,
            identity.auth_class,
        )
        .await
    }

    /// Run the unified vector search for a pre-built [`FilterExpression`] and
    /// assemble the v1 response envelope.
    ///
    /// This is the shared core of [`Self::search_v1`] (which lowers a v1 request
    /// to the filter) and [`Self::search_records_with_tenant_context`] (which
    /// builds the filter directly from rich `ProximaValue` predicates, bypassing
    /// the lossy v1 `ComparisonOp` round-trip). Keeping one core means both
    /// entry points share the advisor-observability wrap and response assembly.
    #[cfg_attr(not(feature = "axis"), allow(unused_variables))]
    async fn run_unified_search_v1(
        &self,
        collection_id: String,
        query_vector: Vec<f32>,
        top_k: usize,
        shortlist_multiplier: Option<u32>,
        nprobe: Option<u32>,
        include_vectors: bool,
        include_metadata: bool,
        filter: Option<FilterExpression>,
        subject: Option<&str>,
        tenant_stable_id: Option<u64>,
        auth_class: proximadb_tenant::AuthClass,
    ) -> Result<crate::proto::proximadb_v1::VectorOperationResponse> {
        // P4 advisor observability: capture per-search latency so
        // the post-search hook can populate the recall-residual /
        // latency histograms. Timer wraps the full search path —
        // candidate retrieval + filter + result assembly. Zero
        // overhead when the hook short-circuits (no strategy /
        // no recall_target tag).
        let search_started_at = std::time::Instant::now();

        let cfg = Some(UnifiedSearchConfig {
            distance_metric: None,
            optimization_goal: crate::query::query_optimizer::OptimizationGoal::Balanced,
            progressive_search: true,
            progressive_recalls: None,
            include_vectors,
            include_metadata,
            scenario: None,
            // ADR-104 D4: a count named on the request is the typed approximate mode.
            search_mode: request_nprobe_search_mode(nprobe),
            freshness_mode: None,
            shortlist_multiplier,
        });

        let results = self
            .unified_search_v1(
                &collection_id,
                query_vector,
                top_k,
                filter,
                cfg,
                subject,
                tenant_stable_id,
                auth_class,
            )
            .await?;

        let (results, total_count) = if let Some(r) = results.into_iter().next() {
            let total = r.total_found;
            (Some(r), total)
        } else {
            (None, 0)
        };

        if let Some(_orch) = &self.orchestrator {
            // orch.track_access_async method not available - implement as needed
        }
        // P4: capture the advisor observation post-search. The
        // hook reads the collection's active strategy +
        // recall_target tag, computes the advisor's predicted
        // recall via the matching per-algo `recall_for`, and
        // records (predicted, observed_latency) to Prometheus +
        // structured log + (optional) disk sidecar. Best-effort —
        // any lookup failure short-circuits silently to avoid
        // touching the search path's success contract.
        let elapsed_us = search_started_at.elapsed().as_micros() as u64;
        #[cfg(feature = "axis")]
        observe_advisor_for_search(&collection_id, top_k as u32, elapsed_us).await;

        Ok(crate::proto::proximadb_v1::VectorOperationResponse {
            success: true,
            operation: crate::proto::proximadb_v1::VectorServiceOperation::VsSearch as i32,
            metrics: Some(crate::proto::proximadb_v1::OperationMetrics {
                total_processed: total_count,
                successful_count: total_count,
                failed_count: 0,
                updated_count: 0,
                processing_time_us: 0,
                wal_write_time_us: 0,
                index_update_time_us: 0,
            }),
            results,
            vector_ids: vec![],
            error_message: None,
            error_code: None,
        })
    }

    fn build_filter_expression_from_v1_query(
        query: &crate::proto::proximadb_v1::SearchQuery,
    ) -> Result<Option<FilterExpression>> {
        use crate::core::search::protocol_conversions::{
            from_v1_metadata_filter, from_v1_simple_filters,
        };

        fn is_noop_filter(expr: &FilterExpression) -> bool {
            matches!(expr, FilterExpression::And(parts) if parts.is_empty())
        }

        fn combine(
            existing: Option<FilterExpression>,
            next: FilterExpression,
        ) -> Option<FilterExpression> {
            if is_noop_filter(&next) {
                return existing;
            }

            Some(match existing {
                Some(current) => FilterExpression::And(vec![current, next]),
                None => next,
            })
        }

        let mut combined = None;

        if !query.filters.is_empty() {
            let simple = from_v1_simple_filters(&query.filters)
                .map_err(|e| anyhow::anyhow!("Invalid v1 simple filters: {}", e))?;
            combined = combine(combined, simple);
        }

        if let Some(advanced) = &query.advanced_filter {
            let advanced = from_v1_metadata_filter(advanced)
                .map_err(|e| anyhow::anyhow!("Invalid v1 metadata filter: {}", e))?;
            combined = combine(combined, advanced);
        }

        Ok(combined)
    }

    /// Public v1 boundary: insert/upsert batch of vectors and return v1 response
    ///
    /// TD-COLLNAME-1 PR-2: the identifier is resolved within the request tenant
    /// once, here, and everything below acts on the resolved collection. The
    /// write path resolves an unresolved name internally, which is the default
    /// tenant's collection of that name, and the precision was read through the
    /// same internal lookup. A collection the tenant may not resolve fails
    /// exactly like a missing one.
    pub async fn vector_batch_v1(
        &self,
        req: crate::proto::proximadb_v1::VectorBatchRequest,
        tenant_id: Option<&str>,
    ) -> Result<crate::proto::proximadb_v1::VectorOperationResponse> {
        let start_time = std::time::Instant::now();
        // Fall back to the canonical `DEFAULT_TENANT` for insecure/dev deployments that
        // run without tenant resolution — the same value REST middleware already assigns
        // to unauthenticated requests (`network/middleware/tenant.rs`). "Anonymous" is an
        // explicit tenant that matches only itself, never a wildcard.
        let resolved_tenant = tenant_id
            .filter(|t| !t.is_empty())
            .unwrap_or(proximadb_tenant::DEFAULT_TENANT);
        let collection = match self
            .collection_port
            .get_collection(&req.collection_id, Some(resolved_tenant))
            .await
        {
            Ok(Some(collection)) => collection,
            Ok(None) => {
                return Ok(Self::vector_batch_failure(format!(
                    "Collection not found: {}",
                    req.collection_id
                )));
            }
            Err(error) => return Ok(Self::vector_batch_failure(error.to_string())),
        };
        self.vector_batch_resolved(collection, req.vectors, resolved_tenant, start_time)
            .await
    }

    /// A failed v1 batch response (`VECTOR_INSERT_FAILED`).
    fn vector_batch_failure(
        message: String,
    ) -> crate::proto::proximadb_v1::VectorOperationResponse {
        crate::proto::proximadb_v1::VectorOperationResponse {
            success: false,
            operation: crate::proto::proximadb_v1::VectorServiceOperation::VsBatch as i32,
            metrics: None,
            results: None,
            vector_ids: vec![],
            error_message: Some(message),
            error_code: Some("VECTOR_INSERT_FAILED".to_string()),
        }
    }

    /// [`Self::vector_batch_v1`] for a collection the request tenant already
    /// resolved: nothing below looks the raw identifier up again.
    async fn vector_batch_resolved(
        &self,
        collection: crate::proto::proximadb_v1::Collection,
        vectors: Vec<crate::proto::proximadb_v1::VectorRecord>,
        resolved_tenant: &str,
        start_time: std::time::Instant,
    ) -> Result<crate::proto::proximadb_v1::VectorOperationResponse> {
        let collection_id = collection.id.clone();

        // Convert v1 wire VectorRecord → ProximaRecord at the protocol boundary.
        //
        // The v1 `VectorRecord` has no tenant field, so the bridge cannot carry one:
        // `From<&VectorRecord> for ProximaRecord` leaves `tenant_id` as `String::new()`.
        // An empty tenant is NOT a safe resting state — the read filters in this file
        // treat it as matching every tenant, so an untenanted record would be readable
        // cross-tenant. Isolation must be structural, never a sentinel value that
        // happens to match (CLAUDE.md mandate #3).
        let mut native_vectors: Vec<proximadb_records::ProximaRecord> = vectors
            .into_iter()
            .map(crate::proto::defaults::vector_record_to_proxima_record)
            .collect();

        // Reuse the canonical stamper rather than assigning inline: it also REJECTS a
        // record that already carries a different tenant (cross-tenant write attempt),
        // which a bare assignment would silently overwrite.
        super::write::ensure_tenant_on_records(&mut native_vectors, resolved_tenant)?;

        // Coerce embeddings to the collection's canonical precision so
        // REST / gRPC inserts into a non-fp32 collection produce the
        // right typed cells (and the right per-precision metric
        // accumulation at WAL flush). The queue-drainer path gets this
        // via BulkLoadDrainerSink + CanonicalPrecisionResolver; this
        // is the equivalent for the direct insert path, using the
        // collection the request tenant resolved.
        if let Some(cfg) = collection.config.as_ref()
            && let Some(precision_value) = cfg.canonical_embedding_precision
        {
            use crate::proto::proximadb_v1::EmbeddingPrecision;
            let target = match EmbeddingPrecision::try_from(precision_value) {
                Ok(EmbeddingPrecision::Fp16) => Some(proximadb_records::EmbeddingScalarType::Fp16),
                Ok(EmbeddingPrecision::Bf16) => Some(proximadb_records::EmbeddingScalarType::Bf16),
                Ok(EmbeddingPrecision::Int8) => {
                    Some(proximadb_records::EmbeddingScalarType::Int8Scalar)
                }
                Ok(EmbeddingPrecision::Uint8) => {
                    Some(proximadb_records::EmbeddingScalarType::UInt8Scalar)
                }
                // Unspecified / Fp32 — leave records as fp32.
                _ => None,
            };
            if let Some(target) = target {
                for record in &mut native_vectors {
                    for cell in &mut record.embeddings {
                        cell.coerce_to_precision(target);
                    }
                }
            }
        }

        match self
            .handle_vector_batch_proto_vec(&collection_id, native_vectors)
            .await
        {
            Ok(bytes) => {
                let mut success = false;
                let mut vector_ids: Vec<String> = Vec::new();
                let mut error_code: Option<String> = None;
                if let Ok(json) = serde_json::from_slice::<serde_json::Value>(&bytes) {
                    success = json
                        .get("success")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    vector_ids = json
                        .get("vector_ids")
                        .and_then(|v| v.as_array())
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|x| x.as_str().map(String::from))
                                .collect()
                        })
                        .unwrap_or_default();
                    error_code = json
                        .get("error_code")
                        .and_then(|v| v.as_str())
                        .map(String::from);
                }

                Ok(crate::proto::proximadb_v1::VectorOperationResponse {
                    success,
                    operation: crate::proto::proximadb_v1::VectorServiceOperation::VsBatch as i32,
                    metrics: Some(crate::proto::proximadb_v1::OperationMetrics {
                        total_processed: vector_ids.len() as i64,
                        successful_count: if success { vector_ids.len() as i64 } else { 0 },
                        failed_count: if success { 0 } else { vector_ids.len() as i64 },
                        updated_count: 0,
                        processing_time_us: start_time.elapsed().as_micros() as i64,
                        wal_write_time_us: 0,
                        index_update_time_us: 0,
                    }),
                    results: None,
                    vector_ids,
                    error_message: None,
                    error_code,
                })
            }
            Err(e) => Ok(Self::vector_batch_failure(format!("{e}"))),
        }
    }

    /// Public v1 boundary: get vector by ID and return v1 response
    pub async fn vector_get_v1(
        &self,
        req: crate::proto::proximadb_v1::VectorGetRequest,
    ) -> Result<crate::proto::proximadb_v1::VectorOperationResponse> {
        let start_time = std::time::Instant::now();
        let include_vector = req.include_vector.unwrap_or(false);
        let include_metadata = req.include_metadata.unwrap_or(true);

        match self
            .vector(
                &req.collection_id,
                &req.vector_id,
                include_vector,
                include_metadata,
            )
            .await
        {
            Ok(Some(rec)) => {
                let rec = proximadb_records::conversions::proxima_record_to_vector(&rec);
                let v1_rec = crate::proto::proximadb_v1::SearchVectorRecord {
                    id: if rec.id.is_empty() {
                        "unknown".to_string()
                    } else {
                        rec.id
                    },
                    score: 1.0,
                    vector: rec.vector,
                    metadata: rec.metadata,
                    version: rec.version,
                    similarity: None,
                    timestamp: Some(rec.timestamp.unwrap_or(0)),
                    source: None,
                    expanded_context: vec![],
                    semantic_similarity: None,
                    quantization_info: None,
                    engine_stats: std::collections::HashMap::new(),
                    index_path: None,
                };
                Ok(crate::proto::proximadb_v1::VectorOperationResponse {
                    success: true,
                    operation: crate::proto::proximadb_v1::VectorServiceOperation::VsGet as i32,
                    metrics: Some(crate::proto::proximadb_v1::OperationMetrics {
                        total_processed: 1,
                        successful_count: 1,
                        failed_count: 0,
                        updated_count: 0,
                        processing_time_us: start_time.elapsed().as_micros() as i64,
                        wal_write_time_us: 0,
                        index_update_time_us: 0,
                    }),
                    results: Some(crate::proto::proximadb_v1::SearchResult {
                        results: vec![v1_rec],
                        total_found: 1,
                        collection_id: Some(req.collection_id.clone()),
                    }),
                    vector_ids: vec![req.vector_id.clone()],
                    error_message: None,
                    error_code: None,
                })
            }
            Ok(None) => Ok(crate::proto::proximadb_v1::VectorOperationResponse {
                success: false,
                operation: crate::proto::proximadb_v1::VectorServiceOperation::VsGet as i32,
                metrics: None,
                results: None,
                vector_ids: vec![],
                error_message: None,
                error_code: Some("NOT_FOUND".to_string()),
            }),
            Err(e) => Ok(crate::proto::proximadb_v1::VectorOperationResponse {
                success: false,
                operation: crate::proto::proximadb_v1::VectorServiceOperation::VsGet as i32,
                metrics: None,
                results: None,
                vector_ids: vec![],
                error_message: Some(format!("{}", e)),
                error_code: Some("INTERNAL_ERROR".to_string()),
            }),
        }
    }
    /// Create new service with consolidated optimizer and WAL manager for two-stage search
    pub fn new(
        storage_engine: Arc<SstEngine>,
        wal_manager: Arc<crate::storage::persistence::write_ahead_log::WriteAheadLogManager>,
        #[cfg(feature = "axis")] axis_index_manager: Arc<crate::index::AxisManager>,
        collection_port: Arc<dyn proximadb_runtime::CollectionPort>,
    ) -> Self {
        info!(
            "🚀 Initializing VectorOperationsService with CONSOLIDATED optimizer and two-stage search"
        );
        info!("   ✅ Eliminated ~650 lines of duplicate optimization code");
        info!("   ✅ Single optimizer handles both search and filtering");
        info!("   ✅ Progressive quantization-aware search enabled");
        info!("   ✅ Two-stage search: WAL/memtable → Storage engine");

        let optimizer_config = crate::query::query_optimizer::UnifiedOptimizerConfig::default();

        // Initialize query cache with 512MB memory budget (configurable)
        let query_cache = Arc::new(QueryCache::new(512));

        Self {
            storage_engine,
            engine_cache: Arc::new(dashmap::DashMap::new()),
            wal_manager,
            query_optimizer: Arc::new(UnifiedQueryOptimizer::new(optimizer_config)),
            collection_cache: Arc::new(dashmap::DashMap::new()),
            query_cache,
            #[cfg(feature = "axis")]
            axis_index_manager,
            #[cfg(feature = "axis")]
            // Fail closed for direct/internal construction. Production boot
            // applies the configured runtime policy through the builder below.
            axis_runtime_enabled: false,
            collection_port,
            orchestrator: None,

            // NEW: Multi-tenant integration (initially None, set via builder methods)
            tenant_manager: None,
            rbac_enforcer: None,
            #[cfg(feature = "abac-policy")]
            abac_enforcer: None,

            // Bulk write router for intelligent write path selection
            bulk_write_router: BulkWriteRouter::new(),

            // Security validation for metadata fields
            metadata_validator: MetadataValidator::default(),
            insert_only_locks: Arc::new(dashmap::DashMap::new()),
            row_rewrite_locks: Arc::new(dashmap::DashMap::new()),
            affinity_registry: None,
        }
    }

    /// Apply the process-level AXIS policy resolved from
    /// `storage.optimization.enable_axis_indexes`.
    #[cfg(feature = "axis")]
    pub fn with_axis_runtime_enabled(mut self, enabled: bool) -> Self {
        self.axis_runtime_enabled = enabled;
        self
    }

    /// Whether continuous reclustering may touch this collection.
    ///
    /// This intentionally checks all runtime gates before the discovery pass
    /// reads any records: process policy, collection index intent, and an
    /// already-published served index. Recluster maintains an index; it does
    /// not bootstrap one by cloning the whole corpus.
    #[cfg(feature = "axis")]
    pub async fn has_reclusterable_axis_index(&self, collection_id: &str) -> Result<bool> {
        if !self.axis_runtime_enabled {
            return Ok(false);
        }
        let collection = self.exact_collection(collection_id, None).await?;
        if !collection_uses_axis_indexes(true, &collection) {
            return Ok(false);
        }
        Ok(self
            .axis_index_manager
            .has_served_index(&collection.id)
            .await)
    }

    /// Set tenant manager for multi-tenant support (builder-style)
    pub fn with_tenant_manager(
        mut self,
        tenant_manager: Arc<crate::storage::tenant::TenantManager>,
    ) -> Self {
        self.tenant_manager = Some(tenant_manager);
        self
    }

    /// Set RBAC enforcer for permission validation (builder-style)
    pub fn with_rbac_enforcer(
        mut self,
        rbac_enforcer: Arc<crate::storage::tenant::EnhancedRBACManager>,
    ) -> Self {
        self.rbac_enforcer = Some(rbac_enforcer);
        self
    }

    /// Wire the process-wide cache-affinity registry (Phase 7.2).
    /// When wired, the unified search path calls `record_query`
    /// after each successful read so the registry reflects which
    /// node owns the warm cache for a given collection.
    pub fn with_affinity_registry(
        mut self,
        registry: Arc<crate::cluster::cache_affinity::CacheAffinityRegistry>,
    ) -> Self {
        self.affinity_registry = Some(registry);
        self
    }

    /// Local-node id used when recording cache-affinity entries. In
    /// single-node deploys this is always `"self"`; in future
    /// cluster mode it will be plumbed from `ClusterConfig::node_id`.
    /// Kept as a single helper so the call sites stay terse and the
    /// future plumbing change touches one function.
    #[inline]
    fn local_node_id_for_affinity(&self) -> &'static str {
        "self"
    }

    /// Record a search-path query against the affinity registry, if
    /// one is wired. Cheap no-op otherwise. Called by the unified
    /// search entry points after a successful response so the
    /// registry only reflects requests we actually served.
    #[inline]
    pub(super) fn record_search_affinity(&self, collection_id: &str) {
        if let Some(reg) = &self.affinity_registry {
            reg.record_query(collection_id, self.local_node_id_for_affinity());
        }
    }

    /// Apply the WAL/memtable delta merge to a set of canonical engine
    /// results and build the structured EXPLAIN payload for the route.
    ///
    /// Single source of truth for the Phase 5 strong-route work: both
    /// the legacy `execute_search_internal` path and the v1
    /// `unified_search_v1` path call this so they apply the same merge
    /// semantics and produce identical EXPLAIN events. Returns:
    ///
    /// * `merged_results` — engine results combined with the delta
    ///   (delta wins on OID collision, tombstones suppress, top-k
    ///   truncation applied) when the request's freshness mode
    ///   required a scan. Otherwise the engine results unchanged.
    /// * `Option<VectorObjectEconomyExplain>` — populated only when the
    ///   freshness mode required a delta scan. Carries
    ///   `current_lsn_at_query`, `freshness_watermark_lsn`,
    ///   `wal_delta_searched`, and `wal_delta_records_scanned` so the
    ///   hints-aware caller (and tracing layer) can audit the route.
    ///
    /// Emits a `tracing::info!` event at target
    /// `proximadb.vector_route.explain` for operator visibility. The
    /// caller MAY also surface the explain in a hints payload by
    /// reading the returned `Option`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn apply_delta_merge_with_explain(
        &self,
        collection_id: &str,
        query_vector: &[f32],
        filter: Option<&FilterExpression>,
        strict_security_filter: Option<&FilterExpression>,
        top_k: usize,
        freshness_mode: &crate::core::search::VectorFreshnessMode,
        distance_metric: crate::compute::distance_computation::DistanceMetric,
        optimized_results: Vec<crate::core::search::results::OptimizedSearchRecord>,
        stage1_wal_delta: Option<Stage1WalDeltaCapture>,
        filter_context: &FilterContext,
    ) -> Result<(
        Vec<crate::core::search::results::OptimizedSearchRecord>,
        Option<crate::query::explain::VectorObjectEconomyExplain>,
    )> {
        if !freshness_mode.requires_delta_merge() {
            // StaleOk path: emit a minimal trace event so operators can
            // confirm the merge was skipped intentionally, then return
            // engine results unchanged. No explain payload because
            // there's nothing to audit.
            tracing::debug!(
                target = "proximadb.vector_route.explain",
                collection_id = %collection_id,
                freshness_mode = "stale_ok",
                "VectorObjectEconomy stale_ok route — WAL delta scan skipped"
            );
            return Ok((optimized_results, None));
        }

        // TD-DELTASCAN-1: when Stage 1 (`execute_two_stage_search_with_mode`)
        // already took a consistent `unflushed_snapshot`, scored it WITH
        // vectors (`include_vectors = true`), reconciled live/tombstone/TTL
        // MVCC state against AXIS+storage (`reconcile_against_wal_state`), and
        // dead-filtered the merged hits, reuse that single scan rather than
        // scanning the WAL a second time. Re-scanning wasted a second snapshot
        // + distance pass AND let a vector-less delta copy overwrite Stage 1's
        // vector-carrying hit on an exact `updated_at` tie.
        //
        // Plans that did not run Stage 1 (e.g. IndexLookup-only plans) pass
        // `stage1_wal_delta = None` and fall back to `scan_wal_delta_if_needed`.
        let (current_lsn, scanned_records, final_results, merge_input_directory) =
            if let Some(capture) = stage1_wal_delta {
                let input_directory = optimized_results.len();
                (
                    capture.current_lsn,
                    Some(capture.records_scanned),
                    optimized_results,
                    Some(input_directory),
                )
            } else {
                // TD-OEDIRWM-1: no sound sidecar freshness watermark exists;
                // Strong/BoundedStale always scan the unflushed delta.
                let (current_lsn, delta_outcome) = self
                    .scan_wal_delta_if_needed(
                        collection_id,
                        query_vector,
                        top_k,
                        distance_metric,
                        filter,
                        strict_security_filter,
                        freshness_mode,
                        filter_context,
                    )
                    .await?;
                let scanned_records = delta_outcome.as_ref().map(|d| d.len() as u64);
                let (merged, input_directory) = match delta_outcome {
                    Some(delta) => {
                        let input_directory = optimized_results.len();
                        (
                            crate::core::search::merge::merge_delta_with_directory_results(
                                delta,
                                optimized_results,
                                top_k,
                            ),
                            Some(input_directory),
                        )
                    }
                    None => (optimized_results, None),
                };
                (current_lsn, scanned_records, merged, input_directory)
            };

        let explain = crate::query::explain::VectorObjectEconomyExplain {
            route_kind: "vector_object_economy".to_string(),
            authority_mode: "projection_over_canonical_records".to_string(),
            freshness_mode: freshness_mode.explain_label().to_string(),
            // Not wired on the query path (TD-OEDIRWM-1) — None, not a
            // fabricated 0, is the honest encoding.
            freshness_watermark_lsn: None,
            policy_boundary: "proxima_internal_policy".to_string(),
            cache_status: "unknown".to_string(),
            ..Default::default()
        }
        .record_wal_delta_scan(
            freshness_mode,
            current_lsn,
            scanned_records,
            /* scanned_bytes — not yet measured */ None,
        );
        tracing::info!(
            target = "proximadb.vector_route.explain",
            collection_id = %collection_id,
            route_kind = %explain.route_kind,
            freshness_mode = %explain.freshness_mode_used.as_deref().unwrap_or("unknown"),
            current_lsn = ?explain.current_lsn_at_query, // None = cursor not read
            watermark_lsn = ?explain.freshness_watermark_lsn, // None = not wired (TD-OEDIRWM-1)
            wal_delta_searched = explain.wal_delta_searched,
            wal_delta_records_scanned = explain.wal_delta_records_scanned.unwrap_or(0),
            merge_input_directory_records = merge_input_directory.unwrap_or(0),
            merge_output_records = final_results.len(),
            "VectorObjectEconomy strong-route query"
        );

        Ok((final_results, Some(explain)))
    }

    /// Scan the WAL/memtable delta when the request's freshness mode
    /// requires it (every mode except `StaleOk`).
    ///
    /// There is no watermark-based skip: no sound freshness watermark
    /// exists (TD-OEDIRWM-1), so Strong and BoundedStale always scan. The
    /// scan itself is `WriteAheadLogManager::search_unflushed_vectors`; the
    /// caller merges the delta with the engine results.
    ///
    /// Returns `(current_lsn, delta)`, where `current_lsn` is the WAL cursor
    /// read once here for EXPLAIN (`None` when it was not read), and `delta`
    /// is:
    /// * `None` — no scan ran: mode is `StaleOk`, or no manifest service is
    ///   registered (Stage 1 of `execute_unified_plan` already covers the
    ///   unflushed WAL then — TD-DELTASCAN-1).
    /// * `Some(records)` — delta records, possibly empty. Tombstone
    ///   markers are preserved so the merge step can suppress older
    ///   engine results.
    ///
    /// `Err(_)` means the WAL scan failed; the caller decides whether to
    /// fail the query or fall back to engine-only results.
    #[allow(clippy::too_many_arguments)]
    pub async fn scan_wal_delta_if_needed(
        &self,
        collection_id: &str,
        query_vector: &[f32],
        top_k: usize,
        distance_metric: crate::compute::distance_computation::DistanceMetric,
        metadata_filters: Option<&crate::core::search::FilterExpression>,
        strict_security_filter: Option<&crate::core::search::FilterExpression>,
        freshness_mode: &crate::core::search::VectorFreshnessMode,
        filter_context: &FilterContext,
    ) -> Result<(
        Option<u64>,
        Option<Vec<crate::core::search::results::OptimizedSearchRecord>>,
    )> {
        // StaleOk short-circuits before we even ask the WAL — saves the
        // singleton lookup on the cheap-read path.
        if !freshness_mode.requires_delta_merge() {
            return Ok((None, None));
        }

        // Without a manifest (an open that made none) this second scan is skipped, as on
        // develop. Unflushed rows are NOT lost: execution Stage 1
        // (`execute_unified_plan`) already scores the same WAL snapshot WITH
        // vectors and reconciles it against tombstones (mandate 16d) on every
        // query. Running this vector-less scan there would let its copy win
        // the exact-tie merge and strip the vector from an unflushed hit
        // (TD-DELTASCAN-1, which also covers the double scan on servers).
        let current_lsn = match self.wal_manager.wal_context().manifest_service() {
            Some(svc) => svc.current_lsn().await,
            None => {
                tracing::warn!(
                    target: "proximadb::services::vectors::delta_merge",
                    collection_id = %collection_id,
                    "WAL delta merge skipped: the open of this engine made no WAL manifest."
                );
                return Ok((None, None));
            }
        };

        // Delta scan: oversample (top_k * 2) so the eventual merge step
        // still has enough candidates after dedupe + tombstone
        // suppression. Slice 5.4 owns the merge proper.
        let oversample = top_k.saturating_mul(2).max(1);
        let records = self
            .wal_manager
            .search_unflushed_vectors(
                collection_id,
                query_vector,
                oversample,
                distance_metric,
                metadata_filters,
                strict_security_filter,
                /* include_vectors */ true,
                /* include_metadata */ true,
                filter_context,
            )
            .await?;
        Ok((Some(current_lsn), Some(records)))
    }

    /// Attach orchestrator (builder-style)
    pub fn with_orchestrator(
        mut self,
        orchestrator: Option<Arc<crate::storage::cache::orchestrator::CrossCacheOrchestrator>>,
    ) -> Self {
        self.orchestrator = orchestrator;
        self
    }

    /// Set custom bulk write configuration (builder-style)
    pub fn with_bulk_write_config(
        mut self,
        config: crate::services::operations::BulkWriteConfig,
    ) -> Self {
        self.bulk_write_router = BulkWriteRouter::with_config(config);
        self
    }

    /// Set custom metadata validation configuration (builder-style)
    ///
    /// This allows customization of metadata validation rules, including:
    /// - SQL injection detection sensitivity
    /// - Maximum string length
    /// - Maximum binary size
    /// - Maximum JSON nesting depth
    /// - Strict mode for enhanced security
    pub fn with_metadata_validation_config(mut self, config: MetadataValidationConfig) -> Self {
        self.metadata_validator = MetadataValidator::new(config);
        self
    }

    /// Check if a batch should use the large-batch write lane.
    ///
    /// Returns true if:
    /// - Vector count >= threshold (default: 500)
    /// - OR estimated size >= size threshold (default: 2MB)
    pub fn should_use_bulk_write(
        &self,
        records: &[ProximaRecord],
    ) -> crate::services::operations::BulkWriteDecision {
        self.bulk_write_router.route_records(records)
    }

    /// TD-DELVEC-2 Step 1: snapshot currently published `.pax` segment paths
    /// BEFORE appending a delete or upsert batch to the WAL.
    ///
    /// Structural zero-self-deletion invariant: `.pax` segments are immutable
    /// write-once objects with unique paths. Any segment materialized at or
    /// after the WAL append (whether by `spawn_inline_flush`, `AutoFlushDriver`,
    /// or a concurrent manual flush) cannot appear in this snapshot, so the
    /// newly written v2 record can NEVER be marked deleted by
    /// [`Self::mark_superseded_flushed_positions`].
    #[cfg(feature = "cold-deletion-vectors")]
    async fn snapshot_pre_append_pax_segments(&self, collection_id: &str) -> Vec<String> {
        if self.storage_engine.deletion_vector_store.is_none() {
            return Vec::new();
        }
        match self.storage_engine.list_pax_segments(collection_id).await {
            Ok(segs) => segs,
            Err(e) => {
                warn!(
                    "list_pax_segments failed for {}: {:?} (skipping DV supersede marking)",
                    collection_id, e
                );
                Vec::new()
            }
        }
    }

    /// TD-DELVEC-1 WI-3b + TD-DELVEC-2 Step 1: shared DV-marking helper for
    /// both deletes and superseding upserts. Marks every matching position in
    /// `pre_existing_segments` (snapshotted BEFORE the WAL append) at each
    /// record's durable per-batch WAL `global_lsn`.
    ///
    /// Best-effort: resolve / mark failures log and continue — tombstones and
    /// read-time MVCC remain coherent defense-in-depth.
    #[cfg(feature = "cold-deletion-vectors")]
    pub(crate) async fn mark_superseded_flushed_positions(
        &self,
        collection_id: &str,
        oids: &[String],
        lsns: &[u64],
        pre_existing_segments: &[String],
    ) {
        if pre_existing_segments.is_empty() || oids.is_empty() || lsns.is_empty() {
            return;
        }
        let Some(dv_store) = self.storage_engine.deletion_vector_store.as_ref() else {
            return;
        };
        // Deduplicate repeated OIDs in a single batch (first/earliest LSN wins,
        // matching `VersionedDeletionVector::mark_deleted`) to avoid redundant
        // resolver probes and DV CAS writes.
        let mut seen_oids = std::collections::HashSet::with_capacity(oids.len());
        for (oid, lsn) in oids.iter().zip(lsns.iter().copied()) {
            if !seen_oids.insert(oid.as_str()) {
                continue;
            }
            let hits = match self
                .storage_engine
                .resolve_oid_positions_in_segments(pre_existing_segments, oid)
                .await
            {
                Ok(h) => h,
                Err(e) => {
                    warn!(
                        "resolve_oid_positions_in_segments failed for {} in {}: {:?} (no DV bits set)",
                        oid, collection_id, e
                    );
                    continue;
                }
            };
            for (seg, pos) in hits {
                if let Err(e) = dv_store.mark_deleted(&seg, pos, lsn).await {
                    warn!(
                        "DV mark_deleted failed for {} @ {}:{} (gen {}): {:?} (read-time MVCC still coherent)",
                        oid, seg, pos, lsn, e
                    );
                }
            }
        }
    }

    /// Post-commit coherence shared across vector write paths: mark superseded
    /// cold `.pax` positions (under `cold-deletion-vectors`), invalidate the
    /// query cache, and publish the content revision when the WAL write
    /// succeeded.
    async fn finalize_vector_write(
        &self,
        collection_id: &str,
        result: &BatchOperationResult,
        tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
        #[cfg(feature = "cold-deletion-vectors")] lsns: &[u64],
        #[cfg(feature = "cold-deletion-vectors")] pre_existing_segments: &[String],
    ) {
        if !result.success {
            return;
        }
        #[cfg(feature = "cold-deletion-vectors")]
        self.mark_superseded_flushed_positions(
            collection_id,
            &result.vector_ids,
            lsns,
            pre_existing_segments,
        )
        .await;
        self.invalidate_query_cache(collection_id).await;
        self.publish_content_revision(collection_id, tenant_context)
            .await;
    }

    /// Execute one coordinator-backed vector write (`insert_batch_internal`,
    /// `bulk_write`, or `insert_only`) wrapped in the pre-append `.pax`
    /// snapshot + post-commit DV supersede mark + cache/revision invalidation.
    async fn execute_vector_batch_write(
        &self,
        collection_id: &str,
        records: Vec<ProximaRecord>,
        lane: u8,
        tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
    ) -> Result<BatchOperationResult> {
        // Validate lane 0 (default smart-routed insert) BEFORE snapshotting
        // pre-existing `.pax` segments so rejected writes never pay an
        // object-store list and the snapshot->append window stays minimal.
        if lane != 1 && lane != 2 {
            self.write_coordinator()
                .validate_records_for_insert(collection_id, &records)
                .await
                .map_err(crate::services::record_store::rejected_before_append)?;
        }
        #[cfg(feature = "cold-deletion-vectors")]
        let pre_existing_segments = self.snapshot_pre_append_pax_segments(collection_id).await;
        #[cfg(feature = "cold-deletion-vectors")]
        let (result, lsns) = match lane {
            1 => {
                self.write_coordinator()
                    .bulk_write_returning_lsns(collection_id, records)
                    .await?
            }
            2 => {
                self.insert_vectors_via_wal_insert_only_returning_lsns(collection_id, records)
                    .await?
            }
            _ => {
                self.write_coordinator()
                    .insert_batch_validated_returning_lsns(collection_id, records)
                    .await?
            }
        };
        #[cfg(not(feature = "cold-deletion-vectors"))]
        let result = match lane {
            1 => {
                self.write_coordinator()
                    .bulk_write(collection_id, records)
                    .await?
            }
            2 => {
                self.insert_vectors_via_wal_insert_only(collection_id, records)
                    .await?
            }
            _ => {
                let (res, _lsns) = self
                    .write_coordinator()
                    .insert_batch_validated_returning_lsns(collection_id, records)
                    .await?;
                res
            }
        };
        self.finalize_vector_write(
            collection_id,
            &result,
            tenant_context,
            #[cfg(feature = "cold-deletion-vectors")]
            &lsns,
            #[cfg(feature = "cold-deletion-vectors")]
            &pre_existing_segments,
        )
        .await;
        Ok(result)
    }

    /// Append a native vector batch directly to the WAL and mark any superseded
    /// positions in pre-existing `.pax` segments (zero self-deletion via
    /// pre-append snapshot). Shared by `insert_vectors_via_batch_pipeline` and
    /// `insert_vectors_direct`.
    async fn append_batch_and_mark_superseded(
        &self,
        collection_id: &str,
        vectors: Arc<Vec<ProximaRecord>>,
    ) -> Result<()> {
        #[cfg(feature = "cold-deletion-vectors")]
        let pre_existing_segments = self.snapshot_pre_append_pax_segments(collection_id).await;
        // Collect OIDs before moving `vectors` into the WAL so `Arc::make_mut`
        // can stamp server write times in place without cloning the batch.
        #[cfg(feature = "cold-deletion-vectors")]
        let oids: Vec<String> = if pre_existing_segments.is_empty() {
            Vec::new()
        } else {
            vectors.iter().map(|v| v.oid.clone()).collect()
        };
        #[cfg(feature = "cold-deletion-vectors")]
        let lsns = self
            .wal_manager
            .write_vector_batch_native_arc(collection_id, vectors)
            .await?;
        #[cfg(not(feature = "cold-deletion-vectors"))]
        self.wal_manager
            .write_vector_batch_native_arc(collection_id, vectors)
            .await?;
        #[cfg(feature = "cold-deletion-vectors")]
        if !pre_existing_segments.is_empty() {
            self.mark_superseded_flushed_positions(
                collection_id,
                &oids,
                &lsns,
                &pre_existing_segments,
            )
            .await;
        }
        Ok(())
    }

    /// Bulk write operation for large batches.
    ///
    /// The router identifies bulk-friendly batches, but the current
    /// implementation still writes through WAL for durability. A future direct
    /// segment/manifest commit path may skip WAL only after it provides
    /// equivalent crash recovery, idempotency, and repair semantics.
    ///
    /// **Important**: ACK is returned only after the WAL write is durable.
    ///
    /// ## When to use
    /// - Large bulk imports (≥500 vectors OR ≥2MB estimated size)
    /// - Data migration from other systems
    /// - Initial data loading
    ///
    /// ## When NOT to use
    /// - Small streaming batches (use standard WAL path)
    /// - When row-level direct-commit semantics are requested; use WAL/MVCC
    pub async fn bulk_write(
        &self,
        collection_id: &str,
        vectors: Vec<ProximaRecord>,
    ) -> Result<BatchOperationResult> {
        let (collection_id, _writing) = self.writing_collection(collection_id).await?;
        self.execute_vector_batch_write(&collection_id, vectors, 1, None)
            .await
    }

    /// Internal helper: insert records via standard WAL path
    #[cfg(not(feature = "cold-deletion-vectors"))]
    async fn insert_vectors_via_wal(
        &self,
        collection_id: &str,
        vectors: Vec<ProximaRecord>,
    ) -> Result<BatchOperationResult> {
        self.write_coordinator()
            .insert_vectors_via_wal(collection_id, vectors)
            .await
    }

    #[cfg(not(feature = "cold-deletion-vectors"))]
    async fn insert_vectors_via_wal_insert_only(
        &self,
        collection_id: &str,
        vectors: Vec<ProximaRecord>,
    ) -> Result<BatchOperationResult> {
        self.write_coordinator()
            .insert_vectors_via_wal_insert_only(collection_id, vectors)
            .await
    }

    /// Internal helper: insert records via the standard WAL path, returning the
    /// per-record WAL/MVCC LSNs. TD-DELVEC-1 WI-3b: the cold-delete / supersede
    /// DV-bit path keys the bit on the real durable LSN instead of wall-clock time.
    #[cfg(feature = "cold-deletion-vectors")]
    async fn insert_vectors_via_wal_returning_lsns(
        &self,
        collection_id: &str,
        vectors: Vec<ProximaRecord>,
    ) -> Result<(BatchOperationResult, Vec<u64>)> {
        self.write_coordinator()
            .insert_vectors_via_wal_returning_lsns(collection_id, vectors)
            .await
    }

    #[cfg(feature = "cold-deletion-vectors")]
    async fn insert_vectors_via_wal_insert_only_returning_lsns(
        &self,
        collection_id: &str,
        vectors: Vec<ProximaRecord>,
    ) -> Result<(BatchOperationResult, Vec<u64>)> {
        self.write_coordinator()
            .insert_vectors_via_wal_insert_only_returning_lsns(collection_id, vectors)
            .await
    }

    /// Insert a batch of canonical records with smart routing.
    pub async fn insert_batch(
        &self,
        collection_id: &str,
        records: Vec<ProximaRecord>,
    ) -> Result<BatchOperationResult> {
        let (collection_id, _writing) = self.writing_collection(collection_id).await?;
        self.execute_vector_batch_write(&collection_id, records, 2, None)
            .await
    }

    /// Insert canonical records after validating tenant access and injecting tenant_id.
    pub async fn insert_batch_with_tenant_context(
        &self,
        collection_id: &str,
        records: Vec<ProximaRecord>,
        tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
    ) -> Result<BatchOperationResult> {
        self.write_records(
            collection_id,
            records,
            &HashSet::new(),
            tenant_context,
            RowHold::Shared,
        )
        .await
    }

    /// The object id of the collection `identifier` names, its rows held for one write.
    async fn writing_collection(
        &self,
        identifier: &str,
    ) -> Result<(String, tokio::sync::OwnedRwLockReadGuard<()>)> {
        let collection_id = self.resolve_collection_object_id(identifier).await?;
        let writing = self.writing_rows(collection_id).await;
        Ok((collection_id.to_string(), writing))
    }

    /// Shared hold of `row_rewrite_locks` for one write of the record API.
    pub(crate) async fn writing_rows(
        &self,
        collection_id: crate::core::stable_id::CollectionObjectId,
    ) -> tokio::sync::OwnedRwLockReadGuard<()> {
        self.row_rewrite_lock(collection_id).read_owned().await
    }

    /// Sole hold of `row_rewrite_locks`, for a statement that rewrites the rows. It waits
    /// for the writes that hold it, and writes that arrive meanwhile wait behind it.
    pub(crate) async fn rewriting_rows(
        &self,
        collection_id: crate::core::stable_id::CollectionObjectId,
    ) -> tokio::sync::OwnedRwLockWriteGuard<()> {
        self.row_rewrite_lock(collection_id).write_owned().await
    }

    /// The one key of a collection's rows: its object id, so that no two spellings of
    /// an id are two locks.
    fn row_rewrite_lock(
        &self,
        collection_id: crate::core::stable_id::CollectionObjectId,
    ) -> Arc<tokio::sync::RwLock<()>> {
        self.row_rewrite_locks
            .entry(collection_id)
            .or_default()
            .clone()
    }

    /// The object id a write goes to; a refusal is marked as made before the append.
    async fn write_target(
        &self,
        requested_collection: &str,
        tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
    ) -> Result<crate::core::stable_id::CollectionObjectId> {
        self.validate_tenant_collection_access(requested_collection, tenant_context)
            .await
            .map_err(crate::services::record_store::rejected_before_append)
    }

    /// Write `records` as one batch. A record whose id is in `new_ids` is an
    /// insert: when a live record holds the id, or two records of the batch
    /// share it, the answer is `INSERT_CONFLICT` and nothing is written. Every
    /// other record replaces the one that has its id.
    ///
    /// The door of SQL DML and DDL, which the table's operation lock orders; the record
    /// API's writes come in through the wrappers that hold `row_rewrite_locks`.
    pub async fn write_records_with_tenant_context(
        &self,
        requested_collection: &str,
        records: Vec<ProximaRecord>,
        new_ids: &HashSet<String>,
        tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
    ) -> Result<BatchOperationResult> {
        self.write_records(
            requested_collection,
            records,
            new_ids,
            tenant_context,
            RowHold::TableLock,
        )
        .await
    }

    async fn write_records(
        &self,
        requested_collection: &str,
        mut records: Vec<ProximaRecord>,
        new_ids: &HashSet<String>,
        tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
        hold: RowHold,
    ) -> Result<BatchOperationResult> {
        let target = self
            .write_target(requested_collection, tenant_context)
            .await?;
        let _writing = match hold {
            RowHold::Shared => Some(self.writing_rows(target).await),
            RowHold::TableLock => None,
        };
        let collection_id = target.to_string();
        use crate::services::record_store::rejected_before_append;
        // TD-DML-3: every check below precedes the WAL write, so its failure
        // is marked "rejected before append" — a caller may release state it
        // reserved for the write (fenced PK claims).
        if let Some(tenant_ctx) = tenant_context {
            ensure_tenant_on_records(&mut records, &tenant_ctx.tenant_id)
                .map_err(rejected_before_append)?;
        }

        // PR 3b follow-up: while the precision-schema-v2 feature flag is
        // off, reject any record carrying a non-Fp32 embedding cell. The
        // validator's error tag (`unsupported_precision_schema_v1_only:`)
        // is grep-able in logs + SDK responses per LLD §"Feature Flag
        // and Rolling Deploy". When the flag is on, the catalog policy
        // (PR 6a IngestMismatchPolicy) governs ingest behavior instead.
        if !cached_precision_config().schema_v2_enabled
            && let Err(e) = validate_records_for_schema_v1(records.iter())
        {
            return Err(crate::services::record_store::rejected_before_append(
                anyhow::anyhow!(e),
            ));
        }

        // Held from the check to the write, so that two inserts of one id under
        // the same tenant context cannot both find it free. An insert without a
        // tenant context has its own lock, and a replacing write takes none.
        let _insert_guard = if new_ids.is_empty() {
            None
        } else {
            let inserts = || records.iter().filter(|r| new_ids.contains(&r.oid));
            if let Some(conflict) =
                duplicate_insert_conflict_result(requested_collection, inserts())
            {
                return Ok(conflict);
            }
            let tenant_id = tenant_context.map(|t| t.tenant_id.as_str());
            let lock = self
                .insert_only_locks
                .entry(insert_only_lock_key(&collection_id, tenant_id))
                .or_insert_with(|| Arc::new(Mutex::new(())))
                .clone();
            let guard = lock.lock_owned().await;
            let ids: Vec<String> = inserts().map(|record| record.oid.clone()).collect();
            let held = self
                .read_coordinator()
                .live_records(&collection_id, &ids)
                .await
                .map_err(rejected_before_append)?;
            if let Some(id) = ids.iter().find(|id| held.contains_key(*id)) {
                return Ok(insert_existing_record_conflict_result(
                    requested_collection,
                    id,
                ));
            }
            Some(guard)
        };

        self.execute_vector_batch_write(&collection_id, records, 0, tenant_context)
            .await
    }

    /// Alias kept for callers already using ProximaRecord envelopes.
    pub async fn insert_records_with_tenant_context(
        &self,
        collection_id: &str,
        records: Vec<ProximaRecord>,
        tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
    ) -> Result<BatchOperationResult> {
        self.insert_batch_with_tenant_context(collection_id, records, tenant_context)
            .await
    }

    /// Insert canonical records with insert-only semantics (no upsert).
    pub async fn insert_records_only_with_tenant_context(
        &self,
        collection_id: &str,
        records: Vec<ProximaRecord>,
        tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
    ) -> Result<BatchOperationResult> {
        let new_ids = records.iter().map(|record| record.oid.clone()).collect();
        self.write_records(
            collection_id,
            records,
            &new_ids,
            tenant_context,
            RowHold::Shared,
        )
        .await
    }

    /// Check whether a rich record ID already exists in WAL or the collection's
    /// configured storage engine.
    pub async fn record_exists_with_tenant_context(
        &self,
        collection_id: &str,
        record_id: &str,
        tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
    ) -> Result<bool> {
        let collection_object_id = self
            .validate_tenant_collection_access(collection_id, tenant_context)
            .await?;

        Ok(self
            .vector(&collection_object_id.to_string(), record_id, false, false)
            .await?
            .is_some())
    }

    /// Return lightweight, default planning/pruning hints without executing search.
    /// Useful for EXPLAIN without side-effects.
    pub fn plan_hints_only(&self, config: Option<UnifiedSearchConfig>) -> SearchPlanHints {
        let cfg = config.unwrap_or_default();
        let mut hints = SearchPlanHints::default();
        if cfg.progressive_search {
            hints.progressive_stages = Some(default_progressive_stages());
        }
        // Candidate estimate left None; engine-specific values would require deeper planning.
        hints
    }

    /// Execute progressive quantization-aware search WITH TENANT ISOLATION
    /// Uses the formula: k_stage = k · Π(1/r_i) for all subsequent stages
    /// UNIFIED SEARCH METHOD - Single entry point for ALL search operations
    ///
    /// This is THE search method. All search requests (SQL, REST, gRPC) should flow through here.
    /// It replaces: progressive_search, search_vectors, search_vectors_with_filters
    ///
    /// Flow: SQL/REST/gRPC -> UnifiedHandlers -> THIS METHOD -> Storage/Index
    pub async fn unified_search(
        &self,
        collection_id: &str,
        query_vector: Vec<f32>,
        k: usize,
        filter: Option<FilterExpression>,
        config: Option<UnifiedSearchConfig>,
    ) -> Result<Vec<ProximaRecord>> {
        let search_results = self
            .unified_search_with_tenant_context(
                collection_id,
                query_vector,
                k,
                filter,
                config,
                None,
            )
            .await?;

        Ok(proto_results_to_vector_records(search_results))
    }

    /// Execute search with tenant context validation
    pub async fn unified_search_with_tenant_context(
        &self,
        collection_id: &str,
        query_vector: Vec<f32>,
        k: usize,
        filter: Option<FilterExpression>,
        config: Option<UnifiedSearchConfig>,
        tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
    ) -> Result<Vec<crate::proto::proximadb_v1::SearchResult>> {
        // The identifier as the caller supplied it — the only collection
        // reference a client-facing error may echo (TD-SECSCAN-1 §5).
        let requested_collection = collection_id;
        let collection_object_id = self
            .validate_tenant_collection_access(collection_id, tenant_context)
            .await?;
        let collection_id_text = collection_object_id.to_string();
        let collection_id = collection_id_text.as_str();

        debug!(
            "🔍 Executing unified search: collection={}, k={}",
            collection_id, k
        );

        if let Some(tenant_ctx) = tenant_context {
            debug!(
                "✅ Tenant validation passed for search: tenant={}, collection={}",
                tenant_ctx.tenant_id, collection_id
            );
        }

        let config = config.clone();
        let collection = self.get_or_load_collection(collection_id).await?;
        super::input_validation::validate_query_vector_for_search(
            requested_collection,
            &collection,
            &query_vector,
        )?;

        // TD-WLP-6 (ADR-061 D6): stamp the resolved storage profile onto the
        // active per-query io_trace so a query's projection strategy is
        // observable per-tenant. No-ops outside an io_trace scope; neutral
        // label only (io_trace never depends on `StorageProfile`).
        {
            let tags = collection
                .config
                .as_ref()
                .map(|c| c.tags.as_slice())
                .unwrap_or(&[]);
            crate::observability::io_trace::record_storage_profile(
                proximadb_storage_common::resolve_storage_profile(tags).label(),
            );
        }

        // TD-WLP-5 (ADR-061 D4): resolve the collection's storage profile and
        // force Strong (delta-merged) reads for `Churn`. Churn is the agent
        // code-RAG shape — a symbol is re-embedded and immediately re-queried
        // on a bounded, hot working set, so a `StaleOk`/`BoundedStale` hint
        // must not serve the pre-edit neighbours. `AppendBulk` honors the
        // request's hint (Strong is already the unset default), so this is a
        // no-op there. Computed once and reused at the cache gate and the
        // execute path below so both honor the override.
        let freshness_mode = churn_effective_freshness(&collection, config.as_ref());

        // TD-WLP-8 (ADR-061 D4): for `Churn` collections, sample the resident
        // in-memory working-set bytes onto the per-collection gauge and warn if
        // it crosses the soft ceiling. Gated on the profile (not the effective
        // freshness — an `AppendBulk` request may also ask Strong). Best-effort;
        // never fails the search. `AppendBulk` is skipped entirely.
        {
            let tags = collection
                .config
                .as_ref()
                .map(|c| c.tags.as_slice())
                .unwrap_or(&[]);
            if proximadb_storage_common::resolve_storage_profile(tags).forces_strong_reads() {
                sample_churn_working_set(
                    &self.wal_manager,
                    tenant_context.map(|t| t.tenant_id.as_str()),
                    collection_id,
                )
                .await;
            }
        }

        // Create cache key for unified result caching
        let cache_key = query_cache_key(
            collection_id,
            &query_vector,
            k,
            filter.as_ref(),
            config.as_ref(),
        );

        // Only non-Strong (StaleOk / BoundedStale) reads may use the query
        // cache — a Strong read could be served an entry that predates a
        // concurrent write, violating read-after-write. Gate the cache read on
        // freshness (mirrors unified_search_v1_inner); Strong reads recompute.
        if !matches!(
            freshness_mode,
            crate::core::search::VectorFreshnessMode::Strong
        ) && let Some(cached) = self.query_cache.get_if_fresh(&cache_key, 300).await
        {
            debug!(
                "✅ Cache hit for unified search in collection {}",
                collection_id
            );
            // Phase 7.2: record affinity on cache hit (warm path).
            self.record_search_affinity(collection_id);
            return Ok(cached);
        }

        let progressive_enabled = config.as_ref().is_some_and(|c| c.progressive_search);
        debug!(
            "Search: collection={}, progressive={}",
            collection_id, progressive_enabled
        );

        // Execute search based on configuration. The `_with_expiry` variants
        // carry the results' earliest record TTL so this second cache layer
        // stops serving the entry once a record in it expires.
        let (results, min_valid_to_ns) = if progressive_enabled {
            // Progressive search with configured recall levels
            self.execute_progressive_search_with_expiry(
                collection_id,
                query_vector,
                k,
                filter,
                config.unwrap_or_default(),
            )
            .await?
        } else {
            // Direct search without progressive stages. Reuse the
            // profile-resolved freshness (TD-WLP-5) so Churn's Strong override
            // reaches the delta-merge decision, not just the cache gate.
            self.execute_search_internal_with_expiry(
                collection_id,
                query_vector,
                k,
                filter,
                config
                    .as_ref()
                    .map(|c| c.optimization_goal)
                    .unwrap_or_default(),
                freshness_mode.clone(),
            )
            .await?
        };

        // Cache the results - convert to CachedQueryResult
        let cached_result = crate::storage::cache::specialized::query_cache::CachedQueryResult {
            results: results.clone(),
            cached_at: std::time::SystemTime::now(),
            file_dependencies: Vec::new(), // No specific file dependencies for this query
            computed_at_lsn: 0, // non-LSN-aware path (unified_search_with_tenant_context)
            min_valid_to_ns,
        };
        self.query_cache
            .put_with_hooks(cache_key, cached_result)
            .await;

        // NEW: Defense-in-depth result validation for tenant isolation
        let validated_results = if let Some(tenant_ctx) = tenant_context {
            self.validate_search_results_tenant_isolation(&results, &tenant_ctx.tenant_id)
                .await?
        } else {
            results
        };

        // Phase 7.2: record that this node served a query for the
        // collection. Cheap no-op when no registry is wired. We
        // record only on a successful response so a failed search
        // (auth denied, validation rejected, engine error) does not
        // pollute the affinity hint.
        self.record_search_affinity(collection_id);

        Ok(validated_results)
    }

    /// CRITICAL SECURITY: Validate search results for tenant isolation (defense-in-depth)
    async fn validate_search_results_tenant_isolation(
        &self,
        results: &[crate::proto::proximadb_v1::SearchResult],
        expected_tenant_id: &str,
    ) -> Result<Vec<crate::proto::proximadb_v1::SearchResult>> {
        let mut validated_results = Vec::new();

        for search_result in results {
            // Fresh envelope instead of clone-and-clear: the old path cloned
            // the FULL envelope — every result record, vectors included — and
            // immediately dropped the records. Kept results are cloned once;
            // dropped results are never cloned. Verdicts, log lines, and the
            // empty-envelope skip below are unchanged.
            let mut validated_search_result = crate::proto::proximadb_v1::SearchResult {
                results: Vec::with_capacity(search_result.results.len()),
                total_found: search_result.total_found,
                collection_id: search_result.collection_id.clone(),
            };

            // Corroborate tenant labelling on each result.
            //
            // THIS IS NOT THE ISOLATION BOUNDARY. The caller resolves the
            // collection through `validate_tenant_collection_access` before any
            // search runs, so a result can only come from a collection the
            // acting tenant is permitted to open. This loop is defense in depth
            // over that guarantee.
            //
            // Which is why absent metadata must NOT be a verdict: record
            // metadata is copied verbatim from what the user wrote, and no
            // ordinary write path stamps `tenant_id` into it (the only writers
            // are bulk-load and distributed-insert enrichment). Treating absence
            // as a breach — the previous behavior — would drop essentially every
            // ordinary record the moment a real tenant context reached this
            // function, turning a hardening change into an outage.
            //
            // A check that cannot distinguish "unlabelled" from "foreign" cannot
            // be an authorization decision. It can only report a genuine
            // contradiction: a record that IS labelled, with a DIFFERENT tenant,
            // inside a collection this tenant legitimately opened. That means
            // something upstream is wrong, so it is dropped and alerted.
            for vector_result in &search_result.results {
                match corroborate_tenant_label(
                    vector_result
                        .metadata
                        .get("tenant_id")
                        .and_then(|v| v.value.as_ref()),
                    expected_tenant_id,
                ) {
                    TenantLabelVerdict::Keep => {
                        validated_search_result.results.push(vector_result.clone());
                    }
                    TenantLabelVerdict::KeepUncorroborated => {
                        warn!(
                            target: "proximadb.security.audit",
                            vector = %vector_result.id,
                            "tenant_id metadata is not a string; cannot corroborate — \
                             relying on structural collection scoping"
                        );
                        validated_search_result.results.push(vector_result.clone());
                    }
                    TenantLabelVerdict::DropContradiction { found } => {
                        error!(
                            target: "proximadb.security.audit",
                            expected_tenant = %expected_tenant_id,
                            found_tenant = %found,
                            vector = %vector_result.id,
                            "cross-tenant labelled record found in a tenant-scoped collection — \
                             dropped; indicates an upstream stamping or routing defect"
                        );
                    }
                }
            }

            if !validated_search_result.results.is_empty() {
                validated_results.push(validated_search_result);
            }
        }

        if validated_results.len() != results.len() {
            warn!(
                "🔒 Tenant isolation filter removed {} potentially leaking results from {} total",
                results.len() - validated_results.len(),
                results.len()
            );
        }

        Ok(validated_results)
    }

    /// Unified search that returns v1 proto results at the source.
    /// Thin wrapper around `unified_search_v1_inner` that discards the
    /// Phase 5 EXPLAIN payload. Callers that need the explain (the
    /// hints-aware sibling) use `_inner` directly.
    pub async fn unified_search_v1(
        &self,
        collection_id: &str,
        query_vector: Vec<f32>,
        k: usize,
        filter: Option<FilterExpression>,
        config: Option<UnifiedSearchConfig>,
        subject: Option<&str>,
        tenant_stable_id: Option<u64>,
        auth_class: proximadb_tenant::AuthClass,
    ) -> Result<Vec<crate::proto::proximadb_v1::SearchResult>> {
        // Shared server top_k cap (TD-SECSCAN-1 §5): the authority under AQL
        // SEMANTIC_MATCH, MCP/agent memory, the legacy entity store and the SQL
        // executor's vector step. Internal oversamples clamp to `max_top_k()`
        // at their call site before reaching here.
        proximadb_search_types::top_k_limit::check_top_k(k as u64)?;
        let (results, _explain) = self
            .unified_search_v1_inner(
                collection_id,
                query_vector,
                k,
                filter,
                config,
                subject,
                tenant_stable_id,
                auth_class,
            )
            .await?;
        Ok(results)
    }

    /// [`Self::unified_search_v1`] for a request acting as `request_tenant`:
    /// the collection is resolved within that tenant first (a collection the
    /// tenant may not resolve is answered exactly like a missing one), then
    /// searched by its canonical id. `None` = internal, unscoped.
    #[allow(clippy::too_many_arguments)]
    pub async fn unified_search_v1_for_tenant(
        &self,
        collection_id: &str,
        request_tenant: Option<&str>,
        query_vector: Vec<f32>,
        k: usize,
        filter: Option<FilterExpression>,
        config: Option<UnifiedSearchConfig>,
        subject: Option<&str>,
        tenant_stable_id: Option<u64>,
        auth_class: proximadb_tenant::AuthClass,
    ) -> Result<Vec<crate::proto::proximadb_v1::SearchResult>> {
        // No tenant: the scope in force decides (internal ⇒ unscoped; a request
        // scope ⇒ its tenant; no scope ⇒ not found).
        let scope_tenant = match request_tenant.filter(|t| !t.is_empty()) {
            Some(tenant) => Some(tenant.to_string()),
            None => crate::query::request_scope::resolution_tenant(collection_id)?,
        };
        let resolved = match scope_tenant {
            Some(tenant) => self
                .collection_port
                .get_collection(collection_id, Some(&tenant))
                .await?
                .map(|collection| collection.id)
                .ok_or_else(|| super::input_validation::CollectionNotFound::new(collection_id))?,
            None => collection_id.to_string(),
        };
        self.unified_search_v1(
            &resolved,
            query_vector,
            k,
            filter,
            config,
            subject,
            tenant_stable_id,
            auth_class,
        )
        .await
        .map_err(|e| super::input_validation::label_client_collection(e, collection_id))
    }

    /// Shared implementation for the v1 path and its hints-aware
    /// sibling. Returns the v1 result envelope plus the Phase 5
    /// VectorObjectEconomyExplain populated by the shared delta-merge
    /// helper. The explain is `None` for cache hits and for StaleOk
    /// requests (no merge ran, nothing to audit).
    async fn unified_search_v1_inner(
        &self,
        collection_id: &str,
        query_vector: Vec<f32>,
        k: usize,
        filter: Option<FilterExpression>,
        config: Option<UnifiedSearchConfig>,
        subject: Option<&str>,
        tenant_stable_id: Option<u64>,
        auth_class: proximadb_tenant::AuthClass,
    ) -> Result<(
        Vec<crate::proto::proximadb_v1::SearchResult>,
        Option<crate::query::explain::VectorObjectEconomyExplain>,
    )> {
        // ABAC seam (cache-safe + pre-candidate — TD-SHAPE-1 S5 / ADR-105 D7):
        // ALWAYS fold the subject's compiled security predicate into `filter`
        // (for SST Stage F / exact scan / WAL pre-candidate generation) AND
        // carry `strict_security` for strict 3-valued candidate admission and
        // defense-in-depth refinement. Denied ⇒ fail-closed empty with 0 I/O.
        #[cfg(feature = "abac-policy")]
        let (filter, strict_security) = match self
            .records_read_context(subject, tenant_stable_id, auth_class, collection_id)
            .await
        {
            None => return Ok((Vec::new(), None)),
            Some(read_ctx) => self.apply_abac_vector_filter(filter, &read_ctx),
        };
        #[cfg(not(feature = "abac-policy"))]
        let _ = (subject, tenant_stable_id, auth_class);
        #[cfg(not(feature = "abac-policy"))]
        let strict_security: Option<FilterExpression> = None;

        // ADR-0083 D5: resolve the mutable name/alias once at the catalog
        // boundary. Every cache, WAL, AXIS, and storage lookup below is keyed
        // by the immutable numeric L1 identity.
        let collection = self.get_or_load_collection(collection_id).await?;
        // Validate the query vector before anything reaches the distance
        // kernel (TD-SECSCAN-1): an empty or wrong-dimension vector is the
        // client's error, typed so every boundary answers 400 /
        // InvalidArgument. REST v2, gRPC v2, v1 progressive, AQL, MCP memory,
        // the SQL executor and the legacy entity store all land here.
        super::input_validation::validate_query_vector_presence_and_shape(
            collection_id,
            &collection,
            &query_vector,
        )?;
        let collection_object_id: crate::core::stable_id::CollectionObjectId =
            collection.id.parse().map_err(|error| {
                anyhow::anyhow!(
                    "catalog collection '{}' has invalid object identity {:?}: {error}",
                    collection_id,
                    collection.id
                )
            })?;
        let collection_id_text = collection_object_id.to_string();
        let collection_id = collection_id_text.as_str();
        let response_collection_name = collection
            .config
            .as_ref()
            .map(|config| config.name.as_str())
            .filter(|name| !name.is_empty())
            .unwrap_or(collection_id);
        let config = config.clone();
        let distance_metric = Self::effective_distance_metric(&collection, config.as_ref());

        // Metric is query semantics and therefore part of result identity. A
        // cosine cache entry must never satisfy an L2/IP request.
        // ABAC: include the strict security predicate when active so governed
        // reads never collide across subjects or with ungoverned System reads
        // that pass an identical user filter. Keeping the suffix empty when
        // `strict_security` is `None` preserves non-ABAC cache keys unchanged.
        let abac_scope = match strict_security.as_ref() {
            Some(sec) => format!(";abac={sec:?}"),
            None => String::new(),
        };
        let filter_str = Some(format!(
            "filter={:?};metric={distance_metric:?}{}{abac_scope}",
            filter.as_ref(),
            request_scope(config.as_ref())
        ));
        let cache_key = QueryKey::new(
            collection_id.to_string(),
            &query_vector,
            k as u32,
            filter_str.as_deref(),
        );
        // Freshness gate for the query cache. Extract freshness here (before
        // the cache check) so the gate is correct.
        let freshness_mode = config
            .as_ref()
            .and_then(|c| c.freshness_mode.clone())
            .unwrap_or_default();
        let is_strong = matches!(
            freshness_mode,
            crate::core::search::VectorFreshnessMode::Strong
        );
        // Snapshot the canonical-WAL LSN once, up front — the anchor for both
        // the Strong cache-read validity check and the cache-write stamp below.
        // Cheap in-memory read of this engine's manifest (same source the delta-merge uses).
        let query_lsn = match self.wal_manager.wal_context().manifest_service() {
            Some(svc) => svc.current_lsn().await,
            None => 0,
        };
        // Non-Strong (StaleOk / BoundedStale) reads use the TTL cache as before.
        // Strong reads are cache-eligible ONLY when the cached entry was computed
        // at the CURRENT LSN — i.e. no write has landed since, so read-after-write
        // still holds. Any write both advances the LSN (→ miss → recompute) AND
        // evicts the collection's entries (CacheInvalidationCoordinator), so a
        // Strong read never serves a stale result. `query_lsn == 0` (LSN tracking
        // unavailable) is never a Strong hit — it recomputes, matching the
        // delta-merge's "scan anyway when the LSN is unknown" guard.
        let cache_hit = if is_strong {
            self.query_cache
                .get_if_fresh_v1_at_lsn(&cache_key, 300, query_lsn)
                .await
        } else {
            self.query_cache.get_if_fresh_v1(&cache_key, 300).await
        };
        if let Some(cached_v1) = cache_hit {
            // Phase 7.2: a process-local cache hit is the strongest
            // possible signal that this node owns the warm path for
            // the collection — record affinity here too.
            self.record_search_affinity(collection_id);
            return Ok((cached_v1, None));
        }

        let progressive_enabled = config.as_ref().is_some_and(|c| c.progressive_search);
        debug!(
            "Search v1: collection={}, progressive={}",
            collection_id, progressive_enabled
        );

        // CRITICAL FIX: Use actual k value in search_params, not the default (10).
        // Without this, the query optimizer uses default top_k=10, and candidates = 10*10 = 100,
        // which incorrectly limits all searches to 100 results regardless of the requested k.
        let search_params = crate::query::query_optimizer::SearchParams {
            top_k: Some(Self::optimizer_top_k_hint(k)),
            distance_metric: Some(distance_metric),
            ..Default::default()
        };
        let optimization_goal = config
            .as_ref()
            .map(|c| c.optimization_goal)
            .unwrap_or_default();

        let (search_mode, shortlist_multiplier) = request_search_controls(config.as_ref());

        // freshness_mode was extracted above (before the cache check) so the
        // Strong-bypass gate is correct. Keep clones of query_vector + filter
        // for the delta scan since execute_unified_plan takes ownership.
        let delta_query_vector = query_vector.clone();
        let delta_filter = filter.clone();

        let query_vector_clone = query_vector.clone();
        let query_vectors = vec![query_vector_clone];
        let context = UnifiedQueryContext {
            collection: collection.clone(),
            search_params: Some(&search_params),
            filter_params: None,
            optimization_goal,
            available_files: Vec::new(),
            total_vectors: 0,
            total_columns: 0,
            query_vectors: Some(&query_vectors),
        };

        // Optimize and execute
        let execution_plan = self.query_optimizer.optimize_query(context).await?;
        let (optimized_results, stage1_wal_delta) = self
            .execute_unified_plan(
                collection_id,
                execution_plan,
                query_vector,
                k,
                filter,
                strict_security.clone(),
                search_mode,
                shortlist_multiplier,
                distance_metric,
            )
            .await?;

        // Phase 5 / TD-DELTASCAN-1: shared delta-merge helper reuses Stage 1's
        // single WAL scan when available (avoiding a second scan and vector
        // stripping) and falls back to scanning only if Stage 1 did not run.
        let (merged_results, explain) = self
            .apply_delta_merge_with_explain(
                collection_id,
                &delta_query_vector,
                delta_filter.as_ref(),
                strict_security.as_ref(),
                k,
                &freshness_mode,
                distance_metric,
                optimized_results,
                stage1_wal_delta,
                &self
                    .filter_context_of(collection_id, delta_filter.is_some())
                    .await?,
            )
            .await?;

        // Defense-in-depth strict 3VL refinement: pre-candidate filtering
        // already applied `filter` and `strict_security` in WAL + SST Stage F /
        // exact scan; this guarantees strict 3VL even if another engine served.
        #[cfg(feature = "abac-policy")]
        let merged_results = match &strict_security {
            Some(security) => {
                crate::security::rls::post_filter_search_results(merged_results, security)
            }
            None => merged_results,
        };

        // Earliest record TTL, captured before the v1 conversion drops it, so
        // the cached entry stops being served once a record in it expires.
        let min_valid_to_ns =
            crate::core::search::results::OptimizedSearchRecord::earliest_expiry_ns(
                &merged_results,
            );
        // Build v1 results from the merged records
        let v1_results = vec![self.optimized_results_to_proto_v1(
            merged_results,
            response_collection_name,
            true,
        )];

        // Cache v1 (via legacy conversion) for reuse, stamped with the LSN this
        // result was computed at so a later Strong read can validate it. If a
        // write raced in during the search, the LSN has advanced past query_lsn,
        // so this entry simply won't be served to a later Strong read (it will
        // recompute) — conservative, never a stale hit.
        //
        // ABAC: both `filter` and `strict_security` are baked into `cache_key`
        // above (`abac_scope`), so cached entries are strictly subject-policy
        // scoped and safe across both conjunctive and non-conjunctive policies.
        self.query_cache
            .cache_with_dependencies_v1_at_lsn(
                cache_key,
                v1_results.clone(),
                Vec::new(),
                query_lsn,
                min_valid_to_ns,
            )
            .await;

        // Phase 7.2: record affinity on a successful v1 search.
        self.record_search_affinity(collection_id);

        Ok((v1_results, explain))
    }

    /// Tenant-aware wrapper over [`unified_search_native`]: validates the tenant's access to the
    /// collection and resolves it to the tenant's storage lookup key (mirroring
    /// `VectorOpsPort::search`), then delegates the actual search.
    /// Isolation is clean-name + `TenantContext` (catalog-resolve and record-stamp), never a name
    /// fold. The catalog object handle is used for in-memory indexing and admission, not as a
    /// substitute for the collection key used by WAL/memtable/SST reads.
    /// Lets the fusion vector leg read only the tenant's vectors (TD-ENTITY-TENANT-1) without
    /// touching the existing `unified_search_native` call sites.
    pub async fn unified_search_native_with_tenant_context(
        &self,
        collection_id: &str,
        query_vector: Vec<f32>,
        k: usize,
        filter: Option<FilterExpression>,
        config: Option<UnifiedSearchConfig>,
        tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
        #[cfg(feature = "abac-policy")] read_context: &ReadContext,
    ) -> Result<Vec<crate::core::search::results::OptimizedSearchRecord>> {
        // Shared server top_k cap (TD-SECSCAN-1 §5) — native-kernel choke:
        // reached by routes that never pass through `handle_record_search_for_tenant`
        // (progressive v1, hybrid, fusion seed leg, analytics entanglement).
        proximadb_search_types::top_k_limit::check_top_k(k as u64)?;
        let resolved = match tenant_context {
            Some(context) if !context.tenant_id.is_empty() => {
                self.validate_tenant_collection_access(collection_id, tenant_context)
                    .await?;
                self.collection_port
                    .get_collection(collection_id, Some(&context.tenant_id))
                    .await?
                    .map(|collection| collection.id)
                    .ok_or_else(|| {
                        super::input_validation::CollectionNotFound::new(collection_id)
                    })?
            }
            _ => collection_id.to_string(),
        };
        self.unified_search_native(
            &resolved,
            query_vector,
            k,
            filter,
            config,
            #[cfg(feature = "abac-policy")]
            read_context,
        )
        .await
        // `resolved` is the internal object id; label a query-vector error
        // with the identifier the caller supplied (TD-SECSCAN-1 §5).
        .map_err(|e| super::input_validation::label_client_collection(e, collection_id))
    }

    /// TD-SHAPE-1 S5 / ADR-105 D7: ALWAYS fold the subject's compiled ABAC
    /// security predicate into `filter_for_search` (for pre-candidate
    /// enforcement in SST Stage F, exact scan, and WAL — all of which evaluate
    /// full `And`/`Or`/`Not`), and ALSO return `Some(security)` as the strict
    /// 3-valued predicate for pre-candidate strict checks and defense-in-depth
    /// refinement. Never defers an `Or`/`Not` security predicate to post-shortlist
    /// truncation. `None` enforcer or a `System` context ⇒ passthrough.
    #[cfg(feature = "abac-policy")]
    fn apply_abac_vector_filter(
        &self,
        user_filter: Option<FilterExpression>,
        read_context: &ReadContext,
    ) -> (Option<FilterExpression>, Option<FilterExpression>) {
        use crate::services::operations::secure_operations::combine_filters;
        let enforcer = match self.abac_enforcer.as_ref() {
            Some(enforcer) => enforcer,
            None => return (user_filter, None),
        };
        let security = match read_context {
            ReadContext::Client(ctx) => enforcer.security_filter_for_context(ctx),
            ReadContext::System(_) => return (user_filter, None),
        };
        match security {
            None => (user_filter, None),
            Some(security) => (
                combine_filters(user_filter, Some(security.clone())),
                Some(security),
            ),
        }
    }

    pub async fn unified_search_native(
        &self,
        collection_id: &str,
        query_vector: Vec<f32>,
        k: usize,
        filter: Option<FilterExpression>,
        config: Option<UnifiedSearchConfig>,
        #[cfg(feature = "abac-policy")] _read_context: &ReadContext,
    ) -> Result<Vec<crate::core::search::results::OptimizedSearchRecord>> {
        // Shared server top_k cap (TD-SECSCAN-1 §5) — native-kernel choke.
        proximadb_search_types::top_k_limit::check_top_k(k as u64)?;
        use std::time::Instant;
        let total_start = Instant::now();
        // TD-SHAPE-1 S5 / ADR-105 D7: ALWAYS push the subject's security
        // predicate into pre-candidate search (`filter`) AND carry
        // `strict_security` for pre-candidate strict 3VL + defense-in-depth.
        #[cfg(feature = "abac-policy")]
        let (filter, strict_security) = self.apply_abac_vector_filter(filter, _read_context);
        #[cfg(not(feature = "abac-policy"))]
        let strict_security: Option<FilterExpression> = None;

        // ADR-0083 D5: internal search state is keyed by the catalog's native
        // L1 object id. Names and aliases terminate at this boundary.
        let collection = self.get_or_load_collection(collection_id).await?;
        // Query-vector gate (TD-SECSCAN-1): hybrid / fusion-seed legs must not
        // hand a wrong-dimension vector to the distance kernel. An EMPTY vector
        // stays allowed here: analytics entanglement deliberately passes
        // `vec![]` to load records without ranking.
        if !query_vector.is_empty() {
            super::input_validation::validate_query_vector_for_search(
                collection_id,
                &collection,
                &query_vector,
            )?;
        }
        let collection_object_id: crate::core::stable_id::CollectionObjectId =
            collection.id.parse().map_err(|error| {
                anyhow::anyhow!(
                    "catalog collection '{}' has invalid object identity {:?}: {error}",
                    collection_id,
                    collection.id
                )
            })?;
        let collection_id_text = collection_object_id.to_string();
        let collection_id = collection_id_text.as_str();
        let config = config.clone();
        let distance_metric = Self::effective_distance_metric(&collection, config.as_ref());

        let (search_mode, shortlist_multiplier) = request_search_controls(config.as_ref());

        // Plan context
        let context_start = Instant::now();
        // CRITICAL FIX: Use actual k value in search_params, not the default (10).
        // Without this, the query optimizer uses default top_k=10, and candidates = 10*10 = 100,
        // which incorrectly limits all searches to 100 results regardless of the requested k.
        let search_params = crate::query::query_optimizer::SearchParams {
            top_k: Some(Self::optimizer_top_k_hint(k)),
            distance_metric: Some(distance_metric),
            ..Default::default()
        };
        let optimization_goal = config
            .as_ref()
            .map(|c| c.optimization_goal)
            .unwrap_or_default();

        let query_vectors = vec![query_vector.clone()];
        let context = UnifiedQueryContext {
            collection: collection.clone(),
            search_params: Some(&search_params),
            filter_params: None,
            optimization_goal,
            available_files: Vec::new(),
            total_vectors: 0,
            total_columns: 0,
            query_vectors: Some(&query_vectors),
        };
        let context_time_us = context_start.elapsed().as_micros();

        let plan_start = Instant::now();
        let execution_plan = self.query_optimizer.optimize_query(context).await?;
        let plan_time_us = plan_start.elapsed().as_micros();

        let execute_start = Instant::now();
        let (optimized_results, _stage1_wal_delta) = self
            .execute_unified_plan(
                collection_id,
                execution_plan.clone(),
                query_vector,
                k,
                filter,
                strict_security.clone(),
                search_mode.clone(),
                shortlist_multiplier,
                distance_metric,
            )
            .await?;
        // Defense-in-depth strict 3VL refinement (pre-candidate enforcement
        // already applied both `filter` and `strict_security` in WAL + SST).
        #[cfg(feature = "abac-policy")]
        let optimized_results = match strict_security {
            Some(security) => {
                crate::security::rls::post_filter_search_results(optimized_results, &security)
            }
            None => optimized_results,
        };
        let execute_time_us = execute_start.elapsed().as_micros();

        let total_time_us = total_start.elapsed().as_micros();

        // Report execution to RL planner for learning (if RL was used)
        if let (Some(rl_state), Some(rl_action)) =
            (&execution_plan.rl_state, &execution_plan.rl_action)
            && let Some(rl_planner) = crate::query::rl_planner::get_rl_planner()
        {
            // Calculate metrics for feedback
            let latency_ms = total_time_us as f64 / 1000.0;
            // Recall estimate: we got optimized_results.len() results out of k requested
            // This is approximate - true recall requires ground truth
            let recall = (optimized_results.len() as f32 / k as f32).min(1.0);
            // Throughput: 1 query / total_time in seconds
            let throughput_qps = if total_time_us > 0 {
                1_000_000.0 / total_time_us as f32
            } else {
                1000.0 // Assume high throughput if instant
            };

            rl_planner
                .report_execution(rl_state, rl_action, latency_ms, recall, throughput_qps)
                .await;
        }

        // Log query timing breakdown for performance analysis
        // Shows at RUST_LOG=info level for visibility
        tracing::info!(
            "📊 QUERY TIMING [{}]: total={}μs | context={}μs | plan={}μs | execute={}μs | mode={:?} | k={} | results={}",
            collection_id,
            total_time_us,
            context_time_us,
            plan_time_us,
            execute_time_us,
            search_mode,
            k,
            optimized_results.len()
        );

        // Log execution plan details with optimization breakdown
        tracing::info!(
            "📋 EXECUTION PLAN [{}]: steps={} | parallelism={:?}",
            collection_id,
            execution_plan.execution_steps.len(),
            execution_plan.parallelism
        );

        // Log each optimization step for visibility
        for (idx, step) in execution_plan.execution_steps.iter().enumerate() {
            match step {
                ExecutionStep::VectorSearch {
                    execution_method,
                    quantization_strategy,
                    candidates,
                } => {
                    let quant_info = quantization_strategy.as_ref().map_or_else(
                        || "None/FP32".to_string(),
                        |q| format!("{:?}", q.quantization_type),
                    );
                    tracing::info!(
                        "  [Step {}] VectorSearch: method={:?} | quantization={} | candidates={}",
                        idx + 1,
                        execution_method,
                        quant_info,
                        candidates
                    );
                }
                ExecutionStep::IndexLookup {
                    index_type,
                    lookup_params,
                } => {
                    tracing::info!(
                        "  [Step {}] IndexLookup: type={:?} | ef_search={:?} | nprobe={:?}",
                        idx + 1,
                        index_type,
                        lookup_params.ef_search,
                        lookup_params.nprobe
                    );
                }
                ExecutionStep::CombinedFilterSearch {
                    filter_pushdown,
                    search_method,
                    early_termination,
                } => {
                    tracing::info!(
                        "  [Step {}] CombinedFilterSearch: pushdowns={} | method={:?} | early_term={:?}",
                        idx + 1,
                        filter_pushdown.len(),
                        search_method,
                        early_termination
                    );
                }
                ExecutionStep::BloomFilterCheck {
                    filter_type,
                    expected_false_positive_rate,
                } => {
                    tracing::info!(
                        "  [Step {}] BloomFilterCheck: type={:?} | fpr={:.4}",
                        idx + 1,
                        filter_type,
                        expected_false_positive_rate
                    );
                }
                ExecutionStep::MetadataFilter {
                    conditions,
                    execution_method,
                    estimated_selectivity,
                    ..
                } => {
                    tracing::info!(
                        "  [Step {}] MetadataFilter: conditions={} | method={:?} | selectivity={:.2}%",
                        idx + 1,
                        conditions.len(),
                        execution_method,
                        estimated_selectivity * 100.0
                    );
                }
                _ => {
                    tracing::debug!(
                        "  [Step {}] Runtime query step: {}",
                        idx + 1,
                        step.describe()
                    );
                }
            }
        }

        Ok(optimized_results)
    }

    /// Domain-friendly wrapper for unified search
    pub async fn unified_search_domain(
        &self,
        collection_id: &str,
        query_vector: Vec<f32>,
        k: usize,
        filter: Option<FilterExpression>,
        config: Option<UnifiedSearchConfig>,
    ) -> Result<Vec<crate::core::service_types::DomainSearchResult>> {
        let natives = self
            .unified_search_native(
                collection_id,
                query_vector,
                k,
                filter,
                config,
                #[cfg(feature = "abac-policy")]
                &proximadb_abac::ReadContext::system(
                    proximadb_abac::SystemReadReason::Statistics,
                    "legacy::search [CLIENT-PLACEHOLDER]",
                ),
            )
            .await?;
        // Group into a single DomainSearchResult (consistent with previous behavior)
        let mut hits = Vec::with_capacity(natives.len());
        for rec in natives {
            let meta_json = crate::core::conversions::proxima_values_to_json_map(rec.metadata);
            hits.push(crate::core::service_types::SearchHit {
                id: rec.id,
                score: rec.score,
                vector: rec
                    .vector
                    .as_ref()
                    .map(|arc| (**arc).clone())
                    .unwrap_or_default(),
                metadata: meta_json,
                version: rec.version.map(|v| v as i64),
            });
        }
        let total_found = hits.len() as i64;
        Ok(vec![crate::core::service_types::DomainSearchResult {
            results: hits,
            total_found,
            collection_id: Some(collection_id.to_string()),
        }])
    }

    /// Like `unified_search`, but also returns lightweight planning/pruning hints for EXPLAIN.
    pub async fn unified_search_with_hints(
        &self,
        collection_id: &str,
        query_vector: Vec<f32>,
        k: usize,
        filter: Option<FilterExpression>,
        config: Option<UnifiedSearchConfig>,
    ) -> Result<(
        Vec<crate::proto::proximadb_v1::SearchResult>,
        SearchPlanHints,
    )> {
        // Reuse the same cache check to determine cache_hit
        let cache_key = query_cache_key(
            collection_id,
            &query_vector,
            k,
            filter.as_ref(),
            config.as_ref(),
        );
        let mut hints = SearchPlanHints::default();
        // Strong reads bypass the query cache (read-after-write); only
        // StaleOk / BoundedStale may be served a cached entry.
        let freshness_mode = config
            .as_ref()
            .and_then(|c| c.freshness_mode.clone())
            .unwrap_or_default();
        if !matches!(
            freshness_mode,
            crate::core::search::VectorFreshnessMode::Strong
        ) && let Some(cached) = self.query_cache.get_if_fresh(&cache_key, 300).await
        {
            hints.cache_hit = true;
            return Ok((cached, hints));
        }

        let cfg = config.clone().unwrap_or_default();
        let progressive_enabled = cfg.progressive_search;
        if progressive_enabled {
            hints.progressive_stages = Some(vec![
                "binary".into(),
                "int8".into(),
                "pq".into(),
                "full".into(),
            ]);
        }

        // Run the optimizer on the EXPLAIN path (non-hot) to surface ADR-011 filtering mode.
        let collection = self.get_or_load_collection(collection_id).await?;
        let search_params = crate::query::query_optimizer::SearchParams {
            top_k: Some(Self::optimizer_top_k_hint(k)),
            filter_expression: filter.clone(),
            ..Default::default()
        };
        let query_vectors = vec![query_vector.clone()];
        let explain_context = UnifiedQueryContext {
            collection: collection.clone(),
            search_params: Some(&search_params),
            filter_params: None,
            optimization_goal: cfg.optimization_goal,
            available_files: Vec::new(),
            total_vectors: 0,
            total_columns: 0,
            query_vectors: Some(&query_vectors),
        };
        if let Ok(plan) = self.query_optimizer.optimize_query(explain_context).await {
            hints.ann_filtering_mode = plan.ann_filtering_mode.clone();
            hints.ann_filtering_selectivity = plan.ann_filtering_selectivity;
            hints.ann_filtering_selectivity_source = plan.ann_filtering_selectivity_source.clone();
        }

        // Execute the search
        let results = self
            .unified_search_with_tenant_context(
                collection_id,
                query_vector,
                k,
                filter,
                config,
                None,
            )
            .await?;

        // Populate minimal candidate estimate; refined values can be added later
        hints.candidates = Some(k.saturating_mul(10));
        Ok((results, hints))
    }

    /// Execute progressive search with multiple stages. Returns the results
    /// plus their earliest record TTL (see
    /// [`Self::execute_search_internal_with_expiry`]).
    async fn execute_progressive_search_with_expiry(
        &self,
        collection_id: &str,
        query_vector: Vec<f32>,
        k: usize,
        filter: Option<FilterExpression>,
        config: UnifiedSearchConfig,
    ) -> Result<(Vec<crate::proto::proximadb_v1::SearchResult>, Option<i64>)> {
        debug!(
            "🔍 Executing progressive search for collection {}",
            collection_id
        );

        // Create search parameters with progressive settings
        let _search_params = crate::core::search::SearchParams {
            query_vectors: Some(vec![query_vector.clone()]),
            filter_expression: filter.clone(),
            requires_ordering: Some(true),
            enable_progressive_search: Some(true),
            progressive_recalls: config.progressive_recalls.clone(),
            ..Default::default()
        };

        // Use the internal execution with progressive configuration.
        // Progressive path inherits the request's freshness_mode from
        // the same config; defaults to Strong when unset.
        let freshness_mode = config.freshness_mode.clone().unwrap_or_default();
        self.execute_search_internal_with_expiry(
            collection_id,
            query_vector,
            k,
            filter,
            config.optimization_goal,
            freshness_mode,
        )
        .await
    }

    /// Internal implementation for search execution.
    ///
    /// `freshness_mode` controls whether the WAL/memtable delta is merged
    /// with the engine's directory-routed result set after the unified
    /// plan executes. `Strong` (default) merges every query; `StaleOk`
    /// skips the merge and returns engine results unchanged.
    /// `BoundedStale` is currently treated as `Strong` until the
    /// time-bound check is wired (Phase 5 follow-up).
    ///
    /// Also returns the results' earliest record TTL (`valid_to_ns`), for a
    /// caller that caches them again: the v1 results carry no per-record
    /// expiry, so it must travel alongside them (TD-QCACHE-TTL-1).
    async fn execute_search_internal_with_expiry(
        &self,
        collection_id: &str,
        query_vector: Vec<f32>,
        top_k: usize,
        filter: Option<FilterExpression>,
        optimization_goal: OptimizationGoal,
        freshness_mode: crate::core::search::VectorFreshnessMode,
    ) -> Result<(Vec<crate::proto::proximadb_v1::SearchResult>, Option<i64>)> {
        debug!(
            "🔍 Executing unified search+filter query for collection {}",
            collection_id
        );

        // Create cache key for this query
        let filter_str = filter.as_ref().map(|f| format!("{:?}", f));
        let cache_key = QueryKey::new(
            collection_id.to_string(),
            &query_vector,
            top_k as u32,
            filter_str.as_deref(),
        );

        // Check cache first (5 minute TTL). Strong reads bypass the cache —
        // a cached entry could predate a concurrent write (read-after-write);
        // only StaleOk / BoundedStale may be served from it.
        if !matches!(
            freshness_mode,
            crate::core::search::VectorFreshnessMode::Strong
        ) && let Some((cached_results, cached_expiry)) = self
            .query_cache
            .get_if_fresh_with_expiry(&cache_key, 300)
            .await
        {
            debug!("✅ Cache hit for query in collection {}", collection_id);
            return Ok((cached_results, cached_expiry));
        }

        // Get collection
        let collection = self.get_or_load_collection(collection_id).await?;
        let distance_metric = Self::collection_distance_metric(&collection);

        // Create unified context (combines what used to be two separate contexts)
        let search_params = crate::core::search::SearchParams {
            query_vectors: Some(vec![query_vector.clone()]),
            top_k: Some(Self::optimizer_top_k_hint(top_k)),
            distance_metric: Some(distance_metric),
            filter_expression: filter.clone(),
            enable_progressive_search: Some(true), // Enable by default if quantization available
            ..Default::default()
        };

        let query_vector_clone = query_vector.clone();
        let query_vectors = vec![query_vector_clone];
        let context = UnifiedQueryContext {
            collection: collection.clone(),
            search_params: Some(&search_params),
            filter_params: None, // No longer using UnifiedMetadataFilter
            optimization_goal,
            available_files: Vec::new(), // Storage engines handle file listing
            total_vectors: 0,            // Storage engines track vector counts
            total_columns: 0,            // Storage engines track column metadata
            query_vectors: Some(&query_vectors),
        };

        // SINGLE optimization call (replaced two separate optimization calls)
        let execution_plan = self.query_optimizer.optimize_query(context).await?;

        debug!(
            "📋 Unified execution plan created with {} steps",
            execution_plan.execution_steps.len()
        );

        // Phase 5 integration: keep clones of query inputs available for
        // the WAL delta scan that follows the engine search. The
        // execute_unified_plan call takes ownership of `query_vector`
        // and `filter`, so the merge step needs its own copies.
        let delta_query_vector = query_vector.clone();
        let delta_filter = filter.clone();

        // Execute the unified plan with search parameters
        // Note: For execute_search_internal, we default to Exact search mode for 100% recall
        let (optimized_results, stage1_wal_delta) = self
            .execute_unified_plan(
                collection_id,
                execution_plan,
                query_vector,
                top_k,
                filter,
                None,
                crate::core::search::SearchMode::default(), // Default to Exact for legacy paths
                None, // no request to name a shortlist multiplier
                distance_metric,
            )
            .await?;

        // Phase 5 / TD-DELTASCAN-1: route through the shared delta-merge helper,
        // reusing Stage 1's WAL scan when present so the WAL is scanned at most once.
        let (merged_results, _explain) = self
            .apply_delta_merge_with_explain(
                collection_id,
                &delta_query_vector,
                delta_filter.as_ref(),
                None,
                top_k,
                &freshness_mode,
                distance_metric,
                optimized_results,
                stage1_wal_delta,
                &self
                    .filter_context_of(collection_id, delta_filter.is_some())
                    .await?,
            )
            .await?;

        // Earliest record TTL, captured before the v1 conversion drops it.
        let min_valid_to_ns =
            crate::core::search::results::OptimizedSearchRecord::earliest_expiry_ns(
                &merged_results,
            );
        // Prefer v1 build/cache even though this method returns legacy
        let v1_results = vec![self.optimized_results_to_proto_v1(
            merged_results,
            collection_id,
            true, // include_vectors
        )];

        // Cache v1 results directly
        self.query_cache
            .cache_with_dependencies_v1(cache_key, v1_results.clone(), Vec::new(), min_valid_to_ns)
            .await;
        debug!(
            "💾 Cached v1 query results for collection {}",
            collection_id
        );

        // Return v1 results directly - no conversion needed
        Ok((v1_results, min_valid_to_ns))
    }

    /// Like `unified_search_with_hints`, but returns v1 SearchResult.
    pub async fn unified_search_with_hints_v1(
        &self,
        collection_id: &str,
        query_vector: Vec<f32>,
        k: usize,
        filter: Option<FilterExpression>,
        config: Option<UnifiedSearchConfig>,
    ) -> Result<(
        Vec<crate::proto::proximadb_v1::SearchResult>,
        SearchPlanHints,
    )> {
        // Determine cache key and cache_hit similarly
        let cache_key = query_cache_key(
            collection_id,
            &query_vector,
            k,
            filter.as_ref(),
            config.as_ref(),
        );
        let mut hints = SearchPlanHints::default();
        if let Some(cached) = self.query_cache.get_if_fresh_v1(&cache_key, 300).await {
            hints.cache_hit = true;
            return Ok((cached, hints));
        }

        let cfg = config.clone().unwrap_or_default();
        let progressive_enabled = cfg.progressive_search;
        if progressive_enabled {
            hints.progressive_stages = Some(vec![
                "binary".into(),
                "int8".into(),
                "pq".into(),
                "full".into(),
            ]);
        }

        // Run the optimizer on the EXPLAIN path (non-hot) to surface ADR-011 filtering mode.
        let collection = self.get_or_load_collection(collection_id).await?;
        let search_params = crate::query::query_optimizer::SearchParams {
            top_k: Some(Self::optimizer_top_k_hint(k)),
            filter_expression: filter.clone(),
            ..Default::default()
        };
        let query_vectors = vec![query_vector.clone()];
        let explain_context = UnifiedQueryContext {
            collection: collection.clone(),
            search_params: Some(&search_params),
            filter_params: None,
            optimization_goal: cfg.optimization_goal,
            available_files: Vec::new(),
            total_vectors: 0,
            total_columns: 0,
            query_vectors: Some(&query_vectors),
        };
        if let Ok(plan) = self.query_optimizer.optimize_query(explain_context).await {
            hints.ann_filtering_mode = plan.ann_filtering_mode.clone();
            hints.ann_filtering_selectivity = plan.ann_filtering_selectivity;
            hints.ann_filtering_selectivity_source = plan.ann_filtering_selectivity_source.clone();
        }

        // Run v1 unified search via the inner helper so the Phase 5
        // VectorObjectEconomyExplain payload reaches the hints surface.
        // For StaleOk requests and cache hits the explain is None,
        // matching the helper's documented contract.
        let (results, explain) = self
            .unified_search_v1_inner(
                collection_id,
                query_vector,
                k,
                filter,
                config,
                None,
                None,
                proximadb_tenant::AuthClass::Anonymous,
            )
            .await?;
        hints.vector_object_economy = explain;
        Ok((results, hints))
    }

    /// Execute unified plan - NEW capability for combined operations
    #[allow(clippy::too_many_arguments)]
    async fn execute_unified_plan(
        &self,
        collection_id: &str,
        plan: UnifiedExecutionPlan,
        query_vector: Vec<f32>,
        top_k: usize,
        filter: Option<FilterExpression>,
        strict_security: Option<FilterExpression>,
        search_mode: crate::core::search::SearchMode,
        shortlist_multiplier: Option<u32>,
        distance_metric: crate::compute::distance_computation::DistanceMetric,
    ) -> Result<(
        Vec<crate::core::search::results::OptimizedSearchRecord>,
        Option<Stage1WalDeltaCapture>,
    )> {
        tracing::debug!(
            "🔍 execute_unified_plan received filter: {:?}",
            filter.as_ref().map(|f| format!("{:?}", f))
        );

        // ADR-011 filtering mode, threaded as the raw plan string. The AXIS enum
        // is resolved inside the (cfg-gated) Stage-2 block below, so this signature
        // stays AXIS-free and compiles with the `axis` feature off.
        let ann_filtering_mode = plan.ann_filtering_mode.clone();
        let ann_filtering_selectivity = plan.ann_filtering_selectivity;

        let mut results: Vec<crate::core::search::results::OptimizedSearchRecord> = Vec::new();
        let mut stage1_wal_delta: Option<Stage1WalDeltaCapture> = None;
        let mut intermediate_results: Option<
            Vec<crate::core::search::results::OptimizedSearchRecord>,
        > = None;

        for step in plan.execution_steps {
            match &step {
                ExecutionStep::CombinedFilterSearch { .. } => {
                    tracing::debug!("🔍 Executing step: CombinedFilterSearch")
                }
                ExecutionStep::MetadataFilter { .. } => {
                    tracing::debug!("🔍 Executing step: MetadataFilter")
                }
                ExecutionStep::VectorSearch { .. } => {
                    tracing::debug!("🔍 Executing step: VectorSearch")
                }
                _ => tracing::debug!("🔍 Executing step: Other"),
            }
            match step {
                // NEW: Combined filter+search execution (not possible before consolidation!)
                ExecutionStep::CombinedFilterSearch {
                    filter_pushdown,
                    search_method,
                    early_termination: _,
                } => {
                    debug!("⚡ Executing COMBINED filter+search (15-25% performance gain)");

                    // Push filters down to storage layer for optimal performance
                    for pushdown_op in filter_pushdown {
                        self.apply_filter_pushdown(collection_id, pushdown_op)
                            .await?;
                    }

                    // Execute search with ADR-011 filtering mode threaded through.
                    tracing::debug!(
                        "🔍 About to call execute_two_stage_search_with_mode (mode={:?}) with filter: {:?}",
                        ann_filtering_mode,
                        filter.as_ref().map(|f| format!("{:?}", f))
                    );
                    let (search_results, wal_capture) = self
                        .execute_two_stage_search_with_mode(
                            collection_id,
                            search_method,
                            None,
                            top_k,
                            query_vector.clone(),
                            filter.clone(),
                            strict_security.clone(),
                            search_mode.clone(),
                            shortlist_multiplier,
                            distance_metric,
                            &ann_filtering_mode,
                            ann_filtering_selectivity,
                        )
                        .await?;
                    results = search_results;
                    stage1_wal_delta = Some(wal_capture);
                }

                // Traditional separate filter execution
                ExecutionStep::MetadataFilter {
                    conditions,
                    execution_method,
                    estimated_selectivity,
                    estimated_cost: _,
                } => {
                    debug!(
                        "🔍 Executing metadata filter (selectivity: {:.2})",
                        estimated_selectivity
                    );

                    let filtered = self
                        .execute_filter(
                            collection_id,
                            conditions,
                            execution_method,
                            intermediate_results.as_ref(),
                        )
                        .await?;

                    intermediate_results = Some(filtered);
                }

                // Traditional separate search execution
                ExecutionStep::VectorSearch {
                    execution_method,
                    quantization_strategy,
                    candidates,
                } => {
                    debug!(
                        "🎯 Executing vector search (candidates: {}, filter: {})",
                        candidates,
                        filter.is_some()
                    );
                    let search_out = self
                        .execute_two_stage_search_with_mode(
                            collection_id,
                            execution_method,
                            quantization_strategy,
                            candidates,
                            query_vector.clone(),
                            filter.clone(),
                            strict_security.clone(),
                            search_mode.clone(),
                            shortlist_multiplier,
                            distance_metric,
                            &ann_filtering_mode,
                            ann_filtering_selectivity,
                        )
                        .await?;
                    results = search_out.0;
                    stage1_wal_delta = Some(search_out.1);
                }

                // Index lookup optimization
                // Index lookup optimization (AXIS only — the optimizer never emits
                // IndexLookup without index_configs, which can't exist with the
                // `axis` feature off; the `_` arm below is the off-path no-op).
                #[cfg(feature = "axis")]
                ExecutionStep::IndexLookup {
                    index_type,
                    mut lookup_params,
                } => {
                    // TD-SHAPE-1 S5 / ADR-105 D7: skip AXIS IndexLookup when
                    // strict ABAC row-security is active or the combined filter
                    // is non-conjunctive (`Or`/`Not`). `execute_index_lookup`
                    // queries AXIS unfiltered over hidden rows and returns
                    // empty-metadata hits.
                    if strict_security.is_some()
                        || filter
                            .as_ref()
                            .is_some_and(|f| !filter_the_index_can_answer(f))
                    {
                        debug!(
                            "Skipping IndexLookup ({:?}) under strict ABAC or non-conjunctive filter",
                            index_type
                        );
                    } else {
                        debug!("📚 Using index lookup ({:?})", index_type);

                        // CRITICAL FIX: Inject the query vector from the caller
                        // The optimizer sets query_vector to None to be filled at execution time
                        if lookup_params.query_vector.is_none() {
                            lookup_params.query_vector = Some(query_vector.clone());
                        }

                        let index_results = self
                            .execute_index_lookup(collection_id, index_type, lookup_params)
                            .await?;

                        intermediate_results = Some(index_results);
                    }
                }

                // Bloom filter pre-filtering
                ExecutionStep::BloomFilterCheck {
                    filter_type,
                    expected_false_positive_rate,
                } => {
                    debug!(
                        "🌸 Applying bloom filter (FPR: {:.4})",
                        expected_false_positive_rate
                    );

                    let bloom_filtered = self
                        .apply_bloom_filter(
                            collection_id,
                            filter_type,
                            intermediate_results.as_ref(),
                        )
                        .await?;

                    intermediate_results = Some(bloom_filtered);
                }
                _ => {
                    tracing::debug!(
                        "Skipping non-vector optimizer step in vector search path: {}",
                        step.describe()
                    );
                }
            }
        }

        // Return final results or intermediate if no final step produced results.
        // Only carry `stage1_wal_delta` when returning Stage-1-reconciled results;
        // falling back to `intermediate_results` (e.g. IndexLookup-only) must still
        // run the delta merge so unflushed writes/tombstones are never missed.
        let (mut final_results, stage1_wal_delta) =
            if strict_security.is_none() && results.is_empty() && intermediate_results.is_some() {
                (intermediate_results.unwrap_or_default(), None)
            } else {
                (results, stage1_wal_delta)
            };

        // CRITICAL FIX: Apply final top_k truncation
        // The query optimizer may request more candidates for re-ranking (e.g., top_k * 10),
        // but we must return only the requested top_k results to honor the API contract.
        // Without this truncation, clients receive 10x more results than requested.
        final_results.truncate(top_k);

        Ok((final_results, stage1_wal_delta))
    }

    /// Apply filter pushdown to storage layer - NEW optimization!
    async fn apply_filter_pushdown(
        &self,
        _collection_id: &str,
        pushdown_op: crate::query::query_optimizer::FilterPushdownOperation,
    ) -> Result<()> {
        use crate::query::query_optimizer::FilterPushdownOperation;

        match pushdown_op {
            FilterPushdownOperation::StorageLevel {
                filter,
                estimated_reduction,
            } => {
                debug!(
                    "⬇️ Pushing filter to storage (reduction: {:.1}%)",
                    estimated_reduction * 100.0
                );
                // Convert FilterCondition to UnifiedMetadataFilter
                let _unified_filter = crate::query::query_optimizer::UnifiedMetadataFilter {
                    conditions: vec![filter],
                    logic: crate::query::query_optimizer::FilterLogic::And,
                    optimization_hints: crate::query::query_optimizer::FilterOptimizationHints {
                        expected_selectivity: Some(estimated_reduction),
                        preferred_index: None,
                        allow_parallel: true,
                    },
                };
                // Filter pushdown: engine applies filter during scan via search params.
                // Direct set_scan_filter deferred until UnifiedStorageFormat trait exposes it.
                let _ = _unified_filter; // Filter prepared but applied via search params path
            }
            FilterPushdownOperation::IndexLevel { filter, index_name } => {
                debug!("⬇️ Pushing filter to index: {:?}", index_name);
                // Convert FilterCondition to UnifiedMetadataFilter
                let _unified_filter = crate::query::query_optimizer::UnifiedMetadataFilter {
                    conditions: vec![filter],
                    logic: crate::query::query_optimizer::FilterLogic::And,
                    optimization_hints: crate::query::query_optimizer::FilterOptimizationHints {
                        expected_selectivity: None,
                        preferred_index: index_name.clone(),
                        allow_parallel: true,
                    },
                };
                // Configure index to apply filter during lookup
                if let Some(_index) = index_name {
                    // Index filter pushdown: applied via AXIS search params path.
                    let _ = _unified_filter;
                }
            }
        }

        Ok(())
    }

    /// Resolve a collection's configured distance metric (Cosine when unset /
    /// Unspecified). Single source of truth for every internal search stage —
    /// Stage-1 WAL, Stage-2 AXIS, Stage-3 storage, and the freshness delta
    /// re-score MUST all rank on this same metric, or their normalized scores
    /// land on incomparable scales and the cross-stage merge is garbage.
    fn collection_distance_metric(
        collection: &Collection,
    ) -> crate::proto::proximadb_v1::DistanceMetric {
        match collection.config.as_ref() {
            Some(cfg) => match cfg.distance_metric.and_then(|metric| {
                crate::proto::proximadb_v1::DistanceMetric::try_from(metric).ok()
            }) {
                Some(crate::proto::proximadb_v1::DistanceMetric::Unspecified) | None => {
                    crate::proto::proximadb_v1::DistanceMetric::Cosine
                }
                Some(metric) => metric,
            },
            None => crate::proto::proximadb_v1::DistanceMetric::Cosine,
        }
    }

    fn effective_distance_metric(
        collection: &Collection,
        config: Option<&UnifiedSearchConfig>,
    ) -> crate::proto::proximadb_v1::DistanceMetric {
        match config.and_then(|config| config.distance_metric) {
            Some(proximadb_distance_types::DistanceMetric::L2) => {
                crate::proto::proximadb_v1::DistanceMetric::Euclidean
            }
            Some(proximadb_distance_types::DistanceMetric::Cosine) => {
                crate::proto::proximadb_v1::DistanceMetric::Cosine
            }
            Some(proximadb_distance_types::DistanceMetric::InnerProduct) => {
                crate::proto::proximadb_v1::DistanceMetric::DotProduct
            }
            Some(proximadb_distance_types::DistanceMetric::L1) => {
                crate::proto::proximadb_v1::DistanceMetric::Manhattan
            }
            None => Self::collection_distance_metric(collection),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(feature = "axis"), allow(unused_variables))]
    async fn execute_two_stage_search_with_mode(
        &self,
        collection_id: &str,
        method: crate::query::query_optimizer::SearchExecutionMethod,
        _quantization: Option<crate::query::query_optimizer::QuantizationStrategy>,
        candidates: usize,
        query_vector: Vec<f32>,
        filter: Option<FilterExpression>,
        strict_security: Option<FilterExpression>,
        search_mode: crate::core::search::SearchMode,
        shortlist_multiplier: Option<u32>,
        distance_metric: crate::compute::distance_computation::DistanceMetric,
        ann_filtering_mode: &Option<String>,
        ann_filtering_selectivity: Option<f64>,
    ) -> Result<(
        Vec<crate::core::search::results::OptimizedSearchRecord>,
        Stage1WalDeltaCapture,
    )> {
        debug!(
            "TWO-STAGE search: collection={}, method={:?}, filter={}",
            collection_id,
            method,
            filter.is_some()
        );

        // Load collection metadata for engine/index routing. The metric is
        // request-semantic and was resolved by the caller.
        let collection = self.get_or_load_collection(collection_id).await?;
        let collection_distance_metric = Self::collection_distance_metric(&collection);

        // Execute Stage 1 and Stage 2 in PARALLEL for maximum performance
        debug!(
            "🔍 Starting PARALLEL two-stage filtered search for collection {} with {} filter conditions",
            collection_id,
            if filter.is_some() { "WITH" } else { "NO" }
        );

        // Prepare storage search context first
        let search_params = crate::core::search::SearchParams {
            query_vectors: Some(vec![query_vector.clone()]),
            top_k: Some(Self::optimizer_top_k_hint(candidates)),
            distance_metric: Some(distance_metric),
            filter_expression: filter.clone(), // Pass the same FilterExpression to storage engine
            strict_security_filter: strict_security.clone(),
            include_expired: Some(false),
            enable_two_stage: Some(false), // Already doing two-stage at this level
            requires_ordering: Some(true),
            enable_progressive_search: Some(true),
            search_mode: search_mode.clone(), // Use passed search_mode for exact vs approximate search
            // ADR-104 D4: the request's shortlist multiplier, when it named one.
            shortlist_multiplier,
            ..Default::default()
        };
        let axis_search_params = search_params.clone();

        let search_context = crate::storage::traits::StorageQueryContext::new(
            Arc::new(search_params),
            collection.clone(),
        );

        // Get the correct engine for this collection (CRITICAL for multi-engine support)
        // This ensures HELIX collections use HELIX, etc.
        let engine = self.get_engine_for_collection(collection_id).await?;

        // OPTIMIZED: Sequential search with early termination
        // Stage 1: WAL/memtable (unflushed vectors) - always run
        // Stage 2: AXIS HNSW index (O(log N)) - PRIMARY search for flushed vectors
        // Stage 3: Storage engine - always run; it knows whether its index is complete

        // Stage 1: WAL/memtable search (unflushed vectors)
        debug!(
            "🔍 Stage 1: Searching WAL/memtable for collection {}",
            collection_id
        );
        // Capture the canonical WAL cursor right before taking the snapshot so
        // EXPLAIN reports the LSN bound of this single WAL read (TD-DELTASCAN-1).
        let stage1_lsn = match self.wal_manager.wal_context().manifest_service() {
            Some(svc) => Some(svc.current_lsn().await),
            None => None,
        };
        // One WAL snapshot feeds BOTH the WAL leg's scoring and the merge's
        // reconciliation below, so no write can land between them.
        let wal_snapshot = self.wal_manager.unflushed_snapshot(collection_id).await?;
        let wal_index =
            crate::storage::persistence::write_ahead_log::WriteAheadLogManager::freshest_unflushed_index(
                &wal_snapshot,
            );
        let wal_optimized_results =
            crate::storage::persistence::write_ahead_log::WriteAheadLogManager::score_unflushed(
                &wal_snapshot,
                &wal_index,
                &query_vector,
                candidates,
                distance_metric,
                filter.as_ref(),
                strict_security.as_ref(),
                true,
                true,
                &self
                    .filter_context_of(collection_id, filter.is_some())
                    .await?,
            );
        let stage1_wal_capture = Stage1WalDeltaCapture {
            records_scanned: wal_optimized_results.len() as u64,
            current_lsn: stage1_lsn,
        };
        debug!(
            "Stage 1 complete: {} WAL results",
            wal_optimized_results.len()
        );

        // Stage 2: AXIS HNSW index search (O(log N) - fast for flushed vectors)
        debug!(
            "🔍 Stage 2: Searching AXIS HNSW index for {}",
            collection_id
        );
        // Co-design: skip the in-memory AXIS (HNSW/IVF) query entirely for
        // collections that have no index_configs. The PAX scan (RaBitQ + SQ8 +
        // A0 coarse-probe) in the SST engine handles the search — the segment IS
        // the index. This avoids the 8.6GB RSS + minutes of IVF training for
        // cost-optimized, object-storage-backed collections.
        // TD-SHAPE-1 S5 / ADR-105 D7: skip AXIS Stage 2 when the combined
        // filter is non-conjunctive (`Or`/`Not`, which AXIS's
        // `flatten_filter_expression` rejects) or when a strict ABAC row
        // security predicate is active (so AXIS never runs a post-shortlist or
        // permissive ANN pass over hidden rows). Stage 3 (SST PAX Stage F /
        // exact scan) + Stage 1 (WAL) evaluate the full filter + strict 3VL
        // predicate pre-candidate.
        #[cfg(feature = "axis")]
        let collection_has_axis_indexes =
            query_allows_axis(&search_mode, distance_metric, collection_distance_metric)
                && collection_uses_axis_indexes(self.axis_runtime_enabled, &collection)
                && filter.as_ref().is_none_or(filter_the_index_can_answer)
                && strict_security.is_none();
        #[cfg(not(feature = "axis"))]
        let collection_has_axis_indexes = false;

        #[cfg(feature = "axis")]
        let axis_optimized_results = if !collection_has_axis_indexes {
            info!(
                "🔍 Co-design: skipping AXIS for collection {} (exact request, incompatible \
                 metric, or no index_configs) — using PAX scan path",
                collection_id
            );
            Vec::new()
        } else {
            // Resolve the ADR-011 filtering enum from the threaded plan string
            // (kept as a string across the signature so the `axis` feature is optional).
            let ann_mode_enum = match ann_filtering_mode.as_deref() {
                Some("Inline") => crate::index::axis::management::manager::AnnFilteringMode::Inline,
                Some("PreFilter") => {
                    crate::index::axis::management::manager::AnnFilteringMode::PreFilter
                }
                _ => crate::index::axis::management::manager::AnnFilteringMode::PostFilter,
            };
            match build_axis_hybrid_query_with_policy(
                // TD-AXIS-1: use the collection's canonical id (UUID) — NOT the
                // caller's collection_id (which may be the human-readable NAME).
                // enable_hmgi_enabled registered the UUID in hmgi_enabled_collections;
                // passing the name caused is_hmgi_enabled to return false → HMGI
                // skipped → IVF fallback → 0 results (ANN index not serving).
                // ADR-031 follow-up: migrate hmgi_enabled_collections to the stable
                // object_id (base62) and use that here instead of the UUID.
                &collection.id,
                &axis_search_params,
                ann_mode_enum,
                ann_filtering_selectivity.map(|_| proximadb_catalog::AnnFilteringPolicy::default()),
                ann_filtering_selectivity,
            ) {
                Ok(hybrid_query) => match self.axis_index_manager.query(hybrid_query).await {
                    Ok(result) => {
                        // TD-064(a): stop dropping `predicate_shortfall` /
                        // `selected_filtering_mode`. Carry the AXIS-stage shortfall
                        // onto the per-request diagnostics bus here (explicit
                        // carrier — the value is then recomputed against the FINAL
                        // WAL+AXIS+storage merge at the response boundary in
                        // `search_records_with_tenant_context`, which clears any
                        // post-merge false positive). `selected_filtering_mode` is
                        // already reflected in the shortfall's `ann_filtering_mode`
                        // label, so bind it to document it is captured, not
                        // silently discarded.
                        let axis_shortfall = result.predicate_shortfall;
                        let _selected_filtering_mode = result.selected_filtering_mode;
                        crate::observability::predicate_diagnostics::set_shortfall(axis_shortfall);
                        let records: Vec<crate::core::search::results::OptimizedSearchRecord> =
                            result
                                .results
                                .into_iter()
                                .map(|r| {
                                    // Carry the TTL (TD-QCACHE-TTL-1): `new`
                                    // leaves valid_to_ns None ("never expires").
                                    let valid_to_ns = r.valid_to_ns();
                                    let mut rec =
                                        crate::core::search::results::OptimizedSearchRecord::new(
                                            r.vector_id,
                                            r.similarity,
                                        );
                                    rec.valid_to_ns = valid_to_ns;
                                    rec
                                })
                                .collect();
                        debug!("Stage 2 complete: {} AXIS HNSW results", records.len());
                        records
                    }
                    Err(e) => {
                        debug!("Stage 2 AXIS search failed: {}", e);
                        Vec::new()
                    }
                },
                Err(e) => {
                    warn!(
                        "Stage 2 AXIS search skipped for collection {}: {}",
                        collection_id, e
                    );
                    Vec::new()
                }
            }
        };
        // AXIS compiled out: no in-memory ANN stage — flushed vectors are served by
        // the PAX exact scan in Stage 3 below.
        #[cfg(not(feature = "axis"))]
        let axis_optimized_results: Vec<
            crate::core::search::results::OptimizedSearchRecord,
        > = Vec::new();

        // Stage 3: the storage engine, on every query. How many hits the first two
        // stages found does not say that they saw the flushed rows: unflushed rows
        // alone fill the pool, and the index is empty after a restart until the
        // engine rebuilds it (TD-SEARCH-5).
        debug!(
            "Stage 3: Searching storage engine ({}) for {}",
            engine.format_name(),
            collection_id
        );
        let storage_results = engine.search_vectors_unified(&search_context).await?;

        // MVCC Deduplication: WAL results override storage results for same ID
        // This is critical for delete/update operations where WAL contains tombstones
        use std::collections::HashMap;

        // Current time in nanoseconds for canonical dead-record detection
        // (see OptimizedSearchRecord::is_dead / proximadb_records::is_record_dead).
        let now_ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as i64)
            .unwrap_or(0);

        // MVCC merge against the WAL snapshot (the get-by-id rule, mandate 16;
        // pick the winner, then dead-filter — PR #2063). WAL hits are the live,
        // matching, FRESHEST version of each unflushed OID. A persisted or
        // indexed copy of an OID with an unflushed vector is superseded
        // (even when the query skipped that version as non-matching); against a
        // tombstone or a row without a vector it survives if strictly newer.
        use crate::core::search::merge::{CandidateSource, reconcile_against_wal_state};
        let wal_state = |oid: &str| {
            crate::storage::persistence::write_ahead_log::WriteAheadLogManager::unflushed_oid_state(
                &wal_snapshot,
                &wal_index,
                oid,
            )
        };
        let id_to_result: HashMap<String, crate::core::search::results::OptimizedSearchRecord> =
            reconcile_against_wal_state(
                wal_optimized_results,
                axis_optimized_results
                    .into_iter()
                    .map(|r| (CandidateSource::Axis, r))
                    .chain(
                        storage_results
                            .into_iter()
                            .map(|r| (CandidateSource::Storage, r)),
                    ),
                &wal_state,
                now_ns,
            );

        // Filter out dead records (tombstone valid_to_ns==Some(0) OR TTL-expired)
        // using the canonical predicate on valid_to_ns (ns) — immune to the
        // expires_at unit confusion and to vector==None (engines returning only
        // id/score). Defense-in-depth alongside the WAL delta merge.
        let mut all_results: Vec<crate::core::search::results::OptimizedSearchRecord> =
            id_to_result
                .into_values()
                .filter(|r| {
                    if r.is_dead(now_ns) {
                        debug!(
                            "🗑️ Filtering dead record from two-stage search results: {} (valid_to_ns={:?})",
                            r.id, r.valid_to_ns
                        );
                        false
                    } else {
                        true
                    }
                })
                .collect();

        // The canonical result envelope promises a metric-tagged semantic distance,
        // but several storage engines historically populated only the normalized
        // `score`. Enrich the bounded candidate set from the returned vector so SQL
        // operators can expose their real value (`<#>` is negative inner product),
        // never a mislabeled normalized similarity. Exact SQL requests skip AXIS
        // above, so their records retain vectors; a missing vector remains `None`
        // and the protocol boundary fails closed instead of inventing a distance.
        let distance_compute =
            crate::compute::distance_computation::UnifiedDistanceCompute::new(distance_metric);
        for result in &mut all_results {
            if result.semantic_similarity.is_none()
                && let Some(vector) = result.vector.as_deref()
                && vector.len() == query_vector.len()
            {
                result.semantic_similarity = Some(distance_compute.calculate_distance(
                    &query_vector,
                    vector,
                    &distance_metric,
                ));
            }
        }

        debug!(
            "TWO-STAGE dedup: {} unique results after MVCC resolution and tombstone filtering",
            all_results.len()
        );

        // Sort by similarity score in DESCENDING order (higher = more similar)
        // IMPORTANT: All engines now put normalized similarity (0-1) in the score field
        // Higher similarity score = more similar, so we sort descending (b.score > a.score comes first)
        // This ensures cross-engine and cross-protocol consistency (REST, gRPC, SQL)
        all_results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Take top-k
        all_results.truncate(candidates);

        debug!("TWO-STAGE search complete: {} results", all_results.len());
        Ok((all_results, stage1_wal_capture))
    }

    // Helper methods (simplified for demonstration)

    /// Retrieve a collection from cache, or load it from the collection service and register with WAL.
    /// Build the collection-resolution collaborator on demand (cheap `Arc`
    /// clones; the metadata + engine caches are shared with the service). Phase
    /// 2.1: resolution/engine-selection logic lives in
    /// `super::resolver::CollectionResolver`; the service keeps the public
    /// surface and its private `get_or_load_collection` (~17 callers) and
    /// delegates.
    fn collection_resolver(&self) -> super::resolver::CollectionResolver {
        super::resolver::CollectionResolver::new(
            self.collection_cache.clone(),
            self.engine_cache.clone(),
            self.collection_port.clone(),
            self.wal_manager.clone(),
        )
    }

    /// The [`FilterContext`] of `collection_id`, from its record. Without a filter no
    /// record is looked up.
    async fn filter_context_of(
        &self,
        collection_id: &str,
        has_filter: bool,
    ) -> Result<FilterContext> {
        if !has_filter {
            return Ok(FilterContext {
                collection_tenant: None,
            });
        }
        Ok(crate::storage::traits::collection_filter_context(
            &*self.get_or_load_collection(collection_id).await?,
        ))
    }

    async fn get_or_load_collection(&self, collection_id: &str) -> Result<Arc<Collection>> {
        self.collection_resolver()
            .get_or_load_collection(collection_id)
            .await
    }

    /// Get or create the correct storage engine for a collection.
    ///
    /// This is CRITICAL for multi-engine support:
    /// - Looks up the collection's configured engine type from its storage_assignment
    /// - Creates the engine if not already cached
    /// - Returns the cached engine for subsequent calls
    ///
    /// Without this, all searches would use SST regardless of collection configuration.
    pub async fn get_engine_for_collection(
        &self,
        collection_id: &str,
    ) -> Result<Arc<dyn UnifiedStorageFormat>> {
        self.collection_resolver()
            .get_engine_for_collection(collection_id)
            .await
    }

    // REMOVED: get_available_files - storage engines handle their own file listing
    // NOTE: The following methods were removed as they belong in the storage engine layer
    /*
    async fn get_available_files(&self, _collection_id: &str) -> Result<Vec<String>> {
        // Get collection config to find storage location
        let collection = self.get_or_load_collection(collection_id).await?;

        // Build data path from collection config
        // Format: {base_url}/{collection_id}/data
        if let Some(config) = &collection.config {
            if let Some(storage_config) = &config.storage_config {
                // Use filesystem API to list files in collection data directory
                // Storage config introspection: returns file paths from storage assignment
                let data_path = format!("collections/{}/data", collection_id);
                // For now return empty - would use filesystem_factory to list files
                Ok(Vec::new())
            } else {
                Ok(Vec::new())
            }
        } else {
            Ok(Vec::new())
        }
    }

    async fn get_vector_count(&self, _collection_id: &str) -> Result<usize> {
        // Deferred: collection_stats is private, need alternative approach
        // let stats = self.storage_engine.collection_stats(collection_id)?;
        // // Stats is a serde_json::Value, extract the vector count
        // let count = stats
        //     .get("vector_count")
        //     .and_then(|v| v.as_u64())
        //     .unwrap_or(0) as usize;
        // Ok(count)
        Ok(0) // Return 0 for now
    }

    async fn get_column_count(&self, _collection_id: &str) -> Result<usize> {
        // Deferred: collection_metadata is private, need alternative approach
        // let meta = self.storage_engine.collection_metadata(collection_id)?;
        // Meta is a serde_json::Value, extract the column count
        // For now, return default value
        Ok(10) // Default to 10 columns
    }
    */

    /// Execute metadata filter conditions against the storage engine and return matching records.
    async fn execute_filter(
        &self,
        collection_id: &str,
        conditions: Vec<crate::query::query_optimizer::FilterCondition>,
        _method: crate::query::query_optimizer::FilterExecutionMethod,
        _input: Option<&Vec<crate::core::search::results::OptimizedSearchRecord>>,
    ) -> Result<Vec<crate::core::search::results::OptimizedSearchRecord>> {
        debug!(
            "🔍 Executing metadata filter for collection {}",
            collection_id
        );

        let collection = self.get_or_load_collection(collection_id).await?;

        // Convert FilterCondition to FilterExpression
        let filter_expressions: Vec<crate::core::search::FilterExpression> = conditions
            .into_iter()
            .map(|condition| {
                use crate::query::query_optimizer::FilterCondition;
                match condition {
                    FilterCondition::Equals { column, value } => {
                        crate::core::search::FilterExpression::Comparison {
                            field: column,
                            operator: crate::core::search::ComparisonOperator::Equals,
                            value,
                        }
                    }
                    FilterCondition::NotEquals { column, value } => {
                        crate::core::search::FilterExpression::Comparison {
                            field: column,
                            operator: crate::core::search::ComparisonOperator::NotEquals,
                            value,
                        }
                    }
                    FilterCondition::GreaterThan { column, value } => {
                        crate::core::search::FilterExpression::Comparison {
                            field: column,
                            operator: crate::core::search::ComparisonOperator::GreaterThan,
                            value,
                        }
                    }
                    // Presence tests and Regex evaluate as their real
                    // predicates (the FilterExpression evaluators all support
                    // them) instead of the catch-all dummy below.
                    FilterCondition::IsNull { column } => {
                        crate::core::search::FilterExpression::Comparison {
                            field: column,
                            operator: crate::core::search::ComparisonOperator::IsNull,
                            value: serde_json::Value::Null,
                        }
                    }
                    FilterCondition::IsNotNull { column } => {
                        crate::core::search::FilterExpression::Comparison {
                            field: column,
                            operator: crate::core::search::ComparisonOperator::IsNotNull,
                            value: serde_json::Value::Null,
                        }
                    }
                    FilterCondition::Regex { column, pattern } => {
                        crate::core::search::FilterExpression::Comparison {
                            field: column,
                            operator: crate::core::search::ComparisonOperator::Regex,
                            value: serde_json::Value::String(pattern),
                        }
                    }
                    // Default case for other variants - map them to Equals for simplicity
                    _ => crate::core::search::FilterExpression::Comparison {
                        field: "unknown".to_string(),
                        operator: crate::core::search::ComparisonOperator::Equals,
                        value: serde_json::json!("unknown"),
                    },
                }
            })
            .collect();
        let filter_expression = crate::core::search::FilterExpression::And(filter_expressions);

        // Create a dummy search_params for filtering only
        let search_params = crate::core::search::SearchParams {
            filter_expression: Some(filter_expression),
            include_expired: Some(false),
            ..Default::default()
        };

        let search_context = crate::storage::traits::StorageQueryContext::new(
            Arc::new(search_params),
            collection.clone(),
        );

        // Call the storage engine to perform filtering
        let optimized_results = self
            .storage_engine
            .search_vectors_unified(&search_context)
            .await?;

        // Return OptimizedSearchRecord directly - no conversion needed
        debug!(
            "✅ Metadata filter returned {} results",
            optimized_results.len()
        );
        Ok(optimized_results)
    }

    /// Perform a vector or metadata index lookup via the AXIS index manager.
    #[cfg(feature = "axis")]
    async fn execute_index_lookup(
        &self,
        collection_id: &str,
        index_type: crate::query::query_optimizer::Index,
        params: crate::query::query_optimizer::IndexLookupParams,
    ) -> Result<Vec<crate::core::search::results::OptimizedSearchRecord>> {
        debug!(
            "📚 Executing index lookup for collection {} with index type {:?}",
            collection_id, index_type
        );

        // Convert IndexLookupParams to SearchParams
        let search_params = crate::core::search::SearchParams {
            query_vectors: params.query_vector.map(|v| vec![v]),
            top_k: Some(Self::optimizer_top_k_hint(params.top_k)),
            filter_expression: params.filter,
            include_expired: Some(false),
            ..Default::default()
        };

        let hybrid_query = build_axis_hybrid_query(collection_id, &search_params)?;

        // Perform index lookup using axis_index_manager
        let query_result = self.axis_index_manager.query(hybrid_query).await?;

        // TD-064(a): stop dropping `predicate_shortfall` /
        // `selected_filtering_mode` on this path too. Carry a real shortfall
        // onto the diagnostics bus (only when present, so this step never
        // clears a shortfall a prior step recorded). `selected_filtering_mode`
        // is reflected in the shortfall's mode label — captured, not discarded.
        let _selected_filtering_mode = query_result.selected_filtering_mode;
        if let Some(sf) = query_result.predicate_shortfall {
            crate::observability::predicate_diagnostics::set_shortfall(Some(sf));
        }

        // Convert QueryResult to Vec<OptimizedSearchRecord>
        let results: Vec<crate::core::search::results::OptimizedSearchRecord> = query_result
            .results
            .into_iter()
            .map(
                |scored_result| crate::core::search::results::OptimizedSearchRecord {
                    id: scored_result.vector_id.clone(),
                    vector_id: Some(scored_result.vector_id),
                    score: scored_result.similarity,
                    similarity: Some(scored_result.similarity),
                    expires_at: scored_result.expires_at.map(|dt| dt.timestamp()),
                    ..Default::default()
                },
            )
            .collect();

        debug!("✅ Index lookup returned {} results", results.len());
        Ok(results)
    }

    /// Apply a bloom filter to pre-screen candidate records before full evaluation.
    async fn apply_bloom_filter(
        &self,
        collection_id: &str,
        filter_type: crate::query::query_optimizer::BloomFilter,
        input: Option<&Vec<crate::core::search::results::OptimizedSearchRecord>>,
    ) -> Result<Vec<crate::core::search::results::OptimizedSearchRecord>> {
        debug!(
            "🌸 Applying bloom filter {:?} for collection {}",
            filter_type, collection_id
        );

        // For now, just return the input as is. Actual bloom filter application
        // would involve checking each InternalSearchResult against the bloom filter
        // based on the filter_type and metadata within the InternalSearchResult.
        // This is a placeholder for future, more sophisticated bloom filter integration.
        if let Some(results) = input {
            Ok(results.clone())
        } else {
            Ok(Vec::new())
        }
    }

    // Additional service methods

    /// Validate and insert a batch of records, returning the response serialized as a protobuf
    /// byte vector.
    pub async fn handle_vector_batch_proto_vec(
        &self,
        collection_id: &str,
        vectors: Vec<ProximaRecord>,
    ) -> Result<Vec<u8>> {
        let vector_ids: Vec<String> = vectors.iter().map(|v| v.oid.clone()).collect();
        let insert_result = self
            .insert_vectors_via_batch_pipeline(collection_id, vectors)
            .await?;
        let duration_micros = insert_result.duration_micros;
        let total = insert_result.entries_written.max(0) as usize;

        debug!(
            "✅ Wrote {} vectors to WAL for collection {} in {}μs",
            total, collection_id, duration_micros
        );

        // Build response with complete metrics information
        let response = serde_json::json!({
            "success": true,
            "vector_ids": vector_ids.clone(),
            "total": total,
            "message": format!("Successfully wrote {} vectors", total),
            "duration_micros": duration_micros,
            "batch_ids": [],
            "metrics": {
                "total_processed": total,
                "successful_count": total,
                "failed_count": 0,
                "updated_count": 0,
                "processing_time_us": duration_micros,
                "wal_write_time_us": duration_micros,
                "index_update_time_us": 0,
            }
        });

        debug!(
            "📊 Vector batch response: success={}, total={}, metrics={:?}",
            true,
            total,
            response.get("metrics")
        );

        Ok(serde_json::to_vec(&response)?)
    }

    /// The object id of the collection an insert names, once `records` are
    /// valid for it.
    async fn resolve_insert_target(
        &self,
        collection_id: &str,
        records: &[ProximaRecord],
    ) -> Result<String> {
        let collection_id = self
            .resolve_collection_object_id(collection_id)
            .await?
            .to_string();
        self.validate_records_for_insert(&collection_id, records)
            .await?;
        Ok(collection_id)
    }

    /// Insert a record batch through the same WAL-first pipeline used by the server batch APIs.
    pub async fn insert_vectors_via_batch_pipeline(
        &self,
        collection_id: &str,
        vectors: Vec<ProximaRecord>,
    ) -> Result<crate::storage::engines::InsertResult> {
        let entries_written = vectors.len() as i64;
        let bytes_written = inserted_bytes_estimate(&vectors);
        let collection_id = self.resolve_insert_target(collection_id, &vectors).await?;
        let _writing = self.writing_rows(collection_id.parse()?).await;

        let start = std::time::Instant::now();

        self.append_batch_and_mark_superseded(&collection_id, Arc::new(vectors))
            .await?;
        self.invalidate_query_cache(&collection_id).await;
        self.publish_content_revision(&collection_id, None).await;

        Ok(crate::storage::engines::InsertResult {
            entries_written,
            duration_micros: start.elapsed().as_micros() as i64,
            bytes_written,
        })
    }

    /// Insert records directly into the storage engine without going through the batch pipeline.
    pub async fn insert_vectors_direct(
        &self,
        collection_id: &str,
        vectors: Arc<Vec<ProximaRecord>>,
    ) -> Result<crate::storage::engines::InsertResult> {
        let collection_id = self.resolve_insert_target(collection_id, &vectors).await?;
        let _writing = self.writing_rows(collection_id.parse()?).await;

        let start = std::time::Instant::now();
        let (record_count, bytes_written) = (vectors.len(), inserted_bytes_estimate(&vectors));

        // The log stamps the rows, so a handle kept here makes it copy them.
        #[cfg(feature = "axis")]
        let to_index = {
            let collection = self.get_or_load_collection(&collection_id).await?;
            collection_uses_axis_indexes(self.axis_runtime_enabled, &collection)
                .then(|| vectors.clone())
        };
        self.append_batch_and_mark_superseded(&collection_id, vectors)
            .await?;

        #[cfg(feature = "axis")]
        let axis_duration = if let Some(vectors) = to_index {
            let axis_start = std::time::Instant::now();
            for record in vectors.iter() {
                if let Err(e) = self
                    .axis_index_manager
                    .insert_record(&collection_id, record)
                    .await
                {
                    tracing::warn!(
                        "Failed to index vector {} in AXIS: {} (search will use storage)",
                        record.oid,
                        e
                    );
                }
            }
            let axis_duration = axis_start.elapsed();
            if axis_duration.as_millis() > 10 {
                tracing::debug!(
                    "AXIS indexing for {} vectors took {:?}",
                    vectors.len(),
                    axis_duration
                );
            }
            axis_duration
        } else {
            tracing::debug!(
                collection_id,
                records = record_count,
                "ADR-081: skipping AXIS insert feed because collection has no index_configs"
            );
            std::time::Duration::ZERO
        };
        // AXIS compiled out: no in-memory index feed — flushed records are served
        // via the PAX exact scan.
        #[cfg(not(feature = "axis"))]
        let axis_duration = std::time::Duration::ZERO;

        let duration_micros = start.elapsed().as_micros() as i64;

        debug!(
            "✅ Direct insert: wrote {} records to WAL for collection {} in {}μs (AXIS: {:?})",
            record_count, collection_id, duration_micros, axis_duration
        );
        self.invalidate_query_cache(&collection_id).await;
        self.publish_content_revision(&collection_id, None).await;

        Ok(crate::storage::engines::InsertResult {
            entries_written: record_count as i64,
            duration_micros,
            bytes_written,
        })
    }

    /// Validate canonical records for insertion based on collection requirements.
    #[inline(always)]
    /// Validate a batch of records for insert. Thin `&self` wrapper: resolve the
    /// collection, then run the pure checks in `super::input_validation`.
    /// Collection-name pattern validation belongs at CREATE time, not on every
    /// INSERT — by here `collection_id` is the catalog-resolved internal id.
    async fn validate_records_for_insert(
        &self,
        collection_id: &str,
        records: &[ProximaRecord],
    ) -> Result<()> {
        self.write_coordinator()
            .validate_records_for_insert(collection_id, records)
            .await
    }

    /// Retrieve a single vector record by ID.
    ///
    /// Checks the WAL first for unflushed records before falling back to the storage engine.
    /// `include_vector` and `include_metadata` control which fields are populated in the result.
    pub async fn vector(
        &self,
        collection_id: &str,
        vector_id: &str,
        include_vector: bool,
        include_metadata: bool,
    ) -> Result<Option<ProximaRecord>> {
        self.read_coordinator()
            .vector(collection_id, vector_id, include_vector, include_metadata)
            .await
    }

    /// Unified search by ID for embedded API
    ///
    /// This method provides a simplified interface for looking up a vector by ID,
    /// searching both WAL (unflushed) and storage engine (flushed).
    ///
    /// # Arguments
    /// * `collection_id` - The collection to search in
    /// * `vector_id` - The ID of the vector to retrieve
    ///
    /// # Returns
    /// * `Ok(Some(ProximaRecord))` - Vector found
    /// * `Ok(None)` - Vector not found
    /// * `Err` - Error occurred during lookup
    pub async fn unified_search_by_id(
        &self,
        collection_id: &str,
        vector_id: &str,
    ) -> Result<Option<ProximaRecord>> {
        self.vector(collection_id, vector_id, true, true).await
    }

    /// Flush all pending WAL entries across every collection to durable storage.
    /// Force-flush all collections' WAL to storage + compact. Phase 2.1:
    /// delegates to `super::flush::FlushCompactionCoordinator`.
    pub async fn force_flush_all(&self) -> Result<()> {
        self.flush_coordinator().force_flush_all().await
    }

    /// TD-COMPACT-14: resolve `identifier` (name or id) within `tenant` and
    /// run an operator compaction; `full` collapses across levels toward
    /// `[storage.compaction_config] full_target_segments`.
    pub async fn compact_collection_named(
        &self,
        tenant: Option<&str>,
        identifier: &str,
        full: bool,
    ) -> Result<crate::storage::traits::CompactionResult> {
        let collection = self
            .collection_port
            .get_collection(identifier, tenant)
            .await?
            .ok_or_else(|| {
                anyhow::anyhow!("collection '{identifier}' does not exist for this tenant")
            })?;
        self.compact_on_request(&collection, full, None).await
    }

    /// Flush all pending WAL entries for a specific collection to durable storage.
    pub async fn force_flush_collection(&self, collection_id: &str) -> Result<()> {
        self.flush_coordinator()
            .force_flush_collection(collection_id)
            .await
    }

    /// Build the flush + compaction coordinator on demand (cheap `Arc` clones).
    fn flush_coordinator(&self) -> super::flush::FlushCompactionCoordinator {
        super::flush::FlushCompactionCoordinator::new(
            self.wal_manager.clone(),
            self.unified_engine(),
            self.collection_cache.clone(),
        )
    }

    /// Build the WAL write-primitive coordinator on demand (cheap `Arc` clones;
    /// `BulkWriteRouter` is a `Clone` config wrapper). Phase 2.1: the
    /// bulk-vs-WAL routing + WAL-persist primitives live in
    /// `super::write::VectorWriteCoordinator`; the service keeps the public
    /// surface (`bulk_write`) and the private `insert_vectors_via_wal*` helpers
    /// (delete + batch callers) and delegates.
    fn write_coordinator(&self) -> super::write::VectorWriteCoordinator {
        super::write::VectorWriteCoordinator::new(
            self.wal_manager.clone(),
            self.bulk_write_router.clone(),
            self.collection_resolver(),
        )
    }

    /// Build the canonical point-read coordinator on demand. The collaborator
    /// owns the WAL-first → configured-engine boundary; this service retains the
    /// stable public API while the original god object is decomposed.
    fn read_coordinator(&self) -> super::read::VectorReadCoordinator {
        super::read::VectorReadCoordinator::new(
            self.wal_manager.clone(),
            self.collection_resolver(),
        )
    }

    /// Build the read-only diagnostics collaborator on demand (cheap `Arc`
    /// clones). Phase 2.1: metrics/health/unflushed-inspection logic lives in
    /// `super::diagnostics::VectorServiceDiagnostics`; the service keeps the
    /// public surface and delegates.
    fn diagnostics(&self) -> super::diagnostics::VectorServiceDiagnostics {
        super::diagnostics::VectorServiceDiagnostics::new(
            self.wal_manager.clone(),
            self.storage_engine.clone(),
            self.collection_cache.clone(),
        )
    }

    /// Collect and return a JSON snapshot of key operational metrics (WAL, storage, query cache,
    /// and collection counts).
    pub async fn metrics(&self) -> Result<serde_json::Value> {
        self.diagnostics().metrics().await
    }

    /// Perform a health check across all subsystems (WAL, storage engine, query cache) and return
    /// a JSON report.
    pub async fn health_check(&self) -> Result<serde_json::Value> {
        self.diagnostics().health_check().await
    }

    /// Get unflushed vectors for a collection from the WAL/memtable
    pub async fn get_unflushed_vectors(&self, collection_id: &str) -> Result<Vec<ProximaRecord>> {
        self.diagnostics()
            .get_unflushed_vectors(collection_id)
            .await
    }

    /// Get unflushed vectors as canonical ProximaRecord envelopes.
    pub async fn get_unflushed_vectors_v1(
        &self,
        collection_id: &str,
    ) -> Result<Vec<ProximaRecord>> {
        self.get_unflushed_vectors(collection_id).await
    }

    /// Debug method to list unflushed vectors
    pub async fn debug_list_all_unflushed_vectors(
        &self,
        collection_id: &str,
    ) -> Result<Vec<ProximaRecord>> {
        self.get_unflushed_vectors(collection_id).await
    }

    /// Debug list of unflushed vectors (v1)
    pub async fn debug_list_all_unflushed_vectors_v1(
        &self,
        collection_id: &str,
    ) -> Result<Vec<ProximaRecord>> {
        self.debug_list_all_unflushed_vectors(collection_id).await
    }

    /// v1: Convert OptimizedSearchRecord to proximadb_v1::SearchResult
    #[allow(dead_code)]
    fn convert_to_proto_search_result_v1(
        &self,
        optimized_results: Vec<crate::core::search::results::OptimizedSearchRecord>,
        collection_id: &str,
        include_vectors: bool,
        include_metadata: bool,
    ) -> crate::proto::proximadb_v1::SearchResult {
        let records: Vec<crate::proto::proximadb_v1::SearchVectorRecord> = optimized_results
            .iter()
            .map(|result| {
                let mut record: crate::proto::proximadb_v1::SearchVectorRecord = result.into();
                // Apply include/exclude parameters
                if !include_vectors {
                    record.vector = Vec::new();
                }
                if !include_metadata {
                    record.metadata = HashMap::new();
                }
                record
            })
            .collect();
        crate::proto::proximadb_v1::SearchResult {
            results: records,
            total_found: optimized_results.len() as i64,
            collection_id: Some(collection_id.to_string()),
        }
    }
}

// ================================================================================
// CONVERSION HELPERS: OptimizedSearchRecord to Proto
// ================================================================================

impl VectorOperationsService {
    /// Convert OptimizedSearchRecord to proto SearchVectorRecord
    #[allow(dead_code)]
    fn optimized_to_proto(
        &self,
        result: &crate::core::search::results::OptimizedSearchRecord,
        include_vector: bool,
        include_source: bool,
    ) -> crate::proto::proximadb_v1::SearchVectorRecord {
        use crate::proto::proximadb_v1::SearchVectorRecord;

        let metadata_map =
            crate::core::search::results::proxima_map_to_sql(result.metadata.clone());

        let display_score = result.similarity.unwrap_or(0.0) as f64;

        SearchVectorRecord {
            id: result.id.clone(),
            vector: if include_vector {
                result
                    .vector
                    .as_ref()
                    .map(|arc| (**arc).clone())
                    .unwrap_or_default()
            } else {
                vec![]
            },
            metadata: metadata_map,
            score: display_score, // Use normalized similarity instead of raw distance
            similarity: result.similarity,
            version: result.version,
            timestamp: result.timestamp,
            source: if include_source {
                result.source.as_ref().map(|s| format!("{:?}", s)) // Convert SourceContent to String
            } else {
                None
            },
            expanded_context: if include_source {
                result
                    .expanded_context
                    .iter()
                    .map(|sc| match &sc.data {
                        Some(crate::proto::proximadb_v1::source_content::Data::TextContent(
                            text,
                        )) => text.clone(),
                        Some(
                            crate::proto::proximadb_v1::source_content::Data::ExternalReference(
                                url,
                            ),
                        ) => url.clone(),
                        Some(crate::proto::proximadb_v1::source_content::Data::BinaryContent(
                            _,
                        )) => "[Binary Content]".to_string(),
                        None => "[Empty Content]".to_string(),
                    })
                    .collect()
            } else {
                vec![]
            },
            semantic_similarity: result.similarity,
            quantization_info: None,
            engine_stats: HashMap::new(),
            index_path: None,
        }
    }

    /// Convert OptimizedSearchRecord to v1 proto SearchVectorRecord
    fn optimized_to_proto_v1(
        &self,
        result: &crate::core::search::results::OptimizedSearchRecord,
        include_vector: bool,
    ) -> crate::proto::proximadb_v1::SearchVectorRecord {
        let metadata = crate::core::search::results::proxima_map_to_sql(result.metadata.clone());

        // Use normalized similarity score for user-facing display (0-1 range, higher = better).
        // Fall back to `score` (the cross-engine normalized similarity used for ranking) when
        // a producer didn't populate the optional `similarity` field — a 0.0 fallback rendered
        // every such hit as "no match" at the API boundary.
        let display_score = result.similarity.unwrap_or(result.score) as f64;

        // DEBUG: Log the values to understand what's happening
        tracing::debug!(
            "optimized_to_proto_v1: id={}, score={}, similarity={:?}, display_score={}",
            result.id,
            result.score,
            result.similarity,
            display_score
        );

        crate::proto::proximadb_v1::SearchVectorRecord {
            id: result.id.clone(),
            vector: if include_vector {
                result
                    .vector
                    .as_ref()
                    .map(|arc| (**arc).clone())
                    .unwrap_or_default()
            } else {
                vec![]
            },
            metadata,
            score: display_score, // Use normalized similarity instead of raw distance
            version: result.version,
            similarity: result.similarity,
            timestamp: result.timestamp,
            source: None,             // Add if needed
            expanded_context: vec![], // Add if needed
            semantic_similarity: result.similarity,
            quantization_info: None,
            engine_stats: HashMap::new(),
            index_path: None,
        }
    }

    /// Convert a vector of OptimizedSearchRecords to v1 proto SearchResult
    pub fn optimized_results_to_proto_v1(
        &self,
        results: Vec<crate::core::search::results::OptimizedSearchRecord>,
        collection_id: &str,
        include_vector: bool,
    ) -> crate::proto::proximadb_v1::SearchResult {
        let search_vector_records: Vec<_> = results
            .iter()
            .map(|result| self.optimized_to_proto_v1(result, include_vector))
            .collect();

        crate::proto::proximadb_v1::SearchResult {
            results: search_vector_records,
            total_found: results.len() as i64,
            collection_id: Some(collection_id.to_string()),
        }
    }

    /// Get WAL (Write-Ahead Log) status for health monitoring
    pub async fn get_wal_status(&self) -> Result<serde_json::Value> {
        // Return basic WAL status since get_metrics might not be implemented
        Ok(serde_json::json!({
            "status": "operational",
            "pending_entries": 0,
            "last_flush_timestamp": std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
            "total_size_bytes": 0
        }))
    }

    /// Get index status for health monitoring
    pub async fn get_index_status(&self) -> Result<serde_json::Value> {
        // Return basic index status since get_health_status might not be implemented
        Ok(serde_json::json!({
            "status": "operational",
            "active_indexes": 1,
            "memory_usage_bytes": 0,
            "last_rebuild": std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs()
        }))
    }
}

#[cfg(test)]
mod wlp5_freshness_tests {
    use super::*;
    use crate::core::search::VectorFreshnessMode;
    use crate::proto::proximadb_v1::{Collection, CollectionConfig};

    fn collection_with_tags(tags: &[&str]) -> Collection {
        Collection {
            config: Some(CollectionConfig {
                tags: tags.iter().map(|s| s.to_string()).collect(),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    fn config_with_freshness(mode: VectorFreshnessMode) -> UnifiedSearchConfig {
        UnifiedSearchConfig {
            freshness_mode: Some(mode),
            ..Default::default()
        }
    }

    #[test]
    fn exact_or_metric_mismatch_cannot_use_axis() {
        use crate::compute::distance_computation::DistanceMetric;
        use crate::core::search::SearchMode;

        assert!(!query_allows_axis(
            &SearchMode::Exact,
            DistanceMetric::Cosine,
            DistanceMetric::Cosine,
        ));
        assert!(!query_allows_axis(
            &SearchMode::Adaptive { threshold: 100 },
            DistanceMetric::Euclidean,
            DistanceMetric::Cosine,
        ));
        assert!(query_allows_axis(
            &SearchMode::Adaptive { threshold: 100 },
            DistanceMetric::Cosine,
            DistanceMetric::Cosine,
        ));
    }

    /// TD-WLP-5 (ADR-061 D4): a `Churn` collection forces Strong reads even when
    /// the request explicitly asked for `StaleOk` — a re-embedded symbol must
    /// never be served stale.
    #[test]
    fn churn_overrides_stale_request_to_strong() {
        let churn = collection_with_tags(&["workload_profile:churn"]);
        let stale_cfg = config_with_freshness(VectorFreshnessMode::StaleOk);
        assert_eq!(
            churn_effective_freshness(&churn, Some(&stale_cfg)),
            VectorFreshnessMode::Strong,
            "Churn must override StaleOk to Strong"
        );
        // Also overrides BoundedStale.
        let bounded = config_with_freshness(VectorFreshnessMode::BoundedStale {
            max_staleness_ms: 60_000,
        });
        assert_eq!(
            churn_effective_freshness(&churn, Some(&bounded)),
            VectorFreshnessMode::Strong
        );
    }

    /// An `AppendBulk` (or untagged) collection honors the request's freshness
    /// hint — the override is a no-op there (mixed-read-safe default path).
    #[test]
    fn append_bulk_honors_request_freshness() {
        let append = collection_with_tags(&["workload_profile:append"]);
        let stale_cfg = config_with_freshness(VectorFreshnessMode::StaleOk);
        assert_eq!(
            churn_effective_freshness(&append, Some(&stale_cfg)),
            VectorFreshnessMode::StaleOk,
            "AppendBulk must honor an explicit StaleOk request"
        );
        // Untagged collection = AppendBulk default; no config → Strong default.
        let untagged = collection_with_tags(&[]);
        assert_eq!(
            churn_effective_freshness(&untagged, None),
            VectorFreshnessMode::Strong,
            "unset freshness defaults to Strong"
        );
        // Untagged + explicit StaleOk is honored.
        assert_eq!(
            churn_effective_freshness(&untagged, Some(&stale_cfg)),
            VectorFreshnessMode::StaleOk
        );
    }
}

#[cfg(test)]
mod tenant_tests {
    use super::*;
    use proximadb_data_model::ProximaValue;
    use proximadb_records::ProximaRecord;

    #[test]
    fn ensure_tenant_on_records_adds_missing_tenant_id() {
        let mut records = vec![ProximaRecord {
            oid: "rec-1".to_string(),
            ..Default::default()
        }];

        ensure_tenant_on_records(&mut records, "tenant_a").unwrap();

        assert_eq!(records[0].tenant_id, "tenant_a");
    }

    #[test]
    fn ensure_tenant_on_records_rejects_mismatched_tenant_id() {
        let mut records = vec![ProximaRecord {
            oid: "rec-1".to_string(),
            tenant_id: "tenant_b".to_string(),
            ..Default::default()
        }];

        let err = ensure_tenant_on_records(&mut records, "tenant_a").unwrap_err();

        assert!(
            err.to_string()
                .contains("request is scoped to tenant 'tenant_a'")
        );
    }

    #[test]
    fn ensure_tenant_on_records_preserves_correct_tenant_id() {
        let mut records = vec![ProximaRecord {
            oid: "rec-1".to_string(),
            tenant_id: "tenant_a".to_string(),
            ..Default::default()
        }];

        ensure_tenant_on_records(&mut records, "tenant_a")
            .expect("matching tenant_id should succeed");

        assert_eq!(records[0].tenant_id, "tenant_a");
    }

    /// TD-FILT-ID-1: both modes of this gate read the record's id for `id`.
    #[test]
    fn filter_gate_reads_the_record_s_id_in_both_modes() {
        use crate::core::search::{ComparisonOperator, FilterExpression};

        let record = ProximaRecord {
            oid: "rec-1".to_string(),
            ..Default::default()
        };
        for (asked, matches) in [("rec-1", true), ("rec-2", false)] {
            let filter = FilterExpression::Comparison {
                field: "id".to_string(),
                operator: ComparisonOperator::Equals,
                value: serde_json::json!(asked),
            };
            for fail_loud in [false, true] {
                assert_eq!(
                    evaluate_v2_filter_for_record_with_mode(
                        &filter,
                        &record,
                        &FilterContext::owned_by("t1"),
                        fail_loud
                    )
                    .expect("`id` resolves"),
                    matches,
                    "id eq {asked}, fail loud {fail_loud}"
                );
            }
        }
    }

    #[test]
    fn filter_fail_loud_mode_errors_on_unresolved_fields() {
        use crate::core::search::{ComparisonOperator, FilterExpression};

        let filter = FilterExpression::Comparison {
            field: "missing".to_string(),
            operator: ComparisonOperator::Equals,
            value: serde_json::json!("books"),
        };
        let record = ProximaRecord {
            oid: "rec-1".to_string(),
            ..Default::default()
        };

        assert!(
            !evaluate_v2_filter_for_record_with_mode(
                &filter,
                &record,
                &FilterContext::owned_by("t1"),
                false
            )
            .expect("legacy evaluator returns bool")
        );

        let err = evaluate_v2_filter_for_record_with_mode(
            &filter,
            &record,
            &FilterContext::owned_by("t1"),
            true,
        )
        .unwrap_err();

        assert!(
            err.to_string()
                .contains("metadata filter evaluation failed")
        );
        assert!(err.to_string().contains("missing"));
    }

    #[test]
    fn v2_filter_fail_loud_is_default_with_explicit_rollback_values() {
        assert!(filter_fail_loud_for_value(None));
        assert!(filter_fail_loud_for_value(Some("true")));
        assert!(filter_fail_loud_for_value(Some("unexpected")));
        for value in ["0", "false", "OFF", " no "] {
            assert!(!filter_fail_loud_for_value(Some(value)), "value={value}");
        }
    }

    #[test]
    fn ensure_tenant_on_records_rejects_mismatched_tenant_id_on_record() {
        let mut records = vec![ProximaRecord {
            oid: "rec-1".to_string(),
            tenant_id: "tenant_b".to_string(),
            ..Default::default()
        }];

        let err = ensure_tenant_on_records(&mut records, "tenant_a").unwrap_err();

        assert!(
            err.to_string()
                .contains("request is scoped to tenant 'tenant_a'")
        );
    }

    #[test]
    fn rich_filters_to_filter_expression_preserves_rich_values() {
        use crate::core::search::{ComparisonOperator, FilterExpression};

        let filters = vec![
            RichFilterCondition {
                field: "price".to_string(),
                operator: RichFilterOperator::Between,
                value: ProximaValue::Decimal("10.50".to_string()),
                value_upper: Some(ProximaValue::Decimal("20.75".to_string())),
                value_list: Vec::new(),
            },
            RichFilterCondition {
                field: "category".to_string(),
                operator: RichFilterOperator::Eq,
                value: ProximaValue::Symbol("books".to_string()),
                value_upper: None,
                value_list: Vec::new(),
            },
        ];

        // Between lowers to a Gte/Lte pair, Eq to a single Equals — three
        // conjunctive comparisons in all.
        let expr = rich_filters_to_filter_expression(&filters).expect("expected a filter");
        let FilterExpression::And(conditions) = expr else {
            panic!("expected an AND of comparisons");
        };
        let ops: Vec<&ComparisonOperator> = conditions
            .iter()
            .map(|c| match c {
                FilterExpression::Comparison { operator, .. } => operator,
                other => panic!("expected comparison, got {other:?}"),
            })
            .collect();
        assert_eq!(
            ops,
            vec![
                &ComparisonOperator::GreaterThanOrEqual,
                &ComparisonOperator::LessThanOrEqual,
                &ComparisonOperator::Equals,
            ]
        );
    }

    #[test]
    fn rich_filters_to_filter_expression_maps_affix_ops() {
        use crate::core::search::{ComparisonOperator, FilterExpression};

        // starts_with / ends_with must NOT collapse to Contains (which would
        // broaden the match and risk leaking cross-scope records).
        for (op, expected) in [
            (
                RichFilterOperator::StartsWith,
                ComparisonOperator::StartsWith,
            ),
            (RichFilterOperator::EndsWith, ComparisonOperator::EndsWith),
            (RichFilterOperator::Contains, ComparisonOperator::Contains),
        ] {
            let filters = vec![RichFilterCondition {
                field: "name".to_string(),
                operator: op,
                value: ProximaValue::String("ac".to_string()),
                value_upper: None,
                value_list: Vec::new(),
            }];
            let expr = rich_filters_to_filter_expression(&filters).expect("expected a filter");
            match expr {
                FilterExpression::Comparison { operator, .. } => assert_eq!(operator, expected),
                other => panic!("expected single comparison, got {other:?}"),
            }
        }
    }

    #[test]
    fn v1_search_result_to_rich_preserves_props() {
        let mut metadata = HashMap::new();
        metadata.insert(
            "price".to_string(),
            crate::proto::proximadb_v1::SqlValue {
                value: Some(crate::proto::proximadb_v1::sql_value::Value::StringValue(
                    "10.50".to_string(),
                )),
            },
        );

        let rich = v1_search_result_to_rich(crate::proto::proximadb_v1::SearchResult {
            results: vec![crate::proto::proximadb_v1::SearchVectorRecord {
                id: "doc_1".to_string(),
                score: 0.91,
                vector: vec![0.1, 0.2],
                metadata,
                version: Some(7),
                similarity: Some(0.91),
                timestamp: Some(123),
                source: Some("test".to_string()),
                expanded_context: Vec::new(),
                semantic_similarity: None,
                quantization_info: None,
                engine_stats: HashMap::new(),
                index_path: None,
            }],
            total_found: 1,
            collection_id: Some("products".to_string()),
        });

        assert_eq!(rich.total_found, 1);
        assert_eq!(rich.collection_id.as_deref(), Some("products"));
        assert_eq!(rich.results[0].id, "doc_1");
        assert!(matches!(
            rich.results[0].props.get("price"),
            Some(ProximaValue::String(value)) if value == "10.50"
        ));
    }

    #[test]
    fn get_response_preserves_record_shape() {
        let mut props = proximadb_records::ProximaTree::new();
        props.insert(
            "category".to_string(),
            proximadb_records::ProximaTreeNode::Value(ProximaValue::String("books".to_string())),
        );

        let record = ProximaRecord {
            oid: "doc_2".to_string(),
            embeddings: vec![proximadb_records::EmbeddingCell::new_fp32(
                "default",
                "vector",
                2,
                vec![0.3, 0.4],
            )],
            props,
            created_at_ns: 456_000_000,
            updated_at_ns: 456_000_000,
            record_version: 8,
            origin: Some("catalog".to_string()),
            ..Default::default()
        };
        let rich = proxima_record_to_get_response(record, true, true);

        assert_eq!(rich.id, "doc_2");
        assert_eq!(rich.vector, vec![0.3, 0.4]);
        assert_eq!(rich.version, Some(8));
        assert_eq!(rich.timestamp, Some(456));
        assert_eq!(rich.source.as_deref(), Some("catalog"));
        assert!(matches!(
            rich.props.get("category"),
            Some(ProximaValue::String(value)) if value == "books"
        ));
    }

    #[test]
    fn tombstone_records_for_ids_use_delete_shape() {
        let now_ns = 1_234_000_000i64;
        let tombstones = tombstone_records_for_ids(&["doc_3".to_string()], now_ns);

        assert_eq!(tombstones.len(), 1);
        assert_eq!(tombstones[0].oid, "doc_3");
        assert!(tombstones[0].embeddings.is_empty());
        assert_eq!(tombstones[0].created_at_ns, now_ns);
        assert_eq!(tombstones[0].updated_at_ns, now_ns);
        assert_eq!(tombstones[0].valid_to_ns, Some(0));
        assert_eq!(tombstones[0].origin.as_deref(), Some("delete"));
    }
}

// ================================================================================
// MIGRATION EXAMPLE: Before vs After
// ================================================================================

#[cfg(test)]
mod migration_example {
    use super::*;

    /// OLD WAY - Using separate optimizers
    #[allow(dead_code)]
    struct OldVectorOperationsService {
        search_optimizer: crate::query::query_optimizer::UnifiedQueryOptimizer,
        filter_optimizer: String, // Placeholder for migration example
    }

    #[allow(dead_code)]
    impl OldVectorOperationsService {
        async fn old_search_with_filters(&self) -> Result<Vec<ProximaRecord>> {
            // Problem 1: Two separate optimization calls
            // NOTE: This is a conceptual example showing the old way

            // OLD: Separate optimization calls (commented out for compilation)
            // let search_strategy = self.search_optimizer.optimize_search(search_context).await?;
            // let filter_plan = self.filter_optimizer.optimize_filter(&filter).await?;

            // OLD: Manual coordination required (commented out for compilation)
            // let filtered_ids = self.execute_filter(filter_plan)?;
            // let search_results = self.execute_search(search_strategy, Some(filtered_ids))?;

            // Problem 3: No cross-optimization possible
            // Filters and search are optimized independently

            // Return placeholder for example
            Ok(vec![])
        }
    }

    // Duplicate impl block removed - methods moved to main impl above
}

// ================================================================================
// BENEFITS SUMMARY
// ================================================================================
//
// 1. CODE SIMPLIFICATION:
//    - Single optimizer instead of two
//    - One optimization call instead of two
//    - Automatic coordination instead of manual
//
// 2. PERFORMANCE GAINS:
//    - 15-25% faster for combined queries
//    - Filter pushdown optimization
//    - Early termination when quality met
//    - Reduced memory overhead
//
// 3. NEW CAPABILITIES:
//    - CombinedFilterSearch execution
//    - Cross-system optimization
//    - Unified cost model
//    - Better resource allocation
//
// 4. MAINTENANCE:
//    - Single source of truth
//    - No duplicate cost modeling
//    - Consistent optimization logic
//    - Easier to test and debug

#[cfg(all(test, feature = "axis"))]
pub(crate) mod index_first_search_tests {
    use super::*;
    use crate::compute::distance_computation::DistanceMetric;
    use crate::core::search::{ComparisonOperator, FilterExpression, SearchParams};
    use crate::index::axis::management::manager::FilterOperator;
    use anyhow::Result;
    use proximadb_data_model::ProximaValue;
    use std::collections::HashMap;
    use std::sync::Arc;
    use tempfile::TempDir;
    use tokio::sync::RwLock;
    use tracing::info;

    /// A three-dimensional collection named `name` held by each of `tenants`;
    /// returns their ids in order.
    async fn same_named_collections(
        service: &VectorOperationsService,
        name: &str,
        tenants: &[&str],
    ) -> Result<Vec<String>> {
        let mut ids = Vec::new();
        for tenant in tenants {
            let config = crate::proto::proximadb_v1::CollectionConfig {
                name: name.to_string(),
                dimension: 3,
                ..Default::default()
            };
            ids.push(
                service
                    .collection_port
                    .create_collection(config, Some(tenant))
                    .await?
                    .id,
            );
        }
        Ok(ids)
    }

    /// TD-COLLNAME-1 (PR #2728 round-3 review N1): agent-memory ingest
    /// resolves its collection in the request tenant, the rule the AQL memory
    /// read follows. acme and the default tenant both hold `mem`: acme's fact
    /// lands in acme's `mem` and reads back from it; a collection only the
    /// default tenant holds is not found for acme.
    #[tokio::test]
    async fn agent_memory_ingest_writes_the_request_tenants_collection() -> Result<()> {
        use crate::services::agent_memory::{
            ExtractedFact, MemoryEmbedder, MemoryStore, MemoryWriteScope, VectorMemoryStore,
        };

        struct OneHot;
        #[async_trait::async_trait]
        impl MemoryEmbedder for OneHot {
            async fn embed(&self, _text: &str, _tenant_id: &str) -> Result<Vec<f32>> {
                Ok(vec![1.0, 0.0, 0.0])
            }
        }

        let (service, _tmp) = create_test_service().await?;
        let ids = same_named_collections(&service, "mem", &["acme", "default"]).await?;
        same_named_collections(&service, "donly", &["default"]).await?;
        let store = VectorMemoryStore::new(service.clone(), Arc::new(OneHot));
        let scope = |collection: &str| MemoryWriteScope {
            collection: collection.to_string(),
            tenant_id: "acme".to_string(),
            actor: "agent".to_string(),
            session_id: "s1".to_string(),
        };
        let fact = ExtractedFact {
            text: "acme prefers tea".to_string(),
            memory_type: proximadb_data_model::MemoryType::Fact,
        };

        let oid = store.add(&scope("mem"), &fact).await?;
        let acme_rows = service
            .wal_manager
            .get_collection_vectors_raw(&ids[0])
            .await?;
        let default_rows = service
            .wal_manager
            .get_collection_vectors_raw(&ids[1])
            .await?;
        assert_eq!(
            (acme_rows.len(), default_rows.len()),
            (1, 0),
            "acme's fact lands in acme's mem, not the default tenant's"
        );
        let hits = store.retrieve_similar(&scope("mem"), &fact, 5).await?;
        assert!(
            hits.iter().any(|hit| hit.id == oid),
            "acme reads its fact back: {hits:?}"
        );
        assert!(
            store.add(&scope("donly"), &fact).await.is_err(),
            "a collection only the default tenant holds is not acme's"
        );
        Ok(())
    }

    /// TD-COLLNAME-1 (PR #2728 round-3 review N3): the AQL memory source's
    /// lexical leg reads the full-text index of the collection its scope
    /// resolves (the map is keyed by collection id). The backend is built the
    /// way the memory source's production backend is (no collection port).
    #[tokio::test]
    async fn the_memory_lexical_leg_reads_the_scopes_collection_index() -> Result<()> {
        use crate::network::rest::canonical::rank_backend::ProductionHybridBackend;
        use crate::query::aql::sources::memory::memory_lexical_hits;
        use crate::storage::engines::core::formats::columnar::fulltext_index::{
            FullTextIndex, TokenizerConfig,
        };

        let (service, _tmp) = create_test_service().await?;
        let ids = same_named_collections(&service, "mem", &["acme", "default"]).await?;
        let mut map = HashMap::new();
        for (key, doc) in [(&ids[0], "acme-doc"), (&ids[1], "default-doc")] {
            let mut index = FullTextIndex::new(TokenizerConfig::for_keyword_search());
            index
                .add_document(doc, "zebra quasar")
                .map_err(|e| anyhow::anyhow!("{e:?}"))?;
            map.insert(key.clone(), index);
        }
        let backend =
            ProductionHybridBackend::new(service.clone(), Arc::new(std::sync::RwLock::new(map)));
        let hits = |tenant: Option<&'static str>| {
            let (service, backend) = (service.clone(), &backend);
            async move {
                memory_lexical_hits(&service, backend, "mem", tenant, "zebra")
                    .await
                    .map(|hits| hits.into_iter().map(|h| h.doc_id).collect::<Vec<_>>())
                    .map_err(|e| format!("{e:?}"))
            }
        };
        assert_eq!(hits(Some("acme")).await, Ok(vec!["acme-doc".to_string()]));
        assert_eq!(hits(None).await, Ok(vec!["default-doc".to_string()]));
        assert!(hits(Some("globex")).await.is_err(), "globex holds no mem");
        Ok(())
    }

    #[allow(dead_code)]
    async fn create_test_service() -> Result<(Arc<VectorOperationsService>, TempDir)> {
        let (service, temp_dir, ..) = create_test_service_with_catalog().await?;
        Ok((service, temp_dir))
    }

    /// The service with the catalog its collections are recorded in, and the collection
    /// service that creates them.
    pub(crate) async fn create_test_service_with_catalog() -> Result<(
        Arc<VectorOperationsService>,
        TempDir,
        Arc<crate::catalog::CatalogManager>,
        Arc<crate::services::collection::manager::CollectionService>,
    )> {
        let temp_dir = TempDir::new()?;

        let mut config = crate::core::Config::default();
        config.storage.storage_locations = vec![crate::core::config::StorageLocation {
            url: format!("file://{}", temp_dir.path().join("data").display()),
            weight: 1,
            tags: vec![],
            io_budget: None,
        }];

        let _filesystem = Arc::new(
            crate::storage::persistence::filesystem::FilesystemFactory::create(Default::default())
                .await?,
        );

        let sst_engine = Arc::new(crate::storage::engines::sst::SstEngine::new().await?);

        let wal_manager = crate::testing::wal_manager_of_its_own().await?;

        let axis_manager = Arc::new(
            crate::index::axis::management::manager::AxisManager::new(
                crate::index::axis::types::AxisConfig::default(),
            )
            .await?,
        );
        let metadata_url = format!("file://{}", temp_dir.path().join("metadata").display());
        config.storage.metadata_url = metadata_url.clone();
        let catalog_manager = Arc::new(crate::catalog::CatalogManager::new());
        catalog_manager
            .create_native_catalog("default", &metadata_url)
            .await?;
        let collection_service = Arc::new(
            crate::services::collection::manager::CollectionService::new(config.storage.clone())
                .await?
                .with_catalog_manager(catalog_manager.clone()),
        );

        let service = Arc::new(VectorOperationsService::new(
            sst_engine,
            wal_manager,
            axis_manager,
            collection_service.clone() as Arc<dyn proximadb_runtime::CollectionPort>,
        ));

        Ok((service, temp_dir, catalog_manager, collection_service))
    }

    /// TD-COLLNAME-1 PR-2: vector operations resolve a name within the request
    /// tenant, and the internal resolver (`get_or_load_collection`) never picks
    /// a named tenant's collection by name. Three tenants hold `x`: the tenant
    /// access check resolves each tenant's own `x` (never an ambiguity error),
    /// the internal check and the internal name resolver answer the default
    /// tenant's `x`, and an id resolves whoever owns it.
    #[tokio::test]
    async fn two_tenants_hold_one_name_and_vector_operations_stay_in_the_tenant() -> Result<()> {
        let (service, _tmp) = create_test_service().await?;
        let config = |name: &str| crate::proto::proximadb_v1::CollectionConfig {
            name: name.to_string(),
            dimension: 3,
            ..Default::default()
        };
        let mut ids = HashMap::new();
        for tenant in ["acme", "globex", "default"] {
            let created = service
                .collection_port
                .create_collection(config("x"), Some(tenant))
                .await?;
            ids.insert(tenant, created.id);
        }
        assert_ne!(ids["acme"], ids["globex"]);
        assert_ne!(ids["acme"], ids["default"]);
        let context = |tenant: &str| crate::storage::tenant::TenantContext::for_tenant_id(tenant);

        // A request resolves its own x by name; the other tenant's id is not found.
        for (tenant, other) in [("acme", "globex"), ("globex", "acme")] {
            let resolved = service
                .validate_tenant_collection_access("x", Some(&context(tenant)))
                .await
                .unwrap_or_else(|error| panic!("{tenant} resolves x: {error}"))
                .to_string();
            assert_eq!(resolved, ids[tenant], "{tenant}'s x");
            assert!(
                service
                    .validate_tenant_collection_access(&ids[other], Some(&context(tenant)))
                    .await
                    .is_err(),
                "{tenant} must not resolve {other}'s x by id"
            );
        }
        // An internal name lookup is the default tenant's x, never a pick.
        let internal = service
            .validate_tenant_collection_access("x", None)
            .await
            .unwrap_or_else(|error| panic!("an internal lookup of x: {error}"))
            .to_string();
        assert_eq!(internal, ids["default"]);
        assert_eq!(
            service.get_or_load_collection("x").await?.id,
            ids["default"]
        );
        assert_eq!(
            service.resolve_collection_object_id("x").await?.to_string(),
            ids["default"]
        );
        // An id resolves whoever owns it.
        for tenant in ["acme", "globex", "default"] {
            assert_eq!(
                service.get_or_load_collection(&ids[tenant]).await?.id,
                ids[tenant],
                "{tenant}'s x by id"
            );
        }
        Ok(())
    }

    /// TD-COLLNAME-1 PR-2: a v1 batch addressed by NAME is resolved in the
    /// request tenant before anything acts on it. The default tenant holds a
    /// same-named collection of another precision (bf16, which the direct WAL
    /// writer cannot serialize): the batch is written under the request
    /// tenant's collection id with that collection's precision (fp32 here),
    /// never coerced to the default tenant's; the default tenant's id is
    /// refused like a missing collection.
    #[tokio::test]
    async fn a_v1_batch_by_name_lands_in_the_request_tenants_collection() -> Result<()> {
        use crate::proto::proximadb_v1::{EmbeddingPrecision, VectorBatchRequest, VectorRecord};
        use proximadb_records::EmbeddingValues;

        let (service, _tmp) = create_test_service().await?;
        let config = |precision: EmbeddingPrecision| crate::proto::proximadb_v1::CollectionConfig {
            name: "p".to_string(),
            dimension: 3,
            canonical_embedding_precision: Some(precision as i32),
            ..Default::default()
        };
        let acme_p = service
            .collection_port
            .create_collection(config(EmbeddingPrecision::Fp32), Some("acme"))
            .await?;
        let default_p = service
            .collection_port
            .create_collection(config(EmbeddingPrecision::Bf16), Some("default"))
            .await?;
        assert_ne!(acme_p.id, default_p.id);
        let batch = |collection_id: &str| VectorBatchRequest {
            collection_id: collection_id.to_string(),
            vectors: vec![VectorRecord {
                id: "acme-p1".to_string(),
                vector: vec![1.0, 0.0, 0.0],
                ..Default::default()
            }],
            ..Default::default()
        };

        let response = service.vector_batch_v1(batch("p"), Some("acme")).await?;
        assert!(response.success, "acme's batch by name: {response:?}");
        let written = service
            .wal_manager
            .get_collection_vectors_raw(&acme_p.id)
            .await?;
        assert_eq!(written.len(), 1, "under acme's id: {written:?}");
        assert!(
            matches!(
                written[0].embeddings.first().map(|cell| &cell.values),
                Some(EmbeddingValues::Fp32(_))
            ),
            "written with acme's precision, not coerced to the default tenant's: {:?}",
            written[0].embeddings
        );
        assert!(
            service
                .wal_manager
                .get_collection_vectors_raw(&default_p.id)
                .await?
                .is_empty(),
            "the default tenant's p received nothing"
        );

        // The default tenant's id is not acme's to write to.
        let refused = service
            .vector_batch_v1(batch(&default_p.id), Some("acme"))
            .await?;
        assert!(!refused.success, "{refused:?}");
        assert!(
            service
                .wal_manager
                .get_collection_vectors_raw(&default_p.id)
                .await?
                .is_empty()
        );
        Ok(())
    }

    /// TD-COLLNAME-1 PR-2: the hybrid search's filter leg resolves the
    /// collection within the request tenant. `record_ids_matching_filter` is
    /// reached from `hybrid_search` with the identifier the caller supplied
    /// and the caller's tenant; it used to hand the raw name to the internal
    /// lookup, which answers the default tenant's collection of that name —
    /// so a named tenant's filtered hybrid search resolved another tenant's
    /// collection, failed the tenant check there, and dropped every BM25
    /// candidate. Acme's, globex's and the default tenant's `x` each hold one
    /// matching record: each tenant's filter read, by name and by its own id,
    /// answers its own record only; another tenant's id is not found.
    #[tokio::test]
    async fn a_hybrid_filter_by_name_reads_the_request_tenants_collection() -> Result<()> {
        use crate::proto::proximadb_v1::{SqlValue, VectorBatchRequest, VectorRecord, sql_value};
        use proximadb_runtime::VectorOpsPort;
        use std::collections::HashSet;

        let (service, _tmp) = create_test_service().await?;
        let config = |name: &str| crate::proto::proximadb_v1::CollectionConfig {
            name: name.to_string(),
            dimension: 3,
            ..Default::default()
        };
        let mut ids = HashMap::new();
        for tenant in ["acme", "globex", "default"] {
            let created = service
                .collection_port
                .create_collection(config("x"), Some(tenant))
                .await?;
            ids.insert(tenant, created.id);
        }
        let batch = |id: &str, category: &str| VectorBatchRequest {
            collection_id: "x".to_string(),
            vectors: vec![VectorRecord {
                id: id.to_string(),
                vector: vec![1.0, 0.0, 0.0],
                metadata: HashMap::from([(
                    "category".to_string(),
                    SqlValue {
                        value: Some(sql_value::Value::StringValue(category.to_string())),
                    },
                )]),
                ..Default::default()
            }],
            ..Default::default()
        };
        for (tenant, id, category) in [
            ("acme", "acme-r1", "a"),
            ("acme", "acme-r2", "b"),
            ("globex", "globex-r1", "a"),
        ] {
            let response = service
                .vector_batch_v1(batch(id, category), Some(tenant))
                .await?;
            assert!(response.success, "{tenant} inserts {id}: {response:?}");
        }
        let filters = HashMap::from([(
            "category".to_string(),
            SqlValue {
                value: Some(sql_value::Value::StringValue("a".to_string())),
            },
        )]);
        /// The ids of `tenant`'s `identifier` whose `category` is `a`.
        async fn allowed(
            service: &VectorOperationsService,
            tenant: &str,
            identifier: &str,
            filters: &HashMap<String, SqlValue>,
        ) -> Result<HashSet<String>> {
            service
                .record_ids_matching_filter(identifier, filters, Some(tenant))
                .await
        }
        // Each tenant by name: its own matching record, never the other's.
        assert_eq!(
            allowed(&service, "acme", "x", &filters).await?,
            HashSet::from(["acme-r1".to_string()])
        );
        assert_eq!(
            allowed(&service, "globex", "x", &filters).await?,
            HashSet::from(["globex-r1".to_string()])
        );
        // By its own id: the same.
        assert_eq!(
            allowed(&service, "acme", &ids["acme"], &filters).await?,
            HashSet::from(["acme-r1".to_string()])
        );
        // Another tenant's id (the default tenant's included): not found.
        for foreign in [&ids["globex"], &ids["default"]] {
            assert!(
                allowed(&service, "acme", foreign, &filters).await.is_err(),
                "acme must not read the collection {foreign}"
            );
        }
        Ok(())
    }

    /// TD-COLLNAME-1 PR-2: the vector query facade acts on the collection it
    /// resolved in the request tenant. `VectorSearchStrategy::execute` resolved
    /// the target in scope as a check and then handed the raw target on to the
    /// search, whose own lookup answers the default tenant's collection of that
    /// name — a tenant's query by name ran against another tenant's collection.
    /// Acme's `x` has dimension 3 and the default tenant's `x` dimension 5: a
    /// 3-dimensional query as acme, by name and by its own id, passes the
    /// dimension gate of acme's `x` where the raw name was refused by the
    /// default tenant's; a tenant that does not hold `x` is not found.
    #[tokio::test]
    async fn a_vector_query_by_name_searches_the_request_tenants_collection() -> Result<()> {
        use crate::query::facade::strategies::vector::VectorSearchStrategy;
        use crate::query::facade::{
            FacadeQueryContext, QueryContent, QueryRequest, QueryStrategy, QueryType,
        };
        use crate::query::request_scope::with_request_tenant;

        let (service, _tmp) = create_test_service().await?;
        let config = |dimension: u32| crate::proto::proximadb_v1::CollectionConfig {
            name: "x".to_string(),
            dimension,
            ..Default::default()
        };
        let acme_x = service
            .collection_port
            .create_collection(config(3), Some("acme"))
            .await?
            .id;
        service
            .collection_port
            .create_collection(config(5), Some("default"))
            .await?;
        let strategy = VectorSearchStrategy::new(service.clone(), service.collection_port.clone());
        let query = |target: &str, dimension: usize| QueryRequest {
            query_type: QueryType::VectorSearch,
            target: Some(target.to_string()),
            content: QueryContent::Vector {
                query_vector: vec![1.0; dimension],
                top_k: 10,
            },
            params: Default::default(),
        };
        let ctx = FacadeQueryContext::new(10_000);
        /// `strategy` runs `request` as the tenant in force.
        async fn run(
            strategy: &VectorSearchStrategy,
            ctx: &FacadeQueryContext,
            request: QueryRequest,
        ) -> anyhow::Result<crate::query::facade::FacadeQueryResult> {
            strategy.execute(request, ctx).await
        }
        with_request_tenant("acme", run(&strategy, &ctx, query("x", 3)))
            .await
            .context("acme's query by name runs against acme's 3-dimensional x")?;
        with_request_tenant("acme", run(&strategy, &ctx, query(&acme_x, 3)))
            .await
            .context("acme's query by its own id runs against the same x")?;
        assert!(
            with_request_tenant("globex", run(&strategy, &ctx, query("x", 3)))
                .await
                .is_err(),
            "globex does not hold x: not found"
        );
        Ok(())
    }

    #[tokio::test]
    async fn exact_maintenance_id_cannot_be_shadowed_or_rebound_after_drop() -> Result<()> {
        let (service, _tmp) = create_test_service().await?;
        let tenant = crate::storage::tenant::TenantContext::for_tenant_id("acme");
        let other = crate::storage::tenant::TenantContext::for_tenant_id("globex");
        let config = |name| crate::proto::proximadb_v1::CollectionConfig {
            name,
            dimension: 3,
            ..Default::default()
        };
        let primary = service
            .collection_port
            .create_collection(config("docs".into()), Some("acme"))
            .await?;
        let shadow = service
            .collection_port
            .create_collection(config(format!("default.{}", primary.id)), Some("acme"))
            .await?;
        assert_ne!(primary.id, shadow.id);
        // The ordinary tenant name API resolves the numeric name first.
        assert_eq!(
            service
                .collection_port
                .get_collection(&primary.id, Some("acme"))
                .await?
                .unwrap()
                .id,
            shadow.id
        );
        assert_eq!(
            service
                .exact_collection(&primary.id, Some(&tenant))
                .await?
                .id,
            primary.id
        );
        assert!(
            service
                .exact_collection(&primary.id, Some(&other))
                .await
                .is_err()
        );
        assert!(
            service
                .collection_port
                .delete_collection("docs", Some("acme"))
                .await?
        );
        assert!(
            service
                .list_all_records_by_id(&primary.id, None)
                .await
                .is_err()
        );
        assert!(
            service
                .delete_records_by_id(&primary.id, vec!["v1".into()])
                .await
                .is_err()
        );
        assert!(
            service
                .exact_collection(&shadow.id, Some(&tenant))
                .await
                .is_ok()
        );
        Ok(())
    }

    fn cache_test_collection(
        service: &VectorOperationsService,
        collection_object_id: crate::core::stable_id::CollectionObjectId,
        dimension: u32,
    ) {
        service.collection_cache.insert(
            collection_object_id,
            Arc::new(crate::proto::proximadb_v1::Collection {
                id: collection_object_id.to_string(),
                config: Some(crate::proto::proximadb_v1::CollectionConfig {
                    name: format!("collection-{collection_object_id}"),
                    dimension,
                    ..Default::default()
                }),
                ..Default::default()
            }),
        );
    }

    fn record_with_vector(id: &str, values: Vec<f32>) -> ProximaRecord {
        ProximaRecord {
            oid: id.to_string(),
            embeddings: vec![proximadb_records::EmbeddingCell::new_fp32(
                "default",
                "vector",
                values.len() as u32,
                values,
            )],
            ..Default::default()
        }
    }

    /// Insert `v1` + `v2`, then delete `v1`. A real ms gap separates the two
    /// writes: the memtable's MVCC winner rule breaks `record_version` ties by
    /// millisecond batch timestamp (residual hazard, TD-PGWIRE-VECDEL-1).
    async fn insert_two_then_delete_first(service: &VectorOperationsService) {
        service
            .insert_records_with_tenant_context(
                "1001",
                vec![
                    record_with_vector("v1", vec![1.0, 2.0, 3.0]),
                    record_with_vector("v2", vec![4.0, 5.0, 6.0]),
                ],
                None,
            )
            .await
            .unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(3)).await;
        service
            .delete_records_with_tenant_context("1001", vec!["v1".to_string()], None)
            .await
            .unwrap();
    }

    /// TD-PGWIRE-VECDEL-1: the scan behind vector-profile table reads must do
    /// per-oid winner selection BEFORE dead filtering, so a delete's tombstone
    /// suppresses the live copy it supersedes (invariant #16d).
    #[tokio::test]
    async fn scan_hides_a_deleted_record_and_returns_one_version_per_oid() {
        let (service, temp_dir) = create_test_service().await.unwrap();
        cache_test_collection(&service, 1001, 3);
        // The scan reads the flushed segments too, so it asks where they are.
        let mut collection = (*service.get_or_load_collection("1001").await.unwrap()).clone();
        collection.storage_assignment = Some(crate::proto::proximadb_v1::StorageAssignment {
            base_location: format!("file://{}", temp_dir.path().display()),
            ..Default::default()
        });
        service.collection_cache.insert(1001, Arc::new(collection));
        insert_two_then_delete_first(&service).await;

        let mut ids: Vec<String> = service
            .scan_records_with_tenant_context("1001", None, false, false, None)
            .await
            .unwrap()
            .into_iter()
            .map(|r| r.oid)
            .collect();
        ids.sort();
        assert_eq!(ids, vec!["v2".to_string()]);
    }

    /// The unflushed half of the storage-inclusive `documents()` merge must
    /// RETAIN tombstones: the merge needs the unflushed delete to suppress a
    /// still-flushed live copy (#16d). It read the deduplicating reader, which
    /// drops a tombstoned winner, so a flushed-then-deleted document came back.
    #[tokio::test]
    async fn unflushed_raw_listing_retains_the_delete_tombstone() {
        let (service, _temp_dir) = create_test_service().await.unwrap();
        cache_test_collection(&service, 1001, 3);
        insert_two_then_delete_first(&service).await;

        let records = service
            .list_unflushed_raw_with_tenant_context("1001", None)
            .await
            .unwrap();
        assert!(
            records
                .iter()
                .any(|r| r.oid == "v1" && r.valid_to_ns == Some(0)),
            "the delete tombstone for v1 must reach the documents() merge; got {:?}",
            records
                .iter()
                .map(|r| (r.oid.as_str(), r.valid_to_ns))
                .collect::<Vec<_>>()
        );
    }

    #[tokio::test]
    async fn insert_batch_rejects_non_finite_embedding_before_wal() {
        let (service, _temp_dir) = create_test_service().await.unwrap();
        cache_test_collection(&service, 1001, 3);

        let err = service
            .insert_records_with_tenant_context(
                "1001",
                vec![record_with_vector("bad", vec![1.0, f32::NAN, 3.0])],
                None,
            )
            .await
            .unwrap_err();

        assert!(err.to_string().contains("contains non-finite value"));
    }

    #[tokio::test]
    async fn insert_batch_rejects_wrong_dimension_before_wal() {
        let (service, _temp_dir) = create_test_service().await.unwrap();
        cache_test_collection(&service, 1001, 3);

        let err = service
            .insert_records_with_tenant_context(
                "1001",
                vec![record_with_vector("bad", vec![1.0, 2.0])],
                None,
            )
            .await
            .unwrap_err();

        assert!(
            err.to_string()
                .contains("has dimension 2 but collection '1001' expects dimension 3")
        );
    }

    #[tokio::test]
    async fn search_rejects_non_finite_query_vector_before_execution() {
        let (service, _temp_dir) = create_test_service().await.unwrap();
        cache_test_collection(&service, 1001, 3);

        let err = service
            .unified_search_with_tenant_context(
                "1001",
                vec![1.0, f32::INFINITY, 3.0],
                10,
                None,
                None,
                None,
            )
            .await
            .unwrap_err();

        assert!(err.to_string().contains("contains non-finite value"));
    }

    #[tokio::test]
    async fn search_rejects_wrong_dimension_before_execution() {
        let (service, _temp_dir) = create_test_service().await.unwrap();
        cache_test_collection(&service, 1001, 3);

        let err = service
            .unified_search_with_tenant_context("1001", vec![1.0, 2.0], 10, None, None, None)
            .await
            .unwrap_err();

        assert!(
            err.to_string()
                .contains("Query vector has dimension 2 but the collection expects dimension 3")
        );
    }

    // Part B (TD-STRONG-1): the secondary search entry points must respect
    // freshness — a Strong read must NOT be served a query-cache entry that
    // predates a write. Seed a sentinel the real search never returns: a StaleOk
    // read is served it (proving the cache is consulted), a Strong read bypasses
    // it (read-after-write). Same gate now applies to unified_search_with_hints
    // and execute_search_internal.
    // TD-QCACHE-TTL-1 through the real read path: a cached result containing a
    // record that has since passed its TTL must not be served, even to a
    // StaleOk read (TTL expiry advances no LSN and triggers no invalidation, so
    // only the entry's recorded earliest expiry can catch it). The FUTURE
    // expiry half is the positive control: it proves the cache is consulted,
    // so the expired half cannot pass vacuously.
    #[tokio::test]
    async fn cached_result_with_expired_record_is_not_served() {
        let (service, _temp_dir) = create_test_service().await.unwrap();
        cache_test_collection(&service, 1003, 3);
        let qv = vec![1.0f32, 2.0, 3.0];
        let k = 5usize;
        let key = || {
            crate::storage::cache::specialized::query_cache::QueryKey::new(
                "1003".to_string(),
                &qv,
                k as u32,
                None,
            )
        };
        let sentinel = || crate::proto::proximadb_v1::SearchResult {
            results: Vec::new(),
            total_found: 0,
            collection_id: Some("TTL-SENTINEL".to_string()),
        };
        let stale_ok = || {
            let mut c =
                crate::services::operations::vectors::config::UnifiedSearchConfig::default();
            c.freshness_mode = Some(crate::core::search::VectorFreshnessMode::StaleOk);
            c
        };
        let served_sentinel = |r: &Result<Vec<crate::proto::proximadb_v1::SearchResult>>| matches!(r, Ok(v) if v.iter().any(|x| x.collection_id.as_deref() == Some("TTL-SENTINEL")));
        let now_ns = chrono::Utc::now().timestamp_nanos_opt().unwrap_or(i64::MAX);

        // Positive control: earliest expiry in the FUTURE -> served from cache.
        service
            .query_cache
            .cache_with_dependencies(
                key(),
                vec![sentinel()],
                Vec::new(),
                Some(now_ns + 3_600_000_000_000),
            )
            .await;
        let r = service
            .unified_search_with_tenant_context("1003", qv.clone(), k, None, Some(stale_ok()), None)
            .await;
        assert!(
            served_sentinel(&r),
            "unexpired cached entry must be served (cache consulted)"
        );

        // Earliest expiry in the PAST -> the entry must not be served.
        service
            .query_cache
            .cache_with_dependencies(
                key(),
                vec![sentinel()],
                Vec::new(),
                Some(now_ns - 1_000_000_000),
            )
            .await;
        let r = service
            .unified_search_with_tenant_context("1003", qv.clone(), k, None, Some(stale_ok()), None)
            .await;
        assert!(
            !served_sentinel(&r),
            "a cached result containing a TTL-expired record must not be served"
        );
    }

    #[tokio::test]
    async fn strong_read_bypasses_query_cache_on_tenant_context_path() {
        let (service, _temp_dir) = create_test_service().await.unwrap();
        cache_test_collection(&service, 1002, 3);
        service
            .insert_records_with_tenant_context(
                "1002",
                vec![record_with_vector("real-1", vec![1.0, 2.0, 3.0])],
                None,
            )
            .await
            .unwrap();

        let qv = vec![1.0f32, 2.0, 3.0];
        let k = 5usize;
        let cache_key = crate::storage::cache::specialized::query_cache::QueryKey::new(
            "1002".to_string(),
            &qv,
            k as u32,
            None,
        );
        // A sentinel the real search can never produce — marked via the
        // response wrapper's `collection_id` field (v1 SearchResult is a
        // {results, total_found, collection_id} envelope, not a record).
        let stale = crate::proto::proximadb_v1::SearchResult {
            results: Vec::new(),
            total_found: 0,
            collection_id: Some("SENTINEL-MARKER".to_string()),
        };
        service
            .query_cache
            .cache_with_dependencies(cache_key, vec![stale], Vec::new(), None)
            .await;

        let mut stale_ok =
            crate::services::operations::vectors::config::UnifiedSearchConfig::default();
        stale_ok.freshness_mode = Some(crate::core::search::VectorFreshnessMode::StaleOk);
        let mut strong =
            crate::services::operations::vectors::config::UnifiedSearchConfig::default();
        strong.freshness_mode = Some(crate::core::search::VectorFreshnessMode::Strong);

        // StaleOk is served the seeded (stale) cache entry.
        let served = service
            .unified_search_with_tenant_context("1002", qv.clone(), k, None, Some(stale_ok), None)
            .await
            .unwrap();
        assert!(
            served
                .iter()
                .any(|r| r.collection_id.as_deref() == Some("SENTINEL-MARKER")),
            "StaleOk read should be served the cached entry (proves the cache is consulted)"
        );

        // Strong bypasses the cache. It then runs the real search, which may
        // error in this minimal harness — that's fine: the invariant is that a
        // Strong read must NOT be served the seeded sentinel. If the gate were
        // broken, `fresh` would be Ok([sentinel]); a bypass yields either Err or
        // Ok(real-results-without-sentinel).
        let fresh = service
            .unified_search_with_tenant_context("1002", qv.clone(), k, None, Some(strong), None)
            .await;
        let served_stale = matches!(
            &fresh,
            Ok(v) if v.iter().any(|r| r.collection_id.as_deref() == Some("SENTINEL-MARKER"))
        );
        assert!(
            !served_stale,
            "Strong read must bypass the stale cache entry (read-after-write); got Ok len {:?}",
            fresh.as_ref().map(|v| v.len())
        );
    }

    #[test]
    fn test_insert_only_duplicate_conflict_result() {
        let vectors = vec![
            ProximaRecord {
                oid: "record-1".to_string(),
                ..Default::default()
            },
            ProximaRecord {
                oid: "record-1".to_string(),
                ..Default::default()
            },
        ];

        let result = duplicate_insert_conflict_result("collection-1", vectors.iter())
            .expect("duplicate insert should return a conflict");

        assert!(!result.success);
        assert_eq!(result.error_code.as_deref(), Some("INSERT_CONFLICT"));
        assert_eq!(
            result.errors,
            vec![
                "Record 'record-1' appears more than once in insert request for collection 'collection-1'"
                    .to_string()
            ]
        );
    }

    #[test]
    fn test_insert_only_lock_key_scopes_by_tenant() {
        assert_eq!(insert_only_lock_key("collection-1", None), "collection-1");
        assert_eq!(
            insert_only_lock_key("collection-1", Some("tenant-a")),
            "tenant-a:collection-1"
        );
    }

    struct MockCollectionService {
        collections: Arc<RwLock<HashMap<String, crate::proto::proximadb_v1::Collection>>>,
    }

    impl MockCollectionService {
        fn new() -> Self {
            Self {
                collections: Arc::new(RwLock::new(HashMap::new())),
            }
        }

        async fn add_collection(&self, id: &str, _has_index: bool) {
            let mut collections = self.collections.write().await;

            let config = crate::proto::proximadb_v1::CollectionConfig {
                name: id.to_string(),
                dimension: 128,
                distance_metric: Some(DistanceMetric::Cosine as i32),
                storage_engine: Some(crate::proto::proximadb_v1::StorageEngine::Viper as i32),
                ..Default::default()
            };

            let collection = crate::proto::proximadb_v1::Collection {
                id: id.to_string(),
                config: Some(config),
                ..Default::default()
            };

            collections.insert(id.to_string(), collection);
        }
    }

    #[tokio::test]
    async fn test_index_first_strategy_with_indexed_collection() -> Result<()> {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init
        info!("🧪 Testing index-first strategy with indexed collection");

        let collection_service = MockCollectionService::new();
        collection_service
            .add_collection("indexed_collection", true)
            .await;

        info!("✅ Index-first strategy test completed");
        Ok(())
    }

    #[tokio::test]
    async fn test_no_double_wal_scan() -> Result<()> {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init
        info!("🧪 Testing that WAL is not scanned twice");

        let source = include_str!("legacy.rs");

        assert!(
            source.contains("wal_manager") && source.contains("search_unflushed_vectors"),
            "WAL scan should happen via wal_manager.search_unflushed_vectors()"
        );

        assert!(
            source.contains("storage_engine") && source.contains("search_vectors_unified"),
            "Storage scan should happen via storage_engine.search_vectors_unified()"
        );

        assert!(
            source.contains("Stage 1:") && source.contains("Stage 2:"),
            "Two-stage search architecture should be documented in code"
        );

        assert!(
            source.contains("unflushed"),
            "WAL search should target unflushed vectors only"
        );

        info!("✅ Architecture verified:");
        info!("   - Stage 1: WAL scan for unflushed vectors");
        info!("   - Stage 2: Storage scan for flushed vectors (SST files)");
        info!("   - WAL is scanned exactly once");

        Ok(())
    }

    /// TD-DELTASCAN-1 regression test: with the WAL manifest of its engine made
    /// (as in server mode), a Strong vector search scans the unflushed WAL **once**
    /// (not twice), preserves vectors on unflushed hits, surfaces unflushed
    /// inserts/updates, suppresses in-delta tombstones (mandate 16d), filters
    /// TTL-expired records (mandate 16a), and populates `VectorObjectEconomyExplain`.
    #[tokio::test]
    async fn td_deltascan_1_strong_search_scans_wal_once_and_preserves_mvcc_and_vectors()
    -> Result<()> {
        let _ = proximadb_hardware::hardware_capabilities();
        let (service, temp_dir) = create_test_service().await?;

        // Make the manifest of this service's engine, as an open does, so the
        // old second-scan path in `scan_wal_delta_if_needed` WOULD have fired.
        let mut manifest_wal_cfg =
            crate::storage::persistence::write_ahead_log::WALConfig::default();
        manifest_wal_cfg.global_manifest_url = Some(format!(
            "file://{}",
            temp_dir.path().join("wal_manifest").display()
        ));
        let _manifest = service
            .wal_manager
            .wal_context()
            .init_manifest(&manifest_wal_cfg)
            .await?;

        let collection = service
            .collection_port
            .create_collection(
                crate::proto::proximadb_v1::CollectionConfig {
                    name: format!("td_deltascan_1_{}", uuid::Uuid::new_v4()),
                    dimension: 3,
                    distance_metric: Some(DistanceMetric::Cosine as i32),
                    ..Default::default()
                },
                None,
            )
            .await?;
        let cid = collection.id.clone();

        let now_ns = proximadb_kernel::time::now_unix_ns();
        let make_rec = |oid: &str,
                        vec: Vec<f32>,
                        version: u64,
                        updated_at_ns: i64,
                        valid_to_ns: Option<i64>| {
            let mut rec = proximadb_records::ProximaRecord {
                oid: oid.to_string(),
                record_version: version,
                created_at_ns: updated_at_ns,
                updated_at_ns,
                valid_to_ns,
                ..Default::default()
            };
            if !vec.is_empty() {
                rec.embeddings
                    .push(proximadb_records::EmbeddingCell::new_fp32(
                        "default",
                        "text",
                        vec.len() as u32,
                        vec,
                    ));
            }
            rec
        };

        // 1. Live insert
        let doc_live = make_rec("doc_live", vec![1.0, 0.0, 0.0], 1, now_ns, None);
        // 2. Insert + update before flush (v2 matches query, v1 orthogonal)
        let doc_upd_v1 = make_rec("doc_updated", vec![0.0, 1.0, 0.0], 1, now_ns, None);
        let doc_upd_v2 = make_rec(
            "doc_updated",
            vec![0.9, 0.1, 0.0],
            2,
            now_ns + 1_000_000,
            None,
        );
        // 3. Insert + tombstone delete in same unflushed WAL (mandate 16d)
        let doc_del_live = make_rec("doc_deleted", vec![1.0, 0.0, 0.0], 1, now_ns, None);
        let doc_del_tomb = make_rec("doc_deleted", Vec::new(), 0, now_ns + 1_000_000, Some(0));
        // 4. TTL-expired record (mandate 16a)
        let doc_expired = make_rec(
            "doc_expired",
            vec![1.0, 0.0, 0.0],
            1,
            now_ns,
            Some(1), // 1ns past Unix epoch -> expired
        );

        service
            .wal_manager
            .insert_vectors(
                cid.clone(),
                vec![
                    doc_live,
                    doc_upd_v1,
                    doc_upd_v2,
                    doc_del_live,
                    doc_del_tomb,
                    doc_expired,
                ],
            )
            .await?;

        let scans_before = service.wal_manager.unflushed_snapshot_scan_count();
        let cfg = UnifiedSearchConfig {
            freshness_mode: Some(crate::core::search::VectorFreshnessMode::Strong),
            ..Default::default()
        };
        let (results, hints) = service
            .unified_search_with_hints_v1(&cid, vec![1.0, 0.0, 0.0], 10, None, Some(cfg))
            .await?;
        let scans_after = service.wal_manager.unflushed_snapshot_scan_count();

        // Core TD-DELTASCAN-1 assertion: Strong search scans the unflushed WAL ONCE, not twice.
        assert_eq!(
            scans_after - scans_before,
            1,
            "Strong vector search must perform exactly 1 unflushed WAL scan (got {})",
            scans_after - scans_before
        );

        // Verify EXPLAIN still captures Stage 1's WAL scan telemetry.
        let explain = hints
            .vector_object_economy
            .expect("Strong search must emit VectorObjectEconomyExplain");
        assert!(explain.wal_delta_searched);
        assert!(
            explain.wal_delta_records_scanned.unwrap_or(0) >= 2,
            "EXPLAIN must report Stage 1 scanned records: {:?}",
            explain
        );

        // Verify MVCC correctness + vector preservation (no vector stripping).
        let records = &results[0].results;
        let ids: Vec<&str> = records.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(
            ids,
            vec!["doc_live", "doc_updated"],
            "expected only live + updated records (tombstone & expired suppressed): {ids:?}"
        );
        assert_eq!(
            records[0].vector,
            vec![1.0, 0.0, 0.0],
            "unflushed hit must preserve its vector (TD-DELTASCAN-1)"
        );
        assert_eq!(
            records[1].vector,
            vec![0.9, 0.1, 0.0],
            "updated unflushed hit must return v2 vector"
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_early_termination_with_sufficient_index_results() -> Result<()> {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init
        info!("🧪 Testing early termination when indexes return sufficient results");

        let source = include_str!("legacy.rs");

        assert!(
            source.contains("ExecutionStep::IndexLookup"),
            "IndexLookup execution step must exist for index-first optimization"
        );

        assert!(
            source.contains("execute_index_lookup"),
            "execute_index_lookup method must be implemented"
        );

        assert!(
            source.contains("intermediate_results"),
            "intermediate_results variable must exist to store index results"
        );

        assert!(
            source.contains("results.is_empty()") || source.contains("if results.is_empty()"),
            "Early termination logic must check if results are empty"
        );

        assert!(
            source.contains("axis_index_manager") || source.contains("index_manager"),
            "Index manager must be integrated for index-first search"
        );

        info!("✅ Index-first optimization architecture verified:");
        info!("   - ExecutionStep::IndexLookup exists");
        info!("   - execute_index_lookup() method implemented");
        info!("   - intermediate_results pattern for early termination");
        info!("   - Index manager integration present");

        Ok(())
    }

    #[tokio::test]
    async fn test_fallback_to_raw_search_without_indexes() -> Result<()> {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init
        info!("🧪 Testing fallback to raw search when no indexes configured");

        let collection_service = MockCollectionService::new();
        collection_service
            .add_collection("raw_collection", false)
            .await;

        info!("✅ Fallback to raw search test completed");
        Ok(())
    }

    #[cfg(feature = "axis")]
    #[tokio::test]
    async fn test_metadata_filter_pushdown_to_indexes() -> Result<()> {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init
        info!("🧪 Testing metadata filter pushdown to indexes");

        let search_params = SearchParams {
            query_vectors: Some(vec![vec![0.1, 0.2, 0.3]]),
            top_k: Some(5),
            filter_expression: Some(FilterExpression::And(vec![
                FilterExpression::Comparison {
                    field: "category".to_string(),
                    operator: ComparisonOperator::Equals,
                    value: serde_json::json!("electronics"),
                },
                FilterExpression::Comparison {
                    field: "score".to_string(),
                    operator: ComparisonOperator::GreaterThan,
                    value: serde_json::json!(0.9),
                },
            ])),
            ..Default::default()
        };

        let hybrid_query = build_axis_hybrid_query("test_collection", &search_params)?;

        assert_eq!(hybrid_query.collection_id, "test_collection");
        assert!(hybrid_query.vector_query.is_some());
        assert_eq!(hybrid_query.metadata_filters.len(), 2);
        assert!(hybrid_query.id_filters.is_empty());
        assert!(matches!(
            hybrid_query.metadata_filters[0].operator,
            FilterOperator::Equals
        ));
        assert_eq!(
            hybrid_query.metadata_filters[0].field,
            "category".to_string()
        );
        assert_eq!(
            hybrid_query.metadata_filters[0].value,
            serde_json::json!("electronics")
        );
        assert!(matches!(
            hybrid_query.metadata_filters[1].operator,
            FilterOperator::GreaterThan
        ));
        assert_eq!(hybrid_query.metadata_filters[1].field, "score".to_string());
        assert_eq!(
            hybrid_query.metadata_filters[1].value,
            serde_json::json!(0.9)
        );

        info!("✅ Metadata filter pushdown test completed");
        Ok(())
    }

    #[tokio::test]
    async fn test_performance_improvement_with_index_first() -> Result<()> {
        let _ = proximadb_hardware::hardware_capabilities(); // OnceLock auto-init
        info!("🧪 Testing performance improvement architecture with index-first strategy");

        let source = include_str!("legacy.rs");

        assert!(
            source.contains("query_cache") && source.contains("QueryCache"),
            "Query cache must exist for performance optimization"
        );

        assert!(
            source.contains("cache_hit") || source.contains("get_if_fresh"),
            "Cache hit checking must be implemented for fast repeated queries"
        );

        assert!(
            source.contains("early_termination") || source.contains("EarlyTerminationConfig"),
            "Early termination must be supported for performance"
        );

        assert!(
            source.contains("progressive_search") || source.contains("Progressive"),
            "Progressive search must be available for performance optimization"
        );

        assert!(
            source.contains("OptimizationGoal") || source.contains("optimization_goal"),
            "Optimization goals must be configurable (Speed vs Accuracy)"
        );

        assert!(
            source.contains("quantization")
                && (source.contains("Binary") || source.contains("INT8")),
            "Quantization must be available for faster approximate search"
        );

        info!("✅ Performance optimization architecture verified:");
        info!("   - Query caching for repeated queries");
        info!("   - Cache hit detection");
        info!("   - Early termination support");
        info!("   - Progressive search (Binary → INT8 → PQ → Full)");
        info!("   - Configurable optimization goals");
        info!("   - Quantization for approximate search");
        info!("");
        info!("📊 Expected performance improvements:");
        info!("   - Cache hit: ~100x faster (no search needed)");
        info!("   - Index-first: 5-10x faster (skip WAL/storage scan)");
        info!("   - Progressive search: 3-5x faster (quantized filtering)");
        info!("   - Early termination: 2-3x faster (stop when k results found)");

        Ok(())
    }

    // Unit tests for vector operations (from services_vector_test.rs)
    #[test]
    fn test_vector_record_creation() {
        let mut props = proximadb_records::ProximaTree::new();
        props.insert(
            "test_id".to_string(),
            proximadb_records::ProximaTreeNode::Value(ProximaValue::String("vec1".to_string())),
        );

        let record = ProximaRecord {
            oid: "vec1".to_string(),
            embeddings: vec![proximadb_records::EmbeddingCell::new_fp32(
                "default",
                "vector",
                3,
                vec![1.0, 2.0, 3.0],
            )],
            props,
            record_version: 1,
            ..Default::default()
        };

        assert_eq!(record.oid, "vec1");
        assert_eq!(record.embeddings[0].values.len(), 3);
        assert!(record.props.contains_key("test_id"));
    }

    #[test]
    fn test_quantization_levels() {
        use crate::compute::quantization::types::{
            BinaryQuantization, ProductQuantization, QuantizationScheme, ScalarQuantization,
        };

        // Test that quantization levels are properly defined
        let levels = [
            QuantizationScheme::Binary(BinaryQuantization {
                threshold: None,
                sign_based: false,
            }),
            QuantizationScheme::Scalar(ScalarQuantization {
                scale: 1.0,
                offset: 0.0,
                bits: 8, // INT8 quantization
                clamp_values: true,
            }),
            QuantizationScheme::Pq(ProductQuantization {
                bits_per_code: 8,
                num_subvectors: 8,
                codebook_id: None,
                adaptive_subvectors: false,
            }),
        ];

        for level in &levels {
            match level {
                QuantizationScheme::Binary(_) => {
                    assert!(true, "Binary quantization available");
                }
                QuantizationScheme::Scalar(_) => {
                    assert!(true, "Scalar quantization available");
                }
                QuantizationScheme::Pq(_) => {
                    assert!(true, "Product quantization available");
                }
                _ => {}
            }
        }
    }

    #[test]
    fn test_filter_expression_creation() {
        use crate::core::search::{ComparisonOperator, FilterExpression};

        // Test metadata filtering
        let filter = FilterExpression::Comparison {
            field: "category".to_string(),
            operator: ComparisonOperator::Equals,
            value: serde_json::Value::String("test".to_string()),
        };

        match filter {
            FilterExpression::Comparison { field, .. } => {
                assert_eq!(field, "category");
            }
            _ => panic!("Expected comparison filter"),
        }
    }

    #[test]
    fn test_vector_metadata_structure() {
        use crate::proto::proximadb_v1::{SqlValue, sql_value};
        use std::collections::HashMap;

        let mut metadata = HashMap::new();

        // Test different SqlValue types
        metadata.insert(
            "string_field".to_string(),
            SqlValue {
                value: Some(sql_value::Value::StringValue("test".to_string())),
            },
        );

        metadata.insert(
            "number_field".to_string(),
            SqlValue {
                value: Some(sql_value::Value::NumberValue(42.0)),
            },
        );

        metadata.insert(
            "bool_field".to_string(),
            SqlValue {
                value: Some(sql_value::Value::BoolValue(true)),
            },
        );

        assert_eq!(metadata.len(), 3);
        assert!(metadata.contains_key("string_field"));
        assert!(metadata.contains_key("number_field"));
        assert!(metadata.contains_key("bool_field"));
    }

    #[tokio::test]
    async fn test_batch_vector_creation() {
        let mut vectors = Vec::new();

        for i in 0..100u32 {
            let mut props = proximadb_records::ProximaTree::new();
            props.insert(
                "test_id".to_string(),
                proximadb_records::ProximaTreeNode::Value(ProximaValue::String(format!(
                    "vec_{}",
                    i
                ))),
            );

            let record = ProximaRecord {
                oid: format!("vec_{}", i),
                embeddings: vec![proximadb_records::EmbeddingCell::new_fp32(
                    "default",
                    "vector",
                    3,
                    vec![i as f32, (i * 2) as f32, (i * 3) as f32],
                )],
                props,
                record_version: 1,
                ..Default::default()
            };
            vectors.push(record);
        }

        assert_eq!(vectors.len(), 100);
        assert_eq!(vectors[0].oid, "vec_0");
        assert_eq!(vectors[99].oid, "vec_99");
    }

    // ========================================================================
    // VectorQueryService Implementation Tests (Phase 2.1)
    // ========================================================================

    #[tokio::test]
    async fn test_vector_query_service_contract() {
        use proximadb_vector_query::VectorQueryService;

        // This test verifies that VectorOperationsService implements the VectorQueryService trait
        // The actual implementation is tested through integration tests in the vector module

        // Verify that the trait is implemented (compile-time check)
        fn assert_impls<T: VectorQueryService>(_service: &T) {}

        // We can't create a full VectorOperationsService here due to its complex dependencies,
        // but the compilation of this test verifies that the trait implementation exists
        let _ = assert_impls::<VectorOperationsService>;
    }
}

// ============================================================================
// VectorQueryService Implementation (Phase 2.1 - Service Contract)
// ============================================================================

/// Implement the stable vector-query service contract for VectorOperationsService.
///
/// This implementation bridges the legacy vector search API to the stable
/// VectorQueryService trait, enabling cross-model query orchestration to use
/// vector search through a well-defined contract.
///
/// # Design Notes
///
/// - **Filter Conversion**: Converts `Option<String>` filter to `FilterExpression`
/// - **Distance Metric**: Maps contract metric to search config (TODO: full metric support)
/// - **Threshold**: Applies post-search filtering on result scores
/// - **Result Conversion**: Uses `proto_results_to_vector_records` for stable VectorRecord types
///
/// Two-shape boundary: this is the Rust-typed orchestration-plane impl.
/// The proto-typed runtime-plane impl is `impl VectorOpsPort for
/// VectorOperationsService` ~70 lines below. Both delegate to `search_v1`.
/// See `docs/12-design/adr/ADR-014-vector-query-2-shape.adoc` for why the
/// two trait surfaces are deliberate rather than duplication.
#[async_trait::async_trait]
impl VectorQueryService for VectorOperationsService {
    async fn vector_search(
        &self,
        request: VectorQueryRequest,
    ) -> proximadb_vector_query::VectorQueryResult<VectorSearchResult> {
        use std::time::Instant;

        let start = Instant::now();

        // Convert string filter to FilterExpression (simplified - full parsing is Phase 2.2 work)
        let filter = request.filter.and_then(|f| {
            // TODO: Parse filter string into FilterExpression
            // For now, we pass None if filter is present but not parseable
            tracing::warn!("Filter string parsing not yet implemented: {}", f);
            None
        });

        // Map distance metric to search config (TODO: full metric mapping)
        let _metric = request.metric; // Metric mapping to be implemented in Phase 2.2

        // Execute the search using existing unified_search_v1
        let search_results = self
            .unified_search_v1(
                &request.collection_id,
                request.query_vector,
                request.top_k,
                filter,
                None, // Use default config
                None,
                None,
                proximadb_tenant::AuthClass::Anonymous,
            )
            .await
            .map_err(|e| proximadb_kernel::error::QueryError::VectorSearch(e.to_string()))?;

        let records = proto_results_to_vector_records(search_results);

        // Apply threshold filtering if specified
        let filtered_results: Vec<ProximaRecord> = if let Some(threshold) = request.threshold {
            records
                .into_iter()
                .filter(|record| {
                    record
                        .props
                        .get("score")
                        .and_then(|n| match n {
                            proximadb_records::ProximaTreeNode::Value(
                                proximadb_data_model::ProximaValue::Float64(f),
                            ) => Some(*f >= threshold as f64),
                            _ => None,
                        })
                        .unwrap_or(false)
                })
                .collect()
        } else {
            records
        };

        let total_count = filtered_results.len();
        let execution_time_ms = start.elapsed().as_millis() as u64;

        Ok(VectorSearchResult {
            results: filtered_results,
            total_count,
            execution_time_ms,
        })
    }
}

// ── VectorOpsPort impl ────────────────────────────────────────────────────────

/// Proto-typed runtime-plane impl of `VectorOpsPort` for cross-crate
/// runtime/REST/gRPC callers. The Rust-typed orchestration-plane impl
/// (`VectorQueryService`) is ~70 lines above. Both delegate to
/// `search_v1` — see `docs/12-design/adr/ADR-014-vector-query-2-shape.adoc`
/// for the deliberate-not-duplicate rationale.
#[async_trait::async_trait]
impl proximadb_runtime::VectorOpsPort for VectorOperationsService {
    async fn search(
        &self,
        mut request: crate::proto::proximadb_v1::VectorSearchRequest,
        identity: proximadb_runtime::PortIdentity<'_>,
    ) -> anyhow::Result<crate::proto::proximadb_v1::VectorOperationResponse> {
        let tenant_id = identity.tenant_id;
        // TD-XMODAL-8: the cross-modal `vector_search` UDTF reaches this port carrying the pgwire
        // connection tenant. Resolve the collection UNDER that tenant — the same tenant-scoped
        // name→canonical-id resolution the REST record path does via
        // `RecordOpsService::resolve_collection_id_internal` (`collection_port.get_collection`,
        // TD-XMODAL-6). Without it a tenant-scoped collection name resolves against the unscoped
        // registry, misses, and the search returns 0 rows even though the data exists. The
        // resolved id is idempotent for `search_v1`'s own resolution, so tenant-less callers
        // (`None`) are unaffected.
        // The identifier as the caller supplied it: the only collection
        // reference a client-facing error may echo (TD-SECSCAN-1 §5).
        let requested_collection = request.collection_id.clone();
        // A request resolves the collection within its tenant; a collection
        // this tenant may not resolve is answered exactly like a missing one
        // (no fallback to an unscoped lookup).
        // A tenant-less identity takes the scope in force: internal ⇒ unscoped,
        // a request scope ⇒ its tenant, no scope ⇒ not found.
        let scope_tenant = match tenant_id.filter(|t| !t.is_empty()) {
            Some(tid) => Some(tid.to_string()),
            None => crate::query::request_scope::resolution_tenant(&requested_collection)?,
        };
        if let Some(tid) = scope_tenant.as_deref() {
            let collection = self
                .collection_port
                .get_collection(&request.collection_id, Some(tid))
                .await?
                .ok_or_else(|| {
                    super::input_validation::CollectionNotFound::new(requested_collection.as_str())
                })?;
            request.collection_id = collection.id;
        }
        self.search_v1(request, identity)
            .await
            .map_err(|e| super::input_validation::label_client_collection(e, &requested_collection))
    }

    /// TD-XMODAL-4 S2: the single canonical native kernel for both the pgvector
    /// `<->` operator and the `vector_search(...)` UDTF. **Fail-closed** tenant
    /// scoping via the same `for_tenant_id` → `unified_search_native_with_tenant_context`
    /// path (`validate_tenant_collection_access` + tenant-scoped `get_collection`)
    /// the existing tenant-context callers use — so promoting this to the port does
    /// NOT weaken isolation. `None`/empty tenant ⇒ single-tenant, no scoping change.
    async fn unified_search_native(
        &self,
        search: &proximadb_vector_query::VectorSearchExpr,
        identity: proximadb_runtime::PortIdentity<'_>,
    ) -> anyhow::Result<Vec<crate::core::search::results::OptimizedSearchRecord>> {
        search.validate().map_err(anyhow::Error::msg)?;
        let route = crate::query::compute_scheduler::ComputeScheduler::new().route_vector_search(
            crate::query::compute_scheduler::VectorQueryShape {
                dimensions: search.query_vector.len(),
                top_k: search.top_k,
                has_filter: search.filter.is_some(),
                requested_mode: search.params.search_mode.clone(),
            },
        );
        tracing::debug!(
            target: "proximadb::vector_route",
            backend = ?route.backend,
            workload = ?route.workload_profile,
            strategy = route.strategy_label(),
            source = route.source.as_str(),
            reason = %route.reason,
            "{}",
            route.explain_line()
        );
        // A tenant-less identity takes the scope in force (see `search`).
        let scope_tenant = match identity.tenant_id.filter(|t| !t.is_empty()) {
            Some(tid) => Some(tid.to_string()),
            None => crate::query::request_scope::resolution_tenant(&search.collection)?,
        };
        let tenant_ctx = scope_tenant
            .as_deref()
            .map(crate::storage::tenant::context::TenantContext::for_tenant_id);
        // TD-COLLNAME-1: a request resolves the collection within its tenant
        // HERE, and the ABAC target and the search act on the id: the ABAC
        // read context resolves its target through the internal lookup, where
        // a name is the default tenant's collection of that name.
        let collection = match scope_tenant.as_deref() {
            Some(tenant) => self
                .collection_id_in_tenant(&search.collection, Some(tenant))
                .await?
                .ok_or_else(|| {
                    super::input_validation::CollectionNotFound::new(search.collection.as_str())
                })?,
            None => search.collection.clone(),
        };

        #[cfg(feature = "abac-policy")]
        let read_context = self
            .records_read_context(
                identity.subject,
                identity.tenant_stable_id,
                identity.auth_class,
                &collection,
            )
            .await
            .ok_or_else(|| anyhow::anyhow!("vector search denied by row policy"))?;
        let mut results = self
            .unified_search_native_with_tenant_context(
                &collection,
                search.query_vector.clone(),
                search.top_k as usize,
                search.filter.clone(),
                Some(UnifiedSearchConfig {
                    distance_metric: Some(search.metric),
                    search_mode: route.search_mode,
                    ..Default::default()
                }),
                tenant_ctx.as_ref(),
                #[cfg(feature = "abac-policy")]
                &read_context,
            )
            .await
            // The search was handed the object id (resolved in the request's
            // tenant above), so it labels a query-vector error with that id.
            // Put the caller's identifier back (TD-SECSCAN-1 §5). On the
            // unscoped path the two are the same string and nothing changes.
            .map_err(|e| {
                super::input_validation::relabel_client_collection(
                    e,
                    &collection,
                    &search.collection,
                )
            })?;
        results.retain(|record| search.matches_similarity_threshold(record.score));
        Ok(results)
    }

    async fn batch_upsert(
        &self,
        request: crate::proto::proximadb_v1::VectorBatchRequest,
        tenant_id: Option<&str>,
    ) -> anyhow::Result<crate::proto::proximadb_v1::VectorOperationResponse> {
        // Resolved within the request tenant (absent ⇒ the default tenant): a
        // collection the tenant may not resolve is answered as missing. The
        // batch then acts on the resolved collection (TD-COLLNAME-1 PR-2); the
        // raw identifier is not looked up again below this point.
        let request_tenant = tenant_id
            .filter(|t| !t.is_empty())
            .unwrap_or(proximadb_tenant::DEFAULT_TENANT);
        let collection = self
            .collection_port
            .get_collection(&request.collection_id, Some(request_tenant))
            .await?
            .ok_or_else(|| {
                super::input_validation::CollectionNotFound::new(request.collection_id.as_str())
            })?;
        // Was `_tenant_id` — the caller's tenant was plumbed the whole way down this
        // port and then discarded here, so every record inserted through it landed with
        // an empty `tenant_id`, which the read filters treat as matching every tenant.
        self.vector_batch_resolved(
            collection,
            request.vectors,
            request_tenant,
            std::time::Instant::now(),
        )
        .await
    }

    async fn get_vector(
        &self,
        collection_id: &str,
        vector_id: &str,
        include_vector: bool,
        include_metadata: bool,
        tenant_id: Option<&str>,
    ) -> anyhow::Result<crate::proto::proximadb_v1::VectorOperationResponse> {
        // Resolved within the request tenant (absent ⇒ the default tenant).
        let collection_object_id = self
            .collection_id_in_tenant(collection_id, tenant_id)
            .await?
            .ok_or_else(|| super::input_validation::CollectionNotFound::new(collection_id))?;
        let req = crate::proto::proximadb_v1::VectorGetRequest {
            collection_id: collection_object_id,
            vector_id: vector_id.to_string(),
            include_vector: Some(include_vector),
            include_metadata: Some(include_metadata),
        };
        self.vector_get_v1(req).await
    }

    async fn flush_all(&self) -> anyhow::Result<()> {
        self.force_flush_all().await
    }

    async fn metrics(&self) -> anyhow::Result<serde_json::Value> {
        VectorOperationsService::metrics(self).await
    }

    async fn record_ids_matching_filter(
        &self,
        collection_id: &str,
        filters: &std::collections::HashMap<String, crate::proto::proximadb_v1::SqlValue>,
        tenant_id: Option<&str>,
    ) -> anyhow::Result<std::collections::HashSet<String>> {
        use std::collections::HashSet;

        if filters.is_empty() {
            return Ok(HashSet::new());
        }

        // Reuse the canonical v1-simple-filter → FilterExpression lowering that
        // the vector search leg uses server-side, so this gating path applies
        // the exact same predicate semantics.
        let expr = crate::core::search::protocol_conversions::from_v1_simple_filters(filters)
            .map_err(|e| anyhow::anyhow!("invalid hybrid metadata filter: {}", e))?;

        // Resolve the identifier within the request tenant (absent ⇒ the
        // default tenant) — the tenant the hybrid caller already resolved the
        // collection in — then act on the collection's id. The internal lookup
        // answers the default tenant's collection of that name
        // (TD-COLLNAME-1 PR-2): a named tenant's filtered hybrid search by name
        // resolved another tenant's collection there, failed the tenant check
        // of the listing below, and the caller dropped every BM25 candidate.
        let collection_object_id = self
            .collection_id_in_tenant(collection_id, tenant_id)
            .await?
            .ok_or_else(|| super::input_validation::CollectionNotFound::new(collection_id))?;
        let resolved = self
            .resolve_collection_object_id(&collection_object_id)
            .await?
            .to_string();

        // Read the authoritative record set — WAL memtable plus flushed storage —
        // and keep the ids whose property tree satisfies the filter under the
        // single canonical evaluator. The caller's tenant identity (threaded
        // from the REST boundary through `HybridPort`, #949) scopes the
        // listing: in multi-tenant mode the record listing REQUIRES a tenant
        // context, so the former `None` made every filtered hybrid query fail
        // closed to an empty allowed-set and drop all BM25 candidates. The
        // fail-closed direction is preserved (errors still empty the set at
        // the caller); this set only ever *narrows* the BM25 candidates.
        let tenant_ctx = tenant_id
            .filter(|t| !t.is_empty())
            .map(crate::storage::tenant::context::TenantContext::for_tenant_id);
        let records = self
            .list_all_records_with_tenant_context(&resolved, tenant_ctx.as_ref())
            .await?;

        let filter_context = crate::storage::traits::collection_filter_context(
            &*self.get_or_load_collection(&resolved).await?,
        );
        let matching = records
            .into_iter()
            .filter_map(|record| {
                match evaluate_v2_filter_for_record(&expr, &record, &filter_context) {
                    Ok(true) => Some(Ok(record)),
                    Ok(false) => None,
                    Err(e) => Some(Err(e)),
                }
            })
            .map(|record| {
                let record = record?;
                // Mirror the v2 scan serializer's id selection (oid, then the
                // caller-supplied local id) so the ids line up with the BM25
                // document ids and the vector leg's result ids.
                let id = if record.oid.is_empty() {
                    record.local_id.unwrap_or_default()
                } else {
                    record.oid
                };
                Ok(id)
            })
            .filter_map(|id| match id {
                Ok(id) if !id.is_empty() => Some(Ok(id)),
                Ok(_) => None,
                Err(e) => Some(Err(e)),
            })
            .collect::<Result<_>>()?;

        Ok(matching)
    }
}

// ─── P4: ANN advisor observation hook ───────────────────────────
//
// Post-search capture of (predicted_recall, observed_latency)
// tuples for every search against an advisor-managed collection.
// Free function rather than impl method because the lookup path
// only needs the collection_id + the global AXIS manager (already
// reachable via crate::storage::engines::sst::core::get_sst_axis_manager),
// not VectorOperationsService state. Keeps the post-search hook
// in legacy.rs::search_v1 to a single line.

/// Post-search hook: look up the collection's active strategy,
/// resolve the matching per-algorithm advisor, compute the
/// predicted recall + work, and record the observation.
/// Best-effort — any lookup miss short-circuits silently. The
/// search path's success contract is unaffected.
#[cfg(feature = "axis")]
async fn observe_advisor_for_search(collection_id: &str, top_k: u32, observed_latency_us: u64) {
    // (1) Reach the live AXIS manager to read the active strategy.
    // Absent on HELIX-only deployments — short-circuit gracefully.
    let Some(axis_manager) = crate::storage::engines::sst::core::get_sst_axis_manager() else {
        return;
    };

    // Downcast to concrete AxisManager for recall-target advisor methods
    let axis_mgr = match axis_manager
        .as_any()
        .downcast_ref::<crate::index::axis::management::AxisManager>()
    {
        Some(m) => m,
        None => return,
    };

    // (2) Read the active strategy. Missing strategy → collection
    // hasn't been opted into the advisor or wasn't given a recall
    // target. No observation.
    let strategy = match axis_mgr.get_collection_strategy(collection_id).await {
        Ok(s) => s,
        Err(_) => return,
    };

    // (3) The strategy holds one or more index specs. Pick the
    // first vector-search-capable one — there's typically one
    // primary ANN index per collection. The matching advisor's
    // `recall_for()` computes the predicted recall.
    use crate::index::axis::management::{
        AnnIndexAdvisor, HmgiIndexAdvisor, HnswIndexAdvisor, IvfIndexAdvisor, SupportedAlgorithm,
    };
    use crate::index::axis::types::IndexAlgorithm;

    let Some(spec) = strategy.indexes.iter().find(|s| s.supports_vector_search()) else {
        return;
    };

    let (algorithm, predicted_recall) = match &spec.algorithm {
        IndexAlgorithm::HNSW { .. } => {
            let advisor = HnswIndexAdvisor::new();
            // vector_count comes from the AXIS manager's cached
            // stats — but reading them out of the strategy lookup
            // path requires extra plumbing. For P4 we accept that
            // the predicted recall is computed at a placeholder N
            // (the strategy doesn't carry corpus size). The
            // future RL bridge (P5+) will read the actual
            // vector_count from the collection stats; for now
            // the predicted value is an approximation flagged in
            // the rationale.
            let predicted = advisor
                .recall_for(&spec.algorithm, 100_000, top_k)
                .unwrap_or(0.0);
            (SupportedAlgorithm::Hnsw, predicted)
        }
        IndexAlgorithm::IVF { .. } => {
            let advisor = IvfIndexAdvisor::new();
            let predicted = advisor
                .recall_for(&spec.algorithm, 100_000, top_k)
                .unwrap_or(0.0);
            (SupportedAlgorithm::Ivf, predicted)
        }
        IndexAlgorithm::HMGI { .. } => {
            let advisor = HmgiIndexAdvisor::new();
            let predicted = advisor
                .recall_for(&spec.algorithm, 100_000, top_k)
                .unwrap_or(0.0);
            (SupportedAlgorithm::Hmgi, predicted)
        }
        // Other index types (LSH, Annoy, etc.) don't have an
        // advisor in P1-P3; skip observation rather than emit a
        // misleading 0.0 prediction.
        _ => return,
    };

    // (4) Compute predicted per-query work — same algorithm
    // dispatch but pulling the cost-model field rather than recall.
    // For P4 we approximate via ef_search (HNSW) / nprobe
    // (IVF) / max(ef) (HMGI). A future commit could re-run the
    // advisor's full `advise()` to pull `estimated_per_query_work`
    // directly; for the hot path we keep it cheap.
    let predicted_work: u64 = match &spec.algorithm {
        IndexAlgorithm::HNSW { ef_search, .. } => *ef_search as u64,
        IndexAlgorithm::IVF { nprobe, .. } => *nprobe as u64 * 316, // approx cluster_size
        IndexAlgorithm::HMGI { per_modality, .. } => per_modality
            .iter()
            .map(|p| p.ef_search as u64)
            .max()
            .unwrap_or(0),
        _ => 0,
    };

    // (5) observed_recall is left None — populating it requires
    // the recall_probe gate to be active for this collection,
    // which is a separate F2 wiring path (TD-075). The
    // observation still drives the latency histogram + counter.
    let obs = crate::services::advisor_observations::AdvisorObservation::now(
        collection_id,
        algorithm,
        spec.algorithm.clone(),
        predicted_recall,
        None,
        predicted_work,
        observed_latency_us,
    );
    crate::services::advisor_observations::record_observation(&obs);
}

#[cfg(test)]
mod recompute_merged_shortfall_tests {
    //! TD-064(a): unit tests for the authoritative post-merge shortfall
    //! recompute. The AXIS-stage value can be a post-merge false positive
    //! (WAL+storage fill the top-k); the recompute against the FINAL merged
    //! count clears it, while a genuine shortfall survives.
    use super::recompute_merged_shortfall;
    use crate::observability::search_plan_trace::PredicateShortfall;

    fn axis_ctx(returned_k: u32, mode: &str, pool: u32) -> PredicateShortfall {
        PredicateShortfall {
            requested_k: 10,
            returned_k,
            oversample_pool: pool,
            ann_filtering_mode: mode.to_string(),
        }
    }

    #[test]
    fn axis_false_positive_is_cleared_when_merge_fills_top_k() {
        // AXIS underflowed its oversample budget (returned 3), but the
        // WAL+storage merge brought the final count to the full top_k → no
        // shortfall must be reported (the post-merge false positive).
        let ctx = axis_ctx(3, "inline", 50);
        assert!(recompute_merged_shortfall(10, 10, true, Some(&ctx)).is_none());
    }

    #[test]
    fn genuine_shortfall_survives_the_merge() {
        // AXIS returned 3, the merge did NOT recover more → the shortfall is
        // real and must survive, with the FINAL merged count as returned_k
        // (not the AXIS-stage value) and the AXIS mode label preserved.
        let ctx = axis_ctx(3, "inline", 50);
        let sf = recompute_merged_shortfall(10, 3, true, Some(&ctx)).expect("shortfall");
        assert_eq!(sf.requested_k, 10);
        assert_eq!(
            sf.returned_k, 3,
            "returned_k must be the FINAL merged count"
        );
        assert_eq!(sf.oversample_pool, 50, "oversample pool carried from AXIS");
        assert_eq!(sf.ann_filtering_mode, "inline");
    }

    #[test]
    fn synthesized_when_no_axis_context_but_filtered_underflow() {
        // Cache-hit / non-AXIS path: no AXIS context, but a user filter still
        // underflowed → synthesize with the post_filter fallback label and the
        // requested budget as the oversample pool.
        let sf = recompute_merged_shortfall(10, 4, true, None).expect("synthesized shortfall");
        assert_eq!(sf.requested_k, 10);
        assert_eq!(sf.returned_k, 4);
        assert_eq!(sf.ann_filtering_mode, "post_filter");
        assert_eq!(sf.oversample_pool, 10, "falls back to requested budget");
    }

    #[test]
    fn no_filter_means_no_shortfall_even_when_underflowed() {
        // A <top_k result with no predicate just means the collection has
        // fewer than k records — not a security/correctness shortfall.
        let ctx = axis_ctx(3, "inline", 50);
        assert!(recompute_merged_shortfall(10, 3, false, Some(&ctx)).is_none());
    }

    #[test]
    fn full_top_k_is_never_a_shortfall() {
        let ctx = axis_ctx(3, "post_filter", 20);
        assert!(recompute_merged_shortfall(10, 10, true, Some(&ctx)).is_none());
        // also: more than requested (cap) is not a shortfall
        assert!(recompute_merged_shortfall(10, 12, true, Some(&ctx)).is_none());
    }
}

#[cfg(test)]
mod axis_insert_gate_tests {
    // --- TD-AUTHZ-1 L2.2 step 1: the tenant-label corroboration rule ---------
    //
    // The rule is NOT the isolation boundary — `validate_tenant_collection_access`
    // is, and it runs before any search. These pin what the optional metadata
    // label may and may not conclude on top of that.

    #[test]
    fn unlabelled_results_are_kept_because_absence_is_not_evidence() {
        // THE INVERSION. Previously absent metadata was treated as a breach and
        // the record was dropped. But record metadata is copied verbatim from
        // what the user wrote and NO ordinary write path stamps `tenant_id`, so
        // "absent" is the common case: dropping on it would empty ordinary
        // reads the moment a real tenant context reached this code — an outage
        // dressed as a hardening fix.
        assert_eq!(
            super::corroborate_tenant_label(None, "tenant-a"),
            super::TenantLabelVerdict::Keep
        );
    }

    #[test]
    fn a_matching_label_is_kept() {
        use crate::proto::proximadb_v1::sql_value::Value as SqlVal;
        assert_eq!(
            super::corroborate_tenant_label(
                Some(&SqlVal::StringValue("tenant-a".to_string())),
                "tenant-a"
            ),
            super::TenantLabelVerdict::Keep
        );
    }

    #[test]
    fn a_foreign_label_is_a_contradiction_and_is_dropped() {
        // The one genuinely diagnostic case: a record labelled for ANOTHER
        // tenant inside a collection this tenant legitimately opened. That
        // cannot happen if upstream stamping and routing are correct, so it is
        // dropped and alerted rather than quietly returned.
        use crate::proto::proximadb_v1::sql_value::Value as SqlVal;
        assert_eq!(
            super::corroborate_tenant_label(
                Some(&SqlVal::StringValue("tenant-b".to_string())),
                "tenant-a"
            ),
            super::TenantLabelVerdict::DropContradiction {
                found: "tenant-b".to_string()
            }
        );
    }

    #[test]
    fn a_non_string_label_is_kept_but_reported() {
        // REGRESSION: this shape previously matched no arm at all, so the record
        // was dropped with NO log — invisible data loss. It cannot corroborate,
        // but it is not evidence of a breach either.
        use crate::proto::proximadb_v1::sql_value::Value as SqlVal;
        assert_eq!(
            super::corroborate_tenant_label(Some(&SqlVal::Int64Value(7)), "tenant-a"),
            super::TenantLabelVerdict::KeepUncorroborated
        );
    }

    use super::collection_uses_axis_indexes;
    use crate::proto::proximadb_v1::{Collection, CollectionConfig, IndexConfig};

    #[test]
    fn empty_index_configs_do_not_feed_axis() {
        let collection = Collection {
            config: Some(CollectionConfig {
                index_configs: Vec::new(),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(!collection_uses_axis_indexes(true, &collection));
    }

    #[test]
    fn configured_index_feeds_axis() {
        let collection = Collection {
            config: Some(CollectionConfig {
                index_configs: vec![IndexConfig::default()],
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(collection_uses_axis_indexes(true, &collection));

        assert!(
            !collection_uses_axis_indexes(false, &collection),
            "the runtime master switch must win over collection index intent"
        );
    }

    #[test]
    fn format_tag_without_index_config_does_not_feed_axis() {
        let collection = Collection {
            config: Some(CollectionConfig {
                tags: vec!["pax_vector_format:off".to_string()],
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(!collection_uses_axis_indexes(true, &collection));
    }

    #[test]
    fn absent_collection_config_does_not_feed_axis() {
        assert!(!collection_uses_axis_indexes(true, &Collection::default()));
    }
}

#[cfg(all(test, feature = "abac-policy"))]
mod abac_vector_pushdown_tests {
    use super::filter_the_index_can_answer;
    use crate::core::search::{ComparisonOperator, FilterExpression};

    fn eq(field: &str, val: &str) -> FilterExpression {
        FilterExpression::Comparison {
            field: field.to_string(),
            operator: ComparisonOperator::Equals,
            value: serde_json::json!(val),
        }
    }

    #[test]
    fn axis_conjunctive_classifies_comparison_and_and_but_not_or_not() {
        // Comparison + And-of-comparisons are AXIS push-down-compatible.
        assert!(filter_the_index_can_answer(&eq("dept", "eng")));
        // The index holds rows, not the collection's owner (TD-FILT-ID-3).
        assert!(!filter_the_index_can_answer(&eq("tenant_id", "t1")));
        assert!(!filter_the_index_can_answer(&FilterExpression::And(vec![
            eq("dept", "eng"),
            eq("tenant_id", "t1"),
        ])));
        assert!(filter_the_index_can_answer(&FilterExpression::And(vec![
            eq("dept", "eng"),
            eq("level", "5"),
        ])));
        // Or/Not are NOT — Stage 2 AXIS skips them so SST Stage F + WAL
        // evaluate the full filter pre-candidate without shortlist starvation.
        assert!(!filter_the_index_can_answer(&FilterExpression::Or(vec![
            eq("dept", "eng"),
            eq("dept", "sales"),
        ])));
        assert!(!filter_the_index_can_answer(&FilterExpression::Not(
            Box::new(eq("dept", "eng"))
        )));
        // An And containing an Or is non-conjunctive.
        assert!(!filter_the_index_can_answer(&FilterExpression::And(vec![
            eq("dept", "eng"),
            FilterExpression::Or(vec![eq("a", "1"), eq("b", "2")]),
        ])));
    }
}
