// Copyright 2025 ProximaDB
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! # `FilteredAnnExec` — Lazy Vector ANN DataFusion ExecutionPlan (ADR-097 P3 / TD-SEAM-6)
//!
//! Replaces eager plan-time `MemTable` materialization inside
//! [`crate::datafusion::cross_modal::VectorSearchTableProvider`] with a lazy
//! DataFusion [`ExecutionPlan`]:
//!
//! * **Deferred execution:** `TableProvider::scan()` performs zero storage or
//!   vector I/O; `unified_search_native` runs only when the stream returned by
//!   `ExecutionPlan::execute()` is polled. `EXPLAIN` plans therefore execute
//!   zero searches and display `FilteredAnnExec: collection=..., top_k=..., threshold=..., pushed_limit=...`.
//! * **Conservative score-threshold pushdown (`Inexact`):** SQL predicates on
//!   `score` that establish a finite non-negative lower bound (`score >= lit`,
//!   `score > lit`, `lit <= score`, `lit < score`, `score = lit`,
//!   `score BETWEEN low AND high`, and conjunctive `AND` trees) tighten
//!   `VectorSearchExpr.threshold` via `max`. All pushed predicates are reported
//!   as [`TableProviderFilterPushDown::Inexact`] so DataFusion retains a
//!   residual `FilterExec` for exact SQL semantics (`>`, `<`, `NULL`, `NaN`,
//!   and any non-pushed predicates).
//! * **Why `id` / `metadata` stay `Unsupported`:** `VectorSearchExpr.filter`
//!   evaluates against `record.props` (not `record.oid`) on the WAL/exact-scan
//!   path (`evaluate_v2_filter_for_record_with_mode`), and pushing a metadata
//!   predicate pre-top-k would alter `vector_search(..., k)` post-filter
//!   semantics. Keeping them `Unsupported` guarantees exactness via DataFusion's
//!   `FilterExec`.
//! * **Safe limit / fetch pushdown:** `effective_top_k` tightens to
//!   `min(search.top_k, limit)` ONLY when no inexact/unpushed filters or
//!   dynamic runtime filters can reduce row cardinality prior to `LIMIT`.
//!   `LIMIT 0` short-circuits with zero vector searches.
//! * **Projection pushdown:** Only projected columns are materialized; `metadata`
//!   JSON serialization is skipped when column 2 is not projected, and empty
//!   projection (`Some(&[])`, e.g. `SELECT COUNT(*)`) emits a zero-column
//!   `RecordBatch` preserving row count.
//! * **Dynamic runtime filters:** Absorbs DataFusion `DynamicFilterPhysicalExpr`
//!   join-probe hints in `FilterPushdownPhase::Post`, exposing them via
//!   `apply_expressions` so `HashJoinExec` publishes build bounds cleanly.
//! * **Tenant & ABAC preservation:** Threads the complete `OwnedPortIdentity`
//!   unchanged into `VectorOpsPort::unified_search_native` (fail-closed).

use std::fmt::{Debug, Formatter};
use std::sync::Arc;

use arrow_array::{ArrayRef, Float64Array, RecordBatch, RecordBatchOptions, StringArray};
use arrow_schema::SchemaRef;
use datafusion::common::Statistics;
use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result as DFResult};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::logical_expr::{Expr, Operator, TableProviderFilterPushDown};
use datafusion::physical_expr::expressions::DynamicFilterPhysicalExpr;
use datafusion::physical_expr::{EquivalenceProperties, Partitioning, PhysicalExpr};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::filter_pushdown::{
    ChildPushdownResult, FilterPushdownPhase, FilterPushdownPropagation, PushedDown,
};
use datafusion::physical_plan::metrics::{BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::statistics::StatisticsArgs;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties};
use datafusion::scalar::ScalarValue as DfScalarValue;
use proximadb_storage_common::format_splits::{ScalarPredicate, ScalarValue};
use proximadb_vector_query::VectorSearchExpr;

use super::cross_modal::vector_matches_schema;
use super::physical_filter_translate::pruning_predicates;
use super::proxima_scan_exec::runtime_filter_prune_enabled;

/// Lazy DataFusion [`ExecutionPlan`] for filtered vector ANN searches backed by
/// [`proximadb_runtime::VectorOpsPort::unified_search_native`].
pub struct FilteredAnnExec {
    vector_ops: Arc<dyn proximadb_runtime::VectorOpsPort>,
    /// Base search expression with any static pushed score threshold applied.
    /// `search.top_k` preserves the caller's original requested `top_k`;
    /// [`Self::effective_top_k`] computes the tightened runtime `top_k` when
    /// limit pushdown is safe.
    search: VectorSearchExpr,
    identity: proximadb_runtime::OwnedPortIdentity,
    /// Projected output schema.
    schema: SchemaRef,
    /// Column projection indices against [`vector_matches_schema`].
    projection: Option<Vec<usize>>,
    /// True whenever `TableProvider::scan` received any pushed filters (all
    /// pushed filters are `Inexact`, meaning a residual `FilterExec` sits above
    /// this node and `top_k` must not be shrunk below `search.top_k`).
    has_inexact_filters: bool,
    /// Safe fetch/limit pushed down when no inexact or dynamic filters exist.
    pushed_limit: Option<usize>,
    /// Join runtime filters absorbed in `FilterPushdownPhase::Post`.
    dynamic_filters: Vec<Arc<dyn PhysicalExpr>>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl FilteredAnnExec {
    /// Construct a lazy [`FilteredAnnExec`] from scan parameters.
    ///
    /// Performs zero storage or vector I/O; validates projection indices and
    /// extracts conservative score-threshold lower bounds from `filters`.
    pub fn try_new(
        vector_ops: Arc<dyn proximadb_runtime::VectorOpsPort>,
        mut search: VectorSearchExpr,
        identity: proximadb_runtime::OwnedPortIdentity,
        projection: Option<&[usize]>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> DFResult<Self> {
        let full_schema = vector_matches_schema();
        let projected_schema = match projection {
            Some(indices) => Arc::new(
                full_schema
                    .project(indices)
                    .map_err(DataFusionError::from)?,
            ),
            None => full_schema,
        };

        for filter in filters {
            if let Some(pushed_threshold) = extract_score_lower_bound(filter) {
                tighten_threshold(&mut search.threshold, pushed_threshold);
            }
        }

        // All pushed predicates are `Inexact`; never tighten `top_k` or truncate
        // rows inside the scan while residual filtering may drop candidates.
        let has_inexact_filters = !filters.is_empty();
        let pushed_limit = if has_inexact_filters { None } else { limit };

        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(projected_schema.clone()),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            Boundedness::Bounded,
        ));

        Ok(Self {
            vector_ops,
            search,
            identity,
            schema: projected_schema,
            projection: projection.map(|p| p.to_vec()),
            has_inexact_filters,
            pushed_limit,
            dynamic_filters: Vec::new(),
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    /// Target collection name.
    pub fn collection(&self) -> &str {
        &self.search.collection
    }

    /// Original `top_k` requested by the vector search expression.
    pub fn requested_top_k(&self) -> u32 {
        self.search.top_k
    }

    /// Effective `top_k` issued to `unified_search_native`.
    ///
    /// Tightens to `min(search.top_k, pushed_limit)` only when no inexact or
    /// dynamic filters can reduce row count prior to `LIMIT`.
    pub fn effective_top_k(&self) -> u32 {
        if self.has_inexact_filters || !self.dynamic_filters.is_empty() {
            return self.search.top_k;
        }
        match self.pushed_limit {
            Some(0) => 0,
            Some(limit) => {
                let limit_u32 = u32::try_from(limit).unwrap_or(u32::MAX);
                self.search.top_k.min(limit_u32)
            }
            None => self.search.top_k,
        }
    }

    /// Effective static similarity threshold (including pushed SQL bounds).
    pub fn threshold(&self) -> Option<f32> {
        self.search.threshold
    }

    /// Safe pushed output row limit, if any.
    pub fn pushed_limit(&self) -> Option<usize> {
        self.pushed_limit
    }

    /// Column projection indices, if projected.
    pub fn projection(&self) -> Option<&[usize]> {
        self.projection.as_deref()
    }

    /// Whether inexact filters were pushed into this scan.
    pub fn has_inexact_filters(&self) -> bool {
        self.has_inexact_filters
    }

    /// Number of absorbed join runtime filters.
    pub fn dynamic_filter_count(&self) -> usize {
        self.dynamic_filters.len()
    }

    fn with_dynamic_filters(&self, dynamic_filters: Vec<Arc<dyn PhysicalExpr>>) -> Self {
        Self {
            vector_ops: self.vector_ops.clone(),
            search: self.search.clone(),
            identity: self.identity.clone(),
            schema: self.schema.clone(),
            projection: self.projection.clone(),
            has_inexact_filters: self.has_inexact_filters,
            pushed_limit: self.pushed_limit,
            dynamic_filters,
            properties: self.properties.clone(),
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }

    fn with_pushed_limit(&self, pushed_limit: Option<usize>) -> Self {
        Self {
            vector_ops: self.vector_ops.clone(),
            search: self.search.clone(),
            identity: self.identity.clone(),
            schema: self.schema.clone(),
            projection: self.projection.clone(),
            has_inexact_filters: self.has_inexact_filters,
            pushed_limit,
            dynamic_filters: self.dynamic_filters.clone(),
            properties: self.properties.clone(),
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }
}

impl Debug for FilteredAnnExec {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FilteredAnnExec")
            .field("collection", &self.search.collection)
            .field("top_k", &self.effective_top_k())
            .field("requested_top_k", &self.search.top_k)
            .field("threshold", &self.search.threshold)
            .field("pushed_limit", &self.pushed_limit)
            .field("projection", &self.projection)
            .field("has_inexact_filters", &self.has_inexact_filters)
            .field("runtime_filters", &self.dynamic_filters.len())
            .field("tenant_id", &self.identity.tenant_id)
            .finish_non_exhaustive()
    }
}

impl DisplayAs for FilteredAnnExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut Formatter<'_>) -> std::fmt::Result {
        let effective_k = self.effective_top_k();
        match t {
            DisplayFormatType::Default | DisplayFormatType::TreeRender => {
                write!(
                    f,
                    "FilteredAnnExec: collection={}, top_k={}, threshold={:?}, pushed_limit={:?}",
                    self.search.collection, effective_k, self.search.threshold, self.pushed_limit,
                )
            }
            DisplayFormatType::Verbose => {
                write!(
                    f,
                    "FilteredAnnExec: collection={}, top_k={}, threshold={:?}, pushed_limit={:?}, requested_top_k={}, projection={:?}, inexact_filters={}, runtime_filters={}",
                    self.search.collection,
                    effective_k,
                    self.search.threshold,
                    self.pushed_limit,
                    self.search.top_k,
                    self.projection,
                    self.has_inexact_filters,
                    self.dynamic_filters.len(),
                )
            }
        }
    }
}

impl ExecutionPlan for FilteredAnnExec {
    fn name(&self) -> &str {
        "FilteredAnnExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DFResult<TreeNodeRecursion>,
    ) -> DFResult<TreeNodeRecursion> {
        datafusion::physical_plan::apply_expression_roots(&self.dynamic_filters, f)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            return Err(DataFusionError::Plan(
                "FilteredAnnExec is a leaf plan and takes no children".into(),
            ));
        }
        Ok(self)
    }

    fn execute(
        &self,
        partition: usize,
        _context: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        if partition != 0 {
            return Err(DataFusionError::Execution(format!(
                "FilteredAnnExec: invalid partition {partition} for collection '{}' (expected 0)",
                self.search.collection
            )));
        }

        let vector_ops = self.vector_ops.clone();
        let mut effective_search = self.search.clone();
        let identity = self.identity.clone();
        let schema = self.schema.clone();
        let projection = self.projection.clone();
        let has_inexact_filters = self.has_inexact_filters;
        let pushed_limit = self.pushed_limit;
        let dynamic_filters = self.dynamic_filters.clone();
        let effective_k = self.effective_top_k();
        let baseline_metrics = BaselineMetrics::new(&self.metrics, partition);

        let stream_schema = schema.clone();
        let stream = futures::stream::once(async move {
            let _timer = baseline_metrics.elapsed_compute().timer();

            // Safe LIMIT 0 short-circuit: avoid calling `unified_search_native`
            // (whose validator rejects `top_k == 0`) and skip all I/O.
            if !has_inexact_filters && dynamic_filters.is_empty() && pushed_limit == Some(0) {
                let empty = vector_matches_to_projected_batch(&[], projection.as_deref(), &schema)?;
                baseline_metrics.record_output(empty.num_rows());
                baseline_metrics.done();
                return Ok(empty);
            }

            // Inspect any already-resolved runtime dynamic filters without blocking
            // (matching DataFusion's own scan operators: `CollectLeft` `HashJoinExec`
            // finishes its build side before polling probe so resolved join bounds are
            // already populated in `snapshot()`, while `SortExec` TopK filters remain
            // uncommitted without stalling).
            let mut runtime_id_predicates: Vec<ScalarPredicate> = Vec::new();
            if !dynamic_filters.is_empty() {
                for dynamic in &dynamic_filters {
                    if let Ok(Some(resolved)) = dynamic.snapshot() {
                        for (column, predicate) in pruning_predicates(&resolved) {
                            if column == "score" {
                                if let Some(threshold) =
                                    runtime_score_threshold_from_predicate(&predicate)
                                {
                                    tighten_threshold(&mut effective_search.threshold, threshold);
                                }
                            } else if column == "id" {
                                runtime_id_predicates.push(predicate);
                            }
                        }
                    }
                }
            }

            // Apply tightened top_k only when safe (effective_k >= 1 here).
            if !has_inexact_filters && dynamic_filters.is_empty() && effective_k > 0 {
                effective_search.top_k = effective_k;
            }

            let mut results = vector_ops
                .unified_search_native(&effective_search, identity.as_borrowed())
                .await
                .map_err(|e| DataFusionError::Execution(format!("vector search: {e}")))?;

            // Apply conservative runtime `id` pruning from join build keys
            // before JSON-serializing metadata or allocating Arrow arrays.
            if !runtime_id_predicates.is_empty() {
                results.retain(|record| {
                    runtime_id_predicates
                        .iter()
                        .all(|pred| id_matches_runtime_predicate(&record.id, pred))
                });
            }

            // Enforce safe output row cap even if the underlying port ignored top_k.
            if !has_inexact_filters
                && dynamic_filters.is_empty()
                && let Some(lim) = pushed_limit
                && results.len() > lim
            {
                results.truncate(lim);
            }

            let batch =
                vector_matches_to_projected_batch(&results, projection.as_deref(), &schema)?;
            baseline_metrics.record_output(batch.num_rows());
            baseline_metrics.done();
            Ok(batch)
        });

        Ok(Box::pin(RecordBatchStreamAdapter::new(
            stream_schema,
            stream,
        )))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn fetch(&self) -> Option<usize> {
        self.pushed_limit
    }

    fn with_fetch(&self, limit: Option<usize>) -> Option<Arc<dyn ExecutionPlan>> {
        match limit {
            None => Some(Arc::new(self.with_pushed_limit(None))),
            Some(new_limit) => {
                // Refuse fetch pushdown when inexact or dynamic filters may drop
                // rows before LIMIT is applied.
                if self.has_inexact_filters || !self.dynamic_filters.is_empty() {
                    return None;
                }
                let combined = match self.pushed_limit {
                    Some(existing) => existing.min(new_limit),
                    None => new_limit,
                };
                Some(Arc::new(self.with_pushed_limit(Some(combined))))
            }
        }
    }

    fn handle_child_pushdown_result(
        &self,
        phase: FilterPushdownPhase,
        child_pushdown_result: ChildPushdownResult,
        _config: &ConfigOptions,
    ) -> DFResult<FilterPushdownPropagation<Arc<dyn ExecutionPlan>>> {
        // Refuse dynamic filter absorption when a fetch limit has already been
        // absorbed (`LimitPushdown` runs before `FilterPushdown(Post)`, so the
        // parent `GlobalLimitExec` is already gone and absorbing a filter here
        // would either violate LIMIT-before-filter semantics or drop the cap).
        if !matches!(phase, FilterPushdownPhase::Post)
            || !runtime_filter_prune_enabled()
            || self.pushed_limit.is_some()
        {
            return Ok(FilterPushdownPropagation::if_all(child_pushdown_result));
        }

        let mut absorbed: Vec<Arc<dyn PhysicalExpr>> = Vec::new();
        let statuses: Vec<PushedDown> = child_pushdown_result
            .parent_filters
            .iter()
            .map(|parent| {
                if parent
                    .filter
                    .downcast_ref::<DynamicFilterPhysicalExpr>()
                    .is_some()
                {
                    absorbed.push(Arc::clone(&parent.filter));
                    PushedDown::Yes
                } else {
                    PushedDown::No
                }
            })
            .collect();

        if absorbed.is_empty() {
            return Ok(FilterPushdownPropagation::if_all(child_pushdown_result));
        }

        let mut dynamic_filters = self.dynamic_filters.clone();
        dynamic_filters.extend(absorbed);
        let updated: Arc<dyn ExecutionPlan> = Arc::new(self.with_dynamic_filters(dynamic_filters));
        Ok(
            FilterPushdownPropagation::with_parent_pushdown_result(statuses)
                .with_updated_node(updated),
        )
    }

    fn statistics_from_inputs(
        &self,
        _input_stats: &[Arc<Statistics>],
        args: &StatisticsArgs,
    ) -> DFResult<Arc<Statistics>> {
        if let Some(partition) = args.partition()
            && partition != 0
        {
            return Err(DataFusionError::Execution(format!(
                "FilteredAnnExec: invalid partition {partition} (expected 0)"
            )));
        }
        Ok(Arc::new(Statistics::new_unknown(&self.schema)))
    }
}

/// Classify SQL filter expressions for [`VectorSearchTableProvider::supports_filters_pushdown`].
///
/// Only conservative lower-bound score predicates are accepted, and always as
/// [`TableProviderFilterPushDown::Inexact`] so DataFusion retains a residual
/// `FilterExec` for exact SQL semantics.
pub(crate) fn classify_filter_pushdown(filters: &[&Expr]) -> Vec<TableProviderFilterPushDown> {
    filters
        .iter()
        .map(|expr| {
            if extract_score_lower_bound(expr).is_some() {
                TableProviderFilterPushDown::Inexact
            } else {
                TableProviderFilterPushDown::Unsupported
            }
        })
        .collect()
}

/// Extract a conservative `f32` similarity lower bound (`score >= threshold`)
/// from a DataFusion logical [`Expr`], guaranteed to lie in `[0.0, 1.0]` so
/// [`VectorSearchExpr::validate`] always accepts it and no valid row is ever
/// dropped.
pub(crate) fn extract_score_lower_bound(expr: &Expr) -> Option<f32> {
    match expr {
        Expr::BinaryExpr(binary) => match binary.op {
            Operator::And => {
                let left = extract_score_lower_bound(&binary.left);
                let right = extract_score_lower_bound(&binary.right);
                match (left, right) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    (Some(a), None) | (None, Some(a)) => Some(a),
                    (None, None) => None,
                }
            }
            // `score >= lit` or `score > lit`
            Operator::GtEq | Operator::Gt => {
                if is_score_column(&binary.left) {
                    numeric_literal_f64(&binary.right).and_then(conservative_threshold_f32)
                } else {
                    None
                }
            }
            // Reversed: `lit <= score` or `lit < score`
            Operator::LtEq | Operator::Lt => {
                if is_score_column(&binary.right) {
                    numeric_literal_f64(&binary.left).and_then(conservative_threshold_f32)
                } else {
                    None
                }
            }
            // `score = lit` or `lit = score` implies `score >= lit` (Inexact; FilterExec checks `=`)
            Operator::Eq => {
                if is_score_column(&binary.left) {
                    numeric_literal_f64(&binary.right).and_then(conservative_threshold_f32)
                } else if is_score_column(&binary.right) {
                    numeric_literal_f64(&binary.left).and_then(conservative_threshold_f32)
                } else {
                    None
                }
            }
            _ => None,
        },
        // `score BETWEEN low AND high` (non-negated) implies `score >= low`.
        Expr::Between(between) if !between.negated && is_score_column(&between.expr) => {
            numeric_literal_f64(&between.low).and_then(conservative_threshold_f32)
        }
        _ => None,
    }
}

fn is_score_column(expr: &Expr) -> bool {
    match expr {
        Expr::Column(col) => col.name == "score",
        Expr::Alias(alias) => is_score_column(&alias.expr),
        _ => false,
    }
}

fn numeric_literal_f64(expr: &Expr) -> Option<f64> {
    match expr {
        Expr::Literal(scalar, _) => scalar_to_f64(scalar),
        Expr::Cast(cast) if matches!(cast.field.data_type(), arrow_schema::DataType::Float64) => {
            numeric_literal_f64(&cast.expr)
        }
        Expr::Alias(alias) => numeric_literal_f64(&alias.expr),
        _ => None,
    }
}

fn scalar_to_f64(scalar: &DfScalarValue) -> Option<f64> {
    match scalar {
        DfScalarValue::Float64(Some(v)) => Some(*v),
        DfScalarValue::Float32(Some(v)) => Some(f64::from(*v)),
        DfScalarValue::Int64(Some(v)) => Some(*v as f64),
        DfScalarValue::Int32(Some(v)) => Some(f64::from(*v)),
        DfScalarValue::Int16(Some(v)) => Some(f64::from(*v)),
        DfScalarValue::Int8(Some(v)) => Some(f64::from(*v)),
        DfScalarValue::UInt64(Some(v)) => Some(*v as f64),
        DfScalarValue::UInt32(Some(v)) => Some(f64::from(*v)),
        DfScalarValue::UInt16(Some(v)) => Some(f64::from(*v)),
        DfScalarValue::UInt8(Some(v)) => Some(f64::from(*v)),
        _ => None,
    }
}

/// Tighten an optional similarity threshold via `max`, preserving any
/// pre-existing out-of-range or non-finite threshold so
/// [`VectorSearchExpr::validate`] still rejects malformed direct Rust inputs
/// rather than silently overwriting them.
fn tighten_threshold(current: &mut Option<f32>, pushed: f32) {
    *current = Some(match *current {
        Some(existing) if !existing.is_finite() || !(0.0..=1.0).contains(&existing) => existing,
        Some(existing) => existing.max(pushed),
        None => pushed,
    });
}

/// Convert a finite `f64` lower bound on `score` into a conservative `f32`
/// threshold in `[0.0, 1.0]` accepted by [`VectorSearchExpr::validate`].
///
/// * Negative, `NaN`, or infinite bounds return `None` (not pushed; avoids
///   dropping negative similarity scores or triggering validation errors).
/// * Bounds `>= 1.0` clamp to `1.0_f32`: any score `>= v >= 1.0` satisfies
///   `score >= 1.0_f32`, while residual `FilterExec` enforces the exact `v`.
/// * For `v` in `[0.0, 1.0)`, `v as f32` rounds to the nearest `f32`; because
///   every `f32` is exact in `f64`, no `f32` score `s < (v as f32)` can have
///   `(s as f64) >= v`, so `s >= (v as f32)` never drops a valid row.
fn conservative_threshold_f32(v: f64) -> Option<f32> {
    if !v.is_finite() || v < 0.0 {
        return None;
    }
    if v >= 1.0 {
        return Some(1.0);
    }
    Some((v as f32).clamp(0.0, 1.0))
}

fn runtime_score_threshold_from_predicate(predicate: &ScalarPredicate) -> Option<f32> {
    match predicate {
        ScalarPredicate::GreaterThanOrEqual(val)
        | ScalarPredicate::GreaterThan(val)
        | ScalarPredicate::Equal(val) => match val {
            ScalarValue::Float64(v) => conservative_threshold_f32(*v),
            ScalarValue::Int64(v) => conservative_threshold_f32(*v as f64),
            _ => None,
        },
        _ => None,
    }
}

/// Conservatively evaluate a runtime `id` predicate from a resolved join
/// dynamic filter against a candidate record id. Unrecognized shapes always
/// return `true` (keep row) so no valid match is ever dropped.
fn id_matches_runtime_predicate(id: &str, predicate: &ScalarPredicate) -> bool {
    match predicate {
        ScalarPredicate::Equal(ScalarValue::String(v)) => id == v.as_str(),
        ScalarPredicate::NotEqual(ScalarValue::String(v)) => id != v.as_str(),
        ScalarPredicate::GreaterThan(ScalarValue::String(v)) => id > v.as_str(),
        ScalarPredicate::GreaterThanOrEqual(ScalarValue::String(v)) => id >= v.as_str(),
        ScalarPredicate::LessThan(ScalarValue::String(v)) => id < v.as_str(),
        ScalarPredicate::LessThanOrEqual(ScalarValue::String(v)) => id <= v.as_str(),
        ScalarPredicate::In(values)
            if values.iter().all(|v| matches!(v, ScalarValue::String(_))) =>
        {
            values
                .iter()
                .any(|v| matches!(v, ScalarValue::String(s) if s.as_str() == id))
        }
        _ => true,
    }
}

/// Materialize only the projected columns of `(id, score, metadata)` into an
/// Arrow [`RecordBatch`]. Skips metadata JSON serialization when column 2 is
/// not projected, and handles empty projection (`Some(&[])`) for `COUNT(*)`.
fn vector_matches_to_projected_batch(
    results: &[crate::core::search::results::OptimizedSearchRecord],
    projection: Option<&[usize]>,
    projected_schema: &SchemaRef,
) -> DFResult<RecordBatch> {
    match projection {
        None => {
            let ids: Vec<&str> = results.iter().map(|r| r.id.as_str()).collect();
            let scores: Vec<f64> = results.iter().map(|r| f64::from(r.score)).collect();
            let metadata: Vec<String> = results
                .iter()
                .map(|r| serde_json::to_string(&r.metadata).unwrap_or_else(|_| "{}".to_string()))
                .collect();
            RecordBatch::try_new(
                projected_schema.clone(),
                vec![
                    Arc::new(StringArray::from(ids)),
                    Arc::new(Float64Array::from(scores)),
                    Arc::new(StringArray::from(metadata)),
                ],
            )
            .map_err(DataFusionError::from)
        }
        Some([]) => RecordBatch::try_new_with_options(
            projected_schema.clone(),
            Vec::new(),
            &RecordBatchOptions::new().with_row_count(Some(results.len())),
        )
        .map_err(DataFusionError::from),
        Some(indices) => {
            let mut columns: Vec<ArrayRef> = Vec::with_capacity(indices.len());
            for &col_idx in indices {
                let array: ArrayRef = match col_idx {
                    0 => Arc::new(StringArray::from(
                        results.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(),
                    )),
                    1 => Arc::new(Float64Array::from(
                        results
                            .iter()
                            .map(|r| f64::from(r.score))
                            .collect::<Vec<_>>(),
                    )),
                    2 => Arc::new(StringArray::from(
                        results
                            .iter()
                            .map(|r| {
                                serde_json::to_string(&r.metadata)
                                    .unwrap_or_else(|_| "{}".to_string())
                            })
                            .collect::<Vec<_>>(),
                    )),
                    _ => {
                        return Err(DataFusionError::Execution(format!(
                            "FilteredAnnExec: projection index {col_idx} out of bounds for vector_matches_schema"
                        )));
                    }
                };
                columns.push(array);
            }
            RecordBatch::try_new(projected_schema.clone(), columns).map_err(DataFusionError::from)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use arrow_array::{Float64Array, Int64Array, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use async_trait::async_trait;
    use datafusion::datasource::MemTable;
    use datafusion::physical_plan::displayable;
    use datafusion::prelude::SessionContext;
    use proximadb_vector_query::{DistanceMetric, VectorSearchParams};

    use crate::core::search::results::OptimizedSearchRecord;
    use crate::datafusion::cross_modal::{VectorSearchTableFunction, VectorSearchTableProvider};
    use crate::proto::proximadb_v1::{
        VectorBatchRequest, VectorOperationResponse, VectorSearchRequest,
    };

    /// Recording mock that faithfully applies `search.top_k` and
    /// `search.matches_similarity_threshold` (matching `VectorOperationsService`)
    /// while counting invocations and capturing every search expression + identity.
    struct SpyVectorOps {
        corpus: Vec<(
            String,
            f32,
            HashMap<String, proximadb_data_model::ProximaValue>,
        )>,
        call_count: AtomicUsize,
        seen_searches: Mutex<Vec<VectorSearchExpr>>,
        seen_identities: Mutex<Vec<proximadb_runtime::OwnedPortIdentity>>,
    }

    impl SpyVectorOps {
        fn from_scores(items: &[(&str, f32)]) -> Self {
            let corpus = items
                .iter()
                .map(|(id, score)| ((*id).to_string(), *score, HashMap::new()))
                .collect();
            Self {
                corpus,
                call_count: AtomicUsize::new(0),
                seen_searches: Mutex::new(Vec::new()),
                seen_identities: Mutex::new(Vec::new()),
            }
        }

        fn calls(&self) -> usize {
            self.call_count.load(Ordering::SeqCst)
        }

        fn last_search(&self) -> Option<VectorSearchExpr> {
            self.seen_searches.lock().unwrap().last().cloned()
        }
    }

    #[async_trait]
    impl proximadb_runtime::VectorOpsPort for SpyVectorOps {
        async fn search(
            &self,
            _request: VectorSearchRequest,
            _identity: proximadb_runtime::PortIdentity<'_>,
        ) -> anyhow::Result<VectorOperationResponse> {
            unimplemented!("v1 search should not be called by FilteredAnnExec")
        }

        async fn unified_search_native(
            &self,
            search: &VectorSearchExpr,
            identity: proximadb_runtime::PortIdentity<'_>,
        ) -> anyhow::Result<Vec<OptimizedSearchRecord>> {
            search.validate().map_err(anyhow::Error::msg)?;
            self.call_count.fetch_add(1, Ordering::SeqCst);
            self.seen_searches.lock().unwrap().push(search.clone());
            self.seen_identities
                .lock()
                .unwrap()
                .push(identity.into_owned());

            // Mirror `VectorOperationsService::unified_search_native`:
            // rank by score DESC, take top_k, then retain matching threshold.
            let mut ranked = self.corpus.clone();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            ranked.truncate(search.top_k as usize);
            let results = ranked
                .into_iter()
                .filter(|(_, score, _)| search.matches_similarity_threshold(*score))
                .map(|(id, score, metadata)| OptimizedSearchRecord {
                    id,
                    score,
                    metadata,
                    ..Default::default()
                })
                .collect();
            Ok(results)
        }

        async fn batch_upsert(
            &self,
            _request: VectorBatchRequest,
            _tenant_id: Option<&str>,
        ) -> anyhow::Result<VectorOperationResponse> {
            unimplemented!()
        }

        async fn get_vector(
            &self,
            _collection_id: &str,
            _vector_id: &str,
            _include_vector: bool,
            _include_metadata: bool,
            _tenant_id: Option<&str>,
        ) -> anyhow::Result<VectorOperationResponse> {
            unimplemented!()
        }

        async fn flush_all(&self) -> anyhow::Result<()> {
            Ok(())
        }

        async fn metrics(&self) -> anyhow::Result<serde_json::Value> {
            Ok(serde_json::Value::Null)
        }
    }

    fn collect_id_scores(batches: &[RecordBatch]) -> Vec<(String, f64)> {
        let mut out = Vec::new();
        for b in batches {
            let ids = b.column(0).as_any().downcast_ref::<StringArray>().unwrap();
            let scores = b.column(1).as_any().downcast_ref::<Float64Array>().unwrap();
            for i in 0..b.num_rows() {
                out.push((ids.value(i).to_string(), scores.value(i)));
            }
        }
        out
    }

    #[tokio::test]
    async fn explain_executes_zero_vector_searches_and_displays_filtered_ann_exec() {
        let spy = Arc::new(SpyVectorOps::from_scores(&[("a", 0.95), ("b", 0.70)]));
        let ctx = SessionContext::new();
        ctx.register_udtf(
            "vector_search",
            Arc::new(VectorSearchTableFunction::new(spy.clone())),
        );

        let batches = ctx
            .sql("EXPLAIN SELECT id, score FROM vector_search('docs_vec', '[0.1,0.2]', 10) WHERE score >= 0.8")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();

        assert_eq!(
            spy.calls(),
            0,
            "EXPLAIN must execute zero live vector searches"
        );

        let mut plan_text = String::new();
        for batch in &batches {
            let plans = batch
                .column(1)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            for i in 0..batch.num_rows() {
                plan_text.push_str(plans.value(i));
                plan_text.push('\n');
            }
        }
        assert!(
            plan_text.contains(
                "FilteredAnnExec: collection=docs_vec, top_k=10, threshold=Some(0.8), pushed_limit=None"
            ),
            "EXPLAIN physical plan must display FilteredAnnExec details; got:\n{plan_text}"
        );
    }

    #[tokio::test]
    async fn projection_pushdown_including_count_star_empty_projection() {
        let spy = Arc::new(SpyVectorOps::from_scores(&[
            ("a", 0.95),
            ("b", 0.85),
            ("c", 0.75),
        ]));
        let ctx = SessionContext::new();
        ctx.register_udtf(
            "vector_search",
            Arc::new(VectorSearchTableFunction::new(spy.clone())),
        );

        // Empty projection: `SELECT COUNT(*) FROM vector_search(...)`
        let count_batches = ctx
            .sql("SELECT COUNT(*) AS n FROM vector_search('docs_vec', '[0.1,0.2]', 10)")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let n = count_batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0);
        assert_eq!(n, 3);

        // Reordered column projection: `SELECT score, id`
        let reordered = ctx
            .sql("SELECT score, id FROM vector_search('docs_vec', '[0.1,0.2]', 2) ORDER BY score DESC")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(reordered[0].schema().field(0).name(), "score");
        assert_eq!(reordered[0].schema().field(1).name(), "id");
        let ids = reordered[0]
            .column(1)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(ids.value(0), "a");
        assert_eq!(ids.value(1), "b");
    }

    #[tokio::test]
    async fn score_threshold_pushdown_tightens_threshold_and_retains_exact_residual_filter() {
        // Use exact binary fractions (0.875, 0.75, 0.5) so `f32 as f64` has
        // zero rounding discrepancy at the strict `>` boundary.
        let spy = Arc::new(SpyVectorOps::from_scores(&[
            ("exact_top", 0.875),
            ("boundary", 0.75),
            ("below", 0.50),
        ]));
        let ctx = SessionContext::new();
        ctx.register_udtf(
            "vector_search",
            Arc::new(VectorSearchTableFunction::new(spy.clone())),
        );

        // Inclusive `>= 0.75`: pushes threshold Some(0.75), keeps 0.875 and 0.75.
        let ge = ctx
            .sql("SELECT id, score FROM vector_search('docs', '[1.0]', 10) WHERE score >= 0.75 ORDER BY score DESC")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(
            collect_id_scores(&ge)
                .into_iter()
                .map(|(id, _)| id)
                .collect::<Vec<_>>(),
            vec!["exact_top", "boundary"]
        );
        assert_eq!(spy.last_search().unwrap().threshold, Some(0.75_f32));

        // Strict `> 0.75`: still pushes conservative threshold Some(0.75), and
        // DataFusion's residual FilterExec drops the exact 0.75 boundary row!
        let gt = ctx
            .sql("SELECT id, score FROM vector_search('docs', '[1.0]', 10) WHERE score > 0.75 ORDER BY score DESC")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(
            collect_id_scores(&gt)
                .into_iter()
                .map(|(id, _)| id)
                .collect::<Vec<_>>(),
            vec!["exact_top"]
        );
        assert_eq!(spy.last_search().unwrap().threshold, Some(0.75_f32));

        // Non-binary decimal `>= 0.8`: pushes conservative `0.8_f32`, never drops valid rows.
        let dec = ctx
            .sql("SELECT id, score FROM vector_search('docs', '[1.0]', 10) WHERE score >= 0.8")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(
            collect_id_scores(&dec)
                .into_iter()
                .map(|(id, _)| id)
                .collect::<Vec<_>>(),
            vec!["exact_top"]
        );
        assert_eq!(spy.last_search().unwrap().threshold, Some(0.8_f32));

        // Reversed `0.8 <= score` and `0.75 < score`
        let rev = ctx
            .sql("SELECT id, score FROM vector_search('docs', '[1.0]', 10) WHERE 0.8 <= score")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(
            collect_id_scores(&rev)
                .into_iter()
                .map(|(id, _)| id)
                .collect::<Vec<_>>(),
            vec!["exact_top"]
        );
        assert_eq!(spy.last_search().unwrap().threshold, Some(0.8_f32));

        let rev_strict = ctx
            .sql("SELECT id, score FROM vector_search('docs', '[1.0]', 10) WHERE 0.75 < score")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(
            collect_id_scores(&rev_strict)
                .into_iter()
                .map(|(id, _)| id)
                .collect::<Vec<_>>(),
            vec!["exact_top"]
        );
        assert_eq!(spy.last_search().unwrap().threshold, Some(0.75_f32));

        // BETWEEN pushes lower bound while residual FilterExec enforces upper bound.
        let between = ctx
            .sql("SELECT id, score FROM vector_search('docs', '[1.0]', 10) WHERE score BETWEEN 0.7 AND 0.8")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(
            collect_id_scores(&between)
                .into_iter()
                .map(|(id, _)| id)
                .collect::<Vec<_>>(),
            vec!["boundary"]
        );
        assert_eq!(spy.last_search().unwrap().threshold, Some(0.7_f32));
    }

    #[tokio::test]
    async fn threshold_pushdown_handles_negative_upper_and_out_of_range_safely() {
        // Include negative and >1.0 scores (e.g., inner-product similarity).
        let spy = Arc::new(SpyVectorOps::from_scores(&[
            ("high_ip", 1.8),
            ("mid_ip", 1.2),
            ("pos", 0.5),
            ("neg", -0.2),
        ]));
        let ctx = SessionContext::new();
        ctx.register_udtf(
            "vector_search",
            Arc::new(VectorSearchTableFunction::new(spy.clone())),
        );

        // Negative bound must NOT push threshold=0.0 (would drop `-0.2`).
        let neg_rows = ctx
            .sql("SELECT id, score FROM vector_search('docs', '[1.0]', 10) WHERE score >= -0.5 ORDER BY score DESC")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(neg_rows.iter().map(|b| b.num_rows()).sum::<usize>(), 4);
        assert_eq!(spy.last_search().unwrap().threshold, None);

        // Bound > 1.0 clamps conservatively to Some(1.0) (passes validate()) and
        // residual FilterExec enforces exact `>= 1.5`.
        let high_rows = ctx
            .sql("SELECT id, score FROM vector_search('docs', '[1.0]', 10) WHERE score >= 1.5")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(
            collect_id_scores(&high_rows)
                .into_iter()
                .map(|(id, _)| id)
                .collect::<Vec<_>>(),
            vec!["high_ip"]
        );
        assert_eq!(spy.last_search().unwrap().threshold, Some(1.0_f32));

        // Upper bound `score <= 0.6` is not a lower bound -> threshold stays None.
        let upper_rows = ctx
            .sql("SELECT id, score FROM vector_search('docs', '[1.0]', 10) WHERE score <= 0.6 ORDER BY score DESC")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(
            collect_id_scores(&upper_rows)
                .into_iter()
                .map(|(id, _)| id)
                .collect::<Vec<_>>(),
            vec!["pos", "neg"]
        );
        assert_eq!(spy.last_search().unwrap().threshold, None);
    }

    #[tokio::test]
    async fn threshold_pushdown_merges_with_existing_provider_threshold_via_max() {
        let spy = Arc::new(SpyVectorOps::from_scores(&[
            ("a", 0.95),
            ("b", 0.75),
            ("c", 0.55),
        ]));
        let provider = Arc::new(VectorSearchTableProvider::new(
            spy.clone(),
            VectorSearchExpr {
                collection: "docs".into(),
                vector_column: None,
                query_vector: vec![1.0],
                top_k: 10,
                threshold: Some(0.70),
                metric: DistanceMetric::Cosine,
                filter: None,
                params: VectorSearchParams::default(),
            },
            proximadb_runtime::PortIdentity::for_tenant("test-tenant").into_owned(),
        ));
        let ctx = SessionContext::new();
        ctx.register_table("vs", provider).unwrap();

        // Looser SQL threshold (0.50) must NOT relax existing provider threshold (0.70).
        let _ = ctx
            .sql("SELECT id, score FROM vs WHERE score >= 0.5")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(spy.last_search().unwrap().threshold, Some(0.70_f32));

        // Tighter SQL threshold (0.85) raises effective threshold to 0.85.
        let _ = ctx
            .sql("SELECT id, score FROM vs WHERE score >= 0.85")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(spy.last_search().unwrap().threshold, Some(0.85_f32));
    }

    #[tokio::test]
    async fn limit_pushdown_tightens_top_k_only_when_no_filters_present() {
        let spy = Arc::new(SpyVectorOps::from_scores(&[
            ("rank1", 0.99),
            ("rank2", 0.95),
            ("rank3", 0.90),
            ("rank4", 0.85),
            ("rank5", 0.80),
            ("rank6", 0.75),
        ]));
        let ctx = SessionContext::new();
        ctx.register_udtf(
            "vector_search",
            Arc::new(VectorSearchTableFunction::new(spy.clone())),
        );

        // (1) Unfiltered LIMIT 2 tightens effective_top_k to 2.
        let plan = ctx
            .sql("SELECT id, score FROM vector_search('docs', '[1.0]', 10) LIMIT 2")
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        let display = displayable(plan.as_ref()).indent(true).to_string();
        assert!(
            display.contains(
                "FilteredAnnExec: collection=docs, top_k=2, threshold=None, pushed_limit=Some(2)"
            ),
            "expected tightened top_k=2 and pushed_limit=Some(2); got:\n{display}"
        );
        let limited = ctx
            .sql("SELECT id, score FROM vector_search('docs', '[1.0]', 10) LIMIT 2")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(limited.iter().map(|b| b.num_rows()).sum::<usize>(), 2);
        assert_eq!(spy.last_search().unwrap().top_k, 2);

        // (2) LIMIT larger than top_k never inflates top_k.
        let _ = ctx
            .sql("SELECT id, score FROM vector_search('docs', '[1.0]', 4) LIMIT 20")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(spy.last_search().unwrap().top_k, 4);

        // (3) LIMIT 0 short-circuits with zero vector searches.
        let calls_before = spy.calls();
        let zero = ctx
            .sql("SELECT id, score FROM vector_search('docs', '[1.0]', 10) LIMIT 0")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(zero.iter().map(|b| b.num_rows()).sum::<usize>(), 0);
        assert_eq!(
            spy.calls(),
            calls_before,
            "LIMIT 0 must short-circuit without calling unified_search_native"
        );

        // (4) CRITICAL: WHERE id = 'rank5' LIMIT 1 must NOT prematurely shrink top_k!
        let rank5 = ctx
            .sql("SELECT id, score FROM vector_search('docs', '[1.0]', 10) WHERE id = 'rank5' LIMIT 1")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(
            collect_id_scores(&rank5)
                .into_iter()
                .map(|(id, _)| id)
                .collect::<Vec<_>>(),
            vec!["rank5"]
        );
        assert_eq!(
            spy.last_search().unwrap().top_k,
            10,
            "WHERE id = 'rank5' LIMIT 1 must keep full top_k=10"
        );

        // (5) CRITICAL: WHERE score > 0.85 LIMIT 1 (pushed Inexact filter) must NOT shrink top_k!
        let filtered_limit = ctx
            .sql("SELECT id, score FROM vector_search('docs', '[1.0]', 10) WHERE score > 0.85 LIMIT 1")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(
            filtered_limit.iter().map(|b| b.num_rows()).sum::<usize>(),
            1
        );
        assert_eq!(spy.last_search().unwrap().top_k, 10);
        assert_eq!(spy.last_search().unwrap().threshold, Some(0.85_f32));
    }

    #[test]
    fn with_fetch_refuses_pushdown_when_inexact_filters_present() {
        let spy = Arc::new(SpyVectorOps::from_scores(&[("a", 0.9)]));
        let search = VectorSearchExpr {
            collection: "docs".into(),
            vector_column: None,
            query_vector: vec![1.0],
            top_k: 10,
            threshold: None,
            metric: DistanceMetric::L2,
            filter: None,
            params: VectorSearchParams::default(),
        };
        let filter_expr = datafusion::prelude::col("score").gt_eq(datafusion::prelude::lit(0.8));

        let with_filters = FilteredAnnExec::try_new(
            spy.clone(),
            search.clone(),
            proximadb_runtime::PortIdentity::for_tenant("test-tenant").into_owned(),
            None,
            &[filter_expr],
            Some(2),
        )
        .unwrap();
        assert!(with_filters.has_inexact_filters());
        assert_eq!(with_filters.pushed_limit(), None);
        assert_eq!(with_filters.effective_top_k(), 10);
        assert!(with_filters.with_fetch(Some(2)).is_none());

        let without_filters = FilteredAnnExec::try_new(
            spy,
            search,
            proximadb_runtime::PortIdentity::for_tenant("test-tenant").into_owned(),
            None,
            &[],
            None,
        )
        .unwrap();
        let fetched = without_filters.with_fetch(Some(3)).unwrap();
        assert_eq!(fetched.fetch(), Some(3));
        let ann = fetched.downcast_ref::<FilteredAnnExec>().unwrap();
        assert_eq!(ann.effective_top_k(), 3);

        // Taking min with an existing pushed_limit tightens, never loosens.
        let looser = fetched.with_fetch(Some(5)).unwrap();
        assert_eq!(looser.fetch(), Some(3));
        let tighter = fetched.with_fetch(Some(2)).unwrap();
        assert_eq!(tighter.fetch(), Some(2));

        // Standard DataFusion contract: `with_fetch(None)` clears pushed_limit.
        let cleared = fetched.with_fetch(None).unwrap();
        assert_eq!(cleared.fetch(), None);
        let ann_cleared = cleared.downcast_ref::<FilteredAnnExec>().unwrap();
        assert_eq!(ann_cleared.effective_top_k(), 10);
    }

    #[tokio::test]
    async fn empty_result_set_returns_valid_projected_schema() {
        let spy = Arc::new(SpyVectorOps::from_scores(&[]));
        let ctx = SessionContext::new();
        ctx.register_udtf(
            "vector_search",
            Arc::new(VectorSearchTableFunction::new(spy.clone())),
        );

        let batches = ctx
            .sql("SELECT id, score FROM vector_search('docs', '[0.1]', 5)")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 0);

        let count_batches = ctx
            .sql("SELECT COUNT(*) FROM vector_search('docs', '[0.1]', 5)")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let n = count_batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0);
        assert_eq!(n, 0);
    }

    #[tokio::test]
    async fn forwards_complete_tenant_and_abac_identity_and_records_metrics() {
        let spy = Arc::new(SpyVectorOps::from_scores(&[("a", 0.9), ("b", 0.8)]));
        let identity = proximadb_runtime::OwnedPortIdentity {
            tenant_id: Some("tenant-secure".into()),
            subject: Some("bob@corp".into()),
            tenant_stable_id: Some(42),
            auth_class: proximadb_tenant::AuthClass::Authenticated,
        };
        let exec = Arc::new(
            FilteredAnnExec::try_new(
                spy.clone(),
                VectorSearchExpr {
                    collection: "docs".into(),
                    vector_column: None,
                    query_vector: vec![0.1, 0.2],
                    top_k: 5,
                    threshold: None,
                    metric: DistanceMetric::L2,
                    filter: None,
                    params: VectorSearchParams::default(),
                },
                identity.clone(),
                Some(&[0, 1]),
                &[],
                None,
            )
            .unwrap(),
        );

        let ctx = SessionContext::new();
        let batches = datafusion::physical_plan::collect(exec.clone(), ctx.task_ctx())
            .await
            .unwrap();
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 2);
        assert_eq!(spy.seen_identities.lock().unwrap().as_slice(), &[identity]);

        let metrics = exec.metrics().expect("FilteredAnnExec must expose metrics");
        assert_eq!(metrics.output_rows(), Some(2));
        assert!(metrics.elapsed_compute().is_some());
    }

    #[tokio::test]
    async fn dynamic_runtime_filter_narrows_threshold_and_ids_conservatively() {
        let spy = Arc::new(SpyVectorOps::from_scores(&[
            ("a", 0.95),
            ("b", 0.85),
            ("c", 0.75),
            ("d", 0.65),
        ]));
        let exec = Arc::new(
            FilteredAnnExec::try_new(
                spy.clone(),
                VectorSearchExpr {
                    collection: "docs".into(),
                    vector_column: None,
                    query_vector: vec![1.0],
                    top_k: 10,
                    threshold: None,
                    metric: DistanceMetric::L2,
                    filter: None,
                    params: VectorSearchParams::default(),
                },
                proximadb_runtime::PortIdentity::for_tenant("test-tenant").into_owned(),
                None,
                &[],
                None,
            )
            .unwrap(),
        );

        let schema = vector_matches_schema();
        let dyn_filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![
                datafusion::physical_expr::expressions::col("id", &schema).unwrap(),
                datafusion::physical_expr::expressions::col("score", &schema).unwrap(),
            ],
            datafusion::physical_expr::expressions::lit(true),
        ));
        let resolved: Arc<dyn PhysicalExpr> =
            Arc::new(datafusion::physical_expr::expressions::BinaryExpr::new(
                datafusion::physical_expr::expressions::in_list(
                    datafusion::physical_expr::expressions::col("id", &schema).unwrap(),
                    vec![
                        datafusion::physical_expr::expressions::lit("b"),
                        datafusion::physical_expr::expressions::lit("d"),
                    ],
                    &false,
                    &schema,
                )
                .unwrap(),
                Operator::And,
                Arc::new(datafusion::physical_expr::expressions::BinaryExpr::new(
                    datafusion::physical_expr::expressions::col("score", &schema).unwrap(),
                    Operator::GtEq,
                    datafusion::physical_expr::expressions::lit(0.7_f64),
                )),
            ));
        dyn_filter.update(resolved).unwrap();
        dyn_filter.mark_complete();

        let parent_filter = datafusion::physical_plan::filter_pushdown::ChildFilterPushdownResult {
            filter: dyn_filter as Arc<dyn PhysicalExpr>,
            child_results: vec![],
        };
        let propagation = exec
            .handle_child_pushdown_result(
                FilterPushdownPhase::Post,
                ChildPushdownResult {
                    parent_filters: vec![parent_filter],
                    self_filters: vec![],
                },
                &ConfigOptions::default(),
            )
            .unwrap();
        let updated = propagation.updated_node.expect("dynamic filter absorbed");
        assert_eq!(
            updated
                .downcast_ref::<FilteredAnnExec>()
                .unwrap()
                .dynamic_filter_count(),
            1
        );

        let ctx = SessionContext::new();
        let batches = datafusion::physical_plan::collect(updated, ctx.task_ctx())
            .await
            .unwrap();
        assert_eq!(
            collect_id_scores(&batches)
                .into_iter()
                .map(|(id, _)| id)
                .collect::<Vec<_>>(),
            vec!["b"]
        );
        assert_eq!(spy.last_search().unwrap().threshold, Some(0.7_f32));
    }

    #[tokio::test]
    async fn multi_selectivity_exactness_matches_unfiltered_ground_truth() {
        // 20 ranked items with scores 0.95, 0.90, ..., 0.00.
        let items: Vec<(String, f32)> = (0..20)
            .map(|i| (format!("doc_{i:02}"), (19 - i) as f32 * 0.05))
            .collect();
        let item_refs: Vec<(&str, f32)> = items.iter().map(|(id, s)| (id.as_str(), *s)).collect();
        let spy = Arc::new(SpyVectorOps::from_scores(&item_refs));

        // Build identical ground-truth MemTable for exact post-filter comparison.
        let gt_schema = vector_matches_schema();
        let gt_batch = RecordBatch::try_new(
            gt_schema.clone(),
            vec![
                Arc::new(StringArray::from(
                    items.iter().map(|(id, _)| id.as_str()).collect::<Vec<_>>(),
                )),
                Arc::new(Float64Array::from(
                    items.iter().map(|(_, s)| f64::from(*s)).collect::<Vec<_>>(),
                )),
                Arc::new(StringArray::from(vec!["{}"; items.len()])),
            ],
        )
        .unwrap();

        let ctx = SessionContext::new();
        ctx.register_udtf(
            "vector_search",
            Arc::new(VectorSearchTableFunction::new(spy)),
        );
        ctx.register_table(
            "ground_truth",
            Arc::new(MemTable::try_new(gt_schema, vec![vec![gt_batch]]).unwrap()),
        )
        .unwrap();

        // Selectivity bands: high (~90%), medium (~50%), low (~10%), zero (0%),
        // plus strict `>`, BETWEEN, id predicate + LIMIT.
        let predicates = [
            "WHERE score >= 0.10",
            "WHERE score >= 0.50",
            "WHERE score > 0.50",
            "WHERE score >= 0.85",
            "WHERE score > 0.99",
            "WHERE score BETWEEN 0.30 AND 0.60",
            "WHERE id = 'doc_12' LIMIT 1",
            "WHERE score >= 0.40 AND id >= 'doc_05' LIMIT 3",
        ];

        for clause in predicates {
            let ann_sql =
                format!("SELECT id, score FROM vector_search('docs', '[0.1]', 20) {clause}");
            let gt_sql = format!("SELECT id, score FROM ground_truth {clause}");

            let ann_rows =
                collect_id_scores(&ctx.sql(&ann_sql).await.unwrap().collect().await.unwrap());
            let gt_rows =
                collect_id_scores(&ctx.sql(&gt_sql).await.unwrap().collect().await.unwrap());
            assert_eq!(
                ann_rows, gt_rows,
                "FilteredAnnExec must match ground truth for clause `{clause}`"
            );
        }

        // Also verify join with a relational table runs cleanly with runtime filters enabled.
        let dim_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Utf8, false)]));
        let dim = RecordBatch::try_new(
            dim_schema.clone(),
            vec![Arc::new(StringArray::from(vec!["doc_02", "doc_15"]))],
        )
        .unwrap();
        ctx.register_table(
            "dim",
            Arc::new(MemTable::try_new(dim_schema, vec![vec![dim]]).unwrap()),
        )
        .unwrap();
        let joined = collect_id_scores(
            &ctx.sql(
                "SELECT v.id, v.score FROM vector_search('docs', '[0.1]', 20) v \
                 JOIN dim d ON v.id = d.id ORDER BY v.score DESC",
            )
            .await
            .unwrap()
            .collect()
            .await
            .unwrap(),
        );
        assert_eq!(joined.len(), 2);
        assert_eq!(joined[0].0, "doc_02");
        assert_eq!(joined[1].0, "doc_15");
    }

    #[tokio::test]
    async fn join_over_limited_vector_search_subquery_preserves_pushed_limit() {
        let spy = Arc::new(SpyVectorOps::from_scores(&[
            ("rank1", 0.99),
            ("rank2", 0.95),
            ("rank3", 0.90),
            ("rank4", 0.85),
            ("rank5", 0.80),
            ("rank6", 0.75),
        ]));
        let ctx = SessionContext::new();
        ctx.register_udtf(
            "vector_search",
            Arc::new(VectorSearchTableFunction::new(spy.clone())),
        );

        let dim_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Utf8, false)]));
        let dim = RecordBatch::try_new(
            dim_schema.clone(),
            vec![Arc::new(StringArray::from(vec!["rank5"]))],
        )
        .unwrap();
        ctx.register_table(
            "dim",
            Arc::new(MemTable::try_new(dim_schema, vec![vec![dim]]).unwrap()),
        )
        .unwrap();

        let batches = ctx
            .sql(
                "SELECT v.id, v.score FROM dim d \
                 JOIN (SELECT id, score FROM vector_search('docs', '[1.0]', 10) LIMIT 2) v \
                 ON d.id = v.id",
            )
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let rows = collect_id_scores(&batches);
        assert!(
            rows.is_empty(),
            "LIMIT 2 subquery only keeps rank1..rank2 so join against ['rank5'] must return 0 rows; got {rows:?}"
        );
        assert_eq!(
            spy.last_search().unwrap().top_k,
            2,
            "absorbed pushed_limit=Some(2) must not be wiped by post-pass dynamic filters"
        );
    }

    #[tokio::test]
    async fn order_by_score_desc_limit_topk_does_not_stall_on_dynamic_filter() {
        let spy = Arc::new(SpyVectorOps::from_scores(&[
            ("rank1", 0.99),
            ("rank2", 0.95),
            ("rank3", 0.90),
            ("rank4", 0.85),
            ("rank5", 0.80),
        ]));
        let ctx = SessionContext::new();
        ctx.register_udtf(
            "vector_search",
            Arc::new(VectorSearchTableFunction::new(spy.clone())),
        );

        let started = std::time::Instant::now();
        let batches = ctx
            .sql(
                "SELECT id, score FROM vector_search('docs', '[1.0]', 10) \
                 ORDER BY score DESC LIMIT 2",
            )
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let elapsed = started.elapsed();

        let ids: Vec<String> = collect_id_scores(&batches)
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert_eq!(ids, vec!["rank1", "rank2"]);
        assert!(
            elapsed < std::time::Duration::from_millis(200),
            "ORDER BY score DESC LIMIT 2 must not stall awaiting SortExec TopK dynamic filter; took {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn nan_existing_threshold_is_preserved_for_validation_rejection() {
        let spy = Arc::new(SpyVectorOps::from_scores(&[("a", 0.9)]));
        let search = VectorSearchExpr {
            collection: "docs".into(),
            vector_column: None,
            query_vector: vec![1.0],
            top_k: 5,
            threshold: Some(f32::NAN),
            metric: DistanceMetric::Cosine,
            filter: None,
            params: VectorSearchParams::default(),
        };
        let filter_expr = datafusion::prelude::col("score").gt_eq(datafusion::prelude::lit(0.5));
        let exec = Arc::new(
            FilteredAnnExec::try_new(
                spy,
                search,
                proximadb_runtime::PortIdentity::for_tenant("test-tenant").into_owned(),
                None,
                &[filter_expr],
                None,
            )
            .unwrap(),
        );
        assert!(
            exec.threshold().is_some_and(f32::is_nan),
            "pre-existing f32::NAN threshold must not be overwritten by pushed filter"
        );

        let ctx = SessionContext::new();
        let err = datafusion::physical_plan::collect(exec, ctx.task_ctx())
            .await
            .expect_err("VectorSearchExpr::validate() must reject preserved f32::NAN threshold");
        assert!(
            err.to_string().contains("threshold"),
            "expected validation error mentioning threshold; got: {err}"
        );
    }
}
