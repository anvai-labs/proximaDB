//! Native physical operators for already admitted, immutable inputs.
//!
//! Reuse the common logical optimizer and its typed expression factories.
//! No DataFusion physical iterator is opened by this module. The physical
//! template is inspected in full before acquiring the first reader permit.

mod admission;
mod average;
mod budget;
mod casts;
mod checked;
mod display_text;
pub(crate) use display_text::wire_decimal;
mod join;
mod join_index;
mod join_order;
mod moments;
mod numeric;
mod order;
mod reduce;
mod scales;
mod scan;
mod schedule;
pub use schedule::profile::{NativePlanOccurrence, PlanProfile};
mod window;
mod wire_types;

use crate::datafusion::logical_lowering::{read_only_plan, result_labels::Labels};
use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use datafusion::execution::session_state::SessionStateBuilder;
use datafusion::physical_optimizer::{
    combine_partial_final_agg::CombinePartialFinalAggregate,
    ensure_requirements::EnsureRequirements,
};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion::{datasource::TableProvider, logical_expr::LogicalPlan};
use proximadb_execution_contracts::ExecutionOperator;
use std::collections::BTreeMap;
use std::sync::Arc;

/// The host creates these bindings after authorizing this statement. No
/// credentials, cached plans or caller SQL cross the reader boundary.
pub trait BoundInput: Send + Sync + std::fmt::Debug {
    /// Authorized logical fields, including the stable Iceberg field IDs.
    fn schema(&self) -> SchemaRef;
    /// An estimate can change the build side, never the rows returned.
    fn estimated_rows(&self) -> Option<usize> {
        None
    }
    /// Optional authorized column for a zero-width scan such as COUNT(*).
    fn count_field(&self) -> Option<usize> {
        None
    }
    /// Recheck permission and open a fresh one-shot operator for this use.
    fn scan(&self, request: ScanRequest) -> Result<Box<dyn ExecutionOperator>, String>;

    /// Optional private execution context for instrumented inputs. Always apply
    /// the same live checks as scan. No execution identity belongs in a plan.
    fn scan_scoped(
        &self,
        request: ScanRequest,
        _execution: Option<ScanExecution>,
    ) -> Result<Box<dyn ExecutionOperator>, String> {
        self.scan(request)
    }
}

/// Correlation only. Neither field conveys access to the input.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ScanExecution {
    /// Random ID acknowledged by the statement's journal.
    pub attempt_id: uuid::Uuid,
    /// One-based invocation within the attempt, independent of completion order.
    pub opening: usize,
}

/// Reader ordinals refer to the enrolled schema. Hints use transport order.
#[derive(Clone)]
pub struct ScanRequest {
    /// Positions in the binding's full schema, in transport order.
    pub projection: Vec<usize>,
    /// Exact batch contract required for this opening.
    pub transport: SchemaRef,
    /// Optional inexact constraints. A residual always enforces the SQL.
    pub pruning: Option<proximadb_relational_types::Expr>,
}

/// Explicit qualification limits. The host may lower any limit per statement.
#[derive(Clone)]
pub struct Limits {
    /// Maximum bytes of charged native statement reservations.
    pub max_bytes: usize,
    /// Maximum number of rows accepted at the final materialization.
    pub max_rows: usize,
    /// A live cancellation signal checked throughout the pipeline.
    pub cancelled: Arc<dyn Fn() -> bool + Send + Sync>,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_bytes: 256 << 20,
            max_rows: 1_000_000,
            cancelled: Arc::new(|| false),
        }
    }
}

/// One outcome per offered source stream. Binding is a prerequisite for
/// pruning, never evidence that an object or a row group was skipped.
#[derive(Debug, Default, Clone, Copy, Eq, PartialEq, serde::Serialize)]
pub struct FilterBindingCounts {
    /// Complete restriction translated for this source.
    pub bound: usize,
    /// Rejected restriction, full coverage retained.
    pub declined: usize,
    /// No outcome from the source. Never count this as a successful binding.
    pub unreported: usize,
}

/// Actual operator entries and reader deliveries, never estimates.
#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct Receipt {
    /// Physical operators actually entered, by implementation.
    pub operators: BTreeMap<&'static str, usize>,
    /// Opened reader streams, including repeated uses of the same input.
    pub scans: usize,
    /// Streams offered a safe predicate. Pruning requires separate evidence.
    pub hinted_scans: usize,
    /// These counters sum to hinted_scans, excluding unfiltered openings.
    pub filter_bindings: FilterBindingCounts,
    /// Equality or Cartesian pairs before testing any ON residual.
    pub candidate_pairs: usize,
    /// Total number of fields requested across stream openings.
    pub fields: usize,
    /// Rows delivered by the reader before exact SQL filters.
    pub rows_read: usize,
    /// Sum of Arrow array memory sizes at the reader boundary. Shared buffers
    /// may be counted multiple times. Never use this to bill storage traffic.
    pub delivered_arrow_bytes: usize,
    /// High-water mark of native reservations, excluding reader-owned leases.
    pub peak_reserved: usize,
}

/// A successful complete result. Errors never expose a partial batch list.
pub struct Output {
    /// Operator and scan accounting for this execution.
    pub receipt: Receipt,
    /// Rows in the final plan's output order.
    pub batches: Vec<RecordBatch>,
}

/// One plan per binding. The value is consumed on execution, including
/// failures, so a second call cannot inherit the first query's mutable state.
pub struct NativeQuery {
    template: Arc<dyn ExecutionPlan>,
    visible: SchemaRef,
    pub(crate) varchar: Vec<bool>,
    pub(crate) display: scales::Provided,
}

/// Local faults without an Arrow equivalent. The transport chooses the
/// corresponding error code from the cause, never from user-supplied text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NativeFailure {
    Cancelled,
    Cardinality,
}

impl std::fmt::Display for NativeFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Cancelled => "native statement cancelled",
            Self::Cardinality => "scalar subquery returned more than one row",
        })
    }
}
impl std::error::Error for NativeFailure {}
impl NativeFailure {
    fn error(self) -> datafusion::error::DataFusionError {
        datafusion::error::DataFusionError::External(Box::new(self))
    }
}

async fn lower(
    sql: &str,
    inputs: impl IntoIterator<Item = (String, Arc<dyn TableProvider>)>,
) -> datafusion::error::Result<(SessionContext, LogicalPlan, Labels)> {
    let mut builder = SessionStateBuilder::new_with_default_features();
    builder
        .expr_planners()
        .get_or_insert_with(Vec::new)
        .push(Arc::new(numeric::ExactNumbers));
    let mut config = SessionConfig::new().with_target_partitions(1);
    config.options_mut().sql_parser.parse_float_as_decimal = true;
    let state = builder
        .with_config(config)
        .with_table_function_list(vec![])
        .with_physical_optimizer_rules(vec![
            Arc::new(EnsureRequirements::new()),
            Arc::new(CombinePartialFinalAggregate::new()),
        ])
        .build();
    let ctx = SessionContext::new_with_state(state);
    ctx.register_udf(wire_types::marker());
    for function in casts::functions() {
        ctx.register_udf(function);
    }
    ctx.register_udaf(datafusion::logical_expr::AggregateUDF::from(
        average::Average::new(),
    ));
    ctx.register_udaf(datafusion::logical_expr::AggregateUDF::from(
        average::CheckedSum::new(),
    ));
    for f in moments::functions() {
        ctx.register_udaf(f);
    }
    for (name, source) in inputs {
        if ctx
            .register_table(datafusion::common::TableReference::bare(name), source)?
            .is_some()
        {
            return Err(datafusion::error::DataFusionError::Plan(
                "duplicate input".to_string(),
            ));
        }
    }
    let (plan, mut labels) = read_only_plan(&ctx, sql).await?;
    if wire_types::has_marker(&plan)? {
        labels.varchar = wire_types::columns_of(&plan)?;
    }
    let plan = casts::bind_literals(plan)?;
    admission::validate(&plan)?;
    // GROUPING consumes an analyzer-private bitmap. Resolve it before
    // adding our own projections so no later node reads a removed field.
    use datafusion::optimizer::analyzer::{
        AnalyzerRule, resolve_grouping_function::ResolveGroupingFunction,
    };
    let plan = ResolveGroupingFunction::new().analyze(plan, ctx.state().config_options())?;

    Ok((ctx, plan, labels))
}

/// Resolve SQL parameter types against the bound names before rendering
/// any untyped parameter as text. A missing type must not be guessed.
pub(crate) async fn parameter_types(
    sql: &str,
    inputs: Vec<(String, Arc<dyn TableProvider>)>,
) -> Result<std::collections::HashMap<String, Option<arrow_schema::DataType>>, String> {
    let (_, plan, _) = lower(sql, inputs).await.map_err(|e| e.to_string())?;
    let (plan, _) = scales::bind(plan, false).map_err(|e| e.to_string())?;
    plan.get_parameter_types().map_err(|e| e.to_string())
}

/// Plan a wire description using only the catalog's empty tables.
pub(crate) async fn describe(
    sql: &str,
    inputs: Vec<(String, Arc<dyn TableProvider>)>,
) -> Result<(SchemaRef, Vec<bool>), String> {
    let (_, plan, labels) = lower(sql, inputs).await.map_err(|e| e.to_string())?;
    let schema = labels.apply(Arc::new(plan.schema().as_arrow().clone()));
    scales::bind(plan, true).map_err(|e| e.to_string())?;
    let varchar = labels.varchar;
    Ok((schema, varchar))
}

impl NativeQuery {
    /// Lower a single read query and validate all branches before any scan.
    pub async fn prepare(
        sql: &str,
        inputs: impl IntoIterator<Item = (String, Arc<dyn BoundInput>)>,
    ) -> Result<Self, String> {
        Self::prepare_typed(sql, inputs, false)
            .await
            .map_err(|e| e.to_string())
    }

    pub(crate) async fn prepare_typed(
        sql: &str,
        inputs: impl IntoIterator<Item = (String, Arc<dyn BoundInput>)>,
        wire: bool,
    ) -> datafusion::error::Result<Self> {
        let sources = inputs
            .into_iter()
            .map(|(n, s)| (n, Arc::new(scan::Provider(s)) as Arc<dyn TableProvider>));
        let (ctx, plan, labels) = lower(sql, sources).await?;
        let (plan, display) = scales::bind(plan, wire)?;
        let state = ctx.state();
        let plan = state.optimize(&plan)?;
        let reordered = join_order::reorder(plan)?;
        let plan = if reordered.transformed {
            // Prune newly dead fields without running cross-join
            // elimination again. That pass can linearize a bushy join.
            use datafusion::optimizer::{OptimizerRule, optimize_projections::OptimizeProjections};
            OptimizeProjections::new()
                .rewrite(reordered.data, &state)?
                .data
        } else {
            reordered.data
        };
        // JoinSelection may swap a left anti into a right anti. Validate
        // membership on the final physical keys, before opening any scan.
        let template = state
            .query_planner()
            .create_physical_plan(&plan, &state)
            .await?;
        schedule::validate(&template)?;
        let physical = template.schema();
        let schema = if display.is_empty() {
            physical
        } else {
            let n = physical
                .fields()
                .len()
                .checked_sub(display.len())
                .ok_or_else(numeric::overflow)?;
            Arc::new(physical.project(&(0..n).collect::<Vec<_>>())?)
        };
        let visible = labels.apply(schema);
        let varchar = labels.varchar;
        Ok(Self {
            template,
            visible,
            varchar,
            display,
        })
    }

    /// Return the bound result fields without opening a reader.
    pub fn schema(&self) -> SchemaRef {
        self.visible.clone()
    }

    /// Explain layout and expression choices for the authorized caller.
    /// May contain SQL literals. Never attach this to a shared receipt.
    pub fn explain(&self) -> String {
        datafusion::physical_plan::displayable(self.template.as_ref())
            .indent(false)
            .to_string()
    }

    /// Collect a bounded, redacted plan without opening a data reader.
    /// The caller must already be entitled to inspect these inputs.
    pub fn profile(&self) -> Result<PlanProfile, String> {
        self.profile_typed().map_err(|e| e.to_string())
    }

    pub(crate) fn profile_typed(&self) -> datafusion::error::Result<PlanProfile> {
        schedule::profile::profile(&self.template)
    }

    /// Consume the plan exactly once under the supplied limits.
    pub async fn run(self, limits: Limits) -> Result<Output, String> {
        self.run_typed(limits).await.map_err(|e| e.to_string())
    }

    pub(crate) async fn run_typed(self, limits: Limits) -> datafusion::error::Result<Output> {
        self.run_for_attempt(limits, None).await
    }

    pub(crate) async fn run_for_attempt(
        self,
        limits: Limits,
        attempt: Option<uuid::Uuid>,
    ) -> datafusion::error::Result<Output> {
        let mut out = schedule::run(self.template, limits, attempt).await?;
        // Only private PGWire queries request companion scales. The adapter
        // consumes them positionally and exposes the original schema.
        if self.display.is_empty()
            && out
                .batches
                .first()
                .is_some_and(|b| b.schema() != self.visible)
        {
            out.batches = out
                .batches
                .into_iter()
                .map(|batch| {
                    let (_, columns, n) = batch.into_parts();
                    schedule::batch(self.visible.clone(), columns, n)
                })
                .collect::<datafusion::error::Result<_>>()?;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests;
