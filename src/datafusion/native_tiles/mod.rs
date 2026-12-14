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
mod join;
mod join_index;
mod join_order;
mod numeric;
mod order;
mod reduce;
mod scan;
mod schedule;
mod window;

use crate::datafusion::logical_lowering::read_only_plan;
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

/// Actual operator entries and reader deliveries, never estimates.
#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct Receipt {
    /// Physical operators actually entered, by implementation.
    pub operators: BTreeMap<&'static str, usize>,
    /// Opened reader streams, including repeated uses of the same input.
    pub scans: usize,
    /// Streams offered a safe predicate. Pruning requires separate evidence.
    pub hinted_scans: usize,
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
}

async fn lower(
    sql: &str,
    inputs: impl IntoIterator<Item = (String, Arc<dyn TableProvider>)>,
) -> Result<(SessionContext, LogicalPlan), String> {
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
    for function in casts::functions() {
        ctx.register_udf(function);
    }
    ctx.register_udaf(datafusion::logical_expr::AggregateUDF::from(
        average::Average::new(),
    ));
    ctx.register_udaf(datafusion::logical_expr::AggregateUDF::from(
        average::CheckedSum::new(),
    ));
    for (name, source) in inputs {
        if ctx
            .register_table(datafusion::common::TableReference::bare(name), source)
            .map_err(|e| e.to_string())?
            .is_some()
        {
            return Err("duplicate input".to_string());
        }
    }
    let plan = read_only_plan(&ctx, sql).await.map_err(|e| e.to_string())?;
    let plan = casts::bind_literals(plan).map_err(|e| e.to_string())?;
    admission::validate(&plan).map_err(|e| e.to_string())?;
    Ok((ctx, plan))
}

/// Plan a wire description using only the catalog's empty tables.
pub(crate) async fn describe(
    sql: &str,
    inputs: Vec<(String, Arc<dyn TableProvider>)>,
) -> Result<SchemaRef, String> {
    let (_, plan) = lower(sql, inputs).await?;
    Ok(Arc::new(plan.schema().as_arrow().clone()))
}

impl NativeQuery {
    /// Lower a single read query and validate all branches before any scan.
    pub async fn prepare(
        sql: &str,
        inputs: impl IntoIterator<Item = (String, Arc<dyn BoundInput>)>,
    ) -> Result<Self, String> {
        let sources = inputs
            .into_iter()
            .map(|(n, s)| (n, Arc::new(scan::Provider(s)) as Arc<dyn TableProvider>));
        let (ctx, plan) = lower(sql, sources).await?;
        let state = ctx.state();
        let plan = state.optimize(&plan).map_err(|e| e.to_string())?;
        let reordered = join_order::reorder(plan).map_err(|e| e.to_string())?;
        let plan = if reordered.transformed {
            // Prune newly dead fields without running cross-join
            // elimination again. That pass can linearize a bushy join.
            use datafusion::optimizer::{OptimizerRule, optimize_projections::OptimizeProjections};
            OptimizeProjections::new()
                .rewrite(reordered.data, &state)
                .map_err(|e| e.to_string())?
                .data
        } else {
            reordered.data
        };
        // JoinSelection may swap a left anti into a right anti. Validate
        // membership on the final physical keys, before opening any scan.
        let template = state
            .query_planner()
            .create_physical_plan(&plan, &state)
            .await
            .map_err(|e| e.to_string())?;
        schedule::validate(&template).map_err(|e| e.to_string())?;
        Ok(Self { template })
    }

    /// Return the bound result fields without opening a reader.
    pub fn schema(&self) -> SchemaRef {
        self.template.schema()
    }

    /// Explain layout and expression choices for the authorized caller.
    /// May contain SQL literals. Never attach this to a shared receipt.
    pub fn explain(&self) -> String {
        datafusion::physical_plan::displayable(self.template.as_ref())
            .indent(false)
            .to_string()
    }

    /// Consume the plan exactly once under the supplied limits.
    pub async fn run(self, limits: Limits) -> Result<Output, String> {
        schedule::run(self.template, limits)
            .await
            .map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests;
