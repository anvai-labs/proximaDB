//! Native physical operators for already admitted, immutable inputs.
//!
//! Reuse the common logical optimizer and its typed expression factories.
//! No DataFusion physical iterator is opened by this module. The physical
//! template is inspected in full before acquiring the first reader permit.

mod scan;
mod schedule;
mod reduce;
mod order;
mod join;
mod join_index;
mod window;

use crate::datafusion::logical_lowering::read_only_plan;
use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use datafusion::execution::session_state::SessionStateBuilder;
use datafusion::physical_optimizer::{
    combine_partial_final_agg::CombinePartialFinalAggregate, ensure_requirements::EnsureRequirements,
};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::prelude::{SessionConfig,SessionContext};
use proximadb_execution_contracts::ExecutionOperator;
use std::collections::BTreeMap;
use std::sync::Arc;

/// The host creates these bindings after authorizing this statement. No
/// credentials, cached plans or caller SQL cross the reader boundary.
pub trait BoundInput: Send + Sync + std::fmt::Debug {
    fn schema(&self) -> SchemaRef;
    /// An estimate can change the build side, never the rows returned.
    fn estimated_rows(&self) -> Option<usize> { None }
    /// Optional authorized column for a zero-width scan such as COUNT(*).
    fn count_field(&self) -> Option<usize> { None }
    /// Recheck permission and open a fresh one-shot operator for this use.
    fn scan(&self, request: ScanRequest) -> Result<Box<dyn ExecutionOperator>,String>;
}

/// Reader ordinals refer to the enrolled schema. Hints use transport order.
#[derive(Clone)]
pub struct ScanRequest {
    pub projection: Vec<usize>,
    pub transport: SchemaRef,
    pub pruning: Option<proximadb_relational_types::Expr>,
}

/// Explicit qualification limits. The host may lower any limit per statement.
#[derive(Clone)]
pub struct Limits {
    pub max_bytes: usize,
    pub max_rows: usize,
    pub cancelled: Arc<dyn Fn()->bool+Send+Sync>,
}

impl Default for Limits {
    fn default()->Self {
        Self{max_bytes:256<<20,max_rows:1_000_000,cancelled:Arc::new(||false)}
    }
}

/// Actual operator entries and reader deliveries, never estimates.
#[derive(Debug, Default, Clone, serde::Serialize)]
pub struct Receipt {
    pub operators:BTreeMap<&'static str,usize>,
    pub scans:usize,
    pub hinted_scans:usize,
    pub fields:usize,
    pub rows_read:usize,
    pub bytes_read:usize,
    pub peak_reserved:usize,
}

pub struct Output {
    pub receipt: Receipt,
    pub batches: Vec<RecordBatch>,
}

/// One plan per binding. The value is consumed on execution, including
/// failures, so a second call cannot inherit the first query's mutable state.
pub struct NativeQuery {
    template:Arc<dyn ExecutionPlan>,
}

impl NativeQuery {
    pub async fn prepare(sql:&str, inputs:impl IntoIterator<Item=(String,Arc<dyn BoundInput>)>)->Result<Self,String>{
        let state=SessionStateBuilder::new_with_default_features()
            .with_config(SessionConfig::new().with_target_partitions(1))
            .with_table_function_list(vec![])
            .with_physical_optimizer_rules(vec![
                Arc::new(EnsureRequirements::new()),
                Arc::new(CombinePartialFinalAggregate::new()),
            ]).build();
        let ctx=SessionContext::new_with_state(state);
        for (name,source) in inputs {
            if ctx.register_table(name,Arc::new(scan::Provider(source))).map_err(|e|e.to_string())?.is_some(){
                return Err("duplicate input".to_string());
            }
        }
        let plan=read_only_plan(&ctx,sql).await.map_err(|e|e.to_string())?;
        let state=ctx.state();
        let plan=state.optimize(&plan).map_err(|e|e.to_string())?;
        plan.apply_with_subqueries(|op|{
            if matches!(op,datafusion::logical_expr::LogicalPlan::Join(j) if j.null_aware){
                return Err(datafusion::error::DataFusionError::NotImplemented("null-aware join needs three-valued membership".into()));
            }
            Ok(datafusion::common::tree_node::TreeNodeRecursion::Continue)
        }).map_err(|e|e.to_string())?;
        let template=state.query_planner().create_physical_plan(&plan,&state).await.map_err(|e|e.to_string())?;
        schedule::validate(&template).map_err(|e|e.to_string())?;
        Ok(Self{template})
    }

    pub fn schema(&self)->SchemaRef { self.template.schema() }

    pub async fn run(self,limits:Limits)->Result<Output,String>{
        schedule::run(self.template,limits).await.map_err(|e|e.to_string())
    }
}

#[cfg(test)]
mod tests;
