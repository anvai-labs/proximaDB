//! Compatibility shim for a `proximadb-graph-arrow` crate that was removed on
//! 2026-12-08 (#2624); it had no consumer. What remains here is the type and trait
//! surface with stub implementations: no graph-to-Arrow conversion is wired.

use async_trait::async_trait;
use proximadb_graph_query::{GraphQueryContext, GraphQueryRow};
use proximadb_kernel::error::VectorDBError;

// Stubs, built on the local `QueryPlan`.

/// Backwards-compat alias for [`QueryGraphArrowBridge`].
pub type GraphArrowBridge = QueryGraphArrowBridge;

/// Graph Arrow bridge
#[derive(Debug, Clone)]
pub struct QueryGraphArrowBridge;

/// Graph Arrow query executor trait
#[async_trait]
pub trait GraphArrowQueryExecutor: Send + Sync {
    async fn execute_query_rows(
        &self,
        plan: &crate::graph::query::planner::GraphQueryPlan,
        context: &GraphQueryContext,
    ) -> Result<Vec<GraphQueryRow>, VectorDBError>;
}

/// Graph Arrow result
#[derive(Debug, Clone)]
pub struct GraphArrowResult {
    pub rows: Vec<GraphQueryRow>,
}

/// Graph column
#[derive(Debug, Clone)]
pub struct GraphColumn {
    pub name: String,
    pub values: Vec<arrow::array::ArrayRef>,
}

/// Graph schema
#[derive(Debug, Clone)]
pub struct GraphSchema {
    pub columns: Vec<GraphColumn>,
}

// Re-export local QueryPlan for compatibility
pub use crate::graph::query::planner::GraphQueryPlan;

#[async_trait]
impl GraphArrowQueryExecutor for crate::graph::query::executor::QueryExecutor {
    async fn execute_query_rows(
        &self,
        _plan: &crate::graph::query::planner::GraphQueryPlan,
        _context: &GraphQueryContext,
    ) -> Result<Vec<GraphQueryRow>, VectorDBError> {
        Ok(vec![])
    }
}
