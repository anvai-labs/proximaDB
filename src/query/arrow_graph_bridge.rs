//! The graph Arrow bridge: conversion between graph rows and Arrow record batches.
//!
//! This module holds the implementation. A `proximadb-graph-arrow` crate was once
//! meant to hold it and existed for a while with no consumer; it was removed on
//! 2026-12-08 (#2624).

use async_trait::async_trait;
use proximadb_graph_query::{GraphQueryContext, GraphQueryRow};
use proximadb_kernel::error::VectorDBError;

// The implementation stays in this module; no crate of its own is planned.
// For now, provide stub implementations and use local QueryPlan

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
