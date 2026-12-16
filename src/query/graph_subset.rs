//! Compatibility shim for the graph subset query runtime.
//!
//! The supported graph-subset parsing and read-only execution helpers live in
//! `proximadb-query::graph_subset`. This module preserves the historical root
//! import path while the remaining root callers migrate directly.

#![allow(unused_imports)]

pub(crate) use proximadb_query::graph_subset::{
    ExecutedGraphQuery, GraphExecutionStats, ParsedGraphQuery, SupportedGraphQueryDescriptor,
    describe_supported_graph_query, discover_default_graph_id, execute_supported_graph_query,
    execute_supported_graph_query_with_start_nodes, parse_supported_graph_query,
};
