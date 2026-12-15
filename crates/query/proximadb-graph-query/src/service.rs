use async_trait::async_trait;
use proximadb_kernel::error::ProximaDBError;
use proximadb_proto::proximadb_v1::{
    Edge, EdgeQuery, GraphStats, Node, NodeQuery, TraversalRequest, TraversalResponse,
};
use std::sync::Arc;

/// Canonical graph-query contract result.
pub type GraphQueryResult<T> = std::result::Result<T, ProximaDBError>;

/// Narrow async read/query contract for graph-facing query runtimes.
#[async_trait]
pub trait GraphQueryReadService: Send + Sync {
    /// List known graphs so callers can discover a default target.
    async fn list_graphs(&self) -> GraphQueryResult<Vec<String>>;

    /// Fetch one node by graph and node ID.
    async fn get_node(&self, graph_id: &str, node_id: &str) -> GraphQueryResult<Option<Arc<Node>>>;

    /// Query nodes using the canonical node query contract.
    async fn query_nodes(
        &self,
        graph_id: &str,
        query: NodeQuery,
    ) -> GraphQueryResult<Vec<Arc<Node>>>;

    /// Query edges using the canonical edge query contract.
    async fn query_edges(
        &self,
        graph_id: &str,
        query: EdgeQuery,
    ) -> GraphQueryResult<Vec<Arc<Edge>>>;

    /// Single-pass bounded BFS reachability traversal from `start_node_id`
    /// along outgoing edges matching `edge_type` up to `max_depth` hops.
    ///
    /// Returns each reachable `(node_id, shortest_depth)` with
    /// `1 <= shortest_depth <= max_depth` in BFS level order. The default
    /// implementation performs ONE visited-set-bounded BFS pass over
    /// `get_node` + `query_edges` (O(V + E) total, expanding each node at
    /// most once) rather than repeating depth `1..=k` passes.
    async fn traverse_reachable_with_depths(
        &self,
        graph_id: &str,
        start_node_id: &str,
        edge_type: &str,
        max_depth: u32,
    ) -> GraphQueryResult<Vec<(String, u32)>> {
        traverse_reachable_with_depths_default(self, graph_id, start_node_id, edge_type, max_depth)
            .await
    }
}

/// Default single-pass bounded BFS reachability implementation for
/// [`GraphQueryReadService::traverse_reachable_with_depths`].
pub async fn traverse_reachable_with_depths_default<S: GraphQueryReadService + ?Sized>(
    service: &S,
    graph_id: &str,
    start_node_id: &str,
    edge_type: &str,
    max_depth: u32,
) -> GraphQueryResult<Vec<(String, u32)>> {
    if max_depth == 0 || start_node_id.is_empty() {
        return Ok(Vec::new());
    }
    let Some(start_node) = service.get_node(graph_id, start_node_id).await? else {
        return Ok(Vec::new());
    };
    let mut visited: std::collections::HashSet<String> = std::collections::HashSet::new();
    visited.insert(start_node.id.clone());
    let mut emitted: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut results: Vec<(String, u32)> = Vec::new();
    let mut frontier: Vec<String> = vec![start_node.id.clone()];

    for depth in 1..=max_depth {
        let mut next_frontier: Vec<String> = Vec::new();
        for node_id in &frontier {
            let query = EdgeQuery {
                graph_id: graph_id.to_string(),
                from_node_id: Some(node_id.clone()),
                to_node_id: None,
                edge_types: if edge_type.is_empty() {
                    Vec::new()
                } else {
                    vec![edge_type.to_string()]
                },
                ..Default::default()
            };
            let edges = service.query_edges(graph_id, query).await?;
            for edge in edges {
                let adj_id = edge.to_node_id.clone();
                if adj_id.is_empty() || emitted.contains(&adj_id) {
                    continue;
                }
                let Some(adj_node) = service.get_node(graph_id, &adj_id).await? else {
                    continue;
                };
                if emitted.insert(adj_node.id.clone()) {
                    results.push((adj_node.id.clone(), depth));
                }
                if depth < max_depth && visited.insert(adj_node.id.clone()) {
                    next_frontier.push(adj_node.id.clone());
                }
            }
        }
        frontier = next_frontier;
        if frontier.is_empty() {
            break;
        }
    }
    Ok(results)
}

/// Narrow async graph-metadata contract for planning and validation.
#[async_trait]
pub trait GraphQueryStatsService: Send + Sync {
    /// Fetch graph statistics for planning or validation.
    async fn get_stats(&self, graph_id: &str) -> GraphQueryResult<GraphStats>;
}

/// Narrow async traversal contract for graph query execution paths.
#[async_trait]
pub trait GraphQueryTraversalService: Send + Sync {
    /// Execute a graph traversal request.
    async fn traverse(
        &self,
        graph_id: &str,
        request: TraversalRequest,
    ) -> GraphQueryResult<TraversalResponse>;

    /// Fetch immediate neighbors for a node.
    async fn get_neighbors(
        &self,
        graph_id: &str,
        node_id: &str,
    ) -> GraphQueryResult<Vec<Arc<Node>>>;
}

/// Composite graph query contract for runtimes that need both declarative
/// read/query capabilities and traversal execution.
pub trait GraphQueryService: GraphQueryReadService + GraphQueryTraversalService {}

impl<T> GraphQueryService for T where T: GraphQueryReadService + GraphQueryTraversalService + ?Sized {}

/// Composite graph execution contract for execution engines that need
/// traversal plus graph metadata/statistics validation.
pub trait GraphExecutionService: GraphQueryStatsService + GraphQueryTraversalService {}

impl<T> GraphExecutionService for T where
    T: GraphQueryStatsService + GraphQueryTraversalService + ?Sized
{
}
