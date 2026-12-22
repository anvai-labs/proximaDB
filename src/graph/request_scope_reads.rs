//! Graph reads confined to the tenant of the current request.

use super::scoped_graph_id;
use async_trait::async_trait;
use proximadb_graph_query::service::{GraphQueryReadService, GraphQueryResult};
use proximadb_kernel::error::ProximaDBError;
use proximadb_proto::proximadb_v1::{Edge, EdgeQuery, Node, NodeQuery};
use std::sync::Arc;

/// A [`GraphQueryReadService`] for query text that names graphs as the caller
/// knows them.
///
/// Inside a tenant's request it lists only that tenant's graphs, under their
/// clean names, and composes every graph id into the tenant's key with
/// [`scoped_graph_id`] — so neither a graph named in the query nor the default
/// graph picked from the listing can be another tenant's. Internal execution
/// is passed through unchanged.
///
/// Not for callers that already hold a composed key: it would be refused.
pub struct RequestScopedGraphReads<'a> {
    inner: &'a dyn GraphQueryReadService,
    tenant: Option<String>,
}

impl<'a> RequestScopedGraphReads<'a> {
    /// Scope `inner` to the current request. Without a request scope this is
    /// an error (fail closed).
    pub fn for_current_request(inner: &'a dyn GraphQueryReadService) -> anyhow::Result<Self> {
        let tenant = crate::query::request_scope::resolution_tenant("default")?;
        Ok(Self { inner, tenant })
    }

    fn key(&self, graph_id: &str) -> GraphQueryResult<String> {
        match &self.tenant {
            Some(tenant) => scoped_graph_id(tenant, graph_id)
                .map_err(|e| ProximaDBError::InvalidInput(e.to_string())),
            None => Ok(graph_id.to_string()),
        }
    }
}

#[async_trait]
impl GraphQueryReadService for RequestScopedGraphReads<'_> {
    async fn list_graphs(&self) -> GraphQueryResult<Vec<String>> {
        let graphs = self.inner.list_graphs().await?;
        Ok(match &self.tenant {
            Some(tenant) => graphs
                .iter()
                .filter_map(|key| proximadb_tenant::unscoped_resource_name(tenant, key))
                .map(str::to_string)
                .collect(),
            None => graphs,
        })
    }

    async fn get_node(&self, graph_id: &str, node_id: &str) -> GraphQueryResult<Option<Arc<Node>>> {
        self.inner.get_node(&self.key(graph_id)?, node_id).await
    }

    async fn query_nodes(
        &self,
        graph_id: &str,
        mut query: NodeQuery,
    ) -> GraphQueryResult<Vec<Arc<Node>>> {
        query.graph_id = self.key(graph_id)?;
        let key = query.graph_id.clone();
        self.inner.query_nodes(&key, query).await
    }

    async fn query_edges(
        &self,
        graph_id: &str,
        mut query: EdgeQuery,
    ) -> GraphQueryResult<Vec<Arc<Edge>>> {
        query.graph_id = self.key(graph_id)?;
        let key = query.graph_id.clone();
        self.inner.query_edges(&key, query).await
    }

    async fn traverse_reachable_with_depths(
        &self,
        graph_id: &str,
        start_node_id: &str,
        edge_type: &str,
        max_depth: u32,
    ) -> GraphQueryResult<Vec<(String, u32)>> {
        self.inner
            .traverse_reachable_with_depths(
                &self.key(graph_id)?,
                start_node_id,
                edge_type,
                max_depth,
            )
            .await
    }
}
