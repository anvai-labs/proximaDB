//! # Unified Multi-Model Query Handlers
//!
//! REST endpoints for cross-model queries combining vector, graph, document,
//! and observability data.  All handlers delegate to `UnifiedQueryPort`.
//!
//! ## Endpoints
//!
//! | Endpoint | Method | Description |
//! |----------|--------|-------------|
//! | `/api/v2/unified/execute`        | POST   | Unified SQL-like query |
//! | `/api/v2/unified/multi-model`    | POST   | Structured multi-model query |
//! | `/api/v2/unified/federated`      | POST   | Federated SQL with extensions |
//! | `/api/v2/unified/distributed`    | POST   | Distributed cross-shard query |
//! | `/api/v2/unified/explain`        | POST   | Explain query plan |
//! | `/api/v2/unified/prepare`        | POST   | Cache a prepared statement |
//! | `/api/v2/unified/execute/{id}`   | POST   | Execute a prepared statement |
//! | `/api/v2/unified/prepared/{id}`  | DELETE | Delete a prepared statement |
//! | `/api/v2/unified/prepared/stats` | POST   | Prepared-statement statistics |
//!
//! The default server wires the root-crate `UnifiedQueryPort` implementation.
//! A 501 remains possible only for alternate constructions whose port reports
//! that an operation is not implemented.

use std::sync::Arc;

use axum::{
    Json, Router,
    extract::{FromRequestParts, Path, State, rejection::JsonRejection},
    http::{StatusCode, request::Parts},
    response::IntoResponse,
    routing::{delete, post},
};
use proximadb_data_model::ProximaValue;
use proximadb_records::conversions::json_to_proxima;
use proximadb_runtime::{
    InvalidQueryInput, MissingQueryIdentity, QueryDeadlineExceeded, UnifiedQueryPort,
    UnifiedQueryPortContext,
};
use proximadb_search_types::client_argument::collection_not_found;
use proximadb_tenant::ResolvedRequestIdentity;
use serde::Deserialize;
use tracing::{error, info};

use crate::rest::errors::RestError;

/// Require the identity stamped by the shared tenant middleware (ADR-087).
struct QueryIdentity(ResolvedRequestIdentity);

impl<S: Sync> FromRequestParts<S> for QueryIdentity {
    type Rejection = axum::response::Response;

    async fn from_request_parts(parts: &mut Parts, _: &S) -> Result<Self, Self::Rejection> {
        parts
            .extensions
            .get::<ResolvedRequestIdentity>()
            .filter(|identity| !identity.tenant.trim().is_empty())
            .cloned()
            .map(Self)
            .ok_or_else(|| {
                port_error_response(
                    "unified query",
                    MissingQueryIdentity(
                        "unified query has no request identity; the caller must act as a tenant",
                    )
                    .into(),
                )
            })
    }
}

impl QueryIdentity {
    fn port_context(&self) -> UnifiedQueryPortContext<'_> {
        UnifiedQueryPortContext::for_identity(proximadb_runtime::PortIdentity::from(&self.0))
    }
}

/// Await a port execution and render it: the result as JSON, a port error
/// through [`port_error_response`]. The deadline is enforced INSIDE the port
/// (`proximadb_runtime::PORT_QUERY_DEADLINE`, TD-SPINE-6 round 3) and arrives
/// here as the typed `QueryDeadlineExceeded` → 504.
async fn respond_port_result(
    op: &str,
    execution: impl std::future::Future<Output = anyhow::Result<serde_json::Value>>,
) -> axum::response::Response {
    match execution.await {
        Ok(result) => Json(result).into_response(),
        Err(e) => port_error_response(op, e),
    }
}

// ── State ─────────────────────────────────────────────────────────────────────

/// Axum state for unified multi-model query REST handlers.
#[derive(Clone)]
pub struct UnifiedQueryRestState {
    pub unified_query_port: Arc<dyn UnifiedQueryPort>,
}

// ── Request types ─────────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
struct ExecuteQueryRequest {
    query: String,
    #[serde(default)]
    parameters: Option<Vec<serde_json::Value>>,
    collection: Option<String>,
    limit: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct ExecuteFederatedRequest {
    query: String,
    #[serde(default)]
    parameters: Option<Vec<serde_json::Value>>,
}

#[derive(Debug, Deserialize)]
struct PrepareStatementRequest {
    query: String,
    name: Option<String>,
    #[serde(default)]
    cache_results: bool,
    ttl_seconds: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct ExecutePreparedRequest {
    #[serde(default)]
    parameters: Option<Vec<serde_json::Value>>,
    collection: Option<String>,
}

#[derive(Debug, Deserialize)]
struct PreparedStatsRequest {
    #[serde(default)]
    statement_ids: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct ExplainQueryRequest {
    query: String,
    collection: Option<String>,
}

// ── Helper ────────────────────────────────────────────────────────────────────

fn json_to_proxima_values(params: Option<Vec<serde_json::Value>>) -> Option<Vec<ProximaValue>> {
    params.map(|ps| ps.iter().map(json_to_proxima).collect())
}

fn not_implemented(description: &str) -> impl IntoResponse {
    (
        StatusCode::NOT_IMPLEMENTED,
        Json(serde_json::json!({
            "error": format!(
                "{description} requires QueryFacadeAdapter/UnifiedHandlers to be extracted \
                 from the root crate (Phase 9.9/9.10). Use the root-crate server endpoint \
                 /api/v1/unified/* in the meantime."
            )
        })),
    )
}

fn extract_json<T>(
    body: Result<Json<T>, JsonRejection>,
) -> Result<T, (StatusCode, Json<serde_json::Value>)> {
    body.map(|Json(value)| value).map_err(|rejection| {
        (
            rejection.status(),
            Json(serde_json::json!({ "error": rejection.body_text() })),
        )
    })
}

/// Unwrap a JSON body, returning the rejection response from the handler on
/// failure. Stamped prologue of every JSON-accepting handler below.
macro_rules! parse_body {
    ($body:expr) => {
        match extract_json($body) {
            Ok(req) => req,
            Err(response) => return response.into_response(),
        }
    };
}

/// 400 for handlers whose port call takes a SQL string: an empty/blank
/// query never reaches the port.
fn empty_query_response() -> axum::response::Response {
    (
        StatusCode::BAD_REQUEST,
        Json(serde_json::json!({ "error": "query cannot be empty" })),
    )
        .into_response()
}

/// Map a `UnifiedQueryPort` error to a response: a collection that does not
/// exist for the request → 404 in the standard error envelope; text matching
/// `not implemented`/`UNIMPLEMENTED` → 501 via [`not_implemented`] with the
/// port method name; anything else is logged and mapped to 500. The mapping
/// every handler below applies (the multi-model handler downcasts
/// `InvalidQueryInput` BEFORE delegating here — client text must not
/// masquerade as a 501).
fn port_error_response(op: &str, e: anyhow::Error) -> axum::response::Response {
    if let Some(missing) = collection_not_found(&e) {
        // The typed cause first, wherever it is in the chain: the context
        // around it says only which layer failed. Same answer as every other
        // REST route, `/api/v2/query` over this port included.
        RestError::CollectionNotFound(missing.identifier.clone()).into_response()
    } else if e.to_string().contains("not implemented") || e.to_string().contains("UNIMPLEMENTED") {
        not_implemented(op).into_response()
    } else if e.downcast_ref::<MissingQueryIdentity>().is_some() {
        // MED-3 (round-1 review): no identity and no scope → 401, not 500.
        (
            StatusCode::UNAUTHORIZED,
            Json(serde_json::json!({ "error": e.to_string() })),
        )
            .into_response()
    } else if e.downcast_ref::<QueryDeadlineExceeded>().is_some() {
        // L3 (round 3): the port deadline → 504 on every port surface.
        (
            StatusCode::GATEWAY_TIMEOUT,
            Json(serde_json::json!({ "error": e.to_string() })),
        )
            .into_response()
    } else if e.downcast_ref::<InvalidQueryInput>().is_some() {
        // MED-4 (round-1 review): the read-only policy rejection (or any
        // client-shaped query input) → 400, not 500.
        (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": e.to_string() })),
        )
            .into_response()
    } else {
        error!("{op} failed: {e}");
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": e.to_string() })),
        )
            .into_response()
    }
}

// ── Handlers ──────────────────────────────────────────────────────────────────

async fn execute_query(
    State(s): State<UnifiedQueryRestState>,
    identity: QueryIdentity,
    body: Result<Json<ExecuteQueryRequest>, JsonRejection>,
) -> impl IntoResponse {
    let req = parse_body!(body);
    if req.query.trim().is_empty() {
        return empty_query_response();
    }

    info!(
        "Unified query: {}",
        req.query.chars().take(100).collect::<String>()
    );

    let params = json_to_proxima_values(req.parameters);
    let execution = s.unified_query_port.execute_unified_query(
        req.query,
        params,
        req.collection,
        req.limit,
        identity.port_context(),
    );
    respond_port_result("execute_unified_query", execution).await
}

async fn execute_multi_model_query(
    State(s): State<UnifiedQueryRestState>,
    identity: QueryIdentity,
    body: Result<Json<serde_json::Value>, JsonRejection>,
) -> impl IntoResponse {
    let req = parse_body!(body);
    match s
        .unified_query_port
        .execute_multi_model_query(req, identity.port_context())
        .await
    {
        Ok(result) => Json(result).into_response(),
        Err(e) => {
            // Downcast FIRST: InvalidQueryInput embeds user-controlled
            // component_type text — a client error containing the words
            // 'not implemented' misrouted to 501.
            if e.downcast_ref::<InvalidQueryInput>().is_some() {
                (
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({ "error": e.to_string() })),
                )
                    .into_response()
            } else {
                port_error_response("execute_multi_model_query", e)
            }
        }
    }
}

async fn execute_federated_query(
    State(s): State<UnifiedQueryRestState>,
    identity: QueryIdentity,
    body: Result<Json<ExecuteFederatedRequest>, JsonRejection>,
) -> impl IntoResponse {
    let req = parse_body!(body);
    if req.query.trim().is_empty() {
        return empty_query_response();
    }

    let params = json_to_proxima_values(req.parameters);
    let execution =
        s.unified_query_port
            .execute_federated_query(req.query, params, identity.port_context());
    respond_port_result("execute_federated_query", execution).await
}

async fn execute_distributed_query(
    State(s): State<UnifiedQueryRestState>,
    identity: QueryIdentity,
    body: Result<Json<serde_json::Value>, JsonRejection>,
) -> impl IntoResponse {
    let req = parse_body!(body);
    let execution = s
        .unified_query_port
        .execute_distributed_query(req, identity.port_context());
    respond_port_result("execute_distributed_query", execution).await
}

async fn explain_query(
    State(s): State<UnifiedQueryRestState>,
    identity: QueryIdentity,
    body: Result<Json<ExplainQueryRequest>, JsonRejection>,
) -> impl IntoResponse {
    let req = parse_body!(body);
    match s
        .unified_query_port
        .explain_unified_query(req.query, req.collection, identity.port_context())
        .await
    {
        Ok(result) => Json(result).into_response(),
        Err(e) => port_error_response("explain_unified_query", e),
    }
}

async fn prepare_statement(
    State(s): State<UnifiedQueryRestState>,
    identity: QueryIdentity,
    body: Result<Json<PrepareStatementRequest>, JsonRejection>,
) -> impl IntoResponse {
    let req = parse_body!(body);
    match s
        .unified_query_port
        .prepare_statement(
            req.name,
            req.query,
            req.cache_results,
            req.ttl_seconds,
            identity.port_context(),
        )
        .await
    {
        Ok(statement_id) => (
            StatusCode::CREATED,
            Json(serde_json::json!({ "statement_id": statement_id })),
        )
            .into_response(),
        Err(e) => port_error_response("prepare_statement", e),
    }
}

async fn execute_prepared_statement(
    State(s): State<UnifiedQueryRestState>,
    identity: QueryIdentity,
    Path(statement_id): Path<String>,
    body: Result<Json<ExecutePreparedRequest>, JsonRejection>,
) -> impl IntoResponse {
    let req = parse_body!(body);
    let params = json_to_proxima_values(req.parameters);
    let execution = s.unified_query_port.execute_prepared(
        statement_id,
        params,
        req.collection,
        identity.port_context(),
    );
    respond_port_result("execute_prepared", execution).await
}

async fn delete_prepared_statement(
    State(s): State<UnifiedQueryRestState>,
    identity: QueryIdentity,
    Path(statement_id): Path<String>,
) -> impl IntoResponse {
    match s
        .unified_query_port
        .delete_prepared(statement_id, identity.port_context())
        .await
    {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(e) => port_error_response("delete_prepared", e),
    }
}

async fn get_prepared_stats(
    State(s): State<UnifiedQueryRestState>,
    identity: QueryIdentity,
    body: Result<Json<PreparedStatsRequest>, JsonRejection>,
) -> impl IntoResponse {
    let req = parse_body!(body);
    match s
        .unified_query_port
        .get_prepared_stats(req.statement_ids, identity.port_context())
        .await
    {
        Ok(result) => Json(result).into_response(),
        Err(e) => port_error_response("get_prepared_stats", e),
    }
}

// ── Router ────────────────────────────────────────────────────────────────────

/// Build the unified multi-model query router.
///
/// The containing router supplies the shared tenant middleware, which stamps
/// a `ResolvedRequestIdentity` extension. A missing or empty tenant identity
/// receives a 401 with the unified query JSON error envelope.
///
/// All routes delegate to `UnifiedQueryPort`.
pub fn create_multimodal_router() -> Router<UnifiedQueryRestState> {
    super::with_v1_compatibility_headers(
        Router::new()
            .route("/execute", post(execute_query))
            .route("/multi-model", post(execute_multi_model_query))
            .route("/federated", post(execute_federated_query))
            .route("/distributed", post(execute_distributed_query))
            .route("/explain", post(explain_query))
            .route("/prepare", post(prepare_statement))
            .route("/execute/{statement_id}", post(execute_prepared_statement))
            .route(
                "/prepared/{statement_id}",
                delete(delete_prepared_statement),
            )
            .route("/prepared/stats", post(get_prepared_stats)),
    )
}

// `create_explain_router` (legacy `/api/v1/sql/explain`) was removed in the
// API standardization hard-rename; SQL explain is served by the canonical
// `/api/v2/query/explain` (create_v2_router).

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::{Result, anyhow};
    use async_trait::async_trait;
    use axum::{
        body::{Body, to_bytes},
        http::{Request, header::CONTENT_TYPE},
    };
    use tower::ServiceExt;

    fn identity() -> QueryIdentity {
        QueryIdentity(ResolvedRequestIdentity {
            tenant: "tenant-a".to_owned(),
            subject: Some("alice".to_owned()),
            auth_class: proximadb_tenant::AuthClass::Authenticated,
            tenant_stable_id: Some(7),
        })
    }

    #[derive(Clone, Copy)]
    enum MockMode {
        Ok,
        NotImplemented,
        InvalidInput,
        Internal,
        Deadline,
    }

    struct MockUnifiedQueryPort {
        mode: MockMode,
    }

    impl MockUnifiedQueryPort {
        fn state(mode: MockMode) -> State<UnifiedQueryRestState> {
            State(UnifiedQueryRestState {
                unified_query_port: Arc::new(Self { mode }),
            })
        }

        fn result(&self, op: &str) -> Result<serde_json::Value> {
            match self.mode {
                MockMode::Ok => Ok(serde_json::json!({ "op": op })),
                MockMode::NotImplemented => Err(anyhow!("{op} not implemented")),
                // Kept (the handler lacks the InvalidQueryInput downcast —
                // these endpoints surface client errors as 500 today).
                MockMode::InvalidInput => {
                    // Collision control: client text must not outrank the
                    // typed error class and become a false 501.
                    Err(InvalidQueryInput(format!("{op} not implemented")).into())
                }
                MockMode::Internal => Err(anyhow!("{op} failed")),
                MockMode::Deadline => {
                    Err(QueryDeadlineExceeded(proximadb_runtime::PORT_QUERY_DEADLINE).into())
                }
            }
        }
    }

    #[async_trait]
    impl UnifiedQueryPort for MockUnifiedQueryPort {
        async fn execute_unified_query(
            &self,
            _query: String,
            _parameters: Option<Vec<ProximaValue>>,
            _collection: Option<String>,
            _limit: Option<u32>,
            _context: UnifiedQueryPortContext<'_>,
        ) -> Result<serde_json::Value> {
            self.result("execute_unified_query")
        }

        async fn execute_multi_model_query(
            &self,
            _request: serde_json::Value,
            _context: UnifiedQueryPortContext<'_>,
        ) -> Result<serde_json::Value> {
            self.result("execute_multi_model_query")
        }

        async fn execute_federated_query(
            &self,
            _query: String,
            _parameters: Option<Vec<ProximaValue>>,
            _context: UnifiedQueryPortContext<'_>,
        ) -> Result<serde_json::Value> {
            self.result("execute_federated_query")
        }

        async fn execute_distributed_query(
            &self,
            _request: serde_json::Value,
            _context: UnifiedQueryPortContext<'_>,
        ) -> Result<serde_json::Value> {
            self.result("execute_distributed_query")
        }

        async fn explain_unified_query(
            &self,
            _query: String,
            _collection: Option<String>,
            _context: UnifiedQueryPortContext<'_>,
        ) -> Result<serde_json::Value> {
            self.result("explain_unified_query")
        }

        async fn prepare_statement(
            &self,
            _name: Option<String>,
            _query: String,
            _cache_results: bool,
            _ttl_seconds: Option<u64>,
            _context: UnifiedQueryPortContext<'_>,
        ) -> Result<String> {
            match self.mode {
                MockMode::Ok => Ok("stmt-1".to_string()),
                MockMode::NotImplemented => Err(anyhow!("prepare_statement not implemented")),
                MockMode::InvalidInput => {
                    Err(InvalidQueryInput("prepare_statement input is invalid".to_string()).into())
                }
                MockMode::Internal | MockMode::Deadline => Err(anyhow!("prepare_statement failed")),
            }
        }

        async fn execute_prepared(
            &self,
            _statement_id: String,
            _parameters: Option<Vec<ProximaValue>>,
            _collection: Option<String>,
            _context: UnifiedQueryPortContext<'_>,
        ) -> Result<serde_json::Value> {
            self.result("execute_prepared")
        }

        async fn delete_prepared(
            &self,
            _statement_id: String,
            _context: UnifiedQueryPortContext<'_>,
        ) -> Result<()> {
            match self.mode {
                MockMode::Ok => Ok(()),
                MockMode::NotImplemented => Err(anyhow!("delete_prepared not implemented")),
                MockMode::InvalidInput => {
                    Err(InvalidQueryInput("delete_prepared input is invalid".to_string()).into())
                }
                MockMode::Internal | MockMode::Deadline => Err(anyhow!("delete_prepared failed")),
            }
        }

        async fn get_prepared_stats(
            &self,
            _statement_ids: Vec<String>,
            _context: UnifiedQueryPortContext<'_>,
        ) -> Result<serde_json::Value> {
            self.result("get_prepared_stats")
        }
    }

    #[test]
    fn test_json_to_proxima_values_none() {
        assert!(json_to_proxima_values(None).is_none());
    }

    #[test]
    fn test_json_to_proxima_values_primitives() {
        let params = vec![
            serde_json::json!("hello"),
            serde_json::json!(42i64),
            serde_json::json!(true),
        ];
        let result = json_to_proxima_values(Some(params)).unwrap();
        assert_eq!(result.len(), 3);
        assert!(matches!(result[0], ProximaValue::String(ref value) if value == "hello"));
        assert!(matches!(result[1], ProximaValue::Int64(42)));
        assert!(matches!(result[2], ProximaValue::Boolean(true)));
    }

    #[test]
    fn test_json_to_proxima_values_preserves_composites() {
        let params = vec![serde_json::json!({
            "tags": ["a", "b"],
            "score": 9.5,
        })];
        let result = json_to_proxima_values(Some(params)).unwrap();
        assert!(matches!(result[0], ProximaValue::Map(_)));
    }

    #[tokio::test]
    async fn handlers_validate_empty_queries_before_delegating() {
        let execute = execute_query(
            MockUnifiedQueryPort::state(MockMode::Ok),
            identity(),
            Ok(Json(ExecuteQueryRequest {
                query: " ".to_string(),
                parameters: None,
                collection: None,
                limit: None,
            })),
        )
        .await
        .into_response();
        assert_eq!(execute.status(), StatusCode::BAD_REQUEST);

        let federated = execute_federated_query(
            MockUnifiedQueryPort::state(MockMode::Ok),
            identity(),
            Ok(Json(ExecuteFederatedRequest {
                query: "\n".to_string(),
                parameters: None,
            })),
        )
        .await
        .into_response();
        assert_eq!(federated.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn handlers_return_success_for_all_unified_query_port_methods() {
        let state = MockUnifiedQueryPort::state(MockMode::Ok);

        assert_eq!(
            execute_query(
                state.clone(),
                identity(),
                Ok(Json(ExecuteQueryRequest {
                    query: "select * from docs".to_string(),
                    parameters: Some(vec![serde_json::json!("p1")]),
                    collection: Some("docs".to_string()),
                    limit: Some(10),
                })),
            )
            .await
            .into_response()
            .status(),
            StatusCode::OK
        );
        assert_eq!(
            execute_multi_model_query(
                state.clone(),
                identity(),
                Ok(Json(serde_json::json!({"vector": {}}))),
            )
            .await
            .into_response()
            .status(),
            StatusCode::OK
        );
        assert_eq!(
            execute_federated_query(
                state.clone(),
                identity(),
                Ok(Json(ExecuteFederatedRequest {
                    query: "select * from docs".to_string(),
                    parameters: Some(vec![serde_json::json!(1)]),
                })),
            )
            .await
            .into_response()
            .status(),
            StatusCode::OK
        );
        assert_eq!(
            execute_distributed_query(
                state.clone(),
                identity(),
                Ok(Json(serde_json::json!({"shards": []}))),
            )
            .await
            .into_response()
            .status(),
            StatusCode::OK
        );
        assert_eq!(
            explain_query(
                state.clone(),
                identity(),
                Ok(Json(ExplainQueryRequest {
                    query: "select * from docs".to_string(),
                    collection: Some("docs".to_string()),
                })),
            )
            .await
            .into_response()
            .status(),
            StatusCode::OK
        );
        assert_eq!(
            prepare_statement(
                state.clone(),
                identity(),
                Ok(Json(PrepareStatementRequest {
                    query: "select * from docs".to_string(),
                    name: Some("q1".to_string()),
                    cache_results: true,
                    ttl_seconds: Some(60),
                })),
            )
            .await
            .into_response()
            .status(),
            StatusCode::CREATED
        );
        assert_eq!(
            execute_prepared_statement(
                state.clone(),
                identity(),
                Path("stmt-1".to_string()),
                Ok(Json(ExecutePreparedRequest {
                    parameters: Some(vec![serde_json::json!(true)]),
                    collection: Some("docs".to_string()),
                })),
            )
            .await
            .into_response()
            .status(),
            StatusCode::OK
        );
        assert_eq!(
            delete_prepared_statement(state.clone(), identity(), Path("stmt-1".to_string()))
                .await
                .into_response()
                .status(),
            StatusCode::NO_CONTENT
        );
        assert_eq!(
            get_prepared_stats(
                state,
                identity(),
                Ok(Json(PreparedStatsRequest {
                    statement_ids: vec!["stmt-1".to_string()],
                })),
            )
            .await
            .into_response()
            .status(),
            StatusCode::OK
        );
    }

    #[tokio::test]
    async fn handlers_map_not_implemented_and_internal_errors_to_expected_statuses() {
        let not_implemented = execute_multi_model_query(
            MockUnifiedQueryPort::state(MockMode::NotImplemented),
            identity(),
            Ok(Json(serde_json::json!({}))),
        )
        .await
        .into_response();
        assert_eq!(not_implemented.status(), StatusCode::NOT_IMPLEMENTED);

        let invalid_input = execute_multi_model_query(
            MockUnifiedQueryPort::state(MockMode::InvalidInput),
            identity(),
            Ok(Json(serde_json::json!({}))),
        )
        .await
        .into_response();
        assert_eq!(invalid_input.status(), StatusCode::BAD_REQUEST);

        let internal = execute_distributed_query(
            MockUnifiedQueryPort::state(MockMode::Internal),
            identity(),
            Ok(Json(serde_json::json!({}))),
        )
        .await
        .into_response();
        assert_eq!(internal.status(), StatusCode::INTERNAL_SERVER_ERROR);
    }

    /// A missing collection is 404 `collection_not_found`, naming it, however
    /// deep the typed cause is — also when its name reads like the 501 text.
    #[tokio::test]
    async fn missing_collection_maps_to_not_found_under_any_context() {
        for name in ["docs", "not implemented"] {
            let cause = proximadb_search_types::client_argument::CollectionNotFound::new(name);
            let response = port_error_response(
                "execute_federated_query",
                anyhow::Error::new(cause)
                    .context("federated_query failed")
                    .context("sql authority execution failed"),
            );
            assert_eq!(response.status(), StatusCode::NOT_FOUND);
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(body["error"]["type"], "collection_not_found");
            assert_eq!(
                body["error"]["message"],
                format!("Collection not found: {name}")
            );
        }
    }

    /// L3 (round 3): the port's typed deadline is a 504 on every unified
    /// surface (including multi-model, which has its own error arm).
    #[tokio::test]
    async fn port_deadline_maps_to_gateway_timeout_on_every_unified_surface() {
        let state = || MockUnifiedQueryPort::state(MockMode::Deadline);
        let multi_model =
            execute_multi_model_query(state(), identity(), Ok(Json(serde_json::json!({}))))
                .await
                .into_response();
        assert_eq!(multi_model.status(), StatusCode::GATEWAY_TIMEOUT);
        let distributed =
            execute_distributed_query(state(), identity(), Ok(Json(serde_json::json!({}))))
                .await
                .into_response();
        assert_eq!(distributed.status(), StatusCode::GATEWAY_TIMEOUT);
        let execute = execute_query(
            state(),
            identity(),
            Ok(Json(ExecuteQueryRequest {
                query: "SELECT 1".to_string(),
                parameters: None,
                collection: None,
                limit: None,
            })),
        )
        .await
        .into_response();
        assert_eq!(execute.status(), StatusCode::GATEWAY_TIMEOUT);
    }

    #[tokio::test]
    async fn every_unified_route_requires_resolved_identity() {
        let router =
            create_multimodal_router().with_state(MockUnifiedQueryPort::state(MockMode::Ok).0);
        for (method, uri) in [
            ("POST", "/execute"),
            ("POST", "/multi-model"),
            ("POST", "/federated"),
            ("POST", "/distributed"),
            ("POST", "/explain"),
            ("POST", "/prepare"),
            ("POST", "/execute/test-statement"),
            ("DELETE", "/prepared/test-statement"),
            ("POST", "/prepared/stats"),
        ] {
            let response = router
                .clone()
                .oneshot(
                    Request::builder()
                        .method(method)
                        .uri(uri)
                        .header(CONTENT_TYPE, "application/json")
                        .body(Body::from(r#"{"query":"SELECT 1"}"#))
                        .expect("build request"),
                )
                .await
                .expect("execute request");
            assert_eq!(
                response.status(),
                StatusCode::UNAUTHORIZED,
                "{method} {uri}"
            );
        }
    }

    #[tokio::test]
    async fn unified_query_rejects_blank_resolved_tenant() {
        let mut blank = identity().0;
        blank.tenant = " ".to_owned();
        let response = create_multimodal_router()
            .with_state(MockUnifiedQueryPort::state(MockMode::Ok).0)
            .layer(axum::Extension(blank))
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/execute")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(r#"{"query":"SELECT 1"}"#))
                    .expect("build request"),
            )
            .await
            .expect("execute request");
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn json_rejections_use_bare_error_envelope() {
        let router = create_multimodal_router()
            .with_state(MockUnifiedQueryPort::state(MockMode::Ok).0)
            .layer(axum::Extension(identity().0));
        let cases = [
            ("application/json", "{\"query\":", StatusCode::BAD_REQUEST),
            (
                "text/plain",
                "{\"query\":\"select 1\"}",
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
            ),
            ("application/json", "{}", StatusCode::UNPROCESSABLE_ENTITY),
        ];

        for (content_type, body, expected_status) in cases {
            let response = router
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/execute")
                        .header(CONTENT_TYPE, content_type)
                        .body(Body::from(body))
                        .expect("build request"),
                )
                .await
                .expect("execute request");

            assert_eq!(response.status(), expected_status);
            assert_eq!(
                response
                    .headers()
                    .get(CONTENT_TYPE)
                    .and_then(|value| value.to_str().ok()),
                Some("application/json")
            );
            let bytes = to_bytes(response.into_body(), usize::MAX)
                .await
                .expect("read response body");
            let body: serde_json::Value =
                serde_json::from_slice(&bytes).expect("decode response JSON");
            assert!(body.get("error").and_then(|value| value.as_str()).is_some());
        }
    }

    #[test]
    fn unified_query_routers_construct() {
        let _multimodal = create_multimodal_router();
    }
}
