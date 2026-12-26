// Copyright (C) 2025 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! In-process `ReferenceBackend` (ADR-037 Decision 5).
//!
//! Projects the reference MCP tools onto the engine's existing services by
//! calling them **directly** (no REST/gRPC self-hop): catalog list/describe via
//! [`ApiHandlersPort`], the statistics envelope via the resident
//! `statistics_registry`, and explain/search via the [`UnifiedQueryPort`] (which
//! already returns `serde_json::Value`). The `event` tool appends to the ADR-022
//! auditable `EventLogEngine`, and `memory` runs a scoped semantic search (read)
//! over agent memory via a `VectorMemoryStore` — both shared from
//! `SharedServices`. `checkpoint` is event-sourced over the same `EventLogEngine`
//! via `AgentCheckpointStore` (TD-MCP-1 phase MCP-1d). Memory *store*/put remains
//! LLM-gated (TD-101) and is not offered on this surface — the tool description
//! says so rather than fabricating.

use crate::core::statistics::{StatisticsSummary, statistics_registry};
use crate::proto::proximadb_v1::{CollectionOperation, CollectionRequest};
use crate::services::VectorOperationsService;
use crate::services::agent_checkpoint::{AgentCheckpointStore, CheckpointPut, CheckpointScope};
use crate::services::agent_memory::{
    EmbeddingServiceEmbedder, ExtractedFact, MemoryStore, MemoryWriteScope, VectorMemoryStore,
};
use crate::storage::engines::eventlog::{Event, EventLogEngine};
use async_trait::async_trait;
use proximadb_data_model::MemoryType;
use proximadb_mcp::{BackendError, ReferenceBackend};
use proximadb_runtime::{ApiHandlersPort, UnifiedQueryPort};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Arc;

/// A `ReferenceBackend` that calls the engine's in-process services directly.
pub struct EngineBackend {
    api_handlers: Arc<dyn ApiHandlersPort>,
    query: Option<Arc<dyn UnifiedQueryPort>>,
    /// ADR-022 auditable event log — backs the `event` tool. `None` disables it
    /// (the engine failed to initialize), and `event` reports so explicitly.
    event_log: Option<Arc<EventLogEngine>>,
    /// Vector operations service — backs the `memory` search (read) tool via a
    /// `VectorMemoryStore`. `None` disables it.
    vector_ops: Option<Arc<VectorOperationsService>>,
    /// Tenant the MCP surface operates as. Stage 1 uses a single configured
    /// tenant (or the port default when `None`); per-request tenant scoping from
    /// MCP auth is a later refinement.
    tenant: Option<String>,
}

impl EngineBackend {
    pub fn new(
        api_handlers: Arc<dyn ApiHandlersPort>,
        query: Option<Arc<dyn UnifiedQueryPort>>,
        event_log: Option<Arc<EventLogEngine>>,
        vector_ops: Option<Arc<VectorOperationsService>>,
        tenant: Option<String>,
    ) -> Self {
        Self {
            api_handlers,
            query,
            event_log,
            vector_ops,
            tenant,
        }
    }

    fn tenant(&self) -> Option<&str> {
        self.tenant.as_deref()
    }

    fn collection_request(
        op: CollectionOperation,
        collection_id: Option<String>,
    ) -> CollectionRequest {
        CollectionRequest {
            operation: op as i32,
            collection_id,
            collection_config: None,
            query_params: Default::default(),
            options: Default::default(),
            migration_config: Default::default(),
        }
    }
}

fn require_str(args: &Value, key: &str) -> Result<String, BackendError> {
    args.get(key)
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .ok_or_else(|| BackendError::not_found(format!("missing required string arg `{key}`")))
}

/// The `query` arg as a query string (a string is used verbatim; any other
/// non-null value is serialized — the engine routes/parses it).
fn query_string(args: &Value) -> Result<String, BackendError> {
    match args.get("query") {
        Some(Value::String(s)) => Ok(s.clone()),
        Some(v) if !v.is_null() => Ok(v.to_string()),
        _ => Err(BackendError::not_found(
            "missing required `query` (a query string)".to_string(),
        )),
    }
}

#[async_trait]
impl ReferenceBackend for EngineBackend {
    async fn list_collections(&self, _args: &Value) -> Result<Value, BackendError> {
        let req = Self::collection_request(CollectionOperation::CollectionList, None);
        let resp = self
            .api_handlers
            .handle_collection_operation_for_tenant(req, self.tenant())
            .await
            .map_err(|e| BackendError::internal(format!("list collections failed: {e}")))?;
        let collections: Vec<Value> = resp
            .collections
            .into_iter()
            .map(|c| {
                let cfg = c.config.unwrap_or_default();
                let stats = c.stats.unwrap_or_default();
                let id = if c.id.is_empty() { cfg.name.clone() } else { c.id };
                json!({ "collection_id": id, "name": cfg.name, "record_count": stats.vector_count.max(0) })
            })
            .collect();
        Ok(json!({ "collections": collections }))
    }

    async fn describe(&self, args: &Value) -> Result<Value, BackendError> {
        let id = require_str(args, "collection_id")?;
        let req = Self::collection_request(CollectionOperation::CollectionGet, Some(id.clone()));
        let resp = self
            .api_handlers
            .handle_collection_operation_for_tenant(req, self.tenant())
            .await
            .map_err(|e| BackendError::internal(format!("describe failed: {e}")))?;
        let c = resp
            .collection
            .ok_or_else(|| BackendError::not_found(format!("collection `{id}` not found")))?;
        let cfg = c.config.unwrap_or_default();
        let stats = c.stats.unwrap_or_default();
        Ok(json!({
            "collection_id": if c.id.is_empty() { id } else { c.id },
            "name": cfg.name,
            "dimension": cfg.dimension,
            "record_count": stats.vector_count.max(0),
            "storage_size_bytes": stats.data_size_bytes.max(0),
            "index_size_bytes": stats.index_size_bytes.max(0),
        }))
    }

    async fn stats(&self, args: &Value) -> Result<Value, BackendError> {
        let id = require_str(args, "collection_id")?;
        // TD-COLLNAME-1: the statistics registry is keyed by the collection's
        // canonical id and knows no tenant, so the collection is resolved in
        // this surface's tenant first — a name means that tenant's collection
        // (two tenants may hold one name), and an id this tenant may not
        // resolve is "not found", never another tenant's figures.
        let collection = self
            .api_handlers
            .handle_collection_operation_for_tenant(
                Self::collection_request(CollectionOperation::CollectionGet, Some(id.clone())),
                self.tenant(),
            )
            .await
            .map_err(|e| BackendError::internal(format!("collection lookup failed: {e}")))?
            .collection
            .ok_or_else(|| BackendError::not_found(format!("collection `{id}` not found")))?;
        let key = if collection.id.is_empty() {
            id
        } else {
            collection.id
        };
        // Resident envelope from the flush/compaction write boundary; an empty
        // (epoch-watermark) envelope when no snapshot has populated one yet.
        let envelope = statistics_registry()
            .envelope(&key)
            .unwrap_or_else(|| StatisticsSummary::new(&key).to_envelope());
        serde_json::to_value(&envelope)
            .map_err(|e| BackendError::internal(format!("serialize envelope failed: {e}")))
    }

    async fn explain(&self, args: &Value) -> Result<Value, BackendError> {
        let id = require_str(args, "collection_id")?;
        let q = query_string(args)?;
        let port = self
            .query
            .as_ref()
            .ok_or_else(|| BackendError::internal("query facade not available".to_string()))?;
        // The MCP session acts as its configured tenant (default when none).
        // ADR-098 D5 / TD-SPINE-6: the tenant travels as DATA on the port
        // context; the task-local scope stays wrapped as the fallback for the
        // federated lowering path.
        let tenant = self
            .tenant
            .clone()
            .unwrap_or_else(|| proximadb_tenant::DEFAULT_TENANT.to_string());
        let context = proximadb_runtime::UnifiedQueryPortContext::for_identity(
            proximadb_runtime::PortIdentity::for_tenant(&tenant),
        );
        crate::query::request_scope::with_request_tenant(
            tenant.clone(),
            port.explain_unified_query(q, Some(id), context),
        )
        .await
        .map_err(|e| BackendError::internal(format!("explain failed: {e}")))
    }

    async fn search(&self, args: &Value) -> Result<Value, BackendError> {
        let id = require_str(args, "collection_id")?;
        let q = query_string(args)?;
        let limit = args.get("k").and_then(Value::as_u64).map(|k| k as u32);
        let port = self
            .query
            .as_ref()
            .ok_or_else(|| BackendError::internal("query facade not available".to_string()))?;
        let tenant = self
            .tenant
            .clone()
            .unwrap_or_else(|| proximadb_tenant::DEFAULT_TENANT.to_string());
        let context = proximadb_runtime::UnifiedQueryPortContext::for_identity(
            proximadb_runtime::PortIdentity::for_tenant(&tenant),
        );
        crate::query::request_scope::with_request_tenant(
            tenant.clone(),
            port.execute_unified_query(q, None, Some(id), limit, context),
        )
        .await
        .map_err(|error| {
            // L3 (round 2): client-shaped rejections are INVALID_PARAMS
            // (JSON-RPC -32602), not INTERNAL — the read-only policy and the
            // query-shape rejections are caller errors.
            if error
                .downcast_ref::<proximadb_runtime::InvalidQueryInput>()
                .is_some()
            {
                BackendError::invalid_params(format!("search rejected: {error}"))
            } else if error
                .downcast_ref::<proximadb_runtime::MissingQueryIdentity>()
                .is_some()
            {
                BackendError::invalid_params(format!("search has no tenant identity: {error}"))
            } else if error
                .downcast_ref::<proximadb_runtime::QueryDeadlineExceeded>()
                .is_some()
            {
                // L3 (round 3): JSON-RPC has no timeout code; the port
                // deadline is reported as an internal error that names it.
                BackendError::internal(format!("search deadline exceeded: {error}"))
            } else {
                BackendError::internal(format!("search failed: {error}"))
            }
        })
    }

    async fn memory(&self, args: &Value) -> Result<Value, BackendError> {
        // MCP-1b: semantic search (read) over agent memory via `VectorMemoryStore`
        // (embeds the query, scoped vector search). Store/put is LLM-gated
        // (TD-101) and remains unwired.
        let vector_ops = self.vector_ops.as_ref().ok_or_else(|| {
            BackendError::internal("vector operations service unavailable".to_string())
        })?;
        let collection = require_str(args, "collection_id")?;
        let query = require_str(args, "query")?;
        // Fail-closed: memory search MUST be tenant-scoped (shared-collection
        // isolation), mirroring `MemoryAqlSource`.
        let tenant_id = args
            .get("tenant_id")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| self.tenant.clone())
            .filter(|t| !t.trim().is_empty())
            .ok_or_else(|| {
                BackendError::not_found(
                    "memory search requires a non-empty `tenant_id` (fail-closed isolation)"
                        .to_string(),
                )
            })?;
        let session_id = args
            .get("session_id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let actor = args
            .get("actor")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let k = args.get("k").and_then(Value::as_u64).unwrap_or(10);
        // Shared server top_k cap (TD-SECSCAN-1 §5): reject at the boundary as
        // invalid params (client error) before embedding the query; the search
        // authority (`unified_search_v1`) enforces it again.
        proximadb_search_types::top_k_limit::check_top_k(k)
            .map_err(|e| BackendError::invalid_params(e.to_string()))?;
        let k = k as usize;

        // The collection resolves in the session's configured tenant
        // (TD-COLLNAME-1), never in the caller-supplied `tenant_id`, which
        // only filters records.
        let store = VectorMemoryStore::new(vector_ops.clone(), Arc::new(EmbeddingServiceEmbedder))
            .with_collection_tenant(self.tenant().unwrap_or(proximadb_tenant::DEFAULT_TENANT));
        let scope = MemoryWriteScope {
            collection,
            tenant_id,
            actor,
            session_id,
        };
        let fact = ExtractedFact {
            text: query,
            memory_type: MemoryType::Fact,
        };
        let hits = store
            .retrieve_similar(&scope, &fact, k)
            .await
            .map_err(|e| BackendError::internal(format!("memory search failed: {e}")))?;
        let items: Vec<Value> = hits
            .into_iter()
            .map(|h| {
                json!({
                    "id": h.id,
                    "text": h.text,
                    "score": h.score,
                    "memory_type": h.memory_type.map(|t| format!("{t:?}")),
                })
            })
            .collect();
        Ok(json!({ "hits": items }))
    }
    /// MCP-1d: agent checkpoint save/get/list, event-sourced over the ADR-022
    /// event log (`AgentCheckpointStore`). Tenant scope is fail-closed, matching
    /// the `memory` tool.
    async fn checkpoint(&self, args: &Value) -> Result<Value, BackendError> {
        let log = self.event_log.as_ref().ok_or_else(|| {
            BackendError::internal(
                "checkpoint unavailable (EventLogEngine failed to initialize)".to_string(),
            )
        })?;
        let tenant_id = args
            .get("tenant_id")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| self.tenant.clone())
            .filter(|t| !t.trim().is_empty())
            .ok_or_else(|| {
                BackendError::not_found(
                    "checkpoint requires a non-empty `tenant_id` (fail-closed isolation)"
                        .to_string(),
                )
            })?;
        let thread_id = require_str(args, "thread_id")?;
        let checkpoint_ns = args
            .get("checkpoint_ns")
            .and_then(Value::as_str)
            .map(str::to_string);
        let scope = CheckpointScope::new(tenant_id, checkpoint_ns, thread_id);
        let store = AgentCheckpointStore::new(log.clone());
        let op = args.get("op").and_then(Value::as_str).unwrap_or("save");

        let bad = |e: anyhow::Error| BackendError::not_found(e.to_string());
        match op {
            "save" | "put" => {
                let checkpoint = args.get("checkpoint").cloned().ok_or_else(|| {
                    BackendError::not_found("`save` requires a `checkpoint` payload".to_string())
                })?;
                let put = CheckpointPut {
                    checkpoint_id: args
                        .get("checkpoint_id")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                    parent_checkpoint_id: args
                        .get("parent_checkpoint_id")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                    checkpoint,
                    metadata: args.get("metadata").cloned().unwrap_or(Value::Null),
                    writes: args
                        .get("writes")
                        .and_then(Value::as_array)
                        .cloned()
                        .unwrap_or_default(),
                };
                let saved = store.save(&scope, put).await.map_err(bad)?;
                Ok(json!({
                    "checkpoint_id": saved.checkpoint_id,
                    "config": saved.config(&scope),
                }))
            }
            "get" | "restore" => {
                let id = args.get("checkpoint_id").and_then(Value::as_str);
                match store.get(&scope, id).await.map_err(bad)? {
                    Some(c) => Ok(json!({
                        "found": true,
                        "checkpoint_id": c.checkpoint_id,
                        "parent_checkpoint_id": c.parent_checkpoint_id,
                        "checkpoint": c.checkpoint,
                        "metadata": c.metadata,
                        "writes": c.writes,
                        "config": c.config(&scope),
                    })),
                    None => Ok(json!({ "found": false })),
                }
            }
            "list" => {
                let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(20) as usize;
                let items: Vec<Value> = store
                    .list(&scope, limit)
                    .await
                    .map_err(bad)?
                    .into_iter()
                    .map(|c| {
                        json!({
                            "checkpoint_id": c.checkpoint_id,
                            "parent_checkpoint_id": c.parent_checkpoint_id,
                            "sequence": c.sequence,
                        })
                    })
                    .collect();
                Ok(json!({ "checkpoints": items }))
            }
            other => Err(BackendError::not_found(format!(
                "unknown checkpoint op `{other}` (expected save|get|list)"
            ))),
        }
    }
    async fn event(&self, args: &Value) -> Result<Value, BackendError> {
        let log = self.event_log.as_ref().ok_or_else(|| {
            BackendError::internal(
                "event log unavailable (EventLogEngine failed to initialize)".to_string(),
            )
        })?;
        // The entity/stream the event belongs to (accept `entity_id`, else `collection_id`).
        let entity_id =
            require_str(args, "entity_id").or_else(|_| require_str(args, "collection_id"))?;
        let event_type = require_str(args, "event_type")?;
        let data = args.get("data").cloned().unwrap_or(Value::Null);
        let metadata = match args.get("metadata") {
            Some(Value::Object(m)) => m.clone().into_iter().collect::<HashMap<String, Value>>(),
            _ => HashMap::new(),
        };
        let causation_id = args
            .get("causation_id")
            .and_then(Value::as_str)
            .map(str::to_string);
        let event = Event {
            sequence: 0, // assigned by append_event
            entity_id,
            event_type,
            data,
            timestamp: chrono::Utc::now(),
            causation_id,
            metadata,
        };
        let appended = log
            .append_event(event)
            .await
            .map_err(|e| BackendError::internal(format!("append_event failed: {e}")))?;
        Ok(json!({
            "sequence": appended.sequence,
            "entity_id": appended.entity_id,
            "event_type": appended.event_type,
            "timestamp": appended.timestamp.to_rfc3339(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proto::proximadb_v1::{
        CollectionConfig, VectorBatchRequest, VectorOperationResponse,
    };
    use proximadb_runtime::UnifiedHandlers;

    /// The MCP tools under test never reach vector operations.
    struct NoVectorOps;

    #[async_trait]
    impl proximadb_runtime::VectorOpsPort for NoVectorOps {
        async fn search(
            &self,
            _request: crate::proto::proximadb_v1::VectorSearchRequest,
            _identity: proximadb_runtime::PortIdentity<'_>,
        ) -> anyhow::Result<VectorOperationResponse> {
            Ok(VectorOperationResponse::default())
        }

        async fn batch_upsert(
            &self,
            _request: VectorBatchRequest,
            _tenant_id: Option<&str>,
        ) -> anyhow::Result<VectorOperationResponse> {
            Ok(VectorOperationResponse::default())
        }

        async fn get_vector(
            &self,
            _collection_id: &str,
            _vector_id: &str,
            _include_vector: bool,
            _include_metadata: bool,
            _tenant_id: Option<&str>,
        ) -> anyhow::Result<VectorOperationResponse> {
            Ok(VectorOperationResponse::default())
        }

        async fn flush_all(&self) -> anyhow::Result<()> {
            Ok(())
        }

        async fn metrics(&self) -> anyhow::Result<Value> {
            Ok(json!({}))
        }
    }

    /// TD-COLLNAME-1: the MCP surface acts as ONE tenant (its configured one).
    /// With two tenants holding `x`, list, describe and stats answer that
    /// tenant's `x` only: by name its own, and the other tenant's id is "not
    /// found" — never the other tenant's collection or its statistics.
    #[tokio::test]
    async fn mcp_reads_answer_the_configured_tenants_collection_only() -> anyhow::Result<()> {
        let fixture = crate::services::collection::same_name_fixture_tests::held_by_three_tenants(
            "x",
            |_: &str| CollectionConfig {
                dimension: 8,
                ..Default::default()
            },
        )
        .await?;
        // Each collection's statistics are published under its own id.
        for (tenant, rows) in [("acme", 11u64), ("globex", 22u64)] {
            statistics_registry().update(&fixture.id(tenant), |summary| {
                summary.set_record_count(rows)
            });
        }
        let handlers = std::sync::Arc::new(UnifiedHandlers::new(
            fixture.service.clone() as std::sync::Arc<dyn proximadb_runtime::CollectionPort>,
            std::sync::Arc::new(NoVectorOps),
            None,
        ));
        let backend = EngineBackend::new(handlers, None, None, None, Some("acme".to_string()));

        // list: acme's x, and nothing of globex's. (`BackendError` is a plain
        // `{code, message}` record, so a failure is named rather than converted.)
        let unwrapping = |result: Result<Value, BackendError>| {
            result.map_err(|error| anyhow::anyhow!("{error:?}"))
        };
        let listed = unwrapping(backend.list_collections(&json!({})).await)?;
        let collections = listed["collections"].as_array().expect("collections array");
        assert!(
            collections
                .iter()
                .any(|entry| entry["collection_id"] == fixture.id("acme")),
            "{listed}"
        );
        assert!(
            collections
                .iter()
                .all(|entry| entry["collection_id"] != fixture.id("globex")),
            "globex's x must not be listed: {listed}"
        );

        // describe by name: acme's x.
        let described = unwrapping(backend.describe(&json!({ "collection_id": "x" })).await)?;
        assert_eq!(
            described["collection_id"],
            fixture.id("acme"),
            "{described}"
        );
        // describe by the other tenant's id: not found.
        let foreign = backend
            .describe(&json!({ "collection_id": fixture.id("globex") }))
            .await
            .expect_err("another tenant's id is not found on this surface");
        assert!(foreign.message.contains("not found"), "{foreign:?}");

        // stats by name: acme's figures, keyed by the id the name resolved to.
        let stats = unwrapping(backend.stats(&json!({ "collection_id": "x" })).await)?;
        assert_eq!(stats["collection_id"], fixture.id("acme"), "{stats}");
        assert_eq!(stats["record_count"], 11, "{stats}");
        // stats by the other tenant's id: not found, never globex's figures.
        let foreign = backend
            .stats(&json!({ "collection_id": fixture.id("globex") }))
            .await
            .expect_err("another tenant's statistics are not found on this surface");
        assert!(foreign.message.contains("not found"), "{foreign:?}");
        Ok(())
    }
}
