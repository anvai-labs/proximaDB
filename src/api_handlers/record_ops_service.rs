/*
 * Copyright 2025 ProximaDB
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//! # Canonical record-batch orchestration service (TD-104 / CONVERGENCE_AUDIT S1, slice S3-c)
//!
//! [`RecordOpsService`] owns the record-batch insert/upsert/delete orchestration that
//! the Arrow Flight ingest path (`do_put`) and the REST/gRPC v2 record-batch path drive.
//! It is the single canonical implementation of [`proximadb_runtime::RecordOpsPort`].
//!
//! ## Convergence
//!
//! This is the record write path's single home. TD-104 S3-f deleted the legacy
//! root `UnifiedHandlers` that previously wrapped this service — its record
//! logic had already been delegated here, so the convergence is complete with no
//! duplicated logic. The Arrow Flight ingest path (`do_put`) and the REST/gRPC
//! v2 record-batch path depend on the canonical
//! [`proximadb_runtime::RecordOpsPort`] backed directly by this service.
//!
//! ## Authority / parity
//!
//! No durable authority lives here — this is a façade over the same vector/record
//! services. Write-path behaviour is preserved EXACTLY versus the prior ROOT inline
//! implementation:
//! - tenant-context load (`CollectionService::load_tenant_context`),
//! - collection-id resolution incl. the TTL cache (`resolve_collection_id_internal`),
//! - the WAL-lane gate ([`enforce_wal_lane_for_record_batch`] → `WAL_LANE_REJECTED`),
//! - schema validation (`SCHEMA_VALIDATION_FAILED`),
//! - canonical-precision coercion + the per-precision `canonical_bytes` metric
//!   (TD-080/TD-082),
//! - DML row-count stat bumps (+n insert / -n delete),
//! - `NOT_FOUND` / `RECORD_INSERT_FAILED` error shapes.

use anyhow::{Result, anyhow};
use std::sync::Arc;

use crate::core::search::FilterExpression;
use crate::services::DmlService;
use crate::services::collection::manager::CollectionService;
use crate::services::operations::BatchOperationResult;
use crate::services::operations::vectors::{
    RichRecordBatchRequest, RichRecordDeleteBatchRequest, RichRecordGetRequest,
    RichRecordGetResponse, RichSearchRequest, RichSearchResponse, VectorOperationsService,
};
use crate::services::record_store::ChangeRow;
use crate::services::scan_cursor::ScanCursor;
use crate::services::{
    WriteDurabilityRequirement, WriteIntent, WriteLaneRouter, WriteOperationKind,
};
use proximadb_records::ProximaRecord;

// TD-COLLNAME-1 review round 2: the former `CollectionIdCache` (and with it
// `resolve_collection_id_cached`) is deleted. It had no callers and was keyed
// by the raw identifier string — the name-keyed, tenant-blind cache shape
// PR-3 retires. Precision and identity now come from the tenant-scoped
// resolver (see `resolve_record_batch_collection`).

/// Enforce the WAL-lane gate for a record-batch write: reject fast when the
/// write-intent router denies a WAL-required write (returns `WAL_LANE_REJECTED`
/// upstream). Relocated verbatim from the deleted root `request_handlers.rs`.
pub(crate) fn enforce_wal_lane_for_record_batch(
    collection_id: &str,
    operation_kind: WriteOperationKind,
    row_count: u64,
    context: &str,
) -> Result<(), String> {
    let intent = WriteIntent::new(collection_id, operation_kind)
        .with_durability(WriteDurabilityRequirement::WalRequired)
        .with_row_count_hint(row_count);
    let decision = WriteLaneRouter::new().route(&intent);
    decision
        .require_wal_lane(context)
        .map_err(|e| e.to_string())
}

/// Canonical record-batch orchestration service.
///
/// Holds exactly the dependencies the record write path needs. It is the single
/// owner of the collection-id cache, the DML-service handle, and the
/// canonical-precision resolver for the record path; ROOT forwards its
/// post-construction setters here so there is one logical owner of this state.
pub struct RecordOpsService {
    collection_service: Arc<CollectionService>,
    vector_operations_service: Arc<VectorOperationsService>,
    /// Cache for collection ID resolution (one owner — ROOT delegates here).
    /// DML service for schema validation + row-count stats. Settable
    /// post-construction (thread-safe), mirroring ROOT's prior behaviour.
    dml_service: std::sync::RwLock<Option<Arc<DmlService>>>,
    /// Durable partition-lease manager for lease-on-write (Scenario-1 routing
    /// truth). When present, the record write path acquires/confirms this pod's
    /// collection lease before writing, so the shared primary-pod registry that
    /// the network gates consult is durably backed (not empty-after-restart).
    /// Settable post-construction (thread-safe); absent in embedded/test builds.
    lease_manager:
        std::sync::RwLock<Option<Arc<crate::cluster::partition_lease::PartitionLeaseManager>>>,
}

impl RecordOpsService {
    fn revision_tenant(tenant_id: Option<&str>) -> &str {
        tenant_id
            .filter(|tenant| !tenant.is_empty())
            .unwrap_or(CollectionService::DEFAULT_VERSION_TENANT)
    }

    pub async fn content_revision_snapshot(
        &self,
        tenant_id: Option<&str>,
        collection_id: &str,
    ) -> (u64, String) {
        let snapshot = crate::catalog::CorpusVersionRegistry::global()
            .content_snapshot(
                Self::revision_tenant(tenant_id),
                collection_id,
                crate::catalog::process_content_revision_incarnation(),
            )
            .await;
        (snapshot.revision, snapshot.token)
    }

    /// Build the service from the same Arcs ROOT holds.
    pub fn new(
        collection_service: Arc<CollectionService>,
        vector_operations_service: Arc<VectorOperationsService>,
    ) -> Self {
        Self {
            collection_service,
            vector_operations_service,
            dml_service: std::sync::RwLock::new(None),
            lease_manager: std::sync::RwLock::new(None),
        }
    }

    /// Wire a `DmlService` for schema validation + row-count stats.
    /// Callable post-initialization; thread-safe.
    pub fn set_dml_service(&self, svc: Arc<DmlService>) {
        if let Ok(mut guard) = self.dml_service.write() {
            *guard = Some(svc);
        }
    }

    pub(crate) fn get_dml_service(&self) -> Option<Arc<DmlService>> {
        self.dml_service.read().ok().and_then(|guard| guard.clone())
    }

    /// Wire the durable partition-lease manager for lease-on-write.
    /// Callable post-initialization; thread-safe.
    pub fn set_lease_manager(
        &self,
        manager: Arc<crate::cluster::partition_lease::PartitionLeaseManager>,
    ) {
        if let Ok(mut guard) = self.lease_manager.write() {
            *guard = Some(manager);
        }
    }

    /// Lease-on-write: make the shared primary-pod registry truthful for
    /// `(tenant, collection)` by acquiring/confirming this pod's durable
    /// collection lease before the write proceeds. The durable key is always the
    /// resolved canonical collection UUID; aliases/names must never fork the
    /// generation fence used by WAL recovery. Idempotent + cheap after the first
    /// write (registry fast-path; the renew loop keeps the lease warm). A missing manager still
    /// indicates embedded/single-node operation; once a manager is wired, conflicts
    /// and acquire errors reject the write instead of proceeding fail-open.
    async fn ensure_collection_lease(
        &self,
        tenant_id: &str,
        collection_name: &str,
        canonical_collection_id: &str,
    ) -> Result<()> {
        let Some(manager) = self.lease_manager.read().ok().and_then(|g| g.clone()) else {
            return Ok(());
        };
        let now_ms = chrono::Utc::now().timestamp_millis();
        let routing_owned = manager
            .ensure_owned(tenant_id, canonical_collection_id, now_ms)
            .await?;
        if !routing_owned {
            tracing::warn!(
                target = "proximadb.primary_pod.lease_on_write",
                tenant_id = %tenant_id,
                collection_id = %collection_name,
                "lease-on-write: this pod is not the primary for the collection; rejecting write"
            );
            crate::metrics::record_write_gate_rejection("not_primary");
            return Err(anyhow!(
                "this pod is not the primary for collection '{}'",
                collection_name
            ));
        }
        match manager
            .begin_writer_incarnation(tenant_id, canonical_collection_id, now_ms)
            .await
        {
            Ok(true) => Ok(()),
            Ok(false) => {
                tracing::warn!(
                    target = "proximadb.primary_pod.lease_on_write",
                    tenant_id = %tenant_id,
                    collection_id = %canonical_collection_id,
                    "writer incarnation is fenced; rejecting WAL write"
                );
                crate::metrics::record_write_gate_rejection("fenced");
                Err(anyhow!(
                    "this pod is not the primary for collection '{}'",
                    canonical_collection_id
                ))
            }
            Err(e) => {
                tracing::warn!(
                    target = "proximadb.primary_pod.lease_on_write",
                    error = %e,
                    tenant_id = %tenant_id,
                    collection_id = %collection_name,
                    "lease-on-write acquire failed; rejecting write"
                );
                crate::metrics::record_write_gate_rejection("acquire_error");
                Err(anyhow!("lease-on-write acquire failed: {}", e))
            }
        }
    }

    /// Resolve a client identifier to the canonical collection id for a request
    /// acting as `request_tenant`: a collection that tenant may not resolve is
    /// `None`, exactly like a missing one (the one ownership rule). `None`
    /// tenant (and no tenant context) is an internal lookup.
    /// The tenant scope for a collection lookup: the context's tenant, else
    /// the request's, else the default — never unscoped.
    fn collection_lookup_scope<'a>(
        tenant_context: Option<&'a crate::storage::tenant::TenantContext>,
        request_tenant: Option<&'a str>,
    ) -> &'a str {
        tenant_context
            .map(|ctx| ctx.tenant_id.as_str())
            .or(request_tenant)
            .unwrap_or(proximadb_tenant::DEFAULT_TENANT)
    }

    pub(crate) async fn resolve_collection_id_internal(
        &self,
        collection_identifier: &str,
        tenant_context: Option<&crate::storage::tenant::TenantContext>,
        request_tenant: Option<&str>,
    ) -> Result<Option<String>> {
        // Always resolved within a tenant: the context's, else the request's,
        // else the default tenant — never unscoped.
        let scope = Self::collection_lookup_scope(tenant_context, request_tenant);
        Ok(self
            .collection_service
            .collection_for_tenant(collection_identifier, Some(scope))
            .await?
            .map(|collection| collection.id))
    }

    /// Resolve BOTH the canonical collection id AND its display name from a
    /// client identifier (which may be either). The name is what the catalog
    /// table key (`default.{config.name}`), the storage URL, and the row-count
    /// stats resolve against — using the raw `request.collection_id` here (which
    /// a client may send as the numeric id, e.g. `"1"`) misses the table and
    /// leaves `record_count` stuck at 0 (the name-vs-id defect). Tenant path
    /// fetches the real `config.name`; the cached/non-tenant path falls back to
    /// the identifier (best-effort — the tenant path is the production one).
    pub(crate) async fn resolve_collection_id_and_name(
        &self,
        collection_identifier: &str,
        tenant_context: Option<&crate::storage::tenant::TenantContext>,
        request_tenant: Option<&str>,
    ) -> Result<Option<(String, String)>> {
        // Always resolved within a tenant (see `resolve_collection_id_internal`).
        let scope = Self::collection_lookup_scope(tenant_context, request_tenant);
        Ok(self
            .collection_service
            .collection_for_tenant(collection_identifier, Some(scope))
            .await?
            .map(|collection| {
                let name = collection
                    .config
                    .as_ref()
                    .map(|c| c.name.clone())
                    .unwrap_or_else(|| collection_identifier.to_string());
                (collection.id, name)
            }))
    }

    /// Resolve name or object id to one canonical identity for protocol
    /// cursors and cache validators.
    pub async fn resolve_collection_identity_for_tenant(
        &self,
        collection_identifier: &str,
        tenant_id: Option<&str>,
    ) -> Result<Option<(String, String)>> {
        let tenant_context = self.collection_service.load_tenant_context(tenant_id)?;
        self.resolve_collection_id_and_name(
            collection_identifier,
            tenant_context.as_ref(),
            tenant_id,
        )
        .await
    }

    // ---- precision coercion (TD-080/TD-082) ----

    /// Coerce every embedding cell on every record to the collection's canonical
    /// precision **in place**, then emit the per-precision `canonical_bytes`
    /// metric. Single source of truth for the v2 precision-coercion contract
    /// across the insert-only (Arrow Flight) and upsert (REST/gRPC v2) paths
    /// (TD-082 closure). The precision comes from the collection the request
    /// tenant resolved (review F2) — never from a re-derived catalog key.
    pub(crate) async fn coerce_records_to_canonical_precision(
        &self,
        records: &mut [proximadb_records::ProximaRecord],
        collection_id: &str,
        target_precision: Option<proximadb_records::EmbeddingScalarType>,
    ) {
        if let Some(target_precision) = target_precision
            && target_precision != proximadb_records::EmbeddingScalarType::Fp32
        {
            for record in records.iter_mut() {
                for cell in &mut record.embeddings {
                    cell.coerce_to_precision(target_precision);
                }
            }
        }
        if let Some(pm) = crate::observability::precision_metrics::metrics() {
            let mut per_precision: std::collections::HashMap<
                proximadb_records::EmbeddingScalarType,
                i64,
            > = std::collections::HashMap::new();
            for record in records.iter() {
                for cell in &record.embeddings {
                    *per_precision.entry(cell.precision).or_insert(0) +=
                        cell.values_byte_size() as i64;
                }
            }
            for (precision, delta) in per_precision {
                pm.add_canonical_bytes(
                    collection_id,
                    crate::observability::precision_metrics::precision_label(precision),
                    delta,
                );
            }
        }
    }

    // ---- record-batch orchestration ----

    /// Load the tenant context and resolve the request's collection — the
    /// shared opening of every record-batch handler. `Ok(None)` in the second
    /// slot means the collection was not found (each handler surfaces that
    /// its own way).
    async fn resolve_record_batch_collection(
        &self,
        request_collection_id: &str,
        tenant_id: Option<&str>,
    ) -> Result<(
        Option<crate::storage::tenant::TenantContext>,
        Option<(
            String,
            String,
            Option<proximadb_records::EmbeddingScalarType>,
        )>,
    )> {
        let tenant_context = self.collection_service.load_tenant_context(tenant_id)?;
        // TD-COLLNAME-1 (review F2): resolve IN the request tenant and take
        // the canonical precision from the resolved collection itself. The
        // former bare-key mirror (`default.{name}`) read the DEFAULT tenant's
        // same-named entry — or nothing, silently disabling coercion — once
        // every tenant's entry moved under its own key.
        let scope = Self::collection_lookup_scope(tenant_context.as_ref(), tenant_id);
        let resolved = self
            .collection_service
            .collection_for_tenant(request_collection_id, Some(scope))
            .await?
            .map(|collection| {
                let precision = Self::collection_canonical_precision(&collection);
                let name = collection
                    .config
                    .as_ref()
                    .map(|c| c.name.clone())
                    .unwrap_or_else(|| request_collection_id.to_string());
                (collection.id, name, precision)
            });
        Ok((tenant_context, resolved))
    }

    /// The canonical embedding precision of an already tenant-resolved
    /// collection, read from its config (proto `EmbeddingPrecision`).
    fn collection_canonical_precision(
        collection: &crate::proto::proximadb_v1::Collection,
    ) -> Option<proximadb_records::EmbeddingScalarType> {
        use crate::proto::proximadb_v1::EmbeddingPrecision;
        use proximadb_records::EmbeddingScalarType;
        collection
            .config
            .as_ref()?
            .canonical_embedding_precision
            .and_then(|precision| match EmbeddingPrecision::try_from(precision) {
                Ok(EmbeddingPrecision::Fp16) => Some(EmbeddingScalarType::Fp16),
                Ok(EmbeddingPrecision::Bf16) => Some(EmbeddingScalarType::Bf16),
                Ok(EmbeddingPrecision::Int8) => Some(EmbeddingScalarType::Int8Scalar),
                Ok(EmbeddingPrecision::Uint8) => Some(EmbeddingScalarType::UInt8Scalar),
                _ => None,
            })
    }

    /// Schema-validate a rich record batch when a DML service is present —
    /// shared gate of the upsert/insert-only handlers (surfaces as a failed
    /// result with `SCHEMA_VALIDATION_FAILED`, never a hard error).
    async fn validate_batch_schema(
        &self,
        tenant_id: Option<&str>,
        collection_name: &str,
        records: &[proximadb_records::ProximaRecord],
    ) -> Result<Option<BatchOperationResult>> {
        if let Some(dml_svc) = self.get_dml_service()
            && let Err(e) = dml_svc
                .validate_record_batch_against_schema(
                    collection_name,
                    Some(&proximadb_tenant::resolve_request_tenant(tenant_id)),
                    records,
                )
                .await
        {
            return Ok(Some(BatchOperationResult::failure(
                format!("Schema validation failed: {}", e),
                "SCHEMA_VALIDATION_FAILED".to_string(),
            )));
        }
        Ok(None)
    }

    /// Shared write gates of the record-batch handlers: WAL lane enforcement
    /// then the collection-lease check, both surfacing as a failed
    /// `BatchOperationResult` with their canonical error codes.
    async fn enforce_record_batch_gates(
        &self,
        tenant_id: &str,
        collection_name: &str,
        collection_id: &str,
        lane_kind: WriteOperationKind,
        batch_len: u64,
        lane_label: &str,
    ) -> Result<Option<BatchOperationResult>> {
        if let Err(e) =
            enforce_wal_lane_for_record_batch(collection_name, lane_kind, batch_len, lane_label)
        {
            return Ok(Some(BatchOperationResult::failure(
                e,
                "WAL_LANE_REJECTED".to_string(),
            )));
        }
        if let Err(e) = self
            .ensure_collection_lease(tenant_id, collection_name, collection_id)
            .await
        {
            return Ok(Some(BatchOperationResult::failure(
                e.to_string(),
                "LEASE_NOT_HELD".to_string(),
            )));
        }
        Ok(None)
    }

    /// Schema validation + the shared write gates in one step — the full
    /// preamble of the upsert/insert-only handlers (each failure surfaces as
    /// a failed `BatchOperationResult`, never a hard error).
    async fn validate_and_gate_record_batch(
        &self,
        tenant_id: Option<&str>,
        collection_name: &str,
        collection_id: &str,
        records: &[proximadb_records::ProximaRecord],
        lane_kind: WriteOperationKind,
        lane_label: &str,
    ) -> Result<Option<BatchOperationResult>> {
        if let Some(failure) = self
            .validate_batch_schema(tenant_id, collection_name, records)
            .await?
        {
            return Ok(Some(failure));
        }
        self.enforce_record_batch_gates(
            tenant_id.unwrap_or(""),
            collection_name,
            collection_id,
            lane_kind,
            records.len() as u64,
            lane_label,
        )
        .await
    }

    /// Bump the collection's row-count stats by `n` (no-op without a DML
    /// service) — shared by the record-batch handlers.
    async fn bump_batch_row_count(&self, tenant_id: Option<&str>, collection_name: &str, n: i64) {
        if let Some(dml_svc) = self.get_dml_service() {
            dml_svc
                .bump_row_count_stats(
                    collection_name,
                    Some(&proximadb_tenant::resolve_request_tenant(tenant_id)),
                    n,
                )
                .await;
        }
    }

    /// Map an insert outcome to the batch result — shared by the upsert and
    /// insert-only handlers. Bumps row stats on success; on failure preserves
    /// the `WalBackpressure` discriminant (ADR-069 S4) so the boundary
    /// surfaces 429 / RESOURCE_EXHAUSTED (retryable) instead of a generic
    /// RECORD_INSERT_FAILED. `label` names the failure log line.
    async fn map_insert_batch_result(
        &self,
        tenant_id: Option<&str>,
        collection_name: &str,
        outcome: Result<BatchOperationResult>,
        log_label: &str,
    ) -> BatchOperationResult {
        match outcome {
            Ok(result) => {
                if result.success {
                    let n = result.vector_ids.len() as i64;
                    self.bump_batch_row_count(tenant_id, collection_name, n)
                        .await;
                }
                result
            }
            Err(error) => {
                tracing::error!(
                    "Failed to process {}rich record batch: {:?}",
                    log_label,
                    error
                );
                let error_code = crate::storage::persistence::write_ahead_log::flush_policy::write_batch_error_code(&error, "RECORD_INSERT_FAILED");
                BatchOperationResult::failure(
                    format!("Record insert failed: {}", error),
                    error_code,
                )
            }
        }
    }

    /// Canonical rich-record delete handler used by v2 REST/gRPC/internal callers.
    pub async fn handle_record_delete_batch_for_tenant(
        &self,
        request: RichRecordDeleteBatchRequest,
        tenant_id: Option<&str>,
    ) -> Result<BatchOperationResult> {
        let (tenant_context, resolved) = self
            .resolve_record_batch_collection(&request.collection_id, tenant_id)
            .await?;
        let Some((collection_id, collection_name, _)) = resolved else {
            return Err(anyhow!("Collection '{}' not found", request.collection_id));
        };
        if let Some(failure) = self
            .enforce_record_batch_gates(
                tenant_id.unwrap_or(""),
                &collection_name,
                &collection_id,
                WriteOperationKind::Delete,
                request.record_ids.len() as u64,
                "REST/gRPC handle_record_delete_batch_for_tenant",
            )
            .await?
        {
            return Ok(failure);
        }
        let result = self
            .vector_operations_service
            .delete_records_with_tenant_context(
                &collection_id,
                request.record_ids,
                tenant_context.as_ref(),
            )
            .await?;
        if result.success {
            let n = result.vector_ids.len() as i64;
            if n > 0 {
                self.bump_batch_row_count(tenant_id, &collection_name, -n)
                    .await;
            }
        }
        Ok(result)
    }

    /// Canonical rich-record batch (upsert) handler used by v2 REST/gRPC/internal callers.
    pub async fn handle_record_batch_for_tenant(
        &self,
        request: RichRecordBatchRequest,
        tenant_id: Option<&str>,
    ) -> Result<BatchOperationResult> {
        let (tenant_context, resolved) = self
            .resolve_record_batch_collection(&request.collection_id, tenant_id)
            .await?;
        let Some((collection_id, collection_name, canonical_precision)) = resolved else {
            return Ok(BatchOperationResult::failure(
                format!("Collection '{}' not found", request.collection_id),
                "NOT_FOUND".to_string(),
            ));
        };
        if let Some(failure) = self
            .validate_and_gate_record_batch(
                tenant_id,
                &collection_name,
                &collection_id,
                &request.records,
                WriteOperationKind::Insert,
                "REST/gRPC handle_record_batch_for_tenant",
            )
            .await?
        {
            return Ok(failure);
        }

        let mut records = request.records;
        self.coerce_records_to_canonical_precision(
            &mut records,
            &collection_id,
            canonical_precision,
        )
        .await;

        Ok(self
            .map_insert_batch_result(
                tenant_id,
                &collection_name,
                self.vector_operations_service
                    .insert_records_with_tenant_context(
                        &collection_id,
                        records,
                        tenant_context.as_ref(),
                    )
                    .await,
                "",
            )
            .await)
    }

    /// Canonical insert-only rich-record handler used when callers require existing
    /// records to be rejected instead of upserted (Arrow Flight `do_put`).
    pub async fn handle_record_insert_batch_for_tenant(
        &self,
        request: RichRecordBatchRequest,
        tenant_id: Option<&str>,
    ) -> Result<BatchOperationResult> {
        let (tenant_context, resolved) = self
            .resolve_record_batch_collection(&request.collection_id, tenant_id)
            .await?;
        let Some((collection_id, collection_name, canonical_precision)) = resolved else {
            return Ok(BatchOperationResult::failure(
                format!("Collection '{}' not found", request.collection_id),
                "NOT_FOUND".to_string(),
            ));
        };
        if let Some(failure) = self
            .validate_and_gate_record_batch(
                tenant_id,
                &collection_name,
                &collection_id,
                &request.records,
                WriteOperationKind::Insert,
                "REST/gRPC handle_record_insert_batch_for_tenant",
            )
            .await?
        {
            return Ok(failure);
        }
        let mut records = request.records;
        self.coerce_records_to_canonical_precision(
            &mut records,
            &collection_id,
            canonical_precision,
        )
        .await;
        Ok(self
            .map_insert_batch_result(
                tenant_id,
                &collection_name,
                self.vector_operations_service
                    .insert_records_only_with_tenant_context(
                        &collection_id,
                        records,
                        tenant_context.as_ref(),
                    )
                    .await,
                "insert-only ",
            )
            .await)
    }

    // ---- record READ path (TD-104 REST phase 2) -------------------------------
    // Historically moved verbatim from the legacy root `UnifiedHandlers` so the
    // REST layer reaches these via `state.record_ops`. With the root handler now
    // deleted (TD-104 S3-f), this service IS the record path. Behaviour-identical:
    // the `self.<svc>` references resolve to the same Arcs
    // (collection_service / vector_operations_service / dml_service), and
    // `resolve_collection_id_internal` is this service's own (single logical owner
    // of the collection-id cache).

    /// Resolve a read request's collection id to its canonical form under the
    /// port identity's tenant — the shared opening of the search/get read
    /// handlers (hard `Err` when the collection is unknown, per those paths).
    async fn resolve_read_collection_id(
        &self,
        collection_id: &str,
        identity: &proximadb_runtime::PortIdentity<'_>,
    ) -> Result<(Option<crate::storage::tenant::TenantContext>, String)> {
        let tenant_context = self
            .collection_service
            .load_tenant_context(identity.tenant_id)?;
        match self
            .resolve_collection_id_internal(
                collection_id,
                tenant_context.as_ref(),
                identity.tenant_id,
            )
            .await?
        {
            Some(id) => Ok((tenant_context, id)),
            None => Err(anyhow!("Collection '{}' not found", collection_id)),
        }
    }

    /// Canonical rich-record search handler used by v2 REST/gRPC/internal callers.
    ///
    /// Threads the request subject + tenant stable id into the vector service so
    /// ABAC enforces at the shared `unified_search_v1_inner` seam (fail-closed on
    /// deny). Callers without a subject (gRPC/Flight/internal today) pass `None` ⇒
    /// `System` passthrough (today's behavior). Enforcement is `abac-policy`-gated
    /// inside the vector service; default builds are a pass-through.
    pub async fn handle_record_search_for_tenant(
        &self,
        request: RichSearchRequest,
        identity: proximadb_runtime::PortIdentity<'_>,
    ) -> Result<RichSearchResponse> {
        // Defense in depth behind the per-surface boundary checks: the one
        // shared top_k cap (TD-SECSCAN-1 §5) also holds at the canonical
        // search authority, so a future caller cannot bypass it.
        proximadb_search_types::top_k_limit::check_top_k(u64::from(request.top_k))?;
        // The identifier as the caller supplied it: the only collection
        // reference a client-facing error may echo (TD-SECSCAN-1 §5).
        let requested_collection = request.collection_id.clone();
        let (tenant_context, collection_id) = self
            .resolve_read_collection_id(&request.collection_id, &identity)
            .await?;
        let request = RichSearchRequest {
            collection_id,
            ..request
        };

        self.vector_operations_service
            .search_records_with_tenant_context(request, tenant_context.as_ref(), identity)
            .await
            .map_err(|e| {
                crate::services::operations::vectors::label_client_collection(
                    e,
                    &requested_collection,
                )
            })
    }

    /// Canonical rich-record get handler used by v2 REST/gRPC/internal callers.
    ///
    /// Threads `identity.subject` + `identity.tenant_stable_id` so a
    /// provisioned policy admit-checks the fetched record (fail-closed on
    /// deny); a subject-less identity (gRPC/internal callers) is a
    /// pass-through. Enforcement is `abac-policy`-gated inside the vector
    /// service (TD-ABAC-7: one method, identity decides — no `_abac` twin).
    pub async fn handle_record_get_for_tenant(
        &self,
        request: RichRecordGetRequest,
        identity: proximadb_runtime::PortIdentity<'_>,
    ) -> Result<RichRecordGetResponse> {
        let (tenant_context, collection_id) = self
            .resolve_read_collection_id(&request.collection_id, &identity)
            .await?;
        let request = RichRecordGetRequest {
            collection_id,
            ..request
        };

        self.vector_operations_service
            .get_record_with_tenant_context(request, tenant_context.as_ref(), identity)
            .await
    }

    /// Point-get a single FULL record by id, tenant-scoped (TD-DOC-CONV-1). Resolves the tenant
    /// and collection, then returns the whole `ProximaRecord` (labels + props) via the O(log n)
    /// bloom-filter and B+ tree point lookup — the document facade needs the `document` label that
    /// the search-shaped get drops. `None` when the collection or record is absent.
    pub async fn handle_record_get_full_for_tenant(
        &self,
        collection_id: &str,
        record_id: &str,
        tenant_id: Option<&str>,
    ) -> Result<Option<proximadb_records::ProximaRecord>> {
        let tenant_context = self.collection_service.load_tenant_context(tenant_id)?;
        let resolved = match self
            .resolve_collection_id_internal(collection_id, tenant_context.as_ref(), tenant_id)
            .await?
        {
            Some(id) => id,
            None => return Ok(None),
        };
        self.vector_operations_service
            .get_full_record_with_tenant_context(&resolved, record_id, tenant_context.as_ref())
            .await
    }

    /// Paginated rich-record scan (TD-099(3d) push-down): resolves tenant +
    /// collection id, then streams a single page from the deduped, time-ordered
    /// scan index and returns `(page, next_cursor)`.
    #[allow(clippy::too_many_arguments)]
    pub async fn handle_record_scan_paginated_for_tenant(
        &self,
        collection_id: &str,
        cursor: Option<&ScanCursor>,
        limit: usize,
        include_vector: bool,
        include_props: bool,
        tenant_id: Option<&str>,
        filter: Option<&FilterExpression>,
        now_ns: i64,
    ) -> Result<(Vec<ProximaRecord>, Option<ScanCursor>)> {
        let tenant_context = self.collection_service.load_tenant_context(tenant_id)?;
        let resolved_id = match self
            .resolve_collection_id_internal(collection_id, tenant_context.as_ref(), tenant_id)
            .await?
        {
            Some(id) => id,
            None => {
                return Err(anyhow!("Collection '{}' not found", collection_id));
            }
        };

        self.vector_operations_service
            .scan_records_paginated(
                &resolved_id,
                // Cursor identity: mint against the same caller-facing id the
                // REST handler decodes against, not the resolved internal id.
                collection_id,
                cursor,
                limit,
                include_vector,
                include_props,
                tenant_context.as_ref(),
                filter,
                now_ns,
            )
            .await
    }

    /// Change feed: rows of `tenant`'s table changed since `since_lsn` (delegates to
    /// the DML service). `Ok(None)` when the table is not visible to `tenant`.
    pub async fn table_changes_for_tenant(
        &self,
        table: &str,
        tenant: &str,
        since_lsn: u64,
    ) -> Result<Option<Vec<ChangeRow>>> {
        match self.get_dml_service() {
            Some(dml) => dml.changes_since_for_tenant(table, tenant, since_lsn).await,
            None => Ok(None),
        }
    }
}

// TD-104 S3-c: the canonical `RecordOpsPort` implementation now lives on the
// dedicated `RecordOpsService` so the Arrow Flight write path can hold an
// `Arc<dyn RecordOpsPort>` backed directly by this service — no longer routed
// through the ROOT `UnifiedHandlers`. ROOT's own `RecordOpsPort` impl delegates
// here, so behaviour is identical regardless of which surface is wired.
#[async_trait::async_trait]
impl proximadb_runtime::RecordOpsPort for RecordOpsService {
    async fn insert_record_batch(
        &self,
        collection_id: &str,
        records: Vec<proximadb_records::ProximaRecord>,
        tenant_id: Option<&str>,
    ) -> Result<proximadb_runtime::BatchOperationResult> {
        self.handle_record_insert_batch_for_tenant(
            RichRecordBatchRequest {
                collection_id: collection_id.to_string(),
                records,
            },
            tenant_id,
        )
        .await
    }

    async fn upsert_record_batch(
        &self,
        collection_id: &str,
        records: Vec<proximadb_records::ProximaRecord>,
        tenant_id: Option<&str>,
    ) -> Result<proximadb_runtime::BatchOperationResult> {
        self.handle_record_batch_for_tenant(
            RichRecordBatchRequest {
                collection_id: collection_id.to_string(),
                records,
            },
            tenant_id,
        )
        .await
    }

    async fn delete_record_batch(
        &self,
        collection_id: &str,
        record_ids: Vec<String>,
        tenant_id: Option<&str>,
    ) -> Result<proximadb_runtime::BatchOperationResult> {
        self.handle_record_delete_batch_for_tenant(
            RichRecordDeleteBatchRequest {
                collection_id: collection_id.to_string(),
                record_ids,
            },
            tenant_id,
        )
        .await
    }
}

// TD-FLIGHT-1: canonical v2 search read port. The Arrow Flight search surfaces
// (do_get + do_exchange bulk_search) consume this instead of the deprecated v1
// `ApiHandlersPort::handle_vector_search_v1_for_tenant`, so they inherit the
// same typed-filter, WAL delta-merge, MVCC/tombstone, Strong-freshness, and
// tenant-collection-access behavior REST v2 / gRPC v2 get. Pure delegation to
// the single canonical search authority.
#[async_trait::async_trait]
impl proximadb_runtime::RecordSearchPort for RecordOpsService {
    async fn search_record(
        &self,
        request: RichSearchRequest,
        identity: proximadb_runtime::PortIdentity<'_>,
    ) -> Result<RichSearchResponse> {
        self.handle_record_search_for_tenant(request, identity)
            .await
    }
}

// ADR-009 convergence: the document facade's canonical branch routes here so a
// document written via gRPC/DocumentService lands in the same tenant-scoped record
// store REST v2 already uses — closing the store-split. Writes upsert (a re-inserted
// document id updates in place); reads use the paginated scan, which returns full
// `ProximaRecord`s (labels + props) needed to rebuild the document facade.
#[async_trait::async_trait]
impl proximadb_runtime::RecordRoutePort for RecordOpsService {
    async fn insert_records(
        &self,
        collection_id: &str,
        records: Vec<proximadb_records::ProximaRecord>,
        tenant: Option<&str>,
    ) -> Result<usize> {
        let result = self
            .handle_record_batch_for_tenant(
                RichRecordBatchRequest {
                    collection_id: collection_id.to_string(),
                    records,
                },
                tenant,
            )
            .await?;
        if result.success {
            Ok(result.vector_ids.len())
        } else {
            Err(anyhow!(
                "record route insert failed: {}",
                result.errors.join("; ")
            ))
        }
    }

    async fn get_record(
        &self,
        collection_id: &str,
        record_id: &str,
        tenant: Option<&str>,
    ) -> Result<Option<proximadb_records::ProximaRecord>> {
        self.handle_record_get_full_for_tenant(collection_id, record_id, tenant)
            .await
    }

    async fn scan_records(
        &self,
        collection_id: &str,
        limit: usize,
        tenant: Option<&str>,
    ) -> Result<Vec<proximadb_records::ProximaRecord>> {
        let now_ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as i64)
            .unwrap_or(0);
        let (records, _next_cursor) = self
            .handle_record_scan_paginated_for_tenant(
                collection_id,
                None,
                limit,
                false,
                true,
                tenant,
                None,
                now_ns,
            )
            .await?;
        Ok(records)
    }

    async fn collection_exists(&self, collection_id: &str, tenant: Option<&str>) -> bool {
        // Resolve through the SAME catalog path the write path uses (so the answer matches
        // whether an insert would resolve), tenant-scoped. Any error ⇒ false (fail toward
        // the safe legacy path) so the default-ON document gate never hard-fails a write to
        // a non-canonical collection.
        let tenant_context = match self.collection_service.load_tenant_context(tenant) {
            Ok(tc) => tc,
            Err(_) => return false,
        };
        matches!(
            self.resolve_collection_id_internal(collection_id, tenant_context.as_ref(), tenant)
                .await,
            Ok(Some(_))
        )
    }

    async fn ensure_collection(
        &self,
        collection_id: &str,
        dimension: u32,
        request_tenant: proximadb_tenant::RequestTenant<'_>,
        promote_keys: &[String],
    ) -> Result<()> {
        // Idempotent create-if-not-exists so a document collection becomes a resolvable canonical
        // collection (P-Provision, ADR-055). Delegates to the CollectionService helper (which owns
        // the v1 `CollectionConfig` construction) — this keeps `record_ops_service` v1-proto-free
        // (TD-123 ratchet). `dimension == 0` ⇒ a vectorless (pure-document) collection.
        // `promote_keys` seed props-auto-promotion so declared hot fields shred (P-Shred follow-up).
        let tenant_context = self
            .collection_service
            .load_tenant_context(request_tenant.named())?;
        self.collection_service
            .get_or_create_by_name(
                collection_id,
                dimension,
                tenant_context.as_ref(),
                request_tenant,
                promote_keys,
            )
            .await
    }

    async fn pax_scan_inputs(
        &self,
        collection_id: &str,
        tenant: Option<&str>,
    ) -> Option<proximadb_runtime::PaxScanInputs> {
        use proximadb_runtime::{PaxColumnDesc, PaxScanInputs};
        // Resolve the collection's catalog schema through the SAME catalog the write
        // path uses, tenant-scoped. Any miss ⇒ None (the caller falls back to the
        // in-memory document scan — mixed-read-safe).
        let catalog_manager = self.collection_service.catalog_manager()?;
        let (catalog, table_id) = catalog_manager
            .resolve_table_scoped(collection_id, tenant)
            .await
            .ok()?;
        let schema = catalog.get_table(&table_id).await.ok()?;
        let tenant_context = self.collection_service.load_tenant_context(tenant).ok()?;
        let base_path = crate::services::record_store::object_store_write_base_path(
            &schema,
            tenant_context.as_ref(),
        )
        .ok()?;
        // Shredded promoted columns: prop key (SQL-facing) → the `props__<key>` catalog
        // column's id + type. Mirrors the write-path shred spec (record_store.rs) so the
        // reader keys the SAME column ids that were written.
        let columns = schema
            .props_auto_promotion
            .promoted_keys
            .iter()
            .filter_map(|(prop_key, col_name)| {
                schema
                    .columns
                    .iter()
                    .find(|c| &c.name == col_name)
                    .map(|c| PaxColumnDesc {
                        sql_name: prop_key.clone(),
                        col_id: c.id,
                        data_type: c.data_type.clone(),
                    })
            })
            .collect();
        Some(PaxScanInputs { base_path, columns })
    }

    async fn unflushed_records(
        &self,
        collection_id: &str,
        tenant: Option<&str>,
    ) -> Result<Vec<proximadb_records::ProximaRecord>> {
        let tenant_context = self.collection_service.load_tenant_context(tenant)?;
        // Unknown collection ⇒ empty (mixed-safe: the caller falls back / merges nothing).
        let Some(resolved_id) = self
            .resolve_collection_id_internal(collection_id, tenant_context.as_ref(), tenant)
            .await?
        else {
            return Ok(Vec::new());
        };
        self.vector_operations_service
            .list_unflushed_raw_with_tenant_context(&resolved_id, tenant_context.as_ref())
            .await
    }

    async fn delete_records(
        &self,
        collection_id: &str,
        record_ids: Vec<String>,
        tenant: Option<&str>,
    ) -> Result<usize> {
        let result = self
            .handle_record_delete_batch_for_tenant(
                RichRecordDeleteBatchRequest {
                    collection_id: collection_id.to_string(),
                    record_ids,
                },
                tenant,
            )
            .await?;
        if result.success {
            Ok(result.vector_ids.len())
        } else {
            Err(anyhow!(
                "record route delete failed: {}",
                result.errors.join("; ")
            ))
        }
    }
}

#[cfg(test)]
mod precision_resolution_tests {
    use super::*;
    use crate::proto::proximadb_v1::{CollectionConfig, EmbeddingPrecision};
    use proximadb_records::{EmbeddingCell, EmbeddingScalarType, ProximaRecord};
    use std::sync::Arc;

    async fn record_ops(tag: &str) -> anyhow::Result<(RecordOpsService, Arc<CollectionService>)> {
        let temp_dir = tempfile::TempDir::new()?;
        let temp_path = format!("file://{}", temp_dir.path().display());
        let mut config = crate::core::Config::default();
        config.storage.storage_locations = vec![crate::core::config::StorageLocation {
            url: format!("file://{}", temp_dir.path().join("data").display()),
            weight: 1,
            tags: vec![],
            io_budget: None,
        }];
        config.storage.metadata_url = temp_path.clone();
        let catalog_manager = Arc::new(crate::catalog::CatalogManager::new());
        catalog_manager
            .create_native_catalog("default", &temp_path)
            .await?;
        catalog_manager.set_default_catalog("default").await?;
        let collection_service = Arc::new(
            CollectionService::new(config.storage.clone())
                .await?
                .with_catalog_manager(catalog_manager.clone()),
        );
        let sst_engine = Arc::new(crate::storage::engines::sst::SstEngine::new().await?);
        let wal_manager = Arc::new(
            crate::storage::persistence::write_ahead_log::WriteAheadLogManager::new(
                crate::storage::persistence::write_ahead_log::WALConfig::default(),
            )
            .await?,
        );
        let axis_manager = Arc::new(
            crate::index::axis::management::manager::AxisManager::new(
                crate::index::axis::types::AxisConfig::default(),
            )
            .await?,
        );
        let vector_operations_service = Arc::new(
            crate::services::operations::vectors::VectorOperationsService::new(
                sst_engine,
                wal_manager,
                axis_manager,
                collection_service.clone() as Arc<dyn proximadb_runtime::CollectionPort>,
            ),
        );
        let _ = tag;
        Ok((
            RecordOpsService::new(collection_service.clone(), vector_operations_service),
            collection_service,
        ))
    }

    fn config(name: &str, tenant: &str, precision: EmbeddingPrecision) -> CollectionConfig {
        CollectionConfig {
            name: name.to_string(),
            dimension: 8,
            primary_index: Some("default".to_string()),
            auto_index_selection: Some(false),
            tags: vec![format!("tenant:{tenant}")],
            canonical_embedding_precision: Some(precision as i32),
            ..Default::default()
        }
    }

    fn fp32_records() -> Vec<ProximaRecord> {
        vec![ProximaRecord {
            oid: "r1".to_string(),
            embeddings: vec![EmbeddingCell::new_fp32(
                "m",
                "dense_vector",
                4,
                vec![1.0, 2.0, 3.0, 4.0],
            )],
            ..Default::default()
        }]
    }

    /// TD-COLLNAME-1 review F2: the record batch path resolves IN the request
    /// tenant and takes the canonical precision from the RESOLVED collection.
    /// With two tenants holding `px` at different precisions, each tenant's
    /// batch resolves its own precision — the former bare-key mirror read the
    /// DEFAULT tenant's entry for everyone (or nothing, silently disabling
    /// coercion). Coercion itself stays precision-driven: `Some(Fp16)`
    /// coerces fp32 cells, `None` leaves them alone.
    #[tokio::test]
    async fn precision_resolution_is_tenant_scoped() -> anyhow::Result<()> {
        let (ops, service) = record_ops("f2").await?;
        for (tenant, precision) in [
            ("acme", EmbeddingPrecision::Fp16),
            ("default", EmbeddingPrecision::Bf16),
        ] {
            let created = service
                .create_collection(&config("px", tenant, precision))
                .await?;
            assert!(created.success, "{tenant} creates px");
        }

        // The tenant's batch carries THE TENANT'S precision, not the default
        // tenant's same-named entry's.
        let (_, resolved) = ops
            .resolve_record_batch_collection("px", Some("acme"))
            .await?;
        let (acme_id, name, precision) = resolved.expect("acme's px resolves");
        assert_eq!(name, "px");
        assert_eq!(precision, Some(EmbeddingScalarType::Fp16));

        // The default tenant's batch carries its own entry's precision.
        let (_, resolved) = ops.resolve_record_batch_collection("px", None).await?;
        let (default_id, _, precision) = resolved.expect("the default tenant's px resolves");
        assert_ne!(default_id, acme_id, "each tenant resolves its own entry");
        assert_eq!(precision, Some(EmbeddingScalarType::Bf16));

        // Coercion follows the resolved precision (positive shape), and no
        // precision leaves the records untouched (negative control).
        let mut records = fp32_records();
        ops.coerce_records_to_canonical_precision(
            &mut records,
            &acme_id,
            Some(EmbeddingScalarType::Fp16),
        )
        .await;
        assert_eq!(
            records[0].embeddings[0].precision,
            EmbeddingScalarType::Fp16
        );

        let mut untouched = fp32_records();
        ops.coerce_records_to_canonical_precision(&mut untouched, &acme_id, None)
            .await;
        assert_eq!(
            untouched[0].embeddings[0].precision,
            EmbeddingScalarType::Fp32,
            "no resolved precision must not coerce"
        );

        Ok(())
    }
}
