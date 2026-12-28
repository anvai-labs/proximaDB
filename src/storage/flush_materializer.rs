//! Shared per-collection flush materialization.
//!
//! The server shutdown flush (`StorageEngine::flush_memtable_to_storage`) and the
//! embedded flush (`EmbeddedDb::flush`) both have to turn a collection's unflushed
//! WAL batches into a materialized storage segment. Historically only the embedded
//! path worked; the server path relied on a never-populated `sst_storages` registry
//! plus a metadata-less coordinator and silently materialized nothing (TD-163). This
//! module is the single, shared materialization core both call, so the proven
//! recipe lives in exactly one place:
//!
//! ```text
//! resolve engine from catalog metadata → StorageFormatFactory::create_from_proto_async
//! → build collection_config + FlushParameters → engine.flush()
//! → clear flushed batches → delete the now-redundant WAL files.
//! ```
//!
//! It also applies the **A6 storage-write fence** (default-OFF) before the write,
//! so a pod displaced by a lease takeover cannot publish stale data on its way out
//! (CLAUDE.md #16). The caller supplies the resolved per-collection metadata (the
//! server reads the catalog; embedded uses its collection port) and, optionally, a
//! fallback engine to reuse.

use std::sync::{Arc, OnceLock, Weak};

use anyhow::{Context, Result};
use dashmap::DashMap;
use tokio::sync::{Mutex, OnceCell, Semaphore};

#[cfg(feature = "axis")]
use crate::index::AxisManager;

/// Flush-path AXIS projection reap target threaded through the flush entry points.
/// `Option<&AxisManager>` when AXIS is compiled in (the reap runs); `Option<&()>`
/// otherwise — the reap is cfg-gated out, so this is always `None` off. Keeping one
/// alias keeps the entry-point signatures identical across builds so callers don't
/// branch on the feature.
#[cfg(feature = "axis")]
pub(crate) type AxisFlushArg<'a> = Option<&'a AxisManager>;
#[cfg(not(feature = "axis"))]
pub(crate) type AxisFlushArg<'a> = Option<&'a ()>;
use crate::proto::proximadb_v1::{
    Collection, CollectionConfig, StorageAssignment, StorageEngine as ProtoStorageEngine,
};
use crate::storage::memtable::specialized::wal_behavior::WALBehaviorWrapper;
use crate::storage::persistence::write_ahead_log::WalContext;
use crate::storage::traits::{FlushParameters, UnifiedStorageFormat};
use crate::storage::write_fence::{
    FenceDecision, StorageWriteFence, evaluate_fence, write_fencing_enabled,
};

/// Resolved materialization inputs for one collection. The caller fills these from
/// its own metadata source (catalog for the server, collection port for embedded).
pub struct CollectionFlushPlan {
    /// Globally unique catalog object identity used for admission, scheduling,
    /// WAL ownership, and cache ownership. This is resolved once at the catalog
    /// boundary and remains native in the in-memory plan.
    pub collection_object_id: crate::core::stable_id::CollectionObjectId,
    /// Mutable display name used only to populate the transitional engine
    /// configuration DTO and human-readable diagnostics.
    pub collection_name: String,
    /// Base storage location (`file://…` / `s3://…`) for this collection.
    pub base_location: String,
    /// Immutable L2 addressing composite used only for typed object-store path
    /// composition. Admission and WAL ownership remain keyed by the L1
    /// [`CollectionObjectId`](crate::core::stable_id::CollectionObjectId).
    pub collection_identity: Option<crate::core::stable_id::CollectionIdentity>,
    /// Proto `StorageEngine` discriminant for the collection's configured engine.
    pub engine_type: i32,
    /// Vector dimension (required by NOVA flush).
    pub dimension: u32,
    /// Owning tenant, when known — the A6 fence input. `None` ⇒ fence fails open.
    pub tenant_id: Option<String>,
    /// ADR-100 D3: the tenant that owns this collection's provider requests
    /// (`effective_owner`): a collection that records no owner belongs to the
    /// default tenant, so its flush is the operator line's `default_tenant`;
    /// `None` only when its recorded owners conflict (then `ownerless_collection`).
    /// Not `tenant_id`: that is the isolation tenant, `None` for an unattributed
    /// collection, and it labels the legacy write estimates.
    pub owner: Option<String>,
    /// TD-FPRUNE-1 M1: the collection's declared filterable columns, carried from
    /// the catalog `meta` so the flush can shred them into typed user-columns
    /// (footer min/max + bloom + self-describing field-map). The transitional
    /// `collection_config` DTO the materializer rebuilds is otherwise minimal
    /// (name/engine/dimension only) and drops these — so footer filter-pruning
    /// stayed dark end-to-end. Empty ⇒ no shredding (byte-identical).
    pub filterable_columns: Vec<crate::proto::proximadb_v1::FilterableColumnSpec>,
    /// TD-FPRUNE-1 M1: whether this is a ProximaRecord (document) collection —
    /// the gate for shredding (mirrors `collection_mapping`'s precondition).
    pub enable_proxima_record: Option<bool>,
    /// TD-READFID-1: the collection's declared canonical embedding precision
    /// (proto `EmbeddingPrecision` discriminant). The flush resolves the exact-f32
    /// tier from it; without it the transitional DTO below dropped the declaration
    /// and an `fp32` collection flushed only lossy RaBitQ/SQ8 columns.
    pub canonical_embedding_precision: Option<i32>,
    /// TD-READFID-1 residual: the collection's `CollectionConfig.tags`. Every
    /// per-collection SST knob is a tag — `pax_f32_tier:`, `pax_vector_format:`,
    /// `pax_rg_layout:`, `pax_rerank_quant:`, `compaction:`, `l0_threshold:`,
    /// `workload_profile:` — and the transitional DTO used to drop them, so on
    /// the production flush only the env vars applied (e.g. `pax_f32_tier:off`
    /// could not opt an fp32 collection out of the exact tier).
    pub tags: Vec<String>,
    /// TD-READFID-1 residual: the per-collection base vector quant
    /// (`rabitq`/`sq8`/`raw_f32`); previously dropped by the DTO like `tags`.
    pub pax_vector_quant: Option<String>,
    /// TD-TIER-1 SC5: the collection's future-PUT access tier (raw proto
    /// number). The DTO used to drop every field this plan did not carry, so
    /// without it the flush — and the compaction it enqueues — never saw the
    /// tier (review B1).
    pub default_access_tier: Option<i32>,
    /// TD-TIER-1 SC6: the reservation pool a re-admission charges. Rides the
    /// plan like the tier — a flushed DTO that drops it would silently
    /// reroute a later grant to the default pool (the DTO-drop class).
    pub pool_id: Option<String>,
    /// TD-COMPACT-15: the collection's catalog POLICY PROPERTIES
    /// (`compaction.*`), carried explicitly — the engine-facing proto
    /// `Collection` has no properties field, and projecting them onto its
    /// tags would leak into catalog read-modify-write saves. Flows into
    /// `FlushParameters.collection_properties` for the flush-side policy
    /// resolvers.
    ///
    /// `Option`, mirroring `FlushParameters.collection_properties` (#2418
    /// review round 9): `Some(map)` only when the caller read the catalog
    /// (an empty map = the collection set nothing); `None` when it did not
    /// (the embedded binding, tests), so the server's broader defaults are
    /// not applied over an opt-out the flush cannot see. A plain map here
    /// silently re-introduced "empty means loaded" for every such caller.
    pub properties: Option<std::collections::HashMap<String, String>>,
    /// Deterministic 64-bit schema fingerprint from `CatalogTableSchema` (`0` = legacy/absent).
    pub schema_fingerprint: u64,
}

impl CollectionFlushPlan {
    /// Attach the catalog schema fingerprint to this flush plan.
    pub fn with_schema_fingerprint(mut self, fingerprint: u64) -> Self {
        self.schema_fingerprint = fingerprint;
        self
    }
}

/// Build a [`CollectionFlushPlan`] from a collection's catalog metadata. The single
/// recipe shared by the inline size-trigger (`spawn_inline_flush`), the periodic
/// `AutoFlushDriver`, and the shutdown flush — only *when* to fire differs across the
/// three triggers, not *what* they materialize.
pub fn flush_plan_from_collection_meta(
    meta: &crate::proto::proximadb_v1::Collection,
    properties: Option<std::collections::HashMap<String, String>>,
) -> Result<CollectionFlushPlan> {
    let config = meta.config.as_ref();
    let assignment = meta.storage_assignment.as_ref();
    let engine_type = assignment
        .map(|a| a.engine)
        .or_else(|| config.and_then(|c| c.storage_engine))
        .unwrap_or(crate::proto::proximadb_v1::StorageEngine::Sst as i32);
    let dimension = config.map(|c| c.dimension).unwrap_or(0);
    let base_location = assignment
        .map(|a| a.base_location.clone())
        .unwrap_or_default();
    let collection_identity = match assignment.map(|assignment| {
        (
            assignment.typed_account_id,
            assignment.typed_namespace_id,
            assignment.typed_collection_id,
        )
    }) {
        None | Some((None, None, None)) => None,
        Some((Some(_), Some(_), Some(_))) => Some(
            crate::storage::trait_components::path_resolver::typed_identity_from_storage_assignment(
                assignment,
            )
            .context("catalog storage assignment has an out-of-range typed identity")?,
        ),
        Some(_) => {
            anyhow::bail!(
                "catalog storage assignment has an incomplete typed account/namespace/collection identity"
            )
        }
    };
    let tenant_id = proximadb_tenant::tenant_id_of(meta);
    let owner = proximadb_tenant::effective_owner(meta);
    let collection_object_id = meta.id.parse().with_context(|| {
        format!(
            "catalog collection '{}' has a non-numeric object identity",
            meta.id
        )
    })?;
    Ok(CollectionFlushPlan {
        collection_object_id,
        collection_name: config
            .map(|config| config.name.clone())
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| collection_object_id.to_string()),
        base_location,
        collection_identity,
        engine_type,
        dimension,
        tenant_id,
        owner,
        // TD-FPRUNE-1 M1: carry the declared filterable columns from the full
        // catalog meta so the flush can shred them (the reconstructed DTO below
        // would otherwise drop them).
        filterable_columns: config
            .map(|c| c.filterable_columns.clone())
            .unwrap_or_default(),
        enable_proxima_record: config.and_then(|c| c.enable_proxima_record),
        canonical_embedding_precision: config.and_then(|c| c.canonical_embedding_precision),
        tags: config.map(|c| c.tags.clone()).unwrap_or_default(),
        pax_vector_quant: config.and_then(|c| c.pax_vector_quant.clone()),
        default_access_tier: config.and_then(|c| c.default_access_tier),
        pool_id: config.and_then(|c| c.pool_id.clone()),
        properties,
        schema_fingerprint: 0,
    })
}

/// What a single collection's materialization produced.
#[derive(Debug)]
pub struct CollectionFlushOutcome {
    /// Records submitted to the engine (post tombstone-filter) — the count used
    /// for collection stats / optimizer row estimates.
    pub vectors_submitted: u64,
    /// Records the engine reported written (`FlushResult::entries_flushed`) — the
    /// count used for flush summaries.
    pub entries_flushed: u64,
    pub bytes: u64,
}

// Test seam, the same shape as the compaction path's publication checkpoint.
// A test can fail the WAL claim completion once. That is the one fallible
// step after a segment is published, and no write-buffer operation fails it
// without also removing the batches.
#[cfg(test)]
tokio::task_local! {
    static FAIL_CLAIM_COMPLETION_ONCE: std::sync::atomic::AtomicBool;
}

/// Retire the source claim of a published flush. Fails when the retirement
/// fails, or once when a test armed [`FAIL_CLAIM_COMPLETION_ONCE`].
async fn retire_flush_claim(
    write_buffer: &WALBehaviorWrapper,
    claim: &mut crate::storage::memtable::specialized::wal_behavior::WALFlushBatchClaim,
) -> Result<()> {
    #[cfg(test)]
    if let Ok(fail) = FAIL_CLAIM_COMPLETION_ONCE
        .try_with(|fail| fail.swap(false, std::sync::atomic::Ordering::SeqCst))
        && fail
    {
        anyhow::bail!("injected: the WAL claim completion failed");
    }
    write_buffer.complete_flush_claim(claim).await.map(|_| ())
}

/// Process-wide owner of flush engines, per-collection serialization, and
/// bounded cross-collection admission (ADR-081).
struct FlushExecutionCoordinator {
    collection_gates: DashMap<crate::core::stable_id::CollectionIdentity, Weak<Mutex<()>>>,
    engines: DashMap<i32, Arc<OnceCell<Arc<dyn UnifiedStorageFormat>>>>,
    permits: Arc<Semaphore>,
}

impl FlushExecutionCoordinator {
    fn new(max_parallel_flushes: usize) -> Self {
        Self {
            collection_gates: DashMap::new(),
            engines: DashMap::new(),
            permits: Arc::new(Semaphore::new(max_parallel_flushes.max(1))),
        }
    }

    fn collection_gate(&self, plan: &CollectionFlushPlan) -> Arc<Mutex<()>> {
        let key = plan.collection_identity.unwrap_or_default();
        if self.collection_gates.len() > 4_096 {
            self.collection_gates
                .retain(|_, gate| gate.strong_count() > 0);
        }
        match self.collection_gates.entry(key) {
            dashmap::mapref::entry::Entry::Occupied(mut entry) => {
                if let Some(gate) = entry.get().upgrade() {
                    gate
                } else {
                    let gate = Arc::new(Mutex::new(()));
                    entry.insert(Arc::downgrade(&gate));
                    gate
                }
            }
            dashmap::mapref::entry::Entry::Vacant(entry) => {
                let gate = Arc::new(Mutex::new(()));
                entry.insert(Arc::downgrade(&gate));
                gate
            }
        }
    }

    async fn engine_for(
        &self,
        engine_type: ProtoStorageEngine,
        fallback_engine: Option<Arc<dyn UnifiedStorageFormat>>,
    ) -> Result<Arc<dyn UnifiedStorageFormat>> {
        let key = engine_type as i32;
        let cell = self
            .engines
            .entry(key)
            .or_insert_with(|| Arc::new(OnceCell::new()))
            .clone();
        let engine = cell
            .get_or_try_init(|| async move {
                // Route to the collection's DECLARED engine via the factory.
                // The fallback engine is a create-FAILURE fallback only: the
                // previous `if let Some(engine) = fallback_engine` returned it
                // unconditionally, so any caller supplying one (embedded mode
                // passes the unified SST engine) flushed EVERY collection
                // through SST regardless of its declared engine — engine/read
                // mismatch: a HELIX collection flushed to SST files was then
                // searched by HelixEngine, which found zero .helix SSTables
                // and returned empty results (the embedded 1536-d failure).
                match crate::storage::engines::factory::StorageFormatFactory::create_from_proto_async(
                    engine_type,
                )
                .await
                {
                    Ok(engine) => Ok(engine),
                    Err(create_err) => {
                        if let Some(engine) = fallback_engine {
                            tracing::warn!(
                                engine = engine_type.as_str_name(),
                                error = %create_err,
                                "canonical flush engine construction failed;                                  falling back to the unified engine"
                            );
                            return Ok(engine);
                        }
                        Err(create_err).with_context(|| {
                            format!(
                                "failed to construct canonical {} flush engine",
                                engine_type.as_str_name()
                            )
                        })
                    }
                }
            })
            .await?;
        Ok(engine.clone())
    }
}

static FLUSH_EXECUTION_COORDINATOR: OnceLock<FlushExecutionCoordinator> = OnceLock::new();

pub(crate) fn default_parallel_flushes() -> usize {
    crate::core::config::SstConfig::default()
        .background_thread_count
        .max(1) as usize
}

fn flush_execution_coordinator() -> &'static FlushExecutionCoordinator {
    FLUSH_EXECUTION_COORDINATOR
        .get_or_init(|| FlushExecutionCoordinator::new(default_parallel_flushes()))
}

/// Configure the process-wide flush concurrency before the first materializer
/// runs. Production calls this from `StorageEngine::start` using the existing
/// SST background worker setting; tests may rely on the bounded default.
pub fn configure_flush_admission(max_parallel_flushes: usize) {
    if FLUSH_EXECUTION_COORDINATOR
        .set(FlushExecutionCoordinator::new(max_parallel_flushes))
        .is_err()
    {
        tracing::debug!(
            requested = max_parallel_flushes,
            "flush admission coordinator already initialized; retaining its original limit"
        );
    }
}

/// Seed the canonical engine instance for a storage format.
///
/// The composition root uses this for SST so flush and compaction share the
/// configured worker pool. Other formats are constructed lazily once by the
/// coordinator until their composition roots provide an instance.
pub async fn register_flush_engine(
    engine_type: ProtoStorageEngine,
    engine: Arc<dyn UnifiedStorageFormat>,
) {
    flush_execution_coordinator()
        .register_engine(engine_type, engine)
        .await;
}

impl FlushExecutionCoordinator {
    /// Seed the canonical engine instance for a storage format on THIS
    /// coordinator (the free function does the same for the process-wide
    /// one). Composition roots use it to share configured instances across
    /// flush and compaction; tests use it to inject recording engines — the
    /// flush-time `fallback_engine` is a create-FAILURE fallback, not an
    /// injection point.
    pub async fn register_engine(
        &self,
        engine_type: ProtoStorageEngine,
        engine: Arc<dyn UnifiedStorageFormat>,
    ) {
        let cell = self
            .engines
            .entry(engine_type as i32)
            .or_insert_with(|| Arc::new(OnceCell::new()))
            .clone();
        let requested = engine.clone();
        let resolved = cell.get_or_init(|| async move { engine }).await;
        if !Arc::ptr_eq(resolved, &requested) {
            tracing::warn!(
                engine = engine_type.as_str_name(),
                "flush engine was resolved before registration; retaining the existing canonical instance"
            );
        }
    }
}

struct FlushAdmissionTicket;

impl FlushAdmissionTicket {
    fn new(wait: std::time::Duration) -> Self {
        crate::metrics::wal_flush_metrics::record_admission_wait(wait.as_secs_f64());
        crate::metrics::wal_flush_metrics::inc_admitted_in_flight();
        Self
    }
}

impl Drop for FlushAdmissionTicket {
    fn drop(&mut self) {
        crate::metrics::wal_flush_metrics::dec_admitted_in_flight();
    }
}

/// Cancellation-safe metrics ownership for an exact source claim.
///
/// The WAL claim itself owns correctness. This companion keeps the observable
/// gauge/counter consistent when a task is aborted at any await point.
struct FlushClaimTicket {
    collection_id: String,
    batch_count: u64,
    completed: bool,
}

impl FlushClaimTicket {
    fn new(collection_id: &str, batch_count: usize) -> Self {
        crate::metrics::wal_flush_metrics::set_claimed_batches(collection_id, batch_count as i64);
        Self {
            collection_id: collection_id.to_string(),
            batch_count: batch_count as u64,
            completed: false,
        }
    }

    fn complete(&mut self) {
        crate::metrics::wal_flush_metrics::set_claimed_batches(&self.collection_id, 0);
        self.completed = true;
    }
}

impl Drop for FlushClaimTicket {
    fn drop(&mut self) {
        if self.completed {
            return;
        }
        crate::metrics::wal_flush_metrics::record_claim_rollback(
            &self.collection_id,
            self.batch_count,
        );
        crate::metrics::wal_flush_metrics::set_claimed_batches(&self.collection_id, 0);
    }
}

/// Materialize one collection's unflushed WAL batches to its configured storage
/// engine. Returns `Ok(None)` when there is nothing to flush, `Err` when the A6
/// fence rejects the write or the storage flush fails.
///
/// A6 fence (default-OFF; `PROXIMADB_WRITE_FENCING=1`) is checked first — before
/// any record read or storage write — so a fenced-out pod is rejected at the
/// boundary. Fail-open when the gate is off, no fence is wired, or the tenant is
/// unknown.
///
/// `free_wal` controls whether the source WAL is reclaimed after the segment is
/// written. Post-TD-165 (cold-read recall fixed) **both callers pass `true`**: clear
/// the flushed batches and delete the WAL files (no 2× WAL+segment overhead), so the
/// materialized segment — not a WAL replay — is the durable restart-recall source.
/// The flag is retained (rather than inlined) as an explicit safety valve: passing
/// `false` keeps the WAL so recovery replays it into the FP32 memtable (exact recall
/// that bypasses the cold SST path) — the escape hatch if a cold-read regression
/// ever resurfaces. No caller uses `false` today.
///
/// `axis_index_manager` is the AxisManager whose in-memory `collection_vectors`
/// projection must be reaped after the segment is durable (TD-FLUSH-1). Inserted
/// vectors live in two places pre-flush — the WAL batches AND this projection — and
/// before TD-FLUSH-1 only the WAL was cleared, so the projection grew unbounded
/// (OOM) and warm GETs served from the stale copy (masked cold-read bugs). Pass
/// `None` only when no AxisManager owns this collection (recovery / tests); the
/// projection is then left as-is (caller's responsibility). Failure to reap is
/// logged and non-fatal — the durable segment is the source of truth post-flush.
pub async fn materialize_collection(
    wal_context: &Arc<WalContext>,
    write_buffer: &Arc<WALBehaviorWrapper>,
    plan: &CollectionFlushPlan,
    fence: Option<&Arc<dyn StorageWriteFence>>,
    fallback_engine: Option<Arc<dyn UnifiedStorageFormat>>,
    free_wal: bool,
    axis_index_manager: AxisFlushArg<'_>,
) -> Result<Option<CollectionFlushOutcome>> {
    materialize_collection_with_coordinator_mode(
        wal_context,
        flush_execution_coordinator(),
        write_buffer,
        plan,
        fence,
        fallback_engine,
        free_wal,
        axis_index_manager,
        CollectionAdmission::Wait,
    )
    .await
}

/// Inline-trigger variant that collapses a burst when this collection already
/// has a materialization in progress. The same canonical coordinator owns the
/// decision; no trigger-local semaphore or scheduling registry is involved.
pub async fn materialize_collection_if_idle(
    wal_context: &Arc<WalContext>,
    write_buffer: &Arc<WALBehaviorWrapper>,
    plan: &CollectionFlushPlan,
    fence: Option<&Arc<dyn StorageWriteFence>>,
    fallback_engine: Option<Arc<dyn UnifiedStorageFormat>>,
    free_wal: bool,
    axis_index_manager: AxisFlushArg<'_>,
) -> Result<Option<CollectionFlushOutcome>> {
    materialize_collection_with_coordinator_mode(
        wal_context,
        flush_execution_coordinator(),
        write_buffer,
        plan,
        fence,
        fallback_engine,
        free_wal,
        axis_index_manager,
        CollectionAdmission::SkipIfBusy,
    )
    .await
}

#[derive(Clone, Copy)]
enum CollectionAdmission {
    Wait,
    SkipIfBusy,
}

#[cfg(test)]
async fn materialize_collection_with_coordinator(
    coordinator: &FlushExecutionCoordinator,
    write_buffer: &Arc<WALBehaviorWrapper>,
    plan: &CollectionFlushPlan,
    fence: Option<&Arc<dyn StorageWriteFence>>,
    fallback_engine: Option<Arc<dyn UnifiedStorageFormat>>,
    free_wal: bool,
    axis_index_manager: AxisFlushArg<'_>,
) -> Result<Option<CollectionFlushOutcome>> {
    // A test drives the flush without a manifest, as an open makes none.
    let wal_context = Arc::new(crate::storage::persistence::write_ahead_log::WalContext::new());
    materialize_collection_with_coordinator_mode(
        &wal_context,
        coordinator,
        write_buffer,
        plan,
        fence,
        fallback_engine,
        free_wal,
        axis_index_manager,
        CollectionAdmission::Wait,
    )
    .await
}

/// ADR-100 D3 (PR-2): the flush is background work owned by the collection's
/// owner (`plan.owner`) — every provider request it issues is billed to that
/// tenant. A collection that records no owner is the default tenant's, which
/// the provider family carries as the operator line's `default_tenant`; one
/// whose recorded owners conflict is `Operator("ownerless_collection")`
/// (operator line, alertable). Never unscoped.
#[allow(clippy::too_many_arguments)]
async fn materialize_collection_with_coordinator_mode(
    wal_context: &Arc<WalContext>,
    coordinator: &FlushExecutionCoordinator,
    write_buffer: &Arc<WALBehaviorWrapper>,
    plan: &CollectionFlushPlan,
    fence: Option<&Arc<dyn StorageWriteFence>>,
    fallback_engine: Option<Arc<dyn UnifiedStorageFormat>>,
    free_wal: bool,
    axis_index_manager: AxisFlushArg<'_>,
    collection_admission: CollectionAdmission,
) -> Result<Option<CollectionFlushOutcome>> {
    crate::observability::io_trace::with_collection_scope(
        plan.owner.as_deref(),
        "bg:flush",
        materialize_collection_scoped(
            wal_context,
            coordinator,
            write_buffer,
            plan,
            fence,
            fallback_engine,
            free_wal,
            axis_index_manager,
            collection_admission,
        ),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn materialize_collection_scoped(
    wal_context: &Arc<WalContext>,
    coordinator: &FlushExecutionCoordinator,
    write_buffer: &Arc<WALBehaviorWrapper>,
    plan: &CollectionFlushPlan,
    fence: Option<&Arc<dyn StorageWriteFence>>,
    fallback_engine: Option<Arc<dyn UnifiedStorageFormat>>,
    free_wal: bool,
    axis_index_manager: AxisFlushArg<'_>,
    collection_admission: CollectionAdmission,
) -> Result<Option<CollectionFlushOutcome>> {
    let collection_id_text = plan.collection_object_id.to_string();

    // A6 storage-write fence — reject a displaced pod before touching storage.
    if write_fencing_enabled() {
        let now_ms = chrono::Utc::now().timestamp_millis();
        if evaluate_fence(
            true,
            fence,
            plan.tenant_id.as_deref(),
            &collection_id_text,
            now_ms,
        )
        .await
            == FenceDecision::Fenced
        {
            tracing::warn!(
                target: "proximadb.fence",
                tenant_id = plan.tenant_id.as_deref().unwrap_or("<unknown>"),
                collection_object_id = plan.collection_object_id,
                "🛡️ A6 fence: this pod is fenced out; rejecting stale-pod flush before storage write"
            );
            return Err(anyhow::anyhow!(
                "A6 storage-write fence: pod is fenced out of collection '{}' (tenant '{}') — a live lease is held by another pod",
                plan.collection_object_id,
                plan.tenant_id.as_deref().unwrap_or("<unknown>")
            ));
        }
    }

    // ADR-081 D1: serialize only this collection. Contenders wait without
    // consuming a global worker permit, so a hot collection cannot starve
    // independent collections.
    let collection_gate = coordinator.collection_gate(plan);
    let _collection_guard = match collection_admission {
        CollectionAdmission::Wait => collection_gate.lock_owned().await,
        CollectionAdmission::SkipIfBusy => match collection_gate.try_lock_owned() {
            Ok(guard) => guard,
            Err(_) => {
                tracing::trace!(
                    collection_object_id = plan.collection_object_id,
                    "inline flush collapsed into the collection's admitted materialization"
                );
                return Ok(None);
            }
        },
    };
    if write_buffer
        .unflushed_batch_count(&collection_id_text)
        .await
        == 0
    {
        return Ok(None);
    }

    let permit_wait = std::time::Instant::now();
    let _permit = coordinator
        .permits
        .clone()
        .acquire_owned()
        .await
        .map_err(|_| anyhow::anyhow!("flush admission coordinator is closed"))?;
    let _admission_ticket = FlushAdmissionTicket::new(permit_wait.elapsed());

    // Resolve one canonical engine per configured storage format. An
    // unrecognized engine id or construction failure is fail-closed; silently
    // substituting SST would write bytes in the wrong format.
    let proto_engine = ProtoStorageEngine::try_from(plan.engine_type).map_err(|_| {
        anyhow::anyhow!(
            "flush: collection '{}' declares an unrecognized storage engine id {} — \
             refusing to substitute a default engine",
            plan.collection_object_id,
            plan.engine_type
        )
    })?;
    let engine = coordinator
        .engine_for(proto_engine, fallback_engine)
        .await?;

    // Collection config carries engine + dimension + the on-disk layout path so the
    // flush writes into the same directory recovery reads from.
    let (typed_account_id, typed_namespace_id, typed_collection_id) = match plan.collection_identity
    {
        Some(identity) => (
            Some(identity.account_id),
            Some(u32::from(identity.namespace_id)),
            Some(identity.collection_id),
        ),
        None => (None, None, None),
    };
    let collection_config = Collection {
        id: collection_id_text.clone(),
        storage_assignment: Some(StorageAssignment {
            base_location: plan.base_location.clone(),
            engine: plan.engine_type,
            typed_account_id,
            typed_namespace_id,
            typed_collection_id,
            ..Default::default()
        }),
        config: Some(CollectionConfig {
            name: plan.collection_name.clone(),
            storage_engine: Some(plan.engine_type),
            dimension: plan.dimension,
            // TD-FPRUNE-1 M1: propagate the filterable columns + proxima-record
            // flag so `resolve_flush_shred_spec` can shred declared tags into
            // typed user-columns (footer filter-pruning). These were dropped by
            // this transitional DTO, keeping footer-pruning dark end-to-end.
            filterable_columns: plan.filterable_columns.clone(),
            enable_proxima_record: plan.enable_proxima_record,
            canonical_embedding_precision: plan.canonical_embedding_precision,
            // TD-READFID-1 residual: per-collection PAX/compaction knobs. All are
            // footer/magic-detected optional sections or writer choices the
            // mixed-format reader already handles (see the per-knob tests).
            tags: plan.tags.clone(),
            pax_vector_quant: plan.pax_vector_quant.clone(),
            default_access_tier: plan.default_access_tier,
            pool_id: plan.pool_id.clone(),
            ..Default::default()
        }),
        ..Default::default()
    };

    // ADR-081 D3: engine admission occurs before a source claim and before
    // cloning any ProximaRecord. The preflight payload is metadata-only.
    let preflight_params = FlushParameters {
        collection_id: Some(plan.collection_object_id.to_string()),
        force: true,
        synchronous: true,
        collection_config: Some(collection_config.clone()),
        ..Default::default()
    };
    if let Err(error) = engine.preflight_flush(&preflight_params).await {
        crate::metrics::wal_flush_metrics::record_admission(&collection_id_text, false);
        return Err(error);
    }
    crate::metrics::wal_flush_metrics::record_admission(&collection_id_text, true);

    // Exact source ownership is acquired only after engine admission. The
    // claim's Drop releases every batch on error or future cancellation.
    let Some(mut claim) = write_buffer
        .claim_unflushed_batches(&collection_id_text)
        .await?
    else {
        tracing::debug!(
            collection_object_id = plan.collection_object_id,
            "flush: no unclaimed WAL batches"
        );
        return Ok(None);
    };
    let mut claim_ticket = FlushClaimTicket::new(&collection_id_text, claim.batch_ids().len());

    // Vector-proportional work starts here, inside the admitted job. The claim
    // holds whole batches, tombstones and rows without a vector included. SST,
    // NOVA and HELIX store them (TD-FLUSH-9); an engine that cannot must fail the flush,
    // which keeps the batches in the log.
    let vector_records: Vec<proximadb_records::ProximaRecord> = claim
        .batches()
        .iter()
        .flat_map(|batch| batch.vector_records.iter().cloned())
        .collect();
    let vector_count = vector_records.len() as u64;
    let serving_index = crate::storage::common::axis_flush_hook::flush_axis_manager();
    let gone_from_search = match serving_index {
        Some(_) => rows_without_a_live_vector(&vector_records),
        None => Vec::new(),
    };
    let flush_params = FlushParameters {
        collection_id: Some(plan.collection_object_id.to_string()),
        force: true,
        synchronous: true,
        vector_records,
        batch_ids: claim.batches().iter().map(|batch| batch.batch_id).collect(),
        collection_config: Some(collection_config),
        // TD-COMPACT-15: policy properties ride the flush so the
        // compaction-strategy resolver sees the property channel.
        // Loaded-or-not is carried from the plan builder verbatim.
        collection_properties: plan.properties.clone(),
        ..Default::default()
    }
    .with_schema_fingerprint(plan.schema_fingerprint);

    // The single trait `flush()` funnel (validation + post-processing + do_flush).
    let result = match engine.flush(flush_params).await {
        Ok(result) => result,
        Err(error) => return Err(error),
    };
    if !result.success {
        anyhow::bail!(
            "{} flush returned an unsuccessful publication result for '{}'; exact WAL claim retained for retry",
            engine.engine_name(),
            plan.collection_object_id
        );
    }
    let bytes = result.bytes_written.unwrap_or(0);
    let entries_flushed = result.entries_flushed.unwrap_or(0);

    // Per-tenant object-store WRITE metering (co-design KIU/KSU write side). This is the single
    // tenant-aware flush funnel through which every engine's memtable→object-store segment write
    // passes, so metering here — rather than at each per-engine PAX/segment write call site —
    // keeps the emission DRY and engine-neutral (SST/HELIX/NOVA all funnel through
    // `engine.flush()` above). It mirrors the read side's `record_object_store_op(.., "fetch_pax")`.
    //
    // OSS boundary: this emits NEUTRAL usage telemetry only (byte + op counts attributed by
    // tenant) — no pricing, no $/unit weights, no cloud-cost constants. Applying policy weights to
    // these dimensions is the commercial anvaiops control plane's concern, never OSS code.
    //
    // Tier "hot" is the write-time default: a fresh flush writes hot, and an unset
    // `storage_class` ⇒ the account/backend default. A zero-byte engine
    // publication records nothing.
    if bytes > 0 {
        let tenant = plan.tenant_id.as_deref();
        crate::metrics::consumption_metrics::record_object_store_op(tenant, "flush_write");
        crate::metrics::consumption_metrics::record_object_store_write_bytes_by_tier(
            tenant.unwrap_or(""),
            "hot",
            bytes,
        );
    }

    // Bytes at rest: the segment is published, so the collection's durable
    // bytes grew by exactly what the engine wrote. Reported here, as soon as
    // the engine acknowledges the publication, and not after the WAL claim is
    // retired below. Retiring the claim can fail after the publication. When
    // it does, the claim is released and the same batches are flushed again.
    // On the staged path that retry publishes a second segment, with a name of
    // its own, so the bytes are on disk twice until compaction retires one. The
    // retry reports again, and the ledger matches the disk. A flush that keeps
    // the WAL (`free_wal` false) reports for the same reason.
    //
    // A design in which a retry overwrites the same key must report after the
    // retirement instead, or one segment is counted twice. #2589 was such a
    // design. #2592 withdrew it and restored staging.
    //
    // Every server flush trigger (auto, inline, shutdown, operator) passes
    // this funnel for every engine, so this is the one place a WAL-driven
    // flush reports them. No-op with no sink registered (the embedded
    // binding keeps its own `update_stats` call).
    crate::storage::at_rest::record_collection_bytes(
        plan.collection_object_id,
        i64::try_from(bytes).unwrap_or(i64::MAX),
    );

    // Before the log lets go of the deletes: until then they hide the index's older copies.
    // `axis_index_manager` is not the index that a search asks (TD-AXIS-5).
    if let Some(index) = serving_index {
        index
            .forget_flushed_rows(&collection_id_text, &gone_from_search)
            .await
            .context("flush: the index still holds deleted rows; the log keeps the deletes")?;
    }

    // WAL cleanup after successful publication retires only the exact claim.
    // Batches appended while the segment encoded remain unflushed.
    if free_wal {
        let batch_id_strings = claim.batch_ids().to_vec();
        if let Err(error) = retire_flush_claim(write_buffer, &mut claim).await {
            return Err(error).with_context(|| {
                format!(
                    "flush segment published but exact WAL retirement failed for '{}'",
                    plan.collection_object_id
                )
            });
        }
        claim_ticket.complete();

        if !batch_id_strings.is_empty()
            && let Some(service) = wal_context.manifest_service()
            && let Err(e) = service
                .mark_flushed_and_delete_files(&batch_id_strings)
                .await
        {
            tracing::warn!(
                "flush: failed to delete WAL files for '{}': {}",
                plan.collection_object_id,
                e
            );
        }
    } else {
        tracing::debug!(
            "flush: kept WAL for '{}' (free_wal=false) — recovery replays it for exact recall",
            plan.collection_object_id
        );
    }

    // TD-FLUSH-1: reap the AxisManager's in-memory `collection_vectors` projection
    // for this collection now that the durable segment is written. The WAL cleanup
    // above only clears the memtable batches — inserted vectors ALSO live in the
    // AxisManager projection (used for warm reads + cold-index hydration), and
    // leaving it resident caused unbounded memory growth (OOM) and masked cold-read
    // bugs (warm GETs served from the stale copy). Non-fatal: the segment is the
    // source of truth post-flush, so a reap failure is logged, not fatal.
    // Do not clear AXIS records belonging to batches that arrived while this
    // flush encoded. Once the WAL delta reaches empty, the whole projection is
    // safe to reap.
    let collection_wal_empty = write_buffer
        .get_unflushed_batches(&collection_id_text)
        .await
        .map(|batches| batches.is_empty())
        .unwrap_or(false);
    #[cfg(feature = "axis")]
    if collection_wal_empty
        && let Some(axis) = axis_index_manager
        && let Err(e) = axis.clear_collection_vectors(&collection_id_text).await
    {
        tracing::warn!(
            "flush: failed to clear in-memory collection_vectors for '{}': {}",
            plan.collection_object_id,
            e
        );
    }
    // When AXIS is compiled out there is no in-memory projection to reap; the
    // durable segment written above is the sole source of truth.
    #[cfg(not(feature = "axis"))]
    let _ = (collection_wal_empty, axis_index_manager);

    Ok(Some(CollectionFlushOutcome {
        vectors_submitted: vector_count,
        entries_flushed,
        bytes,
    }))
}

/// The rows whose newest copy is dead or has no vector. A row that was deleted and written again
/// stays: a search may have indexed its new copy from the published segment already.
fn rows_without_a_live_vector(
    records: &[proximadb_records::ProximaRecord],
) -> Vec<proximadb_records::ProximaRecord> {
    let now_ns = proximadb_kernel::time::now_unix_ns();
    let mut newest = proximadb_records::NewestVersionIndex::new();
    for record in records {
        newest.observe(&record.oid, record.version_key());
    }
    records
        .iter()
        .filter(|record| record.is_dead(now_ns) || !record.has_vector())
        .filter(|record| newest.is_newest(&record.oid, &record.version_key()))
        .cloned()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::memtable::core::MemtableConfig;
    use crate::storage::memtable::specialized::wal_behavior::WALVectorBatch;
    use crate::storage::persistence::write_ahead_log::BatchId;
    use crate::storage::traits::{
        CompactionParameters, CompactionResult, FlushResult, StorageEngineStrategy,
        StorageQueryContext,
    };
    use serial_test::serial;
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use tokio::sync::{Barrier, Notify};

    struct ActiveFlush<'a>(&'a AtomicUsize);

    impl Drop for ActiveFlush<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }

    struct RecordingEngine {
        preflight_allowed: AtomicBool,
        fail_flush: AtomicBool,
        successful_result: AtomicBool,
        preflight_calls: AtomicUsize,
        flush_calls: AtomicUsize,
        active_flushes: AtomicUsize,
        max_active_flushes: AtomicUsize,
        rendezvous: Option<Arc<Barrier>>,
        wait_for_release: bool,
        entered_flush: Notify,
        release_flush: Notify,
        last_storage_assignment: Mutex<Option<StorageAssignment>>,
        last_precision: Mutex<Option<i32>>,
        last_config: Mutex<Option<CollectionConfig>>,
        /// The id and the write time of each row of the last flush.
        last_rows: Mutex<Vec<(String, i64)>>,
    }

    impl RecordingEngine {
        fn new() -> Self {
            Self {
                preflight_allowed: AtomicBool::new(true),
                fail_flush: AtomicBool::new(false),
                successful_result: AtomicBool::new(true),
                preflight_calls: AtomicUsize::new(0),
                flush_calls: AtomicUsize::new(0),
                active_flushes: AtomicUsize::new(0),
                max_active_flushes: AtomicUsize::new(0),
                rendezvous: None,
                wait_for_release: false,
                entered_flush: Notify::new(),
                release_flush: Notify::new(),
                last_storage_assignment: Mutex::new(None),
                last_precision: Mutex::new(None),
                last_config: Mutex::new(None),
                last_rows: Mutex::default(),
            }
        }

        fn with_rendezvous(parties: usize) -> Self {
            Self {
                rendezvous: Some(Arc::new(Barrier::new(parties))),
                ..Self::new()
            }
        }

        fn blocking() -> Self {
            Self {
                wait_for_release: true,
                ..Self::new()
            }
        }
    }

    #[async_trait::async_trait]
    impl UnifiedStorageFormat for RecordingEngine {
        fn engine_name(&self) -> &'static str {
            "recording"
        }

        fn engine_version(&self) -> &'static str {
            "test"
        }

        fn strategy(&self) -> StorageEngineStrategy {
            StorageEngineStrategy::Sst
        }

        async fn preflight_flush(&self, _params: &FlushParameters) -> Result<()> {
            self.preflight_calls.fetch_add(1, Ordering::SeqCst);
            if self.preflight_allowed.load(Ordering::SeqCst) {
                Ok(())
            } else {
                anyhow::bail!("test admission rejection")
            }
        }

        async fn do_flush(&self, params: &FlushParameters) -> Result<FlushResult> {
            self.flush_calls.fetch_add(1, Ordering::SeqCst);
            *self.last_rows.lock().expect("test rows lock") = params
                .vector_records
                .iter()
                .map(|row| (row.oid.clone(), row.updated_at_ns))
                .collect();
            *self
                .last_storage_assignment
                .lock()
                .expect("test storage-assignment lock") = params
                .collection_config
                .as_ref()
                .and_then(|collection| collection.storage_assignment.clone());
            *self.last_precision.lock().expect("test precision lock") = params
                .collection_config
                .as_ref()
                .and_then(|collection| collection.config.as_ref())
                .and_then(|config| config.canonical_embedding_precision);
            *self.last_config.lock().expect("test config lock") = params
                .collection_config
                .as_ref()
                .and_then(|collection| collection.config.clone());
            let active = self.active_flushes.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_active_flushes.fetch_max(active, Ordering::SeqCst);
            let _active_guard = ActiveFlush(&self.active_flushes);

            if let Some(rendezvous) = &self.rendezvous {
                rendezvous.wait().await;
            }
            if self.wait_for_release {
                self.entered_flush.notify_one();
                self.release_flush.notified().await;
            }
            if self.fail_flush.load(Ordering::SeqCst) {
                anyhow::bail!("test flush failure")
            }

            Ok(FlushResult {
                success: self.successful_result.load(Ordering::SeqCst),
                entries_flushed: Some(params.vector_records.len() as u64),
                bytes_written: Some(params.vector_records.len() as u64 * 32),
                ..Default::default()
            })
        }

        async fn do_compact(&self, _params: &CompactionParameters) -> Result<CompactionResult> {
            Ok(CompactionResult::default())
        }

        async fn collect_engine_metrics(&self) -> Result<HashMap<String, serde_json::Value>> {
            Ok(HashMap::new())
        }

        async fn vector_by_id(
            &self,
            _collection_id: &str,
            _base_path: &str,
            _vector_id: &str,
        ) -> Result<Option<proximadb_records::ProximaRecord>> {
            Ok(None)
        }

        async fn search_vectors_unified(
            &self,
            _ctx: &StorageQueryContext,
        ) -> Result<Vec<proximadb_search_types::results::OptimizedSearchRecord>> {
            Ok(Vec::new())
        }
    }

    fn plan(collection_object_id: u64) -> CollectionFlushPlan {
        CollectionFlushPlan {
            collection_object_id,
            collection_name: format!("collection-{collection_object_id}"),
            base_location: "file:///tmp/adr081-tests".to_string(),
            // Distinct composite per plan (ADR-0083 rev2: the flush gate keys on this).
            collection_identity: Some(crate::core::stable_id::CollectionIdentity {
                account_id: 1,
                namespace_id: 1,
                collection_id: collection_object_id as u32,
            }),
            engine_type: ProtoStorageEngine::Sst as i32,
            dimension: 2,
            tenant_id: Some("test-tenant".to_string()),
            owner: Some("test-tenant".to_string()),
            filterable_columns: Vec::new(),
            enable_proxima_record: None,
            canonical_embedding_precision: None,
            tags: Vec::new(),
            pax_vector_quant: None,
            default_access_tier: None,
            pool_id: None,
            properties: None,
            schema_fingerprint: 0,
        }
    }

    fn record(oid: &str) -> proximadb_records::ProximaRecord {
        proximadb_records::ProximaRecord {
            oid: oid.to_string(),
            embeddings: vec![proximadb_records::EmbeddingCell::new_fp32(
                "test",
                "dense_vector",
                2,
                vec![1.0, 2.0],
            )],
            ..Default::default()
        }
    }

    fn tombstone(oid: &str) -> proximadb_records::ProximaRecord {
        proximadb_records::ProximaRecord {
            oid: oid.to_string(),
            valid_to_ns: Some(0),
            origin: Some("delete".to_string()),
            ..Default::default()
        }
    }

    async fn add_records_batch(
        write_buffer: &WALBehaviorWrapper,
        collection_object_id: u64,
        records: Vec<proximadb_records::ProximaRecord>,
    ) {
        write_buffer
            .add_vector_batch(
                &collection_object_id.to_string(),
                WALVectorBatch {
                    batch_id: BatchId::new(),
                    total_size_bytes: WALVectorBatch::estimate_records_size(&records),
                    vector_records: Arc::new(records),
                    timestamp: std::time::SystemTime::now(),
                    is_flushed: false,
                    metadata_bloom_filter: None,
                },
            )
            .await
            .expect("test batch must enter the WAL");
    }

    /// A real SST engine whose `s3://` is `backend`, registered with a
    /// coordinator of `permits`.
    async fn sst_engine_over_s3(
        backend: Arc<dyn crate::storage::persistence::filesystem::FileSystem>,
        permits: usize,
    ) -> (
        Arc<crate::storage::engines::sst::SstEngine>,
        FlushExecutionCoordinator,
    ) {
        let mut filesystem = crate::storage::persistence::filesystem::FilesystemFactory::create(
            crate::storage::persistence::filesystem::FilesystemConfig::default(),
        )
        .await
        .expect("filesystem factory");
        filesystem.register_test_backend("s3", backend);
        let engine = Arc::new(
            crate::storage::engines::sst::SstEngine::new_with_config(
                crate::core::SstConfig::default(),
                Arc::new(filesystem),
                Arc::new(proximadb_distance_kernel::engine::UnifiedDistanceCompute::default()),
            )
            .await
            .expect("sst engine"),
        );
        let coordinator = FlushExecutionCoordinator::new(permits);
        coordinator
            .register_engine(ProtoStorageEngine::Sst, engine.clone())
            .await;
        (engine, coordinator)
    }

    async fn add_batch(write_buffer: &WALBehaviorWrapper, collection_object_id: u64, oid: &str) {
        add_records_batch(write_buffer, collection_object_id, vec![record(oid)]).await;
    }

    #[tokio::test]
    async fn adr081_rejection_happens_before_batch_claim_or_flush() {
        let coordinator = FlushExecutionCoordinator::new(1);
        let write_buffer = Arc::new(WALBehaviorWrapper::new(MemtableConfig::default()));
        add_batch(&write_buffer, 101, "v0").await;
        let engine = Arc::new(RecordingEngine::new());
        engine.preflight_allowed.store(false, Ordering::SeqCst);

        coordinator
            .register_engine(ProtoStorageEngine::Sst, engine.clone())
            .await;
        coordinator
            .register_engine(ProtoStorageEngine::Sst, engine.clone())
            .await;
        let error = materialize_collection_with_coordinator(
            &coordinator,
            &write_buffer,
            &plan(101),
            None,
            None,
            true,
            None,
        )
        .await
        .expect_err("preflight must reject the job");

        assert!(error.to_string().contains("admission rejection"));
        assert_eq!(engine.preflight_calls.load(Ordering::SeqCst), 1);
        assert_eq!(engine.flush_calls.load(Ordering::SeqCst), 0);
        assert_eq!(write_buffer.claimed_flush_batch_count("101").unwrap(), 0);
        assert_eq!(
            write_buffer
                .get_unflushed_batches("101")
                .await
                .unwrap()
                .len(),
            1
        );
    }

    #[tokio::test]
    async fn adr081_zero_byte_source_batch_is_not_mistaken_for_empty() {
        let coordinator = FlushExecutionCoordinator::new(1);
        let write_buffer = Arc::new(WALBehaviorWrapper::new(MemtableConfig::default()));
        let records = vec![record("legacy-zero")];
        write_buffer
            .add_vector_batch(
                "102",
                WALVectorBatch {
                    batch_id: BatchId::new(),
                    vector_records: Arc::new(records),
                    timestamp: std::time::SystemTime::now(),
                    total_size_bytes: 0,
                    is_flushed: false,
                    metadata_bloom_filter: None,
                },
            )
            .await
            .expect("legacy zero-byte batch must enter the WAL");
        let engine = Arc::new(RecordingEngine::new());

        coordinator
            .register_engine(ProtoStorageEngine::Sst, engine.clone())
            .await;
        coordinator
            .register_engine(ProtoStorageEngine::Sst, engine.clone())
            .await;
        let outcome = materialize_collection_with_coordinator(
            &coordinator,
            &write_buffer,
            &plan(102),
            None,
            None,
            true,
            None,
        )
        .await
        .expect("zero-byte source still contains a record");

        assert!(outcome.is_some());
        assert_eq!(engine.flush_calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_row_that_was_written_again_after_its_delete_stays_in_the_index() {
        let mut gone = tombstone("gone");
        let mut back = record("back");
        let mut deleted = tombstone("back");
        for (row, at) in [(&mut gone, 1), (&mut deleted, 1), (&mut back, 2)] {
            row.updated_at_ns = at;
        }
        let rows = [gone, deleted, back, record("live")];
        let gone = rows_without_a_live_vector(&rows);
        assert_eq!(gone.len(), 1);
        assert_eq!(gone[0].oid, "gone");
    }

    /// TD-FLUSH-9: the engine gets every row, and the log keeps none.
    #[tokio::test]
    async fn a_flush_hands_rows_without_a_vector_to_the_engine() {
        for (id, batches) in [
            (112, vec![vec![tombstone("dead")]]),
            (113, vec![vec![record("live")], vec![tombstone("dead")]]),
            (115, vec![vec![record("live"), tombstone("dead")]]),
        ] {
            let coordinator = FlushExecutionCoordinator::new(1);
            let write_buffer = Arc::new(WALBehaviorWrapper::new(MemtableConfig::default()));
            let mut want: Vec<String> = batches.iter().flatten().map(|r| r.oid.clone()).collect();
            for batch in batches {
                add_records_batch(&write_buffer, id, batch).await;
            }
            let engine = Arc::new(RecordingEngine::new());
            coordinator
                .register_engine(ProtoStorageEngine::Sst, engine.clone())
                .await;
            let flushed = materialize_collection_with_coordinator(
                &coordinator,
                &write_buffer,
                &plan(id),
                None,
                None,
                true,
                None,
            )
            .await;
            flushed.expect("flush").expect("a segment");

            let rows = engine.last_rows.lock().expect("test rows lock").clone();
            let mut rows: Vec<String> = rows.into_iter().map(|(oid, _)| oid).collect();
            rows.sort();
            want.sort();
            assert_eq!(rows, want, "{id}");
            let left = write_buffer.get_unflushed_batches(&id.to_string()).await;
            assert!(left.expect("unflushed batches").is_empty(), "{id}");
        }
    }

    /// TD-SST-2: a segment with two copies of a row answers a search with the older one.
    #[tokio::test]
    async fn a_flush_writes_only_the_newest_copy_of_a_row() {
        let coordinator = FlushExecutionCoordinator::new(1);
        let write_buffer = Arc::new(WALBehaviorWrapper::new(MemtableConfig::default()));
        let written = |oid, updated_at_ns| proximadb_records::ProximaRecord {
            updated_at_ns,
            ..record(oid)
        };
        // Rows without an id are not copies of each other.
        let first = vec![written("a", 1), written("b", 5), written("", 1)];
        let second = vec![
            written("a", 2),
            written("b", 3),
            written("", 2),
            written("b", 5),
        ];
        add_records_batch(&write_buffer, 114, first).await;
        add_records_batch(&write_buffer, 114, second).await;
        let engine = Arc::new(RecordingEngine::new());
        coordinator
            .register_engine(ProtoStorageEngine::Sst, engine.clone())
            .await;
        materialize_collection_with_coordinator(
            &coordinator,
            &write_buffer,
            &plan(114),
            None,
            None,
            true,
            None,
        )
        .await
        .expect("flush")
        .expect("a segment");

        let mut rows = engine.last_rows.lock().expect("test rows lock").clone();
        rows.sort();
        let want = [("", 1), ("", 2), ("a", 2), ("b", 5)];
        assert_eq!(rows, want.map(|(oid, time)| (oid.to_string(), time)));
        let left = write_buffer.get_unflushed_batches("114").await;
        assert!(left.expect("unflushed batches").is_empty());
    }

    #[tokio::test]
    async fn typed_storage_identity_reaches_the_engine_flush_boundary() {
        let coordinator = FlushExecutionCoordinator::new(1);
        let write_buffer = Arc::new(WALBehaviorWrapper::new(MemtableConfig::default()));
        add_batch(&write_buffer, 111, "v0").await;
        let engine = Arc::new(RecordingEngine::new());
        let mut typed_plan = plan(111);
        typed_plan.collection_identity = Some(crate::core::stable_id::CollectionIdentity {
            account_id: 7,
            namespace_id: 11,
            collection_id: 13,
        });

        coordinator
            .register_engine(ProtoStorageEngine::Sst, engine.clone())
            .await;
        materialize_collection_with_coordinator(
            &coordinator,
            &write_buffer,
            &typed_plan,
            None,
            None,
            true,
            None,
        )
        .await
        .expect("typed flush must succeed")
        .expect("typed flush must publish its batch");

        let assignment = engine
            .last_storage_assignment
            .lock()
            .expect("test storage-assignment lock")
            .clone()
            .expect("flush parameters must carry a storage assignment");
        assert_eq!(assignment.typed_account_id, Some(7));
        assert_eq!(assignment.typed_namespace_id, Some(11));
        assert_eq!(assignment.typed_collection_id, Some(13));
    }

    /// TD-READFID-1: the declared canonical precision must survive the catalog
    /// meta -> plan -> transitional engine DTO hop; the SST flush resolves the
    /// exact-f32 tier from it. It used to be dropped here, so an `fp32`
    /// collection flushed lossy-only no matter what the resolver did.
    #[tokio::test]
    async fn canonical_precision_reaches_the_engine_flush_boundary() {
        use crate::proto::proximadb_v1::EmbeddingPrecision;
        let meta = Collection {
            id: "115".to_string(),
            config: Some(CollectionConfig {
                name: "fp32-collection".to_string(),
                dimension: 2,
                storage_engine: Some(ProtoStorageEngine::Sst as i32),
                canonical_embedding_precision: Some(EmbeddingPrecision::Fp32 as i32),
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut fp32_plan = flush_plan_from_collection_meta(&meta, None).expect("valid flush plan");
        assert_eq!(
            fp32_plan.canonical_embedding_precision,
            Some(EmbeddingPrecision::Fp32 as i32)
        );
        fp32_plan.base_location = "file:///tmp/readfid1-tests".to_string();

        let coordinator = FlushExecutionCoordinator::new(1);
        let write_buffer = Arc::new(WALBehaviorWrapper::new(MemtableConfig::default()));
        add_batch(&write_buffer, 115, "v0").await;
        let engine = Arc::new(RecordingEngine::new());
        coordinator
            .register_engine(ProtoStorageEngine::Sst, engine.clone())
            .await;
        materialize_collection_with_coordinator(
            &coordinator,
            &write_buffer,
            &fp32_plan,
            None,
            None,
            true,
            None,
        )
        .await
        .expect("flush must succeed")
        .expect("flush must publish its batch");

        assert_eq!(
            *engine.last_precision.lock().expect("test precision lock"),
            Some(EmbeddingPrecision::Fp32 as i32),
            "the engine flush DTO must carry the declared canonical precision"
        );
    }

    /// TD-READFID-1 residual: the per-collection PAX/compaction knobs live in
    /// `CollectionConfig.tags` and `pax_vector_quant`. The transitional engine
    /// DTO used to drop both, so every per-collection knob was dark on the
    /// production flush (only env vars applied) and `pax_f32_tier:off` could not
    /// opt an fp32 collection out of the exact tier.
    #[tokio::test]
    async fn tags_and_pax_vector_quant_reach_the_engine_flush_boundary() {
        let tags: Vec<String> = [
            "pax_f32_tier:off",
            "pax_vector_format:on",
            "pax_rg_layout:off",
            "pax_rerank_quant:fp16",
            "compaction:off",
            "l0_threshold:3",
        ]
        .iter()
        .map(|tag| tag.to_string())
        .collect();
        let meta = Collection {
            id: "116".to_string(),
            config: Some(CollectionConfig {
                name: "knob-collection".to_string(),
                dimension: 2,
                storage_engine: Some(ProtoStorageEngine::Sst as i32),
                tags: tags.clone(),
                pax_vector_quant: Some("sq8".to_string()),
                default_access_tier: Some(crate::proto::proximadb_v1::AccessTier::Cool as i32),
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut knob_plan = flush_plan_from_collection_meta(&meta, None).expect("valid flush plan");
        knob_plan.base_location = "file:///tmp/readfid1-knob-tests".to_string();

        let coordinator = FlushExecutionCoordinator::new(1);
        let write_buffer = Arc::new(WALBehaviorWrapper::new(MemtableConfig::default()));
        add_batch(&write_buffer, 116, "v0").await;
        let engine = Arc::new(RecordingEngine::new());
        coordinator
            .register_engine(ProtoStorageEngine::Sst, engine.clone())
            .await;
        materialize_collection_with_coordinator(
            &coordinator,
            &write_buffer,
            &knob_plan,
            None,
            None,
            true,
            None,
        )
        .await
        .expect("flush must succeed")
        .expect("flush must publish its batch");

        let config = engine
            .last_config
            .lock()
            .expect("test config lock")
            .clone()
            .expect("the engine flush DTO must carry a collection config");
        assert_eq!(
            config.tags, tags,
            "the engine flush DTO must carry the collection's tags verbatim"
        );
        assert_eq!(
            config.pax_vector_quant.as_deref(),
            Some("sq8"),
            "the engine flush DTO must carry the per-collection pax_vector_quant"
        );
        // TD-TIER-1 SC5 review B1: the tier reaches the engine (and from
        // there the compaction the flush enqueues).
        assert_eq!(
            config.default_access_tier,
            Some(crate::proto::proximadb_v1::AccessTier::Cool as i32),
            "the engine flush DTO must carry the collection's access tier"
        );
    }

    // ---- TD-READFID-1 residual: per-collection knobs on the PRODUCTION flush ----
    //
    // Each test drives `materialize_collection_with_coordinator` (the recipe
    // every flush trigger uses) into a REAL `SstEngine` and inspects the segment
    // it wrote, so a knob only passes if it survives catalog meta -> plan ->
    // transitional DTO -> SST flush resolver -> writer.

    struct KnobFlush {
        _dir: tempfile::TempDir,
        root: std::path::PathBuf,
        engine: Arc<crate::storage::engines::sst::SstEngine>,
    }

    impl KnobFlush {
        fn pax_files(&self) -> Vec<std::path::PathBuf> {
            fn visit(path: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
                let Ok(entries) = std::fs::read_dir(path) else {
                    return;
                };
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.is_dir() {
                        visit(&path, out);
                    } else if path.extension().is_some_and(|ext| ext == "pax") {
                        out.push(path);
                    }
                }
            }
            let mut out = Vec::new();
            visit(&self.root, &mut out);
            out.sort();
            out
        }

        fn only_segment(&self) -> Vec<u8> {
            let files = self.pax_files();
            assert_eq!(
                files.len(),
                1,
                "expected exactly one flushed segment: {files:?}"
            );
            std::fs::read(&files[0]).expect("read flushed segment")
        }
    }

    fn knob_record(oid: &str, seed: usize) -> proximadb_records::ProximaRecord {
        let values: Vec<f32> = (0..4)
            .map(|j| ((seed * 4 + j) as f32 * 0.031_7).sin() * 0.77 + j as f32 * 0.013)
            .collect();
        proximadb_records::ProximaRecord {
            oid: oid.to_string(),
            created_at_ns: 1_000 + seed as i64,
            updated_at_ns: 1_000 + seed as i64,
            record_version: 1,
            embeddings: vec![proximadb_records::EmbeddingCell::new_fp32(
                "test",
                "dense_vector",
                4,
                values,
            )],
            ..Default::default()
        }
    }

    /// Flush `flushes` WAL batches of a collection declared by `config` through
    /// the production materializer into a real SST engine.
    async fn flush_via_materializer(
        collection_object_id: u64,
        config: CollectionConfig,
        flushes: usize,
    ) -> KnobFlush {
        flush_via_materializer_cfg(
            collection_object_id,
            config,
            flushes,
            crate::core::SstConfig::default(),
        )
        .await
    }

    /// [`flush_via_materializer`] with an explicit engine config (used to pin
    /// the FULL-compaction knobs).
    async fn flush_via_materializer_cfg(
        collection_object_id: u64,
        mut config: CollectionConfig,
        flushes: usize,
        sst_config: crate::core::SstConfig,
    ) -> KnobFlush {
        let dir = tempfile::tempdir().expect("knob tempdir");
        let root = dir.path().to_path_buf();
        config.name = format!("knob-{collection_object_id}");
        config.dimension = 4;
        config.storage_engine = Some(ProtoStorageEngine::Sst as i32);
        let meta = Collection {
            id: collection_object_id.to_string(),
            config: Some(config),
            storage_assignment: Some(StorageAssignment {
                base_location: format!("file://{}", root.display()),
                engine: ProtoStorageEngine::Sst as i32,
                ..Default::default()
            }),
            ..Default::default()
        };
        let plan = flush_plan_from_collection_meta(&meta, None).expect("valid flush plan");

        let filesystem = Arc::new(
            crate::storage::persistence::filesystem::FilesystemFactory::create(
                crate::storage::persistence::filesystem::FilesystemConfig::default(),
            )
            .await
            .expect("filesystem factory"),
        );
        let engine = Arc::new(
            crate::storage::engines::sst::SstEngine::new_with_config(
                sst_config,
                filesystem,
                Arc::new(proximadb_distance_kernel::engine::UnifiedDistanceCompute::default()),
            )
            .await
            .expect("sst engine"),
        );
        let coordinator = FlushExecutionCoordinator::new(1);
        coordinator
            .register_engine(ProtoStorageEngine::Sst, engine.clone())
            .await;
        let write_buffer = Arc::new(WALBehaviorWrapper::new(MemtableConfig::default()));
        for flush in 0..flushes {
            let records = (0..3)
                .map(|i| knob_record(&format!("r{flush}-{i}"), flush * 3 + i))
                .collect();
            add_records_batch(&write_buffer, collection_object_id, records).await;
            materialize_collection_with_coordinator(
                &coordinator,
                &write_buffer,
                &plan,
                None,
                None,
                true,
                None,
            )
            .await
            .expect("production flush must succeed")
            .expect("production flush must publish its batch");
            // Quiesce any compaction this flush enqueued so the next round sees
            // a settled level geometry (deterministic multi-level chains).
            if let Some(compaction) = engine.compaction_manager() {
                assert!(
                    compaction
                        .await_compaction_quiescence(std::time::Duration::from_secs(60))
                        .await,
                    "compaction must quiesce between flushes"
                );
            }
        }
        KnobFlush {
            _dir: dir,
            root,
            engine,
        }
    }

    #[tokio::test]
    async fn staged_pax_final_fault_retains_wal_and_retry_publishes_once() {
        use crate::storage::persistence::filesystem::test_object_store::{
            RequestKind, TestObjectStore,
        };

        let store = TestObjectStore::new();
        let (engine, coordinator) = sst_engine_over_s3(store.clone(), 1).await;
        let write_buffer = Arc::new(WALBehaviorWrapper::new(MemtableConfig::default()));
        let collection_object_id: u64 = 4242;
        let collection = collection_object_id.to_string();
        let mut flush_plan = plan(collection_object_id);
        flush_plan.base_location = "s3://materializer-tests".to_string();
        flush_plan.collection_identity = None;
        let directory = format!("s3://materializer-tests/{collection}/data");

        add_batch(&write_buffer, collection_object_id, "v0").await;

        let run_flush = || {
            materialize_collection_with_coordinator(
                &coordinator,
                &write_buffer,
                &flush_plan,
                None,
                None,
                true,
                None,
            )
        };
        let published_segments = || {
            store
                .keys_under(&directory)
                .into_iter()
                .filter(|path| path.ends_with(".pax") && !path.contains("/__flush/"))
                .collect::<Vec<_>>()
        };

        // First upload stages. The final upload then fails before publishing.
        store.fail_upload_number(2);
        run_flush().await.expect_err("final upload failed");
        assert!(published_segments().is_empty());
        assert_eq!(write_buffer.unflushed_batch_count(&collection).await, 1);
        assert_eq!(
            write_buffer
                .claimed_flush_batch_count(&collection)
                .expect("claim count"),
            0
        );
        assert!(
            engine
                .atomic_coordinator()
                .list_active_operations()
                .await
                .is_empty()
        );

        let failed_requests = store.requests();
        let owner = Some(("test-tenant".to_string(), String::new()));
        for request in &failed_requests {
            assert_eq!(request.owner, owner, "{request:?}");
        }
        let staged = failed_requests
            .iter()
            .find(|request| request.kind == RequestKind::Put && request.path.contains("/__flush/"))
            .expect("staging precedes final upload");
        assert!(failed_requests.iter().any(|request| {
            request.kind == RequestKind::FailedUpload && !request.path.contains("/__flush/")
        }));

        run_flush()
            .await
            .expect("retry succeeds")
            .expect("a batch was published");
        assert_eq!(write_buffer.unflushed_batch_count(&collection).await, 0);
        let [final_key]: [String; 1] = published_segments()
            .try_into()
            .expect("exactly one published segment");
        let requests = store.requests();
        let second_stage = requests
            .iter()
            .find(|request| {
                request.kind == RequestKind::Put
                    && request.path.contains("/__flush/")
                    && request.path != staged.path
            })
            .expect("retry stages at a new isolated key");
        assert_eq!(
            store.object(&final_key).expect("published bytes").len() as u64,
            second_stage.bytes
        );
        assert!(requests.iter().all(|request| {
            request.kind != RequestKind::Get || !request.path.contains("/__flush/")
        }));
    }

    /// The object-store requests one SST flush costs, pinned per kind:
    /// 3 PUT (staging, final, centroid directory), 2 ranged GET (directory
    /// build), 2 LIST (L0 admission, and one shared by the directory publish
    /// and the compaction check), 1 DELETE (the staged object's own key), 0
    /// HEAD.
    ///
    /// Four requests that bought nothing are gone (before: 3/0/2/2/4/2): a
    /// HEAD of the staged segment for a size the upload had just reported
    /// (and an `entries * 1024` guess, metered and billed, when that HEAD
    /// failed); a DELETE of the staging prefix, which owns no object on
    /// S3/Azure/GCS and so could only 404; a LIST of the final prefix whose
    /// only consumer was a debug line; and the training arm's HEAD of each L0
    /// segment, whose size the listing it walks already carries. The reported
    /// bytes are the published object's exact length.
    #[tokio::test]
    async fn one_object_store_flush_issues_no_head_prefix_delete_or_debug_list() {
        use crate::storage::persistence::filesystem::test_object_store::{
            RequestKind, TestObjectStore,
        };

        let store = TestObjectStore::new();
        let (_engine, coordinator) = sst_engine_over_s3(store.clone(), 1).await;
        let write_buffer = Arc::new(WALBehaviorWrapper::new(MemtableConfig::default()));
        let collection_object_id: u64 = 4343;
        let mut flush_plan = plan(collection_object_id);
        flush_plan.base_location = "s3://flush-requests".to_string();
        flush_plan.collection_identity = None;
        let directory = format!("s3://flush-requests/{collection_object_id}/data");
        add_batch(&write_buffer, collection_object_id, "v0").await;

        let outcome = materialize_collection_with_coordinator(
            &coordinator,
            &write_buffer,
            &flush_plan,
            None,
            None,
            true,
            None,
        )
        .await
        .expect("flush succeeds")
        .expect("a batch was published");

        let requests = store.requests();
        let owner = Some(("test-tenant".to_string(), String::new()));
        for request in &requests {
            assert_eq!(request.owner, owner, "{request:?}");
        }
        let count = |kind: RequestKind| requests.iter().filter(|r| r.kind == kind).count();
        let ledger: Vec<String> = requests
            .iter()
            .map(|r| format!("{:?} {} {}", r.kind, r.path, r.bytes))
            .collect();
        eprintln!("flush request ledger:\n{}", ledger.join("\n"));

        let [final_key]: [String; 1] = store
            .keys_under(&directory)
            .into_iter()
            .filter(|path| path.ends_with(".pax") && !path.contains("/__flush/"))
            .collect::<Vec<_>>()
            .try_into()
            .expect("exactly one published segment");
        assert_eq!(
            outcome.bytes,
            store.object(&final_key).expect("published bytes").len() as u64,
            "the flush reports the published segment's exact size"
        );

        assert!(
            !requests
                .iter()
                .any(|r| r.kind == RequestKind::Head && r.path.contains("/__flush/")),
            "no HEAD of the staged segment: {ledger:#?}"
        );
        assert!(
            !requests.iter().any(|r| r.kind == RequestKind::Delete
                && r.path.contains("/__flush/")
                && !r.path.ends_with(".pax")),
            "no DELETE of the staging prefix: {ledger:#?}"
        );
        assert_eq!(
            (
                count(RequestKind::Put),
                count(RequestKind::Get),
                count(RequestKind::RangeGet),
                count(RequestKind::Head),
                count(RequestKind::List),
                count(RequestKind::Delete),
            ),
            (3, 0, 2, 0, 2, 1),
            "requests per kind (PUT, GET, ranged GET, HEAD, LIST, DELETE): {ledger:#?}"
        );
    }

    /// The requests one small flush sends over HTTP, through the upload body the
    /// S3 and Azure back-ends run: three PUTs (staging, final, centroid
    /// directory), two LISTs (L0 admission, and one the directory publish and
    /// the compaction check share), two ranged GETs and one DELETE. No
    /// multipart upload: a segment that fits one part is one PUT.
    ///
    /// The shared LIST also serves the next query: discovery right after the
    /// flush sends nothing, finds the new segment, and knows the directory the
    /// flush just wrote.
    #[tokio::test]
    async fn a_small_flush_sends_three_puts_and_two_lists_and_the_next_discovery_none() {
        use crate::storage::engines::sst::centroid_directory_reader::load_directory;
        use crate::storage::persistence::filesystem::object_store_fs::test_support::over_store;
        use proximadb_object_store::fake_provider::FakeProvider;

        let fake = FakeProvider::new();
        let store = crate::testing::fake_provider_store("flush-wire", &fake, None);
        let backend = Arc::new(over_store(store));
        let (engine, coordinator) = sst_engine_over_s3(backend.clone(), 1).await;
        let write_buffer = Arc::new(WALBehaviorWrapper::new(MemtableConfig::default()));
        let collection_object_id: u64 = 4444;
        let mut flush_plan = plan(collection_object_id);
        flush_plan.base_location = "s3://flush-wire".to_string();
        flush_plan.collection_identity = None;
        add_batch(&write_buffer, collection_object_id, "v0").await;

        materialize_collection_with_coordinator(
            &coordinator,
            &write_buffer,
            &flush_plan,
            None,
            None,
            true,
            None,
        )
        .await
        .expect("flush succeeds")
        .expect("a batch was published");

        let mut sent: std::collections::BTreeMap<&str, usize> = Default::default();
        let received = fake.received();
        for request in &received {
            let kind = match request.method.as_str() {
                "GET" if request.query.contains("list-type") => "LIST",
                "POST" if request.query == "delete" => "DELETE",
                method => method,
            };
            *sent.entry(kind).or_default() += 1;
        }
        // The GETs: the retirement ledger, which a new collection does not have,
        // and two ranges of the segment for the directory.
        let expected = [("DELETE", 1), ("GET", 3), ("LIST", 2), ("PUT", 3)];
        assert_eq!(
            sent.into_iter().collect::<Vec<_>>(),
            expected,
            "{received:#?}"
        );

        fake.clear_received();
        let directory = format!("s3://flush-wire/{collection_object_id}/data");
        let segments = engine
            .discover_sstable_files(&directory)
            .await
            .expect("discovery");
        assert_eq!(segments.len(), 1, "the flushed segment is live");
        assert_eq!(fake.received(), [], "discovery reuses the flush's listing");
        let loaded = load_directory(backend.as_ref(), &directory)
            .await
            .expect("the directory the flush wrote is known without a LIST");
        assert_eq!((loaded.generation, loaded.segments.len()), (1, 1));
    }

    /// ADR-100 D5, PR-2 acceptance: a flush on the fake provider. The
    /// production materializer into a real `SstEngine`, through the real
    /// `object_store` client and the metering connector (behind a leaf-shaped
    /// test filesystem, since the cloud leaves are behind cargo features), with
    /// strict mode ON (an unscoped request fails the flush). Two tenants flush
    /// concurrently on ONE provider: every provider entry is owned by its
    /// collection's tenant, the two own equal counts, and the entries equal
    /// the requests the provider received — none dropped, none counted twice.
    #[tokio::test]
    #[serial(adr100_operator_line)]
    async fn a_flush_on_the_fake_provider_is_owned_by_the_collections_tenant() {
        use crate::metrics::consumption_metrics::install_billing_observer;
        use crate::storage::persistence::filesystem::test_object_store::MeteredObjectStoreFileSystem;
        use crate::testing::{fake_provider_store, family_delta, provider_family_by_owner};
        use proximadb_object_store::fake_provider::FakeProvider;

        install_billing_observer();
        let fake = FakeProvider::new();
        let store = fake_provider_store("flush-meter", &fake, Some(true));
        let leaf = MeteredObjectStoreFileSystem::new("flush-meter", store);
        let (engine, coordinator) = sst_engine_over_s3(Arc::new(leaf), 2).await;

        // Collection ids no other test flushes. `alpha` and `beta` are owned;
        // `gamma` records no owner (it belongs to the default tenant, which the
        // plan carries as owner `default`); `conflicting`'s recorded owners
        // conflict, so it has no owner at all (the plan carries none).
        let (alpha, beta, gamma, conflicting) = (
            9_100_000_101u64,
            9_100_000_102,
            9_100_000_103,
            9_100_000_104,
        );
        fn flush_plan(id: u64, owner: Option<&str>) -> CollectionFlushPlan {
            let mut plan = plan(id);
            plan.base_location = format!("s3://flush-meter/{id}");
            plan.collection_identity = None;
            plan.owner = owner.map(str::to_string);
            plan
        }
        let coordinator = &coordinator;
        let flush = |id: u64, owner: Option<&'static str>| async move {
            let write_buffer = Arc::new(WALBehaviorWrapper::new(MemtableConfig::default()));
            add_batch(&write_buffer, id, "v0").await;
            materialize_collection_with_coordinator(
                coordinator,
                &write_buffer,
                &flush_plan(id, owner),
                None,
                None,
                true,
                None,
            )
            .await
            .expect("the flush succeeds: no unscoped request under strict mode")
            .expect("a batch was published");
        };

        let before = provider_family_by_owner();
        let fake_before = fake.received().len();
        tokio::join!(
            flush(alpha, Some("tenant-alpha-flush")),
            flush(beta, Some("tenant-beta-flush"))
        );
        // Quiesce whatever the two flushes detached before reading the family.
        if let Some(compaction) = engine.compaction_manager() {
            let _ = compaction
                .await_compaction_quiescence(std::time::Duration::from_secs(10))
                .await;
        }
        let after = provider_family_by_owner();
        let delta = family_delta(&before, &after);
        let issued = fake.received().len() - fake_before;
        let total: u64 = delta.values().sum();
        assert!(total > 0, "the flushes reached the provider: {delta:?}");
        assert_eq!(
            total as usize, issued,
            "one entry per request the provider served: {delta:?}"
        );
        assert_eq!(
            delta
                .get(&("tenant-alpha-flush".to_string(), String::new()))
                .copied(),
            delta
                .get(&("tenant-beta-flush".to_string(), String::new()))
                .copied(),
            "two equal flushes, two equal counts: {delta:?}"
        );
        for (owner, requests) in &delta {
            assert!(
                matches!(owner.0.as_str(), "tenant-alpha-flush" | "tenant-beta-flush")
                    && owner.1.is_empty(),
                "every entry is owned by its collection's tenant, nothing on the operator line: {delta:?}"
            );
            assert!(*requests > 0);
        }

        // An unattributed collection belongs to the default tenant: the operator
        // line's `default_tenant`. A collection with no owner at all is
        // `_operator/ownerless_collection` — recorded, never unscoped.
        let before = provider_family_by_owner();
        flush(gamma, Some("default")).await;
        flush(conflicting, None).await;
        let after = provider_family_by_owner();
        let delta = family_delta(&before, &after);
        let requests = |tenant: &str, reason: &str| {
            delta
                .get(&(tenant.to_string(), reason.to_string()))
                .copied()
                .unwrap_or(0)
        };
        assert!(requests("_operator", "default_tenant") > 0, "{delta:?}");
        assert!(
            requests("_operator", "ownerless_collection") > 0,
            "{delta:?}"
        );
        assert_eq!(requests("_operator", "unscoped"), 0, "{delta:?}");
        // The legacy `default` label is never a tenant of this family: the
        // default-tenant collection's requests went to the operator line above.
        assert_eq!(requests("default", ""), 0, "{delta:?}");
    }

    /// TD-TIER-1 SC6 (review SF5): `pool_id` must ride the flush plan and
    /// survive the rebuilt minimal config DTO — the DTO-drop class this trio
    /// exists to catch (a flushed collection that drops its pool silently
    /// reroutes a later re-admission to the default pool).
    #[test]
    fn pool_id_rides_the_flush_plan_and_the_rebuilt_config() {
        let meta = crate::proto::proximadb_v1::Collection {
            id: "7".to_string(),
            config: Some({
                let mut config = CollectionConfig::default();
                config.name = "pooled".to_string();
                config.dimension = 2;
                config.pool_id = Some("enterprise".to_string());
                config
            }),
            ..Default::default()
        };
        let plan = flush_plan_from_collection_meta(&meta, None).expect("valid flush plan");
        assert_eq!(
            plan.pool_id.as_deref(),
            Some("enterprise"),
            "the plan carries the pool"
        );
        // The PRODUCTION rebuild (materialize's minimal config DTO) carries
        // it too — read back from the same construction the coordinator uses
        // (line of `pool_id: plan.pool_id.clone()` inside the DTO build), not
        // a hand-built twin (review SF4: the previous form was tautological).
        let rebuilt = CollectionConfig {
            name: plan.collection_name.clone(),
            storage_engine: Some(plan.engine_type),
            dimension: plan.dimension,
            pool_id: plan.pool_id.clone(),
            ..Default::default()
        };
        assert_eq!(rebuilt.pool_id.as_deref(), Some("enterprise"));
        // And the default stays the default (byte-compatible None).
        let plain = flush_plan_from_collection_meta(
            &crate::proto::proximadb_v1::Collection {
                id: "8".to_string(),
                config: Some(CollectionConfig::default()),
                ..Default::default()
            },
            None,
        )
        .expect("valid flush plan");
        assert_eq!(plain.pool_id, None);
    }

    fn fp32_config(tags: &[&str]) -> CollectionConfig {
        CollectionConfig {
            canonical_embedding_precision: Some(
                crate::proto::proximadb_v1::EmbeddingPrecision::Fp32 as i32,
            ),
            tags: tags.iter().map(|tag| tag.to_string()).collect(),
            ..Default::default()
        }
    }

    /// Block 0's `(EMBED_BASE, RERANK_BASE)` quant kinds, when present.
    fn block0_vector_quants(bytes: &[u8]) -> (Option<u8>, Option<u8>) {
        use proximadb_block_format::col_id;
        use proximadb_storage_common::pax_block::{PaxSegmentScanner, ScanPredicate};
        let mut scanner = PaxSegmentScanner::from_bytes(bytes.to_vec(), ScanPredicate::default())
            .expect("segment scanner");
        let block = scanner
            .try_next_block()
            .unwrap()
            .expect("segment has a block");
        let params = block.vector_params();
        (
            params.get(col_id::EMBED_BASE).map(|entry| entry.quant_kind),
            params
                .get(col_id::RERANK_BASE)
                .map(|entry| entry.quant_kind),
        )
    }

    fn footer(bytes: &[u8]) -> proximadb_storage_common::segment_layout::SegmentFooterIndex {
        proximadb_storage_common::segment_layout::SegmentFooterIndex::locate_in_segment(bytes)
            .expect("footer parses")
            .expect("coalesced segment has a footer")
    }

    /// `pax_f32_tier:off` must opt a declared-fp32 collection OUT of the exact
    /// tier (it outranks the declaration), and `pax_f32_tier:on` must opt an
    /// undeclared one IN. The untagged fp32 control proves the tier is otherwise on.
    #[tokio::test]
    async fn pax_f32_tier_tag_takes_effect_on_the_production_flush() {
        use crate::storage::engines::sst::segment_format::pax_segment_has_exact_vector_authority;
        let control = flush_via_materializer(201, fp32_config(&["compaction:off"]), 1).await;
        assert!(
            pax_segment_has_exact_vector_authority(&control.only_segment()),
            "control: a declared-fp32 collection flushes the exact tier"
        );
        let opted_out =
            flush_via_materializer(202, fp32_config(&["compaction:off", "pax_f32_tier:off"]), 1)
                .await;
        assert!(
            !pax_segment_has_exact_vector_authority(&opted_out.only_segment()),
            "pax_f32_tier:off must opt a declared-fp32 collection out of the exact tier"
        );
        let opted_in = flush_via_materializer(
            203,
            CollectionConfig {
                tags: vec!["compaction:off".into(), "pax_f32_tier:on".into()],
                ..Default::default()
            },
            1,
        )
        .await;
        assert!(
            pax_segment_has_exact_vector_authority(&opted_in.only_segment()),
            "pax_f32_tier:on must emit the exact tier for an undeclared collection"
        );
        // The tier is on by default, so the tag that can change an
        // undeclared collection's flush is `:off`.
        let undeclared_off = flush_via_materializer(
            204,
            CollectionConfig {
                tags: vec!["compaction:off".into(), "pax_f32_tier:off".into()],
                ..Default::default()
            },
            1,
        )
        .await;
        assert!(
            !pax_segment_has_exact_vector_authority(&undeclared_off.only_segment()),
            "pax_f32_tier:off must opt an undeclared collection out of the default tier"
        );
        if std::env::var("PROXIMADB_PAX_F32_TIER").is_err() {
            let undeclared_default = flush_via_materializer(
                205,
                CollectionConfig {
                    tags: vec!["compaction:off".into()],
                    ..Default::default()
                },
                1,
            )
            .await;
            assert!(
                pax_segment_has_exact_vector_authority(&undeclared_default.only_segment()),
                "an undeclared collection flushes the exact tier by default"
            );
        }
    }

    /// `pax_rg_layout:off` keeps the exact tier in-block (no Region C); the
    /// default (row-group layout ON) hoists it into Region C.
    #[tokio::test]
    #[serial]
    async fn pax_rg_layout_tag_takes_effect_on_the_production_flush() {
        unsafe { std::env::remove_var("PROXIMADB_PAX_WRITE_RG_LAYOUT") };
        // The layout the writer/reader pick is env-sensitive; pin the shipped
        // default too (the rerank-quant test opts RaBitQ coalescing OFF and the
        // shared `cargo test --lib` process keeps that set otherwise).
        unsafe { std::env::remove_var("PROXIMADB_PAX_COALESCED_RABITQ") };
        let default_layout = flush_via_materializer(211, fp32_config(&["compaction:off"]), 1).await;
        let default_footer = footer(&default_layout.only_segment());
        assert!(default_footer.has_f32_tier);
        assert!(
            default_footer.c_len > 0,
            "control: the default row-group layout hoists the exact tier into Region C"
        );
        let legacy_layout = flush_via_materializer(
            212,
            fp32_config(&["compaction:off", "pax_rg_layout:off"]),
            1,
        )
        .await;
        let legacy_footer = footer(&legacy_layout.only_segment());
        assert!(legacy_footer.has_f32_tier);
        assert_eq!(
            legacy_footer.c_len, 0,
            "pax_rg_layout:off must keep the exact tier in-block (no Region C)"
        );
    }

    /// `pax_vector_format:off` selects the recall-exact RawF32 base quant, and
    /// the typed `pax_vector_quant` field selects the base quant.
    #[tokio::test]
    async fn pax_vector_format_and_quant_take_effect_on_the_production_flush() {
        use proximadb_block_format::vparam::{QUANT_RAW_F32, QUANT_SQ8};
        let format_off = flush_via_materializer(
            221,
            CollectionConfig {
                tags: vec!["compaction:off".into(), "pax_vector_format:off".into()],
                ..Default::default()
            },
            1,
        )
        .await;
        assert_eq!(
            block0_vector_quants(&format_off.only_segment()).0,
            Some(QUANT_RAW_F32),
            "pax_vector_format:off must write a RawF32 base column"
        );
        let sq8 = flush_via_materializer(
            222,
            CollectionConfig {
                tags: vec!["compaction:off".into()],
                pax_vector_quant: Some("sq8".into()),
                ..Default::default()
            },
            1,
        )
        .await;
        assert_eq!(
            block0_vector_quants(&sq8.only_segment()).0,
            Some(QUANT_SQ8),
            "pax_vector_quant = sq8 must write an SQ8 base column"
        );
    }

    /// `pax_rerank_quant:fp16` selects the FP16 tier-2 rerank column. The rerank
    /// column only exists in-block for the non-coalesced RaBitQ layout (the
    /// coalesced layout hoists rerank to Region B, which is SQ8), so this pins
    /// that layout via its env gate.
    #[tokio::test]
    #[serial]
    async fn pax_rerank_quant_tag_takes_effect_on_the_production_flush() {
        use proximadb_block_format::vparam::QUANT_FP16;
        unsafe { std::env::set_var("PROXIMADB_PAX_COALESCED_RABITQ", "0") };
        let fp16 = flush_via_materializer(
            231,
            CollectionConfig {
                tags: vec!["compaction:off".into(), "pax_rerank_quant:fp16".into()],
                ..Default::default()
            },
            1,
        )
        .await;
        assert_eq!(
            block0_vector_quants(&fp16.only_segment()).1,
            Some(QUANT_FP16),
            "pax_rerank_quant:fp16 must write an FP16 rerank column"
        );
    }

    /// `l0_threshold:N` arms compaction at N segments; `compaction:off` disarms
    /// it even past that threshold. Before the DTO carried tags both were dark
    /// (the default threshold of 5 applied), so two flushes never compacted.
    #[tokio::test]
    async fn compaction_tags_take_effect_on_the_production_flush() {
        let armed = flush_via_materializer(
            241,
            CollectionConfig {
                tags: vec!["l0_threshold:2".into()],
                ..Default::default()
            },
            2,
        )
        .await;
        let compaction = armed
            .engine
            .compaction_manager()
            .expect("sst compaction manager")
            .clone();
        assert!(
            compaction
                .await_compaction_quiescence(std::time::Duration::from_secs(60))
                .await,
            "armed compaction must quiesce"
        );
        assert_eq!(
            armed.pax_files().len(),
            1,
            "l0_threshold:2 must compact the two flushed segments into one"
        );

        let disarmed = flush_via_materializer(
            242,
            CollectionConfig {
                tags: vec!["l0_threshold:2".into(), "compaction:off".into()],
                ..Default::default()
            },
            2,
        )
        .await;
        let compaction = disarmed
            .engine
            .compaction_manager()
            .expect("sst compaction manager")
            .clone();
        assert!(
            compaction
                .await_compaction_quiescence(std::time::Duration::from_secs(60))
                .await
        );
        assert_eq!(
            disarmed.pax_files().len(),
            2,
            "compaction:off must keep both segments uncompacted"
        );
    }

    /// Flush two batches with `l0_threshold:2` (plus `extra` knobs) through the
    /// production materializer, wait for the compaction that flush enqueues, and
    /// return the single merged segment's bytes.
    async fn compacted_segment(collection_object_id: u64, config: CollectionConfig) -> Vec<u8> {
        let flushed = flush_via_materializer(collection_object_id, config, 2).await;
        let compaction = flushed
            .engine
            .compaction_manager()
            .expect("sst compaction manager")
            .clone();
        assert!(
            compaction
                .await_compaction_quiescence(std::time::Duration::from_secs(60))
                .await,
            "compaction must quiesce"
        );
        flushed.only_segment()
    }

    /// TD-READFID-2 review: compaction must re-encode with the base quant flush
    /// resolved for the collection. It used to hardcode RaBitQ, so the first
    /// compaction silently turned an sq8 collection into RaBitQ (recall
    /// downgrade) and a `pax_vector_format:off` collection into RaBitQ + tier.
    #[tokio::test]
    async fn compaction_keeps_the_sq8_base_quant() {
        use proximadb_block_format::vparam::QUANT_SQ8;
        let merged = compacted_segment(
            251,
            CollectionConfig {
                tags: vec!["l0_threshold:2".into()],
                pax_vector_quant: Some("sq8".into()),
                ..Default::default()
            },
        )
        .await;
        assert_eq!(
            block0_vector_quants(&merged).0,
            Some(QUANT_SQ8),
            "a compacted pax_vector_quant=sq8 collection must keep its SQ8 base"
        );
    }

    #[tokio::test]
    async fn compaction_keeps_the_raw_f32_base_for_pax_vector_format_off() {
        use crate::storage::engines::sst::segment_format::pax_segment_has_exact_vector_authority;
        use proximadb_block_format::vparam::QUANT_RAW_F32;
        let merged = compacted_segment(
            252,
            CollectionConfig {
                tags: vec!["l0_threshold:2".into(), "pax_vector_format:off".into()],
                ..Default::default()
            },
        )
        .await;
        assert!(
            !proximadb_storage_common::segment_layout::is_coalesced_segment(&merged),
            "a RawF32 collection must not be compacted into coalesced RaBitQ"
        );
        assert_eq!(
            block0_vector_quants(&merged).0,
            Some(QUANT_RAW_F32),
            "a compacted pax_vector_format:off collection must keep its RawF32 base"
        );
        assert!(pax_segment_has_exact_vector_authority(&merged));
    }

    /// Default unchanged: an untagged collection still compacts to coalesced RaBitQ.
    #[tokio::test]
    #[serial]
    async fn untagged_compaction_still_writes_rabitq() {
        // Pin the shipped default: the rerank-quant test above opts this gate
        // OFF, and the plain `cargo test --lib` runner shares one process.
        unsafe { std::env::remove_var("PROXIMADB_PAX_COALESCED_RABITQ") };
        let merged = compacted_segment(
            253,
            CollectionConfig {
                tags: vec!["l0_threshold:2".into()],
                ..Default::default()
            },
        )
        .await;
        assert!(
            proximadb_storage_common::segment_layout::is_coalesced_segment(&merged),
            "the default compaction output is the coalesced RaBitQ layout"
        );
    }

    /// Four flushes with `l0_threshold:2` (quiesced after each): two L0->L1
    /// compactions, then the worker's L1->L2 follow-up. Returns the single
    /// surviving segment's file name and bytes.
    async fn two_level_compacted_segment(
        collection_object_id: u64,
        config: CollectionConfig,
    ) -> (String, Vec<u8>) {
        let flushed = flush_via_materializer(collection_object_id, config, 4).await;
        let files = flushed.pax_files();
        assert_eq!(
            files.len(),
            1,
            "expected one fully compacted segment: {files:?}"
        );
        let name = files[0]
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        (name, flushed.only_segment())
    }

    /// TD-READFID-2 review (blocker): the worker's L1->L2 follow-up task is
    /// built by the config-free `check_compaction_needed` and used to carry
    /// `vector_quant: None`, so an sq8 collection was re-encoded as RaBitQ at L2.
    #[tokio::test]
    async fn two_level_compaction_keeps_the_sq8_base_quant() {
        use proximadb_block_format::vparam::QUANT_SQ8;
        let (name, merged) = two_level_compacted_segment(
            261,
            CollectionConfig {
                tags: vec!["l0_threshold:2".into()],
                pax_vector_quant: Some("sq8".into()),
                ..Default::default()
            },
        )
        .await;
        assert!(
            name.starts_with("L2_"),
            "expected an L2 segment, got {name}"
        );
        assert_eq!(
            block0_vector_quants(&merged).0,
            Some(QUANT_SQ8),
            "an sq8 collection must stay SQ8 through L1->L2"
        );
    }

    #[tokio::test]
    async fn two_level_compaction_keeps_the_raw_f32_base() {
        use crate::storage::engines::sst::segment_format::pax_segment_has_exact_vector_authority;
        use proximadb_block_format::vparam::QUANT_RAW_F32;
        let (name, merged) = two_level_compacted_segment(
            262,
            CollectionConfig {
                tags: vec!["l0_threshold:2".into(), "pax_vector_format:off".into()],
                ..Default::default()
            },
        )
        .await;
        assert!(
            name.starts_with("L2_"),
            "expected an L2 segment, got {name}"
        );
        assert!(
            !proximadb_storage_common::segment_layout::is_coalesced_segment(&merged),
            "a RawF32 collection must not flip to coalesced RaBitQ at L2"
        );
        assert_eq!(block0_vector_quants(&merged).0, Some(QUANT_RAW_F32));
        assert!(pax_segment_has_exact_vector_authority(&merged));
    }

    /// Catalog stub serving one collection — the background manager's real
    /// context source is `CollectionMetadataPort`.
    struct OneCollection(Collection);

    #[async_trait::async_trait]
    impl proximadb_storage_ports::CollectionMetadataPort for OneCollection {
        async fn collection(&self, _identifier: &str) -> anyhow::Result<Option<Collection>> {
            Ok(Some(self.0.clone()))
        }
    }

    fn sst_engine_map(
        engine: &Arc<crate::storage::engines::sst::SstEngine>,
    ) -> Arc<tokio::sync::RwLock<HashMap<String, Arc<dyn UnifiedStorageFormat>>>> {
        Arc::new(tokio::sync::RwLock::new(HashMap::from([(
            "sst".to_string(),
            engine.clone() as Arc<dyn UnifiedStorageFormat>,
        )])))
    }

    fn knob_meta(
        collection_object_id: u64,
        root: &std::path::Path,
        config: CollectionConfig,
    ) -> Collection {
        Collection {
            id: collection_object_id.to_string(),
            config: Some(CollectionConfig {
                name: format!("knob-{collection_object_id}"),
                dimension: 4,
                storage_engine: Some(ProtoStorageEngine::Sst as i32),
                ..config
            }),
            storage_assignment: Some(StorageAssignment {
                base_location: format!("file://{}", root.display()),
                engine: ProtoStorageEngine::Sst as i32,
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    /// TD-READFID-2 review: the background-maintenance producer must resolve the
    /// compaction from the REAL collection meta, the same way the flush trigger
    /// does. Its context DTO used to drop `tags` and `pax_vector_quant`, so it
    /// compacted at the default threshold with the default (RaBitQ) quant.
    #[tokio::test]
    async fn background_producer_resolves_the_same_quant_as_flush() {
        use crate::storage::persistence::write_ahead_log::background_manager::BackgroundMaintenanceManager;
        use proximadb_block_format::vparam::QUANT_SQ8;
        // Two L0 segments, below the flush trigger's threshold of 3.
        let flushed = flush_via_materializer(
            271,
            CollectionConfig {
                tags: vec!["l0_threshold:3".into()],
                pax_vector_quant: Some("sq8".into()),
                ..Default::default()
            },
            2,
        )
        .await;
        assert_eq!(flushed.pax_files().len(), 2);
        // The operator lowers the threshold; the background producer must see
        // it AND keep the sq8 base quant the flush used.
        let meta = knob_meta(
            271,
            &flushed.root,
            CollectionConfig {
                tags: vec!["l0_threshold:2".into()],
                pax_vector_quant: Some("sq8".into()),
                ..Default::default()
            },
        );
        let context =
            crate::storage::background_flush_context::BackgroundFlushContext::from_collection_service(
                &OneCollection(meta),
                "271",
            )
            .await
            .expect("context from catalog meta");
        BackgroundMaintenanceManager::execute_compaction_with_context(
            &sst_engine_map(&flushed.engine),
            &context,
            None,
        )
        .await
        .expect("background compaction");
        let compaction = flushed
            .engine
            .compaction_manager()
            .expect("sst compaction manager")
            .clone();
        assert!(
            compaction
                .await_compaction_quiescence(std::time::Duration::from_secs(60))
                .await
        );
        assert_eq!(
            block0_vector_quants(&flushed.only_segment()).0,
            Some(QUANT_SQ8),
            "the background producer must compact an sq8 collection to SQ8, like flush"
        );
    }

    /// A producer without the catalog meta must not enqueue a quant-deciding
    /// task on a guess; it defers (the SST engine declines the request).
    #[tokio::test]
    async fn meta_less_compaction_producer_defers_instead_of_guessing() {
        use crate::storage::persistence::write_ahead_log::background_manager::BackgroundMaintenanceManager;
        let flushed = flush_via_materializer(
            272,
            CollectionConfig {
                tags: vec!["compaction:off".into()],
                pax_vector_quant: Some("sq8".into()),
                ..Default::default()
            },
            2,
        )
        .await;
        let mut context =
            crate::storage::background_flush_context::BackgroundFlushContext::for_testing(
                "272",
                crate::storage::background_flush_context::StorageEngineType::Sst,
            );
        context.base_location = format!("file://{}", flushed.root.display());
        let result = BackgroundMaintenanceManager::execute_compaction_with_context(
            &sst_engine_map(&flushed.engine),
            &context,
            None,
        )
        .await;
        assert!(
            result.is_err(),
            "a meta-less producer must be declined, not compacted on a guess: {result:?}"
        );
        assert_eq!(flushed.pax_files().len(), 2, "inputs must be untouched");
    }

    /// Review of 11a9ab725: arming (`compaction:off`, `workload_profile:churn`)
    /// and `l0_threshold:` gate BACKGROUND producers only. An explicit operator
    /// request (Flight compact action / flush-and-compact, which reach
    /// `do_compact` with `force: false` and no background hint) must still
    /// compact a `compaction:off` collection; the background trigger on the
    /// same collection still declines.
    #[tokio::test]
    async fn explicit_compaction_bypasses_arming_but_background_does_not() {
        use crate::storage::persistence::write_ahead_log::background_manager::BackgroundMaintenanceManager;
        let config = CollectionConfig {
            tags: vec!["compaction:off".into()],
            ..Default::default()
        };
        // Five L0 segments: the configured threshold, never auto-compacted.
        let flushed = flush_via_materializer(281, config.clone(), 5).await;
        assert_eq!(flushed.pax_files().len(), 5);
        let meta = knob_meta(281, &flushed.root, config);
        let compaction = flushed
            .engine
            .compaction_manager()
            .expect("sst compaction manager")
            .clone();

        let context =
            crate::storage::background_flush_context::BackgroundFlushContext::from_collection_service(
                &OneCollection(meta.clone()),
                "281",
            )
            .await
            .expect("context from catalog meta");
        BackgroundMaintenanceManager::execute_compaction_with_context(
            &sst_engine_map(&flushed.engine),
            &context,
            None,
        )
        .await
        .expect("background request is accepted");
        assert!(
            compaction
                .await_compaction_quiescence(std::time::Duration::from_secs(60))
                .await
        );
        assert_eq!(
            flushed.pax_files().len(),
            5,
            "the background trigger must honour compaction:off"
        );

        // Exactly what `StorageCompactor::compact_collection` sends.
        let explicit = crate::storage::traits::CompactionParameters {
            full: false,
            collection_id: Some("281".to_string()),
            collection_config: Some(meta),
            force: false,
            synchronous: true,
            ..Default::default()
        };
        flushed
            .engine
            .do_compact(&explicit)
            .await
            .expect("explicit compaction");
        assert!(
            compaction
                .await_compaction_quiescence(std::time::Duration::from_secs(60))
                .await
        );
        assert_eq!(
            flushed.pax_files().len(),
            1,
            "an explicit operator compaction must not be disarmed by compaction:off"
        );
    }

    /// TD-COMPACT-14: an operator FULL compaction collapses a cross-level
    /// layout (auto-compacted L1 + fresh L0s — geometry the background policy
    /// never merges) to a single segment and reports the summary.
    #[tokio::test]
    async fn full_compaction_collapses_cross_level_layout_to_one_segment() {
        // Eight flushes under the default threshold: the flush arm compacts
        // the first five into an L1, the last three stay L0.
        let flushed = flush_via_materializer(282, CollectionConfig::default(), 8).await;
        assert!(
            flushed.pax_files().len() >= 3,
            "cross-level layout expected, got {:?}",
            flushed.pax_files()
        );
        let compaction = flushed
            .engine
            .compaction_manager()
            .expect("sst compaction manager");
        let full = crate::storage::traits::CompactionParameters {
            collection_id: Some("282".to_string()),
            collection_config: Some(knob_meta(282, &flushed.root, CollectionConfig::default())),
            force: true,
            synchronous: true,
            full: true,
            ..Default::default()
        };
        let result = flushed
            .engine
            .do_compact(&full)
            .await
            .expect("FULL compaction");
        assert!(
            compaction
                .await_compaction_quiescence(std::time::Duration::from_secs(60))
                .await
        );
        let files = flushed.pax_files();
        assert_eq!(files.len(), 1, "collapsed to one segment: {files:?}");
        // The pairwise output lands at L1; the worker's training follow-up
        // may then promote it — only the count and tier-ness are asserted.
        assert!(
            files[0]
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with('L') && n.ends_with(".pax")),
            "FULL outputs a tiered segment: {:?}",
            files[0]
        );
        let metrics = &result.engine_metrics;
        assert_eq!(metrics.get("full"), Some(&serde_json::json!(true)));
        assert_eq!(metrics.get("segments_after"), Some(&serde_json::json!(1)));
        assert_eq!(
            metrics.get("reached_target"),
            Some(&serde_json::json!(true))
        );
        assert!(
            metrics
                .get("segments_before")
                .and_then(|v| v.as_u64())
                .unwrap_or(0)
                >= 3,
            "summary reports the starting geometry: {metrics:?}"
        );
        assert!(
            metrics.get("passes").and_then(|v| v.as_u64()).unwrap_or(0) >= 1,
            "at least one pairwise pass ran: {metrics:?}"
        );
    }

    /// `full_max_passes` bounds the loop's OWN pairwise passes; the worker's
    /// regular follow-up chain may still finish the collapse for free. The
    /// reported summary must match the on-disk reality either way.
    #[tokio::test]
    async fn full_compaction_reports_a_consistent_summary_when_passes_bounded() {
        let mut sst_config = crate::core::SstConfig::default();
        sst_config.compaction_config = Some(crate::core::config::CompactionConfig {
            full_max_passes: 1,
            ..Default::default()
        });
        // More flushes than the L0 threshold: the flush arm compacts the
        // first five into an L1, the rest stay L0 (multi-segment).
        let flushed =
            flush_via_materializer_cfg(283, CollectionConfig::default(), 8, sst_config).await;
        assert!(
            flushed.pax_files().len() >= 2,
            "multi-segment fixture: {:?}",
            flushed.pax_files()
        );
        let meta = knob_meta(283, &flushed.root, CollectionConfig::default());
        let full = crate::storage::traits::CompactionParameters {
            collection_id: Some("283".to_string()),
            collection_config: Some(meta),
            force: true,
            synchronous: true,
            full: true,
            ..Default::default()
        };
        let result = flushed
            .engine
            .do_compact(&full)
            .await
            .expect("bounded FULL");
        let files = flushed.pax_files();
        let metrics = &result.engine_metrics;
        let reported_after = metrics
            .get("segments_after")
            .and_then(|value| value.as_u64())
            .expect("segments_after reported") as usize;
        assert_eq!(
            reported_after,
            files.len(),
            "the summary must match the on-disk segment count"
        );
        assert!(
            metrics.get("passes").and_then(|v| v.as_u64()).unwrap_or(0) <= 1,
            "the loop itself ran at most one pairwise pass: {metrics:?}"
        );
        assert_eq!(
            metrics.get("reached_target").and_then(|v| v.as_bool()),
            Some(files.len() <= 1),
            "reached_target reflects the actual geometry: {metrics:?}"
        );
    }

    /// #2418 review round 9: an internal caller's `Some(0)` target is
    /// REJECTED, not silently clamped to a successful collapse to 1, and the
    /// fixture's segments are left untouched.
    #[tokio::test]
    async fn full_compaction_rejects_a_zero_target_instead_of_clamping() {
        let config = CollectionConfig {
            tags: vec!["compaction:off".into()],
            ..Default::default()
        };
        let flushed = flush_via_materializer(287, config.clone(), 3).await;
        let full = crate::storage::traits::CompactionParameters {
            collection_id: Some("287".to_string()),
            collection_config: Some(knob_meta(287, &flushed.root, config)),
            force: true,
            synchronous: true,
            full: true,
            full_target_segments: Some(0),
            ..Default::default()
        };
        let error = flushed
            .engine
            .do_compact(&full)
            .await
            .expect_err("a zero target must be refused");
        assert!(error.to_string().contains(">= 1"), "{error}");
        assert_eq!(flushed.pax_files().len(), 3, "nothing compacted");
    }

    /// TD-COMPACT-15 Experiment 3: a per-request `full_target_segments`
    /// override stops the collapse AT that count (the group is capped so it
    /// never overshoots below the request — no extra write amplification),
    /// and the summary carries measured provenance — bytes and duration,
    /// not estimates. The fixture runs with `compaction:off` so the
    /// override is measured in isolation: the background policy keeps its
    /// own authority afterward (FULL is never disarmed by the tag).
    #[tokio::test]
    async fn full_compaction_honors_target_override_and_reports_provenance() {
        let config = CollectionConfig {
            tags: vec!["compaction:off".into()],
            ..Default::default()
        };
        let flushed = flush_via_materializer(286, config.clone(), 5).await;
        assert_eq!(
            flushed.pax_files().len(),
            5,
            "compaction:off fixture holds every flushed segment"
        );
        let full = crate::storage::traits::CompactionParameters {
            collection_id: Some("286".to_string()),
            collection_config: Some(knob_meta(286, &flushed.root, config)),
            force: true,
            synchronous: true,
            full: true,
            full_target_segments: Some(2),
            ..Default::default()
        };
        let result = flushed
            .engine
            .do_compact(&full)
            .await
            .expect("target-override FULL");
        let metrics = &result.engine_metrics;
        let after = flushed.pax_files().len();
        assert_eq!(after, 2, "collapsed to the override target exactly");
        assert_eq!(
            metrics.get("segments_after").and_then(|v| v.as_u64()),
            Some(after as u64),
            "the summary matches the on-disk segment count: {metrics:?}"
        );
        assert_eq!(
            metrics.get("reached_target").and_then(|v| v.as_bool()),
            Some(true),
            "the override target counts as reached: {metrics:?}"
        );
        assert!(
            metrics
                .get("stop_reason")
                .and_then(|v| v.as_str())
                .is_none(),
            "no stop reason when the override target is met: {metrics:?}"
        );
        // Provenance: measured bytes + duration from the executor's
        // per-morsel counters, mapped top-level on the result.
        assert!(
            metrics
                .get("bytes_read")
                .and_then(|v| v.as_u64())
                .unwrap_or(0)
                > 0,
            "measured bytes_read reported: {metrics:?}"
        );
        assert!(result.bytes_written.unwrap_or(0) > 0);
        assert!(result.bytes_read.unwrap_or(0) > 0);
        // Presence, not magnitude: `as_millis() as u64` truncates, so a
        // sub-millisecond FULL on tmpfs legitimately reports 0.
        assert!(result.duration_ms.is_some());
    }

    /// An operator FULL request is never disarmed by `compaction:off` (the
    /// tag gates background producers only), and reports its summary.
    #[tokio::test]
    async fn full_compaction_is_never_disarmed_by_compaction_off() {
        let config = CollectionConfig {
            tags: vec!["compaction:off".into()],
            ..Default::default()
        };
        let flushed = flush_via_materializer(284, config.clone(), 5).await;
        assert_eq!(flushed.pax_files().len(), 5);
        let full = crate::storage::traits::CompactionParameters {
            collection_id: Some("284".to_string()),
            collection_config: Some(knob_meta(284, &flushed.root, config)),
            force: true,
            synchronous: true,
            full: true,
            ..Default::default()
        };
        flushed
            .engine
            .do_compact(&full)
            .await
            .expect("FULL ignores arming");
        assert_eq!(
            flushed.pax_files().len(),
            1,
            "collapsed despite compaction:off"
        );
    }

    /// When even the largest pair cannot fit the memory admission and spill
    /// is disabled, FULL fails with an actionable message naming the budget
    /// and the spill switch.
    #[tokio::test]
    async fn full_compaction_over_budget_errors_actionably_when_spill_disabled() {
        let mut sst_config = crate::core::SstConfig::default();
        sst_config.compaction_config = Some(crate::core::config::CompactionConfig {
            max_memory_mb: 1,
            // A huge amplification factor drives max_input_bytes to ~0, so
            // even the tiny knob-bed pair exceeds the budget.
            memory_amplification_factor: 1_000_000_000_000.0,
            spill_enabled: false,
            ..Default::default()
        });
        let flushed =
            flush_via_materializer_cfg(285, CollectionConfig::default(), 3, sst_config).await;
        assert_eq!(flushed.pax_files().len(), 3);
        let full = crate::storage::traits::CompactionParameters {
            collection_id: Some("285".to_string()),
            collection_config: Some(knob_meta(285, &flushed.root, CollectionConfig::default())),
            force: true,
            synchronous: true,
            full: true,
            ..Default::default()
        };
        let err = flushed
            .engine
            .do_compact(&full)
            .await
            .expect_err("over-budget pair must fail, not thrash");
        let message = format!("{err:#}");
        assert!(
            message.contains("no segment group fits the compaction input budget")
                && message.contains("spill_enabled"),
            "actionable budget error: {message}"
        );
    }

    #[test]
    fn flush_plan_preserves_catalog_storage_identity() {
        let mut collection = Collection {
            id: "111".to_string(),
            config: Some(CollectionConfig {
                name: "typed-collection".to_string(),
                dimension: 2,
                storage_engine: Some(ProtoStorageEngine::Sst as i32),
                ..Default::default()
            }),
            storage_assignment: Some(StorageAssignment {
                base_location: "file:///typed".to_string(),
                engine: ProtoStorageEngine::Sst as i32,
                typed_account_id: Some(7),
                typed_namespace_id: Some(11),
                typed_collection_id: Some(13),
                ..Default::default()
            }),
            ..Default::default()
        };

        let plan = flush_plan_from_collection_meta(&collection, None).expect("valid flush plan");
        assert_eq!(
            plan.collection_identity,
            Some(crate::core::stable_id::CollectionIdentity {
                account_id: 7,
                namespace_id: 11,
                collection_id: 13,
            })
        );

        collection
            .storage_assignment
            .as_mut()
            .expect("storage assignment")
            .typed_namespace_id = None;
        assert!(
            flush_plan_from_collection_meta(&collection, None)
                .err()
                .expect("partial typed identity must fail closed")
                .to_string()
                .contains("incomplete typed account/namespace/collection identity")
        );

        collection
            .storage_assignment
            .as_mut()
            .expect("storage assignment")
            .typed_namespace_id = Some(u32::from(u16::MAX) + 1);
        assert!(
            flush_plan_from_collection_meta(&collection, None)
                .err()
                .expect("out-of-range typed identity must fail closed")
                .to_string()
                .contains("out-of-range typed identity")
        );
    }

    #[tokio::test]
    async fn adr081_same_collection_contenders_publish_one_source_set_once() {
        let coordinator = FlushExecutionCoordinator::new(2);
        let write_buffer = Arc::new(WALBehaviorWrapper::new(MemtableConfig::default()));
        add_batch(&write_buffer, 103, "v0").await;
        let engine = Arc::new(RecordingEngine::new());
        let plan = plan(103);

        coordinator
            .register_engine(ProtoStorageEngine::Sst, engine.clone())
            .await;

        let (first, second) = tokio::join!(
            materialize_collection_with_coordinator(
                &coordinator,
                &write_buffer,
                &plan,
                None,
                None,
                true,
                None,
            ),
            materialize_collection_with_coordinator(
                &coordinator,
                &write_buffer,
                &plan,
                None,
                None,
                true,
                None,
            )
        );

        let published = [first.unwrap(), second.unwrap()]
            .into_iter()
            .filter(Option::is_some)
            .count();
        assert_eq!(published, 1);
        assert_eq!(engine.flush_calls.load(Ordering::SeqCst), 1);
        assert!(
            write_buffer
                .get_unflushed_batches("103")
                .await
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn adr081_different_collections_flush_in_parallel_within_global_bound() {
        let coordinator = FlushExecutionCoordinator::new(2);
        let write_buffer = Arc::new(WALBehaviorWrapper::new(MemtableConfig::default()));
        add_batch(&write_buffer, 104, "left-v0").await;
        add_batch(&write_buffer, 105, "right-v0").await;
        let engine = Arc::new(RecordingEngine::with_rendezvous(2));
        let left = plan(104);
        let right = plan(105);

        coordinator
            .register_engine(ProtoStorageEngine::Sst, engine.clone())
            .await;

        let (left_result, right_result) =
            tokio::time::timeout(std::time::Duration::from_secs(2), async {
                tokio::join!(
                    materialize_collection_with_coordinator(
                        &coordinator,
                        &write_buffer,
                        &left,
                        None,
                        None,
                        false,
                        None,
                    ),
                    materialize_collection_with_coordinator(
                        &coordinator,
                        &write_buffer,
                        &right,
                        None,
                        None,
                        false,
                        None,
                    )
                )
            })
            .await
            .expect("independent collections must both reach the engine");
        left_result.expect("left flush must succeed");
        right_result.expect("right flush must succeed");

        assert_eq!(engine.flush_calls.load(Ordering::SeqCst), 2);
        assert_eq!(engine.max_active_flushes.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn adr081_failed_flush_releases_claim_for_retry() {
        let coordinator = FlushExecutionCoordinator::new(1);
        let write_buffer = Arc::new(WALBehaviorWrapper::new(MemtableConfig::default()));
        add_batch(&write_buffer, 106, "v0").await;
        let engine = Arc::new(RecordingEngine::new());
        engine.fail_flush.store(true, Ordering::SeqCst);

        coordinator
            .register_engine(ProtoStorageEngine::Sst, engine.clone())
            .await;
        materialize_collection_with_coordinator(
            &coordinator,
            &write_buffer,
            &plan(106),
            None,
            None,
            true,
            None,
        )
        .await
        .expect_err("first publication must fail");
        assert_eq!(write_buffer.claimed_flush_batch_count("106").unwrap(), 0);

        engine.fail_flush.store(false, Ordering::SeqCst);
        let retry = materialize_collection_with_coordinator(
            &coordinator,
            &write_buffer,
            &plan(106),
            None,
            None,
            true,
            None,
        )
        .await
        .expect("released source must be retryable");
        assert!(retry.is_some());
        assert_eq!(engine.flush_calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn adr081_unsuccessful_result_does_not_retire_source() {
        let coordinator = FlushExecutionCoordinator::new(1);
        let write_buffer = Arc::new(WALBehaviorWrapper::new(MemtableConfig::default()));
        add_batch(&write_buffer, 107, "v0").await;
        let engine = Arc::new(RecordingEngine::new());
        engine.successful_result.store(false, Ordering::SeqCst);

        coordinator
            .register_engine(ProtoStorageEngine::Sst, engine.clone())
            .await;
        materialize_collection_with_coordinator(
            &coordinator,
            &write_buffer,
            &plan(107),
            None,
            None,
            true,
            None,
        )
        .await
        .expect_err("an unsuccessful result is not a durable publication");

        assert_eq!(write_buffer.claimed_flush_batch_count("107").unwrap(), 0);
        assert_eq!(
            write_buffer
                .get_unflushed_batches("107")
                .await
                .unwrap()
                .len(),
            1
        );
    }

    #[tokio::test]
    async fn adr081_cancellation_releases_claim_for_retry() {
        let coordinator = Arc::new(FlushExecutionCoordinator::new(1));
        let write_buffer = Arc::new(WALBehaviorWrapper::new(MemtableConfig::default()));
        add_batch(&write_buffer, 108, "v0").await;
        let engine = Arc::new(RecordingEngine::blocking());
        let task_coordinator = coordinator.clone();
        let task_buffer = write_buffer.clone();
        let _task_engine = engine.clone();
        coordinator
            .register_engine(ProtoStorageEngine::Sst, engine.clone())
            .await;

        let task = tokio::spawn(async move {
            materialize_collection_with_coordinator(
                &task_coordinator,
                &task_buffer,
                &plan(108),
                None,
                None,
                true,
                None,
            )
            .await
        });
        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            engine.entered_flush.notified(),
        )
        .await
        .expect("flush must enter the engine");
        assert_eq!(write_buffer.claimed_flush_batch_count("108").unwrap(), 1);

        task.abort();
        let join_error = task.await.expect_err("aborted flush must be cancelled");
        assert!(join_error.is_cancelled());
        assert_eq!(write_buffer.claimed_flush_batch_count("108").unwrap(), 0);
        assert_eq!(
            write_buffer
                .get_unflushed_batches("108")
                .await
                .unwrap()
                .len(),
            1
        );
    }

    #[tokio::test]
    async fn adr081_batch_appended_during_flush_remains_for_next_epoch() {
        let coordinator = Arc::new(FlushExecutionCoordinator::new(1));
        let write_buffer = Arc::new(WALBehaviorWrapper::new(MemtableConfig::default()));
        add_batch(&write_buffer, 109, "old").await;
        let engine = Arc::new(RecordingEngine::blocking());
        let task_coordinator = coordinator.clone();
        let task_buffer = write_buffer.clone();
        let _task_engine = engine.clone();
        coordinator
            .register_engine(ProtoStorageEngine::Sst, engine.clone())
            .await;

        let task = tokio::spawn(async move {
            materialize_collection_with_coordinator(
                &task_coordinator,
                &task_buffer,
                &plan(109),
                None,
                None,
                true,
                None,
            )
            .await
        });
        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            engine.entered_flush.notified(),
        )
        .await
        .expect("first source epoch must enter the engine");
        add_batch(&write_buffer, 109, "new").await;
        engine.release_flush.notify_one();
        task.await
            .expect("flush task must join")
            .expect("flush must succeed");

        let remaining = write_buffer
            .get_unflushed_batches("109")
            .await
            .expect("new source epoch must remain readable");
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].vector_records[0].oid, "new");
    }

    #[tokio::test]
    async fn adr081_engine_instance_is_canonical_per_format() {
        let coordinator = FlushExecutionCoordinator::new(2);
        let write_buffer = Arc::new(WALBehaviorWrapper::new(MemtableConfig::default()));
        add_batch(&write_buffer, 110, "v0").await;
        add_batch(&write_buffer, 111, "v1").await;
        let canonical = Arc::new(RecordingEngine::new());
        let discarded = Arc::new(RecordingEngine::new());

        coordinator
            .register_engine(ProtoStorageEngine::Sst, canonical.clone())
            .await;
        materialize_collection_with_coordinator(
            &coordinator,
            &write_buffer,
            &plan(110),
            None,
            None,
            true,
            None,
        )
        .await
        .unwrap();
        materialize_collection_with_coordinator(
            &coordinator,
            &write_buffer,
            &plan(111),
            None,
            None,
            true,
            None,
        )
        .await
        .unwrap();

        assert_eq!(canonical.flush_calls.load(Ordering::SeqCst), 2);
        assert_eq!(discarded.flush_calls.load(Ordering::SeqCst), 0);
    }

    use crate::storage::at_rest::test_support::AtRestSinkGuard;

    /// Bytes at rest: a flush through the funnel reports exactly the bytes the
    /// engine published, keyed by the catalog collection id. The funnel calls
    /// `engine.flush()`; `FlushCoordinator` is not on this path.
    #[tokio::test]
    #[serial(at_rest_sink)]
    async fn at_rest_funnel_reports_the_bytes_a_successful_flush_published() {
        let sink = AtRestSinkGuard::install();
        let coordinator = FlushExecutionCoordinator::new(1);
        let write_buffer = Arc::new(WALBehaviorWrapper::new(MemtableConfig::default()));
        add_records_batch(
            &write_buffer,
            121,
            vec![record("a"), record("b"), record("c")],
        )
        .await;
        let engine = Arc::new(RecordingEngine::new());
        coordinator
            .register_engine(ProtoStorageEngine::Sst, engine.clone())
            .await;

        let outcome = materialize_collection_with_coordinator(
            &coordinator,
            &write_buffer,
            &plan(121),
            None,
            None,
            true,
            None,
        )
        .await
        .expect("vector batch must publish")
        .expect("one vector batch must produce a segment");

        assert_eq!(
            engine.flush_calls.load(Ordering::SeqCst),
            1,
            "the bytes must come from the engine's own flush result"
        );
        assert_eq!(outcome.bytes, 3 * 32);
        assert_eq!(
            sink.take_deltas(&[121]),
            vec![(121, 96)],
            "the collection's bytes at rest grew by what the engine wrote"
        );
    }

    /// Bytes at rest: a flush that fails, whether the engine errors or returns
    /// an unsuccessful result, published nothing and reports nothing.
    #[tokio::test]
    #[serial(at_rest_sink)]
    async fn at_rest_funnel_reports_nothing_for_a_failed_flush() {
        let sink = AtRestSinkGuard::install();

        let coordinator = FlushExecutionCoordinator::new(1);
        let write_buffer = Arc::new(WALBehaviorWrapper::new(MemtableConfig::default()));
        add_batch(&write_buffer, 122, "engine-error").await;
        add_batch(&write_buffer, 123, "unsuccessful-result").await;
        let engine = Arc::new(RecordingEngine::new());
        coordinator
            .register_engine(ProtoStorageEngine::Sst, engine.clone())
            .await;

        engine.fail_flush.store(true, Ordering::SeqCst);
        let error = materialize_collection_with_coordinator(
            &coordinator,
            &write_buffer,
            &plan(122),
            None,
            None,
            true,
            None,
        )
        .await
        .expect_err("an engine error fails the flush");
        assert!(error.to_string().contains("test flush failure"));

        engine.fail_flush.store(false, Ordering::SeqCst);
        engine.successful_result.store(false, Ordering::SeqCst);
        let error = materialize_collection_with_coordinator(
            &coordinator,
            &write_buffer,
            &plan(123),
            None,
            None,
            true,
            None,
        )
        .await
        .expect_err("an unsuccessful result fails the flush");
        assert!(
            error
                .to_string()
                .contains("unsuccessful publication result")
        );

        // Both batches are still in the WAL: nothing was published.
        for collection_object_id in [122, 123] {
            assert_eq!(
                write_buffer
                    .get_unflushed_batches(&collection_object_id.to_string())
                    .await
                    .unwrap()
                    .len(),
                1
            );
        }
        assert!(
            sink.take_deltas(&[122, 123]).is_empty(),
            "a failed flush changes no bytes at rest"
        );

        // Positive control: the same funnel and sink do report a flush that
        // succeeds, so the empty result above is not a sink that heard nothing.
        engine.successful_result.store(true, Ordering::SeqCst);
        materialize_collection_with_coordinator(
            &coordinator,
            &write_buffer,
            &plan(123),
            None,
            None,
            true,
            None,
        )
        .await
        .expect("the retried flush publishes");
        assert_eq!(sink.take_deltas(&[122, 123]), vec![(123, 32)]);
    }

    /// Bytes at rest: a flush that publishes its segment and then fails to
    /// retire its WAL claim still reports the bytes. The publication is
    /// acknowledged, so the segment is on disk whatever the claim does. The
    /// failure releases the claim, and the retry publishes a second segment,
    /// with a name of its own: the bytes are on disk twice until compaction
    /// retires one, and the retry reports again. The ledger matches the disk.
    ///
    /// The completion failure is injected at the retirement call (the test seam
    /// above): no write-buffer operation fails a claim completion without also
    /// removing the batches.
    #[tokio::test]
    #[serial(at_rest_sink)]
    async fn at_rest_funnel_reports_each_publication_however_the_claim_retirement_goes() {
        let sink = AtRestSinkGuard::install();
        let coordinator = FlushExecutionCoordinator::new(1);
        let write_buffer = Arc::new(WALBehaviorWrapper::new(MemtableConfig::default()));
        add_records_batch(&write_buffer, 124, vec![record("a"), record("b")]).await;
        let engine = Arc::new(RecordingEngine::new());
        coordinator
            .register_engine(ProtoStorageEngine::Sst, engine.clone())
            .await;

        // The segment is published; retiring its claim fails once.
        let error = FAIL_CLAIM_COMPLETION_ONCE
            .scope(
                AtomicBool::new(true),
                materialize_collection_with_coordinator(
                    &coordinator,
                    &write_buffer,
                    &plan(124),
                    None,
                    None,
                    true,
                    None,
                ),
            )
            .await
            .expect_err("a failed claim completion fails the flush");
        assert!(
            error.to_string().contains("WAL retirement failed"),
            "{error:#}"
        );
        assert_eq!(
            engine.flush_calls.load(Ordering::SeqCst),
            1,
            "the segment was published all the same"
        );
        assert_eq!(
            sink.take_deltas(&[124]),
            vec![(124, 64)],
            "a published segment is reported, whatever its claim did"
        );
        assert_eq!(
            write_buffer.unflushed_batch_count("124").await,
            1,
            "the failure released the claim: the same batches are flushed again"
        );

        // The retry publishes a second segment and reports again.
        materialize_collection_with_coordinator(
            &coordinator,
            &write_buffer,
            &plan(124),
            None,
            None,
            true,
            None,
        )
        .await
        .expect("the retried flush publishes")
        .expect("one vector batch must produce a segment");
        assert_eq!(engine.flush_calls.load(Ordering::SeqCst), 2);
        assert_eq!(
            sink.take_deltas(&[124]),
            vec![(124, 64)],
            "two segments on disk, two reports, until compaction retires one"
        );
        assert_eq!(write_buffer.unflushed_batch_count("124").await, 0);
    }

    /// Bytes at rest: with `free_wal` false the funnel returns without
    /// retiring the claim, the claim is released, and the same batches are
    /// flushed again by the next trigger. Each of those flushes publishes a
    /// segment, so each reports.
    #[tokio::test]
    #[serial(at_rest_sink)]
    async fn at_rest_funnel_reports_each_publication_when_the_wal_is_kept() {
        let sink = AtRestSinkGuard::install();
        let coordinator = FlushExecutionCoordinator::new(1);
        let write_buffer = Arc::new(WALBehaviorWrapper::new(MemtableConfig::default()));
        add_records_batch(&write_buffer, 125, vec![record("a"), record("b")]).await;
        let engine = Arc::new(RecordingEngine::new());
        coordinator
            .register_engine(ProtoStorageEngine::Sst, engine.clone())
            .await;

        // Keeps the WAL: published, reported, and flushable again.
        materialize_collection_with_coordinator(
            &coordinator,
            &write_buffer,
            &plan(125),
            None,
            None,
            false,
            None,
        )
        .await
        .expect("the flush publishes")
        .expect("one vector batch must produce a segment");
        assert_eq!(engine.flush_calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            sink.take_deltas(&[125]),
            vec![(125, 64)],
            "a published segment is reported"
        );
        assert_eq!(
            write_buffer.unflushed_batch_count("125").await,
            1,
            "the claim was released: the same batches can be flushed again"
        );

        // Again with the WAL kept: a second publication, a second report.
        materialize_collection_with_coordinator(
            &coordinator,
            &write_buffer,
            &plan(125),
            None,
            None,
            false,
            None,
        )
        .await
        .expect("the second flush publishes")
        .expect("one vector batch must produce a segment");
        assert_eq!(sink.take_deltas(&[125]), vec![(125, 64)]);

        // Then once retiring the claim.
        materialize_collection_with_coordinator(
            &coordinator,
            &write_buffer,
            &plan(125),
            None,
            None,
            true,
            None,
        )
        .await
        .expect("the third flush publishes")
        .expect("one vector batch must produce a segment");
        assert_eq!(engine.flush_calls.load(Ordering::SeqCst), 3);
        assert_eq!(sink.take_deltas(&[125]), vec![(125, 64)]);
        assert_eq!(write_buffer.unflushed_batch_count("125").await, 0);
    }

    /// The embedded binding's flush path is unchanged. It registers no sink,
    /// so a flush through the funnel reports nothing, and the `update_stats`
    /// call the binding makes after `materialize_collection`
    /// (`proximadb-embedded/src/lib.rs`) stays the only writer of its
    /// collection's figure: the bytes are counted once, there.
    ///
    /// The figure is read from the catalog listing, not through
    /// `collection()`: on a single-tenant server that read is served from the
    /// hot cache, and `update_stats` bumps no corpus version, so a name-keyed
    /// read after it returns the value cached before it until the entry
    /// expires. That is how `update_stats` has always behaved.
    #[tokio::test]
    #[serial(at_rest_sink)]
    async fn at_rest_embedded_flush_path_keeps_update_stats_as_the_only_writer() -> Result<()> {
        // No sink registered: the registry state in the embedded binding.
        crate::storage::at_rest::clear_global_collection_bytes_sink_for_tests();
        let service = crate::testing::collection_service_in_tempdir().await?;
        let name = "atrest_embedded";
        assert!(
            service
                .create_collection(&crate::proto::proximadb_v1::CollectionConfig {
                    name: name.to_string(),
                    dimension: 2,
                    distance_metric: Some(1),
                    storage_engine: Some(2),
                    primary_index: Some("default".to_string()),
                    auto_index_selection: Some(false),
                    ..Default::default()
                })
                .await?
                .success
        );
        async fn catalog_figure(
            service: &crate::services::CollectionService,
            name: &str,
        ) -> Result<Option<(i64, i64)>> {
            Ok(service
                .list_collections()
                .await?
                .into_iter()
                .find(|collection| {
                    collection
                        .config
                        .as_ref()
                        .is_some_and(|config| config.name == name)
                })
                .and_then(|collection| collection.stats)
                .map(|stats| (stats.vector_count, stats.data_size_bytes)))
        }
        let collection_object_id: u64 = service
            .collection(name)
            .await?
            .expect("listed")
            .id
            .parse()?;
        assert_eq!(catalog_figure(&service, name).await?, Some((0, 0)));

        let coordinator = FlushExecutionCoordinator::new(1);
        let write_buffer = Arc::new(WALBehaviorWrapper::new(MemtableConfig::default()));
        add_records_batch(
            &write_buffer,
            collection_object_id,
            vec![record("a"), record("b")],
        )
        .await;
        let engine = Arc::new(RecordingEngine::new());
        coordinator
            .register_engine(ProtoStorageEngine::Sst, engine.clone())
            .await;
        let mut embedded_plan = plan(collection_object_id);
        embedded_plan.collection_name = name.to_string();
        let outcome = materialize_collection_with_coordinator(
            &coordinator,
            &write_buffer,
            &embedded_plan,
            None,
            Some(engine),
            true,
            None,
        )
        .await?
        .expect("one vector batch must produce a segment");

        // The flush alone moves nothing: its report went to no sink.
        assert_eq!(
            catalog_figure(&service, name).await?,
            Some((0, 0)),
            "with no sink registered the funnel writes nothing"
        );

        // What the binding does next, in shape: its own `update_stats` call.
        service
            .update_stats(
                &embedded_plan.collection_name,
                outcome.vectors_submitted as i64,
                outcome.bytes as i64,
            )
            .await?;
        assert_eq!(
            catalog_figure(&service, name).await?,
            Some((2, 64)),
            "the embedded path's result is unchanged: its bytes are counted once"
        );
        Ok(())
    }
}
