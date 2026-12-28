//! ProximaDB Database Instance
//!
//! This module contains the main ProximaDB database instance implementation,
//! including initialization, lifecycle management, and core database operations.
//!
//! **TD-GOD-FILE**: This file (~870 lines) handles initialization, lifecycle,
//! server orchestration, and maintenance scheduling. It should be split into:
//! - `database/instance.rs` — ProximaDB struct + constructor
//! - `database/lifecycle.rs` — start/shutdown/health
//! - `database/maintenance.rs` — background tasks, RL checkpointing
//! See docs/10-quality/TECHNICAL_DEBT.adoc for tracking.

use std::sync::Arc;
use tokio::sync::RwLock;
use tracing::info;

// RL Planner checkpoint interval (5 minutes default)
const RL_CHECKPOINT_INTERVAL_SECS: u64 = 300;

use crate::{core, graph, network, proto, query, security, storage};
use proximadb_config::ServerTenantMode;

/// Main ProximaDB database instance
pub struct ProximaDB {
    /// Storage engine for vector data
    storage: Arc<RwLock<storage::StorageEngine>>,
    // consensus: consensus::ConsensusEngine,  // Disabled - requires raft dependency
    /// Multi-server for REST and gRPC endpoints
    multi_server: Option<network::MultiServer>,
    /// Configuration (stored for RL planner and other runtime access)
    _config: core::Config,
    /// Security coordinator for auth/RBAC
    #[allow(dead_code)]
    security: Option<Arc<security::SecurityCoordinator>>,
    /// Handle for RL planner checkpoint task (if enabled)
    rl_checkpoint_handle: Option<tokio::task::JoinHandle<()>>,
    /// Path where RL planner policy is persisted
    rl_policy_path: Option<String>,
    /// Queue subsystem for async ingest. Activated when the
    /// `PROXIMADB_QUEUE_ROOT` env var is set; otherwise `None` and
    /// async ingest degrades to inline embedding via the v3 handler
    /// fallback. Closed on `shutdown()`.
    queue_client: Option<Arc<proximadb_queue::QueueClient>>,
    /// Drainer task handle + its shutdown channel. Present when
    /// `queue_client` is present. `shutdown()` signals the drainer
    /// and awaits the join handle so in-flight work completes
    /// before the queue subsystem closes.
    drainer: Option<DrainerTask>,
    /// Per-collection bytes at rest: the authority for `stats.data_size_bytes`.
    /// The storage layer reports each net durable-byte change (flush,
    /// compaction, recovery, bulk ingest) here, and the KSU ticks project the
    /// ledger's targets onto the catalog rows and report the targets.
    at_rest_ledger: Arc<storage::at_rest::AtRestLedger>,
}

type DrainerTask = (
    tokio::task::JoinHandle<anyhow::Result<()>>,
    Option<tokio::sync::oneshot::Sender<()>>,
);

/// Timeout is incomplete shutdown, not permission to detach an effect. Retain
/// the task and consumed-signal state so callers can retry while storage remains
/// available to the unfinished operation. The inner result is task completion.
async fn stop_drainer(
    task: &mut Option<DrainerTask>,
    grace: std::time::Duration,
) -> Result<anyhow::Result<()>, tokio::time::error::Elapsed> {
    let Some((handle, sender)) = task.as_mut() else {
        return Ok(Ok(()));
    };
    if let Some(sender) = sender.take() {
        let _ = sender.send(());
    }
    let outcome = tokio::time::timeout(grace, handle).await?;
    task.take();
    Ok(outcome
        .map_err(anyhow::Error::from)
        .and_then(|result| result))
}

async fn initialize_configured_security(
    config: Option<security::SecurityConfig>,
    identity_dir: Option<std::path::PathBuf>,
) -> anyhow::Result<Option<Arc<security::SecurityCoordinator>>> {
    let Some(config) = config.filter(|config| config.enabled) else {
        return Ok(None);
    };

    let coordinator = security::initialize_security_with_identity(config, identity_dir)
        .await
        .map_err(|error| anyhow::anyhow!("enabled security initialization failed: {error:#}"))?;
    Ok(Some(Arc::new(coordinator)))
}

/// Resolve the server's request-tenant mode once, from `[server.tenant]` and
/// the security configuration (TD-METERDIR-1 step 14: `SharedServices::new`
/// publishes the result to every path that creates a collection or a catalog
/// row; `ProximaDB::new` hands the same mode to the network surfaces).
pub(crate) fn resolve_server_tenant_mode(
    server_tenant: &proximadb_config::ServerTenantConfig,
    security_config: Option<&security::SecurityConfig>,
) -> anyhow::Result<proximadb_tenant::TenantDeploymentMode> {
    let legacy_multi_tenant_required = security_config.is_some_and(|s| {
        s.authentication.require_authentication && s.mode != security::SecurityMode::Development
    });

    let mode = match server_tenant.mode {
        ServerTenantMode::Auto if legacy_multi_tenant_required => {
            proximadb_tenant::TenantDeploymentMode::MultiTenant
        }
        ServerTenantMode::Auto | ServerTenantMode::SingleTenant => {
            proximadb_tenant::TenantDeploymentMode::single_tenant(
                server_tenant.default_tenant.clone(),
            )
        }
        ServerTenantMode::MultiTenant => proximadb_tenant::TenantDeploymentMode::MultiTenant,
    };

    if let proximadb_tenant::TenantDeploymentMode::SingleTenant { default_tenant } = &mode {
        proximadb_tenant::validate_request_tenant(default_tenant).map_err(|err| {
            anyhow::anyhow!("invalid [server.tenant] default_tenant '{default_tenant}': {err}")
        })?;
    }

    Ok(mode)
}

impl ProximaDB {
    /// Create and initialize a new ProximaDB instance from the given configuration.
    pub async fn new(config: core::Config) -> anyhow::Result<Self> {
        tracing::info!("🚀 ProximaDB::new - STARTING database initialization");
        tracing::debug!("🔍 ProximaDB::new - Config: {:?}", config);
        let mut config = config;

        // TD-SPINE-5 (ADR-098 D3): resolve the WAL durability mode ONCE at
        // boot — declared `durability_mode` wins, else inferred (the global
        // `wal_local_dir`, else the primary WAL location's scheme) — and cache
        // it on the user config so every later conversion (SharedServices, the
        // WAL manifest init, the engine replay managers) applies the same mode
        // and the same effective local WAL root (`{data_dir}/wal` default in
        // local_volume; recovery still scans the legacy co-located root, so an
        // upgrade never strands unflushed WAL objects). The INFO boot log is
        // emitted where the legacy ADR-069 warning stood
        // (`SharedServices::convert_toml_to_wal_config`).
        {
            let data_dir = config.server.data_dir.clone();
            config
                .storage
                .wal_config
                .apply_durability_mode_resolution(&data_dir);
        }

        // ADR-095: publish `[oltp] atomic_commit` before SharedServices opens the
        // canonical WAL (which arms group frames from it). Env still overrides.
        crate::services::oltp_gate::install_atomic_commit(
            config.oltp.as_ref().is_some_and(|oltp| oltp.atomic_commit),
        );

        // Fail closed before any storage init: memory-mapped I/O is invalid
        // against a cloud object store (S3/GCS/Azure) — the operator must set
        // `[storage.optimization] enable_mmap = false` for cloud deployments.
        config.storage.validate_cloud_mmap()?;

        // Wire corpus-revision durability before constructing any service.
        // SharedServices publishes the registry through the storage port, so
        // doing this later creates an observable in-memory-only window.
        if let Ok(path) = std::env::var("PROXIMADB_CORPUS_VERSION_PATH") {
            if !path.is_empty() {
                let store = std::sync::Arc::new(crate::catalog::FileSystemCorpusVersionStore::new(
                    path.clone(),
                ));
                let attached = crate::catalog::CorpusVersionRegistry::init_global_with_store(store);
                if attached {
                    let loaded = crate::catalog::CorpusVersionRegistry::global()
                        .hydrate_from_store()
                        .await;
                    tracing::info!(
                        path = %path,
                        rows = loaded,
                        "✅ corpus_version durability wired (FileSystemCorpusVersionStore)"
                    );
                } else {
                    tracing::warn!(
                        path = %path,
                        "corpus_version durable store was already attached; refusing replacement"
                    );
                }
            }
        } else {
            tracing::info!(
                "PROXIMADB_CORPUS_VERSION_PATH unset; corpus_version registry \
                 is in-memory only (restart resets all versions)"
            );
        }

        // Step 1: Create metrics collector first
        tracing::debug!("🔧 ProximaDB::new - Creating metrics collector...");
        let metrics_collector = Arc::new(crate::metrics::UnifiedMetricsCollector::new());
        // Register the embedding-precision metric family against its
        // dedicated registry. Idempotent (OnceLock-backed). The
        // `/metrics/prometheus` endpoint appends this registry's text
        // to the legacy exporter output, so the
        // `proximadb_embedding_ingested_bytes_total` family
        // surfaces on every scrape. Without this call, the family
        // exists in code but is invisible to operators.
        crate::observability::precision_metrics::init_precision_metrics();
        tracing::debug!("✅ ProximaDB::new - Metrics collector created successfully");

        // Step 2: Initialize SharedServices with orchestrator
        tracing::info!("🌐 ProximaDB::new - Initializing SharedServices...");

        // Build global Cross-Cache Orchestrator from [cache] or fallback to storage.cache_size_mb
        use crate::storage::cache::orchestrator::CrossCacheOrchestrator;
        let cache_config = config.cache.clone().unwrap_or_default();
        let cache_budget_mb = cache_config.total_memory_mb;
        let mut orchestrator =
            CrossCacheOrchestrator::new((cache_budget_mb * 1024 * 1024) as usize);

        // Start cache eviction service if enabled
        if cache_config.eviction.enabled {
            // Convert our config to the cache eviction config format
            orchestrator.start_eviction_service(None); // Deferred: Wire up eviction config conversion
        }

        // Start cache warming service if enabled (disabled by default)
        if cache_config.enable_warming {
            info!("Cache warming enabled via configuration");
            // Convert our config to the cache warming config format
            orchestrator.start_warming_service(None); // Deferred: Wire up warming config conversion
        } else {
            info!("Cache warming disabled (default)");
        }

        let orchestrator = Arc::new(orchestrator);

        // Start periodic memory rebalancing service if enabled
        if cache_config.rebalancing.enabled {
            info!(
                "Starting cache memory rebalancing service (interval: {}s)",
                cache_config.rebalancing.interval_seconds
            );
            orchestrator.clone().start_rebalancing_service();
        }
        CrossCacheOrchestrator::register_global(orchestrator.clone());

        // Co-design T2.2: wire the io_trace flush to feed the trace-driven cache
        // sizing loop, so footer miss rate and GET fragmentation drive cache budget.
        // High footer miss rate → grow footer cache; fragmented GETs → coalesce tuning.
        crate::storage::cache::orchestrator::CrossCacheOrchestrator::install_trace_driven_sizing(
            orchestrator.clone(),
        );

        // T1.1: initialize global fusion metrics for cross-modal fusion observability.
        // Metrics are emitted to Prometheus for production monitoring and cost model
        // calibration (fusion_latency_seconds, sources_fused, sources_skipped).
        crate::metrics::fusion::init_global_fusion_metrics();

        // Co-design C4: wire the io_trace flush to feed the trace-driven route
        // cost model, so completed routed queries teach the ComputeScheduler the
        // measured cost of each (shape-class, backend). Observe-mode by default —
        // the live-override slice is landed but flag-gated
        // (PROXIMADB_ROUTE_COST_OVERRIDE, default OFF; enablement gated by
        // TD-ROUTE-1's capability-aware candidate fix).
        crate::query::route_cost_model::install_route_cost_observer();
        // Make the SECOND object-storage stack observable. `ProximaObjectStore`
        // (graph cold payloads/segments, the Iceberg bridge, RangedSegmentReader)
        // goes straight to upstream `object_store` and recorded nothing, so every
        // per-query I/O figure this system reported covered only the FileSystem
        // stack — i.e. vector and relational. Installed once here; absent, the
        // hook is inert and behaviour is unchanged.
        proximadb_object_store::install_io_recorder(std::sync::Arc::new(
            crate::storage::persistence::filesystem::IoTraceObjectStoreRecorder,
        ));
        // ADR-100 D1/D3: every cloud store built by the factory meters each
        // provider HTTP request and resolves this sink at use time; ownership
        // comes from the task-local trace. Recording only (PR-1 changes no bill).
        crate::metrics::provider_meter::install_provider_meter_sink();
        // Warm the cost model from persisted cells so the measured routing
        // history survives restarts (behavior unchanged while override is off).
        crate::query::route_cost_model::load_persisted_cost_model(&config.server.data_dir);
        // ADR-030: wire the io_trace flush to the always-on per-tenant billing
        // meters (KRU read-compute from the snapshot's per-engine compute_ms).
        // Same snapshot as the route observer above — billed bytes/ms cannot
        // diverge from the cost model's. Always-on (billing is never gated).
        crate::metrics::consumption_metrics::install_billing_observer();
        // TD-161: arm the external OTLP metering push (ADR-027 dual-sink push half).
        // Inert unless `PROXIMADB_OTLP_ENDPOINT` is set (and no-op when the
        // `otlp-metering` feature is compiled out). Must run inside the runtime —
        // the grpc-tonic exporter's reader is driven on it.
        crate::observability::metering_otlp::init_from_env();
        // TD-TRACE-2 / ADR-066: durable io_trace ETL sink. A SEPARATE, default-OFF
        // observer (the billing observer above stays always-on/never-gated, ADR-027).
        // Installed only when `[observability.io_trace_sink]` resolves enabled (env
        // `PROXIMADB_IO_TRACE_SINK` or TOML); `resolve` returns None otherwise.
        if let Some(sink_cfg) = crate::core::config::IoTraceSinkConfig::try_resolve(
            config
                .observability
                .as_ref()
                .and_then(|o| o.io_trace_sink.as_ref()),
        )
        .map_err(anyhow::Error::msg)?
        {
            // S4b: run the background warehouse compactor when both an object-store
            // dispatch target and a compaction interval are configured (the compactor
            // reads the object-store segments). Capture before `sink_cfg` is moved.
            let warehouse_trigger = sink_cfg
                .object_store_uri
                .clone()
                .zip(sink_cfg.warehouse_compaction_interval_s);
            crate::observability::io_trace_sink::install(sink_cfg).map_err(anyhow::Error::msg)?;
            if let Some((uri, interval_s)) = warehouse_trigger {
                crate::observability::io_trace_warehouse::install(uri, interval_s)
                    .map_err(anyhow::Error::msg)?;
            }
        }
        // Co-design C5 (integration): register the tenant→tier Port to read the
        // header-fed tier registry (`X-Tenant-Tier` → `record_store::TENANT_TIERS`),
        // so the per-tenant tier the cache LimitsResolver already sees also drives
        // the cost-multiplier — one tier source, no new authority. Installed here
        // (depends on both catalog + services) to keep catalog free of a services dep.
        crate::catalog::tenant_tier::set_tenant_tier_resolver(Some(Box::new(
            crate::services::record_store::tenant_tier_resolved,
        )));
        // Co-design C5: install the config-driven tier cost-multiplier resolver
        // (Dimension 5, the final Cost(q) term) into the route cost model. Reads
        // per-tier multipliers from the tier-config overlay (control-plane policy
        // values) via the tenant→tier Port. Default-inert: neutral 1.0 until a
        // tenant→tier resolver is registered and non-neutral multipliers shipped.
        crate::catalog::tenant_tier::install_tier_cost_multiplier_resolver();
        // Co-design C3/KOU: derive this deployment's object-store read-egress
        // locality from the storage URL (provider) + control-plane-stamped
        // PROXIMADB_COMPUTE_REGION/PROXIMADB_STORE_REGION, and install it as the
        // process-wide locality the egress meter uses. Default Local (free, inert)
        // when unset; logs the derived locality. Turns B1's derivation live.
        {
            let storage_url = config
                .storage
                .storage_locations
                .first()
                .map(|loc| loc.url.as_str())
                .unwrap_or("");
            let placement = crate::metrics::consumption_metrics::placement_from_env(storage_url);
            crate::metrics::consumption_metrics::install_placement(&placement);
        }
        // Co-design KOU result-egress: load the client-locality scope map (CIDR→
        // locality, control-plane-authored via PROXIMADB_NETWORK_SCOPE_MAP).
        // Default-empty → clients classify as Unknown (safe). Consumed by the
        // gateway/result-egress path; the classifier (`classify_client`) is live.
        crate::metrics::consumption_metrics::install_network_scope_map(None);

        // ADR-100 D3: the provider requests a boot issues belong to the
        // operator (the `boot` scope); a collection's own recovery inside it
        // opens that collection's scope and keeps its owner.
        // The log state of this server's engine (TD-EMB-4): its catalog, its write buffer and
        // its managers. Made here, once, and handed to the shared services and to the engine,
        // so everything of this server resolves collections through the same catalog.
        let wal_context =
            std::sync::Arc::new(storage::persistence::write_ahead_log::WalContext::new());
        let (shared_services, collection_service) = crate::observability::io_trace::in_boot_scope(
            network::multi_server::SharedServices::new(
                Some(metrics_collector.clone()),
                &config.storage,
                Some(orchestrator.clone()),
                Some(&config),
                network::multi_server::ServiceProfile::Server,
                std::sync::Arc::clone(&wal_context),
            ),
        )
        .await?;
        tracing::info!("✅ ProximaDB::new - SharedServices created with unified CollectionService");

        // Bytes at rest: the storage layer reports each collection's net durable
        // byte change to this ledger, which is the authority for the figure. The
        // KSU ticks below fold the deltas into per-collection targets, project
        // each target onto its catalog row when the row differs (one field-level
        // write), and report the targets. Registered here, at server boot only:
        // the embedded binding registers no sink and keeps its own
        // `update_stats` call, so nothing is counted twice there.
        let at_rest_ledger = Arc::new(storage::at_rest::AtRestLedger::default());
        storage::at_rest::set_global_collection_bytes_sink(at_rest_ledger.clone());

        // ADR-030 KSU: per-tenant resident-storage metering on two decoupled
        // cadences. KSU is an *accrual* (`bytes·seconds`) over a slow-moving stock
        // (resident bytes only change on flush/compaction, minutes-to-hours apart),
        // so neither cadence needs to be fast — and the *durable* one must be slow,
        // since metering's own object-store writes are billable I/O (the dominant
        // cost term this co-design effort minimizes). Both are server-lifetime tokio
        // tasks (dropped on shutdown), first tick delayed one interval, best-effort.
        //
        //   1. **Prometheus level gauge** — in-memory `.set()` of the resident level
        //      that Prometheus integrates downstream. Default 5min (env
        //      `PROXIMADB_METERING_KSU_GAUGE_INTERVAL_SECS`); storage doesn't move faster, so
        //      a per-minute poll only multiplied the list-collections work.
        //      Each tick is also when the bytes-at-rest ledger is folded and its
        //      targets projected, so a tick with new bytes costs one catalog
        //      commit per collection whose row differs (a field-level write, not
        //      a whole-row one).
        {
            let cs = collection_service.clone();
            let at_rest_ledger = at_rest_ledger.clone();
            let interval_secs = std::env::var("PROXIMADB_METERING_KSU_GAUGE_INTERVAL_SECS")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .filter(|s| *s > 0)
                .unwrap_or(300);
            tokio::spawn(async move {
                let mut ticker =
                    tokio::time::interval(std::time::Duration::from_secs(interval_secs));
                ticker.tick().await; // consume the immediate first tick
                loop {
                    ticker.tick().await;
                    if let Ok(mut collections) = cs.list_collections().await {
                        cs.apply_pending_data_size_bytes(&at_rest_ledger, &mut collections)
                            .await;
                        crate::metrics::consumption_metrics::record_storage_snapshot(&collections);
                    }
                }
            });
        }

        //   2. **Durable `_metering` sink (TD-161)** — coalesced **hourly** snapshot
        //      persisted to each tenant's object-store `_metering/` subtree
        //      (ADR-027 dual-sink; the differentiator AnvaiOps prices). Default 1h
        //      (env `PROXIMADB_METERING_FLUSH_INTERVAL_SECS`) matches AWS byte-hour
        //      billing granularity (~24 PUTs/tenant/day, not ~1440). Wholly
        //      best-effort: a missing storage location or filesystem-init failure
        //      disables only the durable sink — never startup or the gauge above.
        {
            let cs = collection_service.clone();
            let at_rest_ledger = at_rest_ledger.clone();
            let base_url = config.storage.storage_urls().into_iter().next();
            let interval_secs = std::env::var("PROXIMADB_METERING_FLUSH_INTERVAL_SECS")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .filter(|s| *s > 0)
                .unwrap_or(3600);
            tokio::spawn(async move {
                let Some(base_url) = base_url else {
                    tracing::warn!(
                        "TD-161: no storage location configured; durable metering writer disabled"
                    );
                    return;
                };
                let factory =
                    match storage::persistence::filesystem::FilesystemFactory::create_default()
                        .await
                    {
                        Ok(f) => std::sync::Arc::new(f),
                        Err(e) => {
                            tracing::warn!(
                                "TD-161: filesystem init failed; durable metering disabled: {e}"
                            );
                            return;
                        }
                    };
                let writer =
                    crate::metrics::metering_writer::DurableMeteringWriter::new(factory, base_url);
                let mut ticker =
                    tokio::time::interval(std::time::Duration::from_secs(interval_secs));
                ticker.tick().await; // consume the immediate first tick
                loop {
                    ticker.tick().await;
                    if let Ok(mut collections) = cs.list_collections().await {
                        cs.apply_pending_data_size_bytes(&at_rest_ledger, &mut collections)
                            .await;
                        let usage = crate::metrics::consumption_metrics::aggregate_tenant_storage(
                            &collections,
                        );
                        // Account-less legacy `data/{tenant}/` render: the snapshot
                        // source (`Collection.config.owner`) carries no account id.
                        let now_secs = chrono::Utc::now().timestamp();
                        writer.write_storage_snapshot(&usage, None, now_secs).await;
                        // Same snapshot → the external OTLP push (inert unless
                        // configured): the durable record and pushed level cannot
                        // diverge by construction.
                        crate::observability::metering_otlp::record_storage_snapshot(&usage);
                    }
                    // TD-TIER-1 SC3-2: reservation usage rides the same
                    // coalesced cadence (parked release-tails + accrual
                    // intervals; empty when no pools are declared), but does
                    // NOT depend on the KSU snapshot succeeding — a catalog
                    // listing failure must not also stall interval draining
                    // (review SF4). Per-record errors surface: reservation
                    // billing must not silently drop intervals.
                    if let Some(registry) = cs.reservations() {
                        let now_secs = chrono::Utc::now().timestamp();
                        for interval in registry.take_metering_intervals(now_secs).await {
                            let record =
                                crate::metrics::metering_writer::ReservationUsageRecord::from_interval(
                                    &interval,
                                );
                            if let Err(error) = writer.write_reservation_usage(&record, None).await
                            {
                                tracing::warn!(
                                    "TD-TIER-1 SC3: reservation usage write failed: {error}"
                                );
                            }
                        }
                        // TD-TIER-1 SC6 S2: idle-grant reclaim rides the same
                        // cadence, AFTER the drain (a slow sweep must never
                        // delay metering). No pool arms a TTL by default, so
                        // this is a no-op unless configured.
                        registry.reclaim_idle_grants(now_secs).await;
                    }
                }
            });
        }

        // Step 3: Make the WAL manifest of this server's engine
        tracing::info!("🌐 ProximaDB::new - Initializing the WAL manifest...");
        let mut wal_config = config.storage.wal_config.to_engine_config();
        // Set data directories from storage_locations
        wal_config.multi_disk.data_directories = config.storage.storage_urls();

        // Make the manifest of this server's engine for its log folder
        let _manifest_service = wal_context
            .init_manifest(&wal_config)
            .await
            .map_err(|e| anyhow::anyhow!("Failed to init WAL manifest: {}", e))?;
        tracing::info!("✅ ProximaDB::new - WAL manifest initialized");

        // Step 4: Set the catalog on the engine's log state, BEFORE the engine starts.
        // The catalog is the sole authority for WAL/recovery collection
        // resolution, so every log manager resolves collection paths through it.
        if let Some(catalog_manager) = collection_service.catalog_manager() {
            wal_context.set_catalog(catalog_manager).await;
            tracing::info!("✅ ProximaDB::new - Catalog set for the engine's WAL/recovery");
        }

        // Step 5: Initialize the storage engine (SST/etc) around that log state
        tracing::info!("🌐 ProximaDB::new - Creating StorageEngine...");
        let mut storage_engine = storage::StorageEngine::new_with_wal_context(
            config.storage.clone(),
            std::sync::Arc::clone(&wal_context),
        )
        .await
        .map_err(|e| anyhow::anyhow!("Failed to create storage engine: {}", e))?;

        // TD-COLLNAME-1 review round 2 (F2): the former wiring of a
        // CanonicalPrecisionResolver into Compaction / a global resolver and the
        // record batch path is retired with the bare-key precision mirror it
        // served. Precision now travels with the tenant-resolved collection
        // (record batch path, flush/compaction admission) and the embedding
        // drainer keeps its own catalog-backed resolver (wired below).

        // A6: inject the storage-write fence (over the SAME PartitionLeaseManager
        // the network write-gates use) into the storage engine's shutdown flush
        // path. Post-construction, mirroring set_precision_resolver: the engine is
        // built before SharedServices/the lease stack exist. Default-OFF; absent
        // lease store ⇒ None ⇒ fail-open. Enforced only with PROXIMADB_WRITE_FENCING=1.
        if let Some(fence) = shared_services.storage_write_fence.clone() {
            storage_engine.set_storage_write_fence(fence);
            tracing::info!(
                "✅ ProximaDB::new - A6 storage-write fence wired to StorageEngine \
                 (default-OFF; set PROXIMADB_WRITE_FENCING=1 to enforce)"
            );
        }

        let storage = Arc::new(RwLock::new(storage_engine));
        tracing::info!("✅ ProximaDB::new - StorageEngine initialized successfully");

        // Step 6: Create multi-server configuration from actual config values
        use std::net::SocketAddr;
        tracing::debug!("🔧 ProximaDB::new - Creating server addresses...");
        // Determine ports: prefer ApiConfig, fall back to ServerConfig
        let rest_port = config.api.rest_port;
        let grpc_port = config.api.grpc_port;

        let rest_addr: SocketAddr = format!("{}:{}", config.server.bind_address, rest_port)
            .parse()
            .map_err(|e| anyhow::anyhow!("Invalid REST address: {}", e))?;
        let grpc_addr: SocketAddr = format!("{}:{}", config.server.bind_address, grpc_port)
            .parse()
            .map_err(|e| anyhow::anyhow!("Invalid gRPC address: {}", e))?;
        tracing::debug!(
            "🔧 ProximaDB::new - REST address: {}, gRPC address: {}",
            rest_addr,
            grpc_addr
        );

        tracing::debug!("🔧 ProximaDB::new - Building multi-server configuration...");
        let mut builder = network::MultiServerBuilder::custom()
            .http(|h| h.bind_address(rest_addr))
            .grpc(|g| g.bind_address(grpc_addr))
            .with_api_config(config.api.clone())
            .with_data_dir(config.server.data_dir.clone())
            .with_admin_ui_enabled(config.server.admin_ui.enabled)
            .with_admin_ui_refresh(
                config.server.admin_ui.auto_refresh,
                config.server.admin_ui.refresh_interval_seconds,
            );

        // Add TLS configuration if enabled via `[api].enable_tls` or `[tls].enabled`.
        let tls_enabled = config.api.enable_tls.unwrap_or(false)
            || config.tls.as_ref().is_some_and(|t| t.enabled);
        if tls_enabled {
            tracing::debug!("🔧 ProximaDB::new - Adding TLS configuration...");
            if let Some(tls_config) = config.tls.as_ref()
                && let (Some(cert_file), Some(key_file)) =
                    (&tls_config.cert_file, &tls_config.key_file)
            {
                builder = builder.with_tls(cert_file.clone(), key_file.clone());
            } else {
                return Err(anyhow::anyhow!(
                    "TLS is enabled but [tls].cert_file and [tls].key_file are not both configured"
                ));
            }
        }

        tracing::debug!("🔧 ProximaDB::new - Building multi-server config...");
        let mut multi_config = builder
            .build()
            .map_err(|e| anyhow::anyhow!("Failed to create server config: {}", e))?;
        // Honor the optional `[api].pg_port` override so the pgwire
        // listener binds where the operator (or a test fixture) asked.
        // The builder hardcodes 5433; this is the seam test fixtures
        // use to pick a free port without colliding with a real
        // Postgres or a sibling test.
        if let Some(pg_port) = config.api.pg_port {
            multi_config.postgres_config.port = pg_port;
            multi_config.postgres_config.bind_address =
                format!("{}:{}", config.server.bind_address, pg_port)
                    .parse()
                    .map_err(|e| anyhow::anyhow!("Failed to parse postgres bind address: {}", e))?;
        }
        // Propagate `[api].arrow_flight_port` to the Arrow IPC listener. The
        // builder hardcodes 5680, so without this override test fixtures
        // can't pin the Flight listener to a free port. Production configs
        // already default arrow_flight_port to 5680, so this is a no-op for
        // operators who don't override.
        multi_config.arrow_ipc_config.port = config.api.arrow_flight_port;
        multi_config.arrow_ipc_config.bind_address = format!(
            "{}:{}",
            config.server.bind_address, config.api.arrow_flight_port
        )
        .parse()
        .map_err(|e| anyhow::anyhow!("Failed to parse arrow flight bind address: {}", e))?;

        // Portless ("embedded") transport: when `[api].transport = "uds"`, bind
        // the REST / gRPC / Arrow Flight surfaces to Unix-domain sockets under
        // `[api].socket_dir` instead of TCP ports, and disable the pgwire
        // listener (a standard PG TCP driver) so the process opens *no* TCP
        // listener at all. Mixed-read-safe: the default ("tcp") leaves every
        // existing deployment unchanged.
        if config.api.transport.eq_ignore_ascii_case("uds") {
            let socket_dir = config.api.socket_dir.clone().ok_or_else(|| {
                anyhow::anyhow!("[api].transport = \"uds\" requires [api].socket_dir to be set")
            })?;
            let socket_dir = std::path::PathBuf::from(socket_dir);
            std::fs::create_dir_all(&socket_dir).map_err(|e| {
                anyhow::anyhow!(
                    "Failed to create UDS socket dir {}: {}",
                    socket_dir.display(),
                    e
                )
            })?;
            tracing::info!(
                socket_dir = %socket_dir.display(),
                "🔌 Portless mode: binding REST/gRPC/Arrow Flight to Unix-domain sockets (no TCP ports); pgwire disabled"
            );
            multi_config.uds_socket_dir = Some(socket_dir);
            // pgwire has no UDS surface here; embedded clients use REST/gRPC/Flight.
            multi_config.postgres_config.enable_postgres = false;
        }
        tracing::debug!("✅ ProximaDB::new - Multi-server config created successfully");

        // Initialize security coordinator if configured
        let security_config = config.security.clone().filter(|sec_cfg| sec_cfg.enabled);
        let security = initialize_configured_security(
            config.security.clone(),
            Some(config.server.data_dir.join("identity")),
        )
        .await?;

        // Initialize LLM engine if configured
        let llm_engine = if let Some(llm_cfg) = config.llm.clone() {
            match crate::ai::llm_integration::LLMIntegrationEngine::new(llm_cfg).await {
                Ok(engine) => Some(Arc::new(engine)),
                Err(err) => {
                    tracing::warn!("LLM engine initialization failed: {:?}", err);
                    None
                }
            }
        } else {
            None
        };

        // Create MultiServer with SharedServices (network orchestrator)
        tracing::debug!("🔧 ProximaDB::new - Creating MultiServer...");
        let rest_auth_enabled = security_config
            .as_ref()
            .is_some_and(|sec_cfg| sec_cfg.authentication.enabled);
        // Coordinator presence requires credentials on REST/gRPC/Flight.
        // MCP and pgwire lack request-bound authorization and are instead
        // refused by listener preflight in authenticated deployments.
        if security.is_some() && !rest_auth_enabled {
            tracing::warn!(
                "security subsystem active with authentication.enabled = false: \
                 REST/gRPC/Arrow Flight require credentials. Disable api.enable_pgwire \
                 and omit api.mcp_port until those surfaces support request-bound authorization."
            );
        }
        // `SharedServices::new` resolved this same mode from the same inputs for
        // the paths that create a collection or a catalog row (TD-METERDIR-1
        // step 14); this call hands it to the network surfaces.
        let tenant_deployment_mode =
            resolve_server_tenant_mode(&config.server.tenant, security_config.as_ref())?;
        // Capture the drainer's record + vector services BEFORE shared_services
        // is moved into MultiServer below. The async-ingest drainer needs them
        // as the production DrainerInsertSink target via the BulkLoadDrainerSink
        // wrapper (TD-104 S3-e: passed directly, no root UnifiedHandlers handle).
        let record_ops_for_drainer = shared_services.record_ops.clone();
        let vector_ops_for_drainer = shared_services.vector_operations_service.clone();
        // Capture the catalog_manager Arc the same way — the drainer
        // needs it to construct CanonicalPrecisionResolver so per-payload
        // canonical_embedding_precision lookup populates
        // EmbeddedRecord.target_precision (fp16 ingest end-to-end).
        let catalog_manager_for_drainer = shared_services.catalog_manager.clone();

        // TD-PGWIRE-AUTH-1: resolve the effective pgwire auth posture ONCE.
        // Validate before opening the queue: its reaper/uploader tasks retain
        // the client and require awaited shutdown, so a later constructor error
        // would leave them alive without an owner able to shut them down.
        let pgwire_auth_mode = crate::network::postgres::protocol::PgwireAuthMode::resolve(
            rest_auth_enabled,
            std::env::var("PROXIMADB_PGWIRE_AUTH").ok().as_deref(),
            config
                .security
                .as_ref()
                .and_then(|security| security.pgwire.auth.as_deref()),
        );
        if pgwire_auth_mode == crate::network::postgres::protocol::PgwireAuthMode::ScramRequired
            && security.is_none()
        {
            return Err(anyhow::anyhow!(
                "[security.pgwire] auth = \"password\" requires [security] enabled \
                 (a security coordinator provides the SCRAM verifiers)"
            ));
        }
        tracing::info!(
            mode = ?pgwire_auth_mode,
            "🔐 pgwire authentication posture (TD-PGWIRE-AUTH-1)"
        );

        // Open the queue subsystem BEFORE MultiServer so its Arc can
        // thread into AppState (so the v3 `/documents?mode=async` REST
        // handler routes through `producer.send`). The drainer is
        // spawned AFTER MultiServer because it needs the same handlers
        // the REST/gRPC stacks consume.
        //
        // Configuration is resolved through `QueueRuntimeConfig::resolve`
        // which folds env > TOML > defaults (see `core::config` for the
        // documented precedence pyramid). Passing `config.queue.as_ref()`
        // means the TOML `[queue]` section is the canonical source and
        // env vars exist for emergency per-pod overrides.
        let resolved_queue = core::config::QueueRuntimeConfig::resolve(config.queue.as_ref());
        let queue_client = if let Some(ref rq) = resolved_queue {
            Some(open_queue_client_from_resolved(rq).await?)
        } else {
            tracing::info!(
                "no [queue] section and PROXIMADB_QUEUE_ROOT unset; async ingest \
                 will degrade to inline embed"
            );
            None
        };

        // TD-TENANT-1: resolve the deployment-effective bare tenant-assertion
        // trust policy ONCE (env > [security.tenant] header_trust > deployment-
        // mode preset) and thread it into every network surface via MultiServer.
        let (tenant_header_trust, trust_warning) = proximadb_tenant::HeaderTrustPolicy::effective(
            match &tenant_deployment_mode {
                proximadb_tenant::TenantDeploymentMode::MultiTenant => {
                    proximadb_tenant::HeaderTrustPolicy::AuthenticatedOnly
                }
                proximadb_tenant::TenantDeploymentMode::SingleTenant { .. } => {
                    proximadb_tenant::HeaderTrustPolicy::Open
                }
            },
            config
                .security
                .as_ref()
                .and_then(|security| security.tenant.header_trust),
        );
        if let Some(warning) = trust_warning {
            tracing::warn!("{warning}");
        }
        tracing::info!(policy = %tenant_header_trust, "🔐 tenant header-trust policy (TD-TENANT-1)");

        // ADR-0053 W8: resolve the tier-claim gate identically (env
        // PROXIMADB_TIER_HEADER_TRUST > [security.tenant] tier_header_trust >
        // deployment-mode preset). The gates are separate because a
        // deployment may trust its gateway's tenant ids without (yet)
        // trusting its tier stamps.
        let (tier_header_trust, tier_trust_warning) =
            proximadb_tenant::HeaderTrustPolicy::effective_tier(
                match &tenant_deployment_mode {
                    proximadb_tenant::TenantDeploymentMode::MultiTenant => {
                        proximadb_tenant::HeaderTrustPolicy::AuthenticatedOnly
                    }
                    proximadb_tenant::TenantDeploymentMode::SingleTenant { .. } => {
                        proximadb_tenant::HeaderTrustPolicy::Open
                    }
                },
                config
                    .security
                    .as_ref()
                    .and_then(|security| security.tenant.tier_header_trust),
            );
        if let Some(warning) = tier_trust_warning {
            tracing::warn!("{warning}");
        }
        tracing::info!(policy = %tier_header_trust, "🔐 tier-claim trust policy (ADR-0053 W8)");

        let multi_server = network::MultiServer::new_with_queue_client(
            multi_config,
            shared_services,
            security.clone(),
            rest_auth_enabled,
            tenant_deployment_mode,
            llm_engine,
            queue_client.clone(),
        )
        .with_tenant_header_trust(tenant_header_trust)
        .with_tier_header_trust(tier_header_trust)
        .with_pgwire_auth_mode(pgwire_auth_mode);
        tracing::debug!("✅ ProximaDB::new - MultiServer created");

        // Phase 2H wiring (drainer half): spawn the drainer only when
        // queue_client is Some — otherwise async ingest degrades to
        // inline embed in the REST handler.
        let drainer = if let (Some(qc), Some(rq)) = (queue_client.as_ref(), resolved_queue.as_ref())
        {
            // BulkLoader's per-engine bulk-load fallback uses this
            // as the storage root when an override needs a base_path.
            // The canonical source is `config.storage.storage_locations[0].url`
            // — typically `adls://...`, `s3://...`, or `file:///tmp/proximadb`
            // depending on deployment; reads from the TOML loaded at startup.
            let default_storage_root = config
                .storage
                .storage_urls()
                .into_iter()
                .next()
                .unwrap_or_else(|| {
                    tracing::warn!(
                        "config.storage.storage_locations is empty; \
                         BulkLoader falling back to data_dir for engine overrides"
                    );
                    format!("file://{}", config.server.data_dir.display())
                });
            Some(
                spawn_embedding_drainer_from_resolved(
                    qc.clone(),
                    record_ops_for_drainer,
                    vector_ops_for_drainer,
                    catalog_manager_for_drainer,
                    rq,
                    default_storage_root,
                )
                .await?,
            )
        } else {
            None
        };

        Ok(Self {
            storage,
            multi_server: Some(multi_server),
            _config: config,
            security,
            rl_checkpoint_handle: None,
            rl_policy_path: None,
            queue_client,
            drainer: drainer.map(|(handle, sender)| (handle, Some(sender))),
            at_rest_ledger,
        })
    }

    /// Apply the bytes-at-rest deltas coalesced since the last metering tick,
    /// then return the per-tenant storage snapshot that follows. This is what
    /// the 300 s KSU tick records; callers use it to observe the same figure
    /// without waiting for the tick.
    pub async fn tenant_storage_snapshot(
        &self,
    ) -> anyhow::Result<Vec<proximadb_tenant::TenantStorageUsage>> {
        let collection_service = self
            .multi_server
            .as_ref()
            .map(|server| server.shared_services.collection_service.clone())
            .ok_or_else(|| anyhow::anyhow!("ProximaDB has no collection service"))?;
        let mut collections = collection_service.list_collections().await?;
        collection_service
            .apply_pending_data_size_bytes(&self.at_rest_ledger, &mut collections)
            .await;
        Ok(crate::metrics::consumption_metrics::aggregate_tenant_storage(&collections))
    }

    /// Expose the queue client to startup code that wires `AppState`
    /// for the v3 async-ingest producer side. Returns `None` when the
    /// queue subsystem isn't enabled — the REST handler then takes the
    /// inline-embed fallback path.
    pub fn queue_client(&self) -> Option<Arc<proximadb_queue::QueueClient>> {
        self.queue_client.clone()
    }

    /// The catalog that every surface resolves names with; `None` without a config.
    pub fn catalog_manager(&self) -> Option<Arc<crate::catalog::CatalogManager>> {
        self.multi_server
            .as_ref()
            .map(|server| server.shared_services.catalog_manager.clone())
    }

    /// The shared canonical WAL-backed record store unified across ALL surfaces (REST/gRPC
    /// `DmlService` + pgwire direct writes both route relational tables through this single
    /// instance). `None` when direct record writes aren't configured. Exposed so embedded
    /// and integration consumers can observe the converged relational state — and the CDC
    /// change-feed — regardless of which protocol wrote the data.
    pub fn canonical_record_store(
        &self,
    ) -> Option<Arc<crate::services::record_store::DirectWalTableRecordStore>> {
        self.multi_server
            .as_ref()
            .and_then(|ms| ms.shared_services.canonical_record_store.clone())
    }

    /// Opt in to strict native execution of admitted published Iceberg SQL
    /// over pgwire. The resolver is scoped to this server instance.
    #[cfg(feature = "native-sql-tiles")]
    pub async fn new_with_published_host(
        config: core::Config,
        host: crate::query::execution::native_published::Host,
    ) -> anyhow::Result<Self> {
        let mut db = Self::new(config).await?;
        let server = db
            .multi_server
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("pgwire server is unavailable"))?;
        server.published_host = Some(host);
        Ok(db)
    }

    /// Start all database services (network listeners, background tasks, WAL recovery).
    pub async fn start(&mut self) -> anyhow::Result<()> {
        tracing::info!("🚀 ProximaDB::start - Starting database services...");

        // TD-COMPACT-9: seed the coarse-probe (IVF) settings AUTHORITATIVELY from
        // the loaded server config. Production `SstEngine::new()` uses
        // `SstConfig::default()` (coarse_probe = None), so without this the
        // `[storage.sst_config.coarse_probe]` TOML surface (nprobe_multiplier,
        // enable_read_probe/write_train) was silently ignored. The overwritable
        // seed (a `Some` config always wins) makes the TOML effective regardless
        // of engine-construction order; env vars still override at call time.
        crate::storage::engines::sst::segment_format::init_coarse_probe_settings(
            self._config
                .storage
                .sst_config
                .as_ref()
                .and_then(|sst| sst.coarse_probe.as_ref()),
        );

        // TD-COMPACT-16: report deprecated-but-accepted compaction settings
        // HERE, once the tracing subscriber exists — config validation runs
        // during load, before logging is up, so a warning there was dropped.
        for (section, cfg) in [
            (
                "storage.compaction_config",
                Some(&self._config.storage.compaction_config),
            ),
            (
                "storage.sst_config.compaction_config",
                self._config
                    .storage
                    .sst_config
                    .as_ref()
                    .and_then(|sst| sst.compaction_config.as_ref()),
            ),
        ] {
            for note in cfg
                .map(|c| c.deprecation_notes(section))
                .unwrap_or_default()
            {
                tracing::warn!("{note}");
            }
        }

        // TD-IOBUDGET-1: register per-location I/O budgets authoritatively from
        // the loaded config — same overwritable-seed shape as the coarse probe
        // above. Validation is fail-closed (invalid budgets abort startup) and
        // the INFO dump is the operator's audit artifact of the effective
        // ranged-GET geometry per storage location.
        self._config.storage.register_io_budgets()?;

        // Step 1: Start the storage engine. It restores the catalog, registers
        // collection storage engines, and replays WAL in that dependency order.
        tracing::info!(
            "📦 ProximaDB::start - Step 1: Starting storage engine and durable recovery..."
        );
        {
            let mut storage = self.storage.write().await;
            crate::observability::io_trace::in_boot_scope(storage.start())
                .await
                .map_err(|e| anyhow::anyhow!("Failed to start storage engine: {}", e))?;
        }
        tracing::info!("✅ ProximaDB::start - Storage engine started, catalog and WAL recovered");

        // Step 2: Recover graphs from snapshots + WAL
        tracing::info!(
            "🌳 ProximaDB::start - Step 2: Recovering graphs from persistent storage..."
        );
        if let Some(ref multi_server) = self.multi_server {
            crate::observability::io_trace::in_boot_scope(
                multi_server
                    .shared_services
                    .graph_service
                    .recover_all_graphs(),
            )
            .await?;
            tracing::info!("✅ ProximaDB::start - Graphs recovered successfully");
        }

        // Step 3: Recover assignments from collection metadata
        tracing::info!(
            "🗺️ ProximaDB::start - Step 3: Recovering assignments from collection metadata..."
        );
        tracing::info!(
            "✅ ProximaDB::start - Assignment recovery completed (or skipped if no service)"
        );

        // TD-CACHE-1 S2: background restart warming — replay per-tenant
        // warm-set manifests (demand-proven hot ranges from the previous
        // instance) + control-invariants prefill for the referenced segments.
        // Background task: boot latency unaffected; tenants without manifests
        // cost one negative read each. Gated by PROXIMADB_CACHE_PREFILL.
        {
            let base_url = self._config.storage.storage_urls().into_iter().next();
            // TD-CACHE-11: catalog manager for stable-id resolution (the write
            // side keys warm manifests by the stable-id scope label).
            let catalog_manager_for_warm = self
                .multi_server
                .as_ref()
                .map(|ms| ms.shared_services.catalog_manager.clone());
            if let Some(base_url) = base_url {
                tokio::spawn(async move {
                    let factory = match crate::storage::persistence::filesystem::FilesystemFactory::create_default().await {
                        Ok(f) => std::sync::Arc::new(f),
                        Err(e) => {
                            tracing::warn!("cache warming skipped (fs init): {e}");
                            return;
                        }
                    };
                    // Small grace so engine arming (which registers the cache
                    // handles) has completed before replay looks them up.
                    tokio::time::sleep(std::time::Duration::from_secs(2)).await;
                    // TD-CACHE-11: replay targets = catalog tenant NAMES resolved
                    // to their minted stable ids, plus the shared scope. The
                    // write side keys manifests by CacheScope::label() (the
                    // stable id / "shared") — never by tenant name — so a name
                    // without a minted id has no manifest to find and is not a
                    // candidate.
                    use proximadb_tenant::TenantStableIdResolver;
                    // The shared target needs no stable-id resolution and is
                    // the only warm data an unstamped single-tenant deployment
                    // can have — a missing catalog costs the tenant targets,
                    // never the whole feature.
                    let mut targets =
                        vec![crate::storage::engines::sst::warming::ReplayTarget::shared()];
                    if let Some(catalog_manager) = catalog_manager_for_warm {
                        let resolver =
                            crate::security::tenant_stable_id::CatalogTenantStableIdResolver::new(
                                catalog_manager,
                            );
                        let mut names: std::collections::HashSet<String> = self
                            .storage
                            .read()
                            .await
                            .wal_context()
                            .list_collections_from_catalog()
                            .await
                            .into_iter()
                            .map(|meta| meta.collection)
                            .filter_map(|collection| proximadb_tenant::tenant_id_of(&collection))
                            .collect();
                        names.insert(proximadb_tenant::DEFAULT_TENANT.to_string());
                        for name in names {
                            let Some(stable_id) = resolver.stable_id_of(&name) else {
                                tracing::debug!(
                                    tenant = %name,
                                    "warm replay: no stable id minted — write side never keyed manifests by name"
                                );
                                continue;
                            };
                            targets.push(
                                crate::storage::engines::sst::warming::ReplayTarget::tenant(
                                    name, stable_id,
                                ),
                            );
                        }
                    }
                    crate::storage::engines::sst::warming::boot_warm(factory, base_url, targets)
                        .await;
                });
            }
        }

        // TD-CACHE-1 S4: eviction-notice fast-drain — opt-in IMDS watch
        // (`PROXIMADB_EVICTION_WATCH=azure|aws|gcp`). On the Spot notice
        // (which precedes SIGTERM and may be followed by a hard kill),
        // persist the warm manifests and flush the memtable early.
        if let Ok(provider) = std::env::var("PROXIMADB_EVICTION_WATCH") {
            let provider = provider.trim().to_ascii_lowercase();
            if !provider.is_empty() && provider != "0" && provider != "off" {
                let base_url = self._config.storage.storage_urls().into_iter().next();
                if let Some(base_url) = base_url {
                    let storage = self.storage.clone();
                    tokio::spawn(async move {
                        let factory = match crate::storage::persistence::filesystem::FilesystemFactory::create_default().await {
                            Ok(f) => std::sync::Arc::new(f),
                            Err(e) => {
                                tracing::warn!("eviction watch skipped (fs init): {e}");
                                return;
                            }
                        };
                        let flush: std::sync::Arc<
                            dyn Fn() -> futures::future::BoxFuture<'static, ()> + Send + Sync,
                        > = std::sync::Arc::new(move || {
                            let storage = storage.clone();
                            Box::pin(async move {
                                let engine = storage.read().await;
                                match engine.flush_memtable_to_storage().await {
                                    Ok(r) => tracing::info!(
                                        collections = r.collections_flushed,
                                        vectors = r.total_vectors_flushed,
                                        "fast-drain memtable flush complete"
                                    ),
                                    Err(e) => {
                                        tracing::warn!("fast-drain memtable flush failed: {e}")
                                    }
                                }
                            })
                        });
                        crate::storage::engines::sst::warming::eviction_watch(
                            provider, factory, base_url, flush,
                        )
                        .await;
                    });
                }
            }
        }

        // Step 5: Initialize RL Query Planner (if enabled)
        tracing::info!("🎯 ProximaDB::start - Step 5: Initializing RL Query Planner...");
        self.init_rl_planner().await?;

        // Step 6: Start multi-server (HTTP and gRPC on separate ports).
        // ADR-100 D3: this binds the listeners, so it must run OUTSIDE the
        // operator's `boot` scope — the I/O steps above are wrapped
        // individually, and nothing may wrap this call or `start()` as a
        // whole (`the_boot_scope_ends_before_the_listeners_bind` holds it).
        tracing::info!(
            "🌐 ProximaDB::start - Step 6: Starting multi-server (gRPC:5679 + REST:5678)..."
        );
        if let Some(ref mut multi_server) = self.multi_server {
            multi_server
                .start()
                .await
                .map_err(|e| anyhow::anyhow!("Failed to start multi-server: {}", e))?;
        }
        tracing::info!("✅ ProximaDB::start - Multi-server started successfully");

        // Periodic graph WAL checkpoint (gated on the same canonical-replay
        // scope as the checkpoint machinery itself). Without a cadence,
        // `flush_wal` runs only at shutdown, so the graph WAL grows for the
        // whole session and the shutdown snapshot is the first-ever (largest
        // possible) one. Cadence 60s with an edge-epoch dirty check; every
        // 10th tick runs unconditionally to cover node-only mutations, which
        // do not bump the edge epoch.
        if crate::storage::persistence::write_ahead_log::wal_operations::canonical_replay_scope_enabled()
            && let Some(ref multi_server) = self.multi_server
        {
            let graph_service = multi_server.shared_services.graph_service.clone();
            let (tx, mut rx) = tokio::sync::watch::channel(false);
            crate::services::shutdown_registry::register("graph-wal-checkpoint", tx);
            tokio::spawn(async move {
                let mut tick = tokio::time::interval(tokio::time::Duration::from_secs(60));
                tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                let mut last_epochs: std::collections::HashMap<String, u64> =
                    std::collections::HashMap::new();
                let mut ticks: u64 = 0;
                loop {
                    tokio::select! {
                        _ = tick.tick() => {}
                        _ = rx.changed() => break,
                    }
                    ticks += 1;
                    let force = ticks.is_multiple_of(10);
                    let graphs = match graph_service.list_graphs().await {
                        Ok(g) => g,
                        Err(e) => {
                            tracing::debug!("graph checkpoint tick: list_graphs failed: {e}");
                            continue;
                        }
                    };
                    for graph_id in graphs {
                        let epoch = graph_service.edge_epoch(&graph_id).0;
                        let dirty = last_epochs.get(&graph_id) != Some(&epoch);
                        if !(dirty || force) {
                            continue;
                        }
                        match graph_service.flush_wal(&graph_id).await {
                            Ok(()) => {
                                last_epochs.insert(graph_id, epoch);
                            }
                            Err(e) => tracing::warn!(
                                "periodic graph WAL checkpoint failed for {graph_id}: {e:#}"
                            ),
                        }
                    }
                }
                tracing::debug!("graph WAL checkpoint loop exited");
            });
            tracing::info!("🕒 graph WAL checkpoint loop armed (60s, scope-gated)");
        }

        tracing::info!(
            "🎉 ProximaDB::start - Database startup complete with full persistence recovery!"
        );
        Ok(())
    }

    /// Shutdown the database instance gracefully.
    /// The log state of this server's engine (TD-EMB-4): its catalog, its write buffer and
    /// its managers.
    pub async fn wal_context(
        &self,
    ) -> std::sync::Arc<storage::persistence::write_ahead_log::WalContext> {
        std::sync::Arc::clone(self.storage.read().await.wal_context())
    }

    /// The log state of this server's engine (TD-EMB-4): its catalog, its write buffer and
    /// its managers.
    pub async fn wal_context(
        &self,
    ) -> std::sync::Arc<storage::persistence::write_ahead_log::WalContext> {
        std::sync::Arc::clone(self.storage.read().await.wal_context())
    }

    pub async fn shutdown(&mut self) -> anyhow::Result<()> {
        info!("Graceful shutdown requested");
        let mut drainer_error = None;

        // TD-LIFECYCLE-1: signal every registered background loop FIRST so
        // cooperative exits overlap the rest of the shutdown sequence (no
        // in-flight discovery/observer pass outlives the runtime).
        let fired = crate::services::shutdown_registry::fire_all();
        if fired > 0 {
            tracing::info!(loops = fired, "background loops signaled to stop");
        }

        // Persist the learned route cost model so measured history survives the
        // restart (best-effort; off the hot path, on graceful shutdown only).
        crate::query::route_cost_model::persist_cost_model(&self._config.server.data_dir);

        // TD-TRACE-2: flush + stop the durable io_trace sink so buffered trace
        // segments are sealed to disk (no-op if the sink was not installed).
        crate::observability::io_trace_sink::shutdown().await;
        crate::observability::io_trace_warehouse::shutdown().await;

        // 1a. Stop the async-ingest drainer first so it stops consuming
        //     before we shut down the storage layer it inserts into.
        //     The queue subsystem itself is stopped after — its
        //     background tasks (uploader, reaper) need a few ticks to
        //     finish in-flight work.
        match stop_drainer(&mut self.drainer, std::time::Duration::from_secs(5)).await {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                tracing::error!(%error, "embedding drainer terminated with failure");
                drainer_error = Some(error);
            }
            Err(_) => {
                return Err(anyhow::anyhow!(
                    "embedding drainer still in flight; shutdown incomplete, task retained; retry shutdown before stopping storage"
                ));
            }
        }
        if let Some(client) = self.queue_client.take() {
            tracing::info!("Stopping queue subsystem...");
            if let Err(e) = client.shutdown().await {
                tracing::warn!("queue shutdown error: {}", e);
            }
        }

        // 1. Stop RL planner checkpoint task and persist policy
        tracing::info!("Stopping RL Query Planner...");
        self.shutdown_rl_planner().await;

        // 2. Flush graph WAL for all graphs before shutdown
        tracing::info!("Flushing graph WAL for all graphs...");
        if let Some(ref multi_server) = self.multi_server {
            // 15s (was 5s): with PROXIMADB_GRAPH_CANONICAL_REPLAY_SCOPE on,
            // each graph's flush also writes a full snapshot and truncates
            // reclaimed WAL segments.
            match tokio::time::timeout(tokio::time::Duration::from_secs(15), async {
                let graphs = multi_server
                    .shared_services
                    .graph_service
                    .list_graphs()
                    .await?;
                let mut flushed = 0;
                for graph_id in graphs {
                    if let Err(e) = multi_server
                        .shared_services
                        .graph_service
                        .flush_wal(&graph_id)
                        .await
                    {
                        tracing::warn!("Failed to flush WAL for graph {}: {}", graph_id, e);
                    } else {
                        flushed += 1;
                    }
                }
                tracing::debug!("Flushed WAL for {} graphs", flushed);
                Ok::<_, anyhow::Error>(())
            })
            .await
            {
                Ok(Ok(())) => tracing::debug!("Graph WAL flush complete"),
                Ok(Err(e)) => tracing::warn!("Graph WAL flush error: {}", e),
                Err(_) => tracing::warn!("Graph WAL flush timeout - forcing continuation"),
            }
        }

        // TD-FLUSH-4: await in-flight inline size-flushes FIRST — a triggered
        // materialize takes tens of seconds (measured 43.9s at 884k entries)
        // and must complete + rename into place before teardown; killing it
        // strands a __flush/ staging file that startup cleanup deletes.
        let stragglers = self
            .storage
            .read()
            .await
            .wal_context()
            .drain_inline_flushes(std::time::Duration::from_secs(90))
            .await;
        if stragglers > 0 {
            tracing::warn!(
                stragglers,
                "in-flight flush(es) did not finish before shutdown"
            );
        }

        // TD-CACHE-1 S2: persist per-tenant warm-set manifests so the next
        // boot (Spot replacement) replays the measured hot set instead of
        // paying the cold herd. Best-effort with a hard timeout — shutdown
        // never blocks on the object store.
        {
            let base_url = self._config.storage.storage_urls().into_iter().next();
            if let Some(base_url) = base_url {
                match crate::storage::persistence::filesystem::FilesystemFactory::create_default()
                    .await
                {
                    Ok(factory) => {
                        let factory = std::sync::Arc::new(factory);
                        match tokio::time::timeout(
                            std::time::Duration::from_secs(10),
                            crate::storage::engines::sst::warming::emit_warm_manifests(
                                &factory, &base_url,
                            ),
                        )
                        .await
                        {
                            Ok(n) if n > 0 => {
                                tracing::info!("🔥 {n} warm manifest(s) persisted for next boot")
                            }
                            Ok(_) => {}
                            Err(_) => tracing::warn!("warm manifest emit timed out (skipped)"),
                        }
                    }
                    Err(e) => tracing::warn!("warm manifest emit skipped (fs init): {e}"),
                }
            }
        }

        // 3. Shutdown servers
        // Held across `stop` so the relational record store can be flushed
        // once no surface can write to it any more (TD-SEAM-3).
        let record_store = self.canonical_record_store();
        // Held across `stop` for the same reason: the bytes-at-rest deltas the
        // shutdown flush and compaction report have to be folded into the
        // catalog after the storage engine stops (step 5).
        let collection_service = self
            .multi_server
            .as_ref()
            .map(|server| server.shared_services.collection_service.clone());
        if let Some(mut multi_server) = self.multi_server.take() {
            multi_server
                .stop()
                .await
                .map_err(|e| anyhow::anyhow!("Failed to stop multi-server: {}", e))?;
        }

        // 3a. Make spill-backed relational partitions' resident rows durable.
        // A no-op for memtable partitions (the default). Best-effort with a
        // timeout: a failure loses nothing — the canonical WAL is never
        // truncated past an unflushed row, so replay recovers it.
        if let Some(record_store) = record_store {
            match tokio::time::timeout(
                std::time::Duration::from_secs(30),
                record_store.flush_partitions(),
            )
            .await
            {
                Ok(Ok(partitions)) => {
                    tracing::debug!(partitions, "relational record partitions flushed")
                }
                Ok(Err(e)) => tracing::warn!("relational record partition flush failed: {e:#}"),
                Err(_) => tracing::warn!("relational record partition flush timed out"),
            }
        }

        // 4. Stop storage engine with timeout
        // 60s (was 3s): the final flush-on-stop is a real materialize —
        // TD-FLUSH-4 measured 43.9s at 884k entries — and the same function
        // already budgets 90s for drain_inline_flushes. 3s guaranteed the
        // final flush (and with it WAL reclamation via free_wal) was
        // truncated on every non-trivial embedded run. Returns early when
        // the flush is small, which the embedded flush profile now ensures.
        match tokio::time::timeout(tokio::time::Duration::from_secs(60), async {
            let mut storage = self.storage.write().await;
            storage.stop().await
        })
        .await
        {
            Ok(Ok(())) => tracing::debug!("Storage engine stopped"),
            Ok(Err(e)) => tracing::warn!("Storage engine stop error: {}", e),
            Err(_) => tracing::warn!("Storage engine stop timeout"),
        }

        // 5. Project the bytes-at-rest ledger onto the catalog rows, so a
        // graceful stop does not lose up to one metering tick of deltas and
        // leaves no row differing from its target. The final flush above and
        // any compaction it triggered have reported by now. Each differing
        // target is one catalog row write, so a node with more of them than the
        // budget covers logs how many it could not write; those deltas are
        // lost with the process, like the deltas of an unclean stop.
        // Best-effort with a timeout: shutdown never blocks on the catalog.
        if let Some(collection_service) = collection_service {
            let at_rest_ledger = self.at_rest_ledger.clone();
            let tracked = at_rest_ledger.tracked().len();
            match tokio::time::timeout(std::time::Duration::from_secs(60), async {
                collection_service
                    .project_data_size_bytes(&at_rest_ledger)
                    .await
            })
            .await
            {
                Ok(differing) if differing > 0 => tracing::warn!(
                    differing,
                    "bytes-at-rest targets whose row write failed at shutdown are lost with the process"
                ),
                Ok(differing) => tracing::debug!(
                    tracked,
                    differing,
                    "bytes-at-rest ledger projected at shutdown"
                ),
                Err(_) => tracing::warn!(
                    tracked,
                    "bytes-at-rest projection timed out at shutdown; targets not written by then are lost"
                ),
            }
        }

        tracing::info!("Server shutdown complete");
        drainer_error.map_or(Ok(()), Err)
    }

    /// Whether a configured async-ingest drainer has terminated, including
    /// unexpected successful completion or panic. Disabled drainers return false.
    /// Supervisors must still await `shutdown` to collect its result and release
    /// ownership; this query does not restart consumers or depend on HTTP being enabled.
    pub fn drainer_has_stopped(&self) -> bool {
        self.drainer
            .as_ref()
            .is_some_and(|(handle, _)| handle.is_finished())
    }

    /// Check if the database instance is healthy.
    pub async fn is_healthy(&self) -> bool {
        if self.drainer_has_stopped()
            || self
                .drainer
                .as_ref()
                .is_some_and(|(_, sender)| sender.is_none())
        {
            return false;
        }
        if let Some(ref multi_server) = self.multi_server {
            multi_server.status().await.http_running
        } else {
            false
        }
    }

    /// Get current server status including versions and uptime.
    pub async fn server_status(&self) -> Option<network::multi_server::ServerStatus> {
        if let Some(ref multi_server) = self.multi_server {
            Some(multi_server.status().await)
        } else {
            None
        }
    }

    /// Get REST server address
    pub async fn rest_server_address(&self) -> Option<std::net::SocketAddr> {
        if let Some(status) = self.server_status().await {
            status.http_address
        } else {
            None
        }
    }

    /// Get gRPC server address
    pub async fn grpc_server_address(&self) -> Option<std::net::SocketAddr> {
        if let Some(status) = self.server_status().await {
            status.grpc_address
        } else {
            None
        }
    }

    /// Initialize the RL Query Planner from configuration
    async fn init_rl_planner(&mut self) -> anyhow::Result<()> {
        let rl_config = self
            ._config
            .query
            .as_ref()
            .map(|q| q.rl_planner.to_rl_planner_config())
            .unwrap_or_default();

        if !rl_config.enabled {
            tracing::info!("RL Query Planner is disabled in configuration");
            return Ok(());
        }

        // TD-RLNAN-1: the policy has its own file. `rl_config.log_path` is the
        // execution logger's JSONL file; using it here wrote policy JSON into the
        // log, so the policy never parsed back.
        let policy_path = format!("{}/rl_policy.json", self._config.server.data_dir.display());
        self.rl_policy_path = Some(policy_path.clone());

        query::rl_planner::init_rl_planner(rl_config.clone());
        tracing::info!("✅ RL Query Planner initialized");

        if let Some(planner) = query::rl_planner::get_rl_planner() {
            if std::path::Path::new(&policy_path).exists() {
                // A learned policy is a cache: an unreadable one never blocks startup.
                match planner.load_policy(&policy_path).await {
                    Ok(true) => tracing::info!("✅ RL policy loaded from {}", policy_path),
                    // Already reported (and reset) by the loader.
                    Ok(false) => {}
                    // TD-RLNAN-1: on a hard read error, move the unreadable file
                    // aside so a bad policy never lingers; still never block boot.
                    Err(error) => {
                        match query::rl_planner::set_aside_unreadable_policy(&policy_path).await {
                            Ok(aside) => tracing::warn!(
                                "RL policy at {} could not be loaded ({error}); moved to {} and \
                                 starting with a fresh policy",
                                policy_path,
                                aside
                            ),
                            // Even moving it aside must not stop the server (read-only
                            // data dir, cross-device path): learn afresh in memory.
                            Err(rename_error) => tracing::warn!(
                                "RL policy at {} could not be loaded ({error}) or moved aside \
                                 ({rename_error}); starting with a fresh in-memory policy",
                                policy_path
                            ),
                        }
                    }
                }
            }

            let checkpoint_path = policy_path.clone();
            let checkpoint_handle = tokio::spawn(async move {
                let interval = std::time::Duration::from_secs(RL_CHECKPOINT_INTERVAL_SECS);
                let mut ticker = tokio::time::interval(interval);
                ticker.tick().await;
                // Dirty-flag: only rewrite the policy when learning actually
                // advanced since the last checkpoint. A long-running idle server
                // otherwise rewrites an identical multi-KB file every tick.
                let mut last_saved_updates: Option<u64> = None;

                loop {
                    ticker.tick().await;
                    if let Some(planner) = query::rl_planner::get_rl_planner() {
                        let updates = planner.total_updates().await;
                        if last_saved_updates == Some(updates) {
                            continue;
                        }
                        if let Err(e) = planner.save_policy(&checkpoint_path).await {
                            tracing::warn!("Failed to save RL policy checkpoint: {}", e);
                        } else {
                            last_saved_updates = Some(updates);
                        }
                    } else {
                        break;
                    }
                }
            });
            self.rl_checkpoint_handle = Some(checkpoint_handle);
        }

        Ok(())
    }

    /// Shutdown RL planner: stop checkpoint task and persist final policy
    async fn shutdown_rl_planner(&mut self) {
        if let Some(handle) = self.rl_checkpoint_handle.take() {
            handle.abort();
        }

        if let Some(ref policy_path) = self.rl_policy_path
            && let Some(planner) = query::rl_planner::get_rl_planner()
        {
            match tokio::time::timeout(
                tokio::time::Duration::from_secs(5),
                planner.save_policy(policy_path),
            )
            .await
            {
                Ok(Ok(())) => tracing::info!("✅ RL policy persisted to {}", policy_path),
                Ok(Err(e)) => tracing::warn!("Failed to persist RL policy: {}", e),
                Err(_) => tracing::warn!("RL policy persist timeout"),
            }
        }
    }

    // =========================================================================
    // Graph Database API - High-level graph operations
    // =========================================================================

    /// Create a new graph collection
    pub async fn create_graph(
        &self,
        graph_id: &str,
        schema: Option<proto::proximadb_v1::GraphSchema>,
    ) -> anyhow::Result<()> {
        if let Some(ref multi_server) = self.multi_server {
            let request = proto::proximadb_v1::CreateGraphRequest {
                graph_id: graph_id.to_string(),
                name: Some(graph_id.to_string()),
                description: None,
                schema,
                storage_config: None,
                engine_config: None,
                access_control: None,
            };
            multi_server
                .shared_services
                .graph_service
                .create_graph_collection(request)
                .await
                .map_err(|e| anyhow::anyhow!("Failed to create graph collection: {}", e))?;
            Ok(())
        } else {
            anyhow::bail!("Multi-server not initialized")
        }
    }

    /// List all graphs in the database
    pub async fn list_graphs(&self) -> anyhow::Result<Vec<String>> {
        if let Some(ref multi_server) = self.multi_server {
            multi_server
                .shared_services
                .graph_service
                .list_graphs()
                .await
                .map_err(|e| anyhow::anyhow!("Failed to list graphs: {}", e))
        } else {
            anyhow::bail!("Multi-server not initialized")
        }
    }

    /// Create a node in a graph
    pub async fn create_node(
        &self,
        graph_id: &str,
        node: graph::Node,
    ) -> anyhow::Result<std::sync::Arc<graph::Node>> {
        if let Some(ref multi_server) = self.multi_server {
            multi_server
                .shared_services
                .graph_service
                .create_node(graph_id, node)
                .await
                .map_err(|e| anyhow::anyhow!("Failed to create node: {}", e))
        } else {
            anyhow::bail!("Multi-server not initialized")
        }
    }

    /// Get a node by ID from a graph
    pub async fn get_node(
        &self,
        graph_id: &str,
        node_id: &str,
    ) -> anyhow::Result<Option<std::sync::Arc<graph::Node>>> {
        if let Some(ref multi_server) = self.multi_server {
            multi_server
                .shared_services
                .graph_service
                .get_node(graph_id, &node_id.to_string())
                .await
                .map_err(|e| anyhow::anyhow!("Failed to get node: {}", e))
        } else {
            anyhow::bail!("Multi-server not initialized")
        }
    }

    /// Update a node in a graph
    pub async fn update_node(
        &self,
        graph_id: &str,
        node: graph::Node,
    ) -> anyhow::Result<std::sync::Arc<graph::Node>> {
        if let Some(ref multi_server) = self.multi_server {
            multi_server
                .shared_services
                .graph_service
                .update_node(graph_id, node)
                .await
                .map_err(|e| anyhow::anyhow!("Failed to update node: {}", e))
        } else {
            anyhow::bail!("Multi-server not initialized")
        }
    }

    /// Delete a node from a graph
    pub async fn delete_node(
        &self,
        graph_id: &str,
        node_id: &str,
    ) -> anyhow::Result<Option<std::sync::Arc<graph::Node>>> {
        if let Some(ref multi_server) = self.multi_server {
            multi_server
                .shared_services
                .graph_service
                .delete_node(graph_id, &node_id.to_string())
                .await
                .map_err(|e| anyhow::anyhow!("Failed to delete node: {}", e))
        } else {
            anyhow::bail!("Multi-server not initialized")
        }
    }

    /// Create an edge between two nodes in a graph
    pub async fn create_edge(
        &self,
        graph_id: &str,
        edge: graph::Edge,
    ) -> anyhow::Result<std::sync::Arc<graph::Edge>> {
        if let Some(ref multi_server) = self.multi_server {
            multi_server
                .shared_services
                .graph_service
                .create_edge(graph_id, edge)
                .await
                .map_err(|e| anyhow::anyhow!("Failed to create edge: {}", e))
        } else {
            anyhow::bail!("Multi-server not initialized")
        }
    }

    /// Get an edge by ID from a graph
    pub async fn get_edge(
        &self,
        graph_id: &str,
        edge_id: &str,
    ) -> anyhow::Result<Option<std::sync::Arc<graph::Edge>>> {
        if let Some(ref multi_server) = self.multi_server {
            multi_server
                .shared_services
                .graph_service
                .get_edge(graph_id, &edge_id.to_string())
                .await
                .map_err(|e| anyhow::anyhow!("Failed to get edge: {}", e))
        } else {
            anyhow::bail!("Multi-server not initialized")
        }
    }

    /// Delete an edge from a graph
    pub async fn delete_edge(
        &self,
        graph_id: &str,
        edge_id: &str,
    ) -> anyhow::Result<Option<std::sync::Arc<graph::Edge>>> {
        if let Some(ref multi_server) = self.multi_server {
            multi_server
                .shared_services
                .graph_service
                .delete_edge(graph_id, &edge_id.to_string())
                .await
                .map_err(|e| anyhow::anyhow!("Failed to delete edge: {}", e))
        } else {
            anyhow::bail!("Multi-server not initialized")
        }
    }

    /// Get graph statistics
    pub async fn get_graph_stats(
        &self,
        graph_id: &str,
    ) -> anyhow::Result<crate::graph::GraphStats> {
        if let Some(ref multi_server) = self.multi_server {
            multi_server
                .shared_services
                .graph_service
                .get_stats(graph_id)
                .await
                .map_err(|e| anyhow::anyhow!("Failed to get graph stats: {}", e))
        } else {
            anyhow::bail!("Multi-server not initialized")
        }
    }

    /// Force-flush a collection's WAL/memtable to persisted engine storage
    /// (test/ops helper), then drains the WAL so subsequent reads must come
    /// from storage.
    ///
    /// `collection` is a catalog object id (any tenant's collection) or a name
    /// in the default tenant: this helper carries no tenant, and a name never
    /// resolves system-wide (TD-COLLNAME-1). Address a named tenant's
    /// collection by name with [`Self::force_flush_tenant_collection`].
    pub async fn force_flush_collection(&self, collection: &str) -> anyhow::Result<()> {
        if let Some(ref multi_server) = self.multi_server {
            let vops = &multi_server.shared_services.vector_operations_service;
            let object_id = vops
                .resolve_collection_object_id(collection)
                .await
                .map_err(|error| {
                    error.context(format!(
                        "force_flush_collection('{collection}') takes an id or a default-tenant \
                         name; flush a named tenant's collection with \
                         force_flush_tenant_collection(tenant, name)"
                    ))
                })?;
            vops.force_flush_collection(&object_id.to_string())
                .await
                .map_err(|e| anyhow::anyhow!("Failed to force-flush collection: {}", e))?;
            Ok(())
        } else {
            anyhow::bail!("Multi-server not initialized")
        }
    }

    /// Force-flush `tenant_id`'s collection `collection` (a name or id the
    /// tenant may resolve), as [`Self::force_flush_collection`] does. The name
    /// resolves in that tenant only; another tenant's collection of the same
    /// name, or its id, is "not found".
    pub async fn force_flush_tenant_collection(
        &self,
        tenant_id: &str,
        collection: &str,
    ) -> anyhow::Result<()> {
        let Some(ref multi_server) = self.multi_server else {
            anyhow::bail!("Multi-server not initialized")
        };
        let resolved = multi_server
            .shared_services
            .collection_service
            .collection_for_tenant(collection, Some(tenant_id))
            .await?
            .ok_or_else(|| {
                anyhow::anyhow!("Collection '{collection}' not found for tenant '{tenant_id}'")
            })?;
        multi_server
            .shared_services
            .vector_operations_service
            .force_flush_collection(&resolved.id)
            .await
            .map_err(|e| anyhow::anyhow!("Failed to force-flush collection: {}", e))
    }

    /// Flush the WAL for a specific graph to ensure durability
    pub async fn flush_graph_wal(&self, graph_id: &str) -> anyhow::Result<()> {
        if let Some(ref multi_server) = self.multi_server {
            multi_server
                .shared_services
                .graph_service
                .flush_wal(graph_id)
                .await
                .map_err(|e| anyhow::anyhow!("Failed to flush graph WAL: {}", e))?;
            Ok(())
        } else {
            anyhow::bail!("Multi-server not initialized")
        }
    }
}

/// Initialize the async-ingest queue + drainer subsystem when the
/// `PROXIMADB_QUEUE_ROOT` env var is set. Returns `(None, None)` when
/// the var is absent — production deployments that haven't migrated
/// to async ingest just see no behavior change.
///
/// Config knobs (all env-driven for now):
///
/// - `PROXIMADB_QUEUE_ROOT` (required to enable): filesystem root URL,
///   typically `file:///var/lib/proximadb/queue` (PVC-backed in k8s)
///   or `adls://...` once the proximadb-filesystem extraction lands.
/// - `PROXIMADB_QUEUE_OBJECT_ARCHIVE` (optional): archive URL for
///   sealed segments — proves out the ECS-node-failure recovery story.
/// - `PROXIMADB_EMBED_DRAINER_PARTITIONS` (optional, default "0..16"):
///   partition range this replica drains. Single-replica deployments
///   leave it default; multi-replica needs disjoint per-pod ranges.
///
/// Open the queue client from an already-resolved config. The
/// `resolve()` step (see `core::config::QueueRuntimeConfig::resolve`)
/// has already folded env > TOML > defaults into a `ResolvedQueueConfig`,
/// so this function only does the I/O.
async fn open_queue_client_from_resolved(
    rq: &core::config::ResolvedQueueConfig,
) -> anyhow::Result<Arc<proximadb_queue::QueueClient>> {
    tracing::info!(
        queue_root = %rq.root,
        object_archive = ?rq.object_archive,
        sync_mode = %rq.sync_mode,
        "Opening queue subsystem for async ingest"
    );

    let mut topics = std::collections::HashMap::new();
    topics.insert(
        crate::services::EMBED_INGEST_TOPIC.to_string(),
        proximadb_queue::TopicConfig::default(),
    );
    let sync_mode = if rq.sync_mode == "lazy" {
        proximadb_queue::SyncMode::Lazy
    } else {
        proximadb_queue::SyncMode::Strict
    };
    let queue_cfg = proximadb_queue::QueueConfig {
        root: rq.root.clone(),
        object_archive: rq.object_archive.clone(),
        default_sync_mode: sync_mode,
        topics,
    };

    // Build a FilesystemFactory-backed QueueFs adapter so the queue's
    // `root` URL can be `file://`, `adls://`, `s3://`, etc. (any
    // scheme the factory knows). For pure-local file:// roots the
    // adapter behaves identically to the queue's built-in LocalFs;
    // for cloud schemes it routes through the factory's per-scheme
    // backend. This unblocks the "object_archive on adls:// / s3:// /
    // gcs://" use case for operators deploying with cross-scheme storage.
    let fs_config = crate::storage::persistence::filesystem::FilesystemConfig::default();
    let factory = std::sync::Arc::new(
        crate::storage::persistence::filesystem::FilesystemFactory::create(fs_config)
            .await
            .map_err(|e| anyhow::anyhow!("FilesystemFactory init: {}", e))?,
    );
    let fs_adapter = crate::services::queue_fs_adapter::FactoryQueueFs::new(factory, &rq.root)
        .map_err(|e| anyhow::anyhow!("queue filesystem capability check: {}", e))?;

    let queue = proximadb_queue::QueueClient::open_with_fs(queue_cfg, Some(fs_adapter))
        .await
        .map_err(|e| anyhow::anyhow!("queue open: {}", e))?;
    tracing::info!("✅ Queue subsystem opened (via FilesystemFactory adapter)");
    Ok(queue)
}

/// Spawn the embedding drainer using partitions from the resolved
/// queue config. The `drainer_partitions` field is the string form
/// (e.g. `"0..16"` or `"0,3..6,9"`); `parse_partition_list` turns it
/// into a `Vec<u32>`.
async fn spawn_embedding_drainer_from_resolved(
    queue: Arc<proximadb_queue::QueueClient>,
    record_ops: Arc<dyn proximadb_runtime::RecordOpsPort>,
    vector_operations_service: Arc<crate::services::VectorOperationsService>,
    catalog_manager: Arc<crate::catalog::CatalogManager>,
    rq: &core::config::ResolvedQueueConfig,
    default_storage_root: String,
) -> anyhow::Result<(
    tokio::task::JoinHandle<anyhow::Result<()>>,
    tokio::sync::oneshot::Sender<()>,
)> {
    let bulk_loader = Arc::new(crate::services::bulk_load::BulkLoader::new(
        record_ops,
        vector_operations_service,
        default_storage_root,
    ));
    let sink: Arc<dyn crate::services::DrainerInsertSink> = Arc::new(
        crate::services::bulk_load::BulkLoadDrainerSink::new(bulk_loader),
    );
    let embed_service = proximadb_embedding::EmbeddingService::global();
    let drainer_cfg = crate::services::EmbeddingDrainerConfig::default();

    // Build the canonical-precision resolver from the same catalog +
    // cache the rest of the server uses. When no default catalog is
    // registered (degraded boot), the drainer falls back to None and
    // ships every record at fp32 — same behavior as before.
    let mut drainer =
        crate::services::EmbeddingDrainer::new(queue, embed_service, sink, drainer_cfg);
    match catalog_manager.default_catalog().await {
        Ok(catalog) => {
            // Separate CatalogCache instance for the resolver — same type as
            // the runtime catalog's cache, but its own Arc so TTL/capacity
            // and hit-rate signal stay independent. A
            // canonical_embedding_precision change can lag by up to the TTL
            // (60s) before the drainer picks it up; acceptable because
            // precision changes are rare and the mismatched-batch path
            // errors safely.
            let resolver_cache = Arc::new(proximadb_catalog::cache::CatalogCache::new(10_000, 60));
            let resolver = Arc::new(
                proximadb_catalog::canonical_precision::CanonicalPrecisionResolver::new(
                    catalog,
                    resolver_cache,
                ),
            );
            drainer = drainer.with_precision_resolver(resolver);
            tracing::info!(
                "✅ Embedding drainer wired with CanonicalPrecisionResolver — \
                 fp16 collections will produce fp16 records at ingest"
            );
        }
        Err(e) => {
            tracing::warn!(
                error = %e,
                "drainer bootstrap: no default catalog; precision lookup disabled, \
                 records will ship as fp32 regardless of collection canonical precision"
            );
        }
    }

    let partitions: Vec<u32> = parse_partition_list(&rq.drainer_partitions).unwrap_or_else(|| {
        tracing::warn!(
            range = %rq.drainer_partitions,
            "failed to parse drainer partitions; falling back to 0..16"
        );
        (0..16u32).collect()
    });
    let pair = drainer.start(partitions);
    tracing::info!("✅ Embedding drainer started");
    Ok(pair)
}

/// Open the queue client when `PROXIMADB_QUEUE_ROOT` is set. Returns
/// `None` otherwise — deployments not opted into async ingest see no
/// behavior change.
///
/// **DEPRECATED**: prefer `QueueRuntimeConfig::resolve` +
/// `open_queue_client_from_resolved` for proper precedence handling.
/// This helper is retained until callers migrate.
#[allow(dead_code)]
async fn open_queue_client_if_configured()
-> anyhow::Result<Option<Arc<proximadb_queue::QueueClient>>> {
    let Some(root) = std::env::var("PROXIMADB_QUEUE_ROOT").ok() else {
        tracing::info!("PROXIMADB_QUEUE_ROOT not set; async ingest will degrade to inline embed");
        return Ok(None);
    };
    tracing::info!(queue_root = %root, "Opening queue subsystem for async ingest");

    let mut topics = std::collections::HashMap::new();
    topics.insert(
        crate::services::EMBED_INGEST_TOPIC.to_string(),
        proximadb_queue::TopicConfig::default(),
    );
    let mut queue_cfg = proximadb_queue::QueueConfig::from_env();
    queue_cfg.root = root;
    queue_cfg.topics = topics;

    let queue = proximadb_queue::QueueClient::open(queue_cfg)
        .await
        .map_err(|e| anyhow::anyhow!("queue open: {}", e))?;
    tracing::info!("✅ Queue subsystem opened");
    Ok(Some(queue))
}

/// Spawn the embedding drainer with the production
/// `BulkLoadDrainerSink`. The drainer subscribes to
/// `0..partition_count` by default. For multi-replica deployments,
/// `PROXIMADB_EMBED_DRAINER_PARTITIONS` carves out a per-pod range.
///
/// **DEPRECATED**: prefer `spawn_embedding_drainer_from_resolved`
/// which reads `default_storage_root` from the TOML config rather
/// than hard-defaulting.
#[allow(dead_code)]
async fn spawn_embedding_drainer(
    queue: Arc<proximadb_queue::QueueClient>,
    record_ops: Arc<dyn proximadb_runtime::RecordOpsPort>,
    vector_operations_service: Arc<crate::services::VectorOperationsService>,
) -> anyhow::Result<(
    tokio::task::JoinHandle<anyhow::Result<()>>,
    tokio::sync::oneshot::Sender<()>,
)> {
    // Legacy fallback path; the resolved-from-config helper supplies
    // the canonical storage_locations URL instead of this hard default.
    let default_storage_root = "file:///tmp/proximadb".to_string();
    let bulk_loader = Arc::new(crate::services::bulk_load::BulkLoader::new(
        record_ops,
        vector_operations_service,
        default_storage_root,
    ));
    let sink: Arc<dyn crate::services::DrainerInsertSink> = Arc::new(
        crate::services::bulk_load::BulkLoadDrainerSink::new(bulk_loader),
    );
    let embed_service = proximadb_embedding::EmbeddingService::global();
    let drainer_cfg = crate::services::EmbeddingDrainerConfig::default();
    let drainer = crate::services::EmbeddingDrainer::new(queue, embed_service, sink, drainer_cfg);

    let partitions: Vec<u32> = std::env::var("PROXIMADB_EMBED_DRAINER_PARTITIONS")
        .ok()
        .and_then(|s| parse_partition_list(&s))
        .unwrap_or_else(|| (0..16u32).collect());
    let pair = drainer.start(partitions);
    tracing::info!("✅ Embedding drainer started");
    Ok(pair)
}

/// Parse "0,1,2" or "0..4" or "0,3..6,9" into a Vec<u32>.
fn parse_partition_list(s: &str) -> Option<Vec<u32>> {
    let mut out = Vec::new();
    for chunk in s.split(',') {
        let chunk = chunk.trim();
        if chunk.is_empty() {
            continue;
        }
        if let Some((lo, hi)) = chunk.split_once("..") {
            let lo: u32 = lo.parse().ok()?;
            let hi: u32 = hi.parse().ok()?;
            for p in lo..hi {
                out.push(p);
            }
        } else {
            out.push(chunk.parse().ok()?);
        }
    }
    Some(out)
}

#[cfg(test)]
mod async_ingest_wiring_tests {
    use super::{parse_partition_list, stop_drainer};

    #[tokio::test]
    async fn timed_out_drainer_shutdown_retains_task_for_awaited_retry() {
        let release = std::sync::Arc::new(tokio::sync::Notify::new());
        let waiting = release.clone();
        let (tx, _rx) = tokio::sync::oneshot::channel();
        let handle = tokio::spawn(async move {
            waiting.notified().await;
            Ok(())
        });
        let mut task = Some((handle, Some(tx)));
        assert!(
            stop_drainer(&mut task, std::time::Duration::ZERO)
                .await
                .is_err()
        );
        assert!(!task.as_ref().unwrap().0.is_finished());
        assert!(task.as_ref().unwrap().1.is_none());
        release.notify_one();
        stop_drainer(&mut task, std::time::Duration::from_secs(2))
            .await
            .unwrap()
            .unwrap();
        assert!(task.is_none());
    }

    #[test]
    fn parse_partition_list_handles_commas_and_ranges() {
        assert_eq!(parse_partition_list("0,1,2"), Some(vec![0, 1, 2]));
        assert_eq!(parse_partition_list("0..4"), Some(vec![0, 1, 2, 3]));
        assert_eq!(parse_partition_list("0,3..6,9"), Some(vec![0, 3, 4, 5, 9]));
        assert_eq!(parse_partition_list(""), Some(vec![]));
    }

    #[test]
    fn parse_partition_list_rejects_garbage() {
        assert_eq!(parse_partition_list("abc"), None);
        assert_eq!(parse_partition_list("0..abc"), None);
    }
}

#[cfg(test)]
mod security_initialization_tests {
    use super::initialize_configured_security;
    use crate::security::auth_service::{JwtConfig, MtlsConfig, SSOConfig};
    use crate::security::{
        AuthenticationConfig, AuthenticationMethod, SecurityConfig, SecurityMode,
    };
    use serial_test::serial;

    fn security_config(enabled: bool) -> SecurityConfig {
        SecurityConfig {
            enabled,
            mode: SecurityMode::Production,
            authentication: AuthenticationConfig {
                enabled: true,
                methods: vec![AuthenticationMethod::ClientCertificate],
                require_authentication: true,
                default_session_timeout_minutes: 60,
                jwt: JwtConfig {
                    access_token_expiration_minutes: 15,
                    refresh_token_expiration_days: 7,
                    algorithm: "HS256".to_string(),
                    ..Default::default()
                },
                sso: SSOConfig {
                    token_cache_ttl_minutes: 5,
                    ..Default::default()
                },
                mtls: MtlsConfig {
                    enabled: true,
                    require_client_cert: true,
                    ..Default::default()
                },
                ..Default::default()
            },
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn enabled_security_initialization_failure_is_fatal() {
        let error = match initialize_configured_security(Some(security_config(true)), None).await {
            Ok(_) => panic!("enabled invalid security must fail startup"),
            Err(error) => error,
        };

        assert!(error.to_string().contains("mTLS"));
    }

    #[tokio::test]
    async fn disabled_security_remains_an_explicit_oss_posture() {
        let security = initialize_configured_security(Some(security_config(false)), None)
            .await
            .expect("disabled security must not initialize its invalid providers");

        assert!(security.is_none());
    }

    async fn constructor_queue_admission(auth: &str) {
        if proximadb_embedding::EmbeddingService::try_global().is_none() {
            proximadb_embedding::EmbeddingService::initialize(
                proximadb_embedding::EmbeddingConfig {
                    route: proximadb_embedding::EmbedRoute::BgeSmall,
                },
                Default::default(),
            )
            .expect("initialize process embedding service");
        }
        let temp = tempfile::tempdir().expect("isolated database");
        let queue_root = temp.path().join("queue");
        let mut config = crate::core::Config::default();
        config.server.data_dir = temp.path().to_path_buf();
        config.storage.storage_locations = vec![crate::core::config::StorageLocation {
            url: format!("file://{}/storage", temp.path().display()),
            ..Default::default()
        }];
        config.storage.metadata_url = format!("file://{}/metadata", temp.path().display());
        config.storage.wal_config.write_buffer_directory =
            format!("file://{}/wal", temp.path().display());
        let mut security = security_config(false);
        security.pgwire.auth = Some(auth.to_string());
        config.security = Some(security);
        config.queue = Some(crate::core::config::QueueRuntimeConfig {
            root: Some(format!("file://{}", queue_root.display())),
            drainer_partitions: Some(String::new()),
            ..Default::default()
        });
        match super::ProximaDB::new(config).await {
            Ok(mut database) => {
                let admitted = database.queue_client().is_some() && queue_root.exists();
                database.shutdown().await.expect("await database shutdown");
                assert_eq!(auth, "trust", "password without security must fail");
                assert!(admitted, "valid posture must reach queue admission");
            }
            Err(error) => {
                assert_eq!(auth, "password", "valid posture rejected: {error:#}");
                assert!(error.to_string().contains("requires [security] enabled"));
                assert!(
                    !queue_root.exists(),
                    "authentication rejection must precede queue state and task creation"
                );
            }
        }
    }

    #[tokio::test]
    #[serial]
    async fn password_without_security_rejects_before_queue_admission() {
        constructor_queue_admission("password").await;
    }

    #[tokio::test]
    #[serial]
    async fn explicit_trust_without_security_reaches_queue_admission() {
        constructor_queue_admission("trust").await;
    }
}

/// ADR-100 D3 (boot scope): the operator's `boot` scope is CLOSED before the
/// listeners bind, so boot I/O and serving never share one scope.
#[cfg(test)]
mod boot_scope_tests {
    /// The property, structurally. The server used to wrap the whole
    /// `db.start()` — the listener bind included — in `in_boot_scope`, so the
    /// scope was still open when the first request could be served, and the
    /// only thing keeping that request off the operator's `boot` line was
    /// `tokio::spawn` dropping task-locals. Now `ProximaDB::new` wraps its
    /// shared services (the catalog load, recovery) in the boot scope,
    /// `start()` wraps its I/O steps (1, 2) individually, and nothing wraps
    /// `db.start()` as a whole or the multi-server start. Built so this file
    /// does not match itself: the needles are joined at run time and only the
    /// production part of `database.rs` (before its first `cfg(test)`) is read.
    #[test]
    fn the_boot_scope_ends_before_the_listeners_bind() {
        let main = include_str!("../apps/proximadb-server/src/main.rs");
        let whole_start = format!("{}{}{}", "in_boot_scope(", "db.start()", ")");
        assert!(
            !main.contains(&whole_start),
            "main must not wrap db.start() as a whole: the listener bind would sit inside the boot scope"
        );
        let new_in_boot = format!("{}{}{}", "in_boot_scope(", "ProximaDB::new(config)", ")");
        assert!(
            main.contains(&new_in_boot),
            "main wraps ProximaDB::new: the catalog load and recovery are the operator's"
        );

        let all = include_str!("database.rs");
        let production = all.split("#[cfg(test)]").next().unwrap_or("");
        let wrapped: Vec<&str> = production
            .match_indices("in_boot_scope(")
            .map(|(i, _)| &production[i..])
            .collect();
        assert_eq!(
            wrapped.len(),
            3,
            "ProximaDB::new's shared services and steps 1 and 2 of start() are wrapped \
             individually: {wrapped:?}"
        );
        for call in &wrapped {
            let argument = &call[..call.len().min(160)];
            let is_shared_services = argument.contains("SharedServices::new(");
            let is_storage_start = argument.contains("storage.start()");
            let is_graph_recovery = argument.contains("recover_all_graphs()");
            assert!(
                is_shared_services || is_storage_start || is_graph_recovery,
                "an in_boot_scope call that is not one of the three boot I/O steps: {argument}"
            );
        }
        let bind = format!(
            "{}{}",
            "if let Some(ref mut multi_server) = self.multi_server {\n            multi_server\n                .start()\n",
            "                .await\n"
        );
        assert!(
            production.contains(&bind),
            "the multi-server start binds the listeners outside every boot scope"
        );
    }
}
