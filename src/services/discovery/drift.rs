//! `DriftWatcher` — the first *live* producer for the F1 trigger arm (T1.9).
//!
//! The three named signal sources (RecallProbeGate, freshness SLA, AutoML) are
//! not yet driven by live data (audited 2026-05-30 — none have production
//! callers). Write volume, however, IS live. This watcher periodically sums the
//! *records* written to *this collection* (WAL manifest entries' `vector_count`)
//! past the high-water mark captured at its last completed recluster and, once
//! that count crosses a threshold, emits a `WorkloadDrift` signal — closing the
//! flywheel on real data:
//!
//! ```text
//! writes to THIS collection accumulate
//!   -> collection_writes_since(@last_recluster) >= THRESHOLD records
//!   -> DiscoveryService::on_signal(coll, WorkloadDrift)
//!   -> executor runs Recluster -> atomic republish
//!   -> baseline (high-water mark) advances -> drift resets
//! ```
//!
//! Per-collection precision (2026-05-30): the magnitude is a **record count for
//! this collection**, not a global-LSN delta. The LSN allocator is global, so a
//! delta of `global_lsn` values is inflated by *other* collections' writes
//! between this collection's flushes — a low-traffic tenant in a busy system
//! would over-recluster. A per-collection record count is immune to that. The
//! high-water mark (an LSN cutoff) only advances when *this* collection flushes,
//! so a quiet collection never drifts. The WAL, job registry and discovery
//! passes all key by collection object id, even for same-named collections.
//!
//! Coalescing (in `DiscoveryTrigger`) prevents a sustained drift from flooding
//! the registry; a completed recluster advances the baseline. AutoML will later
//! subsume this as the cost-aware scheduler.
//!
//! Scope: catalog collections plus collections with discovery history.
//! Recluster is currently non-mutating (it computes
//! cluster-quality metrics + republishes freshness), so an on-by-default watcher
//! is safe even if it fires more often than ideal.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::watch;
use tracing::{debug, info};

use super::job::DiscoveryJob;
use super::service::DiscoveryService;
use super::trigger::TriggerSignal;
use crate::services::snapshot::SnapshotPublishCoordinator;

/// Default number of *records* written to *this collection* since the last
/// recluster before drift triggers a new one. A per-collection record count (not
/// a global-LSN delta), so it isn't inflated by other collections' writes.
/// Conservative starting heuristic; tune per workload (AutoML will subsume).
pub const DEFAULT_DRIFT_THRESHOLD_WRITES: u64 = 10_000;
/// Default interval between drift sweeps.
pub const DEFAULT_DRIFT_INTERVAL: Duration = Duration::from_secs(60);

/// Env override for [`DEFAULT_DRIFT_THRESHOLD_WRITES`] (used at watcher
/// construction in `SharedServices`). Lets operators tune drift sensitivity, and
/// lets the e2e drive the loop fast without a code change.
pub const DRIFT_THRESHOLD_ENV: &str = "PROXIMADB_DRIFT_THRESHOLD_WRITES";
/// Env override (whole seconds) for [`DEFAULT_DRIFT_INTERVAL`].
pub const DRIFT_INTERVAL_ENV: &str = "PROXIMADB_DRIFT_INTERVAL_SECS";

/// Resolve the drift threshold from `PROXIMADB_DRIFT_THRESHOLD_WRITES`, else default.
pub fn threshold_writes_from_env() -> u64 {
    parse_threshold(std::env::var(DRIFT_THRESHOLD_ENV).ok())
}

/// Resolve the drift interval from `PROXIMADB_DRIFT_INTERVAL_SECS`, else default.
pub fn interval_from_env() -> Duration {
    parse_interval(std::env::var(DRIFT_INTERVAL_ENV).ok())
}

/// Pure parse of the threshold override (testable without touching the env).
fn parse_threshold(raw: Option<String>) -> u64 {
    raw.and_then(|v| v.trim().parse().ok())
        .unwrap_or(DEFAULT_DRIFT_THRESHOLD_WRITES)
}

/// Pure parse of the interval override. Non-positive / unparseable => default.
fn parse_interval(raw: Option<String>) -> Duration {
    raw.and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|s| *s > 0)
        .map(Duration::from_secs)
        .unwrap_or(DEFAULT_DRIFT_INTERVAL)
}

/// True when `writes_since` (the number of records written to this collection
/// past its recluster baseline) crosses `threshold`. A zero count (never
/// reclustered + no writes, or manifest absent) never signals.
pub fn drift_exceeds(writes_since: u64, threshold: u64) -> bool {
    writes_since >= threshold && threshold > 0
}

/// Background watcher that turns write-volume drift into recluster signals.
pub struct DriftWatcher {
    service: Arc<DiscoveryService>,
    coordinator: Arc<SnapshotPublishCoordinator>,
    threshold_writes: u64,
    /// Source of all collection ids, swept even before a collection has any
    /// discovery history (closes the bootstrap gap). `None` => history-only.
    /// Collections with no / too-few indexed vectors simply no-op in the pass.
    collection_source: Option<Arc<dyn proximadb_runtime::CollectionPort>>,
}

impl DriftWatcher {
    pub fn new(
        service: Arc<DiscoveryService>,
        coordinator: Arc<SnapshotPublishCoordinator>,
        threshold_writes: u64,
    ) -> Self {
        Self {
            service,
            coordinator,
            threshold_writes,
            collection_source: None,
        }
    }

    /// Attach a collection source so the watcher sweeps every collection by id
    /// — not just those with prior discovery history. This is what makes the
    /// loop autonomous for brand-new collections (no operator seed needed).
    pub fn with_collection_source(
        mut self,
        source: Arc<dyn proximadb_runtime::CollectionPort>,
    ) -> Self {
        self.collection_source = Some(source);
        self
    }

    /// One sweep over history and the catalog, including collections
    /// that have never been reclustered. Count only newly scheduled jobs.
    pub async fn tick(&self) -> usize {
        let mut emitted = 0;
        for id in self.sweep_targets().await {
            if self.consider(&id).await.is_some() {
                emitted += 1;
            }
        }
        if emitted > 0 {
            debug!("DriftWatcher: emitted {emitted} recluster signal(s)");
        }
        emitted
    }

    /// This is a system sweep across all tenants. Use the internal listing
    /// and keep each collection's id intact through scheduling. Legacy
    /// name-only history has no WAL identity and cannot contribute writes.
    async fn sweep_targets(&self) -> HashSet<String> {
        let mut ids: HashSet<_> = self.service.registry().collections().into_iter().collect();
        if let Some(source) = &self.collection_source {
            match source.list_collections_internal().await {
                Ok(cols) => ids.extend(cols.into_iter().map(|c| c.id)),
                Err(err) => debug!("DriftWatcher: collection listing failed: {err:#}"),
            }
        }
        ids
    }

    /// Count writes past this collection's last completed recluster. A
    /// missing manifest / unknown id yields 0 writes (no spurious signal).
    async fn consider(&self, collection_id: &str) -> Option<DiscoveryJob> {
        let baseline = self
            .service
            .last_reclustered_lsn(collection_id)
            .unwrap_or(0);
        let writes_since = self
            .coordinator
            .collection_writes_since(collection_id, baseline)
            .await;
        self.consider_with_writes(collection_id, writes_since)
    }

    /// Decide using an explicit per-collection write count (no manifest needed).
    fn consider_with_writes(&self, collection_id: &str, writes_since: u64) -> Option<DiscoveryJob> {
        if drift_exceeds(writes_since, self.threshold_writes) {
            self.service
                .on_signal(collection_id, TriggerSignal::WorkloadDrift)
        } else {
            None
        }
    }
}

/// Spawn the background drift-watch loop (mirrors `spawn_discovery_executor`).
pub fn spawn_drift_watcher(
    watcher: Arc<DriftWatcher>,
    mut shutdown: watch::Receiver<bool>,
    interval: Duration,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        info!(
            "DriftWatcher started (interval = {interval:?}, threshold = {} record writes)",
            watcher.threshold_writes
        );
        loop {
            tokio::select! {
                changed = shutdown.changed() => {
                    if changed.is_err() || *shutdown.borrow() {
                        break;
                    }
                }
                _ = tokio::time::sleep(interval) => {
                    watcher.tick().await;
                }
            }
        }
        info!("DriftWatcher stopped");
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::CatalogManager;
    use crate::services::discovery::DiscoveryRegistry;

    #[test]
    fn env_override_parsing() {
        assert_eq!(super::parse_threshold(Some("1".to_string())), 1);
        assert_eq!(super::parse_threshold(Some("  42 ".to_string())), 42);
        assert_eq!(
            super::parse_threshold(None),
            super::DEFAULT_DRIFT_THRESHOLD_WRITES
        );
        assert_eq!(
            super::parse_threshold(Some("nope".to_string())),
            super::DEFAULT_DRIFT_THRESHOLD_WRITES
        );
        assert_eq!(
            super::parse_interval(Some("2".to_string())),
            Duration::from_secs(2)
        );
        // Zero / garbage fall back to the default (never a 0s busy-loop).
        assert_eq!(
            super::parse_interval(Some("0".to_string())),
            super::DEFAULT_DRIFT_INTERVAL
        );
        assert_eq!(super::parse_interval(None), super::DEFAULT_DRIFT_INTERVAL);
    }

    #[test]
    fn drift_threshold_math() {
        assert!(!drift_exceeds(5, 10)); // 5 writes < threshold 10
        assert!(drift_exceeds(10, 10)); // exactly at threshold
        assert!(drift_exceeds(64, 10)); // well past
        assert!(!drift_exceeds(0, 10)); // no writes => never
        assert!(!drift_exceeds(100, 0)); // threshold 0 disables (never a 0-write loop)
    }

    async fn watcher() -> (Arc<DriftWatcher>, Arc<DiscoveryRegistry>) {
        // consider_with_writes never touches the manifest, so an empty in-memory
        // catalog suffices for the pure threshold/coalescing core.
        let coordinator = Arc::new(SnapshotPublishCoordinator::new(
            Arc::new(CatalogManager::new()),
            std::sync::Arc::new(crate::storage::persistence::write_ahead_log::WalContext::new()),
        ));
        let registry = Arc::new(DiscoveryRegistry::new());
        let service = Arc::new(DiscoveryService::new(registry.clone(), coordinator.clone()));
        // Threshold = 10 record writes.
        (
            Arc::new(DriftWatcher::new(service, coordinator, 10)),
            registry,
        )
    }

    #[tokio::test]
    async fn signals_when_writes_exceed_threshold() {
        let (w, _r) = watcher().await;
        // 20 record writes >= threshold 10 -> signal.
        assert!(w.consider_with_writes("c1", 20).is_some());
    }

    #[tokio::test]
    async fn within_threshold_does_not_signal() {
        let (w, _r) = watcher().await;
        // 5 record writes < threshold 10 -> no signal.
        assert!(w.consider_with_writes("c1", 5).is_none());
    }

    #[tokio::test]
    async fn degrades_to_no_signal_without_manifest() {
        // `consider` reads the manifest (absent here) -> 0 writes -> no signal,
        // even for a never-reclustered collection. Proves the safe degradation.
        let (w, _r) = watcher().await;
        assert!(w.consider("c1-id").await.is_none());
    }

    #[tokio::test]
    async fn sustained_drift_is_coalesced_while_recluster_in_flight() {
        let (w, _r) = watcher().await;
        assert!(
            w.consider_with_writes("c1", 50).is_some(),
            "first drift enqueues"
        );
        assert!(
            w.consider_with_writes("c1", 60).is_none(),
            "still drifted but a recluster is in flight -> coalesced"
        );
    }

    /// The re-arm half of the loop the e2e (`discovery_drift_watcher_e2e`)
    /// pins: once the in-flight recluster completes (baseline advances), new
    /// drift must enqueue a SECOND recluster — and the completed job's
    /// `collection_write_lsn` must become the baseline the next sweep reads.
    /// Negative control: while it is still Running, the same drift coalesces.
    #[tokio::test]
    async fn drift_rearms_after_recluster_completes() {
        let (w, r) = watcher().await;
        let mut first = w
            .consider_with_writes("c1", 50)
            .expect("first drift enqueues");
        assert_eq!(w.service.last_reclustered_lsn("c1"), None);

        first.status = super::super::job::DiscoveryJobStatus::Running;
        r.upsert(first.clone());
        assert!(
            w.consider_with_writes("c1", 50).is_none(),
            "Running recluster -> coalesced (negative control)"
        );

        first.status = super::super::job::DiscoveryJobStatus::Complete;
        first.collection_write_lsn = 42;
        r.upsert(first);
        assert_eq!(
            w.service.last_reclustered_lsn("c1"),
            Some(42),
            "completed recluster's HWM becomes the drift baseline"
        );
        assert!(
            w.consider_with_writes("c1", 0).is_none(),
            "no writes past the new baseline -> no signal"
        );
        assert!(
            w.consider_with_writes("c1", 10).is_some(),
            "threshold-many writes past the baseline after completion -> a second recluster"
        );
    }

    /// A port that scopes like `CollectionService`: the request listing denies
    /// a missing tenant (empty), only the internal listing sees everything.
    struct TenantScopedPort {
        /// (internal id, collection name) across ALL tenants.
        collections: Vec<(&'static str, &'static str)>,
    }

    impl TenantScopedPort {
        fn orders() -> Self {
            Self {
                collections: vec![("7", "orders")],
            }
        }
    }

    #[async_trait::async_trait]
    impl proximadb_runtime::CollectionPort for TenantScopedPort {
        async fn get_collection(
            &self,
            _identifier: &str,
            _tenant_id: Option<&str>,
        ) -> anyhow::Result<Option<proximadb_proto::v1::Collection>> {
            Ok(None)
        }
        async fn create_collection(
            &self,
            _config: proximadb_proto::v1::CollectionConfig,
            _tenant_id: Option<&str>,
        ) -> anyhow::Result<proximadb_proto::v1::Collection> {
            anyhow::bail!("unused")
        }
        async fn update_collection(
            &self,
            _id: &str,
            _config: proximadb_proto::v1::CollectionConfig,
            _tenant_id: Option<&str>,
        ) -> anyhow::Result<proximadb_proto::v1::Collection> {
            anyhow::bail!("unused")
        }
        async fn delete_collection(
            &self,
            _id: &str,
            _tenant_id: Option<&str>,
        ) -> anyhow::Result<bool> {
            Ok(false)
        }
        async fn list_collections(
            &self,
            tenant_id: Option<&str>,
        ) -> anyhow::Result<Vec<proximadb_proto::v1::Collection>> {
            // No tenant => denied (empty), as in CollectionService.
            match tenant_id {
                None => Ok(Vec::new()),
                Some(_) => self.list_collections_internal().await,
            }
        }
        async fn list_collections_internal(
            &self,
        ) -> anyhow::Result<Vec<proximadb_proto::v1::Collection>> {
            Ok(self
                .collections
                .iter()
                .map(|(id, name)| proximadb_proto::v1::Collection {
                    id: id.to_string(),
                    config: Some(proximadb_proto::v1::CollectionConfig {
                        name: name.to_string(),
                        ..Default::default()
                    }),
                    ..Default::default()
                })
                .collect())
        }
        async fn resolve_collection_id(&self, identifier: &str) -> anyhow::Result<Option<String>> {
            Ok(Some(identifier.to_string()))
        }
    }

    /// A tenantless request listing would return nothing, leaving the
    /// watcher unable to pick up a new collection.
    #[tokio::test]
    async fn sweep_targets_include_internal_catalog_ids() {
        let coordinator = Arc::new(SnapshotPublishCoordinator::new(
            Arc::new(CatalogManager::new()),
            std::sync::Arc::new(crate::storage::persistence::write_ahead_log::WalContext::new()),
        ));
        let service = Arc::new(DiscoveryService::new(
            Arc::new(DiscoveryRegistry::new()),
            coordinator.clone(),
        ));
        let w = DriftWatcher::new(service, coordinator, 10)
            .with_collection_source(Arc::new(TenantScopedPort::orders()));
        assert_eq!(w.sweep_targets().await, HashSet::from(["7".to_string()]));

        let (bare, _r) = watcher().await;
        assert!(bare.sweep_targets().await.is_empty());
    }

    #[tokio::test]
    async fn same_named_collections_have_independent_drift_jobs() {
        let coordinator = Arc::new(SnapshotPublishCoordinator::new(
            Arc::new(CatalogManager::new()),
            std::sync::Arc::new(crate::storage::persistence::write_ahead_log::WalContext::new()),
        ));
        let service = Arc::new(DiscoveryService::new(
            Arc::new(DiscoveryRegistry::new()),
            coordinator.clone(),
        ));
        let port = TenantScopedPort {
            collections: vec![("7", "orders"), ("9", "orders"), ("11", "invoices")],
        };
        let w = DriftWatcher::new(service, coordinator, 10).with_collection_source(Arc::new(port));
        let targets = w.sweep_targets().await;
        assert_eq!(
            targets,
            HashSet::from(["7".into(), "9".into(), "11".into()])
        );
        for id in ["7", "9"] {
            let job = w.consider_with_writes(id, 12).expect("independent job");
            assert_eq!(job.collection_id, id);
            assert!(w.consider_with_writes(id, 12).is_none());
        }
        assert_eq!(w.sweep_targets().await, targets);
    }
}
