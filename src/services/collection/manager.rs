// Copyright 2025 ProximaDB
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

//! # Collection Service - Core Business Logic and Collection Management
//!
//! This service is the central orchestrator for all collection-related operations in ProximaDB.
//! It provides a unified interface that abstracts storage details from the API layer while
//! managing collection lifecycle, metadata, and coordination with storage engines.
//!
//! ## Role in ProximaDB Architecture
//!
//! The CollectionService sits at the heart of the service layer:
//! ```text
//! API Handlers → CollectionService → Storage/Index/WAL
//!                     ↓
//!              Metadata Backend
//! ```
//!
//! ## Key Responsibilities
//!
//! 1. **Collection Lifecycle Management**:
//!    - Create, update, delete collections
//!    - UUID generation and management
//!    - Schema validation and evolution
//!
//! 2. **Storage Coordination**:
//!    - Storage engine selection based on workload
//!    - Multi-disk path assignment
//!    - Collection-to-storage affinity
//!
//! 3. **Metadata Management**:
//!    - Persistent metadata storage
//!    - Configuration caching with DashMap
//!    - Index configuration management
//!
//! 4. **Business Logic**:
//!    - Validation of collection parameters
//!    - Default value resolution
//!    - Compression strategy selection
//!    - Quantization configuration
//!
//! ## Design Principles
//!
//! - **Proto-First**: Uses native protocol buffer types (Collection, CollectionConfig)
//! - **Zero-Copy**: Minimal allocations and translations
//! - **UUID-Based**: All storage paths use UUIDs for uniqueness
//! - **Atomic Operations**: All operations are atomic with proper rollback
//! - **Cache-Friendly**: DashMap for lock-free concurrent access to metadata
//!
//! ## Integration Points
//!
//! - **Upstream**: Called by `UnifiedHandlers` for all collection operations
//! - **Downstream**:
//!   - `CatalogManager` (xCatalog) for collection metadata persistence
//!   - `FilesystemFactory` for storage access
//!
//! ## Performance Optimizations
//!
//! - **Lock-Free Caching**: DashMap eliminates lock contention
//! - **Lazy Loading**: Metadata loaded on-demand
//! - **Batch Operations**: Support for bulk collection operations
//! - **Smart Defaults**: Automatic selection of optimal configurations

use anyhow::{Context, Result};
use proximadb_catalog::table_properties::{ADOPTED_TABLE_PROPERTY, is_adopted_table};

/// Serializes collection-config read-modify-write (`update_collection`, the
/// owner backfill) so a stamped owner can never be overwritten by a write that
/// read the record before the stamp.
static COLLECTION_CONFIG_RMW: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
use std::collections::HashSet;
use std::sync::Arc;
use tracing::{debug, info, warn};

// Using String directly instead of String alias for proto-first architecture
use crate::catalog::CatalogManager;
use crate::core::config::StorageConfig;
use crate::core::stable_id::CollectionIdentity;
use crate::proto::proximadb_v1::{Collection, CollectionConfig, StorageEngine};
use crate::storage::persistence::filesystem::FilesystemFactory;
use crate::storage::trait_components::path_resolver::{
    collection_data_path_typed, collection_index_path_typed, collection_wal_path_typed,
};
use proximadb_storage_common::storage_path::StoragePath;

/// The `(wal, data, indexes)` directories of a collection under its
/// tenant-scoped base: the typed `{base}/accounts/{a}/{n}/{c}/…` layout for a
/// typed identity, else the legacy `{base}/{uuid}/…` — the same helpers flush
/// and compaction resolve their paths with.
fn collection_storage_dirs(
    tenant_base: &str,
    collection_uuid: &str,
    identity: Option<CollectionIdentity>,
) -> (String, String, String) {
    (
        collection_wal_path_typed(tenant_base, collection_uuid, identity),
        collection_data_path_typed(tenant_base, collection_uuid, identity),
        collection_index_path_typed(tenant_base, collection_uuid, identity),
    )
}

/// Every root directory a collection's storage may live under: the legacy
/// `{base}/{uuid}` always and, when a typed identity is recorded, the typed
/// `{base}/accounts/{a}/{n}/{c}` — both regardless of the current
/// `PROXIMADB_TYPED_PATHS`, because a restart can flip which layout flushes
/// write (the residency prefixes register both for the same reason).
///
/// Delegates to `collection_mapping::collection_owned_prefixes` so the
/// TD-OBJSTORE-7 `tenants`-segment aliasing guard and leaf validation live in
/// one place.
fn collection_storage_roots(
    base: &str,
    collection_uuid: &str,
    identity: Option<CollectionIdentity>,
) -> Vec<String> {
    crate::storage::metadata::collection_mapping::collection_owned_prefixes(
        base,
        collection_uuid,
        identity,
        proximadb_catalog::CatalogAuthorityMode::ProximaAuthoritative,
    )
    .into_iter()
    .map(|entry| entry.prefix)
    .collect()
}

// Proto-first architecture - use crate::proto::proximadb_v1::Collection directly

// Local types to replace assignment service
/// Storage component type used for multi-disk path assignment.
#[derive(Debug, Clone)]
enum StorageComponentType {
    /// Write-ahead log component
    Wal,
    /// Data storage component
    Storage,
    /// Index storage component
    Index,
}

/// What a collection's bytes-at-rest row stores, as read for the at-rest pass.
struct DataSizeRow {
    stored: i64,
    name: String,
    tenant: Option<String>,
}

/// Which catalog row records a collection, for the at-rest pass.
#[derive(Debug, Clone, PartialEq, Eq)]
enum DataSizeRowLookup {
    Found(crate::catalog::TableIdentifier),
    /// The catalog's object-id index holds no such row: the collection was
    /// dropped, or never was a collection asset.
    NotFound,
    /// The catalog could not answer. Never read as "dropped": the collection's
    /// target and delta are kept for the next pass.
    Unavailable,
}

/// One row a pass has to write: the property write, what the row stored, and
/// the collection it belongs to.
struct DataSizeRowWrite {
    collection_object_id: u64,
    write: proximadb_catalog::TablePropertyWrite,
    row: DataSizeRow,
}

/// A pending delta taken from the ledger for one pass. If the pass's future is
/// dropped before the delta is settled (the shutdown path runs under a timeout,
/// and a snapshot caller can be cancelled), `Drop` puts it back, so the next
/// pass folds it. A delta is settled once it is folded into its target, put
/// back, or discarded with a dropped collection.
struct TakenDelta<'a> {
    ledger: &'a crate::storage::at_rest::AtRestLedger,
    collection_object_id: u64,
    delta: i64,
    armed: bool,
}

impl TakenDelta<'_> {
    /// The delta is settled: nothing to put back.
    fn settle(&mut self) {
        self.armed = false;
    }
}

impl Drop for TakenDelta<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.ledger
                .restore_pending(self.collection_object_id, self.delta);
        }
    }
}

// Test seam, the same shape as the compaction path's publication checkpoint.
// A test can hold the pass right after a collection's delta is taken, before
// anything is read or written, and drop it there.
#[cfg(test)]
tokio::task_local! {
    static DATA_SIZE_TAKE_CHECKPOINT: (
        u64,
        std::sync::Arc<tokio::sync::Notify>,
        std::sync::Arc<tokio::sync::Notify>,
    );
}

/// Hold the pass after `collection_object_id`'s delta is taken, when a test
/// scoped that collection: signal it, and wait for the test to let go.
#[cfg(test)]
async fn data_size_take_checkpoint(collection_object_id: u64) {
    if let Ok((held_collection, held, resume)) =
        DATA_SIZE_TAKE_CHECKPOINT.try_with(|checkpoint| checkpoint.clone())
        && held_collection == collection_object_id
    {
        held.notify_one();
        resume.notified().await;
    }
}

/// One pass over the ledger, run under the collection read-modify-write lock.
/// Every row is read first; then every row that differs from its target is
/// written in one catalog commit.
struct DataSizePass<'a> {
    ledger: &'a crate::storage::at_rest::AtRestLedger,
    catalog: &'a Arc<dyn proximadb_catalog::Catalog>,
    listed: Option<&'a [Collection]>,
    listed_at: &'a std::collections::HashMap<u64, usize>,
    /// The rows that differ from their target.
    writes: Vec<DataSizeRowWrite>,
    /// Targets left unprojected by this pass, with why: `(collection, error)`.
    /// Each is retried by the next pass.
    unprojected: Vec<(u64, String)>,
    /// Whether the commit carried every queued row.
    committed: bool,
}

impl DataSizePass<'_> {
    /// Phase one, for one collection: take its pending delta, fold it into the
    /// target, read the row, and queue the row's write when it differs from the
    /// target.
    ///
    /// A known target absorbs the delta before anything is read or written, so
    /// a retry after a write whose outcome is unknown writes the same absolute
    /// value. On first sight the target starts from the row's stored value, and
    /// a row that cannot be resolved or read puts the delta back and leaves no
    /// target. A known target is kept whatever happens to its row.
    ///
    /// Until the delta is settled it sits behind a [`TakenDelta`], so a pass
    /// dropped in between (the shutdown timeout, a cancelled snapshot caller)
    /// puts it back instead of losing it. A known target settles its delta at
    /// once; a first sight settles it once its row has been read.
    async fn collect(&mut self, service: &CollectionService, collection_object_id: u64) {
        let delta = self.ledger.take_pending(collection_object_id);
        let mut taken = TakenDelta {
            ledger: self.ledger,
            collection_object_id,
            delta,
            armed: delta != 0,
        };
        // Test seam: see `data_size_take_checkpoint`.
        #[cfg(test)]
        data_size_take_checkpoint(collection_object_id).await;
        let first_sight = self.ledger.target(collection_object_id).is_none();
        // Nothing established yet and nothing to add.
        if first_sight && delta == 0 {
            return;
        }
        let target = self.ledger.target(collection_object_id).map(|previous| {
            let target = previous.saturating_add(delta).max(0);
            self.ledger.establish(collection_object_id, target);
            target
        });
        if target.is_some() {
            taken.settle();
        }
        let listed_at = self.listed_at.get(&collection_object_id).copied();
        let Some(identifier) = self
            .resolve_row(service, collection_object_id, listed_at, &mut taken)
            .await
        else {
            return;
        };
        let Some(row) = self
            .read_row(service, &identifier, collection_object_id)
            .await
        else {
            return;
        };
        // The stored value never goes below zero. Bytes written before this
        // counter existed are not in it, so a compaction of those segments
        // subtracts more than was ever added; the clamp keeps that debt from
        // eating the bytes counted from now on.
        let target = target.unwrap_or_else(|| row.stored.saturating_add(delta).max(0));
        self.ledger.establish(collection_object_id, target);
        taken.settle();
        if row.stored != target || self.ledger.projection_pending(collection_object_id) {
            self.ledger
                .set_projection_pending(collection_object_id, true);
            self.writes.push(DataSizeRowWrite {
                collection_object_id,
                write: proximadb_catalog::TablePropertyWrite {
                    identifier,
                    key: crate::storage::metadata::collection_mapping::DATA_SIZE_BYTES_PROPERTY
                        .to_string(),
                    value: target.to_string(),
                },
                row,
            });
        }
    }

    /// The catalog row that records the collection, or nothing: forgotten when
    /// the catalog holds no row for it (which settles the delta with it),
    /// unprojected when the catalog could not answer. On that failure the
    /// delta is left to `taken`: a first sight's goes back, a known target's
    /// was settled already.
    async fn resolve_row(
        &mut self,
        service: &CollectionService,
        collection_object_id: u64,
        listed_at: Option<usize>,
        taken: &mut TakenDelta<'_>,
    ) -> Option<crate::catalog::TableIdentifier> {
        match service
            .data_size_row(self.catalog, self.listed, listed_at, collection_object_id)
            .await
        {
            DataSizeRowLookup::Found(identifier) => Some(identifier),
            DataSizeRowLookup::NotFound => {
                self.ledger.forget(collection_object_id);
                taken.settle();
                None
            }
            DataSizeRowLookup::Unavailable => {
                self.not_projected(
                    collection_object_id,
                    "its catalog row could not be resolved",
                );
                None
            }
        }
    }

    /// Read the selected row. A change after lookup leaves the target pending.
    async fn read_row(
        &mut self,
        service: &CollectionService,
        identifier: &crate::catalog::TableIdentifier,
        collection_object_id: u64,
    ) -> Option<DataSizeRow> {
        match service
            .read_data_size_row(self.catalog.as_ref(), identifier, collection_object_id)
            .await
        {
            Ok(row) => {
                if row.is_none() {
                    self.not_projected(
                        collection_object_id,
                        "the catalog row changed during the pass",
                    );
                }
                row
            }
            Err(error) => {
                self.not_projected(
                    collection_object_id,
                    format!("its catalog row could not be read: {error}"),
                );
                None
            }
        }
    }

    /// Leave a target unprojected and retry it by the next pass.
    fn not_projected(&mut self, collection_object_id: u64, error: impl Into<String>) {
        self.unprojected.push((collection_object_id, error.into()));
    }

    /// Phase two: every queued row in one commit.
    ///
    /// One field of each row, in place. Never `replace_table`: on backends
    /// without an in-place replace it drops the row and creates it again, which
    /// removes the row for a moment and discards its statistics.
    ///
    /// Retry an unconfirmed projection even when its in-memory row matches
    /// the requested figure. A required remote snapshot may still be pending.
    async fn commit(&mut self) {
        if self.writes.is_empty() {
            return;
        }
        let writes: Vec<_> = self
            .writes
            .iter()
            .map(|write| (write.collection_object_id, write.write.clone()))
            .collect();
        match self
            .catalog
            .set_table_properties_for_collections(&writes)
            .await
        {
            Ok(()) => self.committed = true,
            Err(error) => {
                let error = format!("the catalog commit failed: {error}");
                self.unprojected.extend(
                    self.writes
                        .drain(..)
                        .map(|write| (write.collection_object_id, error.clone())),
                );
            }
        }
    }
}

/// Collection service for unified business logic with multi-disk coordination
pub struct CollectionService {
    /// Factory for creating filesystem instances per collection path
    filesystem_factory: Arc<FilesystemFactory>,
    /// Cache for IndexConfig to avoid repeated deserialization
    /// Using dashmap for lock-free concurrent access
    index_config_cache: Arc<dashmap::DashMap<String, crate::index::config::RuntimeIndexConfig>>,
    /// Global storage configuration for engine and WAL settings
    storage_config: StorageConfig,
    /// TD-TIER-1 SC3-2: reservation pools opened at startup (None ⇒ inert).
    reservations: Option<Arc<crate::services::collection::ReservationRegistry>>,
    /// xCatalog manager — the sole authoritative store for collection lifecycle
    /// metadata. When wired, collection reads/writes resolve through xCatalog.
    catalog_manager: Option<Arc<CatalogManager>>,
    /// ADR-035 D2 / TD-SC-1b: hot read cache fronting `collection()` so repeated
    /// metadata reads avoid the catalog's 1+N+M object-store round-trips. Built
    /// when the catalog manager is wired; entries are corpus-version-stamped so a
    /// write self-invalidates them. Active only for the single-tenant,
    /// name-keyed read path (see `collection()`).
    syscat_cache: Option<Arc<crate::catalog::syscat_cache::HotSysCatCache>>,
    /// ADR-035 D2 / TD-SC-2b: local directory for the on-disk warm tier. When set
    /// (explicitly, or from `PROXIMADB_SYSCAT_WARM_DIR`), the hot cache reads
    /// through a [`WarmDiskStore`](crate::catalog::syscat_warm::WarmDiskStore)
    /// before the canonical catalog, so a hot miss is served from the OS page
    /// cache instead of object-store round-trips. Must be set before
    /// `with_catalog_manager` (which builds the cache). `None` ⇒ hot → canonical.
    syscat_warm_dir: Option<std::path::PathBuf>,

    /// The log manager of this server, once it is built (the service is built first). A drop
    /// asks it where the collection's log can be and removes it there (TD-FLUSH-8).
    write_log: std::sync::OnceLock<
        Arc<crate::storage::persistence::write_ahead_log::WriteAheadLogManager>,
    >,

    // NEW: Multi-tenant integration
    /// Optional tenant manager for multi-tenant isolation
    tenant_manager: Option<Arc<crate::storage::tenant::TenantManager>>,
    /// Optional RBAC enforcer for role-based access control
    rbac_enforcer: Option<Arc<crate::storage::tenant::EnhancedRBACManager>>,

    /// TD-METERDIR-1 step 14: the server's request-tenant mode. Single-tenant
    /// for a service built without one (tests, the embedded binding), which
    /// creates exactly as before; the server publishes its resolved mode
    /// through [`with_tenant_deployment_mode`](Self::with_tenant_deployment_mode).
    tenant_mode: proximadb_tenant::TenantDeploymentMode,

    /// Per-collection TurboQuant store registry (Phase P — Quantization
    /// Trait Convergence Plan). When present, `create_collection` with
    /// `enable_turboquant=true` registers the per-collection store
    /// immediately (no first-search latency hit) via
    /// `registry.get_or_create(...)`. When absent (default test paths
    /// + non-TurboQuant deployments), the create-time block falls back
    /// to logging-only behavior so existing fixtures keep working.
    ///
    /// Same `Arc<dyn>` instance lives on `SharedServices.turboquant_registry`
    /// — Phase P's hoist in `SharedServices::new` ensures the create-time
    /// wire and the boot-time hydration share one map.
    #[cfg(feature = "experimental-turboquant")]
    turboquant_registry: Option<
        Arc<dyn crate::compute::quantization::turboquant_store_registry::TurboQuantStoreRegistry>,
    >,
}

impl CollectionService {
    /// Create new collection service with multi-disk coordination
    pub async fn new(storage_config: StorageConfig) -> Result<Self> {
        // Create filesystem factory with proper config from storage_config
        let fs_config = crate::storage::persistence::filesystem::FilesystemConfig {
            default_fs: Some(storage_config.metadata_url.clone()),
            local: None,
            global_options: Default::default(),
            auth_config: None,
            performance_config: Default::default(),
            scheme_mapping: Default::default(),
        };

        let filesystem_factory = Arc::new(
            FilesystemFactory::create(fs_config)
                .await
                .context("Failed to initialize filesystem factory")?,
        );

        // TD-TIER-1 SC3-2: open the reservation pools declared in
        // `[storage.reservation_pools]` (validated at config load). Empty
        // list ⇒ None ⇒ every reservation seam is inert. A pool another
        // process exclusively owns fails construction — an operator wants
        // that at startup, not at first PERFORMANCE admission.
        let reservations =
            crate::services::collection::reservation::ReservationRegistry::open_from_config(
                &storage_config.reservation_pools,
            )
            .await
            .context("TD-TIER-1 SC3: reservation pool startup failed")?;

        let service = Self {
            filesystem_factory,
            index_config_cache: Arc::new(dashmap::DashMap::new()),
            storage_config,
            reservations,
            catalog_manager: None,
            syscat_cache: None,    // Built in `with_catalog_manager`.
            syscat_warm_dir: None, // Set via `with_syscat_warm_dir` / env.
            write_log: std::sync::OnceLock::new(),
            tenant_manager: None, // Will be set via with_tenant_manager()
            rbac_enforcer: None,  // Will be set via with_rbac_enforcer()
            tenant_mode: proximadb_tenant::TenantDeploymentMode::single_tenant_default(),
            #[cfg(feature = "experimental-turboquant")]
            turboquant_registry: None, // Will be set via with_turboquant_registry()
        };
        // TD-TIER-1 SC4-4: the restart backfill runs when the SST engine
        // registers the process store (`sst/core.rs`), not here — grants are
        // restored before the store exists (review S4).
        Ok(service)
    }

    /// TD-TIER-1 SC4-3: report a PERFORMANCE collection's live grant on its
    /// status — reserved bytes from the ledger, resident and covered bytes
    /// from the registered process store. Only the collection GET operation
    /// (REST v2 and gRPC v2) calls this, through
    /// `CollectionPort::enrich_collection_status` — never `get_collection`,
    /// which every search resolves through (review B1). Non-PERFORMANCE
    /// collections and an inert registry return immediately.
    pub async fn overlay_live_residency(&self, collection: &mut Collection) {
        let Some(registry) = &self.reservations else {
            return;
        };
        let Some(config) = collection.config.as_ref() else {
            return;
        };
        if crate::services::collection::storage_class::storage_class_or_balanced(config)
            != crate::proto::proximadb_v1::StorageClass::Performance
        {
            return;
        }
        let Some(grant) = registry.live_grant_for_collection(&collection.id).await else {
            let released = registry
                .latest_released_grant_for_collection(&collection.id)
                .await;
            let base = collection.storage_class_status.take().unwrap_or_else(|| {
                crate::services::collection::storage_class::storage_class_status(config)
            });
            collection.storage_class_status = Some(
                crate::services::collection::storage_class::with_absent_grant(
                    base,
                    released.as_ref(),
                ),
            );
            return;
        };
        let (resident, covered) = proximadb_cache::process_store()
            .map(|store| {
                (
                    store.group_resident_bytes(&grant.id),
                    store.covered_bytes(&grant.id),
                )
            })
            .unwrap_or((0, 0));
        // SC4-5: prove coverage of the committed segment set (one LIST per
        // segment root, on every status read — not the query path). A failed
        // proof reports DEGRADED with the cause and keeps the byte figures.
        let proof = match crate::storage::engines::sst::segment_io::prove_residency(
            &self.filesystem_factory,
            &grant.residency_prefixes,
        )
        .await
        {
            Ok(proof) => proof,
            Err(error) => {
                warn!(
                    "TD-TIER-1 SC4: residency proof for {} failed: {error}",
                    collection.id
                );
                let base = collection.storage_class_status.take().unwrap_or_else(|| {
                    crate::services::collection::storage_class::storage_class_status(config)
                });
                collection.storage_class_status = Some(
                    crate::services::collection::storage_class::with_failed_proof(
                        base,
                        grant.bytes,
                        resident,
                        covered,
                        &error.to_string(),
                    ),
                );
                return;
            }
        };
        // Review S4 / S-1: the proven profile is the SST PAX scan — AXIS-routed
        // collections (non-empty index_configs) and other engines (whose
        // readers and object kinds the proof does not count) are outside it.
        let in_profile = crate::services::collection::storage_class::in_ready_profile(config);
        let base = collection.storage_class_status.take().unwrap_or_else(|| {
            crate::services::collection::storage_class::storage_class_status(config)
        });
        collection.storage_class_status = Some(
            crate::services::collection::storage_class::with_residency_proof(
                base,
                grant.bytes,
                resident,
                covered,
                in_profile,
                &proof,
            ),
        );
    }

    /// TD-TIER-1 SC3-2: the shared reservation registry, when pools are
    /// declared. The metering cadence ticks it (release tails + accrual).
    pub fn reservations(
        &self,
    ) -> Option<&Arc<crate::services::collection::reservation::ReservationRegistry>> {
        self.reservations.as_ref()
    }

    /// Give the service the log manager of this server, so a drop can remove the log of the
    /// collection it drops (TD-FLUSH-8). The first one given is kept.
    pub(crate) fn attach_write_log(
        &self,
        log: Arc<crate::storage::persistence::write_ahead_log::WriteAheadLogManager>,
    ) {
        let _ = self.write_log.set(log);
    }

    /// Attach a TurboQuant store registry (Phase P — Quantization Trait
    /// Convergence Plan). When set, `create_collection` with
    /// `enable_turboquant=true` registers the per-collection store
    /// immediately via `registry.get_or_create(...)`. Mirrors the
    /// `with_catalog_manager` pattern below.
    ///
    /// Production wiring: `SharedServices::new` hoists the registry
    /// construction (Phase P Site 2) and threads the same `Arc<dyn>`
    /// instance through here. Sharing one `Arc` means create-time
    /// registrations land in the same map the boot-time hydration loop
    /// populates.
    #[cfg(feature = "experimental-turboquant")]
    pub fn with_turboquant_registry(
        mut self,
        registry: Arc<
            dyn crate::compute::quantization::turboquant_store_registry::TurboQuantStoreRegistry,
        >,
    ) -> Self {
        self.turboquant_registry = Some(registry);
        self
    }

    /// Attach the shared xCatalog manager.
    ///
    /// During migration, xCatalog is the lifecycle metadata authority when configured while the
    /// legacy metadata backend is kept in sync for storage-engine callers that still read it.
    pub fn with_catalog_manager(mut self, catalog_manager: Arc<CatalogManager>) -> Self {
        // Build the hot read cache over a catalog-manager-only inner source (no
        // `Arc` cycle back to this service). Usage is gated at read time on
        // single-tenant mode without a tenant manager and a name key.
        let canonical: Arc<dyn crate::catalog::syscat_cache::CatalogMetadataSource> =
            Arc::new(CatalogAssetSource {
                catalog_manager: catalog_manager.clone(),
            });

        // TD-SC-2b: insert the on-disk warm tier between hot and canonical when a
        // cache dir is configured (explicit builder, else `PROXIMADB_SYSCAT_WARM_DIR`).
        // Unset ⇒ hot → canonical, unchanged. The warm tier is corpus-version
        // stamped, so it stays coherent with no write-path coupling.
        let warm_dir = self.syscat_warm_dir.clone().or_else(|| {
            std::env::var("PROXIMADB_SYSCAT_WARM_DIR")
                .ok()
                .filter(|dir| !dir.is_empty())
                .map(std::path::PathBuf::from)
        });
        let inner: Arc<dyn crate::catalog::syscat_cache::CatalogMetadataSource> = match warm_dir {
            Some(dir) => Arc::new(crate::catalog::syscat_warm::WarmDiskStore::new(
                dir, canonical,
            )),
            None => canonical,
        };

        self.syscat_cache = Some(Arc::new(
            crate::catalog::syscat_cache::HotSysCatCache::with_defaults(
                SYSCAT_CACHE_POOL_BYTES,
                inner,
            ),
        ));
        self.catalog_manager = Some(catalog_manager);
        self
    }

    /// ADR-035 D2 / TD-SC-2b: enable the on-disk warm tier rooted at `dir`. Call
    /// **before** [`with_catalog_manager`](Self::with_catalog_manager) (which
    /// builds the cache). Production wires this from `PROXIMADB_SYSCAT_WARM_DIR`;
    /// the explicit builder keeps it testable without mutating process env.
    pub fn with_syscat_warm_dir(mut self, dir: std::path::PathBuf) -> Self {
        self.syscat_warm_dir = Some(dir);
        self
    }

    /// Set tenant manager for multi-tenant support
    pub fn with_tenant_manager(
        mut self,
        tenant_manager: Arc<crate::storage::tenant::TenantManager>,
    ) -> Self {
        self.tenant_manager = Some(tenant_manager);
        self
    }

    /// Set RBAC enforcer for permission validation
    pub fn with_rbac_enforcer(
        mut self,
        rbac_enforcer: Arc<crate::storage::tenant::EnhancedRBACManager>,
    ) -> Self {
        self.rbac_enforcer = Some(rbac_enforcer);
        self
    }

    /// Get storage configuration
    ///
    /// Returns the storage configuration for accessing storage locations.
    /// Used by Arrow Flight service to find .arrow files.
    pub fn storage_config(&self) -> &StorageConfig {
        &self.storage_config
    }

    /// Access the shared filesystem factory (for unified drop retirement paths).
    pub fn filesystem_factory(
        &self,
    ) -> Arc<crate::storage::persistence::filesystem::FilesystemFactory> {
        Arc::clone(&self.filesystem_factory)
    }

    /// Returns `true` if multi-tenant mode is enabled (a tenant manager is configured).
    pub fn multi_tenant_enabled(&self) -> bool {
        self.tenant_manager.is_some()
    }

    /// Publish the server's request-tenant mode (TD-METERDIR-1 step 14). On a
    /// multi-tenant server a collection created for a request that learned no
    /// tenant is refused; see [`Self::create_collection_for_request`]. The
    /// name matches the builder pgwire, Arrow Flight and the REST extractor use.
    pub fn with_tenant_deployment_mode(
        mut self,
        mode: proximadb_tenant::TenantDeploymentMode,
    ) -> Self {
        self.tenant_mode = mode;
        self
    }

    /// The server's request-tenant mode this service creates under.
    pub fn tenant_deployment_mode(&self) -> &proximadb_tenant::TenantDeploymentMode {
        &self.tenant_mode
    }

    /// Load tenant context for the given tenant ID.
    ///
    /// Returns `Ok(None)` when multi-tenant mode is disabled.
    /// Returns an error if the tenant ID is missing or the tenant is not found.
    pub fn load_tenant_context(
        &self,
        tenant_id: Option<&str>,
    ) -> Result<Option<crate::storage::tenant::TenantContext>> {
        match &self.tenant_manager {
            Some(tenant_manager) => {
                let tenant_id = tenant_id
                    .map(str::trim)
                    .filter(|tenant_id| !tenant_id.is_empty())
                    .ok_or_else(|| {
                        anyhow::anyhow!("Tenant context is required for this operation")
                    })?;
                let tenant_ctx = tenant_manager
                    .get_tenant(tenant_id)
                    .with_context(|| format!("Tenant '{}' not found", tenant_id))?;
                Ok(Some(tenant_ctx))
            }
            None => Ok(None),
        }
    }

    /// Resolve the owning tenant for a collection.
    ///
    /// Thin alias over the canonical [`proximadb_tenant::tenant_id_of`] resolver
    /// (foundation tier) so service-internal callers keep a local name while the
    /// tag/owner precedence stays identical to the storage paths and network
    /// gates that share that one primitive.
    pub(crate) fn collection_tenant_id(collection: &Collection) -> Option<String> {
        proximadb_tenant::tenant_id_of(collection)
    }

    /// TD-COLLNAME-1: the catalog key of `collection`'s entry,
    /// `[owner, namespace…, name]` ([`proximadb_catalog::collection_keys`]).
    /// The owner is the one ownership rule's (an unattributed collection is
    /// the default tenant's); a collection recording conflicting owners has
    /// no key and is refused.
    fn collection_asset_identifier(
        collection: &Collection,
    ) -> Result<crate::catalog::TableIdentifier> {
        let config = collection
            .config
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("collection {} has no config", collection.id))?;
        let owner = proximadb_tenant::collection_owner(collection);
        let tenant = proximadb_catalog::collection_keys::owner_tenant(&owner).ok_or_else(|| {
            anyhow::anyhow!(
                "collection '{}' records conflicting owners {:?}; it has no catalog key",
                config.name,
                owner
            )
        })?;
        proximadb_catalog::collection_keys::validate_collection_tenant(tenant)?;
        anyhow::ensure!(
            proximadb_tenant::collection_entry_owner(
                config.owner.as_deref(),
                Some(&config.tags.join(",")),
            ) == owner,
            "owner signals for collection '{}' do not survive tag serialization",
            config.name
        );
        Ok(proximadb_catalog::collection_keys::collection_key(
            &config.name,
            tenant,
        ))
    }

    /// TD-SC-4 (S4): provision a tenant's bare-minimum system-catalog skeleton at
    /// signup (idempotent). A no-op when no catalog is configured, so it's
    /// safe to call unconditionally from any onboarding path. Delegates to the
    /// catalog-manager-only free function of the same name.
    pub async fn provision_tenant_system_catalog(&self, tenant: &str) -> Result<()> {
        let Some(catalog_manager) = &self.catalog_manager else {
            return Ok(());
        };
        provision_tenant_system_catalog(catalog_manager, tenant).await
    }

    /// Default corpus-version bucket for writes without a threaded tenant context
    /// (single-tenant / anonymous deployments). Reads of the same
    /// corpus-version-keyed caches use the same bucket, so invalidation stays
    /// consistent regardless of whether a tenant context is present.
    pub(crate) const DEFAULT_VERSION_TENANT: &str = crate::catalog::DEFAULT_CORPUS_VERSION_TENANT;

    /// The tenant id to key corpus-version (cache-invalidation) bumps by. Falls
    /// back to [`DEFAULT_VERSION_TENANT`](Self::DEFAULT_VERSION_TENANT) so the
    /// bump — and therefore cache invalidation — fires **unconditionally** on
    /// writes. Previously the bump was gated on a tenant context being present,
    /// so in single-tenant/anonymous deployments (the common case today) writes
    /// never bumped the version, leaving corpus-version-keyed caches stale.
    fn version_tenant(tenant_context: Option<&crate::storage::tenant::TenantContext>) -> &str {
        tenant_context
            .map(|ctx| ctx.tenant_id.as_str())
            .filter(|id| !id.is_empty())
            .unwrap_or(Self::DEFAULT_VERSION_TENANT)
    }

    /// Bump the corpus version of `name` for `tenant` and, when that is not the
    /// default bucket, also for the default bucket: the name-keyed collection
    /// cache ([`Self::collection`]) reads the default bucket, so a named
    /// tenant's create or delete must invalidate it too. Returns `tenant`'s
    /// new version.
    async fn bump_corpus_versions(tenant: &str, name: &str) -> u64 {
        let registry = crate::catalog::CorpusVersionRegistry::global();
        let version = registry.bump(tenant, name).await;
        if tenant != Self::DEFAULT_VERSION_TENANT {
            let _ = registry.bump(Self::DEFAULT_VERSION_TENANT, name).await;
        }
        // A system name has exactly two spellings in the default namespace.
        // Invalidate both even if the second tenant used the other spelling.
        if let Some(alias) = name.strip_prefix("default.").filter(|s| !s.contains('.')) {
            let _ = registry.bump(Self::DEFAULT_VERSION_TENANT, alias).await;
        } else if !name.contains('.') {
            let _ = registry
                .bump(Self::DEFAULT_VERSION_TENANT, &format!("default.{name}"))
                .await;
        }
        version
    }

    async fn count_tenant_collections(&self, tenant_id: &str) -> Result<usize> {
        Ok(self
            .list_collections()
            .await?
            .into_iter()
            .filter(|collection| {
                Self::collection_tenant_id(collection).as_deref() == Some(tenant_id)
            })
            .count())
    }

    async fn validate_tenant_collection_access(
        &self,
        collection_identifier: &str,
        tenant_ctx: &crate::storage::tenant::TenantContext,
    ) -> Result<Option<Collection>> {
        if let Some(ref tenant_manager) = self.tenant_manager
            && !tenant_manager.is_tenant_active(&tenant_ctx.tenant_id)
        {
            warn!(
                "🚨 Tenant '{}' is not active; denying access to collection '{}'",
                tenant_ctx.tenant_id, collection_identifier
            );
            return Ok(None);
        }

        let Some(collection) = self
            .resolve(
                proximadb_tenant::CollectionScope::Tenant(&tenant_ctx.tenant_id),
                collection_identifier,
            )
            .await?
        else {
            return Ok(None);
        };

        if self.rbac_enforcer.is_some() {
            debug!(
                "RBAC enforcer configured for tenant '{}', but collection service access checks still need user context wiring",
                tenant_ctx.tenant_id
            );
        }

        Ok(Some(collection))
    }

    /// Create a collection for a caller that learned no tenant.
    ///
    /// Allowed on a single-tenant server, where it creates exactly as before.
    /// Refused on a multi-tenant server: a request hands over its tenant
    /// through [`Self::create_collection_for_request`], or its tenant context
    /// through [`Self::create_collection_with_tenant_context`].
    pub async fn create_collection(
        &self,
        config: &crate::proto::proximadb_v1::CollectionConfig,
    ) -> Result<CollectionServiceResponse> {
        self.create_collection_for_request(config, proximadb_tenant::RequestTenant::Unresolved)
            .await
    }

    /// Resolve a collection for a request acting as `request_tenant`.
    ///
    /// `Some(tenant)` (a request; blank = the default tenant) returns the
    /// collection only when that tenant may resolve it under the one ownership
    /// rule (`proximadb_tenant::collection_visible_to`); otherwise `None`,
    /// exactly as for a collection that does not exist. `None` (no tenant)
    /// denies; internal lookups use [`Self::collection_internal`].
    pub async fn collection_for_tenant(
        &self,
        identifier: &str,
        request_tenant: Option<&str>,
    ) -> Result<Option<Collection>> {
        // No request tenant ⇒ deny. Internal lookups use `collection_internal`.
        let Some(tenant) = request_tenant else {
            return Ok(None);
        };
        let ctx = self.request_tenant_context(Some(tenant))?;
        self.get_collection_with_tenant_context(identifier, ctx.as_ref())
            .await
    }

    /// The tenant context a request acting as `request_tenant` resolves
    /// collections in: the managed context when a TenantManager is wired,
    /// else a context for the tenant itself. `None` tenant ⇒ `None` (deny).
    pub fn request_tenant_context(
        &self,
        request_tenant: Option<&str>,
    ) -> Result<Option<crate::storage::tenant::TenantContext>> {
        let Some(tenant) = request_tenant else {
            return Ok(None);
        };
        Ok(Some(
            self.load_tenant_context(Some(tenant))?.unwrap_or_else(|| {
                crate::storage::tenant::TenantContext::for_tenant_id(
                    proximadb_tenant::resolve_request_tenant(Some(tenant)),
                )
            }),
        ))
    }

    /// Record `tenant` as the owner of a collection that has no recorded owner,
    /// through the same catalog write as `update_collection`. Never re-assigns
    /// a collection that already records an owner (or conflicting owners).
    /// Returns whether an owner was written.
    pub async fn assign_owner_if_unattributed(
        &self,
        identifier: &str,
        tenant: &str,
    ) -> Result<bool> {
        // Serialized with `update_collection` so the read and the write see
        // the same record (no lost owner, no lost update). TD-COLLNAME-1
        // (review F4): an unattributed collection lives at the DEFAULT
        // tenant's key, so the backfill resolves THERE — a system-wide name
        // lookup would refuse once another tenant holds the same name.
        let _rmw = COLLECTION_CONFIG_RMW.lock().await;
        let Some(mut record) = self
            .resolve(
                proximadb_tenant::CollectionScope::Tenant(proximadb_tenant::DEFAULT_TENANT),
                identifier,
            )
            .await?
        else {
            return Ok(false);
        };
        if proximadb_tenant::collection_owner(&record)
            != proximadb_tenant::CollectionOwner::Unattributed
        {
            return Ok(false);
        }
        let Some(catalog_manager) = &self.catalog_manager else {
            return Ok(false);
        };
        let catalog = catalog_manager.default_catalog().await?;
        let from = Self::collection_asset_identifier(&record)?;
        let Some(config) = record.config.as_mut() else {
            return Ok(false);
        };
        proximadb_tenant::stamp_collection_owner(config, tenant);
        let name = config.name.clone();
        // TD-COLLNAME-1: the entry is keyed by its owner, so a new owner moves
        // it to that tenant's key. A tenant that already holds the name keeps
        // its own collection; this one stays the default tenant's.
        let to = Self::collection_asset_identifier(&record)?;
        // Check for a taken key first, then publish the key and new owner
        // together. The catalog rechecks the destination under its lock.
        if to != from && catalog.table_exists(&to).await? {
            warn!(collection = %record.id, tenant = %tenant,
                "owner not assigned: the tenant already holds a collection named '{}'", name);
            return Ok(false);
        }
        if !self
            .write_owner_metadata_in_place(&record, &from, &to)
            .await
            .context("Failed to record collection owner")?
        {
            return Ok(false);
        }
        let _ = Self::bump_corpus_versions(tenant, &name).await;
        Ok(true)
    }

    /// Write `record`'s owner metadata (the `owner` and `tags` properties) onto
    /// its existing catalog entry and change nothing else: columns, layouts,
    /// identity and every other property stay as they are. Only an entry that
    /// records exactly this collection is touched. Returns whether it wrote.
    async fn write_owner_metadata_in_place(
        &self,
        record: &Collection,
        identifier: &crate::catalog::TableIdentifier,
        to: &crate::catalog::TableIdentifier,
    ) -> Result<bool> {
        let (Some(catalog_manager), Some(config)) = (&self.catalog_manager, record.config.as_ref())
        else {
            return Ok(false);
        };
        let catalog = catalog_manager.default_catalog().await?;
        if !catalog.table_exists(identifier).await? {
            return Ok(false);
        }
        let mut schema = catalog.get_table(identifier).await?;
        if schema.properties.get("collection.id") != Some(&record.id) {
            return Ok(false);
        }
        match &config.owner {
            Some(owner) => {
                schema.properties.insert("owner".to_string(), owner.clone());
            }
            None => {
                schema.properties.remove("owner");
            }
        }
        if config.tags.is_empty() {
            schema.properties.remove("tags");
        } else {
            schema
                .properties
                .insert("tags".to_string(), config.tags.join(","));
        }
        // The full config is also recorded as JSON (the reader restores it from
        // there); carry the same two fields into it and nothing else.
        if let Some(json) = schema.properties.get("collection.config_json")
            && let Ok(mut full) =
                serde_json::from_str::<crate::proto::proximadb_v1::CollectionConfig>(json)
        {
            full.owner = config.owner.clone();
            full.tags = config.tags.clone();
            schema.properties.insert(
                "collection.config_json".to_string(),
                serde_json::to_string(&full).context("serializing collection config")?,
            );
        }
        // TD-CATREPLACE-1: replace in place — no drop window (this path used
        // the drop+create pattern this TD retires).
        Self::replace_collection_schema(catalog.as_ref(), identifier, to, schema).await?;
        Ok(true)
    }

    /// Record that the owner backfill could not attribute a collection (it stays
    /// owned by the default tenant): adds `marker` to its tags unless it
    /// meanwhile gained an owner. Same catalog write and lock as
    /// [`Self::assign_owner_if_unattributed`].
    pub async fn mark_owner_unattributable(&self, identifier: &str, marker: &str) -> Result<()> {
        // Same default-tenant key rule as `assign_owner_if_unattributed`.
        let _rmw = COLLECTION_CONFIG_RMW.lock().await;
        let Some(mut record) = self
            .resolve(
                proximadb_tenant::CollectionScope::Tenant(proximadb_tenant::DEFAULT_TENANT),
                identifier,
            )
            .await?
        else {
            return Ok(());
        };
        if proximadb_tenant::collection_owner(&record)
            != proximadb_tenant::CollectionOwner::Unattributed
        {
            return Ok(());
        }
        let Some(config) = record.config.as_mut() else {
            return Ok(());
        };
        if config.tags.iter().any(|tag| tag == marker) {
            return Ok(());
        }
        config.tags.push(marker.to_string());
        let name = config.name.clone();
        let identifier = Self::collection_asset_identifier(&record)?;
        self.write_owner_metadata_in_place(&record, &identifier, &identifier)
            .await
            .context("Failed to record collection owner backfill outcome")?;
        let _ = Self::bump_corpus_versions(Self::DEFAULT_VERSION_TENANT, &name).await;
        Ok(())
    }

    /// Get collection with tenant validation
    pub async fn get_collection_with_tenant_context(
        &self,
        collection_name: &str,
        tenant_context: Option<&crate::storage::tenant::TenantContext>,
    ) -> Result<Option<crate::proto::proximadb_v1::Collection>> {
        // No tenant context ⇒ deny. Internal (system) lookups use
        // `collection_internal`.
        let Some(tenant_ctx) = tenant_context else {
            return Ok(None);
        };
        if self.tenant_manager.is_none() {
            return self
                .resolve(
                    proximadb_tenant::CollectionScope::Tenant(&tenant_ctx.tenant_id),
                    collection_name,
                )
                .await;
        }
        let collection = self
            .validate_tenant_collection_access(collection_name, tenant_ctx)
            .await?;
        if collection.is_some() {
            debug!(
                "✅ Tenant ownership validation passed for collection access: tenant={}, collection={}",
                tenant_ctx.tenant_id, collection_name
            );
        }
        Ok(collection)
    }

    /// Whether `identifier` has the shape of a collection object id: the
    /// decimal id (ADR-031) or a legacy UUID. Anything else is a name.
    pub(crate) fn is_object_id(identifier: &str) -> bool {
        identifier.parse::<u64>().is_ok() || uuid::Uuid::parse_str(identifier).is_ok()
    }

    /// Internal (system) lookup, narrow by construction (TD-COLLNAME-1 PR-2):
    /// for background flush, compaction, recovery, the owner backfill and the
    /// single-process embedded library. An id resolves to its collection whoever
    /// owns it. A NAME resolves in the default tenant only, never system-wide:
    /// internal work that carries a name runs where every collection is the
    /// default tenant's, and on a multi-tenant server a named tenant's
    /// collection is invisible here — "not found", fail closed — where a
    /// system-wide scan picked the one holder and refused on two. Request paths
    /// resolve through `collection_for_tenant` / `resolve(Tenant(..))`.
    pub async fn collection_internal(&self, identifier: &str) -> Result<Option<Collection>> {
        if Self::is_object_id(identifier)
            && let Some(collection) = self.resolve_by_id(identifier).await?
        {
            return Ok(Some(collection));
        }
        self.resolve(
            proximadb_tenant::CollectionScope::Tenant(proximadb_tenant::DEFAULT_TENANT),
            identifier,
        )
        .await
    }

    /// Resolve a collection by its object id alone: whoever owns it, and never
    /// a collection that merely carries the id as its name.
    pub async fn resolve_by_id(&self, id: &str) -> Result<Option<Collection>> {
        let Some(catalog_manager) = &self.catalog_manager else {
            return Ok(None);
        };
        read_collection_asset_by_id(catalog_manager, id).await
    }

    /// List all collections, filtered to the given tenant context if multi-tenant mode is active.
    pub async fn list_collections_with_tenant_context(
        &self,
        tenant_context: Option<&crate::storage::tenant::TenantContext>,
    ) -> Result<Vec<Collection>> {
        let collections = self.list_collections().await?;

        // No tenant context ⇒ deny (an empty listing).
        let Some(tenant_ctx) = tenant_context else {
            return Ok(Vec::new());
        };
        if self.tenant_manager.is_none() {
            return Ok(collections
                .into_iter()
                .filter(|collection| {
                    proximadb_tenant::collection_visible_to(collection, Some(&tenant_ctx.tenant_id))
                })
                .collect());
        }
        {
            if let Some(ref tenant_manager) = self.tenant_manager
                && !tenant_manager.is_tenant_active(&tenant_ctx.tenant_id)
            {
                warn!(
                    "🚨 Tenant '{}' is not active; returning empty collection list",
                    tenant_ctx.tenant_id
                );
                return Ok(Vec::new());
            }

            Ok(collections
                .into_iter()
                .filter(|collection| {
                    proximadb_tenant::collection_visible_to(collection, Some(&tenant_ctx.tenant_id))
                })
                .collect())
        }
    }

    /// Delete collection with tenant validation
    pub async fn delete_collection_with_tenant_context(
        &self,
        collection_name: &str,
        tenant_context: Option<&crate::storage::tenant::TenantContext>,
    ) -> Result<CollectionServiceResponse> {
        debug!("🗑️ Deleting collection: {}", collection_name);

        // Resolve within the request tenant (no context ⇒ deny). A collection
        // this tenant may not resolve is answered exactly like a missing one,
        // and nothing is touched.
        let Some(target) = self
            .get_collection_with_tenant_context(collection_name, tenant_context)
            .await?
        else {
            return Ok(CollectionServiceResponse {
                success: false,
                collection: None,
                storage_path: None,
                error_code: Some("COLLECTION_NOT_FOUND".to_string()),
                processing_time_us: 0,
            });
        };

        // TD-COLLNAME-1 (review F1): act on the record the tenant scoping
        // resolved, never re-resolve the name system-wide — with two tenants
        // holding the name, a system lookup by name refuses and this tenant's
        // own delete would fail. Pass the request tenant + requested name so
        // cache invalidation and reservation release execute inside the
        // detached drop task (TD-OBJSTORE-7: client disconnect cannot skip them).
        let request_tenant = Self::version_tenant(tenant_context);
        let response = self
            .delete_resolved_collection_for_request(
                collection_name,
                Some(target.clone()),
                Some(request_tenant),
            )
            .await?;

        Ok(response)
    }

    /// Idempotent get-or-create by name for the document canonical-vector route (ADR-055
    /// P-Provision): build a minimal `CollectionConfig` and create it, treating an already-existing
    /// collection as success. `dimension == 0` ⇒ a vectorless (pure-document) collection. The v1
    /// `CollectionConfig`/`StorageEngine` construction lives HERE (where those types are already in
    /// scope) so callers (e.g. `RecordOpsService::ensure_collection`) stay v1-proto-free (TD-123).
    pub async fn get_or_create_by_name(
        &self,
        name: &str,
        dimension: u32,
        _tenant_context: Option<&crate::storage::tenant::TenantContext>,
        request_tenant: proximadb_tenant::RequestTenant<'_>,
        promote_keys: &[String],
    ) -> Result<()> {
        // P-Shred follow-up (ADR-055): declared hot keys become filterable columns (typed, id >= 100
        // in the catalog schema), which `catalog_schema_from_collection` then registers as
        // props-auto-promotion `promoted_keys` for document collections — so those props shred into
        // typed user-columns at flush. Default type Text/String; the shred writer coerces per value.
        let filterable_columns = promote_keys
            .iter()
            .filter(|k| !k.is_empty())
            .map(|k| crate::proto::proximadb_v1::FilterableColumnSpec {
                name: k.clone(),
                indexed: true,
                supports_range: true,
                ..Default::default()
            })
            .collect();
        let mut config = CollectionConfig {
            name: name.to_string(),
            dimension,
            storage_engine: Some(StorageEngine::Sst as i32),
            enable_proxima_record: Some(true),
            filterable_columns,
            ..Default::default()
        };
        // Record the requesting tenant as owner.
        if let Some(tenant) = request_tenant.named() {
            proximadb_tenant::stamp_collection_owner(&mut config, tenant);
        }
        let resp = self
            .create_collection_for_request(&config, request_tenant)
            .await?;
        if resp.success || resp.error_code.as_deref() == Some("COLLECTION_EXISTS") {
            Ok(())
        } else {
            Err(anyhow::anyhow!(
                "get_or_create_by_name '{}' failed: {:?}",
                name,
                resp.error_code
            ))
        }
    }

    /// Create a collection for `request_tenant`: the entry every collection
    /// creation goes through (TD-METERDIR-1 step 14).
    ///
    /// A named tenant is recorded as the collection's owner. The default
    /// tenant's collection is created with no owner, as before. A request that
    /// learned no tenant is refused on a multi-tenant server with
    /// [`proximadb_tenant::OwnerlessCreateRefused`]; a single-tenant server
    /// creates it as it always did.
    pub async fn create_collection_for_request(
        &self,
        config: &crate::proto::proximadb_v1::CollectionConfig,
        request_tenant: proximadb_tenant::RequestTenant<'_>,
    ) -> Result<CollectionServiceResponse> {
        let tenant_context = match request_tenant.named() {
            Some(tenant) => self.load_tenant_context(Some(tenant))?,
            None => None,
        };
        self.create_collection_inner(config, request_tenant, tenant_context.as_ref())
            .await
    }

    /// Create a collection in a tenant context. The context is the request's
    /// tenant and travels to the create unchanged; without one the request
    /// learned none, which a multi-tenant server refuses (see
    /// [`Self::create_collection_for_request`]).
    pub async fn create_collection_with_tenant_context(
        &self,
        config: &crate::proto::proximadb_v1::CollectionConfig,
        tenant_context: Option<&crate::storage::tenant::TenantContext>,
    ) -> Result<CollectionServiceResponse> {
        let request_tenant = match tenant_context {
            Some(context) => proximadb_tenant::RequestTenant::Named(context.tenant_id.as_str()),
            None => proximadb_tenant::RequestTenant::Unresolved,
        };
        self.create_collection_inner(config, request_tenant, tenant_context)
            .await
    }

    /// Keep the request identity even when no TenantManager supplies a context.
    async fn create_collection_inner(
        &self,
        config: &crate::proto::proximadb_v1::CollectionConfig,
        request_tenant: proximadb_tenant::RequestTenant<'_>,
        tenant_context: Option<&crate::storage::tenant::TenantContext>,
    ) -> Result<CollectionServiceResponse> {
        request_tenant
            .require_resolved(&self.tenant_mode, &format!("collection '{}'", config.name))?;
        debug!(
            "🆕 Creating collection: {} with distance_metric={:?}",
            config.name, config.distance_metric
        );
        let start_time = std::time::Instant::now();

        if let Some(ref tenant_manager) = self.tenant_manager {
            let Some(tenant_ctx) = tenant_context else {
                return Ok(CollectionServiceResponse::error(
                    "TENANT_CONTEXT_REQUIRED: tenant context is required when multi-tenant mode is enabled".to_string(),
                    start_time.elapsed().as_micros() as i64,
                ));
            };

            if !tenant_manager.is_tenant_active(&tenant_ctx.tenant_id) {
                return Ok(CollectionServiceResponse::error(
                    format!(
                        "TENANT_INACTIVE: tenant {} is not active",
                        tenant_ctx.tenant_id
                    ),
                    start_time.elapsed().as_micros() as i64,
                ));
            }

            let tenant_collection_count =
                self.count_tenant_collections(&tenant_ctx.tenant_id).await?;
            let tenant_limit = tenant_ctx.resource_limits.max_collections as usize;

            if tenant_collection_count >= tenant_limit {
                return Ok(CollectionServiceResponse::error(
                    format!(
                        "TENANT_COLLECTION_LIMIT_EXCEEDED: tenant {} has reached its collection limit ({})",
                        tenant_ctx.tenant_id, tenant_limit
                    ),
                    start_time.elapsed().as_micros() as i64,
                ));
            }

            if self.rbac_enforcer.is_some() {
                debug!(
                    "RBAC enforcer configured for tenant '{}', but collection creation checks still need user context wiring",
                    tenant_ctx.tenant_id
                );
            }

            debug!(
                "✅ Tenant validation passed for collection creation: tenant={}, existing_collections={}, limit={}",
                tenant_ctx.tenant_id, tenant_collection_count, tenant_limit
            );
        }

        let mut enriched_config = config.clone();

        // TD-TIER-1 SC1: validate the desired storage class at admission on
        // every facade path (REST strings are pre-parsed by the facade; gRPC /
        // Flight / SQL reach here with the raw enum number, which prost
        // preserves intact). Unknown ⇒ error; absent/UNSPECIFIED ⇒ balanced,
        // persisted explicitly below so reads echo one vocabulary.
        let resolved_storage_class =
            crate::services::collection::storage_class::validate_storage_class_raw(
                enriched_config.storage_class,
            )?;

        // Persist an explicit default metric so every downstream subsystem
        // sees the same collection semantics instead of applying its own fallback.
        let resolved_distance_metric = enriched_config
            .distance_metric
            .and_then(|metric| crate::proto::proximadb_v1::DistanceMetric::try_from(metric).ok())
            .filter(|metric| *metric != crate::proto::proximadb_v1::DistanceMetric::Unspecified)
            .unwrap_or(crate::proto::proximadb_v1::DistanceMetric::Cosine);
        enriched_config.distance_metric = Some(resolved_distance_metric as i32);

        // Heuristic engine routing: collections that don't pin a
        // storage_engine fall through to the rules in
        // crate::services::collection::engine_selector. Vector
        // collections with neither an index nor quantization land on
        // HELIX (Hilbert-sorted blocks → usable recall without an
        // external index); everything else stays on SST. Caller-pinned
        // engine choices are passed through untouched.
        let (selected_engine, selection_reason) =
            crate::services::collection::engine_selector::infer_storage_engine(&enriched_config);
        // TD-VIPER-1 (ADR-093): reject NEW VIPER selections at creation.
        // Since S3 the engine implementation is deleted outright (pre-GA
        // clean break); the gate stays as the fail-closed boundary for the
        // retained wire value.
        if selected_engine == crate::proto::proximadb_v1::StorageEngine::Viper {
            return Err(anyhow::anyhow!(
                "VIPER was removed (ADR-093 S3) and can no longer be selected for new \
                 collections: use SST (default), NOVA (columnar analytics), HELIX, or the \
                 DataFusion/Parquet path for warehouse-shaped analytics"
            ));
        }
        // Fail loud at creation, not silently at first read/flush: MMAP/Hybrid
        // (unimplemented) and any experimental engine selected without its
        // cargo feature would otherwise report `success: true` here and only
        // surface as a background flush warning or a first-read error.
        // `create_from_proto_async` is the same stateless, cheap constructor
        // the read path (`resolver.rs`) calls on every first access; discard
        // the instance, we only need its constructability as a precondition.
        crate::storage::engines::factory::StorageFormatFactory::create_from_proto_async(
            selected_engine,
        )
        .await
        .map_err(|error| {
            anyhow::anyhow!("storage engine {selected_engine:?} is unavailable: {error:#}")
        })?;
        let previous_engine_field = enriched_config.storage_engine;
        enriched_config.storage_engine = Some(selected_engine as i32);
        // Persist the RESOLVED class (absent/UNSPECIFIED ⇒ BALANCED) so every
        // read path and the catalog round-trip see one vocabulary; pre-SC1
        // records keep their absent field and resolve balanced on read.
        enriched_config.storage_class = Some(resolved_storage_class as i32);
        tracing::info!(
            target: "collection.engine_selector",
            collection = %enriched_config.name,
            chosen_engine = ?selected_engine,
            reason = selection_reason,
            previous_field = ?previous_engine_field,
            dimension = enriched_config.dimension,
            has_index = !enriched_config.index_configs.is_empty(),
            has_quantization = enriched_config
                .quantization
                .as_ref()
                .and_then(|q| q.enabled)
                .unwrap_or(false),
            "auto-selected storage engine"
        );

        // Recall-target advisor wiring: when the caller asked for a
        // specific recall (via a `recall_target:<f32>` tag), invoke
        // the algorithm-agnostic advisor. The selector picks HNSW
        // vs IVF based on declared budgets (max_memory_mb,
        // max_query_latency_ms) and sizes the chosen algorithm's
        // params; results are stamped into the matching IndexConfig.
        // See crate::services::collection::recall_target for the
        // parse + apply contract.
        if let Some(recall_target) =
            crate::services::collection::recall_target::parse_recall_target(&enriched_config)
        {
            // The advisor sizes AXIS HNSW/IVF params — skipped in a PAX-exact-scan
            // (`axis` off) build; the recall_target tag is still parsed above so the
            // rest of collection-create is unaffected.
            #[cfg(feature = "axis")]
            {
                let applied = crate::services::collection::recall_target::apply_advisor_to_indexes(
                    &mut enriched_config,
                    recall_target,
                );
                for advice in &applied {
                    tracing::info!(
                        target: "collection.recall_target",
                        collection = %enriched_config.name,
                        index = %advice.index_name,
                        recall_target = recall_target,
                        algorithm = %advice.output.kind.label(),
                        clamped_by_budget = advice.output.clamped_by_budget,
                        projected_recall = ?advice.output.projected_recall,
                        estimated_memory_mb = advice.output.estimated_memory_mb,
                        estimated_per_query_work = advice.output.estimated_per_query_work,
                        rationale = %advice.output.rationale,
                        "auto-sized index from recall_target"
                    );
                }
            }
            #[cfg(not(feature = "axis"))]
            {
                let _ = recall_target;
            }
        }

        // Resolve compression and storage configuration

        // Placement and billing must use the same identity. An owner field in
        // the supplied config is metadata, never evidence of a request tenant.
        let effective_tenant_id = proximadb_tenant::resolve_request_tenant(
            tenant_context
                .map(|ctx| ctx.tenant_id.as_str())
                .or_else(|| request_tenant.named()),
        );
        if request_tenant.named().is_some() {
            proximadb_tenant::stamp_collection_owner(&mut enriched_config, &effective_tenant_id);
        } else if request_tenant == proximadb_tenant::RequestTenant::Default
            || resolved_storage_class == crate::proto::proximadb_v1::StorageClass::Performance
        {
            // Anonymous direct creates historically carry metadata on ordinary
            // collections. Never retain an unverified owner on a reservation.
            proximadb_tenant::clear_collection_owner(&mut enriched_config);
        }
        if let Some(tenant_ctx) = tenant_context {
            enriched_config
                .tags
                .push(format!("created_at:{}", chrono::Utc::now().to_rfc3339()));
            debug!(
                "✅ Added tenant metadata to collection: tenant_id={}",
                tenant_ctx.tenant_id
            );
        }

        // Ensure storage_config exists and set compression within it
        if enriched_config.storage_config.is_none() {
            enriched_config.storage_config = Some(crate::proto::proximadb_v1::StorageConfig {
                ..Default::default()
            });
        }

        // Resolve compression within storage_config
        if let Some(ref mut storage_cfg) = enriched_config.storage_config {
            let resolved_compression = self.resolve_compression_config(
                None, // No existing compression config to resolve from
                enriched_config
                    .storage_engine
                    .unwrap_or(StorageEngine::Sst as i32),
            );
            if let Some(compression_config) = resolved_compression {
                storage_cfg.compression = Some(compression_config.algorithm);
            }
        }

        // Add default quantization configuration if not provided
        // Use smart defaults based on vector dimension for optimal performance
        if enriched_config.quantization.is_none() {
            use crate::compute::quantization::QuantizationSmartDefaults;

            match QuantizationSmartDefaults::generate_for_dimension(config.dimension as usize) {
                Ok(smart_config) => {
                    enriched_config.quantization = Some(smart_config);
                    info!(
                        "🧠 Generated smart quantization defaults for collection '{}' (dimension: {})",
                        config.name, config.dimension
                    );
                }
                Err(e) => {
                    warn!(
                        "⚠️ Failed to generate smart defaults, using fallback: {}",
                        e
                    );
                    // Fallback to simple default
                    enriched_config.quantization = Some(crate::proto::proximadb_v1::QuantizationConfig {
                        enabled: Some(true),
                        strategy: Some(crate::proto::proximadb_v1::quantization_config::Strategy::SmartDefaults as i32),
                        custom_levels: vec![],
                        enable_progressive_search: Some(true),
                        binary_filter_selectivity: Some(0.3),
                        int8_ranking_selectivity: Some(0.1),
                        pq_ranking_selectivity: Some(0.05),
                        training_sample_size: Some(10000),
                        quality_threshold: Some(0.95),
                        enable_adaptive_training: Some(true),
                        optimize_for_storage: Some(false),
                        optimize_for_memory: Some(false),
                        enable_simd_acceleration: Some(true),
                        // NEW: Direct quantization type enables
                        enable_binary: Some(true),
                        enable_int8: Some(true),
                        enable_pq: Some(true),
                        // Product Quantization specific settings
                        pq_segments: Some(8),
                        pq_bits: Some(8),
                        pq_codebooks: Some(0),
                        // Thresholds for progressive search
                        binary_threshold: Some(0.3),
                        int8_threshold: Some(0.1),
                        pq_threshold: Some(0.05),
                        enable_turboquant: Some(false),
                    });
                }
            }
        }

        // Phase N (opt-in plumbing) + Phase P (create-time register) —
        // Quantization Trait Convergence Plan. When the SDK / handler
        // sets `quantization.enable_turboquant = true`:
        //
        // 1. On `cfg(experimental-turboquant)` builds with a registry
        //    attached: call `registry.get_or_create(...)` so the
        //    per-collection TurboQuant store is registered NOW. The first
        //    search reaches the kernel instead of a silent full-precision
        //    fallback. Failures are logged but DO NOT abort collection
        //    creation (Phase O "log + continue" pattern — registry
        //    transient errors must not block the catalog write).
        // 2. On `cfg(experimental-turboquant)` builds without a registry
        //    (test fixtures + paths constructed via `CollectionService::new`
        //    without the builder): emit the Phase N structured event so
        //    operator dashboards still see the intent.
        // 3. On builds without the feature: emit a `warn!` so silent
        //    drops never go unnoticed.
        //
        // Defaults surfaced (per ADR-021 §"Authority mode"):
        //   - `bit_width = 4`
        //   - `calibration_mode = tq_plus`
        //   - `rotation_seed = derive_rotation_seed(&collection_name)` —
        //     same FNV-1a hash every other Phase-A→O surface uses, so
        //     the runtime store, the EXPLAIN payload, and any future
        //     catalog row all agree on the per-collection seed.
        let opt_in = enriched_config
            .quantization
            .as_ref()
            .and_then(|q| q.enable_turboquant)
            .unwrap_or(false);
        if opt_in {
            #[cfg(feature = "experimental-turboquant")]
            {
                use proximadb_quantization_types::CalibrationMode;
                let seed = proximadb_quantization_types::derive_rotation_seed(&config.name);
                let bit_width: u8 = 4;
                if let Some(registry) = &self.turboquant_registry {
                    match registry
                        .get_or_create(
                            &config.name,
                            config.dimension as usize,
                            bit_width,
                            CalibrationMode::TqPlus,
                            seed,
                        )
                        .await
                    {
                        Ok(_store) => {
                            tracing::info!(
                                target: "proximadb::turboquant::opt_in",
                                collection = %config.name,
                                bit_width,
                                calibration_mode = "tq_plus",
                                rotation_seed = format!("{:#x}", seed),
                                "Phase P opt-in: TurboQuant store registered for new collection",
                            );
                        }
                        Err(e) => {
                            // Log + continue. Collection-create must NOT
                            // fail just because the registry hit an
                            // error — boot-time hydration recovers on
                            // next restart, and the next search retries
                            // `get_or_create` lazily.
                            tracing::warn!(
                                target: "proximadb::turboquant::opt_in",
                                collection = %config.name,
                                error = %e,
                                "Phase P opt-in: get_or_create failed; collection will fall \
                                 back to full-precision scoring until next boot",
                            );
                        }
                    }
                } else {
                    // Registry not attached (test path). Keep the Phase
                    // N logging-only behavior so existing fixtures don't
                    // break — the operator-visible intent still surfaces.
                    tracing::info!(
                        target: "proximadb::turboquant::opt_in",
                        collection = %config.name,
                        bit_width,
                        calibration_mode = "tq_plus",
                        rotation_seed = format!("{:#x}", seed),
                        "Phase N opt-in (no registry attached): TurboQuant registered for collection",
                    );
                }
            }
            #[cfg(not(feature = "experimental-turboquant"))]
            {
                tracing::warn!(
                    collection = %config.name,
                    "Collection requested enable_turboquant=true but the server build \
                     does not have the `experimental-turboquant` feature enabled; \
                     opt-in is silently dropped",
                );
            }
        }

        if enriched_config.index_configs.is_empty() {
            info!(
                "📊 Collection '{}' created without an ANN index; exact/brute-force retrieval remains the default until indexes are explicitly configured",
                config.name
            );
        }

        // Validate compression algorithm is supported by the storage engine
        // SDK defines compression config in collection metadata and it drives datablock compression
        if let Some(ref storage_cfg) = enriched_config.storage_config {
            // storage_cfg.compression is i32 in proto v1, check if it's set
            if storage_cfg.compression.unwrap_or(0) != 0 {
                use crate::proto::proximadb_v1::CompressionAlgorithm;
                use crate::storage::engine_capabilities::EngineCapabilities;

                // Convert engine type to enum
                let engine = EngineCapabilities::engine_from_int(
                    config.storage_engine.unwrap_or(StorageEngine::Sst as i32),
                );

                // Try to convert compression algorithm from i32
                if let Ok(algorithm) =
                    CompressionAlgorithm::try_from(storage_cfg.compression.unwrap_or(0))
                {
                    if !EngineCapabilities::is_compression_supported(engine, algorithm) {
                        let engine_name = EngineCapabilities::get_engine_name(engine);
                        let unsupported =
                            EngineCapabilities::get_unsupported_compression_algorithms(engine);
                        return Ok(CollectionServiceResponse::error(
                            format!(
                                "UNSUPPORTED_COMPRESSION: Compression algorithm {:?} is not supported by {} engine. Unsupported algorithms: {:?}",
                                algorithm, engine_name, unsupported
                            ),
                            start_time.elapsed().as_micros() as i64,
                        ));
                    }
                } else {
                    return Ok(CollectionServiceResponse::error(
                        format!(
                            "INVALID_COMPRESSION: Invalid compression algorithm: {:?}",
                            storage_cfg.compression
                        ),
                        start_time.elapsed().as_micros() as i64,
                    ));
                }
            }
        }

        // Input validation
        if config.name.is_empty() {
            return Ok(CollectionServiceResponse::error(
                "INVALID_NAME: Collection name cannot be empty".to_string(),
                start_time.elapsed().as_micros() as i64,
            ));
        }

        // No artificial minimum name length. SQL/ANSI identifiers — and hence
        // relational tables created over pgwire (e.g. TPC-H `part`, `orders`,
        // `region`) — are routinely short. Name shape is validated elsewhere
        // (CollectionNameValidator: non-empty, valid pattern, not reserved); a
        // length floor here only blocked legitimate short table names.

        if config.dimension == 0 || config.dimension > 1_000_000 {
            return Ok(CollectionServiceResponse::error(
                "INVALID_DIMENSION: Invalid dimension: must be between 1 and 1,000,000".to_string(),
                start_time.elapsed().as_micros() as i64,
            ));
        }

        // Validate quantization configuration
        if let Some(quant_config) = &enriched_config.quantization
            && quant_config.enabled.unwrap_or(false)
        {
            info!(
                "⚠️ Collection '{}' has quantization enabled. All vectors MUST have unique IDs for tracking quantized representations",
                config.name
            );
            // Note: We don't fail here, but log a warning. The actual validation happens during insert
            // This allows collections to be created with quantization enabled, but enforces IDs at insert time
        }

        // TD-COLLNAME-1: a name is unique within its owning tenant only. The
        // same tenant holding it is a conflict; another tenant's collection of
        // that name is invisible here and does not stand in the way.
        // Use the same owner and tag checks as updates and backfill before
        // allocating storage or minting a catalog id.
        let key = match Self::collection_asset_identifier(&Collection {
            config: Some(enriched_config.clone()),
            ..Default::default()
        }) {
            Ok(key) => key,
            Err(error) => {
                return Ok(CollectionServiceResponse::error(
                    format!("INVALID_OWNER: {error}"),
                    start_time.elapsed().as_micros() as i64,
                ));
            }
        };
        let owner_tenant = key
            .namespace
            .first()
            .context("collection key has no tenant")?;
        if self
            .resolve(
                proximadb_tenant::CollectionScope::Tenant(owner_tenant),
                &config.name,
            )
            .await?
            .is_some()
        {
            return Ok(CollectionServiceResponse {
                success: false,
                collection: None,
                storage_path: None,
                error_code: Some("COLLECTION_EXISTS".to_string()),
                processing_time_us: start_time.elapsed().as_micros() as i64,
            });
        }

        // Create proto collection directly - no Avro conversion needed!
        // The collection id (and its typed identity) is minted below, after
        // admission and before any storage is built under it.
        // TD-COLLTIME-1: Collection.created_at/updated_at are Unix epoch
        // MILLISECONDS (documented on the proto field); this `now` feeds only
        // those two fields. Was timestamp_micros() — rendered as year 58784.
        let now = chrono::Utc::now().timestamp_millis();

        // Get storage location - use provided or pick randomly from config
        let base_location = if let Some(ref storage_config) = enriched_config.storage_config {
            if storage_config
                .storage_path
                .as_ref()
                .is_some_and(|p| !p.is_empty())
            {
                // User provided storage location
                storage_config.storage_path.clone().unwrap_or_default()
            } else {
                // Pick randomly from configured locations
                use rand::seq::SliceRandom;
                self.storage_config
                    .storage_locations
                    .choose(&mut rand::thread_rng())
                    .ok_or_else(|| anyhow::anyhow!("No storage locations configured"))?
                    .url
                    .clone()
            }
        } else {
            // Pick randomly from configured locations
            use rand::seq::SliceRandom;
            self.storage_config
                .storage_locations
                .choose(&mut rand::thread_rng())
                .ok_or_else(|| anyhow::anyhow!("No storage locations configured"))?
                .url
                .clone()
        };

        // TD-TIER-1 SC2: admission runs on the final RESOLVED placement — the
        // client's explicit storage_path, or the operator-CONFIGURED location
        // chosen above — plus the resolved engine and the requesting tenant,
        // and BEFORE any side effects (identity minting, directory creation).
        // A configured remote default is admissible; another tenant's explicit
        // prefix is not; anything not object-store-backed on the PAX path is
        // rejected with an actionable message, never silently degraded.
        crate::services::collection::storage_class::check_performance_admission(
            &enriched_config,
            selected_engine,
            &base_location,
            Some(&effective_tenant_id),
        )?;
        // TD-TIER-1 SC5: an explicit access tier is validated and needs a
        // tiered object store on the same resolved placement.
        crate::services::collection::storage_class::check_access_tier_admission(
            &enriched_config,
            &base_location,
        )?;
        // TD-TIER-1 SC6: an explicit pool must be configured (the registry's
        // ids; no pools configured ⇒ any explicit id is refused).
        let configured_pool_ids = self
            .reservations
            .as_ref()
            .map(|registry| registry.configured_pool_ids())
            .unwrap_or_default();
        crate::services::collection::storage_class::check_pool_admission(
            &enriched_config,
            &configured_pool_ids,
        )?;

        // ADR-031 Phase 4c: pre-mint the typed collection identity
        // `(account, namespace, collection)` BEFORE storage-dir creation, so the
        // DATA/WAL/index dirs are created at the typed account-rooted path
        // (`accounts/{base62}/…`) when `PROXIMADB_TYPED_PATHS=1` AND an account
        // is known. The same triple is threaded to `upsert_collection_catalog_asset`
        // so the persisted schema's `stable_namespace_id`/`stable_collection_id`
        // match the path (create_table→`mint_stable_identity` then preserves them
        // — idempotent, no double-mint). `None` when env OFF or no account → every
        // path is byte-identical legacy (mixed-read-safe per-collection).
        //
        // Use the validated catalog key even when there is no tenant manager.
        // The optional storage context need not contain the resolved owner.
        // ADR-0083 rev2 D3: the composite is ALWAYS minted (not env-gated) —
        // it is the sole collection identity. The PATH layout stays env-gated
        // (typed_paths_enabled), but the composite on StorageAssignment is
        // always Some so admission/flush/compaction can key on it.
        let (uuid, typed_identity) = self.mint_collection_identity(&key).await?;

        // TD-TIER-1 SC3-2: a PERFORMANCE create acquires its reservation from
        // the default pool before any collection-KEYED durable side effect
        // (directories, catalog upsert): a refused admission leaves the
        // request rejected with the old policy unchanged — the pool ledger is
        // the durable record of what was granted, keyed (tenant, collection
        // uuid). Use the same request tenant as placement admission. Kill-switch
        // and pool misconfiguration surface as actionable errors here, never a
        // silent zero-byte grant. Non-PERFORMANCE classes and an empty pool
        // list skip this seam entirely. If a later create step fails, the
        // compensation below releases the grant: a leaked grant would charge
        // capacity and accrue billing for a collection that never existed.
        // The tenant-scoped base every storage consumer reads: the storage
        // assignment records it, flush/compaction publish under it, the grant
        // protects it — and the create-time directories are built from it.
        let tenant_id = tenant_context.map(|ctx| ctx.tenant_id.as_str());
        let raw_tenant_base = match tenant_id {
            Some(tid) => StoragePath::tenant_root_path(&base_location, tid),
            None => base_location.clone(),
        };
        // TD-OBJSTORE-7: never place a collection leaf directly under a
        // user-supplied `storage_path` ending in `tenants`, where
        // `{base}/{collection_id}` could alias a tenant directory with that
        // numeric id. Isolate ProximaDB's leaf under `collections/`.
        let tenant_base_location =
            if proximadb_catalog::base_ends_with_tenants_segment(&raw_tenant_base) {
                format!("{}/collections", raw_tenant_base.trim_end_matches('/'))
            } else {
                raw_tenant_base
            };

        let mut reserved_grant =
            crate::services::collection::reservation::GrantCompensation::none();
        if crate::services::collection::storage_class::storage_class_or_balanced(&enriched_config)
            == crate::proto::proximadb_v1::StorageClass::Performance
            && let Some(registry) = &self.reservations
        {
            // SC4-2: the grant protects the collection's segment roots — built
            // from the same tenant-scoped base the storage assignment records
            // below, so the prefixes match what flush/compaction publish.
            let protect_prefixes = crate::services::collection::storage_class::residency_prefixes(
                &tenant_base_location,
                &uuid,
                typed_identity,
            );
            reserved_grant = crate::services::collection::reservation::GrantCompensation::reserve(
                registry,
                effective_tenant_id,
                uuid.clone(),
                chrono::Utc::now().timestamp(),
                &protect_prefixes,
                // TD-TIER-1 SC6: charge the collection's named pool when it
                // declared one (tier routing); else the armed default.
                enriched_config.pool_id.as_deref(),
            );
            reserved_grant
                .committed()
                .await
                .context("TD-TIER-1 SC3: PERFORMANCE admission refused")?;
        }
        // Compensating release for every early exit after a successful
        // reserve (review B1: the grant must not outlive a failed create). A
        // DROPPED create future (client disconnect) releases too: the guard's
        // Drop spawns the release (SC4-3 review S3); it is disarmed once the
        // catalog record — the collection's existence — is durable.
        macro_rules! compensate_reservation {
            () => {
                reserved_grant.release_now().await;
            };
        }

        // Create storage directories under the tenant-scoped base (typed or
        // legacy layout) — exactly where flush and compaction will publish.
        let _storage_created = match self
            .create_storage_directories(
                &tenant_base_location,
                &enriched_config.name,
                &uuid,
                tenant_id,
                crate::storage::trait_components::path_resolver::typed_path_identity(
                    typed_identity,
                ),
            )
            .await
        {
            Ok(created) => created,
            Err(e) => {
                compensate_reservation!();
                return Err(e.context("Failed to create storage directories"));
            }
        };

        // ADR-031 Phase 4d: when a typed identity was minted (env ON + account
        // known), carry the triple on the proto `StorageAssignment` so the
        // catalog-free engines can resolve the account-rooted read path
        // (`accounts/{acct}/{ns}/{coll}/…`) at read time — they have no catalog
        // access and can't mint it themselves. All three are Some together, or
        // all None (env OFF / no account → legacy byte-identical path).
        let (typed_account_id, typed_namespace_id, typed_collection_id) = match typed_identity {
            Some(id) => (
                Some(id.account_id),
                Some(id.namespace_id as u32),
                Some(id.collection_id),
            ),
            None => (None, None, None),
        };

        // Create proto collection with stats and storage assignment
        let proto_collection = Collection {
            storage_class_status: Some(
                crate::services::collection::storage_class::storage_class_status(&enriched_config),
            ),
            id: uuid.clone(),
            config: Some(enriched_config.clone()), // Use enriched config with compression
            stats: Some(crate::proto::proximadb_v1::CollectionStats {
                vector_count: 0,
                index_size_bytes: 0,
                data_size_bytes: 0,
            }),
            created_at: now,
            updated_at: now,
            storage_assignment: Some(crate::proto::proximadb_v1::StorageAssignment {
                primary_path: tenant_base_location.clone(),
                backup_paths: vec![],
                engine: enriched_config
                    .storage_engine
                    .unwrap_or(StorageEngine::Sst as i32),
                engine_config: std::collections::HashMap::new(),
                base_location: tenant_base_location.clone(), // Tenant-prefixed path
                assigned_at: chrono::Utc::now().timestamp_micros(),
                typed_account_id,
                typed_namespace_id,
                typed_collection_id,
            }),
        };

        // Serialize the final check and write with updates and owner stamps.
        // This also covers concurrent attempts to adopt the same SQL table.
        let created = {
            let _rmw = COLLECTION_CONFIG_RMW.lock().await;
            self.upsert_collection_catalog_asset(&proto_collection, typed_identity)
                .await
        };
        if let Err(e) = created {
            compensate_reservation!();
            return Ok(CollectionServiceResponse::error(
                format!("CATALOG_CREATE_FAILED: {}", e),
                start_time.elapsed().as_micros() as i64,
            ));
        }
        reserved_grant.disarm();

        // The catalog asset write above is the sole authoritative store for the
        // collection; the legacy metadata backend is no longer dual-written.

        info!(
            "✅ Collection created: {} (UUID: {}) with storage at: {} in {}μs",
            config.name,
            uuid,
            base_location,
            start_time.elapsed().as_micros()
        );

        // Use proto collection directly - no conversion needed in proto-first architecture

        // Generate storage path template
        let storage_path = format!("${{base_path}}/collections/{}", uuid);

        // Bump the corpus_version for (tenant, collection) so the
        // process-wide PlanCache invalidates on the first planner
        // lookup against the freshly-created collection. New
        // collections start at version 2 (default was 1), so any
        // entry that ended up in the cache during a race condition
        // — e.g. a search that arrived between catalog upsert and
        // this bump — gets superseded immediately.
        {
            let tenant = Self::version_tenant(tenant_context);
            let version = Self::bump_corpus_versions(tenant, &config.name).await;
            debug!(
                "🔄 corpus_version bumped after create: tenant={} collection={} version={}",
                tenant, config.name, version
            );
        }

        Ok(CollectionServiceResponse {
            success: true,
            collection: Some(proto_collection), // Direct proto usage - no conversion!
            storage_path: Some(storage_path),
            // error_message removed -  None,
            error_code: None,
            processing_time_us: start_time.elapsed().as_micros() as i64,
        })
    }

    /// System-scope lookup by name or id: `resolve(CollectionScope::System, ..)`.
    /// A name two tenants hold is an error (TD-COLLNAME-1); request paths
    /// resolve within their tenant.
    pub async fn collection(&self, identifier: &str) -> Result<Option<Collection>> {
        self.resolve(proximadb_tenant::CollectionScope::System, identifier)
            .await
    }

    /// TD-COLLNAME-1: THE collection resolver. Every lookup by name or id
    /// goes through here, scoped to a tenant or to the system:
    ///
    /// * `Tenant(t)`: a name is read from `t`'s own catalog key, never from a
    ///   scan, so another tenant's collection of that name is invisible; an
    ///   id resolves only to a collection `t` owns. Anything else is `None`,
    ///   exactly as for a collection that does not exist.
    /// * `System`: an id resolves whoever owns it; a name resolves only when
    ///   one tenant holds it, and is an error when several do.
    pub async fn resolve(
        &self,
        scope: proximadb_tenant::CollectionScope<'_>,
        identifier: &str,
    ) -> Result<Option<Collection>> {
        let Some(catalog_manager) = &self.catalog_manager else {
            return Ok(None);
        };
        match scope {
            proximadb_tenant::CollectionScope::Tenant(tenant) => {
                read_collection_asset_for_tenant(catalog_manager, tenant, identifier).await
            }
            proximadb_tenant::CollectionScope::System => {
                // All writes bump both system name spellings in the default
                // bucket even without a tenant manager. Neither today's
                // decimal object ids nor legacy UUIDs share the name-keyed
                // version bumped by a config update.
                if let Some(cache) = &self.syscat_cache
                    && self.tenant_manager.is_none()
                    && !self.tenant_mode.is_multi_tenant()
                    && !Self::is_object_id(identifier)
                {
                    return cache
                        .resolve(Self::DEFAULT_VERSION_TENANT, identifier)
                        .await;
                }
                read_collection_asset(catalog_manager, identifier).await
            }
        }
    }

    /// Uncached system-scope lookup by name or id (see [`read_collection_asset`]).
    async fn get_native_proto(&self, identifier: &str) -> Result<Option<Collection>> {
        let Some(catalog_manager) = &self.catalog_manager else {
            return Ok(None);
        };
        read_collection_asset(catalog_manager, identifier).await
    }

    /// ✅ RESOLVE COLLECTION NAME/ID TO COLLECTION ID
    /// This is the key method for collection identifier resolution
    /// - Input: Collection name OR collection ID
    /// - Output: Collection ID (base62) for internal use
    /// - Used by WAL, storage, and index path resolution
    pub async fn resolve_collection_id(&self, identifier: &str) -> Result<Option<String>> {
        tracing::debug!("🔍 Resolving collection identifier: '{}'", identifier);

        // Resolution is NAME-AUTHORITATIVE and shape-independent: `collection()`
        // looks up the catalog asset (by name) first, then the metadata backend
        // (by id). The historical base62-id "looks like an id" length heuristic is
        // gone — IDs are now opaque UUIDs (no overlap with user names), so name
        // length carries no meaning here. This is why short SQL/ANSI table names
        // are safe (TPC-H `part`/`orders`/`region`) and the 8-char floor was dropped.
        if let Some(collection) = self.collection(identifier).await? {
            let collection_id = collection.id;
            tracing::debug!(
                "✅ Resolved '{}' -> collection_id: '{}'",
                identifier,
                collection_id
            );
            Ok(Some(collection_id))
        } else {
            tracing::debug!("❌ Collection not found: '{}'", identifier);
            Ok(None)
        }
    }

    /// ✅ RESOLVE COLLECTION ID TO COLLECTION NAME  
    /// Reverse resolution for user-friendly displays
    pub async fn resolve_collection_name(&self, collection_id: &str) -> Result<Option<String>> {
        if let Some(collection) = self.collection(collection_id).await?
            && let Some(config) = &collection.config
        {
            return Ok(Some(config.name.clone()));
        }
        Ok(None)
    }

    /// Convert Collection to core Collection - direct proto to core mapping
    /// Get IndexConfig for a collection by name or UUID with caching.
    ///
    /// TD-COLLNAME-1 PR-2: resolved through the internal lookup (an id is
    /// whoever's; a name is the default tenant's) and cached by the
    /// collection's id only. The cache used to be keyed by the raw identifier,
    /// so one tenant's name and another tenant's same-named collection shared
    /// an entry.
    pub async fn native_index_config(
        &self,
        identifier: &str,
    ) -> Result<Option<crate::index::config::RuntimeIndexConfig>> {
        debug!("🔍 Getting IndexConfig for collection: {}", identifier);

        // Check cache first (an id is its own cache key; a name is not).
        if Self::is_object_id(identifier)
            && let Some(cached_config) = self.index_config_cache.get(identifier)
        {
            debug!(
                "📋 Retrieved IndexConfig from cache for collection: {}",
                identifier
            );
            return Ok(Some(cached_config.value().clone()));
        }

        if let Some(proto_collection) = self.collection_internal(identifier).await? {
            let index_config = self.parse_index_config_from_proto(&proto_collection)?;

            // Cache the result under the collection's id
            self.index_config_cache
                .insert(proto_collection.id.clone(), index_config.clone());

            debug!("📋 Cached IndexConfig for collection: {}", identifier);
            Ok(Some(index_config))
        } else {
            Ok(None)
        }
    }

    /// Convert proto IndexConfig to internal IndexConfig
    fn convert_proto_index_config(
        &self,
        _proto_config: &crate::proto::proximadb_v1::IndexConfig,
    ) -> Result<crate::index::config::RuntimeIndexConfig> {
        // Extract algorithm name from proto config
        let _algorithm_name = match _proto_config.algorithm {
            1 => "HNSW",
            2 => "IVF",
            3 => "PQ",
            4 => "FLAT",
            5 => "ANNOY",
            _ => "HNSW", // Default to HNSW
        };

        // Use the from_proto method that handles all the config extraction
        crate::index::config::RuntimeIndexConfig::from_proto(_proto_config)
    }

    /// Parse IndexConfig from Collection
    fn parse_index_config_from_proto(
        &self,
        proto: &Collection,
    ) -> Result<crate::index::config::RuntimeIndexConfig> {
        // Check if proto has index_config field
        if let Some(config) = proto.config.as_ref()
            && !config.index_configs.is_empty()
        {
            // Take the first IndexConfig from proto (index_configs is a Vec)
            if let Some(first_config) = config.index_configs.first() {
                // Convert from proto IndexConfig to internal IndexConfig
                return self.convert_proto_index_config(first_config);
            }
        }

        // No IndexConfig found, create smart defaults based on algorithm
        let config = proto
            .config
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Collection has no config"))?;
        let indexing_algorithm: crate::core::IndexingAlgorithm =
            match config.primary_index.as_deref().unwrap_or("default") {
                "hnsw" => "hnsw".to_string(),
                "ivf" => "ivf".to_string(),
                "pq" => "pq".to_string(),
                "flat" => "flat".to_string(),
                "annoy" => "annoy".to_string(),
                "lsh" => "lsh".to_string(),
                _ => "hnsw".to_string(),
            };

        let algorithm_str = match indexing_algorithm.as_str() {
            "hnsw" => "HNSW",
            "ivf" => "IVF",
            "pq" => "PQ",
            "flat" => "FLAT",
            "annoy" => "ANNOY",
            "lsh" => "LSH",
            _ => "HNSW", // Default to HNSW
        };

        let smart_config = crate::index::config::RuntimeIndexConfig::create_smart_default(
            algorithm_str,
            config.dimension as usize,
            None, // Collection size hint not available
        );

        debug!(
            "📋 Created smart default IndexConfig for collection: {}",
            config.name
        );
        Ok(smart_config)
    }

    // Configuration parsing helper methods

    /// Get quantization configuration for a collection
    pub async fn native_quantization_config(
        &self,
        identifier: &str,
    ) -> Result<Option<crate::proto::proximadb_v1::QuantizationConfig>> {
        debug!(
            "🔍 Getting quantization config for collection: {}",
            identifier
        );

        if let Some(proto) = self.get_native_proto(identifier).await? {
            Ok(proto.config.and_then(|c| c.quantization))
        } else {
            Ok(None)
        }
    }

    /// Get search hints for a collection  
    pub async fn native_search_hints(&self, identifier: &str) -> Result<Option<serde_json::Value>> {
        debug!("🔍 Getting search hints for collection: {}", identifier);

        if let Some(_proto) = self.get_native_proto(identifier).await? {
            // Extract search hints from proto config
            if let Some(config) = _proto.config.as_ref() {
                // Build search hints from collection configuration
                let mut hints = serde_json::json!({
                    "ef_search": 200,
                    "max_candidates": 500,
                    "use_quantized": config.quantization.is_some(),
                    "enable_reranking": true
                });

                // Extract hints from index configs
                if let Some(first_index) = config.index_configs.first() {
                    // Override with algorithm-specific parameters
                    if let Some(hnsw_config) = &first_index.hnsw_config {
                        hints["ef_search"] = serde_json::json!(hnsw_config.ef_search);
                        hints["max_candidates"] =
                            serde_json::json!(hnsw_config.ef_search.unwrap_or(100) * 2);
                    }
                    if let Some(ivf_config) = &first_index.ivf_config {
                        hints["n_probe"] = serde_json::json!(ivf_config.n_probe);
                        hints["max_candidates"] =
                            serde_json::json!(ivf_config.n_probe.unwrap_or(10) * 100);
                    }
                }

                // Add storage engine specific hints
                hints["storage_engine"] =
                    serde_json::json!(crate::core::conversions::storage_engine_to_string(
                        config.storage_engine.unwrap_or(StorageEngine::Sst as i32)
                    ));

                Ok(Some(hints))
            } else {
                // Return default hints if no config
                Ok(Some(serde_json::json!({
                    "ef_search": 200,
                    "max_candidates": 500,
                    "use_quantized": false,
                    "enable_reranking": true
                })))
            }
        } else {
            Ok(None)
        }
    }

    /// Get index parameters for a collection
    pub async fn native_index_params(&self, identifier: &str) -> Result<Option<serde_json::Value>> {
        debug!("🔍 Getting index params for collection: {}", identifier);

        if let Some(proto) = self.get_native_proto(identifier).await? {
            if let Some(config) = proto.config {
                // Proto uses index_configs (plural) which is a vector of IndexConfig
                Ok(Some(serde_json::to_value(&config.index_configs)?))
            } else {
                Ok(None)
            }
        } else {
            Ok(None)
        }
    }

    /// Get storage configuration for a collection
    pub async fn native_storage_config(
        &self,
        identifier: &str,
    ) -> Result<Option<serde_json::Value>> {
        debug!("🔍 Getting storage config for collection: {}", identifier);

        if let Some(_proto) = self.get_native_proto(identifier).await? {
            if let Some(config) = _proto.config.as_ref() {
                // Build storage config from proto
                let engine_name = crate::core::conversions::storage_engine_to_string(
                    config.storage_engine.unwrap_or(StorageEngine::Sst as i32),
                );

                let storage_config = serde_json::json!({
                    "engine": engine_name,
                    "enable_compression": true,
                    "enable_deduplication": false, // Not exposed in proto yet
                    "enable_multi_tenancy": false,  // Not exposed in proto yet
                });

                Ok(Some(storage_config))
            } else {
                // Return default storage config
                Ok(Some(serde_json::json!({
                    "engine": "LSM",
                    "enable_compression": true,
                    "enable_deduplication": false,
                    "enable_multi_tenancy": false,
                })))
            }
        } else {
            Ok(None)
        }
    }

    /// List all collections - returns proto Collections directly (proto-first architecture)
    pub async fn list_collections(&self) -> Result<Vec<Collection>> {
        debug!("📋 Listing all collections");
        // The catalog is the sole read authority.
        self.list_collections_from_catalog().await
    }

    /// Delete collection with comprehensive cleanup across all storage components
    pub async fn delete_collection(
        &self,
        collection_identifier: &str,
    ) -> Result<CollectionServiceResponse> {
        let record = self.get_native_proto(collection_identifier).await?;
        self.delete_resolved_collection(collection_identifier, record)
            .await
    }

    /// The one drop of a collection, for each surface: remove exactly the row that
    /// was read, under the same lock as updates and owner stamps, then consult
    /// [`proximadb_catalog::decide_drop`] before deleting any files. A stale drop
    /// must not follow a reused name into new storage, nor delete the files of a
    /// collection that has been renamed.
    async fn drop_exactly(
        &self,
        record: &Collection,
    ) -> Result<proximadb_runtime::service_ports::StorageRemoval> {
        self.drop_exactly_for_request(record, None, None).await
    }

    async fn drop_exactly_for_request(
        &self,
        record: &Collection,
        request_tenant: Option<&str>,
        requested_key: Option<&str>,
    ) -> Result<proximadb_runtime::service_ports::StorageRemoval> {
        let storage_base = record
            .storage_assignment
            .as_ref()
            .map(|assignment| assignment.base_location.trim_end_matches('/'));
        let (dropped_schema, mut log_bases) = {
            let _rmw = COLLECTION_CONFIG_RMW.lock().await;
            // Asked while the catalog still holds the collection: afterwards its log's
            // place can no longer be resolved.
            let log_bases = match self.write_log.get() {
                Some(log) => log.log_bases_of(&record.id, storage_base).await,
                None => Vec::new(),
            };
            let dropped_schema = self.drop_collection_catalog_asset(record).await?;
            (dropped_schema, log_bases)
        };
        let (prefixes, kept_locations) =
            self.resolve_drop_prefixes(record, dropped_schema.as_ref());
        // A location over another system's files (or a kept published copy) is never
        // a place a drop removes from, nor is anything under it, even where a resolver
        // pointed a log there or `{base}/{collection_id}/wal` lands inside `kept`
        // (TD-FLUSH-8 + ADR-106 D1).
        for kept in &kept_locations {
            log_bases.retain(|base| !Self::log_base_overlaps_protected(base, &record.id, kept));
        }
        if dropped_schema.is_some()
            && prefixes.is_empty()
            && let Some(foreign) = storage_base
        {
            log_bases.retain(|base| !Self::log_base_overlaps_protected(base, &record.id, foreign));
        }
        Ok(self.finish_collection_drop(record, prefixes, log_bases, request_tenant, requested_key))
    }

    /// True when either `base` itself or the WAL log folder `forget_collection`
    /// would delete under `base` (`{base}/{collection_id}/wal`) overlaps a
    /// protected external/kept location (including across `file://` vs bare local
    /// paths).
    fn log_base_overlaps_protected(base: &str, collection_id: &str, protected: &str) -> bool {
        if proximadb_catalog::prefixes_overlap(protected, base) {
            return true;
        }
        let log_dir =
            crate::storage::persistence::write_ahead_log::WriteAheadLogDiskManager::log_folder(
                base,
                collection_id,
            );
        proximadb_catalog::prefixes_overlap(protected, &log_dir)
    }

    /// Resolve the exact storage prefixes to delete and locations to keep for `record`
    /// using the single canonical [`proximadb_catalog::decide_drop`] policy (ADR-106 D1).
    fn resolve_drop_prefixes(
        &self,
        record: &Collection,
        dropped_schema: Option<&proximadb_catalog::CatalogTableSchema>,
    ) -> (Vec<String>, Vec<String>) {
        if let Some(schema) = dropped_schema {
            let decision = proximadb_catalog::decide_drop(schema, true, true);
            for warning in &decision.summary_warnings {
                info!(collection_id = %record.id, "{warning}");
            }
            let mut prefixes: Vec<String> = decision
                .delete_prefixes
                .into_iter()
                .map(|p| p.prefix)
                .collect();
            // Mixed-read-safe legacy typed-root supplement: if `owned_prefixes`
            // was empty on a pre-ADR-106 row and `decide_drop` activated legacy
            // fallback, also include the typed root when recorded on the
            // storage assignment.
            if schema.owned_prefixes.is_empty()
                && !prefixes.is_empty()
                && let Some(assignment) = &record.storage_assignment
            {
                let roots = collection_storage_roots(
                    &assignment.base_location,
                    &record.id,
                    crate::storage::trait_components::path_resolver::typed_identity_from_storage_assignment(
                        Some(assignment),
                    ),
                );
                for root in roots {
                    if !proximadb_catalog::is_unsafe_root_prefix(&root)
                        && !decision
                            .kept_locations
                            .iter()
                            .any(|kept| proximadb_catalog::prefixes_overlap(&root, kept))
                        && !prefixes.contains(&root)
                    {
                        prefixes.push(root);
                    }
                }
            }
            (prefixes, decision.kept_locations)
        } else if let Some(assignment) = &record.storage_assignment {
            (
                collection_storage_roots(
                    &assignment.base_location,
                    &record.id,
                    crate::storage::trait_components::path_resolver::typed_identity_from_storage_assignment(
                        Some(assignment),
                    ),
                ),
                Vec::new(),
            )
        } else {
            (Vec::new(), Vec::new())
        }
    }

    /// Everything a drop does once the collection is out of the catalog.
    ///
    /// Post-commit cache invalidations (`bump_corpus_versions`, reservation
    /// release), retried prefix removal, AND write-buffer + WAL log removal
    /// (TD-FLUSH-8) start immediately in ONE detached task before anything is
    /// awaited: a client that disconnects from here on skips neither cache
    /// invalidation nor storage/log removal (TD-OBJSTORE-7 / ADR-106 D1).
    fn finish_collection_drop(
        &self,
        record: &Collection,
        prefixes: Vec<String>,
        log_bases: Vec<String>,
        request_tenant: Option<&str>,
        requested_key: Option<&str>,
    ) -> proximadb_runtime::service_ports::StorageRemoval {
        let filesystem_factory = Arc::clone(&self.filesystem_factory);
        let reservations = self.reservations.clone();
        let buffer = self
            .write_log
            .get()
            .map(|log| log.get_wal_behavior_wrapper());
        let collection_id = record.id.clone();
        let collection_name = record.config.as_ref().map(|config| config.name.clone());
        let record_owner = record
            .config
            .as_ref()
            .and_then(|config| config.owner.clone())
            .filter(|owner| !owner.is_empty());
        let billing_owner = proximadb_tenant::effective_owner(record);
        let extra_tenant = request_tenant.map(str::to_string);
        let extra_key = requested_key.map(str::to_string);

        let handle = tokio::spawn(async move {
            // 1. Post-commit cache invalidations and reservation release run
            //    unconditionally inside the detached task so client disconnect
            //    cannot leave stale caches or leaked reservations.
            let mut tenants: Vec<String> = vec![Self::DEFAULT_VERSION_TENANT.to_string()];
            for candidate in [record_owner.as_deref(), extra_tenant.as_deref()]
                .into_iter()
                .flatten()
            {
                if !tenants.iter().any(|t| t == candidate) {
                    tenants.push(candidate.to_string());
                }
            }
            let mut keys: Vec<String> = vec![collection_id.clone()];
            for candidate in [collection_name.as_deref(), extra_key.as_deref()]
                .into_iter()
                .flatten()
            {
                if !keys.iter().any(|k| k == candidate) {
                    keys.push(candidate.to_string());
                }
            }
            for tenant in &tenants {
                for key in &keys {
                    let version = Self::bump_corpus_versions(tenant, key).await;
                    debug!(
                        "🔄 corpus_version bumped after delete: tenant={} collection={} version={}",
                        tenant, key, version
                    );
                }
                if let Some(registry) = &reservations {
                    registry
                        .release_for_collection(
                            tenant,
                            &collection_id,
                            chrono::Utc::now().timestamp(),
                        )
                        .await;
                }
            }

            let mut failures = Vec::new();
            // 2. Retried prefix removal via the shared retirement primitive,
            //    billed to the collection's owner inside io_trace scope.
            if !prefixes.is_empty() {
                failures.extend(
                    crate::storage::retirement::retire_dropped_prefixes_scoped(
                        Arc::clone(&filesystem_factory),
                        prefixes,
                        billing_owner.clone(),
                    )
                    .await,
                );
            }

            // 3. Remove unflushed write-buffer rows and WAL log directories
            //    (TD-FLUSH-8), billed to the collection's owner (ADR-100 D3).
            let log_failures = crate::observability::io_trace::with_collection_scope(
                billing_owner.as_deref(),
                "bg:ddl",
                crate::storage::persistence::write_ahead_log::forget_collection(
                    &collection_id,
                    buffer.as_deref(),
                    &log_bases,
                    &filesystem_factory,
                ),
            )
            .await;
            failures.extend(log_failures);

            failures
        });

        Box::pin(async move {
            match handle.await {
                Ok(failures) => failures,
                Err(error) => vec![format!(
                    "the removal of the collection's files stopped: {error}"
                )],
            }
        })
    }

    async fn delete_resolved_collection(
        &self,
        collection_identifier: &str,
        collection_record: Option<Collection>,
    ) -> Result<CollectionServiceResponse> {
        self.delete_resolved_collection_for_request(collection_identifier, collection_record, None)
            .await
    }

    async fn delete_resolved_collection_for_request(
        &self,
        collection_identifier: &str,
        collection_record: Option<Collection>,
        request_tenant: Option<&str>,
    ) -> Result<CollectionServiceResponse> {
        info!("🗑️ Deleting collection: {}", collection_identifier);
        let start_time = std::time::Instant::now();

        if let Some(record) = collection_record {
            let collection_uuid = record.id.clone();
            let collection_name = record.config.as_ref().map(|c| c.name.clone());

            info!(
                "🔍 Found collection to delete: {} (UUID: {})",
                collection_name.as_deref().unwrap_or("<unnamed>"),
                collection_uuid
            );

            let removal = match self
                .drop_exactly_for_request(&record, request_tenant, Some(collection_identifier))
                .await
            {
                Ok(removal) => removal,
                Err(e) => {
                    return Ok(CollectionServiceResponse::error(
                        format!("CATALOG_DELETE_FAILED: {}", e),
                        start_time.elapsed().as_micros() as i64,
                    ));
                }
            };

            // The catalog has already committed the deletion.
            for left in removal.await {
                warn!("⚠️ Storage of collection {collection_uuid} not deleted: {left}");
            }

            let deleted = true;

            if deleted {
                info!(
                    "✅ Collection deleted: {} (UUID: {}) in {}μs",
                    collection_name.as_deref().unwrap_or("<unnamed>"),
                    collection_uuid,
                    start_time.elapsed().as_micros()
                );

                Ok(CollectionServiceResponse {
                    success: true,
                    collection: Some(record.clone()), // Include the deleted collection record
                    storage_path: None,
                    // error_message removed -  None,
                    error_code: None,
                    processing_time_us: start_time.elapsed().as_micros() as i64,
                })
            } else {
                Ok(CollectionServiceResponse {
                    success: false,
                    collection: Some(record.clone()), // Include the collection that failed to delete
                    storage_path: None,
                    error_code: Some("METADATA_DELETE_FAILED".to_string()),
                    processing_time_us: start_time.elapsed().as_micros() as i64,
                })
            }
        } else {
            Ok(CollectionServiceResponse {
                success: false,
                collection: None,
                storage_path: None,
                error_code: Some("COLLECTION_NOT_FOUND".to_string()),
                processing_time_us: start_time.elapsed().as_micros() as i64,
            })
        }
    }

    /// Update collection statistics (called by storage engine after vector operations)
    pub async fn update_stats(
        &self,
        collection_name: &str,
        vector_delta: i64,
        size_delta: i64,
    ) -> Result<()> {
        // SF2 (SC3-2b review): this is a full-record read-modify-write of the
        // catalog asset — without the RMW lock it interleaves with
        // update_collection's policy mutation and silently reverts a
        // persisted class change while its grant stays live.
        let _rmw = COLLECTION_CONFIG_RMW.lock().await;
        debug!(
            "📊 Updating stats for {}: vectors={:+}, size={:+}",
            collection_name, vector_delta, size_delta
        );

        // Get current record from the catalog, update stats, and save back.
        if let Some(mut record) = self.collection(collection_name).await? {
            // Update stats manually for Collection
            if let Some(stats) = record.stats.as_mut() {
                stats.vector_count += vector_delta;
                stats.data_size_bytes += size_delta;
            }
            record.updated_at = chrono::Utc::now().timestamp_millis();

            self.upsert_collection_catalog_asset(&record, None).await?;
        } else {
            warn!(
                "⚠️ Attempted to update stats for non-existent collection: {}",
                collection_name
            );
        }

        Ok(())
    }

    /// Fold the byte deltas coalesced in `ledger` into their collections'
    /// targets, write each target into its catalog row, and then set
    /// `stats.data_size_bytes` on every listed collection from its target, so a
    /// storage snapshot taken from `collections` right after reports the
    /// ledger's figure. Returns how many rows were written.
    ///
    /// The ledger is the authority and the row its projection. The figure a
    /// snapshot reports therefore does not depend on a row write succeeding,
    /// and not on no other writer having restored a stale value in the row: a
    /// row that differs from its target is simply written again. The writes
    /// happen before the mirror, so the mirror is what the snapshot sees.
    ///
    /// `collections` is the tick's catalog listing. It names the rows on the
    /// cheap path. A collection missing from it is resolved by collection id
    /// (the catalog's object-id index), because the listing answers `Ok` with a
    /// partial result when a read fails. A lookup the catalog cannot answer
    /// keeps the target for the next pass; only an index that holds no such row
    /// forgets it, target and delta together.
    ///
    /// One pass at a time: the ledger's pass guard is held throughout, so the
    /// gauge loop and the durable loop cannot fold the same delta twice.
    pub async fn apply_pending_data_size_bytes(
        &self,
        ledger: &crate::storage::at_rest::AtRestLedger,
        collections: &mut [Collection],
    ) -> usize {
        let _pass = ledger.begin_pass().await;
        let written = self
            .run_data_size_bytes_pass(ledger, Some(&*collections))
            .await
            .0;
        for collection in collections.iter_mut() {
            match collection.id.parse::<u64>() {
                Ok(collection_object_id) => {
                    if let Some(target) = ledger.target(collection_object_id)
                        && let Some(stats) = collection.stats.as_mut()
                    {
                        stats.data_size_bytes = target;
                    }
                }
                Err(_) => Self::warn_non_numeric_collection_id(&collection.id),
            }
        }
        written
    }

    /// A collection whose id is not a catalog object id (a legacy id) has no
    /// ledger entry and no row the pass can find by id, so its bytes are never
    /// counted. Say so once per id per process, instead of skipping it in
    /// silence.
    fn warn_non_numeric_collection_id(id: &str) {
        static WARNED: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<String>>> =
            std::sync::OnceLock::new();
        let warned = WARNED.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()));
        if let Ok(mut warned) = warned.lock()
            && warned.insert(id.to_string())
        {
            warn!(
                collection_id = id,
                "bytes at rest are not counted for a collection whose id is not a catalog object id"
            );
        }
    }

    /// Write every target into its catalog row without a listing, each row
    /// resolved by collection id. The shutdown path. Returns how many targets
    /// were left unprojected (their row could not be read, or the commit
    /// failed). Those rows keep the old value, and the ledger that could have
    /// corrected them goes with the process: a drift of the same order as an
    /// unclean stop's.
    pub async fn project_data_size_bytes(
        &self,
        ledger: &crate::storage::at_rest::AtRestLedger,
    ) -> usize {
        let _pass = ledger.begin_pass().await;
        self.run_data_size_bytes_pass(ledger, None).await.1
    }

    /// One pass, in two phases under the collection read-modify-write lock.
    /// Phase one reads: for each tracked collection, take its pending delta,
    /// fold it into the target, and read its row. Phase two writes: every row
    /// that differs from its target, in ONE catalog commit. Returns
    /// `(rows written, targets left unprojected)`.
    ///
    /// One commit per pass, not one per row. On the default backend a commit
    /// appends to the WAL and, for an object-store catalog, publishes a
    /// snapshot before it returns, so a row at a time would publish once per
    /// active collection per tick. The lock is held across both phases, which
    /// is no longer than the per-row writes it replaces held it in total.
    async fn run_data_size_bytes_pass(
        &self,
        ledger: &crate::storage::at_rest::AtRestLedger,
        listed: Option<&[Collection]>,
    ) -> (usize, usize) {
        let tracked = ledger.tracked();
        if tracked.is_empty() {
            return (0, 0);
        }
        let Some(catalog_manager) = &self.catalog_manager else {
            return (0, ledger.pending_len());
        };
        let catalog = match catalog_manager.default_catalog().await {
            Ok(catalog) => catalog,
            Err(error) => {
                warn!(
                    %error,
                    "bytes-at-rest pass skipped: no default catalog; deltas stay pending"
                );
                return (0, ledger.pending_len());
            }
        };
        let listed_at: std::collections::HashMap<u64, usize> = listed
            .iter()
            .flat_map(|slice| slice.iter().enumerate())
            .filter_map(|(position, collection)| {
                collection
                    .id
                    .parse::<u64>()
                    .ok()
                    .map(|collection_object_id| (collection_object_id, position))
            })
            .collect();
        let mut pass = DataSizePass {
            ledger,
            catalog: &catalog,
            listed,
            listed_at: &listed_at,
            writes: Vec::new(),
            unprojected: Vec::new(),
            committed: false,
        };
        {
            let _rmw = COLLECTION_CONFIG_RMW.lock().await;
            for collection_object_id in tracked {
                pass.collect(self, collection_object_id).await;
            }
            pass.commit().await;
        }
        if pass.committed {
            // Each row write is durable: invalidate every corpus-version-keyed
            // view of it.
            for write in &pass.writes {
                Self::bump_data_size_row_version(
                    write.row.tenant.as_deref(),
                    &write.row.name,
                    &write.collection_object_id.to_string(),
                )
                .await;
                ledger.set_projection_pending(write.collection_object_id, false);
            }
        }
        // Once per pass, in total. A read-only replica answers every commit
        // with an error, so a warning per target would be one per differing
        // collection per tick, for as long as the replica lives.
        if let Some((first_collection, error)) = pass.unprojected.first() {
            warn!(
                targets = pass.unprojected.len(),
                first_collection,
                %error,
                "bytes-at-rest targets not projected this pass; each is kept and the next pass retries all of them"
            );
        }
        let written = if pass.committed { pass.writes.len() } else { 0 };
        (written, pass.unprojected.len())
    }

    /// The catalog row that records `collection_object_id`. The listing names
    /// it when it is listed and the row is still there; otherwise the catalog's
    /// object-id index does (the collection id is the catalog object id). A
    /// catalog that cannot answer yields `Unavailable`, which the pass treats
    /// as a failure and retries, never as a dropped collection.
    async fn data_size_row(
        &self,
        catalog: &Arc<dyn proximadb_catalog::Catalog>,
        listed: Option<&[Collection]>,
        listed_at: Option<usize>,
        collection_object_id: u64,
    ) -> DataSizeRowLookup {
        let listed_record = listed.and_then(|slice| {
            listed_at.and_then(|position| slice.get(position).map(|record| (record, slice)))
        });
        // Renamed or dropped since the listing, or the catalog could not
        // tell: the index decides.
        if let Some((record, _)) = listed_record
            && let Ok(identifier) = Self::collection_asset_identifier(record)
            && let Ok(row) = catalog.get_table(&identifier).await
            && row
                .properties
                .get(proximadb_catalog::table_properties::COLLECTION_ID_PROPERTY)
                == Some(&collection_object_id.to_string())
        {
            return DataSizeRowLookup::Found(identifier);
        }
        match catalog
            .get_table_by_collection_id(collection_object_id)
            .await
        {
            Ok(Some(identifier)) => DataSizeRowLookup::Found(identifier),
            // The index is an in-memory map on every backend that mints object
            // ids, so `None` is the catalog's answer and not a failure. A
            // backend that mints no object ids holds no collection (a
            // collection id is an object id) and cannot answer either way.
            Ok(None) if catalog.identity_authority().is_some() => DataSizeRowLookup::NotFound,
            Ok(None) | Err(_) => DataSizeRowLookup::Unavailable,
        }
    }

    /// The bytes a collection's row stores, with the name and owner the row
    /// records, read from the catalog. `Ok(None)` when no row there records
    /// exactly this collection.
    async fn read_data_size_row(
        &self,
        catalog: &dyn proximadb_catalog::Catalog,
        identifier: &crate::catalog::TableIdentifier,
        collection_object_id: u64,
    ) -> Result<Option<DataSizeRow>> {
        if !catalog.table_exists(identifier).await? {
            return Ok(None);
        }
        let schema = catalog.get_table(identifier).await?;
        if schema
            .properties
            .get(proximadb_catalog::table_properties::COLLECTION_ID_PROPERTY)
            != Some(&collection_object_id.to_string())
        {
            return Ok(None);
        }
        Ok(Some(DataSizeRow {
            stored: schema
                .properties
                .get(crate::storage::metadata::collection_mapping::DATA_SIZE_BYTES_PROPERTY)
                .and_then(|value| value.parse().ok())
                .unwrap_or(0)
                .max(0),
            name: schema
                .properties
                .get("collection.name")
                .cloned()
                .unwrap_or_else(|| identifier.name.clone()),
            tenant: schema
                .properties
                .get("owner")
                .filter(|owner| !owner.is_empty())
                .cloned(),
        }))
    }

    /// After a row write is durable, invalidate every corpus-version-keyed view
    /// of it, including name-keyed and object-id-keyed consumers.
    async fn bump_data_size_row_version(tenant: Option<&str>, name: &str, collection_id: &str) {
        let tenant = tenant
            .filter(|tenant| !tenant.is_empty())
            .unwrap_or(Self::DEFAULT_VERSION_TENANT);
        Self::bump_corpus_versions(tenant, name).await;
        let _ = Self::bump_corpus_versions(Self::DEFAULT_VERSION_TENANT, collection_id).await;
    }

    /// Get collection statistics for cost-based query optimization
    ///
    /// Returns canonical `CollectionStats` from the storage engine, enriched
    /// with metadata from the collection config (dimension, index type).
    /// Used by the query planner's CostModel.
    pub async fn get_collection_stats(
        &self,
        collection_name: &str,
        storage_engine: Option<&std::sync::Arc<dyn crate::storage::traits::UnifiedStorageEngine>>,
    ) -> Result<crate::storage::traits::CollectionStats> {
        // If a storage engine is provided, delegate to it for real stats
        if let Some(engine) = storage_engine {
            let mut stats = engine.collection_stats(collection_name).await?;

            // Enrich with metadata from collection config
            if let Some(collection) = self.collection(collection_name).await?
                && let Some(config) = &collection.config
            {
                stats.dimension = Some(config.dimension);
            }

            return Ok(stats);
        }

        // Fallback: return stats from proto collection metadata
        if let Some(collection) = self.collection(collection_name).await? {
            let mut stats = crate::storage::traits::CollectionStats::default();
            if let Some(proto_stats) = collection.stats {
                stats.row_count = proto_stats.vector_count as u64;
                stats.total_bytes = proto_stats.data_size_bytes as u64;
            }
            if let Some(config) = &collection.config {
                stats.dimension = Some(config.dimension);
            }
            return Ok(stats);
        }

        Ok(crate::storage::traits::CollectionStats::default())
    }

    /// Get collection UUID by name or UUID
    pub async fn uuid(&self, collection_id: &str) -> Result<Option<String>> {
        debug!("🔍 Getting UUID for collection: {}", collection_id);

        // First check if it's already a UUID
        if proximadb_kernel::uuid::Uuid::parse(collection_id).is_ok() {
            // Verify it exists
            if let Some(collection) = self.collection(collection_id).await? {
                return Ok(Some(collection.id));
            }
            return Ok(None);
        }

        // Otherwise look up by name
        if let Some(collection) = self.collection(collection_id).await? {
            Ok(Some(collection.id))
        } else {
            Ok(None)
        }
    }

    /// Update collection - type-safe method with native parameters
    pub async fn update_collection(
        &self,
        identifier: &str,
        config_update: Option<CollectionConfig>, // Use native proto type!
    ) -> Result<CollectionServiceResponse> {
        info!("📝 Updating collection: {}", identifier);
        let start_time = std::time::Instant::now();
        // One read-modify-write at a time (shared with the owner backfill), so
        // the recorded owner carried over below is the current one.
        let _rmw = COLLECTION_CONFIG_RMW.lock().await;

        // A read-modify-write always starts with the latest durable config,
        // even for an alias without its own cache invalidation stamp.
        let record = match self.get_native_proto(identifier).await? {
            Some(record) => record,
            None => {
                return Ok(CollectionServiceResponse {
                    success: false,
                    collection: None,
                    storage_path: None,
                    error_code: Some("COLLECTION_NOT_FOUND".to_string()),
                    processing_time_us: start_time.elapsed().as_micros() as i64,
                });
            }
        };
        self.update_resolved_collection(identifier, record, config_update, start_time)
            .await
    }

    /// Both the tenant and system entry points resolve the row while holding
    /// COLLECTION_CONFIG_RMW, and retain that lock through this update.
    async fn update_resolved_collection(
        &self,
        identifier: &str,
        mut record: Collection,
        config_update: Option<CollectionConfig>,
        start_time: std::time::Instant,
    ) -> Result<CollectionServiceResponse> {
        let previous_record = record.clone();

        // TD-TIER-1 SC3-2b: pending grant side effect of a class change —
        // `Some(true)` = reserve after persist, `Some(false)` = release.
        // Applied only after the durable upsert succeeds.
        let mut policy_side_effect: Option<bool> = None;
        // TD-TIER-1 SC6: the pool the re-admission charges — the merged
        // config's `pool_id` (explicit new value, else the recorded one).
        let mut performance_pool_id: Option<String> = None;
        // A pool-only reroute on a live PERFORMANCE grant: release the old
        // grant (every pool) before the re-reserve lands in the new pool.
        let mut pool_reroute = false;
        // SF1: a post-persist reserve failure surfaces here (policy durable,
        // grant missing) instead of a quiet success.
        let mut reservation_pending: Option<String> = None;

        // Apply updates using native proto types
        if let Some(new_config) = config_update {
            // Merge the new config with existing one to preserve unchanged fields
            if let Some(existing_config) = record.config.as_mut() {
                // Only update fields that are provided in new_config
                if !new_config.name.is_empty() {
                    existing_config.name = new_config.name;
                }
                if new_config.dimension > 0 {
                    existing_config.dimension = new_config.dimension;
                }
                if new_config.distance_metric.unwrap_or(0) != 0 {
                    existing_config.distance_metric = new_config.distance_metric;
                }
                if new_config.storage_engine.unwrap_or(0) != 0 {
                    // TD-VIPER-1 S2 (ADR-093) + the MMAP/Hybrid/experimental-
                    // gated fail-loud guarantee: the same two checks
                    // `create_collection_with_tenant_context` applies — the
                    // guard travels with the field, not just the one call
                    // site that happens to be wired today.
                    if new_config.storage_engine
                        == Some(crate::proto::proximadb_v1::StorageEngine::Viper as i32)
                    {
                        return Err(anyhow::anyhow!(
                            "VIPER was removed (ADR-093 S3) and can no longer be selected: \
                             use SST (default), NOVA (columnar analytics), HELIX, or the \
                             DataFusion/Parquet path for warehouse-shaped analytics"
                        ));
                    }
                    if let Ok(engine) = crate::proto::proximadb_v1::StorageEngine::try_from(
                        new_config.storage_engine.unwrap_or(0),
                    ) {
                        crate::storage::engines::factory::StorageFormatFactory::create_from_proto_async(
                            engine,
                        )
                        .await
                        .map_err(|error| {
                            anyhow::anyhow!("storage engine {engine:?} is unavailable: {error:#}")
                        })?;
                    }
                    existing_config.storage_engine = new_config.storage_engine;
                }
                if new_config.description.is_some() {
                    existing_config.description = new_config.description;
                }
                // TD-TIER-1 SC2: durable placement is resolved at create; a
                // later storage-path change is a migration, not a config
                // patch. It used to be silently dropped by this merge — now
                // it is an actionable rejection.
                if let Some(new_storage) = new_config.storage_config.as_ref()
                    && let Some(new_path) = new_storage.storage_path.as_deref()
                    && new_path
                        != existing_config
                            .storage_config
                            .as_ref()
                            .and_then(|s| s.storage_path.as_deref())
                            .unwrap_or_default()
                {
                    return Err(anyhow::anyhow!(
                        "storage_config.storage_path cannot be changed after create \
                         ('{new_path}'): durable placement is immutable in v1; recreate \
                         the collection at the new location to migrate it"
                    ));
                }
                // TD-TIER-1 SC3-2b: the policy-mutation surface. A different
                // class is RE-ADMITTED, not rejected: entry to PERFORMANCE
                // re-runs the SC2 placement floor on the EXISTING resolved
                // placement and PEEKS the reservation registry (default pool
                // resolvable + armed + kill switch off) BEFORE the config
                // persists — a refused update keeps the old policy unchanged.
                // The grant side effects (reserve/release) apply only AFTER
                // the catalog upsert succeeds, so a failed update can never
                // orphan a grant (the create-path lesson, applied here). A
                // same-value re-apply is an idempotent no-op (no generation
                // bump); an unknown enum number is rejected on every facade;
                // an omitted field (or UNSPECIFIED) preserves the recorded
                // class.
                if let Some(raw_class) = new_config.storage_class
                    && raw_class != 0
                {
                    let resolved =
                        crate::services::collection::storage_class::validate_storage_class_raw(
                            Some(raw_class),
                        )?;
                    let recorded =
                        crate::services::collection::storage_class::storage_class_or_balanced(
                            existing_config,
                        );
                    if resolved != recorded {
                        if resolved == crate::proto::proximadb_v1::StorageClass::Performance {
                            // SC2 floor on the existing placement: the same
                            // checks create runs, against the placement this
                            // collection already has (durable placement is
                            // immutable, so create-time admissibility carries).
                            let mut prospective_config = existing_config.clone();
                            prospective_config.storage_class = Some(resolved as i32);
                            let engine =
                                crate::services::collection::storage_class::record_storage_engine(
                                    previous_record
                                        .storage_assignment
                                        .as_ref()
                                        .map(|a| a.engine),
                                    existing_config.storage_engine,
                                );
                            let base = previous_record
                                .storage_assignment
                                .as_ref()
                                .map(|a| a.base_location.clone())
                                .unwrap_or_default();
                            let owner = previous_record
                                .config
                                .as_ref()
                                .and_then(|cfg| cfg.owner.clone())
                                .filter(|owner| !owner.is_empty());
                            let admission_tenant = owner.as_deref().map(str::to_string);
                            crate::services::collection::storage_class::check_performance_admission(
                                &prospective_config,
                                engine,
                                &base,
                                admission_tenant.as_deref(),
                            )?;
                            // Registry peek (no side effects): an unarmed or
                            // kill-switched pool refuses BEFORE the config
                            // persists. `self.reservations = None` (no pools
                            // declared) also refuses — PERFORMANCE without a
                            // reservation admission would be a silent lie.
                            match &self.reservations {
                                Some(registry) => {
                                    registry
                                        .peek_performance_admission(
                                            new_config
                                                .pool_id
                                                .as_deref()
                                                .or(existing_config.pool_id.as_deref()),
                                        )
                                        .await?
                                }
                                None => {
                                    return Err(anyhow::anyhow!(
                                        "storage_class 'performance' requires a \
                                         configured reservation pool: none is declared \
                                         ([storage.reservation_pools]); the update is \
                                         refused and the recorded policy is unchanged"
                                    ));
                                }
                            }
                        }
                        // Commit the class change + monotonic generation bump
                        // in-memory; the grant side effect applies after the
                        // durable upsert below.
                        let generation =
                            crate::services::collection::storage_class::policy_generation_or_legacy(
                                existing_config,
                            );
                        existing_config.policy_generation =
                            Some(u32::try_from(generation.saturating_add(1)).unwrap_or(u32::MAX));
                        existing_config.storage_class = Some(resolved as i32);
                        if resolved != crate::proto::proximadb_v1::StorageClass::Performance {
                            // A demoted collection has no grant to route: a
                            // stale pool_id would re-reserve a retired pool on
                            // a later re-promotion.
                            existing_config.pool_id = None;
                        }
                        policy_side_effect =
                            Some(resolved == crate::proto::proximadb_v1::StorageClass::Performance);
                    }
                }
                // TD-TIER-1 SC6 (review BLOCKER): a pool_id-only update on an
                // already-PERFORMANCE collection must take effect — the merge
                // used to live inside the class-change branch, so it silently
                // dropped (validated, reported success, grant unmoved: the
                // DTO-drop class). Hoisted: any explicit pool change re-routes
                // the live grant — the old one releases (release sweeps every
                // pool) and policy_side_effect forces the re-reserve.
                if new_config.pool_id.is_some()
                    && new_config.pool_id != existing_config.pool_id
                    && crate::services::collection::storage_class::storage_class_or_balanced(
                        existing_config,
                    ) == crate::proto::proximadb_v1::StorageClass::Performance
                {
                    // The reroute sheds the old grant and re-reserves into
                    // the NEW pool — gate it on that pool's headroom BEFORE
                    // the config persists (the pool-only path runs no class
                    // peek): a full target pool must refuse the update, not
                    // leave the collection grant-less post-persist.
                    if let Some(registry) = &self.reservations {
                        registry
                            .peek_performance_admission(new_config.pool_id.as_deref())
                            .await?;
                    }
                    existing_config.pool_id = new_config.pool_id.clone();
                    performance_pool_id = existing_config.pool_id.clone();
                    policy_side_effect = Some(true);
                    pool_reroute = true;
                } else if new_config.pool_id.is_some() {
                    existing_config.pool_id = new_config.pool_id.clone();
                    performance_pool_id = existing_config.pool_id.clone();
                }
                // TD-TIER-1 SC5: the tier governs FUTURE segment PUTs only
                // (nothing is rewritten), so a change needs no reservation
                // effects — just re-admission on the EXISTING placement,
                // refused before the config persists. Omitted/UNSPECIFIED
                // preserves the recorded tier; an unknown number is refused.
                // TD-TIER-1 SC5 residual: an EXPLICIT Some(0) CLEARS the
                // recorded tier back to the account default — set-once was
                // the old behavior. The REST v2 surface maps the literal
                // "default" to Some(0); omitted stays None (preserve).
                if let Some(raw_tier) = new_config.default_access_tier
                    && raw_tier == 0
                {
                    existing_config.default_access_tier = None;
                } else if let Some(raw_tier) = new_config.default_access_tier
                    && raw_tier != 0
                {
                    let base = previous_record
                        .storage_assignment
                        .as_ref()
                        .map(|a| a.base_location.clone())
                        .unwrap_or_default();
                    let prospective = crate::proto::proximadb_v1::CollectionConfig {
                        default_access_tier: Some(raw_tier),
                        ..Default::default()
                    };
                    crate::services::collection::storage_class::check_access_tier_admission(
                        &prospective,
                        &base,
                    )?;
                    existing_config.default_access_tier = Some(raw_tier);
                }
                // TD-TIER-1 SC6: an explicit pool on the update must name a
                // configured pool — refused BEFORE the config persists (peek
                // shape, like the class/tier checks above).
                if new_config.pool_id.is_some() {
                    let prospective_for_pool = {
                        let mut prospective = existing_config.clone();
                        if new_config.pool_id.is_some() {
                            prospective.pool_id = new_config.pool_id.clone();
                        }
                        prospective
                    };
                    let configured_pool_ids = self
                        .reservations
                        .as_ref()
                        .map(|registry| registry.configured_pool_ids())
                        .unwrap_or_default();
                    crate::services::collection::storage_class::check_pool_admission(
                        &prospective_for_pool,
                        &configured_pool_ids,
                    )?;
                }
                if !new_config.tags.is_empty() {
                    existing_config.tags = new_config.tags;
                }
                if new_config.owner.is_some() {
                    existing_config.owner = new_config.owner;
                }
                // Ownership is not client-updatable: keep the recorded owner
                // signals exactly as they were.
                if let Some(previous) = previous_record.config.as_ref() {
                    proximadb_tenant::ownership::carry_over_owner(previous, existing_config);
                }
                // TD-CATREPLACE-1: a schema update (marked by the record-schema
                // block `apply_schema_update` always sets) carries the
                // authoritative FULL list — replace it even when empty, so a
                // removed filterable column stops being served. A raw config
                // patch without that intent — including one that only flips
                // `enable_proxima_record` — keeps the legacy non-empty merge.
                let schema_update_intent = new_config.record_schema.is_some();
                if schema_update_intent || !new_config.filterable_columns.is_empty() {
                    existing_config.filterable_columns = new_config.filterable_columns.clone();
                }
                // TD-GRPCSCHEMA-2: a schema update carries the authoritative
                // record-mode block too — before, the merge DROPPED
                // `enable_proxima_record`/`record_schema` (and the text-column
                // projection), so record mode could never be enabled after
                // create, no matter how many schema updates ran.
                if schema_update_intent {
                    existing_config.enable_proxima_record = new_config.enable_proxima_record;
                    existing_config.record_schema = new_config.record_schema.clone();
                    existing_config.text_columns = new_config.text_columns.clone();
                    existing_config.text_storage_configs = new_config.text_storage_configs.clone();
                }
                // Add other fields as needed
            } else {
                // No existing config: use the new one, but a storage class
                // cannot ride this defensive branch — it would bypass the
                // entire policy surface (SC2 floor, registry peek,
                // generation, grant effects). Refuse it explicitly.
                if new_config.storage_class.is_some_and(|class| class != 0)
                    || new_config.default_access_tier.is_some_and(|tier| tier != 0)
                    || new_config.pool_id.is_some()
                {
                    return Err(anyhow::anyhow!(
                        "storage_class / default_access_tier / pool_id cannot be set on a \
                         record without a recorded config; recreate the collection \
                         instead"
                    ));
                }
                record.config = Some(new_config);
            }
        }

        // Update timestamp
        record.updated_at = chrono::Utc::now().timestamp_millis();

        // Validate both keys before touching the source. An alias of the same
        // key is an in-place update. A real move refuses a taken destination
        // and carries the old schema, identity and statistics with it.
        let from = Self::collection_asset_identifier(&previous_record)?;
        self.write_collection_catalog_asset(&record, None, Some(&from))
            .await
            .context("Failed to update collection catalog metadata")?;

        // TD-TIER-1 SC3-2b: the policy is durable — now apply the grant side
        // effect. Entry's reserve failure here is a recorded SC4
        // reconciliation residual (policy persisted as performance without a
        // grant; status stays NOT_ACTIVE and re-admission heals it) — the
        // inverse ordering (grant before persist) could ORPHAN a grant,
        // which is strictly worse.
        if let Some(to_performance) = policy_side_effect
            && let Some(registry) = &self.reservations
        {
            let collection_id = previous_record.id.clone();
            let owner = previous_record
                .config
                .as_ref()
                .and_then(|cfg| cfg.owner.clone())
                .filter(|owner| !owner.is_empty());
            let now = chrono::Utc::now().timestamp();
            if to_performance {
                let tenant = owner
                    .clone()
                    .unwrap_or_else(|| Self::DEFAULT_VERSION_TENANT.to_string());
                if pool_reroute {
                    // The old grant may live in ANY pool: release everywhere
                    // (idempotent) so the re-reserve lands in the new pool
                    // without double-charging capacity. The grant's ledger key
                    // is the CREATE-time version_tenant, which can diverge from
                    // the owner recorded later — release BOTH keys like the
                    // delete path does (a single-key release would leave the
                    // old grant live: double charge, double billing).
                    if let Some(owner) = owner.as_deref() {
                        registry
                            .release_for_collection(owner, &collection_id, now)
                            .await;
                    }
                    registry
                        .release_for_collection(Self::DEFAULT_VERSION_TENANT, &collection_id, now)
                        .await;
                }
                // SC4-2: protection prefixes from the record's own storage
                // assignment (the exact base + typed triple flush uses).
                let protect_prefixes = previous_record
                    .storage_assignment
                    .as_ref()
                    .map(|sa| {
                        crate::services::collection::storage_class::residency_prefixes(
                            &sa.base_location,
                            &collection_id,
                            crate::storage::trait_components::path_resolver::typed_identity_from_storage_assignment(
                                Some(sa),
                            ),
                        )
                    })
                    .unwrap_or_default();
                if protect_prefixes.is_empty() {
                    warn!(
                        "TD-TIER-1 SC4: collection {collection_id} has no storage assignment; \
                         its grant charges capacity but protects no cached data"
                    );
                }
                if let Err(error) = registry
                    .reserve_for_performance(
                        &tenant,
                        &collection_id,
                        now,
                        &protect_prefixes,
                        performance_pool_id.as_deref(),
                    )
                    .await
                {
                    // The policy is durable but unreserved (peek→reserve
                    // window): the caller must SEE it, not just the log —
                    // success stays true (the update persisted) with an
                    // explicit error_code.
                    warn!(
                        "TD-TIER-1 SC3: post-persist reserve failed for {collection_id}: \
                         {error} (policy recorded; SC4 reconciliation re-admits)"
                    );
                    reservation_pending = Some(error.to_string());
                } else {
                    // SC4-4: segments published before this class change
                    // become resident in the background.
                    crate::storage::engines::sst::segment_io::spawn_warm_prefixes(
                        self.filesystem_factory.clone(),
                        protect_prefixes.clone(),
                    );
                }
            } else {
                if let Some(owner) = owner.as_deref() {
                    registry
                        .release_for_collection(owner, &collection_id, now)
                        .await;
                }
                registry
                    .release_for_collection(Self::DEFAULT_VERSION_TENANT, &collection_id, now)
                    .await;
            }
        }

        info!(
            "✅ Collection updated: {} in {}μs",
            identifier,
            start_time.elapsed().as_micros()
        );

        // Bump the corpus_version so corpus-version-keyed caches invalidate after
        // the schema change. `update_collection` carries no tenant context, so it
        // keys by the default bucket (consistent with reads). A rename bumps both
        // the new and the previous name so a read of either key reloads.
        let new_name = record
            .config
            .as_ref()
            .map(|c| c.name.as_str())
            .unwrap_or(identifier);
        let _ = Self::bump_corpus_versions(Self::DEFAULT_VERSION_TENANT, new_name).await;
        if let Some(prev_name) = previous_record.config.as_ref().map(|c| c.name.as_str())
            && prev_name != new_name
        {
            let _ = Self::bump_corpus_versions(Self::DEFAULT_VERSION_TENANT, prev_name).await;
        }

        // NIT6: recompute the status projection so the response carries the
        // NEW class's status, not the read-time snapshot.
        if let Some(config) = record.config.as_ref() {
            record.storage_class_status =
                Some(crate::services::collection::storage_class::storage_class_status(config));
        }

        // Record is already a proto Collection, no conversion needed
        let collection = record;

        Ok(CollectionServiceResponse {
            success: true,
            collection: Some(collection),
            storage_path: None,
            // error_message removed -  None,
            error_code: reservation_pending
                .map(|message| format!("RESERVATION_ADMISSION_PENDING: {message}")),
            processing_time_us: start_time.elapsed().as_micros() as i64,
        })
    }

    /// The catalog this service reads/writes collection assets through, if wired.
    /// Used to make the catalog the WAL/recovery collection-resolution authority.
    pub fn catalog_manager(&self) -> Option<Arc<CatalogManager>> {
        self.catalog_manager.clone()
    }

    /// Resolve compression configuration based on SDK request and server defaults
    fn resolve_compression_config(
        &self,
        requested: Option<&crate::proto::proximadb_v1::CompressionConfig>,
        _storage_engine: i32,
    ) -> Option<crate::proto::proximadb_v1::CompressionConfig> {
        use crate::proto::proximadb_v1::{CompressionAlgorithm, CompressionConfig};

        // If compression explicitly requested, validate and use it
        if let Some(config) = requested {
            // Validate compression level if specified
            if let Some(level) = config.level
                && let Ok(CompressionAlgorithm::CompressionZstd) =
                    CompressionAlgorithm::try_from(config.algorithm)
                && !(1..=22).contains(&level)
            {
                warn!("Invalid ZSTD compression level {}, using default 3", level);
                return Some(CompressionConfig {
                    algorithm: config.algorithm,
                    level: Some(3),
                    adaptive: config.adaptive,
                    min_ratio: config.min_ratio,
                    enable_quantization: config.enable_quantization,
                    quantization_type: config.quantization_type.clone(),
                    normalization_method: config.normalization_method.clone(),
                    block_size_kb: config.block_size_kb,
                    dynamic_block_sizing: config.dynamic_block_sizing,
                });
            }
            return Some(config.clone());
        }

        // SDK-DRIVEN COMPRESSION (2025-08-06): No server defaults!
        // Compression must be specified by the SDK/client
        // Return None to indicate no compression if not specified by SDK
        None

        // SDK-DRIVEN: All compression config removed from server.
        // Compression is 100% controlled by SDK/client through collection metadata.
    }

    /// Update collection compression configuration
    pub async fn update_collection_compression(
        &self,
        identifier: &str,
        compression: &crate::proto::proximadb_v1::CompressionConfig,
    ) -> Result<CollectionServiceResponse> {
        let start_time = std::time::Instant::now();
        // SF2 (SC3-2b review): same full-record RMW discipline as
        // update_stats/update_collection — the policy mutation's ordering
        // contract rests on one writer at a time.
        let _rmw = COLLECTION_CONFIG_RMW.lock().await;

        // Get existing collection
        let collection = match self.collection(identifier).await? {
            Some(c) => c,
            None => {
                return Ok(CollectionServiceResponse::error(
                    format!(
                        "COLLECTION_NOT_FOUND: Collection '{}' not found",
                        identifier
                    ),
                    start_time.elapsed().as_micros() as i64,
                ));
            }
        };

        // Update compression config (now in storage_config)
        let mut updated_collection = collection.clone();
        if let Some(ref mut config) = updated_collection.config {
            // Ensure storage_config exists
            if config.storage_config.is_none() {
                config.storage_config = Some(crate::proto::proximadb_v1::StorageConfig::default());
            }
            // Set compression in storage_config
            if let Some(ref mut storage_config) = config.storage_config {
                storage_config.compression = Some(compression.algorithm);
            }
        }

        // Store the updated collection in the catalog (the sole authority).
        self.upsert_collection_catalog_asset(&updated_collection, None)
            .await
            .context("Failed to update collection compression in catalog")?;

        info!(
            "✅ Updated compression for collection {}: algorithm={}, level={:?}",
            identifier, compression.algorithm, compression.level
        );

        Ok(CollectionServiceResponse {
            success: true,
            collection: Some(updated_collection),
            storage_path: None,
            // error_message removed -  None,
            error_code: None,
            processing_time_us: start_time.elapsed().as_micros() as i64,
        })
    }

    /// Validate collection configuration
    #[allow(dead_code)]
    fn validate_collection_config(&self, config: &CollectionConfig) -> Result<()> {
        if config.name.is_empty() {
            return Err(anyhow::anyhow!("Collection name cannot be empty"));
        }

        if config.name.len() > 255 {
            return Err(anyhow::anyhow!(
                "Collection name too long (max 255 characters)"
            ));
        }

        if config.dimension == 0 {
            return Err(anyhow::anyhow!("Dimension must be positive"));
        }

        if config.dimension > 65536 {
            return Err(anyhow::anyhow!("Dimension too large (max 65536)"));
        }

        // Validate name contains only allowed characters
        if !config
            .name
            .chars()
            .all(|c| c.is_alphanumeric() || c == '_' || c == '-' || c == '.')
        {
            return Err(anyhow::anyhow!(
                "Collection name contains invalid characters (only alphanumeric, _, -, . allowed)"
            ));
        }

        Ok(())
    }

    /// Mint a new collection's id and its typed identity
    /// `(account_u32, namespace_u16, collection_u32)`, BEFORE storage-dir
    /// creation.
    ///
    /// ADR-031: the collection id is the catalog's stable `object_id` (u64)
    /// as a decimal string, drawn from the one sequence relational DDL also
    /// uses. An identity authority mints both and reserves them durably in
    /// ONE catalog commit (`allocate_collection_identity`): storage is built
    /// under them before any row records them, so a restart must never
    /// re-issue them. A failed reservation refuses the create; it never falls
    /// back to the legacy storage path.
    ///
    /// Scope the allocator exactly as catalog write and restart do. The
    /// account is the first level of the key and the namespace includes
    /// that level. The storage context may be absent even for a named owner.
    ///
    /// A catalog that is no identity authority (federated/external) keeps the
    /// compatibility allocator; no catalog at all means no typed identity.
    async fn mint_collection_identity(
        &self,
        key: &crate::catalog::TableIdentifier,
    ) -> Result<(String, Option<CollectionIdentity>)> {
        let Some(catalog_manager) = self.catalog_manager.as_ref() else {
            return Ok((generate_numeric_collection_id(), None));
        };
        let account = key
            .namespace
            .first()
            .context("collection key has no tenant")?;
        let namespace_key = key.namespace.join(".");
        let to_identity = |triple: (u32, u16, u32)| CollectionIdentity {
            account_id: triple.0,
            namespace_id: triple.1,
            collection_id: triple.2,
        };

        let catalog = catalog_manager.default_catalog().await?;
        if let Some((object_id, triple)) = catalog
            .allocate_collection_identity(account, &namespace_key)
            .await?
        {
            return Ok((object_id.to_string(), triple.map(to_identity)));
        }

        // Compatibility for federated/external catalogs that do not own a
        // native object-id sequence. Refresh the legacy allocator from any
        // observable persisted floor before minting locally.
        if let Some(max_object_id) = catalog.max_object_id().await? {
            recover_collection_id_floor(max_object_id);
        }
        let triple = catalog
            .mint_collection_typed_identity(account, &namespace_key)
            .await?;
        Ok((generate_numeric_collection_id(), triple.map(to_identity)))
    }

    /// Create storage directories for a new collection
    ///
    /// For multi-tenant deployments, paths are isolated under `{base}/tenants/{tenant_id}/`.
    /// ADR-031 Phase 4c: when `typed_identity` is `Some`, the data/wal/index
    /// dirs are created at the typed account-rooted path
    /// (`{base}/accounts/{base62}/…/{sub}`) instead of the tenant/legacy path.
    /// `None` keeps the legacy `StoragePath::collection_*_path_with_tenant`
    /// (byte-identical, mixed-read-safe).
    /// `tenant_base_location` is the TENANT-SCOPED base the storage
    /// assignment records (`{base}/tenants/{id}` for a tenant) — the base
    /// every reader and writer of the collection resolves paths from.
    async fn create_storage_directories(
        &self,
        tenant_base_location: &str,
        collection_name: &str,
        collection_uuid: &str,
        tenant_id: Option<&str>,
        typed_identity: Option<CollectionIdentity>,
    ) -> Result<Vec<StorageComponentType>> {
        let base_location = tenant_base_location;
        let tenant_info = tenant_id.unwrap_or("(default)");
        info!(
            "🏗️ Creating storage directories for collection {} (UUID: {}, tenant: {}) at base: {}",
            collection_name, collection_uuid, tenant_info, base_location
        );

        let mut created_components = Vec::new();

        // Typed layout `{base}/accounts/{a}/{n}/{c}/…` or legacy
        // `{base}/{uuid}/…`, both under the tenant-scoped base. The typed
        // branch used to take the RAW base while flush wrote under the
        // tenant-scoped one, so a tenant's typed directories were created
        // where no segment ever landed.
        let (write_buffer_dir, data_dir, indexes_dir) =
            collection_storage_dirs(base_location, collection_uuid, typed_identity);

        // Create directories
        if let Ok(filesystem) = self.filesystem_factory.get_filesystem(base_location) {
            // Create WAL directory
            if let Err(e) = filesystem.create_dir_all(&write_buffer_dir).await {
                warn!(
                    "⚠️ Failed to create WAL directory {}: {}",
                    write_buffer_dir, e
                );
            } else {
                debug!("Created WAL storage directory: {}", write_buffer_dir);
                created_components.push(StorageComponentType::Wal);
            }

            // Create data directory (flat structure for unified compaction framework)
            if let Err(e) = filesystem.create_dir_all(&data_dir).await {
                warn!("⚠️ Failed to create data directory {}: {}", data_dir, e);
            } else {
                debug!("Created data storage directory: {}", data_dir);
                created_components.push(StorageComponentType::Storage);
            }

            // Create index directory
            if let Err(e) = filesystem.create_dir_all(&indexes_dir).await {
                warn!("⚠️ Failed to create index directory {}: {}", indexes_dir, e);
            } else {
                debug!("Created index storage directory: {}", indexes_dir);
                created_components.push(StorageComponentType::Index);
            }
        } else {
            return Err(anyhow::anyhow!(
                "Failed to get filesystem for location: {}",
                base_location
            ));
        }

        info!(
            "🏗️ Created {} storage components for collection {} at location {}",
            created_components.len(),
            collection_name,
            base_location
        );
        Ok(created_components)
    }

    /// Delete the files of a collection that is out of the catalog; `None` when
    /// its location is another system's. The removal starts with this call, in a
    /// task of its own: nothing else deletes these files, so it must not end
    /// with a caller that goes away. The returned future waits for it.
    #[cfg(test)]
    fn cleanup_storage_directories(
        &self,
        collection_name: &str,
        collection: Option<&Collection>,
    ) -> impl std::future::Future<Output = Result<usize>> + use<> {
        let removal = match collection {
            Some(collection) => self.start_storage_removal(collection_name, collection),
            None => {
                info!("{collection_name} is over another system's files: none is deleted");
                Ok(None)
            }
        };
        async move {
            let Some(removal) = removal? else {
                return Ok(0);
            };
            let failures = removal
                .await
                .context("the removal of the collection's files stopped")?;
            anyhow::ensure!(
                failures.is_empty(),
                "Failed to delete collection directory: {}",
                failures.join("; ")
            );
            Ok(3) // All components deleted
        }
    }

    /// The task answers with the roots it could not delete.
    #[cfg(test)]
    fn start_storage_removal(
        &self,
        collection_name: &str,
        collection: &Collection,
    ) -> Result<Option<tokio::task::JoinHandle<Vec<String>>>> {
        // Any other id would name a directory that is not this collection's
        // alone: the one of every collection, or one outside of it.
        let id = collection.id.as_str();
        anyhow::ensure!(
            !matches!(id, "" | "." | "..") && !id.contains(['/', '\\']),
            "collection {collection_name}: {id:?} names no directory of its own, nothing is deleted"
        );
        let Some(assignment) = &collection.storage_assignment else {
            debug!("📂 No storage assignment found for collection {collection_name}");
            return Ok(None);
        };
        let roots = collection_storage_roots(
            &assignment.base_location,
            &collection.id,
            crate::storage::trait_components::path_resolver::typed_identity_from_storage_assignment(
                Some(assignment),
            ),
        );
        if roots.is_empty() {
            return Ok(None);
        }
        let filesystem_factory = Arc::clone(&self.filesystem_factory);
        let owner = proximadb_tenant::effective_owner(collection);
        Ok(Some(tokio::spawn(
            crate::storage::retirement::retire_dropped_prefixes_scoped(
                filesystem_factory,
                roots,
                owner,
            ),
        )))
    }

    async fn upsert_collection_catalog_asset(
        &self,
        collection: &Collection,
        typed_identity: Option<CollectionIdentity>,
    ) -> Result<()> {
        self.write_collection_catalog_asset(collection, typed_identity, None)
            .await
    }

    async fn replace_collection_schema(
        catalog: &dyn proximadb_catalog::Catalog,
        from: &crate::catalog::TableIdentifier,
        to: &crate::catalog::TableIdentifier,
        schema: crate::catalog::CatalogTableSchema,
    ) -> Result<()> {
        if from == to {
            catalog.replace_table(to, schema).await?;
        } else {
            proximadb_catalog::collection_keys::move_collection_entry_with_schema(
                catalog,
                from,
                to,
                Some(schema),
            )
            .await?;
        }
        Ok(())
    }

    async fn write_collection_catalog_asset(
        &self,
        collection: &Collection,
        typed_identity: Option<CollectionIdentity>,
        previous: Option<&crate::catalog::TableIdentifier>,
    ) -> Result<()> {
        let Some(catalog_manager) = &self.catalog_manager else {
            return Ok(());
        };

        let Some(config) = collection.config.as_ref() else {
            return Ok(());
        };

        let catalog = catalog_manager.default_catalog().await?;
        // TD-COLLNAME-1: the entry is keyed by its owning tenant (namespace
        // level 0), so two tenants' collections of one name are two entries.
        // Read the original key on rename so a rejected schema cannot
        // strand the old metadata under the new name.
        let identifier = Self::collection_asset_identifier(collection)?;
        let source = previous.unwrap_or(&identifier);

        if !catalog.namespace_exists(&identifier.namespace).await? {
            // TD-CAT-2a (audit gap G6): record the owning tenant on the persisted
            // namespace; level 0 of the key is that tenant.
            catalog
                .create_namespace_for_tenant(
                    &identifier.namespace,
                    std::collections::HashMap::new(),
                    identifier.namespace.first().map(String::as_str),
                )
                .await?;
        }

        let mut schema =
            crate::storage::metadata::collection_mapping::catalog_schema_from_collection(
                collection,
            )?;
        // ADR-031 allocator unification: pre-set `schema.object_id` from the
        // collection's numeric id so `create_table` ADOPTS it
        // (`mint_object_id(Some)` raises the floor + returns the id) instead of
        // minting a separate one. Result: `schema.object_id == collection.id`'s
        // oid — one identity per collection, not two divergent ones.
        // Only the fresh-create path (`create_table(schema)` below) is affected;
        // the existing-table path preserves its already-minted object_id. Legacy
        // UUID collection.ids don't parse → leave None (create_table mints fresh,
        // un-unified — mixed-read-safe).
        if let Ok(oid) = collection.id.parse::<u64>() {
            schema.object_id = Some(oid);
        }
        // ADR-031 Phase 4c: stamp the pre-minted typed identity onto the schema
        // so the persisted `stable_namespace_id`/`stable_collection_id` match
        // the typed DATA path that `create_storage_directories` just created.
        // `create_table`→`mint_stable_identity` then preserves these (idempotent
        // via `resolve_typed_triple`'s `existing_*` short-circuit — no double-mint).
        // `None` (update/import paths, or env OFF) leaves them unset → legacy path
        // (mixed-read-safe). This is the ONLY channel from the manager's pre-mint
        // into the catalog schema (the proto `Collection` carries no properties map).
        if let Some(id) = typed_identity {
            schema.stable_namespace_id = Some(id.namespace_id);
            schema.stable_collection_id = Some(id.collection_id);
        }
        // ADR-047 / TD-TBL-1 + ADR-048 P1: the fresh `schema` above is rebuilt
        // from the narrow `Collection` config, which cannot carry the canonical
        // ProximaType columns. Capture any existing canonical schema — both the
        // legacy `collection.canonical_schema` property AND the typed 200+
        // columns (ADR-048) — so they can be re-attached below; otherwise an
        // unrelated `update_collection` (e.g. an index-param tweak) would
        // silently drop the canonical schema.
        let mut preserved_canonical_schema: Option<String> = None;
        let mut preserved_canonical_columns: Vec<_> = Vec::new();
        let mut preserved_owned_prefixes: Vec<proximadb_catalog::OwnedStoragePrefix> = Vec::new();
        let exists = catalog.table_exists(source).await?;
        anyhow::ensure!(
            exists || previous.is_none(),
            "source collection no longer exists"
        );
        if exists {
            let mut existing = catalog.get_table(source).await?;
            anyhow::ensure!(
                previous.is_none()
                    || existing.properties.get("collection.id") == Some(&collection.id),
                "source collection changed during update"
            );
            if let Some(id) = existing.properties.get("collection.id") {
                anyhow::ensure!(
                    id == &collection.id,
                    "collection '{}' already exists with a different id",
                    config.name
                );
                // A partial update must not mint a new identity. Imported rows
                // can have a different object id than their collection id.
                schema.object_id = existing.object_id.or(schema.object_id);
                schema.stable_namespace_id =
                    existing.stable_namespace_id.or(schema.stable_namespace_id);
                schema.stable_collection_id = existing
                    .stable_collection_id
                    .or(schema.stable_collection_id);
                for column in &mut schema.columns {
                    if let Some(old) = existing.columns.iter().find(|c| c.name == column.name) {
                        column.object_id = old.object_id;
                    }
                }
                for index in &mut schema.indexes {
                    if let Some(old) = existing.indexes.iter().find(|i| i.name == index.name) {
                        index.object_id = old.object_id;
                    }
                }
            }
            // A pgwire table owns its relational schema. Once adopted it also
            // carries collection provenance, so asset.kind alone cannot tell
            // us it is safe to rebuild from the narrower collection config.
            let adopted = is_adopted_table(&existing);
            // A metadata-only update must not regenerate layouts or erase
            // projections (including the discovery snapshot), primary-pod
            // placement, and other metadata owned by the catalog.
            let metadata_only = existing.properties.contains_key("collection.id")
                && typed_identity.is_none()
                && existing
                    .properties
                    .get("collection.config_json")
                    .and_then(|json| serde_json::from_str::<CollectionConfig>(json).ok())
                    .is_some_and(|mut old| {
                        old.name.clone_from(&config.name);
                        old.description.clone_from(&config.description);
                        old.tags.clone_from(&config.tags);
                        old.owner.clone_from(&config.owner);
                        old == *config
                    });
            if adopted || metadata_only {
                existing.properties.extend(schema.properties);
                if adopted {
                    existing
                        .properties
                        .insert(ADOPTED_TABLE_PROPERTY.into(), "true".into());
                } else {
                    // An entry written before collections were marked as
                    // vector data (TD-SQLCOLL-1).
                    existing.workload_profile = schema.workload_profile;
                    existing.storage_specialization = schema.storage_specialization;
                }
                existing.updated_at_ms = collection.updated_at;
                return Self::replace_collection_schema(
                    catalog.as_ref(),
                    source,
                    &identifier,
                    existing,
                )
                .await;
            }
            preserved_canonical_schema = existing
                .properties
                .get(crate::storage::metadata::collection_mapping::CANONICAL_SCHEMA_PROPERTY)
                .cloned();
            // TD-GRPCCREATE-1: include declarations folded into reserved columns,
            // which the rebuild below would otherwise lose.
            preserved_canonical_columns =
                crate::storage::metadata::collection_mapping::declared_canonical_columns(
                    &existing.columns,
                );
            preserved_owned_prefixes = existing.owned_prefixes.clone();
            if existing
                .properties
                .get("asset.kind")
                .is_none_or(|kind| kind != "collection")
            {
                existing
                    .properties
                    .insert("asset.kind".to_string(), "collection".to_string());
                existing.properties.insert(
                    proximadb_catalog::table_properties::COLLECTION_PROVENANCE_PROPERTY.to_string(),
                    proximadb_catalog::table_properties::COLLECTION_PROVENANCE_VALUE.to_string(),
                );
                existing
                    .properties
                    .insert("asset.capability.vector".to_string(), "true".to_string());
                existing
                    .properties
                    .insert("collection.id".to_string(), collection.id.clone());
                existing
                    .properties
                    .insert("collection.name".to_string(), config.name.clone());
                existing
                    .properties
                    .insert("vector.dimension".to_string(), config.dimension.to_string());
                // TD-COLLTIME-1: proto is milliseconds now — no µs→ms adapter.
                existing.updated_at_ms = collection.updated_at;
                crate::storage::metadata::collection_mapping::install_backing_storage(
                    &mut existing,
                    &schema,
                )?;

                // TD-METERDIR-1 step 14: carry the creating tenant onto the row
                // being adopted. Only a row that records no owner is stamped; a
                // row another tenant owns is refused, never re-owned. A request
                // that learned no tenant leaves the recorded owner alone.
                let creating = proximadb_tenant::collection_owner(collection);
                let recorded = proximadb_tenant::collection_entry_owner(
                    existing.properties.get("owner").map(String::as_str),
                    existing.properties.get("tags").map(String::as_str),
                );
                match (&creating, &recorded) {
                    (
                        proximadb_tenant::CollectionOwner::Tenant(tenant),
                        proximadb_tenant::CollectionOwner::Unattributed,
                    ) => {
                        existing
                            .properties
                            .insert("owner".to_string(), tenant.clone());
                        existing
                            .properties
                            .insert("tags".to_string(), config.tags.join(","));
                    }
                    _ => {
                        // An unscoped create belongs to the default tenant.
                        // Adopting another owner's SQL row at that key would
                        // produce an entry that the next startup refuses.
                        let tenant = proximadb_catalog::collection_keys::owner_tenant(&creating);
                        anyhow::ensure!(
                            tenant.is_some()
                                && tenant
                                    == proximadb_catalog::collection_keys::owner_tenant(&recorded),
                            "table '{}' already belongs to another tenant; it cannot become a collection for this tenant",
                            config.name
                        );
                    }
                }

                existing
                    .properties
                    .insert(ADOPTED_TABLE_PROPERTY.into(), "true".into());
                // TD-GRPCCREATE-1 validates first; TD-CATREPLACE-1 replaces in
                // place — no drop window in which the collection has no table.
                return Self::replace_collection_schema(
                    catalog.as_ref(),
                    source,
                    &identifier,
                    existing,
                )
                .await;
            }
        }
        // TD-GRPCCREATE-1: the rebuilt reserved band can now hold a name the
        // declared schema also has (a column turned filterable). Merge with the
        // same rule as `set_collection_schema_columns`, and validate BEFORE
        // dropping the existing table: a rejected schema must never cost the
        // collection its table.
        if !preserved_canonical_columns.is_empty() {
            crate::storage::metadata::collection_mapping::merge_canonical_band(
                &mut schema,
                preserved_canonical_columns,
            )?;
        }
        if let Some(canonical) = preserved_canonical_schema {
            schema.properties.insert(
                crate::storage::metadata::collection_mapping::CANONICAL_SCHEMA_PROPERTY.to_string(),
                canonical,
            );
        }
        // Preserve any previously recorded owned prefixes (e.g. warehouse
        // publications, derived caches) across full-schema rebuild updates.
        for prefix in preserved_owned_prefixes {
            schema.record_owned_prefix(prefix);
        }
        if exists {
            Self::replace_collection_schema(catalog.as_ref(), source, &identifier, schema).await?;
        } else {
            // A fresh create must never overwrite a concurrent winner.
            catalog.create_table(&identifier, schema).await?;
        }
        Ok(())
    }

    /// Remove the collection's catalog entry and return the dropped schema so
    /// [`proximadb_catalog::decide_drop`] determines which prefixes to delete
    /// (ADR-106 D1). Returns `Ok(None)` when no catalog is attached.
    async fn drop_collection_catalog_asset(
        &self,
        collection: &Collection,
    ) -> Result<Option<proximadb_catalog::CatalogTableSchema>> {
        let Some(catalog_manager) = &self.catalog_manager else {
            return Ok(None);
        };

        if collection.config.is_none() {
            return Ok(None);
        }

        let catalog = catalog_manager.default_catalog().await?;
        // TD-CAT-2b (S3a): mirror the write-side scoping so a drop targets the
        // same tenant-prefixed asset the upsert created.
        let identifier = Self::collection_asset_identifier(collection)?;
        let current = catalog.get_table(&identifier).await?;
        anyhow::ensure!(
            current.properties.get("collection.id") == Some(&collection.id),
            "collection changed before delete"
        );
        anyhow::ensure!(
            catalog.drop_table(&identifier, false).await?,
            "collection no longer exists"
        );
        Ok(Some(current))
    }

    async fn list_collections_from_catalog(&self) -> Result<Vec<Collection>> {
        let Some(catalog_manager) = &self.catalog_manager else {
            return Ok(Vec::new());
        };
        read_collections_from_catalog(catalog_manager, CollectionScan::Listing).await
    }
}

/// System-wide monotonic allocator for collection object_ids (ADR-031).
/// One sequence for all collections across all tenants — globally unique,
/// never reused. Recovered on restart by scanning existing collection IDs.
static COLLECTION_ID_ALLOCATOR: std::sync::OnceLock<proximadb_catalog::id_allocator::IdAllocator> =
    std::sync::OnceLock::new();

/// Generate a stable, monotonic collection ID as the **decimal** `object_id`.
///
/// ADR-031 representation rule: the `object_id` is `u64` in-memory (numeric —
/// the canonical identity, never stringified for keying/lookup). Its
/// client-facing string form (the `collection.id` API field) is the **decimal**
/// `object_id` — numeric, opaque, JSON-safe. The **base62** encoding is reserved
/// strictly for object-store *path segments* (`DrCollectionPath`), where
/// zero-padded base62 gives lexicographic S3 LIST order; it is NOT used for the
/// `collection.id` variable.
fn generate_numeric_collection_id() -> String {
    let allocator =
        COLLECTION_ID_ALLOCATOR.get_or_init(proximadb_catalog::id_allocator::IdAllocator::default);
    allocator.allocate().to_string()
}

/// ADR-031: recover the collection ID allocator floor from existing collections.
///
/// Call at startup (after scanning existing collection IDs) with
/// `max(existing decimal object_id)` to prevent ID reuse after restart.
/// The `OnceLock` allocator is initialized (if not already) and its floor raised
/// so subsequent `generate_numeric_collection_id` calls never produce an ID
/// that's already on disk.
///
/// **Usage** (in server/embedded startup):
/// ```ignore
/// let max_existing = collections.iter()
///     .filter_map(|c| c.id.parse::<u64>().ok())
///     .max()
///     .unwrap_or(0);
/// recover_collection_id_floor(max_existing);
/// ```
pub fn recover_collection_id_floor(max_existing: u64) {
    let allocator =
        COLLECTION_ID_ALLOCATOR.get_or_init(proximadb_catalog::id_allocator::IdAllocator::default);
    allocator.raise_floor(max_existing + 1);
}

#[cfg(test)]
mod adr031_collection_id_tests {
    use super::{generate_numeric_collection_id, recover_collection_id_floor};

    #[test]
    fn collection_id_is_numeric_not_uuid() {
        let id = generate_numeric_collection_id();
        // ADR-031: collection.id is the decimal object_id (u64) — NOT a UUID.
        // UUIDs contain dashes (`-`); a decimal u64 is `[0-9]+` with no dashes.
        assert!(
            !id.contains('-'),
            "collection ID must not be a UUID (no dashes), got: {id}"
        );
        // Must parse as a valid decimal u64.
        let parsed: u64 = id
            .parse()
            .expect("collection ID must be a valid decimal object_id");
        assert!(parsed > 0, "object_id must be positive, got: {parsed}");
    }

    #[test]
    fn collection_ids_are_monotonic() {
        let a = generate_numeric_collection_id();
        let b = generate_numeric_collection_id();
        let oid_a: u64 = a.parse().expect("parse a");
        let oid_b: u64 = b.parse().expect("parse b");
        assert!(
            oid_b > oid_a,
            "consecutive object_ids must be monotonic: {oid_a} -> {oid_b}"
        );
    }

    #[test]
    fn recover_collection_id_floor_prevents_reuse() {
        // ADR-031: after restart, the allocator must not reuse IDs below the
        // recovered floor. Simulate: raise floor to 100000, then allocate —
        // the result must parse to > 100000.
        recover_collection_id_floor(100_000);
        let id = generate_numeric_collection_id();
        let oid: u64 = id.parse().expect("parse");
        assert!(
            oid > 100_000,
            "after recovery to floor=100001, allocated ID must be > 100000, got {oid}"
        );
    }
}

/// Per-tenant system-catalog hot-cache pool (ADR-035 D2 / TD-SC-1b): a shared
/// byte budget across tenants with a 1 MB/tenant ceiling. 256 MB ⇒ ~256
/// concurrently-active tenants at the ceiling; a single-tenant deployment uses
/// only the one `"default"` bucket (≤1 MB).
const SYSCAT_CACHE_POOL_BYTES: u64 = 256 * 1024 * 1024;

/// System-scope read of one collection asset by id or name (TD-COLLNAME-1).
/// An id matches whoever owns it. A name matches the collections whose name
/// denotes the same tenant-relative identifier (`x` and `default.x` alike);
/// when several tenants hold it the lookup is an error, never a pick. Free
/// function (depends only on the catalog manager) so it can back BOTH the
/// `CollectionService` method and the hot-cache's inner source **without a
/// self-referential `Arc` cycle** (the cache must not hold the service that
/// holds the cache).
pub(in crate::services) async fn read_collection_asset(
    catalog_manager: &CatalogManager,
    identifier: &str,
) -> Result<Option<Collection>> {
    let collections =
        read_collections_from_catalog(catalog_manager, CollectionScan::Resolution).await?;
    if let Some(collection) = collections.iter().find(|c| c.id == identifier) {
        return Ok(Some(collection.clone()));
    }
    let wanted = proximadb_catalog::collection_keys::collection_name_identifier(identifier);
    let mut named = collections.into_iter().filter(|collection| {
        collection.config.as_ref().is_some_and(|config| {
            proximadb_catalog::collection_keys::collection_name_identifier(&config.name) == wanted
        })
    });
    let Some(first) = named.next() else {
        return Ok(None);
    };
    let holders = 1 + named.count();
    if holders > 1 {
        anyhow::bail!(
            "collection name '{identifier}' is held by {holders} tenants; a system lookup \
             must name the collection by id (TD-COLLNAME-1)"
        );
    }
    Ok(Some(first))
}

/// Id-only system read of one collection asset (TD-COLLNAME-1 PR-2): the
/// collection whose object id is exactly `id`, whoever owns it. Nothing is
/// matched by name, so the internal lookup (`collection_internal`) can never
/// pick a tenant's collection by a name it holds.
pub(in crate::services) async fn read_collection_asset_by_id(
    catalog_manager: &CatalogManager,
    id: &str,
) -> Result<Option<Collection>> {
    Ok(
        read_collections_from_catalog(catalog_manager, CollectionScan::Resolution)
            .await?
            .into_iter()
            .find(|collection| collection.id == id),
    )
}

/// Tenant-scope read of one collection asset (TD-COLLNAME-1): a name is read
/// from `tenant`'s own catalog key only; an id resolves only to a collection
/// `tenant` owns. Another tenant's collection reads exactly like a missing one.
async fn read_collection_asset_for_tenant(
    catalog_manager: &CatalogManager,
    tenant: &str,
    identifier: &str,
) -> Result<Option<Collection>> {
    let tenant = proximadb_tenant::resolve_request_tenant(Some(tenant));
    let catalog = catalog_manager.default_catalog().await?;
    let key = proximadb_catalog::collection_keys::collection_key(identifier, &tenant);
    if catalog.table_exists(&key).await? {
        let schema = catalog.get_table(&key).await?;
        if let Some(collection) =
            crate::storage::metadata::collection_mapping::collection_from_catalog_schema(
                &key, &schema,
            )?
            && proximadb_tenant::collection_visible_to(&collection, Some(&tenant))
        {
            return Ok(Some(collection));
        }
    }
    // Not a name this tenant holds: an id, resolved only to its own collection.
    Ok(
        read_collections_from_catalog(catalog_manager, CollectionScan::Resolution)
            .await?
            .into_iter()
            .find(|collection| {
                collection.id == identifier
                    && proximadb_tenant::collection_visible_to(collection, Some(&tenant))
            }),
    )
}

/// Listings can still show readable entries during a partial failure. A
/// lookup must establish uniqueness before its result can drive a mutation.
#[derive(Clone, Copy)]
enum CollectionScan {
    Listing,
    Resolution,
}

impl CollectionScan {
    fn read<T>(self, result: Result<T>) -> Result<Option<T>> {
        match result {
            Ok(value) => Ok(Some(value)),
            Err(error) if matches!(self, Self::Listing) => {
                tracing::warn!(%error, "incomplete collection listing");
                Ok(None)
            }
            Err(error) => Err(error.context("incomplete catalog during collection resolution")),
        }
    }
}

/// List every collection asset across namespaces (the expensive 1+N+M path the
/// hot cache amortises). Free function — catalog-manager-only, see
/// [`read_collection_asset`].
async fn read_collections_from_catalog(
    catalog_manager: &CatalogManager,
    scan: CollectionScan,
) -> Result<Vec<Collection>> {
    let Some(catalog) = scan.read(catalog_manager.default_catalog().await)? else {
        return Ok(Vec::new());
    };

    let mut namespaces: Vec<Vec<String>> = scan
        .read(catalog.list_namespaces(None).await)?
        .unwrap_or_default()
        .into_iter()
        .map(|namespace| namespace.levels)
        .collect();
    if !namespaces.iter().any(|namespace| namespace == &["default"]) {
        namespaces.push(vec!["default".to_string()]);
    }

    let mut collections: Vec<Collection> = Vec::new();
    for namespace in namespaces {
        let Some(table_ids) = scan.read(catalog.list_tables(&namespace).await)? else {
            continue;
        };
        for table_id in table_ids {
            let Some(schema) = scan.read(catalog.get_table(&table_id).await)? else {
                continue;
            };
            let decoded =
                crate::storage::metadata::collection_mapping::collection_from_catalog_schema(
                    &table_id, &schema,
                );
            if let Some(collection) = scan.read(decoded)?.flatten() {
                collections.push(collection);
            }
        }
    }

    // Entries that claim the same collection id must agree on its owner; if
    // they do not, none is trusted. Otherwise the first is used.
    let mut owners: std::collections::HashMap<String, HashSet<Option<String>>> =
        std::collections::HashMap::new();
    for collection in &collections {
        owners
            .entry(collection.id.clone())
            .or_default()
            .insert(proximadb_tenant::effective_owner(collection));
    }
    if matches!(scan, CollectionScan::Resolution) && owners.len() != collections.len() {
        anyhow::bail!("duplicate collection id during collection resolution");
    }
    let mut seen_ids = HashSet::new();
    collections.retain(|collection| {
        if owners.get(&collection.id).is_some_and(|set| set.len() > 1) {
            tracing::error!(
                collection = %collection.id,
                "catalog entries record this collection id with different owners; none is used"
            );
            return false;
        }
        seen_ids.insert(collection.id.clone())
    });

    Ok(collections)
}

/// TD-SC-4 (S4): idempotently pre-create a tenant's bare-minimum system-catalog
/// skeleton at signup — the tenant's system namespace (`[tenant, "default"]`,
/// the same tenant-prefixed shape S3a stores collections under), recorded with
/// its owning `tenant_id`. Pre-creating it means the first collection/list for a
/// freshly-signed-up tenant doesn't hit a cold/missing namespace.
///
/// Idempotent: a re-signup (namespace already present) is a no-op, and a partial
/// failure is safe to retry (the `namespace_exists` guard converges). Free
/// function (catalog-manager-only) so it can be called from any onboarding path
/// without holding the `CollectionService`. **No user tables are created.**
async fn provision_tenant_system_catalog(
    catalog_manager: &CatalogManager,
    tenant: &str,
) -> Result<()> {
    if tenant.is_empty() {
        return Ok(());
    }
    let catalog = catalog_manager.default_catalog().await?;
    // Bare-minimum skeleton: the tenant's default namespace, tenant-prefixed to
    // match where S3a stores this tenant's collections (no collision with other
    // tenants' identically-named namespaces).
    let namespace = vec![tenant.to_string(), "default".to_string()];
    if !catalog.namespace_exists(&namespace).await? {
        catalog
            .create_namespace_for_tenant(&namespace, std::collections::HashMap::new(), Some(tenant))
            .await?;
    }
    Ok(())
}

/// Hot-cache inner source: reads collection metadata straight from the catalog.
/// Holds `Arc<CatalogManager>` (not the `CollectionService`), so the cache and the
/// service do not form an `Arc` cycle.
struct CatalogAssetSource {
    catalog_manager: Arc<CatalogManager>,
}

#[async_trait::async_trait]
impl crate::catalog::syscat_cache::CatalogMetadataSource for CatalogAssetSource {
    async fn fetch(&self, _tenant_id: &str, name: &str) -> Result<Option<Collection>> {
        read_collection_asset(&self.catalog_manager, name).await
    }
}

impl std::fmt::Debug for CollectionService {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CollectionService")
            .field("assignment_service", &"AssignmentService")
            .field("filesystem_factory", &"FilesystemFactory")
            .field("index_config_cache_info", &"HashMap<String, IndexConfig>")
            .finish()
    }
}

/// The drop outcome every surface reports: `Ok(true)` — deleted;
/// `Ok(false)` — no such collection for this tenant (missing and another
/// tenant's are answered alike); `Err(CollectionDropFailed)` — the drop was
/// refused or failed and the collection STILL EXISTS. A bare `success: bool`
/// conflated the last two, so surfaces reported a failed drop as success or
/// as "does not exist".
pub fn delete_outcome(identifier: &str, resp: &CollectionServiceResponse) -> anyhow::Result<bool> {
    if resp.success {
        return Ok(true);
    }
    match resp.error_code.as_deref() {
        Some("COLLECTION_NOT_FOUND") => Ok(false),
        code => {
            // Codes may carry internal detail after `:` (storage URLs, I/O
            // causes): log it, and give the client the bare code only.
            let code = code.unwrap_or("DROP_FAILED");
            warn!("drop of collection '{identifier}' failed: {code}");
            Err(
                proximadb_search_types::client_argument::CollectionDropFailed {
                    identifier: identifier.to_string(),
                    code: code.split(':').next().unwrap_or(code).trim().to_string(),
                }
                .into(),
            )
        }
    }
}

/// Response for collection operations - includes the full collection data
#[derive(Debug, Clone)]
pub struct CollectionServiceResponse {
    /// Whether the operation completed successfully.
    pub success: bool,
    /// The collection affected by the operation, if applicable (proto-first architecture).
    pub collection: Option<Collection>,
    /// Filesystem path where the collection's data is stored.
    pub storage_path: Option<String>,
    /// Machine-readable error code when the operation fails.
    pub error_code: Option<String>,
    /// Wall-clock time taken to process the request, in microseconds.
    pub processing_time_us: i64,
}

impl CollectionServiceResponse {
    /// Create success response
    pub fn success(
        _collection_uuid: String,
        storage_path: String,
        processing_time_us: i64,
    ) -> Self {
        Self {
            success: true,
            collection: None, // Collection should be passed in if needed
            storage_path: Some(storage_path),
            error_code: None,
            processing_time_us,
        }
    }

    /// Create success response with collection
    pub fn success_with_collection(
        collection: Collection,
        storage_path: String,
        processing_time_us: i64,
    ) -> Self {
        Self {
            success: true,
            collection: Some(collection),
            storage_path: Some(storage_path),
            error_code: None,
            processing_time_us,
        }
    }

    /// Create error response
    pub fn error(error_code: String, processing_time_us: i64) -> Self {
        Self {
            success: false,
            collection: None,
            storage_path: None,
            error_code: Some(error_code),
            processing_time_us,
        }
    }
}

/// Builder for collection service with dependencies
pub struct CollectionServiceBuilder {
    /// Optional storage configuration to set during construction
    storage_config: Option<StorageConfig>,
}

impl CollectionServiceBuilder {
    /// Create a new builder with no dependencies configured.
    pub fn new() -> Self {
        Self {
            storage_config: None,
        }
    }

    /// Set the storage configuration (data paths, engine settings, etc.).
    pub fn with_storage_config(mut self, config: StorageConfig) -> Self {
        self.storage_config = Some(config);
        self
    }

    /// Consume the builder and construct a [`CollectionService`].
    pub async fn build(self) -> Result<CollectionService> {
        let storage_config = self.storage_config.unwrap_or_default();

        CollectionService::new(storage_config).await
    }
}

impl Default for CollectionServiceBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// Dependency-inversion seam (Slice D): storage holds an
/// `Arc<dyn CollectionMetadataPort>` and never references this service crate.
/// `CollectionService` is the concrete implementor; the composition root
/// injects it. Delegates to the inherent metadata-fetch path.
#[async_trait::async_trait]
impl proximadb_storage_ports::CollectionMetadataPort for CollectionService {
    async fn collection(&self, identifier: &str) -> Result<Option<Collection>> {
        self.get_native_proto(identifier).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The default tenant's request context (tenant-less callers act as it).
    fn default_tenant_ctx() -> crate::storage::tenant::TenantContext {
        crate::storage::tenant::TenantContext::for_tenant_id(proximadb_tenant::DEFAULT_TENANT)
    }
    use crate::catalog::TableIdentifier;
    use crate::proto::proximadb_v1::CollectionConfig;
    use crate::proto::proximadb_v1::{FilterableDataType, IndexingAlgorithm};

    /// The standard valid-collection preamble (dimension 128, metric 1,
    /// engine SST, primary index "default") — the exact values the
    /// exhaustive literals used; tests override what they exercise.
    fn collection_config(name: &str) -> CollectionConfig {
        CollectionConfig {
            pool_id: None,
            name: name.to_string(),
            embedding_config: None,
            dimension: 128,
            distance_metric: Some(1),
            storage_engine: Some(2), // SST — VIPER is no longer selectable for new collections (ADR-093 S2)
            filterable_columns: vec![],
            index_configs: vec![],
            quantization: None,
            primary_index: Some("default".to_string()),
            auto_index_selection: Some(false),
            storage_config: None,
            description: Some("Test collection".to_string()),
            tags: vec![],
            owner: Some("test".to_string()),
            embedding_models: vec![],
            record_schema: None,
            enable_proxima_record: None,
            text_columns: vec![],
            text_storage_configs: vec![],
            enable_dual_use_embeddings: None,
            canonical_embedding_precision: None,
            permitted_principals: vec![],
            index_policy: None,
            pax_vector_quant: None,
            storage_class: None,
            policy_generation: None,
            default_access_tier: None,
        }
    }

    // ── TD-METERDIR-1 step 14: no collection without a tenant ───────────────

    /// A collection service over a real catalog, as the server builds it.
    /// `mode` is the server's request-tenant mode; `None` is a service built
    /// outside a server boot.
    async fn catalog_service(
        mode: Option<proximadb_tenant::TenantDeploymentMode>,
    ) -> Result<(
        CollectionService,
        Arc<crate::catalog::CatalogManager>,
        tempfile::TempDir,
    )> {
        let temp_dir = tempfile::TempDir::new()?;
        let catalog_manager = Arc::new(crate::catalog::CatalogManager::new());
        catalog_manager
            .create_native_catalog("default", &format!("file://{}", temp_dir.path().display()))
            .await?;
        let service = CollectionService::new(StorageConfig::default())
            .await?
            .with_catalog_manager(catalog_manager.clone());
        let service = match mode {
            Some(mode) => service.with_tenant_deployment_mode(mode),
            None => service,
        };
        Ok((service, catalog_manager, temp_dir))
    }

    /// A collection of `acme` with one file in its storage: the service, the
    /// collection, the file.
    async fn collection_with_a_file(
        service: &CollectionService,
        name: &str,
    ) -> Result<(Collection, std::path::PathBuf)> {
        let created = service
            .create_collection_for_request(
                &collection_config(name),
                proximadb_tenant::RequestTenant::Named("acme"),
            )
            .await?;
        let record = created.collection.context("created")?;
        let base = &record
            .storage_assignment
            .as_ref()
            .context("base")?
            .base_location;
        let root = &collection_storage_roots(base, &record.id, None)[0];
        let file = std::path::Path::new(root.trim_start_matches("file://")).join("data/L0_x.pax");
        std::fs::create_dir_all(file.parent().context("parent")?)?;
        std::fs::write(&file, b"segment")?;
        Ok((record, file))
    }

    async fn sql_ddl(
        service: &Arc<CollectionService>,
        sql: &str,
    ) -> Result<crate::services::DdlResult> {
        let manager = service.catalog_manager.clone().context("catalog")?;
        let statement = crate::query::sql_frontend::SqlFrontendParser::new()
            .parse_ddl(sql)?
            .context("a DDL statement")?;
        Ok(crate::services::DdlService::new(manager)
            .with_collections(service.clone())
            .execute_scoped(statement, Some("acme"))
            .await?
            .finished()
            .await)
    }

    /// A rename that commits between the drop's read of the entry and its
    /// removal wins: the renamed collection keeps its entry and its files.
    #[tokio::test]
    async fn a_drop_that_meets_a_rename_deletes_nothing() -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct RenameAfterTheRead {
            service: Arc<CollectionService>,
            reads: AtomicUsize,
        }
        #[async_trait::async_trait]
        impl crate::testing::StatisticsHooks for RenameAfterTheRead {
            async fn get_table(
                &self,
                inner: &Arc<dyn proximadb_catalog::Catalog>,
                identifier: &TableIdentifier,
            ) -> Result<proximadb_catalog::CatalogTableSchema> {
                let read = inner.get_table(identifier).await?;
                // The first read is the visibility check, the second the drop's.
                if self.reads.fetch_add(1, Ordering::SeqCst) == 1 {
                    let renamed = CollectionConfig {
                        name: "renamed".into(),
                        ..Default::default()
                    };
                    let docs = self
                        .service
                        .collection_for_tenant("docs", Some("acme"))
                        .await?;
                    let id = docs.context("docs")?.id;
                    anyhow::ensure!(
                        self.service
                            .update_collection(&id, Some(renamed))
                            .await?
                            .success
                    );
                }
                Ok(read)
            }
        }
        let (_temp_dir, service) = catalog_backed_service_with_local_data().await?;
        let service = Arc::new(service);
        let (record, file) = collection_with_a_file(&service, "docs").await?;
        let manager = service.catalog_manager.clone().context("catalog")?;
        let inner = manager.default_catalog().await?;
        manager
            .register(Arc::new(crate::testing::HookedCatalog {
                inner,
                hooks: RenameAfterTheRead {
                    service: service.clone(),
                    reads: AtomicUsize::new(0),
                },
            }))
            .await?;

        let dropped = sql_ddl(&service, "DROP TABLE docs").await;
        let live = service
            .collection_for_tenant("renamed", Some("acme"))
            .await?;
        let live = live.with_context(|| format!("the renamed collection: {dropped:?}"))?;
        assert_eq!(live.id, record.id);
        assert!(
            file.exists(),
            "the live collection lost its file: {dropped:?}"
        );
        assert!(dropped.is_err(), "nothing was dropped: {dropped:?}");
        Ok(())
    }

    /// The entry of another catalog never leads to ProximaDB's own files, also
    /// when it carries a collection's properties.
    #[tokio::test]
    async fn a_drop_in_another_catalog_deletes_no_files() -> Result<()> {
        let (temp_dir, service) = catalog_backed_service_with_local_data().await?;
        let service = Arc::new(service);
        let (_, file) = collection_with_a_file(&service, "docs").await?;
        let manager = service.catalog_manager.clone().context("catalog")?;
        let id = manager.resolve_table_scoped("docs", Some("acme")).await?.1;
        let entry = manager.default_catalog().await?.get_table(&id).await?;
        manager
            .create_native_catalog("ext", &format!("file://{}/ext", temp_dir.path().display()))
            .await?;
        let ext = manager.get_catalog("ext").await?;
        ext.create_namespace(&id.namespace, Default::default())
            .await?;
        ext.create_table(&id, entry).await?;

        let dropped = sql_ddl(&service, "DROP TABLE ext.default.docs").await?;
        assert!(!ext.table_exists(&id).await?, "{dropped:?}");
        assert!(file.exists(), "another catalog's drop deleted our file");
        assert!(
            dropped.warnings.iter().any(|w| w.contains("'ext'")),
            "{dropped:?}"
        );
        Ok(())
    }

    /// A quoted name is exact, as in PostgreSQL, and a list of tables is not
    /// answered as if every table on it were gone.
    #[tokio::test]
    async fn a_drop_takes_the_table_it_names_and_no_other() -> Result<()> {
        let (_temp_dir, service) = catalog_backed_service_with_local_data().await?;
        let service = Arc::new(service);
        let (_, docs) = collection_with_a_file(&service, "docs").await?;
        let (_, more) = collection_with_a_file(&service, "more").await?;
        let mut wrong = Vec::new();
        for sql in ["DROP TABLE docs, more", "DROP TABLE \"DOCS\""] {
            let dropped = sql_ddl(&service, sql).await;
            if dropped.is_ok() || !docs.exists() || !more.exists() {
                wrong.push(format!(
                    "{sql}: docs {}, more {}, {dropped:?}",
                    docs.exists(),
                    more.exists()
                ));
                collection_with_a_file(&service, "docs").await.ok();
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
        sql_ddl(&service, "DROP TABLE DOCS").await?;
        assert!(
            !docs.exists() && more.exists(),
            "a bare name folds its case"
        );
        Ok(())
    }

    /// An id that is not one plain directory name reaches no removal.
    #[tokio::test]
    async fn an_id_that_leaves_the_collections_directory_deletes_nothing() -> Result<()> {
        let (_temp_dir, service) = catalog_backed_service_with_local_data().await?;
        let (mut record, file) = collection_with_a_file(&service, "docs").await?;
        for id in ["", "/", ".", "..", "../x", "a/b"] {
            record.id = id.to_string();
            let removal = service
                .cleanup_storage_directories("docs", Some(&record))
                .await;
            assert!(removal.is_err(), "{id:?}: {removal:?}");
            assert!(file.exists(), "{id:?}");
        }
        Ok(())
    }

    /// A catalog that cannot say whether a table exists has not said "no": the
    /// resolution fails, and does not go on as for a table that is missing.
    #[tokio::test]
    async fn a_failed_existence_check_is_an_error_and_not_a_missing_table() -> Result<()> {
        struct Unreachable;
        #[async_trait::async_trait]
        impl crate::testing::StatisticsHooks for Unreachable {
            async fn table_exists(
                &self,
                _inner: &Arc<dyn proximadb_catalog::Catalog>,
                _identifier: &TableIdentifier,
            ) -> Result<bool> {
                anyhow::bail!("the catalog is unreachable")
            }
        }
        let (service, manager, _temp_dir) = catalog_service(None).await?;
        <CollectionService as proximadb_runtime::CollectionPort>::create_collection(
            &service,
            collection_config("docs"),
            Some("acme"),
        )
        .await?;
        manager.resolve_table_scoped("docs", Some("acme")).await?;

        let inner = manager.default_catalog().await?;
        manager
            .register(Arc::new(crate::testing::HookedCatalog {
                inner,
                hooks: Unreachable,
            }))
            .await?;
        for name in ["docs", "DOCS", "absent"] {
            match manager.resolve_table_scoped(name, Some("acme")).await {
                Ok((_, id)) => panic!("{name}: resolved to {id:?}"),
                Err(error) => assert!(format!("{error:#}").contains("unreachable"), "{error:#}"),
            }
        }
        Ok(())
    }

    /// On a multi-tenant server every entry that learned no tenant refuses
    /// with the one error, and nothing is created.
    #[tokio::test]
    async fn a_multi_tenant_service_refuses_every_entry_that_learned_no_tenant() -> Result<()> {
        use proximadb_tenant::{OwnerlessCreateRefused, RequestTenant, TenantDeploymentMode};

        let (service, _catalog_manager, _temp_dir) =
            catalog_service(Some(TenantDeploymentMode::MultiTenant)).await?;
        let expected = "TENANT_REQUIRED: cannot create collection 'orphan': no tenant \
                        resolved on a multi-tenant server. Send the tenant with the request: \
                        the X-Tenant-ID header (REST), the x-tenant-id metadata (gRPC, Arrow \
                        Flight) or the database name (pgwire).";
        for result in [
            service
                .create_collection(&collection_config("orphan"))
                .await,
            service
                .create_collection_with_tenant_context(&collection_config("orphan"), None)
                .await,
            service
                .create_collection_for_request(
                    &collection_config("orphan"),
                    RequestTenant::Unresolved,
                )
                .await,
            service
                .get_or_create_by_name("orphan", 8, None, RequestTenant::Unresolved, &[])
                .await
                .map(|_| CollectionServiceResponse {
                    success: true,
                    collection: None,
                    storage_path: None,
                    error_code: None,
                    processing_time_us: 0,
                }),
        ] {
            let error = match result {
                Ok(_) => panic!("a request that learned no tenant created a collection"),
                Err(error) => error,
            };
            let refusal = error
                .downcast_ref::<OwnerlessCreateRefused>()
                .unwrap_or_else(|| panic!("not the one refusal: {error:#}"));
            assert_eq!(refusal.to_string(), expected);
        }
        assert!(
            service.collection("orphan").await?.is_none(),
            "a refused request creates nothing"
        );
        Ok(())
    }

    /// A service built without a mode is single-tenant: it creates without a
    /// tenant as before, and an unnamed request records no owner, which leaves
    /// the collection the default tenant's.
    #[tokio::test]
    async fn a_service_without_a_mode_creates_without_a_tenant_as_before() -> Result<()> {
        use proximadb_tenant::{
            CollectionOwner, DEFAULT_TENANT, RequestTenant, TenantDeploymentMode, collection_owner,
            collection_visible_to,
        };

        let (service, _catalog_manager, _temp_dir) = catalog_service(None).await?;
        assert_eq!(
            *service.tenant_deployment_mode(),
            TenantDeploymentMode::single_tenant_default()
        );
        for response in [
            service
                .create_collection(&collection_config("bare_one"))
                .await?,
            service
                .create_collection_for_request(
                    &collection_config("bare_two"),
                    RequestTenant::Unresolved,
                )
                .await?,
            service
                .create_collection_for_request(
                    &collection_config("bare_three"),
                    RequestTenant::Default,
                )
                .await?,
        ] {
            assert!(response.success, "{:?}", response.error_code);
        }
        for name in ["bare_one", "bare_two", "bare_three"] {
            let created = service.collection(name).await?.expect("created");
            assert_eq!(collection_owner(&created), CollectionOwner::Unattributed);
            assert!(collection_visible_to(&created, Some(DEFAULT_TENANT)));
            assert!(!collection_visible_to(&created, Some("acme")));
        }
        Ok(())
    }

    /// A named tenant is recorded as the owner of the collection created for
    /// it, through every entry that accepts one.
    #[tokio::test]
    async fn a_named_request_tenant_is_recorded_as_the_owner() -> Result<()> {
        use proximadb_tenant::{
            CollectionOwner, RequestTenant, TenantDeploymentMode, collection_owner,
        };

        let (service, _catalog_manager, _temp_dir) =
            catalog_service(Some(TenantDeploymentMode::MultiTenant)).await?;
        service
            .create_collection_for_request(
                &collection_config("port_less"),
                RequestTenant::Named("acme"),
            )
            .await?;
        service
            .get_or_create_by_name("doc_less", 8, None, RequestTenant::Named("acme"), &[])
            .await?;
        <CollectionService as proximadb_runtime::CollectionPort>::create_collection(
            &service,
            collection_config("via_port"),
            Some("globex"),
        )
        .await?;
        for (name, tenant) in [
            ("port_less", "acme"),
            ("doc_less", "acme"),
            ("via_port", "globex"),
        ] {
            let created = service.collection(name).await?.expect("created");
            assert_eq!(
                collection_owner(&created),
                CollectionOwner::Tenant(tenant.to_string()),
                "{name}"
            );
            assert!(
                service
                    .collection_for_tenant(name, Some(tenant))
                    .await?
                    .is_some(),
                "{tenant} resolves {name}"
            );
        }
        assert!(
            service
                .collection_for_tenant("via_port", Some("acme"))
                .await?
                .is_none()
        );
        Ok(())
    }

    #[tokio::test]
    async fn stale_collection_delete_cannot_remove_a_replacement() -> Result<()> {
        let service = crate::testing::collection_service_in_tempdir().await?;
        let name = "recreated";
        let config = collection_config(name);
        let original = service
            .create_collection(&config)
            .await?
            .collection
            .context("original")?;
        assert!(service.delete_collection(name).await?.success);
        let new = service
            .create_collection(&config)
            .await?
            .collection
            .context("replacement")?;
        assert_ne!(original.id, new.id);
        let stale = service
            .delete_resolved_collection(name, Some(original))
            .await?;
        assert!(!stale.success);
        assert_eq!(
            service
                .get_native_proto(name)
                .await?
                .context("replacement still exists")?
                .id,
            new.id
        );
        Ok(())
    }

    #[tokio::test]
    async fn concurrent_collection_creates_do_not_replace_the_winner() -> Result<()> {
        let service = crate::testing::collection_service_in_tempdir().await?;
        let first = collection_config("create_race");
        let second = CollectionConfig {
            description: Some("second".to_owned()),
            ..first.clone()
        };
        assert!(
            service
                .create_collection(&collection_config("preexisting"))
                .await?
                .success
        );
        let (a, b) = tokio::join!(
            service.create_collection(&first),
            service.create_collection(&second)
        );
        let (a, b) = (a?, b?);
        assert_ne!(a.success, b.success, "exactly one create must succeed");
        let winner = if a.success { a } else { b }
            .collection
            .context("created")?;
        let stored = service
            .collection(&first.name)
            .await?
            .context("persisted")?;
        assert_eq!(winner.id, stored.id);
        assert_eq!(
            winner.config.unwrap().description,
            stored.config.unwrap().description
        );
        Ok(())
    }

    #[tokio::test]
    async fn rejected_collection_rename_keeps_the_original_key_and_schema() -> Result<()> {
        use proximadb_catalog::collection_keys::{collection_key, ensure_collection_entries_keyed};

        for native in [false, true] {
            let service = if native {
                crate::testing::collection_service_on_native_catalog().await?
            } else {
                crate::testing::collection_service_in_tempdir().await?
            };
            let catalog = catalog_of(&service).await?;
            let source = "ns1.old";
            let target = "ns2.new";
            let tenant = "acme";
            for name in [source, "ns2.sibling"] {
                let created = service
                    .create_collection_for_request(
                        &collection_config(name),
                        proximadb_tenant::RequestTenant::Named(tenant),
                    )
                    .await?;
                assert!(created.success, "{created:?}");
            }
            let from = collection_key(source, tenant);
            let to = collection_key(target, tenant);
            let original = catalog.get_table(&from).await?;
            catalog
                .publish_projection(
                    &from,
                    original.object_id.context("object id")?,
                    original.properties.get("collection.id").map(String::as_str),
                    proximadb_catalog::CatalogProjection::rebuildable(
                        "retained",
                        proximadb_catalog::CatalogProjectionKind::VectorAnn,
                        "primary",
                    ),
                )
                .await?;
            let invalid = CollectionConfig {
                name: target.into(),
                filterable_columns: vec![crate::proto::proximadb_v1::FilterableColumnSpec {
                    name: "embedding".into(),
                    ..Default::default()
                }],
                ..Default::default()
            };
            let error = service
                .update_collection(source, Some(invalid))
                .await
                .unwrap_err();
            assert!(
                format!("{error:#}").contains("Duplicate column name"),
                "{error:#}"
            );
            assert!(!catalog.table_exists(&to).await?);
            assert_eq!(
                catalog.get_table(&from).await?.object_id,
                original.object_id
            );
            ensure_collection_entries_keyed(catalog.as_ref()).await?;

            // A valid rename into the existing namespace must survive the next
            // partial write and retain the physical layout's typed path.
            let valid = CollectionConfig {
                name: target.into(),
                ..Default::default()
            };
            assert!(
                service
                    .update_collection(source, Some(valid))
                    .await?
                    .success
            );
            let patch = CollectionConfig {
                description: Some("renamed".into()),
                ..Default::default()
            };
            assert!(
                service
                    .update_collection(target, Some(patch))
                    .await?
                    .success
            );
            let catalog = if native {
                let reopened = crate::catalog::CatalogManager::new();
                reopened
                    .create_native_catalog(
                        "default",
                        &format!("file://{}", service.temp_dir.path().display()),
                    )
                    .await?;
                reopened.default_catalog().await?
            } else {
                catalog
            };
            let updated = catalog.get_table(&to).await?;
            assert!(
                updated
                    .projections
                    .iter()
                    .any(|projection| projection.name == "retained")
            );
            assert!(!catalog.table_exists(&from).await?);
            assert_eq!(updated.object_id, original.object_id);
            assert_eq!(
                serde_json::to_value(&updated.storage_layouts)?,
                serde_json::to_value(&original.storage_layouts)?
            );
            assert_eq!(
                updated.stable_namespace_id,
                catalog
                    .get_table(&collection_key("ns2.sibling", tenant))
                    .await?
                    .stable_namespace_id
            );
            ensure_collection_entries_keyed(catalog.as_ref()).await?;
        }
        Ok(())
    }

    #[tokio::test]
    async fn scoped_namespace_identity_is_reused_after_restart() -> Result<()> {
        use crate::services::system_catalog::SystemCatalog;
        use proximadb_runtime::CollectionPort;
        use proximadb_tenant::TenantDeploymentMode;

        let dir = tempfile::tempdir()?;
        let mut prior = None;
        for names in [&["ns1.x", "ns2.y"][..], &["ns2.z"][..]] {
            let manager = Arc::new(CatalogManager::new());
            let catalog =
                Arc::new(SystemCatalog::open("default", dir.path().join("catalog.wal")).await?);
            manager.register(catalog.clone()).await?;
            let service = CollectionService::new(StorageConfig::default())
                .await?
                .with_catalog_manager(manager)
                .with_tenant_deployment_mode(TenantDeploymentMode::MultiTenant);
            for &name in names {
                CollectionPort::create_collection(&service, collection_config(name), Some("acme"))
                    .await?;
                let key = proximadb_catalog::collection_keys::collection_key(name, "acme");
                let schema = catalog.get_table(&key).await?;
                let id = schema.stable_namespace_id.context("typed namespace")?;
                match name {
                    "ns1.x" => prior = Some(id),
                    "ns2.y" => {
                        assert_ne!(prior, Some(id));
                        prior = Some(id);
                    }
                    "ns2.z" => assert_eq!(prior, Some(id)),
                    _ => unreachable!(),
                }
            }
        }
        Ok(())
    }

    /// The row a parsed `CREATE TABLE` wrote is adopted as the tenant's
    /// collection: the owner and its tags are carried onto that row.
    #[tokio::test]
    async fn adopting_a_ddl_row_carries_the_creating_tenants_owner_onto_it() -> Result<()> {
        let (service, catalog_manager, _temp_dir) =
            catalog_service(Some(proximadb_tenant::TenantDeploymentMode::MultiTenant)).await?;

        // What pgwire does for tenant acme: the DDL writes the row, then the
        // collection port creates the backing collection in the same scope.
        let statement = crate::query::sql_frontend::SqlFrontendParser::new()
            .parse_ddl("CREATE TABLE adopt_me (id TEXT PRIMARY KEY, embedding VECTOR(3))")?
            .expect("a DDL statement");
        crate::services::DdlService::new(catalog_manager.clone())
            .execute_scoped(statement, Some("acme"))
            .await?;
        let identifier =
            TableIdentifier::new(vec!["acme".to_string(), "default".to_string()], "adopt_me");
        let catalog = catalog_manager.default_catalog().await?;
        let ddl_row = catalog.get_table(&identifier).await?;
        assert!(
            !ddl_row.properties.contains_key("owner"),
            "precondition: the DDL row records no owner"
        );

        let created = <CollectionService as proximadb_runtime::CollectionPort>::create_collection(
            &service,
            collection_config("adopt_me"),
            Some("acme"),
        )
        .await?;

        let adopted = catalog.get_table(&identifier).await?;
        let assigned = created
            .storage_assignment
            .as_ref()
            .expect("minted assignment");
        assert!(assigned.typed_collection_id.is_some());
        let reread = crate::storage::metadata::collection_mapping::collection_from_catalog_schema(
            &identifier,
            &adopted,
        )?
        .expect("persisted collection");
        let stored = reread
            .storage_assignment
            .as_ref()
            .expect("persisted assignment");
        assert_eq!(stored.typed_account_id, assigned.typed_account_id);
        assert_eq!(stored.typed_namespace_id, assigned.typed_namespace_id);
        assert_eq!(stored.typed_collection_id, assigned.typed_collection_id);
        assert_eq!(stored.base_location, assigned.base_location);
        assert_eq!(stored.engine, assigned.engine);
        assert_eq!(adopted.location, ddl_row.location);
        assert_eq!(adopted.object_id, ddl_row.object_id);
        assert_eq!(reread.id, created.id);
        let primary = &adopted.storage_layouts[0];
        assert_eq!(primary.layout_kind, ddl_row.storage_layouts[0].layout_kind);
        assert_eq!(primary.authority, ddl_row.storage_layouts[0].authority);
        assert_eq!(primary.properties.get("collection_id"), Some(&created.id));
        assert_eq!(
            adopted.properties.get("owner").map(String::as_str),
            Some("acme"),
            "the adopted row records the creating tenant"
        );
        let tags = adopted
            .properties
            .get("tags")
            .map(String::as_str)
            .unwrap_or_default();
        assert!(tags.contains("tenant:acme"), "owner tags carried: {tags:?}");
        assert!(
            tags.contains(proximadb_tenant::ownership::TENANT_ISOLATED_TAG),
            "owner tags carried: {tags:?}"
        );
        let resolved = service
            .collection_for_tenant("adopt_me", Some("acme"))
            .await?
            .expect("acme resolves the collection its table became");
        assert_eq!(
            proximadb_tenant::collection_owner(&resolved),
            proximadb_tenant::CollectionOwner::Tenant("acme".to_string())
        );
        assert!(
            service
                .collection_for_tenant("adopt_me", Some("globex"))
                .await?
                .is_none()
        );
        <CollectionService as proximadb_runtime::CollectionPort>::update_collection(
            &service,
            "adopt_me",
            CollectionConfig {
                description: Some("updated SQL collection".into()),
                ..Default::default()
            },
            Some("acme"),
        )
        .await?;
        let updated = catalog.get_table(&identifier).await?;
        assert_eq!(
            serde_json::to_value(&updated.columns)?,
            serde_json::to_value(&ddl_row.columns)?
        );
        assert_eq!(updated.primary_key, ddl_row.primary_key);
        assert_eq!(
            serde_json::to_value(&updated.storage_layouts)?,
            serde_json::to_value(&adopted.storage_layouts)?
        );
        assert_eq!(updated.object_id, ddl_row.object_id);
        let resolved = service
            .collection_for_tenant("adopt_me", Some("acme"))
            .await?
            .context("updated collection")?;
        assert_eq!(
            resolved
                .config
                .as_ref()
                .and_then(|cfg| cfg.description.as_deref()),
            Some("updated SQL collection")
        );
        let adopted_collection_id = resolved.id.parse()?;
        assert_ne!(adopted.object_id, Some(adopted_collection_id));
        <CollectionService as proximadb_runtime::CollectionPort>::create_collection(
            &service,
            collection_config("ordinary"),
            Some("acme"),
        )
        .await?;
        let ordinary = service
            .collection_for_tenant("ordinary", Some("acme"))
            .await?
            .context("ordinary collection exists")?;
        let ledger = AtRestLedger::default();
        ledger.record(adopted_collection_id, 40);
        ledger.record(ordinary.id.parse()?, 60);
        let mut listed = [resolved, ordinary];
        assert_eq!(
            service
                .apply_pending_data_size_bytes(&ledger, &mut listed)
                .await,
            2
        );
        assert_eq!(row_figure(&catalog, &identifier).await, Some(40));
        let ordinary_identifier =
            TableIdentifier::new(vec!["acme".to_string(), "default".to_string()], "ordinary");
        assert_eq!(row_figure(&catalog, &ordinary_identifier).await, Some(60));
        ledger.record(adopted_collection_id, 2);
        assert_eq!(service.project_data_size_bytes(&ledger).await, 0);
        assert_eq!(row_figure(&catalog, &identifier).await, Some(42));
        Ok(())
    }

    /// A row that already belongs to another tenant is refused, never re-owned,
    /// and a request that learned no tenant leaves the recorded owner alone.
    #[tokio::test]
    async fn adopting_never_re_owns_a_row_and_stamps_only_an_ownerless_one() -> Result<()> {
        use proximadb_tenant::TenantDeploymentMode;

        // Another tenant's row at the identifier the request would adopt.
        let (service, catalog_manager, _temp_dir) =
            catalog_service(Some(TenantDeploymentMode::MultiTenant)).await?;
        let catalog = catalog_manager.default_catalog().await?;
        let taken = TableIdentifier::new(vec!["acme".to_string(), "default".to_string()], "taken");
        let mut owned_row = proximadb_catalog::CatalogTableSchema::new("taken".to_string())
            .with_column(proximadb_catalog::CatalogColumn::new(
                1,
                "id",
                proximadb_data_model::ProximaType::String,
            ))
            .with_primary_key(vec!["id".to_string()]);
        owned_row
            .properties
            .insert("owner".to_string(), "globex".to_string());
        owned_row
            .properties
            .insert("tags".to_string(), "tenant:globex".to_string());
        catalog
            .create_namespace_for_tenant(
                &["acme".to_string(), "default".to_string()],
                std::collections::HashMap::new(),
                Some("globex"),
            )
            .await?;
        catalog.create_table(&taken, owned_row).await?;

        let refused = <CollectionService as proximadb_runtime::CollectionPort>::create_collection(
            &service,
            collection_config("taken"),
            Some("acme"),
        )
        .await
        .expect_err("a row another tenant owns is not adopted");
        assert!(
            refused
                .to_string()
                .contains("already belongs to another tenant"),
            "{refused:#}"
        );
        let row = catalog.get_table(&taken).await?;
        assert_eq!(
            row.properties.get("owner").map(String::as_str),
            Some("globex")
        );
        assert!(!row.properties.contains_key("collection.id"));

        // A request that learned no tenant is refused outright on this server.
        assert!(
            service
                .create_collection(&collection_config("taken"))
                .await
                .is_err()
        );

        // An unscoped request must not turn another tenant's SQL row into
        // a collection under the default key, even on a single-tenant server.
        let (single, single_catalog_manager, _temp_dir) = catalog_service(None).await?;
        let catalog = single_catalog_manager.default_catalog().await?;
        let unscoped = proximadb_catalog::collection_keys::collection_key("plain_me", "default");
        let mut owned_row = proximadb_catalog::CatalogTableSchema::new("plain_me".to_string())
            .with_column(proximadb_catalog::CatalogColumn::new(
                1,
                "id",
                proximadb_data_model::ProximaType::String,
            ))
            .with_primary_key(vec!["id".to_string()]);
        owned_row
            .properties
            .insert("owner".to_string(), "acme".to_string());
        owned_row
            .properties
            .insert("tags".to_string(), "tenant:acme".to_string());
        for depth in 1..=unscoped.namespace.len() {
            // The catalog may hold the outer level already.
            let level = &unscoped.namespace[..depth];
            if !catalog.namespace_exists(level).await? {
                catalog
                    .create_namespace_for_tenant(level, std::collections::HashMap::new(), None)
                    .await?;
            }
        }
        catalog.create_table(&unscoped, owned_row).await?;
        let refused = single
            .create_collection(&collection_config("plain_me"))
            .await?;
        assert!(!refused.success);
        let row = catalog.get_table(&unscoped).await?;
        assert!(!row.properties.contains_key("collection.id"));
        assert_eq!(
            row.properties.get("owner").map(String::as_str),
            Some("acme")
        );
        proximadb_catalog::collection_keys::ensure_collection_entries_keyed(catalog.as_ref())
            .await?;
        Ok(())
    }

    /// TD-GRPCSCHEMA-2: a schema update persists the record-mode block.
    /// Before, `update_collection`'s field merge dropped `enable_proxima_record`
    /// and `record_schema`, so record mode could never be enabled after create.
    #[tokio::test]
    async fn schema_update_persists_record_mode() -> Result<()> {
        let (svc, _mgr, _temp_dir) = service_in_tempdir().await?;

        let name = "grpcschema2_record";
        assert!(
            svc.create_collection(&collection_config(name))
                .await?
                .success
        );
        let before = svc.collection(name).await?.expect("present");
        assert_ne!(
            before.config.as_ref().unwrap().enable_proxima_record,
            Some(true),
            "precondition: record mode is off after create"
        );

        let mut update = collection_config(name);
        update.enable_proxima_record = Some(true);
        update.record_schema = Some(crate::proto::proximadb_v1::RecordSchemaConfig {
            schema_id: "s1".to_string(),
            schema_version: "1".to_string(),
            enforcement: 0,
            auto_evolve: false,
            columns: vec![],
        });
        assert!(svc.update_collection(name, Some(update)).await?.success);

        let after = svc.collection(name).await?.expect("present");
        let config = after.config.as_ref().unwrap();
        assert_eq!(
            config.enable_proxima_record,
            Some(true),
            "the record-mode switch must persist through the merge"
        );
        assert!(
            config.record_schema.is_some(),
            "the record-schema block must persist through the merge"
        );
        Ok(())
    }

    /// A collection service over a fresh native catalog in a tempdir.
    async fn service_in_tempdir()
    -> Result<(CollectionService, Arc<CatalogManager>, tempfile::TempDir)> {
        let temp_dir = tempfile::tempdir()?;
        let temp_path = format!("file://{}", temp_dir.path().display());
        let mgr = Arc::new(CatalogManager::new());
        mgr.create_native_catalog("default", &temp_path).await?;
        let svc = CollectionService::new(StorageConfig::default())
            .await?
            .with_catalog_manager(mgr.clone());
        Ok((svc, mgr, temp_dir))
    }

    // ---- Bytes at rest -------------------------------------------------------
    //
    // The ledger (`AtRestLedger`) is the authority for `stats.data_size_bytes`;
    // the catalog row is its projection. These tests run on the server's
    // DEFAULT catalog backend, `SystemCatalogLocal`, because the row-level
    // behaviour under test is the backend's.

    use crate::storage::at_rest::AtRestLedger;
    use proximadb_catalog::{Catalog, CatalogTableStatistics};

    const DATA_SIZE_KEY: &str =
        crate::storage::metadata::collection_mapping::DATA_SIZE_BYTES_PROPERTY;

    /// The catalog row of collection `name`, as `upsert_collection_catalog_asset`
    /// derives its identifier (tenant-prefixed namespaces off).
    fn row_identifier(name: &str) -> TableIdentifier {
        proximadb_catalog::collection_keys::collection_key(name, proximadb_tenant::DEFAULT_TENANT)
    }

    async fn catalog_of(env: &crate::testing::CatalogBackedService) -> Result<Arc<dyn Catalog>> {
        env.catalog_manager.default_catalog().await
    }

    /// What the catalog row stores for the collection.
    async fn row_figure(catalog: &Arc<dyn Catalog>, identifier: &TableIdentifier) -> Option<i64> {
        let schema = catalog.get_table(identifier).await.ok()?;
        schema
            .properties
            .get(DATA_SIZE_KEY)
            .and_then(|value| value.parse().ok())
    }

    /// One metering tick, as `ProximaDB` runs it: the listing, the pass, the
    /// mirror. Returns the rows written and the listed collections.
    async fn tick(
        env: &crate::testing::CatalogBackedService,
        ledger: &AtRestLedger,
    ) -> Result<(usize, Vec<Collection>)> {
        let mut collections = env.list_collections().await?;
        let written = env
            .apply_pending_data_size_bytes(ledger, &mut collections)
            .await;
        Ok((written, collections))
    }

    /// The figure a snapshot would report for the collection.
    fn listed_figure(collections: &[Collection], id: &str) -> Option<i64> {
        collections
            .iter()
            .find(|collection| collection.id == id)
            .and_then(|collection| collection.stats)
            .map(|stats| stats.data_size_bytes)
    }

    async fn create_at_rest_collection(
        env: &crate::testing::CatalogBackedService,
        name: &str,
    ) -> Result<(String, u64)> {
        assert!(
            env.create_collection(&collection_config(name))
                .await?
                .success
        );
        let id = env.collection(name).await?.expect("listed").id;
        let object_id = id.parse()?;
        Ok((id, object_id))
    }

    /// A WAL appender for a `SystemCatalog` built over an injected appender: it
    /// can be made to report a commit as failed, and it counts its append
    /// calls and records what each carried, so a test can see how many commits
    /// a pass made.
    struct SwitchableAppender {
        inner: crate::services::canonical_wal::MemoryTableWalAppender,
        fail_after_append: std::sync::atomic::AtomicBool,
        append_calls: std::sync::atomic::AtomicUsize,
        appends: std::sync::Mutex<Vec<Vec<proximadb_storage_common::CanonicalOperation>>>,
    }

    impl SwitchableAppender {
        fn new() -> Self {
            Self {
                inner: crate::services::canonical_wal::MemoryTableWalAppender::new(),
                fail_after_append: std::sync::atomic::AtomicBool::new(false),
                append_calls: std::sync::atomic::AtomicUsize::new(0),
                appends: std::sync::Mutex::new(Vec::new()),
            }
        }

        fn reset(&self) {
            self.append_calls
                .store(0, std::sync::atomic::Ordering::SeqCst);
            self.appends.lock().expect("test appends").clear();
        }

        fn append_calls(&self) -> usize {
            self.append_calls.load(std::sync::atomic::Ordering::SeqCst)
        }

        /// The property deltas each append call carried, one inner vector per
        /// call. Fails the test if an append carried anything else.
        fn property_deltas_per_append(
            &self,
        ) -> Vec<Vec<crate::services::system_catalog_state::CatalogDelta>> {
            use crate::services::system_catalog_state::CatalogDelta;
            use proximadb_storage_common::CanonicalOperation;
            self.appends
                .lock()
                .expect("test appends")
                .iter()
                .map(|operations| {
                    operations
                        .iter()
                        .map(|operation| match operation {
                            CanonicalOperation::CatalogMutation { bytes, .. } => {
                                CatalogDelta::decode(bytes).expect("a catalog delta")
                            }
                            other => panic!("not a catalog mutation: {other:?}"),
                        })
                        .collect()
                })
                .collect()
        }
    }

    #[async_trait::async_trait]
    impl crate::services::record_store::TableWalAppender for SwitchableAppender {
        async fn append_operations(
            &self,
            operations: Vec<proximadb_storage_common::CanonicalOperation>,
            tenant_id: Option<String>,
        ) -> Result<Vec<proximadb_storage_common::CanonicalWalEntry>> {
            self.append_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.appends
                .lock()
                .expect("test appends")
                .push(operations.clone());
            let entries = self.inner.append_operations(operations, tenant_id).await?;
            if self
                .fail_after_append
                .load(std::sync::atomic::Ordering::SeqCst)
            {
                anyhow::bail!("injected: the commit reports failure");
            }
            Ok(entries)
        }
    }

    /// Bytes at rest: two deltas for one collection applied inside the
    /// hot-cache TTL both land.
    ///
    /// This is what `update_stats` gets wrong, which is why the at-rest writer
    /// does not reuse it: on a single-tenant server `collection()` serves its
    /// read from the version-stamped hot cache, and an `update_stats` write
    /// bumps no corpus version, so a second delta is added to the value cached
    /// before the first and overwrites it. The at-rest pass reads the catalog
    /// row and bumps the version.
    #[tokio::test]
    async fn data_size_bytes_deltas_inside_the_cache_ttl_both_land() -> Result<()> {
        let env = crate::testing::collection_service_in_tempdir().await?;
        let name = "atrest_accumulate";
        let (id, object_id) = create_at_rest_collection(&env, name).await?;
        assert_eq!(
            listed_figure(&env.list_collections().await?, &id),
            Some(0),
            "a new collection holds no bytes"
        );
        let ledger = AtRestLedger::default();

        ledger.record(object_id, 700);
        let (written, collections) = tick(&env, &ledger).await?;
        assert_eq!(written, 1);
        assert_eq!(listed_figure(&collections, &id), Some(700));

        // A reader between the two ticks. This service has no tenant manager,
        // so `collection()` is served from the hot cache: it sees the first
        // delta only because the write bumped the corpus version.
        let read = env.collection(name).await?.expect("listed");
        assert_eq!(
            read.stats.map(|stats| stats.data_size_bytes),
            Some(700),
            "a reader between the two writes sees the first delta"
        );

        ledger.record(object_id, 300);
        let (_, collections) = tick(&env, &ledger).await?;
        assert_eq!(
            listed_figure(&collections, &id),
            Some(1000),
            "the figure is the sum of both deltas"
        );
        assert_eq!(
            row_figure(&catalog_of(&env).await?, &row_identifier(name)).await,
            Some(1000),
            "and the catalog row holds it"
        );
        Ok(())
    }

    /// Bytes at rest: the figure never goes below zero. Bytes written before
    /// the counter existed are not in it, so a compaction of those segments
    /// subtracts more than was ever added; the clamp keeps that debt from
    /// eating the bytes counted from now on.
    #[tokio::test]
    async fn data_size_bytes_never_go_below_zero() -> Result<()> {
        let env = crate::testing::collection_service_in_tempdir().await?;
        let name = "atrest_clamp";
        let (id, object_id) = create_at_rest_collection(&env, name).await?;
        let ledger = AtRestLedger::default();

        // Nothing stored yet: retiring segments that predate the counter
        // writes nothing and leaves no debt to carry.
        ledger.record(object_id, -4096);
        let (written, collections) = tick(&env, &ledger).await?;
        assert_eq!(
            written, 0,
            "nothing to write: the clamped target equals the stored zero"
        );
        assert_eq!(listed_figure(&collections, &id), Some(0));
        assert_eq!(ledger.target(object_id), Some(0));

        ledger.record(object_id, 1000);
        let (_, collections) = tick(&env, &ledger).await?;
        assert_eq!(
            listed_figure(&collections, &id),
            Some(1000),
            "bytes counted from now on start from zero"
        );

        // A retirement larger than the stored figure lands on zero.
        ledger.record(object_id, -3000);
        let (written, collections) = tick(&env, &ledger).await?;
        assert_eq!(listed_figure(&collections, &id), Some(0));
        let catalog = catalog_of(&env).await?;
        assert_eq!(
            row_figure(&catalog, &row_identifier(name)).await,
            Some(0),
            "the catalog row holds zero, not a negative figure"
        );
        assert_eq!(written, 1);
        Ok(())
    }

    /// Bytes at rest: a row write bumps the corpus version under both keys a
    /// cached reader uses (name and id). A tick with nothing to add and a row
    /// that already holds its target writes nothing and bumps nothing.
    #[tokio::test]
    async fn data_size_bytes_write_bumps_the_corpus_version() -> Result<()> {
        let env = crate::testing::collection_service_in_tempdir().await?;
        let name = "atrest_version_bump";
        let (id, object_id) = create_at_rest_collection(&env, name).await?;
        let ledger = AtRestLedger::default();
        async fn version(key: &str) -> u64 {
            crate::catalog::CorpusVersionRegistry::global()
                .current(CollectionService::DEFAULT_VERSION_TENANT, key)
                .await
        }

        let (name_before, id_before) = (version(name).await, version(&id).await);
        ledger.record(object_id, 500);
        assert_eq!(tick(&env, &ledger).await?.0, 1);
        assert!(
            version(name).await > name_before,
            "the write invalidates name-keyed cached views of the row"
        );
        assert!(
            version(&id).await > id_before,
            "the write invalidates id-keyed cached views of the row"
        );

        let settled = version(name).await;
        assert_eq!(
            tick(&env, &ledger).await?.0,
            0,
            "nothing to add, row at target"
        );
        assert_eq!(version(name).await, settled);
        Ok(())
    }

    /// Bytes at rest: each tenant's figure is the sum of its own collections'
    /// deltas, with no crossover.
    #[tokio::test]
    async fn data_size_bytes_of_two_tenants_accumulate_separately() -> Result<()> {
        use crate::metrics::consumption_metrics::aggregate_tenant_storage;
        use proximadb_tenant::TenantStorageUsage;

        let env = crate::testing::collection_service_in_tempdir().await?;
        let mut config_a = collection_config("atrest_tenant_a");
        config_a.owner = Some("tenant-a".to_string());
        let mut config_b = collection_config("atrest_tenant_b");
        config_b.owner = Some("tenant-b".to_string());
        assert!(env.create_collection(&config_a).await?.success);
        assert!(env.create_collection(&config_b).await?.success);
        async fn object_id(env: &crate::testing::CatalogBackedService, name: &str) -> Result<u64> {
            Ok(env.collection(name).await?.expect("listed").id.parse()?)
        }
        let (tenant_a, tenant_b) = (
            object_id(&env, "atrest_tenant_a").await?,
            object_id(&env, "atrest_tenant_b").await?,
        );
        assert_ne!(tenant_a, tenant_b);

        // Two flushes of tenant-a's collection and one, larger, of tenant-b's.
        let ledger = AtRestLedger::default();
        ledger.record(tenant_a, 111);
        ledger.record(tenant_b, 5_000);
        ledger.record(tenant_a, 33);

        let (written, collections) = tick(&env, &ledger).await?;
        assert_eq!(written, 2);
        let usage = vec![
            TenantStorageUsage {
                tenant_id: "tenant-a".to_string(),
                resident_bytes: 144,
            },
            TenantStorageUsage {
                tenant_id: "tenant-b".to_string(),
                resident_bytes: 5_000,
            },
        ];
        assert_eq!(aggregate_tenant_storage(&collections), usage);
        assert_eq!(
            aggregate_tenant_storage(&env.list_collections().await?),
            usage,
            "read fresh from the catalog, each tenant holds its own figure"
        );
        assert_eq!(ledger.pending_len(), 0);
        Ok(())
    }

    /// Bytes at rest: applying a delta leaves the catalog row in place. The
    /// row's statistics, object ids, column ids and creation time are as they
    /// were, and the commit is one `SetTableProperty`: no `DropTable`, no
    /// `UpsertTable`. (`Catalog::replace_table` is drop-then-create on this
    /// backend, which is why the at-rest path never calls it.)
    #[tokio::test]
    async fn applying_a_delta_leaves_the_catalog_row_in_place() -> Result<()> {
        use crate::services::canonical_wal::FramedTableWalAppender;
        use crate::services::catalog_backend_choice::DefaultCatalogBackend;
        use crate::services::system_catalog_state::CatalogDelta;
        use proximadb_storage_common::{CanonicalOperation, CanonicalWalEntry};

        let env = crate::testing::collection_service_in_tempdir().await?;
        // The helper builds what a `file://` metadata URL selects.
        assert!(matches!(
            crate::services::catalog_backend_choice::resolve_default_catalog_backend(
                "file:///anywhere",
                false,
                None
            ),
            DefaultCatalogBackend::SystemCatalogLocal { .. }
        ));
        let name = "atrest_in_place";
        let (id, object_id) = create_at_rest_collection(&env, name).await?;
        let catalog = catalog_of(&env).await?;
        let identifier = row_identifier(name);

        // Row counts as DML maintains them.
        catalog
            .update_statistics(
                &identifier,
                CatalogTableStatistics {
                    row_count: 42,
                    size_bytes: 7,
                    ..Default::default()
                },
            )
            .await?;
        let before = catalog.get_table(&identifier).await?;
        let column_ids = |schema: &proximadb_catalog::CatalogTableSchema| {
            schema
                .columns
                .iter()
                .map(|column| (column.id, column.name.clone(), column.object_id))
                .collect::<Vec<_>>()
        };
        let entries_before = FramedTableWalAppender::read_entries_from_path(&env.wal_path)
            .await?
            .len();

        let ledger = AtRestLedger::default();
        ledger.record(object_id, 100);
        let (written, collections) = tick(&env, &ledger).await?;
        assert_eq!(written, 1, "one row was written");
        assert_eq!(listed_figure(&collections, &id), Some(100));

        let after = catalog.get_table(&identifier).await?;
        assert_eq!(after.object_id, before.object_id, "same object id");
        assert_eq!(
            column_ids(&after),
            column_ids(&before),
            "same columns, same ids"
        );
        assert_eq!(
            after.created_at_ms, before.created_at_ms,
            "same creation time"
        );
        assert_eq!(
            catalog.get_statistics(&identifier).await?.row_count,
            42,
            "the row was not dropped, so its statistics survived"
        );
        assert_eq!(row_figure(&catalog, &identifier).await, Some(100));

        let entries = FramedTableWalAppender::read_entries_from_path(&env.wal_path).await?;
        assert_eq!(
            entries.len(),
            entries_before + 1,
            "exactly one more WAL entry"
        );
        let delta = |entry: &CanonicalWalEntry| -> Result<CatalogDelta> {
            match &entry.operation {
                CanonicalOperation::CatalogMutation { bytes, .. } => {
                    Ok(CatalogDelta::decode(bytes)?)
                }
                other => anyhow::bail!("not a catalog mutation: {other:?}"),
            }
        };
        for entry in &entries[entries_before..] {
            assert!(
                matches!(delta(entry)?, CatalogDelta::SetTableProperty { .. }),
                "the at-rest commit is a SetTableProperty and nothing else"
            );
        }
        Ok(())
    }

    /// Bytes at rest: a whole-row writer that restores a stale
    /// `stats.data_size_bytes` moves the catalog row and not the figure, and
    /// the next tick puts the row back.
    ///
    /// The production writers at work here read the row, change one thing and
    /// commit the whole row back (`require_table` then an `UpsertTable`
    /// commit): `SystemCatalog::create_index`, `drop_index`,
    /// `set_primary_pod`, `set_storage_layouts`, `evolve_schema` and
    /// `rename_table` in `src/services/system_catalog.rs`, and
    /// `CollectionService::upsert_collection_catalog_asset` through
    /// `Catalog::replace_table`. A read before an at-rest write and a commit
    /// after it restores the stale property. The interleave itself cannot be
    /// driven from outside those calls, so this reproduces it with the two
    /// catalog calls such a writer makes: read the row, then write the whole
    /// row back.
    #[tokio::test]
    async fn a_restored_stale_catalog_row_does_not_move_the_figure_and_is_written_again()
    -> Result<()> {
        let env = crate::testing::collection_service_in_tempdir().await?;
        let name = "atrest_revert";
        let (id, object_id) = create_at_rest_collection(&env, name).await?;
        let catalog = catalog_of(&env).await?;
        let identifier = row_identifier(name);
        let ledger = AtRestLedger::default();

        // The writer's read, before the at-rest write.
        let stale = catalog.get_table(&identifier).await?;

        ledger.record(object_id, 500);
        assert_eq!(tick(&env, &ledger).await?.0, 1);
        assert_eq!(row_figure(&catalog, &identifier).await, Some(500));

        // The writer's commit, after it: the row as it read it.
        catalog.replace_table(&identifier, stale.clone()).await?;
        assert_eq!(
            row_figure(&catalog, &identifier).await,
            Some(0),
            "the stale property is back in the row"
        );

        // The next tick reports the target, unchanged, and the same pass puts
        // the row back.
        let (written, collections) = tick(&env, &ledger).await?;
        assert_eq!(
            listed_figure(&collections, &id),
            Some(500),
            "the figure did not move with the row"
        );
        assert_eq!(written, 1, "the differing row was written again");
        assert_eq!(row_figure(&catalog, &identifier).await, Some(500));

        // A later delta adds to the target, whatever the row held meanwhile.
        catalog.replace_table(&identifier, stale).await?;
        ledger.record(object_id, 20);
        let (_, collections) = tick(&env, &ledger).await?;
        assert_eq!(listed_figure(&collections, &id), Some(520));
        assert_eq!(row_figure(&catalog, &identifier).await, Some(520));
        Ok(())
    }

    /// Bytes at rest: the first sight of a collection starts from the value
    /// its row already stores, as after a restart.
    #[tokio::test]
    async fn the_first_sight_of_a_collection_seeds_its_target_from_the_row() -> Result<()> {
        let env = crate::testing::collection_service_in_tempdir().await?;
        let name = "atrest_seeded";
        let (id, object_id) = create_at_rest_collection(&env, name).await?;
        let catalog = catalog_of(&env).await?;
        let identifier = row_identifier(name);
        catalog
            .set_table_property(&identifier, DATA_SIZE_KEY, "500")
            .await?;

        let ledger = AtRestLedger::default();
        ledger.record(object_id, 30);
        let (_, collections) = tick(&env, &ledger).await?;
        assert_eq!(
            listed_figure(&collections, &id),
            Some(530),
            "the stored 500 plus the delta, not the delta alone"
        );
        assert_eq!(ledger.target(object_id), Some(530));
        assert_eq!(row_figure(&catalog, &identifier).await, Some(530));
        Ok(())
    }

    /// Bytes at rest: a pass writes every row that differs in ONE catalog
    /// commit, not one per collection. On the default backend a commit appends
    /// to the WAL and, for an object-store catalog, publishes a snapshot before
    /// it returns, so one commit per row would publish once per active
    /// collection per tick.
    ///
    /// When that one commit fails, every target is kept and no row is written;
    /// the figure still moves with the deltas, and the next pass writes all of
    /// them in one commit again, each counted once.
    #[tokio::test]
    async fn a_pass_writes_every_differing_row_in_one_catalog_commit() -> Result<()> {
        use std::sync::atomic::Ordering;

        let appender = Arc::new(SwitchableAppender::new());
        let env =
            crate::testing::collection_service_on_system_catalog_with(appender.clone()).await?;
        let catalog = catalog_of(&env).await?;
        let mut rows = Vec::new();
        for (index, delta) in [100_i64, 200, 300].into_iter().enumerate() {
            let (id, object_id) =
                create_at_rest_collection(&env, &format!("atrest_one_commit_{index}")).await?;
            rows.push((
                id,
                object_id,
                delta,
                row_identifier(&format!("atrest_one_commit_{index}")),
            ));
        }
        let ledger = AtRestLedger::default();
        for (_, object_id, delta, _) in &rows {
            ledger.record(*object_id, *delta);
        }

        // Three changed collections: one commit, carrying three property writes.
        appender.reset();
        let (written, collections) = tick(&env, &ledger).await?;
        assert_eq!(written, 3);
        assert_eq!(
            appender.append_calls(),
            1,
            "one catalog commit for the whole pass"
        );
        let per_append = appender.property_deltas_per_append();
        assert_eq!(per_append.len(), 1);
        assert_eq!(
            per_append[0].len(),
            3,
            "the one commit carries all three rows"
        );
        for (id, _, delta, identifier) in &rows {
            assert_eq!(listed_figure(&collections, id), Some(*delta));
            assert_eq!(row_figure(&catalog, identifier).await, Some(*delta));
        }

        // The one commit fails: every target is kept and no row is written.
        for (_, object_id, _, _) in &rows {
            ledger.record(*object_id, 10);
        }
        appender.fail_after_append.store(true, Ordering::SeqCst);
        appender.reset();
        let (written, collections) = tick(&env, &ledger).await?;
        assert_eq!(written, 0, "the commit failed");
        assert_eq!(appender.append_calls(), 1, "and it was still one commit");
        for (id, object_id, delta, identifier) in &rows {
            assert_eq!(
                listed_figure(&collections, id),
                Some(delta + 10),
                "the figure includes the new deltas all the same"
            );
            assert_eq!(ledger.target(*object_id), Some(delta + 10));
            assert_eq!(
                row_figure(&catalog, identifier).await,
                Some(*delta),
                "no row was written"
            );
        }

        // The next pass writes all of them, in one commit, each counted once.
        appender.fail_after_append.store(false, Ordering::SeqCst);
        appender.reset();
        let (written, collections) = tick(&env, &ledger).await?;
        assert_eq!(written, 3);
        assert_eq!(appender.append_calls(), 1);
        for (id, _, delta, identifier) in &rows {
            assert_eq!(
                listed_figure(&collections, id),
                Some(delta + 10),
                "counted once"
            );
            assert_eq!(row_figure(&catalog, identifier).await, Some(delta + 10));
        }
        Ok(())
    }

    /// Bytes at rest: a pass dropped between taking a delta and writing it
    /// puts the delta back, so the next pass applies it. The shutdown path runs
    /// under a timeout and a snapshot caller can be cancelled, and before the
    /// guard both lost that delta: it had been taken from the ledger and only
    /// an `Err` gave it back.
    ///
    /// The drop point is the test seam in `collect` (right after the take), the
    /// same shape as the compaction path's publication checkpoint: the reads in
    /// between are in-memory on the default backend, so a test cannot interpose
    /// on them.
    #[tokio::test]
    async fn a_pass_dropped_between_the_take_and_the_write_puts_its_delta_back() -> Result<()> {
        use std::sync::Arc;
        use tokio::sync::Notify;

        let env = crate::testing::collection_service_in_tempdir().await?;
        let (id, object_id) = create_at_rest_collection(&env, "atrest_dropped").await?;
        let ledger = Arc::new(AtRestLedger::default());
        ledger.record(object_id, 400);
        let catalog = catalog_of(&env).await?;
        let identifier = row_identifier("atrest_dropped");

        // The pass is held right after the take, then dropped there.
        let held = Arc::new(Notify::new());
        let resume = Arc::new(Notify::new());
        let service = env.service.clone();
        let pass_ledger = ledger.clone();
        let pass_held = held.clone();
        let pass_resume = resume.clone();
        let pass = tokio::spawn(async move {
            DATA_SIZE_TAKE_CHECKPOINT
                .scope((object_id, pass_held, pass_resume), async move {
                    let mut collections = service.list_collections().await.expect("listed");
                    service
                        .apply_pending_data_size_bytes(&pass_ledger, &mut collections)
                        .await
                })
                .await
        });
        held.notified().await;
        assert_eq!(ledger.pending_len(), 0, "the pass has taken the delta");
        assert_eq!(ledger.target(object_id), None, "and not folded it yet");
        pass.abort();
        let _ = pass.await;
        drop(resume);

        assert_eq!(
            ledger.pending_len(),
            1,
            "the dropped pass put its delta back"
        );
        assert_eq!(ledger.target(object_id), None);
        assert_eq!(row_figure(&catalog, &identifier).await, Some(0));

        // The next pass applies it, once.
        let (written, collections) = tick(&env, &ledger).await?;
        assert_eq!(written, 1);
        assert_eq!(listed_figure(&collections, &id), Some(400));
        assert_eq!(row_figure(&catalog, &identifier).await, Some(400));
        assert_eq!(ledger.pending_len(), 0);
        Ok(())
    }

    /// A collection whose id is not a catalog object id has no ledger entry
    /// and no row the pass can find by id, so its bytes are never counted.
    /// The mirror names it once per id per process, instead of skipping it in
    /// silence.
    #[tokio::test(flavor = "current_thread")]
    async fn a_collection_with_a_non_numeric_id_is_named_once_and_never_counted() -> Result<()> {
        let env = crate::testing::collection_service_in_tempdir().await?;
        // A collection with a catalog object id, created the normal way: it
        // also creates the namespace the legacy row is written under.
        let (live_id, live_object_id) =
            create_at_rest_collection(&env, "atrest_legacy_peer").await?;
        let catalog = catalog_of(&env).await?;
        let legacy_id = "atrest-legacy-uuid";
        let legacy = Collection {
            id: legacy_id.to_string(),
            config: Some(collection_config("atrest_legacy")),
            ..Default::default()
        };
        catalog
            .replace_table(
                &row_identifier("atrest_legacy"),
                crate::storage::metadata::collection_mapping::catalog_schema_from_collection(
                    &legacy,
                )?,
            )
            .await?;
        assert!(
            env.list_collections()
                .await?
                .iter()
                .any(|collection| collection.id == legacy_id),
            "the legacy row is listed"
        );

        let ledger = AtRestLedger::default();
        ledger.record(live_object_id, 500);
        let (warnings, second) = crate::testing::warnings_while(async {
            tick(&env, &ledger).await?;
            tick(&env, &ledger).await
        })
        .await;
        let second = second?;
        let named = warnings
            .iter()
            .filter(|line| line.contains(legacy_id))
            .count();
        assert_eq!(named, 1, "named once across two passes: {warnings:?}");
        // Never counted: no ledger entry, and no figure in the listing, while
        // the collection with an object id is mirrored as usual.
        assert_eq!(ledger.tracked(), vec![live_object_id]);
        assert_eq!(listed_figure(&second.1, &live_id), Some(500));
        assert_eq!(
            listed_figure(&second.1, legacy_id).unwrap_or(0),
            0,
            "the legacy id has no figure"
        );
        Ok(())
    }

    /// A pass that projects nothing warns once per pass, in total. Not once
    /// per collection per tick for as long as it keeps failing: a read-only
    /// replica answers every commit with an error, so that is what each of
    /// its metering ticks looks like.
    #[tokio::test(flavor = "current_thread")]
    async fn a_pass_that_projects_nothing_warns_once_in_total() -> Result<()> {
        use std::sync::atomic::Ordering;

        let appender = Arc::new(SwitchableAppender::new());
        let env =
            crate::testing::collection_service_on_system_catalog_with(appender.clone()).await?;
        let ledger = AtRestLedger::default();
        let mut object_ids = Vec::new();
        for index in 0..3 {
            let (_, object_id) =
                create_at_rest_collection(&env, &format!("atrest_warn_once_{index}")).await?;
            object_ids.push(object_id);
            ledger.record(object_id, 100);
        }
        appender.fail_after_append.store(true, Ordering::SeqCst);

        let (warnings, ticked) = crate::testing::warnings_while(tick(&env, &ledger)).await;
        assert_eq!(ticked?.0, 0, "no row was written");
        let passes = |warnings: &[String]| {
            warnings
                .iter()
                .filter(|line| line.contains("bytes-at-rest targets not projected"))
                .count()
        };
        assert_eq!(
            passes(&warnings),
            1,
            "one warning for the whole pass: {warnings:?}"
        );

        // The next failing pass warns once more: once per pass, not once ever.
        for object_id in &object_ids {
            ledger.record(*object_id, 1);
        }
        let (warnings, _) = crate::testing::warnings_while(tick(&env, &ledger)).await;
        assert_eq!(passes(&warnings), 1, "{warnings:?}");
        Ok(())
    }

    /// Bytes at rest: when the row write fails, the figure still includes the
    /// new delta (it comes from the ledger) and the next tick writes the row.
    /// The write is of an absolute value, so the retry cannot add the delta a
    /// second time.
    #[tokio::test]
    async fn a_failed_row_write_keeps_the_figure_and_the_next_tick_writes_the_row() -> Result<()> {
        use std::sync::atomic::Ordering;

        let appender = Arc::new(SwitchableAppender::new());
        let env =
            crate::testing::collection_service_on_system_catalog_with(appender.clone()).await?;
        let name = "atrest_failed_write";
        let (id, object_id) = create_at_rest_collection(&env, name).await?;
        let catalog = catalog_of(&env).await?;
        let identifier = row_identifier(name);
        let ledger = AtRestLedger::default();

        ledger.record(object_id, 400);
        appender.fail_after_append.store(true, Ordering::SeqCst);
        let (written, collections) = tick(&env, &ledger).await?;
        assert_eq!(written, 0, "the write failed");
        assert_eq!(
            listed_figure(&collections, &id),
            Some(400),
            "the figure includes the new delta all the same"
        );
        assert_eq!(ledger.target(object_id), Some(400));
        assert_eq!(
            row_figure(&catalog, &identifier).await,
            Some(0),
            "the row was not written"
        );

        appender.fail_after_append.store(false, Ordering::SeqCst);
        let (written, collections) = tick(&env, &ledger).await?;
        assert_eq!(written, 1, "the next tick writes the differing row");
        assert_eq!(listed_figure(&collections, &id), Some(400), "counted once");
        assert_eq!(row_figure(&catalog, &identifier).await, Some(400));

        // With nothing new and the row at target, nothing is written.
        assert_eq!(tick(&env, &ledger).await?.0, 0);
        Ok(())
    }

    #[tokio::test]
    async fn data_size_bytes_retry_survives_an_already_visible_projection() -> Result<()> {
        use std::sync::atomic::Ordering;

        let appender = Arc::new(SwitchableAppender::new());
        let env =
            crate::testing::collection_service_on_system_catalog_with(appender.clone()).await?;
        let (_, object_id) = create_at_rest_collection(&env, "atrest_unconfirmed").await?;
        let catalog = catalog_of(&env).await?;
        let id = row_identifier("atrest_unconfirmed");
        let ledger = AtRestLedger::default();
        ledger.record(object_id, 400);

        appender.fail_after_append.store(true, Ordering::SeqCst);
        assert_eq!(tick(&env, &ledger).await?.0, 0);
        appender.fail_after_append.store(false, Ordering::SeqCst);
        // Model the visible row left by a catalog whose required remote
        // publication failed after applying a batch.
        catalog
            .set_table_property(&id, DATA_SIZE_KEY, "400")
            .await?;
        appender.reset();
        assert_eq!(tick(&env, &ledger).await?.0, 1);
        assert_eq!(appender.append_calls(), 1);
        assert_eq!(row_figure(&catalog, &id).await, Some(400));
        assert_eq!(tick(&env, &ledger).await?.0, 0);
        Ok(())
    }

    /// The catalog listing is not the authority for whether a collection still
    /// exists: it answers `Ok` with a partial result when a read fails. A
    /// collection missing from the listing is found by id and its row written;
    /// only a dropped collection is forgotten, target and delta together.
    #[tokio::test]
    async fn a_collection_missing_from_the_listing_is_found_by_id_and_a_dropped_one_forgotten()
    -> Result<()> {
        let env = crate::testing::collection_service_in_tempdir().await?;
        let name = "atrest_unlisted";
        let (_id, object_id) = create_at_rest_collection(&env, name).await?;
        let ledger = AtRestLedger::default();

        // An empty listing stands in for a partial one.
        ledger.record(object_id, 5);
        let mut none = Vec::new();
        assert_eq!(
            env.apply_pending_data_size_bytes(&ledger, &mut none).await,
            1,
            "a collection missing from the listing is found by id"
        );
        assert_eq!(ledger.target(object_id), Some(5));

        // No listing at all, as at shutdown, restores a row a writer moved.
        let catalog = catalog_of(&env).await?;
        let identifier = catalog
            .get_table_by_object_id(object_id)
            .await?
            .expect("the object-id index names the row");
        catalog
            .set_table_property(&identifier, DATA_SIZE_KEY, "1")
            .await?;
        assert_eq!(
            env.project_data_size_bytes(&ledger).await,
            0,
            "shutdown: one target, none left differing"
        );
        assert_eq!(row_figure(&catalog, &identifier).await, Some(5));

        // Dropped: no row records the collection any more.
        assert!(env.delete_collection(name).await?.success);
        ledger.record(object_id, 11);
        let mut none = Vec::new();
        assert_eq!(
            env.apply_pending_data_size_bytes(&ledger, &mut none).await,
            0
        );
        assert_eq!(ledger.target(object_id), None, "its target is gone");
        assert_eq!(
            ledger.pending_len(),
            0,
            "and its delta is not retried forever"
        );
        assert!(!ledger.tracked().contains(&object_id));
        assert_eq!(catalog.get_table_by_object_id(object_id).await?, None);
        Ok(())
    }

    /// A drop and the at-rest pass take the same lock. Without it a pass that
    /// read the row just before the drop would write the row back.
    #[tokio::test]
    async fn delete_collection_waits_for_the_bytes_at_rest_write() -> Result<()> {
        let env = crate::testing::collection_service_in_tempdir().await?;
        let name = "atrest_delete_race";
        let (id, _) = create_at_rest_collection(&env, name).await?;

        // The lock a metering pass holds while it writes the row.
        let lock = COLLECTION_CONFIG_RMW.lock().await;
        let service = env.service.clone();
        let mut deleting = tokio::spawn(async move {
            service
                .delete_collection(name)
                .await
                .expect("delete answers")
        });
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(300), &mut deleting)
                .await
                .is_err(),
            "a drop must wait for the at-rest write's lock"
        );
        assert!(
            env.list_collections()
                .await?
                .iter()
                .any(|collection| collection.id == id),
            "the row is still there while the pass holds the lock"
        );
        drop(lock);
        let response = deleting.await?;
        assert!(response.success);
        assert!(
            env.list_collections()
                .await?
                .iter()
                .all(|collection| collection.id != id),
            "the drop completes once the lock is released"
        );
        Ok(())
    }

    /// Bytes at rest: the shutdown path, which has no listing, writes every
    /// target whose row differs, each resolved by collection id.
    #[tokio::test]
    async fn the_shutdown_projection_restores_a_restored_stale_row() -> Result<()> {
        let env = crate::testing::collection_service_in_tempdir().await?;
        let name = "atrest_shutdown_restore";
        let (id, object_id) = create_at_rest_collection(&env, name).await?;
        let catalog = catalog_of(&env).await?;
        let identifier = row_identifier(name);
        let ledger = AtRestLedger::default();

        let stale = catalog.get_table(&identifier).await?;
        ledger.record(object_id, 500);
        assert_eq!(tick(&env, &ledger).await?.0, 1);
        catalog.replace_table(&identifier, stale).await?;
        assert_eq!(row_figure(&catalog, &identifier).await, Some(0));

        assert_eq!(env.project_data_size_bytes(&ledger).await, 0);
        assert_eq!(row_figure(&catalog, &identifier).await, Some(500));
        assert_eq!(
            env.list_collections()
                .await?
                .iter()
                .find(|collection| collection.id == id)
                .and_then(|collection| collection.stats)
                .map(|stats| stats.data_size_bytes),
            Some(500)
        );
        Ok(())
    }

    /// Collection assets stored under a tenant-prefixed namespace (TD-CAT-2b)
    /// are found and written by the listed path and by the shutdown path.
    #[tokio::test]
    async fn data_size_bytes_land_under_tenant_prefixed_namespaces() -> Result<()> {
        let env = crate::testing::collection_service_in_tempdir().await?;
        let mut config = collection_config("atrest_namespaced");
        config.owner = Some("tenant-a".to_string());
        assert!(env.create_collection(&config).await?.success);
        let id = env
            .collection("atrest_namespaced")
            .await?
            .expect("listed")
            .id;
        let object_id = id.parse::<u64>()?;
        let ledger = AtRestLedger::default();

        ledger.record(object_id, 42);
        let (written, collections) = tick(&env, &ledger).await?;
        assert_eq!(written, 1);
        assert_eq!(listed_figure(&collections, &id), Some(42));

        ledger.record(object_id, 1);
        assert_eq!(env.project_data_size_bytes(&ledger).await, 0);
        let after = env
            .list_collections()
            .await?
            .into_iter()
            .find(|collection| collection.id == id)
            .expect("listed");
        assert_eq!(after.stats.map(|stats| stats.data_size_bytes), Some(43));
        Ok(())
    }

    /// The fallback backend. `NativeCatalog::set_table_property` is one row
    /// write with the property set, and the ledger keeps the figure through a
    /// restored stale row there too. `NativeCatalog::update_statistics`
    /// (native.rs: load the row, set the statistics, save the row) is the
    /// whole-row writer that can restore a stale property between ticks; its
    /// load and save are inside one call, so the interleave is reproduced here
    /// by its effect, as in the default-backend test.
    #[tokio::test]
    async fn the_ledger_keeps_the_figure_on_the_native_catalog_fallback() -> Result<()> {
        let env = crate::testing::collection_service_on_native_catalog().await?;
        let name = "atrest_native";
        let (id, object_id) = create_at_rest_collection(&env, name).await?;
        let catalog = catalog_of(&env).await?;
        let identifier = row_identifier(name);
        let ledger = AtRestLedger::default();

        let stale = catalog.get_table(&identifier).await?;
        ledger.record(object_id, 500);
        let (written, collections) = tick(&env, &ledger).await?;
        assert_eq!(written, 1);
        assert_eq!(listed_figure(&collections, &id), Some(500));
        assert_eq!(row_figure(&catalog, &identifier).await, Some(500));

        catalog.replace_table(&identifier, stale).await?;
        assert_eq!(row_figure(&catalog, &identifier).await, Some(0));
        let (written, collections) = tick(&env, &ledger).await?;
        assert_eq!(listed_figure(&collections, &id), Some(500));
        assert_eq!(written, 1);
        assert_eq!(row_figure(&catalog, &identifier).await, Some(500));

        // Read the row back through a fresh catalog over the same files. The
        // first catalog serves rows from an in-memory table cache, so a write
        // that only touched that cache would pass the assertions above.
        let reopened = crate::catalog::CatalogManager::new();
        reopened
            .create_native_catalog(
                "default",
                &format!("file://{}", env.temp_dir.path().display()),
            )
            .await?;
        assert_eq!(
            row_figure(&reopened.default_catalog().await?, &identifier).await,
            Some(500),
            "the write reached the catalog's files"
        );
        Ok(())
    }

    /// An entry written before collections were marked as vector data
    /// (TD-SQLCOLL-1) is marked by the collection's next update.
    #[tokio::test]
    async fn an_update_marks_an_older_entry_as_vector_data() -> Result<()> {
        use proximadb_catalog::{
            CatalogStorageSpecialization, CatalogTableSchema, CatalogWorkloadProfile,
        };

        let (svc, mgr, _temp_dir) = service_in_tempdir().await?;
        let config = collection_config("older_entry");
        assert!(svc.create_collection(&config).await?.success);
        let collection = svc.collection("older_entry").await?.expect("collection");
        let id = CollectionService::collection_asset_identifier(&collection)?;
        let catalog = mgr.default_catalog().await?;
        let marks =
            |schema: &CatalogTableSchema| (schema.workload_profile, schema.storage_specialization);
        let vector = (
            CatalogWorkloadProfile::Vector,
            CatalogStorageSpecialization::VectorAnn,
        );
        assert_eq!(marks(&catalog.get_table(&id).await?), vector, "created");

        let mut older = catalog.get_table(&id).await?;
        older.workload_profile = CatalogWorkloadProfile::default();
        older.storage_specialization = CatalogStorageSpecialization::default();
        CollectionService::replace_collection_schema(catalog.as_ref(), &id, &id, older).await?;
        assert_ne!(marks(&catalog.get_table(&id).await?), vector, "older");

        let update = CollectionConfig {
            description: Some("tweaked".to_string()),
            ..Default::default()
        };
        assert!(
            svc.update_collection("older_entry", Some(update))
                .await?
                .success
        );
        assert_eq!(marks(&catalog.get_table(&id).await?), vector, "updated");
        Ok(())
    }

    /// TD-CATREPLACE-1: a schema update (the record-schema switch
    /// `apply_schema_update` always sets) carries the authoritative FULL
    /// filterable list — an empty list REMOVES the columns. Before, an empty
    /// list was ignored, so a removed filterable column kept being served and
    /// could not be retyped or removed afterwards.
    #[tokio::test]
    async fn schema_update_clears_filterable_columns_it_empties() -> Result<()> {
        use crate::proto::proximadb_v1::{FilterableColumnSpec, FilterableDataType};

        let (svc, mgr, _temp_dir) = service_in_tempdir().await?;

        // The schema-update intent marker `apply_schema_update` always writes.
        let record_schema = || crate::proto::proximadb_v1::RecordSchemaConfig {
            schema_id: "s1".to_string(),
            schema_version: "1".to_string(),
            enforcement: 0,
            auto_evolve: false,
            columns: vec![],
        };
        let int_x = || FilterableColumnSpec {
            name: "x".to_string(),
            data_type: FilterableDataType::FilterableInteger as i32,
            indexed: true,
            supports_range: true,
            estimated_cardinality: None,
        };
        let mut config = collection_config("catreplace_removal");
        config.filterable_columns = vec![int_x()];
        assert!(svc.create_collection(&config).await?.success);

        // A schema update that no longer declares `x` filterable — marked by
        // the record-schema block `apply_schema_update` always sets (NOT by
        // `enable_proxima_record`: a raw flag flip must not clear columns).
        let mut update = collection_config("catreplace_removal");
        update.filterable_columns = vec![];
        update.enable_proxima_record = Some(true);
        update.record_schema = Some(record_schema());
        assert!(
            svc.update_collection("catreplace_removal", Some(update))
                .await?
                .success
        );

        let after = svc
            .collection("catreplace_removal")
            .await?
            .expect("collection present");
        assert!(
            after
                .config
                .as_ref()
                .expect("config")
                .filterable_columns
                .is_empty(),
            "an emptied filterable list must remove the columns, got {:?}",
            after.config.as_ref().unwrap().filterable_columns
        );

        // A RAW flag flip (enable_proxima_record set, no record-schema block)
        // must NOT clear the columns — only a schema update carries the
        // authoritative list (review M3).
        let mut restore = collection_config("catreplace_removal");
        restore.filterable_columns = vec![int_x()];
        restore.enable_proxima_record = Some(true);
        assert!(
            svc.update_collection("catreplace_removal", Some(restore))
                .await?
                .success
        );
        let mut flag_flip = collection_config("catreplace_removal");
        flag_flip.filterable_columns = vec![];
        flag_flip.enable_proxima_record = Some(true);
        assert!(
            svc.update_collection("catreplace_removal", Some(flag_flip))
                .await?
                .success
        );
        let after_flip = svc
            .collection("catreplace_removal")
            .await?
            .expect("collection present");
        assert_eq!(
            after_flip.config.as_ref().unwrap().filterable_columns.len(),
            1,
            "a raw enable_proxima_record flip must keep the filterable columns"
        );

        // Clear it again via a schema update for the catalog-band assertions.
        let mut clear = collection_config("catreplace_removal");
        clear.filterable_columns = vec![];
        clear.enable_proxima_record = Some(true);
        clear.record_schema = Some(record_schema());
        assert!(
            svc.update_collection("catreplace_removal", Some(clear))
                .await?
                .success
        );

        // The catalog table's reserved filterable band follows.
        // `get_catalog` (not the counted `default_catalog`): the anonymous-
        // identity guard ratchets direct default-catalog uses in this file, and
        // a test-side lookup must not spend one.
        let catalog = mgr.get_catalog("default").await?;
        let identifier = proximadb_catalog::collection_keys::collection_key(
            &after.config.as_ref().unwrap().name,
            proximadb_tenant::DEFAULT_TENANT,
        );
        let table = catalog.get_table(&identifier).await?;
        // The reserved filterable band is ids [100, 200): assert by RANGE, not by a
        // bound the column ids can never satisfy (round-2 review: the old `< 100`
        // was vacuous — filterable columns start at 100).
        let gone = !table.columns.iter().any(|c| {
            c.name == "x"
                && (100..crate::storage::metadata::collection_mapping::CANONICAL_COLUMN_ID_BASE)
                    .contains(&c.id)
        });
        assert!(
            gone,
            "the reserved filterable column must be gone, got {:?}",
            table
                .columns
                .iter()
                .map(|c| (c.id, c.name.clone()))
                .collect::<Vec<_>>()
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_collection_validation() -> Result<()> {
        let service = CollectionService::new(StorageConfig::default())
            .await
            .context("Failed to create collection service for test")?;

        // Valid config
        let valid_config = collection_config("valid_collection");

        // Test create with valid config
        let result = service
            .create_collection(&valid_config)
            .await
            .context("Failed to create valid collection")?;
        assert!(result.success);

        // Test empty name
        let empty_name = CollectionConfig {
            name: "".to_string(),
            ..valid_config.clone()
        };
        let result = service
            .create_collection(&empty_name)
            .await
            .context("Failed to create collection with empty name")?;
        assert!(!result.success);
        assert!(
            result
                .error_code
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Error code missing"))?
                .contains("INVALID_NAME"),
            "Error code should contain INVALID_NAME, got: {:?}",
            result.error_code
        );

        // Short names are valid SQL/ANSI identifiers — the vestigial 8-char floor was
        // removed (TPC-H `part`/`orders` etc. need short table names). "short" now succeeds.
        let short_name = CollectionConfig {
            name: "short".to_string(),
            ..valid_config.clone()
        };
        let result = service
            .create_collection(&short_name)
            .await
            .context("Failed to create collection with short name")?;
        assert!(
            result.success,
            "short names are now valid; got error: {:?}",
            result.error_code
        );

        // Test exactly 8 characters (should pass)
        let eight_chars = CollectionConfig {
            name: "exactly8".to_string(),
            ..valid_config.clone()
        };
        let result = service
            .create_collection(&eight_chars)
            .await
            .context("Failed to create collection with 8-character name")?;
        assert!(result.success);

        // Test invalid dimension
        let invalid_dimension = CollectionConfig {
            name: "valid_dimension_test".to_string(),
            dimension: 0,
            ..valid_config.clone()
        };
        let result = service
            .create_collection(&invalid_dimension)
            .await
            .context("Failed to create collection with invalid dimension")?;
        assert!(!result.success);
        assert!(
            result
                .error_code
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Error code missing"))?
                .contains("INVALID_DIMENSION"),
            "Error code should contain INVALID_DIMENSION, got: {:?}",
            result.error_code
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_collection_name_length_validation() -> Result<()> {
        let service = CollectionService::new(StorageConfig::default())
            .await
            .context("Failed to create collection service for test")?;

        // Test cases for collection name length
        let test_cases = vec![
            ("", false, "INVALID_NAME"), // Empty name
            // Short names are valid SQL/ANSI identifiers (no artificial 8-char floor);
            // required for relational tables over pgwire (TPC-H `part`, `orders`, ...).
            ("a", true, ""),                              // 1 char
            ("abc", true, ""),                            // 3 chars
            ("seven77", true, ""),                        // 7 chars
            ("exactly8", true, ""),                       // 8 chars (valid)
            ("ninechars", true, ""),                      // 9 chars (valid)
            ("this_is_a_long_collection_name", true, ""), // Long name (valid)
        ];

        for (name, should_succeed, expected_error_code) in test_cases {
            let config = collection_config(name);

            let result = service
                .create_collection(&config)
                .await
                .context(format!("Failed to create collection with name '{}'", name))?;

            assert_eq!(
                result.success, should_succeed,
                "Name '{}' validation failed: expected success={}, got success={}",
                name, should_succeed, result.success
            );

            if !should_succeed {
                assert!(
                    result
                        .error_code
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("Error code missing for name '{}'", name))?
                        .contains(expected_error_code),
                    "Name '{}' error code mismatch: expected to contain '{}', got '{:?}'",
                    name,
                    expected_error_code,
                    result.error_code
                );
            }
        }

        Ok(())
    }

    /// TDD: short SQL/ANSI table names (e.g. TPC-H `part`) create successfully,
    /// resolve to a DISTINCT opaque UUID id (not the name), and round-trip
    /// name<->id. Proves the redesign: name and id are separate, unambiguous
    /// namespaces with NO length dependence (the old 8-char floor is gone), and
    /// resolution is name-authoritative.
    /// Coherence (invariant #16b): create / update / delete must bump the
    /// corpus version **even without a threaded tenant context** (the common
    /// single-tenant/anonymous case), so corpus-version-keyed caches invalidate.
    /// Previously the bump was tenant-context-gated and thus inert in production.
    #[tokio::test]
    async fn writes_bump_corpus_version_without_tenant_context() -> Result<()> {
        use crate::catalog::CorpusVersionRegistry;
        use tempfile::TempDir;

        let temp_dir = TempDir::new().context("temp dir")?;
        let temp_path = format!("file://{}", temp_dir.path().display());
        let catalog_manager = Arc::new(CatalogManager::new());
        catalog_manager
            .create_native_catalog("default", &temp_path)
            .await
            .context("Failed to create test xCatalog")?;
        let service = CollectionService::new(StorageConfig::default())
            .await
            .context("collection service")?
            .with_catalog_manager(catalog_manager.clone());

        // Unique name isolates the process-global CorpusVersionRegistry.
        let name = "cv_bump_probe";
        let tenant = CollectionService::DEFAULT_VERSION_TENANT;
        let v0 = CorpusVersionRegistry::global().current(tenant, name).await;

        // create (inherent, tenant-less → effective tenant "default")
        let config = CollectionConfig {
            name: name.to_string(),
            dimension: 8,
            primary_index: Some("default".to_string()),
            auto_index_selection: Some(false),
            ..Default::default()
        };
        assert!(
            service
                .create_collection(&config)
                .await
                .context("create")?
                .success
        );
        let v_create = CorpusVersionRegistry::global().current(tenant, name).await;
        assert!(
            v_create > v0,
            "create must bump corpus version without a tenant context ({v0} -> {v_create})"
        );

        // update (tenant-less)
        let update = CollectionConfig {
            description: Some("updated".to_string()),
            ..Default::default()
        };
        assert!(
            service
                .update_collection(name, Some(update))
                .await
                .context("update")?
                .success
        );
        let v_update = CorpusVersionRegistry::global().current(tenant, name).await;
        assert!(
            v_update > v_create,
            "update must bump ({v_create} -> {v_update})"
        );

        // delete (tenant-less)
        service
            .delete_collection_with_tenant_context(name, Some(&default_tenant_ctx()))
            .await
            .context("delete")?;
        let v_delete = CorpusVersionRegistry::global().current(tenant, name).await;
        assert!(
            v_delete > v_update,
            "delete must bump ({v_update} -> {v_delete})"
        );

        Ok(())
    }

    /// Regression for the pgwire graph failure where relational DDL and the
    /// backing collection each minted `object_id = 1` from independent
    /// allocators. A collection created after any catalog object must reserve
    /// from the live catalog sequence, even while tenant-prefixed collection
    /// namespaces remain default-OFF and the two logical table names differ.
    #[tokio::test]
    async fn collection_id_comes_from_live_catalog_object_id_authority() -> Result<()> {
        use crate::catalog::{Catalog, CatalogColumn, CatalogTableSchema};
        use crate::services::canonical_wal::MemoryTableWalAppender;
        use crate::services::system_catalog::SystemCatalog;
        use crate::services::system_catalog_state::SystemCatalogState;
        use proximadb_data_model::ProximaType;

        let catalog_manager = Arc::new(CatalogManager::new());
        let catalog: Arc<dyn Catalog> = Arc::new(SystemCatalog::new(
            "default",
            SystemCatalogState::new(),
            Arc::new(MemoryTableWalAppender::new()),
        ));
        catalog_manager.register(catalog.clone()).await?;

        // Model the pgwire DDL namespace. Use a deliberately high imported id
        // so this test deterministically fails if CollectionService falls back
        // to its independent process-global allocator, regardless of test order.
        let ddl_namespace = vec!["proximadb".to_string(), "default".to_string()];
        catalog
            .create_namespace(&ddl_namespace, std::collections::HashMap::new())
            .await?;
        let relational_id = 9_000_000_000_u64;
        let relational_identifier = TableIdentifier::new(ddl_namespace, "gperson");
        let mut relational_schema = CatalogTableSchema::new("gperson")
            .with_column(CatalogColumn::new(1, "id", ProximaType::Int64));
        relational_schema.object_id = Some(relational_id);
        catalog
            .create_table(&relational_identifier, relational_schema)
            .await?;

        let service = CollectionService::new(StorageConfig::default())
            .await?
            .with_catalog_manager(catalog_manager);
        let config = CollectionConfig {
            name: "gperson".to_string(),
            dimension: 1,
            primary_index: Some("default".to_string()),
            auto_index_selection: Some(false),
            ..Default::default()
        };

        let response = service.create_collection(&config).await?;
        assert!(
            response.success,
            "backing collection create failed: {:?}",
            response.error_code
        );
        let collection = response.collection.context("created collection")?;
        let collection_id = collection.id.parse::<u64>().context("numeric object id")?;
        assert!(
            collection_id > relational_id,
            "collection id {collection_id} must follow the live catalog floor {relational_id}"
        );

        let collection_identifier = proximadb_catalog::collection_keys::collection_key(
            &config.name,
            proximadb_tenant::DEFAULT_TENANT,
        );
        let collection_schema = catalog.get_table(&collection_identifier).await?;
        assert_eq!(collection_schema.object_id, Some(collection_id));
        assert_eq!(
            catalog.get_table(&relational_identifier).await?.object_id,
            Some(relational_id),
            "collection registration must not overwrite relational oid identity"
        );
        Ok(())
    }

    /// TD-SC-1b: `collection()` is fronted by the hot cache, and a write
    /// invalidates it (no stale read). After caching a live collection, deleting
    /// it must make the next `collection()` return `None` — proving the
    /// corpus-version stamp on the cached entry self-invalidates on the write's
    /// bump (#435). Also exercises the UUID bypass path.
    #[tokio::test]
    async fn collection_cache_serves_then_invalidates_on_write() -> Result<()> {
        use tempfile::TempDir;

        let temp_dir = TempDir::new().context("temp dir")?;
        let temp_path = format!("file://{}", temp_dir.path().display());
        let catalog_manager = Arc::new(CatalogManager::new());
        catalog_manager
            .create_native_catalog("default", &temp_path)
            .await
            .context("xcatalog")?;
        // No tenant manager → single-tenant → the cache path is active.
        let service = CollectionService::new(StorageConfig::default())
            .await
            .context("service")?
            .with_catalog_manager(catalog_manager.clone());

        let name = "sc1b_cache_probe";
        let config = CollectionConfig {
            name: name.to_string(),
            dimension: 8,
            primary_index: Some("default".to_string()),
            auto_index_selection: Some(false),
            ..Default::default()
        };
        assert!(
            service
                .create_collection(&config)
                .await
                .context("create")?
                .success
        );

        // Read through the cache (name key) — present, and a second read still
        // present (served from cache or catalog; both correct).
        let first = service.collection(name).await.context("read1")?;
        assert!(first.is_some(), "collection must be found after create");
        assert!(service.collection(name).await.context("read2")?.is_some());

        // UUID identifier bypasses the cache and reads through (non-existent id).
        assert!(
            service
                .collection("00000000-0000-0000-0000-000000000000")
                .await
                .context("uuid read")?
                .is_none()
        );

        // Delete bumps corpus_version("default", name); the cached entry's stamp
        // no longer matches → the next read must reflect the delete (None), not a
        // stale hit.
        service
            .delete_collection_with_tenant_context(name, Some(&default_tenant_ctx()))
            .await
            .context("delete")?;
        assert!(
            service
                .collection(name)
                .await
                .context("read after delete")?
                .is_none(),
            "cache must invalidate on write — a deleted collection must not be served stale"
        );

        Ok(())
    }

    /// TD-SC-2b: with a warm dir configured, the hot cache reads through the
    /// on-disk warm tier — a `collection()` read materializes a warm file on
    /// local disk (proving the `WarmDiskStore` is wired into the chain), and the
    /// result is correct.
    #[tokio::test]
    async fn warm_tier_wired_materializes_disk_entry() -> Result<()> {
        use tempfile::TempDir;

        let cat_dir = TempDir::new().context("cat dir")?;
        let warm_dir = TempDir::new().context("warm dir")?;
        let catalog_manager = Arc::new(CatalogManager::new());
        catalog_manager
            .create_native_catalog("default", &format!("file://{}", cat_dir.path().display()))
            .await
            .context("xcatalog")?;
        let service = CollectionService::new(StorageConfig::default())
            .await
            .context("service")?
            .with_syscat_warm_dir(warm_dir.path().to_path_buf())
            .with_catalog_manager(catalog_manager.clone());

        let name = "sc2b_warm_wire_probe";
        let config = CollectionConfig {
            name: name.to_string(),
            dimension: 8,
            primary_index: Some("default".to_string()),
            auto_index_selection: Some(false),
            ..Default::default()
        };
        assert!(
            service
                .create_collection(&config)
                .await
                .context("create")?
                .success
        );

        // Read through hot → warm → canonical; the warm tier writes a file.
        assert!(service.collection(name).await.context("read")?.is_some());
        let warm_file = warm_dir
            .path()
            .join(CollectionService::DEFAULT_VERSION_TENANT)
            .join(format!("{name}.bin"));
        assert!(
            warm_file.exists(),
            "warm tier must materialize {warm_file:?} on a read (proves it's in the chain)"
        );

        Ok(())
    }

    /// TD-CAT-2a (audit gap G6): with tenant-prefixed namespaces (TD-CAT-2b
    /// gate on), creating a `tenant:`-tagged collection records the owning
    /// tenant on the freshly-created namespace. The upsert routes
    /// through `create_namespace_for_tenant`, so the persisted
    /// `CatalogNamespace.tenant_id` carries the tenant derived by
    /// `collection_tenant_id` (the `tenant:` tag) — instead of the `None` the
    /// old tenant-less `create_namespace` left behind.
    #[tokio::test]
    async fn tenant_tagged_collection_records_namespace_tenant() -> Result<()> {
        use tempfile::TempDir;

        let temp_dir = TempDir::new().context("temp dir")?;
        let temp_path = format!("file://{}", temp_dir.path().display());
        let catalog_manager = Arc::new(CatalogManager::new());
        catalog_manager
            .create_native_catalog("default", &temp_path)
            .await
            .context("xcatalog")?;
        let service = CollectionService::new(StorageConfig::default())
            .await
            .context("service")?
            .with_catalog_manager(catalog_manager.clone());
        // Owner recording applies to tenant-prefixed namespaces (TD-CAT-2b);
        // a namespace shared by every tenant records no single owner.

        // A namespaced name → the upsert creates a brand-new namespace
        // `tdc2a_ns` (the tenant is recorded only on namespace creation, so the
        // namespace must be fresh for the tenant-aware constructor to fire).
        let config = CollectionConfig {
            name: "tdc2a_ns.tbl".to_string(),
            dimension: 8,
            primary_index: Some("default".to_string()),
            auto_index_selection: Some(false),
            tags: vec!["tenant:acme".to_string()],
            ..Default::default()
        };
        assert!(
            service
                .create_collection(&config)
                .await
                .context("create")?
                .success
        );

        let catalog = catalog_manager
            .default_catalog()
            .await
            .context("default catalog")?;
        let ns = catalog
            .get_namespace(&["acme".to_string(), "tdc2a_ns".to_string()])
            .await
            .context("get_namespace")?;
        assert_eq!(
            ns.tenant_id.as_deref(),
            Some("acme"),
            "the freshly-created namespace must record the owning tenant (TD-CAT-2a)"
        );

        Ok(())
    }

    async fn service_with_catalog() -> Result<(CollectionService, tempfile::TempDir)> {
        let temp_dir = tempfile::TempDir::new().context("temp dir")?;
        let temp_path = format!("file://{}", temp_dir.path().display());
        let catalog_manager = Arc::new(CatalogManager::new());
        catalog_manager
            .create_native_catalog("default", &temp_path)
            .await
            .context("xcatalog")?;
        let service = CollectionService::new(StorageConfig::default())
            .await
            .context("service")?
            .with_catalog_manager(catalog_manager);
        Ok((service, temp_dir))
    }

    fn scope_config(name: &str) -> CollectionConfig {
        CollectionConfig {
            name: name.to_string(),
            dimension: 4,
            primary_index: Some("default".to_string()),
            auto_index_selection: Some(false),
            ..Default::default()
        }
    }

    /// A name the tenant already holds comes back from the port as an "already
    /// exists" error, which every surface maps to its conflict answer (REST
    /// 409); it was an opaque "returned no collection" error, which REST
    /// answered with 500. Names are unique per tenant (TD-COLLNAME-1): another
    /// tenant creating that name gets its own collection.
    #[tokio::test]
    async fn port_create_of_a_taken_name_is_an_already_exists_error() -> Result<()> {
        use proximadb_runtime::CollectionPort;
        let (service, _dir) = service_with_catalog().await?;
        let acme =
            CollectionPort::create_collection(&service, scope_config("taken_name"), Some("acme"))
                .await
                .context("first create")?;
        let error =
            CollectionPort::create_collection(&service, scope_config("taken_name"), Some("acme"))
                .await
                .expect_err("a name the tenant holds is refused");
        let message = error.to_string();
        assert!(
            message.contains("already exists") && message.contains("taken_name"),
            "{message}"
        );
        let globex =
            CollectionPort::create_collection(&service, scope_config("taken_name"), Some("globex"))
                .await
                .context("another tenant creates its own")?;
        assert_ne!(acme.id, globex.id);
        Ok(())
    }

    /// Collection resolution is scoped to the request tenant: a collection
    /// created through the port records its creator as owner, resolves for that
    /// tenant (by name and object id), and is absent for every other tenant —
    /// in get, list, update and delete alike.
    #[tokio::test]
    async fn port_resolution_is_scoped_to_the_request_tenant() -> Result<()> {
        use proximadb_runtime::CollectionPort;
        let (service, _dir) = service_with_catalog().await?;
        let created =
            CollectionPort::create_collection(&service, scope_config("scope_acme"), Some("acme"))
                .await
                .context("create as acme")?;
        assert_eq!(
            proximadb_tenant::collection_owner(&created),
            proximadb_tenant::CollectionOwner::Tenant("acme".into()),
            "create records its owner"
        );
        for reference in ["scope_acme", created.id.as_str()] {
            assert!(
                CollectionPort::get_collection(&service, reference, Some("acme"))
                    .await?
                    .is_some()
            );
            assert!(
                CollectionPort::get_collection(&service, reference, Some("globex"))
                    .await?
                    .is_none()
            );
            assert!(
                CollectionPort::get_collection(&service, reference, None)
                    .await?
                    .is_none(),
                "no tenant is denied"
            );
            // TD-COLLNAME-1 PR-2: an internal lookup resolves an id whoever
            // owns it, but a NAME only in the default tenant — a named
            // tenant's collection is invisible to a tenantless name lookup.
            let internal = CollectionPort::get_collection_internal(&service, reference).await?;
            assert_eq!(
                internal.is_some(),
                reference == created.id.as_str(),
                "internal lookup of {reference}: ids resolve, a tenant's name does not"
            );
            assert!(
                CollectionPort::get_collection(&service, reference, Some(""))
                    .await?
                    .is_none()
            );
        }
        let names = |list: Vec<Collection>| {
            list.into_iter()
                .filter_map(|c| c.config.map(|cfg| cfg.name))
                .collect::<Vec<_>>()
        };
        assert!(
            names(CollectionPort::list_collections(&service, Some("acme")).await?)
                .contains(&"scope_acme".to_string())
        );
        assert!(
            !names(CollectionPort::list_collections(&service, Some("globex")).await?)
                .contains(&"scope_acme".to_string())
        );

        // Update by another tenant behaves like a missing collection; an update
        // by the owner cannot change the recorded owner.
        let foreign_update = CollectionPort::update_collection(
            &service,
            "scope_acme",
            CollectionConfig {
                description: Some("x".into()),
                ..Default::default()
            },
            Some("globex"),
        )
        .await;
        assert!(foreign_update.is_err());
        let updated = CollectionPort::update_collection(
            &service,
            "scope_acme",
            CollectionConfig {
                tags: vec!["tenant:globex".into()],
                owner: Some("globex".into()),
                ..Default::default()
            },
            Some("acme"),
        )
        .await?;
        assert_eq!(
            proximadb_tenant::collection_owner(&updated),
            proximadb_tenant::CollectionOwner::Tenant("acme".into())
        );
        assert!(!CollectionPort::delete_collection(&service, "scope_acme", Some("globex")).await?);
        assert!(
            CollectionPort::get_collection(&service, "scope_acme", Some("acme"))
                .await?
                .is_some()
        );
        Ok(())
    }

    /// A collection created before ownership was recorded belongs to the
    /// default tenant only, until the owner backfill records its owner — and
    /// the backfill never re-assigns an owned collection.
    #[tokio::test]
    async fn unattributed_collection_is_default_only_until_assigned() -> Result<()> {
        use proximadb_runtime::CollectionPort;
        let (service, _dir) = service_with_catalog().await?;
        let legacy = service
            .create_collection_with_tenant_context(&scope_config("scope_legacy"), None)
            .await?
            .collection
            .context("created")?;
        assert_eq!(
            proximadb_tenant::collection_owner(&legacy),
            proximadb_tenant::CollectionOwner::Unattributed
        );
        assert!(
            CollectionPort::get_collection(&service, "scope_legacy", Some("default"))
                .await?
                .is_some()
        );
        assert!(
            CollectionPort::get_collection(&service, "scope_legacy", Some("acme"))
                .await?
                .is_none()
        );

        assert!(
            service
                .assign_owner_if_unattributed("scope_legacy", "acme")
                .await?
        );
        assert!(
            CollectionPort::get_collection(&service, "scope_legacy", Some("acme"))
                .await?
                .is_some()
        );
        assert!(
            CollectionPort::get_collection(&service, "scope_legacy", Some("default"))
                .await?
                .is_none()
        );
        assert!(
            !service
                .assign_owner_if_unattributed("scope_legacy", "globex")
                .await?,
            "never re-assigns"
        );
        assert!(
            CollectionPort::get_collection(&service, "scope_legacy", Some("acme"))
                .await?
                .is_some()
        );
        Ok(())
    }

    /// TD-COLLNAME-1: a collection name is unique within its owning tenant.
    /// Two tenants create `x` (and `shared.x`): each gets its own entry under
    /// its own key, each resolves its own by name and by id, and neither
    /// resolves the other's id (`None`: "not found", never "forbidden"). The
    /// same tenant creating its name again is `COLLECTION_EXISTS`. A system
    /// lookup by id resolves whoever owns it; by a name two tenants hold it is
    /// an error, never a pick.
    #[tokio::test]
    async fn two_tenants_hold_one_name_and_each_resolves_only_its_own() -> Result<()> {
        use proximadb_tenant::CollectionScope::{System, Tenant};
        use tempfile::TempDir;

        let temp_dir = TempDir::new().context("temp dir")?;
        let temp_path = format!("file://{}", temp_dir.path().display());
        let catalog_manager = Arc::new(CatalogManager::new());
        catalog_manager
            .create_native_catalog("default", &temp_path)
            .await
            .context("xcatalog")?;
        let service = CollectionService::new(StorageConfig::default())
            .await
            .context("service")?
            .with_catalog_manager(catalog_manager.clone());
        let config = |name: &str, tenant: &str| CollectionConfig {
            name: name.to_string(),
            dimension: 8,
            primary_index: Some("default".to_string()),
            auto_index_selection: Some(false),
            tags: vec![format!("tenant:{tenant}")],
            ..Default::default()
        };

        let catalog = catalog_manager
            .default_catalog()
            .await
            .context("default catalog")?;
        for name in ["x", "shared.x"] {
            let mut ids = std::collections::HashMap::new();
            for tenant in ["acme", "globex"] {
                let created = service
                    .create_collection(&config(name, tenant))
                    .await
                    .with_context(|| format!("create {name} for {tenant}"))?;
                assert!(created.success, "{tenant} creates its own {name}");
                ids.insert(tenant, created.collection.context("created")?.id);
                if tenant == "acme" && name == "x" {
                    // Prime the default-namespace alias while unambiguous.
                    assert_eq!(
                        service.resolve(System, "default.x").await?.unwrap().id,
                        ids["acme"]
                    );
                }
            }
            if name == "x" {
                // Force a listing error for one holder. A partial scan must
                // never turn an ambiguous system delete into a unique match.
                let dir = temp_dir.path().join("metadata/tables/globex/default");
                let saved = temp_dir.path().join("saved");
                std::fs::rename(&dir, &saved)?;
                std::fs::write(&dir, b"not a directory")?;
                let deletion = service.delete_collection(name).await;
                std::fs::remove_file(&dir)?;
                std::fs::rename(&saved, &dir)?;
                let error = deletion.expect_err("incomplete catalog must block deletion");
                assert!(error.to_string().contains("incomplete catalog"), "{error}");

                // A failed table read must also reach the caller. Ordinary
                // best-effort listing still exposes the two readable rows.
                let bad_row = dir.join("broken.json");
                std::fs::write(&bad_row, b"{")?;
                assert_eq!(service.list_collections().await?.len(), 2);
                let result = service.get_native_proto(name).await;
                std::fs::remove_file(&bad_row)?;
                let error = result.expect_err("unreadable row must block resolution");
                assert!(error.to_string().contains("incomplete catalog"), "{error}");
                assert!(
                    service
                        .resolve(System, "default.x")
                        .await
                        .unwrap_err()
                        .to_string()
                        .contains("2 tenants")
                );
            }
            assert_ne!(ids["acme"], ids["globex"]);

            for (tenant, other) in [("acme", "globex"), ("globex", "acme")] {
                // Its own entry, under its own key, recording its own tenant.
                let key = proximadb_catalog::collection_keys::collection_key(name, tenant);
                assert_eq!(key.namespace.first().map(String::as_str), Some(tenant));
                let entry = catalog.get_table(&key).await.context("own entry")?;
                assert_eq!(
                    entry.properties.get("collection.id"),
                    Some(&ids[tenant]),
                    "{tenant}'s key holds {tenant}'s collection"
                );
                let namespace = catalog.get_namespace(&key.namespace).await?;
                assert_eq!(namespace.tenant_id.as_deref(), Some(tenant));

                // By name and by its own id: its own collection.
                for identifier in [name, ids[tenant].as_str()] {
                    let own = service
                        .resolve(Tenant(tenant), identifier)
                        .await?
                        .with_context(|| format!("{tenant} resolves {identifier}"))?;
                    assert_eq!(own.id, ids[tenant], "{tenant} by {identifier}");
                }
                // The other tenant's id: not found, not the other's collection.
                assert!(
                    service
                        .resolve(Tenant(tenant), &ids[other])
                        .await?
                        .is_none(),
                    "{tenant} must not resolve {other}'s id"
                );
                // The request-path resolvers answer the same.
                let ctx = service.request_tenant_context(Some(tenant))?;
                assert_eq!(
                    service
                        .get_collection_with_tenant_context(name, ctx.as_ref())
                        .await?
                        .map(|c| c.id),
                    Some(ids[tenant].clone())
                );
                assert!(
                    service
                        .get_collection_with_tenant_context(&ids[other], ctx.as_ref())
                        .await?
                        .is_none()
                );

                // System: by id, whoever owns it.
                assert_eq!(
                    service.resolve(System, &ids[tenant]).await?.map(|c| c.id),
                    Some(ids[tenant].clone())
                );
            }
            // The default tenant holds no collection of that name.
            assert!(service.resolve(Tenant("default"), name).await?.is_none());
            // System by a name two tenants hold: an error, never a pick.
            let ambiguous = service
                .resolve(System, name)
                .await
                .expect_err("a system name lookup with two holders is an error");
            assert!(ambiguous.to_string().contains("2 tenants"), "{ambiguous}");

            // The same tenant taking its own name again is a conflict.
            let again = service.create_collection(&config(name, "acme")).await?;
            assert!(!again.success);
            assert_eq!(again.error_code.as_deref(), Some("COLLECTION_EXISTS"));
        }

        use proximadb_runtime::CollectionPort;
        // TD-COLLNAME-1 review F1: with a sibling holding the same name, a
        // tenant still deletes and updates ITS OWN collection by name — the
        // action acts on the record the tenant scoping resolved, never
        // re-resolves the name system-wide (which refuses on two holders).
        {
            let name = "shared_action";
            let mut ids = std::collections::HashMap::new();
            for tenant in ["acme", "globex"] {
                let created = service.create_collection(&config(name, tenant)).await?;
                assert!(created.success, "{tenant} creates {name}");
                ids.insert(tenant, created.collection.expect("created").id);
            }

            // Exercise two partial writes while the name is ambiguous. Prime
            // the system lookup by numeric id before either write.
            let acme_id = &ids["acme"];
            assert!(acme_id.parse::<u64>().is_ok());
            service
                .resolve(System, acme_id)
                .await?
                .context("acme by id")?;
            for patch in [
                CollectionConfig {
                    description: Some("first change".into()),
                    ..Default::default()
                },
                CollectionConfig {
                    dimension: 16,
                    ..Default::default()
                },
            ] {
                let updated =
                    CollectionPort::update_collection(&service, name, patch, Some("acme")).await?;
                assert_eq!(&updated.id, acme_id);
            }
            for (scope, key) in [(Tenant("acme"), name), (System, acme_id.as_str())] {
                let updated = service
                    .resolve(scope, key)
                    .await?
                    .and_then(|c| c.config)
                    .context("updated")?;
                assert_eq!(updated.description.as_deref(), Some("first change"));
                assert_eq!(updated.dimension, 16);
            }
            let sibling = service
                .resolve(Tenant("globex"), name)
                .await?
                .and_then(|c| c.config)
                .context("sibling")?;
            assert_eq!(sibling.dimension, 8);
            assert_ne!(sibling.description.as_deref(), Some("first change"));

            let collision = CollectionConfig {
                name: "x".into(),
                ..Default::default()
            };
            assert!(
                CollectionPort::update_collection(&service, name, collision, Some("acme"))
                    .await
                    .is_err()
            );
            assert_eq!(
                service.resolve(Tenant("acme"), name).await?.unwrap().id,
                *acme_id
            );
            assert_ne!(
                service.resolve(Tenant("acme"), "x").await?.unwrap().id,
                *acme_id
            );

            // Delete by name: globex deletes its own; acme's survives.
            let ctx = service.request_tenant_context(Some("globex"))?;
            let deleted = service
                .delete_collection_with_tenant_context(name, ctx.as_ref())
                .await?;
            assert!(
                deleted.success,
                "globex deletes its own {name}: {deleted:?}"
            );
            assert!(service.resolve(Tenant("globex"), name).await?.is_none());
            assert!(
                service.resolve(Tenant("acme"), name).await?.is_some(),
                "acme's {name} survives globex's delete"
            );

            // Deleting by ID is unchanged: acme deletes its own by id.
            let ctx = service.request_tenant_context(Some("acme"))?;
            let deleted = service
                .delete_collection_with_tenant_context(&ids["acme"], ctx.as_ref())
                .await?;
            assert!(deleted.success, "acme deletes by id: {deleted:?}");
        }

        Ok(())
    }

    /// TD-COLLNAME-1 PR-2: the internal lookup never resolves a name
    /// system-wide. Two named tenants and the default tenant each hold `x`: the
    /// internal lookup answers the default tenant's `x` (the system-wide scan
    /// refused on two holders). A name only a named tenant holds (`y`) is not
    /// found by the internal lookup — the system-wide scan picked acme's — while
    /// an id resolves whoever owns it. `resolve(System, ..)` itself keeps
    /// decision 3: one holder resolves, two are an error.
    #[tokio::test]
    async fn an_internal_name_lookup_resolves_in_the_default_tenant_only() -> Result<()> {
        use proximadb_runtime::CollectionPort;
        use proximadb_tenant::CollectionScope::{System, Tenant};

        use crate::services::collection::same_name_fixture_tests as same_name_fixture;
        async fn internal(
            service: &CollectionService,
            identifier: &str,
        ) -> Result<Option<Collection>> {
            CollectionPort::get_collection_internal(service, identifier)
                .await
                .with_context(|| format!("internal lookup of {identifier}"))
        }
        let shape = |_: &str| CollectionConfig {
            dimension: 8,
            primary_index: Some("default".to_string()),
            auto_index_selection: Some(false),
            ..Default::default()
        };

        let fixture = same_name_fixture::held_by_three_tenants("x", shape).await?;
        let service = &fixture.service;
        // A name only acme holds.
        let acme_y = same_name_fixture::create_named(service, "y", "acme", shape)
            .await?
            .id;
        let id = |tenant: &str| fixture.id(tenant);
        assert_ne!(id("default"), id("acme"));

        // A name several tenants hold: the default tenant's, never a pick
        // among the holders and never the system-wide ambiguity error.
        assert_eq!(
            internal(service, "x").await?.context("x")?.id,
            id("default")
        );
        // The same through the service method the port delegates to.
        assert_eq!(
            service.collection_internal("x").await?.context("x")?.id,
            id("default")
        );
        // A name only a named tenant holds: not found (the scan picked acme's).
        assert!(
            internal(service, "y").await?.is_none(),
            "y is acme's alone; an internal lookup must not pick it"
        );
        // Its id resolves whoever owns it.
        assert_eq!(
            internal(service, &acme_y)
                .await?
                .context("acme's y by id")?
                .id,
            acme_y
        );
        assert_eq!(
            service
                .resolve_by_id(&id("globex"))
                .await?
                .context("globex's x by id")?
                .id,
            id("globex")
        );
        // A name nobody holds: not found.
        assert!(internal(service, "zz").await?.is_none());
        // The tenant-scoped lookups are unchanged.
        assert_eq!(
            service
                .resolve(Tenant("acme"), "x")
                .await?
                .context("acme's x")?
                .id,
            id("acme")
        );
        // Decision 3 holds for the system scope: one holder resolves, two error.
        assert_eq!(service.resolve(System, "y").await?.context("y")?.id, acme_y);
        let ambiguous = service
            .resolve(System, "x")
            .await
            .expect_err("a system name lookup with two holders is an error");
        assert!(
            ambiguous.to_string().contains("held by 3 tenants"),
            "{ambiguous}"
        );

        Ok(())
    }

    /// TD-COLLNAME-1 PR-2: the index-config cache is keyed by the collection's
    /// id, never by the identifier a caller addressed it with. Three tenants
    /// hold `x` with different primary indexes: each id reads its own
    /// collection's config (twice, so the second read is the cached one), a
    /// name reads the default tenant's `x`, and no lookup is refused as an
    /// ambiguous name or served another tenant's config.
    #[tokio::test]
    async fn the_index_config_cache_is_keyed_by_the_collection_id() -> Result<()> {
        use crate::services::collection::same_name_fixture_tests as same_name_fixture;
        // Each tenant's x has its own primary index.
        let fixture =
            same_name_fixture::held_by_three_tenants("x", |tenant: &str| CollectionConfig {
                dimension: 8,
                primary_index: Some(
                    match tenant {
                        "acme" => "hnsw",
                        "globex" => "ivf",
                        _ => "flat",
                    }
                    .to_string(),
                ),
                auto_index_selection: Some(false),
                ..Default::default()
            })
            .await?;
        let service = &fixture.service;
        let ids = |tenant: &str| fixture.id(tenant);

        for pass in 0..2 {
            for (tenant, hnsw, ivf) in [("acme", true, false), ("globex", false, true)] {
                let config = service
                    .native_index_config(&ids(tenant))
                    .await
                    .with_context(|| format!("pass {pass}: {tenant}'s x by id"))?
                    .with_context(|| format!("pass {pass}: {tenant}'s x by id"))?;
                assert_eq!(config.hnsw_config.is_some(), hnsw, "pass {pass}: {tenant}");
                assert_eq!(config.ivf_config.is_some(), ivf, "pass {pass}: {tenant}");
            }
            // A name is the default tenant's x: neither hnsw nor ivf.
            let config = service
                .native_index_config("x")
                .await
                .context("pass: default's x by name")?
                .context("pass: default's x by name")?;
            assert!(
                config.hnsw_config.is_none() && config.ivf_config.is_none(),
                "pass {pass}: the default tenant's x"
            );
        }
        // The cache holds one entry per collection id and none for the name.
        let cached: Vec<String> = service
            .index_config_cache
            .iter()
            .map(|entry| entry.key().clone())
            .collect();
        assert_eq!(cached.len(), 3, "one entry per collection id: {cached:?}");
        assert!(!cached.iter().any(|key| key == "x"), "{cached:?}");
        assert!(service.native_index_config("zz").await?.is_none());
        Ok(())
    }

    /// TD-COLLNAME-1 review F4: `assign_owner_if_unattributed` moves the entry
    /// and stamps the owner together, so a tenant that already holds the
    /// name leaves the source entry untouched (unattributed at its key). The
    /// old order stamped the new owner at the OLD key first and only then
    /// tried to move — a taken target stranded a stamped, misplaced entry the
    /// boot check refuses and `rekey-collections` refuses forever.
    #[tokio::test]
    async fn owner_backfill_taken_target_leaves_the_entry_unstamped() -> Result<()> {
        use proximadb_tenant::CollectionScope::Tenant;
        use tempfile::TempDir;

        let temp_dir = TempDir::new().context("temp dir")?;
        let temp_path = format!("file://{}", temp_dir.path().display());
        let catalog_manager = Arc::new(CatalogManager::new());
        catalog_manager
            .create_native_catalog("default", &temp_path)
            .await
            .context("xcatalog")?;
        let service = CollectionService::new(StorageConfig::default())
            .await
            .context("service")?
            .with_catalog_manager(catalog_manager.clone());
        let catalog = catalog_manager.default_catalog().await?;
        let config = |name: &str, tenant: &str| CollectionConfig {
            name: name.to_string(),
            dimension: 8,
            primary_index: Some("default".to_string()),
            auto_index_selection: Some(false),
            tags: vec![format!("tenant:{tenant}")],
            ..Default::default()
        };

        // An unattributed collection under the default tenant's key.
        let mut unattributed = config("adopt_me", "default");
        unattributed.tags.clear();
        let created = service.create_collection(&unattributed).await?;
        assert!(created.success, "default creates adopt_me");

        // A dotted owner would collide with a nested namespace and make
        // the next boot refuse. Both creation and backfill must reject it.
        let invalid = service.create_collection(&config("invalid", "a.b")).await?;
        assert!(!invalid.success);
        assert!(
            invalid
                .error_code
                .as_deref()
                .is_some_and(|error| error.contains("TD-TENANTID-1"))
        );
        let invalid = service
            .assign_owner_if_unattributed("adopt_me", "a.b")
            .await
            .unwrap_err();
        assert!(invalid.to_string().contains("TD-TENANTID-1"));
        assert!(
            !catalog
                .namespace_exists(&["a.b".into(), "default".into()])
                .await?
        );

        // The tenant already holds that name.
        let taken = service
            .create_collection(&config("adopt_me", "acme"))
            .await?;
        assert!(taken.success, "acme holds adopt_me");

        // The backfill declines without stamping or moving anything.
        let assigned = service
            .assign_owner_if_unattributed("adopt_me", "acme")
            .await?;
        assert!(!assigned, "the backfill declines a taken target");

        // The entry is exactly where it was, with no owner recorded.
        let from = proximadb_catalog::collection_keys::collection_key("adopt_me", "default");
        let schema = catalog.get_table(&from).await?;
        assert_eq!(
            schema.properties.get("collection.id").map(String::as_str),
            Some(created.collection.as_ref().expect("created").id.as_str()),
        );
        assert!(
            !schema.properties.contains_key("owner"),
            "no owner was stamped at the old key"
        );
        // And the catalog is boot-clean: nothing misplaced anywhere.
        let misplaced =
            proximadb_catalog::collection_keys::misplaced_collection_entries(catalog.as_ref())
                .await?;
        assert!(
            misplaced.is_empty(),
            "a declined backfill must not strand a misplaced entry: {misplaced:?}"
        );

        // Control: with the name FREE, the same call succeeds and moves the
        // entry (the positive shape the decline protects).
        let mut unattributed2 = config("adopt_me_later", "default");
        unattributed2.tags.clear();
        assert!(service.create_collection(&unattributed2).await?.success);
        let assigned = service
            .assign_owner_if_unattributed("adopt_me_later", "globex")
            .await?;
        assert!(assigned, "the backfill claims a free name");
        assert!(
            service
                .resolve(Tenant("globex"), "adopt_me_later")
                .await?
                .is_some(),
            "the moved entry resolves for its new owner"
        );
        assert!(
            service
                .resolve(Tenant("default"), "adopt_me_later")
                .await?
                .is_none(),
            "the default tenant no longer resolves the moved entry"
        );

        Ok(())
    }

    /// TD-SC-4 (S4): provisioning pre-creates the tenant's system namespace and
    /// is idempotent — a second call is a no-op, and the namespace records its
    /// owning tenant.
    #[tokio::test]
    async fn provision_tenant_system_catalog_is_idempotent() -> Result<()> {
        use tempfile::TempDir;

        let temp_dir = TempDir::new().context("temp dir")?;
        let temp_path = format!("file://{}", temp_dir.path().display());
        let catalog_manager = Arc::new(CatalogManager::new());
        catalog_manager
            .create_native_catalog("default", &temp_path)
            .await
            .context("xcatalog")?;
        let service = CollectionService::new(StorageConfig::default())
            .await
            .context("service")?
            .with_catalog_manager(catalog_manager.clone());

        // Provision twice — the second call must be a safe no-op.
        service
            .provision_tenant_system_catalog("acme")
            .await
            .context("provision 1")?;
        service
            .provision_tenant_system_catalog("acme")
            .await
            .context("provision 2 (idempotent)")?;

        let catalog = catalog_manager
            .default_catalog()
            .await
            .context("default catalog")?;
        let ns = catalog
            .get_namespace(&["acme".to_string(), "default".to_string()])
            .await
            .context("provisioned namespace present")?;
        assert_eq!(
            ns.tenant_id.as_deref(),
            Some("acme"),
            "provisioned system namespace records its owning tenant"
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_short_name_resolves_name_authoritative() -> Result<()> {
        use tempfile::TempDir;

        let temp_dir = TempDir::new().context("temp dir")?;
        let temp_path = format!("file://{}", temp_dir.path().display());
        let catalog_manager = Arc::new(CatalogManager::new());
        catalog_manager
            .create_native_catalog("default", &temp_path)
            .await
            .context("Failed to create test xCatalog")?;
        let service = CollectionService::new(StorageConfig::default())
            .await
            .context("collection service")?
            .with_catalog_manager(catalog_manager.clone());

        // A short, standard SQL identifier (4 chars) — would have been rejected by
        // the old 8-char floor.
        let name = "part";
        let config = CollectionConfig {
            dimension: 16,
            description: None,
            owner: None,
            ..collection_config(name)
        };
        let created = service.create_collection(&config).await.context("create")?;
        assert!(
            created.success,
            "short name should create: {:?}",
            created.error_code
        );

        // Resolve name -> id: must yield an opaque id DISTINCT from the name.
        let id = service
            .resolve_collection_id(name)
            .await
            .context("resolve id")?
            .ok_or_else(|| anyhow::anyhow!("name did not resolve to an id"))?;
        assert_ne!(id, name, "id must be opaque, not the name");

        // Round-trip id -> name.
        let back = service
            .resolve_collection_name(&id)
            .await
            .context("resolve name")?
            .ok_or_else(|| anyhow::anyhow!("id did not resolve back to a name"))?;
        assert_eq!(back, name, "id must round-trip to the original name");

        Ok(())
    }

    #[tokio::test]
    async fn test_create_collection_persists_explicit_cosine_metric() -> Result<()> {
        use tempfile::TempDir;

        let temp_dir = TempDir::new().context("Failed to create temporary directory for test")?;
        let temp_path = format!("file://{}", temp_dir.path().display());

        let catalog_manager = Arc::new(CatalogManager::new());
        catalog_manager
            .create_native_catalog("default", &temp_path)
            .await
            .context("Failed to create test xCatalog")?;
        let service = CollectionService::new(StorageConfig::default())
            .await
            .context("Failed to create collection service for test")?
            .with_catalog_manager(catalog_manager.clone());

        let config = CollectionConfig {
            distance_metric: None,
            storage_engine: Some(StorageEngine::Sst as i32), // VIPER is no longer selectable for new collections (ADR-093 S2)
            primary_index: None,
            ..collection_config("metric_default_test")
        };

        let result = service.create_collection(&config).await?;
        assert!(
            result.success,
            "create failed with error_code={:?}",
            result.error_code
        );

        let stored = service
            .collection("metric_default_test")
            .await?
            .expect("collection should exist");
        assert_eq!(
            stored.config.as_ref().and_then(|cfg| cfg.distance_metric),
            Some(crate::proto::proximadb_v1::DistanceMetric::Cosine as i32)
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_create_collection_preserves_exact_default_without_indexes() -> Result<()> {
        use tempfile::TempDir;

        let temp_dir = TempDir::new().context("Failed to create temporary directory for test")?;
        let temp_path = format!("file://{}", temp_dir.path().display());

        let catalog_manager = Arc::new(CatalogManager::new());
        catalog_manager
            .create_native_catalog("default", &temp_path)
            .await
            .context("Failed to create test xCatalog")?;
        let service = CollectionService::new(StorageConfig::default())
            .await
            .context("Failed to create collection service for test")?
            .with_catalog_manager(catalog_manager.clone());

        let config = CollectionConfig {
            name: "exact_default_case".to_string(),
            dimension: 384,
            storage_engine: Some(StorageEngine::Sst as i32),
            index_configs: vec![],
            auto_index_selection: Some(false),
            ..Default::default()
        };

        let result = service.create_collection(&config).await?;
        assert!(
            result.success,
            "create failed with error_code={:?}",
            result.error_code
        );

        let stored = service
            .collection("exact_default_case")
            .await?
            .expect("collection should exist");
        assert!(
            stored
                .config
                .as_ref()
                .is_some_and(|cfg| cfg.index_configs.is_empty())
        );

        Ok(())
    }

    #[tokio::test]
    async fn test_collection_lifecycle_mirrors_to_xcatalog_with_numeric_id() -> Result<()> {
        use tempfile::TempDir;

        let temp_dir = TempDir::new().context("Failed to create temporary directory for test")?;
        let temp_path = format!("file://{}", temp_dir.path().display());

        let catalog_manager = Arc::new(CatalogManager::new());
        catalog_manager
            .create_native_catalog("default", &temp_path)
            .await
            .context("Failed to create test xCatalog")?;

        let service = CollectionService::new(StorageConfig::default())
            .await
            .context("Failed to create collection service for test")?
            .with_catalog_manager(catalog_manager.clone());

        let config = CollectionConfig {
            name: "catalog_vector_assets".to_string(),
            dimension: 384,
            storage_engine: Some(StorageEngine::Sst as i32),
            filterable_columns: vec![crate::proto::proximadb_v1::FilterableColumnSpec {
                name: "category".to_string(),
                data_type: FilterableDataType::FilterableString as i32,
                indexed: true,
                supports_range: false,
                estimated_cardinality: Some(32),
            }],
            index_configs: vec![crate::proto::proximadb_v1::IndexConfig {
                index_name: "catalog_vector_assets_hnsw".to_string(),
                algorithm: IndexingAlgorithm::Hnsw as i32,
                enabled: Some(true),
                ..Default::default()
            }],
            auto_index_selection: Some(false),
            ..Default::default()
        };

        let result = service.create_collection(&config).await?;
        assert!(
            result.success,
            "create failed with error_code={:?}",
            result.error_code
        );
        let collection = result.collection.expect("collection should be returned");
        // ADR-031: collection.id is the decimal object_id (u64), not a UUID.
        assert!(
            collection.id.parse::<u64>().is_ok(),
            "collection.id must be a numeric object_id, got: {}",
            collection.id
        );

        let catalog = catalog_manager.default_catalog().await?;
        let table_id = proximadb_catalog::collection_keys::collection_key(
            "catalog_vector_assets",
            proximadb_tenant::DEFAULT_TENANT,
        );
        let schema = catalog.get_table(&table_id).await?;
        assert_eq!(schema.properties.get("collection.id"), Some(&collection.id));
        // ADR-031 allocator unification: schema.object_id must equal collection.id's
        // oid (create_table adopted it) — one identity, not two divergent ones.
        assert_eq!(
            schema.object_id,
            collection.id.parse::<u64>().ok(),
            "schema.object_id must equal collection.id's oid (unified identity)"
        );
        assert_eq!(
            schema.properties.get("asset.capability.vector"),
            Some(&"true".to_string())
        );
        assert!(
            schema
                .columns
                .iter()
                .any(|column| column.name == "category")
        );
        assert_eq!(schema.projections.len(), 1);

        // The catalog is the sole store; reads reconstruct the collection from the
        // xCatalog asset (by name and by UUID).
        let catalog_backed_by_name = service
            .collection("catalog_vector_assets")
            .await?
            .expect("collection should be reconstructed from xCatalog by name");
        assert_eq!(catalog_backed_by_name.id, collection.id);
        let catalog_backed_by_id = service
            .collection(&collection.id)
            .await?
            .expect("collection should be reconstructed from xCatalog by UUID");
        assert_eq!(
            catalog_backed_by_id
                .config
                .as_ref()
                .map(|config| config.dimension),
            Some(384)
        );
        assert!(catalog_backed_by_id.config.as_ref().is_some_and(|config| {
            config.filterable_columns.iter().any(|column| {
                column.name == "category"
                    && column.data_type == FilterableDataType::FilterableString as i32
            })
        }));
        assert!(
            service
                .list_collections()
                .await?
                .iter()
                .any(|listed| listed.id == collection.id)
        );

        let duplicate = service.create_collection(&config).await?;
        assert!(!duplicate.success);
        assert_eq!(duplicate.error_code.as_deref(), Some("COLLECTION_EXISTS"));

        let delete = service.delete_collection("catalog_vector_assets").await?;
        assert!(delete.success);
        assert!(!catalog.table_exists(&table_id).await?);

        Ok(())
    }

    /// Drop outcomes: success, not-found and failure stay distinct, and a
    /// failure carries its code (a bare bool reported failures as success).
    #[test]
    fn delete_outcome_separates_missing_from_failed() {
        let ok = CollectionServiceResponse::success("id".into(), String::new(), 0);
        assert!(delete_outcome("c", &ok).unwrap());
        let missing = CollectionServiceResponse::error("COLLECTION_NOT_FOUND".into(), 0);
        assert!(!delete_outcome("c", &missing).unwrap());
        let failed = CollectionServiceResponse::error(
            "CATALOG_DELETE_FAILED: s3://secret-bucket/x".into(),
            0,
        );
        let error = delete_outcome("c", &failed).unwrap_err();
        let typed = proximadb_search_types::client_argument::collection_drop_failed(&error)
            .expect("typed drop failure");
        assert_eq!(typed.code, "CATALOG_DELETE_FAILED", "no internal detail");
        assert!(!error.to_string().contains("secret-bucket"), "{error}");
        assert!(
            !error.to_string().contains("not found"),
            "a failed drop must not read as not-found: {error}"
        );
    }

    #[test]
    fn test_response_conversion() {
        let response = CollectionServiceResponse::success(
            "test-uuid".to_string(),
            "/path/to/storage".to_string(),
            1000,
        );

        assert!(response.success);
        assert_eq!(response.processing_time_us, 1000);
    }

    /// TD-122: the detailed per-index (HNSW m/ef, IVF n_lists/n_probe,
    /// is_primary) and quantization (enabled, strategy) config must survive a
    /// round-trip through the read-authoritative xCatalog table asset. Before
    /// the fix this reconstruction returned `m=0`, `is_primary=false`, and
    /// quantization disabled.
    #[test]
    fn catalog_asset_round_trips_detailed_index_and_quant_config() {
        use crate::proto::proximadb_v1::{
            Collection, HnswConfig, IndexConfig, IvfConfig, QuantizationConfig, StorageAssignment,
            quantization_config::Strategy,
        };

        let collection = Collection {
            id: "col-td122".to_string(),
            config: Some(CollectionConfig {
                name: "td122_round_trip".to_string(),
                dimension: 128,
                index_configs: vec![IndexConfig {
                    index_name: "primary_hnsw".to_string(),
                    hnsw_config: Some(HnswConfig {
                        m: Some(24),
                        ef_construction: Some(150),
                        ef_search: Some(64),
                        ..Default::default()
                    }),
                    ivf_config: Some(IvfConfig {
                        n_lists: Some(256),
                        n_probe: Some(16),
                        ..Default::default()
                    }),
                    is_primary: Some(true),
                    ..Default::default()
                }],
                quantization: Some(QuantizationConfig {
                    enabled: Some(true),
                    strategy: Some(Strategy::Aggressive as i32),
                    ..Default::default()
                }),
                ..Default::default()
            }),
            storage_assignment: Some(StorageAssignment {
                primary_path: "file:///tmp/td122".to_string(),
                base_location: "file:///tmp/td122".to_string(),
                ..Default::default()
            }),
            ..Default::default()
        };

        let schema = crate::storage::metadata::collection_mapping::catalog_schema_from_collection(
            &collection,
        )
        .expect("schema from collection");
        let identifier = proximadb_catalog::collection_keys::collection_key(
            &collection.config.as_ref().expect("config").name,
            proximadb_tenant::DEFAULT_TENANT,
        );
        let restored =
            crate::storage::metadata::collection_mapping::collection_from_catalog_schema(
                &identifier,
                &schema,
            )
            .expect("collection from schema")
            .expect("collection present");

        let config = restored.config.expect("restored config");
        assert_eq!(config.index_configs.len(), 1, "one ANN index retained");
        let ic = &config.index_configs[0];
        assert_eq!(ic.index_name, "primary_hnsw");
        assert_eq!(ic.is_primary, Some(true));
        let hnsw = ic.hnsw_config.as_ref().expect("hnsw config restored");
        assert_eq!(hnsw.m, Some(24));
        assert_eq!(hnsw.ef_construction, Some(150));
        assert_eq!(hnsw.ef_search, Some(64));
        let ivf = ic.ivf_config.as_ref().expect("ivf config restored");
        assert_eq!(ivf.n_lists, Some(256));
        assert_eq!(ivf.n_probe, Some(16));
        let quant = config.quantization.as_ref().expect("quantization restored");
        assert_eq!(quant.enabled, Some(true));
        assert_eq!(quant.strategy, Some(Strategy::Aggressive as i32));
    }

    /// Build a canonical schema column (non-filterable, non-indexed) for the
    /// round-trip tests. Fully-qualified types so it needs no test-fn imports.
    fn canonical_col(
        name: &str,
        data_type: proximadb_data_model::ProximaType,
    ) -> proximadb_runtime::CollectionSchemaColumn {
        proximadb_runtime::CollectionSchemaColumn {
            name: name.to_string(),
            data_type,
            nullable: true,
            indexed: false,
            filterable: false,
            text_storage: None,
            max_length: None,
        }
    }

    /// ADR-047 / TD-TBL-1: canonical ProximaType columns (incl. UInt/Struct/Map/
    /// Sparse/BinaryVector — none representable in the narrow v1 config) must
    /// survive create → set → catalog restart → read-back.
    #[tokio::test]
    async fn canonical_schema_columns_survive_catalog_restart() -> Result<()> {
        use proximadb_data_model::{ProximaType, TimeUnit, VectorElement};
        use proximadb_runtime::CollectionPort;
        use tempfile::TempDir;

        let temp_dir = TempDir::new().context("temp dir")?;
        let temp_path = format!("file://{}", temp_dir.path().display());

        let columns = vec![
            canonical_col("u", ProximaType::UInt64),
            canonical_col(
                "st",
                ProximaType::Struct {
                    fields: vec![("a".to_string(), ProximaType::Int64)],
                },
            ),
            canonical_col(
                "m",
                ProximaType::Map {
                    key: Box::new(ProximaType::String),
                    value: Box::new(ProximaType::Int64),
                },
            ),
            canonical_col(
                "sv",
                ProximaType::SparseVector {
                    element: VectorElement::Float32,
                },
            ),
            canonical_col("bv", ProximaType::BinaryVector { dim: 256 }),
            canonical_col(
                "dv",
                ProximaType::DenseVector {
                    element: VectorElement::Float32,
                    dim: 128,
                },
            ),
            canonical_col("ts", ProximaType::Timestamp(TimeUnit::Nanosecond)),
        ];

        let name = "canon_rt";
        // Instance A: create the collection, then persist the canonical sidecar.
        let mgr_a = Arc::new(CatalogManager::new());
        mgr_a
            .create_native_catalog("default", &temp_path)
            .await
            .context("create test catalog A")?;
        let svc_a = CollectionService::new(StorageConfig::default())
            .await
            .context("collection service A")?
            .with_catalog_manager(mgr_a);
        let config = CollectionConfig {
            name: name.to_string(),
            dimension: 8,
            primary_index: Some("default".to_string()),
            auto_index_selection: Some(false),
            ..Default::default()
        };
        assert!(
            svc_a
                .create_collection(&config)
                .await
                .context("create collection A")?
                .success
        );
        svc_a
            .set_collection_schema_columns(name, &columns, Some("default"))
            .await
            .context("set canonical columns")?;
        drop(svc_a);

        // Instance B: a fresh service + catalog manager on the SAME on-disk dir
        // simulates a restart (the canonical sidecar must be read from disk).
        let mgr_b = Arc::new(CatalogManager::new());
        mgr_b
            .create_native_catalog("default", &temp_path)
            .await
            .context("create test catalog B")?;
        let svc_b = CollectionService::new(StorageConfig::default())
            .await
            .context("collection service B")?
            .with_catalog_manager(mgr_b);

        let restored = svc_b
            .get_collection_schema_columns(name, Some("default"))
            .await
            .context("read canonical columns after restart")?
            .expect("canonical columns persisted across catalog restart");
        assert_eq!(restored.len(), columns.len());
        assert_eq!(
            restored, columns,
            "every canonical ProximaType variant round-trips through the catalog"
        );

        // Legacy collection (no canonical sidecar) → None (mixed-read-safe).
        let legacy = CollectionConfig {
            name: "canon_legacy".to_string(),
            dimension: 4,
            primary_index: Some("default".to_string()),
            auto_index_selection: Some(false),
            ..Default::default()
        };
        assert!(
            svc_b
                .create_collection(&legacy)
                .await
                .context("create legacy collection")?
                .success
        );
        assert_eq!(
            svc_b
                .get_collection_schema_columns("canon_legacy", Some("default"))
                .await?,
            None,
            "collection without a canonical sidecar returns None"
        );

        Ok(())
    }

    /// ADR-048 P1: canonical columns are stored as TYPED catalog columns (200+
    /// band), not a `collection.canonical_schema` property — and the reserved v1
    /// columns (oid/embedding) are preserved.
    #[tokio::test]
    async fn canonical_schema_columns_stored_as_typed_columns_not_sidecar() -> Result<()> {
        use proximadb_data_model::ProximaType;
        use proximadb_runtime::CollectionPort;
        use tempfile::TempDir;

        let temp_dir = TempDir::new().context("temp dir")?;
        let temp_path = format!("file://{}", temp_dir.path().display());
        let mgr = Arc::new(CatalogManager::new());
        mgr.create_native_catalog("default", &temp_path)
            .await
            .context("catalog")?;
        let svc = CollectionService::new(StorageConfig::default())
            .await
            .context("service")?
            .with_catalog_manager(mgr.clone());
        let name = "canon_typed";
        let config = CollectionConfig {
            name: name.to_string(),
            dimension: 8,
            primary_index: Some("default".to_string()),
            auto_index_selection: Some(false),
            ..Default::default()
        };
        assert!(svc.create_collection(&config).await?.success);
        let columns = vec![
            canonical_col("u", ProximaType::UInt64),
            canonical_col("s", ProximaType::String),
        ];
        svc.set_collection_schema_columns(name, &columns, Some("default"))
            .await
            .context("set canonical columns")?;

        // Peek at the catalog table directly.
        let catalog = mgr.default_catalog().await?;
        let identifier = proximadb_catalog::collection_keys::collection_key(
            &config.name,
            proximadb_tenant::DEFAULT_TENANT,
        );
        let schema = catalog.get_table(&identifier).await?;

        // Canonical columns are typed, in the 200+ band.
        let typed: Vec<_> = schema.columns.iter().filter(|c| c.id >= 200).collect();
        assert_eq!(typed.len(), 2, "two canonical columns in the 200+ band");
        assert_eq!(typed[0].name, "u");
        assert!(matches!(typed[0].data_type, ProximaType::UInt64));
        assert_eq!(typed[1].name, "s");
        // The legacy sidecar property is GONE (typed columns are the sole authority).
        assert!(
            schema
                .properties
                .get(crate::storage::metadata::collection_mapping::CANONICAL_SCHEMA_PROPERTY)
                .is_none(),
            "ADR-048 P1 retires the collection.canonical_schema sidecar property"
        );
        // Reserved v1 columns are preserved (oid + embedding).
        assert!(
            schema.columns.iter().any(|c| c.name == "oid"),
            "reserved oid column preserved"
        );
        assert!(
            schema.columns.iter().any(|c| c.name == "embedding"),
            "reserved embedding column preserved"
        );

        // And the trait read returns them.
        let restored = svc
            .get_collection_schema_columns(name, Some("default"))
            .await?
            .expect("typed columns read back");
        assert_eq!(restored, columns);
        Ok(())
    }

    /// ADR-048 P1 mixed-read: a catalog written before P1 (canonical schema as a
    /// `collection.canonical_schema` property, no typed 200+ columns) is still
    /// readable via the transitional path, and a subsequent `set` migrates it to
    /// typed columns (removing the property).
    #[tokio::test]
    async fn canonical_schema_transitional_read_of_legacy_sidecar() -> Result<()> {
        use proximadb_data_model::ProximaType;
        use proximadb_runtime::CollectionPort;
        use tempfile::TempDir;

        let temp_dir = TempDir::new().context("temp dir")?;
        let temp_path = format!("file://{}", temp_dir.path().display());
        let mgr = Arc::new(CatalogManager::new());
        mgr.create_native_catalog("default", &temp_path)
            .await
            .context("catalog")?;
        let svc = CollectionService::new(StorageConfig::default())
            .await
            .context("service")?
            .with_catalog_manager(mgr.clone());
        let name = "canon_legacy_prop";
        let config = CollectionConfig {
            name: name.to_string(),
            dimension: 8,
            primary_index: Some("default".to_string()),
            auto_index_selection: Some(false),
            ..Default::default()
        };
        assert!(svc.create_collection(&config).await?.success);

        // Simulate a pre-P1 catalog: write the canonical schema as the legacy
        // property directly (no typed 200+ columns).
        let columns = vec![canonical_col("u", ProximaType::UInt64)];
        let catalog = mgr.default_catalog().await?;
        let identifier = proximadb_catalog::collection_keys::collection_key(
            &config.name,
            proximadb_tenant::DEFAULT_TENANT,
        );
        let mut schema = catalog.get_table(&identifier).await?;
        schema.properties.insert(
            crate::storage::metadata::collection_mapping::CANONICAL_SCHEMA_PROPERTY.to_string(),
            serde_json::to_string(&columns).context("serialize legacy canonical sidecar")?,
        );
        let _ = catalog.drop_table(&identifier, false).await?;
        catalog.create_table(&identifier, schema).await?;

        // Transitional read returns the legacy sidecar.
        let restored = svc
            .get_collection_schema_columns(name, Some("default"))
            .await?
            .expect("transitional read of the legacy sidecar");
        assert_eq!(restored, columns);

        // A subsequent set migrates it to typed columns (property removed).
        let columns2 = vec![canonical_col("n", ProximaType::Int64)];
        svc.set_collection_schema_columns(name, &columns2, Some("default"))
            .await?;
        let restored2 = svc
            .get_collection_schema_columns(name, Some("default"))
            .await?
            .expect("post-migration read");
        assert_eq!(restored2, columns2);
        let schema2 = catalog.get_table(&identifier).await?;
        assert!(
            schema2
                .properties
                .get(crate::storage::metadata::collection_mapping::CANONICAL_SCHEMA_PROPERTY)
                .is_none(),
            "set migrated the legacy sidecar to typed columns"
        );
        Ok(())
    }

    /// ADR-047 / TD-TBL-1: an unrelated `update_collection` (e.g. a description
    /// tweak) must NOT drop the canonical sidecar — the sticky-preserve in
    /// `upsert_collection_catalog_asset` carries it across the narrow rebuild.
    #[tokio::test]
    async fn canonical_schema_columns_survive_unrelated_update_collection() -> Result<()> {
        use proximadb_data_model::ProximaType;
        use proximadb_runtime::CollectionPort;
        use tempfile::TempDir;

        let temp_dir = TempDir::new().context("temp dir")?;
        let temp_path = format!("file://{}", temp_dir.path().display());
        let mgr = Arc::new(CatalogManager::new());
        mgr.create_native_catalog("default", &temp_path)
            .await
            .context("create test catalog")?;
        let svc = CollectionService::new(StorageConfig::default())
            .await
            .context("collection service")?
            .with_catalog_manager(mgr);

        let name = "canon_sticky";
        let config = CollectionConfig {
            name: name.to_string(),
            dimension: 8,
            primary_index: Some("default".to_string()),
            auto_index_selection: Some(false),
            ..Default::default()
        };
        assert!(
            svc.create_collection(&config)
                .await
                .context("create collection")?
                .success
        );

        let columns = vec![canonical_col(
            "s",
            ProximaType::Struct {
                fields: vec![("a".to_string(), ProximaType::Int64)],
            },
        )];
        svc.set_collection_schema_columns(name, &columns, Some("default"))
            .await
            .context("set canonical columns")?;

        // Unrelated config change — rebuilds the catalog asset from the narrow
        // config, which must re-attach the preserved canonical sidecar.
        let update = CollectionConfig {
            description: Some("tweaked".to_string()),
            ..Default::default()
        };
        assert!(
            svc.update_collection(name, Some(update))
                .await
                .context("unrelated update_collection")?
                .success
        );

        let restored = svc
            .get_collection_schema_columns(name, Some("default"))
            .await
            .context("read canonical after update")?
            .expect("canonical sidecar survived unrelated update_collection");
        assert_eq!(restored, columns);

        Ok(())
    }

    /// TD-TIER-1 SC1: absent storage class resolves BALANCED, persists
    /// explicitly, and round-trips through the catalog with an ACTIVE status;
    /// a pre-SC1 record (config_json without the field) decodes with the
    /// field absent and reports generation 0.
    #[tokio::test]
    async fn storage_class_absent_resolves_balanced_and_round_trips() -> Result<()> {
        use crate::proto::proximadb_v1::StorageClass;
        use tempfile::TempDir;

        let temp_dir = TempDir::new().context("temp dir")?;
        let temp_path = format!("file://{}", temp_dir.path().display());
        let mgr = Arc::new(CatalogManager::new());
        mgr.create_native_catalog("default", &temp_path)
            .await
            .context("create test catalog")?;
        let svc = CollectionService::new(StorageConfig::default())
            .await
            .context("collection service")?
            .with_catalog_manager(mgr);

        let config = CollectionConfig {
            name: "sc_balanced_default".to_string(),
            dimension: 8,
            primary_index: Some("default".to_string()),
            auto_index_selection: Some(false),
            ..Default::default()
        };
        assert!(
            svc.create_collection(&config)
                .await
                .context("create collection")?
                .success
        );

        let read_back = svc
            .collection("sc_balanced_default")
            .await?
            .context("collection after create")?;
        let read_config = read_back.config.context("config on read")?;
        assert_eq!(
            crate::services::collection::storage_class::storage_class_or_balanced(&read_config),
            StorageClass::Balanced
        );
        assert_eq!(
            read_config.storage_class,
            Some(StorageClass::Balanced as i32)
        );
        let status = read_back
            .storage_class_status
            .context("status projection on read")?;
        assert_eq!(
            status.state,
            crate::proto::proximadb_v1::storage_class_status::State::Active as i32
        );
        assert_eq!(status.policy_generation, 1);

        // Restart: a NEW service instance over the SAME catalog URL replays
        // the recorded class and status (durable round-trip).
        let reopened_mgr = Arc::new(CatalogManager::new());
        reopened_mgr
            .create_native_catalog("default", &temp_path)
            .await
            .context("reopen test catalog")?;
        let restarted = CollectionService::new(StorageConfig::default())
            .await
            .context("restarted collection service")?
            .with_catalog_manager(reopened_mgr);
        let after_restart = restarted
            .collection("sc_balanced_default")
            .await?
            .context("collection after restart")?;
        assert_eq!(
            after_restart.config.context("config")?.storage_class,
            Some(StorageClass::Balanced as i32)
        );
        assert_eq!(
            after_restart
                .storage_class_status
                .context("status after restart")?
                .state,
            crate::proto::proximadb_v1::storage_class_status::State::Active as i32
        );

        // Pre-SC1 record: a config_json WITHOUT the field decodes with the
        // field absent (serde default) and reports generation 0 — old assets
        // serve unchanged.
        let pre_sc1_json = r#"{"name":"legacy","dimension":8}"#;
        let legacy: CollectionConfig =
            serde_json::from_str(pre_sc1_json).context("decode pre-SC1 config")?;
        assert_eq!(legacy.storage_class, None);
        let legacy_status =
            crate::services::collection::storage_class::storage_class_status(&legacy);
        assert_eq!(legacy_status.policy_generation, 0);
        assert_eq!(
            legacy_status.state,
            crate::proto::proximadb_v1::storage_class_status::State::Active as i32
        );

        Ok(())
    }

    /// TD-TIER-1 SC1: an unknown storage-class enum number is rejected at
    /// create (fail-closed on every facade — gRPC/Flight reach here with the
    /// raw number), never coerced to a default.
    #[tokio::test]
    async fn storage_class_unknown_number_rejected_on_create() -> Result<()> {
        let service = CollectionService::new(StorageConfig::default())
            .await
            .context("collection service")?;
        let config = CollectionConfig {
            name: "sc_bad_number".to_string(),
            dimension: 8,
            storage_class: Some(99), // an unknown discriminant
            ..Default::default()
        };
        let error = service
            .create_collection(&config)
            .await
            .expect_err("unknown storage class number must be rejected");
        assert!(error.to_string().contains("99"), "{error}");
        Ok(())
    }

    /// [`catalog_backed_service`] whose storage location is ALSO under the
    /// temp dir (`file://{tmp}/data`), so creates make real directories there.
    async fn catalog_backed_service_with_local_data()
    -> Result<(tempfile::TempDir, CollectionService)> {
        let temp_dir = tempfile::TempDir::new().context("temp dir")?;
        // The server's own catalog. The file catalog finds `docs` under `DOCS`
        // where the disk ignores case.
        let catalog = crate::services::system_catalog::SystemCatalog::open(
            "default",
            temp_dir.path().join("catalog.wal"),
        )
        .await
        .context("create test catalog")?;
        let mgr = Arc::new(CatalogManager::new());
        mgr.register(Arc::new(catalog)).await?;
        let svc = CollectionService::new(StorageConfig {
            storage_locations: vec![crate::core::config::StorageLocation {
                url: format!("file://{}/data", temp_dir.path().display()),
                ..Default::default()
            }],
            ..Default::default()
        })
        .await
        .context("collection service")?
        .with_catalog_manager(mgr);
        Ok((temp_dir, svc))
    }

    /// A collection service over a fresh native catalog in a temp dir (kept
    /// alive by the returned guard), on the default local storage config.
    async fn catalog_backed_service() -> Result<(tempfile::TempDir, CollectionService)> {
        let temp_dir = tempfile::TempDir::new().context("temp dir")?;
        let temp_path = format!("file://{}", temp_dir.path().display());
        let mgr = Arc::new(CatalogManager::new());
        mgr.create_native_catalog("default", &temp_path)
            .await
            .context("create test catalog")?;
        let svc = CollectionService::new(StorageConfig::default())
            .await
            .context("collection service")?
            .with_catalog_manager(mgr);
        Ok((temp_dir, svc))
    }

    /// TD-TIER-1 SC1/SC2: economy persists intent and reports NOT_ACTIVE with
    /// a reason naming the missing dependency; performance is admitted only
    /// with an object-store-backed SST placement (rejected with an actionable
    /// message otherwise — never accepted and silently degraded).
    #[tokio::test]
    async fn economy_persists_intent_and_performance_requires_object_backed_sst() -> Result<()> {
        use crate::proto::proximadb_v1::StorageClass;

        let (_temp_dir, svc) = catalog_backed_service().await?;

        // Economy: accepted, persisted, NOT_ACTIVE with a dependency-naming reason.
        let economy = CollectionConfig {
            name: "sc_economy".to_string(),
            dimension: 8,
            storage_class: Some(StorageClass::Economy as i32),
            ..Default::default()
        };
        assert!(
            svc.create_collection(&economy)
                .await
                .context("create economy collection")?
                .success
        );
        let read_back = svc
            .collection("sc_economy")
            .await?
            .context("economy read")?;
        assert_eq!(
            read_back.config.context("config")?.storage_class,
            Some(StorageClass::Economy as i32)
        );
        let status = read_back.storage_class_status.context("status")?;
        assert_eq!(
            status.state,
            crate::proto::proximadb_v1::storage_class_status::State::NotActive as i32
        );
        assert!(
            status.reason.contains("SC4"),
            "reason names the missing dependency: {}",
            status.reason
        );

        // Performance without a storage path: rejected, naming the requirement.
        let perf_no_path = CollectionConfig {
            name: "sc_perf_no_path".to_string(),
            dimension: 8,
            storage_engine: Some(StorageEngine::Sst as i32),
            storage_class: Some(StorageClass::Performance as i32),
            ..Default::default()
        };
        let error = svc
            .create_collection(&perf_no_path)
            .await
            .expect_err("performance over the local default location is rejected");
        let message = error.to_string();
        assert!(message.contains("object-store-backed"), "{message}");
        assert!(message.contains("file://./data"), "{message}");

        // Performance on a non-SST engine: rejected, naming the engine.
        let perf_helix = CollectionConfig {
            name: "sc_perf_helix".to_string(),
            dimension: 8,
            storage_engine: Some(StorageEngine::Helix as i32),
            storage_class: Some(StorageClass::Performance as i32),
            ..Default::default()
        };
        let error = svc
            .create_collection(&perf_helix)
            .await
            .expect_err("performance on a non-PAX engine is rejected");
        assert!(error.to_string().contains("SST"), "{error}");

        // Performance with SST + an object-store path: ADMITTED. The
        // in-process create then fails at storage-directory creation (no S3
        // backend in the test process) — the assertion is that this failure
        // is the environmental one, never a storage_class rejection: an
        // admission failure would name the class/placement and fire BEFORE
        // any side effect.
        let perf_ok = CollectionConfig {
            name: "sc_perf_ok".to_string(),
            dimension: 8,
            storage_engine: Some(StorageEngine::Sst as i32),
            storage_class: Some(StorageClass::Performance as i32),
            storage_config: Some(crate::proto::proximadb_v1::StorageConfig {
                storage_path: Some("s3://bench/collections/sc_perf_ok".to_string()),
                ..Default::default()
            }),
            ..Default::default()
        };
        let error = svc
            .create_collection(&perf_ok)
            .await
            .expect_err("no S3 backend in-process: directories cannot be created")
            .to_string();
        assert!(
            !error.contains("storage_class") && !error.contains("object-store-backed"),
            "admission must have passed; got: {error}"
        );
        // The environmental signature: storage-directory creation over the
        // object-store location (no S3 backend in-process).
        assert!(error.contains("storage directories"), "{error}");

        // Configured remote DEFAULT (no client path): admissible — the operator's
        // configured location is the resolved placement and is authorized by
        // construction (a bare default StorageConfig resolves to the local
        // "file://./data" and is NOT admissible, per the arm above).
        let remote_default_svc = CollectionService::new(StorageConfig {
            storage_locations: vec![crate::core::config::StorageLocation {
                url: "s3://bench/datasets".to_string(),
                ..Default::default()
            }],
            ..Default::default()
        })
        .await
        .context("service with a configured remote location")?;
        let perf_default = CollectionConfig {
            name: "sc_perf_configured_default".to_string(),
            dimension: 8,
            storage_class: Some(StorageClass::Performance as i32),
            ..Default::default()
        };
        // Admitted: the create fails only at storage-directory creation over
        // the configured s3:// location (environmental), never at admission.
        let error = remote_default_svc
            .create_collection(&perf_default)
            .await
            .expect_err("no S3 backend in-process: directories cannot be created")
            .to_string();
        assert!(
            !error.contains("storage_class") && !error.contains("object-store-backed"),
            "admission must have passed; got: {error}"
        );

        // An explicit path under ANOTHER tenant's prefix is rejected for that
        // tenant, at admission, on the resolved output.
        let other_tenant_path = CollectionConfig {
            name: "sc_perf_other_tenant".to_string(),
            dimension: 8,
            storage_engine: Some(StorageEngine::Sst as i32),
            storage_class: Some(StorageClass::Performance as i32),
            storage_config: Some(crate::proto::proximadb_v1::StorageConfig {
                storage_path: Some("s3://bench/tenants/other-tenant/coll".to_string()),
                ..Default::default()
            }),
            ..Default::default()
        };
        let ctx = crate::storage::tenant::TenantContext::for_tenant_id("acme");
        let error = svc
            .create_collection_with_tenant_context(&other_tenant_path, Some(&ctx))
            .await
            .expect_err("another tenant's prefix is rejected at admission");
        let message = error.to_string();
        assert!(message.contains("other-tenant"), "{message}");
        assert!(message.contains("acme"), "{message}");

        Ok(())
    }

    /// The typed + tenant create directories sit under the TENANT-scoped
    /// base the storage assignment records — the base flush, compaction and
    /// the residency grant resolve paths from — not the raw base (the
    /// directory a tenant's typed segments never landed in).
    #[test]
    fn create_directories_follow_the_tenant_scoped_base() {
        let identity = CollectionIdentity {
            account_id: 7,
            namespace_id: 5,
            collection_id: 9,
        };
        let tenant_base = StoragePath::tenant_root_path("s3://bucket/data", "acme");
        let (wal, data, indexes) = collection_storage_dirs(&tenant_base, "42", Some(identity));
        assert_eq!(
            data,
            "s3://bucket/data/tenants/acme/accounts/000007/005/000009/data"
        );
        // No "{wal}"/"{indexes}" in the assert messages: CodeQL's
        // clear-text-logging rule treats an assert! format message as a log
        // sink, and these paths are built from collection_uuid + path
        // segments, so the interpolated form flagged HIGH on the qa->main
        // promotion (the fixture data is not sensitive, but the gate must
        // stay green). The expected layouts are asserted literally above.
        assert!(
            wal.starts_with("s3://bucket/data/tenants/acme/accounts/"),
            "wal path must live under the tenant accounts prefix"
        );
        assert!(
            indexes.starts_with("s3://bucket/data/tenants/acme/accounts/"),
            "indexes path must live under the tenant accounts prefix"
        );
        assert_eq!(
            format!("{data}/"),
            crate::services::collection::storage_class::residency_prefixes(
                &tenant_base,
                "42",
                Some(identity)
            )[1],
            "the grant protects exactly the directory created"
        );
        // Legacy layout: byte-identical to the historical tenant-aware paths.
        let (wal, data, indexes) = collection_storage_dirs(&tenant_base, "42", None);
        assert_eq!(
            (wal, data, indexes),
            (
                StoragePath::collection_wal_path_with_tenant(
                    "s3://bucket/data",
                    Some("acme"),
                    "42"
                ),
                StoragePath::collection_data_path_with_tenant(
                    "s3://bucket/data",
                    Some("acme"),
                    "42"
                ),
                StoragePath::collection_index_path_with_tenant(
                    "s3://bucket/data",
                    Some("acme"),
                    "42"
                ),
            )
        );
    }

    #[test]
    fn storage_roots_cover_both_layouts() {
        let identity = CollectionIdentity {
            account_id: 7,
            namespace_id: 5,
            collection_id: 9,
        };
        assert_eq!(collection_storage_roots("/b/", "42", None), vec!["/b/42"]);
        assert_eq!(
            collection_storage_roots("/b", "42", Some(identity)),
            vec![
                "/b/42".to_string(),
                "/b/accounts/000007/005/000009".to_string()
            ]
        );
    }

    /// The create CALL SITE builds directories under the tenant-scoped base
    /// the storage assignment records (review SF2: the helper test alone
    /// would pass with the call reverted to the raw base).
    #[tokio::test]
    async fn tenant_create_directories_match_the_storage_assignment() -> Result<()> {
        let (_temp_dir, svc) = catalog_backed_service_with_local_data().await?;
        let ctx = crate::storage::tenant::TenantContext::for_tenant_id("acme");
        let config = CollectionConfig {
            name: "tenant_dirs".to_string(),
            dimension: 8,
            ..Default::default()
        };
        assert!(
            svc.create_collection_with_tenant_context(&config, Some(&ctx))
                .await
                .context("create")?
                .success
        );
        let record = svc
            .get_collection_with_tenant_context("tenant_dirs", Some(&ctx))
            .await?
            .context("record")?;
        let base = record
            .storage_assignment
            .as_ref()
            .context("assignment")?
            .base_location
            .clone();
        assert!(base.ends_with("/tenants/acme"), "{base}");
        let (_, data, _) = collection_storage_dirs(&base, &record.id, None);
        let data_dir = std::path::PathBuf::from(data.trim_start_matches("file://"));
        assert!(
            data_dir.is_dir(),
            "create made {} under the assignment base",
            data_dir.display()
        );
        Ok(())
    }

    /// Dropping a typed collection deletes its account-rooted directory too
    /// (cleanup used to delete only the legacy `{base}/{uuid}` root, leaving
    /// every typed segment in storage).
    #[tokio::test]
    async fn drop_cleanup_deletes_the_typed_root() -> Result<()> {
        let (_temp_dir, svc) = catalog_backed_service_with_local_data().await?;
        let config = CollectionConfig {
            name: "typed_drop".to_string(),
            dimension: 8,
            ..Default::default()
        };
        assert!(
            svc.create_collection(&config)
                .await
                .context("create")?
                .success
        );
        let mut record = svc.collection("typed_drop").await?.context("record")?;
        let identity = CollectionIdentity {
            account_id: 7,
            namespace_id: 5,
            collection_id: 9,
        };
        let assignment = record.storage_assignment.as_mut().context("assignment")?;
        assignment.typed_account_id = Some(identity.account_id);
        assignment.typed_namespace_id = Some(u32::from(identity.namespace_id));
        assignment.typed_collection_id = Some(identity.collection_id);
        let base = assignment.base_location.clone();
        svc.upsert_collection_catalog_asset(&record, Some(identity))
            .await
            .context("record typed identity")?;
        let roots = collection_storage_roots(&base, &record.id, Some(identity));
        let typed_root = std::path::PathBuf::from(roots[1].trim_start_matches("file://"));
        std::fs::create_dir_all(typed_root.join("data")).context("typed dirs")?;
        std::fs::write(typed_root.join("data/L0_x.pax"), b"segment").context("segment")?;

        svc.cleanup_storage_directories("typed_drop", Some(&record))
            .await
            .context("cleanup")?;
        assert!(
            !typed_root.exists(),
            "typed root must be deleted: {}",
            typed_root.display()
        );
        let legacy_root = std::path::PathBuf::from(roots[0].trim_start_matches("file://"));
        assert!(!legacy_root.exists(), "legacy root must be deleted");
        Ok(())
    }

    /// Dropping a collection on an object store deletes its objects, and none of
    /// a collection whose id starts with the same digits, or of another tenant.
    #[tokio::test]
    async fn drop_deletes_the_objects_of_one_collection() -> Result<()> {
        use crate::storage::persistence::filesystem::object_store_fs::test_support::over_store;
        use object_store::ObjectStoreExt;

        const BASE: &str = "s3://bucket/collections/tenants/acme";
        let store = Arc::new(object_store::memory::InMemory::new());
        let (_temp_dir, mut svc) = catalog_backed_service_with_local_data().await?;
        Arc::get_mut(&mut svc.filesystem_factory)
            .context("unique filesystem factory")?
            .register_test_backend("s3", Arc::new(over_store(store.clone())));
        let kept = [
            "collections/tenants/acme/10/data/L0_a.pax",
            "collections/tenants/other/1/data/L0_a.pax",
            "collections/1/data/L0_a.pax",
        ];
        let dropped = [
            "collections/tenants/acme/1/data/L0_a.pax",
            "collections/tenants/acme/1/data/nested/part.pax",
            "collections/tenants/acme/1/wal/1.bcwal",
        ];
        for key in kept.iter().chain(&dropped) {
            store.put(&(*key).into(), "x".into()).await?;
        }
        let mut record = Collection {
            id: "1".to_string(),
            storage_assignment: Some(crate::proto::proximadb_v1::StorageAssignment {
                base_location: BASE.to_string(),
                ..Default::default()
            }),
            ..Default::default()
        };
        let left = || async {
            use futures::TryStreamExt;
            let listed = object_store::ObjectStore::list(store.as_ref(), None);
            let mut keys: Vec<String> = listed
                .map_ok(|meta| meta.location.to_string())
                .try_collect()
                .await?;
            keys.sort();
            anyhow::Ok(keys)
        };
        let mut expected = kept.map(str::to_string).to_vec();
        expected.sort();

        assert_eq!(
            svc.cleanup_storage_directories("one", Some(&record))
                .await?,
            3
        );
        assert_eq!(left().await?, expected);
        // Again, with nothing there.
        assert_eq!(
            svc.cleanup_storage_directories("one", Some(&record))
                .await?,
            3
        );
        record.id = String::new();
        let refused = svc
            .cleanup_storage_directories("no id", Some(&record))
            .await;
        assert!(refused.is_err(), "no id, no delete");
        assert_eq!(left().await?, expected);
        Ok(())
    }

    /// A caller that goes away at once does not stop the removal, a name that
    /// object keys must encode is removed too, and the requests are billed to
    /// the collection's owner.
    #[tokio::test]
    async fn an_abandoned_drop_still_deletes_the_files() -> Result<()> {
        use crate::storage::persistence::filesystem::object_store_fs::test_support::over_store;
        use crate::storage::persistence::filesystem::{FileSystem, FsResult};
        use futures::StreamExt;
        use object_store::{ObjectStore, ObjectStoreExt};

        #[derive(Debug)]
        struct Billed {
            inner: Arc<dyn FileSystem>,
            owner: tokio::sync::mpsc::UnboundedSender<Option<String>>,
        }
        proximadb_storage_filesystem_types::forward_filesystem_impl! {
            impl FileSystem for Billed => inner;
            forward [
                as_any, filesystem_type, write, append, delete, exists, metadata, list,
                create_dir, create_dir_all, copy, move_file, sync, open_file,
            ];
            {
                async fn read(&self, path: &str) -> FsResult<Vec<u8>> {
                    self.inner.read(path).await
                }
                async fn remove_dir_all(&self, path: &str) -> FsResult<()> {
                    let trace = crate::observability::io_trace::current_handle();
                    let owner = trace.as_ref().and_then(|trace| trace.provider_owner());
                    let _ = self.owner.send(owner.map(|owner| owner.as_str().to_string()));
                    self.inner.remove_dir_all(path).await
                }
            }
        }

        let store = Arc::new(object_store::memory::InMemory::new());
        let (owner, mut owners) = tokio::sync::mpsc::unbounded_channel();
        let (_temp_dir, mut svc) = catalog_backed_service_with_local_data().await?;
        let inner = Arc::new(over_store(store.clone()));
        Arc::get_mut(&mut svc.filesystem_factory)
            .context("unique filesystem factory")?
            .register_test_backend("s3", Arc::new(Billed { inner, owner }));
        let mut named = CollectionConfig::default();
        proximadb_tenant::stamp_collection_owner(&mut named, "acme");
        let free_text = CollectionConfig {
            owner: Some("the search team".to_string()),
            ..Default::default()
        };
        for (config, billed) in [
            (named, "acme"),
            (CollectionConfig::default(), "default_tenant"),
            (free_text, "default_tenant"),
        ] {
            let key = "tenants/müller~1/7/data/a.pax";
            store.put(&key.into(), "x".into()).await?;
            let record = Collection {
                id: "7".to_string(),
                config: Some(config),
                storage_assignment: Some(crate::proto::proximadb_v1::StorageAssignment {
                    base_location: "s3://bucket/tenants/müller~1".to_string(),
                    ..Default::default()
                }),
                ..Default::default()
            };
            drop(svc.cleanup_storage_directories("abandoned", Some(&record)));

            assert_eq!(owners.recv().await.flatten().as_deref(), Some(billed));
            let mut waits = 0;
            while store.list(None).next().await.is_some() {
                waits += 1;
                anyhow::ensure!(waits < 100, "{billed}: the file is still there");
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
        }
        Ok(())
    }

    /// What a drop deletes, by who owns the files: a table over another
    /// system's files loses its catalog entry only, and a table with a published
    /// warehouse copy loses the collection's own files, not that copy.
    /// A path resolver that answers `{root}/{collection id}`.
    struct UnderRoot(String);

    #[async_trait::async_trait]
    impl crate::storage::trait_components::path_resolver::CollectionPathResolver for UnderRoot {
        fn name(&self) -> &'static str {
            "under_root"
        }

        async fn resolve_base_location(&self, collection_id: &str) -> Result<String> {
            Ok(format!("{}/{collection_id}", self.0))
        }

        async fn resolve_storage_assignment(
            &self,
            _collection_id: &str,
        ) -> Result<crate::storage::trait_components::path_resolver::StorageAssignment> {
            anyhow::bail!("a drop asks this resolver for a base only")
        }

        async fn collection_exists(&self, _collection_id: &str) -> Result<bool> {
            Ok(true)
        }
    }

    #[tokio::test]
    async fn drop_deletes_only_files_proximadb_owns() -> Result<()> {
        use crate::storage::persistence::filesystem::object_store_fs::test_support::over_store;
        use object_store::ObjectStoreExt;
        use proximadb_catalog::{CatalogPhysicalFormat, CatalogStorageLayout};

        let (mut svc, manager, _temp_dir) =
            catalog_service(Some(proximadb_tenant::TenantDeploymentMode::MultiTenant)).await?;
        let store = Arc::new(object_store::memory::InMemory::new());
        Arc::get_mut(&mut svc.filesystem_factory)
            .context("unique filesystem factory")?
            .register_test_backend("s3", Arc::new(over_store(store.clone())));
        svc.storage_config.storage_locations = vec![crate::core::config::StorageLocation {
            url: "s3://bucket/own".to_string(),
            ..Default::default()
        }];
        let ctx = crate::storage::tenant::TenantContext::for_tenant_id("acme");
        let catalog = manager.default_catalog().await?;
        let ddl = crate::services::DdlService::new(manager.clone());

        for (name, external) in [("lake_events", true), ("published", false)] {
            let statement = crate::query::sql_frontend::SqlFrontendParser::new()
                .parse_ddl(&format!(
                    "CREATE TABLE {name} (id TEXT PRIMARY KEY, embedding VECTOR(128))"
                ))?
                .context("a DDL statement")?;
            ddl.execute_scoped(statement, Some("acme")).await?;
            let key = TableIdentifier::new(vec!["acme".to_string(), "default".to_string()], name);
            let foreign = format!("lake/{name}");
            let mut layout = CatalogStorageLayout::federated_read(
                "second",
                CatalogPhysicalFormat::Parquet,
                format!("s3://bucket/{foreign}"),
            );
            if external {
                catalog
                    .set_storage_layouts(&key, vec![layout.clone()])
                    .await?;
                // Without a backing collection there is nothing to drop here.
                let missing = svc
                    .delete_collection_with_tenant_context(name, Some(&ctx))
                    .await?;
                assert_eq!(missing.error_code.as_deref(), Some("COLLECTION_NOT_FOUND"));
                assert!(catalog.table_exists(&key).await?);
            }
            let created =
                <CollectionService as proximadb_runtime::CollectionPort>::create_collection(
                    &svc,
                    collection_config(name),
                    Some("acme"),
                )
                .await?;
            let id = created.id;
            let base = created
                .storage_assignment
                .context("a storage assignment")?
                .base_location;
            let own = base
                .strip_prefix("s3://bucket/own")
                .context("the configured location")?;
            let own = format!("own{own}/{id}/data/L0_a.pax");
            if !external {
                layout.authority = proximadb_catalog::CatalogAuthorityMode::ProjectionPublication;
                let mut layouts = catalog.get_table(&key).await?.storage_layouts;
                layouts.push(layout);
                catalog.set_storage_layouts(&key, layouts).await?;
            }
            // As the server does: a drop also removes the collection's log. Its
            // configured places are the storage locations.
            let mut config =
                crate::storage::persistence::write_ahead_log::config::WALConfig::default();
            config.multi_disk.data_directories = vec!["s3://bucket/own".to_string()];
            // A resolver answers a folder under the root it is given: here under the
            // other system's location, which is never a place to remove from.
            svc.attach_write_log(Arc::new(
                crate::storage::persistence::write_ahead_log::WriteAheadLogManager::new_with_path_resolver(
                    Arc::new(crate::storage::persistence::write_ahead_log::WalContext::new()),
                    config,
                    "resolved".to_string(),
                    Arc::new(UnderRoot("s3://bucket/lake/lake_events".to_string())),
                )
                .await?,
            ));
            let log = format!("{}/log.bcwal", own.trim_end_matches("/data/L0_a.pax"));
            let log = log.replace("/log.bcwal", "/wal/log.bcwal");
            let beside = own.replace("/data/L0_a.pax", "/beside");
            let kept = [
                format!("{foreign}/a.parquet"),
                format!("{foreign}/{id}/b.parquet"),
                format!("{foreign}/{id}/wal/c.bcwal"),
                format!("{foreign}/{id}/{id}/wal/d.bcwal"),
            ];
            for file in kept.iter().chain([&own, &log, &beside]) {
                store.put(&file.as_str().into(), "x".into()).await?;
            }

            let dropped = svc
                .delete_collection_with_tenant_context(name, Some(&ctx))
                .await?;
            assert!(dropped.success, "{name}: {:?}", dropped.error_code);
            assert!(!catalog.table_exists(&key).await?, "{name}");
            for file in &kept {
                let found = store.head(&file.as_str().into()).await;
                assert!(found.is_ok(), "{name}: the drop deleted {file}");
            }
            let own = store.head(&own.as_str().into()).await;
            assert!(
                own.is_err(),
                "{name}: ProximaDB's own backing collection file must be deleted (ADR-106 D1)"
            );
            assert!(
                store.head(&log.as_str().into()).await.is_err(),
                "{name}: the log goes"
            );
            let beside = store.head(&beside.as_str().into()).await;
            assert!(
                beside.is_err(),
                "{name}: a file under ProximaDB's own backing collection root goes (ADR-106 D1)"
            );
        }
        Ok(())
    }

    /// TD-OBJSTORE-7: a user-supplied `storage_path` ending in `tenants` must
    /// never place `{base}/{id}` directly under `tenants/` where it could alias
    /// another tenant's directory. ProximaDB isolates its leaf under
    /// `collections/{id}` and dropping deletes only that leaf.
    #[tokio::test]
    async fn storage_path_ending_in_tenants_never_deletes_tenant_directory() -> Result<()> {
        use object_store::ObjectStoreExt;

        let store = Arc::new(object_store::memory::InMemory::new());
        let (_temp_dir, mut svc) = catalog_backed_service_with_local_data().await?;
        let s3_fs = Arc::new(
            crate::storage::persistence::filesystem::object_store_fs::test_support::over_store(
                store.clone(),
            ),
        );
        Arc::get_mut(&mut svc.filesystem_factory)
            .context("unique filesystem factory")?
            .register_test_backend("s3", s3_fs);

        let mut cfg = collection_config("tenants_alias_guard");
        cfg.storage_engine = Some(StorageEngine::Sst as i32);
        cfg.storage_config = Some(crate::proto::proximadb_v1::StorageConfig {
            storage_path: Some("s3://bucket/tenants".to_string()),
            ..Default::default()
        });
        let created = svc.create_collection(&cfg).await?;
        assert!(created.success, "create failed: {:?}", created.error_code);
        let coll = created.collection.context("created collection")?;
        let id = coll.id.clone();

        let base = coll
            .storage_assignment
            .as_ref()
            .context("storage_assignment")?
            .base_location
            .as_str();
        assert!(
            base.ends_with("/tenants/collections"),
            "expected isolated leaf base ending in /tenants/collections, got {base}"
        );

        let victim_tenant_file = format!("tenants/{id}/data/other_tenant.pax");
        let own_file = format!("tenants/collections/{id}/data/L0_own.pax");
        store
            .put(&victim_tenant_file.as_str().into(), "keep".into())
            .await?;
        store.put(&own_file.as_str().into(), "drop".into()).await?;

        let deleted = svc.delete_collection("tenants_alias_guard").await?;
        assert!(deleted.success, "delete failed: {:?}", deleted.error_code);
        assert!(
            store
                .head(&victim_tenant_file.as_str().into())
                .await
                .is_ok(),
            "tenant directory under tenants/{id} must never be deleted"
        );
        assert!(
            store.head(&own_file.as_str().into()).await.is_err(),
            "ProximaDB's own isolated leaf must be deleted"
        );
        Ok(())
    }

    /// ADR-106 D1 / TD-FLUSH-8: a WAL log base whose `{base}/{id}/wal` folder
    /// lands inside a kept external location (or matches across `file://` vs bare
    /// local paths) must be filtered out before `forget_collection` runs.
    #[test]
    fn log_base_overlap_blocks_parent_whose_wal_folder_lands_in_kept_location() {
        assert!(
            CollectionService::log_base_overlaps_protected(
                "s3://bucket/lake",
                "42",
                "s3://bucket/lake/42"
            ),
            "parent log base whose {{base}}/42/wal lands inside kept external dir must be blocked"
        );
        assert!(
            CollectionService::log_base_overlaps_protected(
                "file:///data/lake",
                "42",
                "/data/lake/42"
            ),
            "file:// vs bare local path aliasing must be blocked"
        );
        assert!(
            !CollectionService::log_base_overlaps_protected(
                "s3://bucket/own",
                "42",
                "s3://bucket/lake/42"
            ),
            "unrelated ProximaDB-owned log base must remain eligible for WAL removal"
        );
    }

    /// TD-TIER-1 SC5 (review S2): the access tier is admitted on the resolved
    /// placement at create and on the existing placement at update — refused
    /// on local storage (it would be dropped silently), refused for unknown
    /// numbers (incl. archive's raw 4), admitted on an object-store path.
    #[tokio::test]
    async fn access_tier_admission_on_create_and_update() -> Result<()> {
        use crate::proto::proximadb_v1::AccessTier;

        let (_temp_dir, svc) = catalog_backed_service().await?;

        // Local default placement: an explicit tier is refused, by name.
        let local_tiered = CollectionConfig {
            name: "tier_local".to_string(),
            dimension: 8,
            default_access_tier: Some(AccessTier::Cool as i32),
            ..Default::default()
        };
        let message = svc
            .create_collection(&local_tiered)
            .await
            .expect_err("a tier on local storage is refused")
            .to_string();
        assert!(message.contains("object-store placement"), "{message}");

        // Archive's provider number (4) is not an AccessTier: refused.
        let archive = CollectionConfig {
            name: "tier_archive".to_string(),
            dimension: 8,
            default_access_tier: Some(4),
            storage_config: Some(crate::proto::proximadb_v1::StorageConfig {
                storage_path: Some("s3://bench/collections/tier_archive".to_string()),
                ..Default::default()
            }),
            ..Default::default()
        };
        let message = svc
            .create_collection(&archive)
            .await
            .expect_err("unknown tier number is refused")
            .to_string();
        assert!(message.contains("default_access_tier"), "{message}");

        // Object-store path: ADMITTED (the in-process create then fails only
        // at storage-directory creation — no S3 backend here).
        let s3_tiered = CollectionConfig {
            name: "tier_s3".to_string(),
            dimension: 8,
            default_access_tier: Some(AccessTier::Cold as i32),
            storage_config: Some(crate::proto::proximadb_v1::StorageConfig {
                storage_path: Some("s3://bench/collections/tier_s3".to_string()),
                ..Default::default()
            }),
            ..Default::default()
        };
        let message = svc
            .create_collection(&s3_tiered)
            .await
            .expect_err("no S3 backend in-process")
            .to_string();
        assert!(
            !message.contains("default_access_tier") && !message.contains("object-store placement"),
            "admission must have passed; got: {message}"
        );

        // Update on a local collection: refused before persisting; the
        // recorded tier stays unset.
        let plain = CollectionConfig {
            name: "tier_update".to_string(),
            dimension: 8,
            ..Default::default()
        };
        assert!(
            svc.create_collection(&plain)
                .await
                .context("create")?
                .success
        );
        let update = CollectionConfig {
            default_access_tier: Some(AccessTier::Cool as i32),
            ..Default::default()
        };
        let message = svc
            .update_collection("tier_update", Some(update))
            .await
            .expect_err("a tier on a local placement is refused at update")
            .to_string();
        assert!(message.contains("object-store placement"), "{message}");
        let read_back = svc.collection("tier_update").await?.context("read")?;
        assert_eq!(
            read_back.config.context("config")?.default_access_tier,
            None
        );
        Ok(())
    }

    /// TD-TIER-1 SC1/SC2 update semantics: an unrelated update preserves the
    /// recorded class (no silent reset); an unknown number is rejected; a
    /// class change re-runs admission; and a storage-path mutation is
    /// rejected as an immutable-placement change (it used to be silently
    /// dropped by the merge).
    #[tokio::test]
    async fn update_collection_storage_class_semantics() -> Result<()> {
        use crate::proto::proximadb_v1::StorageClass;

        let (_temp_dir, svc) = catalog_backed_service().await?;

        let config = CollectionConfig {
            name: "sc_update".to_string(),
            dimension: 8,
            storage_class: Some(StorageClass::Economy as i32),
            ..Default::default()
        };
        assert!(
            svc.create_collection(&config)
                .await
                .context("create")?
                .success
        );

        // Unrelated update (description only): class preserved.
        let unrelated = CollectionConfig {
            description: Some("tweaked".to_string()),
            ..Default::default()
        };
        assert!(
            svc.update_collection("sc_update", Some(unrelated))
                .await?
                .success
        );
        let read_back = svc.collection("sc_update").await?.context("read")?;
        assert_eq!(
            read_back.config.context("config")?.storage_class,
            Some(StorageClass::Economy as i32),
            "an unrelated update must not reset the storage class"
        );

        // Unknown number on update: rejected.
        let bad = CollectionConfig {
            storage_class: Some(-7),
            ..Default::default()
        };
        let error = svc
            .update_collection("sc_update", Some(bad))
            .await
            .expect_err("unknown storage class number on update is rejected");
        assert!(error.to_string().contains("-7"), "{error}");

        // Same-value re-apply: an accepted idempotent no-op.
        let same = CollectionConfig {
            storage_class: Some(StorageClass::Economy as i32),
            ..Default::default()
        };
        assert!(
            svc.update_collection("sc_update", Some(same))
                .await?
                .success
        );
        let read_back = svc.collection("sc_update").await?.context("read")?;
        assert_eq!(
            read_back.config.context("config")?.storage_class,
            Some(StorageClass::Economy as i32)
        );

        // SC3-2b: a DIFFERENT class is re-admitted, not rejected. Entry to
        // PERFORMANCE re-runs the SC2 floor first: this collection's local
        // placement (file://) is inadmissible, so the update is refused
        // BEFORE the config persists — the recorded economy class survives.
        // (A pool-less deployment refuses one step later, at the registry
        // peek — covered by the registry's own gates.)
        let perf = CollectionConfig {
            storage_class: Some(StorageClass::Performance as i32),
            ..Default::default()
        };
        let error = svc
            .update_collection("sc_update", Some(perf))
            .await
            .expect_err("PERFORMANCE entry onto an inadmissible placement is refused");
        let message = error.to_string();
        assert!(message.contains("object-store-backed"), "{message}");
        let read_back = svc.collection("sc_update").await?.context("read")?;
        assert_eq!(
            read_back.config.context("config")?.storage_class,
            Some(StorageClass::Economy as i32),
            "a refused class change must not alter the recorded class"
        );

        // economy → balanced: a real mutation through the surface — the
        // class changes and the generation bumps monotonically (legacy
        // heuristic is 1 for a class persisted at create ⇒ now 2).
        let balanced = CollectionConfig {
            storage_class: Some(StorageClass::Balanced as i32),
            ..Default::default()
        };
        assert!(
            svc.update_collection("sc_update", Some(balanced))
                .await?
                .success
        );
        let read_back = svc.collection("sc_update").await?.context("read")?;
        let config = read_back.config.context("config")?;
        assert_eq!(config.storage_class, Some(StorageClass::Balanced as i32));
        assert_eq!(
            config.policy_generation,
            Some(2),
            "an actual class change bumps the monotonic generation"
        );

        // balanced → economy: bumps again; same-value re-apply does not.
        let economy = CollectionConfig {
            storage_class: Some(StorageClass::Economy as i32),
            ..Default::default()
        };
        assert!(
            svc.update_collection("sc_update", Some(economy))
                .await?
                .success
        );
        let read_back = svc.collection("sc_update").await?.context("read")?;
        assert_eq!(
            read_back.config.context("config")?.policy_generation,
            Some(3)
        );
        let same_again = CollectionConfig {
            storage_class: Some(StorageClass::Economy as i32),
            ..Default::default()
        };
        assert!(
            svc.update_collection("sc_update", Some(same_again))
                .await?
                .success
        );
        let read_back = svc.collection("sc_update").await?.context("read")?;
        assert_eq!(
            read_back.config.context("config")?.policy_generation,
            Some(3),
            "a same-value re-apply does not bump the generation"
        );

        // Storage-path mutation: rejected as an immutable-placement change.
        let move_config = CollectionConfig {
            storage_config: Some(crate::proto::proximadb_v1::StorageConfig {
                storage_path: Some("s3://other/place".to_string()),
                ..Default::default()
            }),
            ..Default::default()
        };
        let error = svc
            .update_collection("sc_update", Some(move_config))
            .await
            .expect_err("storage path mutation is rejected");
        assert!(error.to_string().contains("cannot be changed"), "{error}");

        Ok(())
    }

    /// TD-TIER-1 SC4/SC6: after an idle-reclaim sweep or explicit release (or
    /// when a PERFORMANCE collection holds no grant in an armed registry),
    /// `overlay_live_residency` reports the actual grant status instead of
    /// falling back to a stale "not implemented" projection.
    #[tokio::test]
    async fn overlay_live_residency_reports_reclaimed_released_and_absent_grants() -> Result<()> {
        let _guard = crate::services::collection::reservation::residency_test_gate();
        use crate::proto::proximadb_v1::{StorageClass, storage_class_status::State};
        use crate::services::collection::reservation::ReservationPoolConfig;

        let temp_dir = tempfile::TempDir::new().context("temp dir")?;
        let pool_path = temp_dir.path().join("pool");
        let pool = ReservationPoolConfig {
            id: "sc4-status-pool".to_string(),
            path: pool_path.to_string_lossy().into_owned(),
            allocatable_bytes: 16 * 1024 * 1024,
            tenant_limit_bytes: Some(16 * 1024 * 1024),
            overhead_factor: 0.1,
            default_grant_bytes: 1024 * 1024,
            is_default: true,
            idle_reclaim_secs: 60,
            idle_reclaim_min_lifetime_secs: 30,
            warm_bandwidth_mib_per_s: 0,
            dram_budget_bytes: None,
        };
        let svc = CollectionService::new(StorageConfig {
            reservation_pools: vec![pool],
            ..Default::default()
        })
        .await
        .context("collection service with reservation pool")?;
        let registry = svc
            .reservations()
            .context("armed reservation registry")?
            .clone();

        let make_collection = |id: &str| Collection {
            id: id.to_string(),
            config: Some(CollectionConfig {
                name: id.to_string(),
                dimension: 8,
                storage_engine: Some(StorageEngine::Sst as i32),
                storage_class: Some(StorageClass::Performance as i32),
                policy_generation: Some(1),
                ..Default::default()
            }),
            ..Default::default()
        };

        let t0 = 1_700_000_000i64;
        // 1. Idle-reclaimed grant -> names the grant id and idle-timeout reclaim.
        let reclaimed_grant = registry
            .reserve_for_performance("tenant-a", "col-reclaimed", t0, &[], None)
            .await
            .context("reserve reclaimed grant")?;
        let reclaimed = registry.reclaim_idle_grants(t0 + 120).await;
        assert_eq!(reclaimed.len(), 1);
        assert_eq!(reclaimed[0].id, reclaimed_grant.id);

        let mut col_reclaimed = make_collection("col-reclaimed");
        svc.overlay_live_residency(&mut col_reclaimed).await;
        let status = col_reclaimed
            .storage_class_status
            .context("reclaimed status")?;
        assert_eq!(status.state, State::NotActive as i32);
        assert_eq!(status.reserved_bytes, 0);
        assert!(
            status.reason.contains(&reclaimed_grant.id)
                && status.reason.contains("reclaimed after idle timeout"),
            "expected idle-reclaim reason, got: {}",
            status.reason
        );
        assert!(
            !status.reason.contains("not implemented"),
            "{}",
            status.reason
        );

        // 2. Explicitly released grant -> names the grant id and explicit release.
        let released_grant = registry
            .reserve_for_performance("tenant-a", "col-released", t0 + 200, &[], None)
            .await
            .context("reserve released grant")?;
        registry
            .release_for_collection("tenant-a", "col-released", t0 + 210)
            .await;

        let mut col_released = make_collection("col-released");
        svc.overlay_live_residency(&mut col_released).await;
        let status = col_released
            .storage_class_status
            .context("released status")?;
        assert_eq!(status.state, State::NotActive as i32);
        assert!(
            status.reason.contains(&released_grant.id) && status.reason.contains("was released"),
            "expected explicit release reason, got: {}",
            status.reason
        );
        assert!(!status.reason.contains("idle timeout"), "{}", status.reason);
        assert!(
            !status.reason.contains("not implemented"),
            "{}",
            status.reason
        );

        // 3. Collection with no live or retained released grant in the armed registry.
        let mut col_absent = make_collection("col-never-admitted");
        svc.overlay_live_residency(&mut col_absent).await;
        let status = col_absent.storage_class_status.context("absent status")?;
        assert_eq!(status.state, State::NotActive as i32);
        assert!(
            status
                .reason
                .contains("no active performance reservation grant"),
            "expected absent-grant reason, got: {}",
            status.reason
        );
        assert!(
            !status.reason.contains("not implemented"),
            "{}",
            status.reason
        );

        Ok(())
    }

    /// TD-TIER-1 SC2/SC3/SC6: on a standard multi-tenant server (without a
    /// wired `TenantManager`), `create_collection_for_request` must still
    /// attribute PERFORMANCE reservation grants and per-tenant limits to the
    /// requesting tenant (not `"default"`) and enforce cross-tenant explicit
    /// `storage_path` isolation at admission.
    #[tokio::test]
    async fn create_collection_attributes_reservation_and_admission_to_request_tenant() -> Result<()>
    {
        let _guard = crate::services::collection::reservation::residency_test_gate();
        use crate::proto::proximadb_v1::StorageClass;
        use crate::services::collection::reservation::ReservationPoolConfig;
        use proximadb_tenant::RequestTenant;

        let temp_dir = tempfile::TempDir::new().context("temp dir")?;
        let pool_path = temp_dir.path().join("pool");
        let meta_path = format!("file://{}", temp_dir.path().join("meta").display());
        let catalog_mgr = Arc::new(CatalogManager::new());
        catalog_mgr
            .create_native_catalog("default", &meta_path)
            .await
            .context("create catalog")?;
        let pool = ReservationPoolConfig {
            id: "sc6-tenant-attr".to_string(),
            path: pool_path.to_string_lossy().into_owned(),
            // Permit three distinct tenants so rejection can only be a tenant limit.
            allocatable_bytes: 4 * 1024 * 1024,
            // One-grant per-tenant limit (1 MiB * 1.1 = 1,153,434 B < 1.5 MiB < 2 grants).
            tenant_limit_bytes: Some(1_500_000),
            overhead_factor: 0.1,
            default_grant_bytes: 1024 * 1024,
            is_default: true,
            idle_reclaim_secs: 0,
            idle_reclaim_min_lifetime_secs: 3600,
            warm_bandwidth_mib_per_s: 0,
            dram_budget_bytes: None,
        };
        let mut svc = CollectionService::new(StorageConfig {
            storage_locations: vec![crate::core::config::StorageLocation {
                url: "s3://bench-bucket/collections".to_string(),
                ..Default::default()
            }],
            reservation_pools: vec![pool],
            ..Default::default()
        })
        .await
        .context("collection service")?
        .with_catalog_manager(catalog_mgr);
        Arc::get_mut(&mut svc.filesystem_factory)
            .context("unique filesystem factory")?
            .register_test_backend(
                "s3",
                crate::storage::persistence::filesystem::test_object_store::TestObjectStore::new(),
            );
        let registry = svc
            .reservations()
            .context("armed reservation registry")?
            .clone();

        // 1. Cross-tenant explicit storage_path is rejected for tenant-a even
        // when TenantManager is None.
        let cross_tenant = CollectionConfig {
            name: "perf_cross_tenant".to_string(),
            owner: Some("tenant-b".to_string()),
            tags: vec!["tenant:tenant-b".to_string()],
            dimension: 8,
            storage_engine: Some(StorageEngine::Sst as i32),
            storage_class: Some(StorageClass::Performance as i32),
            storage_config: Some(crate::proto::proximadb_v1::StorageConfig {
                storage_path: Some("s3://bench-bucket/tenants/tenant-b/coll".to_string()),
                ..Default::default()
            }),
            ..Default::default()
        };
        let err = svc
            .create_collection_for_request(&cross_tenant, RequestTenant::Named("tenant-a"))
            .await
            .expect_err("cross-tenant prefix must be rejected without TenantManager");
        let msg = err.to_string();
        assert!(
            msg.contains("tenants/tenant-b") && msg.contains("tenant-a"),
            "unexpected cross-tenant error: {msg}"
        );
        for tenant in [RequestTenant::Default, RequestTenant::Unresolved] {
            let error = svc
                .create_collection_for_request(&cross_tenant, tenant)
                .await
                .expect_err("an unscoped owner field cannot authorize a tenant path");
            assert!(error.to_string().contains("requesting tenant is 'default'"));
        }

        // 2. Successful PERFORMANCE create attributes the grant to tenant-a
        // (not "default"), enforces tenant-a's per-tenant limit, and still
        // admits tenant-b independently.
        let make_perf = |name: &str| CollectionConfig {
            name: name.to_string(),
            dimension: 8,
            storage_engine: Some(StorageEngine::Sst as i32),
            storage_class: Some(StorageClass::Performance as i32),
            ..Default::default()
        };
        let resp_a1 = svc
            .create_collection_for_request(&make_perf("perf_a1"), RequestTenant::Named("tenant-a"))
            .await
            .context("create perf_a1")?;
        assert!(resp_a1.success);
        let id_a1 = resp_a1.collection.context("col a1")?.id;
        let grant_a1 = registry
            .live_grant_for_collection(&id_a1)
            .await
            .context("grant a1")?;
        assert_eq!(
            grant_a1.tenant_id, "tenant-a",
            "grant must be charged to tenant-a, not default"
        );

        // Second grant for tenant-a hits tenant_limit_bytes (1.5 MiB).
        let err_a2 = svc
            .create_collection_for_request(&make_perf("perf_a2"), RequestTenant::Named("tenant-a"))
            .await
            .expect_err("second grant for tenant-a must hit tenant_limit_bytes");
        assert!(
            err_a2.to_string().contains("PERFORMANCE admission refused"),
            "unexpected limit error: {err_a2}"
        );

        // Tenant-b gets its own independent grant under tenant-b.
        let resp_b1 = svc
            .create_collection_for_request(&make_perf("perf_b1"), RequestTenant::Named("tenant-b"))
            .await
            .context("create perf_b1")?;
        assert!(resp_b1.success);
        let id_b1 = resp_b1.collection.context("col b1")?.id;
        let grant_b1 = registry
            .live_grant_for_collection(&id_b1)
            .await
            .context("grant b1")?;
        assert_eq!(
            grant_b1.tenant_id, "tenant-b",
            "grant must be charged to tenant-b, not default"
        );

        // The config alone cannot choose who pays. A wrong tenant-a charge
        // would hit its limit, while a default charge must still fit.
        let mut anonymous = make_perf("perf_default");
        anonymous.owner = Some("tenant-a".to_string());
        anonymous.tags.push("tenant:tenant-a".to_string());
        let created = svc
            .create_collection_for_request(&anonymous, RequestTenant::Default)
            .await?
            .collection
            .context("default collection")?;
        assert_eq!(
            proximadb_tenant::collection_owner(&created),
            proximadb_tenant::CollectionOwner::Unattributed
        );
        let grant = registry
            .live_grant_for_collection(&created.id)
            .await
            .context("default grant")?;
        assert_eq!(grant.tenant_id, proximadb_tenant::DEFAULT_TENANT);

        Ok(())
    }

    /// TD-VIPER-1 S2 (ADR-093) create-path negative control: the manager-level
    /// guard must refuse BOTH the deprecated VIPER selection AND any engine
    /// that cannot construct (MMAP/Hybrid are unimplemented) — before the
    /// collection is persisted, not silently at first flush/read.
    #[tokio::test]
    async fn create_collection_rejects_viper_and_unconstructible_engines() -> Result<()> {
        let service = CollectionService::new(StorageConfig::default())
            .await
            .context("collection service")?;
        for (engine, label) in [
            (StorageEngine::Viper, "viper (ADR-093 deprecation)"),
            (StorageEngine::Mmap, "mmap (unimplemented)"),
            (StorageEngine::Hybrid, "hybrid (unimplemented)"),
        ] {
            let config = CollectionConfig {
                name: format!(
                    "create_reject_{}",
                    label.split(' ').next().unwrap_or("engine")
                ),
                dimension: 8,
                storage_engine: Some(engine as i32),
                primary_index: Some("default".to_string()),
                auto_index_selection: Some(false),
                ..Default::default()
            };
            let result = service.create_collection(&config).await;
            assert!(
                result.is_err(),
                "create must reject {label}; got: {result:?}"
            );
        }

        Ok(())
    }

    /// TD-VIPER-1 S2 (ADR-093): `update_collection` must refuse a VIPER
    /// storage_engine the same way `create_collection` does — the guard
    /// travels with the field, not just the one wired creation call site.
    #[tokio::test]
    async fn update_collection_rejects_viper_storage_engine() -> Result<()> {
        use tempfile::TempDir;

        let temp_dir = TempDir::new().context("temp dir")?;
        let temp_path = format!("file://{}", temp_dir.path().display());
        let mgr = Arc::new(CatalogManager::new());
        mgr.create_native_catalog("default", &temp_path)
            .await
            .context("create test catalog")?;
        let svc = CollectionService::new(StorageConfig::default())
            .await
            .context("collection service")?
            .with_catalog_manager(mgr);

        let name = "viper_update_reject";
        let config = CollectionConfig {
            name: name.to_string(),
            dimension: 8,
            storage_engine: Some(StorageEngine::Sst as i32),
            primary_index: Some("default".to_string()),
            auto_index_selection: Some(false),
            ..Default::default()
        };
        assert!(
            svc.create_collection(&config)
                .await
                .context("create collection")?
                .success
        );

        let update = CollectionConfig {
            storage_engine: Some(StorageEngine::Viper as i32),
            ..Default::default()
        };
        let result = svc.update_collection(name, Some(update)).await;
        assert!(
            result.is_err(),
            "update_collection must reject a VIPER storage_engine, got: {result:?}"
        );

        Ok(())
    }
}

// ── CollectionPort impl ───────────────────────────────────────────────────────

#[async_trait::async_trait]
impl proximadb_runtime::CollectionPort for CollectionService {
    async fn drop_as_read(
        &self,
        read: &Collection,
    ) -> anyhow::Result<proximadb_runtime::service_ports::StorageRemoval> {
        self.drop_exactly(read).await
    }

    async fn get_collection(
        &self,
        identifier: &str,
        tenant_id: Option<&str>,
    ) -> anyhow::Result<Option<crate::proto::proximadb_v1::Collection>> {
        self.collection_for_tenant(identifier, tenant_id).await
    }

    async fn enrich_collection_status(
        &self,
        collection: &mut crate::proto::proximadb_v1::Collection,
    ) {
        self.overlay_live_residency(collection).await;
    }

    async fn create_collection(
        &self,
        mut config: crate::proto::proximadb_v1::CollectionConfig,
        tenant_id: Option<&str>,
    ) -> anyhow::Result<crate::proto::proximadb_v1::Collection> {
        let request_tenant = proximadb_tenant::RequestTenant::resolved(tenant_id);
        // Stamp the creating tenant as owner. Without a creating tenant the
        // owner is never taken from the config: client-supplied owner signals
        // are dropped. TD-METERDIR-1 step 14: a request that learned no tenant
        // is refused on a multi-tenant server.
        match request_tenant.named() {
            Some(tenant) => proximadb_tenant::stamp_collection_owner(&mut config, tenant),
            None => proximadb_tenant::clear_collection_owner(&mut config),
        }
        let resp = self
            .create_collection_for_request(&config, request_tenant)
            .await?;
        // A taken name is the caller's conflict, not a server failure: say
        // "already exists" so every surface maps it to its conflict status
        // (REST 409, pgwire's idempotent backing-collection create).
        if resp.error_code.as_deref() == Some("COLLECTION_EXISTS") {
            anyhow::bail!(
                "collection '{}' already exists (COLLECTION_EXISTS)",
                config.name
            );
        }
        resp.collection.ok_or_else(|| {
            anyhow::anyhow!(
                "create_collection returned no collection: error_code={:?}",
                resp.error_code
            )
        })
    }

    async fn update_collection(
        &self,
        id: &str,
        config: crate::proto::proximadb_v1::CollectionConfig,
        tenant_id: Option<&str>,
    ) -> anyhow::Result<crate::proto::proximadb_v1::Collection> {
        // Scoped to the request tenant (no tenant ⇒ deny). TD-COLLNAME-1
        // (review F1): the update must act on the record the tenant scoping
        // resolved (by id) — re-resolving the caller's identifier system-wide
        // would refuse when another tenant holds the same name.
        let start_time = std::time::Instant::now();
        let _rmw = COLLECTION_CONFIG_RMW.lock().await;
        let target = self
            .collection_for_tenant(id, tenant_id)
            .await?
            .ok_or(proximadb_search_types::client_argument::CollectionNotFound::new(id))?;
        let resp = self
            .update_resolved_collection(id, target, Some(config), start_time)
            .await?;
        resp.collection.ok_or_else(|| {
            anyhow::anyhow!(
                "update_collection returned no collection: error_code={:?}",
                resp.error_code
            )
        })
    }

    async fn delete_collection(&self, id: &str, tenant_id: Option<&str>) -> anyhow::Result<bool> {
        // Scoped to the request tenant (no tenant ⇒ deny).
        let ctx = self.request_tenant_context(tenant_id)?;
        let resp = self
            .delete_collection_with_tenant_context(id, ctx.as_ref())
            .await?;
        delete_outcome(id, &resp)
    }

    async fn list_collections(
        &self,
        tenant_id: Option<&str>,
    ) -> anyhow::Result<Vec<crate::proto::proximadb_v1::Collection>> {
        // Scoped to the request tenant (no tenant ⇒ an empty listing).
        let ctx = self.request_tenant_context(tenant_id)?;
        self.list_collections_with_tenant_context(ctx.as_ref())
            .await
    }

    async fn resolve_collection_id(&self, identifier: &str) -> anyhow::Result<Option<String>> {
        CollectionService::resolve_collection_id(self, identifier).await
    }

    /// TD-COLLNAME-1 PR-2: an id resolves whoever owns it; a name resolves in
    /// the default tenant only (see [`Self::collection_internal`]).
    async fn get_collection_internal(
        &self,
        identifier: &str,
    ) -> anyhow::Result<Option<crate::proto::proximadb_v1::Collection>> {
        self.collection_internal(identifier).await
    }

    async fn list_collections_internal(
        &self,
    ) -> anyhow::Result<Vec<crate::proto::proximadb_v1::Collection>> {
        self.list_collections().await
    }

    async fn set_collection_schema_columns(
        &self,
        id: &str,
        columns: &[proximadb_runtime::CollectionSchemaColumn],
        tenant_id: Option<&str>,
    ) -> anyhow::Result<()> {
        // ADR-047 / TD-TBL-1: persist the canonical ProximaType columns as a
        // catalog-asset sidecar. Resolve the SAME asset `upsert_collection_catalog_asset`
        // writes (config → table identifier → tenant-scoped) so the sidecar lands
        // on the exact table the narrow config lives on. Best-effort no-op when
        // there is no catalog or no such collection (preserves the trait default).
        let Some(catalog_manager) = &self.catalog_manager else {
            return Ok(());
        };
        let Some(collection) = self.get_collection(id, tenant_id).await? else {
            return Ok(());
        };
        if collection.config.is_none() {
            return Ok(());
        }
        let catalog = catalog_manager.default_catalog().await?;
        let identifier = Self::collection_asset_identifier(&collection)?;
        // TD-CATREPLACE-1 (review m4): fail closed. The canonical columns are
        // the schema authority; silently dropping them while reporting success
        // (which the old best-effort no-op did once the caller reordered to
        // canonical-first) leaves the collection wearing a schema it does not
        // have. A collection without its catalog asset is already inconsistent.
        if !catalog.table_exists(&identifier).await? {
            anyhow::bail!(
                "collection '{}' has no catalog asset to hold its schema columns",
                id
            );
        }
        let mut schema = catalog.get_table(&identifier).await?;
        // ADR-048 P1: the canonical schema IS the typed catalog columns (200+
        // band), not a properties-bag sidecar. Preserve every reserved column
        // (id < 200 — system/embedding/v1 filterable) and replace only the
        // canonical band. Remove the legacy `collection.canonical_schema`
        // property so the typed columns are the sole authority (mixed-read-safe:
        // `get_collection_schema_columns` reads typed columns first, then the
        // transitional property for catalogs not yet migrated).
        let base = crate::storage::metadata::collection_mapping::CANONICAL_COLUMN_ID_BASE;
        schema.columns.retain(|c| c.id < base);
        schema
            .properties
            .remove(crate::storage::metadata::collection_mapping::CANONICAL_SCHEMA_PROPERTY);
        // TD-GRPCCREATE-1: a column that repeats a reserved column's name folds
        // into it when compatible (recorded on the reserved column, so the typed
        // columns stay the one authority) and is rejected otherwise. Runs even
        // for an empty list, to clear earlier fold markers.
        crate::storage::metadata::collection_mapping::merge_canonical_band(
            &mut schema,
            crate::storage::metadata::collection_mapping::collection_schema_columns_to_catalog_columns(
                columns,
            ),
        )?;
        // TD-GRPCCREATE-1: validate before touching the table (replace_table
        // does). TD-CATREPLACE-1: replace in place — no drop window.
        proximadb_catalog::schema::normalize_identity(&mut schema);
        proximadb_catalog::schema::validate_schema(&schema)?;
        catalog.replace_table(&identifier, schema).await?;
        Ok(())
    }

    async fn get_collection_schema_columns(
        &self,
        id: &str,
        tenant_id: Option<&str>,
    ) -> anyhow::Result<Option<Vec<proximadb_runtime::CollectionSchemaColumn>>> {
        let Some(catalog_manager) = &self.catalog_manager else {
            return Ok(None);
        };
        let Some(collection) = self.get_collection(id, tenant_id).await? else {
            return Ok(None);
        };
        if collection.config.is_none() {
            return Ok(None);
        }
        let catalog = catalog_manager.default_catalog().await?;
        let identifier = Self::collection_asset_identifier(&collection)?;
        if !catalog.table_exists(&identifier).await? {
            return Ok(None);
        }
        let schema = catalog.get_table(&identifier).await?;
        // ADR-048 P1: read the canonical schema from the typed 200+ columns.
        let typed = crate::storage::metadata::collection_mapping::catalog_columns_to_collection_schema_columns(&schema.columns);
        if !typed.is_empty() {
            return Ok(Some(typed));
        }
        // Transitional read (mixed-read-safe): a catalog written before ADR-048
        // P1 carries the canonical schema as a `collection.canonical_schema`
        // property. Serve it until the collection is next evolved (which writes
        // typed columns), after which the property is gone.
        Ok(schema
            .properties
            .get(crate::storage::metadata::collection_mapping::CANONICAL_SCHEMA_PROPERTY)
            .and_then(|json| {
                crate::storage::metadata::catalog_config::canonical_schema_columns_from_json(json)
            }))
    }
}
