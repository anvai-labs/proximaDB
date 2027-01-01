//! `SnapshotPin` + `SnapshotPublishCoordinator`.

use std::sync::Arc;

use anyhow::{Context, Result};
use proximadb_catalog::{
    Catalog, CatalogProjection, CatalogProjectionKind, CatalogTableSchema,
    ProjectionFreshnessState, TableIdentifier,
};

use crate::catalog::CatalogManager;

/// Canonical name of the per-collection projection that tracks the active
/// discovery-republished snapshot. One per collection.
pub const DISCOVERY_ACTIVE_PROJECTION: &str = "discovery_active";

/// A read-only, immutable view of a collection's canonical WAL position,
/// captured before offline refinement so discovery operates against a stable
/// snapshot while serving continues on live data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotPin {
    /// Canonical collection id for the WAL, refinement and publication.
    pub collection_id: String,
    /// Lowest global LSN included in the pinned range.
    pub from_lsn: u64,
    /// Highest global LSN included in the pinned range.
    pub to_lsn: u64,
    /// Latest manifest checkpoint id at pin time (0 if none / manifest absent).
    pub checkpoint_id: u64,
}

impl SnapshotPin {
    /// Lineage `source_range` string recorded on the republished projection.
    pub fn source_range(&self) -> String {
        format!("wal:{}..{}", self.from_lsn, self.to_lsn)
    }

    /// Lineage `last_included_position` string recorded on the republished projection.
    pub fn position(&self) -> String {
        format!("checkpoint:{}", self.checkpoint_id)
    }
}

/// Pins canonical snapshots and atomically republishes refined snapshots by
/// driving the collection's discovery projection through the catalog freshness
/// state machine. Reused by F1 (discovery) and F5 (external collection).
pub struct SnapshotPublishCoordinator {
    catalog_manager: Arc<CatalogManager>,
    /// The log state of the engine whose snapshots are pinned (TD-EMB-5): where its
    /// manifest is read from.
    wal_context: std::sync::Arc<crate::storage::persistence::write_ahead_log::WalContext>,
}

impl SnapshotPublishCoordinator {
    pub fn new(
        catalog_manager: Arc<CatalogManager>,
        wal_context: std::sync::Arc<crate::storage::persistence::write_ahead_log::WalContext>,
    ) -> Self {
        Self {
            catalog_manager,
            wal_context,
        }
    }

    /// The manifest of this engine once its open made it.
    fn manifest(
        &self,
    ) -> Option<Arc<crate::storage::persistence::write_ahead_log::manifest::GlobalManifestService>>
    {
        self.wal_context.manifest_service()
    }

    /// Read-only pin of the collection's current canonical WAL position.
    ///
    /// Resilient: if the open of this engine made no manifest (e.g. a minimal
    /// embedded harness) the pin degrades to a zero range rather than failing,
    /// so the publish path stays testable without a live manifest.
    pub async fn pin(&self, collection_id: &str) -> Result<SnapshotPin> {
        let (from_lsn, to_lsn, checkpoint_id) = match self.manifest() {
            Some(svc) => {
                let entries = svc.get_collection_entries(collection_id).await;
                let from_lsn = entries.iter().map(|e| e.global_lsn).min().unwrap_or(0);
                let max_entry = entries.iter().map(|e| e.global_lsn).max().unwrap_or(0);
                let current = svc.lsn_allocator().current().await;
                let to_lsn = max_entry.max(current);
                let checkpoint_id = svc
                    .get_latest_checkpoint()
                    .await
                    .map(|c| c.checkpoint_id)
                    .unwrap_or(0);
                (from_lsn, to_lsn, checkpoint_id)
            }
            None => (0, 0, 0),
        };

        Ok(SnapshotPin {
            collection_id: collection_id.to_string(),
            from_lsn,
            to_lsn,
            checkpoint_id,
        })
    }

    /// Per-collection write high-water-mark: the highest global LSN among *this
    /// collection's* manifest entries — write progress for THIS collection
    /// alone, deliberately **not** maxed with the global LSN allocator (which is
    /// what [`pin`](Self::pin)'s `to_lsn` does for snapshot completeness).
    ///
    /// Used as a stable *cutoff position* captured at recluster time: the drift
    /// watcher records this on the completed job, then later counts the
    /// collection's writes *past* it via [`collection_writes_since`]. A quiet
    /// collection no longer drifts on other collections' writes because its HWM
    /// only advances when *it* flushes a new entry.
    ///
    /// `collection_id` must be the canonical internal id the WAL keys entries
    /// under (resolve the user-facing name first via
    /// `VectorOperationsService::resolve_collection_id`). Degrades to 0 without a
    /// live manifest, so it stays testable in minimal harnesses.
    ///
    /// [`collection_writes_since`]: Self::collection_writes_since
    pub async fn collection_write_lsn(&self, collection_id: &str) -> u64 {
        match self.manifest() {
            Some(svc) => svc
                .get_collection_entries(collection_id)
                .await
                .iter()
                .map(|e| e.global_lsn)
                .max()
                .unwrap_or(0),
            None => 0,
        }
    }

    /// Per-collection write *volume* since a cutoff: the number of *records*
    /// written to *this* collection across its WAL manifest entries with
    /// `global_lsn` strictly greater than `baseline_lsn` (summing each batch's
    /// `vector_count`).
    ///
    /// This is the drift watcher's magnitude signal, deliberately a **record
    /// count for this collection** rather than a global-LSN delta. The LSN
    /// allocator is global, so a delta of `global_lsn` values is inflated by
    /// *other* collections' writes between this collection's flushes — a
    /// low-traffic tenant in a busy system would over-recluster. A per-collection
    /// record count is immune to that and intuitively calibratable ("recluster
    /// after N new records").
    ///
    /// `collection_id` must be the canonical internal id (see
    /// [`collection_write_lsn`]). Degrades to 0 without a live manifest.
    /// `vector_count` is populated on the live flush path (the disk manager
    /// records each batch's `vector_records.len()`); older manifest entries
    /// written before that wiring carry 0 and simply contribute nothing — a
    /// conservative undercount that resolves as the baseline advances.
    ///
    /// [`collection_write_lsn`]: Self::collection_write_lsn
    pub async fn collection_writes_since(&self, collection_id: &str, baseline_lsn: u64) -> u64 {
        match self.manifest() {
            Some(svc) => svc
                .get_collection_entries(collection_id)
                .await
                .iter()
                .filter(|e| e.global_lsn > baseline_lsn)
                .map(|e| e.vector_count)
                .sum(),
            None => 0,
        }
    }

    /// Begin a republish: mark the discovery projection `Updating`. Serving
    /// keeps reading the prior (Fresh) state until `commit_publish`.
    pub async fn begin_publish(&self, pin: &SnapshotPin) -> Result<()> {
        self.upsert_projection(&pin.collection_id, |p| {
            p.freshness_state = ProjectionFreshnessState::Updating;
        })
        .await
    }

    /// Atomically commit the republish: mark the discovery projection `Fresh`
    /// and record snapshot lineage. This is the atomic serving switch.
    pub async fn commit_publish(&self, pin: &SnapshotPin) -> Result<()> {
        let source_range = pin.source_range();
        let position = pin.position();
        self.upsert_projection(&pin.collection_id, move |p| {
            p.freshness_state = ProjectionFreshnessState::Fresh;
            p.source_range = Some(source_range);
            p.last_included_position = Some(position);
        })
        .await
    }

    /// Abort an in-flight republish: mark the discovery projection
    /// `RebuildRequired` so planners avoid routing through a half-built result.
    pub async fn abort_publish(&self, pin: &SnapshotPin) -> Result<()> {
        self.upsert_projection(&pin.collection_id, |p| {
            p.freshness_state = ProjectionFreshnessState::RebuildRequired;
        })
        .await
    }

    /// Resolve an object id to its current catalog row. A missing id must
    /// never fall back to a table with that decimal name. Older callers may
    /// still supply a name, which must identify a single collection globally.
    async fn projection_table(
        &self,
        target: &str,
    ) -> Result<Option<(Arc<dyn Catalog>, TableIdentifier, CatalogTableSchema)>> {
        let id = match target.parse::<u64>() {
            Ok(id) => Some(id),
            Err(_) => crate::services::collection::manager::read_collection_asset(
                &self.catalog_manager,
                target,
            )
            .await?
            .map(|collection| collection.id.parse::<u64>())
            .transpose()?,
        };
        let (catalog, key) = if let Some(id) = id {
            let catalog = self.catalog_manager.default_catalog().await?;
            let Some(key) = catalog.get_table_by_collection_id(id).await? else {
                return Ok(None);
            };
            (catalog, key)
        } else {
            // Standalone snapshots may also pin plain catalog tables.
            self.catalog_manager.resolve_table(target).await?
        };
        if !catalog.table_exists(&key).await? {
            return Ok(None);
        }
        let schema = catalog.get_table(&key).await?;
        // A concurrent drop/recreate may have reused the key. A plain table
        // lookup must likewise never select a collection.
        if schema.properties.get("collection.id") != id.map(|id| id.to_string()).as_ref() {
            return Ok(None);
        }
        Ok(Some((catalog, key, schema)))
    }

    /// Read the current discovery projection (for EXPLAIN / route-health).
    pub async fn active_projection(
        &self,
        collection_id: &str,
    ) -> Result<Option<CatalogProjection>> {
        let Some((_, _, schema)) = self.projection_table(collection_id).await? else {
            return Ok(None);
        };
        Ok(schema
            .projections
            .into_iter()
            .find(|p| p.name == DISCOVERY_ACTIVE_PROJECTION))
    }

    /// Route-health must only expose projection metadata for the exact
    /// catalog row resolved by the request, even if a name was reused.
    pub async fn active_projection_for_tenant(
        &self,
        name: &str,
        tenant: &str,
        collection_id: &str,
    ) -> Result<Option<CatalogProjection>> {
        let catalog = self.catalog_manager.default_catalog().await?;
        let key = proximadb_catalog::collection_keys::collection_key(name, tenant);
        if !catalog.table_exists(&key).await? {
            return Ok(None);
        }
        let schema = catalog.get_table(&key).await?;
        if schema.properties.get("collection.id").map(String::as_str) != Some(collection_id) {
            return Ok(None);
        }
        Ok(schema
            .projections
            .into_iter()
            .find(|p| p.name == DISCOVERY_ACTIVE_PROJECTION))
    }

    /// Publish only the discovery projection, conditional on the same table
    /// and backing collection still owning this catalog key.
    async fn upsert_projection<F>(&self, collection_id: &str, mutate: F) -> Result<()>
    where
        F: FnOnce(&mut CatalogProjection),
    {
        let (catalog, identifier, schema) = self
            .projection_table(collection_id)
            .await?
            .with_context(|| {
                format!("collection '{collection_id}' is not registered in the catalog; cannot publish discovery snapshot")
            })?;
        let mut projection = schema
            .projections
            .into_iter()
            .find(|p| p.name == DISCOVERY_ACTIVE_PROJECTION)
            .unwrap_or_else(|| {
                CatalogProjection::rebuildable(
                    DISCOVERY_ACTIVE_PROJECTION,
                    CatalogProjectionKind::VectorAnn,
                    collection_id,
                )
            });
        mutate(&mut projection);
        catalog
            .publish_projection(
                &identifier,
                schema
                    .object_id
                    .context("discovery target lacks a stable object id")?,
                schema.properties.get("collection.id").map(String::as_str),
                projection,
            )
            .await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proximadb_catalog::{CatalogColumn, CatalogTableSchema, TableIdentifier};
    use proximadb_data_model::ProximaType;

    async fn coordinator_with_table(collection: &str) -> SnapshotPublishCoordinator {
        let tmp = std::env::temp_dir().join(format!(
            "proximadb_snapshot_test_{}_{}",
            collection,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let manager = Arc::new(CatalogManager::new());
        manager
            .create_native_catalog("default", &format!("file://{}", tmp.display()))
            .await
            .unwrap();
        manager.set_default_catalog("default").await.unwrap();

        let catalog = manager.default_catalog().await.unwrap();
        let namespace = vec!["default".to_string(), "default".to_string()];
        let identifier = TableIdentifier::new(namespace, collection.to_string());
        catalog
            .create_namespace(&identifier.namespace, std::collections::HashMap::new())
            .await
            .unwrap();
        catalog
            .create_table(
                &identifier,
                CatalogTableSchema::new(collection.to_string()).with_column(CatalogColumn::new(
                    0,
                    "oid",
                    ProximaType::String,
                )),
            )
            .await
            .unwrap();

        SnapshotPublishCoordinator::new(
            manager,
            std::sync::Arc::new(crate::storage::persistence::write_ahead_log::WalContext::new()),
        )
    }

    #[tokio::test]
    async fn pin_degrades_without_manifest() {
        let coord = coordinator_with_table("c_pin").await;
        let pin = coord.pin("c_pin").await.unwrap();
        assert_eq!(pin.collection_id, "c_pin");
        // The collection was just created with no writes, so it contributes no
        // WAL entries → from_lsn pins at 0.
        assert_eq!(pin.from_lsn, 0);
        // `to_lsn`/`checkpoint_id` come from the WAL manifest of the coordinator's
        // engine, and this coordinator's open made none (TD-EMB-5), so both are 0.
        assert!(pin.to_lsn >= pin.from_lsn, "range must be well-formed");
        assert!(pin.source_range().starts_with("wal:0.."));
    }

    #[tokio::test]
    async fn begin_then_commit_drives_freshness_and_lineage() {
        let coord = coordinator_with_table("c_pub").await;
        let pin = SnapshotPin {
            collection_id: "c_pub".to_string(),
            from_lsn: 3,
            to_lsn: 9,
            checkpoint_id: 2,
        };

        coord.begin_publish(&pin).await.unwrap();
        let proj = coord.active_projection("c_pub").await.unwrap().unwrap();
        assert_eq!(proj.freshness_state, ProjectionFreshnessState::Updating);

        coord.commit_publish(&pin).await.unwrap();
        let proj = coord.active_projection("c_pub").await.unwrap().unwrap();
        assert_eq!(proj.freshness_state, ProjectionFreshnessState::Fresh);
        assert_eq!(proj.source_range.as_deref(), Some("wal:3..9"));
        assert_eq!(proj.last_included_position.as_deref(), Some("checkpoint:2"));
    }

    #[tokio::test]
    async fn abort_marks_rebuild_required() {
        let coord = coordinator_with_table("c_abort").await;
        let pin = coord.pin("c_abort").await.unwrap();
        coord.begin_publish(&pin).await.unwrap();
        coord.abort_publish(&pin).await.unwrap();
        let proj = coord.active_projection("c_abort").await.unwrap().unwrap();
        assert_eq!(
            proj.freshness_state,
            ProjectionFreshnessState::RebuildRequired
        );
    }

    #[tokio::test]
    async fn same_named_collections_publish_by_id_only() -> anyhow::Result<()> {
        use crate::proto::proximadb_v1::{Collection, CollectionConfig};
        use crate::storage::metadata::collection_mapping::catalog_schema_from_collection;
        use proximadb_catalog::collection_keys::collection_key;

        let coord = coordinator_with_table("plain").await;
        let catalog = coord.catalog_manager.default_catalog().await?;
        for (tenant, id) in [("acme", 10001), ("globex", 20001)] {
            let key = collection_key("orders", tenant);
            catalog
                .create_namespace(&key.namespace, Default::default())
                .await?;
            let mut schema = catalog_schema_from_collection(&Collection {
                id: id.to_string(),
                config: Some(CollectionConfig {
                    name: "orders".to_string(),
                    dimension: 4,
                    tags: vec![format!("tenant:{tenant}")],
                    ..Default::default()
                }),
                ..Default::default()
            })?;
            schema.object_id = Some(id);
            catalog.create_table(&key, schema).await?;
        }

        let ambiguous = coord.pin("orders").await?;
        assert!(coord.begin_publish(&ambiguous).await.is_err());
        let pin = coord.pin("10001").await?;
        coord.begin_publish(&pin).await?;
        coord.commit_publish(&pin).await?;
        let projection = coord
            .active_projection_for_tenant("orders", "acme", "10001")
            .await?
            .unwrap();
        assert_eq!(projection.freshness_state, ProjectionFreshnessState::Fresh);
        assert!(coord.active_projection("20001").await?.is_none());
        assert!(
            coord
                .active_projection_for_tenant("default.orders", "acme", "10001")
                .await?
                .is_some()
        );
        assert!(
            coord
                .active_projection_for_tenant("default.orders", "globex", "10001")
                .await?
                .is_none()
        );

        // Reproduce a stale writer between reading the schema and publishing.
        let key = collection_key("orders", "acme");
        let mut replacement = catalog.get_table(&key).await?;
        catalog.drop_table(&key, false).await?;
        assert!(
            catalog
                .publish_projection(&key, 10001, Some("10001"), projection.clone())
                .await
                .is_err()
        );
        assert!(!catalog.table_exists(&key).await?);
        replacement.object_id = Some(30001);
        replacement
            .properties
            .insert("collection.id".into(), "30001".into());
        replacement.projections.clear();
        catalog.create_table(&key, replacement).await?;
        assert!(
            catalog
                .publish_projection(&key, 10001, Some("10001"), projection)
                .await
                .is_err()
        );
        let current = catalog.get_table(&key).await?;
        assert_eq!(current.object_id, Some(30001));
        assert!(current.projections.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn publish_to_uncataloged_collection_errors() {
        let coord = coordinator_with_table("c_real").await;
        let pin = coord.pin("c_missing").await.unwrap();
        assert!(coord.begin_publish(&pin).await.is_err());
    }
}
