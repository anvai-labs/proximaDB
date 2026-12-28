//! Collection-resolution collaborator extracted from `VectorOperationsService`
//! (Phase 2.1 god-object decomposition, slice 3).
//!
//! Resolves a user-facing collection identifier to its loaded `Collection`
//! (cached, registering it with the WAL on first load) and to its configured
//! storage engine (cached). `VectorOperationsService` keeps its public surface
//! (`resolve_collection_id`/`resolve_collection_name`/`get_engine_for_collection`/
//! `invalidate_collection_cache`) and its private `get_or_load_collection`
//! (~17 internal callers) and delegates here.

use std::sync::Arc;

use anyhow::Result;
use dashmap::DashMap;
use tracing::{debug, info};

use crate::proto::proximadb_v1::{Collection, StorageEngine};
use crate::storage::persistence::write_ahead_log::WriteAheadLogManager;
use crate::storage::traits::UnifiedStorageFormat;

/// The engine in the collection's storage assignment; SST without one.
pub(crate) fn assigned_engine(collection: &Collection) -> StorageEngine {
    collection
        .storage_assignment
        .as_ref()
        .and_then(|assignment| StorageEngine::try_from(assignment.engine).ok())
        .unwrap_or(StorageEngine::Sst)
}

/// Owns the collection-metadata and per-collection storage-engine caches plus
/// the ports needed to populate them. Holds only `Arc` handles; the caches are
/// shared with `VectorOperationsService` (same underlying maps).
pub(crate) struct CollectionResolver {
    collection_cache: Arc<DashMap<crate::core::stable_id::CollectionObjectId, Arc<Collection>>>,
    engine_cache:
        Arc<DashMap<crate::core::stable_id::CollectionObjectId, Arc<dyn UnifiedStorageFormat>>>,
    collection_port: Arc<dyn proximadb_runtime::CollectionPort>,
    wal_manager: Arc<WriteAheadLogManager>,
}

impl CollectionResolver {
    pub(crate) fn new(
        collection_cache: Arc<DashMap<crate::core::stable_id::CollectionObjectId, Arc<Collection>>>,
        engine_cache: Arc<
            DashMap<crate::core::stable_id::CollectionObjectId, Arc<dyn UnifiedStorageFormat>>,
        >,
        collection_port: Arc<dyn proximadb_runtime::CollectionPort>,
        wal_manager: Arc<WriteAheadLogManager>,
    ) -> Self {
        Self {
            collection_cache,
            engine_cache,
            collection_port,
            wal_manager,
        }
    }

    /// Load a collection by id (cache hit, else fetch via the collection port
    /// and register it with the WAL manager), caching the result.
    pub(crate) async fn get_or_load_collection(&self, identifier: &str) -> Result<Arc<Collection>> {
        if let Ok(object_id) = identifier.parse()
            && let Some(cached) = self.collection_cache.get(&object_id)
        {
            return Ok(cached.clone());
        }

        // Names and aliases terminate here at the catalog lookup boundary.
        let collection = self
            .collection_port
            .get_collection_internal(identifier)
            .await?
            .ok_or_else(|| {
                proximadb_search_types::client_argument::CollectionNotFound::new(identifier)
            })?;
        let object_id: crate::core::stable_id::CollectionObjectId =
            collection.id.parse().map_err(|error| {
                anyhow::anyhow!(
                    "catalog collection '{}' has invalid object identity {:?}: {error}",
                    identifier,
                    collection.id
                )
            })?;

        if let Some(cached) = self.collection_cache.get(&object_id) {
            return Ok(cached.clone());
        }

        Ok(self.cache_collection(object_id, collection).await)
    }

    /// Recheck a pinned object id against the catalog. A dropped id must
    /// neither hit a stale cached assignment nor resolve as a table name.
    pub(crate) async fn get_exact_collection(
        &self,
        expected: &str,
        tenant: Option<&str>,
    ) -> Result<Arc<Collection>> {
        let object_id: crate::core::stable_id::CollectionObjectId = expected.parse()?;
        let collection = self
            .collection_port
            .get_collection_internal(expected)
            .await?
            .filter(|row| {
                row.id == expected
                    && tenant.is_none_or(|tenant| {
                        proximadb_tenant::collection_visible_to(row, Some(tenant))
                    })
            })
            .ok_or_else(|| {
                proximadb_search_types::client_argument::CollectionNotFound::new(expected)
            })?;
        Ok(self.cache_collection(object_id, collection).await)
    }

    async fn cache_collection(
        &self,
        object_id: crate::core::stable_id::CollectionObjectId,
        collection: Collection,
    ) -> Arc<Collection> {
        // Register collection with WAL manager for persistence. WAL still has
        // a string adapter; stringify the native object id only at that seam.
        if let Some(ref storage_assignment) = collection.storage_assignment
            && let Some(ref config) = collection.config
        {
            // Build compression_config from storage_config if available
            let compression_config = config.storage_config.as_ref().and_then(|sc| {
                sc.compression.map(|alg| {
                    crate::proto::proximadb_v1::CompressionConfig {
                        algorithm: alg,
                        level: Some(3), // default level
                        adaptive: false,
                        min_ratio: None,
                        enable_quantization: false,
                        quantization_type: None,
                        normalization_method: None,
                        block_size_kb: 64,
                        dynamic_block_sizing: false,
                    }
                })
            });

            // Convert distance_metric from Option<i32> to DistanceMetric
            let distance_metric = config
                .distance_metric
                .and_then(|m| crate::proto::proximadb_v1::DistanceMetric::try_from(m).ok())
                .unwrap_or(crate::proto::proximadb_v1::DistanceMetric::Cosine);

            let assignment = crate::storage::persistence::write_ahead_log::CollectionAssignment {
                base_location: storage_assignment.base_location.clone(),
                storage_engine: crate::proto::proximadb_v1::StorageEngine::try_from(
                    storage_assignment.engine,
                )
                .unwrap_or(crate::proto::proximadb_v1::StorageEngine::Sst),
                dimension: config.dimension as i32,
                compression_config,
                distance_metric,
            };
            self.wal_manager
                .assign_collection(object_id.to_string(), assignment)
                .await;
            tracing::debug!(
                collection_object_id = object_id,
                "Registered catalog collection with WAL manager"
            );
        }

        let arc_collection = Arc::new(collection);
        self.collection_cache
            .insert(object_id, arc_collection.clone());
        arc_collection
    }

    /// Get or create the correct storage engine for a collection.
    ///
    /// This is CRITICAL for multi-engine support:
    /// - Looks up the collection's configured engine type from its storage_assignment
    /// - Creates the engine if not already cached
    /// - Returns the cached engine for subsequent calls
    ///
    /// Without this, all searches would use SST regardless of collection configuration.
    pub(crate) async fn get_engine_for_collection(
        &self,
        identifier: &str,
    ) -> Result<Arc<dyn UnifiedStorageFormat>> {
        let collection = self.get_or_load_collection(identifier).await?;
        self.engine_for_record(&collection).await
    }

    /// Keep the read on the same assignment even when the cache is evicted
    /// between resolving the collection and opening its storage engine.
    pub(crate) async fn engine_for_record(
        &self,
        collection: &Collection,
    ) -> Result<Arc<dyn UnifiedStorageFormat>> {
        let object_id: crate::core::stable_id::CollectionObjectId =
            collection.id.parse().map_err(|error| {
                anyhow::anyhow!("invalid catalog collection id {:?}: {error}", collection.id)
            })?;
        if let Some(engine) = self.engine_cache.get(&object_id) {
            return Ok(engine.clone());
        }

        // Determine engine type from storage_assignment
        let engine_type = assigned_engine(collection);

        debug!(
            "🔧 Creating storage engine {:?} for collection {}",
            engine_type, object_id
        );

        // Create the appropriate engine
        let engine =
            crate::storage::engines::factory::StorageFormatFactory::create_from_proto_async(
                engine_type,
            )
            .await?;

        // Cache it for future use
        self.engine_cache.insert(object_id, engine.clone());

        info!(
            "✅ Cached storage engine {:?} for collection {}",
            engine_type, object_id
        );

        Ok(engine)
    }

    /// Resolve a user-facing name/alias at the catalog boundary and return the
    /// globally unique native object identity. Resolution is fail-closed:
    /// neither an unknown alias nor a non-numeric v1 DTO id is accepted as an
    /// alternate authority.
    pub(crate) async fn resolve_collection_object_id(
        &self,
        identifier: &str,
    ) -> Result<crate::core::stable_id::CollectionObjectId> {
        let collection = self.get_or_load_collection(identifier).await?;
        collection.id.parse().map_err(|error| {
            anyhow::anyhow!(
                "catalog collection '{}' has invalid object identity {:?}: {error}",
                identifier,
                collection.id
            )
        })
    }

    /// Reverse of [`resolve_collection_id`]: resolve an internal id (or name) to
    /// the user-facing collection **name**. Returns `None` if the collection
    /// can't be loaded or carries no config.
    pub(crate) async fn resolve_collection_name(&self, identifier: &str) -> Option<String> {
        let collection = self.get_or_load_collection(identifier).await.ok()?;
        collection.config.as_ref().map(|cfg| cfg.name.clone())
    }

    /// Drop a collection's cached metadata so the next load re-fetches it.
    pub(crate) fn invalidate_collection_cache(&self, collection_id: &str) {
        match collection_id.parse() {
            Ok(object_id) => {
                self.collection_cache.remove(&object_id);
                self.engine_cache.remove(&object_id);
                tracing::debug!(
                    collection_object_id = object_id,
                    "Invalidated collection metadata and engine caches"
                );
            }
            Err(error) => tracing::warn!(
                collection_id,
                %error,
                "Cannot invalidate collection cache without a numeric catalog object id"
            ),
        }
    }
}
