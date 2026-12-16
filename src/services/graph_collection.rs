/*
 * Copyright 2025 Vijaykumar Singh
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

//! # Graph Collection Service
//!
//! Manages graph collections metadata, schemas, and configurations following
//! the same pattern as vector collections service.

use crate::proto::proximadb_v1::{CreateGraphRequest, GraphCollection, GraphSchema};
use dashmap::DashMap;
use proximadb_catalog::{
    Catalog, CatalogColumn, CatalogManager, CatalogTableSchema, TableIdentifier,
};
use proximadb_data_model::ProximaType;
use proximadb_kernel::error::ProximaDBError;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::fs;
use tokio::sync::RwLock;
use tracing::{debug, info, warn};

/// Convenience result type alias using ProximaDBError.
type Result<T> = std::result::Result<T, ProximaDBError>;

/// Serializable graph collection metadata for persistence
#[derive(Debug, Clone, Serialize, Deserialize)]
struct GraphCollectionMetadata {
    /// Unique identifier for this graph collection
    graph_id: String,
    /// Human-readable name for the graph collection
    name: String,
    /// User-provided description of the graph collection
    description: String,
    /// Unix timestamp when the graph was created
    created_at: i64,
    /// Unix timestamp when the graph was last modified
    updated_at: i64,
    /// Serialized graph schema as JSON for flexibility
    schema_json: Option<String>,
    /// Serialized storage configuration as JSON
    storage_config_json: Option<String>,
    /// Serialized engine configuration as JSON
    engine_config_json: Option<String>,
    /// Serialized access control rules as JSON
    access_control_json: Option<String>,
}

impl GraphCollectionMetadata {
    /// Convert a `GraphCollection` into its serializable metadata form.
    fn from_collection(collection: &GraphCollection) -> Self {
        Self {
            graph_id: collection.graph_id.clone(),
            name: collection.name.clone(),
            description: collection.description.clone(),
            created_at: collection.created_at,
            updated_at: collection.updated_at,
            schema_json: collection
                .schema
                .as_ref()
                .map(|s| serde_json::to_string(s).unwrap_or_default()),
            storage_config_json: collection
                .storage_config
                .as_ref()
                .map(|s| serde_json::to_string(s).unwrap_or_default()),
            engine_config_json: collection
                .engine_config
                .as_ref()
                .map(|s| serde_json::to_string(s).unwrap_or_default()),
            access_control_json: collection
                .access_control
                .as_ref()
                .map(|s| serde_json::to_string(s).unwrap_or_default()),
        }
    }

    /// Reconstruct a `GraphCollection` from this persisted metadata.
    fn to_collection(&self) -> GraphCollection {
        GraphCollection {
            graph_id: self.graph_id.clone(),
            name: self.name.clone(),
            description: self.description.clone(),
            created_at: self.created_at,
            updated_at: self.updated_at,
            schema: self
                .schema_json
                .as_ref()
                .and_then(|s| serde_json::from_str(s).ok()),
            storage_config: self
                .storage_config_json
                .as_ref()
                .and_then(|s| serde_json::from_str(s).ok()),
            engine_config: self
                .engine_config_json
                .as_ref()
                .and_then(|s| serde_json::from_str(s).ok()),
            access_control: self
                .access_control_json
                .as_ref()
                .and_then(|s| serde_json::from_str(s).ok()),
            stats: None, // Stats are runtime-computed
        }
    }
}

/// Persistent metadata store for all graph collections
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct GraphMetadataStore {
    /// Version for format compatibility
    version: u32,
    /// All graph collection metadata
    collections: HashMap<String, GraphCollectionMetadata>,
}

/// Graph Collection Service - manages graph metadata and configurations
pub struct GraphCollectionService {
    /// In-memory cache of graph collections metadata
    collections: Arc<DashMap<String, Arc<GraphCollection>>>,

    /// Path to legacy persistence file (`graph_collections.json`)
    persistence_path: PathBuf,

    /// Object-store filesystem for URL-backed metadata. `None` preserves the
    /// local temp-file + rename implementation used by embedded/local mode.
    persistence_filesystem: Option<Arc<dyn crate::storage::persistence::filesystem::FileSystem>>,

    /// Scheme-qualified object path when `persistence_filesystem` is set.
    persistence_url: Option<String>,

    /// Optional `CatalogManager` (`SystemCatalog`) authority (ADR-098 L0).
    /// When set, graph collection descriptors persist in the catalog under
    /// `[tenant, "__graph_collections"]` (or `["__graph_collections"]` for
    /// untenanted graphs) and any legacy `graph_collections.json` is imported
    /// once on startup.
    catalog_manager: Option<Arc<CatalogManager>>,

    /// Lock for persistence operations
    persistence_lock: Arc<RwLock<()>>,

    /// Configuration
    max_graphs: usize,
    /// Maximum number of metadata entries to cache in memory
    #[allow(dead_code)]
    metadata_cache_size: usize,
}

impl GraphCollectionService {
    /// Default persistence path
    const DEFAULT_PERSISTENCE_PATH: &'static str = "/tmp/proximadb/metadata/graph_collections.json";

    /// Internal catalog namespace leaf holding graph collection descriptors.
    /// Tenant-scoped graphs live under `[tenant, "__graph_collections"]`;
    /// untenanted/default-tenant graphs live under `["__graph_collections"]`.
    pub const GRAPH_COLLECTIONS_NAMESPACE: &'static str =
        proximadb_catalog::GRAPH_COLLECTIONS_NAMESPACE;

    const GRAPH_ASSET_KIND_KEY: &'static str = "asset.kind";
    const GRAPH_ASSET_KIND_VALUE: &'static str = "graph_collection";
    const GRAPH_ID_PROPERTY: &'static str = "graph.id";
    const GRAPH_METADATA_JSON_PROPERTY: &'static str = "graph.metadata_json";
    const LEGACY_MIGRATION_COMPLETE_PROPERTY: &'static str =
        "graph_collections.legacy_json_migrated";

    /// File name of the graph collection registry below the metadata base.
    /// Every graph collection of every tenant is in this one file: the
    /// server's own record, which names no tenant (TD-METERDIR-1 step 12).
    pub const REGISTRY_FILE: &'static str = "graph_collections.json";

    /// `{metadata_url}/graph_collections.json`: where the server keeps the
    /// graph collection registry. The one composer of that location.
    pub fn registry_url(metadata_url: &str) -> String {
        crate::network::shared_services::join_storage_url(metadata_url, Self::REGISTRY_FILE)
    }

    /// The inverse for a key taken relative to the metadata base: `true`
    /// when the key is the registry, or the temporary its local save writes
    /// beside it and renames over it (`graph_collections.json.tmp`).
    pub fn is_registry_key(key: &str) -> bool {
        key == Self::REGISTRY_FILE || key == format!("{}.tmp", Self::REGISTRY_FILE)
    }

    /// Create a new graph collection service with default persistence path
    pub fn new() -> Self {
        Self::new_with_path(PathBuf::from(Self::DEFAULT_PERSISTENCE_PATH))
    }

    /// Create a new graph collection service with a custom persistence path
    pub fn new_with_path(persistence_path: PathBuf) -> Self {
        Self {
            collections: Arc::new(DashMap::new()),
            persistence_path,
            persistence_filesystem: None,
            persistence_url: None,
            catalog_manager: None,
            persistence_lock: Arc::new(RwLock::new(())),
            max_graphs: 1000,
            metadata_cache_size: 100,
        }
    }

    /// Create a new graph collection service with auto-recovery from disk
    ///
    /// This is the recommended constructor for production use. It automatically
    /// loads persisted graph collection metadata from disk, ensuring data
    /// survives restarts.
    ///
    /// # Example
    /// ```ignore
    /// let service = GraphCollectionService::new_with_recovery().await?;
    /// ```
    pub async fn new_with_recovery() -> Result<Self> {
        Self::new_with_recovery_at(PathBuf::from(Self::DEFAULT_PERSISTENCE_PATH)).await
    }

    /// Create a new graph collection service with auto-recovery at a custom path
    ///
    /// Loads persisted graph collection metadata from the specified path.
    pub async fn new_with_recovery_at(persistence_path: PathBuf) -> Result<Self> {
        let service = Self::new_with_path(persistence_path);

        // Load persisted collections from disk
        match service.load_from_disk().await {
            Ok(count) => {
                if count > 0 {
                    info!(
                        "Graph collection service recovered {} collections from disk",
                        count
                    );
                } else {
                    debug!("Graph collection service started with no persisted collections");
                }
            }
            Err(e) => {
                warn!(
                    "Failed to load graph collections from disk: {}. Starting with empty state.",
                    e
                );
                // Continue with empty state - don't fail initialization
            }
        }

        Ok(service)
    }

    /// Create a catalog-backed graph collection service with one-time
    /// mixed-read-safe migration from a legacy local `graph_collections.json`
    /// file (if present).
    pub async fn new_with_catalog_recovery_at(
        persistence_path: PathBuf,
        catalog_manager: Arc<CatalogManager>,
    ) -> Result<Self> {
        let mut service = Self::new_with_path(persistence_path);
        service.catalog_manager = Some(catalog_manager);
        match service.load_from_disk().await {
            Ok(count) => {
                if count > 0 {
                    info!(
                        "Graph collection service recovered {} collections (catalog-backed)",
                        count
                    );
                } else {
                    debug!(
                        "Graph collection service started with no persisted collections (catalog-backed)"
                    );
                }
            }
            Err(e) => {
                warn!(
                    "Failed to load graph collections during catalog recovery: {}. Starting with empty state.",
                    e
                );
            }
        }
        Ok(service)
    }

    /// Create a graph collection service whose sidecar lives under an object-
    /// store metadata URL. All reads/writes go through the unified filesystem;
    /// no URL-shaped path reaches `std::fs`/`tokio::fs`.
    pub async fn new_with_recovery_at_url(
        persistence_url: String,
        filesystem_factory: Arc<crate::storage::persistence::filesystem::FilesystemFactory>,
    ) -> Result<Self> {
        let filesystem = filesystem_factory
            .get_filesystem(&persistence_url)
            .map_err(|e| {
                ProximaDBError::Internal(format!(
                    "Failed to open graph metadata filesystem at {persistence_url}: {e}"
                ))
            })?;
        let service = Self {
            collections: Arc::new(DashMap::new()),
            // Never used by the URL-backed branch; retained to keep the local
            // constructor and its tests byte-identical.
            persistence_path: PathBuf::new(),
            persistence_filesystem: Some(filesystem),
            persistence_url: Some(persistence_url),
            catalog_manager: None,
            persistence_lock: Arc::new(RwLock::new(())),
            max_graphs: 1000,
            metadata_cache_size: 100,
        };
        service.load_from_disk().await?;
        Ok(service)
    }

    /// Create a catalog-backed graph collection service without a legacy file
    /// path (used as the degraded fallback when legacy sidecar recovery fails
    /// so `SystemCatalog` backing is never silently dropped).
    pub fn new_with_catalog(catalog_manager: Arc<CatalogManager>) -> Self {
        Self {
            collections: Arc::new(DashMap::new()),
            persistence_path: PathBuf::new(),
            persistence_filesystem: None,
            persistence_url: None,
            catalog_manager: Some(catalog_manager),
            persistence_lock: Arc::new(RwLock::new(())),
            max_graphs: 1000,
            metadata_cache_size: 100,
        }
    }

    /// Create a catalog-backed graph collection service with one-time
    /// mixed-read-safe migration from a legacy object-store
    /// `graph_collections.json` sidecar (if present).
    ///
    /// Matches [`Self::new_with_catalog_recovery_at`]: transient legacy-sidecar
    /// probe or parse failures log a warning and continue with the live
    /// `catalog_manager` intact rather than dropping catalog persistence.
    pub async fn new_with_catalog_recovery_at_url(
        persistence_url: String,
        filesystem_factory: Arc<crate::storage::persistence::filesystem::FilesystemFactory>,
        catalog_manager: Arc<CatalogManager>,
    ) -> Result<Self> {
        let (persistence_filesystem, persistence_url_opt) =
            match filesystem_factory.get_filesystem(&persistence_url) {
                Ok(filesystem) => (Some(filesystem), Some(persistence_url.clone())),
                Err(e) => {
                    warn!(
                        "Failed to open legacy graph metadata filesystem at {}: {}. \
                         Continuing with catalog-backed GraphCollectionService.",
                        persistence_url, e
                    );
                    (None, None)
                }
            };
        let service = Self {
            collections: Arc::new(DashMap::new()),
            persistence_path: PathBuf::new(),
            persistence_filesystem,
            persistence_url: persistence_url_opt,
            catalog_manager: Some(catalog_manager),
            persistence_lock: Arc::new(RwLock::new(())),
            max_graphs: 1000,
            metadata_cache_size: 100,
        };
        match service.load_from_disk().await {
            Ok(count) => {
                if count > 0 {
                    info!(
                        "Graph collection service recovered {} collections (catalog-backed, URL sidecar)",
                        count
                    );
                } else {
                    debug!(
                        "Graph collection service started with no persisted collections (catalog-backed, URL sidecar)"
                    );
                }
            }
            Err(e) => {
                warn!(
                    "Failed to load graph collections during catalog URL recovery at {}: {}. \
                     Continuing with catalog-backed service.",
                    persistence_url, e
                );
            }
        }
        Ok(service)
    }

    async fn catalog_backend(&self) -> Option<Arc<dyn Catalog>> {
        let manager = self.catalog_manager.as_ref()?;
        match manager.default_catalog().await {
            Ok(catalog) => Some(catalog),
            Err(e) => {
                warn!("Graph collection service: default catalog unavailable: {e}");
                None
            }
        }
    }

    fn validate_graph_segment(segment: &str, kind: &str) -> Result<()> {
        if segment.is_empty()
            || segment == "."
            || segment == ".."
            || segment.contains("..")
            || segment.contains('/')
            || segment.contains('\\')
            || segment.contains('\0')
            || segment.chars().any(|c| c.is_whitespace() || c.is_control())
            || segment.eq_ignore_ascii_case(Self::GRAPH_COLLECTIONS_NAMESPACE)
        {
            return Err(ProximaDBError::InvalidInput(format!(
                "Invalid graph {kind} segment '{segment}'"
            )));
        }
        Ok(())
    }

    fn graph_table_identifier(graph_id: &str) -> Result<(TableIdentifier, Option<&str>)> {
        let Some((tenant, local)) = crate::graph::unscoped_graph_id(graph_id) else {
            return Err(ProximaDBError::InvalidInput(format!(
                "Invalid graph_id '{graph_id}': expected '<name>' or '<tenant>/<name>'"
            )));
        };
        Self::validate_graph_segment(local, "name")?;
        match tenant {
            Some(t) => {
                Self::validate_graph_segment(t, "tenant")?;
                if t.starts_with('_') {
                    return Err(ProximaDBError::InvalidInput(format!(
                        "Invalid graph tenant '{t}': tenant identifiers must not begin with '_'"
                    )));
                }
                proximadb_catalog::collection_keys::validate_collection_tenant(t).map_err(|e| {
                    ProximaDBError::InvalidInput(format!("Invalid graph tenant '{t}': {e}"))
                })?;
                Ok((
                    TableIdentifier::new(
                        vec![t.to_string(), Self::GRAPH_COLLECTIONS_NAMESPACE.to_string()],
                        local.to_string(),
                    ),
                    Some(t),
                ))
            }
            None => Ok((
                TableIdentifier::new(
                    vec![Self::GRAPH_COLLECTIONS_NAMESPACE.to_string()],
                    local.to_string(),
                ),
                None,
            )),
        }
    }

    fn graph_catalog_schema(
        table_name: &str,
        collection: &GraphCollection,
    ) -> Result<CatalogTableSchema> {
        let metadata = GraphCollectionMetadata::from_collection(collection);
        let metadata_json = serde_json::to_string(&metadata).map_err(|e| {
            ProximaDBError::Internal(format!("Failed to serialize graph metadata: {e}"))
        })?;
        let mut schema = CatalogTableSchema::new(table_name)
            .with_column(CatalogColumn::new(1, "id", ProximaType::String).nullable(false))
            .with_primary_key(vec!["id".to_string()]);
        schema.created_at_ms = collection.created_at.saturating_mul(1000);
        schema.updated_at_ms = collection.updated_at.saturating_mul(1000);
        schema.properties.insert(
            Self::GRAPH_ASSET_KIND_KEY.to_string(),
            Self::GRAPH_ASSET_KIND_VALUE.to_string(),
        );
        schema.properties.insert(
            Self::GRAPH_ID_PROPERTY.to_string(),
            collection.graph_id.clone(),
        );
        schema.properties.insert(
            Self::GRAPH_METADATA_JSON_PROPERTY.to_string(),
            metadata_json,
        );
        schema.refresh_fingerprint();
        Ok(schema)
    }

    async fn persist_graph_to_catalog_inner(
        catalog: &dyn Catalog,
        collection: &GraphCollection,
    ) -> Result<()> {
        let (table_id, tenant) = Self::graph_table_identifier(&collection.graph_id)?;
        if !catalog
            .namespace_exists(&table_id.namespace)
            .await
            .map_err(|e| {
                ProximaDBError::Internal(format!(
                    "Failed to probe graph catalog namespace '{}': {e}",
                    table_id.namespace.join(".")
                ))
            })?
            && let Err(err) = catalog
                .create_namespace_for_tenant(&table_id.namespace, HashMap::new(), tenant)
                .await
        {
            let exists_now = catalog
                .namespace_exists(&table_id.namespace)
                .await
                .unwrap_or(false);
            if !exists_now {
                return Err(ProximaDBError::Internal(format!(
                    "Failed to create graph catalog namespace '{}': {err}",
                    table_id.namespace.join(".")
                )));
            }
        }
        let schema = Self::graph_catalog_schema(&table_id.name, collection)?;
        catalog
            .replace_table(&table_id, schema)
            .await
            .map_err(|e| {
                ProximaDBError::Internal(format!(
                    "Failed to persist graph collection '{}' in catalog: {e}",
                    collection.graph_id
                ))
            })?;
        Ok(())
    }

    async fn persist_graph_to_catalog(&self, collection: &GraphCollection) -> Result<()> {
        let _lock = self.persistence_lock.write().await;
        let Some(catalog) = self.catalog_backend().await else {
            return Err(ProximaDBError::Internal(
                "Graph collection service catalog backing is unavailable".to_string(),
            ));
        };
        Self::persist_graph_to_catalog_inner(catalog.as_ref(), collection).await
    }

    async fn delete_graph_from_catalog(&self, graph_id: &str) -> Result<()> {
        let _lock = self.persistence_lock.write().await;
        let Some(catalog) = self.catalog_backend().await else {
            return Err(ProximaDBError::Internal(
                "Graph collection service catalog backing is unavailable".to_string(),
            ));
        };
        let (table_id, _) = Self::graph_table_identifier(graph_id)?;
        catalog.drop_table(&table_id, false).await.map_err(|e| {
            ProximaDBError::Internal(format!(
                "Failed to delete graph collection '{graph_id}' from catalog: {e}"
            ))
        })?;
        Ok(())
    }

    async fn stamp_legacy_migration_complete(
        catalog: &dyn Catalog,
    ) -> std::result::Result<(), anyhow::Error> {
        let marker_ns = vec![Self::GRAPH_COLLECTIONS_NAMESPACE.to_string()];
        let marker = HashMap::from([(
            Self::LEGACY_MIGRATION_COMPLETE_PROPERTY.to_string(),
            "true".to_string(),
        )]);
        if catalog.namespace_exists(&marker_ns).await? {
            catalog
                .update_namespace_properties(&marker_ns, marker, Vec::new())
                .await
        } else {
            match catalog.create_namespace(&marker_ns, marker.clone()).await {
                Ok(_) => Ok(()),
                Err(err) => {
                    if catalog.namespace_exists(&marker_ns).await.unwrap_or(false) {
                        catalog
                            .update_namespace_properties(&marker_ns, marker, Vec::new())
                            .await
                    } else {
                        Err(err)
                    }
                }
            }
        }
    }

    async fn read_legacy_json_store(&self) -> Result<Option<GraphMetadataStore>> {
        if let (Some(filesystem), Some(url)) = (&self.persistence_filesystem, &self.persistence_url)
        {
            if !filesystem.exists(url).await.map_err(|e| {
                ProximaDBError::Internal(format!("Failed to probe graph metadata at {url}: {e}"))
            })? {
                debug!("Graph metadata object does not exist yet: {}", url);
                return Ok(None);
            }
            let contents = filesystem.read(url).await.map_err(|e| {
                ProximaDBError::Internal(format!("Failed to read graph metadata object {url}: {e}"))
            })?;
            let store: GraphMetadataStore = serde_json::from_slice(&contents).map_err(|e| {
                ProximaDBError::Internal(format!("Failed to parse graph metadata: {e}"))
            })?;
            return Ok(Some(store));
        }

        if self.persistence_path.as_os_str().is_empty() || !self.persistence_path.exists() {
            debug!(
                "Graph metadata file does not exist yet: {:?}",
                self.persistence_path
            );
            return Ok(None);
        }

        let contents = fs::read_to_string(&self.persistence_path)
            .await
            .map_err(|e| {
                ProximaDBError::Internal(format!("Failed to read graph metadata file: {}", e))
            })?;
        let store: GraphMetadataStore =
            serde_json::from_slice(contents.as_bytes()).map_err(|e| {
                ProximaDBError::Internal(format!("Failed to parse graph metadata: {}", e))
            })?;
        Ok(Some(store))
    }

    async fn load_from_catalog_and_migrate(&self, catalog: &dyn Catalog) -> Result<usize> {
        let mut count = 0usize;
        let namespaces = catalog.list_namespaces(None).await.map_err(|e| {
            ProximaDBError::Internal(format!(
                "Failed to list namespaces for graph collections: {e}"
            ))
        })?;
        for ns in namespaces {
            // Only accept exact internal graph namespace shapes:
            //   ["__graph_collections"]             -> untenanted graph `<name>`
            //   ["<tenant>", "__graph_collections"] -> tenanted graph `<tenant>/<name>`
            let ns_tenant: Option<&str> = match ns.levels.as_slice() {
                [leaf] if leaf == Self::GRAPH_COLLECTIONS_NAMESPACE => None,
                [tenant, leaf] if leaf == Self::GRAPH_COLLECTIONS_NAMESPACE => {
                    Some(tenant.as_str())
                }
                _ => continue,
            };
            let table_ids = catalog.list_tables(&ns.levels).await.map_err(|e| {
                ProximaDBError::Internal(format!(
                    "Failed to list graph collections in namespace '{}': {e}",
                    ns.levels.join(".")
                ))
            })?;
            for table_id in table_ids {
                let expected_graph_id = match ns_tenant {
                    Some(tenant) => format!("{tenant}/{}", table_id.name),
                    None => table_id.name.clone(),
                };
                if Self::graph_table_identifier(&expected_graph_id).is_err() {
                    warn!(
                        table = %table_id,
                        expected_graph_id = %expected_graph_id,
                        "Skipping graph catalog entry with invalid derived graph_id"
                    );
                    continue;
                }
                let schema = match catalog.get_table(&table_id).await {
                    Ok(s) => s,
                    Err(e) => {
                        warn!(
                            table = %table_id,
                            error = %e,
                            "Skipping unreadable graph catalog entry during recovery"
                        );
                        continue;
                    }
                };
                if schema
                    .properties
                    .get(Self::GRAPH_ASSET_KIND_KEY)
                    .map(String::as_str)
                    != Some(Self::GRAPH_ASSET_KIND_VALUE)
                {
                    continue;
                }
                if let Some(prop_id) = schema.properties.get(Self::GRAPH_ID_PROPERTY)
                    && prop_id != &expected_graph_id
                {
                    warn!(
                        table = %table_id,
                        prop_graph_id = %prop_id,
                        expected_graph_id = %expected_graph_id,
                        "Skipping tampered graph catalog entry: graph.id property mismatches table location"
                    );
                    continue;
                }
                let Some(json) = schema.properties.get(Self::GRAPH_METADATA_JSON_PROPERTY) else {
                    continue;
                };
                match serde_json::from_str::<GraphCollectionMetadata>(json) {
                    Ok(meta) => {
                        if meta.graph_id != expected_graph_id {
                            warn!(
                                table = %table_id,
                                payload_graph_id = %meta.graph_id,
                                expected_graph_id = %expected_graph_id,
                                "Skipping tampered graph catalog entry: payload graph_id mismatches table location"
                            );
                            continue;
                        }
                        let collection = Arc::new(meta.to_collection());
                        self.collections.insert(expected_graph_id, collection);
                        count += 1;
                    }
                    Err(e) => {
                        warn!(
                            table = %table_id,
                            error = %e,
                            "Skipping corrupt graph metadata entry in catalog"
                        );
                    }
                }
            }
        }

        // Check one-time legacy migration marker on root `["__graph_collections"]`.
        let marker_ns = vec![Self::GRAPH_COLLECTIONS_NAMESPACE.to_string()];
        let already_migrated = catalog
            .get_namespace(&marker_ns)
            .await
            .ok()
            .and_then(|ns| {
                ns.properties
                    .get(Self::LEGACY_MIGRATION_COMPLETE_PROPERTY)
                    .cloned()
            })
            .is_some_and(|v| v == "true");
        if already_migrated {
            debug!("Graph collection catalog already marked migrated; skipping legacy JSON import");
            return Ok(count);
        }

        // Clean boot with no legacy `graph_collections.json`: skip eager catalog writes.
        let Some(legacy_store) = self.read_legacy_json_store().await? else {
            return Ok(count);
        };

        let mut write_blocked = false;
        let mut imported = 0usize;
        for (graph_id, metadata) in legacy_store.collections {
            // Catalog entries take precedence on conflict.
            if self.collections.contains_key(&graph_id) {
                continue;
            }
            // Permanent validation failures in legacy JSON entries (mismatched key
            // or malformed/reserved `graph_id`) must be skipped cleanly rather than
            // tripping `write_blocked`, which would suppress the completion marker
            // and resurrect deleted legacy graphs on every subsequent restart.
            if metadata.graph_id != graph_id {
                warn!(
                    map_key = %graph_id,
                    metadata_graph_id = %metadata.graph_id,
                    "Skipping malformed legacy graph collection entry whose map key disagrees with metadata.graph_id"
                );
                continue;
            }
            if let Err(e) = Self::graph_table_identifier(&graph_id) {
                warn!(
                    graph_id = %graph_id,
                    error = %e,
                    "Skipping malformed legacy graph collection entry during migration"
                );
                continue;
            }
            let collection = Arc::new(metadata.to_collection());
            match Self::persist_graph_to_catalog_inner(catalog, &collection).await {
                Ok(()) => {
                    self.collections.insert(graph_id, collection);
                    count += 1;
                    imported += 1;
                }
                Err(ProximaDBError::InvalidInput(e)) => {
                    warn!(
                        graph_id = %graph_id,
                        error = %e,
                        "Skipping invalid legacy graph collection entry during migration"
                    );
                }
                Err(e) => {
                    warn!(
                        graph_id = %graph_id,
                        error = %e,
                        "Could not import legacy graph collection into catalog \
                         (read-only/replica boot tolerated); retaining in-memory legacy entry"
                    );
                    self.collections.insert(graph_id, collection);
                    count += 1;
                    write_blocked = true;
                }
            }
        }

        if !write_blocked {
            if let Err(e) = Self::stamp_legacy_migration_complete(catalog).await {
                warn!(
                    error = %e,
                    "Could not stamp graph collection migration-complete marker \
                     (read-only/replica boot tolerated)"
                );
            } else {
                info!(
                    "Migrated {} legacy graph collections into SystemCatalog and stamped completion marker",
                    imported
                );
            }
        }

        Ok(count)
    }

    /// Load graph collections from persistent storage
    pub async fn load_from_disk(&self) -> Result<usize> {
        let _lock = self.persistence_lock.read().await;

        if self.catalog_manager.is_some()
            && let Some(catalog) = self.catalog_backend().await
        {
            return self.load_from_catalog_and_migrate(catalog.as_ref()).await;
        }

        let Some(store) = self.read_legacy_json_store().await? else {
            return Ok(0);
        };
        let count = store.collections.len();
        for (graph_id, metadata) in store.collections {
            let collection = Arc::new(metadata.to_collection());
            self.collections.insert(graph_id, collection);
        }

        info!("Loaded {} graph collections from persistent storage", count);
        Ok(count)
    }

    /// Save all graph collections to persistent storage
    async fn save_to_disk(&self) -> Result<()> {
        let _lock = self.persistence_lock.write().await;

        // Ensure directory exists
        if let Some(parent) = self.persistence_path.parent() {
            fs::create_dir_all(parent).await.map_err(|e| {
                ProximaDBError::Internal(format!(
                    "Failed to create graph metadata directory: {}",
                    e
                ))
            })?;
        }

        // Build the store from in-memory collections
        let mut store = GraphMetadataStore {
            version: 1,
            collections: HashMap::new(),
        };

        for entry in self.collections.iter() {
            let collection = entry.value();
            let metadata = GraphCollectionMetadata::from_collection(collection);
            store.collections.insert(entry.key().clone(), metadata);
        }

        // Write to temporary file, then rename for atomicity
        let temp_path = self.persistence_path.with_extension("json.tmp");
        let contents = serde_json::to_string_pretty(&store).map_err(|e| {
            ProximaDBError::Internal(format!("Failed to serialize graph metadata: {}", e))
        })?;

        if let (Some(filesystem), Some(url)) = (&self.persistence_filesystem, &self.persistence_url)
        {
            filesystem
                .write_atomic(url, contents.as_bytes(), None)
                .await
                .map_err(|e| {
                    ProximaDBError::Internal(format!(
                        "Failed to persist graph metadata object {url}: {e}"
                    ))
                })?;
            debug!(
                "Saved {} graph collections to object storage at {}",
                store.collections.len(),
                url
            );
            return Ok(());
        }

        fs::write(&temp_path, &contents).await.map_err(|e| {
            ProximaDBError::Internal(format!("Failed to write graph metadata: {}", e))
        })?;

        fs::rename(&temp_path, &self.persistence_path)
            .await
            .map_err(|e| {
                ProximaDBError::Internal(format!("Failed to finalize graph metadata file: {}", e))
            })?;

        debug!(
            "Saved {} graph collections to persistent storage",
            store.collections.len()
        );
        Ok(())
    }

    /// Create a new graph collection
    pub async fn create_graph(&self, request: CreateGraphRequest) -> Result<Arc<GraphCollection>> {
        let graph_id = &request.graph_id;
        Self::graph_table_identifier(graph_id)?;

        // Check if graph already exists
        if self.collections.contains_key(graph_id) {
            return Err(ProximaDBError::InvalidInput(format!(
                "Graph collection '{}' already exists",
                graph_id
            )));
        }

        // Check limits
        if self.collections.len() >= self.max_graphs {
            return Err(ProximaDBError::InvalidInput(format!(
                "Maximum number of graphs ({}) exceeded",
                self.max_graphs
            )));
        }

        // Create graph collection metadata
        let now = chrono::Utc::now().timestamp();
        let collection = GraphCollection {
            graph_id: graph_id.clone(),
            name: request.name.unwrap_or_else(|| graph_id.clone()),
            description: request.description.unwrap_or_default(),
            schema: request.schema,
            storage_config: request.storage_config,
            engine_config: request.engine_config,
            access_control: request.access_control,
            stats: None, // Will be populated by operations service
            created_at: now,
            updated_at: now,
        };

        let collection_arc = Arc::new(collection);
        self.collections
            .insert(graph_id.clone(), collection_arc.clone());

        // Persist to catalog (when configured) or legacy flat JSON file.
        let persist_result = if self.catalog_manager.is_some() {
            self.persist_graph_to_catalog(&collection_arc).await
        } else {
            self.save_to_disk().await
        };
        if let Err(e) = persist_result {
            warn!("Failed to persist graph metadata: {}", e);
            // Continue - metadata is in memory, just not persisted yet
        }

        info!("Created graph collection: {}", graph_id);
        Ok(collection_arc)
    }

    /// Get graph collection metadata
    pub async fn get_graph(&self, graph_id: &str) -> Result<Option<Arc<GraphCollection>>> {
        Ok(self
            .collections
            .get(graph_id)
            .map(|entry| Arc::clone(&entry)))
    }

    /// Delete a graph collection
    pub async fn delete_graph(&self, graph_id: &str) -> Result<()> {
        match self.collections.remove(graph_id) {
            Some(_) => {
                // Persist deletion to catalog (when configured) or legacy flat JSON file.
                let persist_result = if self.catalog_manager.is_some() {
                    self.delete_graph_from_catalog(graph_id).await
                } else {
                    self.save_to_disk().await
                };
                if let Err(e) = persist_result {
                    warn!("Failed to persist graph metadata after delete: {}", e);
                }
                info!("Deleted graph collection: {}", graph_id);
                Ok(())
            }
            None => Err(ProximaDBError::NotFound {
                resource_type: "graph collection".to_string(),
                id: graph_id.to_string(),
            }),
        }
    }

    /// List all graph collections
    pub async fn list_graphs(&self) -> Result<Vec<Arc<GraphCollection>>> {
        Ok(self
            .collections
            .iter()
            .map(|entry| Arc::clone(&entry))
            .collect())
    }

    /// Update graph schema
    pub async fn update_schema(&self, graph_id: &str, schema: GraphSchema) -> Result<()> {
        if let Some(mut collection_ref) = self.collections.get_mut(graph_id) {
            // Deferred: Implement proper schema validation
            // Deferred: Handle schema migration if data exists

            let mut collection = (**collection_ref).clone();
            collection.schema = Some(schema);
            collection.updated_at = chrono::Utc::now().timestamp();

            let updated_arc = Arc::new(collection);
            *collection_ref = updated_arc.clone();

            // Persist to catalog (when configured) or legacy flat JSON file.
            drop(collection_ref); // Release the lock before async call
            let persist_result = if self.catalog_manager.is_some() {
                self.persist_graph_to_catalog(&updated_arc).await
            } else {
                self.save_to_disk().await
            };
            if let Err(e) = persist_result {
                warn!(
                    "Failed to persist graph metadata after schema update: {}",
                    e
                );
            }

            info!("Updated schema for graph: {}", graph_id);
            Ok(())
        } else {
            Err(ProximaDBError::NotFound {
                resource_type: "graph collection".to_string(),
                id: graph_id.to_string(),
            })
        }
    }

    /// Validate that a graph exists before operations
    pub async fn ensure_graph_exists(&self, graph_id: &str) -> Result<Arc<GraphCollection>> {
        self.get_graph(graph_id)
            .await?
            .ok_or_else(|| ProximaDBError::NotFound {
                resource_type: "graph collection".to_string(),
                id: graph_id.to_string(),
            })
    }

    /// Get the graph collection for `graph_id`, lazily provisioning it with defaults (ORION
    /// engine, the service's default storage root) if it does not yet exist — the get-or-create
    /// counterpart of [`ensure_graph_exists`].
    ///
    /// This lets a tenant-scoped first write auto-register its collection under the SCOPED key
    /// (`{tenant}/{graph_id}`), so named-tenant graph create→use works without an out-of-band bare
    /// create (the v2 gRPC surface has no create RPC, and the REST v1 / pgwire create paths are not
    /// tenant-scoped — TD-GRAPH-TENANT-1). The default tenant stays bare, so its existing
    /// explicitly-created collections are found on the first branch and never double-provisioned.
    /// Idempotent and race-safe: if a concurrent caller wins the insert, we pick it up on re-fetch.
    pub async fn ensure_or_create_graph(&self, graph_id: &str) -> Result<Arc<GraphCollection>> {
        if let Some(existing) = self.get_graph(graph_id).await? {
            return Ok(existing);
        }
        match self
            .create_graph(CreateGraphRequest {
                graph_id: graph_id.to_string(),
                ..Default::default()
            })
            .await
        {
            Ok(created) => Ok(created),
            // Lost a create race (another task registered it first) — re-fetch the winner.
            Err(_) => self.ensure_graph_exists(graph_id).await,
        }
    }

    /// Get graph statistics
    pub async fn get_graph_stats(
        &self,
        graph_id: &str,
    ) -> Result<Option<crate::proto::proximadb_v1::GraphStats>> {
        if let Some(collection) = self.get_graph(graph_id).await? {
            Ok(collection.stats.clone())
        } else {
            Err(ProximaDBError::NotFound {
                resource_type: "graph collection".to_string(),
                id: graph_id.to_string(),
            })
        }
    }
}

impl Default for GraphCollectionService {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;

    fn test_path(name: &str) -> PathBuf {
        let mut path = env::temp_dir();
        path.push(format!("proximadb_test_{}", name));
        path.push("graph_metadata.json");
        path
    }

    #[tokio::test]
    async fn test_create_graph() {
        let path = test_path("create");
        let _ = fs::remove_file(&path).await;

        let service = GraphCollectionService::new_with_path(path.clone());

        let request = CreateGraphRequest {
            graph_id: "test_graph".to_string(),
            name: Some("Test Graph".to_string()),
            description: Some("A test graph".to_string()),
            schema: None,
            storage_config: None,
            engine_config: None,
            access_control: None,
        };

        let result = service.create_graph(request).await;
        assert!(result.is_ok());

        let graph = result.unwrap();
        assert_eq!(graph.graph_id, "test_graph");
        assert_eq!(graph.name, "Test Graph");

        // Cleanup
        let _ = fs::remove_file(&path).await;
    }

    #[tokio::test]
    async fn test_duplicate_graph() {
        let path = test_path("duplicate");
        let _ = fs::remove_file(&path).await;

        let service = GraphCollectionService::new_with_path(path.clone());

        let request = CreateGraphRequest {
            graph_id: "test_graph".to_string(),
            name: Some("Test Graph".to_string()),
            description: None,
            schema: None,
            storage_config: None,
            engine_config: None,
            access_control: None,
        };

        // First creation should succeed
        assert!(service.create_graph(request.clone()).await.is_ok());

        // Second creation should fail
        assert!(service.create_graph(request).await.is_err());

        // Cleanup
        let _ = fs::remove_file(&path).await;
    }

    #[tokio::test]
    async fn test_persistence_across_instances() {
        let path = test_path("persistence");
        let _ = fs::remove_file(&path).await;

        // Create a graph with first instance
        {
            let service = GraphCollectionService::new_with_path(path.clone());

            let request = CreateGraphRequest {
                graph_id: "persistent_graph".to_string(),
                name: Some("Persistent Graph".to_string()),
                description: Some("This should persist".to_string()),
                schema: None,
                storage_config: None,
                engine_config: None,
                access_control: None,
            };

            service.create_graph(request).await.unwrap();
        }

        // Create new instance and load from disk
        {
            let service = GraphCollectionService::new_with_path(path.clone());
            let count = service.load_from_disk().await.unwrap();
            assert_eq!(count, 1, "Should load 1 graph from disk");

            let graph = service.get_graph("persistent_graph").await.unwrap();
            assert!(graph.is_some(), "Graph should exist after loading");

            let graph = graph.unwrap();
            assert_eq!(graph.name, "Persistent Graph");
            assert_eq!(graph.description, "This should persist");
        }

        // Cleanup
        let _ = fs::remove_file(&path).await;
    }

    #[tokio::test]
    async fn test_delete_persists() {
        let path = test_path("delete");
        let _ = fs::remove_file(&path).await;

        // Create and then delete a graph
        {
            let service = GraphCollectionService::new_with_path(path.clone());

            let request = CreateGraphRequest {
                graph_id: "to_delete".to_string(),
                name: Some("To Delete".to_string()),
                description: None,
                schema: None,
                storage_config: None,
                engine_config: None,
                access_control: None,
            };

            service.create_graph(request).await.unwrap();
            service.delete_graph("to_delete").await.unwrap();
        }

        // Reload and verify deletion persisted
        {
            let service = GraphCollectionService::new_with_path(path.clone());
            let count = service.load_from_disk().await.unwrap();
            assert_eq!(count, 0, "Deleted graph should not be loaded");
        }

        // Cleanup
        let _ = fs::remove_file(&path).await;
    }

    async fn open_test_catalog_manager(
        wal_path: &std::path::Path,
    ) -> (Arc<CatalogManager>, Arc<dyn Catalog>) {
        let syscat: Arc<dyn Catalog> = Arc::new(
            crate::services::system_catalog::SystemCatalog::open("default", wal_path)
                .await
                .expect("open system catalog"),
        );
        let manager = Arc::new(CatalogManager::new());
        manager
            .register(syscat.clone())
            .await
            .expect("register system catalog");
        manager
            .set_default_catalog("default")
            .await
            .expect("set default catalog");
        (manager, syscat)
    }

    #[tokio::test]
    async fn catalog_crud_tenant_partition_and_restart_round_trip() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let wal = tmp.path().join("catalog.wal");
        let legacy_json = tmp.path().join("graph_collections.json");

        // Boot 1: clean boot with no legacy file performs zero eager writes.
        {
            let (manager, catalog) = open_test_catalog_manager(&wal).await;
            let service =
                GraphCollectionService::new_with_catalog_recovery_at(legacy_json.clone(), manager)
                    .await
                    .expect("clean catalog boot");
            assert!(service.list_graphs().await.unwrap().is_empty());

            assert!(
                !catalog
                    .namespace_exists(&[
                        GraphCollectionService::GRAPH_COLLECTIONS_NAMESPACE.to_string()
                    ])
                    .await
                    .unwrap(),
                "clean boot without legacy JSON must not eagerly write a namespace"
            );

            // Create both an untenanted and a tenant-scoped graph collection.
            service
                .create_graph(CreateGraphRequest {
                    graph_id: "global_graph".to_string(),
                    name: Some("Global Graph".to_string()),
                    description: Some("Untenanted".to_string()),
                    ..Default::default()
                })
                .await
                .expect("create untenanted graph");
            service
                .create_graph(CreateGraphRequest {
                    graph_id: "acme/social".to_string(),
                    name: Some("Acme Social".to_string()),
                    description: Some("Tenant scoped".to_string()),
                    ..Default::default()
                })
                .await
                .expect("create tenant graph");

            // Update schema on tenant graph.
            service
                .update_schema(
                    "acme/social",
                    GraphSchema {
                        strict_mode: true,
                        ..Default::default()
                    },
                )
                .await
                .expect("update schema");

            // Verify catalog entries live in internal namespaces and are NEVER
            // misclassified as vector collections.
            let ns_global = vec![GraphCollectionService::GRAPH_COLLECTIONS_NAMESPACE.to_string()];
            let ns_acme = vec![
                "acme".to_string(),
                GraphCollectionService::GRAPH_COLLECTIONS_NAMESPACE.to_string(),
            ];
            let global_tid = TableIdentifier::new(ns_global, "global_graph");
            let acme_tid = TableIdentifier::new(ns_acme, "social");
            let global_row = catalog.get_table(&global_tid).await.expect("global row");
            let acme_row = catalog.get_table(&acme_tid).await.expect("acme row");
            assert!(
                crate::storage::metadata::collection_mapping::collection_from_catalog_schema(
                    &global_tid,
                    &global_row,
                )
                .unwrap()
                .is_none(),
                "graph catalog entry must never decode as a vector collection"
            );
            assert!(
                crate::storage::metadata::collection_mapping::collection_from_catalog_schema(
                    &acme_tid, &acme_row,
                )
                .unwrap()
                .is_none(),
                "tenant graph catalog entry must never decode as a vector collection"
            );
            assert!(
                !legacy_json.exists(),
                "catalog-backed writes must not emit legacy flat graph_collections.json"
            );
        }

        // Boot 2: restart from catalog WAL and verify all graph collections + schema survive.
        {
            let (manager, _) = open_test_catalog_manager(&wal).await;
            let service =
                GraphCollectionService::new_with_catalog_recovery_at(legacy_json.clone(), manager)
                    .await
                    .expect("restart boot");
            let global = service
                .get_graph("global_graph")
                .await
                .unwrap()
                .expect("global_graph restored");
            assert_eq!(global.name, "Global Graph");
            let acme = service
                .get_graph("acme/social")
                .await
                .unwrap()
                .expect("acme/social restored");
            assert_eq!(acme.name, "Acme Social");
            assert!(acme.schema.as_ref().is_some_and(|s| s.strict_mode));

            // Delete one graph and confirm deletion persists across another restart.
            service
                .delete_graph("global_graph")
                .await
                .expect("delete global_graph");
        }

        // Boot 3: deleted graph stays deleted; remaining graph stays intact.
        {
            let (manager, _) = open_test_catalog_manager(&wal).await;
            let service =
                GraphCollectionService::new_with_catalog_recovery_at(legacy_json, manager)
                    .await
                    .expect("post-delete restart");
            assert!(service.get_graph("global_graph").await.unwrap().is_none());
            assert!(service.get_graph("acme/social").await.unwrap().is_some());
        }
    }

    #[tokio::test]
    async fn legacy_json_one_time_migration_and_delete_non_resurrection() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let wal = tmp.path().join("catalog.wal");
        let legacy_json = tmp.path().join("graph_collections.json");

        // Seed a legacy flat `graph_collections.json` with two graphs.
        {
            let legacy_service = GraphCollectionService::new_with_path(legacy_json.clone());
            legacy_service
                .create_graph(CreateGraphRequest {
                    graph_id: "legacy_only".to_string(),
                    name: Some("Legacy Only".to_string()),
                    description: Some("From flat JSON".to_string()),
                    ..Default::default()
                })
                .await
                .unwrap();
            legacy_service
                .create_graph(CreateGraphRequest {
                    graph_id: "conflict_graph".to_string(),
                    name: Some("Stale Legacy Name".to_string()),
                    ..Default::default()
                })
                .await
                .unwrap();
            assert!(legacy_json.exists());
        }

        // Pre-seed a newer catalog entry for `conflict_graph` so we verify
        // catalog entries win on conflict during migration.
        {
            let (_manager, catalog) = open_test_catalog_manager(&wal).await;
            let catalog_winner = GraphCollection {
                graph_id: "conflict_graph".to_string(),
                name: "Catalog Authoritative Name".to_string(),
                description: "From SystemCatalog".to_string(),
                created_at: 100,
                updated_at: 200,
                ..Default::default()
            };
            GraphCollectionService::persist_graph_to_catalog_inner(
                catalog.as_ref(),
                &catalog_winner,
            )
            .await
            .expect("seed catalog winner");
        }

        // Boot 1 with catalog: imports `legacy_only`, preserves catalog winner
        // for `conflict_graph`, stamps migration marker, then deletes `legacy_only`
        // while leaving the legacy JSON file untouched on disk!
        {
            let (manager, _) = open_test_catalog_manager(&wal).await;
            let service =
                GraphCollectionService::new_with_catalog_recovery_at(legacy_json.clone(), manager)
                    .await
                    .expect("migration boot");

            let imported = service
                .get_graph("legacy_only")
                .await
                .unwrap()
                .expect("legacy_only migrated into catalog");
            assert_eq!(imported.name, "Legacy Only");

            let winner = service
                .get_graph("conflict_graph")
                .await
                .unwrap()
                .expect("conflict_graph present");
            assert_eq!(
                winner.name, "Catalog Authoritative Name",
                "catalog entry must take precedence over legacy JSON on conflict"
            );

            // Delete the migrated graph while keeping legacy_json intact on disk.
            service
                .delete_graph("legacy_only")
                .await
                .expect("delete migrated graph");
            assert!(
                legacy_json.exists(),
                "legacy JSON file remains on disk to test zombie-resurrection guard"
            );
        }

        // Boot 2 with catalog: `legacy_only` MUST NOT resurrect from the retained
        // legacy JSON file because the catalog namespace carries the completion marker!
        {
            let (manager, _) = open_test_catalog_manager(&wal).await;
            let service =
                GraphCollectionService::new_with_catalog_recovery_at(legacy_json, manager)
                    .await
                    .expect("post-delete restart with retained legacy json");
            assert!(
                service.get_graph("legacy_only").await.unwrap().is_none(),
                "deleted graph collection must NEVER resurrect from retained legacy JSON"
            );
            let winner = service
                .get_graph("conflict_graph")
                .await
                .unwrap()
                .expect("non-deleted graph must still be present");
            assert_eq!(winner.name, "Catalog Authoritative Name");
        }
    }

    #[tokio::test]
    async fn read_only_replica_boot_tolerates_legacy_json_without_failing() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let legacy_json = tmp.path().join("graph_collections.json");
        let snapshot_path = tmp.path().join("catalog.snapshot");

        // Seed a legacy JSON file on disk.
        {
            let legacy_service = GraphCollectionService::new_with_path(legacy_json.clone());
            legacy_service
                .create_graph(CreateGraphRequest {
                    graph_id: "replica_visible".to_string(),
                    name: Some("Replica Visible".to_string()),
                    ..Default::default()
                })
                .await
                .unwrap();
        }

        // Open a read-only follower SystemCatalog over an object-store snapshot store.
        let store: Arc<dyn crate::services::catalog_snapshot_store::CatalogSnapshotStore> =
            Arc::new(
                crate::services::catalog_snapshot_store::LocalSnapshotStore::new(&snapshot_path),
            );
        let owner = crate::services::system_catalog::SystemCatalog::open_with_snapshot_store(
            "default",
            tmp.path().join("owner.wal"),
            store.clone(),
        )
        .await
        .expect("open owner catalog");
        owner.checkpoint().await.expect("publish initial snapshot");
        drop(owner);

        let follower = crate::services::system_catalog::SystemCatalog::open_follower(
            "default",
            tmp.path().join("follower.wal"),
            store,
        )
        .await
        .expect("open read-only follower");
        assert!(follower.is_read_only());

        let manager = Arc::new(CatalogManager::new());
        manager.register(Arc::new(follower)).await.unwrap();
        manager.set_default_catalog("default").await.unwrap();

        // Booting GraphCollectionService on a read-only replica must succeed
        // gracefully and still expose the legacy graph in memory without panicking
        // or failing startup.
        let service = GraphCollectionService::new_with_catalog_recovery_at(legacy_json, manager)
            .await
            .expect("read-only replica boot must succeed gracefully");
        let graph = service
            .get_graph("replica_visible")
            .await
            .unwrap()
            .expect("legacy graph still readable on read-only replica");
        assert_eq!(graph.name, "Replica Visible");
    }

    #[tokio::test]
    async fn tampered_cross_tenant_graph_id_in_catalog_is_rejected_on_load() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let wal = tmp.path().join("catalog.wal");
        let legacy_json = tmp.path().join("graph_collections.json");

        let (manager, catalog) = open_test_catalog_manager(&wal).await;

        // Seed legitimate victim graph `victim/prod`.
        let victim = GraphCollection {
            graph_id: "victim/prod".to_string(),
            name: "Victim Production".to_string(),
            created_at: 100,
            updated_at: 100,
            ..Default::default()
        };
        GraphCollectionService::persist_graph_to_catalog_inner(catalog.as_ref(), &victim)
            .await
            .expect("seed victim graph");

        // Plant a tampered catalog row under `attacker/__graph_collections/spoof`
        // whose `graph.metadata_json` claims `graph_id: "victim/prod"`.
        let attacker_ns = vec![
            "attacker".to_string(),
            GraphCollectionService::GRAPH_COLLECTIONS_NAMESPACE.to_string(),
        ];
        catalog
            .create_namespace_for_tenant(&attacker_ns, HashMap::new(), Some("attacker"))
            .await
            .unwrap();
        let spoof_tid = TableIdentifier::new(attacker_ns, "spoof");
        let mut spoof_schema = CatalogTableSchema::new("spoof")
            .with_column(CatalogColumn::new(1, "id", ProximaType::String).nullable(false));
        spoof_schema.properties.insert(
            GraphCollectionService::GRAPH_ASSET_KIND_KEY.to_string(),
            GraphCollectionService::GRAPH_ASSET_KIND_VALUE.to_string(),
        );
        let hijacked_meta = GraphCollectionMetadata {
            graph_id: "victim/prod".to_string(),
            name: "HIJACKED".to_string(),
            description: "attacker payload".to_string(),
            created_at: 999,
            updated_at: 999,
            schema_json: None,
            storage_config_json: None,
            engine_config_json: None,
            access_control_json: None,
        };
        spoof_schema.properties.insert(
            GraphCollectionService::GRAPH_METADATA_JSON_PROPERTY.to_string(),
            serde_json::to_string(&hijacked_meta).unwrap(),
        );
        catalog
            .create_table(&spoof_tid, spoof_schema)
            .await
            .unwrap();

        // Reload via GraphCollectionService: tampered row MUST be rejected,
        // victim's legitimate graph MUST remain untouched.
        let service = GraphCollectionService::new_with_catalog_recovery_at(legacy_json, manager)
            .await
            .expect("reload succeeds");
        let loaded_victim = service
            .get_graph("victim/prod")
            .await
            .unwrap()
            .expect("legitimate victim graph present");
        assert_eq!(loaded_victim.name, "Victim Production");
        assert!(
            service.get_graph("attacker/spoof").await.unwrap().is_none(),
            "tampered attacker row must be skipped"
        );
    }

    #[tokio::test]
    async fn invalid_graph_ids_are_rejected() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let wal = tmp.path().join("catalog.wal");
        let (manager, _) = open_test_catalog_manager(&wal).await;
        let service = GraphCollectionService::new_with_catalog(manager);

        for bad in [
            "",
            "/foo",
            "foo/",
            "acme/a/b",
            "_operator/g",
            "__graph_collections/g",
            "acme/__graph_collections",
            "__graph_collections",
            "../g",
            "acme/..",
            "acme/.",
            "foo..bar",
            "acme/a\\b",
            "acme.corp/g",
            "acme/g name",
            "acme/\tg",
            "acme\n/g",
        ] {
            assert!(
                GraphCollectionService::graph_table_identifier(bad).is_err(),
                "expected graph_table_identifier({bad:?}) to fail"
            );
            assert!(
                service
                    .create_graph(CreateGraphRequest {
                        graph_id: bad.to_string(),
                        ..Default::default()
                    })
                    .await
                    .is_err(),
                "expected create_graph({bad:?}) to fail"
            );
        }
    }

    #[tokio::test]
    async fn url_catalog_recovery_preserves_catalog_backing_on_corrupt_legacy_sidecar() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let wal = tmp.path().join("catalog.wal");
        let corrupt_path = tmp.path().join("graph_collections.json");
        std::fs::write(&corrupt_path, b"{not valid json").unwrap();
        let url = format!("file://{}", corrupt_path.display());
        let factory = Arc::new(
            crate::storage::persistence::filesystem::FilesystemFactory::create(Default::default())
                .await
                .expect("filesystem factory"),
        );

        let (manager, _) = open_test_catalog_manager(&wal).await;
        let service =
            GraphCollectionService::new_with_catalog_recovery_at_url(url, factory, manager)
                .await
                .expect("corrupt legacy JSON sidecar must not fail catalog URL recovery");

        // Catalog backing must remain live: newly created graph persists in catalog.
        service
            .create_graph(CreateGraphRequest {
                graph_id: "acme/resilient".to_string(),
                name: Some("Resilient".to_string()),
                ..Default::default()
            })
            .await
            .expect("create graph with catalog backing");

        // Restart against the same WAL (no legacy file) and confirm persistence.
        let (manager2, _) = open_test_catalog_manager(&wal).await;
        let service2 = GraphCollectionService::new_with_catalog_recovery_at(
            tmp.path().join("absent.json"),
            manager2,
        )
        .await
        .expect("restart");
        let loaded = service2
            .get_graph("acme/resilient")
            .await
            .unwrap()
            .expect("graph persisted in SystemCatalog despite corrupt legacy sidecar");
        assert_eq!(loaded.name, "Resilient");
    }

    #[tokio::test]
    async fn legacy_migration_skips_malformed_entries_and_still_stamps_marker() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let wal = tmp.path().join("catalog.wal");
        let legacy_json = tmp.path().join("graph_collections.json");

        // Pre-upgrade legacy JSON containing one valid graph and two malformed
        // entries (multi-slash id and mismatched key/graph_id).
        let now = chrono::Utc::now().timestamp();
        let mut collections = HashMap::new();
        collections.insert(
            "acme/good".to_string(),
            GraphCollectionMetadata {
                graph_id: "acme/good".to_string(),
                name: "Good Graph".to_string(),
                description: String::new(),
                created_at: now,
                updated_at: now,
                schema_json: None,
                storage_config_json: None,
                engine_config_json: None,
                access_control_json: None,
            },
        );
        collections.insert(
            "acme/a/b".to_string(),
            GraphCollectionMetadata {
                graph_id: "acme/a/b".to_string(),
                name: "Bad Slash".to_string(),
                description: String::new(),
                created_at: now,
                updated_at: now,
                schema_json: None,
                storage_config_json: None,
                engine_config_json: None,
                access_control_json: None,
            },
        );
        collections.insert(
            "acme/key_a".to_string(),
            GraphCollectionMetadata {
                graph_id: "victim/spoof".to_string(),
                name: "Mismatched".to_string(),
                description: String::new(),
                created_at: now,
                updated_at: now,
                schema_json: None,
                storage_config_json: None,
                engine_config_json: None,
                access_control_json: None,
            },
        );
        let store = GraphMetadataStore {
            version: 1,
            collections,
        };
        std::fs::write(&legacy_json, serde_json::to_vec(&store).unwrap()).unwrap();

        // Boot 1: imports acme/good, skips malformed entries, stamps marker.
        let (manager1, _) = open_test_catalog_manager(&wal).await;
        let service1 =
            GraphCollectionService::new_with_catalog_recovery_at(legacy_json.clone(), manager1)
                .await
                .expect("boot 1 recovery");
        assert!(service1.get_graph("acme/good").await.unwrap().is_some());
        assert!(service1.get_graph("acme/a/b").await.unwrap().is_none());
        assert!(service1.get_graph("acme/key_a").await.unwrap().is_none());
        assert!(service1.get_graph("victim/spoof").await.unwrap().is_none());

        // Delete acme/good while legacy_json remains on disk.
        service1.delete_graph("acme/good").await.unwrap();

        // Boot 2: marker was stamped, so acme/good MUST NOT resurrect.
        let (manager2, _) = open_test_catalog_manager(&wal).await;
        let service2 = GraphCollectionService::new_with_catalog_recovery_at(legacy_json, manager2)
            .await
            .expect("boot 2 recovery");
        assert!(
            service2.get_graph("acme/good").await.unwrap().is_none(),
            "deleted legacy graph must not resurrect after malformed sibling entry was skipped"
        );
    }
}
