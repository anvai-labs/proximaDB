//! Shared cfg(test)-only test support for the root crate.
//!
//! TD-CAT-10 fallout: the OltpCatalog retirement replaced it in tests with an
//! in-memory double that was pasted into three files; the next Catalog trait
//! change re-broke every copy (five repair commits demonstrated the cost).
//! The root-crate copies now live here once. The catalog crate keeps its own
//! copy (a crate cannot import another crate's cfg(test) items).
#![cfg(test)]

use std::collections::HashMap as StdHashMap;
use tokio::sync::RwLock;

// TD-CAT-10: Minimal in-memory test catalog for precision resolver tests.
//
// Replaces OltpCatalog which is gated behind `oltp-catalog` and unusable
// in both configurations. This catalog stores everything in-memory HashMaps.
pub(crate) struct InMemoryTestCatalog {
    name: String,
    namespaces: RwLock<StdHashMap<Vec<String>, proximadb_catalog::CatalogNamespace>>,
    tables: RwLock<
        StdHashMap<proximadb_catalog::TableIdentifier, proximadb_catalog::CatalogTableSchema>,
    >,
}

impl InMemoryTestCatalog {
    pub(crate) fn new(name: String) -> Self {
        Self {
            name,
            namespaces: RwLock::new(StdHashMap::new()),
            tables: RwLock::new(StdHashMap::new()),
        }
    }
}

#[async_trait::async_trait]
impl proximadb_catalog::Catalog for InMemoryTestCatalog {
    fn name(&self) -> &str {
        &self.name
    }

    fn catalog_type(&self) -> &str {
        "test-memory"
    }

    fn identity_authority(&self) -> Option<&dyn proximadb_catalog::CatalogAuthority> {
        None
    }

    async fn create_namespace(
        &self,
        namespace: &[String],
        properties: StdHashMap<String, String>,
    ) -> anyhow::Result<proximadb_catalog::CatalogNamespace> {
        let mut ns = proximadb_catalog::CatalogNamespace::new(namespace.to_vec());
        ns.properties = properties;
        ns.namespace_id = Some(format!("ns_{}", uuid::Uuid::new_v4()));
        let mut namespaces = self.namespaces.write().await;
        namespaces.insert(namespace.to_vec(), ns.clone());
        Ok(ns)
    }

    async fn create_table_inner(
        &self,
        identifier: &proximadb_catalog::TableIdentifier,
        schema: proximadb_catalog::CatalogTableSchema,
    ) -> anyhow::Result<proximadb_catalog::CatalogTableSchema> {
        let mut tables = self.tables.write().await;
        tables.insert(identifier.clone(), schema.clone());
        Ok(schema)
    }

    async fn get_table(
        &self,
        identifier: &proximadb_catalog::TableIdentifier,
    ) -> anyhow::Result<proximadb_catalog::CatalogTableSchema> {
        let tables = self.tables.read().await;
        tables
            .get(identifier)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("Table not found: {}", identifier))
    }

    async fn get_namespace(
        &self,
        namespace: &[String],
    ) -> anyhow::Result<proximadb_catalog::CatalogNamespace> {
        let namespaces = self.namespaces.read().await;
        namespaces
            .get(namespace)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("Namespace not found: {}", namespace.join(".")))
    }

    async fn list_namespaces(
        &self,
        _parent: Option<&[String]>,
    ) -> anyhow::Result<Vec<proximadb_catalog::CatalogNamespace>> {
        let namespaces = self.namespaces.read().await;
        Ok(namespaces.values().cloned().collect())
    }

    async fn list_tables(
        &self,
        namespace: &[String],
    ) -> anyhow::Result<Vec<proximadb_catalog::TableIdentifier>> {
        let tables = self.tables.read().await;
        Ok(tables
            .keys()
            .filter(|id| id.namespace == *namespace)
            .cloned()
            .collect())
    }

    async fn drop_table(
        &self,
        identifier: &proximadb_catalog::TableIdentifier,
        _purge: bool,
    ) -> anyhow::Result<bool> {
        let mut tables = self.tables.write().await;
        Ok(tables.remove(identifier).is_some())
    }

    async fn get_schema_version(
        &self,
        _identifier: &proximadb_catalog::TableIdentifier,
    ) -> anyhow::Result<i32> {
        Ok(0)
    }

    async fn get_schema_by_version(
        &self,
        _identifier: &proximadb_catalog::TableIdentifier,
        _version: i32,
    ) -> anyhow::Result<proximadb_catalog::CatalogTableSchema> {
        anyhow::bail!("get_schema_by_version not implemented in test double")
    }

    async fn create_index(
        &self,
        _identifier: &proximadb_catalog::TableIdentifier,
        _index: proximadb_catalog::CatalogIndex,
    ) -> anyhow::Result<proximadb_catalog::CatalogIndex> {
        anyhow::bail!("create_index not implemented in test double")
    }

    async fn drop_index(
        &self,
        _identifier: &proximadb_catalog::TableIdentifier,
        _index_name: &str,
    ) -> anyhow::Result<bool> {
        Ok(false)
    }

    async fn list_indexes(
        &self,
        _identifier: &proximadb_catalog::TableIdentifier,
    ) -> anyhow::Result<Vec<proximadb_catalog::CatalogIndex>> {
        Ok(Vec::new())
    }

    async fn get_statistics(
        &self,
        _identifier: &proximadb_catalog::TableIdentifier,
    ) -> anyhow::Result<proximadb_catalog::CatalogTableStatistics> {
        anyhow::bail!("get_statistics not implemented in test double")
    }

    async fn update_statistics(
        &self,
        _identifier: &proximadb_catalog::TableIdentifier,
        _stats: proximadb_catalog::CatalogTableStatistics,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    async fn drop_namespace(&self, _namespace: &[String], _cascade: bool) -> anyhow::Result<bool> {
        Ok(false)
    }

    async fn namespace_exists(&self, _namespace: &[String]) -> anyhow::Result<bool> {
        Ok(false)
    }

    async fn update_namespace_properties(
        &self,
        _namespace: &[String],
        _updates: StdHashMap<String, String>,
        _removals: Vec<String>,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    async fn table_exists(
        &self,
        _identifier: &proximadb_catalog::TableIdentifier,
    ) -> anyhow::Result<bool> {
        Ok(false)
    }

    async fn rename_table(
        &self,
        _from: &proximadb_catalog::TableIdentifier,
        _to: &proximadb_catalog::TableIdentifier,
    ) -> anyhow::Result<()> {
        anyhow::bail!("rename_table not implemented in test double")
    }

    async fn evolve_schema(
        &self,
        _identifier: &proximadb_catalog::TableIdentifier,
        _evolution: proximadb_catalog::CatalogSchemaEvolution,
    ) -> anyhow::Result<proximadb_catalog::CatalogTableSchema> {
        anyhow::bail!("evolve_schema not implemented in test double")
    }
}

/// A `CollectionService` over one catalog backend, with everything it writes
/// under one tempdir (kept alive by the guard). Deref to the service.
pub(crate) struct CatalogBackedService {
    pub temp_dir: tempfile::TempDir,
    pub service: std::sync::Arc<crate::services::CollectionService>,
    pub catalog_manager: std::sync::Arc<crate::catalog::CatalogManager>,
    /// The system catalog's WAL, for the backends that have one.
    pub wal_path: std::path::PathBuf,
}

impl std::ops::Deref for CatalogBackedService {
    type Target = crate::services::CollectionService;
    fn deref(&self) -> &Self::Target {
        &self.service
    }
}

/// Where `SharedServices::new` puts the local system catalog's WAL relative to
/// the metadata URL's base.
pub(crate) fn system_catalog_wal_path(catalog_base: &std::path::Path) -> std::path::PathBuf {
    catalog_base.join("system-catalog.wal")
}

/// Build the service over `catalog_manager`, with the collection storage
/// directories under `temp_dir`.
async fn service_over(
    temp_dir: tempfile::TempDir,
    catalog_manager: std::sync::Arc<crate::catalog::CatalogManager>,
    wal_path: std::path::PathBuf,
) -> anyhow::Result<CatalogBackedService> {
    catalog_manager.set_default_catalog("default").await?;
    let root = format!("file://{}", temp_dir.path().display());
    let storage_config = crate::core::config::StorageConfig {
        storage_locations: vec![crate::core::config::StorageLocation {
            url: format!("{root}/data"),
            ..Default::default()
        }],
        ..Default::default()
    };
    let service = crate::services::CollectionService::new(storage_config)
        .await?
        .with_catalog_manager(catalog_manager.clone());
    Ok(CatalogBackedService {
        temp_dir,
        service: std::sync::Arc::new(service),
        catalog_manager,
        wal_path,
    })
}

/// A `CollectionService` over the server's DEFAULT catalog backend,
/// `SystemCatalogLocal`: the choice `resolve_default_catalog_backend` makes for
/// a `file://` metadata URL, opened the way `SharedServices::new` opens it. A
/// test of catalog-row behaviour belongs here, not on `NativeCatalog`, which
/// the server uses only as a fallback.
pub(crate) async fn collection_service_in_tempdir() -> anyhow::Result<CatalogBackedService> {
    let temp_dir = tempfile::TempDir::new()?;
    let catalog_base = temp_dir.path().join("catalog");
    std::fs::create_dir_all(&catalog_base)?;
    let wal_path = system_catalog_wal_path(&catalog_base);
    let system_catalog =
        crate::services::system_catalog::SystemCatalog::open("default", &wal_path).await?;
    let catalog_manager = std::sync::Arc::new(crate::catalog::CatalogManager::new());
    catalog_manager
        .register(std::sync::Arc::new(system_catalog))
        .await?;
    service_over(temp_dir, catalog_manager, wal_path).await
}

impl CatalogBackedService {
    /// A restart of a [`collection_service_in_tempdir`] service: the service
    /// and the catalog are dropped, the system catalog is reopened from its
    /// WAL, and a new service is built over the same tempdir. Only what the
    /// catalog made durable survives, exactly as across a server restart.
    pub(crate) async fn restarted(self) -> anyhow::Result<CatalogBackedService> {
        let CatalogBackedService {
            temp_dir,
            service,
            catalog_manager,
            wal_path,
        } = self;
        drop(service);
        drop(catalog_manager);
        let system_catalog =
            crate::services::system_catalog::SystemCatalog::open("default", &wal_path).await?;
        let catalog_manager = std::sync::Arc::new(crate::catalog::CatalogManager::new());
        catalog_manager
            .register(std::sync::Arc::new(system_catalog))
            .await?;
        service_over(temp_dir, catalog_manager, wal_path).await
    }
}

/// The default backend's type over an injected WAL appender (no on-disk WAL),
/// for tests that need the catalog's commits to fail or to be inspected.
pub(crate) async fn collection_service_on_system_catalog_with(
    appender: std::sync::Arc<dyn crate::services::record_store::TableWalAppender>,
) -> anyhow::Result<CatalogBackedService> {
    let temp_dir = tempfile::TempDir::new()?;
    let system_catalog = crate::services::system_catalog::SystemCatalog::new(
        "default",
        crate::services::system_catalog_state::SystemCatalogState::new(),
        appender,
    );
    let catalog_manager = std::sync::Arc::new(crate::catalog::CatalogManager::new());
    catalog_manager
        .register(std::sync::Arc::new(system_catalog))
        .await?;
    service_over(temp_dir, catalog_manager, std::path::PathBuf::new()).await
}

/// The WARN records emitted while `future` runs, each as one formatted line.
/// For a `current_thread` test: the capture is the thread's default subscriber,
/// so it sees what the future's polls log and nothing from other threads.
pub(crate) async fn warnings_while<R>(
    future: impl std::future::Future<Output = R>,
) -> (Vec<String>, R) {
    let buffer = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::WARN)
        .without_time()
        .with_ansi(false)
        .with_writer(WarningBuffer(buffer.clone()))
        .finish();
    let guard = tracing::subscriber::set_default(subscriber);
    let output = future.await;
    drop(guard);
    let text = String::from_utf8_lossy(
        &buffer
            .lock()
            .map(|mut buffer| std::mem::take(&mut *buffer))
            .unwrap_or_default(),
    )
    .into_owned();
    (text.lines().map(str::to_owned).collect(), output)
}

#[derive(Clone)]
struct WarningBuffer(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

impl std::io::Write for WarningBuffer {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let Ok(mut buffer) = self.0.lock() else {
            // A poisoned buffer drops the record: the test then sees no line
            // for it and fails on the count, never on a panic here.
            return Ok(0);
        };
        buffer.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for WarningBuffer {
    type Writer = Self;

    fn make_writer(&'a self) -> Self {
        self.clone()
    }
}

/// A `CollectionService` over `NativeCatalog`, the server's fallback backend.
pub(crate) async fn collection_service_on_native_catalog() -> anyhow::Result<CatalogBackedService> {
    let temp_dir = tempfile::TempDir::new()?;
    let temp_path = format!("file://{}", temp_dir.path().display());
    let catalog_manager = std::sync::Arc::new(crate::catalog::CatalogManager::new());
    catalog_manager
        .create_native_catalog("default", &temp_path)
        .await?;
    service_over(temp_dir, catalog_manager, std::path::PathBuf::new()).await
}
