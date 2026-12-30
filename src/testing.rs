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

// ── Object-store request ledger ─────────────────────────────────────────────

/// Records every PUT (path + byte length) and GET (path) a catalog snapshot
/// publish issues against a real in-memory backend, so per-commit cost is
/// asserted against actual object-store traffic, never against helper calls.
///
/// Shared by the catalog's own sharded-publish tests and by the DML statistics
/// tests, which count what one write statement costs on an object-store catalog.
#[derive(Debug, Default)]
pub(crate) struct IoLedger {
    /// When set, a PUT under `_root/` fails: the injected root-write fault.
    pub(crate) fail_root_puts: std::sync::atomic::AtomicBool,
    /// LIST / DELETE / COPY requests (PUTs and GETs are recorded below).
    pub(crate) other_requests: std::sync::atomic::AtomicU64,
    /// Every PUT as `(path, byte length)`.
    pub(crate) puts: std::sync::Mutex<Vec<(String, usize)>>,
    /// Every GET as `path`.
    pub(crate) gets: std::sync::Mutex<Vec<String>>,
}

impl IoLedger {
    pub(crate) fn put_bytes_matching(&self, needle: &str) -> usize {
        self.puts
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
            .filter(|(path, _)| path.contains(needle))
            .map(|(_, len)| *len)
            .sum()
    }

    pub(crate) fn put_paths_matching(&self, needle: &str) -> usize {
        self.puts
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
            .filter(|(path, _)| path.contains(needle))
            .count()
    }

    pub(crate) fn get_count_matching(&self, needle: &str) -> usize {
        self.gets
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
            .filter(|path| path.contains(needle))
            .count()
    }

    /// Forget every request recorded so far.
    pub(crate) fn reset(&self) {
        self.puts
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
        self.gets
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
        self.other_requests
            .store(0, std::sync::atomic::Ordering::SeqCst);
    }

    /// Every request since the last [`Self::reset`].
    pub(crate) fn requests(&self) -> u64 {
        self.puts
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len() as u64
            + self
                .gets
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .len() as u64
            + self
                .other_requests
                .load(std::sync::atomic::Ordering::SeqCst)
    }
}

/// An in-memory object store that records every request in an [`IoLedger`].
#[derive(Debug)]
pub(crate) struct CountingStore {
    /// The real backend, shareable between two catalogs opened on one store.
    pub(crate) inner: std::sync::Arc<object_store::memory::InMemory>,
    /// What this store has been asked so far.
    pub(crate) ledger: std::sync::Arc<IoLedger>,
}

impl std::fmt::Display for CountingStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CountingStore")
    }
}

#[async_trait::async_trait]
impl object_store::ObjectStore for CountingStore {
    async fn put_opts(
        &self,
        path: &object_store::path::Path,
        payload: object_store::PutPayload,
        options: object_store::PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
        use std::sync::atomic::Ordering;
        if path.as_ref().contains("_root/") && self.ledger.fail_root_puts.load(Ordering::SeqCst) {
            return Err(object_store::Error::Generic {
                store: "CountingStore",
                source: Box::new(std::io::Error::other("injected root write failure")),
            });
        }
        self.ledger
            .puts
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push((path.to_string(), payload.content_length()));
        self.inner.put_opts(path, payload, options).await
    }
    async fn put_multipart_opts(
        &self,
        path: &object_store::path::Path,
        options: object_store::PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        self.inner.put_multipart_opts(path, options).await
    }
    async fn get_opts(
        &self,
        path: &object_store::path::Path,
        options: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        self.ledger
            .gets
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(path.to_string());
        self.inner.get_opts(path, options).await
    }
    fn delete_stream(
        &self,
        paths: futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>> {
        self.ledger
            .other_requests
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.inner.delete_stream(paths)
    }
    fn list(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
        self.ledger
            .other_requests
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.inner.list(prefix)
    }
    async fn list_with_delimiter(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> object_store::Result<object_store::ListResult> {
        self.ledger
            .other_requests
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.inner.list_with_delimiter(prefix).await
    }
    async fn copy_opts(
        &self,
        from: &object_store::path::Path,
        to: &object_store::path::Path,
        options: object_store::CopyOptions,
    ) -> object_store::Result<()> {
        self.ledger
            .other_requests
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.inner.copy_opts(from, to, options).await
    }
}

// ── Catalog decorator with statistics hooks ─────────────────────────────────

/// The two `Catalog` calls a write statement's statistics cost is made of, and
/// the existence check and the read of an entry, which a test lets fail or delays.
/// Every other `Catalog` method of a [`HookedCatalog`] is forwarded unchanged.
#[async_trait::async_trait]
pub(crate) trait StatisticsHooks: Send + Sync {
    /// A statistics read. Default: forward.
    async fn get_statistics(
        &self,
        inner: &std::sync::Arc<dyn proximadb_catalog::Catalog>,
        identifier: &proximadb_catalog::TableIdentifier,
    ) -> anyhow::Result<proximadb_catalog::CatalogTableStatistics> {
        inner.get_statistics(identifier).await
    }

    /// A statistics write. Default: forward.
    async fn update_statistics(
        &self,
        inner: &std::sync::Arc<dyn proximadb_catalog::Catalog>,
        identifier: &proximadb_catalog::TableIdentifier,
        stats: proximadb_catalog::CatalogTableStatistics,
    ) -> anyhow::Result<()> {
        inner.update_statistics(identifier, stats).await
    }

    /// A read of a table's entry. Default: forward.
    async fn get_table(
        &self,
        inner: &std::sync::Arc<dyn proximadb_catalog::Catalog>,
        identifier: &proximadb_catalog::TableIdentifier,
    ) -> anyhow::Result<proximadb_catalog::CatalogTableSchema> {
        inner.get_table(identifier).await
    }

    /// An existence check. Default: forward.
    async fn table_exists(
        &self,
        inner: &std::sync::Arc<dyn proximadb_catalog::Catalog>,
        identifier: &proximadb_catalog::TableIdentifier,
    ) -> anyhow::Result<bool> {
        inner.table_exists(identifier).await
    }
}

#[async_trait::async_trait]
impl<T: StatisticsHooks + ?Sized> StatisticsHooks for std::sync::Arc<T> {
    async fn get_statistics(
        &self,
        inner: &std::sync::Arc<dyn proximadb_catalog::Catalog>,
        identifier: &proximadb_catalog::TableIdentifier,
    ) -> anyhow::Result<proximadb_catalog::CatalogTableStatistics> {
        (**self).get_statistics(inner, identifier).await
    }

    async fn update_statistics(
        &self,
        inner: &std::sync::Arc<dyn proximadb_catalog::Catalog>,
        identifier: &proximadb_catalog::TableIdentifier,
        stats: proximadb_catalog::CatalogTableStatistics,
    ) -> anyhow::Result<()> {
        (**self).update_statistics(inner, identifier, stats).await
    }

    async fn get_table(
        &self,
        inner: &std::sync::Arc<dyn proximadb_catalog::Catalog>,
        identifier: &proximadb_catalog::TableIdentifier,
    ) -> anyhow::Result<proximadb_catalog::CatalogTableSchema> {
        (**self).get_table(inner, identifier).await
    }

    async fn table_exists(
        &self,
        inner: &std::sync::Arc<dyn proximadb_catalog::Catalog>,
        identifier: &proximadb_catalog::TableIdentifier,
    ) -> anyhow::Result<bool> {
        (**self).table_exists(inner, identifier).await
    }
}

/// A `Catalog` that forwards every call to `inner`, except the calls of
/// [`StatisticsHooks`], which go through `hooks`. One forwarding impl, shared: a test counts
/// or delays statistics reads and writes without a second copy of the trait.
pub(crate) struct HookedCatalog<H> {
    pub(crate) inner: std::sync::Arc<dyn proximadb_catalog::Catalog>,
    pub(crate) hooks: H,
}

#[async_trait::async_trait]
impl<H: StatisticsHooks> proximadb_catalog::Catalog for HookedCatalog<H> {
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn catalog_type(&self) -> &str {
        self.inner.catalog_type()
    }
    fn identity_authority(&self) -> Option<&dyn proximadb_catalog::CatalogAuthority> {
        self.inner.identity_authority()
    }
    async fn create_namespace(
        &self,
        namespace: &[String],
        properties: StdHashMap<String, String>,
    ) -> anyhow::Result<proximadb_catalog::CatalogNamespace> {
        self.inner.create_namespace(namespace, properties).await
    }
    async fn create_namespace_for_tenant(
        &self,
        namespace: &[String],
        properties: StdHashMap<String, String>,
        tenant: Option<&str>,
    ) -> anyhow::Result<proximadb_catalog::CatalogNamespace> {
        self.inner
            .create_namespace_for_tenant(namespace, properties, tenant)
            .await
    }
    async fn drop_namespace(&self, namespace: &[String], cascade: bool) -> anyhow::Result<bool> {
        self.inner.drop_namespace(namespace, cascade).await
    }
    async fn list_namespaces(
        &self,
        parent: Option<&[String]>,
    ) -> anyhow::Result<Vec<proximadb_catalog::CatalogNamespace>> {
        self.inner.list_namespaces(parent).await
    }
    async fn namespace_exists(&self, namespace: &[String]) -> anyhow::Result<bool> {
        self.inner.namespace_exists(namespace).await
    }
    async fn get_namespace(
        &self,
        namespace: &[String],
    ) -> anyhow::Result<proximadb_catalog::CatalogNamespace> {
        self.inner.get_namespace(namespace).await
    }
    async fn account_id_u32(&self, account: &str) -> anyhow::Result<Option<u32>> {
        self.inner.account_id_u32(account).await
    }
    fn account_id_u32_lookup(&self, account: &str) -> Option<u32> {
        self.inner.account_id_u32_lookup(account)
    }
    async fn max_object_id(&self) -> anyhow::Result<Option<u64>> {
        self.inner.max_object_id().await
    }
    async fn allocate_object_id(&self) -> anyhow::Result<Option<u64>> {
        self.inner.allocate_object_id().await
    }
    async fn mint_collection_typed_identity(
        &self,
        account: &str,
        namespace_key: &str,
    ) -> anyhow::Result<Option<(u32, u16, u32)>> {
        self.inner
            .mint_collection_typed_identity(account, namespace_key)
            .await
    }
    async fn update_namespace_properties(
        &self,
        namespace: &[String],
        updates: StdHashMap<String, String>,
        removals: Vec<String>,
    ) -> anyhow::Result<()> {
        self.inner
            .update_namespace_properties(namespace, updates, removals)
            .await
    }
    async fn create_table_inner(
        &self,
        identifier: &proximadb_catalog::TableIdentifier,
        schema: proximadb_catalog::CatalogTableSchema,
    ) -> anyhow::Result<proximadb_catalog::CatalogTableSchema> {
        self.inner.create_table_inner(identifier, schema).await
    }
    fn require_object_id(
        &self,
        verb: &str,
        identifier: &proximadb_catalog::TableIdentifier,
        written: &proximadb_catalog::CatalogTableSchema,
    ) -> anyhow::Result<()> {
        self.inner.require_object_id(verb, identifier, written)
    }
    async fn replace_table_inner(
        &self,
        identifier: &proximadb_catalog::TableIdentifier,
        schema: proximadb_catalog::CatalogTableSchema,
    ) -> anyhow::Result<proximadb_catalog::CatalogTableSchema> {
        self.inner.replace_table_inner(identifier, schema).await
    }
    async fn drop_table(
        &self,
        identifier: &proximadb_catalog::TableIdentifier,
        purge: bool,
    ) -> anyhow::Result<bool> {
        self.inner.drop_table(identifier, purge).await
    }
    async fn list_tables(
        &self,
        namespace: &[String],
    ) -> anyhow::Result<Vec<proximadb_catalog::TableIdentifier>> {
        self.inner.list_tables(namespace).await
    }
    async fn table_exists(
        &self,
        identifier: &proximadb_catalog::TableIdentifier,
    ) -> anyhow::Result<bool> {
        self.hooks.table_exists(&self.inner, identifier).await
    }
    async fn get_table(
        &self,
        identifier: &proximadb_catalog::TableIdentifier,
    ) -> anyhow::Result<proximadb_catalog::CatalogTableSchema> {
        self.hooks.get_table(&self.inner, identifier).await
    }
    async fn list_all_tables_in_scope(
        &self,
        scope: Option<&[String]>,
    ) -> anyhow::Result<Vec<proximadb_catalog::TableIdentifier>> {
        self.inner.list_all_tables_in_scope(scope).await
    }
    async fn get_table_by_object_id(
        &self,
        object_id: u64,
    ) -> anyhow::Result<Option<proximadb_catalog::TableIdentifier>> {
        self.inner.get_table_by_object_id(object_id).await
    }
    async fn get_table_by_collection_id(
        &self,
        collection_id: u64,
    ) -> anyhow::Result<Option<proximadb_catalog::TableIdentifier>> {
        self.inner.get_table_by_collection_id(collection_id).await
    }
    async fn get_namespace_by_object_id(
        &self,
        object_id: u64,
    ) -> anyhow::Result<Option<Vec<String>>> {
        self.inner.get_namespace_by_object_id(object_id).await
    }
    async fn resolve_embedding_model_binding(
        &self,
        binding: &proximadb_catalog::CatalogEmbeddingConfig,
        policy: &proximadb_catalog::mlops::CatalogModelUsePolicy,
    ) -> anyhow::Result<proximadb_catalog::mlops::CatalogResolvedEmbeddingModel> {
        self.inner
            .resolve_embedding_model_binding(binding, policy)
            .await
    }
    async fn rename_table(
        &self,
        from: &proximadb_catalog::TableIdentifier,
        to: &proximadb_catalog::TableIdentifier,
    ) -> anyhow::Result<()> {
        self.inner.rename_table(from, to).await
    }
    async fn rename_table_with_schema(
        &self,
        from: &proximadb_catalog::TableIdentifier,
        to: &proximadb_catalog::TableIdentifier,
        replacement: Option<proximadb_catalog::CatalogTableSchema>,
    ) -> anyhow::Result<()> {
        self.inner
            .rename_table_with_schema(from, to, replacement)
            .await
    }
    async fn evolve_schema(
        &self,
        identifier: &proximadb_catalog::TableIdentifier,
        evolution: proximadb_catalog::CatalogSchemaEvolution,
    ) -> anyhow::Result<proximadb_catalog::CatalogTableSchema> {
        self.inner.evolve_schema(identifier, evolution).await
    }
    async fn get_schema_version(
        &self,
        identifier: &proximadb_catalog::TableIdentifier,
    ) -> anyhow::Result<i32> {
        self.inner.get_schema_version(identifier).await
    }
    async fn get_schema_by_version(
        &self,
        identifier: &proximadb_catalog::TableIdentifier,
        version: i32,
    ) -> anyhow::Result<proximadb_catalog::CatalogTableSchema> {
        self.inner.get_schema_by_version(identifier, version).await
    }
    async fn create_index(
        &self,
        identifier: &proximadb_catalog::TableIdentifier,
        index: proximadb_catalog::CatalogIndex,
    ) -> anyhow::Result<proximadb_catalog::CatalogIndex> {
        self.inner.create_index(identifier, index).await
    }
    async fn drop_index(
        &self,
        identifier: &proximadb_catalog::TableIdentifier,
        index_name: &str,
    ) -> anyhow::Result<bool> {
        self.inner.drop_index(identifier, index_name).await
    }
    async fn list_indexes(
        &self,
        identifier: &proximadb_catalog::TableIdentifier,
    ) -> anyhow::Result<Vec<proximadb_catalog::CatalogIndex>> {
        self.inner.list_indexes(identifier).await
    }
    async fn get_statistics(
        &self,
        identifier: &proximadb_catalog::TableIdentifier,
    ) -> anyhow::Result<proximadb_catalog::CatalogTableStatistics> {
        self.hooks.get_statistics(&self.inner, identifier).await
    }
    async fn update_statistics(
        &self,
        identifier: &proximadb_catalog::TableIdentifier,
        stats: proximadb_catalog::CatalogTableStatistics,
    ) -> anyhow::Result<()> {
        self.hooks
            .update_statistics(&self.inner, identifier, stats)
            .await
    }
    async fn get_partition_spec(
        &self,
        identifier: &proximadb_catalog::TableIdentifier,
    ) -> anyhow::Result<Option<proximadb_catalog::CatalogPartitionSpec>> {
        self.inner.get_partition_spec(identifier).await
    }
    async fn update_partition_spec(
        &self,
        identifier: &proximadb_catalog::TableIdentifier,
        spec: proximadb_catalog::CatalogPartitionSpec,
    ) -> anyhow::Result<()> {
        self.inner.update_partition_spec(identifier, spec).await
    }
    async fn get_sort_order(
        &self,
        identifier: &proximadb_catalog::TableIdentifier,
    ) -> anyhow::Result<Option<proximadb_catalog::CatalogSortOrder>> {
        self.inner.get_sort_order(identifier).await
    }
    async fn update_sort_order(
        &self,
        identifier: &proximadb_catalog::TableIdentifier,
        order: proximadb_catalog::CatalogSortOrder,
    ) -> anyhow::Result<()> {
        self.inner.update_sort_order(identifier, order).await
    }
    async fn set_primary_pod(
        &self,
        identifier: &proximadb_catalog::TableIdentifier,
        primary: Option<proximadb_catalog::CatalogPrimaryPod>,
    ) -> anyhow::Result<()> {
        self.inner.set_primary_pod(identifier, primary).await
    }
    async fn set_storage_layouts(
        &self,
        identifier: &proximadb_catalog::TableIdentifier,
        layouts: Vec<proximadb_catalog::CatalogStorageLayout>,
    ) -> anyhow::Result<proximadb_catalog::CatalogTableSchema> {
        self.inner.set_storage_layouts(identifier, layouts).await
    }
    async fn record_owned_prefix(
        &self,
        identifier: &proximadb_catalog::TableIdentifier,
        prefix: proximadb_catalog::OwnedStoragePrefix,
    ) -> anyhow::Result<proximadb_catalog::CatalogTableSchema> {
        self.inner.record_owned_prefix(identifier, prefix).await
    }
    async fn apply_model_registry_mutation(
        &self,
        identifier: &proximadb_catalog::TableIdentifier,
        expected_revision: u64,
        mutation: proximadb_catalog::mlops::CatalogModelRegistryMutation,
    ) -> anyhow::Result<proximadb_catalog::CatalogTableSchema> {
        self.inner
            .apply_model_registry_mutation(identifier, expected_revision, mutation)
            .await
    }
    async fn health_check(&self) -> anyhow::Result<proximadb_catalog::CatalogHealth> {
        self.inner.health_check().await
    }
    async fn close(&self) -> anyhow::Result<()> {
        self.inner.close().await
    }
}

/// Counts a catalog's statistics reads and writes, and can hold each read open
/// for a while so concurrent read-modify-write statements overlap.
#[derive(Debug, Default)]
pub(crate) struct StatisticsCounter {
    /// `get_statistics` calls since the last [`Self::reset`].
    gets: std::sync::atomic::AtomicUsize,
    /// `update_statistics` calls since the last [`Self::reset`].
    updates: std::sync::atomic::AtomicUsize,
    /// The armed read gate and the readers currently held by it.
    read_gate: parking_lot::Mutex<Option<(ReadGate, std::sync::Arc<ReadGateState>)>>,
}

/// How long a statistics read is held open: until `rendezvous` reads of the
/// same armed gate are waiting at once (then all of them proceed, having read
/// nothing yet) or `window` elapses, whichever comes first.
///
/// Readers that cannot overlap — because a lock lets only one read-modify-write
/// in at a time — never reach `rendezvous`, so each is held for `window`: a
/// test pays `reads * window` once its subject is serialised.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ReadGate {
    pub(crate) rendezvous: usize,
    pub(crate) window: std::time::Duration,
}

impl StatisticsCounter {
    /// Zero both counters.
    pub(crate) fn reset(&self) {
        use std::sync::atomic::Ordering;
        self.gets.store(0, Ordering::SeqCst);
        self.updates.store(0, Ordering::SeqCst);
    }

    /// `get_statistics` calls since the last [`Self::reset`].
    pub(crate) fn gets(&self) -> usize {
        self.gets.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// `update_statistics` calls since the last [`Self::reset`].
    pub(crate) fn updates(&self) -> usize {
        self.updates.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Hold every later `get_statistics` open per `gate`. Arming a gate starts
    /// its rendezvous count from zero.
    pub(crate) fn set_read_gate(&self, gate: ReadGate) {
        *self.read_gate.lock() = Some((gate, std::sync::Arc::new(ReadGateState::default())));
    }

    /// Stop holding reads open.
    pub(crate) fn clear_read_gate(&self) {
        *self.read_gate.lock() = None;
    }
}

/// The readers one armed [`ReadGate`] is holding.
#[derive(Debug, Default)]
struct ReadGateState {
    waiting: std::sync::atomic::AtomicUsize,
    release: tokio::sync::Notify,
}

#[async_trait::async_trait]
impl StatisticsHooks for StatisticsCounter {
    async fn get_statistics(
        &self,
        inner: &std::sync::Arc<dyn proximadb_catalog::Catalog>,
        identifier: &proximadb_catalog::TableIdentifier,
    ) -> anyhow::Result<proximadb_catalog::CatalogTableStatistics> {
        use std::sync::atomic::Ordering;
        self.gets.fetch_add(1, Ordering::SeqCst);
        let armed = self.read_gate.lock().clone();
        if let Some((gate, state)) = armed {
            hold_read(state, gate).await;
        }
        inner.get_statistics(identifier).await
    }

    async fn update_statistics(
        &self,
        inner: &std::sync::Arc<dyn proximadb_catalog::Catalog>,
        identifier: &proximadb_catalog::TableIdentifier,
        stats: proximadb_catalog::CatalogTableStatistics,
    ) -> anyhow::Result<()> {
        self.updates
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        inner.update_statistics(identifier, stats).await
    }
}

/// Hold one statistics read open per `gate` (see [`ReadGate`]).
async fn hold_read(state: std::sync::Arc<ReadGateState>, gate: ReadGate) {
    use std::sync::atomic::Ordering;
    // Registered before this reader counts itself, so a release triggered by
    // that very count cannot be missed for lack of a waiter.
    let notified = state.release.notified();
    tokio::pin!(notified);
    let waiting = state.waiting.fetch_add(1, Ordering::SeqCst) + 1;
    if waiting >= gate.rendezvous {
        state.release.notify_waiters();
    }
    tokio::select! {
        _ = &mut notified => {}
        _ = tokio::time::sleep(gate.window) => {}
    }
    state.waiting.fetch_sub(1, Ordering::SeqCst);
}

/// ADR-100: the catalog slot of ONE engine's log state, holding ONE numeric
/// collection `id` owned by `tenant` through its `tenant:<id>` tag. A test that
/// drives a background owner lookup (compaction worker, staged commit) installs
/// it into the log state of the code it drives and calls [`Self::restore`].
/// That state belongs to the test alone (TD-EMB-4), so no other test shares it.
pub(crate) struct GlobalCatalogGuard {
    context: std::sync::Arc<crate::storage::persistence::write_ahead_log::WalContext>,
    previous: Option<std::sync::Arc<crate::catalog::CatalogManager>>,
}

impl GlobalCatalogGuard {
    /// Install a catalog that knows collection `id` (named `name`, in the
    /// `default` namespace) owned by `tenant`, in the log state `context`.
    pub(crate) async fn install_owned_collection(
        context: &std::sync::Arc<crate::storage::persistence::write_ahead_log::WalContext>,
        catalog: &str,
        id: u64,
        name: &str,
        tenant: &str,
    ) -> anyhow::Result<Self> {
        use proximadb_catalog::Catalog;
        let catalog = std::sync::Arc::new(InMemoryTestCatalog::new(catalog.to_string()));
        let namespace = vec!["default".to_string()];
        catalog
            .create_namespace(&namespace, StdHashMap::new())
            .await?;
        let schema = crate::storage::metadata::collection_mapping::catalog_schema_from_collection(
            &crate::proto::proximadb_v1::Collection {
                id: id.to_string(),
                config: Some(crate::proto::proximadb_v1::CollectionConfig {
                    name: name.to_string(),
                    dimension: 32,
                    tags: vec![format!("tenant:{tenant}")],
                    ..Default::default()
                }),
                ..Default::default()
            },
        )?;
        catalog
            .create_table(
                &proximadb_catalog::TableIdentifier::new(namespace, name),
                schema,
            )
            .await?;
        let manager = std::sync::Arc::new(crate::catalog::CatalogManager::new());
        manager.register(catalog).await?;
        let previous = context.replace_catalog(Some(manager)).await;
        Ok(Self {
            context: std::sync::Arc::clone(context),
            previous,
        })
    }

    /// Put the previous catalog back. Call before asserting, so a failure
    /// leaks nothing into the next lookups of this state.
    pub(crate) async fn restore(self) {
        self.context.replace_catalog(self.previous).await;
    }
}

/// ADR-100: the provider-request family by `(tenant_id, reason)`: requests
/// summed over provider, kind and status, from the process-wide registry. A
/// test that drives a real metered store reads it before and after and takes
/// [`family_delta`]; the counters are process-global, so such a test runs
/// under `serial_test::serial(adr100_operator_line)`.
pub(crate) fn provider_family_by_owner() -> std::collections::BTreeMap<(String, String), u64> {
    let mut by_owner = std::collections::BTreeMap::new();
    for family in prometheus::default_registry().gather() {
        if family.name() != "proximadb_object_store_provider_requests_total" {
            continue;
        }
        for metric in family.get_metric() {
            let label = |name: &str| {
                metric
                    .get_label()
                    .iter()
                    .find(|label| label.name() == name)
                    .map(|label| label.value().to_string())
                    .unwrap_or_default()
            };
            let requests = metric.get_counter().value() as u64;
            *by_owner
                .entry((label("tenant_id"), label("reason")))
                .or_insert(0u64) += requests;
        }
    }
    by_owner
}

/// ADR-100 test support: a cloud store over the in-process fake provider, built
/// as the leaf builders build one (the same endpoint, region and credential
/// configuration), metered by the provider-request sink; `strict` overrides the
/// strict-unscoped gate per store (`None`: the environment decides). Every test
/// that drives a real metered store builds it here, once.
pub(crate) fn fake_provider_store(
    bucket: &str,
    fake: &proximadb_object_store::fake_provider::FakeProvider,
    strict: Option<bool>,
) -> std::sync::Arc<dyn object_store::ObjectStore> {
    let options = proximadb_object_store::ProviderStoreOptions::new()
        .with_config("aws_endpoint", "http://fake-s3.local:9000")
        .with_config("aws_access_key_id", "k")
        .with_config("aws_secret_access_key", "s")
        .with_config("aws_region", "us-east-1")
        .with_config("aws_virtual_hosted_style_request", "false")
        .with_config("allow_http", "true")
        .with_connector(std::sync::Arc::new(fake.clone()))
        .with_sink(std::sync::Arc::new(
            crate::metrics::provider_meter::IoTraceProviderMeterSink,
        ));
    let options = match strict {
        Some(strict) => options.with_strict(strict),
        None => options,
    };
    proximadb_object_store::provider_store(&format!("s3://{bucket}"), options)
        .expect("metered store")
        .0
}

/// What `after` added to `before`, without the owners that did not move.
pub(crate) fn family_delta(
    before: &std::collections::BTreeMap<(String, String), u64>,
    after: &std::collections::BTreeMap<(String, String), u64>,
) -> std::collections::BTreeMap<(String, String), u64> {
    let mut delta = std::collections::BTreeMap::new();
    for (owner, requests) in after {
        let added = requests.saturating_sub(before.get(owner).copied().unwrap_or(0));
        if added > 0 {
            delta.insert(owner.clone(), added);
        }
    }
    delta
}

/// A log manager of an engine of its own, as a test that stands alone needs.
pub(crate) async fn wal_manager_of_its_own() -> anyhow::Result<
    std::sync::Arc<crate::storage::persistence::write_ahead_log::WriteAheadLogManager>,
> {
    use crate::storage::persistence::write_ahead_log::{
        WALConfig, WalContext, WriteAheadLogManager,
    };
    Ok(std::sync::Arc::new(
        WriteAheadLogManager::new(std::sync::Arc::new(WalContext::new()), WALConfig::default())
            .await?,
    ))
}

/// Vector operations on SST and the collection service behind them, with a log state of
/// their own and a catalog under a temporary folder that is left in place.
pub(crate) async fn vector_service_of_its_own() -> anyhow::Result<(
    std::sync::Arc<crate::services::operations::vectors::VectorOperationsService>,
    std::sync::Arc<crate::services::collection::manager::CollectionService>,
)> {
    use std::sync::Arc;

    let temp_dir = tempfile::tempdir()?;
    let storage_url = format!("file:///{}", temp_dir.path().display());
    let storage_engine = Arc::new(crate::storage::engines::sst::SstEngine::new().await?);
    let wal_manager = wal_manager_of_its_own().await?;
    let axis_manager =
        Arc::new(crate::index::AxisManager::new(crate::index::axis::AxisConfig::default()).await?);
    // The system catalog is the sole store of the collections.
    let catalog_manager = Arc::new(crate::catalog::CatalogManager::new());
    catalog_manager
        .create_native_catalog("default", &storage_url)
        .await?;
    let storage_config = crate::core::config::StorageConfig {
        metadata_url: storage_url,
        ..Default::default()
    };
    let collection_service = Arc::new(
        crate::services::collection::manager::CollectionService::new(storage_config)
            .await?
            .with_catalog_manager(catalog_manager),
    );
    let vector_service = Arc::new(
        crate::services::operations::vectors::VectorOperationsService::new(
            storage_engine,
            wal_manager,
            axis_manager,
            collection_service.clone() as Arc<dyn proximadb_runtime::CollectionPort>,
        ),
    );
    // Kept for the life of the test process.
    std::mem::forget(temp_dir);
    Ok((vector_service, collection_service))
}
