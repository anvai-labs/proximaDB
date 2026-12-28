//! Catalog runtime manager (`CatalogManager`) + the per-table operation-lock
//! registry, extracted from the root `src/catalog` (decomposition Slice 2).
//! `CatalogManager` holds `Arc<dyn Catalog>` backends (in this crate) and an
//! injected [`CatalogFilesystemResolver`] port for object-store catalog URLs,
//! dissolving the catalog->storage up-edge.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Result, anyhow};
use parking_lot::Mutex;
use tokio::sync::{OwnedSemaphorePermit, RwLock, Semaphore};
use tracing::info;

use proximadb_storage_filesystem_types::FileSystem;

use crate::cache::CatalogCache;
use crate::sql_name::{Part, SqlName, stored_schema, written_without_quotes};
use crate::{Catalog, TableIdentifier};

/// A table name that resolves, for the requesting tenant, to an entry it may
/// not see. Displays exactly like a missing table so the two are
/// indistinguishable; callers that treat "missing" specially (`DROP ... IF
/// EXISTS`, `CREATE`) downcast to it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableNotVisible {
    /// The name as the caller supplied it.
    pub table: String,
}

impl std::fmt::Display for TableNotVisible {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Table '{}' does not exist", self.table)
    }
}

impl std::error::Error for TableNotVisible {}

impl TableNotVisible {
    /// Whether `error` (or anything it wraps) is a [`TableNotVisible`].
    pub fn is(error: &anyhow::Error) -> bool {
        error.chain().any(|cause| cause.is::<TableNotVisible>())
    }
}

/// Resolves a [`FileSystem`] backend for an object-store catalog URL
/// (`s3://`, `gs://`, `az://`). Implemented by the root composition root (which
/// wraps `FilesystemFactory`); injected via
/// [`CatalogManager::set_filesystem_resolver`]. Dissolves the catalog->storage
/// up-edge so `CatalogManager` can live in this crate.
#[async_trait::async_trait]
pub trait CatalogFilesystemResolver: Send + Sync {
    /// Resolve the filesystem for `url`, or return an error if no backend is
    /// configured for the scheme.
    async fn get_filesystem(&self, url: &str) -> Result<Arc<dyn FileSystem>>;
}

/// TD-110 S1: per-table, non-reentrant, in-process DML operation lock registry.
///
/// The durable DML lock (`crate::cluster::partition_lease::DmlLockService`)
/// serializes DML *across pods* but is deliberately re-entrant within a pod: a
/// pod re-acquiring its own table lease *renews* it, and the in-memory check
/// skips same-pod/same-scope as compatible. Embedded and single-pod deployments
/// therefore need a separate, *nonreentrant* in-process lock to serialize
/// concurrent connections that touch the same table during a referential-action
/// critical section (ON DELETE CASCADE/RESTRICT child scan -> child mutation ->
/// parent tombstone). Without it, a child row inserted by connection B while
/// connection A's parent DELETE is mid-flight can be orphaned (B's row survives
/// referencing a now-deleted parent).
///
/// Each `(namespace, table)` key maps to a binary semaphore (1 permit);
/// `acquire_owned` yields an owned permit held across the critical section and
/// released on drop. Multi-table critical sections (a cascading DELETE) acquire
/// the whole set in a deterministic `(namespace, name)` order to avoid
/// self-deadlock -- single-table acquirers (INSERT/UPDATE) cannot form a cycle
/// with a sorted multi-table acquirer.
#[derive(Default)]
pub struct TableOpLockRegistry {
    locks: Mutex<HashMap<TableIdentifier, Arc<Semaphore>>>,
}

impl TableOpLockRegistry {
    /// Create an empty registry.
    pub fn new() -> Self {
        Self {
            locks: Mutex::new(HashMap::new()),
        }
    }

    /// Resolve (lazily creating) the binary semaphore for a table.
    fn semaphore_for(&self, table_id: &TableIdentifier) -> Arc<Semaphore> {
        // Sync lock held only for the map get/insert — never across an await.
        let mut locks = self.locks.lock();
        locks
            .entry(table_id.clone())
            .or_insert_with(|| Arc::new(Semaphore::new(1)))
            .clone()
    }

    /// Acquire the (non-reentrant) operation lock for one table, blocking until
    /// free. The returned permit is released on drop.
    pub async fn acquire(&self, table_id: &TableIdentifier) -> Result<OwnedSemaphorePermit> {
        self.semaphore_for(table_id)
            .acquire_owned()
            .await
            .map_err(|_| {
                anyhow!(
                    "operation lock for table '{}/{}' was closed unexpectedly",
                    table_id.namespace.join("."),
                    table_id.name
                )
            })
    }

    /// Acquire operation locks for a set of tables in deterministic `(namespace,
    /// name)` order (de-duplicated), blocking until all are held. The returned
    /// permits are released on drop, so bind them to a guard that outlives the
    /// critical section.
    pub async fn acquire_sorted(
        &self,
        mut tables: Vec<TableIdentifier>,
    ) -> Result<Vec<OwnedSemaphorePermit>> {
        tables.sort_by(|a, b| {
            a.namespace
                .cmp(&b.namespace)
                .then_with(|| a.name.cmp(&b.name))
        });
        tables.dedup();
        let mut permits = Vec::with_capacity(tables.len());
        for table_id in &tables {
            permits.push(self.acquire(table_id).await?);
        }
        Ok(permits)
    }
}

impl std::fmt::Debug for TableOpLockRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TableOpLockRegistry")
            .finish_non_exhaustive()
    }
}

/// Catalog manager - manages multiple catalog instances
pub struct CatalogManager {
    /// Registered catalogs by name
    catalogs: RwLock<HashMap<String, Arc<dyn Catalog>>>,
    /// Default catalog name
    default_catalog: RwLock<Option<String>>,
    /// Catalog cache for metadata
    cache: Arc<CatalogCache>,
    /// TD-110 S1: per-table, non-reentrant in-process DML operation locks used
    /// to serialize referential-action critical sections within a single pod.
    /// See [`TableOpLockRegistry`].
    op_locks: TableOpLockRegistry,
    /// Per-table locks for the read-modify-write of a table's statistics
    /// ([`Self::modify_statistics`]). Every writer that derives new statistics
    /// from the ones it reads takes the table's lock here; see the method.
    /// Like `op_locks`, the registry never releases an entry (TD-LOCKREG-1).
    statistics_locks: TableOpLockRegistry,
    /// Object-store catalog filesystem resolver (injected by the root
    /// composition root; `None` for local-only setups). Dissolves the
    /// catalog->storage up-edge -- see [`CatalogFilesystemResolver`].
    fs_resolver: RwLock<Option<Arc<dyn CatalogFilesystemResolver>>>,
    /// TD-METERDIR-1 step 14: the server's request-tenant mode, published here
    /// once at boot because every path that creates a catalog row already holds
    /// this manager. Unset means single-tenant, so a manager built by a test, a
    /// tool or the embedded binding refuses nothing.
    tenant_deployment_mode: std::sync::OnceLock<proximadb_tenant::TenantDeploymentMode>,
}

impl CatalogManager {
    /// Create a new catalog manager
    pub fn new() -> Self {
        Self {
            catalogs: RwLock::new(HashMap::new()),
            default_catalog: RwLock::new(None),
            cache: Arc::new(CatalogCache::new(10000, 300)), // 10K entries, 5min TTL
            op_locks: TableOpLockRegistry::new(),
            statistics_locks: TableOpLockRegistry::new(),
            fs_resolver: RwLock::new(None),
            tenant_deployment_mode: std::sync::OnceLock::new(),
        }
    }

    /// Create a new catalog manager with custom cache settings
    pub fn with_cache(max_entries: usize, ttl_seconds: u64) -> Self {
        Self {
            catalogs: RwLock::new(HashMap::new()),
            default_catalog: RwLock::new(None),
            cache: Arc::new(CatalogCache::new(max_entries, ttl_seconds)),
            op_locks: TableOpLockRegistry::new(),
            statistics_locks: TableOpLockRegistry::new(),
            fs_resolver: RwLock::new(None),
            tenant_deployment_mode: std::sync::OnceLock::new(),
        }
    }

    /// The server's request-tenant mode (TD-METERDIR-1 step 14). Single-tenant
    /// until the server publishes its resolved mode with
    /// [`set_tenant_deployment_mode`](Self::set_tenant_deployment_mode), which
    /// is what a manager built outside a server boot reports.
    pub fn tenant_deployment_mode(&self) -> proximadb_tenant::TenantDeploymentMode {
        self.tenant_deployment_mode
            .get()
            .cloned()
            .unwrap_or_else(proximadb_tenant::TenantDeploymentMode::single_tenant_default)
    }

    /// Publish the server's resolved request-tenant mode. Called once, at boot,
    /// before the manager is shared. Returns `false` and changes nothing when a
    /// mode was already published: the mode is resolved once per server, and a
    /// second, different answer would leave the creation paths disagreeing.
    pub fn set_tenant_deployment_mode(&self, mode: proximadb_tenant::TenantDeploymentMode) -> bool {
        self.tenant_deployment_mode.set(mode).is_ok()
    }

    /// Refuse to create `what` (for the error: `"table 'orders'"`) for a
    /// request that learned no tenant, on a multi-tenant server. A single-tenant
    /// server never refuses. A blank tenant is one nothing resolved:
    /// `resolve_table_scoped` reads it as unscoped.
    pub fn require_resolved_tenant(
        &self,
        tenant: Option<&str>,
        what: &str,
    ) -> Result<(), proximadb_tenant::OwnerlessCreateRefused> {
        proximadb_tenant::RequestTenant::resolved(tenant.filter(|tenant| !tenant.trim().is_empty()))
            .require_resolved(&self.tenant_deployment_mode(), what)
    }

    /// Inject the object-store filesystem resolver (root composition root
    /// wraps `FilesystemFactory` behind [`CatalogFilesystemResolver`]).
    /// Required only if `create_native_catalog` / `create_delta_catalog` is
    /// called with an object-store URL; local `file://` setups leave it `None`.
    pub async fn set_filesystem_resolver(&self, resolver: Arc<dyn CatalogFilesystemResolver>) {
        *self.fs_resolver.write().await = Some(resolver);
    }

    /// Resolve the injected `FileSystem` for an object-store catalog URL, or
    /// `None` for local paths (`file://`, bare paths) and `memory://` (which
    /// keeps its pre-existing non-resolver behavior).
    ///
    /// ANY other scheme is an object store — never enumerate schemes here:
    /// the old `s3://|gs://|az://` allowlist let the documented aliases
    /// (`adls://`, `abfs://`, `azure://`, `gcs://`) fall through to the
    /// local-path branch and silently stage catalog metadata in a temp cache
    /// (TD-OBJSTORE-1, #960).
    async fn resolve_object_store_fs(
        &self,
        storage_url: &str,
    ) -> Result<Option<Arc<dyn FileSystem>>> {
        let is_object_store = storage_url.contains("://")
            && !storage_url.starts_with("file://")
            && !storage_url.starts_with("memory://");
        if !is_object_store {
            return Ok(None);
        }
        let resolver = self.fs_resolver.read().await;
        let resolver = resolver.as_ref().ok_or_else(|| {
            anyhow::anyhow!(
                "object-store catalog URL '{storage_url}' requires a filesystem \
                 resolver -- call CatalogManager::set_filesystem_resolver at startup"
            )
        })?;
        let fs = resolver.get_filesystem(storage_url).await.map_err(|e| {
            anyhow::anyhow!("no filesystem backend for catalog url '{storage_url}': {e}")
        })?;
        Ok(Some(fs))
    }

    /// TD-110 S1: per-table, non-reentrant in-process DML operation locks.
    /// Hosted on `CatalogManager` because it is the single object shared across
    /// all per-connection `DmlService` instances (pgwire builds a fresh
    /// `DmlService` per connection), so a registry here is the one place
    /// concurrent connections actually contend.
    pub fn op_locks(&self) -> &TableOpLockRegistry {
        &self.op_locks
    }

    /// Read-modify-write one table's statistics, serialised per table.
    ///
    /// `update_statistics` replaces the whole record, so every writer that
    /// derives new statistics from the ones it reads — a DML statement adding
    /// its rows, a transaction's commit applying what its statements queued —
    /// must come through here. Two such writers that read outside this lock
    /// read the same record, and whichever writes last silently drops the
    /// other's change. A writer that replaces the record without reading it
    /// (a bulk load) takes no delta from it and does not take this lock.
    ///
    /// The lock belongs to this table alone (other tables never wait on it) and
    /// is held for the read-modify-write only: a caller computes what its data
    /// write changed *before* calling, so the lock is never held across that
    /// write. It is a leaf: nothing here takes a table op-lock or a DML lease,
    /// so a caller may hold either (a DML statement holds both).
    ///
    /// A failed read is returned and leaves the record as it was: a read that
    /// fails never turns into a write of default values. A failed write is
    /// returned too, and is not what it seems on every catalog: the system
    /// catalog applies the commit in memory and to its local WAL before it
    /// publishes, so a failed publication leaves the record changed there,
    /// ahead of the published snapshot.
    ///
    /// In this process only. A writer in another pod is not excluded by this
    /// lock; the catalog's own publication fence governs that.
    pub async fn modify_statistics<F>(
        &self,
        catalog: &Arc<dyn Catalog>,
        table_id: &TableIdentifier,
        modify: F,
    ) -> Result<()>
    where
        F: FnOnce(&mut crate::CatalogTableStatistics),
    {
        let _permit = self.statistics_locks.acquire(table_id).await?;
        let mut statistics = catalog.get_statistics(table_id).await?;
        modify(&mut statistics);
        catalog.update_statistics(table_id, statistics).await
    }

    /// Register a pre-created catalog
    pub async fn register(&self, catalog: Arc<dyn Catalog>) -> Result<()> {
        let name = catalog.name().to_string();
        info!(
            "Registering catalog: {} (type: {})",
            name,
            catalog.catalog_type()
        );

        let mut catalogs = self.catalogs.write().await;
        catalogs.insert(name.clone(), catalog);

        // Set as default if first catalog
        let mut default = self.default_catalog.write().await;
        if default.is_none() {
            *default = Some(name);
        }

        Ok(())
    }

    /// Create and register a native catalog
    pub async fn create_native_catalog(
        &self,
        name: &str,
        storage_url: &str,
    ) -> Result<Arc<dyn Catalog>> {
        use crate::native::NativeCatalogConfig;

        let config = NativeCatalogConfig {
            storage_url: storage_url.to_string(),
            ..Default::default()
        };

        // TD-CAT-1b (S0): object-store catalog URLs persist durably by routing
        // all catalog I/O through an injected `FileSystem` backend resolved
        // from the configured backends. `file://` (and bare local paths) keep
        // the local-`tokio::fs` path (`fs = None`) so the on-disk layout and
        // existing tests are byte-identical — the object-store branch only
        // *relaxes* `NativeCatalog::parse_storage_url`'s fail-closed bail, it
        // does not change the local path. A cloud scheme whose backend feature
        // isn't compiled in surfaces a clear `UnsupportedScheme` error
        // (still strictly safer than silently caching the catalog under /tmp).
        let catalog = if let Some(fs) = self.resolve_object_store_fs(storage_url).await? {
            crate::native::NativeCatalog::new_with_filesystem(
                name.to_string(),
                config,
                self.cache.clone(),
                Some(fs),
            )
            .await?
        } else {
            crate::native::NativeCatalog::new(name.to_string(), config, self.cache.clone()).await?
        };

        let catalog: Arc<dyn Catalog> = Arc::new(catalog);
        self.register(catalog.clone()).await?;
        Ok(catalog)
    }

    /// Create and register an Iceberg catalog
    pub async fn create_iceberg_catalog(
        &self,
        name: &str,
        uri: &str,
        warehouse: &str,
    ) -> Result<Arc<dyn Catalog>> {
        use crate::iceberg::IcebergCatalogConfig;

        let config = IcebergCatalogConfig {
            uri: uri.to_string(),
            warehouse: warehouse.to_string(),
            ..Default::default()
        };

        let catalog =
            crate::iceberg::IcebergCatalog::new(name.to_string(), config, self.cache.clone())
                .await?;

        let catalog: Arc<dyn Catalog> = Arc::new(catalog);
        self.register(catalog.clone()).await?;
        Ok(catalog)
    }

    /// Create and register an AWS Glue catalog
    ///
    /// Requires the `aws` feature flag to be enabled.
    ///
    /// # Arguments
    /// * `name` - Catalog name
    /// * `region` - AWS region (e.g., "us-east-1")
    /// * `catalog_id` - AWS account ID (optional, uses default account if empty)
    ///
    /// # Example
    /// ```ignore
    /// let catalog = manager.create_glue_catalog("glue", "us-east-1", "123456789012").await?;
    /// ```
    #[cfg(feature = "aws")]
    pub async fn create_glue_catalog(
        &self,
        name: &str,
        region: &str,
        catalog_id: &str,
    ) -> Result<Arc<dyn Catalog>> {
        use crate::glue::GlueCatalogConfig;

        let config = GlueCatalogConfig {
            region: region.to_string(),
            catalog_id: catalog_id.to_string(),
            ..Default::default()
        };

        let catalog =
            crate::glue::GlueCatalog::new(name.to_string(), config, self.cache.clone()).await?;

        let catalog: Arc<dyn Catalog> = Arc::new(catalog);
        self.register(catalog.clone()).await?;
        Ok(catalog)
    }

    /// Create and register an AWS Glue catalog (stub for non-AWS builds)
    #[cfg(not(feature = "aws"))]
    pub async fn create_glue_catalog(
        &self,
        _name: &str,
        _region: &str,
        _catalog_id: &str,
    ) -> Result<Arc<dyn Catalog>> {
        Err(anyhow!(
            "AWS Glue catalog requires the 'aws' feature flag. \
             Build with: cargo build --features aws"
        ))
    }

    /// Create and register a Databricks Unity catalog
    ///
    /// Requires the `unity-catalog` feature flag to be enabled.
    ///
    /// # Arguments
    /// * `name` - Catalog name
    /// * `workspace_url` - Databricks workspace URL (e.g., "https://xxx.cloud.databricks.com")
    /// * `token` - Personal access token or OAuth token
    /// * `catalog_name` - Unity catalog name within the workspace
    ///
    /// # Example
    /// ```ignore
    /// let catalog = manager.create_unity_catalog(
    ///     "unity",
    ///     "https://my-workspace.cloud.databricks.com",
    ///     "dapi123...",
    ///     "main"
    /// ).await?;
    /// ```
    #[cfg(feature = "unity-catalog")]
    pub async fn create_unity_catalog(
        &self,
        name: &str,
        workspace_url: &str,
        token: &str,
        catalog_name: &str,
    ) -> Result<Arc<dyn Catalog>> {
        use crate::unity::UnityCatalogConfig;

        let config = UnityCatalogConfig {
            workspace_url: workspace_url.to_string(),
            token: token.to_string(),
            catalog_name: catalog_name.to_string(),
            ..Default::default()
        };

        let catalog =
            crate::unity::UnityCatalog::new(name.to_string(), config, self.cache.clone()).await?;

        let catalog: Arc<dyn Catalog> = Arc::new(catalog);
        self.register(catalog.clone()).await?;
        Ok(catalog)
    }

    /// Create and register a Unity catalog (stub for non-Unity builds)
    #[cfg(not(feature = "unity-catalog"))]
    pub async fn create_unity_catalog(
        &self,
        _name: &str,
        _workspace_url: &str,
        _token: &str,
        _catalog_name: &str,
    ) -> Result<Arc<dyn Catalog>> {
        Err(anyhow!(
            "Databricks Unity catalog requires the 'unity-catalog' feature flag. \
             Build with: cargo build --features unity-catalog"
        ))
    }

    /// Create and register an Apache Polaris catalog (Iceberg REST)
    ///
    /// Requires the `polaris-catalog` feature flag to be enabled.
    ///
    /// # Arguments
    /// * `name` - Catalog name
    /// * `uri` - Polaris server URI
    /// * `warehouse` - Warehouse name
    /// * `credential` - OAuth credential (client_id:client_secret format)
    ///
    /// # Example
    /// ```ignore
    /// let catalog = manager.create_polaris_catalog(
    ///     "polaris",
    ///     "https://polaris.example.com",
    ///     "my_warehouse",
    ///     "client_id:client_secret"
    /// ).await?;
    /// ```
    #[cfg(feature = "polaris-catalog")]
    pub async fn create_polaris_catalog(
        &self,
        name: &str,
        uri: &str,
        warehouse: &str,
        credential: &str,
    ) -> Result<Arc<dyn Catalog>> {
        use crate::polaris::PolarisCatalogConfig;

        let config = PolarisCatalogConfig {
            uri: uri.to_string(),
            warehouse: warehouse.to_string(),
            credential: credential.to_string(),
            ..Default::default()
        };

        let catalog =
            crate::polaris::PolarisCatalog::new(name.to_string(), config, self.cache.clone())
                .await?;

        let catalog: Arc<dyn Catalog> = Arc::new(catalog);
        self.register(catalog.clone()).await?;
        Ok(catalog)
    }

    /// Create and register a Polaris catalog (stub for non-Polaris builds)
    #[cfg(not(feature = "polaris-catalog"))]
    pub async fn create_polaris_catalog(
        &self,
        _name: &str,
        _uri: &str,
        _warehouse: &str,
        _credential: &str,
    ) -> Result<Arc<dyn Catalog>> {
        Err(anyhow!(
            "Apache Polaris catalog requires the 'polaris-catalog' feature flag. \
             Build with: cargo build --features polaris-catalog"
        ))
    }

    /// Create and register a Delta Lake catalog
    ///
    /// Requires the `delta-lake` feature flag to be enabled.
    ///
    /// # Arguments
    /// * `name` - Catalog name
    /// * `storage_url` - Storage URL (s3://bucket/path, file:///path, etc.)
    ///
    /// # Example
    /// ```ignore
    /// let catalog = manager.create_delta_catalog(
    ///     "delta",
    ///     "s3://my-bucket/delta-tables"
    /// ).await?;
    /// ```
    #[cfg(feature = "delta-lake")]
    pub async fn create_delta_catalog(
        &self,
        name: &str,
        storage_url: &str,
    ) -> Result<Arc<dyn Catalog>> {
        use crate::delta::DeltaCatalogConfig;

        let config = DeltaCatalogConfig {
            storage_url: storage_url.to_string(),
            ..Default::default()
        };

        // Object-store URLs route all catalog I/O through the injected
        // `FileSystem` (durable); local paths keep the tokio::fs layout
        // (TD-OBJSTORE-1, #960).
        let filesystem = self.resolve_object_store_fs(storage_url).await?;
        let catalog = crate::delta::DeltaCatalog::new_with_filesystem(
            name.to_string(),
            config,
            self.cache.clone(),
            filesystem,
        )
        .await?;

        let catalog: Arc<dyn Catalog> = Arc::new(catalog);
        self.register(catalog.clone()).await?;
        Ok(catalog)
    }

    /// Create and register a Delta Lake catalog (stub for non-Delta builds)
    #[cfg(not(feature = "delta-lake"))]
    pub async fn create_delta_catalog(
        &self,
        _name: &str,
        _storage_url: &str,
    ) -> Result<Arc<dyn Catalog>> {
        Err(anyhow!(
            "Delta Lake catalog requires the 'delta-lake' feature flag. \
             Build with: cargo build --features delta-lake"
        ))
    }

    /// Create and register an OLTP catalog (PostgreSQL / Neon / Supabase / MariaDB / SQLite).
    ///
    /// The OLTP catalog stores ONLY catalog metadata — record data always stays in ProximaDB's
    /// internal engines (stacked durability mandate). Use for collections < 1 GB.
    ///
    /// Connection string formats:
    /// - `postgres://user:pw@host/db` — PostgreSQL, Neon, Supabase, CockroachDB
    /// - `mysql://user:pw@host/db` — MariaDB, MySQL, TiDB
    /// - `sqlite:///path/catalog.db` — SQLite
    ///
    /// **TD-CAT-10:** This function is gated behind `oltp-catalog` and is **not maintained**.
    #[cfg(feature = "oltp-catalog")]
    pub async fn create_oltp_catalog(
        &self,
        name: &str,
        connection_string: &str,
    ) -> Result<Arc<dyn Catalog>> {
        let config = crate::oltp::OltpCatalogConfig {
            connection_string: connection_string.to_string(),
            ..Default::default()
        };

        let catalog =
            crate::oltp::OltpCatalog::new(name.to_string(), config, self.cache.clone()).await?;

        let catalog: Arc<dyn Catalog> = Arc::new(catalog);
        self.register(catalog.clone()).await?;
        Ok(catalog)
    }

    /// Select the appropriate catalog based on estimated table size.
    ///
    /// - `size_bytes < threshold` → OLTP catalog (if registered)
    /// - `size_bytes >= threshold` → default catalog (lakehouse / native)
    pub async fn catalog_for_size(
        &self,
        size_bytes: u64,
        oltp_threshold_bytes: u64,
    ) -> Result<Arc<dyn Catalog>> {
        let oltp_candidate = if size_bytes < oltp_threshold_bytes {
            let catalogs = self.catalogs.read().await;
            catalogs
                .values()
                .find(|c| c.catalog_type().starts_with("oltp-"))
                .cloned()
        } else {
            None
        };

        if let Some(cat) = oltp_candidate {
            return Ok(cat);
        }
        self.default_catalog().await
    }

    /// Get a catalog by name
    pub async fn get_catalog(&self, name: &str) -> Result<Arc<dyn Catalog>> {
        let catalogs = self.catalogs.read().await;
        catalogs
            .get(name)
            .cloned()
            .ok_or_else(|| anyhow!("Catalog '{}' not found", name))
    }

    /// Get the default catalog
    pub async fn default_catalog(&self) -> Result<Arc<dyn Catalog>> {
        let default = self.default_catalog.read().await;
        let name = default
            .as_ref()
            .ok_or_else(|| anyhow!("No default catalog configured"))?;

        self.get_catalog(name).await
    }

    /// TD-TENANT-1 item 3: SYNC best-effort lookup of the account u32 via the
    /// default catalog's registry (no mint, no I/O) — for the request-hot
    /// `TenantStableIdResolver`. Uses `try_read` on the two backing RwLocks and
    /// returns `None` on (rare) contention — callers treat `None` as fail-closed
    /// deny (safe; the next request retries). Also `None` when no default
    /// catalog is configured or the account is unminted.
    pub fn account_id_u32_lookup(&self, account: &str) -> Option<u32> {
        let account = account.trim();
        if account.is_empty() {
            return None;
        }
        let name = self
            .default_catalog
            .try_read()
            .ok()
            .and_then(|n| n.as_ref().cloned())?;
        let catalogs = self.catalogs.try_read().ok()?;
        catalogs.get(&name)?.account_id_u32_lookup(account)
    }

    /// Mint-or-return a tenant's stable policy key in the default catalog.
    ///
    /// This is deliberately async and control-plane-only: request hot paths use
    /// [`Self::account_id_u32_lookup`], while bootstrap and ABAC provisioning
    /// call this method before publishing state keyed by the id. NativeCatalog
    /// persists its account registry sidecar; SystemCatalog commits the mapping
    /// to its canonical WAL/snapshot. Other catalog kinds return `None` and the
    /// caller must fail closed.
    pub async fn ensure_tenant_stable_id(&self, tenant: &str) -> Result<Option<u64>> {
        let tenant = tenant.trim();
        if tenant.is_empty() {
            return Ok(None);
        }
        Ok(self
            .default_catalog()
            .await?
            .account_id_u32(tenant)
            .await?
            .map(u64::from))
    }

    /// Set the default catalog
    pub async fn set_default_catalog(&self, name: &str) -> Result<()> {
        // Verify catalog exists
        let catalogs = self.catalogs.read().await;
        if !catalogs.contains_key(name) {
            return Err(anyhow!("Catalog '{}' not found", name));
        }
        drop(catalogs);

        let mut default = self.default_catalog.write().await;
        *default = Some(name.to_string());
        Ok(())
    }

    /// Every table schema in the registered catalogs that `include` selects,
    /// Every table schema alongside its owning [`crate::CatalogNamespace`]
    /// across catalogs selected by `include`, found by walking each catalog's
    /// namespace tree. Fails on the first catalog, namespace or table that
    /// cannot be read: a caller that needs the complete set (the WAL truncation
    /// floor) must refuse on that, and a best-effort caller logs it and carries on.
    pub async fn table_schemas_with_namespaces(
        &self,
        include: impl Fn(&dyn Catalog) -> bool,
    ) -> Result<Vec<(crate::CatalogNamespace, crate::CatalogTableSchema)>> {
        let catalogs: Vec<Arc<dyn Catalog>> =
            self.catalogs.read().await.values().cloned().collect();
        let mut results = Vec::new();
        for catalog in catalogs.iter().filter(|c| include(c.as_ref())) {
            let mut pending: Vec<Option<Vec<String>>> = vec![None];
            let mut seen = std::collections::HashSet::new();
            while let Some(parent) = pending.pop() {
                let namespaces = catalog
                    .list_namespaces(parent.as_deref())
                    .await
                    .map_err(|e| {
                        anyhow!("listing namespaces of catalog '{}': {e:#}", catalog.name())
                    })?;
                for namespace in namespaces {
                    if !seen.insert(namespace.levels.clone()) {
                        continue;
                    }
                    let tables = catalog.list_tables(&namespace.levels).await.map_err(|e| {
                        anyhow!(
                            "listing tables of '{}.{:?}': {e:#}",
                            catalog.name(),
                            namespace.levels
                        )
                    })?;
                    for table in tables {
                        let schema = catalog.get_table(&table).await?;
                        results.push((namespace.clone(), schema));
                    }
                    pending.push(Some(namespace.levels));
                }
            }
        }
        Ok(results)
    }

    /// Every table schema across catalogs selected by `include`, found by
    /// walking each catalog's namespace tree. Delegates to
    /// [`Self::table_schemas_with_namespaces`].
    pub async fn table_schemas(
        &self,
        include: impl Fn(&dyn Catalog) -> bool,
    ) -> Result<Vec<crate::CatalogTableSchema>> {
        self.table_schemas_with_namespaces(include)
            .await
            .map(|pairs| pairs.into_iter().map(|(_, schema)| schema).collect())
    }

    /// List all registered catalogs
    pub async fn list_catalogs(&self) -> Vec<String> {
        let catalogs = self.catalogs.read().await;
        catalogs.keys().cloned().collect()
    }

    /// Unregister a catalog
    pub async fn unregister_catalog(&self, name: &str) -> Result<bool> {
        let mut catalogs = self.catalogs.write().await;
        let removed = catalogs.remove(name).is_some();

        // Clear default if it was this catalog
        if removed {
            let mut default = self.default_catalog.write().await;
            if default.as_deref() == Some(name) {
                *default = catalogs.keys().next().cloned();
            }
        }

        Ok(removed)
    }

    /// The catalog and key that `name` stands for as written, without a look whether a
    /// table is there.
    async fn key_of(
        &self,
        name: &SqlName,
        tenant: Option<&str>,
    ) -> Result<(Arc<dyn Catalog>, TableIdentifier)> {
        let own = self.default_catalog().await?;
        let Some(first) = name.catalog() else {
            return Ok((own, name.key(tenant)));
        };
        let Ok(catalog) = self.get_catalog(first).await else {
            return Err(name.no_such_catalog().into());
        };
        let name = name.without_catalog();
        let key = if Arc::ptr_eq(&own, &catalog) {
            name.key(tenant)
        } else {
            name.foreign_key(tenant)
        };
        Ok((catalog, key))
    }

    /// Resolve a table name as written, for no tenant.
    pub async fn resolve_table(&self, name: &str) -> Result<(Arc<dyn Catalog>, TableIdentifier)> {
        self.key_of(&SqlName::parse(name)?, None).await
    }

    /// Resolve a table's name ([`SqlName`]'s text form) for `tenant`, whose schemas are
    /// apart from every other tenant's (TD-064). No or an empty tenant: a single-tenant
    /// server's internal look.
    ///
    /// The name as written wins. Where a part WITHOUT quotes names nothing, it stands for the
    /// one schema or table it names in another case ([`Part::names`]; TD-OLAP-18, gate
    /// `PROXIMADB_IDENT_CASE_FOLD`): one written without quotes in any case, and one SQL
    /// wrote with quotes only when the part is its lower case. With several such entries it
    /// stands for none.
    ///
    /// An entry under the name as written that the name does not reach, because SQL wrote
    /// that name with quotes, is [`TableNotVisible`]: it reads as a missing table, and as a
    /// name that is taken for a CREATE.
    pub async fn resolve_table_scoped(
        &self,
        name: &str,
        tenant: Option<&str>,
    ) -> Result<(Arc<dyn Catalog>, TableIdentifier)> {
        let sql_name = SqlName::parse(name)?;
        let tenant = Self::level_of_tenant(tenant)?;
        let (catalog, mut id) = self.key_of(&sql_name, tenant).await?;
        // Only `GraphCollectionService` reads and writes the graphs' own entries.
        if crate::is_internal_graph_namespace(&id.namespace) {
            return Err(TableNotVisible {
                table: name.to_string(),
            }
            .into());
        }
        if ident_case_fold_env_enabled()
            && Self::reach(catalog.as_ref(), &sql_name, &mut id).await? == Reach::Taken
        {
            return Err(TableNotVisible {
                table: name.to_string(),
            }
            .into());
        }
        // TD-COLLNAME-1: no fallback to a key outside the tenant.
        Self::ensure_visible_to(catalog.as_ref(), &id, name, tenant).await?;
        Ok((catalog, id))
    }

    /// The namespace at which `tenant`'s `schema` is, or would be made, in the default
    /// catalog: the name as written.
    pub async fn key_of_schema(
        &self,
        schema: &[Part],
        tenant: Option<&str>,
    ) -> Result<(Arc<dyn Catalog>, Vec<String>)> {
        let tenant = Self::level_of_tenant(tenant)?;
        let catalog = self.default_catalog().await?;
        let mut namespace: Vec<String> = tenant.map(str::to_string).into_iter().collect();
        namespace.extend(stored_schema(schema));
        Ok((catalog, namespace))
    }

    /// [`Self::key_of_schema`] for a schema that exists: the one `schema` stands for, by the
    /// rule of [`Self::resolve_table_scoped`]. One the name does not reach is left as a
    /// namespace that no entry has.
    pub async fn resolve_schema_scoped(
        &self,
        schema: &[Part],
        tenant: Option<&str>,
    ) -> Result<(Arc<dyn Catalog>, Vec<String>)> {
        let (catalog, mut namespace) = self.key_of_schema(schema, tenant).await?;
        if ident_case_fold_env_enabled()
            && let Some(last) = schema.last()
            && !last.quoted
        {
            Self::reach_schema(catalog.as_ref(), last, &mut namespace).await?;
        }
        Ok((catalog, namespace))
    }

    /// The tenant as level 0 of a namespace, so it must never be one of the reserved
    /// subtrees (`_operator`, `_metering`, … — `DrPathBuilder::RESERVED_SYSTEM_SEGMENTS`).
    fn level_of_tenant(tenant: Option<&str>) -> Result<Option<&str>> {
        let tenant = tenant.filter(|tenant| !tenant.is_empty());
        if let Some(tenant) = tenant {
            anyhow::ensure!(
                !tenant.starts_with('_'),
                "tenant '{tenant}' is invalid: tenant identifiers must not begin with '_' \
                 (reserved for system/control-plane catalog subtrees)"
            );
            crate::collection_keys::validate_collection_tenant(tenant)?;
        }
        Ok(tenant)
    }

    /// Make `namespace`, whose last level is `schema`, the schema that `schema` stands for:
    /// as written; else the one named by the part's lower case, as PostgreSQL reads it; else
    /// the only one the part names in another case. One the part does not reach is left as
    /// a namespace of that lower case: no entry has it, or it would have been named.
    async fn reach_schema(
        catalog: &dyn Catalog,
        schema: &Part,
        namespace: &mut Vec<String>,
    ) -> Result<()> {
        let Some((_, parent)) = namespace.split_last() else {
            return Ok(());
        };
        // Another catalog's entries do not record how SQL wrote them, and are not
        // listed under a parent: there a name is right as written, in any case.
        let own = catalog.identity_authority().is_some();
        let written = catalog.namespace_exists(namespace).await?;
        if written
            && (!another_case(schema)
                || schema.names(
                    namespace.last().map_or("", String::as_str),
                    written_without_quotes(&catalog.get_namespace(namespace).await?.properties),
                ))
        {
            return Ok(());
        }
        if own {
            let parent = (!parent.is_empty()).then_some(parent);
            let mut found: Vec<_> = catalog.list_namespaces(parent).await?;
            found.retain(|other| {
                other.levels.len() == namespace.len()
                    && other.levels.last().is_some_and(|last| {
                        schema.names(last, written_without_quotes(&other.properties))
                    })
            });
            if let [one] = found.as_slice() {
                namespace.clone_from(&one.levels);
                return Ok(());
            }
        }
        if let Some(last) = namespace.last_mut() {
            last.clone_from(&schema.text.to_ascii_lowercase());
        }
        Ok(())
    }

    /// Make `id` the entry that `name` stands for where that is not the one as written.
    /// In a missing schema nothing is listed: some catalogs answer that with an error.
    async fn reach(
        catalog: &dyn Catalog,
        name: &SqlName,
        id: &mut TableIdentifier,
    ) -> Result<Reach> {
        // The name as written is right when no part without quotes has an upper-case
        // letter; `table_exists` is a cache hit for it.
        if !name.parts().iter().any(another_case) && catalog.table_exists(id).await? {
            return Ok(Reach::There);
        }
        let own = catalog.identity_authority().is_some();
        if let Some(schema) = name.schema_part()
            && !schema.quoted
        {
            Self::reach_schema(catalog, schema, &mut id.namespace).await?;
        }
        if !catalog.namespace_exists(&id.namespace).await? {
            return Ok(Reach::Missing);
        }
        let table = name.table();
        let written = catalog.table_exists(id).await?;
        if written && (!another_case(table) || !own) {
            return Ok(Reach::There);
        }
        if written
            && table.names(
                &id.name,
                written_without_quotes(&catalog.get_table(id).await?.properties),
            )
        {
            return Ok(Reach::There);
        }
        if table.quoted {
            return Ok(Reach::Missing);
        }
        let mut found: Vec<String> = Vec::new();
        let mut listed = catalog.list_tables(&id.namespace).await?;
        // Only a table in exactly this namespace: a listing must never hand back another
        // tenant's table.
        listed.retain(|other| {
            other.namespace == id.namespace && table.text.eq_ignore_ascii_case(&other.name)
        });
        for other in listed {
            let unquoted = if own {
                written_without_quotes(&catalog.get_table(&other).await?.properties)
            } else {
                true
            };
            if table.names(&other.name, unquoted) {
                found.push(other.name.clone());
            }
        }
        // The part's lower case is the name PostgreSQL reads; else the only one it names.
        if let Some(one) = found
            .iter()
            .find(|found| *found == table.text.to_ascii_lowercase().as_str())
            .or_else(|| (found.len() == 1).then_some(&found[0]))
        {
            id.name.clone_from(one);
            return Ok(Reach::There);
        }
        Ok(if written {
            Reach::Taken
        } else {
            Reach::Missing
        })
    }

    /// A request acting as `tenant` resolves a catalog entry that records a
    /// collection only when that collection is visible to it (the
    /// `proximadb_tenant` ownership rule — the same rule every collection
    /// surface applies). Other entries surface as [`TableNotVisible`], which
    /// reads exactly like a missing table. Internal resolution (`tenant` =
    /// `None`) is not filtered.
    async fn ensure_visible_to(
        catalog: &dyn Catalog,
        id: &TableIdentifier,
        fqn: &str,
        tenant: Option<&str>,
    ) -> Result<()> {
        let Some(tenant) = tenant.filter(|tenant| !tenant.is_empty()) else {
            return Ok(());
        };
        if !catalog.table_exists(id).await? {
            return Ok(());
        }
        let schema = catalog.get_table(id).await?;
        let records_collection = schema.properties.contains_key("collection.id")
            && (schema
                .properties
                .get("asset.kind")
                .is_some_and(|kind| kind == "collection")
                || schema
                    .properties
                    .get("asset.capability.vector")
                    .is_some_and(|flag| flag == "true"));
        if records_collection
            && !proximadb_tenant::collection_entry_visible_to(
                schema.properties.get("owner").map(String::as_str),
                schema.properties.get("tags").map(String::as_str),
                Some(tenant),
            )
        {
            return Err(TableNotVisible {
                table: fqn.to_string(),
            }
            .into());
        }
        Ok(())
    }

    /// Get cache reference for direct access
    pub fn cache(&self) -> Arc<CatalogCache> {
        self.cache.clone()
    }
}

/// What a name stands for in a catalog, by [`Part::names`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reach {
    /// The entry as written, or the one the name stands for.
    There,
    /// No entry is in the way of the name.
    Missing,
    /// The entry as written is one the name does not reach.
    Taken,
}

/// Whether a part without quotes has an upper-case letter: only such a part can name
/// something else than what it spells.
fn another_case(part: &Part) -> bool {
    !part.quoted && part.text.bytes().any(|b| b.is_ascii_uppercase())
}

impl Default for CatalogManager {
    fn default() -> Self {
        Self::new()
    }
}

// TD-OLAP-18 identifier case-fold gate (write path). One shared macro now
// (the former inline mirror was byte-identical; the layering concern is
// moot since the macro lives in foundation `proximadb-config`, legal from
// every layer). Default ON; `PROXIMADB_IDENT_CASE_FOLD=0|false|off|no`
// restores case-exact resolution (see ENV_GATE_REGISTRY).
proximadb_config::env_kill_switch! {
    /// Kill-switch for identifier case folding (TD-OLAP-18); default ON.
    /// Not memoized: cold-path only, and e2e tests toggle it mid-process.
    fn ident_case_fold_env_enabled() { gate: "PROXIMADB_IDENT_CASE_FOLD", default: true }
}

// `TableIdentifier` lives in `proximadb_catalog` and is re-exported via
// `pub use self::types::*` above. The previous duplicate definition
// here shadowed the canonical type and caused the in-flight catalog
// trait migration to keep "two TableIdentifier" type-identity errors.
// Removed as part of Option B consolidation.

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        CatalogColumn, CatalogIndex, CatalogNamespace, CatalogSchemaEvolution, CatalogTableSchema,
        CatalogTableStatistics,
    };
    use proximadb_data_model::ProximaType;

    /// TD-COLLNAME-1: a tenant's table name resolves to that tenant's key and
    /// nowhere else. An entry under the unprefixed key that records the
    /// tenant's own collection is not a fallback (the server refuses to boot
    /// on such an entry until it is re-keyed); the tenant's own entry, once
    /// written, is what resolves (positive control).
    #[tokio::test]
    async fn a_tenant_name_never_falls_back_to_the_unprefixed_key() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let manager = CatalogManager::new();
        let catalog = manager
            .create_native_catalog("default", &format!("file://{}", dir.path().display()))
            .await?;
        manager.set_default_catalog("default").await?;
        let entry = |name: &str| {
            let mut schema = CatalogTableSchema::new(name).with_column(CatalogColumn::new(
                1,
                "id",
                ProximaType::Int64,
            ));
            schema
                .properties
                .insert("collection.id".to_string(), "7".to_string());
            schema
                .properties
                .insert("tags".to_string(), "tenant:acme".to_string());
            schema
        };
        let bare = TableIdentifier::new(vec!["default".to_string()], "x");
        catalog
            .create_namespace(&bare.namespace, HashMap::new())
            .await?;
        catalog.create_table(&bare, entry("x")).await?;

        let own = TableIdentifier::new(vec!["acme".to_string(), "default".to_string()], "x");
        assert!(
            manager
                .resolve_table_scoped("x", Some("a.b"))
                .await
                .is_err()
        );
        let (_, resolved) = manager.resolve_table_scoped("x", Some("acme")).await?;
        assert_eq!(
            resolved, own,
            "acme's name is acme's key, never the bare one"
        );
        assert!(!catalog.table_exists(&resolved).await?);

        catalog
            .create_namespace_for_tenant(&own.namespace, HashMap::new(), Some("acme"))
            .await?;
        catalog.create_table(&own, entry("x")).await?;
        let (_, resolved) = manager.resolve_table_scoped("x", Some("acme")).await?;
        assert_eq!(resolved, own);
        assert!(catalog.table_exists(&resolved).await?);
        Ok(())
    }

    /// `table_schemas` finds tables in nested namespaces exactly once, and
    /// `include` filters whole catalogs.
    #[tokio::test]
    async fn table_schemas_walks_nested_namespaces_of_selected_catalogs() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let manager = CatalogManager::new();
        let catalog = manager
            .create_native_catalog("local", &format!("file://{}", dir.path().display()))
            .await?;
        let outer = vec!["a".to_string()];
        let inner = vec!["a".to_string(), "b".to_string()];
        catalog.create_namespace(&outer, HashMap::new()).await?;
        catalog.create_namespace(&inner, HashMap::new()).await?;
        for (namespace, name) in [(&outer, "t1"), (&inner, "t2")] {
            catalog
                .create_table(
                    &TableIdentifier::new(namespace.clone(), name),
                    CatalogTableSchema::new(name).with_column(CatalogColumn::new(
                        1,
                        "id",
                        ProximaType::Int64,
                    )),
                )
                .await?;
        }

        let mut names: Vec<String> = manager
            .table_schemas(|_| true)
            .await?
            .into_iter()
            .map(|schema| schema.name)
            .collect();
        names.sort();
        assert_eq!(names, ["t1", "t2"], "each table once, nested included");
        assert!(
            manager
                .table_schemas(|c| c.catalog_type() != "native")
                .await?
                .is_empty(),
            "a deselected catalog is not walked"
        );
        Ok(())
    }

    /// A catalog holding the one statistics record these tests read and write.
    /// Both statistics calls yield to the runtime on their way in and out, as a
    /// backend with I/O does: a read-modify-write that is not serialised
    /// interleaves with every concurrent one.
    #[derive(Default)]
    struct StatisticsStub {
        record: parking_lot::Mutex<CatalogTableStatistics>,
        /// `get_statistics` calls that failed before reading.
        fail_reads: std::sync::atomic::AtomicBool,
    }

    fn unused<T>(what: &str) -> Result<T> {
        Err(anyhow!(
            "StatisticsStub::{what} is not exercised by these tests"
        ))
    }

    #[async_trait::async_trait]
    impl Catalog for StatisticsStub {
        fn name(&self) -> &str {
            "statistics-stub"
        }
        fn catalog_type(&self) -> &str {
            "stub"
        }
        async fn create_table_inner(
            &self,
            _identifier: &TableIdentifier,
            schema: CatalogTableSchema,
        ) -> Result<CatalogTableSchema> {
            Ok(schema)
        }
        async fn create_namespace(
            &self,
            _namespace: &[String],
            _properties: HashMap<String, String>,
        ) -> Result<CatalogNamespace> {
            unused("create_namespace")
        }
        async fn drop_namespace(&self, _namespace: &[String], _cascade: bool) -> Result<bool> {
            unused("drop_namespace")
        }
        async fn list_namespaces(
            &self,
            _parent: Option<&[String]>,
        ) -> Result<Vec<CatalogNamespace>> {
            unused("list_namespaces")
        }
        async fn namespace_exists(&self, _namespace: &[String]) -> Result<bool> {
            unused("namespace_exists")
        }
        async fn get_namespace(&self, _namespace: &[String]) -> Result<CatalogNamespace> {
            unused("get_namespace")
        }
        async fn update_namespace_properties(
            &self,
            _namespace: &[String],
            _updates: HashMap<String, String>,
            _removals: Vec<String>,
        ) -> Result<()> {
            unused("update_namespace_properties")
        }
        async fn drop_table(&self, _identifier: &TableIdentifier, _purge: bool) -> Result<bool> {
            unused("drop_table")
        }
        async fn list_tables(&self, _namespace: &[String]) -> Result<Vec<TableIdentifier>> {
            unused("list_tables")
        }
        async fn table_exists(&self, _identifier: &TableIdentifier) -> Result<bool> {
            Ok(true)
        }
        async fn get_table(&self, _identifier: &TableIdentifier) -> Result<CatalogTableSchema> {
            unused("get_table")
        }
        async fn rename_table(&self, _from: &TableIdentifier, _to: &TableIdentifier) -> Result<()> {
            unused("rename_table")
        }
        async fn evolve_schema(
            &self,
            _identifier: &TableIdentifier,
            _evolution: CatalogSchemaEvolution,
        ) -> Result<CatalogTableSchema> {
            unused("evolve_schema")
        }
        async fn get_schema_version(&self, _identifier: &TableIdentifier) -> Result<i32> {
            unused("get_schema_version")
        }
        async fn get_schema_by_version(
            &self,
            _identifier: &TableIdentifier,
            _version: i32,
        ) -> Result<CatalogTableSchema> {
            unused("get_schema_by_version")
        }
        async fn create_index(
            &self,
            _identifier: &TableIdentifier,
            _index: CatalogIndex,
        ) -> Result<CatalogIndex> {
            unused("create_index")
        }
        async fn drop_index(
            &self,
            _identifier: &TableIdentifier,
            _index_name: &str,
        ) -> Result<bool> {
            unused("drop_index")
        }
        async fn list_indexes(&self, _identifier: &TableIdentifier) -> Result<Vec<CatalogIndex>> {
            unused("list_indexes")
        }
        async fn get_statistics(
            &self,
            _identifier: &TableIdentifier,
        ) -> Result<CatalogTableStatistics> {
            tokio::task::yield_now().await;
            if self.fail_reads.load(std::sync::atomic::Ordering::SeqCst) {
                return Err(anyhow!("injected statistics read failure"));
            }
            let record = self.record.lock().clone();
            tokio::task::yield_now().await;
            Ok(record)
        }
        async fn update_statistics(
            &self,
            _identifier: &TableIdentifier,
            statistics: CatalogTableStatistics,
        ) -> Result<()> {
            tokio::task::yield_now().await;
            *self.record.lock() = statistics;
            Ok(())
        }
    }

    /// `WRITERS` concurrent read-modify-writes of one table's statistics, each
    /// adding a row: all of them land. Without the per-table lock every writer
    /// reads the same record before any of them writes (the stub yields inside
    /// its read), and the row count ends at 1.
    #[tokio::test]
    async fn concurrent_statistics_modifications_of_one_table_all_land() -> Result<()> {
        const WRITERS: u64 = 16;
        let catalog: Arc<dyn Catalog> = Arc::new(StatisticsStub::default());
        let manager = CatalogManager::new();
        let table = TableIdentifier::new(vec!["ns".to_string()], "t");

        let writes = (0..WRITERS).map(|_| {
            manager.modify_statistics(&catalog, &table, |statistics| {
                statistics.row_count += 1;
            })
        });
        for write in futures::future::join_all(writes).await {
            write?;
        }
        assert_eq!(
            catalog.get_statistics(&table).await?.row_count,
            WRITERS,
            "every concurrent read-modify-write is counted"
        );
        Ok(())
    }

    /// The lock is the table's alone. With `t`'s lock held, a write to another
    /// table completes and a write to `t` waits for it — and lands once it is
    /// released.
    #[tokio::test]
    async fn the_statistics_lock_holds_its_own_table_and_no_other() -> Result<()> {
        let catalog: Arc<dyn Catalog> = Arc::new(StatisticsStub::default());
        let manager = CatalogManager::new();
        let held = TableIdentifier::new(vec!["ns".to_string()], "held");
        let free = TableIdentifier::new(vec!["ns".to_string()], "free");

        let permit = manager.statistics_locks.acquire(&held).await?;
        manager
            .modify_statistics(&catalog, &free, |statistics| statistics.row_count = 7)
            .await?;
        assert_eq!(
            catalog.get_statistics(&free).await?.row_count,
            7,
            "another table's write is not held behind `held`'s lock"
        );
        let blocked = tokio::time::timeout(
            std::time::Duration::from_millis(100),
            manager.modify_statistics(&catalog, &held, |statistics| statistics.row_count = 1),
        )
        .await;
        assert!(blocked.is_err(), "a write to `held` waits for its lock");
        drop(permit);
        manager
            .modify_statistics(&catalog, &held, |statistics| statistics.row_count = 1)
            .await?;
        assert_eq!(catalog.get_statistics(&held).await?.row_count, 1);
        Ok(())
    }

    /// A writer whose table cannot be read writes nothing: a failed read never
    /// turns into a write of default values over the stored record.
    #[tokio::test]
    async fn a_failed_statistics_read_writes_nothing() -> Result<()> {
        let stub = Arc::new(StatisticsStub::default());
        let catalog: Arc<dyn Catalog> = stub.clone();
        let manager = CatalogManager::new();
        let table = TableIdentifier::new(vec!["ns".to_string()], "t");
        manager
            .modify_statistics(&catalog, &table, |statistics| statistics.row_count = 9)
            .await?;
        assert_eq!(catalog.get_statistics(&table).await?.row_count, 9);

        stub.fail_reads
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let error = manager
            .modify_statistics(&catalog, &table, |statistics| statistics.row_count = 0)
            .await
            .expect_err("the read failure is returned");
        assert!(
            error
                .to_string()
                .contains("injected statistics read failure"),
            "the caller sees the read failure: {error}"
        );
        // Read straight from the stub: its own read is failing by design.
        assert_eq!(
            stub.record.lock().row_count,
            9,
            "the stored record is as the successful write left it"
        );
        Ok(())
    }

    // TD-METERDIR-1 step 14: the server's tenant mode reaches every path that
    // creates a catalog row through the manager it already holds.
    #[test]
    fn a_manager_outside_a_server_boot_is_single_tenant() {
        let manager = super::CatalogManager::new();
        assert_eq!(
            manager.tenant_deployment_mode(),
            proximadb_tenant::TenantDeploymentMode::single_tenant_default()
        );
        // Nothing to resolve, and nothing refused: every request is the default tenant's.
        manager
            .require_resolved_tenant(None, "table 'orders'")
            .expect("a single-tenant server refuses nothing");
        manager
            .require_resolved_tenant(Some("acme"), "table 'orders'")
            .expect("a named tenant is never refused");
    }

    #[test]
    fn a_multi_tenant_manager_refuses_a_request_that_learned_no_tenant() {
        let manager = super::CatalogManager::new();
        assert!(
            manager.set_tenant_deployment_mode(proximadb_tenant::TenantDeploymentMode::MultiTenant)
        );
        assert!(manager.tenant_deployment_mode().is_multi_tenant());

        let refused = manager
            .require_resolved_tenant(None, "table 'orders'")
            .expect_err("no tenant resolved on a multi-tenant server");
        assert!(
            refused
                .to_string()
                .starts_with("TENANT_REQUIRED: cannot create table 'orders'"),
            "{refused}"
        );
        // A blank tenant is unscoped for `resolve_table_scoped`, so nothing resolved.
        assert!(
            manager
                .require_resolved_tenant(Some("  "), "table 't'")
                .is_err()
        );
        manager
            .require_resolved_tenant(Some("acme"), "table 'orders'")
            .expect("a named tenant is never refused");
    }

    #[test]
    fn the_tenant_mode_is_published_once() {
        let manager = super::CatalogManager::new();
        assert!(
            manager.set_tenant_deployment_mode(proximadb_tenant::TenantDeploymentMode::MultiTenant)
        );
        // A second, different answer is dropped: the first one stands.
        assert!(!manager.set_tenant_deployment_mode(
            proximadb_tenant::TenantDeploymentMode::single_tenant_default()
        ));
        assert!(manager.tenant_deployment_mode().is_multi_tenant());
    }

    #[tokio::test]
    async fn resolve_table_scoped_rejects_internal_graph_collections_namespace() {
        let tmp = tempfile::tempdir().unwrap();
        let manager = super::CatalogManager::new();
        let catalog = Arc::new(
            crate::native::NativeCatalog::new(
                "default".to_string(),
                crate::native::NativeCatalogConfig {
                    storage_url: format!("file://{}", tmp.path().display()),
                    ..Default::default()
                },
                Arc::new(crate::cache::CatalogCache::default_cache()),
            )
            .await
            .unwrap(),
        );
        manager.register(catalog.clone()).await.unwrap();
        manager.set_default_catalog("default").await.unwrap();

        let graph_ns = vec![
            "acme".to_string(),
            crate::GRAPH_COLLECTIONS_NAMESPACE.to_string(),
        ];
        catalog
            .create_namespace(&graph_ns, HashMap::new())
            .await
            .unwrap();
        let tid = TableIdentifier::new(graph_ns, "social");
        let schema = CatalogTableSchema::new("social").with_column(
            crate::CatalogColumn::new(1, "id", proximadb_data_model::ProximaType::String)
                .nullable(false),
        );
        catalog.create_table(&tid, schema).await.unwrap();

        for (fqn, tenant) in [
            ("__graph_collections.social", Some("acme")),
            ("default.__graph_collections.social", Some("acme")),
            ("default.acme.__graph_collections.social", Some("acme")),
            ("__graph_collections.social", None),
            ("__GRAPH_COLLECTIONS.social", Some("acme")),
        ] {
            let err = manager
                .resolve_table_scoped(fqn, tenant)
                .await
                .err()
                .expect("internal __graph_collections must not resolve via SQL/DML");
            assert!(
                err.downcast_ref::<super::TableNotVisible>().is_some(),
                "fqn={fqn} tenant={tenant:?}: expected TableNotVisible, got {err:?}"
            );
        }
    }
}
