//! Root-side [`CatalogFilesystemResolver`] impl.
//!
//! `CatalogManager` now lives in `proximadb-catalog` and resolves object-store
//! catalog URLs (s3://, gs://, az://) through the injected
//! [`CatalogFilesystemResolver`] port. This file is the root half of that
//! dependency inversion: a lazily-initialized wrapper around the root
//! [`FilesystemFactory`]. The factory is created on first use (never for
//! local-only setups), preserving the original lazy-create behavior, and stays
//! out of the catalog crate so there is no catalog→storage up-edge.
//!
//! ADR-100 D3 (catalog root): this is also where the catalog's filesystem gets
//! its owner scope. The catalog's own files are the server's, so a change to
//! one is operator work whichever request caused it; the catalog crate cannot
//! say so (it does not depend on the trace crate), but it asks THIS resolver
//! for its filesystem, so the scope is added here and the catalog stays
//! unaware. No layering edge is added: the decorator uses the filesystem
//! types, the catalog crate's own key predicate and the trace crate, all
//! already dependencies of the root crate.

use std::pin::Pin;
use std::sync::Arc;

use anyhow::Result;
use async_trait::async_trait;
use proximadb_catalog::CatalogFilesystemResolver;
use proximadb_storage_filesystem_types::{
    FileOptions, FileSystem, FsResult, PinnedRange, TempStrategy, read_ranges_plan,
};
use tokio::sync::OnceCell;

use crate::storage::persistence::filesystem::FilesystemFactory;

/// ADR-100 D3: the operator-line `reason` of a change to the catalog's own
/// files (see [`CatalogRootScopeFilesystem`]).
pub const CATALOG_ROOT_OPERATOR_REASON: &str = "catalog_root";

/// Lazily-initialized filesystem resolver backed by the root [`FilesystemFactory`].
///
/// The factory is constructed once, on the first object-store catalog URL
/// resolution; local-only deployments never construct it.
pub struct LazyFilesystemResolver {
    factory: OnceCell<FilesystemFactory>,
}

impl LazyFilesystemResolver {
    /// Create a resolver that will build the [`FilesystemFactory`] on first use.
    pub fn new() -> Self {
        Self {
            factory: OnceCell::new(),
        }
    }

    /// Test-only: a resolver over a factory the test configured itself.
    #[cfg(test)]
    pub(crate) fn with_factory(factory: FilesystemFactory) -> Self {
        Self {
            factory: OnceCell::from(factory),
        }
    }
}

impl Default for LazyFilesystemResolver {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl CatalogFilesystemResolver for LazyFilesystemResolver {
    async fn get_filesystem(&self, url: &str) -> Result<Arc<dyn FileSystem>> {
        let factory = self
            .factory
            .get_or_try_init(|| async { FilesystemFactory::create_default().await })
            .await?;
        let filesystem = factory.get_filesystem(url).map_err(anyhow::Error::from)?;
        Ok(Arc::new(CatalogRootScopeFilesystem::new(url, filesystem)))
    }
}

/// ADR-100 D3: the catalog's filesystem with an owner for its own files.
///
/// The native catalog addresses one base — its storage URL — as `{base}/{key}`.
/// A key under `_syscat/` or `metadata/` is the server's own record (the
/// object index, the identity high-water mark, the namespace index: the
/// inverse of the catalog crate's key builders, `is_native_catalog_key`). A
/// change to one — a write, a create-only write, a string write, a copy (with
/// or without options) or move into it, a delete, a compare-and-swap — runs in
/// the operator scope
/// [`CATALOG_ROOT_OPERATOR_REASON`], whatever scope the caller carries: the
/// catalog root commit serves no collection. A tenant's own row (`{tenant}/…`)
/// is not touched: it keeps the caller's scope, and a tenant's DDL stays that
/// tenant's bill. Reads are not touched either — a read of a catalog key on a
/// request path was caused by that request's tenant, who keeps it; on a boot
/// it is the boot's.
///
/// Tenant catalog shards (`data/{tenant}/_syscat/shard/…`) are written by the
/// snapshot store under a tenant base, never through this resolver's single
/// catalog base, so the `_syscat` test cannot catch one.
#[derive(Debug)]
pub struct CatalogRootScopeFilesystem {
    inner: Arc<dyn FileSystem>,
    /// The catalog's storage URL, without a trailing slash.
    base: String,
}

impl CatalogRootScopeFilesystem {
    /// Wrap `inner`, which serves the catalog stored at `storage_url`.
    pub fn new(storage_url: &str, inner: Arc<dyn FileSystem>) -> Self {
        Self {
            inner,
            base: storage_url.trim_end_matches('/').to_string(),
        }
    }

    /// Whether `path` is one of the catalog's own keys: `_syscat/…` or
    /// `metadata/…` under the catalog's storage URL.
    fn is_catalog_root_key(&self, path: &str) -> bool {
        path.strip_prefix(self.base.as_str())
            .and_then(|rest| rest.strip_prefix('/'))
            .is_some_and(proximadb_catalog::native::is_native_catalog_key)
    }

    /// Run a change to `path` under the catalog-root operator scope when it is
    /// one of the catalog's own keys, otherwise as the caller's scope.
    fn mutate<'a, F>(
        &'a self,
        path: &'a str,
        work: F,
    ) -> Pin<Box<dyn std::future::Future<Output = F::Output> + Send + 'a>>
    where
        F: std::future::Future + Send + 'a,
    {
        if self.is_catalog_root_key(path) {
            Box::pin(crate::observability::io_trace::instrument_operator(
                CATALOG_ROOT_OPERATOR_REASON,
                "bg:catalog_root",
                work,
            ))
        } else {
            Box::pin(work)
        }
    }
}

proximadb_storage_filesystem_types::forward_filesystem_impl! {
    impl FileSystem for CatalogRootScopeFilesystem => inner;
    forward [
        as_any, filesystem_type, supports_mmap, range_coalesce_policy,
        supports_bounded_local_file_write, supports_append, supports_conditional_replace,
        read_ranges, get_mmap, exists, metadata, list, create_dir, create_dir_all,
        sync_file, sync_data, sync, open_file,
    ];
    {
        async fn read(&self, path: &str) -> FsResult<Vec<u8>> {
            self.inner.read(path).await
        }

        async fn read_range(&self, path: &str, offset: u64, length: u64) -> FsResult<Vec<u8>> {
            self.inner.read_range(path, offset, length).await
        }

        async fn read_pinned_range(&self, request: PinnedRange<'_>) -> FsResult<bytes::Bytes> {
            self.inner.read_pinned_range(request).await
        }

        async fn write(&self, path: &str, data: &[u8], options: Option<FileOptions>) -> FsResult<()> {
            self.mutate(path, self.inner.write(path, data, options)).await
        }

        async fn publish_immutable_file(&self, path: &str, data: &[u8]) -> FsResult<()> {
            self.mutate(path, self.inner.publish_immutable_file(path, data))
                .await
        }

        async fn write_local_file(
            &self,
            path: &str,
            local_path: &std::path::Path,
            options: Option<FileOptions>,
        ) -> FsResult<u64> {
            self.mutate(path, self.inner.write_local_file(path, local_path, options))
                .await
        }

        async fn write_if_absent(
            &self,
            path: &str,
            data: &[u8],
            options: Option<FileOptions>,
        ) -> FsResult<()> {
            self.mutate(path, self.inner.write_if_absent(path, data, options))
                .await
        }

        async fn append(&self, path: &str, data: &[u8]) -> FsResult<()> {
            self.mutate(path, self.inner.append(path, data)).await
        }

        async fn compare_exchange(
            &self,
            path: &str,
            expected: Option<&[u8]>,
            replacement: &[u8],
            guards: &[(&str, Option<&[u8]>)],
        ) -> FsResult<bool> {
            self.mutate(
                path,
                self.inner
                    .compare_exchange(path, expected, replacement, guards),
            )
            .await
        }

        async fn delete(&self, path: &str) -> FsResult<()> {
            self.mutate(path, self.inner.delete(path)).await
        }

        async fn copy(&self, from: &str, to: &str) -> FsResult<()> {
            self.mutate(to, self.inner.copy(from, to)).await
        }

        async fn move_file(&self, from: &str, to: &str) -> FsResult<()> {
            self.mutate(to, self.inner.move_file(from, to)).await
        }

        async fn write_atomic(
            &self,
            final_path: &str,
            data: &[u8],
            options: Option<FileOptions>,
        ) -> FsResult<()> {
            self.mutate(final_path, self.inner.write_atomic(final_path, data, options))
                .await
        }

        async fn remove_dir_all(&self, path: &str) -> FsResult<()> {
            self.mutate(path, self.inner.remove_dir_all(path)).await
        }

        async fn copy_with_options(
            &self,
            from: &str,
            to: &str,
            options: Option<FileOptions>,
        ) -> FsResult<()> {
            self.mutate(to, self.inner.copy_with_options(from, to, options))
                .await
        }

        async fn write_string(
            &self,
            path: &str,
            content: &str,
            options: Option<FileOptions>,
        ) -> FsResult<()> {
            self.mutate(path, self.inner.write_string(path, content, options))
                .await
        }

        async fn read_ranges_prefetch(
            &self,
            path: &str,
            ranges: Vec<std::ops::Range<u64>>,
        ) -> FsResult<Vec<Vec<u8>>> {
            self.inner.read_ranges_prefetch(path, ranges).await
        }

        async fn read_to_string(&self, path: &str) -> FsResult<String> {
            self.inner.read_to_string(path).await
        }

        fn supports_atomic_writes(&self) -> bool {
            self.inner.supports_atomic_writes()
        }

        fn generate_temp_path(&self, final_path: &str, strategy: &TempStrategy) -> FsResult<String> {
            self.inner.generate_temp_path(final_path, strategy)
        }

        fn plan_read_ranges(
            &self,
            ranges: &[std::ops::Range<u64>],
        ) -> FsResult<read_ranges_plan::RangePlan> {
            self.inner.plan_read_ranges(ranges)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::observability::io_trace::with_collection_scope;
    use crate::storage::persistence::filesystem::test_object_store::TestObjectStore;

    /// ADR-100 D3 (catalog root): a change to one of the catalog's own keys is
    /// the operator's, whichever tenant's request caused it; a tenant's own
    /// row and every read keep the caller's scope. Observed at the I/O
    /// boundary, through the resolver the catalog is handed at boot.
    #[tokio::test]
    async fn the_catalogs_own_changes_are_the_operators_and_reads_stay_with_the_caller() {
        let store = TestObjectStore::new();
        let mut factory = FilesystemFactory::create_default().await.expect("factory");
        factory.register_test_backend("s3", store.clone());
        let resolver = LazyFilesystemResolver::with_factory(factory);
        let filesystem = resolver
            .get_filesystem("s3://cat-meter/catalog/")
            .await
            .expect("the catalog's filesystem");
        let key = |suffix: &str| format!("s3://cat-meter/catalog/{suffix}");
        let index = key("_syscat/index.json");
        let namespaces = key("metadata/namespaces.json");
        let tenant_row = key("acme/ns/orders.json");
        let object_file = key("_syscat/objects/1.json");
        let old_table = key("metadata/tables/old.json");
        // A read needs the object to exist (the test store records a hit only),
        // and so does a delete (a missing key is an error).
        for seeded in [&object_file, &old_table] {
            store
                .write(seeded, b"{}", None)
                .await
                .expect("seed a catalog object");
        }

        with_collection_scope(Some("requesting-tenant"), "bg:ddl", async {
            filesystem
                .write(&index, b"{}", None)
                .await
                .expect("index write");
            filesystem
                .write(&namespaces, b"{}", None)
                .await
                .expect("namespace index write");
            filesystem
                .write(&tenant_row, b"{}", None)
                .await
                .expect("tenant row");
            filesystem.read(&object_file).await.expect("object read");
            let copied_away = key("acme/ns/copied.json");
            filesystem
                .copy_with_options(&object_file, &copied_away, None)
                .await
                .expect("copy into a tenant row");
            // A copy INTO the catalog is one request shape under the copy's
            // destination scope, so it reads its source under it too: use a
            // source the tenant-row assertion below does not look at.
            let source_row = key("acme/ns/source.json");
            filesystem
                .write(&source_row, b"{}", None)
                .await
                .expect("source row");
            let copied_in = key("_syscat/objects/2.json");
            filesystem
                .copy_with_options(&source_row, &copied_in, None)
                .await
                .expect("copy into the catalog");
            filesystem
                .read_to_string(&object_file)
                .await
                .expect("string read");
            filesystem.delete(&old_table).await.expect("delete");
        })
        .await;

        // The LAST request on a key: the object file was seeded before the scope.
        let owner_of = |path: &str| {
            store
                .requests()
                .iter()
                .filter(|request| request.path == path)
                .last()
                .and_then(|request| request.owner.clone())
        };
        let operator = Some((
            "_operator".to_string(),
            CATALOG_ROOT_OPERATOR_REASON.to_string(),
        ));
        let tenant = Some(("requesting-tenant".to_string(), String::new()));
        assert_eq!(owner_of(&index), operator, "the catalog's own write");
        assert_eq!(owner_of(&namespaces), operator, "the catalog's own write");
        assert_eq!(
            owner_of(&tenant_row),
            tenant,
            "a tenant's row is the tenant's"
        );
        assert_eq!(
            owner_of(&object_file),
            tenant,
            "a read stays with the caller"
        );
        assert_eq!(
            owner_of(&old_table),
            operator,
            "a delete of the catalog's own file"
        );
        assert_eq!(
            owner_of(&key("acme/ns/copied.json")),
            tenant,
            "a copy into a tenant row is the tenant's"
        );
        assert_eq!(
            owner_of(&key("_syscat/objects/2.json")),
            operator,
            "a copy into the catalog is the operator's"
        );
    }

    /// ADR-100 D3 (catalog root): the predicate is the catalog crate's own key
    /// rule, under the catalog's base and nowhere else.
    #[test]
    fn only_the_catalogs_own_keys_under_its_base_are_root_keys() {
        let filesystem = CatalogRootScopeFilesystem::new(
            "s3://bucket/catalog/",
            crate::storage::persistence::filesystem::test_object_store::TestObjectStore::new(),
        );
        for root in [
            "s3://bucket/catalog/_syscat",
            "s3://bucket/catalog/_syscat/objects/1.json",
            "s3://bucket/catalog/metadata/namespaces.json",
            "s3://bucket/catalog/metadata/tables/default/orders.json",
        ] {
            assert!(filesystem.is_catalog_root_key(root), "{root}");
        }
        for not_root in [
            "s3://bucket/catalog",
            "s3://bucket/catalog/acme/ns/orders.json",
            // A tenant shard under another base: a tenant's, not the catalog root's.
            "s3://bucket/data/acme/_syscat/shard/v1.manifest",
            "s3://bucket/_syscat/index.json",
            "s3://bucket/catalog/_syscatalog/x",
        ] {
            assert!(!filesystem.is_catalog_root_key(not_root), "{not_root}");
        }
    }
}
