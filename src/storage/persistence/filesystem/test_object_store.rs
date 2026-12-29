//! Test-only in-memory object store behind the `FileSystem` trait.
//!
//! The default build registers only the `file` backend (the cloud backends
//! are feature-gated and configured from the environment), so code that must
//! target `s3://` cannot run in a unit test against a real backend. Registered
//! with [`super::FilesystemFactory::register_test_backend`], this stand-in
//! models the two properties a flush depends on and nothing else:
//!
//! - an object becomes visible only once its upload completes, as with a
//!   multipart upload or a single PUT;
//! - every provider-style request (PUT, GET, ranged GET, HEAD, LIST, DELETE)
//!   is recorded with its byte count, so a test asserts on requests rather
//!   than only on outcomes.
//!
//! Objects are keyed by the full URL, which is how the factory hands a cloud
//! path to its backend (TD-FLUSH-6: cloud URLs pass through verbatim). This is
//! a stand-in for the request surface, not a model of any provider's wire
//! behaviour: it says nothing about how many HTTP requests a real multipart
//! upload issues.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use object_store::ObjectStoreExt as _;
use proximadb_storage_filesystem_types::{
    DirEntry, FileOptions, FileSystem, FilesystemError, FilesystemFile, FsFileMetadata, FsResult,
    PinnedRange,
};

/// One provider-style request, as a test asserts on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RequestKind {
    /// A completed object write, with the bytes stored.
    Put,
    /// A whole-object read, with the bytes returned.
    Get,
    /// A ranged read, with the bytes returned.
    RangeGet,
    /// A metadata or existence probe.
    Head,
    /// A prefix listing.
    List,
    /// A delete of a key or a prefix.
    Delete,
    /// An upload that failed before it completed, so stored nothing.
    FailedUpload,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Request {
    pub kind: RequestKind,
    pub path: String,
    pub bytes: u64,
    /// ADR-100. The owner visible to a connector at this exact I/O boundary.
    /// A missing or bare (non-emitting) trace is deliberately distinguishable.
    pub owner: Option<(String, String)>,
}

impl Request {
    fn new(kind: RequestKind, path: &str, bytes: u64) -> Self {
        Self {
            kind,
            path: path.to_string(),
            bytes,
            owner: current_owner_probe(),
        }
    }
}

#[derive(Default)]
struct State {
    objects: BTreeMap<String, Vec<u8>>,
    ledger: Vec<Request>,
}

/// What another writer does while a LIST's answer is on its way back.
type AfterList = Box<dyn FnOnce() -> futures::future::BoxFuture<'static, ()> + Send>;

pub(crate) struct TestObjectStore {
    state: Mutex<State>,
    after_lists: Mutex<std::collections::VecDeque<AfterList>>,
    /// A whole-object read of a key with this suffix never answers.
    hanging_read: Mutex<Option<&'static str>>,
    upload_count: AtomicUsize,
    failing_upload: AtomicUsize,
    fail_next_write: std::sync::atomic::AtomicBool,
}

impl TestObjectStore {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(State::default()),
            after_lists: Default::default(),
            hanging_read: Default::default(),
            upload_count: AtomicUsize::new(0),
            failing_upload: AtomicUsize::new(0),
            fail_next_write: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// Every recorded request, in order.
    pub(crate) fn requests(&self) -> Vec<Request> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ledger
            .clone()
    }

    /// The bytes stored at `url`, if the object exists.
    pub(crate) fn object(&self, url: &str) -> Option<Vec<u8>> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .objects
            .get(url)
            .cloned()
    }

    /// Keys that begin with `prefix`, sorted.
    pub(crate) fn keys_under(&self, prefix: &str) -> Vec<String> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .objects
            .range(prefix.to_string()..)
            .take_while(|(key, _)| key.starts_with(prefix))
            .map(|(key, _)| key.clone())
            .collect()
    }

    /// Store an object as another writer would: no request is recorded.
    pub(crate) fn put_unrecorded(&self, url: &str, data: Vec<u8>) {
        self.state().objects.insert(url.to_string(), data);
    }

    /// Run `action` after the next LIST has read the store and before its caller
    /// gets the answer. Each call queues one action for one LIST.
    pub(crate) fn after_next_list<F>(&self, action: impl FnOnce() -> F + Send + 'static)
    where
        F: std::future::Future<Output = ()> + Send + 'static,
    {
        self.after_lists
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push_back(Box::new(move || Box::pin(action())));
    }

    /// Never answer a whole-object read of a key that ends with `suffix`.
    pub(crate) fn hang_reads_of(&self, suffix: &'static str) {
        *self
            .hanging_read
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(suffix);
    }

    /// Reject one numbered bounded upload before any bytes become visible.
    pub(crate) fn fail_upload_number(&self, number: usize) {
        self.failing_upload.store(number, Ordering::SeqCst);
    }

    /// Reject the next single-request `write` or `write_if_absent` before any bytes become visible.
    pub(crate) fn fail_next_write(&self) {
        self.fail_next_write.store(true, Ordering::SeqCst);
    }

    fn injected_write_failure(&self, path: &str) -> FsResult<()> {
        if self.fail_next_write.swap(false, Ordering::SeqCst) {
            self.record(RequestKind::FailedUpload, path, 0);
            return Err(FilesystemError::Network(format!(
                "test object store: write of {path} failed before it completed"
            )));
        }
        Ok(())
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn record(&self, kind: RequestKind, path: &str, bytes: u64) {
        self.state().ledger.push(Request::new(kind, path, bytes));
    }
}

fn unsupported<T>(what: &str) -> FsResult<T> {
    Err(FilesystemError::InvalidOperation(format!(
        "test object store does not support {what}"
    )))
}

/// `FileSystem` requires `Debug`; the upload hook cannot derive it.
impl std::fmt::Debug for TestObjectStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TestObjectStore").finish_non_exhaustive()
    }
}

fn not_found(path: &str) -> FilesystemError {
    FilesystemError::NotFound(path.to_string())
}

#[async_trait]
impl FileSystem for TestObjectStore {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn filesystem_type(&self) -> &'static str {
        "test-object-store"
    }

    fn supports_bounded_local_file_write(&self) -> bool {
        true
    }

    async fn read(&self, path: &str) -> FsResult<Vec<u8>> {
        let hanging = *self
            .hanging_read
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if hanging.is_some_and(|suffix| path.ends_with(suffix)) {
            std::future::pending::<()>().await;
        }
        let data = self
            .state()
            .objects
            .get(path)
            .cloned()
            .ok_or_else(|| not_found(path))?;
        self.record(RequestKind::Get, path, data.len() as u64);
        Ok(data)
    }

    async fn read_range(&self, path: &str, offset: u64, length: u64) -> FsResult<Vec<u8>> {
        let data = self
            .state()
            .objects
            .get(path)
            .cloned()
            .ok_or_else(|| not_found(path))?;
        let start = (offset as usize).min(data.len());
        let end = offset.saturating_add(length).min(data.len() as u64) as usize;
        let slice = data[start..end].to_vec();
        self.record(RequestKind::RangeGet, path, slice.len() as u64);
        Ok(slice)
    }

    async fn write(&self, path: &str, data: &[u8], _options: Option<FileOptions>) -> FsResult<()> {
        self.injected_write_failure(path)?;
        let bytes = data.len() as u64;
        self.state().objects.insert(path.to_string(), data.to_vec());
        self.record(RequestKind::Put, path, bytes);
        Ok(())
    }

    async fn write_local_file(
        &self,
        path: &str,
        local_path: &std::path::Path,
        _options: Option<FileOptions>,
    ) -> FsResult<u64> {
        let sequence = self.upload_count.fetch_add(1, Ordering::SeqCst) + 1;
        if sequence == self.failing_upload.load(Ordering::SeqCst) {
            self.record(RequestKind::FailedUpload, path, 0);
            return Err(FilesystemError::Network(format!(
                "test object store: upload of {path} failed before it completed"
            )));
        }
        let data = tokio::fs::read(local_path).await?;
        let bytes = data.len() as u64;
        self.state().objects.insert(path.to_string(), data);
        self.record(RequestKind::Put, path, bytes);
        Ok(bytes)
    }

    async fn write_if_absent(
        &self,
        path: &str,
        data: &[u8],
        _options: Option<FileOptions>,
    ) -> FsResult<()> {
        self.injected_write_failure(path)?;
        let mut state = self.state();
        if state.objects.contains_key(path) {
            return Err(FilesystemError::AlreadyExists(path.to_string()));
        }
        state.objects.insert(path.to_string(), data.to_vec());
        state
            .ledger
            .push(Request::new(RequestKind::Put, path, data.len() as u64));
        Ok(())
    }

    async fn append(&self, _path: &str, _data: &[u8]) -> FsResult<()> {
        unsupported("append")
    }

    async fn delete(&self, path: &str) -> FsResult<()> {
        let mut state = self.state();
        // The provider sees the request whether or not the key exists.
        state
            .ledger
            .push(Request::new(RequestKind::Delete, path, 0));
        // A key, or every key under a prefix (what the coordinator's staging
        // cleanup deletes).
        let removed = state.objects.remove(path).is_some();
        let prefix = format!("{}/", path.trim_end_matches('/'));
        let prefix_keys: Vec<String> = state
            .objects
            .range(prefix.clone()..)
            .take_while(|(key, _)| key.starts_with(&prefix))
            .map(|(key, _)| key.clone())
            .collect();
        for key in &prefix_keys {
            state.objects.remove(key);
        }
        if !removed && prefix_keys.is_empty() {
            return Err(not_found(path));
        }
        Ok(())
    }

    async fn exists(&self, path: &str) -> FsResult<bool> {
        self.record(RequestKind::Head, path, 0);
        Ok(self.state().objects.contains_key(path))
    }

    async fn metadata(&self, path: &str) -> FsResult<FsFileMetadata> {
        let size = self
            .state()
            .objects
            .get(path)
            .map(Vec::len)
            .ok_or_else(|| not_found(path))? as u64;
        self.record(RequestKind::Head, path, 0);
        Ok(FsFileMetadata {
            path: path.to_string(),
            size,
            is_directory: false,
            ..Default::default()
        })
    }

    /// Direct children of the prefix, as a delimited object-store listing
    /// returns them.
    async fn list(&self, path: &str) -> FsResult<Vec<DirEntry>> {
        let prefix = format!("{}/", path.trim_end_matches('/'));
        let mut entries = Vec::new();
        {
            let mut state = self.state();
            for (key, data) in state
                .objects
                .range(prefix.clone()..)
                .take_while(|(key, _)| key.starts_with(&prefix))
            {
                let name = &key[prefix.len()..];
                if name.contains('/') {
                    continue;
                }
                entries.push(DirEntry {
                    name: name.to_string(),
                    metadata: FsFileMetadata {
                        path: key.clone(),
                        size: data.len() as u64,
                        is_directory: false,
                        ..Default::default()
                    },
                    url: key.clone(),
                });
            }
            state.ledger.push(Request::new(RequestKind::List, path, 0));
        }
        let action = self
            .after_lists
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop_front();
        if let Some(action) = action {
            action().await;
        }
        Ok(entries)
    }

    /// Object stores have no directories to create.
    async fn create_dir(&self, _path: &str) -> FsResult<()> {
        Ok(())
    }

    async fn create_dir_all(&self, _path: &str) -> FsResult<()> {
        Ok(())
    }

    async fn sync(&self) -> FsResult<()> {
        Ok(())
    }

    async fn open_file(&self, _path: &str, _create: bool) -> FsResult<Box<dyn FilesystemFile>> {
        unsupported("open_file")
    }
}

/// ADR-100 test support: put the owner recorder over the factory's `file`
/// backend and return it, for a test that compacts real PAX segments on a
/// local filesystem and wants the owner each of its requests would carry.
/// The backend is built at once, so the recorder is handed back here.
pub(crate) fn record_local_backend(
    factory: &mut super::FilesystemFactory,
) -> Arc<OwnerRecordingFileSystem> {
    let installed: Arc<Mutex<Option<Arc<OwnerRecordingFileSystem>>>> = Default::default();
    let sink = installed.clone();
    factory.wrap_test_backend("file", move |inner| {
        let recorder = OwnerRecordingFileSystem::new(inner);
        *sink.lock().unwrap_or_else(|p| p.into_inner()) = Some(recorder.clone());
        recorder as Arc<dyn FileSystem>
    });
    installed
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone()
        .expect("the file backend was wrapped")
}

/// ADR-100 test double: the owner a metered connector would attribute a request
/// to at this exact I/O boundary — the probe of [`Request::owner`] and of the
/// sink's `capture`: a billing scope that owns nothing reads as `None`.
pub(crate) fn current_owner_probe() -> Option<(String, String)> {
    crate::observability::io_trace::current_handle()
        .filter(|trace| trace.is_billing_scope() && trace.provider_owner().is_some())
        .map(|trace| {
            let tenant = trace.tenant();
            let (id, reason) = crate::metrics::consumption_metrics::provider_scope_labels(
                tenant.as_deref(),
                trace.operator_reason(),
            );
            (id.to_string(), reason.to_string())
        })
}

/// ADR-100 test double: a transparent `FileSystem` decorator that records
/// [`current_owner_probe`] at every I/O call and forwards everything to the
/// filesystem it wraps. For a test that needs a REAL local filesystem (a
/// compaction of real PAX segments) and still wants the owner each request
/// would carry. Install with
/// [`super::FilesystemFactory::wrap_test_backend`] under `file`.
#[derive(Debug)]
pub(crate) struct OwnerRecordingFileSystem {
    inner: Arc<dyn FileSystem>,
    owners: Mutex<Vec<Option<(String, String)>>>,
    calls: Mutex<Vec<String>>,
}

impl OwnerRecordingFileSystem {
    pub(crate) fn new(inner: Arc<dyn FileSystem>) -> Arc<Self> {
        Arc::new(Self {
            inner,
            owners: Mutex::new(Vec::new()),
            calls: Mutex::new(Vec::new()),
        })
    }

    /// The owners recorded so far, oldest first, and forgets them: what a test
    /// records before this point (seeding writes, a constructor's I/O) is not
    /// part of what it measures.
    pub(crate) fn take(&self) -> Vec<Option<(String, String)>> {
        *self.calls.lock().unwrap_or_else(|p| p.into_inner()) = Vec::new();
        std::mem::take(&mut *self.owners.lock().unwrap_or_else(|p| p.into_inner()))
    }

    /// The calls recorded so far (see [`Self::take_calls`]), without forgetting them.
    pub(crate) fn calls(&self) -> Vec<String> {
        self.calls.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// Every recorded call as `<operation> <path> -> <owner or NONE>`, oldest
    /// first, for a test's failure message.
    pub(crate) fn take_calls(&self) -> Vec<String> {
        std::mem::take(&mut *self.calls.lock().unwrap_or_else(|p| p.into_inner()))
    }

    fn record(&self, operation: &str, path: &str) {
        let owner = current_owner_probe();
        let call = format!(
            "{operation} {path} -> {}",
            match &owner {
                Some((tenant, reason)) if reason.is_empty() => tenant.clone(),
                Some((tenant, reason)) => format!("{tenant}/{reason}"),
                None => "NONE".to_string(),
            }
        );
        self.owners
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(owner);
        self.calls
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(call);
    }
}

proximadb_storage_filesystem_types::forward_filesystem_impl! {
    impl FileSystem for OwnerRecordingFileSystem => inner;
    forward [
        as_any, filesystem_type, supports_mmap, range_coalesce_policy,
        supports_bounded_local_file_write, supports_append, supports_conditional_replace,
        get_mmap, create_dir, create_dir_all, sync_file, sync_data, sync, open_file,
    ];
    {
        async fn read(&self, path: &str) -> FsResult<Vec<u8>> {
            self.record("read", path);
            self.inner.read(path).await
        }

        async fn read_range(&self, path: &str, offset: u64, length: u64) -> FsResult<Vec<u8>> {
            self.record("read_range", path);
            self.inner.read_range(path, offset, length).await
        }

        async fn read_ranges(
            &self,
            path: &str,
            ranges: Vec<std::ops::Range<u64>>,
        ) -> FsResult<Vec<Vec<u8>>> {
            self.record("read_ranges", path);
            self.inner.read_ranges(path, ranges).await
        }

        async fn read_ranges_prefetch(
            &self,
            path: &str,
            ranges: Vec<std::ops::Range<u64>>,
        ) -> FsResult<Vec<Vec<u8>>> {
            self.record("read_ranges_prefetch", path);
            self.inner.read_ranges_prefetch(path, ranges).await
        }

        async fn read_pinned_range(&self, request: PinnedRange<'_>) -> FsResult<bytes::Bytes> {
            let path = request.pin().path().to_string();
            self.record("read_pinned_range", &path);
            self.inner.read_pinned_range(request).await
        }

        async fn write(&self, path: &str, data: &[u8], options: Option<FileOptions>) -> FsResult<()> {
            self.record("write", path);
            self.inner.write(path, data, options).await
        }

        async fn publish_immutable_file(&self, path: &str, data: &[u8]) -> FsResult<()> {
            self.record("publish_immutable_file", path);
            self.inner.publish_immutable_file(path, data).await
        }

        async fn write_if_absent(
            &self,
            path: &str,
            data: &[u8],
            options: Option<FileOptions>,
        ) -> FsResult<()> {
            self.record("write_if_absent", path);
            self.inner.write_if_absent(path, data, options).await
        }

        async fn append(&self, path: &str, data: &[u8]) -> FsResult<()> {
            self.record("append", path);
            self.inner.append(path, data).await
        }

        async fn compare_exchange(
            &self,
            path: &str,
            expected: Option<&[u8]>,
            replacement: &[u8],
            guards: &[(&str, Option<&[u8]>)],
        ) -> FsResult<bool> {
            self.record("compare_exchange", path);
            self.inner
                .compare_exchange(path, expected, replacement, guards)
                .await
        }

        async fn write_local_file(
            &self,
            path: &str,
            local_path: &std::path::Path,
            options: Option<FileOptions>,
        ) -> FsResult<u64> {
            self.record("write_local_file", path);
            self.inner.write_local_file(path, local_path, options).await
        }

        async fn delete(&self, path: &str) -> FsResult<()> {
            self.record("delete", path);
            self.inner.delete(path).await
        }

        async fn exists(&self, path: &str) -> FsResult<bool> {
            self.record("exists", path);
            self.inner.exists(path).await
        }

        async fn metadata(&self, path: &str) -> FsResult<FsFileMetadata> {
            self.record("metadata", path);
            self.inner.metadata(path).await
        }

        async fn list(&self, path: &str) -> FsResult<Vec<DirEntry>> {
            self.record("list", path);
            self.inner.list(path).await
        }

        async fn copy(&self, from: &str, to: &str) -> FsResult<()> {
            self.record("copy", from);
            self.inner.copy(from, to).await
        }

        async fn copy_with_options(
            &self,
            from: &str,
            to: &str,
            options: Option<FileOptions>,
        ) -> FsResult<()> {
            self.record("copy_with_options", from);
            self.inner.copy_with_options(from, to, options).await
        }

        async fn move_file(&self, from: &str, to: &str) -> FsResult<()> {
            self.record("move_file", from);
            self.inner.move_file(from, to).await
        }

        async fn write_atomic(
            &self,
            final_path: &str,
            data: &[u8],
            options: Option<FileOptions>,
        ) -> FsResult<()> {
            self.record("write_atomic", final_path);
            self.inner.write_atomic(final_path, data, options).await
        }

        async fn remove_dir_all(&self, path: &str) -> FsResult<()> {
            self.record("remove_dir_all", path);
            self.inner.remove_dir_all(path).await
        }
    }
}

/// ADR-100 test double: a `FileSystem` over ONE metered `object_store` handle
/// (a bucket), so a test can run a REAL storage path — the `object_store`
/// client, the metering connector, the in-process fake provider — and read the
/// provider-request family. The cloud leaves (`aws_s3`, `azure_blob`) are behind
/// cargo features the unit lane does not build; this one has the leaf's request
/// surface and nothing else: one PUT per write, a create-only PUT for
/// `write_if_absent`, HEAD for exists, one LIST per call, one DELETE per key.
#[derive(Debug)]
pub(crate) struct MeteredObjectStoreFileSystem {
    bucket: String,
    store: Arc<dyn object_store::ObjectStore>,
}

impl MeteredObjectStoreFileSystem {
    pub(crate) fn new(bucket: &str, store: Arc<dyn object_store::ObjectStore>) -> Self {
        Self {
            bucket: bucket.to_string(),
            store,
        }
    }

    /// `s3://<bucket>/<key>` to `<key>`.
    fn key(&self, path: &str) -> FsResult<String> {
        path.strip_prefix(&format!("s3://{}/", self.bucket))
            .map(str::to_string)
            .ok_or_else(|| {
                FilesystemError::InvalidPath(format!("{} is not under s3://{}", path, self.bucket))
            })
    }

    fn url(&self, key: &str) -> String {
        format!("s3://{}/{key}", self.bucket)
    }
}

/// The leaf's error mapping for [`MeteredObjectStoreFileSystem`]: a missing
/// object is `NotFound`, anything else (a refused request, a transport error)
/// is a network failure carrying the cause.
fn metered_error(path: &str, error: object_store::Error) -> FilesystemError {
    match error {
        object_store::Error::NotFound { .. } => FilesystemError::NotFound(path.to_string()),
        other => FilesystemError::Network(format!("metered store: {other}")),
    }
}

/// [`FileSystem::exists`] from a HEAD, as the leaves derive it.
fn metered_exists(head: object_store::Result<object_store::ObjectMeta>) -> FsResult<bool> {
    match head {
        Ok(_) => Ok(true),
        Err(object_store::Error::NotFound { .. }) => Ok(false),
        Err(other) => Err(FilesystemError::Network(format!(
            "metered store head: {other}"
        ))),
    }
}

#[async_trait]
impl FileSystem for MeteredObjectStoreFileSystem {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn filesystem_type(&self) -> &'static str {
        "s3"
    }

    async fn read(&self, path: &str) -> FsResult<Vec<u8>> {
        let started = std::time::Instant::now();
        let key = self.key(path)?;
        let result = self
            .store
            .get(&object_store::path::Path::from(key))
            .await
            .map_err(|error| metered_error(path, error))?;
        let bytes = result
            .bytes()
            .await
            .map_err(|error| FilesystemError::Network(format!("metered body: {error}")))?
            .to_vec();
        super::record_physical_full_read(bytes.len() as u64, started);
        Ok(bytes)
    }

    async fn read_range(&self, path: &str, offset: u64, length: u64) -> FsResult<Vec<u8>> {
        let key = self.key(path)?;
        self.store
            .get_range(
                &object_store::path::Path::from(key),
                offset..offset.saturating_add(length),
            )
            .await
            .map(|bytes| bytes.to_vec())
            .map_err(|error| metered_error(path, error))
    }

    async fn write(&self, path: &str, data: &[u8], _options: Option<FileOptions>) -> FsResult<()> {
        let key = self.key(path)?;
        self.store
            .put(
                &object_store::path::Path::from(key),
                object_store::PutPayload::from(data.to_vec()),
            )
            .await
            .map_err(|error| metered_error(path, error))?;
        Ok(())
    }

    /// The staged PAX publication requires this from a remote backend (it
    /// uploads the retained local file); here the file is read and PUT whole.
    fn supports_bounded_local_file_write(&self) -> bool {
        true
    }

    async fn write_local_file(
        &self,
        path: &str,
        local_path: &std::path::Path,
        options: Option<FileOptions>,
    ) -> FsResult<u64> {
        let data = std::fs::read(local_path)?;
        let written = data.len() as u64;
        self.write(path, &data, options).await?;
        Ok(written)
    }

    async fn write_if_absent(
        &self,
        path: &str,
        data: &[u8],
        _options: Option<FileOptions>,
    ) -> FsResult<()> {
        let key = self.key(path)?;
        self.store
            .put_opts(
                &object_store::path::Path::from(key),
                object_store::PutPayload::from(data.to_vec()),
                object_store::PutOptions {
                    mode: object_store::PutMode::Create,
                    ..Default::default()
                },
            )
            .await
            .map_err(|error| match error {
                object_store::Error::AlreadyExists { path, .. } => {
                    FilesystemError::AlreadyExists(path.to_string())
                }
                error => metered_error(path, error),
            })?;
        Ok(())
    }

    async fn delete(&self, path: &str) -> FsResult<()> {
        let key = self.key(path)?;
        self.store
            .delete(&object_store::path::Path::from(key))
            .await
            .map_err(|error| metered_error(path, error))
    }

    async fn exists(&self, path: &str) -> FsResult<bool> {
        let key = self.key(path)?;
        metered_exists(self.store.head(&object_store::path::Path::from(key)).await)
    }

    async fn metadata(&self, path: &str) -> FsResult<FsFileMetadata> {
        let key = self.key(path)?;
        let meta = self
            .store
            .head(&object_store::path::Path::from(key))
            .await
            .map_err(|error| metered_error(path, error))?;
        Ok(FsFileMetadata {
            path: path.to_string(),
            size: meta.size,
            is_directory: false,
            etag: meta.e_tag,
            ..Default::default()
        })
    }

    async fn list(&self, path: &str) -> FsResult<Vec<DirEntry>> {
        use futures::StreamExt;
        let key = self.key(path)?;
        let mut stream = self.store.list(Some(&object_store::path::Path::from(key)));
        let mut entries = Vec::new();
        while let Some(meta) = stream.next().await {
            let meta = meta.map_err(|error| metered_error(path, error))?;
            let key = meta.location.to_string();
            let name = key.rsplit('/').next().unwrap_or(&key).to_string();
            entries.push(DirEntry {
                name,
                url: self.url(&key),
                metadata: FsFileMetadata {
                    path: self.url(&key),
                    size: meta.size,
                    is_directory: false,
                    etag: meta.e_tag,
                    ..Default::default()
                },
            });
        }
        Ok(entries)
    }

    async fn append(&self, _path: &str, _data: &[u8]) -> FsResult<()> {
        unsupported("append")
    }

    async fn create_dir(&self, _path: &str) -> FsResult<()> {
        Ok(())
    }

    async fn create_dir_all(&self, _path: &str) -> FsResult<()> {
        Ok(())
    }

    async fn sync(&self) -> FsResult<()> {
        Ok(())
    }

    async fn open_file(&self, _path: &str, _create: bool) -> FsResult<Box<dyn FilesystemFile>> {
        unsupported("open_file")
    }
}

#[cfg(test)]
mod recorder_tests {
    use super::OwnerRecordingFileSystem;
    use crate::observability::io_trace::with_collection_scope;
    use proximadb_storage_filesystem_types::{FileSystem, PinnedObject};

    /// ADR-100 test double: the recorder sees EVERY mutating method and the
    /// pinned ranged read, each with the owner in scope. The four
    /// create-only / immutable / append / compare-and-swap methods used to
    /// forward unrecorded and the pinned read fell to the trait's
    /// "unsupported" error, so a test's "every request keeps the owner"
    /// assertion did not cover them.
    #[tokio::test]
    async fn the_recorder_sees_every_mutating_method_and_the_pinned_read() {
        let root = tempfile::tempdir().expect("tempdir");
        let local = super::super::LocalFileSystem::new(super::super::local::LocalConfig {
            root_dir: Some(root.path().to_path_buf()),
            ..Default::default()
        })
        .await
        .expect("local filesystem");
        let recorder = OwnerRecordingFileSystem::new(std::sync::Arc::new(local));
        let fs = recorder.clone() as std::sync::Arc<dyn FileSystem>;
        let path = format!("file://{}/obj", root.path().display());

        with_collection_scope(Some("recorder-owner"), "bg:test", async {
            // A real object first, so the methods that need one find it.
            fs.write(&path, b"x", None).await.expect("seed");
            recorder.take();
            let _ = fs.write_if_absent(&path, b"x", None).await;
            let _ = fs.publish_immutable_file(&path, b"x").await;
            let _ = fs.append(&path, b"x").await;
            let _ = fs.compare_exchange(&path, None, b"y", &[]).await;
            // A pin admits only a cloud object path; the recorder forwards the
            // read to the local filesystem, which refuses it — the attempt is
            // what must be recorded.
            let pin = PinnedObject::etag("s3://recorder-bucket/obj", 1, "\"tag\"").expect("pin");
            let _ = pin.read(fs.as_ref(), 0..1).await;
            let _ = fs.delete(&path).await;
        })
        .await;

        let calls = recorder.take_calls();
        for operation in [
            "write_if_absent ",
            "publish_immutable_file ",
            "append ",
            "compare_exchange ",
            "read_pinned_range ",
            "delete ",
        ] {
            assert!(
                calls
                    .iter()
                    .any(|call| call.starts_with(operation) && call.ends_with("recorder-owner")),
                "{operation:?} is recorded with the owner: {calls:#?}"
            );
        }
    }
}
