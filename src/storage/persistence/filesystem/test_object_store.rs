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
use proximadb_storage_filesystem_types::{
    DirEntry, FileOptions, FileSystem, FilesystemError, FilesystemFile, FsFileMetadata, FsResult,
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
        let owner = crate::observability::io_trace::current_handle()
            .filter(|trace| trace.is_billing_scope())
            .map(|trace| {
                let tenant = trace.tenant();
                let (id, reason) = crate::metrics::consumption_metrics::provider_owner_labels(
                    tenant.as_deref(),
                    "",
                    trace.operator_reason().unwrap_or("unscoped"),
                );
                (id.to_string(), reason.to_string())
            });
        Self {
            kind,
            path: path.to_string(),
            bytes,
            owner,
        }
    }
}

#[derive(Default)]
struct State {
    objects: BTreeMap<String, Vec<u8>>,
    ledger: Vec<Request>,
}

pub(crate) struct TestObjectStore {
    state: Mutex<State>,
    upload_count: AtomicUsize,
    failing_upload: AtomicUsize,
    fail_next_write: std::sync::atomic::AtomicBool,
}

impl TestObjectStore {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(State::default()),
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

    /// Reject one numbered bounded upload before any bytes become visible.
    pub(crate) fn fail_upload_number(&self, number: usize) {
        self.failing_upload.store(number, Ordering::SeqCst);
    }

    /// Reject the next single-request `write` before any bytes become visible.
    pub(crate) fn fail_next_write(&self) {
        self.fail_next_write.store(true, Ordering::SeqCst);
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
        if self.fail_next_write.swap(false, Ordering::SeqCst) {
            self.record(RequestKind::FailedUpload, path, 0);
            return Err(FilesystemError::Network(format!(
                "test object store: write of {path} failed before it completed"
            )));
        }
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
        let mut state = self.state();
        let mut entries = Vec::new();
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
