//! In-memory `FileSystem` test double shared by catalog backend tests
//! (TD-CAT-1 native, TD-OBJSTORE-1 delta): an object store keyed by full
//! URL. Only the methods the catalog exercises via the injected path are
//! implemented (read/write/exists/list/delete/create_dir_all). By default
//! `list` returns direct children. Cloud tests can request recursive listings.

use async_trait::async_trait;
use proximadb_storage_filesystem_types::{FileOptions, FileSystem, FilesystemError};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IoFault {
    Read,
    BeforeMutation,
    AfterWrite,
}

// ── Injected object-store backend (TD-CAT-1) ────────────────────
//
// An in-memory `FileSystem` standing in for an object store (keyed by
// full URL). Only the methods the catalog actually exercises via the
// injected path are implemented (read/write/exists/list/delete/
// create_dir_all); the rest are unused here.
#[derive(Debug, Default)]
pub(crate) struct MemFs {
    files: parking_lot::Mutex<HashMap<String, Vec<u8>>>,
    fail_io: parking_lot::Mutex<Option<(String, IoFault)>>,
    recursive_list_scheme: Option<&'static str>,
}

impl MemFs {
    pub(crate) fn with_recursive_listing(scheme: &'static str) -> Self {
        Self {
            recursive_list_scheme: Some(scheme),
            ..Self::default()
        }
    }

    pub(crate) fn fail_next_io(&self, path: String, fault: IoFault) {
        *self.fail_io.lock() = Some((path, fault));
    }

    fn check_io(&self, path: &str, fault: IoFault) -> Result<(), FilesystemError> {
        let mut failure = self.fail_io.lock();
        if failure
            .as_ref()
            .is_some_and(|(p, f)| p == path && *f == fault)
        {
            *failure = None;
            return Err(FilesystemError::Network(format!(
                "injected failure at {path}"
            )));
        }
        Ok(())
    }
}

#[async_trait]
impl FileSystem for MemFs {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn filesystem_type(&self) -> &'static str {
        "memfs"
    }
    async fn read(&self, path: &str) -> proximadb_storage_filesystem_types::FsResult<Vec<u8>> {
        self.check_io(path, IoFault::Read)?;
        let guard = self.files.lock();
        match guard.get(path) {
            Some(bytes) => Ok(bytes.clone()),
            None => Err(FilesystemError::NotFound(path.to_string())),
        }
    }
    async fn write(
        &self,
        path: &str,
        data: &[u8],
        _options: Option<FileOptions>,
    ) -> proximadb_storage_filesystem_types::FsResult<()> {
        self.check_io(path, IoFault::BeforeMutation)?;
        self.files.lock().insert(path.to_string(), data.to_vec());
        // An object store can commit the write and lose its acknowledgement.
        self.check_io(path, IoFault::AfterWrite)
    }
    async fn delete(&self, path: &str) -> proximadb_storage_filesystem_types::FsResult<()> {
        self.check_io(path, IoFault::BeforeMutation)?;
        self.files.lock().remove(path);
        Ok(())
    }
    async fn exists(&self, path: &str) -> proximadb_storage_filesystem_types::FsResult<bool> {
        self.check_io(path, IoFault::Read)?;
        Ok(self.files.lock().contains_key(path))
    }
    async fn create_dir_all(
        &self,
        _path: &str,
    ) -> proximadb_storage_filesystem_types::FsResult<()> {
        Ok(()) // object stores have no directories
    }
    async fn list(
        &self,
        path: &str,
    ) -> proximadb_storage_filesystem_types::FsResult<
        Vec<proximadb_storage_filesystem_types::DirEntry>,
    > {
        let prefix = path.trim_end_matches('/');
        let mut entries = Vec::new();
        for key in self.files.lock().keys() {
            let Some(rest) = key.strip_prefix(prefix) else {
                continue;
            };
            let url = if let Some(scheme) = self.recursive_list_scheme {
                // Cloud listings can return all prefix matches with just the
                // basename in `name` and the provider's canonical scheme in `url`.
                let (_, path) = key
                    .split_once("://")
                    .ok_or_else(|| FilesystemError::InvalidPath(key.clone()))?;
                match scheme {
                    // These two fold empty segments of the key.
                    "s3" | "az" => {
                        let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty()).collect();
                        format!("{scheme}://{}", parts.join("/"))
                    }
                    _ => format!("{scheme}://{path}"),
                }
            } else {
                let Some(name) = rest.strip_prefix('/') else {
                    continue;
                };
                if name.is_empty() || name.contains('/') {
                    continue;
                }
                key.clone()
            };
            entries.push(proximadb_storage_filesystem_types::DirEntry {
                name: url.rsplit('/').next().unwrap_or(&url).to_string(),
                url,
                metadata: proximadb_storage_filesystem_types::FsFileMetadata::default(),
            });
        }
        entries.sort_by(|a, b| a.url.cmp(&b.url));
        Ok(entries)
    }
    // Unused by the catalog's injected path.
    async fn append(
        &self,
        _p: &str,
        _d: &[u8],
    ) -> proximadb_storage_filesystem_types::FsResult<()> {
        unimplemented!()
    }
    async fn metadata(
        &self,
        _p: &str,
    ) -> proximadb_storage_filesystem_types::FsResult<
        proximadb_storage_filesystem_types::FsFileMetadata,
    > {
        unimplemented!()
    }
    async fn create_dir(&self, _p: &str) -> proximadb_storage_filesystem_types::FsResult<()> {
        unimplemented!()
    }
    async fn copy(&self, _f: &str, _t: &str) -> proximadb_storage_filesystem_types::FsResult<()> {
        unimplemented!()
    }
    async fn move_file(
        &self,
        _f: &str,
        _t: &str,
    ) -> proximadb_storage_filesystem_types::FsResult<()> {
        unimplemented!()
    }
    async fn open_file(
        &self,
        _p: &str,
        _c: bool,
    ) -> proximadb_storage_filesystem_types::FsResult<
        Box<dyn proximadb_storage_filesystem_types::FilesystemFile>,
    > {
        unimplemented!()
    }
    async fn sync(&self) -> proximadb_storage_filesystem_types::FsResult<()> {
        Ok(())
    }
}
