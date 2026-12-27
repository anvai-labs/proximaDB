/*
 * Copyright 2026 ProximaDB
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

//! The one [`FileSystem`] implementation shared by the cloud back-ends built on
//! the canonical `object_store` crate: `super::aws_s3` and `super::azure_blob`.
//!
//! The two used to carry the same ~400 lines each and differed only in what a
//! back-end supplies ([`ObjectStoreBackendSpec`]): the path schemes it accepts,
//! how it maps the canonical storage tier onto the provider's class, how its
//! metered store is built, and the words its errors use. Every method below is
//! that common body, so reads, ranged reads, conditional writes, the
//! physical-read accounting and the traced `head` / `list` wrappers are the
//! same for both back-ends. Nothing here is I/O policy of its own.
//!
//! GCS (`super::gcs_store`) is not built on this: it keeps its own client.

use async_trait::async_trait;
use dashmap::DashMap;
use futures::StreamExt;
// Extension trait providing get/get_range/put/delete/head on the object_store
// handle. Required in scope here or the bridge calls below fail to resolve
// (E0599).
use object_store::ObjectStore;
use object_store::ObjectStoreExt;
use object_store::path::Path as ObjPath;
use object_store::{
    Attribute, Attributes, GetOptions, ObjectMeta, PutMode, PutMultipartOptions, PutOptions,
    PutPayload, UpdateVersion, WriteMultipart,
};
use proximadb_storage_filesystem_types::ObjectAccessTier;
use std::sync::Arc;
use tokio::io::AsyncReadExt;

use super::{
    DirEntry, FileOptions, FileSystem, FilesystemError, FilesystemFile, FsFileMetadata, FsResult,
};

/// The most bytes one upload or copy request carries; a request must finish
/// within the client's timeout.
const PART_BYTES: usize = 8 * 1024 * 1024;
/// Parts uploading at once.
const PARTS_IN_FLIGHT: usize = 4;

/// The key a caller wrote `location` under: every operation encodes the key it
/// is given, so a listing must not return an encoded one. A key that another
/// writer stored unencoded has no such name and is returned as it is.
fn written_key(location: &ObjPath) -> String {
    let stored = location.as_ref();
    match percent_encoding::percent_decode_str(stored).decode_utf8() {
        Ok(key) if ObjPath::from(key.as_ref()) == *location => key.into_owned(),
        _ => stored.to_string(),
    }
}

/// What one cloud back-end contributes to the shared implementation.
pub(crate) struct ObjectStoreBackendSpec {
    /// Accepted path prefixes, e.g. `["s3://", "s3a://"]`.
    pub schemes: &'static [&'static str],
    /// `(article, provider, object noun)` for URL errors — `("an", "s3", "key")`
    /// reads "not an s3 path" / "missing key in s3 path".
    pub naming: (&'static str, &'static str, &'static str),
    /// The provider as its errors name it: `S3`, `Azure`.
    pub provider: &'static str,
    /// What [`FileSystem::filesystem_type`] returns (`s3`, `adls`) and the
    /// scheme listed entries are reported with (`s3`, `az`).
    pub identity: (&'static str, &'static str),
    /// Why `append` is refused on this back-end's objects.
    pub append_error: &'static str,
    /// `FileOptions.storage_class` as the provider spells it on the PUT
    /// (`x-amz-storage-class`, `x-ms-access-tier`). Unset stays unset, so the
    /// bucket / account default applies (ADR-036: the tier is the cost lever).
    pub storage_class: fn(ObjectAccessTier) -> &'static str,
    /// Whether the store copies an object itself before it answers. S3 does.
    /// Azure may answer "accepted" and still be copying, and the client does not
    /// report which, so a reader could find the destination incomplete.
    pub copies_objects: bool,
    /// Builds the metered store for one bucket / container — ADR-100 D1: the
    /// one metered factory. This type does the caching.
    pub build_store: Box<dyn Fn(&str) -> FsResult<Arc<dyn ObjectStore>> + Send + Sync>,
}

/// Seals [`ObjectStoreBackend`]: a back-end is one of the two in this module
/// tree, declared where its public type lives.
#[doc(hidden)]
pub mod private {
    pub trait Sealed {}
}

/// Which cloud back-end an [`ObjectStoreFileSystem`] serves. Each back-end
/// module declares one marker and publishes
/// `ObjectStoreFileSystem<ItsMarker>` under its own name, so the one
/// `FileSystem` implementation below is for a local type — a foreign trait
/// cannot be implemented for a bare type parameter.
pub trait ObjectStoreBackend: private::Sealed + Send + Sync + 'static {
    /// The back-end's public type name, as `Debug` reports it.
    const TYPE_NAME: &'static str;
}

/// The shared body: one `ObjectStore` per bucket / container behind the common
/// `FileSystem` operations. `B` only selects the back-end.
pub struct ObjectStoreFileSystem<B: ObjectStoreBackend> {
    schemes: &'static [&'static str],
    naming: (&'static str, &'static str, &'static str),
    provider: &'static str,
    identity: (&'static str, &'static str),
    append_error: &'static str,
    storage_class: fn(ObjectAccessTier) -> &'static str,
    copies_objects: bool,
    build_store: Box<dyn Fn(&str) -> FsResult<Arc<dyn ObjectStore>> + Send + Sync>,
    /// One `ObjectStore` per bucket / container.
    stores: DashMap<String, Arc<dyn ObjectStore>>,
    /// Selects the back-end; never read.
    backend: std::marker::PhantomData<B>,
}

impl<B: ObjectStoreBackend> std::fmt::Debug for ObjectStoreFileSystem<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct(B::TYPE_NAME).finish()
    }
}

impl<B: ObjectStoreBackend> ObjectStoreFileSystem<B> {
    /// Assemble the shared body from a back-end's spec (each back-end's public
    /// `new(cfg)` builds that spec from its own config).
    pub(crate) fn from_spec(spec: ObjectStoreBackendSpec) -> Self {
        Self {
            schemes: spec.schemes,
            naming: spec.naming,
            provider: spec.provider,
            identity: spec.identity,
            append_error: spec.append_error,
            storage_class: spec.storage_class,
            copies_objects: spec.copies_objects,
            build_store: spec.build_store,
            stores: DashMap::new(),
            backend: std::marker::PhantomData,
        }
    }

    /// Split one of this back-end's URLs into `(bucket / container, key)`.
    pub(crate) fn split(&self, path: &str) -> FsResult<(String, String)> {
        let (article, provider, part) = self.naming;
        super::split_object_url(path, self.schemes, (article, provider), part)
    }

    /// The `ObjectStore` for `container`, built on first use and cached after.
    pub(crate) fn store_for(&self, container: &str) -> FsResult<Arc<dyn ObjectStore>> {
        if let Some(store) = self.stores.get(container) {
            return Ok(store.clone());
        }
        let store = (self.build_store)(container)?;
        self.stores.insert(container.to_string(), store.clone());
        Ok(store)
    }

    /// How many stores are cached — one per bucket / container touched.
    #[cfg(all(test, any(feature = "aws", feature = "azure")))]
    pub(crate) fn store_count(&self) -> usize {
        self.stores.len()
    }

    /// `FileOptions.storage_class` as PUT attributes (empty when unset).
    fn tier_attributes(&self, options: Option<&FileOptions>) -> Attributes {
        let mut attributes = Attributes::new();
        if let Some(tier) = options.and_then(FileOptions::access_tier) {
            attributes.insert(Attribute::StorageClass, (self.storage_class)(tier).into());
        }
        attributes
    }

    /// Start a multipart upload to `key` in parts of [`PART_BYTES`].
    async fn begin_upload(
        &self,
        store: &Arc<dyn ObjectStore>,
        key: &ObjPath,
        attributes: Attributes,
    ) -> FsResult<WriteMultipart> {
        let options = PutMultipartOptions {
            attributes,
            ..Default::default()
        };
        let upload = store
            .put_multipart_opts(key, options)
            .await
            .map_err(|error| {
                let ctx = format!("{} multipart begin", self.provider);
                super::object_store_errors::denied(&ctx, error)
            })?;
        Ok(WriteMultipart::new_with_chunk_size(upload, PART_BYTES))
    }

    /// Have the store copy `source` itself, and check that it did. S3 may answer
    /// 200 before the copy is made and put the error in the body, and the client
    /// recognizes only some of those; the caller then deletes the source. What
    /// was at `to` before is not taken for the copy: its ETag or time must change.
    async fn copy_in_store(
        &self,
        store: &Arc<dyn ObjectStore>,
        source: &ObjectMeta,
        to: &ObjPath,
    ) -> FsResult<()> {
        let ctx = format!("{} copy", self.provider);
        let before = match self.head_for_copy(store, to, to.as_ref()).await {
            Ok(meta) => Some(meta),
            Err(FilesystemError::NotFound(_)) => None,
            Err(error) => return Err(error),
        };
        store
            .copy(&source.location, to)
            .await
            .map_err(|e| super::object_store_errors::denied(&ctx, e))?;
        let copy = self.head_for_copy(store, to, to.as_ref()).await?;
        let changed =
            before.is_none_or(|b| (b.e_tag, b.last_modified) != (copy.e_tag, copy.last_modified));
        if changed && copy.size == source.size {
            return Ok(());
        }
        Err(Self::net(ctx, "the store answered 200 without copying"))
    }

    async fn head_for_copy(
        &self,
        store: &Arc<dyn ObjectStore>,
        key: &ObjPath,
        path: &str,
    ) -> FsResult<ObjectMeta> {
        let ctx = format!("{} copy head", self.provider);
        super::traced_request(super::TracedOp::Head, async move {
            store
                .head(key)
                .await
                .map_err(|e| super::object_store_errors::object_error(&ctx, path, e))
        })
        .await
    }

    /// Copy through this process, one part in memory per request, so that no
    /// request carries more than a part however large the object is. Every read
    /// names the version in `from`: a source replaced meanwhile is an error,
    /// not a mix of the two.
    async fn copy_by_parts(
        &self,
        source: &Arc<dyn ObjectStore>,
        from: &ObjectMeta,
        target: &Arc<dyn ObjectStore>,
        to: &ObjPath,
        attributes: Attributes,
    ) -> FsResult<()> {
        use super::object_store_errors::{denied, object_error};
        let p = self.provider;
        let read = async |range: Option<std::ops::Range<u64>>| -> FsResult<bytes::Bytes> {
            let started = std::time::Instant::now();
            let whole = range.is_none();
            let get = GetOptions {
                range: range.map(Into::into),
                if_match: from.e_tag.clone(),
                ..Default::default()
            };
            let bytes = source
                .get_opts(&from.location, get)
                .await
                .map_err(|e| object_error(&format!("{p} copy source"), from.location.as_ref(), e))?
                .bytes()
                .await
                .map_err(|e| Self::net(format!("{p} copy source body"), e))?;
            if whole {
                super::record_physical_full_read(bytes.len() as u64, started);
            } else {
                super::record_physical_range_read(bytes.len() as u64, started);
            }
            Ok(bytes)
        };
        if from.size <= PART_BYTES as u64 {
            let put = PutOptions {
                attributes,
                ..Default::default()
            };
            target
                .put_opts(to, read(None).await?.into(), put)
                .await
                .map_err(|e| denied(&format!("{p} copy put"), e))?;
            return Ok(());
        }
        if from.e_tag.is_none() {
            return Err(Self::net(
                format!("{p} copy source"),
                "no ETag, so its parts cannot be tied to one version",
            ));
        }

        let mut upload = self.begin_upload(target, to, attributes).await?;
        let mut offset = 0;
        while offset < from.size {
            let end = from.size.min(offset + PART_BYTES as u64);
            let part = async {
                upload
                    .wait_for_capacity(PARTS_IN_FLIGHT)
                    .await
                    .map_err(|e| denied(&format!("{p} copy part"), e))?;
                read(Some(offset..end)).await
            }
            .await;
            match part {
                Ok(bytes) => upload.put(bytes),
                Err(error) => {
                    let _ = upload.abort().await;
                    return Err(error);
                }
            }
            offset = end;
        }
        upload
            .finish()
            .await
            .map_err(|e| denied(&format!("{p} copy complete"), e))?;
        Ok(())
    }

    fn net(ctx: impl std::fmt::Display, e: impl std::fmt::Display) -> FilesystemError {
        FilesystemError::Network(format!("{ctx}: {e}"))
    }
}

#[async_trait]
impl<B> FileSystem for ObjectStoreFileSystem<B>
where
    B: ObjectStoreBackend,
{
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn read(&self, path: &str) -> FsResult<Vec<u8>> {
        let started = std::time::Instant::now();
        let fs = self;
        let p = fs.provider;
        let (bucket, key) = fs.split(path)?;
        let store = fs.store_for(&bucket)?;
        let result = store
            .get(&ObjPath::from(key))
            .await
            .map_err(|e| super::object_store_errors::object_error(&format!("{p} get"), path, e))?;
        let bytes = result
            .bytes()
            .await
            .map_err(|e| Self::net(format!("{p} body"), e))?;
        let bytes = bytes.to_vec();
        super::record_physical_full_read(bytes.len() as u64, started);
        Ok(bytes)
    }

    async fn read_pinned_range(&self, request: super::PinnedRange<'_>) -> FsResult<bytes::Bytes> {
        let fs = self;
        let (bucket, key) = fs.split(request.pin().path())?;
        let store = fs.store_for(&bucket)?;
        let started = std::time::Instant::now();
        let bytes = proximadb_object_store::conditional::get_range(
            store.as_ref(),
            &ObjPath::from(key),
            request,
        )
        .await?;
        super::record_physical_range_read(bytes.len() as u64, started);
        Ok(bytes)
    }

    /// ADR-023 cold path: a TRUE ranged GET — fetches only `[offset, +length)`.
    async fn read_range(&self, path: &str, offset: u64, length: u64) -> FsResult<Vec<u8>> {
        let started = std::time::Instant::now();
        if length == 0 {
            return Ok(Vec::new());
        }
        let fs = self;
        let p = fs.provider;
        let (bucket, key) = fs.split(path)?;
        let store = fs.store_for(&bucket)?;
        let bytes = store
            .get_range(&ObjPath::from(key), offset..(offset + length))
            .await
            .map_err(|e| {
                super::object_store_errors::object_error(&format!("{p} get_range"), path, e)
            })?;
        // ADR-030 / TD-158: physical GET boundary — feed the per-query I/O accumulator
        // (task-local; no-op outside a query scope). Always-on core counters.
        super::record_physical_range_read(bytes.len() as u64, started);
        Ok(bytes.to_vec())
    }

    async fn write(&self, path: &str, data: &[u8], options: Option<FileOptions>) -> FsResult<()> {
        let fs = self;
        let p = fs.provider;
        let (bucket, key) = fs.split(path)?;
        let store = fs.store_for(&bucket)?;
        let dst = ObjPath::from(key);
        let payload = PutPayload::from(data.to_vec());
        match options.as_ref().and_then(FileOptions::access_tier) {
            Some(_) => {
                // Access tier is the object-storage cost lever (ADR-036): the
                // canonical `FileOptions.storage_class` rides the PUT as the
                // provider's class / tier header.
                let opts = PutOptions {
                    attributes: fs.tier_attributes(options.as_ref()),
                    ..Default::default()
                };
                store
                    .put_opts(&dst, payload, opts)
                    .await
                    .map_err(|e| super::object_store_errors::denied(&format!("{p} put_opts"), e))?;
            }
            None => {
                store
                    .put(&dst, payload)
                    .await
                    .map_err(|e| super::object_store_errors::denied(&format!("{p} put"), e))?;
            }
        }
        Ok(())
    }

    async fn write_local_file(
        &self,
        path: &str,
        local_path: &std::path::Path,
        options: Option<FileOptions>,
    ) -> FsResult<u64> {
        let fs = self;
        let p = fs.provider;
        let (bucket, key) = fs.split(path)?;
        let store = fs.store_for(&bucket)?;
        let attributes = fs.tier_attributes(options.as_ref());
        let mut file = tokio::fs::File::open(local_path).await?;
        let bytes = file.metadata().await?.len();
        // A file that fits one part is one PUT. A multipart upload sends the same
        // bytes in three requests on S3 (create, part, complete) and two on Azure,
        // which has no create.
        if bytes <= PART_BYTES as u64 {
            let mut data = Vec::with_capacity(bytes as usize);
            // One byte more than one part shows a file that grew since its length
            // was read, without reading all of it into memory.
            file.take(PART_BYTES as u64 + 1)
                .read_to_end(&mut data)
                .await?;
            let written = data.len() as u64;
            if written != bytes {
                return Err(FilesystemError::InvalidOperation(format!(
                    "{} changed while it was uploaded: {bytes} bytes, then {written}",
                    local_path.display()
                )));
            }
            store
                .put_opts(
                    &ObjPath::from(key),
                    PutPayload::from(data),
                    PutOptions {
                        attributes,
                        ..Default::default()
                    },
                )
                .await
                .map_err(|error| {
                    super::object_store_errors::denied(&format!("{p} put local file"), error)
                })?;
            return Ok(written);
        }
        let mut multipart = self
            .begin_upload(&store, &ObjPath::from(key), attributes)
            .await?;
        let mut buffer = vec![0u8; PART_BYTES];
        loop {
            if let Err(error) = multipart.wait_for_capacity(PARTS_IN_FLIGHT).await {
                let _ = multipart.abort().await;
                return Err(super::object_store_errors::denied(
                    &format!("{p} multipart part"),
                    error,
                ));
            }
            let read = match file.read(&mut buffer).await {
                Ok(read) => read,
                Err(error) => {
                    let _ = multipart.abort().await;
                    return Err(error.into());
                }
            };
            if read == 0 {
                break;
            }
            multipart.write(&buffer[..read]);
        }
        multipart.finish().await.map_err(|error| {
            super::object_store_errors::denied(&format!("{p} multipart complete"), error)
        })?;
        Ok(bytes)
    }

    fn supports_bounded_local_file_write(&self) -> bool {
        true
    }

    async fn copy(&self, from: &str, to: &str) -> FsResult<()> {
        self.copy_with_options(from, to, None).await
    }

    /// The store copies the object itself where it can, and no bytes come through
    /// this process: one copy request and three HEADs. It cannot when the destination needs an
    /// access tier (the client's copy request carries none) or is in another
    /// bucket, and it may refuse (S3 does above 5 GiB); those copies go by parts.
    async fn copy_with_options(
        &self,
        from: &str,
        to: &str,
        options: Option<FileOptions>,
    ) -> FsResult<()> {
        let (from_bucket, from_key) = self.split(from)?;
        let (to_bucket, to_key) = self.split(to)?;
        let source = self.store_for(&from_bucket)?;
        let to_key = ObjPath::from(to_key);
        let meta = self
            .head_for_copy(&source, &ObjPath::from(from_key), from)
            .await?;
        let attributes = self.tier_attributes(options.as_ref());
        if self.copies_objects && attributes.is_empty() && from_bucket == to_bucket {
            match self.copy_in_store(&source, &meta, &to_key).await {
                Ok(()) => return Ok(()),
                Err(error) => tracing::warn!(
                    from,
                    to,
                    %error,
                    "the store did not copy the object; copying it by parts"
                ),
            }
        }
        let target = self.store_for(&to_bucket)?;
        self.copy_by_parts(&source, &meta, &target, &to_key, attributes)
            .await
    }

    async fn write_if_absent(
        &self,
        path: &str,
        data: &[u8],
        options: Option<FileOptions>,
    ) -> FsResult<()> {
        let fs = self;
        let p = fs.provider;
        let (bucket, key) = fs.split(path)?;
        let store = fs.store_for(&bucket)?;
        let dst = ObjPath::from(key);
        let result = store
            .put_opts(
                &dst,
                PutPayload::from(data.to_vec()),
                PutOptions {
                    mode: PutMode::Create,
                    attributes: fs.tier_attributes(options.as_ref()),
                    ..Default::default()
                },
            )
            .await;
        match result {
            Ok(_) => Ok(()),
            Err(object_store::Error::AlreadyExists { .. }) => {
                Err(FilesystemError::AlreadyExists(path.to_string()))
            }
            Err(error) => Err(super::object_store_errors::denied(
                &format!("{p} conditional put"),
                error,
            )),
        }
    }

    /// TD-SEAM-14 S1: conditional replacement for owner marker CAS.
    ///
    /// Reads the current value, compares with `expected`, and if it matches,
    /// writes `replacement` with a conditional PUT using the ETag. Also checks
    /// `guards` (other files that must match expected values).
    ///
    /// Returns `Ok(true)` if the replacement was written, `Ok(false)` if the
    /// current value didn't match or a guard failed.
    ///
    /// Note: This is not atomic — there's a race window between read and write.
    /// The conditional PUT (ETag check) closes the window for the target file,
    /// but guards are checked separately. For the owner marker use case, this
    /// is acceptable because the owner marker is small and writes are infrequent.
    async fn compare_exchange(
        &self,
        path: &str,
        expected: Option<&[u8]>,
        replacement: &[u8],
        guards: &[(&str, Option<&[u8]>)],
    ) -> FsResult<bool> {
        let fs = self;
        let p = fs.provider;
        let (bucket, key) = fs.split(path)?;
        let store = fs.store_for(&bucket)?;
        let dst = ObjPath::from(key);

        // Check guards first (fail fast if any guard doesn't match).
        for (guard_path, guard_expected) in guards {
            let (guard_bucket, guard_key) = fs.split(guard_path)?;
            let guard_store = fs.store_for(&guard_bucket)?;
            let guard_dst = ObjPath::from(guard_key);
            let guard_current = match guard_store.get(&guard_dst).await {
                Ok(result) => Some(result.bytes().await.map_err(|e| {
                    super::object_store_errors::object_error(
                        &format!("{p} guard read body"),
                        guard_path,
                        e,
                    )
                })?),
                Err(object_store::Error::NotFound { .. }) => None,
                Err(e) => {
                    return Err(super::object_store_errors::denied(
                        &format!("{p} guard read"),
                        e,
                    ));
                }
            };
            let guard_matches = match (guard_expected, guard_current.as_deref()) {
                (None, None) => true,
                (Some(exp), Some(cur)) => *exp == cur,
                _ => false,
            };
            if !guard_matches {
                return Ok(false);
            }
        }

        // Read current value and ETag.
        let current = match store.get(&dst).await {
            Ok(result) => {
                let meta = result.meta.clone();
                let bytes = result.bytes().await.map_err(|e| {
                    super::object_store_errors::object_error(&format!("{p} get body"), path, e)
                })?;
                Some((bytes.to_vec(), meta.e_tag))
            }
            Err(object_store::Error::NotFound { .. }) => None,
            Err(e) => {
                return Err(super::object_store_errors::denied(&format!("{p} get"), e));
            }
        };

        // Compare with expected.
        let matches = match (expected, current.as_ref()) {
            (None, None) => true,
            (Some(exp), Some((cur, _))) => exp == cur.as_slice(),
            _ => false,
        };
        if !matches {
            return Ok(false);
        }

        // Write replacement with conditional PUT using ETag.
        let etag = current.as_ref().and_then(|(_, etag)| etag.clone());
        let mode = match (&current, &etag) {
            (Some(_), Some(etag)) => PutMode::Update(UpdateVersion {
                e_tag: Some(etag.clone()),
                version: None,
            }),
            (Some(_), None) => {
                // Object exists but has no ETag — backend didn't return one.
                // This is an error condition, not a CAS conflict.
                return Err(FilesystemError::Network(format!(
                    "{p} get returned object without ETag"
                )));
            }
            (None, _) => PutMode::Create,
        };

        let result = store
            .put_opts(
                &dst,
                PutPayload::from(replacement.to_vec()),
                PutOptions {
                    mode,
                    ..Default::default()
                },
            )
            .await;

        match result {
            Ok(_) => Ok(true),
            Err(object_store::Error::Precondition { .. }) => {
                // ETag mismatch — someone else wrote between our read and write.
                Ok(false)
            }
            Err(object_store::Error::AlreadyExists { .. }) => {
                // Create mode failed because file exists — someone else wrote.
                Ok(false)
            }
            Err(e) => Err(super::object_store_errors::denied(
                &format!("{p} conditional put"),
                e,
            )),
        }
    }

    fn supports_conditional_replace(&self) -> bool {
        true
    }

    async fn append(&self, _path: &str, _data: &[u8]) -> FsResult<()> {
        Err(FilesystemError::InvalidOperation(
            self.append_error.to_string(),
        ))
    }

    async fn delete(&self, path: &str) -> FsResult<()> {
        let fs = self;
        let p = fs.provider;
        let (bucket, key) = fs.split(path)?;
        let store = fs.store_for(&bucket)?;
        store.delete(&ObjPath::from(key)).await.map_err(|e| {
            super::object_store_errors::object_error(&format!("{p} delete"), path, e)
        })?;
        Ok(())
    }

    /// Deletes the locations the listing returns, in the store's bulk requests.
    /// Their URLs would not do: a location is already encoded, and `delete`
    /// encodes the key it is given once more. When the listing fails part way,
    /// what it had returned is deleted and the failure is reported.
    async fn remove_dir_all(&self, path: &str) -> FsResult<()> {
        let (bucket, prefix) = self.split(path)?;
        let prefix = ObjPath::from(prefix);
        if prefix.as_ref().is_empty() {
            return Err(FilesystemError::InvalidOperation(format!(
                "refusing to delete a whole bucket: {path}"
            )));
        }
        let store = self.store_for(&bucket)?;
        let failure = |step: &str, e| {
            let ctx = format!("{} {step}", self.provider);
            super::object_store_errors::object_error(&ctx, path, e)
        };

        let mut found = Vec::new();
        let listing = async {
            let mut listed = store.list(Some(&prefix));
            while let Some(meta) = listed.next().await {
                found.push(Ok(meta.map_err(|e| failure("list", e))?.location));
            }
            Ok(())
        };
        let mut first_failure = super::traced_request(super::TracedOp::List, listing).await;
        let mut removals = store.delete_stream(futures::stream::iter(found).boxed());
        while let Some(removed) = removals.next().await {
            match removed {
                Ok(_) | Err(object_store::Error::NotFound { .. }) => {}
                Err(e) => first_failure = first_failure.and(Err(failure("delete", e))),
            }
        }
        first_failure
    }

    async fn exists(&self, path: &str) -> FsResult<bool> {
        let fs = self;
        let ctx = format!("{} head", fs.provider);
        super::traced_request(super::TracedOp::Head, async move {
            let (bucket, key) = fs.split(path)?;
            let store = fs.store_for(&bucket)?;
            super::object_store_errors::exists_from_head(
                &ctx,
                store.head(&ObjPath::from(key)).await,
            )
        })
        .await
    }

    async fn metadata(&self, path: &str) -> FsResult<FsFileMetadata> {
        let fs = self;
        let ctx = format!("{} head", fs.provider);
        super::traced_request(super::TracedOp::Head, async move {
            let (bucket, key) = fs.split(path)?;
            let store = fs.store_for(&bucket)?;
            let meta = store
                .head(&ObjPath::from(key))
                .await
                .map_err(|e| super::object_store_errors::object_error(&ctx, path, e))?;
            Ok(FsFileMetadata {
                path: path.to_string(),
                size: meta.size,
                is_directory: false,
                etag: meta.e_tag,
                ..Default::default()
            })
        })
        .await
    }

    async fn list(&self, path: &str) -> FsResult<Vec<DirEntry>> {
        let fs = self;
        let ctx = format!("{} list", fs.provider);
        let scheme = fs.identity.1;
        super::traced_request(super::TracedOp::List, async move {
            let (bucket, prefix) = fs.split(path)?;
            let store = fs.store_for(&bucket)?;
            let mut stream = store.list(Some(&ObjPath::from(prefix)));
            let mut entries = Vec::new();
            while let Some(meta) = stream.next().await {
                let meta = meta.map_err(|e| super::object_store_errors::denied(&ctx, e))?;
                let key = written_key(&meta.location);
                let name = key.rsplit('/').next().unwrap_or(&key).to_string();
                let url = format!("{scheme}://{bucket}/{key}");
                entries.push(DirEntry {
                    name,
                    url: url.clone(),
                    metadata: FsFileMetadata {
                        path: url,
                        size: meta.size,
                        is_directory: false,
                        etag: meta.e_tag,
                        ..Default::default()
                    },
                });
            }
            Ok(entries)
        })
        .await
    }

    async fn create_dir(&self, _path: &str) -> FsResult<()> {
        Ok(())
    }

    async fn create_dir_all(&self, _path: &str) -> FsResult<()> {
        Ok(())
    }

    fn filesystem_type(&self) -> &'static str {
        self.identity.0
    }

    async fn sync(&self) -> FsResult<()> {
        Ok(())
    }

    async fn open_file(&self, _path: &str, _create: bool) -> FsResult<Box<dyn FilesystemFile>> {
        Err(FilesystemError::InvalidOperation(format!(
            "streaming open_file is not supported on the {} backend",
            self.provider
        )))
    }
}

/// The shared body over a caller's store, for tests that need its real request
/// pattern without a cloud feature.
#[cfg(test)]
pub(crate) mod test_support {
    use super::*;

    pub(crate) struct Fixture;
    impl private::Sealed for Fixture {}
    impl ObjectStoreBackend for Fixture {
        const TYPE_NAME: &'static str = "FixtureFileSystem";
    }

    /// `adls://` and `az://<any container>/…` served by `store`. LIST reports
    /// `az://`, as the Azure back-end does.
    pub(crate) fn azure_over_store(store: Arc<dyn ObjectStore>) -> ObjectStoreFileSystem<Fixture> {
        ObjectStoreFileSystem::from_spec(ObjectStoreBackendSpec {
            schemes: &["az://", "adls://"],
            naming: ("an", "azure", "blob"),
            provider: "Azure",
            identity: ("azure", "az"),
            append_error: "append is not supported",
            storage_class: ObjectAccessTier::as_azure_access_tier,
            copies_objects: false,
            build_store: Box::new(move |_| Ok(store.clone())),
        })
    }

    /// `s3://<any bucket>/…` served by `store`.
    pub(crate) fn over_store(store: Arc<dyn ObjectStore>) -> ObjectStoreFileSystem<Fixture> {
        ObjectStoreFileSystem::from_spec(ObjectStoreBackendSpec {
            schemes: &["s3://"],
            naming: ("an", "s3", "key"),
            provider: "S3",
            identity: ("s3", "s3"),
            append_error: "S3 objects do not support append",
            storage_class: ObjectAccessTier::as_s3_storage_class,
            copies_objects: true,
            build_store: Box::new(move |_| Ok(store.clone())),
        })
    }

    /// A factory whose `s3://b` is the bucket of the returned provider.
    pub(crate) async fn factory_over_a_fake_bucket() -> (
        proximadb_object_store::fake_provider::FakeProvider,
        Arc<crate::storage::persistence::filesystem::FilesystemFactory>,
    ) {
        let fake = proximadb_object_store::fake_provider::FakeProvider::new();
        let fs = over_store(crate::testing::fake_provider_store("b", &fake, None));
        let mut factory =
            crate::storage::persistence::filesystem::FilesystemFactory::create(Default::default())
                .await
                .expect("a filesystem factory");
        factory.register_test_backend("s3", Arc::new(fs));
        (fake, Arc::new(factory))
    }

    /// A listing that fails part way is an error, and what it had returned is
    /// deleted. A path without a key is refused: it would be the whole bucket.
    #[tokio::test]
    async fn removing_a_directory_reports_a_failed_listing() {
        use proximadb_object_store::fake_provider::FakeProvider;

        let fake = FakeProvider::new().with_list_page_size(1);
        let fs = over_store(crate::testing::fake_provider_store("b", &fake, None));
        for key in ["/b/dir/1", "/b/dir/2"] {
            fake.seed(key, "x");
        }
        fake.fail_after(1, 1, 403);
        assert!(fs.remove_dir_all("s3://b/dir").await.is_err());
        assert!(fake.object("/b/dir/1").is_none(), "listed before the error");
        assert!(fake.object("/b/dir/2").is_some());

        assert!(fs.remove_dir_all("s3://b//").await.is_err());
        assert!(fake.object("/b/dir/2").is_some());
        fs.remove_dir_all("s3://b/dir").await.unwrap();
        assert!(fake.object("/b/dir/2").is_none());
    }

    /// What a listing returns can be read, asked for and deleted as it is, also
    /// when the object key has to encode a character of the name.
    #[tokio::test]
    async fn a_listed_name_is_the_name_it_was_written_under() {
        let fs = over_store(Arc::new(object_store::memory::InMemory::new()));
        for name in ["a.pax", "müller~1 100%.pax", "a%20b#c.pax"] {
            let url = format!("s3://b/tenants/acme~1/{name}");
            fs.write(&url, name.as_bytes(), None).await.unwrap();

            let listed = fs.list("s3://b/tenants/acme~1").await.unwrap();
            assert_eq!(listed.len(), 1, "{name}");
            assert_eq!(listed[0].name, name);
            assert_eq!(listed[0].url, url);
            assert_eq!(listed[0].metadata.path, url);
            assert!(fs.exists(&listed[0].url).await.unwrap(), "{name}");
            assert_eq!(fs.read(&listed[0].url).await.unwrap(), name.as_bytes());
            fs.delete(&listed[0].url).await.unwrap();
            assert!(fs.list("s3://b/tenants").await.unwrap().is_empty());
        }

        // Written by someone else, unencoded: no name here reaches them, and
        // they do not take the name of another object.
        for (stored, listed) in [("t/a~1", "t/a~1"), ("t/a%31", "t/a%31")] {
            let key = ObjPath::parse(stored).unwrap();
            assert_eq!(written_key(&key), listed);
        }
    }

    /// A local file up to one part is one PUT on the wire; a larger one is a
    /// multipart upload (create, one request per part, complete). Both leave
    /// the file's exact bytes and report its length.
    #[tokio::test]
    async fn a_local_file_of_one_part_is_one_request() {
        use proximadb_object_store::fake_provider::FakeProvider;
        const PART: usize = 8 * 1024 * 1024;

        let dir = tempfile::tempdir().unwrap();
        for (name, bytes, methods) in [
            ("empty", 0, vec!["PUT"]),
            ("small", 1234, vec!["PUT"]),
            ("one-part", PART, vec!["PUT"]),
            ("two-parts", PART + 1, vec!["POST", "PUT", "PUT", "POST"]),
        ] {
            let fake = FakeProvider::new();
            let fs = over_store(crate::testing::fake_provider_store("uploads", &fake, None));
            let content: Vec<u8> = (0..bytes).map(|i| (i % 251) as u8).collect();
            let local = dir.path().join(name);
            std::fs::write(&local, &content).unwrap();

            let written = fs
                .write_local_file(&format!("s3://uploads/{name}"), &local, None)
                .await
                .unwrap();

            assert_eq!(written, bytes as u64, "{name}");
            let received = fake.received();
            let sent: Vec<&str> = received.iter().map(|r| r.method.as_str()).collect();
            assert_eq!(sent, methods, "{name}");
            assert!(
                fake.object(&format!("/uploads/{name}")).as_deref() == Some(content.as_slice()),
                "{name}: the stored bytes are the file's"
            );
        }
    }

    /// Without a tier, S3 copies the object itself and no bytes come through
    /// this process, whatever its size. The HEADs name the source and check
    /// that the copy is there.
    #[tokio::test]
    async fn an_s3_copy_carries_no_bytes_and_is_checked() {
        use proximadb_object_store::fake_provider::FakeProvider;
        let fake = FakeProvider::new();
        let content = vec![7u8; 3 * PART_BYTES];
        fake.seed("/uploads/staged", content.clone());
        let fs = over_store(crate::testing::fake_provider_store("uploads", &fake, None));
        fs.copy("s3://uploads/staged", "s3://uploads/live")
            .await
            .unwrap();
        let received = fake.received();
        let sent: Vec<_> = received.iter().map(|r| r.method.as_str()).collect();
        assert_eq!(sent, ["HEAD", "HEAD", "PUT", "HEAD"]);
        assert_eq!(
            fake.object("/uploads/live").as_deref(),
            Some(content.as_slice())
        );
    }

    /// A copy the store does not do itself goes by parts and gives the same
    /// bytes: with a tier (which the destination then carries), to another
    /// bucket, on Azure, and when S3 refused its own copy, whether in the status
    /// or in the body of a 200.
    #[tokio::test]
    async fn a_copy_by_parts_gives_the_same_bytes_and_tier() {
        use proximadb_object_store::fake_provider::FakeProvider;
        let cool = FileOptions::for_access_tier(Some(ObjectAccessTier::Cool));
        for bytes in [0, 1234, PART_BYTES, 2 * PART_BYTES + 5] {
            let content: Vec<u8> = (0..bytes).map(|i| (i % 251) as u8).collect();
            let memory = Arc::new(object_store::memory::InMemory::new());
            let at = |key: &str| ObjPath::from(key);
            // In this store, its own copy would carry the source's tier along.
            let tiered = PutOptions {
                attributes: azure_over_store(memory.clone()).tier_attributes(cool.as_ref()),
                ..Default::default()
            };
            memory
                .put_opts(&at("staged"), content.clone().into(), tiered)
                .await
                .unwrap();
            let s3 = over_store(memory.clone());
            let azure = azure_over_store(memory.clone());
            s3.copy_with_options("s3://b/staged", "s3://b/tiered", cool.clone())
                .await
                .unwrap();
            s3.copy("s3://b/staged", "s3://other/bucket").await.unwrap();
            azure.copy("az://b/staged", "az://b/azure").await.unwrap();
            for key in ["tiered", "bucket", "azure"] {
                let stored = memory.get(&at(key)).await.unwrap();
                let tier = stored.attributes.get(&Attribute::StorageClass);
                let cool = ObjectAccessTier::as_s3_storage_class(ObjectAccessTier::Cool);
                let expected = (key == "tiered").then_some(cool);
                assert_eq!(tier.map(|t| t.as_ref()), expected, "{key} {bytes}");
                assert!(
                    stored.bytes().await.unwrap() == content,
                    "{key} {bytes} bytes"
                );
            }

            for refusal in [Some(400), Some(403), None] {
                let fake = FakeProvider::new();
                fake.seed("/b/staged", content.clone());
                // Of the source's size, so that only its ETag and time tell it
                // from the copy.
                fake.seed("/b/live", vec![1u8; content.len()]);
                let refusing = over_store(crate::testing::fake_provider_store("b", &fake, None));
                match refusal {
                    Some(status) => fake.fail_after(2, 1, status),
                    None => fake.break_copies(),
                }
                refusing.copy("s3://b/staged", "s3://b/live").await.unwrap();
                assert!(
                    fake.object("/b/live").as_deref() == Some(content.as_slice()),
                    "{refusal:?}, {bytes} bytes"
                );
            }
        }
    }

    /// Each byte is read, and so billed, once; and the wrappers that count reads,
    /// inject faults or cache pass a copy with a tier on to the store.
    #[tokio::test]
    async fn a_copy_by_parts_reads_each_byte_once_also_through_wrappers() {
        use proximadb_object_store::fake_provider::FakeProvider;
        use proximadb_storage_filesystem_types::{counting, faults};
        let cache_dir = tempfile::tempdir().unwrap();
        for wrapper in ["none", "counting", "faults", "cache"] {
            let fake = FakeProvider::new();
            fake.seed("/b/staged", vec![7u8; 2 * PART_BYTES + 5]);
            let store = crate::testing::fake_provider_store("b", &fake, None);
            let inner: Arc<dyn FileSystem> = Arc::new(over_store(store));
            let fs: Arc<dyn FileSystem> = match wrapper {
                "counting" => Arc::new(counting::CountingFileSystem::new(
                    inner,
                    counting::global_counters(),
                )),
                "faults" => Arc::new(faults::FaultInjectingFileSystem::new(inner)),
                "cache" => {
                    let mut config = super::super::cache_config::UnifiedCacheConfig::default();
                    config.disk.path = cache_dir.path().join("cache");
                    Arc::new(
                        super::super::caching_filesystem::UnifiedCachingFilesystem::with_config(
                            inner,
                            config,
                            "copy".to_string(),
                            "sst".to_string(),
                        ),
                    )
                }
                _ => inner,
            };
            let cool = FileOptions::for_access_tier(Some(ObjectAccessTier::Cool));
            fs.copy_with_options("s3://b/staged", "s3://b/live", cool)
                .await
                .unwrap();
            let mut sent: std::collections::BTreeMap<String, usize> = Default::default();
            for request in fake.received() {
                *sent.entry(request.method).or_default() += 1;
            }
            let expected = [("GET", 3), ("HEAD", 1), ("POST", 2), ("PUT", 3)];
            let expected = expected.map(|(method, n)| (method.to_string(), n));
            assert_eq!(sent, expected.into(), "{wrapper}");
        }
    }

    /// A copy by parts that fails at any request leaves the destination as it
    /// was and no upload behind.
    #[tokio::test]
    async fn a_copy_that_fails_midway_publishes_nothing_and_aborts() {
        use proximadb_object_store::fake_provider::FakeProvider;
        let cool = FileOptions::for_access_tier(Some(ObjectAccessTier::Cool));
        // HEAD, create, then a GET and a PUT for each of three parts, complete.
        for served in 0..9 {
            let fake = FakeProvider::new();
            fake.seed("/b/staged", vec![7u8; 2 * PART_BYTES + 5]);
            fake.seed("/b/live", vec![1u8; 3]);
            let fs = over_store(crate::testing::fake_provider_store("b", &fake, None));
            fake.fail_after(served, 1, 403);
            fs.copy_with_options("s3://b/staged", "s3://b/live", cool.clone())
                .await
                .unwrap_err();
            assert_eq!(
                fake.object("/b/live").as_deref(),
                Some([1u8; 3].as_slice()),
                "failed after {served} requests"
            );
            let received = fake.received();
            let count = |method: &str, query: &str| {
                received
                    .iter()
                    .filter(|r| r.method == method && r.query.contains(query) && r.status < 300)
                    .count()
            };
            assert_eq!(
                count("DELETE", "uploadId"),
                count("POST", "uploads"),
                "failed after {served} requests: {received:?}"
            );
        }
    }

    /// A source replaced during a copy by parts fails the copy: the destination
    /// is never a mix of two versions.
    #[tokio::test]
    async fn a_source_replaced_midway_fails_the_copy() {
        use proximadb_object_store::fake_provider::FakeProvider;
        let cool = FileOptions::for_access_tier(Some(ObjectAccessTier::Cool));
        // After the HEAD, the create, and the first part's GET.
        let fake = FakeProvider::new();
        fake.seed("/b/staged", vec![7u8; 2 * PART_BYTES + 5]);
        fake.replace_after(3, "/b/staged", vec![8u8; 2 * PART_BYTES + 9]);
        let fs = over_store(crate::testing::fake_provider_store("b", &fake, None));
        fs.copy_with_options("s3://b/staged", "s3://b/live", cool)
            .await
            .unwrap_err();
        assert!(fake.object("/b/live").is_none());
    }

    /// Parts that cannot be tied to one version are not joined.
    #[tokio::test]
    async fn a_copy_by_parts_without_an_etag_is_refused() {
        let memory: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
        let (from, to) = (ObjPath::from("staged"), ObjPath::from("live"));
        let content = vec![7u8; PART_BYTES + 1];
        memory.put(&from, content.into()).await.unwrap();
        let mut meta = memory.head(&from).await.unwrap();
        meta.e_tag = None;
        over_store(memory.clone())
            .copy_by_parts(&memory, &meta, &memory, &to, Attributes::new())
            .await
            .unwrap_err();
        assert!(memory.head(&to).await.is_err());
    }

    /// A missing source or a refused credential is reported as such at once.
    #[tokio::test]
    async fn a_copy_reports_a_missing_source_and_a_refusal() {
        use proximadb_object_store::fake_provider::FakeProvider;
        let fake = FakeProvider::new();
        let fs = over_store(crate::testing::fake_provider_store("b", &fake, None));
        let missing = fs.copy("s3://b/none", "s3://b/live").await.unwrap_err();
        assert!(
            matches!(&missing, FilesystemError::NotFound(path) if path == "s3://b/none"),
            "{missing:?}"
        );
        fake.seed("/b/staged", vec![1u8; 4]);
        fake.fail_next(1, 403);
        let refused = fs.copy("s3://b/staged", "s3://b/live").await.unwrap_err();
        assert!(
            matches!(refused, FilesystemError::PermissionDenied(_)),
            "{refused:?}"
        );
        assert_eq!(fake.received().len(), 2, "one request each");
    }

    /// The access tier reaches the stored object whichever way the file is sent,
    /// and a refused credential is not reported as a network fault.
    #[tokio::test]
    async fn an_uploaded_local_file_keeps_its_tier_and_reports_a_refusal() {
        use proximadb_object_store::fake_provider::FakeProvider;
        const PART: usize = 8 * 1024 * 1024;

        let memory = Arc::new(object_store::memory::InMemory::new());
        let fs = over_store(memory.clone());
        let options = FileOptions::for_access_tier(Some(ObjectAccessTier::Cool));
        let expected = fs.tier_attributes(options.as_ref());
        assert_eq!(expected.len(), 1, "the tier is one attribute");
        let dir = tempfile::tempdir().unwrap();
        let local = dir.path().join("segment");
        for bytes in [1234, PART + 1] {
            std::fs::write(&local, vec![7u8; bytes]).unwrap();
            fs.write_local_file("s3://uploads/segment", &local, options.clone())
                .await
                .unwrap();
            let stored = memory.get(&ObjPath::from("segment")).await.unwrap();
            assert_eq!(stored.attributes, expected, "{bytes} bytes");

            let fake = FakeProvider::new();
            let refused = over_store(crate::testing::fake_provider_store("uploads", &fake, None));
            fake.fail_next(1, 403);
            let error = refused
                .write_local_file("s3://uploads/segment", &local, None)
                .await
                .unwrap_err();
            assert!(
                matches!(error, FilesystemError::PermissionDenied(_)),
                "{bytes} bytes: {error:?}"
            );
        }
    }

    /// A file that is longer than its length said is refused, after at most one
    /// part and one byte of it, and nothing is uploaded. `/dev/zero` reports
    /// length 0 and never ends.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_local_file_that_grew_is_refused_without_reading_it_all() {
        use proximadb_object_store::fake_provider::FakeProvider;
        let fake = FakeProvider::new();
        let fs = over_store(crate::testing::fake_provider_store("uploads", &fake, None));
        let error = fs
            .write_local_file("s3://uploads/x", std::path::Path::new("/dev/zero"), None)
            .await
            .unwrap_err();
        assert!(
            matches!(&error, FilesystemError::InvalidOperation(text) if text.contains("8388609")),
            "{error:?}"
        );
        assert_eq!(fake.received(), []);
    }
}

#[cfg(all(test, any(feature = "aws", feature = "azure")))]
mod tests {
    use super::*;
    use object_store::memory::InMemory;

    /// What a back-end promises about the spec it hands to
    /// [`ObjectStoreFileSystem::from_spec`].
    struct Spec {
        /// Every path prefix the back-end accepts.
        accepted: &'static [&'static str],
        /// A path in another back-end's namespace.
        rejected: &'static str,
        /// The three words of the URL errors: "not {article} {name} path",
        /// "missing {part} in {name} path" and "bad {name} path".
        naming: (&'static str, &'static str, &'static str),
        /// What `filesystem_type` returns, and the scheme `list` reports
        /// entries under.
        identity: (&'static str, &'static str),
        /// The provider as `open_file` names it.
        provider: &'static str,
        /// Why `append` is refused.
        append_error: &'static str,
        /// The provider's spelling of the canonical `Archive` tier.
        archive_class: &'static str,
    }

    /// Read a built back-end's spec back out through the code that uses each
    /// field. Nothing is contacted: the back-end is built, not talked to, and
    /// `list` runs against an in-memory store. A spec field wired to the
    /// wrong constant fails here instead of at a cloud I/O boundary, which no
    /// unit test reaches.
    async fn assert_spec<B: ObjectStoreBackend>(
        fs: &ObjectStoreFileSystem<B>,
        type_name: &str,
        s: &Spec,
    ) {
        assert_eq!(format!("{fs:?}"), type_name);
        assert!(
            fs.as_any()
                .downcast_ref::<ObjectStoreFileSystem<B>>()
                .is_some()
        );
        assert_eq!(fs.filesystem_type(), s.identity.0);
        assert_eq!(fs.provider, s.provider);
        assert_eq!(fs.append_error, s.append_error);

        for scheme in s.accepted {
            let path = format!("{scheme}bucket/dir/key.bin");
            assert_eq!(
                fs.split(&path).unwrap(),
                ("bucket".to_string(), "dir/key.bin".to_string()),
                "{path}"
            );
        }
        assert!(fs.split(s.rejected).is_err(), "{}", s.rejected);
        let url_error = |path: &str| match fs.split(path) {
            Err(FilesystemError::InvalidPath(message)) => message,
            other => panic!("{path}: expected InvalidPath, got {other:?}"),
        };
        let (article, name, part) = s.naming;
        let root = s.accepted[0];
        // The scheme `list` reports, read through `list` itself: two objects in
        // an in-memory store, which is put into the back-end's cache for the
        // bucket the listing asks for.
        let store = Arc::new(InMemory::new());
        for name in ["a.bin", "b.bin"] {
            store
                .put(
                    &ObjPath::from(format!("dir/{name}")),
                    PutPayload::from_static(b"x"),
                )
                .await
                .unwrap();
        }
        fs.stores.insert("bucket".to_string(), store);
        let listed = fs.list(&format!("{root}bucket/dir/")).await.unwrap();
        assert_eq!(
            listed
                .iter()
                .map(|entry| entry.url.as_str())
                .collect::<Vec<_>>(),
            [
                format!("{}://bucket/dir/a.bin", s.identity.1),
                format!("{}://bucket/dir/b.bin", s.identity.1),
            ],
            "the scheme listed entries are reported under"
        );
        assert_eq!(
            url_error("relative/path"),
            format!("not {article} {name} path: relative/path")
        );
        assert_eq!(
            url_error(&format!("{root}bucket-only")),
            format!("missing {part} in {name} path: {root}bucket-only")
        );
        assert_eq!(
            url_error(&format!("{root}bucket/")),
            format!("bad {name} path: {root}bucket/")
        );
        assert_eq!(
            url_error(&format!("{root}/key")),
            format!("bad {name} path: {root}/key")
        );

        let tier = |storage_class: &str| {
            fs.tier_attributes(Some(&FileOptions {
                storage_class: Some(storage_class.to_string()),
                ..Default::default()
            }))
            .get(&Attribute::StorageClass)
            .map(|value| value.as_ref().to_string())
        };
        assert_eq!(tier("archive"), Some(s.archive_class.to_string()));
        assert!(fs.tier_attributes(None).is_empty());
        let unknown = FileOptions {
            storage_class: Some("not-a-tier".to_string()),
            ..Default::default()
        };
        assert!(
            fs.tier_attributes(Some(&unknown)).is_empty(),
            "an unknown class must fall back to the bucket / account default"
        );

        let key = format!("{root}bucket/key");
        match fs.append(&key, b"x").await.err() {
            Some(FilesystemError::InvalidOperation(message)) => assert_eq!(message, s.append_error),
            other => panic!("append: expected InvalidOperation, got {other:?}"),
        }
        match fs.open_file(&key, false).await.err() {
            Some(FilesystemError::InvalidOperation(message)) => assert_eq!(
                message,
                format!(
                    "streaming open_file is not supported on the {} backend",
                    s.provider
                )
            ),
            other => panic!("open_file: expected InvalidOperation, got {other:?}"),
        }
    }

    #[cfg(feature = "aws")]
    #[tokio::test]
    async fn s3_spec_reaches_the_shared_impl() {
        use super::super::aws_s3::{AwsS3Config, AwsS3FileSystem};

        let fs = AwsS3FileSystem::new(AwsS3Config::default()).await.unwrap();
        assert_spec(
            &fs,
            "AwsS3FileSystem",
            &Spec {
                accepted: &["s3://", "s3a://"],
                rejected: "abfs://container/blob",
                naming: ("an", "s3", "key"),
                identity: ("s3", "s3"),
                provider: "S3",
                append_error: "S3 objects do not support append",
                archive_class: "GLACIER",
            },
        )
        .await;
    }

    #[cfg(feature = "azure")]
    #[tokio::test]
    async fn azure_spec_reaches_the_shared_impl() {
        use super::super::azure_blob::{AzureBlobConfig, AzureBlobFileSystem};

        let fs = AzureBlobFileSystem::new(AzureBlobConfig::default())
            .await
            .unwrap();
        assert_spec(
            &fs,
            "AzureBlobFileSystem",
            &Spec {
                accepted: &["abfs://", "adls://", "az://", "azure://"],
                rejected: "s3://bucket/key",
                naming: ("an", "azure", "blob"),
                identity: ("adls", "az"),
                provider: "Azure",
                append_error: "block blobs do not support append",
                archive_class: "Archive",
            },
        )
        .await;
    }
}
