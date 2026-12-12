//! ADR-100 D3: the ownership decorator the factory wraps around every cloud
//! store.
//!
//! `WriteMultipart::put_part` spawns each part upload onto a `JoinSet`
//! (`object_store` 0.14.2 `src/upload.rs:215-217`), so the part's HTTP call
//! runs on a task without the caller's task-local billing scope. This
//! decorator captures the scope when the upload is created and re-enters it
//! inside every `put_part`, `complete` and `abort` future, so the scope travels
//! inside the spawned future. It counts nothing; every other method forwards.
//!
//! Its `Display` is `MeterOwnerStore(<inner>)`, and `strip_transparent_wrappers`
//! strips that prefix, so backend and conditional-replace detection see the
//! inner store unchanged.

use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use futures::future::BoxFuture;
use futures::stream::BoxStream;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions, UploadPart,
};

use crate::provider_meter::{CapturedOwner, MeterSinkSource, ProviderMeterSink};

/// The `Display` prefix `strip_transparent_wrappers` removes.
pub(crate) const METER_OWNER_STORE_PREFIX: &str = "MeterOwnerStore(";

/// See the module docs.
#[derive(Debug)]
pub struct MeterOwnerStore {
    inner: Arc<dyn ObjectStore>,
    sink: MeterSinkSource,
}

impl MeterOwnerStore {
    pub fn new(inner: Arc<dyn ObjectStore>, sink: MeterSinkSource) -> Self {
        Self { inner, sink }
    }
}

impl fmt::Display for MeterOwnerStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{METER_OWNER_STORE_PREFIX}{})", self.inner)
    }
}

/// Run `fut` inside `owner`'s scope through the sink, keeping its output.
async fn in_scope<'a, T: Send + 'a>(
    sink: &Arc<dyn ProviderMeterSink>,
    owner: Option<CapturedOwner>,
    fut: BoxFuture<'a, object_store::Result<T>>,
) -> object_store::Result<T> {
    let Some(owner) = owner else {
        return fut.await;
    };
    let mut out: Option<object_store::Result<T>> = None;
    {
        let slot = &mut out;
        sink.scope(
            owner,
            Box::pin(async move {
                *slot = Some(fut.await);
            }),
        )
        .await;
    }
    // The sink must drive the future to completion; one that drops it leaves
    // the upload's outcome unknown, which is reported, never invented.
    out.unwrap_or_else(|| {
        Err(object_store::Error::Generic {
            store: "MeterOwnerStore",
            source: "ProviderMeterSink::scope dropped the future it was given".into(),
        })
    })
}

#[derive(Debug)]
struct OwnedUpload {
    inner: Box<dyn MultipartUpload>,
    sink: Arc<dyn ProviderMeterSink>,
    owner: Option<CapturedOwner>,
}

#[async_trait]
impl MultipartUpload for OwnedUpload {
    fn put_part(&mut self, data: PutPayload) -> UploadPart {
        let part = self.inner.put_part(data);
        let Some(owner) = self.owner.clone() else {
            return part;
        };
        let sink = self.sink.clone();
        Box::pin(async move { in_scope(&sink, Some(owner), part).await })
    }

    async fn complete(&mut self) -> object_store::Result<PutResult> {
        let sink = self.sink.clone();
        let owner = self.owner.clone();
        in_scope(&sink, owner, self.inner.complete()).await
    }

    async fn abort(&mut self) -> object_store::Result<()> {
        let sink = self.sink.clone();
        let owner = self.owner.clone();
        in_scope(&sink, owner, self.inner.abort()).await
    }
}

#[async_trait]
impl ObjectStore for MeterOwnerStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        let Some(sink) = self.sink.resolve() else {
            return self.inner.put_multipart_opts(location, opts).await;
        };
        let owner = sink.capture();
        let inner = self.inner.put_multipart_opts(location, opts).await?;
        Ok(Box::new(OwnedUpload { inner, sink, owner }))
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(
        &self,
        from: &Path,
        to: &Path,
        options: RenameOptions,
    ) -> object_store::Result<()> {
        self.inner.rename_opts(from, to, options).await
    }
}
