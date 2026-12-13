//! A provider owns this cache. Only complete, verified plans are admitted,
//! so a miss or eviction always returns to the original block reader.
use super::{
    BlockIndexEntry, DFResult, DataFusionError, FileSplit, FilesystemFactory, RecordBatch,
    SchemaRef, StringArray,
};
use proximadb_block_format::VerifiedTextStripe;
use proximadb_cache::{CacheBudget, CacheKey, CacheKind, TenantCache};
use std::{fmt, sync::Arc};

#[derive(Debug)]
pub(super) struct Stripe {
    pub offset: u64,
    pub size: u32,
    pub descriptor: VerifiedTextStripe,
}

pub(in crate::datafusion::engine_adapters) struct TextProjectionCache {
    plans: TenantCache<Arc<[Stripe]>>,
}

impl fmt::Debug for TextProjectionCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TextProjectionCache")
            .finish_non_exhaustive()
    }
}

impl TextProjectionCache {
    #[cfg(test)]
    pub(in crate::datafusion::engine_adapters) async fn evict_all(&self) -> usize {
        self.plans.sync().await;
        self.plans.purge_where(|_| true).await
    }

    pub(in crate::datafusion::engine_adapters) fn new(bytes: u64) -> Self {
        Self {
            plans: TenantCache::new(CacheBudget::new(bytes, bytes)),
        }
    }

    pub(super) fn key(tenant: Option<&str>, split: &FileSplit, column: i32) -> CacheKey {
        // The split set and schema are pinned for the provider's lifetime.
        let key = format!(
            "{column}:{:?}:{:?}:{}",
            split.object_size, split.etag, split.file_path
        );
        match tenant {
            Some(scope) => CacheKey::new(scope, CacheKind::Footer, key),
            None => CacheKey::shared(CacheKind::Footer, key),
        }
    }

    pub(super) async fn remember(&self, key: CacheKey, stripes: Vec<Stripe>) {
        let weight = size_of_val(stripes.as_slice()) + size_of::<CacheKey>() + key.key.len();
        if let Ok(weight) = u32::try_from(weight) {
            self.plans.insert(key, weight, stripes.into()).await;
        }
    }

    pub(super) async fn read(
        &self,
        key: &CacheKey,
        fs: &FilesystemFactory,
        path: &str,
        kept: &[&BlockIndexEntry],
        schema: &SchemaRef,
    ) -> DFResult<Option<Vec<RecordBatch>>> {
        let Some(stripes) = self.plans.get(key).await else {
            return Ok(None);
        };
        if stripes.len() != kept.len()
            || stripes
                .iter()
                .zip(kept)
                .any(|(s, b)| s.offset != b.offset || s.size != b.size)
        {
            return Ok(None);
        }
        let mut ranges = Vec::with_capacity(stripes.len());
        for stripe in stripes.iter() {
            let range = stripe.descriptor.range();
            if !range.is_empty() {
                let end = stripe
                    .offset
                    .checked_add(range.end)
                    .ok_or_else(|| DataFusionError::Execution("PAX text range overflow".into()))?;
                ranges.push(stripe.offset + range.start..end);
            }
        }
        let count = ranges.len();
        let buffers = if count == 0 {
            Vec::new()
        } else {
            fs.read_ranges_prefetch_resident(path, ranges)
                .await
                .map_err(|e| DataFusionError::Execution(format!("PAX text read: {e}")))?
        };
        if buffers.len() != count {
            return Err(DataFusionError::Execution(
                "PAX text range count mismatch".into(),
            ));
        }
        let mut buffers = buffers.iter();
        let mut batches = Vec::with_capacity(stripes.len());
        for stripe in stripes.iter() {
            let bytes = if stripe.descriptor.range().is_empty() {
                &[][..]
            } else {
                buffers
                    .next()
                    .ok_or_else(|| DataFusionError::Execution("missing PAX stripe".into()))?
                    .as_slice()
            };
            let values = stripe
                .descriptor
                .decode(bytes)
                .map_err(|e| DataFusionError::Execution(format!("PAX text decode: {e}")))?;
            batches.push(RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(StringArray::from(values))],
            )?);
        }
        Ok(Some(batches))
    }
}
