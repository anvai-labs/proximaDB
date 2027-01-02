// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! TD-DELVEC-1 WI-3c-1c: the oid→segment→position resolve API + lazy-load.
//!
//! `resolve_oid_positions` (feature `cold-deletion-vectors`) is the
//! O(segments) delete-time scan: list the collection's `.pax` files, probe each
//! segment's cached resolver (`OidResolverCache`, WI-3c-1a/b), lazy-load on miss
//! (read the footer region via `fs.read_range`, mirroring Region-A/B). Returns
//! ALL hits (MVCC: an oid may be in >1 segment).

use crate::storage::engines::sst::segment_io::ResidentRangeRead as _;
use std::sync::Arc;

use anyhow::{Result, anyhow};
use proximadb_storage_common::oid_position_resolver::OidPositionResolver;
use proximadb_storage_common::pax_block::SEGMENT_MAGIC;
use proximadb_storage_common::segment_layout::{SEG_TAIL_LEN, SegmentFooterIndex};

use crate::storage::engines::sst::oid_resolver_cache::OidResolverCache;
use crate::storage::persistence::filesystem::FilesystemFactory;

/// Normalize a segment URL/path for set membership comparisons (such as
/// excluding freshly materialized `L0_recovery_*` segments regardless of
/// whether one caller produced `file:///tmp/...` and another `/tmp/...`).
#[cfg(feature = "cold-deletion-vectors")]
pub(crate) fn normalize_segment_path(path: &str) -> String {
    let stripped = path.strip_prefix("file://").unwrap_or(path);
    let trimmed = stripped.trim_end_matches('/');
    let mut collapsed = String::with_capacity(trimmed.len());
    let rest = if let Some((scheme, rest)) = trimmed.split_once("://") {
        collapsed.push_str(scheme);
        collapsed.push_str("://");
        rest
    } else {
        trimmed
    };
    let mut prev_slash = false;
    for ch in rest.chars() {
        if ch == '/' {
            if !prev_slash {
                collapsed.push('/');
            }
            prev_slash = true;
        } else {
            collapsed.push(ch);
            prev_slash = false;
        }
    }
    collapsed
}

/// A segment up to this size is decoded without asking for its id map: loading the map
/// takes two ranged reads, and reading the whole segment takes one.
const READ_WHOLE_BYTES: u64 = 1 << 20;

impl super::core::SstEngine {
    /// The resolver of the segment at `path`, of `size` bytes, kept in `cache`.
    async fn load_resolver_of(
        &self,
        path: &str,
        size: u64,
        cache: Option<&Arc<OidResolverCache>>,
    ) -> Result<Option<Arc<OidPositionResolver>>> {
        let loaded = read_segment_resolver_of_size(self.filesystem(), path, size).await?;
        if let (Some(cache), Some(resolver)) = (cache, &loaded) {
            cache_resolver(cache, path, resolver).await?;
        }
        Ok(loaded)
    }

    /// Whether the segment at `path`, of `size` bytes, may hold one of `ids`. `false`
    /// only when its id map says that it holds none. Without a usable map the answer is
    /// yes, and the read of the segment reports what is wrong with it.
    pub(crate) async fn may_hold_any(&self, path: &str, size: u64, ids: &[String]) -> bool {
        if !path.ends_with(".pax") {
            return true;
        }
        let cache = self.oid_resolver_cache.as_ref();
        // The filter of a segment's ids stays in the cache after its map made room.
        if cache.is_some_and(|cache| ids.iter().all(|id| cache.rules_out(path, id))) {
            return false;
        }
        // Nor is a segment asked again for a map that it does not have.
        if cache.is_some_and(|cache| cache.is_without_map(path)) {
            return true;
        }
        let loaded = match cache.and_then(|cache| cache.get(path)) {
            Some(resolver) => Ok(Some(resolver)),
            None if size <= READ_WHOLE_BYTES => return true,
            None => self.load_resolver_of(path, size, cache).await,
        };
        match loaded {
            Ok(Some(resolver)) => ids.iter().any(|id| resolver.position_of(id).is_some()),
            Ok(None) => {
                if let Some(cache) = cache {
                    cache.put_without_map(path.to_string());
                }
                true
            }
            Err(error) => {
                // A damaged map stays damaged; a read that failed may succeed next time.
                match cache.filter(|_| error.is::<UnusableMap>()) {
                    Some(cache) => {
                        tracing::warn!("{path}: lookups read the whole segment: {error:#}");
                        cache.put_without_map(path.to_string());
                    }
                    None => tracing::debug!("{path}: no id map, reading the segment: {error:#}"),
                }
                true
            }
        }
    }

    /// Snapshot all currently published `.pax` segment URLs for `collection_id`.
    ///
    /// TD-DELVEC-2 Step 1: write paths call this BEFORE appending to the WAL so
    /// post-append supersede marking probes ONLY segments that existed before
    /// the write. Because `.pax` segments are immutable write-once objects with
    /// unique paths, any segment materialized at or after the WAL append is
    /// structurally absent from this snapshot and can never be self-deleted.
    #[cfg(feature = "cold-deletion-vectors")]
    pub async fn list_pax_segments(&self, collection_id: &str) -> Result<Vec<String>> {
        let files = self.list_collection_files(collection_id).await?;
        Ok(files.into_iter().filter(|p| p.ends_with(".pax")).collect())
    }

    /// Resolve `oid` to `(segment_path, position)` hits across an explicit slice
    /// of `.pax` segment paths (avoiding per-OID directory re-listings and
    /// enforcing caller-supplied eligibility such as pre-append snapshots or
    /// recovery exclusions). If a segment in `segments` was concurrently retired
    /// from storage before its resolver could be loaded, it is skipped without
    /// aborting resolution across the remaining segments.
    #[cfg(feature = "cold-deletion-vectors")]
    pub async fn resolve_oid_positions_in_segments(
        &self,
        segments: &[String],
        oid: &str,
    ) -> Result<Vec<(String, u32)>> {
        let Some(ref cache) = self.oid_resolver_cache else {
            return Ok(Vec::new()); // cache disabled → tombstone fallback
        };
        let mut hits = Vec::new();
        for path in segments {
            if !path.ends_with(".pax") {
                continue;
            }
            let resolver = match self.get_or_load_resolver(path, cache).await {
                Ok(r) => r,
                Err(e) => {
                    // A concurrent compaction may have retired a pre-snapshotted
                    // segment between the snapshot and this probe. Skip gone
                    // segments; propagate genuine errors on still-live segments.
                    let gone = self
                        .filesystem()
                        .get_filesystem(path)
                        .ok()
                        .map(|fs| async move { matches!(fs.exists(path).await, Ok(false)) });
                    if let Some(check) = gone
                        && check.await
                    {
                        continue;
                    }
                    return Err(e);
                }
            };
            if let Some(resolver) = resolver
                && let Some(pos) = resolver.position_of(oid)
            {
                hits.push((path.clone(), pos));
            }
        }
        Ok(hits)
    }

    /// The resolver of a segment whose footer is known, from the cache or its region.
    /// `None`: the segment has none.
    pub(crate) async fn segment_resolver(
        &self,
        path: &str,
        footer: &SegmentFooterIndex,
    ) -> Result<Option<Arc<OidPositionResolver>>> {
        let cache = self.oid_resolver_cache.as_ref();
        if let Some(resolver) = cache.and_then(|cache| cache.get(path)) {
            return Ok(Some(resolver));
        }
        let fs = self.filesystem().get_filesystem(path)?;
        let loaded = read_resolver_region(fs.as_ref(), path, footer).await?;
        if let (Some(cache), Some(resolver)) = (cache, &loaded) {
            cache_resolver(cache, path, resolver).await?;
        }
        Ok(loaded)
    }

    /// TD-DELVEC-1 WI-3c: resolve an oid to all `(segment_path, position)` hits
    /// across the collection's cold `.pax` segments. O(segments) in-memory probes
    /// (cache hits) + lazy footer-region reads on miss. Returns ALL hits (MVCC).
    #[cfg(feature = "cold-deletion-vectors")]
    pub async fn resolve_oid_positions(
        &self,
        collection_id: &str,
        oid: &str,
    ) -> Result<Vec<(String, u32)>> {
        let segments = self.list_pax_segments(collection_id).await?;
        self.resolve_oid_positions_in_segments(&segments, oid).await
    }

    /// Cache-then-lazy-load a segment's resolver. On cache miss, reads the
    /// footer region via `fs.read_range` (mirrors Region-A/B) + deserializes.
    async fn get_or_load_resolver(
        &self,
        path: &str,
        cache: &Arc<OidResolverCache>,
    ) -> Result<Option<Arc<OidPositionResolver>>> {
        if let Some(r) = cache.get(path) {
            return Ok(Some(r)); // HIT
        }
        let loaded = self.read_resolver(path).await?;
        if let Some(ref r) = loaded {
            cache_resolver(cache, path, r).await?;
        }
        Ok(loaded)
    }

    /// Lazy-load a resolver from the segment's footer region. Reads the tail
    /// `[footer_len u64 | SEGMENT_MAGIC 8B]` to locate the footer, then the
    /// footer body (→ `opr_off`/`opr_len`), then the region bytes → deserialize
    /// (CRC-validated). Returns `None` if the segment has no resolver region
    /// (`opr_len == 0` → tombstone fallback) or isn't a coalesced PAX segment.
    async fn read_resolver(&self, path: &str) -> Result<Option<Arc<OidPositionResolver>>> {
        read_segment_resolver(self.filesystem(), path).await
    }
}

/// Put a resolver in the cache. That hashes every id, so not on the async worker.
async fn cache_resolver(
    cache: &Arc<OidResolverCache>,
    path: &str,
    resolver: &Arc<OidPositionResolver>,
) -> Result<()> {
    let (cache, path, resolver) = (cache.clone(), path.to_string(), resolver.clone());
    Ok(tokio::task::spawn_blocking(move || cache.put(path, resolver)).await?)
}

/// The end of a segment that one read takes: the footer and its tail lie in it.
const TAIL_READ_BYTES: u64 = 64 << 10;

/// Lazy-load a resolver from the segment's footer region — a free fn usable by
/// callers that don't hold an `SstEngine` (e.g. compaction, TD-DELVEC-1 WI-6).
/// Reads the tail `[footer_len u64 | SEGMENT_MAGIC 8B]` to locate the footer,
/// then the footer body (→ `opr_off`/`opr_len`), then the region bytes →
/// deserialize (CRC-validated). Returns `None` if the segment has no resolver
/// region (`opr_len == 0` → tombstone fallback) or isn't a coalesced PAX segment.
pub async fn read_segment_resolver(
    filesystem: &FilesystemFactory,
    path: &str,
) -> Result<Option<Arc<OidPositionResolver>>> {
    let fs = filesystem
        .get_filesystem(path)
        .map_err(|e| anyhow!("resolver load: filesystem for {path}: {e:?}"))?;

    // File size (to read the tail). A resident segment answers from its
    // copy (TD-TIER-1 SC4-4: no HEAD on a READY collection).
    let file_size = fs
        .object_size_resident(path)
        .await
        .map_err(|e| anyhow!("resolver load: metadata for {path}: {e:?}"))?;
    read_segment_resolver_of_size(filesystem, path, file_size).await
}

/// [`read_segment_resolver`] of a segment whose size the caller knows: one read of its
/// end, and one of the region.
async fn read_segment_resolver_of_size(
    filesystem: &FilesystemFactory,
    path: &str,
    file_size: u64,
) -> Result<Option<Arc<OidPositionResolver>>> {
    let storage_url = path.to_string();
    let fs = filesystem
        .get_filesystem(&storage_url)
        .map_err(|e| anyhow!("resolver load: filesystem for {storage_url}: {e:?}"))?;
    if file_size < SEG_TAIL_LEN as u64 {
        return Ok(None); // too small
    }

    // The end of the file: [footer | footer_len u64 | SEGMENT_MAGIC 8B].
    let end_len = file_size.min(TAIL_READ_BYTES);
    let end = fs
        .read_range_resident(&storage_url, file_size - end_len, end_len)
        .await
        .map_err(|e| anyhow!("resolver load: tail read for {storage_url}: {e:?}"))?;
    let Some((body, tail)) = end.split_last_chunk::<{ SEG_TAIL_LEN }>() else {
        return Ok(None);
    };
    if &tail[8..] != SEGMENT_MAGIC {
        return Ok(None); // not a coalesced PAX segment
    }
    let footer_len_bytes: [u8; 8] = tail[..8]
        .try_into()
        .map_err(|_| anyhow!("resolver load: bad tail for {storage_url}"))?;
    let footer_len = u64::from_le_bytes(footer_len_bytes);
    let tail_off = file_size - SEG_TAIL_LEN as u64;
    if footer_len == 0 || tail_off < footer_len {
        return Ok(None);
    }
    let footer_bytes = match body.len().checked_sub(footer_len as usize) {
        Some(from) => body[from..].to_vec(),
        None => fs
            .read_range_resident(&storage_url, tail_off - footer_len, footer_len)
            .await
            .map_err(|e| anyhow!("resolver load: footer read for {storage_url}: {e:?}"))?,
    };
    let footer = SegmentFooterIndex::parse(&footer_bytes).map_err(|e| {
        UnusableMap(format!(
            "resolver load: footer parse for {storage_url}: {e}"
        ))
    })?;

    read_resolver_region(fs.as_ref(), &storage_url, &footer).await
}

/// What the segment holds where its map should be does not read as one.
#[derive(Debug)]
struct UnusableMap(String);

impl std::fmt::Display for UnusableMap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for UnusableMap {}

/// Read a resolver region that a parsed footer names. `None`: the footer names none.
async fn read_resolver_region(
    fs: &dyn proximadb_storage_filesystem_types::FileSystem,
    storage_url: &str,
    footer: &SegmentFooterIndex,
) -> Result<Option<Arc<OidPositionResolver>>> {
    // No resolver region → None (tombstone fallback).
    if footer.opr_len == 0 {
        return Ok(None);
    }

    // Read + deserialize the resolver region (CRC-validated by deserialize).
    let region = fs
        .read_range_resident(storage_url, footer.opr_off, footer.opr_len)
        .await
        .map_err(|e| anyhow!("resolver load: region read for {storage_url}: {e:?}"))?;
    // Sorts every id, so not on the async worker.
    let resolver = tokio::task::spawn_blocking(move || OidPositionResolver::deserialize(&region))
        .await?
        .map_err(|e| UnusableMap(format!("resolver load: deserialize for {storage_url}: {e}")))?;
    Ok(Some(Arc::new(resolver)))
}
