// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! TD-DELVEC-1 WI-3a-remaining-A: the per-segment **deletion-vector store** —
//! the durable, CAS'd home for the post-seal-mutable DVs.
//!
//! Immutable cold segments are sealed once and never rewritten; a cold delete
//! *overlays* a position bit on them. That mutable overlay cannot live in the
//! immutable segment, so it lives **here** — one `VersionedDeletionVector` per
//! segment, keyed by segment path, persisted as a co-located `{path}.dv` file
//! (TD §9.4/§10: the *resolver* is immutable → a footer region; the *DV* is
//! post-write-mutable → this external CAS'd store).
//!
//! Mirrors three landed patterns:
//! - `OidResolverCache` — the sharded `HashMap` keyed by segment path.
//! - `SstManifest` — `write_atomic` (temp+rename) durability + the monotonic
//!   manifest-version bump.
//! - `VersionedDeletionVector` — the MVCC bits themselves.
//!
//! **CAS = the in-process shard lock + `write_atomic`.** A `mark_deleted` holds
//! the shard's **write** lock across mutate→persist, so concurrent deletes on the
//! same segment serialize through the I/O (no lost bit). This is the same
//! single-replica model `SstManifest` uses (its `TransactionCoordinator` is
//! `#[allow(dead_code)]`); a true cross-replica CAS (object-store conditional
//! PUT) is the TD-0007 shared-ledger open item.
//!
//! **`tokio::sync::RwLock`** (not `std::sync`, as the sibling caches use) because
//! the lock is held across the async `write_atomic` — a std guard held across an
//! await trips `clippy::await_holding_lock` and can stall the runtime.
//!
//! **Disk-authoritative**: every mutation durably `write_atomic`s the `.dv`, so
//! the in-memory map is a lazy-loaded cache of disk ⇒ restart-safe (reload via
//! `load`) and could evict+reload. No eviction/budget for the MVP — the store is
//! bounded by segment count (unlike the byte-budgeted resolver cache).
//!
//! Wired end-to-end (TD-DELVEC-1 WI-3b..WI-6): the delete path sets bits
//! (`legacy.rs`), recovery re-marks them (`reconcile_deletion_vectors`),
//! merge-on-read consults them (`search_pax_file_exact` + `try_pax_cascade`),
//! and compaction reads + retires them (`build_deleted_oids` + retire loop).
//! Feature-gated `cold-deletion-vectors`.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Result, anyhow};
use tokio::sync::RwLock;

use proximadb_storage_common::deletion_vector::VersionedDeletionVector;

use proximadb_storage_ports::FilesystemPort;

/// Shard count — a delete on segment S contends only with other deletes on S,
/// never with deletes on other segments (TD §10.4: "one contention point for
/// every delete" is the anti-pattern a single global lock recreates).
const DV_STORE_SHARDS: usize = 16;

/// TD-CACHE-10: how long a resident DV serves before `load` re-stats the
/// shared `.dv` sidecar. Bounds cross-pod staleness (another pod's
/// `mark_deleted` lands in shared storage; the resident map never saw it)
/// without any transport — the sidecar is disk-authoritative and replacing
/// the resident DV with the disk state loses nothing (local marks persist
/// immediately under the same lock; `mark_deleted` is earliest-generation-
/// wins idempotent).
const DV_SIDECAR_RECHECK: std::time::Duration = std::time::Duration::from_secs(30);

/// Durable, CAS'd, per-segment store of `VersionedDeletionVector`s, keyed by
/// segment path — the single external, mutable artifact F3v needs.
pub struct DeletionVectorStore {
    shards: Box<[RwLock<HashMap<String, DvEntry>>]>,
    filesystem: Arc<dyn FilesystemPort>,
}

struct DvEntry {
    dv: VersionedDeletionVector,
    /// Monotonic manifest version (§7.2-3), bumped per mutation.
    version: u64,
    /// When this entry was loaded/last confirmed against the shared sidecar
    /// (TD-CACHE-10 staleness re-check).
    loaded_at: std::time::Instant,
    /// Last serialized `.dv` bytes known to be durable on shared storage; used
    /// as the `expected` precondition for cross-pod `compare_exchange` CAS
    /// (cloud adapters still read the current object/ETag inside
    /// `compare_exchange`) so contended pods reload and merge instead of
    /// clobbering each other's delete bits.
    persisted_bytes: Option<Vec<u8>>,
}

/// Bounded cross-pod / directory-lock CAS retries before surfacing contention
/// to the caller.
const MAX_DV_CAS_ATTEMPTS: usize = 12;

/// Bounded exponential backoff with small deterministic per-segment jitter so
/// concurrent `LocalFileSystem::compare_exchange` calls on different segments
/// sharing `{parent_dir}/access.lock` (non-blocking `flock` across fsyncs) do
/// not burn all retries inside a single fsync window.
fn dv_cas_retry_backoff(segment_path: &str, attempt: usize) -> std::time::Duration {
    use std::hash::{Hash, Hasher};
    let base_ms = 5u64.saturating_mul(1u64 << attempt.min(4));
    let mut h = std::collections::hash_map::DefaultHasher::new();
    segment_path.hash(&mut h);
    attempt.hash(&mut h);
    let jitter_ms = h.finish() % 5;
    std::time::Duration::from_millis(base_ms + jitter_ms)
}

impl DeletionVectorStore {
    pub fn new(filesystem: Arc<dyn FilesystemPort>) -> Self {
        let shards = (0..DV_STORE_SHARDS)
            .map(|_| RwLock::new(HashMap::new()))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self { shards, filesystem }
    }

    /// Canonicalize the in-memory shard key for a segment path so callers that
    /// pass a raw local path (`/tmp/.../seg.pax`) and callers that pass a
    /// `file://` URL (`file:///tmp/.../seg.pax`) share the same in-memory
    /// entry — preventing stale resident DVs after compaction retirement or
    /// cross-surface `mark_deleted` / `is_deleted_as_of` probes. Cloud URLs
    /// (`s3://`, `az://`, `gs://`, etc.) preserve their scheme while
    /// collapsing duplicate `/` and trimming trailing `/` in the path portion
    /// (matching `oid_resolve::normalize_segment_path`).
    fn canonical_segment_key(segment_path: &str) -> std::borrow::Cow<'_, str> {
        let stripped = segment_path.strip_prefix("file://").unwrap_or(segment_path);
        let (prefix, rest) = if let Some(idx) = stripped.find("://") {
            (&stripped[..idx + 3], &stripped[idx + 3..])
        } else {
            ("", stripped)
        };
        let needs_normalize = rest.contains("//") || (rest.len() > 1 && rest.ends_with('/'));
        if !needs_normalize {
            return std::borrow::Cow::Borrowed(stripped);
        }
        let mut normalized = String::with_capacity(stripped.len());
        normalized.push_str(prefix);
        let mut prev_slash = false;
        for ch in rest.chars() {
            if ch == '/' {
                if !prev_slash {
                    normalized.push('/');
                }
                prev_slash = true;
            } else {
                normalized.push(ch);
                prev_slash = false;
            }
        }
        if normalized.len() > prefix.len() + 1 && normalized.ends_with('/') {
            normalized.pop();
        }
        std::borrow::Cow::Owned(normalized)
    }

    fn shard_for(&self, path: &str) -> &RwLock<HashMap<String, DvEntry>> {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        path.hash(&mut h);
        &self.shards[(h.finish() as usize) % self.shards.len()]
    }

    /// The `.dv` file path co-located with the segment.
    fn dv_path(segment_path: &str) -> String {
        format!("{segment_path}.dv")
    }

    /// Read a segment's DV and raw bytes from storage, if a `.dv` exists
    /// (`None` if absent — no deletes yet). Propagates a real I/O / deserialize
    /// error: the DV is *authoritative*, so a transient read failure must NOT
    /// be treated as "empty" or a subsequent mark would silently clobber real
    /// bits.
    async fn load_dv_from_disk(
        &self,
        segment_path: &str,
    ) -> Result<Option<(VersionedDeletionVector, Vec<u8>)>> {
        let dv_path = Self::dv_path(segment_path);
        let fs = self
            .filesystem
            .get_filesystem(&dv_path)
            .map_err(|e| anyhow!("dv load: filesystem for {dv_path}: {e:?}"))?;
        let exists = fs
            .exists(&dv_path)
            .await
            .map_err(|e| anyhow!("dv load: exists for {dv_path}: {e:?}"))?;
        if !exists {
            return Ok(None);
        }
        let bytes = fs
            .read(&dv_path)
            .await
            .map_err(|e| anyhow!("dv load: read for {dv_path}: {e:?}"))?;
        let dv = VersionedDeletionVector::deserialize(&bytes)
            .map_err(|e| anyhow!("dv load: deserialize for {dv_path}: {e}"))?;
        Ok(Some((dv, bytes)))
    }

    /// Atomically persist a segment's DV bytes (temp+rename, crash-safe).
    async fn persist_dv(&self, dv_path: &str, data: Vec<u8>) -> Result<()> {
        let fs = self
            .filesystem
            .get_filesystem(dv_path)
            .map_err(|e| anyhow!("dv persist: filesystem for {dv_path}: {e:?}"))?;
        let strategy =
            proximadb_storage_common::write_strategy::WriteStrategyFactory::create_metadata_strategy(
                &*fs, None,
            )
            .map_err(|e| anyhow!("dv persist: write strategy: {e}"))?;
        let write_options = strategy
            .create_file_options(&*fs, dv_path)
            .map_err(|e| anyhow!("dv persist: file options: {e}"))?;
        fs.write_atomic(dv_path, &data, Some(write_options))
            .await
            .map_err(|e| anyhow!("dv persist: write_atomic for {dv_path}: {e:?}"))?;
        Ok(())
    }

    /// Mark `position` deleted at generation `generation` (the delete's WAL LSN)
    /// in the segment's DV, persisting atomically. Returns `true` if newly marked
    /// (idempotent: a row is deleted once, earliest generation wins).
    ///
    /// Holds the shard write lock across mutate→persist so same-pod deletes
    /// serialize. When the underlying `FileSystem` supports conditional
    /// replacement (`compare_exchange`), cross-pod concurrent deletes also CAS
    /// against the last durable bytes and reload+merge on conflict so neither
    /// pod's delete bits can be lost.
    pub async fn mark_deleted(
        &self,
        segment_path: &str,
        position: u32,
        generation: u64,
    ) -> Result<bool> {
        let dv_path = Self::dv_path(segment_path);
        let fs = self
            .filesystem
            .get_filesystem(&dv_path)
            .map_err(|e| anyhow!("dv mark_deleted: filesystem for {dv_path}: {e:?}"))?;
        let key = Self::canonical_segment_key(segment_path);
        let mut shard = self.shard_for(&key).write().await;

        if fs.supports_conditional_replace() {
            for attempt in 0..MAX_DV_CAS_ATTEMPTS {
                let (mut dv, expected_bytes) = if attempt == 0
                    && let Some(entry) = shard.get(key.as_ref())
                {
                    (entry.dv.clone(), entry.persisted_bytes.clone())
                } else {
                    match self.load_dv_from_disk(segment_path).await? {
                        Some((disk_dv, raw)) => (disk_dv, Some(raw)),
                        None => (VersionedDeletionVector::new(), None),
                    }
                };
                let newly = dv.mark_deleted(position, generation);
                let new_bytes = dv
                    .serialize()
                    .map_err(|e| anyhow!("dv mark_deleted: serialize for {dv_path}: {e}"))?;
                let swapped = fs
                    .compare_exchange(&dv_path, expected_bytes.as_deref(), &new_bytes, &[])
                    .await
                    .map_err(|e| {
                        anyhow!("dv mark_deleted: compare_exchange for {dv_path}: {e:?}")
                    })?;
                if swapped {
                    let prev_version = shard.get(key.as_ref()).map(|e| e.version).unwrap_or(0);
                    shard.insert(
                        key.into_owned(),
                        DvEntry {
                            dv,
                            version: prev_version.wrapping_add(1),
                            loaded_at: std::time::Instant::now(),
                            persisted_bytes: Some(new_bytes),
                        },
                    );
                    return Ok(newly);
                }
                if attempt + 1 < MAX_DV_CAS_ATTEMPTS {
                    tokio::time::sleep(dv_cas_retry_backoff(&key, attempt)).await;
                }
            }
            return Err(anyhow!(
                "dv mark_deleted: CAS conflict persisted after {MAX_DV_CAS_ATTEMPTS} attempts for {dv_path}"
            ));
        }

        // Fallback for filesystems without conditional replace (e.g. encrypted
        // local FS or minimal test mocks): shard-lock serialization + atomic write.
        if !shard.contains_key(key.as_ref())
            && let Some((dv, raw)) = self.load_dv_from_disk(segment_path).await?
        {
            shard.insert(
                key.as_ref().to_string(),
                DvEntry {
                    dv,
                    version: 0,
                    loaded_at: std::time::Instant::now(),
                    persisted_bytes: Some(raw),
                },
            );
        }
        let entry = shard.entry(key.into_owned()).or_insert_with(|| DvEntry {
            dv: VersionedDeletionVector::new(),
            version: 0,
            loaded_at: std::time::Instant::now(),
            persisted_bytes: None,
        });
        let newly = entry.dv.mark_deleted(position, generation);
        entry.version = entry.version.wrapping_add(1);
        let data = entry
            .dv
            .serialize()
            .map_err(|e| anyhow!("dv mark_deleted: serialize for {dv_path}: {e}"))?;
        // Persist under the held lock → same-segment deletes serialize through
        // the I/O. A write_atomic failure propagates as Err (fail-closed: the
        // delete path does not report success with an un-persisted bit).
        self.persist_dv(&dv_path, data.clone()).await?;
        entry.persisted_bytes = Some(data);
        entry.loaded_at = std::time::Instant::now();
        Ok(newly)
    }

    /// Warm a segment's DV into memory from disk (the read-path pre-scan step).
    /// Idempotent; a no-op if no `.dv` exists. WI-4 merge-on-read calls this once
    /// per segment before `is_deleted_as_of` probes.
    pub async fn load(&self, segment_path: &str) -> Result<()> {
        self.load_inner(segment_path, false).await
    }

    /// Unconditionally refresh a segment's DV from disk, bypassing the
    /// `DV_SIDECAR_RECHECK` TTL window. Compaction calls this before retiring
    /// input segments so cross-pod durable DV bits written within the 30s
    /// recheck window are never dropped when the input `.dv` sidecar is removed.
    pub async fn reload(&self, segment_path: &str) -> Result<()> {
        self.load_inner(segment_path, true).await
    }

    async fn load_inner(&self, segment_path: &str, force_refresh: bool) -> Result<()> {
        let key = Self::canonical_segment_key(segment_path);
        let mut shard = self.shard_for(&key).write().await;
        if let Some(entry) = shard.get_mut(key.as_ref()) {
            // TD-CACHE-10: resident entries older than the recheck window are
            // re-confirmed against the shared sidecar — another pod's
            // mark_deleted writes the same `.dv` file, and the resident map
            // would otherwise never see the new bits. `force_refresh` bypasses
            // this window for compaction input reads.
            if !force_refresh && entry.loaded_at.elapsed() < DV_SIDECAR_RECHECK {
                return Ok(());
            }
            if let Some((dv, raw)) = self.load_dv_from_disk(segment_path).await? {
                entry.dv = dv;
                entry.persisted_bytes = Some(raw);
            }
            entry.loaded_at = std::time::Instant::now();
            return Ok(());
        }
        if let Some((dv, raw)) = self.load_dv_from_disk(segment_path).await? {
            shard.insert(
                key.into_owned(),
                DvEntry {
                    dv,
                    version: 0,
                    loaded_at: std::time::Instant::now(),
                    persisted_bytes: Some(raw),
                },
            );
        }
        Ok(())
    }

    /// Whether `position` is deleted as of `snapshot_lsn` (MVCC). Takes the shard
    /// READ lock and does NO I/O (the entry must be warmed via `load` /
    /// `mark_deleted` first); returns `false` for a not-yet-loaded segment.
    pub async fn is_deleted_as_of(
        &self,
        segment_path: &str,
        position: u32,
        snapshot_lsn: u64,
    ) -> bool {
        let key = Self::canonical_segment_key(segment_path);
        let shard = self.shard_for(&key).read().await;
        match shard.get(key.as_ref()) {
            Some(entry) => entry.dv.is_deleted_as_of(position, snapshot_lsn),
            None => false,
        }
    }

    /// A clone of the segment's DV (for compaction carry, WI-6), if resident.
    pub async fn get(&self, segment_path: &str) -> Option<VersionedDeletionVector> {
        let key = Self::canonical_segment_key(segment_path);
        let shard = self.shard_for(&key).read().await;
        shard.get(key.as_ref()).map(|e| e.dv.clone())
    }

    /// The segment's manifest version (mutations applied) — diagnostics + the
    /// surface a future cross-replica CAS keys on. `None` if not resident.
    pub async fn manifest_version(&self, segment_path: &str) -> Option<u64> {
        let key = Self::canonical_segment_key(segment_path);
        let shard = self.shard_for(&key).read().await;
        shard.get(key.as_ref()).map(|e| e.version)
    }

    /// Retire a segment's DV — drop the in-memory entry and delete the `.dv` file
    /// (compaction retire, after the carry). Idempotent: a missing file is OK.
    pub async fn remove(&self, segment_path: &str) -> Result<()> {
        {
            let key = Self::canonical_segment_key(segment_path);
            let mut shard = self.shard_for(&key).write().await;
            shard.remove(key.as_ref());
        }
        let dv_path = Self::dv_path(segment_path);
        let fs = self
            .filesystem
            .get_filesystem(&dv_path)
            .map_err(|e| anyhow!("dv remove: filesystem for {dv_path}: {e:?}"))?;
        match fs.delete(&dv_path).await {
            Ok(()) => Ok(()),
            Err(_) => {
                // A missing file (segment never had deletes, or already retired)
                // is success; anything still present is a real failure.
                let still_exists = fs.exists(&dv_path).await.unwrap_or(false);
                if still_exists {
                    Err(anyhow!("dv remove: delete failed for {dv_path}"))
                } else {
                    Ok(())
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    /// A store over a fresh temp dir (mirrors `create_test_manifest`,
    /// manifest.rs:466-475). The temp dir is returned so the caller keeps it
    /// alive for the test's lifetime.
    async fn make_store() -> (DeletionVectorStore, TempDir, String) {
        let temp_dir = TempDir::new().expect("tempdir");
        let filesystem = crate::test_local_port::local_port::local_port();
        let base = format!("file://{}", temp_dir.path().display());
        (DeletionVectorStore::new(filesystem), temp_dir, base)
    }

    /// TD-CACHE-10 test hook: age a resident entry past the recheck window
    /// without sleeping.
    #[cfg(test)]
    async fn force_expire(store: &DeletionVectorStore, segment_path: &str) {
        let key = DeletionVectorStore::canonical_segment_key(segment_path);
        let mut shard = store.shard_for(&key).write().await;
        if let Some(entry) = shard.get_mut(key.as_ref()) {
            entry.loaded_at = std::time::Instant::now()
                .checked_sub(DV_SIDECAR_RECHECK * 2)
                .unwrap_or_else(std::time::Instant::now);
        }
    }

    #[tokio::test]
    async fn canonical_key_unifies_file_scheme_and_raw_local_path() {
        let (store, _tmp, base) = make_store().await;
        let file_url = format!("{base}/seg.pax");
        let raw_path = file_url.strip_prefix("file://").unwrap_or(&file_url);

        assert!(store.mark_deleted(&file_url, 4, 42).await.expect("mark"));
        assert!(
            store.is_deleted_as_of(raw_path, 4, 42).await,
            "raw local path must see mark written under file:// URL"
        );
        assert!(store.get(raw_path).await.is_some());

        // Retiring via the raw local path (as compaction inputs often arrive)
        // must evict the in-memory entry created under the `file://` URL.
        store.remove(raw_path).await.expect("remove");
        assert!(
            store.get(&file_url).await.is_none(),
            "in-memory entry must be evicted across file:// vs raw path"
        );
        assert!(!store.is_deleted_as_of(&file_url, 4, u64::MAX).await);
    }

    /// Seed a two-pod shared-sidecar fixture: Pod A writes pos 1 (LSN 10) and
    /// warms its cache; Pod B (fresh store on the same directory) durably marks
    /// pos 2 (LSN 20) on disk so Pod A's resident cache is now stale within TTL.
    async fn seed_cross_pod_stale_resident() -> (DeletionVectorStore, TempDir, String) {
        let (store_a, tmp, base) = make_store().await;
        let seg = format!("{base}/seg.pax");

        assert!(store_a.mark_deleted(&seg, 1, 10).await.expect("mark"));
        store_a.load(&seg).await.expect("load");

        let filesystem = crate::test_local_port::local_port::local_port();
        let store_b = DeletionVectorStore::new(filesystem);
        store_b.load(&seg).await.expect("pod B load");
        assert!(store_b.mark_deleted(&seg, 2, 20).await.expect("pod B mark"));

        (store_a, tmp, seg)
    }

    #[tokio::test]
    async fn reload_bypasses_sidecar_recheck_ttl_for_cross_pod_visibility() {
        let (store_a, _tmp, seg) = seed_cross_pod_stale_resident().await;
        let version_before = store_a.manifest_version(&seg).await;

        // Plain load() stays within TTL and does not see pos 2 yet.
        store_a.load(&seg).await.expect("cached load");
        assert!(
            !store_a.is_deleted_as_of(&seg, 2, 25).await,
            "load() within TTL must keep cached view"
        );

        // Compaction's reload() bypasses TTL and immediately observes pos 2
        // without clobbering pos 1 or resetting the local manifest version.
        store_a.reload(&seg).await.expect("forced reload");
        assert!(
            store_a.is_deleted_as_of(&seg, 2, 25).await,
            "reload() must immediately observe cross-pod bit within TTL"
        );
        assert!(
            store_a.is_deleted_as_of(&seg, 1, 25).await,
            "own bit must stay intact after reload()"
        );
        assert_eq!(store_a.manifest_version(&seg).await, version_before);
    }

    /// TD-CACHE-10: a cross-pod delete lands in the shared `.dv` sidecar; a
    /// resident entry must refresh after the recheck window so `is_deleted_
    /// as_of` sees the other pod's bit. Within the window the old view is
    /// served (documented bounded staleness).
    #[tokio::test]
    async fn sidecar_recheck_sees_cross_pod_deletes_after_ttl() {
        let (store_a, tmp, seg) = seed_cross_pod_stale_resident().await;

        // Pod A within the recheck window: still the old view (bounded
        // staleness — pos 2 not yet visible).
        assert!(!store_a.is_deleted_as_of(&seg, 2, 25).await, "within TTL");

        // Pod A past the window: load re-confirms against the sidecar and
        // the cross-pod bit becomes visible.
        force_expire(&store_a, &seg).await;
        store_a.load(&seg).await.expect("re-confirm load");
        assert!(
            store_a.is_deleted_as_of(&seg, 2, 25).await,
            "post-recheck the cross-pod bit is visible"
        );
        assert!(
            store_a.is_deleted_as_of(&seg, 1, 25).await,
            "own bit unaffected by the refresh"
        );
        drop(tmp);
    }

    #[tokio::test]
    async fn mark_persists_and_survives_reload() {
        let (store, tmp, base) = make_store().await;
        let seg = format!("{base}/seg.pax");
        assert!(store.mark_deleted(&seg, 3, 10).await.expect("mark"));
        assert!(store.is_deleted_as_of(&seg, 3, 10).await);

        // Simulate restart: a fresh store over the SAME dir (temp dir kept alive).
        let filesystem = crate::test_local_port::local_port::local_port();
        let store2 = DeletionVectorStore::new(filesystem);
        // Not loaded yet → returns false (entry not resident).
        assert!(
            !store2.is_deleted_as_of(&seg, 3, 10).await,
            "not loaded yet → not deleted"
        );
        // After load, the persisted bit is visible (disk-authoritative).
        store2.load(&seg).await.expect("load");
        assert!(
            store2.is_deleted_as_of(&seg, 3, 10).await,
            "loaded from disk → visible"
        );
        drop(tmp);
    }

    #[tokio::test]
    async fn is_deleted_as_of_is_mvcc_snapshot_correct() {
        let (store, _tmp, base) = make_store().await;
        let seg = format!("{base}/seg.pax");
        // pos 2 deleted @ LSN 10, pos 5 @ LSN 20.
        assert!(store.mark_deleted(&seg, 2, 10).await.expect("mark"));
        assert!(store.mark_deleted(&seg, 5, 20).await.expect("mark"));

        store.load(&seg).await.expect("load"); // resident
        // snapshot 15 sees pos 2 (10 ≤ 15) but NOT pos 5 (20 > 15).
        assert!(store.is_deleted_as_of(&seg, 2, 15).await);
        assert!(!store.is_deleted_as_of(&seg, 5, 15).await);
        // snapshot 25 sees both.
        assert!(store.is_deleted_as_of(&seg, 2, 25).await);
        assert!(store.is_deleted_as_of(&seg, 5, 25).await);
        // snapshot 9 sees neither.
        assert!(!store.is_deleted_as_of(&seg, 2, 9).await);
    }

    #[tokio::test]
    async fn concurrent_same_segment_deletes_lose_no_bit() {
        let (store, _tmp, base) = make_store().await;
        let store = Arc::new(store);
        let seg = format!("{base}/seg.pax");
        // 50 concurrent deletes of distinct positions at gens 1..=50.
        let mut handles = Vec::new();
        for i in 0..50u32 {
            let s = store.clone();
            let seg = seg.clone();
            handles.push(tokio::spawn(async move {
                s.mark_deleted(&seg, i, (i as u64) + 1).await
            }));
        }
        for h in handles {
            assert!(h.await.expect("join").is_ok(), "mark failed");
        }
        // All 50 bits present — no lost bit.
        for i in 0..50u32 {
            assert!(
                store.is_deleted_as_of(&seg, i, u64::MAX).await,
                "pos {i} lost"
            );
        }
        // Idempotent re-delete of pos 0 at a later gen is a no-op (earliest wins).
        assert!(!store.mark_deleted(&seg, 0, 999).await.expect("mark"));
        assert_eq!(store.get(&seg).await.expect("dv").delete_gen(0), Some(1));
    }

    #[tokio::test]
    async fn segments_are_independent() {
        let (store, _tmp, base) = make_store().await;
        let seg_a = format!("{base}/a.pax");
        let seg_b = format!("{base}/b.pax");
        store.mark_deleted(&seg_a, 1, 5).await.expect("mark");
        store.mark_deleted(&seg_b, 2, 5).await.expect("mark");
        assert!(store.is_deleted_as_of(&seg_a, 1, 5).await);
        assert!(
            !store.is_deleted_as_of(&seg_a, 2, 5).await,
            "pos 2 not in seg_a"
        );
        assert!(store.is_deleted_as_of(&seg_b, 2, 5).await);
        assert!(
            !store.is_deleted_as_of(&seg_b, 1, 5).await,
            "pos 1 not in seg_b"
        );
    }

    #[tokio::test]
    async fn remove_retires_inmemory_and_disk() {
        let (store, tmp, base) = make_store().await;
        let seg = format!("{base}/seg.pax");
        let dv_path = format!("{seg}.dv");
        store.mark_deleted(&seg, 1, 5).await.expect("mark");
        assert!(store.is_deleted_as_of(&seg, 1, 5).await);

        store.remove(&seg).await.expect("remove");
        // in-memory entry gone.
        assert!(!store.is_deleted_as_of(&seg, 1, 5).await);
        // disk file gone (re-open over the same dir).
        let checker = crate::test_local_port::local_port::local_port();
        let checker_fs = checker.get_filesystem(&dv_path).expect("checker fs");
        assert!(
            !checker_fs.exists(&dv_path).await.expect("exists"),
            ".dv file retired from disk"
        );
        drop(tmp);
    }

    #[tokio::test]
    async fn corrupt_dv_file_is_rejected_not_misread() {
        let (store, tmp, base) = make_store().await;
        let seg = format!("{base}/seg.pax");
        let dv_path = format!("{seg}.dv");
        // Plant garbage at the .dv path (bad magic — not a valid VDV2 blob).
        let planter = crate::test_local_port::local_port::local_port();
        planter
            .write(&dv_path, b"not-a-valid-VDV2-blob", None)
            .await
            .expect("write");
        // load must error (bad magic), NOT silently treat as empty.
        let res = store.load(&seg).await;
        assert!(
            res.is_err(),
            "a corrupt .dv is rejected, not misread as empty"
        );
        drop(tmp);
    }

    #[tokio::test]
    async fn manifest_version_increments_per_mutation() {
        let (store, _tmp, base) = make_store().await;
        let seg = format!("{base}/seg.pax");
        assert_eq!(store.manifest_version(&seg).await, None);
        store.mark_deleted(&seg, 1, 10).await.expect("mark");
        assert_eq!(store.manifest_version(&seg).await, Some(1));
        store.mark_deleted(&seg, 2, 11).await.expect("mark");
        assert_eq!(store.manifest_version(&seg).await, Some(2));
        // an idempotent re-mark still bumps the version (it was a write attempt).
        store.mark_deleted(&seg, 1, 99).await.expect("mark");
        assert_eq!(store.manifest_version(&seg).await, Some(3));
    }

    #[tokio::test]
    async fn cross_pod_concurrent_mark_deleted_preserves_both_bits_via_cas() {
        use async_trait::async_trait;
        use proximadb_storage_filesystem_types::{
            DirEntry, FileOptions, FileSystem, FilesystemError, FsFileMetadata, FsResult,
        };
        use std::sync::Mutex;

        #[derive(Debug, Default)]
        struct MemCasFs {
            files: Mutex<HashMap<String, Vec<u8>>>,
            cas_conflicts: std::sync::atomic::AtomicUsize,
        }

        #[async_trait]
        impl FileSystem for MemCasFs {
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
            async fn read(&self, path: &str) -> FsResult<Vec<u8>> {
                self.files
                    .lock()
                    .unwrap()
                    .get(path)
                    .cloned()
                    .ok_or_else(|| FilesystemError::NotFound(path.to_string()))
            }
            async fn write(
                &self,
                path: &str,
                data: &[u8],
                _options: Option<FileOptions>,
            ) -> FsResult<()> {
                self.files
                    .lock()
                    .unwrap()
                    .insert(path.to_string(), data.to_vec());
                Ok(())
            }
            async fn delete(&self, path: &str) -> FsResult<()> {
                self.files.lock().unwrap().remove(path);
                Ok(())
            }
            async fn exists(&self, path: &str) -> FsResult<bool> {
                Ok(self.files.lock().unwrap().contains_key(path))
            }
            async fn metadata(&self, path: &str) -> FsResult<FsFileMetadata> {
                let size = self.read(path).await?.len() as u64;
                Ok(FsFileMetadata {
                    path: path.to_string(),
                    size,
                    created: None,
                    modified: None,
                    is_directory: false,
                    permissions: None,
                    etag: None,
                    storage_class: None,
                })
            }
            async fn list(&self, _path: &str) -> FsResult<Vec<DirEntry>> {
                Ok(Vec::new())
            }
            async fn create_dir(&self, _path: &str) -> FsResult<()> {
                Ok(())
            }
            async fn create_dir_all(&self, _path: &str) -> FsResult<()> {
                Ok(())
            }
            async fn append(&self, _path: &str, _data: &[u8]) -> FsResult<()> {
                Err(FilesystemError::InvalidOperation("append".into()))
            }
            fn filesystem_type(&self) -> &'static str {
                "mem-cas"
            }
            async fn sync(&self) -> FsResult<()> {
                Ok(())
            }
            async fn open_file(
                &self,
                _path: &str,
                _create: bool,
            ) -> FsResult<Box<dyn proximadb_storage_filesystem_types::FilesystemFile>> {
                Err(FilesystemError::InvalidOperation("open_file".into()))
            }
            fn supports_conditional_replace(&self) -> bool {
                true
            }
            async fn compare_exchange(
                &self,
                path: &str,
                expected: Option<&[u8]>,
                replacement: &[u8],
                _guards: &[(&str, Option<&[u8]>)],
            ) -> FsResult<bool> {
                let mut files = self.files.lock().unwrap();
                let current = files.get(path).map(|v| v.as_slice());
                if current != expected {
                    self.cas_conflicts
                        .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    return Ok(false);
                }
                files.insert(path.to_string(), replacement.to_vec());
                Ok(true)
            }
        }

        struct MemCasPort(Arc<MemCasFs>);

        #[async_trait]
        impl FilesystemPort for MemCasPort {
            fn get_filesystem(&self, _url: &str) -> FsResult<Arc<dyn FileSystem>> {
                Ok(self.0.clone())
            }
            async fn create_dir_all(&self, _url: &str) -> FsResult<()> {
                Ok(())
            }
            async fn write(
                &self,
                url: &str,
                data: &[u8],
                options: Option<FileOptions>,
            ) -> FsResult<()> {
                self.0.write(url, data, options).await
            }
            async fn move_atomic(&self, from: &str, to: &str) -> FsResult<()> {
                self.0.move_file(from, to).await
            }
            async fn delete(&self, url: &str) -> FsResult<()> {
                self.0.delete(url).await
            }
            async fn read(&self, url: &str) -> FsResult<Vec<u8>> {
                self.0.read(url).await
            }
            async fn list(&self, url: &str) -> FsResult<Vec<DirEntry>> {
                self.0.list(url).await
            }
        }

        let shared_fs = Arc::new(MemCasFs::default());
        let port: Arc<dyn FilesystemPort> = Arc::new(MemCasPort(shared_fs.clone()));
        let pod_a = DeletionVectorStore::new(port.clone());
        let pod_b = DeletionVectorStore::new(port.clone());
        let seg = "s3://shared-bucket/data/t/ns/seg_01.pax";

        // Seed position 0 and warm BOTH pods so both hold the same stale cached snapshot.
        pod_a.mark_deleted(seg, 0, 10).await.expect("seed");
        pod_b.load(seg).await.expect("pod_b load");

        // Pod A marks position 1 (advances the shared `.dv` object).
        assert!(pod_a.mark_deleted(seg, 1, 20).await.expect("pod_a mark 1"));

        // Pod B (holding stale cache from generation 10!) marks position 2.
        // Without CAS, Pod B would clobber position 1; with CAS, it detects
        // mismatch, reloads position 1 from shared storage, merges position 2,
        // and commits both.
        assert!(pod_b.mark_deleted(seg, 2, 30).await.expect("pod_b mark 2"));
        assert!(
            shared_fs
                .cas_conflicts
                .load(std::sync::atomic::Ordering::SeqCst)
                >= 1,
            "Pod B must hit a CAS conflict and retry against shared storage"
        );

        // Fresh Pod C loading from shared storage must see ALL three deletes.
        let pod_c = DeletionVectorStore::new(port);
        pod_c.load(seg).await.expect("pod_c load");
        assert!(pod_c.is_deleted_as_of(seg, 0, 100).await);
        assert!(
            pod_c.is_deleted_as_of(seg, 1, 100).await,
            "Pod A's delete bit must NOT be clobbered by Pod B"
        );
        assert!(
            pod_c.is_deleted_as_of(seg, 2, 100).await,
            "Pod B's delete bit must be preserved"
        );
    }

    /// Simulates `LocalFileSystem::compare_exchange`'s non-blocking
    /// directory-level `flock(LOCK_EX | LOCK_NB)` held across two `sync_all()`
    /// fsyncs (~15ms): concurrent deletes on *different* segments in the same
    /// directory hash to different shards and hit `Ok(false)` (`WouldBlock`)
    /// until the lock holder finishes. With bounded exponential backoff, all
    /// concurrent deletes succeed without exhausting CAS retries.
    #[tokio::test]
    async fn concurrent_multi_segment_deletes_survive_shared_dir_flock_contention() {
        use async_trait::async_trait;
        use proximadb_storage_filesystem_types::{
            DirEntry, FileOptions, FileSystem, FilesystemError, FsFileMetadata, FsResult,
        };
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        #[derive(Debug)]
        struct DirFlockCasFs {
            dir_lock: AtomicBool,
            would_block_hits: AtomicUsize,
        }

        impl DirFlockCasFs {
            fn new() -> Self {
                Self {
                    dir_lock: AtomicBool::new(false),
                    would_block_hits: AtomicUsize::new(0),
                }
            }
        }

        #[async_trait]
        impl FileSystem for DirFlockCasFs {
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
            async fn read(&self, path: &str) -> FsResult<Vec<u8>> {
                match tokio::fs::read(path).await {
                    Ok(bytes) => Ok(bytes),
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        Err(FilesystemError::NotFound(path.to_string()))
                    }
                    Err(e) => Err(FilesystemError::Io(e)),
                }
            }
            async fn write(
                &self,
                path: &str,
                data: &[u8],
                _options: Option<FileOptions>,
            ) -> FsResult<()> {
                tokio::fs::write(path, data)
                    .await
                    .map_err(FilesystemError::Io)
            }
            async fn delete(&self, path: &str) -> FsResult<()> {
                tokio::fs::remove_file(path)
                    .await
                    .map_err(FilesystemError::Io)
            }
            async fn exists(&self, path: &str) -> FsResult<bool> {
                tokio::fs::try_exists(path)
                    .await
                    .map_err(FilesystemError::Io)
            }
            async fn metadata(&self, path: &str) -> FsResult<FsFileMetadata> {
                let m = tokio::fs::metadata(path)
                    .await
                    .map_err(FilesystemError::Io)?;
                Ok(FsFileMetadata {
                    path: path.to_string(),
                    size: m.len(),
                    created: None,
                    modified: None,
                    is_directory: m.is_dir(),
                    permissions: None,
                    etag: None,
                    storage_class: None,
                })
            }
            async fn list(&self, _path: &str) -> FsResult<Vec<DirEntry>> {
                Ok(Vec::new())
            }
            async fn create_dir(&self, path: &str) -> FsResult<()> {
                tokio::fs::create_dir(path)
                    .await
                    .map_err(FilesystemError::Io)
            }
            async fn create_dir_all(&self, path: &str) -> FsResult<()> {
                tokio::fs::create_dir_all(path)
                    .await
                    .map_err(FilesystemError::Io)
            }
            async fn append(&self, _path: &str, _data: &[u8]) -> FsResult<()> {
                Err(FilesystemError::InvalidOperation("append".into()))
            }
            fn filesystem_type(&self) -> &'static str {
                "local"
            }
            async fn sync(&self) -> FsResult<()> {
                Ok(())
            }
            async fn open_file(
                &self,
                _path: &str,
                _create: bool,
            ) -> FsResult<Box<dyn proximadb_storage_filesystem_types::FilesystemFile>> {
                Err(FilesystemError::InvalidOperation("open_file".into()))
            }
            fn supports_conditional_replace(&self) -> bool {
                true
            }
            async fn compare_exchange(
                &self,
                path: &str,
                expected: Option<&[u8]>,
                replacement: &[u8],
                _guards: &[(&str, Option<&[u8]>)],
            ) -> FsResult<bool> {
                // Non-blocking dir lock (models flock(LOCK_EX | LOCK_NB)).
                if self
                    .dir_lock
                    .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                    .is_err()
                {
                    self.would_block_hits.fetch_add(1, Ordering::SeqCst);
                    return Ok(false);
                }
                struct Unlock<'a>(&'a AtomicBool);
                impl Drop for Unlock<'_> {
                    fn drop(&mut self) {
                        self.0.store(false, Ordering::Release);
                    }
                }
                let _guard = Unlock(&self.dir_lock);

                // Hold the dir lock across simulated fsync latency (~15ms).
                tokio::time::sleep(std::time::Duration::from_millis(15)).await;
                let current = match tokio::fs::read(path).await {
                    Ok(b) => Some(b),
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                    Err(e) => return Err(FilesystemError::Io(e)),
                };
                if current.as_deref() != expected {
                    return Ok(false);
                }
                let tmp = format!("{path}.tmp");
                tokio::fs::write(&tmp, replacement)
                    .await
                    .map_err(FilesystemError::Io)?;
                tokio::fs::rename(&tmp, path)
                    .await
                    .map_err(FilesystemError::Io)?;
                Ok(true)
            }
        }

        struct DirFlockPort(Arc<DirFlockCasFs>);

        #[async_trait]
        impl FilesystemPort for DirFlockPort {
            fn get_filesystem(&self, _url: &str) -> FsResult<Arc<dyn FileSystem>> {
                Ok(self.0.clone())
            }
            async fn create_dir_all(&self, url: &str) -> FsResult<()> {
                self.0.create_dir_all(url).await
            }
            async fn write(
                &self,
                url: &str,
                data: &[u8],
                options: Option<FileOptions>,
            ) -> FsResult<()> {
                self.0.write(url, data, options).await
            }
            async fn move_atomic(&self, from: &str, to: &str) -> FsResult<()> {
                self.0.move_file(from, to).await
            }
            async fn delete(&self, url: &str) -> FsResult<()> {
                self.0.delete(url).await
            }
            async fn read(&self, url: &str) -> FsResult<Vec<u8>> {
                self.0.read(url).await
            }
            async fn list(&self, url: &str) -> FsResult<Vec<DirEntry>> {
                self.0.list(url).await
            }
        }

        let tmp = TempDir::new().expect("tempdir");
        let fs = Arc::new(DirFlockCasFs::new());
        let store = Arc::new(DeletionVectorStore::new(Arc::new(DirFlockPort(fs.clone()))));
        let segs: Vec<String> = (0..4)
            .map(|i| format!("{}/seg_{i}.pax", tmp.path().display()))
            .collect();

        let mut handles = Vec::new();
        for (i, seg) in segs.iter().cloned().enumerate() {
            let s = store.clone();
            handles.push(tokio::spawn(async move {
                s.mark_deleted(&seg, i as u32, (i as u64) + 1).await
            }));
        }
        for handle in handles {
            assert!(
                handle
                    .await
                    .expect("join")
                    .expect("mark_deleted must succeed despite flock contention"),
                "each distinct segment delete must succeed"
            );
        }
        assert!(
            fs.would_block_hits.load(Ordering::SeqCst) >= 1,
            "concurrent distinct-segment deletes must actually contend on the dir lock"
        );
        for (i, seg) in segs.iter().enumerate() {
            assert!(store.is_deleted_as_of(seg, i as u32, 100).await);
        }
    }

    #[test]
    fn canonical_segment_key_normalizes_local_and_cloud_urls() {
        assert_eq!(
            DeletionVectorStore::canonical_segment_key("file:///tmp/a//seg.pax"),
            "/tmp/a/seg.pax"
        );
        assert_eq!(
            DeletionVectorStore::canonical_segment_key("/tmp/a/seg.pax/"),
            "/tmp/a/seg.pax"
        );
        assert_eq!(
            DeletionVectorStore::canonical_segment_key("s3://bucket/prefix//seg.pax"),
            "s3://bucket/prefix/seg.pax"
        );
        assert_eq!(
            DeletionVectorStore::canonical_segment_key("az://container/a///b/seg.pax/"),
            "az://container/a/b/seg.pax"
        );
        assert_eq!(
            DeletionVectorStore::canonical_segment_key("s3://bucket/prefix/seg.pax"),
            "s3://bucket/prefix/seg.pax"
        );
    }
}
