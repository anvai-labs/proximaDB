// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! Persistent, rebuildable local-disk byte tier.
//!
//! The store is deliberately a cache, never a correctness authority. Entries
//! are immutable, atomically published files addressed by a stable SHA-256 of
//! their logical key. Startup reconstructs the in-memory index from those
//! files. A malformed or checksum-failing entry degrades to a miss.

use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, Ordering};

use crc32fast::Hasher as Crc32;
use dashmap::DashMap;
use sha2::{Digest, Sha256};

/// File-family discriminator, not a compatibility version. This cache is
/// rebuildable and has no pre-GA legacy readers.
const MAGIC: &[u8; 8] = b"PXLCACHE";
const HEADER_LEN: u64 = 8 + 1 + 4 + 8 + 4 + 4;
/// Integrity and read-amplification unit for verified ranged reads. This
/// follows local-disk range locality, not the object-store billing unit: a
/// 4 MiB integrity chunk made ~1 MiB survivor reads hash 4 MiB each. The CRC
/// table costs only 4 bytes per 64 KiB (0.006%).
const CHECKSUM_CHUNK_BYTES: u64 = 64 * 1024;
const SHARDS: usize = 16;
const MAX_KEY_BYTES: usize = 16 * 1024 * 1024;
static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Eviction class for the shared disk budget. Lower-valued classes are
/// discarded first; immutable search control/invariants survive survivor churn
/// of the same owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum L2Class {
    Survivor = 0,
    Invariants = 1,
}

impl L2Class {
    fn parse(value: u8) -> std::io::Result<Self> {
        match value {
            0 => Ok(Self::Survivor),
            1 => Ok(Self::Invariants),
            _ => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("unknown persistent cache class {value}"),
            )),
        }
    }
}

#[derive(Debug)]
struct EntryMeta {
    path: PathBuf,
    value_offset: u64,
    value_len: u64,
    file_len: u64,
    value_crc: u32,
    chunk_crcs: Arc<[u32]>,
    class: L2Class,
    /// TD-TIER-1 SC3: residency pin, orthogonal to [`L2Class`]. `L2Class` is
    /// the *eviction order* under ordinary pressure; `protected` removes the
    /// entry from the ordinary-pressure victim set entirely and charges its
    /// bytes against [`StoreInner::reserved_budget`]. Explicit invalidation
    /// (`remove`/`remove_where`) still removes protected entries — pins
    /// protect immutable bytes, never visibility (SC-TE6). Runtime state only:
    /// intentionally NOT persisted in the entry file; the index rebuild drops
    /// protection and SC4's coverage reconciliation re-derives it from the
    /// grant ledger.
    protected: AtomicBool,
    /// TD-TIER-1 SC4-2: the grant group whose budget this pin is charged to
    /// (`None` = a manual pin, or unpinned). Set BEFORE `protected` flips to
    /// true and taken by whoever wins the `protected` swap back to false, so
    /// the group refund happens exactly once (see `release_pin`).
    pin_group: std::sync::Mutex<Option<Arc<GroupCounter>>>,
    touch: AtomicU64,
}

/// Test-only callback run on each selected eviction victim.
#[cfg(test)]
type EvictHook = Box<dyn Fn(&PersistentByteStore, &str) + Send + Sync>;

struct StoreInner {
    base: PathBuf,
    max_bytes: u64,
    resident_bytes: AtomicU64,
    class_resident_bytes: [AtomicU64; 2],
    /// TD-TIER-1 SC3: byte ceiling for protected entries. `0` (the default)
    /// makes every `protect` fail closed — the protection seam is inert until
    /// the reservation authority arms it (SC3-2 wiring).
    reserved_budget: AtomicU64,
    protected_bytes: AtomicU64,
    /// TD-TIER-1 SC4-2: the residency protection policy — one group per
    /// reservation grant, each with its own segment-root prefixes and its
    /// own byte budget (review B2: a single shared budget let one
    /// collection's pins consume every grant's share). The std mutex ALSO
    /// serializes every pin and unpin (review B5: concurrent same-key
    /// protects double-charged `protected_bytes`), so protection is
    /// synchronous and callable from the end of `put` (which holds `mutation`)
    /// and from the sync residency bridge. Lock order: `mutation` →
    /// `protection`, never the reverse; no guard is held across an await.
    protection: std::sync::Mutex<ProtectionPolicy>,
    /// Fast path: false while the policy has no groups, so an inert store
    /// does not take the protection mutex on every `put` (review S4).
    policy_active: AtomicBool,
    /// TD-TIER-1 SC4-3: set when a policy pin was skipped for budget, so a
    /// later cache hit can retry it (coverage self-heal). Cleared by a full
    /// reconcile that skipped nothing.
    heal_pending: AtomicBool,
    /// Bounded heal attempts left: each released group pin re-arms it to
    /// [`HEAL_ATTEMPTS_PER_FREE`]; each hit-heal attempt spends one. Bounds
    /// the read-path cost of a steadily over-budget grant (review S1); the
    /// per-group `freed` flag decides whether an attempt can succeed.
    heal_attempts: AtomicU32,
    /// Test-only: cumulative count of entries the reconcile sweeps ran
    /// per-entry pass work on — the probe for the incremental reconcile's
    /// scaling claim (read as a delta around one call; a count, never a
    /// wall-clock benchmark).
    #[cfg(test)]
    sweep_examined: AtomicU64,
    /// Test-only hook run between victim selection and its re-check, to
    /// exercise the selection→pin race deterministically.
    #[cfg(test)]
    evict_hook: std::sync::Mutex<Option<EvictHook>>,
    clock: AtomicU64,
    entries: DashMap<String, Arc<EntryMeta>>,
    /// Shared, so that a guard can move into a blocking task and outlive a
    /// cancelled caller.
    mutation: Arc<tokio::sync::Mutex<()>>,
    owner_of: OwnerOf,
    evicted: std::sync::Mutex<RecentlyEvicted>,
    /// Test-only: how many times eviction scanned the index.
    #[cfg(test)]
    evict_scans: AtomicU64,
    /// Segments and directories whose bytes are gone for good
    /// ([`PersistentByteStore::retire`]): a write that finishes afterwards is
    /// dropped again, whichever writer it came from.
    retired: std::sync::Mutex<RetiredLocations>,
    /// Final paths of the entries being written: one write per key at a time.
    staging: std::sync::Mutex<std::collections::HashSet<PathBuf>>,
}

/// An entry file on its way in. Dropping it ends the write: the temporary file is
/// removed (after a publication there is none) and the key can be written again.
struct StagedFile {
    store: PersistentByteStore,
    temp_path: PathBuf,
    final_path: PathBuf,
}

impl Drop for StagedFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.temp_path);
        self.store.staging().remove(&self.final_path);
    }
}

/// Names who a cached location belongs to, for the fair share of the disk under
/// pressure. Never an isolation boundary: a wrong answer costs hit rate only.
pub type OwnerOf = fn(&str) -> &str;

/// The part of the budget an eviction frees beyond what it has to, so that the
/// next writes do not each scan the whole index again: 1/64 (1.6%).
const EVICTION_BATCH_DIVISOR: u64 = 64;

/// The fewest evicted keys remembered, whatever the size of the store.
const MIN_EVICTED_MEMORY: usize = 1024;

/// Digests of the keys evicted last. New entries rank below every entry of their
/// owner and class that was ever read, so that keys asked for once do not flush
/// the ones in use; on its own that also keeps a full cache from taking in
/// anything new. A key written again soon after its eviction is in use, and
/// enters as if just read.
#[derive(Debug, Default)]
struct RecentlyEvicted {
    /// Eviction order. An older record of a key that was evicted again, or taken
    /// back in, stays until its turn and is then ignored.
    order: std::collections::VecDeque<(u64, u64)>,
    /// Digest to the number of its latest eviction.
    keys: std::collections::HashMap<u64, u64>,
    evictions: u64,
}

impl RecentlyEvicted {
    fn digest(key: &str) -> u64 {
        use std::hash::{DefaultHasher, Hash as _, Hasher as _};
        let mut hasher = DefaultHasher::new();
        key.hash(&mut hasher);
        hasher.finish()
    }

    /// Remember `key`, and at most the last `limit` evictions in all.
    fn remember(&mut self, key: &str, limit: usize) {
        let digest = Self::digest(key);
        self.evictions += 1;
        self.keys.insert(digest, self.evictions);
        self.order.push_back((digest, self.evictions));
        while self.order.len() > limit
            && let Some((oldest, eviction)) = self.order.pop_front()
        {
            if self.keys.get(&oldest) == Some(&eviction) {
                self.keys.remove(&oldest);
            }
        }
    }

    /// Whether `key` was evicted recently; asked once per return.
    fn take(&mut self, key: &str) -> bool {
        self.keys.remove(&Self::digest(key)).is_some()
    }
}

/// How many retired segments, and how many retired directories, are remembered.
/// It only has to outlast writes that were in flight at the retirement.
const RETIRED_MEMORY: usize = 4096;

/// Canonical locations retired recently (each list a bounded FIFO, so a burst
/// of retired segments cannot push out a dropped collection).
#[derive(Debug, Default)]
struct RetiredLocations {
    segments: std::collections::VecDeque<String>,
    directories: std::collections::VecDeque<String>,
}

impl RetiredLocations {
    /// Remember `location` once; a trailing `/` marks a directory.
    fn remember(&mut self, location: &str) {
        let list = if location.ends_with('/') {
            &mut self.directories
        } else {
            &mut self.segments
        };
        if !list.iter().any(|known| known == location) {
            if list.len() >= RETIRED_MEMORY {
                list.pop_front();
            }
            list.push_back(location.to_string());
        }
    }

    fn covers(&self, location: &str) -> bool {
        self.segments.iter().any(|segment| segment == location)
            || self
                .directories
                .iter()
                .any(|directory| location.starts_with(directory))
    }
}

impl std::fmt::Debug for StoreInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StoreInner")
            .field("base", &self.base)
            .field("max_bytes", &self.max_bytes)
            .field("entries", &self.entries.len())
            .finish_non_exhaustive()
    }
}

/// A persistent raw-byte cache for a local filesystem.
///
/// Clones share one index and byte budget. Reads never become object-store
/// correctness dependencies: any corrupt/missing local entry returns a miss.
/// Fast SSD/NVMe media is recommended for query latency, but it is not part of
/// the storage contract.
#[derive(Clone, Debug)]
pub struct PersistentByteStore {
    inner: Arc<StoreInner>,
}

impl PersistentByteStore {
    /// Open or rebuild a store rooted at `base`, bounded by `max_bytes`.
    pub fn open(base: impl AsRef<Path>, max_bytes: u64) -> std::io::Result<Self> {
        Self::open_shared(base, max_bytes, |_| "")
    }

    /// [`Self::open`] for a store several owners share: under pressure an owner
    /// loses entries only while it holds more than its fair share.
    pub fn open_shared(
        base: impl AsRef<Path>,
        max_bytes: u64,
        owner_of: OwnerOf,
    ) -> std::io::Result<Self> {
        let base = base.as_ref().to_path_buf();
        create_private_dir(&base)?;
        // SC4-4: staging files a crash left behind are garbage (an entry is
        // only ever indexed from a completed write under a shard).
        // Best-effort: a cleanup failure must never disable the whole tier
        // (leftover staging files cost disk, not correctness — they are never
        // indexed). The next successful open reclaims them.
        let staging = base.join("staging");
        if staging.exists() {
            let _ = std::fs::remove_dir_all(&staging);
        }
        for shard in 0..SHARDS {
            create_private_dir(&base.join(format!("shard_{shard:02}")))?;
        }
        let inner = Arc::new(StoreInner {
            base,
            max_bytes,
            resident_bytes: AtomicU64::new(0),
            class_resident_bytes: [AtomicU64::new(0), AtomicU64::new(0)],
            reserved_budget: AtomicU64::new(0),
            protected_bytes: AtomicU64::new(0),
            protection: std::sync::Mutex::new(ProtectionPolicy::default()),
            policy_active: AtomicBool::new(false),
            heal_pending: AtomicBool::new(false),
            heal_attempts: AtomicU32::new(0),
            #[cfg(test)]
            sweep_examined: AtomicU64::new(0),
            #[cfg(test)]
            evict_hook: std::sync::Mutex::new(None),
            clock: AtomicU64::new(1),
            entries: DashMap::new(),
            mutation: Arc::default(),
            owner_of,
            evicted: std::sync::Mutex::default(),
            #[cfg(test)]
            evict_scans: AtomicU64::new(0),
            retired: std::sync::Mutex::default(),
            staging: std::sync::Mutex::default(),
        });
        let store = Self { inner };
        store.rebuild_index()?;
        store.evict_blocking();
        Ok(store)
    }

    /// Bytes occupied by valid indexed entry files.
    pub fn resident_bytes(&self) -> u64 {
        self.inner.resident_bytes.load(Ordering::Relaxed)
    }

    pub fn resident_bytes_for(&self, class: L2Class) -> u64 {
        self.inner.class_resident_bytes[class as usize].load(Ordering::Relaxed)
    }

    /// Arm the protection budget (TD-TIER-1 SC3). The reservation authority
    /// sets this to its admitted grant bytes; `0` — the default — keeps the
    /// protection seam inert (every [`Self::protect`] fails closed). Shrinking
    /// below the current protected total does not evict: existing pins stand,
    /// and new protects fail until headroom exists.
    pub fn set_reserved_budget(&self, bytes: u64) {
        self.inner.reserved_budget.store(bytes, Ordering::Release);
    }

    /// The armed protection budget.
    pub fn reserved_budget(&self) -> u64 {
        self.inner.reserved_budget.load(Ordering::Acquire)
    }

    /// Bytes currently held by protected entries.
    pub fn protected_bytes(&self) -> u64 {
        self.inner.protected_bytes.load(Ordering::Acquire)
    }

    /// Pin one entry against ordinary eviction pressure (SC-TE4) — a MANUAL
    /// pin, charged to the store-wide budget and owned by no grant group.
    ///
    /// Fails closed when pinning would exceed the armed budget: an oversize
    /// pin is rejected at admission, never silently dropped later. Returns
    /// `Ok(false)` when the key is not indexed (nothing to pin), `Ok(true)`
    /// when pinned (including an already-protected idempotent re-pin). The
    /// pin is advisory against *pressure* only — explicit invalidation via
    /// [`Self::remove`] / [`Self::remove_where`] still applies (SC-TE6).
    ///
    /// Serialized on the protection mutex (review B5: lock-free
    /// check-then-act double-charged `protected_bytes` under concurrent
    /// same-key protects). Manual pins share the store-wide budget with the
    /// grant groups, so they can crowd groups out; production does not call
    /// this today (grants pin through [`Self::set_protection_groups`]).
    pub async fn protect(&self, key: &str) -> std::io::Result<bool> {
        let _guard = self.protection_guard();
        let Some(meta) = self.inner.entries.get(key).map(|entry| entry.clone()) else {
            return Ok(false);
        };
        self.pin_meta(key, &meta, None)
    }

    /// Drop one entry's pin (manual or policy). Returns whether it was
    /// pinned. Serialized on the protection mutex.
    pub async fn unprotect(&self, key: &str) -> bool {
        let _guard = self.protection_guard();
        let Some(meta) = self.inner.entries.get(key).map(|entry| entry.clone()) else {
            return false;
        };
        self.release_pin(&meta)
    }

    /// The store's capacity in bytes (status: a residency set larger than
    /// this can never be fully resident).
    pub fn capacity(&self) -> u64 {
        self.inner.max_bytes
    }

    /// The on-disk size an entry of `value_len` bytes under `key` occupies —
    /// what pins and budgets are charged (SC4-5 proof sizing).
    pub fn stored_size(key: &str, value_len: u64) -> u64 {
        stored_len(key, value_len)
    }

    /// A directory on the store's own filesystem for staging values before
    /// [`Self::put_file_range`] (SC4-4: never the system temp dir, which may
    /// be RAM-backed).
    pub fn staging_dir(&self) -> std::io::Result<PathBuf> {
        let dir = self.inner.base.join("staging");
        create_private_dir(&dir)?;
        Ok(dir)
    }

    /// Logical length of an indexed value, without reading it (TD-TIER-1
    /// SC4-4 residency probe). `None` when the key is not indexed.
    pub fn entry_len(&self, key: &str) -> Option<u64> {
        self.inner.entries.get(key).map(|meta| meta.value_len)
    }

    /// [`Self::entry_len`] that also refreshes the entry's LRU recency — the
    /// residency CLASSIFICATION probe (TD-IOBUDGET-3). A range a planner
    /// classifies resident is about to be read; without the tick, the same
    /// query's write-through `put`s for its cold ranges would evict exactly
    /// those untouched entries first. Index-only: no disk read, no CRC, no
    /// protection-group hit (the consume read records that once).
    pub fn touch_entry_len(&self, key: &str) -> Option<u64> {
        let meta = self.inner.entries.get(key)?;
        meta.touch.store(self.next_tick(), Ordering::Relaxed);
        Some(meta.value_len)
    }

    /// Test support: an entry's LRU recency tick.
    #[cfg(test)]
    fn touch_of(&self, key: &str) -> Option<u64> {
        self.inner
            .entries
            .get(key)
            .map(|meta| meta.touch.load(Ordering::Relaxed))
    }

    /// Whether any protection group is registered (lock-free). With none,
    /// no grant asks for residency (SC4-4 read fast path).
    pub fn policy_active(&self) -> bool {
        self.inner.policy_active.load(Ordering::Acquire)
    }

    /// Whether pinning `len` more bytes under `key`'s group would fit — the
    /// group's own budget, the store-wide reserved budget, and the store's
    /// capacity (SC4-4 review: check BEFORE paying a whole-object GET, so an
    /// over-budget object is neither fetched nor left unpinned to churn the
    /// cache). Advisory: the pin itself re-checks under the mutex.
    pub fn policy_headroom(&self, key: &str, value_len: u64) -> bool {
        // Pins are charged the STORED size (header + key + CRC table +
        // value), not the value length (verification round).
        let len = stored_len(key, value_len);
        if !self.policy_active() || len > self.inner.max_bytes {
            return false;
        }
        let policy = self.protection_guard();
        let Some(group) = policy.matching_group(key) else {
            return false;
        };
        let group_fits = group
            .counter
            .pinned
            .load(Ordering::Acquire)
            .checked_add(len)
            .is_some_and(|next| next <= group.budget);
        let store_fits = self
            .inner
            .protected_bytes
            .load(Ordering::Acquire)
            .checked_add(len)
            .is_some_and(|next| next <= self.inner.reserved_budget.load(Ordering::Acquire));
        group_fits && store_fits
    }

    /// Whether the protection policy has a group covering `key` (SC4-4: a
    /// grant asks for this object to be resident). Free when no group is
    /// registered; otherwise takes the protection mutex, so call it at
    /// publish/warm cadence, never per read.
    pub fn policy_covers(&self, key: &str) -> bool {
        if !self.inner.policy_active.load(Ordering::Acquire) {
            return false;
        }
        self.protection_guard().matching_group(key).is_some()
    }

    /// True when the entry is currently pinned (status projection helper).
    pub fn is_protected(&self, key: &str) -> bool {
        self.inner
            .entries
            .get(key)
            .is_some_and(|meta| meta.protected.load(Ordering::Acquire))
    }

    fn protection_guard(&self) -> std::sync::MutexGuard<'_, ProtectionPolicy> {
        self.inner
            .protection
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Claim `len` against `counter` without exceeding `limit` (CAS loop).
    fn claim(counter: &AtomicU64, len: u64, limit: u64) -> Result<(), u64> {
        let mut current = counter.load(Ordering::Acquire);
        loop {
            let next = current.checked_add(len).ok_or(current)?;
            if next > limit {
                return Err(current);
            }
            match counter.compare_exchange_weak(current, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return Ok(()),
                Err(observed) => current = observed,
            }
        }
    }

    /// Pin `meta` (the caller holds the protection mutex). A group pin is
    /// charged to the group's own budget AND the store-wide budget; a
    /// manual pin (`group == None`) only to the store-wide budget.
    fn pin_meta(
        &self,
        key: &str,
        meta: &Arc<EntryMeta>,
        group: Option<(&Arc<GroupCounter>, u64)>,
    ) -> std::io::Result<bool> {
        if meta.protected.load(Ordering::Acquire) {
            return Ok(true);
        }
        if let Some((counter, budget)) = group
            && let Err(current) = Self::claim(&counter.pinned, meta.file_len, budget)
        {
            return Err(budget_error(&format!(
                "protecting key of {} bytes exceeds its grant's budget {budget} \
                 (grant already protects {current})",
                meta.file_len
            )));
        }
        let budget = self.inner.reserved_budget.load(Ordering::Acquire);
        if let Err(current) = Self::claim(&self.inner.protected_bytes, meta.file_len, budget) {
            if let Some((counter, _)) = group {
                counter.pinned.fetch_sub(meta.file_len, Ordering::AcqRel);
            }
            return Err(budget_error(&format!(
                "protecting key of {} bytes exceeds the reserved budget {budget} \
                 (already protected: {current}); raise the reservation or unprotect first",
                meta.file_len
            )));
        }
        // The `protected` flag and its owning group change together under
        // the entry's `pin_group` lock (verification round: a release that
        // swapped `protected` and THEN took the group could lose the old
        // group's refund to a concurrent re-pin that overwrote it).
        {
            let mut owner = meta
                .pin_group
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if meta.protected.load(Ordering::Acquire) {
                drop(owner);
                self.inner
                    .protected_bytes
                    .fetch_sub(meta.file_len, Ordering::AcqRel);
                if let Some((counter, _)) = group {
                    counter.pinned.fetch_sub(meta.file_len, Ordering::AcqRel);
                }
                return Ok(true);
            }
            *owner = group.map(|(counter, _)| counter.clone());
            meta.protected.store(true, Ordering::Release);
        }
        // `remove` is lock-free. Re-check that THIS entry (not merely the
        // key) is still indexed: a remove + re-put between our map read and
        // here would otherwise leave the old entry's bytes charged forever
        // (review S1). `release_pin`'s swap arbitrates the single refund.
        let still_indexed = self
            .inner
            .entries
            .get(key)
            .is_some_and(|current| Arc::ptr_eq(&current, meta));
        if !still_indexed {
            self.release_pin(meta);
            return Ok(false);
        }
        Ok(true)
    }

    /// Release a pin exactly once: whoever wins the `protected` swap refunds
    /// the store-wide counter and the owning group's counter.
    fn release_pin(&self, meta: &EntryMeta) -> bool {
        // Swap and take together under the entry's `pin_group` lock, so the
        // owner refunded is exactly the owner of the pin being released.
        let group = {
            let mut owner = meta
                .pin_group
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if !meta.protected.swap(false, Ordering::AcqRel) {
                return false;
            }
            owner.take()
        };
        self.inner
            .protected_bytes
            .fetch_sub(meta.file_len, Ordering::AcqRel);
        if let Some(group) = group {
            group.pinned.fetch_sub(meta.file_len, Ordering::AcqRel);
            group.freed.store(true, Ordering::Release);
            self.inner
                .heal_attempts
                .store(HEAL_ATTEMPTS_PER_FREE, Ordering::Release);
        }
        true
    }

    /// The group whose budget a pin on `meta` is charged to, if any.
    fn pin_owner(meta: &EntryMeta) -> Option<Arc<GroupCounter>> {
        meta.pin_group
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// TD-TIER-1 SC4-2: replace the protection policy and reconcile resident
    /// entries against it. Each group is one reservation grant: its
    /// collection's segment-root prefixes and its own byte budget. A key
    /// belongs to the first group (by id) whose source prefix matches at
    /// the start of its versioned whole-object location, on a path boundary.
    /// Both use [`canonical_location`]; object-key bytes remain exact.
    /// Legacy and non-whole-object keys cannot acquire policy protection.
    ///
    /// Reconcile (SC4 PR-D, incremental): the NEW group set is DIFFED against
    /// the old one, and only entries matching a CHANGED prefix — a removed
    /// group's, an added group's, or a changed group's old-or-new prefixes —
    /// can change protection outcome, so the three passes below run their
    /// per-entry pin/unpin work on that scoped subset only. The scope is
    /// sound because a policy pin's key always matches its owning group's
    /// CURRENT prefixes (pins are only taken under a matching group, and
    /// prefix changes go through this sweep, which releases stranded pins),
    /// so every pin a removal or prefix change can strand sits under a
    /// changed prefix; and an unchanged group can never exceed its budget,
    /// because [`Self::pin_meta`] admits only within it. The pass-3 group
    /// MATCH still considers the whole policy, so an entry a removed group
    /// released re-pins under an overlapping surviving group exactly as the
    /// full sweep did.
    ///
    /// Firing cadence unchanged — every grant mutation and every registry
    /// open still reconciles, now incrementally. Worst case (stated): a
    /// change whose changed prefixes match every entry (the first arm on a
    /// populated store, a mass re-register) degrades to the previous full
    /// O(entries × changed prefixes) pass work, and the key-filter scan of
    /// the index stays O(total entries) per call (admission cadence only —
    /// no per-entry work is done out of scope). One deliberate, disclosed
    /// narrowing: an UNCHANGED group's previously skipped entries are no
    /// longer retried by an UNRELATED group's reconcile — the read-path
    /// heal (a hit retries the pin once the group freed room) and the next
    /// reconcile touching that group cover them, so `heal_pending` stays
    /// armed for unchanged groups instead of being cleared.
    ///
    /// Passes: pins owned by a removed group, or whose key no longer
    /// matches its group, are released; a group whose budget shrank below
    /// its pinned bytes is clamped by releasing its pins; then unpinned
    /// matching entries are pinned against their group's budget —
    /// best-effort, skipped and counted when the budget is exhausted.
    /// Manual pins are never touched.
    pub fn set_protection_groups(&self, groups: Vec<ProtectionGroup>) -> ProtectionSweep {
        let mut policy = self.protection_guard();
        let mut previous = std::mem::take(&mut policy.groups);
        // Diff the incoming set against the outgoing one: the reconcile
        // below only needs the entries a change can reach.
        let mut changed_prefixes: Vec<String> = Vec::new();
        // Groups whose budget changed — the only pass-2 clamp candidates (an
        // unchanged budget was clamped by the call that set it, and
        // `pin_meta` never admits past the budget in between).
        let mut budget_changed: Vec<String> = Vec::new();
        let mut unchanged_groups = 0usize;
        for group in groups {
            let canonical: Vec<String> = group
                .prefixes
                .iter()
                .map(|prefix| canonical_location(prefix))
                .collect();
            match previous.remove(&group.id) {
                Some(old) => {
                    if old.prefixes == canonical && old.budget == group.budget_bytes {
                        unchanged_groups += 1;
                    } else {
                        changed_prefixes.extend(old.prefixes.iter().cloned());
                        changed_prefixes.extend(canonical.iter().cloned());
                        budget_changed.push(group.id.clone());
                    }
                    policy.groups.insert(
                        group.id,
                        PolicyGroup {
                            prefixes: canonical,
                            budget: group.budget_bytes,
                            counter: old.counter,
                        },
                    );
                }
                None => {
                    changed_prefixes.extend(canonical.iter().cloned());
                    policy.groups.insert(
                        group.id,
                        PolicyGroup {
                            prefixes: canonical,
                            budget: group.budget_bytes,
                            counter: Arc::new(GroupCounter::default()),
                        },
                    );
                }
            }
        }
        // Whatever is left in `previous` left the policy — only its prefixes
        // (and the changed groups' above) reach the entries it protected.
        for old in previous.values() {
            changed_prefixes.extend(old.prefixes.iter().cloned());
        }
        changed_prefixes.sort_unstable();
        changed_prefixes.dedup();
        self.inner
            .policy_active
            .store(!policy.groups.is_empty(), Ordering::Release);

        let mut sweep = ProtectionSweep::default();
        // Scoped materialization: the index scan stays O(total entries), but
        // the per-entry pin/unpin work below runs only on entries matching a
        // changed prefix — the 3-pass sweep under this mutex is what the
        // admission cadence was paying for.
        // Review NIT-5: an EMPTY diff (the identical re-registration every
        // registry open fires) has nothing to reconcile — skip the O(entries)
        // scan under the protection mutex entirely.
        if changed_prefixes.is_empty() {
            return ProtectionSweep {
                protected: 0,
                unprotected: 0,
                skipped_over_budget: 0,
            };
        }
        let scoped: Vec<(String, Arc<EntryMeta>)> = self
            .inner
            .entries
            .iter()
            .filter(|entry| {
                changed_prefixes
                    .iter()
                    .any(|prefix| protection_prefix_matches(entry.key(), prefix))
            })
            .map(|entry| (entry.key().clone(), entry.value().clone()))
            .collect();
        #[cfg(test)]
        self.inner
            .sweep_examined
            .fetch_add(scoped.len() as u64, Ordering::Relaxed);
        // 1. Release policy pins whose group left or whose key left its group.
        for (key, meta) in &scoped {
            let Some(owner) = Self::pin_owner(meta) else {
                continue;
            };
            let keeps = policy.groups.values().any(|group| {
                Arc::ptr_eq(&group.counter, &owner)
                    && group
                        .prefixes
                        .iter()
                        .any(|p| protection_prefix_matches(key, p))
            });
            if !keeps && self.release_pin(meta) {
                sweep.unprotected += 1;
            }
        }
        // 2. Clamp groups whose budget shrank below their pinned bytes —
        // only budget-changed groups can be over it (see the diff above).
        for id in &budget_changed {
            let Some(group) = policy.groups.get(id) else {
                continue;
            };
            for (_, meta) in &scoped {
                if group.counter.pinned.load(Ordering::Acquire) <= group.budget {
                    break;
                }
                if Self::pin_owner(meta).is_some_and(|owner| Arc::ptr_eq(&owner, &group.counter))
                    && self.release_pin(meta)
                {
                    sweep.unprotected += 1;
                }
            }
        }
        // 3. Pin unpinned matching entries against their group's budget. The
        // match considers the WHOLE policy, not just changed groups, so an
        // entry a removed group released re-pins under an overlapping
        // surviving group exactly as the full sweep did.
        for (key, meta) in &scoped {
            if meta.protected.load(Ordering::Acquire) {
                continue;
            }
            if let Some(group) = policy.matching_group(key) {
                match self.pin_meta(key, meta, Some((&group.counter, group.budget))) {
                    Ok(true) => sweep.protected += 1,
                    Ok(false) => {}
                    Err(_) => sweep.skipped_over_budget += 1,
                }
            }
        }
        // Entries of UNCHANGED groups were not re-examined above, so a skip
        // recorded earlier may still stand for them — keep the heal flag
        // armed rather than clearing it (the read-path heal is bounded; a
        // full rescan per unrelated grant mutation is exactly the cost this
        // incremental reconcile removed).
        let stale_skip_possible =
            unchanged_groups > 0 && self.inner.heal_pending.load(Ordering::Acquire);
        self.inner.heal_pending.store(
            sweep.skipped_over_budget > 0 || stale_skip_possible,
            Ordering::Release,
        );
        sweep
    }

    /// The ids of the groups in the current policy (diagnostics/tests).
    pub fn protection_group_ids(&self) -> Vec<String> {
        self.protection_guard().groups.keys().cloned().collect()
    }

    /// Test-only: cumulative count of entries the reconcile sweeps ran
    /// per-entry pass work on (read as a delta around one call).
    #[cfg(test)]
    pub(crate) fn sweep_examined_for_test(&self) -> u64 {
        self.inner.sweep_examined.load(Ordering::Relaxed)
    }

    /// Bytes currently pinned under one grant group — the coverage that
    /// grant has actually achieved (status/coverage input).
    /// Test support (TD-TIER-1 SC6 S2): force a group's liveness clock, so
    /// the idle-reclaim policy is exercisable without real read traffic.
    pub fn register_group_hit_for_test(&self, group_id: &str, unix_secs: i64) {
        let guard = self.protection_guard();
        if let Some(group) = guard.groups.get(group_id) {
            group.counter.hits.fetch_add(1, Ordering::Relaxed);
            group
                .counter
                .last_hit_unix_secs
                .store(unix_secs, Ordering::Relaxed);
        }
    }

    /// TD-TIER-1 SC6 S2: record a read hit against the key's group (grant).
    /// Cheap when no policy is armed; per-read cost is one flag check plus a
    /// tiny prefix scan (few groups), dominated by the read itself.
    fn note_group_hit(&self, key: &str) {
        if !self.inner.policy_active.load(Ordering::Acquire) {
            return;
        }
        let guard = self.protection_guard();
        let Some(group) = guard.matching_group(key) else {
            return;
        };
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| since.as_secs() as i64);
        group.counter.hits.fetch_add(1, Ordering::Relaxed);
        group
            .counter
            .last_hit_unix_secs
            .swap(now, Ordering::Relaxed);
    }

    /// TD-TIER-1 SC6 S2: per-group read liveness for the idle-reclaim sweep —
    /// `(grant id, hits, last_hit_unix_secs)` (0 = no hit since
    /// registration). Status/sweep reads only.
    pub fn group_activity_snapshot(&self) -> Vec<(String, u64, i64)> {
        let guard = self.protection_guard();
        guard
            .groups
            .iter()
            .map(|(id, group)| {
                (
                    id.clone(),
                    group.counter.hits.load(Ordering::Relaxed),
                    group.counter.last_hit_unix_secs.load(Ordering::Relaxed),
                )
            })
            .collect()
    }

    pub fn covered_bytes(&self, group_id: &str) -> u64 {
        self.protection_guard()
            .groups
            .get(group_id)
            .map_or(0, |group| group.counter.pinned.load(Ordering::Acquire))
    }

    /// Bytes resident in the store under one grant group's prefixes, pinned
    /// or not (status input; `covered_bytes` ≤ this). O(entries): status
    /// reads only (the collection GET), never the query path.
    pub fn group_resident_bytes(&self, group_id: &str) -> u64 {
        // Copy the prefixes, then scan WITHOUT the protection mutex, so a
        // status read never blocks puts, eviction or pins.
        let prefixes = match self.protection_guard().groups.get(group_id) {
            Some(group) => group.prefixes.clone(),
            None => return 0,
        };
        self.inner
            .entries
            .iter()
            // Whole-object keys only, like the pins (`covered_bytes`): a
            // segment's region keys duplicate bytes its whole object holds.
            .filter(|entry| {
                if !entry.key().starts_with(OBJECT_KEY_PREFIX) {
                    return false;
                }
                prefixes
                    .iter()
                    .any(|prefix| protection_prefix_matches(entry.key(), prefix))
            })
            .map(|entry| entry.value().file_len)
            .sum()
    }

    /// Retry a skipped policy pin on a cache hit (SC4-3 self-heal). Only
    /// after a pin was skipped AND a group pin has since been released, a
    /// bounded number of hits ([`HEAL_ATTEMPTS_PER_FREE`] per release) try
    /// it; each attempt pins only when the hit key's OWN group has freed
    /// room (review S1). Best-effort: hits on unrelated keys do spend the
    /// shared attempt budget, so on a hot store a skipped key may wait for
    /// the next release or grant change. Never waits on the protection
    /// mutex; reads otherwise take no lock and write no shared state.
    fn heal_on_hit(&self, key: &str, meta: &EntryMeta) {
        if !self.inner.heal_pending.load(Ordering::Acquire)
            || meta.protected.load(Ordering::Acquire)
            || self.inner.heal_attempts.load(Ordering::Acquire) == 0
        {
            return;
        }
        if self
            .inner
            .heal_attempts
            .try_update(Ordering::AcqRel, Ordering::Acquire, |left| {
                left.checked_sub(1)
            })
            .is_err()
        {
            return;
        }
        let policy = match self.inner.protection.try_lock() {
            Ok(policy) => policy,
            Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return,
        };
        let Some(group) = policy.matching_group(key) else {
            return;
        };
        if !group.counter.freed.load(Ordering::Acquire) {
            return;
        }
        let Some(current) = self.inner.entries.get(key).map(|entry| entry.clone()) else {
            return;
        };
        // A refusal leaves `freed` set: clearing it could overwrite a newer
        // concurrent release, or hide room that fits a smaller skipped key
        // (verification round). `heal_attempts` alone bounds the cost.
        let _ = self.pin_meta(key, &current, Some((&group.counter, group.budget)));
    }

    /// Pin a just-admitted (or re-put) key when it falls under the policy.
    /// Called from `put`/`put_file_range` BEFORE eviction runs, so a
    /// protected key cannot be evicted between its write and its pin.
    /// Best-effort: an over-budget pin is skipped (coverage degrades; the
    /// write succeeds). Inert stores skip the mutex entirely.
    fn protect_on_admit(&self, key: &str) {
        if !self.inner.policy_active.load(Ordering::Acquire) {
            return;
        }
        let policy = self.protection_guard();
        self.pin_under_policy(&policy, key);
    }

    /// Pin `key` under its matching group; the caller holds the protection
    /// mutex. A budget refusal marks a heal as pending.
    fn pin_under_policy(&self, policy: &ProtectionPolicy, key: &str) {
        let Some(group) = policy.matching_group(key) else {
            return;
        };
        let Some(meta) = self.inner.entries.get(key).map(|entry| entry.clone()) else {
            return;
        };
        if self
            .pin_meta(key, &meta, Some((&group.counter, group.budget)))
            .is_err()
        {
            self.inner.heal_pending.store(true, Ordering::Release);
        }
    }

    /// Number of indexed entries.
    pub fn entry_count(&self) -> usize {
        self.inner.entries.len()
    }

    /// Atomically persist an immutable byte value.
    pub async fn put(
        &self,
        key: impl Into<String>,
        class: L2Class,
        value: Arc<[u8]>,
    ) -> std::io::Result<()> {
        if value.len() as u64 > self.inner.max_bytes {
            return Ok(()); // it could not stay
        }
        self.admit(key.into(), move |temp, path, key| {
            write_entry_file(temp, path, key, class, &value)
        })
        .await
    }

    /// Atomically persist one byte range from an existing local file without
    /// materializing the value in memory.
    ///
    /// This is the write-time promotion seam for disk-backed segment writers:
    /// the segment is already present in local staging, so copying its immutable
    /// Region A/B bytes directly into L2 avoids both an object-store GET and a
    /// segment-sized `Arc<[u8]>`. The cache entry uses the same checksummed file
    /// format as [`Self::put`].
    pub async fn put_file_range(
        &self,
        key: impl Into<String>,
        class: L2Class,
        source: impl AsRef<Path>,
        offset: u64,
        len: u64,
    ) -> std::io::Result<()> {
        if len > self.inner.max_bytes {
            return Ok(()); // it could not stay
        }
        let source = source.as_ref().to_path_buf();
        self.admit(key.into(), move |temp, path, key| {
            write_entry_file_range(temp, path, key, class, &source, offset, len)
        })
        .await
    }

    /// Take `key` in unless it is resident or being written: `write` (temporary
    /// path, final path, key) makes its file.
    ///
    /// The file is written without the `mutation` lock, because a large one takes
    /// seconds and reads that store a range wait for that lock.
    async fn admit<W>(&self, key: String, write: W) -> std::io::Result<()>
    where
        W: FnOnce(&Path, &Path, &str) -> std::io::Result<EntryMeta> + Send + 'static,
    {
        if key.len() > MAX_KEY_BYTES {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "persistent cache key exceeds 16 MiB",
            ));
        }
        let final_path = self.entry_path(&key);
        let staged = {
            let _guard = self.inner.mutation.lock().await;
            if self.refresh_resident(&key) || !self.staging().insert(final_path.clone()) {
                return Ok(());
            }
            StagedFile {
                store: self.clone(),
                temp_path: final_path.with_extension(format!(
                    "tmp-{}-{}",
                    std::process::id(),
                    TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed)
                )),
                final_path,
            }
        };
        let key_for_write = key.clone();
        // The task owns the staged file: a caller that goes away leaves nothing.
        let (staged, meta) = tokio::task::spawn_blocking(move || {
            let meta = write(&staged.temp_path, &staged.final_path, &key_for_write)?;
            Ok::<_, std::io::Error>((staged, meta))
        })
        .await
        .map_err(join_error)??;

        let guard = Arc::clone(&self.inner.mutation).lock_owned().await;
        std::fs::rename(&staged.temp_path, &staged.final_path)?;
        drop(staged);
        self.index(key.clone(), meta);
        self.finish_admission(&key, guard).await
    }

    /// Whether `key` is resident; if so it counts as used now, and a pin that was
    /// skipped earlier (budget exhausted then, maybe not now) is tried again.
    fn refresh_resident(&self, key: &str) -> bool {
        let Some(existing) = self.inner.entries.get(key) else {
            return false;
        };
        existing.touch.store(self.next_tick(), Ordering::Relaxed);
        drop(existing);
        self.protect_on_admit(key);
        true
    }

    fn staging(&self) -> std::sync::MutexGuard<'_, std::collections::HashSet<PathBuf>> {
        self.inner
            .staging
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Read and checksum-verify a complete value.
    pub async fn get(&self, key: &str) -> std::io::Result<Option<Arc<[u8]>>> {
        let Some(meta) = self.inner.entries.get(key).map(|entry| entry.clone()) else {
            return Ok(None);
        };
        let meta_for_read = meta.clone();
        self.note_group_hit(key);
        let result = tokio::task::spawn_blocking(move || read_full_value(&meta_for_read))
            .await
            .map_err(join_error)?;
        match result {
            Ok(bytes) => {
                meta.touch.store(self.next_tick(), Ordering::Relaxed);
                self.heal_on_hit(key, &meta);
                Ok(Some(Arc::from(bytes)))
            }
            Err(error) if is_rebuildable_miss(&error) => {
                self.remove_indexed(key, true);
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    /// Read a byte subrange relative to the cached value.
    ///
    /// Every touched 64 KiB chunk is checked against its persisted CRC before
    /// any requested bytes are returned. All touched chunks are fetched as one
    /// contiguous envelope, avoiding a seek/read syscall per checksum chunk.
    pub async fn get_range(
        &self,
        key: &str,
        offset: u64,
        len: u64,
    ) -> std::io::Result<Option<Arc<[u8]>>> {
        let Some(meta) = self.inner.entries.get(key).map(|entry| entry.clone()) else {
            return Ok(None);
        };
        let Some(end) = offset.checked_add(len) else {
            return Ok(None);
        };
        if end > meta.value_len {
            return Ok(None);
        }
        let meta_for_read = meta.clone();
        let result =
            tokio::task::spawn_blocking(move || read_verified_range(&meta_for_read, offset, len))
                .await
                .map_err(join_error)?;
        match result {
            Ok(bytes) => {
                meta.touch.store(self.next_tick(), Ordering::Relaxed);
                self.note_group_hit(key);
                self.heal_on_hit(key, &meta);
                Ok(Some(Arc::from(bytes)))
            }
            Err(error) if is_rebuildable_miss(&error) => {
                self.remove_indexed(key, true);
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    /// Remove a single logical entry. Failure to delete a cache file is
    /// intentionally best-effort; the next startup can reclaim it.
    pub fn remove(&self, key: &str) -> bool {
        self.remove_indexed(key, true)
    }

    /// The indexed keys matching `predicate` — a lock-free snapshot (entries
    /// put or removed concurrently may or may not appear).
    pub fn keys_where(&self, predicate: impl Fn(&str) -> bool) -> Vec<String> {
        self.inner
            .entries
            .iter()
            .filter(|entry| predicate(entry.key()))
            .map(|entry| entry.key().clone())
            .collect()
    }

    /// Remove every indexed entry whose logical key matches `predicate`.
    ///
    /// An entry still being written is not seen: for bytes that are gone for
    /// good, call [`Self::retire`], which drops it when it arrives.
    pub async fn remove_where(&self, predicate: impl Fn(&str) -> bool) -> usize {
        let _guard = self.inner.mutation.lock().await;
        let victims: Vec<String> = self
            .inner
            .entries
            .iter()
            .filter(|entry| predicate(entry.key()))
            .map(|entry| entry.key().clone())
            .collect();
        let mut removed = 0;
        for key in victims {
            removed += usize::from(self.remove_indexed(&key, true));
        }
        removed
    }

    /// The bytes at `location` are gone for good: a segment, or, with a trailing
    /// `/`, everything below a directory. Removes every entry made from them, in
    /// every key family and under any scheme alias or absolute local spelling,
    /// and drops writes that finish later. Returns how many entries it removed.
    pub fn retire(&self, location: &str) -> usize {
        let location = canonical_location(location);
        // Remember first, then sweep: a write that lands after the sweep sees
        // the retirement in `finish_admission`.
        self.retired().remember(&location);
        let mut only = RetiredLocations::default();
        only.remember(&location);
        self.keys_where(|key| only.covers(&canonical_location(entry_location(key))))
            .into_iter()
            .filter(|key| self.remove_indexed(key, true))
            .count()
    }

    fn retired(&self) -> std::sync::MutexGuard<'_, RetiredLocations> {
        self.inner
            .retired
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The last step of every write: drop the entry if its bytes were retired
    /// meanwhile, otherwise pin it when a grant covers it; then make room.
    /// `writing` is the write's `mutation` guard: eviction keeps it to its end,
    /// so no write can find a file that is about to be unlinked.
    async fn finish_admission(
        &self,
        key: &str,
        writing: tokio::sync::OwnedMutexGuard<()>,
    ) -> std::io::Result<()> {
        let retired = self
            .retired()
            .covers(&canonical_location(entry_location(key)));
        if retired {
            self.remove_indexed(key, true);
        } else {
            if self.evicted().take(key)
                && let Some(entry) = self.inner.entries.get(key)
            {
                entry.touch.fetch_max(self.next_tick(), Ordering::Relaxed);
            }
            self.protect_on_admit(key);
        }
        if self.resident_bytes() > self.inner.max_bytes {
            // A scan of the index and a batch of unlinks: not on a worker thread.
            let store = self.clone();
            tokio::task::spawn_blocking(move || {
                store.evict_blocking();
                drop(writing);
            })
            .await
            .map_err(join_error)?;
        }
        Ok(())
    }

    fn evicted(&self) -> std::sync::MutexGuard<'_, RecentlyEvicted> {
        self.inner
            .evicted
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Recency tick for a READ or classification. Always >= 2: new entries
    /// (and entries restored at open) sit at touch 1, so any entry that has
    /// been read or classified resident since outranks every never-read one
    /// in LRU eviction (scan resistance), with no tie against them to fall
    /// to hash order (TD-IOBUDGET-3).
    fn next_tick(&self) -> u64 {
        self.inner.clock.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn entry_path(&self, key: &str) -> PathBuf {
        let digest = Sha256::digest(key.as_bytes());
        let shard = (digest[0] as usize) % SHARDS;
        let mut name = String::with_capacity(digest.len() * 2 + 5);
        for byte in digest {
            use std::fmt::Write as _;
            let _ = write!(name, "{byte:02x}");
        }
        name.push_str(".pxl2");
        self.inner.base.join(format!("shard_{shard:02}")).join(name)
    }

    fn rebuild_index(&self) -> std::io::Result<()> {
        for shard in 0..SHARDS {
            let shard_path = self.inner.base.join(format!("shard_{shard:02}"));
            for dir_entry in std::fs::read_dir(shard_path)? {
                let Ok(dir_entry) = dir_entry else {
                    continue;
                };
                let path = dir_entry.path();
                if path.extension().and_then(|ext| ext.to_str()) != Some("pxl2") {
                    let _ = std::fs::remove_file(path);
                    continue;
                }
                match read_entry_metadata(&path) {
                    Ok((key, meta)) => {
                        self.index(key, meta);
                    }
                    Err(_) => {
                        let _ = std::fs::remove_file(path);
                    }
                }
            }
        }
        Ok(())
    }

    fn evict_blocking(&self) {
        while self.resident_bytes() > self.inner.max_bytes {
            // Ordinary pressure never touches protected entries (SC-TE4). If
            // nothing evictable remains, stop over-budget rather than deleting
            // a pin — over-budget is an observable degradation the authority
            // reports, not something the cache silently resolves.
            let victims = self.eviction_batch();
            if victims.is_empty() {
                break;
            }
            for victim in victims {
                self.evict_one(&victim);
            }
        }
    }

    /// The entries to evict now: enough to free the excess and a small batch on
    /// top, and at most one entry more. Each comes from the owner that holds the
    /// most at that point, so an owner below an equal share of what is not pinned
    /// loses nothing, and what it leaves unused is shared by the others. An owner
    /// gives up its least valuable entry: one too large to keep within a share
    /// (it would otherwise take all its neighbours with it), then by class and
    /// last use.
    fn eviction_batch(&self) -> Vec<String> {
        #[cfg(test)]
        self.inner.evict_scans.fetch_add(1, Ordering::Relaxed);
        #[derive(Default)]
        struct Held {
            bytes: u64,
            entries: Vec<(L2Class, u64, String, u64)>,
        }
        let mut owners: std::collections::HashMap<String, Held> = std::collections::HashMap::new();
        let mut evictable = 0u64;
        for entry in &self.inner.entries {
            let meta = entry.value();
            if meta.protected.load(Ordering::Acquire) {
                continue;
            }
            evictable += meta.file_len;
            let owner = (self.inner.owner_of)(entry_location(entry.key()));
            if !owners.contains_key(owner) {
                owners.insert(owner.to_string(), Held::default());
            }
            if let Some(held) = owners.get_mut(owner) {
                held.bytes += meta.file_len;
                held.entries.push((
                    meta.class,
                    meta.touch.load(Ordering::Relaxed),
                    entry.key().clone(),
                    meta.file_len,
                ));
            }
        }
        let batch = self.inner.max_bytes / EVICTION_BATCH_DIVISOR;
        let mut excess = self
            .resident_bytes()
            .saturating_sub(self.inner.max_bytes - batch);
        let share = fair_share(
            owners.values().map(|held| held.bytes).collect(),
            evictable.saturating_sub(excess),
        );
        // Only owners above the share can be asked; each is sorted once.
        let mut largest: std::collections::BinaryHeap<(u64, usize)> = Default::default();
        let mut queues = Vec::new();
        for mut held in owners.into_values() {
            if held.bytes > share {
                held.entries
                    .sort_unstable_by(|a, b| (a.3 <= share, a).cmp(&(b.3 <= share, b)));
                largest.push((held.bytes, queues.len()));
                queues.push(held.entries.into_iter());
            }
        }
        let mut victims = Vec::new();
        while excess > 0
            && let Some((bytes, owner)) = largest.pop()
        {
            if let Some((_, _, key, len)) = queues[owner].next() {
                excess = excess.saturating_sub(len);
                largest.push((bytes.saturating_sub(len), owner));
                victims.push(key);
            }
        }
        victims
    }

    fn evict_one(&self, victim: &str) {
        {
            // Re-check under the protection mutex: every pin is taken under
            // it, so a pin cannot land between this check and the removal
            // (final SC4-2 review: a concurrent registration sweep could pin
            // the chosen victim, and pressure then deleted a protected entry).
            // A victim pinned or removed since selection is simply skipped:
            // the next pass re-selects (the pinned one is filtered out), so
            // the loop still terminates when nothing evictable remains.
            #[cfg(test)]
            if let Some(hook) = self
                .inner
                .evict_hook
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .as_ref()
            {
                hook(self, victim);
            }
            // The unlink runs after the guard drops (review S4): no blocking
            // file I/O under the protection mutex.
            let unlink = {
                let _guard = self.protection_guard();
                let path = self
                    .inner
                    .entries
                    .get(victim)
                    .filter(|meta| !meta.protected.load(Ordering::Acquire))
                    .map(|meta| meta.path.clone());
                path.filter(|_| self.remove_indexed(victim, false))
            };
            if let Some(path) = unlink {
                self.evicted()
                    .remember(victim, self.entry_count().max(MIN_EVICTED_MEMORY));
                let _ = std::fs::remove_file(path);
            }
        }
    }

    /// Index `meta` and count its bytes, in place of what `key` named before.
    fn index(&self, key: String, meta: EntryMeta) {
        let (class, file_len) = (meta.class as usize, meta.file_len);
        if let Some(old) = self.inner.entries.insert(key, Arc::new(meta)) {
            self.inner
                .resident_bytes
                .fetch_sub(old.file_len, Ordering::Relaxed);
            self.inner.class_resident_bytes[old.class as usize]
                .fetch_sub(old.file_len, Ordering::Relaxed);
        }
        self.inner
            .resident_bytes
            .fetch_add(file_len, Ordering::Relaxed);
        self.inner.class_resident_bytes[class].fetch_add(file_len, Ordering::Relaxed);
    }

    fn remove_indexed(&self, key: &str, delete_file: bool) -> bool {
        let Some((_, meta)) = self.inner.entries.remove(key) else {
            return false;
        };
        self.release_pin(&meta);
        let _ =
            self.inner
                .resident_bytes
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
                    Some(current.saturating_sub(meta.file_len))
                });
        let _ = self.inner.class_resident_bytes[meta.class as usize].try_update(
            Ordering::Relaxed,
            Ordering::Relaxed,
            |current| Some(current.saturating_sub(meta.file_len)),
        );
        if delete_file {
            let _ = std::fs::remove_file(&meta.path);
        }
        true
    }

    #[cfg(test)]
    fn entry_path_for_test(&self, key: &str) -> PathBuf {
        self.entry_path(key)
    }
}

fn write_entry_file(
    temp_path: &Path,
    final_path: &Path,
    key: &str,
    class: L2Class,
    value: &[u8],
) -> std::io::Result<EntryMeta> {
    let mut checksum = Crc32::new();
    checksum.update(value);
    let value_crc = checksum.finalize();
    let chunk_crcs: Vec<u32> = value
        .chunks(CHECKSUM_CHUNK_BYTES as usize)
        .map(|chunk| {
            let mut checksum = Crc32::new();
            checksum.update(chunk);
            checksum.finalize()
        })
        .collect();
    let chunk_count = u32::try_from(chunk_crcs.len()).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "persistent cache chunk count exceeds u32",
        )
    })?;
    let key_len = u32::try_from(key.len()).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "persistent cache key length exceeds u32",
        )
    })?;
    let value_len = value.len() as u64;
    let mut file = create_private_file(temp_path)?;
    file.write_all(MAGIC)?;
    file.write_all(&[class as u8])?;
    file.write_all(&key_len.to_le_bytes())?;
    file.write_all(&value_len.to_le_bytes())?;
    file.write_all(&value_crc.to_le_bytes())?;
    file.write_all(&chunk_count.to_le_bytes())?;
    file.write_all(key.as_bytes())?;
    for crc in &chunk_crcs {
        file.write_all(&crc.to_le_bytes())?;
    }
    file.write_all(value)?;
    file.sync_all()?;
    let crc_table_len = u64::from(chunk_count) * 4;
    let value_offset = HEADER_LEN + key.len() as u64 + crc_table_len;
    let file_len = value_offset + value_len;
    Ok(EntryMeta {
        path: final_path.to_path_buf(),
        value_offset,
        value_len,
        file_len,
        value_crc,
        chunk_crcs: Arc::from(chunk_crcs),
        class,
        protected: AtomicBool::new(false),
        pin_group: std::sync::Mutex::new(None),
        touch: AtomicU64::new(1),
    })
}

#[allow(clippy::too_many_arguments)]
fn write_entry_file_range(
    temp_path: &Path,
    final_path: &Path,
    key: &str,
    class: L2Class,
    source_path: &Path,
    source_offset: u64,
    value_len: u64,
) -> std::io::Result<EntryMeta> {
    let source_end = source_offset.checked_add(value_len).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "persistent cache source range overflows u64",
        )
    })?;
    let mut source = std::fs::File::open(source_path)?;
    if source.metadata()?.len() < source_end {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "persistent cache source range exceeds local file",
        ));
    }
    source.seek(SeekFrom::Start(source_offset))?;

    let chunk_count_u64 = if value_len == 0 {
        0
    } else {
        value_len.div_ceil(CHECKSUM_CHUNK_BYTES)
    };
    let chunk_count = u32::try_from(chunk_count_u64).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "persistent cache chunk count exceeds u32",
        )
    })?;
    let key_len = u32::try_from(key.len()).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "persistent cache key length exceeds u32",
        )
    })?;
    let crc_table_len = u64::from(chunk_count) * 4;
    let value_offset = HEADER_LEN
        .checked_add(key.len() as u64)
        .and_then(|offset| offset.checked_add(crc_table_len))
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "persistent cache entry offset overflows u64",
            )
        })?;
    let file_len = value_offset.checked_add(value_len).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "persistent cache entry length overflows u64",
        )
    })?;
    let mut output = create_private_file(temp_path)?;
    output.write_all(MAGIC)?;
    output.write_all(&[class as u8])?;
    output.write_all(&key_len.to_le_bytes())?;
    output.write_all(&value_len.to_le_bytes())?;
    output.write_all(&0u32.to_le_bytes())?;
    output.write_all(&chunk_count.to_le_bytes())?;
    output.write_all(key.as_bytes())?;
    output.seek(SeekFrom::Start(value_offset))?;

    let mut value_checksum = Crc32::new();
    let mut chunk_crcs = Vec::with_capacity(chunk_count as usize);
    let mut remaining = value_len;
    let mut buffer = vec![0u8; CHECKSUM_CHUNK_BYTES as usize];
    while remaining > 0 {
        let take = usize::try_from(remaining.min(CHECKSUM_CHUNK_BYTES)).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "persistent cache chunk length exceeds usize",
            )
        })?;
        source.read_exact(&mut buffer[..take])?;
        value_checksum.update(&buffer[..take]);
        let mut chunk_checksum = Crc32::new();
        chunk_checksum.update(&buffer[..take]);
        chunk_crcs.push(chunk_checksum.finalize());
        output.write_all(&buffer[..take])?;
        remaining -= take as u64;
    }
    let value_crc = value_checksum.finalize();
    output.seek(SeekFrom::Start(21))?;
    output.write_all(&value_crc.to_le_bytes())?;
    output.seek(SeekFrom::Start(HEADER_LEN + key.len() as u64))?;
    for crc in &chunk_crcs {
        output.write_all(&crc.to_le_bytes())?;
    }
    output.sync_all()?;
    Ok(EntryMeta {
        path: final_path.to_path_buf(),
        value_offset,
        value_len,
        file_len,
        value_crc,
        chunk_crcs: Arc::from(chunk_crcs),
        class,
        protected: AtomicBool::new(false),
        pin_group: std::sync::Mutex::new(None),
        touch: AtomicU64::new(1),
    })
}

fn read_entry_metadata(path: &Path) -> std::io::Result<(String, EntryMeta)> {
    let mut file = std::fs::File::open(path)?;
    let actual_len = file.metadata()?.len();
    let mut header = [0u8; HEADER_LEN as usize];
    file.read_exact(&mut header)?;
    if &header[..8] != MAGIC {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "persistent cache magic mismatch",
        ));
    }
    let class = L2Class::parse(header[8])?;
    let key_len = u32::from_le_bytes(header[9..13].try_into().map_err(|_| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid key length field")
    })?) as usize;
    if key_len > MAX_KEY_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "persistent cache key length exceeds limit",
        ));
    }
    let value_len = u64::from_le_bytes(header[13..21].try_into().map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid value length field",
        )
    })?);
    let value_crc = u32::from_le_bytes(header[21..25].try_into().map_err(|_| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid checksum field")
    })?);
    let chunk_count = u32::from_le_bytes(header[25..29].try_into().map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid checksum chunk-count field",
        )
    })?);
    let expected_chunk_count = if value_len == 0 {
        0
    } else {
        value_len.div_ceil(CHECKSUM_CHUNK_BYTES)
    };
    if u64::from(chunk_count) != expected_chunk_count {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "persistent cache checksum chunk count mismatch",
        ));
    }
    let crc_table_len = u64::from(chunk_count) * 4;
    let expected_len = HEADER_LEN
        .checked_add(key_len as u64)
        .and_then(|len| len.checked_add(crc_table_len))
        .and_then(|len| len.checked_add(value_len))
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "persistent cache entry length overflow",
            )
        })?;
    if actual_len != expected_len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("persistent cache length {actual_len} != expected {expected_len}"),
        ));
    }
    let mut key_bytes = vec![0u8; key_len];
    file.read_exact(&mut key_bytes)?;
    let key = String::from_utf8(key_bytes).map_err(|error| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("persistent cache key is not UTF-8: {error}"),
        )
    })?;
    let crc_table_bytes = usize::try_from(crc_table_len).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "persistent cache checksum table does not fit address space",
        )
    })?;
    let mut encoded_crcs = vec![0u8; crc_table_bytes];
    file.read_exact(&mut encoded_crcs)?;
    let mut chunk_crcs = Vec::with_capacity(chunk_count as usize);
    for encoded in encoded_crcs.as_chunks::<4>().0 {
        chunk_crcs.push(u32::from_le_bytes(*encoded));
    }
    let value_offset = HEADER_LEN + key_len as u64 + crc_table_len;
    Ok((
        key,
        EntryMeta {
            path: path.to_path_buf(),
            value_offset,
            value_len,
            file_len: actual_len,
            value_crc,
            chunk_crcs: Arc::from(chunk_crcs),
            class,
            protected: AtomicBool::new(false),
            pin_group: std::sync::Mutex::new(None),
            touch: AtomicU64::new(1),
        },
    ))
}

fn read_full_value(meta: &EntryMeta) -> std::io::Result<Vec<u8>> {
    let len = usize::try_from(meta.value_len).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "persistent cache value does not fit address space",
        )
    })?;
    let value = read_value_range(meta, 0, meta.value_len)?;
    if value.len() != len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "persistent cache value was truncated",
        ));
    }
    let mut checksum = Crc32::new();
    checksum.update(&value);
    if checksum.finalize() != meta.value_crc {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "persistent cache value checksum mismatch",
        ));
    }
    Ok(value)
}

fn read_value_range(meta: &EntryMeta, offset: u64, len: u64) -> std::io::Result<Vec<u8>> {
    let len = usize::try_from(len).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "persistent cache range does not fit address space",
        )
    })?;
    let mut file = std::fs::File::open(&meta.path)?;
    file.seek(SeekFrom::Start(meta.value_offset + offset))?;
    let mut bytes = vec![0u8; len];
    file.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn read_verified_range(meta: &EntryMeta, offset: u64, len: u64) -> std::io::Result<Vec<u8>> {
    if len == 0 {
        return Ok(Vec::new());
    }
    let end = offset.checked_add(len).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "persistent cache range overflow",
        )
    })?;
    let expected_len = usize::try_from(len).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "persistent cache range does not fit address space",
        )
    })?;
    let first_chunk = offset / CHECKSUM_CHUNK_BYTES;
    let last_chunk = (end - 1) / CHECKSUM_CHUNK_BYTES;
    let verified_start = first_chunk * CHECKSUM_CHUNK_BYTES;
    let verified_end = ((last_chunk + 1) * CHECKSUM_CHUNK_BYTES).min(meta.value_len);
    let verified_len = usize::try_from(verified_end - verified_start).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "persistent cache verified envelope does not fit address space",
        )
    })?;
    let mut file = std::fs::File::open(&meta.path)?;
    file.seek(SeekFrom::Start(meta.value_offset + verified_start))?;
    let mut verified = vec![0u8; verified_len];
    file.read_exact(&mut verified)?;

    for chunk_index in first_chunk..=last_chunk {
        let chunk_start = chunk_index * CHECKSUM_CHUNK_BYTES;
        let chunk_end = (chunk_start + CHECKSUM_CHUNK_BYTES).min(meta.value_len);
        let relative_start = usize::try_from(chunk_start - verified_start).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "persistent cache checksum start does not fit address space",
            )
        })?;
        let relative_end = usize::try_from(chunk_end - verified_start).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "persistent cache checksum end does not fit address space",
            )
        })?;
        let chunk = verified.get(relative_start..relative_end).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "persistent cache checksum chunk lies outside verified envelope",
            )
        })?;
        let mut checksum = Crc32::new();
        checksum.update(chunk);
        let expected_crc = meta
            .chunk_crcs
            .get(usize::try_from(chunk_index).map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "persistent cache chunk index does not fit address space",
                )
            })?)
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "persistent cache checksum chunk is missing",
                )
            })?;
        if checksum.finalize() != *expected_crc {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "persistent cache chunk checksum mismatch",
            ));
        }
    }
    let requested_start = usize::try_from(offset - verified_start).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "persistent cache result start does not fit address space",
        )
    })?;
    let requested_end = requested_start.checked_add(expected_len).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "persistent cache result range overflow",
        )
    })?;
    if requested_end > verified.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "persistent cache verified range was truncated",
        ));
    }
    verified.copy_within(requested_start..requested_end, 0);
    verified.truncate(expected_len);
    Ok(verified)
}

fn is_rebuildable_miss(error: &std::io::Error) -> bool {
    matches!(
        error.kind(),
        std::io::ErrorKind::NotFound
            | std::io::ErrorKind::InvalidData
            | std::io::ErrorKind::UnexpectedEof
    )
}

/// TD-TIER-1 SC4-2: one reservation grant's protection share.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProtectionGroup {
    /// Stable group identity (the grant id).
    pub id: String,
    /// The collection's segment-root prefixes (each ending in `/`).
    pub prefixes: Vec<String>,
    /// Bytes this group may pin (the grant's reserved bytes).
    pub budget_bytes: u64,
}

/// Bytes pinned under one group (shared by the policy and the entries), and
/// TD-TIER-1 SC6 S2: the group's READ liveness — the idle-reclaim policy's
/// signal. `last_hit_unix_secs == 0` means no hit since registration.
#[derive(Debug, Default)]
struct GroupCounter {
    pinned: AtomicU64,
    hits: AtomicU64,
    last_hit_unix_secs: AtomicI64,
    /// Set when one of this group's pins is released (its budget may have
    /// room again). Never cleared by a heal attempt; a group change rebuilds
    /// it.
    freed: AtomicBool,
}

/// Hit-heal attempts granted per released group pin (SC4-3 review S1).
const HEAL_ATTEMPTS_PER_FREE: u32 = 256;

#[derive(Debug)]
struct PolicyGroup {
    /// Canonical-form prefixes.
    prefixes: Vec<String>,
    budget: u64,
    counter: Arc<GroupCounter>,
}

#[derive(Debug, Default)]
struct ProtectionPolicy {
    groups: std::collections::BTreeMap<String, PolicyGroup>,
}

impl ProtectionPolicy {
    /// The first group (by id) whose prefix the key contains, in canonical
    /// form.
    fn matching_group(&self, key: &str) -> Option<&PolicyGroup> {
        // SC4-4: grants protect WHOLE segment objects only. A segment's
        // region keys (control, Region A, survivor ranges) are redundant once
        // the object is resident — a region miss is served from the resident
        // object with no GET — and charging both made whole-object coverage
        // unfittable in a grant sized to the collection.
        if self.groups.is_empty()
            || (!key.starts_with(OBJECT_KEY_PREFIX) && !key.starts_with(REGION_KEY_PREFIX))
        {
            return None;
        }
        self.groups.values().find(|group| {
            group
                .prefixes
                .iter()
                .any(|prefix| protection_prefix_matches(key, prefix))
        })
    }
}

/// TD-TIER-1 SC4-4: the persistent-L2 key holding a WHOLE immutable segment
/// object, addressed by the same path string the segment readers use (the
/// region keys `invariants/control/{path}` follow the same convention). The
/// path embeds the collection's segment root, so a grant's prefix protection
/// pins the object automatically.
///
/// Canonicalized (review B2): flush seeds under its publish URL while readers
/// and compaction use the LIST URL, which can spell the same object
/// differently (`adls://` vs `az://`); one canonical key keeps
/// seed, read and forget on the same entry.
pub fn object_key(path: &str) -> String {
    format!("{OBJECT_KEY_PREFIX}{}", canonical_location(path))
}

/// Create `path` readable by the server's own user only (entries are copies of
/// stored rows), and close a directory an earlier version left open.
fn create_private_dir(path: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

/// Create a new entry file readable by the server's own user only.
fn create_private_file(path: &Path) -> std::io::Result<std::fs::File> {
    let mut options = std::fs::OpenOptions::new();
    options.create_new(true).read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path)
}

/// The on-disk size of an entry: what pins and the budget are charged.
fn stored_len(key: &str, value_len: u64) -> u64 {
    HEADER_LEN
        .saturating_add(key.len() as u64)
        .saturating_add(value_len.div_ceil(CHECKSUM_CHUNK_BYTES).saturating_mul(4))
        .saturating_add(value_len)
}

/// TD-COMPACT-2b: the persistent-L2 key prefix for a REGION-GROUP extent
/// entry. Unlike [`OBJECT_KEY_PREFIX`] (whole objects), these hold only the
/// byte ranges of one region group (control, Region A, Region B, etc.) of a
/// specific segment — the granularity the cache-policy pins.
const REGION_KEY_PREFIX: &str = "pax-region-v1/";

/// The persistent-L2 key holding a region-group extent of a segment, keyed
/// by the group name and the segment path (TD-COMPACT-2b). Example:
/// `pax-region-v1/index/{canonical_path}`.
pub fn region_key(group: &str, path: &str) -> String {
    format!("{REGION_KEY_PREFIX}{group}/{}", canonical_location(path))
}

/// Prefix of every whole-object key ([`object_key`]).
// Version the disposable key namespace: old keys collapsed distinct cloud
// objects. Never reuse those bytes under the corrected identity contract.
const OBJECT_KEY_PREFIX: &str = "pax-object-v2/";

/// The most any one owner may keep so that together they keep `target` bytes:
/// owners that hold less leave the rest to the others.
fn fair_share(mut held: Vec<u64>, mut target: u64) -> u64 {
    held.sort_unstable();
    let owners = held.len();
    for (i, bytes) in held.into_iter().enumerate() {
        let share = target / (owners - i) as u64;
        if bytes > share {
            return share;
        }
        target -= bytes;
    }
    u64::MAX
}

/// The object an entry's bytes came from, for every key family the SST engine
/// writes; a key of no known family is its own location.
fn entry_location(key: &str) -> &str {
    /// Drop the `:{offset}:{length}` of a byte-range key.
    fn without_range(key: &str) -> &str {
        key.rsplitn(3, ':').nth(2).unwrap_or(key)
    }
    if let Some(location) = [
        OBJECT_KEY_PREFIX,
        "invariants/control/",
        "invariants/region-a/",
    ]
    .iter()
    .find_map(|prefix| key.strip_prefix(prefix))
    {
        return location;
    }
    if let Some((_, location)) = key
        .strip_prefix(REGION_KEY_PREFIX)
        .and_then(|rest| rest.split_once('/'))
    {
        return location;
    }
    if let Some(rest) = key.strip_prefix("survivor-parent/") {
        return without_range(rest);
    }
    // `survivor-exact/{scope}/{kind}:{location}:{offset}:{length}`
    // (`CacheKey::persistent_key`); a named scope carries its name's length,
    // because the name may itself contain `/`.
    if let Some(rest) = key.strip_prefix("survivor-exact/") {
        let after_name = rest.strip_prefix("n:").and_then(|named| {
            let (len, name) = named.split_once(':')?;
            name.get(len.parse::<usize>().ok()?..)
        });
        if let Some((_, location)) = after_name
            .unwrap_or(rest)
            .split_once('/')
            .and_then(|(_, kind_and_range)| kind_and_range.split_once(':'))
        {
            return without_range(location);
        }
    }
    key
}

fn protection_prefix_matches(key: &str, prefix: &str) -> bool {
    // Strip whichever key form this is, then prefix-match the remaining
    // canonical location path (TD-COMPACT-2b: region keys carry an extra
    // `{group}/` segment between the prefix and the location).
    let location = key
        .strip_prefix(OBJECT_KEY_PREFIX)
        .or_else(|| {
            key.strip_prefix(REGION_KEY_PREFIX).and_then(|rest| {
                // Skip the {group}/ segment to get to the canonical location.
                rest.find('/').map(|i| &rest[i + 1..])
            })
        })
        .unwrap_or(key);
    // Segment-boundary match: a prefix names a directory (or an exact
    // object), so `…/x//data` must NOT cover the sibling `…/x//data-other`
    // (a plain string prefix would — `data-other` starts with `data`).
    let trimmed = prefix.strip_suffix('/').unwrap_or(prefix);
    let Some(rest) = location.strip_prefix(trimmed) else {
        return false;
    };
    rest.is_empty() || rest.starts_with('/')
}

/// Normalize only documented backend scheme aliases and absolute local URLs.
/// Cloud object-key bytes (including slash runs and embedded URI-like text)
/// remain exact. Relative file URLs and bare relative paths can resolve under
/// different roots; only the filesystem resolver can establish their identity.
pub fn canonical_location(raw: &str) -> String {
    let local = raw.strip_prefix("file://").unwrap_or(raw);
    if Path::new(local).is_absolute() {
        // Local slash runs and `.` components name the same path. Preserve
        // parent components (symlinks make folding `..` unsafe) and a trailing
        // separator used by collection-prefix/orphan reconciliation.
        let mut resolved = Path::new(local)
            .components()
            .collect::<PathBuf>()
            .to_string_lossy()
            .into_owned();
        if (local.ends_with('/') || local.ends_with(std::path::MAIN_SEPARATOR))
            && !resolved.ends_with(std::path::MAIN_SEPARATOR)
        {
            resolved.push(std::path::MAIN_SEPARATOR);
        }
        return resolved;
    }
    if let Some((scheme, key)) = raw.split_once("://") {
        let canonical = match scheme {
            "abfss" | "abfs" | "adls" | "azure" => "az",
            "gcs" => "gs",
            _ => return raw.to_string(),
        };
        return format!("{canonical}://{key}");
    }
    raw.to_string()
}

/// Outcome of a [`PersistentByteStore::set_protection_groups`] reconcile.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProtectionSweep {
    /// Entries newly pinned under the policy.
    pub protected: u64,
    /// Entries unpinned because their prefix left the policy.
    pub unprotected: u64,
    /// Matching entries left unpinned because the armed budget was exhausted
    /// (coverage degraded, never forced).
    pub skipped_over_budget: u64,
}

fn budget_error(message: &str) -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::ResourceBusy, /* semantically: admission refused */
        format!("TD-TIER-1 SC3 protection budget exceeded: {message}"),
    )
}

fn join_error(error: tokio::task::JoinError) -> std::io::Error {
    std::io::Error::other(format!("persistent cache worker failed: {error}"))
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::{
        CHECKSUM_CHUNK_BYTES, L2Class, PersistentByteStore, ProtectionGroup, canonical_location,
        object_key, stored_len,
    };
    use std::io::{Seek, SeekFrom, Write};
    use std::sync::Arc;

    /// The entries are copies of stored rows, so only the server's own user
    /// may read them: also in a directory an earlier version left open.
    #[cfg(unix)]
    #[tokio::test]
    async fn cache_files_and_directories_are_private_to_the_server_user() {
        use std::os::unix::fs::PermissionsExt;
        fn assert_private(path: &std::path::Path) {
            let mode = std::fs::metadata(path).expect("stat").permissions().mode() & 0o777;
            let expected = if path.is_dir() { 0o700 } else { 0o600 };
            assert_eq!(mode, expected, "{} has mode {mode:o}", path.display());
            if path.is_dir() {
                for entry in std::fs::read_dir(path).expect("read dir") {
                    assert_private(&entry.expect("entry").path());
                }
            }
        }
        let dir = tempfile::tempdir().expect("test tempdir");
        let base = dir.path().join("cache");
        std::fs::create_dir_all(base.join("shard_00")).expect("earlier directory");
        for open in [base.clone(), base.join("shard_00")] {
            std::fs::set_permissions(open, std::fs::Permissions::from_mode(0o755)).expect("chmod");
        }
        let source = dir.path().join("source");
        std::fs::write(&source, [7u8; 256]).expect("source");

        let store = PersistentByteStore::open(&base, 1 << 20).expect("open");
        store
            .put("a", L2Class::Survivor, Arc::from([1u8; 64].as_slice()))
            .await
            .expect("put");
        store
            .put_file_range("b".to_string(), L2Class::Invariants, &source, 0, 256)
            .await
            .expect("put file");
        store.staging_dir().expect("staging");
        assert_eq!(store.entry_count(), 2);
        assert_private(&base);
    }

    /// Every key the SST engine derives from the segment at `path`.
    fn every_key_of(path: &str) -> Vec<String> {
        use crate::{CacheKey, CacheKind, CacheScope};
        let exact = |scope| {
            CacheKey::with_scope(scope, CacheKind::QuantizedCodes, format!("{path}:100:64"))
                .persistent_key("survivor-exact")
        };
        vec![
            object_key(path),
            super::region_key("index", path),
            format!("invariants/control/{path}"),
            format!("invariants/region-a/{path}"),
            format!("survivor-parent/{path}:100:64"),
            exact(CacheScope::Shared),
            exact(CacheScope::StableTenant(7)),
            exact(CacheScope::Named("a/2:b".into())),
        ]
    }

    async fn put_all(store: &PersistentByteStore, keys: &[String]) {
        for key in keys {
            store
                .put(key, L2Class::Invariants, Arc::from([1u8; 64].as_slice()))
                .await
                .expect("put");
        }
    }

    /// A dropped collection leaves no entry of any key family, under any
    /// spelling of its directory, also not from a write that finishes after
    /// the drop. A sibling whose name merely starts the same keeps its own,
    /// and may still write.
    #[tokio::test]
    async fn retiring_a_directory_drops_every_entry_below_it_for_good() {
        let dir = tempfile::tempdir().expect("test tempdir");
        let store = PersistentByteStore::open(dir.path(), 1 << 20).expect("open");
        let doomed = every_key_of("adls://bucket/tenant/collection-12/data/L1.pax");
        let sibling = every_key_of("az://bucket/tenant/collection-123/data/L1.pax");
        put_all(&store, &doomed).await;
        put_all(&store, &sibling).await;
        assert_eq!(store.entry_count(), doomed.len() + sibling.len());

        assert_eq!(
            store.retire("az://bucket/tenant/collection-12/"),
            doomed.len()
        );
        put_all(&store, &doomed).await;
        let source = dir.path().join("source");
        std::fs::write(&source, [7u8; 64]).expect("source");
        store
            .put_file_range(doomed[0].clone(), L2Class::Invariants, &source, 0, 64)
            .await
            .expect("put file");
        for key in &doomed {
            assert_eq!(store.entry_len(key), None, "{key} came back");
        }
        let late_sibling = every_key_of("az://bucket/tenant/collection-123/data/L2.pax");
        put_all(&store, &late_sibling).await;
        assert_eq!(store.entry_count(), sibling.len() + late_sibling.len());
    }

    /// Retiring one segment leaves its neighbours, and a burst of retired
    /// segments does not make the store forget a dropped collection.
    #[tokio::test]
    async fn retired_segments_do_not_push_out_a_retired_directory() {
        let dir = tempfile::tempdir().expect("test tempdir");
        let store = PersistentByteStore::open(dir.path(), 1 << 20).expect("open");
        let first = every_key_of("/data/c1/L1.pax");
        let second = every_key_of("/data/c1/L1.pax2");
        put_all(&store, &first).await;
        put_all(&store, &second).await;
        assert_eq!(store.retire("file:///data/c1/L1.pax"), first.len());
        assert_eq!(store.entry_count(), second.len());

        store.retire("/data/dropped/");
        for i in 0..=super::RETIRED_MEMORY {
            store.retire(&format!("/data/c2/L{i}.pax"));
        }
        let late = every_key_of("/data/dropped/L1.pax");
        put_all(&store, &late).await;
        assert_eq!(store.entry_count(), second.len(), "the drop is remembered");
        store.retire("/data/dropped/");
        assert_eq!(
            store.retired().directories.len(),
            1,
            "a location retired twice is remembered once"
        );
    }

    /// Read `key` through the store, as a query does. Returns whether it hit.
    async fn read_through(store: &PersistentByteStore, key: &str) -> bool {
        if store.get(key).await.expect("read").is_some() {
            return true;
        }
        store
            .put(key, L2Class::Survivor, Arc::from([7u8; 1024].as_slice()))
            .await
            .expect("put");
        false
    }

    /// A full cache whose every entry has been read still takes in a new
    /// working set, while keys asked for once do not displace it.
    #[tokio::test]
    async fn a_full_cache_adapts_to_a_new_working_set() {
        let dir = tempfile::tempdir().expect("test tempdir");
        let room = stored_len("old-00", 1024) * 24;
        let store = PersistentByteStore::open(dir.path(), room).expect("open");
        for i in 0..24 {
            for _ in 0..2 {
                read_through(&store, &format!("old-{i:02}")).await;
            }
        }
        let mut hits = 0;
        for _ in 0..20 {
            for i in 0..6 {
                hits += u32::from(read_through(&store, &format!("new-{i:02}")).await);
            }
        }
        assert_eq!(hits, 6 * 18, "a miss, a second miss, then only hits");
        for i in 0..40 {
            read_through(&store, &format!("one-{i:02}")).await;
        }
        for i in 0..6 {
            assert!(read_through(&store, &format!("new-{i:02}")).await);
        }
    }

    /// Under pressure an owner keeps its fair share, however busy another one
    /// is, and a lone owner can use the whole store.
    #[tokio::test]
    async fn a_busy_owner_cannot_take_anothers_share() {
        fn owner(location: &str) -> &str {
            location.split('/').next().unwrap_or("")
        }
        let dir = tempfile::tempdir().expect("test tempdir");
        let room = stored_len("a/00", 1024) * 20;
        let store = PersistentByteStore::open_shared(dir.path(), room, owner).expect("open");
        let held = |who: &str| store.keys_where(|key| owner(key) == who).len();
        for i in 0..20 {
            read_through(&store, &format!("b/{i:02}")).await;
        }
        assert_eq!(held("b"), 20, "nobody else needs the room");
        for i in 0..5 {
            read_through(&store, &format!("a/{i:02}")).await;
        }
        for i in 0..20 {
            for _ in 0..3 {
                read_through(&store, &format!("b/{:02}", i + 20)).await;
            }
        }
        assert_eq!(held("a"), 5, "a is below its share");
        assert!(
            (14..=15).contains(&held("b")),
            "b keeps what a leaves, less at most the batch: {}",
            held("b")
        );
    }

    /// Put an entry of `bytes` in the index without writing its file.
    fn index_only(store: &PersistentByteStore, key: String, bytes: u64) {
        let meta = super::EntryMeta {
            path: store.inner.base.join("none"),
            value_offset: 0,
            value_len: bytes,
            file_len: bytes,
            value_crc: 0,
            chunk_crcs: Arc::from([]),
            class: L2Class::Survivor,
            protected: std::sync::atomic::AtomicBool::new(false),
            pin_group: std::sync::Mutex::new(None),
            touch: std::sync::atomic::AtomicU64::new(store.next_tick()),
        };
        store.inner.entries.insert(key, Arc::new(meta));
        let relaxed = std::sync::atomic::Ordering::Relaxed;
        store.inner.resident_bytes.fetch_add(bytes, relaxed);
    }

    /// Owners that hold the same few large entries each do not all give one up
    /// for a small write.
    #[test]
    fn eviction_frees_the_batch_and_at_most_one_entry_more() {
        const MB: u64 = 1 << 20;
        let dir = tempfile::tempdir().expect("test tempdir");
        let store = PersistentByteStore::open_shared(dir.path(), 10_000 * MB, |location| {
            location.split('/').next().unwrap_or("")
        })
        .expect("open");
        for owner in 0..50 {
            for i in 0..2 {
                index_only(&store, format!("{owner}/{i}"), 100 * MB);
            }
        }
        index_only(&store, "0/small".to_string(), 1024);
        assert_eq!(
            store.eviction_batch().len(),
            2,
            "156 MiB of 100 MiB entries"
        );
    }

    /// An entry too large to keep goes first, not after everything its owner
    /// has.
    #[test]
    fn an_entry_larger_than_a_share_does_not_flush_its_owner() {
        let dir = tempfile::tempdir().expect("test tempdir");
        let store = PersistentByteStore::open(dir.path(), 1_000_000).expect("open");
        for i in 0..100 {
            index_only(&store, format!("k{i}"), 10_000);
        }
        index_only(&store, "huge".to_string(), 1_100_000);
        let victims = store.eviction_batch();
        assert_eq!(victims[0], "huge");
        assert!(victims.len() <= 3, "{victims:?}");
    }

    /// A key counts as recently evicted from its latest eviction, once.
    #[test]
    fn the_latest_eviction_of_a_key_is_the_one_remembered() {
        let mut evicted = super::RecentlyEvicted::default();
        for key in ["a", "b", "a", "c"] {
            evicted.remember(key, 2);
        }
        assert!(!evicted.take("b"));
        assert!(evicted.take("a"), "evicted again after b");
        assert!(!evicted.take("a"), "taken back in once");
        assert!(evicted.take("c"));
    }

    /// A caller that goes away while its write evicts does not let another
    /// write in before the eviction is done.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_cancelled_write_keeps_the_store_locked_until_eviction_ends() {
        let dir = tempfile::tempdir().expect("test tempdir");
        let room = stored_len("k0", 1024) * 2;
        let store = PersistentByteStore::open(dir.path(), room).expect("open");
        for key in ["k0", "k1"] {
            read_through(&store, key).await;
        }
        let (selected, evicting) = std::sync::mpsc::channel();
        let (go_on, wait) = std::sync::mpsc::channel::<()>();
        let wait = std::sync::Mutex::new(wait);
        *store.inner.evict_hook.lock().expect("hook") = Some(Box::new(move |_, _| {
            let _ = selected.send(());
            let _ = wait.lock().expect("wait").recv();
        }));
        let writer = store.clone();
        let write = tokio::spawn(async move { read_through(&writer, "k2").await });
        tokio::task::spawn_blocking(move || evicting.recv().expect("eviction starts"))
            .await
            .expect("join");
        write.abort();
        assert!(write.await.expect_err("aborted").is_cancelled());
        assert!(store.inner.mutation.try_lock().is_err(), "still evicting");
        go_on.send(()).expect("resume");
        drop(go_on);
        let _done = store.inner.mutation.lock().await;
        assert_eq!(
            store.entry_count(),
            1,
            "one for the excess, one for the batch"
        );
    }

    /// Writing a large region takes seconds; other writes and their readers go on.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_slow_write_does_not_hold_up_the_others() {
        let dir = tempfile::tempdir().expect("test tempdir");
        let store = PersistentByteStore::open(dir.path(), 1 << 20).expect("open");
        let value: Arc<[u8]> = Arc::from(vec![1u8; 1024]);
        let (began, begins) = std::sync::mpsc::channel();
        let (go_on, wait) = std::sync::mpsc::channel::<()>();
        let (writer, slow_value) = (store.clone(), value.clone());
        let slow = tokio::spawn(async move {
            let write = move |temp: &Path, path: &Path, key: &str| {
                let meta = super::write_entry_file(temp, path, key, L2Class::Survivor, &slow_value);
                let _ = began.send(temp.to_path_buf());
                let _ = wait.recv();
                meta
            };
            writer.admit("slow".to_string(), write).await
        });
        let temp = tokio::task::spawn_blocking(move || begins.recv().expect("write begins"))
            .await
            .expect("join");
        let others = async {
            store.put("other", L2Class::Survivor, value.clone()).await?;
            store.put("slow", L2Class::Survivor, value.clone()).await
        };
        tokio::time::timeout(std::time::Duration::from_secs(20), others)
            .await
            .expect("no waiting for the slow write")
            .expect("put");
        assert!(store.entry_len("other").is_some());
        assert!(store.entry_len("slow").is_none(), "one write per key");
        assert!(temp.exists());

        go_on.send(()).expect("resume");
        slow.await.expect("join").expect("slow put");
        assert_eq!(store.get("slow").await.expect("read"), Some(value));
        assert!(!temp.exists());
    }

    #[tokio::test]
    async fn a_value_larger_than_the_whole_budget_is_not_written() {
        let dir = tempfile::tempdir().expect("test tempdir");
        let store = PersistentByteStore::open(dir.path(), 1024).expect("open");
        let absent = dir.path().join("absent");
        let put = |len| store.put_file_range("k", L2Class::Survivor, &absent, 0, len);
        put(1025).await.expect("the source is not even opened");
        put(1024).await.expect_err("the source is opened");
    }

    /// A write that fails, or whose caller goes away, leaves no file behind and
    /// does not keep its key from being written again.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_unfinished_write_leaves_nothing_behind() {
        let dir = tempfile::tempdir().expect("test tempdir");
        let store = PersistentByteStore::open(dir.path(), 1 << 20).expect("open");
        let value: Arc<[u8]> = Arc::from(vec![1u8; 1024]);
        let failing = |temp: &Path, _: &Path, _: &str| {
            std::fs::write(temp, b"part")?;
            Err(std::io::Error::other("disk full"))
        };
        store
            .admit("k".to_string(), failing)
            .await
            .expect_err("the write failed");

        let (began, begins) = std::sync::mpsc::channel();
        let (go_on, wait) = std::sync::mpsc::channel::<()>();
        let (writer, slow_value) = (store.clone(), value.clone());
        let slow = tokio::spawn(async move {
            let write = move |temp: &Path, path: &Path, key: &str| {
                let _ = began.send(());
                let _ = wait.recv();
                super::write_entry_file(temp, path, key, L2Class::Survivor, &slow_value)
            };
            writer.admit("k".to_string(), write).await
        });
        tokio::task::spawn_blocking(move || begins.recv().expect("write begins"))
            .await
            .expect("join");
        slow.abort();
        assert!(slow.await.expect_err("aborted").is_cancelled());
        go_on.send(()).expect("resume");
        while !store.staging().is_empty() {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        let files = |dir: &Path| {
            let shards = std::fs::read_dir(dir).expect("shards").flatten();
            shards
                .filter(|shard| shard.path().is_dir())
                .map(|shard| std::fs::read_dir(shard.path()).expect("shard").count())
                .sum::<usize>()
        };
        assert_eq!(files(&store.inner.base), 0);
        store
            .put("k", L2Class::Survivor, value.clone())
            .await
            .expect("written again");
        assert_eq!(store.get("k").await.expect("read"), Some(value));
    }

    #[test]
    fn a_share_grows_by_what_smaller_owners_leave() {
        assert_eq!(super::fair_share(vec![10, 100, 100], 110), 50);
        assert_eq!(super::fair_share(vec![100, 100], 100), 50);
        assert_eq!(super::fair_share(vec![100], 60), 60);
        assert_eq!(super::fair_share(vec![10, 20], 30), u64::MAX);
    }

    /// One scan of the index makes room for a batch of writes.
    #[tokio::test]
    async fn eviction_does_not_scan_the_index_for_every_write() {
        let dir = tempfile::tempdir().expect("test tempdir");
        let room = stored_len("k-000", 1024) * 256;
        let store = PersistentByteStore::open(dir.path(), room).expect("open");
        let seed = |i: usize| format!("k-{i:03}");
        read_through(&store, &seed(0)).await;
        let template = store.inner.entries.get(&seed(0)).expect("seed").clone();
        for i in 1..256 {
            store.inner.entries.insert(seed(i), template.clone());
            store
                .inner
                .resident_bytes
                .fetch_add(template.file_len, std::sync::atomic::Ordering::Relaxed);
        }
        for i in 300..312 {
            read_through(&store, &seed(i)).await;
        }
        let scans = store
            .inner
            .evict_scans
            .load(std::sync::atomic::Ordering::Relaxed);
        assert!((1..=3).contains(&scans), "{scans} scans for 12 writes");
    }

    /// TD-IOBUDGET-3: a never-read entry sits at tick 1; classification
    /// (`touch_entry_len`) and reads tick strictly above it, even on a fresh
    /// store whose clock has not advanced.
    #[tokio::test]
    async fn classification_ticks_above_every_never_read_entry() {
        let dir = tempfile::tempdir().expect("test tempdir");
        let store = PersistentByteStore::open(dir.path(), 1 << 20).expect("open");
        let value: Arc<[u8]> = Arc::from(vec![1u8; 64].as_slice());
        for key in ["a", "b"] {
            store
                .put(key, L2Class::Survivor, value.clone())
                .await
                .expect("put");
        }
        assert_eq!(store.touch_of("a"), Some(1), "a new entry is never-read");
        assert_eq!(store.touch_entry_len("a"), Some(64));
        let classified = store.touch_of("a").expect("indexed");
        assert!(
            classified > store.touch_of("b").expect("indexed"),
            "classified entry {classified} must outrank the never-read tick"
        );
    }

    /// TD-IOBUDGET-3: `touch_entry_len` refreshes recency without a read, so
    /// a classified-resident entry outlives an older untouched one when the
    /// next write-through forces an eviction.
    #[tokio::test]
    async fn touch_entry_len_protects_a_classified_entry_from_lru_eviction() {
        let dir = tempfile::tempdir().expect("test tempdir");
        let value: Arc<[u8]> = Arc::from(vec![1u8; 4096].as_slice());
        let one = PersistentByteStore::stored_size("a", 4096);
        // Room for two entries, not three.
        let store = PersistentByteStore::open(dir.path(), one * 2 + one / 2).expect("open");
        for key in ["a", "b"] {
            store
                .put(key, L2Class::Survivor, value.clone())
                .await
                .expect("put");
        }
        assert_eq!(
            store.touch_entry_len("a"),
            Some(4096),
            "touch reports the length"
        );
        assert_eq!(store.touch_entry_len("missing"), None);
        store
            .put("c", L2Class::Survivor, value.clone())
            .await
            .expect("put c");
        assert!(
            store.entry_len("a").is_some(),
            "the touched entry must survive"
        );
        // `c` and the untouched `b` both sit at the never-read tick, so which
        // of them goes is unspecified; the classified entry must not.
        assert_eq!(
            usize::from(store.entry_len("b").is_some())
                + usize::from(store.entry_len("c").is_some()),
            1,
            "exactly one never-read entry is evicted"
        );
    }

    #[tokio::test]
    async fn value_survives_store_reopen() {
        let dir = tempfile::tempdir().expect("test tempdir");
        let store = PersistentByteStore::open(dir.path(), 1 << 20).expect("open");
        store
            .put(
                "tenant-a/segment-a",
                L2Class::Survivor,
                Arc::from(&b"persistent"[..]),
            )
            .await
            .expect("put");
        drop(store);

        let reopened = PersistentByteStore::open(dir.path(), 1 << 20).expect("reopen");
        assert!(reopened.resident_bytes_for(L2Class::Survivor) > 0);
        assert_eq!(
            reopened
                .get("tenant-a/segment-a")
                .await
                .expect("get")
                .as_deref(),
            Some(&b"persistent"[..])
        );
    }

    #[tokio::test]
    async fn verified_range_crosses_checksum_chunks_without_full_value_read() {
        let dir = tempfile::tempdir().expect("test tempdir");
        let budget = CHECKSUM_CHUNK_BYTES * 2;
        let store = PersistentByteStore::open(dir.path(), budget).expect("open");
        let mut value = vec![0u8; CHECKSUM_CHUNK_BYTES as usize + 8];
        let boundary = CHECKSUM_CHUNK_BYTES as usize;
        value[boundary - 2..boundary + 2].copy_from_slice(&[1, 2, 3, 4]);
        store
            .put("segment/sq8", L2Class::Survivor, Arc::from(value))
            .await
            .expect("put");

        assert_eq!(
            store
                .get_range("segment/sq8", CHECKSUM_CHUNK_BYTES - 2, 4)
                .await
                .expect("range")
                .as_deref(),
            Some(&[1, 2, 3, 4][..])
        );
    }

    #[tokio::test]
    async fn local_file_range_is_streamed_into_reopenable_entry() {
        let dir = tempfile::tempdir().expect("test tempdir");
        let source_path = dir.path().join("segment.pax");
        let value_len = CHECKSUM_CHUNK_BYTES * 2 + 17;
        let mut source = vec![0xA5; 31 + value_len as usize + 29];
        for (index, byte) in source[31..31 + value_len as usize].iter_mut().enumerate() {
            *byte = (index % 251) as u8;
        }
        std::fs::write(&source_path, &source).expect("write source");

        let cache_path = dir.path().join("cache");
        let store = PersistentByteStore::open(&cache_path, 1 << 20).expect("open");
        store
            .put_file_range(
                "segment/region-b",
                L2Class::Survivor,
                &source_path,
                31,
                value_len,
            )
            .await
            .expect("stream file range");
        drop(store);

        let reopened = PersistentByteStore::open(&cache_path, 1 << 20).expect("reopen");
        let offset = CHECKSUM_CHUNK_BYTES - 9;
        let len = CHECKSUM_CHUNK_BYTES + 13;
        let actual = reopened
            .get_range("segment/region-b", offset, len)
            .await
            .expect("range read")
            .expect("cached range");
        let expected_start = 31 + offset as usize;
        assert_eq!(
            actual.as_ref(),
            &source[expected_start..expected_start + len as usize]
        );
    }

    #[tokio::test]
    async fn out_of_bounds_local_file_range_does_not_publish_entry() {
        let dir = tempfile::tempdir().expect("test tempdir");
        let source_path = dir.path().join("short.pax");
        std::fs::write(&source_path, b"short").expect("write source");
        let store = PersistentByteStore::open(dir.path().join("cache"), 1 << 20).expect("open");

        let error = store
            .put_file_range("segment/region-a", L2Class::Invariants, &source_path, 3, 8)
            .await
            .expect_err("range must fail");
        assert_eq!(error.kind(), std::io::ErrorKind::UnexpectedEof);
        assert_eq!(store.entry_count(), 0);
    }

    #[tokio::test]
    async fn corrupt_requested_chunk_is_a_range_miss() {
        let dir = tempfile::tempdir().expect("test tempdir");
        let store = PersistentByteStore::open(dir.path(), 1 << 20).expect("open");
        store
            .put(
                "segment/sq8",
                L2Class::Survivor,
                Arc::from(&b"0123456789"[..]),
            )
            .await
            .expect("put");
        let value_offset = store
            .inner
            .entries
            .get("segment/sq8")
            .map(|entry| entry.value_offset)
            .expect("indexed entry");
        let path = store.entry_path_for_test("segment/sq8");
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .expect("open entry");
        file.seek(SeekFrom::Start(value_offset))
            .expect("seek value");
        file.write_all(b"x").expect("corrupt value");
        file.sync_all().expect("sync corruption");

        assert!(
            store
                .get_range("segment/sq8", 0, 4)
                .await
                .expect("range")
                .is_none()
        );
        assert_eq!(store.entry_count(), 0);
    }

    #[tokio::test]
    async fn corruption_is_a_cache_miss_not_bad_data() {
        let dir = tempfile::tempdir().expect("test tempdir");
        let store = PersistentByteStore::open(dir.path(), 1 << 20).expect("open");
        store
            .put("segment/a", L2Class::Invariants, Arc::from(&b"valid"[..]))
            .await
            .expect("put");
        let path = store.entry_path_for_test("segment/a");
        std::fs::write(path, b"corrupt").expect("corrupt test entry");

        assert!(store.get("segment/a").await.expect("get").is_none());
    }

    #[tokio::test]
    async fn pressure_evicts_survivors_before_invariants() {
        let dir = tempfile::tempdir().expect("test tempdir");
        let store = PersistentByteStore::open(dir.path(), 220).expect("open");
        store
            .put("inv", L2Class::Invariants, Arc::from(vec![1u8; 80]))
            .await
            .expect("put invariant");
        store
            .put("survivor-old", L2Class::Survivor, Arc::from(vec![2u8; 80]))
            .await
            .expect("put survivor");
        store
            .put("survivor-new", L2Class::Survivor, Arc::from(vec![3u8; 80]))
            .await
            .expect("put survivor");

        assert!(store.get("inv").await.expect("get inv").is_some());
        assert!(store.get("survivor-old").await.expect("get old").is_none());
    }

    #[tokio::test]
    async fn remove_where_purges_persistent_only_entries() {
        let dir = tempfile::tempdir().expect("test tempdir");
        let store = PersistentByteStore::open(dir.path(), 1 << 20).expect("open");
        store
            .put(
                "segment-a/control",
                L2Class::Invariants,
                Arc::from(&b"a"[..]),
            )
            .await
            .expect("put a");
        store
            .put(
                "segment-b/control",
                L2Class::Invariants,
                Arc::from(&b"b"[..]),
            )
            .await
            .expect("put b");

        assert_eq!(
            store
                .remove_where(|key| key.starts_with("segment-a/"))
                .await,
            1
        );
        assert!(
            store
                .get("segment-a/control")
                .await
                .expect("get a")
                .is_none()
        );
        assert!(
            store
                .get("segment-b/control")
                .await
                .expect("get b")
                .is_some()
        );
    }

    // ---- TD-TIER-1 SC3: protection (orthogonal to L2Class) ----

    /// A 1 MiB store with a 1 MiB armed protection budget (the common
    /// protection-test fixture). Keep the TempDir alive for the test.
    fn armed_store() -> (tempfile::TempDir, PersistentByteStore) {
        let dir = tempfile::tempdir().expect("test tempdir");
        let store = PersistentByteStore::open(dir.path(), 1 << 20).expect("open");
        store.set_reserved_budget(1 << 20);
        (dir, store)
    }

    fn payload(len: usize) -> Arc<[u8]> {
        Arc::from(vec![7u8; len].into_boxed_slice())
    }

    // SC-TE4: an armed pin survives ordinary eviction pressure; unprotected
    // neighbors are the ones evicted.
    #[tokio::test]
    async fn protected_entry_survives_pressure() {
        let dir = tempfile::tempdir().expect("test tempdir");
        let store = PersistentByteStore::open(dir.path(), 8 * 1024).expect("open");
        store.set_reserved_budget(8 * 1024);

        store
            .put("pinned", L2Class::Survivor, payload(4 * 1024))
            .await
            .expect("put pinned");
        assert!(store.protect("pinned").await.expect("protect pinned"));
        assert!(store.is_protected("pinned"));

        // Churn past the store budget: each put triggers eviction; the pinned
        // entry must never be the victim while unpinned peers are evictable.
        for i in 0..8 {
            store
                .put(&format!("churn-{i}"), L2Class::Survivor, payload(4 * 1024))
                .await
                .expect("put churn");
        }
        assert!(
            store.get("pinned").await.expect("get pinned").is_some(),
            "the pin survives the pressure"
        );
        assert!(store.protected_bytes() > 0);
    }

    // SC-TE4 admission half: an oversize pin is rejected at admission
    // (fail-closed), never silently granted and dropped later.
    #[tokio::test]
    async fn protect_beyond_reservation_fails_closed() {
        let dir = tempfile::tempdir().expect("test tempdir");
        let store = PersistentByteStore::open(dir.path(), 1 << 20).expect("open");
        store
            .put("entry", L2Class::Survivor, payload(4 * 1024))
            .await
            .expect("put");

        store.set_reserved_budget(1024);
        let error = store
            .protect("entry")
            .await
            .expect_err("oversize pin refused");
        assert!(error.to_string().contains("reserved budget"), "{error}");
        assert!(!store.is_protected("entry"));
        assert_eq!(store.protected_bytes(), 0);

        // Unpinning accounting: arm full budget, pin, unpin, pin again.
        store.set_reserved_budget(1 << 20);
        assert!(store.protect("entry").await.expect("protect"));
        assert!(store.unprotect("entry").await);
        assert_eq!(store.protected_bytes(), 0);
        assert!(store.protect("entry").await.expect("re-protect"));
    }

    // SC-TE4: with every survivor pinned, ordinary pressure has no pin to
    // delete — an over-budget newcomer evicts ITSELF and the loop terminates
    // (no spin, no pin deletion). Over-budget is reported state, not something
    // the cache silently resolves at the pins' expense.
    #[tokio::test]
    async fn all_protected_over_budget_terminates() {
        let dir = tempfile::tempdir().expect("test tempdir");
        let store = PersistentByteStore::open(dir.path(), 16 * 1024).expect("open");
        store.set_reserved_budget(64 * 1024);
        for i in 0..4 {
            store
                .put(&format!("pin-{i}"), L2Class::Survivor, payload(2 * 1024))
                .await
                .expect("put");
            assert!(store.protect(&format!("pin-{i}")).await.expect("protect"));
        }

        // A newcomer that fits the store but not beside the pins: only it is
        // evictable, so it evicts itself and eviction terminates rather than
        // touching any pin.
        store
            .put("newcomer", L2Class::Survivor, payload(12 * 1024))
            .await
            .expect("put completes (self-evicting)");

        for i in 0..4 {
            assert!(store.is_protected(&format!("pin-{i}")));
            assert!(
                store.get(&format!("pin-{i}")).await.expect("get").is_some(),
                "no pin deleted to 'fix' the over-budget state"
            );
        }
        assert!(
            store.get("newcomer").await.expect("get").is_none(),
            "the unpinned newcomer self-evicted"
        );
        assert!(store.resident_bytes() <= 16 * 1024);
    }

    // SC-TE6: explicit invalidation removes a protected entry — pins protect
    // immutable bytes, never visibility — and the accounting follows.
    #[tokio::test]
    async fn explicit_remove_still_removes_protected() {
        let (_dir, store) = armed_store();
        store
            .put("entry", L2Class::Survivor, payload(4 * 1024))
            .await
            .expect("put");
        assert!(store.protect("entry").await.expect("protect"));
        let pinned_bytes = store.protected_bytes();
        assert!(pinned_bytes > 0);

        assert!(store.remove("entry"));
        assert_eq!(store.protected_bytes(), 0, "pin accounting released");
        assert!(store.get("entry").await.expect("get").is_none());
    }

    // The protection seam is inert until armed: default budget 0 refuses
    // every pin.
    #[tokio::test]
    async fn zero_budget_keeps_protection_inert() {
        let dir = tempfile::tempdir().expect("test tempdir");
        let store = PersistentByteStore::open(dir.path(), 1 << 20).expect("open");
        store
            .put("entry", L2Class::Survivor, payload(64))
            .await
            .expect("put");
        assert_eq!(store.reserved_budget(), 0);
        let error = store
            .protect("entry")
            .await
            .expect_err("unarmed budget must refuse");
        assert!(error.to_string().contains("reserved budget"), "{error}");
        // A missing key is a no-op, not an error.
        assert!(!store.protect("absent").await.expect("absent key"));
    }

    // Review B5 regression: concurrent same-key protects must charge the
    // entry's bytes exactly ONCE — the pre-fix check-then-act race charged
    // twice (and the phantom was unclearable by any API).
    #[tokio::test]
    async fn concurrent_same_key_protects_charge_once() {
        let (_dir, store) = armed_store();
        store
            .put("entry", L2Class::Survivor, payload(4 * 1024))
            .await
            .expect("put");
        let entry_bytes = store.protected_bytes();
        let _ = entry_bytes;

        let mut handles = Vec::new();
        for _ in 0..16 {
            let store = store.clone();
            handles.push(tokio::spawn(async move { store.protect("entry").await }));
        }
        for handle in handles {
            assert!(handle.await.expect("join").expect("protect"));
        }
        let after = store.protected_bytes();
        let file_len = store.resident_bytes(); // single entry store
        assert_eq!(
            after, file_len,
            "16 concurrent protects charge exactly the entry's bytes once"
        );
        assert!(store.unprotect("entry").await);
        assert_eq!(
            store.protected_bytes(),
            0,
            "a single unprotect clears the full charge — no phantom"
        );
    }

    // Verification round 3 (B5 residual): the protects-only stress above
    // cannot fail on a membership-only refund; the actual arbitration is
    // protect vs the LOCK-FREE remove. Churn protects against concurrent
    // removes and assert the invariant that arbitration defends:
    // protected_bytes never exceeds the armed budget — a double-decrement
    // wraps to ~2^64 and blows straight past it.
    #[tokio::test]
    async fn protect_vs_remove_stress_never_breaks_accounting() {
        let dir = tempfile::tempdir().expect("test tempdir");
        let store = PersistentByteStore::open(dir.path(), 1 << 20).expect("open");
        let budget = 64 * 1024u64;
        store.set_reserved_budget(budget);
        let payload = payload(4 * 1024);

        for round in 0..64 {
            store
                .put(&format!("k{round}"), L2Class::Survivor, payload.clone())
                .await
                .expect("put");
            let key = format!("k{round}");
            let mut handles = Vec::new();
            for i in 0..8 {
                let store = store.clone();
                let key = key.clone();
                handles.push(tokio::spawn(async move {
                    if i % 2 == 0 {
                        let _ = store.protect(&key).await;
                    } else {
                        let _ = store.unprotect(&key).await;
                    }
                }));
            }
            // The lock-free invalidator races the pins.
            let remover = store.clone();
            let remove_key = key.clone();
            let ((), _) = tokio::join!(
                async {
                    for handle in handles {
                        let _ = handle.await;
                    }
                },
                async move {
                    let _ = remover.remove(&remove_key);
                }
            );
            assert!(
                store.protected_bytes() <= budget,
                "round {round}: protected_bytes {} exceeds the armed budget {} \
                 (arithmetic wrapped or double-decremented)",
                store.protected_bytes(),
                budget
            );
        }
    }

    // ---- TD-TIER-1 SC4-2: per-grant protection groups ----

    const C1: &str = "s3://bucket/tenants/acme/12/data/";
    const C2: &str = "s3://bucket/tenants/beta/34/data/";

    fn key_in(prefix: &str, file: &str) -> String {
        object_key(&format!("{prefix}{file}"))
    }

    fn group(id: &str, prefix: &str, budget: u64) -> ProtectionGroup {
        ProtectionGroup {
            id: id.to_string(),
            prefixes: vec![prefix.to_string()],
            budget_bytes: budget,
        }
    }

    /// Whole-object keys under a group's prefix are pinned on admission; a
    /// sibling collection whose decimal id shares the prefix digits (`123` vs
    /// `12`) is NOT; a region/survivor key of the SAME segment is not either
    /// (SC4-4: grants protect whole objects; region keys are redundant).
    #[tokio::test]
    async fn policy_pins_on_admission_with_exact_prefix_boundaries() {
        let (_dir, store) = armed_store();
        store.set_protection_groups(vec![group("g1", C1, 1 << 20)]);

        store
            .put(key_in(C1, "L0_a.pax"), L2Class::Invariants, payload(1024))
            .await
            .expect("put c1");
        let sibling = object_key("s3://bucket/tenants/acme/123/data/L0_a.pax");
        let sibling = sibling.as_str();
        store
            .put(sibling, L2Class::Invariants, payload(1024))
            .await
            .expect("put sibling");
        let survivor = format!("survivor/s/2:{C1}L0_a.pax:0:64");
        store
            .put(survivor.clone(), L2Class::Survivor, payload(64))
            .await
            .expect("put survivor");

        assert!(
            store.is_protected(&key_in(C1, "L0_a.pax")),
            "pinned on admit"
        );
        assert!(
            !store.is_protected(&survivor),
            "a region/survivor key is ordinary cache under a grant"
        );
        assert!(
            !store.is_protected(sibling),
            "id 123 must not match prefix 12/"
        );
        assert!(store.covered_bytes("g1") > 0);
    }

    /// Review B2: each grant pins only against its OWN budget — a hot
    /// collection cannot consume another grant's share, and releasing one
    /// grant leaves the store within the remaining budget.
    #[tokio::test]
    async fn grants_pin_within_their_own_budget() {
        let (_dir, store) = armed_store();
        // Measure one entry's on-disk size (it includes the key, so the probe
        // key has the same length as the keys below), then budget each grant
        // for exactly one entry.
        store
            .put(key_in(C1, "p"), L2Class::Invariants, payload(2048))
            .await
            .expect("probe");
        let one = store.resident_bytes();
        assert!(store.remove(&key_in(C1, "p")));
        store.set_reserved_budget(2 * one);
        store.set_protection_groups(vec![group("a", C1, one), group("b", C2, one)]);

        // A's hot data arrives first: only ONE of A's entries may pin.
        for file in ["x", "y"] {
            store
                .put(key_in(C1, file), L2Class::Invariants, payload(2048))
                .await
                .expect("put a");
        }
        store
            .put(key_in(C2, "z"), L2Class::Invariants, payload(2048))
            .await
            .expect("put b");
        assert_eq!(store.covered_bytes("a"), one, "A capped at its own budget");
        assert_eq!(store.covered_bytes("b"), one, "B keeps its share");

        // Release B, shrink the budget to A's share: the store stays within it.
        store.set_protection_groups(vec![group("a", C1, one)]);
        store.set_reserved_budget(one);
        assert!(store.protected_bytes() <= store.reserved_budget());
        assert!(!store.is_protected(&key_in(C2, "z")), "B's pin released");
    }

    /// Changing the groups pins already-resident matches, releases the pins
    /// of a removed group, and leaves MANUAL pins alone even when their key
    /// matches the removed prefix (review NIT).
    #[tokio::test]
    async fn sweep_pins_resident_and_releases_only_policy_pins() {
        let (_dir, store) = armed_store();
        store
            .put(key_in(C1, "L1_b.pax"), L2Class::Invariants, payload(512))
            .await
            .expect("put");
        store
            .put(key_in(C1, "manual"), L2Class::Survivor, payload(256))
            .await
            .expect("put manual");
        assert!(
            store
                .protect(&key_in(C1, "manual"))
                .await
                .expect("manual pin")
        );

        let sweep = store.set_protection_groups(vec![group("g1", C1, 1 << 20)]);
        assert_eq!(sweep.protected, 1, "resident match pinned retroactively");
        assert!(store.is_protected(&key_in(C1, "L1_b.pax")));

        let sweep = store.set_protection_groups(Vec::new());
        assert_eq!(sweep.unprotected, 1);
        assert!(
            !store.is_protected(&key_in(C1, "L1_b.pax")),
            "policy pin released"
        );
        assert!(
            store.is_protected(&key_in(C1, "manual")),
            "a manual pin survives removal of a prefix it matches"
        );
    }

    /// Coverage degrades instead of forcing: matching entries beyond the
    /// group budget stay unpinned and are counted.
    #[tokio::test]
    async fn sweep_skips_pins_beyond_the_group_budget() {
        let (_dir, store) = armed_store();
        for file in ["a", "b", "c"] {
            store
                .put(key_in(C1, file), L2Class::Invariants, payload(4 * 1024))
                .await
                .expect("put");
        }
        let one = store.resident_bytes() / 3;
        let sweep = store.set_protection_groups(vec![group("g1", C1, one)]);
        assert_eq!(sweep.protected, 1, "the group budget covers one entry");
        assert_eq!(sweep.skipped_over_budget, 2);
        assert_eq!(store.covered_bytes("g1"), one);
    }

    /// A group budget that shrinks below its pinned bytes is clamped.
    #[tokio::test]
    async fn shrinking_a_group_budget_clamps_its_pins() {
        let (_dir, store) = armed_store();
        for file in ["a", "b"] {
            store
                .put(key_in(C1, file), L2Class::Invariants, payload(2048))
                .await
                .expect("put");
        }
        let one = store.resident_bytes() / 2;
        store.set_protection_groups(vec![group("g1", C1, 2 * one)]);
        assert_eq!(store.covered_bytes("g1"), 2 * one);
        store.set_protection_groups(vec![group("g1", C1, one)]);
        assert!(
            store.covered_bytes("g1") <= one,
            "clamped to the new budget"
        );
    }

    /// SC4 PR-D (reconcile scaling): the reconcile is INCREMENTAL — with N
    /// resident entries under groups the call does not touch, the sweep's
    /// per-entry work is proportional to the CHANGED group's matches, not to
    /// N. Asserted as a COUNT across two store sizes (a ratio, not a
    /// wall-clock benchmark — mandate #6): growing the untouched population
    /// tenfold must not grow the examined count, which stays at the changed
    /// group's own match count.
    #[tokio::test]
    async fn reconcile_examines_only_the_changed_groups_entries() {
        const CHANGED_MATCHES: usize = 6;
        async fn examined_touching_one_group(untouched: usize) -> u64 {
            let dir = tempfile::tempdir().expect("tempdir");
            let store = PersistentByteStore::open(dir.path(), 8 << 20).expect("open");
            store.set_reserved_budget(8 << 20);
            for i in 0..untouched {
                store
                    .put(
                        key_in(C2, &format!("L0_stable_{i}.pax")),
                        L2Class::Invariants,
                        payload(64),
                    )
                    .await
                    .expect("put stable");
            }
            for i in 0..CHANGED_MATCHES {
                store
                    .put(
                        key_in(C1, &format!("L0_moving_{i}.pax")),
                        L2Class::Invariants,
                        payload(64),
                    )
                    .await
                    .expect("put moving");
            }
            // First arm: every group is new, so a full pass is expected (and
            // pins everything retroactively, as before).
            store.set_protection_groups(vec![
                group("stable", C2, 1 << 20),
                group("moving", C1, 1 << 20),
            ]);
            assert!(store.covered_bytes("stable") > 0, "stable group armed");
            // The measured call: only "moving" changes (its budget); "stable"
            // is byte-identical.
            let before = store.sweep_examined_for_test();
            store.set_protection_groups(vec![
                group("stable", C2, 1 << 20),
                group("moving", C1, (1 << 20) + 1024),
            ]);
            store.sweep_examined_for_test() - before
        }

        let small = examined_touching_one_group(50).await;
        let big = examined_touching_one_group(500).await;
        assert_eq!(
            small, big,
            "examined entries must not grow with the untouched population"
        );
        assert!(
            small <= CHANGED_MATCHES as u64,
            "proportional to the changed group's matches ({CHANGED_MATCHES}), got {small}"
        );
    }

    /// SC4-3 self-heal: a pin skipped for budget is retried on the next cache
    /// hit once room frees (here: the pinned entry is invalidated), with no
    /// group change and no re-put.
    #[tokio::test]
    async fn skipped_pin_heals_on_hit_once_room_frees() {
        let (_dir, store) = armed_store();
        for file in ["a", "b"] {
            store
                .put(key_in(C1, file), L2Class::Invariants, payload(2048))
                .await
                .expect("put");
        }
        let one = store.resident_bytes() / 2;
        let sweep = store.set_protection_groups(vec![group("g1", C1, one)]);
        assert_eq!((sweep.protected, sweep.skipped_over_budget), (1, 1));
        let (pinned, skipped) = if store.is_protected(&key_in(C1, "a")) {
            (key_in(C1, "a"), key_in(C1, "b"))
        } else {
            (key_in(C1, "b"), key_in(C1, "a"))
        };
        store
            .put(key_in(C2, "other"), L2Class::Invariants, payload(64))
            .await
            .expect("put unrelated");
        assert!(store.remove(&pinned), "room frees");
        assert!(!store.is_protected(&skipped), "not healed until touched");
        // Review S1: a hit on a key outside every group must not consume
        // the heal that the freed room enables for g1.
        store
            .get(&key_in(C2, "other"))
            .await
            .expect("get unrelated")
            .expect("hit unrelated");
        store.get(&skipped).await.expect("get").expect("hit");
        assert!(
            store.is_protected(&skipped),
            "a hit retries the skipped pin"
        );
        assert_eq!(store.covered_bytes("g1"), one);
    }

    /// SC4-3 status input: resident bytes under a group count pinned and
    /// unpinned matches, never a sibling collection's.
    #[tokio::test]
    async fn group_resident_bytes_counts_only_its_prefixes() {
        let (_dir, store) = armed_store();
        for file in ["a", "b"] {
            store
                .put(key_in(C1, file), L2Class::Invariants, payload(1024))
                .await
                .expect("put");
        }
        store
            .put(key_in(C2, "a"), L2Class::Invariants, payload(1024))
            .await
            .expect("put other");
        let each = store.resident_bytes() / 3;
        store.set_protection_groups(vec![group("g1", C1, each)]);
        assert_eq!(store.group_resident_bytes("g1"), 2 * each);
        // A region key of a covered segment is not counted (it duplicates
        // bytes the whole object holds; only whole objects can be covered).
        store
            .put(
                format!("invariants/control/{C1}a"),
                L2Class::Invariants,
                payload(64),
            )
            .await
            .expect("put region");
        assert_eq!(store.group_resident_bytes("g1"), 2 * each);
        assert_eq!(store.covered_bytes("g1"), each, "covered <= resident");
        assert_eq!(store.group_resident_bytes("absent"), 0);
    }

    /// SC4-3: an entry pinned AFTER eviction selected it (a registration
    /// sweep racing the pressure loop) is not deleted. The hook pins the
    /// selected victim between selection and the re-check — the exact window
    /// the re-check closes; without it, pressure deletes the pin.
    #[tokio::test]
    async fn eviction_rechecks_a_victim_pinned_after_selection() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = PersistentByteStore::open(dir.path(), 16 * 1024).expect("small store");
        store.set_reserved_budget(1 << 30);
        // The victim is the only Survivor-class entry: eviction orders by
        // (class, touch), so it is selected first regardless of touch ties
        // (new entries start at touch 1; a tie would break by hash order).
        let victim = key_in(C1, "lru");
        store
            .put(victim.clone(), L2Class::Survivor, payload(6 * 1024))
            .await
            .expect("put lru");
        *store
            .inner
            .evict_hook
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) =
            Some(Box::new(|store: &PersistentByteStore, selected: &str| {
                if selected.contains("/12/data/") && !store.is_protected(selected) {
                    store.set_protection_groups(vec![group("g1", C1, 1 << 30)]);
                }
            }));
        for i in 0..4 {
            store
                .put(
                    key_in(C2, &format!("f{i}")),
                    L2Class::Invariants,
                    payload(6 * 1024),
                )
                .await
                .expect("pressure put");
        }
        assert!(store.is_protected(&victim), "pinned by the racing sweep");
        assert!(
            store.get(&victim).await.expect("get").is_some(),
            "a victim pinned after selection must survive the pressure"
        );
    }

    /// SC4-4: the residency probe reports a value's length without reading
    /// it, and a group covers exactly the object keys under its prefixes.
    #[tokio::test]
    async fn entry_len_and_policy_covers_follow_the_groups() {
        let (_dir, store) = armed_store();
        let key = object_key(&format!("{C1}L0_a.pax"));
        assert_eq!(store.entry_len(&key), None);
        assert!(!store.policy_covers(&key), "no group: inert");
        store
            .put(key.clone(), L2Class::Invariants, payload(300))
            .await
            .expect("put");
        assert_eq!(store.entry_len(&key), Some(300));
        store.set_protection_groups(vec![group("g1", C1, 1 << 20)]);
        assert!(store.policy_covers(&key));
        assert!(!store.policy_covers(&object_key(&format!("{C2}L0_a.pax"))));
        assert!(
            store.is_protected(&key),
            "the object key is pinned by the prefix"
        );
    }

    /// SC4-4: staging files a crash left behind are removed when the store
    /// reopens (they are never indexed, so nothing else would reclaim them).
    #[test]
    fn reopen_clears_crash_left_staging() {
        let dir = tempfile::tempdir().expect("dir");
        let store = PersistentByteStore::open(dir.path(), 1 << 20).expect("open");
        let staged = store.staging_dir().expect("staging").join("orphan.tmp");
        std::fs::write(&staged, vec![0u8; 4096]).expect("write orphan");
        drop(store);
        let _reopened = PersistentByteStore::open(dir.path(), 1 << 20).expect("reopen");
        assert!(!staged.exists(), "the orphaned staging file is reclaimed");
    }

    /// SC4-4 verification: headroom is judged on the STORED size (what a pin
    /// is charged), so an object whose value just fits but whose entry does
    /// not is refused before any fetch.
    #[tokio::test]
    async fn headroom_charges_the_stored_size() {
        let (_dir, store) = armed_store();
        let key = key_in(C1, "edge.pax");
        let value_len = 64 * 1024;
        let stored = stored_len(&key, value_len);
        assert!(stored > value_len);
        store.set_protection_groups(vec![group("g1", C1, value_len)]);
        assert!(
            !store.policy_headroom(&key, value_len),
            "value fits, entry does not"
        );
        store.set_protection_groups(vec![group("g1", C1, stored)]);
        assert!(store.policy_headroom(&key, value_len));
        assert!(
            !store.policy_headroom(&format!("invariants/control/{C1}edge.pax"), 1),
            "region keys are not covered"
        );
    }

    /// SC4-4 review B2: the publish URL and the LIST URL of one object map to
    /// one whole-object key.
    #[test]
    fn object_key_is_canonical_across_spellings() {
        assert_eq!(
            object_key("adls://cont/tenants/t/12/data/L0.pax"),
            object_key("az://cont/tenants/t/12/data/L0.pax")
        );
        assert_ne!(
            object_key("s3://b/x//12/data/L0.pax"),
            object_key("s3://b/x/12/data/L0.pax")
        );
        assert_ne!(
            object_key("s3://b/12/data/L0.pax"),
            object_key("s3://b/123/data/L0.pax")
        );
    }

    /// Aliases normalize; distinct object-key bytes remain distinct.
    #[test]
    fn canonical_location_preserves_object_key_bytes() {
        assert_eq!(
            canonical_location("adls://c/t/12/data/"),
            "az://c/t/12/data/"
        );
        assert_eq!(canonical_location("abfs://c/x"), "az://c/x");
        assert_eq!(
            canonical_location("s3://b/x//tenants/t/"),
            "s3://b/x//tenants/t/"
        );
        assert_eq!(
            canonical_location("invariants/region-a/s3://b/k"),
            "invariants/region-a/s3://b/k",
            "the scheme's own // is preserved"
        );
    }

    #[tokio::test]
    async fn exact_cloud_keys_and_protection_survive_reopen() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = PersistentByteStore::open(dir.path(), 1 << 20).expect("open");
        let a = object_key("s3://bucket/x//data/a.pax");
        let b = object_key("s3://bucket/x/data/a.pax");
        store
            .put(a.clone(), L2Class::Invariants, Arc::from(&b"double"[..]))
            .await
            .expect("put");
        store
            .put(b.clone(), L2Class::Invariants, Arc::from(&b"single"[..]))
            .await
            .expect("put");
        store
            .put(
                "pax-object/s3://bucket/legacy.pax",
                L2Class::Invariants,
                payload(8),
            )
            .await
            .expect("legacy");
        drop(store);
        let store = PersistentByteStore::open(dir.path(), 1 << 20).expect("reopen");
        assert_eq!(
            store.get(&a).await.expect("get").as_deref(),
            Some(&b"double"[..])
        );
        assert_eq!(
            store.get(&b).await.expect("get").as_deref(),
            Some(&b"single"[..])
        );
        assert!(
            store
                .get(&object_key("s3://bucket/legacy.pax"))
                .await
                .expect("get")
                .is_none()
        );
        store.set_reserved_budget(1 << 20);
        store.set_protection_groups(vec![group("g", "s3://bucket/x//data", 1 << 20)]);
        assert!(store.is_protected(&a));
        assert!(!store.is_protected(&b));
        let nested = object_key("s3://foreign/s3://bucket/x//data/a.pax");
        assert!(!store.policy_covers(&nested));
        assert!(!store.policy_covers(&object_key("s3://bucket/x//data-other/a.pax")));
    }

    #[test]
    fn relative_local_names_and_embedded_schemes_do_not_alias() {
        assert_ne!(object_key("data/a.pax"), object_key("file://data/a.pax"));
        assert_eq!(object_key("/data/a.pax"), object_key("file:///data/a.pax"));
        assert_eq!(
            object_key("/data//./a.pax"),
            object_key("file:///data/a.pax")
        );
        assert_eq!(canonical_location("/data//./"), "/data/");
        assert_ne!(object_key("/data/link/../a.pax"), object_key("/data/a.pax"));
        assert_eq!(
            canonical_location("s3://bucket/adls://object//a"),
            "s3://bucket/adls://object//a"
        );
    }

    /// Review S2 end to end: a group registered with an `adls://` prefix pins
    /// keys the Azure listing emits as `az://`.
    #[tokio::test]
    async fn alias_prefix_matches_listed_keys() {
        let (_dir, store) = armed_store();
        store.set_protection_groups(vec![group("g1", "adls://cont/tenants/t/12/data/", 1 << 20)]);
        // The listing's `az://` spelling of a whole object under the
        // `adls://` grant prefix (SC4-4: grants pin whole-object keys).
        let listed = object_key("az://cont/tenants/t/12/data/L0.pax");
        store
            .put(listed.clone(), L2Class::Invariants, payload(128))
            .await
            .expect("put");
        assert!(store.is_protected(&listed));
    }

    // Protection is runtime state by design: the index rebuild drops it and
    // SC4's coverage reconciliation re-derives pins from the grant ledger.
    #[tokio::test]
    async fn rebuild_drops_protection() {
        let (dir, store) = armed_store();
        store
            .put("entry", L2Class::Survivor, payload(64))
            .await
            .expect("put");
        assert!(store.protect("entry").await.expect("protect"));
        drop(store);

        let reopened = PersistentByteStore::open(dir.path(), 1 << 20).expect("reopen");
        assert!(
            reopened.get("entry").await.expect("get").is_some(),
            "value survives the rebuild"
        );
        assert!(
            !reopened.is_protected("entry"),
            "protection is re-derived by SC4, not persisted"
        );
    }
}
