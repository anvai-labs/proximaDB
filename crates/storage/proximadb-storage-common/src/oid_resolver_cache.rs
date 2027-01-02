// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! TD-DELVEC-1 WI-3c: in-memory OID→position resolver cache for cold-tier
//! deletion vectors.
//!
//! A sharded, byte-budgeted, recency-LRU cache of parsed `OidPositionResolver`s,
//! keyed by segment path (the final object-store URL). Mirrors the proven
//! `SegmentInvariantsCache` design (`segment_format.rs`) but simpler — single
//! tier (resolvers only), plain recency-LRU eviction — with an **independent**
//! byte budget so a delete storm can't starve the query-path invariants cache.
//!
//! Lazy-filled: empty on boot; the resolve path (`read_resolver`) loads a
//! resolver on first touch (cache miss) and `put`s it here. Compaction
//! invalidates on retire. This is the mechanism that makes the TD's O(segments)
//! delete-time scan tolerable across repeat deletes — in-memory `position_of`
//! probes instead of per-segment GETs.
//!
//! Beside each index the cache keeps a filter of its oids, about 2.4 bytes a row. A search asks for
//! oids that most segments do not hold (TD-SST-2); the filter answers that when the index itself,
//! some 20 times larger, had to make room.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use crate::id_index::BloomFilter;
use crate::oid_position_resolver::OidPositionResolver;

const OID_RESOLVER_CACHE_SHARDS: usize = 16;

/// What remembering a segment without a map counts against the budget: its path and entry.
const NO_MAP_BYTES: usize = 256;

/// How often the filter of a segment lets an oid pass that the segment does not hold.
const FILTER_FALSE_POSITIVES: f64 = 1e-4;

/// Sharded, byte-budgeted, recency-LRU cache of per-segment OID→position
/// resolvers, keyed by segment path.
pub struct OidResolverCache {
    shards: Box<[RwLock<HashMap<String, ResolverEntry>>]>,
    bytes_used: AtomicUsize,
    /// Monotonic touch counter for recency (relaxed; eviction quality only).
    tick: AtomicU64,
    byte_budget: usize,
}

struct ResolverEntry {
    /// `None` once the index had to make room.
    resolver: Option<Arc<OidPositionResolver>>,
    /// `None`: the segment has no usable id map, so nothing rules an id out of it.
    filter: Option<BloomFilter>,
    /// Tick of the last `get`/`put` touch (recency for eviction). Atomic so a
    /// hit updates it under the shard READ lock.
    last_hit: AtomicU64,
}

impl ResolverEntry {
    fn new(resolver: Arc<OidPositionResolver>, tick: u64) -> Self {
        let rows = resolver.len();
        let mut filter = BloomFilter::new(rows.max(1) as usize, FILTER_FALSE_POSITIVES);
        for oid in (0..rows).filter_map(|position| resolver.oid_at(position)) {
            filter.insert(oid);
        }
        Self {
            resolver: Some(resolver),
            filter: Some(filter),
            last_hit: AtomicU64::new(tick),
        }
    }

    fn bytes(&self) -> usize {
        let index = self.resolver.as_ref().map_or(0, |r| r.memory_bytes());
        let filter = self
            .filter
            .as_ref()
            .map_or(NO_MAP_BYTES, BloomFilter::memory_bytes);
        index + filter
    }
}

impl OidResolverCache {
    /// `byte_budget` caps the total cached resolver bytes.
    pub fn new(byte_budget: usize) -> Self {
        let shards = (0..OID_RESOLVER_CACHE_SHARDS)
            .map(|_| RwLock::new(HashMap::new()))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            shards,
            bytes_used: AtomicUsize::new(0),
            tick: AtomicU64::new(0),
            byte_budget,
        }
    }

    fn shard_for(&self, path: &str) -> &RwLock<HashMap<String, ResolverEntry>> {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        path.hash(&mut h);
        &self.shards[(h.finish() as usize) % self.shards.len()]
    }

    fn next_tick(&self) -> u64 {
        self.tick.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn sub_bytes(&self, n: usize) {
        let _ = self
            .bytes_used
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                Some(v.saturating_sub(n))
            });
    }

    fn add_bytes(&self, n: usize) {
        self.bytes_used.fetch_add(n, Ordering::Relaxed);
    }

    /// On hit, return the cached resolver + stamp recency (shard READ lock only).
    pub fn get(&self, path: &str) -> Option<Arc<OidPositionResolver>> {
        let shard = self.shard_for(path).read().ok()?;
        let entry = shard.get(path)?;
        entry.last_hit.store(self.next_tick(), Ordering::Relaxed);
        entry.resolver.clone()
    }

    /// Whether the segment is known not to hold `oid`, without its index.
    pub fn rules_out(&self, path: &str, oid: &str) -> bool {
        self.entry_says(path, |entry| {
            entry
                .filter
                .as_ref()
                .is_some_and(|filter| !filter.contains(oid))
        })
    }

    /// Whether the segment is remembered to have no usable id map.
    pub fn is_without_map(&self, path: &str) -> bool {
        self.entry_says(path, |entry| entry.filter.is_none())
    }

    /// What `says` answers of the entry for `path`, which counts as touched; `false` without one.
    fn entry_says(&self, path: &str, says: impl FnOnce(&ResolverEntry) -> bool) -> bool {
        let shard = self.shard_for(path).read();
        shard.is_ok_and(|shard| {
            shard.get(path).is_some_and(|entry| {
                entry.last_hit.store(self.next_tick(), Ordering::Relaxed);
                says(entry)
            })
        })
    }

    /// Remember that the segment has no usable id map. [`invalidate`](Self::invalidate)
    /// forgets it as it forgets a resolver.
    pub fn put_without_map(&self, path: String) {
        let entry = ResolverEntry {
            resolver: None,
            filter: None,
            last_hit: AtomicU64::new(self.next_tick()),
        };
        self.insert(path, entry, 0);
    }

    /// Resident bytes currently held.
    pub fn bytes_used(&self) -> usize {
        self.bytes_used.load(Ordering::Relaxed)
    }

    /// Number of cached resolvers (diagnostic).
    pub fn len(&self) -> usize {
        self.shards
            .iter()
            .map(|s| {
                s.read().map_or(0, |shard| {
                    shard.values().filter(|e| e.resolver.is_some()).count()
                })
            })
            .sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Insert (replacing any existing entry for `path`), then make room: the other indexes go,
    /// least recently touched first, and leave their filters. An index never costs another
    /// segment its filter: a put never drops its own index, even when that alone exceeds the
    /// budget (a concurrent put may), and filters go only when they fill the budget themselves.
    /// So the cache holds at most its budget and one index.
    ///
    /// Victim scan: per-shard READ locks to find the global recency minimum, then
    /// confirm-and-remove under that shard's WRITE lock (no lock held across
    /// shards; a racing removal retries via the `while` loop).
    pub fn put(&self, path: String, resolver: Arc<OidPositionResolver>) {
        let index_bytes = resolver.memory_bytes();
        let entry = ResolverEntry::new(resolver, self.next_tick());
        self.insert(path, entry, index_bytes);
    }

    /// `own_index` is what the entry may take beyond the budget.
    fn insert(&self, path: String, entry: ResolverEntry, own_index: usize) {
        {
            let Some(mut shard) = self.shard_for(&path).write().ok() else {
                return; // poisoned — best-effort cache, skip
            };
            self.add_bytes(entry.bytes());
            if let Some(old) = shard.insert(path.clone(), entry) {
                self.sub_bytes(old.bytes());
            }
        }
        while self.bytes_used() > self.byte_budget && self.drop_an_index(&path) {}
        let limit = self.byte_budget.saturating_add(own_index);
        while self.bytes_used() > limit && self.drop_a_filter(&path) {}
    }

    /// The least recently touched entry that `may_go`, except that of `keep`.
    fn least_recent(
        &self,
        keep: &str,
        may_go: impl Fn(&ResolverEntry) -> bool,
    ) -> Option<(usize, String)> {
        let mut victim: Option<(u64, usize, String)> = None;
        for (i, shard_lock) in self.shards.iter().enumerate() {
            let Ok(shard) = shard_lock.read() else {
                continue;
            };
            for (path, entry) in shard.iter() {
                let touched = entry.last_hit.load(Ordering::Relaxed);
                if path != keep
                    && may_go(entry)
                    && victim.as_ref().is_none_or(|(least, _, _)| touched < *least)
                {
                    victim = Some((touched, i, path.clone()));
                }
            }
        }
        victim.map(|(_, i, path)| (i, path))
    }

    /// Returns false if no other segment has an index. A racing change is seen by the next round.
    fn drop_an_index(&self, keep: &str) -> bool {
        let Some((i, path)) = self.least_recent(keep, |entry| entry.resolver.is_some()) else {
            return false;
        };
        let Some(mut shard) = self.shards[i].write().ok() else {
            return false; // poisoned
        };
        let index = shard.get_mut(&path).and_then(|e| e.resolver.take());
        self.sub_bytes(index.map_or(0, |index| index.memory_bytes()));
        true
    }

    /// Returns false if there is no other entry.
    fn drop_a_filter(&self, keep: &str) -> bool {
        let Some((_, path)) = self.least_recent(keep, |_| true) else {
            return false;
        };
        self.invalidate(&path);
        true
    }

    /// Remove a single entry (compaction invalidation on segment retire).
    pub fn invalidate(&self, path: &str) {
        let Some(mut shard) = self.shard_for(path).write().ok() else {
            return; // poisoned — best-effort, skip
        };
        if let Some(entry) = shard.remove(path) {
            self.sub_bytes(entry.bytes());
        }
    }

    /// Remove all entries whose key starts with `prefix` (collection-drop / bulk
    /// retire — TD-DELVEC-1 C3). Mirrors `invalidate` but scans every shard +
    /// matches by prefix. Miss-safe (no-op if nothing matches).
    pub fn invalidate_prefix(&self, prefix: &str) {
        for shard_lock in self.shards.iter() {
            let Some(mut shard) = shard_lock.write().ok() else {
                continue;
            };
            let to_remove: Vec<String> = shard
                .keys()
                .filter(|k| k.starts_with(prefix))
                .cloned()
                .collect();
            for key in to_remove {
                if let Some(entry) = shard.remove(&key) {
                    self.sub_bytes(entry.bytes());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resolver(n: usize) -> Arc<OidPositionResolver> {
        Arc::new(OidPositionResolver::from_stream_order(
            (0..n).map(|i| format!("oid-{i}")).collect(),
        ))
    }

    #[test]
    fn put_get_round_trips_and_tracks_bytes() {
        let cache = OidResolverCache::new(1024 * 1024);
        assert!(cache.is_empty());
        cache.put("seg-a".into(), resolver(10));
        assert_eq!(cache.len(), 1);
        let r = cache.get("seg-a").expect("hit");
        assert_eq!(r.len(), 10);
        assert_eq!(r.position_of("oid-3"), Some(3));
        assert!(cache.bytes_used() > 0);
        assert!(cache.get("seg-missing").is_none());
    }

    #[test]
    fn evicts_least_recent_under_budget() {
        // Ten rows take 170 B for the index and 24 B for the filter: the budget fits one index.
        let cache = OidResolverCache::new(300);
        cache.put("seg-a".into(), resolver(10));
        assert!(cache.get("seg-a").is_some()); // touch a → most recent
        cache.put("seg-b".into(), resolver(10)); // over budget → evict least-recent (a)
        assert!(cache.get("seg-a").is_none(), "least-recent seg-a evicted");
        assert!(cache.get("seg-b").is_some(), "seg-b resident");
        assert_eq!(cache.len(), 1);
        assert!(cache.bytes_used() <= 300);

        // The filter of the evicted index still answers.
        assert!(cache.rules_out("seg-a", "another"));
        assert!(!cache.rules_out("seg-a", "oid-3"));
        assert!(!cache.rules_out("seg-missing", "oid-3"));
        cache.invalidate("seg-a");
        assert!(!cache.rules_out("seg-a", "another"));
    }

    #[test]
    fn invalidate_removes_entry() {
        let cache = OidResolverCache::new(1024 * 1024);
        cache.put("seg-a".into(), resolver(5));
        assert!(cache.get("seg-a").is_some());
        cache.invalidate("seg-a");
        assert!(cache.get("seg-a").is_none());
        assert!(cache.is_empty());
    }

    #[test]
    fn invalidate_prefix_removes_matching_keeps_others() {
        // TD-DELVEC-1 C3: collection-drop invalidates all entries under a prefix.
        let cache = OidResolverCache::new(1024 * 1024);
        cache.put("file:///data/col-a/seg-1.pax".into(), resolver(3));
        cache.put("file:///data/col-a/seg-2.pax".into(), resolver(3));
        cache.put("file:///data/col-b/seg-1.pax".into(), resolver(3));
        assert_eq!(cache.len(), 3);

        // Drop collection col-a → its two resolvers invalidated; col-b survives.
        cache.invalidate_prefix("file:///data/col-a/");
        assert!(cache.get("file:///data/col-a/seg-1.pax").is_none());
        assert!(cache.get("file:///data/col-a/seg-2.pax").is_none());
        assert!(
            cache.get("file:///data/col-b/seg-1.pax").is_some(),
            "col-b must survive"
        );
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn replace_credits_old_bytes() {
        let cache = OidResolverCache::new(1024 * 1024);
        cache.put("seg-a".into(), resolver(10));
        let before = cache.bytes_used();
        cache.put("seg-a".into(), resolver(20)); // replace with larger
        let after = cache.bytes_used();
        assert!(
            after > before,
            "replace with larger resolver grows the budget"
        );
        assert_eq!(cache.get("seg-a").unwrap().len(), 20);
    }

    #[test]
    fn an_oversize_index_leaves_the_filters_of_the_others() {
        // The budget holds the ten filters, 72 B each, but no index beside them.
        let cache = OidResolverCache::new(720);
        for i in 0..10 {
            cache.put(format!("seg-{i}"), resolver(30));
        }
        assert_eq!(cache.len(), 1, "one index");
        assert!(cache.get("seg-9").is_some(), "the last");
        for i in 0..10 {
            let path = format!("seg-{i}");
            assert!(cache.rules_out(&path, "another"), "{path}");
            assert!(!cache.rules_out(&path, "oid-3"), "{path}");
        }
    }

    #[test]
    fn filters_go_by_their_last_use_when_they_fill_the_budget() {
        // One filter of ten rows takes 24 B.
        let cache = OidResolverCache::new(48);
        cache.put("seg-a".into(), resolver(10));
        cache.put("seg-b".into(), resolver(10));
        assert!(cache.rules_out("seg-a", "another"));
        cache.put("seg-c".into(), resolver(10));
        assert!(cache.rules_out("seg-a", "another"), "used last");
        assert!(!cache.rules_out("seg-b", "another"), "gone");
        assert!(cache.rules_out("seg-c", "another"));
    }
}
