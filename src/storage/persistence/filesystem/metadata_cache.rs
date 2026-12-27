//! Unified Metadata Cache Implementation
//!
//! A high-performance, lock-free metadata cache that consolidates all metadata caching
//! into a single, efficient structure.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use dashmap::DashMap;
use tracing::{debug, trace};

use crate::storage::persistence::filesystem::FileMetadata;

/// Unified metadata cache with lock-free reads
pub struct UnifiedMetadataCache {
    /// Main cache storage using DashMap for lock-free concurrent access
    cache: Arc<DashMap<String, Arc<CachedMetadata>>>,

    /// Configuration
    #[allow(dead_code)]
    max_entries: usize,
    max_memory_mb: usize,
    default_ttl: Duration,

    /// Statistics
    stats: Arc<FsMetadataCacheStatistics>,

    /// The `size_bytes` of every entry in `cache`. Only [`Self::insert`],
    /// [`Self::remove`] and [`Self::replace`] change it. A plain counter: a
    /// lock around it was waited for by the eviction that its holder had begun.
    memory_usage: AtomicUsize,
}

/// Cached metadata entry
#[derive(Debug, Clone)]
pub struct CachedMetadata {
    /// File metadata
    pub metadata: FileMetadata,

    /// Parquet footer (if applicable)
    pub parquet_footer: Option<Vec<u8>>,

    /// Bloom filter (if applicable)
    pub bloom_filter: Option<Vec<u8>>,

    /// Cache timestamp
    pub cached_at: Instant,

    /// TTL for this entry
    pub ttl: Duration,

    /// Access count
    pub access_count: u64,

    /// Size in bytes (for memory tracking)
    pub size_bytes: usize,
}

/// Cache statistics
#[derive(Debug, Default)]
pub struct FsMetadataCacheStatistics {
    hits: std::sync::atomic::AtomicU64,
    misses: std::sync::atomic::AtomicU64,
    evictions: std::sync::atomic::AtomicU64,
    #[allow(dead_code)]
    insertions: std::sync::atomic::AtomicU64,
}

impl UnifiedMetadataCache {
    /// Create a new unified metadata cache
    pub fn new(max_memory_mb: usize, default_ttl_secs: u64) -> Self {
        Self {
            cache: Arc::new(DashMap::new()),
            max_entries: 100_000, // Default max entries
            max_memory_mb,
            default_ttl: Duration::from_secs(default_ttl_secs),
            stats: Arc::new(FsMetadataCacheStatistics::default()),
            memory_usage: AtomicUsize::new(0),
        }
    }

    /// Get metadata from cache
    pub async fn get(&self, key: &str) -> Option<Arc<CachedMetadata>> {
        let entry = self.cache.get(key)?;
        let cached = entry.value();

        // Check TTL
        if cached.cached_at.elapsed() > cached.ttl {
            trace!("Cache entry expired for {}", key);
            drop(entry);
            self.remove(key, |cached| cached.cached_at.elapsed() > cached.ttl);
            self.stats.record_miss();
            return None;
        }

        // Update access count (we clone the Arc, so this is safe)
        self.stats.record_hit();

        Some(Arc::clone(cached))
    }

    /// Put metadata into cache
    pub async fn put(&self, key: String, mut metadata: CachedMetadata) {
        // Set TTL if not specified
        if metadata.ttl == Duration::ZERO {
            metadata.ttl = self.default_ttl;
        }

        self.insert(key, metadata);
        self.stats.record_insertion();
    }

    /// The most bytes that all entries may take together.
    fn limit(&self) -> usize {
        self.max_memory_mb * 1024 * 1024
    }

    /// Store an entry, count its size and evict if that passes the limit. An
    /// entry that alone is over the limit is not stored: it would only push
    /// out all the others.
    fn insert(&self, key: String, mut metadata: CachedMetadata) {
        metadata.size_bytes = Self::calculate_size(&metadata);
        if metadata.size_bytes > self.limit() {
            self.remove(&key, |_| true);
            return;
        }
        // Counted before it can be seen, so that no removal counts it first.
        self.memory_usage
            .fetch_add(metadata.size_bytes, Ordering::Relaxed);
        if let Some(old) = self.cache.insert(key, Arc::new(metadata)) {
            self.memory_usage
                .fetch_sub(old.size_bytes, Ordering::Relaxed);
        }
        self.evict_past_limit();
    }

    /// Drop an entry if `condition` holds for it, and give its size back.
    fn remove(&self, key: &str, condition: impl FnOnce(&CachedMetadata) -> bool) -> bool {
        let removed = self.cache.remove_if(key, |_, entry| condition(entry));
        if let Some((_, entry)) = &removed {
            self.memory_usage
                .fetch_sub(entry.size_bytes, Ordering::Relaxed);
        }
        removed.is_some()
    }

    /// Change an entry that is still there, and its size with it.
    fn replace(&self, key: &str, change: impl FnOnce(&mut CachedMetadata)) {
        if let Some(mut entry) = self.cache.get_mut(key) {
            let mut metadata = (**entry).clone();
            change(&mut metadata);
            metadata.size_bytes = Self::calculate_size(&metadata);
            if metadata.size_bytes > self.limit() {
                return;
            }
            self.memory_usage
                .fetch_add(metadata.size_bytes, Ordering::Relaxed);
            self.memory_usage
                .fetch_sub(entry.size_bytes, Ordering::Relaxed);
            *entry = Arc::new(metadata);
        }
        // After the guard is gone: the eviction reads the whole map.
        self.evict_past_limit();
    }

    /// Put a negative cache entry (file doesn't exist)
    pub async fn put_negative(&self, key: &str, ttl: Duration) {
        let metadata = CachedMetadata {
            metadata: FileMetadata {
                path: key.to_string(),
                size: 0,
                modified: None,
                created: None,
                is_directory: false,
                permissions: None,
                etag: None,
                storage_class: None,
            },
            parquet_footer: None,
            bloom_filter: None,
            cached_at: Instant::now(),
            ttl,
            access_count: 0,
            size_bytes: 0, // Counted by `insert`
        };

        self.insert(key.to_string(), metadata);
    }

    /// Invalidate a cache entry
    pub async fn invalidate(&self, key: &str) {
        self.remove(key, |_| true);
    }

    /// Invalidate all entries with a given prefix
    pub async fn invalidate_prefix(&self, prefix: &str) {
        let keys_to_remove: Vec<String> = self
            .cache
            .iter()
            .filter(|entry| entry.key().starts_with(prefix))
            .map(|entry| entry.key().clone())
            .collect();

        for key in keys_to_remove {
            self.invalidate(&key).await;
        }
    }

    /// Clear all cache entries
    pub async fn clear(&self) {
        self.cache.retain(|_, entry| {
            self.memory_usage
                .fetch_sub(entry.size_bytes, Ordering::Relaxed);
            false
        });
        self.stats.reset();
    }

    /// Get cache statistics
    pub fn stats(&self) -> FsMetadataCacheStats {
        FsMetadataCacheStats {
            hits: self.stats.hits.load(std::sync::atomic::Ordering::Relaxed),
            misses: self.stats.misses.load(std::sync::atomic::Ordering::Relaxed),
            evictions: self
                .stats
                .evictions
                .load(std::sync::atomic::Ordering::Relaxed),
            insertions: self
                .stats
                .insertions
                .load(std::sync::atomic::Ordering::Relaxed),
            entries: self.cache.len(),
            memory_usage_bytes: self.memory_usage.load(Ordering::Relaxed),
        }
    }

    /// Evict the entries cached longest ago once the limit is passed: a tenth
    /// of them, and more until the rest fits.
    fn evict_past_limit(&self) {
        let limit = self.limit();
        if self.memory_usage.load(Ordering::Relaxed) <= limit {
            return;
        }
        let mut entries: Vec<(String, Instant)> = self
            .cache
            .iter()
            .map(|entry| (entry.key().clone(), entry.value().cached_at))
            .collect();
        entries.sort_by_key(|(_, time)| *time);

        let tenth = entries.len() / 10;
        for (evicted, (key, _)) in entries.iter().enumerate() {
            if evicted >= tenth && self.memory_usage.load(Ordering::Relaxed) <= limit {
                break;
            }
            if self.remove(key, |_| true) {
                self.stats.record_eviction();
            }
        }
    }

    /// Calculate the size of a cached metadata entry
    fn calculate_size(metadata: &CachedMetadata) -> usize {
        let mut size = std::mem::size_of::<CachedMetadata>();

        if let Some(ref footer) = metadata.parquet_footer {
            size += footer.len();
        }

        if let Some(ref filter) = metadata.bloom_filter {
            size += filter.len();
        }

        size
    }

    /// Update Parquet footer for an existing entry
    pub async fn update_parquet_footer(&self, key: &str, footer: Vec<u8>) {
        self.replace(key, |metadata| metadata.parquet_footer = Some(footer));
    }

    /// Update bloom filter for an existing entry
    pub async fn update_bloom_filter(&self, key: &str, filter: Vec<u8>) {
        self.replace(key, |metadata| metadata.bloom_filter = Some(filter));
    }

    /// Extract and cache Parquet metadata from file data
    pub async fn extract_parquet_metadata(&self, key: &str, data: &[u8]) -> Option<Vec<u8>> {
        // Check if this is a Parquet file
        if !key.ends_with(".parquet") || data.len() < 12 {
            return None;
        }

        // Parquet files have "PAR1" magic bytes at start and end
        if &data[0..4] != b"PAR1" || &data[data.len() - 4..] != b"PAR1" {
            return None;
        }

        // Footer length is stored in last 8 bytes before final magic
        let footer_len_bytes = &data[data.len() - 8..data.len() - 4];
        let footer_len = u32::from_le_bytes([
            footer_len_bytes[0],
            footer_len_bytes[1],
            footer_len_bytes[2],
            footer_len_bytes[3],
        ]) as usize;

        if footer_len > data.len() - 12 {
            return None;
        }

        // Extract footer
        let footer_start = data.len() - 8 - footer_len;
        let footer = data[footer_start..data.len() - 8].to_vec();

        // Cache the footer
        self.update_parquet_footer(key, footer.clone()).await;

        debug!(
            "Extracted and cached Parquet footer for {}: {} bytes",
            key,
            footer.len()
        );
        Some(footer)
    }

    /// Check if we have cached Parquet metadata
    pub async fn get_parquet_footer(&self, key: &str) -> Option<Vec<u8>> {
        if let Some(entry) = self.get(key).await {
            return entry.parquet_footer.clone();
        }
        None
    }

    /// Check if we have cached bloom filter
    pub async fn get_bloom_filter(&self, key: &str) -> Option<Vec<u8>> {
        if let Some(entry) = self.get(key).await {
            return entry.bloom_filter.clone();
        }
        None
    }
}

impl FsMetadataCacheStatistics {
    fn record_hit(&self) {
        self.hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    fn record_miss(&self) {
        self.misses
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    fn record_eviction(&self) {
        self.evictions
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    fn record_insertion(&self) {
        self.insertions
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    fn reset(&self) {
        self.hits.store(0, std::sync::atomic::Ordering::Relaxed);
        self.misses.store(0, std::sync::atomic::Ordering::Relaxed);
        self.evictions
            .store(0, std::sync::atomic::Ordering::Relaxed);
        self.insertions
            .store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Public cache statistics
#[derive(Debug, Clone)]
pub struct FsMetadataCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub insertions: u64,
    pub entries: usize,
    pub memory_usage_bytes: usize,
}

impl FsMetadataCacheStats {
    /// Calculate hit rate
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_basic_cache_operations() {
        let cache = UnifiedMetadataCache::new(10, 300);

        let metadata = CachedMetadata {
            metadata: FileMetadata {
                path: "test_key".to_string(),
                size: 1024,
                modified: None,
                created: None,
                is_directory: false,
                permissions: None,
                etag: None,
                storage_class: None,
            },
            parquet_footer: None,
            bloom_filter: None,
            cached_at: Instant::now(),
            ttl: Duration::from_secs(60),
            access_count: 0,
            size_bytes: 0,
        };

        // Test put and get
        cache.put("test_key".to_string(), metadata.clone()).await;
        let retrieved = cache.get("test_key").await;
        assert!(retrieved.is_some());
        assert_eq!(retrieved.unwrap().metadata.size, 1024);

        // Test invalidation
        cache.invalidate("test_key").await;
        let retrieved = cache.get("test_key").await;
        assert!(retrieved.is_none());
    }

    #[tokio::test]
    async fn test_ttl_expiration() {
        let cache = UnifiedMetadataCache::new(10, 1); // 1 second TTL

        let metadata = CachedMetadata {
            metadata: FileMetadata {
                path: "expired_key".to_string(),
                size: 2048,
                modified: None,
                created: None,
                is_directory: false,
                permissions: None,
                etag: None,
                storage_class: None,
            },
            parquet_footer: None,
            bloom_filter: None,
            cached_at: Instant::now() - Duration::from_secs(2), // Already expired
            ttl: Duration::from_secs(1),
            access_count: 0,
            size_bytes: 0,
        };

        cache.put("expired_key".to_string(), metadata).await;

        // Should not retrieve expired entry
        let retrieved = cache.get("expired_key").await;
        assert!(retrieved.is_none());
    }

    #[tokio::test]
    async fn test_prefix_invalidation() {
        let cache = UnifiedMetadataCache::new(10, 300);

        let metadata = CachedMetadata {
            metadata: FileMetadata::default(),
            parquet_footer: None,
            bloom_filter: None,
            cached_at: Instant::now(),
            ttl: Duration::from_secs(60),
            access_count: 0,
            size_bytes: 0,
        };

        // Add multiple entries with same prefix
        cache.put("/data/file1".to_string(), metadata.clone()).await;
        cache.put("/data/file2".to_string(), metadata.clone()).await;
        cache
            .put("/other/file3".to_string(), metadata.clone())
            .await;

        // Invalidate by prefix
        cache.invalidate_prefix("/data/").await;

        assert!(cache.get("/data/file1").await.is_none());
        assert!(cache.get("/data/file2").await.is_none());
        assert!(cache.get("/other/file3").await.is_some());
    }

    fn entry_with_footer(bytes: usize) -> CachedMetadata {
        CachedMetadata {
            metadata: FileMetadata {
                path: "/data/file".to_string(),
                size: bytes as u64,
                modified: None,
                created: None,
                is_directory: false,
                permissions: None,
                etag: None,
                storage_class: None,
            },
            parquet_footer: Some(vec![0; bytes]),
            bloom_filter: None,
            cached_at: Instant::now(),
            ttl: Duration::from_secs(300),
            access_count: 0,
            size_bytes: 0,
        }
    }

    /// The entry that passes the memory limit evicts older ones. It waited for
    /// the lock it held itself, and so did every later one.
    #[tokio::test]
    async fn an_entry_past_the_memory_limit_evicts_and_returns() {
        const LIMIT: usize = 1024 * 1024;
        let cache = UnifiedMetadataCache::new(1, 300);
        tokio::time::timeout(Duration::from_secs(10), async {
            for n in 0..40 {
                cache
                    .put(format!("/data/file{n}"), entry_with_footer(100 * 1024))
                    .await;
            }
        })
        .await
        .expect("a put past the memory limit did not return: deadlock");

        assert!(
            cache.get("/data/file39").await.is_some(),
            "the newest entry"
        );
        assert!(cache.get("/data/file0").await.is_none(), "the oldest entry");
        let stats = cache.stats();
        assert!(stats.evictions > 0);
        assert!(
            (1..=LIMIT).contains(&stats.memory_usage_bytes),
            "{} bytes held under a limit of {LIMIT}",
            stats.memory_usage_bytes
        );

        // One entry over the whole limit pushes nothing out.
        let huge = entry_with_footer(LIMIT + 1);
        cache.put("/data/huge".to_string(), huge).await;
        assert!(cache.get("/data/huge").await.is_none());
        cache
            .update_parquet_footer("/data/file39", vec![0; LIMIT + 1])
            .await;
        let after = cache.stats();
        assert_eq!(after.entries, stats.entries);
        assert_eq!(after.memory_usage_bytes, stats.memory_usage_bytes);
    }

    /// What an entry took is given back when it is replaced, expires or is
    /// invalidated: otherwise the count only rises, and a small cache evicts.
    #[tokio::test]
    async fn a_replaced_or_dropped_entry_gives_its_memory_back() {
        let cache = UnifiedMetadataCache::new(1, 300);
        let run = async {
            // Enough entries that a count which only rises evicts some of them.
            for n in 0..20 {
                cache
                    .put(format!("/data/kept{n}"), entry_with_footer(10))
                    .await;
            }
            let kept = cache.stats().memory_usage_bytes;
            assert!(kept > 0);
            for _ in 0..40 {
                cache
                    .put("/data/same".to_string(), entry_with_footer(100 * 1024))
                    .await;
            }
            assert_eq!(cache.stats().evictions, 0);
            assert!(cache.get("/data/kept0").await.is_some());

            let mut expired = entry_with_footer(100 * 1024);
            expired.ttl = Duration::from_nanos(1);
            cache.put("/data/same".to_string(), expired).await;
            tokio::time::sleep(Duration::from_millis(2)).await;
            assert!(cache.get("/data/same").await.is_none());
            assert_eq!(cache.stats().memory_usage_bytes, kept);

            cache
                .put_negative("/data/absent", Duration::from_secs(60))
                .await;
            cache
                .put("/data/footer".to_string(), entry_with_footer(0))
                .await;
            cache
                .update_parquet_footer("/data/footer", vec![0; 500])
                .await;
            for key in ["/data/absent", "/data/footer"] {
                cache.invalidate(key).await;
            }
            assert_eq!(cache.stats().memory_usage_bytes, kept);

            // Each is given back once: twice would pass zero, not end at it.
            for n in (0..20).chain(0..20) {
                cache.invalidate(&format!("/data/kept{n}")).await;
            }
            assert_eq!(cache.stats().memory_usage_bytes, 0);
            cache
                .put("/data/last".to_string(), entry_with_footer(10))
                .await;
            cache.clear().await;
            assert_eq!(cache.stats().memory_usage_bytes, 0);
        };
        tokio::time::timeout(Duration::from_secs(10), run)
            .await
            .expect("a put past the memory limit did not return: deadlock");
    }
}
