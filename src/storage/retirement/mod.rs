//! Shared storage retirement primitive (ADR-106 D2 / TD-COMPACT-13).
//!
//! One retry/backoff/CAS-sidecar/sweep/prefix-drain engine shared by:
//! * SST compaction input retirement (`src/storage/engines/sst/retirement_ledger.rs`
//!   and `compaction.rs`), and
//! * Dropped-table/collection prefix removal (`CollectionService`, `DdlService`,
//!   Catalog REST, Iceberg REST).
//!
//! Promoting SST's retirement core here ensures both surfaces share one tested
//! retry/backoff/CAS/NotFound-idempotency implementation rather than copying it.

use std::future::Future;
use std::hash::{Hash, Hasher};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use proximadb_storage_filesystem_types::{FileOptions, FileSystem, FilesystemError};
use serde::Serialize;
use serde::de::DeserializeOwned;
use tracing::{debug, error, info};

/// Bounded retry schedule for storage retirement operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetirementRetryPolicy {
    /// Total attempts including the initial try (1 = no retries, 3 = initial + 2 retries).
    pub max_attempts: usize,
    /// Delay before retry #1 (index 0).
    pub first_retry_delay: Duration,
    /// Delay before retry #2 and beyond (index >= 1), capped at `max_backoff`.
    pub subsequent_retry_delay: Duration,
    /// Upper bound on any single retry sleep.
    pub max_backoff: Duration,
}

impl RetirementRetryPolicy {
    /// Exact schedule used by SST compaction input retirement (3 attempts: 100ms, 300ms).
    pub const fn sst_compaction() -> Self {
        Self {
            max_attempts: 3,
            first_retry_delay: Duration::from_millis(100),
            subsequent_retry_delay: Duration::from_millis(300),
            max_backoff: Duration::from_millis(300),
        }
    }

    /// Bounded schedule used for dropped-table/collection prefix removal (3 attempts: 50ms, 150ms).
    pub const fn drop_prefix() -> Self {
        Self {
            max_attempts: 3,
            first_retry_delay: Duration::from_millis(50),
            subsequent_retry_delay: Duration::from_millis(150),
            max_backoff: Duration::from_millis(500),
        }
    }

    /// Custom schedule (for tests or specialized callers).
    pub const fn custom(max_attempts: usize, first_delay: Duration, max_backoff: Duration) -> Self {
        Self {
            max_attempts,
            first_retry_delay: first_delay,
            subsequent_retry_delay: first_delay,
            max_backoff,
        }
    }

    /// Compute the backoff duration before `retry_index` (0-based: 0 = before retry #1).
    pub fn backoff_for_retry(&self, retry_index: usize) -> Duration {
        let delay = if retry_index == 0 {
            self.first_retry_delay
        } else {
            let shift = u32::try_from(retry_index.saturating_sub(1).min(4)).unwrap_or(4);
            self.subsequent_retry_delay
                .saturating_mul(1u32.checked_shl(shift).unwrap_or(u32::MAX))
        };
        delay.min(self.max_backoff)
    }
}

/// Deterministic-jitter exponential backoff for cross-pod sidecar CAS retries.
pub fn exponential_cas_backoff(scope: &str, attempt: usize) -> Duration {
    let base_ms = 5u64.saturating_mul(1u64 << attempt.min(4));
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    scope.hash(&mut hasher);
    attempt.hash(&mut hasher);
    let jitter_ms = hasher.finish() % 5;
    Duration::from_millis(base_ms + jitter_ms)
}

/// True when `url` targets the local filesystem (bare path or `file://`).
///
/// Checked by URL scheme rather than `fs.filesystem_type() == "local"` so
/// decorators such as `UnifiedCachingFilesystem` still use temp+rename atomic
/// replacement on local disk.
pub fn is_local_url(url: &str) -> bool {
    url.starts_with("file://") || !url.contains("://")
}

/// Unix epoch seconds formatted as a decimal string for advisory ledger stamps.
pub fn now_unix_secs_string() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("{secs}")
}

/// Thread-safe debounce gate for periodic reconciler sweeps.
pub struct SweepDebounce {
    last: Mutex<Instant>,
    interval: Duration,
}

impl SweepDebounce {
    /// Construct a debounce gate whose first [`Self::is_due`] check fires
    /// immediately (past-dated by `interval`) and subsequent checks fire at most
    /// once per `interval`.
    pub fn new(interval: Duration) -> Self {
        let initial = Instant::now()
            .checked_sub(interval)
            .unwrap_or_else(Instant::now);
        Self {
            last: Mutex::new(initial),
            interval,
        }
    }

    /// Returns `true` and resets the timer if at least `interval` has elapsed.
    pub fn is_due(&self) -> bool {
        let Ok(mut last) = self.last.lock() else {
            return false;
        };
        if last.elapsed() >= self.interval {
            *last = Instant::now();
            true
        } else {
            false
        }
    }
}

/// Load a JSON sidecar together with its raw bytes (for CAS `expected` matching).
///
/// Missing sidecars (`FilesystemError::NotFound`) decode via `default_fn` with
/// `None` raw bytes. Corrupt JSON or I/O errors fail closed.
pub async fn load_json_sidecar_raw<T>(
    fs: &dyn FileSystem,
    url: &str,
    default_fn: impl FnOnce() -> T,
) -> Result<(T, Option<Vec<u8>>)>
where
    T: DeserializeOwned,
{
    match fs.read(url).await {
        Ok(bytes) => {
            let parsed = serde_json::from_slice(&bytes)
                .with_context(|| format!("parse retirement sidecar {url}"))?;
            Ok((parsed, Some(bytes)))
        }
        Err(FilesystemError::NotFound(_)) => Ok((default_fn(), None)),
        Err(error) => Err(error).with_context(|| format!("read retirement sidecar {url}")),
    }
}

/// Atomically persist a JSON sidecar (sibling `.tmp` + rename for local URLs;
/// single atomic PUT for cloud object stores).
pub async fn write_json_sidecar_atomic<T>(fs: &dyn FileSystem, url: &str, value: &T) -> Result<()>
where
    T: Serialize,
{
    let data = serde_json::to_vec_pretty(value).context("serialize retirement sidecar")?;
    let temp_path = if is_local_url(url) {
        Some(format!("{url}.tmp"))
    } else {
        None
    };
    let options = FileOptions {
        create_dirs: true,
        overwrite: true,
        temp_path,
        ..Default::default()
    };
    fs.write_atomic(url, &data, Some(options))
        .await
        .with_context(|| format!("write retirement sidecar {url}"))?;
    Ok(())
}

/// Read-modify-write a JSON sidecar via `compare_exchange` with bounded
/// exponential backoff whenever `fs` supports conditional replacement, falling
/// back to [`write_json_sidecar_atomic`] otherwise.
pub async fn cas_update_json_sidecar<T>(
    fs: &dyn FileSystem,
    url: &str,
    scope: &str,
    max_attempts: usize,
    mut default_fn: impl FnMut() -> T,
    mut mutate: impl FnMut(&mut T),
) -> Result<()>
where
    T: Serialize + DeserializeOwned,
{
    if fs.supports_conditional_replace() {
        let attempts = max_attempts.max(1);
        for attempt in 0..attempts {
            let (mut value, expected_bytes) =
                load_json_sidecar_raw(fs, url, &mut default_fn).await?;
            mutate(&mut value);
            let data = serde_json::to_vec_pretty(&value).context("serialize retirement sidecar")?;
            let swapped = fs
                .compare_exchange(url, expected_bytes.as_deref(), &data, &[])
                .await
                .with_context(|| format!("compare_exchange retirement sidecar {url}"))?;
            if swapped {
                return Ok(());
            }
            if attempt + 1 < attempts {
                tokio::time::sleep(exponential_cas_backoff(scope, attempt)).await;
            }
        }
        anyhow::bail!(
            "retirement sidecar CAS conflict persisted after {attempts} attempts for {url}"
        );
    }

    let (mut value, _) = load_json_sidecar_raw(fs, url, default_fn).await?;
    mutate(&mut value);
    write_json_sidecar_atomic(fs, url, &value).await
}

/// Execute a batch retirement operation with bounded retries over only the items
/// that failed each attempt. Calls `on_retry(failed_count)` before each retry
/// sleep so callers can bump their own retry metrics.
pub async fn retry_failed_items<T, F, Fut, R>(
    items: Vec<T>,
    policy: &RetirementRetryPolicy,
    mut on_retry: R,
    mut attempt_batch: F,
) -> Vec<T>
where
    F: FnMut(Vec<T>) -> Fut,
    Fut: Future<Output = Vec<T>>,
    R: FnMut(usize),
{
    if items.is_empty() {
        return Vec::new();
    }
    let total_attempts = policy.max_attempts.max(1);
    let mut failed = attempt_batch(items).await;
    for retry_idx in 0..total_attempts.saturating_sub(1) {
        if failed.is_empty() {
            break;
        }
        on_retry(failed.len());
        tokio::time::sleep(policy.backoff_for_retry(retry_idx)).await;
        failed = attempt_batch(failed).await;
    }
    failed
}

/// Outcome of retiring one or more owned storage prefixes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PrefixRetirementOutcome {
    /// Prefixes that were successfully deleted (including idempotent `NotFound`).
    pub retired: Vec<String>,
    /// Prefixes that still failed after all retry attempts: `(prefix, error_message)`.
    pub failed: Vec<(String, String)>,
}

impl PrefixRetirementOutcome {
    /// Formatted failure messages for callers surfacing `StorageRemoval` errors.
    pub fn failure_messages(&self) -> Vec<String> {
        self.failed
            .iter()
            .map(|(prefix, err)| format!("{prefix}: {err}"))
            .collect()
    }
}

/// Single attempt to remove one owned prefix via `filesystem_factory`.
/// `FilesystemError::NotFound` is treated as idempotently retired.
pub async fn retire_prefix_once(
    filesystem_factory: &crate::storage::persistence::filesystem::FilesystemFactory,
    prefix: &str,
) -> std::result::Result<(), String> {
    if proximadb_catalog::is_unsafe_root_prefix(prefix) {
        return Err(format!(
            "refusing to delete root-only storage prefix: '{prefix}'"
        ));
    }
    let fs = filesystem_factory
        .get_filesystem(prefix)
        .map_err(|e| e.to_string())?;
    match fs.remove_dir_all(prefix).await {
        Ok(()) => {
            info!("✅ Deleted owned prefix: {prefix}");
            Ok(())
        }
        Err(FilesystemError::NotFound(_)) => {
            debug!("Owned prefix already absent (NotFound): {prefix}");
            Ok(())
        }
        Err(e) => Err(e.to_string()),
    }
}

/// Remove every prefix in `prefixes` with bounded retries and idempotent
/// `NotFound` handling.
///
/// Every prefix is attempted independently (a failure on one never skips the
/// others). After retirement attempts complete, local PAX warm-tier entries and
/// DataFusion table-open cache entries for each prefix are purged even if remote
/// deletion failed, because the table is already out of the catalog.
pub async fn retire_prefixes_with_retry(
    filesystem_factory: &crate::storage::persistence::filesystem::FilesystemFactory,
    prefixes: &[String],
    policy: &RetirementRetryPolicy,
) -> PrefixRetirementOutcome {
    if prefixes.is_empty() {
        return PrefixRetirementOutcome::default();
    }

    let initial: Vec<(String, String)> = prefixes
        .iter()
        .map(|p| (p.clone(), String::new()))
        .collect();
    let remaining = retry_failed_items(
        initial,
        policy,
        |count| {
            debug!(
                pending_prefixes = count,
                "Retrying failed storage prefix retirement"
            );
        },
        |batch| async move {
            let mut next_failed = Vec::new();
            for (prefix, _) in batch {
                if let Err(err) = retire_prefix_once(filesystem_factory, &prefix).await {
                    next_failed.push((prefix, err));
                }
            }
            next_failed
        },
    )
    .await;

    for (prefix, err) in &remaining {
        error!("❌ Failed to delete owned prefix {prefix} after retries: {err}");
    }

    for prefix in prefixes {
        if proximadb_catalog::is_unsafe_root_prefix(prefix) {
            continue;
        }
        let purged = crate::storage::engines::sst::core::purge_warm_tier_prefix(prefix).await;
        if purged > 0 {
            debug!(prefix, purged, "Reclaimed entries from the PAX warm tier");
        }
        #[cfg(feature = "datafusion-integration")]
        crate::datafusion::engine_adapters::table_open_cache::invalidate_prefix(prefix);
    }

    let failed_set: std::collections::HashSet<&str> =
        remaining.iter().map(|(p, _)| p.as_str()).collect();
    let retired = prefixes
        .iter()
        .filter(|p| !failed_set.contains(p.as_str()))
        .cloned()
        .collect();

    PrefixRetirementOutcome {
        retired,
        failed: remaining,
    }
}

/// Retire dropped-table/collection prefixes inside the `bg:drop` `io_trace`
/// billing scope using [`RetirementRetryPolicy::drop_prefix`]. Shared by
/// `CollectionService` and `DdlService` so every drop surface uses one
/// billing-scoped retirement path (ADR-106 D1/D2).
pub async fn retire_dropped_prefixes_scoped(
    filesystem_factory: std::sync::Arc<crate::storage::persistence::filesystem::FilesystemFactory>,
    prefixes: Vec<String>,
    billing_owner: Option<String>,
) -> Vec<String> {
    if prefixes.is_empty() {
        return Vec::new();
    }
    crate::observability::io_trace::with_collection_scope(
        billing_owner.as_deref(),
        "bg:drop",
        async move {
            retire_prefixes_with_retry(
                &filesystem_factory,
                &prefixes,
                &RetirementRetryPolicy::drop_prefix(),
            )
            .await
            .failure_messages()
        },
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::persistence::filesystem::object_store_fs::test_support::over_store;
    use proximadb_storage_filesystem_types::FsResult;
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct FlakyRemoveFs {
        inner: Arc<dyn FileSystem>,
        failures_before_ok: HashMap<String, Arc<AtomicUsize>>,
        not_found_paths: std::collections::HashSet<String>,
        calls: Arc<AtomicUsize>,
    }

    proximadb_storage_filesystem_types::forward_filesystem_impl! {
        impl FileSystem for FlakyRemoveFs => inner;
        forward [
            open_file, sync, move_file, copy, create_dir_all, create_dir, list,
            metadata, exists, delete, append, write, filesystem_type, as_any,
        ];
        {
            async fn remove_dir_all(&self, path: &str) -> FsResult<()> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                if self.not_found_paths.contains(path) {
                    return Err(FilesystemError::NotFound(path.to_string()));
                }
                if let Some(remaining) = self.failures_before_ok.get(path) {
                    let prev = remaining.try_update(Ordering::SeqCst, Ordering::SeqCst, |v| {
                        v.checked_sub(1)
                    });
                    if prev.is_ok() {
                        return Err(FilesystemError::Network("transient 503".into()));
                    }
                }
                Ok(())
            }
            async fn read(&self, path: &str) -> FsResult<Vec<u8>> {
                Err(FilesystemError::NotFound(path.to_string()))
            }
        }
    }

    #[tokio::test]
    async fn retry_failed_items_retries_transient_and_returns_persistent_failures() {
        let policy =
            RetirementRetryPolicy::custom(3, Duration::from_millis(1), Duration::from_millis(5));
        let retry_counts = Arc::new(AtomicUsize::new(0));
        let attempts_a = Arc::new(AtomicUsize::new(0));

        let remaining = retry_failed_items(
            vec!["transient", "persistent"],
            &policy,
            |n| {
                retry_counts.fetch_add(n, Ordering::SeqCst);
            },
            |batch| {
                let attempts_a = Arc::clone(&attempts_a);
                async move {
                    let mut failed = Vec::new();
                    for item in batch {
                        if item == "transient" {
                            if attempts_a.fetch_add(1, Ordering::SeqCst) == 0 {
                                failed.push(item);
                            }
                        } else {
                            failed.push(item);
                        }
                    }
                    failed
                }
            },
        )
        .await;

        assert_eq!(remaining, vec!["persistent"]);
        // Retry 1 saw [transient, persistent] (2), retry 2 saw [persistent] (1) => total 3.
        assert_eq!(retry_counts.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn retire_prefixes_handles_transient_retry_idempotent_not_found_and_persistent_error() {
        let mut factory =
            crate::storage::persistence::filesystem::FilesystemFactory::create_default()
                .await
                .unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let fs = Arc::new(FlakyRemoveFs {
            inner: Arc::new(over_store(Arc::new(object_store::memory::InMemory::new()))),
            failures_before_ok: HashMap::from([
                (
                    "s3://b/transient".to_string(),
                    Arc::new(AtomicUsize::new(1)),
                ),
                ("s3://b/stuck".to_string(), Arc::new(AtomicUsize::new(99))),
            ]),
            not_found_paths: std::collections::HashSet::from(["s3://b/already_gone".to_string()]),
            calls: Arc::clone(&calls),
        });
        factory.register_test_backend("s3", fs);

        let policy =
            RetirementRetryPolicy::custom(3, Duration::from_millis(1), Duration::from_millis(5));
        let outcome = retire_prefixes_with_retry(
            &factory,
            &[
                "s3://b/transient".to_string(),
                "s3://b/already_gone".to_string(),
                "s3://b/stuck".to_string(),
            ],
            &policy,
        )
        .await;

        assert_eq!(
            outcome.retired,
            vec![
                "s3://b/transient".to_string(),
                "s3://b/already_gone".to_string()
            ]
        );
        assert_eq!(outcome.failed.len(), 1);
        assert_eq!(outcome.failed[0].0, "s3://b/stuck");
        assert!(outcome.failed[0].1.contains("transient 503"));
        // Attempt 1: 3 prefixes; Attempt 2: 2 (transient + stuck); Attempt 3: 1 (stuck) => 6 calls.
        assert_eq!(calls.load(Ordering::SeqCst), 6);
    }

    #[test]
    fn sweep_debounce_fires_immediately_then_throttles() {
        let gate = SweepDebounce::new(Duration::from_secs(60));
        assert!(gate.is_due(), "first check fires immediately");
        assert!(!gate.is_due(), "immediate second check is debounced");
    }

    #[test]
    fn backoff_schedule_respects_sst_and_cap() {
        let sst = RetirementRetryPolicy::sst_compaction();
        assert_eq!(sst.backoff_for_retry(0), Duration::from_millis(100));
        assert_eq!(sst.backoff_for_retry(1), Duration::from_millis(300));
        assert_eq!(sst.backoff_for_retry(2), Duration::from_millis(300));
    }

    #[tokio::test]
    async fn retire_prefix_once_refuses_root_only_prefixes() {
        let factory = crate::storage::persistence::filesystem::FilesystemFactory::create_default()
            .await
            .unwrap();
        for unsafe_prefix in [
            "/",
            "s3://bucket",
            "s3://bucket/",
            "file:///",
            "",
            "/tmp/..",
            "file:///tmp/..",
            "s3://bucket/a/..",
        ] {
            let err = retire_prefix_once(&factory, unsafe_prefix)
                .await
                .expect_err("root-only prefix must be refused");
            assert!(err.contains("root-only"), "{unsafe_prefix}: {err}");
        }
    }
}
