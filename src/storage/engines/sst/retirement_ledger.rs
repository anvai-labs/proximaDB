//! TD-COMPACT-13: the durable retirement obligation ledger.
//!
//! Compaction retirement is delete-after-publish; when the delete of an input
//! fails transiently (object-store timeouts, throttling), the superseded file
//! must not silently keep serving. This module records the {output, inputs}
//! obligation in a per-collection sidecar (`retire-pending.json` next to the
//! segments), tracks the pending paths in a process-global set that the query
//! discovery filters against (already-orphaned beds self-heal on the read
//! path at zero extra GETs), and exposes a gauge so un-drained obligations are
//! observable instead of silent.
//!
//! Concurrency: same-collection compaction tasks serialize through the worker
//! follow-up chain, and cross-collection tasks touch different sidecars. A
//! lost sidecar update degrades to an idempotent re-drain (deletes are
//! NotFound-idempotent), never to loss — inputs are only ever deleted after
//! their replacement is published.

use anyhow::{Context, Result};
use proximadb_storage_filesystem_types::{FileOptions, FileSystem, FilesystemError};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::Path;
use std::sync::{Mutex, OnceLock, RwLock};

/// One recorded obligation: `output` was published; `inputs` (the failed
/// deletes) must be retired by the reconciler.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingRetirement {
    pub output: String,
    pub inputs: Vec<String>,
    pub recorded_at: String,
    pub attempts: u32,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub(crate) struct LedgerFile {
    pub(crate) version: u32,
    pub(crate) updated_at: String,
    pub(crate) pending: Vec<PendingRetirement>,
}

/// Process-global set of input URLs whose delete failed and are pending
/// retirement. The query discovery filters these paths so superseded files
/// stop serving the moment an obligation is recorded (and after boot load).
pub(crate) fn global_pending_retirements() -> &'static RwLock<HashSet<String>> {
    static SET: std::sync::OnceLock<RwLock<HashSet<String>>> = std::sync::OnceLock::new();
    SET.get_or_init(|| RwLock::new(HashSet::new()))
}

pub(crate) fn global_known_collection_dirs() -> &'static RwLock<HashSet<String>> {
    static SET: std::sync::OnceLock<RwLock<HashSet<String>>> = std::sync::OnceLock::new();
    SET.get_or_init(|| RwLock::new(HashSet::new()))
}

/// Bounded cross-pod / directory-lock CAS retries for `retire-pending.json`.
const MAX_LEDGER_CAS_ATTEMPTS: usize = 12;

fn ledger_cas_retry_backoff(dir: &str, attempt: usize) -> std::time::Duration {
    use std::hash::{Hash, Hasher};
    let base_ms = 5u64.saturating_mul(1u64 << attempt.min(4));
    let mut h = std::collections::hash_map::DefaultHasher::new();
    dir.hash(&mut h);
    attempt.hash(&mut h);
    let jitter_ms = h.finish() % 5;
    std::time::Duration::from_millis(base_ms + jitter_ms)
}

/// True when `url` targets the local filesystem (bare path or `file://`).
///
/// Checked by URL scheme rather than `fs.filesystem_type() == "local"` so
/// decorators such as `UnifiedCachingFilesystem` (whose `filesystem_type()` is
/// `"UnifiedCaching"`) still use temp+rename atomic replacement on local disk.
fn is_local_url(url: &str) -> bool {
    url.starts_with("file://") || !url.contains("://")
}

/// Register a collection data dir for the reconciler sweep using an explicit
/// [`FileSystem`] (local, S3, Azure Blob, or GCS).
///
/// The FIRST successful registration of a dir in this process loads its sidecar
/// into the pending set. That is the boot path: the set is process memory, so
/// after a restart the obligations recorded by an earlier run would otherwise
/// leave the read-path filter until the reconciler's next drain, and their
/// superseded inputs would serve beside the compacted output meanwhile.
///
/// Transient load failures do NOT mark `dir` as registered so the next call
/// retries instead of permanently poisoning the pod's filter set.
pub(crate) async fn register_collection_dir_with_fs(fs: &dyn FileSystem, dir: &str) {
    let already_registered = global_known_collection_dirs()
        .read()
        .map(|set| set.contains(dir))
        .unwrap_or(false);
    if already_registered {
        return;
    }
    refresh_pending_from_fs(fs, dir).await;
}

/// Reload `retire-pending.json` from `fs` (even if `dir` was already registered)
/// and fold any pending inputs into the process-global filter set. Called on
/// initial registration and whenever a directory LIST observes a
/// `retire-pending.json` sidecar so already-running pods observe obligations
/// written later by peer pods.
pub(crate) async fn refresh_pending_from_fs(fs: &dyn FileSystem, dir: &str) {
    match load_ledger_with_fs(fs, dir).await {
        Ok(ledger) => {
            let inputs: Vec<String> = ledger
                .pending
                .into_iter()
                .flat_map(|entry| entry.inputs)
                .collect();
            if !inputs.is_empty() {
                mark_pending(&inputs);
            }
            if let Ok(mut set) = global_known_collection_dirs().write() {
                set.insert(dir.to_string());
            }
        }
        Err(error) => tracing::error!(
            dir = %dir,
            error = %format!("{error:#}"),
            "retire-pending ledger unreadable: its superseded inputs are NOT \
             filtered from discovery yet (will retry on next discovery/registration)"
        ),
    }
}

/// Convenience wrapper resolving `dir` via the default [`FilesystemFactory`].
#[cfg(test)]
pub(crate) async fn register_collection_dir(dir: &Path) {
    let dir_str = dir.to_string_lossy();
    let Ok(factory) =
        crate::storage::persistence::filesystem::FilesystemFactory::create_default().await
    else {
        return;
    };
    match factory.get_filesystem(&dir_str) {
        Ok(fs) => register_collection_dir_with_fs(fs.as_ref(), &dir_str).await,
        Err(error) => tracing::error!(
            dir = %dir_str,
            error = %error,
            "retire-pending ledger filesystem unavailable at registration"
        ),
    }
}

pub(crate) fn known_collection_dirs() -> Vec<String> {
    global_known_collection_dirs()
        .read()
        .map(|set| set.iter().cloned().collect())
        .unwrap_or_default()
}

/// Mark input paths pending (read-path filter + gauge).
pub(crate) fn mark_pending(inputs: &[String]) {
    if let Ok(mut set) = global_pending_retirements().write() {
        set.extend(inputs.iter().cloned());
    }
    crate::metrics::operational_metrics::PAX_PENDING_RETIREMENTS.set(set_len() as i64);
}

/// Clear drained input paths (read-path filter + gauge).
pub(crate) fn mark_drained(inputs: &[String]) {
    if let Ok(mut set) = global_pending_retirements().write() {
        for input in inputs {
            set.remove(input);
        }
    }
    crate::metrics::operational_metrics::PAX_PENDING_RETIREMENTS.set(set_len() as i64);
}

fn set_len() -> usize {
    global_pending_retirements()
        .read()
        .map(|s| s.len())
        .unwrap_or(0)
}

fn sidecar_url(collection_data_dir: &str) -> String {
    let trimmed = collection_data_dir.trim_end_matches('/');
    if trimmed.is_empty() {
        "retire-pending.json".to_string()
    } else {
        format!("{trimmed}/retire-pending.json")
    }
}

fn now_iso() -> String {
    // RFC3339-ish UTC stamp without pulling chrono formatting policy here; the
    // field is advisory (ordering/attribution), attempts drives logic.
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("{secs}")
}

/// Record failed input deletes as a durable obligation through `fs`. Inputs are
/// added to the pending set before the sidecar write so the read-path filter
/// engages even if the write subsequently fails (the caller then fails loudly).
///
/// When `fs` supports conditional replacement (`compare_exchange`), concurrent
/// cross-pod writers reload, merge, and CAS so no pod's obligations are lost.
pub(crate) async fn record_pending_with_fs(
    fs: &dyn FileSystem,
    collection_data_dir: &str,
    output: &str,
    failed_inputs: &[String],
) -> Result<()> {
    let _ledger_guard = ledger_lock().await;
    mark_pending(failed_inputs);
    crate::metrics::operational_metrics::PAX_RETIREMENT_RECORD_TOTAL.inc();
    let new_entry = PendingRetirement {
        output: output.to_string(),
        inputs: failed_inputs.to_vec(),
        recorded_at: now_iso(),
        attempts: 0,
    };
    update_ledger_with_fs(fs, collection_data_dir, |ledger| {
        ledger.pending.push(new_entry.clone());
    })
    .await
}

/// Convenience wrapper resolving `collection_data_dir` via the default
/// [`FilesystemFactory`].
#[cfg(test)]
pub(crate) async fn record_pending(
    collection_data_dir: &Path,
    output: &Path,
    failed_inputs: &[String],
) -> Result<()> {
    let dir_str = collection_data_dir.to_string_lossy();
    let output_str = output.to_string_lossy();
    let factory =
        crate::storage::persistence::filesystem::FilesystemFactory::create_default().await?;
    let fs = factory
        .get_filesystem(&dir_str)
        .with_context(|| format!("resolve filesystem for retire-pending ledger {dir_str}"))?;
    record_pending_with_fs(fs.as_ref(), &dir_str, &output_str, failed_inputs).await
}

/// Load the sidecar's pending obligations along with its raw serialized bytes
/// (for CAS `expected` matching). A missing object/file is an empty ledger with
/// `None` bytes; anything else that is not a clean parse is an error.
///
/// Fail closed: reading an unreadable or corrupt sidecar as empty let the next
/// `record_pending` write a fresh ledger over it, silently discarding every
/// obligation it held — and with them the only record that those superseded
/// inputs must stop serving and be deleted.
async fn load_ledger_raw_with_fs(
    fs: &dyn FileSystem,
    collection_data_dir: &str,
) -> Result<(LedgerFile, Option<Vec<u8>>)> {
    let url = sidecar_url(collection_data_dir);
    match fs.read(&url).await {
        Ok(bytes) => {
            let parsed = serde_json::from_slice(&bytes)
                .with_context(|| format!("parse retire-pending ledger {url}"))?;
            Ok((parsed, Some(bytes)))
        }
        Err(FilesystemError::NotFound(_)) => Ok((
            LedgerFile {
                version: 1,
                updated_at: now_iso(),
                pending: Vec::new(),
            },
            None,
        )),
        Err(error) => Err(error).with_context(|| format!("read retire-pending ledger {url}")),
    }
}

/// Load the sidecar's pending obligations via `fs`.
pub(crate) async fn load_ledger_with_fs(
    fs: &dyn FileSystem,
    collection_data_dir: &str,
) -> Result<LedgerFile> {
    let (ledger, _) = load_ledger_raw_with_fs(fs, collection_data_dir).await?;
    Ok(ledger)
}

#[cfg(test)]
pub(crate) async fn load_ledger(collection_data_dir: &Path) -> Result<LedgerFile> {
    let dir_str = collection_data_dir.to_string_lossy();
    let factory =
        crate::storage::persistence::filesystem::FilesystemFactory::create_default().await?;
    let fs = factory
        .get_filesystem(&dir_str)
        .with_context(|| format!("resolve filesystem for retire-pending ledger {dir_str}"))?;
    load_ledger_with_fs(fs.as_ref(), &dir_str).await
}

/// Read-modify-write the sidecar via `compare_exchange` (bounded reload+merge
/// retry loop with exponential backoff) whenever `fs` supports conditional
/// replacement, falling back to `write_atomic` otherwise.
///
/// Callers MUST hold [`ledger_lock`] across the call so same-process workers
/// serialize cleanly.
async fn update_ledger_with_fs(
    fs: &dyn FileSystem,
    collection_data_dir: &str,
    mut mutate: impl FnMut(&mut LedgerFile),
) -> Result<()> {
    let final_url = sidecar_url(collection_data_dir);
    if fs.supports_conditional_replace() {
        for attempt in 0..MAX_LEDGER_CAS_ATTEMPTS {
            let (mut ledger, expected_bytes) =
                load_ledger_raw_with_fs(fs, collection_data_dir).await?;
            mutate(&mut ledger);
            ledger.updated_at = now_iso();
            let data =
                serde_json::to_vec_pretty(&ledger).context("serialize retire-pending ledger")?;
            let swapped = fs
                .compare_exchange(&final_url, expected_bytes.as_deref(), &data, &[])
                .await
                .with_context(|| format!("compare_exchange retire-pending ledger {final_url}"))?;
            if swapped {
                return Ok(());
            }
            if attempt + 1 < MAX_LEDGER_CAS_ATTEMPTS {
                tokio::time::sleep(ledger_cas_retry_backoff(collection_data_dir, attempt)).await;
            }
        }
        anyhow::bail!(
            "retire-pending ledger CAS conflict persisted after {MAX_LEDGER_CAS_ATTEMPTS} attempts for {final_url}"
        );
    }

    let mut ledger = load_ledger_with_fs(fs, collection_data_dir).await?;
    mutate(&mut ledger);
    write_ledger_with_fs(fs, collection_data_dir, &ledger).await
}

async fn write_ledger_with_fs(
    fs: &dyn FileSystem,
    collection_data_dir: &str,
    ledger: &LedgerFile,
) -> Result<()> {
    let mut ledger = ledger.clone();
    ledger.updated_at = now_iso();
    let data = serde_json::to_vec_pretty(&ledger).context("serialize retire-pending ledger")?;
    let final_url = sidecar_url(collection_data_dir);
    // Atomic replace: local paths (even behind CachingFileSystem decorators)
    // write to a sibling `.tmp` file and rename so a crash mid-write cannot
    // truncate the obligation record. Cloud object stores commit single PUTs
    // atomically without extra temp-copy-delete round trips.
    let temp_path = if is_local_url(&final_url) {
        Some(format!("{final_url}.tmp"))
    } else {
        None
    };
    let options = FileOptions {
        create_dirs: true,
        overwrite: true,
        temp_path,
        ..Default::default()
    };
    fs.write_atomic(&final_url, &data, Some(options))
        .await
        .with_context(|| format!("write retire-pending ledger {final_url}"))?;
    Ok(())
}

/// Process-wide mutual exclusion for ledger read-modify-write sequences.
/// Async mutex: the drain holds it across `.await`ing delete attempts (the
/// guard is Send, so the worker futures stay Send).
pub(crate) async fn ledger_lock() -> tokio::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::OnceLock<tokio::sync::Mutex<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
        .lock()
        .await
}

/// Apply the outcome of a drain pass via CAS reload+merge: removes ONLY the
/// inputs actually drained by this pass (preserving any obligations recorded
/// concurrently by peer pods), increments `attempts` for entries whose inputs
/// failed in this pass, and updates the pending gauge.
pub(crate) async fn apply_drain_results_with_fs(
    fs: &dyn FileSystem,
    collection_data_dir: &str,
    drained_inputs: &HashSet<String>,
    still_failed_inputs: &HashSet<String>,
) -> Result<()> {
    update_ledger_with_fs(fs, collection_data_dir, |ledger| {
        for entry in &mut ledger.pending {
            let had_failed = entry.inputs.iter().any(|p| still_failed_inputs.contains(p));
            let had_drained = entry.inputs.iter().any(|p| drained_inputs.contains(p));
            if had_drained {
                entry.inputs.retain(|p| !drained_inputs.contains(p));
            }
            if had_failed {
                entry.attempts = entry.attempts.saturating_add(1);
            }
        }
        ledger.pending.retain(|entry| !entry.inputs.is_empty());
    })
    .await?;
    crate::metrics::operational_metrics::PAX_PENDING_RETIREMENTS.set(set_len() as i64);
    Ok(())
}

/// Reconciler sweep debounce (30s): the worker calls `sweep_due` after every
/// task; only an elapsed debounce actually runs a sweep.
pub(crate) fn sweep_due() -> bool {
    static LAST: OnceLock<Mutex<std::time::Instant>> = OnceLock::new();
    let last = LAST.get_or_init(|| {
        Mutex::new(std::time::Instant::now() - std::time::Duration::from_secs(3600))
    });
    let Ok(mut last) = last.lock() else {
        return false;
    };
    if last.elapsed() >= std::time::Duration::from_secs(30) {
        *last = std::time::Instant::now();
        true
    } else {
        false
    }
}

/// Pending URLs plus unambiguous aliases returned by local LIST.
///
/// Keep the durable obligations and the global set in their original spelling:
/// draining must still remove those exact entries. Explicit `file://` paths are
/// CWD-relative, independent of a configured local root. Bare relative paths
/// may instead be root-relative, so a factory-free snapshot must not guess.
pub(crate) fn pending_paths() -> HashSet<String> {
    let mut pending = global_pending_retirements()
        .read()
        .map(|s| s.clone())
        .unwrap_or_default();
    let aliases: Vec<String> = pending
        .iter()
        .filter(|path| {
            path.starts_with("file://") || (!path.contains("://") && Path::new(path).is_absolute())
        })
        .filter_map(|path| {
            let local =
                crate::storage::persistence::filesystem::FilesystemFactory::resolve_path(path)
                    .ok()?;
            if local.is_empty() {
                return None;
            }
            // Match LocalFileSystem::list without canonicalizing symlinks or
            // rewriting cloud keys. The file may already have been deleted.
            let absolute = std::path::absolute(local).ok()?;
            Some(format!("file://{}", absolute.display()))
        })
        .collect();
    pending.extend(aliases);
    pending
}

#[cfg(test)]
mod tests {
    use super::*;

    /// TD-COMPACT-13 T4a: record → load → drain → cleared, and a lost update
    /// degrades to idempotent re-drain (deletes are NotFound-idempotent).
    #[tokio::test]
    async fn ledger_round_trip_records_and_clears() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();

        assert!(
            load_ledger(&data_dir).await.unwrap().pending.is_empty(),
            "missing = empty"
        );

        record_pending(
            &data_dir,
            Path::new("s3://b/coll/L3_x.pax"),
            &["s3://b/coll/L2_a.pax".into(), "s3://b/coll/L2_b.pax".into()],
        )
        .await
        .unwrap();
        let loaded = load_ledger(&data_dir).await.unwrap();
        assert_eq!(loaded.pending.len(), 1);
        assert_eq!(loaded.pending[0].inputs.len(), 2);
        assert_eq!(loaded.pending[0].output, "s3://b/coll/L3_x.pax");

        // Second record APPENDS (distinct obligations accumulate).
        record_pending(
            &data_dir,
            Path::new("s3://b/coll/L2_y.pax"),
            &["s3://b/coll/L1_c.pax".into()],
        )
        .await
        .unwrap();
        assert_eq!(load_ledger(&data_dir).await.unwrap().pending.len(), 2);
    }

    /// A corrupt sidecar is an error, never an empty ledger — and recording a
    /// new obligation must not overwrite it (that would discard every
    /// obligation it held).
    #[tokio::test]
    async fn a_corrupt_ledger_fails_closed_and_is_not_overwritten() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();
        let sidecar = data_dir.join("retire-pending.json");
        std::fs::write(&sidecar, b"{ not json").unwrap();

        assert!(load_ledger(&data_dir).await.is_err(), "corrupt = error");
        assert!(
            record_pending(
                &data_dir,
                Path::new("s3://b/coll/L3_x.pax"),
                &["s3://b/coll/L2_a.pax".into()],
            )
            .await
            .is_err(),
            "recording onto a corrupt ledger must fail loudly"
        );
        assert_eq!(
            std::fs::read(&sidecar).unwrap(),
            b"{ not json",
            "the corrupt sidecar must be left for repair, not replaced"
        );
    }

    /// After a restart the pending set is empty; the first registration of a
    /// dir reloads its sidecar so superseded inputs are filtered again before
    /// the reconciler drains them.
    #[tokio::test]
    async fn first_registration_reloads_recorded_obligations_into_the_filter() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        std::fs::create_dir_all(&data_dir).unwrap();
        let input = format!("probe-{}-boot-reload.pax", std::process::id());
        // Write the sidecar as an earlier process would have left it.
        let ledger = LedgerFile {
            version: 1,
            updated_at: now_iso(),
            pending: vec![PendingRetirement {
                output: "s3://b/coll/L3_x.pax".into(),
                inputs: vec![input.clone()],
                recorded_at: now_iso(),
                attempts: 0,
            }],
        };
        let factory = crate::storage::persistence::filesystem::FilesystemFactory::create_default()
            .await
            .unwrap();
        let dir_str = data_dir.to_string_lossy();
        let fs = factory.get_filesystem(&dir_str).unwrap();
        write_ledger_with_fs(fs.as_ref(), &dir_str, &ledger)
            .await
            .unwrap();
        assert!(
            !pending_paths().contains(&input),
            "a fresh process starts empty"
        );

        register_collection_dir(&data_dir).await;
        assert!(
            pending_paths().contains(&input),
            "registration must reload the recorded obligation into the filter"
        );
        mark_drained(&[input]);
    }

    /// Multi-pod cloud object storage: ledger round-trips entirely through the
    /// `FileSystem` trait (zero local `std::fs` touches) so obligations written
    /// by one pod are visible to every other pod reading the shared bucket.
    #[tokio::test]
    async fn object_store_ledger_round_trips_without_local_fs() {
        let store =
            crate::storage::persistence::filesystem::test_object_store::TestObjectStore::new();
        let collection_url = format!(
            "s3://shared-bucket/data/tenant-a/ns-1/coll-{}",
            std::process::id()
        );
        let input_a = format!("{collection_url}/L1_superseded_a.pax");
        let input_b = format!("{collection_url}/L1_superseded_b.pax");
        let output = format!("{collection_url}/L2_merged.pax");

        // Missing sidecar in object storage loads as empty ledger.
        let initial = load_ledger_with_fs(store.as_ref(), &collection_url)
            .await
            .unwrap();
        assert!(initial.pending.is_empty());

        // Pod A records pending retirements to shared object storage.
        record_pending_with_fs(
            store.as_ref(),
            &collection_url,
            &output,
            &[input_a.clone(), input_b.clone()],
        )
        .await
        .unwrap();

        let sidecar_key = sidecar_url(&collection_url);
        assert!(
            store.exists(&sidecar_key).await.unwrap(),
            "retire-pending.json must be persisted in object storage, not local disk"
        );

        // Simulate Pod B starting fresh (empty in-memory pending set) and
        // registering the collection directory from shared object storage.
        mark_drained(&[input_a.clone(), input_b.clone()]);
        assert!(!pending_paths().contains(&input_a));

        register_collection_dir_with_fs(store.as_ref(), &collection_url).await;
        assert!(
            pending_paths().contains(&input_a) && pending_paths().contains(&input_b),
            "Pod B registration must reload obligations from object storage"
        );

        // Drain clears obligations and writes empty ledger back to object storage.
        let ledger = load_ledger_with_fs(store.as_ref(), &collection_url)
            .await
            .unwrap();
        assert_eq!(ledger.pending.len(), 1);
        let drained_set: HashSet<String> = [input_a.clone(), input_b.clone()].into_iter().collect();
        mark_drained(&[input_a.clone(), input_b.clone()]);
        apply_drain_results_with_fs(
            store.as_ref(),
            &collection_url,
            &drained_set,
            &HashSet::new(),
        )
        .await
        .unwrap();

        let drained = load_ledger_with_fs(store.as_ref(), &collection_url)
            .await
            .unwrap();
        assert!(drained.pending.is_empty());
    }

    /// Cross-pod CAS merge: Pod A drains `[old]` while Pod B concurrently
    /// records `[new]` into the shared CAS-backed ledger. Pod A's drain must
    /// remove ONLY `[old]` and preserve `[new]` (zero lost obligations).
    #[tokio::test]
    async fn concurrent_drain_and_record_preserves_new_obligation_via_cas() {
        use async_trait::async_trait;
        use proximadb_storage_filesystem_types::{
            DirEntry, FilesystemFile, FsFileMetadata, FsResult,
        };
        use std::collections::HashMap;
        use std::sync::atomic::{AtomicBool, Ordering};

        #[derive(Debug, Default)]
        struct CasMemFs {
            files: Mutex<HashMap<String, Vec<u8>>>,
            fail_next_read: AtomicBool,
        }

        #[async_trait]
        impl FileSystem for CasMemFs {
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
            async fn read(&self, path: &str) -> FsResult<Vec<u8>> {
                if self.fail_next_read.swap(false, Ordering::SeqCst) {
                    return Err(FilesystemError::Network("transient read timeout".into()));
                }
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
                "cas-mem"
            }
            async fn sync(&self) -> FsResult<()> {
                Ok(())
            }
            async fn open_file(
                &self,
                _path: &str,
                _create: bool,
            ) -> FsResult<Box<dyn FilesystemFile>> {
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
                    return Ok(false);
                }
                files.insert(path.to_string(), replacement.to_vec());
                Ok(true)
            }
        }

        let fs = CasMemFs::default();
        let dir = format!(
            "s3://shared-bucket/data/t/ns/cas-coll-{}",
            std::process::id()
        );
        let old_input = format!("{dir}/L1_old.pax");
        let new_input = format!("{dir}/L1_new.pax");

        // 1. Seed `[old]` in the shared ledger.
        record_pending_with_fs(
            &fs,
            &dir,
            &format!("{dir}/L2_out_a.pax"),
            std::slice::from_ref(&old_input),
        )
        .await
        .unwrap();

        // 2. Pod A starts draining `[old]`: loads snapshot containing `[old]`.
        let snapshot = load_ledger_with_fs(&fs, &dir).await.unwrap();
        assert_eq!(snapshot.pending.len(), 1);

        // 3. Before Pod A persists its drain result, Pod B records `[new]`!
        record_pending_with_fs(
            &fs,
            &dir,
            &format!("{dir}/L2_out_b.pax"),
            std::slice::from_ref(&new_input),
        )
        .await
        .unwrap();

        // 4. Pod A finishes deleting `[old]` and applies its drain result.
        let drained: HashSet<String> = [old_input.clone()].into_iter().collect();
        apply_drain_results_with_fs(&fs, &dir, &drained, &HashSet::new())
            .await
            .unwrap();

        // `[old]` is gone, `[new]` is preserved!
        let final_ledger = load_ledger_with_fs(&fs, &dir).await.unwrap();
        let remaining: Vec<String> = final_ledger
            .pending
            .into_iter()
            .flat_map(|e| e.inputs)
            .collect();
        assert_eq!(
            remaining,
            vec![new_input.clone()],
            "concurrent drain of [old] must NOT clobber Pod B's newly recorded [new]"
        );

        // 5. Transient registration error must NOT permanently poison the dir:
        //    first attempt fails on injected read error; second attempt succeeds
        //    and loads `[new]` into the filter set.
        let retry_dir = format!(
            "s3://shared-bucket/data/t/ns/retry-coll-{}",
            std::process::id()
        );
        let retry_input = format!("{retry_dir}/L1_retry.pax");
        record_pending_with_fs(
            &fs,
            &retry_dir,
            &format!("{retry_dir}/L2_retry.pax"),
            std::slice::from_ref(&retry_input),
        )
        .await
        .unwrap();
        mark_drained(&[old_input, new_input, retry_input.clone()]);

        fs.fail_next_read.store(true, Ordering::SeqCst);
        register_collection_dir_with_fs(&fs, &retry_dir).await;
        assert!(
            !pending_paths().contains(&retry_input),
            "transient read failure could not load the obligation"
        );
        // Retry must succeed (dir was NOT permanently marked registered on error).
        register_collection_dir_with_fs(&fs, &retry_dir).await;
        assert!(
            pending_paths().contains(&retry_input),
            "subsequent registration must retry and load the obligation"
        );
        mark_drained(&[retry_input]);
    }

    /// TD-COMPACT-13 T4b: pending-set mark/drain updates the filter set.
    #[test]
    fn pending_set_marks_and_drains() {
        let before = pending_paths();
        let probe = format!("probe-{}-orphan.pax", std::process::id());
        mark_pending(&[probe.clone()]);
        assert!(pending_paths().contains(&probe));
        mark_drained(&[probe.clone()]);
        assert!(!pending_paths().contains(&probe), "drained must clear");
        let _ = before;
    }

    #[test]
    fn pending_snapshot_adds_only_unambiguous_local_aliases() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let absolute = dir.path().join("retired.pax").display().to_string();
        let relative = format!("ledger-probe-{}/retired.pax", std::process::id());
        let explicit = format!("file://./{relative}");
        let cloud = format!("s3://bucket//{relative}");
        let inputs = vec![
            absolute.clone(),
            relative.clone(),
            explicit.clone(),
            cloud.clone(),
        ];
        mark_pending(&inputs);
        let snapshot = pending_paths();
        let explicit_alias = format!("file://{}", std::path::absolute(&relative)?.display());
        assert!(snapshot.contains(&format!("file://{absolute}")));
        assert!(snapshot.contains(&explicit_alias));
        assert!(snapshot.contains(&cloud));
        assert!(!snapshot.contains(&cloud.replace("bucket//", "bucket/")));
        assert!(inputs.iter().all(|input| snapshot.contains(input)));
        mark_drained(&inputs);
        assert!(!pending_paths().contains(&explicit_alias));

        // The same bare reference alone must not imply a CWD binding: it
        // could belong to a different LocalConfig.root_dir.
        mark_pending(std::slice::from_ref(&relative));
        assert!(!pending_paths().contains(&explicit_alias));
        mark_drained(&[relative]);
        Ok(())
    }
}
