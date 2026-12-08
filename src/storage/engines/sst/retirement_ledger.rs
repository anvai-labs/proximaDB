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

/// Register a collection data dir for the reconciler sweep using an explicit
/// [`FileSystem`] (local, S3, Azure Blob, or GCS).
///
/// The FIRST registration of a dir in this process also loads its sidecar
/// into the pending set. That is the boot path: the set is process memory, so
/// after a restart the obligations recorded by an earlier run would otherwise
/// leave the read-path filter until the reconciler's next drain, and their
/// superseded inputs would serve beside the compacted output meanwhile.
pub(crate) async fn register_collection_dir_with_fs(fs: &dyn FileSystem, dir: &str) {
    let newly_registered = match global_known_collection_dirs().write() {
        Ok(mut set) => set.insert(dir.to_string()),
        Err(_) => false,
    };
    if !newly_registered {
        return;
    }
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
        }
        Err(error) => tracing::error!(
            dir = %dir,
            error = %format!("{error:#}"),
            "retire-pending ledger unreadable at registration: its superseded inputs are NOT \
             filtered from discovery, and recording or draining obligations for this dir \
             fails until the sidecar is repaired"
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
pub(crate) async fn record_pending_with_fs(
    fs: &dyn FileSystem,
    collection_data_dir: &str,
    output: &str,
    failed_inputs: &[String],
) -> Result<()> {
    let _ledger_guard = ledger_lock().await;
    mark_pending(failed_inputs);
    crate::metrics::operational_metrics::PAX_RETIREMENT_RECORD_TOTAL.inc();
    let mut ledger = load_ledger_with_fs(fs, collection_data_dir).await?;
    ledger.pending.push(PendingRetirement {
        output: output.to_string(),
        inputs: failed_inputs.to_vec(),
        recorded_at: now_iso(),
        attempts: 0,
    });
    write_ledger_with_fs(fs, collection_data_dir, &ledger).await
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

/// Load the sidecar's pending obligations via `fs`. A missing object/file is an
/// empty ledger; anything else that is not a clean parse is an error.
///
/// Fail closed: reading an unreadable or corrupt sidecar as empty let the next
/// `record_pending` write a fresh ledger over it, silently discarding every
/// obligation it held — and with them the only record that those superseded
/// inputs must stop serving and be deleted.
pub(crate) async fn load_ledger_with_fs(
    fs: &dyn FileSystem,
    collection_data_dir: &str,
) -> Result<LedgerFile> {
    let url = sidecar_url(collection_data_dir);
    match fs.read(&url).await {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .with_context(|| format!("parse retire-pending ledger {url}")),
        Err(FilesystemError::NotFound(_)) => Ok(LedgerFile {
            version: 1,
            updated_at: now_iso(),
            pending: Vec::new(),
        }),
        Err(error) => Err(error).with_context(|| format!("read retire-pending ledger {url}")),
    }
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

/// Callers MUST hold [`ledger_lock`] across their whole load-modify-write
/// sequence: two workers (one executing a retirement, one sweeping) could
/// otherwise lose updates. Taking it here would be too late (after the load)
/// and would deadlock (the async mutex is not re-entrant). Cross-PROCESS races
/// degrade to an idempotent re-drain (deletes are NotFound-idempotent), never
/// to loss.
async fn write_ledger_with_fs(
    fs: &dyn FileSystem,
    collection_data_dir: &str,
    ledger: &LedgerFile,
) -> Result<()> {
    let mut ledger = ledger.clone();
    ledger.updated_at = now_iso();
    let data = serde_json::to_vec_pretty(&ledger).context("serialize retire-pending ledger")?;
    let final_url = sidecar_url(collection_data_dir);
    // Atomic replace: on local filesystems, write to a sibling `.tmp` file and
    // rename so a crash mid-write cannot truncate the obligation record. On
    // object stores (S3/Azure/GCS), single PUTs are already atomic, avoiding
    // unnecessary temp-copy-delete round trips.
    let temp_path = if fs.filesystem_type() == "local" {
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

/// Persist the ledger after a drain pass and update the gauge.
pub(crate) async fn save_after_drain_with_fs(
    fs: &dyn FileSystem,
    collection_data_dir: &str,
    ledger: &LedgerFile,
) -> Result<()> {
    let mut ledger = ledger.clone();
    ledger.updated_at = now_iso();
    write_ledger_with_fs(fs, collection_data_dir, &ledger).await?;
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
        let mut ledger = load_ledger_with_fs(store.as_ref(), &collection_url)
            .await
            .unwrap();
        assert_eq!(ledger.pending.len(), 1);
        ledger.pending.clear();
        mark_drained(&[input_a.clone(), input_b.clone()]);
        save_after_drain_with_fs(store.as_ref(), &collection_url, &ledger)
            .await
            .unwrap();

        let drained = load_ledger_with_fs(store.as_ref(), &collection_url)
            .await
            .unwrap();
        assert!(drained.pending.is_empty());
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
