// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0

use crate::metrics::provider_meter::IoTraceProviderMeterSink;
use proximadb_io_trace::io_trace::{IoTrace, ScopeOwner};
use proximadb_object_store::provider_meter::ProviderMeterSink;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::Result;
use proximadb_storage_filesystem_types::{
    DirEntry, FileOptions, FilesystemError, FsResult, forward_filesystem_impl,
};

use super::BatchId;
use super::manifest::{
    GlobalManifestEntry, GlobalManifestService, GlobalManifestServiceConfig, WalEntryStatus,
    global_checkpoint_url, manifest_segment_url,
};
use super::serialization::SerializationFormat;
use crate::storage::persistence::filesystem::{
    FilesystemFactory, test_object_store::TestObjectStore,
};
use proximadb_storage_filesystem_types::FileSystem;

const WAL: &str = "s3://manifest-contract/wal";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fault {
    Head,
    List,
    Read,
    BeforeWrite,
    AfterWrite,
    Sync,
}

#[derive(Debug)]
pub(super) struct ManifestTestStore {
    inner: Arc<TestObjectStore>,
    fault: Mutex<Option<(Fault, Option<String>)>>,
    reverse_listing: AtomicBool,
}

impl ManifestTestStore {
    pub(super) fn fail_once(&self, operation: Fault, path: &str) {
        *self.fault.lock().expect("fault lock") = Some((operation, Some(path.to_string())));
    }

    fn interrupt_next_write(&self, operation: Fault) {
        *self.fault.lock().expect("fault lock") = Some((operation, None));
    }

    pub(super) fn assert_fault_delivered(&self) {
        assert!(
            self.fault.lock().expect("fault lock").is_none(),
            "the requested fault never reached the backend"
        );
    }

    fn check(&self, operation: Fault, path: &str) -> FsResult<()> {
        let mut armed = self.fault.lock().expect("fault lock");
        if armed.as_ref().is_some_and(|(op, key)| {
            *op == operation && key.as_deref().is_none_or(|key| key == path)
        }) {
            *armed = None;
            return Err(FilesystemError::Network(format!(
                "injected {operation:?} failure at {path}"
            )));
        }
        Ok(())
    }
}

forward_filesystem_impl! {
    impl FileSystem for ManifestTestStore => inner;
    forward [
        as_any, filesystem_type, metadata, append, delete, create_dir, create_dir_all,
        sync, sync_data, open_file,
    ];
    {
        async fn sync_file(&self, path: &str) -> FsResult<()> {
            self.check(Fault::Sync, path)?;
            self.inner.sync_file(path).await
        }

        async fn exists(&self, path: &str) -> FsResult<bool> {
            self.check(Fault::Head, path)?;
            self.inner.exists(path).await
        }

        async fn list(&self, path: &str) -> FsResult<Vec<DirEntry>> {
            self.check(Fault::List, path)?;
            let mut entries = self.inner.list(path).await?;
            if self.reverse_listing.load(Ordering::SeqCst) {
                entries.reverse();
            }
            Ok(entries)
        }

        async fn read(&self, path: &str) -> FsResult<Vec<u8>> {
            self.check(Fault::Read, path)?;
            self.inner.read(path).await
        }

        async fn write(&self, path: &str, bytes: &[u8], opts: Option<FileOptions>) -> FsResult<()> {
            self.check(Fault::BeforeWrite, path)?;
            self.inner.write(path, bytes, opts).await?;
            self.check(Fault::AfterWrite, path)
        }

        async fn write_atomic(
            &self,
            path: &str,
            bytes: &[u8],
            opts: Option<FileOptions>,
        ) -> FsResult<()> {
            // This in-memory store publishes a whole object in one step.
            self.write(path, bytes, opts).await
        }

        async fn write_if_absent(
            &self,
            path: &str,
            bytes: &[u8],
            opts: Option<FileOptions>,
        ) -> FsResult<()> {
            self.check(Fault::BeforeWrite, path)?;
            self.inner.write_if_absent(path, bytes, opts).await?;
            self.check(Fault::AfterWrite, path)
        }
    }
}

/// A door in front of a store for the frames of a log (TD-WAL-9). It counts each flush, holds
/// the next one at the door until the test opens it, and can make that one fail when the test
/// asks. It keeps what came to it, in order, so a test can tell what went first.
///
/// A flush of frames is an append, or a write of a segment that is not empty. The empty file a
/// segment starts as is not one.
#[derive(Debug)]
pub(crate) struct FlushDoor {
    owners: Mutex<Vec<Option<ScopeOwner>>>,
    inner: Arc<dyn FileSystem>,
    /// The flushes that began.
    flushes: AtomicUsize,
    door: Mutex<Shut>,
    /// Tells the test that a flush arrived at the door.
    arrivals: tokio::sync::watch::Sender<u64>,

    /// What came to the door, in order: `flush` for a flush of frames, `list` for a listing.
    events: Mutex<Vec<&'static str>>,
}

#[derive(Debug, Default)]
struct Shut {
    /// The next flush to arrive waits at the door.
    shut: bool,
    /// The flush that waits at the door now. A flush begins only when the one before it has
    /// ended, so there is never a second one.
    waiting: Option<Waiting>,
}

#[derive(Debug, Default)]
struct Waiting {
    /// The test opened the door.
    open: bool,
    /// The test asked that this flush fail.
    fails: bool,
}

impl FlushDoor {
    pub(crate) fn new(inner: Arc<dyn FileSystem>) -> Arc<Self> {
        Arc::new(Self {
            owners: Mutex::default(),
            inner,
            flushes: AtomicUsize::new(0),
            door: Mutex::default(),
            arrivals: tokio::sync::watch::channel(0).0,
            events: Mutex::default(),
        })
    }

    /// The next flush to arrive waits at the door until [`Self::open`].
    pub(crate) fn shut(&self) {
        self.door.lock().expect("door").shut = true;
    }

    /// Waits until a flush waits at the door.
    pub(crate) async fn held(&self) {
        let mut arrivals = self.arrivals.subscribe();
        loop {
            if self.door.lock().expect("door").waiting.is_some() {
                return;
            }
            if arrivals.changed().await.is_err() {
                return;
            }
        }
    }

    /// The flush that waits at the door fails when it goes through.
    pub(super) fn fail_the_waiting(&self) {
        let mut door = self.door.lock().expect("door");
        let waiting = door.waiting.as_mut().expect("no flush waits at the door");
        waiting.fails = true;
    }

    /// Let the flush that waits at the door through.
    pub(crate) fn open(&self) {
        let mut door = self.door.lock().expect("door");
        if let Some(waiting) = &mut door.waiting {
            waiting.open = true;
        }
        drop(door);
        self.arrivals.send_modify(|arrivals| *arrivals += 1);
    }

    /// The flushes that began.
    /// Whom the provider meter would charge for each flush, in the order of the flushes.
    pub(crate) fn owners(&self) -> Vec<Option<ScopeOwner>> {
        self.owners.lock().expect("owners").clone()
    }

    /// A factory whose `file` backend is the disk of `wal` behind a door, and the door.
    pub(crate) async fn over_disk(
        wal: &str,
    ) -> anyhow::Result<(Arc<FilesystemFactory>, Arc<FlushDoor>)> {
        let mut filesystem = FilesystemFactory::create(Default::default()).await?;
        let door = FlushDoor::new(filesystem.get_filesystem(wal)?);
        filesystem.register_test_backend("file", door.clone());
        Ok((Arc::new(filesystem), door))
    }

    pub(crate) fn flushes(&self) -> usize {
        self.flushes.load(Ordering::SeqCst)
    }

    /// What came to the door, in order.
    pub(super) fn events(&self) -> Vec<&'static str> {
        self.events.lock().expect("events").clone()
    }

    /// A flush began. Whether it waits at the door, where the test is told so.
    fn stop_at_the_door(&self) -> bool {
        let mut door = self.door.lock().expect("door");
        if !std::mem::take(&mut door.shut) {
            return false;
        }
        door.waiting = Some(Waiting::default());
        drop(door);
        self.arrivals.send_modify(|arrivals| *arrivals += 1);
        true
    }

    /// Whether the flush at the door may go through.
    fn opened(&self) -> bool {
        self.door
            .lock()
            .expect("door")
            .waiting
            .as_ref()
            .is_none_or(|waiting| waiting.open)
    }

    async fn arrive(&self) -> FsResult<()> {
        let charged = IoTraceProviderMeterSink
            .capture()
            .and_then(|owner| owner.downcast::<IoTrace>())
            .and_then(|trace| trace.provider_owner().cloned());
        self.owners.lock().expect("owners").push(charged);
        self.flushes.fetch_add(1, Ordering::SeqCst);
        self.events.lock().expect("events").push("flush");
        if !self.stop_at_the_door() {
            return Ok(());
        }
        let mut arrivals = self.arrivals.subscribe();
        while !self.opened() {
            if arrivals.changed().await.is_err() {
                return Err(FilesystemError::Network(
                    "the door of the log went away".to_string(),
                ));
            }
        }
        let fails = {
            let mut door = self.door.lock().expect("door");
            door.waiting.take().is_some_and(|waiting| waiting.fails)
        };
        if fails {
            return Err(FilesystemError::Network(
                "the flush that waited at the door failed".to_string(),
            ));
        }
        Ok(())
    }
}

forward_filesystem_impl! {
    impl FileSystem for FlushDoor => inner;
    forward [
        as_any, filesystem_type, supports_mmap, range_coalesce_policy, read, read_range,
        read_ranges, get_mmap, supports_bounded_local_file_write, supports_append,
        supports_conditional_replace, exists, metadata, publish_immutable_file,
        write_local_file, write_if_absent, compare_exchange, delete, create_dir, create_dir_all,
        remove_dir_all, copy, copy_with_options, move_file, sync, sync_file, sync_data, open_file,
    ];
    {
        async fn list(&self, path: &str) -> FsResult<Vec<DirEntry>> {
            self.events.lock().expect("events").push("list");
            self.inner.list(path).await
        }

        async fn write(&self, path: &str, bytes: &[u8], opts: Option<FileOptions>) -> FsResult<()> {
            if !bytes.is_empty() {
                self.arrive().await?;
            }
            self.inner.write(path, bytes, opts).await
        }

        async fn append(&self, path: &str, bytes: &[u8]) -> FsResult<()> {
            self.arrive().await?;
            self.inner.append(path, bytes).await
        }
    }
}

pub(super) struct Fixture {
    pub(super) store: Arc<ManifestTestStore>,
    pub(super) filesystem: Arc<FilesystemFactory>,
}

impl Fixture {
    pub(super) async fn new() -> Result<Self> {
        let store = Arc::new(ManifestTestStore {
            inner: TestObjectStore::new(),
            fault: Mutex::default(),
            reverse_listing: AtomicBool::default(),
        });
        let mut filesystem = FilesystemFactory::create(Default::default()).await?;
        filesystem.register_test_backend("s3", store.clone());
        Ok(Self {
            store,
            filesystem: Arc::new(filesystem),
        })
    }

    /// A factory whose `s3` backend is this fixture's store behind a [`FlushDoor`], and the door.
    pub(super) async fn behind_a_door(&self) -> Result<(Arc<FlushDoor>, Arc<FilesystemFactory>)> {
        let door = FlushDoor::new(self.store.clone());
        let mut filesystem = FilesystemFactory::create(Default::default()).await?;
        filesystem.register_test_backend("s3", door.clone());
        Ok((door, Arc::new(filesystem)))
    }

    async fn open(&self) -> Result<Arc<GlobalManifestService>> {
        GlobalManifestService::new(
            GlobalManifestServiceConfig {
                max_batch_size: 1,
                ..Default::default()
            },
            self.filesystem.clone(),
            WAL.to_string(),
        )
        .await
    }

    fn seed(&self, key: &str, entry: &GlobalManifestEntry) -> Result<Vec<u8>> {
        let mut bytes = serde_json::to_vec(entry)?;
        bytes.push(b'\n');
        self.store.inner.put_unrecorded(key, bytes.clone());
        Ok(bytes)
    }
}

pub(super) fn active_entry(lsn: u64) -> GlobalManifestEntry {
    let id = BatchId::new();
    GlobalManifestEntry::new(
        lsn,
        "manifest-contract".into(),
        &id,
        format!("{}.bcwal", id.to_base62()),
        42,
        0,
        SerializationFormat::Bincode,
        1,
        WAL.into(),
    )
}

#[tokio::test]
async fn retry_of_identical_manifest_segment_keeps_the_original_bytes() -> Result<()> {
    let fixture = Fixture::new().await?;
    let manifest = fixture.open().await?;
    let key = manifest_segment_url(WAL, 1, 1);
    let entry = active_entry(1);

    // The original PUT completed after this process took its startup listing.
    let original = fixture.seed(&key, &entry)?;
    manifest.append_sync(entry).await?;

    assert_eq!(fixture.store.inner.object(&key), Some(original));
    Ok(())
}

#[tokio::test]
async fn retry_of_different_manifest_segment_names_conflicting_key() -> Result<()> {
    let fixture = Fixture::new().await?;
    let manifest = fixture.open().await?;
    let key = manifest_segment_url(WAL, 1, 1);

    // Both payloads claim this segment range. Only one is a replay of it, and the other
    // never overwrites it: it is written beside it, and loading merges the two.
    let original = fixture.seed(&key, &active_entry(1))?;
    manifest.append_sync(active_entry(1)).await?;

    assert_eq!(fixture.store.inner.object(&key), Some(original));
    let entries = fixture.open().await?.get_all_entries().await;
    assert_eq!(entries.len(), 2, "{entries:?}");
    Ok(())
}

async fn failed_restart(fault: Fault, key: &str) -> Result<()> {
    let fixture = Fixture::new().await?;
    fixture.seed(&manifest_segment_url(WAL, 1, 1), &active_entry(1))?;
    fixture.store.fail_once(fault, key);

    let error = fixture
        .open()
        .await
        .err()
        .expect("incomplete manifest must stop startup");
    assert!(format!("{error:#}").contains(key), "{error:#}");

    // The very same manifest can be reopened once the transient failure clears.
    assert_eq!(fixture.open().await?.get_all_entries().await.len(), 1);
    Ok(())
}

#[tokio::test]
async fn restart_fails_when_manifest_listing_fails() -> Result<()> {
    failed_restart(Fault::List, WAL).await
}

#[tokio::test]
async fn restart_fails_when_a_listed_manifest_segment_cannot_be_read() -> Result<()> {
    failed_restart(Fault::Read, &manifest_segment_url(WAL, 1, 1)).await
}

#[tokio::test]
async fn restart_fails_when_checkpoint_head_fails() -> Result<()> {
    failed_restart(Fault::Head, &global_checkpoint_url(WAL)).await
}

#[tokio::test]
async fn restart_prefers_flushed_at_equal_lsn_in_both_listing_orders() -> Result<()> {
    let fixture = Fixture::new().await?;
    let mut entry = active_entry(2);
    let early = manifest_segment_url(WAL, 1, 2);
    let late = manifest_segment_url(WAL, 2, 2);
    for (active_key, flushed_key) in [(&early, &late), (&late, &early)] {
        entry.status = WalEntryStatus::Active;
        fixture.seed(active_key, &entry)?;
        entry.status = WalEntryStatus::Flushed;
        fixture.seed(flushed_key, &entry)?;

        for reverse in [false, true] {
            fixture
                .store
                .reverse_listing
                .store(reverse, Ordering::SeqCst);
            let entries = fixture.open().await?.get_all_entries().await;
            assert_eq!(entries.len(), 1);
            assert_eq!(entries[0].global_lsn, entry.global_lsn);
            assert_eq!(entries[0].batch_id, entry.batch_id);
            assert_eq!(entries[0].status, WalEntryStatus::Flushed);
        }
    }
    Ok(())
}

#[tokio::test]
async fn concurrent_flushes_survive_restart_after_retry_of_interrupted_write() -> Result<()> {
    let fixture = Fixture::new().await?;
    let manifest = fixture.open().await?;
    let first = active_entry(1);
    let second = active_entry(2);
    let first_batch = [first.batch_id.clone()];
    let second_batch = [second.batch_id.clone()];
    manifest.append_sync(first).await?;
    manifest.append_sync(second).await?;
    fixture.store.interrupt_next_write(Fault::BeforeWrite);

    let (first_result, second_result) = tokio::join!(
        manifest.mark_flushed(&first_batch),
        manifest.mark_flushed(&second_batch)
    );
    fixture.store.assert_fault_delivered();
    for (result, batch) in [(first_result, &first_batch), (second_result, &second_batch)] {
        if result.is_err() {
            let entries = fixture.open().await?.get_all_entries().await;
            assert_eq!(entries.len(), 2);
            assert!(entries.iter().any(|entry| {
                entry.batch_id == batch[0] && entry.status == WalEntryStatus::Active
            }));
            manifest.mark_flushed(batch).await?;
        }
    }

    let entries = fixture.open().await?.get_all_entries().await;
    assert_eq!(entries.len(), 2);
    assert!(
        entries
            .iter()
            .all(|entry| entry.status == WalEntryStatus::Flushed),
        "successful status updates must survive reopen: {entries:?}"
    );
    Ok(())
}

#[tokio::test]
async fn restart_reads_complete_state_after_lost_write_response() -> Result<()> {
    let fixture = Fixture::new().await?;
    let manifest = fixture.open().await?;
    let entry = active_entry(1);
    let batch = [entry.batch_id.clone()];
    manifest.append_sync(entry).await?;

    fixture.store.interrupt_next_write(Fault::AfterWrite);
    // The backend committed the complete update even if the caller sees an error.
    let _ = manifest.mark_flushed(&batch).await;
    fixture.store.assert_fault_delivered();

    let entries = fixture.open().await?.get_all_entries().await;
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].batch_id, batch[0]);
    assert_eq!(entries[0].status, WalEntryStatus::Flushed);
    Ok(())
}

#[tokio::test]
async fn an_entry_whose_write_failed_is_written_by_a_later_try() -> Result<()> {
    let fixture = Fixture::new().await?;
    let manifest = fixture.open().await?;
    let entry = active_entry(1);
    let batch = entry.batch_id.clone();

    // Nobody waits for the answer of this append.
    fixture.store.interrupt_next_write(Fault::BeforeWrite);
    manifest.append_async(entry).await?;
    manifest.drain_pending().await;
    fixture.store.assert_fault_delivered();
    assert_eq!(manifest.get_active_entries().await.len(), 1);

    manifest.append_sync(active_entry(2)).await?;
    let entries = fixture.open().await?.get_all_entries().await;
    assert_eq!(entries.len(), 2, "{entries:?}");
    assert_eq!(entries[0].batch_id, batch);
    Ok(())
}

/// A segment that was written and not synced may not survive a loss of power.
#[tokio::test]
async fn an_entry_whose_segment_was_not_synced_is_not_answered_as_written() -> Result<()> {
    let fixture = Fixture::new().await?;
    let manifest = fixture.open().await?;

    fixture.store.interrupt_next_write(Fault::Sync);
    let answer = manifest.append_sync(active_entry(1)).await;
    fixture.store.assert_fault_delivered();
    answer.expect_err("a failed sync must reach the caller that waits");

    // The segment is kept and written again, this time with its sync.
    manifest.append_sync(active_entry(2)).await?;
    assert_eq!(fixture.open().await?.get_all_entries().await.len(), 2);
    Ok(())
}

/// A log file that was acknowledged is named by an entry until its flush removes it, also
/// when another writer holds the name of the segment that was to hold the entry.
#[tokio::test]
async fn an_entry_refused_for_a_taken_name_is_written_under_another() -> Result<()> {
    let fixture = Fixture::new().await?;
    let manifest = fixture.open().await?;
    let key = manifest_segment_url(WAL, 1, 1);
    let others = fixture.seed(&key, &active_entry(1))?;
    let entry = active_entry(1);
    let batch = entry.batch_id.clone();
    let log_file = format!("{WAL}/{}", entry.file_path);
    fixture
        .store
        .inner
        .put_unrecorded(&log_file, b"rows".to_vec());

    let answer = manifest.append_sync(entry).await;
    manifest
        .mark_flushed_and_delete_files(std::slice::from_ref(&batch))
        .await?;

    assert_eq!(
        fixture.store.inner.object(&log_file),
        None,
        "the flushed batch's file stays, with nothing that says it was flushed"
    );
    answer?;
    let entries = fixture.open().await?.get_all_entries().await;
    assert!(
        entries
            .iter()
            .any(|held| held.batch_id == batch && held.status == WalEntryStatus::Flushed),
        "{entries:?}"
    );
    assert_eq!(fixture.store.inner.object(&key), Some(others));
    Ok(())
}

/// A line that cannot be read may say that a batch was flushed or rolled back. An object is
/// stored whole or not at all, so there a last line that is cut off is damage too.
#[tokio::test]
async fn a_damaged_line_stops_the_start() -> Result<()> {
    let fixture = Fixture::new().await?;
    let segment = manifest_segment_url(WAL, 2, 9);
    let first = fixture.seed(&segment, &active_entry(2))?;
    for damaged in ["{\"global_lsn\":9,", "{\"global_lsn\":9,\n{}\n"] {
        let bytes = [&first[..], damaged.as_bytes()].concat();
        fixture.store.inner.put_unrecorded(&segment, bytes.clone());
        let Err(error) = fixture.open().await else {
            panic!("the start went on without the line {damaged:?}");
        };
        let error = format!("{error:#}");
        for part in [segment.as_str(), "line 2", "unreadable-wal.md"] {
            assert!(error.contains(part), "{part} is not in: {error}");
        }
        assert_eq!(fixture.store.inner.object(&segment), Some(bytes));
    }
    Ok(())
}

/// On a local disk an interrupted write leaves a last line that is cut off. Nobody was told
/// that it is there; its LSN is not used again.
#[tokio::test]
async fn a_cut_off_last_line_of_a_local_segment_stops_nothing() -> Result<()> {
    let home = tempfile::tempdir()?;
    let wal = format!("file://{}", home.path().display());
    let filesystem = Arc::new(FilesystemFactory::create(Default::default()).await?);
    let open = || {
        let config = GlobalManifestServiceConfig::default();
        GlobalManifestService::new(config, filesystem.clone(), wal.clone())
    };
    let segment = manifest_segment_url(&wal, 2, 9).replacen("file://", "", 1);
    let whole = serde_json::to_string(&active_entry(2))?;
    let cut = &whole[..whole.len() / 2];

    std::fs::write(&segment, format!("{whole}\n{cut}"))?;
    let manifest = open().await?;
    assert_eq!(manifest.get_all_entries().await.len(), 1);
    assert_eq!(manifest.append_async(active_entry(0)).await?, 10);
    manifest.shutdown().await?;

    // An interrupted write has nothing after it.
    std::fs::write(&segment, format!("{whole}\n{cut}\n"))?;
    assert!(open().await.is_err(), "a damaged line was left out");
    Ok(())
}

/// A status update may go only after the segment that holds the entry as active.
#[tokio::test]
async fn cleanup_does_not_bring_a_flushed_entry_back() -> Result<()> {
    let fixture = Fixture::new().await?;
    let entries = [1, 2, 3].map(active_entry);
    let mut segment = Vec::new();
    for entry in &entries {
        segment.extend(serde_json::to_vec(entry)?);
        segment.push(b'\n');
    }
    let url = manifest_segment_url(WAL, 1, 3);
    fixture.store.inner.put_unrecorded(&url, segment);

    let manifest = fixture.open().await?;
    for flushed in &entries[..2] {
        manifest
            .mark_flushed(std::slice::from_ref(&flushed.batch_id))
            .await?;
    }
    manifest.create_checkpoint().await?;
    assert_eq!(manifest.cleanup_checkpointed_entries().await?, 1);

    let active: Vec<u64> = fixture
        .open()
        .await?
        .get_active_entries()
        .await
        .iter()
        .map(|entry| entry.global_lsn)
        .collect();
    assert_eq!(active, [3]);

    // With the segment gone, its status updates go too.
    let last = entries[2].batch_id.clone();
    manifest.mark_flushed(&[last]).await?;
    manifest.append_sync(active_entry(4)).await?;
    let fourth = manifest.get_active_entries().await[0].batch_id.clone();
    manifest.mark_flushed(&[fourth]).await?;
    manifest.create_checkpoint().await?;
    manifest.cleanup_checkpointed_entries().await?;
    let left = fixture.store.inner.keys_under(&format!("{WAL}/manifest_"));
    assert!(
        left.iter().all(|key| key.contains("_00000000000000000004")),
        "{left:?}"
    );
    Ok(())
}

/// The first start on a disk: the folder does not exist.
#[tokio::test]
async fn a_manifest_whose_folder_does_not_exist_is_empty() -> Result<()> {
    let home = tempfile::tempdir()?;
    let manifest = GlobalManifestService::new(
        GlobalManifestServiceConfig::default(),
        Arc::new(FilesystemFactory::create(Default::default()).await?),
        format!("file://{}/never/wal", home.path().display()),
    )
    .await?;
    assert!(manifest.get_all_entries().await.is_empty());
    manifest.append_sync(active_entry(0)).await?;
    Ok(())
}
