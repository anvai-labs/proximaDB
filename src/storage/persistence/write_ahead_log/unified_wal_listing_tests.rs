// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! A listing that fails is not an empty log. This log holds graphs, documents and
//! observability data.

use super::manifest_contract_tests::FlushDoor;
use super::wal_operations::SharedWalWriter;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use proximadb_storage_filesystem_types::{
    FileSystem, FilesystemError, FsResult, forward_filesystem_impl,
};

use super::manifest_contract_tests::{Fault, Fixture};
use super::wal_operations::{
    MarkerKind, UnifiedWALEntry, UnifiedWALOperation, UnifiedWALReader, UnifiedWALWriter,
    wal_segment_name,
};
use crate::graph::Node;
use crate::storage::memtable::implementations::graph_memtable::GraphOperation;
use crate::storage::persistence::filesystem::FilesystemFactory;

const WAL: &str = "s3://unified-wal/graph";

pub(super) fn node(id: &str) -> UnifiedWALOperation {
    UnifiedWALOperation::GraphOp(GraphOperation::CreateNode {
        graph_id: "g".to_string(),
        node: Node {
            id: id.to_string(),
            labels: Vec::new(),
            properties: Default::default(),
            embedding: None,
            created_at_ms: 0,
            updated_at_ms: 0,
        },
    })
}

async fn writer(fixture: &Fixture) -> Result<UnifiedWALWriter> {
    UnifiedWALWriter::new_with_filesystem(WAL.to_string(), fixture.filesystem.clone()).await
}

/// The nodes in the log, each with its sequence number.
async fn logged(fixture: &Fixture) -> Result<Vec<(u64, String)>> {
    logged_at(WAL, &fixture.filesystem).await
}

pub(super) async fn logged_at(
    wal: &str,
    filesystem: &Arc<FilesystemFactory>,
) -> Result<Vec<(u64, String)>> {
    let entries = UnifiedWALReader::new_with_filesystem(wal.to_string(), filesystem.clone())
        .read_all()
        .await?;
    Ok(entries.into_iter().filter_map(node_of).collect())
}

/// The node a log entry created, with its sequence number.
pub(super) fn node_of(entry: UnifiedWALEntry) -> Option<(u64, String)> {
    match entry.operation {
        UnifiedWALOperation::GraphOp(GraphOperation::CreateNode { node, .. }) => {
            Some((entry.sequence_number, node.id))
        }
        _ => None,
    }
}

pub(super) fn nodes(expected: &[(u64, &str)]) -> Vec<(u64, String)> {
    expected
        .iter()
        .map(|(sequence, id)| (*sequence, id.to_string()))
        .collect()
}

/// A log with one entry, set up so that its next listing fails.
async fn a_log_whose_next_listing_fails() -> Result<Fixture> {
    let fixture = Fixture::new().await?;
    writer(&fixture).await?.append_durable(node("a")).await?;
    fixture.store.fail_once(Fault::List, WAL);
    Ok(fixture)
}

/// A writer that takes the log for empty begins again at segment 0. On an object store
/// its first flush replaces that segment, and the rows of before are gone.
#[tokio::test]
async fn a_restart_with_a_failed_listing_costs_no_rows() -> Result<()> {
    let fixture = a_log_whose_next_listing_fails().await?;
    let restarted = writer(&fixture).await;
    fixture.store.assert_fault_delivered();
    let error = match restarted {
        Err(error) => format!("{error:#}"),
        Ok(mut restarted) => {
            restarted.append_durable(node("b")).await?;
            panic!(
                "the writer opened after a failed listing; the log now holds {:?}",
                logged(&fixture).await?
            );
        }
    };
    assert!(error.contains(WAL), "{error}");

    // The next start finds everything.
    writer(&fixture).await?.append_durable(node("b")).await?;
    assert_eq!(logged(&fixture).await?, nodes(&[(0, "a"), (1, "b")]));
    Ok(())
}

#[tokio::test]
async fn a_replay_with_a_failed_listing_is_an_error() -> Result<()> {
    let fixture = a_log_whose_next_listing_fails().await?;
    match logged(&fixture).await {
        Err(error) => assert!(format!("{error:#}").contains(WAL), "{error:#}"),
        Ok(entries) => panic!("the replay succeeded with {entries:?}"),
    }
    assert_eq!(logged(&fixture).await?, nodes(&[(0, "a")]));
    Ok(())
}

/// The truncation reads the segments through the writer's own store.
#[tokio::test]
async fn a_truncation_with_a_failed_listing_is_an_error() -> Result<()> {
    let fixture = Fixture::new().await?;
    let mut writer = writer(&fixture).await?;
    writer.set_max_segment_size_for_test(1);
    writer.append_durable(node("a")).await?;
    writer
        .append_durable(UnifiedWALOperation::GraphMarker(
            MarkerKind::CanonicalEmission(7),
        ))
        .await?;
    writer.append_durable(node("b")).await?;

    fixture.store.fail_once(Fault::List, WAL);
    match writer.truncate_through_canonical_marker(7).await {
        Err(error) => assert!(format!("{error:#}").contains(WAL), "{error:#}"),
        Ok(reclaimed) => panic!("the truncation succeeded and reclaimed {reclaimed} segments"),
    }
    assert_eq!(logged(&fixture).await?, nodes(&[(0, "a"), (2, "b")]));

    assert!(writer.truncate_through_canonical_marker(7).await? > 0);
    assert_eq!(logged(&fixture).await?, nodes(&[(2, "b")]));
    Ok(())
}

/// The next write goes to another object: the failed one may still arrive, and would replace it.
#[tokio::test]
async fn a_write_after_a_failed_one_is_in_a_new_object() -> Result<()> {
    let segment = |index| format!("{WAL}/{}", wal_segment_name(index));
    for (fault, expected) in [
        (Fault::BeforeWrite, nodes(&[(0, "a"), (3, "d")])),
        // The store has it all, and only its answer was lost.
        (
            Fault::AfterWrite,
            nodes(&[(0, "a"), (1, "b"), (2, "c"), (3, "d")]),
        ),
    ] {
        let fixture = Fixture::new().await?;
        let mut writer = writer(&fixture).await?;
        writer.append_durable(node("a")).await?;
        fixture.store.fail_once(fault, &segment(0));
        let request = vec![node("b"), node("c")];
        assert!(writer.append_all_durable(request).await.is_err());
        fixture.store.assert_fault_delivered();
        assert_eq!(writer.append_durable(node("d")).await?, 3);
        assert_eq!(logged(&fixture).await?, expected);

        let reader =
            UnifiedWALReader::new_with_filesystem(WAL.to_string(), fixture.filesystem.clone());
        assert_eq!(reader.read_segment(1).await?.len(), 1);
    }
    Ok(())
}

/// No folder is no segment, locally and on an object store.
#[tokio::test]
async fn a_log_that_was_never_written_is_empty() -> Result<()> {
    let fixture = Fixture::new().await?;
    assert_eq!(logged(&fixture).await?, nodes(&[]));

    let home = tempfile::tempdir()?;
    let missing = home.path().join("never").to_string_lossy().into_owned();
    let reader = UnifiedWALReader::new(missing).await?;
    assert!(reader.read_all().await?.is_empty());
    assert!(!home.path().join("never").join(wal_segment_name(0)).exists());
    Ok(())
}

/// Entries of three writes on a local log. Damage with entries after it is an error that names
/// the file; what an interrupted write can leave at the end of a segment is not.
#[tokio::test]
async fn damage_is_an_error_and_an_interrupted_write_is_not() -> anyhow::Result<()> {
    let folder = tempfile::tempdir()?;
    let path = folder.path().to_str().expect("utf-8").to_string();
    let mut writer = UnifiedWALWriter::new(path.clone()).await?;
    for name in ["a", "b", "c"] {
        writer.append_durable(node(name)).await?;
    }
    drop(writer);
    let segment = folder.path().join("wal_00000000.log");
    let whole = std::fs::read(&segment)?;
    let one = whole.len() / 3;
    assert_eq!(whole.len(), one * 3, "entries of one size");
    let changed = |at: usize, to: &[u8]| {
        let mut bytes = whole.clone();
        bytes[at..at + to.len()].copy_from_slice(to);
        bytes
    };
    let zeros = [&whole[..], &[0; 64]].concat();
    for (what, bytes, read) in [
        ("whole", whole.clone(), Some(3)),
        (
            "cut in the last entry",
            whole[..one * 3 - 1].to_vec(),
            Some(2),
        ),
        (
            "cut in the last length",
            whole[..one * 2 + 2].to_vec(),
            Some(2),
        ),
        ("room that was never written", zeros, Some(3)),
        ("the last entry", changed(one * 3 - 1, &[0xff]), Some(2)),
        (
            "an entry with others after it",
            changed(one * 2 - 1, &[0xff]),
            None,
        ),
        (
            "the last entry, then room",
            [&changed(one * 3 - 1, &[0xff])[..], &[0; 64]].concat(),
            Some(2),
        ),
        (
            "a length past the end, with an entry after it",
            changed(one, &1_000_000_u32.to_le_bytes()),
            None,
        ),
        ("an impossible length", changed(one, &[0xff; 4]), None),
    ] {
        std::fs::write(&segment, bytes)?;
        let entries = UnifiedWALReader::new(path.clone()).await?.read_all().await;
        match (entries, read) {
            (Ok(entries), Some(read)) => assert_eq!(entries.len(), read, "{what}"),
            (Err(error), None) => {
                let error = error.to_string();
                assert!(error.contains("wal_00000000.log"), "{what}: {error}");
                let writer = UnifiedWALWriter::new(path.clone()).await;
                assert!(writer.is_err(), "{what}: a writer opened");
            }
            (entries, _) => panic!("{what}: {:?}", entries.map(|entries| entries.len())),
        }
    }
    Ok(())
}

/// A disk that is full once: an append writes as many bytes as there is room for and fails.
#[derive(Debug)]
pub(super) struct FullOnce {
    disk: Arc<dyn FileSystem>,
    pub(super) room: Mutex<Option<usize>>,
}

/// The disk of `wal`, not full yet.
pub(super) fn a_disk_full_once(filesystem: &FilesystemFactory, wal: &str) -> Result<Arc<FullOnce>> {
    Ok(Arc::new(FullOnce {
        disk: filesystem.get_filesystem(wal)?,
        room: Mutex::new(None),
    }))
}

forward_filesystem_impl! {
    impl FileSystem for FullOnce => disk;
    forward [
        as_any, filesystem_type, supports_append, exists, metadata, list, write, write_if_absent,
        delete, create_dir, create_dir_all, sync, sync_file, sync_data, open_file,
    ];
    {
        async fn read(&self, path: &str) -> FsResult<Vec<u8>> {
            self.disk.read(path).await
        }

        async fn append(&self, path: &str, bytes: &[u8]) -> FsResult<()> {
            let room = self.room.lock().expect("room").take();
            let Some(room) = room else {
                return self.disk.append(path, bytes).await;
            };
            self.disk.append(path, &bytes[..room]).await?;
            Err(FilesystemError::Io(std::io::ErrorKind::StorageFull.into()))
        }
    }
}

/// What a failed request left of itself is in the log, or not: its caller knows only that it
/// did not succeed. It is not written again, and it stops neither a later write nor a start.
#[tokio::test]
async fn a_request_that_failed_on_a_full_disk_costs_no_other_write() -> Result<()> {
    let one = {
        let folder = tempfile::tempdir()?;
        let mut writer = UnifiedWALWriter::new(folder.path().to_string_lossy().into()).await?;
        writer.append_durable(node("a")).await?;
        std::fs::read(folder.path().join(wal_segment_name(0)))?.len()
    };
    for room in [0, 2, one - 1, one, one + 2, one * 2, one * 3 - 1, one * 3] {
        let case = format!("{room} of {} bytes", one * 3);
        let folder = tempfile::tempdir()?;
        let wal = format!("file://{}", folder.path().display());
        let mut filesystem = FilesystemFactory::create(Default::default()).await?;
        let disk = a_disk_full_once(&filesystem, &wal)?;
        filesystem.register_test_backend("file", disk.clone());
        let filesystem = Arc::new(filesystem);

        let open = || UnifiedWALWriter::new_with_filesystem(wal.clone(), filesystem.clone());
        let mut writer = open().await?;
        writer.append_durable(node("before")).await?;
        *disk.room.lock().expect("room") = Some(room);
        let request = ["a", "b", "c"].map(node).to_vec();
        assert!(writer.append_all_durable(request).await.is_err(), "{case}");
        assert_eq!(writer.append_durable(node("after")).await?, 4, "{case}");
        drop(writer);

        let mut expected = nodes(&[(0, "before"), (1, "a"), (2, "b"), (3, "c")]);
        expected.truncate(1 + room / one);
        expected.push((4, "after".to_string()));
        for name in ["next", "last"] {
            let read = logged_at(&wal, &filesystem).await;
            assert_eq!(
                read.map_err(|e| format!("{case}: {e:#}")),
                Ok(expected.clone())
            );
            let sequence = open().await?.append_durable(node(name)).await?;
            expected.push((sequence, name.to_string()));
        }
    }
    Ok(())
}

/// A writer that asks after a write whose change of memory is held open: its flush, the
/// `flushes`th of the log, begins, and it is not answered. Its task, for after the change.
pub(crate) async fn a_later_writer_that_must_wait(
    writer: &SharedWalWriter,
    door: &FlushDoor,
    flushes: usize,
) -> tokio::task::JoinHandle<anyhow::Result<u64>> {
    let writer = writer.clone();
    let later = tokio::spawn(async move {
        writer
            .append_all_durable(vec![node("later")])
            .await
            .map(|(sequence, _turn)| sequence)
    });
    while door.flushes() < flushes {
        tokio::task::yield_now().await;
    }
    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
    assert!(
        !later.is_finished(),
        "the later writer was answered while the write before it was not in memory"
    );
    later
}
