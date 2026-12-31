// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Writers that arrive while a flush of the log runs share that flush: what the store sees.
//!
//! The log is behind a door. The door counts each flush of frames, holds the next one until the
//! test lets it through, and can make that one fail. Every writer asks from its own task.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::Result;
use tokio::task::JoinHandle;

use super::manifest_contract_tests::{Fixture, FlushDoor};
use super::unified_wal_listing_tests::{a_disk_full_once, logged_at, node, node_of, nodes};
use proximadb_io_trace::io_trace::{ScopeOwner, with_collection_scope};

use super::wal_operations::{
    MarkerKind, SharedWalWriter, UnifiedWALEntry, UnifiedWALOperation, UnifiedWALReader,
    wal_segment_name,
};
use crate::storage::persistence::filesystem::FilesystemFactory;
use proximadb_graph_engine_traits::GraphEngine;
use proximadb_graph_model::{GraphOperation, Node, PropertyValue};
use proximadb_storage_ports::{
    CanonicalWalReaderPort, FilesystemPort, GraphWalFactory, GraphWalPort, GraphWalReaderPort,
    LogTurn,
};

const WAL: &str = "s3://shared-flush/graph";
/// A writer waits that long only when the flush it waits for never ends.
const WAIT: Duration = Duration::from_secs(60);
const EVERYWHERE: [On; 2] = [On::ObjectStore, On::Disk];

/// A writer whose answer is still to come.
type Writer = JoinHandle<anyhow::Result<u64>>;

/// What the store saw of a log: the flushes that began, and the nodes in the log with their
/// sequence numbers.
type Seen = (usize, Vec<(u64, String)>);

/// A log behind a door.
struct Log {
    writer: SharedWalWriter,
    wal: String,
    filesystem: Arc<FilesystemFactory>,
    door: Arc<FlushDoor>,
    /// The folder of a log on a disk. It lives as long as the log.
    _folder: Option<tempfile::TempDir>,
}

/// Where the log is. On an object store a flush is a PUT of the segment, on a disk an append
/// and an fsync.
#[derive(Clone, Copy, Debug)]
enum On {
    ObjectStore,
    Disk,
}

async fn a_log_behind_a_door(on: On) -> Result<Log> {
    match on {
        On::ObjectStore => {
            let fixture = Fixture::new().await?;
            let (door, filesystem) = fixture.behind_a_door().await?;
            let writer =
                SharedWalWriter::new_with_filesystem(WAL.to_string(), filesystem.clone()).await?;
            Ok(Log {
                writer,
                wal: WAL.to_string(),
                filesystem,
                door,
                _folder: None,
            })
        }
        On::Disk => {
            let folder = tempfile::tempdir()?;
            let wal = format!("file://{}/graph", folder.path().display());
            let (filesystem, door) = FlushDoor::over_disk(&wal).await?;
            let writer =
                SharedWalWriter::new_with_filesystem(wal.clone(), filesystem.clone()).await?;
            Ok(Log {
                writer,
                wal,
                filesystem,
                door,
                _folder: Some(folder),
            })
        }
    }
}

/// A log whose first flush waits at the door, and the writer whose flush it is.
async fn a_held_first_flush(on: On) -> Result<(Log, Writer)> {
    let log = a_log_behind_a_door(on).await?;
    log.door.shut();
    let first = send(&log, vec![node("first")]);
    held(&log).await;
    Ok((log, first))
}

/// A writer that asks for `operations` from its own task; the task's answer.
fn send(log: &Log, operations: Vec<UnifiedWALOperation>) -> Writer {
    let writer = log.writer.clone();
    tokio::spawn(async move {
        writer
            .append_all_durable(operations)
            .await
            .map(|(first, turn)| {
                // These writers change nothing, so they give their turn back at once.
                drop(turn);
                first
            })
    })
}

/// A truncation through checkpoint 7, asked for from its own task.
fn truncation(log: &Log) -> Writer {
    let writer = log.writer.clone();
    tokio::spawn(async move { writer.truncate_through_canonical_marker(7).await })
}

/// The answer of one writer.
async fn answer(writer: Writer) -> Result<u64> {
    match tokio::time::timeout(WAIT, writer).await {
        Ok(Ok(answer)) => answer,
        Ok(Err(error)) => panic!("the task of a writer stopped: {error}"),
        Err(_) => panic!("a writer did not answer within {WAIT:?}"),
    }
}

/// The answers of the writers, in the order given.
async fn answers(writers: impl IntoIterator<Item = Writer>) -> Result<Vec<u64>> {
    let mut sequences = Vec::new();
    for writer in writers {
        sequences.push(answer(writer).await?);
    }
    Ok(sequences)
}

/// `first` and then the others.
fn first_then(first: Writer, others: Vec<Writer>) -> impl IntoIterator<Item = Writer> {
    std::iter::once(first).chain(others)
}

/// What the store saw: the flushes that began, and the nodes of the log.
async fn seen(log: &Log) -> Result<Seen> {
    Ok((
        log.door.flushes(),
        logged_at(&log.wal, &log.filesystem).await?,
    ))
}

/// Waits until a flush waits at the door. A failure if none does in time.
async fn held(log: &Log) {
    tokio::time::timeout(WAIT, log.door.held())
        .await
        .expect("no flush came to the door");
}

/// Waits until `count` calls of the writer have begun and not returned: the others are waiting
/// for the flush that runs.
async fn in_flight(log: &Log, count: usize) {
    tokio::time::timeout(WAIT, async {
        while log.writer.calls_in_flight() < count {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the writers did not reach the log");
}

/// One writer after the other, each asking for the nodes of its slice. Each is waiting before
/// the next one asks, so this is the order in which they queued. Their answers, in that order.
async fn writers_in_order(log: &Log, requests: &[&[&str]]) -> Vec<Writer> {
    let mut writers = Vec::new();
    let mut begun = log.writer.calls_in_flight();
    for names in requests {
        writers.push(send(log, names.iter().map(|name| node(name)).collect()));
        begun += 1;
        in_flight(log, begun).await;
    }
    writers
}

/// A log whose first flush waits at the door, a truncation that waits for that flush, and a
/// writer that waits behind the truncation.
async fn a_flush_a_truncation_and_a_writer() -> Result<(Log, Writer, Writer, Writer)> {
    let (log, first) = a_held_first_flush(On::ObjectStore).await?;
    let asked = truncation(&log);
    in_flight(&log, 2).await;
    let behind = writers_in_order(&log, &[&["behind"]]).await.remove(0);
    Ok((log, first, asked, behind))
}

/// The nodes of each segment of the log, oldest segment first.
async fn segments(log: &Log) -> Result<Vec<Vec<(u64, String)>>> {
    let reader = UnifiedWALReader::new_with_filesystem(log.wal.clone(), log.filesystem.clone());
    let mut segments = Vec::new();
    loop {
        let entries = reader.read_segment(segments.len() as u32).await?;
        if entries.is_empty() {
            return Ok(segments);
        }
        segments.push(entries.into_iter().filter_map(node_of).collect());
    }
}

/// Writers that arrive while a flush runs do not flush on their own: the next flush carries all
/// of them, one write where each alone had one. Each returns when its flush has ended, and the
/// sequence numbers are in the order in which the writers queued.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn writers_that_arrive_during_a_flush_share_the_next_one() -> Result<()> {
    for on in EVERYWHERE {
        let (log, first) = a_held_first_flush(on).await?;
        let others = writers_in_order(&log, &[&["b"], &["c"], &["d"]]).await;
        assert_eq!(
            log.door.flushes(),
            1,
            "{on:?}: a writer that arrived during a flush began one of its own"
        );

        log.door.open();
        assert_eq!(
            answers(first_then(first, others)).await?,
            [0, 1, 2, 3],
            "{on:?}: the sequence numbers are not in the order in which the writers queued"
        );
        assert_eq!(
            seen(&log).await?,
            (2, nodes(&[(0, "first"), (1, "b"), (2, "c"), (3, "d")])),
            "{on:?}: one flush for the first writer and one for the three behind it"
        );
    }
    Ok(())
}

/// A writer that arrives during a flush returns with the flush that carries its own request,
/// together with every writer that arrived meanwhile, and only when that flush has ended.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_writer_returns_with_the_flush_that_carries_it() -> Result<()> {
    for on in EVERYWHERE {
        let (log, first) = a_held_first_flush(on).await?;
        // The flush after the first waits at the door too.
        log.door.shut();
        let during = writers_in_order(&log, &[&["b"], &["c"]]).await;
        log.door.open();
        assert_eq!(answer(first).await?, 0);
        held(&log).await;
        for writer in &during {
            assert!(
                !writer.is_finished(),
                "{on:?}: a writer returned before the flush that carries its request ended"
            );
        }

        log.door.open();
        assert_eq!(
            answers(during).await?,
            [1, 2],
            "{on:?}: the sequence numbers are not in the order in which the writers queued"
        );
        assert_eq!(
            seen(&log).await?,
            (2, nodes(&[(0, "first"), (1, "b"), (2, "c")])),
            "{on:?}: the held flush and the one that carried the two writers behind it"
        );
    }
    Ok(())
}

/// A flush that fails is an error for every writer whose request it carries, and for nobody
/// else: a writer that arrives during that flush gets the result of the flush that carries its
/// own request.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_failed_flush_is_an_error_for_every_writer_in_it() -> Result<()> {
    for on in EVERYWHERE {
        let (log, first) = a_held_first_flush(on).await?;
        // The flush after the first waits at the door too.
        log.door.shut();
        let in_the_failed_one = writers_in_order(&log, &[&["b"], &["c"], &["d"]]).await;
        log.door.open();
        assert_eq!(answer(first).await?, 0);
        held(&log).await;
        log.door.fail_the_waiting();
        let after_it = writers_in_order(&log, &[&["e"]]).await.remove(0);
        log.door.open();

        for writer in in_the_failed_one {
            answer(writer)
                .await
                .expect_err("a writer was told that a failed flush succeeded");
        }
        assert_eq!(answer(after_it).await?, 4);
        assert_eq!(
            seen(&log).await?,
            (3, nodes(&[(0, "first"), (4, "e")])),
            "{on:?}: the first flush, the one that failed, and the one behind it"
        );

        // The log takes writes after the flush that failed.
        assert_eq!(log.writer.append_durable(node("after")).await?.0, 5);
        assert_eq!(
            seen(&log).await?,
            (4, nodes(&[(0, "first"), (4, "e"), (5, "after")]))
        );
    }
    Ok(())
}

/// An error says that a write is not acknowledged, not that it is gone: of three writers that
/// share a flush on a disk that takes a part of it, each gets the error, and a replay reads the
/// writer whose frame the disk took whole.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_replay_reads_what_the_disk_took_of_a_shared_flush_that_failed() -> Result<()> {
    // The bytes of the frame of one of the three writers.
    let one = {
        let folder = tempfile::tempdir()?;
        let wal = format!("file://{}", folder.path().display());
        let filesystem = Arc::new(FilesystemFactory::create(Default::default()).await?);
        let writer = SharedWalWriter::new_with_filesystem(wal, filesystem).await?;
        writer.append_durable(node("b")).await?;
        std::fs::read(folder.path().join(wal_segment_name(0)))?.len()
    };
    let folder = tempfile::tempdir()?;
    let wal = format!("file://{}/graph", folder.path().display());
    let mut filesystem = FilesystemFactory::create(Default::default()).await?;
    let disk = a_disk_full_once(&filesystem, &wal)?;
    let door = FlushDoor::new(disk.clone());
    filesystem.register_test_backend("file", door.clone());
    let filesystem = Arc::new(filesystem);
    let writer = SharedWalWriter::new_with_filesystem(wal.clone(), filesystem.clone()).await?;
    let log = Log {
        writer,
        wal,
        filesystem,
        door,
        _folder: Some(folder),
    };

    log.door.shut();
    let first = send(&log, vec![node("first")]);
    held(&log).await;
    // The flush after the first waits at the door too.
    log.door.shut();
    let sharers = writers_in_order(&log, &[&["b"], &["c"], &["d"]]).await;
    log.door.open();
    assert_eq!(answer(first).await?, 0);
    held(&log).await;
    *disk.room.lock().expect("room") = Some(one + one / 2);
    log.door.open();

    for writer in sharers {
        answer(writer)
            .await
            .expect_err("a writer was told that a failed flush succeeded");
    }
    assert_eq!(seen(&log).await?, (2, nodes(&[(0, "first"), (1, "b")])));
    Ok(())
}

/// A caller that goes away (a client that disconnected, a request that timed out) takes only
/// its own answer with it: the flush it may be running is not its own, and the other writers of
/// that flush are written and answered. Either of the two may be the one that flushes, so each
/// is dropped in turn.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_writer_that_goes_away_during_a_shared_flush_fails_no_other_writer() -> Result<()> {
    for on in EVERYWHERE {
        for dropped in 0..2 {
            let (log, first) = a_held_first_flush(on).await?;
            // The flush after the first waits at the door too.
            log.door.shut();
            let mut sharers = writers_in_order(&log, &[&["b"], &["c"]]).await;
            log.door.open();
            assert_eq!(answer(first).await?, 0);
            held(&log).await;

            let gone = sharers.remove(dropped);
            let stays = sharers.remove(0);
            gone.abort();
            assert!(gone.await.is_err(), "{on:?}: the writer was not stopped");
            log.door.open();

            let sequence = answer(stays).await.map_err(|e| {
                anyhow::anyhow!("{on:?}, writer {dropped} dropped: the other writer got {e:#}")
            })?;
            assert_eq!(sequence, 2 - dropped as u64);
            assert_eq!(
                seen(&log).await?,
                (2, nodes(&[(0, "first"), (1, "b"), (2, "c")])),
                "{on:?}, writer {dropped} dropped"
            );
        }
    }
    Ok(())
}

/// Whom each flush is charged to when writers of these tenants (`None`: a writer outside any
/// tenant's scope) queue, in this order, behind a held flush. With `one_to_a_segment` each
/// writer's operations are a flush of their own, all written by one task.
async fn charged(
    on: On,
    tenants: &[Option<&'static str>],
    one_to_a_segment: bool,
) -> Result<Vec<Option<ScopeOwner>>> {
    let log = a_log_behind_a_door(on).await?;
    if one_to_a_segment {
        let frame = bincode::serialize(&UnifiedWALEntry::new(0, node("tenant-x")))?.len() + 4;
        log.writer
            .set_max_segment_size_for_test(frame * 3 / 2)
            .await;
    }
    log.door.shut();
    let first = send(&log, vec![node("first")]);
    held(&log).await;
    let mut writers = Vec::new();
    for (at, tenant) in tenants.iter().copied().enumerate() {
        let writer = log.writer.clone();
        let write = async move {
            writer
                .append_all_durable(vec![node("tenant-x")])
                .await
                .map(|(sequence, _turn)| sequence)
        };
        writers.push(match tenant {
            Some(tenant) => tokio::spawn(with_collection_scope(Some(tenant), "test", write)),
            None => tokio::spawn(write),
        });
        in_flight(&log, at + 2).await;
    }
    log.door.open();
    assert_eq!(answer(first).await?, 0);
    for writer in writers {
        answer(writer).await?;
    }
    Ok(log.door.owners().split_off(1))
}

fn tenant(name: &str) -> Option<ScopeOwner> {
    Some(ScopeOwner::Tenant(name.to_string()))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_flush_of_one_tenant_is_charged_to_it() -> Result<()> {
    for on in EVERYWHERE {
        let owners = charged(on, &[Some("tenant-a"), Some("tenant-a")], false).await?;
        assert_eq!(owners, [tenant("tenant-a")], "{on:?}");
    }
    Ok(())
}

/// The one request of a flush that carries the frames of several tenants, or frames of no
/// tenant beside a tenant's, is the operator's.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_shared_flush_is_charged_to_no_tenant_of_its_writers() -> Result<()> {
    let operator = Some(ScopeOwner::Operator("shared_wal_flush".to_string()));
    for on in EVERYWHERE {
        for other in [Some("tenant-b"), None] {
            let owners = charged(on, &[Some("tenant-a"), other], false).await?;
            assert_eq!(
                owners,
                [operator.clone()],
                "{on:?}: tenant-a shared a flush with {other:?}"
            );
        }
    }
    Ok(())
}

/// Each flush is charged by the requests it carries: the task that the writer of tenant-a
/// started writes tenant-b's frames in a later flush, and that one is tenant-b's.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_later_flush_of_a_task_is_charged_by_what_it_carries() -> Result<()> {
    for on in EVERYWHERE {
        let owners = charged(on, &[Some("tenant-a"), Some("tenant-b")], true).await?;
        assert_eq!(owners, [tenant("tenant-a"), tenant("tenant-b")], "{on:?}");
    }
    Ok(())
}

/// A writer gets no result of a flush its request is not in: when the flush before its own
/// fails, the writer of that one gets the error and its own flush still carries it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_writer_does_not_get_the_error_of_the_flush_before_its_own() -> Result<()> {
    for on in EVERYWHERE {
        let (log, first) = a_held_first_flush(on).await?;
        let next = writers_in_order(&log, &[&["b"], &["c"]]).await;
        log.door.fail_the_waiting();
        log.door.open();

        answer(first)
            .await
            .expect_err("the writer of a failed flush was told that it succeeded");
        assert_eq!(answers(next).await?, [1, 2]);
        assert_eq!(
            seen(&log).await?,
            (2, nodes(&[(1, "b"), (2, "c")])),
            "{on:?}: the flush that failed and the one that carried the two writers behind it"
        );
    }
    Ok(())
}

/// Writers that share a flush keep their operations together: the operations of one writer are
/// in one segment, also when the segment is full behind the writers before it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_shared_flush_keeps_the_operations_of_a_writer_in_one_segment() -> Result<()> {
    for on in EVERYWHERE {
        let log = a_log_behind_a_door(on).await?;
        // Every writer asks for two nodes of one size. A segment has room for two of these
        // requests, not for three.
        let frame = bincode::serialize(&UnifiedWALEntry::new(0, node("x")))?.len() + 4;
        log.writer
            .set_max_segment_size_for_test(frame * 9 / 2)
            .await;
        log.door.shut();
        let first = send(&log, vec![node("a"), node("b")]);
        held(&log).await;
        let others =
            writers_in_order(&log, &[&["c", "d"], &["e", "f"], &["g", "h"], &["i", "j"]]).await;
        log.door.open();

        assert_eq!(
            answers(first_then(first, others)).await?,
            [0, 2, 4, 6, 8],
            "{on:?}: the sequence numbers are not in the order in which the writers queued"
        );
        assert_eq!(
            segments(&log).await?,
            [
                nodes(&[(0, "a"), (1, "b"), (2, "c"), (3, "d")]),
                nodes(&[(4, "e"), (5, "f"), (6, "g"), (7, "h")]),
                nodes(&[(8, "i"), (9, "j")]),
            ],
            "{on:?}: the operations of a writer are not together in one segment"
        );
        assert_eq!(
            log.door.flushes(),
            4,
            "{on:?}: one flush for each pair of writers that fit in a segment"
        );
    }
    Ok(())
}

/// A writer that goes away while it waits for the flush before its own leaves nothing in the
/// log. Its sequence number is used up, as that of a write that failed: numbers are given when
/// a writer arrives.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_writer_that_goes_away_while_it_waits_writes_nothing() -> Result<()> {
    for on in EVERYWHERE {
        let (log, first) = a_held_first_flush(on).await?;
        let gone = writers_in_order(&log, &[&["gone"]]).await.remove(0);
        let last = writers_in_order(&log, &[&["last"]]).await.remove(0);
        gone.abort();
        assert!(gone.await.is_err(), "{on:?}: the writer was not stopped");

        log.door.open();
        assert_eq!(answer(first).await?, 0);
        assert_eq!(answer(last).await?, 2);
        assert_eq!(seen(&log).await?, (2, nodes(&[(0, "first"), (2, "last")])));
    }
    Ok(())
}

/// The truncation has the writer alone. It begins after the flush that runs and the writes that
/// asked before it, and the log takes writes after it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_truncation_runs_after_the_writes_that_came_before_it() -> Result<()> {
    let log = a_log_behind_a_door(On::ObjectStore).await?;
    log.writer.set_max_segment_size_for_test(1).await;
    log.writer.append_durable(node("a")).await?;
    log.writer
        .append_durable(UnifiedWALOperation::GraphMarker(
            MarkerKind::CanonicalEmission(7),
        ))
        .await?;
    log.door.shut();
    let before = writers_in_order(&log, &[&["b"]]).await.remove(0);
    held(&log).await;
    let asked = truncation(&log);

    log.door.open();
    assert_eq!(answer(before).await?, 2);
    assert!(answer(asked).await? > 0);
    assert_eq!(seen(&log).await?, (3, nodes(&[(2, "b")])));

    assert_eq!(log.writer.append_durable(node("after")).await?.0, 3);
    assert_eq!(seen(&log).await?, (4, nodes(&[(2, "b"), (3, "after")])));
    Ok(())
}

/// A truncation that goes away while it waits holds no writer back: one that queued behind it
/// is written by its own flush.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_truncation_that_goes_away_while_it_waits_holds_no_writer_back() -> Result<()> {
    let (log, first, asked, behind) = a_flush_a_truncation_and_a_writer().await?;
    asked.abort();
    assert!(asked.await.is_err(), "the truncation was not stopped");

    log.door.open();
    assert_eq!(answer(first).await?, 0);
    the_writer_behind_is_written_after_the_door_opens(&log, behind).await?;
    Ok(())
}

/// A truncation keeps its place: a writer that arrives after it, while it waits, is written
/// after it has run.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_writer_that_arrives_after_a_truncation_is_written_after_it() -> Result<()> {
    let (log, first, asked, behind) = a_flush_a_truncation_and_a_writer().await?;

    log.door.open();
    assert_eq!(answer(first).await?, 0);
    // No marker was written, so the truncation reclaims nothing. Its listing is what tells.
    assert_eq!(answer(asked).await?, 0);
    assert_eq!(answer(behind).await?, 1);
    assert!(
        log.door.events().ends_with(&["flush", "list", "flush"]),
        "{:?}",
        log.door.events()
    );
    Ok(())
}

/// What each turn of a write of node `n` saw as it was given back, in the order the turns were
/// given back: the value the write carried, and the value the engine held for `n` then.
type TurnsGivenBack = Arc<std::sync::Mutex<Vec<(PropertyValue, Option<PropertyValue>)>>>;

/// The record of the turns, and the engine they read.
#[derive(Default)]
struct TurnsSeen {
    given_back: TurnsGivenBack,
    engine: std::sync::OnceLock<std::sync::Weak<crate::graph::OrionGraphEngine>>,
}

/// The shared writer, handing out turns that record what they see when they are given back.
/// The log orders the giving back, so the record does not depend on which task runs first.
struct RecordingPort {
    inner: SharedWalWriter,
    seen: Arc<TurnsSeen>,
}

#[async_trait::async_trait]
impl GraphWalPort for RecordingPort {
    async fn append_graph_op(&self, op: GraphOperation) -> Result<(u64, Box<dyn LogTurn>)> {
        let carried = match &op {
            GraphOperation::CreateNode { node, .. } if node.id == "n" => {
                node.properties.get("v").cloned()
            }
            _ => None,
        };
        let (lsn, turn) = GraphWalPort::append_graph_op(&self.inner, op).await?;
        Ok((
            lsn,
            Box::new(RecordedTurn {
                carried,
                seen: Arc::clone(&self.seen),
                _turn: turn,
            }),
        ))
    }

    async fn append_graph_marker(&self, marker: MarkerKind) -> Result<u64> {
        GraphWalPort::append_graph_marker(&self.inner, marker).await
    }

    async fn truncate_through_canonical_marker(&self, checkpoint_lsn: u64) -> Result<u64> {
        GraphWalPort::truncate_through_canonical_marker(&self.inner, checkpoint_lsn).await
    }
}

/// A turn of the log that notes, as its holder gives it back, what the engine holds. The log's
/// own turn is a field, so it goes back to the log after the note is made.
struct RecordedTurn {
    carried: Option<PropertyValue>,
    seen: Arc<TurnsSeen>,
    _turn: Box<dyn LogTurn>,
}

impl LogTurn for RecordedTurn {}

impl Drop for RecordedTurn {
    fn drop(&mut self) {
        let Some(carried) = self.carried.take() else {
            return;
        };
        let held = self
            .seen
            .engine
            .get()
            .and_then(std::sync::Weak::upgrade)
            .and_then(|engine| engine.get_node(&"n".to_string()).ok().flatten())
            .and_then(|node| node.properties.get("v").cloned());
        if let Ok(mut given_back) = self.seen.given_back.lock() {
            given_back.push((carried, held));
        }
    }
}

/// A factory of a graph engine whose writer is the shared writer over the log behind the door.
struct EngineFactory {
    seen: Arc<TurnsSeen>,
    writer: SharedWalWriter,
    wal: String,
    filesystem: Arc<FilesystemFactory>,
    inner: Arc<dyn GraphWalFactory>,
}

#[async_trait::async_trait]
impl GraphWalFactory for EngineFactory {
    async fn make_writer(&self, _wal_path: &str) -> anyhow::Result<Arc<dyn GraphWalPort>> {
        Ok(Arc::new(RecordingPort {
            inner: self.writer.clone(),
            seen: Arc::clone(&self.seen),
        }))
    }

    async fn make_reader(&self, _wal_path: &str) -> anyhow::Result<Arc<dyn GraphWalReaderPort>> {
        Ok(Arc::new(UnifiedWALReader::new_with_filesystem(
            self.wal.clone(),
            self.filesystem.clone(),
        )))
    }

    async fn make_filesystem(&self) -> anyhow::Result<Arc<dyn FilesystemPort>> {
        self.inner.make_filesystem().await
    }

    async fn make_canonical_wal_reader(&self) -> anyhow::Result<Arc<dyn CanonicalWalReaderPort>> {
        self.inner.make_canonical_wal_reader().await
    }
}

/// A graph engine on a disk whose log is behind a door.
struct GraphBehindADoor {
    engine: Arc<crate::graph::OrionGraphEngine>,
    writer: SharedWalWriter,
    door: Arc<FlushDoor>,
    seen: Arc<TurnsSeen>,
}

impl GraphBehindADoor {
    /// What the turns of the writes of node `n` saw, in the order they were given back.
    fn turns_given_back(&self) -> Vec<(PropertyValue, Option<PropertyValue>)> {
        self.seen
            .given_back
            .lock()
            .map(|given_back| given_back.clone())
            .unwrap_or_default()
    }
}

/// Open the graph `g` in `folder`, its log behind a door.
async fn open_the_graph(folder: &std::path::Path) -> Result<GraphBehindADoor> {
    let base_url = format!("file://{}/data", folder.display());
    let wal = format!("file://{}/wal/g", folder.display());
    let (filesystem, door) = FlushDoor::over_disk(&wal).await?;
    let writer = SharedWalWriter::new_with_filesystem(wal.clone(), filesystem.clone()).await?;
    let seen = Arc::new(TurnsSeen::default());
    let factory = Arc::new(EngineFactory {
        seen: Arc::clone(&seen),
        writer: writer.clone(),
        wal,
        filesystem,
        inner: crate::graph::unified_wal_factory(),
    });
    let engine = crate::graph::OrionGraphEngine::with_persistence_for_graph(
        "g".to_string(),
        base_url,
        true,
        factory,
    )
    .await
    .map_err(|error| anyhow::anyhow!("{error:?}"))?;
    let engine = Arc::new(engine);
    // The turns read this engine. A second set fails: the engine is set once, here.
    seen.engine
        .set(Arc::downgrade(&engine))
        .map_err(|_| anyhow::anyhow!("the engine of the turns was set twice"))?;
    Ok(GraphBehindADoor {
        engine,
        writer,
        door,
        seen,
    })
}

/// A node `n` whose property `v` is `value`.
fn node_with(value: i64) -> Node {
    let mut properties = std::collections::HashMap::new();
    properties.insert("v".to_string(), PropertyValue::from(value));
    Node {
        id: "n".to_string(),
        labels: vec!["T".to_string()],
        properties,
        embedding: None,
        created_at_ms: 0,
        updated_at_ms: 0,
    }
}

/// The error of a call of the engine, as this test reads it.
fn engine_error(error: impl std::fmt::Debug) -> anyhow::Error {
    anyhow::anyhow!("{error:?}")
}

/// The value of the property `v` of node `n` in the engine.
async fn value_in(engine: &crate::graph::OrionGraphEngine) -> Result<PropertyValue> {
    let node = engine
        .get_node(&"n".to_string())
        .map_err(engine_error)?
        .ok_or_else(|| anyhow::anyhow!("node n is not in the engine"))?;
    node.properties
        .get("v")
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("node n has no property v"))
}

/// Set `v` of node `n` to `value`, from a task of its own.
fn update(engine: &Arc<crate::graph::OrionGraphEngine>, value: i64) -> JoinHandle<Result<()>> {
    let engine = Arc::clone(engine);
    tokio::spawn(async move {
        engine
            .update_node(node_with(value))
            .await
            .map_err(engine_error)?;
        Ok(())
    })
}

/// [`update`], and a read of the node as soon as it is answered.
fn update_then_read(
    engine: &Arc<crate::graph::OrionGraphEngine>,
    value: i64,
) -> JoinHandle<Result<PropertyValue>> {
    let engine = Arc::clone(engine);
    let updated = update(&engine, value);
    tokio::spawn(async move {
        updated.await??;
        value_in(&engine).await
    })
}

/// A store changes its memory in the order of the log, and a writer is answered only after its
/// own change and those of the writers before it are made. Two updates of one node that one
/// flush carries: a read made as the last writer of the log is answered holds its change, and
/// the same read after a restart holds the same. Which of the two answers reaches its caller
/// first is not part of the rule: each write gives its turn back before its caller runs again.
/// No read is made as the first is answered: the other may then be changing the node.
///
/// The rule itself is read where it is kept, at the turn: each write's turn notes, as the engine
/// gives it back, the value it carried and the value the engine holds. The log orders that, so
/// the notes come in the order of the log, each with its own change made.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_store_changes_its_memory_in_the_order_of_the_log() -> Result<()> {
    const ROUNDS: usize = 200;
    let second_value = PropertyValue::from(2);
    for round in 1..=ROUNDS {
        let folder = tempfile::tempdir()?;
        let graph = open_the_graph(folder.path()).await?;
        graph
            .engine
            .insert_node(node_with(0))
            .await
            .map_err(engine_error)?;

        // One update's flush waits at the door; two more queue behind it, and one flush
        // carries those two. The last of them reads the node as soon as it is answered.
        graph.door.shut();
        let opener = update(&graph.engine, 9);
        tokio::time::timeout(WAIT, graph.door.held())
            .await
            .expect("no flush came to the door");
        let first = update(&graph.engine, 1);
        tokio::time::timeout(WAIT, async {
            while graph.writer.calls_in_flight() < 2 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the first of the two writers did not queue");
        let second = update_then_read(&graph.engine, 2);
        tokio::time::timeout(WAIT, async {
            while graph.writer.calls_in_flight() < 3 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the second writer did not queue");
        graph.door.open();
        tokio::time::timeout(WAIT, opener)
            .await
            .expect("the writer whose flush was held did not answer")
            .expect("its task stopped")?;
        tokio::time::timeout(WAIT, first)
            .await
            .expect("the first writer did not answer")
            .expect("its task stopped")?;
        let read_when_answered = tokio::time::timeout(WAIT, second)
            .await
            .expect("the last writer did not answer")
            .expect("its task stopped")?;
        anyhow::ensure!(
            graph.door.flushes() == 3,
            "round {round}: the two updates were not written by one flush: {} flushes began",
            graph.door.flushes()
        );

        // The last writer is answered after its change and those before it are made.
        anyhow::ensure!(
            read_when_answered == second_value,
            "round {round}: the last writer of the log was answered while the node held {read_when_answered:?}"
        );

        // The turns were given back in the order of the log, each with its own change made.
        let wanted: Vec<_> = [0, 9, 1, 2]
            .into_iter()
            .map(|value| (PropertyValue::from(value), Some(PropertyValue::from(value))))
            .collect();
        let given_back = graph.turns_given_back();
        anyhow::ensure!(
            given_back == wanted,
            "round {round}: the turns were given back as (carried, held) {given_back:?}, and the order of the log with each change made is {wanted:?}"
        );

        // A read holds what the last write of the log says.
        let before = value_in(&graph.engine).await?;
        anyhow::ensure!(
            before == second_value,
            "round {round}: the engine holds {before:?}, and the last write of the node in the log gives {second_value:?}"
        );

        // The same read after a restart.
        let restarted = open_the_graph(folder.path()).await?;
        restarted.engine.recover().await.map_err(engine_error)?;
        let after = value_in(&restarted.engine).await?;
        anyhow::ensure!(
            after == before,
            "round {round}: a read held {before:?} before the restart and {after:?} after it"
        );
    }
    Ok(())
}

/// A caller that goes away while its writer waits for its turn loses its answer, not its write:
/// the entry is in the log, so the engine holds it too, now and not only after a restart.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_write_whose_caller_goes_away_while_it_waits_its_turn_is_still_applied() -> Result<()> {
    let folder = tempfile::tempdir()?;
    let graph = open_the_graph(folder.path()).await?;
    // A writer before it that keeps its turn until the test lets it go.
    let (let_go, go) = tokio::sync::oneshot::channel::<()>();
    let before = tokio::spawn({
        let writer = graph.writer.clone();
        async move {
            let (_, turn) = writer.append_all_durable(vec![node("before")]).await?;
            let _ = go.await;
            drop(turn);
            anyhow::Ok(())
        }
    });
    tokio::time::timeout(WAIT, async {
        while graph.door.flushes() < 1 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the writer before was not written");
    let caller = tokio::spawn({
        let engine = Arc::clone(&graph.engine);
        async move { engine.insert_node(node_with(1)).await.map_err(engine_error) }
    });
    tokio::time::timeout(WAIT, async {
        while graph.door.flushes() < 2 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the write was not flushed");
    caller.abort();
    assert!(caller.await.is_err(), "the caller was not stopped");
    let_go.send(()).expect("the writer before is there");
    before.await??;

    tokio::time::timeout(WAIT, async {
        while value_in(&graph.engine).await.is_err() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the write is in the log and the engine never applied it");
    Ok(())
}

/// A writer that keeps its turn until the test lets it go.
struct Holder {
    answer: Writer,
    let_go: Option<tokio::sync::oneshot::Sender<()>>,
    /// Set once the writer has its answer.
    answered: Arc<AtomicBool>,
}

/// A writer that asks for `operations` and keeps its turn.
fn hold(log: &Log, operations: Vec<UnifiedWALOperation>) -> Holder {
    let writer = log.writer.clone();
    let (let_go, go) = tokio::sync::oneshot::channel();
    let answered = Arc::new(AtomicBool::new(false));
    let task = tokio::spawn({
        let answered = Arc::clone(&answered);
        async move {
            let (first, turn) = writer.append_all_durable(operations).await?;
            answered.store(true, Ordering::SeqCst);
            // A writer that is stopped gives its turn back as it goes.
            let _ = go.await;
            drop(turn);
            Ok(first)
        }
    });
    Holder {
        answer: task,
        let_go: Some(let_go),
        answered,
    }
}

impl Holder {
    /// Let the writer give its turn back.
    fn let_go(&mut self) {
        self.let_go = None;
    }

    fn is_answered(&self) -> bool {
        self.answered.load(Ordering::SeqCst)
    }
}

/// The writer that queued behind a held flush is answered with `1`, and the log holds the
/// first writer's request and its own: nothing else was written.
async fn the_writer_behind_is_written_after_the_door_opens(
    log: &Log,
    behind: Writer,
) -> Result<()> {
    assert_eq!(answer(behind).await?, 1);
    assert_eq!(seen(log).await?, (2, nodes(&[(0, "first"), (1, "behind")])));
    Ok(())
}

/// Waits until the writer has its answer. A failure if it does not in time.
async fn answered(holder: &Holder) {
    tokio::time::timeout(WAIT, async {
        while !holder.is_answered() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("a writer was not answered");
}

/// A writer of a flush returns from the log only when every writer before it has given its turn
/// back. A writer that keeps its turn keeps the ones behind it waiting, until it gives it back.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_writer_is_answered_after_the_writers_before_it_gave_their_turns_back() -> Result<()> {
    for on in EVERYWHERE {
        let log = a_log_behind_a_door(on).await?;
        // The first flush waits at the door; two writers queue behind it. Each keeps its turn.
        log.door.shut();
        let mut first = hold(&log, vec![node("first")]);
        held(&log).await;
        let mut behind = Vec::new();
        for name in ["b", "c"] {
            behind.push(hold(&log, vec![node(name)]));
            in_flight(&log, 1 + behind.len()).await;
        }
        log.door.open();

        answered(&first).await;
        // The first keeps its turn: the two behind it are written by now, and are not answered.
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(
            behind.iter().all(|writer| !writer.is_answered()),
            "{on:?}: a writer behind one that keeps its turn was answered"
        );

        first.let_go();
        answered(&behind[0]).await;
        assert!(
            !behind[1].is_answered(),
            "{on:?}: the third writer was answered before the second gave its turn back"
        );
        behind[0].let_go();
        answered(&behind[1]).await;
        behind[1].let_go();
        assert_eq!(answer(first.answer).await?, 0);
        assert_eq!(
            answers(behind.into_iter().map(|writer| writer.answer)).await?,
            [1, 2]
        );
    }
    Ok(())
}

/// A writer that is answered and goes away before it gives its turn back holds no later writer
/// back. Its operations are done: nothing will be changed for them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_writer_that_goes_away_after_its_answer_holds_no_later_writer_back() -> Result<()> {
    for on in EVERYWHERE {
        let log = a_log_behind_a_door(on).await?;
        // The first flush waits at the door; one writer queues behind it.
        log.door.shut();
        let first = hold(&log, vec![node("first")]);
        held(&log).await;
        let behind = writers_in_order(&log, &[&["behind"]]).await.remove(0);
        log.door.open();

        answered(&first).await;
        first.answer.abort();
        assert!(
            first.answer.await.is_err(),
            "{on:?}: the writer was not stopped"
        );
        the_writer_behind_is_written_after_the_door_opens(&log, behind).await?;
    }
    Ok(())
}

/// A failed flush is the answer of every writer in it at once, also while the writer before it
/// in the log keeps its turn.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_failed_flush_is_answered_at_once_while_the_writer_before_it_keeps_its_turn() -> Result<()>
{
    for on in EVERYWHERE {
        let log = a_log_behind_a_door(on).await?;
        // The first flush waits at the door; one writer queues behind it.
        log.door.shut();
        let mut first = hold(&log, vec![node("first")]);
        held(&log).await;
        // The flush after the first waits at the door too.
        log.door.shut();
        let behind = writers_in_order(&log, &[&["behind"]]).await.remove(0);
        log.door.open();

        answered(&first).await;
        held(&log).await;
        log.door.fail_the_waiting();
        log.door.open();
        answer(behind)
            .await
            .expect_err("a writer was told that a failed flush succeeded");
        first.let_go();
        assert_eq!(answer(first.answer).await?, 0);
    }
    Ok(())
}
