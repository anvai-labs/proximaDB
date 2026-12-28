/*
 * Copyright 2025 Vijaykumar Singh
 * (Apache-2.0)
 */

//! A checkpoint writes a snapshot and deletes the log before it, so from then on the snapshot
//! is the only copy of those writes. In the root crate for its real log, like
//! `orion_recovery_tests`.

use crate::graph::service::GraphOperationsService;
use crate::proto::proximadb_v1::CreateGraphRequest;
use crate::services::graph_collection::GraphCollectionService;
use proximadb_graph_model::{Edge, Node, PropertyValue, property_value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

const SCOPE: &str = "PROXIMADB_GRAPH_CANONICAL_REPLAY_SCOPE";
const SEGMENT_MB: &str = "PROXIMADB_GRAPH_WAL_SEGMENT_MB";
/// Of 20 KB each: about three log segments of 1 MB.
const NODES: usize = 120;

fn node(id: String) -> Node {
    let value = Some(property_value::Value::StringValue("x".repeat(20 * 1024)));
    Node {
        id,
        labels: vec!["T".to_string()],
        properties: HashMap::from([("blob".to_string(), PropertyValue { value })]),
        embedding: None,
        created_at_ms: 0,
        updated_at_ms: 0,
    }
}

/// A graph after a checkpoint that deleted the first part of its log.
struct Checkpointed {
    tmp: tempfile::TempDir,
    collections: Arc<GraphCollectionService>,
}

impl Checkpointed {
    async fn new(gid: &str) -> Self {
        // SAFETY: nextest runs each test in its own process.
        unsafe {
            std::env::set_var(SEGMENT_MB, "1");
            std::env::set_var(SCOPE, "1");
        }
        let tmp = tempfile::tempdir().expect("tempdir");
        let list = tmp.path().join("graph_collections.json");
        let collections = Arc::new(GraphCollectionService::new_with_path(list));
        let graph = Self { tmp, collections };
        let svc = graph.open();
        svc.create_graph_collection(CreateGraphRequest {
            graph_id: gid.to_string(),
            name: None,
            description: None,
            schema: None,
            storage_config: None,
            engine_config: None,
            access_control: None,
        })
        .await
        .expect("create");
        for i in 0..NODES {
            svc.create_node(gid, node(format!("n{i}")))
                .await
                .expect("node");
        }
        let edge = Edge {
            id: "e".to_string(),
            from_node_id: "n0".to_string(),
            to_node_id: "n1".to_string(),
            edge_type: "T".to_string(),
            ..Default::default()
        };
        svc.create_edge(gid, edge).await.expect("edge");
        svc.flush_wal(gid).await.expect("the checkpoint");
        assert!(
            graph.files("wal_00000000.log").is_empty(),
            "the log was not cut"
        );
        assert_eq!(graph.files(".bin.zst").len(), 1, "one snapshot");
        graph
    }

    fn open(&self) -> GraphOperationsService {
        let mut svc = GraphOperationsService::new_with_collection_service(self.collections.clone());
        svc.set_base_storage_url(format!("file://{}", self.tmp.path().display()));
        svc
    }

    fn files(&self, ending: &str) -> Vec<PathBuf> {
        let mut found = Vec::new();
        let mut folders = vec![self.tmp.path().to_path_buf()];
        while let Some(folder) = folders.pop() {
            for entry in std::fs::read_dir(folder).expect("a folder") {
                let path = entry.expect("an entry").path();
                if path.is_dir() {
                    folders.push(path);
                } else if path.to_string_lossy().ends_with(ending) {
                    found.push(path);
                }
            }
        }
        found
    }
}

async fn nodes_there(svc: &GraphOperationsService, gid: &str) -> usize {
    let mut there = 0;
    for i in 0..NODES {
        there += usize::from(matches!(
            svc.get_node(gid, &format!("n{i}")).await,
            Ok(Some(_))
        ));
    }
    there
}

/// Starts while the snapshot cannot be read, writes, makes a checkpoint, and starts again
/// after `repair`: every node must be there then, and the first start must have failed.
async fn stops_and_keeps_every_node(graph: &Checkpointed, gid: &str, repair: impl FnOnce()) {
    let svc = graph.open();
    let started = svc.recover_all_graphs().await;
    let served = nodes_there(&svc, gid).await;
    let written = svc
        .create_node(gid, node("later".to_string()))
        .await
        .is_ok();
    let checkpoint = svc.flush_wal(gid).await.is_ok();
    drop(svc);
    repair();
    let svc = graph.open();
    let next = svc.recover_all_graphs().await;
    let kept = nodes_there(&svc, gid).await;
    let said = format!(
        "start {started:?}, {served} of {NODES} nodes served, a write {written}, a checkpoint \
         {checkpoint}; the next start {next:?}, {kept} of {NODES} nodes"
    );
    assert_eq!(kept, NODES, "{said}");
    let error = started.expect_err(&said).to_string();
    for part in [gid, "snapshots", "unreadable-wal.md"] {
        assert!(error.contains(part), "{part} is not in: {error}");
    }
}

/// The log before a snapshot is gone, so what is left of it is not the graph.
#[tokio::test]
async fn a_damaged_snapshot_stops_the_start_and_no_node_is_lost() {
    let gid = "damaged_snapshot";
    let graph = Checkpointed::new(gid).await;
    let path = graph.files(".bin.zst").remove(0);
    let whole = std::fs::read(&path).expect("the snapshot");
    std::fs::write(&path, &whole[..whole.len() / 2]).expect("the damaged snapshot");
    stops_and_keeps_every_node(&graph, gid, || {
        std::fs::write(&path, &whole).expect("the snapshot from a backup");
    })
    .await;
}

/// A folder that cannot be listed is not a graph without a snapshot.
#[cfg(unix)]
#[tokio::test]
async fn snapshots_that_cannot_be_listed_stop_the_start() {
    use std::os::unix::fs::PermissionsExt as _;
    let gid = "unlisted_snapshots";
    let graph = Checkpointed::new(gid).await;
    let path = graph.files(".bin.zst").remove(0);
    let folder = path.parent().expect("a folder");
    let allow = |mode| {
        let mode = std::fs::Permissions::from_mode(mode);
        std::fs::set_permissions(folder, mode).expect("permissions");
    };
    allow(0o000);
    assert!(std::fs::read_dir(folder).is_err(), "run by root");
    stops_and_keeps_every_node(&graph, gid, || allow(0o755)).await;
}

/// The setting decides whether checkpoints are written. A start without it still reads the
/// one that is there, as when a server opens the directory of the Python package.
#[tokio::test]
async fn a_start_without_the_checkpoint_setting_reads_the_snapshot() {
    let gid = "setting_off";
    let graph = Checkpointed::new(gid).await;
    // SAFETY: as in `Checkpointed::new`.
    unsafe { std::env::remove_var(SCOPE) };
    let svc = graph.open();
    svc.recover_all_graphs().await.expect("the start");
    assert_eq!(nodes_there(&svc, gid).await, NODES);
}

/// A snapshot that was moved aside cannot be told from one that was never written: the start
/// replays what is left of the log, which has no write before the last checkpoint, and answers
/// success. The page forbids moving a snapshot aside. TD-WAL-7.
#[ignore = "TD-WAL-7: closed when the catalog records a graph's snapshot (ADR-108)"]
#[tokio::test]
async fn a_snapshot_moved_aside_is_missed() {
    let gid = "moved_snapshot";
    let graph = Checkpointed::new(gid).await;
    let path = graph.files(".bin.zst").remove(0);
    std::fs::remove_file(&path).expect("moved aside by hand");
    let svc = graph.open();
    let started = svc.recover_all_graphs().await;
    let served = nodes_there(&svc, gid).await;
    assert!(
        started.is_err(),
        "{served} of {NODES} nodes served after the snapshot was moved aside"
    );
}
