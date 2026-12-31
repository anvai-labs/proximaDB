// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! TD-FLUSH-8: a drop removes one table's data: the rows it still holds in the write buffer,
//! and its log.
//!
//! Before, a drop removed the collection's files and its catalog entry, and left its log under
//! the data directory. The flush driver reported an id it could not resolve on every tick.

#[path = "common/pg_server.rs"]
mod pg_server;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use pg_server::TestPgServer;
use proximadb::storage::persistence::write_ahead_log::WriteAheadLogManager;
use proximadb::storage::persistence::write_ahead_log::config::WALConfig;
use proximadb_records::{EmbeddingCell, ProximaRecord};
use serde_json::json;

/// The folders of a log under `root` that are named `name`: those that hold a log segment.
/// Other things of a server are kept in folders named by the same number.
fn log_folders(root: &Path, name: &str) -> Vec<PathBuf> {
    walkdir::WalkDir::new(root)
        .into_iter()
        .filter_map(|entry| entry.ok().filter(|entry| entry.file_type().is_dir()))
        .filter(|entry| entry.file_name().to_string_lossy() == name)
        .map(|entry| entry.into_path())
        .filter(|folder| {
            walkdir::WalkDir::new(folder)
                .into_iter()
                .filter_map(|entry| entry.ok())
                .any(|entry| entry.path().extension().is_some_and(|ext| ext == "bcwal"))
        })
        .collect()
}

async fn wait_until(what: &str, limit: Duration, holds: impl Fn() -> bool) {
    let start = Instant::now();
    while !holds() {
        assert!(
            start.elapsed() < limit,
            "{what} did not happen within {limit:?}"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

/// A collection over REST with five rows that are not flushed. Answers with its id.
async fn create_with_rows(http: &reqwest::Client, base: &str, name: &str) -> String {
    let created: serde_json::Value = http
        .post(format!("{base}/api/v2/collections"))
        .json(&json!({"name": name, "dimension": 3, "engine": "sst"}))
        .send()
        .await
        .expect("create")
        .json()
        .await
        .expect("the answer of the create");
    let id = created["collection_id"]
        .as_str()
        .unwrap_or_else(|| panic!("the create answers no collection id: {created}"))
        .to_string();
    let records: Vec<_> = (0..5)
        .map(|i| json!({"id": format!("r{i}"), "vector": [0.1, 0.2, 0.3]}))
        .collect();
    let inserted = http
        .post(format!("{base}/api/v2/collections/{name}/records/batch"))
        .json(&json!({"records": records}))
        .send()
        .await
        .expect("insert");
    let status = inserted.status();
    let body = inserted.text().await.unwrap_or_default();
    assert!(status.is_success(), "insert: {status} {body}");
    id
}

/// The counter of ids the flush driver could not resolve, for `id`, as the metrics endpoint
/// answers it.
async fn unresolved(http: &reqwest::Client, base: &str, id: &str) -> Option<f64> {
    let text = http
        .get(format!("{base}/metrics/prometheus"))
        .send()
        .await
        .expect("the metrics")
        .text()
        .await
        .expect("the metrics as text");
    let counter = format!("proximadb_wal_flush_catalog_unresolved_total{{collection=\"{id}\"}}");
    text.lines()
        .find(|line| line.starts_with(&counter))
        .and_then(|line| line.rsplit(' ').next())
        .and_then(|value| value.parse().ok())
}

/// The ids that have unflushed rows in the write buffer of `server`.
async fn unflushed_ids(server: &TestPgServer) -> Vec<String> {
    let log_state = server.db().wal_context().await;
    log_state
        .write_buffer()
        .expect("the server has a write buffer")
        .list_collections_with_unflushed_data()
        .await
}

/// A drop removes the log of the collection with its other data, and a start on the same
/// directory brings nothing of it back.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_drop_removes_the_log_and_a_start_brings_nothing_back_e2e() {
    let server = TestPgServer::start().await.expect("start the server");
    let (http, base) = server.rest_client().expect("a REST client");
    let name = server.unique_name("dropped_with_log");
    let id = create_with_rows(&http, &base, &name).await;
    let data_dir = server.data_dir().to_path_buf();
    assert!(
        !log_folders(&data_dir, &id).is_empty(),
        "the log of the rows that are not flushed is under the data directory"
    );
    assert!(
        unflushed_ids(&server).await.contains(&id),
        "the rows are in the write buffer"
    );

    let dropped = http
        .delete(format!("{base}/api/v2/collections/{name}"))
        .send()
        .await
        .expect("the drop");
    let status = dropped.status();
    let body = dropped.text().await.unwrap_or_default();
    assert!(status.is_success(), "the drop: {status} {body}");
    wait_until(
        "the folder of the log goes",
        Duration::from_secs(10),
        || log_folders(&data_dir, &id).is_empty(),
    )
    .await;
    assert!(
        !unflushed_ids(&server).await.contains(&id),
        "the rows of the dropped collection left the write buffer"
    );

    let server = server
        .restart_with(Duration::from_secs(1), |_| {})
        .await
        .expect("start again on the same directory");
    let (http, base) = server.rest_client().expect("a REST client");
    let listed = http
        .get(format!("{base}/api/v2/collections"))
        .send()
        .await
        .expect("the list of collections")
        .text()
        .await
        .expect("the list as text");
    assert!(
        !listed.contains(name.as_str()),
        "a collection that was dropped is not listed after a start: {listed}"
    );
    assert!(
        log_folders(&data_dir, &id).is_empty(),
        "nothing of the dropped collection came back with the start"
    );
}

/// Rows in the write buffer under an id the catalog does not know are reported by the flush
/// driver once, not on every tick, and nothing of them is removed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_flush_driver_reports_an_unknown_id_once_and_removes_nothing_e2e() {
    let server = TestPgServer::start_with(|cfg| {
        cfg.storage.wal_config.flush_interval_secs = 4;
    })
    .await
    .expect("start the server");
    let (http, base) = server.rest_client().expect("a REST client");
    let name = server.unique_name("beside_the_orphan");
    let id = create_with_rows(&http, &base, &name).await;
    let data_dir = server.data_dir().to_path_buf();
    let folders = log_folders(&data_dir, &id);
    let log_base = folders
        .first()
        .and_then(|folder| folder.parent())
        .expect("the log is under the data directory");

    // A write under an id no collection has, by a log manager of the server's own log state:
    // its rows are in the server's write buffer and its log is beside the other one.
    let orphan = "99999991";
    let mut config = WALConfig::default();
    config.multi_disk.data_directories = vec![format!("file://{}", log_base.display())];
    let writer = WriteAheadLogManager::new(server.db().wal_context().await, config)
        .await
        .expect("a log manager");
    let record = ProximaRecord {
        oid: "left".to_string(),
        embeddings: vec![EmbeddingCell::new_fp32(
            "test",
            "dense_vector",
            3,
            vec![0.1, 0.2, 0.3],
        )],
        ..Default::default()
    };
    writer
        .write_vector_batch_native_arc(orphan, Arc::new(vec![record]))
        .await
        .expect("the write under the unknown id");
    assert!(
        !log_folders(&data_dir, orphan).is_empty(),
        "the orphan's log is under the data directory"
    );

    let start = Instant::now();
    let mut counted = None;
    while counted.is_none() {
        assert!(
            start.elapsed() < Duration::from_secs(90),
            "the flush driver did not report the unknown id within 90 s"
        );
        tokio::time::sleep(Duration::from_millis(500)).await;
        counted = unresolved(&http, &base, orphan).await;
    }
    // Several ticks later it has still been reported once, and its log is there.
    tokio::time::sleep(Duration::from_secs(12)).await;
    assert_eq!(unresolved(&http, &base, orphan).await, Some(1.0));
    assert!(
        !log_folders(&data_dir, orphan).is_empty(),
        "the log under the unknown id stays"
    );
}
