// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Rows without a vector beside rows with one: the table flushes, and no row is lost, undone or
//! brought back by a flush or a restart (TD-FLUSH-9, TD-NOVA-1).
//!
//! The write buffer is shared by a process, so every restart is a new process.

use std::path::Path;
use std::process::Command;

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::{TestPgServer, pipe_rows};

const TENANT: &str = "proximadb";
const DIR: &str = "FLUSH_FIXTURE_DIR";
const TABLE: &str = "docs";

struct Check {
    server: TestPgServer,
    fails: Vec<String>,
}

impl Check {
    async fn on(dir: &Path) -> Self {
        let server = TestPgServer::start_in_dir(dir.to_path_buf()).await;
        Self {
            server: server.expect("start server"),
            fails: Vec::new(),
        }
    }

    async fn create(&self, engine: &str) {
        let (http, base) = self.server.rest_client().expect("REST client");
        http.post(format!("{base}/api/v2/collections"))
            .header("X-Tenant-ID", TENANT)
            .json(&serde_json::json!({"name": TABLE, "dimension": 2, "engine": engine}))
            .send()
            .await
            .and_then(|r| r.error_for_status())
            .expect("create");
    }

    async fn run(&self, sql: &str) {
        let client = self.server.connect_as(TENANT).await.expect("connect");
        client
            .simple_query(sql)
            .await
            .unwrap_or_else(|e| panic!("{sql}: {}", pg_server::db_err(&e)));
    }

    async fn flush(&mut self, when: &str) {
        let db = self.server.db();
        if let Err(e) = db.force_flush_tenant_collection(TENANT, TABLE).await {
            self.fails.push(format!("{when}: {e:#}"));
        }
        let left = log_files(&self.server);
        if left != 0 {
            self.fails
                .push(format!("{when}: {left} log files are left"));
        }
    }

    /// `rows` (oid|tag) by scan and by key; those but `a`, which has no vector, by search.
    async fn expect(&mut self, rows: &[&str], when: &str) {
        let client = self.server.connect_as(TENANT).await.expect("connect");
        let tagged = |raw: Vec<String>| -> Vec<String> {
            raw.iter()
                .map(|row| {
                    let (oid, props) = row.split_once('|').unwrap_or((row, "{}"));
                    let props: serde_json::Value = serde_json::from_str(props).unwrap_or_default();
                    format!("{oid}|{}", props["tag"].as_str().unwrap_or("?"))
                })
                .collect()
        };
        let mut fails = Vec::new();
        let mut fails_by_id = Vec::new();
        let mut same = |what: &str, got: Vec<String>, want: Vec<&str>| {
            if got != want {
                fails.push(format!("{when}, {what}: want {want:?}, got {got:?}"));
            }
        };
        let scan = pipe_rows(
            &client,
            &format!("SELECT oid, props FROM {TABLE} ORDER BY oid"),
        )
        .await;
        same("scan", tagged(scan), rows.to_vec());
        for oid in ["a", "b", "c", "d"] {
            let sql = format!("SELECT oid, props FROM {TABLE} WHERE oid = '{oid}'");
            let want = rows
                .iter()
                .filter(|r| r.starts_with(oid))
                .copied()
                .collect();
            same(oid, tagged(pipe_rows(&client, &sql).await), want);
            let there = rows.iter().any(|r| r.starts_with(oid));
            if rest_has(&self.server, oid).await != there {
                fails_by_id.push(format!("{when}, REST get {oid}: want found = {there}"));
            }
        }
        let null = format!("SELECT oid FROM {TABLE} WHERE embedding IS NULL");
        same(
            "without a vector",
            pipe_rows(&client, &null).await,
            vec!["a"],
        );
        let near = format!("SELECT id FROM {TABLE} ORDER BY embedding <-> '[1,0]' LIMIT 9");
        let mut near = pipe_rows(&client, &near).await;
        near.sort();
        let with: Vec<&str> = rows.iter().map(|r| &r[..1]).filter(|r| *r != "a").collect();
        same("SQL search", near, with.clone());
        same("REST search", rest_search(&self.server, when).await, with);
        self.fails.extend(fails);
        self.fails.extend(fails_by_id);
    }

    async fn end(self) {
        self.server.shutdown().await;
        assert!(self.fails.is_empty(), "\n{}", self.fails.join("\n"));
    }
}

/// Every INSERT, UPDATE and DELETE is one log file until its rows are in a segment.
fn log_files(server: &TestPgServer) -> usize {
    walkdir::WalkDir::new(server.data_dir())
        .into_iter()
        .filter_map(Result::ok)
        .filter(|f| f.path().extension().is_some_and(|x| x == "bcwal"))
        .count()
}

/// Whether REST finds the row by its id.
async fn rest_has(server: &TestPgServer, oid: &str) -> bool {
    let (http, base) = server.rest_client().expect("REST client");
    let answer = http
        .get(format!("{base}/api/v2/collections/{TABLE}/records/{oid}"))
        .header("X-Tenant-ID", TENANT)
        .send()
        .await
        .expect("send get");
    match answer.status().as_u16() {
        200 => true,
        404 => false,
        other => panic!("get {oid}: {other}"),
    }
}

async fn rest_search(server: &TestPgServer, when: &str) -> Vec<String> {
    let (http, base) = server.rest_client().expect("REST client");
    // `top_k` is part of the query cache's key: a different one per call.
    let top_k = 9 + when.len();
    let body: serde_json::Value = http
        .post(format!("{base}/api/v2/collections/{TABLE}/search"))
        .header("X-Tenant-ID", TENANT)
        .json(&serde_json::json!({"vector": [1.0, 0.0], "top_k": top_k}))
        .send()
        .await
        .expect("send search")
        .json()
        .await
        .expect("search answers JSON");
    let mut ids: Vec<String> = body["results"]
        .as_array()
        .unwrap_or_else(|| panic!("search: {body}"))
        .iter()
        .map(|hit| hit["id"].as_str().unwrap_or("?").to_string())
        .collect();
    ids.sort();
    ids
}

/// The first segment has no vector at all; a later one has.
async fn a_table_can_start_without_vectors(engine: &str) {
    let tmp = tempfile::tempdir().expect("temp dir");
    let mut check = Check::on(tmp.path()).await;
    check.create(engine).await;
    let rows = "('a', NULL, '{\"tag\":\"1\"}')";
    let insert = format!("INSERT INTO {TABLE} (oid, embedding, props) VALUES");
    check.run(&format!("{insert} {rows}")).await;
    check.flush("first flush").await;
    check.expect(&["a|1"], "no vector yet").await;
    let rows = "('b', '[1,0]', '{\"tag\":\"1\"}')";
    check.run(&format!("{insert} {rows}")).await;
    check.flush("second flush").await;
    check.expect(&["a|1", "b|1"], "one vector").await;
    check.end().await;
}

/// With `flushed`, the changes are in a segment before the restart; without it, in the log only.
async fn rows_survive(test: &str, engine: &str, flushed: bool) {
    let second = ["a|2", "b|2", "d|1"];
    if let Ok(dir) = std::env::var(DIR) {
        let mut check = Check::on(Path::new(&dir)).await;
        check.expect(&second, "restarted").await;
        check.flush("flush after the restart").await;
        check.expect(&second, "flushed after the restart").await;
        return check.end().await;
    }

    let tmp = tempfile::tempdir().expect("temp dir");
    let mut check = Check::on(tmp.path()).await;
    check.create(engine).await;
    check
        .run(&format!(
            "INSERT INTO {TABLE} (oid, embedding, props) VALUES \
             ('a', NULL, '{{\"tag\":\"1\"}}'), ('b', '[1,0]', '{{\"tag\":\"1\"}}'), \
             ('c', '[0,1]', '{{\"tag\":\"1\"}}'), ('d', '[2,0]', '{{\"tag\":\"1\"}}')"
        ))
        .await;
    let first = ["a|1", "b|1", "c|1", "d|1"];
    check.expect(&first, "written").await;
    check.flush("first flush").await;
    check.expect(&first, "first flushed").await;

    for oid in ["a", "b"] {
        let sql = format!("UPDATE {TABLE} SET props = '{{\"tag\":\"2\"}}' WHERE oid = '{oid}'");
        check.run(&sql).await;
    }
    check
        .run(&format!("DELETE FROM {TABLE} WHERE oid = 'c'"))
        .await;
    check.expect(&second, "changed").await;
    if flushed {
        check.flush("second flush").await;
        check.expect(&second, "changed and flushed").await;
    }
    check.end().await;

    for boot in ["first", "second"] {
        let output = Command::new(std::env::current_exe().expect("test executable"))
            .args(["--exact", test, "--nocapture"])
            .env(DIR, tmp.path())
            .output()
            .expect("start the next process");
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && text.contains("test result: ok. 1 passed"),
            "{boot} restart: {text}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sst_flushes_rows_without_a_vector() {
    rows_survive("sst_flushes_rows_without_a_vector", "sst", true).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sst_restarts_with_an_unflushed_delete() {
    rows_survive("sst_restarts_with_an_unflushed_delete", "sst", false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn helix_flushes_rows_without_a_vector() {
    rows_survive("helix_flushes_rows_without_a_vector", "helix", true).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn helix_restarts_with_an_unflushed_delete() {
    rows_survive("helix_restarts_with_an_unflushed_delete", "helix", false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn nova_flushes_rows_without_a_vector() {
    rows_survive("nova_flushes_rows_without_a_vector", "nova", true).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn nova_restarts_with_an_unflushed_delete() {
    rows_survive("nova_restarts_with_an_unflushed_delete", "nova", false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sst_starts_without_vectors() {
    a_table_can_start_without_vectors("sst").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn helix_starts_without_vectors() {
    a_table_can_start_without_vectors("helix").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn nova_starts_without_vectors() {
    a_table_can_start_without_vectors("nova").await;
}
