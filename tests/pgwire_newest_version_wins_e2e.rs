// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! The last write of a row is what every read returns, after a flush and after a compaction.
//!
//! * TD-MVCCRES-1: compaction kept the oldest copy of an updated row.
//! * TD-MVCCRES-2: a row written without a vector hid the copy that added one, and the next
//!   update was built on it, so the vector was lost.
//!
//! The write buffer is shared by a process, so run these with one process per test (nextest).

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::{TestPgServer, pipe_rows};

const TENANT: &str = "proximadb";

struct Table {
    server: TestPgServer,
    name: String,
}

impl Table {
    async fn create(prefix: &str) -> Self {
        let server = TestPgServer::start().await.expect("start server");
        let name = server.unique_name(prefix);
        let table = Self { server, name };
        table
            .run("CREATE TABLE {t} (id TEXT PRIMARY KEY, tag TEXT, embedding VECTOR(2))")
            .await;
        table
    }

    /// Run `sql` with `{t}` as the table, on a connection of its own.
    async fn run(&self, sql: &str) {
        let client = self.server.connect_as(TENANT).await.expect("connect");
        let sql = sql.replace("{t}", &self.name);
        client
            .simple_query(&sql)
            .await
            .unwrap_or_else(|e| panic!("{sql}: {}", pg_server::db_err(&e)));
    }

    async fn flush(&self) {
        self.server
            .db()
            .force_flush_tenant_collection(TENANT, &self.name)
            .await
            .expect("flush");
    }

    async fn compact(&self) -> serde_json::Value {
        let (http, base) = self.server.rest_client().expect("REST client");
        let response = http
            .post(format!("{base}/api/v2/collections/{}/compact", self.name))
            .header("X-Tenant-ID", TENANT)
            .json(&serde_json::json!({"full": true}))
            .send()
            .await
            .expect("send compact");
        let status = response.status();
        let body = response.text().await.expect("compact body");
        assert!(status.is_success(), "compact: {status} {body}");
        serde_json::from_str(&body).expect("compact answers JSON")
    }

    /// `rows` (id|tag|embedding) by scan and by key, and `nearest` (id|distance to [1,0]).
    async fn expect(&self, rows: &[&str], nearest: &[&str], when: &str) {
        let client = self.server.connect_as(TENANT).await.expect("connect");
        let t = &self.name;
        let columns = format!("SELECT id, tag, embedding FROM {t}");
        assert_eq!(
            pipe_rows(&client, &format!("{columns} ORDER BY id")).await,
            rows,
            "scan, {when}"
        );
        for row in rows {
            let id = row.split('|').next().expect("id");
            assert_eq!(
                pipe_rows(&client, &format!("{columns} WHERE id = '{id}'")).await,
                [*row],
                "by key, {when}"
            );
        }
        let search = format!("SELECT id, embedding <-> '[1,0]' AS d FROM {t} ORDER BY d LIMIT 9");
        assert_eq!(pipe_rows(&client, &search).await, nearest, "search, {when}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn compaction_keeps_the_last_update() {
    let table = Table::create("compacted").await;
    table
        .run("INSERT INTO {t} VALUES ('a', '1', '[4,0]'), ('b', '1', '[3,0]')")
        .await;
    table.flush().await;
    for (tag, x) in [(2, 7), (3, 6)] {
        table
            .run(&format!(
                "UPDATE {{t}} SET embedding = '[{x},0]', tag = '{tag}' WHERE id = 'a'"
            ))
            .await;
        table.flush().await;
    }
    let (rows, nearest) = (["a|3|[6,0]", "b|1|[3,0]"], ["b|2", "a|5"]);
    table.expect(&rows, &nearest, "before compaction").await;

    let report = table.compact().await;
    assert_eq!(report["segments_before"], 3, "{report}");
    assert_eq!(report["segments_after"], 1, "{report}");
    table.expect(&rows, &nearest, "after compaction").await;

    // A second round merges a compacted segment with a fresh one.
    table
        .run("UPDATE {t} SET embedding = '[9,0]', tag = '4' WHERE id = 'a'")
        .await;
    table.flush().await;
    let report = table.compact().await;
    assert_eq!(report["segments_before"], 2, "{report}");
    assert_eq!(report["segments_after"], 1, "{report}");
    table
        .expect(
            &["a|4|[9,0]", "b|1|[3,0]"],
            &["b|2", "a|8"],
            "after the second compaction",
        )
        .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_vector_filled_in_later_is_kept() {
    let table = Table::create("later").await;
    table
        .run("INSERT INTO {t} VALUES ('a', '1', '[3,0]')")
        .await;
    table.run("INSERT INTO {t} VALUES ('b', '1', NULL)").await;
    table.flush().await;
    table
        .run("UPDATE {t} SET embedding = '[2,0]', tag = '2' WHERE id = 'b'")
        .await;
    let nearest = ["b|1", "a|2"];
    let rows = ["a|1|[3,0]", "b|2|[2,0]"];
    table.expect(&rows, &nearest, "filled in").await;
    table.flush().await;
    table.expect(&rows, &nearest, "filled in and flushed").await;

    table.run("UPDATE {t} SET tag = '3' WHERE id = 'b'").await;
    let rows = ["a|1|[3,0]", "b|3|[2,0]"];
    table.expect(&rows, &nearest, "updated again").await;
    table.flush().await;
    table.expect(&rows, &nearest, "updated and flushed").await;

    // The older copy without a vector must not bring the row back either.
    table.run("DELETE FROM {t} WHERE id = 'b'").await;
    table.expect(&["a|1|[3,0]"], &["a|2"], "deleted").await;
    table.flush().await;
    table
        .expect(&["a|1|[3,0]"], &["a|2"], "deleted and flushed")
        .await;
}
