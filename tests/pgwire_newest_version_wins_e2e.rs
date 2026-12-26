// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! The last write of a row is what every read returns, after a flush and after a compaction.
//!
//! * TD-MVCCRES-1: compaction kept the oldest copy of an updated row.
//! * TD-MVCCRES-2: a row written without a vector hid the copy that added one, and the next
//!   update was built on it, so the vector was lost.
//! * TD-MVCCRES-4: a write that carried an older time than the stored row was lost.
//!
//! The write buffer is shared by a process, so run these with one process per test (nextest).

#[path = "common/pg_server.rs"]
mod pg_server;

use std::sync::atomic::{AtomicU32, Ordering};

use pg_server::{TestPgServer, pipe_rows};
use proximadb::proto::proximadb_v2::proxima_record_service_client::ProximaRecordServiceClient;
use proximadb::proto::proximadb_v2::{
    BatchWriteMode, ColumnDataType, ProximaRecord, ProximaRecordBatch, TypedValue, typed_value,
};

const TENANT: &str = "proximadb";

/// Every REST search asks for its own `top_k`, above the row count. It is part of the query
/// cache's key, so no search can be answered from the one before a flush.
static NEXT_TOP_K: AtomicU32 = AtomicU32::new(9);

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

    /// Compacts the smallest segments until `target` are left.
    async fn compact_to(&self, target: usize) -> serde_json::Value {
        let (http, base) = self.server.rest_client().expect("REST client");
        let response = http
            .post(format!("{base}/api/v2/collections/{}/compact", self.name))
            .header("X-Tenant-ID", TENANT)
            .json(&serde_json::json!({"full": true, "target_segments": target}))
            .send()
            .await
            .expect("send compact");
        let status = response.status();
        let body = response.text().await.expect("compact body");
        assert!(status.is_success(), "compact: {status} {body}");
        serde_json::from_str(&body).expect("compact answers JSON")
    }

    /// Write one row over gRPC with the client's own creation and expiry times.
    async fn grpc_upsert(
        &self,
        id: &str,
        tag: &str,
        vector: [f32; 2],
        timestamp_ms: i64,
        expires_at_ms: Option<i64>,
    ) {
        let mut client = ProximaRecordServiceClient::connect(self.server.grpc_endpoint())
            .await
            .expect("gRPC client");
        let tag = TypedValue {
            declared_type: ColumnDataType::Text as i32,
            value: Some(typed_value::Value::TextValue(tag.to_string())),
        };
        let mut request = tonic::Request::new(ProximaRecordBatch {
            collection_id: self.name.clone(),
            records: vec![ProximaRecord {
                id: id.to_string(),
                vector: vector.to_vec(),
                props: [("tag".to_string(), tag)].into(),
                timestamp_ms,
                expires_at_ms,
                ..Default::default()
            }],
            write_mode: BatchWriteMode::Upsert as i32,
            return_errors: true,
            ..Default::default()
        });
        request
            .metadata_mut()
            .insert("x-tenant-id", TENANT.parse().expect("tenant"));
        let answer = client.upsert_records(request).await.expect("gRPC upsert");
        let answer = answer.into_inner();
        assert!(answer.success && answer.success_count == 1, "{answer:?}");
    }

    /// All rows (id|tag, by id) of a REST search. SQL searches a table by an exact
    /// scan; this one merges the hits of the write buffer, the storage engine and, when one is on,
    /// the index.
    async fn rest_search(&self) -> Vec<String> {
        let (http, base) = self.server.rest_client().expect("REST client");
        let top_k = NEXT_TOP_K.fetch_add(1, Ordering::Relaxed);
        let response = http
            .post(format!("{base}/api/v2/collections/{}/search", self.name))
            .header("X-Tenant-ID", TENANT)
            .json(&serde_json::json!({"vector": [1.0, 0.0], "top_k": top_k}))
            .send()
            .await
            .expect("send search");
        let status = response.status();
        let body: serde_json::Value = response.json().await.expect("search answers JSON");
        assert!(status.is_success(), "search: {status} {body}");
        let hits = body["results"].as_array().expect("results");
        let mut rows: Vec<String> = hits
            .iter()
            .map(|hit| {
                let [id, tag] =
                    [&hit["id"], &hit["props"]["tag"]["value"]].map(|v| v.as_str().unwrap_or("?"));
                format!("{id}|{tag}")
            })
            .collect();
        rows.sort();
        rows
    }

    /// The reads that return row `a`.
    async fn who_returns_a(&self) -> Vec<&'static str> {
        let client = self.server.connect_as(TENANT).await.expect("connect");
        let by_key = format!("SELECT id FROM {} WHERE id = 'a'", self.name);
        let scan = format!("SELECT id FROM {}", self.name);
        let filtered = format!("{scan} WHERE tag = '1'");
        let is_a = |row: &String| row == "a" || row.starts_with("a|");
        [
            ("search", self.rest_search().await),
            ("by key", pipe_rows(&client, &by_key).await),
            ("scan", pipe_rows(&client, &scan).await),
            ("filtered scan", pipe_rows(&client, &filtered).await),
        ]
        .into_iter()
        .filter(|(_, rows)| rows.iter().any(is_a))
        .map(|(read, _)| read)
        .collect()
    }

    /// `rows` (id|tag|embedding) by scan and by key, their id|tag by REST search, and `nearest`
    /// (id|distance to [1,0]).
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
        let id_and_tag: Vec<&str> = rows
            .iter()
            .map(|row| row.rsplit_once('|').expect("id|tag|embedding").0)
            .collect();
        assert_eq!(self.rest_search().await, id_and_tag, "REST search, {when}");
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

    let report = table.compact_to(1).await;
    assert_eq!(report["segments_before"], 3, "{report}");
    assert_eq!(report["segments_after"], 1, "{report}");
    table.expect(&rows, &nearest, "after compaction").await;

    // A second round merges a compacted segment with a fresh one.
    table
        .run("UPDATE {t} SET embedding = '[9,0]', tag = '4' WHERE id = 'a'")
        .await;
    table.flush().await;
    let report = table.compact_to(1).await;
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

/// The server's clock orders writes, whatever time the client sends with them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_write_with_an_older_client_time_is_kept() {
    let table = Table::create("timed").await;
    table
        .run("INSERT INTO {t} VALUES ('a', '1', '[4,0]'), ('b', '1', '[3,0]')")
        .await;
    table.flush().await;

    // No time at all, then a time in 2001.
    for (tag, x, timestamp_ms) in [("2", 7.0, 0), ("3", 6.0, 1_000_000_000_000)] {
        table
            .grpc_upsert("a", tag, [x, 0.0], timestamp_ms, None)
            .await;
        let (row, d) = (format!("a|{tag}|[{x},0]"), format!("a|{}", x - 1.0));
        let (rows, nearest) = ([row.as_str(), "b|1|[3,0]"], ["b|2", d.as_str()]);
        table.expect(&rows, &nearest, "written over gRPC").await;
        table.flush().await;
        table.expect(&rows, &nearest, "and flushed").await;
    }
    table.compact_to(1).await;
    let rows = ["a|3|[6,0]", "b|1|[3,0]"];
    table.expect(&rows, &["b|2", "a|5"], "compacted").await;
}

/// `timestamp` is a user's column, not the time of the write.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_timestamp_column_does_not_date_the_write() {
    let table = Table::create("stamped").await;
    table
        .run("ALTER TABLE {t} ADD COLUMN timestamp TIMESTAMP")
        .await;
    table
        .run("INSERT INTO {t} (id, tag, embedding) VALUES ('a', '1', '[4,0]')")
        .await;
    table.flush().await;
    table
        .run("UPDATE {t} SET tag = '2', timestamp = '2001-09-09 01:46:40' WHERE id = 'a'")
        .await;
    table.expect(&["a|2|[4,0]"], &["a|3"], "updated").await;
    table.flush().await;
    table.expect(&["a|2|[4,0]"], &["a|3"], "and flushed").await;
}

/// A row that expired in the write buffer hides its stored copy, which has not expired.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_expired_unflushed_row_hides_the_stored_copy() {
    let table = Table::create("expired").await;
    table
        .run("INSERT INTO {t} VALUES ('a', '1', '[4,0]'), ('b', '1', '[3,0]')")
        .await;
    table.flush().await;
    let in_2001 = Some(1_000_000_000_000);
    table.grpc_upsert("a", "2", [7.0, 0.0], 0, in_2001).await;

    let client = table.server.connect_as(TENANT).await.expect("connect");
    let by_key = format!("SELECT tag FROM {} WHERE id = 'a'", table.name);
    for when in ["unflushed", "flushed"] {
        table.expect(&["b|1|[3,0]"], &["b|2"], when).await;
        assert!(pipe_rows(&client, &by_key).await.is_empty(), "{when}");
        table.flush().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_expired_row_does_not_come_back_after_a_compaction_of_some_segments() {
    a_compaction_of_some_segments_keeps_the_newest_copy("expired").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_deleted_row_does_not_come_back_after_a_compaction_of_some_segments() {
    a_compaction_of_some_segments_keeps_the_newest_copy("deleted").await;
}

/// A compaction that does not read the segment with a row's older copy keeps the dead copy that
/// hides it (TD-MVCCRES-3). A compaction of every segment removes both.
async fn a_compaction_of_some_segments_keeps_the_newest_copy(how: &str) {
    let table = Table::create(how).await;
    // The segment with the older copy is the largest, so the compaction leaves it alone.
    // The other rows lie on the opposite side of the origin: the segment's one-bit codes would not
    // tell row a from rows on its own side.
    let others: Vec<String> = (0..2_000)
        .map(|i| format!("('n{i}', '1', '[-100,-{i}]')"))
        .collect();
    let others = others.join(",");
    table
        .run(&format!(
            "INSERT INTO {{t}} VALUES ('a', '1', '[1,0]'), {others}"
        ))
        .await;
    table.flush().await;
    // Every way to read the row finds it, so an empty answer below means something.
    let every_read = ["search", "by key", "scan", "filtered scan"];
    assert_eq!(table.who_returns_a().await, every_read);

    if how == "deleted" {
        table.run("DELETE FROM {t} WHERE id = 'a'").await;
    } else {
        let in_2001 = Some(1_000_000_000_000);
        table.grpc_upsert("a", "1", [1.0, 0.0], 0, in_2001).await;
    }
    table.flush().await;
    table
        .run("INSERT INTO {t} VALUES ('c', '1', '[2,0]')")
        .await;
    table.flush().await;
    for (target, when) in [(3, "flushed"), (2, "two of three"), (1, "all")] {
        let report = table.compact_to(target).await;
        assert_eq!(report["segments_after"], target, "{when}: {report}");
        let found = table.who_returns_a().await;
        assert!(found.is_empty(), "{when}: the row is back in {found:?}");
    }
}

/// A row whose vector moved away does not answer at its old place, in a collection made over REST
/// (TD-SST-2).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_moved_row_does_not_answer_at_its_old_place() {
    let server = TestPgServer::start().await.expect("start server");
    let name = server.unique_name("moved");
    let (http, base) = server.rest_client().expect("REST client");
    http.post(format!("{base}/api/v2/collections"))
        .header("X-Tenant-ID", TENANT)
        .json(&serde_json::json!({"name": name, "dimension": 2, "engine": "sst"}))
        .send()
        .await
        .and_then(|response| response.error_for_status())
        .expect("create collection");
    let table = Table { server, name };
    table
        .run("INSERT INTO {t} (oid, embedding) VALUES ('x', '[1,0]'), ('y', '[0,5]')")
        .await;
    assert!(table.rest_search().await.contains(&"x|?".to_string()));
    table.flush().await;
    table
        .run("UPDATE {t} SET embedding = '[-900,0]' WHERE oid = 'x'")
        .await;
    // Nearer to the query than the row's new place, and enough to fill a segment's best rows.
    let others: Vec<String> = (0..400)
        .map(|i| format!("('n{i}', '[{},{}]')", 3 + i % 7, 1 + i / 7))
        .collect();
    table
        .run(&format!(
            "INSERT INTO {{t}} (oid, embedding) VALUES {}",
            others.join(",")
        ))
        .await;
    table.flush().await;
    let found = table.rest_search().await;
    assert!(!found.contains(&"x|?".to_string()), "found {found:?}");
    assert!(found.len() > 8, "a full answer: {found:?}");
}
