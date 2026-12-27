// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Rows without a vector beside rows with one: the table flushes, and no row is lost, undone or
//! brought back by a flush or a restart (TD-FLUSH-9, TD-NOVA-1). Nor is a property changed by
//! either, and a filter finds the same rows (TD-PROPS-1).
//!
//! The write buffer is shared by a process, so every restart is a new process.

use std::path::Path;
use std::process::Command;

#[path = "common/pg_server.rs"]
mod pg_server;

use arrow_array::{Array, RecordBatch, StringArray};
use arrow_flight::Ticket;
use arrow_flight::decode::FlightRecordBatchStream;
use arrow_flight::error::FlightError;
use arrow_flight::flight_service_client::FlightServiceClient;
use futures::TryStreamExt;
use pg_server::{TestPgServer, pipe_rows};
use proximadb::proto::proximadb_v2::proxima_record_service_client::ProximaRecordServiceClient;
use proximadb::proto::proximadb_v2::{
    TypedFilterCondition, TypedFilterOperator, TypedSearchRequest, TypedValue, typed_value,
};
use serde_json::{Value, json};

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
            .json(&json!({"name": TABLE, "dimension": 2, "engine": engine}))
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
                    let props: Value = serde_json::from_str(props).unwrap_or_default();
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
    let body: Value = http
        .post(format!("{base}/api/v2/collections/{TABLE}/search"))
        .header("X-Tenant-ID", TENANT)
        .json(&json!({"vector": [1.0, 0.0], "top_k": top_k}))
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
        restart(test, tmp.path(), boot);
    }
}

/// Run `test` again on `dir`, in a new process.
fn restart(test: &str, dir: &Path, boot: &str) {
    let output = Command::new(std::env::current_exe().expect("test executable"))
        .args(["--exact", test, "--nocapture"])
        .env(DIR, dir)
        .output()
        .expect("start the next process");
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && text.contains("test result: ok. 1 passed"),
        "{boot} restart: {text}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// Every kind of property that REST writes: the row's id, which is also its `tag`, and `p`.
fn kinds() -> Vec<(&'static str, Value)> {
    let nested = json!({"city": "Rome", "list": [1, "two", {"z": false}], "none": null});
    let time = json!({"value": 1_700_000_000_000_001_i64, "unit": "microsecond"});
    let typed = |kind: &str, value: Value| json!({"type": kind, "value": value});
    let mut kinds = vec![
        ("inferred_null", Value::Null),
        ("inferred_bool", json!(true)),
        ("inferred_int", json!(7)),
        ("inferred_float", json!(1.5)),
        ("inferred_text", json!("7")),
        ("inferred_empty", json!("")),
        ("inferred_list", json!([1, 2])),
        ("inferred_object", nested.clone()),
    ];
    for kind in [
        "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "float16",
        "float32", "float64",
    ] {
        kinds.push((kind, typed(kind, json!(7))));
    }
    for kind in ["json", "jsonb", "map", "struct"] {
        kinds.push((kind, typed(kind, nested.clone())));
    }
    for kind in ["time", "timestamp", "timestamptz"] {
        kinds.push((kind, typed(kind, time.clone())));
    }
    for kind in ["binary", "binary_vector", "dense_vector", "array"] {
        kinds.push((kind, typed(kind, json!([1, 2]))));
    }
    kinds.extend([
        ("decimal", typed("decimal", json!("12.30"))),
        ("symbol", typed("symbol", json!("abc"))),
        ("date", typed("date", json!(19_000))),
        (
            "uuid",
            typed("uuid", json!("67e55044-10b1-426f-9247-bb680e5fe0c8")),
        ),
        ("ulid", typed("ulid", json!("07".repeat(16)))),
        (
            "sparse_vector",
            typed("sparse_vector", json!({"indices": [1], "values": [2.0]})),
        ),
    ]);
    kinds
}

async fn post(server: &TestPgServer, path: &str, body: &Value) -> Value {
    let (http, base) = server.rest_client().expect("REST client");
    let answer = http
        .post(format!("{base}/api/v2/collections{path}"))
        .header("X-Tenant-ID", TENANT)
        .json(body)
        .send()
        .await
        .expect("send");
    let status = answer.status();
    let text = answer.text().await.expect("body");
    assert!(status.is_success(), "{path} {body}: {status} {text}");
    serde_json::from_str(&text).unwrap_or(Value::Null)
}

/// The text of `value` with the keys of its objects in order.
fn sorted(value: &Value) -> String {
    match value {
        Value::Object(fields) => {
            let fields: std::collections::BTreeMap<_, _> = fields.iter().collect();
            let fields: Vec<_> = fields
                .iter()
                .map(|(key, value)| format!("{key:?}:{}", sorted(value)))
                .collect();
            format!("{{{}}}", fields.join(","))
        }
        Value::Array(items) => {
            let items: Vec<_> = items.iter().map(sorted).collect();
            format!("[{}]", items.join(","))
        }
        other => other.to_string(),
    }
}

fn ids(rows: &Value) -> Vec<String> {
    let rows = rows.as_array().expect("an array of rows");
    let mut ids: Vec<_> = rows
        .iter()
        .map(|row| row["id"].as_str().expect("id").to_string())
        .collect();
    ids.sort();
    ids
}

/// All that a client reads of the properties, one line per answer.
async fn answers(server: &TestPgServer) -> Vec<String> {
    let client = server.connect_as(TENANT).await.expect("connect");
    let sql = format!("SELECT oid, props FROM {TABLE} ORDER BY oid");
    let mut lines: Vec<String> = pipe_rows(&client, &sql)
        .await
        .into_iter()
        .map(|row| {
            let (oid, props) = row.split_once('|').unwrap_or((&row, ""));
            let props: Value = serde_json::from_str(props).expect("props are JSON");
            format!("SQL {oid} {}", sorted(&props))
        })
        .collect();

    // The query cache answers a request that it has seen, so no two may be the same.
    let nanos = std::time::UNIX_EPOCH
        .elapsed()
        .expect("clock")
        .subsec_nanos();
    let near = json!([1.0, f64::from(nanos) / 1e10]);
    let search = format!("/{TABLE}/search");
    let all = json!({"vector": near, "top_k": 100});
    let hits = post(server, &search, &all).await["results"].clone();
    let mut hits: Vec<_> = hits
        .as_array()
        .expect("results")
        .iter()
        .map(|hit| format!("search {} {}", hit["id"], sorted(&hit["props"])))
        .collect();
    hits.sort();
    lines.extend(hits);

    for (field, op, value, want) in [
        ("tag", "eq", json!("uint8"), Some(vec!["uint8"])),
        ("source", "eq", json!("sql"), Some(vec!["sql"])),
        ("p", "eq", json!(7), None),
        ("p", "eq", json!("7"), None),
        ("p", "eq", json!(true), Some(vec!["inferred_bool"])),
        ("p", "gte", json!(7), None),
        ("p", "neq", json!(7), None),
        ("p.city", "eq", json!("Rome"), None),
        ("p", "eq", json!("12.30"), Some(vec!["decimal"])),
        ("p", "eq", json!("07".repeat(16)), Some(vec!["ulid"])),
    ] {
        let filter = json!([{"field": field, "op": op, "value": value}]);
        let body = json!({"limit": 100, "filter": filter});
        let scan = post(server, &format!("/{TABLE}/records/scan"), &body).await;
        let mut found = ids(&scan["records"]);
        // The row without a vector is in no search.
        found.retain(|id| id != "no_vector");
        assert!(!found.is_empty(), "{filter} finds a row");
        if let Some(want) = want {
            assert_eq!(found, want, "{filter}");
        }
        let body = json!({"vector": near, "top_k": 100, "filters": filter});
        let hits = ids(&post(server, &search, &body).await["results"]);
        let same = if hits == found {
            "as the scan"
        } else {
            "NOT as the scan"
        };
        lines.push(format!("search {filter}: {same}, {hits:?}"));
        // The nearest rows do not match: they must not take the place of the one that does.
        if found.len() == 1 {
            let body = json!({"vector": near, "top_k": 1, "filters": filter});
            let hits = ids(&post(server, &search, &body).await["results"]);
            lines.push(format!("search {filter}, the best one: {hits:?}"));
        }
    }

    let near = [1.0, nanos as f32 / 1e10];
    for (surface, hits) in [
        ("gRPC", grpc_search_uint8(server, near).await),
        ("Flight", flight_search_uint8(server, near).await),
    ] {
        lines.push(format!("search over {surface} for the tag uint8: {hits:?}"));
    }
    lines
}

fn with_tenant<T>(body: T) -> tonic::Request<T> {
    let mut request = tonic::Request::new(body);
    let tenant = TENANT.parse().expect("tenant");
    request.metadata_mut().insert("x-tenant-id", tenant);
    request
}

/// A search over gRPC with the filter `tag = 'uint8'`.
async fn grpc_search_uint8(server: &TestPgServer, near: [f32; 2]) -> Vec<String> {
    let url = format!("http://127.0.0.1:{}", server.grpc_port);
    let mut client = ProximaRecordServiceClient::connect(url)
        .await
        .expect("gRPC");
    let tag = TypedFilterCondition {
        field_name: "tag".to_string(),
        operator: TypedFilterOperator::Eq as i32,
        value: Some(TypedValue {
            value: Some(typed_value::Value::TextValue("uint8".to_string())),
            ..Default::default()
        }),
        ..Default::default()
    };
    let request = TypedSearchRequest {
        collection_id: TABLE.to_string(),
        query_vector: near.to_vec(),
        top_k: 98,
        filters: vec![tag],
        ..Default::default()
    };
    let answer = client.search(with_tenant(request)).await;
    let hits = answer.expect("gRPC search").into_inner().results;
    hits.into_iter().map(|hit| hit.id).collect()
}

/// A search over Arrow Flight with the same filter.
async fn flight_search_uint8(server: &TestPgServer, near: [f32; 2]) -> Vec<String> {
    let url = format!("http://127.0.0.1:{}", server.flight_port);
    let endpoint = tonic::transport::Endpoint::from_shared(url).expect("Flight URL");
    let mut client = FlightServiceClient::new(endpoint.connect().await.expect("Flight"));
    let ticket = json!({
        "type": "vector_search", "collection_id": TABLE, "query_vector": near, "top_k": 97,
        "filters": [{"field": "tag", "op": "eq", "value": "uint8"}]
    });
    let ticket = Ticket {
        ticket: ticket.to_string().into(),
    };
    let answer = client.do_get(with_tenant(ticket)).await;
    let stream = answer.expect("Flight search").into_inner();
    let batches: Vec<RecordBatch> = FlightRecordBatchStream::new_from_flight_data(
        stream.map_err(|status| FlightError::Tonic(Box::new(status))),
    )
    .try_collect()
    .await
    .expect("Flight answer");
    let mut ids = Vec::new();
    for batch in batches {
        let column = batch.column_by_name("id").expect("id");
        let column = column.as_any().downcast_ref::<StringArray>().expect("text");
        ids.extend(column.iter().flatten().map(str::to_string));
    }
    ids
}

/// Every answer about the properties is the same before a flush, after it and after a restart.
async fn properties_survive(test: &str, engine: &str) {
    let same = |want: &[String], got: &[String], when: &str| -> Vec<String> {
        let gone = want.iter().filter(|line| !got.contains(line));
        let new = got.iter().filter(|line| !want.contains(line));
        gone.map(|line| format!("{when}, gone: {line}"))
            .chain(new.map(|line| format!("{when}, new:  {line}")))
            .collect()
    };
    if let Ok(dir) = std::env::var(DIR) {
        let mut check = Check::on(Path::new(&dir)).await;
        let want = std::fs::read_to_string(Path::new(&dir).join("answers")).expect("answers");
        let want: Vec<String> = want.lines().map(str::to_string).collect();
        let got = answers(&check.server).await;
        check.fails.extend(same(&want, &got, "restarted"));
        return check.end().await;
    }

    let tmp = tempfile::tempdir().expect("temp dir");
    let mut check = Check::on(tmp.path()).await;
    let column =
        |name: &str, kind: &str| json!({"name": name, "data_type": kind, "filterable": true});
    let body = json!({
        "name": TABLE, "dimension": 2, "engine": engine,
        "schema": {
            "columns": [column("tag", "text"), column("year", "integer"), column("seen", "timestamp")],
            "allow_additional_fields": true
        }
    });
    post(&check.server, "", &body).await;
    let seen = json!({"type": "timestamp", "value": {"value": 1_700_000_000_000_i64, "unit": "millisecond"}});
    let rows: Vec<Value> = kinds()
        .into_iter()
        .enumerate()
        .map(|(i, (id, p))| {
            let props = json!({"tag": id, "p": p, "year": 2_000 + i, "seen": seen});
            json!({"id": id, "vector": [1.0, 0.1 * i as f64], "props": props})
        })
        .collect();
    let written = rows.len();
    let body = json!({"records": rows, "upsert": true});
    post(&check.server, &format!("/{TABLE}/records/batch"), &body).await;
    let props =
        json!({"source": "sql", "p": {"city": "Rome", "list": [1, "two", null]}, "n": null});
    check
        .run(&format!(
            "INSERT INTO {TABLE} (oid, embedding, props) VALUES ('sql', '[-1,0]', '{props}'), \
             ('no_vector', NULL, '{props}')"
        ))
        .await;

    let before = answers(&check.server).await;
    let read = before
        .iter()
        .filter(|line| line.starts_with("SQL "))
        .count();
    assert_eq!(read, written + 2, "all rows are written: {before:#?}");
    let wrong = before
        .iter()
        .filter(|line| line.contains("NOT as the scan"));
    let wrong: Vec<_> = wrong.map(|line| format!("written: {line}")).collect();
    for surface in ["gRPC", "Flight"] {
        let line = format!("search over {surface} for the tag uint8: [\"uint8\"]");
        assert!(before.contains(&line), "{line}: {before:#?}");
    }
    check.fails.extend(wrong);
    std::fs::write(tmp.path().join("answers"), before.join("\n")).expect("keep the answers");
    check.flush("flush").await;
    let after = answers(&check.server).await;
    check.fails.extend(same(&before, &after, "flushed"));

    // The same rows again, for a second segment and a compaction of the two.
    post(&check.server, &format!("/{TABLE}/records/batch"), &body).await;
    let after = answers(&check.server).await;
    check.fails.extend(same(&before, &after, "written again"));
    check.flush("second flush").await;
    let path = format!("/{TABLE}/compact");
    let done = post(&check.server, &path, &json!({"full": true})).await;
    // A request reaches the SST engine only (TD-COMPACT-18). The other two have a test of their own.
    let files = (&done["segments_before"], &done["segments_after"]);
    if engine == "sst" {
        assert_eq!(files, (&json!(2), &json!(1)), "{done}");
    }
    let after = answers(&check.server).await;
    check.fails.extend(same(&before, &after, "compacted"));
    check.end().await;
    restart(test, tmp.path(), "first");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sst_keeps_every_property() {
    properties_survive("sst_keeps_every_property", "sst").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn helix_keeps_every_property() {
    properties_survive("helix_keeps_every_property", "helix").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn nova_keeps_every_property() {
    properties_survive("nova_keeps_every_property", "nova").await;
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
