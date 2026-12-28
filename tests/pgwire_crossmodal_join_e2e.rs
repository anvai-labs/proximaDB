// Copyright (C) 2025 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Cross-modal table-function reachability over pgwire — e2e.
//!
//! Proves the routing fix: a `SELECT … FROM <materialized parquet table>
//! JOIN vector_search(…) / timeseries_range(…)` executes through the DataFusion
//! OLAP route over a real pgwire session, instead of declining to the legacy
//! single-table path (which reported "Column '…' does not exist").
//!
//! Two blockers were fixed: (1) `collect_from_table_factor` treated a
//! table-valued function `name(args)` as a catalog table, so catalog resolution
//! declined the query AND the parquet-backed route check failed; skipping
//! args-bearing factors routes it to DataFusion. (2) the shared relational
//! frontend now cleanly declines a table-function so the existing DataFusion
//! `ctx.sql` fallback (where the UDTFs are registered) resolves it.
//!
//! Gated on `datafusion-integration`: the UDTFs + the OLAP route only exist
//! there. Run:
//!   cargo test --features datafusion-integration --test pgwire_crossmodal_join_e2e -- --nocapture
#![cfg(feature = "datafusion-integration")]

use std::time::Duration;

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::TestPgServer;
/// A connection string whose `dbname` is the tenant/catalog boundary
/// (`pgwire_resolve_read_tenant` → `catalog_tenant()` = the startup database). Used to read
/// under the SAME tenant a REST write used (TD-XMODAL-6).
fn conn_str_db(server: &TestPgServer, db: &str) -> String {
    format!(
        "host=127.0.0.1 port={} user=postgres dbname={db} sslmode=disable",
        server.pg_port
    )
}

async fn connect(server: &TestPgServer) -> tokio_postgres::Client {
    connect_db(server, "proximadb").await
}

async fn connect_db(server: &TestPgServer, db: &str) -> tokio_postgres::Client {
    let (client, conn) =
        tokio_postgres::connect(conn_str_db(server, db).as_str(), tokio_postgres::NoTls)
            .await
            .expect("connect");
    tokio::spawn(async move {
        let _ = conn.await;
    });
    client
}

/// Run a query expected to SUCCEED (no error), returning the first cell as i64.
async fn count(client: &tokio_postgres::Client, sql: &str) -> i64 {
    let msgs = client.simple_query(sql).await.unwrap_or_else(|e| {
        let detail = e
            .as_db_error()
            .map(|d| format!("[{}] {}", d.code().code(), d.message()))
            .unwrap_or_else(|| e.to_string());
        panic!("cross-modal query declined (reachability regression): `{sql}` -> {detail}");
    });
    msgs.into_iter()
        .find_map(|m| match m {
            tokio_postgres::SimpleQueryMessage::Row(r) => {
                r.get(0).and_then(|s| s.parse::<i64>().ok())
            }
            _ => None,
        })
        .unwrap_or(i64::MIN)
}

/// A materialized (parquet-backed) table JOINed with the `vector_search` and
/// `timeseries_range` table functions PLANS + EXECUTES through the DataFusion
/// OLAP route over pgwire — it does not decline to the legacy path. (Row
/// visibility of live-written UDTF data is covered separately; here the fix is
/// that the query is *reachable* and returns a well-formed result rather than a
/// "column does not exist" decline.)
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn crossmodal_udtf_join_reaches_datafusion_over_pgwire() {
    let server = TestPgServer::start().await.expect("server start");
    let client = connect(&server).await;

    // Unique per run — the native catalog persists table DDL outside the per-test
    // tempdir, so a fixed name collides across runs.
    let wh = format!("wh_{}", server.pg_port);
    client
        .simple_query(&format!("DROP TABLE IF EXISTS {wh}"))
        .await
        .ok();
    client
        .simple_query(&format!("CREATE TABLE {wh} (id TEXT, tier TEXT)"))
        .await
        .expect("create");
    client
        .simple_query(&format!(
            "INSERT INTO {wh} VALUES ('a','private'),('b','retail'),('z','private')"
        ))
        .await
        .expect("insert");
    client
        .simple_query(&format!("ALTER TABLE {wh} MATERIALIZE"))
        .await
        .expect("materialize");

    // Baseline: a plain aggregate on the materialized table succeeds (routes OLAP).
    assert_eq!(
        count(&client, &format!("SELECT count(*) FROM {wh}")).await,
        3
    );

    // The cross-modal join must REACH the DataFusion UDTF, not decline to the legacy
    // single-table path. Before the fix it declined with "Column 'score' does not exist
    // in table '{wh}'". After the fix the query routes to DataFusion, resolves the
    // `vector_search` UDTF, and invokes it — which for a missing collection surfaces a
    // UDTF-INTERNAL error ("vector search: Collection … not found"). That internal error
    // is itself the proof the UDTF was reached; only the "does not exist in table" decline
    // is a reachability regression.
    let vjoin = format!(
        "SELECT count(*) FROM {wh} d JOIN vector_search('sig','[0.1,0.2]',5) v ON d.id = v.id"
    );
    match client.simple_query(&vjoin).await {
        Ok(_) => {} // planned + executed (empty/rows) — reachable
        Err(e) => {
            let msg = e
                .as_db_error()
                .map(|d| d.message().to_string())
                .unwrap_or_else(|| e.to_string());
            assert!(
                !msg.contains("does not exist in table"),
                "vector_search declined to legacy (reachability regression): {msg}"
            );
            assert!(
                msg.contains("vector search") || msg.to_lowercase().contains("collection"),
                "expected a UDTF-internal error proving the UDTF was reached, got: {msg}"
            );
        }
    }

    // `timeseries_range` is graceful on a missing collection (empty), so the join executes
    // cleanly and returns a well-formed count — the end-to-end proof of the DataFusion
    // route + frontend decline → `ctx.sql` fallback → UDTF resolution.
    let tsrange = count(
        &client,
        &format!("SELECT count(*) FROM {wh} d CROSS JOIN timeseries_range('ts', 0, 9999999) t"),
    )
    .await;
    assert!(
        tsrange >= 0,
        "timeseries_range join must execute, got {tsrange}"
    );
}

/// A wrong-dimension vector handed to `vector_search(...)` is answered with the
/// collection as the statement named it, never its internal object id
/// (TD-SECSCAN-1 §5). The table function has no dimension check of its own, so
/// this statement reaches `VectorOpsPort::unified_search_native`, which resolves
/// the name to the id before it searches (TD-LANECOV-1).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn vector_search_wrong_dimension_names_the_collection_as_the_statement_did() {
    let server = TestPgServer::start().await.expect("server start");
    let tenant = format!("xmv{}", server.pg_port);
    let coll = format!("sig_{}", server.pg_port);
    let wh = format!("whv_{}", server.pg_port);

    let (http, base) = server.rest_client().expect("REST client");
    let mut object_id = String::new();
    for (path, body) in [
        (
            "/api/v2/collections".to_string(),
            serde_json::json!({ "name": coll, "dimension": 4, "engine": "sst" }),
        ),
        (
            format!("/api/v2/collections/{coll}/records/batch"),
            serde_json::json!({ "records": [
                { "id": "a", "vector": [1.0, 0.0, 0.0, 0.0] },
                { "id": "b", "vector": [0.0, 1.0, 0.0, 0.0] },
            ]}),
        ),
    ] {
        let answer: serde_json::Value = http
            .post(format!("{base}{path}"))
            .header("X-Tenant-ID", &tenant)
            .json(&body)
            .send()
            .await
            .and_then(|r| r.error_for_status())
            .unwrap_or_else(|e| panic!("{path}: {e}"))
            .json()
            .await
            .expect("json");
        if let Some(id) = answer["collection_id"].as_str() {
            object_id = id.to_string();
        }
    }
    assert!(
        !object_id.is_empty() && object_id != coll,
        "create returns an object id distinct from the name: {object_id:?}"
    );

    let client = connect_db(&server, &tenant).await;
    for sql in [
        format!("CREATE TABLE {wh} (id TEXT, tier TEXT)"),
        format!("INSERT INTO {wh} VALUES ('a','private'),('b','retail')"),
        format!("ALTER TABLE {wh} MATERIALIZE"),
    ] {
        client
            .simple_query(&sql)
            .await
            .unwrap_or_else(|e| panic!("{sql}: {}", pg_server::db_err(&e)));
    }
    let join = |vector: &str| {
        format!(
            "SELECT count(*) FROM {wh} d JOIN vector_search('{coll}','{vector}',5) v ON d.id = v.id"
        )
    };
    // Control: the same statement finds both records with a well-formed vector.
    assert_eq!(count(&client, &join("[1,0,0,0]")).await, 2);

    let error = client
        .simple_query(&join("[1,0,0]"))
        .await
        .expect_err("a wrong-dimension vector must be rejected");
    let message = pg_server::db_err(&error);
    assert!(
        message.contains("dimension") && message.contains(&format!("'{coll}'")),
        "the error names the cause and the collection as the statement did: {message}"
    );
    assert!(
        !message.contains(&format!("'{object_id}'")),
        "the error must not name the object id '{object_id}': {message}"
    );

    // The value is wrong, not the server: PostgreSQL's data exception, the
    // code pgvector raises for "different vector dimensions" — on this route
    // and on the two that serve `ORDER BY embedding <-> …`, a catalog table
    // and a native collection.
    let table = format!("vec_{}", server.pg_port);
    for sql in [
        format!("CREATE TABLE {table} (id TEXT PRIMARY KEY, embedding VECTOR(4))"),
        format!("INSERT INTO {table} VALUES ('a', '[1,0,0,0]')"),
    ] {
        client
            .simple_query(&sql)
            .await
            .unwrap_or_else(|e| panic!("{sql}: {}", pg_server::db_err(&e)));
    }
    let nearest = |relation: &str, vector: &str| {
        format!("SELECT id FROM {relation} ORDER BY embedding <-> '{vector}' LIMIT 1")
    };
    let mut answers = vec![("vector_search", error)];
    for (route, relation) in [("table", table.as_str()), ("collection", coll.as_str())] {
        // Control: a well-formed vector is answered.
        let good = nearest(relation, "[1,0,0,0]");
        client
            .simple_query(&good)
            .await
            .unwrap_or_else(|e| panic!("{good}: {}", pg_server::db_err(&e)));
        let bad = nearest(relation, "[1,0,0]");
        let error = client
            .simple_query(&bad)
            .await
            .expect_err("a wrong-dimension vector must be rejected");
        answers.push((route, error));
    }
    let seen: Vec<_> = answers
        .iter()
        .map(|(route, error)| {
            let db = error.as_db_error().expect("a server error");
            (*route, db.code().code(), db.message())
        })
        .collect();
    assert!(
        seen.iter()
            .all(|(_, code, message)| *code == "22000" && message.contains("dimension")),
        "a wrong-dimension vector is 22000 on every route: {seen:#?}"
    );
}

/// TD-XMODAL-6 (row visibility): data written through the REST v2 timeseries API under a tenant
/// is READABLE by the `timeseries_range` UDTF over pgwire when the connection resolves to the
/// SAME tenant (`dbname` = the REST `X-Tenant-ID`). Proves the tenant is threaded pgwire →
/// `QueryExecutionContext` → `build_session_context` → the UDTF, which folds `{tenant}::{collection}`
/// exactly like the REST write path's `effective_collection`. Before the fix the UDTF used the raw
/// (unscoped) name and returned 0 rows.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn crossmodal_timeseries_join_returns_rest_seeded_rows() {
    let server = TestPgServer::start().await.expect("server start");
    // Unique per run: the tenant (pgwire catalog + REST header) and the collection/table names,
    // so parallel runs and the persisted native catalog never collide.
    let tenant = format!("xmt{}", server.pg_port);
    let coll = format!("sensor_{}", server.pg_port);
    let wh = format!("wh_{}", server.pg_port);

    // ── Seed the timeseries collection + points via REST under an explicit tenant ──
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .no_proxy()
        .build()
        .expect("http client");
    let base = format!("http://127.0.0.1:{}", server.rest_port);
    let create = http
        .post(format!("{base}/api/v2/timeseries/collections"))
        .header("X-Tenant-ID", &tenant)
        .json(&serde_json::json!({ "name": coll, "value_columns": [{ "name": "amount" }] }))
        .send()
        .await
        .expect("create req");
    assert!(
        create.status().is_success(),
        "create timeseries collection failed: {}",
        create.status()
    );
    let ingest = http
        .post(format!(
            "{base}/api/v2/timeseries/collections/{coll}/ingest"
        ))
        .header("X-Tenant-ID", &tenant)
        .json(&serde_json::json!({
            "points": [
                { "timestamp": 1_000, "values": { "amount": 100.0 } },
                { "timestamp": 2_000, "values": { "amount": 9_000.0 } },
            ]
        }))
        .send()
        .await
        .expect("ingest req");
    assert!(
        ingest.status().is_success(),
        "ingest timeseries failed: {}",
        ingest.status()
    );

    // ── Read it back over pgwire under the SAME tenant (dbname == X-Tenant-ID) ──
    let client = connect_db(&server, &tenant).await;
    client
        .simple_query(&format!("DROP TABLE IF EXISTS {wh}"))
        .await
        .ok();
    client
        .simple_query(&format!("CREATE TABLE {wh} (id TEXT)"))
        .await
        .expect("create wh");
    client
        .simple_query(&format!("INSERT INTO {wh} VALUES ('anchor')"))
        .await
        .expect("insert wh");
    client
        .simple_query(&format!("ALTER TABLE {wh} MATERIALIZE"))
        .await
        .expect("materialize wh");

    // The 1-row anchor CROSS JOIN the 2 seeded points ⇒ 2 rows. If the tenant fold were missing,
    // the UDTF would read the unscoped `sensor_*` partition (empty) ⇒ 0 rows.
    let joined = count(
        &client,
        &format!("SELECT count(*) FROM {wh} d CROSS JOIN timeseries_range('{coll}', 0, 9999999) t"),
    )
    .await;
    assert_eq!(
        joined, 2,
        "expected the 2 REST-seeded points visible via timeseries_range (tenant fold), got {joined}"
    );

    // Value correctness: only the 9000 point exceeds 5000 ⇒ exactly 1 row — the real values flow.
    let high = count(
        &client,
        &format!(
            "SELECT count(*) FROM {wh} d CROSS JOIN timeseries_range('{coll}', 0, 9999999) t WHERE t.value > 5000"
        ),
    )
    .await;
    assert_eq!(high, 1, "expected exactly the 9000-value point, got {high}");

    // TD-XMODAL-7: the UDTF is inside an aggregating derived table joined to
    // a materialized Parquet table. The top-level join above cannot cover this
    // planner path.
    let query = format!(
        "SELECT d.id, ts.peak FROM {wh} d
         CROSS JOIN (SELECT max(value) AS peak FROM timeseries_range('{coll}', 0, 9999999)) ts
         WHERE d.id = 'anchor' GROUP BY d.id, ts.peak"
    );
    assert_eq!(
        pg_server::rows(&client, &query).await,
        vec![vec!["anchor", "9000"]]
    );
}

/// What `client` reads for each of `statements`, one `a|b` string per row,
/// compared with `want`; the differences are appended to `failures`.
async fn compare_reads(
    client: &tokio_postgres::Client,
    when: &str,
    statements: &[(String, Vec<&str>)],
    failures: &mut Vec<String>,
) {
    for (sql, want) in statements {
        // A refused statement is a failure to list, not the end of the test.
        let got = match client.simple_query(sql).await {
            Ok(_) => pg_server::pipe_rows(client, sql).await,
            Err(error) => vec![pg_server::db_err(&error)],
        };
        if got != *want {
            failures.push(format!(
                "{when}: {sql}\n    want {want:?}\n    got  {got:?}"
            ));
        }
    }
}

/// MATERIALIZE `table` and read the copy it publishes: the 2-d vector of each
/// row, sorted.
async fn published_vectors(
    server: &TestPgServer,
    client: &tokio_postgres::Client,
    table: &str,
) -> Vec<[f32; 2]> {
    fn parquet_files(dir: &std::path::Path, found: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).expect("read dir") {
            let path = entry.expect("entry").path();
            if path.is_dir() {
                parquet_files(&path, found);
            } else if path.extension().is_some_and(|e| e == "parquet") {
                found.push(path);
            }
        }
    }
    let files = || {
        let mut found = Vec::new();
        parquet_files(server.data_dir(), &mut found);
        found
    };
    let before = files();
    let sql = format!("ALTER TABLE {table} MATERIALIZE");
    client
        .simple_query(&sql)
        .await
        .unwrap_or_else(|e| panic!("{sql}: {}", pg_server::db_err(&e)));
    let mut vectors = Vec::new();
    for path in files().into_iter().filter(|path| !before.contains(path)) {
        let file = std::fs::File::open(&path).expect("open");
        let batches = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
            .expect("parquet")
            .build()
            .expect("reader");
        for batch in batches {
            let batch = batch.expect("batch");
            let column = batch
                .column_by_name("embedding")
                .and_then(|c| {
                    c.as_any()
                        .downcast_ref::<arrow_array::FixedSizeBinaryArray>()
                })
                .expect("embedding column");
            for value in column.iter().flatten() {
                vectors.push(
                    [0, 4].map(|at| {
                        f32::from_le_bytes(value[at..at + 4].try_into().expect("4 bytes"))
                    }),
                );
            }
        }
    }
    vectors.sort_by(|a, b| a.partial_cmp(b).expect("no NaN"));
    vectors
}

/// In a table with two vector columns, a row that leaves one out reads NULL
/// there, not the other column's vector: unflushed, flushed, and in the copy
/// MATERIALIZE publishes. With a JSON column the rows are in the other store.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_left_out_vector_is_null_and_not_the_other_columns() {
    let server = TestPgServer::start().await.expect("server start");
    let tenant = "proximadb";
    let client = connect_db(&server, tenant).await;
    let mut failures = Vec::new();
    for (kind, json) in [("vector store", ""), ("record store", ", doc JSONB")] {
        let table = server.unique_name("twovec");
        for sql in [
            format!(
                "CREATE TABLE {table} (id VARCHAR PRIMARY KEY, embedding VECTOR(2), \
                 other VECTOR(2){json})"
            ),
            format!(
                "INSERT INTO {table} (id, embedding, other) VALUES \
                 ('both', '[1,1]'::vector, '[2,2]'::vector)"
            ),
            format!("INSERT INTO {table} (id, embedding) VALUES ('first', '[3,3]'::vector)"),
            format!("INSERT INTO {table} (id, other) VALUES ('second', '[4,4]'::vector)"),
        ] {
            client
                .simple_query(&sql)
                .await
                .unwrap_or_else(|e| panic!("{sql}: {}", pg_server::db_err(&e)));
        }
        let reads = [
            (
                format!("SELECT id FROM {table} WHERE embedding IS NULL"),
                vec!["second"],
            ),
            (
                format!("SELECT id FROM {table} WHERE other IS NULL"),
                vec!["first"],
            ),
            (
                format!("SELECT id, embedding, other FROM {table} ORDER BY id"),
                vec!["both|[1,1]|[2,2]", "first|[3,3]|", "second||[4,4]"],
            ),
            (
                format!("SELECT id FROM {table} ORDER BY other <-> '[4,4]' LIMIT 3"),
                vec!["second", "both"],
            ),
        ];
        compare_reads(
            &client,
            &format!("{kind}, unflushed"),
            &reads,
            &mut failures,
        )
        .await;
        server
            .db()
            .force_flush_tenant_collection(tenant, &table)
            .await
            .expect("flush");
        compare_reads(&client, &format!("{kind}, flushed"), &reads, &mut failures).await;
        let published = published_vectors(&server, &client, &table).await;
        if published != [[1.0, 1.0], [3.0, 3.0]] {
            failures.push(format!("{kind}, published embedding: {published:?}"));
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

/// TD-SQLCOLL-1: SQL reads the rows REST wrote, from the store they were
/// written to: while they are in the write-ahead log, after they are flushed to
/// segments, and after one of them is deleted; whichever engine keeps them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sql_reads_a_rest_collection_before_and_after_its_flush() {
    let server = TestPgServer::start().await.expect("server start");
    let mut failures = Vec::new();
    for engine in ["sst", "helix", "nova"] {
        check_rest_collection(&server, engine, &mut failures).await;
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

async fn check_rest_collection(server: &TestPgServer, engine: &str, failures: &mut Vec<String>) {
    let (http, base) = server.rest_client().expect("rest client");
    let (tenant, coll) = ("proximadb", server.unique_name(engine));
    let post = async |path: String, body: serde_json::Value| {
        let answer = http
            .post(format!("{base}{path}"))
            .header("X-Tenant-ID", tenant)
            .json(&body)
            .send()
            .await
            .unwrap_or_else(|e| panic!("{path}: {e}"));
        let status = answer.status();
        let text = answer.text().await.unwrap_or_default();
        assert!(status.is_success(), "{path}: {status} {text}");
    };
    post(
        "/api/v2/collections".into(),
        serde_json::json!({ "name": coll, "dimension": 2, "distance_metric": "euclidean",
            "storage_engine": engine,
            "schema": { "columns": [
                { "name": "tier", "data_type": "text", "indexed": true, "filterable": true } ] } }),
    )
    .await;
    post(
        format!("/api/v2/collections/{coll}/records/batch"),
        serde_json::json!({ "records": [
            { "id": "far", "vector": [0.0, 3.0], "props": { "tier": "gold", "note": "kept" } },
            { "id": "near", "vector": [1.0, 0.0], "props": { "tier": "gold" } },
            { "id": "mid", "vector": [1.0, 2.0], "props": { "tier": "basic" } },
        ]}),
    )
    .await;

    let client = connect_db(server, tenant).await;
    let knn = format!("SELECT id FROM {coll} ORDER BY embedding <-> '[1,0]' LIMIT 3");
    let all = vec![
        (knn.clone(), vec!["near", "mid", "far"]),
        (format!("SELECT count(*) FROM {coll}"), vec!["3"]),
        (
            format!("SELECT oid FROM {coll} ORDER BY oid"),
            vec!["far", "mid", "near"],
        ),
        (
            format!("SELECT oid, tier FROM {coll} WHERE tier = 'gold' ORDER BY oid"),
            vec!["far|gold", "near|gold"],
        ),
        (
            format!("SELECT oid FROM {coll} WHERE oid = 'near'"),
            vec!["near"],
        ),
    ];
    compare_reads(&client, &format!("{engine}, unflushed"), &all, failures).await;

    server
        .db()
        .force_flush_tenant_collection(tenant, &coll)
        .await
        .expect("flush");
    compare_reads(&client, &format!("{engine}, flushed"), &all, failures).await;

    // The tombstone is in the log, the live copy in a segment.
    let deleted = http
        .delete(format!("{base}/api/v2/collections/{coll}/records/near"))
        .header("X-Tenant-ID", tenant)
        .send()
        .await
        .expect("delete");
    assert!(deleted.status().is_success(), "{}", deleted.status());
    compare_reads(
        &client,
        &format!("{engine}, one deleted"),
        &[
            (knn, vec!["mid", "far"]),
            (format!("SELECT count(*) FROM {coll}"), vec!["2"]),
            (format!("SELECT oid FROM {coll} WHERE oid = 'near'"), vec![]),
        ],
        failures,
    )
    .await;

    // The tombstone and the live copy are both in segments.
    server
        .db()
        .force_flush_tenant_collection(tenant, &coll)
        .await
        .expect("flush");
    compare_reads(
        &client,
        &format!("{engine}, one deleted, flushed"),
        &[(
            format!("SELECT oid FROM {coll} ORDER BY oid"),
            vec!["far", "mid"],
        )],
        failures,
    )
    .await;

    assert_eq!(
        published_vectors(server, &client, &coll).await,
        [[0.0, 3.0], [1.0, 2.0]],
        "{engine}"
    );

    // UPDATE changes the column it names and nothing else of the row REST wrote:
    // a flushed row and, in the second round, an unflushed one.
    for tier in ["silver", "bronze"] {
        let update = format!("UPDATE {coll} SET tier = '{tier}' WHERE oid = 'far'");
        client
            .simple_query(&update)
            .await
            .unwrap_or_else(|e| panic!("{engine}: {update}: {}", pg_server::db_err(&e)));
        let row = http
            .get(format!(
                "{base}/api/v2/collections/{coll}/records/far?include_vector=true"
            ))
            .header("X-Tenant-ID", tenant)
            .send()
            .await
            .expect("get")
            .text()
            .await
            .expect("body");
        for (text, there) in [
            ("\"note\"", true),
            ("kept", true),
            (tier, true),
            ("\"oid\"", false),
            ("\"embedding\"", false),
        ] {
            if row.contains(text) != there {
                failures.push(format!(
                    "{engine}, updated to {tier}: {text} there: {} in {row}",
                    !there
                ));
            }
        }
        compare_reads(
            &client,
            &format!("{engine}, updated to {tier}"),
            &[
                (
                    format!("SELECT oid, tier, embedding FROM {coll} WHERE oid = 'far'"),
                    vec![format!("far|{tier}|[0,3]").as_str()],
                ),
                (
                    format!("SELECT id FROM {coll} ORDER BY embedding <-> '[0,3]' LIMIT 1"),
                    vec!["far"],
                ),
            ],
            failures,
        )
        .await;
    }

    // A row SQL writes is in the same store: REST reads it, and SQL does not
    // read the copy published before it.
    let insert = format!("INSERT INTO {coll} (oid, embedding) VALUES ('sql', '[2,0]'::vector)");
    client
        .simple_query(&insert)
        .await
        .unwrap_or_else(|e| panic!("{insert}: {}", pg_server::db_err(&e)));
    let written = http
        .get(format!("{base}/api/v2/collections/{coll}/records/sql"))
        .header("X-Tenant-ID", tenant)
        .send()
        .await
        .expect("get");
    if !written.status().is_success() {
        failures.push(format!("REST reads SQL's row: {}", written.status()));
    }
    compare_reads(
        &client,
        &format!("{engine}, written after MATERIALIZE"),
        &[(format!("SELECT count(*) FROM {coll}"), vec!["3"])],
        failures,
    )
    .await;

    // Another tenant's session sees none of it.
    let other = connect_db(server, "globex").await;
    let foreign = other
        .simple_query(&format!("SELECT oid FROM {coll}"))
        .await
        .map(|messages| {
            messages
                .iter()
                .filter(|m| matches!(m, tokio_postgres::SimpleQueryMessage::Row(_)))
                .count()
        });
    if !matches!(foreign, Err(_) | Ok(0)) {
        failures.push(format!("another tenant reads {foreign:?} rows"));
    }
}

/// The metadata REST wrote is the `props` column: read, filtered on, and joined
/// with a SQL table. The other columns of the record have their values too.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sql_reads_and_writes_the_metadata_of_a_rest_collection() {
    let server = TestPgServer::start().await.expect("server start");
    let today = chrono::Utc::now().format("%Y-%m-%d").to_string();
    let (http, base) = server.rest_client().expect("rest client");
    let tenant = "proximadb";
    let (docs, owners) = (server.unique_name("docs"), server.unique_name("owners"));
    let requests = [
        (
            "/api/v2/collections".to_string(),
            serde_json::json!({ "name": docs, "dimension": 2, "distance_metric": "euclidean",
                "storage_engine": "sst", "schema": { "columns": [
                    { "name": "owner", "data_type": "text", "filterable": true },
                    { "name": "score", "data_type": "float", "filterable": true } ] } }),
        ),
        (
            format!("/api/v2/collections/{docs}/records/batch"),
            serde_json::json!({ "records": [
                { "id": "a", "vector": [1.0, 0.0],
                  "props": { "owner": "u1", "lang": "en", "meta": { "year": 2024, "by": "x" } } },
                { "id": "b", "vector": [1.0, 0.5],
                  "props": { "owner": "u2", "lang": "en", "meta": { "year": 2020 } } },
                { "id": "c", "vector": [1.0, 1.0],
                  "props": { "owner": "u1", "lang": "de", "tenant_id": "mine" } },
                { "id": "d", "vector": [0.0, 3.0] },
            ]}),
        ),
    ];
    post_all(&http, &base, tenant, requests).await;
    let client = connect_db(&server, tenant).await;
    let run = async |sql: String| {
        client
            .simple_query(&sql)
            .await
            .unwrap_or_else(|e| panic!("{sql}: {}", pg_server::db_err(&e)));
    };
    run(format!(
        "CREATE TABLE {owners} (uid TEXT PRIMARY KEY, plan TEXT)"
    ))
    .await;
    run(format!(
        "INSERT INTO {owners} VALUES ('u1','paid'),('u2','free')"
    ))
    .await;

    let reads = [
        (
            format!("SELECT oid, props FROM {docs} ORDER BY oid"),
            vec![
                r#"a|{"lang":"en","meta":{"by":"x","year":2024},"owner":"u1"}"#,
                r#"b|{"lang":"en","meta":{"year":2020},"owner":"u2"}"#,
                r#"c|{"lang":"de","owner":"u1","tenant_id":"mine"}"#,
                "d|{}",
            ],
        ),
        (
            format!("SELECT oid FROM {docs} WHERE props->>'lang' = 'en' ORDER BY oid"),
            vec!["a", "b"],
        ),
        (
            format!("SELECT oid FROM {docs} WHERE (props->'meta'->>'year')::int >= 2023"),
            vec!["a"],
        ),
        (
            format!(
                "SELECT d.oid, o.plan FROM {docs} d JOIN {owners} o ON d.owner = o.uid \
                 WHERE d.props->>'lang' = 'en' ORDER BY d.oid"
            ),
            vec!["a|paid", "b|free"],
        ),
        (
            format!("SELECT count(*) FROM {docs} WHERE tenant_id = '{tenant}'"),
            vec!["4"],
        ),
        (
            format!(
                "SELECT count(*) FROM {docs} WHERE created_at_ns IS NOT NULL AND updated_at_ns >= created_at_ns"
            ),
            vec!["4"],
        ),
    ];
    let mut failures = Vec::new();
    compare_reads(&client, "unflushed", &reads, &mut failures).await;
    server
        .db()
        .force_flush_tenant_collection(tenant, &docs)
        .await
        .expect("flush");
    compare_reads(&client, "flushed", &reads, &mut failures).await;

    // What SQL writes to `props` are the record's own fields, over REST too.
    run(format!(
        "INSERT INTO {docs} (oid, embedding, props) VALUES ('s', '[2,0]'::vector, '{{\"lang\":\"fr\",\"n\":1}}')"
    ))
    .await;
    run(format!(
        "UPDATE {docs} SET props = '{{\"lang\":\"it\"}}', owner = 'u2' WHERE oid = 'a'"
    ))
    .await;
    let written = [
        (
            format!("SELECT oid, owner, props FROM {docs} WHERE oid IN ('a', 's') ORDER BY oid"),
            vec![
                r#"a|u2|{"lang":"it","owner":"u2"}"#,
                r#"s||{"lang":"fr","n":1}"#,
            ],
        ),
        (
            format!("SELECT id FROM {docs} ORDER BY embedding <-> '[1,0]' LIMIT 1"),
            vec!["a"],
        ),
    ];
    compare_reads(&client, "written by SQL", &written, &mut failures).await;
    let over_rest = http
        .get(format!("{base}/api/v2/collections/{docs}/records/s"))
        .header("X-Tenant-ID", tenant)
        .send()
        .await
        .expect("get")
        .text()
        .await
        .expect("body");
    if !over_rest.contains(r#""lang":{"type":"string","value":"fr"}"#)
        || over_rest.contains(r#""props":{"props""#)
    {
        failures.push(format!("REST reads SQL's metadata: {over_rest}"));
    }
    for (sql, state) in [
        (
            format!("UPDATE {docs} SET props = '[1]' WHERE oid = 'a'"),
            "42804",
        ),
        (
            format!("UPDATE {docs} SET props = '{{\"oid\":\"z\"}}' WHERE oid = 'a'"),
            "0A000",
        ),
        (
            format!("UPDATE {docs} SET props = '{{\"embedding\":[1,2]}}' WHERE oid = 'a'"),
            "0A000",
        ),
        (
            format!("UPDATE {docs} SET props = '{{\"score\":5}}' WHERE oid = 'a'"),
            "0A000",
        ),
        (
            format!("UPDATE {docs} SET created_at_ns = '2026-01-01' WHERE oid = 'a'"),
            "0A000",
        ),
        (
            format!("UPDATE {docs} SET tenant_id = 'other' WHERE oid = 'a'"),
            "0A000",
        ),
        (
            format!(
                "INSERT INTO {docs} (oid, embedding, tenant_id) VALUES ('t', '[2,0]'::vector, 'other')"
            ),
            "0A000",
        ),
    ] {
        let answer = client.simple_query(&sql).await;
        let got = answer
            .as_ref()
            .err()
            .and_then(|e| e.code())
            .map(|c| c.code());
        if got != Some(state) {
            failures.push(format!("{sql}: want {state}, got {got:?}"));
        }
    }

    // `props` replaces the metadata and leaves the declared columns; NULL clears it.
    for (sql, row) in [
        (
            format!(
                "INSERT INTO {docs} (oid, embedding, score, props) VALUES ('n', '[9,9]'::vector, 5, NULL)"
            ),
            r#"n|5|{"score":5.0}"#,
        ),
        (
            format!(
                "INSERT INTO {docs} (oid, embedding, props) VALUES ('n', '[9,9]'::vector, '{{\"k\":1}}') \
                     ON CONFLICT (oid) DO UPDATE SET props = EXCLUDED.props"
            ),
            r#"n|5|{"k":1,"score":5.0}"#,
        ),
        (
            format!("UPDATE {docs} SET props = NULL WHERE oid = 'n'"),
            r#"n|5|{"score":5.0}"#,
        ),
    ] {
        run(sql.clone()).await;
        let read = [(
            format!("SELECT oid, score, props FROM {docs} WHERE oid = 'n'"),
            vec![row],
        )];
        compare_reads(&client, &sql, &read, &mut failures).await;
    }
    run(format!("DELETE FROM {docs} WHERE oid = 'n'")).await;

    // The time a row was written is the same by key and by scan, and it is today.
    let days = [
        today.clone(),
        chrono::Utc::now().format("%Y-%m-%d").to_string(),
    ];
    let by_key = format!("SELECT created_at_ns FROM {docs} WHERE oid = 'b'");
    let by_scan = format!("SELECT created_at_ns FROM {docs} WHERE owner = 'u2' AND oid <> 'a'");
    let by_key = pg_server::pipe_rows(&client, &by_key).await;
    let by_scan = pg_server::pipe_rows(&client, &by_scan).await;
    if by_key != by_scan
        || !by_key
            .iter()
            .any(|at| days.iter().any(|day| at.starts_with(day)))
    {
        failures.push(format!(
            "created_at_ns: {by_key:?} by key, {by_scan:?} by scan"
        ));
    }

    // A JSON object has no `<>`, in a vector search either.
    let sql = format!(
        "SELECT id FROM {docs} WHERE props <> '{{}}' ORDER BY embedding <-> '[1,0]' LIMIT 5"
    );
    match client.simple_query(&sql).await {
        Err(error) if error.code().map(|code| code.code()) == Some("42883") => {}
        other => failures.push(format!("{sql}: {other:?}")),
    }

    // Every condition reads what SELECT shows, on a row found by its key too.
    compare_reads(
        &client,
        "found by key",
        &[
            (
                format!("SELECT oid, tenant_id FROM {docs} WHERE oid = 'b'"),
                vec!["b|proximadb"],
            ),
            (
                format!("SELECT oid FROM {docs} WHERE oid = 'b' AND updated_at_ns IS NOT NULL"),
                vec!["b"],
            ),
            (
                format!("SELECT id FROM {docs} WHERE tenant_id = '{tenant}' ORDER BY embedding <-> '[0,3]' LIMIT 1"),
                vec!["d"],
            ),
            (
                format!("SELECT id FROM {docs} WHERE tenant_id = 'other' ORDER BY embedding <-> '[0,3]' LIMIT 1"),
                vec![],
            ),
            (
                format!("SELECT count(*) FROM {docs} WHERE props IS NULL"),
                vec!["0"],
            ),
            // The time a row was written compares by value, on every path.
            (
                format!("SELECT oid FROM {docs} WHERE oid = 'b' AND created_at_ns > '2020-01-01'"),
                vec!["b"],
            ),
            (
                format!("SELECT oid FROM {docs} WHERE owner = 'u2' AND oid <> 'a' AND updated_at_ns > '{today}'"),
                vec!["b"],
            ),
            (
                format!("SELECT oid FROM {docs} WHERE created_at_ns < '2020-01-01'"),
                vec![],
            ),
            (
                format!("SELECT id FROM {docs} WHERE created_at_ns > '2020-01-01' ORDER BY embedding <-> '[0,3]' LIMIT 1"),
                vec!["d"],
            ),
            (
                format!("SELECT id FROM {docs} WHERE created_at_ns < '2020-01-01' ORDER BY embedding <-> '[0,3]' LIMIT 1"),
                vec![],
            ),
        ],
        &mut failures,
    )
    .await;
    for (condition, state, left) in [
        ("props IS NULL".to_string(), None, "a b c d s"),
        ("created_at_ns IS NULL".to_string(), None, "a b c d s"),
        ("embedding IS NULL".to_string(), None, "a b c d s"),
        ("tenant_id <> 'proximadb'".to_string(), None, "a b c d s"),
        (
            "created_at_ns < '2020-01-01'".to_string(),
            None,
            "a b c d s",
        ),
        (
            "created_at_ns = 'now-ish'".to_string(),
            Some("22007"),
            "a b c d s",
        ),
        ("props <> '{}'".to_string(), Some("42883"), "a b c d s"),
        (
            format!("tenant_id = '{tenant}' AND oid = 'b'"),
            None,
            "a c d s",
        ),
        (
            "updated_at_ns IS NOT NULL AND owner = 'u2'".to_string(),
            None,
            "c d s",
        ),
        (format!("tenant_id = '{tenant}'"), None, ""),
    ] {
        let sql = format!("DELETE FROM {docs} WHERE {condition}");
        let answer = client.simple_query(&sql).await;
        let got = answer
            .err()
            .and_then(|e| e.code().map(|c| c.code().to_string()));
        let rows =
            pg_server::pipe_rows(&client, &format!("SELECT oid FROM {docs} ORDER BY oid")).await;
        if got.as_deref() != state || rows.join(" ") != left {
            failures.push(format!(
                "{sql}: want {state:?} and {left}, got {got:?} and {rows:?}"
            ));
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

/// Posts each body to its path over REST, as `tenant`.
async fn post_all<const N: usize>(
    http: &reqwest::Client,
    base: &str,
    tenant: &str,
    requests: [(String, serde_json::Value); N],
) {
    for (path, body) in requests {
        http.post(format!("{base}{path}"))
            .header("X-Tenant-ID", tenant)
            .json(&body)
            .send()
            .await
            .and_then(|answer| answer.error_for_status())
            .unwrap_or_else(|e| panic!("{path}: {e}"));
    }
}

/// REST does not check the type of a declared column, so a text field may hold a
/// number. What SELECT shows for it is what a condition compares.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_condition_compares_the_text_a_collection_shows_for_a_value_of_another_kind() {
    let server = TestPgServer::start().await.expect("server start");
    let (http, base) = server.rest_client().expect("rest client");
    let tenant = "proximadb";
    let mixed = server.unique_name("mixed");
    let id = "a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11";
    let requests = [
        (
            "/api/v2/collections".to_string(),
            serde_json::json!({ "name": mixed, "dimension": 2, "distance_metric": "euclidean",
                "storage_engine": "sst", "schema": { "columns": [
                    { "name": "tier", "data_type": "text", "filterable": true },
                    { "name": "flag", "data_type": "boolean", "filterable": true },
                    { "name": "uu", "data_type": "uuid", "filterable": true } ] } }),
        ),
        (
            format!("/api/v2/collections/{mixed}/records/batch"),
            serde_json::json!({ "records": [
                { "id": "a", "vector": [1.0, 0.0], "props": { "tier": "gold", "flag": true, "uu": id } },
                { "id": "b", "vector": [1.0, 0.1], "props": { "tier": "5", "flag": false, "uu": "" } },
                { "id": "c", "vector": [1.0, 0.2], "props": { "tier": 5, "flag": "true", "uu": "x" } },
                { "id": "d", "vector": [1.0, 0.3], "props": { "tier": true, "flag": 1 } },
                { "id": "e", "vector": [1.0, 0.4], "props": {} },
                { "id": "f", "vector": [1.0, 0.5], "props": { "tier": 1.5, "flag": 0 } },
                { "id": "g", "vector": [1.0, 0.6], "props": { "tier": "" } },
                { "id": "h", "vector": [1.0, 0.7], "props": { "tier": [1, "x"] } },
                { "id": "i", "vector": [1.0, 0.8], "props": { "tier": 1e20 } },
                { "id": "j", "vector": [1.0, 0.9], "props": { "tier": 0.00001 } },
            ]}),
        ),
    ];
    post_all(&http, &base, tenant, requests).await;
    let client = connect_db(&server, tenant).await;
    let mut failures = Vec::new();
    for state in ["unflushed", "flushed"] {
        if state == "flushed" {
            server
                .db()
                .force_flush_tenant_collection(tenant, &mixed)
                .await
                .expect("flush");
        }
        // Every value shown is found by comparing with it, but a list
        // (TD-SQLCOLL-2).
        for shown in pg_server::pipe_rows(
            &client,
            &format!("SELECT oid, tier FROM {mixed} ORDER BY oid"),
        )
        .await
        {
            let (oid, tier) = shown.split_once('|').expect("two columns");
            if oid == "e" || oid == "h" {
                continue;
            }
            let sql = format!("SELECT oid FROM {mixed} WHERE tier = '{tier}'");
            let found = pg_server::pipe_rows(&client, &sql).await;
            if !found.iter().any(|row| row == oid) {
                failures.push(format!("{state}: {sql}: {found:?} is without {oid}"));
            }
        }
        for (condition, want) in [
            ("tier = '5'", "b c"),
            ("tier IN ('5', 'gold')", "a b c"),
            ("tier LIKE '5%'", "b c"),
            ("tier = '1.5'", "f"),
            ("tier = '1e+20'", "i"),
            ("tier <> 'gold'", "b c d f g h i j"),
            ("tier NOT IN ('gold')", "b c d f g h i j"),
            ("tier NOT LIKE 'g%'", "b c d f g h i j"),
            ("flag = true", "a c d"),
            ("flag = false", "b f"),
        ] {
            let read = format!("SELECT oid FROM {mixed} WHERE {condition} ORDER BY oid");
            let search = format!(
                "SELECT id FROM {mixed} WHERE {condition} ORDER BY embedding <-> '[1,0]' LIMIT 20"
            );
            for sql in [read, search] {
                let mut rows = pg_server::pipe_rows(&client, &sql).await;
                rows.sort();
                if rows.join(" ") != want {
                    failures.push(format!("{state}: {sql}: want {want}, got {rows:?}"));
                }
            }
        }
    }
    // Text that is no UUID matches nothing, and the statement answers for the
    // other rows.
    let upper = id.to_uppercase();
    for (sql, want) in [
        (format!("SELECT oid FROM {mixed} WHERE uu = '{upper}'"), "a"),
        (format!("SELECT oid FROM {mixed} WHERE uu <> '{upper}'"), ""),
        (
            format!("SELECT count(*) FROM {mixed} WHERE uu = '{upper}'"),
            "1",
        ),
        (
            format!("SELECT count(*) FROM {mixed} WHERE uu <> '{upper}'"),
            "0",
        ),
        (
            format!("SELECT count(*) FROM {mixed} WHERE uu IN ('{upper}')"),
            "1",
        ),
        (
            format!("SELECT count(*) FROM {mixed} WHERE uu BETWEEN '{upper}' AND '{upper}'"),
            "1",
        ),
        (
            format!(
                "SELECT count(*) FROM {mixed} WHERE NULLIF(uu, '{upper}') IS NULL AND uu IS NOT NULL"
            ),
            "1",
        ),
        (
            format!("SELECT count(*) FROM {mixed} WHERE GREATEST(uu, '{upper}') = '{upper}'"),
            "10",
        ),
        (
            format!(
                "SELECT a.oid FROM {mixed} a JOIN {mixed} b ON a.oid = b.oid WHERE a.uu = '{upper}'"
            ),
            "a",
        ),
    ] {
        match client.simple_query(&sql).await {
            Err(error) => failures.push(format!("{sql}: {}", pg_server::db_err(&error))),
            Ok(_) => {
                let rows = pg_server::pipe_rows(&client, &sql).await;
                if rows.join(" ") != want {
                    failures.push(format!("{sql}: want {want}, got {rows:?}"));
                }
            }
        }
    }
    let sql = format!(
        "DELETE FROM {mixed} WHERE tier <> '1e-05' AND tier <> '1e+20' AND tier LIKE '1e%'"
    );
    client.simple_query(&sql).await.expect("delete");
    let sql = format!("DELETE FROM {mixed} WHERE tier = '5'");
    client.simple_query(&sql).await.expect("delete");
    let left =
        pg_server::pipe_rows(&client, &format!("SELECT oid FROM {mixed} ORDER BY oid")).await;
    if left.join(" ") != "a d e f g h i j" {
        failures.push(format!("{sql}: left {left:?}"));
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

/// A UUID column of a collection may hold a text that is no UUID. The engine
/// that joins, sorts and aggregates reads it as NULL: one kind of value in a
/// column, so a sort has an order and the plan does not decide the answer.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_uuid_column_with_a_text_that_is_none_is_joined_sorted_and_aggregated() {
    let server = TestPgServer::start().await.expect("server start");
    let (http, base) = server.rest_client().expect("rest client");
    let tenant = "proximadb";
    let ids = server.unique_name("ids");
    // Every sixth row holds no UUID; the others are not in the order of their ids.
    let text = |n: usize| match n % 6 {
        0 => if n % 4 == 0 { "" } else { "zz" }.to_string(),
        _ => format!("{:08x}-9c0b-4ef8-bb6d-6bb9bd380a11", n * 7919 % 61),
    };
    let records: Vec<_> = (0..60)
        .map(|n| serde_json::json!({ "id": format!("r{n:02}"), "vector": [1.0, n], "props": { "uu": text(n) } }))
        .collect();
    let requests = [
        (
            "/api/v2/collections".to_string(),
            serde_json::json!({ "name": ids, "dimension": 2, "distance_metric": "euclidean",
                "storage_engine": "sst", "schema": { "columns": [
                    { "name": "uu", "data_type": "uuid", "filterable": true } ] } }),
        ),
        (
            format!("/api/v2/collections/{ids}/records/batch"),
            serde_json::json!({ "records": records }),
        ),
    ];
    post_all(&http, &base, tenant, requests).await;
    let client = connect_db(&server, tenant).await;
    let mut held: Vec<String> = (0..60).filter(|n| n % 6 != 0).map(text).collect();
    held.sort();
    let (low, high) = (held[0].clone(), held[49].clone());
    let sorted: Vec<&str> = held.iter().map(String::as_str).collect();
    let join = format!("FROM {ids} a JOIN {ids} b");
    for (sql, want) in [
        (
            format!(
                "SELECT a.uu AS uu {join} ON a.oid = b.oid WHERE a.uu IS NOT NULL ORDER BY a.uu"
            ),
            sorted,
        ),
        (format!("SELECT max(uu) FROM {ids}"), vec![high.as_str()]),
        (format!("SELECT min(uu) FROM {ids}"), vec![low.as_str()]),
        (format!("SELECT count(*) {join} ON a.uu = b.uu"), vec!["50"]),
        (
            format!("SELECT count(*) {join} ON a.uu >= b.uu AND a.uu <= b.uu"),
            vec!["50"],
        ),
        (
            format!("SELECT count(*) FROM {ids} WHERE uu = uu"),
            vec!["50"],
        ),
        (
            format!("SELECT count(*) FROM {ids} WHERE uu IN (SELECT uu FROM {ids})"),
            vec!["50"],
        ),
        (
            format!(
                "SELECT count(*) FROM (SELECT uu, count(*) AS c FROM {ids} GROUP BY uu ORDER BY uu) g"
            ),
            vec!["51"],
        ),
        (format!("SELECT count(uu) FROM {ids}"), vec!["50"]),
    ] {
        client
            .simple_query(&sql)
            .await
            .unwrap_or_else(|e| panic!("{sql}: {}", pg_server::db_err(&e)));
        assert_eq!(pg_server::pipe_rows(&client, &sql).await, want, "{sql}");
    }
}

/// The columns a collection has of its own are ordinary columns of a SQL table.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_sql_table_may_have_columns_named_as_a_collections_own() {
    let server = TestPgServer::start().await.expect("server start");
    let table = server.unique_name("own");
    let client = connect_db(&server, "proximadb").await;
    for sql in [
        format!(
            "CREATE TABLE {table} (oid TEXT PRIMARY KEY, tenant_id TEXT, props TEXT, embedding VECTOR(2))"
        ),
        format!(
            "INSERT INTO {table} VALUES ('a', 't1', 'x', '[1,0]'::vector), ('b', 't2', 'y', NULL)"
        ),
        format!(
            "UPDATE {table} SET tenant_id = 't3', props = 'z' WHERE tenant_id = 't1' AND props < 'y'"
        ),
        format!("DELETE FROM {table} WHERE embedding IS NULL"),
    ] {
        client
            .simple_query(&sql)
            .await
            .unwrap_or_else(|e| panic!("{sql}: {}", pg_server::db_err(&e)));
    }
    let mut failures = Vec::new();
    let reads = [(
        format!("SELECT oid, tenant_id, props FROM {table}"),
        vec!["a|t3|z"],
    )];
    compare_reads(&client, "a SQL table", &reads, &mut failures).await;
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

/// The vector segments below the server's data directory.
fn vector_segments(server: &TestPgServer) -> Vec<std::path::PathBuf> {
    let mut found = Vec::new();
    let mut folders = vec![server.data_dir().to_path_buf()];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(&folder).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                folders.push(path);
            } else if path.extension().is_some_and(|e| e == "pax") {
                found.push(path);
            }
        }
    }
    found.sort();
    found
}

/// `DROP TABLE` deletes the segments of the table and no other's, over pgwire
/// and over REST SQL (ADR-106 D1). A table created with the name again is empty.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_dropped_table_leaves_no_segment() {
    let server = TestPgServer::start().await.expect("server start");
    let tenant = "proximadb";
    let client = connect_db(&server, tenant).await;
    let (http, rest) = server.rest_client().expect("client");
    let kept = server.unique_name("kept");
    let make = async |table: &str| {
        for sql in [
            format!("CREATE TABLE {table} (id VARCHAR PRIMARY KEY, embedding VECTOR(2))"),
            format!("INSERT INTO {table} (id, embedding) VALUES ('a', '[1,0]'::vector)"),
        ] {
            client
                .simple_query(&sql)
                .await
                .unwrap_or_else(|e| panic!("{sql}: {}", pg_server::db_err(&e)));
        }
        server
            .db()
            .force_flush_tenant_collection(tenant, table)
            .await
            .expect("flush");
    };
    make(&kept).await;
    let others = vector_segments(&server);
    assert!(!others.is_empty(), "a flush writes a segment");

    let mut failures = Vec::new();
    for surface in ["pgwire", "REST SQL"] {
        let table = server.unique_name("dropped");
        make(&table).await;
        assert!(vector_segments(&server).len() > others.len(), "{surface}");
        let drop = format!("DROP TABLE {table}");
        if surface == "pgwire" {
            client.simple_query(&drop).await.expect("drop");
        } else {
            let answer = http
                .post(format!("{rest}/api/v2/sql"))
                .header("x-tenant-id", tenant)
                .json(&serde_json::json!({ "query": drop }))
                .send()
                .await
                .expect("request");
            assert!(answer.status().is_success(), "{answer:?}");
        }
        let left = vector_segments(&server);
        if left != others {
            failures.push(format!("{surface}: {left:?}, only {others:?} should stay"));
        }
        client
            .simple_query(&format!(
                "CREATE TABLE {table} (id VARCHAR PRIMARY KEY, embedding VECTOR(2))"
            ))
            .await
            .expect("create again");
        assert_eq!(
            count(&client, &format!("SELECT count(*) FROM {table}")).await,
            0
        );
    }
    assert_eq!(
        count(&client, &format!("SELECT count(*) FROM {kept}")).await,
        1
    );
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

/// Tables of one name in two namespaces are two tables: dropping one leaves
/// the segments and the rows of the other.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_dropped_table_leaves_the_segments_of_its_namesake() {
    let server = TestPgServer::start().await.expect("server start");
    let tenant = "proximadb";
    let client = connect_db(&server, tenant).await;
    let table = server.unique_name("vec");
    let run = async |sql: String| {
        client
            .simple_query(&sql)
            .await
            .unwrap_or_else(|e| panic!("{sql}: {}", pg_server::db_err(&e)));
    };
    let columns = "(id VARCHAR PRIMARY KEY, embedding VECTOR(2))";
    run(format!("CREATE TABLE {table} {columns}")).await;
    run(format!(
        "INSERT INTO {table} (id, embedding) VALUES ('a', '[1,0]'::vector)"
    ))
    .await;
    server
        .db()
        .force_flush_tenant_collection(tenant, &table)
        .await
        .expect("flush");
    let segments = vector_segments(&server);
    assert!(!segments.is_empty(), "a flush writes a segment");

    for namespace in ["shop", "blog"] {
        let drop = format!("DROP TABLE {namespace}.{table}");
        run(format!("CREATE NAMESPACE {namespace}")).await;
        run(format!("CREATE TABLE {namespace}.{table} {columns}")).await;
        run(format!(
            "INSERT INTO {namespace}.{table} (id, embedding) VALUES ('a', '[0,1]'::vector)"
        ))
        .await;
        run(drop.clone()).await;
        assert_eq!(vector_segments(&server), segments, "{drop}");
        let rows = count(&client, &format!("SELECT count(*) FROM {table}")).await;
        assert_eq!(rows, 1, "{drop}");
    }
}

/// The usual reset, `DROP SCHEMA public CASCADE; CREATE SCHEMA public;`, takes every table
/// of the tenant's `public` with its rows and segments, those made over REST too, and
/// nothing of another tenant.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn dropping_public_empties_one_tenant() {
    let server = TestPgServer::start().await.expect("server start");
    let (http, base) = server.rest_client().expect("rest client");
    // A table of rows, a table with a vector, a collection made over REST.
    let names = ["plain", "vec", "rest"].map(|name| server.unique_name(name));
    let [plain, vec, rest] = &names;
    let fill = async |tenant: &str, client: &tokio_postgres::Client| {
        for sql in [
            format!("CREATE TABLE {plain} (id INT PRIMARY KEY)"),
            format!("INSERT INTO {plain} VALUES (1)"),
            format!("CREATE TABLE {vec} (id VARCHAR PRIMARY KEY, embedding VECTOR(2))"),
            format!("INSERT INTO {vec} (id, embedding) VALUES ('a', '[1,0]'::vector)"),
        ] {
            let done = client.simple_query(&sql).await;
            done.unwrap_or_else(|e| panic!("{sql}: {}", pg_server::db_err(&e)));
        }
        for (path, body) in [
            (
                String::new(),
                serde_json::json!({ "name": rest, "dimension": 2, "distance_metric": "euclidean" }),
            ),
            (
                format!("/{rest}/records/batch"),
                serde_json::json!({ "records": [{ "id": "a", "vector": [1.0, 0.0] }] }),
            ),
        ] {
            let answer = http
                .post(format!("{base}/api/v2/collections{path}"))
                .header("x-tenant-id", tenant)
                .json(&body)
                .send()
                .await
                .expect("request");
            assert!(answer.status().is_success(), "{path}: {answer:?}");
        }
        for table in [vec, rest] {
            let flushed = server.db().force_flush_tenant_collection(tenant, table);
            flushed.await.expect("flush");
        }
    };
    let rows = async |client: &tokio_postgres::Client| {
        let mut counts = Vec::new();
        for name in &names {
            counts.push(count(client, &format!("SELECT count(*) FROM {name}")).await);
        }
        counts
    };

    let other = connect_db(&server, "other").await;
    fill("other", &other).await;
    let others = vector_segments(&server);
    assert!(!others.is_empty(), "a flush writes a segment");

    let client = connect_db(&server, "proximadb").await;
    let mut failures = Vec::new();
    for script in [
        vec!["DROP SCHEMA public CASCADE", "CREATE SCHEMA public"],
        vec!["DROP SCHEMA public CASCADE; CREATE SCHEMA public;"],
    ] {
        // The second round fills the schema that the first one made: the names are free,
        // and the tables start empty.
        fill("proximadb", &client).await;
        assert_eq!(rows(&client).await, [1, 1, 1]);
        // The bare name of a collection made over REST is a name in `public`.
        let sql = format!("SELECT count(*) FROM public.{rest}");
        assert_eq!(count(&client, &sql).await, 1, "{sql}");
        let refused = client.simple_query("DROP SCHEMA public").await;
        let code = refused.err().and_then(|e| e.code().cloned());
        assert_eq!(code.map(|c| c.code().to_string()).as_deref(), Some("2BP01"));
        assert_eq!(
            rows(&client).await,
            [1, 1, 1],
            "a refused drop drops nothing"
        );

        for sql in &script {
            let done = client.simple_query(sql).await;
            done.unwrap_or_else(|e| panic!("{sql}: {}", pg_server::db_err(&e)));
        }
        for name in &names {
            let gone = client
                .simple_query(&format!("SELECT count(*) FROM {name}"))
                .await;
            let code = gone.err().and_then(|e| e.code().cloned());
            if code != Some(tokio_postgres::error::SqlState::UNDEFINED_TABLE) {
                failures.push(format!("{script:?}: {name} answers {code:?}"));
            }
        }
        let left = vector_segments(&server);
        if left != others {
            failures.push(format!("{script:?}: {left:?}, only {others:?} should stay"));
        }
        if rows(&other).await != [1, 1, 1] {
            failures.push(format!("{script:?}: the other tenant lost rows"));
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

/// A vector table without a JSON column writes to the vector engine. Its rows
/// stay readable from SQL after the engine flushes them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sql_reads_its_own_vector_table_after_a_flush() {
    let server = TestPgServer::start().await.expect("server start");
    let tenant = "proximadb";
    let table = server.unique_name("sqlvec");
    let client = connect_db(&server, tenant).await;
    for sql in [
        format!(
            "CREATE TABLE {table} (id VARCHAR PRIMARY KEY, tag VARCHAR, n INT, embedding VECTOR(2))"
        ),
        format!(
            "INSERT INTO {table} (id, tag, n, embedding) VALUES \
             ('far', 'x', 1, '[0,3]'::vector), ('near', 'y', 2, '[1,0]'::vector), \
             ('mid', NULL, 3, '[1,2]'::vector)"
        ),
    ] {
        client
            .simple_query(&sql)
            .await
            .unwrap_or_else(|e| panic!("{sql}: {}", pg_server::db_err(&e)));
    }
    let all = [
        (
            format!("SELECT id FROM {table} ORDER BY embedding <-> '[1,0]' LIMIT 3"),
            vec!["near", "mid", "far"],
        ),
        (format!("SELECT count(*), sum(n) FROM {table}"), vec!["3|6"]),
        (
            format!("SELECT id, tag, n FROM {table} ORDER BY id"),
            vec!["far|x|1", "mid||3", "near|y|2"],
        ),
    ];
    let mut failures = Vec::new();
    compare_reads(&client, "unflushed", &all, &mut failures).await;
    server
        .db()
        .force_flush_tenant_collection(tenant, &table)
        .await
        .expect("flush");
    compare_reads(&client, "flushed", &all, &mut failures).await;

    // A published copy goes stale at the next write: SQL keeps reading the rows.
    assert_eq!(
        published_vectors(&server, &client, &table).await,
        [[0.0, 3.0], [1.0, 0.0], [1.0, 2.0]]
    );
    for sql in [
        format!("UPDATE {table} SET n = 10 WHERE id = 'far'"),
        format!("DELETE FROM {table} WHERE id = 'near'"),
        format!("INSERT INTO {table} (id, n, embedding) VALUES ('new', 5, '[3,3]'::vector)"),
    ] {
        client
            .simple_query(&sql)
            .await
            .unwrap_or_else(|e| panic!("{sql}: {}", pg_server::db_err(&e)));
    }
    compare_reads(
        &client,
        "written after MATERIALIZE",
        &[
            (
                format!("SELECT count(*), sum(n) FROM {table}"),
                vec!["3|18"],
            ),
            (
                format!("SELECT id, n FROM {table} ORDER BY id"),
                vec!["far|10", "mid|3", "new|5"],
            ),
        ],
        &mut failures,
    )
    .await;
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

/// A JSON value a collection acknowledged is there after a crash, whichever way it was
/// written, and the server starts. The log could once write such a value and not read it, and
/// then no tenant had a server. The first half runs in a process of its own that aborts.
#[tokio::test(flavor = "multi_thread")]
async fn a_json_value_of_a_collection_survives_a_crash_and_a_flush() {
    const TENANT: &str = "proximadb";
    const DIR: &str = "TEST_JSON_CRASH_DIR";
    let docs = "jsoncrash_docs";
    let shown = async |server: &TestPgServer| {
        let client = connect_db(server, TENANT).await;
        let sql = format!("SELECT oid, jj, j FROM {docs} ORDER BY oid");
        let rows = pg_server::rows_null_as(&client, &sql, "SQL NULL").await;
        let (http, base) = server.rest_client().expect("rest client");
        let mut records = Vec::new();
        for row in &rows {
            let record: serde_json::Value = http
                .get(format!(
                    "{base}/api/v2/collections/{docs}/records/{}",
                    row[0]
                ))
                .header("X-Tenant-ID", TENANT)
                .send()
                .await
                .and_then(|answer| answer.error_for_status())
                .expect("the record over REST")
                .json()
                .await
                .expect("a JSON answer");
            records.push(record["props"].clone());
        }
        serde_json::json!({ "sql": rows, "rest": records })
    };

    if let Ok(dir) = std::env::var(DIR) {
        let server = TestPgServer::start_in_dir(dir.clone().into())
            .await
            .expect("server start");
        let (http, base) = server.rest_client().expect("rest client");
        let create = serde_json::json!({ "name": docs, "dimension": 2,
            "distance_metric": "euclidean", "storage_engine": "sst" });
        post_all(
            &http,
            &base,
            TENANT,
            [("/api/v2/collections".into(), create)],
        )
        .await;
        let client = connect_db(&server, TENANT).await;
        let large = format!(r#"{{"text":"{}"}}"#, "x".repeat(200_000));
        for sql in [
            format!("ALTER TABLE {docs} ADD COLUMN jj JSONB"),
            format!("ALTER TABLE {docs} ADD COLUMN j JSON"),
            format!(
                "INSERT INTO {docs} (oid, embedding, jj, j) VALUES \
                 ('values', '[1,2]', '{{\"a\":{{\"b\":[0.1,18446744073709551615]}}}}', '\"1\"'), \
                 ('null', '[1,2]', 'null', NULL), ('large', '[1,2]', '{large}', NULL)"
            ),
            format!("INSERT INTO {docs} (oid, embedding) VALUES ('absent', '[1,2]')"),
            format!("INSERT INTO {docs} (oid, embedding) VALUES ('update', '[1,2]')"),
            format!("INSERT INTO {docs} (oid, embedding) VALUES ('upsert', '[1,2]')"),
            format!("UPDATE {docs} SET jj = '{{\"by\":\"update\"}}' WHERE oid = 'update'"),
            format!(
                "INSERT INTO {docs} (oid, embedding, jj) VALUES ('upsert', '[1,2]', '[2]') \
                 ON CONFLICT (oid) DO UPDATE SET jj = EXCLUDED.jj"
            ),
        ] {
            let short = sql.chars().take(120).collect::<String>();
            client
                .batch_execute(&sql)
                .await
                .unwrap_or_else(|e| panic!("{short}: {}", pg_server::db_err(&e)));
        }
        let insert =
            format!("INSERT INTO {docs} (oid, embedding, jj) VALUES ('param', '[1,2]', $1)");
        let insert = client
            .prepare_typed(&insert, &[tokio_postgres::types::Type::TEXT])
            .await
            .expect("prepare");
        client
            .execute(&insert, &[&r#"{"by":"param"}"#])
            .await
            .expect("insert a parameter");
        let typed = serde_json::json!({ "records": [{ "id": "rest", "vector": [1.0, 2.0],
            "props": { "jj": { "type": "jsonb", "value": { "by": ["rest"] } },
                       "j": { "type": "json", "value": null } } }] });
        let path = format!("/api/v2/collections/{docs}/records/batch");
        post_all(&http, &base, TENANT, [(path, typed)]).await;
        let written = shown(&server).await;
        std::fs::write(format!("{dir}/written.json"), written.to_string()).expect("write");
        std::process::abort();
    }

    let dir = tempfile::tempdir().expect("tempdir");
    let output = std::process::Command::new(std::env::current_exe().expect("this binary"))
        .args(["a_json_value_of_a_collection_survives_a_crash_and_a_flush"])
        .args(["--exact", "--nocapture"])
        .env(DIR, dir.path())
        .output()
        .expect("the first process");
    let written = std::fs::read_to_string(dir.path().join("written.json")).unwrap_or_else(|_| {
        panic!(
            "the first process failed:\n{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    });
    let written: serde_json::Value = serde_json::from_str(&written).expect("its answer");
    let value = |oid: &str| {
        let rows = written["sql"].as_array().expect("rows");
        let row = rows.iter().find(|row| row[0] == oid);
        row.unwrap_or_else(|| panic!("no row {oid} in {rows:?}"))[1].clone()
    };
    for (oid, expected) in [
        ("values", r#"{"a":{"b":[0.1,18446744073709551615]}}"#),
        ("update", r#"{"by":"update"}"#),
        ("upsert", "[2]"),
        ("param", r#"{"by":"param"}"#),
        ("rest", r#"{"by":["rest"]}"#),
        ("null", "null"),
        ("absent", "SQL NULL"),
    ] {
        assert_eq!(value(oid), expected, "{oid}");
    }

    let server = TestPgServer::start_in_dir(dir.path().to_path_buf())
        .await
        .expect("the server starts on the log of the process that aborted");
    assert_eq!(shown(&server).await, written, "after the crash");
    server
        .db()
        .force_flush_tenant_collection(TENANT, docs)
        .await
        .expect("flush");
    assert_eq!(shown(&server).await, written, "after the flush");
    server.shutdown().await;
}
