// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! What a table's name begins with means nothing: a name that is not in the catalog is
//! 42P01, whatever store its beginning suggests and whatever else the statement asks for.
//! A graph (TD-GRAPH-PGWIRE-1) and a log namespace are not tables; a document collection is
//! found by its own name.

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::TestPgServer;
#[test]
fn the_beginning_of_a_name_means_nothing() {
    std::thread::Builder::new()
        .name("graph-select-pgwire-decline-e2e".into())
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("rt")
                .block_on(body())
        })
        .expect("spawn")
        .join()
        .expect("panic");
}

async fn body() {
    let server = TestPgServer::start().await.expect("server");
    let (client, conn) = tokio_postgres::connect(&server.conn_str(), tokio_postgres::NoTls)
        .await
        .expect("connect");
    tokio::spawn(async move {
        let _ = conn.await;
    });

    let code = async |sql: &str| {
        let refused = client.simple_query(sql).await.err();
        refused.and_then(|error| error.code().map(|code| code.code().to_string()))
    };

    for name in [
        "log_x", "metric_x", "trace_x", "graph_x", "node_x", "edge_x", "doc_x", "nosuch",
    ] {
        for sql in [
            format!("SELECT * FROM {name}"),
            format!("SELECT count(*) FROM {name}"),
            format!("SELECT a.id FROM {name} a JOIN {name} b ON a.id = b.id"),
            format!("WITH w AS (SELECT * FROM {name}) SELECT * FROM w"),
            format!("SELECT * FROM public.{name}"),
        ] {
            assert_eq!(code(&sql).await.as_deref(), Some("42P01"), "{sql}");
            let prepared = client.query(&sql, &[]).await.expect_err(&sql);
            let prepared = prepared.code().map(|code| code.code());
            assert_eq!(prepared, Some("42P01"), "{sql}, extended protocol");
        }
        // A table may have such a name.
        for sql in [
            format!("CREATE TABLE {name} (id INT PRIMARY KEY)"),
            format!("INSERT INTO {name} VALUES (7)"),
        ] {
            client.simple_query(&sql).await.expect(&sql);
        }
        let sql = format!("SELECT * FROM {name}");
        assert_eq!(pg_server::rows(&client, &sql).await, [["7"]], "{sql}");
    }

    // A graph is not a table, and a SELECT makes none.
    client
        .simple_query("CREATE TABLE graph_social (id TEXT) USING GRAPH")
        .await
        .expect("create a graph");
    let sql = "SELECT * FROM graph_social";
    assert_eq!(code(sql).await.as_deref(), Some("42P01"), "{sql}");
    let sql = "DROP TABLE graph_never_created";
    assert_eq!(
        code("SELECT * FROM graph_never_created").await.as_deref(),
        Some("42P01")
    );
    assert_eq!(code(sql).await.as_deref(), Some("42P01"), "{sql}");

    // Log lines written by REST are not the rows of a table `log_app`.
    let (http, url) = server.rest_client().expect("REST client");
    let namespaces = format!("{url}/api/v2/observability/namespaces");
    for (path, body) in [
        (namespaces.clone(), serde_json::json!({ "name": "app" })),
        (
            format!("{namespaces}/app/logs"),
            serde_json::json!({ "message": "a line", "severity": "info" }),
        ),
    ] {
        let answer = http.post(&path).json(&body).send().await.expect("REST");
        assert!(answer.status().is_success(), "{path}: {}", answer.status());
    }
    let sql = "SELECT * FROM log_app";
    assert_eq!(code(sql).await.as_deref(), Some("42P01"), "{sql}");

    // A document collection is read by its own name.
    client
        .simple_query("CREATE TABLE doc_notes (id TEXT, data JSONB) USING DOCUMENT")
        .await
        .expect("create a document collection");
    let path = format!("{url}/api/v2/document-collections/doc_notes/documents");
    let body = serde_json::json!({ "id": "d1", "document": { "id": "d1", "x": 1 } });
    let answer = http.post(&path).json(&body).send().await.expect("REST");
    assert!(answer.status().is_success(), "{path}: {}", answer.status());
    for sql in [
        "SELECT * FROM doc_notes",
        "SELECT id FROM doc_notes WHERE $.x > 0",
    ] {
        let rows = pg_server::rows(&client, sql).await;
        assert_eq!(rows.len(), 1, "{sql}: {rows:?}");
        assert_eq!(rows[0][0], "d1", "{sql}");
    }
    let sql = "SELECT * FROM notes";
    assert_eq!(code(sql).await.as_deref(), Some("42P01"), "{sql}");
}
