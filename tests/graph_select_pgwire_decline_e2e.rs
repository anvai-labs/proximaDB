// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! What a table's name begins with means nothing: a name that is not in the catalog is
//! 42P01, whatever store its beginning suggests and whatever else the statement asks for.
//! A graph (TD-GRAPH-PGWIRE-1) and a log namespace are not tables; a document collection is
//! found by its own name.

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::TestPgServer;
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_beginning_of_a_name_means_nothing() {
    let server = TestPgServer::start().await.expect("server");
    let client = server.connect().await.expect("connect");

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

    // `log_<ns>` and `metric_<ns>`: the catalog's table first, else the namespace of the
    // session's own tenant. REST writes to the default tenant; the session's is `proximadb`.
    let (http, url) = server.rest_client().expect("REST client");
    let namespaces = format!("{url}/api/v2/observability/namespaces");
    let write_line = |tenant: Option<&'static str>, namespace: &'static str| {
        let (http, namespaces) = (http.clone(), namespaces.clone());
        async move {
            for (path, body) in [
                (namespaces.clone(), serde_json::json!({ "name": namespace })),
                (
                    format!("{namespaces}/{namespace}/logs"),
                    serde_json::json!({ "message": "a line", "severity": "info" }),
                ),
            ] {
                let mut request = http.post(&path).json(&body);
                if let Some(tenant) = tenant {
                    request = request.header("x-tenant-id", tenant);
                }
                let answer = request.send().await.expect("REST");
                assert!(answer.status().is_success(), "{path}: {}", answer.status());
            }
        }
    };
    write_line(None, "theirs").await;
    write_line(Some("proximadb"), "app").await;
    for sql in [
        "SELECT * FROM log_theirs",
        "SELECT * FROM log_never_written",
        "SELECT * FROM metric_never_written",
    ] {
        assert_eq!(code(sql).await.as_deref(), Some("42P01"), "{sql}");
    }
    for sql in ["SELECT * FROM log_app", "SELECT * FROM public.log_app"] {
        let rows = pg_server::rows(&client, sql).await;
        assert_eq!(rows.len(), 1, "{sql}: {rows:?}");
        assert_eq!(rows[0][2], "a line", "{sql}");
    }
    // A table of that name wins over the namespace.
    for sql in [
        "CREATE TABLE log_app (id INT PRIMARY KEY)",
        "INSERT INTO log_app VALUES (7)",
    ] {
        client.simple_query(sql).await.expect(sql);
    }
    let sql = "SELECT * FROM log_app";
    assert_eq!(pg_server::rows(&client, sql).await, [["7"]], "{sql}");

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
