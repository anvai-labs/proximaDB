// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! TD-METERDIR-1 step 14: a single-tenant server is unchanged by the tenant
//! scoping of the legacy `USING DOCUMENT` and `USING GRAPH` statements.
//!
//! On a multi-tenant server those statements scope what they create to the
//! session's tenant; `tests/multi_tenant_ownerless_create_e2e.rs` proves that.
//! The scoping is keyed on the server's tenant mode, never on whether a
//! session named a `database`. So on this server, as on develop, every
//! pgwire session and every tenantless REST request shares the bare name:
//!
//! * a session with `dbname=X` creates a document table and a graph;
//! * a tenantless REST request inserts into the document table and resolves
//!   both;
//! * a tenantless session reads the row back through pgwire, and so does the
//!   session that created the table.
//!
//! A REST request that names a tenant `X` composes `X/{name}` on every
//! server and is not part of this proof: it did not resolve such a collection
//! on develop either.
//!
//! The DDL parser does not accept `USING`, so the statements take the legacy
//! branch of the pgwire protocol. The document table's name carries no `doc_`
//! prefix because the legacy read strips that prefix from the table name: the
//! read resolves the same collection only when the name has none.
//!
//! Run: `cargo test --test pgwire_single_tenant_legacy_using_is_unchanged_e2e
//! -- --nocapture`

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::TestPgServer;
use tokio_postgres::SimpleQueryMessage;

/// Connect a pgwire session. `database` is the startup `database`: `None`
/// connects without one.
async fn connect_with(server: &TestPgServer, database: Option<&str>) -> tokio_postgres::Client {
    let conn_string = match database {
        Some(database) => format!(
            "host=127.0.0.1 port={} user=postgres dbname={database} sslmode=disable",
            server.pg_port
        ),
        None => format!(
            "host=127.0.0.1 port={} user=postgres sslmode=disable",
            server.pg_port
        ),
    };
    let (client, connection) = tokio_postgres::connect(&conn_string, tokio_postgres::NoTls)
        .await
        .unwrap_or_else(|error| panic!("connect with {database:?}: {}", pg_server::db_err(&error)));
    tokio::spawn(async move {
        if let Err(error) = connection.await {
            eprintln!("pgwire connection error: {error}");
        }
    });
    client
}

/// Run one statement and demand its completion.
async fn run(client: &tokio_postgres::Client, statement: &str) {
    let messages = client
        .simple_query(statement)
        .await
        .unwrap_or_else(|error| panic!("{statement}\n  {}", pg_server::db_err(&error)));
    assert!(
        messages
            .iter()
            .any(|message| matches!(message, SimpleQueryMessage::CommandComplete(_))),
        "{statement} did not complete: {messages:?}"
    );
}

/// The values of `column` over the rows a statement returns.
async fn column(client: &tokio_postgres::Client, statement: &str, column: &str) -> Vec<String> {
    let messages = client
        .simple_query(statement)
        .await
        .unwrap_or_else(|error| panic!("{statement}\n  {}", pg_server::db_err(&error)));
    messages
        .iter()
        .filter_map(|message| match message {
            SimpleQueryMessage::Row(row) => row.get(column).map(str::to_string),
            _ => None,
        })
        .collect()
}

/// One REST request with the headers given. No `X-Tenant-ID` is a tenantless
/// request, the default tenant's.
async fn rest(
    server: &TestPgServer,
    method: reqwest::Method,
    path: &str,
    tenant: Option<&str>,
    body: Option<serde_json::Value>,
) -> reqwest::StatusCode {
    let (client, base) = server.rest_client().expect("rest client");
    let mut request = client.request(method, format!("{base}{path}"));
    if let Some(tenant) = tenant {
        request = request.header("X-Tenant-ID", tenant);
    }
    let request = match body {
        Some(json) => request.json(&json),
        None => request,
    };
    request
        .send()
        .await
        .unwrap_or_else(|error| panic!("{path}: {error}"))
        .status()
}

/// A document table created by a session that named a `database` is the same
/// collection for every session and every request.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn single_tenant_legacy_document_table_is_shared_by_every_session_e2e() {
    let server = TestPgServer::start().await.expect("server start");
    let named = format!("acme_{}", server.pg_port);
    let table = server.unique_name("notes");

    let creator = connect_with(&server, Some(&named)).await;
    run(
        &creator,
        &format!("CREATE TABLE {table} (id TEXT, data JSONB) USING DOCUMENT"),
    )
    .await;

    // A tenantless REST request writes into it and resolves it: the collection
    // is the bare-named one, as on develop. (A REST request that names a
    // tenant `X` composes `X/{name}` on every server, so it does not resolve
    // this collection; that is REST's rule and older than this change.)
    let inserted = rest(
        &server,
        reqwest::Method::POST,
        &format!("/api/v2/document-collections/{table}/documents"),
        None,
        Some(serde_json::json!({
            "id": "d1",
            "document": { "id": "d1", "x": 1 }
        })),
    )
    .await;
    assert_eq!(inserted, reqwest::StatusCode::OK, "tenantless insert");
    let resolved = rest(
        &server,
        reqwest::Method::GET,
        &format!("/api/v2/document-collections/{table}"),
        None,
        None,
    )
    .await;
    assert_eq!(resolved, reqwest::StatusCode::OK, "tenantless resolve");

    // Every session reads the same row through pgwire: the tenantless one and
    // the session that created the table.
    let statement = format!("SELECT id FROM {table} WHERE $.x > 0");
    let tenantless = connect_with(&server, None).await;
    assert_eq!(
        column(&tenantless, &statement, "id").await,
        vec!["d1".to_string()],
        "a tenantless session reads the row a tenantless request wrote"
    );
    assert_eq!(
        column(&creator, &statement, "id").await,
        vec!["d1".to_string()],
        "the session that named a database reads the same collection"
    );
}

/// A graph created by a session that named a `database` is the same graph for
/// a tenantless REST request.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn single_tenant_legacy_graph_is_shared_by_every_session_e2e() {
    let server = TestPgServer::start().await.expect("server start");
    let named = format!("acme_{}", server.pg_port);
    let graph = server.unique_name("social");

    let creator = connect_with(&server, Some(&named)).await;
    run(
        &creator,
        &format!("CREATE TABLE {graph} (id TEXT, labels TEXT[]) USING GRAPH"),
    )
    .await;

    let resolved = rest(
        &server,
        reqwest::Method::GET,
        &format!("/api/v2/graphs/{graph}"),
        None,
        None,
    )
    .await;
    assert_eq!(resolved, reqwest::StatusCode::OK, "tenantless resolve");
}
