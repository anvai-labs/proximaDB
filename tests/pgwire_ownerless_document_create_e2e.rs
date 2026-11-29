// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! TD-METERDIR-1 step 14: a legacy pgwire `CREATE TABLE … USING DOCUMENT` must
//! create the collection for the tenant that ran the statement.
//!
//! The DDL parser does not accept `USING`, so the statement takes the legacy
//! branch of the pgwire protocol. Its vector sibling hands the connection's
//! tenant to the collection port; the document sibling did not, so the document
//! collection it registers was filed under the bare name: the default tenant's.
//! The tenant that ran the statement could not see the table it had created,
//! and the default tenant could.
//!
//! The persisted state is read back through a second surface, the REST document
//! API, which lists a tenant's collections under the tenant's own scope.
//!
//! Run: `cargo test --test pgwire_ownerless_document_create_e2e -- --nocapture`

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::TestPgServer;
use tokio_postgres::SimpleQueryMessage;

/// Connect a pgwire client whose session tenant is `tenant` (the startup
/// `database` is the tenant on this surface, in every deployment mode).
async fn connect_as(server: &TestPgServer, tenant: &str) -> tokio_postgres::Client {
    let conn_string = format!(
        "host=127.0.0.1 port={} user=postgres dbname={tenant} sslmode=disable",
        server.pg_port
    );
    let (client, connection) = tokio_postgres::connect(&conn_string, tokio_postgres::NoTls)
        .await
        .unwrap_or_else(|error| panic!("connect as {tenant}: {}", pg_server::db_err(&error)));
    tokio::spawn(async move {
        if let Err(error) = connection.await {
            eprintln!("pgwire connection error: {error}");
        }
    });
    client
}

/// The names a request acting as `tenant` sees in the document collection
/// listing. `None` sends no tenant header, so the request is the default
/// tenant's.
async fn listed_document_collections(
    server: &TestPgServer,
    tenant: Option<&str>,
) -> Vec<String> {
    let (client, base) = server.rest_client().expect("rest client");
    let mut request = client.get(format!("{base}/api/v2/document-collections"));
    if let Some(tenant) = tenant {
        request = request.header("X-Tenant-ID", tenant);
    }
    let response = request.send().await.expect("list document collections");
    assert_eq!(
        response.status(),
        reqwest::StatusCode::OK,
        "GET /api/v2/document-collections must succeed"
    );
    let body: serde_json::Value = response.json().await.expect("json body");
    body["collections"]
        .as_array()
        .expect("collections array")
        .iter()
        .map(|entry| entry["name"].as_str().unwrap_or_default().to_string())
        .collect()
}

/// The status `GET /api/v2/document-collections/{collection}` returns for a
/// request acting as `tenant`.
async fn document_collection_status(
    server: &TestPgServer,
    collection: &str,
    tenant: &str,
) -> reqwest::StatusCode {
    let (client, base) = server.rest_client().expect("rest client");
    client
        .get(format!("{base}/api/v2/document-collections/{collection}"))
        .header("X-Tenant-ID", tenant)
        .send()
        .await
        .expect("get document collection")
        .status()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn legacy_document_create_belongs_to_the_session_tenant_e2e() {
    let server = TestPgServer::start().await.expect("server start");
    let tenant = format!("acme_{}", server.pg_port);
    let stranger = format!("globex_{}", server.pg_port);
    // The `doc_` prefix is how the legacy surface recognises a document table.
    let table = server.unique_name("doc");

    let client = connect_as(&server, &tenant).await;
    let statement = format!("CREATE TABLE {table} (id TEXT, data JSONB) USING DOCUMENT");
    let messages = client
        .simple_query(&statement)
        .await
        .unwrap_or_else(|error| panic!("{statement}\n  {}", pg_server::db_err(&error)));
    // tokio-postgres carries no command tag on the wire message; an error in
    // place of the completion is what a refused statement looks like.
    assert!(
        messages
            .iter()
            .any(|message| matches!(message, SimpleQueryMessage::CommandComplete(_))),
        "{statement} did not complete: {messages:?}"
    );
    drop(client);

    // The tenant that ran the statement sees the table it created.
    let own = listed_document_collections(&server, Some(&tenant)).await;
    assert!(
        own.iter().any(|name| name == &table),
        "tenant '{tenant}' ran CREATE TABLE '{table}' USING DOCUMENT and cannot see it: {own:?}"
    );
    assert_eq!(
        document_collection_status(&server, &table, &tenant).await,
        reqwest::StatusCode::OK,
        "tenant '{tenant}' cannot read the document collection '{table}' it created"
    );

    // Another tenant never sees it.
    assert_eq!(
        document_collection_status(&server, &table, &stranger).await,
        reqwest::StatusCode::NOT_FOUND,
        "tenant '{stranger}' must not resolve '{table}'"
    );

    // It is not left to the default tenant either: an unowned collection is
    // the default tenant's, and that is the defect.
    let default = listed_document_collections(&server, None).await;
    assert!(
        !default.iter().any(|name| name == &table),
        "'{table}' was created by tenant '{tenant}' but is filed under the default tenant: {default:?}"
    );
}
