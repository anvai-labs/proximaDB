// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! TD-METERDIR-1 step 14: on a multi-tenant server what a tenant creates
//! belongs to that tenant, and the server's own records say whose it is.
//!
//! Boots a multi-tenant server in-process: a security coordinator, API keys
//! bound to tenants for REST, and SCRAM on pgwire (the listener a multi-tenant
//! server accepts). The file proves three things, each on the persisted state,
//! read back through a second surface as the owning tenant and as a stranger:
//!
//! * the scoping of the legacy `USING DOCUMENT` statement: a table tenant A
//!   creates, writes into and reads through pgwire is A's, for a named tenant
//!   and for the default tenant;
//! * the adoption of a parsed `CREATE TABLE`: the DDL row becomes the tenant's
//!   collection and records the tenant as owner;
//! * who reads what: SQL DDL and REST creates are the tenant's, by namespace
//!   and by owner.
//!
//! What this file does not prove is the refusal itself, the `TENANT_REQUIRED`
//! error a creation path returns for a request that learned no tenant. Its
//! "no tenant" cases are answered at the network edge, by code older than
//! this branch: REST returns 401 to a request without credentials, and pgwire
//! refuses a session that names no tenant at startup with 28000. On a booted
//! server every surface answers a tenantless request at its own gate before
//! any creation code runs (REST 400 or 401, gRPC and Arrow Flight
//! `Unauthenticated`, pgwire 28000), so no client reaches a creation path
//! without a tenant. The refusal is defense in depth for a path that drops a
//! tenant, and it is proved at the service layer by the unit tests beside the
//! collection service, the DDL service, the bulk write, the external
//! collection, the Iceberg REST service and the catalog manager.
//!
//! Collection catalog entries are keyed by their owning tenant
//! (TD-COLLNAME-1), the key a parsed pgwire `CREATE TABLE` writes its row
//! under, so the backing collection adopts that row instead of writing an
//! entry of its own.
//!
//! Run: `cargo test --test multi_tenant_ownerless_create_e2e -- --test-threads=1`

#[path = "common/pg_server.rs"]
mod pg_server;

use std::collections::HashMap;
use std::time::{Duration, Instant};

use pg_server::TestPgServer;
use proximadb::security::auth_service::{
    ApiKeyInfo, AuthenticationConfig, AuthenticationMethod, JwtConfig, SSOConfig, ScramUserConfig,
};
use proximadb::security::security_coordinator::{PgwireSecurityConfig, SecurityConfig};

/// Per tenant: its name, the API key bound to it, and its pgwire (SCRAM) user.
const TENANTS: [(&str, &str, &str); 3] = [
    ("acme", "acme-key", "acme-pg"),
    ("globex", "globex-key", "globex-pg"),
    ("default", "default-key", "default-pg"),
];
const ACME: &str = "acme";
const GLOBEX: &str = "globex";
const DEFAULT: &str = "default";
const PASSWORD: &str = "s3cret";

fn api_key(tenant: &str) -> &'static str {
    TENANTS
        .iter()
        .find(|(name, _, _)| *name == tenant)
        .map(|(_, key, _)| *key)
        .unwrap_or_else(|| panic!("no API key fixture for tenant {tenant}"))
}

fn pg_user(tenant: &str) -> &'static str {
    TENANTS
        .iter()
        .find(|(name, _, _)| *name == tenant)
        .map(|(_, _, user)| *user)
        .unwrap_or_else(|| panic!("no pgwire fixture for tenant {tenant}"))
}

fn multi_tenant_security() -> SecurityConfig {
    let api_keys: HashMap<String, ApiKeyInfo> = TENANTS
        .iter()
        .map(|(tenant, key, _)| {
            (
                key.to_string(),
                ApiKeyInfo {
                    user_id: format!("{tenant}-user"),
                    tenant_id: Some(tenant.to_string()),
                    permissions: vec!["*".to_string()],
                    roles: vec![],
                    created_at: None,
                    expires_at: None,
                    rate_limit_per_minute: None,
                    ip_restrictions: vec![],
                },
            )
        })
        .collect();
    let scram_users: HashMap<String, ScramUserConfig> = TENANTS
        .iter()
        .map(|(tenant, _, user)| {
            (
                user.to_string(),
                ScramUserConfig {
                    password: Some(PASSWORD.to_string()),
                    verifier: None,
                    // The credential is bound to its tenant; `dbname` must name the same one.
                    tenant_id: Some(tenant.to_string()),
                    roles: vec![],
                },
            )
        })
        .collect();
    SecurityConfig {
        enabled: true,
        authentication: AuthenticationConfig {
            enabled: true,
            methods: vec![AuthenticationMethod::ApiKey],
            require_authentication: true,
            default_session_timeout_minutes: 30,
            api_keys,
            jwt: JwtConfig {
                access_token_expiration_minutes: 15,
                refresh_token_expiration_days: 7,
                algorithm: "HS256".to_string(),
                ..Default::default()
            },
            sso: SSOConfig {
                token_cache_ttl_minutes: 5,
                ..Default::default()
            },
            scram_users,
            ..Default::default()
        },
        pgwire: PgwireSecurityConfig {
            auth: Some("password".to_string()),
        },
        ..Default::default()
    }
}

/// Boot the multi-tenant server this file's tests exercise.
async fn start_multi_tenant_server() -> anyhow::Result<TestPgServer> {
    TestPgServer::start_with(|config| {
        config.server.tenant.mode = proximadb_config::ServerTenantMode::MultiTenant;
        config.security = Some(multi_tenant_security());
    })
    .await
}

/// Connect a pgwire session authenticated as `tenant`'s SCRAM user, whose
/// `database` is the tenant. The accept loop can lag the health probe, so a
/// transport-class refusal is retried; a server rejection is returned at once.
async fn connect_as(
    server: &TestPgServer,
    tenant: &str,
) -> Result<tokio_postgres::Client, tokio_postgres::Error> {
    let conn_string = format!(
        "host=127.0.0.1 port={} user={} password={PASSWORD} dbname={tenant} sslmode=disable",
        server.pg_port,
        pg_user(tenant)
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match tokio_postgres::connect(&conn_string, tokio_postgres::NoTls).await {
            Ok((client, connection)) => {
                tokio::spawn(async move {
                    let _ = connection.await;
                });
                return Ok(client);
            }
            Err(error) if error.as_db_error().is_none() && Instant::now() < deadline => {
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
            Err(error) => return Err(error),
        }
    }
}

/// One REST request. `api_key` is the credential a tenant is bound to; `None`
/// sends none, so the request carries no tenant at all.
async fn rest(
    server: &TestPgServer,
    method: reqwest::Method,
    path: &str,
    api_key: Option<&str>,
    body: Option<serde_json::Value>,
) -> (reqwest::StatusCode, serde_json::Value) {
    let (client, base) = server.rest_client().expect("rest client");
    let mut request = client.request(method, format!("{base}{path}"));
    if let Some(key) = api_key {
        request = request.header("Authorization", format!("Api-Key {key}"));
    }
    let request = match body {
        Some(json) => request.json(&json),
        None => request,
    };
    let response = request
        .send()
        .await
        .unwrap_or_else(|error| panic!("{path}: {error}"));
    let status = response.status();
    let text = response.text().await.unwrap_or_default();
    let json = serde_json::from_str(&text).unwrap_or(serde_json::Value::Null);
    (status, json)
}

/// One SQL statement through `/api/v2/sql`, as the tenant `api_key` is bound
/// to (or with no tenant when `None`): the response status.
async fn sql(server: &TestPgServer, api_key: Option<&str>, statement: &str) -> reqwest::StatusCode {
    let (status, _) = rest(
        server,
        reqwest::Method::POST,
        "/api/v2/sql",
        api_key,
        Some(serde_json::json!({ "query": statement })),
    )
    .await;
    status
}

/// The document collections a request acting as `api_key`'s tenant sees.
async fn document_collections(server: &TestPgServer, api_key: &str) -> Vec<String> {
    let (status, body) = rest(
        server,
        reqwest::Method::GET,
        "/api/v2/document-collections",
        Some(api_key),
        None,
    )
    .await;
    assert_eq!(status, reqwest::StatusCode::OK, "{body}");
    body["collections"]
        .as_array()
        .unwrap_or_else(|| panic!("collections array: {body}"))
        .iter()
        .map(|entry| entry["name"].as_str().unwrap_or_default().to_string())
        .collect()
}

/// A pgwire `SELECT count(*)` over `table`, as the session tenant: the count,
/// or `None` when the server refuses the statement (a table the tenant cannot
/// resolve reads exactly like a missing one).
async fn count_rows(client: &tokio_postgres::Client, table: &str) -> Option<i64> {
    let rows = client
        .query(&format!("SELECT count(*) FROM {table}"), &[])
        .await
        .ok()?;
    rows.first().map(|row| row.get::<_, i64>(0))
}

/// The values of the `id` column a legacy document `SELECT` returns to a
/// session. A statement the server refuses reads as no rows: for a session
/// that cannot resolve the collection that is the outcome under test.
async fn document_column(client: &tokio_postgres::Client, statement: &str) -> Vec<String> {
    let messages = match client.simple_query(statement).await {
        Ok(messages) => messages,
        Err(error) => {
            eprintln!("{}: refused: {}", statement, pg_server::db_err(&error));
            return Vec::new();
        }
    };
    messages
        .iter()
        .filter_map(|message| match message {
            tokio_postgres::SimpleQueryMessage::Row(row) => row.get("id").map(str::to_string),
            _ => None,
        })
        .collect()
}

/// The legacy `USING DOCUMENT` statement creates the collection for the tenant
/// that ran it: a named tenant's is scoped to it, the default tenant's keeps
/// the bare name, and neither is left where the other can read it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn multi_tenant_legacy_document_create_belongs_to_the_session_tenant_e2e() {
    let server = start_multi_tenant_server().await.expect("server start");
    let acme_table = server.unique_name("doc_acme");
    let default_table = server.unique_name("doc_default");

    let acme = connect_as(&server, ACME).await.expect("connect as acme");
    let statement = format!("CREATE TABLE {acme_table} (id TEXT, data JSONB) USING DOCUMENT");
    acme.simple_query(&statement)
        .await
        .unwrap_or_else(|error| panic!("{statement}: {}", pg_server::db_err(&error)));
    drop(acme);

    // The default tenant keeps today's bare name: nothing recorded, nothing refused.
    let default = connect_as(&server, DEFAULT)
        .await
        .expect("connect as the default tenant");
    let statement = format!("CREATE TABLE {default_table} (id TEXT, data JSONB) USING DOCUMENT");
    default
        .simple_query(&statement)
        .await
        .unwrap_or_else(|error| panic!("{statement}: {}", pg_server::db_err(&error)));
    drop(default);

    let acme_sees = document_collections(&server, api_key(ACME)).await;
    assert!(
        acme_sees.iter().any(|name| name == &acme_table),
        "acme created '{acme_table}' and cannot see it: {acme_sees:?}"
    );
    assert!(
        !acme_sees.iter().any(|name| name == &default_table),
        "acme must not see the default tenant's '{default_table}': {acme_sees:?}"
    );

    let default_sees = document_collections(&server, api_key(DEFAULT)).await;
    assert!(
        default_sees.iter().any(|name| name == &default_table),
        "the default tenant created '{default_table}' and cannot see it: {default_sees:?}"
    );
    assert!(
        !default_sees.iter().any(|name| name == &acme_table),
        "'{acme_table}' was created by acme but is filed under the default tenant: {default_sees:?}"
    );

    let globex_sees = document_collections(&server, api_key(GLOBEX)).await;
    assert!(
        !globex_sees
            .iter()
            .any(|name| name == &acme_table || name == &default_table),
        "globex must see neither: {globex_sees:?}"
    );
}

/// The legacy document read resolves the collection in the session's tenant,
/// the scope its `USING DOCUMENT` create uses. Tenant A creates a document
/// table through pgwire, a request as A inserts through REST, and A's session
/// reads the row back through pgwire; B's session reads none of it.
///
/// The table's name carries no `doc_` prefix on purpose: the legacy read
/// strips that prefix from the table name, so only a name without one
/// resolves the collection the create wrote.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn multi_tenant_legacy_document_read_is_scoped_to_the_session_tenant_e2e() {
    let server = start_multi_tenant_server().await.expect("server start");
    let table = server.unique_name("notes");

    let acme = connect_as(&server, ACME).await.expect("connect as acme");
    let statement = format!("CREATE TABLE {table} (id TEXT, data JSONB) USING DOCUMENT");
    acme.simple_query(&statement)
        .await
        .unwrap_or_else(|error| panic!("{statement}: {}", pg_server::db_err(&error)));

    let (status, body) = rest(
        &server,
        reqwest::Method::POST,
        &format!("/api/v2/document-collections/{table}/documents"),
        Some(api_key(ACME)),
        Some(serde_json::json!({
            "id": "d1",
            "document": { "id": "d1", "x": 1 }
        })),
    )
    .await;
    assert_eq!(status, reqwest::StatusCode::OK, "insert as acme: {body}");

    let select = format!("SELECT id FROM {table} WHERE $.x > 0");
    assert_eq!(
        document_column(&acme, &select).await,
        vec!["d1".to_string()],
        "acme reads through pgwire the row its request wrote"
    );
    let globex = connect_as(&server, GLOBEX)
        .await
        .expect("connect as globex");
    assert!(
        document_column(&globex, &select).await.is_empty(),
        "globex reads none of acme's rows"
    );
}

/// A pgwire session that names no tenant is refused at startup on a
/// multi-tenant server (28000), as on develop: the surface's own gate answers
/// before any statement of that session could create anything.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn multi_tenant_pgwire_refuses_a_session_with_no_tenant_e2e() {
    let server = start_multi_tenant_server().await.expect("server start");
    let conn_string = format!(
        "host=127.0.0.1 port={} user={} password={PASSWORD} sslmode=disable",
        server.pg_port,
        pg_user(ACME)
    );
    let error = tokio_postgres::connect(&conn_string, tokio_postgres::NoTls)
        .await
        .err()
        .expect("a session with no tenant must not connect");
    let db_error = error
        .as_db_error()
        .expect("the refusal is a server error with a SQLSTATE");
    assert_eq!(db_error.code().code(), "28000", "{error}");
    assert_eq!(
        db_error.message(),
        "tenant id is required in multi-tenant mode"
    );
}

/// A parsed pgwire `CREATE TABLE` writes its DDL row first and then adopts
/// that row as the tenant's collection. The adopted row records the tenant as
/// owner, so the tenant reads its own table and a stranger cannot.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn multi_tenant_parsed_create_table_belongs_to_the_session_tenant_e2e() {
    let server = start_multi_tenant_server().await.expect("server start");
    let table = server.unique_name("vec_acme");

    let acme = connect_as(&server, ACME).await.expect("connect as acme");
    let statement = format!("CREATE TABLE {table} (id TEXT, embedding VECTOR(3))");
    acme.simple_query(&statement)
        .await
        .unwrap_or_else(|error| panic!("{statement}: {}", pg_server::db_err(&error)));

    // The catalog row the create persisted is the tenant's: REST reads it as
    // the collection, and only its owner resolves it.
    let (owner_status, owner_body) = rest(
        &server,
        reqwest::Method::GET,
        &format!("/api/v2/collections/{table}"),
        Some(api_key(ACME)),
        None,
    )
    .await;
    assert_eq!(
        owner_status,
        reqwest::StatusCode::OK,
        "acme created '{table}' and cannot read its collection: {owner_body}"
    );
    let (stranger_status, _) = rest(
        &server,
        reqwest::Method::GET,
        &format!("/api/v2/collections/{table}"),
        Some(api_key(GLOBEX)),
        None,
    )
    .await;
    assert_eq!(stranger_status, reqwest::StatusCode::NOT_FOUND);

    // And so is the table for SQL: the owner reads it, a stranger cannot resolve it.
    assert_eq!(
        count_rows(&acme, &table).await,
        Some(0),
        "acme reads its own table"
    );
    let globex = connect_as(&server, GLOBEX)
        .await
        .expect("connect as globex");
    assert_eq!(
        count_rows(&globex, &table).await,
        None,
        "globex must not resolve acme's table"
    );
}

/// Rows written straight to the catalog are the tenant's by namespace. A
/// request without credentials is answered at the REST auth edge (401), as on
/// develop; that is the surface's gate, not the creation code's refusal.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn multi_tenant_direct_catalog_rows_belong_to_their_tenant_e2e() {
    let server = start_multi_tenant_server().await.expect("server start");
    let table = server.unique_name("plain_acme");
    let collection = server.unique_name("rest_acme");

    // No credential, so no tenant: the surface refuses the request itself.
    assert_eq!(
        sql(
            &server,
            None,
            &format!("CREATE TABLE {table} (id INT PRIMARY KEY)")
        )
        .await,
        reqwest::StatusCode::UNAUTHORIZED
    );
    let (status, _) = rest(
        &server,
        reqwest::Method::POST,
        "/api/v2/collections",
        None,
        Some(serde_json::json!({ "name": collection, "dimension": 3 })),
    )
    .await;
    assert_eq!(status, reqwest::StatusCode::UNAUTHORIZED);

    // SQL DDL: the tenant is the row's namespace.
    assert_eq!(
        sql(
            &server,
            Some(api_key(ACME)),
            &format!("CREATE TABLE {table} (id INT PRIMARY KEY)")
        )
        .await,
        reqwest::StatusCode::OK
    );
    assert!(
        sql(
            &server,
            Some(api_key(ACME)),
            &format!("SELECT count(*) FROM {table}")
        )
        .await
        .is_success()
    );
    assert!(
        !sql(
            &server,
            Some(api_key(GLOBEX)),
            &format!("SELECT count(*) FROM {table}")
        )
        .await
        .is_success(),
        "globex must not read acme's table"
    );

    // REST create: the tenant is recorded as the collection's owner.
    let (status, body) = rest(
        &server,
        reqwest::Method::POST,
        "/api/v2/collections",
        Some(api_key(ACME)),
        Some(serde_json::json!({ "name": collection, "dimension": 3 })),
    )
    .await;
    assert_eq!(status, reqwest::StatusCode::OK, "{body}");
    let (owner_status, _) = rest(
        &server,
        reqwest::Method::GET,
        &format!("/api/v2/collections/{collection}"),
        Some(api_key(ACME)),
        None,
    )
    .await;
    assert_eq!(owner_status, reqwest::StatusCode::OK);
    let (stranger_status, _) = rest(
        &server,
        reqwest::Method::GET,
        &format!("/api/v2/collections/{collection}"),
        Some(api_key(GLOBEX)),
        None,
    )
    .await;
    assert_eq!(stranger_status, reqwest::StatusCode::NOT_FOUND);
}

/// The names a REST list returns for `tenant`.
async fn listed_collections(server: &TestPgServer, tenant: &str) -> Vec<String> {
    let (status, body) = rest(
        server,
        reqwest::Method::GET,
        "/api/v2/collections",
        Some(api_key(tenant)),
        None,
    )
    .await;
    assert_eq!(status, reqwest::StatusCode::OK, "{body}");
    let entries = body
        .as_array()
        .cloned()
        .or_else(|| body.get("collections").and_then(|c| c.as_array()).cloned())
        .unwrap_or_default();
    entries
        .iter()
        .filter_map(|entry| entry.get("name").and_then(|n| n.as_str()))
        .map(str::to_string)
        .collect()
}

/// TD-COLLNAME-1: a collection name is unique within a tenant. The same
/// tenant taking its own name again is the caller's conflict (409, never a
/// server failure); another tenant creates its own collection of that name.
/// Each tenant then lists, reads and owns only its own, by name and by id: a
/// stranger reading the other's id is answered "not found". A table a tenant
/// creates over pgwire is in that tenant's REST list.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn multi_tenant_taken_collection_name_is_a_conflict_e2e() {
    let server = start_multi_tenant_server().await.expect("server start");
    let collection = server.unique_name("taken_acme");
    let create = |tenant: &'static str| {
        let server = &server;
        let collection = collection.clone();
        async move {
            rest(
                server,
                reqwest::Method::POST,
                "/api/v2/collections",
                Some(api_key(tenant)),
                Some(serde_json::json!({ "name": collection, "dimension": 3 })),
            )
            .await
        }
    };

    let (status, body) = create(ACME).await;
    assert_eq!(status, reqwest::StatusCode::OK, "{body}");
    let (status, body) = create(ACME).await;
    assert_eq!(
        status,
        reqwest::StatusCode::CONFLICT,
        "the same tenant creating the same name again: {body}"
    );
    let (status, body) = create(GLOBEX).await;
    assert_eq!(
        status,
        reqwest::StatusCode::OK,
        "another tenant creates its own collection of a name acme holds: {body}"
    );
    let (status, body) = create(GLOBEX).await;
    assert_eq!(
        status,
        reqwest::StatusCode::CONFLICT,
        "globex taking its own name again: {body}"
    );

    // Each tenant lists its own and reads its own by name: two collections.
    let get = |tenant: &'static str, identifier: String| {
        let server = &server;
        async move {
            rest(
                server,
                reqwest::Method::GET,
                &format!("/api/v2/collections/{identifier}"),
                Some(api_key(tenant)),
                None,
            )
            .await
        }
    };
    let mut ids = Vec::new();
    for tenant in [ACME, GLOBEX] {
        assert!(
            listed_collections(&server, tenant)
                .await
                .contains(&collection),
            "{tenant} lists its own '{collection}'"
        );
        let (status, body) = get(tenant, collection.clone()).await;
        assert_eq!(status, reqwest::StatusCode::OK, "{tenant}: {body}");
        let id = body["collection_id"]
            .as_str()
            .unwrap_or_else(|| panic!("{tenant}: no id in {body}"))
            .to_string();
        ids.push(id);
    }
    assert_ne!(
        ids[0], ids[1],
        "two tenants' collections are two collections"
    );
    // By id: the owner resolves it; the other tenant is answered "not found".
    for (owner, stranger, id) in [(ACME, GLOBEX, &ids[0]), (GLOBEX, ACME, &ids[1])] {
        let (status, body) = get(owner, id.clone()).await;
        assert_eq!(status, reqwest::StatusCode::OK, "{owner} by its id: {body}");
        assert_eq!(body["collection_id"].as_str(), Some(id.as_str()));
        let (status, body) = get(stranger, id.clone()).await;
        assert_eq!(
            status,
            reqwest::StatusCode::NOT_FOUND,
            "{stranger} reading {owner}'s id: {body}"
        );
    }
    // The default tenant holds no collection of that name.
    let (status, _) = get(DEFAULT, collection.clone()).await;
    assert_eq!(status, reqwest::StatusCode::NOT_FOUND);

    // A tenant may pin its own collection by name. The same URL must not
    // let a sibling read or clear that state, even through a registry list.
    let pin = format!("/api/v2/collections/{collection}/pin");
    let (status, body) = rest(
        &server,
        reqwest::Method::PATCH,
        &pin,
        Some(api_key(ACME)),
        Some(serde_json::json!({"pinned": true, "target": "nvme_ssd"})),
    )
    .await;
    assert_eq!(status, reqwest::StatusCode::OK, "{body}");
    assert_eq!(body["collection_id"], ids[0]);
    let (status, body) = rest(
        &server,
        reqwest::Method::PATCH,
        &pin,
        Some(api_key(GLOBEX)),
        Some(serde_json::json!({"pinned": false})),
    )
    .await;
    assert_eq!(status, reqwest::StatusCode::OK, "{body}");
    assert_eq!(body["was_pinned"], false);
    for (tenant, expected) in [(ACME, "pinned"), (GLOBEX, "unpinned")] {
        let (status, body) = rest(
            &server,
            reqwest::Method::GET,
            &pin,
            Some(api_key(tenant)),
            None,
        )
        .await;
        assert_eq!(status, reqwest::StatusCode::OK, "{body}");
        assert_eq!(body["status"], expected);
        let (status, body) = rest(
            &server,
            reqwest::Method::GET,
            "/api/v2/collections/pinning",
            Some(api_key(tenant)),
            None,
        )
        .await;
        assert_eq!(status, reqwest::StatusCode::OK, "{body}");
        let items = body["items"].as_array().expect("pin list");
        assert_eq!(
            items.iter().any(|item| item["collection_id"] == ids[0]),
            tenant == ACME
        );
    }

    // A pgwire-created table is listed for its tenant over REST, and only it.
    let table = server.unique_name("pg_listed");
    let acme = connect_as(&server, ACME).await.expect("connect as acme");
    let statement = format!("CREATE TABLE {table} (id INT PRIMARY KEY, name TEXT)");
    acme.simple_query(&statement)
        .await
        .unwrap_or_else(|error| panic!("{statement}: {}", pg_server::db_err(&error)));
    assert!(
        listed_collections(&server, ACME).await.contains(&table),
        "acme's pgwire table '{table}' is in acme's REST list"
    );
    assert!(!listed_collections(&server, GLOBEX).await.contains(&table));
}

/// `CREATE TABLE IF NOT EXISTS` is a no-op only when the session's own
/// tenant has the table. A name another tenant holds is not this tenant's:
/// the statement creates this tenant's own table and backing collection
/// (TD-COLLNAME-1), and neither tenant sees the other's.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn multi_tenant_create_if_not_exists_on_a_foreign_name_creates_its_own_e2e() {
    let server = start_multi_tenant_server().await.expect("server start");
    let table = server.unique_name("vec_ine");
    let statement =
        format!("CREATE TABLE IF NOT EXISTS {table} (id TEXT, embedding VECTOR(3)) USING VECTOR");

    let acme = connect_as(&server, ACME).await.expect("connect as acme");
    for attempt in ["create", "repeat"] {
        acme.simple_query(&statement)
            .await
            .unwrap_or_else(|error| panic!("acme {attempt}: {}", pg_server::db_err(&error)));
    }

    let globex = connect_as(&server, GLOBEX)
        .await
        .expect("connect as globex");
    globex
        .simple_query(&statement)
        .await
        .unwrap_or_else(|error| panic!("globex: {}", pg_server::db_err(&error)));

    let mut ids = Vec::new();
    for tenant in [ACME, GLOBEX] {
        assert!(
            listed_collections(&server, tenant).await.contains(&table),
            "{tenant}'s backing collection '{table}' is in its REST list"
        );
        let (status, body) = rest(
            &server,
            reqwest::Method::GET,
            &format!("/api/v2/collections/{table}"),
            Some(api_key(tenant)),
            None,
        )
        .await;
        assert_eq!(status, reqwest::StatusCode::OK, "{tenant}: {body}");
        ids.push(
            body["collection_id"]
                .as_str()
                .unwrap_or_default()
                .to_string(),
        );
    }
    assert_ne!(ids[0], ids[1], "each tenant has its own collection");
    assert!(!ids[0].is_empty());
}
