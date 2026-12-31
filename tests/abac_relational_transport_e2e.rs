// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! Live cross-surface ABAC provisioning ratchet (TD-ABAC-10b / TD-ABAC-11).
//!
//! This is deliberately a transport test, not another component test. It boots
//! one real server and crosses the production surfaces involved in the operator
//! journey:
//!
//! ```text
//! pgwire setup + authenticated SELECT ----+
//!                                      v
//! authenticated gRPC ExecuteQuery -> relational DML scan
//! authenticated REST /api/v2/sql ----> shared typed SQL port
//! authenticated REST record reads ---> shared record ABAC seam
//! authenticated gRPC record reads ---> shared record ABAC seam
//! authenticated Flight `DoGet` ------> shared record ABAC seam
//!                                      ^
//! authenticated REST policy control -> shared live ABAC stores
//! ```
//!
//! The test proves deny-before-provision, hot permit without reconnect/restart,
//! isolation of an unbound subject, and hot revoke over SCRAM-authenticated pgwire and
//! the credential-authenticated REST, gRPC, and Flight transports. It also
//! obtains the table's stable object id through canonical read-only replay of
//! the isolated fixture's catalog WAL. This is test setup, not policy tooling:
//! authenticated relational catalog introspection remains a capability gap.

#![cfg(feature = "abac-policy")]

use std::collections::HashMap;
use std::time::Duration;

use arrow_array::{Array, RecordBatch, StringArray};
use arrow_flight::Ticket;
use arrow_flight::decode::FlightRecordBatchStream;
use arrow_flight::error::FlightError;
use arrow_flight::flight_service_client::FlightServiceClient;
use futures::TryStreamExt;
use proximadb::proto::proximadb_v2::proxima_record_service_client::ProximaRecordServiceClient;
use proximadb::proto::proximadb_v2::{
    GetRecordRequest, TypedSearchRequest, V2QueryRequest, V2QueryResponse,
};
use proximadb::security::SecurityConfig;
use proximadb::security::auth_service::ScramUserConfig;
use proximadb::security::auth_service::{
    ApiKeyInfo, AuthenticationConfig, AuthenticationMethod, JwtConfig, SSOConfig,
};
use reqwest::{Client as HttpClient, StatusCode};
use serde_json::{Value, json};
use tokio::time::sleep;

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::TestPgServer;

// The composition root mints this catalog tenant before listeners start, so the
// authenticated request can resolve the same stable tenant id.
const TENANT: &str = proximadb_tenant::DEFAULT_TENANT;
const OPERATOR_KEY: &str = "abac-operator-key";
const ALICE_KEY: &str = "abac-alice-key";
const BOB_KEY: &str = "abac-bob-key";

fn transport_security_config() -> SecurityConfig {
    let mut api_keys = HashMap::new();
    for (key, user_id) in [
        (OPERATOR_KEY, "abac-operator"),
        (ALICE_KEY, "alice"),
        (BOB_KEY, "bob"),
    ] {
        api_keys.insert(
            key.to_string(),
            ApiKeyInfo {
                user_id: user_id.to_string(),
                tenant_id: Some(TENANT.to_string()),
                permissions: vec!["*".to_string()],
                roles: vec![],
                created_at: None,
                expires_at: None,
                rate_limit_per_minute: None,
                ip_restrictions: vec![],
            },
        );
    }
    SecurityConfig {
        enabled: true,
        authentication: AuthenticationConfig {
            enabled: true,
            methods: vec![AuthenticationMethod::ApiKey],
            require_authentication: true,
            default_session_timeout_minutes: 60,
            api_keys,
            // `authentication.enabled=true` FORCES pgwire to password mode
            // (the pgwire knob can raise, never lower) — the pgwire setup
            // connections therefore authenticate with SCRAM too, bound to
            // the tenant the clients assert via `dbname={TENANT}`.
            scram_users: ["setup-operator", "alice", "bob"]
                .into_iter()
                .map(|user| {
                    (
                        user.to_string(),
                        ScramUserConfig {
                            password: Some("policy-e2e".to_string()),
                            verifier: None,
                            tenant_id: Some(TENANT.to_string()),
                            roles: Vec::new(),
                        },
                    )
                })
                .collect(),
            jwt: JwtConfig {
                secret: "test-secret".to_string(),
                access_token_expiration_minutes: 15,
                refresh_token_expiration_days: 7,
                issuer: "test".to_string(),
                audience: "test".to_string(),
                algorithm: "HS256".to_string(),
                ..Default::default()
            },
            sso: SSOConfig {
                token_cache_ttl_minutes: 5,
                ..Default::default()
            },
            ..Default::default()
        },
        ..Default::default()
    }
}

/// URL helpers this suite layers over the shared-harness server.
trait LiveServerUrls {
    fn pg_conn_str(&self, subject: &str) -> String;
    fn admin_url(&self, path: &str) -> String;
    fn grpc_url(&self) -> String;
    fn flight_url(&self) -> String;
}

impl LiveServerUrls for TestPgServer {
    fn pg_conn_str(&self, subject: &str) -> String {
        format!(
            "host=127.0.0.1 port={} user={subject} password=policy-e2e dbname={TENANT} sslmode=disable",
            self.pg_port
        )
    }

    fn admin_url(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}{path}", self.rest_port)
    }

    fn grpc_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.grpc_port)
    }

    fn flight_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.flight_port)
    }
}

/// Shared-harness boot carrying this suite's security posture.
async fn start_live_server() -> anyhow::Result<TestPgServer> {
    TestPgServer::start_with(|config| {
        config.security = Some(transport_security_config());
        config.api.enable_pgwire = false;
    })
    .await
}

struct AuthenticatedSqlClient {
    http: HttpClient,
    url: String,
    key: &'static str,
    catalog_wal: std::path::PathBuf,
}

async fn connect(server: &TestPgServer, subject: &str) -> AuthenticatedSqlClient {
    let key = match subject {
        "alice" => ALICE_KEY,
        "bob" => BOB_KEY,
        "setup-operator" => OPERATOR_KEY,
        _ => panic!("unknown fixture subject"),
    };
    let (http, base) = server.rest_client().expect("HTTP client");
    AuthenticatedSqlClient {
        http,
        url: format!("{base}/api/v2/sql"),
        key,
        catalog_wal: server.data_dir().join("metadata/system-catalog.wal"),
    }
}

async fn sql_response(client: &AuthenticatedSqlClient, sql: &str) -> Value {
    let response = client
        .http
        .post(&client.url)
        .header(
            reqwest::header::AUTHORIZATION,
            format!("Api-Key {}", client.key),
        )
        .header("x-tenant-id", TENANT)
        .json(&json!({"query": sql}))
        .send()
        .await
        .expect("SQL request");
    assert_admin_success(response, sql).await
}

async fn exec(client: &AuthenticatedSqlClient, sql: &str) {
    sql_response(client, sql).await;
}

async fn scalar(client: &AuthenticatedSqlClient, sql: &str) -> String {
    let response = sql_response(client, sql).await;
    let column = response["columns"][0].as_str().expect("first column");
    let value = &response["rows"][0][column];
    match value {
        Value::String(value) => value.clone(),
        Value::Null => "NULL".to_string(),
        value => value.to_string(),
    }
}

async fn table_object_id(client: &AuthenticatedSqlClient, table: &str) -> u64 {
    // Fixture-only metadata lookup: xcatalog SQL introspection is pgwire-only.
    // Replay the fresh local fixture's durable DDL without opening a second
    // catalog writer or introducing an unauthenticated network setup channel.
    // Policy/grant provisioning and every data read still use live credentials.
    assert!(
        client.catalog_wal.is_file(),
        "fixture requires the local SystemCatalog backend"
    );
    assert!(
        !client.catalog_wal.with_extension("snapshot").exists(),
        "fresh fixture must not have checkpointed its catalog"
    );
    let entries =
        proximadb::services::FramedTableWalAppender::read_entries_from_path(&client.catalog_wal)
            .await
            .expect("read fixture catalog WAL");
    let catalog =
        proximadb::services::system_catalog_state::SystemCatalogState::from_wal_entries(&entries)
            .expect("replay fixture catalog");
    let identifier = proximadb_catalog::TableIdentifier::new(vec![TENANT.to_string()], table);
    let object_id = catalog
        .get_table(&identifier)
        .unwrap_or_else(|| panic!("catalog missing tenant-scoped {identifier:?}"))
        .object_id
        .expect("catalog-minted stable table object id");
    assert!(object_id > 0, "catalog object id zero is reserved");
    object_id
}

async fn assert_admin_success(response: reqwest::Response, operation: &str) -> Value {
    let status = response.status();
    let body = response.text().await.expect("admin response body");
    assert!(
        status.is_success(),
        "{operation} failed with {status}: {body}"
    );
    if body.is_empty() {
        Value::Null
    } else {
        serde_json::from_str(&body)
            .unwrap_or_else(|error| panic!("{operation} returned invalid JSON `{body}`: {error}"))
    }
}

type GrpcClient = ProximaRecordServiceClient<tonic::transport::Channel>;

async fn connect_grpc(server: &TestPgServer) -> GrpcClient {
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    loop {
        match ProximaRecordServiceClient::connect(server.grpc_url()).await {
            Ok(client) => return client,
            Err(error) if std::time::Instant::now() > deadline => {
                panic!("gRPC server did not become ready: {error}")
            }
            Err(_) => sleep(Duration::from_millis(100)).await,
        }
    }
}

fn authenticated_grpc_request<T>(body: T, api_key: &str) -> tonic::Request<T> {
    let mut request = tonic::Request::new(body);
    request.metadata_mut().insert(
        "authorization",
        format!("Api-Key {api_key}")
            .parse()
            .expect("authorization metadata"),
    );
    request
        .metadata_mut()
        .insert("x-tenant-id", TENANT.parse().expect("tenant metadata"));
    request
}

async fn grpc_query(client: &mut GrpcClient, api_key: &str, sql: &str) -> V2QueryResponse {
    let request = authenticated_grpc_request(
        V2QueryRequest {
            query: sql.to_string(),
            collection_id: String::new(),
            limit: None,
            offset: None,
        },
        api_key,
    );
    client
        .execute_query(request)
        .await
        .unwrap_or_else(|error| panic!("gRPC ExecuteQuery `{sql}`: {error}"))
        .into_inner()
}

async fn grpc_row_count(client: &mut GrpcClient, api_key: &str, sql: &str) -> usize {
    grpc_query(client, api_key, sql).await.rows.len()
}

async fn rest_sql_row_count(
    client: &HttpClient,
    server: &TestPgServer,
    api_key: &str,
    sql: &str,
) -> usize {
    let response = client
        .post(server.admin_url("/api/v2/sql"))
        .header(reqwest::header::AUTHORIZATION, format!("Api-Key {api_key}"))
        .json(&json!({"query": sql}))
        .send()
        .await
        .unwrap_or_else(|error| panic!("REST SQL `{sql}`: {error}"));
    let status = response.status();
    let body: Value = response
        .json()
        .await
        .unwrap_or_else(|error| panic!("REST SQL `{sql}` returned invalid JSON: {error}"));
    assert!(
        status.is_success(),
        "REST SQL `{sql}` failed with {status}: {body}"
    );
    body["rows"]
        .as_array()
        .unwrap_or_else(|| panic!("REST SQL response has no rows array: {body}"))
        .len()
}

async fn rest_record_search_ids(
    client: &HttpClient,
    server: &TestPgServer,
    api_key: &str,
    collection: &str,
) -> Vec<String> {
    let response = client
        .post(server.admin_url(&format!("/api/v2/collections/{collection}/search")))
        .header(reqwest::header::AUTHORIZATION, format!("Api-Key {api_key}"))
        .json(&json!({
            "vector": [1.0, 0.0, 0.0, 0.0],
            "top_k": 10
        }))
        .send()
        .await
        .unwrap_or_else(|error| panic!("REST record search: {error}"));
    let status = response.status();
    let body: Value = response.json().await.expect("REST search JSON body");
    assert!(
        status.is_success(),
        "REST record search failed with {status}: {body}"
    );
    body["results"]
        .as_array()
        .unwrap_or_else(|| panic!("REST search response has no results: {body}"))
        .iter()
        .map(|result| {
            result["id"]
                .as_str()
                .unwrap_or_else(|| panic!("REST search result has no id: {result}"))
                .to_string()
        })
        .collect()
}

async fn rest_record_get_status(
    client: &HttpClient,
    server: &TestPgServer,
    api_key: &str,
    collection: &str,
    record_id: &str,
) -> StatusCode {
    client
        .get(server.admin_url(&format!(
            "/api/v2/collections/{collection}/records/{record_id}?include_vector=false"
        )))
        .header(reqwest::header::AUTHORIZATION, format!("Api-Key {api_key}"))
        .send()
        .await
        .unwrap_or_else(|error| panic!("REST record get: {error}"))
        .status()
}

async fn grpc_record_search_ids(
    client: &mut GrpcClient,
    api_key: &str,
    collection: &str,
) -> Vec<String> {
    let request = authenticated_grpc_request(
        TypedSearchRequest {
            collection_id: collection.to_string(),
            query_vector: vec![1.0, 0.0, 0.0, 0.0],
            top_k: 10,
            ..Default::default()
        },
        api_key,
    );
    client
        .search(request)
        .await
        .unwrap_or_else(|error| panic!("gRPC record search: {error}"))
        .into_inner()
        .results
        .into_iter()
        .map(|result| result.id)
        .collect()
}

async fn grpc_record_stream_ids(
    client: &mut GrpcClient,
    api_key: &str,
    collection: &str,
) -> Vec<String> {
    let request = authenticated_grpc_request(
        TypedSearchRequest {
            collection_id: collection.to_string(),
            query_vector: vec![1.0, 0.0, 0.0, 0.0],
            top_k: 10,
            ..Default::default()
        },
        api_key,
    );
    let mut stream = client
        .search_stream(request)
        .await
        .unwrap_or_else(|error| panic!("gRPC record search stream: {error}"))
        .into_inner();
    let mut ids = Vec::new();
    while let Some(result) = stream
        .message()
        .await
        .unwrap_or_else(|error| panic!("gRPC record search stream item: {error}"))
    {
        ids.push(result.id);
    }
    ids
}

async fn grpc_record_found(
    client: &mut GrpcClient,
    api_key: &str,
    collection: &str,
    record_id: &str,
) -> bool {
    let request = authenticated_grpc_request(
        GetRecordRequest {
            collection_id: collection.to_string(),
            id: record_id.to_string(),
            include_vector: false,
        },
        api_key,
    );
    client
        .get_record(request)
        .await
        .unwrap_or_else(|error| panic!("gRPC record get: {error}"))
        .into_inner()
        .found
}

async fn connect_flight(server: &TestPgServer) -> FlightServiceClient<tonic::transport::Channel> {
    let channel = tonic::transport::Endpoint::from_shared(server.flight_url())
        .expect("Flight endpoint")
        .connect()
        .await
        .expect("Flight channel");
    FlightServiceClient::new(channel)
}

async fn flight_record_search_ids(
    client: &mut FlightServiceClient<tonic::transport::Channel>,
    api_key: &str,
    collection: &str,
) -> Vec<String> {
    let ticket = Ticket {
        ticket: serde_json::to_vec(&json!({
            "type": "vector_search",
            "collection_id": collection,
            "query_vector": [1.0, 0.0, 0.0, 0.0],
            "top_k": 10,
            "include_vector": false
        }))
        .expect("serialize Flight search ticket")
        .into(),
    };
    let response = client
        .do_get(authenticated_grpc_request(ticket, api_key))
        .await
        .unwrap_or_else(|error| panic!("Flight record search: {error}"))
        .into_inner();
    let stream = FlightRecordBatchStream::new_from_flight_data(
        response.map_err(|status| FlightError::Tonic(Box::new(status))),
    );
    let batches: Vec<RecordBatch> = stream
        .try_collect()
        .await
        .unwrap_or_else(|error| panic!("decode Flight record search: {error}"));

    let mut ids = Vec::new();
    for batch in batches {
        let id_column = batch
            .column_by_name("id")
            .expect("Flight search id column")
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("Flight search id column must be Utf8");
        ids.extend((0..id_column.len()).map(|index| id_column.value(index).to_string()));
    }
    ids
}

struct LiveRecordFixture {
    collection: String,
    eng_id: &'static str,
    hr_id: &'static str,
}

async fn create_live_record_fixture(
    client: &HttpClient,
    server: &TestPgServer,
    name_prefix: &str,
    engine: &str,
) -> LiveRecordFixture {
    let fixture = LiveRecordFixture {
        collection: server.unique_name(name_prefix),
        eng_id: "record-eng",
        hr_id: "record-hr",
    };
    let operator_auth = format!("Api-Key {OPERATOR_KEY}");
    let response = client
        .post(server.admin_url("/api/v2/collections"))
        .header(reqwest::header::AUTHORIZATION, &operator_auth)
        .json(&json!({
            "name": fixture.collection,
            "dimension": 4,
            "engine": engine,
            "enable_proxima_record": true
        }))
        .send()
        .await
        .expect("create record collection");
    assert_admin_success(response, "create record collection").await;

    let response = client
        .post(server.admin_url(&format!(
            "/api/v2/collections/{}/records/batch",
            fixture.collection
        )))
        .header(reqwest::header::AUTHORIZATION, &operator_auth)
        .json(&json!({
            "records": [
                {
                    "id": fixture.eng_id,
                    "vector": [1.0, 0.0, 0.0, 0.0],
                    "props": {"dept": "eng"}
                },
                {
                    "id": fixture.hr_id,
                    "vector": [0.99, 0.01, 0.0, 0.0],
                    "props": {"dept": "hr"}
                }
            ],
            "validate_schema": false
        }))
        .send()
        .await
        .expect("insert record fixtures");
    let inserted = assert_admin_success(response, "insert record fixtures").await;
    assert_eq!(inserted["inserted_count"], 2);
    fixture
}

async fn provision_live_record_policy(
    client: &HttpClient,
    server: &TestPgServer,
    predicate_object_id: u64,
) -> String {
    let operator_auth = format!("Api-Key {OPERATOR_KEY}");
    let response = client
        .post(server.admin_url("/api/v2/abac/attribute-bindings"))
        .header(reqwest::header::AUTHORIZATION, &operator_auth)
        .json(&json!({
            "subject_id": "alice",
            "tenant": TENANT,
            "attrs": {"dept": {"Str": "eng"}}
        }))
        .send()
        .await
        .expect("provision alice attributes");
    let binding = assert_admin_success(response, "provision alice attributes").await;

    let response = client
        .put(server.admin_url(&format!(
            "/api/v2/abac/predicate-objects/{predicate_object_id}"
        )))
        .header(reqwest::header::AUTHORIZATION, &operator_auth)
        .json(&json!({
            "Comparison": {
                "field": "dept",
                "operator": "Equals",
                "value": "eng"
            }
        }))
        .send()
        .await
        .expect("provision row predicate");
    assert_admin_success(response, "provision row predicate").await;

    let policy_path = format!(
        "/api/v2/abac/policy-bindings/{TENANT}/{}",
        predicate_object_id + 1
    );
    let response = client
        .put(server.admin_url(&policy_path))
        .header(reqwest::header::AUTHORIZATION, &operator_auth)
        .json(&json!({
            "scope": {"Namespace": 0},
            "effect": "Permit",
            "predicate_ref": predicate_object_id
        }))
        .send()
        .await
        .expect("provision record permit");
    let policy = assert_admin_success(response, "provision record permit").await;
    assert_eq!(
        policy["tenant_stable_id"].as_u64(),
        binding["tenant_stable_id"].as_u64()
    );
    policy_path
}

/// Same shape as [`provision_live_record_policy`], except the stored predicate
/// compares against `$subject.dept` instead of the literal `"eng"`.
///
/// ADR-090 L2.1: the placeholder must resolve to alice's SERVER-RESOLVED `dept`
/// attribute at compile time, so the visible rows are identical to the literal
/// case. The unit tests in `proximadb-abac` prove the substitution; this proves
/// it survives the real provisioning API and the real read path — an attribute
/// stored as a claim rather than server-resolved would deny here, and no unit
/// test could tell us that.
async fn provision_live_subject_parameterized_policy(
    client: &HttpClient,
    server: &TestPgServer,
    predicate_object_id: u64,
) -> String {
    let operator_auth = format!("Api-Key {OPERATOR_KEY}");
    let response = client
        .post(server.admin_url("/api/v2/abac/attribute-bindings"))
        .header(reqwest::header::AUTHORIZATION, &operator_auth)
        .json(&json!({
            "subject_id": "alice",
            "tenant": TENANT,
            "attrs": {"dept": {"Str": "eng"}}
        }))
        .send()
        .await
        .expect("provision alice attributes");
    assert_admin_success(response, "provision alice attributes").await;

    let response = client
        .put(server.admin_url(&format!(
            "/api/v2/abac/predicate-objects/{predicate_object_id}"
        )))
        .header(reqwest::header::AUTHORIZATION, &operator_auth)
        .json(&json!({
            "Comparison": {
                "field": "dept",
                "operator": "Equals",
                "value": "$subject.dept"
            }
        }))
        .send()
        .await
        .expect("provision subject-parameterized predicate");
    assert_admin_success(response, "provision subject-parameterized predicate").await;

    let policy_path = format!(
        "/api/v2/abac/policy-bindings/{TENANT}/{}",
        predicate_object_id + 1
    );
    let response = client
        .put(server.admin_url(&policy_path))
        .header(reqwest::header::AUTHORIZATION, &operator_auth)
        .json(&json!({
            "scope": {"Namespace": 0},
            "effect": "Permit",
            "predicate_ref": predicate_object_id
        }))
        .send()
        .await
        .expect("provision record permit");
    assert_admin_success(response, "provision record permit").await;
    policy_path
}

/// ADR-090 L2.1 end to end: a `$subject.<attr>` predicate selects exactly the
/// rows the equivalent literal predicate selects, through the real REST
/// provisioning API and the real read path.
///
/// The negative half matters as much as the positive: `hr_id` must stay hidden.
/// A substitution that silently failed would compare `dept` against the literal
/// string `"$subject.dept"`, match nothing, and hide BOTH rows — which reads as
/// "the policy is just restrictive" unless the admitted row is asserted too.
#[test]
fn rest_records_follow_a_subject_parameterized_predicate() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .thread_stack_size(8 * 1024 * 1024)
        .enable_all()
        .build()
        .expect("tokio runtime");
    runtime.block_on(rest_records_follow_a_subject_parameterized_predicate_inner());
}

async fn rest_records_follow_a_subject_parameterized_predicate_inner() {
    let server = start_live_server().await.expect("start live server");
    let (http, _) = server.rest_client().expect("HTTP client");
    let fixture = create_live_record_fixture(&http, &server, "abac_subject_param", "sst").await;

    let policy_path =
        provision_live_subject_parameterized_policy(&http, &server, 7_000_000_000).await;

    assert_eq!(
        rest_record_search_ids(&http, &server, ALICE_KEY, &fixture.collection).await,
        vec![fixture.eng_id.to_string()],
        "`$subject.dept` must resolve to alice's server-resolved dept and admit her row"
    );
    assert_eq!(
        rest_record_get_status(
            &http,
            &server,
            ALICE_KEY,
            &fixture.collection,
            fixture.hr_id
        )
        .await,
        StatusCode::NOT_FOUND,
        "the substituted predicate must still exclude a row from another dept"
    );

    revoke_live_policy(&http, &server, &policy_path).await;
    assert!(
        rest_record_search_ids(&http, &server, ALICE_KEY, &fixture.collection)
            .await
            .is_empty(),
        "a subject-parameterized policy must observe the hot revoke like any other"
    );
}

async fn revoke_live_policy(client: &HttpClient, server: &TestPgServer, policy_path: &str) {
    let response = client
        .delete(server.admin_url(policy_path))
        .header(
            reqwest::header::AUTHORIZATION,
            format!("Api-Key {OPERATOR_KEY}"),
        )
        .send()
        .await
        .expect("revoke record permit");
    assert_eq!(response.status(), StatusCode::NO_CONTENT);
}

async fn sql_search_ids(client: &AuthenticatedSqlClient, collection: &str) -> Vec<String> {
    let sql = format!("SELECT * FROM VECTOR_SEARCH('{collection}', '[1.0,0.0,0.0,0.0]', 10)");
    let response = sql_response(client, &sql).await;
    let rows = response["rows"].as_array();
    rows.unwrap_or_else(|| panic!("no rows: {response}"))
        .iter()
        .map(|row| row["id"].as_str().unwrap_or("?").to_string())
        .collect()
}

/// A row policy also holds for rows that a flush has moved to segments, on every
/// engine and over every record search.
#[test]
fn a_row_policy_holds_for_flushed_rows_on_every_engine() {
    run_with_large_stacks(a_row_policy_holds_for_flushed_rows_on_every_engine_inner());
}

async fn a_row_policy_holds_for_flushed_rows_on_every_engine_inner() {
    let server = start_live_server().await.expect("start live server");
    let (http, _) = server.rest_client().expect("HTTP client");
    let mut grpc = connect_grpc(&server).await;
    let mut flight = connect_flight(&server).await;
    let alice = connect(&server, "alice").await;
    provision_live_record_policy(&http, &server, 8_000_000_000).await;

    let mut seen = Vec::new();
    let mut expected = Vec::new();
    for engine in ["sst", "helix", "nova"] {
        let prefix = format!("abac_flushed_{engine}");
        let fixture = create_live_record_fixture(&http, &server, &prefix, engine).await;
        let name = &fixture.collection;
        server
            .db()
            .force_flush_tenant_collection(TENANT, name)
            .await
            .unwrap_or_else(|error| panic!("flush {engine}: {error:#}"));
        for (surface, ids) in [
            (
                "REST",
                rest_record_search_ids(&http, &server, ALICE_KEY, name).await,
            ),
            (
                "gRPC",
                grpc_record_search_ids(&mut grpc, ALICE_KEY, name).await,
            ),
            (
                "gRPC stream",
                grpc_record_stream_ids(&mut grpc, ALICE_KEY, name).await,
            ),
            (
                "Flight",
                flight_record_search_ids(&mut flight, ALICE_KEY, name).await,
            ),
            ("SQL search", sql_search_ids(&alice, name).await),
        ] {
            seen.push((engine, surface, ids));
            expected.push((engine, surface, vec![fixture.eng_id.to_string()]));
        }
    }
    assert_eq!(seen, expected, "alice may see the rows of dept=eng only");
}

/// The root crate's debug-build server future exceeds Tokio's 2 MiB default
/// worker stack in several existing pgwire E2Es. Use the repository's standard
/// 8 MiB integration-test runtime so the test measures the transport contract,
/// not debug-frame size (see `tpch_pgwire_e2e`).
#[test]
fn authenticated_sql_counts_follow_live_policy_provision_and_revoke() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .thread_stack_size(8 * 1024 * 1024)
        .enable_all()
        .build()
        .expect("tokio runtime");
    runtime.block_on(authenticated_sql_counts_follow_live_policy_provision_and_revoke_inner());
}

async fn authenticated_sql_counts_follow_live_policy_provision_and_revoke_inner() {
    let server = start_live_server().await.expect("start live server");
    assert!(
        tokio_postgres::connect(&server.pg_conn_str("alice"), tokio_postgres::NoTls)
            .await
            .is_err(),
        "authenticated fixture must not expose trust pgwire"
    );
    let alice = connect(&server, "alice").await;
    let table = server.unique_name("abac_live");
    exec(
        &alice,
        &format!("CREATE TABLE {table} (id INT PRIMARY KEY, value INT)"),
    )
    .await;
    exec(&alice, &format!("INSERT INTO {table} VALUES (1, 10)")).await;
    exec(&alice, &format!("INSERT INTO {table} VALUES (2, 20)")).await;

    let object_id = table_object_id(&alice, &table).await;
    let table_scope = u32::try_from(object_id).expect("ABAC table scope is u32");

    // Empty durable stores are deny-by-default. The request carries all four
    // identity fields through authenticated SQL, but neither subject membership nor a
    // table permit exists yet.
    assert_eq!(
        scalar(&alice, &format!("SELECT COUNT(*) FROM {table}")).await,
        "0",
        "unprovisioned governed reads must fail closed"
    );

    let (http, _) = server.rest_client().expect("HTTP client");
    let auth = format!("Api-Key {OPERATOR_KEY}");

    let response = http
        .post(server.admin_url("/api/v2/abac/attribute-bindings"))
        .header(reqwest::header::AUTHORIZATION, &auth)
        .json(&json!({
            "subject_id": "alice",
            "tenant": TENANT,
            "attrs": {}
        }))
        .send()
        .await
        .expect("provision alice binding");
    let binding = assert_admin_success(response, "provision attribute binding").await;
    assert_eq!(binding["subject_id"], "alice");

    // The URL object id identifies this policy-binding object; the scope carries
    // the independently discovered table object id.
    let policy_object_id = object_id + 1_000_000_000;
    let policy_path = format!("/api/v2/abac/policy-bindings/{TENANT}/{policy_object_id}");
    let response = http
        .put(server.admin_url(&policy_path))
        .header(reqwest::header::AUTHORIZATION, &auth)
        .json(&json!({
            "scope": {"Table": table_scope},
            "effect": "Permit"
        }))
        .send()
        .await
        .expect("provision table permit");
    let policy = assert_admin_success(response, "provision table permit").await;
    assert_eq!(
        policy["tenant_stable_id"].as_u64(),
        binding["tenant_stable_id"].as_u64()
    );

    assert_eq!(
        scalar(&alice, &format!("SELECT COUNT(*) FROM {table}")).await,
        "2",
        "policy mutation must be hot-visible to the existing authenticated SQL client"
    );

    let bob = connect(&server, "bob").await;
    assert_eq!(
        scalar(&bob, &format!("SELECT COUNT(*) FROM {table}")).await,
        "0",
        "a table permit must not admit a subject without an authority binding"
    );

    let response = http
        .delete(server.admin_url(&policy_path))
        .header(reqwest::header::AUTHORIZATION, &auth)
        .send()
        .await
        .expect("revoke table permit");
    assert_eq!(
        response.status(),
        StatusCode::NO_CONTENT,
        "policy revoke must succeed"
    );
    assert_eq!(
        scalar(&alice, &format!("SELECT COUNT(*) FROM {table}")).await,
        "0",
        "policy revoke must be hot-visible to the existing authenticated SQL client"
    );
}

/// The protobuf programmatic SQL surface is authenticated gRPC
/// `ProximaRecordService.ExecuteQuery`. Keep this as a separate live ratchet
/// from REST: gRPC obtains the subject
/// from a verified API key and therefore proves the load-bearing authenticated
/// carrier, distinct from pgwire's SCRAM-authenticated session identity.
#[test]
fn grpc_reads_follow_live_rest_policy_provision_and_revoke() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .thread_stack_size(8 * 1024 * 1024)
        .enable_all()
        .build()
        .expect("tokio runtime");
    runtime.block_on(grpc_reads_follow_live_rest_policy_provision_and_revoke_inner());
}

async fn grpc_reads_follow_live_rest_policy_provision_and_revoke_inner() {
    let server = start_live_server().await.expect("start live server");

    // Use authenticated REST SQL as the setup/operator surface. The assertions below
    // all cross the independently authenticated gRPC transport.
    let setup = connect(&server, "setup-operator").await;
    let table = server.unique_name("abac_grpc_live");
    exec(
        &setup,
        &format!("CREATE TABLE {table} (id INT PRIMARY KEY, value INT)"),
    )
    .await;
    exec(&setup, &format!("INSERT INTO {table} VALUES (1, 10)")).await;
    exec(&setup, &format!("INSERT INTO {table} VALUES (2, 20)")).await;

    let object_id = table_object_id(&setup, &table).await;
    let table_scope = u32::try_from(object_id).expect("ABAC table scope is u32");
    let sql = format!("SELECT id FROM {table}");
    let mut alice = connect_grpc(&server).await;
    let mut bob = connect_grpc(&server).await;

    assert_eq!(
        grpc_row_count(&mut alice, ALICE_KEY, &sql).await,
        0,
        "an authenticated but unprovisioned gRPC subject must fail closed"
    );

    let (http, _) = server.rest_client().expect("HTTP client");
    let auth = format!("Api-Key {OPERATOR_KEY}");
    let response = http
        .post(server.admin_url("/api/v2/abac/attribute-bindings"))
        .header(reqwest::header::AUTHORIZATION, &auth)
        .json(&json!({
            "subject_id": "alice",
            "tenant": TENANT,
            "attrs": {}
        }))
        .send()
        .await
        .expect("provision alice binding");
    let binding = assert_admin_success(response, "provision attribute binding").await;
    assert_eq!(binding["subject_id"], "alice");

    let policy_object_id = object_id + 2_000_000_000;
    let policy_path = format!("/api/v2/abac/policy-bindings/{TENANT}/{policy_object_id}");
    let response = http
        .put(server.admin_url(&policy_path))
        .header(reqwest::header::AUTHORIZATION, &auth)
        .json(&json!({
            "scope": {"Table": table_scope},
            "effect": "Permit"
        }))
        .send()
        .await
        .expect("provision table permit");
    let policy = assert_admin_success(response, "provision table permit").await;
    assert_eq!(
        policy["tenant_stable_id"].as_u64(),
        binding["tenant_stable_id"].as_u64()
    );

    let permitted = grpc_query(&mut alice, ALICE_KEY, &sql).await;
    assert_eq!(
        permitted.rows.len(),
        2,
        "the existing authenticated gRPC client must observe the hot permit"
    );
    assert!(
        permitted.rows.iter().all(|row| {
            row.values.get("id").is_some_and(|value| {
                value.value.as_ref().is_some_and(|inner| {
                    !matches!(
                        inner,
                        proximadb::proto::proximadb_v2::typed_value::Value::TextValue(_)
                    )
                })
            })
        }),
        "v2 gRPC SQL must carry native TypedValue cells, not JSON-wrapped v1 SqlValue"
    );
    assert_eq!(
        grpc_row_count(&mut bob, BOB_KEY, &sql).await,
        0,
        "the table permit must not admit another authenticated principal"
    );

    let response = http
        .delete(server.admin_url(&policy_path))
        .header(reqwest::header::AUTHORIZATION, &auth)
        .send()
        .await
        .expect("revoke table permit");
    assert_eq!(
        response.status(),
        StatusCode::NO_CONTENT,
        "policy revoke must succeed"
    );
    assert_eq!(
        grpc_row_count(&mut alice, ALICE_KEY, &sql).await,
        0,
        "the existing authenticated gRPC client must observe the hot revoke"
    );
}

/// The canonical SQL-over-REST surface must carry the same verified identity
/// and reach the same ABAC-protected relational scan as pgwire and gRPC.
#[test]
fn rest_sql_reads_follow_live_policy_provision_and_revoke() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .thread_stack_size(8 * 1024 * 1024)
        .enable_all()
        .build()
        .expect("tokio runtime");
    runtime.block_on(rest_sql_reads_follow_live_policy_provision_and_revoke_inner());
}

async fn rest_sql_reads_follow_live_policy_provision_and_revoke_inner() {
    let server = start_live_server().await.expect("start live server");
    let setup = connect(&server, "setup-operator").await;
    let table = server.unique_name("abac_rest_sql_live");
    exec(
        &setup,
        &format!("CREATE TABLE {table} (id INT PRIMARY KEY, value INT)"),
    )
    .await;
    exec(&setup, &format!("INSERT INTO {table} VALUES (1, 10)")).await;
    exec(&setup, &format!("INSERT INTO {table} VALUES (2, 20)")).await;

    let object_id = table_object_id(&setup, &table).await;
    let table_scope = u32::try_from(object_id).expect("ABAC table scope is u32");
    let sql = format!("SELECT id FROM {table}");
    let (http, _) = server.rest_client().expect("HTTP client");

    assert_eq!(
        rest_sql_row_count(&http, &server, ALICE_KEY, &sql).await,
        0,
        "an authenticated but unprovisioned REST SQL subject must fail closed"
    );

    let operator_auth = format!("Api-Key {OPERATOR_KEY}");
    let response = http
        .post(server.admin_url("/api/v2/abac/attribute-bindings"))
        .header(reqwest::header::AUTHORIZATION, &operator_auth)
        .json(&json!({
            "subject_id": "alice",
            "tenant": TENANT,
            "attrs": {}
        }))
        .send()
        .await
        .expect("provision alice binding");
    let binding = assert_admin_success(response, "provision attribute binding").await;

    let policy_object_id = object_id + 3_000_000_000;
    let policy_path = format!("/api/v2/abac/policy-bindings/{TENANT}/{policy_object_id}");
    let response = http
        .put(server.admin_url(&policy_path))
        .header(reqwest::header::AUTHORIZATION, &operator_auth)
        .json(&json!({
            "scope": {"Table": table_scope},
            "effect": "Permit"
        }))
        .send()
        .await
        .expect("provision table permit");
    let policy = assert_admin_success(response, "provision table permit").await;
    assert_eq!(
        policy["tenant_stable_id"].as_u64(),
        binding["tenant_stable_id"].as_u64()
    );

    assert_eq!(
        rest_sql_row_count(&http, &server, ALICE_KEY, &sql).await,
        2,
        "REST SQL must observe the hot permit"
    );
    assert_eq!(
        rest_sql_row_count(&http, &server, BOB_KEY, &sql).await,
        0,
        "the table permit must not admit another REST principal"
    );

    let response = http
        .delete(server.admin_url(&policy_path))
        .header(reqwest::header::AUTHORIZATION, &operator_auth)
        .send()
        .await
        .expect("revoke table permit");
    assert_eq!(response.status(), StatusCode::NO_CONTENT);
    assert_eq!(
        rest_sql_row_count(&http, &server, ALICE_KEY, &sql).await,
        0,
        "REST SQL must observe the hot revoke"
    );
}

/// Canonical REST record search and point-get must consume the same hot policy
/// stores as the operator control plane. The stored predicate is deliberately
/// row-selective so this proves enforcement, not merely route authentication.
#[test]
fn rest_records_follow_live_row_policy_provision_and_revoke() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .thread_stack_size(8 * 1024 * 1024)
        .enable_all()
        .build()
        .expect("tokio runtime");
    runtime.block_on(rest_records_follow_live_row_policy_provision_and_revoke_inner());
}

async fn rest_records_follow_live_row_policy_provision_and_revoke_inner() {
    let server = start_live_server().await.expect("start live server");
    let (http, _) = server.rest_client().expect("HTTP client");
    let fixture = create_live_record_fixture(&http, &server, "abac_rest_records", "sst").await;

    assert!(
        rest_record_search_ids(&http, &server, ALICE_KEY, &fixture.collection)
            .await
            .is_empty(),
        "an unprovisioned REST record principal must fail closed"
    );
    assert_eq!(
        rest_record_get_status(
            &http,
            &server,
            ALICE_KEY,
            &fixture.collection,
            fixture.eng_id,
        )
        .await,
        StatusCode::NOT_FOUND,
        "unprovisioned point-get must hide the record"
    );

    let policy_path = provision_live_record_policy(&http, &server, 4_000_000_000).await;

    let alice_ids = rest_record_search_ids(&http, &server, ALICE_KEY, &fixture.collection).await;
    assert_eq!(alice_ids, vec![fixture.eng_id.to_string()]);
    assert_eq!(
        rest_record_get_status(
            &http,
            &server,
            ALICE_KEY,
            &fixture.collection,
            fixture.eng_id,
        )
        .await,
        StatusCode::OK
    );
    assert_eq!(
        rest_record_get_status(
            &http,
            &server,
            ALICE_KEY,
            &fixture.collection,
            fixture.hr_id,
        )
        .await,
        StatusCode::NOT_FOUND,
        "point-get must post-filter a row that violates the stored predicate"
    );
    assert!(
        rest_record_search_ids(&http, &server, BOB_KEY, &fixture.collection)
            .await
            .is_empty(),
        "an unbound authenticated principal must remain denied"
    );

    revoke_live_policy(&http, &server, &policy_path).await;
    assert!(
        rest_record_search_ids(&http, &server, ALICE_KEY, &fixture.collection)
            .await
            .is_empty(),
        "record search must observe the hot revoke"
    );
    assert_eq!(
        rest_record_get_status(
            &http,
            &server,
            ALICE_KEY,
            &fixture.collection,
            fixture.eng_id,
        )
        .await,
        StatusCode::NOT_FOUND,
        "point-get must observe the hot revoke"
    );
}

/// Authenticated gRPC v2 search and point-get must project the credential-bound
/// subject into the same record read-context composition used by REST.
#[test]
fn grpc_records_follow_live_row_policy_provision_and_revoke() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .thread_stack_size(8 * 1024 * 1024)
        .enable_all()
        .build()
        .expect("tokio runtime");
    runtime.block_on(grpc_records_follow_live_row_policy_provision_and_revoke_inner());
}

async fn grpc_records_follow_live_row_policy_provision_and_revoke_inner() {
    let server = start_live_server().await.expect("start live server");
    let (http, _) = server.rest_client().expect("HTTP client");
    let fixture = create_live_record_fixture(&http, &server, "abac_grpc_records", "sst").await;
    let mut alice = connect_grpc(&server).await;
    let mut bob = connect_grpc(&server).await;

    assert!(
        grpc_record_search_ids(&mut alice, ALICE_KEY, &fixture.collection)
            .await
            .is_empty(),
        "an unprovisioned gRPC record principal must fail closed"
    );
    assert!(
        grpc_record_stream_ids(&mut alice, ALICE_KEY, &fixture.collection)
            .await
            .is_empty(),
        "the unprovisioned streaming search path must also fail closed"
    );
    assert!(
        !grpc_record_found(&mut alice, ALICE_KEY, &fixture.collection, fixture.eng_id,).await,
        "unprovisioned gRPC point-get must hide the record"
    );

    let policy_path = provision_live_record_policy(&http, &server, 5_000_000_000).await;

    let alice_ids = grpc_record_search_ids(&mut alice, ALICE_KEY, &fixture.collection).await;
    assert_eq!(alice_ids, vec![fixture.eng_id.to_string()]);
    let alice_stream_ids = grpc_record_stream_ids(&mut alice, ALICE_KEY, &fixture.collection).await;
    assert_eq!(alice_stream_ids, vec![fixture.eng_id.to_string()]);
    assert!(grpc_record_found(&mut alice, ALICE_KEY, &fixture.collection, fixture.eng_id,).await);
    assert!(
        !grpc_record_found(&mut alice, ALICE_KEY, &fixture.collection, fixture.hr_id,).await,
        "gRPC point-get must hide a row that violates the stored predicate"
    );
    assert!(
        grpc_record_search_ids(&mut bob, BOB_KEY, &fixture.collection)
            .await
            .is_empty(),
        "an unbound authenticated gRPC principal must remain denied"
    );

    revoke_live_policy(&http, &server, &policy_path).await;
    assert!(
        grpc_record_search_ids(&mut alice, ALICE_KEY, &fixture.collection)
            .await
            .is_empty(),
        "gRPC record search must observe the hot revoke"
    );
    assert!(
        grpc_record_stream_ids(&mut alice, ALICE_KEY, &fixture.collection)
            .await
            .is_empty(),
        "gRPC streaming search must observe the hot revoke"
    );
    assert!(
        !grpc_record_found(&mut alice, ALICE_KEY, &fixture.collection, fixture.eng_id,).await,
        "gRPC point-get must observe the hot revoke"
    );
}

/// Arrow Flight's canonical `type: vector_search` ticket must authenticate the
/// API key and project that principal into the same record-read authority as
/// REST and gRPC. Reusing each connected Flight client across policy mutations
/// proves authorization is evaluated per operation rather than cached at
/// connection establishment.
#[test]
fn flight_records_follow_live_row_policy_provision_and_revoke() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .thread_stack_size(8 * 1024 * 1024)
        .enable_all()
        .build()
        .expect("tokio runtime");
    runtime.block_on(flight_records_follow_live_row_policy_provision_and_revoke_inner());
}

async fn flight_records_follow_live_row_policy_provision_and_revoke_inner() {
    let server = start_live_server().await.expect("start live server");
    let (http, _) = server.rest_client().expect("HTTP client");
    let fixture = create_live_record_fixture(&http, &server, "abac_flight_records", "sst").await;
    let mut alice = connect_flight(&server).await;
    let mut bob = connect_flight(&server).await;

    assert!(
        flight_record_search_ids(&mut alice, ALICE_KEY, &fixture.collection)
            .await
            .is_empty(),
        "an unprovisioned Flight record principal must fail closed"
    );

    let policy_path = provision_live_record_policy(&http, &server, 6_000_000_000).await;

    assert_eq!(
        flight_record_search_ids(&mut alice, ALICE_KEY, &fixture.collection).await,
        vec![fixture.eng_id.to_string()],
        "Flight search must apply the stored row predicate"
    );
    assert!(
        flight_record_search_ids(&mut bob, BOB_KEY, &fixture.collection)
            .await
            .is_empty(),
        "an unbound authenticated Flight principal must remain denied"
    );

    revoke_live_policy(&http, &server, &policy_path).await;
    assert!(
        flight_record_search_ids(&mut alice, ALICE_KEY, &fixture.collection)
            .await
            .is_empty(),
        "the existing Flight client must observe the hot revoke"
    );
}

// ===========================================================================
// TD-AUTHZ-1 L1.2 — the GRANT ratchet: provision -> permit -> deny -> revoke
// over a live server. This is the documented flip-precondition for arming
// grant enforcement (PROXIMADB_AUTHZ_REQUIRE_GRANTS, or a tenant's `Enforce`
// posture): enforcement must not be turned on for anyone until this is green.
//
// SCOPE — same-tenant, deliberately. The cross-tenant variant is NOT written
// here because it cannot pass yet: three live read paths still retain rows by
// `record.tenant_id == tenant_context.tenant_id` (in
// `VectorOperationsService`'s scan, unflushed-listing and storage-inclusive
// list paths), so a foreign
// grantee is admitted by the catalog and then filtered to zero rows. Writing
// it now would produce a test that fails for reasons unrelated to grants. See
// the 2026-08-07 addendum in TD-TENANT-2; that predicate is itself load-bearing
// until the WAL read is tenant-keyed (the memtable readers take a bare
// collection id), so it cannot simply be deleted either.
// ===========================================================================

/// Set a tenant's grant-enforcement posture through the live admin API
/// (TD-SEC-2 Slice C). Returns once the write is durable and hot-visible.
async fn set_tenant_posture(client: &HttpClient, server: &TestPgServer, tenant: &str, mode: &str) {
    let response = client
        .put(server.admin_url(&format!("/api/v2/abac/tenant-posture/{tenant}")))
        .header(
            reqwest::header::AUTHORIZATION,
            format!("Api-Key {OPERATOR_KEY}"),
        )
        .json(&json!({ "grant_enforcement": mode }))
        .send()
        .await
        .expect("put tenant posture");
    assert_admin_success(response, &format!("set posture {mode}")).await;
}

/// Provision a Read grant over one collection for one subject of `tenant`.
/// Returns the grant id, so the revoke half of the ratchet can name it.
async fn provision_read_grant(
    client: &HttpClient,
    server: &TestPgServer,
    tenant: &str,
    subject: &str,
    table_object_id: u64,
) -> String {
    let response = client
        .post(server.admin_url("/api/v2/abac/grants"))
        .header(
            reqwest::header::AUTHORIZATION,
            format!("Api-Key {OPERATOR_KEY}"),
        )
        .json(&json!({
            "owner_tenant": tenant,
            "resource": { "Table": table_object_id },
            "grantee": { "tenant": tenant, "subject": subject },
            "actions": ["Read"],
        }))
        .send()
        .await
        .expect("post grant");
    let body = assert_admin_success(response, "provision grant").await;
    body.get("grant_id")
        .and_then(|v| v.as_str())
        .expect("grant_id in response")
        .to_string()
}

async fn revoke_grant(client: &HttpClient, server: &TestPgServer, tenant: &str, grant_id: &str) {
    let response = client
        .delete(server.admin_url(&format!("/api/v2/abac/grants/{tenant}/{grant_id}")))
        .header(
            reqwest::header::AUTHORIZATION,
            format!("Api-Key {OPERATOR_KEY}"),
        )
        .send()
        .await
        .expect("delete grant");
    assert_eq!(
        response.status(),
        StatusCode::NO_CONTENT,
        "revoke must be idempotent 204"
    );
}

#[test]
fn grant_enforcement_follows_live_provision_permit_deny_revoke() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .thread_stack_size(8 * 1024 * 1024)
        .enable_all()
        .build()
        .expect("tokio runtime");
    runtime.block_on(grant_ratchet_inner());
}

async fn grant_ratchet_inner() {
    let server = start_live_server().await.expect("start live server");
    let (http, _) = server.rest_client().expect("HTTP client");
    let fixture = create_live_record_fixture(&http, &server, "authz_grant_ratchet", "sst").await;

    // ABAC is fail-closed, so an unprovisioned principal reads nothing even
    // before grants exist. Provision the POLICY layer first: grants compose as
    // deny > absence-of-grant > grant, and the enforcement seam consults grants
    // only on the policy `Admit` arm — so a policy denial would mask everything
    // this test is trying to prove.
    let _policy_path = provision_live_record_policy(&http, &server, 4_100_000_000).await;

    // Baseline: posture is Off (the default), so admission is policy-only and
    // alice's row is visible. If this fails, every "denied ⇒ empty" assertion
    // below would pass vacuously against a broken fixture.
    let baseline = rest_record_search_ids(&http, &server, ALICE_KEY, &fixture.collection).await;
    assert!(
        !baseline.is_empty(),
        "the POLICY layer must admit before enforcement is armed, otherwise the \
         deny assertions below prove nothing"
    );

    let pg = connect(&server, "alice").await;
    let table_object_id = table_object_id(&pg, &fixture.collection).await;

    // 1. ARM: this tenant now requires a grant for every read.
    set_tenant_posture(&http, &server, TENANT, "Enforce").await;

    // 2. DENY: no grant exists yet, so the read is refused. Enforcement
    //    manifests as an empty result set — the read path fails CLOSED on
    //    DenyReason::NoApplicableGrant rather than returning rows.
    let denied = rest_record_search_ids(&http, &server, ALICE_KEY, &fixture.collection).await;
    assert!(
        denied.is_empty(),
        "with Enforce posture and no grant the read must be denied, got {denied:?}"
    );

    // 3. PERMIT: provision a Read grant for this subject over this collection.
    let grant_id = provision_read_grant(&http, &server, TENANT, "alice", table_object_id).await;
    let permitted = rest_record_search_ids(&http, &server, ALICE_KEY, &fixture.collection).await;
    assert!(
        !permitted.is_empty(),
        "an applicable grant must restore the read (hot-visible, no restart)"
    );
    assert_eq!(
        permitted.len(),
        baseline.len(),
        "a Read grant admits the same rows policy-only admission did — the \
         grant gates ADMISSION, it does not additionally filter rows (row-level \
         narrowing rides predicate_ref, which is L2)"
    );

    // 4. REVOKE: the entitlement is withdrawn and the read closes again.
    revoke_grant(&http, &server, TENANT, &grant_id).await;
    let revoked = rest_record_search_ids(&http, &server, ALICE_KEY, &fixture.collection).await;
    assert!(
        revoked.is_empty(),
        "revoking the grant must close the read again, got {revoked:?}"
    );

    // 5. DISARM: returning the tenant to Off restores policy-only admission.
    //    This is the Slice C guarantee that posture is reversible per tenant.
    set_tenant_posture(&http, &server, TENANT, "Off").await;
    let disarmed = rest_record_search_ids(&http, &server, ALICE_KEY, &fixture.collection).await;
    assert_eq!(
        disarmed.len(),
        baseline.len(),
        "posture Off must restore the pre-enforcement baseline"
    );
}

/// TD-USUB-3: a governed subject must get the **same SQL surface** as an ungoverned
/// one, and the rows it sees must still be the governed ones.
///
/// Before this, `relational_abac_required` forced `parquet_backed = false` and the
/// whole DataFusion dispatch block was skipped, so an ABAC-scoped session silently
/// lost CTEs, window functions, joins and subqueries — capability varied by **who
/// connected**, not by what was stored. Worse, on a native table a bare window
/// function did not decline but returned a silently wrong answer (the TD-187
/// residual: `val - lag(val)` came back as `val`).
///
/// The native table provider is safe for a governed subject because every row it
/// registers comes from `scan_table_relational`, which resolves the ABAC row filter
/// itself. This test is the proof of that claim: it asserts both halves — the
/// capability is restored **and** the row filtering still holds.
static NATIVE_PROVIDER_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// RAII guard for `PROXIMADB_NATIVE_TABLE_PROVIDER=1` across tests in this binary.
///
/// Acquires `NATIVE_PROVIDER_ENV_LOCK` before building a Tokio runtime and restores
/// the prior env value in `Drop` after the runtime has shut down, preventing
/// concurrent `set_var`/`remove_var` races and panic-leaks under `--test-threads=1`
/// or `nextest`.
struct NativeProviderEnvGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
    previous: Option<std::ffi::OsString>,
}

impl NativeProviderEnvGuard {
    fn enable() -> Self {
        let lock = NATIVE_PROVIDER_ENV_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let previous = std::env::var_os("PROXIMADB_NATIVE_TABLE_PROVIDER");
        // SAFETY: serialized by `NATIVE_PROVIDER_ENV_LOCK`, invoked before spawning
        // the test's Tokio runtime (and CI runs this binary under `--test-threads=1`
        // or nextest process-per-test isolation).
        unsafe { std::env::set_var("PROXIMADB_NATIVE_TABLE_PROVIDER", "1") };
        Self {
            _lock: lock,
            previous,
        }
    }
}

impl Drop for NativeProviderEnvGuard {
    fn drop(&mut self) {
        // SAFETY: called after the test's Tokio runtime has dropped while still
        // holding `NATIVE_PROVIDER_ENV_LOCK`.
        unsafe {
            match &self.previous {
                Some(val) => std::env::set_var("PROXIMADB_NATIVE_TABLE_PROVIDER", val),
                None => std::env::remove_var("PROXIMADB_NATIVE_TABLE_PROVIDER"),
            }
        }
    }
}

#[test]
fn governed_subject_gets_full_sql_surface_with_rows_still_filtered() {
    let _env_guard = NativeProviderEnvGuard::enable();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .thread_stack_size(8 * 1024 * 1024)
        .enable_all()
        .build()
        .expect("runtime");
    runtime.block_on(governed_subject_gets_full_sql_surface_with_rows_still_filtered_inner());
    drop(runtime);
}

async fn governed_subject_gets_full_sql_surface_with_rows_still_filtered_inner() {
    let server = start_live_server().await.expect("start live server");
    let alice = connect(&server, "alice").await;
    let table = server.unique_name("usub3");

    exec(
        &alice,
        &format!("CREATE TABLE {table} (id INT PRIMARY KEY, val INT)"),
    )
    .await;
    for (id, val) in [(1, 5), (2, 20), (3, 12), (4, 40)] {
        exec(&alice, &format!("INSERT INTO {table} VALUES ({id}, {val})")).await;
    }

    let object_id = table_object_id(&alice, &table).await;
    let table_scope = u32::try_from(object_id).expect("ABAC table scope is u32");

    // Deny-by-default: nothing is provisioned yet, so a governed read sees nothing.
    assert_eq!(
        scalar(&alice, &format!("SELECT COUNT(*) FROM {table}")).await,
        "0",
        "unprovisioned governed reads must fail closed"
    );

    let (http, _) = server.rest_client().expect("HTTP client");
    let auth = format!("Api-Key {OPERATOR_KEY}");

    let response = http
        .post(server.admin_url("/api/v2/abac/attribute-bindings"))
        .header(reqwest::header::AUTHORIZATION, &auth)
        .json(&json!({"subject_id": "alice", "tenant": TENANT, "attrs": {}}))
        .send()
        .await
        .expect("provision alice binding");
    assert_admin_success(response, "provision attribute binding").await;

    let policy_object_id = object_id + 1_000_000_000;
    let policy_path = format!("/api/v2/abac/policy-bindings/{TENANT}/{policy_object_id}");
    let response = http
        .put(server.admin_url(&policy_path))
        .header(reqwest::header::AUTHORIZATION, &auth)
        .json(&json!({"scope": {"Table": table_scope}, "effect": "Permit"}))
        .send()
        .await
        .expect("provision table permit");
    assert_admin_success(response, "provision table permit").await;

    // Baseline: the permit is live and all four rows are visible to alice.
    assert_eq!(
        scalar(&alice, &format!("SELECT COUNT(*) FROM {table}")).await,
        "4",
        "the table permit must be hot-visible"
    );

    // --- Capability half: shapes that were silently lost under ABAC -------------

    // CTE — previously unreachable for a governed subject (the `ctx.sql` fallback
    // lives on the DataFusion route, which ABAC skipped entirely).
    assert_eq!(
        scalar(
            &alice,
            &format!(
                "WITH hot AS (SELECT val FROM {table} WHERE val > 10) SELECT COUNT(*) FROM hot"
            )
        )
        .await,
        "3",
        "a CTE must serve for a governed subject (20, 12, 40 exceed 10)"
    );

    // Window function — previously returned a SILENTLY WRONG answer on a native
    // table (delta == val). Assert the real lagged difference, not merely that it ran.
    assert_eq!(
        scalar(
            &alice,
            &format!(
                "SELECT SUM(d) FROM (SELECT val - lag(val) OVER (ORDER BY id) AS d FROM {table}) t"
            )
        )
        .await,
        "35",
        "LAG must produce real deltas for a governed subject: (20-5)+(12-20)+(40-12) = 35"
    );

    // --- Enforcement half: the rows are still governed -------------------------

    // A subject with no authority binding must see nothing, through the SAME shapes.
    // This is the assertion that would fail if the native provider had bypassed ABAC.
    let bob = connect(&server, "bob").await;
    assert_eq!(
        scalar(&bob, &format!("SELECT COUNT(*) FROM {table}")).await,
        "0",
        "a table permit must not admit a subject without an authority binding"
    );
    assert_eq!(
        scalar(
            &bob,
            &format!(
                "WITH hot AS (SELECT val FROM {table} WHERE val > 10) SELECT COUNT(*) FROM hot"
            )
        )
        .await,
        "0",
        "the CTE route must not leak rows to an unbound subject"
    );
    assert_eq!(
        scalar(
            &bob,
            &format!(
                "SELECT COUNT(*) FROM (SELECT val - lag(val) OVER (ORDER BY id) AS d FROM {table}) t"
            )
        )
        .await,
        "0",
        "the window-function route must not leak rows to an unbound subject"
    );

    // Hot revoke must be observed through the new route too, not just the legacy one.
    revoke_live_policy(&http, &server, &policy_path).await;
    assert_eq!(
        scalar(
            &alice,
            &format!(
                "WITH hot AS (SELECT val FROM {table} WHERE val > 10) SELECT COUNT(*) FROM hot"
            )
        )
        .await,
        "0",
        "a revoke must be hot-visible through the DataFusion route as well"
    );

    server.shutdown().await;
}

fn extract_sql_rows(response: &Value) -> Vec<Vec<String>> {
    let columns: Vec<&str> = response["columns"]
        .as_array()
        .expect("SQL response columns array")
        .iter()
        .map(|c| c.as_str().expect("column name string"))
        .collect();
    response["rows"]
        .as_array()
        .expect("SQL response rows array")
        .iter()
        .map(|row| {
            columns
                .iter()
                .map(|col| match &row[*col] {
                    Value::Null => String::new(),
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                })
                .collect()
        })
        .collect()
}

async fn passthrough_sql(http: &HttpClient, base: &str, sql: &str) -> Value {
    let response = http
        .post(format!("{base}/api/v2/sql"))
        .header("x-tenant-id", TENANT)
        .json(&json!({"query": sql}))
        .send()
        .await
        .expect("passthrough SQL request");
    assert_admin_success(response, sql).await
}

fn usub3_matrix_queries(items: &str, dims: &str) -> Vec<(&'static str, String)> {
    vec![
        (
            "cte",
            format!(
                "WITH hot AS (SELECT id, grp, val FROM {items} WHERE val > 10) \
                 SELECT id, grp, val FROM hot ORDER BY id"
            ),
        ),
        (
            "window",
            format!(
                "SELECT id, val, val - lag(val) OVER (ORDER BY id) AS delta, \
                 rank() OVER (ORDER BY val DESC, id ASC) AS rnk \
                 FROM {items} ORDER BY id"
            ),
        ),
        (
            "inner_join",
            format!(
                "SELECT i.id, d.label, i.val \
                 FROM {items} i INNER JOIN {dims} d ON i.grp = d.grp ORDER BY i.id"
            ),
        ),
        (
            "left_join",
            format!(
                "SELECT i.id, d.label, i.val \
                 FROM {items} i LEFT JOIN {dims} d ON i.grp = d.grp ORDER BY i.id"
            ),
        ),
        (
            "correlated_subquery",
            format!(
                "SELECT i.id, i.val FROM {items} i \
                 WHERE i.val > (SELECT avg(i2.val) FROM {items} i2 WHERE i2.grp = i.grp) \
                 ORDER BY i.id"
            ),
        ),
        (
            "exists",
            format!(
                "SELECT i.id, i.val FROM {items} i \
                 WHERE EXISTS (SELECT 1 FROM {dims} d WHERE d.grp = i.grp AND d.active = 1) \
                 ORDER BY i.id"
            ),
        ),
        (
            "distinct_on",
            format!(
                "SELECT DISTINCT ON (grp) grp, id, val \
                 FROM {items} ORDER BY grp, val DESC, id ASC"
            ),
        ),
    ]
}

/// TD-USUB-3 Evidence Gate: run the identical 6 SQL shapes (CTE, window function,
/// INNER + LEFT JOIN, correlated subquery, EXISTS, DISTINCT ON) under
/// `PROXIMADB_NATIVE_TABLE_PROVIDER=1` as:
/// 1. Passthrough (ungoverned server, full dataset),
/// 2. Governed subject with unrestricted Permit (exact parity with passthrough),
/// 3. Governed ABAC-scoped subject (`region = 'public'`), proving zero capability
///    downgrade, zero restricted-row leakage, and zero predicate/aggregate
///    side-channel influence from restricted rows in joined/subquery tables,
/// 4. Unbound subject (`bob`) and hot-revoked subject (`alice`): 0 rows on every
///    shape without error or leakage.
#[test]
fn abac_passthrough_vs_governed_six_shape_matrix() {
    let _env_guard = NativeProviderEnvGuard::enable();
    std::thread::Builder::new()
        .name("usub3-abac-matrix".into())
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .thread_stack_size(8 * 1024 * 1024)
                .enable_all()
                .build()
                .expect("usub3 runtime");
            runtime.block_on(abac_passthrough_vs_governed_six_shape_matrix_inner());
            drop(runtime);
        })
        .expect("spawn usub3 thread")
        .join()
        .expect("usub3 thread panicked");
}

async fn abac_passthrough_vs_governed_six_shape_matrix_inner() {
    let dim_seed_rows: &[(i32, &str, i32, &str)] = &[
        (1, "alpha", 1, "public"),
        (2, "beta", 0, "public"),
        (3, "gamma", 1, "public"),
        (4, "secret-delta", 1, "secret"),
        // Public item id=6 has grp=99; only a restricted dim matches grp=99 with
        // active=1, proving JOIN and EXISTS cannot see or be influenced by it.
        (99, "secret-omega", 1, "secret"),
    ];
    let item_seed_rows: &[(i32, i32, i32, &str)] = &[
        (1, 1, 5, "public"),
        (2, 1, 20, "public"),
        (3, 1, 35, "public"),
        (4, 2, 12, "public"),
        (5, 3, 20, "public"),
        (6, 99, 15, "public"),
        // Restricted rows with large values: if leaked into correlated avg(),
        // window rank()/lag(), or DISTINCT ON, even the public rows' answers shift.
        (101, 1, 500, "secret"),
        (102, 2, 400, "secret"),
        (103, 4, 300, "secret"),
    ];

    let public_cte_rows = pg_server::owned_rows(&[
        &["2", "1", "20"],
        &["3", "1", "35"],
        &["4", "2", "12"],
        &["5", "3", "20"],
        &["6", "99", "15"],
    ]);
    let mut full_cte_rows = public_cte_rows.clone();
    full_cte_rows.extend(pg_server::owned_rows(&[
        &["101", "1", "500"],
        &["102", "2", "400"],
        &["103", "4", "300"],
    ]));

    let public_join_rows = pg_server::owned_rows(&[
        &["1", "alpha", "5"],
        &["2", "alpha", "20"],
        &["3", "alpha", "35"],
        &["4", "beta", "12"],
        &["5", "gamma", "20"],
    ]);
    let mut full_join_rows = public_join_rows.clone();
    full_join_rows.extend(pg_server::owned_rows(&[
        &["6", "secret-omega", "15"],
        &["101", "alpha", "500"],
        &["102", "beta", "400"],
        &["103", "secret-delta", "300"],
    ]));
    let mut public_left_join_rows = public_join_rows.clone();
    public_left_join_rows.push(vec!["6".into(), String::new(), "15".into()]);

    let expected_full: Vec<(&str, Vec<Vec<String>>)> = vec![
        ("cte", full_cte_rows),
        (
            "window",
            pg_server::owned_rows(&[
                &["1", "5", "", "9"],
                &["2", "20", "15", "5"],
                &["3", "35", "15", "4"],
                &["4", "12", "-23", "8"],
                &["5", "20", "8", "6"],
                &["6", "15", "-5", "7"],
                &["101", "500", "485", "1"],
                &["102", "400", "-100", "2"],
                &["103", "300", "-100", "3"],
            ]),
        ),
        ("inner_join", full_join_rows.clone()),
        ("left_join", full_join_rows),
        (
            "correlated_subquery",
            pg_server::owned_rows(&[&["101", "500"], &["102", "400"]]),
        ),
        (
            "exists",
            pg_server::owned_rows(&[
                &["1", "5"],
                &["2", "20"],
                &["3", "35"],
                &["5", "20"],
                &["6", "15"],
                &["101", "500"],
                &["103", "300"],
            ]),
        ),
        (
            "distinct_on",
            pg_server::owned_rows(&[
                &["1", "101", "500"],
                &["2", "102", "400"],
                &["3", "5", "20"],
                &["4", "103", "300"],
                &["99", "6", "15"],
            ]),
        ),
    ];

    let expected_public: Vec<(&str, Vec<Vec<String>>)> = vec![
        ("cte", public_cte_rows),
        (
            "window",
            pg_server::owned_rows(&[
                &["1", "5", "", "6"],
                &["2", "20", "15", "2"],
                &["3", "35", "15", "1"],
                &["4", "12", "-23", "5"],
                &["5", "20", "8", "3"],
                &["6", "15", "-5", "4"],
            ]),
        ),
        ("inner_join", public_join_rows),
        ("left_join", public_left_join_rows),
        // Public grp 1 avg = (5+20+35)/3 = 20, so id=3 (35) qualifies.
        // If secret row 101 (500) leaked into the inner avg, grp 1 avg would be 140
        // and id=3 would wrongly vanish.
        (
            "correlated_subquery",
            pg_server::owned_rows(&[&["3", "35"]]),
        ),
        // Public item id=6 (grp=99) MUST be excluded because its only matching
        // active dim (99, 'secret-omega', 1, 'secret') is restricted.
        (
            "exists",
            pg_server::owned_rows(&[&["1", "5"], &["2", "20"], &["3", "35"], &["5", "20"]]),
        ),
        (
            "distinct_on",
            pg_server::owned_rows(&[
                &["1", "3", "35"],
                &["2", "4", "12"],
                &["3", "5", "20"],
                &["99", "6", "15"],
            ]),
        ),
    ];

    // --- 1. Passthrough (ungoverned) baseline ---------------------------------
    let pt_server = TestPgServer::start()
        .await
        .expect("start passthrough server");
    let (pt_http, pt_base) = pt_server.rest_client().expect("passthrough HTTP client");
    let pt_items = pt_server.unique_name("usub3_pt_items");
    let pt_dims = pt_server.unique_name("usub3_pt_dims");
    passthrough_sql(
        &pt_http,
        &pt_base,
        &format!("CREATE TABLE {pt_items} (id INT PRIMARY KEY, grp INT, val INT, region TEXT)"),
    )
    .await;
    passthrough_sql(
        &pt_http,
        &pt_base,
        &format!(
            "CREATE TABLE {pt_dims} (grp INT PRIMARY KEY, label TEXT, active INT, region TEXT)"
        ),
    )
    .await;
    for &(grp, label, active, region) in dim_seed_rows {
        passthrough_sql(
            &pt_http,
            &pt_base,
            &format!("INSERT INTO {pt_dims} VALUES ({grp}, '{label}', {active}, '{region}')"),
        )
        .await;
    }
    for &(id, grp, val, region) in item_seed_rows {
        passthrough_sql(
            &pt_http,
            &pt_base,
            &format!("INSERT INTO {pt_items} VALUES ({id}, {grp}, {val}, '{region}')"),
        )
        .await;
    }

    let mut passthrough_results: HashMap<&str, Vec<Vec<String>>> = HashMap::new();
    for ((label, sql), (exp_label, exp_rows)) in usub3_matrix_queries(&pt_items, &pt_dims)
        .into_iter()
        .zip(expected_full.iter())
    {
        assert_eq!(label, *exp_label);
        let got = extract_sql_rows(&passthrough_sql(&pt_http, &pt_base, &sql).await);
        assert_eq!(
            got, *exp_rows,
            "passthrough `{label}` must see the full dataset"
        );
        passthrough_results.insert(label, got);
    }
    pt_server.shutdown().await;

    // --- 2. Governed server: unrestricted -> ABAC-scoped -> unbound -> revoked -
    let server = start_live_server().await.expect("start governed server");
    let setup = connect(&server, "setup-operator").await;
    let alice = connect(&server, "alice").await;
    let bob = connect(&server, "bob").await;

    let gov_items = server.unique_name("usub3_gov_items");
    let gov_dims = server.unique_name("usub3_gov_dims");
    exec(
        &setup,
        &format!("CREATE TABLE {gov_items} (id INT PRIMARY KEY, grp INT, val INT, region TEXT)"),
    )
    .await;
    exec(
        &setup,
        &format!(
            "CREATE TABLE {gov_dims} (grp INT PRIMARY KEY, label TEXT, active INT, region TEXT)"
        ),
    )
    .await;
    for &(grp, label, active, region) in dim_seed_rows {
        exec(
            &setup,
            &format!("INSERT INTO {gov_dims} VALUES ({grp}, '{label}', {active}, '{region}')"),
        )
        .await;
    }
    for &(id, grp, val, region) in item_seed_rows {
        exec(
            &setup,
            &format!("INSERT INTO {gov_items} VALUES ({id}, {grp}, {val}, '{region}')"),
        )
        .await;
    }

    let items_oid = table_object_id(&setup, &gov_items).await;
    let dims_oid = table_object_id(&setup, &gov_dims).await;
    let items_scope = u32::try_from(items_oid).expect("items table scope fits u32");
    let dims_scope = u32::try_from(dims_oid).expect("dims table scope fits u32");

    let (http, _) = server.rest_client().expect("governed HTTP client");
    let auth = format!("Api-Key {OPERATOR_KEY}");

    // Provision alice with server-resolved attribute `region = "public"`.
    let resp = http
        .post(server.admin_url("/api/v2/abac/attribute-bindings"))
        .header(reqwest::header::AUTHORIZATION, &auth)
        .json(&json!({
            "subject_id": "alice",
            "tenant": TENANT,
            "attrs": {"region": {"Str": "public"}}
        }))
        .send()
        .await
        .expect("provision alice attrs");
    assert_admin_success(resp, "provision alice attrs").await;

    let items_policy_path = format!(
        "/api/v2/abac/policy-bindings/{TENANT}/{}",
        items_oid + 8_100_000_000
    );
    let dims_policy_path = format!(
        "/api/v2/abac/policy-bindings/{TENANT}/{}",
        dims_oid + 8_200_000_000
    );

    let policy_targets = [
        (&items_policy_path, items_scope),
        (&dims_policy_path, dims_scope),
    ];

    async fn put_table_permits(
        http: &HttpClient,
        server: &TestPgServer,
        auth: &str,
        targets: &[(&String, u32)],
        predicate_ref: Option<u64>,
    ) {
        for &(path, scope) in targets {
            let mut payload = json!({"scope": {"Table": scope}, "effect": "Permit"});
            if let Some(pred) = predicate_ref {
                payload["predicate_ref"] = json!(pred);
            }
            let resp = http
                .put(server.admin_url(path))
                .header(reqwest::header::AUTHORIZATION, auth)
                .json(&payload)
                .send()
                .await
                .expect("provision table permit");
            assert_admin_success(resp, "provision table permit").await;
        }
    }

    // 2a. Unrestricted table permits: governed `alice` must match passthrough
    //     byte-for-byte on every shape (zero capability or value drift).
    put_table_permits(&http, &server, &auth, &policy_targets, None).await;

    let gov_queries = usub3_matrix_queries(&gov_items, &gov_dims);
    for (label, sql) in &gov_queries {
        let got = extract_sql_rows(&sql_response(&alice, sql).await);
        assert_eq!(
            got, passthrough_results[label],
            "governed unrestricted `{label}` must match passthrough identically"
        );
    }

    // 2b. Narrow both tables to ABAC row predicate `region = $subject.region`
    //     (`region = 'public'` for alice).
    let pred_oid: u64 = 8_300_000_000;
    let resp = http
        .put(server.admin_url(&format!("/api/v2/abac/predicate-objects/{pred_oid}")))
        .header(reqwest::header::AUTHORIZATION, &auth)
        .json(&json!({
            "Comparison": {
                "field": "region",
                "operator": "Equals",
                "value": "$subject.region"
            }
        }))
        .send()
        .await
        .expect("provision region predicate");
    assert_admin_success(resp, "provision region predicate").await;

    put_table_permits(&http, &server, &auth, &policy_targets, Some(pred_oid)).await;

    for ((label, sql), (exp_label, exp_rows)) in gov_queries.iter().zip(expected_public.iter()) {
        assert_eq!(*label, *exp_label);
        let got = extract_sql_rows(&sql_response(&alice, sql).await);
        for row in &got {
            for cell in row {
                assert!(
                    !cell.contains("secret")
                        && cell != "101"
                        && cell != "102"
                        && cell != "103"
                        && cell != "500"
                        && cell != "400"
                        && cell != "300",
                    "row leak in `{label}` for ABAC-scoped alice: {got:?}"
                );
            }
        }
        assert_eq!(
            got, *exp_rows,
            "ABAC-scoped `{label}` must match public-only expected output with zero side-channel influence"
        );
    }

    // 2c. Unbound subject (`bob`) sees 0 rows on EVERY shape — never errors, never leaks.
    for (label, sql) in &gov_queries {
        let got = extract_sql_rows(&sql_response(&bob, sql).await);
        assert!(
            got.is_empty(),
            "unbound subject `bob` leaked rows on `{label}`: {got:?}"
        );
    }

    // 2d. Hot revoke: revoking both permits immediately reduces `alice` to 0 rows
    //     on EVERY shape.
    revoke_live_policy(&http, &server, &items_policy_path).await;
    revoke_live_policy(&http, &server, &dims_policy_path).await;
    for (label, sql) in &gov_queries {
        let got = extract_sql_rows(&sql_response(&alice, sql).await);
        assert!(
            got.is_empty(),
            "revoked subject `alice` leaked rows on `{label}`: {got:?}"
        );
    }

    server.shutdown().await;
}

/// `/api/v2/sql` as `client`, returning the status and body WITHOUT asserting
/// success (for statements that must be rejected).
async fn sql_status(client: &AuthenticatedSqlClient, sql: &str) -> (StatusCode, String) {
    let response = client
        .http
        .post(&client.url)
        .header(
            reqwest::header::AUTHORIZATION,
            format!("Api-Key {}", client.key),
        )
        .header("x-tenant-id", TENANT)
        .json(&json!({"query": sql}))
        .send()
        .await
        .expect("SQL request");
    let status = response.status();
    (status, response.text().await.unwrap_or_default())
}

/// TD-SPINE-6 round 4 (MED-1) + TD-DML-3: an `ON CONFLICT DO UPDATE` may only
/// rewrite a conflicting row the governed caller can SEE. The `EXPLAIN
/// (ANALYZE)` write paths parsed the upsert with NO caller (an "internal"
/// statement), so the read policy never ran:
/// * pgwire (SCRAM-authenticated `alice`): `EXPLAIN (ANALYZE) INSERT … ON
///   CONFLICT DO UPDATE` of an invisible row must be 42501, like the plain
///   upsert (positive control on the same connection);
/// * the SQL authority (`/api/v2/sql`): the plain upsert and its `EXPLAIN
///   (ANALYZE)` form are 403 with the RLS message (the authority's write
///   dispatch never stamped the caller either);
/// * gRPC `ExecuteQuery` (the same authority): both are PERMISSION_DENIED.
///
/// The row is unchanged afterwards (read back once a permit exists).
#[test]
fn explain_analyze_upsert_enforces_the_on_conflict_read_policy() {
    run_with_large_stacks(explain_analyze_upsert_enforces_the_on_conflict_read_policy_inner());
}

async fn explain_analyze_upsert_enforces_the_on_conflict_read_policy_inner() {
    let server = start_server_with_pgwire().await;
    let alice = connect(&server, "alice").await;
    let table = server.unique_name("abac_upsert");
    exec(
        &alice,
        &format!("CREATE TABLE {table} (id INT PRIMARY KEY, value INT)"),
    )
    .await;
    exec(&alice, &format!("INSERT INTO {table} VALUES (1, 10)")).await;
    // Unprovisioned: alice cannot SEE row 1 (deny-by-default).
    assert_eq!(
        scalar(&alice, &format!("SELECT COUNT(*) FROM {table}")).await,
        "0"
    );
    let upsert =
        format!("INSERT INTO {table} VALUES (1, 99) ON CONFLICT (id) DO UPDATE SET value = 99");
    let analyzed = format!("EXPLAIN (ANALYZE) {upsert}");

    // pgwire, SCRAM-authenticated as alice.
    let pg = connect_pgwire_as_alice(&server).await;
    let sqlstate = |error: tokio_postgres::Error| {
        error
            .as_db_error()
            .map(|db| db.code().code().to_string())
            .unwrap_or_else(|| format!("<no db error: {error}>"))
    };
    // `DmlLockGuard` releases asynchronously (a spawned task on drop), so a
    // statement issued right after a rejected write can see a transient lock
    // conflict (55P03); retry ONLY that outcome. Tracked as TD-DMLLOCK-1
    // (docs/10-quality/td/TD-DMLLOCK-1-dml-lock-released-asynchronously-on-error-paths.adoc):
    // remove this retry once error exits release deterministically.
    async fn pg_outcome(
        pg: &tokio_postgres::Client,
        sql: &str,
        sqlstate: impl Fn(tokio_postgres::Error) -> String,
    ) -> Result<(), String> {
        for _ in 0..40 {
            match pg.simple_query(sql).await.map(|_| ()).map_err(&sqlstate) {
                Err(code) if code == "55P03" => sleep(Duration::from_millis(100)).await,
                outcome => return outcome,
            }
        }
        Err("55P03 (lock never released)".to_string())
    }
    let plain = pg_outcome(&pg, &upsert, sqlstate).await;
    let explained = pg_outcome(&pg, &analyzed, sqlstate).await;
    assert_eq!(
        (plain, explained),
        (Err("42501".to_string()), Err("42501".to_string())),
        "pgwire: the plain upsert (control) and its EXPLAIN (ANALYZE) form must both enforce the ON CONFLICT read policy"
    );

    // The SQL authority (REST /api/v2/sql).
    for sql in [&upsert, &analyzed] {
        // Same transient lock conflict as above (TD-DMLLOCK-1).
        let mut outcome = sql_status(&alice, sql).await;
        for _ in 0..40 {
            if !outcome.1.contains("lock conflict") {
                break;
            }
            sleep(Duration::from_millis(100)).await;
            outcome = sql_status(&alice, sql).await;
        }
        let (status, body) = outcome;
        assert!(
            status == StatusCode::FORBIDDEN && body.contains("row-level security"),
            "/api/v2/sql must enforce the ON CONFLICT read policy for {sql}: {status} {body}"
        );
    }

    // gRPC ExecuteQuery (round 5, LOW-D): the same authority write dispatch;
    // the typed RLS denial surfaces as PERMISSION_DENIED with its message.
    let mut grpc = connect_grpc(&server).await;
    for sql in [&upsert, &analyzed] {
        let mut outcome = None;
        for _ in 0..40 {
            let request = authenticated_grpc_request(
                V2QueryRequest {
                    query: sql.to_string(),
                    collection_id: String::new(),
                    limit: None,
                    offset: None,
                },
                ALICE_KEY,
            );
            match grpc.execute_query(request).await {
                // Transient lock conflict from the prior rejected write
                // (TD-DMLLOCK-1).
                Err(status) if status.code() == tonic::Code::Aborted => {
                    sleep(Duration::from_millis(100)).await;
                }
                other => {
                    outcome = Some(other);
                    break;
                }
            }
        }
        let status = outcome
            .expect("gRPC outcome")
            .expect_err("gRPC must reject the RLS-invisible upsert");
        assert!(
            status.code() == tonic::Code::PermissionDenied
                && status.message().contains("row-level security"),
            "gRPC must enforce the ON CONFLICT read policy for {sql}: {status:?}"
        );
    }

    // Read back with a permit: the row is unchanged.
    let object_id = table_object_id(&alice, &table).await;
    let table_scope = u32::try_from(object_id).expect("ABAC table scope is u32");
    let (http, _) = server.rest_client().expect("HTTP client");
    let auth = format!("Api-Key {OPERATOR_KEY}");
    let response = http
        .post(server.admin_url("/api/v2/abac/attribute-bindings"))
        .header(reqwest::header::AUTHORIZATION, &auth)
        .json(&json!({ "subject_id": "alice", "tenant": TENANT, "attrs": {} }))
        .send()
        .await
        .expect("provision alice binding");
    assert_admin_success(response, "provision attribute binding").await;
    let policy_path = format!(
        "/api/v2/abac/policy-bindings/{TENANT}/{}",
        object_id + 1_000_000_000
    );
    let response = http
        .put(server.admin_url(&policy_path))
        .header(reqwest::header::AUTHORIZATION, &auth)
        .json(&json!({ "scope": {"Table": table_scope}, "effect": "Permit" }))
        .send()
        .await
        .expect("provision table permit");
    assert_admin_success(response, "provision table permit").await;
    assert_eq!(
        scalar(&alice, &format!("SELECT value FROM {table} WHERE id = 1")).await,
        "10",
        "no ON CONFLICT DO UPDATE may have rewritten the invisible row"
    );
}

/// Run a test whose server needs more stack than a test thread has.
fn run_with_large_stacks(test: impl std::future::Future<Output = ()>) {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .thread_stack_size(8 * 1024 * 1024)
        .enable_all()
        .build()
        .expect("tokio runtime");
    runtime.block_on(test);
}

async fn start_server_with_pgwire() -> TestPgServer {
    TestPgServer::start_with(|config| {
        config.security = Some(transport_security_config());
        config.api.enable_pgwire = true;
    })
    .await
    .expect("start live server with authenticated pgwire")
}

async fn connect_pgwire_as_alice(server: &TestPgServer) -> tokio_postgres::Client {
    let (client, connection) =
        tokio_postgres::connect(&server.pg_conn_str("alice"), tokio_postgres::NoTls)
            .await
            .expect("SCRAM pgwire connect as alice");
    tokio::spawn(async move {
        let _ = connection.await;
    });
    client
}

/// INSERT … SELECT reads its source past the caller's row policy, so a governed
/// caller is refused on every interface, `EXPLAIN (ANALYZE)` included, and
/// nothing is copied (TD-INSSEL-1).
#[test]
fn insert_select_is_refused_for_a_governed_caller() {
    run_with_large_stacks(async {
        let server = start_server_with_pgwire().await;
        let alice = connect(&server, "alice").await;
        let (source, copy) = (
            server.unique_name("abac_src"),
            server.unique_name("abac_dst"),
        );
        for table in [&source, &copy] {
            let create = format!("CREATE TABLE {table} (id INT PRIMARY KEY, value INT)");
            exec(&alice, &create).await;
        }
        exec(&alice, &format!("INSERT INTO {source} VALUES (1, 10)")).await;
        let insert = format!("INSERT INTO {copy} (id, value) SELECT id, value FROM {source}");
        let analyzed = format!("EXPLAIN (ANALYZE) {insert}");

        let pg = connect_pgwire_as_alice(&server).await;
        let mut grpc = connect_grpc(&server).await;
        for sql in [&insert, &analyzed] {
            let error = pg.simple_query(sql).await.expect_err("pgwire must refuse");
            let db = error.as_db_error().expect("a server error");
            assert_eq!(db.code().code(), "0A000", "{sql}: {}", db.message());
            assert!(db.message().contains("access policy"), "{sql}: {db:?}");
            let (status, body) = sql_status(&alice, sql).await;
            assert!(
                status.is_client_error() && body.contains("access policy"),
                "REST {sql}: {status} {body}"
            );
            let query = V2QueryRequest {
                query: sql.to_string(),
                collection_id: String::new(),
                limit: None,
                offset: None,
            };
            let refused = grpc
                .execute_query(authenticated_grpc_request(query, ALICE_KEY))
                .await
                .expect_err("gRPC must refuse");
            assert!(
                refused.message().contains("access policy"),
                "{sql}: {refused:?}"
            );
        }
        server.shutdown().await;
    });
}

/// A table made with `USING DOCUMENT` is handed to the document reader only where the
/// relational reader does not refuse the statement: a plain `SELECT` keeps that refusal.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_plain_select_keeps_the_relational_refusal() {
    let server = start_server_with_pgwire().await;
    let alice = connect_pgwire_as_alice(&server).await;
    let table = server.unique_name("abac_docs");
    alice
        .simple_query(&format!(
            "CREATE TABLE {table} (id TEXT, data JSONB) USING DOCUMENT"
        ))
        .await
        .expect("the document table");
    let sql = format!("SELECT * FROM {table}");
    let simple = alice.simple_query(&sql).await.expect_err("simple protocol");
    let extended = alice
        .query(sql.as_str(), &[])
        .await
        .expect_err("extended protocol");
    for error in [simple, extended] {
        let said = error.as_db_error().expect("a server error");
        assert!(
            said.message().contains("legacy single-table reader"),
            "{}: {}",
            said.code().code(),
            said.message()
        );
    }
}
