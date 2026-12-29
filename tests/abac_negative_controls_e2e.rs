// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! TD-SHAPE-1 S5 / ADR-105 D7: Negative controls for access control across all
//! four production read surfaces (REST v2, gRPC v2, Arrow Flight, and pgwire)
//! plus the mandatory post-shortlist mutation control.
//!
//! For a principal that cannot read hidden rows (`dept = 'hr'`), we construct:
//! - Dataset A: `M = 8` visible (`dept = 'eng'`) rows.
//! - Dataset B: identical `M = 8` visible rows PLUS `N = 40` hidden (`dept = 'hr'`)
//!   rows positioned strictly closer to every query vector (similarity ~0.999 vs
//!   <= 0.85) and ranked strictly ahead in SQL `ORDER BY`.
//!
//! The negative controls prove:
//! 1. **Result-count and ID-set invariance** (`count(A) == count(B) == k`,
//!    exact same visible IDs) under BOTH conjunctive (`dept = 'eng'`) AND
//!    non-conjunctive (`dept = 'eng' OR dept = 'ops'`) policies across:
//!    - REST v2 (`POST .../search`, `GET .../records/{rid}`, `POST .../records/scan`)
//!    - gRPC v2 (`Search`, `SearchStream`, `GetRecord`)
//!    - Arrow Flight (`DoGet` `vector_search`)
//!    - pgwire SQL (native relational table, materialized Parquet table, and
//!      `<->` vector search on both a native collection and a catalog vector table)
//! 2. **Object-store request-count invariance** via `io_trace::set_trace_observer`:
//!    - `range_gets(B) == range_gets(A)` on flushed PAX vector reads and
//!      materialized Parquet scans.
//!    - `range_gets == 0 && get_ops == 0` for an unconditionally `Denied`
//!      principal (`mallory`) on every surface (search, point GET, scan, SQL).
//! 3. **Strict 3VL pre-candidate non-starvation**:
//!    - `NOT (dept = 'hr')` with `N = 40` closer hidden rows carrying absent or
//!      cross-type `dept` values still returns all `k = 5` visible `dept = 'eng'`
//!      rows (no post-shortlist starvation from 2VL/3VL mismatch).
//! 4. **Mandatory mutation control**:
//!    - Running the exact same A/B fixture through a mutated post-shortlist path
//!      (unfiltered top-k shortlist followed by `post_filter_search_results`)
//!      turns the negative control RED (`count(B) == 0 < k`) for both conjunctive
//!      and non-conjunctive policies.

#![cfg(feature = "abac-policy")]

use arrow_array::{Array, RecordBatch, StringArray};
use arrow_flight::{
    Ticket, decode::FlightRecordBatchStream, error::FlightError,
    flight_service_client::FlightServiceClient,
};
use futures::TryStreamExt;
use proximadb::security::rls::{AbacEnforcer, post_filter_search_results};
use proximadb::{
    core::search::{ComparisonOperator, FilterExpression},
    observability::io_trace::{self, IoTraceSnapshot},
    proto::proximadb_v2::{
        GetRecordRequest, TypedSearchRequest,
        proxima_record_service_client::ProximaRecordServiceClient,
    },
    security::{
        SecurityConfig,
        auth_service::{ApiKeyInfo, AuthenticationConfig, AuthenticationMethod, ScramUserConfig},
    },
};
use proximadb_abac::{
    AttributeBinding, InMemoryAttributeAuthority, InMemoryPolicyEpochs,
    InMemoryPredicateObjectStore, ReadContext, SystemReadReason,
};
use proximadb_catalog::fc_metamodel::{AttrValue, Effect, PolicyBinding, Scope, SubjectId, Target};
use proximadb_data_model::ProximaValue;
use proximadb_records::{EmbeddingCell, ProximaRecord, ProximaTreeNode};
use reqwest::{Client as HttpClient, StatusCode};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::time::sleep;
use tokio_postgres::{Client as PgClient, NoTls, SimpleQueryMessage};

#[path = "common/integration_test_helpers.rs"]
mod harness;
#[path = "common/pg_server.rs"]
mod pg_server;

use harness::UnifiedTestEnvironment;
use pg_server::TestPgServer;

const TENANT: &str = proximadb_tenant::DEFAULT_TENANT;
const OPERATOR_KEY: &str = "s5-operator-key";
const ALICE_KEY: &str = "s5-alice-key";
const MALLORY_KEY: &str = "s5-mallory-key";
const PG_PASS: &str = "s5-abac-pass";

const DIM: usize = 4;
const K: usize = 5;
const VISIBLE_M: usize = 8;
const HIDDEN_N: usize = 40;

/// Process-global trace collector guarded by a RAII installer. Because tests
/// inside this file either run in separate processes (nextest) or sequentially
/// (`--test-threads=1`), installing/clearing per test is deterministic.
static TRACE_CAPTURE: Mutex<Vec<IoTraceSnapshot>> = Mutex::new(Vec::new());

struct TraceObserverGuard;

impl TraceObserverGuard {
    fn install() -> Self {
        TRACE_CAPTURE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        io_trace::set_trace_observer(Some(Box::new(|snap, _tenant| {
            // Exclude background/provider-only scopes (e.g., async flush or
            // summary tasks) so only foreground query scopes are counted.
            if !snap.provider_only {
                TRACE_CAPTURE
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(snap.clone());
            }
        })));
        Self
    }

    fn clear(&self) {
        TRACE_CAPTURE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    fn drain_raw(&self) -> (u64, u64, usize) {
        let snaps = std::mem::take(&mut *TRACE_CAPTURE.lock().unwrap_or_else(|e| e.into_inner()));
        let count = snaps.len();
        let range_gets: u64 = snaps.iter().map(|s| s.range_gets).sum();
        let get_ops: u64 = snaps.iter().map(|s| s.get_ops).sum();
        (range_gets, get_ops, count)
    }

    /// Drain totals for a query expected to perform storage I/O and emit at
    /// least one foreground `io_trace` snapshot (proving observer wiring is
    /// non-vacuous before asserting zero-I/O denial on the same route).
    fn drain_observed_totals(&self) -> (u64, u64) {
        let (range_gets, get_ops, count) = self.drain_raw();
        assert!(
            count > 0,
            "expected at least one foreground io_trace snapshot to be emitted (observer check must not be vacuous)"
        );
        (range_gets, get_ops)
    }

    /// Drain totals for a `Denied` short-circuit query (`io_trace` elides
    /// empty snapshots when 0 storage I/O occurs, so `snaps` is empty on a
    /// true zero-I/O short-circuit).
    fn drain_totals(&self) -> (u64, u64) {
        let (range_gets, get_ops, _) = self.drain_raw();
        (range_gets, get_ops)
    }
}

impl Drop for TraceObserverGuard {
    fn drop(&mut self) {
        io_trace::set_trace_observer(None);
        TRACE_CAPTURE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }
}

fn make_api_key_entry(user_id: &str) -> ApiKeyInfo {
    ApiKeyInfo {
        user_id: user_id.to_owned(),
        tenant_id: Some(TENANT.to_owned()),
        permissions: vec!["*".to_owned()],
        roles: Vec::new(),
        created_at: None,
        expires_at: None,
        rate_limit_per_minute: None,
        ip_restrictions: Vec::new(),
    }
}

fn security_config() -> SecurityConfig {
    let api_keys: HashMap<String, ApiKeyInfo> = [
        (OPERATOR_KEY, "s5-operator"),
        (ALICE_KEY, "alice"),
        (MALLORY_KEY, "mallory"),
    ]
    .into_iter()
    .map(|(k, uid)| (k.to_owned(), make_api_key_entry(uid)))
    .collect();
    let scram_users: HashMap<String, ScramUserConfig> = ["setup-operator", "alice", "mallory"]
        .into_iter()
        .map(|u| {
            (
                u.to_owned(),
                ScramUserConfig {
                    password: Some(PG_PASS.to_owned()),
                    verifier: None,
                    tenant_id: Some(TENANT.to_owned()),
                    roles: Vec::new(),
                },
            )
        })
        .collect();
    let mut cfg = SecurityConfig {
        enabled: true,
        authentication: AuthenticationConfig {
            enabled: true,
            methods: vec![AuthenticationMethod::ApiKey],
            require_authentication: true,
            api_keys,
            scram_users,
            ..Default::default()
        },
        ..Default::default()
    };
    cfg.authentication.jwt.secret = "s5-test-secret".to_owned();
    cfg
}

async fn start_live_server() -> anyhow::Result<TestPgServer> {
    TestPgServer::start_with(|config| {
        config.security = Some(security_config());
        config.api.enable_pgwire = true;
    })
    .await
}

fn url(server: &TestPgServer, path: &str) -> String {
    format!("http://127.0.0.1:{}{path}", server.rest_port)
}

fn grpc_url(server: &TestPgServer) -> String {
    format!("http://127.0.0.1:{}", server.grpc_port)
}

fn flight_url(server: &TestPgServer) -> String {
    format!("http://127.0.0.1:{}", server.flight_port)
}

fn pg_conn_str(server: &TestPgServer, subject: &str) -> String {
    format!(
        "host=127.0.0.1 port={} user={subject} password={PG_PASS} dbname={TENANT} sslmode=disable",
        server.pg_port
    )
}

async fn connect_pg(server: &TestPgServer, subject: &str) -> PgClient {
    let conn_str = pg_conn_str(server, subject);
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    loop {
        match tokio_postgres::connect(&conn_str, NoTls).await {
            Ok((client, connection)) => {
                tokio::spawn(async move {
                    let _ = connection.await;
                });
                return client;
            }
            Err(err) if std::time::Instant::now() < deadline => {
                let _ = err;
                sleep(Duration::from_millis(100)).await;
            }
            Err(err) => panic!("pgwire SCRAM connect as `{subject}` failed: {err}"),
        }
    }
}

async fn pg_query_first_col(client: &PgClient, sql: &str) -> Vec<String> {
    let msgs = client
        .simple_query(sql)
        .await
        .unwrap_or_else(|err| panic!("pgwire query `{sql}` failed: {err:#?}"));
    msgs.into_iter()
        .filter_map(|msg| match msg {
            SimpleQueryMessage::Row(row) => row.get(0).map(str::to_string),
            _ => None,
        })
        .collect()
}

type GrpcClient = ProximaRecordServiceClient<tonic::transport::Channel>;

async fn connect_grpc(server: &TestPgServer) -> GrpcClient {
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    loop {
        match ProximaRecordServiceClient::connect(grpc_url(server)).await {
            Ok(client) => return client,
            Err(err) if std::time::Instant::now() < deadline => {
                let _ = err;
                sleep(Duration::from_millis(100)).await;
            }
            Err(err) => panic!("gRPC connect failed: {err}"),
        }
    }
}

async fn connect_flight(server: &TestPgServer) -> FlightServiceClient<tonic::transport::Channel> {
    let channel = tonic::transport::Endpoint::from_shared(flight_url(server))
        .expect("Flight endpoint")
        .connect()
        .await
        .expect("Flight channel");
    FlightServiceClient::new(channel)
}

fn auth_grpc<T>(body: T, api_key: &str) -> tonic::Request<T> {
    let mut req = tonic::Request::new(body);
    let md = req.metadata_mut();
    md.insert("x-tenant-id", TENANT.parse().expect("tenant header"));
    md.insert(
        "authorization",
        format!("Api-Key {api_key}").parse().expect("auth header"),
    );
    req
}

async fn assert_ok_json(response: reqwest::Response, op: &str) -> Value {
    let status = response.status();
    let body = response.text().await.expect("response body");
    assert!(status.is_success(), "{op} failed with {status}: {body}");
    if body.is_empty() {
        Value::Null
    } else {
        serde_json::from_str(&body)
            .unwrap_or_else(|err| panic!("{op} returned invalid JSON `{body}`: {err}"))
    }
}

/// Unit vector `[c, sqrt(1 - c^2), 0, 0]`. Since every vector lies on the
/// positive-y upper unit semicircle, cosine similarity and L2 distance (`<->`)
/// to any query `[1, eps, 0, 0]` (with small `eps >= 0`) induce the exact same
/// strict descending order in `c`.
fn unit_vec(cos_sim: f32) -> Vec<f32> {
    let sin_sim = (1.0 - cos_sim * cos_sim).max(0.0).sqrt();
    vec![cos_sim, sin_sim, 0.0, 0.0]
}

fn normalized_query(y_jitter: f32) -> Vec<f32> {
    let norm = (1.0f32 + y_jitter * y_jitter).sqrt();
    vec![1.0 / norm, y_jitter / norm, 0.0, 0.0]
}

fn visible_record_json(i: usize) -> Value {
    // Visible rows sit at cosine similarity 0.85, 0.83, ..., 0.71.
    let cos_sim = 0.85 - (i as f32) * 0.02;
    json!({
        "id": format!("eng-{i:02}"),
        "vector": unit_vec(cos_sim),
        "props": {"dept": "eng", "rank": i as i64}
    })
}

fn hidden_record_json(i: usize) -> Value {
    // Hidden rows sit strictly closer to query: cosine similarity 0.999..0.991.
    let cos_sim = 0.999 - (i as f32) * 0.0002;
    json!({
        "id": format!("hr-{i:02}"),
        "vector": unit_vec(cos_sim),
        "props": {"dept": "hr", "rank": -(i as i64 + 1)}
    })
}

async fn create_and_flush_collection(
    http: &HttpClient,
    server: &TestPgServer,
    name: &str,
    records: Vec<Value>,
) -> u64 {
    let op_auth = format!("Api-Key {OPERATOR_KEY}");
    let resp = http
        .post(url(server, "/api/v2/collections"))
        .header(reqwest::header::AUTHORIZATION, &op_auth)
        .json(&json!({
            "name": name,
            "dimension": DIM,
            "engine": "sst",
            "distance_metric": "cosine",
            "enable_proxima_record": false
        }))
        .send()
        .await
        .expect("create collection");
    let created = assert_ok_json(resp, "create collection").await;
    let object_id: u64 = created["collection_id"]
        .as_str()
        .unwrap_or_else(|| panic!("create collection response missing collection_id: {created}"))
        .parse()
        .unwrap_or_else(|err| panic!("collection_id not numeric ({created}): {err}"));

    let expected = records.len();
    let resp = http
        .post(url(
            server,
            &format!("/api/v2/collections/{name}/records/batch"),
        ))
        .header(reqwest::header::AUTHORIZATION, &op_auth)
        .json(&json!({
            "records": records,
            "validate_schema": false
        }))
        .send()
        .await
        .expect("insert batch");
    let inserted = assert_ok_json(resp, "insert batch").await;
    assert_eq!(inserted["inserted_count"], expected);

    // Flush into one immutable PAX segment so Stage F + RaBitQ cascade reads
    // hit real object-store range GETs.
    server
        .db()
        .force_flush_collection(name)
        .await
        .unwrap_or_else(|err| panic!("force_flush_collection({name}) failed: {err}"));
    object_id
}

async fn provision_subject_and_policy(
    http: &HttpClient,
    server: &TestPgServer,
    predicate_id: u64,
    binding_id: u64,
    scope: Value,
    predicate_json: Value,
) -> String {
    let op_auth = format!("Api-Key {OPERATOR_KEY}");
    let resp = http
        .post(url(server, "/api/v2/abac/attribute-bindings"))
        .header(reqwest::header::AUTHORIZATION, &op_auth)
        .json(&json!({
            "subject_id": "alice",
            "tenant": TENANT,
            "attrs": {"dept": {"Str": "eng"}}
        }))
        .send()
        .await
        .expect("attribute binding");
    assert_ok_json(resp, "attribute binding").await;

    let resp = http
        .put(url(
            server,
            &format!("/api/v2/abac/predicate-objects/{predicate_id}"),
        ))
        .header(reqwest::header::AUTHORIZATION, &op_auth)
        .json(&predicate_json)
        .send()
        .await
        .expect("predicate object");
    assert_ok_json(resp, "predicate object").await;

    let policy_path = format!("/api/v2/abac/policy-bindings/{TENANT}/{binding_id}");
    let resp = http
        .put(url(server, &policy_path))
        .header(reqwest::header::AUTHORIZATION, &op_auth)
        .json(&json!({
            "scope": scope,
            "effect": "Permit",
            "predicate_ref": predicate_id
        }))
        .send()
        .await
        .expect("policy binding");
    assert_ok_json(resp, "policy binding").await;
    policy_path
}

async fn revoke_policy(http: &HttpClient, server: &TestPgServer, policy_path: &str) {
    let resp = http
        .delete(url(server, policy_path))
        .header(
            reqwest::header::AUTHORIZATION,
            format!("Api-Key {OPERATOR_KEY}"),
        )
        .send()
        .await
        .expect("revoke policy");
    assert_eq!(resp.status(), StatusCode::NO_CONTENT);
}

async fn rest_search(
    http: &HttpClient,
    server: &TestPgServer,
    api_key: &str,
    collection: &str,
    query: &[f32],
    top_k: usize,
) -> Vec<String> {
    let resp = http
        .post(url(
            server,
            &format!("/api/v2/collections/{collection}/search"),
        ))
        .header(reqwest::header::AUTHORIZATION, format!("Api-Key {api_key}"))
        .json(&json!({
            "vector": query,
            "top_k": top_k
        }))
        .send()
        .await
        .expect("REST search");
    let body = assert_ok_json(resp, "REST search").await;
    body["results"]
        .as_array()
        .expect("results array")
        .iter()
        .map(|r| r["id"].as_str().expect("result id").to_string())
        .collect()
}

async fn rest_get_status(
    http: &HttpClient,
    server: &TestPgServer,
    api_key: &str,
    collection: &str,
    record_id: &str,
) -> StatusCode {
    http.get(url(
        server,
        &format!("/api/v2/collections/{collection}/records/{record_id}?include_vector=false"),
    ))
    .header(reqwest::header::AUTHORIZATION, format!("Api-Key {api_key}"))
    .send()
    .await
    .expect("REST get")
    .status()
}

async fn rest_scan(
    http: &HttpClient,
    server: &TestPgServer,
    api_key: &str,
    collection: &str,
    limit: u32,
) -> (Vec<String>, Option<String>) {
    let resp = http
        .post(url(
            server,
            &format!("/api/v2/collections/{collection}/records/scan"),
        ))
        .header(reqwest::header::AUTHORIZATION, format!("Api-Key {api_key}"))
        .json(&json!({
            "limit": limit,
            "include_vector": false
        }))
        .send()
        .await
        .expect("REST scan");
    let body = assert_ok_json(resp, "REST scan").await;
    let ids = body["records"]
        .as_array()
        .expect("scan records array")
        .iter()
        .map(|r| r["id"].as_str().expect("record id").to_string())
        .collect();
    let next = body["next_cursor"].as_str().map(str::to_string);
    (ids, next)
}

fn grpc_search_req(
    api_key: &str,
    collection: &str,
    query: &[f32],
    top_k: u32,
) -> tonic::Request<TypedSearchRequest> {
    auth_grpc(
        TypedSearchRequest {
            collection_id: collection.to_owned(),
            query_vector: query.to_vec(),
            top_k,
            ..Default::default()
        },
        api_key,
    )
}

async fn grpc_search(
    client: &mut GrpcClient,
    api_key: &str,
    collection: &str,
    query: &[f32],
    top_k: u32,
) -> Vec<String> {
    client
        .search(grpc_search_req(api_key, collection, query, top_k))
        .await
        .expect("gRPC Search")
        .into_inner()
        .results
        .into_iter()
        .map(|r| r.id)
        .collect()
}

async fn grpc_search_stream(
    client: &mut GrpcClient,
    api_key: &str,
    collection: &str,
    query: &[f32],
    top_k: u32,
) -> Vec<String> {
    let mut stream = client
        .search_stream(grpc_search_req(api_key, collection, query, top_k))
        .await
        .expect("gRPC SearchStream")
        .into_inner();
    let mut ids = Vec::new();
    while let Some(item) = stream.message().await.expect("SearchStream item") {
        ids.push(item.id);
    }
    ids
}

async fn grpc_get_found(
    client: &mut GrpcClient,
    api_key: &str,
    collection: &str,
    record_id: &str,
) -> bool {
    let req = auth_grpc(
        GetRecordRequest {
            collection_id: collection.to_string(),
            id: record_id.to_string(),
            include_vector: false,
        },
        api_key,
    );
    client
        .get_record(req)
        .await
        .expect("gRPC GetRecord")
        .into_inner()
        .found
}

async fn flight_search(
    client: &mut FlightServiceClient<tonic::transport::Channel>,
    api_key: &str,
    collection: &str,
    query: &[f32],
    top_k: usize,
) -> Vec<String> {
    let ticket = Ticket {
        ticket: serde_json::to_vec(&json!({
            "type": "vector_search",
            "collection_id": collection,
            "query_vector": query,
            "top_k": top_k,
            "include_vector": false
        }))
        .expect("serialize Flight ticket")
        .into(),
    };
    let batches: Vec<RecordBatch> = FlightRecordBatchStream::new_from_flight_data(
        client
            .do_get(auth_grpc(ticket, api_key))
            .await
            .expect("Flight DoGet")
            .into_inner()
            .map_err(|s| FlightError::Tonic(Box::new(s))),
    )
    .try_collect()
    .await
    .expect("decode Flight batches");
    let mut ids = Vec::new();
    for batch in batches {
        let id_col = batch
            .column_by_name("id")
            .expect("id column")
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("Utf8 id column");
        ids.extend((0..id_col.len()).map(|i| id_col.value(i).to_string()));
    }
    ids
}

async fn table_object_id(server: &TestPgServer, table: &str) -> u64 {
    let catalog_wal = server.data_dir().join("metadata/system-catalog.wal");
    let entries = proximadb::services::FramedTableWalAppender::read_entries_from_path(&catalog_wal)
        .await
        .expect("read catalog WAL");
    let catalog =
        proximadb::services::system_catalog_state::SystemCatalogState::from_wal_entries(&entries)
            .expect("replay catalog WAL");
    let identifier = proximadb_catalog::TableIdentifier::new(vec![TENANT.to_string()], table);
    catalog
        .get_table(&identifier)
        .unwrap_or_else(|| panic!("catalog missing table {identifier:?}"))
        .object_id
        .expect("table object_id")
}

fn conjunctive_policy_json() -> Value {
    json!({
        "Comparison": {
            "field": "dept",
            "operator": "Equals",
            "value": "eng"
        }
    })
}

fn non_conjunctive_or_policy_json() -> Value {
    json!({
        "Or": [
            {
                "Comparison": {
                    "field": "dept",
                    "operator": "Equals",
                    "value": "eng"
                }
            },
            {
                "Comparison": {
                    "field": "dept",
                    "operator": "Equals",
                    "value": "ops"
                }
            }
        ]
    })
}

/// Under `cargo test -- --test-threads=1` (which CI's `rust-integration-test-authz`
/// runs), multiple `TestPgServer` instances booted sequentially in one process
/// share process-wide WAL/manifest singletons (see `search_collection_tenant_scope_e2e.rs`).
/// Running each live-server test in a fresh subprocess guarantees pristine
/// per-test object-store / WAL / cache state regardless of runner.
fn run_in_isolated_process(test_name: &str, body: impl FnOnce()) {
    const ENV_KEY: &str = "ABAC_S5_ISOLATED_TEST";
    if std::env::var(ENV_KEY).as_deref() == Ok(test_name) {
        body();
        return;
    }
    let exe = std::env::current_exe().expect("current test executable");
    let output = std::process::Command::new(exe)
        .args(["--exact", test_name, "--nocapture"])
        .env(ENV_KEY, test_name)
        .output()
        .expect("spawn isolated S5 test process");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success()
            && stdout.contains("test result: ok. 1 passed; 0 failed; 0 ignored;"),
        "isolated S5 test `{test_name}` failed (status={}):\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
        output.status,
    );
}

fn run_with_large_stack<F: std::future::Future<Output = ()>>(fut: F) {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .thread_stack_size(8 * 1024 * 1024)
        .enable_all()
        .build()
        .expect("tokio runtime");
    runtime.block_on(fut);
}

/// Core S5 A/B negative control across REST v2, gRPC v2, Arrow Flight, and
/// pgwire `<->` for BOTH conjunctive (`dept = 'eng'`) and non-conjunctive
/// (`dept = 'eng' OR dept = 'ops'`) policies, plus 0-GET denial verification
/// for `mallory` on search, point GET, and paginated scan.
#[test]
fn vector_surfaces_ab_invariance_and_zero_io_deny() {
    run_in_isolated_process("vector_surfaces_ab_invariance_and_zero_io_deny", || {
        run_with_large_stack(vector_surfaces_ab_invariance_and_zero_io_deny_inner());
    });
}

async fn provision_ab_table_policies(
    http: &HttpClient,
    server: &TestPgServer,
    base_id: u64,
    oid_a: u64,
    oid_b: u64,
    policy_json: &Value,
) -> (String, String) {
    let path_a = provision_subject_and_policy(
        http,
        server,
        base_id,
        base_id + 1,
        json!({"Table": oid_a as u32}),
        policy_json.clone(),
    )
    .await;
    let path_b = provision_subject_and_policy(
        http,
        server,
        base_id + 2,
        base_id + 3,
        json!({"Table": oid_b as u32}),
        policy_json.clone(),
    )
    .await;
    (path_a, path_b)
}

fn expected_visible_top_k() -> Vec<String> {
    (0..K).map(|i| format!("eng-{i:02}")).collect()
}

fn policy_matrix(base_id: u64, step: u64) -> [(&'static str, u64, Value); 2] {
    [
        ("conjunctive_eq", base_id, conjunctive_policy_json()),
        (
            "non_conjunctive_or",
            base_id + step,
            non_conjunctive_or_policy_json(),
        ),
    ]
}

async fn vector_surfaces_ab_invariance_and_zero_io_deny_inner() {
    let trace_guard = TraceObserverGuard::install();
    let server = start_live_server().await.expect("start live server");
    let (http, _) = server.rest_client().expect("HTTP client");
    let mut grpc = connect_grpc(&server).await;
    let mut flight = connect_flight(&server).await;
    let pg_alice = connect_pg(&server, "alice").await;
    let pg_mallory = connect_pg(&server, "mallory").await;
    let expected_top_k = expected_visible_top_k();

    for (label, pred_id, policy_json) in policy_matrix(9_100_001, 10) {
        // Fresh flushed collections per policy case so invariants caches start
        // cold identically for Dataset A and Dataset B.
        let coll_a = server.unique_name(&format!("s5_a_{label}"));
        let coll_b = server.unique_name(&format!("s5_b_{label}"));

        let visible_rows: Vec<Value> = (0..VISIBLE_M).map(visible_record_json).collect();
        let mut combined_rows = visible_rows.clone();
        combined_rows.extend((0..HIDDEN_N).map(hidden_record_json));

        let oid_a = create_and_flush_collection(&http, &server, &coll_a, visible_rows).await;
        let oid_b = create_and_flush_collection(&http, &server, &coll_b, combined_rows).await;

        let (policy_path_a, policy_path_b) =
            provision_ab_table_policies(&http, &server, pred_id, oid_a, oid_b, &policy_json).await;

        // 1. REST v2 search — A vs B (cold segment read)
        let q_rest = normalized_query(0.001);
        trace_guard.clear();
        let rest_a = rest_search(&http, &server, ALICE_KEY, &coll_a, &q_rest, K).await;
        let (rest_gets_a, _) = trace_guard.drain_observed_totals();

        trace_guard.clear();
        let rest_b = rest_search(&http, &server, ALICE_KEY, &coll_b, &q_rest, K).await;
        let (rest_gets_b, _) = trace_guard.drain_observed_totals();

        assert_eq!(rest_a, expected_top_k, "[{label}] REST search A");
        assert_eq!(rest_b, rest_a, "[{label}] REST search B == A");
        assert!(
            rest_gets_a > 0,
            "[{label}] REST search A must perform flushed PAX range GETs"
        );
        assert_eq!(
            rest_gets_b, rest_gets_a,
            "[{label}] REST search range_gets(B)={rest_gets_b} must equal range_gets(A)={rest_gets_a}"
        );

        // 2. gRPC v2 Search — A vs B (distinct query vector so query cache misses)
        let q_grpc = normalized_query(0.002);
        trace_guard.clear();
        let grpc_a = grpc_search(&mut grpc, ALICE_KEY, &coll_a, &q_grpc, K as u32).await;
        let (grpc_gets_a, _) = trace_guard.drain_observed_totals();

        trace_guard.clear();
        let grpc_b = grpc_search(&mut grpc, ALICE_KEY, &coll_b, &q_grpc, K as u32).await;
        let (grpc_gets_b, _) = trace_guard.drain_observed_totals();

        assert_eq!(grpc_a, expected_top_k, "[{label}] gRPC Search A");
        assert_eq!(grpc_b, grpc_a, "[{label}] gRPC Search B == A");
        assert!(
            grpc_gets_a > 0,
            "[{label}] gRPC Search A must perform flushed PAX range GETs"
        );
        assert_eq!(
            grpc_gets_b, grpc_gets_a,
            "[{label}] gRPC Search range_gets(B)={grpc_gets_b} must equal range_gets(A)={grpc_gets_a}"
        );

        // 3. gRPC v2 SearchStream — A vs B
        let q_stream = normalized_query(0.003);
        trace_guard.clear();
        let stream_a = grpc_search_stream(&mut grpc, ALICE_KEY, &coll_a, &q_stream, K as u32).await;
        let (stream_gets_a, _) = trace_guard.drain_observed_totals();

        trace_guard.clear();
        let stream_b = grpc_search_stream(&mut grpc, ALICE_KEY, &coll_b, &q_stream, K as u32).await;
        let (stream_gets_b, _) = trace_guard.drain_observed_totals();

        assert_eq!(stream_a, expected_top_k, "[{label}] gRPC SearchStream A");
        assert_eq!(stream_b, stream_a, "[{label}] gRPC SearchStream B == A");
        assert!(
            stream_gets_a > 0,
            "[{label}] gRPC SearchStream A must perform flushed PAX range GETs"
        );
        assert_eq!(
            stream_gets_b, stream_gets_a,
            "[{label}] gRPC SearchStream range_gets(B)={stream_gets_b} must equal range_gets(A)={stream_gets_a}"
        );

        // 4. Arrow Flight DoGet (vector_search) — A vs B
        let q_flight = normalized_query(0.004);
        trace_guard.clear();
        let flight_a = flight_search(&mut flight, ALICE_KEY, &coll_a, &q_flight, K).await;
        let (flight_gets_a, _) = trace_guard.drain_observed_totals();

        trace_guard.clear();
        let flight_b = flight_search(&mut flight, ALICE_KEY, &coll_b, &q_flight, K).await;
        let (flight_gets_b, _) = trace_guard.drain_observed_totals();

        assert_eq!(flight_a, expected_top_k, "[{label}] Flight DoGet A");
        assert_eq!(flight_b, flight_a, "[{label}] Flight DoGet B == A");
        assert!(
            flight_gets_a > 0,
            "[{label}] Flight DoGet A must perform flushed PAX range GETs"
        );
        assert_eq!(
            flight_gets_b, flight_gets_a,
            "[{label}] Flight DoGet range_gets(B)={flight_gets_b} must equal range_gets(A)={flight_gets_a}"
        );

        // 5. pgwire `<->` on native flushed collection — A vs B
        let q_pg = normalized_query(0.005);
        let q_pg_lit = format!("[{},{},{},{}]", q_pg[0], q_pg[1], q_pg[2], q_pg[3]);
        trace_guard.clear();
        let pg_a = pg_query_first_col(
            &pg_alice,
            &format!("SELECT id FROM {coll_a} ORDER BY embedding <-> '{q_pg_lit}' LIMIT {K}"),
        )
        .await;
        let (pg_gets_a, pg_ops_a) = trace_guard.drain_observed_totals();

        trace_guard.clear();
        let pg_b = pg_query_first_col(
            &pg_alice,
            &format!("SELECT id FROM {coll_b} ORDER BY embedding <-> '{q_pg_lit}' LIMIT {K}"),
        )
        .await;
        let (pg_gets_b, pg_ops_b) = trace_guard.drain_observed_totals();

        assert_eq!(
            pg_a, expected_top_k,
            "[{label}] pgwire <-> A (pg_gets_a={pg_gets_a}, pg_ops_a={pg_ops_a})"
        );
        assert_eq!(pg_b, pg_a, "[{label}] pgwire <-> B == A");
        assert!(
            pg_ops_a > 0,
            "[{label}] pgwire <-> A must perform flushed PAX storage reads"
        );
        assert_eq!(
            (pg_gets_b, pg_ops_b),
            (pg_gets_a, pg_ops_a),
            "[{label}] pgwire <-> storage requests (B)=({pg_gets_b},{pg_ops_b}) must equal (A)=({pg_gets_a},{pg_ops_a})"
        );

        // 6. REST v2 records/scan — hidden rows must never leak or consume limit;
        //    also verify alice's flushed scan performs >0 storage reads so mallory == (0,0)
        //    below is non-vacuous.
        trace_guard.clear();
        let (scan_a, next_a) = rest_scan(&http, &server, ALICE_KEY, &coll_a, K as u32).await;
        let (scan_rg_a, scan_ops_a) = trace_guard.drain_observed_totals();
        assert!(
            scan_rg_a + scan_ops_a > 0,
            "[{label}] alice REST scan A must perform >0 flushed storage reads"
        );
        trace_guard.clear();
        let (scan_b, next_b) = rest_scan(&http, &server, ALICE_KEY, &coll_b, K as u32).await;
        let (scan_rg_b, scan_ops_b) = trace_guard.drain_observed_totals();
        assert!(
            scan_rg_b + scan_ops_b > 0,
            "[{label}] alice REST scan B must perform >0 flushed storage reads"
        );
        assert_eq!(scan_a.len(), K, "[{label}] REST scan A count");
        assert_eq!(
            scan_b.len(),
            K,
            "[{label}] REST scan B count (no limit starvation)"
        );
        assert!(
            scan_b.iter().all(|id| id.starts_with("eng-")),
            "[{label}] REST scan B must only return visible eng records; got {scan_b:?}"
        );
        assert!(
            next_a.is_some() && next_b.is_some(),
            "[{label}] remaining visible rows yield cursor"
        );

        // 7. REST & gRPC point GET for alice: visible allowed, hidden concealed;
        //    assert alice's flushed GETs perform >0 storage reads so mallory == (0,0)
        //    below is non-vacuous.
        trace_guard.clear();
        assert_eq!(
            rest_get_status(&http, &server, ALICE_KEY, &coll_b, "eng-00").await,
            StatusCode::OK,
            "[{label}] alice must read visible eng-00"
        );
        let (get_rg, get_ops) = trace_guard.drain_observed_totals();
        assert!(
            get_rg + get_ops > 0,
            "[{label}] alice REST point GET must perform >0 flushed storage reads"
        );
        assert_eq!(
            rest_get_status(&http, &server, ALICE_KEY, &coll_b, "hr-00").await,
            StatusCode::NOT_FOUND,
            "[{label}] alice must not read hidden hr-00"
        );
        trace_guard.clear();
        assert!(grpc_get_found(&mut grpc, ALICE_KEY, &coll_b, "eng-00").await);
        let (grpc_get_rg, grpc_get_ops) = trace_guard.drain_observed_totals();
        assert!(
            grpc_get_rg + grpc_get_ops > 0,
            "[{label}] alice gRPC GetRecord must perform >0 flushed storage reads"
        );
        assert!(!grpc_get_found(&mut grpc, ALICE_KEY, &coll_b, "hr-00").await);

        // 8. Unconditionally Denied principal (`mallory`) — ZERO storage GETs
        //    across REST search, REST point GET, REST scan, gRPC Search,
        //    gRPC SearchStream, gRPC GetRecord, Arrow Flight DoGet, and pgwire <->!
        trace_guard.clear();
        let m_rest = rest_search(&http, &server, MALLORY_KEY, &coll_b, &q_rest, K).await;
        let (rg, ops) = trace_guard.drain_totals();
        assert!(
            m_rest.is_empty(),
            "[{label}] mallory REST search must be empty"
        );
        assert_eq!(
            (rg, ops),
            (0, 0),
            "[{label}] mallory REST search must do 0 storage GETs"
        );

        trace_guard.clear();
        let m_get = rest_get_status(&http, &server, MALLORY_KEY, &coll_b, "eng-00").await;
        let (rg, ops) = trace_guard.drain_totals();
        assert_eq!(
            m_get,
            StatusCode::NOT_FOUND,
            "[{label}] mallory REST GET must be 404"
        );
        assert_eq!(
            (rg, ops),
            (0, 0),
            "[{label}] mallory REST GET must do 0 storage GETs"
        );

        trace_guard.clear();
        let (m_scan, m_next) = rest_scan(&http, &server, MALLORY_KEY, &coll_b, K as u32).await;
        let (rg, ops) = trace_guard.drain_totals();
        assert!(
            m_scan.is_empty() && m_next.is_none(),
            "[{label}] mallory REST scan must be empty"
        );
        assert_eq!(
            (rg, ops),
            (0, 0),
            "[{label}] mallory REST scan must do 0 storage GETs"
        );

        trace_guard.clear();
        let m_grpc = grpc_search(&mut grpc, MALLORY_KEY, &coll_b, &q_grpc, K as u32).await;
        let (rg, ops) = trace_guard.drain_totals();
        assert!(
            m_grpc.is_empty(),
            "[{label}] mallory gRPC Search must be empty"
        );
        assert_eq!(
            (rg, ops),
            (0, 0),
            "[{label}] mallory gRPC Search must do 0 storage GETs"
        );

        trace_guard.clear();
        let m_stream =
            grpc_search_stream(&mut grpc, MALLORY_KEY, &coll_b, &q_stream, K as u32).await;
        let (rg, ops) = trace_guard.drain_totals();
        assert!(
            m_stream.is_empty(),
            "[{label}] mallory gRPC SearchStream must be empty"
        );
        assert_eq!(
            (rg, ops),
            (0, 0),
            "[{label}] mallory gRPC SearchStream must do 0 storage GETs"
        );

        trace_guard.clear();
        let m_grpc_get = grpc_get_found(&mut grpc, MALLORY_KEY, &coll_b, "eng-00").await;
        let (rg, ops) = trace_guard.drain_totals();
        assert!(
            !m_grpc_get,
            "[{label}] mallory gRPC GetRecord must return found=false"
        );
        assert_eq!(
            (rg, ops),
            (0, 0),
            "[{label}] mallory gRPC GetRecord must do 0 storage GETs"
        );

        trace_guard.clear();
        let m_flight = flight_search(&mut flight, MALLORY_KEY, &coll_b, &q_flight, K).await;
        let (rg, ops) = trace_guard.drain_totals();
        assert!(
            m_flight.is_empty(),
            "[{label}] mallory Flight DoGet must be empty"
        );
        assert_eq!(
            (rg, ops),
            (0, 0),
            "[{label}] mallory Flight DoGet must do 0 storage GETs"
        );

        trace_guard.clear();
        let m_pg = pg_mallory
            .simple_query(&format!(
                "SELECT id FROM {coll_b} ORDER BY embedding <-> '{q_pg_lit}' LIMIT {K}"
            ))
            .await;
        let (rg, ops) = trace_guard.drain_totals();
        assert!(
            m_pg.is_err()
                || m_pg
                    .as_ref()
                    .map(|msgs| !msgs.iter().any(|m| matches!(m, SimpleQueryMessage::Row(_))))
                    .unwrap_or(false),
            "[{label}] mallory pgwire <-> must deny or return 0 rows"
        );
        assert_eq!(
            (rg, ops),
            (0, 0),
            "[{label}] mallory pgwire <-> must do 0 storage GETs"
        );

        revoke_policy(&http, &server, &policy_path_a).await;
        revoke_policy(&http, &server, &policy_path_b).await;
    }
}

/// S5 pgwire SQL negative controls across BOTH native relational tables,
/// materialized Parquet tables (DataFusion `AbacTableProvider`), and catalog
/// vector tables (`<->`), for both conjunctive and non-conjunctive policies,
/// plus zero-I/O `Denied` enforcement for `mallory`.
#[test]
fn pgwire_sql_native_parquet_and_catalog_vector_negative_controls() {
    run_in_isolated_process(
        "pgwire_sql_native_parquet_and_catalog_vector_negative_controls",
        || {
            run_with_large_stack(
                pgwire_sql_native_parquet_and_catalog_vector_negative_controls_inner(),
            );
        },
    );
}

async fn pgwire_sql_native_parquet_and_catalog_vector_negative_controls_inner() {
    let trace_guard = TraceObserverGuard::install();
    let server = start_live_server().await.expect("start live server");
    let (http, _) = server.rest_client().expect("HTTP client");

    let pg_op = connect_pg(&server, "setup-operator").await;
    let pg_alice = connect_pg(&server, "alice").await;
    let pg_mallory = connect_pg(&server, "mallory").await;
    let expected_top_k = expected_visible_top_k();

    for (label, base_id, policy_json) in policy_matrix(9_200_001, 100) {
        // --- A. Relational tables (tested pre-MATERIALIZE = native AND post-MATERIALIZE = Parquet) ---
        let tbl_a = server.unique_name(&format!("s5_sql_a_{label}"));
        let tbl_b = server.unique_name(&format!("s5_sql_b_{label}"));

        for tbl in [&tbl_a, &tbl_b] {
            pg_op
                .simple_query(&format!(
                    "CREATE TABLE {tbl} (id TEXT PRIMARY KEY, dept TEXT, sort_order INT)"
                ))
                .await
                .unwrap_or_else(|e| panic!("CREATE TABLE {tbl}: {e}"));
        }

        let vis_values: Vec<String> = (0..VISIBLE_M)
            .map(|i| format!("('eng-{i:02}', 'eng', {})", 100 + i))
            .collect();
        let hid_values: Vec<String> = (0..HIDDEN_N)
            .map(|i| format!("('hr-{i:02}', 'hr', {})", i))
            .collect();

        pg_op
            .simple_query(&format!(
                "INSERT INTO {tbl_a} (id, dept, sort_order) VALUES {}",
                vis_values.join(", ")
            ))
            .await
            .expect("insert tbl_a");
        pg_op
            .simple_query(&format!(
                "INSERT INTO {tbl_b} (id, dept, sort_order) VALUES {}, {}",
                hid_values.join(", "),
                vis_values.join(", ")
            ))
            .await
            .expect("insert tbl_b");

        let oid_a = table_object_id(&server, &tbl_a).await;
        let oid_b = table_object_id(&server, &tbl_b).await;

        let (p_a, p_b) =
            provision_ab_table_policies(&http, &server, base_id, oid_a, oid_b, &policy_json).await;

        // 1. Native relational table (pre-MATERIALIZE): hidden rows ranked 0..39
        //    ahead of visible rows 100..107 must NOT starve LIMIT 5.
        let sql_a = format!("SELECT id, sort_order FROM {tbl_a} ORDER BY sort_order ASC LIMIT {K}");
        let sql_b = format!("SELECT id, sort_order FROM {tbl_b} ORDER BY sort_order ASC LIMIT {K}");

        let native_a = pg_query_first_col(&pg_alice, &sql_a).await;
        let native_b = pg_query_first_col(&pg_alice, &sql_b).await;
        assert_eq!(native_a, expected_top_k, "[{label}] pgwire native A");
        assert_eq!(native_b, native_a, "[{label}] pgwire native B == A");

        trace_guard.clear();
        let native_mallory = pg_query_first_col(&pg_mallory, &sql_b).await;
        let (rg, ops) = trace_guard.drain_totals();
        assert!(
            native_mallory.is_empty(),
            "[{label}] mallory native SQL must be empty"
        );
        assert_eq!(
            (rg, ops),
            (0, 0),
            "[{label}] mallory native SQL must do 0 storage GETs"
        );

        // 2. Materialized Parquet table (DataFusion + AbacTableProvider)
        pg_op
            .simple_query(&format!("ALTER TABLE {tbl_a} MATERIALIZE"))
            .await
            .expect("MATERIALIZE tbl_a");
        pg_op
            .simple_query(&format!("ALTER TABLE {tbl_b} MATERIALIZE"))
            .await
            .expect("MATERIALIZE tbl_b");

        trace_guard.clear();
        let pq_a = pg_query_first_col(&pg_alice, &sql_a).await;
        let (pq_gets_a, pq_ops_a) = trace_guard.drain_observed_totals();

        trace_guard.clear();
        let pq_b = pg_query_first_col(&pg_alice, &sql_b).await;
        let (pq_gets_b, pq_ops_b) = trace_guard.drain_observed_totals();

        assert_eq!(pq_a, expected_top_k, "[{label}] pgwire Parquet A");
        assert_eq!(pq_b, pq_a, "[{label}] pgwire Parquet B == A");
        assert!(
            pq_gets_a > 0,
            "[{label}] pgwire Parquet A must perform Parquet object-store range GETs"
        );
        assert_eq!(
            (pq_gets_b, pq_ops_b),
            (pq_gets_a, pq_ops_a),
            "[{label}] pgwire Parquet I/O (B)=({pq_gets_b},{pq_ops_b}) must equal (A)=({pq_gets_a},{pq_ops_a})"
        );

        trace_guard.clear();
        let pq_mallory = pg_query_first_col(&pg_mallory, &sql_b).await;
        let (rg, ops) = trace_guard.drain_totals();
        assert!(
            pq_mallory.is_empty(),
            "[{label}] mallory Parquet SQL must be empty"
        );
        assert_eq!(
            (rg, ops),
            (0, 0),
            "[{label}] mallory Parquet SQL must do 0 storage GETs"
        );

        // --- B. Catalog vector table (`<->` over pgwire) ---
        let vec_a = server.unique_name(&format!("s5_cvec_a_{label}"));
        let vec_b = server.unique_name(&format!("s5_cvec_b_{label}"));
        for tbl in [&vec_a, &vec_b] {
            pg_op
                .simple_query(&format!(
                    "CREATE TABLE {tbl} (id TEXT PRIMARY KEY, dept TEXT, embedding VECTOR(4))"
                ))
                .await
                .unwrap_or_else(|e| panic!("CREATE TABLE {tbl}: {e}"));
        }

        let vis_vec_vals: Vec<String> = (0..VISIBLE_M)
            .map(|i| {
                let v = unit_vec(0.85 - (i as f32) * 0.02);
                format!(
                    "('eng-{i:02}', 'eng', '[{},{},{},{}]')",
                    v[0], v[1], v[2], v[3]
                )
            })
            .collect();
        let hid_vec_vals: Vec<String> = (0..HIDDEN_N)
            .map(|i| {
                let v = unit_vec(0.999 - (i as f32) * 0.0002);
                format!(
                    "('hr-{i:02}', 'hr', '[{},{},{},{}]')",
                    v[0], v[1], v[2], v[3]
                )
            })
            .collect();

        pg_op
            .simple_query(&format!(
                "INSERT INTO {vec_a} (id, dept, embedding) VALUES {}",
                vis_vec_vals.join(", ")
            ))
            .await
            .expect("insert vec_a");
        pg_op
            .simple_query(&format!(
                "INSERT INTO {vec_b} (id, dept, embedding) VALUES {}, {}",
                hid_vec_vals.join(", "),
                vis_vec_vals.join(", ")
            ))
            .await
            .expect("insert vec_b");

        let void_a = table_object_id(&server, &vec_a).await;
        let void_b = table_object_id(&server, &vec_b).await;

        let (pv_a, pv_b) =
            provision_ab_table_policies(&http, &server, base_id + 10, void_a, void_b, &policy_json)
                .await;

        let cvec_a = pg_query_first_col(
            &pg_alice,
            &format!(
                "SELECT id FROM {vec_a} ORDER BY embedding <-> '[1.0, 0.0, 0.0, 0.0]' LIMIT {K}"
            ),
        )
        .await;
        let cvec_b = pg_query_first_col(
            &pg_alice,
            &format!(
                "SELECT id FROM {vec_b} ORDER BY embedding <-> '[1.0, 0.0, 0.0, 0.0]' LIMIT {K}"
            ),
        )
        .await;
        assert_eq!(cvec_a, expected_top_k, "[{label}] pgwire catalog <-> A");
        assert_eq!(cvec_b, cvec_a, "[{label}] pgwire catalog <-> B == A");

        trace_guard.clear();
        let cvec_mallory = pg_query_first_col(
            &pg_mallory,
            &format!(
                "SELECT id FROM {vec_b} ORDER BY embedding <-> '[1.0, 0.0, 0.0, 0.0]' LIMIT {K}"
            ),
        )
        .await;
        let (rg, ops) = trace_guard.drain_totals();
        assert!(
            cvec_mallory.is_empty(),
            "[{label}] mallory pgwire catalog <-> must be empty"
        );
        assert_eq!(
            (rg, ops),
            (0, 0),
            "[{label}] mallory pgwire catalog <-> must do 0 storage GETs"
        );

        for path in [p_a, p_b, pv_a, pv_b] {
            revoke_policy(&http, &server, &path).await;
        }
    }
}

/// Strict 3VL pre-candidate non-starvation control: under `NOT (dept = 'hr')`,
/// records whose `dept` field is absent or cross-type (integer `42`) are denied
/// by strict 3VL (`UNKNOWN ⇒ deny`). Because `strict_security_filter` is
/// evaluated pre-candidate in WAL and PAX Stage F / exact scan, `N = 40` closer
/// absent/cross-type hidden rows never enter the shortlist and never starve
/// `top_k`.
#[test]
fn strict_3vl_not_policy_does_not_starve_topk_on_absent_or_cross_type_rows() {
    run_in_isolated_process(
        "strict_3vl_not_policy_does_not_starve_topk_on_absent_or_cross_type_rows",
        || {
            run_with_large_stack(
                strict_3vl_not_policy_does_not_starve_topk_on_absent_or_cross_type_rows_inner(),
            );
        },
    );
}

async fn strict_3vl_not_policy_does_not_starve_topk_on_absent_or_cross_type_rows_inner() {
    let server = start_live_server().await.expect("start live server");
    let (http, _) = server.rest_client().expect("HTTP client");

    let coll = server.unique_name("s5_strict_not");
    let mut records: Vec<Value> = (0..VISIBLE_M).map(visible_record_json).collect();
    // Add 20 closer rows with absent `dept` + 20 closer rows with integer `dept`.
    for i in 0..20usize {
        let cos_sim = 0.999 - (i as f32) * 0.0002;
        records.push(json!({
            "id": format!("absent-{i:02}"),
            "vector": unit_vec(cos_sim),
            "props": {"other": "x"}
        }));
    }
    for i in 0..20usize {
        let cos_sim = 0.994 - (i as f32) * 0.0002;
        records.push(json!({
            "id": format!("xtype-{i:02}"),
            "vector": unit_vec(cos_sim),
            "props": {"dept": 42}
        }));
    }
    let oid = create_and_flush_collection(&http, &server, &coll, records).await;

    let not_hr_policy = json!({
        "Not": {
            "Comparison": {
                "field": "dept",
                "operator": "Equals",
                "value": "hr"
            }
        }
    });
    let policy_path = provision_subject_and_policy(
        &http,
        &server,
        9_300_001,
        9_300_002,
        json!({"Table": oid as u32}),
        not_hr_policy,
    )
    .await;

    let expected_top_k: Vec<String> = (0..K).map(|i| format!("eng-{i:02}")).collect();
    let got = rest_search(&http, &server, ALICE_KEY, &coll, &normalized_query(0.0), K).await;
    assert_eq!(
        got, expected_top_k,
        "NOT (dept = 'hr') must deny absent/cross-type rows pre-candidate without starving top_k"
    );

    revoke_policy(&http, &server, &policy_path).await;
}

/// Mandatory S5 mutation control (ADR-105 D7 / TD-SHAPE-1 S5):
/// "a mutation that moves the predicate after the shortlist turns them red."
///
/// Builds the exact same A/B fixture (`M = 8` visible at lower similarity,
/// `N = 40` hidden at similarity ~0.999, `k = 5`) on the real `VectorOperationsService`
/// and runs BOTH:
/// 1. The real pre-candidate ABAC path (`ReadContext::Client`) -> PASSES the
///    negative control (`count(A) == count(B) == k`, identical visible IDs).
/// 2. The mutated post-shortlist path (top-k shortlist computed without ABAC
///    pushdown, then filtered by `post_filter_search_results`) -> FAILS the
///    negative control (`count(B) == 0 < k`) for BOTH conjunctive `dept = 'eng'`
///    AND non-conjunctive `dept = 'eng' OR dept = 'ops'` policies!
#[tokio::test]
async fn mutation_control_moving_predicate_after_shortlist_turns_negative_control_red() {
    const TENANT_ID: u64 = 11;
    const NS_ID: u16 = 0;
    const TBL_ID: u32 = 301;

    let expected_top_k: Vec<String> = (0..K).map(|i| format!("eng-{i:02}")).collect();
    let query = normalized_query(0.0);

    let cases: [(&str, FilterExpression); 2] = [
        (
            "conjunctive_eq",
            FilterExpression::Comparison {
                field: "dept".to_string(),
                operator: ComparisonOperator::Equals,
                value: json!("eng"),
            },
        ),
        (
            "non_conjunctive_or",
            FilterExpression::Or(vec![
                FilterExpression::Comparison {
                    field: "dept".to_string(),
                    operator: ComparisonOperator::Equals,
                    value: json!("eng"),
                },
                FilterExpression::Comparison {
                    field: "dept".to_string(),
                    operator: ComparisonOperator::Equals,
                    value: json!("ops"),
                },
            ]),
        ),
    ];

    for (label, security_expr) in cases {
        let env = UnifiedTestEnvironment::new().await.expect("test env");
        let mut authority = InMemoryAttributeAuthority::new();
        authority.upsert(
            AttributeBinding::new("alice", TENANT_ID)
                .with_attr("dept", AttrValue::Str("eng".into())),
        );
        let mut store = InMemoryPredicateObjectStore::new();
        store.register(42, security_expr.clone());
        let enforcer = Arc::new(
            AbacEnforcer::new(
                Arc::new(authority),
                Arc::new(store),
                Arc::new(InMemoryPolicyEpochs::new()),
            )
            .with_bindings(vec![PolicyBinding {
                object_id: 1,
                tenant_stable_id: TENANT_ID,
                scope: Scope::Table(TBL_ID),
                effect: Effect::Permit,
                predicate_ref: Some(42),
                field_mask: None,
            }]),
        );

        let (svc, collections) = env
            .vector_operations_service_with_abac(enforcer.clone())
            .await
            .expect("vector service with abac");

        let coll_a = format!("mut_a_{label}");
        let coll_b = format!("mut_b_{label}");
        UnifiedTestEnvironment::create_vector_collection(&collections, &coll_a, DIM as u32)
            .await
            .expect("create coll_a");
        UnifiedTestEnvironment::create_vector_collection(&collections, &coll_b, DIM as u32)
            .await
            .expect("create coll_b");

        let make_rec = |oid: String, dept: &str, cos_sim: f32| {
            let mut rec = ProximaRecord {
                oid,
                record_version: 1,
                embeddings: vec![EmbeddingCell::new_fp32(
                    "test",
                    "dense_vector",
                    DIM as u32,
                    unit_vec(cos_sim),
                )],
                ..Default::default()
            };
            rec.props.insert(
                "dept".to_string(),
                ProximaTreeNode::Value(ProximaValue::String(dept.to_string())),
            );
            rec
        };

        let visible: Vec<ProximaRecord> = (0..VISIBLE_M)
            .map(|i| make_rec(format!("eng-{i:02}"), "eng", 0.85 - (i as f32) * 0.02))
            .collect();
        let mut combined = visible.clone();
        combined.extend(
            (0..HIDDEN_N)
                .map(|i| make_rec(format!("hr-{i:02}"), "hr", 0.999 - (i as f32) * 0.0002)),
        );

        svc.insert_vectors_direct(&coll_a, Arc::new(visible))
            .await
            .expect("insert coll_a");
        svc.insert_vectors_direct(&coll_b, Arc::new(combined))
            .await
            .expect("insert coll_b");

        let ctx = enforcer
            .resolve_read_context(
                &SubjectId("alice".into()),
                TENANT_ID,
                Target {
                    namespace: NS_ID,
                    table: TBL_ID,
                    column: None,
                },
            )
            .expect("alice admitted");
        let client_ctx = ReadContext::Client(ctx);

        // 1. Pre-candidate (real production path): negative control is GREEN.
        let pre_a: Vec<String> = svc
            .unified_search_native_with_tenant_context(
                &coll_a,
                query.clone(),
                K,
                None,
                None,
                None,
                &client_ctx,
            )
            .await
            .expect("pre_a")
            .into_iter()
            .map(|r| r.id)
            .collect();
        let pre_b: Vec<String> = svc
            .unified_search_native_with_tenant_context(
                &coll_b,
                query.clone(),
                K,
                None,
                None,
                None,
                &client_ctx,
            )
            .await
            .expect("pre_b")
            .into_iter()
            .map(|r| r.id)
            .collect();
        assert_eq!(pre_a, expected_top_k, "[{label}] pre-candidate A");
        assert_eq!(pre_b, pre_a, "[{label}] pre-candidate B == A");

        // 2. Mutated post-shortlist path (shortlist over hidden rows, then
        //    `post_filter_search_results`): negative control MUST TURN RED!
        let system_ctx = ReadContext::system(SystemReadReason::Statistics, "s5_mutation_control");
        let unfiltered_shortlist_b = svc
            .unified_search_native_with_tenant_context(
                &coll_b,
                query.clone(),
                K,
                None,
                None,
                None,
                &system_ctx,
            )
            .await
            .expect("mutated unfiltered shortlist B");
        let mutated_post_filtered_b: Vec<String> =
            post_filter_search_results(unfiltered_shortlist_b, &security_expr)
                .into_iter()
                .map(|r| r.id)
                .collect();

        assert!(
            mutated_post_filtered_b.len() < K && mutated_post_filtered_b != pre_a,
            "[{label}] mutation control failed to detect post-shortlist regression: \
             expected count < {K} (0 visible surviving), got {mutated_post_filtered_b:?}"
        );
        assert!(
            mutated_post_filtered_b.is_empty(),
            "[{label}] with {HIDDEN_N} closer hidden rows, post-shortlist truncation \
             must starve all {K} slots; got {mutated_post_filtered_b:?}"
        );
    }
}
