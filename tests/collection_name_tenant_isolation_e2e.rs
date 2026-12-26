// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! TD-COLLNAME-1: a tenant never sees, alters or drops another tenant's
//! collection of the same name, on any surface.
//!
//! One in-process server; tenants `acme` and `globex` (and the default tenant)
//! address it as `X-Tenant-ID` (REST), `x-tenant-id` (gRPC, Arrow Flight) and
//! the startup `database` (pgwire). Both named tenants and the default tenant
//! create a collection called `x` and load distinguishable rows into it (the
//! default tenant's `x` is the one an internal lookup by name resolves, so a
//! surface that hands a raw name to it would show `default-r*` rows to a
//! named tenant). Then, per surface:
//!
//! * **reads** — list, get, search, scan, get-record, SELECT and count, by
//!   name and by id — answer the caller's own `x` only. Another tenant's id
//!   is indistinguishable from a collection that does not exist (same status,
//!   same body once the identifier is masked), which is the owner's decision
//!   for a cross-tenant lookup by id.
//! * **writes** — insert, delete-record, schema, suspend/resume/compact, by
//!   name and by id — touch the caller's own `x` only; another tenant's id is
//!   refused like a missing collection.
//! * **drop and re-create** — one tenant's DROP (pgwire and REST) leaves the
//!   other's `x` and its rows; the re-created `x` starts empty and never shows
//!   the other tenant's rows.
//! * **pgwire `CREATE TABLE x`** for the tenant that does not hold the name
//!   creates that tenant's own backing collection, visible in its REST list;
//!   the other tenant's `x` is unchanged.
//!
//! * **side stores keyed outside the catalog** — Arrow Flight `get_vectors`,
//!   the v1 entity store (upsert, get) and the hybrid BM25 index (index,
//!   search, and graph fusion's vector seed and document leg) — act on the
//!   caller's own `x`: no row, entity or document of
//!   another tenant's same-named collection, and one tenant's document id never
//!   shadows another's.
//!
//! The MCP surface is a single configured tenant with read-only tools; its
//! resolution is proved beside the backend (`network::mcp::backend` tests).
//!
//! Run: `cargo test --test collection_name_tenant_isolation_e2e -- --test-threads=1`
//! (CI: the burn-down integration lane.)

use std::collections::HashMap;
use std::time::Duration;

use arrow_flight::Ticket;
use arrow_flight::flight_service_client::FlightServiceClient;
use futures::TryStreamExt;
use proximadb::proto::proximadb_v2 as pv2;
use serde_json::{Value, json};
use tokio::time::sleep;

#[path = "common/pg_server.rs"]
mod pg_server;
#[path = "common/tenant_scope.rs"]
mod tenant_scope;
use pg_server::TestPgServer;
use tenant_scope::{Observed, Rest, mask, normalise as shared_normalise};

const DIM: usize = 4;
const X: &str = "x";
const ACME: &str = "acme";
const GLOBEX: &str = "globex";
/// Never created: the "does not exist" reference.
const MISSING: &str = "zz_missing";
/// An object id no collection has.
const MISSING_ID: &str = "999999999";
/// Three rows per tenant, named by tenant.
const ROWS: usize = 3;
/// The row label of the default tenant's `x` (rows `default-r{i}`).
const DEFAULT_HOLDER: &str = "default";
/// Every holder of `x`, by row label.
const HOLDERS: [&str; 3] = [ACME, GLOBEX, DEFAULT_HOLDER];

/// The shared reduction, for a status that is not yet a string.
fn normalise(status: impl std::fmt::Display, body: &str, identifier: &str) -> Observed {
    shared_normalise(status.to_string(), body, identifier)
}

fn vector(i: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; DIM];
    v[i % DIM] = 1.0;
    v
}

/// What the matrix needs beyond the shared `Rest`: a fixture insert, a
/// search, a get and a listing, each as one named tenant.
impl Rest {
    /// Insert `ROWS` rows named `{tenant}-r{i}` into `target` as `tenant`.
    async fn insert_rows(&self, tenant: &str, target: &str) -> (reqwest::StatusCode, String) {
        let records: Vec<Value> = (0..ROWS)
            .map(|i| {
                json!({ "id": format!("{tenant}-r{i}"), "vector": vector(i), "props": { "topic": tenant } })
            })
            .collect();
        self.call(
            Some(tenant),
            reqwest::Method::POST,
            &format!("/api/v2/collections/{target}/records/batch"),
            Some(json!({ "records": records })),
        )
        .await
    }

    async fn search(&self, tenant: &str, target: &str) -> (reqwest::StatusCode, String) {
        self.call(
            Some(tenant),
            reqwest::Method::POST,
            &format!("/api/v2/collections/{target}/search"),
            Some(json!({ "vector": vector(0), "top_k": 50 })),
        )
        .await
    }

    async fn get(&self, tenant: &str, target: &str) -> (reqwest::StatusCode, String) {
        self.call(
            Some(tenant),
            reqwest::Method::GET,
            &format!("/api/v2/collections/{target}"),
            None,
        )
        .await
    }

    /// The names (and ids) a tenant's collection listing shows.
    async fn listed(&self, tenant: &str) -> Vec<(String, String)> {
        let (status, body) = self
            .call(
                Some(tenant),
                reqwest::Method::GET,
                "/api/v2/collections",
                None,
            )
            .await;
        assert!(status.is_success(), "list as {tenant}: {status} {body}");
        let json: Value = serde_json::from_str(&body).expect("list json");
        let items = json
            .get("collections")
            .and_then(Value::as_array)
            .or_else(|| json.as_array())
            .unwrap_or_else(|| panic!("collections array: {body}"));
        items
            .iter()
            .map(|item| {
                let name = item
                    .pointer("/config/name")
                    .or_else(|| item.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                let id = item
                    .get("id")
                    .or_else(|| item.get("collection_id"))
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                (name, id)
            })
            .collect()
    }
}

/// Both named tenants hold `x`, each with `ROWS` rows of its own.
struct Fixture {
    rest: Rest,
    ids: HashMap<&'static str, String>,
}

impl Fixture {
    async fn load(server: &TestPgServer) -> Self {
        let rest = Rest::new(server.rest_port);
        let mut ids = HashMap::new();
        for tenant in [ACME, GLOBEX] {
            ids.insert(tenant, rest.create(Some(tenant), X, DIM).await);
        }
        for tenant in [ACME, GLOBEX] {
            let (status, body) = rest.insert_rows(tenant, X).await;
            assert!(
                status.is_success(),
                "{tenant} inserts into its own {X}: {status} {body}"
            );
        }
        // The default tenant holds `x` too, with rows of its own: the internal
        // lookup resolves a bare name to this collection.
        ids.insert(DEFAULT_HOLDER, rest.create(None, X, DIM).await);
        let records: Vec<Value> = (0..ROWS)
            .map(|i| json!({ "id": format!("{DEFAULT_HOLDER}-r{i}"), "vector": vector(i) }))
            .collect();
        let (status, body) = rest
            .call(
                None,
                reqwest::Method::POST,
                &format!("/api/v2/collections/{X}/records/batch"),
                Some(json!({ "records": records })),
            )
            .await;
        assert!(
            status.is_success(),
            "the default tenant inserts into its own {X}: {status} {body}"
        );
        assert_ne!(ids[ACME], ids[GLOBEX], "each tenant has its own {X}");
        assert_ne!(
            ids[ACME], ids[DEFAULT_HOLDER],
            "acme's {X} is not the default tenant's"
        );
        // Unflushed rows are visible to search after a moment.
        sleep(Duration::from_millis(400)).await;
        Self { rest, ids }
    }

    fn id(&self, tenant: &str) -> String {
        self.ids[tenant].clone()
    }
}

/// Rows of every OTHER holder of `x` (the other named tenant and the default
/// tenant) that appear in `body`.
fn foreign_rows(body: &str, tenant: &str) -> Vec<String> {
    HOLDERS
        .iter()
        .filter(|holder| **holder != tenant)
        .flat_map(|holder| ids_in(body, holder))
        .collect()
}

/// Whether a record id is a row of another holder of `x`.
fn is_foreign(id: &str, tenant: &str) -> bool {
    HOLDERS
        .iter()
        .any(|holder| *holder != tenant && id.starts_with(&format!("{holder}-r")))
}

fn ids_in(body: &str, tenant: &str) -> Vec<String> {
    (0..ROWS)
        .filter(|i| body.contains(&format!("{tenant}-r{i}")))
        .map(|i| format!("{tenant}-r{i}"))
        .collect()
}

/// The `collection_id` field of a REST collection GET body.
fn rest_collection_id(body: &str) -> Option<String> {
    serde_json::from_str::<Value>(body)
        .ok()?
        .get("collection_id")
        .and_then(Value::as_str)
        .map(str::to_string)
}

/// The `collection.id` of a Flight `get_collection` action's body (one JSON
/// document per line).
fn flight_collection_id(body: &str) -> Option<String> {
    body.lines().find_map(|line| {
        serde_json::from_str::<Value>(line).ok().and_then(|value| {
            value
                .pointer("/collection/id")
                .and_then(Value::as_str)
                .map(str::to_string)
        })
    })
}

/// The collection ids of a Flight `list_collections` action's body.
fn flight_listed_ids(body: &str) -> Vec<String> {
    body.lines()
        .flat_map(|line| {
            serde_json::from_str::<Value>(line)
                .ok()
                .and_then(|value| value.get("collections").and_then(Value::as_array).cloned())
                .unwrap_or_default()
        })
        .filter_map(|entry| entry.get("id").and_then(Value::as_str).map(str::to_string))
        .collect()
}

/// Assert `condition`, recording a named failure instead of aborting, so one
/// run reports every surface that leaks.
macro_rules! expect {
    ($failures:expr, $cond:expr, $($arg:tt)*) => {
        if !$cond {
            $failures.push(format!($($arg)*));
        }
    };
}

fn grpc_tenant<T>(message: T, tenant: &str) -> tonic::Request<T> {
    let mut request = tonic::Request::new(message);
    request
        .metadata_mut()
        .insert("x-tenant-id", tenant.parse().expect("tenant metadata"));
    request
}

fn grpc_observe<T>(
    outcome: Result<T, tonic::Status>,
    show: impl FnOnce(&T) -> String,
    identifier: &str,
) -> Observed {
    match outcome {
        Ok(value) => Observed {
            status: "OK".to_string(),
            body: mask(&show(&value), identifier),
        },
        Err(status) => Observed {
            status: format!("{:?}", status.code()),
            body: mask(status.message(), identifier),
        },
    }
}

type RecordClient =
    pv2::proxima_record_service_client::ProximaRecordServiceClient<tonic::transport::Channel>;

async fn grpc_get(
    records: &mut RecordClient,
    tenant: &str,
    target: &str,
) -> Result<String, tonic::Status> {
    records
        .get_collection(grpc_tenant(
            pv2::V2GetCollectionRequest {
                collection_id: target.to_string(),
            },
            tenant,
        ))
        .await
        .map(|response| response.into_inner().id)
}

async fn grpc_insert(
    records: &mut RecordClient,
    tenant: &str,
    target: &str,
    id: &str,
) -> Result<String, tonic::Status> {
    records
        .insert_records(grpc_tenant(
            pv2::ProximaRecordBatch {
                collection_id: target.to_string(),
                records: vec![pv2::ProximaRecord {
                    id: id.to_string(),
                    vector: vector(2),
                    ..Default::default()
                }],
                ..Default::default()
            },
            tenant,
        ))
        .await
        .map(|response| {
            let response = response.into_inner();
            format!(
                "success={} ids={:?}",
                response.success, response.inserted_ids
            )
        })
}

async fn grpc_search(
    records: &mut RecordClient,
    tenant: &str,
    target: &str,
) -> Result<String, tonic::Status> {
    records
        .search(grpc_tenant(
            pv2::TypedSearchRequest {
                collection_id: target.to_string(),
                query_vector: vector(0),
                top_k: 50,
                ..Default::default()
            },
            tenant,
        ))
        .await
        .map(|response| format!("{} hits", response.into_inner().results.len()))
}

async fn flight_search_ids(
    flight: &mut FlightServiceClient<tonic::transport::Channel>,
    tenant: &str,
    target: &str,
) -> Result<Vec<String>, tonic::Status> {
    use arrow_array::Array;
    use arrow_array::StringArray;
    use arrow_flight::decode::FlightRecordBatchStream;
    use arrow_flight::error::FlightError;
    let ticket = Ticket {
        ticket: serde_json::to_vec(&json!({
            "type": "vector_search", "collection_id": target,
            "query_vector": vector(0), "top_k": 50, "include_vector": false,
        }))
        .expect("ticket json")
        .into(),
    };
    let stream = flight
        .do_get(grpc_tenant(ticket, tenant))
        .await?
        .into_inner();
    let stream = FlightRecordBatchStream::new_from_flight_data(
        stream.map_err(|status| FlightError::Tonic(Box::new(status))),
    );
    let batches: Vec<arrow_array::RecordBatch> =
        stream.try_collect().await.map_err(tonic::Status::from)?;
    let mut ids = Vec::new();
    for batch in batches {
        if let Some(column) = batch.column_by_name("id")
            && let Some(values) = column.as_any().downcast_ref::<StringArray>()
        {
            ids.extend((0..values.len()).filter_map(|i| {
                if values.is_null(i) {
                    None
                } else {
                    Some(values.value(i).to_string())
                }
            }));
        }
    }
    Ok(ids)
}

async fn flight_action(
    flight: &mut FlightServiceClient<tonic::transport::Channel>,
    tenant: &str,
    action: &str,
    body: Value,
) -> Result<String, tonic::Status> {
    use arrow_flight::error::FlightError;
    let request = grpc_tenant(
        arrow_flight::Action {
            r#type: action.to_string(),
            body: serde_json::to_vec(&body).expect("action body").into(),
        },
        tenant,
    );
    let stream = flight.do_action(request).await?.into_inner();
    let results: Vec<arrow_flight::Result> = stream
        .try_collect()
        .await
        .map_err(|status| tonic::Status::from(FlightError::Tonic(Box::new(status))))?;
    Ok(results
        .iter()
        .map(|result| String::from_utf8_lossy(&result.body).to_string())
        .collect::<Vec<_>>()
        .join("\n"))
}

async fn pg_connect(server: &TestPgServer, tenant: &str) -> tokio_postgres::Client {
    let conn = format!(
        "host=127.0.0.1 port={} user=postgres dbname={tenant} sslmode=disable",
        server.pg_port
    );
    // The accept loop can lag the health probe.
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    loop {
        match tokio_postgres::connect(&conn, tokio_postgres::NoTls).await {
            Ok((client, connection)) => {
                tokio::spawn(connection);
                return client;
            }
            Err(error) if error.as_db_error().is_none() && std::time::Instant::now() < deadline => {
                sleep(Duration::from_millis(200)).await;
            }
            Err(error) => panic!("pgwire connect as {tenant}: {error}"),
        }
    }
}

fn pg_error(error: &tokio_postgres::Error) -> String {
    error
        .as_db_error()
        .map(|db| format!("{} {}", db.code().code(), db.message()))
        .unwrap_or_else(|| error.to_string())
}

/// A simple-query statement: `Ok(rows of text cells)` or the server error.
async fn pg_rows(client: &tokio_postgres::Client, sql: &str) -> Result<Vec<Vec<String>>, String> {
    match client.simple_query(sql).await {
        Ok(messages) => Ok(messages
            .iter()
            .filter_map(|message| match message {
                tokio_postgres::SimpleQueryMessage::Row(row) => Some(
                    (0..row.len())
                        .map(|i| row.get(i).unwrap_or("NULL").to_string())
                        .collect(),
                ),
                _ => None,
            })
            .collect()),
        Err(error) => Err(pg_error(&error)),
    }
}

/// Reads on every surface answer the caller's own `x` only; another tenant's
/// id reads exactly like a collection that does not exist.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn same_named_collections_are_isolated_on_every_read_surface() {
    let server = TestPgServer::start().await.expect("server start");
    let fixture = Fixture::load(&server).await;
    let rest = &fixture.rest;
    let mut failures: Vec<String> = Vec::new();

    for (tenant, other) in [(ACME, GLOBEX), (GLOBEX, ACME)] {
        let own_id = fixture.id(tenant);
        let other_id = fixture.id(other);

        // --- listing: exactly one `x`, the caller's.
        let listed = rest.listed(tenant).await;
        let xs: Vec<&(String, String)> = listed.iter().filter(|(name, _)| name == X).collect();
        expect!(
            failures,
            xs.len() == 1 && xs[0].1 == own_id,
            "REST list as {tenant}: expected exactly its own {X} ({own_id}), got {listed:?}"
        );
        for (name, id) in &listed {
            expect!(
                failures,
                !(id == &other_id),
                "REST list as {tenant} shows the other tenant's collection {name} ({id})"
            );
        }

        // --- reads by name and by own id: the caller's rows.
        for how in ["name", "own id"] {
            let target = if how == "name" { X } else { own_id.as_str() };
            let (status, body) = rest.get(tenant, target).await;
            expect!(
                failures,
                status.is_success()
                    && rest_collection_id(&body).as_deref() == Some(own_id.as_str()),
                "REST get by {how} as {tenant}: {status} {}",
                mask(&body, "")
            );
            let (status, body) = rest.search(tenant, target).await;
            let seen = ids_in(&body, tenant);
            let leaked = foreign_rows(&body, tenant);
            expect!(
                failures,
                status.is_success() && seen.len() == ROWS && leaked.is_empty(),
                "REST search by {how} as {tenant}: {status} own rows {seen:?}, other rows {leaked:?}"
            );
            let (status, body) = rest
                .call(
                    Some(tenant),
                    reqwest::Method::POST,
                    &format!("/api/v2/collections/{target}/records/scan"),
                    Some(json!({ "limit": 50 })),
                )
                .await;
            expect!(
                failures,
                status.is_success()
                    && ids_in(&body, tenant).len() == ROWS
                    && foreign_rows(&body, tenant).is_empty(),
                "REST scan by {how} as {tenant}: {status} own {:?}, other {:?}",
                ids_in(&body, tenant),
                foreign_rows(&body, tenant)
            );
            let (status, body) = rest
                .call(
                    Some(tenant),
                    reqwest::Method::GET,
                    &format!("/api/v2/collections/{target}/records/{tenant}-r0"),
                    None,
                )
                .await;
            expect!(
                failures,
                status.is_success() && body.contains(&format!("{tenant}-r0")),
                "REST get own record by {how} as {tenant}: {status} {}",
                mask(&body, "")
            );
            let (foreign, missing) = (
                rest.call(
                    Some(tenant),
                    reqwest::Method::GET,
                    &format!("/api/v2/collections/{target}/records/{other}-r0"),
                    None,
                )
                .await,
                rest.call(
                    Some(tenant),
                    reqwest::Method::GET,
                    &format!("/api/v2/collections/{target}/records/{MISSING}-r0"),
                    None,
                )
                .await,
            );
            expect!(
                failures,
                !foreign.0.is_success()
                    && foreign.1.replace(&format!("{other}-r0"), "<R>")
                        == missing.1.replace(&format!("{MISSING}-r0"), "<R>"),
                "REST get the other tenant's record by {how} as {tenant}: foreign {} {} vs missing {} {}",
                foreign.0,
                mask(&foreign.1, ""),
                missing.0,
                mask(&missing.1, "")
            );
            let (status, body) = rest
                .call(
                    Some(tenant),
                    reqwest::Method::GET,
                    &format!("/api/v2/collections/{target}/schema"),
                    None,
                )
                .await;
            expect!(
                failures,
                status.is_success(),
                "REST get schema by {how} as {tenant}: {status} {}",
                mask(&body, "")
            );
        }

        // --- another tenant's id: indistinguishable from a missing collection.
        for (label, query) in [
            ("get", None),
            ("search", Some(json!({ "vector": vector(0), "top_k": 5 }))),
            ("scan", Some(json!({ "limit": 5 }))),
            ("schema", None),
        ] {
            let path = match label {
                "search" => format!("/collections/{{c}}/search"),
                "scan" => format!("/collections/{{c}}/records/scan"),
                "schema" => format!("/collections/{{c}}/schema"),
                _ => format!("/collections/{{c}}"),
            };
            let method = match label {
                "search" | "scan" => reqwest::Method::POST,
                _ => reqwest::Method::GET,
            };
            let (foreign, missing) = (
                rest.call(
                    Some(tenant),
                    method.clone(),
                    &path.replace("{c}", &other_id),
                    query.clone(),
                )
                .await,
                rest.call(
                    Some(tenant),
                    method,
                    &path.replace("{c}", MISSING_ID),
                    query,
                )
                .await,
            );
            let (foreign_seen, missing_seen) = (
                normalise(foreign.0, &foreign.1, &other_id),
                normalise(missing.0, &missing.1, MISSING_ID),
            );
            expect!(
                failures,
                !foreign.0.is_success() && foreign_seen == missing_seen,
                "REST {label} by the other tenant's id as {tenant}: foreign {foreign_seen:?} vs missing {missing_seen:?}"
            );
        }

        // --- the change feed: by name and by the caller's own id; the other
        // tenant's id is exactly a missing collection.
        for how in ["name", "own id"] {
            let target = if how == "name" { X } else { own_id.as_str() };
            let (status, body) = rest
                .call(
                    Some(tenant),
                    reqwest::Method::GET,
                    &format!("/api/v2/collections/{target}/changes"),
                    None,
                )
                .await;
            // A REST collection has no feed; the answer says so (TD-SQLCOLL-1).
            expect!(
                failures,
                body.contains("unsupported_capability"),
                "REST changes by {how} as {tenant}: {status} {}",
                mask(&body, "")
            );
        }
        let (foreign, missing) = (
            rest.call(
                Some(tenant),
                reqwest::Method::GET,
                &format!("/api/v2/collections/{other_id}/changes"),
                None,
            )
            .await,
            rest.call(
                Some(tenant),
                reqwest::Method::GET,
                &format!("/api/v2/collections/{MISSING_ID}/changes"),
                None,
            )
            .await,
        );
        expect!(
            failures,
            !foreign.0.is_success()
                && normalise(foreign.0, &foreign.1, &other_id)
                    == normalise(missing.0, &missing.1, MISSING_ID),
            "REST changes by the other tenant's id as {tenant}: foreign {} {} vs missing {} {}",
            foreign.0,
            mask(&foreign.1, ""),
            missing.0,
            mask(&missing.1, "")
        );

        // --- diagnostics.
        for path in [
            format!("/api/v2/_diagnostics/collections/{X}/route-health"),
            format!("/api/v2/_diagnostics/collections/{X}/statistics"),
        ] {
            let (status, body) = rest
                .call(Some(tenant), reqwest::Method::GET, &path, None)
                .await;
            expect!(
                failures,
                status.is_success(),
                "REST {path} as {tenant}: {status} {}",
                mask(&body, "")
            );
        }

        // --- gRPC v2.
        let endpoint = format!("http://127.0.0.1:{}", server.grpc_port);
        let mut records =
            pv2::proxima_record_service_client::ProximaRecordServiceClient::connect(endpoint)
                .await
                .expect("gRPC connect");
        let listed = records
            .list_collections(grpc_tenant(
                pv2::V2ListCollectionsRequest::default(),
                tenant,
            ))
            .await;
        match &listed {
            Ok(response) => {
                let xs: Vec<&pv2::V2Collection> = response
                    .get_ref()
                    .collections
                    .iter()
                    .filter(|c| c.config.as_ref().is_some_and(|config| config.name == X))
                    .collect();
                expect!(
                    failures,
                    xs.len() == 1 && xs[0].id == own_id,
                    "gRPC list as {tenant}: expected exactly its own {X} ({own_id}), got {:?}",
                    response
                        .get_ref()
                        .collections
                        .iter()
                        .map(|c| (c.id.clone(), c.config.clone().map(|k| k.name)))
                        .collect::<Vec<_>>()
                );
            }
            Err(status) => failures.push(format!("gRPC list as {tenant}: {status:?}")),
        }
        for how in ["name", "own id"] {
            let target = if how == "name" { X } else { own_id.as_str() };
            match grpc_get(&mut records, tenant, target).await {
                Ok(id) => expect!(
                    failures,
                    id == own_id,
                    "gRPC get by {how} as {tenant}: got {id}"
                ),
                Err(status) => failures.push(format!("gRPC get by {how} as {tenant}: {status:?}")),
            }
            match records
                .search(grpc_tenant(
                    pv2::TypedSearchRequest {
                        collection_id: target.to_string(),
                        query_vector: vector(0),
                        top_k: 50,
                        ..Default::default()
                    },
                    tenant,
                ))
                .await
            {
                Ok(response) => {
                    let seen: Vec<&str> = response
                        .get_ref()
                        .results
                        .iter()
                        .map(|hit| hit.id.as_str())
                        .collect();
                    expect!(
                        failures,
                        seen.iter().filter(|id| id.starts_with(tenant)).count() == ROWS
                            && !seen.iter().any(|id| is_foreign(id, tenant)),
                        "gRPC search by {how} as {tenant}: {seen:?}"
                    );
                }
                Err(status) => {
                    failures.push(format!("gRPC search by {how} as {tenant}: {status:?}"))
                }
            }
        }
        // Another tenant's collection by id: exactly a missing one. (By name a
        // tenant only ever reaches its own collection — asserted above.)
        for (how, foreign, missing) in [("id", other_id.as_str(), MISSING_ID)] {
            let (foreign_seen, missing_seen) = (
                grpc_observe(
                    grpc_get(&mut records, tenant, foreign).await,
                    |id| id.clone(),
                    foreign,
                ),
                grpc_observe(
                    grpc_get(&mut records, tenant, missing).await,
                    |id| id.clone(),
                    missing,
                ),
            );
            expect!(
                failures,
                foreign_seen.status != "OK" && foreign_seen == missing_seen,
                "gRPC get of the other tenant's {X} by {how} as {tenant}: foreign {foreign_seen:?} vs missing {missing_seen:?}"
            );
            let (foreign_seen, missing_seen) = (
                grpc_observe(
                    grpc_search(&mut records, tenant, foreign).await,
                    |body| body.clone(),
                    foreign,
                ),
                grpc_observe(
                    grpc_search(&mut records, tenant, missing).await,
                    |body| body.clone(),
                    missing,
                ),
            );
            expect!(
                failures,
                foreign_seen.status != "OK" && foreign_seen == missing_seen,
                "gRPC search of the other tenant's {X} by {how} as {tenant}: foreign {foreign_seen:?} vs missing {missing_seen:?}"
            );
        }

        // --- Arrow Flight.
        let mut flight = tenant_scope::flight_client(server.flight_port).await;
        for how in ["name", "own id"] {
            let target = if how == "name" { X } else { own_id.as_str() };
            match flight_search_ids(&mut flight, tenant, target).await {
                Ok(ids) => expect!(
                    failures,
                    ids.iter().filter(|id| id.starts_with(tenant)).count() == ROWS
                        && !ids.iter().any(|id| is_foreign(id, tenant)),
                    "Flight DoGet by {how} as {tenant}: {ids:?}"
                ),
                Err(status) => {
                    failures.push(format!("Flight DoGet by {how} as {tenant}: {status:?}"))
                }
            }
            match flight_action(
                &mut flight,
                tenant,
                "get_collection",
                json!({ "collection_id": target }),
            )
            .await
            {
                Ok(body) => expect!(
                    failures,
                    flight_collection_id(&body).as_deref() == Some(own_id.as_str()),
                    "Flight get_collection by {how} as {tenant}: {}",
                    mask(&body, "")
                ),
                Err(status) => failures.push(format!(
                    "Flight get_collection by {how} as {tenant}: {status:?}"
                )),
            }
        }
        // Flight `get_vectors` by name and by own id: the caller's record only,
        // never the same id-shaped record of another holder of `x`.
        for how in ["name", "own id"] {
            let target = if how == "name" { X } else { own_id.as_str() };
            let wanted: Vec<String> = HOLDERS
                .iter()
                .map(|holder| format!("{holder}-r0"))
                .collect();
            match flight_action(
                &mut flight,
                tenant,
                "get_vectors",
                json!({ "collection_id": target, "vector_ids": wanted }),
            )
            .await
            {
                Ok(body) => expect!(
                    failures,
                    ids_in(&body, tenant) == vec![format!("{tenant}-r0")]
                        && foreign_rows(&body, tenant).is_empty(),
                    "Flight get_vectors by {how} as {tenant}: own {:?}, other {:?}",
                    ids_in(&body, tenant),
                    foreign_rows(&body, tenant)
                ),
                Err(status) => failures.push(format!(
                    "Flight get_vectors by {how} as {tenant}: {status:?}"
                )),
            }
        }
        // Another tenant's collection by id: exactly a missing one.
        for (how, foreign, missing) in [("id", other_id.clone(), MISSING_ID.to_string())] {
            let foreign_seen = grpc_observe(
                flight_search_ids(&mut flight, tenant, &foreign).await,
                |ids| format!("{ids:?}"),
                &foreign,
            );
            let missing_seen = grpc_observe(
                flight_search_ids(&mut flight, tenant, &missing).await,
                |ids| format!("{ids:?}"),
                &missing,
            );
            expect!(
                failures,
                foreign_seen.status != "OK" && foreign_seen == missing_seen,
                "Flight DoGet by the other tenant's {how} as {tenant}: foreign {foreign_seen:?} vs missing {missing_seen:?}"
            );
            let foreign_seen = grpc_observe(
                flight_action(
                    &mut flight,
                    tenant,
                    "get_collection",
                    json!({ "collection_id": foreign }),
                )
                .await,
                |body| body.clone(),
                &foreign,
            );
            let missing_seen = grpc_observe(
                flight_action(
                    &mut flight,
                    tenant,
                    "get_collection",
                    json!({ "collection_id": missing }),
                )
                .await,
                |body| body.clone(),
                &missing,
            );
            expect!(
                failures,
                foreign_seen.status != "OK" && foreign_seen == missing_seen,
                "Flight get_collection by the other tenant's {how} as {tenant}: foreign {foreign_seen:?} vs missing {missing_seen:?}"
            );
        }
        match flight_action(&mut flight, tenant, "list_collections", json!({})).await {
            Ok(body) => expect!(
                failures,
                flight_listed_ids(&body) == vec![own_id.clone()],
                "Flight list_collections as {tenant}: {}",
                mask(&body, "")
            ),
            Err(status) => {
                failures.push(format!("Flight list_collections as {tenant}: {status:?}"))
            }
        }

        // --- pgwire: simple and extended protocol. A REST-created vector
        // collection has no relational rows to count, so what is asserted is
        // that the caller's own `x` is a table it can query on both protocols
        // and that another tenant's id is exactly a missing table's error.
        let client = pg_connect(&server, tenant).await;
        match pg_rows(&client, &format!("SELECT count(*) FROM {X}")).await {
            Ok(_) => {}
            Err(error) => failures.push(format!("pgwire count of {X} as {tenant}: {error}")),
        }
        // Extended protocol: prepare, bind, execute.
        match client.prepare(&format!("SELECT count(*) FROM {X}")).await {
            Ok(statement) => match client.query(&statement, &[]).await {
                Ok(_) => {}
                Err(error) => failures.push(format!(
                    "pgwire extended execute as {tenant}: {}",
                    pg_error(&error)
                )),
            },
            Err(error) => failures.push(format!(
                "pgwire extended prepare as {tenant}: {}",
                pg_error(&error)
            )),
        }
        let (foreign, missing) = (
            pg_rows(&client, &format!("SELECT count(*) FROM {other_id}")).await,
            pg_rows(&client, &format!("SELECT count(*) FROM {MISSING_ID}")).await,
        );
        // A numeric id is not a SQL identifier: the parser refuses it with the
        // same SQLSTATE for another tenant's id and a missing one. The message
        // quotes the number, which is all a client can tell apart.
        let sqlstate = |outcome: &Result<Vec<Vec<String>>, String>| {
            outcome
                .as_ref()
                .err()
                .and_then(|error| error.split(' ').next())
                .map(str::to_string)
        };
        expect!(
            failures,
            sqlstate(&foreign).is_some() && sqlstate(&foreign) == sqlstate(&missing),
            "pgwire count by the other tenant's id as {tenant}: foreign {foreign:?} vs missing {missing:?}"
        );
        // The extended protocol defers the table check to execution: prepared
        // and then executed, another tenant's id fails exactly like a missing one.
        async fn pg_extended(client: &tokio_postgres::Client, sql: &str) -> String {
            match client.prepare(sql).await {
                Ok(statement) => match client.query(&statement, &[]).await {
                    Ok(_) => "OK".to_string(),
                    Err(error) => pg_error(&error),
                },
                Err(error) => pg_error(&error),
            }
        }
        let (foreign, missing) = (
            pg_extended(&client, &format!("SELECT count(*) FROM {other_id}")).await,
            pg_extended(&client, &format!("SELECT count(*) FROM {MISSING_ID}")).await,
        );
        let sqlstate = |outcome: &str| outcome.split(' ').next().unwrap_or("").to_string();
        expect!(
            failures,
            foreign != "OK" && sqlstate(&foreign) == sqlstate(&missing),
            "pgwire extended execute by the other tenant's id as {tenant}: foreign {foreign:?} vs missing {missing:?}"
        );

        drop(client);
    }

    assert!(
        failures.is_empty(),
        "a tenant saw another tenant's same-named collection:\n  {}",
        failures.join("\n  ")
    );
}

/// The v1 entity store and the hybrid BM25 index keep state outside the
/// catalog, keyed by the collection they were given. Each acts on the
/// caller's own `x`: an entity one tenant upserts by name lands in its own
/// `x` (not the default tenant's) and is not readable by another tenant by
/// the same name; a BM25 document one tenant indexes is never a hit for
/// another tenant, and one tenant's document id never shadows another's.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn entities_and_bm25_documents_stay_within_the_tenant() {
    let server = TestPgServer::start().await.expect("server start");
    let fixture = Fixture::load(&server).await;
    let rest = &fixture.rest;
    let mut failures: Vec<String> = Vec::new();
    // One-hot on the last axis: no fixture row is this vector.
    let probe = vector(DIM - 1);

    // --- v1 entity store: acme upserts `e1` into its `x` by name.
    let entity = json!({
        "entity": {
            "id": "e1",
            "embeddings": [{
                "model_id": "m1", "model_version": "v1", "vector": probe, "dimension": DIM,
                "created_at_ms": 0, "model_params": {}, "modality": 0
            }],
            "typed_metadata": null, "flexible_metadata": {}, "provenance": null,
            "relations": [], "temporal": null, "collection_id": X
        },
        "create_collection_if_missing": false
    });
    let (status, body) = rest
        .call(
            Some(ACME),
            reqwest::Method::POST,
            &format!("/api/v1/collections/{X}/entities"),
            Some(entity),
        )
        .await;
    expect!(
        failures,
        status.is_success(),
        "entity upsert by name as {ACME}: {status} {}",
        mask(&body, "")
    );
    sleep(Duration::from_millis(400)).await;
    // The entity's embedding is a record of acme's `x` — not the default
    // tenant's and not globex's.
    for (tenant, expect_hit) in [(Some(ACME), true), (None, false), (Some(GLOBEX), false)] {
        let (status, body) = rest
            .call(
                tenant,
                reqwest::Method::POST,
                &format!("/api/v2/collections/{X}/search"),
                Some(json!({ "vector": probe, "top_k": 50 })),
            )
            .await;
        // By result id (`<collection>/<entity>/<model>/<n>`): the response also
        // carries a random request id.
        let hit = serde_json::from_str::<Value>(&body)
            .ok()
            .and_then(|answer| answer["results"].as_array().cloned())
            .is_some_and(|results| {
                results.iter().any(|row| {
                    row["id"]
                        .as_str()
                        .is_some_and(|id| id.split('/').any(|part| part == "e1"))
                })
            });
        expect!(
            failures,
            status.is_success() && hit == expect_hit,
            "search of {X} as {tenant:?} after acme's entity upsert: {status}, entity embedding present {hit} (expected {expect_hit})"
        );
    }
    for (tenant, expect_found) in [(ACME, true), (GLOBEX, false)] {
        let (status, body) = rest
            .call(
                Some(tenant),
                reqwest::Method::GET,
                &format!("/api/v1/collections/{X}/entities/e1"),
                None,
            )
            .await;
        expect!(
            failures,
            status.is_success() == expect_found,
            "entity get e1 from {X} by name as {tenant}: {status} {} (expected found {expect_found})",
            mask(&body, "")
        );
    }

    // --- hybrid BM25 index: each tenant indexes its own `x` by name. The
    // same document id in two tenants is two documents (globex indexes
    // `shared-doc` first; acme's `shared-doc` is still indexed).
    for (tenant, docs) in [
        (
            GLOBEX,
            json!([{ "id": "shared-doc", "text": "alpha bravo" }]),
        ),
        (
            ACME,
            json!([
                { "id": "acme-secret-doc", "text": "zebra quasar" },
                { "id": "shared-doc", "text": "omega sigma" }
            ]),
        ),
    ] {
        let (status, body) = rest
            .call(
                Some(tenant),
                reqwest::Method::POST,
                "/api/v2/hybrid/index",
                Some(json!({ "collection": X, "documents": docs })),
            )
            .await;
        expect!(
            failures,
            status.is_success(),
            "hybrid index into {X} by name as {tenant}: {status} {}",
            mask(&body, "")
        );
    }
    for (tenant, text, doc, expect_hit) in [
        (Some(ACME), "zebra quasar", "acme-secret-doc", true),
        (Some(GLOBEX), "zebra quasar", "acme-secret-doc", false),
        (None, "zebra quasar", "acme-secret-doc", false),
        (Some(ACME), "omega sigma", "shared-doc", true),
        (Some(GLOBEX), "alpha bravo", "shared-doc", true),
        (Some(GLOBEX), "omega sigma", "shared-doc", false),
    ] {
        let (status, body) = rest
            .call(
                tenant,
                reqwest::Method::POST,
                "/api/v2/hybrid/search",
                Some(json!({ "collection": X, "text_query": text, "top_k": 10 })),
            )
            .await;
        let hit = body.contains(doc);
        expect!(
            failures,
            hit == expect_hit,
            "hybrid search of {X} by name as {tenant:?} for {text:?}: {status}, {doc} present {hit} (expected {expect_hit}) {}",
            mask(&body, "")
        );
    }

    // --- graph fusion over `x` by name: the vector seed and the document
    // leg (BM25 over the same collection's index) are the caller's own; the
    // graph id names no graph, so the graph leg contributes nothing.
    for (tenant, expect_doc) in [(ACME, true), (GLOBEX, false)] {
        let (status, body) = rest
            .call(
                Some(tenant),
                reqwest::Method::POST,
                "/api/v2/graphs/no-such-graph/fusion-search",
                Some(json!({
                    "vector_collection": X,
                    "query_vector": vector(0),
                    "limit": 10,
                    "text_query": "zebra quasar"
                })),
            )
            .await;
        let doc = body.contains("acme-secret-doc");
        let foreign = foreign_rows(&body, tenant);
        expect!(
            failures,
            status.is_success() && doc == expect_doc && foreign.is_empty(),
            "graph fusion over {X} by name as {tenant}: {status}, acme-secret-doc present {doc} (expected {expect_doc}), foreign rows {foreign:?} {}",
            mask(&body, "")
        );
    }

    assert!(
        failures.is_empty(),
        "a tenant's entity or BM25 document crossed into another tenant's same-named collection:\n  {}",
        failures.join("\n  ")
    );
}

/// Writes by name land in the caller's own `x`; writes by another tenant's id
/// are refused like a missing collection; one tenant's drop and re-create
/// leave the other's `x` and its rows untouched.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn writes_drops_and_recreates_stay_within_the_tenant() {
    let server = TestPgServer::start().await.expect("server start");
    let fixture = Fixture::load(&server).await;
    let rest = &fixture.rest;
    let mut failures: Vec<String> = Vec::new();
    let acme_id = fixture.id(ACME);
    let globex_id = fixture.id(GLOBEX);

    async fn count_rows(rest: &Rest, tenant: &str) -> (usize, usize) {
        let (_, body) = rest.search(tenant, X).await;
        (ids_in(&body, ACME).len(), ids_in(&body, GLOBEX).len())
    }

    // --- a write by name lands in the caller's own x only.
    let (status, body) = rest
        .call(
            Some(ACME),
            reqwest::Method::POST,
            &format!("/api/v2/collections/{X}/records/batch"),
            Some(json!({
                "records": [{ "id": "acme-w1", "vector": vector(1) }]
            })),
        )
        .await;
    expect!(
        failures,
        status.is_success(),
        "REST insert by name as acme: {status} {}",
        mask(&body, "")
    );
    sleep(Duration::from_millis(300)).await;
    let (acme_rows, globex_rows) = count_rows(rest, ACME).await;
    let (_, body) = rest.search(ACME, X).await;
    expect!(
        failures,
        acme_rows == ROWS && globex_rows == 0 && body.contains("acme-w1"),
        "after acme's insert: acme sees acme={acme_rows} globex={globex_rows}, its new row: {}",
        mask(&body, "")
    );
    let (acme_rows, globex_rows) = count_rows(rest, GLOBEX).await;
    expect!(
        failures,
        acme_rows == 0 && globex_rows == ROWS,
        "after acme's insert: globex sees acme={acme_rows} globex={globex_rows}"
    );

    // --- a write by the other tenant's id is refused like a missing collection.
    for (label, target, body) in [
        (
            "insert",
            format!("/collections/{{c}}/records/batch"),
            Some(json!({ "records": [{ "id": "acme-intruder", "vector": vector(0) }] })),
        ),
        ("suspend", format!("/collections/{{c}}/suspend"), None),
        ("resume", format!("/collections/{{c}}/resume"), None),
        ("compact", format!("/collections/{{c}}/compact"), None),
    ] {
        let (foreign, missing) = (
            rest.call(
                Some(ACME),
                reqwest::Method::POST,
                &target.replace("{c}", &globex_id),
                body.clone(),
            )
            .await,
            rest.call(
                Some(ACME),
                reqwest::Method::POST,
                &target.replace("{c}", MISSING_ID),
                body,
            )
            .await,
        );
        expect!(
            failures,
            !foreign.0.is_success()
                && normalise(foreign.0, &foreign.1, &globex_id)
                    == normalise(missing.0, &missing.1, MISSING_ID),
            "REST {label} by the other tenant's id as acme: foreign {} {} vs missing {} {}",
            foreign.0,
            mask(&foreign.1, ""),
            missing.0,
            mask(&missing.1, "")
        );
    }
    let (acme_rows, globex_rows) = count_rows(rest, GLOBEX).await;
    expect!(
        failures,
        globex_rows == ROWS && acme_rows == 0,
        "globex's x after acme's refused writes: globex={globex_rows} acme={acme_rows}"
    );

    // --- deleting a record by name touches the caller's x only.
    let (status, body) = rest
        .call(
            Some(ACME),
            reqwest::Method::DELETE,
            &format!("/api/v2/collections/{X}/records/globex-r0"),
            None,
        )
        .await;
    // (The delete answers 200 for an id the caller's own `x` does not hold:
    // it is idempotent. What matters is below: globex's row survives.)
    let _ = (status, body);
    let (status, body) = rest
        .call(
            Some(ACME),
            reqwest::Method::DELETE,
            &format!("/api/v2/collections/{X}/records/acme-w1"),
            None,
        )
        .await;
    expect!(
        failures,
        status.is_success(),
        "REST delete own record by name as acme: {status} {}",
        mask(&body, "")
    );
    sleep(Duration::from_millis(300)).await;
    let (acme_rows, _) = count_rows(rest, ACME).await;
    let (_, globex_rows) = count_rows(rest, GLOBEX).await;
    expect!(
        failures,
        acme_rows == ROWS && globex_rows == ROWS,
        "after the record deletes: acme={acme_rows} globex={globex_rows}"
    );
    let (_, body) = rest.search(GLOBEX, X).await;
    expect!(
        failures,
        body.contains("globex-r0"),
        "acme's delete of `globex-r0` by name must not reach globex's row: {}",
        mask(&body, "")
    );

    // --- maintenance by name with a sibling holder: the caller's own x.
    // (Suspend and resume need the AXIS index manager, absent in this
    // deployment — PR-1's round-2 tests cover them.)
    for action in ["compact"] {
        let (status, body) = rest
            .call(
                Some(GLOBEX),
                reqwest::Method::POST,
                &format!("/api/v2/collections/{X}/{action}"),
                None,
            )
            .await;
        expect!(
            failures,
            status.is_success(),
            "REST {action} by name as globex: {status} {}",
            mask(&body, "")
        );
    }
    let (status, body) = rest
        .call(
            Some(GLOBEX),
            reqwest::Method::PUT,
            &format!("/api/v2/collections/{X}/schema"),
            Some(json!({ "columns": [{ "name": "topic", "data_type": "text" }] })),
        )
        .await;
    expect!(
        failures,
        status.is_success(),
        "REST put schema by name as globex: {status} {}",
        mask(&body, "")
    );
    let (_, body) = rest.get(ACME, X).await;
    expect!(
        failures,
        rest_collection_id(&body).as_deref() == Some(acme_id.as_str()),
        "acme's x after globex's maintenance: {}",
        mask(&body, "")
    );

    // --- gRPC and Flight writes by name land in the caller's x; by the other's id are refused.
    let endpoint = format!("http://127.0.0.1:{}", server.grpc_port);
    let mut records =
        pv2::proxima_record_service_client::ProximaRecordServiceClient::connect(endpoint)
            .await
            .expect("gRPC connect");
    let inserted = records
        .insert_records(grpc_tenant(
            pv2::ProximaRecordBatch {
                collection_id: X.to_string(),
                records: vec![pv2::ProximaRecord {
                    id: "globex-g1".to_string(),
                    vector: vector(2),
                    ..Default::default()
                }],
                ..Default::default()
            },
            GLOBEX,
        ))
        .await;
    match &inserted {
        Ok(response) => expect!(
            failures,
            response.get_ref().success,
            "gRPC insert by name as globex: {:?}",
            response.get_ref()
        ),
        Err(status) => failures.push(format!("gRPC insert by name as globex: {status:?}")),
    }
    // A write by the other tenant's id is refused exactly like a missing one
    // (a failed batch, `success: false`, no ids).
    let (foreign, missing) = (
        grpc_observe(
            grpc_insert(&mut records, GLOBEX, &acme_id, "globex-intruder").await,
            |body| body.clone(),
            acme_id.as_str(),
        ),
        grpc_observe(
            grpc_insert(&mut records, GLOBEX, MISSING_ID, "globex-intruder").await,
            |body| body.clone(),
            MISSING_ID,
        ),
    );
    expect!(
        failures,
        foreign.body.starts_with("success=false") && foreign == missing,
        "gRPC insert by the other tenant's id as globex: foreign {foreign:?} vs missing {missing:?}"
    );

    // --- globex drops its x over REST: acme's x and its rows stay.
    let (status, body) = rest
        .call(
            Some(GLOBEX),
            reqwest::Method::DELETE,
            &format!("/api/v2/collections/{X}"),
            None,
        )
        .await;
    expect!(
        failures,
        status.is_success(),
        "REST DROP x by name as globex: {status} {}",
        mask(&body, "")
    );
    let (status, body) = rest.get(ACME, X).await;
    expect!(
        failures,
        status.is_success() && rest_collection_id(&body).as_deref() == Some(acme_id.as_str()),
        "acme's x after globex dropped theirs: {status} {}",
        mask(&body, "")
    );
    let (acme_rows, _) = count_rows(rest, ACME).await;
    expect!(
        failures,
        acme_rows == ROWS,
        "acme's rows after globex's drop: {acme_rows}"
    );
    let (status, body) = rest.get(GLOBEX, &globex_id).await;
    expect!(
        failures,
        !status.is_success(),
        "globex's dropped x by its old id: {status} {}",
        mask(&body, "")
    );

    // --- globex re-creates x: a new collection, empty, never acme's rows.
    let recreated = rest.create(Some(GLOBEX), X, DIM).await;
    expect!(
        failures,
        recreated != globex_id && recreated != acme_id,
        "re-created x has its own id: {recreated}"
    );
    let (acme_rows, globex_rows) = count_rows(rest, GLOBEX).await;
    expect!(
        failures,
        globex_rows == 0 && acme_rows == 0,
        "globex's re-created x is empty and shows no acme rows: globex={globex_rows} acme={acme_rows}"
    );
    let (acme_rows, _) = count_rows(rest, ACME).await;
    expect!(
        failures,
        acme_rows == ROWS,
        "acme's rows after globex re-created x: {acme_rows}"
    );

    // --- acme drops its x over pgwire: globex's re-created x stays.
    let client = pg_connect(&server, ACME).await;
    match pg_rows(&client, &format!("DROP TABLE {X}")).await {
        Ok(_) => {}
        Err(error) => failures.push(format!("pgwire DROP TABLE x as acme: {error}")),
    }
    drop(client);
    let (status, body) = rest.get(GLOBEX, X).await;
    expect!(
        failures,
        status.is_success() && rest_collection_id(&body).as_deref() == Some(recreated.as_str()),
        "globex's x after acme's pgwire drop: {status} {}",
        mask(&body, "")
    );
    let (status, body) = rest.get(ACME, X).await;
    expect!(
        failures,
        !status.is_success(),
        "acme's x after its own pgwire drop: {status} {}",
        mask(&body, "")
    );

    assert!(
        failures.is_empty(),
        "a write, drop or re-create crossed a tenant boundary:\n  {}",
        failures.join("\n  ")
    );
}

/// pgwire `CREATE TABLE x` for a tenant that does not hold the name creates
/// that tenant's own backing collection; the other tenant's `x` is unchanged.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pgwire_create_table_creates_the_callers_own_backing_collection() {
    let server = TestPgServer::start().await.expect("server start");
    let fixture = Fixture::load(&server).await;
    let rest = &fixture.rest;
    let acme_id = fixture.id(ACME);
    let globex_id = fixture.id(GLOBEX);
    let mut failures: Vec<String> = Vec::new();

    // globex drops its REST-created x, then re-creates it through pgwire.
    let (status, body) = rest
        .call(
            Some(GLOBEX),
            reqwest::Method::DELETE,
            &format!("/api/v2/collections/{X}"),
            None,
        )
        .await;
    expect!(
        failures,
        status.is_success(),
        "globex drops its x: {status} {}",
        mask(&body, "")
    );

    let client = pg_connect(&server, GLOBEX).await;
    match pg_rows(
        &client,
        &format!("CREATE TABLE {X} (id TEXT PRIMARY KEY, embedding VECTOR({DIM}), topic TEXT)"),
    )
    .await
    {
        Ok(_) => {}
        Err(error) => failures.push(format!("pgwire CREATE TABLE x as globex: {error}")),
    }
    match pg_rows(
        &client,
        &format!("INSERT INTO {X} (id, embedding, topic) VALUES ('globex-pg1', '[1,0,0,0]', 'g')"),
    )
    .await
    {
        Ok(_) => {}
        Err(error) => failures.push(format!("pgwire INSERT into x as globex: {error}")),
    }
    match pg_rows(&client, &format!("SELECT count(*) FROM {X}")).await {
        Ok(rows) => expect!(
            failures,
            rows.iter().any(|row| row.iter().any(|cell| cell == "1")),
            "pgwire count of globex's x: {rows:?}"
        ),
        Err(error) => failures.push(format!("pgwire count of x as globex: {error}")),
    }
    drop(client);

    // globex's REST list shows its backing collection under the same name, with
    // an id of its own; acme's x is the collection it created, rows intact.
    let listed = rest.listed(GLOBEX).await;
    let xs: Vec<&String> = listed
        .iter()
        .filter(|(name, _)| name == X)
        .map(|(_, id)| id)
        .collect();
    expect!(
        failures,
        xs.len() == 1 && xs[0] != &acme_id && xs[0] != &globex_id,
        "globex's REST list after pgwire CREATE TABLE x: {listed:?} (acme's is {acme_id})"
    );
    let (status, body) = rest.get(ACME, X).await;
    expect!(
        failures,
        status.is_success() && rest_collection_id(&body).as_deref() == Some(acme_id.as_str()),
        "acme's x after globex's pgwire create: {status} {}",
        mask(&body, "")
    );
    let (_, body) = rest.search(ACME, X).await;
    expect!(
        failures,
        ids_in(&body, ACME).len() == ROWS
            && ids_in(&body, GLOBEX).is_empty()
            && !body.contains("globex-pg1"),
        "acme's search of x after globex's pgwire create: {}",
        mask(&body, "")
    );
    let (_, body) = rest.search(GLOBEX, X).await;
    expect!(
        failures,
        ids_in(&body, ACME).is_empty(),
        "globex's search of its pgwire-created x shows no acme rows: {}",
        mask(&body, "")
    );

    // globex drops the table over pgwire: acme's x stays.
    let client = pg_connect(&server, GLOBEX).await;
    match pg_rows(&client, &format!("DROP TABLE {X}")).await {
        Ok(_) => {}
        Err(error) => failures.push(format!("pgwire DROP TABLE x as globex: {error}")),
    }
    drop(client);
    let (status, body) = rest.get(ACME, X).await;
    expect!(
        failures,
        status.is_success() && rest_collection_id(&body).as_deref() == Some(acme_id.as_str()),
        "acme's x after globex's pgwire DROP: {status} {}",
        mask(&body, "")
    );
    let (_, body) = rest.search(ACME, X).await;
    expect!(
        failures,
        ids_in(&body, ACME).len() == ROWS,
        "acme's rows after globex's pgwire DROP: {}",
        mask(&body, "")
    );

    assert!(
        failures.is_empty(),
        "pgwire CREATE TABLE crossed a tenant boundary:\n  {}",
        failures.join("\n  ")
    );
}
