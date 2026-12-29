//! Search collection resolution is scoped to the request tenant.
//!
//! One in-process server, two tenants (`acme`, `globex`) plus requests with
//! no tenant signal (the default tenant). Each tenant owns a collection with a
//! distinct name and disjoint records. A separate fixture reuses a name across
//! tenants for discovery and Flight. On every search / read surface:
//!
//! * a tenant searching its OWN collection is served;
//! * a tenant addressing ANOTHER tenant's collection — by name, by object id,
//!   or with a wrong-dimension vector — gets exactly the response it would get
//!   for a collection that does not exist (same status, same body once the
//!   identifier and per-request ids are normalised);
//! * collection listing omits other tenants' collections;
//! * requests without a tenant signal keep reading the default tenant's
//!   collection (single-tenant deployments are unchanged);
//! * a collection created on any surface records its creator as owner.

use std::time::Duration;

use arrow_flight::Ticket;
use arrow_flight::flight_service_client::FlightServiceClient;
use futures::TryStreamExt;
use proximadb::proto::proximadb_v2 as pv2;
use pv2::proxima_entity_service_client::ProximaEntityServiceClient;
use pv2::proxima_fusion_service_client::ProximaFusionServiceClient;
use pv2::proxima_record_service_client::ProximaRecordServiceClient;
use serde_json::{Value, json};
use tokio::time::sleep;

#[path = "common/tenant_scope.rs"]
mod tenant_scope;
use tenant_scope::{Observed, Rest, flight_client, mask, normalise};

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::TestPgServer;

const DIM: usize = 4;
const ACME: &str = "acme";
const GLOBEX: &str = "globex";
const ACME_DOCS: &str = "acme_docs";
const GLOBEX_DOCS: &str = "globex_docs";
const DEFAULT_DOCS: &str = "default_docs";
/// Never created: the "does not exist" reference.
const MISSING_DOCS: &str = "missing_docs";
/// An object id no collection has.
const MISSING_OBJECT_ID: &str = "987654321";

/// A fresh TempDir does not isolate the process-wide WAL. On the next Tokio
/// runtime a reused collection id can pick up the prior server's buffered rows
/// or its closed manifest channel. Isolate the Flight write and restart tests
/// while keeping both generations of the deliberate restart together.
fn run_fixture_process(test: &str) -> bool {
    const FIXTURE: &str = "TENANT_SCOPE_FIXTURE";
    if std::env::var(FIXTURE).as_deref() == Ok(test) {
        return false;
    }
    let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args(["--exact", test])
        .env(FIXTURE, test)
        .output()
        .expect("start isolated tenant fixture");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success()
            && stdout.contains("test result: ok. 1 passed; 0 failed; 0 ignored;"),
        "{test} fixture exited with {}\n{stdout}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
    true
}
/// The shared in-process server with the pgwire listener explicitly on.
async fn start_server() -> anyhow::Result<TestPgServer> {
    TestPgServer::start_with(|cfg| cfg.api.enable_pgwire = true).await
}

/// Stop the server and start a new one on the same data directory. The pause
/// lets the old generation's listeners and file handles go away first.
async fn restart(server: TestPgServer) -> anyhow::Result<TestPgServer> {
    server
        .restart_with(Duration::from_millis(500), |cfg| {
            cfg.api.enable_pgwire = true
        })
        .await
}

/// A response reduced to what a client can observe, comparable across
/// requests: the status plus the body with the addressed identifier replaced
/// by `<C>` and per-request ids and timings removed.
fn with_tenant<T>(message: T, tenant: &str) -> tonic::Request<T> {
    let mut request = tonic::Request::new(message);
    if let Ok(value) = tenant.parse() {
        request.metadata_mut().insert("x-tenant-id", value);
    }
    request
}

fn vector() -> Vec<f32> {
    let mut v = vec![0.0f32; DIM];
    v[0] = 1.0;
    v
}

fn short_vector() -> Vec<f32> {
    vec![1.0f32; DIM - 1]
}

struct RestSurface {
    label: &'static str,
    method: reqwest::Method,
    path: fn(&str) -> String,
    body: fn(&str, &[f32]) -> Option<Value>,
}

fn rest_surfaces() -> Vec<RestSurface> {
    vec![
        RestSurface {
            label: "REST v2 collection search",
            method: reqwest::Method::POST,
            path: |c| format!("/api/v2/collections/{c}/search"),
            body: |_, v| Some(json!({ "vector": v, "top_k": 5 })),
        },
        RestSurface {
            label: "REST v1 progressive search",
            method: reqwest::Method::POST,
            path: |c| format!("/api/v2/progressive/search/{c}"),
            body: |c, v| {
                Some(json!({ "collection_id": c, "queries": [{ "vector": v }], "top_k": 5 }))
            },
        },
        RestSurface {
            label: "REST hybrid search",
            method: reqwest::Method::POST,
            path: |_| "/api/v2/hybrid/search".to_string(),
            body: |c, v| Some(json!({ "collection": c, "vector": v, "top_k": 5 })),
        },
        RestSurface {
            label: "REST graph fusion-search",
            method: reqwest::Method::POST,
            path: |c| format!("/api/v2/graphs/{c}/fusion-search"),
            body: |c, v| Some(json!({ "vector_collection": c, "query_vector": v, "limit": 5 })),
        },
        RestSurface {
            label: "REST v2 entity search",
            method: reqwest::Method::POST,
            path: |c| format!("/api/v2/collections/{c}/entities/search"),
            body: |_, v| Some(json!({ "query_vector": v, "top_k": 5 })),
        },
        RestSurface {
            label: "REST v1 entity search",
            method: reqwest::Method::POST,
            path: |c| format!("/api/v1/collections/{c}/entities/search"),
            body: |_, v| Some(json!({ "query_vector": v, "top_k": 5 })),
        },
        RestSurface {
            label: "REST analytics entanglement",
            method: reqwest::Method::GET,
            path: |c| {
                format!("/api/v2/analytics/collections/{c}/entanglement?topic_field=topic&limit=10")
            },
            body: |_, _| None,
        },
        RestSurface {
            label: "REST collection GET",
            method: reqwest::Method::GET,
            path: |c| format!("/api/v2/collections/{c}"),
            body: |_, _| None,
        },
        RestSurface {
            label: "REST record scan",
            method: reqwest::Method::POST,
            path: |c| format!("/api/v2/collections/{c}/records/scan"),
            body: |_, _| Some(json!({ "limit": 10 })),
        },
    ]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn search_resolution_is_scoped_to_the_request_tenant() {
    let server = start_server().await.expect("server start");
    let rest = Rest::new(server.rest_port);

    let acme_id = rest.create(Some(ACME), ACME_DOCS, DIM).await;
    let globex_id = rest.create(Some(GLOBEX), GLOBEX_DOCS, DIM).await;
    let _default_id = rest.create(None, DEFAULT_DOCS, DIM).await;
    rest.insert(Some(ACME), ACME_DOCS, ACME, DIM).await;
    rest.insert(Some(GLOBEX), GLOBEX_DOCS, GLOBEX, DIM).await;
    rest.insert(None, DEFAULT_DOCS, "default", DIM).await;
    sleep(Duration::from_millis(300)).await;

    let mut failures: Vec<String> = Vec::new();

    // --- REST surfaces.
    for surface in rest_surfaces() {
        // Own collection is served.
        for (tenant, own) in [(Some(ACME), ACME_DOCS), (None, DEFAULT_DOCS)] {
            let (status, body) = rest
                .call(
                    tenant,
                    surface.method.clone(),
                    &(surface.path)(own),
                    (surface.body)(own, &vector()),
                )
                .await;
            if !status.is_success() {
                failures.push(format!(
                    "{}: tenant {tenant:?} reading its own {own}: {status} {body}",
                    surface.label
                ));
            }
        }
        // Another tenant's collection looks exactly like a missing one.
        let probes = [
            ("by name", GLOBEX_DOCS, MISSING_DOCS, vector()),
            (
                "by object id",
                globex_id.as_str(),
                MISSING_OBJECT_ID,
                vector(),
            ),
            (
                "wrong-dimension vector",
                GLOBEX_DOCS,
                MISSING_DOCS,
                short_vector(),
            ),
            (
                "default tenant's collection",
                DEFAULT_DOCS,
                MISSING_DOCS,
                vector(),
            ),
        ];
        for (how, foreign, missing, v) in probes {
            let (s1, b1) = rest
                .call(
                    Some(ACME),
                    surface.method.clone(),
                    &(surface.path)(foreign),
                    (surface.body)(foreign, &v),
                )
                .await;
            let (s2, b2) = rest
                .call(
                    Some(ACME),
                    surface.method.clone(),
                    &(surface.path)(missing),
                    (surface.body)(missing, &v),
                )
                .await;
            let foreign_seen = normalise(s1.to_string(), &b1, foreign);
            let missing_seen = normalise(s2.to_string(), &b2, missing);
            if foreign_seen != missing_seen {
                failures.push(format!(
                    "{} {how}: another tenant's collection is distinguishable from a missing one:\n      foreign: {foreign_seen:?}\n      missing: {missing_seen:?}",
                    surface.label
                ));
            }
            if s1.is_success() {
                failures.push(format!(
                    "{} {how}: acme was served another tenant's collection: {s1} {b1}",
                    surface.label
                ));
            }
        }
        // The other tenant still reads its own collection by object id.
        let (status, body) = rest
            .call(
                Some(GLOBEX),
                surface.method.clone(),
                &(surface.path)(&globex_id),
                (surface.body)(&globex_id, &vector()),
            )
            .await;
        if !status.is_success() {
            failures.push(format!(
                "{}: globex reading its own collection by object id: {status} {body}",
                surface.label
            ));
        }
    }

    // --- REST record get by id.
    let (s1, b1) = rest
        .call(
            Some(ACME),
            reqwest::Method::GET,
            &format!("/api/v2/collections/{GLOBEX_DOCS}/records/{GLOBEX}-r0"),
            None,
        )
        .await;
    let (s2, b2) = rest
        .call(
            Some(ACME),
            reqwest::Method::GET,
            &format!("/api/v2/collections/{MISSING_DOCS}/records/{GLOBEX}-r0"),
            None,
        )
        .await;
    if normalise(s1.to_string(), &b1, GLOBEX_DOCS) != normalise(s2.to_string(), &b2, MISSING_DOCS)
        || s1.is_success()
    {
        failures.push(format!(
            "REST record get: foreign {s1} {b1} vs missing {s2} {b2}"
        ));
    }

    // --- Collection listing omits other tenants' collections.
    for (tenant, own, others) in [
        (Some(ACME), ACME_DOCS, [GLOBEX_DOCS, DEFAULT_DOCS]),
        (None, DEFAULT_DOCS, [ACME_DOCS, GLOBEX_DOCS]),
    ] {
        let (status, body) = rest
            .call(tenant, reqwest::Method::GET, "/api/v2/collections", None)
            .await;
        if !status.is_success() || !body.contains(own) {
            failures.push(format!(
                "REST list as {tenant:?}: own collection missing: {status} {body}"
            ));
        }
        for other in others {
            if body.contains(other) {
                failures.push(format!("REST list as {tenant:?} includes {other}: {body}"));
            }
        }
    }

    // --- AQL `vector` source (its collection is the source name `vector`).
    let aql = |tenant: Option<&'static str>| {
        let rest = &rest;
        async move {
            rest.call(
                tenant,
                reqwest::Method::POST,
                "/api/v2/aql/execute",
                Some(json!({
                    "query": {
                        "find": { "projections": [] },
                        "from": { "Source": { "name": "vector", "alias": null } },
                        "where_clause": { "predicate": { "And": {
                            "lhs": { "Equals": { "field": "vector", "value": { "Vector": vector() } } },
                            "rhs": { "SemanticMatch": {
                                "field": "embedding", "query": "", "threshold": 0.0, "top_k": 5
                            }}
                        }}}
                    }
                })),
            )
            .await
        }
    };
    let (s_missing, b_missing) = aql(Some(ACME)).await;
    rest.create(Some(GLOBEX), "vector", DIM).await;
    rest.insert(Some(GLOBEX), "vector", "gvec", DIM).await;
    sleep(Duration::from_millis(200)).await;
    let (s_foreign, b_foreign) = aql(Some(ACME)).await;
    if normalise(s_foreign.to_string(), &b_foreign, "vector")
        != normalise(s_missing.to_string(), &b_missing, "vector")
    {
        failures.push(format!(
            "AQL vector source: another tenant's collection is distinguishable: foreign {s_foreign} {b_foreign} vs missing {s_missing} {b_missing}"
        ));
    }
    let (s_own, b_own) = aql(Some(GLOBEX)).await;
    if !s_own.is_success() || b_own.contains("Failure") {
        failures.push(format!("AQL vector source as owner: {s_own} {b_own}"));
    }

    // --- gRPC.
    let endpoint = format!("http://127.0.0.1:{}", server.grpc_port);
    let observe = |outcome: Result<String, tonic::Status>, identifier: &str| match outcome {
        Ok(served) => Observed {
            status: "OK".to_string(),
            body: served,
        },
        Err(status) => Observed {
            status: format!("{:?}", status.code()),
            body: mask(status.message(), identifier),
        },
    };
    let mut records = ProximaRecordServiceClient::connect(endpoint.clone())
        .await
        .expect("record gRPC connect");
    let mut fusion = ProximaFusionServiceClient::connect(endpoint.clone())
        .await
        .expect("fusion gRPC connect");
    let mut entities = ProximaEntityServiceClient::connect(endpoint)
        .await
        .expect("entity gRPC connect");
    for (how, foreign, missing) in [
        ("by name", GLOBEX_DOCS, MISSING_DOCS),
        ("by object id", globex_id.as_str(), MISSING_OBJECT_ID),
    ] {
        let mut grpc_cases: Vec<(&str, Observed, Observed)> = Vec::new();
        for (target, slot) in [(foreign, 0usize), (missing, 1usize)] {
            let search = records
                .search(with_tenant(
                    pv2::TypedSearchRequest {
                        collection_id: target.to_string(),
                        query_vector: vector(),
                        top_k: 5,
                        ..Default::default()
                    },
                    ACME,
                ))
                .await
                .map(|r| format!("{} results", r.into_inner().results.len()));
            let get = records
                .get_collection(with_tenant(
                    pv2::V2GetCollectionRequest {
                        collection_id: target.to_string(),
                    },
                    ACME,
                ))
                .await
                .map(|r| r.into_inner().config.map(|c| c.name).unwrap_or_default());
            let fused = fusion
                .fusion_search(with_tenant(
                    pv2::FusionSearchRequest {
                        graph_id: target.to_string(),
                        vector_collection: target.to_string(),
                        query_vector: vector(),
                        limit: 5,
                        ..Default::default()
                    },
                    ACME,
                ))
                .await
                .map(|r| format!("{} hits", r.into_inner().results.len()));
            let entity = entities
                .search_entities(with_tenant(
                    pv2::SearchEntitiesRequest {
                        collection_id: target.to_string(),
                        similar: Some(pv2::SimilarQuery {
                            query: Some(pv2::similar_query::Query::Vector(pv2::VectorData {
                                values: vector(),
                            })),
                            ..Default::default()
                        }),
                        top_k: 5,
                        ..Default::default()
                    },
                    ACME,
                ))
                .await
                .map(|r| format!("{} entities", r.into_inner().results.len()));
            let outcomes = [
                ("gRPC Search", search),
                ("gRPC GetCollection", get),
                ("gRPC FusionSearch", fused),
                ("gRPC SearchEntities", entity),
            ];
            for (i, (label, outcome)) in outcomes.into_iter().enumerate() {
                let seen = observe(outcome, target);
                if slot == 0 {
                    grpc_cases.push((label, seen.clone(), seen));
                } else if let Some(case) = grpc_cases.get_mut(i) {
                    case.2 = seen;
                }
            }
        }
        for (label, foreign_seen, missing_seen) in grpc_cases {
            if foreign_seen != missing_seen || foreign_seen.status == "OK" {
                failures.push(format!(
                    "{label} {how}: foreign {foreign_seen:?} vs missing {missing_seen:?}"
                ));
            }
        }
    }
    let own = records
        .search(with_tenant(
            pv2::TypedSearchRequest {
                collection_id: ACME_DOCS.to_string(),
                query_vector: vector(),
                top_k: 5,
                ..Default::default()
            },
            ACME,
        ))
        .await;
    match own {
        Ok(r)
            if r.get_ref()
                .results
                .iter()
                .all(|h| h.id.starts_with("acme-")) => {}
        other => failures.push(format!("gRPC Search own collection: {other:?}")),
    }
    let listed = records
        .list_collections(with_tenant(pv2::V2ListCollectionsRequest::default(), ACME))
        .await
        .map(|r| {
            r.into_inner()
                .collections
                .into_iter()
                .filter_map(|c| c.config.map(|cfg| cfg.name))
                .collect::<Vec<_>>()
        });
    match listed {
        Ok(names)
            if names.iter().any(|n| n == ACME_DOCS)
                && !names.iter().any(|n| n == GLOBEX_DOCS || n == DEFAULT_DOCS) => {}
        other => failures.push(format!("gRPC ListCollections as acme: {other:?}")),
    }

    // --- Arrow Flight DoGet `vector_search`.
    let mut flight = flight_client(server.flight_port).await;
    let mut flight_get = async |target: &str, tenant: &str| -> Observed {
        let ticket = Ticket {
            ticket: serde_json::to_vec(&json!({
                "type": "vector_search", "collection_id": target,
                "query_vector": vector(), "top_k": 5, "include_vector": false,
            }))
            .expect("ticket json")
            .into(),
        };
        let outcome = match flight.do_get(with_tenant(ticket, tenant)).await {
            Ok(stream) => stream
                .into_inner()
                .try_collect::<Vec<_>>()
                .await
                .map(|frames| format!("{} frames", frames.len())),
            Err(status) => Err(status),
        };
        observe(outcome, target)
    };
    for (how, foreign, missing) in [
        ("by name", GLOBEX_DOCS, MISSING_DOCS),
        ("by object id", globex_id.as_str(), MISSING_OBJECT_ID),
    ] {
        let foreign_seen = flight_get(foreign, ACME).await;
        let missing_seen = flight_get(missing, ACME).await;
        if foreign_seen != missing_seen || foreign_seen.status == "OK" {
            failures.push(format!(
                "Flight DoGet {how}: foreign {foreign_seen:?} vs missing {missing_seen:?}"
            ));
        }
    }
    let own_flight = flight_get(ACME_DOCS, ACME).await;
    if own_flight.status != "OK" {
        failures.push(format!("Flight DoGet own collection: {own_flight:?}"));
    }

    // --- pgwire pgvector search (startup `database` = tenant).
    let pg = |database: &str| {
        format!(
            "host=127.0.0.1 port={} user=postgres dbname={database} sslmode=disable",
            server.pg_port
        )
    };
    let (client, connection) = tokio_postgres::connect(&pg(ACME), tokio_postgres::NoTls)
        .await
        .expect("pgwire connect");
    tokio::spawn(connection);
    let pg_search = async |target: &str| -> Observed {
        // pgvector nearest-neighbour over a vector collection (the native
        // vector-search route; standalone `vector_search(...)` needs a join).
        let sql = format!("SELECT id FROM {target} ORDER BY embedding <-> '[1,0,0,0]' LIMIT 5");
        match client.query(sql.as_str(), &[]).await {
            Ok(rows) => Observed {
                status: "OK".to_string(),
                body: format!("{} rows", rows.len()),
            },
            Err(error) => {
                let (code, message) = error
                    .as_db_error()
                    .map(|db| (db.code().code().to_string(), db.message().to_string()))
                    .unwrap_or_else(|| ("client".to_string(), error.to_string()));
                Observed {
                    status: code,
                    body: mask(&message, target),
                }
            }
        }
    };
    let foreign_seen = pg_search(GLOBEX_DOCS).await;
    let missing_seen = pg_search(MISSING_DOCS).await;
    if foreign_seen != missing_seen || foreign_seen.status == "OK" {
        failures.push(format!(
            "pgwire pgvector search: foreign {foreign_seen:?} vs missing {missing_seen:?}"
        ));
    }
    let own_pg = pg_search(ACME_DOCS).await;
    if own_pg.status != "OK" {
        failures.push(format!("pgwire pgvector search own collection: {own_pg:?}"));
    }

    // --- Owner stamping at create: a collection created as acme on each
    // surface is not visible to the default tenant or globex.
    let grpc_created = records
        .create_collection(with_tenant(
            pv2::V2CollectionConfig {
                name: "acme_grpc_docs".to_string(),
                dimension: DIM as u32,
                distance_metric: "cosine".to_string(),
                storage_engine: "sst".to_string(),
                ..Default::default()
            },
            ACME,
        ))
        .await;
    if let Err(status) = grpc_created {
        failures.push(format!("gRPC CreateCollection as acme: {status:?}"));
    }
    rest.create(Some(ACME), "acme_v1_docs", DIM).await;
    for created in ["acme_grpc_docs", "acme_v1_docs"] {
        for viewer in [None, Some(GLOBEX)] {
            let (s1, b1) = rest
                .call(
                    viewer,
                    reqwest::Method::GET,
                    &format!("/api/v2/collections/{created}"),
                    None,
                )
                .await;
            let (s2, b2) = rest
                .call(
                    viewer,
                    reqwest::Method::GET,
                    &format!("/api/v2/collections/{MISSING_DOCS}"),
                    None,
                )
                .await;
            if normalise(s1.to_string(), &b1, created)
                != normalise(s2.to_string(), &b2, MISSING_DOCS)
            {
                failures.push(format!(
                    "{created} (created as acme) visible to {viewer:?}: {s1} {b1}"
                ));
            }
        }
        let (status, body) = rest
            .call(
                Some(ACME),
                reqwest::Method::GET,
                &format!("/api/v2/collections/{created}"),
                None,
            )
            .await;
        if !status.is_success() {
            failures.push(format!(
                "{created}: creator acme cannot read it: {status} {body}"
            ));
        }
    }

    // acme's own collection is not readable by object id from the default tenant.
    let (s1, b1) = rest
        .call(
            None,
            reqwest::Method::POST,
            &format!("/api/v2/collections/{acme_id}/search"),
            Some(json!({ "vector": vector(), "top_k": 5 })),
        )
        .await;
    if s1.is_success() {
        failures.push(format!(
            "default tenant read acme's collection by object id: {b1}"
        ));
    }

    assert!(
        failures.is_empty(),
        "search collection resolution must be scoped to the request tenant:\n  {}",
        failures.join("\n  ")
    );
}

/// One REST probe: `(label, method, path for collection c, body for c)`.
type RestProbe = (
    &'static str,
    reqwest::Method,
    fn(&str) -> String,
    fn(&str) -> Option<Value>,
);

fn sql_vector_search(c: &str) -> String {
    format!("SELECT * FROM VECTOR_SEARCH('{c}', '[1.0,0.0,0.0,0.0]', 5)")
}

fn beyond_search_probes() -> Vec<RestProbe> {
    vec![
        (
            "REST /api/v2/sql VECTOR_SEARCH",
            reqwest::Method::POST,
            |_| "/api/v2/sql".to_string(),
            |c| Some(json!({ "query": sql_vector_search(c) })),
        ),
        (
            "REST /api/v2/query federated",
            reqwest::Method::POST,
            |_| "/api/v2/query".to_string(),
            |c| Some(json!({ "language": "federated", "query": sql_vector_search(c) })),
        ),
        (
            "REST /api/v2/query uql",
            reqwest::Method::POST,
            |_| "/api/v2/query".to_string(),
            |c| {
                Some(json!({
                    "language": "uql",
                    "query": format!("SELECT * FROM vectors.{c} WHERE VECTOR_SIMILAR(embedding, ?, 0.0) LIMIT 5"),
                    "parameters": [vector()],
                }))
            },
        ),
        (
            "REST document ingest",
            reqwest::Method::POST,
            |c| format!("/api/v2/collections/{c}/documents"),
            |_| {
                Some(json!({
                    "documents": [{ "id": "probe-doc", "text": "probe text", "vector": vector() }]
                }))
            },
        ),
        (
            "REST discovery dedup create",
            reqwest::Method::POST,
            |c| format!("/api/v2/collections/{c}/discovery-jobs"),
            |_| Some(json!({ "kind": "dedup" })),
        ),
        (
            "REST discovery list",
            reqwest::Method::GET,
            |c| format!("/api/v2/collections/{c}/discovery-jobs"),
            |_| None,
        ),
        (
            "REST v1 entity upsert",
            reqwest::Method::POST,
            |c| format!("/api/v1/collections/{c}/entities"),
            |_| {
                Some(json!({ "entity": {
                    "id": "probe-entity",
                    "embeddings": [{ "model_id": "m", "modality": "Text", "dimension": 4,
                                     "vector": [0.0, 0.0, 0.0, 1.0] }]
                }}))
            },
        ),
        (
            "REST v1 entity list",
            reqwest::Method::GET,
            |c| format!("/api/v1/collections/{c}/entities"),
            |_| None,
        ),
        (
            "REST v1 entity get",
            reqwest::Method::GET,
            |c| format!("/api/v1/collections/{c}/entities/{GLOBEX}-r0"),
            |_| None,
        ),
        (
            "REST v1 entity delete",
            reqwest::Method::DELETE,
            |c| format!("/api/v1/collections/{c}/entities/{GLOBEX}-r1"),
            |_| None,
        ),
        (
            "REST hybrid index",
            reqwest::Method::POST,
            |_| "/api/v2/hybrid/index".to_string(),
            |c| {
                Some(json!({
                    "collection": c,
                    "documents": [{ "id": "probe-bm25", "text": "quarterly probe" }]
                }))
            },
        ),
    ]
}

/// Surfaces beyond vector search — SQL/federated/UQL queries, document
/// ingest, discovery jobs, legacy entities, BM25 indexing, and the Arrow
/// Flight actions — also resolve collections within the request tenant: a
/// foreign collection is answered exactly like a missing one, nothing in it
/// changes, and listings omit it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_collection_surface_is_scoped_to_the_request_tenant() {
    let server = start_server().await.expect("server start");
    let rest = Rest::new(server.rest_port);
    rest.create(Some(ACME), ACME_DOCS, DIM).await;
    let globex_id = rest.create(Some(GLOBEX), GLOBEX_DOCS, DIM).await;
    rest.insert(Some(ACME), ACME_DOCS, ACME, DIM).await;
    rest.insert(Some(GLOBEX), GLOBEX_DOCS, GLOBEX, DIM).await;
    sleep(Duration::from_millis(300)).await;

    let globex_snapshot = |rest: &Rest| {
        let http = rest.http.clone();
        let base = rest.base.clone();
        async move {
            let response = http
                .post(format!(
                    "{base}/api/v2/collections/{GLOBEX_DOCS}/records/scan"
                ))
                .header("X-Tenant-ID", GLOBEX)
                .json(&json!({ "limit": 100 }))
                .send()
                .await
                .expect("globex scan");
            let body: Value = response.json().await.unwrap_or(Value::Null);
            let mut ids: Vec<String> = body["records"]
                .as_array()
                .map(|records| {
                    records
                        .iter()
                        .filter_map(|r| r["id"].as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            ids.sort();
            ids
        }
    };
    let before = globex_snapshot(&rest).await;
    assert!(!before.is_empty(), "globex must see its own records");

    let mut failures: Vec<String> = Vec::new();

    for (label, method, path, body) in beyond_search_probes() {
        for (how, foreign, missing) in [
            ("by name", GLOBEX_DOCS, MISSING_DOCS),
            ("by object id", globex_id.as_str(), MISSING_OBJECT_ID),
        ] {
            let (s1, b1) = rest
                .call(Some(ACME), method.clone(), &path(foreign), body(foreign))
                .await;
            let (s2, b2) = rest
                .call(Some(ACME), method.clone(), &path(missing), body(missing))
                .await;
            let foreign_seen = normalise(s1.to_string(), &b1, foreign);
            let missing_seen = normalise(s2.to_string(), &b2, missing);
            // Document ingest auto-creates a missing collection, so for it the
            // check is that the foreign collection is neither served nor
            // written (the record snapshot below).
            if foreign_seen != missing_seen && label != "REST document ingest" {
                failures.push(format!(
                    "{label} {how}: foreign {foreign_seen:?}\n      vs missing {missing_seen:?}"
                ));
            }
            if s1.is_success() {
                failures.push(format!("{label} {how}: acme was served: {s1} {b1}"));
            }
            // A missing collection named by NAME is a client error. (A bare
            // numeric object id is not a valid UQL source name, so that
            // probe fails as a malformed query — identically for both.)
            if s1.is_server_error() && how == "by name" {
                failures.push(format!(
                    "{label} {how}: a missing collection must be a client error, got {s1} {b1}"
                ));
            }
        }
    }
    // The owner still gets served on the query surfaces.
    let (status, body) = rest
        .call(
            Some(GLOBEX),
            reqwest::Method::POST,
            "/api/v2/sql",
            Some(json!({ "query": sql_vector_search(GLOBEX_DOCS) })),
        )
        .await;
    if !status.is_success() {
        failures.push(format!("REST /api/v2/sql as owner: {status} {body}"));
    }

    // --- Arrow Flight actions.
    let mut flight = flight_client(server.flight_port).await;
    let mut act = async |tenant: &str, kind: &str, body: Value, identifier: &str| -> Observed {
        let action = arrow_flight::Action {
            r#type: kind.to_string(),
            body: serde_json::to_vec(&body).unwrap_or_default().into(),
        };
        let outcome = match flight.do_action(with_tenant(action, tenant)).await {
            Ok(stream) => stream
                .into_inner()
                .try_collect::<Vec<_>>()
                .await
                .map(|results| {
                    results
                        .iter()
                        .map(|r| String::from_utf8_lossy(&r.body).into_owned())
                        .collect::<Vec<_>>()
                        .join("|")
                }),
            Err(status) => Err(status),
        };
        match outcome {
            Ok(served) => {
                let mut normalised = normalise("OK".to_string(), &served, identifier);
                normalised.status = "OK".to_string();
                normalised
            }
            Err(status) => Observed {
                status: format!("{:?}", status.code()),
                body: mask(status.message(), identifier),
            },
        }
    };
    let flight_actions: Vec<(&str, fn(&str) -> Value)> = vec![
        ("get_collection", |c| json!({ "collection_id": c })),
        (
            "get_vectors",
            |c| json!({ "collection_id": c, "vector_ids": [format!("{GLOBEX}-r0")] }),
        ),
        ("list_arrow_files", |c| json!({ "collection_id": c })),
        ("flush_collection", |c| json!({ "collection_id": c })),
        ("compact_collection", |c| json!({ "collection_id": c })),
        ("flush_and_compact", |c| json!({ "collection_id": c })),
        (
            "delete_vectors",
            |c| json!({ "collection_id": c, "vector_ids": [format!("{GLOBEX}-r2")] }),
        ),
        (
            "rank_features_export",
            |c| json!({ "collection": c, "query_vector": vector(), "k": 5 }),
        ),
        ("delete_collection", |c| json!({ "collection_id": c })),
    ];
    for (kind, body) in flight_actions {
        for (how, foreign, missing) in [
            ("by name", GLOBEX_DOCS, MISSING_DOCS),
            ("by object id", globex_id.as_str(), MISSING_OBJECT_ID),
        ] {
            let foreign_seen = act(ACME, kind, body(foreign), foreign).await;
            let missing_seen = act(ACME, kind, body(missing), missing).await;
            if foreign_seen != missing_seen {
                failures.push(format!(
                    "Flight {kind} {how}: foreign {foreign_seen:?}\n      vs missing {missing_seen:?}"
                ));
            }
        }
    }
    let listed = act(ACME, "list_collections", json!({}), "").await;
    if listed.body.contains(GLOBEX_DOCS) || !listed.body.contains(ACME_DOCS) {
        failures.push(format!("Flight list_collections as acme: {listed:?}"));
    }
    match flight
        .list_flights(with_tenant(arrow_flight::Criteria::default(), ACME))
        .await
    {
        Ok(stream) => {
            let infos = stream.into_inner().try_collect::<Vec<_>>().await;
            if format!("{infos:?}").contains(GLOBEX_DOCS) {
                failures.push("Flight list_flights as acme lists globex_docs".to_string());
            }
        }
        Err(status) => failures.push(format!("Flight list_flights as acme: {status:?}")),
    }

    // Nothing in globex's collection changed, and it still exists.
    sleep(Duration::from_secs(3)).await;
    let after = globex_snapshot(&rest).await;
    if after != before {
        failures.push(format!(
            "globex_docs records changed: before {before:?}, after {after:?}"
        ));
    }
    let (status, body) = rest
        .call(
            Some(GLOBEX),
            reqwest::Method::GET,
            &format!("/api/v2/collections/{GLOBEX_DOCS}"),
            None,
        )
        .await;
    if !status.is_success() {
        failures.push(format!(
            "globex_docs gone after acme's delete: {status} {body}"
        ));
    }
    let (status, body) = rest
        .call(
            Some(GLOBEX),
            reqwest::Method::POST,
            "/api/v2/hybrid/search",
            Some(json!({ "collection": GLOBEX_DOCS, "text_query": "quarterly", "vector": vector(), "top_k": 5 })),
        )
        .await;
    if body.contains("probe-bm25") {
        failures.push(format!(
            "BM25 index of globex_docs was written by acme: {status} {body}"
        ));
    }

    assert!(
        failures.is_empty(),
        "every collection surface must be scoped to the request tenant:\n  {}",
        failures.join("\n  ")
    );
}

/// Compares a probe at a foreign resource with the same probe at a missing
/// one; records a failure when they differ, when the owner's value is visible, or —
/// with `served_is_failure` — when the probe succeeded. (A write that creates
/// the resource in the caller's own namespace succeeds for both.)
fn compare_probe(
    failures: &mut Vec<String>,
    owner_value: &str,
    label: &str,
    foreign: (reqwest::StatusCode, String),
    missing: (reqwest::StatusCode, String),
    foreign_id: &str,
    missing_id: &str,
    served_is_failure: bool,
) {
    let foreign_seen = normalise(foreign.0.to_string(), &foreign.1, foreign_id);
    let missing_seen = normalise(missing.0.to_string(), &missing.1, missing_id);
    if foreign_seen != missing_seen {
        failures.push(format!(
            "{label}: foreign {foreign_seen:?}\n      vs missing {missing_seen:?}"
        ));
    }
    if served_is_failure && foreign.0.is_success() {
        failures.push(format!("{label}: served: {} {}", foreign.0, foreign.1));
    }
    if foreign.1.contains(owner_value) {
        failures.push(format!("{label}: owner's value visible: {}", foreign.1));
    }
}

/// Tenant-owned resources beyond collection records — the change feed,
/// document collections, graphs, collection pins and cache affinity, and the
/// AQL document source — are reachable only by their owner: another tenant (or
/// a request with no tenant header) sees them exactly as it sees something
/// missing, cannot change them, and does not see them listed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tenant_owned_resources_are_reachable_only_by_their_owner() {
    const OWNER_VALUE: &str = "owner-value";
    let server = start_server().await.expect("server start");
    let rest = Rest::new(server.rest_port);
    let mut failures: Vec<String> = Vec::new();
    // --- Change feed. globex and acme each own a table named `orders`;
    // globex alone owns `gx_orders`.
    let pg = |tenant: &'static str| {
        let conn = format!(
            "host=127.0.0.1 port={} user=postgres dbname={tenant} sslmode=disable",
            server.pg_port
        );
        async move {
            let (client, connection) = tokio_postgres::connect(&conn, tokio_postgres::NoTls)
                .await
                .expect("pgwire connect");
            tokio::spawn(async move {
                let _ = connection.await;
            });
            client
        }
    };
    let globex_pg = pg(GLOBEX).await;
    let acme_pg = pg(ACME).await;
    for sql in [
        "CREATE TABLE gx_orders (id INT PRIMARY KEY, note TEXT)".to_string(),
        format!("INSERT INTO gx_orders (id, note) VALUES (1, '{OWNER_VALUE}')"),
        "CREATE TABLE orders (id INT PRIMARY KEY, note TEXT)".to_string(),
        format!("INSERT INTO orders (id, note) VALUES (1, '{OWNER_VALUE}')"),
    ] {
        globex_pg.simple_query(&sql).await.expect("globex pgwire");
    }
    for sql in [
        "CREATE TABLE orders (id INT PRIMARY KEY, note TEXT)",
        "INSERT INTO orders (id, note) VALUES (2, 'acme-row')",
    ] {
        acme_pg.simple_query(sql).await.expect("acme pgwire");
    }
    sleep(Duration::from_millis(300)).await;
    let feed = |c: &str| format!("/api/v2/collections/{c}/changes?since_lsn=0");
    for (who, tenant) in [("acme", Some(ACME)), ("no tenant header", None)] {
        compare_probe(
            &mut failures,
            OWNER_VALUE,
            &format!("change feed as {who}"),
            rest.call(tenant, reqwest::Method::GET, &feed("gx_orders"), None)
                .await,
            rest.call(tenant, reqwest::Method::GET, &feed("missing_orders"), None)
                .await,
            "gx_orders",
            "missing_orders",
            true,
        );
    }
    let (status, body) = rest
        .call(Some(ACME), reqwest::Method::GET, &feed("orders"), None)
        .await;
    if !status.is_success() || body.contains(OWNER_VALUE) || !body.contains("acme-row") {
        failures.push(format!(
            "change feed of acme's own `orders` must carry only acme's rows: {status} {body}"
        ));
    }
    let (status, body) = rest
        .call(Some(GLOBEX), reqwest::Method::GET, &feed("gx_orders"), None)
        .await;
    if !status.is_success() || !body.contains(OWNER_VALUE) {
        failures.push(format!("change feed as owner: {status} {body}"));
    }
    // The default tenant reads its own feed: pgwire database `default` and a
    // REST request with no tenant header are both the default tenant.
    let default_pg = pg("default").await;
    for sql in [
        "CREATE TABLE df_orders (id INT PRIMARY KEY, note TEXT)",
        "INSERT INTO df_orders (id, note) VALUES (7, 'default-row')",
    ] {
        default_pg.simple_query(sql).await.expect("default pgwire");
    }
    sleep(Duration::from_millis(300)).await;
    let (status, body) = rest
        .call(None, reqwest::Method::GET, &feed("df_orders"), None)
        .await;
    if !status.is_success() || !body.contains("default-row") {
        failures.push(format!(
            "change feed for the default tenant: {status} {body}"
        ));
    }
    let (status, body) = rest
        .call(Some(ACME), reqwest::Method::GET, &feed("df_orders"), None)
        .await;
    if status.is_success() || body.contains("default-row") {
        failures.push(format!(
            "default tenant's change feed as acme: {status} {body}"
        ));
    }

    // --- Document collections. globex owns `gxdocs` and the AQL-addressable
    // collection `document`.
    let docs = "/api/v2/document-collections";
    for collection in ["gxdocs", "document"] {
        let (status, body) = rest
            .call(
                Some(GLOBEX),
                reqwest::Method::POST,
                &format!("{docs}/{collection}/documents"),
                Some(json!({ "id": "doc1", "document": { "value": OWNER_VALUE } })),
            )
            .await;
        assert!(
            status.is_success(),
            "globex document insert into {collection}: {status} {body}"
        );
    }
    let globex_doc = |rest: &Rest| {
        let http = rest.http.clone();
        let url = format!("{}{docs}/gxdocs/documents/doc1", rest.base);
        async move {
            let response = http
                .get(url)
                .header("X-Tenant-ID", GLOBEX)
                .send()
                .await
                .expect("globex doc get");
            (response.status(), response.text().await.unwrap_or_default())
        }
    };
    let (status, body) = globex_doc(&rest).await;
    assert!(
        status.is_success() && body.contains(OWNER_VALUE),
        "owner reads its document: {status} {body}"
    );
    // Listings and lookups first, before acme's own writes below create
    // same-named collections in acme's namespace.
    let (status, body) = rest
        .call(Some(ACME), reqwest::Method::GET, docs, None)
        .await;
    if body.contains("gxdocs") || body.contains("globex") {
        failures.push(format!(
            "document collection listing as acme: {status} {body}"
        ));
    }
    compare_probe(
        &mut failures,
        OWNER_VALUE,
        "document collection info",
        rest.call(
            Some(ACME),
            reqwest::Method::GET,
            &format!("{docs}/gxdocs"),
            None,
        )
        .await,
        rest.call(
            Some(ACME),
            reqwest::Method::GET,
            &format!("{docs}/missing_gxdocs"),
            None,
        )
        .await,
        "gxdocs",
        "missing_gxdocs",
        true,
    );
    for (label, method, payload) in [
        ("get document", reqwest::Method::GET, None),
        (
            "insert document",
            reqwest::Method::POST,
            Some(json!({ "id": "probe", "document": { "probe": true } })),
        ),
        ("delete document", reqwest::Method::DELETE, None),
    ] {
        let path = |c: &str| match method {
            reqwest::Method::POST => format!("{docs}/{c}/documents"),
            _ => format!("{docs}/{c}/documents/doc1"),
        };
        compare_probe(
            &mut failures,
            OWNER_VALUE,
            &format!("document {label} by name"),
            rest.call(Some(ACME), method.clone(), &path("gxdocs"), payload.clone())
                .await,
            rest.call(
                Some(ACME),
                method.clone(),
                &path("missing_gxdocs"),
                payload.clone(),
            )
            .await,
            "gxdocs",
            "missing_gxdocs",
            method == reqwest::Method::GET,
        );
        // Name validation: a collection name may not contain a path separator.
        for tenant in [Some(ACME), None] {
            let (status, body) = rest
                .call(tenant, method.clone(), &path("a%2Fb"), payload.clone())
                .await;
            if status != reqwest::StatusCode::BAD_REQUEST {
                failures.push(format!(
                    "document {label} with an invalid name as {tenant:?}: {status} {body}"
                ));
            }
        }
    }
    let (status, body) = globex_doc(&rest).await;
    if !status.is_success() || !body.contains(OWNER_VALUE) || body.contains("probe") {
        failures.push(format!(
            "globex's document changed after acme's probes: {status} {body}"
        ));
    }
    // The AQL document source reads only the request tenant's collection.
    let aql = json!({ "query": {
        "find": { "projections": [] },
        "from": { "Source": { "name": "document", "alias": null } },
        "where_clause": { "predicate": null },
    }});
    let (status, body) = rest
        .call(
            Some(ACME),
            reqwest::Method::POST,
            "/api/v2/aql/execute",
            Some(aql.clone()),
        )
        .await;
    if body.contains(OWNER_VALUE) {
        failures.push(format!("AQL document source as acme: {status} {body}"));
    }

    // --- Graphs. The default tenant (no header) owns `gx_graph`.
    let (status, body) = rest
        .call(
            None,
            reqwest::Method::POST,
            "/api/v2/graphs",
            Some(json!({ "graph_id": "gx_graph" })),
        )
        .await;
    assert!(
        status.is_success(),
        "default-tenant graph create: {status} {body}"
    );
    let (status, body) = rest
        .call(
            None,
            reqwest::Method::POST,
            "/api/v2/graphs/gx_graph/nodes",
            Some(json!({ "node": { "id": "n1", "labels": ["L"], "properties": { "value": OWNER_VALUE } } })),
        )
        .await;
    assert!(
        status.is_success(),
        "default-tenant node create: {status} {body}"
    );
    let (status, body) = rest
        .call(Some(ACME), reqwest::Method::GET, "/api/v2/graphs", None)
        .await;
    if body.contains("gx_graph") {
        failures.push(format!("graph listing as acme: {status} {body}"));
    }
    for (label, method, path, payload) in [
        (
            "graph get",
            reqwest::Method::GET,
            (|g: &str| format!("/api/v2/graphs/{g}")) as fn(&str) -> String,
            None,
        ),
        (
            "graph node get",
            reqwest::Method::GET,
            |g| format!("/api/v2/graphs/{g}/nodes/n1"),
            None,
        ),
        (
            "graph node delete",
            reqwest::Method::DELETE,
            |g| format!("/api/v2/graphs/{g}/nodes/n1"),
            None,
        ),
        (
            "graph stats",
            reqwest::Method::GET,
            |g| format!("/api/v2/graphs/{g}/stats"),
            None,
        ),
        (
            "graph node create",
            reqwest::Method::POST,
            |g| format!("/api/v2/graphs/{g}/nodes"),
            Some(json!({ "node": { "id": "probe", "labels": ["L"] } })),
        ),
    ] {
        compare_probe(
            &mut failures,
            OWNER_VALUE,
            label,
            rest.call(
                Some(ACME),
                method.clone(),
                &path("gx_graph"),
                payload.clone(),
            )
            .await,
            rest.call(
                Some(ACME),
                method.clone(),
                &path("missing_graph"),
                payload.clone(),
            )
            .await,
            "gx_graph",
            "missing_graph",
            !matches!(label, "graph stats" | "graph node create"),
        );
    }
    let (status, body) = rest
        .call(
            None,
            reqwest::Method::GET,
            "/api/v2/graphs/gx_graph/nodes/n1",
            None,
        )
        .await;
    if !status.is_success() || !body.contains(OWNER_VALUE) {
        failures.push(format!(
            "graph node changed after acme's probes: {status} {body}"
        ));
    }

    // --- Pinning and cache affinity on globex's collection.
    rest.create(Some(GLOBEX), GLOBEX_DOCS, DIM).await;
    let pin = |c: &str| format!("/api/v2/collections/{c}/pin");
    let (status, body) = rest
        .call(
            Some(GLOBEX),
            reqwest::Method::PATCH,
            &pin(GLOBEX_DOCS),
            Some(json!({ "pinned": true, "target": "nvme_ssd" })),
        )
        .await;
    assert!(
        status.is_success(),
        "globex pins its collection: {status} {body}"
    );
    for (label, method, path, payload) in [
        (
            "pin read",
            reqwest::Method::GET,
            pin as fn(&str) -> String,
            None,
        ),
        (
            "unpin",
            reqwest::Method::PATCH,
            pin,
            Some(json!({ "pinned": false })),
        ),
        (
            "affinity read",
            reqwest::Method::GET,
            |c| format!("/api/v2/collections/{c}/affinity"),
            None,
        ),
        (
            "affinity drop",
            reqwest::Method::DELETE,
            |c| format!("/api/v2/collections/{c}/affinity"),
            None,
        ),
    ] {
        compare_probe(
            &mut failures,
            OWNER_VALUE,
            label,
            rest.call(
                Some(ACME),
                method.clone(),
                &path(GLOBEX_DOCS),
                payload.clone(),
            )
            .await,
            rest.call(
                Some(ACME),
                method.clone(),
                &path(MISSING_DOCS),
                payload.clone(),
            )
            .await,
            GLOBEX_DOCS,
            MISSING_DOCS,
            true,
        );
    }
    for listing in [
        "/api/v2/collections/pinning",
        "/api/v2/collections/affinity",
    ] {
        let (status, body) = rest
            .call(Some(ACME), reqwest::Method::GET, listing, None)
            .await;
        if body.contains(GLOBEX_DOCS) {
            failures.push(format!("{listing} as acme: {status} {body}"));
        }
    }
    let (status, body) = rest
        .call(Some(GLOBEX), reqwest::Method::GET, &pin(GLOBEX_DOCS), None)
        .await;
    if !body.contains("\"pinned\"") {
        failures.push(format!(
            "globex's pin changed after acme's probes: {status} {body}"
        ));
    }

    assert!(
        failures.is_empty(),
        "tenant-owned resources must be reachable only by their owner:\n  {}",
        failures.join("\n  ")
    );
}

/// The outcome of one pgwire statement as a client sees it, with `name`
/// masked: `OK`, or the server's error message.
async fn pg_outcome(client: &tokio_postgres::Client, sql: &str, name: &str) -> String {
    match client.simple_query(sql).await {
        Ok(_) => "OK".to_string(),
        Err(error) => mask(
            error
                .as_db_error()
                .map(|db| db.message().to_string())
                .unwrap_or_else(|| error.to_string())
                .as_str(),
            name,
        ),
    }
}

/// For the default tenant, another tenant's collection reads as missing — for
/// reads, writes and DDL, over pgwire and REST — and stays intact for its
/// owner.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_default_tenant_sees_other_tenants_collections_as_missing() {
    let server = start_server().await.expect("server start");
    let rest = Rest::new(server.rest_port);
    rest.create(Some(GLOBEX), GLOBEX_DOCS, DIM).await;
    rest.insert(Some(GLOBEX), GLOBEX_DOCS, GLOBEX, DIM).await;
    sleep(Duration::from_millis(300)).await;
    let mut failures: Vec<String> = Vec::new();

    // pgwire as the default tenant.
    let conn = format!(
        "host=127.0.0.1 port={} user=postgres dbname=default sslmode=disable",
        server.pg_port
    );
    let (client, connection) = tokio_postgres::connect(&conn, tokio_postgres::NoTls)
        .await
        .expect("pgwire connect");
    tokio::spawn(async move {
        let _ = connection.await;
    });
    let statements: Vec<(&str, fn(&str) -> String)> = vec![
        ("select", |t| format!("SELECT * FROM {t}")),
        ("insert", |t| {
            format!("INSERT INTO {t} (oid, tenant_id) VALUES ('probe-row', 'default')")
        }),
        ("update", |t| {
            format!("UPDATE {t} SET tenant_id = 'x' WHERE oid = 'x'")
        }),
        ("delete", |t| format!("DELETE FROM {t} WHERE oid = 'x'")),
        ("alter", |t| format!("ALTER TABLE {t} ADD COLUMN extra INT")),
        ("truncate", |t| format!("TRUNCATE TABLE {t}")),
        ("vector order by", |t| {
            format!("SELECT oid FROM {t} ORDER BY embedding <-> '[1,0,0,0]' LIMIT 1")
        }),
        ("drop if exists", |t| format!("DROP TABLE IF EXISTS {t}")),
        ("drop", |t| format!("DROP TABLE {t}")),
    ];
    for (label, sql) in &statements {
        let foreign = pg_outcome(&client, &sql(GLOBEX_DOCS), GLOBEX_DOCS).await;
        let missing = pg_outcome(&client, &sql(MISSING_DOCS), MISSING_DOCS).await;
        if foreign != missing {
            failures.push(format!(
                "pgwire {label} as default: foreign {foreign:?} vs missing {missing:?}"
            ));
        }
    }
    // TRUNCATE of a table that does not exist is an error, not a no-op.
    let truncate_missing = pg_outcome(
        &client,
        &format!("TRUNCATE TABLE {MISSING_DOCS}"),
        MISSING_DOCS,
    )
    .await;
    if truncate_missing == "OK" {
        failures.push("TRUNCATE of a missing table reported success".to_string());
    }
    // REST SQL and collection delete with no tenant header.
    for statement in ["SELECT * FROM {}", "DROP TABLE {}"] {
        let foreign = rest
            .call(
                None,
                reqwest::Method::POST,
                "/api/v2/sql",
                Some(json!({ "query": statement.replace("{}", GLOBEX_DOCS) })),
            )
            .await;
        let missing = rest
            .call(
                None,
                reqwest::Method::POST,
                "/api/v2/sql",
                Some(json!({ "query": statement.replace("{}", MISSING_DOCS) })),
            )
            .await;
        compare_probe(
            &mut failures,
            &format!("{GLOBEX}-r0"),
            &format!("REST sql `{statement}` with no tenant header"),
            foreign,
            missing,
            GLOBEX_DOCS,
            MISSING_DOCS,
            true,
        );
    }
    let delete = |c: &str| format!("/api/v2/collections/{c}");
    compare_probe(
        &mut failures,
        &format!("{GLOBEX}-r0"),
        "REST collection delete with no tenant header",
        rest.call(None, reqwest::Method::DELETE, &delete(GLOBEX_DOCS), None)
            .await,
        rest.call(None, reqwest::Method::DELETE, &delete(MISSING_DOCS), None)
            .await,
        GLOBEX_DOCS,
        MISSING_DOCS,
        true,
    );
    // A case variant of the name reads as missing too (change feed).
    let feed = |c: &str| format!("/api/v2/collections/{c}/changes?since_lsn=0");
    compare_probe(
        &mut failures,
        &format!("{GLOBEX}-r0"),
        "change feed of a case variant with no tenant header",
        rest.call(
            None,
            reqwest::Method::GET,
            &feed(&GLOBEX_DOCS.to_uppercase()),
            None,
        )
        .await,
        rest.call(
            None,
            reqwest::Method::GET,
            &feed(&MISSING_DOCS.to_uppercase()),
            None,
        )
        .await,
        &GLOBEX_DOCS.to_uppercase(),
        &MISSING_DOCS.to_uppercase(),
        true,
    );

    // The owner's collection is intact: listed, readable, and its records
    // unchanged.
    let (status, body) = rest
        .call(
            Some(GLOBEX),
            reqwest::Method::GET,
            "/api/v2/collections",
            None,
        )
        .await;
    if !body.contains(GLOBEX_DOCS) {
        failures.push(format!(
            "globex's listing after the probes: {status} {body}"
        ));
    }
    let (status, body) = rest
        .call(
            Some(GLOBEX),
            reqwest::Method::GET,
            &format!("/api/v2/collections/{GLOBEX_DOCS}"),
            None,
        )
        .await;
    if !status.is_success() {
        failures.push(format!(
            "globex's collection after the probes: {status} {body}"
        ));
    }
    let (status, body) = rest
        .call(
            Some(GLOBEX),
            reqwest::Method::POST,
            &format!("/api/v2/collections/{GLOBEX_DOCS}/records/scan"),
            Some(json!({ "limit": 100 })),
        )
        .await;
    if !body.contains(&format!("{GLOBEX}-r0")) || body.contains("probe-row") {
        failures.push(format!(
            "globex's records after the probes: {status} {body}"
        ));
    }

    // Graphs: reading a graph that was never created does not create it, and a
    // graph id with a path separator is a client error.
    let (status, body) = rest
        .call(
            Some(ACME),
            reqwest::Method::GET,
            "/api/v2/graphs/never_created/nodes/n1",
            None,
        )
        .await;
    if status != reqwest::StatusCode::NOT_FOUND {
        failures.push(format!("read of a never-created graph: {status} {body}"));
    }
    let (status, body) = rest
        .call(Some(ACME), reqwest::Method::GET, "/api/v2/graphs", None)
        .await;
    if body.contains("never_created") {
        failures.push(format!("a read created a graph: {status} {body}"));
    }
    let (status, body) = rest
        .call(
            Some(ACME),
            reqwest::Method::GET,
            "/api/v2/graphs/a%2Fb/nodes/n1",
            None,
        )
        .await;
    if status != reqwest::StatusCode::BAD_REQUEST {
        failures.push(format!("graph id with a separator: {status} {body}"));
    }

    assert!(
        failures.is_empty(),
        "the default tenant must see other tenants' collections as missing:\n  {}",
        failures.join("\n  ")
    );
}

/// Catalog entries describe a collection only when the system wrote them,
/// introspection and planning surfaces resolve within the request tenant, a
/// named tenant's delete takes effect, and every owner's data survives a
/// restart.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn catalog_entries_introspection_and_lifecycle_are_tenant_scoped() {
    let server = start_server().await.expect("server start");
    let rest_for = |server: &TestPgServer| Rest {
        http: reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .no_proxy()
            .build()
            .expect("http client"),
        base: format!("http://127.0.0.1:{}", server.rest_port),
    };
    let rest = rest_for(&server);
    let globex_id = rest.create(Some(GLOBEX), GLOBEX_DOCS, DIM).await;
    rest.insert(Some(GLOBEX), GLOBEX_DOCS, GLOBEX, DIM).await;
    let pg = |server: &TestPgServer, tenant: &'static str| {
        let conn = format!(
            "host=127.0.0.1 port={} user=postgres dbname={tenant} sslmode=disable",
            server.pg_port
        );
        async move {
            let (client, connection) = tokio_postgres::connect(&conn, tokio_postgres::NoTls)
                .await
                .expect("pgwire connect");
            tokio::spawn(async move {
                let _ = connection.await;
            });
            client
        }
    };
    let globex_pg = pg(&server, GLOBEX).await;
    for sql in [
        "CREATE TABLE gx_orders (id INT PRIMARY KEY, note TEXT)",
        "INSERT INTO gx_orders (id, note) VALUES (1, 'globex-row')",
    ] {
        globex_pg.simple_query(sql).await.expect("globex pgwire");
    }
    sleep(Duration::from_millis(300)).await;
    let mut failures: Vec<String> = Vec::new();

    // Reserved table properties are refused; nothing becomes a collection.
    for tenant in [ACME, proximadb_tenant::DEFAULT_TENANT] {
        let client = pg(&server, if tenant == ACME { ACME } else { "default" }).await;
        let sql = format!(
            "CREATE TABLE named_entry (oid TEXT PRIMARY KEY) WITH (\"asset.kind\"='collection', \
             \"asset.capability.vector\"='true', \"collection.id\"='{globex_id}', \
             \"collection.name\"='named_entry', \"vector.dimension\"='4', \"tags\"='tenant:{tenant}')"
        );
        if client.simple_query(&sql).await.is_ok() {
            failures.push(format!("reserved table properties accepted for {tenant}"));
        }
        let (status, body) = rest
            .call(
                Some(tenant),
                reqwest::Method::GET,
                "/api/v2/collections/named_entry",
                None,
            )
            .await;
        if status.is_success() {
            failures.push(format!(
                "entry readable as a collection by {tenant}: {body}"
            ));
        }
    }

    // Introspection lists only the request tenant's tables.
    let acme_pg = pg(&server, ACME).await;
    acme_pg
        .simple_query("CREATE TABLE ac_orders (id INT PRIMARY KEY)")
        .await
        .expect("acme table");
    let listed = acme_pg
        .simple_query("SELECT * FROM xcatalog.tables")
        .await
        .map(|messages| format!("{messages:?}"))
        .unwrap_or_default();
    if listed.contains("gx_orders") || !listed.contains("ac_orders") {
        failures.push(format!("xcatalog.tables as acme: {listed}"));
    }
    let (status, body) = rest
        .call(
            Some(ACME),
            reqwest::Method::GET,
            "/api/v2/catalog/table-routing",
            None,
        )
        .await;
    if body.contains("gx_orders") {
        failures.push(format!("table routing as acme: {status} {body}"));
    }
    let explain = |t: &str| json!({ "target_table": t, "source_sql": "SELECT 1" });
    compare_probe(
        &mut failures,
        "globex-row",
        "table write explain as acme",
        rest.call(
            Some(ACME),
            reqwest::Method::POST,
            "/api/v2/catalog/table-write/explain",
            Some(explain("gx_orders")),
        )
        .await,
        rest.call(
            Some(ACME),
            reqwest::Method::POST,
            "/api/v2/catalog/table-write/explain",
            Some(explain("missing_orders")),
        )
        .await,
        "gx_orders",
        "missing_orders",
        true,
    );

    // Flight schema lookup by a fully qualified name resolves within the caller.
    let mut flight = flight_client(server.flight_port).await;
    let mut schema_of = async |fqn: String| -> String {
        let descriptor =
            arrow_flight::FlightDescriptor::new_path(vec!["relational".to_string(), fqn]);
        match flight.get_schema(with_tenant(descriptor, ACME)).await {
            Ok(_) => "OK".to_string(),
            Err(status) => format!("{:?}", status.code()),
        }
    };
    let foreign = schema_of(format!("default.{GLOBEX}.default.gx_orders")).await;
    let missing = schema_of(format!("default.{GLOBEX}.default.missing_orders")).await;
    if foreign != missing || foreign == "OK" {
        failures.push(format!(
            "Flight get_schema as acme: foreign {foreign} vs missing {missing}"
        ));
    }

    // A named tenant's delete takes effect: gone, then creatable again.
    rest.create(Some(ACME), "acme_tmp", DIM).await;
    let (status, body) = rest
        .call(
            Some(ACME),
            reqwest::Method::DELETE,
            "/api/v2/collections/acme_tmp",
            None,
        )
        .await;
    if !status.is_success() {
        failures.push(format!("acme delete: {status} {body}"));
    }
    let (status, body) = rest
        .call(
            Some(ACME),
            reqwest::Method::GET,
            "/api/v2/collections/acme_tmp",
            None,
        )
        .await;
    if status != reqwest::StatusCode::NOT_FOUND {
        failures.push(format!("acme collection after delete: {status} {body}"));
    }
    let (status, body) = rest
        .call(
            Some(ACME),
            reqwest::Method::POST,
            "/api/v2/collections",
            Some(json!({
                "name": "acme_tmp", "dimension": DIM, "engine": "sst",
                "distance_metric": "cosine", "enable_proxima_record": false,
            })),
        )
        .await;
    if !status.is_success() {
        failures.push(format!("acme re-create after delete: {status} {body}"));
    }

    // Owners' data survives a restart.
    drop(globex_pg);
    drop(acme_pg);
    let server = restart(server).await.expect("restart");
    let rest = rest_for(&server);
    let (status, body) = rest
        .call(
            Some(GLOBEX),
            reqwest::Method::POST,
            &format!("/api/v2/collections/{GLOBEX_DOCS}/records/scan"),
            Some(json!({ "limit": 100 })),
        )
        .await;
    if !status.is_success() || !body.contains(&format!("{GLOBEX}-r0")) {
        failures.push(format!("globex's records after restart: {status} {body}"));
    }
    let globex_pg = pg(&server, GLOBEX).await;
    let rows = globex_pg
        .simple_query("SELECT note FROM gx_orders")
        .await
        .map(|messages| format!("{messages:?}"))
        .unwrap_or_else(|error| format!("error: {error}"));
    if !rows.contains("globex-row") {
        failures.push(format!("globex's table after restart: {rows}"));
    }

    assert!(
        failures.is_empty(),
        "catalog entries, introspection and lifecycle must be tenant-scoped:\n  {}",
        failures.join("\n  ")
    );
}

/// The Iceberg REST catalog lists and resolves only the request tenant's
/// namespaces and tables (another tenant's read like missing ones) and never
/// drops a collection's entry; table properties set by ALTER cannot be
/// reserved keys; TRUNCATE empties the tenant's own table; a named tenant
/// reaches its own collection over SQL; and a default-tenant table keeps its
/// columns and rows across a restart.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn iceberg_catalog_alter_truncate_and_restart_are_tenant_scoped() {
    if run_fixture_process("iceberg_catalog_alter_truncate_and_restart_are_tenant_scoped") {
        return;
    }
    let server = start_server().await.expect("server start");
    let rest_for = |server: &TestPgServer| Rest {
        http: reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .no_proxy()
            .build()
            .expect("http client"),
        base: format!("http://127.0.0.1:{}", server.rest_port),
    };
    let rest = rest_for(&server);
    rest.create(Some(GLOBEX), GLOBEX_DOCS, DIM).await;
    rest.insert(Some(GLOBEX), GLOBEX_DOCS, GLOBEX, DIM).await;
    let pg = |server: &TestPgServer, database: &'static str| {
        let conn = format!(
            "host=127.0.0.1 port={} user=postgres dbname={database} sslmode=disable",
            server.pg_port
        );
        async move {
            let (client, connection) = tokio_postgres::connect(&conn, tokio_postgres::NoTls)
                .await
                .expect("pgwire connect");
            tokio::spawn(async move {
                let _ = connection.await;
            });
            client
        }
    };
    let globex_pg = pg(&server, GLOBEX).await;
    for sql in [
        "CREATE TABLE gx_orders (id INT PRIMARY KEY, note TEXT)",
        "INSERT INTO gx_orders (id, note) VALUES (1, 'globex-row')",
    ] {
        globex_pg.simple_query(sql).await.expect("globex pgwire");
    }
    sleep(Duration::from_millis(300)).await;
    let mut failures: Vec<String> = Vec::new();

    // --- Iceberg REST catalog as acme.
    let ice = "/iceberg/v1/namespaces";
    for (method, suffix, expected) in [
        (
            reqwest::Method::GET,
            "?parent=missing_ns",
            "NoSuchNamespaceException",
        ),
        (
            reqwest::Method::GET,
            "/missing_ns",
            "NoSuchNamespaceException",
        ),
        (
            reqwest::Method::DELETE,
            "/missing_ns",
            "NoSuchNamespaceException",
        ),
        (
            reqwest::Method::GET,
            "/default/tables/missing_table",
            "NoSuchTableException",
        ),
    ] {
        let (status, body) = rest
            .call(Some(ACME), method, &format!("{ice}{suffix}"), None)
            .await;
        let wire: serde_json::Value = serde_json::from_str(&body).expect("Iceberg error envelope");
        assert_eq!(status, reqwest::StatusCode::NOT_FOUND, "{body}");
        assert_eq!(wire["error"]["code"], 404, "{body}");
        assert_eq!(wire["error"]["type"], expected, "{body}");
    }

    let (status, body) = rest.call(Some(ACME), reqwest::Method::GET, ice, None).await;
    if body.contains(GLOBEX) {
        failures.push(format!("iceberg namespaces as acme: {status} {body}"));
    }
    for (label, method, foreign, missing) in [
        (
            "list tables",
            reqwest::Method::GET,
            format!("{ice}/{GLOBEX}%1Fdefault/tables"),
            format!("{ice}/nosuchns%1Fdefault/tables"),
        ),
        (
            "load table",
            reqwest::Method::GET,
            format!("{ice}/{GLOBEX}%1Fdefault/tables/gx_orders"),
            format!("{ice}/{GLOBEX}%1Fdefault/tables/missing_orders"),
        ),
        (
            "load collection entry",
            reqwest::Method::GET,
            format!("{ice}/default/tables/{GLOBEX_DOCS}"),
            format!("{ice}/default/tables/{MISSING_DOCS}"),
        ),
        (
            "drop table",
            reqwest::Method::DELETE,
            format!("{ice}/{GLOBEX}%1Fdefault/tables/gx_orders"),
            format!("{ice}/{GLOBEX}%1Fdefault/tables/missing_orders"),
        ),
        (
            "drop collection entry",
            reqwest::Method::DELETE,
            format!("{ice}/default/tables/{GLOBEX_DOCS}"),
            format!("{ice}/default/tables/{MISSING_DOCS}"),
        ),
    ] {
        let foreign_seen = rest.call(Some(ACME), method.clone(), &foreign, None).await;
        let missing_seen = rest.call(Some(ACME), method.clone(), &missing, None).await;
        if foreign_seen.0 != missing_seen.0 || foreign_seen.0.is_success() {
            failures.push(format!(
                "iceberg {label} as acme: foreign {} {} vs missing {} {}",
                foreign_seen.0, foreign_seen.1, missing_seen.0, missing_seen.1
            ));
        }
        if foreign_seen.1.contains("globex-row") || foreign_seen.1.contains("tenant:") {
            failures.push(format!(
                "iceberg {label} as acme exposed: {}",
                foreign_seen.1
            ));
        }
    }
    // The owner cannot drop its collection's entry through this API either.
    let (status, body) = rest
        .call(
            Some(GLOBEX),
            reqwest::Method::DELETE,
            &format!("{ice}/default/tables/{GLOBEX_DOCS}"),
            None,
        )
        .await;
    if status.is_success() {
        failures.push(format!(
            "iceberg dropped a collection entry: {status} {body}"
        ));
    }
    let (status, body) = rest
        .call(
            Some(GLOBEX),
            reqwest::Method::GET,
            &format!("/api/v2/collections/{GLOBEX_DOCS}"),
            None,
        )
        .await;
    if !status.is_success() {
        failures.push(format!(
            "globex collection after iceberg probes: {status} {body}"
        ));
    }
    let rows = globex_pg
        .simple_query("SELECT note FROM gx_orders")
        .await
        .map(|messages| format!("{messages:?}"))
        .unwrap_or_else(|error| format!("error: {error}"));
    if !rows.contains("globex-row") {
        failures.push(format!("globex table after iceberg probes: {rows}"));
    }

    // --- ALTER TABLE cannot set reserved table properties, quoted or not.
    let default_pg = pg(&server, "default").await;
    for sql in [
        "CREATE TABLE orders_d (id BIGINT PRIMARY KEY, note VARCHAR)",
        "INSERT INTO orders_d (id, note) VALUES (1, 'first'), (2, 'second')",
    ] {
        default_pg.simple_query(sql).await.expect("default pgwire");
    }
    for option in [
        "owner = 'x'",
        "\"Tags\" = 'x'",
        "\"collection.id\" = '1'",
        "OWNER = 'x'",
    ] {
        if default_pg
            .simple_query(&format!("ALTER TABLE orders_d SET ({option})"))
            .await
            .is_ok()
        {
            failures.push(format!("ALTER TABLE SET ({option}) accepted"));
        }
    }
    if let Err(error) = default_pg
        .simple_query("ALTER TABLE orders_d SET (custom_option = 'x')")
        .await
    {
        failures.push(format!("ALTER TABLE SET of an ordinary option: {error}"));
    }

    // --- TRUNCATE empties the tenant's own table.
    let acme_pg = pg(&server, ACME).await;
    for sql in [
        "CREATE TABLE ac_trunc (id INT PRIMARY KEY)",
        "INSERT INTO ac_trunc (id) VALUES (1), (2)",
    ] {
        acme_pg.simple_query(sql).await.expect("acme pgwire");
    }
    match acme_pg.simple_query("TRUNCATE TABLE ac_trunc").await {
        Ok(_) => {
            let rows = acme_pg
                .simple_query("SELECT id FROM ac_trunc")
                .await
                .map(|messages| {
                    messages
                        .iter()
                        .filter(|m| matches!(m, tokio_postgres::SimpleQueryMessage::Row(_)))
                        .count()
                })
                .unwrap_or(usize::MAX);
            if rows != 0 {
                failures.push(format!("TRUNCATE left {rows} row(s)"));
            }
        }
        Err(error) => failures.push(format!("TRUNCATE of own table failed: {error}")),
    }

    // --- A named tenant reaches its own collection over SQL; others cannot.
    rest.create(Some(ACME), "acme_vec", DIM).await;
    rest.insert(Some(ACME), "acme_vec", ACME, DIM).await;
    sleep(Duration::from_millis(300)).await;
    if let Err(error) = acme_pg.simple_query("SELECT oid FROM acme_vec").await {
        failures.push(format!("acme SQL on its own collection: {error}"));
    }
    let foreign = pg_outcome(&globex_pg, "SELECT oid FROM acme_vec", "acme_vec").await;
    let missing = pg_outcome(&globex_pg, "SELECT oid FROM missing_vec", "missing_vec").await;
    if foreign != missing {
        failures.push(format!(
            "globex SQL on acme's collection: {foreign:?} vs missing {missing:?}"
        ));
    }

    // --- A default-tenant table keeps its columns and rows across a restart.
    drop(globex_pg);
    drop(acme_pg);
    drop(default_pg);
    let server = restart(server).await.expect("restart");
    let default_pg = pg(&server, "default").await;
    let rows = default_pg
        .simple_query("SELECT id, note FROM orders_d")
        .await
        .map(|messages| format!("{messages:?}"))
        .unwrap_or_else(|error| format!("error: {error}"));
    if !rows.contains("first") || !rows.contains("second") {
        failures.push(format!("default-tenant table after restart: {rows}"));
    }
    let rest = rest_for(&server);
    let (status, body) = rest
        .call(
            Some(GLOBEX),
            reqwest::Method::GET,
            &format!("/api/v2/collections/{GLOBEX_DOCS}"),
            None,
        )
        .await;
    if !status.is_success() {
        failures.push(format!("globex collection after restart: {status} {body}"));
    }

    assert!(
        failures.is_empty(),
        "iceberg catalog, ALTER, TRUNCATE and restart must be tenant-scoped:\n  {}",
        failures.join("\n  ")
    );
}

/// Statistics diagnostics, observability namespaces, prepared statements,
/// shared Iceberg namespace properties and graph branch merges are each
/// reachable only within the request tenant.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn diagnostics_observability_and_prepared_statements_are_tenant_scoped() {
    const VALUE: &str = "owner-column-value";
    let server = start_server().await.expect("server start");
    let rest = Rest::new(server.rest_port);
    let globex_id = rest.create(Some(GLOBEX), GLOBEX_DOCS, DIM).await;
    rest.insert(Some(GLOBEX), GLOBEX_DOCS, GLOBEX, DIM).await;
    let conn = format!(
        "host=127.0.0.1 port={} user=postgres dbname={GLOBEX} sslmode=disable",
        server.pg_port
    );
    let (globex_pg, connection) = tokio_postgres::connect(&conn, tokio_postgres::NoTls)
        .await
        .expect("pgwire connect");
    tokio::spawn(async move {
        let _ = connection.await;
    });
    for sql in [
        "CREATE TABLE gx_orders (id INT PRIMARY KEY, note TEXT)".to_string(),
        format!("INSERT INTO gx_orders (id, note) VALUES (1, '{VALUE}'), (2, '{VALUE}-2')"),
        "ALTER TABLE gx_orders MATERIALIZE".to_string(),
    ] {
        globex_pg.simple_query(&sql).await.expect("globex pgwire");
    }
    sleep(Duration::from_millis(300)).await;
    let mut failures: Vec<String> = Vec::new();

    // --- Statistics diagnostics: foreign (by name or id) reads as missing.
    let stats = |c: &str| format!("/api/v2/_diagnostics/collections/{c}/statistics");
    for (label, foreign, missing) in [
        (
            "by table name",
            "gx_orders".to_string(),
            "missing_orders".to_string(),
        ),
        (
            "by collection name",
            GLOBEX_DOCS.to_string(),
            MISSING_DOCS.to_string(),
        ),
        (
            "by collection id",
            globex_id.clone(),
            MISSING_OBJECT_ID.to_string(),
        ),
    ] {
        for tenant in [Some(ACME), None] {
            compare_probe(
                &mut failures,
                VALUE,
                &format!("statistics {label} as {tenant:?}"),
                rest.call(tenant, reqwest::Method::GET, &stats(&foreign), None)
                    .await,
                rest.call(tenant, reqwest::Method::GET, &stats(&missing), None)
                    .await,
                &foreign,
                &missing,
                true,
            );
        }
    }
    let (status, body) = rest
        .call(
            Some(GLOBEX),
            reqwest::Method::GET,
            &stats(GLOBEX_DOCS),
            None,
        )
        .await;
    if !status.is_success() {
        failures.push(format!("statistics as owner: {status} {body}"));
    }

    // --- Observability namespaces.
    let obs = "/api/v2/observability/namespaces";
    let (status, body) = rest
        .call(
            Some(GLOBEX),
            reqwest::Method::POST,
            obs,
            Some(json!({ "name": "gx_logs" })),
        )
        .await;
    assert!(status.is_success(), "globex namespace: {status} {body}");
    let log = |message: &str| json!({ "message": message, "severity": "info" });
    let (status, body) = rest
        .call(
            Some(GLOBEX),
            reqwest::Method::POST,
            &format!("{obs}/gx_logs/logs"),
            Some(log(VALUE)),
        )
        .await;
    assert!(status.is_success(), "globex log: {status} {body}");
    let search = json!({ "limit": 100 });
    compare_probe(
        &mut failures,
        VALUE,
        "observability log search as acme",
        rest.call(
            Some(ACME),
            reqwest::Method::POST,
            &format!("{obs}/gx_logs/logs/search"),
            Some(search.clone()),
        )
        .await,
        rest.call(
            Some(ACME),
            reqwest::Method::POST,
            &format!("{obs}/missing_logs/logs/search"),
            Some(search.clone()),
        )
        .await,
        "gx_logs",
        "missing_logs",
        false,
    );
    let _ = rest
        .call(
            Some(ACME),
            reqwest::Method::POST,
            &format!("{obs}/gx_logs/logs"),
            Some(log("acme-line")),
        )
        .await;
    let (status, body) = rest
        .call(
            Some(GLOBEX),
            reqwest::Method::POST,
            &format!("{obs}/gx_logs/logs/search"),
            Some(search.clone()),
        )
        .await;
    if !status.is_success() || !body.contains(VALUE) || body.contains("acme-line") {
        failures.push(format!(
            "globex namespace after acme probes: {status} {body}"
        ));
    }

    // --- Prepared statements belong to the tenant that prepared them.
    let (status, body) = rest
        .call(
            Some(GLOBEX),
            reqwest::Method::POST,
            "/api/v2/unified/prepare",
            Some(json!({ "query": format!("SELECT * FROM {GLOBEX_DOCS}") })),
        )
        .await;
    assert!(status.is_success(), "globex prepare: {status} {body}");
    let statement_id = serde_json::from_str::<Value>(&body).expect("prepare json")["statement_id"]
        .as_str()
        .expect("statement id")
        .to_string();
    for (label, method, path) in [
        (
            "execute",
            reqwest::Method::POST,
            format!("/api/v2/unified/execute/{statement_id}"),
        ),
        (
            "delete",
            reqwest::Method::DELETE,
            format!("/api/v2/unified/prepared/{statement_id}"),
        ),
    ] {
        let body = (method == reqwest::Method::POST).then(|| json!({}));
        let foreign = rest
            .call(Some(ACME), method.clone(), &path, body.clone())
            .await;
        let missing_path = path.replace(&statement_id, "stmt_missing");
        let missing = rest
            .call(Some(ACME), method.clone(), &missing_path, body)
            .await;
        if foreign.0 != missing.0 || foreign.0.is_success() {
            failures.push(format!(
                "prepared {label} as acme: {} {} vs missing {} {}",
                foreign.0, foreign.1, missing.0, missing.1
            ));
        }
    }
    let (status, body) = rest
        .call(
            Some(ACME),
            reqwest::Method::POST,
            "/api/v2/unified/prepared/stats",
            Some(json!({ "statement_ids": [] })),
        )
        .await;
    if body.contains("\"cached_statements\":1") {
        failures.push(format!(
            "prepared stats as acme count globex's: {status} {body}"
        ));
    }
    let (status, body) = rest
        .call(
            Some(GLOBEX),
            reqwest::Method::POST,
            &format!("/api/v2/unified/execute/{statement_id}"),
            Some(json!({})),
        )
        .await;
    if status == reqwest::StatusCode::NOT_FOUND || body.contains("not found") {
        failures.push(format!(
            "globex statement after acme probes: {status} {body}"
        ));
    }

    // --- Iceberg namespace properties on a namespace shared with other tenants.
    rest.create(Some(ACME), "acme_shared_ns", DIM).await;
    let (status, body) = rest
        .call(
            None,
            reqwest::Method::POST,
            "/iceberg/v1/namespaces/default/properties",
            Some(json!({ "updates": { "k": "v" }, "removals": [] })),
        )
        .await;
    if status.is_success() {
        failures.push(format!(
            "default tenant changed a shared namespace's properties: {status} {body}"
        ));
    }

    // --- Graph branch merge resolves the collection within the tenant.
    let merge = |c: &str| format!("/api/v2/collections/{c}/branches/b/merge");
    compare_probe(
        &mut failures,
        VALUE,
        "graph branch merge as acme",
        rest.call(
            Some(ACME),
            reqwest::Method::POST,
            &merge(GLOBEX_DOCS),
            Some(json!({ "target_branch": "main", "dry_run": true, "tenant_id": GLOBEX })),
        )
        .await,
        rest.call(
            Some(ACME),
            reqwest::Method::POST,
            &merge(MISSING_DOCS),
            Some(json!({ "target_branch": "main", "dry_run": true, "tenant_id": GLOBEX })),
        )
        .await,
        GLOBEX_DOCS,
        MISSING_DOCS,
        true,
    );

    assert!(
        failures.is_empty(),
        "diagnostics, observability and prepared statements must be tenant-scoped:\n  {}",
        failures.join("\n  ")
    );
}

/// TD-COMPACT-15: the Flight `compact_collection` payload carries full
/// provenance (segment counts, stop reason, measured bytes/duration) and
/// accepts the per-request `target_segments` override — the contract the
/// bench harness records verbatim into result.json.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn flight_compact_collection_payload_carries_provenance() {
    let server = start_server().await.expect("server start");
    let rest = Rest::new(server.rest_port);
    let name = "acme_compact_provenance";
    rest.create(Some(ACME), &name, DIM).await;

    let mut flight = flight_client(server.flight_port).await;

    // Four insert+flush rounds stay UNDER the L0 count threshold (5): the
    // fixture deterministically holds 4 segments when FULL runs.
    for round in 0..4 {
        rest.insert(Some(ACME), &name, &format!("r{round}"), DIM)
            .await;
        let flush = arrow_flight::Action {
            r#type: "flush_collection".to_string(),
            body: serde_json::to_vec(&json!({ "collection_id": name }))
                .expect("flush body")
                .into(),
        };
        let outcome = flight.do_action(with_tenant(flush, ACME)).await;
        assert!(outcome.is_ok(), "flush round {round}: {outcome:?}");
    }

    let compact = arrow_flight::Action {
        r#type: "compact_collection".to_string(),
        body: serde_json::to_vec(&json!({
            "collection_id": name, "full": true, "target_segments": 2
        }))
        .expect("compact body")
        .into(),
    };
    let stream = flight
        .do_action(with_tenant(compact, ACME))
        .await
        .expect("compact action");
    let results: Vec<_> = stream
        .into_inner()
        .try_collect()
        .await
        .expect("compact result stream");
    assert_eq!(results.len(), 1, "one result body");
    let payload: Value = serde_json::from_slice(&results[0].body).expect("compact payload json");
    assert_eq!(payload["success"], json!(true), "payload: {payload}");
    assert_eq!(payload["operation"], json!("compact"));
    assert_eq!(payload["full"], json!(true));
    let before = payload["segments_before"]
        .as_u64()
        .expect("segments_before");
    let after = payload["segments_after"].as_u64().expect("segments_after");
    assert!(
        before >= 3,
        "multi-segment fixture, got {before}: {payload}"
    );
    // 2, not 1: the config default is 1, so only a NON-default target
    // proves the per-request override reaches the engine, and only a stop
    // above 1 exercises the follow-up floor end to end (#2418 review round
    // 14). The 4-segment fixture must land on exactly 2, not 1.
    assert_eq!(
        after, 2,
        "target_segments=2 must stop at exactly two: {payload}"
    );
    assert_eq!(payload["reached_target"], json!(true));
    assert!(
        payload["stop_reason"].is_null(),
        "no stop reason when the target is met: {payload}"
    );
    assert!(
        payload["bytes_read"].as_u64().unwrap_or(0) > 0,
        "measured bytes_read: {payload}"
    );
    assert!(
        payload["bytes_written"].as_u64().unwrap_or(0) > 0,
        "measured bytes_written: {payload}"
    );
    // Presence, not magnitude (whole-millisecond truncation).
    assert!(
        payload["duration_ms"].is_u64(),
        "duration_ms reported: {payload}"
    );
}

/// Names and ids must reach the same job registry entry and Flight storage
/// target even while another tenant holds a collection of the same name.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn scoped_discovery_and_flight() -> anyhow::Result<()> {
    if run_fixture_process("scoped_discovery_and_flight") {
        return Ok(());
    }
    use arrow_array::{ArrayRef, FixedSizeListArray, RecordBatch, StringArray, types::Float32Type};
    use reqwest::{Method, StatusCode};
    use std::sync::Arc;

    let server = start_server().await?;
    let rest = Rest {
        http: reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(15))
            .build()?,
        base: format!("http://127.0.0.1:{}", server.rest_port),
    };
    let name = "shared_orders";
    let id = rest.create(Some(ACME), name, DIM).await;
    let sibling = rest.create(Some(GLOBEX), name, DIM).await;
    assert_ne!(id, sibling);

    let jobs = format!("/api/v2/collections/{name}/discovery-jobs");
    let (status, body) = rest
        .call(
            Some(ACME),
            Method::POST,
            &jobs,
            Some(json!({"kind":"re_embed"})),
        )
        .await;
    assert!(status.is_success(), "{body}");
    let job: Value = serde_json::from_str(&body)?;
    assert_eq!(job["job"]["collection_id"], id);
    let job_id = job["job"]["job_id"].as_str().expect("job id");
    for (tenant, count) in [(ACME, 1), (GLOBEX, 0)] {
        let (status, body) = rest.call(Some(tenant), Method::GET, &jobs, None).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let list: Value = serde_json::from_str(&body)?;
        assert_eq!(list["jobs"].as_array().unwrap().len(), count, "{body}");
    }
    let (status, body) = rest
        .call(Some(GLOBEX), Method::GET, &format!("{jobs}/{job_id}"), None)
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    let by_id = format!("/api/v2/collections/{id}/discovery-jobs/{job_id}");
    let (status, body) = rest.call(Some(ACME), Method::GET, &by_id, None).await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let channel = tonic::transport::Endpoint::from_shared(format!(
        "http://127.0.0.1:{}",
        server.flight_port
    ))?
    .connect()
    .await?;
    let mut flight = FlightServiceClient::new(channel);
    let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        [Some(vector().into_iter().map(Some))],
        DIM as i32,
    );
    let batch = RecordBatch::try_from_iter([
        ("id", Arc::new(StringArray::from(vec!["row"])) as ArrayRef),
        ("vector", Arc::new(vectors) as ArrayRef),
    ])?;
    let mut frames = arrow_flight::utils::batches_to_flight_data(&batch.schema(), [&batch])?;
    frames[0].flight_descriptor = Some(arrow_flight::FlightDescriptor::new_cmd(
        serde_json::to_vec(&json!({"collection_id": name, "trigger_compaction": true}))?,
    ));
    let put = flight
        .do_put(with_tenant(futures::stream::iter(frames), ACME))
        .await?;
    assert!(put.into_inner().message().await?.is_some());

    // Stage a valid IPC file in the directory the Flight exporter uses.
    let dir = server.data_dir().join(&id).join("data");
    std::fs::create_dir_all(&dir)?;
    let file = dir.join("sample.arrow");
    let mut writer =
        arrow_ipc::writer::FileWriter::try_new(std::fs::File::create(&file)?, &batch.schema())?;
    writer.write(&batch)?;
    writer.finish()?;
    for (tenant, target) in [(ACME, name), (GLOBEX, name), (GLOBEX, id.as_str())] {
        let ticket = Ticket::new(serde_json::to_vec(&json!({
            "type": "arrow_file", "collection_id": target, "file_path": file
        }))?);
        let response = flight.do_get(with_tenant(ticket, tenant)).await;
        if tenant == ACME {
            assert!(response?.into_inner().message().await?.is_some());
        } else {
            assert_eq!(response.unwrap_err().code(), tonic::Code::NotFound);
        }
    }
    Ok(())
}

/// A namespace of logs that is not in the caller's tenant is not found, not a server error.
/// Red until TD-OBSSTORE-2 is fixed: `LOGS` answers 500 there today.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "TD-OBSSTORE-2: LOGS answers 500 for a namespace that does not exist"]
async fn a_namespace_of_logs_that_is_not_the_callers_is_not_found() {
    let server = start_server().await.expect("server start");
    let rest = Rest::new(server.rest_port);
    for query in [
        "SELECT * FROM LOGS('no_such_ns')",
        "SELECT * FROM LOGS('globex/no_such_ns')",
    ] {
        let (status, body) = rest
            .call(
                Some(ACME),
                reqwest::Method::POST,
                "/api/v2/query",
                Some(json!({ "query": query, "language": "federated" })),
            )
            .await;
        assert_eq!(status, 404, "{query}: {body}");
    }
}

/// The SQL table functions (`DOCUMENT_QUERY`, `GRAPH_QUERY`, `LOGS`,
/// `METRICS`, `documents`), the AQL log source and a gRPC graph query that
/// names no graph read the caller's own resources: the owner is served, and
/// another tenant gets nothing — by the plain name, by the owner's storage key,
/// or by naming nothing at all.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn table_functions_read_only_the_request_tenants_resources() {
    use pv2::proxima_graph_service_client::ProximaGraphServiceClient;

    let server = start_server().await.expect("server start");
    let rest = Rest::new(server.rest_port);
    let secret = |tenant: Option<&str>| format!("secret-of-{}", tenant.unwrap_or("default"));
    let owners = [Some(GLOBEX), None];
    for owner in owners {
        let value = secret(owner);
        for (path, body) in [
            (
                "/api/v2/document-collections/tf_docs/documents",
                json!({ "id": "d1", "document": { "value": value } }),
            ),
            ("/api/v2/graphs", json!({ "graph_id": "tf_graph" })),
            (
                "/api/v2/graphs/tf_graph/nodes",
                json!({ "node": { "id": "n1", "labels": ["L"], "properties": { "value": value } } }),
            ),
            (
                "/api/v2/observability/namespaces",
                json!({ "name": "tf_ns" }),
            ),
            (
                "/api/v2/observability/namespaces/tf_ns/logs",
                json!({ "message": value, "severity": "info" }),
            ),
            (
                "/api/v2/observability/namespaces",
                json!({ "name": "observability" }),
            ),
            (
                "/api/v2/observability/namespaces/observability/logs",
                json!({ "message": value, "severity": "info" }),
            ),
        ] {
            let (status, body) = rest
                .call(owner, reqwest::Method::POST, path, Some(body))
                .await;
            assert!(
                status.is_success(),
                "seed {owner:?} {path}: {status} {body}"
            );
        }
    }

    let mut telemetry = Vec::new();
    let mut failures: Vec<String> = Vec::new();
    let mut check = |label: String, reader: Option<&str>, owns: bool, seen: String| {
        for owner in owners {
            let expected = owns && owner == reader;
            if seen.contains(&secret(owner)) != expected {
                failures.push(format!(
                    "{label} as {reader:?}: {owner:?}'s value expected={expected}: {seen}"
                ));
            }
        }
    };

    let sql = [
        ("SELECT * FROM DOCUMENT_QUERY('tf_docs', '1=1')", true),
        (
            "SELECT * FROM DOCUMENT_QUERY('globex/tf_docs', '1=1')",
            false,
        ),
        ("SELECT * FROM GRAPH_QUERY('MATCH (n) RETURN n')", true),
        ("SELECT * FROM GRAPH_QUERY('MATCH (n:L) RETURN n')", true),
        // Outside the supported subset: served by the label/all-nodes fallback.
        (
            "SELECT * FROM GRAPH_QUERY('MATCH (n:L)-->(m) RETURN n')",
            true,
        ),
        (
            "SELECT * FROM GRAPH_QUERY('MATCH (n) FROM tf_graph RETURN n')",
            true,
        ),
        // REST and the query stack share one store of logs (TD-OBSSTORE-1):
        // the owner reads the line it logged over REST. A storage key names
        // no namespace of the reader's tenant.
        ("SELECT * FROM LOGS('tf_ns')", true),
        ("SELECT * FROM LOGS('globex/tf_ns')", false),
        ("SELECT * FROM LOGS('default/tf_ns')", false),
    ];
    for reader in [Some(ACME), Some(GLOBEX), None] {
        for (query, owns) in sql {
            for (route, body) in [
                ("/api/v2/unified/federated", json!({ "query": query })),
                (
                    "/api/v2/query",
                    json!({ "query": query, "language": "federated" }),
                ),
            ] {
                let (status, body) = rest
                    .call(reader, reqwest::Method::POST, route, Some(body))
                    .await;
                check(
                    format!("{route} {query}"),
                    reader,
                    owns,
                    format!("{status} {body}"),
                );
            }
        }

        // The AQL log source reads the namespace of its own name: the owner's
        // line, and nothing for a reader that owns nothing.
        for (namespace, owns) in [("observability", true)] {
            let (status, body) = rest
                .call(
                    reader,
                    reqwest::Method::POST,
                    "/api/v2/aql/execute",
                    Some(json!({ "query": {
                        "find": { "projections": [] },
                        "from": { "Source": { "name": namespace, "alias": null } },
                        "where_clause": { "predicate": null }
                    } })),
                )
                .await;
            check(
                format!("AQL logs {namespace}"),
                reader,
                owns,
                format!("{status} {body}"),
            );
        }

        // The server's own query telemetry belongs to no tenant.
        let (status, body) = rest
            .call(
                reader,
                reqwest::Method::POST,
                "/api/v2/unified/federated",
                Some(json!({ "query": "SELECT * FROM METRICS('_proximadb_query')" })),
            )
            .await;
        telemetry.push((reader, status, body));

        let mut graph =
            ProximaGraphServiceClient::connect(format!("http://127.0.0.1:{}", server.grpc_port))
                .await
                .expect("grpc connect");
        // `documents(...)` over pgwire, joined to a materialized table.
        let (pg, connection) = tokio_postgres::connect(
            &format!(
                "host=127.0.0.1 port={} user=postgres dbname={} sslmode=disable",
                server.pg_port,
                reader.unwrap_or("default")
            ),
            tokio_postgres::NoTls,
        )
        .await
        .expect("pgwire connect");
        tokio::spawn(async move {
            let _ = connection.await;
        });
        let table = format!("tf_m_{}", reader.unwrap_or("default"));
        for sql in [
            format!("CREATE TABLE {table} (id INT PRIMARY KEY)"),
            format!("INSERT INTO {table} (id) VALUES (1)"),
            format!("ALTER TABLE {table} MATERIALIZE"),
        ] {
            pg.simple_query(&sql).await.expect("pgwire fixture");
        }
        for (name, owns) in [("tf_docs", true), ("globex/tf_docs", false)] {
            let sql = format!("SELECT d.* FROM {table} JOIN documents('{name}') d ON true");
            let seen = match pg.simple_query(&sql).await {
                Ok(rows) => format!("{rows:?}"),
                Err(error) => format!("{error}: {:?}", error.as_db_error()),
            };
            check(format!("pgwire documents('{name}')"), reader, owns, seen);
        }

        for (query, owns) in [
            ("MATCH (n:L) RETURN n", true),
            ("MATCH (n:L) FROM tf_graph RETURN n", true),
        ] {
            let message = pv2::ExecuteGraphQueryRequest {
                graph_id: String::new(),
                query: query.to_string(),
                ..Default::default()
            };
            let request = match reader {
                Some(tenant) => with_tenant(message, tenant),
                None => tonic::Request::new(message),
            };
            let seen = format!("{:?}", graph.execute_query(request).await);
            check(format!("gRPC {query}"), reader, owns, seen);
        }
        // Not a graph name. The federated function falls back to the caller's
        // own graph, so only a reader without one shows that nothing leaks.
        if reader == Some(ACME) {
            let query = "SELECT * FROM GRAPH_QUERY('MATCH (n:L) FROM globex/tf_graph RETURN n')";
            let (status, body) = rest
                .call(
                    reader,
                    reqwest::Method::POST,
                    "/api/v2/unified/federated",
                    Some(json!({ "query": query })),
                )
                .await;
            check(query.to_string(), reader, false, format!("{status} {body}"));
        }
    }
    for (reader, status, body) in telemetry {
        if status.is_success() {
            failures.push(format!("server telemetry as {reader:?}: {status} {body}"));
        }
    }
    assert!(failures.is_empty(), "\n  {}", failures.join("\n  "));
}
