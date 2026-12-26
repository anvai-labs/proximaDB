//! End-to-end fp16 collection validation through the **real network
//! server**, not the in-process embedded shortcut.
//!
//! Boots the shared in-process server (`tests/common/pg_server.rs`) with
//! random free ports, waits for it to be ready, then exercises:
//!
//! 1. **REST v2** `POST /api/v2/collections` with
//!    `canonical_embedding_precision: "fp16"`, then
//!    `GET /api/v2/collections/{name}` to verify the field round-trips
//! 2. **REST** `GET /metrics/prometheus` to scrape the
//!    `proximadb_embedding_ingested_bytes_total` family — the
//!    actual content the production endpoint emits
//! 3. **REST v2** record batch ingest into an fp16 collection, then the
//!    ingested-bytes series found by the collection's name and tenant
//!
//! What this proves over the in-process embedded test:
//! - Axum router actually serves `/api/v2/collections` with the new field
//! - serde-json round-trip of `EmbeddingPrecision` (kebab-case enum) works
//! - Prometheus exporter responds on the real TCP port
//!
//! gRPC has no surface for this field: the v1 `CollectionService` that
//! carried `canonical_embedding_precision` is not registered by the server,
//! and the v2 proto has no collection service. (A test that called the v1
//! RPC used to sit here; it failed at the call, not at the property.)
//!
//! What this doesn't yet cover (separate tests in this file or
//! follow-ups):
//! - pgwire SQL DDL (needs grammar extension)
//! - AQL / UQL (need their own DDL surfaces)
//! - Arrow Flight DoPut (needs the schema-with-precision setup)
//! - Flush + recovery (the ingest loop here asserts the metric after the
//!   write; `fp16_canonical_bytes_metric_e2e` in the embedded crate covers
//!   it through the flush)

use std::time::Duration;

#[path = "common/metrics_scrape.rs"]
mod metrics_scrape;
#[path = "common/pg_server.rs"]
mod pg_server;

use metrics_scrape::{INGESTED_BYTES, samples};
use pg_server::TestPgServer;

/// The shared in-process server with this file's env gate set before it boots.
async fn start_server() -> anyhow::Result<TestPgServer> {
    // Enable WAL schema v2 BEFORE anything touches the cached
    // EmbeddingPrecisionConfig — the v1 EmbeddingCell serializer
    // hard-refuses non-Fp32 records (INT-2.5b step 2 Q1). Without
    // this, REST inserts into a fp16 collection silently fail at
    // WAL flush and the per-precision metric stays empty.
    // SAFETY: set before any threads inspect the OnceLock-backed
    // cache. Each `tests/*.rs` file compiles as its own binary so
    // the env var is isolated.
    unsafe {
        std::env::set_var("PROXIMADB_EMBED_PRECISION_SCHEMA_V2", "true");
    }
    TestPgServer::start().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rest_create_fp16_collection_round_trips_canonical_precision() {
    let server = start_server().await.expect("server start");
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .no_proxy()
        .build()
        .unwrap();

    let collection_name = format!(
        "rest_fp16_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );

    // Create the collection with fp16 canonical precision via REST.
    // The handler expects a CollectionRequest envelope per
    // crates/platform/proximadb-api/src/rest/canonical/catalog.rs:
    //   { "operation": 1 (CollectionCreate),
    //     "collection_id": "...",
    //     "collection_config": { CollectionConfig fields... } }
    // Proto enum fields deserialize as i32 discriminants. The handler's
    // `apply_proto_enum_workarounds` also accepts string labels for
    // distance_metric / storage_engine / canonical_embedding_precision
    // (we exercise the string-label form in a sibling assertion below).
    let create_body = serde_json::json!({
        "name": collection_name,
        "dimension": 64,
        "canonical_embedding_precision": "fp16",
    });

    let create_url = format!("{}/api/v2/collections", server.rest_url());
    let resp = client
        .post(&create_url)
        .json(&create_body)
        .send()
        .await
        .expect("REST POST /v1/collections");
    let status = resp.status();
    let body_text = resp.text().await.unwrap_or_default();
    assert!(
        status.is_success(),
        "REST create collection failed: status={status}, body={body_text}"
    );

    // GET the collection back and verify the field round-trips. The
    // server's response is a `Collection` proto serialized as JSON;
    // `config.canonical_embedding_precision` should reflect what we
    // sent (as a string label or the underlying integer — accept either).
    let get_url = format!(
        "{}/api/v2/collections/{}",
        server.rest_url(),
        collection_name
    );
    let get_resp = client
        .get(&get_url)
        .send()
        .await
        .expect("REST GET /v2/collections/{name}");
    let get_status = get_resp.status();
    let get_body: serde_json::Value = get_resp.json().await.unwrap_or(serde_json::Value::Null);
    assert!(
        get_status.is_success(),
        "REST GET failed: status={get_status}, body={get_body}"
    );

    // v2 GET response shape: CollectionV2Response surfaces
    // `canonical_embedding_precision` as a top-level field (the v2 handler
    // maps the proto config discriminant to a stable string label). Accept
    // the legacy nested `collection.config` / `config` shapes too for
    // forward-compat.
    let precision = get_body
        .get("canonical_embedding_precision")
        .or_else(|| get_body.get("canonicalEmbeddingPrecision"))
        .or_else(|| {
            get_body
                .get("collection")
                .and_then(|c| c.get("config"))
                .or_else(|| get_body.get("config"))
                .and_then(|cfg| {
                    cfg.get("canonical_embedding_precision")
                        .or_else(|| cfg.get("canonicalEmbeddingPrecision"))
                })
        });
    assert!(
        precision.is_some(),
        "canonical_embedding_precision missing from GET response: {get_body}"
    );
    let precision = precision.unwrap();
    let matches_fp16 = match precision {
        serde_json::Value::String(s) => {
            s == "EMBEDDING_PRECISION_FP16" || s == "FP16" || s == "Fp16"
        }
        serde_json::Value::Number(n) => n.as_i64() == Some(2),
        _ => false,
    };
    assert!(
        matches_fp16,
        "GET response precision should denote Fp16 (=2). Got: {precision:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rest_metrics_prometheus_endpoint_serves_precision_gauge_family() {
    let server = start_server().await.expect("server start");
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .no_proxy()
        .build()
        .unwrap();

    // The endpoint must respond even before any records flow through;
    // the gauge family is registered at server boot via
    // init_precision_metrics. Asserting on family registration (not
    // specific collection values) is the stable signal — the in-process
    // embedded test (tests/fp16_canonical_bytes_metric_e2e.rs) covers
    // the full ingest-and-assert-value loop.
    let metrics_url = format!("{}/metrics/prometheus", server.rest_url());
    let resp = client
        .get(&metrics_url)
        .send()
        .await
        .expect("REST GET /metrics/prometheus");
    let status = resp.status();
    assert!(
        status.is_success(),
        "metrics endpoint must return 200; got {status}"
    );
    let body = resp.text().await.expect("body");
    assert!(
        body.contains(INGESTED_BYTES),
        "metrics scrape must include the ingested-bytes family; sample: {}",
        &body[..body.len().min(500)]
    );
}

/// Full end-to-end through the real network: create fp16 collection
/// via REST → insert records via REST `/api/v2/collections/{name}/records/batch`
/// → scrape `/metrics/prometheus` → the collection's ingested bytes are the
/// inserted data's, with `precision="fp16"`.
///
/// The insert is counted before it is answered, so one scrape right after it
/// is enough. The caller finds the series by the name it used.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rest_insert_into_fp16_collection_increments_canonical_bytes_metric() {
    let server = start_server().await.expect("server start");
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .no_proxy()
        .build()
        .unwrap();

    let collection_name = format!(
        "rest_fp16_ingest_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let dim: usize = 16;
    let num_records: usize = 25;

    // 1. Create fp16 collection via REST.
    let create_body = serde_json::json!({
        "name": collection_name,
        "dimension": dim,
        "canonical_embedding_precision": "fp16",
    });
    let create_resp = client
        .post(format!("{}/api/v2/collections", server.rest_url()))
        .json(&create_body)
        .send()
        .await
        .expect("REST create");
    assert!(
        create_resp.status().is_success(),
        "create-collection failed: {} {}",
        create_resp.status(),
        create_resp.text().await.unwrap_or_default()
    );

    // 2. Insert records via POST /api/v2/collections/{collection}/records/batch.
    // The v2 records payload carries Vec<f32> vectors per ProximaRecord; the
    // bridge coerces to the collection's canonical fp16 at write time.
    let records: Vec<serde_json::Value> = (0..num_records)
        .map(|i| {
            let v: Vec<f32> = (0..dim)
                .map(|j| (i as f32) * 0.1 + (j as f32) * 0.01)
                .collect();
            serde_json::json!({
                "id": format!("rec-{:03}", i),
                "vector": v,
            })
        })
        .collect();
    let insert_body = serde_json::json!({
        "records": records,
    });
    let insert_resp = client
        .post(format!(
            "{}/api/v2/collections/{}/records/batch",
            server.rest_url(),
            collection_name
        ))
        .json(&insert_body)
        .send()
        .await
        .expect("REST insert");
    let insert_status = insert_resp.status();
    let insert_body_text = insert_resp.text().await.unwrap_or_default();
    assert!(
        insert_status.is_success(),
        "insert failed: {insert_status} {insert_body_text}"
    );

    // 3. Scrape /metrics/prometheus.
    let metrics_resp = client
        .get(format!("{}/metrics/prometheus", server.rest_url()))
        .send()
        .await
        .expect("scrape");
    assert!(metrics_resp.status().is_success(), "metrics scrape failed");
    let scrape = metrics_resp.text().await.expect("body");

    // Expected: num_records × dim × bytes_per_element(fp16)
    // = 25 × 16 × 2 = 800 bytes
    let expected_bytes: i64 = (num_records as i64) * (dim as i64) * 2;

    assert_eq!(
        samples(&scrape, INGESTED_BYTES, &[("collection", &collection_name)]),
        [expected_bytes],
        "one series for {collection_name}, {num_records} × {dim} × 2 B/fp16. Scrape:\n{scrape}"
    );
    assert_eq!(
        samples(
            &scrape,
            INGESTED_BYTES,
            &[
                ("collection", &collection_name),
                ("tenant_id", "default"),
                ("precision", "fp16"),
            ],
        ),
        [expected_bytes],
        "labelled with the tenant and the precision. Scrape:\n{scrape}"
    );
}

/// Collection names are unique only within a tenant: two tenants writing to
/// their own `docs` keep their own figures.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn same_named_collections_of_two_tenants_are_counted_apart() {
    let server = start_server().await.expect("server start");
    let (client, base_url) = server.rest_client().expect("REST client");
    let post = |tenant: &'static str, path: &'static str, body: serde_json::Value| {
        let request = client
            .post(format!("{base_url}/api/v2/collections{path}"))
            .header("X-Tenant-ID", tenant)
            .json(&body);
        async move {
            let response = request.send().await.expect("request sent");
            let status = response.status();
            let text = response.text().await.unwrap_or_default();
            assert!(status.is_success(), "{tenant} {path}: {status} {text}");
        }
    };
    for (tenant, records) in [("acme", 3), ("globex", 5)] {
        post(
            tenant,
            "",
            serde_json::json!({
                "name": "docs", "dimension": 4, "canonical_embedding_precision": "fp16"
            }),
        )
        .await;
        let records: Vec<_> = (0..records)
            .map(|i| serde_json::json!({ "id": format!("r{i}"), "vector": [1.0, 0.5, 0.25, i] }))
            .collect();
        post(
            tenant,
            "/docs/records/batch",
            serde_json::json!({ "records": records }),
        )
        .await;
    }
    let scrape = client
        .get(format!("{base_url}/metrics/prometheus"))
        .send()
        .await
        .expect("scrape")
        .text()
        .await
        .expect("body");
    // records × 4 dimensions × 2 bytes
    for (tenant, bytes) in [("acme", 24), ("globex", 40)] {
        assert_eq!(
            samples(
                &scrape,
                INGESTED_BYTES,
                &[("tenant_id", tenant), ("collection", "docs")],
            ),
            [bytes],
            "{tenant}'s own docs. Scrape:\n{scrape}"
        );
    }
}
