//! End-to-end fp16 collection validation through the **Rust SDK** against
//! a real ProximaDB server.
//!
//! Closes the cross-language gap on the Rust side: the Rust SDK has unit
//! tests on the builder/payload shape (clients/rust/src/collection.rs)
//! but no integration coverage that proves a live SDK call round-trips
//! through the server with fp16 preserved. This test boots an in-process
//! server on a free REST port and drives the actual `CollectionBuilder`.

use std::time::Duration;

use proximadb_sdk::{EmbeddingPrecision, ProximaClient};

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::TestPgServer;

/// The shared in-process server with this file's env gate set before it boots.
async fn start_server() -> anyhow::Result<TestPgServer> {
    unsafe {
        std::env::set_var("PROXIMADB_EMBED_PRECISION_SCHEMA_V2", "true");
    }
    TestPgServer::start().await
}

/// Drive `ProximaClient::create_collection().precision(Fp16).execute()`
/// against a live server and cross-verify the catalog row reports Fp16.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rust_sdk_create_collection_with_fp16_precision_round_trips() {
    let server = start_server().await.expect("server start");

    let client = ProximaClient::connect(server.rest_url()).expect("ProximaClient");

    let name = format!(
        "rust_sdk_fp16_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );

    client
        .create_collection(&name)
        .dimension(8)
        .precision(EmbeddingPrecision::Fp16)
        .execute()
        .await
        .expect("SDK create_collection");

    // Cross-protocol verify via raw REST so we assert the SERVER's row,
    // not whatever the SDK echoed back from the request shape.
    let http_client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .no_proxy()
        .build()
        .unwrap();
    let resp = http_client
        .get(format!("{}/api/v2/collections/{}", server.rest_url(), name))
        .send()
        .await
        .expect("REST GET");
    assert!(
        resp.status().is_success(),
        "REST GET failed: {}",
        resp.status()
    );
    let body: serde_json::Value = resp.json().await.unwrap_or(serde_json::Value::Null);

    // v2 GET surfaces `canonical_embedding_precision` as a top-level field;
    // accept the legacy nested `collection.config` / `config` shapes too.
    let precision = body
        .get("canonical_embedding_precision")
        .or_else(|| {
            body.get("collection")
                .and_then(|c| c.get("config"))
                .or_else(|| body.get("config"))
                .and_then(|cfg| cfg.get("canonical_embedding_precision"))
        })
        .unwrap_or_else(|| panic!("missing canonical_embedding_precision in body: {body}"));

    let matches_fp16 = match precision {
        serde_json::Value::String(s) => {
            s == "EMBEDDING_PRECISION_FP16" || s == "FP16" || s == "Fp16" || s == "fp16"
        }
        serde_json::Value::Number(n) => n.as_i64() == Some(2),
        _ => false,
    };
    assert!(
        matches_fp16,
        "Rust SDK create_collection with EmbeddingPrecision::Fp16 must persist as Fp16; \
         REST GET returned: {precision:?}"
    );
}
