//! End-to-end fp16 collection validation through the **real Arrow Flight
//! transport** — boots an in-process ProximaDB server with a free Flight
//! port, connects via a real `arrow_flight::FlightServiceClient` over TCP,
//! invokes the `create_collection` `DoAction` with
//! `canonical_embedding_precision = "fp16"`, and verifies the catalog row
//! reflects fp16.
//!
//! Closes the transport gap above `arrow_ipc::service::do_action`, which
//! the unit tests in `src/network/arrow_ipc/service.rs` cover at the
//! in-process API level but never exercise across a real socket.

use std::time::Duration;

use arrow_flight::Action;
use arrow_flight::flight_service_client::FlightServiceClient;
use bytes::Bytes;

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

/// Connect via a real Arrow Flight client and verify that a
/// `create_collection` DoAction with `canonical_embedding_precision = "fp16"`
/// lands on the catalog. Cross-protocol verifies via REST GET, which reads
/// from the same catalog row.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn flight_create_collection_with_canonical_embedding_precision_fp16() {
    let server = start_server().await.expect("server start");

    let channel = tonic::transport::Endpoint::from_shared(server.flight_url())
        .expect("flight endpoint")
        .connect()
        .await
        .expect("flight channel");
    let mut flight = FlightServiceClient::new(channel);

    let name = format!(
        "flight_fp16_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );

    let body = serde_json::json!({
        "name": name,
        "dimension": 8,
        "engine": "sst",
        "distance_metric": "cosine",
        "canonical_embedding_precision": "fp16",
    });
    let action = Action {
        r#type: "create_collection".to_string(),
        body: Bytes::from(serde_json::to_vec(&body).unwrap()),
    };

    let mut stream = flight
        .do_action(action)
        .await
        .expect("flight do_action")
        .into_inner();

    // Drain the result stream so the server commits.
    use futures::StreamExt;
    while let Some(msg) = stream.next().await {
        msg.expect("flight result frame");
    }

    // Cross-protocol verify via REST GET.
    let http_client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .no_proxy()
        .build()
        .unwrap();
    let get_url = format!("{}/api/v2/collections/{}", server.rest_url(), name);
    let resp = http_client
        .get(&get_url)
        .send()
        .await
        .expect("REST GET collection");
    let status = resp.status();
    let body: serde_json::Value = resp.json().await.unwrap_or(serde_json::Value::Null);
    assert!(
        status.is_success(),
        "REST GET after flight create_collection failed: status={status}, body={body}"
    );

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
        .unwrap_or_else(|| {
            panic!(
                "expected response to expose canonical_embedding_precision; \
                 actual body shape: {body}"
            )
        });

    let matches_fp16 = match precision {
        serde_json::Value::String(s) => {
            s == "EMBEDDING_PRECISION_FP16" || s == "FP16" || s == "Fp16" || s == "fp16"
        }
        serde_json::Value::Number(n) => n.as_i64() == Some(2),
        _ => false,
    };
    assert!(
        matches_fp16,
        "flight create_collection with canonical_embedding_precision='fp16' \
         must persist as Fp16 in the catalog row; REST GET returned: {precision:?}"
    );
}
