//! ADR-009 document store-convergence — cross-surface visibility, e2e over the real
//! network transports (REST + gRPC), never calling an engine directly.
//!
//! The document modality historically had a **store-split**: REST v2 document ingest wrote
//! to the per-collection record/vector store, while the gRPC `ProximaDocumentService` +
//! `DocumentService` wrote to their own `document_wal` — so a document written on one
//! surface was invisible on the other. This suite proves the convergence:
//!
//! - **Gate ON** (`PROXIMADB_DOC_CANONICAL_VECTOR=on`): a document ingested via
//!   REST v2 is visible to a gRPC `GetDocument` — one store, cross-surface. This is the
//!   headline convergence claim.
//! - **Legacy path** (non-canonical collection, or kill-switch): the gRPC/`DocumentService` legacy path round-trips unchanged
//!   (create → get), proving pure-document collections retain the legacy fallback.
//!
//! Each test starts a fixture process with its own environment and WAL manifest singleton.

use std::path::Path;
use std::process::Command;
use std::time::Duration;

use proximadb::core::Config;
use proximadb::proto::proximadb_v2::proxima_document_service_client::ProximaDocumentServiceClient;
use proximadb::proto::proximadb_v2::{
    CreateDocumentRequest, GetDocumentRequest, QueryDocumentsRequest, TypedValue, typed_value,
};
use serde_json::json;
use tempfile::TempDir;
use tokio::time::sleep;

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::TestPgServer;

/// Boot via the shared harness, keeping this file's original 300ms post-health
/// settle (the shared harness settles 200ms — do not silently tighten).
async fn start_server() -> anyhow::Result<TestPgServer> {
    let server = TestPgServer::start().await?;
    sleep(Duration::from_millis(100)).await;
    Ok(server)
}

/// Point a shared-harness server at an externally owned data dir. The restart
/// test needs the dir to outlive the first server generation (the harness's own
/// tempdir is dropped with it), and the catalog/WAL must stay anchored to that
/// same dir across generations so the restarted server rediscovers the collection.
fn anchor_to(config: &mut Config, data: &Path) {
    config.server.data_dir = data.to_path_buf();
    config.storage.storage_locations = vec![proximadb::core::config::StorageLocation {
        url: format!("file://{}", data.display()),
        ..Default::default()
    }];
    config.storage.metadata_url = format!("file://{}/metadata", data.display());
    config.storage.wal_config.write_buffer_directory = format!("file://{}/wal", data.display());
}

/// One server generation on the externally owned `data` dir (same 300ms settle).
async fn start_on(data: &Path) -> anyhow::Result<TestPgServer> {
    let server = TestPgServer::start_with(|config| anchor_to(config, data)).await?;
    sleep(Duration::from_millis(100)).await;
    Ok(server)
}

/// Start each fixture with its environment set before Rust or Tokio starts.
fn run_fixture_process(test: &str) -> bool {
    const FIXTURE: &str = "DOCUMENT_CONVERGENCE_FIXTURE";
    if std::env::var(FIXTURE).as_deref() == Ok(test) {
        return false;
    }
    let output = Command::new(std::env::current_exe().expect("test executable"))
        .args(["--exact", test, "--nocapture"])
        .env(FIXTURE, test)
        .env("PROXIMADB_DOC_CANONICAL_VECTOR", "on")
        .env("PROXIMADB_METERING_KSU_GAUGE_INTERVAL_SECS", "1")
        .output()
        .expect("start isolated document fixture");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success()
            && stdout.lines().any(|line| {
                line.starts_with("test result: ok. 1 passed; 0 failed; 0 ignored;")
            }),
        "{test} fixture exited with {}
{stdout}
{}",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
    true
}

/// Gate ON: a REST-v2-ingested document is visible to a gRPC `GetDocument` — one store,
/// cross-surface (the headline convergence claim).
#[tokio::test]
async fn rest_ingested_document_is_visible_via_grpc_when_gate_on() {
    if run_fixture_process("rest_ingested_document_is_visible_via_grpc_when_gate_on") {
        return;
    }
    let server = start_server().await.expect("server start");
    let collection = server.unique_name("convdocs");
    let (http, base) = server.rest_client().expect("http client");

    // Create the vector collection the document route resolves against.
    let create = http
        .post(format!("{base}/api/v2/collections"))
        .json(&json!({"name": collection, "dimension": 8, "engine": "sst"}))
        .send()
        .await
        .expect("create collection");
    assert!(
        create.status().is_success(),
        "collection create should succeed, got {}",
        create.status()
    );

    // Ingest a document via REST v2 with an SDK-provided vector (no embedding backend needed).
    let ingest = http
        .post(format!("{base}/api/v2/collections/{collection}/documents"))
        .header("X-Embed-Source", "sdk-vector")
        .header("X-Ingest-Mode", "sync")
        .json(&json!({
            "records": [{
                "id": "doc-1",
                "vector": [0.1_f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
                "metadata": {"title": "Alpha"}
            }]
        }))
        .send()
        .await
        .expect("ingest document");
    assert!(
        ingest.status().is_success(),
        "document ingest should succeed, got {} body {:?}",
        ingest.status(),
        ingest.text().await.ok()
    );

    // Read it back over gRPC ProximaDocumentService — the other surface.
    let mut client =
        ProximaDocumentServiceClient::connect(format!("http://127.0.0.1:{}", server.grpc_port))
            .await
            .expect("gRPC connect");
    let resp = client
        .get_document(GetDocumentRequest {
            collection_id: collection.to_string(),
            id: "doc-1".to_string(),
        })
        .await
        .expect("gRPC GetDocument should find the REST-ingested doc (cross-surface)")
        .into_inner();
    let doc = resp.document.expect("document present");
    assert_eq!(doc.id, "doc-1", "gRPC sees the REST-ingested document id");
}

/// Legacy path for a NON-canonical collection: the gate is DEFAULT-ON, but `legacydocs*` is never
/// created as a vector collection, so the mixed-write-safe capability check keeps the
/// gRPC/DocumentService write on the legacy path (create → get round-trips unchanged). This proves
/// default-ON does not hard-fail pure-document collections.
#[tokio::test]
async fn grpc_document_round_trips_on_legacy_path_for_non_canonical_collection() {
    if run_fixture_process("grpc_document_round_trips_on_legacy_path_for_non_canonical_collection")
    {
        return;
    }
    let server = start_server().await.expect("server start");
    let collection = server.unique_name("legacydocs");
    let mut client =
        ProximaDocumentServiceClient::connect(format!("http://127.0.0.1:{}", server.grpc_port))
            .await
            .expect("gRPC connect");

    client
        .create_document(CreateDocumentRequest {
            collection_id: collection.clone(),
            id: "doc-1".to_string(),
            ..Default::default()
        })
        .await
        .expect("gRPC CreateDocument (legacy path)");

    let resp = client
        .get_document(GetDocumentRequest {
            collection_id: collection.clone(),
            id: "doc-1".to_string(),
        })
        .await
        .expect("gRPC GetDocument (legacy path)")
        .into_inner();
    let doc = resp.document.expect("document present via legacy path");
    assert_eq!(doc.id, "doc-1");
}

/// Follow-up validation (PR #698 disclosed limitation): a **pure-metadata** gRPC document —
/// created with props but NO vector — routes onto the shared record/vector store when the gate is
/// ON, and is retrievable via gRPC get + query. Confirms documents without embeddings converge
/// (vector *search* won't surface them, but get/scan/query do).
#[tokio::test]
async fn pure_metadata_grpc_document_round_trips_on_canonical_route_when_gate_on() {
    if run_fixture_process(
        "pure_metadata_grpc_document_round_trips_on_canonical_route_when_gate_on",
    ) {
        return;
    }
    let server = start_server().await.expect("server start");
    let collection = server.unique_name("metadocs");
    let (http, base) = server.rest_client().expect("http client");

    // The canonical route resolves against a real vector collection. A metadata-only document
    // carries no embedding (dim 0); the vector-insert validation accepts vectorless records in
    // any collection (they're excluded from the ANN index/search but stored + served by id/scan),
    // so it converges on the shared store alongside embedded documents.
    let create = http
        .post(format!("{base}/api/v2/collections"))
        .json(&json!({"name": collection, "dimension": 8, "engine": "sst"}))
        .send()
        .await
        .expect("create collection");
    let status = create.status();
    let body = create.text().await.unwrap_or_default();
    assert!(
        status.is_success(),
        "collection create should succeed, got {status} — body: {body}"
    );

    let mut client =
        ProximaDocumentServiceClient::connect(format!("http://127.0.0.1:{}", server.grpc_port))
            .await
            .expect("gRPC connect");

    // gRPC CreateDocument with a prop but NO vector — the metadata-only case.
    let mut props = std::collections::HashMap::new();
    props.insert(
        "title".to_string(),
        TypedValue {
            declared_type: 0,
            value: Some(typed_value::Value::TextValue("Gamma".to_string())),
        },
    );
    client
        .create_document(CreateDocumentRequest {
            collection_id: collection.to_string(),
            id: "m1".to_string(),
            props,
            ..Default::default()
        })
        .await
        .expect("gRPC CreateDocument (no vector) should route to the shared store");

    // gRPC GetDocument reads it back through the vector-store scan.
    let got = client
        .get_document(GetDocumentRequest {
            collection_id: collection.to_string(),
            id: "m1".to_string(),
        })
        .await
        .expect("gRPC GetDocument (metadata-only)")
        .into_inner()
        .document
        .expect("metadata-only document present via canonical route");
    assert_eq!(got.id, "m1");
    assert!(
        got.props.contains_key("title"),
        "props round-trip through the shared store"
    );

    // gRPC QueryDocuments also surfaces it (sourced from the shared store).
    let queried = client
        .query_documents(QueryDocumentsRequest {
            collection_id: collection.to_string(),
            limit: 10,
            ..Default::default()
        })
        .await
        .expect("gRPC QueryDocuments (metadata-only)")
        .into_inner();
    assert_eq!(
        queried.documents.len(),
        1,
        "query returns the metadata-only doc"
    );
    assert_eq!(queried.documents[0].id, "m1");
}

/// Durability: a document written on the canonical route survives a full server restart. The
/// canonical path deliberately drops the legacy `document_wal`, so recovery rests entirely on the
/// shared vector WAL — this proves the doc is recovered from it and served cross-surface after
/// restart (the plan's "restart → docs survive via the vector WAL" verification point).
#[tokio::test]
async fn canonical_document_survives_restart_via_vector_wal() {
    if run_fixture_process("canonical_document_survives_restart_via_vector_wal") {
        return;
    }
    // Externally owned data dir: it must survive the first server generation
    // (the shared harness drops its own tempdir with the server).
    let data = TempDir::new().expect("restart data dir");
    let server = start_on(data.path()).await.expect("server start");
    // Name is fixed for the whole test so it stays stable across the restart,
    // which rebinds fresh ports. The gate stays ON throughout.
    let collection = server.unique_name("recdocs");
    let (http, base) = server.rest_client().expect("http client");

    let create = http
        .post(format!("{base}/api/v2/collections"))
        .json(&json!({"name": collection, "dimension": 8, "engine": "sst"}))
        .send()
        .await
        .expect("create collection");
    assert!(create.status().is_success(), "create: {}", create.status());

    let ingest = http
        .post(format!("{base}/api/v2/collections/{collection}/documents"))
        .header("X-Embed-Source", "sdk-vector")
        .header("X-Ingest-Mode", "sync")
        .json(&json!({
            "records": [{
                "id": "r1",
                "vector": [0.1_f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
                "metadata": {"title": "Durable"}
            }]
        }))
        .send()
        .await
        .expect("ingest document");
    assert!(
        ingest.status().is_success(),
        "ingest: {} {:?}",
        ingest.status(),
        ingest.text().await.ok()
    );

    // Visible before the restart.
    let mut client =
        ProximaDocumentServiceClient::connect(format!("http://127.0.0.1:{}", server.grpc_port))
            .await
            .expect("gRPC connect");
    let pre = client
        .get_document(GetDocumentRequest {
            collection_id: collection.clone(),
            id: "r1".to_string(),
        })
        .await
        .expect("pre-restart get")
        .into_inner();
    assert_eq!(pre.document.expect("present before restart").id, "r1");

    // Full shutdown + restart on the SAME data_dir (fresh ports; the 750ms pause
    // lets the OS release the ports + WAL file handles before rebinding).
    server.shutdown().await;
    sleep(Duration::from_millis(750)).await;
    let server = start_on(data.path())
        .await
        .expect("restart on same data_dir");

    // The document must be recovered from the vector WAL and served on the canonical route.
    let mut client2 =
        ProximaDocumentServiceClient::connect(format!("http://127.0.0.1:{}", server.grpc_port))
            .await
            .expect("gRPC reconnect after restart");
    let post = client2
        .get_document(GetDocumentRequest {
            collection_id: collection.clone(),
            id: "r1".to_string(),
        })
        .await
        .expect("post-restart get should recover the doc from the vector WAL")
        .into_inner();
    assert_eq!(
        post.document.expect("document survived the restart").id,
        "r1"
    );
}

/// Metering: a document written on the canonical route is billed to its tenant.
///
/// The canonical route persists the document through the shared record/vector write path
/// (`handle_record_batch_for_tenant`), so its bytes reach the same per-tenant storage
/// figure every other record does: the WAL flush funnel reports the published segment bytes to
/// the at-rest ledger, and the storage metering tick folds them into the collection's catalog
/// stats and the `proximadb_storage_bytes_seconds{tenant_id=...}` gauge. The legacy
/// `document_wal` path feeds none of that, which is the billing gap this route closes.
///
/// Asserted, for a named tenant:
/// * after the write and before any flush, the tenant's figure is 0 (a write lands in the
///   memtable; storage is metered at flush), which is the negative control;
/// * after a flush, the tenant's figure equals the `.pax` segment bytes the flush wrote, both
///   in the catalog stats a client reads over REST and in the Prometheus gauge.
///
/// The fixture process configures the metering tick before startup.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn canonical_document_write_is_metered_to_its_tenant() {
    if run_fixture_process("canonical_document_write_is_metered_to_its_tenant") {
        return;
    }
    const TENANT: &str = "acme";
    let server = start_server().await.expect("server start");
    let collection = server.unique_name("metdocs");
    let (http, base) = server.rest_client().expect("http client");

    let create = http
        .post(format!("{base}/api/v2/collections"))
        .header("X-Tenant-ID", TENANT)
        .json(&json!({"name": collection, "dimension": 8, "engine": "sst"}))
        .send()
        .await
        .expect("create collection");
    assert!(create.status().is_success(), "create: {}", create.status());

    // A document ingested over REST v2 rides `handle_record_batch_for_tenant`, the metered
    // record-write path. (A gRPC `CreateDocument` carries no vector; a flush of a collection
    // holding only such a document publishes no segment, so it has no at-rest bytes to meter:
    // see TD-LANECOV-1.)
    let ingest = http
        .post(format!("{base}/api/v2/collections/{collection}/documents"))
        .header("X-Tenant-ID", TENANT)
        .header("X-Embed-Source", "sdk-vector")
        .header("X-Ingest-Mode", "sync")
        .json(&json!({
            "records": [{
                "id": "billed-1",
                "vector": [0.1_f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
                "metadata": {"title": "Billed"}
            }]
        }))
        .send()
        .await
        .expect("ingest document");
    assert!(
        ingest.status().is_success(),
        "document ingest: {} {:?}",
        ingest.status(),
        ingest.text().await.ok()
    );

    let mut client =
        ProximaDocumentServiceClient::connect(format!("http://127.0.0.1:{}", server.grpc_port))
            .await
            .expect("gRPC connect");
    let mut request = tonic::Request::new(GetDocumentRequest {
        collection_id: collection.clone(),
        id: "billed-1".into(),
    });
    request
        .metadata_mut()
        .insert("x-tenant-id", TENANT.parse().expect("tenant metadata"));
    let document = client
        .get_document(request)
        .await
        .expect("gRPC reads the REST-ingested document")
        .into_inner()
        .document
        .expect("document visible through the canonical facade");
    assert_eq!(document.id, "billed-1");

    // Observe the meter's first sample before asserting the preflush state.
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    loop {
        if let Some(bytes) = scrape_storage_gauge(&http, &base, TENANT).await {
            assert_eq!(bytes, 0.0, "unflushed bytes must not be billed");
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "no tenant meter sample"
        );
        sleep(Duration::from_millis(200)).await;
    }
    assert_eq!(
        storage_size_bytes(&http, &base, TENANT, &collection).await,
        0
    );
    assert_eq!(pax_segment_bytes(server.data_dir()), 0);

    server
        .db()
        .force_flush_tenant_collection(TENANT, &collection)
        .await
        .expect("flush the document's collection");
    let segment_bytes = pax_segment_bytes(server.data_dir());
    assert!(
        segment_bytes > 0,
        "the flush published no .pax segment; files under the data dir: {:?}",
        all_files(server.data_dir())
    );

    // The metering tick, not this test, folds the flush's delta into the figure.
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    loop {
        let stats = storage_size_bytes(&http, &base, TENANT, &collection).await;
        let gauge = scrape_storage_gauge(&http, &base, TENANT).await;
        let seen = (stats, gauge);
        if stats == segment_bytes as i64 && gauge == Some(segment_bytes as f64) {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the tenant's storage figure did not reach the flushed segment bytes \
             ({segment_bytes}) within 15s: (catalog stats, gauge) = {seen:?}"
        );
        sleep(Duration::from_millis(200)).await;
    }
}

/// `stats.storage_size_bytes` of `tenant`'s `collection`, as a client reads it over REST.
async fn storage_size_bytes(
    http: &reqwest::Client,
    base: &str,
    tenant: &str,
    collection: &str,
) -> i64 {
    let response = http
        .get(format!("{base}/api/v2/collections/{collection}"))
        .header("X-Tenant-ID", tenant)
        .send()
        .await
        .expect("get collection");
    let status = response.status();
    let body: serde_json::Value = response.json().await.expect("collection body");
    assert!(status.is_success(), "get collection: {status} {body}");
    body["stats"]["storage_size_bytes"]
        .as_i64()
        .unwrap_or_else(|| panic!("no stats.storage_size_bytes in {body}"))
}

async fn scrape_storage_gauge(http: &reqwest::Client, base: &str, tenant: &str) -> Option<f64> {
    let scrape = http
        .get(format!("{base}/metrics/prometheus"))
        .send()
        .await
        .expect("scrape /metrics/prometheus")
        .error_for_status()
        .expect("metrics endpoint status")
        .text()
        .await
        .expect("metrics body");
    storage_gauge(&scrape, tenant)
}

/// The `proximadb_storage_bytes_seconds` gauge sample for `tenant` in a Prometheus scrape.
fn storage_gauge(scrape: &str, tenant: &str) -> Option<f64> {
    let label = format!("tenant_id=\"{tenant}\"");
    scrape
        .lines()
        .filter(|line| line.starts_with("proximadb_storage_bytes_seconds{"))
        .find(|line| line.contains(&label))
        .and_then(|line| line.rsplit(' ').next())
        .and_then(|value| value.parse().ok())
}

/// Total bytes of every `.pax` segment under `root`.
fn pax_segment_bytes(root: &Path) -> u64 {
    fn visit(path: &Path, total: &mut u64) {
        let Ok(entries) = std::fs::read_dir(path) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                visit(&path, total);
            } else if path.extension().is_some_and(|ext| ext == "pax") {
                *total += std::fs::metadata(&path).map_or(0, |m| m.len());
            }
        }
    }
    let mut total = 0;
    visit(root, &mut total);
    total
}

/// Every file under `root`, for failure messages.
fn all_files(root: &Path) -> Vec<String> {
    fn visit(path: &Path, out: &mut Vec<String>) {
        let Ok(entries) = std::fs::read_dir(path) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                visit(&path, out);
            } else {
                let len = std::fs::metadata(&path).map_or(0, |m| m.len());
                out.push(format!("{} ({len} B)", path.display()));
            }
        }
    }
    let mut out = Vec::new();
    visit(root, &mut out);
    out.sort();
    out
}
