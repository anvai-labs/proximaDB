//! Tenant-scoped metadata-filter enforcement across the three v2 retrieval
//! paths — regression coverage for the AnvaiOps control-plane audit
//! (`HANDOFF_filter_enforcement.md`).
//!
//! A dim-1 collection holds three records: `a1,a2` → `account_id=acctA`,
//! `b1` → `account_id=acctB`. A filter of `account_id=acctA` must return exactly
//! `a1,a2` on every path. Before the fix:
//!   - typed `/search` over-filtered (returned 0 — bloom key mismatch),
//!   - `/records/scan` ignored the filter (returned all — a cross-tenant leak),
//!   - `/hybrid/search` ignored the filter on its BM25 leg (leak).
//!
//! Scan is the load-bearing assertion here: it reads the visible record set
//! directly (no dependence on the separate, lagging search index), so it is the
//! most reliable end-to-end proof that the filter predicate is applied.

use std::collections::BTreeSet;
use std::net::TcpListener;
use std::time::Duration;

use proximadb::core::Config;
use proximadb::database::ProximaDB;
use serde_json::json;
use tempfile::TempDir;
use tokio::time::sleep;

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind port 0");
    let port = listener.local_addr().expect("local_addr").port();
    drop(listener);
    port
}

struct TestServer {
    rest_port: u16,
    db: Option<ProximaDB>,
    _tmp_data: TempDir,
}

impl TestServer {
    async fn start() -> anyhow::Result<Self> {
        let rest_port = free_port();
        let tmp_data = TempDir::new()?;

        let mut config = Config::default();
        config.server.bind_address = "127.0.0.1".to_string();
        config.server.port = rest_port;
        config.server.data_dir = tmp_data.path().to_path_buf();
        config.api.rest_port = rest_port;
        config.api.grpc_port = free_port();
        config.api.arrow_flight_port = free_port();
        config.api.pg_port = Some(free_port());
        config.api.unified_mode = false;
        config.storage.storage_locations = vec![proximadb::core::config::StorageLocation {
            url: format!("file://{}", tmp_data.path().display()),
            ..Default::default()
        }];
        config.storage.wal_config.write_buffer_directory =
            format!("file://{}/wal", tmp_data.path().display());

        let mut db = ProximaDB::new(config).await?;
        db.start().await?;

        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .no_proxy()
            .build()?;
        let health_url = format!("http://127.0.0.1:{}/health", rest_port);
        let deadline = std::time::Instant::now() + Duration::from_secs(15);
        loop {
            match http.get(&health_url).send().await {
                Ok(resp) if resp.status().is_success() => break,
                _ => {
                    if std::time::Instant::now() > deadline {
                        anyhow::bail!("REST didn't become ready in 15s");
                    }
                    sleep(Duration::from_millis(100)).await;
                }
            }
        }

        Ok(Self {
            rest_port,
            db: Some(db),
            _tmp_data: tmp_data,
        })
    }

    fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.rest_port)
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        if let Some(mut db) = self.db.take() {
            tokio::spawn(async move {
                let _ = db.shutdown().await;
            });
        }
    }
}

fn ids(values: &[serde_json::Value]) -> BTreeSet<String> {
    values
        .iter()
        .filter_map(|v| {
            v.get("id")
                .or_else(|| v.get("record_id"))
                .and_then(|id| id.as_str())
                .map(str::to_string)
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn v2_metadata_filter_is_enforced_on_all_paths() {
    let server = TestServer::start().await.expect("server start");
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .no_proxy()
        .build()
        .unwrap();
    let base = server.base_url();
    let collection = format!(
        "ftest_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );

    // dim-1 collection with an indexed, filterable account_id column.
    let create = http
        .post(format!("{base}/api/v2/collections"))
        .json(&json!({
            "name": collection,
            "dimension": 1,
            "enable_proxima_record": true,
            "schema": {
                "columns": [
                    { "name": "account_id", "data_type": "text", "indexed": true, "filterable": true }
                ],
                "enforcement": "hybrid",
                "allow_additional_fields": true
            }
        }))
        .send()
        .await
        .expect("create");
    assert!(
        create.status().is_success(),
        "create: {} {}",
        create.status(),
        create.text().await.unwrap_or_default()
    );

    let insert = http
        .post(format!(
            "{base}/api/v2/collections/{collection}/records/batch"
        ))
        .json(&json!({
            "records": [
                { "id": "a1", "vector": [0.0], "props": { "account_id": "acctA" } },
                { "id": "a2", "vector": [0.0], "props": { "account_id": "acctA" } },
                { "id": "b1", "vector": [0.0], "props": { "account_id": "acctB" } }
            ],
            "upsert": true
        }))
        .send()
        .await
        .expect("insert");
    assert!(
        insert.status().is_success(),
        "insert: {} {}",
        insert.status(),
        insert.text().await.unwrap_or_default()
    );

    sleep(Duration::from_millis(500)).await;

    let expected: BTreeSet<String> = ["a1".to_string(), "a2".to_string()].into_iter().collect();

    // ── Path C: /records/scan with an equality-map filter ───────────────────
    let scan = http
        .post(format!(
            "{base}/api/v2/collections/{collection}/records/scan"
        ))
        .json(&json!({ "limit": 10, "filter": { "account_id": "acctA" } }))
        .send()
        .await
        .expect("scan");
    assert!(scan.status().is_success(), "scan status {}", scan.status());
    let scan_body: serde_json::Value = scan.json().await.expect("scan json");
    let scan_records = scan_body
        .get("records")
        .and_then(|r| r.as_array())
        .cloned()
        .unwrap_or_default();
    assert_eq!(
        ids(&scan_records),
        expected,
        "scan must return exactly acctA records, got {scan_body}"
    );

    // ── Path A: typed /search with a typed-filter list ──────────────────────
    let search = http
        .post(format!("{base}/api/v2/collections/{collection}/search"))
        .json(&json!({
            "vector": [0.0],
            "top_k": 10,
            "filters": [{ "field": "account_id", "op": "eq", "value": "acctA" }]
        }))
        .send()
        .await
        .expect("search");
    assert!(
        search.status().is_success(),
        "search status {}",
        search.status()
    );
    let search_body: serde_json::Value = search.json().await.expect("search json");
    let search_records = search_body
        .get("results")
        .or_else(|| search_body.get("records"))
        .and_then(|r| r.as_array())
        .cloned()
        .unwrap_or_default();
    let search_ids = ids(&search_records);
    // The filter must never admit acctB; given visible records, it returns acctA.
    assert!(
        !search_ids.contains("b1"),
        "typed search leaked acctB record b1: {search_body}"
    );
    assert_eq!(
        search_ids, expected,
        "typed search must return exactly acctA records, got {search_body}"
    );

    // ── Path B: hybrid search with a {field: value} filter ──────────────────
    // BM25 has no metadata of its own; the filter is enforced by re-checking
    // each candidate's record metadata. The text leg must not leak acctB.
    let prefix = "/api/v2/hybrid";
    let probe = http
        .post(format!("{base}{prefix}/index"))
        .json(&json!({
            "collection": collection,
            "documents": [
                { "id": "a1", "text": "alpha" },
                { "id": "a2", "text": "alpha" },
                { "id": "b1", "text": "alpha" }
            ]
        }))
        .send()
        .await
        .expect("hybrid index probe");
    let status = probe.status();
    assert!(
        status.is_success(),
        "hybrid index: {status} {:?}",
        probe.text().await.ok()
    );

    let hybrid_search = |filters: Option<serde_json::Value>| {
        let http = http.clone();
        let url = format!("{base}{prefix}/search");
        let collection = collection.clone();
        async move {
            // Faithful to the handoff repro: a text-only hybrid query with an
            // optional metadata filter.
            let mut body = json!({
                "collection": collection,
                "text_query": "alpha",
                "top_k": 10,
            });
            if let Some(f) = filters {
                body["filters"] = f;
            }
            let resp = http
                .post(url)
                .json(&body)
                .send()
                .await
                .expect("hybrid search");
            assert!(
                resp.status().is_success(),
                "hybrid status {}",
                resp.status()
            );
            let parsed: serde_json::Value = resp.json().await.expect("hybrid json");
            let recs = parsed
                .get("results")
                .and_then(|r| r.as_array())
                .cloned()
                .unwrap_or_default();
            (ids(&recs), parsed)
        }
    };

    // Baseline (no filter) proves the BM25 leg actually surfaces all three docs,
    // including the cross-account b1 — i.e. there is something to leak.
    let (baseline_ids, baseline_body) = hybrid_search(None).await;
    eprintln!("hybrid baseline ids: {baseline_ids:?}");
    assert!(
        baseline_ids.contains("b1"),
        "BM25 baseline did not surface b1, so the hybrid leak test is vacuous: {baseline_body}"
    );

    // Filtered: the account filter is enforced on the text leg by resolving the
    // authoritative set of record ids whose metadata satisfies the filter (read
    // from the live WAL+storage record set, canonical `evaluate_filter_proxima`)
    // and keeping only BM25 candidates in that set. So the filtered text-only
    // hybrid query must return *exactly* the acctA records a1/a2 — complete, and
    // never the acctB record b1 the unfiltered baseline surfaced.
    let (filtered_ids, filtered_body) = hybrid_search(Some(json!({ "account_id": "acctA" }))).await;
    eprintln!("hybrid filtered ids: {filtered_ids:?}");
    assert!(
        !filtered_ids.contains("b1"),
        "hybrid search leaked acctB record b1 through the BM25 leg: {filtered_body}"
    );
    assert_eq!(
        filtered_ids, expected,
        "hybrid filter must return exactly acctA records a1/a2, got {filtered_body}"
    );
}

/// A props value in a `RecordResponse` may serialize as a bare JSON value or
/// as the typed `{type, value}` envelope. Normalize both to a string.
fn prop_as_str(props: &serde_json::Value, key: &str) -> Option<String> {
    let v = props.get(key)?;
    v.as_str().map(str::to_string).or_else(|| {
        v.get("value")
            .and_then(|inner| inner.as_str())
            .map(str::to_string)
    })
}

/// Live-UAT regression for issues #949/#950/#951 (anvaiops vm-testbed):
/// tenant-stamped `/documents` ingest must produce records whose tenant is
/// queryable, the REST JSON hybrid path must honor a `tenant_id` filter on
/// them, and the `/documents` ack contract must never accept-then-drop.
///
/// - #951 symptom A: ingest into a NONEXISTENT collection previously left a
///   dimension-0 black hole behind a 200 ack. Now the handler auto-creates
///   the collection at the batch's embedding dimension.
/// - #950: the request tenant must land in stored `props.tenant_id` (the
///   isolation field alone is invisible to metadata filters and record GET).
/// - #949: `POST /api/v2/hybrid/search` with `{"filters":{"tenant_id":...}}`
///   previously resolved the allowed id-set with no tenant context and
///   fail-closed dropped every BM25 candidate — the filtered query returned
///   `{"results":[],"total":0}` while the unfiltered one returned hits.
/// - #951 symptom B: a dimension-mismatched write must be rejected with a
///   4xx instead of 200-acked and silently dropped by the batch processor.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn documents_tenant_stamp_hybrid_tenant_filter_and_ack_contract() {
    let server = TestServer::start().await.expect("server start");
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .no_proxy()
        .build()
        .unwrap();
    let base = server.base_url();
    let collection = format!(
        "dtest_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );

    // ── #951 A: ingest into a nonexistent collection (sdk-vector mode so the
    // dimension is carried by the request, no embedding runtime needed).
    let ingest = http
        .post(format!("{base}/api/v2/collections/{collection}/documents"))
        .header("X-Tenant-ID", "demo1")
        .header("X-Embed-Source", "sdk-vector")
        .json(&json!({
            "records": [
                { "id": "d1", "text": "alpha quantum widget",
                  "vector": [0.1, 0.2, 0.3, 0.4], "metadata": { "kind": "doc" } },
                { "id": "d2", "text": "alpha quantum gadget",
                  "vector": [0.2, 0.1, 0.4, 0.3], "metadata": { "kind": "doc" } }
            ]
        }))
        .send()
        .await
        .expect("documents ingest");
    let ingest_status = ingest.status();
    let ingest_body = ingest.text().await.unwrap_or_default();
    assert!(
        ingest_status.is_success(),
        "documents ingest must succeed (auto-create at dim 4): {ingest_status} {ingest_body}"
    );

    sleep(Duration::from_millis(500)).await;

    // The auto-created collection must carry the real embedding dimension,
    // not the dimension-0 black hole (#951 A).
    let col = http
        .get(format!("{base}/api/v2/collections/{collection}"))
        .header("X-Tenant-ID", "demo1")
        .send()
        .await
        .expect("get collection");
    assert!(
        col.status().is_success(),
        "get collection: {}",
        col.status()
    );
    let col_body: serde_json::Value = col.json().await.expect("collection json");
    let dimension = col_body
        .get("dimension")
        .or_else(|| col_body.get("config").and_then(|c| c.get("dimension")))
        .and_then(|d| d.as_u64());
    assert_eq!(
        dimension,
        Some(4),
        "auto-created collection must have dimension 4, got {col_body}"
    );

    // ── #950: stored props must carry the queryable tenant stamp.
    let rec = http
        .get(format!("{base}/api/v2/collections/{collection}/records/d1"))
        .header("X-Tenant-ID", "demo1")
        .send()
        .await
        .expect("get record");
    assert!(rec.status().is_success(), "get record: {}", rec.status());
    let rec_body: serde_json::Value = rec.json().await.expect("record json");
    let props = rec_body.get("props").cloned().unwrap_or_default();
    assert_eq!(
        prop_as_str(&props, "tenant_id").as_deref(),
        Some("demo1"),
        "stored props must carry the request tenant (#950), got {rec_body}"
    );
    assert_eq!(
        prop_as_str(&props, "kind").as_deref(),
        Some("doc"),
        "user metadata must persist alongside the tenant stamp, got {rec_body}"
    );

    // ── #951 B: a dimension-mismatched write is a 4xx, never accept-then-drop.
    let mismatch = http
        .post(format!("{base}/api/v2/collections/{collection}/documents"))
        .header("X-Tenant-ID", "demo1")
        .header("X-Embed-Source", "sdk-vector")
        .json(&json!({
            "records": [
                { "id": "bad1", "text": "wrong dims", "vector": [0.5, 0.5] }
            ]
        }))
        .send()
        .await
        .expect("mismatched ingest");
    assert!(
        mismatch.status().is_client_error(),
        "dimension-mismatched write must be rejected with a 4xx, got {} {}",
        mismatch.status(),
        mismatch.text().await.unwrap_or_default()
    );

    // ── #950: the async ack path must stamp the tenant the same way. This
    // harness has no queue configured, so `X-Ingest-Mode: async` exercises
    // the inline-degradation branch (202 ack) — the exact path the live
    // deployment hit.
    let async_ingest = http
        .post(format!("{base}/api/v2/collections/{collection}/documents"))
        .header("X-Tenant-ID", "demo1")
        .header("X-Embed-Source", "sdk-vector")
        .header("X-Ingest-Mode", "async")
        .json(&json!({
            "records": [
                { "id": "d3", "text": "alpha quantum sprocket",
                  "vector": [0.3, 0.3, 0.2, 0.2] }
            ]
        }))
        .send()
        .await
        .expect("async documents ingest");
    assert!(
        async_ingest.status().is_success(),
        "async documents ingest must ack: {} {}",
        async_ingest.status(),
        async_ingest.text().await.unwrap_or_default()
    );
    sleep(Duration::from_millis(300)).await;
    let rec3 = http
        .get(format!("{base}/api/v2/collections/{collection}/records/d3"))
        .header("X-Tenant-ID", "demo1")
        .send()
        .await
        .expect("get async record");
    assert!(
        rec3.status().is_success(),
        "get async record: {}",
        rec3.status()
    );
    let rec3_body: serde_json::Value = rec3.json().await.expect("async record json");
    let props3 = rec3_body.get("props").cloned().unwrap_or_default();
    assert_eq!(
        prop_as_str(&props3, "tenant_id").as_deref(),
        Some("demo1"),
        "async-acked record must carry the tenant stamp (#950), got {rec3_body}"
    );

    // ── #949: REST JSON hybrid path with a tenant_id filter.
    // Feed the in-process BM25 index (the /documents surface intentionally
    // does not — see SUPPORTED_SURFACE).
    let prefix = "/api/v2/hybrid";
    let probe = http
        .post(format!("{base}{prefix}/index"))
        .header("X-Tenant-ID", "demo1")
        .json(&json!({
            "collection": collection,
            "documents": [
                { "id": "d1", "text": "alpha quantum widget" },
                { "id": "d2", "text": "alpha quantum gadget" }
            ]
        }))
        .send()
        .await
        .expect("hybrid index probe");
    let status = probe.status();
    assert!(
        status.is_success(),
        "hybrid index: {status} {:?}",
        probe.text().await.ok()
    );

    let tenant_hybrid_search = |tenant_filter: Option<&str>| {
        let http = http.clone();
        let url = format!("{base}{prefix}/search");
        let mut body = json!({
            "collection": collection,
            "text_query": "quantum",
            "top_k": 10,
        });
        if let Some(t) = tenant_filter {
            body["filters"] = json!({ "tenant_id": t });
        }
        async move {
            let resp = http
                .post(url)
                .header("X-Tenant-ID", "demo1")
                .json(&body)
                .send()
                .await
                .expect("hybrid search");
            assert!(
                resp.status().is_success(),
                "hybrid status {}",
                resp.status()
            );
            let parsed: serde_json::Value = resp.json().await.expect("hybrid json");
            let recs = parsed
                .get("results")
                .and_then(|r| r.as_array())
                .cloned()
                .unwrap_or_default();
            (ids(&recs), parsed)
        }
    };

    // Baseline (no filter) proves the BM25 leg surfaces the docs at all —
    // without this the filtered assertion below can't distinguish "gate
    // dropped everything" from "nothing was indexed".
    let expected: BTreeSet<String> = ["d1".to_string(), "d2".to_string()].into_iter().collect();
    let (baseline_ids, baseline_body) = tenant_hybrid_search(None).await;
    assert_eq!(
        baseline_ids, expected,
        "unfiltered hybrid baseline must surface the indexed docs, got {baseline_body}"
    );

    // The live repro: filtering by the caller's own tenant must return the
    // tenant's docs, not drop every BM25 candidate.
    let (own_tenant_ids, own_body) = tenant_hybrid_search(Some("demo1")).await;
    assert_eq!(
        own_tenant_ids, expected,
        "hybrid search with the caller's tenant_id filter must return the \
         tenant's docs (#949/#950), got {own_body}"
    );

    // And a foreign-tenant filter must return nothing (fail-closed narrowing).
    let (foreign_ids, foreign_body) = tenant_hybrid_search(Some("someone-else")).await;
    assert!(
        foreign_ids.is_empty(),
        "a foreign tenant_id filter must not match demo1 records, got {foreign_body}"
    );
}
