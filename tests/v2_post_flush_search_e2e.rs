//! Characterization: does a v2-inserted record stay retrievable **after a
//! real WAL→storage flush**?
//!
//! Prior handoffs asserted a "v2 INSERT→search-index flush gap": records served
//! from the WAL memtable while unflushed, but dropped from `search`/`scan` once
//! flushed (because flush did not register them with the searchable index). That
//! claim was never pinned by a test — the cited `fp16_v2_insert_search_e2e`
//! waits only ~1s and never forces a flush, so it only ever exercised the
//! WAL-resident path.
//!
//! This test forces the flush explicitly (`ProximaDB::force_flush_collection`,
//! which drains the WAL so subsequent reads must come from persisted storage)
//! and re-runs the SAME search + filtered scan. It is the regression gate for
//! the post-flush read path on the going-forward v2 surface. If the flush gap is
//! real, the post-flush assertions fail and this file is the minimal repro; if
//! it passes, the post-flush path is locked in.
//!
//! Two collections are covered because the v2 write path forks on
//! `enable_proxima_record`:
//!   - `false` → canonical vector-record path (the fp16 round-trip path),
//!   - `true`  → ProximaRecord path (the metadata-filter path; what the hybrid
//!     filter enforcement reads via `list_all_records_with_tenant_context`).

use std::collections::BTreeSet;
use std::time::Duration;

use serde_json::json;
use tokio::time::sleep;

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::TestPgServer;

/// Drain the collection's WAL/memtable into persisted storage so the next
/// read cannot be served from memory.
async fn force_flush(server: &TestPgServer, collection: &str) -> anyhow::Result<()> {
    server.db().force_flush_collection(collection).await
}

/// Every `*.pax` file under the server's data dir, sorted.
fn persisted_pax_files(server: &TestPgServer) -> Vec<String> {
    fn visit(path: &std::path::Path, files: &mut Vec<String>) {
        let Ok(entries) = std::fs::read_dir(path) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                visit(&path, files);
            } else if path.extension().is_some_and(|ext| ext == "pax") {
                files.push(path.display().to_string());
            }
        }
    }
    let mut files = Vec::new();
    visit(server.data_dir(), &mut files);
    files.sort();
    files
}

/// Every file under the server's data dir, sorted.
fn persisted_files(server: &TestPgServer) -> Vec<String> {
    fn visit(path: &std::path::Path, files: &mut Vec<String>) {
        let Ok(entries) = std::fs::read_dir(path) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                visit(&path, files);
            } else {
                files.push(path.display().to_string());
            }
        }
    }
    let mut files = Vec::new();
    visit(server.data_dir(), &mut files);
    files.sort();
    files
}

fn http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .no_proxy()
        .build()
        .unwrap()
}

/// `{prefix}_{now_ns}` — a collection name unique per test run.
fn unique_name(prefix: &str) -> String {
    format!(
        "{prefix}_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    )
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

/// How many batches of the collection the write buffer of `server` holds and no flush retired.
async fn unflushed_batch_count(server: &TestPgServer, collection_id: &str) -> usize {
    let wal_context = server.db().wal_context().await;
    let Some(write_buffer) = wal_context.write_buffer() else {
        return 0;
    };
    write_buffer.unflushed_batch_count(collection_id).await
}

/// enable_proxima_record=false (canonical vector path): exact-match search must
/// return the same top-1 hit before AND after a forced flush.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn v2_vector_search_survives_flush() {
    let server = TestPgServer::start().await.expect("server start");
    let http = http_client();
    let base = server.rest_url();
    let name = unique_name("v2_flush_vec");
    let dim: usize = 8;
    let n: usize = 5;

    let create = http
        .post(format!("{base}/api/v2/collections"))
        .json(&json!({
            "name": name,
            "dimension": dim,
            "engine": "sst",
            "distance_metric": "cosine",
            "enable_proxima_record": false,
        }))
        .send()
        .await
        .expect("create");
    let create_status = create.status();
    let create_body = create.text().await.expect("create response body");
    assert!(
        create_status.is_success(),
        "create: {} {}",
        create_status,
        create_body
    );
    let create_json: serde_json::Value =
        serde_json::from_str(&create_body).expect("create response json");
    let collection_id = create_json
        .get("collection_id")
        .and_then(serde_json::Value::as_str)
        .expect("create response collection_id");

    // One-hot directions so cosine cleanly separates them; rec-2 = e_2.
    let records: Vec<serde_json::Value> = (0..n)
        .map(|i| {
            let mut v = vec![0.0f32; dim];
            v[i % dim] = 1.0;
            json!({ "id": format!("rec-{i}"), "vector": v })
        })
        .collect();
    let insert = http
        .post(format!("{base}/api/v2/collections/{name}/records/batch"))
        .json(&json!({ "records": records }))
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

    let mut query = vec![0.0f32; dim];
    query[2 % dim] = 1.0;
    let search = |q: Vec<f32>| {
        let http = http.clone();
        let url = format!("{base}/api/v2/collections/{name}/search");
        async move {
            let resp = http
                .post(url)
                .json(&json!({ "vector": q, "top_k": 1 }))
                .send()
                .await
                .expect("search");
            assert!(
                resp.status().is_success(),
                "search status {}",
                resp.status()
            );
            let body: serde_json::Value = resp.json().await.expect("search json");
            let hits = body
                .get("results")
                .or_else(|| body.get("hits"))
                .or_else(|| body.get("records"))
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default();
            (hits, body)
        }
    };

    // Pre-flush sanity: WAL-resident search returns rec-2 (proven path).
    let (pre_hits, pre_body) = search(query.clone()).await;
    let pre_top = pre_hits
        .first()
        .and_then(|h| h.get("id").or_else(|| h.get("record_id")))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    assert_eq!(
        pre_top, "rec-2",
        "pre-flush top-1 should be rec-2: {pre_body}"
    );
    assert!(
        unflushed_batch_count(&server, collection_id).await > 0,
        "the regression setup must have a live WAL epoch before force-flush"
    );

    // Force the WAL→storage flush, then re-run the identical search.
    force_flush(&server, &name).await.expect("force flush");
    assert_eq!(
        unflushed_batch_count(&server, collection_id).await,
        0,
        "force-flush must return only after retiring the published WAL epoch"
    );

    let (post_hits, post_body) = search(query).await;
    assert!(
        !post_hits.is_empty(),
        "POST-FLUSH search returned no hits — the flush gap is real: {post_body}"
    );
    let post_top = post_hits
        .first()
        .and_then(|h| h.get("id").or_else(|| h.get("record_id")))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    assert_eq!(
        post_top, "rec-2",
        "POST-FLUSH top-1 should still be rec-2: {post_body}"
    );
}

/// enable_proxima_record=true (ProximaRecord path): a metadata-filtered scan —
/// the exact read path the hybrid BM25 filter enforcement reuses — must return
/// the same matching set before AND after a forced flush.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn v2_filtered_scan_survives_flush() {
    let server = TestPgServer::start().await.expect("server start");
    let http = http_client();
    let base = server.rest_url();
    let name = unique_name("v2_flush_scan");

    let create = http
        .post(format!("{base}/api/v2/collections"))
        .json(&json!({
            "name": name,
            "dimension": 1,
            "engine": "sst",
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
    let create_status = create.status();
    let create_body = create.text().await.expect("create response body");
    assert!(
        create_status.is_success(),
        "create: {} {}",
        create_status,
        create_body
    );
    let create_json: serde_json::Value =
        serde_json::from_str(&create_body).expect("create response json");
    let collection_id = create_json
        .get("collection_id")
        .and_then(serde_json::Value::as_str)
        .expect("create response collection_id");

    let insert = http
        .post(format!("{base}/api/v2/collections/{name}/records/batch"))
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
    let scan = |filter: Option<serde_json::Value>| {
        let http = http.clone();
        let url = format!("{base}/api/v2/collections/{name}/records/scan");
        async move {
            let resp = http
                .post(url)
                .json(&json!({ "limit": 10, "filter": filter }))
                .send()
                .await
                .expect("scan");
            assert!(resp.status().is_success(), "scan status {}", resp.status());
            let body: serde_json::Value = resp.json().await.expect("scan json");
            let recs = body
                .get("records")
                .and_then(|r| r.as_array())
                .cloned()
                .unwrap_or_default();
            (ids(&recs), body)
        }
    };

    // Pre-flush: WAL-resident filtered scan returns exactly acctA.
    let account_filter = Some(json!({ "account_id": "acctA" }));
    let (pre_ids, pre_body) = scan(account_filter.clone()).await;
    assert_eq!(pre_ids, expected, "pre-flush filtered scan: {pre_body}");
    assert!(
        unflushed_batch_count(&server, collection_id).await > 0,
        "the metadata regression setup must have a live WAL epoch before force-flush"
    );

    // Force the WAL→storage flush, then re-run the identical filtered scan.
    force_flush(&server, &name).await.expect("force flush");
    assert_eq!(
        unflushed_batch_count(&server, collection_id).await,
        0,
        "force-flush must retire the metadata path's published WAL epoch"
    );
    let persisted_pax_files = persisted_pax_files(&server);
    assert!(
        !persisted_pax_files.is_empty(),
        "force-flush returned without publishing a PAX segment; physical files: {:?}",
        persisted_files(&server)
    );

    let expected_all: BTreeSet<String> =
        ["a1", "a2", "b1"].into_iter().map(str::to_string).collect();
    let (post_all_ids, post_all_body) = scan(None).await;
    assert_eq!(
        post_all_ids, expected_all,
        "POST-FLUSH unfiltered scan must discover every persisted record: \
         body={post_all_body}, physical_pax={persisted_pax_files:?}"
    );

    let (post_ids, post_body) = scan(account_filter).await;
    assert_eq!(
        post_ids, expected,
        "POST-FLUSH filtered scan must still return exactly acctA records \
         (the path hybrid filter enforcement reuses): {post_body}"
    );
}

/// TD-PGWIRE-VECDEL-1 (storage-inclusive scan): a record that was FLUSHED and
/// then deleted must not come back from `records/scan`. The scan merges the
/// unflushed WAL delta with flushed storage; it read the deduplicating memtable
/// reader, which drops a tombstoned winner, so the unflushed delete never met
/// the flushed live copy and the merge resurrected it (invariant #16d).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn v2_scan_hides_a_record_deleted_after_flush() {
    let server = TestPgServer::start().await.expect("server start");
    let http = http_client();
    let base = server.rest_url();
    let name = unique_name("v2_flush_del");

    let create = http
        .post(format!("{base}/api/v2/collections"))
        .json(&json!({
            "name": name,
            "dimension": 1,
            "engine": "sst",
            "enable_proxima_record": true
        }))
        .send()
        .await
        .expect("create");
    let create_status = create.status();
    let create_body = create.text().await.expect("create response body");
    assert!(
        create_status.is_success(),
        "create: {create_status} {create_body}"
    );

    let insert = http
        .post(format!("{base}/api/v2/collections/{name}/records/batch"))
        .json(&json!({
            "records": [
                { "id": "keep", "vector": [0.0] },
                { "id": "gone", "vector": [0.0] }
            ],
            "upsert": true
        }))
        .send()
        .await
        .expect("insert");
    assert!(insert.status().is_success(), "insert: {}", insert.status());
    sleep(Duration::from_millis(500)).await;

    // Both live copies are now flushed; the delete below stays unflushed.
    force_flush(&server, &name).await.expect("force flush");
    assert!(
        !persisted_pax_files(&server).is_empty(),
        "setup: force-flush must publish a PAX segment; physical files: {:?}",
        persisted_files(&server)
    );

    let delete = http
        .delete(format!("{base}/api/v2/collections/{name}/records/gone"))
        .send()
        .await
        .expect("delete");
    assert!(delete.status().is_success(), "delete: {}", delete.status());

    let resp = http
        .post(format!("{base}/api/v2/collections/{name}/records/scan"))
        .json(&json!({ "limit": 10 }))
        .send()
        .await
        .expect("scan");
    assert!(resp.status().is_success(), "scan status {}", resp.status());
    let body: serde_json::Value = resp.json().await.expect("scan json");
    let recs = body
        .get("records")
        .and_then(|r| r.as_array())
        .cloned()
        .unwrap_or_default();
    assert_eq!(
        ids(&recs),
        ["keep".to_string()].into_iter().collect::<BTreeSet<_>>(),
        "a record deleted after flush must not be resurrected by the scan: {body}"
    );

    let get = http
        .get(format!("{base}/api/v2/collections/{name}/records/gone"))
        .send()
        .await
        .expect("get");
    assert_eq!(
        get.status(),
        reqwest::StatusCode::NOT_FOUND,
        "the by-id read must agree with the scan"
    );

    // Vector search over the flushed segment must not return it either.
    let resp = http
        .post(format!("{base}/api/v2/collections/{name}/search"))
        .json(&json!({ "vector": [0.0], "top_k": 10 }))
        .send()
        .await
        .expect("search");
    assert!(
        resp.status().is_success(),
        "search status {}",
        resp.status()
    );
    let body: serde_json::Value = resp.json().await.expect("search json");
    let hits = body
        .get("results")
        .or_else(|| body.get("hits"))
        .or_else(|| body.get("records"))
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    assert_eq!(
        ids(&hits),
        ["keep".to_string()].into_iter().collect::<BTreeSet<_>>(),
        "vector search must not return a record deleted after flush: {body}"
    );
}

/// The by-id read must not let an older tombstone hide a newer copy. After
/// delete → re-insert → flush, storage holds both (TD-FLUSH-9).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn v2_get_returns_a_record_reinserted_after_delete_and_flush() {
    let server = TestPgServer::start().await.expect("server start");
    let http = http_client();
    let base = server.rest_url();
    let name = unique_name("v2_reinsert");
    let create = http
        .post(format!("{base}/api/v2/collections"))
        .json(&json!({
            "name": name,
            "dimension": 1,
            "engine": "sst",
            "enable_proxima_record": true
        }))
        .send()
        .await
        .expect("create");
    assert!(create.status().is_success(), "create: {}", create.status());

    let upsert = |v: f32| {
        let http = http.clone();
        let url = format!("{base}/api/v2/collections/{name}/records/batch");
        async move {
            let resp = http
                .post(url)
                .json(&json!({ "records": [ { "id": "x", "vector": [v] } ], "upsert": true }))
                .send()
                .await
                .expect("upsert");
            assert!(resp.status().is_success(), "upsert: {}", resp.status());
        }
    };

    upsert(0.0).await;
    sleep(Duration::from_millis(200)).await;
    let delete = http
        .delete(format!("{base}/api/v2/collections/{name}/records/x"))
        .send()
        .await
        .expect("delete");
    assert!(delete.status().is_success(), "delete: {}", delete.status());
    sleep(Duration::from_millis(200)).await;
    upsert(1.0).await;
    sleep(Duration::from_millis(500)).await;

    // Flush: the tombstone and the re-insert go to storage.
    force_flush(&server, &name).await.expect("force flush");

    let get = http
        .get(format!("{base}/api/v2/collections/{name}/records/x"))
        .send()
        .await
        .expect("get");
    let status = get.status();
    let body = get.text().await.unwrap_or_default();
    assert_eq!(
        status,
        reqwest::StatusCode::OK,
        "a record re-inserted after its delete must be readable after flush: {body}"
    );
    let got: serde_json::Value = serde_json::from_str(&body).expect("get json");
    let vector = got
        .get("vector")
        .or_else(|| got.get("record").and_then(|r| r.get("vector")))
        .cloned()
        .unwrap_or_default();
    assert_eq!(
        vector,
        json!([1.0]),
        "the by-id read must return the RE-INSERTED version, not the deleted original: {body}"
    );

    let resp = http
        .post(format!("{base}/api/v2/collections/{name}/records/scan"))
        .json(&json!({ "limit": 10 }))
        .send()
        .await
        .expect("scan");
    let body: serde_json::Value = resp.json().await.expect("scan json");
    let recs = body
        .get("records")
        .and_then(|r| r.as_array())
        .cloned()
        .unwrap_or_default();
    assert_eq!(
        ids(&recs),
        ["x".to_string()].into_iter().collect::<BTreeSet<_>>(),
        "the scan must agree with the by-id read: {body}"
    );
}

/// Two versions of one id flushed together: the by-id read must return the
/// newer one. (Probe for the flushed point-lookup winner rule.)
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn v2_get_returns_the_newer_of_two_flushed_versions() {
    let server = TestPgServer::start().await.expect("server start");
    let http = http_client();
    let base = server.rest_url();
    let name = unique_name("v2_twover");
    let create = http
        .post(format!("{base}/api/v2/collections"))
        .json(&json!({ "name": name, "dimension": 1, "engine": "sst", "enable_proxima_record": true }))
        .send()
        .await
        .expect("create");
    assert!(create.status().is_success(), "create: {}", create.status());
    for v in [0.0_f32, 1.0] {
        let resp = http
            .post(format!("{base}/api/v2/collections/{name}/records/batch"))
            .json(&json!({ "records": [ { "id": "x", "vector": [v] } ], "upsert": true }))
            .send()
            .await
            .expect("upsert");
        assert!(resp.status().is_success(), "upsert: {}", resp.status());
        sleep(Duration::from_millis(200)).await;
    }
    let before: serde_json::Value = http
        .get(format!("{base}/api/v2/collections/{name}/records/x"))
        .send()
        .await
        .expect("get")
        .json()
        .await
        .expect("json");
    force_flush(&server, &name).await.expect("force flush");
    let after: serde_json::Value = http
        .get(format!("{base}/api/v2/collections/{name}/records/x"))
        .send()
        .await
        .expect("get")
        .json()
        .await
        .expect("json");
    assert_eq!(
        before.get("vector"),
        Some(&json!([1.0])),
        "pre-flush: {before}"
    );
    assert_eq!(
        after.get("vector"),
        Some(&json!([1.0])),
        "post-flush must keep the newer version: {after}"
    );
    let scan: serde_json::Value = http
        .post(format!("{base}/api/v2/collections/{name}/records/scan"))
        .json(&json!({ "limit": 10, "include_vector": true }))
        .send()
        .await
        .expect("scan")
        .json()
        .await
        .expect("scan json");
    let recs = scan
        .get("records")
        .and_then(|r| r.as_array())
        .cloned()
        .unwrap_or_default();
    assert_eq!(recs.len(), 1, "one current version per id: {scan}");
    assert_eq!(
        recs[0].get("vector"),
        Some(&json!([1.0])),
        "the scan must also serve the newer flushed version: {scan}"
    );
}

/// TD-READFID-1: a point read on an `fp32` collection must return the written
/// f32 vector BYTE-EXACTLY after the record is flushed to a PAX segment.
///
/// Before the fix the flush wrote only the lossy RaBitQ/SQ8 columns (the
/// exact-f32 tier was opt-in via a `pax_f32_tier` tag nobody sets), so
/// `GET /records/{id}` served an SQ8 reconstruction once the memtable drained.
/// Values are deliberately irregular so no quantization grid can hit them.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn v2_fp32_point_read_is_byte_exact_after_flush() {
    let server = TestPgServer::start().await.expect("server start");
    let http = http_client();
    let base = server.rest_url();
    let name = unique_name("v2_fp32_fid");
    let dim: usize = 8;
    let n: usize = 6;

    let create = http
        .post(format!("{base}/api/v2/collections"))
        .json(&json!({
            "name": name,
            "dimension": dim,
            "engine": "sst",
            "distance_metric": "euclidean",
            "canonical_embedding_precision": "fp32",
        }))
        .send()
        .await
        .expect("create");
    let create_status = create.status();
    let create_body = create.text().await.expect("create response body");
    assert!(
        create_status.is_success(),
        "create: {create_status} {create_body}"
    );
    let create_json: serde_json::Value =
        serde_json::from_str(&create_body).expect("create response json");
    let collection_id = create_json
        .get("collection_id")
        .and_then(serde_json::Value::as_str)
        .expect("create response collection_id")
        .to_string();

    let written: Vec<Vec<f32>> = (0..n)
        .map(|i| {
            (0..dim)
                .map(|j| ((i * dim + j) as f32 * 0.013_717).sin() * 0.731 + j as f32 * 0.01)
                .collect()
        })
        .collect();
    let records: Vec<serde_json::Value> = written
        .iter()
        .enumerate()
        .map(|(i, v)| json!({ "id": format!("rec-{i}"), "vector": v }))
        .collect();
    let insert = http
        .post(format!("{base}/api/v2/collections/{name}/records/batch"))
        .json(&json!({ "records": records }))
        .send()
        .await
        .expect("insert");
    assert!(
        insert.status().is_success(),
        "insert: {} {}",
        insert.status(),
        insert.text().await.unwrap_or_default()
    );

    let read = |id: String| {
        let http = http.clone();
        let url = format!("{base}/api/v2/collections/{name}/records/{id}");
        async move {
            let resp = http.get(url).send().await.expect("get");
            let status = resp.status();
            let body: serde_json::Value = resp.json().await.expect("get json");
            assert!(status.is_success(), "get {id}: {status} {body}");
            body.get("vector")
                .and_then(|v| v.as_array())
                .unwrap_or_else(|| panic!("get {id}: no vector in {body}"))
                .iter()
                .map(|x| x.as_f64().expect("numeric component") as f32)
                .collect::<Vec<f32>>()
        }
    };
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();

    // Control: memtable-served reads are exact.
    for (i, want) in written.iter().enumerate() {
        let got = read(format!("rec-{i}")).await;
        assert_eq!(
            bits(&got),
            bits(want),
            "pre-flush rec-{i}: {got:?} vs {want:?}"
        );
    }

    force_flush(&server, &name).await.expect("force flush");
    assert_eq!(
        unflushed_batch_count(&server, &collection_id).await,
        0,
        "force-flush must drain the WAL so reads come from the segment"
    );
    assert!(
        !persisted_pax_files(&server).is_empty(),
        "flush must have produced a PAX segment: {:?}",
        persisted_files(&server)
    );

    for (i, want) in written.iter().enumerate() {
        let got = read(format!("rec-{i}")).await;
        assert_eq!(
            bits(&got),
            bits(want),
            "POST-FLUSH rec-{i} is not the written f32 (TD-READFID-1): got {got:?} want {want:?}"
        );
    }
}

/// TD-READFID-2: the exact-f32 tier must SURVIVE compaction on the production
/// path. Compaction inputs reach the tier predicates as `file://{abs}` URLs;
/// before the fix the predicates `std::fs::read` those URLs, fail, and conclude
/// "no input has the tier", so the merged segment was written lossy and an
/// `fp32` collection re-lossified at its first compaction.
///
/// Four forced flushes stay below the background L0 threshold. The explicit
/// operator FULL compaction (the same entry point as `COMPACT TABLE`) then
/// merges those segments into one and reports the pass it completed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn v2_fp32_point_read_is_byte_exact_after_compaction() {
    let server = TestPgServer::start().await.expect("server start");
    let http = http_client();
    let base = server.rest_url();
    let name = unique_name("v2_fp32_cmp");
    let dim: usize = 8;
    let flushes: usize = 4;
    let per_flush: usize = 3;

    let create = http
        .post(format!("{base}/api/v2/collections"))
        .json(&json!({
            "name": name,
            "dimension": dim,
            "engine": "sst",
            "distance_metric": "euclidean",
            "canonical_embedding_precision": "fp32",
        }))
        .send()
        .await
        .expect("create");
    let create_status = create.status();
    let create_body = create.text().await.expect("create response body");
    assert!(
        create_status.is_success(),
        "create: {create_status} {create_body}"
    );

    let written: Vec<Vec<f32>> = (0..flushes * per_flush)
        .map(|i| {
            (0..dim)
                .map(|j| ((i * dim + j) as f32 * 0.017_291).cos() * 0.613 + j as f32 * 0.011)
                .collect()
        })
        .collect();

    for flush in 0..flushes {
        let records: Vec<serde_json::Value> = (flush * per_flush..(flush + 1) * per_flush)
            .map(|i| json!({ "id": format!("rec-{i}"), "vector": written[i] }))
            .collect();
        let insert = http
            .post(format!("{base}/api/v2/collections/{name}/records/batch"))
            .json(&json!({ "records": records }))
            .send()
            .await
            .expect("insert");
        assert!(
            insert.status().is_success(),
            "insert: {} {}",
            insert.status(),
            insert.text().await.unwrap_or_default()
        );
        force_flush(&server, &name).await.expect("force flush");
    }

    // This bit-exact read test needs one merged segment. Request a FULL
    // cross-level collapse, since a plain compaction pass can leave
    // multiple segments after background compaction has run.
    let compact = http
        .post(format!(
            "{}/api/v2/collections/{}/compact",
            server.rest_url(),
            name
        ))
        .json(&json!({"full": true, "target_segments": 1}))
        .send()
        .await
        .expect("compact request");
    let compact_status = compact.status();
    let compact_body = compact.text().await.expect("compact response body");
    assert!(
        compact_status.is_success(),
        "compact: {compact_status} {compact_body}"
    );
    let compact: serde_json::Value = serde_json::from_str(&compact_body).expect("compact response");
    assert_eq!(
        compact["segments_before"].as_u64(),
        Some(flushes as u64),
        "{compact}"
    );
    assert!(
        compact["passes"].as_u64().is_some_and(|passes| passes > 0),
        "{compact}"
    );
    assert_eq!(compact["segments_after"].as_u64(), Some(1), "{compact}");
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    let merged = loop {
        let pax = persisted_pax_files(&server);
        if pax.len() == 1 {
            break pax[0].clone();
        }
        assert!(
            std::time::Instant::now() < deadline,
            "compaction never merged the {flushes} flushed segments: {pax:?}"
        );
        sleep(Duration::from_millis(250)).await;
    };

    let merged_bytes = std::fs::read(&merged).expect("read merged segment");
    let merged_is_exact =
        proximadb::storage::engines::sst::segment_format::pax_segment_has_exact_vector_authority(
            &merged_bytes,
        );

    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let mut mismatches = Vec::new();
    for (i, want) in written.iter().enumerate() {
        let id = format!("rec-{i}");
        let resp = http
            .get(format!("{base}/api/v2/collections/{name}/records/{id}"))
            .send()
            .await
            .expect("get");
        let status = resp.status();
        let body: serde_json::Value = resp.json().await.expect("get json");
        assert!(status.is_success(), "get {id}: {status} {body}");
        let got: Vec<f32> = body
            .get("vector")
            .and_then(|v| v.as_array())
            .unwrap_or_else(|| panic!("get {id}: no vector in {body}"))
            .iter()
            .map(|x| x.as_f64().expect("numeric component") as f32)
            .collect();
        if bits(&got) != bits(want) {
            mismatches.push(format!("{id}: got {got:?} want {want:?}"));
        }
    }
    assert!(
        merged_is_exact && mismatches.is_empty(),
        "POST-COMPACTION fp32 fidelity lost (TD-READFID-2): merged segment {merged} \
         has_exact_authority={merged_is_exact}; {} of {} records differ: {mismatches:#?}",
        mismatches.len(),
        written.len()
    );
}

/// TD-COMPACT-15: the compact response carries full provenance — segment
/// counts, passes, stop reason, and MEASURED bytes/duration — and accepts
/// the per-request `target_segments` override (validated > 0). The first
/// test to pin the REST response shape (the endpoint is deliberately
/// off-spec, so nothing else guards it).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn v2_compact_full_response_reports_provenance_and_target_override() {
    let server = TestPgServer::start().await.expect("server start");
    let http = http_client();
    let base = server.rest_url();
    let name = unique_name("v2_cmp_prov");
    let dim: usize = 8;

    let create = http
        .post(format!("{base}/api/v2/collections"))
        .json(&json!({
            "name": name,
            "dimension": dim,
            "engine": "sst",
            "distance_metric": "euclidean",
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

    // Four flush rounds stay UNDER the L0 count threshold (5): the
    // background policy never fires, so the fixture deterministically
    // holds 4 segments when FULL runs.
    let flushes: usize = 4;
    for flush in 0..flushes {
        let records: Vec<serde_json::Value> = (0..3)
            .map(|i| {
                let i = flush * 3 + i;
                json!({
                    "id": format!("rec-{i}"),
                    "vector": (0..dim).map(|j| (i * dim + j) as f32 * 0.017).collect::<Vec<f32>>(),
                })
            })
            .collect();
        let insert = http
            .post(format!("{base}/api/v2/collections/{name}/records/batch"))
            .json(&json!({ "records": records }))
            .send()
            .await
            .expect("insert");
        assert!(insert.status().is_success());
        force_flush(&server, &name).await.expect("force flush");
    }

    // Zero is rejected with an actionable error, not silently clamped.
    let bad = http
        .post(format!("{base}/api/v2/collections/{name}/compact"))
        .json(&json!({"full": true, "target_segments": 0}))
        .send()
        .await
        .expect("reject zero target");
    assert!(
        !bad.status().is_success(),
        "target_segments=0 must be rejected: {}",
        bad.text().await.unwrap_or_default()
    );

    let compact = http
        .post(format!("{base}/api/v2/collections/{name}/compact"))
        .json(&json!({"full": true, "target_segments": 2}))
        .send()
        .await
        .expect("compact request");
    let status = compact.status();
    let body: serde_json::Value = compact.json().await.expect("compact json");
    assert!(status.is_success(), "compact: {status} {body}");

    // The provenance contract: every key present, counts consistent with
    // the on-disk geometry, bytes measured (not zero) once a pass ran.
    assert_eq!(body["full"], json!(true), "echoes the request mode");
    let before = body["segments_before"].as_u64().expect("segments_before");
    let after = body["segments_after"].as_u64().expect("segments_after");
    assert!(before >= 3, "multi-segment fixture, got {before}");
    // 2, not 1: the config default is 1, so only a NON-default target
    // proves the per-request override reaches the engine, and only a stop
    // above 1 exercises the follow-up floor end to end (#2418 review round
    // 14). The 4-segment fixture must land on exactly 2, not 1.
    assert_eq!(
        after, 2,
        "target_segments=2 must stop at exactly two: {body}"
    );
    assert!(
        body["passes"].as_u64().unwrap_or(0) >= 1,
        "at least one pass"
    );
    assert_eq!(body["reached_target"], json!(true));
    assert!(
        body["stop_reason"].is_null(),
        "no stop reason when the target is met: {body}"
    );
    assert!(body["pending_files"].is_u64(), "pending_files reported");
    assert!(
        body["bytes_read"].as_u64().unwrap_or(0) > 0,
        "measured bytes_read: {body}"
    );
    assert!(
        body["bytes_written"].as_u64().unwrap_or(0) > 0,
        "measured bytes_written: {body}"
    );
    // Presence, not magnitude: the duration truncates to whole
    // milliseconds, so a sub-ms compaction legitimately reports 0.
    assert!(body["duration_ms"].is_u64(), "duration_ms reported: {body}");
    assert_eq!(
        persisted_pax_files(&server).len(),
        after as usize,
        "the summary matches the on-disk segment count"
    );
}

// ---------------------------------------------------------------------------
// Filtered vector search: read-after-write correctness (mandate 16a/16d).
//
// The filtered path merges the WAL leg with flushed PAX storage. The WAL leg
// pre-prunes batches with a per-batch metadata bloom filter on conjunctive
// `Equals` conditions, and evaluates the predicate per record. Tombstones
// and superseding versions carry props that never match the queried value,
// so a filtered query must still see them — otherwise the stale flushed copy
// wins the merge. The reinsert test pins the opposite hazard: an older
// tombstone must not hide a newer copy.
// ---------------------------------------------------------------------------

/// A fresh server plus a uniquely-named SST collection with a filterable
/// integer `cat` column.
async fn filterable_fixture(prefix: &str) -> (TestPgServer, reqwest::Client, String, String) {
    let server = TestPgServer::start().await.expect("server start");
    let http = http_client();
    let base = server.rest_url();
    let name = unique_name(prefix);
    let create = http
        .post(format!("{base}/api/v2/collections"))
        .json(&json!({
            "name": name, "dimension": 2, "engine": "sst", "enable_proxima_record": true,
            "schema": {
                "columns": [
                    { "name": "cat", "data_type": "integer", "indexed": true, "filterable": true }
                ],
                "enforcement": "hybrid",
                "allow_additional_fields": true
            }
        }))
        .send()
        .await
        .expect("create");
    let status = create.status();
    let body = create.text().await.expect("create body");
    assert!(status.is_success(), "create: {status} {body}");
    (server, http, base, name)
}

/// Upsert one `cat`-tagged record at `[0.0, y]`.
async fn put(http: &reqwest::Client, base: &str, name: &str, id: &str, y: f32, cat: i64) {
    upsert(
        http,
        base,
        name,
        json!([{ "id": id, "vector": [0.0, y], "props": { "cat": cat } }]),
    )
    .await;
}

async fn delete_record(http: &reqwest::Client, base: &str, name: &str, id: &str) {
    let delete = http
        .delete(format!("{base}/api/v2/collections/{name}/records/{id}"))
        .send()
        .await
        .expect("delete");
    assert!(delete.status().is_success(), "delete: {}", delete.status());
}

/// Assert a filtered `cat = cat` search returns exactly `want`.
async fn assert_filtered(
    http: &reqwest::Client,
    base: &str,
    name: &str,
    cat: i64,
    want: &[&str],
    why: &str,
) {
    let (got, body) = filtered_search_ids(http, base, name, cat).await;
    let want: BTreeSet<String> = want.iter().map(|s| s.to_string()).collect();
    assert_eq!(got, want, "{why}: {body}");
}

async fn upsert(http: &reqwest::Client, base: &str, name: &str, records: serde_json::Value) {
    let resp = http
        .post(format!("{base}/api/v2/collections/{name}/records/batch"))
        .json(&json!({ "records": records, "upsert": true }))
        .send()
        .await
        .expect("upsert");
    let status = resp.status();
    let body = resp.text().await.unwrap_or_default();
    assert!(status.is_success(), "upsert: {status} {body}");
}

async fn filtered_search_ids(
    http: &reqwest::Client,
    base: &str,
    name: &str,
    cat: i64,
) -> (BTreeSet<String>, serde_json::Value) {
    let resp = http
        .post(format!("{base}/api/v2/collections/{name}/search"))
        .json(&json!({
            "vector": [0.0, 0.0],
            "top_k": 10,
            "filters": [{ "field": "cat", "op": "eq", "value": cat }]
        }))
        .send()
        .await
        .expect("filtered search");
    let status = resp.status();
    let body: serde_json::Value = resp.json().await.expect("search json");
    assert!(status.is_success(), "filtered search: {status} {body}");
    let hits = body
        .get("results")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    (ids(&hits), body)
}

/// R1: a record deleted after flush must not reappear in a FILTERED search.
/// The tombstone batch carries no props, so a metadata bloom built from props
/// can never contain `cat=3`; skipping that batch hides the tombstone.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn filtered_search_hides_a_record_deleted_after_flush() {
    let (server, http, base, name) = filterable_fixture("flt_del").await;
    put(&http, &base, &name, "keep", 0.0, 3).await;
    put(&http, &base, &name, "gone", 0.1, 3).await;
    sleep(Duration::from_millis(500)).await;
    force_flush(&server, &name).await.expect("force flush");
    assert!(
        !persisted_pax_files(&server).is_empty(),
        "setup: flush must publish a PAX segment; files: {:?}",
        persisted_files(&server)
    );
    delete_record(&http, &base, &name, "gone").await;
    assert_filtered(
        &http,
        &base,
        &name,
        3,
        &["keep"],
        "a record deleted after flush must not be resurrected by a FILTERED search",
    )
    .await;
}

/// R2: an update that moves a flushed record OUT of the predicate must hide
/// the stale flushed copy from a filtered search. The newer WAL version does
/// not match `cat=3`, so a per-record filter skips it, and the older flushed
/// copy (which still matches) must not win the merge.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn filtered_search_hides_a_flushed_record_updated_out_of_the_predicate() {
    let (server, http, base, name) = filterable_fixture("flt_upd").await;
    put(&http, &base, &name, "stay", 0.0, 3).await;
    put(&http, &base, &name, "moved", 0.1, 3).await;
    sleep(Duration::from_millis(500)).await;
    force_flush(&server, &name).await.expect("force flush");
    // Unflushed newer version of `moved` with cat=5.
    put(&http, &base, &name, "moved", 0.1, 5).await;
    sleep(Duration::from_millis(300)).await;
    assert_filtered(
        &http,
        &base,
        &name,
        3,
        &["stay"],
        "the stale flushed copy of an updated record must not match the old predicate",
    )
    .await;
    assert_filtered(
        &http,
        &base,
        &name,
        5,
        &["moved"],
        "the new version must match the new predicate",
    )
    .await;
}

/// Guard for any R1/R2 fix: a STALE retained tombstone must not hide a newer
/// flushed re-insert from a filtered search (flush retains tombstone-only
/// batches — TD-USUB-1 — so after delete → re-insert → flush the memtable
/// still holds the old tombstone).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn filtered_search_returns_a_record_reinserted_after_delete_and_flush() {
    let (server, http, base, name) = filterable_fixture("flt_reins").await;
    put(&http, &base, &name, "phoenix", 0.0, 3).await;
    sleep(Duration::from_millis(300)).await;
    force_flush(&server, &name).await.expect("flush 1");
    delete_record(&http, &base, &name, "phoenix").await;
    sleep(Duration::from_millis(300)).await;
    put(&http, &base, &name, "phoenix", 0.0, 3).await;
    sleep(Duration::from_millis(300)).await;
    force_flush(&server, &name).await.expect("flush 2");
    assert_filtered(
        &http,
        &base,
        &name,
        3,
        &["phoenix"],
        "a record re-inserted after delete and flush must be visible to a filtered search",
    )
    .await;
}

/// TD-FPRUNE-1 PR-E smoke: with Region E writes on, a real flush writes the
/// filter columns into the PAX segment, and a filtered REST search after the
/// flush is answered from them — same results as the full-row path.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn filtered_search_after_flush_is_answered_from_region_e() {
    // SAFETY: nextest runs each test in its own process, before any server
    // thread reads the gate.
    unsafe {
        std::env::set_var("PROXIMADB_PAX_WRITE_FILTER_REGION", "1");
    }
    let (server, http, base, name) = filterable_fixture("flt_region_e").await;
    let mut want = Vec::new();
    for i in 0..40i64 {
        let id = format!("r{i}");
        put(&http, &base, &name, &id, i as f32 * 0.01, i % 5).await;
        if i % 5 == 3 {
            want.push(id);
        }
    }
    sleep(Duration::from_millis(500)).await;
    force_flush(&server, &name).await.expect("force flush");
    let files = persisted_pax_files(&server);
    let with_region_e = files
        .iter()
        .filter_map(|f| std::fs::read(f).ok())
        .filter_map(|bytes| {
            proximadb_storage_common::segment_layout::SegmentFooterIndex::locate_in_segment(&bytes)
                .ok()
                .flatten()
        })
        .filter(|footer| footer.filter_region.is_some())
        .count();
    assert!(
        with_region_e > 0,
        "flush must write Region E; files: {files:?}"
    );

    let before = proximadb::storage::engines::sst::metrics::STAGE_F_REGION_E.get();
    let want: Vec<&str> = want.iter().map(String::as_str).collect();
    assert_filtered(
        &http,
        &base,
        &name,
        3,
        &want,
        "a filtered search over a Region-E segment returns exactly the matches",
    )
    .await;
    assert!(
        proximadb::storage::engines::sst::metrics::STAGE_F_REGION_E.get() > before,
        "the filtered search must be answered from Region E"
    );
}

fn deterministic_vec(index: usize, dim: usize) -> Vec<f32> {
    let mut state: u64 = (index as u64)
        .wrapping_add(1)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (0..dim)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f32 / (1u64 << 53) as f32) * 2.0 - 1.0
        })
        .collect()
}

async fn flight_flush_collection(
    flight_port: u16,
    collection_name: &str,
    tenant: Option<&str>,
) -> anyhow::Result<()> {
    use arrow_flight::flight_service_client::FlightServiceClient;
    use futures::TryStreamExt;
    let endpoint = format!("http://127.0.0.1:{flight_port}");
    let channel = tonic::transport::Endpoint::from_shared(endpoint)?
        .connect()
        .await?;
    let mut client = FlightServiceClient::new(channel);
    let action = arrow_flight::Action {
        r#type: "flush_collection".to_string(),
        body: serde_json::to_vec(&json!({ "collection_id": collection_name }))?.into(),
    };
    let mut req = tonic::Request::new(action);
    if let Some(t) = tenant {
        req.metadata_mut().insert("x-tenant-id", t.parse()?);
    }
    let stream = client.do_action(req).await?;
    let _: Vec<_> = stream.into_inner().try_collect().await?;
    Ok(())
}

fn spawn_phase2_process(test_name: &str, dir: &std::path::Path, collection_name: &str) {
    let output = std::process::Command::new(std::env::current_exe().expect("current_exe"))
        .args(["--exact", test_name, "--nocapture"])
        .env("TD_SST_1_PHASE2_DIR", dir)
        .env("TD_SST_1_PHASE2_COLL", collection_name)
        .output()
        .expect("spawn phase2 process");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "phase2 process for {test_name} failed ({}):\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}",
        output.status
    );
}

async fn create_collection_ok(
    http: &reqwest::Client,
    base: &str,
    tenant: Option<&str>,
    payload: serde_json::Value,
    label: &str,
) {
    let mut req = http
        .post(format!("{base}/api/v2/collections"))
        .json(&payload);
    if let Some(t) = tenant {
        req = req.header("x-tenant-id", t);
    }
    let resp = req.send().await.expect("create collection");
    let st = resp.status();
    let body = resp.text().await.unwrap_or_default();
    assert!(st.is_success(), "{label}: {st} {body}");
}

#[allow(clippy::too_many_arguments)]
async fn search_assert_clean(
    http: &reqwest::Client,
    base: &str,
    name: &str,
    tenant: Option<&str>,
    query: Vec<f32>,
    top_k: usize,
    deleted_ids: &BTreeSet<String>,
    must_contain: Option<&str>,
    label: &str,
) {
    let mut req = http
        .post(format!("{base}/api/v2/collections/{name}/search"))
        .json(&json!({ "vector": query, "top_k": top_k }));
    if let Some(t) = tenant {
        req = req.header("x-tenant-id", t);
    }
    let resp = req.send().await.expect("search request");
    let st = resp.status();
    let text = resp.text().await.expect("search body");
    assert!(st.is_success(), "{label} failed with {st}: {text}");
    let parsed: serde_json::Value = serde_json::from_str(&text).expect("search json");
    let got = ids(parsed["results"].as_array().expect("results"));
    let leaked: Vec<_> = got.intersection(deleted_ids).cloned().collect();
    assert!(
        leaked.is_empty(),
        "{label} leaked deleted ids: {leaked:?} (all got={got:?})"
    );
    if let Some(expected_id) = must_contain {
        assert!(
            got.contains(expected_id),
            "{label} missing live control row {expected_id}; got={got:?}"
        );
    }
}

async fn start_phase1_dir_server() -> (tempfile::TempDir, TestPgServer, String) {
    let tmp = tempfile::tempdir().expect("tempdir");
    let server = TestPgServer::start_in_dir(tmp.path().to_path_buf())
        .await
        .expect("server start");
    let base = server.rest_url();
    (tmp, server, base)
}

async fn run_td_sst_1_tombstone_replay_scenario(
    test_name: &str,
    canonical_embedding_precision: Option<&str>,
) {
    let http = http_client();
    let dim: usize = 32;
    let total: usize = 300;
    let deleted_ids: BTreeSet<String> = (0..total).step_by(5).map(|i| format!("r{i:04}")).collect();
    assert_eq!(deleted_ids.len(), 60);

    if let Ok(phase2_dir) = std::env::var("TD_SST_1_PHASE2_DIR") {
        let name = std::env::var("TD_SST_1_PHASE2_COLL").expect("phase2 collection name");
        let server = TestPgServer::start_in_dir(std::path::PathBuf::from(&phase2_dir))
            .await
            .expect("phase2 server start");
        let base = server.rest_url();

        for probe_idx in (0..total).filter(|i| i % 5 != 0).step_by(2) {
            let expected = format!("r{probe_idx:04}");
            search_assert_clean(
                &http,
                &base,
                &name,
                None,
                deterministic_vec(probe_idx, dim),
                20,
                &deleted_ids,
                Some(&expected),
                &format!("{test_name} post-restart live probe={probe_idx}"),
            )
            .await;
        }
        for deleted_idx in (0..total).step_by(5) {
            search_assert_clean(
                &http,
                &base,
                &name,
                None,
                deterministic_vec(deleted_idx, dim),
                10,
                &deleted_ids,
                None,
                &format!("{test_name} post-restart deleted probe={deleted_idx}"),
            )
            .await;
        }
        server.shutdown().await;
        return;
    }

    let (tmp, server, base) = start_phase1_dir_server().await;
    let name = unique_name(test_name);

    let mut create_body = json!({
        "name": name,
        "dimension": dim,
        "engine": "sst",
        "distance_metric": "euclidean",
        "enable_proxima_record": true,
    });
    if let Some(prec) = canonical_embedding_precision {
        create_body["canonical_embedding_precision"] = json!(prec);
    }
    create_collection_ok(&http, &base, None, create_body, test_name).await;

    let records: Vec<serde_json::Value> = (0..total)
        .map(|i| {
            json!({
                "id": format!("r{i:04}"),
                "vector": deterministic_vec(i, dim),
                "props": { "idx": i as i64 },
            })
        })
        .collect();
    upsert(&http, &base, &name, json!(records)).await;
    force_flush(&server, &name).await.expect("flush inserts");

    for id in &deleted_ids {
        delete_record(&http, &base, &name, id).await;
    }
    force_flush(&server, &name).await.expect("flush deletes");

    for probe_idx in [1usize, 7, 42, 101, 253] {
        let expected = format!("r{probe_idx:04}");
        search_assert_clean(
            &http,
            &base,
            &name,
            None,
            deterministic_vec(probe_idx, dim),
            50,
            &deleted_ids,
            Some(&expected),
            &format!("{test_name} pre-restart probe={probe_idx}"),
        )
        .await;
    }

    server.shutdown().await;
    spawn_phase2_process(test_name, tmp.path(), &name);
}

/// TD-SST-1: small fp32 collection (`canonical_embedding_precision = "fp32"`),
/// 300 rows of 32 dims, flush after inserts, delete every 5th row (60 deletes),
/// flush after deletes, real cross-process server restart, search with default
/// Adaptive mode.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn td_sst_1_fp32_exact_search_survives_tombstone_replay_restart() {
    run_td_sst_1_tombstone_replay_scenario(
        "td_sst_1_fp32_exact_search_survives_tombstone_replay_restart",
        Some("fp32"),
    )
    .await;
}

/// TD-SST-1 control: same lifecycle on a default-precision collection (no fp32
/// declaration, no tier tag, default RaBitQ base) across a REAL process restart.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn td_sst_1_default_precision_control_survives_tombstone_replay_restart() {
    run_td_sst_1_tombstone_replay_scenario(
        "td_sst_1_default_precision_control_survives_tombstone_replay_restart",
        None,
    )
    .await;
}

/// TD-SST-1 sibling experiment: three tenants each owning a collection named
/// `x` with 4-dim vectors and `X-Tenant-ID` on every request; insert, flush,
/// delete, flush, REAL cross-process restart; verify GET returns 404 AND search
/// returns 0 deleted records for every tenant.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn td_sst_1_three_tenants_4dim_same_name_tombstone_replay_restart() {
    let http = http_client();
    let tenants = ["tenant_alpha", "tenant_beta", "tenant_gamma"];
    let name = "x";
    let dim: usize = 4;

    if let Ok(phase2_dir) = std::env::var("TD_SST_1_PHASE2_DIR") {
        let server = TestPgServer::start_in_dir(std::path::PathBuf::from(&phase2_dir))
            .await
            .expect("phase2 server start");
        let base = server.rest_url();

        for (t_idx, tenant) in tenants.iter().enumerate() {
            let deleted: BTreeSet<String> = [format!("t{t_idx}_r0"), format!("t{t_idx}_r5")]
                .into_iter()
                .collect();
            for del_id in &deleted {
                let get = http
                    .get(format!("{base}/api/v2/collections/{name}/records/{del_id}"))
                    .header("x-tenant-id", *tenant)
                    .send()
                    .await
                    .expect("get deleted");
                assert_eq!(
                    get.status().as_u16(),
                    404,
                    "tenant={tenant} GET deleted {del_id} must be 404, got {}",
                    get.status()
                );
            }
            for probe_i in [0usize, 5, 1, 7] {
                let must_contain =
                    (probe_i != 0 && probe_i != 5).then(|| format!("t{t_idx}_r{probe_i}"));
                search_assert_clean(
                    &http,
                    &base,
                    name,
                    Some(tenant),
                    deterministic_vec(t_idx * 100 + probe_i, dim),
                    10,
                    &deleted,
                    must_contain.as_deref(),
                    &format!("3-tenant restart tenant={tenant} probe={probe_i}"),
                )
                .await;
            }
        }
        server.shutdown().await;
        return;
    }

    let (tmp, server, base) = start_phase1_dir_server().await;

    for (t_idx, tenant) in tenants.iter().enumerate() {
        create_collection_ok(
            &http,
            &base,
            Some(tenant),
            json!({
                "name": name,
                "dimension": dim,
                "engine": "sst",
                "distance_metric": "euclidean",
                "enable_proxima_record": true,
            }),
            &format!("create for {tenant}"),
        )
        .await;

        let records: Vec<serde_json::Value> = (0..10)
            .map(|i| {
                json!({
                    "id": format!("t{t_idx}_r{i}"),
                    "vector": deterministic_vec(t_idx * 100 + i, dim),
                    "props": { "owner": tenant, "idx": i as i64 },
                })
            })
            .collect();
        let ins = http
            .post(format!("{base}/api/v2/collections/{name}/records/batch"))
            .header("x-tenant-id", *tenant)
            .json(&json!({ "records": records, "upsert": true }))
            .send()
            .await
            .expect("insert");
        assert!(
            ins.status().is_success(),
            "insert for {tenant}: {}",
            ins.status()
        );

        flight_flush_collection(server.flight_port, name, Some(tenant))
            .await
            .expect("flight flush inserts");

        for del_i in [0usize, 5] {
            let id = format!("t{t_idx}_r{del_i}");
            let del = http
                .delete(format!("{base}/api/v2/collections/{name}/records/{id}"))
                .header("x-tenant-id", *tenant)
                .send()
                .await
                .expect("delete");
            assert!(
                del.status().is_success(),
                "delete {id} for {tenant}: {}",
                del.status()
            );
        }
        flight_flush_collection(server.flight_port, name, Some(tenant))
            .await
            .expect("flight flush deletes");
    }

    server.shutdown().await;
    spawn_phase2_process(
        "td_sst_1_three_tenants_4dim_same_name_tombstone_replay_restart",
        tmp.path(),
        name,
    );
}

/// A damaged segment is not a lossy one: an exact search names the file and the
/// block, and does not advise a setting. The healthy file answers first.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn exact_search_names_a_damaged_block() {
    let server = TestPgServer::start().await.expect("server start");
    let (http, base) = server.rest_client().expect("REST client");
    let name = server.unique_name("damaged_exact");
    let dim: usize = 32;
    create_collection_ok(
        &http,
        &base,
        None,
        json!({
            "name": name,
            "dimension": dim,
            "engine": "sst",
            "enable_proxima_record": true,
            "pax_vector_quant": "rawf32",
            "index_policy": { "mode": "exact" },
        }),
        "create exact collection",
    )
    .await;
    let records: Vec<serde_json::Value> = (0..16)
        .map(|i| json!({ "id": format!("v{i}"), "vector": deterministic_vec(i, dim) }))
        .collect();
    upsert(&http, &base, &name, json!(records)).await;
    force_flush(&server, &name).await.expect("flush inserts");

    // Another vector each time, so that no cached answer is served.
    let search = |row: usize| {
        http.post(format!("{base}/api/v2/collections/{name}/search"))
            .json(&json!({ "vector": deterministic_vec(row, dim), "top_k": 5 }))
            .send()
    };
    let healthy = search(100).await.expect("search the healthy file");
    assert!(healthy.status().is_success(), "{}", healthy.status());

    let files = persisted_pax_files(&server);
    assert_eq!(files.len(), 1, "one flushed segment: {files:?}");
    let mut bytes = std::fs::read(&files[0]).expect("read the segment");
    let index = &bytes[..bytes.len() - 8];
    let index = proximadb_storage_common::pax_block::SegmentIndex::locate(index);
    let block = index.expect("a block index").blocks[0].clone();
    bytes[block.offset as usize + block.size as usize / 2] ^= 1;
    std::fs::write(&files[0], &bytes).expect("damage the segment");

    let damaged = search(101).await.expect("search the damaged file");
    let (status, text) = (damaged.status(), damaged.text().await.expect("body"));
    let file = files[0].rsplit('/').next().expect("a file name");
    assert!(
        status.is_server_error() && text.contains(file) && text.contains("PAX block 0"),
        "{status}: {text}"
    );
    assert!(!text.contains("pax_f32_tier"), "{text}");
}

/// TD-SST-1 negative control: an exact search over a genuinely lossy segment
/// (carrying vector rows and no raw-f32 tier) MUST still fail with the PR #1709
/// error message.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn td_sst_1_lossy_vector_segment_still_fails_exact_search() {
    let server = TestPgServer::start().await.expect("server start");
    let http = http_client();
    let base = server.rest_url();
    let name = unique_name("td_sst_1_lossy_neg");
    let dim: usize = 32;

    create_collection_ok(
        &http,
        &base,
        None,
        json!({
            "name": name,
            "dimension": dim,
            "engine": "sst",
            "distance_metric": "euclidean",
            "enable_proxima_record": true,
            "tags": ["pax_f32_tier:off"],
            "index_policy": { "mode": "exact" },
        }),
        "create lossy exact collection",
    )
    .await;

    let records: Vec<serde_json::Value> = (0..16)
        .map(|i| {
            json!({
                "id": format!("v{i}"),
                "vector": deterministic_vec(i, dim),
            })
        })
        .collect();
    upsert(&http, &base, &name, json!(records)).await;
    force_flush(&server, &name).await.expect("flush inserts");

    let resp = http
        .post(format!("{base}/api/v2/collections/{name}/search"))
        .json(&json!({
            "vector": deterministic_vec(0, dim),
            "top_k": 5,
        }))
        .send()
        .await
        .expect("exact search over lossy segment");
    let st = resp.status();
    let text = resp.text().await.expect("body");
    assert!(
        st.is_server_error(),
        "exact search over genuinely lossy vector segment must fail closed, got {st}: {text}"
    );
    assert!(
        text.contains("exact vector search requires authoritative raw-f32 values"),
        "expected PR #1709 authority message, got: {text}"
    );
}
