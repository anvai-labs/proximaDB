//! TD-SEARCH-5: a search over an indexed collection finds flushed rows however
//! many newer, unflushed rows there are.
//!
//! The in-memory index is empty after a restart. Rows that arrive afterwards
//! used to fill the candidate pool on their own, so the search never read the
//! segments and answered without the rows in them, with nothing to say so.
//!
//! TD-FLUSH-9: a flushed delete also takes the row out of the index.
#![cfg(feature = "axis")]

use std::time::Duration;

use serde_json::{Value, json};

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::{TestPgServer, post_record_batch};

const COLLECTION: &str = "partial_index";

/// A unit vector `degrees` away from the first axis.
fn at_angle(degrees: f32) -> Vec<f32> {
    let radians = degrees.to_radians();
    vec![radians.cos(), radians.sin(), 0.0, 0.0]
}

/// `count` rows between 40 and 80 degrees from the query.
fn far_rows(prefix: &str, count: usize) -> Vec<Value> {
    (0..count)
        .map(|n| {
            let degrees = 40.0 + 40.0 * n as f32 / count as f32;
            json!({"id": format!("{prefix}{n}"), "vector": at_angle(degrees)})
        })
        .collect()
}

/// The in-memory index is off by default.
fn with_the_index(config: &mut proximadb::core::config::Config) {
    config.storage.optimization.enable_axis_indexes = true;
}

/// `nprobe` makes the search approximate; an exact one never uses the index.
async fn nearest(http: &reqwest::Client, base: &str) -> Vec<String> {
    nearest_to(0.0, http, base).await
}

async fn nearest_to(degrees: f32, http: &reqwest::Client, base: &str) -> Vec<String> {
    search(
        json!({"vector": at_angle(degrees), "top_k": 3, "nprobe": 4}),
        http,
        base,
    )
    .await
}

async fn search(request: Value, http: &reqwest::Client, base: &str) -> Vec<String> {
    let response = http
        .post(format!("{base}/api/v2/collections/{COLLECTION}/search"))
        .json(&request)
        .send()
        .await
        .expect("search");
    let status = response.status();
    let body: Value = response.json().await.expect("search body");
    assert!(status.is_success(), "search: {status} {body}");
    body["results"]
        .as_array()
        .unwrap_or_else(|| panic!("results in {body}"))
        .iter()
        .map(|hit| hit["id"].as_str().unwrap_or_default().to_string())
        .collect()
}

async fn create(http: &reqwest::Client, base: &str) {
    let created = http
        .post(format!("{base}/api/v2/collections"))
        .json(&json!({
            "name": COLLECTION, "dimension": 4, "engine": "sst", "distance_metric": "cosine",
            "canonical_embedding_precision": "fp32",
            "index_configs": [{"algorithm": "hnsw", "is_primary": true}]
        }))
        .send()
        .await
        .expect("create");
    assert!(created.status().is_success(), "{:?}", created.text().await);
}

async fn delete(id: &str, http: &reqwest::Client, base: &str) {
    let deleted = http
        .delete(format!(
            "{base}/api/v2/collections/{COLLECTION}/records/{id}"
        ))
        .send()
        .await
        .expect("delete");
    assert!(deleted.status().is_success(), "{:?}", deleted.text().await);
}

async fn start_with_a_collection() -> (TestPgServer, reqwest::Client, String) {
    let server = TestPgServer::start_with(with_the_index)
        .await
        .expect("server start");
    let (http, base) = server.rest_client().expect("client");
    create(&http, &base).await;
    (server, http, base)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_flushed_delete_takes_the_row_out_of_the_index() {
    let (server, http, base) = start_with_a_collection().await;
    let mut rows = far_rows("far", 20);
    rows.push(json!({"id": "gone", "vector": at_angle(1.0)}));
    for row in &mut rows {
        row["props"] = json!({"kind": "a"});
    }
    post_record_batch(&http, &base, COLLECTION, 0, rows)
        .await
        .expect("insert");
    let flush = || async {
        let flushed = server.db().force_flush_collection(COLLECTION).await;
        flushed.expect("flush");
    };
    flush().await;
    // Every search has its own vector, so none is answered from the query cache. The first one
    // fills the index from the segment.
    for degrees in [0.1, 0.2] {
        assert_eq!(nearest_to(degrees, &http, &base).await[0], "gone");
    }

    delete("gone", &http, &base).await;
    let hits = nearest_to(0.3, &http, &base).await;
    assert!(!hits.contains(&"gone".to_string()), "unflushed: {hits:?}");
    flush().await;
    // The first search after the flush reads the index before the segment. A filtered one reads
    // the records beside it.
    let filtered = |degrees: f32| {
        json!({"vector": at_angle(degrees), "top_k": 3, "nprobe": 4,
               "filters": [{"field": "kind", "op": "eq", "value": "a"}]})
    };
    for request in [
        filtered(0.4),
        json!({"vector": at_angle(0.5), "top_k": 3, "nprobe": 4}),
    ] {
        let hits = search(request.clone(), &http, &base).await;
        assert_eq!(hits.len(), 3, "{request}: {hits:?}");
        assert!(!hits.contains(&"gone".to_string()), "{request}: {hits:?}");
    }

    // Rows that come later must not cut the index off from the older ones.
    post_record_batch(&http, &base, COLLECTION, 1, far_rows("late", 5))
        .await
        .expect("insert after the delete");
    flush().await;
    for degrees in [0.6, 0.7] {
        let hits = nearest_to(degrees, &http, &base).await;
        assert!(hits.contains(&"far0".to_string()), "{degrees}: {hits:?}");
        assert!(hits.contains(&"far1".to_string()), "{degrees}: {hits:?}");
    }

    // Most of the rows go, which also drops the index. The search answers are the rows that are left.
    // This is the fourth flush. A fifth would start a compaction, and a search that runs beside one
    // can miss rows (TD-COMPACT-13).
    for n in 2..18 {
        delete(&format!("far{n}"), &http, &base).await;
    }
    flush().await;
    for degrees in [0.8, 0.9] {
        let request = json!({"vector": at_angle(degrees), "top_k": 20, "nprobe": 4});
        let mut hits = search(request, &http, &base).await;
        hits.sort();
        let want = [
            "far0", "far1", "far18", "far19", "late0", "late1", "late2", "late3", "late4",
        ];
        assert_eq!(hits, want, "{degrees}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_flushed_row_is_found_after_a_restart_among_many_new_rows() {
    let (server, http, base) = start_with_a_collection().await;
    let mut rows = far_rows("old", 20);
    rows.push(json!({"id": "nearest", "vector": at_angle(1.0)}));
    post_record_batch(&http, &base, COLLECTION, 0, rows)
        .await
        .expect("insert before the flush");
    assert_eq!(nearest(&http, &base).await[0], "nearest", "before a flush");

    // The shutdown flushes: the new generation has the rows in segments only.
    let server = server
        .restart_with(Duration::from_millis(200), with_the_index)
        .await
        .expect("restart");
    let (http, base) = server.rest_client().expect("client");
    post_record_batch(&http, &base, COLLECTION, 1, far_rows("new", 400))
        .await
        .expect("insert after the restart");
    assert_eq!(
        nearest(&http, &base).await[0],
        "nearest",
        "400 unflushed rows, all farther away, must not hide the flushed one"
    );
}
