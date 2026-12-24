//! TD-SEARCH-5: a search over an indexed collection finds flushed rows however
//! many newer, unflushed rows there are.
//!
//! The in-memory index is empty after a restart. Rows that arrive afterwards
//! used to fill the candidate pool on their own, so the search never read the
//! segments and answered without the rows in them, with nothing to say so.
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
    let response = http
        .post(format!("{base}/api/v2/collections/{COLLECTION}/search"))
        .json(&json!({"vector": at_angle(0.0), "top_k": 3, "nprobe": 4}))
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_flushed_row_is_found_after_a_restart_among_many_new_rows() {
    let server = TestPgServer::start_with(with_the_index)
        .await
        .expect("server start");
    let (http, base) = server.rest_client().expect("client");
    let created = http
        .post(format!("{base}/api/v2/collections"))
        .json(&json!({
            "name": COLLECTION, "dimension": 4, "engine": "sst", "distance_metric": "cosine",
            "index_configs": [{"algorithm": "hnsw", "is_primary": true}]
        }))
        .send()
        .await
        .expect("create");
    assert!(created.status().is_success(), "{:?}", created.text().await);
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
