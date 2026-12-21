//! ADR-104 D7 / TD-QTIER-4, end to end over REST v2. A collection opts into the
//! exact final polish with a tag, and the search result shows it: the row SQ8
//! ranks outside its top ten comes first, in the exact order.
//!
//! The join is the point. The tag travels REST create → collection config → the
//! engine's query context, and it is read when the query runs: nothing is written
//! differently at the flush. A tag dropped at any hop leaves the SQ8 order, which
//! the untagged collection of the same rows shows.
//!
//! One server per test function, from the shared `tests/common/pg_server.rs`
//! fixture. The storage lane runs this file by its `sst` name.

use std::time::Duration;

use proximadb::storage::engines::sst::metrics::PAX_POLISH_RESCORED;
use serde_json::{Value, json};
use tokio::time::sleep;

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::TestPgServer;

const DIM: usize = 32;
/// Enough rows for the cascade to serve the search.
const ROWS: usize = 2_000;
const QUERY: [f32; 2] = [503.0, 0.0];

/// A vector on the first two axes; the rest are zero.
fn on_axes(first: f32, second: f32) -> Vec<f32> {
    let mut vector = vec![0.0; DIM];
    vector[0] = first;
    vector[1] = second;
    vector
}

/// The rows, by id. SQ8 keeps one affine scale per segment, so rows one step
/// apart reconstruct to points that invert their true order: on an axis spanning
/// 0..=1000 the step is about 3.92, `r0` (500.5) and the ten decoys `d0`..`d9`
/// (501.6 down to 501.42) all quantize to 501.96, and `r1` (504) to 505.88. A
/// query at 503 is nearest to `r1` as it is (1 away), then the decoys (1.4 to
/// 1.58), then `r0` (2.5); as SQ8 sees it the decoys and `r0` are 1.04 away and
/// `r1` is 2.88. Every other row is at least 87 away from the query.
fn rows() -> Vec<(String, Vec<f32>)> {
    let mut rows: Vec<(String, Vec<f32>)> = vec![
        ("r0".to_string(), on_axes(500.5, 0.0)),
        ("r1".to_string(), on_axes(504.0, 0.0)),
        ("range".to_string(), vec![1000.0; DIM]),
    ];
    for decoy in 0..10usize {
        rows.push((
            format!("d{decoy}"),
            on_axes(501.6 - 0.02 * decoy as f32, 0.0),
        ));
    }
    for index in 0..(ROWS - rows.len()) {
        rows.push((
            format!("f{index}"),
            on_axes(
                20.0 + 4.0 * (index % 100) as f32,
                20.0 * (index / 100) as f32,
            ),
        ));
    }
    rows
}

/// The exact top-10 ids: by squared L2 to the query, ties by the rows' order.
fn exact_top_k(k: usize) -> Vec<String> {
    let mut order: Vec<(usize, f32)> = rows()
        .iter()
        .enumerate()
        .map(|(index, (_, vector))| {
            let distance: f32 = vector
                .iter()
                .zip(on_axes(QUERY[0], QUERY[1]))
                .map(|(a, b)| (a - b) * (a - b))
                .sum();
            (index, distance)
        })
        .collect();
    order.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    let rows = rows();
    order
        .into_iter()
        .take(k)
        .map(|(index, _)| rows[index].0.clone())
        .collect()
}

async fn create(http: &reqwest::Client, base: &str, name: &str, tags: Value) {
    let response = http
        .post(format!("{base}/api/v2/collections"))
        .json(&json!({
            "name": name,
            "dimension": DIM,
            "engine": "sst",
            "distance_metric": "euclidean",
            "enable_proxima_record": false,
            "tags": tags,
        }))
        .send()
        .await
        .expect("create send");
    let status = response.status();
    let body = response.text().await.unwrap_or_default();
    assert!(status.is_success(), "create {name}: {status} {body}");
}

/// Insert every row and flush them.
async fn insert_and_flush(http: &reqwest::Client, base: &str, server: &TestPgServer, name: &str) {
    let rows = rows();
    for (batch, chunk) in rows.chunks(250).enumerate() {
        let records: Vec<Value> = chunk
            .iter()
            .map(|(id, vector)| json!({ "id": id, "vector": vector }))
            .collect();
        pg_server::post_record_batch(http, base, name, batch, records)
            .await
            .expect("insert batch");
    }
    sleep(Duration::from_millis(750)).await;
    server
        .db()
        .force_flush_collection(name)
        .await
        .expect("flush");
}

/// The ids of one search's hits, nearest first. `top_k` is part of the request,
/// so a caller can ask the same question again without being answered from the
/// query cache.
async fn search(http: &reqwest::Client, base: &str, name: &str, top_k: usize) -> Vec<String> {
    let response = http
        .post(format!("{base}/api/v2/collections/{name}/search"))
        .json(&json!({
            "vector": on_axes(QUERY[0], QUERY[1]),
            "top_k": top_k,
        }))
        .send()
        .await
        .expect("search send");
    let status = response.status();
    let text = response.text().await.unwrap_or_default();
    assert!(status.is_success(), "search: {status} {text}");
    let body: Value = serde_json::from_str(&text).expect("search body");
    let hits = body
        .get("results")
        .or_else(|| body.get("matches"))
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("no results in {body}"));
    hits.iter()
        .map(|hit| {
            hit.get("id")
                .or_else(|| hit.get("record_id"))
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("a hit without an id in {body}"))
                .to_string()
        })
        .collect()
}

/// Search until `accepts` the answer, asking for a different `top_k` each time;
/// return the first answer it accepted. Right after a flush a search can come
/// back before the flushed segment serves it, so this waits for it, bounded.
async fn search_until(
    http: &reqwest::Client,
    base: &str,
    name: &str,
    accepts: impl Fn(&[String]) -> bool,
) -> Vec<String> {
    for attempt in 0..50usize {
        let ids = search(http, base, name, 10 + attempt).await;
        if accepts(&ids) {
            return ids;
        }
        sleep(Duration::from_millis(100)).await;
    }
    let ids = search(http, base, name, 10).await;
    panic!("no search of {name} was accepted within 5 s; the last answer was {ids:?}");
}

/// Whether the first ten are what the SQ8 rerank returns: no `r1` in them.
fn sq8_order(ids: &[String]) -> bool {
    ids.len() >= 10 && !ids.iter().take(10).any(|id| id == "r1")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_tag_names_a_polish_and_the_search_returns_the_exact_order() -> anyhow::Result<()> {
    let server = TestPgServer::start().await?;
    let (http, base) = server.rest_client()?;
    let plain = server.unique_name("exact_polish_plain");
    let polished = server.unique_name("exact_polish_tagged");
    create(&http, &base, &plain, json!([])).await;
    create(&http, &base, &polished, json!(["pax_rerank_polish:4"])).await;
    for name in [&plain, &polished] {
        insert_and_flush(&http, &base, &server, name).await;
    }

    // The control: the untagged collection ranks the decoys ahead of `r1`, which
    // its top ten never contains (`r0` ties with the decoys as SQ8 sees them, so
    // it may take one of the ten places).
    let sq8 = search_until(&http, &base, &plain, sq8_order).await;
    let decoys = sq8.iter().take(10).filter(|id| id.starts_with('d')).count();
    assert!(
        decoys >= 9,
        "the SQ8 order is decoys (and perhaps r0), never r1: {sq8:?}"
    );

    // The same rows, the same flush, one tag: the exact order.
    let rescored_before = PAX_POLISH_RESCORED.get();
    let exact = search_until(&http, &base, &polished, |ids| {
        ids.len() >= 10 && !sq8_order(ids) && PAX_POLISH_RESCORED.get() > rescored_before
    })
    .await;
    assert_eq!(exact[..10], exact_top_k(10)[..], "the polished top ten");

    server.shutdown().await;
    Ok(())
}
