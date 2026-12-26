//! TD-COMPACT-13: an approximate search that runs beside a compaction returns every row. It
//! returned fewer, or none, without an error, in 17 of 90 runs of this test. The same search is
//! sent twice, to show a short answer that was cached.
use serde_json::{Value, json};

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::{TestPgServer, post_record_batch};

const FLUSHES: usize = 5; // the default L0 threshold
const ROWS: usize = 5;
const SEARCHES: usize = 60;

fn at_angle(degrees: f32) -> Vec<f32> {
    let radians = degrees.to_radians();
    vec![radians.cos(), radians.sin(), 0.0, 0.0]
}

async fn hits(
    http: &reqwest::Client,
    base: &str,
    name: &str,
    vector: &[f32],
) -> Result<usize, String> {
    let response = http
        .post(format!("{base}/api/v2/collections/{name}/search"))
        .json(&json!({"vector": vector, "top_k": 30, "nprobe": 4}))
        .send()
        .await
        .expect("search");
    let status = response.status();
    let body: Value = response.json().await.expect("search body");
    if !status.is_success() {
        return Err(format!("{status} {body}"));
    }
    Ok(body["results"].as_array().expect("results").len())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_search_beside_a_compaction_returns_every_row() {
    let server = TestPgServer::start().await.expect("server start");
    let (http, base) = server.rest_client().expect("client");
    let name = "beside_compaction";
    let created = http
        .post(format!("{base}/api/v2/collections"))
        .json(
            &json!({"name": name, "dimension": 4, "engine": "sst", "distance_metric": "cosine",
                      "canonical_embedding_precision": "fp32"}),
        )
        .send()
        .await
        .expect("create");
    assert!(created.status().is_success(), "{:?}", created.text().await);
    for flush in 0..FLUSHES {
        let rows = (0..ROWS)
            .map(|n| json!({"id": format!("r{flush}_{n}"), "vector": at_angle((flush * ROWS + n) as f32 * 3.0)}))
            .collect();
        post_record_batch(&http, &base, name, flush, rows)
            .await
            .expect("insert");
        server
            .db()
            .force_flush_collection(name)
            .await
            .expect("flush");
    }
    // The fifth flush has just started a compaction. Every round has its own vector.
    let started = std::time::Instant::now();
    let mut wrong = Vec::new();
    for round in 0..SEARCHES {
        let vector = at_angle(0.1 + round as f32 / 10.0);
        let at = started.elapsed().as_millis();
        let first = hits(&http, &base, name, &vector).await;
        let again = hits(&http, &base, name, &vector).await;
        if first != Ok(FLUSHES * ROWS) || again != Ok(FLUSHES * ROWS) {
            wrong.push(format!(
                "round {round} at {at} ms: first {first:?}, again {again:?}"
            ));
        }
    }
    let took = started.elapsed().as_millis();
    // Does a short answer outlive the compaction?
    if !wrong.is_empty() {
        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
    }
    for line in wrong.iter_mut() {
        let round: usize = line.split(' ').nth(1).unwrap().parse().unwrap();
        let later = hits(&http, &base, name, &at_angle(0.1 + round as f32 / 10.0)).await;
        line.push_str(&format!(", 2 s later {later:?}"));
    }
    // The rounds prove nothing unless the compaction ran.
    let merged = || {
        let files = walkdir::WalkDir::new(server.data_dir())
            .into_iter()
            .flatten();
        files
            .map(|file| file.file_name().to_string_lossy().into_owned())
            .any(|name| name.starts_with("L1_") && name.ends_with(".pax"))
    };
    for _ in 0..300 {
        if merged() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
    assert!(merged(), "no compaction ran");
    assert!(
        wrong.is_empty(),
        "of {SEARCHES} rounds in {took} ms, wrong: {wrong:#?}"
    );
}
