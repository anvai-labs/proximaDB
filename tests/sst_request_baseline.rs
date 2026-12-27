//! Opt-in SST request baseline over an isolated S3-compatible endpoint.
//! See the request receipt for the fixture, phases and exact query oracle.

use std::future::Future;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

#[path = "common/pg_server.rs"]
mod pg_server;
use pg_server::{TestPgServer, post_record_batch};

const DIM: usize = 64;
const ROWS_PER_FLUSH: usize = 2048;
const FLUSHES: usize = 3;
const QUERY_ROW: usize = 123;
const COLLECTION: &str = "sst_request_baseline";

fn vector(row: usize) -> Vec<f32> {
    let mut state = row as u64 + 1;
    (0..DIM)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 40) as f32 / (1 << 24) as f32
        })
        .collect()
}

fn now_ns() -> Result<u64> {
    Ok(SystemTime::now()
        .duration_since(UNIX_EPOCH)?
        .as_nanos()
        .try_into()?)
}

async fn phase<T>(name: &str, run: impl Future<Output = Result<T>>) -> Result<T> {
    let start_ns = now_ns()?;
    let result = run.await;
    println!(
        "SST_REQUEST_PHASE {}",
        json!({"phase": name, "start_ns": start_ns, "end_ns": now_ns()?, "ok": result.is_ok()})
    );
    result.with_context(|| name.to_string())
}

async fn provider_metrics(http: &reqwest::Client, base: &str, phase: &str) -> Result<()> {
    let start_ns = now_ns()?;
    let metrics = http
        .get(format!("{base}/metrics/prometheus"))
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;
    let samples: Vec<_> = metrics
        .lines()
        .filter(|line| line.starts_with("proximadb_object_store_provider_requests_total{"))
        .collect();
    println!(
        "SST_REQUEST_METRICS {}",
        json!({"phase": phase, "start_ns": start_ns, "end_ns": now_ns()?, "samples": samples})
    );
    Ok(())
}

async fn request_json(request: reqwest::RequestBuilder) -> Result<Value> {
    let response = request.send().await?;
    let status = response.status();
    let text = response.text().await?;
    ensure!(status.is_success(), "HTTP {status}: {text}");
    Ok(serde_json::from_str(&text)?)
}

fn exact_order(row_count: usize) -> Vec<String> {
    let query = vector(QUERY_ROW);
    let mut exact: Vec<_> = (0..row_count)
        .map(|row| {
            let distance = vector(row)
                .iter()
                .zip(&query)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>();
            (row, distance)
        })
        .collect();
    exact.sort_unstable_by(|(id_a, a), (id_b, b)| a.total_cmp(b).then(id_a.cmp(id_b)));
    exact
        .into_iter()
        .map(|(row, _)| format!("r{row}"))
        .collect()
}

async fn search(
    http: &reqwest::Client,
    collection: &str,
    name: &str,
    top_k: usize,
    vectors: bool,
    exact_order: &[String],
) -> Result<()> {
    let request = http.post(format!("{collection}/search")).json(&json!({
        "vector": vector(QUERY_ROW), "top_k": top_k, "nprobe": 4,
        "include_vector": vectors, "debug": true
    }));
    let reply = phase(name, request_json(request)).await?;
    let results = reply["results"].as_array().context("search results")?;
    ensure!(
        results.len() == top_k,
        "expected {top_k} hits, got {}",
        results.len()
    );
    let expected: std::collections::HashSet<_> =
        exact_order[..top_k].iter().map(String::as_str).collect();
    let recall = results
        .iter()
        .filter(|hit| hit["id"].as_str().is_some_and(|id| expected.contains(id)))
        .count() as f64
        / top_k as f64;
    println!(
        "SST_REQUEST_RESULT {}",
        json!({"phase": name, "top_k": top_k, "include_vector": vectors, "recall": recall,
              "ids": results.iter().map(|hit| hit["id"].as_str()).collect::<Vec<_>>(),
              "trace": reply.get("search_plan_trace"), "explain": reply.get("explain")})
    );
    ensure!(
        recall > 0.0,
        "no returned neighbor matched the exact oracle"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires an isolated S3-compatible endpoint and a new bucket prefix"]
async fn record_sst_request_baseline() -> Result<()> {
    let storage = std::env::var("SST_REQUEST_BASELINE_URI")?;
    ensure!(
        storage.starts_with("s3://"),
        "expected an S3 fixture prefix"
    );
    let endpoint = reqwest::Url::parse(&std::env::var("PROXIMADB_S3_ENDPOINT")?)?;
    ensure!(
        endpoint.scheme() == "http" && endpoint.host_str() == Some("127.0.0.1"),
        "benchmark endpoint must use loopback"
    );
    let single_exact = exact_order(ROWS_PER_FLUSH);
    let full_exact = exact_order(FLUSHES * ROWS_PER_FLUSH);
    let config = |config: &mut proximadb::core::Config| {
        config.storage.storage_locations[0].url = storage.clone();
        config.storage.mmap_enabled = false;
        config.storage.optimization.enable_mmap = false;
        if let Some(sst) = &mut config.storage.sst_config {
            sst.mmap_enabled = false;
        }
    };
    let server = phase("start", TestPgServer::start_with(config)).await?;
    let (http, base) = server.rest_client()?;
    let collection = format!("{base}/api/v2/collections/{COLLECTION}");
    provider_metrics(&http, &base, "start").await?;
    phase("create", async {
        request_json(
            http.post(format!("{base}/api/v2/collections"))
                .json(&json!({
                    "name": COLLECTION, "dimension": DIM, "engine": "sst",
                    "distance_metric": "euclidean", "enable_proxima_record": false,
                    "canonical_embedding_precision": "fp32", "tags": ["pax_f32_tier:on"]
                })),
        )
        .await
    })
    .await?;
    provider_metrics(&http, &base, "create").await?;
    for flush in 0..FLUSHES {
        phase(&format!("insert_{flush}"), async {
            let first = flush * ROWS_PER_FLUSH;
            let stop = first + ROWS_PER_FLUSH;
            for (batch, start) in (first..stop).step_by(256).enumerate() {
                let records = (start..(start + 256).min(stop))
                    .map(|row| json!({"id": format!("r{row}"), "vector": vector(row)}))
                    .collect();
                post_record_batch(&http, &base, COLLECTION, batch, records).await?;
            }
            tokio::time::sleep(Duration::from_millis(750)).await;
            Ok(())
        })
        .await?;
        let flush_phase = format!("flush_{flush}");
        phase(&flush_phase, server.db().force_flush_collection(COLLECTION)).await?;
        provider_metrics(&http, &base, &flush_phase).await?;
        if flush == 0 {
            let name = "single_segment_search";
            search(&http, &collection, name, 9, false, &single_exact).await?;
            provider_metrics(&http, &base, name).await?;
        }
    }
    let server = phase(
        "reopen",
        server.restart_with(Duration::from_millis(200), config),
    )
    .await?;
    let (http, base) = server.rest_client()?;
    let collection = format!("{base}/api/v2/collections/{COLLECTION}");
    provider_metrics(&http, &base, "reopen").await?;
    for (name, top_k, include_vector) in [
        ("first_search", 10, false),
        ("warm_search", 11, false),
        ("warm_with_vector", 12, true),
    ] {
        search(&http, &collection, name, top_k, include_vector, &full_exact).await?;
        provider_metrics(&http, &base, name).await?;
    }
    phase(
        "point_read",
        request_json(http.get(format!("{collection}/records/r{QUERY_ROW}"))),
    )
    .await?;
    provider_metrics(&http, &base, "point_read").await?;
    let compact = phase(
        "compact",
        request_json(
            http.post(format!("{collection}/compact"))
                .json(&json!({"full": true, "target_segments": 1})),
        ),
    )
    .await?;
    println!("SST_REQUEST_COMPACTION {compact}");
    ensure!(
        compact["segments_before"].as_u64() == Some(FLUSHES as u64)
            && compact["segments_after"].as_u64() == Some(1),
        "expected three input segments and one output: {compact}"
    );
    provider_metrics(&http, &base, "compact").await?;
    search(
        &http,
        &collection,
        "after_compaction",
        13,
        false,
        &full_exact,
    )
    .await?;
    provider_metrics(&http, &base, "after_compaction").await?;
    phase("shutdown", async {
        server.shutdown().await;
        Ok(())
    })
    .await
}
