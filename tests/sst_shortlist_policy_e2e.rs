//! ADR-104 D4 / TD-QTIER-3, end to end over REST v2: a shortlist multiplier named on a
//! collection, and one named on a request, reach the SST engine, and EXPLAIN says which
//! one the query ran with.
//!
//! The joins are the point. A multiplier travels REST request → transport-neutral
//! request → service configuration → engine parameters → the cascade's pool. A field
//! dropped at any hop leaves the pool at the formula, and nothing below the HTTP
//! boundary would notice.
//!
//! One server per test function. The storage lane runs this file by its `sst` name.

use std::time::{Duration, Instant};

use proximadb::core::Config;
use proximadb::database::ProximaDB;
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::time::sleep;

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::free_port;

const DIM: usize = 32;
const ROWS: usize = 2_000;

struct TestServer {
    rest_port: u16,
    db: ProximaDB,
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
        let http = http();
        let health = format!("http://127.0.0.1:{rest_port}/health");
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            match http.get(&health).send().await {
                Ok(response) if response.status().is_success() => break,
                _ if Instant::now() > deadline => anyhow::bail!("REST not ready on {rest_port}"),
                _ => sleep(Duration::from_millis(100)).await,
            }
        }
        Ok(TestServer {
            rest_port,
            db,
            _tmp_data: tmp_data,
        })
    }
}

fn http() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .no_proxy()
        .build()
        .expect("an HTTP client")
}

/// Deterministic pseudo-random vector in `[-1, 1]`, as the ANN e2e tests build theirs.
fn gen_vec(seed: u64, dim: usize) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(1);
    (0..dim)
        .map(|_| {
            state ^= state >> 30;
            state = state.wrapping_mul(0xBF58476D1CE4E5B9);
            state ^= state >> 27;
            state = state.wrapping_mul(0x94D049BB133111EB);
            state ^= state >> 31;
            ((state >> 11) as f32 / (1u64 << 53) as f32) * 2.0 - 1.0
        })
        .collect()
}

async fn create_collection(
    http: &reqwest::Client,
    base: &str,
    name: &str,
    policy: Value,
) -> reqwest::Response {
    http.post(format!("{base}/api/v2/collections"))
        .json(&json!({
            "name": name,
            "dimension": DIM,
            "engine": "sst",
            "distance_metric": "cosine",
            "enable_proxima_record": false,
            // No declared fp32 precision: a collection this size that declares it takes
            // the exact scan, which keeps no shortlist.
            "index_policy": policy,
        }))
        .send()
        .await
        .expect("create send")
}

async fn insert_and_flush(
    server: &mut TestServer,
    http: &reqwest::Client,
    base: &str,
    name: &str,
) -> anyhow::Result<()> {
    for (batch, seeds) in (0..ROWS).collect::<Vec<_>>().chunks(250).enumerate() {
        let records: Vec<Value> = seeds
            .iter()
            .map(|&seed| json!({ "id": format!("r{seed}"), "vector": gen_vec(seed as u64, DIM) }))
            .collect();
        let response = http
            .post(format!("{base}/api/v2/collections/{name}/records/batch"))
            .json(&json!({ "records": records }))
            .send()
            .await
            .expect("insert send");
        let status = response.status();
        anyhow::ensure!(
            status.is_success(),
            "insert batch {batch}: {status} {}",
            response.text().await.unwrap_or_default()
        );
    }
    sleep(Duration::from_millis(750)).await;
    server.db.force_flush_collection(name).await?;
    Ok(())
}

/// One debug search of the collection with `extra` merged into the request body.
async fn search(
    http: &reqwest::Client,
    base: &str,
    name: &str,
    extra: Value,
) -> anyhow::Result<Value> {
    let mut body = json!({ "vector": gen_vec(7, DIM), "top_k": 10, "debug": true });
    for (key, value) in extra.as_object().expect("an object of request fields") {
        body[key.as_str()] = value.clone();
    }
    let response = http
        .post(format!("{base}/api/v2/collections/{name}/search"))
        .json(&body)
        .send()
        .await
        .expect("search send");
    let status = response.status();
    anyhow::ensure!(
        status.is_success(),
        "search: {status} {}",
        response.text().await.unwrap_or_default()
    );
    Ok(response.json().await?)
}

/// The lines of the explain's "Shortlist" section: what the engine says it ran with.
fn shortlist_lines(body: &Value) -> Vec<String> {
    body.pointer("/explain/sections")
        .and_then(Value::as_array)
        .expect("a debug response carries explain sections")
        .iter()
        .find(|section| section.get("header").and_then(Value::as_str) == Some("Shortlist"))
        .map(|section| {
            section["lines"]
                .as_array()
                .expect("section lines")
                .iter()
                .map(|line| line.as_str().expect("a line").to_string())
                .collect()
        })
        .unwrap_or_else(|| {
            panic!(
                "an approximate access reports its shortlist; sections: {:?}",
                body.pointer("/explain/sections")
            )
        })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_shortlist_multiplier_reaches_the_engine_from_the_collection_and_from_the_request()
-> anyhow::Result<()> {
    let mut server = TestServer::start().await?;
    let base = format!("http://127.0.0.1:{}", server.rest_port);
    let http = http();

    // 1. The collection names a multiplier.
    let named = "shortlist_policy_collection";
    let response =
        create_collection(&http, &base, named, json!({ "shortlist_multiplier": 20 })).await;
    let status = response.status();
    anyhow::ensure!(
        status.is_success(),
        "create: {status} {}",
        response.text().await.unwrap_or_default()
    );
    insert_and_flush(&mut server, &http, &base, named).await?;

    assert_eq!(
        shortlist_lines(&search(&http, &base, named, json!({})).await?),
        vec![
            "shortlist: top_k x 20 survivors per segment (collection)",
            "coarse probe: cost-derived cells per segment",
        ]
    );

    // 2. A multiplier on the request outranks the collection's.
    assert_eq!(
        shortlist_lines(&search(&http, &base, named, json!({ "shortlist_multiplier": 5 })).await?)
            [0],
        "shortlist: top_k x 5 survivors per segment (request)"
    );

    // 3. A count on the request is the probe's width; the collection's multiplier stands.
    assert_eq!(
        shortlist_lines(&search(&http, &base, named, json!({ "nprobe": 4 })).await?),
        vec![
            "shortlist: top_k x 20 survivors per segment (collection)",
            "coarse probe: 4 cells per segment, named by the query or its collection",
        ]
    );

    // 4. The wire's `0` names nothing.
    assert_eq!(
        shortlist_lines(&search(&http, &base, named, json!({ "shortlist_multiplier": 0 })).await?)
            [0],
        "shortlist: top_k x 20 survivors per segment (collection)"
    );

    // 5. A collection that names nothing runs the formula.
    let plain = "shortlist_policy_plain";
    let response = create_collection(&http, &base, plain, json!({})).await;
    let status = response.status();
    anyhow::ensure!(
        status.is_success(),
        "create: {status} {}",
        response.text().await.unwrap_or_default()
    );
    insert_and_flush(&mut server, &http, &base, plain).await?;
    assert_eq!(
        shortlist_lines(&search(&http, &base, plain, json!({})).await?),
        vec![
            "shortlist: the engine's formula, max(top_k x 100, 1% of the rows, 1000)",
            "coarse probe: cost-derived cells per segment",
        ]
    );

    server.db.shutdown().await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_index_policy_cannot_name_a_shortlist_for_an_exact_collection() -> anyhow::Result<()> {
    let mut server = TestServer::start().await?;
    let base = format!("http://127.0.0.1:{}", server.rest_port);
    let http = http();

    // The exact scan keeps no shortlist, so the combination is refused at the boundary.
    let response = create_collection(
        &http,
        &base,
        "shortlist_policy_exact",
        json!({ "mode": "exact", "shortlist_multiplier": 20 }),
    )
    .await;
    let status = response.status();
    let body = response.text().await.unwrap_or_default();
    assert_eq!(status, reqwest::StatusCode::BAD_REQUEST, "{body}");
    assert!(body.contains("shortlist_multiplier"), "{body}");

    server.db.shutdown().await;
    Ok(())
}
