//! ADR-104 D4 / TD-QTIER-3, end to end over REST v2: the shortlist fields on a
//! collection's `index_policy` and on a search request are accepted, validated and
//! carried through the whole server without being rejected or dropped.
//!
//! What this file observes is the boundary. The deeper fact — that a named multiplier
//! sizes the cascade's survivor pool and that it outranks the environment pin — is
//! proven where the cascade runs directly, not here: `a_named_multiplier_is_the_pinned_pool`
//! in the block-format tests and `shortlist_policy_takes_the_request_then_the_collection_
//! then_the_engine` in the SST engine tests. A small collection's REST search takes the
//! exact scan (the Adaptive router), which keeps no shortlist, so the explain carries no
//! shortlist section here and this file does not assert one.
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

/// A collection name unique per test run: the catalog is not scoped to a `TempDir`,
/// so a fixed name collides with the previous run.
fn unique_name(prefix: &str) -> String {
    format!(
        "{prefix}_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    )
}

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
) -> (reqwest::StatusCode, String) {
    let response = http
        .post(format!("{base}/api/v2/collections"))
        .json(&json!({
            "name": name,
            "dimension": DIM,
            "engine": "sst",
            "distance_metric": "cosine",
            "enable_proxima_record": false,
            "index_policy": policy,
        }))
        .send()
        .await
        .expect("create send");
    let status = response.status();
    let body = response.text().await.unwrap_or_default();
    (status, body)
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

/// One debug search with `extra` merged into the request body, returning the response
/// body.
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shortlist_fields_are_accepted_and_carried_across_create_and_search() -> anyhow::Result<()>
{
    let mut server = TestServer::start().await?;
    let base = format!("http://127.0.0.1:{}", server.rest_port);
    let http = http();

    // A collection names a multiplier and a probe count: accepted.
    let named = unique_name("shortlist_policy");
    let (status, body) = create_collection(
        &http,
        &base,
        &named,
        json!({ "shortlist_multiplier": 20, "nprobe": 4 }),
    )
    .await;
    assert!(status.is_success(), "create: {status} {body}");
    insert_and_flush(&mut server, &http, &base, &named).await?;

    // A search that names both is accepted and returns results with an explain.
    let searched = search(
        &http,
        &base,
        &named,
        json!({ "shortlist_multiplier": 5, "nprobe": 4 }),
    )
    .await?;
    let results = searched
        .get("results")
        .or_else(|| searched.get("matches"))
        .and_then(Value::as_array)
        .expect("a search returns results");
    assert!(!results.is_empty(), "the search returned nothing");
    assert!(
        searched.get("explain").is_some(),
        "debug=true returns an explain"
    );

    // The wire's `0` names nothing and is still accepted.
    let zeroed = search(&http, &base, &named, json!({ "shortlist_multiplier": 0 })).await?;
    assert!(
        zeroed
            .get("results")
            .and_then(Value::as_array)
            .is_some_and(|r| !r.is_empty()),
        "a zeroed multiplier still returns results"
    );

    server.db.shutdown().await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_index_policy_cannot_name_a_shortlist_for_an_exact_collection() -> anyhow::Result<()> {
    let mut server = TestServer::start().await?;
    let base = format!("http://127.0.0.1:{}", server.rest_port);
    let http = http();

    // The exact scan keeps no shortlist, so the combination is refused at the boundary.
    let (status, body) = create_collection(
        &http,
        &base,
        &unique_name("shortlist_policy_exact"),
        json!({ "mode": "exact", "shortlist_multiplier": 20 }),
    )
    .await;
    assert_eq!(status, reqwest::StatusCode::BAD_REQUEST, "{body}");
    assert!(body.contains("shortlist_multiplier"), "{body}");

    // `nprobe` is refused with `exact` too, and both are fine with an index mode.
    let (status, body) = create_collection(
        &http,
        &base,
        &unique_name("shortlist_policy_exact_nprobe"),
        json!({ "mode": "exact", "nprobe": 4 }),
    )
    .await;
    assert_eq!(status, reqwest::StatusCode::BAD_REQUEST, "{body}");
    assert!(body.contains("nprobe"), "{body}");

    server.db.shutdown().await?;
    Ok(())
}
