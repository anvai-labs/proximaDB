//! Bytes at rest survive a graceful stop without waiting for a metering tick.
//!
//! Flush and compaction report their byte deltas to a ledger, and the 300 s
//! storage-snapshot tick folds that ledger into the catalog. A delta that is
//! still in the ledger when the server stops would be lost with the process,
//! so `ProximaDB::shutdown` folds the ledger in after the storage engine has
//! stopped. This boots a server, flushes, and stops it with the last flush's
//! delta still pending (no snapshot was taken), then boots a second server on
//! the same data directory and reads the figure: it equals the segment bytes
//! on disk, which include the last flush.
//!
//! One server per test function, and one function per file: the CI lane runs
//! this file with `cargo test --test <file> -- --test-threads=1`, so every
//! boot in it shares one process.

use std::net::TcpListener;
use std::path::Path;
use std::time::Duration;

use proximadb::core::Config;
use proximadb::database::ProximaDB;
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::time::sleep;

const DIM: usize = 8;
const TENANT: &str = "acme";
const DOCS: &str = "acme_shutdown_bytes";

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind port 0");
    let port = listener.local_addr().expect("local_addr").port();
    drop(listener);
    port
}

async fn boot(tmp: &TempDir) -> anyhow::Result<(ProximaDB, u16)> {
    let rest_port = free_port();
    let mut config = Config::default();
    config.server.bind_address = "127.0.0.1".to_string();
    config.server.port = rest_port;
    config.server.data_dir = tmp.path().to_path_buf();
    config.api.unified_mode = false;
    config.api.rest_port = rest_port;
    config.api.grpc_port = free_port();
    config.api.arrow_flight_port = free_port();
    config.api.pg_port = Some(free_port());
    config.storage.storage_locations = vec![proximadb::core::config::StorageLocation {
        url: format!("file://{}", tmp.path().display()),
        ..Default::default()
    }];
    config.storage.metadata_url = format!("file://{}/metadata", tmp.path().display());
    config.storage.wal_config.write_buffer_directory =
        format!("file://{}/wal", tmp.path().display());
    let mut db = ProximaDB::new(config).await?;
    db.start().await?;

    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .no_proxy()
        .build()?;
    let health = format!("http://127.0.0.1:{rest_port}/health");
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    loop {
        match http.get(&health).send().await {
            Ok(response) if response.status().is_success() => break,
            _ if std::time::Instant::now() > deadline => {
                anyhow::bail!("server did not become ready in 20s")
            }
            _ => sleep(Duration::from_millis(100)).await,
        }
    }
    sleep(Duration::from_millis(300)).await;
    Ok((db, rest_port))
}

async fn rest_call(rest_port: u16, method: reqwest::Method, path: &str, body: Value) {
    let response = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .no_proxy()
        .build()
        .expect("http client")
        .request(method, format!("http://127.0.0.1:{rest_port}{path}"))
        .header("X-Tenant-ID", TENANT)
        .json(&body)
        .send()
        .await
        .expect("request sent");
    let status = response.status();
    let text = response.text().await.unwrap_or_default();
    assert!(status.is_success(), "{path}: {status} {text}");
}

/// `tenant`'s bytes at rest in a storage snapshot.
fn resident_bytes(usage: &[proximadb_tenant::TenantStorageUsage], tenant: &str) -> u64 {
    usage
        .iter()
        .find(|entry| entry.tenant_id == tenant)
        .unwrap_or_else(|| panic!("no storage figure for tenant {tenant}: {usage:?}"))
        .resident_bytes
}

/// Total bytes of every `.pax` segment under `root`.
fn pax_bytes(root: &Path) -> u64 {
    fn visit(path: &Path, total: &mut u64) {
        let Ok(entries) = std::fs::read_dir(path) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                visit(&path, total);
            } else if path.extension().is_some_and(|ext| ext == "pax") {
                *total += std::fs::metadata(&path).expect("segment size").len();
            }
        }
    }
    let mut total = 0;
    visit(root, &mut total);
    total
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bytes_at_rest_pending_at_graceful_shutdown_are_applied_before_the_server_stops()
-> anyhow::Result<()> {
    // The storage metering tick reads its interval once at boot. Pin it to an
    // hour, so nothing but the shutdown below can apply the pending delta: with
    // a short tick inherited from the environment this test would pass without
    // the shutdown applying anything. One test in this process owns the
    // variable.
    unsafe {
        std::env::set_var("PROXIMADB_METERING_KSU_GAUGE_INTERVAL_SECS", "3600");
    }
    let tmp = TempDir::new()?;

    // --- First boot.
    let (mut db, rest_port) = boot(&tmp).await?;
    rest_call(
        rest_port,
        reqwest::Method::POST,
        "/api/v2/collections",
        json!({
            "name": DOCS, "dimension": DIM, "engine": "sst",
            "distance_metric": "cosine", "enable_proxima_record": false,
        }),
    )
    .await;
    let insert = |prefix: &str, count: usize| {
        let records: Vec<Value> = (0..count)
            .map(|i| {
                let vector: Vec<f32> = (0..DIM)
                    .map(|k| ((i * 7 + k * 13) % 97) as f32 / 97.0)
                    .collect();
                json!({ "id": format!("{prefix}-{i}"), "vector": vector })
            })
            .collect();
        json!({ "records": records })
    };
    rest_call(
        rest_port,
        reqwest::Method::POST,
        &format!("/api/v2/collections/{DOCS}/records/batch"),
        insert("first", 40),
    )
    .await;
    db.force_flush_tenant_collection(TENANT, DOCS).await?;
    // Taking the snapshot folds the first flush's delta into the catalog.
    let after_first_flush = pax_bytes(tmp.path());
    let usage = db.tenant_storage_snapshot().await?;
    assert_eq!(resident_bytes(&usage, TENANT), after_first_flush);

    // A second flush whose delta is still pending when the server stops: no
    // snapshot is taken before `shutdown`.
    rest_call(
        rest_port,
        reqwest::Method::POST,
        &format!("/api/v2/collections/{DOCS}/records/batch"),
        insert("second", 90),
    )
    .await;
    db.force_flush_tenant_collection(TENANT, DOCS).await?;
    let on_disk = pax_bytes(tmp.path());
    assert!(
        on_disk > after_first_flush,
        "the second flush wrote another segment"
    );
    db.shutdown().await?;

    // --- Second boot on the same data directory: the figure is what the
    // catalog holds, and it includes the delta that was pending at shutdown.
    let (mut db, _) = boot(&tmp).await?;
    let usage = db.tenant_storage_snapshot().await?;
    assert_eq!(
        resident_bytes(&usage, TENANT),
        on_disk,
        "the delta pending at shutdown was applied before the server stopped"
    );
    db.shutdown().await?;
    Ok(())
}
