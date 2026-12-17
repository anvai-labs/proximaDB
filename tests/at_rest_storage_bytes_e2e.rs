//! Bytes at rest, end to end: data written through the server reaches the
//! per-tenant storage figure.
//!
//! `aggregate_tenant_storage` sums each collection's catalog
//! `stats.data_size_bytes`. Until that counter was fed from the flush and
//! compaction paths, the field stayed at its creation value (0) for data
//! written through the server, so no tenant was charged for its storage.
//!
//! One in-process server, the real SST engine writing real segments, and the
//! WAL flush every server trigger shares (`force_flush_collection`). The
//! storage metering tick runs once a second here (its interval is an env
//! override), so the test waits for the tick to fold each flush's delta into
//! the catalog instead of applying it by hand. The figure is checked against
//! the `.pax` segment bytes measured on disk:
//!
//! * after a flush the collection's figure equals its segment bytes, and the
//!   tenant's figure in the snapshot is non-zero;
//! * a second flush adds its own bytes: the figure is the sum;
//! * two tenants accumulate separately, with no crossover;
//! * the figure a client reads over REST is the same figure.
//!
//! One server per test function, and one function per file: the CI lane runs
//! this file with `cargo test --test <file> -- --test-threads=1`, so every
//! boot in it shares one process.

use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use proximadb::core::Config;
use proximadb::database::ProximaDB;
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::time::sleep;

const DIM: usize = 8;
const ACME: &str = "acme";
const GLOBEX: &str = "globex";
const ACME_DOCS: &str = "acme_rest_bytes";
const GLOBEX_DOCS: &str = "globex_rest_bytes";

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind port 0");
    let port = listener.local_addr().expect("local_addr").port();
    drop(listener);
    port
}

fn server_config(tmp: &TempDir) -> Config {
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
    config
}

async fn boot(tmp: &TempDir) -> anyhow::Result<(ProximaDB, u16)> {
    let config = server_config(tmp);
    let rest_port = config.api.rest_port;
    let mut db = ProximaDB::new(config).await?;
    db.start().await?;

    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .no_proxy()
        .build()?;
    let health = format!("http://127.0.0.1:{rest_port}/health");
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        match http.get(&health).send().await {
            Ok(response) if response.status().is_success() => break,
            _ if Instant::now() > deadline => {
                anyhow::bail!("server did not become ready in 20s")
            }
            _ => sleep(Duration::from_millis(100)).await,
        }
    }
    sleep(Duration::from_millis(300)).await;
    Ok((db, rest_port))
}

struct Rest {
    http: reqwest::Client,
    base: String,
}

impl Rest {
    async fn call(
        &self,
        tenant: &str,
        method: reqwest::Method,
        path: &str,
        body: Option<Value>,
    ) -> Value {
        let mut request = self
            .http
            .request(method, format!("{}{path}", self.base))
            .header("X-Tenant-ID", tenant);
        if let Some(body) = body {
            request = request.json(&body);
        }
        let response = request.send().await.expect("request sent");
        let status = response.status();
        let text = response.text().await.unwrap_or_default();
        assert!(status.is_success(), "{path}: {status} {text}");
        serde_json::from_str(&text).unwrap_or(Value::Null)
    }

    async fn create(&self, tenant: &str, name: &str) {
        self.call(
            tenant,
            reqwest::Method::POST,
            "/api/v2/collections",
            Some(json!({
                "name": name, "dimension": DIM, "engine": "sst",
                "distance_metric": "cosine", "enable_proxima_record": false,
            })),
        )
        .await;
    }

    async fn insert(&self, tenant: &str, name: &str, prefix: &str, count: usize) {
        let records: Vec<Value> = (0..count)
            .map(|i| {
                let vector: Vec<f32> = (0..DIM)
                    .map(|k| ((i * 7 + k * 13) % 97) as f32 / 97.0)
                    .collect();
                json!({ "id": format!("{prefix}-{i}"), "vector": vector })
            })
            .collect();
        self.call(
            tenant,
            reqwest::Method::POST,
            &format!("/api/v2/collections/{name}/records/batch"),
            Some(json!({ "records": records })),
        )
        .await;
    }

    /// `stats.storage_size_bytes` as a client reads it over REST.
    async fn storage_size_bytes(&self, tenant: &str, name: &str) -> i64 {
        let body = self
            .call(
                tenant,
                reqwest::Method::GET,
                &format!("/api/v2/collections/{name}"),
                None,
            )
            .await;
        body["stats"]["storage_size_bytes"]
            .as_i64()
            .unwrap_or_else(|| panic!("no stats.storage_size_bytes in {body}"))
    }

    /// Wait for the metering tick to fold the pending deltas in, as the client
    /// sees it: each `(tenant, collection)`'s REST figure equals its expected
    /// bytes.
    async fn wait_for_figures(&self, expected: &[(&str, &str, i64)]) {
        let deadline = Instant::now() + Duration::from_secs(15);
        let mut last_seen = Vec::new();
        while Instant::now() < deadline {
            let mut current = Vec::with_capacity(expected.len());
            for (tenant, name, _) in expected {
                current.push(self.storage_size_bytes(tenant, name).await);
            }
            if current
                .iter()
                .eq(expected.iter().map(|(_, _, bytes)| bytes))
            {
                return;
            }
            last_seen = current;
            sleep(Duration::from_millis(200)).await;
        }
        let expected_bytes: Vec<i64> = expected.iter().map(|(_, _, bytes)| *bytes).collect();
        panic!(
            "the metering tick did not apply the pending deltas within 15s: \
             saw {last_seen:?}, expected {expected_bytes:?}"
        );
    }
}

/// Every `.pax` segment under the data directory, with its size.
fn pax_segments(root: &Path) -> Vec<(PathBuf, u64)> {
    fn visit(path: &Path, out: &mut Vec<(PathBuf, u64)>) {
        let Ok(entries) = std::fs::read_dir(path) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                visit(&path, out);
            } else if path.extension().is_some_and(|ext| ext == "pax") {
                out.push((
                    path.clone(),
                    std::fs::metadata(&path).expect("segment size").len(),
                ));
            }
        }
    }
    let mut out = Vec::new();
    visit(root, &mut out);
    out.sort();
    out
}

/// The segments in `later` that are not in `earlier`.
fn new_segments(later: &[(PathBuf, u64)], earlier: &[(PathBuf, u64)]) -> Vec<(PathBuf, u64)> {
    later
        .iter()
        .filter(|(path, _)| !earlier.iter().any(|(seen, _)| seen == path))
        .cloned()
        .collect()
}

fn resident_bytes(usage: &[proximadb_tenant::TenantStorageUsage], tenant: &str) -> u64 {
    usage
        .iter()
        .find(|entry| entry.tenant_id == tenant)
        .unwrap_or_else(|| panic!("no storage figure for tenant {tenant}: {usage:?}"))
        .resident_bytes
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn data_written_through_the_server_reaches_the_per_tenant_storage_figure()
-> anyhow::Result<()> {
    // The storage metering tick reads its interval once at boot. One test in
    // this process, and it owns the variable.
    unsafe {
        std::env::set_var("PROXIMADB_METERING_KSU_GAUGE_INTERVAL_SECS", "1");
    }
    let tmp = TempDir::new()?;
    let (mut db, rest_port) = boot(&tmp).await?;
    let rest = Rest {
        http: reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .no_proxy()
            .build()?,
        base: format!("http://127.0.0.1:{rest_port}"),
    };

    rest.create(ACME, ACME_DOCS).await;
    rest.create(GLOBEX, GLOBEX_DOCS).await;
    assert_eq!(
        resident_bytes(&db.tenant_storage_snapshot().await?, ACME),
        0,
        "a new collection holds no bytes"
    );

    // --- One flush of each tenant's collection.
    rest.insert(ACME, ACME_DOCS, "acme-a", 40).await;
    db.force_flush_tenant_collection(ACME, ACME_DOCS).await?;
    // The name resolves in the named tenant only: globex holds no acme_rest_bytes.
    assert!(
        db.force_flush_tenant_collection(GLOBEX, ACME_DOCS)
            .await
            .is_err(),
        "another tenant's collection is not found by name"
    );
    // Only acme's segments exist so far: they are acme's bytes on disk.
    let acme_first = pax_segments(tmp.path());
    assert_eq!(acme_first.len(), 1, "one flush writes one segment");
    let acme_first_bytes: u64 = acme_first.iter().map(|(_, size)| size).sum();
    assert!(acme_first_bytes > 0);

    rest.insert(GLOBEX, GLOBEX_DOCS, "globex-a", 300).await;
    db.force_flush_tenant_collection(GLOBEX, GLOBEX_DOCS)
        .await?;
    let after_both = pax_segments(tmp.path());
    assert_eq!(after_both.len(), 2, "each collection has its own segment");
    let globex_segments = new_segments(&after_both, &acme_first);
    assert_eq!(
        globex_segments.len(),
        1,
        "globex's flush wrote one new segment"
    );
    let globex_bytes = globex_segments[0].1;
    assert!(globex_bytes > 0);
    assert_ne!(
        acme_first_bytes, globex_bytes,
        "the two tenants wrote different amounts"
    );

    // The metering tick, not this test, applies the deltas.
    rest.wait_for_figures(&[
        (ACME, ACME_DOCS, acme_first_bytes as i64),
        (GLOBEX, GLOBEX_DOCS, globex_bytes as i64),
    ])
    .await;
    let usage = db.tenant_storage_snapshot().await?;
    assert_eq!(resident_bytes(&usage, ACME), acme_first_bytes);
    assert_eq!(resident_bytes(&usage, GLOBEX), globex_bytes);

    // --- A second flush of acme's collection adds its own bytes.
    rest.insert(ACME, ACME_DOCS, "acme-b", 25).await;
    db.force_flush_tenant_collection(ACME, ACME_DOCS).await?;
    let after_second = pax_segments(tmp.path());
    assert_eq!(
        after_second.len(),
        3,
        "the second flush wrote a second segment"
    );
    let acme_second = new_segments(&after_second, &after_both);
    assert_eq!(acme_second.len(), 1);
    let acme_total_bytes = acme_first_bytes + acme_second[0].1;
    assert!(acme_total_bytes > acme_first_bytes);

    rest.wait_for_figures(&[
        (ACME, ACME_DOCS, acme_total_bytes as i64),
        (GLOBEX, GLOBEX_DOCS, globex_bytes as i64),
    ])
    .await;
    let usage = db.tenant_storage_snapshot().await?;
    assert_eq!(
        resident_bytes(&usage, ACME),
        acme_total_bytes,
        "the figure is the sum of both flushes"
    );
    assert_eq!(
        resident_bytes(&usage, GLOBEX),
        globex_bytes,
        "acme's second flush does not touch globex's figure"
    );

    db.shutdown().await?;
    Ok(())
}
