//! An in-process ProximaDB server on a fresh directory, for REST end-to-end tests.
//!
//! One per test function; the directory goes away with the server. The catalog the
//! server registers collections in is machine-wide and outlives that directory, so a
//! test names its collections with [`unique_collection_name`].
//!
//! Included from a test crate's root:
//!
//! ```text
//! #[path = "common/in_process_server.rs"]
//! mod in_process_server;
//! ```

use std::path::Path;
use std::time::{Duration, Instant};

use proximadb::core::Config;
use proximadb::database::ProximaDB;
use tempfile::TempDir;
use tokio::time::sleep;

#[path = "pg_server.rs"]
mod pg_server;

use pg_server::free_port;

/// `{prefix}_{nanoseconds since the epoch}`: a collection name no earlier run used.
pub fn unique_collection_name(prefix: &str) -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|since| since.as_nanos())
        .unwrap_or_default();
    format!("{prefix}_{nanos}")
}

/// An HTTP client for talking to one in-process server.
pub fn http() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .no_proxy()
        .build()
        .expect("an HTTP client")
}

/// A running server: where its REST surface answers, and the handle that stops it.
pub struct InProcessServer {
    /// `http://127.0.0.1:{port}`: the origin of every REST call.
    pub base: String,
    /// The server itself, for what only the embedded handle offers (a forced flush).
    pub db: ProximaDB,
    /// Keeps the data directory alive for as long as the server runs.
    _directory: TempDir,
}

impl InProcessServer {
    /// Start a server on a fresh directory and wait until its REST surface answers.
    pub async fn start() -> anyhow::Result<Self> {
        let directory = TempDir::new()?;
        let rest_port = free_port();
        let mut db = ProximaDB::new(config(directory.path(), rest_port)).await?;
        db.start().await?;
        let base = format!("http://127.0.0.1:{rest_port}");
        wait_until_healthy(&base).await?;
        Ok(InProcessServer {
            base,
            db,
            _directory: directory,
        })
    }

    /// Stop the server.
    pub async fn shutdown(mut self) -> anyhow::Result<()> {
        self.db.shutdown().await
    }
}

/// A server on loopback only — REST, gRPC, Arrow Flight and pgwire each on a free port —
/// with its data and its write-ahead log under `directory`.
fn config(directory: &Path, rest_port: u16) -> Config {
    let mut config = Config::default();
    config.server.bind_address = "127.0.0.1".to_string();
    config.server.port = rest_port;
    config.server.data_dir = directory.to_path_buf();
    config.api.rest_port = rest_port;
    config.api.grpc_port = free_port();
    config.api.arrow_flight_port = free_port();
    config.api.pg_port = Some(free_port());
    config.api.unified_mode = false;
    config.storage.storage_locations = vec![proximadb::core::config::StorageLocation {
        url: format!("file://{}", directory.display()),
        ..Default::default()
    }];
    config.storage.wal_config.write_buffer_directory =
        format!("file://{}/wal", directory.display());
    config
}

/// Poll `/health` until it answers, for at most twenty seconds.
async fn wait_until_healthy(base: &str) -> anyhow::Result<()> {
    let http = http();
    let health = format!("{base}/health");
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        match http.get(&health).send().await {
            Ok(response) if response.status().is_success() => return Ok(()),
            _ if Instant::now() > deadline => {
                anyhow::bail!("REST did not answer {health} within 20 s")
            }
            _ => sleep(Duration::from_millis(100)).await,
        }
    }
}
