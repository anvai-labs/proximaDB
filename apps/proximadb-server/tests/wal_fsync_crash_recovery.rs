//! ADR-069 S5 / TD-WAL-1 S5 — `PerBatch` fsync crash-consistency proof (RPO 0).
//!
//! Asserts the WAL `PerBatch` fsync-on-commit contract (ADR-069 decision D5):
//! after writing N `PerBatch`-synced batches and then SIGKILL-ing the server
//! mid-stream, a restart on the SAME local `file://` volume replays ALL N
//! fsynced batches — RPO 0 for every acknowledged, fsync'd batch.
//!
//! The existing WAL recovery tests use `drop(db)` / `db.stop()` (cooperative
//! shutdown), which drains in-flight I/O before exit and therefore does NOT
//! exercise the torn-page fsync path. Only a real SIGKILL of the server
//! subprocess simulates the power-loss / node-reap event that ADR-069 D5
//! elevates from "primitive exists" to "tested contract".
//!
//! Test shape (N=4 guaranteed fsynced batches + 1 in-flight crash bait):
//! 1. Boot the server against a fresh `file://` data_dir with
//!    `sync_mode = "PerBatch"`.
//! 2. Create a collection; insert N=4 distinct record batches via separate
//!    batch POSTs. Each batch's HTTP 200 returns ONLY after the `PerBatch`
//!    fsync lands on the local WAL file (`batch_sync_coordinator.rs:272`
//!    `sync_file`, triggered at `write_ahead_log/mod.rs:2163-2167`).
//! 3. Fire a 5th "crash-bait" batch and immediately SIGKILL the server
//!    WITHOUT awaiting the response — the fsync for this batch is genuinely
//!    in flight at crash time.
//! 4. Boot a fresh server pointing at the SAME `file://` volume (the
//!    reattached-PersistentVolume scenario from ADR-069 §1).
//! 5. Assert every record from all N=4 fsynced batches is readable by id
//!    (RPO 0). The 5th in-flight batch is best-effort per ADR-069 D5: it
//!    MAY or MAY NOT have fsync'd before the kill — we do not assert it
//!    either way, keeping the test deterministic.
//!
//! This test reuses the `ServerProcess` subprocess harness pattern established
//! by `object_store_restart_recovery.rs`. Loopback-port reservation is shared
//! through `tests/support`; the scenario-specific config and lifecycle helpers
//! stay local because Rust integration tests are separate crates.
//!
//! Run via:
//!   cargo nextest run --test wal_fsync_crash_recovery -- --ignored
//!   cargo test --test wal_fsync_crash_recovery -- --ignored --nocapture

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use reqwest::Client;
use serde_json::{Value, json};

#[path = "support/every_kind.rs"]
mod every_kind;
mod support;

/// Write a `file://`-backed server config with `sync_mode = "PerBatch"` — the
/// ADR-069 D5 contract under test. The SAME `root` (storage URL) + `data_dir`
/// are reused across both boots: this is the reattached-volume scenario, where
/// the killed server's local WAL files MUST still be present for the restart's
/// WAL replay to find them.
fn write_config(path: &Path, data_dir: &Path, root: &str, ports: [u16; 4]) {
    let [rest, grpc, flight, pg] = ports;
    let config = format!(
        r#"
[server]
node_id = "td-wal-1-s5"
bind_address = "127.0.0.1"
port = {rest}
data_dir = "{}"

[server.tenant]
mode = "single_tenant"
default_tenant = "default"

[storage]
metadata_url = "{root}/metadata"
mmap_enabled = false

[[storage.storage_locations]]
url = "{root}/collections"
weight = 1
tags = ["td-wal-1-s5", "local-fsync"]

[storage.optimization]
enable_mmap = false

[storage.wal_config]
write_buffer_directory = "{root}/wal"
enable_wal = true
sync_mode = "PerBatch"

[storage.sst_config]
data_directory = "{root}/collections"
mmap_enabled = false

[api]
rest_port = {rest}
grpc_port = {grpc}
arrow_flight_port = {flight}
pg_port = {pg}
unified_mode = false

[monitoring]
metrics_enabled = false
log_level = "info"
"#,
        data_dir.display()
    );
    std::fs::write(path, config).expect("write process config");
}

struct ServerProcess {
    child: Child,
    base_url: String,
}

/// The server binary on `config_path`, not started yet.
fn server_command(config_path: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_proximadb-server"));
    command
        .arg("--config")
        .arg(config_path)
        .env("RUST_LOG", "info");
    // One test names a manifest location, in the log's table of the configuration.
    if let Some(url) = setting_beside(config_path, "manifest") {
        let line = format!("global_manifest_url = \"{url}\"\n[storage.sst_config]");
        let config = std::fs::read_to_string(config_path).expect("read process config");
        let config = config.replace("[storage.sst_config]", &line);
        std::fs::write(config_path, config).expect("write process config");
    }
    if let Some(folder) = setting_beside(config_path, "waldir") {
        command.env("PROXIMADB_WAL_LOCAL_DIR", folder);
    }
    command
}

/// Start a server that must refuse to serve: its exit code, and what it wrote to stderr
/// and to stdout, where its log goes.
async fn refused_start(
    root: &str,
    data_dir: &Path,
    config_path: &Path,
) -> anyhow::Result<(Option<i32>, String, String)> {
    let ports = support::reserve_loopback_ports::<4>()?;
    write_config(config_path, data_dir, root, ports.ports());
    let (stderr, stdout) = (
        config_path.with_extension("stderr"),
        config_path.with_extension("stdout"),
    );
    let mut command = server_command(config_path);
    command
        .stdout(std::fs::File::create(&stdout)?)
        .stderr(std::fs::File::create(&stderr)?);
    drop(ports);
    let mut child = command.spawn()?;
    let deadline = Instant::now() + Duration::from_secs(60);
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if Instant::now() >= deadline {
            child.kill()?;
            child.wait()?;
            anyhow::bail!("the server did not refuse to start");
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    };
    Ok((
        status.code(),
        std::fs::read_to_string(stderr)?,
        std::fs::read_to_string(stdout)?,
    ))
}

impl ServerProcess {
    async fn start(root: &str, data_dir: &Path, config_path: &Path) -> anyhow::Result<Self> {
        let port_reservation = support::reserve_loopback_ports::<4>()?;
        let ports = port_reservation.ports();
        write_config(config_path, data_dir, root, ports);
        let mut command = server_command(config_path);
        command.stdout(Stdio::inherit()).stderr(Stdio::inherit());
        drop(port_reservation);
        let child = command.spawn()?;
        let server = Self {
            child,
            base_url: format!("http://127.0.0.1:{}", ports[0]),
        };
        server.wait_ready().await?;
        Ok(server)
    }

    async fn wait_ready(&self) -> anyhow::Result<()> {
        let http = Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(2))
            .build()?;
        let deadline = Instant::now() + Duration::from_secs(45);
        loop {
            if let Ok(response) = http.get(format!("{}/health", self.base_url)).send().await
                && response.status().is_success()
            {
                return Ok(());
            }
            if Instant::now() >= deadline {
                anyhow::bail!("server at {} did not become healthy", self.base_url);
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }

    /// SIGKILL the server — the crash primitive. Simulates a node-reap /
    /// power-loss event with no cooperative drain of in-flight I/O. This is
    /// the ONLY way to exercise the torn-page fsync path; `drop(db)` /
    /// `db.stop()` hide it behind a clean shutdown.
    fn crash(mut self) -> anyhow::Result<()> {
        self.child.kill()?;
        self.child.wait()?;
        Ok(())
    }

    /// SIGINT and wait for the server to drain.
    fn graceful(mut self) -> anyhow::Result<()> {
        let status = Command::new("kill")
            .args(["-INT", &self.child.id().to_string()])
            .status()?;
        if !status.success() {
            anyhow::bail!("failed to send SIGINT to server pid {}", self.child.id());
        }
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(status) = self.child.try_wait()? {
                if !status.success() {
                    anyhow::bail!("server exited unsuccessfully during graceful stop: {status}");
                }
                return Ok(());
            }
            if Instant::now() >= deadline {
                let _ = self.child.kill();
                anyhow::bail!("server did not complete graceful shutdown in 30s");
            }
            std::thread::sleep(Duration::from_millis(200));
        }
    }
}

impl Drop for ServerProcess {
    fn drop(&mut self) {
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

/// A client whose requests name `tenant`, or none.
fn client(tenant: Option<&str>) -> anyhow::Result<Client> {
    let mut headers = reqwest::header::HeaderMap::new();
    if let Some(tenant) = tenant {
        headers.insert("X-Tenant-ID", tenant.parse()?);
    }
    Ok(Client::builder()
        .no_proxy()
        .default_headers(headers)
        .timeout(Duration::from_secs(30))
        .build()?)
}

/// Create a dim-8 SST collection.
async fn create_collection(http: &Client, base: &str, collection: &str) -> anyhow::Result<()> {
    let response = http
        .post(format!("{base}/api/v2/collections"))
        .json(&json!({
            "name": collection,
            "dimension": 8,
            "engine": "sst",
            "distance_metric": "cosine",
            "canonical_embedding_precision": "fp32",
            "enable_proxima_record": false
        }))
        .send()
        .await?;
    let status = response.status();
    let body = response.text().await?;
    anyhow::ensure!(status.is_success(), "create failed: {status} {body}");
    Ok(())
}

/// Insert one batch of records and return ONLY after the server ACKs the
/// batch. For `sync_mode = "PerBatch"`, the ACK is gated on the per-batch
/// fsync (`batch_sync_coordinator.rs:272` `sync_file` via
/// `write_ahead_log/mod.rs:2163-2167`) — so a 200 here means the batch is
/// durable on the local disk and MUST survive a subsequent SIGKILL.
async fn insert_batch(
    http: &Client,
    base: &str,
    collection: &str,
    batch_id: usize,
    records: &[(String, Vec<f32>)],
) -> anyhow::Result<()> {
    let payload: Vec<Value> = records
        .iter()
        .map(|(id, vec)| json!({ "id": id, "vector": vec }))
        .collect();
    let response = http
        .post(format!(
            "{base}/api/v2/collections/{collection}/records/batch"
        ))
        .json(&json!({ "records": payload }))
        .send()
        .await?;
    let status = response.status();
    let body = response.text().await?;
    anyhow::ensure!(
        status.is_success(),
        "insert batch {batch_id} failed: {status} {body}"
    );
    Ok(())
}

/// Assert every record id is readable post-restart. Each GET must return 200
/// and the correct id — proving the WAL replay recovered the fsync'd batch.
/// The collection must also recover from the catalog (which itself must have
/// survived the SIGKILL on the same `file://` volume).
async fn assert_records_readable(
    http: &Client,
    base: &str,
    collection: &str,
    phase: &str,
    ids: &[&str],
) -> anyhow::Result<()> {
    // Collection must recover from the catalog first.
    let response = http
        .get(format!("{base}/api/v2/collections/{collection}"))
        .send()
        .await?;
    let status = response.status();
    let body = response.text().await?;
    anyhow::ensure!(
        status.is_success(),
        "{phase}: catalog did not recover collection: {status} {body}"
    );

    for id in ids {
        let response = http
            .get(format!(
                "{base}/api/v2/collections/{collection}/records/{id}"
            ))
            .send()
            .await?;
        let status = response.status();
        let body = response.text().await?;
        anyhow::ensure!(
            status.is_success(),
            "{phase}: record {id} not recovered (PerBatch fsync contract violated): {status} {body}"
        );
        let record: Value = serde_json::from_str(&body)?;
        anyhow::ensure!(
            record.get("id").and_then(Value::as_str) == Some(*id),
            "{phase}: point read for {id} returned the wrong record: {body}"
        );
    }

    Ok(())
}

/// ADR-069 S5 / TD-WAL-1 S5: the `PerBatch` fsync crash-consistency contract.
///
/// Writes N=4 distinct `PerBatch`-synced record batches to a local `file://`
/// WAL, fires a 5th crash-bait batch, SIGKILLs the server, restarts on the
/// SAME volume, and asserts all N=4 fsynced batches replay (RPO 0). The 5th
/// batch is the in-flight best-effort case documented in ADR-069 D5 — not
/// asserted, since whether its fsync beat the kill is nondeterministic.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "spawns the proximadb-server subprocess; run with `--ignored`"]
async fn perbatch_fsync_survives_sigkill_rpo_zero() -> anyhow::Result<()> {
    // One tempdir backs BOTH boots — the "reattached persistent volume"
    // scenario from ADR-069 §1. The killed server's WAL files MUST still be
    // here for the restart to replay them.
    let tmp = tempfile::tempdir()?;
    let storage_root = format!("file://{}", tmp.path().join("storage").display());
    let data_dir = tmp.path().join("server_data");
    std::fs::create_dir_all(&data_dir)?;
    let config_a = tmp.path().join("server_a.toml");
    let config_b = tmp.path().join("server_b.toml");
    let collection = format!("fsync_crash_{}", uuid::Uuid::new_v4().simple());

    // Distinct, deterministic id + vector per record so each is unambiguously
    // recovered (no cross-batch collisions). N=4 batches × 3 records = 12
    // guaranteed-survivor records.
    const N_BATCHES: usize = 4;
    const RECORDS_PER_BATCH: usize = 3;
    let batches: Vec<Vec<(String, Vec<f32>)>> = (0..N_BATCHES)
        .map(|b| {
            (0..RECORDS_PER_BATCH)
                .map(|i| {
                    (
                        format!("batch{b}-rec{i}"),
                        vec![b as f32, i as f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    )
                })
                .collect()
        })
        .collect();

    // ---- Phase 1: boot, seed N fsynced batches, fire crash bait, SIGKILL ----
    let server = ServerProcess::start(&storage_root, &data_dir, &config_a).await?;
    create_collection(&client(None)?, &server.base_url, &collection).await?;

    // Each awaited insert returns ONLY after `PerBatch` fsync → guaranteed
    // RPO 0 for these N batches even under a hard SIGKILL.
    for (b, records) in batches.iter().enumerate() {
        insert_batch(&client(None)?, &server.base_url, &collection, b, records).await?;
    }

    // Fire the crash-bait batch WITHOUT awaiting — genuinely in-flight at kill
    // time. Best-effort per ADR-069 D5; not asserted below.
    let bait_url = format!(
        "{}/api/v2/collections/{collection}/records/batch",
        server.base_url
    );
    let bait_body = serde_json::to_string(&json!({
        "records": [{ "id": "crashbait-0", "vector": [9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0] }]
    }))?;
    let _bait = tokio::spawn(async move {
        let http = Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(30))
            .build()?;
        let _ = http
            .post(&bait_url)
            .header("content-type", "application/json")
            .body(bait_body)
            .send()
            .await;
        Ok::<_, anyhow::Error>(())
    });
    // Give the request a moment to reach the server and be mid-fsync, so the
    // crash genuinely catches a write in flight (the power-loss scenario).
    tokio::time::sleep(Duration::from_millis(50)).await;

    // SIGKILL — simulates power loss / node reap with no cooperative drain.
    server.crash()?;

    // ---- Phase 2: restart on the SAME volume, assert RPO 0 ----------------
    let restarted = ServerProcess::start(&storage_root, &data_dir, &config_b).await?;

    // The N=4 fsynced batches MUST all survive the crash (RPO 0 contract).
    let guaranteed_ids: Vec<&str> = batches
        .iter()
        .flatten()
        .map(|(id, _)| id.as_str())
        .collect();
    assert_records_readable(
        &client(None)?,
        &restarted.base_url,
        &collection,
        "post-SIGKILL WAL replay",
        &guaranteed_ids,
    )
    .await?;

    restarted.graceful()?;
    Ok(())
}

/// Collection creation seeds a count, but flush can persist the data and
/// update storage bytes without observing the live cardinality (#1527).
#[tokio::test]
async fn graceful_restart_keeps_unmaintained_collection_count_unknown() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = format!("file://{}", temp.path().join("storage").display());
    let data = temp.path().join("server_data");
    let config = temp.path().join("server.toml");
    let collection = "flushed_count";
    let server = ServerProcess::start(&root, &data, &config).await?;
    create_collection(&client(None)?, &server.base_url, collection).await?;
    insert_batch(
        &client(None)?,
        &server.base_url,
        collection,
        0,
        &[("flushed-0".to_string(), vec![0.5; 8])],
    )
    .await?;
    server.graceful()?;

    let restarted = ServerProcess::start(&root, &data, &config).await?;
    let base = &restarted.base_url;
    assert_records_readable(
        &client(None)?,
        base,
        collection,
        "post-drain restart",
        &["flushed-0"],
    )
    .await?;
    let client = Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(10))
        .build()?;
    let details: Value = client
        .get(format!("{base}/api/v2/collections/{collection}"))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    assert!(
        details["stats"]["storage_size_bytes"]
            .as_u64()
            .is_some_and(|bytes| bytes > 0),
        "restart must observe the flushed segment before checking its count: {details}"
    );
    let list: Value = client
        .get(format!("{base}/api/v2/collections?include_stats=true"))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    let listed_count = list["collections"]
        .as_array()
        .and_then(|rows| {
            rows.iter()
                .find(|row| row["name"].as_str() == Some(collection))
        })
        .and_then(|row| row.get("record_count"));
    assert_eq!(details["stats"].get("record_count"), Some(&Value::Null));
    assert_eq!(listed_count, Some(&Value::Null));
    restarted.graceful()?;
    Ok(())
}

/// An acknowledged write of any kind is there after the server stopped, however it stopped.
async fn every_kind_survives(stop: fn(ServerProcess) -> anyhow::Result<()>) -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = format!("file://{}", temp.path().join("storage").display());
    let (data, config) = (temp.path().join("data"), temp.path().join("server.toml"));
    let kinds = every_kind::EveryKind::new()?;

    let server = ServerProcess::start(&root, &data, &config).await?;
    kinds.first_run(&server.base_url).await?;
    stop(server)?;
    let server = ServerProcess::start(&root, &data, &config).await?;
    kinds.second_run(&server.base_url).await?;
    stop(server)?;
    let server = ServerProcess::start(&root, &data, &config).await?;
    kinds.third_run(&server.base_url).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_kind_of_write_survives_a_clean_stop() -> anyhow::Result<()> {
    every_kind_survives(ServerProcess::graceful).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_kind_of_write_survives_a_sigkill() -> anyhow::Result<()> {
    every_kind_survives(ServerProcess::crash).await
}

/// The vector WAL's batch files below `dir`, in order.
fn batch_files(dir: &Path) -> anyhow::Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            files.extend(batch_files(&path)?);
        } else if path
            .extension()
            .is_some_and(|ext| ext == "bcwal" || ext == "pbwal" || ext == "avwal")
        {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

/// TD-WAL-7: a WAL file that cannot be read stops the start. The error names every such
/// file, its collection and its tenant; the files are as they were. After the operator
/// moved them aside (`docs/04-operations/unreadable-wal.md`), the server starts, and only
/// the writes in those files are gone.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn unreadable_wal_files_are_named_and_can_be_moved_aside() -> anyhow::Result<()> {
    unreadable_wal_files(Repair::MoveAside).await
}

/// The other step of that page: with a whole copy of each file back in its place, no write
/// is lost.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_whole_copy_of_an_unreadable_wal_file_can_be_put_back() -> anyhow::Result<()> {
    unreadable_wal_files(Repair::PutBack).await
}

#[derive(PartialEq)]
enum Repair {
    MoveAside,
    PutBack,
}

/// The folder of a server of this test: its storage, its data directory and its configuration.
struct Sandbox {
    _temp: tempfile::TempDir,
    root: String,
    data: std::path::PathBuf,
    config: std::path::PathBuf,
}

impl Sandbox {
    /// The folder that holds the three.
    fn path(&self) -> &std::path::Path {
        self._temp.path()
    }

    fn new() -> anyhow::Result<Self> {
        let temp = tempfile::tempdir()?;
        let root = format!("file://{}", temp.path().join("storage").display());
        let data = temp.path().join("server_data");
        std::fs::create_dir_all(&data)?;
        let config = temp.path().join("server.toml");
        Ok(Self {
            _temp: temp,
            root,
            data,
            config,
        })
    }
}

/// The commands of docs/04-operations/unreadable-wal.md, run as written by the shell, with
/// their two paths replaced: the folder outside every storage root and the file.
fn move_aside_as_the_page_says(file: &Path, outside: &Path, number: usize) -> anyhow::Result<()> {
    let page = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/04-operations/unreadable-wal.md"),
    )?;
    let Some(commands) = page
        .split("```bash\n")
        .nth(1)
        .and_then(|rest| rest.split("```").next())
    else {
        anyhow::bail!("the page has no commands");
    };
    let folder = outside.join(format!("{number}"));
    let file = file.display().to_string();
    for line in commands.lines().filter(|line| !line.trim().is_empty()) {
        let line = line
            .replace("/srv/proximadb-unreadable", &folder.display().to_string())
            .replace("'/data/wal/42/wal/<name>.bcwal'", &format!("'{file}'"));
        anyhow::ensure!(
            !line.contains('<'),
            "a path of the page was not replaced: {line}"
        );
        let out = std::process::Command::new("sh")
            .args(["-c", &line])
            .output()?;
        if line.starts_with("ls ") {
            // The page: `ls` reports the old path as missing and lists the file in the new one.
            let listed = String::from_utf8_lossy(&out.stdout);
            anyhow::ensure!(
                listed.contains(&folder.display().to_string()) && !listed.contains(&file),
                "{line}: {listed}"
            );
        } else {
            anyhow::ensure!(
                out.status.success(),
                "{line}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
    anyhow::ensure!(!Path::new(&file).exists(), "the file is still where it was");
    let moved = folder
        .join("collection-42")
        .join(Path::new(&file).file_name().expect("a file"));
    anyhow::ensure!(moved.is_file(), "the file is not in the new folder");
    Ok(())
}

async fn unreadable_wal_files(repair: Repair) -> anyhow::Result<()> {
    let sandbox = Sandbox::new()?;
    let (acme, globex) = (client(Some("acme"))?, client(Some("globex"))?);
    let batch = |id: &str| [(id.to_string(), vec![0.5_f32; 8])];

    let server = ServerProcess::start(&sandbox.root, &sandbox.data, &sandbox.config).await?;
    let base = &server.base_url;
    create_collection(&acme, base, "docs").await?;
    for (at, id) in ["lost-0", "lost-1", "kept"].into_iter().enumerate() {
        insert_batch(&acme, base, "docs", at, &batch(id)).await?;
    }
    let of_acme = batch_files(sandbox.path())?;
    assert_eq!(of_acme.len(), 3, "one file for each batch: {of_acme:?}");
    create_collection(&globex, base, "docs").await?;
    insert_batch(&globex, base, "docs", 0, &batch("other-tenant")).await?;
    server.crash()?;

    // The names begin with the order of the writes, so these are the first two batches.
    let damaged = &of_acme[..2];
    let (mut contents, mut copies) = (Vec::new(), Vec::new());
    for file in damaged {
        let whole = std::fs::read(file)?;
        std::fs::write(file, &whole[..whole.len() - 5])?;
        contents.push(std::fs::read(file)?);
        copies.push(whole);
    }

    // Twice: a start that failed leaves the next one the same files and the same answer.
    for _ in 0..2 {
        let (code, stderr, log) =
            refused_start(&sandbox.root, &sandbox.data, &sandbox.config).await?;
        assert_eq!(code, Some(1), "{stderr}");
        let id = damaged[0]
            .ancestors()
            .nth(2)
            .and_then(Path::file_name)
            .and_then(|name| name.to_str())
            .expect("{collection id}/wal/{file}");
        for part in [
            format!("collection 'docs' (id {id}), tenant 'acme'").as_str(),
            "were not changed",
            "docs/04-operations/unreadable-wal.md",
        ] {
            assert!(stderr.contains(part), "{part} is not in: {stderr}");
        }
        for (file, content) in damaged.iter().zip(&contents) {
            let name = file.display().to_string();
            assert!(stderr.contains(&name), "{name} is not in: {stderr}");
            assert!(log.contains(&name), "{name} is not in the log");
            assert_eq!(&std::fs::read(file)?, content, "{name} was changed");
        }
        assert!(!stderr.contains("globex"), "not a damaged one: {stderr}");
    }

    let aside = sandbox.path().join("aside");
    std::fs::create_dir(&aside)?;
    for (number, (file, copy)) in damaged.iter().zip(&copies).enumerate() {
        match repair {
            Repair::MoveAside => move_aside_as_the_page_says(file, &aside, number)?,
            Repair::PutBack => std::fs::write(file, copy)?,
        }
    }
    let restarted = ServerProcess::start(&sandbox.root, &sandbox.data, &sandbox.config).await?;
    let base = &restarted.base_url;
    assert_records_readable(&globex, base, "docs", "the other tenant", &["other-tenant"]).await?;
    assert_records_readable(&acme, base, "docs", "the file that was whole", &["kept"]).await?;
    let expected = if repair == Repair::PutBack { 200 } else { 404 };
    for id in ["lost-0", "lost-1"] {
        let url = format!("{base}/api/v2/collections/docs/records/{id}");
        assert_eq!(acme.get(url).send().await?.status(), expected, "{id}");
    }
    restarted.graceful()
}

/// The logs that all tenants' documents, logs and metrics share: damage stops the start. The
/// server did start, with a store that wrote nothing to disk. Moved aside, it starts.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_damaged_shared_log_stops_the_start() -> anyhow::Result<()> {
    // REST writes the server's own observability log.
    for log in [
        "storage/metadata/document_wal",
        "storage/metadata/observability_wal",
    ] {
        let sandbox = Sandbox::new()?;
        let server = ServerProcess::start(&sandbox.root, &sandbox.data, &sandbox.config).await?;
        server.graceful()?;

        let folder = sandbox.path().join(log);
        std::fs::create_dir_all(&folder)?;
        let segment = folder.join("wal_00000000.log");
        // Two entries of eight bytes that are none.
        let entry = [&8_u32.to_le_bytes()[..], &[0xff; 8]].concat();
        let damaged = entry.repeat(2);
        std::fs::write(&segment, &damaged)?;
        let (code, stderr, _) =
            refused_start(&sandbox.root, &sandbox.data, &sandbox.config).await?;
        assert_eq!(code, Some(1), "{stderr}");
        for part in [segment.to_str().expect("utf-8"), "unreadable-wal.md"] {
            assert!(stderr.contains(part), "{part} is not in: {stderr}");
        }
        assert_eq!(std::fs::read(&segment)?, damaged);

        std::fs::rename(&segment, sandbox.path().join("aside"))?;
        ServerProcess::start(&sandbox.root, &sandbox.data, &sandbox.config)
            .await?
            .graceful()?;
    }
    Ok(())
}

/// A setting one test gives its server, in a file beside the configuration.
fn setting_beside(config_path: &Path, name: &str) -> Option<String> {
    std::fs::read_to_string(config_path.with_extension(name)).ok()
}

/// The ids of `ids` that the server answers for.
async fn held(http: &Client, base: &str, ids: &[&str]) -> anyhow::Result<Vec<String>> {
    let mut held = Vec::new();
    for id in ids {
        let url = format!("{base}/api/v2/collections/mine/records/{id}");
        if http.get(url).send().await?.status().is_success() {
            held.push(id.to_string());
        }
    }
    Ok(held)
}

/// Give the manifest's worker time to write the entries it queued. A server killed before
/// that has log files no entry names: a start with another local WAL directory does not find
/// them, which is why the operations page asks for a clean stop before the change.
async fn manifest_written() {
    tokio::time::sleep(Duration::from_secs(1)).await;
}

/// Two data directories given one manifest location, whose collections have equal ids, each
/// keep their own rows and their own log files (TD-WAL-8).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_data_directories_given_one_manifest_location_keep_their_own_rows() -> anyhow::Result<()>
{
    let (first, second) = (Sandbox::new()?, Sandbox::new()?);
    let shared = tempfile::tempdir()?;
    let location = format!("file://{}", shared.path().display());
    for sandbox in [&first, &second] {
        std::fs::write(sandbox.config.with_extension("manifest"), &location)?;
    }
    let http = client(None)?;
    // Both run before either writes.
    let one = ServerProcess::start(&first.root, &first.data, &first.config).await?;
    let two = ServerProcess::start(&second.root, &second.data, &second.config).await?;
    for (server, ids) in [(&one, &["a1"][..]), (&two, &["b1", "b2"][..])] {
        create_collection(&http, &server.base_url, "mine").await?;
        for (batch, id) in ids.iter().enumerate() {
            let record = (id.to_string(), vec![0.5_f32; 8]);
            insert_batch(&http, &server.base_url, "mine", batch, &[record]).await?;
            manifest_written().await;
        }
    }
    one.crash()?;
    two.crash()?;
    // The premise: both were given the location, and each made its folder in it.
    let folders = std::fs::read_dir(shared.path())?.count();
    assert_eq!(folders, 2, "the manifest folders at the shared location");
    let others = batch_files(second.path())?;
    assert!(!others.is_empty(), "the second server wrote no batch file");

    let all = ["a1", "b1", "b2"];
    let one = ServerProcess::start(&first.root, &first.data, &first.config).await?;
    assert_eq!(held(&http, &one.base_url, &all).await?, ["a1"]);
    assert_eq!(batch_files(second.path())?, others, "the other's log files");
    let two = ServerProcess::start(&second.root, &second.data, &second.config).await?;
    assert_eq!(held(&http, &two.base_url, &all).await?, ["b1", "b2"]);
    one.crash()?;
    two.crash()?;
    Ok(())
}

/// A start with another local WAL directory reads the log files the one before left, through
/// the entries of its manifest, which name the folder they were written to.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_start_with_a_changed_local_wal_directory_reads_the_old_log_files() -> anyhow::Result<()>
{
    let sandbox = Sandbox::new()?;
    let wal_dir = |name: &str| {
        std::fs::write(
            sandbox.config.with_extension("waldir"),
            sandbox.path().join(name).display().to_string(),
        )
    };
    let http = client(None)?;
    wal_dir("wal_before")?;
    let server = ServerProcess::start(&sandbox.root, &sandbox.data, &sandbox.config).await?;
    create_collection(&http, &server.base_url, "mine").await?;
    let record = ("v1".to_string(), vec![0.5_f32; 8]);
    insert_batch(&http, &server.base_url, "mine", 0, &[record]).await?;
    manifest_written().await;
    server.crash()?;
    assert!(!batch_files(&sandbox.path().join("wal_before"))?.is_empty());

    wal_dir("wal_after")?;
    let server = ServerProcess::start(&sandbox.root, &sandbox.data, &sandbox.config).await?;
    assert_eq!(held(&http, &server.base_url, &["v1"]).await?, ["v1"]);
    server.crash()?;
    Ok(())
}

/// A start whose manifest folder is gone reads every log file in its own log folders.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_start_without_its_manifest_folder_reads_every_log_file() -> anyhow::Result<()> {
    let sandbox = Sandbox::new()?;
    let http = client(None)?;
    let server = ServerProcess::start(&sandbox.root, &sandbox.data, &sandbox.config).await?;
    create_collection(&http, &server.base_url, "mine").await?;
    for (batch, id) in ["v1", "v2"].iter().enumerate() {
        let record = (id.to_string(), vec![0.5_f32; 8]);
        insert_batch(&http, &server.base_url, "mine", batch, &[record]).await?;
    }
    manifest_written().await;
    server.crash()?;
    let id = std::fs::read_to_string(sandbox.path().join("storage/metadata/manifest-owner.id"))?;
    let folder = sandbox
        .path()
        .join("storage/collections/wal")
        .join(id.trim());
    assert!(std::fs::read_dir(&folder)?.next().is_some(), "{folder:?}");
    std::fs::remove_dir_all(&folder)?;

    let server = ServerProcess::start(&sandbox.root, &sandbox.data, &sandbox.config).await?;
    assert_eq!(
        held(&http, &server.base_url, &["v1", "v2"]).await?,
        ["v1", "v2"]
    );
    server.crash()?;
    Ok(())
}

/// Every file below the log folder of the collections (`{data}/wal`): batch files and what
/// is staged for them. The manifest lies elsewhere.
fn log_folder_files(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            files.extend(log_folder_files(&path));
        } else {
            files.push(path);
        }
    }
    files
}

/// A server killed while it writes a large batch file starts again, serves what it had
/// answered for, and leaves nothing staged (ITEM 31, TD-OBJSTORE-11). Each round kills as
/// soon as a new file shows in the log's folder, which is while its bytes are being written.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_server_killed_while_it_writes_a_batch_file_starts_again() -> anyhow::Result<()> {
    const DIMENSION: usize = 768;
    let http = client(None)?;
    for round in 0..8 {
        let sandbox = Sandbox::new()?;
        let server = ServerProcess::start(&sandbox.root, &sandbox.data, &sandbox.config).await?;
        let created = http
            .post(format!("{}/api/v2/collections", server.base_url))
            .json(
                &json!({"name": "mine", "dimension": DIMENSION, "engine": "sst",
                "distance_metric": "cosine", "canonical_embedding_precision": "fp32"}),
            )
            .send()
            .await?;
        assert!(created.status().is_success(), "{}", created.text().await?);
        let first = ("v1".to_string(), vec![0.5_f32; DIMENSION]);
        insert_batch(&http, &server.base_url, "mine", 0, &[first]).await?;

        let before = log_folder_files(&sandbox.data.join("wal"));
        let large: Vec<_> = (0..1500)
            .map(|n| (format!("big{n}"), vec![0.25_f32; DIMENSION]))
            .collect();
        let (base, sender) = (server.base_url.clone(), http.clone());
        let insert = tokio::spawn(async move {
            // The kill ends this request without an answer.
            let _ = insert_batch(&sender, &base, "mine", 1, &large).await;
        });
        let deadline = Instant::now() + Duration::from_secs(60);
        while log_folder_files(&sandbox.data.join("wal"))
            .iter()
            .all(|file| before.contains(file))
        {
            assert!(Instant::now() < deadline, "round {round}: no new log file");
            std::hint::spin_loop();
        }
        server.crash()?;
        insert.await?;

        let server = ServerProcess::start(&sandbox.root, &sandbox.data, &sandbox.config)
            .await
            .map_err(|error| anyhow::anyhow!("round {round}: {error}"))?;
        assert_eq!(held(&http, &server.base_url, &["v1"]).await?, ["v1"]);
        let staged: Vec<_> = log_folder_files(&sandbox.data.join("wal"))
            .into_iter()
            .filter(|file| file.extension().is_some_and(|ext| ext == "tmp"))
            .collect();
        assert!(staged.is_empty(), "round {round}: {staged:?}");
        server.crash()?;
    }
    Ok(())
}
