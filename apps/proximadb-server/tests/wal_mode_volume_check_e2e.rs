//! TD-METERDIR-1 step 13 against the REAL server binary: the WAL-mode
//! preflight in `writer_epoch::acquire` runs before any storage is opened, so
//! a refused configuration exits with the message that names the fix.
//!
//! * `local_volume` declared, collection data on an object store, no durable
//!   volume: refused, naming the volume settings;
//! * the same with a durable volume whose root is an existing plain directory
//!   (a root at which nothing is mounted): refused before `_control` is
//!   created on it and before a volume identity is recorded, naming the mount
//!   point;
//! * the same with the WAL root outside the volume: refused by name, with the
//!   operator override and without it;
//! * `object_store_serverless` declared with an explicit local WAL root, on a
//!   deployment with object-store data: refused, naming both ways out;
//! * a mode declared only through the environment, which is how the Helm
//!   chart passes it: refused like one written in the file;
//! * the two presets under `config/`, loaded by the real binary as shipped:
//!   each declares a mode the server enforces;
//! * the override: the unmounted configuration boots, with its warning;
//! * `object_store_serverless` declared with object-store data and no local WAL
//!   root: requires a volume for the relational WAL, or an explicit override;
//! * a legacy configuration (`local_volume` inferred): boots, with the migration
//!   warning;
//! * local-only storage: boots unchanged, whatever the mode.
//!
//! The probe here is the real one (`stat(2)`); nothing is injected. A
//! temporary directory is not on a filesystem of its own, which is exactly
//! the shape the preflight refuses.
//!
//! Run via:
//!   cargo nextest run -p proximadb-server --test wal_mode_volume_check_e2e

use std::io::BufRead;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Context;

mod support;

/// A storage location on an object store. No test here creates a collection,
/// so the boot never opens it: the default-feature CI binary reaches the
/// preflight — and, where it is allowed to, serving — without an object store.
/// The preflight classifies it from the configuration alone.
const UNUSED_OBJECT_STORE: &str = "s3://proximadb-wal-mode-e2e/unused";

const OVERRIDE: &str = "PROXIMADB_WAL_MOUNT_CHECK_DISABLE";

/// One server configuration. Everything local sits under `data_dir`; the
/// volume cases put `data_dir` beneath the volume root.
struct Case {
    data_dir: PathBuf,
    /// Add a storage location on an object store.
    object_store_data: bool,
    /// `[storage.wal_config].durability_mode`.
    durability_mode: Option<&'static str>,
    /// `[storage.wal_config].wal_local_dir`.
    wal_local_dir: Option<String>,
    /// `[oltp.durable_volume]`: the root, and the epoch authority beside it.
    durable_volume: Option<(PathBuf, String)>,
    env: Vec<(&'static str, String)>,
}

impl Case {
    fn local_only(data_dir: &Path) -> Self {
        Self {
            data_dir: data_dir.to_path_buf(),
            object_store_data: false,
            durability_mode: None,
            wal_local_dir: None,
            durable_volume: None,
            env: Vec::new(),
        }
    }
}

fn write_config(path: &Path, ports: [u16; 4], case: &Case) {
    let [rest, grpc, flight, pg] = ports;
    let data_dir = case.data_dir.display();
    let object_store_location = if case.object_store_data {
        format!(
            "\n[[storage.storage_locations]]\nurl = \"{UNUSED_OBJECT_STORE}\"\nweight = 1\ntags = \
             [\"object-store\"]\n"
        )
    } else {
        String::new()
    };
    let durability_mode = case
        .durability_mode
        .map(|mode| format!("durability_mode = \"{mode}\"\n"))
        .unwrap_or_default();
    let wal_local_dir = case
        .wal_local_dir
        .as_deref()
        .map(|dir| format!("wal_local_dir = \"{dir}\"\n"))
        .unwrap_or_default();
    let durable_volume = case
        .durable_volume
        .as_ref()
        .map(|(root, control_url)| {
            format!(
                "[oltp.durable_volume]\nroot = \"{}\"\ndeployment_id = \"wal-mode-e2e\"\ncontrol_url = \"{control_url}\"\nfence_check_interval_ms = 60000\n",
                root.display()
            )
        })
        .unwrap_or_default();
    let config = format!(
        r#"
[server]
node_id = "wal-mode"
bind_address = "127.0.0.1"
port = {rest}
data_dir = "{data_dir}"

[server.tenant]
mode = "single_tenant"
default_tenant = "default"

[storage]
metadata_url = "file://{data_dir}/metadata"
mmap_enabled = false

[[storage.storage_locations]]
url = "file://{data_dir}/collections"
weight = 1
tags = ["local"]
{object_store_location}
[storage.optimization]
enable_mmap = false

[storage.wal_config]
write_buffer_directory = "{data_dir}/write_buffer"
enable_wal = true
sync_mode = "PerBatch"
{durability_mode}{wal_local_dir}
[storage.sst_config]
data_directory = "{data_dir}/sst"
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

{durable_volume}"#,
    );
    std::fs::write(path, config).expect("write config");
}

/// One server process, with everything it prints drained while it runs.
struct Server {
    child: std::process::Child,
    rest_port: u16,
    output: Arc<Mutex<String>>,
}

impl Server {
    fn spawn(case: &Case, cwd: &Path) -> anyhow::Result<Self> {
        let reservation = support::reserve_loopback_ports::<4>()?;
        let ports = reservation.ports();
        let config_path = cwd.join("proximadb.toml");
        write_config(&config_path, ports, case);
        let server = Self::launch(&config_path, &case.env, cwd, ports[0])?;
        drop(reservation);
        Ok(server)
    }

    /// Start the server on a configuration file that already exists, such as
    /// one of the presets under `config/`, exactly as the repository ships it.
    /// The file's own ports are used, so this is for a boot that is refused
    /// before any port is bound.
    fn spawn_on_config(
        config_path: &Path,
        env: &[(&'static str, String)],
        cwd: &Path,
    ) -> anyhow::Result<Self> {
        Self::launch(config_path, env, cwd, DEFAULT_REST_PORT)
    }

    fn launch(
        config_path: &Path,
        env: &[(&'static str, String)],
        cwd: &Path,
        rest_port: u16,
    ) -> anyhow::Result<Self> {
        let mut command = Command::new(env!("CARGO_BIN_EXE_proximadb-server"));
        command
            .arg("--config")
            .arg(config_path)
            .current_dir(cwd)
            .env("RUST_LOG", "info")
            // The configuration under test is the file alone.
            .env_remove("PROXIMADB_DATA_DIR")
            .env_remove("PROXIMADB_WAL_LOCAL_DIR")
            .env_remove("PROXIMADB_WAL_DURABILITY_MODE")
            .env_remove(OVERRIDE)
            .env_remove("PROXIMADB_OLTP_DURABLE_VOLUME")
            .env_remove("PROXIMADB_OLTP_DEPLOYMENT_ID")
            .env_remove("PROXIMADB_OLTP_CONTROL_URL")
            .envs(env.iter().map(|(key, value)| (*key, value.as_str())))
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = command.spawn()?;
        let output = Arc::new(Mutex::new(String::new()));
        if let Some(stdout) = child.stdout.take() {
            drain(stdout, &output);
        }
        if let Some(stderr) = child.stderr.take() {
            drain(stderr, &output);
        }
        Ok(Self {
            child,
            rest_port,
            output,
        })
    }

    fn printed(&self) -> String {
        self.output
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Wait for the process to exit on its own, draining its output while it
    /// does (a blocked writer would never exit). Its exit code.
    async fn wait_exit(&mut self, within: Duration) -> anyhow::Result<Option<i32>> {
        let deadline = Instant::now() + within;
        loop {
            if let Some(status) = self.child.try_wait()? {
                // Let the readers reach EOF.
                tokio::time::sleep(Duration::from_millis(200)).await;
                return Ok(status.code());
            }
            anyhow::ensure!(
                Instant::now() < deadline,
                "process did not exit within {within:?}; it printed:\n{}",
                self.printed()
            );
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    async fn wait_ready(&mut self) -> anyhow::Result<()> {
        let http = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(2))
            .build()?;
        let deadline = Instant::now() + Duration::from_secs(180);
        loop {
            if let Ok(response) = http
                .get(format!("http://127.0.0.1:{}/health", self.rest_port))
                .send()
                .await
                && response.status().is_success()
            {
                return Ok(());
            }
            anyhow::ensure!(
                self.child.try_wait()?.is_none(),
                "server exited instead of starting; it printed:\n{}",
                self.printed()
            );
            anyhow::ensure!(
                Instant::now() < deadline,
                "server did not become healthy; it printed:\n{}",
                self.printed()
            );
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }
}

/// Copy everything the process prints on `pipe` into `sink` as it arrives, so
/// a refused boot's message is captured and a running server never blocks on a
/// full pipe. The reader thread ends at EOF, which follows the process exit
/// (`Drop` kills a server that is still running).
fn drain(pipe: impl std::io::Read + Send + 'static, sink: &Arc<Mutex<String>>) {
    let sink = Arc::clone(sink);
    std::thread::spawn(move || {
        for line in std::io::BufReader::new(pipe).lines() {
            let Ok(line) = line else {
                break;
            };
            let mut output = sink.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            output.push_str(&line);
            output.push('\n');
        }
    });
}

impl Drop for Server {
    fn drop(&mut self) {
        if let Ok(None) = self.child.try_wait() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

/// A plain directory standing in for the volume root (`vol`), an epoch
/// authority beside it (`ctl`), and a WAL root off it (`elsewhere`).
struct Layout {
    _tmp: tempfile::TempDir,
    vol: PathBuf,
    control_url: String,
    elsewhere: PathBuf,
}

impl Layout {
    fn new() -> anyhow::Result<Self> {
        let tmp = tempfile::tempdir()?;
        for name in ["vol", "ctl", "elsewhere"] {
            std::fs::create_dir_all(tmp.path().join(name))
                .with_context(|| format!("create {name}"))?;
        }
        Ok(Self {
            control_url: format!("file://{}/ctl", tmp.path().display()),
            vol: tmp.path().join("vol"),
            elsewhere: tmp.path().join("elsewhere"),
            _tmp: tmp,
        })
    }

    /// `local_volume` declared, collection data on an object store, and the
    /// durable volume configured at `vol` with `data_dir` beneath it. The WAL
    /// root is the default `data_dir/wal`, under the volume.
    fn declared_on_volume(&self) -> Case {
        Case {
            data_dir: self.vol.join("data"),
            object_store_data: true,
            durability_mode: Some("local_volume"),
            wal_local_dir: None,
            durable_volume: Some((self.vol.clone(), self.control_url.clone())),
            env: Vec::new(),
        }
    }

    fn volume_identity(&self) -> PathBuf {
        self.vol.join("_control").join("volume.id")
    }
}

/// The server's default REST port, the one a shipped preset binds. Only a
/// boot that is refused uses a preset here, so nothing connects to it.
const DEFAULT_REST_PORT: u16 = 5678;

/// A preset under `config/`, as the repository ships it.
fn preset(name: &str) -> PathBuf {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.pop();
    path.pop();
    path.join("config").join(name)
}

/// The environment both object-store presets name. The object store is never
/// reached: each preset boot in this file is refused before storage is opened.
fn preset_env(extra: &[(&'static str, String)], layout: &Layout) -> Vec<(&'static str, String)> {
    let mut env = vec![
        (
            "PROXIMADB_OBJECT_STORE_URL",
            UNUSED_OBJECT_STORE.to_string(),
        ),
        (
            "PROXIMADB_OLTP_DURABLE_VOLUME",
            layout.vol.display().to_string(),
        ),
        ("PROXIMADB_OLTP_DEPLOYMENT_ID", "wal-mode-e2e".to_string()),
        (
            "PROXIMADB_OLTP_CONTROL_URL",
            format!("{UNUSED_OBJECT_STORE}/_epoch"),
        ),
    ];
    env.extend_from_slice(extra);
    env
}

async fn require_refused(server: &mut Server) -> anyhow::Result<String> {
    let code = server.wait_exit(Duration::from_secs(120)).await?;
    let printed = server.printed();
    anyhow::ensure!(
        code.is_some_and(|code| code != 0),
        "boot must be refused, exit code {code:?}; it printed:\n{printed}"
    );
    Ok(printed)
}

async fn refused(case: &Case, cwd: &Path) -> anyhow::Result<String> {
    let mut server = Server::spawn(case, cwd)?;
    require_refused(&mut server).await
}

/// Boot the server on a configuration file that exists and require a refusal.
async fn refused_on_config(
    config_path: &Path,
    env: &[(&'static str, String)],
    cwd: &Path,
) -> anyhow::Result<String> {
    let mut server = Server::spawn_on_config(config_path, env, cwd)?;
    require_refused(&mut server).await
}

fn assert_names(printed: &str, expected: &[&str]) {
    for needle in expected {
        assert!(
            printed.contains(needle),
            "{needle:?} missing from the server's output:\n{printed}"
        );
    }
}

/// One temporary working directory per boot (the server writes logs there).
struct Work(tempfile::TempDir);

impl Work {
    fn cwd(&self) -> &Path {
        self.0.path()
    }
}

#[tokio::test]
async fn no_durable_volume_is_refused_and_names_the_fix() -> anyhow::Result<()> {
    let layout = Layout::new()?;
    let work = Work(tempfile::tempdir()?);
    let case = Case {
        data_dir: layout._tmp.path().join("standalone"),
        durability_mode: Some("local_volume"),
        object_store_data: true,
        ..Case::local_only(&layout._tmp.path().join("standalone"))
    };
    let printed = refused(&case, work.cwd()).await?;
    assert_names(
        &printed,
        &[
            "refusing to start",
            "declared local_volume",
            "no durable volume is configured",
            "PROXIMADB_OLTP_DURABLE_VOLUME",
            "object_store_serverless",
            OVERRIDE,
        ],
    );
    Ok(())
}

/// TD-METERDIR-1 step 13: an existing directory with no mounted volume fails
/// before the writer records its identity. The directory is the one a wrong
/// preset leaves on the container's own disk: present, empty, on the same
/// filesystem as its parent.
#[tokio::test]
async fn an_existing_directory_with_no_volume_mounted_is_refused_before_an_identity_is_recorded()
-> anyhow::Result<()> {
    let layout = Layout::new()?;
    let work = Work(tempfile::tempdir()?);
    let printed = refused(&layout.declared_on_volume(), work.cwd()).await?;
    assert_names(
        &printed,
        &[
            "refusing to start",
            "same filesystem as its parent",
            "mount point itself",
            "data_dir beneath it",
            OVERRIDE,
        ],
    );
    // The directories, the ownership lease and the durable-locations record
    // are on the volume by the time the preflight runs. What it comes before
    // is the control log, the volume identity and the writer epoch.
    assert!(
        !layout.vol.join("_control").exists(),
        "the control log must not be created on a volume whose root fails the check"
    );
    assert!(!layout.volume_identity().exists());
    Ok(())
}

/// The mode reaches the server through its environment mirror as well as the
/// file; that is how the Helm chart passes it. A mode declared only by
/// `PROXIMADB_WAL_DURABILITY_MODE` is enforced like one written in the file.
#[tokio::test]
async fn a_mode_declared_only_by_the_environment_is_refused_like_one_in_the_file()
-> anyhow::Result<()> {
    let layout = Layout::new()?;
    let work = Work(tempfile::tempdir()?);
    let case = Case {
        durability_mode: None,
        object_store_data: true,
        env: vec![("PROXIMADB_WAL_DURABILITY_MODE", "local_volume".to_string())],
        ..Case::local_only(&layout._tmp.path().join("standalone"))
    };
    let printed = refused(&case, work.cwd()).await?;
    assert_names(
        &printed,
        &[
            "refusing to start",
            "declared local_volume",
            "no durable volume is configured",
        ],
    );
    assert!(
        !printed.contains("inferred as local_volume"),
        "a mode declared by the environment must not be reported as inferred:\n{printed}"
    );
    Ok(())
}

#[tokio::test]
async fn a_wal_root_outside_the_volume_is_refused_by_name_override_or_not() -> anyhow::Result<()> {
    let layout = Layout::new()?;
    let work = Work(tempfile::tempdir()?);
    let mut case = layout.declared_on_volume();
    case.wal_local_dir = Some(format!("file://{}", layout.elsewhere.display()));
    let elsewhere = layout.elsewhere.display().to_string();
    for env in [Vec::new(), vec![(OVERRIDE, "1".to_string())]] {
        case.env = env;
        let printed = refused(&case, work.cwd()).await?;
        assert_names(
            &printed,
            &[
                "refusing to start",
                &elsewhere,
                "does not lift",
                "data_dir/wal",
            ],
        );
        assert!(!layout.volume_identity().exists());
    }
    Ok(())
}

#[tokio::test]
async fn a_serverless_preset_with_a_local_wal_root_is_refused_naming_both_ways_out()
-> anyhow::Result<()> {
    let layout = Layout::new()?;
    let work = Work(tempfile::tempdir()?);
    let case = Case {
        durability_mode: Some("object_store_serverless"),
        wal_local_dir: Some(format!("file://{}", layout.elsewhere.display())),
        object_store_data: true,
        ..Case::local_only(&layout._tmp.path().join("standalone"))
    };
    let printed = refused(&case, work.cwd()).await?;
    assert_names(
        &printed,
        &[
            "refusing to start",
            "object_store_serverless",
            &layout.elsewhere.display().to_string(),
            "unset the local root",
            "declare durability_mode = \"local_volume\"",
            "config/cloud-object-store-volume.toml",
        ],
    );
    Ok(())
}

/// The volume preset as the repository ships it declares `local_volume` and
/// configures the durable volume. The real binary loads the file itself. With
/// a directory at the volume's root and no volume mounted on it, the boot is
/// refused as a declared mode is: the message names the mount point, not a
/// missing volume. Without the declaration in the file the mode would be
/// inferred, the server would only warn, and it would go on to open storage.
///
/// The boot cannot show that the file configures the volume. The root reaches
/// the server through its environment mirror as well, and that alone
/// satisfies it, so the file with its `[oltp.durable_volume]` section removed
/// boots exactly the same. That part of the preset is therefore read from the
/// file, which is a check of its text and not of the server's behaviour.
#[tokio::test]
async fn the_volume_preset_declares_a_mode_the_server_enforces() -> anyhow::Result<()> {
    let layout = Layout::new()?;
    let work = Work(tempfile::tempdir()?);
    let path = preset("cloud-object-store-volume.toml");
    let env = preset_env(&[], &layout);
    let printed = refused_on_config(&path, &env, work.cwd()).await?;
    assert_names(
        &printed,
        &[
            "refusing to start",
            "declared local_volume",
            "same filesystem as its parent",
            &layout.vol.display().to_string(),
            OVERRIDE,
        ],
    );
    assert!(
        !printed.contains("no durable volume is configured"),
        "the refusal must be about the mount, not a missing volume:\n{printed}"
    );
    assert!(!printed.contains("inferred as local_volume"), "{printed}");
    assert!(
        !layout.vol.join("_control").exists(),
        "the control log must not be created on a volume whose root fails the check"
    );
    // Line by line, so that a commented-out section does not pass.
    let shipped = std::fs::read_to_string(&path)?;
    let active: Vec<&str> = shipped
        .lines()
        .filter(|line| !line.trim_start().starts_with('#'))
        .collect();
    assert!(
        active
            .iter()
            .any(|line| line.trim() == "[oltp.durable_volume]"),
        "the volume preset's [oltp.durable_volume] section is missing or commented out"
    );
    assert!(
        active.iter().any(|line| line
            .trim_start()
            .starts_with("root = \"${PROXIMADB_OLTP_DURABLE_VOLUME}\"")),
        "the volume preset's volume root line is missing or commented out"
    );
    Ok(())
}

/// The serverless preset as the repository ships it declares
/// `object_store_serverless`. The real binary loads the file itself. Together
/// with a local WAL root it is refused as a declared mode is, naming both ways
/// out. Before the declaration this configuration started, with the mode
/// inferred, which is the break the PR records.
#[tokio::test]
async fn the_serverless_preset_declares_a_mode_the_server_enforces() -> anyhow::Result<()> {
    let layout = Layout::new()?;
    let work = Work(tempfile::tempdir()?);
    let path = preset("cloud-object-store.toml");
    let printed = refused_on_config(&path, &preset_env(&[], &layout), work.cwd()).await?;
    let wal = layout.vol.join("data/pgwire/canonical-records.wal");
    assert_names(
        &printed,
        &["no verified durable volume", &wal.display().to_string()],
    );
    assert!(!layout.vol.join("_control").exists());

    let extra = [(
        "PROXIMADB_WAL_LOCAL_DIR",
        format!("file://{}", layout.elsewhere.display()),
    )];
    let env = preset_env(&extra, &layout);
    let printed = refused_on_config(&preset("cloud-object-store.toml"), &env, work.cwd()).await?;
    assert_names(
        &printed,
        &[
            "refusing to start",
            "object_store_serverless",
            &layout.elsewhere.display().to_string(),
            "unset the local root",
            "declare durability_mode = \"local_volume\"",
            "config/cloud-object-store-volume.toml",
        ],
    );
    assert!(!printed.contains("inferred as local_volume"), "{printed}");
    Ok(())
}

/// The named override allows the unmounted configuration to start, and says
/// so once: the refusal became a warning, nothing more. The volume identity
/// is bound afterwards, exactly as for any boot.
#[tokio::test]
async fn the_override_boots_with_the_warning() -> anyhow::Result<()> {
    let layout = Layout::new()?;
    let work = Work(tempfile::tempdir()?);
    let mut case = layout.declared_on_volume();
    case.env = vec![(OVERRIDE, "1".to_string())];
    let mut server = Server::spawn(&case, work.cwd())?;
    server.wait_ready().await?;
    let printed = server.printed();
    assert_names(
        &printed,
        &[
            "PROXIMADB_WAL_MOUNT_CHECK_DISABLE is set",
            "same filesystem as its parent",
        ],
    );
    assert!(
        !printed.contains("refusing to start"),
        "the override must not leave a refusal behind:\n{printed}"
    );
    assert!(
        layout.volume_identity().is_file(),
        "the volume identity is bound once the preflight is satisfied"
    );
    drop(server);
    Ok(())
}

/// A legacy configuration — the mode inferred, not declared — boots with one
/// warning that carries the migration, and is not refused (ADR-098 D3).
#[tokio::test]
async fn a_legacy_inferred_configuration_boots_with_the_migration_warning() -> anyhow::Result<()> {
    let layout = Layout::new()?;
    let work = Work(tempfile::tempdir()?);
    let case = Case {
        durability_mode: None,
        object_store_data: true,
        ..Case::local_only(&layout._tmp.path().join("standalone"))
    };
    let mut server = Server::spawn(&case, work.cwd())?;
    server.wait_ready().await?;
    let printed = server.printed();
    assert_names(
        &printed,
        &[
            "inferred as local_volume",
            "no durable volume is configured",
            "durability_mode",
            "object_store_serverless",
            "Not refused",
        ],
    );
    assert!(
        !printed.contains("refusing to start"),
        "an inferred mode is never refused:\n{printed}"
    );
    drop(server);
    Ok(())
}

/// The relational WAL needs a durable volume even when the vector WAL
/// follows object-store data. Refuse before initializing the WAL format.
#[tokio::test]
async fn a_declared_serverless_mode_requires_a_volume_for_relational_wal() -> anyhow::Result<()> {
    let layout = Layout::new()?;
    let work = Work(tempfile::tempdir()?);
    let data_dir = layout._tmp.path().join("standalone");
    let mut case = Case {
        durability_mode: Some("object_store_serverless"),
        object_store_data: true,
        ..Case::local_only(&data_dir)
    };
    let relational_wal = data_dir.join("pgwire").join("canonical-records.wal");
    let printed = refused(&case, work.cwd()).await?;
    assert_names(
        &printed,
        &[
            "refusing to start",
            "declared object_store_serverless",
            "no verified durable volume for the relational WAL",
            &relational_wal.display().to_string(),
            "SQL and document tables",
        ],
    );
    assert!(!relational_wal.exists());
    assert!(!data_dir.join("pgwire").join("DATA_FORMAT").exists());

    case.env = vec![(OVERRIDE, "1".to_string())];
    let mut server = Server::spawn(&case, work.cwd())?;
    server.wait_ready().await?;
    assert_names(
        &server.printed(),
        &[
            "PROXIMADB_WAL_MOUNT_CHECK_DISABLE is set",
            "no verified durable volume for the relational WAL",
        ],
    );
    drop(server);
    Ok(())
}

/// Everything on local storage — a developer machine, the test suite — boots
/// as before: no refusal and none of the new warnings, mode declared or not.
#[tokio::test]
async fn local_only_storage_boots_unchanged() -> anyhow::Result<()> {
    let layout = Layout::new()?;
    for durability_mode in [None, Some("local_volume"), Some("object_store_serverless")] {
        let work = Work(tempfile::tempdir()?);
        let case = Case {
            durability_mode,
            ..Case::local_only(&layout._tmp.path().join("standalone"))
        };
        let mut server = Server::spawn(&case, work.cwd())?;
        server
            .wait_ready()
            .await
            .with_context(|| format!("durability_mode = {durability_mode:?}"))?;
        let printed = server.printed();
        for absent in [
            "refusing to start",
            "inferred as local_volume",
            "PROXIMADB_WAL_MOUNT_CHECK_DISABLE is set",
            "relational WAL",
        ] {
            assert!(
                !printed.contains(absent),
                "durability_mode = {durability_mode:?}: local-only storage must not print \
                 {absent:?}:\n{printed}"
            );
        }
        drop(server);
    }
    Ok(())
}
