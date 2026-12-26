//! Writer-epoch fencing for a reattachable durable volume (ADR-095 D1/D2,
//! TD-PGOLTP-2).
//!
//! At boot, before any storage is opened, a server configured with
//! `[oltp.durable_volume]`:
//!
//! 1. refuses to start unless the volume root already exists (it is never
//!    created: an unmounted mount point must not become an empty database) and
//!    every durable local root lies on it;
//! 2. binds the volume's identity to the epoch log: epoch 1 records the id in
//!    `{volume}/_control/volume.id`; every later claimant must present the same
//!    id, so a wrong or unmounted volume can never take over;
//! 3. wins the next writer epoch from the object-store epoch log (the
//!    authority; works for every volume class, including NFS);
//! 4. publishes it in `{volume}/_control/epoch.fence` (refusing if the volume
//!    already names an equal or newer owner);
//! 5. holds an ownership LEASE (see `WriterFence`): the WAL refuses appends once
//!    the lease, renewed only by a fully successful check that saw no newer
//!    epoch, runs out — so a partitioned or paused old owner stops acknowledging
//!    without observing anything;
//! 6. after a takeover, waits one full lease (+ margin) before opening the WAL,
//!    which bounds any overlap with a still-running previous owner;
//! 7. runs a watchdog: on seeing a newer epoch — or failing three checks in a
//!    row — it trips the fence and exits with code 75, WITHOUT the graceful
//!    shutdown (a fenced writer must not flush or publish anything).
//!
//! The same-host `flock` ownership lease stays in force; this module adds the
//! cross-host fence it cannot provide.
//!
//! TD-METERDIR-1 step 13 — the WAL mode preflight, run by the same boot
//! sequence (`decide_wal_boot`, a pure function over `WalBootFacts`). With
//! collection data on an object store and the mode DECLARED `local_volume`,
//! the server refuses to start unless a durable volume is configured, the WAL
//! root (explicit, or the `{data_dir}/wal` default) lies under it, and the
//! volume's root is on a filesystem of its own. `PROXIMADB_WAL_MOUNT_CHECK_DISABLE`
//! turns the first and the last of those into one boot warning; it never
//! lifts the every-root-on-the-volume refusal. A declared
//! `object_store_serverless` with an explicit local WAL root, on a deployment
//! with object-store data, is a conflict and is refused. Declared serverless
//! mode with object-store data requires the local relational WAL and its
//! directory to be on the configured volume's filesystem. The mount-check
//! override permits an unverified mount, with a warning. It cannot lift a
//! placement refusal. An INFERRED `local_volume` is never refused by this preflight:
//! with no volume, or one not on a filesystem of its own, it boots with one
//! warning; with a volume that passes it boots with none; and a WAL root off
//! the volume is left to the every-root check, which refuses it (ADR-098 D3:
//! no boot break). An inferred `object_store_serverless` is not this check's
//! concern. The every-root check that follows is unchanged and applies
//! whatever the mode's source. All-local storage is left alone.
//!
//! The volume probe compares the device id `stat(2)` reports for the volume
//! root with the one it reports for the root's parent. That detects a
//! FILESYSTEM boundary. It does not prove durability. In a container every
//! mount is a filesystem other than the container's own, so anything mounted
//! at the root passes, durable or not: an EBS volume or a persistent volume
//! claim, an `emptyDir`, a `hostPath`, a host volume, an anonymous Docker
//! volume. A host volume passes whether or not the intended volume was
//! mounted on the host. What the probe refuses is the common wrong preset: a
//! root at which nothing is mounted, a directory on the container's own
//! writable layer. Outside a container it also refuses a directory that
//! shares its parent's filesystem, which includes durable storage that is not
//! a filesystem of its own; `PROXIMADB_WAL_MOUNT_CHECK_DISABLE` is for that
//! case. An ephemeral volume that passes the probe is caught on a later boot
//! by the volume identity bound on the first one (the marker is gone and
//! `bind_volume_identity` refuses).

use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use proximadb::cluster::writer_epoch::{
    EpochStore, ObjectStoreEpochStore, claim_for_this_process, new_volume_id,
    set_writer_epoch_gauge,
};
use proximadb::core::Config;
use proximadb::core::config::{DurableVolumeConfig, OltpConfig};
use proximadb::services::writer_fence::WriterFence;
use proximadb::storage::persistence::write_ahead_log::DurabilityMode;
use proximadb_runtime_common::FileLockManager;

use crate::durable_locations::{self, WalPlacement};
use crate::storage_ownership::{RootRole, root_plan};

/// Exit code of a process fenced by a newer writer (EX_TEMPFAIL): the
/// supervisor must not restart it against the same volume blindly.
pub(crate) const FENCED_EXIT_CODE: i32 = 75;
const CONTROL_DIR: &str = "_control";
const FENCE_FILE: &str = "epoch.fence";
const VOLUME_ID_FILE: &str = "volume.id";
const MAX_FAILED_CHECKS: u32 = 3;

/// Proof this process owns the volume. Holding it keeps the watchdog running.
pub(crate) struct WriterEpochGuard {
    pub(crate) epoch: u64,
    _watchdog: tokio::task::JoinHandle<()>,
}

/// Lease timing derived from the configured check interval.
#[derive(Debug, Clone, Copy)]
struct Timing {
    interval: Duration,
    /// Upper bound on one authority check; a hung call counts as a failure.
    check_timeout: Duration,
    /// Validity of one successful check, stamped from the check's START.
    lease: Duration,
}

impl Timing {
    fn from_interval_ms(ms: u64) -> Self {
        let interval = Duration::from_millis(ms.max(50));
        Self {
            interval,
            check_timeout: interval,
            lease: interval * 2,
        }
    }

    /// How long a new owner waits after claiming before it opens the WAL. A
    /// previous owner's last successful check started before our claim, so its
    /// lease — and with it any acknowledgement — ends at most one lease later.
    fn takeover_grace(self) -> Duration {
        self.lease + Duration::from_millis(500)
    }
}

/// Run the boot sequence when a durable volume is configured; `Ok(None)`
/// otherwise (no fencing, unchanged behaviour). The WAL-mode preflight
/// (`decide_wal_boot`) runs first, for every configuration.
pub(crate) async fn acquire(config: &Config) -> anyhow::Result<Option<WriterEpochGuard>> {
    acquire_with(config, &ProcessProbe).await
}

async fn acquire_with(
    config: &Config,
    probe: &dyn BootProbe,
) -> anyhow::Result<Option<WriterEpochGuard>> {
    let (facts, ready) = examine_deployment(config, probe)?;
    match decide_wal_boot(&facts) {
        WalBootVerdict::Refuse(message) => bail!("{message}"),
        WalBootVerdict::Warn(message) => tracing::warn!("{message}"),
        WalBootVerdict::Clear => {}
    }

    let Some(volume) = ready else {
        set_writer_epoch_gauge(0);
        return Ok(None);
    };
    let root = volume.root;
    check_durable_roots_on_volume_with_env(config, &root, |key| probe.env(key))?;
    let control_url = validated_control_url(&volume.settings, &root)?;
    let control_dir = root.join(CONTROL_DIR);
    std::fs::create_dir_all(&control_dir)
        .with_context(|| format!("preparing {}", control_dir.display()))?;

    let timing = Timing::from_interval_ms(volume.settings.fence_check_interval_ms);
    let store = Arc::new(ObjectStoreEpochStore::from_url(
        &control_url,
        &volume.deployment_id,
    )?);
    let volume_id = bind_volume_identity(store.as_ref(), &control_dir, timing).await?;

    let mut claim = claim_for_this_process();
    claim.volume_id = Some(volume_id.clone());
    let claim_started = Instant::now();
    let grant = store
        .acquire_next(&claim)
        .await
        .context("winning the writer epoch for the durable volume")?;
    let epoch = grant.epoch;
    let fence_path = control_dir.join(FENCE_FILE);
    publish_fence(&fence_path, epoch)?;
    let fence = WriterFence::global();
    fence.enforce_lease(claim_started, timing.lease);
    set_writer_epoch_gauge(epoch);
    tracing::info!(
        epoch,
        volume = %root.display(),
        volume_id = %volume_id,
        control_url = %control_url,
        deployment_id = %volume.deployment_id,
        lease_ms = timing.lease.as_millis() as u64,
        "won the writer epoch for the durable volume"
    );

    // The watchdog renews our own lease, so it must run during the grace wait.
    let watchdog = tokio::spawn(watchdog(store, fence_path, epoch, timing, fence));
    if epoch > 1 {
        let grace = timing.takeover_grace();
        tracing::info!(?grace, "takeover: waiting out the previous owner's lease");
        tokio::time::sleep(grace).await;
    }
    Ok(Some(WriterEpochGuard {
        epoch,
        _watchdog: watchdog,
    }))
}

/// The operator override for the WAL-mode volume check
/// (`PROXIMADB_WAL_MOUNT_CHECK_DISABLE`, a registered kill-switch): `1`, `true`,
/// `on` or `yes`, in any case, turns the refusals it covers into one boot
/// warning. Unset is the shipped default.
const WAL_MOUNT_CHECK_DISABLE: &str = "PROXIMADB_WAL_MOUNT_CHECK_DISABLE";

/// What the boot check consults besides the configuration. The process
/// implementation serves the boot; tests inject their own so a temporary
/// directory can stand in for a volume without the override.
pub(crate) trait BootProbe {
    fn env(&self, key: &str) -> Option<String>;
    /// The device id `stat(2)` reports for the path (`st_dev`).
    fn device_of(&self, path: &Path) -> io::Result<u64>;
}

struct ProcessProbe;

impl BootProbe for ProcessProbe {
    fn env(&self, key: &str) -> Option<String> {
        std::env::var(key).ok()
    }

    fn device_of(&self, path: &Path) -> io::Result<u64> {
        device_of(path)
    }
}

/// `st_dev` of `path`, as `stat(2)` reports it (symlinks followed). There is
/// no device id off Unix, so the check cannot answer there and fails closed.
#[cfg(unix)]
fn device_of(path: &Path) -> io::Result<u64> {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(path).map(|metadata| metadata.dev())
}

#[cfg(not(unix))]
fn device_of(_path: &Path) -> io::Result<u64> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "this platform reports no device ids",
    ))
}

/// Is `root` on a filesystem of its own — a different device id than its
/// parent directory? That is what a mounted volume looks like. In a container
/// that is any mount, durable or not. What fails the test is a root that is
/// not a mount onto another filesystem: a directory on the container's own
/// writable layer, a bind mount from the same filesystem, or, outside a
/// container, any directory on the machine's own disk. The
/// filesystem root has no parent and is never a mounted volume.
fn on_own_filesystem(
    root: &Path,
    device_of: impl Fn(&Path) -> io::Result<u64>,
) -> io::Result<bool> {
    let Some(parent) = root.parent() else {
        return Ok(false);
    };
    Ok(device_of(root)? != device_of(parent)?)
}

/// A durable volume whose root has been accepted: absolute, existing,
/// canonical, and — TD-METERDIR-1 step 13 — examined before anything is
/// created on it or bound to it.
struct ReadyVolume {
    settings: DurableVolumeConfig,
    deployment_id: String,
    root: PathBuf,
}

/// Gather everything the WAL-mode preflight decides on. Refusals that predate
/// step 13 (a missing `deployment_id`, a volume root that does not exist) are
/// raised here, unchanged.
fn examine_deployment(
    config: &Config,
    probe: &dyn BootProbe,
) -> anyhow::Result<(WalBootFacts, Option<ReadyVolume>)> {
    let placement = durable_locations::wal_placement(config, |key| probe.env(key));
    let object_store_data = root_plan(config).has_object_store_data();
    let override_set = mount_check_disabled(probe.env(WAL_MOUNT_CHECK_DISABLE));
    let ready = match OltpConfig::resolve_durable_volume(config.oltp.as_ref()) {
        Some(settings) => {
            let deployment_id = settings
                .deployment_id
                .clone()
                .filter(|id| !id.trim().is_empty())
                .context(
                    "[oltp.durable_volume] deployment_id (or PROXIMADB_OLTP_DEPLOYMENT_ID) is \
                     required: it names the epoch log every host that may own this volume shares",
                )?;
            let root = existing_root(&settings.root)?;
            Some(ReadyVolume {
                settings,
                deployment_id,
                root,
            })
        }
        None => None,
    };
    let relational_wal = relational_wal_path(config);
    let volume = ready.as_ref().map(|ready| {
        let filesystem = on_own_filesystem(&ready.root, |path| probe.device_of(path));
        VolumeFacts {
            root: ready.root.clone(),
            on_own_filesystem: filesystem.as_ref().ok().copied(),
            probe_error: filesystem.as_ref().err().map(|err| format!("{err}")),
            holds_wal_root: holds_wal_root(&placement, &ready.root),
            holds_relational_wal: if placement.declared
                && placement.mode == DurabilityMode::ObjectStoreServerless
                && object_store_data
            {
                holds_relational_wal(&relational_wal, &ready.root, |path| probe.device_of(path))
            } else {
                None
            },
        }
    });
    Ok((
        WalBootFacts {
            placement,
            object_store_data,
            override_set,
            volume,
            relational_wal,
        },
        ready,
    ))
}

/// Where the relational WAL is written: `<data_dir>/pgwire/canonical-records.wal`,
/// the path the shared services open (`SharedServices::new`). It is on local
/// storage whatever the WAL mode says: `object_store_serverless` moves only the
/// vector WAL to the object store.
fn relational_wal_path(config: &Config) -> PathBuf {
    config
        .server
        .data_dir
        .join("pgwire")
        .join("canonical-records.wal")
}

/// Does the WAL root the writer will use resolve under the volume root?
/// `None` when there is no local WAL root to place (serverless placement, or
/// an explicit root on an object store).
fn holds_wal_root(placement: &WalPlacement, volume_root: &Path) -> Option<bool> {
    let wal_root = durable_locations::local_path(placement.effective_root.as_deref()?)?;
    Some(resolve(&wal_root).ok()?.starts_with(volume_root))
}

/// The active WAL and its directory (which holds sealed segments and the
/// retention floor) must both be under the volume and on its filesystem.
/// Check the nearest existing ancestor for paths the appender will create.
fn holds_relational_wal(
    wal: &Path,
    volume_root: &Path,
    device_of: impl Fn(&Path) -> io::Result<u64>,
) -> Option<bool> {
    let Some(parent) = wal.parent() else {
        return Some(false);
    };
    let mut ancestors = Vec::with_capacity(2);
    for path in [wal, parent] {
        // Find symlinks even when their target is missing. In that case
        // canonicalization fails and the placement cannot be established.
        match resolve_path(path, |path| match std::fs::symlink_metadata(path) {
            Ok(_) => Ok(true),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(error) => Err(error),
        }) {
            Ok((resolved, Some(ancestor))) if resolved.starts_with(volume_root) => {
                ancestors.push(ancestor);
            }
            _ => return Some(false),
        }
    }
    let root_device = device_of(volume_root).ok()?;
    let mut verified = Some(true);
    for ancestor in ancestors {
        match device_of(&ancestor) {
            Ok(device) if device != root_device => return Some(false),
            Ok(_) => {}
            Err(_) => verified = None,
        }
    }
    verified
}

/// `PROXIMADB_WAL_MOUNT_CHECK_DISABLE` (registry rule 3): `1`, `true`, `on`
/// or `yes`, in any case, disables the check. `0`, `false`, `off`, `no` and an
/// empty value leave it on, without a log line. Anything else is logged and
/// left as "not disabled", so a typo cannot silence a refusal.
fn mount_check_disabled(raw: Option<String>) -> bool {
    let Some(raw) = raw else {
        return false;
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => true,
        "0" | "false" | "off" | "no" | "" => false,
        _ => {
            tracing::warn!(
                value = %raw,
                "PROXIMADB_WAL_MOUNT_CHECK_DISABLE takes 1, true, on or yes; ignoring this value \
                 and keeping the WAL volume check on"
            );
            false
        }
    }
}

/// What the boot check observed about the deployment. Pure data: nothing in
/// it was decided yet, and `decide_wal_boot` reads nothing else.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WalBootFacts {
    pub(crate) placement: WalPlacement,
    /// Collection data or the catalog is on an object store.
    pub(crate) object_store_data: bool,
    pub(crate) volume: Option<VolumeFacts>,
    /// `PROXIMADB_WAL_MOUNT_CHECK_DISABLE` is set.
    pub(crate) override_set: bool,
    /// The relational WAL's file, under `data_dir`. It stays on local storage
    /// in every mode.
    pub(crate) relational_wal: PathBuf,
}

/// The configured durable volume as found at boot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VolumeFacts {
    /// Canonical volume root.
    pub(crate) root: PathBuf,
    /// The root is on a filesystem of its own (a different device id than its
    /// parent directory). `None` when the probe could not answer.
    pub(crate) on_own_filesystem: Option<bool>,
    /// Why the probe could not answer, when it could not.
    pub(crate) probe_error: Option<String>,
    /// The WAL root resolves under `root`. `None` when there is no local WAL
    /// root to place.
    pub(crate) holds_wal_root: Option<bool>,
    /// The relational WAL and its directory resolve onto the configured
    /// volume. `None` when mount identity is unknown or the check does not apply.
    pub(crate) holds_relational_wal: Option<bool>,
}

/// The WAL-mode preflight's decision for one boot (TD-METERDIR-1 step 13).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum WalBootVerdict {
    /// Nothing to report.
    Clear,
    /// Boot with one warning after an explicit override or a failed check for
    /// an inferred local-volume configuration.
    Warn(String),
    /// Refuse to start.
    Refuse(String),
}

/// How to satisfy a declared `local_volume` mode: the migration every
/// refusal and warning under the guard points at. `config/cloud-object-store-volume.toml`
/// is this layout, written out.
const VOLUME_FIX: &str = "with durability_mode = \"local_volume\", configure a durable volume — \
     [oltp.durable_volume] root (PROXIMADB_OLTP_DURABLE_VOLUME) at the mount point itself with \
     data_dir beneath it, plus deployment_id and control_url, as \
     config/cloud-object-store-volume.toml does — and keep the WAL root beneath that root. \
     Volume-free SQL and document writes with object_store_serverless require the shared \
     object-store WAL (TD-RELWAL-1)";

/// Decide one boot from the facts. Pure.
///
/// 1. A declared `object_store_serverless` with an explicit local WAL root, on
///    a deployment with object-store data, contradicts itself: refused, and
///    the override does not apply.
/// 2. A declared object-store serverless profile also requires a mounted
///    volume for the local relational WAL until shared object WAL lands.
///    The override permits a missing or unverified mount. A known placement
///    outside the configured volume or unresolved containment refuses boot.
/// 3. The local-volume mode also checks the configured mount when the
///    deployment uses object-store data. All-local deployments share a disk
///    for data and WAL and take the all-local path.
/// 4. Under the guard: no volume configured, or a volume not on a filesystem
///    of its own (or one the probe could not examine) — refused unless the
///    override is set, then one warning. A WAL root outside the configured
///    volume is refused outright; the override never lifts that.
/// 5. The same shapes with an INFERRED `local_volume` mode are never refused
///    here: with no volume, or one not on a filesystem of its own, one
///    warning carries the migration (ADR-098 D3, TD-SPINE-5); with a volume
///    that passes there is nothing to report. A WAL root off the volume is
///    left to the every-root check, which refuses it for every mode.
pub(crate) fn decide_wal_boot(facts: &WalBootFacts) -> WalBootVerdict {
    let placement = &facts.placement;
    let declared_local = placement.declared && placement.mode == DurabilityMode::LocalVolume;

    if placement.declared
        && placement.mode == DurabilityMode::ObjectStoreServerless
        && facts.object_store_data
        && let Some(root) = placement
            .explicit_root
            .as_deref()
            .and_then(durable_locations::local_path)
    {
        return WalBootVerdict::Refuse(format!(
            "refusing to start: durability_mode is object_store_serverless but an explicit local \
             WAL root is set (wal_local_dir = {}, through PROXIMADB_WAL_LOCAL_DIR or \
             [storage.wal_config].wal_local_dir) on a deployment whose data is on an object \
             store; the WAL would sit on local disk while the mode claims object-store \
             durability. Either unset the local root so the WAL follows the object-store \
             preset, or declare durability_mode = \"local_volume\" (PROXIMADB_WAL_DURABILITY_MODE) \
             and configure a durable volume for it: [oltp.durable_volume] root, deployment_id \
             and control_url. config/cloud-object-store-volume.toml is that configuration, \
             written out",
            root.display()
        ));
    }

    if placement.declared
        && placement.mode == DurabilityMode::ObjectStoreServerless
        && facts.object_store_data
    {
        let wal = facts.relational_wal.display();
        if let Some(volume) = &facts.volume {
            if volume.holds_relational_wal == Some(false) {
                return WalBootVerdict::Refuse(format!(
                    "refusing to start: the relational WAL {wal} is outside the configured \
                     durable volume {} or its placement cannot be resolved; configure data_dir \
                     on that volume's filesystem",
                    volume.root.display()
                ));
            }
            if volume.holds_relational_wal == Some(true) && volume.on_own_filesystem == Some(true) {
                return WalBootVerdict::Clear;
            }
        }
        let finding = format!(
            "declared object_store_serverless with object-store data and no verified \
             durable volume for the relational WAL at {wal}. Acknowledged writes to SQL \
             and document tables require that WAL after compute replacement. Configure \
             [oltp.durable_volume] at a dedicated mount and set data_dir beneath it"
        );
        return if facts.override_set {
            WalBootVerdict::Warn(format!(
                "PROXIMADB_WAL_MOUNT_CHECK_DISABLE is set: booting with {finding}"
            ))
        } else {
            WalBootVerdict::Refuse(format!("refusing to start: {finding}"))
        };
    }

    if !facts.object_store_data || placement.mode != DurabilityMode::LocalVolume {
        return WalBootVerdict::Clear;
    }

    let outcome = |finding: String| {
        if !declared_local {
            return WalBootVerdict::Warn(format!(
                "the WAL durability mode was inferred as local_volume and collection data is on \
                 an object store, but {finding}; unflushed writes are lost when the compute is \
                 replaced. Declare the mode so this is checked at boot: {VOLUME_FIX}. Not \
                 refused, because the mode is inferred (ADR-098 D3)",
            ));
        }
        if facts.override_set {
            WalBootVerdict::Warn(format!(
                "PROXIMADB_WAL_MOUNT_CHECK_DISABLE is set: booting although durability_mode is \
                 declared local_volume with collection data on an object store and {finding}. \
                 Unflushed writes are lost when the compute is replaced unless the WAL root is \
                 on a durable volume; {VOLUME_FIX}"
            ))
        } else {
            WalBootVerdict::Refuse(format!(
                "refusing to start: durability_mode is declared local_volume and collection \
                 data is on an object store, but {finding}; the WAL would not survive the \
                 compute being replaced. {VOLUME_FIX}, or set \
                 PROXIMADB_WAL_MOUNT_CHECK_DISABLE=1 to boot without this check"
            ))
        }
    };

    let wal_root = placement.effective_root.as_deref().unwrap_or("<unset>");
    let Some(volume) = &facts.volume else {
        return outcome(format!(
            "no durable volume is configured ([oltp.durable_volume] / \
             PROXIMADB_OLTP_DURABLE_VOLUME), so the WAL root {wal_root} has no volume known to \
             survive it"
        ));
    };

    if volume.holds_wal_root != Some(true) && declared_local {
        let where_it_is = match volume.holds_wal_root {
            Some(false) => format!("is not on the durable volume {}", volume.root.display()),
            _ => "is not a local path, so it cannot be on the durable volume".to_string(),
        };
        return WalBootVerdict::Refuse(format!(
            "refusing to start: durability_mode is declared local_volume but the WAL root \
             {wal_root} {where_it_is}; it would not survive the compute being replaced. Put \
             the WAL root on the volume — wal_local_dir (PROXIMADB_WAL_LOCAL_DIR) beneath {} — \
             or unset it to use the default data_dir/wal root beneath it. \
             PROXIMADB_WAL_MOUNT_CHECK_DISABLE does not lift this refusal",
            volume.root.display()
        ));
    }
    if volume.holds_wal_root != Some(true) {
        // Not declared: the every-root-on-the-volume check that follows names
        // the root, for every mode, exactly as before this preflight existed.
        return WalBootVerdict::Clear;
    }

    if volume.on_own_filesystem == Some(true) {
        return WalBootVerdict::Clear;
    }
    let examined = match (&volume.on_own_filesystem, &volume.probe_error) {
        (Some(false), _) => {
            let parent = volume
                .root
                .parent()
                .map(|parent| parent.display().to_string())
                .unwrap_or_default();
            format!(
                "the configured durable volume {} is on the same filesystem as its parent \
                 directory ({parent}), so the intended volume was not mounted there or the \
                 root is a subdirectory of the mount",
                volume.root.display()
            )
        }
        (_, Some(error)) => format!(
            "the configured durable volume {} could not be examined: {error}",
            volume.root.display()
        ),
        _ => format!(
            "the configured durable volume {} could not be examined",
            volume.root.display()
        ),
    };
    outcome(examined)
}

/// The volume root must already exist: creating it would turn an unmounted
/// mount point into an empty database on the root filesystem.
fn existing_root(root: &str) -> anyhow::Result<PathBuf> {
    let path = Path::new(root);
    if !path.is_absolute() {
        bail!("[oltp.durable_volume] root '{root}' must be an absolute path");
    }
    if !path.is_dir() {
        bail!(
            "refusing to start: the durable volume root {root} does not exist or is not a \
             directory (is the volume attached and mounted?)"
        );
    }
    path.canonicalize()
        .with_context(|| format!("resolving the durable volume root {root}"))
}

/// Resolve `path` against the cwd, canonicalising its nearest existing
/// ancestor (roots may not exist yet), so symlinks cannot fake containment.
/// Shared with the cold-backup unleased-state check (review round 2, MED-3:
/// the SPINE-5 symlink class applies to every recorded durable location).
pub(crate) fn resolve(path: &Path) -> anyhow::Result<PathBuf> {
    resolve_path(path, |path| Ok(path.exists())).map(|(resolved, _)| resolved)
}

fn resolve_path(
    path: &Path,
    exists: impl Fn(&Path) -> io::Result<bool>,
) -> anyhow::Result<(PathBuf, Option<PathBuf>)> {
    let absolute =
        std::path::absolute(path).with_context(|| format!("resolving {}", path.display()))?;
    let mut existing = absolute.as_path();
    let mut rest: Vec<std::ffi::OsString> = Vec::new();
    loop {
        if exists(existing)? {
            let ancestor = existing.canonicalize()?;
            let mut resolved = ancestor.clone();
            for part in rest.iter().rev() {
                resolved.push(part);
            }
            return Ok((resolved, Some(ancestor)));
        }
        match (existing.parent(), existing.file_name()) {
            (Some(parent), Some(name)) => {
                rest.push(name.to_os_string());
                existing = parent;
            }
            _ => return Ok((absolute, None)),
        }
    }
}

/// Every durable local root (all roles except the rebuildable SST cache, plus
/// env/config-chosen durable locations) must resolve under the volume. This
/// is the check TD-METERDIR-1 names `check_durable_roots_on_volume`; it runs
/// for every configuration that names a volume, whatever the WAL mode, and
/// the WAL-mode override does not lift it. The WAL root is among the roots
/// through the durable-locations entry: the explicit root, or the
/// `{data_dir}/wal` default. `env` is the process environment at boot and an
/// injected lookup in tests (the warehouse-root override reaches this through
/// `effective_durable_locations`).
fn check_durable_roots_on_volume_with_env(
    config: &Config,
    root: &Path,
    env: impl Fn(&str) -> Option<String>,
) -> anyhow::Result<()> {
    let mut offenders = Vec::new();
    for (role, path) in root_plan(config).local {
        if role == RootRole::SstCache {
            continue;
        }
        if !resolve(&path)?.starts_with(root) {
            offenders.push(format!("{role:?} ({})", path.display()));
        }
    }
    for location in durable_locations::effective_durable_locations(config, env) {
        if let Some(path) = durable_locations::local_path(&location.location)
            && !resolve(&path)?.starts_with(root)
        {
            offenders.push(format!("{} ({})", location.source, path.display()));
        }
    }
    if !offenders.is_empty() {
        bail!(
            "refusing to start: these durable locations are not on the durable volume {} and would \
             not survive the compute being replaced: {}",
            root.display(),
            offenders.join(", ")
        );
    }
    Ok(())
}

/// The epoch authority must be shared by every host that may own the volume,
/// so it can be neither implicit, relative, nor on the volume itself. A
/// `file://` URL is accepted for single-host and test setups, but it fences
/// only if it is a SHARED mount (NFS/EFS/Azure Files) — a per-host local disk
/// gives each host its own epoch log.
fn validated_control_url(volume: &DurableVolumeConfig, root: &Path) -> anyhow::Result<String> {
    let Some(url) = volume.control_url.clone().filter(|u| !u.trim().is_empty()) else {
        bail!(
            "[oltp.durable_volume] control_url (or PROXIMADB_OLTP_CONTROL_URL) is required: the \
             writer epoch must live in storage every host that may own the volume can reach"
        );
    };
    if let Some(local) = url.strip_prefix("file://") {
        let path = Path::new(local);
        if !path.is_absolute() {
            bail!("control_url '{url}' must be an absolute file:// path");
        }
        if resolve(path)?.starts_with(root) {
            bail!(
                "control_url '{url}' is on the durable volume; the epoch authority must outlive \
                 and be independent of the volume"
            );
        }
        tracing::warn!(
            control_url = %url,
            "file:// epoch authority: fencing across hosts requires this path to be a shared mount"
        );
    } else if !url.contains("://") {
        bail!("control_url '{url}' must be an object-store URL (s3://, az://, gs://, file:///…)");
    }
    Ok(url)
}

fn read_trimmed(path: &Path) -> anyhow::Result<Option<String>> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(Some(text.trim().to_string()).filter(|t| !t.is_empty())),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err).with_context(|| format!("reading {}", path.display())),
    }
}

/// Bind this volume to the epoch log (review F4). The log's newest grant names
/// the volume that owns it; a claimant must present that volume. A volume is
/// only ever given an identity when the log has none to compare against.
async fn bind_volume_identity(
    store: &ObjectStoreEpochStore,
    control_dir: &Path,
    timing: Timing,
) -> anyhow::Result<String> {
    let id_path = control_dir.join(VOLUME_ID_FILE);
    let on_volume = read_trimmed(&id_path)?;
    let latest = tokio::time::timeout(timing.check_timeout * 5, store.current())
        .await
        .context("timed out reading the writer-epoch log")??;
    let expected = latest
        .as_ref()
        .and_then(|grant| grant.claim.volume_id.clone());
    match (expected, on_volume) {
        (Some(expected), Some(found)) if expected == found => Ok(found),
        (Some(expected), Some(found)) => bail!(
            "refusing to start: this volume's identity {found} does not match the volume that \
             owns the epoch log ({expected}); is the right volume attached?"
        ),
        (Some(expected), None) => bail!(
            "refusing to start: the epoch log is bound to volume {expected}, but {} has no \
             identity marker (unmounted or wrong volume?)",
            control_dir.display()
        ),
        (None, Some(found)) => Ok(found),
        (None, None) => {
            let id = new_volume_id();
            let published = FileLockManager::compare_exchange_file(
                &id_path,
                None,
                format!("{id}\n").as_bytes(),
                &[],
            )
            .with_context(|| format!("writing {}", id_path.display()))?;
            if !published {
                bail!(
                    "could not create the volume identity at {} (contention)",
                    id_path.display()
                );
            }
            Ok(id)
        }
    }
}

fn read_fence(path: &Path) -> anyhow::Result<Option<(Vec<u8>, u64)>> {
    match std::fs::read(path) {
        Ok(bytes) => {
            let epoch = std::str::from_utf8(&bytes)
                .ok()
                .and_then(|text| text.trim().parse::<u64>().ok())
                .with_context(|| format!("unreadable fence file {}", path.display()))?;
            Ok(Some((bytes, epoch)))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err).with_context(|| format!("reading {}", path.display())),
    }
}

/// Write `epoch` to the volume's fence file with a byte-CAS (fsync'd file and
/// directory). An equal or newer epoch already on the volume is fatal.
fn publish_fence(path: &Path, epoch: u64) -> anyhow::Result<()> {
    let replacement = format!("{epoch}\n");
    for _ in 0..20 {
        let existing = read_fence(path)?;
        if let Some((_, current)) = &existing
            && *current >= epoch
        {
            bail!(
                "refusing to start: the durable volume is fenced at epoch {current} \
                 (this process won {epoch}); another writer owns it"
            );
        }
        let expected = existing.as_ref().map(|(bytes, _)| bytes.as_slice());
        if FileLockManager::compare_exchange_file(path, expected, replacement.as_bytes(), &[])
            .with_context(|| format!("publishing {}", path.display()))?
        {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    bail!(
        "could not publish the epoch fence at {} (persistent contention)",
        path.display()
    )
}

/// What the watchdog decided on one check.
#[derive(Debug, PartialEq, Eq)]
enum Verdict {
    /// Both sources were read and neither names a newer owner: renew the lease.
    Renew,
    /// A source could not be read: do NOT renew (the lease runs down), keep
    /// counting failures.
    Hold,
    Fenced(String),
}

fn judge(
    mine: u64,
    fence: anyhow::Result<Option<u64>>,
    authority: anyhow::Result<Option<u64>>,
    failures: &mut u32,
) -> Verdict {
    if let Ok(Some(volume_epoch)) = fence
        && volume_epoch > mine
    {
        return Verdict::Fenced(format!("the volume is fenced at epoch {volume_epoch}"));
    }
    if let Ok(Some(latest)) = authority
        && latest > mine
    {
        return Verdict::Fenced(format!("the epoch authority granted epoch {latest}"));
    }
    match (fence, authority) {
        (Ok(_), Ok(_)) => {
            *failures = 0;
            Verdict::Renew
        }
        (fence, authority) => {
            *failures += 1;
            if *failures >= MAX_FAILED_CHECKS {
                let fence_err = fence.err().map(|e| format!("{e:#}"));
                let authority_err = authority.err().map(|e| format!("{e:#}"));
                Verdict::Fenced(format!(
                    "{MAX_FAILED_CHECKS} ownership checks in a row failed (fence: {fence_err:?}, \
                     authority: {authority_err:?}); self-fencing rather than risk two writers"
                ))
            } else {
                Verdict::Hold
            }
        }
    }
}

async fn watchdog(
    store: Arc<ObjectStoreEpochStore>,
    fence_path: PathBuf,
    mine: u64,
    timing: Timing,
    fence: Arc<WriterFence>,
) {
    let mut failures = 0u32;
    let mut tick = tokio::time::interval(timing.interval);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tick.tick().await;
        let started = Instant::now();
        let volume = read_fence(&fence_path).map(|f| f.map(|(_, epoch)| epoch));
        let authority = match tokio::time::timeout(timing.check_timeout, store.current()).await {
            Ok(result) => result.map(|grant| grant.map(|g| g.epoch)),
            Err(_) => Err(anyhow::anyhow!(
                "epoch authority did not answer within {:?}",
                timing.check_timeout
            )),
        };
        match judge(mine, volume, authority, &mut failures) {
            Verdict::Renew => fence.renew_lease(started, timing.lease),
            Verdict::Hold => {
                tracing::warn!(
                    epoch = mine,
                    failures,
                    "writer-epoch check failed; the ownership lease is not renewed"
                );
            }
            Verdict::Fenced(reason) => {
                fence.mark_lost();
                tracing::error!(
                    epoch = mine,
                    %reason,
                    "writer fenced: another process owns the durable volume; exiting without flushing"
                );
                eprintln!("proximadb: writer epoch {mine} fenced ({reason}); exiting");
                std::process::exit(FENCED_EXIT_CODE);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proximadb::cluster::writer_epoch::WriterClaim;

    fn volume(root: &Path, control_url: Option<String>) -> DurableVolumeConfig {
        DurableVolumeConfig {
            root: root.display().to_string(),
            deployment_id: Some("default".to_string()),
            control_url,
            fence_check_interval_ms: 1000,
        }
    }

    /// ADR-098 M5 / review round 2 (L8): a LOCAL warehouse-root override off
    /// the durable volume refuses boot (fail-closed) — the override flows
    /// into `effective_durable_locations`, and this check treats every
    /// recorded local location as durable state that must survive compute
    /// replacement.
    fn on_volume_config(vol: &Path) -> Config {
        // Round 3 (L4): every config root ON the volume, so the warehouse
        // override is the only variable under test (Config::default()'s
        // cwd-relative roots would otherwise pile on as extra offenders).
        let mut config = Config::default();
        config.server.data_dir = vol.join("data");
        config.storage.metadata_url = format!("file://{}", vol.join("metadata").display());
        config.storage.storage_locations = vec![proximadb::core::config::StorageLocation {
            url: format!("file://{}", vol.join("collections").display()),
            ..Default::default()
        }];
        config.storage.wal_config.write_buffer_directory =
            format!("file://{}", vol.join("wal").display());
        config.storage.wal_config.wal_local_dir = None;
        config.storage.sst_config = None;
        config.queue = None;
        config
    }

    #[test]
    fn local_warehouse_override_off_volume_refuses_boot() {
        let dir = tempfile::tempdir().expect("tempdir");
        let vol_raw = dir.path().join("vol");
        std::fs::create_dir_all(&vol_raw).expect("mkdir");
        // Canonicalized like the production caller (resolve_durable_volume_root).
        let vol = vol_raw.canonicalize().expect("canonicalize");
        let config = on_volume_config(&vol);
        let outside = dir.path().join("pod-warehouse");
        std::fs::create_dir_all(&outside).expect("mkdir");
        let err = check_durable_roots_on_volume_with_env(&config, &vol, |key| {
            (key == "PROXIMADB_WAREHOUSE_ROOT_URL").then(|| format!("file://{}", outside.display()))
        })
        .expect_err("warehouse off the volume");
        let message = format!("{err:#}");
        assert!(message.contains("refusing to start"), "{message}");
        assert!(
            message.contains("PROXIMADB_WAREHOUSE_ROOT_URL"),
            "names the variable: {message}"
        );

        // Positive control: the SAME config with the override ON the volume
        // passes the check.
        let inside = vol.join("warehouse");
        std::fs::create_dir_all(&inside).expect("mkdir");
        check_durable_roots_on_volume_with_env(&config, &vol, |key| {
            (key == "PROXIMADB_WAREHOUSE_ROOT_URL").then(|| format!("file://{}", inside.display()))
        })
        .expect("on-volume warehouse override passes");
    }

    #[test]
    fn control_url_must_be_explicit_absolute_and_off_volume() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path().join("vol");
        std::fs::create_dir_all(&root)?;
        let root = root.canonicalize()?;
        assert!(validated_control_url(&volume(&root, None), &root).is_err());
        assert!(
            validated_control_url(&volume(&root, Some("file://rel/ctl".into())), &root).is_err()
        );
        let on_volume = format!("file://{}/ctl", root.display());
        assert!(validated_control_url(&volume(&root, Some(on_volume)), &root).is_err());
        assert!(validated_control_url(&volume(&root, Some("bare/path".into())), &root).is_err());
        let off_volume = format!("file://{}/ctl", dir.path().display());
        assert!(validated_control_url(&volume(&root, Some(off_volume)), &root).is_ok());
        assert!(
            validated_control_url(&volume(&root, Some("s3://bucket/ctl".into())), &root).is_ok()
        );
        Ok(())
    }

    #[test]
    fn a_missing_root_is_never_created() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let missing = dir.path().join("not-mounted");
        assert!(existing_root(&missing.display().to_string()).is_err());
        assert!(!missing.exists(), "the root must not be created");
        Ok(())
    }

    #[test]
    fn fence_refuses_an_equal_or_newer_owner() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let fence = dir.path().join(CONTROL_DIR).join(FENCE_FILE);
        std::fs::create_dir_all(dir.path().join(CONTROL_DIR))?;
        publish_fence(&fence, 3)?;
        assert_eq!(read_fence(&fence)?.map(|(_, e)| e), Some(3));
        assert!(
            publish_fence(&fence, 3).is_err(),
            "equal epoch must be refused"
        );
        assert!(
            publish_fence(&fence, 2).is_err(),
            "older epoch must be refused"
        );
        publish_fence(&fence, 4)?;
        assert_eq!(read_fence(&fence)?.map(|(_, e)| e), Some(4));
        Ok(())
    }

    #[test]
    fn watchdog_renews_only_on_a_fully_successful_check() {
        let mut failures = 0;
        assert_eq!(
            judge(5, Ok(Some(5)), Ok(Some(5)), &mut failures),
            Verdict::Renew
        );
        assert!(matches!(
            judge(5, Ok(Some(6)), Ok(Some(5)), &mut failures),
            Verdict::Fenced(_)
        ));
        assert!(matches!(
            judge(5, Ok(Some(5)), Ok(Some(7)), &mut failures),
            Verdict::Fenced(_)
        ));
        let lost = || Err(anyhow::anyhow!("unreachable"));
        assert_eq!(judge(5, Ok(Some(5)), lost(), &mut failures), Verdict::Hold);
        assert_eq!(judge(5, lost(), Ok(Some(5)), &mut failures), Verdict::Hold);
        assert!(matches!(
            judge(5, Ok(Some(5)), lost(), &mut failures),
            Verdict::Fenced(_)
        ));
        // A successful check resets the streak.
        let mut failures = 2;
        assert_eq!(
            judge(5, Ok(None), Ok(Some(5)), &mut failures),
            Verdict::Renew
        );
        assert_eq!(failures, 0);
    }

    #[test]
    fn takeover_grace_covers_the_previous_owners_lease() {
        let timing = Timing::from_interval_ms(200);
        assert!(timing.takeover_grace() > timing.lease);
        assert!(timing.check_timeout <= timing.interval);
    }

    // Review F4: an unmounted or foreign volume can never take over the log.
    #[tokio::test]
    async fn volume_identity_binds_the_epoch_log() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let ctl = format!("file://{}/ctl", dir.path().display());
        std::fs::create_dir_all(dir.path().join("ctl"))?;
        let store = ObjectStoreEpochStore::from_url(&ctl, "dep")?;
        let timing = Timing::from_interval_ms(200);
        let vol_a = dir.path().join("a/_control");
        let vol_b = dir.path().join("b/_control");
        std::fs::create_dir_all(&vol_a)?;
        std::fs::create_dir_all(&vol_b)?;

        // First boot: the volume is given an identity and claims epoch 1 with it.
        let id_a = bind_volume_identity(&store, &vol_a, timing).await?;
        let mut claim: WriterClaim = claim_for_this_process();
        claim.volume_id = Some(id_a.clone());
        store.acquire_next(&claim).await?;

        // The same volume rebinds to the same identity.
        assert_eq!(bind_volume_identity(&store, &vol_a, timing).await?, id_a);
        // An empty (e.g. unmounted) volume is refused and NOT given an identity.
        assert!(bind_volume_identity(&store, &vol_b, timing).await.is_err());
        assert!(!vol_b.join(VOLUME_ID_FILE).exists());
        // A different volume's identity is refused.
        std::fs::write(vol_b.join(VOLUME_ID_FILE), "someone-else\n")?;
        assert!(bind_volume_identity(&store, &vol_b, timing).await.is_err());
        Ok(())
    }

    #[test]
    fn resolve_canonicalises_the_existing_prefix() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let real = dir.path().join("real");
        std::fs::create_dir_all(&real)?;
        let resolved = resolve(&real.join("not-yet/created"))?;
        assert!(resolved.starts_with(real.canonicalize()?));
        Ok(())
    }

    #[test]
    fn relational_wal_requires_its_file_and_directory_on_the_volume() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let volume = temp.path().canonicalize()?;
        let parent = volume.join("pgwire");
        let wal = parent.join("canonical-records.wal");

        // A fresh volume has neither the WAL nor its directory.
        assert_eq!(holds_relational_wal(&wal, &volume, |_| Ok(1)), Some(true));
        std::fs::create_dir(&parent)?;
        std::fs::File::create(&wal)?;
        // A different mount can cover the directory or the active file alone.
        for other_mount in [&parent, &wal] {
            assert_eq!(
                holds_relational_wal(&wal, &volume, |path| {
                    Ok(if path == other_mount { 2 } else { 1 })
                }),
                Some(false)
            );
        }
        assert_eq!(
            holds_relational_wal(&wal, &volume, |_| Err(io::ErrorKind::Unsupported.into())),
            None
        );
        Ok(())
    }

    // ---- TD-METERDIR-1 step 13: the WAL-mode preflight ----------------------
    //
    // `decide_wal_boot` is pure, so every case in the step's criterion is a
    // fact table here. The boot-sequence tests further down show where the
    // decision sits: before `_control` is created on the volume and before a
    // volume identity is bound.

    fn placement(
        mode: DurabilityMode,
        declared: bool,
        explicit_root: Option<&str>,
        effective_root: Option<&str>,
    ) -> WalPlacement {
        WalPlacement {
            mode,
            declared,
            explicit_root: explicit_root.map(str::to_string),
            effective_root: effective_root.map(str::to_string),
        }
    }

    fn volume_facts(
        root: &Path,
        on_own_filesystem: Option<bool>,
        holds_wal_root: Option<bool>,
    ) -> VolumeFacts {
        VolumeFacts {
            root: root.to_path_buf(),
            on_own_filesystem,
            probe_error: None,
            holds_wal_root,
            holds_relational_wal: None,
        }
    }

    fn facts(
        placement: WalPlacement,
        object_store_data: bool,
        volume: Option<VolumeFacts>,
        override_set: bool,
    ) -> WalBootFacts {
        WalBootFacts {
            placement,
            object_store_data,
            volume,
            override_set,
            relational_wal: PathBuf::from("/srv/data/pgwire/canonical-records.wal"),
        }
    }

    fn refusal(facts: &WalBootFacts) -> String {
        match decide_wal_boot(facts) {
            WalBootVerdict::Refuse(message) => message,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    fn warning(facts: &WalBootFacts) -> String {
        match decide_wal_boot(facts) {
            WalBootVerdict::Warn(message) => message,
            other => panic!("expected a warning, got {other:?}"),
        }
    }

    fn default_root() -> Option<&'static str> {
        Some("file:///srv/data/wal")
    }

    fn on_volume_root() -> Option<&'static str> {
        Some("file:///mnt/wal/data/wal")
    }

    #[test]
    fn declared_local_volume_without_a_volume_is_refused_unless_overridden() {
        let local = placement(DurabilityMode::LocalVolume, true, None, default_root());
        let refused = refusal(&facts(local.clone(), true, None, false));
        for expected in [
            "refusing to start",
            "declared local_volume",
            "no durable volume is configured",
            // the setting to add, the other way out, the root left unprotected,
            // the override
            "PROXIMADB_OLTP_DURABLE_VOLUME",
            "object_store_serverless",
            "/srv/data/wal",
            "PROXIMADB_WAL_MOUNT_CHECK_DISABLE",
        ] {
            assert!(
                refused.contains(expected),
                "{expected:?} missing from: {refused}"
            );
        }

        let warned = warning(&facts(local, true, None, true));
        assert!(
            warned.contains("PROXIMADB_WAL_MOUNT_CHECK_DISABLE is set"),
            "{warned}"
        );
        assert!(
            warned.contains("no durable volume is configured"),
            "{warned}"
        );
    }

    #[test]
    fn a_wal_root_outside_the_volume_is_refused_and_the_override_does_not_lift_it() {
        let volume = Path::new("/mnt/wal");
        let outside = placement(
            DurabilityMode::LocalVolume,
            true,
            Some("file:///ephemeral/wal"),
            Some("file:///ephemeral/wal"),
        );
        // The volume itself passes the probe: the WAL root is what is refused.
        for override_set in [false, true] {
            let refused = refusal(&facts(
                outside.clone(),
                true,
                Some(volume_facts(volume, Some(true), Some(false))),
                override_set,
            ));
            for expected in [
                "refusing to start",
                "/ephemeral/wal",
                "/mnt/wal",
                "does not lift",
            ] {
                assert!(
                    refused.contains(expected),
                    "override={override_set}: {expected:?} missing from: {refused}"
                );
            }
        }
    }

    #[test]
    fn a_volume_root_on_its_parents_filesystem_is_refused_unless_overridden() {
        let volume = Path::new("/mnt/wal");
        let refused = refusal(&facts(
            placement(DurabilityMode::LocalVolume, true, None, on_volume_root()),
            true,
            Some(volume_facts(volume, Some(false), Some(true))),
            false,
        ));
        for expected in [
            "refusing to start",
            "same filesystem as its parent",
            "/mnt/wal",
            "(/mnt)",
            "mount point itself",
            "data_dir beneath it",
            "PROXIMADB_WAL_MOUNT_CHECK_DISABLE",
        ] {
            assert!(
                refused.contains(expected),
                "{expected:?} missing from: {refused}"
            );
        }

        let warned = warning(&facts(
            placement(DurabilityMode::LocalVolume, true, None, on_volume_root()),
            true,
            Some(volume_facts(volume, Some(false), Some(true))),
            true,
        ));
        assert!(warned.contains("same filesystem as its parent"), "{warned}");
        assert!(
            warned.contains("PROXIMADB_WAL_MOUNT_CHECK_DISABLE is set"),
            "{warned}"
        );
    }

    #[test]
    fn a_volume_root_on_its_own_filesystem_boots_a_declared_local_volume() {
        let volume = Path::new("/mnt/wal");
        for override_set in [false, true] {
            assert_eq!(
                decide_wal_boot(&facts(
                    placement(DurabilityMode::LocalVolume, true, None, on_volume_root()),
                    true,
                    Some(volume_facts(volume, Some(true), Some(true))),
                    override_set,
                )),
                WalBootVerdict::Clear,
                "override={override_set}: nothing to report once the volume passes"
            );
        }
    }

    #[test]
    fn a_volume_the_probe_could_not_examine_counts_as_unmounted() {
        let mut unexamined = volume_facts(Path::new("/mnt/wal"), None, Some(true));
        unexamined.probe_error = Some("permission denied".into());
        let refused = refusal(&facts(
            placement(DurabilityMode::LocalVolume, true, None, on_volume_root()),
            true,
            Some(unexamined.clone()),
            false,
        ));
        assert!(
            refused.contains("could not be examined: permission denied"),
            "{refused}"
        );
        let warned = warning(&facts(
            placement(DurabilityMode::LocalVolume, true, None, on_volume_root()),
            true,
            Some(unexamined),
            true,
        ));
        assert!(warned.contains("could not be examined"), "{warned}");
    }

    #[test]
    fn an_inferred_local_volume_with_object_store_data_warns_and_never_refuses() {
        let volumes = [
            None,
            Some(volume_facts(Path::new("/mnt/wal"), Some(false), Some(true))),
            Some(volume_facts(Path::new("/mnt/wal"), None, Some(true))),
        ];
        for volume in &volumes {
            for override_set in [false, true] {
                let warned = warning(&facts(
                    placement(DurabilityMode::LocalVolume, false, None, default_root()),
                    true,
                    volume.clone(),
                    override_set,
                ));
                for expected in [
                    "inferred as local_volume",
                    "Not refused",
                    "durability_mode",
                    "object_store_serverless",
                ] {
                    assert!(
                        warned.contains(expected),
                        "override={override_set}: {expected:?} missing from: {warned}"
                    );
                }
            }
        }
        // A WAL root off the configured volume is the every-root check's
        // refusal (it names the root for every mode), not this preflight's.
        assert_eq!(
            decide_wal_boot(&facts(
                placement(
                    DurabilityMode::LocalVolume,
                    false,
                    Some("file:///elsewhere"),
                    Some("file:///elsewhere"),
                ),
                true,
                Some(volume_facts(Path::new("/mnt/wal"), Some(true), Some(false))),
                false,
            )),
            WalBootVerdict::Clear
        );
        // A volume that passes the test and holds the WAL root leaves nothing
        // to report: an inferred mode is not warned for a sound placement.
        assert_eq!(
            decide_wal_boot(&facts(
                placement(DurabilityMode::LocalVolume, false, None, on_volume_root()),
                true,
                Some(volume_facts(Path::new("/mnt/wal"), Some(true), Some(true))),
                false,
            )),
            WalBootVerdict::Clear
        );
    }

    #[test]
    fn local_only_storage_is_neither_refused_nor_warned() {
        let volumes = [
            None,
            Some(volume_facts(Path::new("/srv/db"), Some(false), Some(true))),
            Some(volume_facts(Path::new("/srv/db"), Some(true), Some(true))),
        ];
        for declared in [true, false] {
            for volume in &volumes {
                assert_eq!(
                    decide_wal_boot(&facts(
                        placement(
                            DurabilityMode::LocalVolume,
                            declared,
                            None,
                            Some("file:///srv/db/wal"),
                        ),
                        false,
                        volume.clone(),
                        false,
                    )),
                    WalBootVerdict::Clear,
                    "declared={declared} volume={volume:?}"
                );
            }
        }
    }

    #[test]
    fn a_declared_serverless_mode_with_a_local_wal_root_is_a_conflict() {
        let conflict = placement(
            DurabilityMode::ObjectStoreServerless,
            true,
            Some("file:///waldisk"),
            Some("file:///waldisk"),
        );
        let volumes = [
            None,
            Some(volume_facts(Path::new("/mnt/wal"), Some(true), Some(false))),
        ];
        for volume in &volumes {
            for override_set in [false, true] {
                let refused = refusal(&facts(conflict.clone(), true, volume.clone(), override_set));
                for expected in [
                    "refusing to start",
                    "object_store_serverless",
                    "/waldisk",
                    // both ways out, and the file that is the second one
                    "unset the local root",
                    "declare durability_mode = \"local_volume\"",
                    "config/cloud-object-store-volume.toml",
                ] {
                    assert!(
                        refused.contains(expected),
                        "override={override_set}: {expected:?} missing from: {refused}"
                    );
                }
            }
        }
        // Not a conflict when the mode was not declared, the data is local,
        // or the explicit root is itself on an object store.
        assert_eq!(
            decide_wal_boot(&facts(
                placement(
                    DurabilityMode::ObjectStoreServerless,
                    false,
                    Some("file:///waldisk"),
                    Some("file:///waldisk"),
                ),
                true,
                None,
                false,
            )),
            WalBootVerdict::Clear
        );
        assert_eq!(
            decide_wal_boot(&facts(
                placement(
                    DurabilityMode::ObjectStoreServerless,
                    true,
                    Some("file:///waldisk"),
                    Some("file:///waldisk"),
                ),
                false,
                None,
                false,
            )),
            WalBootVerdict::Clear
        );
        // The vector WAL can use an object store while relational writes
        // still need a verified local mount. An explicit override warns.
        for explicit_root in [None, Some("s3://bucket/wal")] {
            let serverless = placement(
                DurabilityMode::ObjectStoreServerless,
                true,
                explicit_root,
                explicit_root,
            );
            let refused = refusal(&facts(serverless.clone(), true, None, false));
            for expected in [
                "declared object_store_serverless",
                "relational WAL",
                "/srv/data/pgwire/canonical-records.wal",
                "SQL and document tables",
            ] {
                assert!(refused.contains(expected), "{expected:?}: {refused}");
            }
            let warned = warning(&facts(serverless.clone(), true, None, true));
            assert!(warned.contains("PROXIMADB_WAL_MOUNT_CHECK_DISABLE"));

            let mounted = VolumeFacts {
                holds_relational_wal: Some(true),
                ..volume_facts(Path::new("/srv"), Some(true), None)
            };
            assert_eq!(
                decide_wal_boot(&facts(
                    serverless.clone(),
                    true,
                    Some(mounted.clone()),
                    false
                )),
                WalBootVerdict::Clear
            );
            let unverified = VolumeFacts {
                on_own_filesystem: None,
                ..mounted.clone()
            };
            assert!(matches!(
                decide_wal_boot(&facts(serverless.clone(), true, Some(unverified), false)),
                WalBootVerdict::Refuse(_)
            ));
            let outside = VolumeFacts {
                holds_relational_wal: Some(false),
                ..mounted
            };
            for override_set in [false, true] {
                assert!(
                    refusal(&facts(
                        serverless.clone(),
                        true,
                        Some(outside.clone()),
                        override_set
                    ))
                    .contains("outside the configured durable volume")
                );
            }
        }
        // Not this check's concern: the mode was only inferred, or the data is
        // local.
        assert_eq!(
            decide_wal_boot(&facts(
                placement(DurabilityMode::ObjectStoreServerless, false, None, None),
                true,
                None,
                false,
            )),
            WalBootVerdict::Clear
        );
        assert_eq!(
            decide_wal_boot(&facts(
                placement(DurabilityMode::ObjectStoreServerless, true, None, None),
                false,
                None,
                false,
            )),
            WalBootVerdict::Clear
        );
    }

    #[test]
    fn a_wal_root_that_is_not_local_cannot_satisfy_a_declared_local_volume() {
        let refused = refusal(&facts(
            placement(
                DurabilityMode::LocalVolume,
                true,
                Some("s3://bucket/wal"),
                Some("s3://bucket/wal"),
            ),
            true,
            Some(volume_facts(Path::new("/mnt/wal"), Some(true), None)),
            false,
        ));
        assert!(refused.contains("not a local path"), "{refused}");
        assert!(refused.contains("s3://bucket/wal"), "{refused}");
    }

    #[test]
    fn the_override_accepts_the_registry_booleans_and_nothing_else() {
        for yes in ["1", "true", "on", "yes", "TRUE", " yes "] {
            assert!(mount_check_disabled(Some(yes.to_string())), "{yes}");
        }
        for no in ["0", "false", "off", "no"] {
            assert!(!mount_check_disabled(Some(no.to_string())), "{no}");
        }
        assert!(
            !mount_check_disabled(None) && !mount_check_disabled(Some(String::new())),
            "unset and empty keep the check on"
        );
        assert!(
            !mount_check_disabled(Some("2".to_string())),
            "an unknown value never silences a refusal"
        );
    }

    // ---- the real probe: nothing injected -----------------------------------

    /// A directory created inside another one shares its parent's filesystem.
    /// That is what a volume root looks like when the volume was never
    /// mounted, or when it is a directory on the container's own writable
    /// layer.
    #[cfg(unix)]
    #[test]
    fn a_plain_directory_is_not_on_a_filesystem_of_its_own() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let vol = dir.path().join("vol");
        std::fs::create_dir_all(&vol)?;
        assert!(!on_own_filesystem(&vol.canonicalize()?, device_of)?);
        Ok(())
    }

    /// `stat(2)` gives `/dev` a device id of its own on Linux (devtmpfs or
    /// tmpfs: 216 against 163 for `/` in a container) and on macOS (devfs:
    /// 1410337237 against 16777229). Read-only, no privileges.
    #[cfg(unix)]
    #[test]
    fn dev_is_on_a_filesystem_of_its_own() -> anyhow::Result<()> {
        assert!(on_own_filesystem(Path::new("/dev"), device_of)?);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn the_filesystem_root_and_a_missing_path_are_not_volumes() -> anyhow::Result<()> {
        assert!(!on_own_filesystem(Path::new("/"), device_of)?);
        assert_eq!(
            device_of(Path::new("/nonexistent-proximaDB-probe/x"))
                .unwrap_err()
                .kind(),
            io::ErrorKind::NotFound
        );
        Ok(())
    }

    // ---- where the decision sits in the boot sequence -----------------------

    /// An environment lookup a test injects.
    type InjectedEnv<'a> = &'a dyn Fn(&str) -> Option<String>;

    /// The injected environment, and device ids that make every root look
    /// like a volume (`own_filesystem`) or the real ones.
    struct InjectedProbe<'a> {
        env: InjectedEnv<'a>,
        own_filesystem: bool,
        next_device: std::cell::Cell<u64>,
    }

    impl<'a> InjectedProbe<'a> {
        fn new(env: InjectedEnv<'a>, own_filesystem: bool) -> Self {
            Self {
                env,
                own_filesystem,
                next_device: std::cell::Cell::new(1_000),
            }
        }
    }

    impl BootProbe for InjectedProbe<'_> {
        fn env(&self, key: &str) -> Option<String> {
            (self.env)(key)
        }

        fn device_of(&self, path: &Path) -> io::Result<u64> {
            if !self.own_filesystem {
                return device_of(path);
            }
            let next = self.next_device.get() + 1;
            self.next_device.set(next);
            Ok(next)
        }
    }

    fn no_env(_: &str) -> Option<String> {
        None
    }

    fn override_env(key: &str) -> Option<String> {
        (key == WAL_MOUNT_CHECK_DISABLE).then(|| "1".to_string())
    }

    fn volume_settings(root: &Path, control_url: String) -> DurableVolumeConfig {
        DurableVolumeConfig {
            root: root.display().to_string(),
            deployment_id: Some("wal-mode".to_string()),
            control_url: Some(control_url),
            // The writer fence is process-global: keep its lease from lapsing
            // under a later test in this process.
            fence_check_interval_ms: 3_600_000,
        }
    }

    /// Collection data and catalog on an object store, a local WAL write
    /// buffer (the TD-SPINE-5 mixed shape: it infers `local_volume`), and
    /// every local root beneath `data_dir`. No durable volume.
    fn object_store_config(data_dir: &Path, declared: Option<DurabilityMode>) -> Config {
        let mut config = Config::default();
        config.server.data_dir = data_dir.to_path_buf();
        config.storage.metadata_url = "s3://bucket/metadata".into();
        config.storage.storage_locations = vec![proximadb::core::config::StorageLocation {
            url: "s3://bucket/collections".into(),
            ..Default::default()
        }];
        config.storage.wal_config.write_buffer_directory =
            format!("file://{}/write_buffer", data_dir.display());
        config.storage.wal_config.durability_mode = declared;
        config.storage.sst_config = None;
        config.queue = None;
        config
    }

    /// A tempdir holding a "volume" (`vol`, a plain directory, which the real
    /// probe reports as not on a filesystem of its own) and an epoch
    /// authority beside it (`ctl`).
    struct Unmounted {
        _dir: tempfile::TempDir,
        vol: PathBuf,
    }

    impl Unmounted {
        fn new() -> anyhow::Result<Self> {
            let dir = tempfile::tempdir()?;
            std::fs::create_dir_all(dir.path().join("ctl"))?;
            std::fs::create_dir_all(dir.path().join("vol"))?;
            let vol = dir.path().join("vol").canonicalize()?;
            Ok(Self { _dir: dir, vol })
        }

        fn control_url(&self) -> String {
            format!("file://{}", self._dir.path().join("ctl").display())
        }

        /// `object_store_config`, with `vol` as the durable volume.
        fn config(&self, declared: Option<DurabilityMode>) -> Config {
            let mut config = object_store_config(&self.vol.join("data"), declared);
            config.oltp = Some(OltpConfig {
                atomic_commit: false,
                durable_volume: Some(volume_settings(&self.vol, self.control_url())),
            });
            config
        }

        fn volume_id(&self) -> PathBuf {
            self.vol.join(CONTROL_DIR).join(VOLUME_ID_FILE)
        }
    }

    /// TD-METERDIR-1 step 13: an existing directory with no volume mounted
    /// fails the declared `local_volume` preflight with the REAL probe, before
    /// `_control` is created on it and before the writer records its identity.
    #[tokio::test]
    async fn an_unmounted_volume_fails_before_the_writer_records_its_identity() -> anyhow::Result<()>
    {
        let unmounted = Unmounted::new()?;
        let config = unmounted.config(Some(DurabilityMode::LocalVolume));
        let err = acquire_with(&config, &ProcessProbe)
            .await
            .err()
            .expect("the preflight refuses");
        let message = format!("{err:#}");
        assert!(message.contains("refusing to start"), "{message}");
        assert!(
            message.contains("same filesystem as its parent"),
            "{message}"
        );
        assert!(
            !unmounted.vol.join(CONTROL_DIR).exists(),
            "nothing is created on a volume that is not mounted"
        );
        assert!(!unmounted.volume_id().exists());
        Ok(())
    }

    /// With the named override the same configuration gets past the preflight
    /// with the real probe and binds an identity: the refusal became a
    /// warning, and only that.
    #[tokio::test]
    async fn the_override_boots_an_unmounted_volume_and_binds_an_identity() -> anyhow::Result<()> {
        let unmounted = Unmounted::new()?;
        let config = unmounted.config(Some(DurabilityMode::LocalVolume));
        let guard = acquire_with(&config, &InjectedProbe::new(&override_env, false))
            .await?
            .expect("boots with the override");
        assert_eq!(guard.epoch, 1);
        assert!(unmounted.volume_id().is_file());
        Ok(())
    }

    /// A volume that passes the probe lets a declared `local_volume` bind its
    /// identity.
    #[tokio::test]
    async fn a_declared_local_volume_binds_its_identity_once_the_volume_passes()
    -> anyhow::Result<()> {
        let unmounted = Unmounted::new()?;
        let config = unmounted.config(Some(DurabilityMode::LocalVolume));
        let guard = acquire_with(&config, &InjectedProbe::new(&no_env, true))
            .await?
            .expect("boots");
        assert_eq!(guard.epoch, 1);
        assert!(unmounted.volume_id().is_file());
        Ok(())
    }

    /// No volume at all: refused without the override, `Ok(None)` with it.
    #[tokio::test]
    async fn no_volume_is_refused_for_a_declared_local_volume_except_with_the_override()
    -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let config =
            object_store_config(&temp.path().join("data"), Some(DurabilityMode::LocalVolume));
        let err = acquire_with(&config, &InjectedProbe::new(&no_env, true))
            .await
            .err()
            .expect("refused");
        let message = format!("{err:#}");
        assert!(
            message.contains("no durable volume is configured"),
            "{message}"
        );
        let guard = acquire_with(&config, &InjectedProbe::new(&override_env, true)).await?;
        assert!(guard.is_none(), "no volume configured: nothing to fence");
        Ok(())
    }

    /// The WAL root outside the configured volume is refused by name, with
    /// the override or without: the refusal the override does not lift.
    #[tokio::test]
    async fn a_wal_root_off_the_volume_is_refused_by_name_override_or_not() -> anyhow::Result<()> {
        let unmounted = Unmounted::new()?;
        let mut config = unmounted.config(Some(DurabilityMode::LocalVolume));
        let elsewhere = unmounted._dir.path().join("elsewhere");
        std::fs::create_dir_all(&elsewhere)?;
        config.storage.wal_config.wal_local_dir = Some(format!("file://{}", elsewhere.display()));
        let envs: [InjectedEnv<'static>; 2] = [&no_env, &override_env];
        for env in envs {
            let err = acquire_with(&config, &InjectedProbe::new(env, true))
                .await
                .err()
                .expect("refused");
            let message = format!("{err:#}");
            assert!(message.contains("refusing to start"), "{message}");
            assert!(
                message.contains(&elsewhere.display().to_string()),
                "names the root: {message}"
            );
            assert!(message.contains("does not lift"), "{message}");
            assert!(!unmounted.vol.join(CONTROL_DIR).exists());
        }
        Ok(())
    }

    /// Local-only storage with a declared `local_volume` boots on the same
    /// plain directory: no refusal, nothing to warn about.
    #[tokio::test]
    async fn local_only_storage_boots_a_declared_local_volume_on_a_plain_directory()
    -> anyhow::Result<()> {
        let unmounted = Unmounted::new()?;
        let mut config = on_volume_config(&unmounted.vol);
        config.storage.wal_config.durability_mode = Some(DurabilityMode::LocalVolume);
        config.oltp = Some(OltpConfig {
            atomic_commit: false,
            durable_volume: Some(volume_settings(&unmounted.vol, unmounted.control_url())),
        });
        let guard = acquire_with(&config, &ProcessProbe)
            .await?
            .expect("all-local storage is never refused");
        assert_eq!(guard.epoch, 1);
        Ok(())
    }

    /// A legacy configuration (mode inferred) with object-store data boots on
    /// the same plain directory: warned, not refused (ADR-098 D3).
    #[tokio::test]
    async fn an_inferred_local_volume_boots_on_a_plain_directory() -> anyhow::Result<()> {
        let unmounted = Unmounted::new()?;
        let config = unmounted.config(None);
        let guard = acquire_with(&config, &ProcessProbe)
            .await?
            .expect("an inferred mode is never refused");
        assert_eq!(guard.epoch, 1);
        Ok(())
    }

    /// The conflict is refused through the boot sequence too, override or not.
    #[tokio::test]
    async fn a_serverless_preset_with_a_local_wal_root_is_refused_at_boot() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let mut config = object_store_config(
            &temp.path().join("data"),
            Some(DurabilityMode::ObjectStoreServerless),
        );
        config.storage.wal_config.wal_local_dir = Some("file:///waldisk".into());
        let err = acquire_with(&config, &InjectedProbe::new(&override_env, true))
            .await
            .err()
            .expect("refused");
        let message = format!("{err:#}");
        assert!(message.contains("refusing to start"), "{message}");
        assert!(message.contains("unset the local root"), "{message}");
        assert!(
            message.contains("declare durability_mode = \"local_volume\""),
            "{message}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn serverless_boot_binds_the_mounted_relational_volume() -> anyhow::Result<()> {
        struct Mounted<'a>(&'a Path);
        impl BootProbe for Mounted<'_> {
            fn env(&self, _: &str) -> Option<String> {
                None
            }
            fn device_of(&self, path: &Path) -> io::Result<u64> {
                Ok(if path.starts_with(self.0) { 2 } else { 1 })
            }
        }
        let layout = Unmounted::new()?;
        let mut config = layout.config(Some(DurabilityMode::ObjectStoreServerless));
        config.storage.wal_config.write_buffer_directory = "s3://bucket/wal".into();
        let guard = acquire_with(&config, &Mounted(&layout.vol))
            .await?
            .expect("mounted");
        assert_eq!(guard.epoch, 1);
        assert!(layout.volume_id().is_file());
        Ok(())
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn serverless_override_cannot_bypass_a_misplaced_wal() -> anyhow::Result<()> {
        for link in ["pgwire", "pgwire/canonical-records.wal"] {
            for dangling in [false, true] {
                let layout = Unmounted::new()?;
                let config = layout.config(Some(DurabilityMode::ObjectStoreServerless));
                let path = config.server.data_dir.join(link);
                std::fs::create_dir_all(path.parent().unwrap())?;
                let target = layout._dir.path().join("elsewhere");
                if !dangling {
                    if link == "pgwire" {
                        std::fs::create_dir(&target)?;
                    } else {
                        std::fs::write(&target, b"")?;
                    }
                }
                std::os::unix::fs::symlink(target, path)?;
                let error = acquire_with(&config, &InjectedProbe::new(&override_env, false))
                    .await
                    .err()
                    .expect("placement must be established");
                assert!(
                    error
                        .to_string()
                        .contains("outside the configured durable volume"),
                    "{error}"
                );
                assert!(!layout.vol.join(CONTROL_DIR).exists());
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn serverless_boot_checks_the_relational_wal_before_acquiring_epoch() -> anyhow::Result<()>
    {
        let temp = tempfile::tempdir()?;
        let data = temp.path().join("data");
        let config = object_store_config(&data, Some(DurabilityMode::ObjectStoreServerless));
        let probe = InjectedProbe::new(&|_| None, false);
        let result = acquire_with(&config, &probe).await;
        let error = result
            .err()
            .expect("unverified relational WAL must refuse startup");
        assert!(
            error
                .to_string()
                .contains("no verified durable volume for the relational WAL")
        );
        assert!(!data.exists());
        Ok(())
    }
}
