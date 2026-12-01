//! Durable state a server writes OUTSIDE its leased storage roots.
//!
//! Some durable locations are chosen by per-process environment (k8s/ECS task
//! spec, systemd `Environment=`) or by config sections the ownership lease does
//! not cover. A cold backup run from an operator's shell cannot see the
//! server's environment, so the SERVING process records what it actually
//! resolved — absolute paths, from its own env + config + cwd — in
//! `<data_dir>/.proximadb-durable-locations.json` at boot. Backup reads that
//! record (and also checks its own environment) and refuses if any recorded
//! local location lies outside every leased root, instead of silently
//! producing a backup that omits it.

use std::path::{Path, PathBuf};

use proximadb::core::Config;
use proximadb::storage::persistence::write_ahead_log::{
    ResolvedDurabilityMode,
    config::{DurabilityMode, DurabilityModeSource, resolve_durability_mode},
};
use serde::{Deserialize, Serialize};

pub(crate) const DURABLE_LOCATIONS_FILE: &str = ".proximadb-durable-locations.json";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DurableLocation {
    /// Where the location came from (config key or env var) — for the operator.
    pub(crate) source: String,
    /// The location as resolved by the process that recorded it: an absolute
    /// local path, or a remote URL (object storage is durable on its own).
    pub(crate) location: String,
    /// TD-SPINE-5 (ADR-098 D3): the WAL durability mode in force for this
    /// location — `Some` on WAL-serving entries, `None` on unrelated ones.
    /// Additive (`serde(default)`): records written before the field existed
    /// read back with `None`.
    #[serde(default)]
    pub(crate) durability_mode: Option<DurabilityMode>,
}

/// TD-SPINE-5: the boot durability-mode resolution, computed from `config`
/// and the INJECTED env (test seam) using the same pure ladder the engine
/// uses: declared (`PROXIMADB_WAL_DURABILITY_MODE` > TOML
/// `durability_mode`) > a set `wal_local_dir` (`PROXIMADB_WAL_LOCAL_DIR` >
/// TOML) ⇒ `local_volume` > the scheme of `write_buffer_directory`. The
/// `{data_dir}/wal` default root applies in `local_volume` with no explicit
/// root.
///
/// TD-METERDIR-1 step 13: a config that was already stamped
/// (`WriteBufferUserConfig::apply_durability_mode_resolution`, which the
/// database applies when it opens, after the boot steps below) returns that
/// CACHED resolution. At boot the record and the volume check run before the
/// stamp, on the ladder below, from the same configuration and environment the
/// writer's conversions read. `stamped_placement_equals_the_unstamped_ladder`
/// pins that the two give the same placement and the same record.
fn resolve_wal_durability(
    config: &Config,
    env: impl Fn(&str) -> Option<String>,
) -> ResolvedDurabilityMode {
    if let Some(stamped) = &config.storage.wal_config.resolved_durability {
        return stamped.clone();
    }
    let env = |key: &str| env(key).filter(|value| !value.trim().is_empty());
    let declared = env("PROXIMADB_WAL_DURABILITY_MODE")
        .and_then(|value| DurabilityMode::parse(&value))
        .or(config.storage.wal_config.durability_mode);
    let wal_local_dir = explicit_wal_local_dir(config, &env);
    resolve_durability_mode(
        declared,
        wal_local_dir.as_deref(),
        &config.storage.wal_config.write_buffer_directory,
        Some(&config.server.data_dir),
    )
}

/// The explicit local WAL root exactly as the WAL writer's ladder folds it
/// (`write_ahead_log::local_wal_dir`): `PROXIMADB_WAL_LOCAL_DIR` > TOML
/// `wal_local_dir`, trimmed, trailing slashes dropped, blank ⇒ unset.
fn explicit_wal_local_dir(
    config: &Config,
    env: &impl Fn(&str) -> Option<String>,
) -> Option<String> {
    let clean = |dir: &str| {
        let dir = dir.trim().trim_end_matches('/').to_string();
        (!dir.is_empty()).then_some(dir)
    };
    env("PROXIMADB_WAL_LOCAL_DIR")
        .and_then(|dir| clean(&dir))
        .or_else(|| {
            config
                .storage
                .wal_config
                .wal_local_dir
                .as_deref()
                .and_then(clean)
        })
}

/// Where this server's WAL is written at boot, for the durable-locations
/// record AND the boot volume check (`writer_epoch`): the mode, whether the
/// operator declared it, and the root the WAL writer uses (TD-METERDIR-1
/// step 13). One function for both readers, so they cannot disagree, and the
/// same ladder the WAL writer's conversions use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WalPlacement {
    pub(crate) mode: DurabilityMode,
    /// The mode was declared (`[storage.wal_config].durability_mode` or its
    /// env mirror). Only a declared mode is enforced at boot; an inferred one
    /// is reported (ADR-098 D3: no boot break for existing configs).
    pub(crate) declared: bool,
    /// `PROXIMADB_WAL_LOCAL_DIR` > TOML `wal_local_dir`, when either is set.
    pub(crate) explicit_root: Option<String>,
    /// The root the WAL writer uses: the explicit root, else the
    /// `{data_dir}/wal` default, else `None` (per-collection WAL under the
    /// catalog-derived base location).
    pub(crate) effective_root: Option<String>,
}

pub(crate) fn wal_placement(config: &Config, env: impl Fn(&str) -> Option<String>) -> WalPlacement {
    let env = |key: &str| env(key).filter(|value| !value.trim().is_empty());
    let durability = resolve_wal_durability(config, env);
    let explicit_root = explicit_wal_local_dir(config, &env);
    WalPlacement {
        declared: durability.source == DurabilityModeSource::Declared,
        mode: durability.mode,
        effective_root: durability.effective_wal_root(explicit_root.as_deref()),
        explicit_root,
    }
}

/// Durable locations the lease does not cover, resolved from `config` and the
/// environment `env` (injected for tests). Relative local paths are made
/// absolute against the CURRENT process's cwd.
pub(crate) fn effective_durable_locations(
    config: &Config,
    env: impl Fn(&str) -> Option<String>,
) -> Vec<DurableLocation> {
    let env = |key: &str| env(key).filter(|value| !value.trim().is_empty());
    let mut found = Vec::new();
    let mut push = |source: &str, location: String, durability_mode: Option<DurabilityMode>| {
        found.push(DurableLocation {
            source: source.to_string(),
            location: absolutize(&location),
            durability_mode,
        });
    };

    if let Some(root) = config.queue.as_ref().and_then(|queue| queue.root.clone()) {
        push("[queue] root", root, None);
    }
    if let Some(root) = env("PROXIMADB_QUEUE_ROOT") {
        push("PROXIMADB_QUEUE_ROOT", root, None);
    }
    // TD-SPINE-5: the WAL durability mode rides every WAL-serving entry, and
    // the resolution itself is an entry (source names the mode + how it was
    // resolved; location is the effective WAL root: an explicit root, the
    // `{data_dir}/wal` default, or the primary WAL location under
    // object_store_serverless).
    let durability = resolve_wal_durability(config, env);
    if let Some(dir) = env("PROXIMADB_WAL_LOCAL_DIR") {
        push("PROXIMADB_WAL_LOCAL_DIR", dir, Some(durability.mode));
    }
    if let Some(dir) = config
        .storage
        .wal_config
        .wal_local_dir
        .as_deref()
        .map(|dir| dir.trim().trim_end_matches('/').to_string())
        .filter(|dir| !dir.is_empty())
    {
        push(
            "[storage.wal_config] wal_local_dir",
            dir,
            Some(durability.mode),
        );
    }
    {
        // Review round 1 (MED-2): the entry's effective root must fold the
        // ENV root in too — the engine's env>TOML>default ladder, so the
        // record, the boot log and write placement agree on ONE root.
        let explicit = explicit_wal_local_dir(config, &env);
        let effective_root = durability
            .effective_wal_root(explicit.as_deref())
            .unwrap_or_else(|| {
                config
                    .storage
                    .wal_config
                    .write_buffer_directory
                    .trim_end_matches('/')
                    .to_string()
            });
        // Review round 1 (HIGH-1): materialize the local default WAL root
        // now (it lives inside the leased data_dir, so this stays within
        // the lease) and record its CANONICALIZED spelling — with the dir
        // existing, cold backup's canonicalize-with-fallback resolves the
        // same symlinked path the lease plan canonicalizes, so an
        // unresolved /var vs /private/var mismatch can no longer falsely
        // fail the unleased-state check on symlinked hosts.
        // Review round 2 (MED-A): unconditional — create_dir_all is
        // idempotent, and canonicalizing on EVERY boot keeps the record's
        // spelling stable instead of flipping to the unresolved form on
        // the second boot (the first-boot-only guard lapsed the fix's own
        // guarantee).
        let location = match local_path(&effective_root) {
            Some(path) if explicit.is_none() && durability.default_wal_root.is_some() => {
                std::fs::create_dir_all(&path).ok();
                std::fs::canonicalize(&path)
                    .map(|canonical| canonical.display().to_string())
                    .unwrap_or(effective_root.clone())
            }
            _ => effective_root.clone(),
        };
        push(
            &format!(
                "[storage.wal_config] durability_mode ({} — {})",
                durability.mode,
                durability.source.label(),
            ),
            location,
            Some(durability.mode),
        );
    }
    if let Some(url) = config.storage.wal_config.global_manifest_url.clone() {
        push("[storage.wal_config] global_manifest_url", url, None);
    }
    if let Some(path) = env("PROXIMADB_CORPUS_VERSION_PATH") {
        push("PROXIMADB_CORPUS_VERSION_PATH", path, None);
    }
    // ADR-098 M5 (review round 1, HIGH-1; round 2, MED-3): an env-overridden
    // warehouse root holds every MATERIALIZEd table's Parquet parts + Iceberg
    // metadata, and a LOCAL override (e.g. file:///mnt/warehouse) can sit
    // outside every leased root — cold backup must see it to refuse instead
    // of silently shipping a backup without the warehouse. ONE resolver
    // (`resolve_warehouse_root`) serves every consumer — the server/pgwire
    // builds, the router build, this boot record, backup's own env pass and
    // the writer-epoch check — with no per-request read, so the served root
    // and the recorded root cannot diverge; the recorded LOCATION is the
    // resolver's PARSED local path (host-checked, percent-decoded), never a
    // naive strip_prefix. Remote schemes are skipped, consistent with this
    // module's contract (object storage is durable on its own; the record's
    // refusal path is for local locations) — and the in-lease default is not
    // recorded at all, only the override.
    {
        let warehouse = proximadb::network::shared_services::resolve_warehouse_root(
            &config.server.data_dir,
            |key| env(key),
        );
        if let Some(path) = warehouse.local_path.filter(|_| warehouse.from_override) {
            push(
                "PROXIMADB_WAREHOUSE_ROOT_URL",
                path.display().to_string(),
                None,
            );
        }
    }
    // io_trace sink spool — mirrors `ResolvedIoTraceSinkConfig::try_resolve`'s
    // env > TOML > default ladder for the enable switch and the directory.
    let sink = config
        .observability
        .as_ref()
        .and_then(|observability| observability.io_trace_sink.clone())
        .unwrap_or_default();
    let sink_enabled = env("PROXIMADB_IO_TRACE_SINK")
        .map(|value| value == "1" || value.eq_ignore_ascii_case("true"))
        .unwrap_or(sink.enabled);
    if sink_enabled {
        let dir = env("PROXIMADB_IO_TRACE_SINK_LOCAL_DIR")
            .or(sink.local_dir)
            .unwrap_or_else(|| "./log/io_trace".to_string());
        push("io_trace sink local_dir", dir, None);
    }
    if let Some(path) = config
        .query
        .as_ref()
        .and_then(|query| query.rl_planner.log_path.clone())
    {
        push("[query.rl_planner] log_path", path, None);
    }
    found
}

/// Local path of a location, if it is local (`file://` or scheme-less).
pub(crate) fn local_path(location: &str) -> Option<PathBuf> {
    if let Some(path) = location.strip_prefix("file://") {
        Some(PathBuf::from(path))
    } else if !location.contains("://") {
        Some(PathBuf::from(location))
    } else {
        None
    }
}

fn absolutize(location: &str) -> String {
    match local_path(location) {
        Some(path) => std::path::absolute(&path)
            .unwrap_or(path)
            .display()
            .to_string(),
        None => location.to_string(),
    }
}

/// Record this serving process's effective durable locations (atomic write).
/// Called at boot, after the ownership lease is held.
pub(crate) fn record(config: &Config) -> anyhow::Result<()> {
    let locations = effective_durable_locations(config, |key| std::env::var(key).ok());
    write_record(&config.server.data_dir, &locations)
}

pub(crate) fn write_record(data_dir: &Path, locations: &[DurableLocation]) -> anyhow::Result<()> {
    let target = data_dir.join(DURABLE_LOCATIONS_FILE);
    let tmp = data_dir.join(format!("{DURABLE_LOCATIONS_FILE}.tmp"));
    let body = serde_json::to_vec_pretty(locations)?;
    std::fs::write(&tmp, body).map_err(|e| anyhow::anyhow!("write {}: {e}", tmp.display()))?;
    std::fs::File::open(&tmp)
        .and_then(|file| file.sync_all())
        .map_err(|e| anyhow::anyhow!("fsync {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, &target)
        .map_err(|e| anyhow::anyhow!("publish {}: {e}", target.display()))?;
    Ok(())
}

/// The record a server left in `data_dir`, if any.
pub(crate) fn read_record(data_dir: &Path) -> anyhow::Result<Option<Vec<DurableLocation>>> {
    let path = data_dir.join(DURABLE_LOCATIONS_FILE);
    match std::fs::read(&path) {
        Ok(bytes) => {
            Ok(Some(serde_json::from_slice(&bytes).map_err(|e| {
                anyhow::anyhow!("parse {}: {e}", path.display())
            })?))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(anyhow::anyhow!("read {}: {e}", path.display())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env_of(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        move |key| {
            pairs
                .iter()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| (*v).to_string())
        }
    }

    #[test]
    fn env_overrides_are_recorded_absolute() {
        let config = Config::default();
        let found = effective_durable_locations(
            &config,
            env_of(&[
                ("PROXIMADB_WAL_LOCAL_DIR", "relative/wal"),
                ("PROXIMADB_QUEUE_ROOT", "s3://bucket/queue"),
                ("PROXIMADB_CORPUS_VERSION_PATH", "/abs/corpus"),
            ]),
        );
        let wal = found
            .iter()
            .find(|loc| loc.source == "PROXIMADB_WAL_LOCAL_DIR")
            .expect("wal");
        assert!(Path::new(&wal.location).is_absolute(), "{}", wal.location);
        assert!(found.iter().any(|loc| loc.location == "s3://bucket/queue"));
        assert!(found.iter().any(|loc| loc.location == "/abs/corpus"));
    }

    #[test]
    fn io_trace_spool_recorded_only_when_enabled() {
        let config = Config::default();
        let off = effective_durable_locations(&config, env_of(&[]));
        assert!(off.iter().all(|loc| !loc.source.contains("io_trace")));
        let on = effective_durable_locations(&config, env_of(&[("PROXIMADB_IO_TRACE_SINK", "1")]));
        assert!(
            on.iter().any(
                |loc| loc.source.contains("io_trace") && loc.location.ends_with("log/io_trace")
            )
        );
    }

    /// ADR-098 M5 (review round 1, HIGH-1): a LOCAL warehouse-root override
    /// outside the lease MUST be recorded (cold backup refuses on it); a
    /// REMOTE override is skipped (object storage is durable on its own);
    /// the in-lease default is never recorded.
    #[test]
    fn local_warehouse_root_override_is_recorded() {
        let config = Config::default();
        let found = effective_durable_locations(
            &config,
            env_of(&[("PROXIMADB_WAREHOUSE_ROOT_URL", "file:///mnt/warehouse")]),
        );
        let warehouse = found
            .iter()
            .find(|loc| loc.source == "PROXIMADB_WAREHOUSE_ROOT_URL")
            .expect("local warehouse override recorded");
        assert_eq!(warehouse.location, "/mnt/warehouse");
        assert_eq!(warehouse.durability_mode, None);
    }

    #[test]
    fn remote_and_rejected_warehouse_overrides_are_not_recorded() {
        let config = Config::default();
        let remote = effective_durable_locations(
            &config,
            env_of(&[("PROXIMADB_WAREHOUSE_ROOT_URL", "s3://bucket/warehouse")]),
        );
        assert!(
            !remote
                .iter()
                .any(|loc| loc.source == "PROXIMADB_WAREHOUSE_ROOT_URL")
        );
        // A schemeless value is rejected by the shared resolver (falls back
        // to the in-lease default) — nothing to record either.
        let rejected = effective_durable_locations(
            &config,
            env_of(&[("PROXIMADB_WAREHOUSE_ROOT_URL", "mnt/warehouse")]),
        );
        assert!(
            !rejected
                .iter()
                .any(|loc| loc.source == "PROXIMADB_WAREHOUSE_ROOT_URL")
        );
        // Unset: the default lives under data_dir (inside the lease) and is
        // deliberately not recorded.
        let unset = effective_durable_locations(&config, env_of(&[]));
        assert!(
            !unset
                .iter()
                .any(|loc| loc.source == "PROXIMADB_WAREHOUSE_ROOT_URL")
        );
    }

    #[test]
    fn record_round_trips() {
        let temp = tempfile::tempdir().expect("tempdir");
        let locations = vec![DurableLocation {
            source: "x".into(),
            location: "/y".into(),
            durability_mode: Some(DurabilityMode::LocalVolume),
        }];
        write_record(temp.path(), &locations).expect("write");
        assert_eq!(read_record(temp.path()).expect("read"), Some(locations));
        assert_eq!(
            read_record(&temp.path().join("missing")).expect("read missing"),
            None
        );
    }

    /// TD-SPINE-5 negative control on the additive field: a record written
    /// BEFORE the mode existed (no `durability_mode` key in the JSON) reads
    /// back with `None` — mixed-version records stay readable.
    #[test]
    fn pre_spine5_record_reads_back_without_a_mode() {
        let temp = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            temp.path().join(DURABLE_LOCATIONS_FILE),
            br#"[{"source":"x","location":"/y"}]"#,
        )
        .expect("write legacy record");
        let read = read_record(temp.path())
            .expect("read")
            .expect("some record");
        assert_eq!(
            read,
            vec![DurableLocation {
                source: "x".into(),
                location: "/y".into(),
                durability_mode: None,
            }]
        );
    }

    /// TD-SPINE-5 (ADR-098 D3): the record names the resolved durability mode
    /// and the effective WAL root for a default local deployment —
    /// `local_volume` inferred from the (local) `write_buffer_directory`
    /// scheme, root defaulted to `{data_dir}/wal`.
    #[test]
    fn wal_durability_mode_recorded_local_volume_default_root() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut config = Config::default();
        config.server.data_dir = temp.path().to_path_buf();
        let found = effective_durable_locations(&config, env_of(&[]));
        let mode_entry = found
            .iter()
            .find(|loc| loc.source.contains("durability_mode"))
            .expect("durability mode entry");
        assert_eq!(
            mode_entry.durability_mode,
            Some(DurabilityMode::LocalVolume)
        );
        assert!(mode_entry.source.contains("local_volume"));
        // Review round 1 (HIGH-1): the entry records the CANONICALIZED
        // spelling of the materialized default root, so symlinked hosts
        // (/var vs /private/var) match the canonicalized lease.
        let canonical =
            std::fs::canonicalize(temp.path().join("wal")).expect("default root materialized");
        assert_eq!(
            mode_entry.location,
            canonical.display().to_string(),
            "defaulted root {{data_dir}}/wal, canonicalized"
        );
    }

    /// Review round 2 (MED-A + MED-B): the durability entry's root is
    /// STABLE across boots (canonicalized every time — not first-boot-only)
    /// and folds the ENV root in when TOML is unset (the engine's
    /// env>TOML>default ladder, pinned).
    #[test]
    fn durability_entry_root_is_stable_and_folds_env() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut config = Config::default();
        config.server.data_dir = temp.path().to_path_buf();

        // MED-A: two consecutive "boots" record the SAME canonical spelling
        // (boot 2 sees the dir already existing and must not flip to the
        // unresolved form).
        let first = effective_durable_locations(&config, env_of(&[]))
            .iter()
            .find(|loc| loc.source.contains("durability_mode"))
            .expect("durability mode entry")
            .location
            .clone();
        let second = effective_durable_locations(&config, env_of(&[]))
            .iter()
            .find(|loc| loc.source.contains("durability_mode"))
            .expect("durability mode entry")
            .location
            .clone();
        assert_eq!(first, second, "record spelling must be boot-stable");

        // MED-B: env root set, TOML unset — the durability entry's root is
        // the ENV root (absolutized), not the write-buffer fallback.
        let env_root = temp.path().join("env_wal");
        let entries = effective_durable_locations(&config, |key: &str| {
            (key == "PROXIMADB_WAL_LOCAL_DIR").then(|| env_root.display().to_string())
        });
        let mode_entry = entries
            .iter()
            .find(|loc| loc.source.contains("durability_mode"))
            .expect("durability mode entry");
        let expected = std::path::absolute(&env_root)
            .expect("absolutize env root")
            .display()
            .to_string();
        assert_eq!(
            mode_entry.location, expected,
            "the durability entry folds the ENV root into its effective root"
        );
    }

    /// TD-SPINE-5 (ADR-098 D3): an object-store primary WAL location infers
    /// `object_store_serverless` (the ADR-063 posture) and keeps the
    /// catalog-derived base location — no local default root is recorded.
    #[test]
    fn wal_durability_mode_recorded_object_store_serverless() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut config = Config::default();
        config.server.data_dir = temp.path().to_path_buf();
        config.storage.wal_config.write_buffer_directory = "s3://bucket/wal".to_string();
        let found = effective_durable_locations(&config, env_of(&[]));
        let mode_entry = found
            .iter()
            .find(|loc| loc.source.contains("durability_mode"))
            .expect("durability mode entry");
        assert_eq!(
            mode_entry.durability_mode,
            Some(DurabilityMode::ObjectStoreServerless)
        );
        assert_eq!(mode_entry.location, "s3://bucket/wal");
    }

    /// TD-SPINE-5: a declared mode (TOML) wins over inference and is recorded
    /// with its declared source.
    #[test]
    fn declared_durability_mode_wins_in_the_record() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut config = Config::default();
        config.server.data_dir = temp.path().to_path_buf();
        config.storage.wal_config.durability_mode = Some(DurabilityMode::ObjectStoreServerless);
        let found = effective_durable_locations(&config, env_of(&[]));
        let mode_entry = found
            .iter()
            .find(|loc| loc.source.contains("durability_mode"))
            .expect("durability mode entry");
        assert_eq!(
            mode_entry.durability_mode,
            Some(DurabilityMode::ObjectStoreServerless)
        );
        assert!(mode_entry.source.contains("declared"));
    }

    fn durability_entry(config: &Config, env: impl Fn(&str) -> Option<String>) -> DurableLocation {
        effective_durable_locations(config, env)
            .into_iter()
            .find(|loc| loc.source.contains("durability_mode"))
            .expect("durability mode entry")
    }

    /// The writer's own env root would make this process's answer differ from
    /// an injected one; these tests only mean something on a clean process.
    fn process_has_wal_env() -> bool {
        std::env::var_os("PROXIMADB_WAL_LOCAL_DIR").is_some()
            || std::env::var_os("PROXIMADB_WAL_DURABILITY_MODE").is_some()
    }

    /// TD-METERDIR-1 step 13: the boot check reads the SAME stamped
    /// resolution the WAL writer reads. After the stamp, a later config edit
    /// (here: the data dir moving) must not hand the check a root other than
    /// the one `to_engine_config` gives the writer, and the record agrees.
    #[test]
    fn placement_is_the_stamped_resolution_the_writer_reads() {
        if process_has_wal_env() {
            return;
        }
        let temp = tempfile::tempdir().expect("tempdir");
        let stamped_at = temp.path().join("a");
        let mut config = Config::default();
        config.server.data_dir = stamped_at.clone();
        config
            .storage
            .wal_config
            .apply_durability_mode_resolution(&stamped_at);
        // A later edit the stamp must not follow.
        config.server.data_dir = temp.path().join("b");

        let placement = wal_placement(&config, env_of(&[]));
        assert_eq!(placement.mode, DurabilityMode::LocalVolume);
        assert!(
            !placement.declared,
            "inferred from the primary scheme, not declared"
        );
        assert_eq!(placement.explicit_root, None);
        let writer_root = config.storage.wal_config.to_engine_config().wal_local_dir;
        let stamped_root = format!("file://{}/wal", stamped_at.display());
        assert_eq!(writer_root.as_deref(), Some(stamped_root.as_str()));
        assert_eq!(placement.effective_root, writer_root);
        let entry = durability_entry(&config, env_of(&[]));
        assert_eq!(
            entry.location,
            std::fs::canonicalize(stamped_at.join("wal"))
                .expect("default root materialized")
                .display()
                .to_string()
        );
    }

    /// The stamp changes nothing on the server path: for identical inputs the
    /// stamped placement and record equal what the ladder computes for an
    /// unstamped config (default root, explicit TOML root, declared modes).
    #[test]
    fn stamped_placement_equals_the_unstamped_ladder() {
        if process_has_wal_env() {
            return;
        }
        let shapes = [
            (None, None),
            (Some(DurabilityMode::LocalVolume), None),
            (Some(DurabilityMode::ObjectStoreServerless), None),
            (None, Some("file:///waldisk")),
            (Some(DurabilityMode::LocalVolume), Some("file:///waldisk/")),
        ];
        for (declared, toml_root) in shapes {
            let temp = tempfile::tempdir().expect("tempdir");
            let mut unstamped = Config::default();
            unstamped.server.data_dir = temp.path().to_path_buf();
            unstamped.storage.wal_config.durability_mode = declared;
            unstamped.storage.wal_config.wal_local_dir = toml_root.map(str::to_string);
            let mut stamped = unstamped.clone();
            let data_dir = stamped.server.data_dir.clone();
            stamped
                .storage
                .wal_config
                .apply_durability_mode_resolution(&data_dir);

            assert_eq!(
                wal_placement(&stamped, env_of(&[])),
                wal_placement(&unstamped, env_of(&[])),
                "placement differs for {declared:?} + {toml_root:?}"
            );
            assert_eq!(
                durability_entry(&stamped, env_of(&[])),
                durability_entry(&unstamped, env_of(&[])),
                "record differs for {declared:?} + {toml_root:?}"
            );
        }
    }

    /// Only a declared mode is enforced at boot: the TOML key and its env
    /// mirror both count as declared; every inference does not.
    #[test]
    fn placement_marks_only_a_declared_mode_as_declared() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut config = Config::default();
        config.server.data_dir = temp.path().to_path_buf();

        let inferred = wal_placement(&config, env_of(&[]));
        assert_eq!(inferred.mode, DurabilityMode::LocalVolume);
        assert!(!inferred.declared);
        let by_root = wal_placement(&config, env_of(&[("PROXIMADB_WAL_LOCAL_DIR", "/waldisk")]));
        assert_eq!(by_root.mode, DurabilityMode::LocalVolume);
        assert!(!by_root.declared, "a set root infers; it does not declare");
        assert_eq!(by_root.explicit_root.as_deref(), Some("/waldisk"));
        assert_eq!(by_root.effective_root.as_deref(), Some("/waldisk"));

        let by_env = wal_placement(
            &config,
            env_of(&[("PROXIMADB_WAL_DURABILITY_MODE", "local_volume")]),
        );
        assert!(by_env.declared);
        let default_root = format!("file://{}/wal", temp.path().display());
        assert_eq!(
            by_env.effective_root.as_deref(),
            Some(default_root.as_str())
        );

        config.storage.wal_config.durability_mode = Some(DurabilityMode::LocalVolume);
        let by_toml = wal_placement(&config, env_of(&[]));
        assert!(by_toml.declared);
        assert_eq!(by_toml.mode, DurabilityMode::LocalVolume);
    }
}
