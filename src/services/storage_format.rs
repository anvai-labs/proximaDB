//! ADR-097 P2.2/P2.3: the on-disk format of the relational write path, its
//! defaults, and the guard that keeps a binary from serving a data directory
//! written in a format it cannot fully read.
//!
//! **Format 2** may seal canonical-WAL segments (P2.1), spill
//! relational rows to Layer A Parquet segments (TD-SEAM-3) and truncate the WAL
//! below what those segments hold (P2.2c). A binary that predates it reads only
//! the active WAL file and no spill segment, so on a format-2 directory it
//! would serve a silent subset of the data. Every binary from this one on
//! records the format it writes in [`FORMAT_MARKER`] before it writes it, and
//! refuses to open a directory whose marker is newer than it understands.
//! Binaries older than the marker cannot check it: rolling back across the
//! format-1 → 2 transition is not supported.
//!
//! **Format 3** (now 9, [`OBJECT_SPILL_FORMAT`]) marks a directory whose spill
//! segments may sit at an object-store prefix; it is recorded only by a
//! directory's first object placement.
//!
//! **Formats 5 to 7** key a table's rows by the table's id. Formats 1 to 4 keyed
//! them by its name, so that two tables of one name in different schemas shared
//! their rows, and older collections have segments that are no longer read. A
//! directory in one of those formats is refused, whatever it holds.
//!
//! **Format 8** keys every catalog entry below its tenant, the default tenant's
//! `public` included (`default.default`). Formats 5 to 7 keyed the default
//! tenant's entries without it: a table of one would be answered as missing, so
//! such a directory is refused as well. 6 and 7 became 9 and 10.
//!
//! Defaults: rotation, truncation and the spill are ON. Each gate's env var
//! still sets the value; `0` or `off` turns it off.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

/// Default canonical-WAL segment size (`PROXIMADB_CANONICAL_WAL_SEGMENT_BYTES`).
pub const DEFAULT_WAL_SEGMENT_BYTES: u64 = 64 * 1024 * 1024;

/// Default seconds between truncator runs
/// (`PROXIMADB_CANONICAL_WAL_TRUNCATE_INTERVAL_SECS`).
pub const DEFAULT_TRUNCATE_INTERVAL_SECS: u64 = 300;

/// Default resident rows per partition before a spill flush
/// (`PROXIMADB_RELATIONAL_SPILL_MAX_RESIDENT`).
pub const DEFAULT_SPILL_MAX_RESIDENT: u64 = 65_536;

/// Default WAL lag, in entries, past which a partition's unflushed rows are
/// flushed so they stop pinning WAL truncation
/// (`PROXIMADB_RELATIONAL_SPILL_FLUSH_LAG_ENTRIES`). Equal to the change-feed
/// retention default, so a lagging partition costs no more WAL than the feed
/// already keeps.
pub const DEFAULT_SPILL_FLUSH_LAG_ENTRIES: u64 = 1_000_000;

/// A positive-integer gate that defaults ON: unset or empty ⇒ `default`;
/// `0` (in any spelling), `off`, `false`, `no`, `none` or `disabled` ⇒ `None`
/// (off); a positive integer ⇒ that value.
/// Anything else keeps the default and warns — a typo must neither disable
/// durability features silently nor pick an absurd value.
pub fn default_on_gate(env: &str, default: u64) -> Option<u64> {
    let raw = std::env::var(env).ok();
    let value = default_on_gate_value(raw.as_deref(), default);
    if let (Some(r), Some(v)) = (&raw, value) {
        let t = r.trim();
        if v == default && !t.is_empty() && t.parse::<u64>().is_err() && !is_off_like(t) {
            tracing::warn!(
                env,
                value = %r,
                default,
                "unrecognised value; using the default (set 0 or off to disable)"
            );
        }
    }
    value
}

/// [`default_on_gate`]'s pure core over the raw value (testable without env
/// injection; the typo branch keeps the default instead of logging — only
/// the env-reading wrapper warns). One definition, in storage-common, so the
/// storage crates parse shared gates identically (TD-SPINE-3).
pub use proximadb_storage_common::gate_value::default_on_gate_value;
use proximadb_storage_common::gate_value::is_off_like;

/// The format this binary writes by default.
pub const CURRENT_FORMAT: u32 = 8;

/// **Format 9**: spill segments may live at an object-store prefix
/// (`PROXIMADB_RELATIONAL_SPILL_URL`), not only beside the WAL. Recorded
/// ([`raise_data_format`]) before a directory's first object placement, so a
/// binary that only knows local segments refuses the directory instead of
/// serving it without them.
pub const OBJECT_SPILL_FORMAT: u32 = 9;

/// **Format 10**: sealed canonical-WAL segments may carry an in-file summary
/// section (TD-WALBOOT-1 cost-1). Recorded by the appender before the FIRST
/// section a WAL directory sees; a format-9 binary reading this marker
/// refuses the directory (its strict sealed-segment decoder would fail on
/// the section bytes), while this binary reads both shapes. The newest
/// format this binary can read.
pub const WAL_SECTION_FORMAT: u32 = 10;

/// The directory in a server's data directory that holds the canonical WAL, the spilled
/// rows and [`FORMAT_MARKER`]. Whoever writes or looks for one of them asks here.
pub fn record_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("pgwire")
}

/// The canonical WAL of a server's data directory.
pub fn canonical_wal_path(data_dir: &Path) -> PathBuf {
    record_dir(data_dir).join("canonical-records.wal")
}

/// Marker file, beside the canonical WAL.
pub const FORMAT_MARKER: &str = "DATA_FORMAT";

#[derive(Debug, Serialize, Deserialize)]
struct Marker {
    format: u32,
    written_by: String,
}

/// Check `dir`'s format marker, and record [`CURRENT_FORMAT`] in a directory that has none.
/// Call before opening anything in `dir`.
///
/// The refusals are [`check_data_format`]'s. The marker is written durably (temp file,
/// fsync, rename, fsync of the directory) before the caller can write anything.
pub fn ensure_data_format(dir: &Path) -> Result<u32> {
    match check_data_format(dir)? {
        Some(format) => Ok(format),
        None => record_format(dir, None, CURRENT_FORMAT),
    }
}

/// The directories that carry a marker: the canonical WAL's, and a local catalog's. The
/// embedded library has no canonical WAL, and a catalog may lie outside the data directory.
pub fn marked_dirs(metadata_url: &str, data_dir: Option<&Path>) -> Vec<PathBuf> {
    use crate::services::catalog_backend_choice::{
        DefaultCatalogBackend, resolve_default_catalog_backend,
    };
    let mut dirs: Vec<PathBuf> = data_dir.map(record_dir).into_iter().collect();
    if let DefaultCatalogBackend::SystemCatalogLocal { base } =
        resolve_default_catalog_backend(metadata_url, false, data_dir)
    {
        dirs.push(base);
    }
    dirs
}

/// [`check_data_format`] of every one of [`marked_dirs`]. Writes nothing.
pub fn check_marked_dirs(metadata_url: &str, data_dir: Option<&Path>) -> Result<()> {
    for dir in marked_dirs(metadata_url, data_dir) {
        check_data_format(&dir)?;
    }
    Ok(())
}

/// [`ensure_data_format`] of every one of [`marked_dirs`], once all of them have passed the
/// check. Call before the catalog is opened: a start that stops halfway must not leave a
/// catalog without a marker.
pub fn ensure_marked_dirs(metadata_url: &str, data_dir: Option<&Path>) -> Result<()> {
    check_marked_dirs(metadata_url, data_dir)?;
    for dir in marked_dirs(metadata_url, data_dir) {
        ensure_data_format(&dir)?;
    }
    Ok(())
}

/// The format of `dir`, `None` for a new directory. Writes nothing.
///
/// Refuses a marker below [`CURRENT_FORMAT`] (an older version's directory), one newer
/// than [`WAL_SECTION_FORMAT`] (a newer binary's), one that cannot be read (guessing
/// would risk serving a subset of the data), and rows without a marker.
pub fn check_data_format(dir: &Path) -> Result<Option<u32>> {
    let marker = read_marker(dir)?;
    let writer = match &marker {
        Some(marker) if marker.format >= CURRENT_FORMAT => return Ok(Some(marker.format)),
        Some(marker) if marker.written_by == crate::version::PROXIMADB_VERSION => {
            format!("an earlier build of ProximaDB {}", marker.written_by)
        }
        Some(marker) => format!("ProximaDB {}", marker.written_by),
        None => {
            let log = holds_a_log(dir)?;
            // Another process of the embedded library may have opened this new directory
            // since the first look: its marker is there before its log.
            if read_marker(dir)?.is_some() {
                return check_data_format(dir);
            }
            if !log {
                return Ok(None);
            }
            "an earlier pre-release version of ProximaDB".to_string()
        }
    };
    anyhow::bail!(
        "{}: this data directory was written by {writer}, {}",
        // The configured directory; the log has a folder of its own in it.
        dir.parent()
            .filter(|_| dir.ends_with("pgwire"))
            .unwrap_or(dir)
            .display(),
        proximadb_catalog::collection_keys::OLDER_DATA_NOT_READ
    )
}

fn read_marker(dir: &Path) -> Result<Option<Marker>> {
    let path = dir.join(FORMAT_MARKER);
    let marker: Marker = match std::fs::read(&path) {
        Ok(bytes) => serde_json::from_slice(&bytes).with_context(|| {
            format!(
                "data format marker {} is unreadable; refusing to guess the format",
                path.display()
            )
        })?,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(error).with_context(|| format!("reading {}", path.display()));
        }
    };
    if marker.format > WAL_SECTION_FORMAT {
        anyhow::bail!(
            "{} was written in data format {}, newer than this binary's {WAL_SECTION_FORMAT} \
             (ProximaDB {}); serving it could silently drop data. Run a newer binary.",
            dir.display(),
            marker.format,
            crate::version::PROXIMADB_VERSION
        );
    }
    Ok(Some(marker))
}

/// Whether `dir` holds a WAL (canonical or the catalog's), the snapshot that emptied the catalog's, or spilled segments. With no marker beside them
/// a version from before the marker wrote them, or the marker was lost.
fn holds_a_log(dir: &Path) -> Result<bool> {
    if spill_root_has_state(&dir.join("record-spill")) {
        return Ok(true);
    }
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error).with_context(|| format!("reading {}", dir.display())),
    };
    for entry in entries {
        let entry = entry.with_context(|| format!("reading {}", dir.display()))?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if (name.contains(".wal") || name.contains(".snapshot")) && entry.metadata()?.len() > 0 {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Raise the format marker of a directory that [`ensure_data_format`] has checked to at
/// least `format` (never lowers it). Call before writing anything only a binary that reads `format` can find.
pub fn raise_data_format(dir: &Path, format: u32) -> Result<u32> {
    let found = read_marker(dir)?.map(|marker| marker.format);
    match found {
        Some(found) if found >= format => Ok(found),
        _ => record_format(dir, found, format),
    }
}

fn record_format(dir: &Path, found: Option<u32>, format: u32) -> Result<u32> {
    let bytes = serde_json::to_vec_pretty(&Marker {
        format,
        written_by: crate::version::PROXIMADB_VERSION.to_string(),
    })?;
    write_marker(dir, FORMAT_MARKER, &bytes)?;
    tracing::info!(
        dir = %dir.display(),
        from = ?found,
        to = format,
        "data format marker recorded"
    );
    Ok(format)
}

/// Install `bytes` as `dir/name` durably: temp file, fsync, rename, fsync of
/// the directory.
pub(crate) fn write_marker(dir: &Path, name: &str, bytes: &[u8]) -> Result<()> {
    let (tmp, path) = write_temp(dir, name, bytes)?;
    std::fs::rename(&tmp, &path).with_context(|| format!("installing {}", path.display()))?;
    sync_dir(dir)
}

/// [`write_marker`], create-only: `false` (and nothing written) when
/// `dir/name` already exists. Atomic like it: the marker appears complete or
/// not at all.
pub(crate) fn install_marker_if_absent(dir: &Path, name: &str, bytes: &[u8]) -> Result<bool> {
    let (tmp, path) = write_temp(dir, name, bytes)?;
    let linked = std::fs::hard_link(&tmp, &path);
    let _ = std::fs::remove_file(&tmp);
    match linked {
        Ok(()) => sync_dir(dir).map(|()| true),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(false),
        Err(error) => Err(error).with_context(|| format!("installing {}", path.display())),
    }
}

/// `bytes` in a synced temp file beside `dir/name`; returns both paths.
fn write_temp(dir: &Path, name: &str, bytes: &[u8]) -> Result<(PathBuf, PathBuf)> {
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    // Per-process temp name: two processes booting on one directory must not
    // rename each other's file out from under them.
    let tmp: PathBuf = dir.join(format!("{name}.{}.tmp", std::process::id()));
    {
        use std::io::Write;
        let mut file =
            std::fs::File::create(&tmp).with_context(|| format!("creating {}", tmp.display()))?;
        file.write_all(bytes)?;
        file.sync_all()?;
    }
    Ok((tmp, dir.join(name)))
}

fn sync_dir(dir: &Path) -> Result<()> {
    std::fs::File::open(dir)
        .and_then(|d| d.sync_all())
        .with_context(|| format!("syncing {}", dir.display()))
}

/// Whether `spill_root` holds any file from an earlier run (a segment, or a
/// purge obligation still owed). Empty directories — what a DROP purge leaves
/// — are not state. An unreadable directory counts as state: when unsure,
/// keep the data reachable.
pub fn spill_root_has_state(spill_root: &Path) -> bool {
    match std::fs::read_dir(spill_root) {
        Ok(entries) => entries.into_iter().any(|entry| match entry {
            Ok(entry) => match entry.file_type() {
                Ok(kind) if kind.is_dir() => spill_root_has_state(&entry.path()),
                Ok(_) => true,
                Err(_) => true,
            },
            Err(_) => true,
        }),
        Err(error) => error.kind() != std::io::ErrorKind::NotFound,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_on_gates_parse_off_values_and_keep_the_default_on_typos() {
        const ENV: &str = "STORAGE_FORMAT_TEST_DEFAULT_ON_GATE";
        // SAFETY: a variable no other test reads.
        unsafe { std::env::remove_var(ENV) };
        assert_eq!(default_on_gate(ENV, 7), Some(7), "unset");
        for (raw, want) in [
            ("", Some(7)),
            ("0", None),
            ("00", None),
            ("none", None),
            ("disabled", None),
            ("off", None),
            ("OFF", None),
            ("false", None),
            ("no", None),
            ("42", Some(42)),
            (" 42 ", Some(42)),
            ("-1", Some(7)),
            ("abc", Some(7)),
        ] {
            unsafe { std::env::set_var(ENV, raw) };
            assert_eq!(default_on_gate(ENV, 7), want, "{raw:?}");
        }
        unsafe { std::env::remove_var(ENV) };
    }

    #[test]
    fn the_marker_is_recorded_once_and_a_newer_one_is_refused() -> Result<()> {
        let dir = tempfile::tempdir()?;
        // A new directory is recorded as the current format.
        assert_eq!(ensure_data_format(dir.path())?, CURRENT_FORMAT);
        assert_eq!(
            ensure_data_format(dir.path())?,
            CURRENT_FORMAT,
            "idempotent"
        );
        let leftovers: Vec<_> = std::fs::read_dir(dir.path())?
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "no temp file left behind");

        // Raising records a newer format, which later checks keep (never lower).
        for format in [OBJECT_SPILL_FORMAT, CURRENT_FORMAT] {
            assert_eq!(raise_data_format(dir.path(), format)?, OBJECT_SPILL_FORMAT);
        }
        assert_eq!(ensure_data_format(dir.path())?, OBJECT_SPILL_FORMAT);

        // A newer one refuses, and is left as it was. (WAL_SECTION_FORMAT + 1,
        // not OBJECT_SPILL_FORMAT + 1: that is this binary's readable
        // ceiling now — the "future" format must exceed it.)
        let newer = format!(
            r#"{{"format":{},"written_by":"future"}}"#,
            WAL_SECTION_FORMAT + 1
        );
        std::fs::write(dir.path().join(FORMAT_MARKER), &newer)?;
        let err = ensure_data_format(dir.path()).expect_err("newer format");
        assert!(
            format!("{err:#}").contains("newer than this binary"),
            "{err:#}"
        );
        assert_eq!(
            std::fs::read_to_string(dir.path().join(FORMAT_MARKER))?,
            newer
        );

        // So does an unreadable one.
        std::fs::write(dir.path().join(FORMAT_MARKER), b"not json")?;
        assert!(ensure_data_format(dir.path()).is_err());
        Ok(())
    }

    /// A directory in an older format is refused whatever it holds, and so are rows
    /// without a marker. Nothing in it is written.
    #[test]
    fn an_older_directory_is_refused_untouched() -> Result<()> {
        let old = Some("ProximaDB 0.7.0");
        let build = format!(
            "an earlier build of ProximaDB {}",
            crate::version::PROXIMADB_VERSION
        );
        let same = Some(build.as_str());
        let lost = Some("an earlier pre-release version of ProximaDB");
        let version = crate::version::PROXIMADB_VERSION;
        for (format, writer, file, refused) in [
            (Some(1), "0.7.0", None, old),
            (Some(2), "0.7.0", None, old),
            (Some(4), "0.7.0", Some("canonical-records.wal"), old),
            (Some(2), version, None, same),
            (Some(5), "0.7.0", Some("canonical-records.wal"), old),
            (Some(6), "0.7.0", None, old),
            (Some(7), version, Some("canonical-records.wal"), same),
            (
                Some(CURRENT_FORMAT),
                "0.7.0",
                Some("canonical-records.wal"),
                None,
            ),
            (Some(WAL_SECTION_FORMAT), version, None, None),
            (None, "", Some("canonical-records.wal"), lost),
            (
                None,
                "",
                Some("canonical-records.wal.00000000000000000001.seg"),
                lost,
            ),
            (None, "", Some("record-spill/acme/orders/s.parquet"), lost),
            (None, "", Some("system-catalog.snapshot"), lost),
            (None, "", Some("access.lock"), None),
            (None, "", None, None),
        ] {
            let root = tempfile::tempdir()?;
            let dir = root.path().join("pgwire");
            std::fs::create_dir(&dir)?;
            let marker = dir.join(FORMAT_MARKER);
            if let Some(format) = format {
                let text = format!(r#"{{"format":{format},"written_by":"{writer}"}}"#);
                std::fs::write(&marker, text)?;
            }
            if let Some(file) = file {
                let path = dir.join(file);
                std::fs::create_dir_all(path.parent().expect("parent"))?;
                std::fs::write(path, b"x")?;
            }
            let before = std::fs::read(&marker).ok();
            let checked = check_data_format(&dir);
            assert_eq!(
                std::fs::read(&marker).ok(),
                before,
                "a check writes nothing"
            );
            match (refused, ensure_data_format(&dir)) {
                (None, Ok(recorded)) => {
                    assert_eq!(checked?, format);
                    assert_eq!(recorded, format.unwrap_or(CURRENT_FORMAT));
                }
                (Some(by), Err(error)) => {
                    let said = error.to_string();
                    let start = format!(
                        "{}: this data directory was written by {by}, ",
                        root.path().display()
                    );
                    assert!(said.starts_with(&start), "{said}");
                    let unread = proximadb_catalog::collection_keys::OLDER_DATA_NOT_READ;
                    assert!(said.ends_with(unread), "{said}");
                    for told in [
                        "export it with the version that wrote it",
                        "empty data directory",
                    ] {
                        assert!(said.to_lowercase().contains(told), "{said}");
                    }
                    assert_eq!(std::fs::read(&marker).ok(), before, "{said}");
                }
                (_, other) => panic!("{format:?} {writer} {file:?}: {other:?}"),
            }
        }
        Ok(())
    }

    /// A catalog without a marker stops the start before anything is recorded, wherever
    /// it lies; a new pair of directories gets both markers.
    #[test]
    fn a_local_catalog_carries_a_marker_too() -> Result<()> {
        for data in [true, false] {
            let root = tempfile::tempdir()?;
            let (home, catalog) = (root.path().join("data"), root.path().join("catalog"));
            let url = format!("file://{}", catalog.display());
            let data_dir = data.then_some(home.as_path());
            std::fs::create_dir(&catalog)?;
            let log = catalog.join("system-catalog.wal");
            std::fs::write(&log, "x")?;
            assert!(ensure_marked_dirs(&url, data_dir).is_err());
            assert!(!record_dir(&home).exists(), "nothing is recorded");
            assert!(!catalog.join(FORMAT_MARKER).exists());

            std::fs::remove_file(&log)?;
            ensure_marked_dirs(&url, data_dir)?;
            assert!(catalog.join(FORMAT_MARKER).exists());
            assert_eq!(record_dir(&home).join(FORMAT_MARKER).exists(), data);
            std::fs::write(&log, "x")?;
            ensure_marked_dirs(&url, data_dir)?;
        }
        Ok(())
    }

    #[test]
    fn spill_state_is_any_file_under_the_root_not_an_empty_directory() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path().join("record-spill");
        assert!(!spill_root_has_state(&root), "missing root");
        std::fs::create_dir_all(root.join("tenant").join("orders"))?;
        assert!(
            !spill_root_has_state(&root),
            "empty directories (what a DROP purge leaves) are not state"
        );
        std::fs::write(
            root.join("tenant").join("orders").join("spill-1.parquet"),
            b"x",
        )?;
        assert!(spill_root_has_state(&root));
        Ok(())
    }
}
