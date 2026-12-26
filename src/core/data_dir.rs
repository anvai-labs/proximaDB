// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Shared data-root selection for serving and offline maintenance.

/// Roots still pointing at the shipped development config's `/tmp/proximadb`
/// tree count as defaults too (TD-PKG-1/2/3): the packages, the container, the
/// Linux archive and the Homebrew formula all ship that config, and under
/// `PrivateTmp` / a removed container that tree is not durable. A deployment
/// that explicitly configured a root keeps it.
fn rebase_default_root(value: &str, base: &str, url_style: bool) -> Option<String> {
    for prefix in ["/tmp/proximadb/", "file:///tmp/proximadb/"] {
        if let Some(rest) = value.strip_prefix(prefix) {
            return Some(if url_style {
                format!("file://{base}/{rest}")
            } else {
                format!("{base}/{rest}")
            });
        }
    }
    None
}

/// TD-PATH-1 / TD-PKG-3: when a data directory is given (CLI `-d` or
/// `PROXIMADB_DATA_DIR`), rewrite every storage/metadata location still at a
/// built-in default — the cwd-relative built-ins or the shipped `/tmp/proximadb`
/// tree — so it lives under it. Explicit configuration is left untouched.
fn rebase_default_relative_paths(
    config: &mut crate::core::config::Config,
    data_dir: &std::path::Path,
) {
    let base = data_dir.display().to_string();
    let rebased = |suffix: &str| format!("file://{base}/{suffix}");
    for loc in &mut config.storage.storage_locations {
        let url = loc.url.clone();
        if url == "file://./data" || url == "./data" {
            loc.url = rebased("data");
            tracing::info!(url = %loc.url, "rebased default storage location under the data dir");
        } else if let Some(next) = rebase_default_root(&url, &base, true) {
            loc.url = next;
            tracing::info!(url = %loc.url, "rebased shipped-/tmp storage location under the data dir");
        }
    }
    let metadata_url = config.storage.metadata_url.clone();
    if metadata_url == "file://./metadata" || metadata_url == "./metadata" {
        config.storage.metadata_url = rebased("metadata");
        tracing::info!(url = %config.storage.metadata_url, "rebased default metadata_url under the data dir");
    } else if let Some(next) = rebase_default_root(&metadata_url, &base, true) {
        config.storage.metadata_url = next;
        tracing::info!(url = %config.storage.metadata_url, "rebased shipped-/tmp metadata_url under the data dir");
    }
    if let Some(manifest) = config.storage.wal_config.global_manifest_url.clone()
        && let Some(next) = rebase_default_root(&manifest, &base, true)
    {
        tracing::info!(manifest = %next, "rebased shipped-/tmp global_manifest_url under the data dir");
        config.storage.wal_config.global_manifest_url = Some(next);
    }
    let wal_dir_value = config.storage.wal_config.write_buffer_directory.clone();
    if wal_dir_value == "./data/write_buffer" || wal_dir_value == "file://./data/write_buffer" {
        config.storage.wal_config.write_buffer_directory = format!("{base}/data/write_buffer");
        tracing::info!(dir = %config.storage.wal_config.write_buffer_directory, "rebased default WAL directory under the data dir");
    } else if let Some(next) = rebase_default_root(&wal_dir_value, &base, false) {
        tracing::info!(dir = %next, "rebased shipped-/tmp WAL directory under the data dir");
        config.storage.wal_config.write_buffer_directory = next;
    }
    if let Some(sst) = config.storage.sst_config.as_mut() {
        let value = sst.data_directory.clone();
        if value == "./sst_data" {
            sst.data_directory = format!("{base}/sst_data");
            tracing::info!(dir = %sst.data_directory, "rebased default sst directory under the data dir");
        } else if let Some(next) = rebase_default_root(&value, &base, false) {
            tracing::info!(dir = %next, "rebased shipped-/tmp sst directory under the data dir");
            sst.data_directory = next;
        }
    }
    if let Some(security) = config.security.as_mut()
        && let crate::security::AuditStorageBackend::File { directory } =
            &mut security.audit.storage_backend
        && let Some(next) = rebase_default_root(directory, &base, false)
    {
        tracing::info!(dir = %next, "rebased shipped-/tmp audit directory under the data dir");
        *directory = next;
    }
}

/// Apply the effective data directory: CLI `-d` wins, then
/// `PROXIMADB_DATA_DIR` (TD-PKG-3: the container has always set it; before
/// this the loader never read it, so every root stayed at the shipped
/// `/tmp/proximadb` tree and the declared volume received no data).
pub fn apply_data_dir_override(
    config: &mut crate::core::config::Config,
    cli_dir: Option<&std::path::Path>,
) {
    let dir = cli_dir
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("PROXIMADB_DATA_DIR").map(std::path::PathBuf::from));
    if let Some(dir) = dir {
        rebase_default_relative_paths(config, &dir);
        config.server.data_dir = dir;
    }
    // Here, because the data directory is final only now, and because the root
    // lease and cold backup read the cache's path from the configuration.
    let data_dir = config.server.data_dir.clone();
    config.storage.default_local_disk_cache(&data_dir);
}

#[cfg(test)]
mod path_rebase_tests {
    use super::*;

    /// A `SecurityConfig` whose audit backend is a file at `directory` (test
    /// helper: the full SecurityConfig has many required fields).
    fn security_config_with_file_audit(directory: &str) -> crate::security::SecurityConfig {
        crate::security::SecurityConfig {
            audit: crate::security::AuditConfig {
                storage_backend: crate::security::AuditStorageBackend::File {
                    directory: directory.to_string(),
                },
                ..Default::default()
            },
            ..Default::default()
        }
    }

    /// The default disk cache lies under the data directory in force, which `-d`
    /// may have replaced.
    #[test]
    fn the_default_disk_cache_follows_the_data_dir() {
        let mut config = crate::core::config::Config::default();
        config.storage.storage_locations = vec![crate::core::config::StorageLocation {
            url: "s3://bucket/prefix".into(),
            ..Default::default()
        }];
        apply_data_dir_override(&mut config, Some(std::path::Path::new("/vol")));
        let sst = config.storage.effective_sst_config();
        assert_eq!(sst.cache_local_disk_path.as_deref(), Some("/vol/pax-cache"));
    }

    /// TD-PATH-1: `-d` rebases built-in relative defaults; explicit URLs stay.
    #[test]
    fn rebase_touches_only_builtin_defaults() {
        let mut config = crate::core::config::Config::default();
        // defaults are the cwd-relative built-ins
        rebase_default_relative_paths(&mut config, std::path::Path::new("/tmp/x"));
        assert!(
            config
                .storage
                .storage_locations
                .iter()
                .all(|l| l.url == "file:///tmp/x/data")
        );
        assert_eq!(config.storage.metadata_url, "file:///tmp/x/metadata");

        let mut explicit = crate::core::config::Config::default();
        explicit.storage.metadata_url = "file:///somewhere/else".into();
        rebase_default_relative_paths(&mut explicit, std::path::Path::new("/tmp/x"));
        assert_eq!(explicit.storage.metadata_url, "file:///somewhere/else");
    }
    /// TD-PKG-3: the shipped development config roots everything under
    /// /tmp/proximadb; a data dir must move every one of those roots, or the
    /// packaged artifacts keep their data in a non-durable tree.
    #[test]
    fn rebase_moves_shipped_tmp_roots() {
        let mut config = crate::core::config::Config::default();
        config.storage.metadata_url = "file:///tmp/proximadb/metadata".into();
        config.storage.storage_locations = vec![
            crate::core::config::StorageLocation {
                url: "file:///tmp/proximadb/d1".into(),
                ..Default::default()
            },
            crate::core::config::StorageLocation {
                url: "file:///tmp/proximadb/d2".into(),
                ..Default::default()
            },
        ];
        config.storage.wal_config.global_manifest_url =
            Some("file:///tmp/proximadb/manifest".into());
        config.storage.wal_config.write_buffer_directory =
            "/tmp/proximadb/data/write_buffer".into();
        config.storage.sst_config = Some(crate::core::config::SstConfig {
            data_directory: "/tmp/proximadb/data/sst_data".into(),
            ..Default::default()
        });
        config.security = Some(security_config_with_file_audit("/tmp/proximadb/audit"));

        rebase_default_relative_paths(&mut config, std::path::Path::new("/var/lib/proximadb"));

        assert_eq!(
            config.storage.metadata_url,
            "file:///var/lib/proximadb/metadata"
        );
        assert_eq!(
            config
                .storage
                .storage_locations
                .iter()
                .map(|l| l.url.as_str())
                .collect::<Vec<_>>(),
            vec![
                "file:///var/lib/proximadb/d1",
                "file:///var/lib/proximadb/d2"
            ]
        );
        assert_eq!(
            config.storage.wal_config.global_manifest_url.as_deref(),
            Some("file:///var/lib/proximadb/manifest")
        );
        assert_eq!(
            config.storage.wal_config.write_buffer_directory,
            "/var/lib/proximadb/data/write_buffer"
        );
        assert_eq!(
            config.storage.sst_config.as_ref().unwrap().data_directory,
            "/var/lib/proximadb/data/sst_data"
        );
        match &config.security.as_ref().unwrap().audit.storage_backend {
            crate::security::AuditStorageBackend::File { directory } => {
                assert_eq!(directory, "/var/lib/proximadb/audit");
            }
            other => panic!("audit backend changed shape: {other:?}"),
        }
    }

    /// An explicit root outside the shipped tree is never moved, even when
    /// other roots are.
    #[test]
    fn rebase_leaves_explicit_roots_alone() {
        let mut config = crate::core::config::Config::default();
        config.storage.metadata_url = "file:///mnt/nvme/meta".into();
        config.storage.storage_locations = vec![crate::core::config::StorageLocation {
            url: "file:///tmp/proximadb/d1".into(),
            ..Default::default()
        }];
        rebase_default_relative_paths(&mut config, std::path::Path::new("/var/lib/proximadb"));
        assert_eq!(config.storage.metadata_url, "file:///mnt/nvme/meta");
        assert_eq!(
            config.storage.storage_locations[0].url,
            "file:///var/lib/proximadb/d1"
        );
    }
}
