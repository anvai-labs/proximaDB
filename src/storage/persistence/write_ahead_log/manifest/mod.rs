//! WAL Manifest
//!
//! Unified manifest module providing centralized tracking of WAL files across all collections.
//!
//! ## Architecture
//!
//! - **Manifest**: Single source of truth for the WAL files of one engine
//! - **Global LSN**: Monotonic sequence number across all collections
//! - **Service**: One per engine, made at its open (TD-EMB-5), with a write-behind queue
//! - **Crash Safety**: Write-ahead staging and atomic updates
//!
//! ## Usage
//!
//! ```rust,ignore
//! use proximadb::storage::persistence::write_ahead_log::WalContext;
//!
//! // Initialize during the open of an engine
//! let service = wal_context.init_manifest(&wal_config, &metadata_url).await?;
//!
//! // Append entry asynchronously
//! service.append_async(entry).await?;
//!
//! // Get entries for recovery
//! let entries = service.get_active_entries().await;
//! ```

/// Bridge from `GlobalManifestEntry` to the catalog-crate
/// `ManifestEntryRef` consumed by the DR restore-readiness checker.
pub mod dr_bridge;
mod owner;
mod service;
mod types;

// Re-export all public types and functions
pub use owner::is_owner_file_key;
pub use service::{
    GLOBAL_CHECKPOINT_FILE, GlobalManifestKey, GlobalManifestService, GlobalManifestServiceConfig,
    WalCursorLsnSource, global_checkpoint_url, global_manifest_log_url, manifest_segment_url,
    parse_global_manifest_key,
};
pub use types::{
    CheckpointCollectionState, GlobalCheckpoint, GlobalLsnAllocator, GlobalManifestEntry,
    WalEntryStatus,
};

use anyhow::{Context as _, Result};
use std::sync::Arc;

use super::config::WALConfig;

/// Make the manifest of the log folder that `config` names. The manifest holds no rows: it
/// says which batch files were written to the collections' storage, or rolled back, and must
/// not be written again. One engine has one (`WalContext::init_manifest` makes it there); it
/// reads what earlier runs of that engine wrote in the folder.
///
/// The folder is the one named by the id of the directory whose catalog is at
/// `metadata_url`, below the location that `config` names (TD-WAL-8).
pub async fn open(config: &WALConfig, metadata_url: &str) -> Result<Arc<GlobalManifestService>> {
    let location = if let Some(explicit_url) = &config.global_manifest_url {
        tracing::debug!("Using explicit global manifest location: {}", explicit_url);
        explicit_url.clone()
    } else {
        // Fallback: first data directory + /wal
        let primary_disk = config
            .multi_disk
            .data_directories
            .first()
            .cloned()
            .unwrap_or_else(|| "file://./data".to_string());
        let url = format!("{}/wal", primary_disk.trim_end_matches('/'));
        tracing::debug!("Using default manifest location (primary disk): {}", url);
        url
    };

    let filesystem_factory = Arc::new(
        crate::storage::persistence::filesystem::FilesystemFactory::create_default()
            .await
            .context("Failed to create filesystem factory")?,
    );

    let (owner, first_start) = owner::owner_of(&filesystem_factory, metadata_url).await?;
    let wal_base_url = format!("{}/{owner}", location.trim_end_matches('/'));
    note_folder(&wal_base_url, first_start);

    GlobalManifestService::new(
        GlobalManifestServiceConfig::default(),
        filesystem_factory,
        wal_base_url,
    )
    .await
}

/// A local manifest folder is made at the start, so that a later start that does not find
/// it was given another location: the log files written elsewhere are then not named by any
/// entry it reads.
fn note_folder(wal_base_url: &str, first_start: bool) {
    let path = wal_base_url.strip_prefix("file://").unwrap_or(wal_base_url);
    if path.contains("://") || std::path::Path::new(path).is_dir() {
        return;
    }
    if !first_start {
        tracing::warn!(
            folder = %wal_base_url,
            "the WAL manifest of this directory is not at its configured place. If \
             [storage.wal_config] global_manifest_url was changed, together with the local \
             WAL directory ([storage.wal_config] wal_local_dir or PROXIMADB_WAL_LOCAL_DIR), \
             log files in the former one are not read"
        );
    }
    if let Err(error) = std::fs::create_dir_all(path) {
        tracing::warn!(folder = %wal_base_url, %error, "cannot make the WAL manifest folder");
    }
}
