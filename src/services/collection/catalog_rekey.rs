// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! TD-COLLNAME-1: the offline re-key behind `proximadb-migrate
//! rekey-collections`. Collection catalog entries are keyed by their owning
//! tenant; the server refuses to boot while an entry sits under any other key
//! (an entry written before the rule). This opens the catalog exactly as the
//! server does and moves those entries; the server must be stopped.

use crate::network::shared_services::SharedServices;
use anyhow::{Context, Result};
use proximadb_catalog::collection_keys::{
    MisplacedCollectionEntry, plan_collection_rekey, rekey_collection_entries,
};
use proximadb_runtime_common::{AccessMode, FileLockSet};
use std::path::Path;

/// Open the catalog of the server configured by `config` and move every
/// collection entry not under its owning tenant's key (`dry_run`: list them
/// and move nothing). Returns the entries moved (or to move).
pub async fn rekey_collection_catalog(
    config: &crate::core::config::Config,
    dry_run: bool,
) -> Result<Vec<MisplacedCollectionEntry>> {
    // Even preview can recover a WAL on open. Match the server's local
    // metadata lock, or its local WAL volume for an object-store catalog.
    // An object-store migration still needs all remote writers stopped.
    let url = &config.storage.metadata_url;
    let root = match url.strip_prefix("file://") {
        Some(path) => Path::new(path),
        None if url.contains("://") => config.server.data_dir.as_path(),
        None => Path::new(url),
    };
    anyhow::ensure!(
        root.is_dir(),
        "missing catalog root {}: check --config, -d and PROXIMADB_DATA_DIR",
        root.display()
    );
    let _lease = FileLockSet::acquire([root], AccessMode::Exclusive).with_context(|| {
        format!(
            "cannot lock catalog root {}: stop the server first",
            root.display()
        )
    })?;
    let catalog_manager = SharedServices::new_catalog_manager().await;
    SharedServices::register_default_catalog(&catalog_manager, &config.storage, Some(config))
        .await?;
    let catalog = catalog_manager.default_catalog().await?;
    if dry_run {
        plan_collection_rekey(catalog.as_ref()).await
    } else {
        rekey_collection_entries(catalog.as_ref()).await
    }
}
