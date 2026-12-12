// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! TD-COLLNAME-1: the offline re-key behind `proximadb-migrate
//! rekey-collections`. Collection catalog entries are keyed by their owning
//! tenant; the server refuses to boot while an entry sits under any other key
//! (an entry written before the rule). This opens the catalog exactly as the
//! server does and moves those entries; the server must be stopped.

use anyhow::Result;
use proximadb_catalog::collection_keys::{
    MisplacedCollectionEntry, misplaced_collection_entries, rekey_collection_entries,
};

/// Open the catalog of the server configured by `config` and move every
/// collection entry not under its owning tenant's key (`dry_run`: list them
/// and move nothing). Returns the entries moved (or to move).
pub async fn rekey_collection_catalog(
    config: &crate::core::config::Config,
    dry_run: bool,
) -> Result<Vec<MisplacedCollectionEntry>> {
    let catalog_manager = crate::catalog::CatalogManager::new();
    crate::network::shared_services::SharedServices::register_default_catalog(
        &catalog_manager,
        &config.storage,
        Some(config),
    )
    .await?;
    let catalog = catalog_manager.default_catalog().await?;
    if dry_run {
        misplaced_collection_entries(catalog.as_ref()).await
    } else {
        rekey_collection_entries(catalog.as_ref()).await
    }
}
