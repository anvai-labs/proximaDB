// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! The vector log at a start. The server and the embedded library both call [`replay`]
//! before they accept a write. It writes segments and removes the log files that it has
//! applied, so only the process that may write to the directory calls it; any other asks
//! [`unapplied_collections`] what it does not see.

use std::collections::HashMap;
use std::sync::Arc;

use tracing::{error, info};

use crate::proto::proximadb_v1::{Collection, StorageEngine};
use crate::storage::StorageError;
use crate::storage::engines::factory::StorageFormatFactory;
use crate::storage::persistence::write_ahead_log::unreadable_wal::UnreadableWalFiles;
use crate::storage::persistence::write_ahead_log::{RecoveryManager, WriteAheadLogManager};
use crate::storage::traits::UnifiedStorageFormat;

/// A collection whose log held rows that no segment had.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayedCollection {
    pub collection_id: String,
    pub vectors: u64,
}

fn wal_error(text: String) -> StorageError {
    StorageError::WalError(text)
}

/// The recovery manager of `wal` with the engine of every collection of the catalog.
async fn manager_with_engines(
    wal: &WriteAheadLogManager,
    collections: &[Collection],
) -> crate::storage::Result<RecoveryManager> {
    let manager = wal
        .get_recovery_manager()
        .await
        .map_err(|e| wal_error(format!("Failed to get recovery manager: {e}")))?;
    // An engine keeps nothing of a collection, so one of a kind serves all of them.
    let mut engines: HashMap<i32, Arc<dyn UnifiedStorageFormat>> = HashMap::new();
    let mut failures = Vec::new();
    for collection in collections {
        // The engine that the collection was assigned; without one, the engine it asks for.
        let kind = collection
            .storage_assignment
            .as_ref()
            .map(|assignment| assignment.engine)
            .or_else(|| collection.config.as_ref().and_then(|c| c.storage_engine))
            .and_then(|kind| StorageEngine::try_from(kind).ok())
            .unwrap_or(StorageEngine::Sst);
        let engine = match engines.get(&(kind as i32)) {
            Some(engine) => Ok(engine.clone()),
            None => StorageFormatFactory::create_from_proto_async(kind).await,
        };
        let registered = match engine {
            Ok(engine) => {
                engines.insert(kind as i32, engine.clone());
                manager
                    .register_storage_engine(&collection.id, engine)
                    .await
            }
            Err(e) => Err(e),
        };
        if let Err(e) = registered {
            failures.push(format!("{}: {e}", collection.id));
        }
    }
    if !failures.is_empty() {
        return Err(wal_error(format!(
            "Storage-engine registration failed for {} collection(s): {}",
            failures.len(),
            failures.join("; ")
        )));
    }
    Ok(manager)
}

async fn catalog_collections(wal: &WriteAheadLogManager) -> Vec<Collection> {
    let all = wal.wal_context().list_collections_from_catalog().await;
    all.into_iter().map(|meta| meta.collection).collect()
}

/// Apply the log of every collection of the catalog to its storage engine. The catalog must
/// be loaded and set on the log state of `wal`. An error leaves the files it names as they were.
pub async fn replay(wal: &WriteAheadLogManager) -> crate::storage::Result<Vec<ReplayedCollection>> {
    let collections = catalog_collections(wal).await;
    if collections.is_empty() {
        info!("WAL replay: no collections in the catalog");
        return Ok(Vec::new());
    }
    let manager = manager_with_engines(wal, &collections).await?;

    let mut replayed = Vec::new();
    let mut failures = Vec::new();
    let mut unreadable = Vec::new();
    let mut quarantined = 0usize;
    for collection in &collections {
        // A catalog entry with no storage assignment has nothing to recover into; it is
        // quarantined (logged, skipped) so one bad entry never prevents a start. Recovery
        // still fails closed on real recovery errors below (ADR-063 D3).
        if collection.storage_assignment.is_none() {
            error!(
                "WAL replay: collection {} has no storage assignment in its catalog entry; quarantined (not recovered)",
                collection.id
            );
            quarantined += 1;
            continue;
        }
        match manager.recover_collection(&collection.id).await {
            Ok(stats) if stats.total_vectors_recovered > 0 => {
                info!(
                    "WAL replay: collection {}: {} vectors from {} files",
                    collection.id, stats.total_vectors_recovered, stats.total_files_recovered
                );
                replayed.push(ReplayedCollection {
                    collection_id: collection.id.clone(),
                    vectors: stats.total_vectors_recovered,
                });
            }
            Ok(_) => {}
            Err(e) => match e.downcast::<UnreadableWalFiles>() {
                Ok(files) => unreadable.extend(files.0),
                // `{:#}` prints the whole chain: this line must name the root cause.
                Err(e) => failures.push(format!("{}: {e:#}", collection.id)),
            },
        }
    }

    let mut failed = Vec::new();
    if !failures.is_empty() {
        failed.push(format!(
            "WAL recovery failed for {} collection(s): {}",
            failures.len(),
            failures.join("; ")
        ));
    }
    if !unreadable.is_empty() {
        failed.push(UnreadableWalFiles(unreadable).to_string());
    }
    if !failed.is_empty() {
        let failed = failed.join("\n");
        error!("WAL replay: {failed}");
        return Err(wal_error(failed));
    }
    info!(
        "WAL replay complete: {} collection(s) had unflushed vectors, {quarantined} quarantined",
        replayed.len()
    );
    Ok(replayed)
}

/// The names of the collections whose log holds files that no segment has yet. Changes
/// nothing.
pub async fn unapplied_collections(
    wal: &WriteAheadLogManager,
) -> crate::storage::Result<Vec<String>> {
    let manager = wal
        .get_recovery_manager()
        .await
        .map_err(|e| wal_error(format!("Failed to get recovery manager: {e}")))?;
    let mut names = Vec::new();
    for collection in catalog_collections(wal).await {
        let unapplied = manager
            .has_unapplied_files(&collection.id)
            .await
            .map_err(|e| wal_error(format!("{}: {e:#}", collection.id)))?;
        if unapplied {
            names.push(
                collection
                    .config
                    .map_or(collection.id, |config| config.name),
            );
        }
    }
    names.sort();
    Ok(names)
}
