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
    MisplacedCollectionEntry, collection_key, collection_name_identifier, rekey_with_pgwire,
};
use proximadb_catalog::{CatalogTableSchema, TableIdentifier};
use proximadb_runtime_common::{AccessMode, FileLockSet};
use std::collections::HashMap;
use std::path::Path;

/// Open the catalog of the server configured by `config` and move every
/// collection entry not under its owning tenant's key (`dry_run`: list them
/// and move nothing). Returns the entries moved (or to move).
pub async fn rekey_collection_catalog(
    config: &crate::core::config::Config,
    dry_run: bool,
) -> Result<Vec<MisplacedCollectionEntry>> {
    rekey_collection_catalog_with_pgwire(config, dry_run, &HashMap::new()).await
}

/// As for [`rekey_collection_catalog`], with explicitly approved legacy
/// pgwire collection id / SQL object id pairs.
pub async fn rekey_collection_catalog_with_pgwire(
    config: &crate::core::config::Config,
    dry_run: bool,
    approvals: &HashMap<String, u64>,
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
    // A directory the server refuses is not moved first: the refusal comes with the
    // way out of it, and the entries stay as that way expects them.
    crate::services::storage_format::check_data_format(
        &crate::services::storage_format::record_dir(&config.server.data_dir),
    )?;
    let catalog_manager = SharedServices::new_catalog_manager().await;
    SharedServices::register_default_catalog(&catalog_manager, &config.storage, Some(config))
        .await?;
    let catalog = catalog_manager.default_catalog().await?;
    rekey_with_pgwire(catalog.as_ref(), approvals, dry_run).await
}

/// Validate the two independently created rows from the former pgwire path.
/// A description alone is user-controlled. Require operator-confirmed ids,
/// collection-service provenance, the original keys and matching ownership.
pub(crate) fn reconcile_pgwire_rows(
    from: &TableIdentifier,
    to: &TableIdentifier,
    collection_id: &str,
    table_oid: u64,
    backing: CatalogTableSchema,
    mut table: CatalogTableSchema,
) -> Result<CatalogTableSchema> {
    use crate::proto::proximadb_v1::StorageEngine;
    use crate::storage::metadata::collection_mapping::{
        collection_from_catalog_schema, declared_canonical_columns, install_backing_storage,
    };
    use proximadb_catalog::collection_keys::is_pgwire_table_candidate;
    use proximadb_catalog::table_properties::{
        COLLECTION_PROVENANCE_PROPERTY, COLLECTION_PROVENANCE_VALUE,
    };
    use proximadb_data_model::ProximaType;
    use proximadb_tenant::{CollectionOwner, collection_entry_owner, collection_owner};

    let source_id = collection_id.parse::<u64>()?;
    let tenant = to.namespace.first().context("missing table tenant")?;
    let owner = |row: &CatalogTableSchema| {
        collection_entry_owner(
            row.properties.get("owner").map(String::as_str),
            row.properties.get("tags").map(String::as_str),
        )
    };
    anyhow::ensure!(
        // pgwire created the SQL row first. A newer SQL id can be a
        // different table recreated under the same name after a DROP.
        source_id > table_oid
            && table_oid != 0
            && backing.object_id == Some(source_id)
            && table.object_id == Some(table_oid)
            && is_pgwire_table_candidate(&table)
            && !crate::services::ddl::is_catalog_only_external_table(&table)
            && !table.properties.contains_key("created_by")
            && !backing.properties.contains_key("created_by")
            && !table
                .properties
                .keys()
                .any(|key| key.starts_with("collection."))
            && table
                .storage_layouts
                .first()
                .is_some_and(|layout| layout.authority.is_proxima_authoritative())
            && matches!(owner(&table), CollectionOwner::Unattributed)
            && backing
                .properties
                .get(COLLECTION_PROVENANCE_PROPERTY)
                .is_some_and(|value| value == COLLECTION_PROVENANCE_VALUE)
            && backing
                .properties
                .get("asset.kind")
                .is_some_and(|kind| kind == "collection")
            && backing.primary_key == ["oid"]
            && backing.name == from.name
            && table.name == to.name
            && backing.canonical_embedding_precision == table.canonical_embedding_precision
            && backing.storage_layouts.len() == 1
            && backing.storage_layouts[0]
                .authority
                .is_proxima_authoritative()
            && backing.storage_layouts[0]
                .properties
                .get("collection_id")
                .is_some_and(|id| id == collection_id),
        "cannot prove legacy pgwire table and backing identities for '{from}' and '{to}'"
    );
    // Only the unmodified pgwire shim is disposable. A subsequent
    // collection schema change could otherwise vanish with the old row.
    anyhow::ensure!(
        backing.schema_version == 1
            && backing.indexes.is_empty()
            && backing.projections.is_empty()
            && backing.primary_pod.is_none()
            && backing.mlops_asset.is_none()
            && backing.precision_migration_state.is_none()
            && backing
                .columns
                .iter()
                .map(|column| (column.id, column.name.as_str()))
                .eq([
                    (0, "oid"),
                    (1, "tenant_id"),
                    (2, "created_at_ns"),
                    (3, "updated_at_ns"),
                    (8, "props"),
                    (20, "embedding")
                ])
            && declared_canonical_columns(&backing.columns).is_empty(),
        "cannot adopt an evolved pgwire backing '{from}'"
    );
    let physical =
        collection_from_catalog_schema(from, &backing)?.context("missing backing collection")?;
    let cfg = physical.config.as_ref().context("missing backing config")?;
    let assignment = physical
        .storage_assignment
        .as_ref()
        .context("missing backing storage")?;
    let layout = &backing.storage_layouts[0];
    // The physical account can be the legacy default account. Compare
    // typed ids to the source, never to the SQL row's logical ids.
    anyhow::ensure!(
        cfg.storage_engine == Some(StorageEngine::Sst as i32)
            && layout
                .properties
                .get("storage_engine")
                .is_some_and(|v| v == "Sst")
            && backing
                .stable_namespace_id
                .is_none_or(|id| assignment.typed_namespace_id == Some(u32::from(id)))
            && backing
                .stable_collection_id
                .is_none_or(|id| assignment.typed_collection_id == Some(id)),
        "inconsistent pgwire storage identity for '{from}'"
    );
    let dimension = table
        .columns
        .iter()
        .find(|col| matches!(col.data_type, ProximaType::DenseVector { .. }))
        .map(|col| {
            col.properties
                .get("dimension")
                .context("missing SQL vector dimension")?
                .parse::<u32>()
                .context("invalid SQL vector dimension")
        })
        .transpose()?
        .unwrap_or(1)
        .max(1);
    let name = &cfg.name;
    let expected_owner = CollectionOwner::Tenant(tenant.clone());
    anyhow::ensure!(
        physical.id == collection_id
            && cfg.dimension == dimension
            && backing.properties.get("vector.dimension") == Some(&dimension.to_string())
            && cfg.description.as_deref()
                == Some(&format!("Relational table backing collection: {name}"))
            && backing.properties.get("collection.name") == Some(name)
            && collection_name_identifier(name) == *from
            && collection_key(name, tenant) == *to
            && from != to
            && owner(&backing) == expected_owner
            && collection_owner(&physical) == expected_owner,
        "cannot verify legacy pgwire provenance or tenant for '{from}' and '{to}'"
    );
    // Keep the DDL row's stable ids, timestamp, SQL columns, indexes and
    // projections. The physical address lives on its primary layout.
    install_backing_storage(&mut table, &backing)?;
    for (key, value) in backing.properties {
        if let Some(previous) = table.properties.get(&key) {
            anyhow::ensure!(previous == &value, "conflicting pgwire property {key}");
        } else {
            table.properties.insert(key, value);
        }
    }
    table
        .properties
        .insert("collection.adopted_table".into(), "true".into());
    Ok(table)
}

#[cfg(test)]
mod format_tests {
    /// A directory in an older format is refused before the catalog is opened.
    #[tokio::test]
    async fn an_older_directory_is_not_rekeyed() -> anyhow::Result<()> {
        let data = tempfile::tempdir()?;
        let records = crate::services::storage_format::record_dir(data.path());
        std::fs::create_dir(&records)?;
        std::fs::write(
            records.join(crate::services::storage_format::FORMAT_MARKER),
            r#"{"format":5,"written_by":"0.7.0"}"#,
        )?;
        let mut config = crate::core::config::Config::default();
        config.server.data_dir = data.path().to_path_buf();
        config.storage.metadata_url = format!("file://{}", data.path().display());

        let refused = super::rekey_collection_catalog(&config, false).await;
        let said = format!("{:#}", refused.expect_err("an older directory"));
        assert!(said.contains("0.7.0"), "{said}");
        assert_eq!(std::fs::read_dir(data.path())?.count(), 2, "{said}");
        Ok(())
    }
}
