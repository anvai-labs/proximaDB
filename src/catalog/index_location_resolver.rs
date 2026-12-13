// Copyright (C) 2025 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! Catalog adapter for AXIS's index-location read-port (CATALOG_OBJECT_MODEL #3).
//!
//! AXIS depends only on the catalog-free [`IndexLocationResolver`] trait; this
//! adapter — in the control layer — implements it over the catalog, inverting the
//! dependency so the index/storage plane never imports `proximadb-catalog`.
//!
//! Resolution is on demand: given a `collection_id`, it resolves the owning table
//! and namespace from the catalog and runs the same
//! [`ann_index_locations`](crate::storage::trait_components::path_resolver::ann_index_locations)
//! rule the boot adapter uses (explicit `projection.location` wins; the
//! `PROXIMADB_INDEX_CATALOG_PATHS` migration derives the `DrPathBuilder` default).
//! The caller ([`AxisManager`](crate::index::AxisManager)) memoizes the result, so
//! this is consulted at most once per collection.

use std::sync::Arc;

use async_trait::async_trait;

use crate::catalog::CatalogManager;
use crate::core::stable_id::CollectionIdentity;
use crate::index::IndexLocationResolver;
use crate::storage::trait_components::path_resolver::{
    ann_index_locations, typed_identity_from_storage_assignment, typed_paths_enabled,
};

/// Resolves a collection's ANN index location from the catalog on demand — the
/// control-layer implementation of AXIS's [`IndexLocationResolver`] read-port.
pub struct CatalogIndexLocationResolver {
    catalog_manager: Arc<CatalogManager>,
    /// When true, ANN projections without an explicit `location` are migrated to
    /// the `DrPathBuilder` `indexes/<projection>/` layout; when false they keep the
    /// `index_persist_url`/`dir` convention (resolver returns `None`).
    migrate: bool,
}

impl CatalogIndexLocationResolver {
    pub fn new(catalog_manager: Arc<CatalogManager>, migrate: bool) -> Self {
        Self {
            catalog_manager,
            migrate,
        }
    }
}

#[async_trait]
impl IndexLocationResolver for CatalogIndexLocationResolver {
    async fn resolve_index_location(&self, collection_id: &str) -> Option<String> {
        let catalog = self.catalog_manager.default_catalog().await.ok()?;
        // An id is never a SQL table name. This also handles adopted tables
        // where the backing collection id differs from the table object id.
        let table_id = if let Ok(id) = collection_id.parse::<u64>() {
            catalog.get_table_by_collection_id(id).await.ok()??
        } else {
            // Legacy UUIDs predate the numeric reverse index.
            let mut found = None;
            for key in catalog.list_all_tables_in_scope(None).await.ok()? {
                let schema = catalog.get_table(&key).await.ok()?;
                if schema.properties.get("collection.id").map(String::as_str) == Some(collection_id)
                {
                    if found.is_some() {
                        return None;
                    }
                    found = Some(key);
                }
            }
            found?
        };
        let namespace = catalog.get_namespace(&table_id.namespace).await.ok()?;
        let schema = catalog.get_table(&table_id).await.ok()?;
        if schema.properties.get("collection.id")? != collection_id {
            return None;
        }
        // A metadata move can change the logical namespace. Follow the
        // physical identity that was actually recorded at storage creation.
        let typed_identity = if typed_paths_enabled() {
            let collection =
                crate::storage::metadata::collection_mapping::collection_from_catalog_schema(
                    &table_id, &schema,
                )
                .ok()?;
            let stored = typed_identity_from_storage_assignment(
                collection
                    .as_ref()
                    .and_then(|c| c.storage_assignment.as_ref()),
            );
            match (
                stored,
                namespace.account_id.as_deref(),
                schema.stable_namespace_id,
                schema.stable_collection_id,
            ) {
                (None, Some(acct), Some(ns), Some(coll)) => catalog
                    .account_id_u32(acct)
                    .await
                    .ok()
                    .flatten()
                    .map(|a| CollectionIdentity {
                        account_id: a,
                        namespace_id: ns,
                        collection_id: coll,
                    }),
                _ => stored,
            }
        } else {
            None
        };
        // A collection has at most one ANN projection in AXIS's per-collection
        // index model; take the first resolved location (or None to fall back).
        ann_index_locations(&namespace, &schema, self.migrate, typed_identity)
            .into_iter()
            .next()
            .map(|(_collection, location)| location)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::services::canonical_wal::MemoryTableWalAppender;
    use crate::services::system_catalog::SystemCatalog;
    use crate::services::system_catalog_state::SystemCatalogState;
    use proximadb_catalog::collection_keys::collection_key;
    use proximadb_catalog::{
        Catalog, CatalogColumn, CatalogProjection, CatalogProjectionKind, CatalogTableSchema,
    };
    use proximadb_data_model::ProximaType;

    #[tokio::test]
    async fn axis_index_location_uses_the_collection_id_not_a_numeric_name() -> anyhow::Result<()> {
        let manager = Arc::new(CatalogManager::new());
        let catalog = Arc::new(SystemCatalog::new(
            "default",
            SystemCatalogState::new(),
            Arc::new(MemoryTableWalAppender::new()),
        ));
        manager.register(catalog.clone()).await?;
        for (owner, name, id, location) in [
            ("default", "71", "72", "file:///default/shadow"),
            ("acme", "docs", "71", "file:///acme/docs"),
            ("globex", "docs", "legacy-id", "file:///globex/docs"),
        ] {
            let key = collection_key(name, owner);
            catalog
                .create_namespace_for_tenant(&key.namespace, Default::default(), Some(owner))
                .await?;
            let mut projection =
                CatalogProjection::rebuildable("ann", CatalogProjectionKind::VectorAnn, "primary");
            projection.location = Some(location.into());
            let mut schema = CatalogTableSchema::new(name)
                .with_column(CatalogColumn::new(1, "id", ProximaType::Int64))
                .with_projection(projection);
            schema.properties.insert("collection.id".into(), id.into());
            schema
                .properties
                .insert("collection.name".into(), name.into());
            catalog.create_table(&key, schema).await?;
        }
        let resolver = CatalogIndexLocationResolver::new(manager, false);
        assert_eq!(
            resolver.resolve_index_location("71").await.as_deref(),
            Some("file:///acme/docs")
        );
        assert_eq!(
            resolver
                .resolve_index_location("legacy-id")
                .await
                .as_deref(),
            Some("file:///globex/docs")
        );
        assert!(resolver.resolve_index_location("docs").await.is_none());
        Ok(())
    }
}
