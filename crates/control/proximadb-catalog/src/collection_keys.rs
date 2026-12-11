// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! TD-COLLNAME-1: the one rule for where a collection's catalog entry lives.
//!
//! A collection name is unique only within its owning tenant. Its catalog
//! entry is keyed `[tenant, namespace…, name]`, for every tenant including the
//! default one, so two tenants' collections called `x` are two entries and a
//! lookup within one tenant reads exactly one key. The tenant is level 0 of
//! the namespace, the same convention the DDL/DML path resolves SQL tables
//! with ([`crate::CatalogManager::resolve_table_scoped`]); both call
//! [`scope_to_tenant`], so a SQL table and the collection backing it share one
//! key.
//!
//! An entry written before this rule (under a key whose level 0 is not its
//! owner, e.g. `default.x` for tenant `acme`) is *misplaced*. The server
//! refuses to boot while any exists ([`misplaced_collection_entries`]) and
//! `proximadb-migrate rekey-collections` moves them ([`rekey_collection_entries`]).
//! There is no read fallback to the old key: that fallback would be the
//! cross-tenant name lookup this rule removes.

use crate::{Catalog, TableIdentifier, table_properties::COLLECTION_ID_PROPERTY};
use proximadb_tenant::{CollectionOwner, DEFAULT_TENANT, collection_entry_owner};

/// The catalog property recording a collection's name.
pub const COLLECTION_NAME_PROPERTY: &str = "collection.name";

/// The command an operator runs to move misplaced collection entries.
pub const REKEY_COMMAND: &str = "proximadb-migrate --config <server config> rekey-collections";

/// Scope `identifier` to `tenant`: prepend the tenant as namespace level 0,
/// unless level 0 already names it (an explicitly tenant-qualified name is not
/// prefixed twice). The result's level 0 is always `tenant`, so keys of
/// different tenants never coincide.
pub fn scope_to_tenant(identifier: TableIdentifier, tenant: &str) -> TableIdentifier {
    if identifier
        .namespace
        .first()
        .is_some_and(|segment| segment == tenant)
    {
        return identifier;
    }
    let mut namespace = Vec::with_capacity(identifier.namespace.len() + 1);
    namespace.push(tenant.to_string());
    namespace.extend(identifier.namespace);
    TableIdentifier::new(namespace, identifier.name)
}

/// The tenant-relative identifier a collection name denotes: `ns.name` as
/// written, a bare `name` in the `default` namespace.
pub fn collection_name_identifier(name: &str) -> TableIdentifier {
    let parsed = TableIdentifier::parse(name);
    if parsed.namespace.is_empty() {
        TableIdentifier::new(vec!["default".to_string()], parsed.name)
    } else {
        parsed
    }
}

/// The catalog key of the collection `name` owned by `tenant`.
pub fn collection_key(name: &str, tenant: &str) -> TableIdentifier {
    scope_to_tenant(collection_name_identifier(name), tenant)
}

/// The tenant an owner record places a collection under: its recorded tenant,
/// the default tenant when none is recorded, `None` when the record names
/// several (such a collection is resolvable by no tenant and has no key).
pub fn owner_tenant(owner: &CollectionOwner) -> Option<&str> {
    match owner {
        CollectionOwner::Tenant(tenant) => Some(tenant),
        CollectionOwner::Unattributed => Some(DEFAULT_TENANT),
        CollectionOwner::Conflicting(_) => None,
    }
}

/// A collection entry that is not under the key its name and owner give it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MisplacedCollectionEntry {
    /// Where the entry is.
    pub at: TableIdentifier,
    /// Where it belongs; `None` when its owner record is conflicting.
    pub belongs_at: Option<TableIdentifier>,
    /// The collection id the entry records.
    pub collection_id: String,
}

impl std::fmt::Display for MisplacedCollectionEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.belongs_at {
            Some(to) => write!(
                f,
                "collection {} at '{}' belongs at '{}'",
                self.collection_id, self.at, to
            ),
            None => write!(
                f,
                "collection {} at '{}' records conflicting owners",
                self.collection_id, self.at
            ),
        }
    }
}

/// Every collection entry in `catalog` that is not under its key. An entry is
/// a collection entry when it records a collection id; SQL tables without a
/// backing collection are keyed by the DDL path and are not checked.
pub async fn misplaced_collection_entries(
    catalog: &dyn Catalog,
) -> anyhow::Result<Vec<MisplacedCollectionEntry>> {
    let mut misplaced = Vec::new();
    // Every namespace, plus the bare `default` one, which a catalog may hold
    // tables in without a namespace record (the collection listing reads it
    // the same way).
    let mut tables = catalog.list_all_tables_in_scope(None).await?;
    let default_namespace = vec!["default".to_string()];
    if !catalog.namespace_exists(&default_namespace).await? {
        tables.extend(
            catalog
                .list_tables(&default_namespace)
                .await
                .unwrap_or_default(),
        );
    }
    for at in tables {
        let schema = catalog.get_table(&at).await?;
        let Some(collection_id) = schema.properties.get(COLLECTION_ID_PROPERTY) else {
            continue;
        };
        let Some(name) = schema.properties.get(COLLECTION_NAME_PROPERTY) else {
            continue;
        };
        let owner = collection_entry_owner(
            schema.properties.get("owner").map(String::as_str),
            schema.properties.get("tags").map(String::as_str),
        );
        let belongs_at = owner_tenant(&owner).map(|tenant| collection_key(name, tenant));
        if belongs_at.as_ref() != Some(&at) {
            misplaced.push(MisplacedCollectionEntry {
                at,
                belongs_at,
                collection_id: collection_id.clone(),
            });
        }
    }
    misplaced.sort_by_key(|entry| entry.at.to_string());
    Ok(misplaced)
}

/// Refuse to serve while any collection entry is misplaced: the error lists
/// them and names [`REKEY_COMMAND`].
pub async fn ensure_collection_entries_keyed(catalog: &dyn Catalog) -> anyhow::Result<()> {
    let misplaced = misplaced_collection_entries(catalog).await?;
    if misplaced.is_empty() {
        return Ok(());
    }
    let listed: Vec<String> = misplaced.iter().map(ToString::to_string).collect();
    anyhow::bail!(
        "{} collection catalog entr{} not keyed by owning tenant (TD-COLLNAME-1): {}. \
         Stop the server and run `{}` once to move them.",
        misplaced.len(),
        if misplaced.len() == 1 {
            "y is"
        } else {
            "ies are"
        },
        listed.join("; "),
        REKEY_COMMAND
    )
}

/// Move every misplaced collection entry to its key (a rename: the entry's
/// object id and everything it records are kept). Returns the entries moved.
/// Fails without moving anything when an entry records conflicting owners or
/// its key is already taken: those need an operator decision.
pub async fn rekey_collection_entries(
    catalog: &dyn Catalog,
) -> anyhow::Result<Vec<MisplacedCollectionEntry>> {
    let misplaced = misplaced_collection_entries(catalog).await?;
    let mut targets = std::collections::HashSet::new();
    for entry in &misplaced {
        let Some(to) = &entry.belongs_at else {
            anyhow::bail!("cannot re-key: {entry}; correct its owner tags first");
        };
        if catalog.table_exists(to).await? || !targets.insert(to.clone()) {
            anyhow::bail!("cannot re-key: {entry}, and '{to}' is already taken");
        }
    }
    for entry in &misplaced {
        let Some(to) = &entry.belongs_at else {
            continue;
        };
        move_collection_entry(catalog, &entry.at, to).await?;
    }
    Ok(misplaced)
}

/// Move one collection entry from `from` to `to` (a rename that keeps its
/// object id and everything it records), creating `to`'s namespace for the
/// tenant at its level 0 when missing.
pub async fn move_collection_entry(
    catalog: &dyn Catalog,
    from: &TableIdentifier,
    to: &TableIdentifier,
) -> anyhow::Result<()> {
    if !catalog.namespace_exists(&to.namespace).await? {
        let tenant = to.namespace.first().map(String::as_str);
        catalog
            .create_namespace_for_tenant(&to.namespace, Default::default(), tenant)
            .await?;
    }
    catalog.rename_table(from, to).await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(namespace: &[&str], name: &str) -> TableIdentifier {
        TableIdentifier::new(namespace.iter().map(|s| s.to_string()).collect(), name)
    }

    #[test]
    fn every_key_starts_with_its_tenant() {
        assert_eq!(collection_key("x", "acme"), id(&["acme", "default"], "x"));
        assert_eq!(collection_key("x", "default"), id(&["default"], "x"));
        assert_eq!(collection_key("s.x", "default"), id(&["default", "s"], "x"));
        assert_eq!(collection_key("acme.x", "acme"), id(&["acme"], "x"));
        // Another tenant's name is never another tenant's key.
        assert_eq!(
            collection_key("acme.default.x", "globex"),
            id(&["globex", "acme", "default"], "x")
        );
        for (name, tenant) in [("x", "acme"), ("default.x", "globex"), ("a.b.c", "t")] {
            assert_eq!(
                collection_key(name, tenant)
                    .namespace
                    .first()
                    .map(String::as_str),
                Some(tenant)
            );
        }
    }

    async fn native_catalog(tmp: &tempfile::TempDir) -> crate::native::NativeCatalog {
        let config = crate::native::NativeCatalogConfig {
            storage_url: tmp.path().to_string_lossy().to_string(),
            metadata_format: "json".into(),
            versioned: false,
            max_versions: 100,
        };
        let cache = std::sync::Arc::new(crate::cache::CatalogCache::new(64, 60));
        crate::native::NativeCatalog::new("test".into(), config, cache)
            .await
            .expect("construct catalog")
    }

    /// A collection entry as a pre-TD-COLLNAME-1 server wrote it: under `at`,
    /// recording `name`, `collection_id` and the owner `tags`.
    async fn write_entry(
        catalog: &dyn Catalog,
        at: &TableIdentifier,
        name: &str,
        collection_id: &str,
        tags: Option<&str>,
    ) {
        if !catalog.namespace_exists(&at.namespace).await.expect("ns") {
            catalog
                .create_namespace(&at.namespace, Default::default())
                .await
                .expect("create ns");
        }
        let mut schema = crate::CatalogTableSchema::new(at.name.clone()).with_column(
            crate::CatalogColumn::new(1, "id", proximadb_data_model::ProximaType::Int64),
        );
        schema.properties.insert(
            COLLECTION_ID_PROPERTY.to_string(),
            collection_id.to_string(),
        );
        schema
            .properties
            .insert(COLLECTION_NAME_PROPERTY.to_string(), name.to_string());
        if let Some(tags) = tags {
            schema
                .properties
                .insert("tags".to_string(), tags.to_string());
        }
        catalog
            .create_table(at, schema)
            .await
            .expect("create table");
    }

    /// The boot check refuses an entry keyed under another tenant's key and
    /// names the re-key command; the re-key moves it (keeping its object id)
    /// and the check then passes. A default-tenant entry under `default.x`, a
    /// SQL table without a collection, and an entry already keyed by its
    /// tenant are left alone.
    #[tokio::test]
    async fn boot_check_refuses_an_unkeyed_entry_until_rekeyed() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let catalog = native_catalog(&tmp).await;
        let bare = id(&["default"], "x");
        write_entry(&catalog, &bare, "x", "11", Some("tenant:acme")).await;
        write_entry(&catalog, &id(&["default"], "y"), "y", "12", None).await;
        write_entry(
            &catalog,
            &id(&["globex", "default"], "x"),
            "x",
            "13",
            Some("tenant:globex"),
        )
        .await;
        catalog
            .create_table(
                &id(&["default"], "sql_only"),
                crate::CatalogTableSchema::new("sql_only").with_column(crate::CatalogColumn::new(
                    1,
                    "id",
                    proximadb_data_model::ProximaType::Int64,
                )),
            )
            .await
            .expect("sql table");
        let object_id = catalog.get_table(&bare).await.expect("bare").object_id;

        let misplaced = misplaced_collection_entries(&catalog).await.expect("scan");
        assert_eq!(
            misplaced,
            vec![MisplacedCollectionEntry {
                at: bare.clone(),
                belongs_at: Some(id(&["acme", "default"], "x")),
                collection_id: "11".to_string(),
            }]
        );
        let refused = ensure_collection_entries_keyed(&catalog)
            .await
            .expect_err("an unkeyed entry refuses boot");
        assert!(refused.to_string().contains(REKEY_COMMAND), "{refused}");
        assert!(refused.to_string().contains("default.x"), "{refused}");

        let moved = rekey_collection_entries(&catalog).await.expect("rekey");
        assert_eq!(moved, misplaced);
        ensure_collection_entries_keyed(&catalog)
            .await
            .expect("boots after the re-key");
        assert!(!catalog.table_exists(&bare).await.expect("exists"));
        let after = catalog
            .get_table(&id(&["acme", "default"], "x"))
            .await
            .expect("moved entry");
        assert_eq!(after.object_id, object_id, "the move keeps the object id");
        assert_eq!(
            after
                .properties
                .get(COLLECTION_ID_PROPERTY)
                .map(String::as_str),
            Some("11")
        );
        // A second run has nothing to move.
        assert!(
            rekey_collection_entries(&catalog)
                .await
                .expect("rerun")
                .is_empty()
        );
    }

    /// An entry whose owner record is conflicting cannot be placed: the re-key
    /// refuses and moves nothing.
    #[tokio::test]
    async fn rekey_refuses_a_conflicting_owner_and_moves_nothing() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let catalog = native_catalog(&tmp).await;
        let conflicting = id(&["default"], "c");
        write_entry(&catalog, &conflicting, "c", "21", Some("tenant:a,tenant:b")).await;
        let movable = id(&["default"], "m");
        write_entry(&catalog, &movable, "m", "22", Some("tenant:acme")).await;
        rekey_collection_entries(&catalog)
            .await
            .expect_err("conflicting owners need an operator");
        assert!(catalog.table_exists(&movable).await.expect("exists"));
        assert!(catalog.table_exists(&conflicting).await.expect("exists"));
    }

    #[test]
    fn conflicting_owners_have_no_key() {
        assert_eq!(
            owner_tenant(&CollectionOwner::Unattributed),
            Some("default")
        );
        assert_eq!(
            owner_tenant(&CollectionOwner::Tenant("acme".into())),
            Some("acme")
        );
        assert_eq!(
            owner_tenant(&CollectionOwner::Conflicting(vec!["a".into(), "b".into()])),
            None
        );
    }
}
