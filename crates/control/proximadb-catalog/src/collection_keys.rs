// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! TD-COLLNAME-1: the one rule for where a collection's catalog entry lives.
//!
//! A collection name is unique only within its owning tenant. Its catalog
//! entry is keyed `[tenant, namespace…, name]`, for every tenant including the
//! default one, so two tenants' collections called `x` are two entries and a
//! lookup within one tenant reads exactly one key. The tenant is level 0 of
//! the namespace, the same convention the DDL/DML path resolves SQL tables
//! with ([`crate::CatalogManager::resolve_table_scoped`]); both take it from
//! [`SqlName::key`], so a SQL table and the collection backing it share one key.
//!
//! An entry written before this rule (under a key whose level 0 is not its
//! owner, e.g. `default.x` for tenant `acme`) is *misplaced*. The server
//! refuses to boot while any exists ([`misplaced_collection_entries`]) and
//! does not send its operator to `proximadb-migrate rekey-collections`, which moves
//! them ([`rekey_collection_entries`]): the rest of such a directory is not read either.
//! There is no read fallback to the old key: that fallback would be the
//! cross-tenant name lookup this rule removes.

use crate::{
    Catalog, TableIdentifier, sql_name::SqlName, table_properties::COLLECTION_ID_PROPERTY,
};
use proximadb_tenant::{CollectionOwner, DEFAULT_TENANT, collection_entry_owner};

/// Built-in SQL schema kinds for which pgwire can provision a backing.
/// This is a candidate filter only. The backend must verify both rows.
pub fn is_pgwire_table_candidate(schema: &crate::CatalogTableSchema) -> bool {
    matches!(
        schema.properties.get("schema_kind").map(String::as_str),
        Some(
            "relational"
                | "relational_document"
                | "relational_vector"
                | "mixed_relational_document_vector"
        )
    ) && !schema.properties.contains_key(COLLECTION_ID_PROPERTY)
}

/// The catalog property recording a collection's name.
pub const COLLECTION_NAME_PROPERTY: &str = "collection.name";

/// What a server says of data that an earlier pre-release version wrote, after naming
/// that version.
pub const OLDER_DATA_NOT_READ: &str = "in a format that this version does not read. None of its data \
     was changed. Export it with the version that wrote it, then start with an empty data directory \
     and load the data again.";

/// The name of a collection. A text that is no SQL name is the bare name it spells.
fn collection_sql_name(name: &str) -> SqlName {
    SqlName::parse(name).unwrap_or_else(|_| SqlName::bare(name))
}

/// The identifier a collection name denotes, without its tenant: `ns.name` as written, a
/// bare `name` in the default schema.
pub fn collection_name_identifier(name: &str) -> TableIdentifier {
    collection_sql_name(name).key(None)
}

/// The catalog key of the collection `name` owned by `tenant`.
pub fn collection_key(name: &str, tenant: &str) -> TableIdentifier {
    collection_sql_name(name).key(Some(tenant))
}

/// A tenant id must fit in one level of the dot-separated catalog key.
/// Enforce the same restriction at write time and during startup inspection.
pub fn validate_collection_tenant(tenant: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        !tenant.contains('.'),
        "collection tenant id '{tenant}' contains a dot (TD-TENANTID-1)"
    );
    Ok(())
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

/// Why a collection entry cannot simply be moved to its key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MisplacedReason {
    /// Its key does not match its name and owner (the common case).
    KeyMismatch,
    /// Its owner record names several tenants.
    ConflictingOwners,
    /// It records a collection id but no `collection.name`, so no key can be
    /// derived for it (review F7): such an entry is invisible to its owner.
    NoCollectionName,
    /// Its owning tenant id contains a dot, which collides with another
    /// tenant's namespaced key on the string-keyed catalog backends
    /// (review F8; TD-TENANTID-1).
    DottedTenantId,
}

/// A collection entry that is not under the key its name and owner give it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MisplacedCollectionEntry {
    /// Where the entry is.
    pub at: TableIdentifier,
    /// Where it belongs; `None` when it cannot be derived (see `reason`).
    pub belongs_at: Option<TableIdentifier>,
    /// The collection id the entry records.
    pub collection_id: String,
    /// Why this entry cannot simply be moved.
    pub reason: MisplacedReason,
}

impl std::fmt::Display for MisplacedCollectionEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(to) = &self.belongs_at {
            return write!(
                f,
                "collection {} at '{}' belongs at '{}'",
                self.collection_id, self.at, to
            );
        }
        match &self.reason {
            MisplacedReason::ConflictingOwners => write!(
                f,
                "collection {} at '{}' records conflicting owners",
                self.collection_id, self.at
            ),
            MisplacedReason::NoCollectionName => write!(
                f,
                "collection {} at '{}' records no collection name, so its key \
                 cannot be derived; re-create the collection or correct the \
                 entry by hand",
                self.collection_id, self.at
            ),
            MisplacedReason::DottedTenantId => write!(
                f,
                "collection {} at '{}' is owned by a tenant id containing a dot, \
                 which collides with another tenant's namespaced key \
                 (TD-TENANTID-1); rename the tenant or the collection by hand",
                self.collection_id, self.at
            ),
            MisplacedReason::KeyMismatch => write!(
                f,
                "collection {} at '{}' is not keyed by its owner",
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
        tables.extend(catalog.list_tables(&default_namespace).await?);
    }
    let mut claimed_ids = std::collections::HashMap::new();
    for at in tables {
        let schema = catalog.get_table(&at).await?;
        let Some(collection_id) = schema.properties.get(COLLECTION_ID_PROPERTY) else {
            continue;
        };
        // Even two correctly scoped names are unsafe if they point at the
        // same physical id. A crash between writing a new native name and
        // deleting the old shadow can leave just such a pair.
        if let Some(previous) = claimed_ids.insert(collection_id.clone(), at.clone())
            && previous != at
        {
            anyhow::bail!(
                "duplicate collection id {collection_id} at '{previous}' and '{at}'; reconcile the duplicate catalog rows before startup or migration"
            );
        }
        let Some(name) = schema.properties.get(COLLECTION_NAME_PROPERTY) else {
            // Review F7: a collection entry with no recorded name cannot be
            // keyed and is invisible to its owner — refuse boot, with a
            // remedy the re-key names.
            misplaced.push(MisplacedCollectionEntry {
                at,
                belongs_at: None,
                collection_id: collection_id.clone(),
                reason: MisplacedReason::NoCollectionName,
            });
            continue;
        };
        let owner = collection_entry_owner(
            schema.properties.get("owner").map(String::as_str),
            schema.properties.get("tags").map(String::as_str),
        );
        // Review F8 / TD-TENANTID-1: a dotted tenant id collides with
        // another tenant's namespaced key on the string-keyed backends;
        // refuse with a remedy instead of silently keying into the wrong
        // tenant.
        if owner_tenant(&owner).is_some_and(|tenant| validate_collection_tenant(tenant).is_err()) {
            misplaced.push(MisplacedCollectionEntry {
                at,
                belongs_at: None,
                collection_id: collection_id.clone(),
                reason: MisplacedReason::DottedTenantId,
            });
            continue;
        }
        let belongs_at = owner_tenant(&owner).map(|tenant| collection_key(name, tenant));
        if belongs_at.as_ref() != Some(&at) {
            misplaced.push(MisplacedCollectionEntry {
                reason: if belongs_at.is_some() {
                    MisplacedReason::KeyMismatch
                } else {
                    MisplacedReason::ConflictingOwners
                },
                at,
                belongs_at,
                collection_id: collection_id.clone(),
            });
        }
    }
    misplaced.sort_by_key(|entry| entry.at.to_string());
    Ok(misplaced)
}

/// Refuse to serve while any collection entry is misplaced: only an earlier version
/// wrote such entries, and it is not known to have left data that can be read.
pub async fn ensure_collection_entries_keyed(catalog: &dyn Catalog) -> anyhow::Result<()> {
    let misplaced = misplaced_collection_entries(catalog).await?;
    if misplaced.is_empty() {
        return Ok(());
    }
    let listed: Vec<String> = misplaced.iter().map(ToString::to_string).collect();
    anyhow::bail!(
        "this data directory was written by an earlier pre-release version of ProximaDB, \
         {OLDER_DATA_NOT_READ} ({} collection catalog entr{} not keyed by the owning tenant: {})",
        misplaced.len(),
        if misplaced.len() == 1 {
            "y is"
        } else {
            "ies are"
        },
        listed.join("; ")
    )
}

/// Validate the entire move plan for preview and apply, before the first write.
/// Conflicting owners and occupied or duplicate targets need an operator.
pub async fn plan_collection_rekey(
    catalog: &dyn Catalog,
) -> anyhow::Result<Vec<MisplacedCollectionEntry>> {
    rekey_with_pgwire(catalog, &Default::default(), true).await
}

/// Move every misplaced collection entry to its key. Occupied destinations
/// always fail unless the operator explicitly confirms a legacy pgwire pair.
pub async fn rekey_collection_entries(
    catalog: &dyn Catalog,
) -> anyhow::Result<Vec<MisplacedCollectionEntry>> {
    rekey_with_pgwire(catalog, &Default::default(), false).await
}

/// An approval binds a physical collection id to one SQL table object id.
/// Check the entire plan, including unused approvals, before the first write.
pub async fn rekey_with_pgwire(
    catalog: &dyn Catalog,
    approvals: &std::collections::HashMap<String, u64>,
    dry_run: bool,
) -> anyhow::Result<Vec<MisplacedCollectionEntry>> {
    let misplaced = misplaced_collection_entries(catalog).await?;
    let mut approved = 0;
    let mut targets = std::collections::HashSet::new();
    for entry in &misplaced {
        let Some(to) = &entry.belongs_at else {
            anyhow::bail!("cannot re-key: {entry}; correct its owner tags first");
        };
        if !targets.insert(to.clone()) {
            anyhow::bail!("cannot re-key: {entry}, and '{to}' is already taken");
        }
        if let Some(&oid) = approvals.get(&entry.collection_id) {
            catalog
                .adopt_pgwire_backing(&entry.at, to, &entry.collection_id, oid, true)
                .await?;
            approved += 1;
        } else if catalog.table_exists(to).await? {
            let occupied = catalog.get_table(to).await?;
            if let Some(oid) = occupied.object_id
                && is_pgwire_table_candidate(&occupied)
            {
                anyhow::bail!(
                    "cannot re-key: {entry}, and '{to}' is already taken by SQL table {oid}. Verify the legacy pgwire pair before using --adopt-pgwire {}:{oid}",
                    entry.collection_id
                );
            }
            anyhow::bail!("cannot re-key: {entry}, and '{to}' is already taken");
        }
    }
    anyhow::ensure!(
        approved == approvals.len(),
        "unused pgwire approvals: verify the current catalog and remove stale pairs"
    );
    if dry_run {
        return Ok(misplaced);
    }
    for entry in &misplaced {
        let Some(to) = &entry.belongs_at else {
            anyhow::bail!("cannot re-key: {entry}");
        };
        if let Some(&oid) = approvals.get(&entry.collection_id) {
            catalog
                .adopt_pgwire_backing(&entry.at, to, &entry.collection_id, oid, false)
                .await?;
        } else {
            move_collection_entry(catalog, &entry.at, to).await?;
        }
    }
    catalog.confirm_pending_publication().await?;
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
    move_collection_entry_with_schema(catalog, from, to, None).await
}

/// Publish a new key and the matching name or ownership metadata together.
pub async fn move_collection_entry_with_schema(
    catalog: &dyn Catalog,
    from: &TableIdentifier,
    to: &TableIdentifier,
    replacement: Option<crate::CatalogTableSchema>,
) -> anyhow::Result<()> {
    if !catalog.namespace_exists(&to.namespace).await? {
        let tenant = to.namespace.first().map(String::as_str);
        catalog
            .create_namespace_for_tenant(&to.namespace, Default::default(), tenant)
            .await?;
    }
    // The production backends preserve the collection schema (including
    // timestamps) in the rename itself. A second replace can drop the only
    // surviving copy if the backend implements it as drop followed by create.
    catalog
        .rename_table_with_schema(from, to, replacement)
        .await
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
        assert_eq!(
            collection_key("x", "default"),
            id(&["default", "default"], "x")
        );
        assert_eq!(collection_key("s.x", "default"), id(&["default", "s"], "x"));
        // A schema with the tenant's own name is an ordinary schema.
        assert_eq!(collection_key("acme.x", "acme"), id(&["acme", "acme"], "x"));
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
    /// and the check then passes. A SQL table without a collection and an entry already
    /// keyed by its tenant are left alone. A schema is always below the tenant, so an
    /// entry of the default tenant under `default.y` is misplaced as well.
    #[tokio::test]
    async fn boot_check_refuses_an_unkeyed_entry_until_rekeyed() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let catalog = native_catalog(&tmp).await;
        let bare = id(&["default"], "x");
        let bare_y = id(&["default"], "y");
        write_entry(&catalog, &bare, "x", "11", Some("tenant:acme")).await;
        write_entry(&catalog, &bare_y, "y", "12", None).await;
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
            vec![
                MisplacedCollectionEntry {
                    at: bare.clone(),
                    belongs_at: Some(id(&["acme", "default"], "x")),
                    collection_id: "11".to_string(),
                    reason: MisplacedReason::KeyMismatch,
                },
                MisplacedCollectionEntry {
                    at: bare_y.clone(),
                    belongs_at: Some(id(&["default", "default"], "y")),
                    collection_id: "12".to_string(),
                    reason: MisplacedReason::KeyMismatch,
                }
            ]
        );
        let refused = ensure_collection_entries_keyed(&catalog)
            .await
            .expect_err("an unkeyed entry refuses boot");
        assert!(
            refused.to_string().contains(OLDER_DATA_NOT_READ),
            "{refused}"
        );
        for at in ["default.x", "default.y"] {
            assert!(refused.to_string().contains(at), "{refused}");
        }

        let moved = rekey_collection_entries(&catalog).await.expect("rekey");
        assert_eq!(moved, misplaced);
        ensure_collection_entries_keyed(&catalog)
            .await
            .expect("boots after the re-key");
        assert!(!catalog.table_exists(&bare).await.expect("exists"));
        assert!(!catalog.table_exists(&bare_y).await.expect("exists"));
        let after = catalog
            .get_table(&id(&["default", "default"], "y"))
            .await
            .expect("moved entry of the default tenant");
        assert_eq!(
            after
                .properties
                .get(COLLECTION_ID_PROPERTY)
                .map(String::as_str),
            Some("12"),
            "the move keeps the collection id"
        );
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

    #[tokio::test]
    async fn preview_and_apply_reject_the_same_occupied_target() -> anyhow::Result<()> {
        let tmp = tempfile::tempdir()?;
        let catalog = native_catalog(&tmp).await;
        let bare = id(&["default"], "x");
        let taken = collection_key("x", "acme");
        write_entry(&catalog, &bare, "x", "51", Some("tenant:acme")).await;
        write_entry(&catalog, &taken, "x", "52", Some("tenant:acme")).await;
        let preview = plan_collection_rekey(&catalog).await.expect_err("occupied");
        let apply = rekey_collection_entries(&catalog)
            .await
            .expect_err("occupied");
        assert!(preview.to_string().contains("already taken"));
        assert_eq!(preview.to_string(), apply.to_string());
        assert!(catalog.table_exists(&bare).await?);
        assert!(catalog.table_exists(&taken).await?);
        Ok(())
    }

    #[tokio::test]
    async fn duplicate_vacant_target_is_rejected_before_any_move() -> anyhow::Result<()> {
        let tmp = tempfile::tempdir()?;
        let catalog = native_catalog(&tmp).await;
        let sources = [(id(&["default"], "a"), "51"), (id(&["default"], "b"), "52")];
        let target = collection_key("x", "acme");
        for (source, collection_id) in &sources {
            write_entry(&catalog, source, "x", collection_id, Some("tenant:acme")).await;
        }

        // Either move alone is valid. The collision exists only in the plan.
        assert!(!catalog.table_exists(&target).await?);
        let preview = plan_collection_rekey(&catalog)
            .await
            .expect_err("duplicate");
        let apply = rekey_collection_entries(&catalog)
            .await
            .expect_err("duplicate");
        assert!(preview.to_string().contains("already taken"));
        assert_eq!(preview.to_string(), apply.to_string());
        assert!(!catalog.table_exists(&target).await?);
        for (source, collection_id) in sources {
            let schema = catalog.get_table(&source).await?;
            assert_eq!(
                schema
                    .properties
                    .get(COLLECTION_ID_PROPERTY)
                    .map(String::as_str),
                Some(collection_id)
            );
        }
        Ok(())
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

    /// Review F7: a collection entry that records an id but no name cannot be
    /// keyed; the boot check refuses (fail closed) instead of passing it, and
    /// the re-key refuses with a remedy instead of skipping it.
    #[tokio::test]
    async fn an_entry_without_a_collection_name_refuses_boot() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let catalog = native_catalog(&tmp).await;
        let at = id(&["default"], "nameless");
        // Write it by hand: `write_entry` always records a name.
        catalog
            .create_namespace(&at.namespace, Default::default())
            .await
            .expect("ns");
        let mut schema = crate::CatalogTableSchema::new(at.name.clone()).with_column(
            crate::CatalogColumn::new(1, "id", proximadb_data_model::ProximaType::Int64),
        );
        schema
            .properties
            .insert(COLLECTION_ID_PROPERTY.to_string(), "31".to_string());
        catalog
            .create_table(&at, schema)
            .await
            .expect("create table");

        let misplaced = misplaced_collection_entries(&catalog).await.expect("scan");
        assert_eq!(misplaced.len(), 1, "{misplaced:?}");
        assert_eq!(misplaced[0].reason, MisplacedReason::NoCollectionName);
        assert!(misplaced[0].belongs_at.is_none());
        let refused = ensure_collection_entries_keyed(&catalog)
            .await
            .expect_err("an entry without a name refuses boot");
        assert!(
            refused.to_string().contains("records no collection name"),
            "{refused}"
        );
        let rekey_refused = rekey_collection_entries(&catalog)
            .await
            .expect_err("the re-key cannot derive a key either");
        assert!(
            rekey_refused
                .to_string()
                .contains("records no collection name"),
            "{rekey_refused}"
        );
        // Nothing moved.
        assert!(catalog.table_exists(&at).await.expect("exists"));
    }

    /// Review F8 / TD-TENANTID-1: an entry owned by a tenant id containing a
    /// dot collides with another tenant's namespaced key on string-keyed
    /// backends, so the boot check refuses it with the remedy text.
    #[tokio::test]
    async fn a_dotted_tenant_id_refuses_boot() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let catalog = native_catalog(&tmp).await;
        write_entry(
            &catalog,
            &id(&["default"], "dotted"),
            "dotted",
            "41",
            Some("tenant:a.b"),
        )
        .await;
        let misplaced = misplaced_collection_entries(&catalog).await.expect("scan");
        assert_eq!(misplaced.len(), 1, "{misplaced:?}");
        assert_eq!(misplaced[0].reason, MisplacedReason::DottedTenantId);
        let refused = ensure_collection_entries_keyed(&catalog)
            .await
            .expect_err("a dotted tenant id refuses boot");
        assert!(refused.to_string().contains("TD-TENANTID-1"), "{refused}");
        let rekey_refused = rekey_collection_entries(&catalog)
            .await
            .expect_err("the re-key cannot place it either");
        assert!(
            rekey_refused.to_string().contains("TD-TENANTID-1"),
            "{rekey_refused}"
        );
        assert!(
            catalog
                .table_exists(&id(&["default"], "dotted"))
                .await
                .expect("exists"),
            "nothing moved"
        );
    }

    /// Review F5: a re-key is a move, not a schema change — the entry's
    /// recorded timestamps survive it.
    #[tokio::test]
    async fn duplicate_collection_ids_are_never_served_or_rekeyed() -> anyhow::Result<()> {
        let tmp = tempfile::tempdir()?;
        let catalog = native_catalog(&tmp).await;
        for tenant in ["acme", "globex"] {
            let key = collection_key("docs", tenant);
            write_entry(
                &catalog,
                &key,
                "docs",
                "71",
                Some(&format!("tenant:{tenant}")),
            )
            .await;
        }
        let error = ensure_collection_entries_keyed(&catalog).await.unwrap_err();
        assert!(
            error.to_string().contains("duplicate collection id 71"),
            "{error}"
        );
        assert!(rekey_collection_entries(&catalog).await.is_err());
        Ok(())
    }

    #[tokio::test]
    async fn rekey_preserves_the_recorded_timestamps() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let catalog = native_catalog(&tmp).await;
        let bare = id(&["default"], "ts");
        write_entry(&catalog, &bare, "ts", "51", Some("tenant:acme")).await;
        let before = catalog.get_table(&bare).await.expect("bare");
        let (created, updated) = (before.created_at_ms, before.updated_at_ms);
        assert_ne!(updated, 0, "the backend stamps a created/updated time");

        move_collection_entry(&catalog, &bare, &id(&["acme", "default"], "ts"))
            .await
            .expect("move");
        let after = catalog
            .get_table(&id(&["acme", "default"], "ts"))
            .await
            .expect("moved");
        assert_eq!(after.created_at_ms, created, "created_at_ms preserved");
        assert_eq!(after.updated_at_ms, updated, "updated_at_ms preserved");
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
