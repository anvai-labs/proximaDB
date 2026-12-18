// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Test fixture for TD-COLLNAME-1: a collection service over a private
//! catalog in which several tenants hold one collection name. (The `_tests`
//! suffix marks it as test code to the source guards.)
//!
//! Every test that proves "a name resolves within a tenant" starts from the
//! same three facts — a fresh catalog, a collection service over it, and the
//! name held by more than one tenant — so they are built here once. Each
//! tenant's collection is created through the system create with the tenant
//! recorded in its tags (no tenant manager is wired in these tests), which is
//! the key and owner the tenant-scoped resolvers read.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result};

use super::manager::CollectionService;
use crate::catalog::CatalogManager;
use crate::core::config::StorageConfig;
use crate::proto::proximadb_v1::{Collection, CollectionConfig};

/// The tenants the fixture creates collections for. The default tenant comes
/// first: it is the one a tenantless (internal) name lookup resolves in.
pub(crate) const TENANTS: [&str; 3] = ["default", "acme", "globex"];

/// A collection service over a private catalog, and what was created in it.
pub(crate) struct SameName {
    /// Keeps the catalog's directory alive for the test.
    pub _temp_dir: tempfile::TempDir,
    pub service: Arc<CollectionService>,
    /// Each tenant's collection, by tenant.
    pub ids: HashMap<&'static str, Collection>,
}

/// A collection service over a fresh private catalog (its own temp directory,
/// which the caller must keep alive).
pub(crate) async fn service() -> Result<(tempfile::TempDir, Arc<CollectionService>)> {
    let temp_dir = tempfile::TempDir::new().context("temp dir")?;
    let storage_url = format!("file://{}", temp_dir.path().display());
    let catalog_manager = Arc::new(CatalogManager::new());
    catalog_manager
        .create_native_catalog("default", &storage_url)
        .await
        .context("xcatalog")?;
    // Isolate storage under the same temp dir: the default location is the
    // CWD-relative `file://./data`, shared by concurrently running test processes.
    let service = CollectionService::new(StorageConfig {
        metadata_url: storage_url.clone(),
        storage_locations: vec![crate::core::config::StorageLocation {
            url: storage_url,
            weight: 1,
            tags: vec!["local".to_string()],
            io_budget: None,
        }],
        ..Default::default()
    })
    .await
    .context("service")?
    .with_catalog_manager(catalog_manager);
    Ok((temp_dir, Arc::new(service)))
}

/// Create `name` as `tenant`'s collection: `config` builds everything but the
/// name and the owner tag. The system create records the tenant tag, which is
/// the owner the tenant-scoped resolvers read.
pub(crate) async fn create_named(
    service: &CollectionService,
    name: &str,
    tenant: &str,
    config: impl FnOnce(&str) -> CollectionConfig,
) -> Result<Collection> {
    let mut full = config(tenant);
    full.name = name.to_string();
    // The owner tag is the fixture's to set: a tenant's collection is keyed by it.
    full.tags.retain(|tag| !tag.starts_with("tenant:"));
    full.tags.push(format!("tenant:{tenant}"));
    let created = service
        .create_collection(&full)
        .await
        .with_context(|| format!("create {name} for {tenant}"))?;
    anyhow::ensure!(created.success, "{tenant} creates its own {name}");
    created.collection.context("created")
}

/// `name` held by every tenant in [`TENANTS`]; `config` builds each tenant's
/// collection (dimension, index, precision…) from its tenant.
pub(crate) async fn held_by_three_tenants(
    name: &str,
    config: impl Fn(&str) -> CollectionConfig,
) -> Result<SameName> {
    let (temp_dir, service) = service().await?;
    let mut ids = HashMap::new();
    for tenant in TENANTS {
        let created = create_named(&service, name, tenant, |t| config(t)).await?;
        ids.insert(tenant, created);
    }
    let distinct = ids
        .values()
        .map(|collection| collection.id.as_str())
        .collect::<std::collections::HashSet<_>>()
        .len();
    anyhow::ensure!(
        distinct == TENANTS.len(),
        "each tenant has its own {name}: {ids:?}"
    );
    Ok(SameName {
        _temp_dir: temp_dir,
        service,
        ids,
    })
}

impl SameName {
    /// The collection `tenant` holds.
    pub(crate) fn id(&self, tenant: &str) -> String {
        self.ids[tenant].id.clone()
    }

    /// The other named tenant.
    pub(crate) fn other(&self, tenant: &str) -> &'static str {
        TENANTS
            .iter()
            .copied()
            .find(|candidate| *candidate != tenant && *candidate != "default")
            .unwrap_or("globex")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn the_fixture_gives_each_tenant_its_own_collection() -> Result<()> {
        let fixture = held_by_three_tenants("x", |_| CollectionConfig {
            dimension: 8,
            ..Default::default()
        })
        .await?;
        for tenant in TENANTS {
            let config = fixture.ids[tenant].config.as_ref().context("config")?;
            assert_eq!(config.name, "x");
            assert!(config.tags.contains(&format!("tenant:{tenant}")));
        }
        assert_eq!(fixture.id("acme"), fixture.ids["acme"].id);
        assert_eq!(fixture.other("acme"), "globex");
        assert_eq!(fixture.other("globex"), "acme");
        Ok(())
    }
}
