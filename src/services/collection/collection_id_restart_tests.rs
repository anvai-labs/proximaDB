//! A collection id is never issued twice across a restart.
//!
//! The smoke test that found this: `CREATE TABLE` over pgwire, SIGTERM,
//! reboot, then a collection created over REST got the table's collection id.
//! pgwire creates the table row first and then the backing collection; the
//! collection's id was allocated from the catalog's object-id sequence but
//! written only as the `collection.id` property of the existing table row, so
//! nothing durable recorded it and the floor recovered at boot sat below it.
//! These tests drive the same two create paths over the server's default
//! catalog backend (the WAL-backed `SystemCatalog`) and restart it in between.

use anyhow::Result;

use crate::proto::proximadb_v1::{CollectionConfig, StorageEngine};

fn vector_config(name: &str, dimension: u32) -> CollectionConfig {
    CollectionConfig {
        name: name.to_string(),
        dimension,
        distance_metric: Some(1),
        storage_engine: Some(StorageEngine::Sst as i32),
        primary_index: Some("default".to_string()),
        auto_index_selection: Some(false),
        ..Default::default()
    }
}

/// The pgwire `CREATE TABLE` path: the DDL service writes the table row, then
/// the protocol handler creates the backing collection at dimension 1
/// (`ensure_relational_backing_collection`).
async fn create_table_as_pgwire(
    env: &crate::testing::CatalogBackedService,
    table: &str,
) -> Result<String> {
    let ddl = crate::services::DdlService::new(env.catalog_manager.clone());
    let statement = crate::query::sql_frontend::SqlFrontendParser::new()
        .parse_ddl(&format!(
            "CREATE TABLE {table} (id TEXT NOT NULL, amount FLOAT);"
        ))?
        .ok_or_else(|| anyhow::anyhow!("not a DDL statement"))?;
    let result = ddl.execute(statement).await?;
    anyhow::ensure!(
        result.provision_backing_collection,
        "a plain table gets a backing collection"
    );
    let created = env.create_collection(&vector_config(table, 1)).await?;
    created
        .collection
        .map(|collection| collection.id)
        .ok_or_else(|| anyhow::anyhow!("backing collection not created: {:?}", created.error_code))
}

/// The REST `POST /collections` path.
async fn create_collection_as_rest(
    env: &crate::testing::CatalogBackedService,
    name: &str,
) -> Result<String> {
    let created = env.create_collection(&vector_config(name, 4)).await?;
    created
        .collection
        .map(|collection| collection.id)
        .ok_or_else(|| anyhow::anyhow!("collection not created: {:?}", created.error_code))
}

async fn listed_ids(env: &crate::testing::CatalogBackedService) -> Result<Vec<(String, String)>> {
    Ok(env
        .list_collections()
        .await?
        .into_iter()
        .map(|collection| {
            let name = collection
                .config
                .as_ref()
                .map(|config| config.name.clone())
                .unwrap_or_default();
            (name, collection.id)
        })
        .collect())
}

/// The smoke sequence: pgwire table, graceful restart, REST collection.
#[tokio::test]
async fn a_tables_collection_id_is_not_reissued_after_a_restart() -> Result<()> {
    let env = crate::testing::collection_service_in_tempdir().await?;
    let table_id = create_table_as_pgwire(&env, "reprot").await?;

    let env = env.restarted().await?;
    let rest_id = create_collection_as_rest(&env, "reproz").await?;
    assert_ne!(
        rest_id, table_id,
        "the collection created after the restart was given the table's collection id"
    );

    let listed = listed_ids(&env).await?;
    for (name, id) in [("reprot", &table_id), ("reproz", &rest_id)] {
        assert!(
            listed.iter().any(|(n, i)| n == name && i == id),
            "{name} ({id}) must be listed; listed: {listed:?}"
        );
    }
    // The new collection takes vectors of its own dimension, not the table's.
    let found = env
        .collection("reproz")
        .await?
        .ok_or_else(|| anyhow::anyhow!("reproz not resolvable by name"))?;
    assert_eq!(found.id, rest_id);
    assert_eq!(found.config.map(|config| config.dimension), Some(4));
    Ok(())
}

/// The same with REST on both sides of the restart, and twice: every id
/// handed out before a restart stays retired after it.
#[tokio::test]
async fn no_collection_id_is_reissued_across_repeated_restarts() -> Result<()> {
    let env = crate::testing::collection_service_in_tempdir().await?;
    let mut issued = vec![create_table_as_pgwire(&env, "dept").await?];
    issued.push(create_collection_as_rest(&env, "first").await?);

    let env = env.restarted().await?;
    issued.push(create_table_as_pgwire(&env, "emp").await?);

    let env = env.restarted().await?;
    issued.push(create_collection_as_rest(&env, "second").await?);

    let mut unique = issued.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(
        unique.len(),
        issued.len(),
        "an id was issued twice: {issued:?}"
    );

    let listed = listed_ids(&env).await?;
    for name in ["dept", "first", "emp", "second"] {
        assert!(
            listed.iter().any(|(n, _)| n == name),
            "{name} must still be listed after the restarts; listed: {listed:?}"
        );
    }
    Ok(())
}
