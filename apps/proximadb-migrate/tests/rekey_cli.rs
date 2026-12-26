// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0

//! Run the actual offline command against disposable system catalogs.
use anyhow::Result;
use proximadb::catalog::{
    CatalogColumn, CatalogManager, CatalogTableSchema, TableIdentifier,
    collection_keys::COLLECTION_NAME_PROPERTY, table_properties::COLLECTION_ID_PROPERTY,
};
use proximadb::core::Config;
use proximadb::network::shared_services::SharedServices;
use proximadb_data_model::ProximaType;
use std::path::Path;
use std::process::Command;

async fn seed(dir: &Path, name: &str, owners: &str) -> Result<()> {
    let mut config = Config::default();
    config.storage.metadata_url = format!("file://{}/metadata", dir.display());
    let manager = CatalogManager::new();
    SharedServices::register_default_catalog(&manager, &config.storage, Some(&config)).await?;
    let catalog = manager.default_catalog().await?;
    let at = TableIdentifier::new(vec!["default".into()], name);
    if !catalog.namespace_exists(&at.namespace).await? {
        catalog
            .create_namespace(&at.namespace, Default::default())
            .await?;
    }
    let mut schema =
        CatalogTableSchema::new(name).with_column(CatalogColumn::new(1, "id", ProximaType::Int64));
    for (key, value) in [
        (COLLECTION_ID_PROPERTY, "101"),
        (COLLECTION_NAME_PROPERTY, name),
        ("tags", owners),
    ] {
        schema.properties.insert(key.into(), value.into());
    }
    catalog.create_table(&at, schema).await?;
    catalog.confirm_pending_publication().await?;
    Ok(())
}

#[tokio::test]
async fn rekey_uses_the_serving_root_and_checks_the_plan_before_writing() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let from_env = root.join("env");
    let from_flag = root.join("flag");
    seed(&from_env, "first", "tenant:acme").await?;
    seed(&from_flag, "second", "tenant:acme").await?;
    let config = root.join("server.toml");
    std::fs::write(&config, "[storage]\nmetadata_url = 'file://./metadata'\n")?;
    let run = |flag: Option<&Path>, dry: bool, success: bool| -> Result<String> {
        let mut command = Command::new(env!("CARGO_BIN_EXE_proximadb-migrate"));
        command
            .current_dir(root)
            .env("PROXIMADB_DATA_DIR", &from_env)
            .arg("--config")
            .arg(&config)
            .arg("rekey-collections");
        if let Some(dir) = flag {
            command.arg("-d").arg(dir);
        }
        if dry {
            command.arg("--dry-run");
        }
        let output = command.output()?;
        let log = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(output.status.success(), success, "{log}");
        Ok(log)
    };
    let missing = root.join("wrong-dir");
    for dry in [true, false] {
        let message = run(Some(&missing), dry, false)?;
        assert!(message.contains("missing catalog root"), "{message}");
        assert!(
            !missing.exists(),
            "a wrong data root must not create a catalog"
        );
    }
    let planned = run(None, true, true)?;
    assert!(planned.contains("default.first"), "{planned}");
    let applied = run(Some(&from_flag), false, true)?;
    assert!(applied.contains("default.second"), "{applied}");
    assert!(run(Some(&from_flag), true, true)?.contains("0 collection entries"));
    assert!(run(None, false, true)?.contains("default.first"));
    assert!(run(None, true, true)?.contains("0 collection entries"));
    // An explicit URL in a deployed config must win over both root overrides.
    let explicit = root.join("explicit");
    seed(&explicit, "third", "tenant:acme").await?;
    std::fs::write(
        &config,
        format!(
            "[storage]\nmetadata_url = 'file://{}/metadata'\n",
            explicit.display()
        ),
    )?;
    let preview = run(Some(&from_flag), true, true)?;
    assert!(preview.contains("default.third"), "{preview}");
    std::fs::write(&config, "[storage]\nmetadata_url = 'file://./metadata'\n")?;
    let bad = root.join("conflict");
    seed(&bad, "ambiguous", "tenant:a,tenant:b").await?;
    for dry in [true, false] {
        let message = run(Some(&bad), dry, false)?;
        assert!(message.contains("conflicting owners"), "{message}");
    }
    Ok(())
}

#[test]
fn invalid_pgwire_pairs_fail_before_catalog_open() -> Result<()> {
    let root = tempfile::tempdir()?;
    let config = root.path().join("server.toml");
    std::fs::write(&config, "[storage]\nmetadata_url = 'file://./metadata'\n")?;
    for (pairs, reason) in [
        (vec!["51"], "expected COLLECTION_ID:TABLE_OID"),
        (vec!["51:oops"], "invalid table object id"),
        (vec!["51:0"], "expected two distinct positive ids"),
        (vec!["51:51"], "expected two distinct positive ids"),
        (vec!["51:2", "051:3"], "duplicate pgwire approval"),
    ] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_proximadb-migrate"));
        command
            .current_dir(root.path())
            .arg("--config")
            .arg(&config)
            .arg("rekey-collections")
            .arg("-d")
            .arg(root.path());
        for pair in pairs {
            command.arg("--adopt-pgwire").arg(pair);
        }
        let output = command.output()?;
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(
            !output.status.success() && error.contains(reason),
            "{error}"
        );
        assert!(!root.path().join("metadata").exists());
    }
    Ok(())
}
