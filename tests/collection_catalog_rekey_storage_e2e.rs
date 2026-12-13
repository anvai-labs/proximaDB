// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! TD-COLLNAME-1 PR-1: a collection's catalog entry is keyed by its owning
//! tenant, and the server refuses to boot while an entry sits under any other
//! key (as an older server wrote it: `default.<name>` for every tenant). The
//! re-key `proximadb-migrate rekey-collections` runs moves it, and the server
//! then boots and serves the collection to its owner, with its data.
//!
//! Run: `cargo test --test collection_catalog_rekey_storage_e2e -- --test-threads=1`

use std::net::TcpListener;
use std::time::Duration;

use proximadb::core::Config;
use proximadb::database::ProximaDB;
use proximadb_catalog::TableIdentifier;
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::time::sleep;

const ACME: &str = "acme";
const NAME: &str = "rekey_docs";

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind port 0");
    let port = listener.local_addr().expect("local_addr").port();
    drop(listener);
    port
}

fn config(tmp: &TempDir) -> Config {
    let rest_port = free_port();
    let mut config = Config::default();
    config.server.bind_address = "127.0.0.1".to_string();
    config.server.port = rest_port;
    config.server.data_dir = tmp.path().to_path_buf();
    config.api.unified_mode = false;
    config.api.rest_port = rest_port;
    config.api.grpc_port = free_port();
    config.api.arrow_flight_port = free_port();
    config.api.pg_port = Some(free_port());
    config.storage.storage_locations = vec![proximadb::core::config::StorageLocation {
        url: format!("file://{}", tmp.path().display()),
        ..Default::default()
    }];
    config.storage.metadata_url = format!("file://{}/metadata", tmp.path().display());
    config.storage.wal_config.write_buffer_directory =
        format!("file://{}/wal", tmp.path().display());
    config
}

async fn boot(config: Config) -> anyhow::Result<(ProximaDB, u16)> {
    let rest_port = config.api.rest_port;
    let mut db = ProximaDB::new(config).await?;
    db.start().await?;
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .no_proxy()
        .build()?;
    let health = format!("http://127.0.0.1:{rest_port}/health");
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    loop {
        match http.get(&health).send().await {
            Ok(response) if response.status().is_success() => break,
            _ if std::time::Instant::now() > deadline => {
                anyhow::bail!("server did not become ready in 20s")
            }
            _ => sleep(Duration::from_millis(100)).await,
        }
    }
    Ok((db, rest_port))
}

async fn call(port: u16, method: reqwest::Method, path: &str, body: Option<Value>) -> (u16, Value) {
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .no_proxy()
        .build()
        .expect("client");
    let mut request = http
        .request(method, format!("http://127.0.0.1:{port}{path}"))
        .header("X-Tenant-ID", ACME);
    if let Some(body) = body {
        request = request.json(&body);
    }
    let response = request.send().await.expect("request sent");
    let status = response.status().as_u16();
    let text = response.text().await.unwrap_or_default();
    (status, serde_json::from_str(&text).unwrap_or(Value::Null))
}

fn key(namespace: &[&str]) -> TableIdentifier {
    TableIdentifier::new(namespace.iter().map(|s| s.to_string()).collect(), NAME)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_entry_not_keyed_by_its_tenant_refuses_boot_until_rekeyed() -> anyhow::Result<()> {
    let tmp = TempDir::new()?;

    // A server creates acme's collection; its entry is under acme's key.
    let (mut db, port) = boot(config(&tmp)).await?;
    let (status, body) = call(
        port,
        reqwest::Method::POST,
        "/api/v2/collections",
        Some(json!({ "name": NAME, "dimension": 4 })),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    let (status, body) = call(
        port,
        reqwest::Method::GET,
        &format!("/api/v2/collections/{NAME}"),
        None,
    )
    .await;
    assert_eq!(status, 200, "{body}");
    let id = body["collection_id"]
        .as_str()
        .expect("collection id")
        .to_string();
    // Make the re-key exercise a real persisted segment, including the
    // storage assignment and typed identity needed to find it after restart.
    let vector = json!([0.25, -0.5, 0.75, 1.0]);
    let (status, body) = call(
        port,
        reqwest::Method::POST,
        &format!("/api/v2/collections/{NAME}/records/batch"),
        Some(json!({"records": [{"id": "before-move", "vector": vector}]})),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["inserted_count"], 1, "{body}");
    db.force_flush_collection(&id).await?;
    db.shutdown().await?;
    drop(db);

    // Put the entry where an older server wrote it: the bare `default.<name>`.
    {
        let offline = config(&tmp);
        let catalog_manager = proximadb::catalog::CatalogManager::new();
        proximadb::network::shared_services::SharedServices::register_default_catalog(
            &catalog_manager,
            &offline.storage,
            Some(&offline),
        )
        .await?;
        let catalog = catalog_manager.default_catalog().await?;
        assert!(catalog.table_exists(&key(&[ACME, "default"])).await?);
        let bare_namespace = vec!["default".to_string()];
        if !catalog.namespace_exists(&bare_namespace).await? {
            catalog
                .create_namespace(&bare_namespace, Default::default())
                .await?;
        }
        catalog
            .rename_table(&key(&[ACME, "default"]), &key(&["default"]))
            .await?;
    }

    // Preview opens the same recovery-capable WAL as apply. Neither may
    // touch the local metadata root or object-store WAL while the server owns it.
    #[cfg(unix)]
    {
        use proximadb_runtime_common::{AccessMode, FileLockSet};
        let mut remote = config(&tmp);
        remote.storage.metadata_url = "memory:///catalog".into();
        for (offline, root) in [
            (config(&tmp), tmp.path().join("metadata")),
            (remote, tmp.path().to_owned()),
        ] {
            let _lease = FileLockSet::acquire([root], AccessMode::Exclusive)?;
            for dry_run in [true, false] {
                let error =
                    proximadb::services::collection::catalog_rekey::rekey_collection_catalog(
                        &offline, dry_run,
                    )
                    .await
                    .expect_err("an owned catalog cannot be migrated");
                assert!(error.to_string().contains("lock catalog root"), "{error}");
            }
        }
    }

    // A dry run lists it and moves nothing.
    let planned = proximadb::services::collection::catalog_rekey::rekey_collection_catalog(
        &config(&tmp),
        true,
    )
    .await?;
    assert_eq!(planned.len(), 1, "{planned:?}");
    assert_eq!(planned[0].belongs_at, Some(key(&[ACME, "default"])));
    // The server refuses to boot and names the re-key command.
    let refused = match boot(config(&tmp)).await {
        Ok(_) => panic!("a server with an entry not keyed by its tenant must not boot"),
        Err(error) => format!("{error:#}"),
    };
    assert!(refused.contains("rekey-collections"), "{refused}");
    assert!(refused.contains(&format!("default.{NAME}")), "{refused}");

    // The re-key moves it.
    let moved = proximadb::services::collection::catalog_rekey::rekey_collection_catalog(
        &config(&tmp),
        false,
    )
    .await?;
    assert_eq!(moved, planned);

    // The server boots, and acme reads its own collection, same id.
    let (mut db, port) = boot(config(&tmp)).await?;
    let (status, body) = call(
        port,
        reqwest::Method::GET,
        &format!("/api/v2/collections/{NAME}"),
        None,
    )
    .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["collection_id"].as_str(), Some(id.as_str()));
    let (status, body) = call(
        port,
        reqwest::Method::GET,
        &format!("/api/v2/collections/{NAME}/records/before-move?include_vector=true"),
        None,
    )
    .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["id"], "before-move");
    assert_eq!(body["vector"], vector);
    db.shutdown().await?;
    Ok(())
}
