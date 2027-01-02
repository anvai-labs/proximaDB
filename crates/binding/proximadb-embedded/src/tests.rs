#[cfg(test)]
mod tests {
    use crate::*;
    use std::collections::HashMap;

    // ========================================================================
    // StorageLocationConfig Tests
    // ========================================================================

    #[test]
    fn test_storage_location_url_conversion() {
        let loc = StorageLocationConfig::new("/nvme1/proximadb");
        assert_eq!(loc.to_url(), "file:///nvme1/proximadb");

        let loc = StorageLocationConfig::new("file:///already/url");
        assert_eq!(loc.to_url(), "file:///already/url");

        let loc = StorageLocationConfig::new("relative/path");
        assert!(loc.to_url().starts_with("file://"));
        assert!(loc.to_url().contains("relative/path"));
    }

    #[test]
    fn explicit_storage_uris_preserve_backend_and_object_identity() {
        for uri in [
            "s3://bucket/prefix//collection/",
            "az://account/container/collection",
            "gs://bucket/collection",
            "file:///disk/collection",
            "unknown://authority/key",
        ] {
            let mut config = EmbeddedConfig::default();
            config.storage_locations = vec![StorageLocationConfig::new(uri)];
            config.metadata_path = uri.to_string();
            let converted = EmbeddedProximaDB::to_storage_config(&config).expect("convert config");
            assert_eq!(converted.storage_locations[0].url, uri);
            assert_eq!(converted.metadata_url, uri);
        }
    }

    #[test]
    fn embedded_wal_sync_modes_reach_canonical_engine_config() {
        use proximadb::storage::persistence::write_ahead_log::config::SyncMode;
        for (mode, expected) in [
            ("immediate", SyncMode::PerBatch),
            ("batch", SyncMode::PerBatch),
            ("PerBatch", SyncMode::PerBatch),
            ("always", SyncMode::PerBatch),
            ("async", SyncMode::Periodic),
            ("Periodic", SyncMode::Periodic),
            ("None", SyncMode::Never),
        ] {
            let config = EmbeddedConfig {
                wal_sync_mode: mode.to_string(),
                ..EmbeddedConfig::default()
            };
            let converted = EmbeddedProximaDB::to_storage_config(&config).expect("valid sync mode");
            assert_eq!(
                converted
                    .wal_config
                    .to_engine_config()
                    .performance
                    .sync_mode,
                expected
            );
        }
    }

    #[test]
    fn invalid_embedded_config_is_rejected_before_ownership_side_effects() {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let root = temp_dir.path().join("must-not-be-created");
        let local = EmbeddedConfig::for_low_memory(root.to_string_lossy().as_ref());
        let mut invalid_sync = local.clone();
        invalid_sync.wal_sync_mode = "typo".to_string();
        let error = EmbeddedProximaDB::new(invalid_sync)
            .err()
            .expect("invalid sync mode");
        assert_eq!(
            error
                .downcast_ref::<std::io::Error>()
                .expect("I/O error")
                .kind(),
            std::io::ErrorKind::InvalidInput
        );
        assert!(!root.exists());

        for uri in [
            "s3://bucket/data",
            "az://account/container",
            "unknown://backend/key",
        ] {
            for remote_metadata in [false, true] {
                let mut config = local.clone();
                if remote_metadata {
                    config.metadata_path = uri.to_string();
                } else {
                    config
                        .storage_locations
                        .push(StorageLocationConfig::new(uri));
                }
                let error = EmbeddedProximaDB::new(config)
                    .err()
                    .expect("unsupported remote bootstrap");
                assert_eq!(
                    error
                        .downcast_ref::<std::io::Error>()
                        .expect("I/O error")
                        .kind(),
                    std::io::ErrorKind::Unsupported
                );
                assert!(
                    !root.exists(),
                    "invalid remote config must not acquire local ownership"
                );
            }
        }
    }

    #[test]
    fn test_storage_location_builder() {
        let loc = StorageLocationConfig::new("/data")
            .with_weight(2)
            .with_tag("hot");

        assert_eq!(loc.weight, 2);
        assert!(loc.tags.contains(&"hot".to_string()));
    }

    #[test]
    fn test_storage_location_default_values() {
        let loc = StorageLocationConfig::new("/data");
        assert_eq!(loc.path, "/data");
        assert_eq!(loc.weight, 1);
        assert!(loc.tags.is_empty());
    }

    #[test]
    fn test_storage_location_multiple_tags() {
        let loc = StorageLocationConfig::new("/fast-storage")
            .with_tag("hot")
            .with_tag("nvme")
            .with_tag("primary");

        assert_eq!(loc.tags.len(), 3);
        assert!(loc.tags.contains(&"hot".to_string()));
        assert!(loc.tags.contains(&"nvme".to_string()));
        assert!(loc.tags.contains(&"primary".to_string()));
    }

    #[test]
    fn test_storage_location_high_weight() {
        let loc = StorageLocationConfig::new("/high-capacity").with_weight(10);
        assert_eq!(loc.weight, 10);
    }

    // ========================================================================
    // EmbeddedConfig Tests
    // ========================================================================

    #[test]
    fn test_embedded_config_default() {
        let config = EmbeddedConfig::default();
        assert_eq!(config.cache_size_mb, 512);
        assert_eq!(config.default_engine, "sst");
        assert!(config.enable_wal);
        assert_eq!(config.wal_sync_mode, "batch");
        assert_eq!(config.block_prune_mode, "sqrt");
        assert!(config.enable_rl_planner);
        assert!(config.rl_policy_path.is_none());
        assert_eq!(config.access_mode, AccessMode::Exclusive);
        assert!(config.node_id.is_none());
    }

    #[test]
    fn test_embedded_config_storage_locations_default() {
        let config = EmbeddedConfig::default();
        assert_eq!(config.storage_locations.len(), 1);
        assert_eq!(config.storage_locations[0].path, "./data");
        assert_eq!(config.storage_locations[0].weight, 1);
    }

    #[test]
    fn explicit_close_releases_ownership_before_rust_drop() {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let config = EmbeddedConfig::for_low_memory(temp_dir.path().to_string_lossy().as_ref());
        let db = EmbeddedProximaDB::new(config.clone()).expect("first open");

        let started = std::time::Instant::now();
        let conflict = EmbeddedProximaDB::new(config.clone());
        assert!(conflict.is_err(), "second exclusive open must fail");
        assert!(
            started.elapsed() < std::time::Duration::from_secs(1),
            "ownership conflict must fail immediately"
        );

        assert!(db.close().is_empty());
        assert!(db.close().is_empty());
        assert!(!db.can_write(), "closed handle must be write-fenced");

        let reopened = EmbeddedProximaDB::new(config)
            .expect("close must release ownership before the old handle is dropped");
        assert!(reopened.close().is_empty());
    }

    #[test]
    fn flush_and_close_materializes_vectors_before_releasing_ownership() {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let config = EmbeddedConfig::for_low_memory(temp_dir.path().to_string_lossy().as_ref());
        let mut db = EmbeddedProximaDB::new(config.clone()).expect("open");
        db.create_collection("finish_col", 4, None)
            .expect("create collection");
        db.insert(
            "finish_col",
            vec!["v1".to_string()],
            vec![vec![0.1, 0.2, 0.3, 0.4]],
            None,
        )
        .expect("insert");
        db.flush_and_close().expect("flush and close");
        assert!(!db.can_write());
        assert!(
            walkdir_files(temp_dir.path())
                .iter()
                .any(|path| path.extension().and_then(|e| e.to_str()) == Some("pax")),
            "successful finish must materialize a PAX segment"
        );
        let reopened = EmbeddedProximaDB::new(config).expect("ownership released");
        assert!(
            reopened
                .get_vector("finish_col", "v1")
                .expect("read materialized vector")
                .is_some()
        );
        assert!(reopened.close().is_empty());
    }

    #[test]
    fn flush_and_close_failure_retains_open_handle_and_ownership() {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let config = EmbeddedConfig::for_low_memory(temp_dir.path().to_string_lossy().as_ref());
        let mut db = EmbeddedProximaDB::new(config.clone()).expect("open");
        db.create_collection("retry_col", 4, None).expect("create");
        db.insert(
            "retry_col",
            vec!["first".to_string()],
            vec![vec![0.1; 4]],
            None,
        )
        .expect("first insert");
        db.flush().expect("first materialization");
        let data_dir = walkdir_files(temp_dir.path())
            .into_iter()
            .find(|path| path.extension().and_then(|e| e.to_str()) == Some("pax"))
            .and_then(|path| path.parent().map(std::path::Path::to_path_buf))
            .expect("materialized data directory");
        db.insert(
            "retry_col",
            vec!["second".to_string()],
            vec![vec![0.2; 4]],
            None,
        )
        .expect("second insert");
        // Replace the real destination directory with a file so publication
        // fails with an I/O error; preserve the prior segment for retry.
        let backup = data_dir.with_extension("held-for-retry");
        std::fs::rename(&data_dir, &backup).expect("hold prior data");
        std::fs::write(&data_dir, b"block materialization").expect("inject I/O failure");
        db.flush_and_close().expect_err("materialization must fail");
        assert!(!db.closed.load(std::sync::atomic::Ordering::SeqCst));
        assert!(db.can_write(), "flush failure must retain write authority");
        assert!(
            EmbeddedProximaDB::new(config.clone()).is_err(),
            "failed flush must retain ownership"
        );
        std::fs::remove_file(&data_dir).expect("remove injected failure");
        std::fs::rename(&backup, &data_dir).expect("restore prior data");
        db.flush_and_close()
            .expect("retry after restoring destination");
        let reopened = EmbeddedProximaDB::new(config).expect("reopen after retry");
        for id in ["first", "second"] {
            assert!(
                reopened
                    .get_vector("retry_col", id)
                    .expect("read durable vector")
                    .is_some(),
                "retry must preserve both prior and failed-flush writes"
            );
        }
        assert!(reopened.close().is_empty());
    }

    #[test]
    fn overlapping_secondary_storage_root_is_rejected() {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let shared = temp_dir.path().join("shared");
        let mut first = EmbeddedConfig::for_low_memory(
            temp_dir.path().join("first").to_string_lossy().as_ref(),
        );
        first.storage_locations.push(StorageLocationConfig::new(
            shared.to_string_lossy().as_ref(),
        ));
        let mut second = EmbeddedConfig::for_low_memory(
            temp_dir.path().join("second").to_string_lossy().as_ref(),
        );
        second.storage_locations.push(StorageLocationConfig::new(
            shared.to_string_lossy().as_ref(),
        ));

        let db = EmbeddedProximaDB::new(first).expect("first owner");
        let conflict = EmbeddedProximaDB::new(second);
        assert!(
            conflict.is_err(),
            "different primary roots must still conflict on a shared secondary root"
        );
        assert!(db.close().is_empty());
    }

    #[test]
    fn test_embedded_execute_sql_lowers_agentic_ddl_to_catalog() {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let config = EmbeddedConfig::for_low_memory(temp_dir.path().to_string_lossy().as_ref());
        let db = EmbeddedProximaDB::new(config).expect("create embedded db");

        let result = db
            .execute_sql(
                "CREATE TABLE IF NOT EXISTS \"agent_store\" (
                    \"record_id\" TEXT NOT NULL,
                    \"tenant_id\" TEXT NOT NULL,
                    \"payload\" JSONB NOT NULL DEFAULT '{}'::jsonb,
                    \"embedding\" VECTOR(64),
                    PRIMARY KEY (\"record_id\")
                ) WITH (
                    storage_engine = 'SST',
                    layout = 'hybrid',
                    xcatalog_namespace = 'agentic.embedded',
                    schema_kind = 'agentic_mixed'
                );",
                None,
                None,
            )
            .expect("execute create table ddl");

        assert_eq!(result.row_count, 1);
        assert_eq!(result.rows[0]["success"], serde_json::json!(true));

        db.execute_sql(
            "CREATE INDEX idx_agent_payload ON agent_store USING GIN (payload);",
            None,
            None,
        )
        .expect("execute gin index ddl");
        db.execute_sql(
            "CREATE INDEX idx_agent_embedding ON agent_store USING HNSW (embedding);",
            None,
            None,
        )
        .expect("execute hnsw index ddl");

        let (catalog, table_id) = db
            .runtime
            .block_on(db.catalog_manager.resolve_table("agent_store"))
            .expect("resolve agent_store");
        let schema = db
            .runtime
            .block_on(catalog.get_table(&table_id))
            .expect("catalog schema");

        assert_eq!(schema.primary_key, vec!["record_id".to_string()]);
        assert_eq!(
            schema
                .properties
                .get("xcatalog_namespace")
                .map(String::as_str),
            Some("agentic.embedded")
        );
        assert_eq!(
            schema.properties.get("schema_kind").map(String::as_str),
            Some("agentic_mixed")
        );
        assert_eq!(
            schema
                .columns
                .iter()
                .find(|column| column.name == "embedding")
                .and_then(|column| column.properties.get("dimension"))
                .map(String::as_str),
            Some("64")
        );

        let indexes = db
            .runtime
            .block_on(catalog.list_indexes(&table_id))
            .expect("catalog indexes");
        assert!(
            indexes
                .iter()
                .any(|index| index.index_type == proximadb::catalog::CatalogIndexType::Gin)
        );
        assert!(
            indexes
                .iter()
                .any(|index| index.index_type == proximadb::catalog::CatalogIndexType::Hnsw)
        );

        let tables = db
            .execute_sql(
                "SELECT * FROM xcatalog.tables WHERE table_name = 'agent_store';",
                None,
                None,
            )
            .expect("query xcatalog tables");
        assert_eq!(tables.row_count, 1);
        assert_eq!(
            tables.rows[0]["table_name"],
            serde_json::json!("agent_store")
        );
        assert_eq!(
            tables.rows[0]["schema_kind"],
            serde_json::json!("agentic_mixed")
        );
        assert_eq!(tables.rows[0]["storage_engine"], serde_json::json!("SST"));
        assert_eq!(
            tables.rows[0]["xcatalog_namespace"],
            serde_json::json!("agentic.embedded")
        );

        let columns = db
            .execute_sql(
                "SELECT * FROM xcatalog.columns WHERE table_name = 'agent_store';",
                None,
                None,
            )
            .expect("query xcatalog columns");
        assert!(columns.rows.iter().any(|row| {
            row["column_name"] == serde_json::json!("payload")
                && row["data_type"] == serde_json::json!("jsonb")
        }));
        assert!(columns.rows.iter().any(|row| {
            row["column_name"] == serde_json::json!("embedding")
                && row["data_type"] == serde_json::json!("vector")
                && row["vector_dimension"] == serde_json::json!("64")
        }));

        let index_rows = db
            .execute_sql(
                "SELECT * FROM xcatalog.indexes WHERE table_name = 'agent_store';",
                None,
                None,
            )
            .expect("query xcatalog indexes");
        assert!(index_rows.rows.iter().any(|row| {
            row["index_name"] == serde_json::json!("idx_agent_payload")
                && row["index_type"] == serde_json::json!("gin")
        }));
        assert!(index_rows.rows.iter().any(|row| {
            row["index_name"] == serde_json::json!("idx_agent_embedding")
                && row["index_type"] == serde_json::json!("hnsw")
        }));

        let insert = db
            .execute_sql(
                "INSERT INTO agent_store (
                    record_id,
                    tenant_id,
                    payload,
                    embedding
                ) VALUES (
                    'record-1',
                    'tenant-1',
                    '{\"kind\":\"memory\",\"score\":7}'::jsonb,
                    '[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8,
                      0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6,
                      1.7, 1.8, 1.9, 2.0, 2.1, 2.2, 2.3, 2.4,
                      2.5, 2.6, 2.7, 2.8, 2.9, 3.0, 3.1, 3.2,
                      3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 4.0,
                      4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8,
                      4.9, 5.0, 5.1, 5.2, 5.3, 5.4, 5.5, 5.6,
                      5.7, 5.8, 5.9, 6.0, 6.1, 6.2, 6.3, 6.4]'
                );",
                None,
                None,
            )
            .expect("insert canonical mixed record through DML");
        assert_eq!(insert.row_count, 1);
        assert_eq!(insert.rows[0]["success"], serde_json::json!(true));
        assert_eq!(insert.rows[0]["rows_affected"], serde_json::json!(1));
        assert_eq!(
            insert.rows[0]["inserted_ids"],
            serde_json::json!(["record-1"])
        );

        let update = db
            .execute_sql(
                "UPDATE agent_store
                 SET payload = '{\"kind\":\"updated\",\"score\":9}'::jsonb,
                     embedding = '[9.9, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8,
                       0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6,
                       1.7, 1.8, 1.9, 2.0, 2.1, 2.2, 2.3, 2.4,
                       2.5, 2.6, 2.7, 2.8, 2.9, 3.0, 3.1, 3.2,
                       3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 4.0,
                       4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8,
                       4.9, 5.0, 5.1, 5.2, 5.3, 5.4, 5.5, 5.6,
                       5.7, 5.8, 5.9, 6.0, 6.1, 6.2, 6.3, 6.4]'
                 WHERE record_id = 'record-1';",
                None,
                None,
            )
            .expect("update canonical mixed record through DML");
        assert_eq!(update.row_count, 1);
        assert_eq!(update.rows[0]["success"], serde_json::json!(true));
        assert_eq!(update.rows[0]["rows_affected"], serde_json::json!(1));

        let updated_record = db
            .get_vector("agent_store", "record-1")
            .expect("get updated record")
            .expect("updated record should exist");
        let updated_vec = updated_record
            .embeddings
            .first()
            .map(|e| e.as_fp32_slice())
            .unwrap_or(&[]);
        assert_eq!(updated_vec.len(), 64);
        assert!((updated_vec[0] - 9.9).abs() < 0.001);

        let default_insert = db
            .execute_sql(
                "INSERT INTO agent_store (
                    record_id,
                    tenant_id,
                    embedding
                ) VALUES (
                    'record-2',
                    'tenant-1',
                    '[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8,
                      0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6,
                      1.7, 1.8, 1.9, 2.0, 2.1, 2.2, 2.3, 2.4,
                      2.5, 2.6, 2.7, 2.8, 2.9, 3.0, 3.1, 3.2,
                      3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 4.0,
                      4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8,
                      4.9, 5.0, 5.1, 5.2, 5.3, 5.4, 5.5, 5.6,
                      5.7, 5.8, 5.9, 6.0, 6.1, 6.2, 6.3, 6.4]'
                );",
                None,
                None,
            )
            .expect("insert mixed record with catalog JSONB default");
        assert_eq!(default_insert.row_count, 1);
        assert_eq!(default_insert.rows[0]["success"], serde_json::json!(true));
        assert_eq!(
            default_insert.rows[0]["inserted_ids"],
            serde_json::json!(["record-2"])
        );

        let delete = db
            .execute_sql(
                "DELETE FROM agent_store WHERE record_id = 'record-2';",
                None,
                None,
            )
            .expect("delete canonical mixed record through DML");
        assert_eq!(delete.row_count, 1);
        assert_eq!(delete.rows[0]["success"], serde_json::json!(true));
        assert_eq!(delete.rows[0]["rows_affected"], serde_json::json!(1));
    }

    #[test]
    fn test_embedded_config_for_benchmarks() {
        let config = EmbeddedConfig::for_benchmarks("/tmp/bench");
        assert_eq!(config.cache_size_mb, 1024);
        assert_eq!(config.default_engine, "sst");
        assert!(config.enable_wal);
        assert_eq!(config.wal_sync_mode, "batch");
        assert!(config.enable_rl_planner);
        assert_eq!(config.storage_locations[0].path, "/tmp/bench");
        assert!(
            config.storage_locations[0]
                .tags
                .contains(&"benchmark".to_string())
        );
    }

    #[test]
    fn test_embedded_config_for_low_memory() {
        let config = EmbeddedConfig::for_low_memory("/tmp/lowmem");
        assert_eq!(config.cache_size_mb, 128);
        assert!(!config.enable_rl_planner);
        assert_eq!(config.storage_locations[0].path, "/tmp/lowmem");
    }

    #[test]
    fn test_embedded_config_with_access_mode() {
        let config = EmbeddedConfig::default().with_access_mode(AccessMode::SharedRead);
        assert_eq!(config.access_mode, AccessMode::SharedRead);
    }

    #[test]
    fn test_embedded_config_with_node_id() {
        let config = EmbeddedConfig::default().with_node_id("node-123");
        assert_eq!(config.node_id, Some("node-123".to_string()));
    }

    #[test]
    fn test_embedded_config_chained_builders() {
        let config = EmbeddedConfig::default()
            .with_access_mode(AccessMode::LeaderFollower)
            .with_node_id("leader-node");
        assert_eq!(config.access_mode, AccessMode::LeaderFollower);
        assert_eq!(config.node_id, Some("leader-node".to_string()));
    }

    #[test]
    fn test_collection_engine_name_uses_storage_engine_strings() {
        assert_eq!(
            collection_engine_name(Some(
                proximadb::proto::proximadb_v1::StorageEngine::Tst as i32
            )),
            "tst"
        );
        assert_eq!(
            collection_engine_name(Some(
                proximadb::proto::proximadb_v1::StorageEngine::Sst as i32
            )),
            "sst"
        );
    }

    // ========================================================================
    // GraphNode Tests
    // ========================================================================

    #[test]
    fn test_graph_node_creation() {
        let node = GraphNode::new("node_1");
        assert_eq!(node.id, "node_1");
        assert!(node.labels.is_empty());
        assert!(node.properties.is_empty());
    }

    #[test]
    fn test_graph_node_with_label() {
        let node = GraphNode::new("user_1").with_label("Person");
        assert_eq!(node.labels.len(), 1);
        assert!(node.labels.contains(&"Person".to_string()));
    }

    #[test]
    fn test_graph_node_multiple_labels() {
        let node = GraphNode::new("entity_1")
            .with_label("Person")
            .with_label("Employee")
            .with_label("Manager");
        assert_eq!(node.labels.len(), 3);
        assert!(node.labels.contains(&"Person".to_string()));
        assert!(node.labels.contains(&"Employee".to_string()));
        assert!(node.labels.contains(&"Manager".to_string()));
    }

    #[test]
    fn test_graph_node_with_property() {
        use proximadb::graph::model::PropertyValue;
        let node = GraphNode::new("user_1").with_property("name", "Alice");
        assert_eq!(
            node.properties.get("name"),
            Some(&PropertyValue::from("Alice"))
        );
    }

    #[test]
    fn test_graph_node_multiple_properties() {
        use proximadb::graph::model::PropertyValue;
        // `age` is an i64 now — the typed boundary (#1698) is the point:
        // it must NOT come back as "30".
        let node = GraphNode::new("user_1")
            .with_property("name", "Alice")
            .with_property("email", "alice@example.com")
            .with_property("age", 30i64);
        assert_eq!(node.properties.len(), 3);
        assert_eq!(
            node.properties.get("name"),
            Some(&PropertyValue::from("Alice"))
        );
        assert_eq!(
            node.properties.get("email"),
            Some(&PropertyValue::from("alice@example.com"))
        );
        assert_eq!(
            node.properties.get("age"),
            Some(&PropertyValue::from(30i64))
        );
    }

    #[test]
    fn test_graph_node_builder_chain() {
        let node = GraphNode::new("func_main")
            .with_label("function")
            .with_label("public")
            .with_property("name", "main")
            .with_property("file", "main.rs")
            .with_property("line", 10i64);

        assert_eq!(node.id, "func_main");
        assert_eq!(node.labels.len(), 2);
        assert_eq!(node.properties.len(), 3);
    }

    #[test]
    fn test_graph_node_to_proto() {
        let node = GraphNode::new("test_node")
            .with_label("TestLabel")
            .with_property("key", "value");

        let proto = node.to_proto();
        assert_eq!(proto.id, "test_node");
        assert!(proto.labels.contains(&"TestLabel".to_string()));
        assert!(proto.properties.contains_key("key"));
    }

    #[test]
    fn test_graph_node_clone() {
        let node = GraphNode::new("original")
            .with_label("Label")
            .with_property("prop", "value");

        let cloned = node.clone();
        assert_eq!(cloned.id, node.id);
        assert_eq!(cloned.labels, node.labels);
        assert_eq!(cloned.properties, node.properties);
    }

    // ========================================================================
    // GraphEdge Tests
    // ========================================================================

    #[test]
    fn test_graph_edge_creation() {
        let edge = GraphEdge::new("node_a", "node_b", "KNOWS");
        assert_eq!(edge.from_node_id, "node_a");
        assert_eq!(edge.to_node_id, "node_b");
        assert_eq!(edge.edge_type, "KNOWS");
        assert!(edge.id.is_none());
        assert!(edge.weight.is_none());
        assert!(edge.properties.is_empty());
    }

    #[test]
    fn test_graph_edge_with_id() {
        let edge = GraphEdge::new("a", "b", "REL").with_id("edge_123");
        assert_eq!(edge.id, Some("edge_123".to_string()));
    }

    #[test]
    fn test_graph_edge_with_weight() {
        let edge = GraphEdge::new("a", "b", "WEIGHTED").with_weight(0.75);
        assert_eq!(edge.weight, Some(0.75));
    }

    #[test]
    fn test_graph_edge_with_property() {
        let edge = GraphEdge::new("a", "b", "RELATIONSHIP").with_property("since", "2024");
        assert_eq!(
            edge.properties.get("since"),
            Some(&proximadb::graph::model::PropertyValue::from("2024"))
        );
    }

    #[test]
    fn test_graph_edge_builder_chain() {
        let edge = GraphEdge::new("user_1", "user_2", "FOLLOWS")
            .with_id("follow_edge")
            .with_weight(1.0)
            .with_property("timestamp", "2024-01-01")
            .with_property("source", "web");

        assert_eq!(edge.from_node_id, "user_1");
        assert_eq!(edge.to_node_id, "user_2");
        assert_eq!(edge.edge_type, "FOLLOWS");
        assert_eq!(edge.id, Some("follow_edge".to_string()));
        assert_eq!(edge.weight, Some(1.0));
        assert_eq!(edge.properties.len(), 2);
    }

    #[test]
    fn test_graph_edge_generated_id() {
        let edge = GraphEdge::new("a", "b", "TYPE");
        // Test the generated_id method indirectly via to_proto
        let proto = edge.to_proto();
        assert_eq!(proto.id, "a->b:TYPE");
    }

    #[test]
    fn test_graph_edge_to_proto() {
        let edge = GraphEdge::new("from", "to", "REL")
            .with_weight(0.5)
            .with_property("key", "value");

        let proto = edge.to_proto();
        assert_eq!(proto.from_node_id, "from");
        assert_eq!(proto.to_node_id, "to");
        assert_eq!(proto.edge_type, "REL");
        assert_eq!(proto.weight, Some(0.5));
    }

    #[test]
    fn test_graph_edge_clone() {
        let edge = GraphEdge::new("a", "b", "TYPE")
            .with_weight(0.8)
            .with_property("key", "value");

        let cloned = edge.clone();
        assert_eq!(cloned.from_node_id, edge.from_node_id);
        assert_eq!(cloned.to_node_id, edge.to_node_id);
        assert_eq!(cloned.edge_type, edge.edge_type);
        assert_eq!(cloned.weight, edge.weight);
    }

    // ========================================================================
    // SearchResult Tests
    // ========================================================================

    #[test]
    fn test_search_result_creation() {
        let mut metadata = HashMap::new();
        metadata.insert("category".to_string(), "technology".to_string());

        let result = SearchResult {
            id: "vec_123".to_string(),
            score: 0.95,
            metadata,
        };

        assert_eq!(result.id, "vec_123");
        assert!((result.score - 0.95).abs() < f32::EPSILON);
        assert_eq!(
            result.metadata.get("category"),
            Some(&"technology".to_string())
        );
    }

    #[test]
    fn test_search_result_empty_metadata() {
        let result = SearchResult {
            id: "id".to_string(),
            score: 0.5,
            metadata: HashMap::new(),
        };
        assert!(result.metadata.is_empty());
    }

    #[test]
    fn test_search_result_clone() {
        let mut metadata = HashMap::new();
        metadata.insert("key".to_string(), "value".to_string());

        let result = SearchResult {
            id: "original".to_string(),
            score: 0.75,
            metadata,
        };

        let cloned = result.clone();
        assert_eq!(cloned.id, result.id);
        assert_eq!(cloned.score, result.score);
        assert_eq!(cloned.metadata, result.metadata);
    }

    // ========================================================================
    // CollectionInfo Tests
    // ========================================================================

    #[test]
    fn test_collection_info_creation() {
        let info = CollectionInfo {
            name: "my_collection".to_string(),
            dimension: 768,
            vector_count: 10000,
            engine: "sst".to_string(),
            disk_usage_bytes: 1024 * 1024 * 100,
        };

        assert_eq!(info.name, "my_collection");
        assert_eq!(info.dimension, 768);
        assert_eq!(info.vector_count, 10000);
        assert_eq!(info.engine, "sst");
        assert_eq!(info.disk_usage_bytes, 104857600);
    }

    #[test]
    fn test_collection_info_clone() {
        let info = CollectionInfo {
            name: "test".to_string(),
            dimension: 256,
            vector_count: 500,
            engine: "helix".to_string(),
            disk_usage_bytes: 1000,
        };

        let cloned = info.clone();
        assert_eq!(cloned.name, info.name);
        assert_eq!(cloned.dimension, info.dimension);
    }

    // ========================================================================
    // StorageStats Tests
    // ========================================================================

    #[test]
    fn test_storage_stats_creation() {
        let stats = StorageStats {
            total_vectors: 50000,
            total_collections: 5,
            disk_usage_bytes: 1024 * 1024 * 500,
            cache_hit_rate: 0.85,
        };

        assert_eq!(stats.total_vectors, 50000);
        assert_eq!(stats.total_collections, 5);
        assert!((stats.cache_hit_rate - 0.85).abs() < f64::EPSILON);
    }

    #[test]
    fn test_storage_stats_empty() {
        let stats = StorageStats {
            total_vectors: 0,
            total_collections: 0,
            disk_usage_bytes: 0,
            cache_hit_rate: 0.0,
        };

        assert_eq!(stats.total_vectors, 0);
        assert_eq!(stats.total_collections, 0);
    }

    #[test]
    fn test_storage_stats_clone() {
        let stats = StorageStats {
            total_vectors: 1000,
            total_collections: 2,
            disk_usage_bytes: 5000,
            cache_hit_rate: 0.9,
        };

        let cloned = stats.clone();
        assert_eq!(cloned.total_vectors, stats.total_vectors);
        assert_eq!(cloned.cache_hit_rate, stats.cache_hit_rate);
    }

    // ========================================================================
    // GraphStats Tests
    // ========================================================================

    #[test]
    fn test_graph_stats_creation() {
        let stats = GraphStats {
            total_nodes: 1000,
            total_edges: 5000,
        };

        assert_eq!(stats.total_nodes, 1000);
        assert_eq!(stats.total_edges, 5000);
    }

    #[test]
    fn test_graph_stats_empty() {
        let stats = GraphStats {
            total_nodes: 0,
            total_edges: 0,
        };

        assert_eq!(stats.total_nodes, 0);
        assert_eq!(stats.total_edges, 0);
    }

    #[test]
    fn test_graph_stats_clone() {
        let stats = GraphStats {
            total_nodes: 100,
            total_edges: 500,
        };

        let cloned = stats.clone();
        assert_eq!(cloned.total_nodes, stats.total_nodes);
        assert_eq!(cloned.total_edges, stats.total_edges);
    }

    // ========================================================================
    // AccessMode Tests (from coordination module, but used in EmbeddedConfig)
    // ========================================================================

    #[test]
    fn test_access_mode_equality() {
        assert_eq!(AccessMode::Exclusive, AccessMode::Exclusive);
        assert_eq!(AccessMode::SharedRead, AccessMode::SharedRead);
        assert_eq!(AccessMode::LeaderFollower, AccessMode::LeaderFollower);
        assert_ne!(AccessMode::Exclusive, AccessMode::SharedRead);
    }

    #[test]
    fn test_access_mode_can_write() {
        assert!(AccessMode::Exclusive.can_write());
        assert!(!AccessMode::SharedRead.can_write());
        assert!(AccessMode::LeaderFollower.can_write());
    }

    // ========================================================================
    // CacheStatsSnapshot Tests (internal type)
    // ========================================================================

    #[test]
    fn test_cache_stats_snapshot_creation() {
        let snapshot = CacheStatsSnapshot {
            entries: 1000,
            memory_bytes: 1024 * 1024,
        };

        assert_eq!(snapshot.entries, 1000);
        assert_eq!(snapshot.memory_bytes, 1048576);
    }

    #[test]
    fn test_cache_stats_snapshot_clone() {
        let snapshot = CacheStatsSnapshot {
            entries: 500,
            memory_bytes: 2048,
        };

        let cloned = snapshot.clone();
        assert_eq!(cloned.entries, snapshot.entries);
        assert_eq!(cloned.memory_bytes, snapshot.memory_bytes);
    }

    // ========================================================================
    // Embedded Config Defaults Tests
    // ========================================================================

    #[test]
    fn test_embedded_config_defaults() {
        let config = EmbeddedConfig::default();

        // Core defaults
        assert_eq!(config.metadata_path, "./data/metadata");
        assert_eq!(config.cache_size_mb, 512);
        assert_eq!(config.default_engine, "sst");
        assert!(config.enable_wal);
        assert_eq!(config.wal_sync_mode, "batch");

        // Block pruning defaults
        assert_eq!(config.block_prune_mode, "sqrt");
        assert!((config.block_prune_ratio - 0.2).abs() < f32::EPSILON);
        assert_eq!(config.block_prune_min_keep, 1);
        assert_eq!(config.block_prune_max_keep, 0); // No cap

        // RL planner defaults
        assert!(config.enable_rl_planner);
        assert!(config.rl_policy_path.is_none());

        // Multi-process coordination defaults
        assert_eq!(config.access_mode, AccessMode::Exclusive);
        assert!(config.node_id.is_none());

        // Storage locations default
        assert_eq!(config.storage_locations.len(), 1);
        assert_eq!(config.storage_locations[0].path, "./data");
        assert_eq!(config.storage_locations[0].weight, 1);
        assert!(config.storage_locations[0].tags.is_empty());
    }

    // ========================================================================
    // Embedded Config Builder Tests
    // ========================================================================

    #[test]
    fn test_embedded_config_builder() {
        let config = EmbeddedConfig {
            storage_locations: vec![
                StorageLocationConfig::new("/nvme/data")
                    .with_weight(3)
                    .with_tag("hot"),
                StorageLocationConfig::new("/hdd/data")
                    .with_weight(1)
                    .with_tag("cold"),
            ],
            metadata_path: "/nvme/metadata".to_string(),
            cache_size_mb: 2048,
            default_engine: "nova".to_string(),
            enable_wal: false,
            wal_sync_mode: "immediate".to_string(),
            block_prune_mode: "ratio".to_string(),
            block_prune_ratio: 0.5,
            block_prune_min_keep: 2,
            block_prune_max_keep: 100,
            enable_rl_planner: false,
            rl_policy_path: Some("/custom/rl_policy.json".to_string()),
            access_mode: AccessMode::SharedRead,
            node_id: Some("node-42".to_string()),
            tenant_id: None,
        };

        assert_eq!(config.storage_locations.len(), 2);
        assert_eq!(config.storage_locations[0].weight, 3);
        assert!(
            config.storage_locations[0]
                .tags
                .contains(&"hot".to_string())
        );
        assert_eq!(config.storage_locations[1].weight, 1);
        assert!(
            config.storage_locations[1]
                .tags
                .contains(&"cold".to_string())
        );
        assert_eq!(config.metadata_path, "/nvme/metadata");
        assert_eq!(config.cache_size_mb, 2048);
        assert_eq!(config.default_engine, "nova");
        assert!(!config.enable_wal);
        assert_eq!(config.wal_sync_mode, "immediate");
        assert_eq!(config.block_prune_mode, "ratio");
        assert!((config.block_prune_ratio - 0.5).abs() < f32::EPSILON);
        assert_eq!(config.block_prune_min_keep, 2);
        assert_eq!(config.block_prune_max_keep, 100);
        assert!(!config.enable_rl_planner);
        assert_eq!(
            config.rl_policy_path,
            Some("/custom/rl_policy.json".to_string())
        );
        assert_eq!(config.access_mode, AccessMode::SharedRead);
        assert_eq!(config.node_id, Some("node-42".to_string()));
        assert!(config.tenant_id.is_none());

        // Test chained builder methods
        let config2 = EmbeddedConfig::default()
            .with_access_mode(AccessMode::LeaderFollower)
            .with_node_id("leader-1")
            .with_tenant("tenant-a");
        assert_eq!(config2.access_mode, AccessMode::LeaderFollower);
        assert_eq!(config2.node_id, Some("leader-1".to_string()));
        assert_eq!(config2.tenant_id, Some("tenant-a".to_string()));
    }

    // ========================================================================
    // CollectionInfo Config Creation Tests
    // ========================================================================

    #[test]
    fn test_collection_config_creation() {
        let info = CollectionInfo {
            name: "embeddings".to_string(),
            dimension: 768,
            vector_count: 50000,
            engine: "sst".to_string(),
            disk_usage_bytes: 1024 * 1024 * 100, // 100 MB
        };

        assert_eq!(info.name, "embeddings");
        assert_eq!(info.dimension, 768);
        assert_eq!(info.vector_count, 50000);
        assert_eq!(info.engine, "sst");
        assert_eq!(info.disk_usage_bytes, 104857600);

        // Verify Clone works
        let cloned = info.clone();
        assert_eq!(cloned.name, info.name);
        assert_eq!(cloned.dimension, info.dimension);
        assert_eq!(cloned.vector_count, info.vector_count);
    }

    // ========================================================================
    // SearchResult Defaults Tests
    // ========================================================================

    #[test]
    fn test_search_params_defaults() {
        // Verify SearchResult construction with default-like values
        let result = SearchResult {
            id: "vec_001".to_string(),
            score: 0.0,
            metadata: HashMap::new(),
        };
        assert_eq!(result.id, "vec_001");
        assert!((result.score - 0.0).abs() < f32::EPSILON);
        assert!(result.metadata.is_empty());

        // Verify with populated metadata
        let mut meta = HashMap::new();
        meta.insert("category".to_string(), "test".to_string());
        meta.insert("source".to_string(), "unit_test".to_string());

        let result_with_meta = SearchResult {
            id: "vec_002".to_string(),
            score: 0.95,
            metadata: meta,
        };
        assert_eq!(result_with_meta.metadata.len(), 2);
        assert_eq!(
            result_with_meta.metadata.get("category"),
            Some(&"test".to_string())
        );
    }

    // ========================================================================
    // Embedded Metrics Creation Tests
    // ========================================================================

    #[test]
    fn test_embedded_metrics_creation() {
        let collector = EmbeddedMetricsCollector::new();

        // Take a snapshot with default window
        let metrics = collector.snapshot(RollingWindow::AllTime);

        // All counters should be zero
        assert_eq!(metrics.total_searches, 0);
        assert_eq!(metrics.total_inserts, 0);
        assert_eq!(metrics.total_deletes, 0);
        assert_eq!(metrics.total_flushes, 0);
        assert_eq!(metrics.total_gets, 0);
        assert_eq!(metrics.total_upserts, 0);
        assert_eq!(metrics.total_vectors_inserted, 0);
        assert_eq!(metrics.total_vectors_deleted, 0);
        assert_eq!(metrics.total_bytes_written, 0);
        assert_eq!(metrics.total_bytes_read, 0);
        assert_eq!(metrics.total_errors, 0);

        // Cache stats should be zero
        assert_eq!(metrics.cache_hits, 0);
        assert_eq!(metrics.cache_misses, 0);
        assert_eq!(metrics.cache_entries, 0);
        assert_eq!(metrics.cache_memory_bytes, 0);
        assert_eq!(metrics.cache_evictions, 0);

        // WAL stats should be zero
        assert_eq!(metrics.wal_pending_bytes, 0);
        assert_eq!(metrics.wal_segments_count, 0);

        // Latency stats should have zero count
        assert_eq!(metrics.search_latency.count, 0);
        assert_eq!(metrics.insert_latency.count, 0);
        assert_eq!(metrics.delete_latency.count, 0);

        // Record some operations and verify counters update
        collector.record_search_us(500);
        collector.record_insert_us(200, 10);
        collector.record_error();

        let updated = collector.snapshot(RollingWindow::AllTime);
        assert_eq!(updated.total_searches, 1);
        assert_eq!(updated.total_inserts, 1);
        assert_eq!(updated.total_vectors_inserted, 10);
        assert_eq!(updated.total_errors, 1);
    }

    // ========================================================================
    // Embedded Version Info Tests
    // ========================================================================

    #[test]
    fn test_embedded_version_info() {
        // The crate version is available via env! macro at compile time
        let version = env!("CARGO_PKG_VERSION");

        // Version should be non-empty and follow semver format
        assert!(!version.is_empty());

        let parts: Vec<&str> = version.split('.').collect();
        assert!(
            parts.len() >= 2,
            "Version '{}' should have at least major.minor components",
            version
        );

        // Major version should be parseable as a number
        let major: u32 = parts[0]
            .parse()
            .unwrap_or_else(|_| panic!("Major version '{}' should be numeric", parts[0]));
        // Minor version should be parseable as a number
        let _minor: u32 = parts[1]
            .parse()
            .unwrap_or_else(|_| panic!("Minor version '{}' should be numeric", parts[1]));

        // ProximaDB should be at least v0.x
        assert!(
            major < 100,
            "Major version {} seems unreasonably large",
            major
        );

        // Verify the crate name. Was asserted as "proximadb" — this test moved
        // here in #1021's extraction with the assertion unchanged, so it could
        // never pass in this crate and no CI lane runs these tests (fourth
        // #1021-stranded artifact: wheel config #1675, workflow notes,
        // loopback-guard paths, this).
        let crate_name = env!("CARGO_PKG_NAME");
        assert_eq!(crate_name, "proximadb-embedded");
    }

    // ========================================================================
    // TD-097 (Spark JNI) + TD-099 (cursor) embedded surfaces:
    //   - get_collection_schema
    //   - scan_records (cursor pagination)
    //   - plan_partitions (single-partition fallback)
    // ========================================================================

    /// Helper: spin up a fresh EmbeddedProximaDB on a tempdir. WAL is
    /// explicitly enabled so `insert_proxima_records` writes are
    /// visible to `scan_records` via the canonical WAL/memtable scan.
    fn build_test_db() -> (EmbeddedProximaDB, tempfile::TempDir) {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let mut config = EmbeddedConfig::for_low_memory(temp_dir.path().to_string_lossy().as_ref());
        config.enable_wal = true;
        let db = EmbeddedProximaDB::new(config).expect("create embedded db");
        (db, temp_dir)
    }

    /// Helper: build a minimal ProximaRecord for scan tests. Mirrors
    /// the shape used by the existing fp16/fp32 e2e tests (oid +
    /// local_id + a single dense_vector embedding cell).
    fn make_test_record(oid: &str, updated_at_ns: i64) -> proximadb_records::ProximaRecord {
        proximadb_records::ProximaRecord {
            oid: oid.to_string(),
            local_id: Some(oid.to_string()),
            updated_at_ns,
            embeddings: vec![proximadb_records::EmbeddingCell::new_fp32(
                "test-model",
                "dense_vector",
                4,
                vec![0.1, 0.2, 0.3, 0.4],
            )],
            ..proximadb_records::ProximaRecord::default()
        }
    }

    /// Without its manifest the library writes flushed batches again and gives positions out
    /// twice, so it does not open.
    #[test]
    fn a_manifest_that_cannot_be_read_fails_the_open() {
        use proximadb::storage::persistence::write_ahead_log::manifest::manifest_segment_url;
        let (db, folder) = build_test_db();
        assert!(db.close().is_empty());
        drop(db);

        // A segment that is a folder is listed and cannot be read.
        let root = folder.path().to_string_lossy();
        // The manifest lies in the folder named by the directory's id (TD-WAL-8).
        let id = std::fs::read_to_string(format!("{root}/metadata/manifest-owner.id"))
            .expect("the id of the directory");
        let segment = manifest_segment_url(&format!("{root}/manifest/{}", id.trim()), 1, 1);
        std::fs::create_dir_all(&segment).expect("a folder");
        let config = EmbeddedConfig::for_low_memory(root.as_ref());
        let Err(error) = EmbeddedProximaDB::new(config.clone()) else {
            panic!("the library opened without its manifest");
        };
        let error = error.to_string();
        let name = segment.rsplit('/').next().expect("a name");
        assert!(error.contains(name), "{error}");

        std::fs::remove_dir(&segment).expect("the folder");
        assert!(
            EmbeddedProximaDB::new(config)
                .expect("open")
                .close()
                .is_empty()
        );
    }

    #[test]
    fn direct_embedded_record_write_publishes_content_revision() {
        let (db, _temp_dir) = build_test_db();
        db.create_collection("embedded_revision_col", 4, None)
            .expect("create collection");
        let collection = db
            .runtime
            .block_on(db.collection_port.get_collection(
                "embedded_revision_col",
                Some(proximadb_tenant::DEFAULT_TENANT),
            ))
            .expect("resolve collection")
            .expect("collection exists");
        let before = db.runtime.block_on(
            proximadb::catalog::CorpusVersionRegistry::global()
                .current_content("default", &collection.id),
        );

        db.insert_proxima_records(
            "embedded_revision_col",
            vec![make_test_record("revision-record", 1)],
        )
        .expect("insert record");

        let after = db.runtime.block_on(
            proximadb::catalog::CorpusVersionRegistry::global()
                .current_content("default", &collection.id),
        );
        assert_eq!(after, before + 1);
        assert!(db.close().is_empty());
    }

    #[test]
    fn legacy_direct_and_batch_writes_publish_content_revision() {
        let (db, _temp_dir) = build_test_db();
        db.create_collection("legacy_revision_col", 4, None)
            .expect("create collection");
        let collection = db
            .runtime
            .block_on(db.collection_port.get_collection(
                "legacy_revision_col",
                Some(proximadb_tenant::DEFAULT_TENANT),
            ))
            .expect("resolve collection")
            .expect("collection exists");
        let registry = proximadb::catalog::CorpusVersionRegistry::global();
        let before = db
            .runtime
            .block_on(registry.current_content("default", &collection.id));

        db.runtime
            .block_on(
                db.shared_services
                    .vector_operations_service
                    .insert_vectors_direct(
                        &collection.id,
                        std::sync::Arc::new(vec![make_test_record("direct", 1)]),
                    ),
            )
            .expect("direct write");
        let after_direct = db
            .runtime
            .block_on(registry.current_content("default", &collection.id));
        assert_eq!(after_direct, before + 1);

        db.runtime
            .block_on(
                db.shared_services
                    .vector_operations_service
                    .insert_vectors_via_batch_pipeline(
                        &collection.id,
                        vec![make_test_record("batch", 2)],
                    ),
            )
            .expect("batch-pipeline write");
        let after_batch = db
            .runtime
            .block_on(registry.current_content("default", &collection.id));
        assert_eq!(after_batch, after_direct + 1);
        assert!(db.close().is_empty());
    }

    #[test]
    fn closed_handle_rejects_single_vector_delete() {
        let (db, _temp_dir) = build_test_db();
        db.create_collection("closed_delete_col", 4, None)
            .expect("create collection");
        assert!(db.close().is_empty());

        let error = db
            .delete_vector("closed_delete_col", "record-a")
            .expect_err("closed handle must reject every write API");
        assert!(
            error.to_string().contains("closed"),
            "write fence should identify the closed database: {error}"
        );
    }

    #[test]
    fn test_get_collection_schema_returns_none_for_missing_collection() {
        let (db, _td) = build_test_db();
        let result = db
            .get_collection_schema("does_not_exist")
            .expect("call must not error");
        assert!(result.is_none(), "missing collection ⇒ None");
    }

    #[test]
    fn test_get_collection_schema_returns_named_collection() {
        let (db, _td) = build_test_db();
        db.create_collection("test_col", 4, None)
            .expect("create_collection");
        let schema = db
            .get_collection_schema("test_col")
            .expect("schema call")
            .expect("collection must exist");
        assert_eq!(schema["name"], serde_json::json!("test_col"));
        assert_eq!(schema["dimension"], serde_json::json!(4));
        assert!(
            schema.get("storage_engine").is_some(),
            "schema must expose storage_engine: {schema}"
        );
    }

    #[test]
    fn test_get_collection_schema_surfaces_vector_count() {
        let (db, _td) = build_test_db();
        db.create_collection("counted_col", 4, None)
            .expect("create");
        let schema = db
            .get_collection_schema("counted_col")
            .expect("schema call")
            .expect("collection exists");
        // Even with zero records, vector_count must be a Number (not
        // missing), so downstream consumers can rely on its presence.
        assert!(
            schema["vector_count"].is_number(),
            "vector_count must be present + numeric: {schema}"
        );
    }

    #[test]
    fn test_scan_records_empty_collection_returns_empty_page() {
        let (db, _td) = build_test_db();
        db.create_collection("empty_col", 4, None).expect("create");
        let (records, next_cursor) = db.scan_records("empty_col", None, 100).expect("scan call");
        assert!(records.is_empty(), "empty collection ⇒ no records");
        assert!(next_cursor.is_none(), "empty collection ⇒ no next cursor");
    }

    #[test]
    fn test_scan_records_returns_inserted_records_in_stable_order() {
        let (db, _td) = build_test_db();
        db.create_collection("scan_col", 4, None).expect("create");

        // The server dates the writes, so the client's times do not order the scan.
        let records = vec![
            make_test_record("c", 30),
            make_test_record("a", 10),
            make_test_record("b", 20),
        ];
        db.insert_proxima_records("scan_col", records)
            .expect("insert");

        let (page, next_cursor) = db.scan_records("scan_col", None, 100).expect("scan call");
        let oids: Vec<&str> = page.iter().map(|r| r.oid.as_str()).collect();
        assert_eq!(oids, ["c", "a", "b"], "in the order of the writes");
        assert!(next_cursor.is_none(), "short page ⇒ no next cursor");
    }

    #[test]
    fn test_scan_records_paginates_via_cursor_round_trip() {
        let (db, _td) = build_test_db();
        db.create_collection("paged_col", 4, None).expect("create");
        let records = (0..5)
            .map(|i| make_test_record(&format!("r{i:02}"), 100 + i as i64))
            .collect();
        db.insert_proxima_records("paged_col", records)
            .expect("insert");

        // First page (limit=2).
        let (page1, cursor1) = db.scan_records("paged_col", None, 2).expect("p1");
        assert_eq!(page1.len(), 2);
        let cur = cursor1.expect("full page ⇒ next cursor");

        // Second page resumes from cursor.
        let (page2, cursor2) = db.scan_records("paged_col", Some(cur), 2).expect("p2");
        assert_eq!(page2.len(), 2);
        let cur2 = cursor2.expect("still full page ⇒ next cursor");

        // Third page is short ⇒ no next cursor.
        let (page3, cursor3) = db.scan_records("paged_col", Some(cur2), 2).expect("p3");
        assert_eq!(page3.len(), 1, "5 total - 4 returned = 1 remaining");
        assert!(cursor3.is_none(), "short page ⇒ no next cursor");

        // Round-trip: union of (page1, page2, page3) covers all 5
        // records exactly once.
        let mut all_oids: Vec<String> = page1
            .iter()
            .chain(page2.iter())
            .chain(page3.iter())
            .map(|r| r.oid.clone())
            .collect();
        all_oids.sort();
        all_oids.dedup();
        assert_eq!(all_oids.len(), 5, "exactly 5 distinct oids: {all_oids:?}");
    }

    #[test]
    fn scan_cursor_rejects_collection_mutation_between_pages() {
        let (db, _td) = build_test_db();
        db.create_collection("mutable_scan_col", 4, None)
            .expect("create");
        let records = (0..3)
            .map(|i| make_test_record(&format!("r{i:02}"), 100 + i as i64))
            .collect();
        db.insert_proxima_records("mutable_scan_col", records)
            .expect("initial insert");

        let (_, cursor) = db
            .scan_records("mutable_scan_col", None, 2)
            .expect("first page");
        db.insert_proxima_records("mutable_scan_col", vec![make_test_record("r99", 999)])
            .expect("mutating insert");

        let error = db
            .scan_records("mutable_scan_col", cursor, 2)
            .expect_err("a cursor must be fenced after collection content changes");
        assert!(
            error.to_string().contains("changed"),
            "revision error should tell callers to restart: {error}"
        );
        assert!(db.close().is_empty());
    }

    #[test]
    fn scan_cursor_rejects_previous_embedded_incarnation() {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let config = EmbeddedConfig::for_low_memory(temp_dir.path().to_string_lossy().as_ref());
        let db = EmbeddedProximaDB::new(config.clone()).expect("first open");
        db.create_collection("restart_scan_col", 4, None)
            .expect("create");
        let records = (0..3)
            .map(|i| make_test_record(&format!("r{i:02}"), 100 + i as i64))
            .collect();
        db.insert_proxima_records("restart_scan_col", records)
            .expect("insert");
        let (_, cursor) = db
            .scan_records("restart_scan_col", None, 2)
            .expect("first page");
        assert!(db.close().is_empty());

        let reopened = EmbeddedProximaDB::new(config).expect("reopen");
        let error = reopened
            .scan_records("restart_scan_col", cursor, 2)
            .expect_err("cursor from a prior embedded incarnation must be rejected");
        assert!(
            error.to_string().contains("incarnation"),
            "restart fence should be explicit: {error}"
        );
        assert!(reopened.close().is_empty());
    }

    /// `close` does not give the folder up while a flush the size trigger started runs; at
    /// its bound it says which collections are flushing and stays open (TD-EMB-5).
    #[test]
    fn close_waits_for_a_flush_in_flight_and_keeps_the_folder_past_its_bound() {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let config = EmbeddedConfig::for_low_memory(temp_dir.path().to_string_lossy().as_ref());
        let db = EmbeddedProximaDB::new(config.clone()).expect("open");
        db.create_collection("flush_on_close_col", 4, None)
            .expect("create");
        let records = (0..3)
            .map(|i| make_test_record(&format!("r{i:02}"), 100 + i as i64))
            .collect();
        db.insert_proxima_records("flush_on_close_col", records)
            .expect("insert");
        let flush = db.wal_context.inline_flush_started("flushing");

        let running = db.close_within(std::time::Duration::from_millis(300));
        assert_eq!(running, ["flushing"], "the folder was given up");

        std::thread::scope(|scope| {
            let closing = scope.spawn(|| db.close());
            std::thread::sleep(std::time::Duration::from_millis(500));
            assert!(!closing.is_finished(), "close returned during a flush");
            drop(flush);
            assert!(closing.join().expect("close").is_empty());
        });

        let reopened = EmbeddedProximaDB::new(config).expect("reopen");
        let rows = reopened
            .scan_records("flush_on_close_col", None, 10)
            .expect("scan");
        assert_eq!(rows.0.len(), 3);
        assert!(reopened.close().is_empty());
    }

    #[test]
    fn test_scan_records_rejects_stale_cursor() {
        use proximadb::services::scan_cursor::ScanCursor;
        let (db, _td) = build_test_db();
        db.create_collection("stale_col", 4, None).expect("create");
        let canonical_id = db
            .runtime
            .block_on(db.collection_port.resolve_collection_id("stale_col"))
            .expect("resolve collection")
            .expect("collection exists");

        // Forge a cursor with epoch from > 24h ago.
        let stale = ScanCursor {
            collection_id: canonical_id,
            last_updated_at_ns: 0,
            last_oid: "x".to_string(),
            epoch_ns: 0, // wall clock is now ~> 24h since this
            content_revision: None,
            content_revision_token: None,
        };
        let raw = stale.encode().unwrap();
        let err = db.scan_records("stale_col", Some(raw), 10).unwrap_err();
        assert!(
            err.to_string().to_lowercase().contains("expired"),
            "stale cursor error must say 'expired': {err}"
        );
    }

    #[test]
    fn test_scan_records_excludes_ttl_expired_full_path() {
        // TD-099(3d): a TTL-expired record must be dropped end-to-end through the
        // push-down path (embedded → service → WAL scan index), which proves the
        // read-time `now_ns` is threaded correctly.
        let (db, _td) = build_test_db();
        db.create_collection("ttl_scan_col", 4, None)
            .expect("create");
        let now_ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as i64)
            .unwrap_or(0);

        let live = make_test_record("live", now_ns - 1_000);
        let mut dead = make_test_record("dead", now_ns - 1_000);
        dead.valid_to_ns = Some(now_ns - 1); // expired in the past

        db.insert_proxima_records("ttl_scan_col", vec![live, dead])
            .expect("insert");

        let (page, _next) = db.scan_records("ttl_scan_col", None, 100).expect("scan");
        let got: Vec<&str> = page.iter().map(|r| r.oid.as_str()).collect();
        assert_eq!(
            got,
            vec!["live"],
            "expired record must be excluded: {page:?}"
        );
    }

    #[test]
    fn test_plan_partitions_returns_single_partition_for_existing_collection() {
        let (db, _td) = build_test_db();
        db.create_collection("part_col", 4, None).expect("create");
        let partitions = db.plan_partitions("part_col", 8).expect("plan");
        // Single-partition fallback regardless of requested count.
        assert_eq!(partitions.len(), 1, "fallback: 1 partition: {partitions:?}");
        assert_eq!(partitions[0].partition_id, 0);
        assert_eq!(partitions[0].splits.len(), 1);
        assert_eq!(
            partitions[0].splits[0].file_path, "collection://part_col",
            "split must carry the logical collection URI"
        );
    }

    #[test]
    fn test_plan_partitions_errors_on_missing_collection() {
        let (db, _td) = build_test_db();
        let err = db
            .plan_partitions("does_not_exist", 1)
            .expect_err("missing collection must error");
        assert!(
            err.to_string().contains("does_not_exist"),
            "error must name the missing collection: {err}"
        );
    }

    // ========================================================================
    // TD-DSEFF-2: embedded migration-risk disclosure.
    //
    // Pre-#1743, every embedded collection's flushes were routed through SST
    // regardless of declared engine. `engine_data_mismatch` is the pure
    // decision logic behind the one-shot, log-only warning `EmbeddedProximaDB
    // ::new` emits for a non-SST-declared collection whose data directory
    // holds only legacy `.sst` files.
    // ========================================================================

    #[test]
    fn engine_data_mismatch_detects_sst_only_directory() {
        let files = vec!["part-0.sst".to_string(), "part-1.sst".to_string()];
        assert!(
            engine_data_mismatch(&files),
            "a non-empty directory containing ONLY .sst files must be flagged"
        );
    }

    #[test]
    fn engine_data_mismatch_ignores_empty_directory() {
        // No flushes yet — nothing to migrate, not a mismatch.
        assert!(!engine_data_mismatch(&[]));
    }

    #[test]
    fn engine_data_mismatch_ignores_directory_with_declared_engine_files() {
        // The declared (non-SST) engine's own files are present — no mismatch,
        // regardless of whether some .sst leftovers also exist.
        let files = vec!["part-0.helix".to_string()];
        assert!(!engine_data_mismatch(&files));

        let mixed = vec!["part-0.sst".to_string(), "part-1.helix".to_string()];
        assert!(
            !engine_data_mismatch(&mixed),
            "even one non-.sst file means the declared engine has real data — not a mismatch"
        );
    }

    /// End-to-end: a genuinely mismatched collection (declared HELIX, data
    /// directory containing only a planted `.sst` file — simulating
    /// pre-#1743 residue) must not prevent a fresh `EmbeddedProximaDB::new`
    /// from opening the same directory. This exercises the real scan path
    /// (catalog lookup, engine-type resolution, directory listing) against
    /// live data, not just the pure `engine_data_mismatch` decision — the
    /// crate has no tracing-capture test convention to assert on the
    /// warning's text itself (see TD-DSEFF-2), so this asserts the
    /// best-effort diagnostic never blocks startup.
    #[test]
    fn reopen_does_not_fail_on_mismatched_pre_fix_collection_data() {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let config = EmbeddedConfig::for_low_memory(temp_dir.path().to_string_lossy().as_ref());

        {
            let db = EmbeddedProximaDB::new(config.clone()).expect("first open");
            db.create_collection("mismatch_col", 4, Some("helix"))
                .expect("create helix collection");
            db.insert(
                "mismatch_col",
                vec!["v1".to_string()],
                vec![vec![0.1, 0.2, 0.3, 0.4]],
                None,
            )
            .expect("insert");
            db.flush().expect("flush writes the real .helix file(s)");

            // Find the real on-disk data directory the flush just wrote to
            // (walk the tempdir rather than re-deriving the path formula —
            // this test should stay correct even if that formula changes),
            // then replace its contents with a planted .sst file to
            // simulate the pre-#1743 flush-routing bug's residue.
            let mut data_dir = None;
            for entry in walkdir_files(temp_dir.path()) {
                if entry.extension().and_then(|e| e.to_str()) == Some("helix") {
                    data_dir = entry.parent().map(|p| p.to_path_buf());
                    break;
                }
            }
            let data_dir = data_dir.expect("flush must have written at least one .helix file");
            for entry in std::fs::read_dir(&data_dir).unwrap() {
                let entry = entry.unwrap();
                if entry.path().extension().and_then(|e| e.to_str()) == Some("helix") {
                    std::fs::remove_file(entry.path()).unwrap();
                }
            }
            std::fs::write(data_dir.join("legacy.sst"), b"pre-#1743 residue").unwrap();

            assert!(db.close().is_empty());
        }

        // Reopening must succeed — the migration-risk scan is best-effort
        // and log-only, never a hard failure.
        let reopened = EmbeddedProximaDB::new(config);
        assert!(
            reopened.is_ok(),
            "reopening a directory with mismatched pre-fix data must not fail: {:?}",
            reopened.err()
        );
    }

    /// Recursively list every file (not directory) under `root`.
    fn walkdir_files(root: &std::path::Path) -> Vec<std::path::PathBuf> {
        let mut out = Vec::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else {
                    out.push(path);
                }
            }
        }
        out
    }

    // ========================================================================
    // ids/vectors count validation (redundancy pass 3)
    // ========================================================================

    #[test]
    fn test_insert_rejects_ids_vectors_count_mismatch() {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let config = EmbeddedConfig::for_low_memory(temp_dir.path().to_string_lossy().as_ref());
        let db = EmbeddedProximaDB::new(config).expect("create embedded db");

        db.execute_sql(
            "CREATE TABLE IF NOT EXISTS \"insert_mismatch_t\" (
                \"record_id\" TEXT NOT NULL,
                \"embedding\" VECTOR(4),
                PRIMARY KEY (\"record_id\")
            ) WITH (storage_engine = 'SST');",
            None,
            None,
        )
        .expect("create table");

        // 2 ids, 1 vector: must be rejected, not silently zip-truncated to 1
        let result = db.insert(
            "insert_mismatch_t",
            vec!["a".to_string(), "b".to_string()],
            vec![vec![0.0, 0.1, 0.2, 0.3]],
            None,
        );

        let err = result.expect_err("mismatched ids/vectors must fail, not truncate");
        assert!(
            err.to_string()
                .contains("IDs count (2) must match vectors count (1)"),
            "unexpected error: {err}"
        );
        assert!(db.close().is_empty());
    }

    /// `DROP TABLE` deletes the segments of the table, and a table created with
    /// the name again has none of its rows (ADR-106 D1): also with a configured
    /// tenant, and for a table outside the `default` namespace.
    #[test]
    fn a_dropped_table_leaves_no_segment_and_no_row() {
        fn segments(folder: &std::path::Path) -> Vec<std::path::PathBuf> {
            std::fs::read_dir(folder)
                .into_iter()
                .flatten()
                .flatten()
                .flat_map(|entry| {
                    let path = entry.path();
                    if path.is_dir() {
                        segments(&path)
                    } else if path.extension().is_some_and(|e| e == "pax") {
                        vec![path]
                    } else {
                        Vec::new()
                    }
                })
                .collect()
        }
        for (tenant, table) in [
            (None, "dropped_t"),
            (None, "app.dropped_t"),
            (Some("acme"), "dropped_t"),
            (Some("acme"), "app.dropped_t"),
        ] {
            let case = format!("{tenant:?} {table}");
            let temp_dir = tempfile::tempdir().expect("tempdir");
            let mut config =
                EmbeddedConfig::for_low_memory(temp_dir.path().to_string_lossy().as_ref());
            config.tenant_id = tenant.map(str::to_string);
            let db = EmbeddedProximaDB::new(config).expect("create embedded db");
            let sql = |sql: &str| {
                db.execute_sql(sql, None, None)
                    .unwrap_or_else(|e| panic!("{sql}: {e}"))
            };
            let create = &format!(
                "CREATE TABLE {table} (record_id TEXT NOT NULL, embedding VECTOR(4), \
             PRIMARY KEY (record_id)) WITH (storage_engine = 'SST')"
            );
            let count = || sql(&format!("SELECT count(*) AS n FROM {table}")).rows;

            sql("CREATE NAMESPACE IF NOT EXISTS app");
            sql(create);
            let empty = count();
            db.insert(
                table,
                vec!["a".to_string()],
                vec![vec![0.0, 0.1, 0.2, 0.3]],
                None,
            )
            .expect("insert");
            db.flush().expect("flush");
            assert!(!segments(temp_dir.path()).is_empty(), "a flush writes one");
            assert_ne!(count(), empty, "{case}: the row is there");

            sql(&format!("DROP TABLE {table}"));
            let left = segments(temp_dir.path());
            sql(create);
            assert_eq!(count(), empty, "{case}");
            assert!(left.is_empty(), "{case}: {left:?}");
            assert!(db.close().is_empty());
        }
    }

    /// TD-COLLNAME-1: the embedded library acts as one tenant — the one it is
    /// configured with, else the default tenant. With another tenant holding
    /// the same name, `get_collection` and `create_collection_with_index`
    /// see and create the configured tenant's collection, and
    /// `delete_collection` removes that tenant's own collection by name and
    /// leaves the other tenant's.
    #[test]
    fn collection_lifecycle_acts_in_the_configured_tenant() {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let config = EmbeddedConfig::for_low_memory(temp_dir.path().to_string_lossy().as_ref())
            .with_tenant("acme");
        let db = EmbeddedProximaDB::new(config).expect("create embedded db");
        let lookup = |tenant: &str| {
            db.runtime
                .block_on(
                    db.shared_services()
                        .collection_service
                        .collection_for_tenant("x", Some(tenant)),
                )
                .expect("lookup")
                .map(|collection| collection.id)
        };

        // Another tenant already holds the name (created as that tenant's
        // request, through the port: the inherent create takes no tenant).
        let globex_x = db.runtime.block_on(async {
            proximadb_runtime::CollectionPort::create_collection(
                db.shared_services().collection_service.as_ref(),
                proximadb::proto::proximadb_v1::CollectionConfig {
                    name: "x".to_string(),
                    dimension: 4,
                    ..Default::default()
                },
                Some("globex"),
            )
            .await
            .expect("globex creates x")
            .id
        });

        // The configured tenant creates its own x and sees only it.
        db.create_collection_with_index("x", 4, Some("sst"), "hnsw")
            .expect("acme creates x with an index");
        let acme_x = lookup("acme").expect("acme's x belongs to acme");
        assert_ne!(acme_x, globex_x);
        let seen = db
            .get_collection("x")
            .expect("lookup")
            .expect("the configured tenant sees its own x");
        assert_eq!(seen.name, "x");

        // Deleting by name removes acme's x, not globex's.
        db.delete_collection("x")
            .expect("acme deletes its own x by name");
        assert!(lookup("acme").is_none(), "acme's x is gone");
        assert!(
            db.get_collection("x").expect("lookup").is_none(),
            "the configured tenant no longer sees x"
        );
        assert_eq!(
            lookup("globex").as_deref(),
            Some(globex_x.as_str()),
            "globex's x survives acme's delete"
        );
        assert!(db.close().is_empty());
    }

    /// TD-COLLNAME-1 PR-2: the record operations a tenant-configured library
    /// addresses by name — get, search, streaming search, delete, upsert —
    /// act on that tenant's collection. The vector-operations service resolves
    /// a bare name in the default tenant, so the library resolves the name in
    /// its own tenant first. The default tenant and globex also hold `x`, with
    /// another dimension: an operation that reached either would fail the
    /// dimension check or miss acme's records.
    #[test]
    fn record_operations_by_name_act_in_the_configured_tenant() {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let config = EmbeddedConfig::for_low_memory(temp_dir.path().to_string_lossy().as_ref())
            .with_tenant("acme");
        let db = EmbeddedProximaDB::new(config).expect("create embedded db");
        for other in ["default", "globex"] {
            db.runtime
                .block_on(proximadb_runtime::CollectionPort::create_collection(
                    db.shared_services().collection_service.as_ref(),
                    proximadb::proto::proximadb_v1::CollectionConfig {
                        name: "x".to_string(),
                        dimension: 3,
                        ..Default::default()
                    },
                    Some(other),
                ))
                .unwrap_or_else(|error| panic!("{other} creates x: {error}"));
        }

        db.create_collection("x", 4, Some("sst"))
            .expect("acme creates x");
        db.insert(
            "x",
            vec!["r1".to_string(), "r2".to_string()],
            vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]],
            None,
        )
        .expect("acme inserts into its x");

        let r1 = db
            .get_vector("x", "r1")
            .expect("acme gets r1 by name")
            .expect("r1 is in acme's x");
        assert_eq!(r1.tenant_id, "acme");
        let hits = db
            .search("x", vec![1.0, 0.0, 0.0, 0.0], 5, None)
            .expect("acme searches its x by name");
        assert!(hits.iter().any(|hit| hit.id == "r1"), "{hits:?}");
        let streamed: Vec<String> = db
            .search_streaming("x", vec![1.0, 0.0, 0.0, 0.0], 5, 5)
            .expect("acme streams a search of its x by name")
            .map(|batch| batch.expect("a streamed batch"))
            .flat_map(|batch| batch.into_iter().map(|hit| hit.id))
            .collect();
        assert!(streamed.iter().any(|id| id == "r1"), "{streamed:?}");

        db.upsert(
            "x",
            vec!["r2".to_string()],
            vec![vec![0.0, 0.0, 1.0, 0.0]],
            None,
        )
        .expect("acme upserts into its x by name");
        assert!(
            db.delete_vector("x", "r1")
                .expect("acme deletes r1 by name")
        );
        assert!(
            db.get_vector("x", "r1")
                .expect("get after delete")
                .is_none(),
            "r1 is deleted from acme's x"
        );
        assert_eq!(
            db.delete_vectors("x", vec!["r2".to_string()])
                .expect("acme deletes r2 by name"),
            1
        );
        assert!(db.get_vector("x", "r2").expect("get r2").is_none());

        // A name acme does not hold is not found, even though the default
        // tenant holds one.
        db.runtime
            .block_on(proximadb_runtime::CollectionPort::create_collection(
                db.shared_services().collection_service.as_ref(),
                proximadb::proto::proximadb_v1::CollectionConfig {
                    name: "only_default".to_string(),
                    dimension: 4,
                    ..Default::default()
                },
                Some("default"),
            ))
            .expect("the default tenant creates only_default");
        let missing = db
            .search("only_default", vec![1.0, 0.0, 0.0, 0.0], 5, None)
            .expect_err("acme does not hold only_default");
        assert!(missing.to_string().contains("not found"), "{missing}");
        assert!(
            db.delete_vector("only_default", "r1").is_err(),
            "acme cannot write tombstones into the default tenant's collection"
        );
        assert!(db.close().is_empty());
    }

    /// The library records the data format beside its catalog, and refuses a catalog
    /// that has none: an earlier version wrote it.
    #[test]
    fn a_catalog_without_a_data_format_is_refused() {
        let temp = tempfile::tempdir().expect("tempdir");
        let path = |name: &str| temp.path().join(name).to_string_lossy().into_owned();
        let config = EmbeddedConfig {
            storage_locations: vec![StorageLocationConfig::new(path("data"))],
            metadata_path: path("metadata"),
            ..Default::default()
        };
        for _ in 0..2 {
            let mut db = EmbeddedProximaDB::new(config.clone()).expect("a new directory opens");
            assert!(db.close().is_empty());
        }
        std::fs::remove_file(temp.path().join("metadata/DATA_FORMAT")).expect("it was recorded");
        let error = EmbeddedProximaDB::new(config)
            .err()
            .expect("an earlier version's directory is refused");
        assert!(
            error.to_string().contains("was written by an earlier"),
            "{error}"
        );
        assert!(!temp.path().join("metadata/DATA_FORMAT").exists());
    }

    /// An embedded database in a directory of its own, which lives as long as the first value.
    fn a_new_database() -> (tempfile::TempDir, EmbeddedProximaDB) {
        let dir = tempfile::tempdir().expect("tempdir");
        let config = EmbeddedConfig::for_low_memory(dir.path().to_string_lossy().as_ref());
        let db = EmbeddedProximaDB::new(config).expect("create embedded db");
        (dir, db)
    }

    /// Holds the lock that a write of the table `t` holds while `alter` and then `write` arrive
    /// on other threads: both wait. Returns the rows once both have run.
    fn behind_a_writer(alter: &str, write: &str) -> serde_json::Value {
        let (_dir, db) = a_new_database();
        let run = |sql: &str| {
            db.execute_sql(sql, None, None)
                .map(|answer| serde_json::Value::Array(answer.rows))
                .map_err(|error| error.to_string())
        };
        run("CREATE TABLE t (id TEXT PRIMARY KEY, c TEXT, v VECTOR(2))").expect("create");
        run("INSERT INTO t (id, c, v) VALUES ('a', 'x', '[1,0]')").expect("insert");

        let writer = db.runtime.block_on(async {
            let tenant = proximadb::storage::tenant::context::TenantContext::for_tenant_id(
                db.lookup_tenant(),
            );
            proximadb::services::DmlService::new(
                db.catalog_manager.clone(),
                db.shared_services.vector_operations_service.clone(),
            )
            .lock_table_for_ddl("t", Some(&tenant))
            .await
            .expect("the lock")
            .expect("a table to lock")
        });
        std::thread::scope(|scope| {
            // The waiters of the lock are served in the order in which they arrived.
            let pause = std::time::Duration::from_secs(1);
            let first = scope.spawn(|| run(alter));
            std::thread::sleep(pause);
            let second = scope.spawn(|| run(write));
            std::thread::sleep(pause);
            assert!(!first.is_finished(), "{alter} did not wait for the writer");
            assert!(!second.is_finished(), "{write} did not wait for the writer");
            drop(writer);
            first.join().expect("the thread").expect(alter);
            second.join().expect("the thread").expect(write);
        });
        run("SELECT * FROM t ORDER BY id").expect("select")
    }

    /// An `ALTER TABLE` rewrites the rows of its table, so it waits for a writer of the table and
    /// a writer waits with it, as in the server: nothing is written between its read and its
    /// write of a row, and a write that waited goes by the table as the `ALTER` left it.
    #[test]
    fn an_update_that_waited_for_an_alter_table_keeps_the_filled_column() {
        let rows = behind_a_writer(
            "ALTER TABLE t ADD COLUMN d INT DEFAULT 5",
            "UPDATE t SET c = 'z' WHERE id = 'a'",
        );
        assert_eq!(rows[0]["c"], "z", "{rows}");
        assert_eq!(rows[0]["d"], 5, "{rows}");
    }

    #[test]
    fn a_delete_that_waited_for_an_alter_table_sees_the_added_column() {
        let rows = behind_a_writer(
            "ALTER TABLE t ADD COLUMN d INT DEFAULT 5",
            "DELETE FROM t WHERE d = 5",
        );
        assert_eq!(rows, serde_json::json!([]), "{rows}");
    }

    /// `ALTER TABLE ... ADD COLUMN ... DEFAULT` fills the rows that are there, and a `UNIQUE`
    /// that those rows would break is refused, as in PostgreSQL.
    #[test]
    fn an_added_column_is_filled_in_the_rows_that_are_there() {
        let (_dir, db) = a_new_database();
        let run = |sql: &str| db.execute_sql(sql, None, None);
        let rows = |sql: &str| serde_json::Value::Array(run(sql).expect(sql).rows);
        for sql in [
            "CREATE TABLE t (id TEXT PRIMARY KEY, v VECTOR(2))",
            "INSERT INTO t (id, v) VALUES ('a', '[1,0]')",
            "INSERT INTO t (id, v) VALUES ('b', '[0,1]')",
            "ALTER TABLE t ADD COLUMN d INT DEFAULT 5",
        ] {
            run(sql).expect(sql);
        }
        let filled = serde_json::json!([{"id": "a", "d": 5}, {"id": "b", "d": 5}]);
        assert_eq!(rows("SELECT id, d FROM t ORDER BY id"), filled);

        let refused = run("ALTER TABLE t ADD COLUMN u INT DEFAULT 1 UNIQUE")
            .err()
            .expect("two rows would hold the same value of a unique column")
            .to_string();
        assert!(
            refused.contains("could not create unique index"),
            "{refused}"
        );
        assert!(
            run("SELECT u FROM t").is_err(),
            "the refused column is there"
        );
        assert_eq!(rows("SELECT id, d FROM t ORDER BY id"), filled);
    }

    /// ADR-106 D1: tenant-configured embedded document collections use the same
    /// tenant-scoped key across create, CRUD, list, and delete so dropping a
    /// collection removes all inserted documents instead of leaving an unscoped
    /// split-brain copy behind.
    #[test]
    fn tenant_scoped_document_collection_crud_and_drop_removes_documents() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut config = EmbeddedConfig::for_low_memory(dir.path().to_string_lossy().as_ref());
        config.tenant_id = Some("acme".to_string());
        let db = EmbeddedProximaDB::new(config).expect("open tenant-scoped embedded db");

        db.create_document_collection("products", Some(vec!["$.category".to_string()]))
            .expect("create document collection");
        assert_eq!(
            db.list_document_collections().expect("list"),
            vec!["products".to_string()]
        );

        let (doc_id, _) = db
            .insert_document(
                "products",
                Some("p1"),
                serde_json::json!({"name": "Widget", "category": "tools", "price": 10}),
            )
            .expect("insert document");
        assert_eq!(doc_id, "p1");
        assert!(
            db.get_document("products", "p1")
                .expect("get document")
                .is_some()
        );
        let queried = db
            .query_documents("products", None, 10)
            .expect("query documents");
        assert_eq!(queried.len(), 1);

        let mut updates = HashMap::new();
        updates.insert("$.price".to_string(), serde_json::json!(20));
        db.update_document("products", "p1", updates)
            .expect("update document");

        assert!(
            db.delete_document_collection("products")
                .expect("delete document collection")
        );
        assert!(
            db.list_document_collections()
                .expect("list after drop")
                .is_empty(),
            "dropped collection must disappear from tenant listing"
        );
        let after_drop = db.get_document("products", "p1");
        assert!(
            matches!(after_drop, Ok(None) | Err(_)),
            "dropped tenant document collection must not return stale documents: {after_drop:?}"
        );
        // Recreating the same collection name starts empty (zero leftover documents).
        db.create_document_collection("products", None)
            .expect("recreate document collection");
        assert!(
            db.get_document("products", "p1")
                .expect("get after recreate")
                .is_none(),
            "recreated tenant document collection must not see dropped documents"
        );
    }
}
