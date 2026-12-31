//! A read by id answers the newest copy of a row: of the record API or of the background
//! embedding writer, unflushed or flushed (TD-EMBEDREAD-1).

use std::sync::Arc;

use proximadb_data_model::ProximaValue;
use proximadb_records::{EmbeddingCell, ProximaRecord, ProximaTreeNode};
use proximadb_runtime::CollectionPort;

use crate::api_handlers::record_ops_service::RecordOpsService;
use crate::proto::proximadb_v1::{CollectionConfig, StorageEngine};
use crate::services::bulk_load::{BulkLoadDrainerSink, BulkLoader};
use crate::services::operations::vectors::{
    VectorOperationsService, create_test_service_with_catalog,
};
use crate::services::{DrainerInsertSink, EmbeddedRecord};
use crate::storage::tenant::context::TenantContext;

const ENGINES: [StorageEngine; 3] = [
    StorageEngine::Sst,
    StorageEngine::Nova,
    StorageEngine::Helix,
];

/// A collection of one engine, with the embedding writer's way into it.
struct Rows {
    service: Arc<VectorOperationsService>,
    collection: String,
    embedded: BulkLoadDrainerSink,
    _root: tempfile::TempDir,
}

impl Rows {
    async fn of(engine: StorageEngine) -> anyhow::Result<Self> {
        let (service, root, catalog, collections) = create_test_service_with_catalog().await?;
        // A flush reads the collection from the process's catalog, as the server sets it.
        crate::storage::persistence::write_ahead_log::set_global_catalog(catalog).await;
        let config = CollectionConfig {
            name: "t".to_string(),
            dimension: 3,
            storage_engine: Some(engine as i32),
            ..Default::default()
        };
        let collection = CollectionPort::create_collection(&*collections, config, Some("default"))
            .await?
            .id;
        let loader = BulkLoader::new(
            Arc::new(RecordOpsService::new(collections, service.clone())),
            service.clone(),
            format!("file://{}", root.path().join("data").display()),
        );
        Ok(Self {
            service,
            collection,
            embedded: BulkLoadDrainerSink::new(Arc::new(loader)),
            _root: root,
        })
    }

    /// A write of the record API: into the log.
    async fn upsert(&self, c: &str) -> anyhow::Result<()> {
        let mut row = ProximaRecord {
            oid: "a".to_string(),
            embeddings: vec![EmbeddingCell::new_fp32(
                "default",
                "vector",
                3,
                vec![1.0, 0.0, 0.0],
            )],
            ..Default::default()
        };
        row.props.insert(
            "c".to_string(),
            ProximaTreeNode::Value(ProximaValue::String(c.to_string())),
        );
        let tenant = TenantContext::for_tenant_id("default");
        let result = self
            .service
            .insert_records_with_tenant_context(&self.collection, vec![row], Some(&tenant))
            .await?;
        anyhow::ensure!(result.success, "{:?}", result.errors);
        Ok(())
    }

    /// A write of the background embedding writer.
    async fn embed(&self, c: &str) -> anyhow::Result<()> {
        let row = EmbeddedRecord {
            oid: "a".to_string(),
            text: String::new(),
            vector: vec![1.0, 0.0, 0.0],
            vector_dim: 3,
            metadata: [("c".to_string(), c.to_string())].into(),
            target_precision: None,
        };
        self.embedded
            .insert(&self.collection, "default", vec![row])
            .await
    }

    /// What a read by id and a scan answer for the row's `c`.
    async fn read(&self) -> anyhow::Result<[Option<String>; 2]> {
        let by_id = self
            .service
            .vector(&self.collection, "a", false, true)
            .await?;
        let scanned = self
            .service
            .list_all_records_by_id(&self.collection, None)
            .await?
            .into_iter()
            .find(|record| record.oid == "a");
        Ok([by_id, scanned].map(|record| {
            record.and_then(|record| match record.props.get("c") {
                Some(ProximaTreeNode::Value(ProximaValue::String(text))) => Some(text.clone()),
                other => other.map(|value| format!("{value:?}")),
            })
        }))
    }
}

fn new_twice() -> [Option<String>; 2] {
    [Some("new".to_string()), Some("new".to_string())]
}

#[tokio::test]
async fn an_unflushed_copy_is_read_over_an_older_flushed_one() -> anyhow::Result<()> {
    for engine in ENGINES {
        let rows = Rows::of(engine).await?;
        rows.upsert("old").await?;
        rows.service
            .force_flush_collection(&rows.collection)
            .await?;
        rows.upsert("new").await?;
        assert_eq!(rows.read().await?, new_twice(), "{engine:?} [by id, scan]");
    }
    Ok(())
}

/// The embedding writer meets a row that is already held, and replaces it.
#[tokio::test]
async fn the_embedding_writer_writes_over_a_row_it_finds() -> anyhow::Result<()> {
    let mut refused = Vec::new();
    for engine in ENGINES {
        let rows = Rows::of(engine).await?;
        rows.upsert("old").await?;
        if let Err(error) = rows.embed("new").await {
            refused.push(format!("{engine:?}: {error:#}"));
        }
    }
    assert!(refused.is_empty(), "{refused:#?}");
    Ok(())
}

#[tokio::test]
async fn an_embedded_row_is_read_over_an_older_unflushed_copy() -> anyhow::Result<()> {
    let mut wrong = Vec::new();
    for engine in ENGINES {
        let rows = Rows::of(engine).await?;
        rows.upsert("old").await?;
        let answered = match rows.embed("new").await {
            Ok(()) => rows.read().await?,
            Err(error) => {
                wrong.push(format!("{engine:?}: the embedded write failed: {error:#}"));
                continue;
            }
        };
        if answered != new_twice() {
            wrong.push(format!("{engine:?} [by id, scan] {answered:?}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    Ok(())
}
