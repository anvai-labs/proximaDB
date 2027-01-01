//! The collection `t` that both the record API and the background embedding writer write to,
//! for the tests of what a read answers after either.

use std::sync::Arc;

use proximadb_data_model::ProximaValue;
use proximadb_records::{EmbeddingCell, EmbeddingScalarType, ProximaRecord, ProximaTreeNode};
use proximadb_runtime::CollectionPort;

use crate::api_handlers::record_ops_service::RecordOpsService;
use crate::catalog::CatalogManager;
use crate::proto::proximadb_v1::{CollectionConfig, IndexConfig, StorageEngine};
use crate::services::dml::DmlService;
use crate::services::embedding_sink::RecordUpsertSink;
use crate::services::operations::vectors::{
    VectorOperationsService, create_test_service_with_catalog,
};
use crate::services::{DrainerInsertSink, EmbeddedRecord};
use crate::storage::tenant::context::TenantContext;

pub(crate) fn record(id: &str, c: &str) -> ProximaRecord {
    let mut record = ProximaRecord {
        oid: id.to_string(),
        embeddings: vec![EmbeddingCell::new_fp32(
            "default",
            "vector",
            3,
            vec![1.0, 0.0, 0.0],
        )],
        ..Default::default()
    };
    record.props.insert(
        "c".to_string(),
        ProximaTreeNode::Value(ProximaValue::String(c.to_string())),
    );
    record
}

pub(crate) fn prop(record: &ProximaRecord, name: &str) -> Option<String> {
    match record.props.get(name) {
        Some(ProximaTreeNode::Value(ProximaValue::String(text))) => Some(text.clone()),
        Some(ProximaTreeNode::Value(value)) => Some(format!("{value:?}")),
        _ => None,
    }
}

/// The collection `t` of the default tenant, with no row.
pub(crate) struct FedCollection {
    pub(crate) service: Arc<VectorOperationsService>,
    pub(crate) catalog: Arc<CatalogManager>,
    /// SQL statements.
    pub(crate) dml: DmlService,
    /// The collection's id.
    pub(crate) collection: String,
    /// The background embedding writer's way in: an upsert through the log.
    embedded: RecordUpsertSink,
    _root: tempfile::TempDir,
}

impl FedCollection {
    pub(crate) async fn new() -> anyhow::Result<Self> {
        Self::of(StorageEngine::Sst).await
    }

    /// The same collection on `engine`.
    pub(crate) async fn of(engine: StorageEngine) -> anyhow::Result<Self> {
        Self::configured(CollectionConfig {
            storage_engine: Some(engine as i32),
            ..Default::default()
        })
        .await
    }

    /// The same collection with an index, so that a record write checks the ids of a batch.
    pub(crate) async fn indexed() -> anyhow::Result<Self> {
        Self::configured(CollectionConfig {
            index_configs: vec![IndexConfig {
                index_name: "default".to_string(),
                ..Default::default()
            }],
            ..Default::default()
        })
        .await
    }

    async fn configured(config: CollectionConfig) -> anyhow::Result<Self> {
        let (service, root, catalog, collections) = create_test_service_with_catalog().await?;
        // A flush reads the collection from the log's catalog, as the server sets it.
        service
            .write_ahead_log_manager()
            .wal_context()
            .set_catalog(catalog.clone())
            .await;
        let config = CollectionConfig {
            name: "t".to_string(),
            dimension: 3,
            ..config
        };
        let collection = CollectionPort::create_collection(&*collections, config, Some("default"))
            .await?
            .id;
        Ok(Self {
            dml: DmlService::new(catalog.clone(), service.clone()),
            service: service.clone(),
            catalog,
            collection,
            embedded: RecordUpsertSink::new(Arc::new(RecordOpsService::new(
                collections,
                service.clone(),
            ))),
            _root: root,
        })
    }

    /// A write of the record API, as REST and gRPC make it.
    pub(crate) async fn upsert(&self, id: &str, c: &str) -> anyhow::Result<()> {
        self.write(id, &[("c", c)]).await
    }

    pub(crate) async fn write(&self, id: &str, props: &[(&str, &str)]) -> anyhow::Result<()> {
        let mut row = record(id, "");
        for (name, value) in props {
            row.props.insert(
                name.to_string(),
                ProximaTreeNode::Value(ProximaValue::String(value.to_string())),
            );
        }
        let tenant = TenantContext::for_tenant_id("default");
        let result = self
            .service
            .insert_records_with_tenant_context(&self.collection, vec![row], Some(&tenant))
            .await?;
        anyhow::ensure!(result.success, "{:?}", result.errors);
        Ok(())
    }

    pub(crate) async fn embed(&self, id: &str, c: &str) -> anyhow::Result<()> {
        self.embed_batch(&[(id, c)]).await
    }

    /// One batch of the background embedding writer.
    pub(crate) async fn embed_batch(&self, rows: &[(&str, &str)]) -> anyhow::Result<()> {
        self.embed_batch_as(rows, None).await
    }

    /// The same, as the writer sends it for a collection of `precision`.
    pub(crate) async fn embed_batch_as(
        &self,
        rows: &[(&str, &str)],
        precision: Option<EmbeddingScalarType>,
    ) -> anyhow::Result<()> {
        let rows = rows
            .iter()
            .map(|(id, c)| EmbeddedRecord {
                oid: id.to_string(),
                text: String::new(),
                vector: vec![1.0, 0.0, 0.0],
                vector_dim: 3,
                metadata: [("c".to_string(), c.to_string())].into(),
                target_precision: precision,
            })
            .collect();
        self.embedded
            .insert(&self.collection, "default", rows)
            .await
    }

    pub(crate) async fn scanned(&self, id: &str) -> anyhow::Result<ProximaRecord> {
        self.service
            .list_all_records_by_id(&self.collection, None)
            .await?
            .into_iter()
            .find(|record| record.oid == id)
            .ok_or_else(|| anyhow::anyhow!("no row {id}"))
    }

    pub(crate) async fn row(&self, id: &str) -> anyhow::Result<ProximaRecord> {
        self.service
            .vector(&self.collection, id, false, true)
            .await?
            .ok_or_else(|| anyhow::anyhow!("no row {id}"))
    }
}
