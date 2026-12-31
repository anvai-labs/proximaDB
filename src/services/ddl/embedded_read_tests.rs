//! A collection that both the record API and the background embedding writer write to,
//! and what a read answers after the latter (TD-EMBEDREAD-1).

use std::sync::Arc;

use proximadb_data_model::ProximaValue;
use proximadb_records::{EmbeddingCell, ProximaRecord, ProximaTreeNode};
use proximadb_runtime::CollectionPort;

use crate::api_handlers::record_ops_service::RecordOpsService;
use crate::catalog::CatalogManager;
use crate::services::bulk_load::{BulkLoadDrainerSink, BulkLoader};
use crate::services::dml::DmlService;
use crate::services::operations::vectors::{
    VectorOperationsService, create_test_service_with_catalog,
};
use crate::services::{DdlService, DrainerInsertSink, EmbeddedRecord};
use crate::storage::tenant::context::TenantContext;

pub(super) fn record(id: &str, c: &str) -> ProximaRecord {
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

pub(super) fn prop(record: &ProximaRecord, name: &str) -> Option<String> {
    match record.props.get(name) {
        Some(ProximaTreeNode::Value(ProximaValue::String(text))) => Some(text.clone()),
        Some(ProximaTreeNode::Value(value)) => Some(format!("{value:?}")),
        _ => None,
    }
}

/// The collection `t` of the default tenant, with no row.
pub(super) struct FedCollection {
    pub(super) service: Arc<VectorOperationsService>,
    pub(super) catalog: Arc<CatalogManager>,
    /// SQL statements.
    pub(super) dml: DmlService,
    /// The collection's id.
    pub(super) collection: String,
    /// The background embedding writer's way in: a segment of its own, past the log.
    embedded: BulkLoadDrainerSink,
    _root: tempfile::TempDir,
}

impl FedCollection {
    pub(super) async fn new() -> anyhow::Result<Self> {
        let (service, root, catalog, collections) = create_test_service_with_catalog().await?;
        let config = crate::proto::proximadb_v1::CollectionConfig {
            name: "t".to_string(),
            dimension: 3,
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
            dml: DmlService::new(catalog.clone(), service.clone()),
            service,
            catalog,
            collection,
            embedded: BulkLoadDrainerSink::new(Arc::new(loader)),
            _root: root,
        })
    }

    /// A write of the record API, as REST and gRPC make it.
    pub(super) async fn upsert(&self, id: &str, c: &str) -> anyhow::Result<()> {
        self.write(id, &[("c", c)]).await
    }

    pub(super) async fn write(&self, id: &str, props: &[(&str, &str)]) -> anyhow::Result<()> {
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

    pub(super) async fn embed(&self, id: &str, c: &str) -> anyhow::Result<()> {
        let row = EmbeddedRecord {
            oid: id.to_string(),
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

    pub(super) async fn scanned(&self, id: &str) -> anyhow::Result<ProximaRecord> {
        self.service
            .list_all_records_by_id(&self.collection, None)
            .await?
            .into_iter()
            .find(|record| record.oid == id)
            .ok_or_else(|| anyhow::anyhow!("no row {id}"))
    }

    pub(super) async fn row(&self, id: &str) -> anyhow::Result<ProximaRecord> {
        self.service
            .vector(&self.collection, id, false, true)
            .await?
            .ok_or_else(|| anyhow::anyhow!("no row {id}"))
    }
}

/// No statement runs beside anything here: a read by key answers the log's unflushed copy
/// over the segment the embedding writer wrote later, and an `UPDATE` writes that copy back.
#[tokio::test]
#[ignore = "TD-EMBEDREAD-1: a read by key misses the embedding writer's copy of an unflushed row"]
async fn an_update_after_an_embedded_upsert_keeps_it() -> anyhow::Result<()> {
    let fed = FedCollection::new().await?;
    let ddl = DdlService::new(fed.catalog.clone()).with_record_store(fed.dml.record_store());
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let not_a_statement = || anyhow::anyhow!("not a statement");
    let add = parser
        .parse_ddl("ALTER TABLE t ADD COLUMN d TEXT")?
        .ok_or_else(not_a_statement)?;
    ddl.execute_scoped(add, Some("default")).await?;
    fed.upsert("a", "old").await?;
    fed.embed("a", "new").await?;

    let update = parser
        .parse_dml("UPDATE t SET d = 'x' WHERE oid = 'a'")?
        .ok_or_else(not_a_statement)?;
    let tenant = TenantContext::for_tenant_id("default");
    fed.dml.execute_scoped(update, Some(&tenant)).await?;

    let row = fed.scanned("a").await?;
    assert_eq!(prop(&row, "d").as_deref(), Some("x"));
    assert_eq!(
        prop(&row, "c").as_deref(),
        Some("new"),
        "the embedded write is there after an UPDATE of another column"
    );
    assert_eq!(prop(&fed.row("a").await?, "c").as_deref(), Some("new"));
    Ok(())
}
