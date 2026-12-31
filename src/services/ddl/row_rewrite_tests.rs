//! An `ALTER TABLE` that rewrites rows, beside writes of the record API, which take no
//! table lock.

use std::sync::Arc;
use std::time::Duration;

use proximadb_data_model::ProximaValue;
use proximadb_records::{EmbeddingCell, ProximaRecord, ProximaTreeNode};
use tokio::sync::{Notify, Semaphore};

use crate::services::DdlService;
use crate::services::operations::vectors::{
    VectorOperationsService, create_test_service_with_catalog,
};
use crate::services::record_store::{
    TableRecordGetRequest, TableRecordGetResponse, TableRecordMutation, TableRecordScanRequest,
    TableRecordScanResponse, TableRecordStore, TableRecordWriteResult, VectorOpsTableRecordStore,
};
use crate::storage::tenant::context::TenantContext;

/// The vector table's record store, with a door before each write of a statement.
struct Door {
    inner: VectorOpsTableRecordStore,
    arrived: Notify,
    open: Semaphore,
}

#[async_trait::async_trait]
impl TableRecordStore for Door {
    async fn write_mutations(
        &self,
        table_schema: &proximadb_catalog::CatalogTableSchema,
        mutations: Vec<TableRecordMutation>,
        tenant_context: Option<&TenantContext>,
    ) -> anyhow::Result<TableRecordWriteResult> {
        self.arrived.notify_one();
        let _through = self.open.acquire().await?;
        self.inner
            .write_mutations(table_schema, mutations, tenant_context)
            .await
    }

    async fn get_by_key(
        &self,
        table_schema: &proximadb_catalog::CatalogTableSchema,
        request: TableRecordGetRequest,
        tenant_context: Option<&TenantContext>,
        #[cfg(feature = "abac-policy")] read_context: &proximadb_abac::ReadContext,
    ) -> anyhow::Result<TableRecordGetResponse> {
        self.inner
            .get_by_key(
                table_schema,
                request,
                tenant_context,
                #[cfg(feature = "abac-policy")]
                read_context,
            )
            .await
    }

    async fn scan_records(
        &self,
        table_schema: &proximadb_catalog::CatalogTableSchema,
        request: TableRecordScanRequest,
        tenant_context: Option<&TenantContext>,
        #[cfg(feature = "abac-policy")] read_context: &proximadb_abac::ReadContext,
    ) -> anyhow::Result<TableRecordScanResponse> {
        self.inner
            .scan_records(
                table_schema,
                request,
                tenant_context,
                #[cfg(feature = "abac-policy")]
                read_context,
            )
            .await
    }
}

fn record(id: &str, c: &str) -> ProximaRecord {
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

/// A table `t` of the default tenant with the row `a`, whose `ALTER TABLE` stops at the
/// door before it writes.
struct Table {
    service: Arc<VectorOperationsService>,
    ddl: Arc<DdlService>,
    door: Arc<Door>,
    collection: String,
    _root: tempfile::TempDir,
}

impl Table {
    async fn with_a_row() -> anyhow::Result<Self> {
        let (service, root, catalog, collections) = create_test_service_with_catalog().await?;
        let config = crate::proto::proximadb_v1::CollectionConfig {
            name: "t".to_string(),
            dimension: 3,
            ..Default::default()
        };
        let collection = collections
            .create_collection(config, Some("default"))
            .await?
            .id;
        let door = Arc::new(Door {
            inner: VectorOpsTableRecordStore::new(service.clone()),
            arrived: Notify::new(),
            open: Semaphore::new(0),
        });
        let ddl = Arc::new(DdlService::new(catalog).with_record_store(door.clone()));
        let table = Self {
            service,
            ddl,
            door,
            collection,
            _root: root,
        };
        table.upsert("a", "old").await?;
        Ok(table)
    }

    /// A write of the record API, as REST and gRPC make it.
    async fn upsert(&self, id: &str, c: &str) -> anyhow::Result<()> {
        let tenant = TenantContext::for_tenant_id("default");
        let result = self
            .service
            .insert_records_with_tenant_context(
                &self.collection,
                vec![record(id, c)],
                Some(&tenant),
            )
            .await?;
        anyhow::ensure!(result.success, "{:?}", result.errors);
        Ok(())
    }

    fn alter(&self, sql: &str) -> tokio::task::JoinHandle<anyhow::Result<()>> {
        let ddl = self.ddl.clone();
        let statement = crate::query::sql_frontend::SqlFrontendParser::new()
            .parse_ddl(sql)
            .ok()
            .flatten();
        tokio::spawn(async move {
            let statement = statement.ok_or_else(|| anyhow::anyhow!("not a statement"))?;
            ddl.execute_scoped(statement, Some("default")).await?;
            Ok(())
        })
    }

    async fn row(&self, id: &str) -> anyhow::Result<ProximaRecord> {
        self.service
            .vector(&self.collection, id, false, true)
            .await?
            .ok_or_else(|| anyhow::anyhow!("no row {id}"))
    }
}

fn prop(record: &ProximaRecord, name: &str) -> Option<String> {
    match record.props.get(name) {
        Some(ProximaTreeNode::Value(ProximaValue::String(text))) => Some(text.clone()),
        Some(ProximaTreeNode::Value(value)) => Some(format!("{value:?}")),
        _ => None,
    }
}

/// Long enough for a write that nothing holds to be acknowledged.
const SETTLE: Duration = Duration::from_millis(500);
const LIMIT: Duration = Duration::from_secs(30);

#[tokio::test]
async fn an_update_acknowledged_during_the_fill_is_there_after_it() -> anyhow::Result<()> {
    let table = Arc::new(Table::with_a_row().await?);
    let alter = table.alter("ALTER TABLE t ADD COLUMN d INT DEFAULT 5");
    tokio::time::timeout(LIMIT, table.door.arrived.notified()).await?;
    let upsert = tokio::spawn({
        let table = table.clone();
        async move { table.upsert("a", "new").await }
    });
    tokio::time::sleep(SETTLE).await;
    table.door.open.add_permits(1);
    tokio::time::timeout(LIMIT, alter).await???;
    tokio::time::timeout(LIMIT, upsert).await???;

    let row = table.row("a").await?;
    assert_eq!(
        prop(&row, "c").as_deref(),
        Some("new"),
        "an acknowledged update is there"
    );
    Ok(())
}
