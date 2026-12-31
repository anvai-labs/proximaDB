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
    RowWritesHeld, TableRecordGetRequest, TableRecordGetResponse, TableRecordMutation,
    TableRecordScanRequest, TableRecordScanResponse, TableRecordStore, TableRecordWriteResult,
    VectorOpsTableRecordStore,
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

    async fn hold_row_writes(
        &self,
        table_schema: &proximadb_catalog::CatalogTableSchema,
    ) -> anyhow::Result<Option<RowWritesHeld>> {
        self.inner.hold_row_writes(table_schema).await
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
        self.write(id, &[("c", c)]).await
    }

    async fn write(&self, id: &str, props: &[(&str, &str)]) -> anyhow::Result<()> {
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

/// The purge of a dropped column writes whole rows back, so a write between its read and
/// its write-back would be lost as one during a fill would.
#[tokio::test]
async fn an_update_acknowledged_during_the_purge_of_a_dropped_column_is_there_after_it()
-> anyhow::Result<()> {
    let table = Arc::new(Table::with_a_row().await?);
    tokio::time::timeout(LIMIT, table.alter("ALTER TABLE t ADD COLUMN gone TEXT")).await???;
    table.write("a", &[("c", "old"), ("gone", "x")]).await?;

    let alter = table.alter("ALTER TABLE t DROP COLUMN gone");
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

/// The `ALTER` waits for the writes that are under way, and a write that arrives while it
/// waits goes behind it, so a stream of writes cannot keep it waiting for ever.
#[tokio::test]
async fn an_alter_waits_for_the_writes_under_way_and_later_writes_wait_behind_it()
-> anyhow::Result<()> {
    let table = Arc::new(Table::with_a_row().await?);
    let under_way = table.service.writing_rows(&table.collection).await;
    let alter = table.alter("ALTER TABLE t ADD COLUMN d INT DEFAULT 5");
    tokio::time::sleep(SETTLE).await;
    assert!(!alter.is_finished(), "the ALTER did not wait");
    let later = tokio::spawn({
        let table = table.clone();
        async move { table.upsert("a", "new").await }
    });
    tokio::time::sleep(SETTLE).await;
    assert!(
        !later.is_finished(),
        "a later write went ahead of the ALTER"
    );

    table.door.open.add_permits(1);
    drop(under_way);
    tokio::time::timeout(LIMIT, alter).await???;
    tokio::time::timeout(LIMIT, later).await???;
    assert_eq!(prop(&table.row("a").await?, "c").as_deref(), Some("new"));
    Ok(())
}

#[tokio::test]
async fn a_write_whose_caller_goes_away_while_it_waits_writes_nothing() -> anyhow::Result<()> {
    let table = Arc::new(Table::with_a_row().await?);
    let alter = table.alter("ALTER TABLE t ADD COLUMN d INT DEFAULT 5");
    tokio::time::timeout(LIMIT, table.door.arrived.notified()).await?;
    let abandoned = tokio::spawn({
        let table = table.clone();
        async move { table.upsert("b", "never").await }
    });
    tokio::time::sleep(SETTLE).await;
    abandoned.abort();
    assert!(abandoned.await.is_err_and(|error| error.is_cancelled()));

    table.door.open.add_permits(1);
    tokio::time::timeout(LIMIT, alter).await???;
    assert!(table.row("b").await.is_err(), "nothing was written for it");
    // Its place in line is given up with it.
    tokio::time::timeout(LIMIT, table.upsert("c", "after")).await??;
    Ok(())
}

/// Every public write of the vector operations service waits for a statement that rewrites
/// the rows. The door of SQL DML and DDL does not: the table's lock orders it, and the
/// statement itself writes through it.
#[tokio::test]
async fn every_record_api_write_waits_for_a_rewrite_and_the_sql_door_does_not() -> anyhow::Result<()>
{
    let table = Table::with_a_row().await?;
    let service = table.service.clone();
    let id = table.collection.clone();
    let tenant = TenantContext::for_tenant_id("default");
    let rewrite = service.rewriting_rows(&id).await;

    macro_rules! route {
        ($name:literal, $service:ident, $id:ident, $tenant:ident, $call:expr) => {{
            let ($service, $id, $tenant) = (service.clone(), id.clone(), tenant.clone());
            ($name, tokio::spawn(async move { $call.await.map(drop) }))
        }};
    }
    let rows = |oid: &str| vec![record(oid, "v")];
    let (r1, r2, r3, r4, r5, r6) = (
        rows("r1"),
        rows("r2"),
        rows("r3"),
        rows("r4"),
        rows("r5"),
        rows("r6"),
    );
    let waiting = [
        route!("insert_batch", s, c, _t, s.insert_batch(&c, r1)),
        route!(
            "insert_batch_with_tenant_context",
            s,
            c,
            t,
            s.insert_batch_with_tenant_context(&c, r2, Some(&t))
        ),
        route!(
            "insert_records_only_with_tenant_context",
            s,
            c,
            t,
            s.insert_records_only_with_tenant_context(&c, r3, Some(&t))
        ),
        route!(
            "delete_records_with_tenant_context",
            s,
            c,
            t,
            s.delete_records_with_tenant_context(&c, vec!["a".to_string()], Some(&t))
        ),
        route!(
            "delete_records_by_id",
            s,
            c,
            _t,
            s.delete_records_by_id(&c, vec!["a".to_string()])
        ),
        route!("bulk_write", s, c, _t, s.bulk_write(&c, r4)),
        route!(
            "insert_vectors_direct",
            s,
            c,
            _t,
            s.insert_vectors_direct(&c, Arc::new(r5))
        ),
        route!(
            "insert_vectors_via_batch_pipeline",
            s,
            c,
            _t,
            s.insert_vectors_via_batch_pipeline(&c, r6)
        ),
    ];
    tokio::time::sleep(SETTLE).await;
    for (name, write) in &waiting {
        assert!(!write.is_finished(), "{name} did not wait");
    }
    tokio::time::timeout(
        LIMIT,
        service.write_records_with_tenant_context(
            &id,
            rows("sql"),
            &Default::default(),
            Some(&tenant),
        ),
    )
    .await??;

    drop(rewrite);
    for (name, write) in waiting {
        tokio::time::timeout(LIMIT, write)
            .await??
            .map_err(|error| error.context(name))?;
    }
    Ok(())
}
