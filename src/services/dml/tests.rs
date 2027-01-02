use super::*;
#[cfg(feature = "abac-policy")]
use proximadb_abac::{ReadContext, SystemReadReason};

// Setup helpers shared by the tests below. They hold what most tests used to
// re-create inline: the catalog with its `default` namespace, and the usual
// `DmlService` shapes (over the WAL-backed store, or over a store the test
// built itself).

/// A catalog manager over a native catalog at `root`, with the `default`
/// namespace already created.
async fn catalog_with_default_namespace(
    root: &std::path::Path,
) -> (Arc<CatalogManager>, DdlService) {
    let manager = Arc::new(CatalogManager::new());
    manager
        .create_native_catalog("native", root.to_string_lossy().as_ref())
        .await
        .expect("native catalog");
    let ddl = DdlService::new(manager.clone());
    ddl.execute(DdlStatement::CreateNamespace {
        namespace: vec!["default".into()],
        if_not_exists: true,
        properties: HashMap::new(),
    })
    .await
    .expect("create namespace");
    (manager, ddl)
}

/// A DELETE reads every listed table for its foreign keys. One that another
/// connection drops meanwhile references nothing; it is no error of the DELETE.
#[tokio::test]
async fn a_table_dropped_since_it_was_listed_is_no_error() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let create = parser
        .parse_ddl("CREATE TABLE passing (id INT PRIMARY KEY);")
        .expect("parse")
        .expect("ddl");
    ddl.execute(create).await.expect("create table");
    let catalog = manager.default_catalog().await.expect("catalog");
    let listed = catalog
        .list_all_tables_in_scope(None)
        .await
        .expect("list tables");
    let id = listed
        .iter()
        .find(|id| id.name == "passing")
        .expect("listed");
    let found = super::listed_table(catalog.as_ref(), id).await;
    assert!(found.expect("read").is_some());
    catalog.drop_table(id, false).await.expect("drop table");
    let gone = super::listed_table(catalog.as_ref(), id).await;
    assert!(gone.expect("a dropped table is no error").is_none());
}

/// A DML service over `record_store`, writing tables through the planned-only
/// executor (nothing is materialized).
fn dml_over(
    manager: &Arc<CatalogManager>,
    record_store: Arc<dyn crate::services::record_store::TableRecordStore>,
) -> DmlService {
    use crate::query::table_write_executor::PlannedOnlyTableWriteExecutor;

    DmlService::with_record_store_and_table_write_executor(
        manager.clone(),
        record_store,
        Arc::new(PlannedOnlyTableWriteExecutor::new()),
    )
}

/// A DML service over the direct WAL-backed record store at `wal_path`.
async fn wal_dml(manager: &Arc<CatalogManager>, wal_path: &std::path::Path) -> DmlService {
    use crate::services::record_store::DirectWalTableRecordStore;
    use crate::services::{FramedTableWalAppender, MemtableRecordStorage};

    dml_over(
        manager,
        Arc::new(DirectWalTableRecordStore::new(
            Arc::new(MemtableRecordStorage::new()),
            Arc::new(
                FramedTableWalAppender::open(wal_path)
                    .await
                    .expect("open WAL"),
            ),
        )),
    )
}

/// Holds the lock of the table `t`, lets an `ALTER TABLE ... ADD COLUMN d INT DEFAULT 5` and then
/// `write` arrive behind it, and lets both run. Returns the service and how many rows `write` changed.
async fn behind_an_alter_table(
    root: &std::path::Path,
    write: &str,
) -> (Arc<DmlService>, anyhow::Result<u64>) {
    let (manager, _) = catalog_with_default_namespace(root).await;
    let dml = Arc::new(wal_dml(&manager, &root.join("rows.wal")).await);
    let ddl = DdlService::new(manager.clone()).with_record_store(dml.record_store());
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let parse_ddl = |sql: &str| parser.parse_ddl(sql).expect(sql).expect(sql);
    let parse_dml = |sql: &str| parser.parse_dml(sql).expect(sql).expect(sql);
    ddl.execute(parse_ddl("CREATE TABLE t (id TEXT PRIMARY KEY, c TEXT)"))
        .await
        .expect("create");
    dml.execute(parse_dml("INSERT INTO t (id, c) VALUES ('a', 'x')"))
        .await
        .expect("insert");

    let writer = dml.lock_table_for_ddl("t", None).await.expect("the lock");
    // As the REST and gRPC surfaces run a DDL statement: the table locked, then the statement.
    let alter = tokio::spawn({
        let (dml, statement) = (
            dml.clone(),
            parse_ddl("ALTER TABLE t ADD COLUMN d INT DEFAULT 5"),
        );
        async move {
            let _lock = dml.lock_table_for_ddl("t", None).await.expect("the lock");
            ddl.execute(statement).await.expect("alter");
        }
    });
    // The waiters of the lock are served in the order in which they arrived.
    let pause = std::time::Duration::from_millis(300);
    tokio::time::sleep(pause).await;
    let second = tokio::spawn({
        let (dml, statement) = (dml.clone(), parse_dml(write));
        async move {
            dml.execute(statement)
                .await
                .map(|result| result.rows_affected)
        }
    });
    tokio::time::sleep(pause).await;
    assert!(!alter.is_finished(), "the ALTER did not wait");
    assert!(!second.is_finished(), "{write} did not wait");
    drop(writer);
    alter.await.expect("the task");
    let changed = second.await.expect("the task");
    (dml, changed)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_update_that_waited_for_an_alter_table_keeps_the_added_column() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (dml, changed) =
        behind_an_alter_table(temp_dir.path(), "UPDATE t SET c = 'z' WHERE id = 'a'").await;
    assert_eq!(changed.expect("update"), 1);
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let filled = parser
        .parse_dml("UPDATE t SET c = 'y' WHERE d = 5")
        .expect("parse")
        .expect("dml");
    let found = dml.execute(filled).await.expect("update").rows_affected;
    assert_eq!(found, 1, "the row lost the value that the ALTER gave it");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_delete_that_waited_for_an_alter_table_sees_the_added_column() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (_, changed) = behind_an_alter_table(temp_dir.path(), "DELETE FROM t WHERE d = 5").await;
    assert_eq!(changed.expect("delete"), 1);
}

/// TD-OLAP-6: explicit `cluster_key` property wins; else the first
/// DATE/TIMESTAMP column. (The NULLs-last order is the sort's:
/// `materialize_stream::tests::the_sort_spills_past_its_budget_and_orders_nulls_last`.)
#[test]
fn cluster_key_resolution() {
    fn col(name: &str, ty: ProximaType) -> CatalogColumn {
        CatalogColumn {
            id: 0,
            object_id: None,
            name: name.to_string(),
            data_type: ty,
            nullable: true,
            default_value: None,
            comment: None,
            properties: Default::default(),
            is_deleted: false,
            original_id: None,
        }
    }
    let mut schema = CatalogTableSchema {
        name: "t".to_string(),
        columns: vec![
            col("id", ProximaType::Int64),
            col("created", ProximaType::Date),
            col(
                "updated",
                ProximaType::Timestamp(proximadb_data_model::TimeUnit::Microsecond),
            ),
        ],
        ..Default::default()
    };
    // Heuristic: first temporal column.
    assert_eq!(resolve_cluster_key(&schema).as_deref(), Some("created"));
    // Explicit property wins.
    schema
        .properties
        .insert("cluster_key".to_string(), "id".to_string());
    assert_eq!(resolve_cluster_key(&schema).as_deref(), Some("id"));
    // Bogus property falls back to the heuristic.
    schema
        .properties
        .insert("cluster_key".to_string(), "nope".to_string());
    assert_eq!(resolve_cluster_key(&schema).as_deref(), Some("created"));
}

/// TD-OLAP-2 (A2): `NdvAccumulator` (the materialize write-boundary
/// hook) folds `ProximaRecord`s into per-column HLL sketches and publishes them
/// to the ADR-037 registry keyed by table name; `statistics_from_splits` (the
/// DF reader's `statistics()`) then overlays `distinct_count = Inexact(ndv)`
/// from that registry. This proves the FULL A2 chain — the mechanism that lets
/// DataFusion's `EnforceDistribution` pick a partitioned (multi-core) join
/// build instead of the single-partition fallback when `distinct_count` is
/// `Absent` (the measured 100-700× gap vs DuckDB). Unlike
/// `schema_inference::statistics_from_splits_overlays_registry_ndv` (which
/// populates the registry by hand with json literals), this exercises the real
/// `ProximaValue`→json conversion + schema-driven column iteration that the
/// materialize path uses. Empty splits isolate the overlay (the footer-stats
/// block is skipped, but the registry overlay at schema_inference.rs:218 fires
/// regardless of split coverage).
#[test]
fn ndv_accumulator_feeds_distinct_count_overlay() {
    use crate::core::statistics::statistics_registry;
    use crate::datafusion::schema_inference::statistics_from_splits;
    use datafusion_common::stats::Precision;

    fn col(name: &str, ty: ProximaType) -> CatalogColumn {
        CatalogColumn {
            id: 0,
            object_id: None,
            name: name.to_string(),
            data_type: ty,
            nullable: true,
            default_value: None,
            comment: None,
            properties: Default::default(),
            is_deleted: false,
            original_id: None,
        }
    }
    let table = "ndv_publish_test_tbl";
    let schema = CatalogTableSchema {
        name: table.to_string(),
        columns: vec![
            col("id", ProximaType::Int64),
            col("flag", ProximaType::String),
            col("created", ProximaType::Date),
        ],
        ..Default::default()
    };
    // 100 rows: id NDV=100, flag NDV=2 (A/B alternating), created NDV=10 (cyclic).
    let mut records = Vec::new();
    for i in 0..100i64 {
        let mut r = ProximaRecord::default();
        r.props.insert(
            "id".to_string(),
            ProximaTreeNode::Value(ProximaValue::Int64(i)),
        );
        r.props.insert(
            "flag".to_string(),
            ProximaTreeNode::Value(ProximaValue::String(
                if i % 2 == 0 { "A" } else { "B" }.to_string(),
            )),
        );
        r.props.insert(
            "created".to_string(),
            ProximaTreeNode::Value(ProximaValue::Date((i % 10) as i32)),
        );
        records.push(r);
    }

    // Folded in two chunks, as MATERIALIZE's streaming scan feeds it.
    let mut ndv = NdvAccumulator::new(table, Some("acme"), &schema);
    let (first, second) = records.split_at(37);
    ndv.observe(first);
    ndv.observe(second);
    ndv.publish();
    let key = crate::core::statistics::table_statistics_key(Some("acme"), table);
    // Another tenant's same-named table has no statistics from this one.
    assert!(
        statistics_registry()
            .envelope(&crate::core::statistics::table_statistics_key(
                Some("globex"),
                table
            ))
            .is_none()
    );

    // Write side: the registry envelope carries per-column distinct_estimate.
    let env = statistics_registry()
        .envelope(&key)
        .expect("summary published by materialize");
    assert_eq!(env.record_count, 100);
    let ndv = |name: &str| {
        env.fields
            .iter()
            .find(|f| f.name == name)
            .and_then(|f| f.distinct_estimate)
            .unwrap_or_else(|| panic!("field {name} has distinct_estimate"))
    };
    // HLL standard error ~2%; allow a band.
    assert!((ndv("id") as i64 - 100).abs() <= 5, "id ndv {}", ndv("id"));
    assert!(ndv("flag") <= 3, "flag ndv {}", ndv("flag"));
    assert!(
        (ndv("created") as i64 - 10).abs() <= 2,
        "created ndv {}",
        ndv("created")
    );

    // Read side: `statistics_from_splits` overlays distinct_count from the
    // registry — the exact seam the DF reader's `statistics()` calls.
    let arrow = schema.to_arrow_schema();
    let stats = statistics_from_splits(
        &[],
        arrow.as_ref(),
        Some(&key),
        false,
        proximadb_data_model::StatsTrust::Trusted,
    );
    let col_ndv = |name: &str| {
        let idx = arrow.index_of(name).unwrap();
        match stats.column_statistics[idx].distinct_count {
            Precision::Inexact(n) => n,
            ref other => panic!("distinct_count for {name} not Inexact: {other:?}"),
        }
    };
    assert!((col_ndv("id") as i64 - 100).abs() <= 5);
    assert!(col_ndv("flag") <= 3);
    assert!((col_ndv("created") as i64 - 10).abs() <= 2);

    // Cleanup the process-global registry so this test is order-independent.
    statistics_registry().remove(&key);
}

#[test]
fn resolve_materialize_prefix_drpath_and_cross_tenant() {
    use proximadb_catalog::StoragePoolClass;
    let pc = StoragePoolClass::default();
    let resolve = |nsid, owner| resolve_materialize_prefix("tnt_acme", nsid, owner, pc, "orders");

    // The single canonical DrPath layout (a real namespace_id).
    assert_eq!(resolve("ns_1", None).unwrap(), "data/tnt_acme/ns_1/orders");
    // Embedded / single-tenant uses the well-known ns_default — same layout, no
    // legacy fork (single-tenant is a degenerate multi-tenant).
    assert_eq!(
        resolve(DrPathBuilder::DEFAULT_NAMESPACE_ID, None).unwrap(),
        "data/tnt_acme/ns_default/orders"
    );
    // Cross-tenant (namespace owned by another tenant) → refused.
    assert!(resolve("ns_1", Some("tnt_globex")).is_err());
    // Injection in ANY segment is refused — `build_from_parts` validates the
    // tenant, namespace_id, AND table (the guard the removed manual validator gave).
    assert!(resolve_materialize_prefix("tnt_acme", "..", None, pc, "orders").is_err());
    assert!(resolve_materialize_prefix("tnt_acme", "ns_1", None, pc, "bad/name").is_err());
    assert!(resolve_materialize_prefix("..", "ns_1", None, pc, "orders").is_err());
}

use crate::cluster::partition_lease::{
    DmlLockScope, DmlLockService, LockOutcome, PartitionLeaseManager, PartitionLeaseStore,
};
use crate::cluster::primary_pod_registry::PrimaryPodRegistry;
use crate::query::table_write_executor::PlannedOnlyTableWriteExecutor;
use crate::services::operations::batch_result::OperationMetrics;
use crate::services::record_store::{
    RowWritesHeld, TableRecordGetResponse, TableRecordScanRequest, TableRecordScanResponse,
    TableRecordWriteResult,
};
use crate::services::{DdlService, DdlStatement};
use proximadb_catalog::{
    CatalogColumn, CatalogProjection, CatalogProjectionKind, CatalogStorageSpecialization,
    CatalogWorkloadProfile,
};
use proximadb_iceberg_engine::IcebergObjectStoreBridge;
use proximadb_object_store::ProximaObjectStore;

struct ExplainOnlyRecordStore;

#[async_trait::async_trait]
impl TableRecordStore for ExplainOnlyRecordStore {
    async fn write_mutations(
        &self,
        _table_schema: &CatalogTableSchema,
        mutations: Vec<TableRecordMutation>,
        _tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
    ) -> Result<TableRecordWriteResult> {
        Ok(TableRecordWriteResult {
            max_lsn: None,
            success: true,
            record_ids: mutations
                .into_iter()
                .map(|mutation| mutation.record.oid)
                .collect(),
            metrics: OperationMetrics::default(),
            errors: Vec::new(),
            error_code: None,
        })
    }

    async fn get_by_key(
        &self,
        _table_schema: &CatalogTableSchema,
        _request: TableRecordGetRequest,
        _tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
        #[cfg(feature = "abac-policy")] _read_context: &proximadb_abac::ReadContext,
    ) -> Result<TableRecordGetResponse> {
        Ok(None)
    }

    async fn scan_records(
        &self,
        _table_schema: &CatalogTableSchema,
        _request: TableRecordScanRequest,
        _tenant_context: Option<&crate::storage::tenant::context::TenantContext>,
        #[cfg(feature = "abac-policy")] _read_context: &proximadb_abac::ReadContext,
    ) -> Result<TableRecordScanResponse> {
        Ok(Vec::new())
    }

    async fn hold_row_writes(&self, _: &CatalogTableSchema) -> Result<RowWritesHeld> {
        Ok(None)
    }
}

fn update_test_schema() -> CatalogTableSchema {
    CatalogTableSchema::new("agent_store")
        .with_column(CatalogColumn::new(1, "record_id", ProximaType::String).nullable(false))
        .with_column(CatalogColumn::new(2, "name", ProximaType::String).nullable(false))
        .with_column(
            CatalogColumn::new(3, "payload", ProximaType::Json).with_default("'{}'::jsonb"),
        )
        .with_column(CatalogColumn::new(4, "notes", ProximaType::String))
        .with_primary_key(vec!["record_id".to_string()])
}

/// A7: the production wiring (SharedServices) builds the lease stack from an
/// object-store URL via `PartitionLeaseStore::from_url` — the same path used
/// with `storage_config.metadata_url`. Verify that construction path yields a
/// working DmlLockService wired into DmlService (cross-pod coordination on).
#[tokio::test]
async fn dml_lock_service_buildable_from_url_like_production() -> Result<()> {
    let dir = tempfile::tempdir().expect("tempdir");
    let url = format!("file://{}", dir.path().display());
    let store = PartitionLeaseStore::from_url(&url, "_operator/leases")?;
    let lease_manager = Arc::new(PartitionLeaseManager::new(
        Arc::new(store),
        Arc::new(PrimaryPodRegistry::new()),
        "pod-prod",
        10_000,
    ));
    let lock_service = Arc::new(DmlLockService::new(lease_manager, "pod-prod"));
    let dml = DmlService::with_record_store_and_table_write_executor(
        Arc::new(CatalogManager::new()),
        Arc::new(ExplainOnlyRecordStore),
        Arc::new(PlannedOnlyTableWriteExecutor::new()),
    )
    .with_dml_lock_service(lock_service);
    let tenant = TenantContext::for_tenant_id("tenant_a");
    let table_id =
        TableIdentifier::new(vec!["tenant_a".to_string(), "default".to_string()], "users");
    let guard = dml
        .acquire_table_dml_lock(&table_id, Some(&tenant), LockIntent::Write)
        .await?
        .expect("wired DmlService should acquire the table lock");
    assert_eq!(guard.lease_generation(), 1);
    guard.release().await;
    Ok(())
}

#[tokio::test]
async fn dml_service_table_lock_uses_resolved_tenant_namespace() -> Result<()> {
    let backing: Arc<dyn object_store::ObjectStore> =
        Arc::new(object_store::memory::InMemory::new());
    let lease_store = Arc::new(PartitionLeaseStore::new(
        ProximaObjectStore::new(backing),
        "_operator/leases",
    ));
    let lease_manager = Arc::new(PartitionLeaseManager::new(
        lease_store,
        Arc::new(PrimaryPodRegistry::new()),
        "pod-1",
        10_000,
    ));
    let lock_service = Arc::new(DmlLockService::new(lease_manager, "pod-1"));

    let dml = DmlService::with_record_store_and_table_write_executor(
        Arc::new(CatalogManager::new()),
        Arc::new(ExplainOnlyRecordStore),
        Arc::new(PlannedOnlyTableWriteExecutor::new()),
    )
    .with_dml_lock_service(lock_service.clone());

    let tenant = TenantContext::for_tenant_id("tenant_a");
    let table_id =
        TableIdentifier::new(vec!["tenant_a".to_string(), "default".to_string()], "users");
    let guard = dml
        .acquire_table_dml_lock(&table_id, Some(&tenant), LockIntent::Write)
        .await?
        .expect("lock guard");
    assert_eq!(guard.lease_generation(), 1);

    let schema_scope = DmlLockScope::Schema {
        schema_name: "default".to_string(),
    };
    let conflict = lock_service
        .acquire_dml_lock(
            "tenant_a",
            Some("default"),
            &schema_scope,
            LockIntent::Write,
            1,
        )
        .await?;
    assert!(matches!(conflict, LockOutcome::Conflict));

    guard.release().await;
    let after_release = lock_service
        .acquire_dml_lock(
            "tenant_a",
            Some("default"),
            &schema_scope,
            LockIntent::Write,
            2,
        )
        .await?;
    assert!(matches!(after_release, LockOutcome::Acquired { .. }));

    Ok(())
}

#[test]
fn test_resolve_select_projection_uses_catalog_columns() {
    let schema = update_test_schema();

    let projected = DmlService::resolve_select_projection(
        &schema,
        &["record_id".to_string(), "payload".to_string()],
    )
    .expect("projection should resolve");

    assert_eq!(
        projected
            .iter()
            .map(|column| column.name.as_str())
            .collect::<Vec<_>>(),
        vec!["record_id", "payload"]
    );
    assert!(DmlService::resolve_select_projection(&schema, &["missing".to_string()]).is_err());

    let mut columns = schema.columns.clone();
    let mut case_variant = projected[1].clone();
    case_variant.name = "Payload".to_string();
    columns.insert(0, case_variant);
    let source_name = |name, allow_folded| {
        DmlService::select_column_index(&columns, name, allow_folded)
            .map(|index| columns[index].name.as_str())
    };
    assert_eq!(source_name("payload", true), Some("payload"));
    assert_eq!(source_name("Payload", false), Some("Payload"));
    assert_eq!(source_name("PAYLOAD", true), None);
    assert_eq!(source_name("RECORD_ID", true), Some("record_id"));
    assert_eq!(source_name("RECORD_ID", false), None);
}

#[test]
fn select_predicates_use_the_same_catalog_names_as_projection() -> Result<()> {
    let schema = CatalogTableSchema::new("scores")
        .with_column(CatalogColumn::new(1, "Score", ProximaType::Int32))
        .with_column(CatalogColumn::new(2, "score", ProximaType::Int32))
        .with_column(CatalogColumn::new(3, "Weight", ProximaType::Int32));
    let predicate = |name: &str| RelationalSelectPredicateInput {
        column_name: name.to_string(),
        condition: RelationalSelectPredicateCondition::Comparison {
            operator: RelationalSelectPredicateOperator::Equal,
            literal: SqlValueLiteral::String("7".to_string()),
        },
    };

    for (input, expected) in [
        ("t.score", "score"),
        ("Score", "Score"),
        ("weight", "Weight"),
    ] {
        let resolved = DmlService::resolve_select_predicates(&schema, &[predicate(input)])?;
        let [predicate] = resolved.as_slice() else {
            panic!("expected one predicate");
        };
        assert_eq!(predicate.column.name, expected);
    }
    assert!(DmlService::resolve_select_predicates(&schema, &[predicate("SCORE")]).is_err());
    Ok(())
}

#[test]
fn test_project_select_rows_uses_catalog_primary_key_props_and_vectors() {
    let schema = CatalogTableSchema::new("items")
        .with_column(CatalogColumn::new(1, "id", ProximaType::Int32))
        .with_column(CatalogColumn::new(2, "name", ProximaType::String))
        .with_column(CatalogColumn::new(3, "active", ProximaType::Boolean))
        .with_column(CatalogColumn::new(
            4,
            "embedding",
            ProximaType::DenseVector {
                element: proximadb_data_model::VectorElement::Float32,
                dim: 0,
            },
        ))
        .with_primary_key(vec!["id".to_string()]);
    let selected_columns = schema.columns.clone();
    let record = ProximaRecord {
        oid: "7".to_string(),
        props: proximadb_records::ProximaTree::from([
            (
                "name".to_string(),
                ProximaTreeNode::Value(ProximaValue::String("alice".to_string())),
            ),
            (
                "active".to_string(),
                ProximaTreeNode::Value(ProximaValue::Boolean(true)),
            ),
        ]),
        embeddings: vec![EmbeddingCell::new_fp32(
            "default",
            "vector",
            2,
            vec![0.1, 0.2],
        )],
        ..Default::default()
    };

    let rows = DmlService::project_select_rows(&[record], &schema, &selected_columns)
        .expect("row projection should succeed");

    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0][0], ProximaValue::Int32(7));
    assert_eq!(rows[0][1], ProximaValue::String("alice".to_string()));
    assert_eq!(rows[0][2], ProximaValue::Boolean(true));
    assert_eq!(rows[0][3], ProximaValue::DenseVector(vec![0.1, 0.2]));
}

#[test]
fn test_select_route_metadata_carries_catalog_read_route() {
    let mut schema = CatalogTableSchema::new("items")
        .with_column(CatalogColumn::new(1, "id", ProximaType::Int32))
        .with_column(CatalogColumn::new(2, "name", ProximaType::String))
        .with_primary_key(vec!["id".to_string()])
        .with_workload_profile(CatalogWorkloadProfile::Oltp)
        .with_storage_specialization(CatalogStorageSpecialization::PaxOltp);
    schema
        .properties
        .insert("policy_boundary".to_string(), "engine-enforced".to_string());
    let predicates = [RelationalSelectPredicate {
        column: schema.columns[0].clone(),
        condition: RelationalSelectPredicateCondition::Comparison {
            operator: RelationalSelectPredicateOperator::Equal,
            literal: ProximaValue::Int64(7),
        },
    }];

    let route = DmlService::select_route_metadata(
        &schema,
        &schema.columns,
        predicates.len(),
        Some(1),
        RelationalSelectAccessPath::PrimaryKeyLookup,
    );

    assert_eq!(
        route.access_path,
        RelationalSelectAccessPath::PrimaryKeyLookup
    );
    assert_eq!(route.authority_mode, "ProximaAuthoritative");
    assert_eq!(route.workload_profile, "oltp");
    assert_eq!(route.storage_specialization, "pax_oltp");
    assert_eq!(route.policy_boundary, "engine-enforced");
    assert_eq!(route.predicate_count, 1);
    assert_eq!(route.projected_column_count, 2);
    assert_eq!(route.limit, Some(1));
}

#[test]
fn test_dml_result_success() {
    let result = DmlResult::success(5, "Operation completed");
    assert!(result.success);
    assert_eq!(result.rows_affected, 5);
}

#[test]
fn test_sql_value_literal_types() {
    let null = SqlValueLiteral::Null;
    let bool_val = SqlValueLiteral::Boolean(true);
    let int_val = SqlValueLiteral::Integer(42);
    let _float_val = SqlValueLiteral::Float(3.5);
    let _string_val = SqlValueLiteral::String("hello".to_string());
    let _array_val = SqlValueLiteral::Array(vec![
        SqlValueLiteral::Float(1.0),
        SqlValueLiteral::Float(2.0),
    ]);

    match null {
        SqlValueLiteral::Null => (),
        _ => panic!("Expected Null"),
    }
    match bool_val {
        SqlValueLiteral::Boolean(true) => (),
        _ => panic!("Expected Boolean(true)"),
    }
    match int_val {
        SqlValueLiteral::Integer(42) => (),
        _ => panic!("Expected Integer(42)"),
    }
}

#[test]
fn test_comparison_operators() {
    let _eq = ComparisonOperator::Equal;
    let _ne = ComparisonOperator::NotEqual;
    let _lt = ComparisonOperator::LessThan;
    let _gt = ComparisonOperator::GreaterThan;
}

#[test]
fn test_where_clause() {
    let wc = WhereClause {
        conditions: vec![Condition::Comparison {
            column: "id".to_string(),
            operator: ComparisonOperator::Equal,
            value: SqlValueLiteral::String("test123".to_string()),
        }],
        operator: LogicalOperator::And,
    };

    assert_eq!(wc.conditions.len(), 1);
}

/// A table made before its DDL checked them may keep a DEFAULT that gives no value:
/// the statement that needs it fails, and names the column and the text.
#[test]
fn an_unreadable_default_is_an_error_where_it_is_needed() {
    let mut table = CatalogTableSchema::new("t");
    for (id, name, data_type, default) in [
        (1, "text", ProximaType::String, "'agent''s note'"),
        (2, "json", ProximaType::Json, "'{}'::jsonb"),
        (3, "call", ProximaType::String, "upper('a')"),
        (4, "number", ProximaType::Int32, "'x'"),
    ] {
        table = table.with_column(CatalogColumn::new(id, name, data_type).with_default(default));
    }
    let defaults = ColumnDefaults::of(&table);
    let stored = |column: &CatalogColumn| {
        let literal = defaults.for_left_out(column)?.expect("it has a DEFAULT");
        DmlService::literal_to_proxima_value_for_column(&column.name, &literal, &table)
    };
    assert_eq!(
        stored(&table.columns[0]).expect("text"),
        ProximaValue::String("agent's note".to_string())
    );
    assert!(matches!(
        stored(&table.columns[1]).expect("json"),
        ProximaValue::Json(value) | ProximaValue::Jsonb(value) if value == serde_json::json!({})
    ));
    for (at, name, default) in [(2, "call", "upper('a')"), (3, "number", "'x'")] {
        let error = stored(&table.columns[at]).expect_err(name).to_string();
        assert!(error.contains(name) && error.contains(default), "{error}");
    }
}

#[test]
fn test_update_assignment_validation_rejects_primary_key_change() {
    let err = DmlService::validate_update_assignments(
        &[(
            "record_id".to_string(),
            SqlValueLiteral::String("r2".to_string()),
        )],
        &update_test_schema(),
    )
    .unwrap_err();

    assert!(err.to_string().contains("cannot modify primary key"));
}

#[test]
fn test_update_assignment_validation_accepts_default_with_catalog_default() {
    DmlService::validate_update_assignments(
        &[("payload".to_string(), SqlValueLiteral::Default)],
        &update_test_schema(),
    )
    .unwrap();
}

#[test]
fn test_update_assignment_validation_rejects_default_without_catalog_default() {
    let err = DmlService::validate_update_assignments(
        &[("notes".to_string(), SqlValueLiteral::Default)],
        &update_test_schema(),
    )
    .unwrap_err();

    assert!(err.to_string().contains("has no DEFAULT"));
}

#[test]
fn test_delete_tombstone_record_uses_catalog_primary_key_shape() {
    let schema = update_test_schema().with_object_id(42);
    let record = DmlService::build_delete_tombstone_record("r1", &schema, 123)
        .expect("delete tombstone should build");

    assert_eq!(record.oid, "r1");
    assert_eq!(record.local_id.as_deref(), Some("r1"));
    assert_eq!(record.variation_id.as_deref(), Some("42"));
    assert_eq!(record.created_at_ns, 123);
    assert_eq!(record.updated_at_ns, 123);
    assert_eq!(record.valid_to_ns, Some(0));
    assert_eq!(record.origin.as_deref(), Some("delete"));
    assert!(record.embeddings.is_empty());
}

#[test]
fn test_mutation_methods_distinguish_insert_and_upsert() {
    assert_eq!(
        DmlService::mutation_method(RelationalMutationKind::Insert),
        "sql_insert"
    );
    assert_eq!(
        DmlService::mutation_method(RelationalMutationKind::Upsert),
        "sql_upsert"
    );
}

#[test]
fn test_row_dml_write_intent_routes_mutations_to_wal_lane() {
    let schema = update_test_schema();
    for operation in [
        WriteOperationKind::Insert,
        WriteOperationKind::Upsert,
        WriteOperationKind::Update,
        WriteOperationKind::Delete,
    ] {
        let (intent, decision) = DmlService::route_row_dml_write_intent(&schema, operation, 3);

        assert_eq!(intent.durability, WriteDurabilityRequirement::WalRequired);
        assert_eq!(format!("{:?}", decision.lane), "WalCurrentState");
    }
}

#[test]
fn test_update_reconstructs_catalog_validated_row_shape() {
    let existing = RichSearchResult {
        id: "r1".to_string(),
        score: 1.0,
        similarity: None,
        vector: Vec::new(),
        props: HashMap::from([
            (
                "name".to_string(),
                ProximaValue::String("before".to_string()),
            ),
            ("notes".to_string(), ProximaValue::String("old".to_string())),
        ]),
        version: Some(7),
        timestamp: None,
        source: None,
        created_at_ns: 0,
        updated_at_ns: 0,
    };
    let schema = update_test_schema();
    let mut row_values = DmlService::row_values_from_existing(&existing, &schema)
        .expect("existing row should map to catalog values");
    row_values.insert(
        "notes".to_string(),
        ProximaValue::String("updated".to_string()),
    );

    let row = CatalogRow::validate(&schema, row_values, &RelationalWriteProfile::oltp())
        .expect("updated row should validate");
    let record = row
        .to_mutation_record(
            &schema,
            RelationalMutationKind::Update,
            RelationalRecordOptions {
                method: Some("sql_dml_update".to_string()),
                record_version: Some(8),
                ..RelationalRecordOptions::default()
            },
        )
        .expect("updated row should project");

    assert_eq!(record.oid, "r1");
    assert_eq!(record.record_version, 8);
    assert_eq!(record.method.as_deref(), Some("sql_dml_update"));
    assert_eq!(
        proximadb_records::tree_get(&record.props, "notes"),
        Some(&ProximaValue::String("updated".to_string()))
    );
}

#[tokio::test]
async fn test_explain_table_write_returns_route_explanation() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;

    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let statement = parser
        .parse_ddl("CREATE TABLE staging (id TEXT NOT NULL, payload JSONB);")
        .expect("parse ddl")
        .expect("ddl statement");
    ddl.execute(statement).await.expect("execute ddl");

    let mut facts_schema = CatalogTableSchema::new("facts")
        .with_column(CatalogColumn::new(1, "id", ProximaType::String).nullable(false))
        .with_column(CatalogColumn::new(2, "payload", ProximaType::Json))
        .with_workload_profile(CatalogWorkloadProfile::Olap)
        .with_storage_specialization(CatalogStorageSpecialization::ColumnarAnalytics)
        .with_projection(
            CatalogProjection::rebuildable(
                "facts_iceberg_publication",
                CatalogProjectionKind::Columnar,
                "primary",
            )
            .with_bounded_lag(5_000)
            .with_lineage("wal:1..42", "wal:42")
            .with_policy_and_gate("engine-enforced", "projection-publication-smoke"),
        );
    facts_schema
        .properties
        .insert("compute_route".to_string(), "datafusion-local".to_string());
    facts_schema
        .properties
        .insert("freshness_sla".to_string(), "5s".to_string());

    let (catalog, table_id) = manager.resolve_table("facts").await.expect("resolve facts");
    catalog
        .create_table(&table_id, facts_schema)
        .await
        .expect("create facts schema with projection metadata");

    for (table_name, stats) in [
        (
            "staging",
            CatalogTableStatistics {
                row_count: 1_000,
                size_bytes: 512_000,
                file_count: 1,
                ..Default::default()
            },
        ),
        (
            "facts",
            CatalogTableStatistics {
                row_count: 10_000,
                size_bytes: 4_000_000,
                file_count: 4,
                ..Default::default()
            },
        ),
    ] {
        let (catalog, table_id) = manager
            .resolve_table(table_name)
            .await
            .expect("resolve table for stats");
        catalog
            .update_statistics(&table_id, stats)
            .await
            .expect("update stats");
    }

    let dml = DmlService::with_record_store_and_table_write_executor(
        manager.clone(),
        Arc::new(ExplainOnlyRecordStore),
        Arc::new(PlannedOnlyTableWriteExecutor::new()),
    );
    let statement = parser
        .parse_dml("INSERT INTO facts SELECT * FROM staging;")
        .expect("parse dml")
        .expect("dml statement");

    let explanation = dml
        .explain_table_write(statement)
        .await
        .expect("explain route");

    assert_eq!(explanation.target_table, "facts");
    assert_eq!(explanation.selected_backend, "DataFusionLocal");
    assert_eq!(explanation.route_metadata.workload_profile, "olap");
    assert_eq!(
        explanation.route_metadata.storage_specialization,
        "columnar_analytics"
    );
    assert_eq!(
        explanation
            .route_metadata
            .preferred_compute_route
            .as_deref(),
        Some("datafusion-local")
    );
    assert_eq!(
        explanation.route_metadata.freshness_sla.as_deref(),
        Some("5s")
    );
    assert_eq!(
        explanation
            .route_metadata
            .projection_freshness_state
            .as_deref(),
        Some("Fresh")
    );
    assert_eq!(explanation.route_metadata.projection_metadata.len(), 1);
    let projection = &explanation.route_metadata.projection_metadata[0];
    assert_eq!(projection.name, "facts_iceberg_publication");
    assert_eq!(projection.kind, "Columnar");
    assert_eq!(projection.rebuild_source, "primary");
    assert_eq!(projection.freshness, "BoundedLag");
    assert_eq!(projection.freshness_state, "Fresh");
    assert_eq!(projection.max_lag_ms, Some(5_000));
    assert_eq!(projection.source_range.as_deref(), Some("wal:1..42"));
    assert_eq!(projection.last_included_position.as_deref(), Some("wal:42"));
    assert_eq!(
        projection.policy_boundary.as_deref(),
        Some("engine-enforced")
    );
    assert_eq!(
        projection.benchmark_gate.as_deref(),
        Some("projection-publication-smoke")
    );
    assert_eq!(explanation.data_movement.source_rows, Some(1_000));
    assert_eq!(explanation.data_movement.source_bytes, Some(512_000));
    assert_eq!(
        explanation.data_movement.target_bytes_before_write,
        Some(4_000_000)
    );
    assert!(
        explanation
            .candidate_paths
            .iter()
            .any(|path| path.backend == "DataFusionLocal")
    );
}

#[tokio::test]
async fn object_store_bridge_insert_select_executes_through_datafusion_route() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;

    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    for ddl_sql in [
        "CREATE TABLE staging (id TEXT NOT NULL, amount INTEGER NOT NULL, PRIMARY KEY (id));",
        "CREATE TABLE facts (id TEXT NOT NULL, amount INTEGER NOT NULL, PRIMARY KEY (id))
             WITH (
                workload = 'olap',
                layout = 'columnar',
                compute_route = 'datafusion-local',
                freshness_sla = '5s'
             );",
    ] {
        let statement = parser
            .parse_ddl(ddl_sql)
            .expect("parse ddl")
            .expect("ddl statement");
        ddl.execute(statement).await.expect("execute ddl");
    }

    let bridge: Arc<dyn ObjectStoreBridge> =
        Arc::new(IcebergObjectStoreBridge::from_url("memory://").expect("object bridge"));
    let iceberg_store: Arc<dyn TableRecordStore> =
        Arc::new(ObjectStoreIcebergRecordStore::new(bridge.clone()));
    let vector_store: Arc<dyn TableRecordStore> =
        Arc::new(ObjectStoreVectorRecordStore::new(bridge.clone()));
    let routed_store: Arc<dyn TableRecordStore> = Arc::new(CatalogRoutingTableRecordStore::new(
        iceberg_store,
        vector_store.clone(),
        vector_store,
    ));
    let source_reader = Arc::new(TableRecordStoreSourceReader::new(routed_store.clone()));
    let table_write_executor = Arc::new(
        DataFusionTableWriteExecutor::new(source_reader, routed_store.clone())
            .with_object_store_bridge(bridge),
    );
    let dml = DmlService::with_record_store_and_table_write_executor(
        manager,
        routed_store,
        table_write_executor,
    );

    let insert = dml
        .execute(DmlStatement::Insert {
            table_name: "staging".to_string(),
            columns: vec!["id".to_string(), "amount".to_string()],
            values: vec![
                vec![
                    SqlValueLiteral::String("s1".to_string()),
                    SqlValueLiteral::Integer(42),
                ],
                vec![
                    SqlValueLiteral::String("s2".to_string()),
                    SqlValueLiteral::Integer(77),
                ],
            ],
        })
        .await
        .expect("insert source rows");
    assert_eq!(insert.rows_affected, 2);

    let statement = parser
        .parse_dml("INSERT INTO facts SELECT * FROM staging;")
        .expect("parse dml")
        .expect("dml statement");
    let copy = dml.execute(statement).await.expect("execute insert select");

    assert_eq!(copy.rows_affected, 2);
    assert!(copy.message.contains("DataFusionLocal"));
    let (catalog, facts) = dml
        .catalog_manager
        .resolve_table("facts")
        .await
        .expect("resolve");
    let stats = catalog.get_statistics(&facts).await.unwrap_or_default();
    assert_eq!(stats.row_count, 2, "a copy counts its rows, as INSERT does");

    let (_schema, mut records) = dml
        .scan_table_records("facts", None)
        .await
        .expect("scan target rows");
    records.sort_by(|left, right| left.oid.cmp(&right.oid));
    assert_eq!(
        records
            .iter()
            .map(|record| record.oid.as_str())
            .collect::<Vec<_>>(),
        vec!["s1", "s2"]
    );
    let amounts = records
        .iter()
        .map(|record| proximadb_records::tree_get(&record.props, "amount"))
        .collect::<Vec<_>>();
    assert_eq!(
        amounts,
        vec![
            Some(&ProximaValue::Int32(42)),
            Some(&ProximaValue::Int32(77))
        ]
    );
}

#[tokio::test]
async fn explain_insert_values_returns_native_oltp_route() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;

    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let ddl_stmt = parser
        .parse_ddl("CREATE TABLE orders (id TEXT NOT NULL, amount FLOAT);")
        .expect("parse ddl")
        .expect("ddl");
    ddl.execute(ddl_stmt).await.expect("create table");

    let dml = DmlService::with_record_store_and_table_write_executor(
        manager.clone(),
        Arc::new(ExplainOnlyRecordStore),
        Arc::new(PlannedOnlyTableWriteExecutor::new()),
    );
    let stmt = parser
        .parse_dml("INSERT INTO orders (id, amount) VALUES ('r1', 9.99);")
        .expect("parse dml")
        .expect("dml stmt");

    let explanation = dml
        .explain_table_write(stmt)
        .await
        .expect("explain values insert");

    assert_eq!(explanation.target_table, "orders");
    assert_eq!(explanation.selected_backend, "Native");
    // Default table (no WITH options) gets the htap workload profile.
    assert!(
        explanation.route_metadata.workload_profile == "htap"
            || explanation.route_metadata.workload_profile == "oltp",
        "unexpected workload_profile: {}",
        explanation.route_metadata.workload_profile
    );
    assert!(
        explanation.write_lane.contains("Wal"),
        "expected WAL lane, got {:?}",
        explanation.write_lane
    );
}

#[tokio::test]
async fn explain_update_and_delete_return_routes() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;

    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let ddl_stmt = parser
        .parse_ddl("CREATE TABLE accounts (id TEXT NOT NULL, balance FLOAT);")
        .expect("parse ddl")
        .expect("ddl");
    ddl.execute(ddl_stmt).await.expect("create table");

    let dml = DmlService::with_record_store_and_table_write_executor(
        manager.clone(),
        Arc::new(ExplainOnlyRecordStore),
        Arc::new(PlannedOnlyTableWriteExecutor::new()),
    );

    let update_stmt = parser
        .parse_dml("UPDATE accounts SET balance = 100.0 WHERE id = 'a1';")
        .expect("parse dml")
        .expect("update stmt");
    let update_explanation = dml
        .explain_table_write(update_stmt)
        .await
        .expect("explain update");
    assert_eq!(update_explanation.target_table, "accounts");
    assert_eq!(update_explanation.selected_backend, "Native");

    let delete_stmt = parser
        .parse_dml("DELETE FROM accounts WHERE id = 'a1';")
        .expect("parse dml")
        .expect("delete stmt");
    let delete_explanation = dml
        .explain_table_write(delete_stmt)
        .await
        .expect("explain delete");
    assert_eq!(delete_explanation.target_table, "accounts");
    assert_eq!(delete_explanation.selected_backend, "Native");
}

/// TD-110: VALUES DML remains on the native WAL/row-delta route even when
/// the target is an OLAP-profile table with a preferred DataFusion route.
/// DataFusion is for analytical reads/transforms and OLAP publication, not
/// the direct authority for row-level PostgreSQL-style writes.
#[tokio::test]
async fn explain_values_insert_to_olap_table_stays_native() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;

    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let ddl_stmt = parser
        .parse_ddl(
            "CREATE TABLE metrics (id TEXT NOT NULL, value FLOAT)
                 WITH (
                     workload = 'olap',
                     layout = 'columnar',
                     compute_route = 'datafusion-local',
                     freshness_sla = '10s'
                 );",
        )
        .expect("parse ddl")
        .expect("ddl");
    ddl.execute(ddl_stmt).await.expect("create olap table");

    let dml = DmlService::with_record_store_and_table_write_executor(
        manager.clone(),
        Arc::new(ExplainOnlyRecordStore),
        Arc::new(PlannedOnlyTableWriteExecutor::new()),
    );
    let stmt = parser
        .parse_dml("INSERT INTO metrics (id, value) VALUES ('m1', 42.0);")
        .expect("parse dml")
        .expect("dml stmt");

    let explanation = dml
        .explain_table_write(stmt)
        .await
        .expect("explain olap insert values");

    assert_eq!(explanation.target_table, "metrics");
    assert_eq!(
        explanation.selected_backend, "Native",
        "VALUES DML should commit through WAL/row-delta before OLAP publication"
    );
    assert_eq!(explanation.route_metadata.workload_profile, "olap");
    assert_eq!(
        explanation.route_metadata.storage_specialization,
        "columnar_analytics"
    );
    assert_eq!(
        explanation
            .route_metadata
            .preferred_compute_route
            .as_deref(),
        Some("datafusion-local")
    );
    assert!(
        explanation
            .rejected_paths
            .iter()
            .any(|path| path.backend == "DataFusionLocal"
                && path.reason.contains("row/delta commit path")),
        "DataFusion rejection should explain the TD-110 row/delta gate: {:?}",
        explanation.rejected_paths
    );
    assert!(
        explanation.write_lane.contains("Wal"),
        "VALUES DML should remain WAL-backed, got {:?}",
        explanation.write_lane
    );
}

/// End-to-end smoke test: `DmlService` with a `DirectWalTableRecordStore` performs a
/// VALUES INSERT and a primary-key SELECT through the canonical WAL + memtable path,
/// then replays the WAL into a fresh memtable to verify durability.
#[tokio::test]
async fn direct_record_storage_insert_select_and_wal_replay() {
    use crate::services::{FramedTableWalAppender, MemtableRecordStorage};
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let wal_path = temp_dir.path().join("dml-smoke.wal");

    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;

    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let create_sql =
        "CREATE TABLE users (id TEXT NOT NULL, email TEXT NOT NULL, age INT, PRIMARY KEY (id));";
    let ddl_stmt = parser
        .parse_ddl(create_sql)
        .expect("parse create table")
        .expect("ddl statement");
    ddl.execute(ddl_stmt).await.expect("create table");

    // Wire DmlService over the canonical direct WAL writer.
    let wal_appender = Arc::new(
        FramedTableWalAppender::open(&wal_path)
            .await
            .expect("open WAL"),
    );
    let record_storage = Arc::new(MemtableRecordStorage::new());
    let record_store = Arc::new(DirectWalTableRecordStore::new(
        record_storage.clone(),
        wal_appender.clone(),
    ));
    let dml = dml_over(&manager, record_store);

    // INSERT via SQL VALUES DML.
    let insert_sql = "INSERT INTO users (id, email, age) VALUES ('u1', 'alice@example.com', 30);";
    let stmt = parser
        .parse_dml(insert_sql)
        .expect("parse insert")
        .expect("dml statement");
    let result = dml.execute(stmt).await.expect("execute insert");
    assert!(result.success, "INSERT must succeed");
    assert_eq!(result.rows_affected, 1);

    // SELECT via DmlService's relational scan/projection path — verifies current-state is
    // visible through the canonical record store.
    let sel = dml
        .select_table_records_with_projection(
            "users",
            &["id".to_string(), "email".to_string(), "age".to_string()],
            None,
            &[],
            None,
        )
        .await
        .expect("select users");
    assert_eq!(sel.rows.len(), 1, "SELECT must return the inserted row");
    assert_eq!(
        sel.rows[0][0],
        ProximaValue::String("u1".to_string()),
        "id column must match"
    );
    assert_eq!(
        sel.rows[0][1],
        ProximaValue::String("alice@example.com".to_string()),
        "email column must match"
    );

    // Replay WAL into a fresh memtable — verifies Layer 0 durability.
    let replay_storage = Arc::new(MemtableRecordStorage::new());
    let replay_wal = FramedTableWalAppender::open(&wal_path)
        .await
        .expect("reopen WAL for replay");
    let entries = replay_wal.read_entries().await.expect("read WAL entries");
    assert!(!entries.is_empty(), "WAL must contain at least one entry");
    let summary = replay_storage
        .replay_wal_entries(entries)
        .await
        .expect("replay WAL");
    assert_eq!(
        summary.upserts_replayed, 1,
        "WAL replay must recover the INSERT as an upsert"
    );
    assert_eq!(
        replay_storage.len(),
        1,
        "replayed memtable must hold the record"
    );
}

/// CDC change-feed (P2): INSERT → UPDATE → DELETE produce ordered change rows over the
/// canonical WAL; `changes_since` filters by table + lsn and reports correct op tags.
#[tokio::test]
async fn cdc_change_feed_reports_ops_since_lsn() {
    use crate::services::{FramedTableWalAppender, MemtableRecordStorage};
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let wal_path = temp_dir.path().join("cdc.wal");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;

    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    // The default tenant and acme each own a table named `acct`; only globex
    // owns `gxonly`.
    for (tenant, table) in [
        (proximadb_tenant::DEFAULT_TENANT, "acct"),
        ("acme", "acct"),
        ("globex", "gxonly"),
    ] {
        let ddl_stmt = parser
            .parse_ddl(&format!(
                "CREATE TABLE {table} (id TEXT NOT NULL, bal INT, PRIMARY KEY (id));"
            ))
            .expect("parse create")
            .expect("ddl");
        ddl.execute_scoped(ddl_stmt, Some(tenant))
            .await
            .expect("create table");
    }

    let wal_appender = Arc::new(
        FramedTableWalAppender::open(&wal_path)
            .await
            .expect("open WAL"),
    );
    let record_store = Arc::new(DirectWalTableRecordStore::new(
        Arc::new(MemtableRecordStorage::new()),
        wal_appender,
    ));
    let dml = dml_over(&manager, record_store);

    let run = |sql: &str, tenant: &str| {
        let parser = &parser;
        let dml = &dml;
        let sql = sql.to_string();
        let ctx = TenantContext::for_tenant_id(tenant);
        async move {
            let stmt = parser.parse_dml(&sql).expect("parse dml").expect("dml");
            dml.execute_scoped(stmt, Some(&ctx))
                .await
                .expect("execute dml")
        }
    };
    let default = proximadb_tenant::DEFAULT_TENANT;
    run("INSERT INTO acct (id, bal) VALUES ('a', 100);", default).await;
    run("INSERT INTO acct (id, bal) VALUES ('z', 1);", "acme").await;
    run("UPDATE acct SET bal = 150 WHERE id = 'a';", default).await;
    run("DELETE FROM acct WHERE id = 'a';", default).await;

    // Full feed from the beginning: upsert, upsert (update), delete — lsn-ordered.
    let changes = dml
        .changes_since_for_tenant("acct", proximadb_tenant::DEFAULT_TENANT, 0)
        .await
        .expect("changes")
        .expect("table visible to the default tenant");
    assert_eq!(changes.len(), 3, "three changes: insert, update, delete");
    assert_eq!(changes[0].op, "upsert");
    assert_eq!(changes[1].op, "upsert");
    assert_eq!(changes[2].op, "delete");
    assert!(
        changes[0].lsn < changes[1].lsn && changes[1].lsn < changes[2].lsn,
        "changes are lsn-ordered"
    );
    assert_eq!(changes[2].key, "a", "delete carries the key");

    // Incremental: only changes after the first lsn (the two later ops).
    let tail = dml
        .changes_since_for_tenant("acct", proximadb_tenant::DEFAULT_TENANT, changes[0].lsn)
        .await
        .expect("tail")
        .expect("visible");
    assert_eq!(tail.len(), 2, "since first lsn → update + delete only");

    // A table that does not exist is not visible.
    assert!(
        dml.changes_since_for_tenant("other", proximadb_tenant::DEFAULT_TENANT, 0)
            .await
            .expect("other")
            .is_none()
    );

    // Each tenant's feed of its own `acct` carries only its own writes, and a
    // tenant with no such table sees it as missing.
    let acme = dml
        .changes_since_for_tenant("acct", "acme", 0)
        .await
        .expect("acme")
        .expect("acme's own table");
    assert_eq!(
        acme.iter().map(|c| c.key.as_str()).collect::<Vec<_>>(),
        vec!["z"]
    );
    assert!(changes.iter().all(|c| c.key == "a"), "{changes:?}");
    assert!(
        dml.changes_since_for_tenant("acct", "globex", 0)
            .await
            .expect("globex")
            .is_none()
    );
    for tenant in [proximadb_tenant::DEFAULT_TENANT, "acme"] {
        assert!(
            dml.changes_since_for_tenant("gxonly", tenant, 0)
                .await
                .expect("gxonly")
                .is_none(),
            "{tenant} must not resolve globex's table"
        );
    }
    assert!(
        dml.changes_since_for_tenant("acct", "", 0)
            .await
            .expect("empty tenant")
            .is_none()
    );
}

async fn native_catalog_with_table(
    path: &std::path::Path,
    parser: &crate::query::sql_frontend::SqlFrontendParser,
    create_table: &str,
) -> Arc<CatalogManager> {
    let (manager, ddl) = catalog_with_default_namespace(path).await;
    let statement = parser
        .parse_ddl(create_table)
        .expect("parse create")
        .expect("ddl");
    ddl.execute(statement).await.expect("create table");
    manager
}

#[tokio::test]
async fn insert_rejects_duplicate_primary_key() {
    use crate::services::{FramedTableWalAppender, MemtableRecordStorage};
    // TD-110 Slice B: a second INSERT with the same primary key (and a duplicate within one
    // INSERT) is rejected; a distinct key still succeeds.

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let manager = native_catalog_with_table(
        temp_dir.path(),
        &parser,
        "CREATE TABLE users (id TEXT NOT NULL, email TEXT NOT NULL, PRIMARY KEY (id));",
    )
    .await;

    let wal_appender = Arc::new(
        FramedTableWalAppender::open(temp_dir.path().join("pk.wal"))
            .await
            .expect("open WAL"),
    );
    let record_store = Arc::new(DirectWalTableRecordStore::new(
        Arc::new(MemtableRecordStorage::new()),
        wal_appender,
    ));
    let dml = dml_over(&manager, record_store);

    let insert = |sql: &'static str| {
        let p = &parser;

        p.parse_dml(sql).expect("parse dml").expect("dml")
    };

    // First insert succeeds.
    dml.execute(insert(
        "INSERT INTO users (id, email) VALUES ('u1', 'a@x.com');",
    ))
    .await
    .expect("first insert");

    // Re-inserting the same PK is rejected against the committed row.
    let err = dml
        .execute(insert(
            "INSERT INTO users (id, email) VALUES ('u1', 'b@x.com');",
        ))
        .await
        .expect_err("duplicate PK must be rejected");
    assert!(
        err.to_string()
            .contains("duplicate key value violates primary key"),
        "unexpected error: {err}"
    );

    // A duplicate PK within a single INSERT is also rejected.
    let err = dml
        .execute(insert(
            "INSERT INTO users (id, email) VALUES ('u2', 'c@x.com'), ('u2', 'd@x.com');",
        ))
        .await
        .expect_err("within-batch duplicate PK must be rejected");
    assert!(
        err.to_string().contains("appears more than once"),
        "unexpected error: {err}"
    );

    // A distinct key still inserts.
    dml.execute(insert(
        "INSERT INTO users (id, email) VALUES ('u3', 'e@x.com');",
    ))
    .await
    .expect("distinct key insert");
}

/// F2 (ADR-072 D3/D5): with a fenced `ConditionalKeyStore` wired via
/// `with_conditional_key_store`, a duplicate PK is rejected by the store's
/// `put_if_absent` (a live holder) rather than the `get_by_key` probe.
#[cfg(feature = "oltp-integrity")]
#[tokio::test]
async fn insert_rejects_duplicate_primary_key_via_fenced_store() {
    use crate::services::record_store::DirectWalTableRecordStore;
    use crate::services::{FramedTableWalAppender, MemtableRecordStorage};
    use proximadb_cks_local::{LocalWalKeyStore, SyncPolicy};

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let ddl_stmt = parser
        .parse_ddl("CREATE TABLE users (id TEXT NOT NULL, email TEXT NOT NULL, PRIMARY KEY (id));")
        .expect("parse create")
        .expect("ddl");
    ddl.execute(ddl_stmt).await.expect("create table");

    let wal_appender = Arc::new(
        FramedTableWalAppender::open(temp_dir.path().join("pk.wal"))
            .await
            .expect("open WAL"),
    );
    let record_store = Arc::new(DirectWalTableRecordStore::new(
        Arc::new(MemtableRecordStorage::new()),
        wal_appender,
    ));
    let cks = Arc::new(
        LocalWalKeyStore::open(temp_dir.path().join("cks.wal"), SyncPolicy::PerOp)
            .expect("open cks"),
    );
    let dml = DmlService::with_record_store_and_table_write_executor(
        manager.clone(),
        record_store,
        Arc::new(PlannedOnlyTableWriteExecutor::new()),
    )
    .with_conditional_key_store(cks);

    let insert = |sql: &'static str| {
        let p = &parser;
        p.parse_dml(sql).expect("parse dml").expect("dml")
    };

    dml.execute(insert(
        "INSERT INTO users (id, email) VALUES ('u1', 'a@x.com');",
    ))
    .await
    .expect("first insert");

    let err = dml
        .execute(insert(
            "INSERT INTO users (id, email) VALUES ('u1', 'b@x.com');",
        ))
        .await
        .expect_err("duplicate PK must be rejected by the fenced store");
    assert!(
        err.to_string()
            .contains("duplicate key value violates primary key"),
        "unexpected error: {err}"
    );

    // A distinct key still inserts through the fenced path.
    dml.execute(insert(
        "INSERT INTO users (id, email) VALUES ('u3', 'e@x.com');",
    ))
    .await
    .expect("distinct key insert");
}

#[tokio::test]
async fn insert_rejects_duplicate_unique_constraint() {
    use crate::services::{FramedTableWalAppender, MemtableRecordStorage};
    // TD-110: a non-PK UNIQUE column rejects a duplicate value against a
    // committed row AND within one INSERT; NULL tuples are exempt (multiple
    // NULLs allowed); distinct values still insert.

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let ddl_stmt = parser
            .parse_ddl(
                "CREATE TABLE members (id TEXT NOT NULL, email TEXT, PRIMARY KEY (id), UNIQUE (email));",
            )
            .expect("parse create")
            .expect("ddl");
    ddl.execute(ddl_stmt).await.expect("create table");

    let wal_appender = Arc::new(
        FramedTableWalAppender::open(temp_dir.path().join("unique.wal"))
            .await
            .expect("open WAL"),
    );
    let record_store = Arc::new(DirectWalTableRecordStore::new(
        Arc::new(MemtableRecordStorage::new()),
        wal_appender,
    ));
    let dml = dml_over(&manager, record_store);

    let insert = |sql: &'static str| parser.parse_dml(sql).expect("parse dml").expect("dml");

    // First insert succeeds.
    dml.execute(insert(
        "INSERT INTO members (id, email) VALUES ('m1', 'a@x.com');",
    ))
    .await
    .expect("first insert");

    // A different PK but duplicate UNIQUE email is rejected against the committed row.
    let err = dml
        .execute(insert(
            "INSERT INTO members (id, email) VALUES ('m2', 'a@x.com');",
        ))
        .await
        .expect_err("duplicate UNIQUE email must be rejected");
    assert!(
        err.to_string()
            .contains("duplicate key value violates unique constraint"),
        "unexpected error: {err}"
    );

    // A duplicate UNIQUE value within a single INSERT is also rejected.
    let err = dml
        .execute(insert(
            "INSERT INTO members (id, email) VALUES ('m3', 'b@x.com'), ('m4', 'b@x.com');",
        ))
        .await
        .expect_err("within-batch duplicate UNIQUE value must be rejected");
    assert!(
        err.to_string().contains("appears more than once"),
        "unexpected error: {err}"
    );

    // NULL UNIQUE tuples are exempt — multiple NULL emails are allowed.
    dml.execute(insert("INSERT INTO members (id) VALUES ('m5');"))
        .await
        .expect("first NULL email insert");
    dml.execute(insert("INSERT INTO members (id) VALUES ('m6');"))
        .await
        .expect("second NULL email allowed (NULLs exempt from UNIQUE)");

    // A distinct UNIQUE value still inserts.
    dml.execute(insert(
        "INSERT INTO members (id, email) VALUES ('m7', 'c@x.com');",
    ))
    .await
    .expect("distinct UNIQUE value insert");

    // Slice-C increment: a multi-row INSERT where ONE row (amid non-colliding
    // rows) duplicates a committed value is rejected by the single batch scan.
    let err = dml
            .execute(insert(
                "INSERT INTO members (id, email) VALUES ('m8', 'fresh1@x.com'), ('m9', 'c@x.com'), ('m10', 'fresh2@x.com');",
            ))
            .await
            .expect_err("a colliding row anywhere in the batch must be rejected");
    assert!(
        err.to_string()
            .contains("duplicate key value violates unique constraint"),
        "unexpected error: {err}"
    );

    // And a fully-distinct multi-row batch still inserts.
    dml.execute(insert(
        "INSERT INTO members (id, email) VALUES ('m11', 'd@x.com'), ('m12', 'e@x.com');",
    ))
    .await
    .expect("fully-distinct batch insert");
}

#[tokio::test]
async fn unique_index_frees_value_on_delete_and_update() {
    use crate::services::{FramedTableWalAppender, MemtableRecordStorage};
    // TD-110 Slice C: the store-layer UNIQUE index must release a value when
    // its owning row is DELETEd or UPDATEd off it, and re-claim it on the new
    // value — otherwise a duplicate would be wrongly rejected (stale index) or
    // wrongly accepted (missed update). Exercises the index maintenance path
    // (DirectWalTableRecordStore::check_unique_conflict override).

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let ddl_stmt = parser
            .parse_ddl(
                "CREATE TABLE members (id TEXT NOT NULL, email TEXT, PRIMARY KEY (id), UNIQUE (email));",
            )
            .expect("parse create")
            .expect("ddl");
    ddl.execute(ddl_stmt).await.expect("create table");

    let wal_appender = Arc::new(
        FramedTableWalAppender::open(temp_dir.path().join("unique_idx.wal"))
            .await
            .expect("open WAL"),
    );
    let record_store = Arc::new(DirectWalTableRecordStore::new(
        Arc::new(MemtableRecordStorage::new()),
        wal_appender,
    ));
    let dml = dml_over(&manager, record_store);
    let run = |sql: &'static str| parser.parse_dml(sql).expect("parse dml").expect("dml");

    // DELETE frees the value: insert d1=x@x.com, delete it, then d2=x@x.com inserts.
    dml.execute(run(
        "INSERT INTO members (id, email) VALUES ('d1', 'x@x.com');",
    ))
    .await
    .expect("insert d1");
    dml.execute(run("DELETE FROM members WHERE id = 'd1';"))
        .await
        .expect("delete d1");
    dml.execute(run(
        "INSERT INTO members (id, email) VALUES ('d2', 'x@x.com');",
    ))
    .await
    .expect("x@x.com is free after delete — d2 must insert");

    // UPDATE moves a value: u3 holds y@x.com, update it to z@x.com.
    dml.execute(run(
        "INSERT INTO members (id, email) VALUES ('u3', 'y@x.com');",
    ))
    .await
    .expect("insert u3");
    dml.execute(run("UPDATE members SET email = 'z@x.com' WHERE id = 'u3';"))
        .await
        .expect("update u3 email");

    // The vacated value (y@x.com) is now insertable…
    dml.execute(run(
        "INSERT INTO members (id, email) VALUES ('u4', 'y@x.com');",
    ))
    .await
    .expect("y@x.com freed by update — u4 must insert");

    // …and the new value (z@x.com) is now claimed by u3 → rejected.
    let err = dml
        .execute(run(
            "INSERT INTO members (id, email) VALUES ('u5', 'z@x.com');",
        ))
        .await
        .expect_err("z@x.com taken by u3 after update — must be rejected");
    assert!(
        err.to_string()
            .contains("duplicate key value violates unique constraint"),
        "unexpected error: {err}"
    );
}

#[tokio::test]
async fn update_rejects_duplicate_unique_value() {
    use crate::services::{FramedTableWalAppender, MemtableRecordStorage};
    // TD-110: UPDATE that sets a UNIQUE column to a value owned by ANOTHER row
    // is rejected; setting it to the row's OWN current value (or a free value)
    // is allowed (the updated row is excluded from its own conflict check).

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let ddl_stmt = parser
            .parse_ddl(
                "CREATE TABLE members (id TEXT NOT NULL, email TEXT, PRIMARY KEY (id), UNIQUE (email));",
            )
            .expect("parse create")
            .expect("ddl");
    ddl.execute(ddl_stmt).await.expect("create table");

    let wal_appender = Arc::new(
        FramedTableWalAppender::open(temp_dir.path().join("update_unique.wal"))
            .await
            .expect("open WAL"),
    );
    let record_store = Arc::new(DirectWalTableRecordStore::new(
        Arc::new(MemtableRecordStorage::new()),
        wal_appender,
    ));
    let dml = dml_over(&manager, record_store);
    let run = |sql: &'static str| parser.parse_dml(sql).expect("parse dml").expect("dml");

    dml.execute(run(
        "INSERT INTO members (id, email) VALUES ('a', 'a@x.com');",
    ))
    .await
    .expect("insert a");
    dml.execute(run(
        "INSERT INTO members (id, email) VALUES ('b', 'b@x.com');",
    ))
    .await
    .expect("insert b");

    // UPDATE a -> b@x.com (owned by b) must be rejected.
    let err = dml
        .execute(run("UPDATE members SET email = 'b@x.com' WHERE id = 'a';"))
        .await
        .expect_err("UPDATE to another row's unique value must be rejected");
    assert!(
        err.to_string()
            .contains("duplicate key value violates unique constraint"),
        "unexpected error: {err}"
    );

    // UPDATE a -> its OWN current value (a@x.com) is a no-op conflict-wise → allowed.
    dml.execute(run("UPDATE members SET email = 'a@x.com' WHERE id = 'a';"))
        .await
        .expect("UPDATE to the row's own current value must be allowed");

    // UPDATE a -> a free value is allowed.
    dml.execute(run("UPDATE members SET email = 'c@x.com' WHERE id = 'a';"))
        .await
        .expect("UPDATE to a free unique value must be allowed");
}

/// F5 (ADR-072): with the fenced `ConditionalKeyStore` wired, a FOREIGN KEY
/// existence check resolves against the SAME store that fences the parent's PK
/// uniqueness (its `get` — "foreign-key existence checks (phase 2) ride this
/// method"), not the record-store probe. A child whose FK matches a live parent
/// PK inserts; a child referencing an absent parent is rejected by the store.
#[cfg(feature = "oltp-integrity")]
#[tokio::test]
async fn insert_enforces_foreign_key_via_fenced_store() {
    use crate::services::record_store::DirectWalTableRecordStore;
    use crate::services::{FramedTableWalAppender, MemtableRecordStorage};
    use proximadb_cks_local::{LocalWalKeyStore, SyncPolicy};

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    for create in [
        "CREATE TABLE customers (id TEXT NOT NULL, name TEXT, PRIMARY KEY (id));",
        "CREATE TABLE orders (id TEXT NOT NULL, customer_id TEXT, PRIMARY KEY (id), FOREIGN KEY (customer_id) REFERENCES customers (id));",
    ] {
        let stmt = parser
            .parse_ddl(create)
            .expect("parse create")
            .expect("ddl");
        ddl.execute(stmt).await.expect("create table");
    }

    let wal_appender = Arc::new(
        FramedTableWalAppender::open(temp_dir.path().join("fk.wal"))
            .await
            .expect("open WAL"),
    );
    let record_store = Arc::new(DirectWalTableRecordStore::new(
        Arc::new(MemtableRecordStorage::new()),
        wal_appender,
    ));
    let cks = Arc::new(
        LocalWalKeyStore::open(temp_dir.path().join("cks.wal"), SyncPolicy::PerOp)
            .expect("open cks"),
    );
    let dml = DmlService::with_record_store_and_table_write_executor(
        manager.clone(),
        record_store,
        Arc::new(PlannedOnlyTableWriteExecutor::new()),
    )
    .with_conditional_key_store(cks);
    let run = |sql: &'static str| parser.parse_dml(sql).expect("parse dml").expect("dml");

    // Parent PK 'c1' is registered in the fenced store by execute_insert.
    dml.execute(run(
        "INSERT INTO customers (id, name) VALUES ('c1', 'Alice');",
    ))
    .await
    .expect("insert parent customer");
    // Child FK resolves via the CKS `get` → parent present → allowed.
    dml.execute(run(
        "INSERT INTO orders (id, customer_id) VALUES ('o1', 'c1');",
    ))
    .await
    .expect("child referencing a live parent must insert (via the fenced store)");
    // Child FK to an absent parent → CKS `get` returns None → rejected.
    let err = dml
        .execute(run(
            "INSERT INTO orders (id, customer_id) VALUES ('o2', 'c99');",
        ))
        .await
        .expect_err("FK to a missing parent must be rejected via the fenced store");
    assert!(
        err.to_string().contains("FOREIGN KEY"),
        "unexpected error: {err}"
    );
}

/// F5 (ADR-072): a DELETE tombstones the row's PK in the fenced
/// `ConditionalKeyStore`, so the same PK re-inserts afterward. Without the
/// tombstone, `put_if_absent` would see the lingering holder and wrongly reject —
/// so this also proves the delete-side `Identity` matches the insert-side
/// registration exactly (same tenant placeholder + keyspace + typed value).
#[cfg(feature = "oltp-integrity")]
#[tokio::test]
async fn delete_tombstones_pk_in_fenced_store_allowing_reinsert() {
    use crate::services::record_store::DirectWalTableRecordStore;
    use crate::services::{FramedTableWalAppender, MemtableRecordStorage};
    use proximadb_cks_local::{LocalWalKeyStore, SyncPolicy};

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let ddl_stmt = parser
        .parse_ddl("CREATE TABLE users (id TEXT NOT NULL, email TEXT NOT NULL, PRIMARY KEY (id));")
        .expect("parse create")
        .expect("ddl");
    ddl.execute(ddl_stmt).await.expect("create table");

    let wal_appender = Arc::new(
        FramedTableWalAppender::open(temp_dir.path().join("del.wal"))
            .await
            .expect("open WAL"),
    );
    let record_store = Arc::new(DirectWalTableRecordStore::new(
        Arc::new(MemtableRecordStorage::new()),
        wal_appender,
    ));
    let cks = Arc::new(
        LocalWalKeyStore::open(temp_dir.path().join("cks.wal"), SyncPolicy::PerOp)
            .expect("open cks"),
    );
    let dml = DmlService::with_record_store_and_table_write_executor(
        manager.clone(),
        record_store,
        Arc::new(PlannedOnlyTableWriteExecutor::new()),
    )
    .with_conditional_key_store(cks);
    let run = |sql: &'static str| parser.parse_dml(sql).expect("parse dml").expect("dml");

    // Insert u1 (registers the PK in the fenced store).
    dml.execute(run(
        "INSERT INTO users (id, email) VALUES ('u1', 'a@x.com');",
    ))
    .await
    .expect("insert u1");
    // A duplicate before delete is rejected (baseline: the fence is live).
    dml.execute(run(
        "INSERT INTO users (id, email) VALUES ('u1', 'dup@x.com');",
    ))
    .await
    .expect_err("duplicate PK must be rejected while the row is live");
    // Delete u1 — must tombstone the fenced entry.
    dml.execute(run("DELETE FROM users WHERE id = 'u1';"))
        .await
        .expect("delete u1");
    // Re-insert the same PK — must SUCCEED (the tombstone freed the fenced entry;
    // proves the delete-side Identity matched the insert-side registration).
    dml.execute(run(
        "INSERT INTO users (id, email) VALUES ('u1', 'b@x.com');",
    ))
    .await
    .expect("re-inserting a deleted PK must succeed after the tombstone");
}

#[tokio::test]
async fn insert_enforces_foreign_key_reference() {
    use crate::services::{FramedTableWalAppender, MemtableRecordStorage};
    // TD-110: a FOREIGN KEY referencing the parent PK is enforced on INSERT —
    // present parent ok, missing parent rejected, NULL FK exempt; an UPDATE
    // re-checks. Parent + child live in the same store (same-partition).

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    for create in [
        "CREATE TABLE customers (id TEXT NOT NULL, name TEXT, PRIMARY KEY (id));",
        "CREATE TABLE orders (id TEXT NOT NULL, customer_id TEXT, PRIMARY KEY (id), FOREIGN KEY (customer_id) REFERENCES customers (id));",
    ] {
        let stmt = parser
            .parse_ddl(create)
            .expect("parse create")
            .expect("ddl");
        ddl.execute(stmt).await.expect("create table");
    }

    let wal_appender = Arc::new(
        FramedTableWalAppender::open(temp_dir.path().join("fk.wal"))
            .await
            .expect("open WAL"),
    );
    let record_store = Arc::new(DirectWalTableRecordStore::new(
        Arc::new(MemtableRecordStorage::new()),
        wal_appender,
    ));
    let dml = dml_over(&manager, record_store);
    let run = |sql: &'static str| parser.parse_dml(sql).expect("parse dml").expect("dml");

    // Parent row, then a child referencing it — allowed.
    dml.execute(run(
        "INSERT INTO customers (id, name) VALUES ('c1', 'Alice');",
    ))
    .await
    .expect("insert parent customer");
    dml.execute(run(
        "INSERT INTO orders (id, customer_id) VALUES ('o1', 'c1');",
    ))
    .await
    .expect("child referencing existing parent must insert");

    // Child referencing a missing parent — rejected.
    let err = dml
        .execute(run(
            "INSERT INTO orders (id, customer_id) VALUES ('o2', 'c99');",
        ))
        .await
        .expect_err("FK to a missing parent must be rejected");
    assert!(
        err.to_string().contains("violates reference"),
        "unexpected error: {err}"
    );

    // NULL FK (customer_id omitted) is exempt.
    dml.execute(run("INSERT INTO orders (id) VALUES ('o3');"))
        .await
        .expect("NULL foreign key is exempt from the reference check");

    // UPDATE re-checks: pointing an order at a missing parent is rejected.
    let err = dml
        .execute(run(
            "UPDATE orders SET customer_id = 'c99' WHERE id = 'o1';",
        ))
        .await
        .expect_err("UPDATE to a missing FK parent must be rejected");
    assert!(
        err.to_string().contains("violates reference"),
        "unexpected error: {err}"
    );
}

/// SQL UPDATE and DELETE through `DirectWalTableRecordStore` — T9 conformance.
///
/// Verifies that UPDATE rewrites the current visible record and DELETE leaves
/// the row invisible to subsequent scans, both through the canonical WAL path.
#[tokio::test]
async fn direct_record_storage_update_and_delete_conformance() {
    use crate::services::record_store::DirectWalTableRecordStore;
    use crate::services::{FramedTableWalAppender, MemtableRecordStorage};

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let wal_path = temp_dir.path().join("dml-ud.wal");

    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;

    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let create_sql = "CREATE TABLE items (id TEXT NOT NULL, label TEXT, PRIMARY KEY (id));";
    let ddl_stmt = parser
        .parse_ddl(create_sql)
        .expect("parse ddl")
        .expect("ddl stmt");
    ddl.execute(ddl_stmt).await.expect("create table");

    let wal_appender = Arc::new(
        FramedTableWalAppender::open(&wal_path)
            .await
            .expect("open WAL"),
    );
    let record_storage = Arc::new(MemtableRecordStorage::new());
    let record_store = Arc::new(DirectWalTableRecordStore::new(
        record_storage.clone(),
        wal_appender,
    ));
    let dml = dml_over(&manager, record_store);

    // INSERT two rows.
    for (id, label) in [("i1", "alpha"), ("i2", "beta")] {
        let sql = format!(
            "INSERT INTO items (id, label) VALUES ('{}', '{}');",
            id, label
        );
        let stmt = parser
            .parse_dml(&sql)
            .expect("parse insert")
            .expect("dml stmt");
        let r = dml.execute(stmt).await.expect("insert");
        assert!(r.success, "INSERT {id} must succeed");
    }

    // UPDATE i1's label.
    let update_sql = "UPDATE items SET label = 'alpha-updated' WHERE id = 'i1';";
    let update_stmt = parser
        .parse_dml(update_sql)
        .expect("parse update")
        .expect("dml stmt");
    let update_r = dml.execute(update_stmt).await.expect("update");
    assert!(update_r.success, "UPDATE must succeed");

    // Verify the updated label is visible via SELECT projection.
    let after_update = dml
        .select_table_records_with_projection(
            "items",
            &["id".to_string(), "label".to_string()],
            None,
            &[RelationalSelectPredicateInput {
                column_name: "id".to_string(),
                condition: RelationalSelectPredicateCondition::Comparison {
                    operator: RelationalSelectPredicateOperator::Equal,
                    literal: SqlValueLiteral::String("i1".to_string()),
                },
            }],
            None,
        )
        .await
        .expect("select after update");
    assert_eq!(
        after_update.rows.len(),
        1,
        "SELECT must find i1 after update"
    );
    assert_eq!(
        after_update.rows[0][1],
        ProximaValue::String("alpha-updated".to_string()),
        "updated label must be visible"
    );

    // DELETE i2.
    let delete_sql = "DELETE FROM items WHERE id = 'i2';";
    let delete_stmt = parser
        .parse_dml(delete_sql)
        .expect("parse delete")
        .expect("dml stmt");
    let delete_r = dml.execute(delete_stmt).await.expect("delete");
    assert!(delete_r.success, "DELETE must succeed");

    // Verify i2 is no longer returned by a full scan.
    let after_delete = dml
        .select_table_records_with_projection("items", &["id".to_string()], None, &[], None)
        .await
        .expect("select after delete");
    let ids: Vec<&ProximaValue> = after_delete.rows.iter().map(|r| &r[0]).collect();
    assert!(
        !ids.contains(&&ProximaValue::String("i2".to_string())),
        "deleted row must not appear in scan"
    );
    assert_eq!(after_delete.rows.len(), 1, "only i1 must remain");
}

/// A service over a table `inv (id, status, qty)` that holds the first `rows`
/// of four rows. The directory lives as long as the caller keeps it.
async fn inventory(
    rows: usize,
) -> (
    DmlService,
    crate::query::sql_frontend::SqlFrontendParser,
    Arc<CatalogManager>,
    tempfile::TempDir,
) {
    let directory = tempfile::tempdir().expect("tempdir");
    let (manager, dml) = dml_over_wal_table(
        directory.path(),
        "CREATE TABLE inv (id TEXT NOT NULL, status TEXT, qty INT, PRIMARY KEY (id));",
        "inventory.wal",
    )
    .await;
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let all = [
        ("i1", "active", 5),
        ("i2", "active", 15),
        ("i3", "idle", 25),
        ("i4", "idle", 35),
    ];
    for (id, status, qty) in &all[..rows] {
        let insert =
            format!("INSERT INTO inv (id, status, qty) VALUES ('{id}', '{status}', {qty});");
        exec(&dml, &parser, &insert).await;
    }
    (dml, parser, manager, directory)
}

/// Parse and execute one DML statement.
async fn exec(
    dml: &DmlService,
    parser: &crate::query::sql_frontend::SqlFrontendParser,
    sql: &str,
) -> DmlResult {
    let stmt = parser.parse_dml(sql).expect("parse").expect("dml stmt");
    dml.execute(stmt).await.expect("execute")
}

/// The `status` of the row `id` of `table`; `None` where there is no such row.
async fn status_of(dml: &DmlService, table: &str, id: &str) -> Option<String> {
    let selected = dml
        .select_table_records_with_projection(
            table,
            &["id".to_string(), "status".to_string()],
            None,
            &[RelationalSelectPredicateInput {
                column_name: "id".to_string(),
                condition: RelationalSelectPredicateCondition::Comparison {
                    operator: RelationalSelectPredicateOperator::Equal,
                    literal: SqlValueLiteral::String(id.to_string()),
                },
            }],
            None,
        )
        .await
        .expect("select");
    selected.rows.first().map(|row| match &row[1] {
        ProximaValue::String(status) => status.clone(),
        other => format!("{other:?}"),
    })
}

/// UPDATE/DELETE WHERE supports OR / nested groups / BETWEEN / NOT BETWEEN
/// via the resolved predicate tree (reusing the catalog-aware leaf eval), and
/// the PK fast-path stays OR-safe (a PK leaf under OR forces a full scan).
#[tokio::test]
async fn update_delete_support_or_nested_between_where() {
    let (dml, parser, _manager, _dir) = inventory(4).await;

    // (1) OR: status='active' OR qty >= 30 → i1,i2 (active) + i4 (qty 35).
    let r = exec(
        &dml,
        &parser,
        "UPDATE inv SET status = 'archived' WHERE status = 'active' OR qty >= 30;",
    )
    .await;
    assert_eq!(r.rows_affected, 3, "OR union");
    assert_eq!(
        status_of(&dml, "inv", "i1").await.as_deref(),
        Some("archived")
    );
    assert_eq!(
        status_of(&dml, "inv", "i2").await.as_deref(),
        Some("archived")
    );
    assert_eq!(
        status_of(&dml, "inv", "i3").await.as_deref(),
        Some("idle"),
        "untouched"
    );
    assert_eq!(
        status_of(&dml, "inv", "i4").await.as_deref(),
        Some("archived")
    );

    // (2) BETWEEN on an INT column (catalog-aware): qty 20..30 → i3 only.
    let r = exec(
        &dml,
        &parser,
        "UPDATE inv SET status = 'mid' WHERE qty BETWEEN 20 AND 30;",
    )
    .await;
    assert_eq!(r.rows_affected, 1, "BETWEEN matches i3 (qty 25)");
    assert_eq!(status_of(&dml, "inv", "i3").await.as_deref(), Some("mid"));

    // (3) NOT BETWEEN: qty outside 10..30 → i1 (5) and i4 (35).
    let r = exec(
        &dml,
        &parser,
        "UPDATE inv SET status = 'extreme' WHERE qty NOT BETWEEN 10 AND 30;",
    )
    .await;
    assert_eq!(r.rows_affected, 2, "NOT BETWEEN matches i1 + i4");
    assert_eq!(
        status_of(&dml, "inv", "i1").await.as_deref(),
        Some("extreme")
    );
    assert_eq!(
        status_of(&dml, "inv", "i4").await.as_deref(),
        Some("extreme")
    );

    // (4) Nested + PK-under-OR safety: id='i2' OR (status='extreme' AND qty < 10)
    // → i2 (PK) + i1 (extreme AND qty 5<10). The PK leaf under OR must NOT
    // shortcut to fetching only i2 and miss i1.
    let r = exec(
        &dml,
        &parser,
        "DELETE FROM inv WHERE id = 'i2' OR (status = 'extreme' AND qty < 10);",
    )
    .await;
    assert_eq!(
        r.rows_affected, 2,
        "i2 (pk) + i1 (nested) — PK fast-path stayed OR-safe"
    );
    assert_eq!(
        status_of(&dml, "inv", "i1").await,
        None,
        "i1 deleted via nested branch"
    );
    assert_eq!(
        status_of(&dml, "inv", "i2").await,
        None,
        "i2 deleted via PK branch"
    );
    assert_eq!(
        status_of(&dml, "inv", "i3").await.as_deref(),
        Some("mid"),
        "i3 survives"
    );
    assert_eq!(
        status_of(&dml, "inv", "i4").await.as_deref(),
        Some("extreme"),
        "i4 survives"
    );
}

/// SELECT WHERE supports OR / mixed-AND-OR / nested groups / NOT IN through
/// the same resolved predicate tree as UPDATE/DELETE, pushed into the record
/// scan via `select_table_records_with_projection_where`. The PK fast-path
/// stays OR-safe (a PK leaf under OR forces a full scan), and nested groups
/// are NOT flattened.
#[tokio::test]
async fn select_where_supports_or_nested_and_pk_or_safety() {
    let (dml, parser, _manager, _dir) = inventory(4).await;

    // Run a full SELECT string through the WhereClause-tree path; return the
    // chosen access path, the route-metadata predicate_count (tree leaf count),
    // and the sorted matching ids.
    async fn run(
        dml: &DmlService,
        parser: &crate::query::sql_frontend::SqlFrontendParser,
        sql: &str,
        limit: Option<usize>,
    ) -> (RelationalSelectAccessPath, usize, Vec<String>) {
        let where_clause = parser.parse_select_where_clause(sql).expect("parse where");
        let res = dml
            .select_table_records_with_projection_where(
                "inv",
                &["id".to_string()],
                limit,
                where_clause.as_ref(),
                None,
            )
            .await
            .expect("select");
        let mut ids: Vec<String> = res
            .rows
            .iter()
            .map(|row| match &row[0] {
                ProximaValue::String(s) => s.clone(),
                other => format!("{other:?}"),
            })
            .collect();
        ids.sort();
        (
            res.route_metadata.access_path,
            res.route_metadata.predicate_count,
            ids,
        )
    }

    // (1) OR union: status='active' OR qty >= 30 → i1,i2 (active) + i4 (35).
    // predicate_count = 2 leaves.
    let (path, pc, ids) = run(
        &dml,
        &parser,
        "SELECT id FROM inv WHERE status = 'active' OR qty >= 30",
        None,
    )
    .await;
    assert_eq!(path, RelationalSelectAccessPath::TableScan);
    assert_eq!(pc, 2, "route-metadata predicate_count == tree leaf count");
    assert_eq!(ids, vec!["i1", "i2", "i4"], "OR union");

    // (2) PK-under-OR safety: id='i2' OR status='idle'. The PK leaf must NOT
    // shortcut to a point lookup that misses the idle rows.
    let (path, _pc, ids) = run(
        &dml,
        &parser,
        "SELECT id FROM inv WHERE id = 'i2' OR status = 'idle'",
        None,
    )
    .await;
    assert_eq!(
        path,
        RelationalSelectAccessPath::TableScan,
        "PK leaf under OR must force a full scan"
    );
    assert_eq!(ids, vec!["i2", "i3", "i4"]);

    // (3) PK fast-path + full-predicate re-check: id IN (i1,i2,i3) AND
    // status='active' → only i1,i2 (i3 is idle and is dropped by the re-check).
    let (path, _pc, ids) = run(
        &dml,
        &parser,
        "SELECT id FROM inv WHERE id IN ('i1','i2','i3') AND status = 'active'",
        None,
    )
    .await;
    assert_eq!(path, RelationalSelectAccessPath::PrimaryKeyLookup);
    assert_eq!(ids, vec!["i1", "i2"]);

    // (4) Nested grouping must NOT flatten: status='idle' AND (qty < 30 OR
    // id='i1') → i3 only. Flattening to `idle AND qty<30 AND id='i1'` would
    // wrongly return zero rows. predicate_count = 3 leaves.
    let (path, pc, ids) = run(
        &dml,
        &parser,
        "SELECT id FROM inv WHERE status = 'idle' AND (qty < 30 OR id = 'i1')",
        None,
    )
    .await;
    assert_eq!(path, RelationalSelectAccessPath::TableScan);
    assert_eq!(pc, 3, "AND of [idle, OR(qty<30, id=i1)] has 3 leaves");
    assert_eq!(ids, vec!["i3"]);

    // (4b) OR-under-AND, no PK predicate → full scan, not flattened:
    // (status='active' OR qty >= 30) AND qty < 20 → {i1,i2,i4} ∩ {i1,i2} = i1,i2.
    let (path, _pc, ids) = run(
        &dml,
        &parser,
        "SELECT id FROM inv WHERE (status = 'active' OR qty >= 30) AND qty < 20",
        None,
    )
    .await;
    assert_eq!(path, RelationalSelectAccessPath::TableScan);
    assert_eq!(ids, vec!["i1", "i2"], "(a OR b) AND c grouping preserved");

    // (5) NOT IN mixed with OR over a never-true branch: qty NOT IN (5,15) OR
    // status IS NULL → i3,i4 (no row has a NULL status).
    let (_path, _pc, ids) = run(
        &dml,
        &parser,
        "SELECT id FROM inv WHERE qty NOT IN (5, 15) OR status IS NULL",
        None,
    )
    .await;
    assert_eq!(ids, vec!["i3", "i4"]);

    // (5b) NOT BETWEEN: qty outside 10..30 → i1 (5) and i4 (35).
    let (_path, _pc, ids) = run(
        &dml,
        &parser,
        "SELECT id FROM inv WHERE qty NOT BETWEEN 10 AND 30",
        None,
    )
    .await;
    assert_eq!(ids, vec!["i1", "i4"], "NOT BETWEEN matches the extremes");

    // (6) LIMIT honored on the OR scan path.
    let (_path, _pc, ids) = run(
        &dml,
        &parser,
        "SELECT id FROM inv WHERE status = 'active' OR status = 'idle'",
        Some(2),
    )
    .await;
    assert_eq!(ids.len(), 2, "limit pushed into the predicate scan");

    // (7) No WHERE → scan all rows.
    let (path, pc, ids) = run(&dml, &parser, "SELECT id FROM inv", None).await;
    assert_eq!(path, RelationalSelectAccessPath::TableScan);
    assert_eq!(pc, 0, "no WHERE → zero predicate leaves");
    assert_eq!(ids, vec!["i1", "i2", "i3", "i4"]);
}

/// TD-127: a single-column equality / IN-list on a non-PK secondary-indexed
/// column is answered by the OLTP secondary index (`SecondaryIndexLookup`),
/// not a full `TableScan`, and returns exactly the rows the scan would — while
/// the kill-switch falls back to a scan with identical rows. The schema is
/// registered programmatically because no DDL surface declares secondary
/// indexes yet (a noted follow-on — until a `CREATE INDEX` DDL lands, the
/// Volcano relational stack's `SecondaryLookup` path is correct-but-dormant);
/// the cataloged `secondary_indexes` survive the `ObjectSchema` round-trip, so
/// the read path sees them. This test also covers the Volcano-pipeline
/// forwarders `secondary_lookup_relational` (TD-127) and
/// `point_lookup_batch_relational` (TD-128), which reuse this same index +
/// `get_by_key` path.
#[tokio::test]
#[serial_test::serial]
async fn select_where_uses_secondary_index_for_nonpk_name_and_file() {
    use proximadb_catalog::{
        CatalogColumn, CatalogIndex, CatalogIndexType, CatalogStorageSpecialization,
        CatalogTableSchema, RelationalCapabilities,
    };
    use proximadb_data_model::ProximaType;

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let wal_path = temp_dir.path().join("dml-secondary-index.wal");
    let manager = Arc::new(CatalogManager::new());
    manager
        .create_native_catalog("native", temp_dir.path().to_string_lossy().as_ref())
        .await
        .expect("native catalog");

    // Register a `code_symbol` table with non-unique secondary indexes on the
    // code-graph lookup columns (`name`, `file`), PK `oid`.
    let (catalog, table_id) = manager
        .resolve_table_scoped("code_symbol", None)
        .await
        .expect("resolve table");
    if !catalog
        .namespace_exists(&table_id.namespace)
        .await
        .expect("namespace_exists")
    {
        catalog
            .create_namespace_for_tenant(&table_id.namespace, HashMap::new(), None)
            .await
            .expect("create namespace");
    }
    let schema = CatalogTableSchema::new(&table_id.name)
        .with_column(CatalogColumn::new(1, "oid", ProximaType::String).nullable(false))
        .with_column(CatalogColumn::new(2, "name", ProximaType::String))
        .with_column(CatalogColumn::new(3, "file", ProximaType::String))
        .with_primary_key(vec!["oid".to_string()])
        .with_storage_specialization(CatalogStorageSpecialization::PaxOltp)
        .with_relational_capabilities(RelationalCapabilities {
            primary_key: vec!["oid".to_string()],
            secondary_indexes: vec![
                CatalogIndex::new(
                    "sym_name_idx",
                    vec!["name".to_string()],
                    CatalogIndexType::Hash,
                ),
                CatalogIndex::new(
                    "sym_file_idx",
                    vec!["file".to_string()],
                    CatalogIndexType::Hash,
                ),
            ],
            ..Default::default()
        });
    catalog
        .create_table(&table_id, schema)
        .await
        .expect("register table");

    let dml = wal_dml(&manager, &wal_path).await;

    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    for (oid, name, file) in [
        ("s1", "parse", "a.rs"),
        ("s2", "parse", "b.rs"),
        ("s3", "emit", "b.rs"),
        ("s4", "emit", "c.rs"),
    ] {
        let stmt = parser
            .parse_dml(&format!(
                "INSERT INTO code_symbol (oid, name, file) VALUES ('{oid}', '{name}', '{file}');"
            ))
            .expect("parse insert")
            .expect("insert stmt");
        dml.execute(stmt).await.expect("insert");
    }

    async fn run(
        dml: &DmlService,
        parser: &crate::query::sql_frontend::SqlFrontendParser,
        sql: &str,
    ) -> (RelationalSelectAccessPath, Vec<String>) {
        let where_clause = parser.parse_select_where_clause(sql).expect("parse where");
        let res = dml
            .select_table_records_with_projection_where(
                "code_symbol",
                &["oid".to_string()],
                None,
                where_clause.as_ref(),
                None,
            )
            .await
            .expect("select");
        let mut ids: Vec<String> = res
            .rows
            .iter()
            .map(|row| match &row[0] {
                ProximaValue::String(s) => s.clone(),
                other => format!("{other:?}"),
            })
            .collect();
        ids.sort();
        (res.route_metadata.access_path, ids)
    }

    // Equality on the indexed non-PK `name` → secondary-index lookup, both rows.
    let (path, ids) = run(
        &dml,
        &parser,
        "SELECT oid FROM code_symbol WHERE name = 'parse'",
    )
    .await;
    assert_eq!(path, RelationalSelectAccessPath::SecondaryIndexLookup);
    assert_eq!(ids, vec!["s1", "s2"]);

    // IN-list on the indexed `file` → secondary-index lookup, union a.rs + c.rs.
    let (path, ids) = run(
        &dml,
        &parser,
        "SELECT oid FROM code_symbol WHERE file IN ('a.rs', 'c.rs')",
    )
    .await;
    assert_eq!(path, RelationalSelectAccessPath::SecondaryIndexLookup);
    assert_eq!(ids, vec!["s1", "s4"]);

    // The index narrows; the FULL predicate still decides: name='parse' AND
    // file='b.rs' → only s2 (s1 is a.rs, dropped by the re-check).
    let (path, ids) = run(
        &dml,
        &parser,
        "SELECT oid FROM code_symbol WHERE name = 'parse' AND file = 'b.rs'",
    )
    .await;
    assert_eq!(path, RelationalSelectAccessPath::SecondaryIndexLookup);
    assert_eq!(ids, vec!["s2"]);

    // Kill-switch → scan fallback with identical rows.
    // SAFETY: single-threaded test; restored immediately after the probe.
    unsafe { std::env::set_var("PROXIMADB_SECONDARY_INDEX_DISABLE", "1") };
    let (path, ids) = run(
        &dml,
        &parser,
        "SELECT oid FROM code_symbol WHERE name = 'parse'",
    )
    .await;
    unsafe { std::env::remove_var("PROXIMADB_SECONDARY_INDEX_DISABLE") };
    assert_eq!(path, RelationalSelectAccessPath::TableScan);
    assert_eq!(ids, vec!["s1", "s2"], "scan fallback returns the same rows");

    // TD-127: the Volcano-pipeline forwarder `secondary_lookup_relational`
    // reuses the same index + `get_by_key` path and returns FULL projected
    // rows for each live candidate. `name='emit'` → s3,s4.
    let mut got: Vec<String> = dml
        .secondary_lookup_relational("code_symbol", "name", &["emit".to_string()], None)
        .await
        .expect("secondary lookup")
        .expect("name is indexed → Some(rows)")
        .into_iter()
        .map(|row| match &row[0] {
            ProximaValue::String(s) => s.clone(),
            other => format!("{other:?}"),
        })
        .collect();
    got.sort();
    assert_eq!(
        got,
        vec!["s3", "s4"],
        "secondary_lookup_relational candidates"
    );

    // A non-indexed column → Ok(None) (the Volcano executor falls back to a
    // full scan + residual filter).
    let none = dml
        .secondary_lookup_relational("code_symbol", "oid", &["s1".to_string()], None)
        .await
        .expect("secondary lookup on non-indexed column");
    assert!(none.is_none(), "non-indexed column → None (scan fallback)");

    // TD-128: the discrete-batch forwarder `point_lookup_batch_relational`
    // reuses `get_by_key` per key and returns FULL rows for the hits only
    // (the missing key is absent).
    let mut batch: Vec<String> = dml
        .point_lookup_batch_relational(
            "code_symbol",
            &["s1".to_string(), "s3".to_string(), "missing".to_string()],
            None,
        )
        .await
        .expect("point batch lookup")
        .into_iter()
        .map(|row| match &row[0] {
            ProximaValue::String(s) => s.clone(),
            other => format!("{other:?}"),
        })
        .collect();
    batch.sort();
    assert_eq!(
        batch,
        vec!["s1", "s3"],
        "batch lookup returns hits, omits miss"
    );
}

/// `scan_table_relational` (PATH B reader backend) pushes the output
/// projection + a full-row predicate + limit into the record-store scan.
#[tokio::test]
async fn scan_table_relational_pushes_projection_predicate_limit() {
    let (dml, _parser, _manager, _dir) = inventory(4).await;

    // (a) No predicate / no projection → all rows, full column order [id,status,qty].
    let (schema, rows) = dml
        .scan_table_relational(
            "inv",
            None,
            None,
            None,
            None,
            proximadb_runtime::PortIdentity::anonymous(),
        )
        .await
        .expect("scan all");
    assert_eq!(schema.columns.len(), 3);
    assert_eq!(rows.len(), 4);
    assert!(rows.iter().all(|r| r.len() == 3));

    // (b) Predicate over the FULL row: status (ordinal 1) == 'active' → i1,i2.
    let pred = |row: &[ProximaValue]| -> Result<bool, ExprError> {
        Ok(matches!(&row[1], ProximaValue::String(s) if s == "active"))
    };
    let (_s, rows) = dml
        .scan_table_relational(
            "inv",
            None,
            Some(&pred),
            None,
            None,
            proximadb_runtime::PortIdentity::anonymous(),
        )
        .await
        .expect("scan predicate");
    let mut ids: Vec<String> = rows
        .iter()
        .map(|r| match &r[0] {
            ProximaValue::String(s) => s.clone(),
            other => format!("{other:?}"),
        })
        .collect();
    ids.sort();
    assert_eq!(ids, vec!["i1", "i2"], "predicate filters to active rows");

    // (b2) ADR-043 Invariant 1: a predicate that errors is surfaced as a hard
    // error, NEVER silently dropped to an empty result.
    let failing_pred = |_row: &[ProximaValue]| -> Result<bool, ExprError> {
        Err(ExprError::UnknownFunction {
            name: "does_not_exist".to_string(),
        })
    };
    let err = dml
        .scan_table_relational(
            "inv",
            None,
            Some(&failing_pred),
            None,
            None,
            proximadb_runtime::PortIdentity::anonymous(),
        )
        .await
        .expect_err("a predicate eval error must surface, not silently drop rows");
    assert!(
        err.to_string().contains("predicate evaluation failed"),
        "expected a loud predicate error, got: {err}"
    );

    // (c) Output projection narrows + orders columns → just [status].
    let cols = vec!["status".to_string()];
    let (_s, rows) = dml
        .scan_table_relational(
            "inv",
            Some(&cols),
            None,
            None,
            None,
            proximadb_runtime::PortIdentity::anonymous(),
        )
        .await
        .expect("scan projection");
    assert_eq!(rows.len(), 4);
    assert!(rows.iter().all(|r| r.len() == 1));

    // (d) Limit caps the result.
    let (_s, rows) = dml
        .scan_table_relational(
            "inv",
            None,
            None,
            Some(2),
            None,
            proximadb_runtime::PortIdentity::anonymous(),
        )
        .await
        .expect("scan limit");
    assert_eq!(rows.len(), 2, "limit caps the scan");
}

/// The data files the latest Iceberg snapshot of a published `{prefix}` (the
/// catalog location without the root URL, ending in `/data`) names.
async fn published_data_files(
    bridge: &proximadb_iceberg_engine::IcebergObjectStoreBridge,
    data_prefix: &str,
) -> Vec<object_store::path::Path> {
    let table_prefix = data_prefix.strip_suffix("/data").expect("data location");
    let metadata_prefix = format!("{table_prefix}/metadata");
    let version = bridge
        .latest_metadata_version(&metadata_prefix)
        .await
        .expect("metadata log")
        .expect("a committed snapshot");
    // The DV-aware listing: an incremental publication's snapshot carries
    // deletion vectors, which the strict `read_iceberg_snapshot` refuses.
    // Its data files are the same either way.
    bridge
        .read_iceberg_snapshot_files(&metadata_prefix, version)
        .await
        .expect("read snapshot")
        .data_files
}

/// P3.2: `materialize_table_to_parquet` snapshots the table's rows to a Parquet
/// object on the bridge AND flips the catalog layout to Parquet/ProjectionPublication
/// at the published location, so the OLAP router will treat it as Parquet-backed.
#[tokio::test]
async fn materialize_table_writes_parquet_and_flips_catalog_layout() {
    use futures::StreamExt;
    use proximadb_iceberg_engine::IcebergObjectStoreBridge;

    let (dml, _parser, manager, _dir) = inventory(3).await;

    // A shared in-memory bridge: we reuse the SAME handle to read the snapshot
    // back (from_url("memory://") would open a fresh, empty store).
    let bridge = Arc::new(IcebergObjectStoreBridge::from_url("memory:///warehouse").unwrap());

    let location = dml
        .materialize_table_to_parquet(&*bridge, "memory:///warehouse", "inv", None)
        .await
        .expect("materialize");

    // The published location is the tenant-isolated base URL in the single
    // canonical DrPath layout (`data/{tenant}/{namespace_id}/{table}`) — the
    // no-tenant path is just a degenerate multi-tenant under `default_tenant` and
    // the namespace's own (rename-stable) `namespace_id`, no legacy fork.
    assert!(
        location.starts_with("memory:///warehouse/data/default_tenant/ns_")
            && is_table_data(&location),
        "embedded materialize must use the canonical DrPath layout: {location}"
    );

    // The Parquet snapshot landed where the OLAP reader lists `{location}/*.parquet`
    // (ADR-059: `location` is the dir where the parquet files are IMMEDIATE
    // children), and reads back all three rows. Derive the prefix from the
    // resolved location so the read tracks the real (opaque) namespace_id.
    let prefix = location
        .strip_prefix("memory:///warehouse/")
        .expect("location under warehouse root");
    let mut total = 0usize;
    for data_object in published_data_files(&bridge, prefix).await {
        assert!(
            data_object.as_ref().starts_with(prefix),
            "the snapshot names files under the published location: {data_object}"
        );
        let mut stream = bridge
            .read_parquet_batches(
                &data_object,
                Arc::new(arrow_schema::Schema::empty()),
                1024,
                None,
            )
            .await
            .expect("read materialized parquet");
        while let Some(batch) = stream.next().await {
            total += batch.expect("batch").num_rows();
        }
    }
    assert_eq!(total, 3, "all rows materialized into the snapshot");

    // TD-USUB-4: publication is ADDITIVE. A freshly created table already carries one
    // `InternalCanonical`/`ProximaBlock` layout, and publication previously *replaced*
    // it — so the catalog forgot the table was natively backed at all. The table now
    // records BOTH its native landing layout and the published Parquet projection,
    // which is what makes multi-representation — and therefore cost-based routing —
    // expressible (ADR-094 Decision 2).
    let (catalog, id) = manager.resolve_table("inv").await.expect("resolve");
    let schema = catalog.get_table(&id).await.expect("get table");
    assert_eq!(
        schema.storage_layouts.len(),
        2,
        "publication must ADD the projection, not replace the native layout"
    );
    assert!(
        schema.storage_layouts.iter().any(|l| matches!(
            l.physical_format,
            proximadb_catalog::CatalogPhysicalFormat::ProximaBlock
        )),
        "the native ProximaBlock layout must survive publication"
    );

    // The published Parquet projection is present at the location — this is what
    // `catalog_table_is_parquet_backed` finds, so OLAP routing is unaffected.
    let published = schema
        .storage_layouts
        .iter()
        .find(|l| {
            matches!(
                l.physical_format,
                proximadb_catalog::CatalogPhysicalFormat::Parquet
            )
        })
        .expect("a published Parquet layout must exist");
    assert!(matches!(
        published.authority,
        proximadb_catalog::CatalogAuthorityMode::ProjectionPublication
    ));
    assert_eq!(published.location.as_deref(), Some(location.as_str()));
}

/// P3.3: `ALTER TABLE … MATERIALIZE` routed through DdlService + a wired
/// DmlTableMaterializer flips the catalog layout; an unwired DdlService errors cleanly.
#[tokio::test]
async fn alter_table_materialize_via_ddl_flips_catalog_layout() {
    use crate::services::record_store::DirectWalTableRecordStore;
    use crate::services::{FramedTableWalAppender, MemtableRecordStorage};
    use proximadb_iceberg_engine::IcebergObjectStoreBridge;

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let wal_path = temp_dir.path().join("dml-mat-ddl.wal");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let ddl_stmt = parser
        .parse_ddl("CREATE TABLE inv (id TEXT NOT NULL, status TEXT, qty INT, PRIMARY KEY (id));")
        .expect("parse ddl")
        .expect("ddl stmt");
    ddl.execute(ddl_stmt).await.expect("create table");
    let record_store = Arc::new(DirectWalTableRecordStore::new(
        Arc::new(MemtableRecordStorage::new()),
        Arc::new(
            FramedTableWalAppender::open(&wal_path)
                .await
                .expect("open WAL"),
        ),
    ));
    let dml = Arc::new(DmlService::with_record_store_and_table_write_executor(
        manager.clone(),
        record_store,
        Arc::new(PlannedOnlyTableWriteExecutor::new()),
    ));
    for (id, status, qty) in [("i1", "active", 5), ("i2", "idle", 25)] {
        let stmt = parser
            .parse_dml(&format!(
                "INSERT INTO inv (id, status, qty) VALUES ('{id}', '{status}', {qty});"
            ))
            .expect("parse insert")
            .expect("insert stmt");
        dml.execute(stmt).await.expect("insert");
    }

    // Wire a materializer (DmlService + bridge) into a DdlService and run the trigger.
    let bridge = Arc::new(IcebergObjectStoreBridge::from_url("memory:///wh").unwrap());
    let materializer = Arc::new(DmlTableMaterializer::new(
        dml.clone(),
        bridge.clone(),
        "memory:///wh",
    ));
    let ddl_mat = DdlService::new(manager.clone()).with_materializer(materializer);
    ddl_mat
        .execute(DdlStatement::MaterializeTable {
            name: "inv".to_string(),
        })
        .await
        .expect("materialize via DDL");

    // TD-USUB-4: the published Parquet projection is ADDED alongside the table's
    // native landing layout, not substituted for it — so this looks the projection up
    // by format rather than assuming it is the only (or first) entry.
    let (catalog, id) = manager.resolve_table("inv").await.expect("resolve");
    let schema = catalog.get_table(&id).await.expect("get table");
    let published = schema
        .storage_layouts
        .iter()
        .find(|l| {
            matches!(
                l.physical_format,
                proximadb_catalog::CatalogPhysicalFormat::Parquet
            )
        })
        .expect("a published Parquet layout must exist after MATERIALIZE");
    assert!(matches!(
        published.authority,
        proximadb_catalog::CatalogAuthorityMode::ProjectionPublication
    ));
    assert!(
        schema.storage_layouts.iter().any(|l| matches!(
            l.physical_format,
            proximadb_catalog::CatalogPhysicalFormat::ProximaBlock
        )),
        "the native ProximaBlock layout must survive publication"
    );

    // A DdlService WITHOUT a materializer rejects the statement cleanly.
    let ddl_bare = DdlService::new(manager.clone());
    assert!(
        ddl_bare
            .execute(DdlStatement::MaterializeTable {
                name: "inv".to_string()
            })
            .await
            .is_err(),
        "MATERIALIZE without a configured materializer must error"
    );
}

/// The materialize tests' fixture: a native catalog and a table WAL (named
/// `wal_name`) in `temp_dir`, with the DDL service, the SQL parser and a DML
/// service over them. One copy: four tests used to spell it out.
async fn materialize_fixture(
    temp_dir: &tempfile::TempDir,
    wal_name: &str,
) -> (
    DdlService,
    crate::query::sql_frontend::SqlFrontendParser,
    DmlService,
) {
    let wal_path = temp_dir.path().join(wal_name);
    let manager = Arc::new(CatalogManager::new());
    manager
        .create_native_catalog("native", temp_dir.path().to_string_lossy().as_ref())
        .await
        .expect("native catalog");
    let ddl = DdlService::new(manager.clone());
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let dml = wal_dml(&manager, &wal_path).await;
    (ddl, parser, dml)
}

/// TD-113: the same table name materialized under two different request
/// tenants lands under disjoint, tenant-isolated object prefixes — never
/// co-mingled under the `default_tenant` placeholder. CREATE + INSERT +
/// MATERIALIZE are all tenant-scoped (TD-064), so each tenant owns its row
/// and its snapshot prefix.
#[tokio::test]
async fn materialize_is_tenant_isolated_by_request_tenant() {
    use proximadb_iceberg_engine::IcebergObjectStoreBridge;

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (ddl, parser, dml) = materialize_fixture(&temp_dir, "dml-mat-tenant.wal").await;
    let bridge = Arc::new(IcebergObjectStoreBridge::from_url("memory:///wh").unwrap());

    let mut locations = Vec::new();
    for tenant in ["acmecorp", "globexco"] {
        let tctx = TenantContext::for_tenant_id(tenant);
        let create = parser
            .parse_ddl("CREATE TABLE inv (id TEXT NOT NULL, qty INT, PRIMARY KEY (id));")
            .expect("parse ddl")
            .expect("ddl stmt");
        ddl.execute_scoped(create, Some(tenant))
            .await
            .expect("create table");
        // Distinct PK per tenant: this low-level DirectWalTableRecordStore is
        // not row-partitioned by tenant (that is TD-064's routing store), and
        // TD-113 only governs the object prefix, not row isolation here.
        let insert = parser
            .parse_dml(&format!(
                "INSERT INTO inv (id, qty) VALUES ('{tenant}', 5);"
            ))
            .expect("parse insert")
            .expect("insert stmt");
        dml.execute_scoped(insert, Some(&tctx))
            .await
            .expect("insert");
        let loc = dml
            .materialize_table_to_parquet(&*bridge, "memory:///wh", "inv", Some(&tctx))
            .await
            .expect("materialize");
        assert!(
            loc.contains(&format!("/{tenant}/")),
            "location must carry the tenant segment: {loc}"
        );
        assert!(
            !loc.contains("default_tenant"),
            "location must not use the default_tenant placeholder: {loc}"
        );
        locations.push(loc);
    }
    assert_ne!(
        locations[0], locations[1],
        "two tenants must materialize to disjoint prefixes"
    );
}

/// ADR-100 D3 (PR-2 review F4): a materialize publication is its TABLE's work.
/// Through the real object-store bridge, the S3 leaf and the metering
/// connector, every provider entry of a tenant's MATERIALIZE belongs to that
/// tenant — its metadata GC included — and none to the tenant that issued the
/// statement: another tenant's request materializing the table (the shape of an
/// administrator's) bills nothing to the requester. Detached from any request
/// the publication still has its owner (strict mode is on: unscoped would fail).
#[tokio::test]
#[serial_test::serial(adr100_operator_line)]
async fn a_materialize_publication_is_owned_by_its_table() -> Result<()> {
    use crate::metrics::consumption_metrics::install_billing_observer;
    use crate::observability::io_trace;
    use crate::testing::fake_provider_store;
    use proximadb_object_store::fake_provider::FakeProvider;

    install_billing_observer();
    let fake = FakeProvider::new();
    let root = "s3://materialize-meter";
    let store = fake_provider_store("materialize-meter", &fake, Some(true));
    let bridge =
        Arc::new(IcebergObjectStoreBridge::new(ProximaObjectStore::new(store)).with_root_url(root));

    let temp_dir = tempfile::tempdir()?;
    let (ddl, parser, dml) = materialize_fixture(&temp_dir, "dml-mat-owner.wal").await;
    let (owner, requester) = ("acmecorp", "globexco");
    for tenant in [owner, requester] {
        let create = parser
            .parse_ddl("CREATE TABLE inv (id TEXT NOT NULL, qty INT, PRIMARY KEY (id));")
            .expect("parse ddl")
            .expect("ddl stmt");
        ddl.execute_scoped(create, Some(tenant))
            .await
            .expect("create table");
        let insert = parser
            .parse_dml(&format!(
                "INSERT INTO inv (id, qty) VALUES ('{tenant}', 5);"
            ))
            .expect("parse insert")
            .expect("insert stmt");
        let tctx = TenantContext::for_tenant_id(tenant);
        dml.execute_scoped(insert, Some(&tctx))
            .await
            .expect("insert");
    }

    let family = crate::testing::provider_family_by_owner;
    let owner_ctx = TenantContext::for_tenant_id(owner);
    let before = family();
    async fn materialize(
        dml: &DmlService,
        bridge: &IcebergObjectStoreBridge,
        root: &str,
        owner_ctx: &TenantContext,
        tenant: Option<&str>,
    ) {
        let published = match tenant {
            // Another tenant's request materializes the owner's table.
            Some(requester) => {
                io_trace::instrument(
                    Some(requester.to_string()),
                    "pgwire.ddl",
                    dml.materialize_table_to_parquet(bridge, root, "inv", Some(owner_ctx)),
                )
                .await
            }
            // Detached: no request scope at all.
            None => {
                assert!(io_trace::current_handle().is_none());
                dml.materialize_table_to_parquet(bridge, root, "inv", Some(owner_ctx))
                    .await
            }
        };
        published.expect("the publication succeeds: no unscoped request under strict mode");
    }
    materialize(&dml, &bridge, root, &owner_ctx, None).await;
    materialize(&dml, &bridge, root, &owner_ctx, Some(requester)).await;
    let after = family();
    let delta: std::collections::BTreeMap<_, _> = after
        .iter()
        .filter_map(|(key, requests)| {
            let added = requests.saturating_sub(before.get(key).copied().unwrap_or(0));
            (added > 0).then(|| (key.clone(), added))
        })
        .collect();

    let total: u64 = delta.values().sum();
    assert!(
        total > 0,
        "the publications reached the provider: {delta:?}"
    );
    for ((tenant, reason), _) in &delta {
        assert!(
            tenant == owner && reason.is_empty(),
            "every provider entry of the publication is the table owner's, never the requester's \
             and never the operator line's: {delta:?}"
        );
    }
    Ok(())
}

/// TD-113 Phase 2: DrPath is the canonical layout, so the snapshot prefix uses the
/// rename-stable opaque `namespace_id` (`data/{tenant}/{ns_<uuid>}/{table}`) instead
/// of the human namespace path whenever the namespace has a `namespace_id` — driven
/// by the catalog (no env flag).
#[tokio::test]
async fn materialize_drpath_layout_uses_opaque_namespace_id() {
    use proximadb_iceberg_engine::IcebergObjectStoreBridge;

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (ddl, parser, dml) = materialize_fixture(&temp_dir, "dml-mat-drpath.wal").await;
    let create = parser
        .parse_ddl("CREATE TABLE inv (id TEXT NOT NULL, qty INT, PRIMARY KEY (id));")
        .expect("parse ddl")
        .expect("ddl stmt");
    ddl.execute_scoped(create, Some("acmecorp"))
        .await
        .expect("create table");
    let tctx = TenantContext::for_tenant_id("acmecorp");
    let insert = parser
        .parse_dml("INSERT INTO inv (id, qty) VALUES ('i1', 5);")
        .expect("parse insert")
        .expect("insert stmt");
    dml.execute_scoped(insert, Some(&tctx))
        .await
        .expect("insert");

    let bridge = Arc::new(IcebergObjectStoreBridge::from_url("memory:///wh").unwrap());
    let loc = dml
        .materialize_table_to_parquet(&*bridge, "memory:///wh", "inv", Some(&tctx))
        .await
        .expect("materialize (drpath)");

    assert!(
        loc.starts_with("memory:///wh/data/acmecorp/ns_"),
        "drpath layout must use the opaque namespace_id: {loc}"
    );
    assert!(is_table_data(&loc), "loc={loc}");
    assert!(!loc.contains("default_tenant"), "loc={loc}");
}

/// Whether a published location is `…/{table id}/data`.
fn is_table_data(location: &str) -> bool {
    location
        .strip_suffix("/data")
        .and_then(|table| table.rsplit('/').next())
        .is_some_and(|id| id.parse::<u64>().is_ok())
}

/// The bulk-append `INSERT ... SELECT` prefix resolver produces the SAME
/// namespace-aware, tenant-scoped layout as the materialize path
/// (`data/{tenant}/{namespace}/{table id}`) — not the flat `tables/{table id}`
/// fallback — and yields `None` (legacy fallback) when there is no tenant scope.
#[tokio::test]
#[serial_test::serial]
async fn resolve_warehouse_object_prefix_is_namespace_aware_and_tenant_scoped() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (ddl, parser, dml) = materialize_fixture(&temp_dir, "dml-bulk-prefix.wal").await;
    let create = parser
        .parse_ddl("CREATE TABLE facts (id TEXT NOT NULL, qty INT, PRIMARY KEY (id));")
        .expect("parse ddl")
        .expect("ddl stmt");
    ddl.execute_scoped(create, Some("acmecorp"))
        .await
        .expect("create table");

    // Tenant scope → namespace-aware, tenant-isolated prefix (NOT the flat fallback).
    // The object id is the caller's, the one MATERIALIZE keyed with, so that both
    // write one engine log (TD-SEAM-1 review round B).
    let prefix = dml
        .resolve_warehouse_object_prefix("facts", Some("acmecorp"), Some(42))
        .await
        .expect("resolve prefix")
        .expect("a tenant scope yields a prefix");
    assert!(
        prefix.starts_with("data/acmecorp/"),
        "prefix must be tenant-isolated: {prefix}"
    );
    assert!(
        prefix.ends_with("/42"),
        "prefix must end with the table's id: {prefix}"
    );
    assert!(
        !prefix.contains("/tables/"),
        "prefix must be namespace-aware, not the flat `tables/` fallback: {prefix}"
    );
    assert!(!prefix.contains("default_tenant"), "prefix={prefix}");

    // No tenant scope → None (single-tenant/embedded keeps the legacy fallback).
    assert!(
        dml.resolve_warehouse_object_prefix("facts", None, None)
            .await
            .expect("resolve prefix (no tenant)")
            .is_none()
    );
}

/// TD-113 Phase 2: a tenant-scoped CREATE records the owning tenant on the
/// namespace, so it becomes DR-addressable (both `namespace_id` and
/// `tenant_id` populated).
#[tokio::test]
async fn scoped_create_makes_namespace_dr_addressable() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let manager = Arc::new(CatalogManager::new());
    manager
        .create_native_catalog("native", temp_dir.path().to_string_lossy().as_ref())
        .await
        .expect("native catalog");
    let ddl = DdlService::new(manager.clone());
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let create = parser
        .parse_ddl("CREATE TABLE inv (id TEXT NOT NULL, PRIMARY KEY (id));")
        .expect("parse ddl")
        .expect("ddl stmt");
    ddl.execute_scoped(create, Some("acmecorp"))
        .await
        .expect("create table");

    let (catalog, table_id) = manager
        .resolve_table_scoped("inv", Some("acmecorp"))
        .await
        .expect("resolve scoped");
    let ns = catalog
        .get_namespace(&table_id.namespace)
        .await
        .expect("get namespace");
    assert_eq!(ns.tenant_id.as_deref(), Some("acmecorp"));
    assert!(ns.namespace_id.is_some());
    assert!(ns.is_dr_addressable(), "namespace must be DR-addressable");
}

/// P3 end-to-end: materialize a table to a Parquet snapshot on a REOPENABLE
/// (file://) object store, then read it back through the DataFusion OLAP reader
/// (`ObjectStoreParquetTable::open(location)` + `ctx.sql`) — proving the published
/// `location` is exactly what the router registers and queries. Feature-gated
/// because the DataFusion reader lives behind `datafusion-integration`.
#[cfg(feature = "datafusion-integration")]
// Watchdog-bounded `current_thread` runtime instead of `#[tokio::test]`'s
// multi-threaded runtime, which intermittently hangs late in the suite and —
// with no 30s bound — rides to nextest's 120s slow-timeout (CLAUDE.md #11).
#[test]
fn materialized_table_is_readable_through_datafusion_reader() {
    crate::query::execution::test_runtime::run_with_timeout(30, async {
        use crate::datafusion::create_session_context;
        use crate::datafusion::engine_adapters::register_object_store_parquet_location;
        use proximadb_iceberg_engine::IcebergObjectStoreBridge;

        let temp_dir = tempfile::tempdir().expect("tempdir");
        let wal_path = temp_dir.path().join("dml-mat-e2e.wal");
        let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;
        let parser = crate::query::sql_frontend::SqlFrontendParser::new();
        let ddl_stmt = parser
            .parse_ddl(
                "CREATE TABLE inv (id TEXT NOT NULL, status TEXT, qty INT, PRIMARY KEY (id));",
            )
            .expect("parse ddl")
            .expect("ddl stmt");
        ddl.execute(ddl_stmt).await.expect("create table");
        let dml = wal_dml(&manager, &wal_path).await;
        for (id, status, qty) in [
            ("i1", "active", 5),
            ("i2", "active", 15),
            ("i3", "idle", 25),
        ] {
            let stmt = parser
                .parse_dml(&format!(
                    "INSERT INTO inv (id, status, qty) VALUES ('{id}', '{status}', {qty});"
                ))
                .expect("parse insert")
                .expect("insert stmt");
            dml.execute(stmt).await.expect("insert");
        }

        // A file:// store the OLAP reader can REOPEN from the published URL.
        let store_dir = tempfile::tempdir().expect("store tempdir");
        let root_url = format!("file://{}", store_dir.path().display());
        let bridge = Arc::new(IcebergObjectStoreBridge::from_url(&root_url).expect("bridge"));

        let location = dml
            .materialize_table_to_parquet(&*bridge, &root_url, "inv", None)
            .await
            .expect("materialize");

        // Read the published location back through the DataFusion OLAP reader.
        let ctx = create_session_context().expect("session ctx");
        register_object_store_parquet_location(
            &ctx,
            "inv_parquet",
            &location,
            None,
            proximadb_data_model::StatsTrust::Trusted,
        )
        .await
        .expect("register parquet location");
        let batches = ctx
            .sql("SELECT * FROM inv_parquet")
            .await
            .expect("plan select")
            .collect()
            .await
            .expect("collect");
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(
            total, 3,
            "DataFusion reads all materialized rows from the published location"
        );
    });
}

/// P2.4 slice 2: a published file carries each row's oid as a hidden LAST
/// column `__proxima_oid`, Bloom-filtered, with a reserved Iceberg field id
/// (table columns keep ids 1..N), aligned with its row through the cluster
/// sort; the DataFusion reader hides it: `SELECT *` returns the table's
/// columns only.
#[cfg(feature = "datafusion-integration")]
#[test]
#[serial_test::serial]
fn published_files_carry_a_hidden_oid_column() {
    crate::query::execution::test_runtime::run_with_timeout(30, async {
        use crate::datafusion::create_session_context;
        use crate::datafusion::engine_adapters::register_object_store_parquet_location;
        use arrow_array::Array;
        use parquet::file::reader::{FileReader, SerializedFileReader};
        use proximadb_iceberg_engine::IcebergObjectStoreBridge;
        use proximadb_storage_common::proxima_arrow::SYS_COL_OID;

        let _bloom = EnvGuard::set("PROXIMADB_PARQUET_WRITE_BLOOM_MIN_ROWS", "1");
        let dir = tempfile::tempdir().expect("tempdir");
        let (_manager, dml) = dml_over_wal_table(
            dir.path(),
            "CREATE TABLE inv (id TEXT NOT NULL, status TEXT, d DATE, PRIMARY KEY (id));",
            "hidden-oid.wal",
        )
        .await;
        let parser = crate::query::sql_frontend::SqlFrontendParser::new();
        // Dates descend as ids ascend, so the cluster sort (by `d`) reorders rows.
        for (id, day) in [("i1", 3), ("i2", 2), ("i3", 1)] {
            let stmt = parser
                .parse_dml(&format!(
                    "INSERT INTO inv (id, status, d) VALUES ('{id}', 'open', DATE '2020-01-0{day}');"
                ))
                .expect("parse insert")
                .expect("insert stmt");
            dml.execute(stmt).await.expect("insert");
        }
        let store_dir = tempfile::tempdir().expect("store tempdir");
        let root_url = format!("file://{}", store_dir.path().display());
        let bridge = Arc::new(IcebergObjectStoreBridge::from_url(&root_url).expect("bridge"));
        let location = dml
            .materialize_table_to_parquet(&*bridge, &root_url, "inv", None)
            .await
            .expect("materialize");

        // The file: the oid is the last column, holds each row's oid, has a
        // Bloom filter, and no Iceberg field id.
        let data_dir = location.trim_start_matches("file://");
        let file = std::fs::read_dir(data_dir)
            .expect("data dir")
            .flatten()
            .map(|e| e.path())
            .find(|p| p.extension().is_some_and(|x| x == "parquet"))
            .expect("a published part");
        let reader = SerializedFileReader::new(std::fs::File::open(&file).expect("open part"))
            .expect("parquet reader");
        let columns = reader
            .metadata()
            .file_metadata()
            .schema_descr()
            .columns()
            .to_vec();
        let last = columns.last().expect("columns");
        assert_eq!(last.name(), SYS_COL_OID, "the oid is the last column");
        let ids: Vec<i32> = columns
            .iter()
            .map(|c| c.self_type().get_basic_info().id())
            .collect();
        assert_eq!(
            ids,
            vec![
                1,
                2,
                3,
                proximadb_storage_common::parquet_multipart::SYSTEM_FIELD_ID_BASE as i32
            ],
            "table columns keep 1..N; the hidden column takes the reserved id"
        );
        let oid_index = columns.len() - 1;
        assert!(
            reader
                .metadata()
                .row_group(0)
                .column(oid_index)
                .bloom_filter_offset()
                .is_some(),
            "the row key is Bloom-filtered"
        );
        let builder = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(
            std::fs::File::open(&file).expect("open part"),
        )
        .expect("arrow reader");
        // Each row's oid stays with its row through the sort: the key column
        // `id` and the oid agree row by row, in date order.
        let pairs: Vec<(String, String)> = builder
            .build()
            .expect("build reader")
            .flat_map(|batch| {
                let batch = batch.expect("batch");
                let text = |name: &str| {
                    batch
                        .column_by_name(name)
                        .expect("column")
                        .as_any()
                        .downcast_ref::<arrow_array::StringArray>()
                        .expect("utf8")
                        .clone()
                };
                let (ids, oids) = (text("id"), text(SYS_COL_OID));
                (0..ids.len())
                    .map(|i| (ids.value(i).to_string(), oids.value(i).to_string()))
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(
            pairs.iter().map(|(id, _)| id.as_str()).collect::<Vec<_>>(),
            vec!["i3", "i2", "i1"],
            "rows in date order"
        );
        assert!(
            pairs.iter().all(|(id, oid)| oid.ends_with(id.as_str())),
            "each oid belongs to its row: {pairs:?}"
        );

        // The reader hides it.
        let ctx = create_session_context().expect("session ctx");
        register_object_store_parquet_location(
            &ctx,
            "inv_parquet",
            &location,
            None,
            proximadb_data_model::StatsTrust::Trusted,
        )
        .await
        .expect("register parquet location");
        let batches = ctx
            .sql("SELECT * FROM inv_parquet")
            .await
            .expect("plan select")
            .collect()
            .await
            .expect("collect");
        let names: Vec<String> = batches[0]
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        assert_eq!(
            names,
            vec!["id".to_string(), "status".to_string(), "d".to_string()]
        );
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 3);
    });
}

/// `(COUNT(*), SUM(qty))` of the `inv` test table read back through the
/// published-location reader (deletion vectors applied) — the read-side check
/// shared by the republication tests.
#[cfg(feature = "datafusion-integration")]
async fn inv_qty_sum(location: String) -> (i64, i64) {
    use crate::datafusion::create_session_context;
    use crate::datafusion::engine_adapters::register_object_store_parquet_location;

    let ctx = create_session_context().expect("session ctx");
    register_object_store_parquet_location(
        &ctx,
        "inv_parquet",
        &location,
        None,
        proximadb_data_model::StatsTrust::Trusted,
    )
    .await
    .expect("register parquet location");
    let batches = ctx
        .sql("SELECT COUNT(*) AS n, SUM(qty) AS s FROM inv_parquet")
        .await
        .expect("plan")
        .collect()
        .await
        .expect("collect");
    let column = |name: &str| {
        batches[0]
            .column_by_name(name)
            .expect("column")
            .as_any()
            .downcast_ref::<arrow_array::Int64Array>()
            .expect("int64")
            .value(0)
    };
    (column("n"), column("s"))
}

/// P2.4 slice 2: an insert-only republication appends one part holding only
/// the new rows and carries the published files forward; an unchanged table
/// publishes nothing; an update (a changed oid that is already published)
/// falls back to a full rewrite. Reads see the right rows throughout. This
/// pins the opt-out: with `PROXIMADB_MATERIALIZE_INCREMENTAL_DV=0` an update
/// still rewrites (the default publishes it incrementally — see
/// `an_incremental_republication_hides_old_versions_with_deletion_vectors`).
#[cfg(feature = "datafusion-integration")]
#[test]
#[serial_test::serial]
fn an_insert_only_republication_appends_and_an_update_rewrites() {
    let _bloom = EnvGuard::set("PROXIMADB_PARQUET_WRITE_BLOOM_MIN_ROWS", "1");
    let _gate = EnvGuard::set("PROXIMADB_MATERIALIZE_INCREMENTAL_DV", "0");
    crate::query::execution::test_runtime::run_with_timeout(30, async {
        use proximadb_iceberg_engine::IcebergObjectStoreBridge;

        let temp_dir = tempfile::tempdir().expect("tempdir");
        let (_manager, dml) = dml_over_wal_table(
            temp_dir.path(),
            "CREATE TABLE inv (id TEXT NOT NULL, qty INT, PRIMARY KEY (id));",
            "append.wal",
        )
        .await;
        let parser = crate::query::sql_frontend::SqlFrontendParser::new();
        let run = |sql: String| {
            parser
                .parse_dml(&sql)
                .expect("parse dml")
                .expect("dml stmt")
        };
        for i in 0..3 {
            dml.execute(run(format!(
                "INSERT INTO inv (id, qty) VALUES ('i{i}', {i});"
            )))
            .await
            .expect("insert");
        }
        let store_dir = tempfile::tempdir().expect("store tempdir");
        let root_url = format!("file://{}", store_dir.path().display());
        let bridge = Arc::new(IcebergObjectStoreBridge::from_url(&root_url).expect("bridge"));
        let materialize = || dml.materialize_table_to_parquet(&*bridge, &root_url, "inv", None);
        let qty_sum = inv_qty_sum;

        let location = materialize().await.expect("materialize 1");
        let prefix = location
            .strip_prefix(&format!("{root_url}/"))
            .expect("location under root")
            .to_string();
        let v1 = published_data_files(&bridge, &prefix).await;
        assert_eq!(v1.len(), 1);
        assert_eq!(qty_sum(location.clone()).await, (3, 3));

        let metadata_prefix = format!(
            "{}/metadata",
            prefix.strip_suffix("/data").expect("data location")
        );
        let metadata_version = || async {
            bridge
                .latest_metadata_version(&metadata_prefix)
                .await
                .expect("metadata log")
                .expect("a committed snapshot")
        };
        let version1 = metadata_version().await;

        // Unchanged: nothing is published, not even a new metadata version.
        assert_eq!(
            materialize().await.expect("materialize unchanged"),
            location
        );
        assert_eq!(published_data_files(&bridge, &prefix).await, v1);
        assert_eq!(metadata_version().await, version1);

        // Insert-only: the first file is carried, one new part holds the 2 new rows.
        for i in 3..5 {
            dml.execute(run(format!(
                "INSERT INTO inv (id, qty) VALUES ('i{i}', {i});"
            )))
            .await
            .expect("insert");
        }
        assert_eq!(materialize().await.expect("materialize 2"), location);
        let v2 = published_data_files(&bridge, &prefix).await;
        assert_eq!(v2.len(), 2, "carried + appended: {v2:?}");
        assert!(v2.contains(&v1[0]), "the published file is carried");
        let appended = v2
            .iter()
            .find(|p| !v1.contains(p))
            .expect("an appended part");
        let mut stream = bridge
            .read_parquet_batches(
                appended,
                Arc::new(arrow_schema::Schema::empty()),
                1024,
                None,
            )
            .await
            .expect("read appended part");
        let mut appended_rows = 0;
        while let Some(batch) = futures::StreamExt::next(&mut stream).await {
            appended_rows += batch.expect("batch").num_rows();
        }
        assert_eq!(appended_rows, 2, "the append writes only the new rows");
        assert_eq!(qty_sum(location.clone()).await, (5, 10));

        // An update of a published row: full rewrite, nothing carried.
        dml.execute(run("UPDATE inv SET qty = 100 WHERE id = 'i0';".to_string()))
            .await
            .expect("update");
        assert_eq!(materialize().await.expect("materialize 3"), location);
        let v3 = published_data_files(&bridge, &prefix).await;
        assert!(v3.iter().all(|p| !v2.contains(p)), "a rewrite: {v3:?}");
        assert_eq!(qty_sum(location.clone()).await, (5, 110));

        // A new oid inside the published oid range ('i05' sorts between 'i0'
        // and 'i1') is still an append: the Bloom filter rules it out.
        dml.execute(run(
            "INSERT INTO inv (id, qty) VALUES ('i05', 1000);".to_string()
        ))
        .await
        .expect("insert in range");
        materialize().await.expect("materialize 4");
        let v4 = published_data_files(&bridge, &prefix).await;
        assert_eq!(v4.len(), v3.len() + 1, "an in-range append: {v4:?}");
        assert!(v3.iter().all(|p| v4.contains(p)));
        assert_eq!(qty_sum(location.clone()).await, (6, 1110));

        // A row inserted and deleted between publications changes nothing.
        dml.execute(run(
            "INSERT INTO inv (id, qty) VALUES ('i9', 9);".to_string()
        ))
        .await
        .expect("insert transient");
        dml.execute(run("DELETE FROM inv WHERE id = 'i9';".to_string()))
            .await
            .expect("delete transient");
        let version4 = metadata_version().await;
        materialize().await.expect("materialize 5");
        assert_eq!(published_data_files(&bridge, &prefix).await, v4);
        assert_eq!(metadata_version().await, version4);

        // A delete of a published row rewrites.
        dml.execute(run("DELETE FROM inv WHERE id = 'i1';".to_string()))
            .await
            .expect("delete published");
        materialize().await.expect("materialize 6");
        let v6 = published_data_files(&bridge, &prefix).await;
        assert!(v6.iter().all(|p| !v4.contains(p)), "a rewrite: {v6:?}");
        assert_eq!(qty_sum(location.clone()).await, (5, 1109));
    });
}
/// The `inv (id, qty)` table the incremental republication tests share: `rows`
/// rows `('i{n}', n)`, a DML service over a WAL-backed store, and a file-backed
/// warehouse bridge in its own tempdir.
#[cfg(feature = "datafusion-integration")]
struct InvFixture {
    _dirs: (tempfile::TempDir, tempfile::TempDir),
    _manager: Arc<CatalogManager>,
    dml: DmlService,
    root_url: String,
    bridge: Arc<proximadb_iceberg_engine::IcebergObjectStoreBridge>,
    /// The table's name (`inv` unless a test needs process-unique state).
    table: String,
}

#[cfg(feature = "datafusion-integration")]
impl InvFixture {
    async fn new(wal: &str, rows: usize) -> Self {
        Self::named(wal, rows, "inv").await
    }

    /// The same fixture under table `table`: process-global state keyed by
    /// the table name (the NDV statistics registry) stays per test.
    async fn named(wal: &str, rows: usize, table: &str) -> Self {
        let wal_dir = tempfile::tempdir().expect("tempdir");
        let (manager, dml) = dml_over_wal_table(
            wal_dir.path(),
            &format!("CREATE TABLE {table} (id TEXT NOT NULL, qty INT, PRIMARY KEY (id));"),
            wal,
        )
        .await;
        let store_dir = tempfile::tempdir().expect("store tempdir");
        let root_url = format!("file://{}", store_dir.path().display());
        let bridge = Arc::new(
            proximadb_iceberg_engine::IcebergObjectStoreBridge::from_url(&root_url)
                .expect("bridge"),
        );
        let fixture = Self {
            _dirs: (wal_dir, store_dir),
            _manager: manager,
            dml,
            root_url,
            bridge,
            table: table.to_string(),
        };
        for i in 0..rows {
            fixture
                .exec(&format!(
                    "INSERT INTO {table} (id, qty) VALUES ('i{i}', {i});"
                ))
                .await;
        }
        fixture
    }

    async fn exec(&self, sql: &str) {
        let statement = crate::query::sql_frontend::SqlFrontendParser::new()
            .parse_dml(sql)
            .expect("parse dml")
            .expect("dml stmt");
        self.dml
            .execute(statement)
            .await
            .unwrap_or_else(|e| panic!("{sql}: {e:#}"));
    }

    async fn materialize(&self) -> String {
        self.dml
            .materialize_table_to_parquet(&*self.bridge, &self.root_url, &self.table, None)
            .await
            .expect("materialize")
    }

    /// One MATERIALIZE, returning its result rather than expecting success.
    async fn try_materialize(&self) -> anyhow::Result<String> {
        self.dml
            .materialize_table_to_parquet(&*self.bridge, &self.root_url, &self.table, None)
            .await
    }

    /// The published data prefix of a location, and its metadata prefix.
    fn prefixes(&self, location: &str) -> (String, String) {
        let prefix = location
            .strip_prefix(&format!("{}/", self.root_url))
            .expect("location under root")
            .to_string();
        let metadata = format!(
            "{}/metadata",
            prefix.strip_suffix("/data").expect("data location")
        );
        (prefix, metadata)
    }

    /// The latest published snapshot's deletion vectors.
    async fn vectors(
        &self,
        metadata_prefix: &str,
    ) -> Vec<proximadb_storage_common::object_store_bridge::IcebergSnapshotDeletion> {
        let version = self
            .bridge
            .latest_metadata_version(metadata_prefix)
            .await
            .expect("metadata log")
            .expect("a committed snapshot");
        self.bridge
            .read_iceberg_snapshot_files(metadata_prefix, version)
            .await
            .expect("snapshot")
            .deletion_vectors
    }
}

/// TD-USUB-10 / TD-LIVEDEL-1: with `PROXIMADB_MATERIALIZE_INCREMENTAL_DV`
/// on, an UPDATE or DELETE republishes incrementally — the published files are
/// carried, the changed rows' after-images land in one new part, and their OLD
/// positions are hidden by `dv-mat-*` deletion vectors (one per touched file,
/// unioned with the parent's) — instead of rewriting the table. Reads through
/// the deletion-vector-applying reader see the right rows throughout.
#[cfg(feature = "datafusion-integration")]
#[test]
#[serial_test::serial]
fn an_incremental_republication_hides_old_versions_with_deletion_vectors() {
    let _bloom = EnvGuard::set("PROXIMADB_PARQUET_WRITE_BLOOM_MIN_ROWS", "1");
    let _gate = EnvGuard::set("PROXIMADB_MATERIALIZE_INCREMENTAL_DV", "1");
    crate::query::execution::test_runtime::run_with_timeout(30, async {
        // 20 rows: every step below stays within the 20% deleted-row
        // compaction bound (a 3-row table would compact on the first update).
        let inv = InvFixture::new("incremental.wal", 20).await;
        let location = inv.materialize().await;
        let (prefix, metadata_prefix) = inv.prefixes(&location);
        let v1 = published_data_files(&inv.bridge, &prefix).await;
        assert_eq!(v1.len(), 1);
        assert_eq!(inv_qty_sum(location.clone()).await, (20, 190));

        // UPDATE: the published file is carried, ONE new part holds the
        // after-image, and the old version's position is hidden by a dv-mat
        // vector on the carried file.
        inv.exec("UPDATE inv SET qty = 100 WHERE id = 'i0';").await;
        assert_eq!(inv.materialize().await, location);
        let v2 = published_data_files(&inv.bridge, &prefix).await;
        assert_eq!(v2.len(), 2, "carried + one after-image part: {v2:?}");
        assert!(
            v2.contains(&v1[0]),
            "the published file is carried, not rewritten"
        );
        let dv2 = inv.vectors(&metadata_prefix).await;
        assert_eq!(dv2.len(), 1, "one vector, on the carried file: {dv2:?}");
        assert_eq!(dv2[0].data_file, v1[0]);
        assert_eq!(dv2[0].cardinality, 1, "only i0's old position is hidden");
        assert!(
            dv2[0]
                .puffin_file
                .filename()
                .is_some_and(|n| n.starts_with("dv-mat-")),
            "minted by MATERIALIZE: {:?}",
            dv2[0].puffin_file
        );
        assert_eq!(inv_qty_sum(location.clone()).await, (20, 290));

        // A delete-only delta: no new part, and the carried file's ONE vector
        // is rewritten to the union {i0, i1}.
        inv.exec("DELETE FROM inv WHERE id = 'i1';").await;
        inv.materialize().await;
        assert_eq!(
            published_data_files(&inv.bridge, &prefix).await,
            v2,
            "a delete-only delta writes no part"
        );
        let dv3 = inv.vectors(&metadata_prefix).await;
        assert_eq!(dv3.len(), 1, "still one vector per file: {dv3:?}");
        assert_eq!(dv3[0].data_file, v1[0]);
        assert_eq!(
            dv3[0].cardinality, 2,
            "the parent's {{i0}} union the new {{i1}}"
        );
        assert_eq!(inv_qty_sum(location.clone()).await, (19, 289));

        // A delete-only commit landed with NO new part, so check_commit (the
        // recovery for a commit that errored after landing) must recognize it
        // by its Puffin — or cleanup would delete a Puffin the snapshot names.
        {
            use super::materialize_stream::{CommitCheck, check_commit};
            let version3 = inv
                .bridge
                .latest_metadata_version(&metadata_prefix)
                .await
                .expect("metadata log")
                .expect("a committed snapshot");
            let ours = dv3[0].puffin_file.clone();
            assert_eq!(
                check_commit(&*inv.bridge, &metadata_prefix, version3, &[], Some(&ours)).await,
                CommitCheck::Landed(version3),
                "the landed delete-only commit is found by its Puffin"
            );
            let foreign = object_store::path::Path::from(format!("{prefix}/dv-mat-other.puffin"));
            assert_eq!(
                check_commit(
                    &*inv.bridge,
                    &metadata_prefix,
                    version3,
                    &[],
                    Some(&foreign)
                )
                .await,
                CommitCheck::NotLanded,
                "a Puffin the successor does not name did not land"
            );
            assert_eq!(
                check_commit(
                    &*inv.bridge,
                    &metadata_prefix,
                    version3 + 1,
                    &[],
                    Some(&ours)
                )
                .await,
                CommitCheck::NotLanded,
                "no successor at that version"
            );
        }

        // Delete then re-insert of a published key between publications: the
        // old position is hidden and the new value is appended.
        inv.exec("DELETE FROM inv WHERE id = 'i2';").await;
        inv.exec("INSERT INTO inv (id, qty) VALUES ('i2', 50);")
            .await;
        inv.materialize().await;
        assert_eq!(
            inv_qty_sum(location.clone()).await,
            (19, 337),
            "i2 goes from 2 to 50 (289 - 2 + 50); i1 stays deleted"
        );
        let dv4 = inv.vectors(&metadata_prefix).await;
        assert_eq!(
            dv4.iter().map(|v| v.cardinality).sum::<u64>(),
            3,
            "i0, i1 and i2's old positions are hidden, nothing else: {dv4:?}"
        );

        // The same oid updated AGAIN: i0's copies now span two files — the
        // original (already hidden) and the part holding qty=100. Both are
        // suspects; the original's vector still hides exactly {i0, i1, i2}
        // and the part gets its own vector hiding the qty=100 copy.
        let parts_before = published_data_files(&inv.bridge, &prefix).await;
        inv.exec("UPDATE inv SET qty = 200 WHERE id = 'i0';").await;
        inv.materialize().await;
        let parts_after = published_data_files(&inv.bridge, &prefix).await;
        assert!(
            parts_before.iter().all(|p| parts_after.contains(p)),
            "every earlier part is carried: {parts_after:?}"
        );
        assert_eq!(
            parts_after.len(),
            parts_before.len() + 1,
            "one new after-image part"
        );
        let dv5 = inv.vectors(&metadata_prefix).await;
        let on = |file: &object_store::path::Path| {
            dv5.iter()
                .find(|v| &v.data_file == file)
                .map(|v| v.cardinality)
        };
        assert_eq!(
            on(&v1[0]),
            Some(3),
            "the original keeps {{i0, i1, i2}}: {dv5:?}"
        );
        let first_after_image = v2.iter().find(|p| !v1.contains(p)).expect("part 2");
        assert_eq!(
            on(first_after_image),
            Some(1),
            "the qty=100 copy of i0 is now hidden too: {dv5:?}"
        );
        assert_eq!(
            inv_qty_sum(location.clone()).await,
            (19, 437),
            "i0 goes from 100 to 200 (337 - 100 + 200)"
        );

        // Four incremental publications minted four dv-mat Puffins; GC keeps
        // exactly the ones the retained window names — derived from the SAME
        // enumeration the GC uses (F8: default 3 generations total), so this
        // expectation cannot drift from the implementation again.
        let latest = inv
            .bridge
            .latest_metadata_version(&metadata_prefix)
            .await
            .expect("metadata log")
            .expect("a committed snapshot");
        let retained = super::materialize_append::gc_retained_generations();
        let mut referenced = std::collections::BTreeSet::new();
        let window = std::iter::once(latest).chain(super::materialize_append::retained_versions(
            latest - 1,
            retained,
        ));
        for version in window {
            for v in inv
                .bridge
                .read_iceberg_snapshot_files(&metadata_prefix, version)
                .await
                .expect("snapshot")
                .deletion_vectors
            {
                referenced.insert(v.puffin_file.to_string());
            }
        }
        let on_disk: std::collections::BTreeSet<String> = inv
            .bridge
            .list_objects(&object_store::path::Path::from(prefix.as_str()))
            .await
            .expect("list")
            .into_iter()
            .filter(|k| k.filename().is_some_and(|n| n.starts_with("dv-mat-")))
            .map(|k| k.to_string())
            .collect();
        assert_eq!(
            on_disk, referenced,
            "superseded dv-mat Puffins are collected; referenced ones survive"
        );
        assert!(on_disk.len() < 4, "GC collected something: {on_disk:?}");
    });
}

/// A transient read failure in V−2 must not turn its Parquet files or Puffins
/// into GC candidates. The healthy control proves GC still collects old
/// unreferenced objects and protects a newer concurrent publisher's objects.
#[cfg(feature = "datafusion-integration")]
fn check_gc_with_retained_metadata_unavailable(unavailable: bool) {
    let _bloom = EnvGuard::set("PROXIMADB_PARQUET_WRITE_BLOOM_MIN_ROWS", "1");
    let _dv = EnvGuard::set("PROXIMADB_MATERIALIZE_INCREMENTAL_DV", "1");
    let _append = EnvGuard::set("PROXIMADB_MATERIALIZE_APPEND_MAX_ROWS", "1000000");
    let _retained = EnvGuard::set("PROXIMADB_MATERIALIZE_GC_RETAINED_GENERATIONS", "3");
    crate::query::execution::test_runtime::run_with_timeout(30, async {
        use object_store::path::Path;

        let inv = InvFixture::new("retained-metadata.wal", 20).await;
        let location = inv.materialize().await;
        let (prefix, metadata_prefix) = inv.prefixes(&location);
        inv.exec("UPDATE inv SET qty = 100 WHERE id = 'i0';").await;
        inv.materialize().await;
        let older = inv
            .bridge
            .read_iceberg_snapshot_files(&metadata_prefix, 1)
            .await
            .expect("V−2 snapshot");
        assert!(!older.data_files.is_empty());
        assert!(!older.deletion_vectors.is_empty(), "a real retained Puffin");
        let older_keys: Vec<Path> = older
            .data_files
            .into_iter()
            .chain(older.deletion_vectors.into_iter().map(|dv| dv.puffin_file))
            .collect();

        // Rewrite away from the DV base, so neither V=3 nor its parent V=2
        // references V−2's files. Only reading V−2 can protect them.
        let _rewrite = EnvGuard::set("PROXIMADB_MATERIALIZE_APPEND_MAX_ROWS", "0");
        inv.materialize().await;
        let parent = published_data_files(&inv.bridge, &prefix).await;
        assert!(parent.iter().all(|p| !older_keys.contains(p)));
        let old_stem = super::materialize_stream::generation_stem(0);
        let newer_stem = super::materialize_stream::generation_stem(4);
        let garbage = [
            Path::from(format!("{prefix}/{old_stem}-orphan.parquet")),
            Path::from(format!("{prefix}/dv-mat-{old_stem}.puffin")),
        ];
        let newer = [
            Path::from(format!("{prefix}/{newer_stem}-00000.parquet")),
            Path::from(format!("{prefix}/dv-mat-{newer_stem}.puffin")),
        ];
        for key in garbage.iter().chain(newer.iter()) {
            inv.bridge
                .persist_vector_segment(key, b"GC fixture", None)
                .await
                .expect("write GC fixture");
        }
        let before = inv
            .bridge
            .list_objects(&Path::from(prefix.as_str()))
            .await
            .expect("list before publication");

        // Temporarily hide just V−2's metadata, using the real file-backed
        // bridge. The object is restored immediately after publication;
        // this is an unavailable read, not evidence that its files are dead.
        let metadata =
            std::path::Path::new(inv.root_url.strip_prefix("file://").expect("file root"))
                .join(&metadata_prefix)
                .join("v00000000000000000001.metadata.json");
        let hidden = metadata.with_extension("unavailable");
        if unavailable {
            std::fs::rename(&metadata, &hidden).expect("inject unavailable metadata");
            assert!(
                inv.bridge
                    .read_iceberg_snapshot_files(&metadata_prefix, 1)
                    .await
                    .is_err(),
                "the retained metadata read really fails"
            );
        }
        let published = inv.materialize().await;
        if unavailable {
            std::fs::rename(hidden, metadata).expect("restore metadata");
        }
        assert_eq!(published, location, "GC cannot fail the landed publication");
        assert_eq!(
            inv.bridge
                .latest_metadata_version(&metadata_prefix)
                .await
                .expect("latest"),
            Some(3),
            "the new publication committed despite the retained read failure"
        );
        let after = inv
            .bridge
            .list_objects(&Path::from(prefix.as_str()))
            .await
            .expect("list after publication");
        assert!(
            older_keys.iter().all(|p| after.contains(p)),
            "V−2's data and Puffins remain available to pinned readers"
        );
        assert!(
            newer.iter().all(|p| after.contains(p)),
            "newer publisher survives"
        );
        if unavailable {
            assert!(
                before.iter().all(|p| after.contains(p)),
                "an incomplete retained keep-set skips the entire GC round"
            );
        } else {
            assert!(
                garbage.iter().all(|p| !after.contains(p)),
                "healthy metadata reads still collect old unreferenced data and Puffins"
            );
        }
    });
}

#[cfg(feature = "datafusion-integration")]
#[test]
#[serial_test::serial]
fn materialize_gc_skips_when_older_retained_metadata_is_unavailable() {
    check_gc_with_retained_metadata_unavailable(true);
}

#[cfg(feature = "datafusion-integration")]
#[test]
#[serial_test::serial]
fn materialize_gc_collects_with_healthy_retained_metadata() {
    check_gc_with_retained_metadata_unavailable(false);
}

/// ADR-098 D4.2 / TD-SPINE-3 through the real MATERIALIZE path: after six
/// publications only the retained window's metadata survives (default 3
/// generations), the tip's `metadata-log` names exactly the two older
/// retained versions, and a reader pinned to the OLDEST retained version
/// still resolves every file. With the kill-switch set (the negative
/// control) every version stays.
#[cfg(feature = "datafusion-integration")]
fn check_materialize_metadata_gc(disabled: bool) {
    let _retained = EnvGuard::set("PROXIMADB_MATERIALIZE_GC_RETAINED_GENERATIONS", "3");
    let _gc = EnvGuard::set(
        "PROXIMADB_ICEBERG_METADATA_GC_DISABLE",
        if disabled { "1" } else { "0" },
    );
    crate::query::execution::test_runtime::run_with_timeout(60, async {
        let inv = InvFixture::new("metadata-gc.wal", 6).await;
        let location = inv.materialize().await;
        let (_, metadata_prefix) = inv.prefixes(&location);
        for round in 0..5 {
            inv.exec(&format!(
                "UPDATE inv SET qty = {} WHERE id = 'i{round}';",
                100 + round
            ))
            .await;
            inv.materialize().await;
        }
        let tip = inv
            .bridge
            .latest_metadata_version(&metadata_prefix)
            .await
            .expect("metadata log")
            .expect("a committed snapshot");
        assert_eq!(tip, 5, "six publications");
        let names: Vec<String> = inv
            .bridge
            .list_objects(&object_store::path::Path::from(metadata_prefix.as_str()))
            .await
            .expect("list metadata")
            .into_iter()
            .filter_map(|k| k.filename().map(String::from))
            .collect();
        let versions: std::collections::BTreeSet<u64> = names
            .iter()
            .filter_map(|n| {
                n.strip_prefix('v')?
                    .strip_suffix(".metadata.json")?
                    .parse()
                    .ok()
            })
            .collect();
        if disabled {
            assert_eq!(
                versions,
                (0..=5).collect(),
                "kill-switch keeps every version"
            );
            return;
        }
        assert_eq!(
            versions,
            (3..=5).collect(),
            "only the window survives: {names:?}"
        );
        // Every surviving Avro object belongs to a retained version.
        for name in names.iter().filter(|n| n.ends_with(".avro")) {
            let retained = (3..=5u64).any(|v| name.contains(&format!("v{v:020}")));
            assert!(retained, "{name} is outside the window");
        }
        // The tip's log is bounded to the window and every entry resolves.
        let doc: serde_json::Value = serde_json::from_slice(
            &inv.bridge
                .read_table_metadata(&metadata_prefix, tip)
                .await
                .expect("tip metadata"),
        )
        .expect("json");
        let log = doc["metadata-log"].as_array().expect("metadata-log");
        assert_eq!(log.len(), 2, "{log:?}");
        // A reader pinned to the oldest retained version still reads.
        let pinned = inv
            .bridge
            .read_iceberg_snapshot_files(&metadata_prefix, 3)
            .await
            .expect("pinned v3 resolves");
        assert!(!pinned.data_files.is_empty());
        for file in pinned
            .data_files
            .iter()
            .chain(pinned.deletion_vectors.iter().map(|d| &d.puffin_file))
        {
            inv.bridge
                .object_size(file)
                .await
                .unwrap_or_else(|e| panic!("pinned v3 file {file} must survive GC: {e}"));
        }
        assert_eq!(inv_qty_sum(location).await.0, 6, "the current view reads");
    });
}

/// TD-SPINE-3 review MED (c): when a stale publisher's below-tip win could
/// not be cleaned up (its orphan delete failed), `check_commit` must NOT
/// report it `Landed` — MATERIALIZE would flip the catalog and run GC from a
/// version below the tip. Simulated by rewriting the NEXT version's parent so
/// v1 is no longer on the line of history; the untouched state is the
/// positive control.
#[cfg(feature = "datafusion-integration")]
#[test]
fn check_commit_never_lands_a_version_below_the_tip_that_nothing_builds_on() {
    crate::query::execution::test_runtime::run_with_timeout(60, async {
        use super::materialize_stream::{CommitCheck, check_commit};
        let inv = InvFixture::new("below-tip.wal", 4).await;
        let location = inv.materialize().await;
        let (prefix, metadata_prefix) = inv.prefixes(&location);
        inv.exec("UPDATE inv SET qty = 50 WHERE id = 'i0';").await;
        inv.materialize().await;
        let v1_files = published_data_files(&inv.bridge, &prefix).await;
        for round in 1..3 {
            inv.exec(&format!(
                "UPDATE inv SET qty = {} WHERE id = 'i{round}';",
                60 + round
            ))
            .await;
            inv.materialize().await;
        }
        let first = std::slice::from_ref(&v1_files[0]);
        assert_eq!(
            check_commit(&*inv.bridge, &metadata_prefix, 1, first, None).await,
            CommitCheck::Landed(1),
            "control: v1 is on the line of history (v2 builds on it)"
        );
        let mut v2: serde_json::Value = serde_json::from_slice(
            &inv.bridge
                .read_table_metadata(&metadata_prefix, 2)
                .await
                .expect("v2"),
        )
        .expect("json");
        let current_id = v2["current-snapshot-id"].as_i64().expect("v2 current ID");
        let current = v2["snapshots"]
            .as_array_mut()
            .expect("v2 snapshots")
            .iter_mut()
            .find(|snapshot| snapshot["snapshot-id"].as_i64() == Some(current_id))
            .expect("v2 current snapshot");
        current["parent-snapshot-id"] = serde_json::json!(999_999);
        inv.bridge
            .object_store()
            .put(
                &object_store::path::Path::from(format!(
                    "{metadata_prefix}/v{:020}.metadata.json",
                    2
                )),
                bytes::Bytes::from(v2.to_string()),
            )
            .await
            .expect("rewrite v2");
        assert_eq!(
            check_commit(&*inv.bridge, &metadata_prefix, 1, first, None).await,
            CommitCheck::Unknown,
            "a below-tip version nothing builds on is never Landed"
        );
    });
}

#[cfg(feature = "datafusion-integration")]
#[test]
#[serial_test::serial]
fn materialize_metadata_gc_keeps_only_the_window() {
    check_materialize_metadata_gc(false);
}

#[cfg(feature = "datafusion-integration")]
#[test]
#[serial_test::serial]
fn materialize_metadata_gc_kill_switch_keeps_every_version() {
    check_materialize_metadata_gc(true);
}

/// v0.5.0 upgrade (release blocker): v0.4.1 published Iceberg format-version
/// 3 WITHOUT row lineage (no `next-row-id`, no snapshot `first-row-id` or
/// `added-rows`). The lineage check from #2261 refused such a parent, so every
/// table MATERIALIZEd before the upgrade failed its next MATERIALIZE. The
/// latest metadata's lineage fields are stripped into that shape here (the
/// INCREMENTAL path; a real upgraded table takes the full-rewrite path, which
/// the engine's `a_real_v041_publication_reads_and_republishes` covers on real
/// v0.4.1 bytes); the next UPDATE + MATERIALIZE must succeed and read back.
#[cfg(feature = "datafusion-integration")]
#[test]
#[serial_test::serial]
fn a_table_published_by_v041_without_row_lineage_republishes() {
    let _bloom = EnvGuard::set("PROXIMADB_PARQUET_WRITE_BLOOM_MIN_ROWS", "1");
    // v0.4.1 published v3 from the first MATERIALIZE.
    let _v3 = EnvGuard::set("PROXIMADB_ICEBERG_V3_DEFAULT", "1");
    crate::query::execution::test_runtime::run_with_timeout(30, async {
        let inv = InvFixture::new("legacy-v3.wal", 20).await;
        let location = inv.materialize().await;
        let (_prefix, metadata_prefix) = inv.prefixes(&location);
        let version = inv
            .bridge
            .latest_metadata_version(&metadata_prefix)
            .await
            .expect("metadata log")
            .expect("a committed snapshot");
        // Strip every row-lineage field, as v0.4.1's writer never emitted them.
        let root = inv.root_url.strip_prefix("file://").expect("file root");
        let dir = std::path::Path::new(root).join(&metadata_prefix);
        let file = std::fs::read_dir(&dir)
            .expect("metadata dir")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .find(|p| {
                p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                    n.ends_with(".metadata.json") && n.contains(&format!("{version:020}"))
                })
            })
            .expect("the latest metadata file");
        let mut meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&file).expect("read metadata")).expect("json");
        assert_eq!(
            meta["format-version"], 3,
            "the fixture publishes v3 lineage to strip"
        );
        meta.as_object_mut().map(|o| o.remove("next-row-id"));
        for snapshot in meta["snapshots"].as_array_mut().expect("snapshots") {
            let o = snapshot.as_object_mut().expect("snapshot object");
            o.remove("first-row-id");
            o.remove("added-rows");
        }
        std::fs::write(&file, serde_json::to_vec_pretty(&meta).expect("encode")).expect("write");

        inv.exec("UPDATE inv SET qty = 100 WHERE id = 'i0';").await;
        assert_eq!(
            inv.materialize().await,
            location,
            "a lineage-less v3 parent republishes instead of failing closed"
        );
        assert_eq!(inv_qty_sum(location.clone()).await, (20, 290));
        let next = inv
            .bridge
            .latest_metadata_version(&metadata_prefix)
            .await
            .expect("metadata log")
            .expect("a committed snapshot");
        assert_eq!(next, version + 1, "the successor committed");
        let successor: serde_json::Value = serde_json::from_slice(
            &inv.bridge
                .read_table_metadata(&metadata_prefix, next)
                .await
                .expect("successor metadata"),
        )
        .expect("json");
        assert_eq!(successor["format-version"], 3);
        assert_eq!(
            successor["snapshots"][0]["first-row-id"], 0,
            "lineage starts at 0 on the adopted parent"
        );
        assert_eq!(
            successor["next-row-id"], successor["snapshots"][0]["added-rows"],
            "next-row-id = 0 + the successor's rows"
        );
    });
}

/// Past the compaction bound (over 20% of rows deleted), the incremental
/// plan falls back to a full rewrite: no deletion vectors, nothing carried.
#[cfg(feature = "datafusion-integration")]
#[test]
#[serial_test::serial]
fn an_incremental_republication_over_the_bound_compacts_instead() {
    let _bloom = EnvGuard::set("PROXIMADB_PARQUET_WRITE_BLOOM_MIN_ROWS", "1");
    let _gate = EnvGuard::set("PROXIMADB_MATERIALIZE_INCREMENTAL_DV", "1");
    crate::query::execution::test_runtime::run_with_timeout(30, async {
        let inv = InvFixture::new("compact.wal", 4).await;
        let location = inv.materialize().await;
        let (prefix, metadata_prefix) = inv.prefixes(&location);
        let v1 = published_data_files(&inv.bridge, &prefix).await;
        // 1 of 4 rows (25%) is over the 20% bound.
        inv.exec("DELETE FROM inv WHERE id = 'i0';").await;
        inv.materialize().await;
        let v2 = published_data_files(&inv.bridge, &prefix).await;
        assert!(
            v2.iter().all(|p| !v1.contains(p)),
            "a compacting rewrite: {v2:?}"
        );
        assert!(
            inv.vectors(&metadata_prefix).await.is_empty(),
            "a rewrite carries no vectors"
        );
    });
}

/// P2.4 slice 2: an update to a table outside the
/// `default` namespace still reaches the append plan's change feed (it is keyed
/// from the table's own schema, not a re-resolution of its bare name), so the
/// republication rewrites instead of keeping the stale row as "unchanged".
#[tokio::test]
#[serial_test::serial]
async fn an_update_outside_the_default_namespace_rewrites() {
    // Pins the full-rewrite path (the default publishes an update
    // incrementally; 1 of 3 rows would also trip the 20% compaction bound).
    let _gate = EnvGuard::set("PROXIMADB_MATERIALIZE_INCREMENTAL_DV", "0");
    let _bloom = EnvGuard::set("PROXIMADB_PARQUET_WRITE_BLOOM_MIN_ROWS", "1");
    use proximadb_iceberg_engine::IcebergObjectStoreBridge;

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (manager, dml) = dml_over_wal_table(
        temp_dir.path(),
        "CREATE TABLE unused (id TEXT NOT NULL, PRIMARY KEY (id));",
        "keyed.wal",
    )
    .await;
    let ddl = DdlService::new(manager.clone());
    ddl.execute(DdlStatement::CreateNamespace {
        namespace: vec!["analytics".into()],
        if_not_exists: true,
        properties: HashMap::new(),
    })
    .await
    .expect("create namespace");
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    ddl.execute(
        parser
            .parse_ddl("CREATE TABLE analytics.inv (id TEXT NOT NULL, qty INT, PRIMARY KEY (id));")
            .expect("parse ddl")
            .expect("ddl stmt"),
    )
    .await
    .expect("create table");
    let run = |sql: &str| parser.parse_dml(sql).expect("parse dml").expect("dml stmt");
    for i in 0..3 {
        dml.execute(run(&format!(
            "INSERT INTO analytics.inv (id, qty) VALUES ('i{i}', {i});"
        )))
        .await
        .expect("insert");
    }
    let store_dir = tempfile::tempdir().expect("store tempdir");
    let root_url = format!("file://{}", store_dir.path().display());
    let bridge = IcebergObjectStoreBridge::from_url(&root_url).expect("bridge");
    let location = dml
        .materialize_table_to_parquet(&bridge, &root_url, "analytics.inv", None)
        .await
        .expect("materialize 1");
    let prefix = location
        .strip_prefix(&format!("{root_url}/"))
        .expect("location under root")
        .to_string();
    let v1 = published_data_files(&bridge, &prefix).await;

    dml.execute(run("UPDATE analytics.inv SET qty = 100 WHERE id = 'i0';"))
        .await
        .expect("update");
    dml.materialize_table_to_parquet(&bridge, &root_url, "analytics.inv", None)
        .await
        .expect("materialize 2");
    let v2 = published_data_files(&bridge, &prefix).await;
    assert!(
        v2.iter().all(|p| !v1.contains(p)),
        "the update must rewrite, not be skipped as unchanged: {v1:?} -> {v2:?}"
    );
}

/// Incremental MATERIALIZE is ON by default (armed 2026-10-29 on the soak's
/// evidence): unset or empty arms it, and only an explicit off value disarms
/// it — a typo keeps the default rather than silently reverting to rewrites.
#[test]
#[serial_test::serial]
fn incremental_materialize_is_on_by_default_and_opts_out_explicitly() {
    use super::materialize_append::incremental_dv_enabled;
    const GATE: &str = "PROXIMADB_MATERIALIZE_INCREMENTAL_DV";
    {
        let _old = EnvGuard::set(GATE, "");
        // SAFETY: test-only; lib tests are process-isolated (nextest) or serial.
        unsafe { std::env::remove_var(GATE) };
        assert!(incremental_dv_enabled(), "unset arms it");
    }
    for (value, on) in [
        ("", true),
        ("1", true),
        ("on", true),
        ("0", false),
        ("off", false),
        ("false", false),
        ("disabled", false),
    ] {
        let _gate = EnvGuard::set(GATE, value);
        assert_eq!(incremental_dv_enabled(), on, "{GATE}={value:?}");
    }
}

/// Restores an environment variable when dropped. It does not serialize:
/// every test that uses it (directly or through a helper) is
/// `#[serial_test::serial]`, because plain `cargo test` (e.g. the
/// `feature-matrix-enterprise-catalogs` CI job) runs them in one process.
struct EnvGuard(&'static str, Option<String>);
impl EnvGuard {
    fn set(key: &'static str, value: &str) -> Self {
        let old = std::env::var(key).ok();
        // SAFETY: test-only; lib tests are process-isolated (nextest) or serial.
        unsafe { std::env::set_var(key, value) };
        Self(key, old)
    }
}
impl Drop for EnvGuard {
    fn drop(&mut self) {
        // SAFETY: as in `set`.
        unsafe {
            match &self.1 {
                Some(v) => std::env::set_var(self.0, v),
                None => std::env::remove_var(self.0),
            }
        }
    }
}

/// P2.4: MATERIALIZE streams into multi-part, generation-named files. Each
/// publication's Iceberg snapshot names exactly its own parts, readers (DataFusion,
/// via the manifest) see one generation, the parts are cluster-sorted across part
/// boundaries, and a third publication garbage-collects the first generation while
/// the previous version's files stay for readers that opened it.
/// A native catalog in `dir` with namespace `default` and the table
/// `create_table_sql` creates, behind a DML service whose rows live in a
/// memtable over the WAL `dir/{wal}`.
async fn dml_over_wal_table(
    dir: &std::path::Path,
    create_table_sql: &str,
    wal: &str,
) -> (Arc<CatalogManager>, DmlService) {
    let (manager, ddl) = catalog_with_default_namespace(dir).await;
    let create = crate::query::sql_frontend::SqlFrontendParser::new()
        .parse_ddl(create_table_sql)
        .expect("parse ddl")
        .expect("ddl stmt");
    ddl.execute(create).await.expect("create table");
    let dml = wal_dml(&manager, &dir.join(wal)).await;
    (manager, dml)
}

#[cfg(feature = "datafusion-integration")]
#[test]
#[serial_test::serial]
fn materialize_publishes_multi_part_generations_and_collects_old_ones() {
    // Full rewrites only: this pins generations and GC, which an insert-only
    // republication would otherwise append to (P2.4 slice 2).
    let _append = EnvGuard::set("PROXIMADB_MATERIALIZE_APPEND_MAX_ROWS", "0");
    let _rows = EnvGuard::set("PROXIMADB_MATERIALIZE_TARGET_FILE_ROWS", "10");
    let _rg = EnvGuard::set("PROXIMADB_MATERIALIZE_ROW_GROUP_ROWS", "4");
    let _chunk = EnvGuard::set("PROXIMADB_MATERIALIZE_SCAN_CHUNK_ROWS", "7");
    crate::query::execution::test_runtime::run_with_timeout(30, async {
        use crate::datafusion::create_session_context;
        use crate::datafusion::engine_adapters::register_object_store_parquet_location;
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let (_manager, dml) = dml_over_wal_table(
            temp_dir.path(),
            "CREATE TABLE ev (id TEXT NOT NULL, d DATE, qty INT, PRIMARY KEY (id));",
            "ev.wal",
        )
        .await;
        let parser = crate::query::sql_frontend::SqlFrontendParser::new();
        let insert = |i: u32| {
            // Dates descend as ids ascend, so the oid order is NOT the cluster order.
            parser
                .parse_dml(&format!(
                    "INSERT INTO ev (id, d, qty) VALUES ('e{i:03}', DATE '2020-{:02}-{:02}', {i});",
                    12 - (i % 12),
                    1 + (i % 28),
                ))
                .expect("parse insert")
                .expect("insert stmt")
        };
        for i in 0..25 {
            dml.execute(insert(i)).await.expect("insert");
        }

        let store_dir = tempfile::tempdir().expect("store tempdir");
        let root_url = format!("file://{}", store_dir.path().display());
        let bridge = Arc::new(IcebergObjectStoreBridge::from_url(&root_url).expect("bridge"));
        let materialize = || dml.materialize_table_to_parquet(&*bridge, &root_url, "ev", None);
        let read_rows = |location: String| async move {
            let ctx = create_session_context().expect("session ctx");
            register_object_store_parquet_location(
                &ctx,
                "ev_parquet",
                &location,
                None,
                proximadb_data_model::StatsTrust::Trusted,
            )
            .await
            .expect("register parquet location");
            ctx.sql("SELECT d FROM ev_parquet")
                .await
                .expect("plan")
                .collect()
                .await
                .expect("collect")
                .iter()
                .map(|b| b.num_rows())
                .sum::<usize>()
        };

        let location = materialize().await.expect("materialize 1");
        let prefix = location
            .strip_prefix(&format!("{root_url}/"))
            .expect("location under root")
            .to_string();
        let gen1 = published_data_files(&bridge, &prefix).await;
        assert_eq!(gen1.len(), 3, "25 rows at 10 rows per part: {gen1:?}");
        assert_eq!(read_rows(location.clone()).await, 25);

        // Cluster order holds across the parts, in manifest order.
        let mut dates = Vec::new();
        for part in &gen1 {
            let mut stream = bridge
                .read_parquet_batches(part, Arc::new(arrow_schema::Schema::empty()), 1024, None)
                .await
                .expect("read part");
            while let Some(batch) = futures::StreamExt::next(&mut stream).await {
                let batch = batch.expect("batch");
                let d = batch
                    .column_by_name("d")
                    .expect("d column")
                    .as_any()
                    .downcast_ref::<arrow_array::Date32Array>()
                    .expect("date32")
                    .clone();
                dates.extend(d.values().iter().copied());
            }
        }
        assert_eq!(dates.len(), 25);
        assert!(
            dates.windows(2).all(|w| w[0] <= w[1]),
            "sorted by d: {dates:?}"
        );

        for i in 25..30 {
            dml.execute(insert(i)).await.expect("insert");
        }
        assert_eq!(materialize().await.expect("materialize 2"), location);
        let gen2 = published_data_files(&bridge, &prefix).await;
        assert_eq!(gen2.len(), 3);
        assert!(gen2.iter().all(|p| !gen1.contains(p)), "a new generation");
        assert_eq!(read_rows(location.clone()).await, 30, "one generation only");

        materialize().await.expect("materialize 3");
        let gen3 = published_data_files(&bridge, &prefix).await;
        let listed: Vec<object_store::path::Path> = bridge
            .list_objects(&object_store::path::Path::from(prefix.as_str()))
            .await
            .expect("list data");
        // F8: the default window is 3 generations (V, V−1, V−2), so after
        // materialize 3 (V=2) generation 1 — version 0's files, V−2 — is
        // RETAINED: a reader pinned two quick MATERIALIZEs back keeps its
        // files. It ages out only once THREE newer versions exist; the
        // collection side of that is pinned by the gc fixture unit test.
        assert!(
            gen1.iter().all(|p| listed.contains(p)),
            "F8: generation 1 (V−2) is retained under the 3-generation window"
        );
        assert!(
            gen2.iter().chain(gen3.iter()).all(|p| listed.contains(p)),
            "the current and previous versions' files stay"
        );
        assert_eq!(read_rows(location).await, 30);

        // Parts are named for the metadata version they commit as (0, 1, 2), so
        // generation order is commit order, whatever the clocks say.
        for (version, parts) in [(0u64, &gen1), (1, &gen2), (2, &gen3)] {
            let stem = format!("g{version:020}-");
            assert!(
                parts
                    .iter()
                    .all(|p| p.filename().is_some_and(|f| f.starts_with(&stem))),
                "version {version}: {parts:?}"
            );
        }

        // After a commit error, only the version a publication could commit as
        // decides whether its parts are live.
        use super::materialize_stream::{CommitCheck, check_commit};
        let metadata_prefix = format!(
            "{}/metadata",
            prefix.strip_suffix("/data").expect("data location")
        );
        assert_eq!(
            check_commit(&*bridge, &metadata_prefix, 2, &gen3, None).await,
            CommitCheck::Landed(2),
            "version 2 names these parts: the error came after the commit"
        );
        assert_eq!(
            check_commit(&*bridge, &metadata_prefix, 2, &gen2, None).await,
            CommitCheck::NotLanded,
            "version 2 exists but names other parts"
        );
        assert_eq!(
            check_commit(&*bridge, &metadata_prefix, 3, &gen3, None).await,
            CommitCheck::NotLanded,
            "no version 3"
        );
    });
}

/// A publish fence that refuses.
struct RefusingFence;

#[async_trait::async_trait]
impl crate::services::ddl::PublishFence for RefusingFence {
    async fn check(&self) -> Result<()> {
        Err(anyhow!("lease moved to pod-elsewhere"))
    }
}

/// P2.4 fenced advance: a refused fence publishes nothing (no metadata version,
/// no data file left, no catalog flip), and two concurrent MATERIALIZEs of one
/// table in one process both succeed — serialized by the publish lock — instead
/// of the second losing the metadata CAS.
#[tokio::test]
#[serial_test::serial]
async fn materialize_is_fenced_and_serialized_per_table() {
    // Every run must rewrite so each one exercises the fenced publish.
    let _append = EnvGuard::set("PROXIMADB_MATERIALIZE_APPEND_MAX_ROWS", "0");
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (manager, dml) = dml_over_wal_table(
        temp_dir.path(),
        "CREATE TABLE inv (id TEXT NOT NULL, qty INT, PRIMARY KEY (id));",
        "inv.wal",
    )
    .await;
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let insert = parser
        .parse_dml("INSERT INTO inv (id, qty) VALUES ('i1', 5);")
        .expect("parse insert")
        .expect("insert stmt");
    dml.execute(insert).await.expect("insert");
    let bridge = Arc::new(IcebergObjectStoreBridge::from_url("memory:///fenced").unwrap());

    let err = dml
        .materialize_table_to_parquet_fenced(
            &*bridge,
            "memory:///fenced",
            "inv",
            None,
            &RefusingFence,
        )
        .await
        .expect_err("a refused fence fails the publication");
    assert!(format!("{err:#}").contains("pod-elsewhere"), "{err:#}");
    let all: Vec<object_store::path::Path> = bridge
        .list_objects(&object_store::path::Path::from("data"))
        .await
        .expect("list");
    assert!(
        all.iter()
            .all(|p| !p.as_ref().ends_with(".parquet") && !p.as_ref().ends_with(".metadata.json")),
        "nothing published or left behind: {all:?}"
    );
    let (catalog, id) = manager.resolve_table("inv").await.expect("resolve");
    assert!(
        catalog
            .get_table(&id)
            .await
            .expect("table")
            .storage_layouts
            .iter()
            .all(|l| l.name != "parquet-snapshot"),
        "the catalog was not flipped"
    );

    let (a, b) = futures::join!(
        dml.materialize_table_to_parquet(&*bridge, "memory:///fenced", "inv", None),
        dml.materialize_table_to_parquet(&*bridge, "memory:///fenced", "inv", None),
    );
    let location = a.expect("first publication");
    assert_eq!(b.expect("second publication"), location);
    let prefix = location.strip_prefix("memory:///fenced/").expect("prefix");
    let metadata_prefix = format!("{}/metadata", prefix.strip_suffix("/data").unwrap());
    assert_eq!(
        bridge
            .latest_metadata_version(&metadata_prefix)
            .await
            .expect("metadata"),
        Some(1),
        "two serialized commits: versions 0 and 1"
    );
    let layout = catalog
        .get_table(&id)
        .await
        .expect("table")
        .storage_layouts
        .into_iter()
        .find(|l| l.name == "parquet-snapshot")
        .expect("published layout");
    assert_eq!(
        layout
            .properties
            .get("iceberg_metadata_version")
            .map(String::as_str),
        Some("1")
    );
}

/// `point_lookup_relational` (PATH B PkLookup backend) returns the full row by
/// primary key in `schema.columns` order, and `None` for a missing key.
#[tokio::test]
async fn point_lookup_relational_returns_full_row_by_pk() {
    let (dml, _parser, _manager, _dir) = inventory(2).await;

    // Existing key → full row [id, status, qty] in schema order.
    let row = dml
        .point_lookup_relational("inv", "i2", None)
        .await
        .expect("lookup")
        .expect("row present");
    assert_eq!(row.len(), 3);
    assert_eq!(row[0], ProximaValue::String("i2".to_string()));
    assert_eq!(row[1], ProximaValue::String("active".to_string()));
    assert_eq!(row[2], ProximaValue::Int32(15));

    // Missing key → None.
    let missing = dml
        .point_lookup_relational("inv", "nope", None)
        .await
        .expect("lookup");
    assert!(missing.is_none(), "absent key returns None");
}

/// UPDATE/DELETE WHERE must honor NON-primary-key predicates (and the full
/// predicate of a mixed `pk = x AND col = y`), via the shared scan-filter
/// push-down — not the prior PK-only `extract_ids_from_where` which silently
/// ignored non-PK conditions.
#[tokio::test]
async fn update_delete_honor_non_primary_key_where_predicates() {
    use crate::services::record_store::DirectWalTableRecordStore;
    use crate::services::{FramedTableWalAppender, MemtableRecordStorage};

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let wal_path = temp_dir.path().join("dml-nonpk.wal");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;

    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let ddl_stmt = parser
        .parse_ddl("CREATE TABLE orders (id TEXT NOT NULL, status TEXT, PRIMARY KEY (id));")
        .expect("parse ddl")
        .expect("ddl stmt");
    ddl.execute(ddl_stmt).await.expect("create table");

    let wal_appender = Arc::new(
        FramedTableWalAppender::open(&wal_path)
            .await
            .expect("open WAL"),
    );
    let record_store = Arc::new(DirectWalTableRecordStore::new(
        Arc::new(MemtableRecordStorage::new()),
        wal_appender,
    ));
    let dml = dml_over(&manager, record_store);

    for (id, status) in [("o1", "active"), ("o2", "active"), ("o3", "inactive")] {
        exec(
            &dml,
            &parser,
            &format!("INSERT INTO orders (id, status) VALUES ('{id}', '{status}');"),
        )
        .await;
    }

    // (1) Non-PK WHERE UPDATE: only the two 'active' rows change.
    let r = exec(
        &dml,
        &parser,
        "UPDATE orders SET status = 'archived' WHERE status = 'active';",
    )
    .await;
    assert!(r.success);
    assert_eq!(r.rows_affected, 2, "only the two active rows update");
    assert_eq!(
        status_of(&dml, "orders", "o1").await.as_deref(),
        Some("archived")
    );
    assert_eq!(
        status_of(&dml, "orders", "o2").await.as_deref(),
        Some("archived")
    );
    assert_eq!(
        status_of(&dml, "orders", "o3").await.as_deref(),
        Some("inactive"),
        "non-matching row must be untouched"
    );

    // (2) Mixed pk + non-pk, the silent-bug fix: o3 is 'inactive', so the
    // `AND status = 'active'` must prevent the update even though id matches.
    let r = exec(
        &dml,
        &parser,
        "UPDATE orders SET status = 'hacked' WHERE id = 'o3' AND status = 'active';",
    )
    .await;
    assert!(r.success);
    assert_eq!(
        r.rows_affected, 0,
        "id matches but the non-PK condition fails"
    );
    assert_eq!(
        status_of(&dml, "orders", "o3").await.as_deref(),
        Some("inactive"),
        "row must NOT be mutated when the full predicate is not satisfied"
    );

    // (3) Non-PK WHERE DELETE: removes only the archived rows.
    let r = exec(
        &dml,
        &parser,
        "DELETE FROM orders WHERE status = 'archived';",
    )
    .await;
    assert!(r.success);
    assert_eq!(r.rows_affected, 2);
    assert_eq!(status_of(&dml, "orders", "o1").await, None, "o1 deleted");
    assert_eq!(status_of(&dml, "orders", "o2").await, None, "o2 deleted");
    assert_eq!(
        status_of(&dml, "orders", "o3").await.as_deref(),
        Some("inactive"),
        "o3 survives"
    );
}

/// INSERT and DELETE through `DmlService` bump catalog row-count statistics
/// so that subsequent route decisions reflect the current approximate cardinality.
#[tokio::test]
async fn insert_and_delete_update_catalog_row_count_statistics() {
    use crate::services::record_store::DirectWalTableRecordStore;
    use crate::services::{FramedTableWalAppender, MemtableRecordStorage};

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let wal_path = temp_dir.path().join("stats-feedback.wal");

    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;

    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let create_sql = "CREATE TABLE stat_rows (id TEXT NOT NULL, val TEXT, PRIMARY KEY (id));";
    let ddl_stmt = parser
        .parse_ddl(create_sql)
        .expect("parse ddl")
        .expect("ddl stmt");
    ddl.execute(ddl_stmt).await.expect("create table");

    let wal_appender = Arc::new(
        FramedTableWalAppender::open(&wal_path)
            .await
            .expect("open WAL"),
    );
    let record_store = Arc::new(DirectWalTableRecordStore::new(
        Arc::new(MemtableRecordStorage::new()),
        wal_appender,
    ));
    let dml = dml_over(&manager, record_store);

    // Pre-condition: row_count starts at 0 (no stats written yet).
    let (catalog_pre, table_id_pre) = manager
        .resolve_table("stat_rows")
        .await
        .expect("resolve table");
    let stats_pre = catalog_pre
        .get_statistics(&table_id_pre)
        .await
        .unwrap_or_default();
    assert_eq!(stats_pre.row_count, 0, "row_count must start at 0");

    // INSERT 3 rows → bump_row_count_stats adds +3.
    for i in 1..=3u32 {
        let sql = format!(
            "INSERT INTO stat_rows (id, val) VALUES ('r{}', 'v{}');",
            i, i
        );
        let stmt = parser
            .parse_dml(&sql)
            .expect("parse insert")
            .expect("dml stmt");
        dml.execute(stmt).await.expect("insert");
    }

    let (catalog_after_insert, table_id_after_insert) = manager
        .resolve_table("stat_rows")
        .await
        .expect("resolve table after insert");
    let stats_after_insert = catalog_after_insert
        .get_statistics(&table_id_after_insert)
        .await
        .unwrap_or_default();
    assert_eq!(
        stats_after_insert.row_count, 3,
        "row_count must be 3 after three inserts"
    );

    // DELETE 1 row → bump_row_count_stats subtracts 1.
    let del_stmt = parser
        .parse_dml("DELETE FROM stat_rows WHERE id = 'r1';")
        .expect("parse delete")
        .expect("dml stmt");
    dml.execute(del_stmt).await.expect("delete");

    let (catalog_after_delete, table_id_after_delete) = manager
        .resolve_table("stat_rows")
        .await
        .expect("resolve table after delete");
    let stats_after_delete = catalog_after_delete
        .get_statistics(&table_id_after_delete)
        .await
        .unwrap_or_default();
    assert_eq!(
        stats_after_delete.row_count, 2,
        "row_count must be 2 after one delete"
    );
    assert!(
        stats_after_delete.last_analyzed_ms.is_some(),
        "last_analyzed_ms must be set"
    );
}

/// T8: After INSERT with some NULL column values, `column_stats[col].null_count`
/// reflects the number of NULLs written. Null-free inserts leave null_count at 0/absent.
#[tokio::test]
async fn insert_null_values_update_column_null_count_statistics() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let wal_path = temp_dir.path().join("col-stats.wal");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;

    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let ddl_stmt = parser
        .parse_ddl("CREATE TABLE nullable_tbl (id TEXT NOT NULL, note TEXT, score FLOAT);")
        .expect("parse ddl")
        .expect("ddl");
    ddl.execute(ddl_stmt).await.expect("create table");

    let dml = wal_dml(&manager, &wal_path).await;

    // Row 1: note = NULL, score present.
    // Row 2: note present, score = NULL.
    // Row 3: both present.
    for stmt_sql in [
        "INSERT INTO nullable_tbl (id, note, score) VALUES ('r1', NULL, 1.0);",
        "INSERT INTO nullable_tbl (id, note, score) VALUES ('r2', 'hello', NULL);",
        "INSERT INTO nullable_tbl (id, note, score) VALUES ('r3', 'world', 2.0);",
    ] {
        let stmt = parser
            .parse_dml(stmt_sql)
            .expect("parse insert")
            .expect("dml stmt");
        dml.execute(stmt).await.expect("insert");
    }

    let (catalog, table_id) = manager
        .resolve_table("nullable_tbl")
        .await
        .expect("resolve");
    let stats = catalog.get_statistics(&table_id).await.unwrap_or_default();

    assert_eq!(stats.row_count, 3, "three rows inserted");
    assert_eq!(
        stats.column_stats.get("note").and_then(|cs| cs.null_count),
        Some(1),
        "note has 1 NULL across 3 inserts"
    );
    assert_eq!(
        stats.column_stats.get("score").and_then(|cs| cs.null_count),
        Some(1),
        "score has 1 NULL across 3 inserts"
    );
    // id is NOT NULL — null_count entry should be absent or 0.
    let id_null_count = stats
        .column_stats
        .get("id")
        .and_then(|cs| cs.null_count)
        .unwrap_or(0);
    assert_eq!(
        id_null_count, 0,
        "id is NOT NULL, no nulls should be counted"
    );
}

/// T9: After INSERT with NULL in nullable columns, `scan_table_records` returns rows with
/// `ProximaValue::Null` for those fields, and projection produces empty string for NULL values.
#[tokio::test]
async fn insert_nullable_values_are_scannable_and_project_null_correctly() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let wal_path = temp_dir.path().join("scan-null.wal");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;

    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let ddl_stmt = parser
            .parse_ddl("CREATE TABLE scan_null_tbl (id TEXT NOT NULL, tag TEXT, rating FLOAT, PRIMARY KEY (id));")
            .expect("parse ddl")
            .expect("ddl");
    ddl.execute(ddl_stmt).await.expect("create table");

    let dml = wal_dml(&manager, &wal_path).await;

    for sql in [
        "INSERT INTO scan_null_tbl (id, tag, rating) VALUES ('x1', NULL, 9.5);",
        "INSERT INTO scan_null_tbl (id, tag, rating) VALUES ('x2', 'beta', NULL);",
    ] {
        let stmt = parser.parse_dml(sql).expect("parse").expect("dml");
        dml.execute(stmt).await.expect("insert");
    }

    let (_schema, records) = dml
        .scan_table_records("scan_null_tbl", None)
        .await
        .expect("scan");
    assert_eq!(records.len(), 2, "two rows scanned");

    let find = |oid: &str| {
        records
            .iter()
            .find(|r| r.oid == oid)
            .unwrap_or_else(|| panic!("row {oid} not found"))
    };
    let prop_value = |record: &ProximaRecord, col: &str| -> Option<ProximaValue> {
        match record.props.get(col) {
            Some(proximadb_records::ProximaTreeNode::Value(v)) => Some(v.clone()),
            _ => None,
        }
    };
    let r_x1 = find("x1");
    assert_eq!(
        prop_value(r_x1, "tag"),
        Some(ProximaValue::Null),
        "x1.tag should be Null"
    );
    let r_x2 = find("x2");
    assert_eq!(
        prop_value(r_x2, "rating"),
        Some(ProximaValue::Null),
        "x2.rating should be Null"
    );

    // Projection: NULL columns surface as ProximaValue::Null in SELECT output.
    let result = dml
        .select_table_records_with_projection(
            "scan_null_tbl",
            &["id".to_string(), "tag".to_string(), "rating".to_string()],
            None,
            &[],
            None,
        )
        .await
        .expect("select");
    let x1_id = ProximaValue::String("x1".to_string());
    let x2_id = ProximaValue::String("x2".to_string());
    let row_x1 = result
        .rows
        .iter()
        .find(|r| r.first() == Some(&x1_id))
        .expect("x1 row in projection");
    // columns order: id, tag, rating → indices 0, 1, 2
    assert_eq!(
        row_x1.get(1),
        Some(&ProximaValue::Null),
        "x1.tag projects as Null"
    );
    let row_x2 = result
        .rows
        .iter()
        .find(|r| r.first() == Some(&x2_id))
        .expect("x2 row in projection");
    assert_eq!(
        row_x2.get(2),
        Some(&ProximaValue::Null),
        "x2.rating projects as Null"
    );
}

/// T9: `IS NULL` and `IS NOT NULL` predicates correctly filter rows with `ProximaValue::Null`
/// versus non-null values in `scan_table_records_with_predicates`.
#[tokio::test]
async fn is_null_predicate_filters_nullable_column_rows() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let wal_path = temp_dir.path().join("predicate-null.wal");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;

    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let ddl_stmt = parser
        .parse_ddl("CREATE TABLE null_pred_tbl (id TEXT NOT NULL, label TEXT, PRIMARY KEY (id));")
        .expect("parse ddl")
        .expect("ddl");
    ddl.execute(ddl_stmt).await.expect("create table");

    let dml = wal_dml(&manager, &wal_path).await;

    for sql in [
        "INSERT INTO null_pred_tbl (id, label) VALUES ('p1', NULL);",
        "INSERT INTO null_pred_tbl (id, label) VALUES ('p2', 'hello');",
        "INSERT INTO null_pred_tbl (id, label) VALUES ('p3', NULL);",
    ] {
        let stmt = parser.parse_dml(sql).expect("parse").expect("dml");
        dml.execute(stmt).await.expect("insert");
    }

    // IS NULL: should return p1 and p3 only.
    let is_null_predicate = RelationalSelectPredicateInput {
        column_name: "label".to_string(),
        condition: RelationalSelectPredicateCondition::IsNull { negated: false },
    };
    let (_schema, null_rows) = dml
        .scan_table_records_with_predicates("null_pred_tbl", None, &[is_null_predicate])
        .await
        .expect("scan IS NULL");
    let null_oids: Vec<&str> = null_rows.iter().map(|r| r.oid.as_str()).collect();
    assert!(null_oids.contains(&"p1"), "p1 must match IS NULL");
    assert!(null_oids.contains(&"p3"), "p3 must match IS NULL");
    assert!(!null_oids.contains(&"p2"), "p2 must not match IS NULL");

    // IS NOT NULL: should return only p2.
    let is_not_null_predicate = RelationalSelectPredicateInput {
        column_name: "label".to_string(),
        condition: RelationalSelectPredicateCondition::IsNull { negated: true },
    };
    let (_schema, not_null_rows) = dml
        .scan_table_records_with_predicates("null_pred_tbl", None, &[is_not_null_predicate])
        .await
        .expect("scan IS NOT NULL");
    let not_null_oids: Vec<&str> = not_null_rows.iter().map(|r| r.oid.as_str()).collect();
    assert!(not_null_oids.contains(&"p2"), "p2 must match IS NOT NULL");
    assert!(
        !not_null_oids.contains(&"p1"),
        "p1 must not match IS NOT NULL"
    );
    assert!(
        !not_null_oids.contains(&"p3"),
        "p3 must not match IS NOT NULL"
    );
}

/// T4: NOT IN predicate via `scan_table_records_with_predicates` excludes rows whose
/// column value appears in the exclusion set; IN includes only rows whose value is in the set.
#[tokio::test]
async fn in_and_not_in_predicates_filter_correctly() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let wal_path = temp_dir.path().join("in-pred.wal");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;

    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let ddl_stmt = parser
        .parse_ddl(
            "CREATE TABLE in_pred_tbl (id TEXT NOT NULL, status TEXT NOT NULL, PRIMARY KEY (id));",
        )
        .expect("parse ddl")
        .expect("ddl");
    ddl.execute(ddl_stmt).await.expect("create table");

    let dml = wal_dml(&manager, &wal_path).await;

    for sql in [
        "INSERT INTO in_pred_tbl (id, status) VALUES ('i1', 'active');",
        "INSERT INTO in_pred_tbl (id, status) VALUES ('i2', 'inactive');",
        "INSERT INTO in_pred_tbl (id, status) VALUES ('i3', 'pending');",
        "INSERT INTO in_pred_tbl (id, status) VALUES ('i4', 'active');",
    ] {
        let stmt = parser.parse_dml(sql).expect("parse").expect("dml");
        dml.execute(stmt).await.expect("insert");
    }

    // IN ('active', 'pending'): should return i1, i3, i4.
    let in_predicate = RelationalSelectPredicateInput {
        column_name: "status".to_string(),
        condition: RelationalSelectPredicateCondition::In {
            literals: vec![
                SqlValueLiteral::String("active".to_string()),
                SqlValueLiteral::String("pending".to_string()),
            ],
            negated: false,
        },
    };
    let (_schema, in_rows) = dml
        .scan_table_records_with_predicates("in_pred_tbl", None, &[in_predicate])
        .await
        .expect("scan IN");
    let in_oids: Vec<&str> = in_rows.iter().map(|r| r.oid.as_str()).collect();
    assert!(in_oids.contains(&"i1"), "i1 (active) matches IN");
    assert!(in_oids.contains(&"i3"), "i3 (pending) matches IN");
    assert!(in_oids.contains(&"i4"), "i4 (active) matches IN");
    assert!(!in_oids.contains(&"i2"), "i2 (inactive) excluded from IN");

    // NOT IN ('active'): should return i2 and i3.
    let not_in_predicate = RelationalSelectPredicateInput {
        column_name: "status".to_string(),
        condition: RelationalSelectPredicateCondition::In {
            literals: vec![SqlValueLiteral::String("active".to_string())],
            negated: true,
        },
    };
    let (_schema, not_in_rows) = dml
        .scan_table_records_with_predicates("in_pred_tbl", None, &[not_in_predicate])
        .await
        .expect("scan NOT IN");
    let not_in_oids: Vec<&str> = not_in_rows.iter().map(|r| r.oid.as_str()).collect();
    assert!(
        not_in_oids.contains(&"i2"),
        "i2 (inactive) matches NOT IN ('active')"
    );
    assert!(
        not_in_oids.contains(&"i3"),
        "i3 (pending) matches NOT IN ('active')"
    );
    assert!(
        !not_in_oids.contains(&"i1"),
        "i1 (active) excluded by NOT IN"
    );
    assert!(
        !not_in_oids.contains(&"i4"),
        "i4 (active) excluded by NOT IN"
    );
}

/// T4: LIKE and NOT LIKE predicates filter rows correctly via `scan_table_records_with_predicates`.
#[tokio::test]
async fn like_predicate_filters_correctly() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let wal_path = temp_dir.path().join("like-pred.wal");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;

    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let ddl_stmt = parser
        .parse_ddl(
            "CREATE TABLE like_tbl (id TEXT NOT NULL, name TEXT NOT NULL, PRIMARY KEY (id));",
        )
        .expect("parse ddl")
        .expect("ddl");
    ddl.execute(ddl_stmt).await.expect("create table");

    let dml = wal_dml(&manager, &wal_path).await;

    for sql in [
        "INSERT INTO like_tbl (id, name) VALUES ('l1', 'alice_admin');",
        "INSERT INTO like_tbl (id, name) VALUES ('l2', 'bob_user');",
        "INSERT INTO like_tbl (id, name) VALUES ('l3', 'alice_user');",
        "INSERT INTO like_tbl (id, name) VALUES ('l4', 'charlie');",
    ] {
        let stmt = parser.parse_dml(sql).expect("parse").expect("dml");
        dml.execute(stmt).await.expect("insert");
    }

    // LIKE 'alice%': should return l1 and l3.
    let like_predicate = RelationalSelectPredicateInput {
        column_name: "name".to_string(),
        condition: RelationalSelectPredicateCondition::Like {
            pattern: LikeMatcher::new("alice%").expect("pattern"),
            negated: false,
        },
    };
    let (_schema, like_rows) = dml
        .scan_table_records_with_predicates("like_tbl", None, &[like_predicate])
        .await
        .expect("scan LIKE");
    let like_oids: Vec<&str> = like_rows.iter().map(|r| r.oid.as_str()).collect();
    assert!(
        like_oids.contains(&"l1"),
        "l1 (alice_admin) matches LIKE 'alice%'"
    );
    assert!(
        like_oids.contains(&"l3"),
        "l3 (alice_user) matches LIKE 'alice%'"
    );
    assert!(!like_oids.contains(&"l2"), "l2 (bob_user) excluded");
    assert!(!like_oids.contains(&"l4"), "l4 (charlie) excluded");

    // NOT LIKE 'alice%': should return l2 and l4.
    let not_like_predicate = RelationalSelectPredicateInput {
        column_name: "name".to_string(),
        condition: RelationalSelectPredicateCondition::Like {
            pattern: LikeMatcher::new("alice%").expect("pattern"),
            negated: true,
        },
    };
    let (_schema, not_like_rows) = dml
        .scan_table_records_with_predicates("like_tbl", None, &[not_like_predicate])
        .await
        .expect("scan NOT LIKE");
    let not_like_oids: Vec<&str> = not_like_rows.iter().map(|r| r.oid.as_str()).collect();
    assert!(
        not_like_oids.contains(&"l2"),
        "l2 (bob_user) matches NOT LIKE 'alice%'"
    );
    assert!(
        not_like_oids.contains(&"l4"),
        "l4 (charlie) matches NOT LIKE 'alice%'"
    );
    assert!(!not_like_oids.contains(&"l1"), "l1 excluded by NOT LIKE");
    assert!(!not_like_oids.contains(&"l3"), "l3 excluded by NOT LIKE");
}

/// T9: UPDATE SET col = NULL on a nullable column succeeds and the column reads back as
/// `ProximaValue::Null`; UPDATE SET col = NULL on a NOT NULL column is rejected.
#[tokio::test]
async fn update_nullable_column_to_null_succeeds() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let wal_path = temp_dir.path().join("update-null.wal");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;

    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let ddl_stmt = parser
            .parse_ddl("CREATE TABLE upd_null_tbl (id TEXT NOT NULL, note TEXT, score FLOAT NOT NULL, PRIMARY KEY (id));")
            .expect("parse ddl")
            .expect("ddl");
    ddl.execute(ddl_stmt).await.expect("create table");

    let dml = wal_dml(&manager, &wal_path).await;

    let insert_stmt = parser
        .parse_dml("INSERT INTO upd_null_tbl (id, note, score) VALUES ('u1', 'initial', 1.5);")
        .expect("parse")
        .expect("dml");
    dml.execute(insert_stmt).await.expect("insert");

    // UPDATE nullable column to NULL — should succeed.
    let upd_stmt = parser
        .parse_dml("UPDATE upd_null_tbl SET note = NULL WHERE id = 'u1';")
        .expect("parse update")
        .expect("dml");
    dml.execute(upd_stmt)
        .await
        .expect("UPDATE note=NULL should succeed for nullable column");

    let prop_val = |record: &ProximaRecord, col: &str| -> Option<ProximaValue> {
        match record.props.get(col) {
            Some(proximadb_records::ProximaTreeNode::Value(v)) => Some(v.clone()),
            _ => None,
        }
    };

    let (_schema, rows) = dml
        .scan_table_records("upd_null_tbl", None)
        .await
        .expect("scan");
    let u1 = rows.iter().find(|r| r.oid == "u1").expect("u1 row");
    assert_eq!(
        prop_val(u1, "note"),
        Some(ProximaValue::Null),
        "note should be Null after UPDATE SET note=NULL"
    );

    // UPDATE NOT NULL column to NULL — should be rejected.
    let bad_upd_stmt = parser
        .parse_dml("UPDATE upd_null_tbl SET score = NULL WHERE id = 'u1';")
        .expect("parse bad update")
        .expect("dml");
    let err = dml.execute(bad_upd_stmt).await;
    assert!(
        err.is_err(),
        "UPDATE score=NULL should fail for NOT NULL column"
    );
    let err_msg = err.unwrap_err().to_string();
    assert!(
        err_msg.contains("cannot be NULL") || err_msg.contains("not nullable"),
        "error should mention NULL constraint: {err_msg}"
    );
}

/// CREATE TABLE via `DdlService` appears in `information_schema.tables` and `columns`,
/// and `DmlService` can resolve the table metadata immediately after DDL. Covers T9
/// DDL metadata round-trip: catalog write → introspection read → DML resolve.
#[tokio::test]
async fn ddl_create_table_visible_in_introspection_and_resolvable_by_dml() {
    use crate::services::CatalogIntrospectionService;

    let temp_dir = tempfile::tempdir().expect("tempdir");

    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;

    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let create_sql = "CREATE TABLE meta_test (id TEXT NOT NULL, label TEXT, score DECIMAL(10,4), PRIMARY KEY (id));";
    let ddl_stmt = parser
        .parse_ddl(create_sql)
        .expect("parse create table")
        .expect("ddl stmt");
    ddl.execute(ddl_stmt).await.expect("create table");

    // information_schema.tables must include the newly created table.
    let introspection = CatalogIntrospectionService::new(manager.clone());
    let result = introspection
            .execute_select(
                "SELECT table_schema, table_name FROM information_schema.tables WHERE table_name = 'meta_test'",
            )
            .await
            .expect("catalog introspection query")
            .expect("must return a result");
    let tables_result = result
        .rows
        .iter()
        .any(|row| row.iter().any(|v| v.contains("meta_test")));
    assert!(
        tables_result,
        "meta_test must appear in information_schema.tables"
    );

    // information_schema.columns must include all declared columns.
    let col_result = introspection
        .execute_select(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'meta_test'",
        )
        .await
        .expect("columns introspection query")
        .expect("must return columns result");
    let all_values: Vec<&str> = col_result
        .rows
        .iter()
        .flat_map(|row| row.iter().map(|v| v.as_str()))
        .collect();
    assert!(
        all_values.contains(&"id"),
        "id column must appear in information_schema.columns"
    );
    assert!(
        all_values.contains(&"label"),
        "label column must appear in information_schema.columns"
    );
    assert!(
        all_values.contains(&"score"),
        "score column must appear in information_schema.columns"
    );

    // DmlService must be able to resolve the table — verifies catalog → DML integration.
    let dml = DmlService::with_record_store_and_table_write_executor(
        manager.clone(),
        Arc::new(ExplainOnlyRecordStore),
        Arc::new(PlannedOnlyTableWriteExecutor::new()),
    );
    let (catalog, table_id) = manager
        .resolve_table("meta_test")
        .await
        .expect("DmlService must resolve DDL-created table");
    let schema = catalog
        .get_table(&table_id)
        .await
        .expect("get table schema");
    assert_eq!(schema.name, "meta_test");
    assert_eq!(schema.primary_key.len(), 1);
    assert_eq!(schema.primary_key[0], "id");

    // Explain a write plan into the table — end-to-end DDL → route planner round-trip.
    let explain_stmt = parser
        .parse_dml("INSERT INTO meta_test SELECT * FROM meta_test;")
        .expect("parse explain dml")
        .expect("dml stmt");
    let explanation = dml
        .explain_table_write(explain_stmt)
        .await
        .expect("explain table write must succeed for DDL-created table");
    assert_eq!(explanation.target_table, "meta_test");
}

#[tokio::test]
async fn ddl_constraints_surface_as_route_metadata_gaps() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;

    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let customers = parser
        .parse_ddl("CREATE TABLE customers (id TEXT NOT NULL, PRIMARY KEY (id));")
        .expect("parse customers")
        .expect("customers ddl");
    ddl.execute(customers).await.expect("create customers");

    let orders = parser
        .parse_ddl(
            "CREATE TABLE orders_with_constraints (
                    id TEXT NOT NULL,
                    email TEXT,
                    customer_id TEXT,
                    amount FLOAT,
                    PRIMARY KEY (id),
                    UNIQUE (email),
                    CHECK (amount > 0),
                    FOREIGN KEY (customer_id) REFERENCES customers(id) ON UPDATE CASCADE
                );",
        )
        .expect("parse orders")
        .expect("orders ddl");
    ddl.execute(orders).await.expect("create orders");

    let dml = DmlService::with_record_store_and_table_write_executor(
        manager.clone(),
        Arc::new(ExplainOnlyRecordStore),
        Arc::new(PlannedOnlyTableWriteExecutor::new()),
    );
    let explain_stmt = parser
        .parse_dml("INSERT INTO orders_with_constraints SELECT * FROM orders_with_constraints;")
        .expect("parse explain dml")
        .expect("dml stmt");
    let explanation = dml
        .explain_table_write(explain_stmt)
        .await
        .expect("explain table write");

    assert_eq!(explanation.target_table, "orders_with_constraints");
    assert!(
        explanation
            .route_metadata
            .constraint_enforcement
            .starts_with("partial_native_enforced:")
    );
    assert!(
        explanation
            .route_metadata
            .constraint_gaps
            .contains(&"unique_indexes_cataloged_not_enforced".to_string())
    );
    assert!(
        explanation
            .route_metadata
            .constraint_enforcement
            .contains("check")
    );
    assert!(
        explanation
            .route_metadata
            .constraint_enforcement
            .contains("unique_non_null_fail_closed")
    );
    assert!(
        explanation
            .route_metadata
            .constraint_enforcement
            .contains("foreign_key_non_null_fail_closed")
    );
    assert!(
        explanation
            .route_metadata
            .constraint_gaps
            .contains(&"foreign_keys_cataloged_not_enforced".to_string())
    );
}

#[tokio::test]
async fn delete_enforces_referential_actions() {
    use crate::services::{FramedTableWalAppender, MemtableRecordStorage};
    // TD-110: ON DELETE referential actions. Deleting a parent row triggers
    // NO ACTION (default → reject), CASCADE (delete children), or SET NULL
    // (clear the child FK) on child tables in the same namespace.
    use crate::query::table_write_executor::PlannedOnlyTableWriteExecutor;
    use crate::services::record_store::{DirectWalTableRecordStore, TableRecordGetRequest};

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    for create in [
        "CREATE TABLE customers (id TEXT NOT NULL, name TEXT, PRIMARY KEY (id));",
        "CREATE TABLE orders_restrict (id TEXT NOT NULL, customer_id TEXT, PRIMARY KEY (id), FOREIGN KEY (customer_id) REFERENCES customers (id));",
        "CREATE TABLE orders_cascade (id TEXT NOT NULL, customer_id TEXT, PRIMARY KEY (id), FOREIGN KEY (customer_id) REFERENCES customers (id) ON DELETE CASCADE);",
        "CREATE TABLE orders_setnull (id TEXT NOT NULL, customer_id TEXT, PRIMARY KEY (id), FOREIGN KEY (customer_id) REFERENCES customers (id) ON DELETE SET NULL);",
    ] {
        let stmt = parser
            .parse_ddl(create)
            .expect("parse create")
            .expect("ddl");
        ddl.execute(stmt).await.expect("create table");
    }

    let wal_appender = Arc::new(
        FramedTableWalAppender::open(temp_dir.path().join("refaction.wal"))
            .await
            .expect("open WAL"),
    );
    let record_store = Arc::new(DirectWalTableRecordStore::new(
        Arc::new(MemtableRecordStorage::new()),
        wal_appender,
    ));
    let dml = DmlService::with_record_store_and_table_write_executor(
        manager.clone(),
        record_store.clone(),
        Arc::new(PlannedOnlyTableWriteExecutor::new()),
    );
    let run = |sql: &'static str| parser.parse_dml(sql).expect("parse dml").expect("dml");

    // Sanity: the parser must carry ON DELETE actions into the catalog.
    let (catalog, id) = manager
        .resolve_table("orders_cascade")
        .await
        .expect("resolve cascade table");
    let cascade_table = catalog.get_table(&id).await.expect("cascade schema");
    assert!(
        cascade_table
            .relational_capabilities
            .constraints
            .iter()
            .any(|c| matches!(
                c,
                proximadb_catalog::ColumnConstraint::ForeignKey {
                    on_delete: Some(proximadb_catalog::ReferentialAction::Cascade),
                    ..
                }
            )),
        "ON DELETE CASCADE must survive into the catalog schema"
    );

    for sql in [
        "INSERT INTO customers (id, name) VALUES ('c1', 'Alice');",
        "INSERT INTO customers (id, name) VALUES ('c2', 'Bob');",
        "INSERT INTO customers (id, name) VALUES ('c3', 'Cara');",
        "INSERT INTO orders_restrict (id, customer_id) VALUES ('o1', 'c1');",
        "INSERT INTO orders_cascade (id, customer_id) VALUES ('oc1', 'c2');",
        "INSERT INTO orders_setnull (id, customer_id) VALUES ('os1', 'c3');",
    ] {
        dml.execute(run(sql)).await.expect("seed insert");
    }

    // NO ACTION (default): deleting c1 is rejected — o1 still references it.
    let err = dml
        .execute(run("DELETE FROM customers WHERE id = 'c1';"))
        .await
        .expect_err("NO ACTION must reject deleting a referenced parent");
    assert!(
        err.to_string().contains("ON DELETE NO ACTION"),
        "unexpected error: {err}"
    );

    let get = |table: &'static str, key: &'static str| {
        let store = record_store.clone();
        let manager = manager.clone();
        async move {
            let (catalog, id) = manager.resolve_table(table).await.expect("resolve");
            let schema = catalog.get_table(&id).await.expect("schema");
            store
                .get_by_key(
                    &schema,
                    TableRecordGetRequest {
                        table_id: id.name.clone(),
                        key: key.to_string(),
                        include_vector: false,
                        include_props: true,
                    },
                    None,
                    #[cfg(feature = "abac-policy")]
                    &ReadContext::system(SystemReadReason::Statistics, "dml::tests"),
                )
                .await
                .expect("get_by_key")
        }
    };

    // CASCADE: deleting c2 removes the referencing orders_cascade row.
    assert!(get("orders_cascade", "oc1").await.is_some());
    dml.execute(run("DELETE FROM customers WHERE id = 'c2';"))
        .await
        .expect("CASCADE delete of referenced parent must succeed");
    assert!(
        get("orders_cascade", "oc1").await.is_none(),
        "ON DELETE CASCADE must remove the child row"
    );

    // SET NULL: deleting c3 keeps the orders_setnull row but nulls its FK.
    dml.execute(run("DELETE FROM customers WHERE id = 'c3';"))
        .await
        .expect("SET NULL delete of referenced parent must succeed");
    let child = get("orders_setnull", "os1")
        .await
        .expect("ON DELETE SET NULL must keep the child row");
    assert!(
        matches!(
            child.props.get("customer_id"),
            None | Some(ProximaValue::Null)
        ),
        "ON DELETE SET NULL must clear the child FK column, got {:?}",
        child.props.get("customer_id")
    );
}

/// TD-110 S2: composite (multi-column) FOREIGN KEY — a composite-PK parent
/// + composite-FK child; dangling composite tuple is rejected at insert, and
/// CASCADE removes the child when the parent (matched on the full tuple) is
/// deleted.
#[tokio::test]
async fn delete_enforces_composite_fk() {
    use crate::query::table_write_executor::PlannedOnlyTableWriteExecutor;
    use crate::services::record_store::{DirectWalTableRecordStore, TableRecordGetRequest};
    use crate::services::{FramedTableWalAppender, MemtableRecordStorage};

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    for create in [
        "CREATE TABLE cmpar (region TEXT NOT NULL, pid TEXT NOT NULL, name TEXT, PRIMARY KEY (region, pid));",
        "CREATE TABLE cmchl_casc (id TEXT NOT NULL, c_region TEXT, c_pid TEXT, PRIMARY KEY (id), FOREIGN KEY (c_region, c_pid) REFERENCES cmpar (region, pid) ON DELETE CASCADE);",
    ] {
        let stmt = parser
            .parse_ddl(create)
            .expect("parse create")
            .expect("ddl");
        ddl.execute(stmt).await.expect("create table");
    }

    let wal_appender = Arc::new(
        FramedTableWalAppender::open(temp_dir.path().join("composite_fk.wal"))
            .await
            .expect("open WAL"),
    );
    let record_store = Arc::new(DirectWalTableRecordStore::new(
        Arc::new(MemtableRecordStorage::new()),
        wal_appender,
    ));
    let dml = DmlService::with_record_store_and_table_write_executor(
        manager.clone(),
        record_store.clone(),
        Arc::new(PlannedOnlyTableWriteExecutor::new()),
    );
    let run = |sql: &'static str| parser.parse_dml(sql).expect("parse dml").expect("dml");

    // Sanity: the composite (2-column) ON DELETE CASCADE FK survives into
    // the catalog.
    let (catalog, id) = manager.resolve_table("cmchl_casc").await.expect("resolve");
    let child_table = catalog.get_table(&id).await.expect("schema");
    assert!(
        child_table
            .relational_capabilities
            .constraints
            .iter()
            .any(|c| matches!(
                c,
                proximadb_catalog::ColumnConstraint::ForeignKey {
                    columns,
                    on_delete: Some(proximadb_catalog::ReferentialAction::Cascade),
                    ..
                } if columns.len() == 2
            )),
        "composite ON DELETE CASCADE FK must survive into the catalog"
    );

    dml.execute(run(
        "INSERT INTO cmpar (region, pid, name) VALUES ('us', 'p1', 'Al');",
    ))
    .await
    .expect("seed composite parent");

    // Dangling composite tuple is rejected.
    let err = dml
        .execute(run(
            "INSERT INTO cmchl_casc (id, c_region, c_pid) VALUES ('c9', 'xx', 'zz');",
        ))
        .await
        .expect_err("a dangling composite FK tuple must be rejected");
    assert!(
        err.to_string().contains("violates reference"),
        "unexpected error: {err}"
    );

    // Valid child, then CASCADE on the composite-PK parent removes it.
    dml.execute(run(
        "INSERT INTO cmchl_casc (id, c_region, c_pid) VALUES ('c1', 'us', 'p1');",
    ))
    .await
    .expect("seed composite child");
    let get = |key: &'static str| {
        let store = record_store.clone();
        let manager = manager.clone();
        async move {
            let (catalog, id) = manager.resolve_table("cmchl_casc").await.expect("resolve");
            let schema = catalog.get_table(&id).await.expect("schema");
            store
                .get_by_key(
                    &schema,
                    TableRecordGetRequest {
                        table_id: id.name.clone(),
                        key: key.to_string(),
                        include_vector: false,
                        include_props: true,
                    },
                    None,
                    #[cfg(feature = "abac-policy")]
                    &ReadContext::system(SystemReadReason::Statistics, "dml::tests"),
                )
                .await
                .expect("get_by_key")
        }
    };
    assert!(get("c1").await.is_some());
    dml.execute(run("DELETE FROM cmpar WHERE region = 'us' AND pid = 'p1';"))
        .await
        .expect("composite CASCADE delete must succeed");
    assert!(
        get("c1").await.is_none(),
        "composite CASCADE must remove the child row"
    );
}

/// TD-110 S3: cross-namespace FOREIGN KEY — a child in namespace B whose FK
/// references a parent in namespace A is found by ON DELETE child discovery
/// (a RESTRICT child blocks the parent delete; a CASCADE child is removed).
#[tokio::test]
async fn delete_enforces_cross_namespace_fk() {
    use crate::query::table_write_executor::PlannedOnlyTableWriteExecutor;
    use crate::services::record_store::{DirectWalTableRecordStore, TableRecordGetRequest};
    use crate::services::{FramedTableWalAppender, MemtableRecordStorage};

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let manager = Arc::new(CatalogManager::new());
    manager
        .create_native_catalog("native", temp_dir.path().to_string_lossy().as_ref())
        .await
        .expect("native catalog");
    let ddl = DdlService::new(manager.clone());
    for ns in ["xns_a", "xns_b"] {
        ddl.execute(DdlStatement::CreateNamespace {
            namespace: vec![ns.into()],
            if_not_exists: true,
            properties: HashMap::new(),
        })
        .await
        .expect("create namespace");
    }
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    for create in [
        "CREATE TABLE xns_a.xpar (id TEXT NOT NULL, name TEXT, PRIMARY KEY (id));",
        "CREATE TABLE xns_b.xchl_casc (id TEXT NOT NULL, pid TEXT, PRIMARY KEY (id), FOREIGN KEY (pid) REFERENCES xns_a.xpar (id) ON DELETE CASCADE);",
        "CREATE TABLE xns_b.xchl_restr (id TEXT NOT NULL, pid TEXT, PRIMARY KEY (id), FOREIGN KEY (pid) REFERENCES xns_a.xpar (id));",
    ] {
        let stmt = parser
            .parse_ddl(create)
            .expect("parse create")
            .expect("ddl");
        ddl.execute(stmt).await.expect("create table");
    }

    let wal_appender = Arc::new(
        FramedTableWalAppender::open(temp_dir.path().join("xns_fk.wal"))
            .await
            .expect("open WAL"),
    );
    let record_store = Arc::new(DirectWalTableRecordStore::new(
        Arc::new(MemtableRecordStorage::new()),
        wal_appender,
    ));
    let dml = DmlService::with_record_store_and_table_write_executor(
        manager.clone(),
        record_store.clone(),
        Arc::new(PlannedOnlyTableWriteExecutor::new()),
    );
    let run = |sql: &'static str| parser.parse_dml(sql).expect("parse dml").expect("dml");

    dml.execute(run(
        "INSERT INTO xns_a.xpar (id, name) VALUES ('p1', 'Al');",
    ))
    .await
    .expect("seed cross-ns parent");
    dml.execute(run(
        "INSERT INTO xns_b.xchl_restr (id, pid) VALUES ('r1', 'p1');",
    ))
    .await
    .expect("seed restrict child");

    // RESTRICT: deleting the parent is rejected — a child in ANOTHER
    // namespace still references it (cross-namespace child discovery).
    let err = dml
        .execute(run("DELETE FROM xns_a.xpar WHERE id = 'p1';"))
        .await
        .expect_err("cross-ns RESTRICT must reject the parent delete");
    assert!(
        err.to_string().contains("ON DELETE NO ACTION"),
        "unexpected error: {err}"
    );

    // Drop the RESTRICT child, add a CASCADE child, then the parent delete
    // cascades across namespaces.
    dml.execute(run("DELETE FROM xns_b.xchl_restr WHERE id = 'r1';"))
        .await
        .expect("remove restrict child");
    dml.execute(run(
        "INSERT INTO xns_b.xchl_casc (id, pid) VALUES ('c1', 'p1');",
    ))
    .await
    .expect("seed cascade child");

    let get_casc = |key: &'static str| {
        let store = record_store.clone();
        let manager = manager.clone();
        async move {
            let (catalog, id) = manager
                .resolve_table("xns_b.xchl_casc")
                .await
                .expect("resolve");
            let schema = catalog.get_table(&id).await.expect("schema");
            store
                .get_by_key(
                    &schema,
                    TableRecordGetRequest {
                        table_id: id.name.clone(),
                        key: key.to_string(),
                        include_vector: false,
                        include_props: true,
                    },
                    None,
                    #[cfg(feature = "abac-policy")]
                    &ReadContext::system(SystemReadReason::Statistics, "dml::tests"),
                )
                .await
                .expect("get_by_key")
        }
    };
    assert!(get_casc("c1").await.is_some());
    dml.execute(run("DELETE FROM xns_a.xpar WHERE id = 'p1';"))
        .await
        .expect("cross-ns CASCADE delete must succeed");
    assert!(
        get_casc("c1").await.is_none(),
        "cross-ns CASCADE must remove the child in the other namespace"
    );
}

/// TD-110 S1: N-level CASCADE recursion, cyclic-FK rejection (no partial
/// deletion), and the bounded-depth guard.
#[tokio::test]
async fn delete_cascade_recurses_and_rejects_cycles_and_depth() {
    use crate::query::table_write_executor::PlannedOnlyTableWriteExecutor;
    use crate::services::record_store::{DirectWalTableRecordStore, TableRecordGetRequest};
    use crate::services::{FramedTableWalAppender, MemtableRecordStorage};

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();

    // 3-level CASCADE chain: cascade_gp -> cascade_p -> cascade_c.
    for create in [
        "CREATE TABLE cascade_gp (id TEXT NOT NULL, PRIMARY KEY (id));",
        "CREATE TABLE cascade_p (id TEXT NOT NULL, gp_id TEXT, PRIMARY KEY (id), FOREIGN KEY (gp_id) REFERENCES cascade_gp (id) ON DELETE CASCADE);",
        "CREATE TABLE cascade_c (id TEXT NOT NULL, p_id TEXT, PRIMARY KEY (id), FOREIGN KEY (p_id) REFERENCES cascade_p (id) ON DELETE CASCADE);",
        // Cyclic CASCADE: cyc_a <-> cyc_b.
        "CREATE TABLE cyc_a (id TEXT NOT NULL, b_id TEXT, PRIMARY KEY (id), FOREIGN KEY (b_id) REFERENCES cyc_b (id) ON DELETE CASCADE);",
        "CREATE TABLE cyc_b (id TEXT NOT NULL, a_id TEXT, PRIMARY KEY (id), FOREIGN KEY (a_id) REFERENCES cyc_a (id) ON DELETE CASCADE);",
    ] {
        let stmt = parser
            .parse_ddl(create)
            .expect("parse create")
            .expect("ddl");
        ddl.execute(stmt).await.expect("create table");
    }
    // Depth-guard chain: depth_t0 .. depth_t16 (17 tables, linear CASCADE).
    let depth_root = "CREATE TABLE depth_t0 (id TEXT NOT NULL, PRIMARY KEY (id));";
    let stmt = parser
        .parse_ddl(depth_root)
        .expect("parse depth root")
        .expect("ddl");
    ddl.execute(stmt).await.expect("create depth_t0");
    for i in 1u32..=16 {
        let create = format!(
            "CREATE TABLE depth_t{i} (id TEXT NOT NULL, parent_id TEXT, PRIMARY KEY (id), FOREIGN KEY (parent_id) REFERENCES depth_t{} (id) ON DELETE CASCADE);",
            i - 1
        );
        let stmt = parser
            .parse_ddl(&create)
            .expect("parse depth create")
            .expect("ddl");
        ddl.execute(stmt).await.expect("create depth table");
    }

    let wal_appender = Arc::new(
        FramedTableWalAppender::open(temp_dir.path().join("td110s1.wal"))
            .await
            .expect("open WAL"),
    );
    let record_store = Arc::new(DirectWalTableRecordStore::new(
        Arc::new(MemtableRecordStorage::new()),
        wal_appender,
    ));
    let dml = DmlService::with_record_store_and_table_write_executor(
        manager.clone(),
        record_store.clone(),
        Arc::new(PlannedOnlyTableWriteExecutor::new()),
    );
    let run = |sql: &'static str| parser.parse_dml(sql).expect("parse dml").expect("dml");
    let get = |table: String, key: String| {
        let store = record_store.clone();
        let manager = manager.clone();
        async move {
            let (catalog, id) = manager.resolve_table(&table).await.expect("resolve");
            let schema = catalog.get_table(&id).await.expect("schema");
            store
                .get_by_key(
                    &schema,
                    TableRecordGetRequest {
                        table_id: id.name.clone(),
                        key,
                        include_vector: false,
                        include_props: true,
                    },
                    None,
                    #[cfg(feature = "abac-policy")]
                    &ReadContext::system(SystemReadReason::Statistics, "dml::tests"),
                )
                .await
                .expect("get_by_key")
        }
    };

    // ── Section 1: 3-level CASCADE recursion (the shipped bug orphaned the
    //    grandchild). ──
    for sql in [
        "INSERT INTO cascade_gp (id) VALUES ('g1');",
        "INSERT INTO cascade_p (id, gp_id) VALUES ('p1', 'g1');",
        "INSERT INTO cascade_c (id, p_id) VALUES ('c1', 'p1');",
    ] {
        dml.execute(run(sql)).await.expect("seed chain insert");
    }
    assert!(get("cascade_p".into(), "p1".into()).await.is_some());
    assert!(get("cascade_c".into(), "c1".into()).await.is_some());
    dml.execute(run("DELETE FROM cascade_gp WHERE id = 'g1';"))
        .await
        .expect("3-level CASCADE delete must succeed");
    assert!(
        get("cascade_p".into(), "p1".into()).await.is_none(),
        "CASCADE must recurse: level-1 child removed"
    );
    assert!(
        get("cascade_c".into(), "c1".into()).await.is_none(),
        "CASCADE must recurse to depth 2: grandchild removed (orphaned pre-S1)"
    );

    // ── Section 2: cyclic CASCADE FK rejected with NO partial deletion. ──
    // Seed with NULL FK values (exempt from the insert-time FK check) — a
    // cyclic CASCADE is a *schema* cycle, so the pre-pass detects it from
    // the FK graph alone; no data cycle is required to trigger it.
    for sql in [
        "INSERT INTO cyc_a (id) VALUES ('a1');",
        "INSERT INTO cyc_b (id) VALUES ('b1');",
    ] {
        dml.execute(run(sql)).await.expect("seed cycle insert");
    }
    let err = dml
        .execute(run("DELETE FROM cyc_a WHERE id = 'a1';"))
        .await
        .expect_err("cyclic CASCADE must be rejected");
    assert!(
        err.to_string().contains("cascade cycle"),
        "expected a cycle error, got: {err}"
    );
    // The cycle is detected before any mutation, so neither row is touched.
    assert!(
        get("cyc_a".into(), "a1".into()).await.is_some(),
        "cyclic-CASCADE rejection must not partially delete cyc_a"
    );
    assert!(
        get("cyc_b".into(), "b1".into()).await.is_some(),
        "cyclic-CASCADE rejection must not partially delete cyc_b"
    );

    // ── Section 3: bounded-depth guard trips on a 17-deep chain. ──
    dml.execute(run("INSERT INTO depth_t0 (id) VALUES ('d0');"))
        .await
        .expect("seed depth_t0");
    for i in 1u32..=16 {
        let sql = format!(
            "INSERT INTO depth_t{i} (id, parent_id) VALUES ('d{i}', 'd{}');",
            i - 1
        );
        let stmt = parser
            .parse_dml(&sql)
            .expect("parse depth insert")
            .expect("dml");
        dml.execute(stmt).await.expect("seed depth insert");
    }
    let err = dml
        .execute(run("DELETE FROM depth_t0 WHERE id = 'd0';"))
        .await
        .expect_err("an over-deep CASCADE chain must trip the depth guard");
    assert!(
        err.to_string().contains("maximum depth"),
        "expected a depth-guard error, got: {err}"
    );
}

#[tokio::test]
async fn dml_enforces_foreign_key_rejecting_missing_parent() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (manager, _) = catalog_with_default_namespace(temp_dir.path()).await;

    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    for ddl in [
        "CREATE TABLE customers_for_fk (id TEXT NOT NULL, PRIMARY KEY (id));",
        "CREATE TABLE orders_with_fk (id TEXT NOT NULL, customer_id TEXT, PRIMARY KEY (id), FOREIGN KEY (customer_id) REFERENCES customers_for_fk(id));",
    ] {
        let stmt = parser.parse_ddl(ddl).expect("parse ddl").expect("ddl stmt");
        DdlService::new(manager.clone())
            .execute(stmt)
            .await
            .expect("create table");
    }

    let dml = DmlService::with_record_store_and_table_write_executor(
        manager,
        Arc::new(ExplainOnlyRecordStore),
        Arc::new(PlannedOnlyTableWriteExecutor::new()),
    );

    // TD-110: FK references are now enforced (DmlService::enforce_foreign_keys).
    // No parent row exists (the explain-only store has no records), so the
    // child insert is rejected as a reference violation rather than the old
    // "not enforced yet" fail-close.
    let fk_insert = parser
        .parse_dml("INSERT INTO orders_with_fk (id, customer_id) VALUES ('o1', 'c1');")
        .expect("parse fk insert")
        .expect("fk insert");
    let fk_err = dml
        .execute(fk_insert)
        .await
        .expect_err("FK to a non-existent parent must be rejected");
    assert!(
        fk_err.to_string().contains("violates reference"),
        "unexpected error: {fk_err}"
    );
}

/// T15: `validate_record_batch_against_schema` passes for conforming records and returns `Err`
/// when a NOT NULL column receives `ProximaValue::Null` in a fast-lane (non-SQL) batch write.
#[tokio::test]
async fn fast_lane_schema_validation_rejects_null_for_not_null_column() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let wal_path = temp_dir.path().join("fast-lane-schema.wal");

    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;

    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let ddl_stmt = parser
            .parse_ddl(
                "CREATE TABLE fast_lane_tbl (id TEXT NOT NULL, label TEXT, score FLOAT NOT NULL, PRIMARY KEY (id));",
            )
            .expect("parse ddl")
            .expect("ddl");
    ddl.execute(ddl_stmt).await.expect("create table");

    let dml = wal_dml(&manager, &wal_path).await;

    // Conforming record: id=text, score=float, label=null (nullable).
    let ok_record = ProximaRecord {
        oid: "v1".to_string(),
        props: proximadb_records::ProximaTree::from([
            (
                "id".to_string(),
                ProximaTreeNode::Value(ProximaValue::String("v1".to_string())),
            ),
            (
                "score".to_string(),
                ProximaTreeNode::Value(ProximaValue::Float32(3.5)),
            ),
            (
                "label".to_string(),
                ProximaTreeNode::Value(ProximaValue::Null),
            ),
        ]),
        ..Default::default()
    };
    dml.validate_record_batch_against_schema("fast_lane_tbl", None, &[ok_record])
        .await
        .expect("conforming record must pass schema validation");

    // Violating record: score is NOT NULL but receives Null.
    let bad_record = ProximaRecord {
        oid: "v2".to_string(),
        props: proximadb_records::ProximaTree::from([
            (
                "id".to_string(),
                ProximaTreeNode::Value(ProximaValue::String("v2".to_string())),
            ),
            (
                "score".to_string(),
                ProximaTreeNode::Value(ProximaValue::Null),
            ),
        ]),
        ..Default::default()
    };
    let err = dml
        .validate_record_batch_against_schema("fast_lane_tbl", None, &[bad_record])
        .await;
    assert!(
        err.is_err(),
        "NOT NULL column with Null must fail fast-lane validation"
    );
    let err_val = err.unwrap_err();
    let chain: String = err_val
        .chain()
        .map(|e| e.to_string())
        .collect::<Vec<_>>()
        .join(": ");
    assert!(
        chain.contains("not nullable") || chain.contains("cannot be NULL"),
        "error chain should name the constraint: {chain}"
    );
}

/// T15: `validate_record_batch_against_schema` silently passes when the collection is not
/// registered as a relational table (non-relational / vector-only collections stay open).
#[tokio::test]
async fn fast_lane_schema_validation_skips_non_relational_collections() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let wal_path = temp_dir.path().join("fast-lane-skip.wal");

    let manager = Arc::new(CatalogManager::new());
    manager
        .create_native_catalog("native", temp_dir.path().to_string_lossy().as_ref())
        .await
        .expect("native catalog");

    let dml = wal_dml(&manager, &wal_path).await;

    // "unknown_collection" is not in xCatalog — validation must silently pass.
    let any_record = ProximaRecord {
        oid: "x1".to_string(),
        props: proximadb_records::ProximaTree::from([(
            "score".to_string(),
            ProximaTreeNode::Value(ProximaValue::Null),
        )]),
        ..Default::default()
    };
    dml.validate_record_batch_against_schema("unknown_collection", None, &[any_record])
        .await
        .expect("non-relational collection must skip schema validation");
}

/// T11: `explain_analyze_table_write` executes the write and returns the route explanation
/// enriched with `execution_elapsed_us` and `execution_rows_written`.
#[tokio::test]
async fn explain_analyze_executes_write_and_returns_execution_stats() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let wal_path = temp_dir.path().join("explain-analyze.wal");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;

    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let ddl_stmt = parser
        .parse_ddl(
            "CREATE TABLE analyze_tbl (id TEXT NOT NULL, val INTEGER NOT NULL, PRIMARY KEY (id));",
        )
        .expect("parse ddl")
        .expect("ddl");
    ddl.execute(ddl_stmt).await.expect("create table");

    let dml = wal_dml(&manager, &wal_path).await;

    let stmt = parser
        .parse_dml("INSERT INTO analyze_tbl (id, val) VALUES ('a1', 42), ('a2', 99);")
        .expect("parse")
        .expect("dml");
    let explanation = dml
        .explain_analyze_table_write(stmt, None)
        .await
        .expect("explain analyze must succeed");

    assert_eq!(explanation.target_table, "analyze_tbl");
    assert!(
        explanation.execution_elapsed_us.is_some(),
        "elapsed_us must be populated by EXPLAIN ANALYZE"
    );
    assert_eq!(
        explanation.execution_rows_written,
        Some(2),
        "rows_written must reflect the 2 inserted rows"
    );
}

/// T8: After INSERT, `column_stats[col].min_value` and `max_value` are updated to the
/// lexicographic min/max of the inserted values for String and integer columns.
#[tokio::test]
async fn insert_updates_column_min_max_statistics() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let wal_path = temp_dir.path().join("minmax-stats.wal");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;

    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let ddl_stmt = parser
            .parse_ddl(
                "CREATE TABLE minmax_tbl (id TEXT NOT NULL, name TEXT NOT NULL, score INTEGER NOT NULL, PRIMARY KEY (id));",
            )
            .expect("parse ddl")
            .expect("ddl");
    ddl.execute(ddl_stmt).await.expect("create table");

    let dml = wal_dml(&manager, &wal_path).await;

    for sql in [
        "INSERT INTO minmax_tbl (id, name, score) VALUES ('r1', 'charlie', 30);",
        "INSERT INTO minmax_tbl (id, name, score) VALUES ('r2', 'alice', 10);",
        "INSERT INTO minmax_tbl (id, name, score) VALUES ('r3', 'bob', 20);",
    ] {
        let stmt = parser.parse_dml(sql).expect("parse").expect("dml");
        dml.execute(stmt).await.expect("insert");
    }

    let (catalog, table_id) = manager.resolve_table("minmax_tbl").await.expect("resolve");
    let stats = catalog.get_statistics(&table_id).await.unwrap_or_default();

    // name is a TEXT column: min = 'alice', max = 'charlie'
    let name_stats = stats.column_stats.get("name").expect("name col stats");
    assert_eq!(
        name_stats.min_value.as_deref(),
        Some("alice"),
        "name min should be 'alice'"
    );
    assert_eq!(
        name_stats.max_value.as_deref(),
        Some("charlie"),
        "name max should be 'charlie'"
    );

    // score is an INTEGER column: min = +000000000000000000010, max = +000000000000000000030
    let score_stats = stats.column_stats.get("score").expect("score col stats");
    assert!(
        score_stats.min_value.is_some(),
        "score min must be populated"
    );
    assert!(
        score_stats.max_value.is_some(),
        "score max must be populated"
    );
    // The sortable min/max string for integer 10 sorts before 30.
    assert!(
        score_stats.min_value < score_stats.max_value,
        "score min must sort before max: min={:?} max={:?}",
        score_stats.min_value,
        score_stats.max_value
    );
}

#[tokio::test]
async fn insert_updates_column_ndv_statistics() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let wal_path = temp_dir.path().join("ndv-stats.wal");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;

    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let ddl_stmt = parser
        .parse_ddl(
            "CREATE TABLE ndv_tbl (id TEXT NOT NULL, category TEXT NOT NULL, PRIMARY KEY (id));",
        )
        .expect("parse ddl")
        .expect("ddl");
    ddl.execute(ddl_stmt).await.expect("create table");

    let dml = wal_dml(&manager, &wal_path).await;

    // Insert 4 rows: 3 distinct categories ('a', 'b', 'c'), 4 distinct ids.
    for sql in [
        "INSERT INTO ndv_tbl (id, category) VALUES ('r1', 'a');",
        "INSERT INTO ndv_tbl (id, category) VALUES ('r2', 'b');",
        "INSERT INTO ndv_tbl (id, category) VALUES ('r3', 'c');",
        "INSERT INTO ndv_tbl (id, category) VALUES ('r4', 'a');",
    ] {
        let stmt = parser.parse_dml(sql).expect("parse").expect("dml");
        dml.execute(stmt).await.expect("insert");
    }

    let (catalog, table_id) = manager.resolve_table("ndv_tbl").await.expect("resolve");
    let stats = catalog.get_statistics(&table_id).await.unwrap_or_default();

    // Verify row count (sanity check for the cap logic)
    assert_eq!(stats.row_count, 4, "row count must be 4");

    // id has 4 distinct values across the 4 single-row batches → additive estimate = 4
    let id_ndv = stats
        .column_stats
        .get("id")
        .and_then(|s| s.distinct_count)
        .expect("id distinct_count must be populated");
    assert!(id_ndv >= 1, "id NDV must be at least 1, got {id_ndv}");
    assert!(
        id_ndv <= stats.row_count,
        "id NDV ({id_ndv}) must not exceed row count ({})",
        stats.row_count
    );

    // category has values within each single-row batch → additive estimate = 4 (one per batch),
    // capped at row_count = 4.
    let cat_ndv = stats
        .column_stats
        .get("category")
        .and_then(|s| s.distinct_count)
        .expect("category distinct_count must be populated");
    assert!(
        cat_ndv >= 1,
        "category NDV must be at least 1, got {cat_ndv}"
    );
    assert!(
        cat_ndv <= stats.row_count,
        "category NDV ({cat_ndv}) must not exceed row count ({})",
        stats.row_count
    );
}

/// T18: cross-surface conformance — DML SQL INSERT and fast-lane
/// `validate_record_batch_against_schema` must make the same accept/reject decision
/// for the same logical row, so REST/gRPC/Arrow Flight callers see the same constraint
/// behavior as SQL clients.
#[tokio::test]
async fn dml_and_fast_lane_agree_on_not_null_constraint() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let wal_path = temp_dir.path().join("conformance.wal");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;

    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let ddl_stmt = parser
        .parse_ddl(
            "CREATE TABLE conf_tbl (id TEXT NOT NULL, label TEXT NOT NULL, PRIMARY KEY (id));",
        )
        .expect("parse ddl")
        .expect("ddl");
    ddl.execute(ddl_stmt).await.expect("create table");

    let dml = wal_dml(&manager, &wal_path).await;

    // -------- conforming row: both surfaces must accept --------
    let dml_ok = parser
        .parse_dml("INSERT INTO conf_tbl (id, label) VALUES ('k1', 'present');")
        .expect("parse")
        .expect("dml");
    dml.execute(dml_ok)
        .await
        .expect("DML must accept conforming row");

    let mut ok_props = std::collections::HashMap::new();
    ok_props.insert(
        "id".to_string(),
        ProximaTreeNode::Value(ProximaValue::String("k2".to_string())),
    );
    ok_props.insert(
        "label".to_string(),
        ProximaTreeNode::Value(ProximaValue::String("present".to_string())),
    );
    let ok_record = ProximaRecord {
        oid: "k2".to_string(),
        props: ok_props,
        ..Default::default()
    };
    dml.validate_record_batch_against_schema("conf_tbl", None, &[ok_record])
        .await
        .expect("fast-lane must accept conforming row");

    // -------- violating row: both surfaces must reject --------
    let dml_bad = parser
        .parse_dml("INSERT INTO conf_tbl (id, label) VALUES ('k3', NULL);")
        .expect("parse")
        .expect("dml");
    let dml_err = dml
        .execute(dml_bad)
        .await
        .expect_err("DML must reject NULL for NOT NULL column");

    let mut bad_props = std::collections::HashMap::new();
    bad_props.insert(
        "id".to_string(),
        ProximaTreeNode::Value(ProximaValue::String("k4".to_string())),
    );
    bad_props.insert(
        "label".to_string(),
        ProximaTreeNode::Value(ProximaValue::Null),
    );
    let bad_record = ProximaRecord {
        oid: "k4".to_string(),
        props: bad_props,
        ..Default::default()
    };
    let fast_lane_err = dml
        .validate_record_batch_against_schema("conf_tbl", None, &[bad_record])
        .await
        .expect_err("fast-lane must reject NULL for NOT NULL column");

    // Both error chains must reference the constraint that was violated.
    let dml_chain: String = dml_err
        .chain()
        .map(|e| e.to_string())
        .collect::<Vec<_>>()
        .join(": ");
    let fast_lane_chain: String = fast_lane_err
        .chain()
        .map(|e| e.to_string())
        .collect::<Vec<_>>()
        .join(": ");
    let mentions_constraint = |s: &str| {
        s.contains("not nullable") || s.contains("cannot be NULL") || s.contains("NOT NULL")
    };
    assert!(
        mentions_constraint(&dml_chain),
        "DML error chain should explain NOT NULL violation: {dml_chain}"
    );
    assert!(
        mentions_constraint(&fast_lane_chain),
        "fast-lane error chain should explain NOT NULL violation: {fast_lane_chain}"
    );
}

/// T18: cross-surface conformance — DML SQL INSERT and fast-lane validation must agree on
/// type mismatches. A string value in an integer column must be rejected by both surfaces
/// regardless of the exact error wording.
#[tokio::test]
async fn dml_and_fast_lane_agree_on_type_mismatch() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let wal_path = temp_dir.path().join("type-conformance.wal");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;

    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let ddl_stmt = parser
        .parse_ddl(
            "CREATE TABLE type_tbl (id TEXT NOT NULL, score INTEGER NOT NULL, PRIMARY KEY (id));",
        )
        .expect("parse ddl")
        .expect("ddl");
    ddl.execute(ddl_stmt).await.expect("create table");

    let dml = wal_dml(&manager, &wal_path).await;

    // DML SQL path: 'not-an-int' in an INTEGER column must fail at literal coercion.
    let dml_bad = parser
        .parse_dml("INSERT INTO type_tbl (id, score) VALUES ('k1', 'not-an-int');")
        .expect("parse")
        .expect("dml");
    let dml_err = dml
        .execute(dml_bad)
        .await
        .expect_err("DML must reject string literal for INTEGER column");

    // Fast-lane path: ProximaValue::String in an Int32 column must fail validation.
    let mut bad_props = std::collections::HashMap::new();
    bad_props.insert(
        "id".to_string(),
        ProximaTreeNode::Value(ProximaValue::String("k2".to_string())),
    );
    bad_props.insert(
        "score".to_string(),
        ProximaTreeNode::Value(ProximaValue::String("not-an-int".to_string())),
    );
    let bad_record = ProximaRecord {
        oid: "k2".to_string(),
        props: bad_props,
        ..Default::default()
    };
    let fast_lane_err = dml
        .validate_record_batch_against_schema("type_tbl", None, &[bad_record])
        .await
        .expect_err("fast-lane must reject ProximaValue::String for INTEGER column");

    // Both error chains must mention the integer column or expected type so callers can
    // diagnose the violation. Exact wording differs between paths; both must be informative.
    let dml_chain: String = dml_err
        .chain()
        .map(|e| e.to_string())
        .collect::<Vec<_>>()
        .join(": ");
    let fast_lane_chain: String = fast_lane_err
        .chain()
        .map(|e| e.to_string())
        .collect::<Vec<_>>()
        .join(": ");
    let mentions_type = |s: &str| {
        let lower = s.to_lowercase();
        lower.contains("integer") || lower.contains("int32") || lower.contains("int64")
    };
    assert!(
        mentions_type(&dml_chain),
        "DML error chain should explain integer-type violation: {dml_chain}"
    );
    assert!(
        mentions_type(&fast_lane_chain),
        "fast-lane error chain should explain integer-type violation: {fast_lane_chain}"
    );
}

#[tokio::test]
async fn insert_marks_statistics_with_last_analyzed_timestamp() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let wal_path = temp_dir.path().join("stale-stats.wal");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;

    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let ddl_stmt = parser
        .parse_ddl(
            "CREATE TABLE stale_tbl (id TEXT NOT NULL, val INTEGER NOT NULL, PRIMARY KEY (id));",
        )
        .expect("parse ddl")
        .expect("ddl");
    ddl.execute(ddl_stmt).await.expect("create table");

    let dml = wal_dml(&manager, &wal_path).await;

    let pre_insert_ms = DmlService::now_unix_ms();
    let stmt = parser
        .parse_dml("INSERT INTO stale_tbl (id, val) VALUES ('r1', 42);")
        .expect("parse")
        .expect("dml");
    dml.execute(stmt).await.expect("insert");
    let post_insert_ms = DmlService::now_unix_ms();

    let (catalog, table_id) = manager.resolve_table("stale_tbl").await.expect("resolve");
    let stats = catalog.get_statistics(&table_id).await.unwrap_or_default();

    // last_analyzed_ms must be set and within the wall-clock window of the INSERT.
    let last_ms = stats
        .last_analyzed_ms
        .expect("last_analyzed_ms must be populated after INSERT");
    assert!(
        last_ms >= pre_insert_ms && last_ms <= post_insert_ms,
        "last_analyzed_ms ({last_ms}) must be within [{pre_insert_ms}, {post_insert_ms}]"
    );

    // Stats are fresh inside a generous TTL window and stale outside it.
    assert!(
        !stats.is_stale(last_ms, 60_000),
        "stats updated at now must not be stale within a 60s TTL"
    );
    assert!(
        stats.is_stale(last_ms + 120_000, 60_000),
        "stats 120s old must be stale under a 60s TTL"
    );
}

// ── Catalog cost of one write statement's statistics ────────────────────────

/// A SQL table on the server's default backend, `SystemCatalog`, opened the way
/// `SharedServices::new` opens it for an object-store metadata URL: local WAL,
/// snapshot published to the object store on every commit
/// (`requires_snapshot_on_commit`). The catalog sits behind
/// [`crate::testing::HookedCatalog`], which counts its statistics reads and
/// writes; the object store is a [`crate::testing::CountingStore`].
struct StatementCostFixture {
    /// Keeps the catalog WAL and the table WAL alive.
    _temp_dir: tempfile::TempDir,
    manager: Arc<CatalogManager>,
    /// The `SystemCatalog` itself, without the counting decorator.
    inner: Arc<dyn proximadb_catalog::Catalog>,
    counter: Arc<crate::testing::StatisticsCounter>,
    ledger: Arc<crate::testing::IoLedger>,
    dml: Arc<DmlService>,
    parser: crate::query::sql_frontend::SqlFrontendParser,
}

/// What one write statement cost the catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StatementCatalogCost {
    /// `get_statistics` calls.
    reads: usize,
    /// `update_statistics` calls: each is one catalog commit (`UpsertStatistics`).
    commits: usize,
    /// Requests to the snapshot store's object store — the snapshot
    /// publications those commits trigger.
    object_store_requests: u64,
}

impl StatementCostFixture {
    async fn new() -> Self {
        use crate::services::record_store::DirectWalTableRecordStore;
        use crate::services::{FramedTableWalAppender, MemtableRecordStorage};
        use crate::storage::trait_components::path_resolver::DrPathBuilder;
        use crate::testing::{CountingStore, HookedCatalog, IoLedger, StatisticsCounter};

        let temp_dir = tempfile::tempdir().expect("tempdir");
        let wal_path = temp_dir.path().join("catalog").join("system-catalog.wal");
        std::fs::create_dir_all(wal_path.parent().expect("parent")).expect("catalog dir");
        let ledger = Arc::new(IoLedger::default());
        let snapshot_store = Arc::new(
            crate::services::catalog_snapshot_store::ObjectStoreSnapshotStore::new(
                proximadb_object_store::ProximaObjectStore::new(Arc::new(CountingStore {
                    inner: Arc::new(object_store::memory::InMemory::new()),
                    ledger: ledger.clone(),
                })),
                "memory:///",
                DrPathBuilder::system_catalog_manifests_subprefix(),
            ),
        );
        let system_catalog =
            crate::services::system_catalog::SystemCatalog::open_with_snapshot_store(
                "default",
                &wal_path,
                snapshot_store,
            )
            .await
            .expect("open object-store system catalog");
        let inner: Arc<dyn proximadb_catalog::Catalog> = Arc::new(system_catalog);
        let counter = Arc::new(StatisticsCounter::default());
        let manager = Arc::new(CatalogManager::new());
        manager
            .register(Arc::new(HookedCatalog {
                inner: inner.clone(),
                hooks: counter.clone(),
            }))
            .await
            .expect("register default catalog");

        DdlService::new(manager.clone())
            .execute(DdlStatement::CreateNamespace {
                namespace: vec!["default".into()],
                if_not_exists: true,
                properties: HashMap::new(),
            })
            .await
            .expect("create namespace");
        let parser = crate::query::sql_frontend::SqlFrontendParser::new();
        DdlService::new(manager.clone())
            .execute(
                parser
                    .parse_ddl(
                        "CREATE TABLE cost_tbl (id TEXT NOT NULL, note TEXT, n INTEGER, \
                         PRIMARY KEY (id));",
                    )
                    .expect("parse ddl")
                    .expect("ddl"),
            )
            .await
            .expect("create table");

        let dml = Arc::new(DmlService::with_record_store_and_table_write_executor(
            manager.clone(),
            Arc::new(DirectWalTableRecordStore::new(
                Arc::new(MemtableRecordStorage::new()),
                Arc::new(
                    FramedTableWalAppender::open(temp_dir.path().join("cost.wal"))
                        .await
                        .expect("open table WAL"),
                ),
            )),
            Arc::new(PlannedOnlyTableWriteExecutor::new()),
        ));
        Self {
            _temp_dir: temp_dir,
            manager,
            inner,
            counter,
            ledger,
            dml,
            parser,
        }
    }

    /// Zero the counters, run `statement`, and read them back. `statement`
    /// owns what it runs against; nothing of this fixture is borrowed by it.
    async fn cost_of<Fut>(&self, statement: Fut) -> StatementCatalogCost
    where
        Fut: std::future::Future<Output = ()>,
    {
        self.counter.reset();
        self.ledger.reset();
        statement.await;
        StatementCatalogCost {
            reads: self.counter.gets(),
            commits: self.counter.updates(),
            object_store_requests: self.ledger.requests(),
        }
    }

    /// What ONE statistics commit costs the object store: a commit issued
    /// directly on the catalog (so it passes no counter) with the request
    /// ledger zeroed. The control the statement costs are compared to.
    async fn one_commit_requests(&self) -> u64 {
        let (_, table_id) = self
            .manager
            .resolve_table("cost_tbl")
            .await
            .expect("resolve");
        let mut stats = self.statistics().await;
        stats.row_count += 1;
        let inner = self.inner.clone();
        self.cost_of(async move {
            inner
                .update_statistics(&table_id, stats)
                .await
                .expect("control commit");
        })
        .await
        .object_store_requests
    }

    /// The catalog cost of one autocommit single-row INSERT.
    async fn insert_cost(&self, id: &str, note: Option<&str>, n: i64) -> StatementCatalogCost {
        let dml = self.dml.clone();
        let statement = self.insert(id, note, n);
        self.cost_of(async move {
            dml.execute(statement).await.expect("insert");
        })
        .await
    }

    /// The catalog cost of one transaction running `statements`.
    async fn transaction_cost(&self, statements: Vec<DmlStatement>) -> StatementCatalogCost {
        let dml = self.dml.clone();
        self.cost_of(async move {
            commit_atomically(&dml, statements).await;
        })
        .await
    }

    fn insert(&self, id: &str, note: Option<&str>, n: i64) -> DmlStatement {
        let note = note.map_or("NULL".to_string(), |note| format!("'{note}'"));
        self.parser
            .parse_dml(&format!(
                "INSERT INTO cost_tbl (id, note, n) VALUES ('{id}', {note}, {n});"
            ))
            .expect("parse insert")
            .expect("dml")
    }

    /// The table's statistics, read on the catalog itself — not through the
    /// counting decorator, so the counters and the read gate stay untouched.
    async fn statistics(&self) -> CatalogTableStatistics {
        let (_, table_id) = self
            .manager
            .resolve_table("cost_tbl")
            .await
            .expect("resolve");
        self.inner
            .get_statistics(&table_id)
            .await
            .unwrap_or_default()
    }
}

/// Prints what single-row INSERTs cost the catalog on an object-store
/// deployment: one autocommit INSERT with a NULL and one without, one INSERT
/// inside a transaction, and three. The pins live in
/// `one_insert_is_one_catalog_commit`; this is the measurement both the before
/// and the after tree run.
#[tokio::test]
async fn insert_statistics_cost_is_measured() {
    let fx = StatementCostFixture::new().await;

    // Control: one statistics commit, issued directly on the catalog.
    let one_commit_requests = fx.one_commit_requests().await;

    let with_null = fx.insert_cost("m1", None, 1).await;
    let without_null = fx.insert_cost("m2", Some("x"), 2).await;
    let one_statement_txn = fx.transaction_cost(vec![fx.insert("m3", None, 3)]).await;
    let three_statement_txn = fx
        .transaction_cost(vec![
            fx.insert("m4", None, 4),
            fx.insert("m5", Some("y"), 5),
            fx.insert("m6", None, 6),
        ])
        .await;
    eprintln!(
        "one statistics commit (control): {} object-store requests",
        one_commit_requests
    );
    for (what, cost) in [
        ("autocommit INSERT, one NULL", with_null),
        ("autocommit INSERT, no NULL", without_null),
        ("transaction, one INSERT", one_statement_txn),
        ("transaction, three INSERTs", three_statement_txn),
    ] {
        eprintln!(
            "{what}: {} catalog commits, {} get_statistics, {} object-store requests",
            cost.commits, cost.reads, cost.object_store_requests
        );
    }
    assert!(
        one_commit_requests > 0,
        "an object-store catalog publishes a snapshot on every commit"
    );
}

/// One INSERT statement is ONE catalog commit: one `get_statistics`, one
/// `update_statistics` — with a NULL or without, in autocommit or as a
/// transaction's only statement. On an object-store catalog every statistics
/// commit publishes a snapshot (`requires_snapshot_on_commit`), so the commit
/// count is also the number of publications; the control is one statistics
/// commit issued directly. A transaction pays once per statement, not once per
/// statistics family.
#[tokio::test]
async fn one_insert_is_one_catalog_commit() {
    let fx = StatementCostFixture::new().await;
    let one_commit = fx.one_commit_requests().await;
    assert!(
        one_commit > 0,
        "an object-store catalog publishes a snapshot on every commit"
    );

    let with_null = fx.insert_cost("p1", None, 1).await;
    let without_null = fx.insert_cost("p2", Some("x"), 2).await;
    let one_statement_txn = fx.transaction_cost(vec![fx.insert("p3", None, 3)]).await;
    for (what, cost) in [
        ("autocommit INSERT, one NULL", with_null),
        ("autocommit INSERT, no NULL", without_null),
        ("transaction, one INSERT", one_statement_txn),
    ] {
        assert_eq!(
            (cost.reads, cost.commits),
            (1, 1),
            "{what}: one statistics read, one catalog commit"
        );
        assert_eq!(
            cost.object_store_requests, one_commit,
            "{what}: exactly one snapshot publication"
        );
    }

    let three_statement_txn = fx
        .transaction_cost(vec![
            fx.insert("p4", None, 4),
            fx.insert("p5", Some("y"), 5),
            fx.insert("p6", None, 6),
        ])
        .await;
    assert_eq!(
        (three_statement_txn.reads, three_statement_txn.commits),
        (3, 3),
        "a transaction is one commit per statement"
    );
    assert_eq!(
        three_statement_txn.object_store_requests,
        3 * one_commit,
        "one snapshot publication per statement"
    );

    // Every family still moved: the record carries all four.
    let stats = fx.statistics().await;
    assert_eq!(stats.row_count, 1 + 6, "the control's row plus six INSERTs");
    assert_eq!(
        stats
            .column_stats
            .get("note")
            .and_then(|column| column.null_count),
        Some(4),
        "the NULL counts of the INSERTs that wrote one"
    );
    let n = stats.column_stats.get("n").expect("n has statistics");
    let sortable = |value: i64| DmlService::value_to_minmax_string(&ProximaValue::Int64(value));
    assert_eq!(
        (
            n.min_value.as_deref(),
            n.max_value.as_deref(),
            n.distinct_count
        ),
        (sortable(1).as_deref(), sortable(6).as_deref(), Some(6)),
        "min/max widened and NDV accumulated"
    );
}

/// The one-commit fold is the four read-modify-writes it replaced, arithmetic
/// for arithmetic. `legacy` is those helpers' arithmetic, applied one family at
/// a time as four separate commits were; any sequence of statements must leave
/// the same record either way.
#[test]
fn statistics_delta_fold_matches_the_four_helpers_it_replaced() {
    use proximadb_catalog::CatalogColumnStatistics;
    use std::collections::HashMap;

    fn same_column(left: &CatalogColumnStatistics, right: &CatalogColumnStatistics) -> bool {
        left.null_count == right.null_count
            && left.min_value == right.min_value
            && left.max_value == right.max_value
            && left.distinct_count == right.distinct_count
            && left.avg_size_bytes == right.avg_size_bytes
    }

    fn same_columns(
        left: &HashMap<String, CatalogColumnStatistics>,
        right: &HashMap<String, CatalogColumnStatistics>,
    ) -> bool {
        left.len() == right.len()
            && left.iter().all(|(column, stats)| {
                right
                    .get(column)
                    .is_some_and(|other| same_column(stats, other))
            })
    }

    fn same_record(left: &CatalogTableStatistics, right: &CatalogTableStatistics) -> bool {
        left.row_count == right.row_count
            && left.size_bytes == right.size_bytes
            && left.file_count == right.file_count
            && left.last_analyzed_ms == right.last_analyzed_ms
            && same_columns(&left.column_stats, &right.column_stats)
    }

    fn legacy(stats: &mut CatalogTableStatistics, delta: &StatisticsDelta, now_ms: i64) {
        // bump_row_count_stats
        stats.row_count = if delta.row_delta >= 0 {
            stats.row_count.saturating_add(delta.row_delta as u64)
        } else {
            stats
                .row_count
                .saturating_sub(delta.row_delta.unsigned_abs())
        };
        stats.last_analyzed_ms = Some(now_ms);
        // bump_column_null_counts
        for (column, null_delta) in &delta.null_counts {
            if *null_delta > 0 {
                let column_stats = stats.column_stats.entry(column.clone()).or_default();
                column_stats.null_count = Some(
                    column_stats
                        .null_count
                        .unwrap_or(0)
                        .saturating_add(*null_delta),
                );
            }
        }
        stats.last_analyzed_ms = Some(now_ms);
        // bump_column_minmax
        for (column, (batch_min, batch_max)) in &delta.column_minmax {
            let column_stats = stats.column_stats.entry(column.clone()).or_default();
            column_stats.min_value = Some(match column_stats.min_value.take() {
                Some(existing) if existing <= *batch_min => existing,
                _ => batch_min.clone(),
            });
            column_stats.max_value = Some(match column_stats.max_value.take() {
                Some(existing) if existing >= *batch_max => existing,
                _ => batch_max.clone(),
            });
        }
        stats.last_analyzed_ms = Some(now_ms);
        // bump_column_ndv
        let row_count_cap = stats.row_count.max(1);
        for (column, batch_ndv) in &delta.column_ndv {
            let column_stats = stats.column_stats.entry(column.clone()).or_default();
            let new_ndv = column_stats
                .distinct_count
                .unwrap_or(0)
                .saturating_add(*batch_ndv);
            column_stats.distinct_count = Some(new_ndv.min(row_count_cap));
        }
        stats.last_analyzed_ms = Some(now_ms);
    }

    let sortable = |value: i64| DmlService::value_to_minmax_string(&ProximaValue::Int64(value));

    // An INSERT into an empty table moves every family.
    let mut stats = CatalogTableStatistics::default();
    StatisticsDelta {
        row_delta: 1,
        null_counts: vec![("note".to_string(), 1), ("n".to_string(), 0)],
        column_minmax: HashMap::from([(
            "n".to_string(),
            (format!("{:+020}", 10i64), format!("{:+020}", 20i64)),
        )]),
        column_ndv: HashMap::from([("n".to_string(), 1), ("id".to_string(), 1)]),
    }
    .apply_to(&mut stats, 7);
    assert_eq!(stats.row_count, 1);
    assert_eq!(stats.last_analyzed_ms, Some(7));
    let n = stats.column_stats.get("n").expect("n has statistics");
    assert_eq!(
        (
            n.min_value.as_deref(),
            n.max_value.as_deref(),
            n.distinct_count,
            n.null_count
        ),
        (
            sortable(10).as_deref(),
            sortable(20).as_deref(),
            Some(1),
            None
        ),
        "bounds from the batch, NDV capped at the one row, no entry for a \
         column that wrote no NULL"
    );
    assert_eq!(
        stats
            .column_stats
            .get("note")
            .and_then(|column| column.null_count),
        Some(1)
    );
    assert_eq!(
        stats
            .column_stats
            .get("id")
            .and_then(|column| column.distinct_count),
        Some(1)
    );

    // A row-count-only delta (a DELETE) leaves the column statistics alone and
    // only refreshes the stamp.
    let before = stats.column_stats.clone();
    StatisticsDelta::rows(-1).apply_to(&mut stats, 9);
    assert_eq!(stats.row_count, 0, "a DELETE back to zero");
    assert_eq!(stats.last_analyzed_ms, Some(9));
    assert!(same_columns(&stats.column_stats, &before));

    // Saturates: never below zero, never past u64::MAX.
    StatisticsDelta::rows(-5).apply_to(&mut stats, 10);
    assert_eq!(
        stats.row_count, 0,
        "a DELETE of more rows than the table has"
    );
    stats.row_count = u64::MAX;
    StatisticsDelta::rows(1).apply_to(&mut stats, 11);
    assert_eq!(stats.row_count, u64::MAX, "the row count cannot overflow");

    // Min/max only widen.
    let mut stats = CatalogTableStatistics::default();
    stats.column_stats.insert(
        "name".to_string(),
        CatalogColumnStatistics {
            min_value: Some("alice".to_string()),
            max_value: Some("charlie".to_string()),
            ..Default::default()
        },
    );
    StatisticsDelta {
        column_minmax: HashMap::from([(
            "name".to_string(),
            ("bob".to_string(), "dave".to_string()),
        )]),
        ..Default::default()
    }
    .apply_to(&mut stats, 12);
    let name = stats.column_stats.get("name").expect("name has statistics");
    assert_eq!(
        (name.min_value.as_deref(), name.max_value.as_deref()),
        (Some("alice"), Some("dave")),
        "the smaller min stays, the larger max wins"
    );

    // NDV is additive, capped at the row count the same statement just wrote.
    let mut stats = CatalogTableStatistics {
        row_count: 2,
        column_stats: HashMap::from([(
            "c".to_string(),
            CatalogColumnStatistics {
                distinct_count: Some(2),
                ..Default::default()
            },
        )]),
        ..Default::default()
    };
    StatisticsDelta {
        row_delta: 3,
        column_ndv: HashMap::from([("c".to_string(), 5)]),
        ..Default::default()
    }
    .apply_to(&mut stats, 13);
    assert_eq!(
        stats
            .column_stats
            .get("c")
            .and_then(|column| column.distinct_count),
        Some(5),
        "2 + 5, capped at the 5 rows"
    );

    // Any statement sequence: the fold equals the four commits it replaced.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }
    }
    let mut folded = CatalogTableStatistics::default();
    let mut committed = CatalogTableStatistics::default();
    let mut rng = Lcg(0x5eed);
    for _ in 0..500 {
        let delta = StatisticsDelta {
            row_delta: (rng.next() % 7) as i64 - 2,
            null_counts: vec![
                ("note".to_string(), rng.next() % 3),
                ("n".to_string(), rng.next() % 2),
            ],
            column_minmax: HashMap::from([(
                "n".to_string(),
                (
                    format!("{:+020}", rng.next() % 100),
                    format!("{:+020}", rng.next() % 100),
                ),
            )]),
            column_ndv: HashMap::from([
                ("n".to_string(), rng.next() % 5),
                ("id".to_string(), rng.next() % 2),
            ]),
        };
        let now_ms = 1_700_000_000_000 + (rng.next() % 1_000) as i64;
        delta.apply_to(&mut folded, now_ms);
        legacy(&mut committed, &delta, now_ms);
        assert!(
            same_record(&folded, &committed),
            "the fold left a different record than four commits:\n{:?}\n{:?}",
            folded,
            committed
        );
    }
    assert!(folded.row_count > 0, "the sequence left rows behind");
}

/// Run `statements` as one atomic transaction (what a pgwire `COMMIT` runs).
async fn commit_atomically(dml: &Arc<DmlService>, statements: Vec<DmlStatement>) {
    let unit: Vec<_> = statements
        .into_iter()
        .map(|statement| {
            crate::services::atomic_txn::AtomicStatement::new(statement, None, "cost_tbl")
        })
        .collect();
    crate::services::atomic_txn::execute_atomically(dml, &unit)
        .await
        .expect("transaction commits");
}

/// `WRITES` fast-lane single-row writes (a REST/gRPC/Flight record batch each)
/// land at once on one table. A fast-lane write takes no table op-lock: its
/// `bump_row_count_stats` after the WAL append (`record_ops_service.rs`,
/// `bump_batch_row_count`) is a read-modify-write of the one statistics record
/// every other writer of the table is reading too.
///
/// The read gate makes the overlap certain instead of timing-dependent: each
/// statistics read waits until all `WRITES` are reading at once, so unlocked
/// readers all read the same base. Readers that a lock serialises never meet,
/// so each waits the gate's window instead and the test takes
/// `WRITES * window`.
#[tokio::test]
async fn concurrent_fast_lane_writes_are_all_counted() {
    const WRITES: u64 = 8;
    let fx = StatementCostFixture::new().await;
    let before = fx.statistics().await.row_count;
    fx.counter.set_read_gate(crate::testing::ReadGate {
        rendezvous: WRITES as usize,
        window: std::time::Duration::from_millis(120),
    });
    let mut writes = Vec::new();
    for _ in 0..WRITES {
        writes.push(tokio::spawn({
            let dml = fx.dml.clone();
            async move { dml.bump_row_count_stats("cost_tbl", None, 1).await }
        }));
    }
    for write in writes {
        write.await.expect("fast-lane statistics task");
    }
    fx.counter.clear_read_gate();
    let after = fx.statistics().await;
    assert_eq!(
        after.row_count,
        before + WRITES,
        "every concurrent fast-lane write is counted"
    );
}

/// SQL single-row INSERTs and fast-lane single-row writes land at once on one
/// table. An INSERT holds the table's op-lock, so INSERTs serialise among
/// themselves — but a fast-lane write takes no op-lock, and both write the
/// same row count, null counts, min/max and NDV record.
#[tokio::test]
async fn concurrent_sql_and_fast_lane_writes_are_all_counted() {
    const SQL_INSERTS: u64 = 6;
    const FAST_LANE_WRITES: u64 = 6;
    let fx = StatementCostFixture::new().await;
    let before = fx.statistics().await;
    fx.counter.set_read_gate(crate::testing::ReadGate {
        rendezvous: 2,
        window: std::time::Duration::from_millis(60),
    });
    let mut writes = Vec::new();
    for _ in 0..FAST_LANE_WRITES {
        writes.push(tokio::spawn({
            let dml = fx.dml.clone();
            async move { dml.bump_row_count_stats("cost_tbl", None, 1).await }
        }));
    }
    for i in 0..SQL_INSERTS {
        let dml = fx.dml.clone();
        let statement = fx.insert(&format!("c{i}"), None, i as i64);
        writes.push(tokio::spawn(async move {
            dml.execute(statement).await.expect("insert");
        }));
    }
    for write in writes {
        write.await.expect("statistics task");
    }
    fx.counter.clear_read_gate();
    let after = fx.statistics().await;
    assert_eq!(
        after.row_count,
        before.row_count + SQL_INSERTS + FAST_LANE_WRITES,
        "every concurrent SQL INSERT and fast-lane write is counted"
    );
    let nulls_before = before
        .column_stats
        .get("note")
        .and_then(|column| column.null_count)
        .unwrap_or(0);
    assert_eq!(
        after
            .column_stats
            .get("note")
            .and_then(|column| column.null_count),
        Some(nulls_before + SQL_INSERTS),
        "each concurrent INSERT's NULL is counted once"
    );
    let n = after.column_stats.get("n").expect("n has statistics");
    let sortable = |value: i64| DmlService::value_to_minmax_string(&ProximaValue::Int64(value));
    assert_eq!(
        (
            n.min_value.as_deref(),
            n.max_value.as_deref(),
            n.distinct_count
        ),
        (
            sortable(0).as_deref(),
            sortable(SQL_INSERTS as i64 - 1).as_deref(),
            Some(SQL_INSERTS)
        ),
        "min/max widened and NDV accumulated across the concurrent INSERTs"
    );
}

/// SQL single-row INSERTs alone, landing at once on one table: the positive
/// control for the two tests above. An INSERT holds the table's op-lock across
/// its statistics, so SQL writers were serialised among themselves before the
/// statistics lock existed; the loss those tests reproduce needs a writer that
/// holds no op-lock.
#[tokio::test]
async fn concurrent_sql_inserts_are_all_counted() {
    const SQL_INSERTS: u64 = 8;
    let fx = StatementCostFixture::new().await;
    let before = fx.statistics().await;
    fx.counter.set_read_gate(crate::testing::ReadGate {
        rendezvous: 2,
        window: std::time::Duration::from_millis(60),
    });
    let mut writes = Vec::new();
    for i in 0..SQL_INSERTS {
        let dml = fx.dml.clone();
        let statement = fx.insert(&format!("s{i}"), None, i as i64);
        writes.push(tokio::spawn(async move {
            dml.execute(statement).await.expect("insert");
        }));
    }
    for write in writes {
        write.await.expect("insert task");
    }
    fx.counter.clear_read_gate();
    let after = fx.statistics().await;
    assert_eq!(
        after.row_count,
        before.row_count + SQL_INSERTS,
        "every concurrent SQL INSERT is counted"
    );
    let nulls_before = before
        .column_stats
        .get("note")
        .and_then(|column| column.null_count)
        .unwrap_or(0);
    assert_eq!(
        after
            .column_stats
            .get("note")
            .and_then(|column| column.null_count),
        Some(nulls_before + SQL_INSERTS),
        "each concurrent INSERT's NULL is counted once"
    );
}

#[tokio::test]
async fn exact_table_vector_search_is_bounded_projection_aware_and_uses_full_primary_key() {
    use crate::services::record_store::DirectWalTableRecordStore;
    use crate::services::{FramedTableWalAppender, MemtableRecordStorage};

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (manager, _) = catalog_with_default_namespace(temp_dir.path()).await;

    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let ddl = parser
        .parse_ddl(
            "CREATE TABLE vector_rows (scope TEXT, id TEXT, payload JSONB, \
             embedding VECTOR(2), image_embedding VECTOR(3), PRIMARY KEY (scope, id));",
        )
        .expect("parse ddl")
        .expect("ddl");
    DdlService::new(manager.clone())
        .execute(ddl)
        .await
        .expect("create table");

    let wal_path = temp_dir.path().join("vector-search.wal");
    let dml = DmlService::with_record_store_and_table_write_executor(
        manager,
        Arc::new(DirectWalTableRecordStore::new(
            Arc::new(MemtableRecordStorage::new()),
            Arc::new(
                FramedTableWalAppender::open(&wal_path)
                    .await
                    .expect("open WAL"),
            ),
        )),
        Arc::new(PlannedOnlyTableWriteExecutor::new()),
    );
    for sql in [
        r#"INSERT INTO vector_rows (scope, id, payload, embedding, image_embedding) VALUES ('a', '1', '{"rank":1}'::jsonb, '[1,0]'::vector, '[0,0,1]'::vector)"#,
        r#"INSERT INTO vector_rows (scope, id, payload, embedding, image_embedding) VALUES ('a', '2', '{"rank":2}'::jsonb, '[0.9,0.1]'::vector, '[0,1,0]'::vector)"#,
        r#"INSERT INTO vector_rows (scope, id, payload, embedding, image_embedding) VALUES ('b', '1', '{"rank":3}'::jsonb, '[0,1]'::vector, '[1,0,0]'::vector)"#,
    ] {
        let statement = parser
            .parse_dml(sql)
            .expect("parse insert")
            .expect("insert");
        dml.execute(statement).await.expect("insert row");
    }

    let requested = vec!["payload".to_string()];
    let results = dml
        .search_table_vectors_exact(
            "vector_rows",
            "embedding",
            &[1.0, 0.0],
            2,
            None,
            proximadb_distance_types::DistanceMetric::L2,
            Some(&requested),
            None,
            proximadb_runtime::PortIdentity::default(),
            &ExecutionControls::default(),
        )
        .await
        .expect("search")
        .expect("catalog table");

    assert_eq!(results.len(), 2, "the exact route must retain only top_k");
    assert_eq!(results[0].id, "a\u{1f}1");
    assert_eq!(results[1].id, "a\u{1f}2");
    assert!(results.iter().all(|record| record.vector.is_none()));
    assert!(
        results
            .iter()
            .all(|record| record.metadata.keys().map(String::as_str).eq(["payload"])),
        "only requested metadata columns should be materialized"
    );

    let image_results = dml
        .search_table_vectors_exact(
            "vector_rows",
            "image_embedding",
            &[1.0, 0.0, 0.0],
            1,
            None,
            proximadb_distance_types::DistanceMetric::L2,
            Some(&requested),
            None,
            proximadb_runtime::PortIdentity::default(),
            &ExecutionControls::default(),
        )
        .await
        .expect("second vector-column search")
        .expect("catalog table");
    assert_eq!(
        image_results[0].id, "b\u{1f}1",
        "the named vector column, not the table's first vector, defines ordering"
    );

    let missing = vec!["does_not_exist".to_string()];
    let error = dml
        .search_table_vectors_exact(
            "vector_rows",
            "embedding",
            &[1.0, 0.0],
            1,
            None,
            proximadb_distance_types::DistanceMetric::L2,
            Some(&missing),
            None,
            proximadb_runtime::PortIdentity::default(),
            &ExecutionControls::default(),
        )
        .await
        .expect_err("unknown projection must fail instead of becoming NULL");
    assert!(error.to_string().contains("does not exist"), "{error}");

    let cancellation_flag = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let error = dml
        .search_table_vectors_exact(
            "vector_rows",
            "embedding",
            &[1.0, 0.0],
            1,
            None,
            proximadb_distance_types::DistanceMetric::L2,
            Some(&requested),
            None,
            proximadb_runtime::PortIdentity::default(),
            &ExecutionControls {
                cancellation_flag: Some(cancellation_flag),
                ..Default::default()
            },
        )
        .await
        .expect_err("cancelled scoring must stop cooperatively");
    assert!(error.to_string().contains("cancelled"), "{error}");
}

#[cfg(all(test, feature = "abac-policy"))]
mod abac_relational_enforcement_tests {
    //! FA-c Phase 2 e2e: the ABAC enforcement is wired into `DmlService`. Proves
    //! a real `DmlService` resolves a client subject's authorization via the
    //! injected `AbacEnforcer` — a permitted subject ⇒ `Restricted`; an unbound
    //! subject ⇒ `Denied` (fail-closed); an internal read (no subject) ⇒ no
    //! enforcement; a legacy table lacking stable ids ⇒ `Denied` (fail-closed,
    //! never unfiltered). The substrate test proves the compiled predicate then
    //! filters rows; this module proves the DmlService wiring resolves to the
    //! right `AbacScanResult`.
    use super::*;
    use crate::core::search::{ComparisonOperator, FilterExpression};
    use crate::security::rls::{AbacEnforcer, AbacScanResult};
    use proximadb_abac::{
        AttributeAuthority, AttributeBinding, InMemoryAttributeAuthority, InMemoryPolicyEpochs,
        InMemoryPredicateObjectStore,
    };
    use proximadb_catalog::fc_metamodel::{AttrValue, Effect, PolicyBinding, Scope};
    use serde_json::json;
    use std::sync::Arc;

    const TENANT: u64 = 7;
    const NS: u16 = 3;
    const TABLE: u32 = 200;

    /// alice (dept=eng) + a `dept == eng` predicate (obj 42) + a table-scoped
    /// Permit binding referencing it. Self-contained policy held by the enforcer.
    fn enforcer() -> AbacEnforcer {
        let mut authority = InMemoryAttributeAuthority::new();
        authority.upsert(
            AttributeBinding::new("alice", TENANT).with_attr("dept", AttrValue::Str("eng".into())),
        );
        let mut store = InMemoryPredicateObjectStore::new();
        store.register(
            42,
            FilterExpression::Comparison {
                field: "dept".to_string(),
                operator: ComparisonOperator::Equals,
                value: json!("eng"),
            },
        );
        let bindings = vec![PolicyBinding {
            object_id: 1,
            tenant_stable_id: TENANT,
            scope: Scope::Table(TABLE),
            effect: Effect::Permit,
            predicate_ref: Some(42),
            field_mask: None,
        }];
        AbacEnforcer::new(
            Arc::new(authority),
            Arc::new(store),
            Arc::new(InMemoryPolicyEpochs::new()),
        )
        .with_bindings(bindings)
    }

    fn schema_with_stable_ids() -> CatalogTableSchema {
        let mut s = update_test_schema();
        s.object_id = Some(TABLE as u64);
        s.stable_namespace_id = Some(NS);
        s
    }

    fn identity(
        subject: Option<&str>,
        stable_id: Option<u64>,
    ) -> proximadb_runtime::PortIdentity<'_> {
        proximadb_runtime::PortIdentity {
            tenant_id: Some("t7"),
            subject,
            tenant_stable_id: stable_id,
            auth_class: if subject.is_some() {
                proximadb_tenant::AuthClass::Authenticated
            } else {
                proximadb_tenant::AuthClass::Anonymous
            },
        }
    }

    /// TD-DML-3 round 3: `DO UPDATE` may only rewrite a conflicting row the
    /// caller can SEE — PostgreSQL's UPDATE `USING` check under RLS, 42501
    /// otherwise. An internal statement (no caller) is not restricted.
    #[test]
    fn on_conflict_update_requires_the_caller_to_see_the_row() {
        let dml = dml_with_enforcer();
        let schema = schema_with_stable_ids();
        let row = |dept: &str| {
            let mut record = ProximaRecord {
                oid: "r1".to_string(),
                ..ProximaRecord::default()
            };
            record.props.insert(
                "dept".to_string(),
                ProximaTreeNode::Value(ProximaValue::String(dept.to_string())),
            );
            ExistingRow::Envelope(Box::new(record))
        };
        let caller = |subject: &str| proximadb_runtime::OwnedPortIdentity {
            tenant_id: Some("t7".to_string()),
            subject: Some(subject.to_string()),
            tenant_stable_id: Some(TENANT),
            auth_class: proximadb_tenant::AuthClass::Authenticated,
        };

        dml.check_on_conflict_update_visible(Some(&caller("alice")), &schema, &row("eng"))
            .expect("a visible row may be updated");
        dml.check_on_conflict_update_visible(None, &schema, &row("ops"))
            .expect("an internal statement is not restricted");
        for (who, dept) in [("alice", "ops"), ("mallory", "eng")] {
            let err = dml
                .check_on_conflict_update_visible(Some(&caller(who)), &schema, &row(dept))
                .expect_err("an invisible conflicting row must not be updated");
            assert_eq!(dml3_sqlstate(&err), "42501", "{who}/{dept}: {err}");
        }
    }

    fn dml_with_enforcer() -> DmlService {
        DmlService::with_record_store_and_table_write_executor(
            Arc::new(CatalogManager::new()),
            Arc::new(ExplainOnlyRecordStore),
            Arc::new(PlannedOnlyTableWriteExecutor::new()),
        )
        .with_abac_enforcer(Arc::new(enforcer()))
    }

    /// The source of a copy is read past the caller's policy, so a governed
    /// caller is refused; an internal one, and any other write, is not.
    #[test]
    fn a_copy_is_refused_for_a_governed_caller() {
        let dml = dml_with_enforcer();
        let statement = |sql: &str| {
            crate::query::sql_frontend::SqlFrontendParser::new()
                .parse_dml(sql)
                .expect("parse")
                .expect("a DML statement")
        };
        let copy = statement("INSERT INTO b SELECT * FROM a");
        let error = dml
            .refuse_governed_copy(&copy, identity(Some("alice"), Some(TENANT)))
            .expect_err("a governed copy");
        assert_eq!(dml3_sqlstate(&error), "0A000", "{error}");
        dml.refuse_governed_copy(&copy, identity(None, Some(TENANT)))
            .expect("an internal copy");
        let insert = statement("INSERT INTO b (id) VALUES (1)");
        dml.refuse_governed_copy(&insert, identity(Some("alice"), Some(TENANT)))
            .expect("rows the caller wrote");
    }

    #[test]
    fn permitted_subject_resolves_restricted() {
        let dml = dml_with_enforcer();
        let res = dml.abac_row_filter(
            identity(Some("alice"), Some(TENANT)),
            &schema_with_stable_ids(),
        );
        assert!(
            matches!(res, Some(AbacScanResult::Restricted(_))),
            "alice (bound, permitted, dept=eng predicate) must resolve to Restricted"
        );
    }

    #[test]
    fn unbound_subject_is_denied_fail_closed() {
        let dml = dml_with_enforcer();
        let res = dml.abac_row_filter(
            identity(Some("mallory"), Some(TENANT)),
            &schema_with_stable_ids(),
        );
        assert!(
            matches!(res, Some(AbacScanResult::Denied(_))),
            "an unbound subject must be Denied (fail-closed), never Restricted"
        );
    }

    #[test]
    fn internal_read_has_no_enforcement() {
        let dml = dml_with_enforcer();
        // No subject ⇒ an internal/system read ⇒ no ABAC enforcement applies.
        let res = dml.abac_row_filter(identity(None, Some(TENANT)), &schema_with_stable_ids());
        assert!(
            res.is_none(),
            "an internal read (no subject) must not enforce"
        );
    }

    #[test]
    fn legacy_table_without_stable_ids_denies_fail_closed() {
        let dml = dml_with_enforcer();
        // `update_test_schema()` has no stable object/namespace ids ⇒ cannot build
        // a Target ⇒ fail-closed (Denied), never an unfiltered read.
        let res = dml.abac_row_filter(identity(Some("alice"), Some(TENANT)), &update_test_schema());
        assert!(
            matches!(res, Some(AbacScanResult::Denied(_))),
            "a legacy table lacking stable ids must deny (fail-closed), not leak"
        );
    }

    #[test]
    fn subject_without_stable_tenant_id_denies_fail_closed() {
        let dml = dml_with_enforcer();
        let res = dml.abac_row_filter(identity(Some("alice"), None), &schema_with_stable_ids());
        assert!(
            matches!(res, Some(AbacScanResult::Denied(_))),
            "a subject without the policy key must be denied"
        );
    }

    #[test]
    fn governed_identity_is_ineligible_for_subject_agnostic_fast_paths() {
        let dml = dml_with_enforcer();
        assert!(dml.relational_abac_required(identity(Some("alice"), Some(TENANT))));
        assert!(dml.relational_abac_required(identity(Some("alice"), None)));
        assert!(!dml.relational_abac_required(identity(None, Some(TENANT))));
    }

    #[tokio::test]
    async fn governed_identity_cannot_scan_a_different_tenant_partition() {
        let dml = dml_with_enforcer();
        let mut other = crate::storage::tenant::context::TenantContext::for_tenant_id("other");
        other.tenant_stable_id = Some(TENANT + 1);
        let error = dml
            .scan_table_relational(
                "any-table",
                None,
                None,
                None,
                Some(&other),
                identity(Some("alice"), Some(TENANT)),
            )
            .await
            .expect_err("identity/partition mismatch must fail before catalog or storage access");
        assert!(
            error
                .to_string()
                .contains("identity/storage tenant mismatch")
        );
    }
}

/// TD-USUB-4: publication must be **additive**. `MATERIALIZE` previously wrote
/// `set_storage_layouts(&id, vec![layout])`, discarding every other representation a
/// table had — which is what made cost-based routing across representations
/// inexpressible, since the catalog had no way to record an alternative.
#[test]
fn upsert_storage_layout_is_additive_and_idempotent() {
    fn layout(
        name: &str,
        format: proximadb_catalog::CatalogPhysicalFormat,
    ) -> CatalogStorageLayout {
        CatalogStorageLayout {
            name: name.to_string(),
            physical_format: format,
            location: Some(format!("file:///{name}")),
            ..Default::default()
        }
    }

    // A genuinely new layout is APPENDED, not substituted for what is there. This is
    // the whole point: a table can now hold a native landing layout AND a published
    // Parquet projection at the same time.
    let native = layout(
        "proxima-native",
        proximadb_catalog::CatalogPhysicalFormat::ProximaBlock,
    );
    let parquet = layout(
        "parquet-snapshot",
        proximadb_catalog::CatalogPhysicalFormat::Parquet,
    );
    let merged = upsert_storage_layout(vec![native.clone()], parquet.clone());
    assert_eq!(merged.len(), 2, "a new layout must be added, not replace");
    assert_eq!(merged[0].name, "proxima-native", "existing layout survives");
    assert_eq!(merged[1].name, "parquet-snapshot");

    // Re-publishing the SAME layout name replaces in place — no duplicate rows from a
    // repeated MATERIALIZE, and the updated location/properties win.
    let mut republished = parquet.clone();
    republished.location = Some("file:///new-location".to_string());
    republished
        .properties
        .insert("snapshot_lsn".to_string(), "42".to_string());
    let merged = upsert_storage_layout(merged, republished);
    assert_eq!(merged.len(), 2, "re-publishing must not duplicate");
    assert_eq!(
        merged[1].location.as_deref(),
        Some("file:///new-location"),
        "the re-published layout's fields must win"
    );
    assert_eq!(
        merged[1].properties.get("snapshot_lsn").map(String::as_str),
        Some("42"),
        "per-layout freshness must be carried by the upsert"
    );

    // Order is stable across republication: the replaced layout keeps its position, so
    // a reader treating the first match as the default sees no churn.
    assert_eq!(merged[0].name, "proxima-native");

    // Degenerate case: an empty starting list behaves like a plain insert (the
    // pre-TD-USUB-4 shape, so a first publication is unchanged).
    let fresh = upsert_storage_layout(Vec::new(), parquet.clone());
    assert_eq!(fresh.len(), 1);
    assert_eq!(fresh[0].name, "parquet-snapshot");
}

/// TD-DML-1: build a members table (`id` PK, `email` UNIQUE) on a
/// DirectWal record store, optionally with a fenced ConditionalKeyStore.
#[cfg(test)]
async fn dml1_members_fixture(
    temp_dir: &tempfile::TempDir,
    with_cks: bool,
) -> (DmlService, crate::query::sql_frontend::SqlFrontendParser) {
    use crate::services::record_store::DirectWalTableRecordStore;
    use crate::services::{FramedTableWalAppender, MemtableRecordStorage};

    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let ddl_stmt = parser
        .parse_ddl(
            "CREATE TABLE members (id TEXT NOT NULL, email TEXT, PRIMARY KEY (id), UNIQUE (email));",
        )
        .expect("parse create")
        .expect("ddl");
    ddl.execute(ddl_stmt).await.expect("create table");
    let wal_appender = Arc::new(
        FramedTableWalAppender::open(temp_dir.path().join("dml1.wal"))
            .await
            .expect("open WAL"),
    );
    let record_store = Arc::new(DirectWalTableRecordStore::new(
        Arc::new(MemtableRecordStorage::new()),
        wal_appender,
    ));
    let dml = DmlService::with_record_store_and_table_write_executor(
        manager,
        record_store,
        Arc::new(PlannedOnlyTableWriteExecutor::new()),
    );
    #[cfg(feature = "oltp-integrity")]
    let dml = if with_cks {
        use proximadb_cks_local::{LocalWalKeyStore, SyncPolicy};
        let cks = Arc::new(
            LocalWalKeyStore::open(temp_dir.path().join("dml1-cks.wal"), SyncPolicy::PerOp)
                .expect("open cks"),
        );
        dml.with_conditional_key_store(cks)
    } else {
        dml
    };
    #[cfg(not(feature = "oltp-integrity"))]
    let _ = with_cks;
    (dml, parser)
}

/// TD-DML-1: UPSERT runs the shared INSERT enforcement — a secondary-UNIQUE
/// collision is a typed 23505, a repeated conflict key in one statement is a
/// typed 21000, and a self-replacing UPSERT is not a conflict.
#[tokio::test]
async fn upsert_enforces_unique_with_typed_sqlstates() {
    use proximadb_catalog::relational::find_relational_constraint_violation;

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (dml, parser) = dml1_members_fixture(&temp_dir, false).await;
    let stmt = |sql: &str| parser.parse_dml(sql).expect("parse dml").expect("dml");

    dml.execute(stmt(
        "INSERT INTO members (id, email) VALUES ('m1', 'a@x.com');",
    ))
    .await
    .expect("seed");

    let err = dml
        .execute(stmt(
            "INSERT INTO members (id, email) VALUES ('m2', 'a@x.com') \
             ON CONFLICT (id) DO UPDATE SET email = excluded.email;",
        ))
        .await
        .expect_err("UPSERT colliding on a secondary UNIQUE must be rejected");
    let violation = find_relational_constraint_violation(&err).expect("typed violation");
    assert_eq!(violation.sqlstate(), "23505", "{err}");

    let err = dml
        .execute(stmt(
            "INSERT INTO members (id, email) VALUES ('m3', 'b@x.com'), ('m3', 'c@x.com') \
             ON CONFLICT (id) DO UPDATE SET email = excluded.email;",
        ))
        .await
        .expect_err("one UPSERT may not affect the same row twice");
    let violation = find_relational_constraint_violation(&err).expect("typed violation");
    assert_eq!(violation.sqlstate(), "21000", "{err}");

    // Replacing m1 with its own unique value is not a self-conflict.
    let result = dml
        .execute(stmt(
            "INSERT INTO members (id, email) VALUES ('m1', 'a@x.com') \
             ON CONFLICT (id) DO UPDATE SET email = excluded.email;",
        ))
        .await
        .expect("self-replacing UPSERT");
    assert_eq!(result.rows_affected, 1);

    // INSERT keeps its own 23505 for a PK duplicate (shared sequence, Insert mode).
    let err = dml
        .execute(stmt(
            "INSERT INTO members (id, email) VALUES ('m1', 'z@x.com');",
        ))
        .await
        .expect_err("duplicate PK INSERT");
    assert!(
        err.to_string()
            .contains("duplicate key value violates primary key"),
        "{err}"
    );
    let violation = find_relational_constraint_violation(&err).expect("typed violation");
    assert_eq!(violation.sqlstate(), "23505");
}

/// TD-DML-1 CKS divergence: with the fenced ConditionalKeyStore wired, an
/// UPSERT claims its new PK (so a later INSERT of that key is rejected by the
/// fenced store, not only by the oid backstop), re-UPSERTing a live key is a
/// replace, and a REJECTED UPSERT releases the claim it made.
#[cfg(feature = "oltp-integrity")]
#[tokio::test]
async fn upsert_claims_and_releases_pk_in_fenced_store() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (dml, parser) = dml1_members_fixture(&temp_dir, true).await;
    let stmt = |sql: &str| parser.parse_dml(sql).expect("parse dml").expect("dml");

    dml.execute(stmt(
        "INSERT INTO members (id, email) VALUES ('u1', 'a@x.com') \
         ON CONFLICT (id) DO UPDATE SET email = excluded.email;",
    ))
    .await
    .expect("UPSERT of a new key");
    let err = dml
        .execute(stmt(
            "INSERT INTO members (id, email) VALUES ('u1', 'b@x.com');",
        ))
        .await
        .expect_err("INSERT of an UPSERTed key must conflict");
    assert!(
        err.to_string()
            .contains("duplicate key value violates primary key"),
        "{err}"
    );
    dml.execute(stmt(
        "INSERT INTO members (id, email) VALUES ('u1', 'c@x.com') \
         ON CONFLICT (id) DO UPDATE SET email = excluded.email;",
    ))
    .await
    .expect("re-UPSERT of a live key replaces it");

    // u9 collides on UNIQUE email → rejected; its fresh PK claim is released.
    dml.execute(stmt(
        "INSERT INTO members (id, email) VALUES ('u9', 'c@x.com') \
         ON CONFLICT (id) DO UPDATE SET email = excluded.email;",
    ))
    .await
    .expect_err("UNIQUE collision");
    dml.execute(stmt(
        "INSERT INTO members (id, email) VALUES ('u9', 'd@x.com');",
    ))
    .await
    .expect("a rejected UPSERT must not leave a claimed-but-rowless PK");
}

/// TD-DML-2: with the fenced ConditionalKeyStore wired, a composite PK is
/// claimed on its FULL tuple — rows sharing the first PK column no longer
/// collide; a true duplicate is still rejected; a DELETE releases the
/// full-tuple claim (re-insert works); an UPSERTed composite key is claimed.
#[cfg(feature = "oltp-integrity")]
#[tokio::test]
async fn composite_pk_is_fenced_on_full_tuple() {
    use crate::services::record_store::DirectWalTableRecordStore;
    use crate::services::{FramedTableWalAppender, MemtableRecordStorage};
    use proximadb_cks_local::{LocalWalKeyStore, SyncPolicy};

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let ddl_stmt = parser
        .parse_ddl(
            "CREATE TABLE accts (org TEXT NOT NULL, id BIGINT NOT NULL, note TEXT, PRIMARY KEY (org, id));",
        )
        .expect("parse create")
        .expect("ddl");
    ddl.execute(ddl_stmt).await.expect("create table");
    let wal_appender = Arc::new(
        FramedTableWalAppender::open(temp_dir.path().join("dml2.wal"))
            .await
            .expect("open WAL"),
    );
    let record_store = Arc::new(DirectWalTableRecordStore::new(
        Arc::new(MemtableRecordStorage::new()),
        wal_appender,
    ));
    let cks = Arc::new(
        LocalWalKeyStore::open(temp_dir.path().join("dml2-cks.wal"), SyncPolicy::PerOp)
            .expect("open cks"),
    );
    let dml = DmlService::with_record_store_and_table_write_executor(
        manager,
        record_store,
        Arc::new(PlannedOnlyTableWriteExecutor::new()),
    )
    .with_conditional_key_store(cks);
    let stmt = |sql: &str| parser.parse_dml(sql).expect("parse dml").expect("dml");

    dml.execute(stmt("INSERT INTO accts (org, id) VALUES ('acme', 1);"))
        .await
        .expect("first row");
    dml.execute(stmt("INSERT INTO accts (org, id) VALUES ('acme', 2);"))
        .await
        .expect("same first PK column, distinct tuple — must NOT collide (TD-DML-2)");
    let err = dml
        .execute(stmt("INSERT INTO accts (org, id) VALUES ('acme', 1);"))
        .await
        .expect_err("a true composite duplicate is rejected");
    assert!(
        err.to_string()
            .contains("duplicate key value violates primary key"),
        "{err}"
    );

    dml.execute(stmt("DELETE FROM accts WHERE org = 'acme' AND id = 1;"))
        .await
        .expect("delete composite row");
    dml.execute(stmt("INSERT INTO accts (org, id) VALUES ('acme', 1);"))
        .await
        .expect("re-insert after DELETE: the full-tuple claim was released");

    dml.execute(stmt(
        "INSERT INTO accts (org, id, note) VALUES ('acme', 3, 'n') \
         ON CONFLICT (org, id) DO UPDATE SET note = excluded.note;",
    ))
    .await
    .expect("UPSERT of a new composite key");
    dml.execute(stmt("INSERT INTO accts (org, id) VALUES ('acme', 3);"))
        .await
        .expect_err("the UPSERTed composite key is claimed");
}

/// ADR-095 review F8: statistics bumped while a transaction is STAGED must not
/// land in the catalog unless the transaction commits. The fork queues them;
/// the COMMIT routine applies them after `commit_atomic` succeeds and drops
/// them on failure.
#[tokio::test]
async fn transaction_fork_defers_statistics_until_commit() {
    use crate::services::record_store::DirectWalTableRecordStore;
    use crate::services::txn_staging::StagingTableRecordStore;
    use crate::services::{FramedTableWalAppender, MemtableRecordStorage};

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let manager = native_catalog_with_table(
        temp_dir.path(),
        &parser,
        "CREATE TABLE txn_stats (id TEXT NOT NULL, val TEXT, PRIMARY KEY (id));",
    )
    .await;

    let wal = Arc::new(
        FramedTableWalAppender::open(temp_dir.path().join("txn-stats.wal"))
            .await
            .expect("open WAL"),
    );
    let base: Arc<dyn TableRecordStore> = Arc::new(DirectWalTableRecordStore::new(
        Arc::new(MemtableRecordStorage::new()),
        wal,
    ));
    let dml = DmlService::with_record_store_and_table_write_executor(
        manager.clone(),
        base.clone(),
        Arc::new(PlannedOnlyTableWriteExecutor::new()),
    );
    let row_count = || async {
        let (catalog, table_id) = manager.resolve_table("txn_stats").await.expect("resolve");
        catalog
            .get_statistics(&table_id)
            .await
            .unwrap_or_default()
            .row_count
    };
    let insert = |id: &str| {
        parser
            .parse_dml(&format!(
                "INSERT INTO txn_stats (id, val) VALUES ('{id}', 'v');"
            ))
            .expect("parse insert")
            .expect("dml stmt")
    };

    // A transaction that never commits: its staged inserts move no stats.
    {
        let locks = dml
            .transaction_op_lock_set(&[("txn_stats".to_string(), None, TxnLockScope::Target)])
            .await
            .expect("lock set");
        let fork =
            dml.fork_for_transaction(Arc::new(StagingTableRecordStore::new(base.clone())), locks);
        fork.execute(insert("a")).await.expect("staged insert a");
        fork.execute(insert("b")).await.expect("staged insert b");
        assert_eq!(row_count().await, 0, "staged writes must not bump stats");
        drop(fork); // failed / rolled back: the queue is discarded
    }
    assert_eq!(
        row_count().await,
        0,
        "an uncommitted transaction leaves stats untouched"
    );

    // A transaction that commits: the queued bumps land exactly once.
    let locks = dml
        .transaction_op_lock_set(&[("txn_stats".to_string(), None, TxnLockScope::Target)])
        .await
        .expect("lock set");
    let staging = Arc::new(StagingTableRecordStore::new(base.clone()));
    let fork = dml.fork_for_transaction(staging.clone(), locks);
    fork.execute(insert("c")).await.expect("staged insert c");
    fork.execute(insert("d")).await.expect("staged insert d");
    let deferred = fork.take_deferred_stats();
    drop(fork);
    assert_eq!(row_count().await, 0);
    let batches = Arc::try_unwrap(staging)
        .map_err(|_| ())
        .expect("staging unshared")
        .into_batches();
    base.commit_atomic(batches).await.expect("commit");
    dml.apply_deferred_stats(deferred).await;
    assert_eq!(row_count().await, 2, "committed rows are counted once");
}

/// A DELETE and a TRUNCATE that wait for a table's op-lock read their rows after
/// the wait, on the shared service every surface calls (REST and gRPC wait here;
/// pgwire takes the lock before it calls).
#[tokio::test]
async fn a_delete_that_waited_for_the_table_lock_reads_its_rows_after_it() -> Result<()> {
    let temp_dir = tempfile::tempdir()?;
    let (dml, parser) = native_table_fixture(
        &temp_dir,
        "CREATE TABLE waited (id TEXT NOT NULL, val TEXT, PRIMARY KEY (id));",
    )
    .await;
    let run = |sql: &str| {
        parser
            .parse_dml(sql)
            .map(|statement| statement.expect("DML"))
    };
    dml.execute(run(
        "INSERT INTO waited (id, val) VALUES ('a', 'x'), ('b', 'x');",
    )?)
    .await?;

    for (while_locked, truncate, deleted) in [
        ("UPDATE waited SET val = 'kept' WHERE id = 'b';", false, 1),
        ("INSERT INTO waited (id, val) VALUES ('c', 'x');", true, 2),
    ] {
        let table = [("waited".to_string(), None, TxnLockScope::Target)];
        let tables = dml.transaction_op_lock_set(&table).await?;
        let permits = dml.acquire_transaction_op_locks(&tables).await?;
        let waiting = async {
            if truncate {
                dml.truncate_table("waited", None).await
            } else {
                dml.execute(run("DELETE FROM waited WHERE val = 'x';")?)
                    .await
            }
        };
        let holder = async {
            // The DELETE has run up to the lock when this future is polled.
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            let result = dml
                .holding_op_locks(tables)
                .execute(run(while_locked)?)
                .await;
            drop(permits);
            result
        };
        let (waited, held) = tokio::join!(waiting, holder);
        held?;
        assert_eq!(waited?.rows_affected, deleted, "after `{while_locked}`");
    }
    Ok(())
}

/// Review S4a F5: a transaction fork must RETAIN the cross-pod DML lease a
/// statement took, not release it when the statement finishes staging — the
/// commit task releases it only after the durable write. Without this, another
/// pod could write between staging and commit (TD-110 S1 guarantee).
#[tokio::test]
async fn transaction_fork_retains_dml_leases_until_released() -> Result<()> {
    use crate::services::atomic_txn::{
        AtomicStatement, LockWait, StagedDmlTransaction, execute_atomically,
    };
    use crate::services::record_store::{
        CatalogRoutingTableRecordStore, DirectWalTableRecordStore,
    };
    use crate::services::txn_staging::StagingTableRecordStore;
    use crate::services::{FramedTableWalAppender, MemoryTableWalAppender, MemtableRecordStorage};

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let manager = native_catalog_with_table(
        temp_dir.path(),
        &parser,
        "CREATE TABLE leased (id TEXT NOT NULL, val TEXT, PRIMARY KEY (id));",
    )
    .await;

    let lease_url = format!("file://{}", temp_dir.path().join("leases").display());
    let lease_manager = Arc::new(PartitionLeaseManager::new(
        Arc::new(PartitionLeaseStore::from_url(
            &lease_url,
            "_operator/leases",
        )?),
        Arc::new(PrimaryPodRegistry::new()),
        "pod-1",
        10_000,
    ));
    let lock_service = Arc::new(DmlLockService::new(lease_manager, "pod-1"));
    let wal = Arc::new(
        FramedTableWalAppender::open(temp_dir.path().join("leased.wal"))
            .await
            .expect("open WAL"),
    );
    let base: Arc<dyn TableRecordStore> = Arc::new(DirectWalTableRecordStore::new(
        Arc::new(MemtableRecordStorage::new()),
        wal,
    ));
    let dml = DmlService::with_record_store_and_table_write_executor(
        manager.clone(),
        base.clone(),
        Arc::new(PlannedOnlyTableWriteExecutor::new()),
    )
    .with_dml_lock_service(lock_service.clone());
    let (_, table_id) = manager.resolve_table("leased").await.expect("resolve");

    let locks = dml
        .transaction_op_lock_set(&[("leased".to_string(), None, TxnLockScope::Target)])
        .await
        .expect("lock set");
    let fork = dml.fork_for_transaction(Arc::new(StagingTableRecordStore::new(base)), locks);
    let insert = parser
        .parse_dml("INSERT INTO leased (id, val) VALUES ('a', 'v');")
        .expect("parse insert")
        .expect("dml stmt");
    fork.execute(insert.clone()).await.expect("staged insert");

    let retained = fork.take_retained_dml_guards();
    assert!(
        !retained.is_empty(),
        "the fork must retain the statement's DML lease"
    );
    // While retained, the table's write lease is still held: a writer on
    // ANOTHER pod sharing the lease store cannot take it. (The same pod would
    // just renew its own lease, so the competitor must be a second pod.)
    let other_pod = DmlService::with_record_store_and_table_write_executor(
        manager.clone(),
        Arc::new(ExplainOnlyRecordStore),
        Arc::new(PlannedOnlyTableWriteExecutor::new()),
    )
    .with_dml_lock_service(Arc::new(DmlLockService::new(
        Arc::new(PartitionLeaseManager::new(
            Arc::new(PartitionLeaseStore::from_url(
                &lease_url,
                "_operator/leases",
            )?),
            Arc::new(PrimaryPodRegistry::new()),
            "pod-2",
            10_000,
        )),
        "pod-2",
    )));
    let competing = other_pod
        .acquire_table_dml_lock(&table_id, None, LockIntent::Write)
        .await;
    let conflict = competing
        .err()
        .expect("the retained lease must still block another pod");
    assert!(
        crate::errors::extract_dml_lock_conflict(&conflict).is_some(),
        "expected a typed DML lock conflict, got: {conflict:#}"
    );

    for guard in retained {
        guard.release().await;
    }
    let after = other_pod
        .acquire_table_dml_lock(&table_id, None, LockIntent::Write)
        .await?
        .expect("the other pod gets the lease once it is released");
    after.release().await;

    // A statement that matches no row keeps its lease until its unit ends too.
    let dml = Arc::new(dml);
    for sql in [
        "UPDATE leased SET val = 'w' WHERE id = 'nobody';",
        "DELETE FROM leased WHERE id = 'nobody';",
    ] {
        let zero_rows = AtomicStatement::new(
            parser.parse_dml(sql)?.expect("a DML statement"),
            None,
            "leased",
        );
        let unit = StagedDmlTransaction::begin_lazy(&dml)
            .map_err(|error| anyhow::anyhow!(error.message()))?;
        let (unit, result) = unit
            .execute(&zero_rows, LockWait::default())
            .await
            .map_err(|error| anyhow::anyhow!(error.message()))?;
        assert_eq!(result.rows_affected, 0, "{sql}");
        // Asked of the unit, not of the other pod: a dropped guard is released
        // in the background, so the pod could still be refused for a moment.
        let retained = unit.read_service().retained_dml_guards.clone();
        assert_eq!(
            retained.map(|guards| guards.lock().len()),
            Some(1),
            "the lease of `{sql}` must outlive the statement"
        );
        unit.commit()
            .await
            .map_err(|error| anyhow::anyhow!(error.message()))?;
        let after = other_pod
            .acquire_table_dml_lock(&table_id, None, LockIntent::Write)
            .await?
            .expect("the other pod gets the lease once the unit has ended");
        after.release().await;
    }

    // Volatile WAL accepts ordinary atomic units, but cannot check retained
    // generations. A lease-enabled commit must keep its guards through both
    // the coordinator and catalog router, and refuse before append here.
    let volatile_wal = Arc::new(MemoryTableWalAppender::new());
    let direct: Arc<dyn TableRecordStore> = Arc::new(DirectWalTableRecordStore::new(
        Arc::new(MemtableRecordStorage::new()),
        volatile_wal.clone(),
    ));
    let router = Arc::new(CatalogRoutingTableRecordStore::new(
        direct.clone(),
        direct.clone(),
        direct,
    ));
    let statement = [AtomicStatement::new(insert, None, "leased")];
    let guarded = Arc::new(
        DmlService::with_record_store(manager.clone(), router.clone())
            .with_dml_lock_service(lock_service),
    );
    let error = execute_atomically(&guarded, &statement)
        .await
        .err()
        .expect("the guarded commit must refuse the volatile WAL");
    assert_eq!(error.sqlstate("XX000"), "0A000");
    let message = error.message();
    assert!(
        message.contains("WAL appender cannot validate retained DML leases"),
        "the WAL boundary must see the retained guard, got {message}"
    );
    assert!(volatile_wal.entries().await.is_empty());

    let unguarded = Arc::new(DmlService::with_record_store(manager, router));
    execute_atomically(&unguarded, &statement)
        .await
        .expect("the same router and WAL accept a transaction without leases");
    assert_eq!(volatile_wal.entries().await.len(), 1);
    Ok(())
}

/// Not every writer of the catalog takes a table's op-lock. COMMIT compares the
/// definition it locked with the one that is there: a table that was dropped,
/// or dropped and created again, gets none of the transaction's rows (40001).
#[tokio::test]
async fn commit_refuses_a_table_that_was_replaced_without_its_lock() -> Result<()> {
    use crate::services::atomic_txn::{AtomicStatement, LockWait, StagedDmlTransaction};
    use crate::services::record_store::DirectWalTableRecordStore;
    use crate::services::{MemoryTableWalAppender, MemtableRecordStorage};

    #[derive(Debug, PartialEq)]
    enum Meanwhile {
        Nothing,
        Dropped,
        Replaced,
    }
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let insert = parser
        .parse_dml("INSERT INTO swapped (id, val) VALUES ('a', 'v');")?
        .expect("a DML statement");
    for meanwhile in [Meanwhile::Nothing, Meanwhile::Dropped, Meanwhile::Replaced] {
        let temp_dir = tempfile::tempdir()?;
        let manager = native_catalog_with_table(
            temp_dir.path(),
            &parser,
            "CREATE TABLE swapped (id TEXT NOT NULL, val TEXT, PRIMARY KEY (id));",
        )
        .await;
        let wal = Arc::new(MemoryTableWalAppender::new());
        let rows = Arc::new(MemtableRecordStorage::new());
        let store = DirectWalTableRecordStore::new(rows, wal.clone());
        let dml = Arc::new(dml_over(&manager, Arc::new(store)));
        let begin = StagedDmlTransaction::begin_lazy(&dml);
        let unit = begin.map_err(|error| anyhow::anyhow!(error.message()))?;
        let statement = AtomicStatement::new(insert.clone(), None, "swapped");
        let (unit, _) = unit
            .execute(&statement, LockWait::default())
            .await
            .map_err(|error| anyhow::anyhow!(error.message()))?;

        let (catalog, table_id) = manager.resolve_table("swapped").await?;
        let mut schema = catalog.get_table(&table_id).await?;
        if meanwhile != Meanwhile::Nothing {
            assert!(catalog.drop_table(&table_id, true).await?);
        }
        if meanwhile == Meanwhile::Replaced {
            schema.object_id = None;
            catalog.create_table(&table_id, schema).await?;
        }
        let outcome = unit.commit().await.map_err(|error| error.sqlstate("XX000"));
        let written = wal.entries().await.len();
        if meanwhile == Meanwhile::Nothing {
            assert!(outcome.is_ok(), "{outcome:?}");
            assert_eq!(written, 1);
        } else {
            assert_eq!(outcome.err(), Some("40001"), "{meanwhile:?}");
            assert_eq!(written, 0, "{meanwhile:?}");
        }
    }
    Ok(())
}

/// TD-DML-3 fixture: `ctr (id BIGINT PK, email UNIQUE, counter CHECK (>= 0),
/// note)` seeded with (1,'a',10,'n1') and (2,'b',20,'n2').
#[cfg(test)]
async fn dml3_counter_fixture(
    temp_dir: &tempfile::TempDir,
) -> (DmlService, crate::query::sql_frontend::SqlFrontendParser) {
    let (dml, parser) = native_table_fixture(
        temp_dir,
        "CREATE TABLE ctr (id BIGINT NOT NULL, email TEXT, counter BIGINT, note TEXT, \
         PRIMARY KEY (id), UNIQUE (email), CHECK (counter >= 0));",
    )
    .await;
    let seed = parser
        .parse_dml(
            "INSERT INTO ctr (id, email, counter, note) VALUES (1, 'a', 10, 'n1'), (2, 'b', 20, 'n2');",
        )
        .expect("parse seed")
        .expect("dml");
    dml.execute(seed).await.expect("seed");
    (dml, parser)
}

/// A DML service over a native catalog in `temp_dir`, a WAL-backed record
/// store, and the one table `create_table` declares.
#[cfg(test)]
async fn native_table_fixture(
    temp_dir: &tempfile::TempDir,
    create_table: &str,
) -> (DmlService, crate::query::sql_frontend::SqlFrontendParser) {
    use crate::services::record_store::DirectWalTableRecordStore;
    use crate::services::{FramedTableWalAppender, MemtableRecordStorage};

    let manager = Arc::new(CatalogManager::new());
    manager
        .create_native_catalog("native", temp_dir.path().to_string_lossy().as_ref())
        .await
        .expect("native catalog");
    let ddl = DdlService::new(manager.clone());
    ddl.execute(DdlStatement::CreateNamespace {
        namespace: vec!["default".into()],
        if_not_exists: true,
        properties: HashMap::new(),
    })
    .await
    .expect("create namespace");
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let ddl_stmt = parser
        .parse_ddl(create_table)
        .expect("parse create")
        .expect("ddl");
    ddl.execute(ddl_stmt).await.expect("create table");
    let wal_appender = Arc::new(
        FramedTableWalAppender::open(temp_dir.path().join("dml3.wal"))
            .await
            .expect("open WAL"),
    );
    let record_store = Arc::new(DirectWalTableRecordStore::new(
        Arc::new(MemtableRecordStorage::new()),
        wal_appender,
    ));
    let dml = DmlService::with_record_store_and_table_write_executor(
        manager,
        record_store,
        Arc::new(PlannedOnlyTableWriteExecutor::new()),
    );
    (dml, parser)
}

/// Every live `ctr` row as `id|email|counter|note` (NULL as `∅`), id-ordered.
#[cfg(test)]
async fn dml3_rows(dml: &DmlService) -> Vec<String> {
    let (_, records) = dml.scan_table_records("ctr", None).await.expect("scan ctr");
    let render = |record: &ProximaRecord, column: &str| match record.props.get(column) {
        Some(ProximaTreeNode::Value(ProximaValue::Int64(v))) => v.to_string(),
        Some(ProximaTreeNode::Value(ProximaValue::String(v))) => v.clone(),
        Some(ProximaTreeNode::Value(ProximaValue::Null)) | None => "∅".to_string(),
        Some(other) => format!("{other:?}"),
    };
    let mut rows: Vec<(i64, String)> = records
        .iter()
        .map(|record| {
            let id = match record.props.get("id") {
                Some(ProximaTreeNode::Value(ProximaValue::Int64(v))) => *v,
                _ => i64::MIN,
            };
            let row = ["id", "email", "counter", "note"]
                .iter()
                .map(|column| render(record, column))
                .collect::<Vec<_>>()
                .join("|");
            (id, row)
        })
        .collect();
    rows.sort();
    rows.into_iter().map(|(_, row)| row).collect()
}

#[cfg(test)]
fn dml3_sqlstate(err: &anyhow::Error) -> String {
    proximadb_catalog::relational::find_relational_constraint_violation(err)
        .map(|violation| violation.sqlstate().to_string())
        .unwrap_or_else(|| format!("untyped: {err}"))
}

/// TD-DML-3: DO NOTHING skips a conflicting row (on the PK, on a UNIQUE
/// column, with no target, and on a key repeated within the statement) while
/// inserting the rest, and counts only inserted rows.
#[tokio::test]
async fn on_conflict_do_nothing_skips_and_counts_only_inserted_rows() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (dml, parser) = dml3_counter_fixture(&temp_dir).await;
    let stmt = |sql: &str| parser.parse_dml(sql).expect("parse dml").expect("dml");

    let result = dml
        .execute(stmt(
            "INSERT INTO ctr (id, email, counter, note) VALUES (1, 'z', 99, 'clobber'), (3, 'c', 30, 'n3') \
             ON CONFLICT (id) DO NOTHING;",
        ))
        .await
        .expect("DO NOTHING on PK");
    assert_eq!(result.rows_affected, 1);
    assert_eq!(
        dml3_rows(&dml).await,
        vec!["1|a|10|n1", "2|b|20|n2", "3|c|30|n3"]
    );

    let result = dml
        .execute(stmt(
            "INSERT INTO ctr (id, email, counter, note) VALUES (4, 'a', 40, 'dup'), (5, 'e', 50, 'n5') \
             ON CONFLICT (email) DO NOTHING;",
        ))
        .await
        .expect("DO NOTHING on a UNIQUE column is a skip, not a 23505");
    assert_eq!(result.rows_affected, 1);

    let result = dml
        .execute(stmt(
            "INSERT INTO ctr (id, email, counter, note) VALUES (2, 'q', 0, 'pk'), (6, 'b', 0, 'uq'), \
             (7, 'g', 70, 'n7'), (7, 'h', 71, 'again') ON CONFLICT DO NOTHING;",
        ))
        .await
        .expect("DO NOTHING with no target");
    assert_eq!(result.rows_affected, 1);
    assert_eq!(
        dml3_rows(&dml).await,
        vec![
            "1|a|10|n1",
            "2|b|20|n2",
            "3|c|30|n3",
            "5|e|50|n5",
            "7|g|70|n7"
        ]
    );

    // Mandate #16a: a deleted (tombstoned) row is dead and never arbitrates —
    // neither on the PK nor on the UNIQUE value it used to hold.
    dml.execute(stmt("DELETE FROM ctr WHERE id = 3;"))
        .await
        .expect("delete");
    let result = dml
        .execute(stmt(
            "INSERT INTO ctr (id, email, counter, note) VALUES (3, 'c', 31, 'reborn') \
             ON CONFLICT (id) DO NOTHING;",
        ))
        .await
        .expect("re-insert over a tombstoned PK");
    assert_eq!(result.rows_affected, 1);
    dml.execute(stmt("DELETE FROM ctr WHERE id = 3;"))
        .await
        .expect("delete again");
    let result = dml
        .execute(stmt(
            "INSERT INTO ctr (id, email, counter, note) VALUES (30, 'c', 32, 'by-email') \
             ON CONFLICT (email) DO UPDATE SET note = 'must-not-update';",
        ))
        .await
        .expect("a tombstoned UNIQUE holder does not arbitrate");
    assert_eq!(result.rows_affected, 1);
    assert!(
        dml3_rows(&dml)
            .await
            .contains(&"30|c|32|by-email".to_string())
    );
}

/// TD-DML-3: DO UPDATE SET evaluates assignments against the existing row
/// (table-qualified; an unqualified name is ambiguous, as in PostgreSQL) with
/// EXCLUDED as the proposed row, keeps unassigned columns, honours WHERE, and
/// resolves a non-PK target.
#[tokio::test]
async fn on_conflict_do_update_evaluates_assignments_against_existing_row() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (dml, parser) = dml3_counter_fixture(&temp_dir).await;
    let stmt = |sql: &str| parser.parse_dml(sql).expect("parse dml").expect("dml");

    let result = dml
        .execute(stmt(
            "INSERT INTO ctr (id, email, counter, note) VALUES (1, 'zz', 5, 'proposed') \
             ON CONFLICT (id) DO UPDATE SET counter = ctr.counter + EXCLUDED.counter;",
        ))
        .await
        .expect("DO UPDATE with arithmetic");
    assert_eq!(result.rows_affected, 1);
    assert_eq!(dml3_rows(&dml).await, vec!["1|a|15|n1", "2|b|20|n2"]);

    // An unqualified column the table carries names two rows here (the
    // existing and the proposed): 42702, as PostgreSQL refuses it, and
    // nothing is written. The table-qualified form names the existing row.
    let ambiguous = dml
        .execute(stmt(
            "INSERT INTO ctr (id, email, counter, note) VALUES (1, 'zz', 0, 'p') \
             ON CONFLICT (id) DO UPDATE SET counter = counter + 1, note = excluded.note || '!';",
        ))
        .await
        .expect_err("ambiguous");
    let violation = proximadb_catalog::relational::find_relational_constraint_violation(&ambiguous)
        .unwrap_or_else(|| panic!("{ambiguous:#}"));
    assert_eq!(violation.sqlstate(), "42702");
    assert_eq!(
        violation.message,
        "column reference \"counter\" is ambiguous"
    );
    assert_eq!(dml3_rows(&dml).await, vec!["1|a|15|n1", "2|b|20|n2"]);
    dml.execute(stmt(
        "INSERT INTO ctr (id, email, counter, note) VALUES (1, 'zz', 0, 'p') \
         ON CONFLICT (id) DO UPDATE SET counter = ctr.counter + 1, note = excluded.note || '!';",
    ))
    .await
    .expect("the table-qualified column names the existing row");
    assert_eq!(dml3_rows(&dml).await, vec!["1|a|16|p!", "2|b|20|n2"]);

    let result = dml
        .execute(stmt(
            "INSERT INTO ctr (id, email, counter, note) VALUES (2, 'b', 1, 'blocked') \
             ON CONFLICT (id) DO UPDATE SET note = EXCLUDED.note WHERE ctr.counter > 1000;",
        ))
        .await
        .expect("false WHERE");
    assert_eq!(
        result.rows_affected, 0,
        "a false WHERE neither updates nor counts"
    );
    let result = dml
        .execute(stmt(
            "INSERT INTO ctr (id, email, counter, note) VALUES (2, 'b', 1, 'gated') \
             ON CONFLICT (id) DO UPDATE SET note = EXCLUDED.note WHERE ctr.counter > 10;",
        ))
        .await
        .expect("true WHERE");
    assert_eq!(result.rows_affected, 1);
    assert_eq!(dml3_rows(&dml).await, vec!["1|a|16|p!", "2|b|20|gated"]);

    let result = dml
        .execute(stmt(
            "INSERT INTO ctr (id, email, counter, note) VALUES (99, 'a', 1, 'via-email'), (3, 'c', 3, 'n3') \
             ON CONFLICT (email) DO UPDATE SET note = EXCLUDED.note;",
        ))
        .await
        .expect("non-PK target");
    assert_eq!(result.rows_affected, 2);
    assert_eq!(
        dml3_rows(&dml).await,
        vec!["1|a|16|via-email", "2|b|20|gated", "3|c|3|n3"]
    );
}

/// TD-DML-3: the post-update row is integrity-checked (UNIQUE 23505 — also
/// against a row inserted earlier in the same statement — and CHECK 23514);
/// affecting one row twice is 21000; a target matching no unique constraint is
/// 42P10; an unknown constraint name is 42704. Nothing is written on rejection.
#[tokio::test]
async fn on_conflict_rejections_are_typed_and_write_nothing() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (dml, parser) = dml3_counter_fixture(&temp_dir).await;
    let stmt = |sql: &str| parser.parse_dml(sql).expect("parse dml").expect("dml");
    let before = dml3_rows(&dml).await;

    for (sql, want) in [
        (
            "INSERT INTO ctr (id, email, counter, note) VALUES (2, 'x', 0, '') \
             ON CONFLICT (id) DO UPDATE SET email = 'a';",
            "23505",
        ),
        (
            "INSERT INTO ctr (id, email, counter, note) VALUES (5, 'x', 1, ''), (6, 'a', 2, '') \
             ON CONFLICT (email) DO UPDATE SET email = 'x';",
            "23505",
        ),
        (
            "INSERT INTO ctr (id, email, counter, note) VALUES (2, 'x', 0, '') \
             ON CONFLICT (id) DO UPDATE SET counter = ctr.counter - 1000;",
            "23514",
        ),
        (
            "INSERT INTO ctr (id, email, counter, note) VALUES (1, 'x', 1, ''), (1, 'y', 2, '') \
             ON CONFLICT (id) DO UPDATE SET counter = EXCLUDED.counter;",
            "21000",
        ),
        (
            "INSERT INTO ctr (id, email, counter, note) VALUES (5, 'a', 1, ''), (6, 'a', 2, '') \
             ON CONFLICT (email) DO UPDATE SET counter = EXCLUDED.counter;",
            "21000",
        ),
        (
            "INSERT INTO ctr (id, email, counter, note) VALUES (1, 'x', 1, '') \
             ON CONFLICT (note) DO NOTHING;",
            "42P10",
        ),
        (
            "INSERT INTO ctr (id, email, counter, note) VALUES (1, 'x', 1, '') \
             ON CONFLICT ON CONSTRAINT nope DO NOTHING;",
            "42704",
        ),
    ] {
        let err = dml
            .execute(stmt(sql))
            .await
            .expect_err("statement must be rejected");
        assert_eq!(dml3_sqlstate(&err), want, "{sql}: {err}");
        assert_eq!(dml3_rows(&dml).await, before, "unchanged after: {sql}");
    }

    // PostgreSQL requires a conflict target for DO UPDATE (rejected at parse).
    assert!(
        parser
            .parse_dml("INSERT INTO ctr (id) VALUES (1) ON CONFLICT DO UPDATE SET note = 'n';")
            .is_err()
    );
}

/// TD-DML-3 review fixture: a native catalog with the `default` namespace and
/// `ddl_sql` applied; returns the DML service over its WAL-backed store, the
/// parser and the catalog manager.
#[cfg(test)]
async fn dml3_table_fixture(
    temp_dir: &tempfile::TempDir,
    ddl_sql: &str,
) -> (
    DmlService,
    crate::query::sql_frontend::SqlFrontendParser,
    Arc<CatalogManager>,
) {
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let ddl_stmt = parser
        .parse_ddl(ddl_sql)
        .expect("parse create")
        .expect("ddl");
    ddl.execute(ddl_stmt).await.expect("create table");
    let dml = wal_dml(&manager, &temp_dir.path().join("dml3r.wal")).await;
    (dml, parser, manager)
}

/// Every live row of `table` as `|`-joined `columns` (NULL as `∅`), sorted.
#[cfg(test)]
async fn dml3_table_rows(dml: &DmlService, table: &str, columns: &[&str]) -> Vec<String> {
    let (_, records) = dml.scan_table_records(table, None).await.expect("scan");
    let now_ns = chrono::Utc::now().timestamp_nanos_opt().unwrap_or(i64::MAX);
    let mut rows: Vec<String> = records
        .iter()
        .filter(|record| !record.is_dead(now_ns))
        .map(|record| {
            columns
                .iter()
                .map(|column| match record.props.get(*column) {
                    Some(ProximaTreeNode::Value(ProximaValue::Int64(v))) => v.to_string(),
                    Some(ProximaTreeNode::Value(ProximaValue::String(v))) => v.clone(),
                    Some(ProximaTreeNode::Value(ProximaValue::Null)) | None => "∅".to_string(),
                    Some(other) => format!("{other:?}"),
                })
                .collect::<Vec<_>>()
                .join("|")
        })
        .collect();
    rows.sort();
    rows
}

/// TD-DML-3 review #1: DO UPDATE of an existing COMPOSITE-PK row (mixed with
/// an insert) and a plain UPDATE of a composite-PK row both rewrite the SAME
/// row — the existing row's PK columns are decoded from every part of the
/// encoded key, not the whole key into the first column.
#[tokio::test]
async fn composite_pk_do_update_and_update_rewrite_the_same_row() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (dml, parser, _) = dml3_table_fixture(
        &temp_dir,
        "CREATE TABLE cp (a TEXT NOT NULL, b BIGINT NOT NULL, n BIGINT, PRIMARY KEY (a, b));",
    )
    .await;
    let stmt = |sql: &str| parser.parse_dml(sql).expect("parse dml").expect("dml");
    dml.execute(stmt("INSERT INTO cp (a, b, n) VALUES ('x', 1, 1);"))
        .await
        .expect("seed");

    let result = dml
        .execute(stmt(
            "INSERT INTO cp (a, b, n) VALUES ('x', 1, 5), ('x', 2, 2) \
             ON CONFLICT (a, b) DO UPDATE SET n = cp.n + EXCLUDED.n;",
        ))
        .await
        .expect("composite DO UPDATE + insert");
    assert_eq!(result.rows_affected, 2);
    assert_eq!(
        dml3_table_rows(&dml, "cp", &["a", "b", "n"]).await,
        vec!["x|1|6", "x|2|2"]
    );

    let result = dml
        .execute(stmt("UPDATE cp SET n = 9 WHERE a = 'x' AND b = 2;"))
        .await
        .expect("composite plain UPDATE");
    assert_eq!(result.rows_affected, 1);
    assert_eq!(
        dml3_table_rows(&dml, "cp", &["a", "b", "n"]).await,
        vec!["x|1|6", "x|2|9"]
    );
}

/// TD-DML-3 review #2: on a table with NO primary key, DO UPDATE (arbitrated
/// by a UNIQUE column) rewrites the holder row in place — it must not mint a
/// new identity and miss the row.
#[tokio::test]
async fn pk_less_do_update_rewrites_the_unique_holder() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (dml, parser, _) = dml3_table_fixture(
        &temp_dir,
        "CREATE TABLE nopk (email TEXT, n BIGINT, UNIQUE (email));",
    )
    .await;
    let stmt = |sql: &str| parser.parse_dml(sql).expect("parse dml").expect("dml");
    dml.execute(stmt("INSERT INTO nopk (email, n) VALUES ('a', 1);"))
        .await
        .expect("seed");
    let result = dml
        .execute(stmt(
            "INSERT INTO nopk (email, n) VALUES ('a', 5) \
             ON CONFLICT (email) DO UPDATE SET n = nopk.n + EXCLUDED.n;",
        ))
        .await
        .expect("PK-less DO UPDATE");
    assert_eq!(result.rows_affected, 1);
    assert_eq!(
        dml3_table_rows(&dml, "nopk", &["email", "n"]).await,
        vec!["a|6"]
    );
}

/// TD-DML-3 review #4: write-expression and binding failures carry the
/// PostgreSQL SQLSTATE instead of the generic fallback.
#[tokio::test]
async fn on_conflict_expression_errors_carry_postgres_sqlstates() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (dml, parser) = dml3_counter_fixture(&temp_dir).await;
    let stmt = |sql: &str| parser.parse_dml(sql).expect("parse dml").expect("dml");
    let before = dml3_rows(&dml).await;
    for (sql, want) in [
        (
            "INSERT INTO ctr (id, email, counter, note) VALUES (1, 'z', 1, '') \
             ON CONFLICT (id) DO UPDATE SET counter = 'abc';",
            "22P02",
        ),
        (
            "INSERT INTO ctr (id, email, counter, note) VALUES (1, 'z', 1, '') \
             ON CONFLICT (id) DO UPDATE SET counter = ctr.counter / 0;",
            "22012",
        ),
        (
            "INSERT INTO ctr (id, email, counter, note) VALUES (1, 'z', 1, '') \
             ON CONFLICT (id) DO UPDATE SET nosuch = 1;",
            "42703",
        ),
        (
            "INSERT INTO ctr (id, email, counter, note) VALUES (1, 'z', 1, '') \
             ON CONFLICT (id) DO UPDATE SET counter = ctr.nosuch;",
            "42703",
        ),
        (
            "INSERT INTO ctr (id, email, counter, note) VALUES (1, 'z', 1, '') \
             ON CONFLICT (nosuch) DO NOTHING;",
            "42703",
        ),
        (
            "INSERT INTO ctr (id, email, counter, note) VALUES (1, 'z', 1, '') \
             ON CONFLICT (email) DO UPDATE SET id = 7;",
            "0A000",
        ),
        (
            "INSERT INTO ctr (id, email, counter, note) VALUES (1, 'z', 1, '') \
             ON CONFLICT (id) DO UPDATE SET counter = ctr.note - 1;",
            "42883",
        ),
        (
            "INSERT INTO ctr (id, email, counter, note) VALUES (1, 'z', 1, '') \
             ON CONFLICT (id) DO UPDATE SET counter = CAST(ctr.note AS BOOLEAN);",
            "22P02",
        ),
        (
            "INSERT INTO ctr (id, email, counter, note) VALUES (1, 'z', 1, '') \
             ON CONFLICT (id) DO UPDATE SET counter = CAST('true' AS BOOLEAN);",
            "42804",
        ),
    ] {
        let err = dml
            .execute(stmt(sql))
            .await
            .expect_err("statement must be rejected");
        assert_eq!(dml3_sqlstate(&err), want, "{sql}: {err}");
        assert_eq!(dml3_rows(&dml).await, before, "unchanged after: {sql}");
    }
}

/// TD-DML-3 review #6 / mandate #16a: a TTL-EXPIRED row is dead, so the
/// UNIQUE value it held arbitrates nothing — neither DO UPDATE nor DO NOTHING
/// treats it as a conflict, and the new row is inserted.
#[tokio::test]
async fn ttl_expired_unique_holder_does_not_arbitrate() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (dml, parser) = dml3_counter_fixture(&temp_dir).await;
    let stmt = |sql: &str| parser.parse_dml(sql).expect("parse dml").expect("dml");

    // Plant an already-expired row holding email 'ttl'.
    let (catalog, table_id) = dml
        .catalog_manager
        .resolve_table("ctr")
        .await
        .expect("resolve");
    let schema = catalog.get_table(&table_id).await.expect("schema");
    let mut expired = DmlService::build_mutation_record(
        &[
            "id".to_string(),
            "email".to_string(),
            "counter".to_string(),
            "note".to_string(),
        ],
        &[
            SqlValueLiteral::Integer(40),
            SqlValueLiteral::String("ttl".to_string()),
            SqlValueLiteral::Integer(4),
            SqlValueLiteral::String("expired".to_string()),
        ],
        &schema,
        &ColumnDefaults::of(&schema),
        RelationalMutationKind::Insert,
    )
    .expect("record");
    expired.valid_to_ns = Some(1); // 1ns after the epoch: long expired
    let written = dml
        .record_store()
        .write_mutations(
            &schema,
            vec![TableRecordMutation::new(
                TableRecordMutationKind::Insert,
                expired,
            )],
            None,
        )
        .await
        .expect("plant expired row");
    assert!(written.success, "{:?}", written.errors);

    let result = dml
        .execute(stmt(
            "INSERT INTO ctr (id, email, counter, note) VALUES (41, 'ttl', 1, 'fresh') \
             ON CONFLICT (email) DO UPDATE SET note = 'must-not-update';",
        ))
        .await
        .expect("an expired holder is no conflict");
    assert_eq!(result.rows_affected, 1);
    let rows = dml3_rows(&dml).await;
    assert!(rows.contains(&"41|ttl|1|fresh".to_string()), "{rows:?}");
    assert!(
        !rows.iter().any(|row| row.contains("must-not-update")),
        "{rows:?}"
    );
}

/// TD-DML-3 review #3: a record store whose next `write_mutations` fails:
/// * mode 1 — a store-reported rejection BEFORE anything is durable
///   (`Ok(failure)`, the WAL store's pre-append INSERT_CONFLICT shape);
/// * mode 2 — an UNMARKED `Err` (durability unknown) where nothing was in fact
///   written — the case lazy reconciliation must resolve;
/// * mode 3 — an `Err` marked [`rejected_before_append`] (validation, health);
/// * mode 4 — the write lands durably, THEN an unmarked `Err` is returned.
#[cfg(all(test, feature = "oltp-integrity"))]
struct FailNextWriteStore {
    inner: Arc<dyn TableRecordStore>,
    fail_next: std::sync::atomic::AtomicU8,
}

#[cfg(all(test, feature = "oltp-integrity"))]
#[async_trait::async_trait]
impl TableRecordStore for FailNextWriteStore {
    // The wrapped store says.
    async fn hold_row_writes(
        &self,
        table_schema: &proximadb_catalog::CatalogTableSchema,
    ) -> anyhow::Result<crate::services::record_store::RowWritesHeld> {
        self.inner.hold_row_writes(table_schema).await
    }

    async fn write_mutations(
        &self,
        table_schema: &CatalogTableSchema,
        mutations: Vec<TableRecordMutation>,
        tenant_context: Option<&TenantContext>,
    ) -> Result<TableRecordWriteResult> {
        match self.fail_next.swap(0, std::sync::atomic::Ordering::SeqCst) {
            1 => {
                return Ok(TableRecordWriteResult::failure(
                    "injected pre-append rejection".to_string(),
                    "INJECTED",
                ));
            }
            2 => return Err(anyhow!("injected write failure, durability unknown")),
            3 => {
                return Err(crate::services::record_store::rejected_before_append(
                    anyhow!("injected validation failure"),
                ));
            }
            4 => {
                self.inner
                    .write_mutations(table_schema, mutations, tenant_context)
                    .await?;
                return Err(anyhow!("injected failure after a durable write"));
            }
            _ => {}
        }
        self.inner
            .write_mutations(table_schema, mutations, tenant_context)
            .await
    }

    async fn get_by_key(
        &self,
        table_schema: &CatalogTableSchema,
        request: TableRecordGetRequest,
        tenant_context: Option<&TenantContext>,
        #[cfg(feature = "abac-policy")] read_context: &ReadContext,
    ) -> Result<TableRecordGetResponse> {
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

    async fn get_record_envelope(
        &self,
        table_schema: &CatalogTableSchema,
        key: &str,
        tenant_context: Option<&TenantContext>,
    ) -> Result<crate::services::record_store::RecordEnvelopeLookup> {
        self.inner
            .get_record_envelope(table_schema, key, tenant_context)
            .await
    }

    async fn durable_row_write(
        &self,
        table_schema: &CatalogTableSchema,
        key: &str,
        tenant_context: Option<&TenantContext>,
    ) -> Result<Option<bool>> {
        self.inner
            .durable_row_write(table_schema, key, tenant_context)
            .await
    }

    async fn scan_records(
        &self,
        table_schema: &CatalogTableSchema,
        request: TableRecordScanRequest,
        tenant_context: Option<&TenantContext>,
        #[cfg(feature = "abac-policy")] read_context: &ReadContext,
    ) -> Result<TableRecordScanResponse> {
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

    async fn check_unique_conflict(
        &self,
        table_schema: &CatalogTableSchema,
        table_id: &str,
        primary_key: Option<&str>,
        sets: &[crate::services::record_store::UniqueCandidateSet],
        exclude_oids: &std::collections::HashSet<String>,
        tenant_context: Option<&TenantContext>,
    ) -> Result<Option<crate::services::record_store::UniqueConflict>> {
        self.inner
            .check_unique_conflict(
                table_schema,
                table_id,
                primary_key,
                sets,
                exclude_oids,
                tenant_context,
            )
            .await
    }
}

/// A CKS-fenced `fw (id TEXT PK, note TEXT)` over a [`FailNextWriteStore`].
#[cfg(feature = "oltp-integrity")]
async fn dml3_fenced_fixture(
    temp_dir: &tempfile::TempDir,
) -> (
    DmlService,
    crate::query::sql_frontend::SqlFrontendParser,
    Arc<FailNextWriteStore>,
    Arc<proximadb_cks_local::LocalWalKeyStore>,
    Arc<CatalogManager>,
) {
    use crate::services::record_store::DirectWalTableRecordStore;
    use crate::services::{FramedTableWalAppender, MemtableRecordStorage};
    use proximadb_cks_local::{LocalWalKeyStore, SyncPolicy};

    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    ddl.execute(
        parser
            .parse_ddl("CREATE TABLE fw (id TEXT NOT NULL, note TEXT, PRIMARY KEY (id));")
            .expect("parse create")
            .expect("ddl"),
    )
    .await
    .expect("create table");
    let wal = Arc::new(
        FramedTableWalAppender::open(temp_dir.path().join("fw.wal"))
            .await
            .expect("open WAL"),
    );
    // One memtable per (tenant, table) partition, as production — `new`
    // would share ONE store across tenants.
    let store = Arc::new(FailNextWriteStore {
        inner: Arc::new(DirectWalTableRecordStore::with_storage_factory(
            wal,
            Arc::new(|_tenant: &str, _collection: &str| {
                Arc::new(MemtableRecordStorage::new()) as Arc<dyn proximadb_records::RecordStorage>
            }),
        )),
        fail_next: std::sync::atomic::AtomicU8::new(0),
    });
    let cks = Arc::new(
        LocalWalKeyStore::open(temp_dir.path().join("fw-cks.wal"), SyncPolicy::PerOp)
            .expect("open cks"),
    );
    let dml = DmlService::with_record_store_and_table_write_executor(
        manager.clone(),
        store.clone(),
        Arc::new(PlannedOnlyTableWriteExecutor::new()),
    )
    .with_conditional_key_store(cks.clone());
    (dml, parser, store, cks, manager)
}

/// TD-DML-3 review #3 / round 3: a fenced PK claim is never left fencing a
/// key whose row does not exist.
/// * A rejection known to precede any durable write — `Ok(failure)` or an
///   `Err` marked [`rejected_before_append`] — releases the claim at once.
/// * An UNMARKED `Err` keeps the claim (the append may have landed), but the
///   next claim attempt reconciles it lazily: the store's durable log provably
///   holds no write of the key, so the claim is released and the retry
///   succeeds.
/// * When the write DID land before the `Err`, the row exists and the retry is
///   a genuine duplicate (23505).
#[cfg(feature = "oltp-integrity")]
#[tokio::test]
async fn pk_claims_are_released_when_the_write_fails() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (dml, parser, store, _cks, _) = dml3_fenced_fixture(&temp_dir).await;
    let stmt = |sql: &str| parser.parse_dml(sql).expect("parse dml").expect("dml");

    for (mode, key) in [(1u8, "f1"), (3, "f3"), (2, "f2")] {
        for on_conflict in ["", " ON CONFLICT (id) DO NOTHING"] {
            let key = format!("{key}{}", on_conflict.len());
            store
                .fail_next
                .store(mode, std::sync::atomic::Ordering::SeqCst);
            dml.execute(stmt(&format!(
                "INSERT INTO fw (id, note) VALUES ('{key}', 'a'){on_conflict};"
            )))
            .await
            .expect_err("injected write failure");
            dml.execute(stmt(&format!(
                "INSERT INTO fw (id, note) VALUES ('{key}', 'b');"
            )))
            .await
            .unwrap_or_else(|e| {
                panic!("mode {mode}: the key must not stay fenced without a row: {key}: {e}")
            });
        }
    }

    store
        .fail_next
        .store(4, std::sync::atomic::Ordering::SeqCst);
    dml.execute(stmt("INSERT INTO fw (id, note) VALUES ('f4', 'a');"))
        .await
        .expect_err("injected failure after the write landed");
    let err = dml
        .execute(stmt("INSERT INTO fw (id, note) VALUES ('f4', 'b');"))
        .await
        .expect_err("the row exists: a genuine duplicate");
    assert_eq!(dml3_sqlstate(&err), "23505", "{err}");
}

/// TD-DML-3 round 3: the startup sweep releases every fenced claim whose row
/// does not exist (e.g. left by a crash between claim and write), and keeps
/// the claims of rows that do.
#[cfg(feature = "oltp-integrity")]
#[tokio::test]
async fn startup_sweep_releases_rowless_claims() {
    use proximadb_storage_ports::{ConditionalKeyStore, Generation, Identity, Oid};

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (dml, parser, _store, cks, manager) = dml3_fenced_fixture(&temp_dir).await;
    let (catalog, id) = manager.resolve_table("fw").await.expect("resolve");
    let schema = catalog.get_table(&id).await.expect("schema");
    let key = crate::services::record_store::table_row_key(&schema).expect("key");
    let stmt = |sql: &str| parser.parse_dml(sql).expect("parse dml").expect("dml");
    dml.execute(stmt("INSERT INTO fw (id, note) VALUES ('kept', 'a');"))
        .await
        .expect("a real row");
    let identity = |row: &str| {
        Identity::from_bytes(
            proximadb_data_model::key_codec::encode_identity(
                "",
                &key,
                &[ProximaValue::String(row.to_string())],
            )
            .expect("identity"),
        )
    };
    cks.put_if_absent(
        &identity("orphan"),
        &Oid("orphan".to_string()),
        Generation(0),
    )
    .await
    .expect("plant a rowless claim");

    let released = dml
        .reconcile_conditional_key_claims()
        .await
        .expect("reconcile");
    assert_eq!(released, 1);
    assert!(cks.get(&identity("orphan")).await.expect("get").is_none());
    assert!(cks.get(&identity("kept")).await.expect("get").is_some());
}

/// TD-DML-3 round 3: fenced claims are keyed by the SESSION tenant, so two
/// tenants' same-named tables never share a PK fence.
#[cfg(feature = "oltp-integrity")]
#[tokio::test]
async fn pk_claims_are_tenant_scoped() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (dml, parser, _store, _cks, manager) = dml3_fenced_fixture(&temp_dir).await;
    let ddl = DdlService::new(manager);
    for tenant in ["acme", "globex"] {
        ddl.execute_scoped(
            parser
                .parse_ddl("CREATE TABLE tt (id TEXT NOT NULL, note TEXT, PRIMARY KEY (id));")
                .expect("parse create")
                .expect("ddl"),
            Some(tenant),
        )
        .await
        .expect("create tenant table");
    }
    for tenant in ["acme", "globex"] {
        let tc = crate::storage::tenant::context::TenantContext::for_tenant_id(tenant);
        dml.execute_scoped(
            parser
                .parse_dml("INSERT INTO tt (id, note) VALUES ('k1', 'x');")
                .expect("parse")
                .expect("dml"),
            Some(&tc),
        )
        .await
        .unwrap_or_else(|e| {
            panic!("{tenant}: the same key in another tenant is not a duplicate: {e}")
        });
    }
}

/// Two tables of one name have a primary-key fence each: the same key fits in both, a
/// delete frees it in its own table only, and the startup sweep keeps both claims.
#[cfg(feature = "oltp-integrity")]
#[tokio::test]
async fn pk_claims_belong_to_one_table_of_a_name() {
    use proximadb_storage_ports::ConditionalKeyStore;

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (dml, parser, _store, cks, manager) = dml3_fenced_fixture(&temp_dir).await;
    let ddl = DdlService::new(manager);
    for sql in [
        "CREATE NAMESPACE shop",
        "CREATE NAMESPACE blog",
        "CREATE TABLE shop.tt (id TEXT NOT NULL, PRIMARY KEY (id));",
        "CREATE TABLE blog.tt (id TEXT NOT NULL, PRIMARY KEY (id));",
    ] {
        ddl.execute(parser.parse_ddl(sql).expect("parse").expect("ddl"))
            .await
            .expect(sql);
    }
    let run = async |sql: &str| {
        dml.execute(parser.parse_dml(sql).expect("parse").expect("dml"))
            .await
    };
    run("INSERT INTO shop.tt (id) VALUES ('k1');")
        .await
        .expect("first table");
    run("INSERT INTO blog.tt (id) VALUES ('k1');")
        .await
        .expect("the same key in the other table");
    let claims = cks
        .live_claims()
        .await
        .expect("claims")
        .expect("listed")
        .len();
    assert_eq!(
        dml.reconcile_conditional_key_claims().await.expect("sweep"),
        0
    );
    run("DELETE FROM shop.tt WHERE id = 'k1';")
        .await
        .expect("delete");
    let left = cks
        .live_claims()
        .await
        .expect("claims")
        .expect("listed")
        .len();
    assert_eq!(
        (claims, left),
        (2, 1),
        "a delete frees its own table's claim"
    );
    run("INSERT INTO shop.tt (id) VALUES ('k1');")
        .await
        .expect("free again");
    run("INSERT INTO blog.tt (id) VALUES ('k1');")
        .await
        .expect_err("still taken");
}

/// TD-DML-3 delta review: UPDATE may not assign ANY primary-key column — on a
/// composite PK the non-first columns used to be accepted, leaving the row's
/// identity (its oid) out of step with its key columns. Every PK column is
/// rejected with 0A000 and the table is left unchanged.
#[tokio::test]
async fn update_rejects_every_composite_primary_key_column() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (dml, parser, _) = dml3_table_fixture(
        &temp_dir,
        "CREATE TABLE cq (a TEXT NOT NULL, b BIGINT NOT NULL, n BIGINT, PRIMARY KEY (a, b));",
    )
    .await;
    let stmt = |sql: &str| parser.parse_dml(sql).expect("parse dml").expect("dml");
    dml.execute(stmt("INSERT INTO cq (a, b, n) VALUES ('x', 1, 1);"))
        .await
        .expect("seed");
    for sql in [
        "UPDATE cq SET b = 5 WHERE a = 'x' AND b = 1;",
        "UPDATE cq SET a = 'y' WHERE a = 'x' AND b = 1;",
    ] {
        let err = dml
            .execute(stmt(sql))
            .await
            .expect_err("a PK column may not be assigned");
        assert_eq!(dml3_sqlstate(&err), "0A000", "{sql}: {err}");
        assert_eq!(
            dml3_table_rows(&dml, "cq", &["a", "b", "n"]).await,
            vec!["x|1|1"],
            "unchanged after: {sql}"
        );
    }
}

/// TD-DML-3 delta review: a SINGLE-column PK value may contain the composite
/// key separator (U+001F); it must not be split when the existing row is
/// decoded for UPDATE.
#[tokio::test]
async fn update_of_single_pk_containing_the_key_separator() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (dml, parser, _) = dml3_table_fixture(
        &temp_dir,
        "CREATE TABLE sq (id TEXT NOT NULL, n BIGINT, PRIMARY KEY (id));",
    )
    .await;
    let stmt = |sql: &str| parser.parse_dml(sql).expect("parse dml").expect("dml");
    dml.execute(stmt("INSERT INTO sq (id, n) VALUES ('a\u{1f}b', 1);"))
        .await
        .expect("seed");
    let result = dml
        .execute(stmt("UPDATE sq SET n = 2 WHERE n = 1;"))
        .await
        .expect("UPDATE of a separator-bearing single PK");
    assert_eq!(result.rows_affected, 1);
    assert_eq!(
        dml3_table_rows(&dml, "sq", &["id", "n"]).await,
        vec!["a\u{1f}b|2"]
    );
}

/// Write one row of `table` straight through the record store with the given
/// `valid_to_ns` (TTL), bypassing DML — the only way to plant an expired or
/// TTL-bearing row in a unit test.
#[cfg(test)]
async fn dml3_plant(
    dml: &DmlService,
    table: &str,
    columns: &[&str],
    values: Vec<SqlValueLiteral>,
    valid_to_ns: i64,
) {
    let (catalog, table_id) = dml
        .catalog_manager
        .resolve_table(table)
        .await
        .expect("resolve");
    let schema = catalog.get_table(&table_id).await.expect("schema");
    let columns: Vec<String> = columns.iter().map(|c| c.to_string()).collect();
    let mut record = DmlService::build_mutation_record(
        &columns,
        &values,
        &schema,
        &ColumnDefaults::of(&schema),
        RelationalMutationKind::Insert,
    )
    .expect("record");
    record.valid_to_ns = Some(valid_to_ns);
    let written = dml
        .record_store()
        .write_mutations(
            &schema,
            vec![TableRecordMutation::new(
                TableRecordMutationKind::Insert,
                record,
            )],
            None,
        )
        .await
        .expect("plant row");
    assert!(written.success, "{:?}", written.errors);
}

/// The counter fixture's table over a SPILLING record store (flush threshold
/// 1: every row is flushed to a segment), seeded like `dml3_counter_fixture`.
#[cfg(test)]
async fn dml3_spill_counter_fixture(
    temp_dir: &tempfile::TempDir,
) -> (DmlService, crate::query::sql_frontend::SqlFrontendParser) {
    dml3_spill_fixture(
        temp_dir,
        "CREATE TABLE ctr (id BIGINT NOT NULL, email TEXT, counter BIGINT, note TEXT, \
         PRIMARY KEY (id), UNIQUE (email), CHECK (counter >= 0));",
        "INSERT INTO ctr (id, email, counter, note) VALUES (1, 'a', 10, 'n1'), (2, 'b', 20, 'n2');",
    )
    .await
}

/// A table over a record store that flushes every row to a segment.
#[cfg(test)]
async fn dml3_spill_fixture(
    temp_dir: &tempfile::TempDir,
    create: &str,
    seed: &str,
) -> (DmlService, crate::query::sql_frontend::SqlFrontendParser) {
    use crate::services::record_store::DirectWalTableRecordStore;
    use crate::services::{FramedTableWalAppender, SpillRecordStorage};
    use crate::storage::persistence::filesystem::local::{LocalConfig, LocalFileSystem};

    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    ddl.execute(
        parser
            .parse_ddl(create)
            .expect("parse create")
            .expect("ddl"),
    )
    .await
    .expect("create table");
    let wal = Arc::new(
        FramedTableWalAppender::open(temp_dir.path().join("dml3s.wal"))
            .await
            .expect("open WAL"),
    );
    let fs: Arc<dyn crate::storage::persistence::filesystem::FileSystem> = Arc::new(
        LocalFileSystem::new(LocalConfig::default())
            .await
            .expect("local filesystem"),
    );
    let base = temp_dir.path().join("spill").to_string_lossy().to_string();
    let store = Arc::new(DirectWalTableRecordStore::with_storage_factory(
        wal,
        Arc::new(move |tenant: &str, collection: &str| {
            Arc::new(
                SpillRecordStorage::with_flush_threshold(
                    fs.clone(),
                    format!("{base}/{tenant}/{collection}"),
                    Some(1),
                )
                .with_tenant(tenant),
            ) as Arc<dyn proximadb_records::RecordStorage>
        }),
    ));
    let dml = DmlService::with_record_store_and_table_write_executor(
        manager,
        store,
        Arc::new(PlannedOnlyTableWriteExecutor::new()),
    );
    dml.execute(parser.parse_dml(seed).expect("parse seed").expect("dml"))
        .await
        .expect("seed");
    (dml, parser)
}

/// Shared body: a TTL-EXPIRED row arbitrates nothing — on its PRIMARY KEY or
/// on its UNIQUE value — for ON CONFLICT and for a plain INSERT.
#[cfg(test)]
async fn dml3_assert_expired_rows_never_conflict(
    dml: &DmlService,
    parser: &crate::query::sql_frontend::SqlFrontendParser,
) {
    let stmt = |sql: &str| parser.parse_dml(sql).expect("parse dml").expect("dml");
    let cols = ["id", "email", "counter", "note"];
    let row = |id: i64, email: &str| {
        vec![
            SqlValueLiteral::Integer(id),
            SqlValueLiteral::String(email.to_string()),
            SqlValueLiteral::Integer(4),
            SqlValueLiteral::String("expired".to_string()),
        ]
    };
    for (id, email) in [(50, "p50"), (51, "p51"), (52, "u52")] {
        dml3_plant(dml, "ctr", &cols, row(id, email), 1).await;
    }

    let result = dml
        .execute(stmt(
            "INSERT INTO ctr (id, email, counter, note) VALUES (50, 'p50x', 5, 'fresh-pk') \
             ON CONFLICT (id) DO UPDATE SET note = 'must-not-update';",
        ))
        .await
        .expect("an expired PK holder is no conflict");
    assert_eq!(result.rows_affected, 1);
    dml.execute(stmt(
        "INSERT INTO ctr (id, email, counter, note) VALUES (51, 'p51x', 6, 'plain');",
    ))
    .await
    .expect("a plain INSERT over an expired PK succeeds");
    let result = dml
        .execute(stmt(
            "INSERT INTO ctr (id, email, counter, note) VALUES (53, 'u52', 7, 'fresh-uq') \
             ON CONFLICT (email) DO UPDATE SET note = 'must-not-update';",
        ))
        .await
        .expect("an expired UNIQUE holder is no conflict");
    assert_eq!(result.rows_affected, 1);

    let rows = dml3_table_rows(dml, "ctr", &cols).await;
    for want in ["50|p50x|5|fresh-pk", "51|p51x|6|plain", "53|u52|7|fresh-uq"] {
        assert!(
            rows.contains(&want.to_string()),
            "{want} missing from {rows:?}"
        );
    }
    assert!(
        !rows.iter().any(|r| r.contains("must-not-update")),
        "{rows:?}"
    );
}

/// TD-DML-3 (user addendum #1): expired holders do not conflict — default store.
#[tokio::test]
async fn expired_pk_and_unique_holders_never_conflict() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (dml, parser) = dml3_counter_fixture(&temp_dir).await;
    dml3_assert_expired_rows_never_conflict(&dml, &parser).await;
}

/// TD-DML-3 (user addendum #1 + delta MEDIUM): the same under the SPILL store,
/// whose `get_record` hides dead copies — dead must not read as "absent ⇒
/// conflict" on the UNIQUE probe.
#[tokio::test]
async fn expired_holders_never_conflict_under_spill_store() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (dml, parser) = dml3_spill_counter_fixture(&temp_dir).await;
    dml3_assert_expired_rows_never_conflict(&dml, &parser).await;
}

/// A table with a JSON and two vector columns flushes to segments, and a vector
/// a row leaves out reads NULL after it.
#[tokio::test]
async fn a_json_and_vector_table_flushes_to_segments() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (dml, _) = dml3_spill_fixture(
        &temp_dir,
        "CREATE TABLE jv (id TEXT NOT NULL, doc JSONB, a VECTOR(2), b VECTOR(3), PRIMARY KEY (id));",
        "INSERT INTO jv (id, a) VALUES ('a', '[1,2]');",
    )
    .await;
    let segments = walkdir::WalkDir::new(temp_dir.path().join("spill"))
        .into_iter()
        .filter_map(Result::ok)
        .filter(|entry| entry.file_type().is_file())
        .count();
    assert!(segments > 0, "the row is in a segment");
    let (schema, records) = dml.scan_table_records("jv", None).await.expect("scan");
    let value = |name: &str| {
        let column = schema
            .columns
            .iter()
            .find(|c| c.name == name)
            .expect("column");
        DmlService::record_column_value_for_select(&records[0], column, Some("id"), &schema)
            .expect("value")
    };
    assert_eq!(value("a"), ProximaValue::DenseVector(vec![1.0, 2.0]));
    assert_eq!(value("b"), ProximaValue::Null);
}

/// TD-DML-3 (user addendum #2): UPDATE and DO UPDATE rebuild the row from its
/// full envelope — the TTL (`valid_to_ns`) survives, and EVERY vector column
/// keeps its own value (not the first embedding copied into all of them).
#[tokio::test]
async fn update_preserves_ttl_and_every_vector_column() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (dml, parser, _) = dml3_table_fixture(
        &temp_dir,
        "CREATE TABLE mv (id TEXT NOT NULL, note TEXT, v1 VECTOR(3), v2 VECTOR(3), PRIMARY KEY (id));",
    )
    .await;
    let stmt = |sql: &str| parser.parse_dml(sql).expect("parse dml").expect("dml");
    let ttl = chrono::Utc::now()
        .timestamp_nanos_opt()
        .unwrap_or(i64::MAX / 2)
        + 3_600_000_000_000;
    let vector = |v: f64| {
        SqlValueLiteral::Array(vec![
            SqlValueLiteral::Float(v),
            SqlValueLiteral::Float(v),
            SqlValueLiteral::Float(v),
        ])
    };
    dml3_plant(
        &dml,
        "mv",
        &["id", "note", "v1", "v2"],
        vec![
            SqlValueLiteral::String("a".to_string()),
            SqlValueLiteral::String("n0".to_string()),
            vector(1.0),
            vector(2.0),
        ],
        ttl,
    )
    .await;

    let check = |label: &'static str| {
        let dml = &dml;
        async move {
            let (_, records) = dml.scan_table_records("mv", None).await.expect("scan");
            let record = records
                .iter()
                .find(|r| r.oid == "a")
                .unwrap_or_else(|| panic!("{label}: row a missing"));
            assert_eq!(record.valid_to_ns, Some(ttl), "{label}: TTL must survive");
            for (column, want) in [("v1", 1.0f32), ("v2", 2.0f32)] {
                match record.props.get(column) {
                    Some(ProximaTreeNode::Value(ProximaValue::DenseVector(v))) => {
                        assert_eq!(v, &vec![want; 3], "{label}: {column}")
                    }
                    other => panic!("{label}: {column} = {other:?}"),
                }
            }
        }
    };

    dml.execute(stmt("UPDATE mv SET note = 'u' WHERE id = 'a';"))
        .await
        .expect("UPDATE");
    check("UPDATE").await;
    dml.execute(stmt(
        "INSERT INTO mv (id, note) VALUES ('a', 'd') ON CONFLICT (id) DO UPDATE SET note = EXCLUDED.note;",
    ))
    .await
    .expect("DO UPDATE");
    check("DO UPDATE").await;
}

/// An update keeps everything a collection's record holds besides the assigned
/// column. A SQL table carries the collection writer's markers too, and its row
/// is still its declared columns only.
#[test]
fn update_keeps_a_collections_record_and_not_an_adopted_tables() {
    use proximadb_catalog::table_properties::{
        ADOPTED_TABLE_PROPERTY, COLLECTION_ID_PROPERTY, COLLECTION_PROVENANCE_PROPERTY,
        COLLECTION_PROVENANCE_VALUE,
    };
    let mut vector = CatalogColumn::new(
        2,
        "embedding",
        ProximaType::DenseVector {
            element: proximadb_data_model::VectorElement::Float32,
            dim: 0,
        },
    );
    vector
        .properties
        .insert("dimension".to_string(), "2".to_string());
    let mut collection = CatalogTableSchema::new("c".to_string())
        .with_column(CatalogColumn::new(0, "oid", ProximaType::String).nullable(false))
        .with_column(CatalogColumn::new(1, "tier", ProximaType::String))
        .with_column(vector)
        .with_column(CatalogColumn::new(3, "props", ProximaType::Json))
        .with_primary_key(vec!["oid".to_string()]);
    for (key, value) in [
        (COLLECTION_ID_PROPERTY, "7"),
        (COLLECTION_PROVENANCE_PROPERTY, COLLECTION_PROVENANCE_VALUE),
    ] {
        collection
            .properties
            .insert(key.to_string(), value.to_string());
    }
    let mut table = collection.clone();
    table
        .properties
        .insert(ADOPTED_TABLE_PROPERTY.to_string(), "true".to_string());

    let text = |value: &str| ProximaTreeNode::Value(ProximaValue::String(value.to_string()));
    let mut stored = ProximaRecord {
        oid: "a".to_string(),
        ..ProximaRecord::default()
    };
    stored.props.insert("note".to_string(), text("kept"));
    stored.props.insert(
        "tier".to_string(),
        ProximaTreeNode::Object(std::iter::once(("deep".to_string(), text("x"))).collect()),
    );
    for model in ["m1", "m2"] {
        stored
            .embeddings
            .push(EmbeddingCell::new_fp32(model, "text", 2, vec![1.0, 2.0]));
    }
    let update = |stored: &ProximaRecord, schema: &CatalogTableSchema, name: &str, value| {
        let existing = ExistingRow::Envelope(Box::new(stored.clone()));
        let values = DmlService::existing_row_values(&existing, schema).expect("values");
        DmlService::updated_record_from_values(
            &existing,
            values,
            vec![(name.to_string(), value)],
            None,
            schema,
        )
        .expect("update")
    };

    // A nested value, two embeddings and an undeclared prop survive.
    let kept = update(&stored, &collection, "embedding", ProximaValue::Null);
    assert!(kept.embeddings.is_empty(), "the vector was set to NULL");
    assert_eq!(kept.props["tier"], stored.props["tier"]);
    let updated = update(
        &stored,
        &collection,
        "tier",
        ProximaValue::String("gold".to_string()),
    );
    assert_eq!(updated.embeddings, stored.embeddings);
    let mut want = stored.props.clone();
    want.insert("tier".to_string(), text("gold"));
    assert_eq!(updated.props, want);
    assert_eq!(updated.record_version, stored.record_version + 1);

    // `props` replaces the metadata; the declared column stays.
    let metadata = serde_json::json!({ "new": 1 });
    let replaced = update(&stored, &collection, "props", ProximaValue::Json(metadata));
    let mut names: Vec<_> = replaced.props.keys().map(String::as_str).collect();
    names.sort_unstable();
    assert_eq!(names, ["new", "tier"]);

    // The record's vector is the first vector column's, and not a second one's.
    let mut image = collection.columns[2].clone();
    (image.id, image.name) = (4, "image".to_string());
    image
        .properties
        .insert("dimension".to_string(), "3".to_string());
    let two_vectors = collection.clone().with_column(image);
    let vectors = |record: &ProximaRecord| {
        let row = DmlService::project_one_record(record, &two_vectors, &two_vectors.columns)
            .expect("project");
        [row[2].clone(), row[4].clone()]
    };
    let own = ProximaValue::DenseVector(vec![1.0, 2.0]);
    let second = ProximaValue::DenseVector(vec![1.0, 2.0, 3.0]);
    assert_eq!(vectors(&stored), [own.clone(), ProximaValue::Null]);
    let gold = ProximaValue::String("gold".to_string());
    let updated = update(&stored, &two_vectors, "tier", gold);
    assert_eq!(updated.embeddings, stored.embeddings);
    let both = update(&stored, &two_vectors, "image", second.clone());
    assert_eq!(vectors(&both), [own, second.clone()]);
    let only_second = update(&both, &two_vectors, "embedding", ProximaValue::Null);
    assert_eq!(vectors(&only_second), [ProximaValue::Null, second.clone()]);
    let inserted = DmlService::build_mutation_record(
        &["oid".to_string(), "image".to_string()],
        &[
            SqlValueLiteral::String("b".to_string()),
            SqlValueLiteral::String("[1,2,3]".to_string()),
        ],
        &two_vectors,
        &ColumnDefaults::of(&two_vectors),
        RelationalMutationKind::Insert,
    )
    .expect("insert");
    assert_eq!(vectors(&inserted), [ProximaValue::Null, second]);

    // The table's row names its columns; the undeclared prop is dropped.
    stored.props.insert("oid".to_string(), text("a"));
    stored.props.insert("tier".to_string(), text("basic"));
    let updated = update(
        &stored,
        &table,
        "tier",
        ProximaValue::String("gold".to_string()),
    );
    let mut names: Vec<_> = updated.props.keys().map(String::as_str).collect();
    names.sort_unstable();
    assert_eq!(names, ["oid", "tier"]);
}

/// TD-DML-3 round 3: an update rebuilds the row from its declared columns
/// only — a prop that is NOT a declared column (e.g. the value of a DROPPED
/// column) is not carried forward, so a later ADD COLUMN cannot resurrect it.
#[tokio::test]
async fn update_does_not_carry_undeclared_props() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (dml, parser) = dml3_counter_fixture(&temp_dir).await;
    let stmt = |sql: &str| parser.parse_dml(sql).expect("parse dml").expect("dml");
    let (catalog, table_id) = dml
        .catalog_manager
        .resolve_table("ctr")
        .await
        .expect("resolve");
    let schema = catalog.get_table(&table_id).await.expect("schema");
    let mut record = DmlService::build_mutation_record(
        &[
            "id".to_string(),
            "email".to_string(),
            "counter".to_string(),
            "note".to_string(),
        ],
        &[
            SqlValueLiteral::Integer(60),
            SqlValueLiteral::String("g".to_string()),
            SqlValueLiteral::Integer(1),
            SqlValueLiteral::String("n".to_string()),
        ],
        &schema,
        &ColumnDefaults::of(&schema),
        RelationalMutationKind::Insert,
    )
    .expect("record");
    record.props.insert(
        "secret".to_string(),
        ProximaTreeNode::Value(ProximaValue::String("dropped-value".to_string())),
    );
    let written = dml
        .record_store()
        .write_mutations(
            &schema,
            vec![TableRecordMutation::new(
                TableRecordMutationKind::Insert,
                record,
            )],
            None,
        )
        .await
        .expect("plant row with a dropped column's value");
    assert!(written.success);

    for sql in [
        "UPDATE ctr SET note = 'u' WHERE id = 60;",
        "INSERT INTO ctr (id, email, counter, note) VALUES (60, 'g', 1, 'd') \
         ON CONFLICT (id) DO UPDATE SET note = EXCLUDED.note;",
    ] {
        dml.execute(stmt(sql)).await.expect(sql);
        let (_, records) = dml.scan_table_records("ctr", None).await.expect("scan");
        let row = records
            .iter()
            .find(|r| {
                matches!(
                    r.props.get("id"),
                    Some(ProximaTreeNode::Value(ProximaValue::Int64(60)))
                )
            })
            .expect("row 60");
        assert!(
            !row.props.contains_key("secret"),
            "{sql}: an undeclared prop must not survive an update: {:?}",
            row.props
        );
    }
}

/// TD-SPINE-3 review M1: a delegating catalog whose `get_table` fails once the
/// table's Iceberg tip has moved past `fail_after_version` — i.e. exactly the
/// flip-time read after MATERIALIZE's commit. Every other method delegates.
#[cfg(feature = "datafusion-integration")]
mod flip_fault {
    use proximadb_catalog::*;
    use proximadb_storage_common::object_store_bridge::ObjectStoreBridge;
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    pub(super) struct FlipReadFaultCatalog {
        pub(super) inner: Arc<dyn Catalog>,
        pub(super) bridge: Arc<proximadb_iceberg_engine::IcebergObjectStoreBridge>,
        pub(super) metadata_prefix: String,
        /// `u64::MAX` = disarmed.
        pub(super) fail_after_version: AtomicU64,
        /// Failures still to inject once armed (`usize::MAX` = persistent).
        pub(super) budget: AtomicUsize,
        pub(super) injected: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl Catalog for FlipReadFaultCatalog {
        fn name(&self) -> &str {
            self.inner.name()
        }
        fn catalog_type(&self) -> &str {
            self.inner.catalog_type()
        }
        fn identity_authority(&self) -> Option<&dyn CatalogAuthority> {
            self.inner.identity_authority()
        }
        async fn create_namespace(
            &self,
            namespace: &[String],
            properties: HashMap<String, String>,
        ) -> anyhow::Result<CatalogNamespace> {
            self.inner.create_namespace(namespace, properties).await
        }
        async fn create_namespace_for_tenant(
            &self,
            namespace: &[String],
            properties: HashMap<String, String>,
            _tenant: Option<&str>,
        ) -> anyhow::Result<CatalogNamespace> {
            self.inner
                .create_namespace_for_tenant(namespace, properties, _tenant)
                .await
        }
        async fn drop_namespace(
            &self,
            namespace: &[String],
            cascade: bool,
        ) -> anyhow::Result<bool> {
            self.inner.drop_namespace(namespace, cascade).await
        }
        async fn list_namespaces(
            &self,
            parent: Option<&[String]>,
        ) -> anyhow::Result<Vec<CatalogNamespace>> {
            self.inner.list_namespaces(parent).await
        }
        async fn namespace_exists(&self, namespace: &[String]) -> anyhow::Result<bool> {
            self.inner.namespace_exists(namespace).await
        }
        async fn get_namespace(&self, namespace: &[String]) -> anyhow::Result<CatalogNamespace> {
            self.inner.get_namespace(namespace).await
        }
        async fn account_id_u32(&self, account: &str) -> anyhow::Result<Option<u32>> {
            self.inner.account_id_u32(account).await
        }
        fn account_id_u32_lookup(&self, account: &str) -> Option<u32> {
            self.inner.account_id_u32_lookup(account)
        }
        async fn max_object_id(&self) -> anyhow::Result<Option<u64>> {
            self.inner.max_object_id().await
        }
        async fn allocate_object_id(&self) -> anyhow::Result<Option<u64>> {
            self.inner.allocate_object_id().await
        }
        async fn mint_collection_typed_identity(
            &self,
            account: &str,
            namespace_key: &str,
        ) -> anyhow::Result<Option<(u32, u16, u32)>> {
            self.inner
                .mint_collection_typed_identity(account, namespace_key)
                .await
        }
        async fn update_namespace_properties(
            &self,
            namespace: &[String],
            updates: HashMap<String, String>,
            removals: Vec<String>,
        ) -> anyhow::Result<()> {
            self.inner
                .update_namespace_properties(namespace, updates, removals)
                .await
        }
        async fn create_table_inner(
            &self,
            identifier: &TableIdentifier,
            schema: CatalogTableSchema,
        ) -> anyhow::Result<CatalogTableSchema> {
            self.inner.create_table_inner(identifier, schema).await
        }
        fn require_object_id(
            &self,
            verb: &str,
            identifier: &TableIdentifier,
            written: &CatalogTableSchema,
        ) -> anyhow::Result<()> {
            self.inner.require_object_id(verb, identifier, written)
        }
        async fn replace_table_inner(
            &self,
            identifier: &TableIdentifier,
            schema: CatalogTableSchema,
        ) -> anyhow::Result<CatalogTableSchema> {
            self.inner.replace_table_inner(identifier, schema).await
        }
        async fn drop_table(
            &self,
            identifier: &TableIdentifier,
            purge: bool,
        ) -> anyhow::Result<bool> {
            self.inner.drop_table(identifier, purge).await
        }
        async fn list_tables(&self, namespace: &[String]) -> anyhow::Result<Vec<TableIdentifier>> {
            self.inner.list_tables(namespace).await
        }
        async fn table_exists(&self, identifier: &TableIdentifier) -> anyhow::Result<bool> {
            self.inner.table_exists(identifier).await
        }
        async fn get_table(
            &self,
            identifier: &TableIdentifier,
        ) -> anyhow::Result<CatalogTableSchema> {
            let armed = self.fail_after_version.load(Ordering::SeqCst);
            if armed != u64::MAX {
                let latest = self
                    .bridge
                    .latest_metadata_version(&self.metadata_prefix)
                    .await
                    .ok()
                    .flatten();
                let spend = |left: usize| match left {
                    0 => None,
                    usize::MAX => Some(usize::MAX),
                    n => Some(n - 1),
                };
                if latest.is_some_and(|v| v > armed)
                    && self
                        .budget
                        .try_update(Ordering::SeqCst, Ordering::SeqCst, spend)
                        .is_ok()
                {
                    self.injected.fetch_add(1, Ordering::SeqCst);
                    return Err(anyhow::anyhow!("injected get_table fault after v{armed}"));
                }
            }
            self.inner.get_table(identifier).await
        }
        async fn list_all_tables_in_scope(
            &self,
            scope: Option<&[String]>,
        ) -> anyhow::Result<Vec<TableIdentifier>> {
            self.inner.list_all_tables_in_scope(scope).await
        }
        async fn get_table_by_object_id(
            &self,
            object_id: u64,
        ) -> anyhow::Result<Option<TableIdentifier>> {
            self.inner.get_table_by_object_id(object_id).await
        }
        async fn get_namespace_by_object_id(
            &self,
            object_id: u64,
        ) -> anyhow::Result<Option<Vec<String>>> {
            self.inner.get_namespace_by_object_id(object_id).await
        }
        async fn resolve_embedding_model_binding(
            &self,
            binding: &CatalogEmbeddingConfig,
            policy: &mlops::CatalogModelUsePolicy,
        ) -> anyhow::Result<mlops::CatalogResolvedEmbeddingModel> {
            self.inner
                .resolve_embedding_model_binding(binding, policy)
                .await
        }
        async fn rename_table(
            &self,
            from: &TableIdentifier,
            to: &TableIdentifier,
        ) -> anyhow::Result<()> {
            self.inner.rename_table(from, to).await
        }
        async fn evolve_schema(
            &self,
            identifier: &TableIdentifier,
            evolution: CatalogSchemaEvolution,
        ) -> anyhow::Result<CatalogTableSchema> {
            self.inner.evolve_schema(identifier, evolution).await
        }
        async fn get_schema_version(&self, identifier: &TableIdentifier) -> anyhow::Result<i32> {
            self.inner.get_schema_version(identifier).await
        }
        async fn get_schema_by_version(
            &self,
            identifier: &TableIdentifier,
            version: i32,
        ) -> anyhow::Result<CatalogTableSchema> {
            self.inner.get_schema_by_version(identifier, version).await
        }
        async fn create_index(
            &self,
            identifier: &TableIdentifier,
            index: CatalogIndex,
        ) -> anyhow::Result<CatalogIndex> {
            self.inner.create_index(identifier, index).await
        }
        async fn drop_index(
            &self,
            identifier: &TableIdentifier,
            index_name: &str,
        ) -> anyhow::Result<bool> {
            self.inner.drop_index(identifier, index_name).await
        }
        async fn list_indexes(
            &self,
            identifier: &TableIdentifier,
        ) -> anyhow::Result<Vec<CatalogIndex>> {
            self.inner.list_indexes(identifier).await
        }
        async fn get_statistics(
            &self,
            identifier: &TableIdentifier,
        ) -> anyhow::Result<CatalogTableStatistics> {
            self.inner.get_statistics(identifier).await
        }
        async fn update_statistics(
            &self,
            identifier: &TableIdentifier,
            stats: CatalogTableStatistics,
        ) -> anyhow::Result<()> {
            self.inner.update_statistics(identifier, stats).await
        }
        async fn get_partition_spec(
            &self,
            identifier: &TableIdentifier,
        ) -> anyhow::Result<Option<CatalogPartitionSpec>> {
            self.inner.get_partition_spec(identifier).await
        }
        async fn update_partition_spec(
            &self,
            identifier: &TableIdentifier,
            spec: CatalogPartitionSpec,
        ) -> anyhow::Result<()> {
            self.inner.update_partition_spec(identifier, spec).await
        }
        async fn get_sort_order(
            &self,
            identifier: &TableIdentifier,
        ) -> anyhow::Result<Option<CatalogSortOrder>> {
            self.inner.get_sort_order(identifier).await
        }
        async fn update_sort_order(
            &self,
            identifier: &TableIdentifier,
            order: CatalogSortOrder,
        ) -> anyhow::Result<()> {
            self.inner.update_sort_order(identifier, order).await
        }
        async fn set_primary_pod(
            &self,
            identifier: &TableIdentifier,
            primary: Option<CatalogPrimaryPod>,
        ) -> anyhow::Result<()> {
            self.inner.set_primary_pod(identifier, primary).await
        }
        async fn set_storage_layouts(
            &self,
            identifier: &TableIdentifier,
            layouts: Vec<CatalogStorageLayout>,
        ) -> anyhow::Result<CatalogTableSchema> {
            self.inner.set_storage_layouts(identifier, layouts).await
        }
        async fn record_owned_prefix(
            &self,
            identifier: &TableIdentifier,
            prefix: proximadb_catalog::OwnedStoragePrefix,
        ) -> anyhow::Result<CatalogTableSchema> {
            self.inner.record_owned_prefix(identifier, prefix).await
        }
        async fn apply_model_registry_mutation(
            &self,
            identifier: &TableIdentifier,
            expected_revision: u64,
            mutation: mlops::CatalogModelRegistryMutation,
        ) -> anyhow::Result<CatalogTableSchema> {
            self.inner
                .apply_model_registry_mutation(identifier, expected_revision, mutation)
                .await
        }
        async fn health_check(&self) -> anyhow::Result<CatalogHealth> {
            self.inner.health_check().await
        }
        async fn close(&self) -> anyhow::Result<()> {
            self.inner.close().await
        }
    }
}

/// TD-SPINE-3 review rounds 1-3: MATERIALIZE through the real path with a
/// catalog whose flip-time read (after the commit lands) fails `failures`
/// times. The read is retried (3 attempts): one transient failure is absorbed
/// and the flip lands; a persistent one returns an error naming the committed
/// version, leaves the layout on the previous version, skips this run's NDV
/// publish and GC (v0's metadata survives), and the next MATERIALIZE that
/// reads the catalog flips. `failures == 0` is the positive control (flip to
/// v3, v0 collected). Every MATERIALIZE here is a full rewrite (append and
/// incremental-DV planning off), so the faulted run is one whose success
/// WOULD publish NDV; the table name is per test, so the process-global NDV
/// registry entry is too. Its three callers are `#[serial]` (like every
/// `EnvGuard` user here): they pin env gates through the unserialized
/// `EnvGuard`, and the
/// `feature-matrix-enterprise-catalogs` CI job runs them under plain
/// `cargo test` (one shared process), not nextest.
#[cfg(feature = "datafusion-integration")]
fn check_materialize_flip_under_catalog_fault(failures: usize, table: &str) {
    let _append = EnvGuard::set("PROXIMADB_MATERIALIZE_APPEND_MAX_ROWS", "0");
    let _dv = EnvGuard::set("PROXIMADB_MATERIALIZE_INCREMENTAL_DV", "0");
    let table = table.to_string();
    crate::query::execution::test_runtime::run_with_timeout(60, async move {
        use std::sync::atomic::Ordering;
        let inv = InvFixture::named(&format!("{table}.wal"), 4, &table).await;
        let location = inv.materialize().await;
        let (prefix, metadata_prefix) = inv.prefixes(&location);
        for round in 1..3 {
            inv.exec(&format!(
                "UPDATE {table} SET qty = {} WHERE id = 'i{round}';",
                70 + round
            ))
            .await;
            inv.materialize().await;
        }
        let tip = || async {
            inv.bridge
                .latest_metadata_version(&metadata_prefix)
                .await
                .expect("list")
                .expect("a version")
        };
        assert_eq!(tip().await, 2, "v0..v2 published");
        let (_, table_id) = inv
            ._manager
            .resolve_table_scoped(&table, None)
            .await
            .expect("resolve");
        let inner = inv._manager.get_catalog("native").await.expect("native");
        let recorded = |inner: Arc<dyn proximadb_catalog::Catalog>| {
            let table_id = table_id.clone();
            async move {
                inner
                    .get_table(&table_id)
                    .await
                    .expect("catalog read")
                    .storage_layouts
                    .iter()
                    .find(|l| l.name == "parquet-snapshot")
                    .and_then(|l| {
                        l.properties
                            .get(super::materialize_stream::METADATA_VERSION_PROPERTY)
                            .and_then(|v| v.parse::<u64>().ok())
                    })
            }
        };
        // The NDV summary the last (full) MATERIALIZE published: 4 rows.
        let ndv_records = || {
            crate::core::statistics::statistics_registry()
                .envelope(&crate::core::statistics::table_statistics_key(None, &table))
                .map(|e| e.record_count)
        };
        let ndv_before = ndv_records();
        assert_eq!(ndv_before, Some(4), "the full MATERIALIZE published NDV");
        assert_eq!(recorded(inner.clone()).await, Some(2));
        let files_before = published_data_files(&inv.bridge, &prefix).await;
        let faulty = Arc::new(flip_fault::FlipReadFaultCatalog {
            inner: inner.clone(),
            bridge: inv.bridge.clone(),
            metadata_prefix: metadata_prefix.clone(),
            fail_after_version: std::sync::atomic::AtomicU64::new(2),
            budget: std::sync::atomic::AtomicUsize::new(failures),
            injected: std::sync::atomic::AtomicUsize::new(0),
        });
        // Same name: replaces the native catalog the DML service resolves.
        inv._manager
            .register(faulty.clone())
            .await
            .expect("register");

        // A fifth row: a publish from this run would record 5, not 4.
        inv.exec(&format!("INSERT INTO {table} (id, qty) VALUES ('i9', 99);"))
            .await;
        let outcome = inv.try_materialize().await;
        assert_eq!(tip().await, 3, "v3 committed");
        let files_after = published_data_files(&inv.bridge, &prefix).await;
        assert!(
            files_after.iter().all(|f| !files_before.contains(f)),
            "the faulted run is a full rewrite (no file carried): \
             {files_before:?} -> {files_after:?}"
        );
        let v0_survives = inv
            .bridge
            .read_table_metadata(&metadata_prefix, 0)
            .await
            .is_ok();
        let injected = faulty.injected.load(Ordering::SeqCst);
        if failures == usize::MAX {
            let err = outcome.expect_err("a skipped flip is not reported as success");
            let message = err.to_string();
            assert!(
                message.contains("committed Iceberg metadata v3")
                    && message.contains("after 3 attempts")
                    && message.contains("re-run MATERIALIZE"),
                "the error names the committed version and the remedy: {message}"
            );
            assert_eq!(injected, 3, "every one of the 3 flip-read attempts failed");
            assert_eq!(
                recorded(inner.clone()).await,
                Some(2),
                "an unreadable catalog leaves the previous layout in place"
            );
            assert!(v0_survives, "GC is skipped when the flip is skipped");
            assert_eq!(ndv_records(), ndv_before, "no NDV publish without the flip");
            // Liveness: re-running MATERIALIZE once the catalog reads flips it.
            faulty.fail_after_version.store(u64::MAX, Ordering::SeqCst);
            assert_eq!(inv.try_materialize().await.expect("re-run"), location);
            assert_eq!(recorded(inner.clone()).await, Some(4));
            assert_eq!(ndv_records(), Some(5), "the re-run publishes NDV");
        } else {
            assert_eq!(outcome.expect("the flip lands"), location);
            assert_eq!(
                injected, failures,
                "{failures} transient failure(s) injected"
            );
            assert_eq!(
                recorded(inner.clone()).await,
                Some(3),
                "the flip lands (a transient failure is retried)"
            );
            assert!(!v0_survives, "GC collects v0 below the window");
            assert_eq!(ndv_records(), Some(5), "the flip publishes NDV");
        }
    });
}

#[cfg(feature = "datafusion-integration")]
#[test]
#[serial_test::serial]
fn materialize_skips_the_flip_and_gc_when_the_catalog_read_fails() {
    check_materialize_flip_under_catalog_fault(usize::MAX, "flip_fault_persistent");
}

#[cfg(feature = "datafusion-integration")]
#[test]
#[serial_test::serial]
fn materialize_retries_a_transient_catalog_read_failure_and_flips() {
    check_materialize_flip_under_catalog_fault(1, "flip_fault_transient");
}

#[cfg(feature = "datafusion-integration")]
#[test]
#[serial_test::serial]
fn materialize_flips_and_collects_when_the_catalog_reads() {
    check_materialize_flip_under_catalog_fault(0, "flip_fault_control");
}

/// A literal assigned to an integer or REAL column follows PostgreSQL: a value
/// outside the type is 22003 (it used to be wrapped, `3000000000` stored as
/// `-1294967296`), a fraction rounds half away from zero, and integer text is
/// read with its surrounding white space skipped.
#[test]
fn column_literals_are_range_checked_and_read_as_postgresql_reads_them() {
    use SqlValueLiteral as L;
    let int = |literal: L, ty: ProximaType| DmlService::literal_to_column_integer(&literal, &ty);
    let real = |literal: L| DmlService::literal_to_column_float(&literal, &ProximaType::Float32);
    let int_of_float =
        |literal: L| DmlService::literal_to_column_float(&literal, &ProximaType::Float64);
    let state = |result: Result<ProximaValue>| match result {
        Ok(value) => format!("ok: {value:?}"),
        Err(error) => format!("{}: {error}", dml3_sqlstate(&error)),
    };

    // Out of range: 22003 with PostgreSQL's message, never a wrapped value.
    for (literal, ty, expected) in [
        (
            L::Integer(3_000_000_000),
            ProximaType::Int32,
            "22003: integer out of range",
        ),
        (
            L::Integer(-2_147_483_649),
            ProximaType::Int32,
            "22003: integer out of range",
        ),
        (
            L::Integer(40_000),
            ProximaType::Int16,
            "22003: smallint out of range",
        ),
        (
            L::Integer(128),
            ProximaType::Int8,
            "22003: tinyint out of range",
        ),
        (
            L::Float(9_223_372_036_854_775_808.0),
            ProximaType::Int64,
            "22003: bigint out of range",
        ),
        (
            L::Float(2_147_483_647.5),
            ProximaType::Int32,
            "22003: integer out of range",
        ),
        (
            L::Float(f64::NAN),
            ProximaType::Int32,
            "22003: integer out of range",
        ),
        (
            L::String("3000000000".into()),
            ProximaType::Int32,
            "22003: value \"3000000000\" is out of range for type integer",
        ),
        (
            L::String("99999999999999999999".into()),
            ProximaType::Int64,
            "22003: value \"99999999999999999999\" is out of range for type bigint",
        ),
        (
            L::String("40000".into()),
            ProximaType::Int16,
            "22003: value \"40000\" is out of range for type smallint",
        ),
    ] {
        assert_eq!(
            state(int(literal.clone(), ty.clone())),
            expected,
            "{literal:?} as {ty:?}"
        );
    }
    // In range: the boundaries, rounding half away from zero, and text with
    // white space around it.
    for (literal, ty, expected) in [
        (
            L::Integer(2_147_483_647),
            ProximaType::Int32,
            ProximaValue::Int32(i32::MAX),
        ),
        (
            L::Integer(-2_147_483_648),
            ProximaType::Int32,
            ProximaValue::Int32(i32::MIN),
        ),
        (
            L::Integer(-32_768),
            ProximaType::Int16,
            ProximaValue::Int16(i16::MIN),
        ),
        (
            L::Integer(i64::MAX),
            ProximaType::Int64,
            ProximaValue::Int64(i64::MAX),
        ),
        // A float4/float8 value (an explicit float literal or a typed float
        // parameter) rounds half to EVEN, as PostgreSQL's float→int
        // assignment cast does: 2.5 → 2, 3.5 → 4. A NUMERIC literal with
        // the same fraction is the exact text below and rounds half away.
        (L::Float(2.5), ProximaType::Int32, ProximaValue::Int32(2)),
        (L::Float(-2.5), ProximaType::Int32, ProximaValue::Int32(-2)),
        (L::Float(0.5), ProximaType::Int64, ProximaValue::Int64(0)),
        (L::Float(3.5), ProximaType::Int64, ProximaValue::Int64(4)),
        (L::Float(3.4999), ProximaType::Int16, ProximaValue::Int16(3)),
        (
            L::String(" 7".into()),
            ProximaType::Int32,
            ProximaValue::Int32(7),
        ),
        (
            L::String("\t-7 \n".into()),
            ProximaType::Int64,
            ProximaValue::Int64(-7),
        ),
        (
            L::String("+7".into()),
            ProximaType::Int16,
            ProximaValue::Int16(7),
        ),
    ] {
        assert_eq!(
            state(int(literal.clone(), ty)),
            state(Ok(expected)),
            "{literal:?}"
        );
    }
    // Text that is not an integer is 22P02.
    for text in ["2.5", "seven", "", "7 7"] {
        assert_eq!(
            state(int(L::String(text.into()), ProximaType::Int32)),
            format!("22P02: invalid input syntax for type integer: \"{text}\""),
        );
    }

    // The exact NUMERIC token (what the parser keeps for a number wider
    // than i64, or that an f64 cannot represent): -9223372036854775809 is
    // out of range, never wrapped to i64::MIN; a .5 fraction above 2^53
    // still rounds half away from zero, as NUMERIC does.
    for (literal, expected) in [
        (
            L::NumericText("-9223372036854775809".into()),
            "22003: bigint out of range",
        ),
        (
            L::NumericText("-9223372036854775808.0".into()),
            "ok: Int64(-9223372036854775808)",
        ),
        (
            L::NumericText("-9223372036854775809.0".into()),
            "22003: bigint out of range",
        ),
        (
            L::NumericText("-9223372036854775808.5".into()),
            "22003: bigint out of range",
        ),
        (
            L::NumericText("4611686018427387904.5".into()),
            "ok: Int64(4611686018427387905)",
        ),
        (
            L::NumericText("-4611686018427387904.5".into()),
            "ok: Int64(-4611686018427387905)",
        ),
        (
            L::NumericText("9007199254740992.5".into()),
            "ok: Int64(9007199254740993)",
        ),
        (L::NumericText("1e2".into()), "ok: Int64(100)"),
        (L::NumericText("2.5e0".into()), "ok: Int64(3)"),
        (L::NumericText(".5".into()), "ok: Int64(1)"),
        (L::NumericText("-.5".into()), "ok: Int64(-1)"),
        (L::NumericText("1e309".into()), "22003: bigint out of range"),
        (
            L::NumericText("2147483647.5".into()),
            "ok: Int64(2147483648)",
        ),
    ] {
        assert_eq!(
            state(int(literal.clone(), ProximaType::Int64)),
            expected,
            "{literal:?}"
        );
    }

    // DOUBLE PRECISION: a NUMERIC literal beyond the double range is 22003
    // (`1e309`), as PostgreSQL raises; an explicit float value (an `inf` /
    // `NaN` spelling cast to float8) is a value and is stored, and so is the
    // spelling as TEXT; text that merely parses to infinity (`1e400`) is
    // 22003, as float8in raises it.
    assert!(
        state(int_of_float(L::NumericText("1e309".into()))).starts_with("22003: "),
        "1e309 into DOUBLE PRECISION"
    );
    assert_eq!(
        state(int_of_float(L::Float(f64::INFINITY))),
        state(Ok(ProximaValue::Float64(f64::INFINITY))),
        "an explicit infinity value is stored"
    );
    assert_eq!(
        state(int_of_float(L::Float(f64::NAN))),
        state(Ok(ProximaValue::Float64(f64::NAN))),
        "an explicit NaN value is stored"
    );
    assert_eq!(
        state(int_of_float(L::String("inf".into()))),
        state(Ok(ProximaValue::Float64(f64::INFINITY)))
    );
    assert_eq!(
        state(int_of_float(L::String("Infinity".into()))),
        state(Ok(ProximaValue::Float64(f64::INFINITY)))
    );
    assert!(
        state(int_of_float(L::String("1e400".into()))).starts_with("22003: "),
        "text that overflows to infinity is 22003"
    );

    // REAL: a finite value it cannot hold — too large or too small to stay
    // representable — is 22003, as PostgreSQL 19 answers for `1e300` and
    // `1e-50` alike, never `inf` or `0`.
    for literal in [
        L::Float(1e300),
        L::Float(-1e300),
        L::Float(1e-50),
        L::Float(1e-46),
        L::Float(-1e-50),
        L::Float(1e-300),
        L::String("1e300".into()),
    ] {
        assert!(
            state(real(literal.clone())).starts_with("22003: "),
            "{literal:?}"
        );
    }
    // A REAL literal is parsed f32-first: within 1 ulp of the f32 overflow
    // threshold PostgreSQL stores FLT_MAX, and only past it refuses.
    assert_eq!(
        state(real(L::NumericText("3.4028235677973366e38".into()))),
        state(Ok(ProximaValue::Float32(f32::MAX)))
    );
    assert_eq!(
        state(real(L::NumericText("3.4028235677973365e38".into()))),
        state(Ok(ProximaValue::Float32(f32::MAX)))
    );
    assert!(
        state(real(L::NumericText("3.4028235677973367e38".into()))).starts_with("22003: "),
        "past the f32 threshold"
    );
    assert!(state(real(L::NumericText("1e-50".into()))).starts_with("22003: "));
    assert_eq!(
        state(real(L::Float(1.5))),
        state(Ok(ProximaValue::Float32(1.5)))
    );
    assert_eq!(
        state(real(L::String(" 2.5 ".into()))),
        state(Ok(ProximaValue::Float32(2.5)))
    );
    assert_eq!(
        state(real(L::Float(0.0))),
        state(Ok(ProximaValue::Float32(0.0)))
    );
    assert!(state(real(L::String("abc".into()))).starts_with("22P02: "));

    // Zero with an exponent is zero, whatever the exponent: into REAL and
    // BIGINT alike (the exponent's digits used to be read as an underflow,
    // and the shift as a magnitude past i128).
    for literal in ["0e1", "0e10", "0e50", "0e-50", "0.0e10", "0e-400"] {
        assert_eq!(
            state(real(L::NumericText(literal.into()))),
            state(Ok(ProximaValue::Float32(0.0))),
            "{literal} into REAL"
        );
    }
    for literal in ["0e101", "0e200", "0e+200", "0.0e150", "-0e200"] {
        assert_eq!(
            state(int(L::NumericText(literal.into()), ProximaType::Int64)),
            "ok: Int64(0)",
            "{literal} into BIGINT"
        );
    }
    // DOUBLE PRECISION: a value that underflows to zero is 22003 — as a
    // NUMERIC literal and as text — while the smallest subnormal is stored.
    for literal in [
        L::NumericText("1e-400".into()),
        L::NumericText("2.47e-324".into()),
        L::String("1e-400".into()),
    ] {
        assert!(
            state(int_of_float(literal.clone())).starts_with("22003: "),
            "{literal:?} into DOUBLE PRECISION"
        );
    }
    assert_eq!(
        state(int_of_float(L::NumericText("5e-324".into()))),
        state(Ok(ProximaValue::Float64(5e-324)))
    );
    assert_eq!(
        state(int_of_float(L::NumericText("1e-320".into()))),
        state(Ok(ProximaValue::Float64(1e-320)))
    );
}

/// A NUMERIC token assigned to TEXT is rendered by the numeric output
/// function — plain decimal notation, no exponent (`1e3` is `1000`, `5e-1` is
/// `0.5`, `0e1` is `0`), keeping the token's fractional scale (`2.50` stays
/// `2.50`); it used to store the token verbatim. A token the function does
/// not read (not a number, a hostile exponent) is left to the caller.
#[test]
fn numeric_text_into_text_is_rendered_by_the_output_function() {
    for (token, expected) in [
        ("1e3", "1000"),
        ("5e-1", "0.5"),
        ("0e1", "0"),
        ("2.5e2", "250"),
        ("1E2", "100"),
        ("0.5e1", "5"),
        (".0e5", "0"),
        ("0e200", "0"),
        ("2.50", "2.50"),
        ("7.0", "7.0"),
        ("-1e3", "-1000"),
        ("+2.5e-1", "0.25"),
        (".5", "0.5"),
        ("1.", "1"),
        ("100", "100"),
        // Zero at the token's scale, without a sign; leading zeros unprinted.
        ("0.0", "0.0"),
        ("0.00", "0.00"),
        ("-0.0", "0.0"),
        (".00e5", "0"),
        ("05e-3", "0.005"),
        ("05e1", "50"),
        ("00.50e0", "0.50"),
        ("1.0e2", "100"),
        ("0.10", "0.10"),
        ("123.4500", "123.4500"),
        ("2.50e1", "25.0"),
    ] {
        assert_eq!(
            DmlService::numeric_output_text(token).as_deref(),
            Some(expected),
            "{token}"
        );
    }
    for token in [
        "x",
        "1e",
        "1e+",
        "1e1x",
        "1.2.3",
        "1e999999999",
        "",
        "-",
        "1e-999999999",
    ] {
        assert_eq!(DmlService::numeric_output_text(token), None, "{token:?}");
    }
}

/// A NUMERIC literal beyond PostgreSQL's numeric format is refused as its
/// input refuses it (22003 `value overflows numeric format`), never read as
/// a value: an exponent of 2^30 or more in magnitude (`0e10000000000` was
/// stored as 0), a display scale past 16383 digits, or a nonzero value with
/// more than 131072 integer digits. Zero with any exponent the format holds
/// is zero, and `0.1e131072` / `0.01e131073` are `1e131071`.
#[test]
fn numeric_literal_beyond_the_numeric_format_is_an_overflow() {
    for token in [
        "0e10000000000",
        "0e1073741824",
        "1e1073741824",
        "1e10000000000",
        "0e99999999999999999999",
        "0e-16384",
        "1e-16384",
        "1.0e-16383",
        "10e-16384",
        "0.0e-16383",
        "1e131072",
        "10e131071",
        "0.1e131073",
        "1e+131072",
        "-1e131072",
        "0e-200000",
    ] {
        assert!(DmlService::numeric_literal_overflows(token), "{token}");
    }
    for token in [
        "0",
        "1",
        "-1",
        "1.5",
        "1e3",
        "1e400",
        "1e-400",
        "0e200",
        "0e1000000000",
        "0e1073741823",
        "0e131072",
        "0e131073",
        "0.0e131073",
        "1e131071",
        "0.1e131072",
        "0.01e131073",
        "0.001e131074",
        "0.0001e131075",
        "0e-16383",
        "1e-16383",
        "1.0e-16382",
        "123456789012345678901234567890e131042",
        "2147483647",
        "9223372036854775808",
    ] {
        assert!(!DmlService::numeric_literal_overflows(token), "{token}");
    }
    let error = DmlService::numeric_format_overflow();
    let violation =
        proximadb_catalog::relational::find_relational_constraint_violation(&error).expect("typed");
    assert_eq!(violation.sqlstate(), "22003");
    assert_eq!(violation.message, "value overflows numeric format");
}

/// LIKE is defined for text only: a LIKE on a column of any other type has
/// no operator (42883), named for the column's type and the pattern's, on the
/// resolution every reader goes through; the legacy reader used to evaluate
/// it (`i LIKE '1'` matched, a compound `NOT LIKE NULL OR …` deleted every
/// row). A TEXT column keeps it.
#[test]
fn like_on_a_non_text_column_has_no_operator() {
    let schema = CatalogTableSchema::new("l1")
        .with_column(CatalogColumn::new(1, "i", ProximaType::Int32))
        .with_column(CatalogColumn::new(2, "r", ProximaType::Float32))
        .with_column(CatalogColumn::new(3, "d", ProximaType::Float64))
        .with_column(CatalogColumn::new(4, "t", ProximaType::String))
        .with_column(CatalogColumn::new(5, "dt", ProximaType::Date))
        .with_column(CatalogColumn::new(6, "b", ProximaType::Int64))
        .with_column(CatalogColumn::new(
            7,
            "n",
            ProximaType::Decimal {
                precision: 38,
                scale: 9,
            },
        ));
    let like = |column: &str, negated: bool| RelationalSelectPredicateInput {
        column_name: column.to_string(),
        condition: RelationalSelectPredicateCondition::Like {
            pattern: LikeMatcher::new("%").expect("pattern"),
            negated,
        },
    };
    for (column, negated, message) in [
        ("i", false, "operator does not exist: integer ~~ unknown"),
        ("i", true, "operator does not exist: integer !~~ unknown"),
        ("r", false, "operator does not exist: real ~~ unknown"),
        (
            "d",
            false,
            "operator does not exist: double precision ~~ unknown",
        ),
        ("dt", true, "operator does not exist: date !~~ unknown"),
        ("b", false, "operator does not exist: bigint ~~ unknown"),
        ("n", false, "operator does not exist: numeric ~~ unknown"),
    ] {
        let error = DmlService::resolve_select_predicates(&schema, &[like(column, negated)])
            .expect_err("no operator");
        let violation = proximadb_catalog::relational::find_relational_constraint_violation(&error)
            .unwrap_or_else(|| panic!("{column}: {error:#}"));
        assert_eq!(violation.sqlstate(), "42883", "{column}");
        assert_eq!(violation.message, message, "{column}");
    }
    assert!(DmlService::resolve_select_predicates(&schema, &[like("t", false)]).is_ok());
}

/// End to end through the DML service: INSERT, UPDATE and ON CONFLICT DO
/// UPDATE refuse a value outside the column's type with 22003 and leave the
/// table as it was; a WHERE that compares with NULL matches no row (it used to
/// fail "Cannot convert NULL to string"); constant integer arithmetic in a
/// WHERE is evaluated.
#[tokio::test]
async fn writes_refuse_out_of_range_values_and_where_handles_null_and_arithmetic() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (dml, parser) = native_table_fixture(
        &temp_dir,
        "CREATE TABLE bt (id INT NOT NULL, s SMALLINT, r REAL, fl INT, PRIMARY KEY (id));",
    )
    .await;
    for i in 1..=10 {
        run_dml(
            &dml,
            &parser,
            &format!("INSERT INTO bt (id, fl) VALUES ({i}, {i});"),
        )
        .await
        .expect("seed");
    }

    for sql in [
        "INSERT INTO bt (id) VALUES (3000000000);",
        "INSERT INTO bt (id) VALUES ('3000000000');",
        "INSERT INTO bt (id, s) VALUES (11, 40000);",
        "INSERT INTO bt (id, r) VALUES (12, 1e300);",
        "UPDATE bt SET fl = 3000000000 WHERE id = 1;",
        "UPDATE bt SET s = '40000' WHERE id = 1;",
        "INSERT INTO bt (id) VALUES (1) ON CONFLICT (id) DO UPDATE SET fl = 3000000000;",
        "INSERT INTO bt (id) VALUES (1) ON CONFLICT (id) DO UPDATE SET s = '40000';",
        "INSERT INTO bt (id) VALUES (1) ON CONFLICT (id) DO UPDATE SET r = 1e300;",
    ] {
        let error = run_dml(&dml, &parser, sql).await.expect_err(sql);
        assert_eq!(dml3_sqlstate(&error), "22003", "{sql}: {error}");
    }
    run_dml(
        &dml,
        &parser,
        "INSERT INTO bt (id, fl) VALUES (' 13 ', 2.5);",
    )
    .await
    .expect("white space around integer text, and a fraction to round");

    async fn ids(
        dml: &DmlService,
        parser: &crate::query::sql_frontend::SqlFrontendParser,
        sql: &str,
    ) -> Vec<i64> {
        let mut ids: Vec<i64> = rows_matching(dml, parser, "bt", &["id", "fl"], sql)
            .await
            .iter()
            .map(|row| match (&row[0], &row[1]) {
                (ProximaValue::Int32(id), ProximaValue::Int32(fl)) => {
                    // No row was wrapped by a refused write.
                    assert!((1..=10).contains(fl) || *id == 13, "row {row:?}");
                    i64::from(*id)
                }
                other => panic!("{sql}: row {other:?}"),
            })
            .collect();
        ids.sort_unstable();
        ids
    }
    let all: Vec<i64> = (1..=10).chain([13]).collect();
    assert_eq!(
        ids(&dml, &parser, "SELECT id, fl FROM bt WHERE id > 0").await,
        all
    );
    assert_eq!(
        ids(
            &dml,
            &parser,
            "SELECT id, fl FROM bt WHERE id = 13 AND fl = 3"
        )
        .await,
        vec![13]
    );
    for (sql, expected) in [
        (
            "SELECT id, fl FROM bt WHERE fl > 0 - -5",
            vec![6, 7, 8, 9, 10],
        ),
        (
            "SELECT id, fl FROM bt WHERE fl > 0 - '-5'",
            vec![6, 7, 8, 9, 10],
        ),
        (
            "SELECT id, fl FROM bt WHERE fl >= 2 * 4 - 1",
            vec![7, 8, 9, 10],
        ),
        ("SELECT id, fl FROM bt WHERE id = NULL", vec![]),
        ("SELECT id, fl FROM bt WHERE id <> NULL", vec![]),
        ("SELECT id, fl FROM bt WHERE id = NULL OR id = 2", vec![2]),
        ("SELECT id, fl FROM bt WHERE id IN (2, NULL)", vec![2]),
        ("SELECT id, fl FROM bt WHERE id NOT IN (2, NULL)", vec![]),
        ("SELECT id, fl FROM bt WHERE id BETWEEN NULL AND 5", vec![]),
        (
            "SELECT id, fl FROM bt WHERE id NOT BETWEEN NULL AND 5",
            vec![6, 7, 8, 9, 10, 13],
        ),
        (
            "SELECT id, fl FROM bt WHERE id NOT BETWEEN 5 AND NULL",
            vec![1, 2, 3, 4],
        ),
    ] {
        assert_eq!(ids(&dml, &parser, sql).await, expected, "{sql}");
    }
    // Decimal arithmetic folds as NUMERIC (3), and an operand that is no
    // number is refused, not compared as text.
    assert!(
        parser
            .parse_select_where_clause("SELECT id FROM bt WHERE fl > 1.5 * 2")
            .unwrap()
            .is_some()
    );
    assert!(
        parser
            .parse_select_where_clause("SELECT id FROM bt WHERE fl > 1.5 * 'x'")
            .is_err()
    );
    // UPDATE and DELETE with a NULL comparison touch no row.
    let update = run_dml(&dml, &parser, "UPDATE bt SET fl = 0 WHERE id = NULL;")
        .await
        .expect("update");
    assert_eq!(update.rows_affected, 0);
    let delete = run_dml(&dml, &parser, "DELETE FROM bt WHERE fl = NULL;")
        .await
        .expect("delete");
    assert_eq!(delete.rows_affected, 0);
    assert_eq!(
        ids(&dml, &parser, "SELECT id, fl FROM bt WHERE id > 0").await,
        all
    );
}

/// The rows of `table`, projected to `columns`, whose WHERE — parsed from
/// `sql` — the record reader matches.
async fn rows_matching(
    dml: &DmlService,
    parser: &crate::query::sql_frontend::SqlFrontendParser,
    table: &str,
    columns: &[&str],
    sql: &str,
) -> Vec<Vec<ProximaValue>> {
    let where_clause = parser
        .parse_select_where_clause(sql)
        .unwrap_or_else(|e| panic!("parse {sql}: {e}"));
    dml.select_table_records_with_projection_where(
        table,
        &columns.iter().map(|c| c.to_string()).collect::<Vec<_>>(),
        None,
        where_clause.as_ref(),
        None,
    )
    .await
    .unwrap_or_else(|e| panic!("{sql}: {e}"))
    .rows
}

/// The ids of the rows whose WHERE the record reader matches, in id order.
async fn ids_matching(
    dml: &DmlService,
    parser: &crate::query::sql_frontend::SqlFrontendParser,
    table: &str,
    sql: &str,
) -> Vec<i64> {
    let mut ids: Vec<i64> = rows_matching(dml, parser, table, &["id"], sql)
        .await
        .iter()
        .map(|row| match &row[0] {
            ProximaValue::Int32(id) => i64::from(*id),
            other => panic!("{sql}: {other:?}"),
        })
        .collect();
    ids.sort_unstable();
    ids
}

/// Parse `sql` as one DML statement and run it against the fixture's service.
async fn run_dml(
    dml: &DmlService,
    parser: &crate::query::sql_frontend::SqlFrontendParser,
    sql: &str,
) -> Result<DmlResult> {
    let statement = parser
        .parse_dml(sql)
        .unwrap_or_else(|e| panic!("parse {sql}: {e}"))
        .unwrap_or_else(|| panic!("{sql} is DML"));
    dml.execute(statement).await
}

/// In a TEXT column the empty string is a value and only NULL is unknown:
/// `txt <> 'a'` and `NOT IN ('z')` answer the empty rows, `txt = ''` answers
/// exactly them, `IS NULL` never does, and a NULL LIKE pattern answers
/// nothing. (The empty string used to reach every guard as the NULL marker.)
#[tokio::test]
async fn empty_text_is_a_value_and_only_null_is_unknown_in_predicates() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (dml, parser) = native_table_fixture(
        &temp_dir,
        "CREATE TABLE tt (id INT NOT NULL, txt TEXT, PRIMARY KEY (id));",
    )
    .await;
    for (id, txt) in [
        (1, "'a'"),
        (2, "''"),
        (3, "NULL"),
        (4, "'b'"),
        (5, "''"),
        (6, "'ab'"),
        (7, "NULL"),
    ] {
        run_dml(
            &dml,
            &parser,
            &format!("INSERT INTO tt (id, txt) VALUES ({id}, {txt});"),
        )
        .await
        .expect("seed");
    }
    const NON_EMPTY: &[i64] = &[1, 4, 6];
    const WITH_EMPTY: &[i64] = &[1, 2, 4, 5, 6];
    const EMPTY: &[i64] = &[2, 5];
    for (predicate, expected) in [
        ("txt <> 'a'", &[2, 4, 5, 6][..]),
        ("txt != 'a'", &[2, 4, 5, 6][..]),
        ("txt NOT IN ('a')", &[2, 4, 5, 6][..]),
        ("txt NOT IN ('z')", WITH_EMPTY),
        ("txt NOT IN ('')", NON_EMPTY),
        ("txt LIKE '%'", WITH_EMPTY),
        ("txt NOT LIKE 'z%'", WITH_EMPTY),
        ("txt LIKE ''", EMPTY),
        ("txt NOT LIKE ''", NON_EMPTY),
        ("txt NOT BETWEEN 'x' AND 'z'", WITH_EMPTY),
        ("txt BETWEEN '' AND 'b'", WITH_EMPTY),
        ("txt = ''", EMPTY),
        ("txt IN ('')", EMPTY),
        ("txt LIKE NULL", &[][..]),
        ("txt NOT LIKE NULL", &[][..]),
        ("txt IS NULL", &[3, 7][..]),
        ("txt IS NOT NULL", WITH_EMPTY),
    ] {
        assert_eq!(
            ids_matching(
                &dml,
                &parser,
                "tt",
                &format!("SELECT id FROM tt WHERE {predicate}")
            )
            .await,
            expected,
            "{predicate}"
        );
    }
    // The same predicates in an UPDATE's and a DELETE's WHERE.
    let update = run_dml(&dml, &parser, "UPDATE tt SET txt = 'u' WHERE txt = '';")
        .await
        .expect("update");
    assert_eq!(update.rows_affected, 2);
    assert_eq!(
        ids_matching(&dml, &parser, "tt", "SELECT id FROM tt WHERE txt = 'u'").await,
        vec![2, 5]
    );
    let delete = run_dml(
        &dml,
        &parser,
        "DELETE FROM tt WHERE txt <> 'u' AND txt IS NOT NULL;",
    )
    .await
    .expect("delete");
    assert_eq!(delete.rows_affected, 3);
    assert_eq!(
        ids_matching(
            &dml,
            &parser,
            "tt",
            "SELECT id FROM tt WHERE txt IS NOT NULL"
        )
        .await,
        vec![2, 5]
    );
    for sql in [
        "DELETE FROM tt WHERE txt NOT LIKE NULL;",
        "DELETE FROM tt WHERE txt LIKE NULL;",
    ] {
        let delete = run_dml(&dml, &parser, sql).await.expect(sql);
        assert_eq!(delete.rows_affected, 0, "{sql}");
    }
}

/// The store holds no tenant for the rows REST wrote: a filter on it would skip them.
#[test]
fn the_tenant_of_a_collection_is_not_pushed_down() {
    use proximadb_catalog::table_properties::{
        COLLECTION_PROVENANCE_PROPERTY, COLLECTION_PROVENANCE_VALUE,
    };
    let table = CatalogTableSchema::new("c".to_string())
        .with_column(CatalogColumn::new(1, "tenant_id", ProximaType::String))
        .with_column(CatalogColumn::new(2, "tier", ProximaType::String));
    let mut collection = table.clone();
    collection.properties.insert(
        COLLECTION_PROVENANCE_PROPERTY.to_string(),
        COLLECTION_PROVENANCE_VALUE.to_string(),
    );
    let equals = |column: usize| {
        RelationalPredicateTree::Leaf(Box::new(RelationalSelectPredicate {
            column: table.columns[column].clone(),
            condition: RelationalSelectPredicateCondition::Comparison {
                operator: RelationalSelectPredicateOperator::Equal,
                literal: ProximaValue::String("x".to_string()),
            },
        }))
    };
    let both = || vec![equals(0), equals(1)];
    let fields = |tree: &RelationalPredicateTree, schema: &CatalogTableSchema| {
        let pushed = predicate_tree_to_filter_expression(tree, schema);
        let text = format!("{pushed:?}");
        ["tenant_id", "tier"].map(|name| text.contains(name))
    };
    let (and, or) = (
        RelationalPredicateTree::And(both()),
        RelationalPredicateTree::Or(both()),
    );
    assert_eq!(fields(&and, &table), [true, true]);
    assert_eq!(fields(&or, &table), [true, true]);
    assert_eq!(fields(&and, &collection), [false, true]);
    assert_eq!(fields(&or, &collection), [false, false]);
}

/// A key or an index is probed by the one text its value is stored as, and by
/// nothing where equal values are stored in several texts: a probe that misses
/// one of them loses the row, and a lookup that is not probed is a full scan.
#[test]
fn a_literal_probes_a_key_only_by_its_one_stored_text() {
    let decimal = ProximaType::Decimal {
        precision: 10,
        scale: 2,
    };
    let number = |text: &str| SqlValueLiteral::NumericText(text.to_string());
    let text = |text: &str| SqlValueLiteral::String(text.to_string());
    let upper = "A0EEBC99-9C0B-4EF8-BB6D-6BB9BD380A11";
    for (data_type, literal, probe) in [
        (ProximaType::Int64, number("7"), Some("7")),
        (ProximaType::Int64, SqlValueLiteral::Integer(7), Some("7")),
        (ProximaType::Int64, text(" 007 "), Some("7")),
        (ProximaType::Int64, number("7.5"), None),
        (decimal.clone(), number("3"), None),
        (decimal.clone(), SqlValueLiteral::Integer(3), None),
        (decimal, text("3.00"), None),
        (ProximaType::Float64, number("3"), None),
        (ProximaType::Date, text("2026-01-15"), None),
        (ProximaType::String, text("007"), Some("007")),
        (
            ProximaType::Uuid,
            text(upper),
            Some("a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11"),
        ),
        // No probe: the predicate tree refuses these before any row is read.
        (ProximaType::Int64, text("seven"), None),
        (ProximaType::Uuid, text("nope"), None),
        (ProximaType::String, number("7"), None),
    ] {
        let column = CatalogColumn::new(1, "k", data_type);
        let probed = DmlService::probe_values(&column, std::slice::from_ref(&literal));
        assert_eq!(
            probed
                .as_deref()
                .and_then(<[_]>::first)
                .and_then(DmlService::key_text)
                .as_deref(),
            probe,
            "{:?} = {literal:?}",
            column.data_type
        );
    }
}

/// The rows are durable when a live delete is published, so nothing that goes
/// wrong in the publication may reach the commit.
#[tokio::test]
async fn a_failed_or_panicking_publication_does_not_reach_the_commit() {
    let settle = |outcome: Option<bool>| {
        DmlService::settle_live_delete_publication("t", async move {
            match outcome.expect("a panic in the publisher") {
                true => Ok(()),
                false => Err(anyhow!("refused")),
            }
        })
    };
    assert!(settle(Some(true)).await);
    assert!(!settle(Some(false)).await);
    assert!(!settle(None).await);
}

/// NULL is one rule for a column of any type: the row takes it, or is refused
/// with 23502 when the column is NOT NULL (TD-JSONNULL-1: a JSON column stored
/// the value `null`).
#[test]
fn null_is_stored_or_refused_alike_for_every_column_type() {
    use proximadb_data_model::TimeUnit::Millisecond;
    let types = [
        ProximaType::Boolean,
        ProximaType::Int8,
        ProximaType::Int16,
        ProximaType::Int32,
        ProximaType::Int64,
        ProximaType::Float32,
        ProximaType::Float64,
        ProximaType::Decimal {
            precision: 10,
            scale: 2,
        },
        ProximaType::String,
        ProximaType::Symbol,
        ProximaType::Binary,
        ProximaType::Date,
        ProximaType::Time(Millisecond),
        ProximaType::Timestamp(Millisecond),
        ProximaType::TimestampTz(Millisecond),
        ProximaType::Uuid,
        ProximaType::Json,
        ProximaType::Jsonb,
        ProximaType::Array(Box::new(ProximaType::Int32)),
        ProximaType::DenseVector {
            element: proximadb_data_model::VectorElement::Float32,
            dim: 2,
        },
    ];
    for data_type in types {
        for nullable in [true, false] {
            let schema = CatalogTableSchema::new("t")
                .with_column(CatalogColumn::new(1, "c", data_type.clone()).nullable(nullable));
            let value = DmlService::literal_to_proxima_value_for_column(
                "c",
                &SqlValueLiteral::Null,
                &schema,
            )
            .expect("NULL converts");
            assert_eq!(value, ProximaValue::Null, "{data_type:?}");
            let row = std::collections::HashMap::from([("c".to_string(), value)]);
            let stored = CatalogRow::validate(&schema, row, &RelationalWriteProfile::oltp());
            if nullable {
                stored.expect("a nullable column takes NULL");
            } else {
                let error = stored.expect_err("NOT NULL");
                assert_eq!(
                    proximadb_catalog::relational::find_relational_constraint_violation(&error)
                        .map(|violation| violation.sqlstate()),
                    Some("23502"),
                    "{data_type:?}: {error}"
                );
            }
        }
    }
}

/// A DELETE of a caller without a tenant is the default tenant's: its cascade looks for
/// children among that tenant's tables alone.
#[tokio::test]
async fn a_delete_without_a_tenant_finds_no_child_of_another_tenant() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (manager, ddl) = catalog_with_default_namespace(temp_dir.path()).await;
    let parser = crate::query::sql_frontend::SqlFrontendParser::new();
    let parsed = |sql: &str| parser.parse_ddl(sql).expect("parse").expect("ddl");
    // Declared before acme has a `parent`, so the reference is kept by name.
    let child = "CREATE TABLE child (id INT PRIMARY KEY, p INT, \
                 FOREIGN KEY (p) REFERENCES parent(id) ON DELETE CASCADE)";
    ddl.execute_scoped(parsed(child), Some("acme"))
        .await
        .expect("child");
    ddl.execute(parsed("CREATE TABLE parent (id INT PRIMARY KEY)"))
        .await
        .expect("parent");
    let dml = dml_over(&manager, Arc::new(ExplainOnlyRecordStore));
    let locked = dml
        .transaction_op_lock_set(&[("parent".to_string(), None, TxnLockScope::DeleteCascade)])
        .await
        .expect("lock set");
    let names: Vec<_> = locked.iter().map(|id| id.name.as_str()).collect();
    assert_eq!(names, ["parent"]);
}

/// Only a table the caller cannot see is absent; a name or tenant the catalog cannot
/// read is an error, for the statement's target and for the DDL lock alike.
#[tokio::test]
async fn a_catalog_that_cannot_be_read_does_not_say_a_table_is_absent() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let manager = Arc::new(CatalogManager::new());
    manager
        .create_native_catalog("native", temp.path().to_string_lossy().as_ref())
        .await?;
    let dml = wal_dml(&manager, &temp.path().join("wal")).await;
    assert!(!dml.table_visible_for_tenant("nosuch", Some("acme")).await?);
    // A table that is not there is no error: the statement itself reports it.
    assert!(dml.lock_table_for_ddl("nosuch", None).await.is_ok());
    let reserved = crate::storage::tenant::context::TenantContext::for_tenant_id("_operator");
    assert!(dml.lock_table_for_ddl("t", Some(&reserved)).await.is_err());
    assert!(
        dml.table_visible_for_tenant("t", Some("_operator"))
            .await
            .is_err()
    );
    Ok(())
}
