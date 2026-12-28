//! # Multi-Model End-to-End Integration Tests
//!
//! 1. The store type of a `CREATE TABLE`, by its `USING` clause and columns
//! 2. SQL lowering of each store type → model-specific `SqlPlan`

use proximadb::query::multimodel_executor::{SqlPlan, lower_sql_to_plan};
use proximadb::query::multimodel_router::{DataModel, detect_store_type_from_create};

// =============================================================================
// 1. DATA MODEL DETECTION — CREATE TABLE (all 7 models)
// =============================================================================

#[test]
fn test_create_routes_to_vector() {
    let sql = "CREATE TABLE embeddings (id TEXT, vec VECTOR(384))";
    assert_eq!(detect_store_type_from_create(sql), DataModel::Vector);
}

#[test]
fn test_create_routes_to_document_using_clause() {
    let sql = "CREATE TABLE products (id TEXT, data JSONB) USING DOCUMENT";
    assert_eq!(detect_store_type_from_create(sql), DataModel::Document);
}

#[test]
fn test_create_routes_to_document_jsonb_inference() {
    let sql = "CREATE TABLE products (id TEXT, payload JSONB)";
    assert_eq!(detect_store_type_from_create(sql), DataModel::Document);
}

#[test]
fn test_create_routes_to_graph() {
    let sql = "CREATE TABLE social (id TEXT, labels TEXT[]) USING GRAPH";
    assert_eq!(detect_store_type_from_create(sql), DataModel::Graph);
}

#[test]
fn test_create_routes_to_observability() {
    let sql =
        "CREATE TABLE app_logs (ts TIMESTAMP, severity TEXT, message TEXT) USING OBSERVABILITY";
    assert_eq!(detect_store_type_from_create(sql), DataModel::Observability);
}

#[test]
fn test_create_routes_to_observability_via_timeseries() {
    let sql = "CREATE TABLE sensor_data (ts TIMESTAMP, value FLOAT) USING TIMESERIES";
    assert_eq!(detect_store_type_from_create(sql), DataModel::Observability);
}

#[test]
fn test_create_routes_to_relational_default() {
    let sql = "CREATE TABLE users (id INT, name VARCHAR(255), email VARCHAR(255))";
    assert_eq!(detect_store_type_from_create(sql), DataModel::Relational);
}

#[test]
fn test_create_routes_to_vector_using_clause() {
    let sql = "CREATE TABLE vecs (id TEXT, embedding FLOAT[]) USING VECTOR";
    assert_eq!(detect_store_type_from_create(sql), DataModel::Vector);
}

// =============================================================================
// 2. SQL LOWERING — store type → plan
// =============================================================================

#[test]
fn test_e2e_vector_select_lowers_to_vector_search() {
    let sql = "SELECT * FROM embeddings ORDER BY vec <-> '[0.1]' LIMIT 10";
    let store_type = DataModel::Vector;

    let plan = lower_sql_to_plan(sql, "embeddings", store_type).unwrap();
    assert!(matches!(plan, SqlPlan::VectorSearch { collection, .. } if collection == "embeddings"));
}

#[test]
fn test_e2e_document_select_lowers_to_document_query() {
    let sql = "SELECT * FROM doc_products WHERE $.category = 'electronics'";
    let store_type = DataModel::Document;

    let plan = lower_sql_to_plan(sql, "doc_products", store_type).unwrap();
    assert!(
        matches!(plan, SqlPlan::DocumentQuery { collection, .. } if collection == "doc_products")
    );
}

#[test]
fn test_e2e_document_insert_lowers_to_document_insert() {
    let sql = "INSERT INTO doc_products (id, data) VALUES ('p1', '{\"name\": \"Widget\"}')";
    let store_type = DataModel::Document;

    let plan = lower_sql_to_plan(sql, "doc_products", store_type).unwrap();
    assert!(matches!(plan, SqlPlan::DocumentInsert { .. }));
}

#[test]
fn test_e2e_graph_node_select_lowers_to_graph_node_query() {
    let sql = "SELECT * FROM graph_social WHERE label = 'Person'";
    let store_type = DataModel::Graph;

    let plan = lower_sql_to_plan(sql, "graph_social", store_type).unwrap();
    assert!(matches!(plan, SqlPlan::GraphNodeQuery { graph, .. } if graph == "social"));
}

#[test]
fn test_e2e_graph_edge_select_lowers_to_graph_edge_query() {
    let sql = "SELECT * FROM edge_follows WHERE weight > 0.5";
    let store_type = DataModel::Graph;

    let plan = lower_sql_to_plan(sql, "edge_follows", store_type).unwrap();
    assert!(matches!(plan, SqlPlan::GraphEdgeQuery { graph, .. } if graph == "follows"));
}

#[test]
fn test_e2e_graph_insert_node() {
    let sql = "INSERT INTO graph_social (id, labels, props) VALUES ('n1', 'Person', '{}')";
    let store_type = DataModel::Graph;

    let plan = lower_sql_to_plan(sql, "graph_social", store_type).unwrap();
    assert!(matches!(plan, SqlPlan::GraphInsertNode { .. }));
}

#[test]
fn test_e2e_graph_insert_edge() {
    let sql = "INSERT INTO edge_follows (source, target, type) VALUES ('n1', 'n2', 'FOLLOWS')";
    let store_type = DataModel::Graph;

    let plan = lower_sql_to_plan(sql, "edge_follows", store_type).unwrap();
    assert!(matches!(plan, SqlPlan::GraphInsertEdge { .. }));
}

#[test]
fn test_e2e_observability_log_query() {
    let sql = "SELECT * FROM log_app WHERE severity = 'ERROR' LIMIT 100";
    let store_type = DataModel::Observability;

    let plan = lower_sql_to_plan(sql, "log_app", store_type).unwrap();
    assert!(matches!(plan, SqlPlan::LogQuery { namespace, .. } if namespace == "app"));
}

#[test]
fn test_e2e_observability_metric_query() {
    let sql = "SELECT * FROM metric_cpu WHERE host = 'prod-1'";
    let store_type = DataModel::Observability;

    let plan = lower_sql_to_plan(sql, "metric_cpu", store_type).unwrap();
    assert!(matches!(plan, SqlPlan::MetricQuery { namespace, .. } if namespace == "cpu"));
}

#[test]
fn test_e2e_observability_metric_aggregate() {
    let sql = "SELECT AVG(value) FROM metric_cpu GROUP BY host";
    let store_type = DataModel::Observability;

    let plan = lower_sql_to_plan(sql, "metric_cpu", store_type).unwrap();
    assert!(matches!(plan, SqlPlan::MetricAggregate { .. }));
}

#[test]
fn test_e2e_observability_trace_query() {
    let sql = "SELECT * FROM trace_requests WHERE service = 'api-gateway'";
    let store_type = DataModel::Observability;

    let plan = lower_sql_to_plan(sql, "trace_requests", store_type).unwrap();
    assert!(matches!(plan, SqlPlan::TraceQuery { namespace, .. } if namespace == "requests"));
}

#[test]
fn test_e2e_relational_select() {
    let sql = "SELECT name, email FROM users WHERE age > 25 ORDER BY name";
    let store_type = DataModel::Relational;

    let plan = lower_sql_to_plan(sql, "users", store_type).unwrap();
    assert!(matches!(plan, SqlPlan::RelationalQuery { table, .. } if table == "users"));
}

#[test]
fn test_e2e_relational_insert() {
    let sql = "INSERT INTO users (id, name, email) VALUES (1, 'Alice', 'alice@example.com')";
    let store_type = DataModel::Relational;

    let plan = lower_sql_to_plan(sql, "users", store_type).unwrap();
    assert!(matches!(plan, SqlPlan::RelationalInsert { table, .. } if table == "users"));
}

#[test]
fn test_e2e_relational_update() {
    let sql = "UPDATE users SET email = 'new@example.com' WHERE id = 1";
    let store_type = DataModel::Relational;

    let plan = lower_sql_to_plan(sql, "users", store_type).unwrap();
    assert!(matches!(plan, SqlPlan::RelationalUpdate { table, .. } if table == "users"));
}

#[test]
fn test_e2e_relational_delete() {
    let sql = "DELETE FROM users WHERE id = 1";
    let store_type = DataModel::Relational;

    let plan = lower_sql_to_plan(sql, "users", store_type).unwrap();
    assert!(matches!(plan, SqlPlan::RelationalDelete { table, .. } if table == "users"));
}

#[test]
fn test_e2e_relational_aggregate() {
    let sql = "SELECT department, AVG(salary) FROM employees GROUP BY department";
    let store_type = DataModel::Relational;

    let plan = lower_sql_to_plan(sql, "employees", store_type).unwrap();
    assert!(matches!(
        plan,
        SqlPlan::Aggregate {
            store_type: DataModel::Relational,
            ..
        }
    ));
}

// =============================================================================
// 3. CREATE TABLE → SQL LOWERING (DDL path)
// =============================================================================

#[test]
fn test_e2e_create_vector_table() {
    let sql = "CREATE TABLE embeddings (id TEXT, vec VECTOR(384))";
    let store_type = detect_store_type_from_create(sql);
    assert_eq!(store_type, DataModel::Vector);

    let plan = lower_sql_to_plan(sql, "embeddings", store_type).unwrap();
    assert!(matches!(
        plan,
        SqlPlan::CreateTable { store_type: DataModel::Vector, table_name, .. } if table_name == "embeddings"
    ));
}

#[test]
fn test_e2e_create_document_table() {
    let sql = "CREATE TABLE products (id TEXT, data JSONB) USING DOCUMENT";
    let store_type = detect_store_type_from_create(sql);
    assert_eq!(store_type, DataModel::Document);

    let plan = lower_sql_to_plan(sql, "products", store_type).unwrap();
    assert!(matches!(
        plan,
        SqlPlan::CreateTable {
            store_type: DataModel::Document,
            ..
        }
    ));
}

#[test]
fn test_e2e_create_graph_table() {
    let sql = "CREATE TABLE social (id TEXT) USING GRAPH";
    let store_type = detect_store_type_from_create(sql);
    assert_eq!(store_type, DataModel::Graph);

    let plan = lower_sql_to_plan(sql, "social", store_type).unwrap();
    assert!(matches!(
        plan,
        SqlPlan::CreateTable {
            store_type: DataModel::Graph,
            ..
        }
    ));
}

#[test]
fn test_e2e_create_observability_table() {
    let sql = "CREATE TABLE app_logs (ts TIMESTAMP, severity TEXT) USING OBSERVABILITY";
    let store_type = detect_store_type_from_create(sql);
    assert_eq!(store_type, DataModel::Observability);

    let plan = lower_sql_to_plan(sql, "app_logs", store_type).unwrap();
    assert!(matches!(
        plan,
        SqlPlan::CreateTable {
            store_type: DataModel::Observability,
            ..
        }
    ));
}

#[test]
fn test_e2e_create_relational_table() {
    let sql = "CREATE TABLE users (id INT PRIMARY KEY, name VARCHAR(255))";
    let store_type = detect_store_type_from_create(sql);
    assert_eq!(store_type, DataModel::Relational);

    let plan = lower_sql_to_plan(sql, "users", store_type).unwrap();
    assert!(matches!(
        plan,
        SqlPlan::CreateTable {
            store_type: DataModel::Relational,
            ..
        }
    ));
}

#[test]
fn test_e2e_drop_table() {
    let sql = "DROP TABLE users";
    let plan = lower_sql_to_plan(sql, "users", DataModel::Relational).unwrap();
    assert!(matches!(plan, SqlPlan::DropTable { table_name } if table_name == "users"));
}

// =============================================================================
// 4. TIMESERIES and EVENT model routing
// =============================================================================

#[test]
fn test_e2e_timeseries_lowers_to_vector_search() {
    // TimeSeries data is routed through the vector path (TST engine)
    let sql = "SELECT * FROM sensor_data WHERE ts > '2024-01-01'";
    let plan = lower_sql_to_plan(sql, "sensor_data", DataModel::TimeSeries).unwrap();
    assert!(matches!(plan, SqlPlan::VectorSearch { .. }));
}

#[test]
fn test_e2e_event_lowers_to_relational_query() {
    // Event data is routed through the relational path (EventLog engine)
    let sql = "SELECT * FROM audit_log WHERE action = 'login'";
    let plan = lower_sql_to_plan(sql, "audit_log", DataModel::Event).unwrap();
    assert!(matches!(plan, SqlPlan::RelationalQuery { .. }));
}

// =============================================================================
// 5. CREATE TABLE: EVERY USING CLAUSE
// =============================================================================

/// Verifies that CREATE TABLE detection covers all explicit USING clauses.
#[test]
fn test_all_using_clauses_recognized() {
    let cases = vec![
        ("CREATE TABLE t (id TEXT) USING VECTOR", DataModel::Vector),
        (
            "CREATE TABLE t (id TEXT) USING DOCUMENT",
            DataModel::Document,
        ),
        ("CREATE TABLE t (id TEXT) USING GRAPH", DataModel::Graph),
        (
            "CREATE TABLE t (id TEXT) USING OBSERVABILITY",
            DataModel::Observability,
        ),
        (
            "CREATE TABLE t (id TEXT) USING TIMESERIES",
            DataModel::Observability,
        ),
    ];

    for (sql, expected) in &cases {
        assert_eq!(
            detect_store_type_from_create(sql),
            *expected,
            "USING clause not recognized: {}",
            sql
        );
    }
}

// =============================================================================
// 6. DATA MODEL DISPLAY & SERIALIZATION
// =============================================================================

#[test]
fn test_data_model_display_all_variants() {
    assert_eq!(DataModel::Vector.to_string(), "vector");
    assert_eq!(DataModel::Document.to_string(), "document");
    assert_eq!(DataModel::Graph.to_string(), "graph");
    assert_eq!(DataModel::Observability.to_string(), "observability");
    assert_eq!(DataModel::Relational.to_string(), "relational");
    assert_eq!(DataModel::TimeSeries.to_string(), "timeseries");
    assert_eq!(DataModel::Event.to_string(), "event");
}

#[test]
fn test_data_model_serde_roundtrip() {
    let all_types = vec![
        DataModel::Vector,
        DataModel::Document,
        DataModel::Graph,
        DataModel::Observability,
        DataModel::Relational,
        DataModel::TimeSeries,
        DataModel::Event,
    ];

    for store_type in all_types {
        let json = serde_json::to_string(&store_type).unwrap();
        let deserialized: DataModel = serde_json::from_str(&json).unwrap();
        assert_eq!(
            store_type, deserialized,
            "Serde roundtrip failed for {:?}",
            store_type
        );
    }
}

// =============================================================================
// 8. TYPE ALIAS CONSISTENCY
// =============================================================================

#[test]
fn test_storage_data_model_reexport_matches_canonical_type() {
    use proximadb::storage::traits::DataModel as StorageDataModel;
    let dm: StorageDataModel = StorageDataModel::Vector;
    let canonical: DataModel = dm;
    assert_eq!(canonical, DataModel::Vector);
}

#[test]
fn test_storage_model_type_alias_matches_canonical_type() {
    use proximadb::storage::multimodel::traits::ModelType;
    let mt: ModelType = ModelType::Graph;
    let canonical: DataModel = mt;
    assert_eq!(canonical, DataModel::Graph);
}

#[test]
fn test_rbac_data_model_reexport_matches_canonical_type() {
    use proximadb::security::rbac_service::DataModel as RbacDataModel;
    let dm: RbacDataModel = RbacDataModel::Observability;
    let canonical: DataModel = dm;
    assert_eq!(canonical, DataModel::Observability);
}
