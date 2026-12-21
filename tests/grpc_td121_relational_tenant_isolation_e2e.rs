//! TD-121 — relational SQL over gRPC is tenant-isolated, end-to-end.
//!
//! Companion to `pgwire_td064_write_tenant_isolation_e2e`. Two tenants create
//! the SAME table name with different rows via pgwire (tenant = startup
//! `database`). Then the gRPC `ProximaRecordService.ExecuteQuery` RPC runs
//! RELATIONAL SQL (`SELECT … FROM <table>`, `COUNT(*)`) carrying the tenant in
//! the `x-tenant-id` metadata. The reads must:
//!   1. actually execute (previously gRPC SQL returned "Relational execution not
//!      yet supported"), and
//!   2. return ONLY the calling tenant's rows — the same TD-064 partition scope
//!      pgwire enforces, now reached through the shared relational pipeline.

use proximadb::proto::proximadb_v2::V2QueryRequest;
use proximadb::proto::proximadb_v2::proxima_record_service_client::ProximaRecordServiceClient;

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::TestPgServer;

fn conn_string_for(server: &TestPgServer, database: &str) -> String {
    format!(
        "host=127.0.0.1 port={} user=postgres dbname={} sslmode=disable",
        server.pg_port, database
    )
}

/// Connect a pgwire client scoped to `database` (= tenant) and run a statement.
async fn pg_run(server: &TestPgServer, database: &str, sql: &str) {
    let (client, connection) =
        tokio_postgres::connect(&conn_string_for(&server, database), tokio_postgres::NoTls)
            .await
            .expect("tokio-postgres connect");
    tokio::spawn(async move {
        let _ = connection.await;
    });
    client.simple_query(sql).await.expect("pgwire statement");
}

/// Run a relational SELECT over gRPC `ExecuteQuery` as `tenant` and return the
/// number of rows returned.
async fn grpc_select_row_count(grpc_port: u16, tenant: &str, query: &str) -> u64 {
    let mut client = ProximaRecordServiceClient::connect(format!("http://127.0.0.1:{grpc_port}"))
        .await
        .expect("gRPC connect");
    let mut request = tonic::Request::new(V2QueryRequest {
        query: query.to_string(),
        collection_id: String::new(),
        limit: None,
        offset: None,
    });
    request
        .metadata_mut()
        .insert("x-tenant-id", tenant.parse().expect("tenant metadata"));
    let response = client
        .execute_query(request)
        .await
        .expect("gRPC ExecuteQuery")
        .into_inner();
    response.rows.len() as u64
}

#[tokio::test]
async fn grpc_relational_select_is_tenant_isolated() {
    let server = TestPgServer::start().await.expect("server start");
    let table = format!("orders_{}", server.pg_port);
    let ddl = format!("CREATE TABLE {table} (id TEXT NOT NULL, note TEXT, PRIMARY KEY (id));");

    // Tenant acme: two rows. Tenant globex: one row (SAME table name + PK '1').
    pg_run(&server, "acme", &ddl).await;
    pg_run(
        &server,
        "acme",
        &format!("INSERT INTO {table} (id, note) VALUES ('1','acme-one'),('2','acme-two');"),
    )
    .await;
    pg_run(&server, "globex", &ddl).await;
    pg_run(
        &server,
        "globex",
        &format!("INSERT INTO {table} (id, note) VALUES ('1','globex-one');"),
    )
    .await;

    // Full scan over gRPC relational SQL is tenant-scoped: acme sees its 2 rows,
    // globex sees its 1 row — proving the SELECT executes (no "Relational
    // execution not yet supported") AND honors the calling tenant (TD-064).
    let acme_rows =
        grpc_select_row_count(server.grpc_port, "acme", &format!("SELECT id FROM {table}")).await;
    let globex_rows = grpc_select_row_count(
        server.grpc_port,
        "globex",
        &format!("SELECT id FROM {table}"),
    )
    .await;
    assert_eq!(
        acme_rows, 2,
        "acme must see only its own 2 rows over gRPC SQL"
    );
    assert_eq!(
        globex_rows, 1,
        "globex must see only its own 1 row over gRPC SQL"
    );

    // Aggregate (engages the relational engine) is likewise tenant-scoped and
    // returns one COUNT row per call.
    let acme_count = grpc_select_row_count(
        server.grpc_port,
        "acme",
        &format!("SELECT COUNT(*) AS c FROM {table}"),
    )
    .await;
    assert_eq!(acme_count, 1, "COUNT(*) returns a single aggregate row");
}
