//! TD-135 — relational WRITES (DDL + DML) over gRPC SQL are tenant-isolated, e2e.
//!
//! Companion to `grpc_td121_relational_tenant_isolation_e2e` (which proved reads).
//! Here every statement — `CREATE TABLE`, `INSERT`, `DELETE`, `SELECT` — is driven
//! over the gRPC `ProximaRecordService.ExecuteQuery` RPC with the tenant carried in
//! the `x-tenant-id` metadata. Two tenants create the SAME table name and INSERT the
//! SAME primary key; each must see only its own rows, and a DELETE by one tenant must
//! not affect the other — i.e. writes route through the tenant-scoped DDL/DML seams
//! (TD-064 partition scope), not a shared/default partition.

use proximadb::proto::proximadb_v2::V2QueryRequest;
use proximadb::proto::proximadb_v2::proxima_record_service_client::ProximaRecordServiceClient;

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::TestPgServer;

/// Run a SQL statement over gRPC `ExecuteQuery` as `tenant`; returns the response.
async fn grpc_exec(
    grpc_port: u16,
    tenant: &str,
    query: &str,
) -> Result<proximadb::proto::proximadb_v2::V2QueryResponse, tonic::Status> {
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
    client.execute_query(request).await.map(|r| r.into_inner())
}

/// Number of rows returned by a SELECT over gRPC as `tenant`.
async fn grpc_select_count(grpc_port: u16, tenant: &str, query: &str) -> u64 {
    grpc_exec(grpc_port, tenant, query)
        .await
        .expect("gRPC SELECT")
        .rows
        .len() as u64
}

#[tokio::test]
async fn grpc_relational_writes_are_tenant_isolated() {
    let server = TestPgServer::start().await.expect("server start");
    let g = server.grpc_port;
    let table = format!("orders_{g}");
    let ddl = format!("CREATE TABLE {table} (id TEXT NOT NULL, note TEXT, PRIMARY KEY (id))");

    // DDL over gRPC, per tenant (same table name in each tenant's catalog).
    grpc_exec(g, "acme", &ddl).await.expect("acme CREATE TABLE");
    grpc_exec(g, "globex", &ddl)
        .await
        .expect("globex CREATE TABLE");

    // DML over gRPC: same PK '1' in both tenants must coexist independently.
    grpc_exec(
        g,
        "acme",
        &format!("INSERT INTO {table} (id, note) VALUES ('1','acme-one'),('2','acme-two')"),
    )
    .await
    .expect("acme INSERT");
    grpc_exec(
        g,
        "globex",
        &format!("INSERT INTO {table} (id, note) VALUES ('1','globex-one')"),
    )
    .await
    .expect("globex INSERT (same PK as acme, different tenant)");

    // Reads over gRPC are tenant-scoped: each sees only its own rows.
    assert_eq!(
        grpc_select_count(g, "acme", &format!("SELECT id FROM {table}")).await,
        2,
        "acme must see only its own 2 rows"
    );
    assert_eq!(
        grpc_select_count(g, "globex", &format!("SELECT id FROM {table}")).await,
        1,
        "globex must see only its own 1 row"
    );

    // DELETE over gRPC is tenant-scoped: acme deletes its '2'; globex is untouched.
    grpc_exec(g, "acme", &format!("DELETE FROM {table} WHERE id = '2'"))
        .await
        .expect("acme DELETE");
    assert_eq!(
        grpc_select_count(g, "acme", &format!("SELECT id FROM {table}")).await,
        1,
        "acme now has 1 row after deleting id='2'"
    );
    assert_eq!(
        grpc_select_count(g, "globex", &format!("SELECT id FROM {table}")).await,
        1,
        "globex still has its 1 row — acme's DELETE did not cross tenants"
    );

    // Same PK '1' resolves to each tenant's OWN row (no cross-tenant bleed).
    let acme_note = grpc_exec(
        g,
        "acme",
        &format!("SELECT note FROM {table} WHERE id = '1'"),
    )
    .await
    .expect("acme point read");
    let globex_note = grpc_exec(
        g,
        "globex",
        &format!("SELECT note FROM {table} WHERE id = '1'"),
    )
    .await
    .expect("globex point read");
    assert_eq!(acme_note.rows.len(), 1);
    assert_eq!(globex_note.rows.len(), 1);
}
