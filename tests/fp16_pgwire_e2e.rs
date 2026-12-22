//! End-to-end fp16 collection validation through the **real pgwire
//! transport** — boots an in-process ProximaDB server with a free
//! pgwire port, connects via a real `tokio-postgres` client over TCP,
//! sends `CREATE TABLE ... WITH (canonical_embedding_precision='fp16')`,
//! and verifies the catalog row reflects fp16.
//!
//! Closes the transport gap that `services::ddl::tests` exercises at
//! the DDL-service level. This test proves:
//!
//! 1. The pgwire startup + auth handshake reaches the server
//! 2. The SQL parser extracts the `WITH (canonical_embedding_precision)`
//!    table-property
//! 3. The DDL service's `build_catalog_schema` reads the property and
//!    writes it to the catalog row
//! 4. Subsequent introspection (a follow-up SELECT or REST GET) reflects
//!    the fp16 precision
//!
//! Why a separate fixture instead of extending `fp16_network_e2e.rs`:
//! the pgwire listener needs its own port-allocator + tokio-postgres
//! dev-dep + careful await ordering for the asynchronous wire-protocol
//! handshake. Keeping it in its own file keeps the REST/gRPC fixture
//! focused.

use std::time::Duration;

#[path = "common/metrics_scrape.rs"]
mod metrics_scrape;
#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::TestPgServer;

/// The shared in-process server with this file's env gate set before it boots.
async fn start_server() -> anyhow::Result<TestPgServer> {
    // SCHEMA_V2 enables the v2 WAL serializer that accepts non-fp32
    // records. For DDL-only tests this isn't strictly needed, but
    // we set it so a follow-up INSERT path (when added) doesn't
    // surprise the test with a v1 refuse-error.
    unsafe {
        std::env::set_var("PROXIMADB_EMBED_PRECISION_SCHEMA_V2", "true");
    }
    TestPgServer::start().await
}

/// Connect via a real Postgres wire-protocol client and verify that a
/// `CREATE TABLE ... WITH (canonical_embedding_precision = 'fp16')`
/// statement sent over TCP lands on the catalog with the right
/// precision. Closes the transport-level gap that the DDL-service
/// unit tests in `src/services/ddl/mod.rs` already cover at the
/// in-process API level.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pgwire_create_table_with_canonical_embedding_precision_fp16() {
    let server = start_server().await.expect("server start");

    // Connect via tokio-postgres. `connect` returns the client and a
    // future that drives the connection — spawn it onto the runtime.
    let (client, connection) = tokio_postgres::connect(&server.conn_str(), tokio_postgres::NoTls)
        .await
        .expect("tokio-postgres connect");

    tokio::spawn(async move {
        if let Err(e) = connection.await {
            eprintln!("pgwire connection error: {e}");
        }
    });

    let table_name = format!(
        "pgwire_fp16_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );

    // Send CREATE TABLE over the wire. `simple_query` runs the whole
    // statement in one round-trip (no prepare/bind/execute pipelining
    // — DDL doesn't need parameters).
    let create_sql = format!(
        "CREATE TABLE {} (id BIGINT PRIMARY KEY) WITH (canonical_embedding_precision = 'fp16')",
        table_name
    );
    client
        .simple_query(&create_sql)
        .await
        .expect("pgwire CREATE TABLE");

    // Verify via REST: the GET path reads canonical_embedding_precision
    // back from the catalog schema (manager.rs ~line 1950). The pgwire
    // path doesn't have a SQL introspection of this field today, so
    // we cross-protocol verify through REST. Both protocols hit the
    // same catalog row, so this is a meaningful end-to-end assertion
    // even though it spans two protocols on the read side.
    //
    // The pgwire DDL path materialises the catalog row in the "default"
    // namespace (services/collection/manager.rs::collection_table_identifier).
    // REST GET /api/v1/collections/<name> resolves the same identifier.
    let http_client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .no_proxy()
        .build()
        .unwrap();
    let get_url = format!("{}/api/v2/collections/{}", server.rest_url(), table_name);
    // Read as the SAME tenant the pgwire session wrote as: the startup
    // `database` (here `proximadb`) is the pgwire tenant boundary, and a REST
    // request with no header would act as the default tenant — a different
    // tenant, which reads this table as missing.
    let resp = http_client
        .get(&get_url)
        .header("X-Tenant-ID", "proximadb")
        .send()
        .await
        .expect("REST GET collection");
    let status = resp.status();
    let body: serde_json::Value = resp.json().await.unwrap_or(serde_json::Value::Null);
    assert!(
        status.is_success(),
        "REST GET after pgwire CREATE TABLE failed: status={status}, body={body}"
    );

    // v2 GET surfaces `canonical_embedding_precision` as a top-level field;
    // accept the legacy nested `collection.config` / `config` shapes too.
    let precision = body
        .get("canonical_embedding_precision")
        .or_else(|| {
            body.get("collection")
                .and_then(|c| c.get("config"))
                .or_else(|| body.get("config"))
                .and_then(|cfg| cfg.get("canonical_embedding_precision"))
        })
        .unwrap_or_else(|| {
            panic!(
                "expected response to expose canonical_embedding_precision; \
                 actual body shape: {body}"
            )
        });

    // proto-serde renders the enum as either the SCREAMING string or
    // the numeric discriminant. Fp16 = 2.
    let matches_fp16 = match precision {
        serde_json::Value::String(s) => {
            s == "EMBEDDING_PRECISION_FP16" || s == "FP16" || s == "Fp16" || s == "fp16"
        }
        serde_json::Value::Number(n) => n.as_i64() == Some(2),
        _ => false,
    };
    assert!(
        matches_fp16,
        "pgwire CREATE TABLE WITH (canonical_embedding_precision='fp16') \
         must persist as Fp16 in the catalog row; REST GET returned: {precision:?}"
    );
}

/// Embedding bytes written over pgwire are counted once, under the session's
/// tenant, on every route a vector table can take: a table with a JSON column
/// writes to the canonical record WAL, one without to the vector WAL. A
/// transaction on the first is replayed statement by statement, or, with
/// atomic commit on, appended as one group.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pgwire_inserts_are_counted_once_on_every_vector_table_route() {
    const ATOMIC_COMMIT: &str = "PROXIMADB_OLTP_ATOMIC_COMMIT";
    let server = start_server().await.expect("server start");
    // `connect` retries until the pgwire listener is up; a plain connect would
    // race it on a loaded runner.
    drop(server.connect().await.expect("pgwire listener"));
    // The database is the tenant.
    let conn_str = server.conn_str().replace("dbname=proximadb", "dbname=acme");
    let (client, connection) = tokio_postgres::connect(&conn_str, tokio_postgres::NoTls)
        .await
        .expect("pgwire connect");
    tokio::spawn(connection);
    let run = async |sql: String| {
        client
            .simple_query(&sql)
            .await
            .unwrap_or_else(|e| panic!("{sql}: {}", pg_server::db_err(&e)));
    };
    let with_json = server.unique_name("ingest_json");
    let vector_only = server.unique_name("ingest_vec");
    let insert = |id: &str| {
        format!(
            "INSERT INTO {with_json} (id, embedding, payload) \
             VALUES ('{id}', '[1,0,0,0]'::vector, '{{}}'::jsonb)"
        )
    };

    run(format!(
        "CREATE TABLE {with_json} (id VARCHAR PRIMARY KEY, embedding VECTOR(4), payload JSONB)"
    ))
    .await;
    run(insert("autocommit")).await;
    for (id, atomic) in [("replayed", "0"), ("atomic", "1")] {
        // SAFETY: set between awaited statements, with no request in flight,
        // and this file's tests run one at a time (`--test-threads=1` in CI,
        // a process each under nextest).
        unsafe { std::env::set_var(ATOMIC_COMMIT, atomic) };
        run("BEGIN".to_string()).await;
        run(insert(id)).await;
        run("COMMIT".to_string()).await;
    }
    // SAFETY: as above.
    unsafe { std::env::remove_var(ATOMIC_COMMIT) };
    run(format!(
        "CREATE TABLE {vector_only} (id VARCHAR PRIMARY KEY, embedding VECTOR(4))"
    ))
    .await;
    run(format!(
        "INSERT INTO {vector_only} (id, embedding) VALUES ('a', '[1,0,0,0]'::vector)"
    ))
    .await;

    let (http, base_url) = server.rest_client().expect("REST client");
    let scrape = http
        .get(format!("{base_url}/metrics/prometheus"))
        .send()
        .await
        .expect("scrape")
        .text()
        .await
        .expect("body");
    let counted = [&with_json, &vector_only].map(|table| {
        metrics_scrape::samples(
            &scrape,
            metrics_scrape::INGESTED_BYTES,
            &[
                ("tenant_id", "acme"),
                ("collection", table),
                ("precision", "fp32"),
            ],
        )
    });
    // rows × 4 dimensions × 4 bytes
    assert_eq!(counted, [vec![3 * 16], vec![16]], "Scrape:\n{scrape}");
}
