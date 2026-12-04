//! pgwire SQLSTATEs for statements that fail (end-to-end).
//!
//! A statement no executor recognises is an error (42601 for an unknown
//! word, 0A000 for a PostgreSQL statement ProximaDB does not implement),
//! never the `OK` the dispatcher used to answer; the session statements
//! drivers and pools send on their own stay accepted. A missing table is
//! 42P01 and a missing column 42703, not the generic XX000; a duplicate key
//! stays 23505.

use std::net::TcpListener;
use std::time::Duration;

use proximadb::core::Config;
use proximadb::database::ProximaDB;
use tempfile::TempDir;
use tokio::time::sleep;

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind port 0");
    let port = listener.local_addr().expect("local_addr").port();
    drop(listener);
    port
}

struct PgwireTestServer {
    pg_port: u16,
    db: Option<ProximaDB>,
    _tmp_data: TempDir,
}

impl PgwireTestServer {
    async fn start() -> anyhow::Result<Self> {
        let pg_port = free_port();
        let rest_port = free_port();
        let grpc_port = free_port();
        let tmp_data = TempDir::new()?;

        let mut config = Config::default();
        config.server.bind_address = "127.0.0.1".to_string();
        config.server.port = rest_port;
        config.server.data_dir = tmp_data.path().to_path_buf();
        config.api.rest_port = rest_port;
        config.api.grpc_port = grpc_port;
        config.api.unified_mode = false;
        config.api.pg_port = Some(pg_port);
        config.storage.storage_locations = vec![proximadb::core::config::StorageLocation {
            url: format!("file://{}", tmp_data.path().display()),
            ..Default::default()
        }];
        config.storage.wal_config.write_buffer_directory =
            format!("file://{}/wal", tmp_data.path().display());

        let mut db = ProximaDB::new(config).await?;
        db.start().await?;

        let http_client = reqwest::Client::builder()
            .timeout(Duration::from_secs(2))
            .no_proxy()
            .build()?;
        let health_url = format!("http://127.0.0.1:{}/health", rest_port);
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        loop {
            match http_client.get(&health_url).send().await {
                Ok(resp) if resp.status().is_success() => break,
                _ => {
                    if std::time::Instant::now() > deadline {
                        anyhow::bail!(
                            "REST server didn't become ready on port {} within 20s",
                            rest_port
                        );
                    }
                    sleep(Duration::from_millis(100)).await;
                }
            }
        }
        sleep(Duration::from_millis(200)).await;

        Ok(Self {
            pg_port,
            db: Some(db),
            _tmp_data: tmp_data,
        })
    }

    fn pg_connection_string(&self) -> String {
        format!(
            "host=127.0.0.1 port={} user=postgres dbname=proximadb sslmode=disable",
            self.pg_port
        )
    }
}

impl Drop for PgwireTestServer {
    fn drop(&mut self) {
        if let Some(mut db) = self.db.take() {
            tokio::spawn(async move {
                let _ = db.shutdown().await;
            });
        }
    }
}

async fn connect(server: &PgwireTestServer) -> tokio_postgres::Client {
    let (client, connection) =
        tokio_postgres::connect(&server.pg_connection_string(), tokio_postgres::NoTls)
            .await
            .expect("tokio-postgres connect");
    tokio::spawn(async move {
        if let Err(e) = connection.await {
            eprintln!("pgwire connection error: {e}");
        }
    });
    client
}

/// The SQLSTATE and message of a failed statement; panics on success.
fn db_error(
    result: Result<impl std::fmt::Debug, tokio_postgres::Error>,
    sql: &str,
) -> (String, String) {
    match result {
        Ok(value) => panic!("{sql:?} must fail, got {value:?}"),
        Err(error) => {
            let db = error
                .as_db_error()
                .unwrap_or_else(|| panic!("{sql:?} must fail with a server error: {error}"));
            (db.code().code().to_string(), db.message().to_string())
        }
    }
}

async fn simple_error(client: &tokio_postgres::Client, sql: &str) -> (String, String) {
    db_error(client.simple_query(sql).await.map(|m| m.len()), sql)
}

fn unique(prefix: &str) -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    format!("{prefix}_{nanos}")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unrecognized_statements_are_errors_and_driver_session_statements_are_accepted() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;

    // Unknown words: 42601 naming the word, over both protocols.
    for sql in ["SELEC * FROM emp", "FOO BAR"] {
        let word = sql.split_whitespace().next().unwrap_or_default();
        let (code, message) = simple_error(&client, sql).await;
        assert_eq!(code, "42601", "{sql:?}: {message}");
        assert!(message.contains(word), "{sql:?}: {message}");
    }
    let (code, message) = db_error(client.execute("FOO BAR", &[]).await, "FOO BAR (extended)");
    assert_eq!(code, "42601", "extended FOO BAR: {message}");

    // A PostgreSQL statement ProximaDB does not implement: 0A000.
    let (code, message) = simple_error(&client, "LISTEN some_channel").await;
    assert_eq!(code, "0A000", "LISTEN: {message}");

    // The connection survives the errors, and the statements drivers and
    // pools send on their own are accepted.
    for sql in [
        "DISCARD ALL",
        "RESET ALL",
        "DEALLOCATE ALL",
        "CLOSE ALL",
        "UNLISTEN *",
        "ANALYZE",
        "SET extra_float_digits = 3",
        "SET application_name = 'sqlstate_e2e'",
        "SHOW server_version",
    ] {
        client
            .simple_query(sql)
            .await
            .unwrap_or_else(|e| panic!("{sql:?} must be accepted: {e:?}"));
    }
    client
        .execute("SET extra_float_digits = 3", &[])
        .await
        .expect("SET over the extended protocol");
    client
        .batch_execute("SET extra_float_digits = 3; DISCARD ALL")
        .await
        .expect("a batch of session statements");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn missing_table_and_column_have_their_own_sqlstates() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let table = unique("sqlstate_t");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, name TEXT); \
             INSERT INTO {table} (id, name) VALUES (1, 'a')"
        ))
        .await
        .expect("create and fill table");

    let missing = unique("no_such_table");
    for sql in [
        format!("SELECT * FROM {missing}"),
        format!("SELECT id FROM {missing} WHERE id = 1"),
        format!("INSERT INTO {missing} (id) VALUES (1)"),
    ] {
        let (code, message) = simple_error(&client, &sql).await;
        assert_eq!(code, "42P01", "{sql:?}: {message}");
    }
    let sql = format!("SELECT * FROM {missing}");
    let (code, message) = db_error(client.query(sql.as_str(), &[]).await, &sql);
    assert_eq!(code, "42P01", "extended {sql:?}: {message}");

    for sql in [
        format!("SELECT nosuch_col FROM {table}"),
        format!("SELECT id FROM {table} WHERE nosuch_col = 1"),
    ] {
        let (code, message) = simple_error(&client, &sql).await;
        assert_eq!(code, "42703", "{sql:?}: {message}");
    }
    let sql = format!("SELECT nosuch_col FROM {table}");
    let (code, message) = db_error(client.query(sql.as_str(), &[]).await, &sql);
    assert_eq!(code, "42703", "extended {sql:?}: {message}");

    // Duplicate key keeps its class.
    let sql = format!("INSERT INTO {table} (id, name) VALUES (1, 'b')");
    let (code, message) = simple_error(&client, &sql).await;
    assert_eq!(code, "23505", "{sql:?}: {message}");

    // The table itself still answers.
    let rows = client
        .simple_query(&format!("SELECT name FROM {table} WHERE id = 1"))
        .await
        .expect("select existing");
    assert!(
        rows.iter()
            .any(|m| matches!(m, tokio_postgres::SimpleQueryMessage::Row(_))),
        "the existing row reads back"
    );
}
