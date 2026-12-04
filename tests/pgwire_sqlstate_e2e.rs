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

/// The rows of a simple-protocol answer.
fn simple_rows(messages: &[tokio_postgres::SimpleQueryMessage]) -> Vec<Vec<Option<String>>> {
    messages
        .iter()
        .filter_map(|m| match m {
            tokio_postgres::SimpleQueryMessage::Row(row) => Some(
                (0..row.len())
                    .map(|i| row.get(i).map(str::to_string))
                    .collect(),
            ),
            _ => None,
        })
        .collect()
}

/// Comment-only statements (pgx `Ping()` sends `-- ping`) are empty
/// queries, not errors; a comment before a statement and enclosing
/// parentheses do not change how it routes. Both protocols.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn comments_and_parentheses_do_not_change_what_a_statement_is() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;

    for sql in ["-- ping", "/* c */", "  /* a /* nested */ b */ -- x\n", ";"] {
        let messages = client
            .simple_query(sql)
            .await
            .unwrap_or_else(|e| panic!("{sql:?} must be an empty query: {e:?}"));
        assert!(simple_rows(&messages).is_empty(), "{sql:?}");
        client
            .execute(sql, &[])
            .await
            .unwrap_or_else(|e| panic!("{sql:?} (extended) must be an empty query: {e:?}"));
    }
    let table = unique("sqlstate_c");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY); INSERT INTO {table} (id) VALUES (1)"
        ))
        .await
        .expect("create and fill table");
    for sql in [
        format!("-- c\nSELECT id FROM {table}"),
        format!("/* c */ SELECT id FROM {table}"),
        format!("/* a /* nested */ b */ SELECT id FROM {table}"),
        format!("(SELECT id FROM {table})"),
        format!("((SELECT id FROM {table}))"),
    ] {
        let sql = sql.as_str();
        let messages = client
            .simple_query(sql)
            .await
            .unwrap_or_else(|e| panic!("{sql:?}: {e:?}"));
        assert_eq!(
            simple_rows(&messages),
            vec![vec![Some("1".to_string())]],
            "{sql:?}"
        );
        let rows = client
            .query(sql, &[])
            .await
            .unwrap_or_else(|e| panic!("{sql:?} (extended): {e:?}"));
        assert_eq!(rows.len(), 1, "{sql:?} (extended)");
    }
    // FROM-less SELECTs over the simple protocol (the extended protocol
    // does not describe a FROM-less SELECT, a gap that predates this test).
    for sql in ["-- c\nSELECT 1", "/* c */ SELECT 1", "(SELECT 1)"] {
        let messages = client
            .simple_query(sql)
            .await
            .unwrap_or_else(|e| panic!("{sql:?}: {e:?}"));
        assert_eq!(
            simple_rows(&messages),
            vec![vec![Some("1".to_string())]],
            "{sql:?}"
        );
    }
    // A comment does not hide an unknown word.
    let (code, message) = simple_error(&client, "-- c\nFOO BAR").await;
    assert_eq!(code, "42601", "{message}");
}

/// `SHOW` and `version()` over the extended protocol: Describe reports the
/// one text column Execute sends (JDBC `getTransactionIsolation` sends
/// `SHOW TRANSACTION ISOLATION LEVEL`).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn show_and_version_describe_the_column_they_return() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    for (sql, column) in [
        ("SHOW server_version", "server_version"),
        ("SHOW TRANSACTION ISOLATION LEVEL", "transaction_isolation"),
        ("SHOW search_path", "search_path"),
        ("SELECT version()", "version"),
    ] {
        let rows = client
            .query(sql, &[])
            .await
            .unwrap_or_else(|e| panic!("{sql:?} (extended): {e:?}"));
        assert_eq!(rows.len(), 1, "{sql:?}");
        assert_eq!(rows[0].columns().len(), 1, "{sql:?}");
        assert_eq!(rows[0].columns()[0].name(), column, "{sql:?}");
        let value: String = rows[0].get(0);
        assert!(!value.is_empty(), "{sql:?}");
    }
    // `SET TIME ZONE` is PostgreSQL syntax; it is accepted on both paths.
    client
        .simple_query("SET TIME ZONE 'UTC'")
        .await
        .expect("SET TIME ZONE (simple)");
    client
        .execute("SET TIME ZONE 'UTC'", &[])
        .await
        .expect("SET TIME ZONE (extended)");
}

/// The SQLSTATE comes from what failed, not from words inside a value.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn missing_names_in_writes_and_ddl_and_values_that_look_like_errors() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let table = unique("sqlstate_w");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, name TEXT); \
             INSERT INTO {table} (id, name) VALUES (1, 'a')"
        ))
        .await
        .expect("create and fill table");

    for sql in [
        format!("INSERT INTO {table} (id, nosuch_col) VALUES (2, 'x')"),
        format!("ALTER TABLE {table} DROP COLUMN nosuch_col"),
    ] {
        let (code, message) = simple_error(&client, &sql).await;
        assert_eq!(code, "42703", "{sql:?}: {message}");
    }
    // A value that reads like an error message is not one.
    let sql = format!("INSERT INTO {table} (id, name) VALUES ('table not found', 'x')");
    let (code, message) = simple_error(&client, &sql).await;
    assert!(
        code != "42P01" && code != "42703",
        "{sql:?}: {code} {message}"
    );
    let sql = format!("INSERT INTO {table} (id, name) VALUES ('column not found: x', 'x')");
    let (code, message) = simple_error(&client, &sql).await;
    assert!(
        code != "42P01" && code != "42703",
        "{sql:?}: {code} {message}"
    );
    // Division by zero is never a missing column (PostgreSQL's 22012 is not
    // produced yet; see the report of fix batch 3).
    match client.simple_query("SELECT 1/0").await {
        Ok(messages) => eprintln!(
            "SQLSTATE SELECT 1/0 answered rows: {:?}",
            simple_rows(&messages)
        ),
        Err(error) => {
            let db = error.as_db_error().expect("a server error");
            eprintln!("SQLSTATE SELECT 1/0: {} {}", db.code().code(), db.message());
            assert_ne!(db.code().code(), "42703", "SELECT 1/0: {}", db.message());
        }
    }
}
