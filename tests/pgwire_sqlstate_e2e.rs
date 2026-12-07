//! pgwire SQLSTATEs for statements that fail (end-to-end).
//!
//! A statement no executor recognises is an error (42601 for an unknown
//! word, 0A000 for a PostgreSQL statement ProximaDB does not implement),
//! never the `OK` the dispatcher used to answer; the session statements
//! drivers and pools send on their own stay accepted. A missing table is
//! 42P01 and a missing column 42703, not the generic XX000; a duplicate key
//! stays 23505.
//!
//! A SELECT without a FROM is evaluated (the relational pipeline answers it
//! with the DataFusion engine), never echoed back as text: its rows, NULLs,
//! column names and column types are the engine's, Describe reports the
//! columns Execute sends, and a failure carries PostgreSQL's code (22012
//! division by zero, 42883 undefined function, 42601 syntax error).
//!
//! A SELECT is never answered with an empty result that reads as success: one
//! that names a relation without a FROM, one that no path serves, and one
//! that is not SQL are errors. A prepared statement holds one statement, and
//! the settings a SHOW is translated to are read in a SHOW's translation
//! alone.

use std::net::TcpListener;
use std::time::Duration;

use proximadb::core::Config;
use proximadb::database::ProximaDB;
use tempfile::TempDir;
use tokio::time::sleep;
use tokio_postgres::types::Type;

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
    // Division by zero is 22012, never a missing column.
    let (code, message) = simple_error(&client, "SELECT 1/0").await;
    assert_eq!(code, "22012", "SELECT 1/0: {message}");
}

/// The column names and the cells of a simple-protocol answer (the simple
/// protocol reports names only; column types are asserted over the extended
/// protocol, where Describe carries them).
fn simple_result(
    messages: &[tokio_postgres::SimpleQueryMessage],
) -> (Vec<String>, Vec<Vec<Option<String>>>) {
    let names = messages
        .iter()
        .filter_map(|m| match m {
            tokio_postgres::SimpleQueryMessage::RowDescription(columns) => Some(
                columns
                    .iter()
                    .map(|c| c.name().to_string())
                    .collect::<Vec<_>>(),
            ),
            _ => None,
        })
        .next()
        .unwrap_or_default();
    (names, simple_rows(messages))
}

async fn simple_answer(
    client: &tokio_postgres::Client,
    sql: &str,
) -> (Vec<String>, Vec<Vec<Option<String>>>) {
    let messages = client
        .simple_query(sql)
        .await
        .unwrap_or_else(|e| panic!("{sql:?} (simple): {e:?}"));
    simple_result(&messages)
}

/// The columns (name, type) of a statement as Describe reports them.
fn described(statement: &tokio_postgres::Statement) -> Vec<(String, Type)> {
    statement
        .columns()
        .iter()
        .map(|c| (c.name().to_string(), c.type_().clone()))
        .collect()
}

/// The columns (name, type) of a returned row.
fn returned(row: &tokio_postgres::Row) -> Vec<(String, Type)> {
    row.columns()
        .iter()
        .map(|c| (c.name().to_string(), c.type_().clone()))
        .collect()
}

/// Runs `sql` over the extended protocol as tokio-postgres does: Parse with
/// `param_types` and Describe(statement), then Bind, Execute. The client
/// library never asks for a portal to be described
/// (`the_portal_of_a_parameterised_from_less_select_is_described_as_it_is_executed`
/// goes to the wire for that), and a returned row's columns are the
/// statement's, so comparing them would compare a value with itself. What the
/// callers check instead: Describe(statement) reported columns
/// (`described(&statement)` against a literal), and each value reads back at
/// the type it was described with.
async fn extended(
    client: &tokio_postgres::Client,
    sql: &str,
    param_types: &[Type],
    params: &[&(dyn tokio_postgres::types::ToSql + Sync)],
) -> Vec<tokio_postgres::Row> {
    let statement = client
        .prepare_typed(sql, param_types)
        .await
        .unwrap_or_else(|e| panic!("{sql:?} (prepare): {e:?}"));
    let described = described(&statement);
    assert!(
        !described.is_empty(),
        "{sql:?}: Describe(statement) must report the columns Execute sends"
    );
    client
        .query(&statement, params)
        .await
        .unwrap_or_else(|e| panic!("{sql:?} (extended): {e:?}"))
}

/// An integer literal is Int64 in the engine, so PostgreSQL's `bigint` (int8)
/// is the column type the pipeline advertises for it, exactly as for an
/// INT64 column of a table; a cast selects `integer` (int4).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn from_less_selects_are_evaluated_over_the_simple_protocol() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;

    let cases: [(&str, Vec<Vec<Option<&str>>>); 9] = [
        ("SELECT 1", vec![vec![Some("1")]]),
        ("SELECT 1 + 1 AS two", vec![vec![Some("2")]]),
        ("SELECT 2 + 2", vec![vec![Some("4")]]),
        ("SELECT 'abc'", vec![vec![Some("abc")]]),
        ("SELECT 2 > 1", vec![vec![Some("t")]]),
        ("SELECT NULL", vec![vec![None]]),
        ("SELECT 1 AS a, 'x' AS b", vec![vec![Some("1"), Some("x")]]),
        ("SELECT 1 -- trailing", vec![vec![Some("1")]]),
        (
            "SELECT DATE '2026-01-02' + INTERVAL '1 day'",
            vec![vec![Some("2026-01-03")]],
        ),
    ];
    for (sql, want) in cases {
        let want: Vec<Vec<Option<String>>> = want
            .into_iter()
            .map(|row| row.into_iter().map(|c| c.map(str::to_string)).collect())
            .collect();
        let (_, rows) = simple_answer(&client, sql).await;
        assert_eq!(rows, want, "{sql:?}");
    }
    let (names, rows) = simple_answer(&client, "SELECT 1 AS a, 'x' AS b").await;
    assert_eq!(names, vec!["a".to_string(), "b".to_string()]);
    assert_eq!(
        rows,
        vec![vec![Some("1".to_string()), Some("x".to_string())]]
    );
    // A filter that no row satisfies: the column, and zero rows.
    let (names, rows) = simple_answer(&client, "SELECT 1 WHERE false").await;
    assert_eq!(names.len(), 1, "SELECT 1 WHERE false keeps its column");
    assert!(rows.is_empty(), "SELECT 1 WHERE false: {rows:?}");
    // Arithmetic is not 32-bit: PostgreSQL would answer 22003 here; the
    // engine's integer literals are 64-bit, so the sum is exact.
    let (_, rows) = simple_answer(&client, "SELECT 2147483647 + 1").await;
    assert_eq!(rows, vec![vec![Some("2147483648".to_string())]]);
    // Dollar-quoted and escaped string literals are values, not text.
    let (_, rows) = simple_answer(&client, "SELECT $$it's$$, E'a\\tb'").await;
    assert_eq!(
        rows,
        vec![vec![Some("it's".to_string()), Some("a\tb".to_string())]]
    );
    // A set operation between two FROM-less SELECTs.
    let (_, rows) = simple_answer(&client, "SELECT 1 UNION SELECT 2 ORDER BY 1").await;
    assert_eq!(
        rows,
        vec![vec![Some("1".to_string())], vec![Some("2".to_string())]]
    );
    // A column that names nothing is PostgreSQL's 42703, not a row of text.
    let (code, message) = simple_error(&client, "SELECT nosuch_col").await;
    assert_eq!(code, "42703", "SELECT nosuch_col: {message}");
    assert!(message.contains("nosuch_col"), "{message}");
}

/// Over the extended protocol, Describe reports the columns Execute sends,
/// and the column types let a typed client decode the cells.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn from_less_selects_describe_the_typed_columns_they_return() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;

    // The connection test every client runs first.
    let rows = extended(&client, "SELECT 1", &[], &[]).await;
    assert_eq!(rows.len(), 1);
    assert_eq!(returned(&rows[0])[0].1, Type::INT8);
    assert_eq!(rows[0].get::<_, i64>(0), 1);

    let rows = extended(&client, "SELECT 1 + 1 AS two", &[], &[]).await;
    assert_eq!(returned(&rows[0]), vec![("two".to_string(), Type::INT8)]);
    assert_eq!(rows[0].get::<_, i64>(0), 2);

    // A cast selects int4: a typed 32-bit read proves the OID is right.
    let rows = extended(&client, "SELECT 1::INTEGER", &[], &[]).await;
    assert_eq!(returned(&rows[0])[0].1, Type::INT4);
    assert_eq!(rows[0].get::<_, i32>(0), 1);

    let rows = extended(&client, "SELECT 'abc'", &[], &[]).await;
    assert_eq!(rows[0].get::<_, String>(0), "abc");

    let rows = extended(&client, "SELECT 2 > 1", &[], &[]).await;
    assert_eq!(returned(&rows[0])[0].1, Type::BOOL);
    assert!(rows[0].get::<_, bool>(0));

    let rows = extended(&client, "SELECT NULL", &[], &[]).await;
    assert_eq!(returned(&rows[0])[0].1, Type::TEXT);
    assert_eq!(rows[0].get::<_, Option<String>>(0), None);

    let rows = extended(&client, "SELECT 1.5", &[], &[]).await;
    assert_eq!(returned(&rows[0])[0].1, Type::FLOAT8);
    assert_eq!(rows[0].get::<_, f64>(0), 1.5);

    let rows = extended(&client, "SELECT DATE '2026-01-02'", &[], &[]).await;
    assert_eq!(returned(&rows[0])[0].1, Type::DATE);

    let rows = extended(&client, "SELECT 1 AS a, 'x' AS b", &[], &[]).await;
    assert_eq!(
        returned(&rows[0]),
        vec![("a".to_string(), Type::INT8), ("b".to_string(), Type::TEXT)]
    );
    assert_eq!(rows[0].get::<_, i64>(0), 1);
    assert_eq!(rows[0].get::<_, String>(1), "x");

    let rows = extended(&client, "SELECT 1 WHERE false", &[], &[]).await;
    assert!(rows.is_empty(), "SELECT 1 WHERE false: {rows:?}");

    // A bound parameter: the portal is described from the bound statement, so
    // the column is typed by the value the client sent. The parameter types
    // are declared (without them the server describes every `$N` as text and
    // the client refuses to send an integer for it — TD-PGEXT-1), and a value
    // is bound as a text literal server-wide, so a parameter that must be a
    // number in the engine is cast (`$1::INTEGER`).
    let rows = extended(
        &client,
        "SELECT $1::INTEGER + 1 AS next",
        &[Type::INT4],
        &[&41_i32],
    )
    .await;
    assert_eq!(returned(&rows[0]), vec![("next".to_string(), Type::INT8)]);
    assert_eq!(rows[0].get::<_, i64>(0), 42);
    let rows = extended(&client, "SELECT $1::INTEGER", &[Type::INT4], &[&7_i32]).await;
    assert_eq!(returned(&rows[0])[0].1, Type::INT4);
    assert_eq!(rows[0].get::<_, i32>(0), 7);

    // A text parameter is described as text (PostgreSQL types an untyped
    // parameter in a FROM-less SELECT as text too).
    let rows = extended(&client, "SELECT $1 AS word", &[Type::TEXT], &[&"bound"]).await;
    assert_eq!(returned(&rows[0]), vec![("word".to_string(), Type::TEXT)]);
    assert_eq!(rows[0].get::<_, String>(0), "bound");

    // A parameter bound to NULL is a NULL cell.
    let rows = extended(
        &client,
        "SELECT $1::INTEGER AS maybe",
        &[Type::INT4],
        &[&Option::<i32>::None],
    )
    .await;
    assert_eq!(returned(&rows[0])[0].1, Type::INT4);
    assert_eq!(rows[0].get::<_, Option<i32>>(0), None);
}

/// A FROM-less SELECT that fails carries PostgreSQL's SQLSTATE, on both
/// protocols, and the connection survives.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn from_less_select_errors_carry_postgresql_codes() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;

    for sql in ["SELECT 1/0", "SELECT 1 / (2 - 2)"] {
        let (code, message) = simple_error(&client, sql).await;
        assert_eq!(code, "22012", "{sql:?}: {message}");
        assert_eq!(message, "division by zero", "{sql:?}");
    }
    let (code, message) = db_error(
        client.query("SELECT 1/0", &[]).await,
        "SELECT 1/0 (extended)",
    );
    assert_eq!(code, "22012", "{message}");
    assert_eq!(message, "division by zero");

    let (code, message) = simple_error(&client, "SELECT nosuch_function(1)").await;
    assert_eq!(code, "42883", "{message}");
    assert!(message.contains("nosuch_function"), "{message}");
    let (code, message) = db_error(
        client.query("SELECT nosuch_function(1)", &[]).await,
        "SELECT nosuch_function(1) (extended)",
    );
    assert_eq!(code, "42883", "{message}");

    let (code, message) = simple_error(&client, "SELECT 1 +").await;
    assert_eq!(code, "42601", "{message}");
    let (code, message) = db_error(
        client.query("SELECT 1 +", &[]).await,
        "SELECT 1 + (extended)",
    );
    assert_eq!(code, "42601", "{message}");

    let (code, message) = simple_error(&client, "SELECT nosuch_col").await;
    assert_eq!(code, "42703", "{message}");

    // A function that exists with other argument types, and two operands no
    // operator takes together: PostgreSQL codes both as an undefined function.
    for sql in ["SELECT abs('5')", "SELECT 1 + '1'"] {
        let (code, message) = simple_error(&client, sql).await;
        assert_eq!(code, "42883", "{sql:?}: {message}");
    }

    // The connection is still usable.
    let rows = extended(&client, "SELECT 1", &[], &[]).await;
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get::<_, i64>(0), 1);
}

/// A FROM-less SELECT that reads a relation is not a constant select: the
/// detector declines it. The shared relational frontend declines every
/// FROM-less outer SELECT, so nothing evaluates it today, which this change
/// neither owns nor masks: over pgwire it is refused with an explicit error,
/// never its echoed text, a constant or an empty answer, and once the outer
/// SELECT lowers, the same check wants the table's answer. (Before, the
/// single-table path read the statement off its text and reported a table
/// called `t)` as missing.) The one-value queries drivers send are unchanged.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn from_less_selects_that_read_a_relation_keep_their_path() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let table = unique("constant_t");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, name TEXT); \
             INSERT INTO {table} (id, name) VALUES (1, 'a'), (2, 'b'), (3, 'c')"
        ))
        .await
        .expect("create and fill table");
    // The table answers an ordinary read.
    let (_, rows) = simple_answer(&client, &format!("SELECT max(id) FROM {table}")).await;
    assert_eq!(rows, vec![vec![Some("3".to_string())]]);

    for sql in [
        format!("SELECT (SELECT max(id) FROM {table})"),
        format!("SELECT 1 WHERE EXISTS (SELECT 1 FROM {table} WHERE id = 2)"),
    ] {
        // The simple protocol.
        let (code, message) = simple_error(&client, &sql).await;
        assert_eq!(code, "0A000", "{sql:?}: {message}");
        assert!(message.contains("without FROM"), "{sql:?}: {message}");
        // The extended protocol.
        let (code, message) = db_error(client.query(&sql, &[]).await, &sql);
        assert_eq!(code, "0A000", "{sql:?}: {message}");
        assert!(message.contains("without FROM"), "{sql:?}: {message}");
    }
}

/// A SELECT with no FROM that names a relation, a wildcard or a subquery is
/// not evaluated: the engine lowers no FROM-less outer SELECT that does. It is
/// an error on both protocols, never an empty answer that reads as success.
/// Before the engine evaluated FROM-less SELECTs the dispatcher answered such a
/// statement with its text; once that answer was gone the statement fell
/// through to the dispatcher's default, an empty result.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_from_less_select_that_names_a_relation_is_an_error_not_an_empty_answer() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;

    let missing = unique("no_such_table");
    let mut statements: Vec<String> = [
        "SELECT *",
        "SELECT t.col",
        "SELECT (SELECT 1)",
        "SELECT 1 WHERE EXISTS (SELECT 1)",
        "SELECT 1 IN (SELECT 1)",
        "SELECT 1 UNION TABLE t",
        "SELECT vector_search('c', '[1]', 5)",
        // Whether a statement has a FROM is the parse tree's to say. A text
        // reader took a newline after SELECT for another statement, and the
        // word FROM in a comment or a literal for a clause.
        "SELECT\n(SELECT 1)",
        "SELECT\t*",
        "SELECT/**/(SELECT 1)",
        "SELECT (SELECT 1) /* FROM */",
        "SELECT t.col || ' FROM '",
        "SELECT (SELECT 1) AS \" FROM \"",
        "SELECT * INTO x",
        // A parenthesised operand of a set operation is a nested query to
        // the detector, so it is refused like a subquery (TD-PGEXT-1).
        "SELECT 1 UNION (SELECT 2)",
        // A pipe operator is the one clause of another dialect the parser
        // accepts on a FROM-less SELECT.
        "SELECT 1 |> WHERE 1 = 1",
    ]
    .iter()
    .map(|sql| (*sql).to_string())
    .collect();
    statements.push(format!("SELECT * -- FROM {missing}"));
    for sql in statements.iter() {
        let (code, message) = simple_error(&client, sql).await;
        assert_eq!(code, "0A000", "{sql:?}: {message}");
        assert!(message.contains("without FROM"), "{sql:?}: {message}");
        let (code, message) = db_error(client.query(sql, &[]).await, sql);
        assert_eq!(code, "0A000", "{sql:?}: {message}");
        assert!(message.contains("without FROM"), "{sql:?}: {message}");
    }

    // The connection is still usable, and a constant SELECT is still evaluated.
    let rows = extended(&client, "SELECT 1", &[], &[]).await;
    assert_eq!(rows[0].get::<_, i64>(0), 1);
}

/// A SELECT that reaches the end of the dispatcher is an error, never the
/// empty result that reads as a successful query. Not SQL (`FROM` with
/// nothing after it) is the parser's 42601. SQL that no path serves is 0A000:
/// a plain single-table read is the legacy reader's, and that reader finds
/// its table in the text after `FROM` and a space, so a `FROM` followed by a
/// parenthesis, a tab or a comment is seen by no path. Both used to answer
/// zero columns and `SELECT 0`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_select_that_nothing_serves_is_an_error_never_an_empty_answer() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let table = unique("unspaced_t");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY); INSERT INTO {table} (id) VALUES (1)"
        ))
        .await
        .expect("create and fill table");

    for sql in [
        "SELECT 1 FROM",
        "SELECT 1 FROM(",
        "SELECT 1 FROM\t",
        "SELECT 1\nFROM",
        "select 1 from",
    ] {
        let (code, message) = simple_error(&client, sql).await;
        assert_eq!(code, "42601", "{sql:?}: {message}");
        assert!(message.starts_with("syntax error"), "{sql:?}: {message}");
        let (code, message) = db_error(client.query(sql, &[]).await, sql);
        assert_eq!(code, "42601", "{sql:?}: {message}");
        assert!(message.starts_with("syntax error"), "{sql:?}: {message}");
    }

    // The table is there, and a read the reader can see answers it.
    let (_, rows) = simple_answer(&client, &format!("SELECT id FROM {table}")).await;
    assert_eq!(rows, vec![vec![Some("1".to_string())]]);

    for sql in [
        format!("SELECT id FROM({table})"),
        format!("SELECT id FROM\t{table}"),
        format!("SELECT id FROM/* c */{table}"),
        format!("SELECT id FROM\n\t{table}"),
    ] {
        let (code, message) = simple_error(&client, &sql).await;
        assert_eq!(code, "0A000", "{sql:?}: {message}");
        assert!(message.contains("served by no path"), "{sql:?}: {message}");
        let (code, message) = db_error(client.query(&sql, &[]).await, &sql);
        assert_eq!(code, "0A000", "{sql:?}: {message}");
        assert!(message.contains("served by no path"), "{sql:?}: {message}");
    }

    // The connection is still usable.
    let rows = extended(&client, "SELECT 1", &[], &[]).await;
    assert_eq!(rows[0].get::<_, i64>(0), 1);
}

/// A prepared statement holds one statement, as in PostgreSQL: a Parse
/// message with several is refused at Parse, with 42601. The rest of the
/// message used to be dropped, and Execute answered an empty result. The
/// simple protocol runs each statement of its message, as it always did.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_prepared_statement_holds_one_statement() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;

    // The simple protocol: each statement runs, and each answers its row.
    let (names, rows) = simple_answer(&client, "SELECT 1; SELECT 2").await;
    assert_eq!(names.len(), 1);
    assert_eq!(
        rows,
        vec![vec![Some("1".to_string())], vec![Some("2".to_string())]]
    );

    // A trailing semicolon is one statement, and a semicolon inside a literal
    // of any kind is part of it.
    let rows = extended(&client, "SELECT 1;", &[], &[]).await;
    assert_eq!(rows[0].get::<_, i64>(0), 1);
    let rows = extended(&client, "SELECT ';'", &[], &[]).await;
    assert_eq!(rows[0].get::<_, String>(0), ";");
    let rows = extended(&client, "SELECT $$a;b$$", &[], &[]).await;
    assert_eq!(rows[0].get::<_, String>(0), "a;b");
    let rows = extended(&client, "SELECT 1 -- ;\n", &[], &[]).await;
    assert_eq!(rows[0].get::<_, i64>(0), 1);

    let refusal = "cannot insert multiple commands into a prepared statement";
    for sql in [
        "SELECT 1; SELECT 2",
        "SELECT 1; SELECT (SELECT 2)",
        "SELECT 1; -- then another\n SELECT 2",
    ] {
        let (code, message) = db_error(client.query(sql, &[]).await, sql);
        assert_eq!(code, "42601", "{sql:?}: {message}");
        assert_eq!(message, refusal, "{sql:?}");
        let (code, message) = db_error(client.prepare(sql).await.map(|_| ()), sql);
        assert_eq!(code, "42601", "{sql:?}: {message}");
        assert_eq!(message, refusal, "{sql:?}");
    }

    // On the wire: the error comes at Parse, and the connection goes on.
    let mut conn = RawConn::connect(&server).await;
    let messages = conn
        .round_trip(&[parse("SELECT 1; SELECT 2", &[]), describe(b'S')])
        .await;
    assert_eq!(
        first_error(&messages),
        Some(("42601".to_string(), refusal.to_string())),
        "{messages:?}"
    );
    let messages = conn
        .round_trip(&[parse("SELECT 1", &[]), bind(&[], &[]), execute()])
        .await;
    assert_eq!(data_rows(&messages), vec![vec![Some(b"1".to_vec())]]);
    assert!(first_error(&messages).is_none(), "{messages:?}");
}

/// The settings a `SHOW` is translated to are read by their alias in a
/// `SHOW`'s translation alone. A `SELECT` of the user's with that alias is
/// evaluated: it used to be answered with the setting, so `SELECT 1 AS
/// timezone` said `UTC`. pgwire keeps its own answer for the one-value
/// statements drivers send (`version()`, `current_schema()`, …), on both
/// protocols.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_show_translation_is_answered_by_its_setting_and_no_other_select_is() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;

    for (sql, alias, value) in [
        ("SELECT 1 AS timezone", "timezone", 1_i64),
        ("SELECT 2 AS search_path", "search_path", 2_i64),
    ] {
        let (_, rows) = simple_answer(&client, sql).await;
        assert_eq!(rows, vec![vec![Some(value.to_string())]], "{sql:?}");
        let rows = extended(&client, sql, &[], &[]).await;
        assert_eq!(returned(&rows[0])[0].0, alias, "{sql:?}");
        assert_eq!(rows[0].get::<_, i64>(0), value, "{sql:?}");
    }
    for (sql, alias, value) in [
        ("SELECT 'x' AS server_version", "server_version", "x"),
        ("SELECT 'a' AS server_encoding", "server_encoding", "a"),
        ("SELECT 'b' AS client_encoding", "client_encoding", "b"),
    ] {
        let (_, rows) = simple_answer(&client, sql).await;
        assert_eq!(rows, vec![vec![Some(value.to_string())]], "{sql:?}");
        let rows = extended(&client, sql, &[], &[]).await;
        assert_eq!(returned(&rows[0])[0].0, alias, "{sql:?}");
        assert_eq!(rows[0].get::<_, String>(0), value, "{sql:?}");
    }

    // The `SHOW`s keep their answers and their column.
    let version = "PostgreSQL 16.0 (ProximaDB 0.2.0 pgwire compatible)";
    for (sql, column, value) in [
        ("SHOW timezone", "timezone", "UTC"),
        ("SHOW search_path", "search_path", "public"),
        ("SHOW server_encoding", "encoding", "UTF8"),
        ("SHOW client_encoding", "encoding", "UTF8"),
        ("SHOW server_version", "server_version", version),
    ] {
        let (names, rows) = simple_answer(&client, sql).await;
        assert_eq!(names, vec![column.to_string()], "{sql:?}");
        assert_eq!(rows, vec![vec![Some(value.to_string())]], "{sql:?}");
        let rows = extended(&client, sql, &[], &[]).await;
        assert_eq!(rows[0].columns()[0].name(), column, "{sql:?}");
        assert_eq!(rows[0].get::<_, String>(0), value, "{sql:?}");
    }

    // pgwire's own answer for a statement drivers send as it is.
    let rows = extended(&client, "SELECT version()", &[], &[]).await;
    assert_eq!(rows[0].columns()[0].name(), "version");
    assert_eq!(rows[0].get::<_, String>(0), version);
}

/// A table named only in a comment is not the statement's table. Describe
/// reports no column for it and Execute answers the error, on both protocols
/// and with a row limit too: the single-table reader reads the table name off
/// the text, and used to take the comment's table for the statement's.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_table_named_only_in_a_comment_is_neither_described_nor_read() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let table = unique("comment_t");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, name TEXT); \
             INSERT INTO {table} (id, name) VALUES (1, 'a'), (2, 'b')"
        ))
        .await
        .expect("create and fill table");
    let sql = format!("SELECT * -- FROM {table}");

    // Describe(statement) reports no column, and Execute answers the error.
    let statement = client.prepare(&sql).await.expect("prepare");
    assert!(
        statement.columns().is_empty(),
        "Describe reported {:?}",
        statement
            .columns()
            .iter()
            .map(|column| column.name().to_string())
            .collect::<Vec<_>>()
    );
    let (code, message) = db_error(client.query(&statement, &[]).await, &sql);
    assert_eq!(code, "0A000", "{message}");
    assert!(message.contains("without FROM"), "{message}");

    // With a row limit: the portal's paged reader's path. The error, and no row.
    let mut conn = RawConn::connect(&server).await;
    let messages = conn
        .round_trip(&[
            parse(&sql, &[]),
            describe(b'S'),
            bind(&[], &[]),
            execute_with_limit(1),
        ])
        .await;
    assert_eq!(
        first_error(&messages).map(|(code, _)| code),
        Some("0A000".to_string()),
        "{messages:?}"
    );
    assert!(data_rows(&messages).is_empty(), "{messages:?}");

    // The same Execute with a row limit does page an ordinary read of the table.
    let messages = conn
        .round_trip(&[
            parse(&format!("SELECT id FROM {table} ORDER BY id"), &[]),
            bind(&[], &[]),
            execute_with_limit(1),
        ])
        .await;
    assert!(first_error(&messages).is_none(), "{messages:?}");
    assert_eq!(data_rows(&messages), vec![vec![Some(b"1".to_vec())]]);
}

// ─── The wire itself ───────────────────────────────────────────────────────
// tokio-postgres never asks for a portal to be described, so the agreement of
// Describe(portal) with Execute is read off the wire.

/// A raw frontend connection: frontend messages go as they are given, and
/// backend messages are read back in order until the server is ready again.
struct RawConn(tokio::net::TcpStream);

impl RawConn {
    /// Connect and start up as the test server's user and database.
    async fn connect(server: &PgwireTestServer) -> Self {
        use tokio::io::AsyncWriteExt;
        let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", server.pg_port))
            .await
            .expect("raw connect");
        let mut startup = Vec::new();
        put_i32(&mut startup, 0);
        put_i32(&mut startup, 196_608);
        startup.extend_from_slice(b"user\0postgres\0database\0proximadb\0\0");
        let length = startup.len() as i32;
        startup[0..4].copy_from_slice(&length.to_be_bytes());
        stream.write_all(&startup).await.expect("startup message");
        let mut conn = Self(stream);
        let messages = conn.read_until_ready().await;
        assert!(
            first_error(&messages).is_none(),
            "startup was refused: {messages:?}"
        );
        conn
    }

    /// Write the frontend messages, then Sync, and read to ReadyForQuery.
    async fn round_trip(&mut self, messages: &[(u8, Vec<u8>)]) -> Vec<(u8, Vec<u8>)> {
        use tokio::io::AsyncWriteExt;
        for (tag, body) in messages {
            let mut wire = vec![*tag];
            put_i32(&mut wire, body.len() as i32 + 4);
            wire.extend_from_slice(body);
            self.0.write_all(&wire).await.expect("frontend message");
        }
        let mut sync = vec![b'S'];
        put_i32(&mut sync, 4);
        self.0.write_all(&sync).await.expect("Sync");
        self.read_until_ready().await
    }

    async fn read_until_ready(&mut self) -> Vec<(u8, Vec<u8>)> {
        use tokio::io::AsyncReadExt;
        let mut messages = Vec::new();
        loop {
            let mut tag = [0u8; 1];
            self.0.read_exact(&mut tag).await.expect("message tag");
            let mut length = [0u8; 4];
            self.0
                .read_exact(&mut length)
                .await
                .expect("message length");
            let length = i32::from_be_bytes(length);
            let mut body = vec![0u8; (length - 4).max(0) as usize];
            self.0.read_exact(&mut body).await.expect("message body");
            let ready = tag[0] == b'Z';
            messages.push((tag[0], body));
            if ready {
                return messages;
            }
        }
    }
}

fn cstr(text: &str) -> Vec<u8> {
    let mut bytes = text.as_bytes().to_vec();
    bytes.push(0);
    bytes
}

fn put_i16(into: &mut Vec<u8>, value: i16) {
    into.extend_from_slice(&value.to_be_bytes());
}

fn put_i32(into: &mut Vec<u8>, value: i32) {
    into.extend_from_slice(&value.to_be_bytes());
}

/// Parse, into the unnamed statement, with the parameter types given by OID.
fn parse(query: &str, param_types: &[Type]) -> (u8, Vec<u8>) {
    let mut body = cstr("");
    body.extend(cstr(query));
    put_i16(&mut body, param_types.len() as i16);
    for ty in param_types {
        put_i32(&mut body, ty.oid() as i32);
    }
    (b'P', body)
}

/// Describe the unnamed statement (`b'S'`) or the unnamed portal (`b'P'`).
fn describe(kind: u8) -> (u8, Vec<u8>) {
    (b'D', vec![kind, 0])
}

/// Bind the unnamed statement to the unnamed portal: text parameters, and
/// `formats` as the result format codes (none asks for text everywhere).
fn bind(params: &[Option<&str>], formats: &[i16]) -> (u8, Vec<u8>) {
    let mut body = cstr("");
    body.extend(cstr(""));
    put_i16(&mut body, 0);
    put_i16(&mut body, params.len() as i16);
    for param in params {
        match param {
            Some(text) => {
                put_i32(&mut body, text.len() as i32);
                body.extend_from_slice(text.as_bytes());
            }
            None => put_i32(&mut body, -1),
        }
    }
    put_i16(&mut body, formats.len() as i16);
    for format in formats {
        put_i16(&mut body, *format);
    }
    (b'B', body)
}

/// Execute the unnamed portal without a row limit.
fn execute() -> (u8, Vec<u8>) {
    execute_with_limit(0)
}

/// Execute the unnamed portal with a row limit: the paged path a driver that
/// fetches in pages takes.
fn execute_with_limit(max_rows: i32) -> (u8, Vec<u8>) {
    let mut body = cstr("");
    put_i32(&mut body, max_rows);
    (b'E', body)
}

fn read_cstr(body: &[u8], at: &mut usize) -> String {
    let end = body[*at..]
        .iter()
        .position(|byte| *byte == 0)
        .expect("a terminated string")
        + *at;
    let text = String::from_utf8_lossy(&body[*at..end]).into_owned();
    *at = end + 1;
    text
}

fn read_i16(body: &[u8], at: &mut usize) -> i16 {
    let value = i16::from_be_bytes(body[*at..*at + 2].try_into().expect("an i16"));
    *at += 2;
    value
}

fn read_i32(body: &[u8], at: &mut usize) -> i32 {
    let value = i32::from_be_bytes(body[*at..*at + 4].try_into().expect("an i32"));
    *at += 4;
    value
}

/// The fields of a RowDescription: name, type OID, format code.
fn row_fields(body: &[u8]) -> Vec<(String, i32, i16)> {
    let mut at = 0;
    let count = read_i16(body, &mut at);
    (0..count)
        .map(|_| {
            let name = read_cstr(body, &mut at);
            read_i32(body, &mut at);
            read_i16(body, &mut at);
            let oid = read_i32(body, &mut at);
            read_i16(body, &mut at);
            read_i32(body, &mut at);
            let format = read_i16(body, &mut at);
            (name, oid, format)
        })
        .collect()
}

/// The cells of a DataRow as sent; `None` is a NULL.
fn data_row(body: &[u8]) -> Vec<Option<Vec<u8>>> {
    let mut at = 0;
    let count = read_i16(body, &mut at);
    (0..count)
        .map(|_| {
            let length = read_i32(body, &mut at);
            if length < 0 {
                None
            } else {
                let cell = body[at..at + length as usize].to_vec();
                at += length as usize;
                Some(cell)
            }
        })
        .collect()
}

/// The SQLSTATE and message of the first ErrorResponse.
fn first_error(messages: &[(u8, Vec<u8>)]) -> Option<(String, String)> {
    let (_, body) = messages.iter().find(|(tag, _)| *tag == b'E')?;
    let mut at = 0;
    let mut code = String::new();
    let mut message = String::new();
    while body[at] != 0 {
        let field = body[at];
        at += 1;
        let text = read_cstr(body, &mut at);
        if field == b'C' {
            code = text;
        } else if field == b'M' {
            message = text;
        }
    }
    Some((code, message))
}

/// Every RowDescription, in the order the server sent them.
fn row_descriptions(messages: &[(u8, Vec<u8>)]) -> Vec<Vec<(String, i32, i16)>> {
    messages
        .iter()
        .filter(|(tag, _)| *tag == b'T')
        .map(|(_, body)| row_fields(body))
        .collect()
}

/// Every DataRow, in the order the server sent them.
fn data_rows(messages: &[(u8, Vec<u8>)]) -> Vec<Vec<Option<Vec<u8>>>> {
    messages
        .iter()
        .filter(|(tag, _)| *tag == b'D')
        .map(|(_, body)| data_row(body))
        .collect()
}

/// A column without its name: the two descriptions of a parameterised
/// statement may name an unaliased column differently (the statement is
/// planned with the parameter as NULL before Bind), and must still agree on
/// its type and format.
fn types_and_formats(fields: &[(String, i32, i16)]) -> Vec<(i32, i16)> {
    fields
        .iter()
        .map(|(_, oid, format)| (*oid, *format))
        .collect()
}

/// Describe(portal) reports the columns Execute sends. The portal is described
/// from the statement with its values bound, so this holds for a parameterised
/// statement, for one written inside parentheses (the dispatcher unwraps
/// them, and Parse, Bind and Execute must agree on that), and for a binary
/// result. Planned with its parameter as NULL, an unaliased column of a
/// parameterised statement had no name to keep, and Execute used to refuse
/// the parenthesised form.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_portal_of_a_parameterised_from_less_select_is_described_as_it_is_executed() {
    let server = PgwireTestServer::start().await.expect("server start");
    let mut conn = RawConn::connect(&server).await;
    let int4 = Type::INT4.oid() as i32;
    let int8 = Type::INT8.oid() as i32;

    // A constant: both descriptions are the engine's, and the row is one cell.
    let messages = conn
        .round_trip(&[
            parse("SELECT 1", &[]),
            describe(b'S'),
            bind(&[], &[]),
            describe(b'P'),
            execute(),
        ])
        .await;
    let shapes = row_descriptions(&messages);
    assert_eq!(shapes.len(), 2, "{messages:?}");
    assert_eq!(shapes[0], shapes[1]);
    assert_eq!(types_and_formats(&shapes[0]), vec![(int8, 0)]);
    assert_eq!(data_rows(&messages), vec![vec![Some(b"1".to_vec())]]);
    assert!(first_error(&messages).is_none(), "{messages:?}");

    // A parameterised statement, named: text results. The parameter is cast
    // to a 32-bit integer, and the literal widens the sum to a 64-bit one.
    let messages = conn
        .round_trip(&[
            parse("SELECT $1::INTEGER + 1 AS next", &[Type::INT4]),
            describe(b'S'),
            bind(&[Some("41")], &[]),
            describe(b'P'),
            execute(),
        ])
        .await;
    let shapes = row_descriptions(&messages);
    assert_eq!(shapes.len(), 2, "{messages:?}");
    assert_eq!(shapes[0], shapes[1], "the two descriptions disagree");
    assert_eq!(shapes[1], vec![("next".to_string(), int8, 0)]);
    assert_eq!(data_rows(&messages), vec![vec![Some(b"42".to_vec())]]);
    assert!(first_error(&messages).is_none(), "{messages:?}");

    // The same, binary: the portal's format code and the cell both are.
    let messages = conn
        .round_trip(&[
            parse("SELECT $1::INTEGER + 1 AS next", &[Type::INT4]),
            bind(&[Some("41")], &[1]),
            describe(b'P'),
            execute(),
        ])
        .await;
    assert_eq!(
        row_descriptions(&messages),
        vec![vec![("next".to_string(), int8, 1)]]
    );
    assert_eq!(
        data_rows(&messages),
        vec![vec![Some(42_i64.to_be_bytes().to_vec())]]
    );
    assert!(first_error(&messages).is_none(), "{messages:?}");

    // Inside parentheses, and unaliased: the type and the value survive Bind.
    let messages = conn
        .round_trip(&[
            parse("(SELECT $1::INTEGER)", &[Type::INT4]),
            describe(b'S'),
            bind(&[Some("7")], &[]),
            describe(b'P'),
            execute(),
        ])
        .await;
    let shapes = row_descriptions(&messages);
    assert_eq!(shapes.len(), 2, "{messages:?}");
    assert_eq!(types_and_formats(&shapes[0]), vec![(int4, 0)]);
    assert_eq!(types_and_formats(&shapes[1]), vec![(int4, 0)]);
    assert_eq!(data_rows(&messages), vec![vec![Some(b"7".to_vec())]]);
    assert!(first_error(&messages).is_none(), "{messages:?}");
}

/// A row-limited Execute runs the pipeline's fast path, ahead of the
/// dispatcher. The one-value statements drivers send are the dispatcher's
/// to answer: the pipeline takes FROM-less SELECTs now, and evaluated these
/// instead, with another column than Describe reported (`version()` where it
/// said `version`), or failed them (`current_schema` is no function of the
/// engine's).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_one_value_statements_drivers_send_answer_the_same_with_a_row_limit() {
    let server = PgwireTestServer::start().await.expect("server start");
    let mut conn = RawConn::connect(&server).await;
    let version = "PostgreSQL 16.0 (ProximaDB 0.2.0 pgwire compatible)";
    let text = 25;

    for (sql, column, value) in [
        ("SELECT version()", "version", version),
        ("SELECT version() AS server_version", "version", version),
        ("SELECT current_schema()", "current_schema", "public"),
        ("SELECT current_database()", "current_database", "proximadb"),
        ("SELECT current_user", "current_user", "postgres"),
    ] {
        let messages = conn
            .round_trip(&[
                parse(sql, &[]),
                describe(b'S'),
                bind(&[], &[]),
                execute_with_limit(1),
            ])
            .await;
        assert!(first_error(&messages).is_none(), "{sql:?}: {messages:?}");
        assert_eq!(
            row_descriptions(&messages),
            vec![vec![(column.to_string(), text, 0)]],
            "{sql:?}"
        );
        assert_eq!(
            data_rows(&messages),
            vec![vec![Some(value.as_bytes().to_vec())]],
            "{sql:?}"
        );
    }
}
