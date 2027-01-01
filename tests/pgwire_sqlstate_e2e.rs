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
//! A SELECT is never answered with an empty result that reads as success on
//! the relational/constant paths: one that names a relation without a FROM,
//! one that no path serves, and one that is not SQL are errors. (Unserved
//! `pg_catalog`/`information_schema` shortcuts and legacy non-relational store
//! error fallbacks still answer an empty result; see TD-PGEXT-1.) A prepared
//! statement holds at most one non-empty statement, and the settings a SHOW is
//! translated to are read in a validated SHOW's translation alone.
//!
//! The dispatcher's text rules read a statement outside its string literals,
//! quoted identifiers and comments. A value that says `FROM PG_CATALOG` or
//! `version()` is a value: the statement that carries it runs as what it is,
//! and a FROM-less SELECT that carries it is evaluated. A FROM-less SELECT's
//! parameters are typed as its description said, so a client that decodes by
//! Describe(statement) reads what Execute sent.

// An assertion that is a future and is not awaited checks nothing.
#![deny(unused_must_use)]

use std::net::TcpListener;
use std::time::Duration;

use proximadb::core::Config;
use proximadb::database::ProximaDB;
use tempfile::TempDir;
use tokio::time::sleep;
use tokio_postgres::types::Type;

// Keep every ephemeral port bound during database initialization. Picking
// numbers one at a time can hand two services the same port or let another
// fixture claim an endpoint before our background listeners start.
fn reserve_ports() -> std::io::Result<([TcpListener; 4], [u16; 4])> {
    let bind = || TcpListener::bind("127.0.0.1:0");
    let listeners = [bind()?, bind()?, bind()?, bind()?];
    let mut ports = [0; 4];
    for (port, listener) in ports.iter_mut().zip(&listeners) {
        *port = listener.local_addr()?.port();
    }
    Ok((listeners, ports))
}

#[test]
fn fixture_ports_are_distinct_and_reserved_until_server_start() {
    let (_reservations, ports) = reserve_ports().unwrap();
    for (i, port) in ports.into_iter().enumerate() {
        assert!(!ports[..i].contains(&port));
        let competing = TcpListener::bind(("127.0.0.1", port));
        assert!(matches!(competing, Err(e) if e.kind() == std::io::ErrorKind::AddrInUse));
    }
}

struct PgwireTestServer {
    pg_port: u16,
    rest_port: u16,
    db: Option<ProximaDB>,
    _tmp_data: TempDir,
}

impl PgwireTestServer {
    async fn start() -> anyhow::Result<Self> {
        let (reservations, [pg_port, rest_port, grpc_port, flight_port]) = reserve_ports()?;
        let tmp_data = TempDir::new()?;

        let mut config = Config::default();
        config.server.bind_address = "127.0.0.1".to_string();
        config.server.port = rest_port;
        config.server.data_dir = tmp_data.path().to_path_buf();
        config.api.rest_port = rest_port;
        config.api.grpc_port = grpc_port;
        config.api.arrow_flight_port = flight_port;
        config.api.unified_mode = false;
        config.api.pg_port = Some(pg_port);
        config.storage.storage_locations = vec![proximadb::core::config::StorageLocation {
            url: format!("file://{}", tmp_data.path().display()),
            ..Default::default()
        }];
        config.storage.metadata_url = format!("file://{}/metadata", tmp_data.path().display());
        config.storage.wal_config.write_buffer_directory =
            format!("file://{}/wal", tmp_data.path().display());

        let mut db = ProximaDB::new(config).await?;
        drop(reservations);
        db.start().await?;

        let http_client = reqwest::Client::builder()
            .timeout(Duration::from_secs(2))
            .no_proxy()
            .build()?;
        let health_url = format!("http://127.0.0.1:{}/health", rest_port);
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        loop {
            let probe = http_client.get(&health_url).send().await;
            if matches!(&probe, Ok(resp) if resp.status().is_success()) {
                break;
            }
            if std::time::Instant::now() > deadline {
                let last = match probe {
                    Ok(resp) => resp.status().to_string(),
                    Err(error) => format!("{error:?}"),
                };
                anyhow::bail!(
                    "REST health timeout after 20s (rest={rest_port}, pg={pg_port}, \
                     grpc={grpc_port}, flight={flight_port}), last probe {last}"
                );
            }
            sleep(Duration::from_millis(100)).await;
        }
        sleep(Duration::from_millis(200)).await;

        Ok(Self {
            pg_port,
            rest_port,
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

/// One extended-protocol round trip — Parse, text Bind, Execute — that
/// answers no error and exactly `expected` ids in its first column.
async fn assert_bound_ids(
    conn: &mut RawConn,
    sql: &str,
    types: &[Type],
    params: &[Option<&str>],
    expected: &[i64],
) {
    // `ask!` is defined further down; the same round trip, written out.
    let answer = wire_answer(
        &conn
            .round_trip(&[parse(sql, types), bind(params, &[]), execute()])
            .await,
    );
    assert_eq!(answer.error, None, "{sql} ({params:?}): {}", show(&answer));
    assert_eq!(
        answered_ids(sql, &answer.rows),
        expected,
        "{sql} ({params:?})"
    );
}

/// One extended-protocol round trip — Parse, text Bind, Execute — refused
/// with exactly PostgreSQL's code and message.
async fn assert_bound_refused(
    conn: &mut RawConn,
    sql: &str,
    types: &[Type],
    params: &[Option<&str>],
    code: &str,
    message: &str,
) {
    // `ask!` is defined further down; the same round trip, written out.
    let answer = wire_answer(
        &conn
            .round_trip(&[parse(sql, types), bind(params, &[]), execute()])
            .await,
    );
    assert_pg_error(&answer, code, message, &format!("{sql} ({params:?})"));
}

/// One round trip with a single binary parameter that answers exactly
/// `expected` ids.
async fn assert_binary_bound_ids(
    conn: &mut RawConn,
    sql: &str,
    ty: &Type,
    bytes: &[u8],
    expected: &[i64],
) {
    let answer = wire_answer(
        &conn
            .round_trip(&[
                parse(sql, std::slice::from_ref(ty)),
                bind_bytes(&[bytes], 1),
                execute(),
            ])
            .await,
    );
    assert_eq!(answer.error, None, "{sql} ({ty:?}): {}", show(&answer));
    assert_eq!(answered_ids(sql, &answer.rows), expected, "{sql} ({ty:?})");
}

/// The simple protocol refuses `sql` with exactly PostgreSQL's code and
/// message.
async fn assert_simple_refused(
    client: &tokio_postgres::Client,
    sql: &str,
    code: &str,
    message: &str,
) {
    let (got_code, got) = simple_error(client, sql).await;
    assert_eq!(got_code, code, "{sql}: {got}");
    assert_eq!(pg_message(&got), message, "{sql}");
}

/// `q7 (id INT PRIMARY KEY, i INT, s SMALLINT, b BIGINT)` with rows 1..3.
async fn seed_q7(client: &tokio_postgres::Client) -> String {
    let q = unique("q7");
    client
        .batch_execute(&format!(
            "CREATE TABLE {q} (id INT PRIMARY KEY, i INT, s SMALLINT, b BIGINT); \
             INSERT INTO {q} VALUES (1,1,1,1),(2,2,2,2),(3,3,3,3)"
        ))
        .await
        .expect("table");
    q
}

/// `c1` back to its one row `(1, 10, 'orig')`.
async fn reseed_c1(client: &tokio_postgres::Client, c: &str, seed: &str) {
    client
        .batch_execute(&format!("DELETE FROM {c} WHERE id <= 2; {seed}"))
        .await
        .expect("reseed");
}

/// The answer's error as (SQLSTATE, PostgreSQL's message without the wire's
/// own prefix), for the tests of the post-merge review of #2738.
fn pg_error(answer: &Answer) -> Option<(String, String)> {
    answer
        .error
        .as_ref()
        .map(|(code, message)| (code.clone(), pg_message(message).to_string()))
}

/// The answer was refused with exactly PostgreSQL's code and message.
fn assert_pg_error(answer: &Answer, code: &str, message: &str, what: &str) {
    assert_eq!(
        pg_error(answer),
        Some((code.to_string(), message.to_string())),
        "{what}: {}",
        show(answer)
    );
}

/// An error message without the wire's own prefix (`execution failed: `,
/// `Insert failed: `, `Update failed: `, `Delete failed: `), as the tests of
/// the post-merge review of #2738 compare it to PostgreSQL's words.
fn pg_message(message: &str) -> &str {
    for prefix in [
        "execution failed: ",
        "Insert failed: ",
        "Update failed: ",
        "Delete failed: ",
    ] {
        if let Some(rest) = message.strip_prefix(prefix) {
            return rest;
        }
    }
    message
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
        "-- c\nSELECT 1".to_owned(),
        "/* c */ SELECT 1".to_owned(),
        "(SELECT 1)".to_owned(),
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
    // Two integer literals add as integers: past the width is 22003.
    let (code, message) = simple_error(&client, "SELECT 2147483647 + 1").await;
    assert_eq!(code, "22003", "{message}");
    assert_eq!(message, "integer out of range");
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
    // the column is typed by the parameter type (a FROM-less SELECT binds its
    // parameters as literals of their declared/inferred SQL types). An explicit
    // cast (`$1::INTEGER`) also types an undeclared parameter.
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
/// empty result that reads as a successful query. An incomplete FROM clause
/// raises 42601 and an unsupported parenthesized source raises 0A000.
/// The legacy reader accepts whitespace and comments around a named source.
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

    for sql in [
        format!("SELECT id FROM {table}"),
        format!("SELECT id FROM\t{table}"),
        format!("SELECT id FROM/* c */{table}"),
        format!("SELECT id FROM\n\t{table}"),
    ] {
        let (columns, rows) = simple_answer(&client, &sql).await;
        assert_eq!(columns, ["id"], "{sql:?}");
        assert_eq!(rows, vec![vec![Some("1".to_string())]], "{sql:?}");
        let rows = client.query(&sql, &[]).await.expect("named table read");
        assert_eq!(rows.len(), 1, "{sql:?}");
        assert_eq!(
            returned(&rows[0]),
            vec![("id".to_string(), Type::INT4)],
            "{sql:?}"
        );
        assert_eq!(rows[0].get::<_, i32>(0), 1, "{sql:?}");
    }

    let sql = format!("SELECT id FROM({table})");
    let (code, message) = simple_error(&client, &sql).await;
    assert_eq!(code, "0A000", "{sql:?}: {message}");
    assert!(message.contains("served by no path"), "{sql:?}: {message}");
    let (code, message) = db_error(client.query(&sql, &[]).await, &sql);
    assert_eq!(code, "0A000", "{sql:?}: {message}");
    assert!(message.contains("served by no path"), "{sql:?}: {message}");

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
        ("SHOW search_path", "search_path", "\"$user\", public"),
        ("SHOW server_encoding", "server_encoding", "UTF8"),
        ("SHOW client_encoding", "client_encoding", "UTF8"),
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

/// Parse, into the statement `name`, with the parameter types given by OID.
fn parse_named(name: &str, query: &str, param_types: &[Type]) -> (u8, Vec<u8>) {
    let mut body = cstr(name);
    body.extend(cstr(query));
    put_i16(&mut body, param_types.len() as i16);
    for ty in param_types {
        put_i32(&mut body, ty.oid() as i32);
    }
    (b'P', body)
}

/// Describe the statement `b'S'` or the portal `b'P'` called `name`.
fn describe_named(kind: u8, name: &str) -> (u8, Vec<u8>) {
    let mut body = vec![kind];
    body.extend(cstr(name));
    (b'D', body)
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

/// A statement that carries a catalog's words in a value is what it is.
/// Read as words, they took `INSERT … VALUES (1, 'FROM PG_CATALOG.x')` for
/// a catalog query: it was acknowledged and not run, and an INSERT or an
/// UPDATE carrying `version()` answered the version string. A FROM-less
/// SELECT that carries them is evaluated, on every path, where the
/// shortcuts answered it empty and a row-limited Execute sent a row after
/// an empty RowDescription. A SELECT of a catalog relation is still one.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_value_that_names_a_catalog_or_a_setting_is_a_value() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let table = unique("values_t");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, name TEXT); \
             INSERT INTO {table} (id, name) VALUES (1, 'a'), (2, 'b'), (3, 'c')"
        ))
        .await
        .expect("create and fill table");
    let count = |rows: &[tokio_postgres::Row]| rows[0].get::<_, i64>(0);

    // A write that carries the words in a value runs.
    let sql = format!("INSERT INTO {table} (id, name) VALUES (10, 'FROM PG_CATALOG.x')");
    client
        .execute(&sql, &[])
        .await
        .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
    let sql = format!("INSERT INTO {table} (id, name) VALUES (20, 'version()')");
    client
        .execute(&sql, &[])
        .await
        .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
    let sql = "INSERT INTO pg_values (id, name) VALUES (30, 'see from information_schema.tables')"
        .replace("pg_values", &table);
    client
        .execute(&sql, &[])
        .await
        .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
    let sql = format!("UPDATE {table} SET name = 'version()' WHERE id = 1");
    client
        .execute(&sql, &[])
        .await
        .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
    let sql = format!("DELETE FROM {table} WHERE name = 'FROM PG_CATALOG.x' -- version()");
    client
        .execute(&sql, &[])
        .await
        .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
    let rows = client
        .query(
            &format!("SELECT count(*) FROM {table} WHERE id IN (1, 20, 30)"),
            &[],
        )
        .await
        .expect("count");
    assert_eq!(count(&rows), 3, "the writes ran");

    // A read that carries them in a value reads the table.
    let (_, rows) = simple_answer(
        &client,
        &format!("SELECT id FROM {table} WHERE name <> 'FROM PG_CATALOG.x'"),
    )
    .await;
    let mut ids: Vec<String> = rows
        .into_iter()
        .map(|row| row[0].clone().expect("an id"))
        .collect();
    ids.sort();
    assert_eq!(ids, vec!["1", "2", "20", "3", "30"]);

    // Over the extended protocol too, where Parse describes the statement:
    // the column is the table's, and the rows follow.
    let sql = format!("SELECT id FROM {table} WHERE name <> 'FROM PG_CATALOG.x'");
    let statement = client
        .prepare(&sql)
        .await
        .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
    assert_eq!(
        described(&statement),
        vec![("id".to_string(), Type::INT4)],
        "{sql}"
    );
    let rows = client.query(&statement, &[]).await.expect("{sql}");
    assert_eq!(rows.len(), 5, "{sql}");

    // A write against a catalog relation is an error: never the catalog's
    // listing, never an empty result that reads as a done write.
    for sql in [
        "UPDATE information_schema.tables SET table_name = 'x'",
        "DELETE FROM information_schema.tables",
        "INSERT INTO information_schema.tables (table_name) VALUES ('x')",
        "INSERT INTO pg_catalog.pg_index (indexrelid) VALUES (1)",
        "WITH c AS (SELECT 1) DELETE FROM information_schema.tables",
    ] {
        let (code, message) = db_error(client.execute(sql, &[]).await, sql);
        assert_ne!(code, "", "{sql}: {message}");
    }

    // A FROM-less SELECT that carries them is evaluated, on both protocols.
    for (sql, value) in [
        (
            "SELECT 'FROM pg_catalog.pg_class'",
            "FROM pg_catalog.pg_class",
        ),
        (
            "SELECT 'FROM INFORMATION_SCHEMA.tables'",
            "FROM INFORMATION_SCHEMA.tables",
        ),
        ("SELECT 'pg_catalog.pg_index'", "pg_catalog.pg_index"),
        ("SELECT 'pg_settings'", "pg_settings"),
        ("SELECT ' from pg_class'", " from pg_class"),
        ("SELECT upper('FROM PG_CATALOG')", "FROM PG_CATALOG"),
        ("SELECT 'version()'", "version()"),
    ] {
        let (_, rows) = simple_answer(&client, sql).await;
        assert_eq!(rows, vec![vec![Some(value.to_string())]], "{sql:?}");
        let rows = extended(&client, sql, &[], &[]).await;
        assert_eq!(rows.len(), 1, "{sql:?}");
        assert_eq!(rows[0].get::<_, String>(0), value, "{sql:?}");
    }
    let (_, rows) = simple_answer(&client, "SELECT 1 WHERE 'a' <> 'FROM PG_CATALOG'").await;
    assert_eq!(rows, vec![vec![Some("1".to_string())]]);

    // A name that merely contains a setting's is a column: `SELECT current_user_id + 1`
    // was answered with `postgres`.
    for sql in [
        "SELECT current_user_id + 1".to_string(),
        format!("SELECT current_user_id FROM {table}"),
    ] {
        let (code, message) = simple_error(&client, &sql).await;
        assert_eq!(code, "42703", "{sql}: {message}");
    }

    // With a row limit too: the row, under the column Describe reported.
    let mut conn = RawConn::connect(&server).await;
    let sql = "SELECT 'FROM pg_catalog.pg_class' AS said";
    let messages = conn
        .round_trip(&[
            parse(sql, &[]),
            describe(b'S'),
            bind(&[], &[]),
            execute_with_limit(1),
        ])
        .await;
    assert!(first_error(&messages).is_none(), "{messages:?}");
    assert_eq!(
        row_descriptions(&messages),
        vec![vec![("said".to_string(), 25, 0)]],
        "{messages:?}"
    );
    assert_eq!(
        data_rows(&messages),
        vec![vec![Some(b"FROM pg_catalog.pg_class".to_vec())]]
    );

    // A SELECT of a catalog relation is still answered as one: the listing
    // the catalog service serves, or, for one it does not, the empty result
    // the dispatcher has always answered.
    client
        .simple_query("SELECT table_name FROM information_schema.tables")
        .await
        .expect("information_schema.tables is the catalog service's");
    let (names, rows) = simple_answer(&client, "SELECT * FROM pg_catalog.pg_type").await;
    assert!(
        names.iter().any(|name| name == "typname") && !rows.is_empty(),
        "{names:?} {rows:?}"
    );
    let (names, rows) = simple_answer(&client, "SELECT * FROM information_schema.routines").await;
    assert!(names.is_empty() && rows.is_empty(), "{names:?} {rows:?}");
}

/// pgwire's own one-value answers are for the statements drivers send,
/// whole. A statement that only mentions the function is not one of them.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_one_value_answer_is_for_the_whole_statement() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let table = unique("whole_t");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, name TEXT); \
             INSERT INTO {table} (id, name) VALUES (1, 'a')"
        ))
        .await
        .expect("create and fill table");

    let rows = extended(&client, "SELECT 1, version()", &[], &[]).await;
    assert_eq!(rows[0].columns().len(), 2, "{:?}", returned(&rows[0]));

    // A predicate of the table's column against the value reads the table.
    let sql = format!("SELECT id FROM {table} WHERE name <> 'version()'");
    let (_, rows) = simple_answer(&client, &sql).await;
    assert_eq!(rows, vec![vec![Some("1".to_string())]]);
    let sql = format!("SELECT id FROM {table} WHERE name = 'version()'");
    let (_, rows) = simple_answer(&client, &sql).await;
    assert!(rows.is_empty(), "{rows:?}");

    let sql = format!("INSERT INTO {table} (id, name) VALUES (2, 'version()')");
    client
        .execute(&sql, &[])
        .await
        .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
    let rows = client
        .query(&format!("SELECT count(*) FROM {table}"), &[])
        .await
        .expect("count");
    assert_eq!(rows[0].get::<_, i64>(0), 2);
}

/// A FROM-less SELECT's parameters are typed as the client declared them,
/// at Parse and at Bind alike. Planned with NULL parameters and bound with
/// text literals, `SELECT $1 UNION ALL SELECT $2::BIGINT` was described
/// `bigint` and sent as text, and a client that decodes by the description
/// read other numbers. Where the bound statement's types still differ from
/// the described ones, Execute is refused rather than sending such cells.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_from_less_select_sends_what_its_description_said() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let int8 = Type::INT8;

    let statement = client
        .prepare_typed(
            "SELECT $1 UNION ALL SELECT $2::BIGINT",
            &[Type::INT8, Type::INT8],
        )
        .await
        .expect("prepare");
    // PostgreSQL names the column `?column?`; the engine named it after the
    // NULL the parameter was planned as.
    assert_eq!(
        described(&statement),
        vec![("?column?".to_string(), int8.clone())]
    );
    let rows = client
        .query(&statement, &[&12_345_678i64, &87_654_321i64])
        .await
        .expect("the cells are of the described type");
    let mut got: Vec<i64> = rows.iter().map(|row| row.get(0)).collect();
    got.sort_unstable();
    assert_eq!(got, vec![12_345_678, 87_654_321]);

    // A type that follows from a value in any other branch of the plan.
    let statement = client
        .prepare_typed(
            "SELECT CASE $1::INTEGER WHEN 1 THEN 1.5 ELSE $2 END",
            &[Type::INT4, Type::FLOAT8],
        )
        .await
        .expect("prepare");
    assert_eq!(
        described(&statement)
            .iter()
            .map(|(_, ty)| ty.clone())
            .collect::<Vec<_>>(),
        vec![Type::FLOAT8]
    );
    for (when, otherwise, value) in [(1, 2.25f64, 1.5f64), (2, 2.25f64, 2.25f64)] {
        let rows = client
            .query(&statement, &[&when, &otherwise])
            .await
            .expect("the cells are of the described type");
        assert_eq!(rows[0].get::<_, f64>(0), value);
    }

    // A typed parameter is a literal of its type.
    let rows = extended(&client, "SELECT $1 + 1", &[Type::INT4], &[&41i32]).await;
    assert_eq!(rows[0].get::<_, i64>(0), 42);

    // Undeclared, a parameter is typed as PostgreSQL types it: the set
    // operation's common type (PostgreSQL 19.0: int8, int8) and the
    // description says so.
    let statement = client
        .prepare("SELECT $1 UNION ALL SELECT $2::BIGINT")
        .await
        .expect("prepare undeclared");
    assert_eq!(
        statement.params(),
        &[Type::INT8, Type::INT8],
        "undeclared parameters take the set operation's common type"
    );
    assert_eq!(
        described(&statement)
            .iter()
            .map(|(_, ty)| ty.clone())
            .collect::<Vec<_>>(),
        vec![Type::INT8]
    );
    let rows = client
        .query(&statement, &[&12i64, &34i64])
        .await
        .expect("bigint cells");
    let mut got: Vec<i64> = rows.iter().map(|row| row.get::<_, i64>(0)).collect();
    got.sort();
    assert_eq!(got, vec![12, 34]);

    // A parameter alone: described with its type, and of it.
    let statement = client
        .prepare_typed("SELECT $1", &[Type::INT8])
        .await
        .expect("prepare");
    assert_eq!(
        described(&statement)
            .iter()
            .map(|(_, ty)| ty.clone())
            .collect::<Vec<_>>(),
        vec![Type::INT8]
    );
    let rows = client
        .query(&statement, &[&5i64])
        .await
        .expect("the cell is of the described type");
    assert_eq!(rows[0].get::<_, i64>(0), 5);

    // The portal's description agrees with the statement's.
    let mut conn = RawConn::connect(&server).await;
    let messages = conn
        .round_trip(&[
            parse(
                "SELECT $1 UNION ALL SELECT $2::BIGINT",
                &[Type::INT8, Type::INT8],
            ),
            describe(b'S'),
            bind(&[Some("7"), Some("8")], &[]),
            describe(b'P'),
            execute(),
        ])
        .await;
    let shapes = row_descriptions(&messages);
    assert_eq!(shapes.len(), 2, "{messages:?}");
    assert_eq!(
        types_and_formats(&shapes[0]),
        vec![(int8.oid() as i32, 0)],
        "{shapes:?}"
    );
    assert_eq!(
        types_and_formats(&shapes[1]),
        vec![(int8.oid() as i32, 0)],
        "{shapes:?}"
    );
    let mut cells: Vec<Vec<u8>> = data_rows(&messages)
        .into_iter()
        .map(|row| row[0].clone().expect("a cell"))
        .collect();
    cells.sort();
    assert_eq!(cells, vec![b"7".to_vec(), b"8".to_vec()]);

    // Where the bound statement's type still differs from the described
    // one, Execute is refused: a client reading by the description would
    // read other values. A bytea parameter has no SQL type here to be made
    // a literal of, so it stays text: planned it is NULL beside an integer,
    // and bound it is text beside one.
    let sql = "SELECT $1 UNION ALL SELECT 2";
    let messages = conn
        .round_trip(&[
            parse(sql, &[Type::BYTEA]),
            describe(b'S'),
            bind(&[Some("\\xDEADBEEF")], &[]),
            execute(),
        ])
        .await;
    assert_eq!(
        types_and_formats(&row_descriptions(&messages)[0]),
        vec![(Type::INT8.oid() as i32, 0)],
        "{messages:?}"
    );
    assert_eq!(
        first_error(&messages),
        Some((
            "0A000".to_string(),
            "cached plan must not change result type".to_string()
        )),
        "{messages:?}"
    );
    assert!(data_rows(&messages).is_empty(), "{messages:?}");
}

/// ROLLBACK and COMMIT sent through a portal end a failed transaction, as
/// they do when sent simply. The portal's gate answered every statement of
/// a failed transaction 25P02, control statements included, so a client
/// that sends them through Parse, Bind and Execute could never leave it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rollback_sent_through_a_portal_ends_a_failed_transaction() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    for control in ["ROLLBACK", "COMMIT"] {
        client.execute("BEGIN", &[]).await.expect("BEGIN");
        let (code, _) = db_error(client.query("SELECT 1/0", &[]).await, "SELECT 1/0");
        assert_eq!(code, "22012");
        let (code, message) = db_error(client.query("SELECT 1", &[]).await, "SELECT 1");
        assert_eq!(code, "25P02", "{message}");
        client
            .execute(control, &[])
            .await
            .unwrap_or_else(|e| panic!("{control} through a portal: {e:?}"));
        let rows = client
            .query("SELECT 1", &[])
            .await
            .expect("a new statement runs");
        assert_eq!(rows[0].get::<_, i64>(0), 1);
    }
}

/// A portal that was never bound and a statement that was never parsed are
/// errors, as in PostgreSQL. An Execute for the unnamed portal answered
/// `SELECT 0`, and a Bind of the unnamed statement answered BindComplete
/// and left no portal.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_unbound_portal_and_an_unparsed_statement_are_errors() {
    let server = PgwireTestServer::start().await.expect("server start");
    let mut conn = RawConn::connect(&server).await;

    let messages = conn.round_trip(&[execute()]).await;
    assert_eq!(
        first_error(&messages),
        Some((
            "34000".to_string(),
            "portal \"\" does not exist".to_string()
        )),
        "{messages:?}"
    );
    let messages = conn.round_trip(&[bind(&[], &[]), execute()]).await;
    assert_eq!(
        first_error(&messages),
        Some((
            "26000".to_string(),
            "prepared statement \"\" does not exist".to_string()
        )),
        "{messages:?}"
    );

    // The connection goes on, and a bound portal still runs.
    let messages = conn
        .round_trip(&[parse("SELECT 1", &[]), bind(&[], &[]), execute()])
        .await;
    assert!(first_error(&messages).is_none(), "{messages:?}");
    assert_eq!(data_rows(&messages), vec![vec![Some(b"1".to_vec())]]);
}

/// A statement may name at most as many parameters as a Bind message can
/// carry. Each one was given a type at Parse, one allocation per index:
/// `SELECT $50000000` made the server grow 3.8 GB to answer it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_statement_naming_more_parameters_than_a_bind_can_carry_is_refused() {
    let server = PgwireTestServer::start().await.expect("server start");
    let mut conn = RawConn::connect(&server).await;
    let messages = conn
        .round_trip(&[parse("SELECT $65536", &[]), describe(b'S')])
        .await;
    assert_eq!(
        first_error(&messages),
        Some((
            "54000".to_string(),
            "number of parameters must be between 0 and 65535".to_string()
        )),
        "{messages:?}"
    );
    let messages = conn
        .round_trip(&[parse("SELECT $50000000", &[]), describe(b'S')])
        .await;
    assert_eq!(
        first_error(&messages).map(|(code, _)| code),
        Some("54000".to_string()),
        "{messages:?}"
    );
}

// ─── Round 6: the reviewer's corpus ────────────────────────────────────────
// Every statement here is one an independent review sent to the server on
// `e0df9f674`; PostgreSQL 14.25's answer to each is the expectation (read over
// the same messages with a raw frontend client).

/// One extended-protocol round trip as a test reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Answer {
    /// The fields of every RowDescription, in order (the statement's, then
    /// the portal's).
    shapes: Vec<Vec<(String, i32, i16)>>,
    rows: Vec<Vec<Option<String>>>,
    /// The ParameterDescription's count, as the sixteen bits came.
    parameter_count: Option<usize>,
    /// CommandComplete tags, in order.
    tags: Vec<String>,
    /// The SQLSTATE and message of the first ErrorResponse.
    error: Option<(String, String)>,
    /// A PortalSuspended came.
    suspended: bool,
    /// An EmptyQueryResponse came.
    empty: bool,
    /// ReadyForQuery's status byte.
    ready: char,
}

fn wire_answer(messages: &[(u8, Vec<u8>)]) -> Answer {
    Answer {
        shapes: row_descriptions(messages),
        rows: data_rows(messages)
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|cell| cell.map(|bytes| String::from_utf8_lossy(&bytes).into_owned()))
                    .collect()
            })
            .collect(),
        parameter_count: messages
            .iter()
            .find(|(tag, _)| *tag == b't')
            .map(|(_, body)| u16::from_be_bytes([body[0], body[1]]) as usize),
        tags: messages
            .iter()
            .filter(|(tag, _)| *tag == b'C')
            .map(|(_, body)| String::from_utf8_lossy(&body[..body.len() - 1]).into_owned())
            .collect(),
        error: first_error(messages),
        suspended: messages.iter().any(|(tag, _)| *tag == b's'),
        empty: messages.iter().any(|(tag, _)| *tag == b'I'),
        ready: messages
            .iter()
            .find(|(tag, _)| *tag == b'Z')
            .map_or('?', |(_, body)| body[0] as char),
    }
}

const TEXT_OID: i32 = 25;
const INT4_OID: i32 = 23;
const INT8_OID: i32 = 20;
const SERVER_VERSION: &str = "PostgreSQL 16.0 (ProximaDB 0.2.0 pgwire compatible)";

/// Both descriptions name `columns` (all text), and one row of one text
/// cell came: a value the dispatcher answers itself.
fn one_value(
    answer: &Answer,
    column: &str,
    value: &str,
    expected_shapes: usize,
) -> Result<(), String> {
    let shape = vec![(column.to_string(), TEXT_OID, 0)];
    if let Some((code, message)) = &answer.error {
        return Err(format!("error {code}: {message}"));
    }
    if answer.shapes != vec![shape; expected_shapes] {
        return Err(format!("described {:?}", answer.shapes));
    }
    if answer.rows != vec![vec![Some(value.to_string())]] {
        return Err(format!("rows {:?}", answer.rows));
    }
    Ok(())
}

/// An `Answer` from one extended-protocol round trip.
macro_rules! ask {
    ($conn:expr, $($message:expr),* $(,)?) => {{
        let messages = $conn.round_trip(&[$($message),*]).await;
        wire_answer(&messages)
    }};
}

/// The rows of a simple-protocol answer and its first error.
async fn simple(client: &tokio_postgres::Client, sql: &str) -> Answer {
    let messages = client.simple_query(sql).await;
    match messages {
        Ok(messages) => Answer {
            shapes: messages
                .iter()
                .filter_map(|message| match message {
                    tokio_postgres::SimpleQueryMessage::RowDescription(fields) => Some(
                        fields
                            .iter()
                            .map(|field| (field.name().to_string(), TEXT_OID, 0i16))
                            .collect(),
                    ),
                    _ => None,
                })
                .collect(),
            rows: simple_rows(&messages),
            parameter_count: None,
            tags: messages
                .iter()
                .filter_map(|message| match message {
                    tokio_postgres::SimpleQueryMessage::CommandComplete(n) => Some(n.to_string()),
                    _ => None,
                })
                .collect(),
            error: None,
            suspended: false,
            empty: false,
            ready: 'I',
        },
        Err(error) => Answer {
            shapes: Vec::new(),
            rows: Vec::new(),
            parameter_count: None,
            tags: Vec::new(),
            error: error
                .as_db_error()
                .map(|db| (db.code().code().to_string(), db.message().to_string()))
                .or_else(|| Some(("".to_string(), error.to_string()))),
            suspended: false,
            empty: false,
            ready: 'I',
        },
    }
}

/// A table with the columns a driver's word can hide in, filled with two
/// rows.
async fn seed_look_alikes(client: &tokio_postgres::Client) -> String {
    let table = unique("words_t");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, secret TEXT, current_user_id INT, session_user_name TEXT); \
             INSERT INTO {table} (id, secret, current_user_id, session_user_name) VALUES \
             (1, 'top_secret', 7, 'alice'), (2, 'second_secret', 8, 'bob')"
        ))
        .await
        .expect("create and fill table");
    table
}

fn show(answer: &Answer) -> String {
    format!("{answer:?}")
}

/// Check driver probes on both wire protocols, including a paged portal.
async fn check_session_answer(
    client: &tokio_postgres::Client,
    conn: &mut RawConn,
    sql: &str,
    column: &str,
    value: &str,
    failures: &mut Vec<String>,
) {
    let described = ask!(
        conn,
        parse(sql, &[]),
        describe(b'S'),
        bind(&[], &[]),
        describe(b'P'),
        execute()
    );
    let limited = ask!(
        conn,
        parse(sql, &[]),
        describe(b'S'),
        bind(&[], &[]),
        execute_with_limit(1)
    );
    for (path, answer, shapes) in [
        ("extended", described, 2),
        ("row-limited", limited, 1),
        ("simple", simple(client, sql).await, 1),
    ] {
        if let Err(failure) = one_value(&answer, column, value, shapes) {
            failures.push(format!("{path} {sql:?}: {failure}"));
        }
    }
}

/// The one-value statements drivers send are answered whole, however they
/// are written: schema-qualified (`SELECT pg_catalog.version()`, SQLAlchemy's
/// and psycopg 2's startup query) and with an alias (`AS v`), with the alias as
/// the column, on both protocols and under a row limit. Whole-statement text
/// rules answered `42883` for the qualified ones and the engine's own version
/// string for the aliased one.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_one_value_statements_drivers_send_accept_a_qualification_and_an_alias() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let mut failures = Vec::new();
    for (sql, column, value) in [
        ("SELECT version()", "version", SERVER_VERSION),
        ("SELECT pg_catalog.version()", "version", SERVER_VERSION),
        ("SELECT version() AS v", "v", SERVER_VERSION),
        ("SELECT version() \"my_ver\"", "my_ver", SERVER_VERSION),
        ("SELECT current_schema()", "current_schema", "public"),
        (
            "SELECT pg_catalog.current_schema()",
            "current_schema",
            "public",
        ),
        ("SELECT current_schema() AS s", "s", "public"),
        ("SELECT current_database()", "current_database", "proximadb"),
        (
            "SELECT pg_catalog.current_database()",
            "current_database",
            "proximadb",
        ),
        ("SELECT current_database() AS db", "db", "proximadb"),
        ("SELECT current_user", "current_user", "postgres"),
        ("SELECT session_user", "session_user", "postgres"),
        ("SELECT current_user AS u", "u", "postgres"),
        ("SELECT session_user AS su", "su", "postgres"),
        (
            "SELECT pg_catalog.session_user()",
            "session_user",
            "postgres",
        ),
    ] {
        check_session_answer(&client, &mut conn, sql, column, value, &mut failures).await;
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));

    // A name that merely contains the function's or `pg_settings` is a column
    // or table of the user's: described with its column and paged with a row
    // limit (substring rules read `current_user_id` as `current_user` and
    // `my_pg_settings` as `pg_settings`).
    let table = seed_look_alikes(&client).await;
    let pg_settings_table = unique("my_pg_settings");
    client
        .batch_execute(&format!(
            "CREATE TABLE {pg_settings_table} (id INT PRIMARY KEY); \
             INSERT INTO {pg_settings_table} (id) VALUES (1), (2)"
        ))
        .await
        .expect("create my_pg_settings table");
    for sql in [
        format!("SELECT current_user_id FROM {table}"),
        format!("SELECT session_user_name FROM {table}"),
        format!("SELECT id FROM {pg_settings_table}"),
        format!("SELECT id FROM {table} WHERE secret <> 'version()'"),
    ] {
        let answer = ask!(
            conn,
            parse(&sql, &[]),
            describe(b'S'),
            bind(&[], &[]),
            execute()
        );
        let expected = if sql.contains("current_user_id") {
            vec![("current_user_id".to_string(), INT4_OID, 0)]
        } else if sql.contains("session_user_name") {
            vec![("session_user_name".to_string(), TEXT_OID, 0)]
        } else {
            vec![("id".to_string(), INT4_OID, 0)]
        };
        if answer.shapes != vec![expected] || answer.rows.len() != 2 || answer.error.is_some() {
            failures.push(format!("{sql:?}: {}", show(&answer)));
        }
        let limited = ask!(
            conn,
            parse(&sql, &[]),
            describe(b'S'),
            bind(&[], &[]),
            execute_with_limit(1)
        );
        if !limited.suspended || limited.rows.len() != 1 || limited.shapes.is_empty() {
            failures.push(format!("row-limited {sql:?}: {}", show(&limited)));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The two `pg_settings` lookups drivers make (`max_index_keys`, SQLAlchemy's;
/// `default_transaction_isolation`, every Python driver's) answer their value.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_two_settings_lookups_answer_their_value_on_both_protocols() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let mut failures = Vec::new();
    for (sql, value) in [
        (
            "SELECT setting FROM pg_catalog.pg_settings WHERE name = 'max_index_keys'",
            "32",
        ),
        (
            "SELECT setting FROM pg_catalog.pg_settings WHERE name = 'default_transaction_isolation'",
            "read committed",
        ),
        (
            "SELECT setting FROM pg_settings WHERE name = 'max_index_keys'",
            "32",
        ),
    ] {
        check_session_answer(&client, &mut conn, sql, "setting", value, &mut failures).await;
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A statement that only looks like a one-value statement is the engine's:
/// PostgreSQL answers each of these with a syntax error (42601), a missing
/// column (42703), or the literal aliased by the word (`SELECT 'hello'
/// current_user` is `'hello'` under `current_user`). Blanket text rules
/// answered the version or the user for them.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_statement_that_only_looks_like_a_one_value_statement_is_the_engines() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let table = seed_look_alikes(&client).await;
    let mut failures = Vec::new();
    let replaced = |sql: &str| sql.replace("words_t", &table);
    for (sql, code) in [
        ("SELECT 'hello' version()", "42601"),
        ("SELECT version() 'garbage'", "42601"),
        ("'garbage' SELECT version()", "42601"),
        ("SELECT session_user()", "42601"),
        ("SELECT \"foo\" current_user", "42703"),
        ("SELECT \"current_user\"", "42703"),
        ("'garbage' SELECT * FROM pg_catalog.pg_type", "42601"),
        ("'garbage' SELECT id FROM words_t", "42601"),
    ] {
        let sql = replaced(sql);
        let extended = ask!(
            conn,
            parse(&sql, &[]),
            describe(b'S'),
            bind(&[], &[]),
            execute()
        );
        if extended.error.as_ref().map(|(code, _)| code.as_str()) != Some(code)
            || !extended.rows.is_empty()
        {
            failures.push(format!("extended {sql:?}: {}", show(&extended)));
        }
        let simple = simple(&client, &sql).await;
        if simple.error.as_ref().map(|(code, _)| code.as_str()) != Some(code)
            || !simple.rows.is_empty()
        {
            failures.push(format!("simple {sql:?}: {}", show(&simple)));
        }
    }
    // `SELECT 'hello' current_user`: the literal, under the alias.
    let sql = "SELECT 'hello' current_user";
    let extended = ask!(
        conn,
        parse(sql, &[]),
        describe(b'S'),
        bind(&[], &[]),
        execute()
    );
    let simple = simple(&client, sql).await;
    for (protocol, answer) in [("extended", extended), ("simple", simple)] {
        if answer.error.is_some()
            || answer.rows != vec![vec![Some("hello".to_string())]]
            || answer.shapes != vec![vec![("current_user".to_string(), TEXT_OID, 0)]]
        {
            failures.push(format!("{protocol} {sql:?}: {}", show(&answer)));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A literal, a comment or a dollar-quoted string that never ends is a syntax
/// error (42601), never an answer read off the raw text: the catalog's rows
/// for `SELECT ' FROM pg_catalog.pg_type`, an empty result for a `SELECT`
/// whose comment is not closed, and no statement count for a Parse message.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_unterminated_literal_comment_or_dollar_quote_is_a_syntax_error() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let mut failures = Vec::new();
    for sql in [
        "SELECT ' FROM pg_catalog.pg_type",
        "SELECT $a$ FROM information_schema.tables",
        "SELECT 'FROM PG_CATALOG.x",
        "SELECT /* FROM PG_CATALOG",
        "SELECT * FROM pg_catalog.pg_type WHERE typname = 'a",
        "INSERT INTO t VALUES (1, 'a",
        "\"unterminated",
    ] {
        for (protocol, answer) in [
            (
                "extended",
                ask!(
                    conn,
                    parse(sql, &[]),
                    describe(b'S'),
                    bind(&[], &[]),
                    execute()
                ),
            ),
            ("simple", simple(&client, sql).await),
        ] {
            if answer.error.as_ref().map(|(code, _)| code.as_str()) != Some("42601")
                || !answer.rows.is_empty()
            {
                failures.push(format!("{protocol} {sql:?}: {}", show(&answer)));
            }
        }
    }
    // Two statements in one Parse: the second does not tokenize. One error,
    // and the statement count is not skipped for it.
    let answer = ask!(
        conn,
        parse("SELECT 1; SELECT ' FROM pg_class", &[]),
        describe(b'S'),
        bind(&[], &[]),
        execute()
    );
    if answer.error.as_ref().map(|(code, _)| code.as_str()) != Some("42601")
        || !answer.rows.is_empty()
    {
        failures.push(format!(
            "two statements, second unterminated: {}",
            show(&answer)
        ));
    }
    // The simple protocol: PostgreSQL parses the whole message first, so a
    // syntax error anywhere runs nothing.
    let answer = simple(&client, "SELECT 1; SELECT ' FROM pg_class").await;
    if answer.error.as_ref().map(|(code, _)| code.as_str()) != Some("42601")
        || !answer.rows.is_empty()
    {
        failures.push(format!("simple batch: {}", show(&answer)));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A table named in quotes keeps its statement a single-table read: with the
/// name blanked, `FROM "t" WHERE id IN (1, 2)` read as a comma-separated table
/// list and was refused 0A000.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_quoted_table_name_does_not_turn_the_where_clause_into_a_table_list() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let table = seed_look_alikes(&client).await;
    let mut failures = Vec::new();
    let two = vec![vec![Some("1".to_string())], vec![Some("2".to_string())]];
    for sql in [
        format!("SELECT id FROM \"{table}\" WHERE id IN (1, 2)"),
        format!("SELECT id FROM {table} WHERE secret IN ('top_secret', 'second_secret')"),
        format!("SELECT id FROM \"{table}\" WHERE id IN (1, 2) -- a, comment"),
    ] {
        let expected = vec![vec![("id".to_string(), INT4_OID, 0)]];
        let mut extended = ask!(
            conn,
            parse(&sql, &[]),
            describe(b'S'),
            bind(&[], &[]),
            execute()
        );
        extended.rows.sort();
        if extended.error.is_some() || extended.rows != two || extended.shapes != expected {
            failures.push(format!("extended {sql:?}: {}", show(&extended)));
        }
        let mut simple = simple(&client, &sql).await;
        simple.rows.sort();
        if simple.error.is_some() || simple.rows != two {
            failures.push(format!("simple {sql:?}: {}", show(&simple)));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A parameter is a `$N` outside every literal, comment and quoted name. The
/// text scan read `$100000` in a literal and a comment (refusing the statement
/// at Parse), and the hand-written quote tracking of the substitution
/// replaced `$1` inside a dollar-quoted string, lost it after an apostrophe in
/// a comment, and mis-read `E'it\'s $1'`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_parameter_is_a_placeholder_outside_literals_comments_and_quoted_names() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let table = seed_look_alikes(&client).await;
    let mut failures = Vec::new();
    let int4 = [Type::INT4];

    // No parameter where a literal or a comment says `$N`: the statement has
    // none, and the literal is its value.
    for (sql, value) in [
        ("SELECT '$100000'", "$100000"),
        ("SELECT 1 -- $100000", "1"),
        ("SELECT $$cost $75000$$", "cost $75000"),
    ] {
        let types: &[Type] = &[];
        let extended = ask!(
            conn,
            parse(sql, types),
            describe(b'S'),
            bind(&[], &[]),
            execute()
        );
        let expected = vec![("s".to_string(), TEXT_OID, 0)];
        let _ = expected;
        if extended.error.is_some()
            || extended.rows != vec![vec![Some(value.to_string())]]
            || extended.shapes.first().map(|shape| shape.len()) != Some(1)
        {
            failures.push(format!("extended {sql:?}: {}", show(&extended)));
        }
        let simple = simple(&client, sql).await;
        if simple.error.is_some() || simple.rows != vec![vec![Some(value.to_string())]] {
            failures.push(format!("simple {sql:?}: {}", show(&simple)));
        }
    }
    // A literal `$1` beside the parameter it names: the literal stays.
    let sql = "SELECT '$1', $1";
    let extended = ask!(
        conn,
        parse(sql, &int4),
        describe(b'S'),
        bind(&[Some("41")], &[]),
        execute()
    );
    if extended.error.is_some()
        || extended.rows != vec![vec![Some("$1".to_string()), Some("41".to_string())]]
        || extended.shapes.iter().any(|shape| shape.len() != 2)
    {
        failures.push(format!("extended {sql:?}: {}", show(&extended)));
    }
    // An INSERT whose value carries `$N` in a literal binds its one parameter.
    let sql = format!("INSERT INTO {table} (id, secret) VALUES ($1, '$100000')");
    let extended = ask!(
        conn,
        parse(&sql, &int4),
        describe(b'S'),
        bind(&[Some("9")], &[]),
        execute()
    );
    if extended.tags != ["INSERT 0 1"] || extended.error.is_some() {
        failures.push(format!("{sql:?}: {}", show(&extended)));
    }

    // A placeholder is bound wherever it is a token: beside a dollar-quoted
    // string, after an escaped apostrophe and after a comment with an
    // apostrophe. An alias is the column's name.
    for (sql, cells, names) in [
        ("SELECT $$price $1$$, $1", vec!["price $1", "42"], None),
        ("SELECT E'it\\'s $1', $1", vec!["it's $1", "42"], None),
        ("SELECT -- don't\n $1", vec!["42"], None),
        ("SELECT $1 AS \"$1\"", vec!["42"], Some(vec!["$1"])),
    ] {
        let cells: Vec<Option<String>> = cells
            .into_iter()
            .map(|cell| Some(cell.to_string()))
            .collect();
        let extended = ask!(
            conn,
            parse(sql, &int4),
            describe(b'S'),
            bind(&[Some("42")], &[]),
            describe(b'P'),
            execute()
        );
        if extended.error.is_some() || extended.rows != vec![cells] {
            failures.push(format!("extended {sql:?}: {}", show(&extended)));
        }
        let types = |shape: &Vec<(String, i32, i16)>| -> Vec<i32> {
            shape.iter().map(|(_, type_oid, _)| *type_oid).collect()
        };
        if extended.shapes.len() != 2 || types(&extended.shapes[0]) != types(&extended.shapes[1]) {
            failures.push(format!("descriptions of {sql:?}: {:?}", extended.shapes));
        }
        if let Some(names) = names {
            let described: Vec<String> = extended.shapes[0]
                .iter()
                .map(|(name, _, _)| name.clone())
                .collect();
            if described != names {
                failures.push(format!("names of {sql:?}: {described:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `SELECT $1, $2` is described with two columns and sends two. Both were
/// planned as `NULL`, one name for two columns, and Describe reported none.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn several_parameters_are_described_with_as_many_columns_as_are_sent() {
    let server = PgwireTestServer::start().await.expect("server start");
    let mut conn = RawConn::connect(&server).await;
    let mut failures = Vec::new();
    let text = Type::TEXT;
    let int4 = Type::INT4;
    for (sql, types, expected_oids, params, cells) in [
        (
            "SELECT $1, $2",
            vec![int4.clone(), int4.clone()],
            vec![INT4_OID, INT4_OID],
            vec![Some("41"), Some("42")],
            vec!["41", "42"],
        ),
        (
            "SELECT $1, $2",
            vec![int4.clone(), int4.clone()],
            vec![INT4_OID, INT4_OID],
            vec![Some("41"), Some("41")],
            vec!["41", "41"],
        ),
        (
            "SELECT $1, $2",
            vec![text.clone(), text.clone()],
            vec![TEXT_OID, TEXT_OID],
            vec![Some("41"), Some("42")],
            vec!["41", "42"],
        ),
        (
            "SELECT $1, $2, 3",
            vec![int4.clone(), int4.clone()],
            vec![INT4_OID, INT4_OID, INT8_OID],
            vec![Some("41"), Some("42")],
            vec!["41", "42", "3"],
        ),
        // Fewer declared parameter types than placeholders: the missing tail
        // is inferred as TEXT so both columns describe and execute cleanly.
        (
            "SELECT $1, $2",
            vec![int4.clone()],
            vec![INT4_OID, TEXT_OID],
            vec![Some("41"), Some("hi")],
            vec!["41", "hi"],
        ),
    ] {
        let extended = ask!(
            conn,
            parse(sql, &types),
            describe(b'S'),
            bind(&params, &[]),
            describe(b'P'),
            execute()
        );
        if extended.shapes.len() != 2 {
            failures.push(format!(
                "{sql:?}: expected 2 descriptions, got {:?}",
                extended.shapes
            ));
        }
        for shape in &extended.shapes {
            let got: Vec<i32> = shape.iter().map(|(_, type_oid, _)| *type_oid).collect();
            if got != expected_oids {
                failures.push(format!(
                    "{sql:?}: described {shape:?}, expected oids {expected_oids:?}"
                ));
            }
        }
        let want: Vec<Option<String>> = cells.into_iter().map(|c| Some(c.to_string())).collect();
        if extended.error.is_some() || extended.rows != vec![want] {
            failures.push(format!("{sql:?}: {}", show(&extended)));
        }
    }
    // Names are PostgreSQL's where it has one that does not depend on a
    // table: a cast names the column after its type.
    let extended = ask!(
        conn,
        parse("SELECT $1::INTEGER, $2::TEXT", &[]),
        describe(b'S'),
        bind(&[Some("41"), Some("x")], &[]),
        describe(b'P'),
        execute()
    );
    if extended.error.is_some()
        || extended.rows != vec![vec![Some("41".to_string()), Some("x".to_string())]]
    {
        failures.push(format!("cast parameters: {}", show(&extended)));
    }
    for shape in &extended.shapes {
        let types: Vec<i32> = shape.iter().map(|(_, type_oid, _)| *type_oid).collect();
        if types != [INT4_OID, TEXT_OID] {
            failures.push(format!("cast parameters described {shape:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Parse with a declared-type count or a named parameter near the sixteen-bit
/// limit: the count is an unsigned number (32768 of them sign-extended to a
/// huge capacity and panicked), a statement may name at most 65,535 parameters,
/// and a Bind that lies about its count is a protocol error, not a short read.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn parameter_counts_are_unsigned_sixteen_bit_numbers_and_a_short_message_is_refused() {
    let server = PgwireTestServer::start().await.expect("server start");
    let mut conn = RawConn::connect(&server).await;
    let mut failures = Vec::new();

    // 32768 declared types: accepted, and the count comes back as it went.
    let mut body = cstr("");
    body.extend(cstr("SELECT 1"));
    put_i16(&mut body, 32768u16 as i16);
    for _ in 0..32768 {
        put_i32(&mut body, TEXT_OID);
    }
    let messages = conn.round_trip(&[(b'P', body), describe(b'S')]).await;
    let answer = wire_answer(&messages);
    if answer.error.is_some() || answer.parameter_count != Some(32768) {
        failures.push(format!("32768 declared types: {}", show(&answer)));
    }

    // A statement naming the most parameters a Bind can carry is within the
    // limit; with none of them typed, PostgreSQL refuses it at Parse as any
    // unreferenced open slot (42P18, the first parameter), and so does the
    // server.
    let messages = conn
        .round_trip(&[parse("SELECT $65535", &[]), describe(b'S')])
        .await;
    let answer = wire_answer(&messages);
    if answer
        .error
        .as_ref()
        .map(|(code, message)| (code.as_str(), message.as_str()))
        != Some(("42P18", "could not determine data type of parameter $1"))
    {
        failures.push(format!("65535 open parameters: {}", show(&answer)));
    }

    // The most declared types a Parse can carry is accepted, and its count is
    // described with all sixteen bits (PostgreSQL sends it signed, as -1).
    let mut body = cstr("");
    body.extend(cstr("SELECT 1"));
    put_i16(&mut body, 65_535u16 as i16);
    for _ in 0..65_535 {
        put_i32(&mut body, TEXT_OID);
    }
    let messages = conn.round_trip(&[(b'P', body), describe(b'S')]).await;
    let answer = wire_answer(&messages);
    if answer.error.is_some() || answer.parameter_count != Some(65_535) {
        failures.push(format!("65535 declared types: {}", show(&answer)));
    }

    // The most a Bind can carry is accepted.
    let messages = conn
        .round_trip(&[
            parse("SELECT $1", &[Type::INT4]),
            bind(&[Some("1")], &[]),
            execute(),
        ])
        .await;
    let answer = wire_answer(&messages);
    if answer.error.is_some() || answer.rows != vec![vec![Some("1".to_string())]] {
        failures.push(format!("one parameter: {}", show(&answer)));
    }

    // Beyond it: 54000 at Parse, as PostgreSQL refuses it.
    for sql in [
        "SELECT $65536",
        "SELECT 1, $70000",
        "SELECT $99999999999999999999999999999",
    ] {
        let messages = conn
            .round_trip(&[parse(sql, &[]), describe(b'S'), execute()])
            .await;
        let answer = wire_answer(&messages);
        if answer.error.as_ref().map(|(code, _)| code.as_str()) != Some("54000") {
            failures.push(format!("{sql:?}: {}", show(&answer)));
        }
    }

    // A Bind whose count exceeds its bytes is a protocol error, and the
    // connection serves the next statement.
    let mut body = cstr("");
    body.extend(cstr(""));
    put_i16(&mut body, 0);
    put_i16(&mut body, 400);
    put_i32(&mut body, 1);
    body.push(b'x');
    put_i16(&mut body, 0);
    let messages = conn
        .round_trip(&[
            parse("SELECT $1", &[Type::TEXT]),
            (b'B', body),
            describe(b'S'),
        ])
        .await;
    let answer = wire_answer(&messages);
    if answer.error.as_ref().map(|(code, _)| code.as_str()) != Some("08P01") {
        failures.push(format!("short Bind: {}", show(&answer)));
    }
    let messages = conn
        .round_trip(&[parse("SELECT 7", &[]), bind(&[], &[]), execute()])
        .await;
    let answer = wire_answer(&messages);
    if answer.error.is_some() || answer.rows != vec![vec![Some("7".to_string())]] {
        failures.push(format!("after the short Bind: {}", show(&answer)));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// PostgreSQL drops the unnamed statement when its Parse fails: a Bind of the
/// unnamed statement afterwards is 26000, not the statement parsed before.
/// In the batch that carries the failed Parse, the messages after it are
/// skipped until Sync.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_refused_parse_of_the_unnamed_statement_leaves_none_to_bind() {
    let server = PgwireTestServer::start().await.expect("server start");
    let mut conn = RawConn::connect(&server).await;
    let mut failures = Vec::new();

    let messages = conn
        .round_trip(&[
            parse("SELECT 1", &[]),
            parse("SELECT $65536", &[]),
            bind(&[], &[]),
            execute(),
        ])
        .await;
    let answer = wire_answer(&messages);
    if answer.error.is_none() || !answer.rows.is_empty() || !answer.tags.is_empty() {
        failures.push(format!("one batch: {}", show(&answer)));
    }
    let messages = conn.round_trip(&[bind(&[], &[]), execute()]).await;
    let answer = wire_answer(&messages);
    if answer.error.as_ref().map(|(code, _)| code.as_str()) != Some("26000") {
        failures.push(format!("after the failed Parse: {}", show(&answer)));
    }
    // The same for a statement that fails tokenization and for one that holds
    // more than one command.
    for refused in [
        "SELECT 'unterminated",
        "SELECT ' FROM pg_catalog.pg_type",
        "SELECT $a$ FROM information_schema.tables",
        "SELECT 1; SELECT 2",
    ] {
        let messages = conn.round_trip(&[parse("SELECT 1", &[])]).await;
        assert!(first_error(&messages).is_none(), "{messages:?}");
        let messages = conn.round_trip(&[parse(refused, &[])]).await;
        let answer = wire_answer(&messages);
        if answer.error.is_none() {
            failures.push(format!("{refused:?}: {}", show(&answer)));
        }
        let messages = conn.round_trip(&[bind(&[], &[]), execute()]).await;
        let answer = wire_answer(&messages);
        if answer.error.as_ref().map(|(code, _)| code.as_str()) != Some("26000") {
            failures.push(format!("after {refused:?}: {}", show(&answer)));
        }
    }
    // A named statement survives the failure of another Parse.
    let mut named = cstr("kept");
    named.extend(cstr("SELECT 1"));
    put_i16(&mut named, 0);
    let mut bind_named = cstr("");
    bind_named.extend(cstr("kept"));
    put_i16(&mut bind_named, 0);
    put_i16(&mut bind_named, 0);
    put_i16(&mut bind_named, 0);
    let messages = conn
        .round_trip(&[
            (b'P', named),
            (b'B', bind_named.clone()),
            execute(),
            parse("SELECT $65536", &[]),
            (b'B', bind_named),
            execute(),
        ])
        .await;
    let answer = wire_answer(&messages);
    if answer.rows != vec![vec![Some("1".to_string())]] || answer.tags != ["SELECT 1"] {
        failures.push(format!("named statement: {}", show(&answer)));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A Parse message holds one statement, counted as PostgreSQL counts them:
/// `;;`, `SELECT 1;;` and `; SELECT 1` are one (an empty one is answered with
/// EmptyQueryResponse), a semicolon inside a dollar-quoted string or a
/// comment is not a separator, and nested comments nest.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_prepared_statement_counts_its_statements_as_postgresql_does() {
    let server = PgwireTestServer::start().await.expect("server start");
    let mut conn = RawConn::connect(&server).await;
    let mut failures = Vec::new();
    for (sql, rows) in [
        (";;", Vec::<Vec<Option<String>>>::new()),
        ("", Vec::new()),
        (" ", Vec::new()),
        ("-- only a comment", Vec::new()),
        ("/* c */", Vec::new()),
        ("SELECT 1;;", vec![vec![Some("1".to_string())]]),
        ("; SELECT 1", vec![vec![Some("1".to_string())]]),
        ("SELECT 1; -- x", vec![vec![Some("1".to_string())]]),
        ("SELECT $$a;b$$", vec![vec![Some("a;b".to_string())]]),
        (
            "/* a /* b */ SELECT 1 */ SELECT 2",
            vec![vec![Some("2".to_string())]],
        ),
    ] {
        let messages = conn
            .round_trip(&[parse(sql, &[]), describe(b'S'), bind(&[], &[]), execute()])
            .await;
        let answer = wire_answer(&messages);
        let empty = rows.is_empty();
        if answer.error.is_some()
            || answer.rows != rows
            || answer.empty != empty
            || answer.suspended
        {
            failures.push(format!("{sql:?}: {}", show(&answer)));
        }
    }
    for sql in [
        "SELECT 1; SELECT 2",
        "SELECT 1 ; SELECT 2",
        "BEGIN; SELECT 1",
    ] {
        let messages = conn
            .round_trip(&[parse(sql, &[]), bind(&[], &[]), execute()])
            .await;
        let answer = wire_answer(&messages);
        if answer.error.as_ref().map(|(code, _)| code.as_str()) != Some("42601")
            || !answer.rows.is_empty()
        {
            failures.push(format!("{sql:?}: {}", show(&answer)));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The simple protocol splits a message on the semicolons that separate its
/// statements: `$$a;b$$` is one literal, and a `;` inside a comment or a
/// quoted name is not a separator.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_dollar_quoted_literal_is_one_statement_on_the_simple_protocol_too() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut failures = Vec::new();
    for (sql, rows) in [
        ("SELECT $$a;b$$", vec![vec![Some("a;b".to_string())]]),
        ("SELECT 'a;b'", vec![vec![Some("a;b".to_string())]]),
        (
            "SELECT 1; SELECT 2",
            vec![vec![Some("1".to_string())], vec![Some("2".to_string())]],
        ),
        (
            "SELECT 1 -- ;x\n; SELECT 2",
            vec![vec![Some("1".to_string())], vec![Some("2".to_string())]],
        ),
        (
            "SELECT 1 /* ; */ ; SELECT 2",
            vec![vec![Some("1".to_string())], vec![Some("2".to_string())]],
        ),
    ] {
        let answer = simple(&client, sql).await;
        if answer.error.is_some() || answer.rows != rows {
            failures.push(format!("{sql:?}: {}", show(&answer)));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `BEGIN` then `SELECT 1/0` through the unnamed portal: the transaction is
/// in progress, then failed. (A simple `Q` message cannot be sent through
/// [`RawConn::round_trip`], which appends a Sync and stops at the first
/// ReadyForQuery.)
async fn begin_and_fail(conn: &mut RawConn) -> Answer {
    let messages = conn
        .round_trip(&[
            parse("BEGIN", &[]),
            bind(&[], &[]),
            execute(),
            parse("SELECT 1/0", &[]),
            bind(&[], &[]),
            execute(),
        ])
        .await;
    wire_answer(&messages)
}

/// Only COMMIT and ROLLBACK pass the gate of a failed transaction, whichever
/// protocol carries them and with a comment in front: `/* cleanup */ ROLLBACK`
/// was refused 25P02 through a portal, and `SET TRANSACTION READ ONLY` went
/// through and marked the NEXT transaction read-only.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn only_commit_and_rollback_pass_the_gate_of_a_failed_transaction() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let gate_t = unique("gate_t");
    client
        .batch_execute(&format!("CREATE TABLE {gate_t} (id INT PRIMARY KEY)"))
        .await
        .expect("create table");
    let mut failures = Vec::new();

    // Through a portal.
    for (control, tag) in [
        ("/* cleanup */ ROLLBACK", "ROLLBACK"),
        ("ROLLBACK", "ROLLBACK"),
        ("COMMIT", "ROLLBACK"),
    ] {
        let ready = begin_and_fail(&mut conn).await;
        if ready.error.as_ref().map(|(code, _)| code.as_str()) != Some("22012")
            || ready.ready != 'E'
        {
            failures.push(format!("failed transaction: {}", show(&ready)));
        }
        let messages = conn
            .round_trip(&[parse(control, &[]), bind(&[], &[]), execute()])
            .await;
        let answer = wire_answer(&messages);
        if answer.error.is_some() || answer.tags != [tag] || answer.ready != 'I' {
            failures.push(format!("portal {control:?}: {}", show(&answer)));
        }
    }
    for control in [
        "SELECT 2",
        "BEGIN",
        "SET TRANSACTION READ ONLY",
        "SET TRANSACTION ISOLATION LEVEL READ COMMITTED",
        "/* cleanup */ SET TRANSACTION READ ONLY",
    ] {
        let failed = begin_and_fail(&mut conn).await;
        assert_eq!(failed.ready, 'E', "{control:?}: {}", show(&failed));
        let messages = conn
            .round_trip(&[parse(control, &[]), bind(&[], &[]), execute()])
            .await;
        let answer = wire_answer(&messages);
        if answer.error.as_ref().map(|(code, _)| code.as_str()) != Some("25P02")
            || answer.ready != 'E'
            || !answer.rows.is_empty()
            || !answer.tags.is_empty()
        {
            failures.push(format!(
                "portal in a failed transaction {control:?}: {}",
                show(&answer)
            ));
        }
        let messages = conn
            .round_trip(&[parse("ROLLBACK", &[]), bind(&[], &[]), execute()])
            .await;
        if wire_answer(&messages).ready != 'I' {
            failures.push(format!(
                "rollback after {control:?}: {}",
                show(&wire_answer(&messages))
            ));
        }
    }
    // The simple protocol.
    for control in ["SET TRANSACTION READ ONLY", "BEGIN", "SELECT 2"] {
        let failed = simple(&client, "BEGIN; SELECT 1/0").await;
        assert_eq!(
            failed.error.as_ref().map(|(c, _)| c.as_str()),
            Some("22012")
        );
        let answer = simple(&client, control).await;
        if answer.error.as_ref().map(|(code, _)| code.as_str()) != Some("25P02") {
            failures.push(format!(
                "simple in a failed transaction {control:?}: {}",
                show(&answer)
            ));
        }
        simple(&client, "ROLLBACK").await;
    }

    // A portal carrying a Bind-time execute_refusal inside a failed transaction
    // still answers 25P02, not 0A000. Use a named portal so BEGIN / SELECT 1/0
    // on the unnamed portal do not overwrite it.
    let mut parse_refused = cstr("refused_s");
    parse_refused.extend(cstr("SELECT $1 UNION ALL SELECT 2"));
    put_i16(&mut parse_refused, 1);
    put_i32(&mut parse_refused, Type::BYTEA.oid() as i32);
    let mut bind_refused = cstr("refused_p");
    bind_refused.extend(cstr("refused_s"));
    put_i16(&mut bind_refused, 0);
    put_i16(&mut bind_refused, 1);
    let hex_val = b"\\x01";
    put_i32(&mut bind_refused, hex_val.len() as i32);
    bind_refused.extend_from_slice(hex_val);
    put_i16(&mut bind_refused, 0);
    let mut exec_refused = cstr("refused_p");
    put_i32(&mut exec_refused, 0);
    let setup_refused = conn
        .round_trip(&[(b'P', parse_refused), (b'B', bind_refused)])
        .await;
    assert!(first_error(&setup_refused).is_none(), "{setup_refused:?}");
    let failed = begin_and_fail(&mut conn).await;
    assert_eq!(failed.ready, 'E', "{}", show(&failed));
    let refused_in_failed = ask!(conn, (b'E', exec_refused));
    if refused_in_failed
        .error
        .as_ref()
        .map(|(code, _)| code.as_str())
        != Some("25P02")
        || refused_in_failed.ready != 'E'
    {
        failures.push(format!(
            "execute_refusal in failed txn: {}",
            show(&refused_in_failed)
        ));
    }
    conn.round_trip(&[parse("ROLLBACK", &[]), bind(&[], &[]), execute()])
        .await;

    // A read-only mode refused in a failed transaction does not reach the
    // next one.
    let failed = begin_and_fail(&mut conn).await;
    assert_eq!(failed.ready, 'E', "{}", show(&failed));
    let refused = ask!(
        conn,
        parse("SET TRANSACTION READ ONLY", &[]),
        bind(&[], &[]),
        execute()
    );
    assert_eq!(
        refused.error.as_ref().map(|(code, _)| code.as_str()),
        Some("25P02"),
        "{}",
        show(&refused)
    );
    let answer = simple(
        &client,
        &format!(
            "ROLLBACK; BEGIN; INSERT INTO {gate_t} (id) VALUES (1); COMMIT; SELECT count(*) FROM {gate_t}"
        ),
    )
    .await;
    if answer.error.is_some() || answer.rows != vec![vec![Some("1".to_string())]] {
        failures.push(format!("after the refused mode: {}", show(&answer)));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Parentheses around a SELECT and comments around it do not change what it
/// is, on either protocol or under a row limit: `(SELECT 1) UNION SELECT 2`,
/// `(SELECT 1) LIMIT 1`, a trailing comment, and an apostrophe inside a
/// comment were syntax errors, and a comment-led set operation answered
/// CommandComplete under a row limit instead of PortalSuspended.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn parentheses_and_comments_around_a_select_do_not_change_what_it_is() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let mut failures = Vec::new();
    let one = |value: &str| vec![vec![Some(value.to_string())]];
    for (sql, rows) in [
        (
            "(SELECT 1) UNION SELECT 2",
            vec![one("1")[0].clone(), one("2")[0].clone()],
        ),
        ("(SELECT 1) LIMIT 1", one("1")),
        ("(SELECT 1) -- trailing", one("1")),
        ("(SELECT 1) /* trailing */", one("1")),
        ("(SELECT 1 -- it's\n)", one("1")),
        ("((SELECT 1))", one("1")),
        ("/* a */ SELECT 1 /* b */", one("1")),
        (
            "SELECT 1 UNION (SELECT 2)",
            vec![one("1")[0].clone(), one("2")[0].clone()],
        ),
    ] {
        let mut extended = ask!(
            conn,
            parse(sql, &[]),
            describe(b'S'),
            bind(&[], &[]),
            execute()
        );
        extended.rows.sort();
        if extended.error.is_some() || extended.rows != rows {
            failures.push(format!("extended {sql:?}: {}", show(&extended)));
        }
        let mut simple = simple(&client, sql).await;
        simple.rows.sort();
        if simple.error.is_some() || simple.rows != rows {
            failures.push(format!("simple {sql:?}: {}", show(&simple)));
        }
    }
    // A row limit on a comment-led set operation: the first page is one row
    // and the portal is suspended (it answered CommandComplete and dropped
    // the other row); the next Execute sends the rest. A set operation has
    // no order of its own, so the two pages together are the two rows.
    let first = ask!(
        conn,
        parse("/* c */ SELECT 1 UNION ALL SELECT 2", &[]),
        describe(b'S'),
        bind(&[], &[]),
        execute_with_limit(1)
    );
    if first.error.is_some() || first.rows.len() != 1 || !first.suspended {
        failures.push(format!(
            "comment-led set operation under a row limit: {}",
            show(&first)
        ));
    }
    let rest = ask!(conn, execute());
    let mut both: Vec<String> = first
        .rows
        .iter()
        .chain(rest.rows.iter())
        .filter_map(|row| row[0].clone())
        .collect();
    both.sort();
    if rest.error.is_some() || rest.suspended || both != ["1", "2"] {
        failures.push(format!("the rest of the set operation: {}", show(&rest)));
    }
    // With an order of its own, the first page is the first row.
    let ordered = ask!(
        conn,
        parse(
            "/* c */ SELECT 2 AS v UNION ALL SELECT 1 AS v ORDER BY v",
            &[],
        ),
        bind(&[], &[]),
        execute_with_limit(1)
    );
    if ordered.error.is_some() || ordered.rows != one("1") || !ordered.suspended {
        failures.push(format!(
            "ordered set operation under a row limit: {}",
            show(&ordered)
        ));
    }
    // A parameter inside the parentheses and the comments.
    for sql in [
        "(SELECT $1::INTEGER)",
        "(/* inner */ SELECT $1::INTEGER)",
        "/* inner */ (SELECT $1::INTEGER)",
    ] {
        let extended = ask!(
            conn,
            parse(sql, &[Type::INT4]),
            describe(b'S'),
            bind(&[Some("7")], &[]),
            describe(b'P'),
            execute()
        );
        if extended.error.is_some() || extended.rows != one("7") {
            failures.push(format!("{sql:?}: {}", show(&extended)));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `SELECT … INTO` creates a table in PostgreSQL; it is not a read of the
/// catalog. The shortcuts answered it with the catalog's listing.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_select_into_is_not_a_read_of_the_catalog() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let mut failures = Vec::new();
    for sql in [
        "SELECT * INTO into_t FROM information_schema.tables",
        "WITH c AS (SELECT 1) SELECT * INTO into_t FROM information_schema.tables",
        "SELECT * INTO into_t FROM pg_catalog.pg_type",
    ] {
        let extended = ask!(
            conn,
            parse(sql, &[]),
            describe(b'S'),
            bind(&[], &[]),
            execute()
        );
        if extended.error.is_none() || !extended.rows.is_empty() {
            failures.push(format!("extended {sql:?}: {}", show(&extended)));
        }
        let simple = simple(&client, sql).await;
        if simple.error.is_none() || !simple.rows.is_empty() {
            failures.push(format!("simple {sql:?}: {}", show(&simple)));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// An engine failure keeps its code when the statement's own text says
/// `query execution was cancelled`: 42703, 42883 and 22P02 were all sent as
/// 57014.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_engine_failure_keeps_its_code_when_the_statement_says_cancelled() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let mut failures = Vec::new();
    for (sql, code) in [
        ("SELECT \"query execution was cancelled\"", "42703"),
        ("SELECT \"query execution was cancelled\"(1)", "42883"),
        (
            "SELECT CAST('query execution was cancelled' AS INTEGER)",
            "22P02",
        ),
    ] {
        let extended = ask!(conn, parse(sql, &[]), bind(&[], &[]), execute());
        if extended.error.as_ref().map(|(code, _)| code.as_str()) != Some(code) {
            failures.push(format!("extended {sql:?}: {}", show(&extended)));
        }
        let simple = simple(&client, sql).await;
        if simple.error.as_ref().map(|(code, _)| code.as_str()) != Some(code) {
            failures.push(format!("simple {sql:?}: {}", show(&simple)));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `SHOW` takes a setting's name: `SHOW x AS timezone` is a syntax error, as
/// in PostgreSQL. It was answered with the time zone: the translator made a
/// SELECT of it and the alias rule of a SHOW's translation read `AS timezone`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn show_takes_a_settings_name_and_nothing_else() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let mut failures = Vec::new();
    // A comment in front (either protocol), a tab after `SHOW`, and `SHOW
    // TIME ZONE`, which PostgreSQL accepts: each is the setting it names.
    for (sql, column, value) in [
        (
            "/* driver */ SHOW server_version",
            "server_version",
            SERVER_VERSION,
        ),
        ("SHOW\tserver_version", "server_version", SERVER_VERSION),
        ("SHOW TIME ZONE", "timezone", "UTC"),
    ] {
        let extended = ask!(
            conn,
            parse(&sql, &[]),
            describe(b'S'),
            bind(&[], &[]),
            describe(b'P'),
            execute()
        );
        if let Err(failure) = one_value(&extended, column, value, 2) {
            failures.push(format!("extended {sql:?}: {failure}"));
        }
        if let Err(failure) = one_value(&simple(&client, &sql).await, column, value, 1) {
            failures.push(format!("simple {sql:?}: {failure}"));
        }
    }
    let sql = "SHOW x AS timezone";
    let extended = ask!(
        conn,
        parse(sql, &[]),
        describe(b'S'),
        bind(&[], &[]),
        execute()
    );
    if extended.error.as_ref().map(|(code, _)| code.as_str()) != Some("42601")
        || !extended.rows.is_empty()
    {
        failures.push(format!("extended {sql:?}: {}", show(&extended)));
    }
    let simple = simple(&client, sql).await;
    if simple.error.as_ref().map(|(code, _)| code.as_str()) != Some("42601")
        || !simple.rows.is_empty()
    {
        failures.push(format!("simple {sql:?}: {}", show(&simple)));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// ─── Round 7: the round-6 review ───────────────────────────────────────────
// PostgreSQL 14.25's answers are the expectations, read over the same messages
// with a raw frontend client.

/// Bind the unnamed statement to the unnamed portal with text-format
/// parameters given as raw bytes (`bind` takes text).
fn bind_bytes(params: &[&[u8]], format: i16) -> (u8, Vec<u8>) {
    let mut body = cstr("");
    body.extend(cstr(""));
    put_i16(&mut body, 1);
    put_i16(&mut body, format);
    put_i16(&mut body, params.len() as i16);
    for param in params {
        put_i32(&mut body, param.len() as i32);
        body.extend_from_slice(param);
    }
    put_i16(&mut body, 0);
    (b'B', body)
}

/// Resource admission applies to an ordinary SQL statement before either
/// wire protocol or HTTP can dispatch it. A large flat IN list isolates the
/// token budget from nesting and expression depth.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sql_admission_rejects_over_budget_statement_on_each_transport() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;

    let within_budget = "SELECT 1 IN (1, 2, 3) AS included";
    let over_budget = format!("SELECT 1 AS n WHERE 1 IN ({}1)", "1,".repeat(16_384));

    let error = simple_error(&client, &over_budget).await;
    assert_eq!(error.0, "54001");
    let messages = conn
        .round_trip(&[parse(&over_budget, &[]), bind(&[], &[]), execute()])
        .await;
    assert_eq!(
        messages.iter().map(|(tag, _)| *tag).collect::<Vec<_>>(),
        b"EZ"
    );
    assert_eq!(
        first_error(&messages).map(|(code, _)| code).as_deref(),
        Some("54001")
    );

    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .no_proxy()
        .build()
        .expect("HTTP client");
    for (path, request) in [
        ("/api/v2/sql", serde_json::json!({ "query": &over_budget })),
        (
            "/api/v2/query",
            serde_json::json!({ "language": "uql", "query": &over_budget }),
        ),
    ] {
        let response = http
            .post(format!("http://127.0.0.1:{}{path}", server.rest_port))
            .json(&request)
            .send()
            .await
            .expect("SQL request");
        assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);
        assert!(response.text().await.expect("error body").contains("54001"));
    }

    // Flat projections reach the existing, narrower FROM-less width limit.
    let wide = format!("SELECT {}1", "1,".repeat(1664));
    let response = http
        .post(format!("http://127.0.0.1:{}/api/v2/sql", server.rest_port))
        .json(&serde_json::json!({ "query": wide }))
        .send()
        .await
        .expect("SQL width check");
    assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);
    assert!(response.text().await.expect("error body").contains("54001"));

    assert!(
        client
            .query_one(within_budget, &[])
            .await
            .expect("query")
            .get::<_, bool>(0)
    );
    let messages = conn
        .round_trip(&[parse(within_budget, &[]), bind(&[], &[]), execute()])
        .await;
    assert!(first_error(&messages).is_none());
    assert_eq!(data_rows(&messages), vec![vec![Some(b"t".to_vec())]]);
}

/// The frame length alone is enough to refuse an oversized Query. The test
/// client sends no SQL body and waits for the fatal error response.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sql_admission_refuses_oversized_headers_before_reading_the_body() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let server = PgwireTestServer::start().await.expect("server start");
    let RawConn(mut stream) = RawConn::connect(&server).await;
    let mut head = vec![b'Q'];
    put_i32(&mut head, 1024 * 1024 + 6);
    stream.write_all(&head).await.expect("Query length");

    let messages = tokio::time::timeout(Duration::from_secs(5), async {
        let tag = stream.read_u8().await.expect("response type");
        assert_eq!(tag, b'E');
        let length = stream.read_u32().await.expect("response length");
        assert!((4..=1024).contains(&length));
        let mut body = vec![0; length as usize - 4];
        stream.read_exact(&mut body).await.expect("error body");
        assert_eq!(
            stream.read_u8().await.unwrap_err().kind(),
            std::io::ErrorKind::UnexpectedEof
        );
        [(tag, body)]
    })
    .await
    .expect("server should respond without reading a body");
    assert_eq!(
        first_error(&messages).map(|(code, _)| code).as_deref(),
        Some("54001")
    );
    assert!(
        connect(&server)
            .await
            .simple_query("SELECT 1")
            .await
            .is_ok()
    );
}

/// The declared JSON body ceiling is enforced before reading the body.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sql_admission_caps_the_rest_envelope() {
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};

    let server = PgwireTestServer::start().await.expect("server start");
    let mut stream = BufReader::new(
        tokio::net::TcpStream::connect(("127.0.0.1", server.rest_port))
            .await
            .expect("HTTP connection"),
    );
    let length = 7 * 1024 * 1024;
    let header = format!(
        "POST /api/v2/sql HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {length}\r\nExpect: 100-continue\r\nConnection: close\r\n\r\n"
    );
    stream
        .write_all(header.as_bytes())
        .await
        .expect("HTTP header");
    let mut status_line = String::new();
    tokio::time::timeout(Duration::from_secs(5), stream.read_line(&mut status_line))
        .await
        .expect("server should respond without a body")
        .expect("HTTP status line");
    assert_eq!(
        status_line.split_ascii_whitespace().nth(1),
        Some("413"),
        "{status_line}"
    );
    let mut response = String::new();
    tokio::time::timeout(Duration::from_secs(5), stream.read_to_string(&mut response))
        .await
        .expect("completed error response")
        .expect("HTTP error body");
    let body = response
        .split_once("\r\n\r\n")
        .expect("HTTP header separator")
        .1;
    let envelope: serde_json::Value = serde_json::from_str(body).expect("JSON error body");
    assert_eq!(envelope["error"]["type"], "payload_too_large");
    assert_eq!(envelope["error"]["code"], 413);

    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .no_proxy()
        .build()
        .expect("HTTP client");
    let url = format!("http://127.0.0.1:{}/api/v2/sql", server.rest_port);
    let payload = r#"{"query":"SELECT 1 AS n"}"#;
    let response = http
        .post(&url)
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(payload)
        .send()
        .await
        .expect("SQL request");
    assert_eq!(response.status(), reqwest::StatusCode::OK);
}

/// A Bind may repeat a parameter. The rendered query has its own cap.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sql_admission_caps_the_rendered_bind_before_describe() {
    let server = PgwireTestServer::start().await.expect("server start");
    let mut conn = RawConn::connect(&server).await;
    let query = "SELECT $1 AS first_value, $1 AS second_value";
    let value = "a".repeat(512 * 1024);
    let messages = conn
        .round_trip(&[
            parse(query, &[Type::TEXT]),
            bind(&[Some(&value)], &[]),
            execute(),
        ])
        .await;
    assert_eq!(
        messages.iter().map(|(tag, _)| *tag).collect::<Vec<_>>(),
        b"1EZ"
    );
    assert_eq!(
        first_error(&messages).map(|(code, _)| code).as_deref(),
        Some("54001")
    );

    let messages = conn
        .round_trip(&[
            parse(query, &[Type::TEXT]),
            bind(&[Some("v")], &[]),
            execute(),
        ])
        .await;
    assert!(first_error(&messages).is_none());
    assert_eq!(
        data_rows(&messages),
        vec![vec![Some(b"v".to_vec()), Some(b"v".to_vec())]]
    );
}

/// A SELECT without FROM past the server's bounds — set-operation operands,
/// operators, parentheses — is refused with 54001 on both protocols: Parse
/// answers it, and the simple protocol's dispatcher. Deeper ones (a 2,000-operand UNION, a 20,000-term sum)
/// aborted the server; they are run in a child process by
/// `a_from_less_select_too_deep_to_walk_is_refused_with_54001_and_never_aborts`,
/// on the server's worker stack. These are just past the bounds, so that the
/// test server's smaller stack runs them as well. Parentheses around a
/// statement are taken away in one pass: 50,000 pairs took 19.5 s, the
/// matching done afresh for every pair.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_from_less_select_past_the_bounds_is_refused_with_54001() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let mut failures = Vec::new();
    let statements = [
        format!("SELECT 1{}", " UNION SELECT 1".repeat(300)),
        format!("{}SELECT abs(-1){}", "(".repeat(256), ")".repeat(256)),
        format!("SELECT 1{}", " + 1".repeat(1100)),
        format!("SELECT 'a'{}", " || 'a'".repeat(1100)),
        format!("{}SELECT 1{}", "(".repeat(300), ")".repeat(300)),
    ];
    for sql in &statements {
        let head: String = sql.chars().take(40).collect();
        let answer = simple(&client, sql).await;
        if answer.error.as_ref().map(|(code, _)| code.as_str()) != Some("54001") {
            failures.push(format!("simple {head}…: {}", show(&answer)));
        }
        let answer = ask!(
            conn,
            parse(sql, &[]),
            describe(b'S'),
            bind(&[], &[]),
            execute()
        );
        if answer.error.as_ref().map(|(code, _)| code.as_str()) != Some("54001")
            || !answer.rows.is_empty()
        {
            failures.push(format!("extended {head}…: {}", show(&answer)));
        }
    }
    // Within the bounds the statement is answered, parentheses and all.
    let answer = simple(
        &client,
        &format!("{}SELECT 7{}", "(".repeat(200), ")".repeat(200)),
    )
    .await;
    if answer.rows != vec![vec![Some("7".to_string())]] {
        failures.push(format!("200 pairs: {}", show(&answer)));
    }
    let started = std::time::Instant::now();
    let answer = simple(
        &client,
        &format!("{}SELECT 1{}", "(".repeat(50_000), ")".repeat(50_000)),
    )
    .await;
    if answer.error.as_ref().map(|(code, _)| code.as_str()) != Some("54001")
        || started.elapsed() > Duration::from_secs(5)
    {
        failures.push(format!(
            "50,000 pairs in {:?}: {}",
            started.elapsed(),
            show(&answer)
        ));
    }
    // The server is still there.
    let answer = simple(&client, "SELECT 1 + 1 AS two").await;
    if answer.rows != vec![vec![Some("2".to_string())]] {
        failures.push(format!("after: {}", show(&answer)));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A SELECT without FROM past the bounds is refused before anything reads
/// it, on every entry path: Parse — and so Describe, Bind and Execute, which
/// never receive it —, the simple protocol, and REST within its 1 MiB cap on
/// both of its SQL surfaces.
/// PostgreSQL 14.25 answers 54001 (`stack depth limit exceeded`) at Parse of
/// the same statements, and skips the rest of the transaction block. Each of
/// these aborted the server instead: Describe read the names of a statement
/// with parameters with a walk that recursed once per operand; the
/// dispatcher's one-value rule and its catalog shortcut, and the port's read
/// classification, parsed the statement before the pipeline's bound was
/// reached; the REST handler parsed it to count its statements, and the port
/// to classify it; and the classifier itself parsed every statement before it
/// applied its own bound, and dropping a tree a million levels deep overflowed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_from_less_select_past_the_bounds_is_refused_before_anything_reads_it() {
    let server = PgwireTestServer::start().await.expect("server start");
    let mut conn = RawConn::connect(&server).await;
    let mut failures = Vec::new();
    let is_54001 =
        |answer: &Answer| answer.error.as_ref().map(|(code, _)| code.as_str()) == Some("54001");
    let parameterised = format!("SELECT $1{}", " UNION SELECT 1".repeat(19_999));

    // Parse: one ErrorResponse, then ReadyForQuery — with the parameter's
    // type declared and with it inferred.
    for (label, types) in [("declared", vec![Type::TEXT]), ("inferred", vec![])] {
        let messages = conn.round_trip(&[parse(&parameterised, &types)]).await;
        let tags: Vec<char> = messages.iter().map(|(tag, _)| *tag as char).collect();
        let error = first_error(&messages);
        if tags != vec!['E', 'Z'] || error.as_ref().map(|(code, _)| code.as_str()) != Some("54001")
        {
            failures.push(format!("Parse, {label}: {tags:?} {error:?}"));
        }
    }
    // A named statement is not left behind.
    let messages = conn
        .round_trip(&[parse_named("too_deep", &parameterised, &[])])
        .await;
    if first_error(&messages).map(|(code, _)| code) != Some("54001".to_string()) {
        failures.push(format!("Parse, named: {:?}", first_error(&messages)));
    }
    let messages = conn.round_trip(&[describe_named(b'S', "too_deep")]).await;
    if first_error(&messages).map(|(code, _)| code) != Some("26000".to_string()) {
        failures.push(format!(
            "Describe of the named one: {:?}",
            first_error(&messages)
        ));
    }
    // A driver's whole round trip: Parse, Describe, Bind, Describe, Execute.
    let answer = ask!(
        conn,
        parse(&parameterised, &[Type::TEXT]),
        describe(b'S'),
        bind(&[Some("x")], &[]),
        describe(b'P'),
        execute()
    );
    if !is_54001(&answer)
        || !answer.rows.is_empty()
        || !answer.shapes.is_empty()
        || !answer.tags.is_empty()
    {
        failures.push(format!("round trip: {}", show(&answer)));
    }
    // Without parameters the same statement.
    let plain = format!("SELECT 1{}", " UNION SELECT 1".repeat(19_999));
    let answer = ask!(
        conn,
        parse(&plain, &[]),
        describe(b'S'),
        bind(&[], &[]),
        execute()
    );
    if !is_54001(&answer) || !answer.rows.is_empty() {
        failures.push(format!("round trip, plain: {}", show(&answer)));
    }
    // The session answers as before.
    let answer = ask!(
        conn,
        parse("SELECT 1 + 1 AS two", &[]),
        describe(b'S'),
        bind(&[], &[]),
        execute()
    );
    if answer.rows != vec![vec![Some("2".to_string())]] {
        failures.push(format!("after, extended: {}", show(&answer)));
    }

    // Keep recovery on the same connection with text that fits the frame
    // limit. The frame-header test covers refusal before reading a body.
    let client = connect(&server).await;
    for head in ["SELECT 1", "SELECT version()", "SELECT pg_catalog.pg_class"] {
        let sql = format!("{head}{}", " + 1".repeat(1_100));
        let answer = simple(&client, &sql).await;
        if !is_54001(&answer) || !answer.rows.is_empty() {
            failures.push(format!("simple {head}: {}", show(&answer)));
        }
    }
    let answer = simple(&client, "SELECT 1 + 1 AS two").await;
    if answer.rows != vec![vec![Some("2".to_string())]] {
        failures.push(format!("after, simple: {}", show(&answer)));
    }

    // In a failed transaction the gate answers first, as for every other
    // statement.
    client.execute("BEGIN", &[]).await.expect("BEGIN");
    let (code, _) = db_error(client.query("SELECT 1/0", &[]).await, "SELECT 1/0");
    assert_eq!(code, "22012");
    let answer = simple(
        &client,
        &format!("SELECT 1{}", " UNION SELECT 1".repeat(300)),
    )
    .await;
    if answer.error.as_ref().map(|(code, _)| code.as_str()) != Some("25P02") {
        failures.push(format!("failed transaction: {}", show(&answer)));
    }
    client.execute("ROLLBACK", &[]).await.expect("ROLLBACK");

    // REST, within its 1 MiB cap, on both of its SQL surfaces: `/api/v2/sql`
    // counts the statement's statements by parsing it, and `/api/v2/query`
    // (the port every other SQL surface enters by) classifies it by parsing
    // it. Each refused before that, with the answer a shorter statement past
    // the same bounds gets.
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(60))
        .no_proxy()
        .build()
        .expect("http client");
    let base = format!("http://127.0.0.1:{}", server.rest_port);
    let surfaces: [(&str, fn(&str) -> serde_json::Value); 2] = [
        ("/api/v2/sql", |sql| serde_json::json!({ "query": sql })),
        (
            "/api/v2/query",
            |sql| serde_json::json!({ "language": "uql", "query": sql }),
        ),
    ];
    let long = format!("SELECT 1{}", "+1".repeat(524_000));
    let short = format!("SELECT 1{}", " + 1".repeat(1_100));
    let mut answers = Vec::new();
    for (path, body) in surfaces {
        for sql in [&long, &short] {
            let response = http
                .post(format!("{base}{path}"))
                .json(&body(sql))
                .send()
                .await
                .unwrap_or_else(|error| panic!("POST {path}: {error}"));
            let status = response.status().as_u16();
            let text = response.text().await.expect("the body");
            answers.push((path, status, text));
        }
    }
    if answers
        .iter()
        .any(|(_, status, text)| *status != 400 || !text.contains("54001"))
    {
        failures.push(format!("REST: {answers:?}"));
    }
    let health = http
        .get(format!("{base}/health"))
        .send()
        .await
        .map_or(0, |response| response.status().as_u16());
    if health != 200 {
        failures.push(format!("REST health after: {health}"));
    }
    let answer = simple(&client, "SELECT 1 + 1 AS two").await;
    if answer.rows != vec![vec![Some("2".to_string())]] {
        failures.push(format!("after, REST: {}", show(&answer)));
    }

    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The columns of a parameterised SELECT without FROM are named from the
/// statement as the client wrote it, in both descriptions: `?column?` for a
/// parameter, the type for a cast, the alias. The bound statement was
/// described with columns named after the values (`Utf8("41")`), and a text
/// parameter's own text became a column name. A text parameter with a NUL or
/// bytes that are not UTF-8 is refused at Bind with 22021, as in PostgreSQL:
/// the NUL went into the RowDescription, whose names end at a NUL.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_parameterised_from_less_select_is_named_from_its_own_text() {
    let server = PgwireTestServer::start().await.expect("server start");
    let mut conn = RawConn::connect(&server).await;
    let mut failures = Vec::new();

    let answer = ask!(
        conn,
        parse("SELECT $1, $2", &[Type::INT4, Type::INT4]),
        describe(b'S'),
        bind(&[Some("41"), Some("42")], &[]),
        describe(b'P'),
        execute()
    );
    let unnamed = vec![
        ("?column?".to_string(), INT4_OID, 0),
        ("?column?".to_string(), INT4_OID, 0),
    ];
    if answer.shapes != vec![unnamed.clone(), unnamed]
        || answer.rows != vec![vec![Some("41".to_string()), Some("42".to_string())]]
    {
        failures.push(format!("SELECT $1, $2: {}", show(&answer)));
    }

    let answer = ask!(
        conn,
        parse("SELECT $1::int4, $2 AS x", &[Type::INT4, Type::INT4]),
        describe(b'S'),
        bind(&[Some("1"), Some("2")], &[]),
        describe(b'P'),
        execute()
    );
    let named = vec![
        ("int4".to_string(), INT4_OID, 0),
        ("x".to_string(), INT4_OID, 0),
    ];
    if answer.shapes != vec![named.clone(), named] {
        failures.push(format!("SELECT $1::int4, $2 AS x: {}", show(&answer)));
    }

    let answer = ask!(
        conn,
        parse("SELECT $1::text", &[Type::TEXT]),
        describe(b'S'),
        bind(&[Some("s3cret")], &[]),
        describe(b'P'),
        execute()
    );
    let text = vec![("text".to_string(), TEXT_OID, 0)];
    if answer.shapes != vec![text.clone(), text]
        || answer.rows != vec![vec![Some("s3cret".to_string())]]
    {
        failures.push(format!("SELECT $1::text: {}", show(&answer)));
    }

    for format in [0, 1] {
        for (value, byte) in [(&b"a\x00b"[..], "0x00"), (&b"\xff\xfe"[..], "0xff")] {
            let answer = ask!(
                conn,
                parse("SELECT $1::text", &[Type::TEXT]),
                describe(b'S'),
                bind_bytes(&[value], format),
                describe(b'P'),
                execute()
            );
            let refused = Some((
                "22021".to_string(),
                format!("invalid byte sequence for encoding \"UTF8\": {byte}"),
            ));
            if answer.error != refused || answer.shapes.len() != 1 || !answer.rows.is_empty() {
                failures.push(format!("text parameter {value:?}: {}", show(&answer)));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The two settings lookups drivers send are read off the parse tree: the
/// setting's name in any quoting PostgreSQL takes, or cast to a string type,
/// the table's names quoted, and `DISTINCT`, `ORDER BY` and `GROUP BY`
/// leaving the one row as it is. The text rule this replaced answered each of
/// these with `32`; the first parse-tree rule answered them with nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_settings_lookups_are_read_off_the_parse_tree() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let mut failures = Vec::new();
    for sql in [
        "SELECT setting FROM pg_catalog.pg_settings WHERE name = 'max_index_keys'::text",
        "SELECT setting FROM pg_catalog.pg_settings WHERE name = E'max_index_keys'",
        "SELECT setting FROM pg_catalog.pg_settings WHERE name = $$max_index_keys$$",
        "SELECT setting FROM pg_catalog.pg_settings WHERE name = CAST('max_index_keys' AS name)",
        "SELECT DISTINCT setting FROM pg_catalog.pg_settings WHERE name = 'max_index_keys'",
        "SELECT setting FROM pg_catalog.pg_settings WHERE name = 'max_index_keys' ORDER BY setting",
        "SELECT setting FROM pg_catalog.pg_settings WHERE name = 'max_index_keys' GROUP BY setting",
        "SELECT setting FROM \"pg_catalog\".\"pg_settings\" WHERE name = 'max_index_keys'",
    ] {
        check_session_answer(&client, &mut conn, sql, "setting", "32", &mut failures).await;
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `version()` inside a SELECT without FROM is the server's version string,
/// however it is called: the engine's own answered `SELECT version()::text`
/// with "Apache DataFusion 56.0.0, aarch64 on macos", and the engine did not
/// know the schema-qualified name at all (`SELECT pg_catalog.version()::text`
/// was 42883, where PostgreSQL 14.25 and the text answer before this change
/// gave the version).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn version_in_a_from_less_select_is_the_servers() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let mut failures = Vec::new();
    for (sql, cells) in [
        ("SELECT version()::text", 1),
        ("SELECT version() || ''", 1),
        ("SELECT version(), version()", 2),
        ("SELECT upper(version())", 1),
        // The engine looks a schema-qualified call up as written: these
        // failed with 42883, where PostgreSQL, and the text answer before
        // this change, gave the version.
        ("SELECT pg_catalog.version()::text", 1),
        ("SELECT pg_catalog.version() || ''", 1),
        ("SELECT pg_catalog.version(), version()", 2),
        ("SELECT upper(pg_catalog.version())", 1),
    ] {
        let expected = if sql.contains("upper") {
            SERVER_VERSION.to_uppercase()
        } else {
            SERVER_VERSION.to_string()
        };
        let wanted = || vec![vec![Some(expected.clone()); cells]];
        let answer = simple(&client, sql).await;
        if answer.rows != wanted() {
            failures.push(format!("{sql}: {}", show(&answer)));
        }
        let answer = ask!(
            conn,
            parse(sql, &[]),
            describe(b'S'),
            bind(&[], &[]),
            execute()
        );
        if answer.rows != wanted() {
            failures.push(format!("{sql}, extended: {}", show(&answer)));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A UNION ALL of SELECTs without FROM answers its operands left to right,
/// as PostgreSQL does, a page at a time as well. The engine plans one
/// partition per operand, and collecting them as they finished answered the
/// right operand first.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_union_all_of_from_less_selects_answers_left_to_right() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let mut failures = Vec::new();
    let answer = simple(&client, "SELECT 1 UNION ALL SELECT 2 UNION ALL SELECT 3").await;
    if answer.rows
        != vec![
            vec![Some("1".to_string())],
            vec![Some("2".to_string())],
            vec![Some("3".to_string())],
        ]
    {
        failures.push(format!("three operands: {}", show(&answer)));
    }
    let answer = simple(&client, "SELECT 1 AS a, 2 AS b UNION ALL SELECT 3, 4").await;
    if answer.rows
        != vec![
            vec![Some("1".to_string()), Some("2".to_string())],
            vec![Some("3".to_string()), Some("4".to_string())],
        ]
    {
        failures.push(format!("two columns: {}", show(&answer)));
    }
    let answer = ask!(
        conn,
        parse(
            "SELECT $1 UNION ALL SELECT $2::BIGINT",
            &[Type::INT8, Type::INT8]
        ),
        bind(&[Some("1"), Some("2")], &[]),
        execute()
    );
    if answer.rows != vec![vec![Some("1".to_string())], vec![Some("2".to_string())]] {
        failures.push(format!("parameters: {}", show(&answer)));
    }
    let answer = ask!(
        conn,
        parse(
            "SELECT $1 UNION ALL SELECT $2::BIGINT",
            &[Type::INT8, Type::INT8]
        ),
        bind(&[Some("1"), Some("2")], &[]),
        execute_with_limit(1)
    );
    if answer.rows != vec![vec![Some("1".to_string())]] || !answer.suspended {
        failures.push(format!("first page: {}", show(&answer)));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn constant_projection_requires_a_catalog_relation_for_the_catalog_shortcut() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let sql = "SELECT 'x' IS DISTINCT FROM pg_catalog.version() AS different";
    let answer = simple(&client, sql).await;
    let extended = ask!(
        conn,
        parse(sql, &[]),
        describe(b'S'),
        bind(&[], &[]),
        describe(b'P'),
        execute_with_limit(1)
    );
    let expected = vec![vec![Some("t".to_string())]];
    assert_eq!(
        answer.rows,
        expected,
        "simple {}, extended {}",
        show(&answer),
        show(&extended)
    );
    assert_eq!(extended.rows, expected, "{}", show(&extended));
    assert_eq!(
        extended.shapes,
        vec![vec![("different".to_string(), Type::BOOL.oid() as i32, 0)]; 2]
    );
    let sql = "SELECT (SELECT count(*) FROM pg_catalog.pg_settings)";
    assert_eq!(simple_error(&client, sql).await.0, "0A000");
    let answer = ask!(conn, parse(sql, &[]), bind(&[], &[]), execute());
    assert_eq!(answer.error.as_ref().map(|e| e.0.as_str()), Some("0A000"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn constant_projection_preserves_literals_during_translation() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let sql = "SELECT length('NOW()') AS n, $$doc->>'name'$$ AS literal";
    let (_, rows) = simple_answer(&client, sql).await;
    let expected = vec![vec![
        Some("5".to_string()),
        Some("doc->>'name'".to_string()),
    ]];
    assert_eq!(rows, expected);
    let rows = extended(&client, sql, &[], &[]).await;
    assert_eq!(rows[0].get::<_, i32>(0), 5);
    assert_eq!(rows[0].get::<_, String>(1), "doc->>'name'");
    let wrapped = format!("(/* keep this literal */ {sql})");
    assert_eq!(simple_answer(&client, &wrapped).await.1, expected);
    let rows = extended(&client, &wrapped, &[], &[]).await;
    assert_eq!(rows[0].get::<_, i32>(0), 5);
    assert_eq!(rows[0].get::<_, String>(1), "doc->>'name'");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn constant_projection_observes_postgres_target_list_width() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let columns = (0..1664)
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let sql = format!("SELECT {columns},1664");
    let simple_result = simple(&client, &sql).await;
    let extended_result = ask!(
        conn,
        parse(&sql, &[]),
        describe(b'S'),
        bind(&[], &[]),
        execute()
    );
    for answer in [simple_result, extended_result] {
        assert_eq!(answer.error.as_ref().map(|e| e.0.as_str()), Some("54001"));
        assert!(answer.rows.is_empty());
    }
    // The second operand does not add to the width of the first.
    let sql = format!("SELECT {columns} UNION ALL SELECT {columns}");
    let (_, rows) = simple_answer(&client, &sql).await;
    assert_eq!(rows.len(), 2);
    assert!(rows.iter().all(|row| row.len() == 1664));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn constant_projection_counts_from_inside_expressions_towards_the_limit() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let sql = format!(
        "SELECT 'x' IS DISTINCT FROM 'y'{}",
        " UNION ALL SELECT true".repeat(256)
    );
    let answer = ask!(conn, parse(&sql, &[]), describe(b'S'));
    assert_eq!(
        answer.error.as_ref().map(|e| e.0.as_str()),
        Some("54001"),
        "{}",
        show(&answer)
    );
    assert_eq!(simple_error(&client, &sql).await.0, "54001");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn constant_projection_keeps_all_cells_in_object_rows() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let sql = r#"SELECT 1, 1, 2, 3 AS "?column?_2""#;
    let (names, rows) = simple_answer(&client, sql).await;
    assert_eq!(names, ["?column?", "?column?", "?column?", "?column?_2"]);
    assert_eq!(rows[0].len(), 4);
    let rest: serde_json::Value = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("HTTP client")
        .post(format!("http://127.0.0.1:{}/api/v2/sql", server.rest_port))
        .json(&serde_json::json!({ "query": sql }))
        .send()
        .await
        .expect("POST /api/v2/sql")
        .json()
        .await
        .expect("SQL response");
    assert_eq!(
        rest["columns"],
        serde_json::json!(["?column?", "?column?_3", "?column?_4", "?column?_2"]),
        "{rest}"
    );
    assert_eq!(
        rest["rows"][0],
        serde_json::json!({"?column?": 1, "?column?_3": 1, "?column?_4": 2, "?column?_2": 3})
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn constant_projection_preserves_quoted_aliases_and_folds_unquoted_ones() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let sql = r#"SELECT $1 AS MixedCase, $1 AS "QuotedCase", ABS($1)"#;
    let rows = extended(&client, sql, &[Type::INT4], &[&1_i32]).await;
    let names: Vec<_> = rows[0].columns().iter().map(|field| field.name()).collect();
    assert_eq!(names, ["mixedcase", "QuotedCase", "abs"]);
    let sql = r#"SELECT 1, 1, 2 AS "__proximadb_unnamed_0", 3 AS MixedCase"#;
    let (names, rows) = simple_answer(&client, sql).await;
    assert_eq!(
        names,
        ["?column?", "?column?", "__proximadb_unnamed_0", "mixedcase"]
    );
    assert_eq!(rows[0][2].as_deref(), Some("2"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn constant_projection_error_ends_the_simple_batch() {
    let server = PgwireTestServer::start().await.expect("server start");
    let mut conn = RawConn::connect(&server).await;
    let messages = conn
        .round_trip(&[(b'Q', cstr("SELECT 1/0; SELECT 2"))])
        .await;
    assert_eq!(
        first_error(&messages).map(|e| e.0).as_deref(),
        Some("22012")
    );
    assert_eq!(messages.iter().map(|m| m.0).collect::<Vec<_>>(), b"EZ");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn constant_projection_rejects_an_extra_argument_list_before_evaluation() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    for sql in [
        "SELECT version(1)()",
        "SELECT version(1/0)()",
        "SELECT abs(1)(-2)",
        "SELECT 2 + abs(1)(-2)",
    ] {
        let extended = ask!(
            conn,
            parse(sql, &[]),
            describe(b'S'),
            bind(&[], &[]),
            execute()
        );
        for answer in [simple(&client, sql).await, extended] {
            assert_eq!(
                answer.error.as_ref().map(|e| e.0.as_str()),
                Some("42601"),
                "{sql}: {}",
                show(&answer)
            );
            assert!(answer.rows.is_empty());
        }
    }
    let (_, rows) = simple_answer(&client, "SELECT abs(-2)").await;
    assert_eq!(rows, vec![vec![Some("2".to_string())]]);
}

/// A value written to an integer or REAL column is checked against the
/// column's type as PostgreSQL checks it, over both protocols: out of range is
/// 22003 and nothing is stored (`3000000000` into an INT used to be stored as
/// `-1294967296`), a fraction rounds half away from zero, and integer text is
/// read with its surrounding white space skipped (` 7` used to be XX000).
/// A WHERE compared with a NULL parameter matches no row (it used to fail
/// XX000 "Cannot convert NULL to string"), and `fl > 0 - $1` bound to `-5`, or
/// written `0 - -5`, is evaluated (both used to match no row). Each answer is
/// PostgreSQL 19's.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn integer_ranges_null_parameters_and_constant_arithmetic_answer_as_postgresql() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let table = unique("bt");
    let mut setup =
        format!("CREATE TABLE {table} (id INT PRIMARY KEY, s SMALLINT, b BIGINT, r REAL, fl INT)");
    for i in 1..=10 {
        setup.push_str(&format!("; INSERT INTO {table} (id, fl) VALUES ({i}, {i})"));
    }
    client.batch_execute(&setup).await.expect("create and fill");

    // Out of range, as literals, as text, and through UPDATE and ON CONFLICT.
    for (sql, message) in [
        (
            format!("INSERT INTO {table} (id) VALUES (3000000000)"),
            "integer out of range",
        ),
        (
            format!("INSERT INTO {table} (id, s) VALUES (11, 40000)"),
            "smallint out of range",
        ),
        (
            format!("INSERT INTO {table} (id, b) VALUES (11, 9223372036854775808)"),
            "bigint out of range",
        ),
        (
            format!("INSERT INTO {table} (id) VALUES ('3000000000')"),
            "value \"3000000000\" is out of range for type integer",
        ),
        (
            format!("INSERT INTO {table} (id, fl) VALUES (11, 2147483647.5)"),
            "integer out of range",
        ),
        (
            format!("UPDATE {table} SET fl = 3000000000 WHERE id = 1"),
            "integer out of range",
        ),
        (
            format!(
                "INSERT INTO {table} (id) VALUES (1) ON CONFLICT (id) DO UPDATE SET fl = 3000000000"
            ),
            "integer out of range",
        ),
    ] {
        // PostgreSQL's code and message; an INSERT's message carries the
        // server's "Insert failed: " prefix (a difference this test leaves).
        let (code, text) = simple_error(&client, &sql).await;
        assert_eq!(code, "22003", "{sql}");
        assert!(
            text == message || text == format!("Insert failed: {message}"),
            "{sql}: {text}"
        );
    }
    // A REAL too large or too small to stay representable: PostgreSQL 19
    // refuses `1e300`, `1e-46`, `-1e-50` and `1e-300` alike (22003, "… is out
    // of range for type real"), never storing `inf` or `0`.
    for sql in [
        format!("INSERT INTO {table} (id, r) VALUES (11, 1e300)"),
        format!("INSERT INTO {table} (id, r) VALUES (11, 1e-50)"),
        format!("INSERT INTO {table} (id, r) VALUES (11, 1e-46)"),
        format!("INSERT INTO {table} (id, r) VALUES (11, -1e-50)"),
        format!("INSERT INTO {table} (id, r) VALUES (11, 1e-300)"),
    ] {
        let answer = simple(&client, &sql).await;
        assert_eq!(
            answer.error.as_ref().map(|e| e.0.as_str()),
            Some("22003"),
            "{sql}: {}",
            show(&answer)
        );
    }
    // A bound parameter, untyped and typed int4: refused the same way.
    for types in [&[][..], &[Type::INT4][..]] {
        let sql = format!("INSERT INTO {table} (id) VALUES ($1)");
        let answer = ask!(
            conn,
            parse(&sql, types),
            bind(&[Some("3000000000")], &[]),
            execute()
        );
        assert_eq!(
            answer.error.as_ref().map(|e| e.0.as_str()),
            Some("22003"),
            "{types:?}: {}",
            show(&answer)
        );
    }

    // In range: rounding, and integer text with white space around it, over
    // both protocols.
    client
        .batch_execute(&format!(
            "INSERT INTO {table} (id, fl) VALUES (21, 2.5); \
             INSERT INTO {table} (id, fl) VALUES (22, -2.5); \
             INSERT INTO {table} (id) VALUES (' 23 ')"
        ))
        .await
        .expect("rounding and white space");
    for (types, value) in [(&[][..], " 24"), (&[Type::INT4][..], "25 ")] {
        let sql = format!("INSERT INTO {table} (id) VALUES ($1)");
        let answer = ask!(
            conn,
            parse(&sql, types),
            bind(&[Some(value)], &[]),
            execute()
        );
        assert_eq!(answer.error, None, "{value:?}: {}", show(&answer));
    }
    let (_, rows) = simple_answer(
        &client,
        &format!("SELECT id, s, b, r, fl FROM {table} WHERE id > 10 OR id < 0 ORDER BY id"),
    )
    .await;
    let cell = |v: &str| Some(v.to_string());
    assert_eq!(
        rows,
        vec![
            vec![cell("21"), None, None, None, cell("3")],
            vec![cell("22"), None, None, None, cell("-3")],
            vec![cell("23"), None, None, None, None],
            vec![cell("24"), None, None, None, None],
            vec![cell("25"), None, None, None, None],
        ],
        "no refused write stored a row"
    );
    let (_, rows) = simple_answer(&client, &format!("SELECT fl FROM {table} WHERE id = 1")).await;
    assert_eq!(
        rows,
        vec![vec![cell("1")]],
        "a refused UPDATE changed nothing"
    );

    // `fl > 0 - -5`: rows 6..10, literal and bound, untyped and int4.
    let six_to_ten: Vec<Vec<Option<String>>> =
        (6..=10).map(|i| vec![Some(i.to_string())]).collect();
    let sql = format!("SELECT id FROM {table} WHERE fl > 0 - -5 ORDER BY id");
    assert_eq!(simple(&client, &sql).await.rows, six_to_ten, "{sql}");
    let sql = format!("SELECT id FROM {table} WHERE fl > 0-$1 ORDER BY id");
    for types in [&[][..], &[Type::INT4][..]] {
        let answer = ask!(
            conn,
            parse(&sql, types),
            bind(&[Some("-5")], &[]),
            execute()
        );
        assert_eq!(answer.error, None, "{types:?}: {}", show(&answer));
        assert_eq!(answer.rows, six_to_ten, "{types:?}");
    }

    // Constant NUMERIC arithmetic is a number, never compared as text:
    // `1.5 * 2` is 3.0, so rows 4..10 (it was refused, 0A000).
    let four_to_ten: Vec<Vec<Option<String>>> =
        (4..=10).map(|i| vec![Some(i.to_string())]).collect();
    let answer = simple(
        &client,
        &format!("SELECT id FROM {table} WHERE fl > 1.5 * 2 ORDER BY id"),
    )
    .await;
    assert_eq!(answer.error, None, "{}", show(&answer));
    assert_eq!(answer.rows, four_to_ten);

    // `id = $1` bound NULL, and `id = NULL`: no row, no error.
    let answer = simple(&client, &format!("SELECT id FROM {table} WHERE id = NULL")).await;
    assert_eq!((answer.error, answer.rows.len()), (None, 0));
    let sql = format!("SELECT id FROM {table} WHERE id = $1");
    for types in [&[][..], &[Type::INT4][..]] {
        let answer = ask!(conn, parse(&sql, types), bind(&[None], &[]), execute());
        assert_eq!(answer.error, None, "{types:?}: {}", show(&answer));
        assert!(answer.rows.is_empty(), "{types:?}: {}", show(&answer));
        // White space around an integer parameter is skipped.
        let answer = ask!(
            conn,
            parse(&sql, types),
            bind(&[Some(" 7")], &[]),
            execute()
        );
        assert_eq!(answer.error, None, "{types:?}: {}", show(&answer));
        assert_eq!(answer.rows, vec![vec![Some("7".to_string())]], "{types:?}");
    }
    let answer = simple(
        &client,
        &format!("UPDATE {table} SET fl = 0 WHERE id = NULL"),
    )
    .await;
    assert_eq!(answer.error, None, "{}", show(&answer));
    assert_eq!(answer.tags, vec!["0".to_string()], "no row updated");
}

/// A predicate with NULL — in the column, in the literals, in the bound
/// parameters, in the `BETWEEN` bounds — follows PostgreSQL's three-valued
/// logic over both protocols: unknown matches no row, `IN (…, NULL)` is true
/// only through its other values, and `NOT IN (…, NULL)` and `NOT BETWEEN`
/// with a NULL bound are never true. `CAST(text AS integer)` in a DO UPDATE
/// reads the text as `int4in` does (white space skipped). The answers are
/// PostgreSQL 19's. In a TEXT column the empty string is a value — never the
/// NULL marker — in SELECT, UPDATE and DELETE alike, bound as a parameter too.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn null_predicates_follow_three_valued_logic() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let table = unique("nv");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, v INT); \
             INSERT INTO {table} (id, v) VALUES (1, NULL), (2, 5), (3, NULL), (4, 7)"
        ))
        .await
        .expect("create and fill");

    for (sql, expected) in [
        // Unknown never matches — including the negations.
        (
            format!("SELECT id FROM {table} WHERE v <> 5 ORDER BY id"),
            vec![4],
        ),
        (
            format!("SELECT id FROM {table} WHERE v != 5 ORDER BY id"),
            vec![4],
        ),
        (
            format!("SELECT id FROM {table} WHERE v NOT IN (5) ORDER BY id"),
            vec![4],
        ),
        (
            format!("SELECT id FROM {table} WHERE v NOT BETWEEN 5 AND 6 ORDER BY id"),
            vec![4],
        ),
        (
            format!("SELECT id FROM {table} WHERE v BETWEEN 5 AND 6 ORDER BY id"),
            vec![2],
        ),
        // A NULL literal: still unknown.
        (
            format!("SELECT id FROM {table} WHERE v <> NULL ORDER BY id"),
            vec![],
        ),
        (
            format!("SELECT id FROM {table} WHERE v > NULL ORDER BY id"),
            vec![],
        ),
        // A NULL BETWEEN bound: the whole predicate is unknown.
        (
            format!("SELECT id FROM {table} WHERE v BETWEEN NULL AND 7 ORDER BY id"),
            vec![],
        ),
        (
            format!("SELECT id FROM {table} WHERE v NOT BETWEEN NULL AND 7 ORDER BY id"),
            vec![],
        ),
        (
            format!("SELECT id FROM {table} WHERE v NOT BETWEEN 5 AND NULL ORDER BY id"),
            vec![],
        ),
        // IN: true only through its other values; NOT IN with a NULL: never.
        (
            format!("SELECT id FROM {table} WHERE v IN (5, NULL) ORDER BY id"),
            vec![2],
        ),
        (
            format!("SELECT id FROM {table} WHERE v IN (NULL) ORDER BY id"),
            vec![],
        ),
        (
            format!("SELECT id FROM {table} WHERE v NOT IN (5, NULL) ORDER BY id"),
            vec![],
        ),
    ] {
        let answer = simple(&client, &sql).await;
        assert_eq!(answer.error, None, "{}: {}", sql, show(&answer));
        assert_eq!(answered_ids(&sql, &answer.rows), expected, "{sql}");
    }
    for (sql, params, expected) in [
        (
            "SELECT id FROM {t} WHERE v <> $1 ORDER BY id",
            vec![Some("5")],
            vec![4],
        ),
        (
            "SELECT id FROM {t} WHERE v <> $1 ORDER BY id",
            vec![None],
            vec![],
        ),
        (
            "SELECT id FROM {t} WHERE v = $1 ORDER BY id",
            vec![None],
            vec![],
        ),
        (
            "SELECT id FROM {t} WHERE v NOT BETWEEN $1 AND $2 ORDER BY id",
            vec![Some("5"), Some("6")],
            vec![4],
        ),
        (
            "SELECT id FROM {t} WHERE v NOT BETWEEN $1 AND $2 ORDER BY id",
            vec![Some("5"), None],
            vec![],
        ),
        (
            "SELECT id FROM {t} WHERE v NOT IN ($1, $2) ORDER BY id",
            vec![Some("5"), None],
            vec![],
        ),
    ] {
        let sql = sql.replace("{t}", &table);
        let answer = ask!(conn, parse(&sql, &[]), bind(&params, &[]), execute());
        assert_eq!(answer.error, None, "{}: {}", sql, show(&answer));
        assert_eq!(answered_ids(&sql, &answer.rows), expected, "{sql}");
    }

    // UPDATE and DELETE with an unknown predicate touch no row; a NULL bind on
    // the SET side stores NULL.
    for sql in [
        format!("UPDATE {table} SET v = 0 WHERE v <> NULL"),
        format!("UPDATE {table} SET v = 0 WHERE v NOT IN (NULL)"),
        format!("DELETE FROM {table} WHERE v NOT BETWEEN NULL AND 9"),
    ] {
        let answer = simple(&client, &sql).await;
        assert_eq!(answer.error, None, "{}: {}", sql, show(&answer));
        assert_eq!(answer.tags, vec!["0".to_string()], "{sql}");
    }
    let sql = format!("UPDATE {table} SET v = $1 WHERE id = 2");
    let answer = ask!(conn, parse(&sql, &[]), bind(&[Some(" 6 ")], &[]), execute());
    assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
    let (_, rows) = simple_answer(&client, &format!("SELECT v FROM {table} WHERE id = 2")).await;
    assert_eq!(rows, vec![vec![Some("6".to_string())]]);

    // `CAST(text AS integer)` in a DO UPDATE reads the text as `int4in` does.
    simple_answer(
        &client,
        &format!("INSERT INTO {table} (id, v) VALUES (9, 1)"),
    )
    .await;
    let sql = format!(
        "INSERT INTO {table} (id, v) VALUES (9, 1) \
         ON CONFLICT (id) DO UPDATE SET v = ' 7 '::INT"
    );
    simple_answer(&client, &sql).await;
    let (_, rows) = simple_answer(&client, &format!("SELECT v FROM {table} WHERE id = 9")).await;
    assert_eq!(rows, vec![vec![Some("7".to_string())]], "{sql}");

    // A TEXT column holds 'a', '', NULL, 'b', '', 'ab', NULL (ids 1..=7): the
    // empty string is a value, and only NULL is unknown. PostgreSQL 19's rows.
    let texts = unique("nvt");
    let seed = format!(
        "INSERT INTO {texts} (id, txt, fl) VALUES \
         (1, 'a', 1), (2, '', NULL), (3, NULL, NULL), (4, 'b', NULL), (5, '', NULL), \
         (6, 'ab', NULL), (7, NULL, NULL)"
    );
    client
        .batch_execute(&format!(
            "CREATE TABLE {texts} (id INT PRIMARY KEY, txt TEXT, fl INT); {seed}"
        ))
        .await
        .expect("text table");
    let non_empty = vec![1, 4, 6];
    for (predicate, expected) in [
        ("txt <> 'a'", vec![2, 4, 5, 6]),
        ("txt != 'a'", vec![2, 4, 5, 6]),
        ("txt NOT IN ('a')", vec![2, 4, 5, 6]),
        ("txt NOT IN ('z')", vec![1, 2, 4, 5, 6]),
        ("txt LIKE '%'", vec![1, 2, 4, 5, 6]),
        ("txt NOT LIKE 'z%'", vec![1, 2, 4, 5, 6]),
        ("txt NOT BETWEEN 'x' AND 'z'", vec![1, 2, 4, 5, 6]),
        ("txt = ''", vec![2, 5]),
        ("txt IN ('')", vec![2, 5]),
        ("txt NOT IN ('')", non_empty.clone()),
        ("txt LIKE ''", vec![2, 5]),
        ("txt BETWEEN '' AND 'b'", vec![1, 2, 4, 5, 6]),
        ("fl = 1 OR txt = ''", vec![1, 2, 5]),
        ("fl = 1 OR txt <> 'a'", vec![1, 2, 4, 5, 6]),
        ("txt IS NULL", vec![3, 7]),
        ("txt IS NOT NULL", vec![1, 2, 4, 5, 6]),
        // A NULL pattern makes LIKE and NOT LIKE unknown.
        ("txt LIKE NULL", vec![]),
        ("txt NOT LIKE NULL", vec![]),
    ] {
        let sql = format!("SELECT id FROM {texts} WHERE {predicate} ORDER BY id");
        let answer = simple(&client, &sql).await;
        assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
        assert_eq!(answered_ids(&sql, &answer.rows), expected, "{sql}");
    }
    // The same predicates bound as parameters, untyped and typed text: `''`
    // is a value, NULL is unknown.
    for (types, bound, predicate, expected) in [
        (&[][..], Some(""), "txt = $1", vec![2, 5]),
        (&[][..], Some(""), "txt <> $1", non_empty.clone()),
        (&[][..], Some(""), "txt IN ($1)", vec![2, 5]),
        (&[][..], Some(""), "txt NOT IN ($1)", non_empty.clone()),
        (&[][..], Some(""), "txt LIKE $1", vec![2, 5]),
        (&[Type::TEXT][..], Some(""), "txt = $1", vec![2, 5]),
        (&[Type::TEXT][..], Some(""), "txt <> $1", non_empty.clone()),
        (&[Type::TEXT][..], None, "txt = $1", vec![]),
        (&[Type::TEXT][..], None, "txt <> $1", vec![]),
        (&[Type::TEXT][..], None, "txt LIKE $1", vec![]),
        (&[Type::TEXT][..], None, "txt NOT LIKE $1", vec![]),
    ] {
        let sql = format!("SELECT id FROM {texts} WHERE {predicate} ORDER BY id");
        let answer = ask!(conn, parse(&sql, types), bind(&[bound], &[]), execute());
        assert_eq!(
            answer.error,
            None,
            "{sql} ({types:?}, {bound:?}): {}",
            show(&answer)
        );
        assert_eq!(
            answered_ids(&sql, &answer.rows),
            expected,
            "{sql} ({types:?}, {bound:?})"
        );
    }
    // In an UPDATE's and a DELETE's WHERE: the rows each touches.
    for (predicate, expected) in [
        ("txt <> 'a'", vec![2, 4, 5, 6]),
        ("txt = ''", vec![2, 5]),
        ("txt NOT IN ('z')", vec![1, 2, 4, 5, 6]),
        ("txt LIKE '%'", vec![1, 2, 4, 5, 6]),
        ("txt IS NULL", vec![3, 7]),
    ] {
        for write in [
            format!("UPDATE {texts} SET fl = 99 WHERE {predicate}"),
            format!("DELETE FROM {texts} WHERE {predicate}"),
        ] {
            reseed(&client, &texts, &seed).await;
            let answer = simple(&client, &write).await;
            assert_eq!(answer.error, None, "{write}: {}", show(&answer));
            let touched = rows_touched_by(&client, &texts, &write).await;
            let count = touched.len().to_string();
            assert_eq!(answer.tags, vec![count], "{write}");
            assert_eq!(touched, expected, "{write}");
        }
    }
    // Bound `''` in a write's WHERE touches exactly the two empty rows; a
    // NULL LIKE pattern — literal or bound — makes LIKE and NOT LIKE unknown,
    // so neither an UPDATE nor a DELETE with one touches a row.
    for (predicate, bound, touched) in [
        ("txt = $1", Some(""), vec![2, 5]),
        ("txt LIKE $1", None, vec![]),
        ("txt NOT LIKE $1", None, vec![]),
        ("txt NOT LIKE NULL", None, vec![]),
    ] {
        for write in [
            format!("UPDATE {texts} SET fl = 99 WHERE {predicate}"),
            format!("DELETE FROM {texts} WHERE {predicate}"),
        ] {
            reseed(&client, &texts, &seed).await;
            let params: Vec<Option<&str>> = if predicate.contains("$1") {
                vec![bound]
            } else {
                Vec::new()
            };
            let answer = text_bound(&mut conn, &write, &[], &params).await;
            assert_eq!(answer.error, None, "{write}: {}", show(&answer));
            // The extended protocol's CommandComplete carries the verb.
            let verb = write.split_whitespace().next().unwrap();
            assert_eq!(
                answer.tags,
                vec![format!("{verb} {}", touched.len())],
                "{write}"
            );
            assert_eq!(
                rows_touched_by(&client, &texts, &write).await,
                touched,
                "{write}"
            );
        }
    }
}

async fn assert_connection_alive(conn: &mut RawConn, sql: &str) {
    let alive = typed_query(conn, "SELECT 1", &[], &[]).await;
    assert_eq!(alive.error, None, "after {sql}: {}", show(&alive));
    assert_eq!(alive.rows, vec![vec![Some("1".to_string())]], "after {sql}");
}

async fn assert_matching_ids(
    client: &tokio_postgres::Client,
    table: &str,
    predicate: &str,
    expected: &[i64],
) {
    let sql = format!("SELECT id FROM {table} WHERE {predicate}");
    let answer = simple(client, &sql).await;
    assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
    assert_eq!(answered_ids(&sql, &answer.rows), expected, "{sql}");
}

/// The ids `sql` answered in its first column: in the answer's order when the
/// statement asks for one, ascending when it does not, since SQL then leaves
/// the order to the reader.
fn answered_ids(sql: &str, rows: &[Vec<Option<String>>]) -> Vec<i64> {
    let mut ids: Vec<i64> = rows
        .iter()
        .map(|row| row[0].as_deref().unwrap().parse().unwrap())
        .collect();
    if !sql.contains("ORDER BY") {
        ids.sort_unstable();
    }
    ids
}

/// A write's outcome as a test compares it: `Ok(cell)` is the first cell of
/// `SELECT {read}` once the write was accepted (`None` for SQL NULL), `Err`
/// the SQLSTATE and message of its refusal.
type Stored = Result<Option<String>, (String, String)>;

fn stored(cell: Option<&str>) -> Stored {
    Ok(cell.map(str::to_string))
}

fn refused(code: &str, message: &str) -> Stored {
    Err((code.to_string(), message.to_string()))
}

/// Run the one write `sql` over the simple protocol and read `SELECT {read}`
/// back; a refused write is its error, with nothing read.
async fn write_then_read(client: &tokio_postgres::Client, sql: &str, read: &str) -> Stored {
    bound_write_then_read(client, simple(client, sql).await, read).await
}

/// One extended-protocol round trip — Parse, Bind (text parameters),
/// Execute — as an [`Answer`].
async fn text_bound(
    conn: &mut RawConn,
    sql: &str,
    types: &[Type],
    params: &[Option<&str>],
) -> Answer {
    wire_answer(
        &conn
            .round_trip(&[parse(sql, types), bind(params, &[]), execute()])
            .await,
    )
}

/// [`text_bound`] with binary-format parameters.
async fn binary_bound(conn: &mut RawConn, sql: &str, types: &[Type], params: &[&[u8]]) -> Answer {
    wire_answer(
        &conn
            .round_trip(&[parse(sql, types), bind_bytes(params, 1), execute()])
            .await,
    )
}

/// `sql` bound three ways with the value 2.5 — float4 text, float8 text,
/// float8 binary — as drivers bind a float parameter, each with its kind.
async fn two_point_five_binds(
    conn: &mut RawConn,
    sql: &str,
    f8: &Type,
    f4: &Type,
) -> Vec<(&'static str, Answer)> {
    vec![
        (
            "float4 text",
            text_bound(conn, sql, std::slice::from_ref(f4), &[Some("2.5")]).await,
        ),
        (
            "float8 text",
            text_bound(conn, sql, std::slice::from_ref(f8), &[Some("2.5")]).await,
        ),
        (
            "float8 binary",
            binary_bound(
                conn,
                sql,
                std::slice::from_ref(f8),
                &[&2.5f64.to_be_bytes()],
            )
            .await,
        ),
    ]
}

/// The outcome of a bound write followed by `SELECT {read}`: a refusal keeps
/// the SQLSTATE and message PostgreSQL's prefix-free form, a stored value is
/// the first cell read back.
async fn bound_write_then_read(
    client: &tokio_postgres::Client,
    bound: Answer,
    read: &str,
) -> Stored {
    match bound.error {
        Some((code, message)) => refused(&code, message.trim_start_matches("Insert failed: ")),
        None => {
            let (_, rows) = simple_answer(client, &format!("SELECT {read}")).await;
            Ok(rows.first().and_then(|row| row[0].clone()))
        }
    }
}

/// Empty the table the `seed` of [`rows_touched_by`] fills (ids 1..=7, `fl`
/// NULL everywhere but row 1) and fill it again.
async fn reseed(client: &tokio_postgres::Client, table: &str, seed: &str) {
    client
        .batch_execute(&format!("DELETE FROM {table} WHERE id <= 7; {seed}"))
        .await
        .expect("reseed");
}

/// After the one UPDATE (`… SET fl = 99 WHERE …`) or DELETE `write` ran
/// against the seeded table: the ids it touched — an UPDATE's are the rows
/// whose `fl` is now 99, a DELETE's the seeded ids that are gone.
async fn rows_touched_by(client: &tokio_postgres::Client, table: &str, write: &str) -> Vec<i64> {
    let (_, rows) = simple_answer(client, &format!("SELECT id, fl FROM {table} ORDER BY id")).await;
    let (updated, remaining): (Vec<i64>, Vec<i64>) =
        rows.iter()
            .fold((Vec::new(), Vec::new()), |(mut u, mut r), row| {
                let id: i64 = row[0].as_deref().unwrap().parse().unwrap();
                if row[1].as_deref() == Some("99") {
                    u.push(id);
                }
                r.push(id);
                (u, r)
            });
    if write.starts_with("DELETE") {
        (1..=7).filter(|id| !remaining.contains(id)).collect()
    } else {
        updated
    }
}

/// Exact NUMERIC literals, float-typed parameters, and typed integer
/// parameters on the write path, each against PostgreSQL 19's answer:
/// `-9223372036854775809` into a BIGINT is 22003 (it used to be wrapped to
/// i64::MIN by an f64 parse); a `.5` fraction above 2^53 still rounds half
/// away from zero (an f64 parse lost it); a float4/float8-typed parameter
/// rounds half to EVEN; a typed-int4 TEXT-format parameter whose text is not
/// an integer is 22P02 at Bind. `+7` stores 7; `1e309` into DOUBLE PRECISION
/// is 22003; a fold with NULL answers no row, not an error.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn exact_numerics_float_rounding_and_typed_integer_parameters() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let table = unique("bt2");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, b BIGINT, i INT, s SMALLINT, r REAL, d DOUBLE PRECISION, fl INT)"
        ))
        .await
        .expect("create");

    // B1: the magnitude just past i64 must not wrap through an f64.
    for sql in [
        format!("INSERT INTO {table} (id, b) VALUES (1, -9223372036854775809)"),
        format!("INSERT INTO {table} (id, b) VALUES (1, -9223372036854775809.0)"),
        format!("INSERT INTO {table} (id, b) VALUES (1, -9223372036854775808.5)"),
        format!("UPDATE {table} SET b = -9223372036854775809 WHERE id = 1"),
    ] {
        assert_eq!(simple_error(&client, &sql).await.0, "22003", "{sql}");
    }
    // Bound: untyped (inferred from the column) and typed int8. PostgreSQL
    // infers the untyped parameter as bigint and refuses at Bind (22003);
    // a fraction-free magnitude past i64 is an overflow, never a not-a-number.
    let sql = format!("INSERT INTO {table} (id, b) VALUES (1, $1)");
    for types in [&[][..], &[Type::INT8][..]] {
        let answer = ask!(
            conn,
            parse(&sql, types),
            bind(&[Some("-9223372036854775809")], &[]),
            execute()
        );
        assert_eq!(
            answer.error.as_ref().map(|e| e.0.as_str()),
            Some("22003"),
            "{sql} ({types:?})"
        );
    }
    let (_, rows) = simple_answer(&client, &format!("SELECT count(*) FROM {table}")).await;
    assert_eq!(rows, vec![vec![Some("0".to_string())]], "nothing stored");
    // In range: -9223372036854775808 itself stores.
    let answer = simple(
        &client,
        &format!("INSERT INTO {table} (id, b) VALUES (2, -9223372036854775808)"),
    )
    .await;
    assert_eq!(answer.error, None, "{}", show(&answer));

    // B3: a .5 fraction above 2^53 rounds half away from zero, exactly.
    for sql in [
        format!("INSERT INTO {table} (id, b) VALUES (3, 4611686018427387904.5)"),
        format!("INSERT INTO {table} (id, b) VALUES (4, -4611686018427387904.5)"),
        format!("INSERT INTO {table} (id, b) VALUES (5, 9007199254740992.5)"),
    ] {
        simple_answer(&client, &sql).await;
    }
    let (_, rows) = simple_answer(
        &client,
        &format!("SELECT id, b FROM {table} WHERE id IN (3, 4, 5) ORDER BY id"),
    )
    .await;
    assert_eq!(
        rows,
        vec![
            vec![
                Some("3".to_string()),
                Some("4611686018427387905".to_string())
            ],
            vec![
                Some("4".to_string()),
                Some("-4611686018427387905".to_string())
            ],
            vec![Some("5".to_string()), Some("9007199254740993".to_string())],
        ]
    );

    // B2: a float-typed parameter rounds half to EVEN (2.5 → 2, 0.5 → 0,
    // -2.5 → -2, 3.5 → 4), text and binary alike.
    client
        .batch_execute(&format!(
            "INSERT INTO {table} (id, b, i, s) VALUES (6, 7, 7, 7)"
        ))
        .await
        .expect("seed 7s");
    // Text-format float-typed parameters (float8/float4 oids), exactly as a
    // driver binds them.
    let sql =
        format!("UPDATE {table} SET b = $1::float8, i = $2::float4, s = $3::float8 WHERE id = 6");
    let answer = ask!(
        conn,
        parse(&sql, &[Type::FLOAT8, Type::FLOAT4, Type::FLOAT8]),
        bind(&[Some("2.5"), Some("2.5"), Some("0.5")], &[]),
        execute()
    );
    assert_eq!(answer.error, None, "{}: {}", sql, show(&answer));
    let (_, rows) = simple_answer(
        &client,
        &format!("SELECT b, i, s FROM {table} WHERE id = 6"),
    )
    .await;
    assert_eq!(
        rows,
        vec![vec![
            Some("2".to_string()),
            Some("2".to_string()),
            Some("0".to_string())
        ]]
    );
    // A NUMERIC literal with the same fraction rounds half AWAY (2.5 → 3):
    // the two kinds stay distinct end to end.
    let answer = simple(&client, &format!("UPDATE {table} SET b = 2.5 WHERE id = 6")).await;
    assert_eq!(answer.error, None, "{}", show(&answer));
    let (_, rows) = simple_answer(&client, &format!("SELECT b FROM {table} WHERE id = 6")).await;
    assert_eq!(rows, vec![vec![Some("3".to_string())]]);

    // B4: a typed-int4 TEXT-format parameter that is not an integer is
    // 22P02 at Bind, with PostgreSQL's message.
    for value in ["2.5", "7.0"] {
        let sql = format!("INSERT INTO {table} (id) VALUES ($1)");
        let answer = ask!(
            conn,
            parse(&sql, &[Type::INT4]),
            bind(&[Some(value)], &[]),
            execute()
        );
        assert_eq!(
            answer.error,
            Some((
                "22P02".to_string(),
                format!("invalid input syntax for type integer: \"{value}\""),
            )),
            "{value:?}: {}",
            show(&answer)
        );
    }

    // +7 stores 7; 1e309 into DOUBLE PRECISION is 22003.
    simple_answer(
        &client,
        &format!("INSERT INTO {table} (id, i) VALUES (8, +7)"),
    )
    .await;
    let (_, rows) = simple_answer(&client, &format!("SELECT i FROM {table} WHERE id = 8")).await;
    assert_eq!(rows, vec![vec![Some("7".to_string())]]);
    let sql = format!("INSERT INTO {table} (id, d) VALUES (9, 1e309)");
    assert_eq!(simple_error(&client, &sql).await.0, "22003", "{sql}");

    // A fold with NULL answers no row, not an error.
    client
        .batch_execute(&format!(
            "INSERT INTO {table} (id, fl) VALUES (10, 1), (11, 2)"
        ))
        .await
        .expect("seed fl");
    for sql in [
        format!("SELECT id FROM {table} WHERE id = 0 - NULL"),
        format!("SELECT id FROM {table} WHERE fl > 1 + NULL"),
    ] {
        assert!(simple_answer(&client, &sql).await.1.is_empty(), "{sql}");
    }
    let sql = format!("SELECT id FROM {table} WHERE fl > 0-$1");
    let answer = ask!(conn, parse(&sql, &[]), bind(&[None], &[]), execute());
    assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
    assert!(answer.rows.is_empty(), "{}: {}", sql, show(&answer));

    // NULL column values never match a negated predicate.
    let t2 = unique("nt");
    client
        .batch_execute(&format!(
            "CREATE TABLE {t2} (id INT PRIMARY KEY, txt TEXT, fl INT); \
             INSERT INTO {t2} (id, txt, fl) VALUES (1, NULL, NULL), (2, 'b', 2), (3, 'abc', 8)"
        ))
        .await
        .expect("null-column table");
    for (sql, expected) in [
        ("SELECT id FROM {t} WHERE txt <> 'b' ORDER BY id", vec![3]),
        (
            "SELECT id FROM {t} WHERE txt NOT LIKE 'a%' ORDER BY id",
            vec![2],
        ),
        (
            "SELECT id FROM {t} WHERE txt LIKE '%' ORDER BY id",
            vec![2, 3],
        ),
        (
            "SELECT id FROM {t} WHERE fl NOT BETWEEN 1 AND 5 ORDER BY id",
            vec![3],
        ),
        (
            "SELECT id FROM {t} WHERE fl NOT IN (1, 2, 3) ORDER BY id",
            vec![3],
        ),
    ] {
        let sql = sql.replace("{t}", &t2);
        let answer = simple(&client, &sql).await;
        assert_eq!(answer.error, None, "{}: {}", sql, show(&answer));
        assert_eq!(answered_ids(&sql, &answer.rows), expected, "{sql}");
    }

    // `^` in a legacy WHERE is refused, never silently empty.
    let sql = format!("SELECT id FROM {t2} WHERE fl > 2 ^ 3");
    assert_eq!(simple_error(&client, &sql).await.0, "0A000", "{sql}");
}

/// `INSERT INTO {table} (id, {column}) VALUES (7, $1)` — one parameter of
/// type `ty`, text format — after clearing row 7: the stored `column` value
/// or the refusal.
async fn insert_one_text(
    conn: &mut RawConn,
    client: &tokio_postgres::Client,
    table: &str,
    column: &str,
    ty: &Type,
    value: &str,
) -> Stored {
    let _ = simple(client, &format!("DELETE FROM {table} WHERE id = 7")).await;
    let sql = format!("INSERT INTO {table} (id, {column}) VALUES (7, $1)");
    let answer = text_bound(conn, &sql, std::slice::from_ref(ty), &[Some(value)]).await;
    bound_write_then_read(
        client,
        answer,
        &format!("{column} FROM {table} WHERE id = 7"),
    )
    .await
}

/// [`insert_one_text`] with a binary-format parameter.
async fn insert_one_binary(
    conn: &mut RawConn,
    client: &tokio_postgres::Client,
    table: &str,
    column: &str,
    ty: &Type,
    value: &[u8],
) -> Stored {
    let _ = simple(client, &format!("DELETE FROM {table} WHERE id = 7")).await;
    let sql = format!("INSERT INTO {table} (id, {column}) VALUES (7, $1)");
    let answer = binary_bound(conn, &sql, std::slice::from_ref(ty), &[value]).await;
    bound_write_then_read(
        client,
        answer,
        &format!("{column} FROM {table} WHERE id = 7"),
    )
    .await
}

/// A float4/float8-typed parameter reaches the write path as a float, as a
/// driver binds it — typed, with no cast in the SQL text, in the text and the
/// binary format — through INSERT, UPDATE and ON CONFLICT: assigned to an
/// integer column it rounds half to EVEN (PostgreSQL's float→int assignment),
/// a value past the column's type is 22003, a double a REAL cannot hold is
/// 22003, and into TEXT it is rendered by the float output function. A
/// NUMERIC-typed parameter keeps rounding half AWAY from zero and keeps its
/// digits in TEXT. PostgreSQL 19's answers.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn float_typed_parameters_reach_the_write_path_as_floats() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let table = unique("tv");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, b BIGINT, fl INT, s SMALLINT, r REAL, txt TEXT); \
             INSERT INTO {table} (id, b, fl) VALUES (6, 7, 7)"
        ))
        .await
        .expect("create");
    let (f8, f4, num) = (&Type::FLOAT8, &Type::FLOAT4, &Type::NUMERIC);
    let overflow = refused("22003", "value out of range: overflow");

    // INSERT: a float-typed parameter rounds half to even into every integer
    // column; a NUMERIC-typed one rounds half away from zero.
    for (column, ty, value, expected) in [
        ("b", f8, "2.5", "2"),
        ("b", f8, "0.5", "0"),
        ("b", f8, "-2.5", "-2"),
        ("b", f8, "3.5", "4"),
        ("b", f4, "2.5", "2"),
        ("b", f4, "0.5", "0"),
        ("fl", f8, "2.5", "2"),
        ("s", f4, "0.5", "0"),
        ("b", num, "2.5", "3"),
        ("b", num, "0.5", "1"),
        ("b", num, "-2.5", "-3"),
    ] {
        assert_eq!(
            insert_one_text(&mut conn, &client, &table, column, ty, value).await,
            stored(Some(expected)),
            "{column} {ty:?} {value}"
        );
    }
    for (ty, bytes, expected) in [
        (f8, 2.5f64.to_be_bytes().to_vec(), "2"),
        (f8, (-2.5f64).to_be_bytes().to_vec(), "-2"),
        (f4, 2.5f32.to_be_bytes().to_vec(), "2"),
    ] {
        assert_eq!(
            insert_one_binary(&mut conn, &client, &table, "b", ty, &bytes).await,
            stored(Some(expected)),
            "{ty:?} binary {bytes:?}"
        );
    }

    // UPDATE and ON CONFLICT DO UPDATE (the SET side and EXCLUDED) assign the
    // same way; an out-of-range float is 22003 there, not 42804.
    let sql = format!("UPDATE {table} SET b = $1 WHERE id = 6");
    let read = format!("b FROM {table} WHERE id = 6");
    for (kind, answer) in two_point_five_binds(&mut conn, &sql, f8, f4).await {
        assert_eq!(
            bound_write_then_read(&client, answer, &read).await,
            stored(Some("2")),
            "{sql} {kind}"
        );
    }
    let sql =
        format!("INSERT INTO {table} (id, b) VALUES (6, 5) ON CONFLICT (id) DO UPDATE SET b = $1");
    for (params, bytes, expected) in [
        (Some("3.5"), 3.5f64, "4"),
        (Some("0.5"), 0.5f64, "0"),
        (Some("-2.5"), -2.5f64, "-2"),
        (
            Some("9223372036854775807.4"),
            9_223_372_036_854_775_808.0,
            "22003",
        ),
    ] {
        for (answer, kind) in [
            (
                text_bound(&mut conn, &sql, std::slice::from_ref(f8), &[params]).await,
                "text",
            ),
            (
                binary_bound(
                    &mut conn,
                    &sql,
                    std::slice::from_ref(f8),
                    &[&bytes.to_be_bytes()],
                )
                .await,
                "binary",
            ),
        ] {
            let expected_stored = if expected == "22003" {
                refused("22003", "bigint out of range")
            } else {
                stored(Some(expected))
            };
            assert_eq!(
                bound_write_then_read(&client, answer, &read).await,
                expected_stored,
                "{sql} {kind} {params:?}"
            );
        }
    }
    let sql = format!(
        "INSERT INTO {table} (id, b) VALUES ($1, $2) ON CONFLICT (id) DO UPDATE SET b = EXCLUDED.b"
    );
    let answer = text_bound(
        &mut conn,
        &sql,
        &[Type::INT4, f8.clone()],
        &[Some("6"), Some("2.5")],
    )
    .await;
    assert_eq!(
        bound_write_then_read(&client, answer, &read).await,
        stored(Some("2")),
        "{sql}"
    );
    let fl_read = format!("fl FROM {table} WHERE id = 6");
    // A bare NUMERIC literal on the SET side is assigned as INSERT assigns it:
    // half AWAY from zero (2.5 → 3), where the float forms round half to even.
    for (assignment, expected) in [
        ("3.5::float8", stored(Some("4"))),
        ("3.5::float4", stored(Some("4"))),
        ("2.5", stored(Some("3"))),
        (
            "3000000000::float8",
            refused("22003", "integer out of range"),
        ),
        ("3000000000", refused("22003", "integer out of range")),
    ] {
        let sql = format!(
            "INSERT INTO {table} (id, fl) VALUES (6, 5) ON CONFLICT (id) DO UPDATE SET fl = {assignment}"
        );
        assert_eq!(
            write_then_read(&client, &sql, &fl_read).await,
            expected,
            "{sql}"
        );
    }
    let sql = format!(
        "INSERT INTO {table} (id, fl) VALUES (6, 5) ON CONFLICT (id) DO UPDATE SET fl = $1"
    );
    for (kind, answer) in two_point_five_binds(&mut conn, &sql, f8, f4).await {
        assert_eq!(
            bound_write_then_read(&client, answer, &fl_read).await,
            stored(Some("2")),
            "{sql} {kind}"
        );
    }

    // A double past BIGINT is 22003 in the text format too (the binary format
    // already is).
    let over = refused("22003", "bigint out of range");
    for (ty, bytes) in [
        (f8, 9.223372036854776e18f64.to_be_bytes().to_vec()),
        (f8, 1e19f64.to_be_bytes().to_vec()),
    ] {
        assert_eq!(
            insert_one_binary(&mut conn, &client, &table, "b", ty, &bytes).await,
            over.clone(),
            "{ty:?} {bytes:?}"
        );
    }
    for value in ["9223372036854775807.4", "9223372036854775806.5"] {
        assert_eq!(
            insert_one_text(&mut conn, &client, &table, "b", f8, value).await,
            over.clone(),
            "{value}"
        );
    }
    // A double a REAL cannot hold is 22003 from a float8 parameter — text
    // and binary alike — while a float4 parameter's text is float4in's.
    for (ty, value, expected) in [
        (f8, "3.4028235677973366e38", overflow.clone()),
        (f8, "1e300", overflow.clone()),
        (
            f8,
            "1e-50",
            refused("22003", "value out of range: underflow"),
        ),
    ] {
        assert_eq!(
            insert_one_text(&mut conn, &client, &table, "r", ty, value).await,
            expected,
            "{ty:?} {value}"
        );
    }
    for (bytes, expected) in [
        (
            3.4028235677973366e38f64.to_be_bytes().to_vec(),
            overflow.clone(),
        ),
        (
            1e-50f64.to_be_bytes().to_vec(),
            refused("22003", "value out of range: underflow"),
        ),
        (1.5f64.to_be_bytes().to_vec(), stored(Some("1.5"))),
    ] {
        assert_eq!(
            insert_one_binary(&mut conn, &client, &table, "r", f8, &bytes).await,
            expected,
            "{bytes:?}"
        );
    }
    match insert_one_text(&mut conn, &client, &table, "r", f4, "3.4028235677973366e38").await {
        Ok(Some(cell)) => assert_eq!(cell.parse::<f32>().ok(), Some(f32::MAX), "{cell}"),
        other => panic!("float4 3.4028235677973366e38: {other:?}"),
    }

    // Into TEXT, a float parameter is rendered by the float output function;
    // a NUMERIC parameter keeps its digits.
    for (ty, value, expected) in [
        (f8, "2.50", "2.5"),
        (f8, "1e3", "1000"),
        (f8, "1E2", "100"),
        (f8, "0.10", "0.1"),
        (f4, "2.50", "2.5"),
        (f4, "1e3", "1000"),
        (f4, "0.10", "0.1"),
        (num, "2.50", "2.50"),
    ] {
        assert_eq!(
            insert_one_text(&mut conn, &client, &table, "txt", ty, value).await,
            stored(Some(expected)),
            "{ty:?} {value}"
        );
    }
}

/// Bitwise operators in a legacy-reader WHERE are refused (0A000), never
/// answered with zero rows, and constant integer arithmetic that overflows
/// its operands' type is 22003 while a zero divisor is 22012 — PostgreSQL
/// 19's answers — over the simple and the extended protocol, in a SELECT, an
/// UPDATE and a DELETE; the fold keeps the operands' width (a cast to bigint
/// or a literal past int4 makes the arithmetic int8) and still folds division.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bitwise_and_overflowing_arithmetic_in_a_where_answer_as_postgresql() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let table = unique("fw");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, fl INT); {}",
            (1..=10)
                .map(|i| format!("INSERT INTO {table} (id, fl) VALUES ({i}, {i}); "))
                .collect::<String>()
        ))
        .await
        .expect("create and fill");

    // Bitwise: refused, never silently empty, and a write with it touches
    // nothing. (A write's WHERE is parsed with the GenericDialect, which has
    // no PostgreSQL `#`: that one is its syntax error, 42601.)
    for predicate in [
        "id = 1 << 2",
        "id = 5 & 1",
        "id = 5 | 2",
        "id = 6 # 3",
        "id = 1 >> 2",
    ] {
        let sql = format!("SELECT id FROM {table} WHERE {predicate}");
        assert_eq!(simple_error(&client, &sql).await.0, "0A000", "{sql}");
        for sql in [
            format!("UPDATE {table} SET fl = 99 WHERE {predicate}"),
            format!("DELETE FROM {table} WHERE {predicate}"),
        ] {
            let expected = if predicate.contains('#') {
                "42601"
            } else {
                "0A000"
            };
            assert_eq!(simple_error(&client, &sql).await.0, expected, "{sql}");
        }
    }
    assert_eq!(
        simple(
            &client,
            &format!("SELECT count(*) FROM {table} WHERE fl = 99")
        )
        .await
        .rows,
        vec![vec![Some("0".to_string())]]
    );

    // An int4 fold past int4 is 22003; a zero divisor is 22012.
    for (predicate, code, message) in [
        ("id = 2147483647 + 1", "22003", "integer out of range"),
        ("id = 2147483647 * 2", "22003", "integer out of range"),
        ("id = 0 - -2147483648", "22003", "integer out of range"),
        ("id = -2147483648 / -1", "22003", "integer out of range"),
        (
            "id = 9223372036854775807 + 1",
            "22003",
            "bigint out of range",
        ),
        (
            "id = 32767::smallint + 1::smallint",
            "22003",
            "smallint out of range",
        ),
        ("id = 1 / 0", "22012", "division by zero"),
        ("id = 1 % 0", "22012", "division by zero"),
        // Arithmetic over two untyped texts has no operator to choose, as
        // PostgreSQL says (it answered rows here, the fold reading both as
        // int4).
        (
            "id = '2' - '1'",
            "42725",
            "operator is not unique: unknown - unknown",
        ),
        (
            "id = '1' + '1'",
            "42725",
            "operator is not unique: unknown + unknown",
        ),
        (
            "id = '4' / '2'",
            "42725",
            "operator is not unique: unknown / unknown",
        ),
        ("id = - '1'", "42725", "operator is not unique: - unknown"),
    ] {
        for sql in [
            format!("SELECT id FROM {table} WHERE {predicate}"),
            format!("UPDATE {table} SET fl = 99 WHERE {predicate}"),
            format!("DELETE FROM {table} WHERE {predicate}"),
        ] {
            let (got, text) = simple_error(&client, &sql).await;
            assert_eq!(got, code, "{sql}: {text}");
            assert!(text.ends_with(message), "{sql}: {text}");
            let answer = text_bound(&mut conn, &sql, &[], &[]).await;
            assert_eq!(
                answer.error.as_ref().map(|(c, _)| c.as_str()),
                Some(code),
                "{sql}: {}",
                show(&answer)
            );
        }
    }
    // With int4- and int8-typed parameters, as a driver binds them: the same
    // codes past the width, the same rows within it.
    for (types, predicate, value, expected) in [
        (&[Type::INT4][..], "id = $1 + 1", "2147483647", Err("22003")),
        (&[Type::INT4][..], "id = $1 * 2", "2147483647", Err("22003")),
        (
            &[Type::INT4][..],
            "id = 0 - $1",
            "-2147483648",
            Err("22003"),
        ),
        (&[Type::INT4][..], "id = 1 / $1", "0", Err("22012")),
        (&[Type::INT4][..], "id = $1 + 1", "3", Ok(vec![4])),
        (
            &[Type::INT4][..],
            "id = $1::bigint + 1",
            "2147483647",
            Ok(vec![]),
        ),
        // An int8 parameter under an arithmetic operator keeps its declared
        // type — the one place a bare token, read as int4, cannot say it — so
        // this is bigint arithmetic: no overflow, 0 rows, as PostgreSQL
        // answers (the bare `2147483647 + 1` would be 22003).
        (&[Type::INT8][..], "id = $1 + 1", "2147483647", Ok(vec![])),
    ] {
        let sql = format!("SELECT id FROM {table} WHERE {predicate}");
        let answer = text_bound(&mut conn, &sql, types, &[Some(value)]).await;
        match expected {
            Err(code) => assert_eq!(
                answer.error.as_ref().map(|(c, _)| c.as_str()),
                Some(code),
                "{sql} {value}: {}",
                show(&answer)
            ),
            Ok(expected) => {
                assert_eq!(answer.error, None, "{sql} {value}: {}", show(&answer));
                assert_eq!(answered_ids(&sql, &answer.rows), expected, "{sql} {value}");
            }
        }
    }
    assert_eq!(
        simple(&client, &format!("SELECT count(*) FROM {table}"))
            .await
            .rows,
        vec![vec![Some("10".to_string())]],
        "no refused write touched a row"
    );

    // Within width the fold answers: int8 operands, and integer division.
    for (predicate, expected) in [
        ("id = 4 / 2", vec![2]),
        ("id = 7 / 2", vec![3]),
        ("id = 7 % 4", vec![3]),
        ("id = 1 + 1", vec![2]),
        ("id = 2147483646 + 1", vec![]),
        ("id = 2147483647::bigint + 1", vec![]),
        ("id = 32767::smallint + 1", vec![]),
        ("id = 9223372036854775806 + 1", vec![]),
        ("id = '2' - 1", vec![1]),
        // `x % -1` is 0 for every x (int8mod special-cases -1), so neither
        // matches a row; it used to be 22003 (`bigint out of range`).
        ("id = -9223372036854775808 % -1", vec![]),
        ("id = -2147483648 % -1", vec![]),
    ] {
        assert_matching_ids(&client, &table, predicate, &expected).await;
    }
}

/// Zero with an exponent is zero — `0e1`, `0e10`, `0e200` store 0 into REAL
/// and BIGINT as PostgreSQL does, as a literal and as a parameter — and a
/// DOUBLE PRECISION value that underflows to zero is 22003 (`1e-400`,
/// `2.47e-324`), where `5e-324` is the smallest subnormal and is stored.
/// PostgreSQL 19's answers.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn zero_with_an_exponent_is_zero_and_double_underflow_is_out_of_range() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let table = unique("ze");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, b BIGINT, r REAL, d DOUBLE PRECISION)"
        ))
        .await
        .expect("create");
    for (column, literal) in [
        ("r", "0e1"),
        ("r", "0e10"),
        ("r", "0e50"),
        ("r", "0e-50"),
        ("r", "0.0e10"),
        ("b", "0e101"),
        ("b", "0e200"),
        ("b", "-0e200"),
        ("b", "0.0e150"),
        ("b", "0e+200"),
    ] {
        let sql = format!("INSERT INTO {table} (id, {column}) VALUES (1, {literal})");
        let read = format!("{column} FROM {table} WHERE id = 1");
        assert_eq!(
            write_then_read(&client, &sql, &read).await,
            stored(Some("0")),
            "{sql}"
        );
        let _ = simple(&client, &format!("DELETE FROM {table} WHERE id = 1")).await;
    }
    for (column, ty, value) in [
        ("r", &Type::FLOAT8, "0e10"),
        ("r", &Type::FLOAT4, "0e10"),
        ("b", &Type::NUMERIC, "0e200"),
        ("r", &Type::FLOAT8, "0e-400"),
    ] {
        assert_eq!(
            insert_one_text(&mut conn, &client, &table, column, ty, value).await,
            stored(Some("0")),
            "{column} {ty:?} {value}"
        );
    }
    for (column, value) in [("r", "0e10"), ("d", "0e-400")] {
        let _ = simple(&client, &format!("DELETE FROM {table} WHERE id = 7")).await;
        let sql = format!("INSERT INTO {table} (id, {column}) VALUES (7, $1)");
        let answer = text_bound(&mut conn, &sql, &[], &[Some(value)]).await;
        let read = format!("{column} FROM {table} WHERE id = 7");
        assert_eq!(
            bound_write_then_read(&client, answer, &read).await,
            stored(Some("0")),
            "{sql} untyped {value}"
        );
    }
    assert_eq!(
        insert_one_binary(
            &mut conn,
            &client,
            &table,
            "r",
            &Type::FLOAT8,
            &0.0f64.to_be_bytes()
        )
        .await,
        stored(Some("0"))
    );

    // float8in's own message, for the text a parameter or a literal carries.
    let unrepresentable = |value: &str| {
        refused(
            "22003",
            &format!("\"{value}\" is out of range for type double precision"),
        )
    };
    for (ty, value, expected) in [
        (&Type::NUMERIC, "1e-400", unrepresentable("1e-400")),
        (&Type::NUMERIC, "2.47e-324", unrepresentable("2.47e-324")),
        (&Type::FLOAT8, "1e-400", unrepresentable("1e-400")),
        (&Type::NUMERIC, "5e-324", stored(Some("5e-324"))),
        (&Type::NUMERIC, "1e-320", stored(Some("1e-320"))),
    ] {
        let got = insert_one_text(&mut conn, &client, &table, "d", ty, value).await;
        match (got, expected) {
            (Ok(Some(cell)), Ok(Some(want))) => {
                assert_eq!(
                    cell.parse::<f64>(),
                    want.parse::<f64>(),
                    "{ty:?} {value}: {cell}"
                )
            }
            (got, expected) => assert_eq!(got, expected, "{ty:?} {value}"),
        }
    }
    // The text form, as float8in reads it.
    let sql = format!("INSERT INTO {table} (id, d) VALUES (1, '1e-400')");
    assert_eq!(
        write_then_read(&client, &sql, &format!("d FROM {table} WHERE id = 1")).await,
        unrepresentable("1e-400"),
        "{sql}"
    );
}

/// `sql` with its `$1` bound to `params` over the extended protocol, as an
/// [`Answer`]; the statement carries no cast, exactly as a driver sends it.
async fn typed_query(
    conn: &mut RawConn,
    sql: &str,
    types: &[Type],
    params: &[Option<&str>],
) -> Answer {
    text_bound(conn, sql, types, params).await
}

/// An integer-typed parameter — or an integer cast — assigned to a TEXT or
/// VARCHAR column is rendered through the integer type's output function, as
/// PostgreSQL does: an int8 `007`, `+7`, `-0`, `-007` and an int2 `+0`, `000`
/// store `7`, `7`, `0`, `-7`, `0`, `0` (Bind writes the parameter as a typed
/// literal, which used to keep its text verbatim). An integer cast reads its
/// operand as the type's input function does and rounds as PostgreSQL's
/// casts do: `CAST(7.0 AS int)` is 7, `CAST(2.5 AS int)` 3,
/// `CAST(2.5::float8 AS int)` 2, `CAST('3000000000' AS int)` 22003,
/// `CAST('x' AS int)` 22P02, `CAST(40000 AS smallint)` 22003.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn integer_typed_parameters_and_casts_render_through_the_output_function() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let table = unique("it");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, txt TEXT, vc VARCHAR(20), b BIGINT, r REAL); \
             INSERT INTO {table} (id, txt) VALUES (1, 'x')"
        ))
        .await
        .expect("create");
    for (ty, column, value, expected) in [
        (&Type::INT8, "txt", "007", "7"),
        (&Type::INT8, "txt", "+7", "7"),
        (&Type::INT8, "txt", "-0", "0"),
        (&Type::INT8, "txt", "-007", "-7"),
        (&Type::INT2, "txt", "+0", "0"),
        (&Type::INT2, "txt", "000", "0"),
        (&Type::INT2, "vc", "007", "7"),
        (&Type::INT4, "txt", "007", "7"),
        (&Type::INT8, "b", "007", "7"),
    ] {
        assert_eq!(
            insert_one_text(&mut conn, &client, &table, column, ty, value).await,
            stored(Some(expected)),
            "{column} {ty:?} {value:?}"
        );
    }
    assert_eq!(
        insert_one_binary(
            &mut conn,
            &client,
            &table,
            "txt",
            &Type::INT8,
            &7i64.to_be_bytes()
        )
        .await,
        stored(Some("7"))
    );
    let sql = format!("UPDATE {table} SET txt = $1 WHERE id = 1");
    let answer = typed_query(&mut conn, &sql, &[Type::INT8], &[Some("007")]).await;
    assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
    assert_eq!(
        write_then_read(
            &client,
            "SELECT 1",
            &format!("txt FROM {table} WHERE id = 1")
        )
        .await,
        stored(Some("7"))
    );

    for (value, column, expected) in [
        ("CAST(7.0 AS int)", "txt", stored(Some("7"))),
        ("CAST(7.0 AS int)", "vc", stored(Some("7"))),
        ("CAST(7.0 AS int)", "r", stored(Some("7"))),
        ("CAST(7.0 AS bigint)", "txt", stored(Some("7"))),
        ("CAST(2.5 AS int)", "txt", stored(Some("3"))),
        ("CAST(2.5 AS bigint)", "txt", stored(Some("3"))),
        ("CAST(2.5::float8 AS int)", "txt", stored(Some("2"))),
        ("CAST(2.5::float8 AS int)", "b", stored(Some("2"))),
        ("CAST(' 7 ' AS int)", "txt", stored(Some("7"))),
        (
            "CAST('3000000000' AS bigint)",
            "txt",
            stored(Some("3000000000")),
        ),
        (
            "CAST('3000000000' AS int)",
            "txt",
            refused(
                "22003",
                "value \"3000000000\" is out of range for type integer",
            ),
        ),
        (
            "CAST('x' AS int)",
            "txt",
            refused("22P02", "invalid input syntax for type integer: \"x\""),
        ),
        (
            "CAST(40000 AS smallint)",
            "b",
            refused("22003", "smallint out of range"),
        ),
    ] {
        let _ = simple(&client, &format!("DELETE FROM {table} WHERE id = 7")).await;
        let sql = format!("INSERT INTO {table} (id, {column}) VALUES (7, {value})");
        let read = format!("{column} FROM {table} WHERE id = 7");
        assert_eq!(
            write_then_read(&client, &sql, &read).await,
            expected,
            "{sql}"
        );
    }
    let sql = format!("UPDATE {table} SET txt = CAST(7.0 AS int) WHERE id = 1");
    assert_eq!(
        write_then_read(&client, &sql, &format!("txt FROM {table} WHERE id = 1")).await,
        stored(Some("7")),
        "{sql}"
    );
}

/// A row-count parameter reaches the legacy reader as the bare integer it
/// accepts, whatever type the driver declared — int4, int8, int2, an untyped
/// parameter inferred int8, text or binary — and a float-typed one as the
/// count rounded half to even (2.5 → 2 rows): `LIMIT $1` was refused 0A000 for every
/// integer type but int4 once Bind wrote typed literals, and so was a
/// parameter used both as the count and in the WHERE. The same parameter in
/// every other clause answers what PostgreSQL 19 answers, or the reader's
/// standing refusal (unchanged from develop). PostgreSQL's rows.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn row_count_parameters_reach_the_reader_whatever_their_type() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let table = unique("rc");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, fl INT); {}",
            (1..=7)
                .map(|i| format!("INSERT INTO {table} (id, fl) VALUES ({i}, {i}); "))
                .collect::<String>()
        ))
        .await
        .expect("create and fill");
    let one_to = |n: i64| (1..=n).collect::<Vec<i64>>();

    // LIMIT: every integer type, inferred int8, and the rounded float count.
    for (types, bound, expected) in [
        (&[Type::INT8][..], Some("2"), one_to(2)),
        (&[Type::INT2][..], Some("2"), one_to(2)),
        (&[Type::INT4][..], Some("2"), one_to(2)),
        (&[][..], Some("2"), one_to(2)),
        (&[Type::INT8][..], Some(" 2 "), one_to(2)),
        (&[Type::INT8][..], Some("+2"), one_to(2)),
        (&[Type::INT8][..], Some("002"), one_to(2)),
        (&[Type::INT8][..], Some("0"), vec![]),
        (&[Type::INT8][..], Some("9223372036854775807"), one_to(7)),
        // A float count is rounded half to even, as PostgreSQL coerces it to
        // bigint (`rint`): 2.5 is 2, 0.5 is 0.
        (&[Type::FLOAT8][..], Some("2.5"), one_to(2)),
        (&[Type::FLOAT8][..], Some("0.5"), Vec::new()),
        (&[Type::FLOAT8][..], Some("1.5"), one_to(2)),
        (&[Type::FLOAT4][..], Some("3.5"), one_to(4)),
    ] {
        for sql in [
            format!("SELECT id FROM {table} ORDER BY id LIMIT $1"),
            format!("SELECT id FROM {table} ORDER BY id LIMIT $1;"),
        ] {
            let answer = typed_query(&mut conn, &sql, types, &[bound]).await;
            assert_eq!(
                answer.error,
                None,
                "{sql} {types:?} {bound:?}: {}",
                show(&answer)
            );
            assert_eq!(
                answered_ids(&sql, &answer.rows),
                expected,
                "{sql} {types:?} {bound:?}"
            );
        }
    }
    for (ty, bytes, expected) in [
        (&Type::INT8, 2i64.to_be_bytes().to_vec(), one_to(2)),
        (&Type::INT2, 2i16.to_be_bytes().to_vec(), one_to(2)),
        (&Type::FLOAT8, 2.5f64.to_be_bytes().to_vec(), one_to(2)),
    ] {
        let sql = format!("SELECT id FROM {table} ORDER BY id LIMIT $1");
        let answer = binary_bound(&mut conn, &sql, std::slice::from_ref(ty), &[&bytes]).await;
        assert_eq!(answer.error, None, "{sql} {ty:?} binary: {}", show(&answer));
        assert_eq!(
            answered_ids(&sql, &answer.rows),
            expected,
            "{sql} {ty:?} binary"
        );
    }
    let sql = format!("SELECT id FROM {table} ORDER BY id DESC LIMIT $1");
    let answer = typed_query(&mut conn, &sql, &[Type::INT8], &[Some("2")]).await;
    assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
    assert_eq!(answered_ids(&sql, &answer.rows), vec![7, 6], "{sql}");
    let sql = format!("SELECT count(*) FROM {table} LIMIT $1");
    let answer = typed_query(&mut conn, &sql, &[Type::INT8], &[Some("2")]).await;
    assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
    assert_eq!(answer.rows, vec![vec![Some("7".to_string())]], "{sql}");
    let sql = format!("SELECT * FROM {table} ORDER BY id LIMIT $1");
    let answer = typed_query(&mut conn, &sql, &[Type::INT8], &[Some("2")]).await;
    assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
    assert_eq!(answer.rows.len(), 2, "{sql}");
    // Only the count occurrence is bare. Arithmetic retains the declared width.
    let sql = format!("SELECT id FROM {table} WHERE id = $1 + 1 - $1 LIMIT $1");
    let answer = typed_query(&mut conn, &sql, &[Type::INT8], &[Some("2147483647")]).await;
    assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
    assert_eq!(answered_ids(&sql, &answer.rows), vec![1], "{sql}");
    // A parameter used both as the count and in the WHERE serves both.
    let sql = format!("SELECT id FROM {table} WHERE id < $1 ORDER BY id LIMIT $1");
    let answer = typed_query(&mut conn, &sql, &[Type::INT8], &[Some("2")]).await;
    assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
    assert_eq!(answered_ids(&sql, &answer.rows), vec![1], "{sql}");
    let sql = format!("SELECT id FROM (SELECT id FROM {table} ORDER BY id LIMIT $1) s ORDER BY id");
    let answer = typed_query(&mut conn, &sql, &[Type::INT8], &[Some("2")]).await;
    assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
    assert_eq!(answered_ids(&sql, &answer.rows), one_to(2), "{sql}");

    // Every other clause a typed number parameter may appear in: PostgreSQL's
    // answer where the reader has it (under an ORDER BY: row order without one
    // is not promised).
    for (types, params, sql, expected) in [
        (
            &[Type::INT8][..],
            &[Some("7")][..],
            "SELECT id FROM {t} WHERE id = $1",
            vec![7],
        ),
        (
            &[Type::INT8][..],
            &[Some("7")][..],
            "SELECT id FROM {t} WHERE id <> $1 ORDER BY id",
            vec![1, 2, 3, 4, 5, 6],
        ),
        (
            &[Type::INT2][..],
            &[Some("7")][..],
            "SELECT id FROM {t} WHERE id = $1",
            vec![7],
        ),
        (
            &[Type::INT8, Type::INT8][..],
            &[Some("1"), Some("6")][..],
            "SELECT id FROM {t} WHERE id IN ($1, $2) ORDER BY id",
            vec![1, 6],
        ),
        (
            &[Type::INT8, Type::INT8][..],
            &[Some("2"), Some("6")][..],
            "SELECT id FROM {t} WHERE id BETWEEN $1 AND $2 ORDER BY id",
            vec![2, 3, 4, 5, 6],
        ),
        (
            &[Type::FLOAT8][..],
            &[Some("2.5")][..],
            "SELECT id FROM {t} WHERE fl > $1 ORDER BY id",
            vec![3, 4, 5, 6, 7],
        ),
        (
            &[Type::FLOAT8][..],
            &[Some("-1")][..],
            "SELECT id FROM {t} WHERE fl > $1 ORDER BY id",
            vec![1, 2, 3, 4, 5, 6, 7],
        ),
        (
            &[Type::FLOAT8][..],
            &[Some("7")][..],
            "SELECT id FROM {t} WHERE id = $1",
            vec![7],
        ),
        (
            &[Type::INT8][..],
            &[Some("6")][..],
            "SELECT id FROM {t} WHERE id IN (SELECT id FROM {t} WHERE id < $1) ORDER BY id",
            vec![1, 2, 3, 4, 5],
        ),
        (
            &[Type::INT8, Type::INT8][..],
            &[Some("1"), Some("6")][..],
            "SELECT id FROM {t} WHERE id = $1 UNION ALL SELECT id FROM {t} WHERE id = $2 ORDER BY id",
            vec![1, 6],
        ),
        (
            &[Type::INT8][..],
            &[Some("5")][..],
            "SELECT fl, count(*) FROM {t} GROUP BY fl HAVING count(*) > $1",
            vec![],
        ),
    ] {
        let sql = sql.replace("{t}", &table);
        let answer = typed_query(&mut conn, &sql, types, params).await;
        assert_eq!(answer.error, None, "{sql} {params:?}: {}", show(&answer));
        assert_eq!(
            answered_ids(&sql, &answer.rows),
            expected,
            "{sql} {params:?}"
        );
    }
    for (types, params, sql, expected) in [
        (&[Type::INT8][..], &[Some("7")][..], "SELECT $1", "7"),
        (&[Type::INT2][..], &[Some("7")][..], "SELECT $1", "7"),
        (&[Type::FLOAT8][..], &[Some("2.50")][..], "SELECT $1", "2.5"),
        (
            &[Type::INT8][..],
            &[Some("007")][..],
            "SELECT $1::text",
            "7",
        ),
        (
            &[Type::FLOAT8][..],
            &[Some("2.50")][..],
            "SELECT $1::text",
            "2.5",
        ),
        (&[Type::INT8][..], &[Some("-7")][..], "SELECT abs($1)", "7"),
        (&[Type::INT8][..], &[Some("7")][..], "SELECT $1 + 1", "8"),
        (
            &[Type::INT8][..],
            &[Some("7")][..],
            "SELECT 'v' || $1::text",
            "v7",
        ),
        (
            &[Type::INT8][..],
            &[Some("7")][..],
            "SELECT CASE WHEN $1 > 5 THEN 'big' ELSE 'small' END",
            "big",
        ),
        (
            &[Type::INT8][..],
            &[Some("7")][..],
            "SELECT * FROM (VALUES ($1)) v(x)",
            "7",
        ),
    ] {
        let answer = typed_query(&mut conn, sql, types, params).await;
        assert_eq!(answer.error, None, "{sql} {params:?}: {}", show(&answer));
        assert_eq!(
            answer.rows,
            vec![vec![Some(expected.to_string())]],
            "{sql} {params:?}"
        );
    }
    // Writes: the value is the parameter's.
    for (types, params, sql, read, expected) in [
        (
            &[Type::INT4, Type::INT8][..],
            &[Some("101"), Some("7")][..],
            "INSERT INTO {t} (id, fl) VALUES ($1, $2)",
            "fl FROM {t} WHERE id = 101",
            "7",
        ),
        (
            &[Type::INT8][..],
            &[Some("42")][..],
            "UPDATE {t} SET fl = $1 WHERE id = 1",
            "fl FROM {t} WHERE id = 1",
            "42",
        ),
        (
            &[Type::INT8][..],
            &[Some("101")][..],
            "DELETE FROM {t} WHERE id = $1",
            "count(*) FROM {t} WHERE id = 101",
            "0",
        ),
    ] {
        let sql = sql.replace("{t}", &table);
        let answer = typed_query(&mut conn, &sql, types, params).await;
        assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
        let (_, rows) =
            simple_answer(&client, &format!("SELECT {}", read.replace("{t}", &table))).await;
        assert_eq!(rows, vec![vec![Some(expected.to_string())]], "{sql}");
    }
    // (`INSERT … RETURNING` returns no row on this server — PostgreSQL returns
    // the inserted row; pre-existing on develop, not this change's.)
    let sql = format!("EXPLAIN SELECT id FROM {table} WHERE id = $1");
    let answer = typed_query(&mut conn, &sql, &[Type::INT8], &[Some("7")]).await;
    assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
    assert!(!answer.rows.is_empty(), "{sql}");

    // The reader's standing refusals, unchanged from develop (PostgreSQL
    // answers these): ORDER BY a parameter, OFFSET, FETCH FIRST, a function
    // of a parameter in a projection, a CTE, `ANY (SELECT $1)`.
    for (types, params, sql) in [
        (
            &[Type::INT8][..],
            &[Some("1")][..],
            "SELECT id FROM {t} ORDER BY $1",
        ),
        (
            &[Type::INT8][..],
            &[Some("2")][..],
            "SELECT id FROM {t} ORDER BY id OFFSET $1",
        ),
        (
            &[Type::INT4][..],
            &[Some("2")][..],
            "SELECT id FROM {t} ORDER BY id OFFSET $1",
        ),
        (
            &[Type::INT8][..],
            &[Some("2")][..],
            "SELECT id FROM {t} ORDER BY id FETCH FIRST $1 ROWS ONLY",
        ),
        (
            &[Type::INT8][..],
            &[Some("-7")][..],
            "SELECT id, abs($1) FROM {t} WHERE id = 1",
        ),
        (
            &[Type::INT8][..],
            &[Some("6")][..],
            "WITH c AS (SELECT id FROM {t} WHERE id < $1) SELECT id FROM c",
        ),
        (
            &[Type::INT8][..],
            &[Some("6")][..],
            "SELECT id FROM {t} WHERE id = ANY(SELECT $1)",
        ),
    ] {
        let sql = sql.replace("{t}", &table);
        let answer = typed_query(&mut conn, &sql, types, params).await;
        assert_eq!(
            answer.error.as_ref().map(|(c, _)| c.as_str()),
            Some("0A000"),
            "{sql}: {}",
            show(&answer)
        );
    }

    // A negative row count is refused as PostgreSQL refuses it.
    let sql = format!("SELECT id FROM {table} ORDER BY id LIMIT $1");
    let answer = typed_query(&mut conn, &sql, &[Type::INT8], &[Some("-1")]).await;
    assert_eq!(
        answer.error,
        Some((
            "2201W".to_string(),
            "LIMIT must not be negative".to_string()
        )),
        "{sql}"
    );
}

/// A NUMERIC literal cast to an integer rounds half AWAY from zero on the
/// `ON CONFLICT … DO UPDATE SET` path, as PostgreSQL does — `2.5::int` is 3,
/// `-2.5::int` is -3, `2147483646.5::int` is 2147483647, and the arithmetic
/// shapes too (`5 / 2.0` is 3) — while a float4/float8 value still rounds half
/// to even (`2.5::float8` is 2). The frontend used to type every numeric
/// literal as a double and round half to even (2 where PostgreSQL stores 3).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn on_conflict_set_numeric_casts_and_arithmetic_round_half_away() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let table = unique("ocn");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, i INT, b BIGINT, s SMALLINT); \
             INSERT INTO {table} (id, i) VALUES (1, 5)"
        ))
        .await
        .expect("create");
    let read = format!("i FROM {table} WHERE id = 1");
    for (assignment, expected) in [
        ("excluded.i + 2.5::int", "10"),
        ("excluded.i + 2.5::float8::int", "9"),
        ("excluded.i + 1.5", "9"),
        ("(excluded.i + 1.5)::int", "9"),
        ("(excluded.i + 1.5) * 1", "9"),
        ("excluded.i + 1.5 + excluded.i", "16"),
        ("2.5 - excluded.i", "-5"),
        ("2.5::int", "3"),
        ("2.5::int4", "3"),
        ("2.5::integer", "3"),
        ("2.5::smallint", "3"),
        ("2.5::bigint", "3"),
        ("CAST(2.5 AS int)", "3"),
        ("(2.5)::int", "3"),
        ("+2.5::int", "3"),
        ("2.5::int * 1", "3"),
        ("2 + 0.5::int", "3"),
        ("5 / 2.0", "3"),
        ("5.0 / 2", "3"),
        ("5.0 / 2.0", "3"),
        ("-5.0 / 2", "-3"),
        ("0.5::int", "1"),
        ("-0.5::int", "-1"),
        ("-2.5::int", "-3"),
        ("2147483646.5::int", "2147483647"),
        ("2.5::float8", "2"),
    ] {
        let sql = format!(
            "INSERT INTO {table} (id, i) VALUES (1, 7) ON CONFLICT (id) DO UPDATE SET i = {assignment}"
        );
        assert_eq!(
            write_then_read(&client, &sql, &read).await,
            stored(Some(expected)),
            "{sql}"
        );
    }
}

/// The `ON CONFLICT … DO UPDATE SET` path applies the float input range check
/// as INSERT VALUES and UPDATE SET do: a float8 `1e-400` parameter is 22003
/// (not a stored 0), a float4 `1e50` into DOUBLE PRECISION is 22003 (not
/// Infinity), and the literal `1e-400::float8` / `1e400::float8` too.
/// PostgreSQL 19's answers.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn on_conflict_set_applies_the_float_range_check() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let table = unique("ocr");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, i INT, s SMALLINT, b BIGINT, r REAL, d DOUBLE PRECISION, t TEXT); \
             INSERT INTO {table} (id, i, s, b, r, d, t) VALUES (1, 5, 5, 5, 1.5, 1.5, 'x')"
        ))
        .await
        .expect("create");
    // A float8 parameter that underflows is 22003, not a stored 0.
    for (column, ty, value, message) in [
        (
            "i",
            &Type::FLOAT8,
            "1e-400",
            "\"1e-400\" is out of range for type double precision",
        ),
        (
            "s",
            &Type::FLOAT8,
            "1e-400",
            "\"1e-400\" is out of range for type double precision",
        ),
        (
            "b",
            &Type::FLOAT8,
            "1e-400",
            "\"1e-400\" is out of range for type double precision",
        ),
    ] {
        let sql = format!(
            "INSERT INTO {table} (id, {column}) VALUES (1, 7) ON CONFLICT (id) DO UPDATE SET {column} = $1"
        );
        let answer = text_bound(&mut conn, &sql, std::slice::from_ref(ty), &[Some(value)]).await;
        assert_eq!(
            bound_write_then_read(
                &client,
                answer,
                &format!("{column} FROM {table} WHERE id = 1")
            )
            .await,
            refused("22003", message),
            "{sql} {ty:?} {value}"
        );
    }
    // A float4 parameter that overflows, into DOUBLE PRECISION: 22003.
    let sql =
        format!("INSERT INTO {table} (id, d) VALUES (1, 7) ON CONFLICT (id) DO UPDATE SET d = $1");
    let answer = text_bound(
        &mut conn,
        &sql,
        std::slice::from_ref(&Type::FLOAT4),
        &[Some("1e50")],
    )
    .await;
    assert_eq!(
        bound_write_then_read(&client, answer, &format!("d FROM {table} WHERE id = 1")).await,
        refused("22003", "\"1e50\" is out of range for type real"),
        "{sql}"
    );
    // The literal underflow/overflow on the same path.
    for (assignment, column, message) in [
        (
            "1e-400::float8",
            "i",
            "\"1e-400\" is out of range for type double precision",
        ),
        (
            "1e400::float8",
            "r",
            "\"1e400\" is out of range for type double precision",
        ),
    ] {
        let sql = format!(
            "INSERT INTO {table} (id, {column}) VALUES (1, 7) ON CONFLICT (id) DO UPDATE SET {column} = {assignment}"
        );
        assert_eq!(
            write_then_read(
                &client,
                &sql,
                &format!("{column} FROM {table} WHERE id = 1")
            )
            .await,
            refused("22003", message),
            "{sql}"
        );
    }
}

/// A cast to text or boolean keeps that type — `CAST(7.0 AS text)` into TEXT
/// is `7.0` (it used to be the integer 7), `CAST(1e3 AS text)` is `1000`,
/// `CAST('1' AS boolean)` into TEXT is `true` (it used to be `1`) where
/// `CAST('2.5' AS boolean)` is 22P02 for a TEXT and an integer column alike —
/// and a negative float cast to an integer rounds half to even keeping its
/// sign (`-2.5` is -2, `-2147483648.5` is -2147483648; both used to come out
/// positive or out of range). PostgreSQL 19's answers.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn casts_to_text_and_boolean_keep_the_type_and_negative_float_casts_keep_their_sign() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let table = unique("cb");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, txt TEXT, b BIGINT)"
        ))
        .await
        .expect("create");
    for (expression, column, expected) in [
        (
            "CAST('-2.5' AS DOUBLE PRECISION)::int",
            "txt",
            stored(Some("-2")),
        ),
        (
            "CAST('-3.5' AS DOUBLE PRECISION)::int",
            "txt",
            stored(Some("-4")),
        ),
        (
            "CAST('-2147483648.5' AS DOUBLE PRECISION)::int",
            "txt",
            stored(Some("-2147483648")),
        ),
        ("CAST('-2.5' AS REAL)::int", "txt", stored(Some("-2"))),
        ("CAST('7.0' AS text)", "txt", stored(Some("7.0"))),
        ("CAST(7.0 AS text)", "txt", stored(Some("7.0"))),
        ("CAST(1e3 AS text)", "txt", stored(Some("1000"))),
        ("CAST('true' AS boolean)", "txt", stored(Some("true"))),
        ("CAST(1 AS boolean)", "txt", stored(Some("true"))),
        ("CAST(0 AS boolean)", "txt", stored(Some("false"))),
        (
            "CAST('2.5' AS boolean)",
            "txt",
            refused("22P02", "invalid input syntax for type boolean: \"2.5\""),
        ),
        (
            "CAST('2.5' AS boolean)",
            "b",
            refused("22P02", "invalid input syntax for type boolean: \"2.5\""),
        ),
    ] {
        let _ = simple(&client, &format!("DELETE FROM {table} WHERE id = 7")).await;
        let sql = format!("INSERT INTO {table} (id, {column}) VALUES (7, {expression})");
        let read = format!("{column} FROM {table} WHERE id = 7");
        assert_eq!(
            write_then_read(&client, &sql, &read).await,
            expected,
            "{sql}"
        );
    }
    // A boolean for an integer column is 42804 on every write path, as
    // PostgreSQL's is (it was XX000 `Expected integer literal`, and on the
    // ON CONFLICT path round 4 had made it 22P02); a number for a boolean
    // column is 42804 too; a quoted `'true'` for one is read by boolean's
    // input function, as an untyped literal (it was XX000 `expects boolean`).
    let flags = unique("cbf");
    client
        .batch_execute(&format!(
            "CREATE TABLE {flags} (id INT PRIMARY KEY, i INT, f BOOLEAN); \
             INSERT INTO {flags} (id, i) VALUES (1, 1)"
        ))
        .await
        .expect("create");
    for sql in [
        format!("INSERT INTO {flags} (id, i) VALUES (2, true)"),
        format!("INSERT INTO {flags} (id, i) VALUES (2, CAST('true' AS boolean))"),
        format!("UPDATE {flags} SET i = true WHERE id = 1"),
        format!("INSERT INTO {flags} (id) VALUES (1) ON CONFLICT (id) DO UPDATE SET i = true"),
        format!(
            "INSERT INTO {flags} (id) VALUES (1) ON CONFLICT (id) DO UPDATE SET i = CAST('true' AS boolean)"
        ),
    ] {
        let (code, text) = simple_error(&client, &sql).await;
        assert_eq!(code, "42804", "{sql}: {text}");
        assert!(
            text.ends_with("column \"i\" is of type integer but expression is of type boolean"),
            "{sql}: {text}"
        );
    }
    let sql = format!("INSERT INTO {flags} (id, f) VALUES (2, 1)");
    let (code, text) = simple_error(&client, &sql).await;
    assert_eq!(code, "42804", "{sql}: {text}");
    assert!(
        text.ends_with("column \"f\" is of type boolean but expression is of type integer"),
        "{sql}: {text}"
    );
    for (value, expected) in [
        ("'true'", "t"),
        ("' off '", "f"),
        ("'1'", "t"),
        ("true", "t"),
    ] {
        let _ = simple(&client, &format!("DELETE FROM {flags} WHERE id = 2")).await;
        let sql = format!("INSERT INTO {flags} (id, f) VALUES (2, {value})");
        assert_eq!(
            write_then_read(&client, &sql, &format!("f FROM {flags} WHERE id = 2")).await,
            stored(Some(expected)),
            "{sql}"
        );
    }
    let sql = format!("INSERT INTO {flags} (id, f) VALUES (2, 'x')");
    assert_eq!(
        write_then_read(&client, &sql, &format!("f FROM {flags} WHERE id = 2")).await,
        refused("22P02", "invalid input syntax for type boolean: \"x\""),
        "{sql}"
    );
}

/// A constant float cast inside `CASE` / `COALESCE` on the `ON CONFLICT … DO
/// UPDATE SET` path is still read by the float input function: `$1` bound to
/// `1e-400` is 22003, never a stored 0. The `inf` / `Infinity` / `NaN`
/// spellings are values in a float column (`'NaN'::float8` stores NaN, not
/// 22003), and text that overflows or underflows a float is 22003. PostgreSQL
/// 19's answers.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn non_finite_float_spellings_store_and_case_coalesce_float_casts_are_range_checked() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let table = unique("nf");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, i INT, r REAL, d DOUBLE PRECISION); \
             INSERT INTO {table} (id, i, r, d) VALUES (1, 5, 1.5, 1.5)"
        ))
        .await
        .expect("create");
    for (assignment, column) in [
        ("CASE WHEN true THEN $1 ELSE 0 END", "i"),
        ("COALESCE($1, 0)", "i"),
        ("CASE WHEN true THEN $1 ELSE 0 END", "d"),
        ("COALESCE($1, 0)", "d"),
    ] {
        let sql = format!(
            "INSERT INTO {table} (id) VALUES (1) ON CONFLICT (id) DO UPDATE SET {column} = {assignment}"
        );
        let answer = text_bound(
            &mut conn,
            &sql,
            std::slice::from_ref(&Type::FLOAT8),
            &[Some("1e-400")],
        )
        .await;
        assert_eq!(
            bound_write_then_read(
                &client,
                answer,
                &format!("{column} FROM {table} WHERE id = 1")
            )
            .await,
            refused(
                "22003",
                "\"1e-400\" is out of range for type double precision"
            ),
            "{sql}"
        );
    }
    for (assignment, expected) in [
        ("'NaN'::float8", "NaN"),
        ("'Infinity'::float8", "Infinity"),
        ("'-Infinity'::float8", "-Infinity"),
        ("'NaN'::float4", "NaN"),
        ("'Infinity'::float4", "Infinity"),
        ("CAST('NaN' AS DOUBLE PRECISION)", "NaN"),
    ] {
        let sql = format!(
            "INSERT INTO {table} (id) VALUES (1) ON CONFLICT (id) DO UPDATE SET d = {assignment}"
        );
        assert_eq!(
            write_then_read(&client, &sql, &format!("d FROM {table} WHERE id = 1")).await,
            stored(Some(expected)),
            "{sql}"
        );
    }
    let sql = format!("INSERT INTO {table} (id, d) VALUES (2, 'NaN'::float8)");
    assert_eq!(
        write_then_read(&client, &sql, &format!("d FROM {table} WHERE id = 2")).await,
        stored(Some("NaN")),
        "{sql}"
    );
    let sql = format!("UPDATE {table} SET d = '-Infinity'::float8 WHERE id = 1");
    assert_eq!(
        write_then_read(&client, &sql, &format!("d FROM {table} WHERE id = 1")).await,
        stored(Some("-Infinity")),
        "{sql}"
    );
    for (assignment, column, message) in [
        (
            "'1e400'",
            "d",
            "\"1e400\" is out of range for type double precision",
        ),
        ("'1e-400'", "r", "\"1e-400\" is out of range for type real"),
        ("'1e400'", "r", "\"1e400\" is out of range for type real"),
    ] {
        let sql = format!("INSERT INTO {table} (id, {column}) VALUES (3, {assignment})");
        assert_eq!(
            write_then_read(
                &client,
                &sql,
                &format!("{column} FROM {table} WHERE id = 3")
            )
            .await,
            refused("22003", message),
            "{sql}"
        );
    }
}

/// A negated quoted text inside constant arithmetic is `- unknown` (42725),
/// not an int4 -1 an integer fold could use: `- '1' + 0` and `0 - - '1'`
/// reach the fold, where `- '1'` alone is refused before it. PostgreSQL 19's
/// answers.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn negated_quoted_text_in_constant_arithmetic_is_42725() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let table = unique("nq");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY); INSERT INTO {table} (id) VALUES (1)"
        ))
        .await
        .expect("create");
    for predicate in ["id = - '1' + 0", "id = 0 - - '1'"] {
        for sql in [
            format!("SELECT id FROM {table} WHERE {predicate}"),
            format!("UPDATE {table} SET id = 1 WHERE {predicate}"),
            format!("DELETE FROM {table} WHERE {predicate}"),
        ] {
            let (got, text) = simple_error(&client, &sql).await;
            assert_eq!(got, "42725", "{sql}: {text}");
            assert!(
                text.ends_with("operator is not unique: - unknown"),
                "{sql}: {text}"
            );
        }
    }
}

/// An integer-typed parameter's text is read as PostgreSQL's integer input
/// functions read it and written as that integer: `1_000`, `0x1F`, `0b101`,
/// `0o17` and `1_0` are 1000, 31, 5, 15 and 10 into an integer column, into
/// TEXT, as a row count and in a FROM-less SELECT (they were 22P02, where
/// PostgreSQL stores the value); `1__000`, `_1`, `1_` and `0x` are 22P02 and
/// `0x80000000` for an int4 parameter 22003 with the text quoted, at Bind for
/// every statement shape; and a NUL byte in the text is 22021 before the input
/// function reads it, as PostgreSQL converts the parameter first. PostgreSQL
/// 19's answers.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn integer_parameter_text_is_read_as_postgresql_reads_it() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let table = unique("ig");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, i INT, s SMALLINT, b BIGINT, txt TEXT); \
             INSERT INTO {table} (id, i) VALUES (1, 1), (2, 2)"
        ))
        .await
        .expect("create");
    for (ty, column, value, expected) in [
        (&Type::INT2, "i", "1_000", "1000"),
        (&Type::INT4, "i", "0x1F", "31"),
        (&Type::INT8, "i", "0b101", "5"),
        (&Type::INT2, "s", "0o17", "15"),
        (&Type::INT8, "b", "0x1_0000_0000", "4294967296"),
        (
            &Type::INT8,
            "b",
            "-0x8000000000000000",
            "-9223372036854775808",
        ),
        (&Type::INT4, "txt", "1_000", "1000"),
        (&Type::INT4, "txt", "0x1F", "31"),
        (&Type::INT4, "txt", "1_0", "10"),
        (&Type::INT8, "txt", " 7 ", "7"),
    ] {
        assert_eq!(
            insert_one_text(&mut conn, &client, &table, column, ty, value).await,
            stored(Some(expected)),
            "{column} {ty:?} {value:?}"
        );
    }
    // A row count read the same: ten rows asked, the three the table has (7 is
    // the row the inserts above leave behind).
    let sql = format!("SELECT id FROM {table} ORDER BY id LIMIT $1");
    let answer = typed_query(&mut conn, &sql, &[Type::INT4], &[Some("1_0")]).await;
    assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
    assert_eq!(answered_ids(&sql, &answer.rows), [1, 2, 7], "{sql}");
    // An untyped parameter is inferred the column's type and read the same.
    let sql = format!("SELECT id FROM {table} WHERE i = $1");
    let answer = typed_query(&mut conn, &sql, &[], &[Some("0x1")]).await;
    assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
    assert_eq!(answer.rows, vec![vec![Some("1".to_string())]], "{sql}");
    let answer = typed_query(
        &mut conn,
        "SELECT $1::text",
        &[Type::INT8],
        &[Some("1_000")],
    )
    .await;
    assert_eq!(answer.error, None, "{}", show(&answer));
    assert_eq!(
        answer.rows,
        vec![vec![Some("1000".to_string())]],
        "SELECT $1::text"
    );
    // Refused at Bind, for every statement shape, with PostgreSQL's messages.
    for (ty, value, message) in [
        (
            &Type::INT2,
            "1__000",
            "invalid input syntax for type smallint: \"1__000\"",
        ),
        (
            &Type::INT4,
            "_1",
            "invalid input syntax for type integer: \"_1\"",
        ),
        (
            &Type::INT8,
            "1_",
            "invalid input syntax for type bigint: \"1_\"",
        ),
        (
            &Type::INT4,
            "0x",
            "invalid input syntax for type integer: \"0x\"",
        ),
        (
            &Type::INT4,
            "0x80000000",
            "value \"0x80000000\" is out of range for type integer",
        ),
        (
            &Type::INT2,
            "0x8000",
            "value \"0x8000\" is out of range for type smallint",
        ),
        (
            &Type::INT8,
            "0x1_0000_0000_0000_0000",
            "value \"0x1_0000_0000_0000_0000\" is out of range for type bigint",
        ),
        (
            &Type::INT4,
            "2147483648",
            "value \"2147483648\" is out of range for type integer",
        ),
    ] {
        for sql in [
            format!("INSERT INTO {table} (id, txt) VALUES (50, $1)"),
            format!("SELECT id FROM {table} WHERE i = $1"),
            "SELECT $1".to_string(),
        ] {
            let answer =
                text_bound(&mut conn, &sql, std::slice::from_ref(ty), &[Some(value)]).await;
            let code = if message.starts_with("value ") {
                "22003"
            } else {
                "22P02"
            };
            assert_eq!(
                answer.error,
                Some((code.to_string(), message.to_string())),
                "{sql} {ty:?} {value:?}: {}",
                show(&answer)
            );
        }
    }
    // A NUL byte is 22021 before the input function reads an integer.
    for (ty, value) in [
        (&Type::INT8, "2.5\0"),
        (&Type::INT4, "1\0"),
        (&Type::INT8, "\0"),
    ] {
        let sql = format!("INSERT INTO {table} (id, txt) VALUES (51, $1)");
        let answer = text_bound(&mut conn, &sql, std::slice::from_ref(ty), &[Some(value)]).await;
        assert_eq!(
            answer.error.as_ref().map(|(code, _)| code.as_str()),
            Some("22021"),
            "{sql} {ty:?} {value:?}: {}",
            show(&answer)
        );
    }
}

/// An int2 or int8 parameter used where its declared width decides the answer
/// — under an arithmetic operator, a unary minus or a cast — keeps that type,
/// as PostgreSQL's `$1` does: `$1 + 1` with $1 = 2147483647 bigint is
/// 2147483648 (no row, never an int4 overflow), `$1 + $1` with $1 = 32767
/// smallint is 22003 smallint out of range, `-$1` with $1 = the bigint minimum
/// is 22003 bigint out of range, `$1::bigint + 1` with that minimum is
/// -9223372036854775807 and `$1::int + 1` with it is 22003 integer out of
/// range; everywhere else the parameter stays the bare literal. Written as the
/// bare token, the int8 parameter above was 22003 integer out of range and the
/// smallint ones answered rows. PostgreSQL 19's answers.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_int2_or_int8_parameter_keeps_its_width_in_arithmetic() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let table = unique("iw");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, i INT, s SMALLINT, txt TEXT); \
             INSERT INTO {table} (id, i, s) VALUES (1, 1, 1), (2, 2147483647, 32767), (3, 0, 0)"
        ))
        .await
        .expect("create");
    type Expected = Result<Vec<i64>, (&'static str, &'static str)>;
    for (ty, value, predicate, expected) in [
        // An int8 parameter at the int4 maximum: bigint arithmetic.
        (&Type::INT8, "2147483647", "i = $1 + 1", Ok(vec![])),
        (&Type::INT8, "2147483647", "i = 1 + $1", Ok(vec![])),
        (&Type::INT8, "2147483647", "i = $1 - -1", Ok(vec![])),
        (&Type::INT8, "2147483647", "i = $1 * 2", Ok(vec![])),
        (&Type::INT8, "2147483647", "i = ($1 + 1) - 1", Ok(vec![2])),
        (&Type::INT8, "2147483647", "i = $1 + $1", Ok(vec![])),
        (&Type::INT8, "2147483647", "i = $1 * $1", Ok(vec![])),
        (
            &Type::INT8,
            "2147483647",
            "i = $1 + 1 AND id = 2",
            Ok(vec![]),
        ),
        (&Type::INT8, "2147483647", "i = 2147483647 + $1", Ok(vec![])),
        (&Type::INT8, "2147483647", "i = $1 + 2147483647", Ok(vec![])),
        (&Type::INT8, "2147483647", "i = $1 + 1::int", Ok(vec![])),
        (
            &Type::INT8,
            "2147483647",
            "i = $1 + 1::smallint",
            Ok(vec![]),
        ),
        (
            &Type::INT8,
            "2147483647",
            "i = 32767::smallint + $1",
            Ok(vec![]),
        ),
        (&Type::INT8, "2147483647", "i = $1::bigint + 1", Ok(vec![])),
        // The bare comparison is unchanged.
        (&Type::INT8, "2147483647", "i = $1", Ok(vec![2])),
        // A smallint parameter at its maximum: smallint arithmetic.
        (
            &Type::INT2,
            "32767",
            "s = $1 + $1",
            Err(("22003", "smallint out of range")),
        ),
        (
            &Type::INT2,
            "32767",
            "s = $1 * $1",
            Err(("22003", "smallint out of range")),
        ),
        (
            &Type::INT2,
            "32767",
            "s = $1 + 1::smallint",
            Err(("22003", "smallint out of range")),
        ),
        (
            &Type::INT2,
            "32767",
            "s = 32767::smallint + $1",
            Err(("22003", "smallint out of range")),
        ),
        (&Type::INT2, "32767", "s = $1", Ok(vec![2])),
        // The minimum: negating it overflows its own type.
        (
            &Type::INT8,
            "-9223372036854775808",
            "i = - $1",
            Err(("22003", "bigint out of range")),
        ),
        (
            &Type::INT8,
            "-9223372036854775808",
            "i = $1::bigint + 1",
            Ok(vec![]),
        ),
        (
            &Type::INT8,
            "-9223372036854775808",
            "i = $1::int + 1",
            Err(("22003", "integer out of range")),
        ),
        (
            &Type::INT2,
            "-32768",
            "s = - $1",
            Err(("22003", "smallint out of range")),
        ),
        (&Type::INT2, "-32768", "s = $1::smallint + 1", Ok(vec![])),
        // An int4 parameter is int4 either way.
        (
            &Type::INT4,
            "2147483647",
            "i = $1 + 1",
            Err(("22003", "integer out of range")),
        ),
    ] {
        let sql = format!("SELECT id FROM {table} WHERE {predicate}");
        let expected: Expected = expected;
        let answer = typed_query(&mut conn, &sql, std::slice::from_ref(ty), &[Some(value)]).await;
        match expected {
            Ok(expected) => {
                assert_eq!(answer.error, None, "{sql} {value:?}: {}", show(&answer));
                assert_eq!(
                    answered_ids(&sql, &answer.rows),
                    expected,
                    "{sql} {value:?}"
                );
            }
            Err((code, message)) => {
                // PostgreSQL's code and message; the wire adds its own
                // `execution failed: ` prefix to the message, as every
                // execution error here does.
                let (got_code, got_message) = answer.error.clone().unwrap_or_default();
                assert_eq!(got_code, code, "{sql} {value:?}: {}", show(&answer));
                assert!(
                    got_message.ends_with(message),
                    "{sql} {value:?}: {got_message}"
                );
            }
        }
    }
    // UPDATE reads the same WHERE; a count over it too.
    for (ty, value, sql, tag) in [
        (
            &Type::INT8,
            "2147483647",
            format!("UPDATE {table} SET txt = 'u' WHERE i = $1 + 1"),
            "UPDATE 0",
        ),
        (
            &Type::INT8,
            "-9223372036854775808",
            format!("UPDATE {table} SET txt = 'u' WHERE i = $1::bigint + 1"),
            "UPDATE 0",
        ),
        (
            &Type::INT2,
            "32767",
            format!("UPDATE {table} SET txt = 'u' WHERE s = $1 + $1"),
            "22003 smallint out of range",
        ),
    ] {
        let answer = text_bound(&mut conn, &sql, std::slice::from_ref(ty), &[Some(value)]).await;
        if let Some(code) = tag.strip_suffix(" smallint out of range") {
            let (got_code, got_message) = answer.error.clone().unwrap_or_default();
            assert_eq!(got_code, code, "{sql} {value:?}: {}", show(&answer));
            assert!(
                got_message.ends_with("smallint out of range"),
                "{sql} {value:?}: {got_message}"
            );
        } else {
            assert_eq!(answer.error, None, "{sql} {value:?}: {}", show(&answer));
            assert_eq!(answer.tags, [tag.to_string()], "{sql} {value:?}");
        }
    }
    for (ty, value, sql) in [
        (
            &Type::INT8,
            "-9223372036854775808",
            format!("SELECT count(*) FROM {table} WHERE id = $1::bigint + 1"),
        ),
        (
            &Type::INT2,
            "-32768",
            format!("SELECT count(*) FROM {table} WHERE id = $1::smallint + 1"),
        ),
    ] {
        let answer = text_bound(&mut conn, &sql, std::slice::from_ref(ty), &[Some(value)]).await;
        assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
        assert_eq!(answer.rows, vec![vec![Some("0".to_string())]], "{sql}");
    }
}

/// An exponent NUMERIC literal assigned to TEXT/VARCHAR is rendered through
/// the numeric output function — `1e3` stores `1000`, `5e-1` stores `0.5`,
/// `0e1` stores `0` — never the verbatim token, through INSERT VALUES, a
/// numeric-typed parameter, UPDATE SET and ON CONFLICT SET. PostgreSQL 19's
/// answers.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn exponent_literals_into_text_render_through_the_numeric_output_function() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let table = unique("ex");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, txt TEXT, vc VARCHAR(20)); \
             INSERT INTO {table} (id, txt) VALUES (1, 'x')"
        ))
        .await
        .expect("create");
    for (value, expected) in [
        ("1e3", "1000"),
        ("5e-1", "0.5"),
        ("0e1", "0"),
        ("2.5e2", "250"),
        ("1E2", "100"),
        ("0.5e1", "5"),
        (".0e5", "0"),
    ] {
        for (write, read) in [
            (
                format!("INSERT INTO {table} (id, txt) VALUES (2, {value})"),
                format!("txt FROM {table} WHERE id = 2"),
            ),
            (
                format!("UPDATE {table} SET txt = {value} WHERE id = 1"),
                format!("txt FROM {table} WHERE id = 1"),
            ),
            (
                format!(
                    "INSERT INTO {table} (id, txt) VALUES (1, 'y') ON CONFLICT (id) DO UPDATE SET txt = {value}"
                ),
                format!("txt FROM {table} WHERE id = 1"),
            ),
        ] {
            let _ = simple(&client, &format!("DELETE FROM {table} WHERE id = 2")).await;
            let _ = simple(
                &client,
                &format!("UPDATE {table} SET txt = 'x' WHERE id = 1"),
            )
            .await;
            assert_eq!(
                write_then_read(&client, &write, &read).await,
                stored(Some(expected)),
                "{write} ({value})"
            );
        }
    }
    // A numeric-typed parameter keeps the numeric output's text.
    let sql = format!("INSERT INTO {table} (id, txt) VALUES (2, $1)");
    let answer = text_bound(
        &mut conn,
        &sql,
        std::slice::from_ref(&Type::NUMERIC),
        &[Some("1e3")],
    )
    .await;
    assert_eq!(
        bound_write_then_read(&client, answer, &format!("txt FROM {table} WHERE id = 2")).await,
        stored(Some("1000")),
        "{sql}"
    );
}

/// `NUMERIC ' 5 '` is the number 5 in a predicate and in an assignment, cast to
/// text or not. The expected answers are PostgreSQL 19's.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_typed_numeric_literal_is_its_number_and_not_its_text() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    client
        .batch_execute(
            "CREATE TABLE numlit (id INT PRIMARY KEY, n NUMERIC(10,2), s TEXT); \
             INSERT INTO numlit VALUES (1, 5, '5'), (2, 7, '7'), (3, NULL, 'Infinity'), \
             (4, 1.5, '1.50')",
        )
        .await
        .expect("seed");
    for (predicate, expected) in [
        ("s = (NUMERIC ' 5 ')::text", &[1][..]),
        ("s <> (NUMERIC ' 5 ')::text", &[2, 3, 4]),
        ("s IN ((NUMERIC ' 5 ')::text, 'x')", &[1]),
        ("s = CAST(NUMERIC 'inf' AS text)", &[3]),
        ("s = (NUMERIC ' 1.50 ')::text", &[4]),
        ("s <> (-(NUMERIC ' -5 '))::text", &[2, 3, 4]),
        ("id = NUMERIC ' 1 '", &[1]),
        ("n = NUMERIC ' 5 '", &[1]),
        ("n < NUMERIC ' inf '", &[1, 2, 4]),
    ] {
        assert_matching_ids(&client, "numlit", predicate, expected).await;
    }
    for (value, expected) in [
        ("(NUMERIC ' 5 ')::text", "5"),
        ("NUMERIC ' 5 '", "5"),
        ("CAST(NUMERIC 'inf' AS text)", "Infinity"),
        ("(NUMERIC '1e1')::text", "10"),
        ("(-(NUMERIC ' 5 '))::text", "-5"),
        ("(NUMERIC '1_000')::text", "1000"),
        ("((NUMERIC '1_000')::int)::text", "1000"),
        ("NUMERIC '1_0.5_5e1_0'", "105500000000"),
        ("NUMERIC ' -0x_1F '", "-31"),
    ] {
        let write = format!("UPDATE numlit SET s = {value} WHERE id = 2");
        let written = write_then_read(&client, &write, "s FROM numlit WHERE id = 2").await;
        assert_eq!(written, stored(Some(expected)), "{write}");
    }
    let write = "INSERT INTO numlit (id, s) VALUES (9, (NUMERIC ' x ')::text)";
    assert_eq!(
        write_then_read(&client, write, "s FROM numlit WHERE id = 9").await,
        refused("22P02", "invalid input syntax for type numeric: \" x \""),
    );
    let delete = simple(
        &client,
        "DELETE FROM numlit WHERE s <> (NUMERIC ' 5 ')::text",
    )
    .await;
    assert_eq!(delete.error, None);
    assert_matching_ids(&client, "numlit", "id > 0", &[1]).await;
}

/// `CHAR 'abc'` has no length and is `abc`, where `CAST('abc' AS CHAR)` is a
/// CHAR(1) and is `a`; and a type's name is followed by a text or nothing:
/// `INT 5` is a syntax error that writes and deletes nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_char_literal_keeps_its_text_and_a_type_names_only_a_text() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    client
        .batch_execute(
            "CREATE TABLE charlit (id INT PRIMARY KEY, s TEXT, i INT); \
             INSERT INTO charlit VALUES (1, 'abc', 5), (2, 'a', 6), (3, '5', 7)",
        )
        .await
        .expect("seed");
    for (value, expected) in [
        ("CHAR 'xyz'", "xyz"),
        ("CHARACTER 'xyz '", "xyz"),
        ("'xyz '::bpchar", "xyz"),
        ("CHAR(2) 'xyz'", "xy"),
        ("CAST('xyz' AS CHAR)", "x"),
        ("CHARACTER VARYING 'xyz '", "xyz "),
        ("TEXT E'x\\tz'", "x\tz"),
        ("TEXT $$xyz$$", "xyz"),
    ] {
        for write in [
            format!("UPDATE charlit SET s = {value} WHERE id = 3"),
            format!("INSERT INTO charlit (id, s) VALUES (9, {value})"),
            format!(
                "INSERT INTO charlit (id, s) VALUES (3, 'q') \
                 ON CONFLICT (id) DO UPDATE SET s = {value}"
            ),
            format!(
                "INSERT INTO charlit (id, s) VALUES (3, {value}) \
                 ON CONFLICT (id) DO UPDATE SET s = EXCLUDED.s"
            ),
        ] {
            let id = if write.contains("(9, ") { 9 } else { 3 };
            let read = format!("s FROM charlit WHERE id = {id}");
            let written = write_then_read(&client, &write, &read).await;
            assert_eq!(written, stored(Some(expected)), "{write}");
            client
                .batch_execute(
                    "DELETE FROM charlit WHERE id = 9; \
                     UPDATE charlit SET s = '5' WHERE id = 3",
                )
                .await
                .expect("reset");
        }
    }
    // A text its length cuts is no number: 20 was never written.
    for value in [
        "CHAR(2) '2026-01-15'",
        "'2026-01-15'::char(2)",
        "VARCHAR(2) '31x'",
        "'31x'::varchar(2)::text",
        "(CHAR(2) '31x')::varchar(20)",
        "12345::varchar(2)::text",
    ] {
        for sql in [
            format!("INSERT INTO charlit (id, i) VALUES (9, {value})"),
            format!("UPDATE charlit SET i = {value} WHERE id = 3"),
            format!(
                "INSERT INTO charlit (id, i) VALUES (3, 1) \
                 ON CONFLICT (id) DO UPDATE SET i = {value}"
            ),
        ] {
            let refused = simple(&client, &sql).await;
            assert_eq!(
                refused.error.map(|(code, _)| code).as_deref(),
                Some("42804"),
                "{sql}"
            );
        }
    }
    for value in [
        "CHAR '5'",
        "'5'::char(2)",
        "COALESCE('31x'::varchar(2), '7')",
        "CASE WHEN charlit.id = 3 THEN VARCHAR(2) '31x' ELSE '7' END",
    ] {
        let sql = format!(
            "INSERT INTO charlit (id, i) VALUES (3, 1) ON CONFLICT (id) DO UPDATE SET i = {value}"
        );
        let refused = simple(&client, &sql).await;
        assert_eq!(
            refused.error.map(|(code, _)| code).as_deref(),
            Some("42804"),
            "{sql}"
        );
    }
    let read = "i FROM charlit WHERE id = 3";
    let write = "UPDATE charlit SET i = (CHAR(2) '31x')::int WHERE id = 3";
    let written = write_then_read(&client, write, read).await;
    assert_eq!(written, stored(Some("31")), "{write}");
    for (predicate, expected) in [
        ("s LIKE CHAR 'ab%'", &[1][..]),
        ("s NOT LIKE CHAR 'ab%'", &[2, 3]),
        ("s = (CHAR 'abc')::text", &[1]),
        ("s = ('abc'::char)::text", &[2]),
    ] {
        assert_matching_ids(&client, "charlit", predicate, expected).await;
    }
    for value in [
        "INT 5",
        "SMALLINT 5.4",
        "TEXT 5",
        "INT \"5\"",
        "INT X'5'",
        "INT NULL",
    ] {
        for sql in [
            format!("DELETE FROM charlit WHERE i = {value}"),
            format!("DELETE FROM charlit WHERE i <> {value}"),
            format!("UPDATE charlit SET s = 'q' WHERE i = {value}"),
            format!("INSERT INTO charlit (id, i) VALUES (9, {value})"),
        ] {
            let refused = simple(&client, &sql).await;
            assert_eq!(
                refused.error.map(|(code, _)| code).as_deref(),
                Some("42601"),
                "{sql}"
            );
        }
    }
    assert_matching_ids(&client, "charlit", "id > 0", &[1, 2, 3]).await;
    assert_matching_ids(&client, "charlit", "s = 'q'", &[]).await;
    let delete = simple(&client, "DELETE FROM charlit WHERE s NOT LIKE CHAR 'ab%'").await;
    assert_eq!(delete.error, None);
    assert_matching_ids(&client, "charlit", "id > 0", &[1]).await;
}

/// Constant arithmetic in a VALUES list is folded: `1 / 0` is PostgreSQL's
/// 22012 `division by zero`, not 42601 `Unsupported expression in VALUES`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn values_constant_division_by_zero_is_22012() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let table = unique("vd");
    client
        .batch_execute(&format!("CREATE TABLE {table} (id INT PRIMARY KEY, i INT)"))
        .await
        .expect("create");
    let sql = format!("INSERT INTO {table} (id, i) VALUES (50, 1 / 0)");
    let (code, text) = simple_error(&client, &sql).await;
    assert_eq!(code, "22012", "{sql}: {text}");
    assert!(text.ends_with("division by zero"), "{sql}: {text}");
}

/// Negating the minimum of an integer width never kills the connection: `- $1`
/// bound to the int8 minimum panicked the pgwire task (`attempt to negate with
/// overflow`; the client saw a reset). An int8-typed parameter under a negation
/// keeps its declared width (Bind writes it as the `CAST` of its type there), so
/// every `- $1` form is 22003 as PostgreSQL's typed parameter is — the literal
/// text `- -9223372036854775808` it would become as a bare token is a numeric
/// constant instead — and the explicit cast is 22003 too:
/// `-CAST('-9223372036854775808' AS BIGINT)` was XX000 `internal pgwire error:
/// attempt to negate with overflow`. Two integers of different widths divide as
/// integers, as every SQL integer division does: `count(*) … WHERE id = 4 / $1
/// + 1` with an int2-typed `32767` is 1 (PostgreSQL 1; it was 0 through the
/// pipeline, as the literal casts `4 / 100::smallint + 1` were on develop too).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn negating_the_minimum_is_22003_and_mixed_widths_divide_as_integers() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let table = unique("ng");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, i INT, s SMALLINT); {}",
            (1..=4)
                .map(|k| format!("INSERT INTO {table} (id, i, s) VALUES ({k}, {k}, {k}); "))
                .collect::<String>()
        ))
        .await
        .expect("create and fill");

    // The explicit cast: 22003 in PostgreSQL's words, and the connection
    // survives it. (The relational executor used to report the overflow in
    // its own words, `arithmetic overflow`.)
    let out_of_range = |answer: &Answer, what: &str| {
        let (code, message) = answer.error.clone().unwrap_or_default();
        assert_eq!(code, "22003", "{what}: {}", show(answer));
        assert_eq!(message, "bigint out of range", "{what}");
    };
    for predicate in [
        "id = -CAST('-9223372036854775808' AS BIGINT)",
        "-CAST('-9223372036854775808' AS BIGINT) = id",
        "id = - -CAST('-9223372036854775808' AS BIGINT)",
    ] {
        for sql in [
            format!("SELECT count(*) FROM {table} WHERE {predicate}"),
            format!("SELECT sum(id) FROM {table} WHERE {predicate}"),
            format!("SELECT i, count(*) FROM {table} WHERE {predicate} GROUP BY i"),
        ] {
            let answer = simple(&client, &sql).await;
            out_of_range(&answer, &sql);
            let answer = text_bound(&mut conn, &sql, &[], &[]).await;
            out_of_range(&answer, &format!("{sql} extended"));
            // The connection is still there: a panic killed it before.
            assert_connection_alive(&mut conn, &sql).await;
        }
    }
    // An int8-typed parameter under a negation keeps its width: 22003 on every
    // path, text and binary alike, as the explicit cast is — PostgreSQL's own
    // answer for the typed parameter (the bare text `- -9223372036854775808`
    // it used to become is a numeric constant there, 0 rows).
    for predicate in ["- $1 = id", "id = - $1", "id = - -$1", "id = - $1 + 1"] {
        for sql in [
            format!("SELECT count(*) FROM {table} WHERE {predicate}"),
            format!("SELECT sum(id) FROM {table} WHERE {predicate}"),
            format!("SELECT i, count(*) FROM {table} WHERE {predicate} GROUP BY i"),
        ] {
            let answer = typed_query(
                &mut conn,
                &sql,
                &[Type::INT8],
                &[Some("-9223372036854775808")],
            )
            .await;
            out_of_range(&answer, &sql);
            let answer = binary_bound(
                &mut conn,
                &sql,
                &[Type::INT8],
                &[&(-9223372036854775808i64).to_be_bytes()],
            )
            .await;
            out_of_range(&answer, &format!("{sql} binary"));
            assert_connection_alive(&mut conn, &sql).await;
        }
    }
    for sql in [
        format!("SELECT count(*) FROM {table} WHERE - -9223372036854775808 = id"),
        format!(
            "SELECT count(*) FROM {table} WHERE - -CAST('-9223372036854775808' AS BIGINT) % -1 = id"
        ),
    ] {
        let answer = simple(&client, &sql).await;
        if sql.contains("% -1") {
            out_of_range(&answer, &sql);
        } else {
            assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
            assert_eq!(answer.rows, vec![vec![Some("0".to_string())]], "{sql}");
        }
    }
    // Within width the negation answers: -(-2) is 2, -(-32767) matches no id.
    for (types, value, count) in [
        (&[Type::INT8][..], "-2", "1"),
        (&[Type::INT2][..], "-32767", "0"),
    ] {
        let sql = format!("SELECT count(*) FROM {table} WHERE id = - $1");
        let answer = typed_query(&mut conn, &sql, types, &[Some(value)]).await;
        assert_eq!(answer.error, None, "{sql} {value}: {}", show(&answer));
        assert_eq!(
            answer.rows,
            vec![vec![Some(count.to_string())]],
            "{sql} {value}"
        );
    }
    // The smallint minimum under a negation is smallint out of range, as
    // PostgreSQL's typed parameter is (the bare int4 literal it once became
    // negated to 32768 and matched nothing).
    let sql = format!("SELECT count(*) FROM {table} WHERE id = - $1");
    let answer = typed_query(&mut conn, &sql, &[Type::INT2], &[Some("-32768")]).await;
    assert_eq!(
        answer.error,
        Some(("22003".to_string(), "smallint out of range".to_string())),
        "{sql}"
    );

    // R8: a mixed-width division is an integer division through the pipeline.
    for (types, bound, sql, expected) in [
        (
            &[Type::INT2][..],
            "32767",
            "SELECT count(*) FROM {t} WHERE id = 4 / $1 + 1",
            vec![vec!["1"]],
        ),
        (
            &[Type::INT2][..],
            "32767",
            "SELECT sum(id) FROM {t} WHERE id = 4 / $1 + 1",
            vec![vec!["1"]],
        ),
        (
            &[Type::INT2][..],
            "32767",
            "SELECT i, count(*) FROM {t} WHERE id = 4 / $1 + 1 GROUP BY i",
            vec![vec!["1", "1"]],
        ),
        (
            &[Type::INT2][..],
            "3",
            "SELECT count(*) FROM {t} WHERE id = 4 / $1 + 1",
            vec![vec!["1"]],
        ),
        (
            &[Type::INT2][..],
            "32767",
            "SELECT id FROM {t} WHERE id = 4 / $1 + 1",
            vec![vec!["1"]],
        ),
        (
            &[Type::INT8][..],
            "32767",
            "SELECT count(*) FROM {t} WHERE id = 4 / $1 + 1",
            vec![vec!["1"]],
        ),
    ] {
        let sql = sql.replace("{t}", &table);
        let answer = typed_query(&mut conn, &sql, types, &[Some(bound)]).await;
        assert_eq!(answer.error, None, "{sql} {bound:?}: {}", show(&answer));
        let expected: Vec<Vec<Option<String>>> = expected
            .iter()
            .map(|row| {
                row.iter()
                    .map(|c| Some((*c).to_string()))
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(answer.rows, expected, "{sql} {bound:?}");
    }
    // The literal casts, on both readers.
    for (predicate, ids) in [
        ("id = 4 / 100::smallint + 1", vec![1]),
        ("id = 4 / 32767::int + 1", vec![1]),
        ("id = 2 * 3::smallint - 5", vec![1]),
        ("id = 2::smallint * 3::smallint - 4", vec![2]),
        ("id = -7::smallint % 4 + 4", vec![1]),
        ("id = 7 % 4::smallint", vec![3]),
        // Two disjuncts naming one key: the PK lookup batch probes the key
        // once (count(*) answered 2 where PostgreSQL answers 1).
        ("id = 1 OR id = 4 / 100::smallint + 1", vec![1]),
        ("id = 1 OR id = 1", vec![1]),
        ("id IN (1, 1)", vec![1]),
    ] {
        assert_matching_ids(&client, &table, predicate, &ids).await;
        let sql = format!("SELECT count(*) FROM {table} WHERE {predicate}");
        let answer = simple(&client, &sql).await;
        assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
        assert_eq!(
            answer.rows,
            vec![vec![Some(ids.len().to_string())]],
            "{sql}"
        );
    }
}

// ─── Post-merge review of #2738: the defects it introduced or widened ──────
// PostgreSQL 19.0's answer to each statement is the expectation.

/// N1: LIKE has no operator for a column that is not text — 42883, naming
/// the column's type and the pattern's, on a SELECT, an UPDATE and a DELETE.
/// The legacy reader evaluated it instead (`i LIKE '1'` matched, `NOT LIKE
/// NULL OR …` deleted every row) once `LIKE NULL` stopped being a parse
/// error. A TEXT column still matches, including with a bound pattern.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn like_on_a_non_text_column_is_42883_and_touches_no_row() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let t = unique("l1");
    let seed = format!(
        "INSERT INTO {t} (id, i, r, d, t, dt, b) VALUES \
         (1,1,1.5,1.5,'a','2026-01-01',1),(2,2,2.5,2.5,'b','2026-02-02',2),\
         (3,3,3.5,3.5,'c','2026-03-03',3)"
    );
    client
        .batch_execute(&format!(
            "CREATE TABLE {t} (id INT PRIMARY KEY, i INT, r REAL, d DOUBLE PRECISION, t TEXT, \
             dt DATE, b BIGINT); {seed}"
        ))
        .await
        .expect("table");

    for (sql, message) in [
        (
            format!("DELETE FROM {t} WHERE i NOT LIKE NULL OR i LIKE '%'"),
            "operator does not exist: integer !~~ unknown",
        ),
        (
            format!("UPDATE {t} SET t = 'z' WHERE i NOT LIKE NULL OR i = 1"),
            "operator does not exist: integer !~~ unknown",
        ),
        (
            format!("UPDATE {t} SET t = 'z' WHERE r NOT LIKE NULL"),
            "operator does not exist: real !~~ unknown",
        ),
        (
            format!("SELECT id FROM {t} WHERE i LIKE '1'"),
            "operator does not exist: integer ~~ unknown",
        ),
        (
            format!("SELECT id FROM {t} WHERE i NOT LIKE '1'"),
            "operator does not exist: integer !~~ unknown",
        ),
        (
            format!("SELECT id FROM {t} WHERE d LIKE 'x'"),
            "operator does not exist: double precision ~~ unknown",
        ),
        (
            format!("SELECT id FROM {t} WHERE dt LIKE '2026%'"),
            "operator does not exist: date ~~ unknown",
        ),
        (
            format!("SELECT id FROM {t} WHERE b NOT LIKE '1'"),
            "operator does not exist: bigint !~~ unknown",
        ),
        (
            format!("DELETE FROM {t} WHERE dt LIKE '2026%'"),
            "operator does not exist: date ~~ unknown",
        ),
        (
            format!("UPDATE {t} SET t = 'z' WHERE d LIKE 'x'"),
            "operator does not exist: double precision ~~ unknown",
        ),
        // A number as the pattern of a TEXT column: `text ~~ integer`.
        (
            format!("SELECT id FROM {t} WHERE t LIKE 5"),
            "operator does not exist: text ~~ integer",
        ),
        (
            format!("SELECT id FROM {t} WHERE t NOT LIKE 1.5"),
            "operator does not exist: text !~~ numeric",
        ),
    ] {
        let (code, got) = simple_error(&client, &sql).await;
        assert_eq!(code, "42883", "{sql}: {got}");
        assert_eq!(pg_message(&got), message, "{sql}");
    }
    // Every row is as it was seeded.
    let (_, rows) = simple_answer(&client, &format!("SELECT count(*) FROM {t}")).await;
    assert_eq!(rows, vec![vec![Some("3".to_string())]]);

    // The same refusals over the extended protocol, with the pattern bound
    // as an untyped parameter (unknown) and as a TEXT parameter (text).
    let mut conn = RawConn::connect(&server).await;
    for (types, bound, sql, message) in [
        (
            &[][..],
            Some("%"),
            format!("SELECT id FROM {t} WHERE i LIKE $1"),
            "operator does not exist: integer ~~ unknown",
        ),
        (
            &[Type::TEXT][..],
            Some("1%"),
            format!("SELECT id FROM {t} WHERE i LIKE $1"),
            "operator does not exist: integer ~~ text",
        ),
        (
            &[Type::TEXT][..],
            Some("1%"),
            format!("UPDATE {t} SET t = 'z' WHERE d LIKE $1"),
            "operator does not exist: double precision ~~ text",
        ),
        (
            &[Type::INT4][..],
            Some("5"),
            format!("SELECT id FROM {t} WHERE t LIKE $1"),
            "operator does not exist: text ~~ integer",
        ),
        (
            &[Type::TEXT][..],
            Some("%"),
            format!("DELETE FROM {t} WHERE i NOT LIKE $1"),
            "operator does not exist: integer !~~ text",
        ),
    ] {
        assert_bound_refused(&mut conn, &sql, types, &[bound], "42883", message).await;
    }
    let (_, rows) = simple_answer(&client, &format!("SELECT count(*) FROM {t}")).await;
    assert_eq!(rows, vec![vec![Some("3".to_string())]]);

    // A TEXT column keeps its operator: a literal pattern and a bound one,
    // untyped or TEXT-typed, match the same rows.
    for (types, bound, expected) in [
        (&[][..], None, vec![]),
        (&[][..], Some("a"), vec![1]),
        (&[][..], Some("%"), vec![1, 2, 3]),
        (&[Type::TEXT][..], Some("a"), vec![1]),
        (&[Type::TEXT][..], Some("%"), vec![1, 2, 3]),
    ] {
        let sql = format!("SELECT id FROM {t} WHERE t LIKE $1 ORDER BY id");
        assert_bound_ids(&mut conn, &sql, types, &[bound], &expected).await;
    }
    let (_, rows) = simple_answer(
        &client,
        &format!("SELECT id FROM {t} WHERE t LIKE '_' ORDER BY id"),
    )
    .await;
    assert_eq!(
        rows,
        vec![
            vec![Some("1".to_string())],
            vec![Some("2".to_string())],
            vec![Some("3".to_string())]
        ]
    );
}

/// The census around N1 — every predicate arm on a column of the wrong type
/// refuses as PostgreSQL does, with its code and its operator: a TEXT column
/// against a number (`text < integer`), a DATE against a number, an integer
/// column against text that is not an integer (22P02), and a text-typed
/// parameter against an integer column (`integer = text`, 42883) — where the
/// legacy reader deleted the row for `'5.'` and `'5e0'`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn wrong_typed_predicate_operands_refuse_as_postgresql_does() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let t = unique("w1");
    let seed = format!(
        "INSERT INTO {t} VALUES (1,1,'a','2026-01-01'),(2,2,'b','2026-02-02'),(3,3,'c','2026-03-03'),\
         (4,4,'d','2026-04-04'),(5,5,'e','2026-05-05')"
    );
    client
        .batch_execute(&format!(
            "CREATE TABLE {t} (id INT PRIMARY KEY, i INT, t TEXT, dt DATE); {seed}"
        ))
        .await
        .expect("table");
    let seed = format!("DELETE FROM {t} WHERE id <= 5; {seed}");

    // A SELECT's WHERE: PostgreSQL 19's code and message, over the simple
    // protocol and bound as parameters of the written type.
    for (types, params, predicate, code, message) in [
        (
            &[][..],
            vec![],
            "t < 5",
            "42883",
            "operator does not exist: text < integer",
        ),
        (
            &[][..],
            vec![],
            "t = 5",
            "42883",
            "operator does not exist: text = integer",
        ),
        (
            &[][..],
            vec![],
            "t IN (1, 2)",
            "42883",
            "operator does not exist: text = integer",
        ),
        (
            &[][..],
            vec![],
            "t BETWEEN 1 AND 2",
            "42883",
            "operator does not exist: text >= integer",
        ),
        (
            &[][..],
            vec![],
            "t BETWEEN 'a' AND 1",
            "42883",
            "operator does not exist: text <= integer",
        ),
        (
            &[][..],
            vec![],
            "t = 1.5",
            "42883",
            "operator does not exist: text = numeric",
        ),
        (
            &[][..],
            vec![],
            "dt = 5",
            "42883",
            "operator does not exist: date = integer",
        ),
        (
            &[][..],
            vec![],
            "dt < 5",
            "42883",
            "operator does not exist: date < integer",
        ),
        (
            &[][..],
            vec![],
            "i = 'x'",
            "22P02",
            "invalid input syntax for type integer: \"x\"",
        ),
        (
            &[][..],
            vec![],
            "i < 'x'",
            "22P02",
            "invalid input syntax for type integer: \"x\"",
        ),
        (
            &[][..],
            vec![],
            "i IN ('a')",
            "22P02",
            "invalid input syntax for type integer: \"a\"",
        ),
        (
            &[][..],
            vec![],
            "i BETWEEN 'a' AND 'b'",
            "22P02",
            "invalid input syntax for type integer: \"a\"",
        ),
        (
            &[][..],
            vec![],
            "i = '5.'",
            "22P02",
            "invalid input syntax for type integer: \"5.\"",
        ),
        (
            &[][..],
            vec![],
            "i = '5e0'",
            "22P02",
            "invalid input syntax for type integer: \"5e0\"",
        ),
        (
            &[][..],
            vec![],
            "i = '2147483648'",
            "22003",
            "value \"2147483648\" is out of range for type integer",
        ),
        (
            &[Type::INT4][..],
            vec![Some("5")],
            "t = $1",
            "42883",
            "operator does not exist: text = integer",
        ),
        // A typed integer parameter is named `integer` whatever its declared
        // width; PostgreSQL names the width (`text < bigint` for an int8 one).
        (
            &[Type::INT4][..],
            vec![Some("5")],
            "t < $1",
            "42883",
            "operator does not exist: text < integer",
        ),
        (
            &[Type::FLOAT8][..],
            vec![Some("1.5")],
            "t = $1",
            "42883",
            "operator does not exist: text = double precision",
        ),
        (
            &[Type::TEXT][..],
            vec![Some("1")],
            "i = $1",
            "42883",
            "operator does not exist: integer = text",
        ),
        (
            &[Type::TEXT][..],
            vec![Some(" 1 ")],
            "i = $1",
            "42883",
            "operator does not exist: integer = text",
        ),
        (
            &[Type::TEXT][..],
            vec![Some("5.")],
            "i = $1",
            "42883",
            "operator does not exist: integer = text",
        ),
        (
            &[Type::TEXT][..],
            vec![Some("5e0")],
            "i = $1",
            "42883",
            "operator does not exist: integer = text",
        ),
        (
            &[Type::TEXT][..],
            vec![Some("1")],
            "i IN ($1)",
            "42883",
            "operator does not exist: integer = text",
        ),
        (
            &[Type::TEXT][..],
            vec![Some("1")],
            "i BETWEEN $1 AND 3",
            "42883",
            "operator does not exist: integer >= text",
        ),
        (
            &[Type::TEXT][..],
            vec![Some("3")],
            "i BETWEEN 1 AND $1",
            "42883",
            "operator does not exist: integer <= text",
        ),
        (
            &[Type::TEXT][..],
            vec![Some("1")],
            "i = $1 OR id = $1",
            "42883",
            "operator does not exist: integer = text",
        ),
        // N4: a text-typed parameter in arithmetic has no operator.
        (
            &[Type::TEXT][..],
            vec![Some("1")],
            "id = $1 + 1",
            "42883",
            "operator does not exist: text + integer",
        ),
        (
            &[Type::TEXT][..],
            vec![Some("1")],
            "i = 1 + $1",
            "42883",
            "operator does not exist: integer + text",
        ),
        (
            &[Type::TEXT][..],
            vec![Some("1")],
            "i = $1 + $1",
            "42883",
            "operator does not exist: text + text",
        ),
        (
            &[Type::TEXT][..],
            vec![Some("1")],
            "i = $1 * 2",
            "42883",
            "operator does not exist: text * integer",
        ),
        (
            &[Type::TEXT][..],
            vec![Some("1")],
            "i = $1 / 2",
            "42883",
            "operator does not exist: text / integer",
        ),
        (
            &[Type::TEXT][..],
            vec![Some("2")],
            "i = $1 - 1",
            "42883",
            "operator does not exist: text - integer",
        ),
        (
            &[Type::TEXT][..],
            vec![Some("1")],
            "i = $1 % 2",
            "42883",
            "operator does not exist: text % integer",
        ),
        (
            &[Type::TEXT][..],
            vec![Some("1")],
            "i = - $1",
            "42883",
            "operator does not exist: - text",
        ),
        // An untyped quoted integer is read as the other operand's type, and
        // the non-canonical spellings `int4in` accepts are read as it reads them.
        (&[][..], vec![], "i = '1' + 1", "ROWS", "2"),
        (&[][..], vec![], "i = '0x1'", "ROWS", "1"),
        (&[][..], vec![], "i = ' 2 '", "ROWS", "2"),
        (&[][..], vec![], "i = '1_0'", "ROWS", ""),
        (&[][..], vec![], "t = 'a'", "ROWS", "1"),
    ] {
        let sql = format!("SELECT id FROM {t} WHERE {predicate} ORDER BY id");
        let got = if params.is_empty() {
            simple(&client, &sql).await
        } else {
            text_bound(&mut RawConn::connect(&server).await, &sql, types, &params).await
        };
        if code == "ROWS" {
            assert_eq!(
                got.error,
                None,
                "{sql} ({types:?} {params:?}): {}",
                show(&got)
            );
            let ids: Vec<String> = answered_ids(&sql, &got.rows)
                .iter()
                .map(|id| id.to_string())
                .collect();
            assert_eq!(ids.join(","), message, "{sql}");
        } else {
            assert_pg_error(
                &got,
                code,
                message,
                &format!("{sql} ({types:?} {params:?}): {}", show(&got)),
            );
        }
    }

    // The same operands in an UPDATE's and a DELETE's WHERE touch no row.
    for (types, params, predicate, code, message, check) in [
        (
            &[][..],
            vec![],
            "i = 'x'",
            "22P02",
            "invalid input syntax for type integer: \"x\"",
            "count",
        ),
        (
            &[][..],
            vec![],
            "t = 5",
            "42883",
            "operator does not exist: text = integer",
            "count",
        ),
        (
            &[Type::TEXT][..],
            vec![Some("5.")],
            "i = $1",
            "42883",
            "operator does not exist: integer = text",
            "gone5",
        ),
        (
            &[Type::TEXT][..],
            vec![Some("5e0")],
            "i = $1",
            "42883",
            "operator does not exist: integer = text",
            "gone5",
        ),
        (
            &[Type::TEXT][..],
            vec![Some("1")],
            "id = $1 + 1",
            "42883",
            "operator does not exist: text + integer",
            "i2",
        ),
    ] {
        for sql in [
            format!("UPDATE {t} SET i = 99 WHERE {predicate}"),
            format!("DELETE FROM {t} WHERE {predicate}"),
        ] {
            client.batch_execute(&seed).await.expect("reseed");
            let answer = if params.is_empty() {
                simple(&client, &sql).await
            } else {
                text_bound(&mut RawConn::connect(&server).await, &sql, types, &params).await
            };
            assert_eq!(
                answer.error.as_ref().map(|(code, _)| code.as_str()),
                Some(code),
                "{sql}: {}",
                show(&answer)
            );
            let (_, message_got) = answer.error.clone().expect("refused");
            assert!(message_got.ends_with(message), "{sql}: {message_got}");
            let (_, rows) =
                simple_answer(&client, &format!("SELECT id, i FROM {t} ORDER BY id")).await;
            match check {
                "count" => assert_eq!(rows.len(), 5, "{sql}: {rows:?}"),
                "gone5" => assert_eq!(rows.len(), 5, "{sql}: {rows:?}"),
                "i2" => assert_eq!(rows[1][1].as_deref(), Some("2"), "{sql}: {rows:?}"),
                _ => unreachable!(),
            }
        }
    }

    // The aggregate route (count(*)) reads the same operands: the executor's
    // refusal carries PostgreSQL's code and operator.
    for (types, params, predicate, code, message) in [
        (
            &[Type::TEXT][..],
            vec![Some("1")],
            "i = $1",
            "42883",
            "operator does not exist: integer = text",
        ),
        (
            &[Type::UUID][..],
            vec![Some("a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11")],
            "t = $1",
            "42883",
            "operator does not exist: text = uuid",
        ),
        // (Arithmetic names the lowered integer `bigint` there: PostgreSQL
        // says `text + integer`; the record reader says `integer`.)
    ] {
        let sql = format!("SELECT count(*) FROM {t} WHERE {predicate}");
        let answer = text_bound(&mut RawConn::connect(&server).await, &sql, types, &params).await;
        assert_pg_error(&answer, code, message, &format!("{sql}: {}", show(&answer)));
    }
}

/// D1: a float-typed parameter that is a row count AND appears elsewhere is
/// the rounded integer at the count and the value elsewhere.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_float_typed_row_count_parameter_used_twice_rounds_only_the_count() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let w = unique("w");
    client
        .batch_execute(&format!(
            "CREATE TABLE {w} (id INT PRIMARY KEY, i INT, t TEXT); \
             INSERT INTO {w} VALUES (1,1,'a'),(2,2,'b'),(3,3,'c'),(4,4,'d'),(5,5,'e')"
        ))
        .await
        .expect("table");
    let mut conn = RawConn::connect(&server).await;

    // Text-format parameters, both protocols' shapes: PostgreSQL 19's rows.
    for (types, bound, sql, expected) in [
        (
            &[Type::FLOAT8][..],
            vec![Some("2.5")],
            format!("SELECT id FROM {w} WHERE i <= $1 LIMIT $1"),
            vec![1, 2],
        ),
        (
            &[Type::FLOAT4][..],
            vec![Some("2.5")],
            format!("SELECT id FROM {w} WHERE i <= $1 LIMIT $1"),
            vec![1, 2],
        ),
        (
            &[Type::FLOAT8][..],
            vec![Some("1")],
            format!("SELECT id FROM {w} WHERE i = $1 ORDER BY id LIMIT $1"),
            vec![1],
        ),
        (
            &[Type::FLOAT8][..],
            vec![Some("99")],
            format!("SELECT id FROM {w} WHERE id <> $1 ORDER BY id LIMIT $1"),
            vec![1, 2, 3, 4, 5],
        ),
        (
            &[Type::FLOAT8][..],
            vec![Some("2.5")],
            format!("SELECT id FROM {w} WHERE i <= $1 AND id <> $1 ORDER BY id LIMIT $1"),
            vec![1, 2],
        ),
        (
            &[Type::FLOAT8][..],
            vec![Some("0.5")],
            format!("SELECT id FROM {w} WHERE i <= $1 LIMIT $1"),
            vec![],
        ),
        (
            &[Type::FLOAT8][..],
            vec![Some("3.5")],
            format!("SELECT id FROM {w} WHERE i <= $1 ORDER BY id LIMIT $1"),
            vec![1, 2, 3],
        ),
        (
            &[Type::FLOAT8][..],
            vec![Some("  2.5  ")],
            format!("SELECT id FROM {w} WHERE i <= $1 ORDER BY id LIMIT $1"),
            vec![1, 2],
        ),
        (
            &[Type::FLOAT8][..],
            vec![Some("2.5e0")],
            format!("SELECT id FROM {w} WHERE i <= $1 ORDER BY id LIMIT $1"),
            vec![1, 2],
        ),
        (
            &[Type::FLOAT8][..],
            vec![Some("2.5")],
            format!("SELECT id FROM {w} WHERE i <= $1 ORDER BY id LIMIT +$1"),
            vec![1, 2],
        ),
        (
            &[Type::FLOAT8][..],
            vec![Some("2.5")],
            format!("SELECT id FROM {w} WHERE i <= $1 ORDER BY id LIMIT $1 -- c"),
            vec![1, 2],
        ),
        (
            &[Type::FLOAT8][..],
            vec![Some("2.5")],
            format!("SELECT id FROM {w} WHERE i <= $1 ORDER BY id LIMIT $1;"),
            vec![1, 2],
        ),
        // A negative count is PostgreSQL's 2201W.
        (
            &[Type::FLOAT8][..],
            vec![Some("-1")],
            format!("SELECT id FROM {w} WHERE i <= $1 LIMIT $1"),
            vec![-2201],
        ),
    ] {
        let answer = ask!(conn, parse(&sql, types), bind(&bound, &[]), execute());
        if expected == vec![-2201] {
            assert_eq!(
                answer.error,
                Some((
                    "2201W".to_string(),
                    "LIMIT must not be negative".to_string()
                )),
                "{sql}: {}",
                show(&answer)
            );
            continue;
        }
        assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
        assert_eq!(answered_ids(&sql, &answer.rows), expected, "{sql}");
    }
    // Binary-format parameters.
    let sql = format!("SELECT id FROM {w} WHERE i <= $1 ORDER BY id LIMIT $1");
    assert_binary_bound_ids(
        &mut conn,
        &sql,
        &Type::FLOAT8,
        &2.5f64.to_be_bytes(),
        &[1, 2],
    )
    .await;
    assert_binary_bound_ids(
        &mut conn,
        &sql,
        &Type::FLOAT4,
        &2.5f32.to_be_bytes(),
        &[1, 2],
    )
    .await;

    // The value elsewhere is the float, not the rounded count: `i = 2.5 OR
    // i = 3` is row 3 alone, where the rounded 2 would add row 2.
    let sql = format!("SELECT id FROM {w} WHERE i = $1 OR i = 3 ORDER BY id LIMIT $1");
    assert_bound_ids(&mut conn, &sql, &[Type::FLOAT8], &[Some("2.5")], &vec![3]).await;
    // A count alone, and a FROM-less SELECT: as before.
    let sql = format!("SELECT id FROM {w} ORDER BY id LIMIT $1");
    assert_bound_ids(&mut conn, &sql, &[Type::FLOAT8], &[Some("2.5")], &[1, 2]).await;
    // The FROM-less SELECT answers the value; a DELETE with the same float
    // value and no count is unaffected.
    for (sql, answer_cells, tag) in [
        (
            "SELECT $1 LIMIT $1".to_string(),
            vec![vec![Some("2.5".to_string())]],
            "SELECT 1",
        ),
        (
            format!("DELETE FROM {w} WHERE i <= $1"),
            Vec::new(),
            "DELETE 2",
        ),
    ] {
        let answer = ask!(
            conn,
            parse(&sql, &[Type::FLOAT8]),
            bind(&[Some("2.5")], &[]),
            execute()
        );
        assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
        assert_eq!(answer.rows, answer_cells, "{sql}");
        assert_eq!(answer.tags, vec![tag.to_string()], "{sql}");
    }
}

/// D-num: a NUMERIC-typed parameter in constant WHERE arithmetic is NUMERIC:
/// the arithmetic is PostgreSQL's numeric arithmetic, never an integer fold.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_numeric_typed_parameter_in_where_arithmetic_is_numeric() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let t = unique("w1");
    let seed = format!("INSERT INTO {t} VALUES (1,1,'a'),(2,2,'b'),(3,3,'c'),(4,4,'d'),(5,5,'e')");
    client
        .batch_execute(&format!(
            "CREATE TABLE {t} (id INT PRIMARY KEY, i INT, t TEXT); {seed}"
        ))
        .await
        .expect("table");
    let mut conn = RawConn::connect(&server).await;
    for (bound, predicate, expected) in [
        (Some("1"), "id = 2147483647 + $1", vec![]),
        (Some("1"), "id = 9223372036854775807 + $1", vec![]),
        (Some("2147483647"), "id = $1 + $1", vec![]),
        (Some("4611686018427387904"), "id = $1 * 2", vec![]),
        (Some("1"), "id = 1 + $1", vec![2]),
        (Some("1"), "id = $1 + 1", vec![2]),
        (Some("1"), "id = $1::numeric + 1", vec![2]),
        (Some("1.5"), "id = 1 + $1", vec![]),
        (Some("3"), "id = $1 / 2", vec![]),
        (Some("0.5"), "id = $1 - 1", vec![]),
        (Some("3"), "id = $1 % 2", vec![1]),
        (Some("1"), "id = - $1", vec![]),
        (Some("4"), "id = $1 / 2", vec![2]),
    ] {
        let sql = format!("SELECT id FROM {t} WHERE {predicate} ORDER BY id");
        assert_bound_ids(&mut conn, &sql, &[Type::NUMERIC], &[bound], &expected).await;
    }
    let sql = format!("SELECT id FROM {t} WHERE id = 1 + 1.5");
    let (_, rows) = simple_answer(&client, &sql).await;
    assert_eq!(rows, Vec::<Vec<Option<String>>>::new(), "{sql}");
    // A zero divisor is 22012 on every statement.
    for sql in [
        format!("SELECT id FROM {t} WHERE id = $1 / 0"),
        format!("UPDATE {t} SET i = 99 WHERE id = $1 / 0"),
        format!("DELETE FROM {t} WHERE id = $1 / 0"),
    ] {
        assert_bound_refused(
            &mut conn,
            &sql,
            &[Type::NUMERIC],
            &[Some("3")],
            "22012",
            "division by zero",
        )
        .await;
    }
    // The writes that used to answer 22003 touch no row.
    for (sql, tag) in [
        (
            format!("UPDATE {t} SET i = 99 WHERE id = 2147483647 + $1"),
            "UPDATE 0",
        ),
        (
            format!("DELETE FROM {t} WHERE id = 9223372036854775807 + $1"),
            "DELETE 0",
        ),
    ] {
        let answer = ask!(
            conn,
            parse(&sql, &[Type::NUMERIC]),
            bind(&[Some("1")], &[]),
            execute()
        );
        assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
        assert_eq!(answer.tags, vec![tag.to_string()], "{sql}");
    }
    let (_, rows) = simple_answer(&client, &format!("SELECT count(*) FROM {t}")).await;
    assert_eq!(rows, vec![vec![Some("5".to_string())]]);
}

/// N2: an unqualified column of the target in `ON CONFLICT DO UPDATE` names
/// two rows in PostgreSQL — 42702 — where the write applied it to the
/// existing row. The qualified forms (`c1.i`, `EXCLUDED.i`) are as before.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_unqualified_column_in_on_conflict_do_update_is_ambiguous() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let c = unique("c1");
    let seed = format!("INSERT INTO {c} VALUES (1, 10, 'orig')");
    client
        .batch_execute(&format!(
            "CREATE TABLE {c} (id INT PRIMARY KEY, i INT, t TEXT); {seed}"
        ))
        .await
        .expect("table");
    let mut conn = RawConn::connect(&server).await;
    let mut refused = 0;
    // Every unqualified reference to a column both rows carry is ambiguous,
    // in SET and in WHERE, with or without a conflict to update.
    for (types, params, sql, column) in [
        (
            &[Type::INT2][..],
            vec![Some("5")],
            format!(
                "INSERT INTO {c} (id, i) VALUES (1, 1) ON CONFLICT (id) DO UPDATE SET i = i + $1"
            ),
            "i",
        ),
        (
            &[][..],
            vec![],
            format!(
                "INSERT INTO {c} (id, i) VALUES (1, 1) ON CONFLICT (id) DO UPDATE SET i = i + 1"
            ),
            "i",
        ),
        (
            &[][..],
            vec![],
            format!(
                "INSERT INTO {c} (id, i) VALUES (1, 1) ON CONFLICT (id) DO UPDATE SET t = t || 'x'"
            ),
            "t",
        ),
        (
            &[][..],
            vec![],
            format!("INSERT INTO {c} (id, i) VALUES (1, 1) ON CONFLICT (id) DO UPDATE SET i = i"),
            "i",
        ),
        (
            &[][..],
            vec![],
            format!(
                "INSERT INTO {c} (id, i) VALUES (1, 1) ON CONFLICT (id) DO UPDATE SET t = {c}.t WHERE i = 10"
            ),
            "i",
        ),
        (
            &[][..],
            vec![],
            format!(
                "INSERT INTO {c} (id, i) VALUES (1, 1) ON CONFLICT (id) DO UPDATE SET i = {c}.i + 1 WHERE i = 10"
            ),
            "i",
        ),
        (
            &[][..],
            vec![],
            format!(
                "INSERT INTO {c} (id, i) VALUES (1, 1) ON CONFLICT (id) DO UPDATE SET i = {c}.i + 1 WHERE EXCLUDED.i = 1 AND i = 10"
            ),
            "i",
        ),
        (
            &[][..],
            vec![],
            format!(
                "INSERT INTO {c} (id, i) VALUES (2, 2) ON CONFLICT (id) DO UPDATE SET i = i + 1"
            ),
            "i",
        ),
        (
            &[][..],
            vec![],
            format!(
                "INSERT INTO {c} (id, i) VALUES (1, 1) ON CONFLICT (id) DO UPDATE SET i = id + 1"
            ),
            "id",
        ),
        (
            &[][..],
            vec![],
            format!("INSERT INTO {c} (id, i) VALUES (1, 1) ON CONFLICT (id) DO UPDATE SET t = t"),
            "t",
        ),
    ] {
        reseed_c1(&client, &c, &seed).await;
        let answer = ask!(conn, parse(&sql, types), bind(&params, &[]), execute());
        assert_pg_error(
            &answer,
            "42702",
            &format!("column reference \"{column}\" is ambiguous"),
            &sql,
        );
        let (_, rows) =
            simple_answer(&client, &format!("SELECT id, i, t FROM {c} ORDER BY id")).await;
        assert_eq!(
            rows,
            vec![vec![
                Some("1".into()),
                Some("10".into()),
                Some("orig".into())
            ]],
            "{sql}: {rows:?}"
        );
        refused += 1;
    }
    assert_eq!(refused, 10);
    // The qualified forms evaluate as they did.
    for (types, params, sql, stored) in [
        (
            &[Type::INT2][..],
            vec![Some("5")],
            format!(
                "INSERT INTO {c} (id, i) VALUES (1, 1) ON CONFLICT (id) DO UPDATE SET i = EXCLUDED.i + $1"
            ),
            "INSERT 0 1|1|6|orig",
        ),
        (
            &[Type::INT2][..],
            vec![Some("5")],
            format!(
                "INSERT INTO {c} (id, i) VALUES (1, 1) ON CONFLICT (id) DO UPDATE SET i = {c}.i + $1"
            ),
            "INSERT 0 1|1|15|orig",
        ),
        (
            &[][..],
            vec![],
            format!(
                "INSERT INTO {c} (id, i) VALUES (1, 1) ON CONFLICT (id) DO UPDATE SET t = EXCLUDED.t"
            ),
            "INSERT 0 1|1|10|",
        ),
        (
            &[][..],
            vec![],
            format!(
                "INSERT INTO {c} (id, i) VALUES (1, 1) ON CONFLICT (id) DO UPDATE SET i = EXCLUDED.i"
            ),
            "INSERT 0 1|1|1|orig",
        ),
        (
            &[][..],
            vec![],
            format!("INSERT INTO {c} (id, i) VALUES (1, 1) ON CONFLICT DO NOTHING"),
            "INSERT 0 0|1|10|orig",
        ),
        (
            &[][..],
            vec![],
            format!(
                "INSERT INTO {c} (id, i) VALUES (1, 1) ON CONFLICT (id) DO UPDATE SET i = {c}.i + 1 WHERE {c}.i = 10"
            ),
            "INSERT 0 1|1|11|orig",
        ),
    ] {
        reseed_c1(&client, &c, &seed).await;
        let answer = ask!(conn, parse(&sql, types), bind(&params, &[]), execute());
        assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
        let (_, rows) =
            simple_answer(&client, &format!("SELECT id, i, t FROM {c} ORDER BY id")).await;
        let row = &rows[0];
        let got = format!(
            "{}|{}|{}|{}",
            answer.tags[0],
            row[0].as_deref().unwrap_or(""),
            row[1].as_deref().unwrap_or(""),
            row[2].as_deref().unwrap_or("")
        );
        assert_eq!(got, stored, "{sql}: {got}");
    }
}

/// F1: an arithmetic fault under a WHERE that the relational pipeline serves
/// (count(*), an aggregate) carries PostgreSQL's code: 22003 `smallint out of
/// range`, 22012 `division by zero`, 22003 `bigint out of range` — in text
/// and binary format, in a HAVING too.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn overflow_and_division_by_zero_through_the_pipeline_carry_postgresql_codes() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let q = seed_q7(&client).await;
    for (sql, code, message) in [
        (
            format!("SELECT count(*) FROM {q} WHERE b = 4 / 0"),
            "22012",
            "division by zero",
        ),
        (
            format!("SELECT count(*) FROM {q} WHERE b = CAST(9223372036854775807 AS BIGINT) + 1"),
            "22003",
            "bigint out of range",
        ),
        (
            format!("SELECT count(*) FROM {q} WHERE b = 4 % 0"),
            "22012",
            "division by zero",
        ),
        (
            format!("SELECT max(b) FROM {q} WHERE b = 4 / 0"),
            "22012",
            "division by zero",
        ),
        (
            format!("SELECT count(*) FROM {q} WHERE s = - CAST(32768 AS SMALLINT)"),
            "22003",
            "smallint out of range",
        ),
    ] {
        assert_simple_refused(&client, &sql, code, message).await;
    }
    let mut conn = RawConn::connect(&server).await;
    for (sql, code, message) in [
        (
            format!("SELECT count(*) FROM {q} WHERE s = - $1"),
            "22003",
            "smallint out of range",
        ),
        (
            format!("SELECT sum(id) FROM {q} WHERE s = - $1"),
            "22003",
            "smallint out of range",
        ),
        (
            format!("SELECT count(*) FROM {q} WHERE i = 1 AND - $1 = id"),
            "22003",
            "bigint out of range",
        ),
        (
            format!("SELECT id, count(*) FROM {q} GROUP BY id HAVING - $1 = id"),
            "22003",
            "smallint out of range",
        ),
    ] {
        // int2 minimum as text and as binary; the int8 one for the bigint cases.
        let types = if message.contains("bigint") {
            vec![Type::INT8]
        } else {
            vec![Type::INT2]
        };
        let text = if message.contains("bigint") {
            "-9223372036854775808"
        } else {
            "-32768"
        };
        assert_bound_refused(&mut conn, &sql, &types, &[Some(text)], code, message).await;
        let mut bytes = Vec::new();
        if message.contains("bigint") {
            bytes.extend_from_slice(&i64::MIN.to_be_bytes());
        } else {
            bytes.extend_from_slice(&i16::MIN.to_be_bytes());
        }
        let answer = wire_answer(
            &conn
                .round_trip(&[parse(&sql, &types), bind_bytes(&[&bytes], 1), execute()])
                .await,
        );
        assert_pg_error(
            &answer,
            code,
            message,
            &format!("{sql} (binary): {}", show(&answer)),
        );
    }
}

/// F2: a constant on the left of a comparison is folded before the column is
/// named: `- $1 = id` with the bigint minimum is 22003 (it answered 0A000),
/// `2147483647 + 1 = id` is 22003, `1 / 0 = id` is 22012, and a constant that
/// folds compares as its mirrored comparison does.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_constant_on_the_left_of_a_comparison_is_folded_first() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let q = seed_q7(&client).await;
    let mut conn = RawConn::connect(&server).await;
    for (types, bound, predicate, code, message) in [
        (
            &[Type::INT8][..],
            "-9223372036854775808",
            "- $1 = id",
            "22003",
            "bigint out of range",
        ),
        (
            &[Type::INT8][..],
            "-9223372036854775808",
            "- $1 + 1 = id",
            "22003",
            "bigint out of range",
        ),
        (
            &[Type::INT8][..],
            "-9223372036854775808",
            "0 - $1 = id",
            "22003",
            "bigint out of range",
        ),
        (
            &[Type::INT8][..],
            "-9223372036854775808",
            "$1 * -1 = id",
            "22003",
            "bigint out of range",
        ),
        (
            &[Type::INT2][..],
            "-32768",
            "- $1 = id",
            "22003",
            "smallint out of range",
        ),
        (
            &[Type::INT4][..],
            "-2147483648",
            "- $1 = id",
            "22003",
            "integer out of range",
        ),
        (
            &[Type::INT2][..],
            "20000",
            "$1 + $1 = id",
            "22003",
            "smallint out of range",
        ),
    ] {
        for sql in [
            format!("SELECT id FROM {q} WHERE {predicate}"),
            format!("SELECT * FROM {q} WHERE {predicate}"),
            format!("SELECT count(*) FROM {q} WHERE {predicate}"),
            format!("DELETE FROM {q} WHERE {predicate}"),
            format!("UPDATE {q} SET i = 9 WHERE {predicate}"),
        ] {
            assert_bound_refused(&mut conn, &sql, types, &[Some(bound)], code, message).await;
        }
        let mut bytes = Vec::new();
        if types[0] == Type::INT8 {
            bytes.extend_from_slice(&(bound.parse::<i64>().unwrap()).to_be_bytes());
        } else if types[0] == Type::INT4 {
            bytes.extend_from_slice(&(bound.parse::<i32>().unwrap()).to_be_bytes());
        } else {
            bytes.extend_from_slice(&(bound.parse::<i16>().unwrap()).to_be_bytes());
        }
        let sql = format!("SELECT id FROM {q} WHERE {predicate}");
        let answer = wire_answer(
            &conn
                .round_trip(&[parse(&sql, types), bind_bytes(&[&bytes], 1), execute()])
                .await,
        );
        assert_pg_error(
            &answer,
            code,
            message,
            &format!("{sql} (binary): {}", show(&answer)),
        );
    }
    // Comparisons do not chain in PostgreSQL's grammar: a syntax error, not
    // the error of the arithmetic inside.
    for sql in [
        format!("UPDATE {q} SET i = 9 WHERE id = 1 / 0 = NULL"),
        format!("DELETE FROM {q} WHERE id = 2147483647 + 1 = 2"),
    ] {
        let (code, message) = simple_error(&client, &sql).await;
        assert_eq!(code, "42601", "{sql}: {message}");
    }
    // A constant that folds: the rows its mirrored comparison answers.
    for (sql, expected) in [
        (format!("SELECT id FROM {q} WHERE -3 = id"), vec![]),
        (
            format!("SELECT id FROM {q} WHERE -9223372036854775808 = id"),
            vec![],
        ),
        (format!("SELECT id FROM {q} WHERE 1 + 2 = id"), vec![3]),
        (format!("SELECT id FROM {q} WHERE '1' = id"), vec![1]),
        (format!("SELECT id FROM {q} WHERE 1.5 = id"), vec![]),
        (format!("SELECT id FROM {q} WHERE NULL = id"), vec![]),
        (
            format!("SELECT id FROM {q} WHERE CAST(-1 AS BIGINT) = id"),
            vec![],
        ),
        (
            format!("SELECT id FROM {q} WHERE 2147483648 + 1 = id"),
            vec![],
        ),
    ] {
        let (_, rows) = simple_answer(&client, &sql).await;
        assert_eq!(answered_ids(&sql, &rows), expected, "{sql}: {rows:?}");
    }
    for (sql, code, message) in [
        (
            format!("SELECT id FROM {q} WHERE 2147483647 + 1 = id"),
            "22003",
            "integer out of range",
        ),
        (
            format!("SELECT id FROM {q} WHERE 1 / 0 = id"),
            "22012",
            "division by zero",
        ),
        (
            format!("SELECT id FROM {q} WHERE - CAST(9223372036854775808 AS BIGINT) = id"),
            "22003",
            "bigint out of range",
        ),
    ] {
        assert_simple_refused(&client, &sql, code, message).await;
    }
    // The int2 parameter that fits and the int8 one that fits: no row, no error.
    for (types, bound, predicate) in [
        (&[Type::INT8][..], "3", "- $1 = id"),
        (&[Type::INT8][..], "-9223372036854775808", "+ $1 = id"),
    ] {
        let sql = format!("SELECT id FROM {q} WHERE {predicate}");
        let answer = ask!(
            conn,
            parse(&sql, types),
            bind(&[Some(bound)], &[]),
            execute()
        );
        assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
        assert!(answer.rows.is_empty(), "{sql}: {:?}", answer.rows);
    }
}

/// A constant on the left of each comparison answers the rows PostgreSQL
/// answers, whose operator points the other way (`3 < id` is `id > 3`).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_constant_on_the_left_keeps_the_direction_of_every_comparison() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    client
        .batch_execute(
            "CREATE TABLE mirror_t (id INT PRIMARY KEY, fl DOUBLE PRECISION); \
             INSERT INTO mirror_t (id) VALUES (1), (2), (3), (4), (5)",
        )
        .await
        .expect("seed");
    for (predicate, expected) in [
        ("3 = id", vec![3]),
        ("3 <> id", vec![1, 2, 4, 5]),
        ("3 < id", vec![4, 5]),
        ("3 <= id", vec![3, 4, 5]),
        ("3 > id", vec![1, 2]),
        ("3 >= id", vec![1, 2, 3]),
    ] {
        assert_matching_ids(
            &client,
            "mirror_t",
            &format!("{predicate} ORDER BY id"),
            &expected,
        )
        .await;
        let sql = format!("UPDATE mirror_t SET fl = 99 WHERE {predicate}");
        let answer = simple(&client, &sql).await;
        assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
        assert_eq!(
            rows_touched_by(&client, "mirror_t", &sql).await,
            expected,
            "{sql}"
        );
        client
            .batch_execute("UPDATE mirror_t SET fl = 0 WHERE id >= 1")
            .await
            .expect("reset");
    }
}

/// A DATE, TIMESTAMP, TIMESTAMPTZ, UUID or BOOLEAN column is compared by its
/// value, not by the text it is held as: `d > '2026-01-15'` and `d <> '…'`
/// were true of every row — `DELETE FROM t WHERE d > '2026-01-15'` emptied
/// the table — and `d = '…'`, IN and BETWEEN of none. A constant the type
/// does not read is refused and touches no row. PostgreSQL 19's answers.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dates_times_uuids_and_booleans_compare_by_value_in_a_where() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    client
        .batch_execute(
            "CREATE TABLE dt_t (id INT PRIMARY KEY, fl DOUBLE PRECISION, d DATE, ts TIMESTAMP, \
             tz TIMESTAMPTZ, u UUID, b BOOLEAN, js JSON)",
        )
        .await
        .expect("create");
    let seed = "INSERT INTO dt_t (id, d, ts, tz, u, b, js) VALUES \
        (1, '2026-01-01', '2026-01-01 08:00:00', '2026-01-01 08:00:00+00', \
         'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11', true, '{}'), \
        (2, '2026-02-01', '2026-02-01 08:00:00.123', '2026-02-01 08:00:00+00', \
         'b0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11', false, '{}'); \
        INSERT INTO dt_t (id) VALUES (3)";
    client.batch_execute(seed).await.expect("seed");
    for (predicate, expected) in [
        ("d = '2026-01-01'", vec![1]),
        ("d <> '2026-01-01'", vec![2]),
        ("d > '2026-01-15'", vec![2]),
        ("d >= '2026-02-01'", vec![2]),
        ("d < '2026-01-15'", vec![1]),
        ("d <= '2026-01-01'", vec![1]),
        ("'2026-01-15' < d", vec![2]),
        ("'2026-01-15' > d", vec![1]),
        ("'2026-02-01' <= d", vec![2]),
        ("'2026-01-01' >= d", vec![1]),
        ("d IN ('2026-01-01', '2027-01-01')", vec![1]),
        ("d NOT IN ('2026-01-01')", vec![2]),
        ("d BETWEEN '2025-12-31' AND '2026-01-31'", vec![1]),
        ("d NOT BETWEEN '2025-12-31' AND '2026-01-31'", vec![2]),
        ("d = '2026-1-1'", vec![1]),
        ("d IS NULL", vec![3]),
        ("ts > '2026-01-15 00:00:00'", vec![2]),
        ("ts > '2026-01-15'", vec![2]),
        ("ts = '2026-02-01 08:00:00.123'", vec![2]),
        ("ts <> '2026-01-01T08:00:00'", vec![2]),
        ("ts BETWEEN '2026-01-01' AND '2026-01-02'", vec![1]),
        ("tz = '2026-01-01 03:00:00-05'", vec![1]),
        ("tz = '2026-01-01T08:00:00Z'", vec![1]),
        ("tz > '2026-01-15 00:00:00+00'", vec![2]),
        ("u = 'A0EEBC99-9C0B-4EF8-BB6D-6BB9BD380A11'", vec![1]),
        ("u <> 'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11'", vec![2]),
        ("u > 'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11'", vec![2]),
        ("b = 'yes'", vec![1]),
        ("b <> 'off'", vec![1]),
    ] {
        assert_matching_ids(&client, "dt_t", predicate, &expected).await;
        for write in [
            format!("UPDATE dt_t SET fl = 99 WHERE {predicate}"),
            format!("DELETE FROM dt_t WHERE {predicate}"),
        ] {
            reseed(&client, "dt_t", seed).await;
            let answer = simple(&client, &write).await;
            assert_eq!(answer.error, None, "{write}: {}", show(&answer));
            let mut touched = rows_touched_by(&client, "dt_t", &write).await;
            // Only ids 1..=3 are seeded.
            touched.retain(|id| *id <= 3);
            assert_eq!(touched, expected, "{write}");
        }
        reseed(&client, "dt_t", seed).await;
    }
    for (predicate, code, message) in [
        (
            "d > 'soon'",
            "22007",
            "invalid input syntax for type date: \"soon\"",
        ),
        (
            "d <> ''",
            "22007",
            "invalid input syntax for type date: \"\"",
        ),
        (
            "d > '2026-02-30'",
            "22008",
            "date/time field value out of range: \"2026-02-30\"",
        ),
        (
            "ts > 'soon'",
            "22007",
            "invalid input syntax for type timestamp: \"soon\"",
        ),
        (
            "ts > '2026-01-15 25:00:00'",
            "22008",
            "date/time field value out of range: \"2026-01-15 25:00:00\"",
        ),
        (
            "tz < 'x'",
            "22007",
            "invalid input syntax for type timestamp with time zone: \"x\"",
        ),
        (
            "u <> 'nope'",
            "22P02",
            "invalid input syntax for type uuid: \"nope\"",
        ),
        (
            "b <> 'maybe'",
            "22P02",
            "invalid input syntax for type boolean: \"maybe\"",
        ),
        (
            "js <> '{}'",
            "42883",
            "operator does not exist: json <> unknown",
        ),
    ] {
        for sql in [
            format!("SELECT id FROM dt_t WHERE {predicate}"),
            format!("UPDATE dt_t SET fl = 99 WHERE {predicate}"),
            format!("DELETE FROM dt_t WHERE {predicate}"),
        ] {
            assert_simple_refused(&client, &sql, code, message).await;
        }
        assert_matching_ids(&client, "dt_t", "id >= 1 ORDER BY id", &[1, 2, 3]).await;
    }
}

/// A key of type DATE is held as the text it was written with; a predicate
/// finds it by its date.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_date_primary_key_is_found_by_its_date() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    client
        .batch_execute(
            "CREATE TABLE date_key_t (d DATE PRIMARY KEY, id INT); \
             INSERT INTO date_key_t (d, id) VALUES ('2026-01-01', 1), ('2026-02-01', 2)",
        )
        .await
        .expect("seed");
    for (predicate, expected) in [
        ("d = '2026-01-01'", vec![1]),
        ("d = '2026-1-1'", vec![1]),
        ("d > '2026-01-15'", vec![2]),
        ("d <> '2026-01-01'", vec![2]),
    ] {
        assert_matching_ids(&client, "date_key_t", predicate, &expected).await;
    }
}

/// A text parameter a driver declares filters a catalog view as the quoted
/// name does; the typed form of it lost the filter, and every table came back.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_declared_text_parameter_filters_the_catalog_views() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    client
        .batch_execute(
            "CREATE TABLE cat_first (id INT PRIMARY KEY); \
             CREATE TABLE cat_second (id INT PRIMARY KEY)",
        )
        .await
        .expect("create");
    let mut conn = RawConn::connect(&server).await;
    let sql = "SELECT c.relname FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n \
               ON n.oid = c.relnamespace WHERE c.relname = ";
    let (_, quoted) = simple_answer(&client, &format!("{sql}'cat_first'")).await;
    assert_eq!(quoted, vec![vec![Some("cat_first".to_string())]], "{sql}");
    let sql = format!("{sql}$1");
    for ty in [Type::TEXT, Type::VARCHAR] {
        let types = std::slice::from_ref(&ty);
        let bound = text_bound(&mut conn, &sql, types, &[Some("cat_first")]).await;
        assert_eq!(bound.error, None, "{sql} ({ty}): {}", show(&bound));
        assert_eq!(bound.rows, quoted, "{sql} ({ty})");
    }
}

/// Arithmetic PostgreSQL never evaluates raises nothing: the branch of a CASE
/// a constant condition rules out, an argument after COALESCE's first
/// non-NULL constant, the right side of `false AND` and `true OR`. What it
/// does evaluate is still refused.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn constant_arithmetic_in_an_unevaluated_operand_is_no_error() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    for (sql, expected) in [
        ("SELECT CASE WHEN true THEN 1 ELSE 1/0 END", Some("1")),
        ("SELECT CASE WHEN false THEN 1/0 END", None),
        ("SELECT CASE 1 WHEN 1 THEN 1 ELSE 1/0 END", Some("1")),
        (
            "SELECT CASE WHEN true THEN 1 ELSE 9223372036854775807 + 1 END",
            Some("1"),
        ),
        (
            "SELECT coalesce(NULLIF(1, 1), 7, 9223372036854775807 + 1)",
            Some("7"),
        ),
        // Whether the condition holds is not known here: the engine divides
        // only if it gets there.
        (
            "SELECT CASE WHEN length('a') = 1 THEN 1 ELSE 1/0 END",
            Some("1"),
        ),
        ("SELECT coalesce(1, 1/0)", Some("1")),
        ("SELECT false AND 1/0 = 1", Some("f")),
        ("SELECT true OR 1/0 = 1", Some("t")),
        ("SELECT -(-2147483648)", Some("2147483648")),
    ] {
        let answer = simple(&client, sql).await;
        assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
        assert_eq!(
            answer.rows,
            vec![vec![expected.map(str::to_string)]],
            "{sql}"
        );
    }
    let sql = "SELECT CASE WHEN $1 = 0 THEN 0 ELSE 100 / $1 END";
    for (divisor, expected) in [("0", "0"), ("7", "14")] {
        let answer = typed_query(&mut conn, sql, &[Type::INT4], &[Some(divisor)]).await;
        assert_eq!(answer.error, None, "{sql} [{divisor}]: {}", show(&answer));
        assert_eq!(
            answer.rows,
            vec![vec![Some(expected.to_string())]],
            "{sql} [{divisor}]"
        );
    }
    for (sql, code, message) in [
        (
            "SELECT CASE WHEN false THEN 1 ELSE 1/0 END",
            "22012",
            "division by zero",
        ),
        (
            "SELECT CASE WHEN 1/0 = 1 THEN 1 END",
            "22012",
            "division by zero",
        ),
        ("SELECT coalesce(NULL, 1/0)", "22012", "division by zero"),
        ("SELECT 1/0 = 1 AND false", "22012", "division by zero"),
        ("SELECT true AND 1/0 = 1", "22012", "division by zero"),
        ("SELECT 0 - (-2147483648)", "22003", "integer out of range"),
        // Nor here, but the engine would wrap to -9223372036854775808.
        (
            "SELECT CASE WHEN length('a') = 2 THEN 1 ELSE 9223372036854775807 + 1 END",
            "22003",
            "bigint out of range",
        ),
        (
            "SELECT coalesce(NULLIF(1, 1), 9223372036854775807 + 1)",
            "22003",
            "bigint out of range",
        ),
        (
            "SELECT length('a') = 1 AND 9223372036854775807 + 1 = 1",
            "22003",
            "bigint out of range",
        ),
    ] {
        assert_simple_refused(&client, sql, code, message).await;
    }
}

/// A float's text takes one sign, and so does a hexadecimal exponent (a
/// second one there ended the connection); the least double and an exponent
/// past any width read as PostgreSQL reads them. A negative OFFSET has its
/// own code.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn float_signs_hex_limits_and_a_negative_offset_answer_as_postgresql() {
    let server = PgwireTestServer::start().await.expect("server start");
    let mut conn = RawConn::connect(&server).await;
    for (text, expected) in [
        ("0x1p-1074", Ok(5e-324)),
        ("0x1.8p-1074", Ok(1e-323)),
        ("-0x10", Ok(-16.0)),
        ("0x1p1023", Ok(8.98846567431158e307)),
        ("0x0p2000", Ok(0.0)),
        ("--5", Err("22P02")),
        ("+-5", Err("22P02")),
        ("-+5", Err("22P02")),
        ("++5", Err("22P02")),
        ("0x1p--2147483648", Err("22P02")),
        ("0x1p+-3", Err("22P02")),
        ("0x1p", Err("22P02")),
        ("0x1p99999999999", Err("22003")),
        ("0x1p-2147483648", Err("22003")),
        ("0x1p-1075", Err("22003")),
        ("0x1p1024", Err("22003")),
    ] {
        let answer = typed_query(&mut conn, "SELECT $1", &[Type::FLOAT8], &[Some(text)]).await;
        match expected {
            Ok(value) => {
                assert_eq!(answer.error, None, "{text}: {}", show(&answer));
                let got: f64 = answer.rows[0][0].as_deref().unwrap().parse().unwrap();
                assert_eq!(got, value, "{text}");
            }
            Err(code) => assert_eq!(
                answer.error.as_ref().map(|(code, _)| code.as_str()),
                Some(code),
                "{text}: {}",
                show(&answer)
            ),
        }
        assert_connection_alive(&mut conn, text).await;
    }
    for (sql, code, message) in [
        ("SELECT 1 LIMIT $1", "2201W", "LIMIT must not be negative"),
        ("SELECT 1 OFFSET $1", "2201X", "OFFSET must not be negative"),
    ] {
        let answer = typed_query(&mut conn, sql, &[Type::INT8], &[Some("-1")]).await;
        assert_eq!(
            answer.error,
            Some((code.to_string(), message.to_string())),
            "{sql}"
        );
    }
}

/// N3: a NUMERIC literal whose exponent is beyond the numeric format is 22003
/// `value overflows numeric format` — `0e10000000000` was stored as 0.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn numeric_exponents_beyond_the_numeric_format_are_22003() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let o = unique("o");
    client
        .batch_execute(&format!("CREATE TABLE {o} (id INT PRIMARY KEY, b NUMERIC)"))
        .await
        .expect("table");
    for (sql, code, message) in [
        (
            format!("INSERT INTO {o} (id, b) VALUES (50, 0e10000000000)"),
            "22003",
            "value overflows numeric format",
        ),
        (
            format!("INSERT INTO {o} (id, b) VALUES (52, 1e10000000000)"),
            "22003",
            "value overflows numeric format",
        ),
        (
            format!("INSERT INTO {o} (id, b) VALUES (53, 1e131072)"),
            "22003",
            "value overflows numeric format",
        ),
        (
            format!("INSERT INTO {o} (id, b) VALUES (58, 0e-16384)"),
            "22003",
            "value overflows numeric format",
        ),
        (
            format!("INSERT INTO {o} (id, b) VALUES (59, 1e-16384)"),
            "22003",
            "value overflows numeric format",
        ),
        (
            format!("INSERT INTO {o} (id, b) VALUES (60, 0e-200000)"),
            "22003",
            "value overflows numeric format",
        ),
        (
            format!("UPDATE {o} SET b = 0e10000000000 WHERE id = 1"),
            "22003",
            "value overflows numeric format",
        ),
        (
            "SELECT 0e10000000000::numeric".to_string(),
            "22003",
            "value overflows numeric format",
        ),
        (
            "SELECT CAST(0e10000000000 AS NUMERIC)".to_string(),
            "22003",
            "value overflows numeric format",
        ),
        (
            "SELECT 1e131072::numeric".to_string(),
            "22003",
            "value overflows numeric format",
        ),
        (
            "SELECT 0e-16384::numeric".to_string(),
            "22003",
            "value overflows numeric format",
        ),
    ] {
        assert_simple_refused(&client, &sql, code, message).await;
    }
    let mut conn = RawConn::connect(&server).await;
    for (types, bound, sql, code, message) in [(
        &[Type::NUMERIC][..],
        Some("0e10000000000"),
        format!("INSERT INTO {o} (id, b) VALUES (61, $1)"),
        "22003",
        "value overflows numeric format",
    )] {
        assert_bound_refused(&mut conn, &sql, types, &[bound], code, message).await;
    }
    // The exponents the format holds are stored.
    // (`1e131071` is within the numeric format but beyond the DECIMAL(38,9)
    // column: XX000 `not a valid DECIMAL(38,9)` where PostgreSQL stores it.)
    for (id, literal) in [(51, "0e200"), (55, "0e131072"), (57, "0.0e131073")] {
        client
            .execute(
                &format!("INSERT INTO {o} (id, b) VALUES ({id}, {literal})"),
                &[],
            )
            .await
            .unwrap_or_else(|e| panic!("{literal}: {e:?}"));
    }
    for id in [51, 55, 57] {
        // The simple protocol: a NUMERIC column's text, as the output
        // function writes it.
        let (_, rows) = simple_answer(&client, &format!("SELECT b FROM {o} WHERE id = {id}")).await;
        let stored = rows[0][0].as_deref().unwrap_or_default();
        assert_eq!(
            stored
                .trim_end_matches('0')
                .trim_end_matches('.')
                .trim_start_matches('-'),
            "0",
            "{id}: {stored}"
        );
    }
}

/// 9a: constant integer arithmetic in a FROM-less SELECT is refused where
/// PostgreSQL refuses it — DataFusion wrapped `9223372036854775807 + 1` to
/// the bigint minimum and `SELECT $1 + $1` (smallint 16384) to -32768.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn constant_select_integer_arithmetic_is_refused_where_postgresql_refuses_it() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    for (sql, code, message) in [
        (
            "SELECT 9223372036854775807 + 1",
            "22003",
            "bigint out of range",
        ),
        ("SELECT 2147483647 + 1", "22003", "integer out of range"),
        (
            "SELECT 2147483647 + 1 AS x",
            "22003",
            "integer out of range",
        ),
        (
            "SELECT 1 AS x, 2147483647 + 1 AS y",
            "22003",
            "integer out of range",
        ),
        (
            "SELECT -9223372036854775808 - 1",
            "22003",
            "bigint out of range",
        ),
        (
            "SELECT 9223372036854775807::bigint + 1",
            "22003",
            "bigint out of range",
        ),
        ("SELECT 1 / 0", "22012", "division by zero"),
        ("SELECT 1 % 0", "22012", "division by zero"),
        (
            "SELECT 1 UNION ALL SELECT 2147483647 + 1",
            "22003",
            "integer out of range",
        ),
        (
            "SELECT 2147483647 + 1 WHERE false",
            "22003",
            "integer out of range",
        ),
    ] {
        let (got_code, got) = simple_error(&client, sql).await;
        assert_eq!(got_code, code, "{sql}: {got}");
        assert_eq!(pg_message(&got), message, "{sql}");
        // Over the extended protocol Execute reports it (Describe leaves a
        // FROM-less SELECT that does not plan unknown, TD-PGEXT-1).
        let answer = ask!(conn, parse(sql, &[]), bind(&[], &[]), execute());
        assert_pg_error(&answer, code, message, &format!("{sql}: {}", show(&answer)));
    }
    for (types, bound, sql, code, message) in [
        (
            &[Type::INT2][..],
            "16384",
            "SELECT $1 + $1",
            "22003",
            "smallint out of range",
        ),
        (
            &[Type::INT4][..],
            "2147483647",
            "SELECT $1 + 1",
            "22003",
            "integer out of range",
        ),
        (
            &[Type::INT8][..],
            "9223372036854775807",
            "SELECT $1 + 1",
            "22003",
            "bigint out of range",
        ),
        (
            &[Type::INT4][..],
            "46341",
            "SELECT $1 * $1",
            "22003",
            "integer out of range",
        ),
        (
            &[Type::INT8][..],
            "-9223372036854775808",
            "SELECT $1 - 1",
            "22003",
            "bigint out of range",
        ),
        (
            &[Type::INT4][..],
            "1",
            "SELECT $1 / 0",
            "22012",
            "division by zero",
        ),
    ] {
        let answer = ask!(
            conn,
            parse(sql, types),
            bind(&[Some(bound)], &[]),
            execute()
        );
        assert_pg_error(
            &answer,
            code,
            message,
            &format!("{sql} ({bound}): {}", show(&answer)),
        );
        let mut bytes = Vec::new();
        match types[0] {
            Type::INT2 => bytes.extend_from_slice(&bound.parse::<i16>().unwrap().to_be_bytes()),
            Type::INT4 => bytes.extend_from_slice(&bound.parse::<i32>().unwrap().to_be_bytes()),
            _ => bytes.extend_from_slice(&bound.parse::<i64>().unwrap().to_be_bytes()),
        }
        let answer = wire_answer(
            &conn
                .round_trip(&[parse(sql, types), bind_bytes(&[&bytes], 1), execute()])
                .await,
        );
        assert_pg_error(
            &answer,
            code,
            message,
            &format!("{sql} ({bound}, binary): {}", show(&answer)),
        );
    }
    // What PostgreSQL answers, it answers.
    for (types, bound, sql, expected) in [
        (&[][..], None, "SELECT 1 + 1", "2"),
        (&[][..], None, "SELECT 32767 + 1", "32768"),
        (&[][..], None, "SELECT 2147483648 + 1", "2147483649"),
        (&[][..], None, "SELECT 1 + 1.5", "2.5"),
        (&[][..], None, "SELECT 1 + NULL", "\0"),
        (&[Type::INT2][..], Some("32767"), "SELECT $1 + 1", "32768"),
        (&[Type::INT4][..], Some("1"), "SELECT $1 + 1", "2"),
        (&[Type::INT4][..], Some("1"), "SELECT $1", "1"),
        (
            &[Type::INT8][..],
            Some("-9223372036854775808"),
            "SELECT $1",
            "-9223372036854775808",
        ),
    ] {
        // A statement without parameters binds none.
        let params: Vec<Option<&str>> = if types.is_empty() {
            Vec::new()
        } else {
            vec![bound]
        };
        let answer = ask!(conn, parse(sql, types), bind(&params, &[]), execute());
        assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
        if expected == "\0" {
            assert_eq!(answer.rows, vec![vec![None]], "{sql}");
        } else {
            assert_eq!(answer.rows, vec![vec![Some(expected.to_string())]], "{sql}");
        }
    }
}

/// 9b: a float-typed parameter is read by its input function at Bind, as an
/// integer one is — `1e400` was Infinity and deleted the Infinity row,
/// `' 1.5 '` never matched, `'x'` compared as 0 rows.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_float_typed_parameter_is_read_by_its_input_function_at_bind() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let f = unique("f1");
    let seed = format!(
        "INSERT INTO {f} VALUES (1,1,1.5,1.5),(2,2,'Infinity'::float8,2),(3,3,'NaN'::float8,3),(4,4,-1,4)"
    );
    client
        .batch_execute(&format!(
            "CREATE TABLE {f} (id INT PRIMARY KEY, i INT, d DOUBLE PRECISION, r REAL); {seed}"
        ))
        .await
        .expect("table");
    let mut conn = RawConn::connect(&server).await;
    for (types, bound, sql, code, message) in [
        (
            &[Type::FLOAT8][..],
            Some("1e400"),
            format!("DELETE FROM {f} WHERE d = $1"),
            "22003",
            "\"1e400\" is out of range for type double precision",
        ),
        (
            &[Type::FLOAT8][..],
            Some("1e-400"),
            format!("DELETE FROM {f} WHERE d > $1"),
            "22003",
            "\"1e-400\" is out of range for type double precision",
        ),
        (
            &[Type::FLOAT8][..],
            Some("x"),
            format!("SELECT id FROM {f} WHERE d = $1"),
            "22P02",
            "invalid input syntax for type double precision: \"x\"",
        ),
        (
            &[Type::FLOAT8][..],
            Some(""),
            format!("SELECT id FROM {f} WHERE d = $1"),
            "22P02",
            "invalid input syntax for type double precision: \"\"",
        ),
        (
            &[Type::FLOAT4][..],
            Some("1e50"),
            format!("SELECT id FROM {f} WHERE r = $1"),
            "22003",
            "\"1e50\" is out of range for type real",
        ),
        (
            &[Type::FLOAT4][..],
            Some("1e-50"),
            format!("SELECT id FROM {f} WHERE r = $1"),
            "22003",
            "\"1e-50\" is out of range for type real",
        ),
        (
            &[Type::FLOAT4][..],
            Some("1e-46"),
            format!("SELECT id FROM {f} WHERE r = $1"),
            "22003",
            "\"1e-46\" is out of range for type real",
        ),
        (
            &[Type::FLOAT8][..],
            Some("1e400"),
            "SELECT $1".to_string(),
            "22003",
            "\"1e400\" is out of range for type double precision",
        ),
        (
            &[Type::FLOAT8][..],
            Some("x"),
            "SELECT $1".to_string(),
            "22P02",
            "invalid input syntax for type double precision: \"x\"",
        ),
        (
            &[Type::FLOAT8][..],
            Some("1_0"),
            format!("SELECT id FROM {f} WHERE d = $1"),
            "22P02",
            "invalid input syntax for type double precision: \"1_0\"",
        ),
    ] {
        assert_bound_refused(&mut conn, &sql, types, &[bound], code, message).await;
        // The refusal comes at Bind, before any Execute.
        let bound_only = conn
            .round_trip(&[parse(&sql, types), bind(&[bound], &[])])
            .await;
        assert_eq!(
            first_error(&bound_only),
            Some((code.to_string(), message.to_string())),
            "{sql} ({bound:?}) at Bind"
        );
        let (_, rows) = simple_answer(&client, &format!("SELECT count(*) FROM {f}")).await;
        assert_eq!(rows, vec![vec![Some("4".to_string())]], "{sql}");
    }
    // The input function's accepted spellings match as PostgreSQL's do.
    for (types, bound, sql, expected) in [
        (
            &[Type::FLOAT8][..],
            Some(" 1.5 "),
            format!("SELECT id FROM {f} WHERE d = $1"),
            vec![1],
        ),
        (
            &[Type::FLOAT8][..],
            Some("  1.5  "),
            format!("SELECT id FROM {f} WHERE d = $1"),
            vec![1],
        ),
        (
            &[Type::FLOAT8][..],
            Some("+1.5"),
            format!("SELECT id FROM {f} WHERE d = $1"),
            vec![1],
        ),
        (
            &[Type::FLOAT8][..],
            Some("Infinity"),
            format!("SELECT id FROM {f} WHERE d = $1"),
            vec![2],
        ),
        (
            &[Type::FLOAT8][..],
            Some("-inf"),
            format!("SELECT id FROM {f} WHERE d = $1"),
            vec![],
        ),
        (
            &[Type::FLOAT8][..],
            Some("NaN"),
            format!("SELECT id FROM {f} WHERE d = $1"),
            vec![3],
        ),
        (
            &[Type::FLOAT8][..],
            Some("nan"),
            format!("SELECT id FROM {f} WHERE d = $1"),
            vec![3],
        ),
        (
            &[Type::FLOAT8][..],
            Some("1e-323"),
            format!("SELECT id FROM {f} WHERE d = $1"),
            vec![],
        ),
        (
            &[Type::FLOAT4][..],
            Some("1e-45"),
            format!("SELECT id FROM {f} WHERE r = $1"),
            vec![],
        ),
        (
            &[Type::FLOAT4][..],
            Some("3.4e38"),
            format!("SELECT id FROM {f} WHERE r = $1"),
            vec![],
        ),
        (
            &[Type::FLOAT8][..],
            Some("0x10"),
            format!("SELECT id FROM {f} WHERE d = $1"),
            vec![],
        ),
        (
            &[Type::FLOAT8][..],
            Some("1.5"),
            format!("SELECT id FROM {f} WHERE i = $1"),
            vec![],
        ),
    ] {
        assert_bound_ids(&mut conn, &sql, types, &[bound], &expected).await;
    }
    // Binary: an infinity sent as bits is a value, as PostgreSQL reads it.
    let sql = format!("SELECT id FROM {f} WHERE d = $1");
    let answer = wire_answer(
        &conn
            .round_trip(&[
                parse(&sql, &[Type::FLOAT8]),
                bind_bytes(&[&f64::INFINITY.to_be_bytes()], 1),
                execute(),
            ])
            .await,
    );
    assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
    assert_eq!(answered_ids(&sql, &answer.rows), vec![2], "{sql}");
    let sql = format!("DELETE FROM {f} WHERE d > $1");
    let answer = ask!(
        conn,
        parse(&sql, &[Type::FLOAT8]),
        bind(&[Some("1.5")], &[]),
        execute()
    );
    assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
    assert_eq!(answer.tags, vec!["DELETE 2".to_string()], "{sql}");
}

/// 9d: Describe reports the aggregate columns Execute streams. `sum(id)` was
/// described with no column — a driver decoding by Describe cannot read the
/// row. PostgreSQL 19: `sum(int4)` is int8, `max`/`min` the argument's type,
/// `avg(int4)` numeric, `count` int8, `sum(bigint)` numeric, `sum(float8)`
/// float8.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn describe_reports_the_aggregate_columns_execute_streams() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let w = unique("w");
    let q = unique("q7");
    let f = unique("f1");
    let d = unique("d1");
    client
        .batch_execute(&format!(
            "CREATE TABLE {w} (id INT PRIMARY KEY, i INT, t TEXT); \
             INSERT INTO {w} VALUES (1,1,'a'),(2,2,'b'),(3,3,'c'),(4,4,'d'),(5,5,'e'); \
             CREATE TABLE {q} (id INT PRIMARY KEY, b BIGINT); INSERT INTO {q} VALUES (1,1),(2,2),(3,3); \
             CREATE TABLE {f} (id INT PRIMARY KEY, d DOUBLE PRECISION); INSERT INTO {f} VALUES (1, 1.5); \
             CREATE TABLE {d} (id INT PRIMARY KEY, dt DATE); INSERT INTO {d} VALUES (1, '2026-01-01')"
        ))
        .await
        .expect("tables");
    let mut conn = RawConn::connect(&server).await;
    let col = |name: &str, oid: i32| (name.to_string(), oid, 0i16);
    for (sql, shape, rows) in [
        (
            format!("SELECT sum(id) FROM {w}"),
            vec![col("sum", 20)],
            vec![vec![Some("15".to_string())]],
        ),
        (
            format!("SELECT max(id) FROM {w}"),
            vec![col("max", 23)],
            vec![vec![Some("5".to_string())]],
        ),
        (
            format!("SELECT min(id) FROM {w}"),
            vec![col("min", 23)],
            vec![vec![Some("1".to_string())]],
        ),
        // The engine's result types, which is what Execute streams: `avg` is
        // a double precision here (PostgreSQL: numeric), `sum(bigint)` an
        // int8 (PostgreSQL: numeric).
        (
            format!("SELECT avg(id) FROM {w}"),
            vec![col("avg", 701)],
            vec![vec![Some("3".to_string())]],
        ),
        (
            format!("SELECT count(*) FROM {w}"),
            vec![col("count", 20)],
            vec![vec![Some("5".to_string())]],
        ),
        (
            format!("SELECT sum(id), count(*) FROM {w}"),
            vec![col("sum", 20), col("count", 20)],
            vec![vec![Some("15".to_string()), Some("5".to_string())]],
        ),
        (
            format!("SELECT sum(id) AS s FROM {w}"),
            vec![col("s", 20)],
            vec![vec![Some("15".to_string())]],
        ),
        (
            format!("SELECT SUM(id) FROM {w}"),
            vec![col("sum", 20)],
            vec![vec![Some("15".to_string())]],
        ),
        (
            format!("SELECT max(t) FROM {w}"),
            vec![col("max", 25)],
            vec![vec![Some("e".to_string())]],
        ),
        (
            format!("SELECT sum(b) FROM {q}"),
            vec![col("sum", 20)],
            vec![vec![Some("6".to_string())]],
        ),
        (
            format!("SELECT max(b) FROM {q}"),
            vec![col("max", 20)],
            vec![vec![Some("3".to_string())]],
        ),
        (
            format!("SELECT sum(d) FROM {f}"),
            vec![col("sum", 701)],
            vec![vec![Some("1.5".to_string())]],
        ),
        (
            format!("SELECT max(dt) FROM {d}"),
            vec![col("max", 1082)],
            vec![vec![Some("2026-01-01".to_string())]],
        ),
        (
            format!("SELECT max(id) FROM {w} WHERE id > 100"),
            vec![col("max", 23)],
            vec![vec![None]],
        ),
        (
            format!("SELECT sum(id) FROM {w} LIMIT 1"),
            vec![col("sum", 20)],
            vec![vec![Some("15".to_string())]],
        ),
    ] {
        // Describe(statement) at Parse, Describe(portal) at Bind: both name
        // the column Execute sends.
        let answer = ask!(conn, parse(&sql, &[]), describe(b'S'));
        assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
        assert_eq!(
            answer.shapes,
            vec![shape.clone()],
            "{sql} (Describe statement): {:?}",
            answer.shapes
        );
        let answer = ask!(
            conn,
            parse(&sql, &[]),
            bind(&[], &[]),
            describe(b'P'),
            execute()
        );
        assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
        assert_eq!(
            answer.shapes,
            // Describe(portal) names the column and Execute, having been
            // described, sends no RowDescription of its own.
            vec![shape],
            "{sql} (Describe portal): {:?}",
            answer.shapes
        );
        assert_eq!(answer.rows, rows.clone(), "{sql}");
    }
    // A grouped aggregate: the grouping column and the aggregate.
    let sql = format!("SELECT t, sum(id) FROM {w} GROUP BY t ORDER BY t");
    let answer = ask!(conn, parse(&sql, &[]), describe(b'S'));
    assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
    assert_eq!(
        answer.shapes,
        vec![vec![col("t", 25), col("sum", 20)]],
        "{sql}: {:?}",
        answer.shapes
    );
    // With a parameter: the statement is described before Bind.
    let sql = format!("SELECT sum(id) FROM {w} WHERE id > $1");
    let answer = ask!(conn, parse(&sql, &[Type::INT4]), describe(b'S'));
    assert_eq!(answer.error, None, "{sql}: {}", show(&answer));
    assert_eq!(
        answer.shapes,
        vec![vec![col("sum", 20)]],
        "{sql}: {:?}",
        answer.shapes
    );
    let answer = ask!(
        conn,
        parse(&sql, &[Type::INT4]),
        bind(&[Some("3")], &[]),
        execute()
    );
    assert_eq!(
        answer.rows,
        vec![vec![Some("9".to_string())]],
        "{sql}: {:?}",
        answer.rows
    );
    // tokio-postgres decodes by Describe's types.
    let row = client
        .query_one(
            &format!("SELECT sum(id), max(id), min(id), avg(id) FROM {w}"),
            &[],
        )
        .await
        .expect("aggregates through a driver");
    assert_eq!(row.get::<_, i64>(0), 15);
    assert_eq!(row.get::<_, i32>(1), 5);
    assert_eq!(row.get::<_, i32>(2), 1);
    assert_eq!(row.try_get::<_, i64>(0).unwrap(), 15);
    // Binary result format: the column's type encodes its cell.
    let sql = format!("SELECT sum(id) FROM {w}");
    let messages = conn
        .round_trip(&[parse(&sql, &[]), bind(&[], &[1]), describe(b'P'), execute()])
        .await;
    assert_eq!(first_error(&messages), None, "{messages:?}");
    assert_eq!(
        row_descriptions(&messages),
        vec![vec![("sum".to_string(), 20, 1)]],
        "{messages:?}"
    );
    assert_eq!(
        data_rows(&messages),
        vec![vec![Some(15i64.to_be_bytes().to_vec())]],
        "{messages:?}"
    );
}

/// The rows a table holds, every column as text, ordered by the first.
async fn all_rows(client: &tokio_postgres::Client, table: &str) -> Vec<Vec<Option<String>>> {
    let (_, mut rows) = simple_answer(client, &format!("SELECT * FROM {table}")).await;
    rows.sort();
    rows
}

/// Second review of the #2738 fix, findings 1 to 4 and 9. Every accepted
/// answer is PostgreSQL 19.0's. A TIMESTAMP ignores a written zone where a
/// TIMESTAMPTZ applies it, in a write and in a WHERE alike; a literal finer
/// than the stored milliseconds equals no row; and a spelling this server
/// does not read is refused, never read as another date.
#[tokio::test]
async fn date_and_time_text_reads_one_way_in_writes_and_predicates() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    client
        .batch_execute(
            "CREATE TABLE tm_t (id INT PRIMARY KEY, ts TIMESTAMP, tz TIMESTAMPTZ, d DATE, tm TIME)",
        )
        .await
        .expect("create");
    let written = "2026-01-15 10:00:00+05";
    let at_ten = Some("2026-01-15 10:00:00".to_string());
    let at_five = Some("2026-01-15 05:00:00".to_string());
    let zoned = |stamp: &Option<String>| stamp.as_ref().map(|stamp| format!("{stamp}+00"));
    for (value, ts, tz) in [
        (format!("'{written}'"), &at_ten, &at_five),
        (format!("TIMESTAMP '{written}'"), &at_ten, &at_ten),
        (format!("TIMESTAMPTZ '{written}'"), &at_five, &at_five),
        (format!("'{written}'::timestamptz"), &at_five, &at_five),
        (format!("'{written}'::timestamp"), &at_ten, &at_ten),
    ] {
        for write in [
            format!("INSERT INTO tm_t (id, ts, tz) VALUES (1, {value}, {value})"),
            format!("UPDATE tm_t SET ts = {value}, tz = {value} WHERE id = 1"),
        ] {
            let answer = simple(&client, &write).await;
            assert_eq!(answer.error, None, "{write}: {}", show(&answer));
            assert_eq!(
                all_rows(&client, "tm_t").await,
                vec![vec![
                    Some("1".to_string()),
                    ts.clone(),
                    zoned(tz),
                    None,
                    None
                ]],
                "{write}"
            );
        }
        client
            .batch_execute("DELETE FROM tm_t WHERE id > 0")
            .await
            .expect("clear");
    }
    for (parameter, ts, tz) in [
        (Type::TIMESTAMP, &at_ten, &at_ten),
        (Type::TIMESTAMPTZ, &at_five, &at_five),
    ] {
        for (id, column, expected) in [(1, "ts", ts.clone()), (2, "tz", zoned(tz))] {
            let sql = format!("INSERT INTO tm_t (id, {column}) VALUES ({id}, $1)");
            let answer = typed_query(&mut conn, &sql, &[parameter.clone()], &[Some(written)]).await;
            assert_eq!(answer.error, None, "{sql} [{parameter}]: {}", show(&answer));
            let (_, rows) = simple_answer(
                &client,
                &format!("SELECT {column} FROM tm_t WHERE id = {id}"),
            )
            .await;
            assert_eq!(rows, vec![vec![expected]], "{sql} [{parameter}]");
        }
        client
            .batch_execute("DELETE FROM tm_t WHERE id > 0")
            .await
            .expect("clear");
    }

    let seed = "INSERT INTO tm_t (id, ts, tz, d, tm) VALUES \
        (1, '2026-01-15 10:00:00.123', '2026-01-15 10:00:00.123+00', '2026-01-15', '10:00'), \
        (2, '2026-01-15 05:00:00', '2026-01-15 05:00:00+00', '2026-01-16 08:00:00', '23:00')";
    client.batch_execute(seed).await.expect("seed");
    assert_eq!(
        all_rows(&client, "tm_t").await[1][3],
        Some("2026-01-16".to_string()),
        "a date column drops the time it is given"
    );
    for (predicate, expected) in [
        ("ts = '2026-01-15 05:00:00+05'", vec![2]),
        ("ts <> '2026-01-15 05:00:00+05'", vec![1]),
        ("ts = TIMESTAMPTZ '2026-01-15 10:00:00+05'", vec![2]),
        ("tz = '2026-01-15 10:00:00+05'", vec![2]),
        ("tz = TIMESTAMP '2026-01-15 05:00:00+05'", vec![2]),
        ("ts = '2026-01-15 10:00:00.123'", vec![1]),
        ("ts = '2026-01-15 10:00:00.123456'", vec![]),
        ("ts <> '2026-01-15 10:00:00.123456'", vec![1, 2]),
        ("ts >= '2026-01-15 10:00:00.123456'", vec![]),
        ("ts < '2026-01-15 10:00:00.123456'", vec![1, 2]),
        ("ts IN ('2026-01-15 10:00:00.1230004')", vec![1]),
        ("d < '2026-1-16'", vec![1]),
        ("tm = '10:00:00'", vec![1]),
        ("tm > '10:00:00.0005'", vec![2]),
        ("tm BETWEEN '09:00' AND '11:00'", vec![1]),
    ] {
        assert_matching_ids(&client, "tm_t", predicate, &expected).await;
        let delete = format!("DELETE FROM tm_t WHERE {predicate}");
        let answer = simple(&client, &delete).await;
        assert_eq!(answer.error, None, "{delete}: {}", show(&answer));
        let sql = "SELECT id FROM tm_t";
        let (_, rows) = simple_answer(&client, sql).await;
        let left = answered_ids(sql, &rows);
        let kept: Vec<i64> = (1..=2).filter(|id| !expected.contains(id)).collect();
        assert_eq!(left, kept, "{delete}");
        reseed(&client, "tm_t", seed).await;
    }

    let unread = |text: &str| {
        format!(
            "date/time text \"{text}\" is not supported; \
             write YYYY-MM-DD, HH:MM:SS or YYYY-MM-DD HH:MM:SS[+HH:MM]"
        )
    };
    let before = all_rows(&client, "tm_t").await;
    for (column, text, code, message) in [
        ("d", "26-01-15", "0A000", unread("26-01-15")),
        ("d", "1-1-1", "0A000", unread("1-1-1")),
        ("d", "-2026-01-15", "0A000", unread("-2026-01-15")),
        ("d", "+2026-01-15", "0A000", unread("+2026-01-15")),
        ("d", "20260115", "0A000", unread("20260115")),
        ("d", "today", "0A000", unread("today")),
        ("ts", "infinity", "0A000", unread("infinity")),
        (
            "d",
            "0000-01-01",
            "22008",
            "date/time field value out of range: \"0000-01-01\"".to_string(),
        ),
        (
            "ts",
            "2026-01-15 24:00:01",
            "22008",
            "date/time field value out of range: \"2026-01-15 24:00:01\"".to_string(),
        ),
        (
            "tm",
            "25:00",
            "22008",
            "date/time field value out of range: \"25:00\"".to_string(),
        ),
        (
            "tz",
            "soon",
            "22007",
            "invalid input syntax for type timestamp with time zone: \"soon\"".to_string(),
        ),
    ] {
        for sql in [
            format!("SELECT id FROM tm_t WHERE {column} > '{text}'"),
            format!("DELETE FROM tm_t WHERE {column} > '{text}'"),
            format!("DELETE FROM tm_t WHERE {column} <> '{text}'"),
            format!("UPDATE tm_t SET {column} = '{text}' WHERE id = 1"),
        ] {
            assert_simple_refused(&client, &sql, code, &message).await;
        }
        assert_eq!(all_rows(&client, "tm_t").await, before, "{column} {text}");
    }
    // PostgreSQL stores 24:00:00; an Arrow or Parquet time cannot hold it.
    for time in ["24:00:00", "23:59:60"] {
        for sql in [
            format!("INSERT INTO tm_t (id, tm) VALUES (3, '{time}')"),
            format!("UPDATE tm_t SET tm = '{time}' WHERE id = 1"),
        ] {
            let message = "storing the time 24:00:00 is not supported";
            assert_simple_refused(&client, &sql, "0A000", message).await;
        }
        assert_eq!(all_rows(&client, "tm_t").await, before, "{time}");
    }
}

/// A UUID is one value in every spelling to the relational engine as well: an
/// aggregate, a join, and the expressions of `ON CONFLICT DO UPDATE`. Every
/// answer is PostgreSQL 19.0's.
#[tokio::test]
async fn a_uuid_spelling_is_one_value_to_aggregates_joins_and_upserts() {
    const U: &str = "'A0EEBC99-9C0B-4EF8-BB6D-6BB9BD380A11'";
    const CANONICAL: &str = "a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11";
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    client
        .batch_execute(&format!(
            "CREATE TABLE ucap (id INT PRIMARY KEY, u UUID, x INT); \
             CREATE TABLE uref (u UUID PRIMARY KEY, y INT); \
             INSERT INTO ucap VALUES (1, {U}, 7), \
             (2, 'b0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11', 8), (3, NULL, 9); \
             INSERT INTO uref VALUES ({U}, 70)"
        ))
        .await
        .expect("seed");
    for (sql, expected) in [
        (format!("SELECT count(*) FROM ucap WHERE u = {U}"), "1"),
        (format!("SELECT count(*) FROM ucap WHERE u <> {U}"), "1"),
        (format!("SELECT count(*) FROM ucap WHERE u IN ({U})"), "1"),
        (
            format!("SELECT count(*) FROM ucap WHERE u NOT IN ({U})"),
            "1",
        ),
        (
            format!("SELECT count(*) FROM ucap WHERE u BETWEEN {U} AND {U}"),
            "1",
        ),
        (format!("SELECT max(id) FROM ucap WHERE u = {U}"), "1"),
        (format!("SELECT sum(y) FROM uref WHERE u = {U}"), "70"),
        (
            format!("SELECT u, count(*) FROM ucap GROUP BY u HAVING u = {U}"),
            CANONICAL,
        ),
        (
            format!("SELECT b.y FROM ucap a JOIN uref b ON a.u = b.u WHERE a.u = {U}"),
            "70",
        ),
        (
            format!("SELECT sum(CASE u WHEN {U} THEN 1 ELSE 0 END) FROM ucap"),
            "1",
        ),
    ] {
        let (_, rows) = simple_answer(&client, &sql).await;
        let first: Vec<_> = rows.iter().map(|row| row[0].as_deref()).collect();
        assert_eq!(first, [Some(expected)], "{sql}");
    }
    for (assignments, condition, x) in [
        ("x = 50".to_string(), format!("ucap.u = {U}"), "50"),
        (
            format!("x = CASE WHEN ucap.u IN ({U}) THEN 51 ELSE 0 END, u = {U}"),
            "true".to_string(),
            "51",
        ),
        ("x = 52".to_string(), format!("ucap.u <> {U}"), "51"),
    ] {
        let upsert = format!(
            "INSERT INTO ucap VALUES (1, NULL, 0) \
             ON CONFLICT (id) DO UPDATE SET {assignments} WHERE {condition}"
        );
        client.batch_execute(&upsert).await.expect(&upsert);
        let (_, rows) = simple_answer(&client, "SELECT u, x FROM ucap WHERE id = 1").await;
        let expected = vec![Some(CANONICAL.to_string()), Some(x.to_string())];
        assert_eq!(rows, vec![expected], "{upsert}");
    }
    let invalid = "INSERT INTO ucap VALUES (1, NULL, 0) \
                   ON CONFLICT (id) DO UPDATE SET x = 53 WHERE ucap.u <> 'nope'";
    let message = "invalid input syntax for type uuid: \"nope\"";
    assert_simple_refused(&client, invalid, "22P02", message).await;
}

/// A UUID keeps its type outside a WHERE, where PostgreSQL has it: a parameter
/// declared one in the ON of a join, in a HAVING and in a derived table; a
/// quoted text that a set operation over another one has read. GREATEST over
/// texts is a text, which a UUID column refuses, whatever the row holds.
#[tokio::test]
async fn a_uuid_has_its_type_in_joins_set_operations_and_assignments() {
    const LOWER: &str = "a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11";
    const UPPER: &str = "A0EEBC99-9C0B-4EF8-BB6D-6BB9BD380A11";
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    client
        .batch_execute(&format!(
            "CREATE TABLE ukind (id INT PRIMARY KEY, u UUID, s TEXT); \
             INSERT INTO ukind VALUES (1, '{UPPER}', '{LOWER}'), (2, NULL, 'b')"
        ))
        .await
        .expect("seed");
    let mut conn = RawConn::connect(&server).await;
    for (sql, expected) in [
        (
            "SELECT a.id FROM ukind a JOIN ukind b ON a.id = b.id AND COALESCE($1, $1) = b.u",
            "1",
        ),
        (
            "SELECT u FROM ukind GROUP BY u HAVING u = COALESCE($1, $1)",
            LOWER,
        ),
        (
            "SELECT q.id FROM (SELECT id, $1 AS k FROM ukind) q \
             JOIN ukind b ON q.k = b.u AND q.id = b.id",
            "1",
        ),
    ] {
        let answer = typed_query(&mut conn, sql, &[Type::UUID], &[Some(UPPER)]).await;
        assert!(answer.error.is_none(), "{sql}: {}", show(&answer));
        assert_eq!(answer.rows, [[Some(expected.to_string())]], "{sql}");
    }
    let nested = format!(
        "SELECT count(*) FROM (SELECT '{UPPER}' AS x FROM ukind WHERE id = 1 \
         UNION ALL SELECT u FROM ukind UNION ALL SELECT NULL FROM ukind) q WHERE x = '{LOWER}'"
    );
    let (_, rows) = simple_answer(&client, &nested).await;
    assert_eq!(rows, [[Some("2".to_string())]], "{nested}");
    for value in [
        "GREATEST(ukind.s, '4')",
        "LEAST(ukind.s, EXCLUDED.s)",
        "GREATEST(lower(ukind.s), '4')",
        "COALESCE(GREATEST(ukind.s, '4'), '4')",
    ] {
        let upsert =
            format!("INSERT INTO ukind (id) VALUES (1) ON CONFLICT (id) DO UPDATE SET u = {value}");
        let message = "column \"u\" is of type uuid but expression is of type text";
        assert_simple_refused(&client, &upsert, "42804", message).await;
    }
}

/// A vector search filters a table's rows as every other SELECT of it does. Its
/// WHERE used to compare the literal's text, so a UUID in capitals, a date and
/// a NUMERIC found nothing, and `<>` found every row.
#[tokio::test]
async fn a_vector_search_filters_a_table_by_value() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    client
        .batch_execute(
            "CREATE TABLE near_t (id TEXT PRIMARY KEY, u UUID, d DATE, n NUMERIC(10,2), i INT, \
             s TEXT, payload JSONB, emb vector(3))",
        )
        .await
        .expect("create");
    for row in [
        "('a', 'A0EEBC99-9C0B-4EF8-BB6D-6BB9BD380A11', '2026-01-01', 1.5, 1, 'x', '{\"k\":\"p\"}', '[1,2,3]')",
        "('b', NULL, NULL, NULL, NULL, NULL, '{\"k\":\"q\"}', '[0,1,0]')",
    ] {
        let insert = format!("INSERT INTO near_t (id, u, d, n, i, s, payload, emb) VALUES {row}");
        client.batch_execute(&insert).await.expect("seed");
    }
    let near = |predicate: &str| {
        format!("SELECT id FROM near_t WHERE {predicate} ORDER BY emb <-> '[1,2,3]' LIMIT 5")
    };
    for (predicate, expected) in [
        ("u = 'A0EEBC99-9C0B-4EF8-BB6D-6BB9BD380A11'", vec!["a"]),
        (
            "u = '{a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11}'::uuid",
            vec!["a"],
        ),
        ("u <> 'A0EEBC99-9C0B-4EF8-BB6D-6BB9BD380A11'", vec![]),
        ("d = '2026-01-01'", vec!["a"]),
        ("d > '2025-12-31' AND i = 1", vec!["a"]),
        ("d <> '2026-01-01'", vec![]),
        ("n = 1.5", vec!["a"]),
        ("n < 1.5 OR s = 'x'", vec!["a"]),
        ("s = 'xy'::varchar(1)", vec!["a"]),
        ("payload->>'k' = 'q'", vec!["b"]),
        ("payload->>'k' = 'p' AND s = 'x'", vec!["a"]),
        // Beside a path, a column is still read by its type.
        ("payload->>'k' = 'p' AND d = '2026-01-01'", vec!["a"]),
        (
            "payload->>'k' = 'p' AND u = 'A0EEBC99-9C0B-4EF8-BB6D-6BB9BD380A11'",
            vec!["a"],
        ),
        ("n > 1 AND payload->>'k' = 'p'", vec!["a"]),
        ("payload->>'k' = 'p' AND i = '1'", vec!["a"]),
        ("payload->>'k' = 'p' AND i <> '1'", vec![]),
        ("payload->>'k' = 'p' AND s = 'xy'::varchar(1)", vec!["a"]),
        (
            "payload->>'k' = 'q' OR (d = '2026-01-01' AND i = 2)",
            vec!["b"],
        ),
        ("(i) = 1", vec!["a"]),
        ("s = E'\\x78'", vec!["a"]),
    ] {
        let expected: Vec<_> = expected
            .iter()
            .map(|id| vec![Some(id.to_string())])
            .collect();
        let (_, rows) = simple_answer(&client, &near(predicate)).await;
        assert_eq!(rows, expected, "{predicate}");
        if !predicate.contains("->>") {
            let plain = format!("SELECT id FROM near_t WHERE {predicate} ORDER BY id");
            assert_eq!(simple_answer(&client, &plain).await.1, expected, "{plain}");
        }
    }
    for (predicate, code) in [
        ("u = 'nope'", "22P02"),
        ("s = 1", "42883"),
        ("payload->>'k' = 'p' AND i = 'x'", "22P02"),
        ("payload->>'k' = 'p' AND zz = 1", "42703"),
        ("zz = 1", "42703"),
    ] {
        let (found, message) = simple_error(&client, &near(predicate)).await;
        assert_eq!(found, code, "{predicate}: {message}");
    }
}

/// Second review, findings 5 and 8: a UUID is one value in every spelling
/// PostgreSQL reads — stored, printed, keyed and compared by it — and text
/// that is no UUID is neither stored nor compared.
#[tokio::test]
async fn a_uuid_is_one_value_in_every_spelling() {
    const CANONICAL: &str = "a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11";
    const UPPER: &str = "A0EEBC99-9C0B-4EF8-BB6D-6BB9BD380A11";
    const BRACED: &str = "{a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11}";
    const PLAIN: &str = "a0eebc999c0b4ef8bb6d6bb9bd380a11";
    const OTHER: &str = "b0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11";
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    client
        .batch_execute(
            "CREATE TABLE uk_t (u UUID PRIMARY KEY, v INT); \
             CREATE TABLE uu_t (id INT PRIMARY KEY, u UUID)",
        )
        .await
        .expect("create");
    let row = |key: &str, value: &str| vec![Some(key.to_string()), Some(value.to_string())];
    client
        .batch_execute(&format!(
            "INSERT INTO uk_t VALUES ('{UPPER}', 1); INSERT INTO uk_t VALUES ('{OTHER}', 2)"
        ))
        .await
        .expect("seed");
    let mut value = 1;
    for spelling in [CANONICAL, UPPER, BRACED, PLAIN] {
        let duplicate = format!("INSERT INTO uk_t VALUES ('{spelling}', 9)");
        assert_eq!(
            simple_error(&client, &duplicate).await.0,
            "23505",
            "{duplicate}"
        );
        for predicate in [
            format!("u = '{spelling}'"),
            format!("u IN ('{spelling}')"),
            format!("u <= '{spelling}'"),
        ] {
            value += 10;
            let update = format!("UPDATE uk_t SET v = {value} WHERE {predicate}");
            let answer = simple(&client, &update).await;
            assert_eq!(answer.error, None, "{update}: {}", show(&answer));
            assert_eq!(
                all_rows(&client, "uk_t").await,
                vec![row(CANONICAL, &value.to_string()), row(OTHER, "2")],
                "{update}"
            );
            let (_, rows) =
                simple_answer(&client, &format!("SELECT u FROM uk_t WHERE {predicate}")).await;
            assert_eq!(rows, vec![vec![Some(CANONICAL.to_string())]], "{predicate}");
        }
    }
    value += 10;
    let upsert =
        format!("INSERT INTO uk_t VALUES ('{PLAIN}', 0) ON CONFLICT (u) DO UPDATE SET v = {value}");
    client.batch_execute(&upsert).await.expect("upsert");
    let held = vec![row(CANONICAL, &value.to_string()), row(OTHER, "2")];
    assert_eq!(all_rows(&client, "uk_t").await, held);
    for text in [
        "nope",
        " a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11",
        "urn:uuid:a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11",
    ] {
        let message = format!("invalid input syntax for type uuid: \"{text}\"");
        for sql in [
            format!("DELETE FROM uk_t WHERE u <> '{text}'"),
            format!("DELETE FROM uk_t WHERE u = '{text}'"),
            format!("SELECT v FROM uk_t WHERE u > '{text}'"),
            format!("INSERT INTO uk_t VALUES ('{text}', 3)"),
        ] {
            assert_simple_refused(&client, &sql, "22P02", &message).await;
        }
        assert_eq!(all_rows(&client, "uk_t").await, held, "{text}");
    }
    // Stored in a text column it is that text too, however it is written, so a
    // condition with the same expression finds it.
    client
        .batch_execute("CREATE TABLE us_t (id INT PRIMARY KEY, s TEXT)")
        .await
        .expect("create");
    for (id, value) in [
        (1, format!("'{UPPER}'::uuid::text")),
        (2, format!("'{UPPER}'::uuid")),
        (3, format!("UUID '{BRACED}'")),
        (4, "''".to_string()),
    ] {
        let insert = format!("INSERT INTO us_t VALUES ({id}, {value})");
        client.batch_execute(&insert).await.expect("insert");
    }
    client
        .batch_execute(&format!(
            "UPDATE us_t SET s = '{UPPER}'::uuid::text WHERE id = 4"
        ))
        .await
        .expect("update");
    let kept: Vec<_> = (1..=4).map(|id| row(&id.to_string(), CANONICAL)).collect();
    assert_eq!(all_rows(&client, "us_t").await, kept);
    client
        .batch_execute(&format!(
            "DELETE FROM us_t WHERE s <> '{UPPER}'::uuid::text"
        ))
        .await
        .expect("delete");
    assert_eq!(
        all_rows(&client, "us_t").await,
        kept,
        "no row has another text"
    );

    let delete = format!("DELETE FROM uk_t WHERE u = '{BRACED}'");
    client.batch_execute(&delete).await.expect("delete");
    assert_eq!(all_rows(&client, "uk_t").await, vec![row(OTHER, "2")]);

    client
        .batch_execute(&format!("INSERT INTO uu_t VALUES (1, '{UPPER}')"))
        .await
        .expect("seed");
    for indexed in [false, true] {
        if indexed {
            client
                .batch_execute("CREATE INDEX uu_i ON uu_t (u)")
                .await
                .expect("index");
        }
        for predicate in [format!("u = '{BRACED}'"), format!("u IN ('{PLAIN}')")] {
            let update = format!("UPDATE uu_t SET u = '{UPPER}' WHERE {predicate}");
            let answer = simple(&client, &update).await;
            assert_eq!(answer.error, None, "{update}: {}", show(&answer));
            assert_matching_ids(&client, "uu_t", &predicate, &[1]).await;
        }
    }
    assert_eq!(all_rows(&client, "uu_t").await, vec![row("1", CANONICAL)]);
}

/// Second review, finding 6: a number no double holds is refused. Compared as
/// infinity, `f < 1e400` and `f <> 1e400` deleted every row.
#[tokio::test]
async fn a_float_literal_out_of_range_is_refused_in_a_where() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    client
        .batch_execute(
            "CREATE TABLE fr_t (id INT PRIMARY KEY, f DOUBLE PRECISION, r REAL); \
             INSERT INTO fr_t VALUES (1, 1.5, 1.5), (2, 'Infinity', 'Infinity')",
        )
        .await
        .expect("seed");
    for predicate in [
        "f < 1e400",
        "1e400 > f",
        "f <> 1e400",
        "f <> '1e400'",
        "f > 1e-400",
        "r < 1e400",
        "f IN (1e400)",
        "f NOT IN (1.5, 1e400)",
    ] {
        for sql in [
            format!("SELECT id FROM fr_t WHERE {predicate}"),
            format!("DELETE FROM fr_t WHERE {predicate}"),
        ] {
            assert_eq!(simple_error(&client, &sql).await.0, "22003", "{sql}");
        }
        assert_matching_ids(&client, "fr_t", "id >= 1 ORDER BY id", &[1, 2]).await;
    }
    for (predicate, expected) in [
        ("r < 1e50", vec![1]),
        ("f < 'Infinity'", vec![1]),
        ("f = ' 1.5 '", vec![1]),
        ("f > 1.5", vec![2]),
    ] {
        assert_matching_ids(&client, "fr_t", predicate, &expected).await;
    }
    for (predicate, type_name) in [("f <> 'x'", "double precision"), ("r <> 'x'", "real")] {
        assert_simple_refused(
            &client,
            &format!("DELETE FROM fr_t WHERE {predicate}"),
            "22P02",
            &format!("invalid input syntax for type {type_name}: \"x\""),
        )
        .await;
    }
}

/// PostgreSQL 19.0's recorded answers to more than nineteen thousand predicates, writes
/// and constants, every column type against every spelling of its literals
/// (`scripts/pgwire_drivers/predicate_corpus.py` writes the fixture and says
/// how to read it). A SELECT, an UPDATE and a DELETE must touch the rows
/// PostgreSQL touches, an INSERT, an UPDATE and an upsert must store what it
/// stores, and an aggregate query must read the rows it reads.
/// A line may record two differences: a refusal, and a value stored where
/// PostgreSQL refuses its type. A refusal this server learns to answer turns
/// the test red until the fixture says so; a wrong value or a wrong row can
/// never be recorded.
///
/// Six tests, each with a sixth of the lines and its own server, so that no
/// one of them nears the time a test may take.
mod the_recorded_postgresql_answers_hold {
    #[tokio::test]
    async fn first_part() {
        super::replay_corpus(0).await;
    }

    #[tokio::test]
    async fn second_part() {
        super::replay_corpus(1).await;
    }

    #[tokio::test]
    async fn third_part() {
        super::replay_corpus(2).await;
    }

    #[tokio::test]
    async fn fourth_part() {
        super::replay_corpus(3).await;
    }

    #[tokio::test]
    async fn fifth_part() {
        super::replay_corpus(4).await;
    }

    #[tokio::test]
    async fn sixth_part() {
        super::replay_corpus(5).await;
    }
}

/// A vector search reads its WHERE as every other SELECT does: it answers each
/// recorded predicate a SELECT answers, with the same rows.
#[tokio::test]
async fn a_vector_search_finds_the_rows_of_the_recorded_predicates() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/pgwire_predicate_corpus.tsv"
    );
    let corpus = std::fs::read_to_string(path).expect("the fixture");
    let mut lines = corpus.lines();
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    for sql in lines.by_ref().take_while(|line| !line.is_empty()) {
        let sql = if sql.starts_with("CREATE") {
            sql.replacen(
                "(id INT PRIMARY KEY,",
                "(id INT PRIMARY KEY, emb vector(2),",
                1,
            )
        } else {
            sql.replacen("(id,", "(emb, id,", 1)
                .replacen("VALUES (", "VALUES ('[1,1]', ", 1)
        };
        client
            .batch_execute(&sql)
            .await
            .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
    }
    let (mut found, mut refused, mut wrong) = (0, 0, Vec::new());
    for line in lines {
        let fields: Vec<&str> = line.split('\t').collect();
        let ["where", _, predicate, "", postgresql, here] = fields[..] else {
            continue;
        };
        let sql =
            format!("SELECT id FROM corpus WHERE {predicate} ORDER BY emb <-> '[0,0]' LIMIT 50");
        let answer = simple(&client, &sql).await;
        if answer.error.is_some() && !(here.is_empty() && !postgresql.starts_with('!')) {
            refused += 1;
            continue;
        }
        let mut ids = answered_ids(&sql, &answer.rows);
        ids.sort_unstable();
        if answer.error.is_none() && listed(ids) == postgresql {
            found += 1;
        } else {
            wrong.push(format!(
                "{predicate}: PostgreSQL {postgresql}, {}",
                show(&answer)
            ));
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong[..wrong.len().min(40)].join("\n")
    );
    assert!(found > 4_000, "{found} found, {refused} refused");
}

/// A cast to VARCHAR(n) that cuts nothing answers from the table and from the
/// copy `ALTER TABLE … MATERIALIZE` published.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cast_to_varchar_n_answers_before_and_after_materialize() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    for sql in [
        "CREATE TABLE lines (id INT PRIMARY KEY, okey INT, qty INT, mode VARCHAR(10))",
        "INSERT INTO lines VALUES (1, 1, 5, 'MAIL'), (2, 1, 50, 'MAIL'), (3, 2, 7, 'SHIP'), (4, 12, 1, NULL)",
    ] {
        client
            .batch_execute(sql)
            .await
            .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
    }
    for published in [false, true] {
        if published {
            client
                .batch_execute("ALTER TABLE lines MATERIALIZE")
                .await
                .expect("materialize");
        }
        for (sql, expected) in [
            (
                "SELECT count(*) FROM lines WHERE mode::varchar(10) = 'MAIL'",
                "2",
            ),
            (
                "SELECT count(*) FROM lines WHERE CAST(mode AS VARCHAR(10)) IN ('MAIL', 'SHIP')",
                "3",
            ),
            (
                "SELECT count(*) FROM lines WHERE CAST(mode AS VARCHAR(4)) LIKE 'M%'",
                "2",
            ),
            (
                "SELECT count(*) FROM lines WHERE CAST(okey AS VARCHAR(16)) = '1'",
                "2",
            ),
            (
                "SELECT sum(qty) FROM lines WHERE mode::varchar(10) = 'MAIL'",
                "55",
            ),
            (
                "SELECT sum(CASE WHEN mode::varchar(4) = 'MAIL' THEN 1 ELSE 0 END) FROM lines",
                "2",
            ),
        ] {
            let (_, rows) = simple_answer(&client, sql).await;
            assert_eq!(
                rows,
                [[Some(expected.to_string())]],
                "{sql}, published: {published}"
            );
        }
    }
}

/// A parameter keeps its type over the copy `ALTER TABLE … MATERIALIZE` published,
/// which another engine reads: a timestamp's cast named the result columns
/// otherwise than Describe did (0A000), and that engine has no UUID (XX000).
/// The answers are PostgreSQL 19.0's.
#[tokio::test]
async fn a_typed_parameter_is_read_over_a_published_table() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    for sql in [
        "CREATE TABLE typed_pub (id INT PRIMARY KEY, i INT, t TEXT, d DATE, ts TIMESTAMP)",
        "INSERT INTO typed_pub VALUES (1, 1, 'a', '2026-01-15', '2026-01-15 10:00:00'), \
         (2, 5, 'b', '2026-01-16', '2026-01-16 00:00:00'), (3, 7, 'a', NULL, NULL)",
        "ALTER TABLE typed_pub MATERIALIZE",
    ] {
        client
            .batch_execute(sql)
            .await
            .unwrap_or_else(|e| panic!("{sql}: {e:?}"));
    }
    let mut conn = RawConn::connect(&server).await;
    const LOWER: &str = "a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11";
    const UPPER: &str = "A0EEBC99-9C0B-4EF8-BB6D-6BB9BD380A11";
    let at = "2026-01-16 00:00:00";
    let cases: &[(&str, Type, &[Option<&str>], &str)] = &[
        (
            "SELECT count(*) FROM typed_pub WHERE ts >= $1",
            Type::TIMESTAMP,
            &[Some(at)],
            "1",
        ),
        (
            "SELECT count(*) FROM typed_pub WHERE ts >= $1",
            Type::UNKNOWN,
            &[Some(at)],
            "1",
        ),
        (
            "SELECT count(*) FROM typed_pub WHERE ts = $1",
            Type::TIMESTAMP,
            &[None],
            "0",
        ),
        (
            "SELECT t, sum(i) FROM typed_pub WHERE ts < $1 GROUP BY t",
            Type::TIMESTAMP,
            &[Some(at)],
            "a|1",
        ),
        (
            "SELECT max(id) FROM typed_pub WHERE ts IN ($1, $2)",
            Type::TIMESTAMP,
            &[Some("2026-01-15 10:00"), Some(at)],
            "2",
        ),
        (
            "SELECT max(id) FROM typed_pub WHERE ts <> $1",
            Type::TIMESTAMPTZ,
            &[Some("2026-01-16 00:00:00+00")],
            "1",
        ),
        (
            "SELECT count(*) FROM typed_pub WHERE d < $1",
            Type::DATE,
            &[Some("2026-01-16")],
            "1",
        ),
        (
            "SELECT count(*), $1 FROM typed_pub",
            Type::UUID,
            &[Some(UPPER)],
            "3|a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11",
        ),
        (
            "SELECT count(*), COALESCE($1, $2) FROM typed_pub",
            Type::UUID,
            &[None, Some(LOWER)],
            "3|a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11",
        ),
        (
            "SELECT count(*) FROM typed_pub WHERE $1 = $2",
            Type::UUID,
            &[Some(UPPER), Some(LOWER)],
            "3",
        ),
        (
            "SELECT count(k) FROM (SELECT id, $1 AS k FROM typed_pub) q",
            Type::UUID,
            &[Some(LOWER)],
            "3",
        ),
        (
            "SELECT row_number() OVER (ORDER BY id), $1 FROM typed_pub WHERE id = 3",
            Type::UUID,
            &[Some(UPPER)],
            "1|a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11",
        ),
    ];
    for (sql, kind, values, expected) in cases {
        let kinds = vec![kind.clone(); values.len()];
        let answer = typed_query(&mut conn, sql, &kinds, values).await;
        assert!(
            answer.error.is_none(),
            "{sql} {values:?}: {}",
            show(&answer)
        );
        let rows: Vec<String> = answer
            .rows
            .iter()
            .map(|row| {
                row.iter()
                    .map(|cell| cell.as_deref().unwrap_or("NULL"))
                    .collect::<Vec<_>>()
                    .join("|")
            })
            .collect();
        assert_eq!(rows, [expected.to_string()], "{sql} {values:?}");
    }
}

/// SQL NULL in a JSON column is NULL whichever statement wrote it, and the JSON
/// value `null` is a value (TD-JSONNULL-1).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_null_written_to_a_json_column_is_null() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    for ty in ["JSON", "JSONB"] {
        let (table, copy) = (unique("jn"), unique("jc"));
        client
            .batch_execute(&format!(
                "CREATE TABLE {table} (id INT PRIMARY KEY, j {ty});
                 CREATE TABLE {copy} (id INT PRIMARY KEY, j {ty});
                 INSERT INTO {table} VALUES (1, NULL), (3, '{{}}'), (4, '{{}}'), (5, 'null');
                 INSERT INTO {table} (id) VALUES (2);
                 UPDATE {table} SET j = NULL WHERE id = 3;
                 INSERT INTO {table} VALUES (4, '1') ON CONFLICT (id) DO UPDATE SET j = NULL;
                 INSERT INTO {copy} SELECT * FROM {table}"
            ))
            .await
            .expect("write");
        for table in [&table, &copy] {
            for (condition, ids) in [
                ("IS NULL", vec!["1", "2", "3", "4"]),
                ("IS NOT NULL", vec!["5"]),
            ] {
                let sql = format!("SELECT id FROM {table} WHERE j {condition} ORDER BY id");
                let (_, rows) = simple_answer(&client, &sql).await;
                let found: Vec<_> = rows.iter().filter_map(|row| row[0].as_deref()).collect();
                assert_eq!(found, ids, "{ty}: {sql}");
            }
            let deleted = client
                .execute(&format!("DELETE FROM {table} WHERE j IS NOT NULL"), &[])
                .await
                .expect("delete");
            assert_eq!(deleted, 1, "{ty} {table}");
        }
    }
}

/// NOT NULL refuses a statement only for a row that would take the NULL, whatever
/// the column's type.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn not_null_is_checked_on_the_row_that_takes_the_null() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    for (ty, value) in [("JSON", "'{}'"), ("JSONB", "'{}'"), ("INT", "7")] {
        // A column with a default takes no NULL either.
        let required = unique("jr");
        client
            .batch_execute(&format!(
                "CREATE TABLE {required} (id INT PRIMARY KEY, j {ty} NOT NULL DEFAULT {value});
                 INSERT INTO {required} (id) VALUES (1)"
            ))
            .await
            .expect("table");
        // Only a row that would take the NULL is refused.
        client
            .batch_execute(&format!(
                "INSERT INTO {required} VALUES (3, {value}) ON CONFLICT (id) DO UPDATE SET j = NULL;
                 INSERT INTO {required} VALUES (1, {value})
                     ON CONFLICT (id) DO UPDATE SET j = NULL WHERE false;
                 UPDATE {required} SET j = NULL WHERE id = 999"
            ))
            .await
            .expect("no row takes the NULL");
        for write in [
            format!("INSERT INTO {required} VALUES (2, NULL)"),
            format!(
                "INSERT INTO {required} VALUES (1, {value}) ON CONFLICT (id) DO UPDATE SET j = NULL"
            ),
            format!(
                "INSERT INTO {required} VALUES (1, {value}) ON CONFLICT (id) DO UPDATE \
                 SET j = CASE WHEN {required}.id = 1 THEN NULL ELSE {required}.j END"
            ),
            format!("UPDATE {required} SET j = NULL WHERE id = 1"),
        ] {
            let error = client.batch_execute(&write).await.expect_err(&write);
            assert_eq!(
                error.code().map(|code| code.code()),
                Some("23502"),
                "{write}"
            );
        }
        let sink = client
            .copy_in::<_, bytes::Bytes>(&format!("COPY {required} FROM STDIN"))
            .await
            .expect("COPY starts");
        let mut sink = std::pin::pin!(sink);
        futures::SinkExt::send(&mut sink, bytes::Bytes::from_static(b"2\t\\N\n"))
            .await
            .expect("send");
        let error = sink.finish().await.expect_err("COPY of a NULL");
        assert_eq!(
            error.code().map(|code| code.code()),
            Some("23502"),
            "COPY, {ty}"
        );
        let null_rows = client
            .query(&format!("SELECT id FROM {required} WHERE id = 2"), &[])
            .await
            .expect("read");
        assert!(null_rows.is_empty(), "{ty}: nothing is stored");
    }
}

/// Two upserts store a number or a date read from text where PostgreSQL and
/// this server before PR #2761 refuse the statement (TD-PGWIRE-PARITY-2). The
/// rule that refuses a text for such a column has to change this test.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn two_upserts_store_a_text_that_postgresql_refuses() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    let table = unique("up2");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, i INT, n NUMERIC(10,2), ts TIMESTAMP);
             INSERT INTO {table} (id) VALUES (1)"
        ))
        .await
        .expect("create");
    let upsert = |assignment: &str| {
        format!("INSERT INTO {table} (id) VALUES (1) ON CONFLICT (id) DO UPDATE SET {assignment}")
    };

    // A parameter declared `bpchar`, in the text format.
    for (column, value, kept) in [
        ("n", "5", "5.00"),
        ("ts", "2026-01-16", "2026-01-16 00:00:00"),
    ] {
        let sql = upsert(&format!("{column} = $1"));
        let bound = text_bound(&mut conn, &sql, &[Type::BPCHAR], &[Some(value)]).await;
        let read = format!("{column} FROM {table} WHERE id = 1");
        assert_eq!(
            bound_write_then_read(&client, bound, &read).await,
            stored(Some(kept)),
            "{sql}"
        );
    }

    // A text function around a text that its length cut.
    let read = format!("i FROM {table} WHERE id = 1");
    for value in [
        "concat('31x'::varchar(2), '')",
        "upper('31x'::varchar(2))",
        "'31x'::varchar(2) || ''",
    ] {
        let clear = format!("UPDATE {table} SET i = NULL WHERE id = 1");
        assert_eq!(write_then_read(&client, &clear, &read).await, stored(None));
        let sql = upsert(&format!("i = {value}"));
        assert_eq!(
            write_then_read(&client, &sql, &read).await,
            stored(Some("31")),
            "{sql}"
        );
    }
}

/// The recorded agreement with PostgreSQL only grows: a new recording that
/// answers fewer cases as PostgreSQL does, refuses more that it answers, or
/// stores more that it refuses, is a regression. Raise the first number and
/// lower the others with a recording that is better.
#[test]
fn the_recorded_agreement_with_postgresql_only_grows() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/pgwire_predicate_corpus.tsv"
    );
    let corpus = std::fs::read_to_string(path).expect("the fixture");
    let (mut agree, mut refused, mut accepted) = (0, 0, 0);
    for line in corpus.lines().skip_while(|line| !line.is_empty()).skip(1) {
        let fields: Vec<&str> = line.split('\t').collect();
        let [.., postgresql, here] = fields[..] else {
            panic!("a line of six fields: {line:?}");
        };
        if here.is_empty() {
            agree += 1;
        } else if !here.starts_with('!') {
            accepted += 1;
        } else if !postgresql.starts_with('!') {
            refused += 1;
        }
    }
    assert!(agree >= 16_198, "{agree} cases answer as PostgreSQL does");
    assert!(
        refused <= 785,
        "{refused} cases PostgreSQL answers are refused"
    );
    assert!(
        accepted <= 79,
        "{accepted} values PostgreSQL refuses are stored"
    );
}

/// Replays every sixth line of the corpus, from line `part` on.
async fn replay_corpus(part: usize) {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/pgwire_predicate_corpus.tsv"
    );
    let corpus = std::fs::read_to_string(path).expect("the fixture");
    let mut lines = corpus.lines();
    let setup: Vec<&str> = lines.by_ref().take_while(|line| !line.is_empty()).collect();
    let [create, inserts @ ..] = setup.as_slice() else {
        panic!("the fixture starts with the table and its rows");
    };
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut conn = RawConn::connect(&server).await;
    for sql in &setup {
        client
            .batch_execute(sql)
            .await
            .unwrap_or_else(|e| panic!("{create}: {sql}: {e:?}"));
    }
    let mut cases = 0;
    let mut differences = Vec::new();
    for line in lines.skip(part).step_by(6) {
        let [kind, column, text, parameter, postgresql, here] =
            line.split('\t').collect::<Vec<_>>()[..]
        else {
            panic!("a line of six fields: {line:?}");
        };
        cases += 1;
        assert!(
            here.is_empty()
                || here.starts_with('!')
                || (matches!(kind, "write" | "assign") && postgresql == "!42804"),
            "only a refusal, or a value PostgreSQL refuses to store, may differ: {line}"
        );
        let mut corpus = Corpus {
            client: &client,
            conn: &mut conn,
            inserts,
            parameter,
        };
        let answers = match kind {
            "where" => corpus.rows_of(text).await,
            "write" => corpus.stored_by(column, text).await,
            "read" => vec![corpus.grouped(text).await],
            "condition" => vec![corpus.upserted(text).await],
            "assign" => vec![corpus.assigned(column, text).await],
            "select" => vec![corpus.value_of(&format!("SELECT {text}")).await],
            other => panic!("an unknown kind: {other}"),
        };
        let expected = if here.is_empty() { postgresql } else { here };
        if answers.iter().any(|answer| answer != expected) {
            differences.push(format!(
                "{kind} {text} [{parameter}]: PostgreSQL {postgresql}, recorded here {here:?}, now {answers:?}"
            ));
        }
    }
    assert!(cases > 1_000, "a sixth of the corpus has shrunk to {cases}");
    assert!(
        differences.is_empty(),
        "{} of {cases} differ:\n{}",
        differences.len(),
        differences[..differences.len().min(40)].join("\n")
    );
}

/// A DELETE or UPDATE with a clause it does not read changes no row: ignored,
/// `LIMIT 1` deleted every match and `USING` an empty table deleted the row.
#[tokio::test]
async fn a_write_with_a_clause_it_does_not_read_changes_no_row() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    client
        .batch_execute(
            "CREATE TABLE unread_t (id INT PRIMARY KEY, i INT);
             CREATE TABLE unread_o (id INT PRIMARY KEY, i INT);
             INSERT INTO unread_t VALUES (1, 1), (2, 2);",
        )
        .await
        .expect("tables");
    let before = all_rows(&client, "unread_t").await;
    for (sql, code) in [
        ("DELETE FROM unread_t WHERE i > 0 LIMIT 1", "42601"),
        (
            "DELETE FROM unread_t WHERE i > 0 ORDER BY id LIMIT 1",
            "42601",
        ),
        ("UPDATE unread_t SET i = 9 WHERE i > 0 LIMIT 1", "42601"),
        // PostgreSQL joins: with the other table empty, no row.
        (
            "DELETE FROM unread_t USING unread_o WHERE unread_t.id = 1",
            "0A000",
        ),
        (
            "UPDATE unread_t SET i = 9 FROM unread_o WHERE unread_t.id = 1",
            "0A000",
        ),
        ("DELETE FROM unread_t WHERE unread_o.id = 1", "42P01"),
        // Which of the two values the column takes is not said.
        ("UPDATE unread_t SET i = 9, I = 8 WHERE id = 1", "42601"),
        (
            "INSERT INTO unread_t VALUES (1, 1) ON CONFLICT (id) DO UPDATE SET i = 9, i = 8",
            "42601",
        ),
    ] {
        let answer = simple(&client, sql).await;
        assert_eq!(
            answer.error.as_ref().map(|(code, _)| code.as_str()),
            Some(code),
            "{sql}: {}",
            show(&answer)
        );
        assert_eq!(all_rows(&client, "unread_t").await, before, "{sql}");
    }
}

/// One case of the recorded corpus on this server.
struct Corpus<'a> {
    client: &'a tokio_postgres::Client,
    conn: &'a mut RawConn,
    /// The INSERT of row 1, 2, …
    inserts: &'a [&'a str],
    /// `type:text` of `$1`, or empty.
    parameter: &'a str,
}

fn listed(ids: Vec<i64>) -> String {
    ids.iter().map(i64::to_string).collect::<Vec<_>>().join(",")
}

impl Corpus<'_> {
    async fn run(&mut self, sql: &str) -> Result<Vec<Vec<Option<String>>>, String> {
        let answer = match self.parameter.split_once(':') {
            Some((name, text)) if sql.contains("$1") => {
                let kind = match name {
                    "unknown" => Type::UNKNOWN,
                    "text" => Type::TEXT,
                    "numeric" => Type::NUMERIC,
                    "float4" => Type::FLOAT4,
                    "timestamp" => Type::TIMESTAMP,
                    "timestamptz" => Type::TIMESTAMPTZ,
                    "date" => Type::DATE,
                    "uuid" => Type::UUID,
                    "int2" => Type::INT2,
                    "int4" => Type::INT4,
                    "int8" => Type::INT8,
                    "float8" => Type::FLOAT8,
                    "bool" => Type::BOOL,
                    "varchar" => Type::VARCHAR,
                    "bpchar" => Type::BPCHAR,
                    "name" => Type::NAME,
                    "oid" => Type::OID,
                    "time" => Type::TIME,
                    "timetz" => Type::TIMETZ,
                    "interval" => Type::INTERVAL,
                    "money" => Type::MONEY,
                    "json" => Type::JSON,
                    "jsonb" => Type::JSONB,
                    "bytea" => Type::BYTEA,
                    "xml" => Type::XML,
                    "inet" => Type::INET,
                    "char" => Type::CHAR,
                    "int4[]" => Type::INT4_ARRAY,
                    "text[]" => Type::TEXT_ARRAY,
                    other => panic!("an unknown parameter type: {other}"),
                };
                let value = (text != "\\N").then_some(text);
                typed_query(self.conn, sql, &[kind], &[value]).await
            }
            _ => simple(self.client, sql).await,
        };
        match answer.error {
            Some((code, _)) => Err(format!("!{code}")),
            None => Ok(answer.rows),
        }
    }

    async fn ids(&mut self, sql: &str) -> Result<Vec<i64>, String> {
        let rows = self.run(sql).await?;
        Ok(answered_ids(sql, &rows))
    }

    /// The first value of a one-row answer, `=` before its text.
    async fn value_of(&mut self, sql: &str) -> String {
        match self.run(sql).await {
            Ok(rows) => rows[0][0]
                .as_ref()
                .map_or("NULL".to_string(), |text| format!("={text}")),
            Err(code) => code,
        }
    }

    /// The rows a SELECT, an UPDATE and a DELETE with this WHERE touch.
    async fn rows_of(&mut self, predicate: &str) -> Vec<String> {
        const EVERY: &str = "SELECT id FROM corpus";
        let mut answers = vec![self.ids(&format!("{EVERY} WHERE {predicate}")).await];
        let updated = self
            .run(&format!("UPDATE corpus SET hit = 1 WHERE {predicate}"))
            .await;
        answers.push(match updated {
            Ok(_) => self.ids(&format!("{EVERY} WHERE hit = 1")).await,
            Err(code) => Err(code),
        });
        let deleted = self
            .run(&format!("DELETE FROM corpus WHERE {predicate}"))
            .await;
        let left = self.ids(EVERY).await.expect("the rows left");
        // The rows go back in one INSERT, each without its mark.
        let (mut gone, mut rows) = (Vec::new(), Vec::new());
        let mut into = "";
        for (id, insert) in (1_i64..).zip(self.inserts) {
            if !left.contains(&id) {
                let (head, row) = insert.split_once(" VALUES ").expect("an INSERT");
                gone.push(id);
                rows.push(row);
                into = head;
            }
        }
        if !gone.is_empty() {
            let insert = format!("{into} VALUES {}", rows.join(", "));
            self.run(&insert).await.expect("the rows back");
        }
        if let Some(Ok(marked)) = answers.last()
            && marked.iter().any(|id| !gone.contains(id))
        {
            self.run("UPDATE corpus SET hit = NULL WHERE id > 0")
                .await
                .expect("the marks cleared");
        }
        // A refused DELETE that still took rows is neither answer.
        answers.push(match deleted {
            Err(code) if gone.is_empty() => Err(code),
            Err(code) => Err(format!("{code} and {gone:?} gone")),
            Ok(_) => Ok(gone),
        });
        answers
            .into_iter()
            .map(|answer| answer.map_or_else(|code| code, listed))
            .collect()
    }

    /// The rows an aggregate query with this WHERE reads.
    async fn grouped(&mut self, predicate: &str) -> String {
        let sql = format!("SELECT id, count(*) FROM corpus AS o WHERE {predicate} GROUP BY id");
        self.ids(&sql).await.map_or_else(|code| code, listed)
    }

    /// The rows an upsert of every row updates under this WHERE.
    async fn upserted(&mut self, predicate: &str) -> String {
        let keys: Vec<String> = (1..=self.inserts.len())
            .map(|id| format!("({id})"))
            .collect();
        let sql = format!(
            "INSERT INTO corpus (id) VALUES {} \
             ON CONFLICT (id) DO UPDATE SET hit = 1 WHERE {}",
            keys.join(", "),
            predicate.replace("o.", "corpus.")
        );
        let done = self.run(&sql).await;
        let marked = self
            .ids("SELECT id FROM corpus WHERE hit = 1")
            .await
            .expect("the marks");
        self.run("UPDATE corpus SET hit = NULL WHERE id > 0")
            .await
            .expect("the marks cleared");
        match done {
            Ok(_) => listed(marked),
            Err(code) if marked.is_empty() => code,
            Err(code) => format!("{code} and {marked:?} updated"),
        }
    }

    /// What the SET of an upsert stores.
    async fn assigned(&mut self, column: &str, value: &str) -> String {
        self.run("INSERT INTO corpus (id) VALUES (108)")
            .await
            .expect("the row to update");
        let sql = format!(
            "INSERT INTO corpus (id) VALUES (108) \
             ON CONFLICT (id) DO UPDATE SET {column} = {}",
            value.replace("o.", "corpus.")
        );
        let answer = match self.run(&sql).await {
            Ok(_) => {
                self.value_of(&format!("SELECT {column} FROM corpus WHERE id = 108"))
                    .await
            }
            Err(code) => code,
        };
        self.run("DELETE FROM corpus WHERE id > 107")
            .await
            .expect("clear");
        answer
    }

    /// What an INSERT and an UPDATE of this value store.
    async fn stored_by(&mut self, column: &str, value: &str) -> Vec<String> {
        let mut answers = Vec::new();
        for (id, sql) in [
            (
                109,
                format!("INSERT INTO corpus (id, {column}) VALUES (109, {value})"),
            ),
            (
                108,
                format!("UPDATE corpus SET {column} = {value} WHERE id = 108"),
            ),
        ] {
            self.run("INSERT INTO corpus (id) VALUES (108)")
                .await
                .expect("the row to update");
            answers.push(match self.run(&sql).await {
                Ok(_) => {
                    let read = format!("SELECT {column} FROM corpus WHERE id = {id}");
                    self.value_of(&read).await
                }
                Err(code) => code,
            });
            self.run("DELETE FROM corpus WHERE id > 107")
                .await
                .expect("clear");
        }
        answers
    }
}

/// The code and the text of a server's error.
fn coded(error: &tokio_postgres::Error) -> String {
    error.as_db_error().map_or_else(
        || error.to_string(),
        |e| format!("[{}] {}", e.code().code(), e.message()),
    )
}

/// Runs `sql`. An acceptance, or a refusal with another code than `code`, goes into `wrong`.
async fn refused_with(
    client: &tokio_postgres::Client,
    sql: String,
    code: &str,
    wrong: &mut Vec<String>,
) {
    match client.batch_execute(&sql).await {
        Ok(()) => wrong.push(format!("{sql}: accepted")),
        Err(error) if !coded(&error).contains(code) => {
            wrong.push(format!("{sql}: {}", coded(&error)))
        }
        Err(_) => {}
    }
}

/// A column's DEFAULT is the value the same text has in `VALUES`. The expected
/// answers are PostgreSQL 19's.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_default_is_the_value_its_text_has() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let mut wrong = Vec::new();
    for (ty, default, expected) in [
        ("TEXT", "'a::b'", "a::b"),
        ("TEXT", "'it''s'", "it's"),
        ("TEXT", "'(x)'", "(x)"),
        ("TEXT", "'NULL'", "NULL"),
        ("TEXT", "'[1]'", "[1]"),
        ("TEXT", "'{\"a\":1}'", "{\"a\":1}"),
        ("TEXT", "'{}'::text", "{}"),
        ("TEXT", "CHAR 'abc'", "abc"),
        ("TEXT", "E'a\\nb'", "a\nb"),
        ("TEXT", "$$q$$", "q"),
        ("TEXT", "1e3", "1000"),
        ("INT", "-7", "-7"),
        ("INT", "((7))", "7"),
        ("INT", "1 + 2", "3"),
        ("INT", "INT '7'", "7"),
        ("INT", "'7'::int", "7"),
        ("INT", "2.5", "3"),
        ("BIGINT", "9223372036854775807", "9223372036854775807"),
        ("DOUBLE PRECISION", "1/2.0", "0.5"),
        ("BOOLEAN", "'t'", "t"),
        ("DATE", "DATE '2026-01-02'", "2026-01-02"),
        ("DATE", "'2026-01-02'::date", "2026-01-02"),
        (
            "TIMESTAMP",
            "TIMESTAMP '2026-01-02 03:04:05'",
            "2026-01-02 03:04:05",
        ),
        // PostgreSQL writes a JSONB with a space after the colon, this server never does.
        ("JSONB", "'{\"a\": \"x::y\"}'::jsonb", "{\"a\":\"x::y\"}"),
        (
            "UUID",
            "'A0EEBC99-9C0B-4EF8-BB6D-6BB9BD380A11'",
            "a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11",
        ),
    ] {
        let table = unique("df");
        let stored = async {
            client
                .batch_execute(&format!(
                    "CREATE TABLE {table} (id INT PRIMARY KEY, c {ty} DEFAULT {default});
                     INSERT INTO {table} (id) VALUES (1);
                     INSERT INTO {table} VALUES (2, DEFAULT);
                     INSERT INTO {table} VALUES (3, NULL);
                     UPDATE {table} SET c = DEFAULT WHERE id = 3;
                     INSERT INTO {table} VALUES (4, NULL);
                     INSERT INTO {table} VALUES (4, NULL) ON CONFLICT (id) DO UPDATE SET c = DEFAULT"
                ))
                .await
                .map_err(|e| coded(&e))?;
            let (_, rows) =
                simple_answer(&client, &format!("SELECT c, id FROM {table} ORDER BY id")).await;
            Ok::<_, String>(rows.into_iter().map(|row| row[0].clone()).collect::<Vec<_>>())
        }
        .await;
        if stored != Ok(vec![Some(expected.to_string()); 4]) {
            wrong.push(format!(
                "{ty} DEFAULT {default}: {stored:?}, want {expected:?}"
            ));
        }
    }
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

/// `now()` is one instant for a statement, `gen_random_uuid()` a value for each
/// row; a column that is given a value does not take the DEFAULT.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_default_may_be_the_time_or_a_new_uuid() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let table = unique("dn");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, a TIMESTAMPTZ DEFAULT now(),
                 b TIMESTAMP DEFAULT CURRENT_TIMESTAMP, c DATE DEFAULT CURRENT_DATE,
                 t TEXT DEFAULT now(), u UUID DEFAULT gen_random_uuid());
             INSERT INTO {table} (id) VALUES (1), (2);
             INSERT INTO {table} (id, a, b, c) VALUES (3, now(), CURRENT_TIMESTAMP, CURRENT_DATE);
             INSERT INTO {table} (id, a, c) VALUES (4, NULL, '2020-02-02')"
        ))
        .await
        .unwrap_or_else(|e| panic!("{}", coded(&e)));
    let (_, rows) = simple_answer(
        &client,
        &format!("SELECT a, b, c, t, u, id FROM {table} ORDER BY id"),
    )
    .await;
    assert_eq!(rows.len(), 4);
    assert_eq!(rows[0][..4], rows[1][..4], "one instant for the statement");
    assert_ne!(rows[0][4], rows[1][4], "a UUID for each row");
    let today = chrono::Utc::now().date_naive();
    for (row, what) in rows.iter().zip(["first", "second", "written"]) {
        let day: Option<chrono::NaiveDate> = row[2].as_deref().and_then(|text| text.parse().ok());
        let age = (today - day.unwrap_or_default()).num_days();
        assert!((0..=1).contains(&age), "{what}: {row:?}");
        for instant in &row[..2] {
            let instant = instant.as_deref().unwrap_or_default();
            assert!(
                instant.starts_with(row[2].as_deref().unwrap_or("?")),
                "{what}: {row:?}"
            );
        }
    }
    assert_eq!(
        (rows[3][0].as_deref(), rows[3][2].as_deref()),
        (None, Some("2020-02-02"))
    );
}

/// The rows a table has get an added column's DEFAULT; one that is set later is
/// for new rows only. The expected answers are PostgreSQL 19's.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_added_column_gives_the_rows_its_default() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let table = unique("da");
    for sql in [
        "CREATE TABLE {t} (id INT PRIMARY KEY, n INT)",
        "INSERT INTO {t} VALUES (1, 1), (2, 2)",
        "ALTER TABLE {t} ADD COLUMN a INT DEFAULT 7, ADD COLUMN b TEXT NOT NULL DEFAULT 'x'",
        "ALTER TABLE {t} ADD COLUMN u UUID DEFAULT gen_random_uuid()",
        "ALTER TABLE {t} ADD COLUMN w TIMESTAMPTZ DEFAULT now()",
        "ALTER TABLE {t} ADD COLUMN z INT",
        "ALTER TABLE {t} ALTER COLUMN a SET DEFAULT 9",
        "ALTER TABLE {t} ALTER COLUMN z SET DEFAULT 5",
        "INSERT INTO {t} (id) VALUES (3)",
        "UPDATE {t} SET n = 20 WHERE id = 2",
    ] {
        let sql = sql.replace("{t}", &table);
        client
            .batch_execute(&sql)
            .await
            .unwrap_or_else(|e| panic!("{sql}: {}", coded(&e)));
    }
    let rows = async |columns: &str| {
        let sql = format!("SELECT {columns}, id FROM {table} ORDER BY id");
        let mut rows = simple_answer(&client, &sql).await.1;
        // The key is there for the ORDER BY only.
        rows.iter_mut().for_each(|row| drop(row.pop()));
        rows
    };
    let text = |value: &str| Some(value.to_string());
    assert_eq!(
        rows("id, n, a, b, z").await,
        [
            [text("1"), text("1"), text("7"), text("x"), None],
            [text("2"), text("20"), text("7"), text("x"), None],
            [text("3"), None, text("9"), text("x"), text("5")],
        ]
    );
    let made = rows("u, w").await;
    assert!(made.iter().flatten().all(Option::is_some), "{made:?}");
    assert_ne!(made[0][0], made[1][0], "a UUID for each row");
    assert_eq!(made[0][1], made[1][1], "one instant for the statement");
    let (_, found) = simple_answer(
        &client,
        &format!("SELECT count(*) FROM {table} WHERE a = 7 AND b = 'x'"),
    )
    .await;
    assert_eq!(found, [[text("2")]]);
    // A dropped column's values do not come back under the new DEFAULT.
    client
        .batch_execute(&format!(
            "ALTER TABLE {table} DROP COLUMN a; ALTER TABLE {table} ADD COLUMN a INT DEFAULT 4"
        ))
        .await
        .unwrap_or_else(|e| panic!("{}", coded(&e)));
    assert_eq!(rows("a").await, vec![vec![text("4")]; 3]);
}

/// What no row could take is refused when it is declared, as is an option of a
/// column that would have no effect.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_default_or_option_that_cannot_work_is_refused_by_the_ddl() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let table = unique("dr");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, c INT DEFAULT 1)"
        ))
        .await
        .expect("create");
    let mut wrong = Vec::new();
    for (column, code) in [
        ("INT DEFAULT 'x'", "22P02"),
        ("INT DEFAULT true", "42804"),
        ("INT DEFAULT now()", "42804"),
        ("INT DEFAULT 3000000000", "22003"),
        ("UUID DEFAULT 'x'", "22P02"),
        ("JSONB DEFAULT '{'", "22P02"),
        ("INT DEFAULT id", "0A000"),
        ("INT DEFAULT (SELECT 1)", "0A000"),
        ("TEXT DEFAULT upper('a')", "0A000"),
        ("TEXT DEFAULT 'a' || 'b'", "0A000"),
        ("TEXT DEFAULT current_user", "0A000"),
        ("INT CHECK (n > 0)", "0A000"),
        ("INT REFERENCES other(id)", "0A000"),
        ("INT GENERATED ALWAYS AS IDENTITY", "0A000"),
        ("INT GENERATED ALWAYS AS (id + 1) STORED", "0A000"),
        ("TEXT COLLATE \"C\"", "0A000"),
    ] {
        let mut statements = vec![
            format!(
                "CREATE TABLE {} (id INT PRIMARY KEY, n {column})",
                unique("dc")
            ),
            format!("ALTER TABLE {table} ADD COLUMN n {column}"),
        ];
        if let Some(default) = column.strip_prefix("INT DEFAULT ") {
            statements.push(format!(
                "ALTER TABLE {table} ALTER COLUMN c SET DEFAULT {default}"
            ));
        }
        for sql in statements {
            let got = match client.batch_execute(&sql).await {
                Ok(()) => "accepted".to_string(),
                Err(error) => coded(&error),
            };
            if !got.contains(code) {
                wrong.push(format!("{sql}: {got}, want {code}"));
            }
        }
    }
    let (_, rows) = simple_answer(&client, &format!("INSERT INTO {table} (id) VALUES (1)")).await;
    assert!(rows.is_empty());
    let (_, rows) = simple_answer(&client, &format!("SELECT c FROM {table}")).await;
    assert_eq!(rows, [[Some("1".to_string())]], "the first DEFAULT stays");
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

/// The answer of REST SQL to one statement: its status and its body.
async fn rest_sql(rest_port: u16, sql: String) -> (reqwest::StatusCode, String) {
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(60))
        .no_proxy()
        .build()
        .expect("REST client");
    let answer = http
        .post(format!("http://127.0.0.1:{rest_port}/api/v2/sql"))
        .header("x-tenant-id", "proximadb")
        .json(&serde_json::json!({ "query": sql }))
        .send()
        .await
        .expect("REST SQL");
    let status = answer.status();
    (status, answer.text().await.expect("the body"))
}

/// An ALTER TABLE over REST waits for a pgwire transaction that has written the table and is
/// still open, as it does over pgwire: it goes on when the transaction ends, and the
/// transaction's rows are as it left them. A transaction that stays open past the bound of a
/// REST write ends the wait with the retryable conflict (HTTP 409), and nothing is changed. An
/// `ALTER TABLE` that would rewrite a row is refused over REST (a test below), so these add a
/// column without a DEFAULT.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_alter_over_rest_waits_for_an_open_pgwire_transaction() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let table = unique("dl");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, n INT);
             INSERT INTO {table} VALUES (1, 1)"
        ))
        .await
        .unwrap_or_else(|e| panic!("{}", coded(&e)));

    // A transaction that ends while the ALTER waits for it.
    client.batch_execute("BEGIN").await.expect("BEGIN");
    client
        .batch_execute(&format!("UPDATE {table} SET n = 2 WHERE id = 1"))
        .await
        .expect("the transaction's write");
    let waiting = tokio::spawn(rest_sql(
        server.rest_port,
        format!("ALTER TABLE {table} ADD COLUMN c INT"),
    ));
    sleep(Duration::from_millis(1500)).await;
    assert!(
        !waiting.is_finished(),
        "the ALTER did not wait for the transaction"
    );
    client.batch_execute("COMMIT").await.expect("COMMIT");
    let (status, body) = waiting.await.expect("the task");
    assert!(status.is_success(), "{status}: {body}");
    let (_, rows) = simple_answer(&client, &format!("SELECT n, c FROM {table}")).await;
    assert_eq!(
        rows,
        [[Some("2".to_string()), None]],
        "the transaction's row, with the added column"
    );

    // A transaction that stays open.
    client.batch_execute("BEGIN").await.expect("BEGIN");
    client
        .batch_execute(&format!("UPDATE {table} SET n = 3 WHERE id = 1"))
        .await
        .expect("the transaction's write");
    let (status, body) = rest_sql(
        server.rest_port,
        format!("ALTER TABLE {table} ADD COLUMN d INT"),
    )
    .await;
    assert_eq!(status, reqwest::StatusCode::CONFLICT, "{body}");
    client.batch_execute("ROLLBACK").await.expect("ROLLBACK");
    let (columns, rows) = simple_answer(&client, &format!("SELECT * FROM {table}")).await;
    assert_eq!(columns, ["id", "n", "c"]);
    assert_eq!(rows, [[Some("1".to_string()), Some("2".to_string()), None]]);
}

/// A cast of a function's value is applied to it, in a DEFAULT and in a value that is
/// written. A cast of a function's value that PostgreSQL refuses is `42846`; `now()::time`, which
/// PostgreSQL takes, is refused with `0A000`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_cast_of_a_functions_value_is_applied_to_it() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let table = unique("dx");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY,
                 a DATE DEFAULT now()::date, b TEXT DEFAULT now()::date,
                 c VARCHAR(8) DEFAULT gen_random_uuid()::varchar(8),
                 d TEXT DEFAULT gen_random_uuid()::text, e UUID DEFAULT gen_random_uuid()::uuid,
                 f TEXT DEFAULT now()::text, g TIMESTAMP DEFAULT now()::timestamp);
             INSERT INTO {table} (id) VALUES (1);
             INSERT INTO {table} (id, b) VALUES (2, now()::date);
             UPDATE {table} SET b = now()::date WHERE id = 1"
        ))
        .await
        .unwrap_or_else(|e| panic!("{}", coded(&e)));
    let (_, rows) =
        simple_answer(&client, &format!("SELECT a, b, c, d, e, f, g FROM {table}")).await;
    assert_eq!(rows.len(), 2);
    for row in &rows {
        let text = |at: usize| row[at].as_deref().unwrap_or_default();
        let day = text(0);
        assert!(day.parse::<chrono::NaiveDate>().is_ok(), "a: {row:?}");
        assert_eq!(text(1), day, "b: {row:?}");
        assert!(
            text(2).len() == 8 && text(2).chars().all(|c| c.is_ascii_hexdigit()),
            "c: {row:?}"
        );
        for at in [3, 4] {
            assert!(
                text(at).len() == 36 && text(at).matches('-').count() == 4,
                "{row:?}"
            );
        }
        assert!(text(5).starts_with(day), "f: {row:?}");
        assert!(
            text(6).starts_with(day) && !text(6).contains('+'),
            "g: {row:?}"
        );
    }

    let mut wrong = Vec::new();
    for (sql, code) in [
        (
            format!(
                "CREATE TABLE {} (id INT PRIMARY KEY, n INT DEFAULT now()::int)",
                unique("dx")
            ),
            "42846",
        ),
        (
            format!("INSERT INTO {table} (id, b) VALUES (3, now()::int)"),
            "42846",
        ),
        (
            format!(
                "CREATE TABLE {} (id INT PRIMARY KEY, n UUID DEFAULT now()::uuid)",
                unique("dx")
            ),
            "42846",
        ),
        (
            format!(
                "CREATE TABLE {} (id INT PRIMARY KEY, n DATE DEFAULT gen_random_uuid()::date)",
                unique("dx")
            ),
            "42846",
        ),
        (
            format!(
                "CREATE TABLE {} (id INT PRIMARY KEY, n TIME DEFAULT now()::time)",
                unique("dx")
            ),
            "0A000",
        ),
        (
            format!(
                "CREATE TABLE {} (id INT PRIMARY KEY, n TEXT DEFAULT current_date::time)",
                unique("dx")
            ),
            "42846",
        ),
        (
            format!(
                "CREATE TABLE {} (id INT PRIMARY KEY, n TEXT DEFAULT current_date::time with time zone)",
                unique("dx")
            ),
            "42846",
        ),
    ] {
        refused_with(&client, sql, code, &mut wrong).await;
    }
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

/// A column that one ALTER TABLE drops and adds again is one that statement adds: the rows
/// get the new DEFAULT, or NULL without one. The dropped values do not come back.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_column_dropped_and_added_in_one_statement_is_an_added_column() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let table = unique("dd");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, a INT);
             INSERT INTO {table} VALUES (1, 1), (2, 2)"
        ))
        .await
        .unwrap_or_else(|e| panic!("{}", coded(&e)));
    for (add, want) in [
        ("ADD COLUMN a INT DEFAULT 4", Some("4")),
        ("ADD COLUMN a INT NOT NULL DEFAULT 5", Some("5")),
        ("ADD COLUMN a INT", None),
    ] {
        client
            .batch_execute(&format!("ALTER TABLE {table} DROP COLUMN a, {add}"))
            .await
            .unwrap_or_else(|e| panic!("{add}: {}", coded(&e)));
        let (_, rows) = simple_answer(&client, &format!("SELECT a FROM {table}")).await;
        assert_eq!(rows, vec![vec![want.map(str::to_string)]; 2], "{add}");
    }
}

/// `ALTER TABLE … ADD CONSTRAINT` of a CHECK or a FOREIGN KEY is refused with `0A000`: it was
/// accepted and no write read it. Nothing is stored, and a UNIQUE that is added is enforced.
/// PostgreSQL 19 takes all three.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_added_check_or_foreign_key_is_refused_and_nothing_is_stored() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let (table, parent) = (unique("dc"), unique("dp"));
    client
        .batch_execute(&format!(
            "CREATE TABLE {parent} (id INT PRIMARY KEY);
             CREATE TABLE {table} (id INT PRIMARY KEY, n INT);
             INSERT INTO {table} VALUES (1, 0)"
        ))
        .await
        .unwrap_or_else(|e| panic!("{}", coded(&e)));
    let mut wrong = Vec::new();
    for constraint in [
        "CHECK (n > 0)".to_string(),
        format!("FOREIGN KEY (n) REFERENCES {parent} (id)"),
    ] {
        match client
            .batch_execute(&format!("ALTER TABLE {table} ADD CONSTRAINT {constraint}"))
            .await
        {
            Ok(()) => wrong.push(format!("{constraint}: accepted")),
            Err(error) if !coded(&error).contains("0A000") => {
                wrong.push(format!("{constraint}: {}", coded(&error)))
            }
            Err(_) => {}
        }
    }
    // Nothing is stored: a row that breaks both is taken, as before the statements.
    client
        .batch_execute(&format!("INSERT INTO {table} VALUES (2, -1), (3, 99)"))
        .await
        .unwrap_or_else(|e| panic!("{}", coded(&e)));
    client
        .batch_execute(&format!(
            "ALTER TABLE {table} ADD CONSTRAINT {table}_n UNIQUE (n)"
        ))
        .await
        .unwrap_or_else(|e| panic!("{}", coded(&e)));
    let error = client
        .batch_execute(&format!("INSERT INTO {table} VALUES (4, -1)"))
        .await
        .expect_err("a second -1");
    assert!(coded(&error).contains("23505"), "{}", coded(&error));
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

/// A DEFAULT is read against the type that the same statement gives the column.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_default_is_read_against_the_type_the_statement_gives_the_column() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let table = unique("dt");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, c INT DEFAULT 1);
             INSERT INTO {table} (id) VALUES (1);
             ALTER TABLE {table} ALTER COLUMN c TYPE BIGINT, ALTER COLUMN c SET DEFAULT 3000000000;
             INSERT INTO {table} (id) VALUES (2)"
        ))
        .await
        .unwrap_or_else(|e| panic!("{}", coded(&e)));
    let (_, rows) = simple_answer(&client, &format!("SELECT id, c FROM {table} ORDER BY id")).await;
    assert_eq!(
        rows,
        [
            [Some("1".to_string()), Some("1".to_string())],
            [Some("2".to_string()), Some("3000000000".to_string())]
        ]
    );
}

/// An ALTER TABLE with a change the catalog refuses refuses the whole statement; a later one
/// that is right gives its values. PostgreSQL 19's answers for the first two.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_alter_table_with_a_refused_change_is_refused_whole() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let table = unique("dq");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY);
             INSERT INTO {table} VALUES (1), (2)"
        ))
        .await
        .unwrap_or_else(|e| panic!("{}", coded(&e)));
    let mut wrong = Vec::new();
    for (changes, part) in [
        ("ADD COLUMN b INT DEFAULT 1, DROP COLUMN missing", "missing"),
        (
            "ADD COLUMN b INT DEFAULT 1, ADD COLUMN b INT",
            "already exists",
        ),
    ] {
        match client
            .batch_execute(&format!("ALTER TABLE {table} {changes}"))
            .await
        {
            Ok(()) => wrong.push(format!("{changes}: accepted")),
            Err(error) if !coded(&error).contains(part) => {
                wrong.push(format!("{changes}: {}", coded(&error)))
            }
            Err(_) => {}
        }
    }
    client
        .batch_execute(&format!("ALTER TABLE {table} ADD COLUMN b INT DEFAULT 2"))
        .await
        .unwrap_or_else(|e| panic!("{}", coded(&e)));
    let (_, rows) = simple_answer(&client, &format!("SELECT b FROM {table}")).await;
    assert_eq!(rows, vec![vec![Some("2".to_string())]; 2]);
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

/// UNIQUE written on a column is the table's UNIQUE constraint over that column, in CREATE
/// TABLE and in ADD COLUMN: another row with a value that is there is refused, and NULL more
/// than once is not. PostgreSQL 19's answers.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unique_written_on_a_column_is_enforced() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let created = unique("du");
    let added = unique("dv");
    client
        .batch_execute(&format!(
            "CREATE TABLE {created} (id INT PRIMARY KEY, email TEXT UNIQUE);
             INSERT INTO {created} VALUES (1, 'a'), (2, NULL), (3, NULL);
             CREATE TABLE {added} (id INT PRIMARY KEY);
             INSERT INTO {added} VALUES (1), (2);
             ALTER TABLE {added} ADD COLUMN email TEXT UNIQUE;
             INSERT INTO {added} VALUES (3, 'a')"
        ))
        .await
        .unwrap_or_else(|e| panic!("{}", coded(&e)));
    let mut wrong = Vec::new();
    for sql in [
        format!("INSERT INTO {created} VALUES (4, 'a')"),
        format!("UPDATE {created} SET email = 'a' WHERE id = 2"),
        format!("INSERT INTO {added} VALUES (4, 'a')"),
        format!("UPDATE {added} SET email = 'a' WHERE id = 1"),
    ] {
        refused_with(&client, sql, "23505", &mut wrong).await;
    }
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

/// CREATE TABLE IF NOT EXISTS of a table that is there answers its notice, before the column
/// list is read, as in PostgreSQL. A table that is made refuses CHECK, REFERENCES, GENERATED
/// and COLLATE on a column.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn create_table_if_not_exists_answers_before_the_column_list() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let table = unique("dw");
    client
        .batch_execute(&format!("CREATE TABLE {table} (id INT PRIMARY KEY)"))
        .await
        .unwrap_or_else(|e| panic!("{}", coded(&e)));
    let options = [
        "n INT UNIQUE",
        "n INT CHECK (n > 0)",
        "n INT REFERENCES other (id)",
        "n INT GENERATED ALWAYS AS IDENTITY",
        "n TEXT COLLATE \"C\"",
    ];
    let mut wrong = Vec::new();
    for option in options {
        let sql = format!("CREATE TABLE IF NOT EXISTS {table} (id INT PRIMARY KEY, {option})");
        if let Err(error) = client.batch_execute(&sql).await {
            wrong.push(format!("{sql}: {}", coded(&error)));
        }
    }
    let (columns, rows) = simple_answer(&client, &format!("SELECT * FROM {table}")).await;
    assert_eq!(columns, ["id"], "the table is as it was");
    assert!(rows.is_empty());
    for option in &options[1..] {
        let sql = format!(
            "CREATE TABLE IF NOT EXISTS {} (id INT PRIMARY KEY, {option})",
            unique("dx")
        );
        refused_with(&client, sql, "0A000", &mut wrong).await;
    }
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

/// A TIME column takes the time of `now()`: of the same instant as another column of the
/// statement, with no date and no zone.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_time_column_takes_the_time_of_now() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let table = unique("dm");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, c TIME DEFAULT now(), t TEXT DEFAULT now());
             INSERT INTO {table} (id) VALUES (1)"
        ))
        .await
        .unwrap_or_else(|e| panic!("{}", coded(&e)));
    let (_, rows) = simple_answer(&client, &format!("SELECT c, t FROM {table}")).await;
    let (time, instant) = (rows[0][0].as_deref(), rows[0][1].as_deref());
    // The text of a TIME may carry a fraction of a second; its hour, minute and second are now's.
    assert_eq!(
        time.unwrap_or_default().get(..8),
        instant.and_then(|instant| instant.get(11..19)),
        "{rows:?}"
    );
}

/// Starts `sql` on `client` in the background and returns its task after a moment: the
/// statement still waits then.
async fn still_waiting(
    client: tokio_postgres::Client,
    sql: String,
) -> tokio::task::JoinHandle<Result<(), String>> {
    let said = sql.clone();
    let waiting =
        tokio::spawn(async move { client.batch_execute(&sql).await.map_err(|e| coded(&e)) });
    sleep(Duration::from_millis(1500)).await;
    assert!(!waiting.is_finished(), "{said}: the statement did not wait");
    waiting
}

/// Over REST an ALTER TABLE that would rewrite a row is refused with `0A000` and a message that
/// says it works over the PostgreSQL protocol, and the table is as it was. The same statement
/// over pgwire fills the rows. A table without rows takes it over REST too: it has none to
/// rewrite.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_alter_table_that_would_rewrite_rows_is_refused_over_rest() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let table = unique("drr");
    client
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, n INT);
             INSERT INTO {table} VALUES (1, 1), (2, 2)"
        ))
        .await
        .unwrap_or_else(|e| panic!("{}", coded(&e)));
    let (status, body) = rest_sql(
        server.rest_port,
        format!("ALTER TABLE {table} ADD COLUMN c INT DEFAULT 7"),
    )
    .await;
    assert_eq!(status, reqwest::StatusCode::BAD_REQUEST, "{body}");
    for part in [
        "0A000",
        "would rewrite the rows",
        &table,
        "PostgreSQL protocol",
    ] {
        assert!(body.contains(part), "{part} is not in: {body}");
    }
    let (columns, rows) =
        simple_answer(&client, &format!("SELECT * FROM {table} ORDER BY id")).await;
    assert_eq!(columns, ["id", "n"]);
    assert_eq!(
        rows,
        [
            [Some("1".to_string()), Some("1".to_string())],
            [Some("2".to_string()), Some("2".to_string())]
        ]
    );
    client
        .batch_execute(&format!("ALTER TABLE {table} ADD COLUMN c INT DEFAULT 7"))
        .await
        .unwrap_or_else(|e| panic!("the same statement over pgwire: {}", coded(&e)));
    let (_, rows) = simple_answer(&client, &format!("SELECT id, c FROM {table} ORDER BY id")).await;
    assert_eq!(
        rows,
        [
            [Some("1".to_string()), Some("7".to_string())],
            [Some("2".to_string()), Some("7".to_string())]
        ]
    );

    client
        .batch_execute("CREATE TABLE drr_empty (id INT PRIMARY KEY)")
        .await
        .unwrap_or_else(|e| panic!("{}", coded(&e)));
    let (status, body) = rest_sql(
        server.rest_port,
        "ALTER TABLE drr_empty ADD COLUMN c INT DEFAULT 7".to_string(),
    )
    .await;
    assert!(status.is_success(), "{status}: {body}");
}

/// A UNIQUE that an ALTER TABLE adds must hold for the rows as the statement leaves them, and is
/// checked before anything is written: an added column's DEFAULT that gives two rows the same
/// value, or a constraint over columns that hold the same values, refuses the statement with
/// PostgreSQL's `23505` and its message, and the table is as it was. NULL more than once is no
/// duplicate, and a DEFAULT that differs per row passes. The expected answers are PostgreSQL 19's.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_unique_added_with_a_default_or_a_constraint_holds_for_the_rows() {
    let server = PgwireTestServer::start().await.expect("server start");
    let client = connect(&server).await;
    let with_default = unique("dud");
    let named = unique("dun");
    let many = unique("dum");
    let nulls = unique("duz");
    let per_row = unique("dup");
    client
        .batch_execute(&format!(
            "CREATE TABLE {with_default} (id INT PRIMARY KEY);
             INSERT INTO {with_default} VALUES (1), (2);
             CREATE TABLE {named} (id INT PRIMARY KEY, email TEXT);
             INSERT INTO {named} VALUES (1, 'x'), (2, 'x');
             CREATE TABLE {many} (id INT PRIMARY KEY, a INT, b TEXT);
             INSERT INTO {many} VALUES (1, 1, 'x'), (2, 1, 'x');
             CREATE TABLE {nulls} (id INT PRIMARY KEY, email TEXT);
             INSERT INTO {nulls} VALUES (1, NULL), (2, NULL), (3, 'y');
             CREATE TABLE {per_row} (id INT PRIMARY KEY);
             INSERT INTO {per_row} VALUES (1), (2)"
        ))
        .await
        .unwrap_or_else(|e| panic!("{}", coded(&e)));
    async fn table_as_it_is(
        client: &tokio_postgres::Client,
        table: &str,
    ) -> (Vec<String>, Vec<Vec<Option<String>>>) {
        simple_answer(client, &format!("SELECT * FROM {table} ORDER BY id")).await
    }
    let key = "Key (email)=(x) is duplicated.";
    for (table, statement, index, detail) in [
        (
            &with_default,
            format!("ALTER TABLE {with_default} ADD COLUMN email TEXT UNIQUE DEFAULT 'x'"),
            format!("{with_default}_email_key"),
            key,
        ),
        (
            &named,
            format!("ALTER TABLE {named} ADD CONSTRAINT email_key UNIQUE (email)"),
            "email_key".to_string(),
            key,
        ),
        (
            &named,
            format!("ALTER TABLE {named} ADD UNIQUE (email)"),
            format!("{named}_email_key"),
            key,
        ),
        (
            &many,
            format!("ALTER TABLE {many} ADD CONSTRAINT p UNIQUE (a, b)"),
            "p".to_string(),
            "Key (a, b)=(1, x) is duplicated.",
        ),
    ] {
        let was = table_as_it_is(&client, table).await;
        let error = client
            .batch_execute(&statement)
            .await
            .err()
            .unwrap_or_else(|| panic!("{statement}: accepted"));
        let got = coded(&error);
        assert!(got.starts_with("[23505] "), "{statement}: {got}");
        assert!(
            got.contains(&format!("could not create unique index \"{index}\"")),
            "{statement}: {got}"
        );
        assert!(got.contains(detail), "{statement}: {got}");
        assert_eq!(
            table_as_it_is(&client, table).await,
            was,
            "{statement} changed the table"
        );
    }

    client
        .batch_execute(&format!(
            "ALTER TABLE {nulls} ADD CONSTRAINT email_key UNIQUE (email);
             ALTER TABLE {per_row} ADD COLUMN u UUID UNIQUE DEFAULT gen_random_uuid()"
        ))
        .await
        .unwrap_or_else(|e| {
            panic!(
                "NULL more than once, and a DEFAULT for each row: {}",
                coded(&e)
            )
        });
    let mut wrong = Vec::new();
    refused_with(
        &client,
        format!("INSERT INTO {nulls} VALUES (4, 'y')"),
        "23505",
        &mut wrong,
    )
    .await;
    let (_, rows) =
        simple_answer(&client, &format!("SELECT count(DISTINCT u) FROM {per_row}")).await;
    if rows != [[Some("2".to_string())]] {
        wrong.push(format!("a UUID for each row: {rows:?}"));
    }
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

/// [`still_waiting`] for one statement of REST SQL.
async fn rest_still_waiting(
    rest_port: u16,
    sql: String,
) -> tokio::task::JoinHandle<(reqwest::StatusCode, String)> {
    let waiting = tokio::spawn(rest_sql(rest_port, sql.clone()));
    sleep(Duration::from_millis(1500)).await;
    assert!(!waiting.is_finished(), "{sql}: the statement did not wait");
    waiting
}

/// One round. `holder` opens a transaction that has set `n` of the row. An ALTER TABLE over
/// pgwire, and behind it an upsert over REST, wait for it; the transaction ends and both go
/// on. The upsert's answer, and the table as it is afterwards.
async fn alter_and_upsert_after_a_transaction(
    server: &PgwireTestServer,
    holder: &tokio_postgres::Client,
    table: &str,
    n: u8,
    statement: &str,
    upsert: &str,
) -> (reqwest::StatusCode, String, Vec<Vec<Option<String>>>) {
    holder.batch_execute("BEGIN").await.expect("BEGIN");
    holder
        .batch_execute(&format!("UPDATE {table} SET n = {n} WHERE id = 1"))
        .await
        .expect("the transaction's write");
    let altering = still_waiting(
        connect(server).await,
        format!("ALTER TABLE {table} {statement}"),
    )
    .await;
    let upserting = rest_still_waiting(server.rest_port, upsert.replace("{table}", table)).await;
    holder.batch_execute("COMMIT").await.expect("COMMIT");
    altering
        .await
        .expect("the task")
        .unwrap_or_else(|e| panic!("the ALTER: {e}"));
    let answer = upserting.await.expect("the task");
    let (_, rows) = simple_answer(holder, &format!("SELECT * FROM {table} ORDER BY id")).await;
    (answer.0, answer.1, rows)
}

/// An upsert over REST that waited for its lock reads the table's definition after the wait, as
/// an INSERT does: it writes by the definition an ALTER TABLE that waited before it has left.
/// By reading, REST reaches the upsert before any lock; over pgwire the same statement showed
/// nothing on the code before.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_upsert_reads_the_definition_after_its_lock() {
    let server = PgwireTestServer::start().await.expect("server start");
    let holder = connect(&server).await;
    let table = unique("duu");
    holder
        .batch_execute(&format!(
            "CREATE TABLE {table} (id INT PRIMARY KEY, n INT);
             INSERT INTO {table} VALUES (1, 1)"
        ))
        .await
        .unwrap_or_else(|e| panic!("{}", coded(&e)));

    // An added column with a DEFAULT: the row the upsert replaces has it.
    let (status, body, rows) = alter_and_upsert_after_a_transaction(
        &server,
        &holder,
        &table,
        2,
        "ADD COLUMN c INT NOT NULL DEFAULT 7",
        "INSERT INTO {table} (id, n) VALUES (1, 5) ON CONFLICT (id) DO UPDATE SET n = 5",
    )
    .await;
    assert!(status.is_success(), "the upsert: {status} {body}");
    let text = |value: &str| Some(value.to_string());
    assert_eq!(rows, [[text("1"), text("5"), text("7")]]);

    // A UNIQUE that is added: the row the upsert would write is checked against it.
    let (status, body, rows) = alter_and_upsert_after_a_transaction(
        &server,
        &holder,
        &table,
        3,
        "ADD CONSTRAINT n_key UNIQUE (n)",
        "INSERT INTO {table} (id, n) VALUES (2, 3) ON CONFLICT (id) DO NOTHING",
    )
    .await;
    assert_eq!(status, reqwest::StatusCode::CONFLICT, "the upsert: {body}");
    assert!(body.contains("23505"), "the upsert: {body}");
    let text = |value: &str| Some(value.to_string());
    assert_eq!(rows, vec![vec![text("1"), text("3"), text("7")]]);
}
