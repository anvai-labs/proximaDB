//! TD-PGEXT-1: the extended query protocol must Describe relational SELECTs
//! truthfully and accept bound parameters, so real drivers (JDBC, asyncpg,
//! psycopg 3, tokio-postgres) can read a table.
//!
//! Before this, `Describe(statement)` reported zero result columns for a
//! relational SELECT (only the pgvector shape was described) while Execute
//! suppressed its own RowDescription — so every driver that prepares a
//! statement saw a width-0 description and then N-column DataRows:
//! asyncpg "the number of columns in the result row (2) is different from
//! what was described (0)", psql \bind "unexpected field count in \"D\"
//! message". Every `$N` was also described as text, so typed parameters were
//! rejected client-side.
//!
//! Drives tokio-postgres `query()` / `prepare()` / `prepare_typed()`, and a
//! raw-wire Describe(portal) flow (what libpq — psql `\bind`, psycopg 3 — and
//! pgjdbc send), against relational and pgvector tables. The differential
//! test pins the core invariant: for every shape, the extended protocol's
//! Describe equals the simple protocol's RowDescription, or is empty.

use std::time::Duration;

use tokio::time::sleep;

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::TestPgServer as PgServer;
use pg_server::db_err as explain_err;

async fn connect(server: &PgServer) -> tokio_postgres::Client {
    server.connect().await.expect("tokio-postgres connect")
}

async fn seed(client: &tokio_postgres::Client) {
    for sql in [
        "CREATE TABLE menu_items (id INT PRIMARY KEY, name TEXT, price NUMERIC, ok BOOLEAN)",
        "INSERT INTO menu_items VALUES (1, 'a', 1.5, true), (2, 'b', 70, false)",
    ] {
        client
            .simple_query(sql)
            .await
            .unwrap_or_else(|e| panic!("seed `{sql}`: {}", explain_err(&e)));
    }
}

/// Column names of the simple protocol's RowDescription for `sql`, or `None`
/// when the simple protocol errors on it.
async fn simple_columns(client: &tokio_postgres::Client, sql: &str) -> Option<Vec<String>> {
    let messages = client.simple_query(sql).await.ok()?;
    messages.iter().find_map(|m| match m {
        tokio_postgres::SimpleQueryMessage::RowDescription(columns) => {
            Some(columns.iter().map(|c| c.name().to_string()).collect())
        }
        _ => None,
    })
}

/// Describe(statement) reports the real, typed columns — including `SELECT *`
/// — and binary-format rows decode with those types.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn extended_protocol_reads_relational_tables_e2e() {
    let server = PgServer::start().await.expect("server start");
    let client = connect(&server).await;
    seed(&client).await;

    let stmt = client
        .prepare("SELECT id, name FROM menu_items ORDER BY id")
        .await
        .unwrap_or_else(|e| panic!("prepare: {}", explain_err(&e)));
    let cols: Vec<(String, tokio_postgres::types::Type)> = stmt
        .columns()
        .iter()
        .map(|c| (c.name().to_string(), c.type_().clone()))
        .collect();
    assert_eq!(
        cols,
        vec![
            ("id".to_string(), tokio_postgres::types::Type::INT4),
            ("name".to_string(), tokio_postgres::types::Type::TEXT),
        ]
    );
    let rows = client
        .query(&stmt, &[])
        .await
        .unwrap_or_else(|e| panic!("query: {}", explain_err(&e)));
    let ids: Vec<i32> = rows.iter().map(|r| r.get(0)).collect();
    assert_eq!(ids, vec![1, 2]);
    let names: Vec<String> = rows.iter().map(|r| r.get(1)).collect();
    assert_eq!(names, vec!["a".to_string(), "b".to_string()]);

    // SELECT * is described from the table schema, in table order.
    let star = client
        .query("SELECT * FROM menu_items WHERE id = 1", &[])
        .await
        .unwrap_or_else(|e| panic!("select *: {}", explain_err(&e)));
    assert_eq!(star.len(), 1);
    let star_names: Vec<&str> = star[0].columns().iter().map(|c| c.name()).collect();
    assert_eq!(star_names, vec!["id", "name", "price", "ok"]);
    assert_eq!(star[0].get::<_, i32>(0), 1);
    assert_eq!(star[0].get::<_, String>(1), "a");
    assert!(star[0].get::<_, bool>(3));

    // count(*) routes through the relational pipeline and is int8.
    let n = client
        .query_one("SELECT count(*) FROM menu_items", &[])
        .await
        .unwrap_or_else(|e| panic!("count: {}", explain_err(&e)))
        .get::<_, i64>(0);
    assert_eq!(n, 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn legacy_select_preserves_aliases_and_applies_bound_limits_e2e() {
    let server = PgServer::start().await.expect("server start");
    let client = connect(&server).await;
    seed(&client).await;

    let sql = "SELECT id AS \"NOW() FROM ignored\" FROM menu_items\nORDER\tBY \"NOW() FROM ignored\" DESC";
    assert_eq!(
        simple_columns(&client, sql).await,
        Some(vec!["NOW() FROM ignored".into()])
    );
    let prepared = client
        .prepare_typed(
            &format!("{sql} LIMIT $1"),
            &[tokio_postgres::types::Type::INT8],
        )
        .await
        .expect("prepare LIMIT parameter");
    assert_eq!(prepared.columns()[0].name(), "NOW() FROM ignored");

    let rows = client
        .query(&prepared, &[&1_i64])
        .await
        .expect("bound LIMIT 1");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get::<_, i32>(0), 2);
    let rows = client
        .query(&prepared, &[&0_i64])
        .await
        .expect("bound LIMIT 0");
    assert!(rows.is_empty());

    let sql = "SELECT id FROM menu_items ORDER BY id LIMIT +1";
    let messages = client
        .simple_query(sql)
        .await
        .expect("simple SELECT with signed LIMIT");
    let ids: Vec<_> = messages
        .iter()
        .filter_map(|message| match message {
            tokio_postgres::SimpleQueryMessage::Row(row) => Some(row.get(0)),
            _ => None,
        })
        .collect();
    assert_eq!(ids, [Some("1")]);

    let row = client
        .query_one(sql, &[])
        .await
        .expect("extended SELECT with signed LIMIT");
    assert_eq!(row.columns()[0].name(), "id");
    assert_eq!(*row.columns()[0].type_(), tokio_postgres::types::Type::INT4);
    assert_eq!(row.get::<_, i32>(0), 1);

    // PostgreSQL 19.0 resolves `+` on an open parameter as an operator and
    // types it double precision (the oracle: `SELECT 1 LIMIT +$1` is 701);
    // LIMIT then takes the value as bigint.
    let prepared = client
        .prepare("SELECT id FROM menu_items ORDER BY id LIMIT +$1")
        .await
        .expect("prepare signed LIMIT parameter");
    assert_eq!(prepared.params(), &[tokio_postgres::types::Type::FLOAT8]);
    let row = client
        .query_one(&prepared, &[&1.0_f64])
        .await
        .expect("bound signed LIMIT 1");
    assert_eq!(row.get::<_, i32>(0), 1);
    let rows = client
        .query(&prepared, &[&None::<f64>])
        .await
        .expect("bound signed LIMIT NULL");
    assert_eq!(
        rows.iter()
            .map(|row| row.get::<_, i32>(0))
            .collect::<Vec<_>>(),
        [1, 2]
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn legacy_select_refuses_shapes_it_cannot_execute_e2e() {
    let server = PgServer::start().await.expect("server start");
    let client = connect(&server).await;
    seed(&client).await;
    client
        .simple_query(r#"CREATE TABLE order_case (id INT PRIMARY KEY, "Score" INT)"#)
        .await
        .expect("create order case fixture");
    for sql in [
        "SELECT id + 1 FROM menu_items",
        "SELECT id FROM menu_items OFFSET 1",
        "SELECT id FROM menu_items WHERE id = ANY(ARRAY[1, 2])",
        "SELECT id FROM menu_items WHERE wrong.id = 2",
        "SELECT id FROM menu_items FOR UPDATE",
        "SELECT id FROM menu_items TABLESAMPLE BERNOULLI (0)",
        "SELECT id FROM ONLY menu_items",
        "SELECT count(*) FROM ONLY menu_items",
        r#"SELECT t."Score" FROM order_case t ORDER BY t.score"#,
    ] {
        let error = client
            .simple_query(sql)
            .await
            .expect_err("simple SELECT should refuse");
        assert_eq!(
            error.code().map(|code| code.code()),
            Some("0A000"),
            "{sql}: {error}"
        );
        let error = client
            .query(sql, &[])
            .await
            .expect_err("extended SELECT should refuse");
        assert_eq!(
            error.code().map(|code| code.code()),
            Some("0A000"),
            "{sql}: {error}"
        );
    }
    client
        .query("SELECT t.score FROM order_case t ORDER BY t.score", &[])
        .await
        .expect("an unquoted projection proves the folded source name");
    let row = client
        .query_one(r#"SELECT t."id" FROM menu_items t WHERE id = 2"#, &[])
        .await
        .expect("point lookup after a refusal");
    assert_eq!(row.get::<_, i32>(0), 2);
    for sql in [
        "SELECT t.id FROM menu_items t WHERE t.ID = '02'",
        "SELECT id FROM menu_items WHERE ID = '02'",
    ] {
        let row = client.query_one(sql, &[]).await.expect(sql);
        assert_eq!(row.get::<_, i32>(0), 2);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bigint_predicates_distinguish_adjacent_keys_e2e() {
    let server = PgServer::start().await.expect("server start");
    let client = connect(&server).await;
    client
        .batch_execute(
            "CREATE TABLE large_keys (id BIGINT PRIMARY KEY, label TEXT);\n\
             INSERT INTO large_keys VALUES (9007199254740992, 'low'), (9007199254740993, 'high')",
        )
        .await
        .expect("seed adjacent BIGINT keys");

    for predicate in [
        "id = 9007199254740992",
        "id = '09007199254740992'",
        "id = 9007199254740992.0::numeric",
        "id = 9007199254740992::bigint",
        "id = 9007199254740992::int8",
        "id = BIGINT '9007199254740992'",
        "id = -(-9007199254740992.0)",
        "id IN (9007199254740992)",
        "id < 9007199254740993",
        "id BETWEEN 9007199254740991.9 AND 9007199254740992.1",
    ] {
        let sql = format!("SELECT id FROM large_keys WHERE {predicate}");
        let messages = client
            .simple_query(&sql)
            .await
            .expect("simple BIGINT query");
        let ids: Vec<_> = messages
            .iter()
            .filter_map(|message| match message {
                tokio_postgres::SimpleQueryMessage::Row(row) => row.get(0),
                _ => None,
            })
            .collect();
        assert_eq!(ids, ["9007199254740992"], "{sql}");
    }

    let visible = client
        .query(
            "SELECT id FROM large_keys WHERE id < 'Infinity'::numeric ORDER BY id",
            &[],
        )
        .await
        .expect("explicit NUMERIC infinity is ordered above both BIGINT keys");
    assert_eq!(
        visible
            .iter()
            .map(|row| row.get::<_, i64>(0))
            .collect::<Vec<_>>(),
        [9_007_199_254_740_992, 9_007_199_254_740_993],
    );
    for sql in [
        "SELECT id FROM large_keys WHERE id < 'NaN'",
        "SELECT id FROM large_keys WHERE id > -('-32768'::int2)",
        "SELECT id FROM large_keys WHERE id > -('-9223372036854775808'::int8)",
    ] {
        client.simple_query(sql).await.expect_err(sql);
    }

    let statement = client
        .prepare_typed(
            "SELECT id FROM large_keys WHERE id = $1::int8",
            &[tokio_postgres::types::Type::INT8],
        )
        .await
        .expect("prepare BIGINT comparison");
    let row = client
        .query_one(&statement, &[&9_007_199_254_740_993_i64])
        .await
        .expect("one adjacent key via extended Bind");
    assert_eq!(row.get::<_, i64>(0), 9_007_199_254_740_993);

    let changed = client
        .execute(
            "UPDATE large_keys SET label = 'selected' WHERE id = '09007199254740992'",
            &[],
        )
        .await
        .expect("update only the matching BIGINT key");
    assert_eq!(changed, 1);
    let surviving = client
        .query_one(
            "SELECT label FROM large_keys WHERE id = 9007199254740993",
            &[],
        )
        .await
        .expect("adjacent key remains readable");
    assert_eq!(surviving.get::<_, &str>(0), "high");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn close_float_and_decimal_predicates_do_not_merge_keys_e2e() {
    let server = PgServer::start().await.expect("server start");
    let client = connect(&server).await;
    for (name, data_type, low, high, predicate) in [
        ("float_keys", "DOUBLE PRECISION", "0", "1e-17", "id = 0"),
        (
            "decimal_keys",
            "DECIMAL(20,2)",
            "'9007199254740992'",
            "'9007199254740993'",
            "id < 9007199254740992.1",
        ),
    ] {
        let sql = format!("CREATE TABLE {name} (id {data_type} PRIMARY KEY, label TEXT)");
        client
            .simple_query(&sql)
            .await
            .expect("create numeric test table");
        let sql = format!("INSERT INTO {name} VALUES ({low}, 'low'), ({high}, 'high')");
        client
            .simple_query(&sql)
            .await
            .expect("seed close numeric keys");

        let sql = format!("SELECT label FROM {name} WHERE {predicate}");
        let row = client
            .query_one(&sql, &[])
            .await
            .expect("one matching numeric key");
        assert_eq!(row.get::<_, &str>(0), "low", "{sql}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn numeric_casts_do_not_reinterpret_text_primary_keys_e2e() {
    let server = PgServer::start().await.expect("server start");
    let client = connect(&server).await;
    client
        .batch_execute(
            "CREATE TABLE text_keys (id TEXT PRIMARY KEY);
\
             INSERT INTO text_keys VALUES ('01'), ('1')",
        )
        .await
        .expect("seed distinct textual keys");

    for sql in [
        "SELECT id FROM text_keys WHERE id = '01'::integer",
        "SELECT id FROM text_keys WHERE id = +1",
        "SELECT id FROM text_keys WHERE id = INTEGER '01'",
        "SELECT id FROM text_keys WHERE id IN ('01', '01'::numeric)",
        "DELETE FROM text_keys WHERE id = '01'::integer",
        "DELETE FROM text_keys WHERE id = +1",
        "DELETE FROM text_keys WHERE id = INTEGER '01'",
    ] {
        client.simple_query(sql).await.expect_err(sql);
    }
    let rows = client
        .query("SELECT id FROM text_keys ORDER BY id", &[])
        .await
        .expect("the mismatch did not mutate either key");
    assert_eq!(
        rows.iter()
            .map(|row| row.get::<_, &str>(0))
            .collect::<Vec<_>>(),
        ["01", "1"]
    );
}

/// Clients that send parameter OIDs at Parse (JDBC, Npgsql, psycopg 3,
/// `prepare_typed`) get the same description, and bound parameters work.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn extended_protocol_bound_parameters_e2e() {
    let server = PgServer::start().await.expect("server start");
    let client = connect(&server).await;
    seed(&client).await;

    let typed = client
        .prepare_typed(
            "SELECT id, name FROM menu_items WHERE name = $1",
            &[tokio_postgres::types::Type::TEXT],
        )
        .await
        .unwrap_or_else(|e| panic!("prepare_typed: {}", explain_err(&e)));
    assert_eq!(
        typed.columns().len(),
        2,
        "client-typed Parse is described too"
    );
    let row = client
        .query_one(&typed, &[&"b"])
        .await
        .unwrap_or_else(|e| panic!("typed param: {}", explain_err(&e)));
    assert_eq!(row.get::<_, i32>(0), 2);

    let name = client
        .query_one("SELECT name FROM menu_items WHERE name = $1", &[&"a"])
        .await
        .unwrap_or_else(|e| panic!("inferred param: {}", explain_err(&e)))
        .get::<_, String>(0);
    assert_eq!(name, "a");
}

/// The core invariant: Describe never advertises a shape Execute does not
/// stream. For each shape, extended Describe equals the simple protocol's
/// RowDescription, or is empty (unknown). Where it is non-empty, the rows
/// must decode in binary through the same statement.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn describe_matches_the_simple_protocol_e2e() {
    let server = PgServer::start().await.expect("server start");
    let client = connect(&server).await;
    seed(&client).await;

    let shapes = [
        "SELECT id, name FROM menu_items",
        "SELECT name, id FROM menu_items",
        "SELECT * FROM menu_items",
        "SELECT id FROM menu_items WHERE name = 'a'",
        "SELECT id, name FROM menu_items ORDER BY id DESC",
        "SELECT id, name FROM menu_items LIMIT 1",
        "SELECT NAME FROM menu_items",
        "SELECT menu_items.name FROM menu_items",
        "SELECT name AS label FROM menu_items",
        "SELECT ok FROM menu_items",
        "SELECT price FROM menu_items",
        "SELECT count(*) FROM menu_items",
        "SELECT count(id) FROM menu_items",
        "SELECT count(*) AS n FROM menu_items",
        "SELECT name, count(*) FROM menu_items GROUP BY name",
        "SELECT sum(id) FROM menu_items",
        "SELECT max(id), count(*) FROM menu_items",
        "SELECT id FROM menu_items WHERE id IN (SELECT id FROM menu_items)",
        "SELECT DISTINCT name FROM menu_items",
        "SELECT count(*) FROM doc_users",
        "SELECT count(*) FROM log_events",
        "SELECT 1",
        "SELECT version()",
        "SELECT current_schema()",
        "SELECT table_name FROM information_schema.tables",
    ];
    let mut compared = Vec::new();
    for sql in shapes {
        let Some(simple) = simple_columns(&client, sql).await else {
            continue; // the simple protocol rejects it; nothing to compare
        };
        let stmt = match client.prepare(sql).await {
            Ok(stmt) => stmt,
            Err(e) => panic!("prepare `{sql}`: {}", explain_err(&e)),
        };
        let described: Vec<String> = stmt
            .columns()
            .iter()
            .map(|c| c.name().to_string())
            .collect();
        if described.is_empty() {
            continue; // unknown: the pre-TD-PGEXT-1 behavior, allowed
        }
        assert_eq!(
            described, simple,
            "`{sql}`: extended Describe must match the simple RowDescription"
        );
        let rows = client
            .query(&stmt, &[])
            .await
            .unwrap_or_else(|e| panic!("query `{sql}`: {}", explain_err(&e)));
        for row in &rows {
            assert_eq!(row.len(), described.len(), "`{sql}`: DataRow width");
        }
        compared.push(sql);
    }
    eprintln!("compared {} shapes: {compared:?}", compared.len());
    // Guard against a vacuous pass: the shapes this fix describes must be
    // compared, not skipped as unknown.
    for must in [
        "SELECT id, name FROM menu_items",
        "SELECT * FROM menu_items",
        "SELECT NAME FROM menu_items",
        "SELECT name AS label FROM menu_items",
        "SELECT count(*) FROM menu_items",
        "SELECT name, count(*) FROM menu_items GROUP BY name",
    ] {
        assert!(
            compared.contains(&must),
            "`{must}` must be described and compared"
        );
    }
}

/// An Execute-time error is a SQL error; the connection survives it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn execute_error_keeps_the_connection_e2e() {
    let server = PgServer::start().await.expect("server start");
    let client = connect(&server).await;
    seed(&client).await;

    let failed = client
        .query("SELECT no_such_column FROM menu_items", &[])
        .await;
    assert!(failed.is_err(), "an unknown column must fail");
    assert!(
        !client.is_closed(),
        "an Execute error must not close the connection"
    );
    let n = client
        .query_one("SELECT count(*) FROM menu_items", &[])
        .await
        .unwrap_or_else(|e| panic!("after error: {}", explain_err(&e)))
        .get::<_, i64>(0);
    assert_eq!(n, 2);
}

/// One frontend message: tag, length, body.
fn message(tag: u8, body: &[u8]) -> Vec<u8> {
    let mut out = vec![tag];
    out.extend_from_slice(&((body.len() as i32 + 4).to_be_bytes()));
    out.extend_from_slice(body);
    out
}

async fn read_message(stream: &mut tokio::net::TcpStream) -> (u8, Vec<u8>) {
    use tokio::io::AsyncReadExt;
    let tag = stream.read_u8().await.expect("tag");
    let len = stream.read_i32().await.expect("len") as usize;
    let mut body = vec![0u8; len - 4];
    stream.read_exact(&mut body).await.expect("body");
    (tag, body)
}

/// A raw protocol-3.0 connection, past startup (ReadyForQuery received).
async fn raw_connect(server: &PgServer) -> tokio::net::TcpStream {
    use tokio::io::AsyncWriteExt;
    let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", server.pg_port))
        .await
        .expect("raw connect");
    let mut startup = Vec::new();
    startup.extend_from_slice(&196_608i32.to_be_bytes());
    for (key, value) in [("user", "postgres"), ("database", "proximadb")] {
        startup.extend_from_slice(key.as_bytes());
        startup.push(0);
        startup.extend_from_slice(value.as_bytes());
        startup.push(0);
    }
    startup.push(0);
    let mut framed = ((startup.len() as i32 + 4).to_be_bytes()).to_vec();
    framed.extend_from_slice(&startup);
    stream.write_all(&framed).await.expect("startup");
    while read_message(&mut stream).await.0 != b'Z' {}
    stream
}

// One Execute round: Execute(portal, max_rows) + Sync, collecting message
// tags up to ReadyForQuery. Returns (data_row_count, saw_portal_suspended,
// saw_command_complete, first_row_bytes).
async fn execute_round(
    stream: &mut tokio::net::TcpStream,
    max_rows: i32,
) -> (usize, bool, bool, Option<Vec<u8>>) {
    use tokio::io::AsyncWriteExt;
    // Execute body: portal name as a cstring (the unnamed portal is ONE
    // 0 byte) followed by the i32 row budget — 5 bytes total, matching
    // parse_bind_execute's `[0, 0,0,0,0]`.
    let mut frame = vec![0u8];
    frame.extend_from_slice(&max_rows.to_be_bytes());
    let mut out = message(b'E', &frame);
    out.extend(message(b'S', &[]));
    stream.write_all(&out).await.expect("execute+sync");
    let mut data_rows = 0usize;
    let mut first_row: Option<Vec<u8>> = None;
    let (mut suspended, mut complete) = (false, false);
    loop {
        let (tag, body) = read_message(stream).await;
        match tag {
            b'D' => {
                if first_row.is_none() {
                    first_row = Some(body);
                }
                data_rows += 1;
            }
            b's' => suspended = true,
            b'C' => complete = true,
            b'Z' => break,
            _ => {}
        }
    }
    (data_rows, suspended, complete, first_row)
}

/// Parse + Bind (no parameters, text results) + Execute on the unnamed
/// statement/portal.
fn parse_bind_execute(sql: &str) -> Vec<u8> {
    let mut parse = vec![0u8];
    parse.extend_from_slice(sql.as_bytes());
    parse.push(0);
    parse.extend_from_slice(&0i16.to_be_bytes());
    let mut bind = vec![0u8, 0u8];
    bind.extend_from_slice(&0i16.to_be_bytes());
    bind.extend_from_slice(&0i16.to_be_bytes());
    bind.extend_from_slice(&0i16.to_be_bytes());
    let mut out = message(b'P', &parse);
    out.extend(message(b'B', &bind));
    out.extend(message(b'E', &[0, 0, 0, 0, 0]));
    out
}

/// TD-PGPORTAL-1: `Execute(max_rows)` must page the LEGACY single-table
/// reader with PortalSuspended. `SELECT *` (wildcard projection) is declined
/// by `pipeline_projection`, so this portal lands on the legacy reader — the
/// one route that ignored the row budget: before the fix the first Execute
/// streamed EVERY row plus CommandComplete, and a subsequent Execute RE-RAN
/// the query (duplicate rows for any JDBC fetch-size / asyncpx client). The
/// full paging contract: Execute(1) -> one DataRow + PortalSuspended;
/// Execute(1) -> one DataRow + PortalSuspended; Execute(0) ("no limit" =
/// drain the remainder) -> remaining rows + CommandComplete — and the TOTAL
/// across pages is exactly the table's row count, never a re-run's duplicate.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn execute_max_rows_pages_the_legacy_reader_e2e() {
    use tokio::io::AsyncWriteExt;

    let server = PgServer::start().await.expect("server start");
    let client = connect(&server).await;
    seed(&client).await; // menu_items: exactly 2 rows

    let mut stream = raw_connect(&server).await;

    // Parse + Bind once; the (unnamed) portal persists across Execute+Sync
    // rounds until the next Bind, exactly like a JDBC fetch-size cursor.
    let sql = "SELECT * FROM menu_items";
    let mut parse = vec![0u8];
    parse.extend_from_slice(sql.as_bytes());
    parse.push(0);
    parse.extend_from_slice(&0i16.to_be_bytes());
    let mut bind = vec![0u8, 0u8];
    bind.extend_from_slice(&0i16.to_be_bytes());
    bind.extend_from_slice(&0i16.to_be_bytes());
    bind.extend_from_slice(&0i16.to_be_bytes());
    let mut out = message(b'P', &parse);
    out.extend(message(b'B', &bind));
    out.extend(message(b'S', &[]));
    stream.write_all(&out).await.expect("parse+bind+sync");

    // Drain to ReadyForQuery (ParseComplete, BindComplete, ReadyForQuery).
    loop {
        let (tag, _) = read_message(&mut stream).await;
        if tag == b'Z' {
            break;
        }
    }

    // Page 1: exactly one row, then PortalSuspended — NOT CommandComplete.
    let (rows, suspended, complete, page1_row) = execute_round(&mut stream, 1).await;
    assert_eq!(rows, 1, "Execute(max_rows=1) must emit exactly one row");
    assert!(
        suspended && !complete,
        "with rows remaining the page must end PortalSuspended, not CommandComplete"
    );

    // Page 2: max_rows=0 drains the remainder and COMPLETES — the round
    // that used to take the non-paging branch and RE-RUN the query, serving
    // both rows AGAIN as duplicates. Exactly one row here proves it drained
    // the cursor instead of re-executing.
    let (rows, suspended, complete, page2_row) = execute_round(&mut stream, 0).await;
    assert_eq!(
        rows, 1,
        "max_rows=0 must drain exactly the one remaining row"
    );
    assert!(complete && !suspended, "the drain ends in CommandComplete");
    assert_ne!(
        page1_row, page2_row,
        "the drained row must be the OTHER row, not a re-serve of page 1's"
    );
    assert!(!client.is_closed());
}

/// TD-PGPORTAL-1 follow-up (E0 governance): a budgeted portal SELECT must
/// pass the SAME rate limiter every other pgwire query passes. The portal
/// fast-paths return before `execute_query_with_controls`, so the row-budget
/// path was the one query shape that never checked (or consumed) quota: a
/// client could page unboundedly while a simple-query peer gets 53400s.
/// nextest runs each test in its own process, so the env var is contained.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn budgeted_portal_selects_are_rate_limited_e2e() {
    use tokio::io::AsyncWriteExt;

    // The pgwire-accuracy CI lane runs this file as ONE shared process with
    // --test-threads=1 (the exact mode that bit the atomic-commit fault env),
    // so the variable MUST NOT outlive this test: every later test boots its
    // own server, and a leaked RPM=3 would 53400 them all. The guard removes
    // it on drop — including on assert-panic (unwind) — before the next
    // test's server is constructed.
    struct ScopedEnv(&'static str);
    impl Drop for ScopedEnv {
        fn drop(&mut self) {
            // SAFETY: runs at test end, before the NEXT test's server exists;
            // within this test, the only env readers are server threads built
            // after the set and torn down before the drop.
            unsafe { std::env::remove_var(self.0) };
        }
    }
    // SAFETY (the set itself): the server (the only env reader) is built
    // strictly after this line; same pattern the atomic-commit harness uses
    // for its fault gate.
    let _scoped = ScopedEnv("PROXIMADB_PGWIRE_RATE_LIMIT_RPM");
    unsafe { std::env::set_var("PROXIMADB_PGWIRE_RATE_LIMIT_RPM", "3") };
    //
    // Quota arithmetic: the limiter meters EVERY statement (DDL included) —
    // seed = CREATE + INSERT = 2 tokens, the first simple SELECT = token 3.
    // RPM=3 leaves both proof arms over quota. (The tokio-postgres handshake
    // consumes none: with RPM=3 the CREATE below is the first metered call.)
    let server = PgServer::start().await.expect("server start");
    let client = connect(&server).await;
    seed(&client).await;

    // Token 3 (seed consumed 1-2): still within quota.
    client
        .simple_query("SELECT * FROM menu_items")
        .await
        .expect("the first SELECT is within quota");

    // Query 2 (simple protocol): over quota — proves the limiter is armed
    // and this client's IP is subject to it.
    let over = client.simple_query("SELECT * FROM menu_items").await;
    let err = over.expect_err("the second query must be over quota");
    assert_eq!(
        err.code().map(|c| c.code()),
        Some("53400"),
        "over-quota is 53400: {}",
        explain_err(&err)
    );
    // The errored simple query leaves the connection usable.
    assert!(!client.is_closed());

    // Query 3 — a BUDGETED portal SELECT (the fast path): must be refused by
    // the same limiter, not silently serve rows.
    let mut stream = raw_connect(&server).await;
    // NOTE: raw_connect is a SECOND connection (same peer IP: 127.0.0.1).
    let sql = "SELECT * FROM menu_items";
    let mut parse = vec![0u8];
    parse.extend_from_slice(sql.as_bytes());
    parse.push(0);
    parse.extend_from_slice(&0i16.to_be_bytes());
    let mut bind = vec![0u8, 0u8];
    bind.extend_from_slice(&0i16.to_be_bytes());
    bind.extend_from_slice(&0i16.to_be_bytes());
    bind.extend_from_slice(&0i16.to_be_bytes());
    let mut out = message(b'P', &parse);
    out.extend(message(b'B', &bind));
    out.extend(message(b'S', &[]));
    stream.write_all(&out).await.expect("parse+bind+sync");
    loop {
        let (tag, _) = read_message(&mut stream).await;
        if tag == b'Z' {
            break;
        }
    }

    let (rows, _, _, _) = execute_round(&mut stream, 1).await;
    assert_eq!(
        rows, 0,
        "an over-quota budgeted portal SELECT must serve NO rows (53400)"
    );

    // The UNBUDGETED arm (max_rows=0 — tokio-postgres/asyncpg/libpq's
    // default shape): it takes the fall-through, which must ALSO arrive
    // metered. Review round 2 caught this arm going unmetered when the
    // check sat inside the max_rows>0 gate.
    let (rows, _, _, _) = execute_round(&mut stream, 0).await;
    assert_eq!(
        rows, 0,
        "an over-quota UNBUDGETED portal SELECT must serve NO rows (53400)"
    );
}

/// TD-PGPORTAL-1 (review round 1, finding 1): a budgeted portal must honor
/// the SQL LIMIT, not just the Execute budget — with an ORDER BY the fetch
/// retrieves every matching row (sort-then-truncate semantics) and the
/// portal used to stream past the LIMIT forever: Execute(1) pages would
/// keep yielding rows until the TABLE ran out, not the LIMIT.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn budgeted_portal_honors_the_sql_limit_with_order_by_e2e() {
    use tokio::io::AsyncWriteExt;
    use tokio_postgres::types::Type;

    let server = PgServer::start().await.expect("server start");
    let client = connect(&server).await;
    seed(&client).await;
    client
        .simple_query("INSERT INTO menu_items VALUES (3, 'c', 0, true)")
        .await
        .expect("third row beyond LIMIT");

    let mut stream = raw_connect(&server).await;
    let sql = "SELECT * FROM menu_items ORDER BY id LIMIT $1";
    let mut parse = vec![0u8];
    parse.extend_from_slice(sql.as_bytes());
    parse.push(0);
    parse.extend_from_slice(&1i16.to_be_bytes());
    parse.extend_from_slice(&(Type::INT8.oid() as i32).to_be_bytes());

    let make_bind = |value: u8| {
        let mut bind = vec![0u8, 0u8];
        bind.extend_from_slice(&0i16.to_be_bytes());
        bind.extend_from_slice(&1i16.to_be_bytes());
        bind.extend_from_slice(&1i32.to_be_bytes());
        bind.push(value);
        bind.extend_from_slice(&0i16.to_be_bytes());
        bind
    };
    let mut out = message(b'P', &parse);
    out.extend(message(b'B', &make_bind(b'2')));
    out.extend(message(b'S', &[]));
    stream.write_all(&out).await.expect("parse+bind+sync");
    loop {
        let (tag, _) = read_message(&mut stream).await;
        assert_ne!(tag, b'E', "Parse and Bind should succeed");
        if tag == b'Z' {
            break;
        }
    }

    let (rows, suspended, complete, _) = execute_round(&mut stream, 1).await;
    assert_eq!(rows, 1);
    assert!(
        suspended && !complete,
        "page one suspends with a row still in the LIMIT"
    );
    let (rows, suspended, complete, _) = execute_round(&mut stream, 1).await;
    assert_eq!(rows, 1);
    assert!(complete && !suspended, "page two exhausts the LIMIT");
    let (rows, _, complete, _) = execute_round(&mut stream, 0).await;
    assert_eq!(rows, 0, "nothing remains past the LIMIT");
    assert!(complete);

    let mut out = message(b'B', &make_bind(b'0'));
    let mut execute = vec![0u8];
    execute.extend_from_slice(&1i32.to_be_bytes());
    out.extend(message(b'E', &execute));
    out.extend(message(b'S', &[]));
    stream
        .write_all(&out)
        .await
        .expect("bind LIMIT 0 and execute");
    let mut complete = false;
    loop {
        let (tag, body) = read_message(&mut stream).await;
        match tag {
            b'Z' => break,
            b'C' => {
                assert_eq!(body, b"SELECT 0\0");
                complete = true;
            }
            b'E' | b'D' | b's' => panic!("unexpected response to LIMIT 0: {tag} {body:?}"),
            _ => {}
        }
    }
    assert!(complete);
    assert!(!client.is_closed());
}

/// After an ErrorResponse, the server discards messages until Sync: a
/// pipelined batch (JDBC `executeBatch`, asyncpg `executemany`) must not run
/// the statements queued behind a failed one.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn error_skips_pipelined_messages_until_sync_e2e() {
    use tokio::io::AsyncWriteExt;

    let server = PgServer::start().await.expect("server start");
    let client = connect(&server).await;
    seed(&client).await;

    let mut stream = raw_connect(&server).await;
    let mut out = parse_bind_execute("SELECT no_such_column FROM menu_items");
    out.extend(parse_bind_execute(
        "INSERT INTO menu_items VALUES (3, 'c', 1, true)",
    ));
    out.extend(message(b'S', &[]));
    stream.write_all(&out).await.expect("pipelined batch");

    let mut tags = Vec::new();
    loop {
        let (tag, _) = read_message(&mut stream).await;
        tags.push(tag as char);
        if tag == b'Z' {
            break;
        }
    }
    assert_eq!(
        tags.iter().filter(|t| **t == 'E').count(),
        1,
        "exactly one ErrorResponse, then nothing until ReadyForQuery: {tags:?}"
    );
    assert!(
        !tags.contains(&'C'),
        "the queued INSERT must not run: {tags:?}"
    );
    let n = client
        .query_one("SELECT count(*) FROM menu_items", &[])
        .await
        .unwrap_or_else(|e| panic!("count: {}", explain_err(&e)))
        .get::<_, i64>(0);
    assert_eq!(n, 2, "the INSERT behind the failed Execute was skipped");

    // The connection is usable again after Sync.
    stream
        .write_all(&{
            let mut b = parse_bind_execute("SELECT id FROM menu_items WHERE id = 1");
            b.extend(message(b'S', &[]));
            b
        })
        .await
        .expect("after sync");
    let mut rows = 0;
    loop {
        match read_message(&mut stream).await.0 {
            b'D' => rows += 1,
            b'E' => panic!("unexpected error after Sync"),
            b'Z' => break,
            _ => {}
        }
    }
    assert_eq!(rows, 1);
}

/// Execute must stream what Describe advertised, or fail cleanly (0A000)
/// before any row — never a different shape. Covers a cached statement after
/// DDL and a parameter value that changes the server's routing.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn execute_never_streams_a_different_shape_than_described_e2e() {
    let server = PgServer::start().await.expect("server start");
    let client = connect(&server).await;
    seed(&client).await;

    // A parameter value the dispatcher used to route on (`CURRENT_USER`).
    let hijack = client
        .query(
            "SELECT id, name FROM menu_items WHERE name = $1",
            &[&"current_user"],
        )
        .await;
    match hijack {
        Ok(rows) => {
            for row in &rows {
                assert_eq!(row.len(), 2);
            }
        }
        Err(e) => assert_eq!(
            e.code().map(|c| c.code()),
            Some("0A000"),
            "a shape change must be 0A000: {}",
            explain_err(&e)
        ),
    }
    assert!(!client.is_closed());

    // A cached SELECT * after ALTER TABLE ADD COLUMN.
    let star = client
        .prepare("SELECT * FROM menu_items")
        .await
        .unwrap_or_else(|e| panic!("prepare: {}", explain_err(&e)));
    let width = star.columns().len();
    client
        .simple_query("ALTER TABLE menu_items ADD COLUMN extra TEXT")
        .await
        .unwrap_or_else(|e| panic!("alter: {}", explain_err(&e)));
    match client.query(&star, &[]).await {
        Ok(rows) => {
            for row in &rows {
                assert_eq!(row.len(), width, "rows must match the cached description");
            }
        }
        Err(e) => assert_eq!(
            e.code().map(|c| c.code()),
            Some("0A000"),
            "{}",
            explain_err(&e)
        ),
    }
    assert!(!client.is_closed());
    let n = client
        .query_one("SELECT count(*) FROM menu_items", &[])
        .await
        .unwrap_or_else(|e| panic!("after drift: {}", explain_err(&e)))
        .get::<_, i64>(0);
    assert_eq!(n, 2);
}

/// Leading whitespace (Python triple-quoted SQL) is still a SELECT.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn leading_whitespace_select_returns_rows_e2e() {
    let server = PgServer::start().await.expect("server start");
    let client = connect(&server).await;
    seed(&client).await;
    let rows = client
        .query("\n    SELECT id, name FROM menu_items ORDER BY id\n", &[])
        .await
        .unwrap_or_else(|e| panic!("query: {}", explain_err(&e)));
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].get::<_, i32>(0), 1);
}

/// Raw bytes of any column type (to check a binary encoding directly).
struct RawCell(Vec<u8>);

impl<'a> tokio_postgres::types::FromSql<'a> for RawCell {
    fn from_sql(
        _: &tokio_postgres::types::Type,
        raw: &'a [u8],
    ) -> Result<Self, Box<dyn std::error::Error + Sync + Send>> {
        Ok(RawCell(raw.to_vec()))
    }

    fn accepts(_: &tokio_postgres::types::Type) -> bool {
        true
    }
}

/// pgvector shape over the extended protocol: the jsonb column is sent in
/// PostgreSQL's binary jsonb form (version byte 1 + JSON text), the distance
/// as float8 — previously the jsonb cell closed the connection.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pgvector_jsonb_and_distance_binary_e2e() {
    let server = PgServer::start().await.expect("server start");
    let client = connect(&server).await;
    client
        .simple_query(
            "CREATE TABLE vecs (id VARCHAR PRIMARY KEY, embedding VECTOR(2), payload JSONB)",
        )
        .await
        .unwrap_or_else(|e| panic!("create: {}", explain_err(&e)));
    client
        .simple_query(
            "INSERT INTO vecs (id, embedding, payload) VALUES \
             ('a', '[1,0]'::vector, '{\"k\":\"a\"}'::jsonb)",
        )
        .await
        .unwrap_or_else(|e| panic!("insert: {}", explain_err(&e)));
    sleep(Duration::from_millis(200)).await;

    let rows = client
        .query(
            "SELECT id, payload FROM vecs ORDER BY embedding <-> $1 LIMIT $2",
            &[&"[1,0]", &1i64],
        )
        .await
        .unwrap_or_else(|e| panic!("pgvector query: {}", explain_err(&e)));
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get::<_, String>(0), "a");
    let RawCell(payload) = rows[0].get(1);
    assert_eq!(payload.first(), Some(&1u8), "jsonb binary version byte");
    let json: serde_json::Value =
        serde_json::from_slice(&payload[1..]).expect("jsonb body is JSON");
    assert_eq!(json["k"], "a");
    assert!(!client.is_closed());
}

/// A projected distance: ordering by its alias or its position answers what
/// ordering by the operator answers, on both protocols, and a distance nothing
/// orders by is refused. Those forms used to answer the collection's name,
/// dimension and count (TD-PGVEC-1).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_projected_vector_distance_orders_by_alias_and_position_e2e() {
    let server = PgServer::start().await.expect("server start");
    let client = connect(&server).await;
    let name = server.unique_name("projected_distance");
    for sql in [
        format!("CREATE TABLE {name} (id VARCHAR PRIMARY KEY, embedding VECTOR(2), payload JSONB)"),
        format!(
            "INSERT INTO {name} (id, embedding, payload) VALUES \
             ('far', '[0,3]'::vector, '{{}}'::jsonb), \
             ('near', '[1,0]'::vector, '{{}}'::jsonb), \
             ('mid', '[1,2]'::vector, '{{}}'::jsonb)"
        ),
    ] {
        client
            .simple_query(&sql)
            .await
            .unwrap_or_else(|e| panic!("{sql}: {}", explain_err(&e)));
    }

    let want = [("near", 0.0), ("mid", 2.0), ("far", 10f64.sqrt())];
    let close = |got: &[(String, f64)]| {
        got.len() == want.len()
            && got
                .iter()
                .zip(want)
                .all(|(got, want)| got.0 == want.0 && (got.1 - want.1).abs() < 1e-5)
    };
    let select = format!("SELECT id, embedding <-> '[1,0]' AS distance FROM {name}");
    let extended = async |sql: &str, params: &[&(dyn tokio_postgres::types::ToSql + Sync)]| {
        client
            .query(sql, params)
            .await
            .unwrap_or_else(|e| panic!("{sql}: {}", explain_err(&e)))
            .iter()
            .map(|row| (row.get("id"), row.get("distance")))
            .collect::<Vec<(String, f64)>>()
    };
    for order in ["embedding <-> '[1,0]'", "distance", "2"] {
        let sql = format!("{select} ORDER BY {order} LIMIT 3");
        let simple: Vec<(String, f64)> = pg_server::rows(&client, &sql)
            .await
            .iter()
            .map(|row| (row[0].clone(), row[1].parse().expect("a number")))
            .collect();
        assert!(close(&simple), "{sql}: {simple:?}");
        let rows = extended(&sql, &[]).await;
        assert!(close(&rows), "{sql}: {rows:?}");
    }

    // One vector bound twice under two numbers, and two different vectors.
    let sql = format!(
        "SELECT id, embedding <-> $1 AS distance FROM {name} ORDER BY embedding <-> $2 LIMIT 3"
    );
    let bound = extended(&sql, &[&"[1,0]", &"[1,0]"]).await;
    assert!(close(&bound), "{sql}: {bound:?}");
    let differ = client
        .query(&sql, &[&"[0,1]", &"[1,0]"])
        .await
        .expect_err("two distances");
    assert!(
        explain_err(&differ).contains("the same column"),
        "{}",
        explain_err(&differ)
    );

    // A distance outside a nearest-neighbour ordering has no evaluator here.
    for sql in [
        select.clone(),
        format!("{select} ORDER BY id LIMIT 3"),
        format!(
            "SELECT id, 1 - (embedding <=> '[1,0]') AS similarity FROM {name} \
             ORDER BY similarity DESC LIMIT 3"
        ),
        format!("SELECT id FROM {name} WHERE embedding <-> '[1,0]' < 1"),
        format!("SELECT id, (embedding <-> '[1,0]')::text AS d FROM {name} ORDER BY d"),
        // Clauses the search would drop.
        format!("{select} ORDER BY distance"),
        format!("{select} TABLESAMPLE BERNOULLI (1) ORDER BY distance LIMIT 3"),
        format!("{select} ORDER BY distance LIMIT 3 FOR UPDATE"),
    ] {
        let refused = client.simple_query(&sql).await.expect_err(&sql);
        assert_eq!(
            refused.code().map(|code| code.code()),
            Some("0A000"),
            "{sql}: {}",
            explain_err(&refused)
        );
    }
}

/// Describe(portal) — what libpq (`PQsendQueryParams`: psql `\bind`,
/// psycopg 3), pgjdbc unnamed statements and Npgsql send — must report the
/// same columns as the DataRows that follow. Raw wire, so the exact message
/// sequence is under test.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn describe_portal_matches_data_rows_e2e() {
    use tokio::io::AsyncWriteExt;

    let server = PgServer::start().await.expect("server start");
    let client = connect(&server).await;
    seed(&client).await;

    let mut stream = raw_connect(&server).await;

    // Parse(unnamed, $1) / Bind(unnamed, text param, text results) /
    // Describe(portal) / Execute / Sync — libpq's PQsendQueryParams.
    let sql = b"SELECT id, name FROM menu_items WHERE name = $1\0";
    let mut parse = vec![0u8];
    parse.extend_from_slice(sql);
    parse.extend_from_slice(&0i16.to_be_bytes());
    let mut bind = vec![0u8, 0u8]; // portal "", statement ""
    bind.extend_from_slice(&0i16.to_be_bytes()); // param formats: all text
    bind.extend_from_slice(&1i16.to_be_bytes()); // one parameter
    bind.extend_from_slice(&1i32.to_be_bytes());
    bind.push(b'a');
    bind.extend_from_slice(&0i16.to_be_bytes()); // result formats: all text
    let mut out = Vec::new();
    out.extend(message(b'P', &parse));
    out.extend(message(b'B', &bind));
    out.extend(message(b'D', b"P\0"));
    out.extend(message(b'E', &[0, 0, 0, 0, 0]));
    out.extend(message(b'S', &[]));
    stream.write_all(&out).await.expect("extended batch");

    let mut described: Option<i16> = None;
    let mut data_widths = Vec::new();
    loop {
        let (tag, body) = read_message(&mut stream).await;
        match tag {
            b'T' => described = Some(i16::from_be_bytes([body[0], body[1]])),
            b'D' => data_widths.push(i16::from_be_bytes([body[0], body[1]])),
            b'E' => panic!("server error: {}", String::from_utf8_lossy(&body)),
            b'Z' => break,
            _ => {}
        }
    }
    assert_eq!(described, Some(2), "Describe(portal) reports both columns");
    assert_eq!(data_widths, vec![2], "one 2-column DataRow for name = 'a'");
}

/// `ORDER BY` sorts by value. The legacy single-table reader compared the
/// text of each cell, so `ORDER BY id` answered -10, -20, -3, 1, 10, 2, 20, 3,
/// 30 and a `LIMIT` or budgeted portal `Execute(max_rows)` kept the wrong rows.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn order_by_sorts_by_value_on_the_single_table_reader_e2e() {
    use tokio::io::AsyncWriteExt;

    let server = PgServer::start().await.expect("server start");
    let client = connect(&server).await;
    for sql in [
        "CREATE TABLE order_probe (id INT PRIMARY KEY, score NUMERIC, weight DOUBLE PRECISION, ok BOOLEAN, note TEXT)",
        "INSERT INTO order_probe VALUES \
            (-20, -20.5, -20.5, false, 'm20'), (-10, -10.5, -10.5, true, 'm10'), \
            (-3, -3.5, -3.5, false, 'm3'), (1, 1.5, 1.5, true, 'b'), \
            (2, 10, 10.0, false, 'a'), (3, 2.25, 2.25, true, 'c'), \
            (10, -1, -1.0, false, NULL), (20, NULL, NULL, true, '10'), \
            (30, 0, 0.0, false, '2')",
    ] {
        client
            .simple_query(sql)
            .await
            .unwrap_or_else(|e| panic!("seed `{sql}`: {}", explain_err(&e)));
    }

    for (sql, want) in [
        (
            "SELECT id FROM order_probe ORDER BY id",
            vec!["-20", "-10", "-3", "1", "2", "3", "10", "20", "30"],
        ),
        (
            "SELECT id FROM order_probe ORDER BY id DESC",
            vec!["30", "20", "10", "3", "2", "1", "-3", "-10", "-20"],
        ),
        // Decimals and floats by value, with NULL last as PostgreSQL has it.
        (
            "SELECT id, score FROM order_probe ORDER BY score",
            vec!["-20", "-10", "-3", "10", "30", "1", "3", "2", "20"],
        ),
        (
            "SELECT id, weight FROM order_probe ORDER BY weight",
            vec!["-20", "-10", "-3", "10", "30", "1", "3", "2", "20"],
        ),
        (
            "SELECT id, score FROM order_probe ORDER BY score DESC NULLS FIRST",
            vec!["20", "2", "3", "1", "30", "10", "-3", "-10", "-20"],
        ),
        // A second key breaks ties by its value.
        (
            "SELECT id, ok FROM order_probe ORDER BY ok, id",
            vec!["-20", "-3", "2", "10", "30", "-10", "1", "3", "20"],
        ),
        // Text keeps the text's order (DESC defaults to NULLS FIRST).
        (
            "SELECT id, note FROM order_probe ORDER BY note DESC",
            vec!["10", "-3", "-20", "-10", "3", "1", "2", "30", "20"],
        ),
        // A LIMIT after the sort keeps the first rows of the sorted order
        // (DESC defaults to NULLS FIRST in PostgreSQL; NULLS LAST skips row 20).
        (
            "SELECT id, score FROM order_probe ORDER BY score DESC LIMIT 2",
            vec!["20", "2"],
        ),
        (
            "SELECT id, score FROM order_probe ORDER BY score DESC NULLS LAST LIMIT 2",
            vec!["2", "3"],
        ),
    ] {
        // The simple protocol.
        let messages = client
            .simple_query(sql)
            .await
            .unwrap_or_else(|e| panic!("{sql}: {}", explain_err(&e)));
        let cells: Vec<Option<String>> = messages
            .iter()
            .filter_map(|message| match message {
                tokio_postgres::SimpleQueryMessage::Row(row) => {
                    Some(row.get(0).map(ToString::to_string))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            cells,
            want.iter()
                .map(|cell| Some(cell.to_string()))
                .collect::<Vec<_>>(),
            "simple: {sql}"
        );
        // The extended protocol. The first column is `id` in every statement.
        let rows = client
            .query(sql, &[])
            .await
            .unwrap_or_else(|e| panic!("{sql} (extended): {}", explain_err(&e)));
        let cells: Vec<Option<String>> = rows
            .iter()
            .map(|row| Some(row.get::<_, i32>(0).to_string()))
            .collect();
        assert_eq!(
            cells,
            want.iter()
                .map(|cell| Some(cell.to_string()))
                .collect::<Vec<_>>(),
            "extended: {sql}"
        );
    }

    // Budgeted portal paging (Execute with max_rows > 0) uses the same value order.
    let mut stream = raw_connect(&server).await;
    let sql = b"SELECT id FROM order_probe ORDER BY id\0";
    let mut parse = vec![0u8];
    parse.extend_from_slice(sql);
    parse.extend_from_slice(&0i16.to_be_bytes());
    let mut bind = vec![0u8, 0u8];
    bind.extend_from_slice(&0i16.to_be_bytes());
    bind.extend_from_slice(&0i16.to_be_bytes());
    bind.extend_from_slice(&0i16.to_be_bytes());
    let mut exec_first = vec![0u8];
    exec_first.extend_from_slice(&2i32.to_be_bytes());
    let mut out = Vec::new();
    out.extend(message(b'P', &parse));
    out.extend(message(b'B', &bind));
    out.extend(message(b'D', b"P\0"));
    out.extend(message(b'E', &exec_first));
    out.extend(message(b'S', &[]));
    stream.write_all(&out).await.expect("first page batch");

    let decode_first_col = |body: &[u8]| -> String {
        let len = i32::from_be_bytes([body[2], body[3], body[4], body[5]]) as usize;
        String::from_utf8(body[6..6 + len].to_vec()).expect("utf8 cell")
    };
    let mut page1 = Vec::new();
    let mut suspended = false;
    loop {
        let (tag, body) = read_message(&mut stream).await;
        match tag {
            b'D' => page1.push(decode_first_col(&body)),
            b's' => suspended = true,
            b'E' => panic!("portal page 1 error: {}", String::from_utf8_lossy(&body)),
            b'Z' => break,
            _ => {}
        }
    }
    assert!(suspended, "Execute(max_rows=2) must suspend the portal");
    assert_eq!(page1, vec!["-20", "-10"], "portal page 1 in value order");

    let mut drain = Vec::new();
    drain.extend(message(b'E', &[0, 0, 0, 0, 0]));
    drain.extend(message(b'S', &[]));
    stream.write_all(&drain).await.expect("drain batch");
    let mut page2 = Vec::new();
    let mut completed = false;
    loop {
        let (tag, body) = read_message(&mut stream).await;
        match tag {
            b'D' => page2.push(decode_first_col(&body)),
            b'C' => completed = true,
            b'E' => panic!("portal drain error: {}", String::from_utf8_lossy(&body)),
            b'Z' => break,
            _ => {}
        }
    }
    assert!(completed, "Execute(0) must drain to CommandComplete");
    assert_eq!(
        page2,
        vec!["-3", "1", "2", "3", "10", "20", "30"],
        "portal drain in value order"
    );
}
