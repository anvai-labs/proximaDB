// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Schemas and names answer as PostgreSQL's do.

#[path = "common/pg_server.rs"]
mod pg_server;

use pg_server::TestPgServer;
use tokio_postgres::{Client, SimpleQueryMessage};

/// The answers that differ from PostgreSQL's on purpose: the statement, this server's
/// answer, and why. The list only gets shorter: a statement that answers as PostgreSQL
/// wherever it stands in the file fails the test until its entry is removed.
///
/// A name in another case follows TD-OLAP-18: as written wins, a part without quotes
/// stands for the one name in another case, and a quoted part is exact. PostgreSQL folds
/// an unquoted name to lower case, when it is created and when it is read; this server
/// keeps the case it was given. That is every row below that names the entry.
const KNOWN_DIFFERENCES: &[(&str, &str, &str)] = &[
    (
        "CREATE SCHEMA public",
        "OK",
        "a new server has no entry for `public` until its first table makes it",
    ),
    (
        "CREATE TABLE t (id INT PRIMARY KEY)",
        "OK",
        "after `DROP SCHEMA public`, a new table makes the schema again",
    ),
    (
        "DROP SCHEMA public CASCADE",
        "OK",
        "`public` can be dropped when it has no entry, so that a reset works on a new server",
    ),
    (
        "CREATE SCHEMA Twin",
        "OK",
        "an unquoted name is stored as written (TD-OLAP-18)",
    ),
    (
        "SELECT table_name FROM information_schema.tables WHERE lower(table_name) = 'casetbl'",
        r#"[["CaseTbl"]]"#,
        "a table keeps the case it was created with (TD-OLAP-18)",
    ),
    (
        "SELECT count(*) FROM information_schema.schemata WHERE lower(schema_name) = 'twin'",
        r#"[["3"]]"#,
        "`CREATE SCHEMA IF NOT EXISTS TWIN` makes a schema beside `twin` (TD-OLAP-18)",
    ),
    (
        "SELECT * FROM \"casetbl\"",
        "ERROR 42P01",
        "`CREATE TABLE CaseTbl` keeps the case it was written with, and a quoted name is \
         exact: PostgreSQL made the table `casetbl` (TD-OLAP-18)",
    ),
    (
        "SELECT * FROM \"CaseTbl\"",
        r#"[["1"]]"#,
        "`CREATE TABLE CaseTbl` keeps the case it was written with: PostgreSQL made the \
         table `casetbl`, which a quoted `\"CaseTbl\"` does not name (TD-OLAP-18)",
    ),
    (
        "SELECT * FROM \"CaseSchema\".a",
        "[]",
        "`CREATE SCHEMA CaseSchema` keeps the case it was written with: PostgreSQL made the \
         schema `caseschema`, which a quoted `\"CaseSchema\"` does not name (TD-OLAP-18)",
    ),
    (
        "SELECT * FROM Shop.Solo",
        r#"[["1"]]"#,
        "an unquoted part stands for the one name in another case: the schema `\"Shop\"` and \
         its table `solo` (TD-OLAP-18)",
    ),
    (
        "SELECT * FROM SOLO",
        "ERROR 42P01",
        "two tables differ from the name only in case (`solo` and `\"Solo\"`), so it stands \
         for neither (TD-OLAP-18)",
    ),
    (
        "SELECT * FROM MyDocs",
        "[]",
        "`CREATE TABLE \"MyDocs\"` keeps the name as written, and an unquoted part stands for \
         the one name in another case: PostgreSQL's unquoted `MyDocs` means `mydocs`, which \
         is not the table's name (TD-OLAP-18)",
    ),
    (
        "SELECT * FROM mydocs",
        "[]",
        "an unquoted part stands for the one name in another case, `MyDocs` (TD-OLAP-18)",
    ),
    (
        "INSERT INTO MyDocs VALUES (1)",
        "OK",
        "an unquoted name stands for the table `\"MyDocs\"`, which PostgreSQL's `MyDocs` does \
         not name (TD-OLAP-18)",
    ),
    (
        "INSERT INTO \"MyDocs\" VALUES (1)",
        "ERROR 23505",
        "follows from the row before: the unquoted INSERT was taken, so the key is there \
         (TD-OLAP-18)",
    ),
    (
        "ALTER TABLE MyDocs RENAME TO other",
        "OK",
        "an unquoted name stands for the table `\"MyDocs\"`: it is renamed to `other` \
         (TD-OLAP-18)",
    ),
    (
        "SELECT * FROM \"MyDocs\"",
        "ERROR 42P01",
        "follows from `ALTER TABLE MyDocs RENAME TO other`: the table is called `other` \
         now (TD-OLAP-18)",
    ),
    (
        "ALTER TABLE \"MyDocs\" RENAME TO OtherDocs",
        "ERROR 42P01",
        "follows from `ALTER TABLE MyDocs RENAME TO other`: the table is called `other` \
         now (TD-OLAP-18)",
    ),
    (
        "SELECT * FROM otherdocs",
        "ERROR 42P01",
        "follows from `ALTER TABLE MyDocs RENAME TO other`: the table is called `other` \
         here, where PostgreSQL's quoted rename made it `otherdocs` (TD-OLAP-18)",
    ),
    (
        "DROP TABLE OtherDocs",
        "ERROR 42P01",
        "follows from `ALTER TABLE MyDocs RENAME TO other`: the table is called `other` \
         here, where PostgreSQL's quoted rename made it `otherdocs` (TD-OLAP-18)",
    ),
];

/// Whether an answer is the `recorded` one.
fn is_recorded(
    got: &Result<Option<Vec<Vec<Option<String>>>>, String>,
    recorded: &str,
    sql: &str,
) -> bool {
    match (got, recorded) {
        (Err(error), recorded) => error == recorded,
        // A statement list may end in a statement without rows, whose answer is OK.
        (Ok(rows), "OK") => rows.is_none() || sql.contains(';'),
        (Ok(rows), recorded) => {
            let mut expected: Option<Vec<Vec<Option<String>>>> =
                serde_json::from_str(recorded).ok();
            if let Some(expected) = &mut expected {
                expected.sort();
            }
            expected.is_some() && *rows == expected
        }
    }
}

/// The statement's answer as `scripts/pgwire_drivers/schema_corpus.py` records it:
/// `ERROR <SQLSTATE>`, `OK`, or the rows of the last result, sorted.
async fn answer(client: &Client, sql: &str) -> Result<Option<Vec<Vec<Option<String>>>>, String> {
    let messages = client
        .simple_query(sql)
        .await
        .map_err(|error| format!("ERROR {}", error.code().map_or("none", |code| code.code())))?;
    let mut rows = None;
    for message in &messages {
        match message {
            SimpleQueryMessage::RowDescription(_) => rows = Some(Vec::new()),
            SimpleQueryMessage::Row(row) => rows.get_or_insert_with(Vec::new).push(
                (0..row.len())
                    .map(|cell| row.get(cell).map(str::to_string))
                    .collect::<Vec<_>>(),
            ),
            _ => {}
        }
    }
    if let Some(rows) = &mut rows {
        rows.sort();
    }
    Ok(rows)
}

/// Every statement of the list, in order, on one connection per block of it. The list is
/// recorded from PostgreSQL 19; all differences are reported together.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_recorded_answers_about_schemas_hold() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/pgwire_schema_corpus.tsv"
    );
    let corpus = std::fs::read_to_string(path).expect("the fixture");
    let server = TestPgServer::start().await.expect("server start");
    let mut client = server.connect().await.expect("connect");
    let (mut asked, mut wrong) = (0, Vec::new());
    let mut met = std::collections::BTreeSet::new();
    for line in corpus.lines() {
        let Some((sql, recorded)) = line.split_once('\t') else {
            assert!(line.is_empty(), "not recorded: {line}");
            client = server.connect().await.expect("connect");
            continue;
        };
        asked += 1;
        let got = answer(&client, sql).await;
        if is_recorded(&got, recorded, sql) {
            continue;
        }
        let known = KNOWN_DIFFERENCES
            .iter()
            .position(|(known, here, _)| *known == sql && is_recorded(&got, here, sql));
        if let Some(known) = known {
            met.insert(known);
        } else {
            wrong.push(format!(
                "{sql}\n    PostgreSQL {recorded}\n    here       {got:?}"
            ));
        }
    }
    assert!(asked > 150, "the fixture holds {asked} statements");
    for (index, (sql, _, why)) in KNOWN_DIFFERENCES.iter().enumerate() {
        if !met.contains(&index) {
            wrong.push(format!("{sql}\n    no longer differs; remove: {why}"));
        }
    }
    assert!(
        wrong.is_empty(),
        "{} of {asked} differ:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// A path that names another schema is refused wherever it is given, and the path of the
/// session stays as it was; the path of the startup packet is the one `RESET` restores.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_search_path_names_public_or_nothing() {
    let server = TestPgServer::start().await.expect("server start");
    let client = server.connect().await.expect("connect");
    let text = async |client: &tokio_postgres::Client, sql: &str| match answer(client, sql).await {
        Ok(rows) => rows
            .and_then(|rows| rows.first()?.first()?.clone())
            .unwrap_or_default(),
        Err(error) => error,
    };
    for sql in [
        "SET search_path TO sales",
        "SET search_path TO sales, public",
        "SET LOCAL search_path TO 'public, sales'",
        "SET SCHEMA 'sales'",
        "SELECT set_config('search_path', 'public, sales', false)",
    ] {
        assert_eq!(text(&client, sql).await, "ERROR 0A000", "{sql}");
        assert_eq!(
            text(&client, "SHOW search_path").await,
            "\"$user\", public",
            "{sql}"
        );
    }

    // `SET LOCAL` and `set_config(…, true)` end with their transaction.
    for sql in [
        "SET LOCAL search_path TO pg_catalog",
        "SELECT set_config('search_path', 'pg_catalog', true)",
    ] {
        client.batch_execute("BEGIN").await.expect("begin");
        text(&client, sql).await;
        let within = text(&client, "SELECT current_schema()").await;
        assert_eq!(within, "pg_catalog", "{sql}");
        client.batch_execute("COMMIT").await.expect("commit");
        let after = text(&client, "SELECT current_schema()").await;
        assert_eq!(after, "public", "{sql}");
    }

    // The extended protocol follows the path too, already where a statement is prepared.
    client
        .batch_execute("CREATE TABLE ext (id INT PRIMARY KEY); INSERT INTO ext VALUES (1)")
        .await
        .expect("a table");
    let set = "SELECT set_config($1, $2, false)";
    let row = client.query_one(set, &[&"search_path", &""]).await;
    assert_eq!(row.expect(set).get::<_, String>(0), "");
    let hidden = client.prepare("SELECT id FROM ext").await.err();
    let code = hidden.and_then(|e| e.code().cloned());
    assert_eq!(code, Some(tokio_postgres::error::SqlState::UNDEFINED_TABLE));
    let rows = client.query("SELECT id FROM public.ext", &[]).await;
    assert_eq!(rows.expect("a qualified name").len(), 1);

    for (options, expected) in [
        ("-c search_path=public", Ok("public")),
        ("-c search_path=sales", Err("0A000")),
    ] {
        let dsn = format!("{} options='{options}'", server.conn_str());
        match (
            tokio_postgres::connect(&dsn, tokio_postgres::NoTls).await,
            expected,
        ) {
            (Ok((client, connection)), Ok(path)) => {
                tokio::spawn(connection);
                client.batch_execute("RESET ALL").await.expect("reset");
                assert_eq!(text(&client, "SHOW search_path").await, path);
            }
            (Err(error), Err(code)) => {
                assert_eq!(error.code().map(|c| c.code()), Some(code), "{options}");
            }
            (got, _) => panic!("{options}: connected {}", got.is_ok()),
        }
    }
}

/// A column reference binds by all of its parts on both SQL surfaces: a table is
/// exposed by its last part, and a part that names nothing is never dropped.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_column_reference_binds_by_all_of_its_parts() {
    let server = TestPgServer::start().await.expect("server");
    let client = server.connect().await.expect("connect");
    for sql in [
        "CREATE TABLE parts (id INT PRIMARY KEY)",
        "INSERT INTO parts VALUES (1)",
    ] {
        client.simple_query(sql).await.expect(sql);
    }
    let (http, rest) = server.rest_client().expect("REST client");
    // The status, and the rows of a success.
    let over_rest = |sql: &'static str| {
        let request = http
            .post(format!("{rest}/api/v2/sql"))
            .header("x-tenant-id", "proximadb")
            .json(&serde_json::json!({ "query": sql }));
        async move {
            let answer = request.send().await.expect("REST");
            let status = answer.status().as_u16();
            let body: serde_json::Value = answer.json().await.unwrap_or_default();
            (status, body["rows"].clone())
        }
    };
    let mut wrong = Vec::new();
    for sql in [
        "SELECT parts.id FROM public.parts",
        "SELECT public.parts.id FROM public.parts",
        "SELECT public.parts.id FROM parts",
        "SELECT x.id FROM public.parts AS x",
        "SELECT parts.id FROM public.parts ORDER BY public.parts.id",
    ] {
        let pg = answer(&client, sql).await;
        if pg != Ok(Some(vec![vec![Some("1".to_string())]])) {
            wrong.push(format!("pgwire {sql}: {pg:?}"));
        }
        let rest = over_rest(sql).await;
        if rest != (200, serde_json::json!([{ "id": 1 }])) {
            wrong.push(format!("REST {sql}: {rest:?}"));
        }
    }
    assert_eq!(wrong, Vec::<String>::new());

    // Neither surface answers a success. What each answers today is written here, so
    // that another reader starting to answer rows turns this red. PostgreSQL's code
    // stands beside each statement; the surfaces do not say it yet.
    let mut refused = Vec::new();
    for (sql, _postgres) in [
        ("SELECT parts.id.nosuch FROM parts", "42P01"),
        ("SELECT nosuch.id FROM parts", "42P01"),
        ("SELECT public.x.id FROM public.parts AS x", "42P01"),
        ("SELECT id FROM parts ORDER BY nosuch.id", "42P01"),
        ("SELECT id FROM parts ORDER BY parts.id.id", "42P01"),
    ] {
        let pg = answer(&client, sql).await.map(|_| ()).err();
        let (status, _) = over_rest(sql).await;
        refused.push((sql, pg, status));
    }
    let observed = |sql| (sql, Some("ERROR 0A000".to_string()), 500);
    assert_eq!(
        refused,
        [
            observed("SELECT parts.id.nosuch FROM parts"),
            observed("SELECT nosuch.id FROM parts"),
            observed("SELECT public.x.id FROM public.parts AS x"),
            observed("SELECT id FROM parts ORDER BY nosuch.id"),
            observed("SELECT id FROM parts ORDER BY parts.id.id"),
        ]
    );

    // A subquery that names the outer table is valid on both surfaces.
    for sql in [
        "SELECT (SELECT max(w.id) FROM parts w WHERE w.id = parts.id) AS id FROM parts",
        "SELECT id FROM parts WHERE id = (SELECT max(w.id) FROM parts w WHERE w.id = parts.id)",
        "SELECT id FROM parts WHERE EXISTS (SELECT 1 FROM parts w WHERE w.id = parts.id OR parts.id = 2)",
    ] {
        let pg = answer(&client, sql).await;
        assert_eq!(pg, Ok(Some(vec![vec![Some("1".to_string())]])), "{sql}");
        let rest = over_rest(sql).await;
        assert_eq!(rest, (200, serde_json::json!([{ "id": 1 }])), "{sql}");
    }
}
