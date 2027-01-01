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

/// `POST /api/v2/sql` for the tenant of the pgwire session: the status and the body.
async fn over_rest(server: &TestPgServer, sql: &str) -> (u16, serde_json::Value) {
    let (http, rest) = server.rest_client().expect("REST client");
    let request = http
        .post(format!("{rest}/api/v2/sql"))
        .header("x-tenant-id", "proximadb")
        .json(&serde_json::json!({ "query": sql }));
    let answer = request.send().await.expect("REST");
    let status = answer.status().as_u16();
    (status, answer.json().await.unwrap_or_default())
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
    // The status, and the rows of a success.
    let rows_over_rest = |sql: &'static str| {
        let server = &server;
        async move {
            let (status, body) = over_rest(server, sql).await;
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
        let rest = rows_over_rest(sql).await;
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
        let (status, _) = rows_over_rest(sql).await;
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
        let rest = rows_over_rest(sql).await;
        assert_eq!(rest, (200, serde_json::json!([{ "id": 1 }])), "{sql}");
    }
}

/// `TRUNCATE` empties the table its name means, quotes included, and no other.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn truncate_empties_the_table_that_is_named() {
    let server = TestPgServer::start().await.expect("server");
    let client = server.connect().await.expect("connect");
    let tables = [
        r#""Shop".solo"#,
        r#""Shop.solo""#,
        "a",
        "b",
        r#""a,b""#,
        r#""Only""#,
        r#""Shop"."Orders""#,
    ];
    let schema = [r#"CREATE SCHEMA "Shop""#.to_string()];
    let creates = tables.map(|t| format!("CREATE TABLE {t} (id INT PRIMARY KEY)"));
    let inserts = tables.map(|t| format!("INSERT INTO {t} VALUES (1)"));
    for sql in schema.iter().chain(&creates).chain(&inserts) {
        client.simple_query(sql).await.expect(sql);
    }
    // The statement, its answer, and the tables that are empty afterwards.
    let steps: [(&str, Option<&str>, &[&str]); 7] = [
        (r#"TRUNCATE "Shop.solo""#, None, &[r#""Shop.solo""#]),
        (r#"TRUNCATE "a,b""#, None, &[r#""a,b""#]),
        (r#"TRUNCATE "only""#, Some("ERROR 42P01"), &[]),
        (r#"TRUNCATE "Shop"."Orders""#, None, &[r#""Shop"."Orders""#]),
        ("TRUNCATE a, nosuch", Some("ERROR 42P01"), &[]),
        ("TRUNCATE a,", Some("ERROR 42601"), &[]),
        (
            "TRUNCATE TABLE ONLY a, b RESTART IDENTITY CASCADE",
            None,
            &["a", "b"],
        ),
    ];
    let mut empty = std::collections::BTreeSet::new();
    let mut wrong = Vec::new();
    for (sql, refused, emptied) in steps {
        let got = answer(&client, sql).await.err();
        if got.as_deref() != refused {
            wrong.push(format!("{sql}: answered {got:?}"));
        }
        empty.extend(emptied.iter().copied());
        for table in tables {
            let rows = answer(&client, &format!("SELECT id FROM {table}")).await;
            let found = rows.map(|rows| rows.map_or(0, |rows| rows.len()));
            let expected = Ok(usize::from(!empty.contains(table)));
            if found != expected {
                wrong.push(format!("after {sql}: {table} holds {found:?}"));
                empty.insert(table);
            }
        }
    }
    assert_eq!(wrong, Vec::<String>::new());
}

/// A reference means one column of one table, everywhere it stands. The expected answers
/// are PostgreSQL 19's; a success must be that answer, on pgwire and on REST SQL.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_reference_never_answers_another_column() {
    let server = TestPgServer::start().await.expect("server");
    let client = server.connect().await.expect("connect");
    for sql in [
        "CREATE TABLE a (id INT PRIMARY KEY, k INT, n INT)",
        "CREATE TABLE b (id INT PRIMARY KEY, k INT, name TEXT)",
        "INSERT INTO a VALUES (1,1,30),(2,2,20),(3,3,10)",
        "INSERT INTO b VALUES (1,3,'b1'),(2,2,'b2'),(3,1,'b3')",
    ] {
        client.simple_query(sql).await.expect(sql);
    }
    // The rows of a success, in their order, each as its values joined with `|`.
    let rows_over_rest = |sql: &'static str| {
        let server = &server;
        async move {
            let (status, body) = over_rest(server, sql).await;
            if status != 200 {
                return None;
            }
            let rows = body["rows"].as_array().cloned().unwrap_or_default();
            let text = |value: &serde_json::Value| match value {
                serde_json::Value::String(text) => text.clone(),
                other => other.to_string(),
            };
            Some(
                rows.iter()
                    .map(|row| match row.as_object() {
                        Some(row) => row.values().map(text).collect::<Vec<_>>().join("|"),
                        None => text(row),
                    })
                    .collect::<Vec<_>>(),
            )
        }
    };
    const REFUSES: Option<&[&str]> = None;
    // Whether a server may refuse a statement PostgreSQL answers: a sort by a column
    // that is not in the output is not built.
    const DECLINES: bool = true;
    let cases: [(&str, Option<&[&str]>, bool); 19] = [
        (
            "SELECT a.id, b.name FROM a JOIN b ON a.k = b.k ORDER BY b.id LIMIT 1",
            Some(&["3|b1"]),
            DECLINES,
        ),
        (
            "SELECT a.n AS id FROM a ORDER BY a.id",
            Some(&["30", "20", "10"]),
            DECLINES,
        ),
        (
            "SELECT a.id FROM a ORDER BY a.id DESC",
            Some(&["3", "2", "1"]),
            false,
        ),
        (
            "SELECT a.id AS x FROM a ORDER BY a.id DESC",
            Some(&["3", "2", "1"]),
            false,
        ),
        (
            "SELECT id FROM a ORDER BY public.a.id DESC",
            Some(&["3", "2", "1"]),
            false,
        ),
        (
            "SELECT a.n AS id FROM a ORDER BY id",
            Some(&["10", "20", "30"]),
            false,
        ),
        (
            "SELECT id FROM (SELECT a.id, b.id FROM a JOIN b ON a.k = b.k) x",
            REFUSES,
            false,
        ),
        (
            "SELECT x.id FROM (SELECT a.id, b.id FROM a JOIN b ON a.k = b.k) x",
            REFUSES,
            false,
        ),
        (
            "SELECT count(*) FROM (SELECT a.id, b.id FROM a JOIN b ON a.k = b.k) x WHERE id = 1",
            REFUSES,
            false,
        ),
        (
            "SELECT count(*) FROM (SELECT a.id, b.id FROM a JOIN b ON a.k = b.k) x GROUP BY id",
            REFUSES,
            false,
        ),
        (
            "SELECT id, name FROM (SELECT a.id, b.name FROM a JOIN b ON a.k = b.k) x ORDER BY id",
            Some(&["1|b3", "2|b2", "3|b1"]),
            false,
        ),
        (
            "DELETE FROM a WHERE id = 1 RETURNING a.nosuch.id",
            REFUSES,
            false,
        ),
        (
            "DELETE FROM a WHERE id = 1 RETURNING nosuch.a.id",
            REFUSES,
            false,
        ),
        (
            "DELETE FROM a WHERE id = 1 RETURNING nosuch.a.*",
            REFUSES,
            false,
        ),
        (
            r#"UPDATE a SET n = 31 WHERE id = 1 RETURNING "A".id"#,
            REFUSES,
            false,
        ),
        (
            "DELETE FROM a AS x WHERE id = 1 RETURNING a.id",
            REFUSES,
            false,
        ),
        (
            "UPDATE a SET n = 31 WHERE id = 1 RETURNING a.id, public.a.n",
            Some(&["1|31"]),
            false,
        ),
        (
            "UPDATE a SET n = 32 WHERE id = 1 RETURNING public.a.*",
            Some(&["1|1|32"]),
            false,
        ),
        (
            "UPDATE a AS x SET n = 33 WHERE id = 1 RETURNING x.n",
            Some(&["33"]),
            false,
        ),
    ];
    let mut wrong = Vec::new();
    // What pgwire says where nothing is answered, beside PostgreSQL's 42702 or 42P01.
    let mut refused = Vec::new();
    for (sql, postgres, declines) in cases {
        let expected = postgres.map(|rows| rows.iter().map(|r| r.to_string()).collect::<Vec<_>>());
        let pgwire = client.simple_query(sql).await;
        if let Err(error) = &pgwire {
            refused.push(error.code().map_or("none", |code| code.code()).to_string());
        }
        let pgwire = pgwire.ok().map(|messages| {
            messages
                .iter()
                .filter_map(|message| match message {
                    SimpleQueryMessage::Row(row) => Some(
                        (0..row.len())
                            .map(|cell| row.get(cell).unwrap_or("null"))
                            .collect::<Vec<_>>()
                            .join("|"),
                    ),
                    _ => None,
                })
                .collect::<Vec<_>>()
        });
        // REST SQL runs a statement with `RETURNING` and answers no rows (TD-SQLNAME-1);
        // a wrong list is refused there as on pgwire.
        let no_rows = sql.contains("RETURNING") && expected.is_some();
        let of_rest = if no_rows {
            Some(Vec::new())
        } else {
            expected.clone()
        };
        for (surface, got, expected) in [
            ("pgwire", pgwire, &expected),
            ("REST", rows_over_rest(sql).await, &of_rest),
        ] {
            if got != *expected && !(got.is_none() && declines) {
                wrong.push(format!("{surface} {sql}: {got:?}"));
            }
        }
        let kept = answer(&client, "SELECT id FROM a").await;
        let kept = kept.map(|rows| rows.map_or(0, |rows| rows.len()));
        if kept != Ok(3) {
            wrong.push(format!("after {sql}: a holds {kept:?}"));
            client
                .simple_query("INSERT INTO a VALUES (1,1,30)")
                .await
                .expect("the row back");
        }
    }
    assert_eq!(wrong, Vec::<String>::new());
    // Six declines (a sort by a column that is not selected, and a name two columns of a
    // subquery share), then the five wrong `RETURNING` lists.
    let declines = ["0A000"; 6].into_iter();
    assert_eq!(refused, declines.chain(["42P01"; 5]).collect::<Vec<_>>());
}

/// A sort key over a grouped query means the group key, whatever `HAVING` puts between
/// the projection and the aggregate. The counts run against the keys.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_sort_key_over_groups_is_the_group_key() {
    let server = TestPgServer::start().await.expect("server");
    let client = server.connect().await.expect("connect");
    for sql in [
        "CREATE TABLE h (id INT PRIMARY KEY, k INT)",
        "CREATE TABLE j (k INT PRIMARY KEY, name TEXT)",
        "INSERT INTO h VALUES (1,1),(2,1),(3,1),(4,2)",
        "INSERT INTO j VALUES (1,'z'),(2,'a')",
    ] {
        client.simple_query(sql).await.expect(sql);
    }
    let mut wrong = Vec::new();
    for (sql, expected) in [
        (
            "SELECT k, count(*) FROM h GROUP BY k HAVING count(*) > 0 ORDER BY h.k",
            vec!["1|3", "2|1"],
        ),
        (
            "SELECT j.name, count(*) FROM h JOIN j ON h.k = j.k GROUP BY j.name \
             HAVING count(*) > 0 ORDER BY j.name",
            vec!["a|1", "z|3"],
        ),
        (
            "SELECT k, count(*) FROM h GROUP BY k HAVING count(*) > 0 ORDER BY k + 1",
            vec!["1|3", "2|1"],
        ),
        (
            "SELECT k, count(*) FROM h GROUP BY k \
             HAVING count(*) < (SELECT count(*) FROM h) ORDER BY h.k",
            vec!["1|3", "2|1"],
        ),
        ("SELECT DISTINCT k FROM h ORDER BY h.k DESC", vec!["2", "1"]),
        (
            "SELECT j.name, count(*) FROM h JOIN j ON h.k = j.k GROUP BY j.name ORDER BY j.name",
            vec!["a|1", "z|3"],
        ),
        ("SELECT k FROM j ORDER BY (k) DESC", vec!["2", "1"]),
    ] {
        let pgwire = client.simple_query(sql).await.map(|messages| {
            messages
                .iter()
                .filter_map(|message| match message {
                    SimpleQueryMessage::Row(row) => Some(
                        (0..row.len())
                            .map(|cell| row.get(cell).unwrap_or("null"))
                            .collect::<Vec<_>>()
                            .join("|"),
                    ),
                    _ => None,
                })
                .collect::<Vec<_>>()
        });
        let pgwire = pgwire.map_err(|error| format!("{:?}", error.code()));
        // pgwire reads one table by a reader of its own, which has no `DISTINCT` and
        // takes no sort key in parentheses.
        let declined = sql.starts_with("SELECT DISTINCT") || sql.contains("BY (k)");
        let as_today = match &pgwire {
            Ok(rows) => !declined && *rows == expected,
            Err(code) => declined && code.contains("E0A000"),
        };
        if !as_today {
            wrong.push(format!("pgwire {sql}: {pgwire:?}"));
        }
        let (status, body) = over_rest(&server, sql).await;
        // A row is an object keyed by column name; the key columns sort before the count.
        let rows: Vec<String> = body["rows"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|row| row.as_object())
            .map(|row| {
                let mut cells: Vec<_> = row.iter().collect();
                cells.sort_by_key(|(name, _)| name.starts_with("count"));
                cells
                    .iter()
                    .map(|(_, value)| value.as_str().map_or(value.to_string(), str::to_string))
                    .collect::<Vec<_>>()
                    .join("|")
            })
            .collect();
        if status != 200 || rows != expected {
            wrong.push(format!("REST {sql}: {status} {body}"));
        }
    }
    assert_eq!(wrong, Vec::<String>::new());
}
