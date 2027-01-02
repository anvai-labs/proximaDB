// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! Tables of one name in several schemas are several tables: each statement
//! reads and changes the rows of the table it names, and of no other.

#[path = "common/pg_server.rs"]
mod pg_server;

use futures::SinkExt;
use pg_server::TestPgServer;
use proximadb::cluster::primary_pod_registry::{AssignmentReason, PrimaryPodRegistry};
use proximadb_catalog::{Catalog, CatalogTableSchema, TableIdentifier};
use std::sync::Arc;
use tokio_postgres::{Client, SimpleQueryMessage};

/// The rows a statement answers, or `ERROR <SQLSTATE>`.
async fn answer(client: &Client, sql: &str) -> String {
    match client.simple_query(sql).await {
        Ok(messages) => messages
            .iter()
            .filter_map(|message| match message {
                SimpleQueryMessage::Row(row) => Some(
                    (0..row.len())
                        .map(|i| row.get(i).unwrap_or("NULL"))
                        .collect::<Vec<_>>()
                        .join(","),
                ),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(" "),
        Err(error) => format!("ERROR {}", error.code().map_or("none", |code| code.code())),
    }
}

async fn connected() -> (TestPgServer, Client) {
    let server = TestPgServer::start().await.expect("server start");
    let client = server.connect().await.expect("connect");
    (server, client)
}

/// Run the statements in order and compare each answer; a statement without an
/// expected answer must succeed. All differences are reported together.
async fn check(client: &Client, steps: &[(&str, Option<&str>)]) {
    let mut wrong = Vec::new();
    for (sql, expected) in steps {
        let got = answer(client, sql).await;
        let right = match expected {
            Some(expected) => got == *expected,
            None => !got.starts_with("ERROR"),
        };
        if !right {
            wrong.push(format!("{sql}\n    want {expected:?}, got {got:?}"));
        }
    }
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn plain_tables_of_one_name_keep_their_own_rows() {
    let (_server, client) = connected().await;
    check(
        &client,
        &[
            ("CREATE NAMESPACE shop", None),
            ("CREATE NAMESPACE blog", None),
            ("CREATE TABLE orders (id INT PRIMARY KEY, n INT)", None),
            ("CREATE TABLE shop.orders (id INT PRIMARY KEY, n INT)", None),
            ("CREATE TABLE blog.orders (id INT PRIMARY KEY, n INT)", None),
            ("INSERT INTO orders VALUES (1,1)", None),
            ("INSERT INTO shop.orders VALUES (1,10),(2,20)", None),
            ("INSERT INTO blog.orders VALUES (1,100)", None),
            ("SELECT * FROM orders ORDER BY id", Some("1,1")),
            ("SELECT * FROM shop.orders ORDER BY id", Some("1,10 2,20")),
            ("SELECT * FROM blog.orders WHERE id = 1", Some("1,100")),
            ("SELECT count(*) FROM blog.orders", Some("1")),
            ("UPDATE blog.orders SET n = 0 WHERE id = 1", None),
            ("DELETE FROM shop.orders WHERE id = 1", None),
            ("SELECT * FROM orders ORDER BY id", Some("1,1")),
            ("SELECT * FROM shop.orders ORDER BY id", Some("2,20")),
            ("SELECT * FROM blog.orders ORDER BY id", Some("1,0")),
            ("TRUNCATE TABLE orders", None),
            ("SELECT * FROM shop.orders ORDER BY id", Some("2,20")),
            ("DROP TABLE blog.orders", None),
            ("SELECT * FROM shop.orders ORDER BY id", Some("2,20")),
            ("CREATE TABLE blog.orders (id INT PRIMARY KEY, n INT)", None),
            ("SELECT * FROM blog.orders", Some("")),
        ],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn vector_tables_of_one_name_keep_their_own_rows() {
    let (_server, client) = connected().await;
    let nearest = "ORDER BY embedding <-> '[1,0]'::vector LIMIT 5";
    check(
        &client,
        &[
            ("CREATE NAMESPACE shop", None),
            ("CREATE NAMESPACE blog", None),
            // First without a namesake in the default schema.
            ("CREATE TABLE shop.vec (id VARCHAR PRIMARY KEY, embedding VECTOR(2))", None),
            ("INSERT INTO shop.vec (id, embedding) VALUES ('s','[1,0]'::vector)", None),
            ("SELECT id FROM shop.vec", Some("s")),
            ("CREATE TABLE vec (id VARCHAR PRIMARY KEY, embedding VECTOR(2))", None),
            ("CREATE TABLE blog.vec (id VARCHAR PRIMARY KEY, embedding VECTOR(2))", None),
            ("INSERT INTO vec (id, embedding) VALUES ('d','[0,1]'::vector),('s','[0,2]'::vector)", None),
            ("SELECT id FROM vec ORDER BY id", Some("d s")),
            ("SELECT id FROM blog.vec", Some("")),
            (&format!("SELECT id FROM shop.vec {nearest}"), Some("s")),
            (&format!("SELECT id FROM blog.vec {nearest}"), Some("")),
            // The query cache holds the answers above: a write clears its own table's.
            ("INSERT INTO blog.vec (id, embedding) VALUES ('b','[1,0]'::vector)", None),
            (&format!("SELECT id FROM blog.vec {nearest}"), Some("b")),
            (&format!("SELECT id FROM shop.vec {nearest}"), Some("s")),
            (&format!("SELECT id FROM vec {nearest}"), Some("d s")),
            ("SELECT count(*) FROM shop.vec", Some("1")),
            ("UPDATE shop.vec SET embedding = '[9,9]'::vector WHERE id = 's'", None),
            ("SELECT embedding FROM vec WHERE id = 's'", Some("[0,2]")),
            ("SELECT embedding FROM shop.vec WHERE id = 's'", Some("[9,9]")),
            ("DELETE FROM shop.vec WHERE id = 's'", None),
            ("TRUNCATE TABLE blog.vec", None),
            ("SELECT id FROM vec ORDER BY id", Some("d s")),
            ("DROP TABLE shop.vec", None),
            ("SELECT id FROM vec ORDER BY id", Some("d s")),
        ],
    )
    .await;
}

/// `DROP SCHEMA … CASCADE` drops each table as `DROP TABLE` does, so a vector
/// table's collection goes with its folder. The log keeps its segment, as after
/// any drop of a collection.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cascade_removes_the_files_of_a_vector_table() {
    let (server, client) = connected().await;
    check(
        &client,
        &[
            ("CREATE SCHEMA shop", None),
            (
                "CREATE TABLE shop.vec (id VARCHAR PRIMARY KEY, embedding VECTOR(2))",
                None,
            ),
            (
                "INSERT INTO shop.vec (id, embedding) VALUES ('s','[1,0]'::vector)",
                None,
            ),
            ("SELECT id FROM shop.vec", Some("s")),
        ],
    )
    .await;
    let catalogs = server.db().catalog_manager().expect("a catalog");
    let resolved = catalogs
        .resolve_table_scoped("shop.vec", Some("proximadb"))
        .await;
    let (catalog, table) = resolved.expect("a name");
    let schema = catalog.get_table(&table).await.expect("the table");
    let collection = schema
        .properties
        .get("collection.id")
        .expect("the table's collection")
        .clone();
    let folder = server.data_dir().join(&collection);
    assert!(folder.exists(), "no folder {}", folder.display());

    check(&client, &[("DROP SCHEMA shop CASCADE", None)]).await;
    assert!(
        !folder.exists(),
        "{} stays after the drop",
        folder.display()
    );
}

/// The tables of the lifecycle test, and the rows each keeps.
const KEPT: &[(&str, &str)] = &[
    (
        "SELECT * FROM orders ORDER BY id",
        "1,1 2,1 3,1 4,1 5,1 6,1",
    ),
    (
        "SELECT * FROM shop.orders ORDER BY id",
        "1,20 2,20 3,20 4,20 5,20 6,20",
    ),
    ("SELECT n, count(*) FROM shop.orders GROUP BY n", "20,6"),
    ("SELECT * FROM blog.orders ORDER BY id", "9,9"),
    ("SELECT id FROM vec", "d"),
    ("SELECT id FROM shop.vec", "s"),
];

/// Spilled segments, published files, a table made again under a dropped name, and
/// the log: each table finds its own rows after a server that was killed.
#[test]
fn tables_of_one_name_keep_their_own_rows_after_a_crash() {
    const DIR: &str = "SAME_TABLE_NAME_DIR";
    // Rows past this many leave memory for a segment. The process is this test's own.
    unsafe { std::env::set_var("PROXIMADB_RELATIONAL_SPILL_MAX_RESIDENT", "4") };
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .expect("runtime");
    if let Some(dir) = std::env::var_os(DIR) {
        runtime.block_on(write_and_die(dir.into()));
    }
    let tmp = tempfile::tempdir().expect("tempdir");
    let died = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--exact",
            "tables_of_one_name_keep_their_own_rows_after_a_crash",
            "--nocapture",
        ])
        .env(DIR, tmp.path())
        .output()
        .expect("start the writer");
    let text = String::from_utf8_lossy(&died.stdout);
    assert!(
        text.contains("everything is written") && !died.status.success(),
        "the writer must write all and be killed: {text}\n{}",
        String::from_utf8_lossy(&died.stderr)
    );
    runtime.block_on(async {
        let server = TestPgServer::start_in_dir(tmp.path().to_path_buf())
            .await
            .expect("start after the crash");
        let client = server.connect().await.expect("connect");
        let steps: Vec<_> = KEPT.iter().map(|(sql, rows)| (*sql, Some(*rows))).collect();
        check(&client, &steps).await;
        // Dropping one leaves the segments and the published files of the others.
        check(
            &client,
            &[
                ("DROP TABLE blog.orders", None),
                ("DROP TABLE orders", None),
            ],
        )
        .await;
        check(&client, &steps[1..3]).await;
        server.shutdown().await;
    });
}

/// Fill the tables, check them, and end the process without a shutdown.
async fn write_and_die(dir: std::path::PathBuf) -> ! {
    let server = TestPgServer::start_in_dir(dir).await.expect("server start");
    let client = server.connect().await.expect("connect");
    let rows = |n: i32| {
        (1..=6)
            .map(|id| format!("({id},{n})"))
            .collect::<Vec<_>>()
            .join(",")
    };
    let mut steps: Vec<String> = ["shop", "blog"]
        .iter()
        .map(|schema| format!("CREATE NAMESPACE {schema}"))
        .collect();
    for (table, n) in [("orders", 1), ("shop.orders", 2), ("blog.orders", 3)] {
        steps.push(format!("CREATE TABLE {table} (id INT PRIMARY KEY, n INT)"));
        steps.push(format!("INSERT INTO {table} VALUES {}", rows(n)));
    }
    for (table, id) in [("vec", "d"), ("shop.vec", "s")] {
        steps.push(format!(
            "CREATE TABLE {table} (id VARCHAR PRIMARY KEY, embedding VECTOR(2))"
        ));
        steps.push(format!(
            "INSERT INTO {table} (id, embedding) VALUES ('{id}', '[1,0]'::vector)"
        ));
    }
    steps.extend(
        [
            "ALTER TABLE shop.orders MATERIALIZE",
            "ALTER TABLE blog.orders MATERIALIZE",
            "UPDATE shop.orders SET n = 20 WHERE id > 0",
            "DROP TABLE blog.orders",
            "CREATE TABLE blog.orders (id INT PRIMARY KEY, n INT)",
            "INSERT INTO blog.orders VALUES (9,9)",
        ]
        .map(str::to_string),
    );
    let steps: Vec<_> = steps
        .iter()
        .map(|sql| (sql.as_str(), None))
        .chain(KEPT.iter().map(|(sql, rows)| (*sql, Some(*rows))))
        .collect();
    check(&client, &steps).await;
    assert!(server.spill_segments() >= 2, "two tables reach a segment");
    println!("everything is written");
    std::process::abort();
}

/// A published table outside the default namespace answers an aggregate, with and
/// without rows written since, and not from its namesake.
#[tokio::test]
async fn a_published_table_of_a_namespace_answers_aggregates() {
    let (server, client) = connected().await;
    let grouped = "SELECT n, count(*) FROM shop.solo GROUP BY n ORDER BY n";
    check(
        &client,
        &[
            ("CREATE NAMESPACE shop", None),
            ("CREATE TABLE shop.solo (id INT PRIMARY KEY, n INT)", None),
            ("INSERT INTO shop.solo VALUES (1,2),(2,2)", None),
            ("ALTER TABLE shop.solo MATERIALIZE", None),
            (grouped, Some("2,2")),
            ("UPDATE shop.solo SET n = 20 WHERE id = 1", None),
            (grouped, Some("2,1 20,1")),
            ("CREATE TABLE solo (id INT PRIMARY KEY, n INT)", None),
            ("INSERT INTO solo VALUES (7,7)", None),
            ("ALTER TABLE solo MATERIALIZE", None),
            ("SELECT n, count(*) FROM solo GROUP BY n", Some("7,1")),
        ],
    )
    .await;
    server.shutdown().await;
}

/// One statement over two tables of one name reads each of them, whether its rows are
/// in the row store, published, or one of each. Every answer is PostgreSQL 19's, but that
/// a name without quotes is taken as written first (TD-OLAP-18).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_statement_reads_two_tables_of_one_name() {
    let (server, client) = connected().await;
    check(
        &client,
        &[
            ("CREATE NAMESPACE shop", None),
            ("CREATE NAMESPACE \"Shop\"", None),
            ("CREATE TABLE solo (id INT PRIMARY KEY, n INT)", None),
            (
                "CREATE TABLE shop.solo (id INT PRIMARY KEY, n INT, extra TEXT)",
                None,
            ),
            (
                "CREATE TABLE \"Shop\".solo (id INT PRIMARY KEY, n INT)",
                None,
            ),
            ("INSERT INTO solo VALUES (1,10),(2,20)", None),
            ("INSERT INTO shop.solo VALUES (2,200,'x'),(3,300,'y')", None),
            ("INSERT INTO \"Shop\".solo VALUES (3,3000),(4,4000)", None),
        ],
    )
    .await;
    let queries = [
        (
            "SELECT a.n AS an, b.n AS bn FROM solo a JOIN shop.solo b ON a.id = b.id",
            "20,200",
        ),
        (
            "SELECT a.n AS an, b.n AS bn FROM shop.solo a JOIN solo b ON a.id = b.id",
            "200,20",
        ),
        (
            "SELECT b.extra AS e FROM solo a JOIN shop.solo b ON a.id = b.id",
            "x",
        ),
        (
            "SELECT id FROM solo UNION ALL SELECT id FROM shop.solo ORDER BY id",
            "1 2 2 3",
        ),
        (
            "SELECT id FROM solo WHERE id IN (SELECT id FROM shop.solo)",
            "2",
        ),
        (
            "SELECT id FROM solo WHERE id NOT IN (SELECT id FROM shop.solo)",
            "1",
        ),
        (
            "SELECT count(*) FROM solo a LEFT JOIN shop.solo b ON a.id = b.id WHERE b.id IS NULL",
            "1",
        ),
        (
            "SELECT id FROM \"Shop\".solo UNION ALL SELECT id FROM shop.solo ORDER BY id",
            "2 3 3 4",
        ),
        (
            "SELECT id FROM \"Shop\".solo WHERE id NOT IN (SELECT id FROM \"shop\".solo)",
            "4",
        ),
        (
            "SELECT a.n AS an, b.n AS bn FROM \"Shop\".solo a JOIN shop.solo b ON a.id = b.id",
            "3000,300",
        ),
    ];
    for publish in [None, Some("shop.solo"), Some("solo"), Some("\"Shop\".solo")] {
        if let Some(table) = publish {
            let statement = format!("ALTER TABLE {table} MATERIALIZE");
            check(&client, &[(statement.as_str(), None)]).await;
        }
        check(&client, &queries.map(|(sql, rows)| (sql, Some(rows)))).await;
    }
    // All three are published: a statement that the shared lowering declines goes to the
    // engine's own SQL planner, which reads a name without quotes in lower case.
    check(
        &client,
        &[
            (
                "SELECT a.n AS an, b.n AS bn FROM Shop.solo a JOIN shop.solo b ON a.id = b.id",
                Some("3000,300"),
            ),
            (
                "SELECT \"Shop\".solo.n AS an, shop.solo.n AS bn FROM \"Shop\".solo \
                 JOIN shop.solo ON \"Shop\".solo.id = shop.solo.id",
                Some("3000,300"),
            ),
            (
                "WITH solo AS (SELECT id FROM \"Shop\".solo) \
                 SELECT solo.id FROM solo JOIN shop.solo s ON solo.id = s.id",
                Some("3"),
            ),
            (
                "SELECT a.n AS an FROM \"Shop\".solo a JOIN shop.solo b ON a.id = b.id",
                Some("3000"),
            ),
            (
                "SELECT a.* FROM \"Shop\".solo a JOIN shop.solo b ON a.id = b.id",
                Some("3,3000"),
            ),
            (
                "SELECT count(*) FROM \"Shop\".solo a JOIN shop.solo b ON a.id = b.id \
                 JOIN \"Shop\".Solo c ON c.id = a.id",
                Some("1"),
            ),
            (
                "SELECT count(*) FROM public.solo a JOIN shop.solo b ON a.id = b.id \
                 JOIN \"Shop\".solo c ON c.id > b.id",
                Some("2"),
            ),
            (
                "SELECT solo.n AS an FROM \"Shop\".solo WHERE EXISTS \
                 (SELECT 1 FROM shop.solo s WHERE s.id = solo.id)",
                Some("3000"),
            ),
            // A `WITH` of a table's name beside that table.
            (
                "WITH solo AS (SELECT a.id FROM \"Shop\".solo a JOIN shop.solo b ON a.id = b.id) \
                 SELECT count(*) FROM solo JOIN public.solo p ON p.id = solo.id",
                Some("0"),
            ),
            (
                "WITH x AS (SELECT id FROM shop.solo) SELECT \"Shop\".solo.n \
                 FROM public.solo CROSS JOIN \"Shop\".solo ORDER BY \"Shop\".solo.n",
                Some("3000 3000 4000 4000"),
            ),
            // An alias of an inner query has the name of the outer query's table.
            (
                "WITH x AS (SELECT 1 AS one) SELECT count(*) FROM \"Shop\".solo WHERE EXISTS \
                 (SELECT 1 FROM shop.solo solo WHERE solo.id = \"Shop\".solo.id)",
                Some("1"),
            ),
            (
                "WITH x AS (SELECT id FROM shop.solo) SELECT count(*) FROM public.solo WHERE EXISTS \
                 (SELECT 1 FROM \"Shop\".solo WHERE \"Shop\".solo.id = public.solo.id)",
                Some("0"),
            ),
            // The engine shows the alias inside a derived table that has none of its own.
            (
                "SELECT count(*) FROM \"Shop\".solo a WHERE EXISTS \
                 (SELECT 1 FROM (SELECT a.id FROM shop.solo a) WHERE a.id = 4)",
                Some("ERROR 0A000"),
            ),
            // A column in brackets keeps its name.
            (
                "WITH w AS (SELECT 1 AS one) SELECT count(*) FROM shop.solo WHERE EXISTS \
                 (SELECT 1 FROM (SELECT (\"Shop\".solo.id) FROM \"Shop\".solo) x WHERE id = 3)",
                Some("2"),
            ),
            (
                "(SELECT n FROM \"Shop\".solo ORDER BY n DESC LIMIT 1) UNION ALL \
                 (SELECT max(shop.solo.n) FROM shop.solo) ORDER BY 1",
                Some("300 4000"),
            ),
            (
                "SELECT * FROM \"Shop\".solo JOIN shop.solo USING (id)",
                Some("3,3000,300,y"),
            ),
            (
                "SELECT * FROM shop.solo RIGHT JOIN \"Shop\".solo USING (id)",
                Some("3,300,y,3000 4,NULL,NULL,4000"),
            ),
            // The engine reads these from the wrong side, or a name of a `WITH RECURSIVE`
            // as a table.
            (
                "SELECT count(*) FROM (SELECT id FROM public.solo) WHERE EXISTS \
                 (SELECT 1 FROM \"Shop\".solo JOIN shop.solo USING (id) WHERE id = 3) \
                 UNION ALL SELECT 0",
                Some("ERROR 0A000"),
            ),
            (
                "WITH RECURSIVE solo AS (SELECT id FROM solo UNION ALL SELECT id + 10 FROM solo \
                 WHERE id < 10) SELECT solo.id FROM solo JOIN shop.solo s ON true \
                 JOIN \"Shop\".solo t ON true",
                Some("ERROR 0A000"),
            ),
            (
                "SELECT count(*) FROM public.solo WHERE EXISTS \
                 (SELECT 1 FROM \"Shop\".solo JOIN shop.solo USING (id) WHERE id = 3)",
                Some("ERROR 0A000"),
            ),
            (
                "WITH RECURSIVE a AS (SELECT id FROM solo), solo AS (SELECT id FROM \"Shop\".solo) \
                 SELECT a.id FROM a JOIN shop.solo s ON a.id = s.id",
                Some("ERROR 0A000"),
            ),
            // The alias of a join hides its tables, which its own `ON` still names.
            (
                "SELECT count(*) FROM (\"Shop\".solo JOIN shop.solo \
                 ON \"Shop\".solo.id = shop.solo.id) x",
                Some("ERROR 0A000"),
            ),
        ],
    )
    .await;
    server.shutdown().await;
}

/// Two databases are two tenants: a schema and a table of one name in both have their own
/// rows, and each lists its own only, under the names that SQL gives them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn each_database_has_its_own_schemas_and_lists_no_other() {
    let server = TestPgServer::start().await.expect("server start");
    for (database, id) in [("one", "1"), ("two", "2")] {
        let client = server.connect_to(database).await.expect("connect");
        check(
            &client,
            &[
                ("CREATE SCHEMA shop", None),
                (&format!("CREATE SCHEMA only_{database}"), None),
                ("CREATE TABLE shop.orders (id INT PRIMARY KEY)", None),
                (&format!("INSERT INTO shop.orders VALUES ({id})"), None),
                ("CREATE TABLE orders (id INT PRIMARY KEY)", None),
                (&format!("INSERT INTO orders VALUES ({id}0)"), None),
            ],
        )
        .await;
    }
    for (database, id) in [("one", "1"), ("two", "2")] {
        let client = server.connect_to(database).await.expect("connect");
        let schemas = format!("information_schema only_{database} pg_catalog public shop");
        check(
            &client,
            &[
                ("SELECT id FROM shop.orders", Some(id)),
                ("SELECT id FROM public.orders", Some(&format!("{id}0"))),
                (
                    "SELECT schema_name FROM information_schema.schemata ORDER BY 1",
                    Some(&schemas),
                ),
                (
                    "SELECT nspname FROM pg_namespace ORDER BY nspname",
                    Some(&schemas),
                ),
                (
                    "SELECT table_schema, table_name FROM information_schema.tables ORDER BY 1",
                    Some("public,orders shop,orders"),
                ),
                (
                    "SELECT tablename FROM pg_tables WHERE schemaname = current_schema()",
                    Some("orders"),
                ),
                (
                    "SELECT tablename FROM pg_tables WHERE tablename ~ 'o'",
                    Some("ERROR 0A000"),
                ),
            ],
        )
        .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_reference_stays_with_the_table_it_was_declared_against() {
    let (_server, client) = connected().await;
    check(
        &client,
        &[
            (r#"CREATE TABLE "Parent" (id INT PRIMARY KEY)"#, None),
            (r#"INSERT INTO "Parent" VALUES (1)"#, None),
            // Declared against "Parent", the one table `parent` folds to.
            (
                "CREATE TABLE c (id INT PRIMARY KEY, p INT, FOREIGN KEY (p) REFERENCES parent(id))",
                None,
            ),
            (r#"CREATE TABLE "parent" (id INT PRIMARY KEY)"#, None),
            (r#"INSERT INTO "parent" VALUES (2)"#, None),
            ("INSERT INTO c VALUES (1,1)", None),
            ("INSERT INTO c VALUES (2,2)", Some("ERROR 23503")),
            (r#"DELETE FROM "Parent" WHERE id = 1"#, Some("ERROR 23503")),
            (r#"DELETE FROM "parent" WHERE id = 2"#, None),
            // A table dropped and created again is another table.
            (r#"DROP TABLE "Parent""#, None),
            ("INSERT INTO c VALUES (3,1)", Some("ERROR 42P01")),
            (r#"CREATE TABLE "Parent" (id INT PRIMARY KEY)"#, None),
            (r#"INSERT INTO "Parent" VALUES (3)"#, None),
            ("INSERT INTO c VALUES (4,3)", Some("ERROR 42P01")),
        ],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_quoted_table_is_named_alike_in_every_clause() {
    let (_server, client) = connected().await;
    check(
        &client,
        &[
            (r#"CREATE TABLE "Qt" (id INT PRIMARY KEY, n INT)"#, None),
            (
                r#"INSERT INTO "Qt" VALUES (1,1) RETURNING "Qt".*"#,
                Some("1,1"),
            ),
            (
                r#"INSERT INTO "Qt" VALUES (1,2) ON CONFLICT (id) DO UPDATE SET n = "Qt".n + excluded.n RETURNING n"#,
                Some("3"),
            ),
            (
                r#"INSERT INTO public."Qt" VALUES (1,2) ON CONFLICT (id) DO UPDATE SET n = "Qt".n + excluded.n RETURNING "Qt".n"#,
                Some("5"),
            ),
        ],
    )
    .await;
}

/// Every statement names a missing table the same way, without the statement's quotes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_missing_quoted_table_is_named_without_its_quotes() {
    let (_server, client) = connected().await;
    for sql in [
        r#"SELECT * FROM "Gone""#,
        r#"INSERT INTO "Gone" (id) VALUES (1)"#,
        r#"UPDATE "Gone" SET id = 2 WHERE id = 1"#,
        r#"DELETE FROM "Gone" WHERE id = 1"#,
        r#"TRUNCATE TABLE "Gone""#,
    ] {
        let error = client.simple_query(sql).await.expect_err(sql);
        let said = error.as_db_error().expect(sql).message();
        assert_eq!(said, r#"relation "Gone" does not exist"#, "{sql}");
    }
}

/// A child whose record cannot be read stops the parent's DELETE: it is never passed over.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_delete_does_not_pass_a_child_it_cannot_check() {
    let (server, client) = connected().await;
    check(
        &client,
        &[
            ("CREATE TABLE par (id INT PRIMARY KEY)", None),
            (
                "CREATE TABLE kid (id INT PRIMARY KEY, p INT, FOREIGN KEY (p) REFERENCES par (id))",
                None,
            ),
            ("INSERT INTO par VALUES (1)", None),
            ("INSERT INTO kid VALUES (1, 1)", None),
        ],
    )
    .await;
    let healthy = client.simple_query("DELETE FROM par WHERE id = 1").await;
    healthy.expect_err("a referenced row is kept");
    damage_reference(&server, "kid").await;
    assert_eq!(stored_reference(&server, "kid").await.0, None);
    let answer = client.simple_query("DELETE FROM par WHERE id = 1").await;
    let refused = answer.expect_err("the child cannot be checked");
    let said = refused.as_db_error().expect("an error").message();
    assert!(said.contains("improper name"), "{said}");
}

/// The catalog entry of `table`, as the server's tenant calls it.
async fn entry_of(
    server: &TestPgServer,
    table: &str,
) -> (Arc<dyn Catalog>, TableIdentifier, CatalogTableSchema) {
    let catalogs = server.db().catalog_manager().expect("a catalog");
    let resolved = catalogs
        .resolve_table_scoped(table, Some("proximadb"))
        .await;
    let (catalog, id) = resolved.expect("a name");
    let schema = catalog.get_table(&id).await.expect("the table");
    (catalog, id, schema)
}

/// Leave `table`'s FOREIGN KEY naming a parent that cannot be read, as a damaged
/// record would.
async fn damage_reference(server: &TestPgServer, table: &str) {
    use proximadb_catalog::ColumnConstraint::ForeignKey;
    let (catalog, id, mut schema) = entry_of(server, table).await;
    for constraint in &mut schema.relational_capabilities.constraints {
        if let ForeignKey {
            references_table,
            references_object_id,
            ..
        } = constraint
        {
            *references_table = "\"".to_string();
            *references_object_id = None;
        }
    }
    catalog.replace_table(&id, schema).await.expect("replaced");
}

/// The name the catalog records for the collection of `table`.
async fn collection_name_of(server: &TestPgServer, table: &str) -> String {
    let (_, _, schema) = entry_of(server, table).await;
    schema.properties["collection.name"].clone()
}

/// The collection behind a table is called as the resolver calls the table, not as
/// the statement wrote it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_collection_of_a_table_does_not_carry_the_statements_quotes() {
    let (server, client) = connected().await;
    let columns = "(id VARCHAR PRIMARY KEY, embedding VECTOR(2))";
    for name in [r#""vt""#, "public.pv", r#""Mixed""#] {
        check(
            &client,
            &[(&format!("CREATE TABLE {name} {columns}"), None)],
        )
        .await;
    }
    for (table, called) in [("vt", "vt"), ("pv", "pv"), (r#""Mixed""#, r#""Mixed""#)] {
        assert_eq!(collection_name_of(&server, table).await, called, "{table}");
    }
}

/// The object id that `table`'s first FOREIGN KEY stored, and `table`'s own.
async fn stored_reference(server: &TestPgServer, table: &str) -> (Option<u64>, Option<u64>) {
    use proximadb_catalog::ColumnConstraint::ForeignKey;
    let (_, _, schema) = entry_of(server, table).await;
    let constraints = schema.relational_capabilities.constraints.iter();
    let referred = constraints
        .filter_map(|constraint| match constraint {
            ForeignKey {
                references_object_id,
                ..
            } => Some(*references_object_id),
            _ => None,
        })
        .next()
        .expect("a foreign key");
    (referred, schema.object_id)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_table_that_refers_to_itself_stores_its_own_id() {
    let (server, client) = connected().await;
    check(
        &client,
        &[
            (
                "CREATE TABLE tree (id INT PRIMARY KEY, up INT, FOREIGN KEY (up) REFERENCES tree(id))",
                None,
            ),
            ("INSERT INTO tree VALUES (1,NULL)", None),
            ("INSERT INTO tree VALUES (2,1)", None),
            ("INSERT INTO tree VALUES (3,9)", Some("ERROR 23503")),
        ],
    )
    .await;
    let (referred, own) = stored_reference(&server, "tree").await;
    assert!(own.is_some_and(|id| id > 0), "{own:?}");
    assert_eq!(referred, own);
}

/// The one reference that resolves by name: the parent did not exist when it was
/// declared. PostgreSQL refuses the declaration with 42P01 (TD-FK debt).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_reference_declared_before_its_parent_follows_the_name() {
    let (server, client) = connected().await;
    check(
        &client,
        &[
            (
                "CREATE TABLE c (id INT PRIMARY KEY, p INT, FOREIGN KEY (p) REFERENCES later(id))",
                None,
            ),
            ("INSERT INTO c VALUES (1,1)", Some("ERROR 42P01")),
            ("CREATE TABLE later (id INT PRIMARY KEY)", None),
            ("INSERT INTO later VALUES (1)", None),
            ("INSERT INTO c VALUES (2,1)", None),
            ("INSERT INTO c VALUES (3,9)", Some("ERROR 23503")),
            ("DROP TABLE later", None),
            ("CREATE TABLE later (id INT PRIMARY KEY)", None),
            ("INSERT INTO later VALUES (9)", None),
            ("INSERT INTO c VALUES (4,9)", None),
        ],
    )
    .await;
    assert_eq!(stored_reference(&server, "c").await.0, None);
}

/// `c` and `u` refer to the key and to a UNIQUE column of `shop."Parent"`, the one
/// table `shop.parent` named when they were declared. Both namesakes made afterwards
/// share the rows the children hold, `(1,10)`, with it and no other: `shop."parent"`
/// has (2,20) and `public.parent` (5,50). So the set-up succeeds whichever table a
/// statement checks, and each later answer tells which one it was.
async fn referring_among_namesakes() -> (TestPgServer, Client) {
    let (server, client) = connected().await;
    let columns = "(id INT PRIMARY KEY, code INT UNIQUE)";
    check(
        &client,
        &[
            ("CREATE SCHEMA shop", None),
            (&format!(r#"CREATE TABLE shop."Parent" {columns}"#), None),
            (r#"INSERT INTO shop."Parent" VALUES (1,10),(3,30)"#, None),
            (
                "CREATE TABLE c (id INT PRIMARY KEY, p INT, FOREIGN KEY (p) REFERENCES shop.parent(id))",
                None,
            ),
            (
                "CREATE TABLE u (id INT PRIMARY KEY, code INT, FOREIGN KEY (code) REFERENCES shop.parent(code))",
                None,
            ),
            (&format!(r#"CREATE TABLE shop."parent" {columns}"#), None),
            (r#"INSERT INTO shop."parent" VALUES (1,10),(2,20)"#, None),
            (&format!("CREATE TABLE parent {columns}"), None),
            ("INSERT INTO parent VALUES (5,50)", None),
            ("INSERT INTO c VALUES (1,1)", None),
            ("INSERT INTO u VALUES (1,10)", None),
        ],
    )
    .await;
    (server, client)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_update_follows_the_referenced_table_not_its_name() {
    let (_server, client) = referring_among_namesakes().await;
    check(
        &client,
        &[
            // The child's side.
            ("UPDATE c SET p = 2 WHERE id = 1", Some("ERROR 23503")),
            ("UPDATE c SET p = 5 WHERE id = 1", Some("ERROR 23503")),
            ("UPDATE c SET p = 3 WHERE id = 1", None),
            ("UPDATE u SET code = 20 WHERE id = 1", Some("ERROR 23503")),
            // The parent's side: only the referenced table's value is held.
            (r#"UPDATE shop."parent" SET code = 11 WHERE id = 1"#, None),
            ("UPDATE parent SET code = 51 WHERE id = 5", None),
            (
                r#"UPDATE shop."Parent" SET code = 11 WHERE id = 1"#,
                Some("ERROR 23503"),
            ),
            (r#"UPDATE shop."Parent" SET code = 31 WHERE id = 3"#, None),
            ("SELECT * FROM c", Some("1,3")),
            ("SELECT * FROM u", Some("1,10")),
        ],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_upsert_follows_the_referenced_table_not_its_name() {
    let (_server, client) = referring_among_namesakes().await;
    let child = "ON CONFLICT (id) DO UPDATE SET p = excluded.p";
    let parent = "ON CONFLICT (id) DO UPDATE SET code = excluded.code";
    check(
        &client,
        &[
            (
                &format!("INSERT INTO c VALUES (2,2) {child}"),
                Some("ERROR 23503"),
            ),
            (
                &format!("INSERT INTO c VALUES (1,2) {child}"),
                Some("ERROR 23503"),
            ),
            (&format!("INSERT INTO c VALUES (1,3) {child}"), None),
            (&format!("INSERT INTO c VALUES (2,1) {child}"), None),
            (
                &format!(r#"INSERT INTO shop."parent" VALUES (1,11) {parent}"#),
                None,
            ),
            (
                &format!(r#"INSERT INTO shop."Parent" VALUES (1,11) {parent}"#),
                Some("ERROR 23503"),
            ),
            ("SELECT * FROM c ORDER BY id", Some("1,3 2,1")),
            (r#"SELECT code FROM shop."Parent" WHERE id = 1"#, Some("10")),
        ],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_insert_select_follows_the_referenced_table_not_its_name() {
    let (_server, client) = referring_among_namesakes().await;
    check(
        &client,
        &[
            ("CREATE TABLE src (id INT PRIMARY KEY, p INT)", None),
            ("INSERT INTO src VALUES (2,2)", None),
            ("INSERT INTO c SELECT * FROM src", Some("ERROR 23503")),
            ("UPDATE src SET p = 3 WHERE id = 2", None),
            ("INSERT INTO c SELECT * FROM src", None),
            ("SELECT * FROM c ORDER BY id", Some("1,1 2,3")),
        ],
    )
    .await;
}

/// `COPY … FROM STDIN` of `rows`: the rows copied, or `ERROR <SQLSTATE>`.
async fn copied(client: &Client, statement: &str, rows: &'static str) -> String {
    let outcome = async {
        let mut sink = std::pin::pin!(client.copy_in(statement).await?);
        sink.send(bytes::Bytes::from_static(rows.as_bytes()))
            .await?;
        sink.as_mut().finish().await
    };
    match outcome.await {
        Ok(rows) => rows.to_string(),
        Err(error) => format!("ERROR {}", error.code().map_or("none", |code| code.code())),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_copy_follows_the_referenced_table_not_its_name() {
    let (_server, client) = referring_among_namesakes().await;
    let into_c = "COPY c FROM STDIN";
    assert_eq!(copied(&client, into_c, "2\t2\n").await, "ERROR 23503");
    assert_eq!(copied(&client, into_c, "2\t3\n").await, "1");
    let into_u = "COPY u FROM STDIN";
    assert_eq!(copied(&client, into_u, "2\t20\n").await, "ERROR 23503");
    assert_eq!(copied(&client, into_u, "2\t30\n").await, "1");
    check(
        &client,
        &[
            ("SELECT * FROM c ORDER BY id", Some("1,1 2,3")),
            ("SELECT * FROM u ORDER BY id", Some("1,10 2,30")),
        ],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_transaction_follows_the_referenced_table_not_its_name() {
    let (_server, client) = referring_among_namesakes().await;
    for (statement, expected) in [
        ("INSERT INTO c VALUES (2,2)", "ERROR 23503"),
        ("UPDATE c SET p = 2 WHERE id = 1", "ERROR 23503"),
        (r#"DELETE FROM shop."Parent" WHERE id = 1"#, "ERROR 23503"),
        (
            r#"UPDATE shop."Parent" SET code = 11 WHERE id = 1"#,
            "ERROR 23503",
        ),
    ] {
        check(&client, &[("BEGIN", None)]).await;
        let mut got = answer(&client, statement).await;
        // The refusal may be the statement's own or COMMIT's.
        if !got.starts_with("ERROR") {
            got = answer(&client, "COMMIT").await;
        }
        assert_eq!(got, expected, "{statement}");
        check(&client, &[("ROLLBACK", None)]).await;
    }
    check(
        &client,
        &[
            ("BEGIN", None),
            ("INSERT INTO c VALUES (2,3)", None),
            (r#"DELETE FROM shop."parent" WHERE id = 1"#, None),
            ("COMMIT", None),
            ("SELECT * FROM c ORDER BY id", Some("1,1 2,3")),
            (r#"SELECT id FROM shop."parent""#, Some("2")),
            (
                r#"SELECT * FROM shop."Parent" ORDER BY id"#,
                Some("1,10 3,30"),
            ),
        ],
    )
    .await;
}

/// The same server again, with `tables` bound to another pod than this one.
async fn bound_elsewhere(server: TestPgServer, tables: &[&str]) -> (TestPgServer, Client) {
    let server = server
        .restart_with(std::time::Duration::ZERO, |config| {
            let path = config.server.data_dir.join("primary_pods/registry.json");
            let registry = PrimaryPodRegistry::load_or_create_at(path);
            for table in tables {
                registry.assign("proximadb", *table, "pod-other", AssignmentReason::Create);
            }
        })
        .await
        .expect("restart");
    let client = server.connect().await.expect("connect");
    (server, client)
}

/// A pod is bound to a table, so every spelling of its name is refused on another pod.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_pod_binding_holds_for_every_spelling_of_its_table() {
    let (server, client) = connected().await;
    check(
        &client,
        &[
            ("CREATE TABLE orders (id INT PRIMARY KEY, v INT)", None),
            ("INSERT INTO orders VALUES (1, 1)", None),
        ],
    )
    .await;
    let (_server, client) = bound_elsewhere(server, &["orders"]).await;
    let refused = Some("ERROR 57P03");
    check(
        &client,
        &[
            ("INSERT INTO orders VALUES (2, 2)", refused),
            ("INSERT INTO Orders VALUES (3, 3)", refused),
            ("INSERT INTO PUBLIC.ORDERS VALUES (4, 4)", refused),
            ("UPDATE Orders SET v = 9 WHERE id = 1", refused),
            ("DELETE FROM public.Orders WHERE id = 1", refused),
            ("TRUNCATE Orders", refused),
        ],
    )
    .await;
    check(&client, &[("SELECT id, v FROM orders", Some("1,1"))]).await;
    // Last: what a connection does after a refused COPY is not this test's subject.
    let copy = "COPY Orders FROM STDIN";
    assert_eq!(copied(&client, copy, "5\t5\n").await, "ERROR 57P03");
}
