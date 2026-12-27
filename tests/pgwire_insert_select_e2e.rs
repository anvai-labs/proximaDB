// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! `INSERT INTO target SELECT * FROM source` over pgwire: every copied row is
//! a row of the target.
//!
//! Before this suite the copy kept the source's record envelope, so the target
//! answered `INSERT 0 n` and then no rows to a scan, and its columns, types,
//! defaults and constraints were not consulted. Every expected answer is
//! PostgreSQL 19.0's unless the test says otherwise.

#[path = "common/pg_server.rs"]
mod pg_server;
#[path = "common/pg_wire.rs"]
mod pg_wire;

use pg_server::TestPgServer;
use pg_wire::run_test as run;
use pg_wire::*;

/// A server of the test's own and a connection to it.
async fn connected() -> (TestPgServer, Wire) {
    let server = TestPgServer::start().await.expect("server");
    let wire = Wire::connect(&server, None).await;
    (server, wire)
}

/// One statement over the simple or the extended protocol.
async fn send(wire: &mut Wire, extended: bool, sql: &str) -> Vec<Msg> {
    if extended {
        wire.round_trip(&[parse(sql, &[]), bind(&[], 0), describe(b'P'), execute()])
            .await
    } else {
        wire.simple(sql).await
    }
}

/// The statement's tag, or its SQLSTATE when it was refused.
fn outcome(messages: &[Msg]) -> String {
    match messages.iter().find(|m| m.0 == b'E') {
        Some(error) => error.sqlstate(),
        None => command_tags(messages).join(","),
    }
}

async fn exec(wire: &mut Wire, sql: &str) {
    let messages = wire.simple(sql).await;
    assert_eq!(error(&messages), None, "`{sql}`");
}

/// A query's rows as sorted `a|b|c` lines, NULL as `∅`.
async fn lines(wire: &mut Wire, sql: &str) -> Vec<String> {
    let messages = wire.simple(sql).await;
    assert_eq!(error(&messages), None, "`{sql}`");
    let mut lines: Vec<String> = data_rows(&messages)
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|cell| cell.unwrap_or_else(|| "∅".to_string()))
                .collect::<Vec<_>>()
                .join("|")
        })
        .collect();
    lines.sort();
    lines
}

/// `(0..rows)` as a VALUES list, one `format` per row.
fn values(rows: usize, row: impl Fn(usize) -> String) -> String {
    (0..rows).map(row).collect::<Vec<_>>().join(", ")
}

/// Source and target tables with these column lists, the source filled.
async fn pair(
    server: &TestPgServer,
    wire: &mut Wire,
    source_columns: &str,
    source_rows: &str,
    target_columns: &str,
) -> (String, String) {
    let (source, target) = (server.unique_name("is_src"), server.unique_name("is_dst"));
    exec(wire, &format!("CREATE TABLE {source} ({source_columns})")).await;
    exec(wire, &format!("CREATE TABLE {target} ({target_columns})")).await;
    if !source_rows.is_empty() {
        exec(wire, &format!("INSERT INTO {source} VALUES {source_rows}")).await;
    }
    (source, target)
}

const SOURCE: &str = "id INT PRIMARY KEY, a TEXT, n INT";
const ROWS: &str = "(1, 'x', 10), (2, NULL, 20)";

/// The copied rows are the target's: a scan, a count, a key lookup, an UPDATE,
/// a DELETE and a second copy all see them, and the source is unchanged.
#[test]
fn copied_rows_belong_to_the_target() {
    run(async {
        let (server, mut wire) = connected().await;
        for extended in [false, true] {
            let (source, target) = pair(&server, &mut wire, SOURCE, ROWS, SOURCE).await;
            // Cached before the copy: the answers after it must be new.
            let all = format!("SELECT * FROM {target}");
            let count = format!("SELECT count(*) FROM {target}");
            assert_eq!(lines(&mut wire, &all).await, [""; 0]);
            assert_eq!(lines(&mut wire, &count).await, ["0"]);

            let copy = format!("INSERT INTO {target} SELECT * FROM {source}");
            assert_eq!(
                outcome(&send(&mut wire, extended, &copy).await),
                "INSERT 0 2"
            );
            assert_eq!(lines(&mut wire, &all).await, ["1|x|10", "2|∅|20"]);
            assert_eq!(lines(&mut wire, &count).await, ["2"]);
            assert_eq!(
                lines(&mut wire, &format!("{all} WHERE id = 1")).await,
                ["1|x|10"]
            );
            assert_eq!(outcome(&send(&mut wire, extended, &copy).await), "23505");

            for (change, tag) in [
                (
                    format!("UPDATE {target} SET n = 99 WHERE id = 1"),
                    "UPDATE 1",
                ),
                (format!("DELETE FROM {target} WHERE n = 20"), "DELETE 1"),
            ] {
                assert_eq!(outcome(&send(&mut wire, extended, &change).await), tag);
            }
            assert_eq!(lines(&mut wire, &all).await, ["1|x|99"]);
            assert_eq!(
                lines(&mut wire, &format!("SELECT * FROM {source}")).await,
                ["1|x|10", "2|∅|20"]
            );
        }
    });
}

/// Values are assigned by position, a column the source does not reach gets
/// its DEFAULT, a column list names the targets, and each value becomes the
/// target column's type as an assignment does.
#[test]
fn values_are_assigned_by_position_and_converted() {
    run(async {
        let (server, mut wire) = connected().await;
        let typed = "id INT PRIMARY KEY, d DATE, ts TIMESTAMP, r DOUBLE PRECISION, \
                     m NUMERIC(6,3), b BOOLEAN";
        let typed_row = "(1, '2026-01-15', '2026-01-16 10:20:30.5', 2.5, 12.345, true)";
        for (source_columns, rows, target_columns, list, expected) in [
            // Renamed columns.
            (
                SOURCE,
                ROWS,
                "k INT PRIMARY KEY, v TEXT, m INT",
                "",
                vec!["1|x|10", "2|∅|20"],
            ),
            // The same names in another order: position decides.
            (
                SOURCE,
                ROWS,
                "n INT PRIMARY KEY, a TEXT, id INT",
                "",
                vec!["1|x|10", "2|∅|20"],
            ),
            // A DEFAULT, and a column without one, past the source's columns.
            (
                SOURCE,
                ROWS,
                "id INT PRIMARY KEY, a TEXT, n INT, z INT DEFAULT 7, y TEXT",
                "",
                vec!["1|x|10|7|∅", "2|∅|20|7|∅"],
            ),
            // A column list, in any order and any case.
            (
                SOURCE,
                ROWS,
                "z INT DEFAULT 7, n INT, a TEXT, id INT PRIMARY KEY",
                "(ID, a, n)",
                vec!["7|10|x|1", "7|20|∅|2"],
            ),
            // Every value to TEXT, by its type's output function.
            (
                typed,
                typed_row,
                "a TEXT PRIMARY KEY, b TEXT, c TEXT, d TEXT, e TEXT, f TEXT",
                "",
                vec!["1|2026-01-15|2026-01-16 10:20:30.5|2.5|12.345|true"],
            ),
            // Rounding, a scale, and dates and timestamps into each other.
            (
                typed,
                typed_row,
                "id BIGINT PRIMARY KEY, d TIMESTAMP, ts DATE, r INT, m NUMERIC(6,1), b BOOLEAN",
                "",
                vec!["1|2026-01-15 00:00:00|2026-01-16|2|12.3|t"],
            ),
        ] {
            for extended in [false, true] {
                let (source, target) =
                    pair(&server, &mut wire, source_columns, rows, target_columns).await;
                let copy = format!("INSERT INTO {target} {list} SELECT * FROM {source}");
                let messages = send(&mut wire, extended, &copy).await;
                assert_eq!(error(&messages), None, "{target_columns}");
                assert_eq!(
                    lines(&mut wire, &format!("SELECT * FROM {target}")).await,
                    expected,
                    "{target_columns}"
                );
            }
        }
    });
}

/// A copy the target cannot take is refused with PostgreSQL's SQLSTATE, and
/// the target keeps exactly the rows it had. The column checks need no row.
#[test]
fn a_refused_copy_writes_nothing() {
    run(async {
        let (server, mut wire) = connected().await;
        let parent = server.unique_name("is_parent");
        exec(
            &mut wire,
            &format!("CREATE TABLE {parent} (id INT PRIMARY KEY)"),
        )
        .await;
        exec(&mut wire, &format!("INSERT INTO {parent} VALUES (10)")).await;
        let references =
            format!("id INT PRIMARY KEY, a TEXT, n INT, FOREIGN KEY (n) REFERENCES {parent}(id)");
        let mut wrong = Vec::new();
        for (rows, target_columns, list, held, sqlstate) in [
            // More source columns than target columns, with and without rows.
            (ROWS, "id INT PRIMARY KEY, a TEXT", "", "", "42601"),
            ("", "id INT PRIMARY KEY, a TEXT", "", "", "42601"),
            (ROWS, SOURCE, "(id, a)", "", "42601"),
            // … and fewer than the column list names.
            (
                ROWS,
                "id INT PRIMARY KEY, a TEXT, n INT, z INT",
                "(id, a, n, z)",
                "",
                "42601",
            ),
            (ROWS, SOURCE, "(id, a, nope)", "", "42703"),
            (ROWS, SOURCE, "(id, a, a)", "", "42701"),
            // A type no assignment converts, with and without rows.
            (ROWS, "id INT PRIMARY KEY, a INT, n INT", "", "", "42804"),
            ("", "id INT PRIMARY KEY, a INT, n INT", "", "", "42804"),
            (
                ROWS,
                "id INT PRIMARY KEY, a TEXT, n BOOLEAN",
                "",
                "",
                "42804",
            ),
            // NULL, and no value at all, for a NOT NULL column.
            (
                ROWS,
                "id INT PRIMARY KEY, a TEXT NOT NULL, n INT",
                "",
                "",
                "23502",
            ),
            (
                ROWS,
                "id INT PRIMARY KEY, a TEXT, n INT, z INT NOT NULL",
                "",
                "",
                "23502",
            ),
            // A value outside the target's type.
            (
                "(1, 'x', 10), (2, 'y', 40000)",
                "id INT PRIMARY KEY, a TEXT, n SMALLINT",
                "",
                "",
                "22003",
            ),
            // A key the target holds, and one the statement repeats.
            (ROWS, SOURCE, "", "(2, 'held', 1)", "23505"),
            (
                "(1, 'x', 10), (2, 'x', 20)",
                "n INT, a TEXT PRIMARY KEY, id INT",
                "",
                "",
                "23505",
            ),
            (
                "(1, 'x', 10), (2, 'x', 20)",
                "id INT PRIMARY KEY, a TEXT, n INT, UNIQUE (a)",
                "",
                "",
                "23505",
            ),
            (
                ROWS,
                "id INT PRIMARY KEY, a TEXT, n INT, UNIQUE (a)",
                "",
                "(9, 'x', 1)",
                "23505",
            ),
            (
                ROWS,
                "id INT PRIMARY KEY, a TEXT, n INT, CHECK (n < 20)",
                "",
                "",
                "23514",
            ),
            (ROWS, references.as_str(), "", "", "23503"),
        ] {
            for extended in [false, true] {
                let (source, target) = pair(&server, &mut wire, SOURCE, rows, target_columns).await;
                if !held.is_empty() {
                    exec(&mut wire, &format!("INSERT INTO {target} VALUES {held}")).await;
                }
                let copy = format!("INSERT INTO {target} {list} SELECT * FROM {source}");
                let messages = send(&mut wire, extended, &copy).await;
                assert_eq!(ready_status(&messages), "I");
                let got = outcome(&messages);
                let left = lines(&mut wire, &format!("SELECT count(*) FROM {target}")).await;
                let kept = if held.is_empty() { "0" } else { "1" };
                if got != sqlstate || left != [kept] {
                    wrong.push(format!(
                        "({target_columns}) {list}: {got} for {sqlstate}, {left:?} rows for {kept}"
                    ));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    });
}

/// The statement is one unit whatever its size: a bad row or a repeated key
/// thousands of rows in leaves nothing.
#[test]
fn a_large_copy_is_all_or_nothing() {
    run(async {
        let (server, mut wire) = connected().await;
        let rows = 2_500;
        let source_rows = values(rows, |i| {
            let n = if i == rows - 1 { 40_000 } else { i };
            format!("({i}, 'r', {n})")
        });
        for (target_columns, expected, count) in [
            (SOURCE, "INSERT 0 2500", "2500"),
            ("id INT PRIMARY KEY, a TEXT, n SMALLINT", "22003", "0"),
        ] {
            let (source, target) =
                pair(&server, &mut wire, SOURCE, &source_rows, target_columns).await;
            let copy = format!("INSERT INTO {target} SELECT * FROM {source}");
            assert_eq!(outcome(&wire.simple(&copy).await), expected);
            assert_eq!(
                lines(&mut wire, &format!("SELECT count(*) FROM {target}")).await,
                [count]
            );
        }
        // One row of the 2 500 meets a key the target holds.
        let (source, target) = pair(&server, &mut wire, SOURCE, &source_rows, SOURCE).await;
        exec(
            &mut wire,
            &format!("INSERT INTO {target} VALUES (1700, 'held', 0)"),
        )
        .await;
        let copy = format!("INSERT INTO {target} SELECT * FROM {source}");
        assert_eq!(outcome(&wire.simple(&copy).await), "23505");
        assert_eq!(
            lines(&mut wire, &format!("SELECT * FROM {target}")).await,
            ["1700|held|0"]
        );
    });
}

/// The copy checks the target's keys and writes under the lock an INSERT takes:
/// it waits for a transaction that has written the table, and then sees its row.
#[test]
fn a_copy_waits_for_a_transaction_that_wrote_the_target() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = Wire::connect(&server, None).await;
        let mut b = Wire::connect(&server, None).await;
        let unique = "id INT PRIMARY KEY, a TEXT, n INT, UNIQUE (a)";
        let (source, target) = pair(&server, &mut a, SOURCE, ROWS, unique).await;
        exec(
            &mut a,
            &format!("BEGIN; INSERT INTO {target} VALUES (9, 'x', 0)"),
        )
        .await;
        let copy = format!("INSERT INTO {target} SELECT * FROM {source}");
        for (setting, sqlstate) in [
            ("SET lock_timeout = '300ms'", "55P03"),
            ("SET statement_timeout = '200ms'", "57014"),
        ] {
            exec(&mut b, setting).await;
            assert_eq!(outcome(&b.simple(&copy).await), sqlstate);
        }
        exec(&mut b, "SET statement_timeout = 0").await;
        exec(&mut a, "COMMIT").await;
        assert_eq!(outcome(&b.simple(&copy).await), "23505");
        assert_eq!(
            lines(&mut b, &format!("SELECT * FROM {target}")).await,
            ["9|x|0"]
        );
    });
}

/// A table copied into itself reads the rows it had when the statement began,
/// and each copy of a row in a table with no key is a row of its own.
#[test]
fn a_self_copy_reads_the_state_before_the_statement() {
    run(async {
        let (server, mut wire) = connected().await;
        let t = server.unique_name("is_self");
        exec(&mut wire, &format!("CREATE TABLE {t} (a TEXT, n INT)")).await;
        let rows = values(1_500, |i| format!("('r', {i})"));
        exec(&mut wire, &format!("INSERT INTO {t} VALUES {rows}")).await;
        let copy = format!("INSERT INTO {t} SELECT * FROM {t}");
        assert_eq!(outcome(&wire.simple(&copy).await), "INSERT 0 1500");
        assert_eq!(
            lines(&mut wire, &format!("SELECT count(*), sum(n) FROM {t}")).await,
            ["3000|2248500"]
        );

        let (keyed, _) = pair(&server, &mut wire, SOURCE, ROWS, SOURCE).await;
        let copy = format!("INSERT INTO {keyed} SELECT * FROM {keyed}");
        assert_eq!(outcome(&wire.simple(&copy).await), "23505");
        assert_eq!(
            lines(&mut wire, &format!("SELECT * FROM {keyed}")).await,
            ["1|x|10", "2|∅|20"]
        );
    });
}

/// A copy into a table with a vector column, or into a collection, inserts: a
/// key it holds is 23505 and the statement writes nothing. It replaced the row
/// and answered success. A deleted key is free again.
#[test]
fn a_copy_replaces_no_row_that_has_a_vector() {
    run(async {
        let (server, mut wire) = connected().await;
        let columns = "oid TEXT PRIMARY KEY, embedding VECTOR(2), tag TEXT";
        let (source, table) = pair(
            &server,
            &mut wire,
            columns,
            "('a', '[1,0]', 'new'), ('n', '[1,1]', 'new')",
            columns,
        )
        .await;
        let mut targets = vec![table];
        let (rest, url) = server.rest_client().expect("REST client");
        for engine in ["sst", "helix", "nova"] {
            let name = server.unique_name("is_coll");
            let created = rest
                .post(format!("{url}/api/v2/collections"))
                .header("x-tenant-id", "proximadb")
                .json(&serde_json::json!({
                    "name": name, "dimension": 2, "distance_metric": "cosine",
                    "storage_engine": engine,
                }))
                .send()
                .await
                .expect("create a collection");
            assert!(created.status().is_success(), "{engine}: {created:?}");
            exec(
                &mut wire,
                &format!("ALTER TABLE {name} ADD COLUMN tag TEXT"),
            )
            .await;
            targets.push(name);
        }
        for target in &targets {
            let all = format!("SELECT oid, tag FROM {target}");
            let copy = format!("INSERT INTO {target} (oid, embedding, tag) SELECT * FROM {source}");
            let first =
                format!("INSERT INTO {target} (oid, embedding, tag) VALUES ('a', '[0,1]', 'old')");
            exec(&mut wire, &first).await;
            for extended in [false, true] {
                let answer = outcome(&send(&mut wire, extended, &copy).await);
                assert_eq!(answer, "23505", "{target}");
                assert_eq!(lines(&mut wire, &all).await, ["a|old"], "{target}");
            }
            // A new row and an updated one in one statement: only the new one
            // is an insert.
            let upsert = format!(
                "INSERT INTO {target} (oid, embedding, tag) VALUES ('a', '[0,1]', 'up'), \
                 ('u', '[0,1]', 'up') ON CONFLICT (oid) DO UPDATE SET tag = EXCLUDED.tag"
            );
            exec(&mut wire, &upsert).await;
            assert_eq!(lines(&mut wire, &all).await, ["a|up", "u|up"], "{target}");
            exec(&mut wire, &format!("DELETE FROM {target} WHERE oid = 'a'")).await;
            assert_eq!(outcome(&wire.simple(&copy).await), "INSERT 0 2", "{target}");
            let copied = ["a|new", "n|new", "u|up"];
            assert_eq!(lines(&mut wire, &all).await, copied, "{target}");

            // The same from the engine's files: a held key among free ones, a
            // free key after a flushed delete, and no conflict at all.
            flush(&server, target).await;
            assert_eq!(outcome(&wire.simple(&copy).await), "23505", "{target}");
            assert_eq!(lines(&mut wire, &all).await, copied, "{target}");
            exec(
                &mut wire,
                &format!("DELETE FROM {target} WHERE oid IN ('a', 'n')"),
            )
            .await;
            flush(&server, target).await;
            assert_eq!(outcome(&wire.simple(&copy).await), "INSERT 0 2", "{target}");
            assert_eq!(lines(&mut wire, &all).await, copied, "{target}");
        }
    });
}

async fn flush(server: &TestPgServer, table: &str) {
    server
        .db()
        .force_flush_tenant_collection("proximadb", table)
        .await
        .expect("flush");
}

/// A source other than `SELECT * FROM one_table`, and a RETURNING list, are
/// not implemented: 0A000 and no row. (PostgreSQL runs them.) A missing source
/// is 42P01, and an explicit transaction refuses the statement.
#[test]
fn other_sources_are_refused_without_a_row() {
    run(async {
        let (server, mut wire) = connected().await;
        let (source, target) = pair(&server, &mut wire, SOURCE, ROWS, SOURCE).await;
        let mut wrong = Vec::new();
        for (query, sqlstate) in [
            (format!("SELECT id, a, n FROM {source}"), "0A000"),
            (format!("SELECT * FROM {source} WHERE id = 1"), "0A000"),
            (format!("SELECT * FROM {source} ORDER BY id"), "0A000"),
            (format!("SELECT * FROM {source} LIMIT 1"), "0A000"),
            (format!("SELECT id + 10, a, n FROM {source}"), "0A000"),
            (format!("SELECT * FROM {source} RETURNING id"), "0A000"),
            ("SELECT * FROM is_no_such_table".to_string(), "42P01"),
        ] {
            for extended in [false, true] {
                let insert = format!("INSERT INTO {target} {query}");
                let messages = send(&mut wire, extended, &insert).await;
                let got = outcome(&messages);
                if got != sqlstate {
                    wrong.push(format!("{query}: {got} for {sqlstate}"));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
        let copy = format!("INSERT INTO {target} SELECT * FROM {source}");
        assert_eq!(
            outcome(&wire.simple(&format!("BEGIN; {copy}")).await),
            "0A000"
        );
        exec(&mut wire, "ROLLBACK").await;
        assert_eq!(
            lines(&mut wire, &format!("SELECT count(*) FROM {target}")).await,
            ["0"]
        );
    });
}

/// Copied rows, and a row deleted by its empty-string key, are the same after
/// they reach a segment and after a restart replays the log.
#[test]
fn copied_and_deleted_rows_survive_a_flush_and_a_restart() {
    // Rows past this many leave memory for a segment. The process is this
    // test's own (nextest), and no thread is running yet.
    unsafe { std::env::set_var("PROXIMADB_RELATIONAL_SPILL_MAX_RESIDENT", "4") };
    run(async {
        let (mut server, mut wire) = connected().await;
        let source_rows = values(10, |i| format!("({i}, 'r{i}', {i})"));
        let target_columns = "k INT PRIMARY KEY, v TEXT, m BIGINT, z INT DEFAULT 7";
        let (source, target) = pair(&server, &mut wire, SOURCE, &source_rows, target_columns).await;
        let copy = format!("INSERT INTO {target} SELECT * FROM {source}");
        assert_eq!(outcome(&wire.simple(&copy).await), "INSERT 0 10");
        exec(&mut wire, &format!("DELETE FROM {target} WHERE k = 3")).await;

        let texts = server.unique_name("is_text");
        exec(
            &mut wire,
            &format!("CREATE TABLE {texts} (id TEXT PRIMARY KEY, n INT)"),
        )
        .await;
        let keys = values(6, |i| format!("('k{i}', {i})"));
        exec(
            &mut wire,
            &format!("INSERT INTO {texts} VALUES ('', 100), {keys}"),
        )
        .await;
        assert_eq!(
            outcome(
                &wire
                    .simple(&format!("DELETE FROM {texts} WHERE id = ''"))
                    .await
            ),
            "DELETE 1"
        );

        assert!(
            server.spill_segments() >= 2,
            "both tables must reach a segment, or this proves nothing about one"
        );

        let copied: Vec<String> = (0..10)
            .filter(|i| *i != 3)
            .map(|i| format!("{i}|r{i}|{i}|7"))
            .collect();
        let kept: Vec<String> = (0..6).map(|i| format!("k{i}|{i}")).collect();
        for generation in 0..3 {
            if generation > 0 {
                wire.close().await;
                server = server
                    .restart_with(std::time::Duration::from_millis(300), |_| {})
                    .await
                    .expect("restart");
                wire = Wire::connect(&server, None).await;
            }
            assert_eq!(
                lines(&mut wire, &format!("SELECT * FROM {target}")).await,
                copied,
                "generation {generation}"
            );
            assert_eq!(
                lines(&mut wire, &format!("SELECT * FROM {texts}")).await,
                kept,
                "generation {generation}"
            );
            assert_eq!(
                outcome(
                    &wire
                        .simple(&format!("INSERT INTO {target} (k) VALUES (4)"))
                        .await
                ),
                "23505"
            );
        }
    });
}

/// The row whose TEXT key is the empty string is a row like any other: UPDATE
/// and DELETE change it, by key and by another column, and never the row whose
/// key is the word `unknown`.
#[test]
fn an_empty_string_key_names_its_own_row() {
    run(async {
        let (server, mut wire) = connected().await;
        for extended in [false, true] {
            let t = server.unique_name("is_empty");
            exec(
                &mut wire,
                &format!("CREATE TABLE {t} (id TEXT PRIMARY KEY, n INT)"),
            )
            .await;
            exec(
                &mut wire,
                &format!("INSERT INTO {t} VALUES ('', 1), ('unknown', 2)"),
            )
            .await;
            for (sql, tag, rows) in [
                (
                    format!("UPDATE {t} SET n = 5 WHERE id = ''"),
                    "UPDATE 1",
                    vec!["unknown|2", "|5"],
                ),
                (
                    format!("DELETE FROM {t} WHERE id = ''"),
                    "DELETE 1",
                    vec!["unknown|2"],
                ),
                (
                    format!("INSERT INTO {t} VALUES ('', 6)"),
                    "INSERT 0 1",
                    vec!["unknown|2", "|6"],
                ),
                (
                    format!("DELETE FROM {t} WHERE n = 6"),
                    "DELETE 1",
                    vec!["unknown|2"],
                ),
            ] {
                assert_eq!(
                    outcome(&send(&mut wire, extended, &sql).await),
                    tag,
                    "{sql}"
                );
                assert_eq!(
                    lines(&mut wire, &format!("SELECT * FROM {t}")).await,
                    rows,
                    "{sql}"
                );
            }
        }
    });
}
