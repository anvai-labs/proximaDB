// Copyright (C) 2026 ProximaDB
// SPDX-License-Identifier: Apache-2.0
//! pgwire implicit transactions, read-your-writes, command tags and RETURNING
//! (ADR-018 amendment 2026-12-15 "implicit transaction boundaries"; ADR-095 D3).
//!
//! Every expected answer here is PostgreSQL 19.0's, recorded on the raw wire
//! (2026-12-21, `/tmp/txn_census` on the author's machine; the oracle script is
//! `notes/pg_oracle.sh`). The driver-compatibility matrix of 2026-12-14..16
//! found each of these shapes diverging:
//!
//! 1. an implicit multi-statement transaction was not atomic — `INSERT …;
//!    SELECT 1/0` in one simple Query kept the row, and an extended group
//!    whose third statement hit a duplicate key kept the first two;
//! 2. a transaction did not read its own writes, and tagged its DML
//!    `UPDATE 0` / `INSERT 0 <literal count>` without executing it;
//! 3. `INSERT/UPDATE/DELETE … RETURNING` wrote the row but described no
//!    columns and returned none.
//!
//! Plus the transaction-control answers in scope: an error inside a
//! transaction (25P02 until ROLLBACK, `COMMIT` tagging `ROLLBACK`),
//! `ROLLBACK; SELECT 1` in one message, `SET TRANSACTION READ ONLY` outside a
//! transaction (a WARNING in PostgreSQL, not a leak into the next one), what a
//! second connection sees, and durability across a restart.

#[path = "common/pg_server.rs"]
mod pg_server;
#[path = "common/pg_wire.rs"]
mod pg_wire;

use pg_server::TestPgServer;
use pg_wire::*;

use pg_wire::run_test as run;

async fn connect(server: &TestPgServer) -> Wire {
    Wire::connect(server, None).await
}

/// A statement succeeded (no ErrorResponse) and answered exactly `columns`
/// and `rows`: the RETURNING contract in one assertion.
fn expect_result(messages: &[Msg], columns: &[(&str, i32)], rows: &[&[&str]]) {
    assert_eq!(error(messages), None, "{messages:?}");
    let columns: Vec<Vec<(String, i32)>> = vec![
        columns
            .iter()
            .map(|(name, oid)| (name.to_string(), *oid))
            .collect(),
    ];
    assert_eq!(described_columns(messages), columns, "{messages:?}");
    let rows: Vec<Vec<Option<String>>> = rows
        .iter()
        .map(|row| {
            row.iter()
                .map(|cell| Some(cell.to_string()))
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(data_rows(messages), rows, "{messages:?}");
}

/// The transaction-ending statement answered `ROLLBACK` and left the session
/// idle with nothing in `table`.
async fn expect_rolled_back_and_empty(wire: &mut Wire, messages: &[Msg], table: &str) {
    assert_eq!(command_tags(messages), ["ROLLBACK"], "{messages:?}");
    assert_eq!(ready_status(messages), "I");
    assert_eq!(
        count(wire, &format!("SELECT count(*) FROM {table}")).await,
        0
    );
}

/// The statement answered exactly one WARNING.
fn expect_notice(messages: &[Msg], code: &str, message: &str) {
    assert_eq!(
        notices(messages),
        [(code.to_string(), message.to_string())],
        "{messages:?}"
    );
}

/// Send one parameterless statement (Parse, Bind, Describe, Execute) and a
/// Sync without reading the answer — for a statement that must wait.
async fn send_statement(wire: &mut Wire, sql: &str) {
    for (tag, body) in one_statement(sql) {
        wire.send(tag, &body).await;
    }
    wire.send(b'S', &[]).await;
}

/// Create a fresh `(id BIGINT PRIMARY KEY, label VARCHAR)` table.
async fn table(wire: &mut Wire, name: &str) {
    let messages = wire
        .simple(&format!(
            "CREATE TABLE {name} (id BIGINT PRIMARY KEY, label VARCHAR)"
        ))
        .await;
    assert_eq!(error(&messages), None, "CREATE TABLE {name}");
    assert_eq!(command_tags(&messages), ["CREATE TABLE"]);
}

/// A server, two connections to it, and a fresh table named after `prefix`.
async fn two_connections(prefix: &str) -> (TestPgServer, Wire, Wire, String) {
    let server = TestPgServer::start().await.expect("server");
    let (mut a, b) = (connect(&server).await, connect(&server).await);
    let t = server.unique_name(prefix);
    table(&mut a, &t).await;
    (server, a, b, t)
}

async fn exec(wire: &mut Wire, sql: &str) {
    let messages = wire.simple(sql).await;
    assert_eq!(error(&messages), None, "`{sql}`");
}

/// `SELECT count(*) FROM <table> <where>` as a number.
async fn count(wire: &mut Wire, sql: &str) -> i64 {
    let messages = wire.simple(sql).await;
    assert_eq!(error(&messages), None, "`{sql}`");
    let rows = data_rows(&messages);
    assert_eq!(rows.len(), 1, "`{sql}` answered {rows:?}");
    rows[0][0]
        .as_deref()
        .and_then(|cell| cell.parse().ok())
        .unwrap_or_else(|| panic!("`{sql}` answered {rows:?}"))
}

/// `SELECT id, label FROM <table> ORDER BY id` as `id|label` rows.
async fn labeled_ids(wire: &mut Wire, table: &str) -> Vec<String> {
    let messages = wire
        .simple(&format!("SELECT id, label FROM {table} ORDER BY id"))
        .await;
    assert_eq!(error(&messages), None);
    data_rows(&messages)
        .into_iter()
        .map(|row| {
            row.iter()
                .map(|cell| cell.clone().unwrap_or_default())
                .collect::<Vec<_>>()
                .join("|")
        })
        .collect()
}

/// Parse + Bind + Describe(portal) + Execute of one parameterless statement,
/// text results — the shape a driver sends per statement.
fn one_statement(sql: &str) -> Vec<(u8, Vec<u8>)> {
    vec![parse(sql, &[]), bind(&[], 0), describe(b'P'), execute()]
}

/// One statement over the protocol under test.
async fn run_statement(wire: &mut Wire, sql: &str, extended: bool) -> Vec<Msg> {
    start_statement(wire, sql, extended).await;
    wire.until_ready().await
}

/// [`run_statement`] without reading the answer — for a statement that waits.
async fn start_statement(wire: &mut Wire, sql: &str, extended: bool) {
    if extended {
        send_statement(wire, sql).await;
    } else {
        wire.send(b'Q', &cstr(sql)).await;
    }
}

/// The statement was refused with this SQLSTATE.
fn expect_error(messages: &[Msg], code: &str, what: &str) {
    assert_eq!(
        error(messages).map(|e| e[..5].to_string()).as_deref(),
        Some(code),
        "{what}: {messages:?}"
    );
}

/// The value the client was told for `default_transaction_read_only`, if any.
fn reported_read_only(messages: &[Msg]) -> Option<String> {
    let name = b"default_transaction_read_only\0";
    messages
        .iter()
        .filter(|m| m.0 == b'S' && m.1.starts_with(name))
        .map(|m| String::from_utf8_lossy(&m.1[name.len()..m.1.len() - 1]).into_owned())
        .next_back()
}

const WAIT: std::time::Duration = std::time::Duration::from_millis(500);

/// ── 1. Implicit transactions are atomic ────────────────────────────────────

/// Simple protocol: `INSERT; INSERT; SELECT 1/0` in one Query message is ONE
/// transaction in PostgreSQL. Each statement is answered as it runs, and the
/// error discards everything the message wrote.
#[test]
fn simple_query_insert_insert_division_by_zero_keeps_nothing() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut wire = connect(&server).await;
        let t = server.unique_name("imp_a");
        table(&mut wire, &t).await;

        let messages = wire
            .simple(&format!(
                "INSERT INTO {t} (id, label) VALUES (1, 'a'); \
                 INSERT INTO {t} (id, label) VALUES (2, 'b'); \
                 SELECT 1/0"
            ))
            .await;
        assert_eq!(
            command_tags(&messages),
            ["INSERT 0 1", "INSERT 0 1"],
            "PostgreSQL answers each statement before the failing one: {messages:?}"
        );
        assert_eq!(
            error(&messages).as_deref(),
            Some("22012: division by zero"),
            "{messages:?}"
        );
        assert_eq!(ready_status(&messages), "I", "{messages:?}");
        assert_eq!(
            count(&mut wire, &format!("SELECT count(*) FROM {t}")).await,
            0,
            "the failing message's implicit transaction must be rolled back as a whole"
        );
    });
}

/// Extended protocol: three statements between two Sync messages are one
/// transaction. The third hits a duplicate key; the first two are undone.
#[test]
fn extended_group_with_duplicate_third_statement_applies_nothing() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut wire = connect(&server).await;
        let t = server.unique_name("imp_b");
        table(&mut wire, &t).await;
        exec(
            &mut wire,
            &format!("INSERT INTO {t} (id, label) VALUES (3, 'pre-existing')"),
        )
        .await;

        let mut group = Vec::new();
        for sql in [
            format!("INSERT INTO {t} (id, label) VALUES (1, 'a')"),
            format!("INSERT INTO {t} (id, label) VALUES (2, 'b')"),
            format!("INSERT INTO {t} (id, label) VALUES (3, 'dup')"),
        ] {
            group.extend(one_statement(&sql));
        }
        let messages = wire.round_trip(&group).await;
        assert_eq!(
            command_tags(&messages),
            ["INSERT 0 1", "INSERT 0 1"],
            "{messages:?}"
        );
        assert_eq!(
            error(&messages).as_deref().map(|e| e.starts_with("23505:")),
            Some(true),
            "the duplicate key must answer 23505: {messages:?}"
        );
        assert_eq!(ready_status(&messages), "I", "{messages:?}");
        assert_eq!(
            labeled_ids(&mut wire, &t).await,
            ["3|pre-existing"],
            "none of the group's inserts may survive the failed third statement"
        );
    });
}

#[test]
fn extended_group_with_division_by_zero_third_statement_applies_nothing() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut wire = connect(&server).await;
        let t = server.unique_name("imp_c");
        table(&mut wire, &t).await;

        let mut group = Vec::new();
        for sql in [
            format!("INSERT INTO {t} (id, label) VALUES (1, 'a')"),
            format!("INSERT INTO {t} (id, label) VALUES (2, 'b')"),
            "SELECT 1/0".to_string(),
        ] {
            group.extend(one_statement(&sql));
        }
        let messages = wire.round_trip(&group).await;
        assert_eq!(error(&messages).as_deref(), Some("22012: division by zero"));
        assert_eq!(ready_status(&messages), "I", "{messages:?}");
        assert_eq!(
            count(&mut wire, &format!("SELECT count(*) FROM {t}")).await,
            0
        );
    });
}

/// The implicit transaction ends at Sync: a success in one group stays
/// committed when the NEXT group fails.
#[test]
fn extended_successes_across_two_syncs_are_two_transactions() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut wire = connect(&server).await;
        let t = server.unique_name("imp_d");
        table(&mut wire, &t).await;

        let messages = wire
            .round_trip(&one_statement(&format!(
                "INSERT INTO {t} (id, label) VALUES (1, 'a')"
            )))
            .await;
        assert_eq!(command_tags(&messages), ["INSERT 0 1"], "{messages:?}");
        assert_eq!(ready_status(&messages), "I");

        let mut group = one_statement(&format!("INSERT INTO {t} (id, label) VALUES (2, 'b')"));
        group.extend(one_statement("SELECT 1/0"));
        let messages = wire.round_trip(&group).await;
        assert_eq!(error(&messages).as_deref(), Some("22012: division by zero"));
        assert_eq!(
            labeled_ids(&mut wire, &t).await,
            ["1|a"],
            "the first group committed at its Sync; only the second group is discarded"
        );
    });
}

/// Simple protocol: UPDATE and DELETE in a failing message are undone too,
/// and each is tagged with the rows it touched.
#[test]
fn simple_update_delete_then_error_keeps_rows_unchanged() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut wire = connect(&server).await;
        let t = server.unique_name("imp_e");
        table(&mut wire, &t).await;
        exec(
            &mut wire,
            &format!(
                "INSERT INTO {t} (id, label) VALUES (1, 'a'); \
                 INSERT INTO {t} (id, label) VALUES (2, 'b')"
            ),
        )
        .await;

        let messages = wire
            .simple(&format!(
                "UPDATE {t} SET label = 'z' WHERE id = 1; \
                 DELETE FROM {t} WHERE id = 2; \
                 SELECT 1/0"
            ))
            .await;
        assert_eq!(
            command_tags(&messages),
            ["UPDATE 1", "DELETE 1"],
            "{messages:?}"
        );
        assert_eq!(error(&messages).as_deref(), Some("22012: division by zero"));
        assert_eq!(ready_status(&messages), "I");
        assert_eq!(
            labeled_ids(&mut wire, &t).await,
            ["1|a", "2|b"],
            "a failing implicit transaction undoes its UPDATE and DELETE"
        );
    });
}

/// A SELECT later in the same simple Query message reads the earlier INSERT.
#[test]
fn simple_select_in_the_same_message_reads_the_earlier_insert() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut wire = connect(&server).await;
        let t = server.unique_name("imp_f");
        table(&mut wire, &t).await;

        let messages = wire
            .simple(&format!(
                "INSERT INTO {t} (id, label) VALUES (1, 'a'); \
                 SELECT id, label FROM {t}"
            ))
            .await;
        assert_eq!(error(&messages), None, "{messages:?}");
        assert_eq!(
            command_tags(&messages),
            ["INSERT 0 1", "SELECT 1"],
            "{messages:?}"
        );
        assert_eq!(data_rows(&messages), [[Some("1".into()), Some("a".into())]]);
    });
}

/// ── 2. A transaction reads its own writes; tags come from the staged rows ──

/// Simple protocol, one statement per message: the same connection sees its
/// staged INSERT/UPDATE/DELETE before COMMIT, a second connection does not,
/// and the tags count the rows each statement touched.
#[test]
fn explicit_transaction_reads_its_own_writes_and_tags_its_rows() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("ryw_a");
        table(&mut a, &t).await;
        exec(
            &mut a,
            &format!("INSERT INTO {t} (id, label) VALUES (1, 'orig')"),
        )
        .await;
        let mut b = connect(&server).await;

        let messages = a
            .simple(&format!(
                "BEGIN; INSERT INTO {t} (id, label) VALUES (2, 'ins')"
            ))
            .await;
        assert_eq!(
            command_tags(&messages),
            ["BEGIN", "INSERT 0 1"],
            "{messages:?}"
        );
        assert_eq!(ready_status(&messages), "T");
        assert_eq!(
            labeled_ids(&mut a, &t).await,
            ["1|orig", "2|ins"],
            "the same connection reads its staged INSERT before COMMIT"
        );
        assert_eq!(
            labeled_ids(&mut b, &t).await,
            ["1|orig"],
            "a second connection must not see the uncommitted row (READ COMMITTED)"
        );

        let messages = a
            .simple(&format!("UPDATE {t} SET label = 'upd' WHERE id = 1"))
            .await;
        assert_eq!(command_tags(&messages), ["UPDATE 1"], "{messages:?}");
        assert_eq!(ready_status(&messages), "T");
        assert_eq!(labeled_ids(&mut a, &t).await, ["1|upd", "2|ins"]);

        let messages = a.simple(&format!("DELETE FROM {t} WHERE id = 2")).await;
        assert_eq!(command_tags(&messages), ["DELETE 1"], "{messages:?}");
        assert_eq!(labeled_ids(&mut a, &t).await, ["1|upd"]);

        let messages = a
            .simple(&format!("UPDATE {t} SET label = 'nope' WHERE id = 999"))
            .await;
        assert_eq!(command_tags(&messages), ["UPDATE 0"], "{messages:?}");

        let messages = a.simple("COMMIT").await;
        assert_eq!(command_tags(&messages), ["COMMIT"], "{messages:?}");
        assert_eq!(ready_status(&messages), "I");
        assert_eq!(labeled_ids(&mut a, &t).await, ["1|upd"]);
        assert_eq!(labeled_ids(&mut b, &t).await, ["1|upd"]);
    });
}

/// Extended protocol, one statement per Sync (what tokio-postgres, psycopg 3
/// and asyncpg send inside a transaction): the same reads and tags.
#[test]
fn extended_statements_in_explicit_transaction_read_its_writes() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("ryw_b");
        table(&mut a, &t).await;

        let messages = a.round_trip(&one_statement("BEGIN")).await;
        assert_eq!(command_tags(&messages), ["BEGIN"], "{messages:?}");
        assert_eq!(ready_status(&messages), "T");

        let messages = a
            .round_trip(&one_statement(&format!(
                "INSERT INTO {t} (id, label) VALUES (4, 'ext')"
            )))
            .await;
        assert_eq!(command_tags(&messages), ["INSERT 0 1"], "{messages:?}");
        assert_eq!(ready_status(&messages), "T");

        let messages = a
            .round_trip(&one_statement(&format!(
                "SELECT id, label FROM {t} WHERE id = 4"
            )))
            .await;
        assert_eq!(
            data_rows(&messages),
            [[Some("4".into()), Some("ext".into())]],
            "the transaction reads its staged INSERT: {messages:?}"
        );
        assert_eq!(ready_status(&messages), "T");

        let messages = a
            .round_trip(&one_statement(&format!(
                "UPDATE {t} SET label = 'ext2' WHERE id = 4"
            )))
            .await;
        assert_eq!(command_tags(&messages), ["UPDATE 1"], "{messages:?}");

        let messages = a
            .round_trip(&one_statement(&format!(
                "SELECT label FROM {t} WHERE id = 4"
            )))
            .await;
        assert_eq!(data_rows(&messages), [[Some("ext2".into())]]);

        let messages = a
            .round_trip(&one_statement(&format!("DELETE FROM {t} WHERE id = 4")))
            .await;
        assert_eq!(command_tags(&messages), ["DELETE 1"], "{messages:?}");

        let messages = a
            .round_trip(&one_statement(&format!(
                "SELECT id, label FROM {t} WHERE id = 4"
            )))
            .await;
        assert_eq!(command_tags(&messages), ["SELECT 0"], "{messages:?}");
        assert_eq!(
            data_rows(&messages),
            Vec::<Vec<Option<String>>>::new(),
            "{messages:?}"
        );

        let messages = a.round_trip(&one_statement("COMMIT")).await;
        assert_eq!(command_tags(&messages), ["COMMIT"], "{messages:?}");
        assert_eq!(ready_status(&messages), "I");
        assert_eq!(
            labeled_ids(&mut a, &t).await,
            Vec::<String>::new(),
            "the DELETE committed"
        );
    });
}

#[test]
fn rollback_discards_staged_writes() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("ryw_c");
        table(&mut a, &t).await;
        exec(
            &mut a,
            &format!("INSERT INTO {t} (id, label) VALUES (1, 'orig')"),
        )
        .await;

        let messages = a
            .simple(&format!(
                "BEGIN; INSERT INTO {t} (id, label) VALUES (3, 'rb'); \
                 UPDATE {t} SET label = 'rb2' WHERE id = 1"
            ))
            .await;
        assert_eq!(command_tags(&messages), ["BEGIN", "INSERT 0 1", "UPDATE 1"]);
        assert_eq!(ready_status(&messages), "T");
        assert_eq!(labeled_ids(&mut a, &t).await, ["1|rb2", "3|rb"]);

        let messages = a.simple("ROLLBACK").await;
        assert_eq!(command_tags(&messages), ["ROLLBACK"]);
        assert_eq!(ready_status(&messages), "I");
        assert_eq!(labeled_ids(&mut a, &t).await, ["1|orig"]);
    });
}

/// Extended protocol without BEGIN: an INSERT and a SELECT in one Sync group
/// are one implicit transaction, so the SELECT reads the INSERT, and the
/// group commits at Sync (status `I`).
#[test]
fn extended_implicit_insert_and_select_in_one_sync_reads_it() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("ryw_d");
        table(&mut a, &t).await;

        let mut group = one_statement(&format!("INSERT INTO {t} (id, label) VALUES (6, 'b6')"));
        group.extend(one_statement(&format!(
            "SELECT label FROM {t} WHERE id = 6"
        )));
        let messages = a.round_trip(&group).await;
        assert_eq!(error(&messages), None, "{messages:?}");
        assert_eq!(
            command_tags(&messages),
            ["INSERT 0 1", "SELECT 1"],
            "{messages:?}"
        );
        assert_eq!(data_rows(&messages), [[Some("b6".into())]]);
        assert_eq!(ready_status(&messages), "I", "{messages:?}");
        assert_eq!(labeled_ids(&mut a, &t).await, ["6|b6"]);
    });
}

/// psycopg2's `update:set_and_where` case: an UPDATE with bound parameters
/// inside a transaction answers `UPDATE 1`, not `UPDATE 0`.
#[test]
fn update_with_parameters_inside_transaction_reports_one_row() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("ryw_e");
        table(&mut a, &t).await;
        exec(
            &mut a,
            &format!("INSERT INTO {t} (id, label) VALUES (7, 'before')"),
        )
        .await;
        assert_eq!(command_tags(&a.simple("BEGIN").await), ["BEGIN"]);

        let messages = a
            .round_trip(&[
                parse(
                    &format!("UPDATE {t} SET label = $1 WHERE id = $2"),
                    &[TEXT, INT8],
                ),
                bind(&text_values(&["set", "7"]), 0),
                describe(b'P'),
                execute(),
            ])
            .await;
        assert_eq!(error(&messages), None, "{messages:?}");
        assert_eq!(command_tags(&messages), ["UPDATE 1"], "{messages:?}");
        assert_eq!(ready_status(&messages), "T");

        let messages = a
            .round_trip(&one_statement(&format!(
                "SELECT label FROM {t} WHERE id = 7"
            )))
            .await;
        assert_eq!(data_rows(&messages), [[Some("set".into())]]);
        assert_eq!(command_tags(&a.simple("ROLLBACK").await), ["ROLLBACK"]);
        assert_eq!(labeled_ids(&mut a, &t).await, ["7|before"]);
    });
}

/// ── 3. RETURNING ───────────────────────────────────────────────────────────

// PostgreSQL reports `label VARCHAR` as varchar (1043); the catalog keeps the
// string type and the wire reports it as text (25) — the known catalog gap the
// parameter-inference suite already records, so these tests expect TEXT.
#[test]
fn insert_returning_over_the_simple_protocol_describes_and_returns_the_row() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("ret_a");
        table(&mut a, &t).await;

        let messages = a
            .simple(&format!(
                "INSERT INTO {t} (id, label) VALUES (5, 'e') RETURNING id, label"
            ))
            .await;
        expect_result(&messages, &[("id", INT8), ("label", TEXT)], &[&["5", "e"]]);
        assert_eq!(command_tags(&messages), ["INSERT 0 1"], "{messages:?}");
        assert_eq!(ready_status(&messages), "I");
    });
}

#[test]
fn insert_returning_extended_text_describes_the_portal_and_returns_the_row() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("ret_b");
        table(&mut a, &t).await;

        let messages = a
            .round_trip(&[
                parse(
                    &format!("INSERT INTO {t} (id, label) VALUES ($1, $2) RETURNING id, label"),
                    &[],
                ),
                bind(&text_values(&["7", "g"]), 0),
                describe(b'P'),
                execute(),
            ])
            .await;
        // Describe(portal) must report the RETURNING columns.
        expect_result(&messages, &[("id", INT8), ("label", TEXT)], &[&["7", "g"]]);
        assert_eq!(command_tags(&messages), ["INSERT 0 1"], "{messages:?}");
    });
}

#[test]
fn insert_returning_extended_binary_returns_the_row_in_binary() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("ret_c");
        table(&mut a, &t).await;

        let messages = a
            .round_trip(&[
                parse(
                    &format!("INSERT INTO {t} (id, label) VALUES ($1, $2) RETURNING id, label"),
                    &[],
                ),
                bind_with_result_format(&text_values(&["8", "h"]), 0, 1),
                describe(b'P'),
                execute(),
            ])
            .await;
        assert_eq!(error(&messages), None, "{messages:?}");
        assert_eq!(
            described_columns(&messages),
            vec![vec![("id".into(), INT8), ("label".into(), TEXT)]]
        );
        let rows = data_rows_bytes(&messages);
        assert_eq!(rows.len(), 1, "{messages:?}");
        assert_eq!(
            int8_of(rows[0][0].as_deref().expect("id")),
            8,
            "{messages:?}"
        );
        assert_eq!(rows[0][1].as_deref(), Some(b"h".as_slice()), "{messages:?}");
        assert_eq!(command_tags(&messages), ["INSERT 0 1"]);
    });
}

#[test]
fn update_and_delete_returning_report_the_affected_images() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("ret_d");
        table(&mut a, &t).await;
        exec(
            &mut a,
            &format!(
                "INSERT INTO {t} (id, label) VALUES (5, 'e'); \
                 INSERT INTO {t} (id, label) VALUES (6, 'f')"
            ),
        )
        .await;

        let messages = a
            .simple(&format!(
                "UPDATE {t} SET label = 'e2' WHERE id = 5 RETURNING id, label"
            ))
            .await;
        assert_eq!(
            described_columns(&messages),
            [[("id".into(), INT8), ("label".into(), TEXT)]]
        );
        assert_eq!(
            data_rows(&messages),
            [[Some("5".into()), Some("e2".into())]]
        );
        assert_eq!(command_tags(&messages), ["UPDATE 1"], "{messages:?}");

        let messages = a
            .simple(&format!("DELETE FROM {t} WHERE id = 6 RETURNING id, label"))
            .await;
        assert_eq!(data_rows(&messages), [[Some("6".into()), Some("f".into())]]);
        assert_eq!(command_tags(&messages), ["DELETE 1"], "{messages:?}");

        let messages = a
            .round_trip(&one_statement(&format!(
                "DELETE FROM {t} WHERE id = 7 RETURNING id"
            )))
            .await;
        assert_eq!(described_columns(&messages), [[("id".into(), INT8)]]);
        assert_eq!(command_tags(&messages), ["DELETE 0"], "{messages:?}");
        assert_eq!(
            data_rows(&messages),
            Vec::<Vec<Option<String>>>::new(),
            "{messages:?}"
        );
    });
}

/// A write with RETURNING reads a typed literal as one without it does: the
/// cast of its text. `CHAR 'abc'` keeps all three letters, and `VARCHAR(3)` cuts
/// the text to three.
#[test]
fn returning_reads_a_typed_literal_as_the_cast_of_its_text() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("ret_lit");
        table(&mut a, &t).await;

        for (sql, returned) in [
            (
                format!("INSERT INTO {t} VALUES (5, CHAR 'abc') RETURNING label"),
                "abc",
            ),
            (
                format!("UPDATE {t} SET label = CHAR 'abd' WHERE id = INT '5' RETURNING label"),
                "abd",
            ),
            (
                format!("DELETE FROM {t} WHERE label = VARCHAR(3) 'abdx' RETURNING label"),
                "abd",
            ),
        ] {
            let messages = a.simple(&sql).await;
            expect_result(&messages, &[("label", TEXT)], &[&[returned]]);
        }
    });
}

/// Describe(statement) at Parse time already knows the RETURNING columns.
#[test]
fn describe_statement_of_insert_returning_lists_the_columns() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("ret_e");
        table(&mut a, &t).await;

        let messages = a
            .round_trip(&[
                parse(
                    &format!("INSERT INTO {t} (id, label) VALUES ($1, $2) RETURNING id, label"),
                    &[],
                ),
                describe(b'S'),
            ])
            .await;
        assert_eq!(error(&messages), None, "{messages:?}");
        assert_eq!(parameter_oids(&messages), Ok(vec![INT8, TEXT]));
        assert_eq!(
            described_columns(&messages),
            [[("id".into(), INT8), ("label".into(), TEXT)]],
            "{messages:?}"
        );
    });
}

#[test]
fn returning_star_qualified_columns_and_aliases() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("ret_f");
        table(&mut a, &t).await;

        let messages = a
            .simple(&format!(
                "INSERT INTO {t} (id, label) VALUES (11, 'k') RETURNING *"
            ))
            .await;
        expect_result(&messages, &[("id", INT8), ("label", TEXT)], &[&["11", "k"]]);

        let messages = a
            .simple(&format!(
                "UPDATE {t} SET label = 'k2' WHERE id = 11 RETURNING {t}.id AS n, {t}.label"
            ))
            .await;
        expect_result(&messages, &[("n", INT8), ("label", TEXT)], &[&["11", "k2"]]);
        assert_eq!(command_tags(&messages), ["UPDATE 1"]);
    });
}

#[test]
fn returning_inside_a_transaction_returns_the_staged_image_and_rollback_discards_it() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("ret_g");
        table(&mut a, &t).await;

        let messages = a
            .simple(&format!(
                "BEGIN; INSERT INTO {t} (id, label) VALUES (9, 'i') RETURNING id, label"
            ))
            .await;
        assert_eq!(
            command_tags(&messages),
            ["BEGIN", "INSERT 0 1"],
            "{messages:?}"
        );
        assert_eq!(data_rows(&messages), [[Some("9".into()), Some("i".into())]]);
        assert_eq!(ready_status(&messages), "T");
        assert_eq!(labeled_ids(&mut a, &t).await, ["9|i"]);

        let messages = a
            .simple(&format!(
                "UPDATE {t} SET label = 'i2' WHERE id = 9 RETURNING label"
            ))
            .await;
        assert_eq!(data_rows(&messages), [[Some("i2".into())]]);
        assert_eq!(command_tags(&messages), ["UPDATE 1"]);

        let messages = a.simple("ROLLBACK").await;
        assert_eq!(command_tags(&messages), ["ROLLBACK"]);
        assert_eq!(count(&mut a, &format!("SELECT count(*) FROM {t}")).await, 0);

        let messages = a
            .simple(&format!(
                "BEGIN; INSERT INTO {t} (id, label) VALUES (10, 'j') RETURNING id; \
                 DELETE FROM {t} WHERE id = 10 RETURNING label; COMMIT"
            ))
            .await;
        assert_eq!(error(&messages), None, "{messages:?}");
        assert_eq!(
            command_tags(&messages),
            ["BEGIN", "INSERT 0 1", "DELETE 1", "COMMIT"],
            "{messages:?}"
        );
        assert_eq!(
            data_rows(&messages),
            [[Some("10".into())], [Some("j".into())]]
        );
        assert_eq!(ready_status(&messages), "I");
        assert_eq!(count(&mut a, &format!("SELECT count(*) FROM {t}")).await, 0);
    });
}

/// ── Statement errors inside a transaction ──────────────────────────────────

/// PostgreSQL stops a simple Query message at its first error: the INSERT
/// after `SELECT 1/0` never runs, the transaction stays aborted (25P02) and
/// `COMMIT` in it answers `ROLLBACK`.
#[test]
fn error_inside_transaction_answers_25p02_until_rollback() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("err_a");
        table(&mut a, &t).await;

        let messages = a
            .simple(&format!(
                "BEGIN; INSERT INTO {t} (id, label) VALUES (1, 'x'); SELECT 1/0; \
                 INSERT INTO {t} (id, label) VALUES (2, 'never'); COMMIT; SELECT 1"
            ))
            .await;
        assert_eq!(
            command_tags(&messages),
            ["BEGIN", "INSERT 0 1"],
            "{messages:?}"
        );
        assert_eq!(error(&messages).as_deref(), Some("22012: division by zero"));
        assert_eq!(ready_status(&messages), "E", "{messages:?}");

        let messages = a
            .simple(&format!(
                "INSERT INTO {t} (id, label) VALUES (3, 'ignored')"
            ))
            .await;
        assert_eq!(
            error(&messages).as_deref(),
            Some(
                "25P02: current transaction is aborted, commands ignored until end of transaction block"
            ),
            "{messages:?}"
        );
        assert_eq!(ready_status(&messages), "E");

        let messages = a.simple("COMMIT").await;
        expect_rolled_back_and_empty(&mut a, &messages, &t).await;

        // The same over the extended protocol: the failing Execute leaves the
        // transaction aborted; the next Execute answers 25P02 until ROLLBACK.
        assert_eq!(command_tags(&a.simple("BEGIN").await), ["BEGIN"]);
        let messages = a
            .round_trip(&one_statement(&format!(
                "INSERT INTO {t} (id, label) VALUES (4, 'y')"
            )))
            .await;
        assert_eq!(command_tags(&messages), ["INSERT 0 1"]);
        let messages = a.round_trip(&one_statement("SELECT 1/0")).await;
        assert_eq!(error(&messages).as_deref(), Some("22012: division by zero"));
        assert_eq!(ready_status(&messages), "E");
        let messages = a
            .round_trip(&one_statement(&format!(
                "INSERT INTO {t} (id, label) VALUES (5, 'ignored')"
            )))
            .await;
        assert_eq!(
            error(&messages).as_deref(),
            Some(
                "25P02: current transaction is aborted, commands ignored until end of transaction block"
            )
        );
        let messages = a.round_trip(&one_statement("ROLLBACK")).await;
        expect_rolled_back_and_empty(&mut a, &messages, &t).await;
    });
}

/// `ROLLBACK; SELECT 1` in one message: PostgreSQL warns (25P01) that no
/// transaction was in progress, then runs the SELECT.
#[test]
fn rollback_then_select_in_one_message_warns_and_selects() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;

        let messages = a.simple("ROLLBACK; SELECT 1").await;
        assert_eq!(error(&messages), None, "{messages:?}");
        expect_notice(&messages, "25P01", "there is no transaction in progress");
        assert_eq!(
            command_tags(&messages),
            ["ROLLBACK", "SELECT 1"],
            "{messages:?}"
        );
        assert_eq!(data_rows(&messages), [[Some("1".into())]]);
        assert_eq!(ready_status(&messages), "I");

        let messages = a.simple("COMMIT; SELECT 2").await;
        expect_notice(&messages, "25P01", "there is no transaction in progress");
        assert_eq!(
            command_tags(&messages),
            ["COMMIT", "SELECT 1"],
            "{messages:?}"
        );
        assert_eq!(data_rows(&messages), [[Some("2".into())]]);
    });
}

/// `SET TRANSACTION READ ONLY` outside a transaction is a WARNING in
/// PostgreSQL and changes nothing: the next transaction is read-write.
#[test]
fn set_transaction_read_only_outside_a_transaction_warns_and_does_not_leak() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("ro_a");
        table(&mut a, &t).await;

        let messages = a.simple("SET TRANSACTION READ ONLY").await;
        assert_eq!(error(&messages), None, "{messages:?}");
        expect_notice(
            &messages,
            "25P01",
            "SET TRANSACTION can only be used in transaction blocks",
        );
        assert_eq!(command_tags(&messages), ["SET"], "{messages:?}");

        let messages = a
            .simple(&format!(
                "BEGIN; INSERT INTO {t} (id, label) VALUES (1, 'rw'); COMMIT"
            ))
            .await;
        assert_eq!(
            error(&messages),
            None,
            "the next transaction is read-write: {messages:?}"
        );
        assert_eq!(command_tags(&messages), ["BEGIN", "INSERT 0 1", "COMMIT"]);
        assert_eq!(count(&mut a, &format!("SELECT count(*) FROM {t}")).await, 1);

        // Inside a transaction it applies: the write is refused with 25006.
        let messages = a
            .simple(&format!(
                "BEGIN; SET TRANSACTION READ ONLY; INSERT INTO {t} (id, label) VALUES (2, 'no')"
            ))
            .await;
        assert_eq!(command_tags(&messages), ["BEGIN", "SET"]);
        assert_eq!(
            error(&messages).as_deref(),
            Some("25006: cannot execute INSERT in a read-only transaction"),
            "{messages:?}"
        );
        assert_eq!(ready_status(&messages), "E");
        assert_eq!(command_tags(&a.simple("ROLLBACK").await), ["ROLLBACK"]);
    });
}

/// ── Two connections ────────────────────────────────────────────────────────

/// Under READ COMMITTED a second connection never sees the first one's
/// uncommitted rows, and its INSERT of the same key waits for the first
/// transaction: after the first commits, the second answers 23505; after it
/// rolls back, the second succeeds.
#[test]
fn another_connection_waits_for_the_key_and_answers_23505_after_commit() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let mut b = connect(&server).await;
        let t = server.unique_name("two_a");
        table(&mut a, &t).await;

        assert_eq!(
            command_tags(
                &a.simple(&format!(
                    "BEGIN; INSERT INTO {t} (id, label) VALUES (100, 'a')"
                ))
                .await
            ),
            ["BEGIN", "INSERT 0 1"]
        );
        assert_eq!(
            count(&mut b, &format!("SELECT count(*) FROM {t} WHERE id = 100")).await,
            0,
            "a second connection must not see the uncommitted row"
        );

        // B's insert of the same key: sent now, answered only after A ends.
        send_statement(
            &mut b,
            &format!("INSERT INTO {t} (id, label) VALUES (100, 'b')"),
        )
        .await;
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        assert_eq!(command_tags(&a.simple("COMMIT").await), ["COMMIT"]);
        let messages = b.until_ready().await;
        assert_eq!(
            error(&messages).as_deref().map(|e| e.starts_with("23505:")),
            Some(true),
            "once A commits, B's insert of the same key answers 23505: {messages:?}"
        );
        assert_eq!(ready_status(&messages), "I", "{messages:?}");
        assert_eq!(labeled_ids(&mut b, &t).await, ["100|a"]);

        // The same, but A rolls back: B's waiting insert then succeeds.
        assert_eq!(
            command_tags(
                &a.simple(&format!(
                    "BEGIN; INSERT INTO {t} (id, label) VALUES (101, 'a')"
                ))
                .await
            ),
            ["BEGIN", "INSERT 0 1"]
        );
        send_statement(
            &mut b,
            &format!("INSERT INTO {t} (id, label) VALUES (101, 'b')"),
        )
        .await;
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        assert_eq!(command_tags(&a.simple("ROLLBACK").await), ["ROLLBACK"]);
        let messages = b.until_ready().await;
        assert_eq!(error(&messages), None, "{messages:?}");
        assert_eq!(command_tags(&messages), ["INSERT 0 1"], "{messages:?}");
        assert_eq!(ready_status(&messages), "I");
        assert_eq!(labeled_ids(&mut b, &t).await, ["100|a", "101|b"]);
    });
}

/// ── Durability across a restart ────────────────────────────────────────────

#[test]
fn committed_rows_survive_a_restart_and_uncommitted_rows_do_not() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let t = server.unique_name("dur_a");
        {
            let mut a = connect(&server).await;
            table(&mut a, &t).await;
            exec(
                &mut a,
                &format!(
                    "BEGIN; INSERT INTO {t} (id, label) VALUES (1, 'kept'); \
                     INSERT INTO {t} (id, label) VALUES (2, 'kept'); COMMIT"
                ),
            )
            .await;
            let mut lost = connect(&server).await;
            exec(
                &mut lost,
                &format!(
                    "BEGIN; INSERT INTO {t} (id, label) VALUES (3, 'lost'); \
                     UPDATE {t} SET label = 'lost-update' WHERE id = 1"
                ),
            )
            .await;
            lost.drop_socket();
            a.close().await;
        }
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;

        let server = server
            .restart_with(std::time::Duration::from_millis(300), |_| {})
            .await
            .expect("restart");
        let mut a = connect(&server).await;
        assert_eq!(
            labeled_ids(&mut a, &t).await,
            ["1|kept", "2|kept"],
            "the committed transaction survives; the dropped one left nothing"
        );
    });
}

/// ── Unit boundaries inside one message ─────────────────────────────────────

/// Oracle case D: after an explicit block ends inside a multi-statement
/// message, what follows is a NEW implicit unit — the committed block stays,
/// the failing unit's INSERT does not.
#[test]
fn statements_after_an_explicit_commit_in_one_message_form_a_new_implicit_unit() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("bound_a");
        table(&mut a, &t).await;

        let messages = a
            .simple(&format!(
                "BEGIN; INSERT INTO {t} (id, label) VALUES (7, 'g'); COMMIT; \
                 INSERT INTO {t} (id, label) VALUES (8, 'h'); SELECT 1/0"
            ))
            .await;
        assert_eq!(
            command_tags(&messages),
            ["BEGIN", "INSERT 0 1", "COMMIT", "INSERT 0 1"],
            "{messages:?}"
        );
        assert_eq!(error(&messages).as_deref(), Some("22012: division by zero"));
        assert_eq!(ready_status(&messages), "I");
        assert_eq!(
            labeled_ids(&mut a, &t).await,
            ["7|g"],
            "the explicit block committed; the implicit unit after it was discarded"
        );
    });
}

/// Oracle case A: `COMMIT` inside an implicit unit warns AND commits what the
/// unit wrote so far: the error that follows discards only what came after it.
/// Both protocols, and a lone `COMMIT` message after an Execute with no Sync.
#[test]
fn commit_inside_an_implicit_unit_warns_and_commits_what_came_before() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("bound_b");
        table(&mut a, &t).await;

        let insert = |id: i32| format!("INSERT INTO {t} (id, label) VALUES ({id}, 'x')");
        let messages = a
            .simple(&format!("{}; COMMIT; {}; SELECT 1/0", insert(1), insert(2)))
            .await;
        assert_eq!(error(&messages).as_deref(), Some("22012: division by zero"));
        expect_notice(&messages, "25P01", "there is no transaction in progress");
        assert_eq!(
            command_tags(&messages),
            ["INSERT 0 1", "COMMIT", "INSERT 0 1"],
            "{messages:?}"
        );
        assert_eq!(labeled_ids(&mut a, &t).await, ["1|x"], "simple");

        let mut group = Vec::new();
        for sql in [
            insert(3),
            "COMMIT".to_string(),
            insert(4),
            "SELECT 1/0".to_string(),
        ] {
            group.extend(one_statement(&sql));
        }
        let messages = a.round_trip(&group).await;
        assert!(error(&messages).is_some(), "{messages:?}");
        assert_eq!(labeled_ids(&mut a, &t).await, ["1|x", "3|x"], "extended");

        for (tag, body) in one_statement(&insert(5)) {
            a.send(tag, &body).await;
        }
        let messages = a.simple("COMMIT").await;
        assert_eq!(error(&messages), None, "{messages:?}");
        assert_eq!(ready_status(&messages), "I");
        a.drop_socket();
        let mut b = connect(&server).await;
        assert_eq!(
            labeled_ids(&mut b, &t).await,
            ["1|x", "3|x", "5|x"],
            "an acknowledged COMMIT is durable when the client then disconnects"
        );
    });
}

/// Oracle case B: `ROLLBACK` inside an implicit unit discards what the unit
/// staged so far, and the unit continues — the later INSERT commits.
#[test]
fn rollback_inside_an_implicit_unit_discards_what_came_before_and_the_unit_continues() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("bound_c");
        table(&mut a, &t).await;

        let messages = a
            .simple(&format!(
                "INSERT INTO {t} (id, label) VALUES (3, 'c'); ROLLBACK; \
                 INSERT INTO {t} (id, label) VALUES (4, 'd')"
            ))
            .await;
        expect_notice(&messages, "25P01", "there is no transaction in progress");
        assert_eq!(
            command_tags(&messages),
            ["INSERT 0 1", "ROLLBACK", "INSERT 0 1"]
        );
        assert_eq!(ready_status(&messages), "I");
        assert_eq!(labeled_ids(&mut a, &t).await, ["4|d"]);
    });
}

/// Oracle case C: `BEGIN` promotes an open implicit unit — no warning — and
/// the explicit `COMMIT` commits both INSERTs.
#[test]
fn begin_promotes_an_implicit_unit_without_a_warning() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("bound_d");
        table(&mut a, &t).await;

        let messages = a
            .simple(&format!(
                "INSERT INTO {t} (id, label) VALUES (5, 'e'); BEGIN; \
                 INSERT INTO {t} (id, label) VALUES (6, 'f'); COMMIT"
            ))
            .await;
        assert_eq!(error(&messages), None, "{messages:?}");
        assert_eq!(
            notices(&messages),
            Vec::<(String, String)>::new(),
            "{messages:?}"
        );
        assert_eq!(
            command_tags(&messages),
            ["INSERT 0 1", "BEGIN", "INSERT 0 1", "COMMIT"],
            "{messages:?}"
        );
        assert_eq!(labeled_ids(&mut a, &t).await, ["5|e", "6|f"]);
    });
}

/// A nested `BEGIN` is a WARNING in PostgreSQL; the outer transaction stands.
#[test]
fn nested_begin_warns_and_keeps_the_transaction() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("bound_e");
        table(&mut a, &t).await;

        let messages = a
            .simple(&format!(
                "BEGIN; INSERT INTO {t} (id, label) VALUES (1, 'a'); BEGIN; COMMIT"
            ))
            .await;
        expect_notice(
            &messages,
            "25001",
            "there is already a transaction in progress",
        );
        assert_eq!(
            command_tags(&messages),
            ["BEGIN", "INSERT 0 1", "BEGIN", "COMMIT"]
        );
        assert_eq!(labeled_ids(&mut a, &t).await, ["1|a"]);
    });
}

/// ── Settings drivers send ──────────────────────────────────────────────────

/// psycopg2/ODBC-style `SET NAMES 'UTF8'` (and `SET client_encoding`) is a
/// `SET`, not a syntax error; the server speaks UTF-8 only, so another
/// encoding is refused (22023) instead of silently ignored.
#[test]
fn set_names_and_client_encoding_are_accepted_for_utf8() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        for sql in [
            "SET NAMES 'UTF8'",
            "SET NAMES UTF8",
            "SET NAMES 'unicode'",
            "SET client_encoding = 'UTF8'",
            "SET client_encoding TO 'UTF-8'",
        ] {
            let messages = a.simple(sql).await;
            assert_eq!(error(&messages), None, "`{sql}`: {messages:?}");
            assert_eq!(command_tags(&messages), ["SET"], "`{sql}`: {messages:?}");
        }
        let messages = a.simple("SET NAMES 'LATIN1'").await;
        assert_eq!(
            error(&messages).as_deref().map(|e| e.starts_with("22023:")),
            Some(true),
            "{messages:?}"
        );
        assert_eq!(ready_status(&messages), "I");
    });
}

/// ── Routes that cannot see staged rows ─────────────────────────────────────

/// ADR-095 D3: the parquet-backed OLAP engine cannot read a transaction's
/// staged rows, so inside a unit that holds some it refuses (0A000) instead
/// of answering without them. Outside a transaction the same query runs.
#[test]
fn olap_route_refuses_while_the_transaction_holds_staged_writes() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("olap_a");
        let messages = a
            .simple(&format!(
                "CREATE TABLE {t} (id INT PRIMARY KEY, v INT); \
                 INSERT INTO {t} (id, v) VALUES (1, 10); \
                 ALTER TABLE {t} MATERIALIZE"
            ))
            .await;
        assert_eq!(error(&messages), None, "{messages:?}");

        let messages = a.simple(&format!("SELECT COUNT(*) AS c FROM {t}")).await;
        assert_eq!(data_rows(&messages), [[Some("1".into())]], "{messages:?}");

        let messages = a
            .simple(&format!(
                "BEGIN; INSERT INTO {t} (id, v) VALUES (2, 20); \
                 SELECT COUNT(*) AS c FROM {t}"
            ))
            .await;
        assert_eq!(
            command_tags(&messages),
            ["BEGIN", "INSERT 0 1"],
            "{messages:?}"
        );
        assert_eq!(
            error(&messages).as_deref().map(|e| e.starts_with("0A000:")),
            Some(true),
            "{messages:?}"
        );
        assert_eq!(ready_status(&messages), "E");
        assert_eq!(command_tags(&a.simple("ROLLBACK").await), ["ROLLBACK"]);

        // Without staged writes the route serves inside a transaction too.
        let messages = a
            .simple(&format!("BEGIN; SELECT COUNT(*) AS c FROM {t}; COMMIT"))
            .await;
        assert_eq!(error(&messages), None, "{messages:?}");
        assert_eq!(data_rows(&messages), [[Some("1".into())]]);
    });
}

/// A staged write to one table does not stop a query over another from its
/// parquet-backed route: explicit transaction, one message, one Sync group.
#[test]
fn olap_route_answers_for_a_table_the_transaction_has_not_written() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let (warehouse, log) = (server.unique_name("olap_w"), server.unique_name("olap_l"));
        table(&mut a, &log).await;
        exec(
            &mut a,
            &format!(
                "CREATE TABLE {warehouse} (id INT PRIMARY KEY, g INT); \
                 INSERT INTO {warehouse} (id, g) VALUES (1, 10), (4, 10); \
                 ALTER TABLE {warehouse} MATERIALIZE"
            ),
        )
        .await;
        let row = |id: i32| format!("INSERT INTO {log} (id, label) VALUES ({id}, 'a')");
        let query = format!("SELECT g, count(*) AS c FROM {warehouse} GROUP BY g");
        let mut group = one_statement(&row(3));
        group.extend(one_statement(&query));
        for messages in [
            a.simple(&format!("BEGIN; {}; {query}; COMMIT", row(1)))
                .await,
            a.simple(&format!("{}; {query}", row(2))).await,
            a.round_trip(&group).await,
        ] {
            assert_eq!(error(&messages), None, "{messages:?}");
            assert_eq!(
                data_rows(&messages),
                [[Some("10".to_string()), Some("2".to_string())]]
            );
        }
        assert_eq!(labeled_ids(&mut a, &log).await, ["1|a", "2|a", "3|a"]);
        // A join with the written table runs on the route that sees its rows.
        let join = format!("SELECT count(*) AS c FROM {warehouse} w JOIN {log} l ON w.id = l.id");
        let messages = a.simple(&format!("BEGIN; {}; {join}", row(4))).await;
        assert_eq!(data_rows(&messages), [[Some("2".into())]], "{messages:?}");
        exec(&mut a, "ROLLBACK").await;
    });
}

/// Oracle: `SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY` is the
/// default of every later transaction (reported as `default_transaction_read_only`),
/// not a warned no-op; `READ WRITE` restores it. A `BEGIN READ WRITE` overrides it.
#[test]
fn set_session_characteristics_sets_the_default_of_every_later_transaction() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("sess_a");
        table(&mut a, &t).await;

        let messages = a
            .simple("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
            .await;
        assert_eq!(
            notices(&messages),
            Vec::<(String, String)>::new(),
            "{messages:?}"
        );
        assert_eq!(command_tags(&messages), ["SET"], "{messages:?}");
        assert!(
            messages
                .iter()
                .any(|m| m.0 == b'S' && m.1.starts_with(b"default_transaction_read_only\0on\0")),
            "ParameterStatus default_transaction_read_only=on: {messages:?}"
        );
        for id in [1, 2] {
            let messages = a
                .simple(&format!(
                    "BEGIN; INSERT INTO {t} (id, label) VALUES ({id}, 'no')"
                ))
                .await;
            assert_eq!(
                error(&messages).as_deref(),
                Some("25006: cannot execute INSERT in a read-only transaction"),
                "transaction {id} must start read-only: {messages:?}"
            );
            assert_eq!(command_tags(&a.simple("ROLLBACK").await), ["ROLLBACK"]);
        }
        // An explicit BEGIN mode wins over the session default.
        let messages = a
            .simple(&format!(
                "BEGIN READ WRITE; INSERT INTO {t} (id, label) VALUES (3, 'yes'); COMMIT"
            ))
            .await;
        assert_eq!(error(&messages), None, "{messages:?}");
        assert_eq!(command_tags(&messages), ["BEGIN", "INSERT 0 1", "COMMIT"]);

        let messages = a
            .simple("SET SESSION CHARACTERISTICS AS TRANSACTION READ WRITE")
            .await;
        assert!(
            messages
                .iter()
                .any(|m| m.0 == b'S' && m.1.starts_with(b"default_transaction_read_only\0off\0")),
            "{messages:?}"
        );
        let messages = a
            .simple(&format!(
                "BEGIN; INSERT INTO {t} (id, label) VALUES (4, 'rw'); COMMIT"
            ))
            .await;
        assert_eq!(error(&messages), None, "{messages:?}");
        assert_eq!(
            labeled_ids(&mut a, &t).await,
            ["3|yes", "4|rw"],
            "the session default persisted until it was changed"
        );
    });
}

/// A RETURNING list holding an expression is valid PostgreSQL this server
/// does not evaluate yet: refused 0A000 at the statement on both protocols,
/// never silently dropped, and nothing is written.
#[test]
fn a_returning_expression_is_refused_as_a_missing_feature_on_both_protocols() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("expr_a");
        table(&mut a, &t).await;

        let messages = a
            .simple(&format!(
                "INSERT INTO {t} (id, label) VALUES (1, 'a') RETURNING upper(label)"
            ))
            .await;
        assert_eq!(
            error(&messages).as_deref().map(|e| e.starts_with("0A000:")),
            Some(true),
            "{messages:?}"
        );
        assert_eq!(count(&mut a, &format!("SELECT count(*) FROM {t}")).await, 0);

        let messages = a
            .round_trip(&[parse(
                &format!("INSERT INTO {t} (id, label) VALUES ($1, $2) RETURNING id + 1"),
                &[],
            )])
            .await;
        assert_eq!(
            error(&messages).as_deref().map(|e| e.starts_with("0A000:")),
            Some(true),
            "Parse refuses it: {messages:?}"
        );
        assert_eq!(count(&mut a, &format!("SELECT count(*) FROM {t}")).await, 0);
    });
}

/// ── Statements that write past the staged unit ─────────────────────────────

/// TRUNCATE, DDL and `EXPLAIN ANALYZE` of a write do not stage. In an implicit
/// unit what was staged is committed first, so each one sees the rows written
/// before it, and never waits for a lock its own connection holds.
#[test]
fn truncate_ddl_and_explain_analyze_follow_the_writes_before_them() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let limit = std::time::Duration::from_secs(60);
        for extended in [false, true] {
            for committed in [false, true] {
                let t = server.unique_name("past_a");
                table(&mut a, &t).await;
                if committed {
                    exec(
                        &mut a,
                        &format!("INSERT INTO {t} (id, label) VALUES (1, 'a')"),
                    )
                    .await;
                }
                let insert = format!("INSERT INTO {t} (id, label) VALUES (3, 'c')");
                let what = format!("extended {extended}, rows before {committed}");
                let truncate = format!("TRUNCATE {t}");
                let answer = async {
                    if extended {
                        let mut group = one_statement(&insert);
                        group.extend(one_statement(&truncate));
                        a.round_trip(&group).await
                    } else {
                        a.simple(&format!("{insert}; {truncate}")).await
                    }
                };
                let messages = tokio::time::timeout(limit, answer)
                    .await
                    .unwrap_or_else(|_| panic!("INSERT; TRUNCATE never answered: {what}"));
                assert_eq!(error(&messages), None, "{what}: {messages:?}");
                assert_eq!(command_tags(&messages), ["INSERT 0 1", "TRUNCATE TABLE"]);
                assert!(labeled_ids(&mut a, &t).await.is_empty(), "{what}");
            }
        }

        let t = server.unique_name("past_b");
        table(&mut a, &t).await;
        let sql = format!(
            "INSERT INTO {t} (id, label) VALUES (1, 'a'); \
             EXPLAIN ANALYZE INSERT INTO {t} (id, label) VALUES (2, 'b')"
        );
        let messages = tokio::time::timeout(limit, a.simple(&sql))
            .await
            .expect("INSERT; EXPLAIN ANALYZE INSERT never answered");
        assert_eq!(error(&messages), None, "{messages:?}");
        assert_eq!(labeled_ids(&mut a, &t).await, ["1|a", "2|b"]);

        let sql = format!(
            "INSERT INTO {t} (id, label) VALUES (3, 'ghost'); DROP TABLE {t}; \
             CREATE TABLE {t} (id BIGINT PRIMARY KEY, label VARCHAR)"
        );
        let messages = tokio::time::timeout(limit, a.simple(&sql))
            .await
            .expect("INSERT; DROP; CREATE never answered");
        assert_eq!(error(&messages), None, "{messages:?}");
        assert!(
            labeled_ids(&mut a, &t).await.is_empty(),
            "a dropped table's staged row must not reach the table created after it"
        );
    });
}

/// INSERT … SELECT cannot stage either: outside an explicit transaction it runs,
/// over the extended protocol and in a multi-statement message, where it reads
/// the rows written before it. (`SELECT *` from one table is the only source the
/// server's writer reads; tests/pgwire_insert_select_e2e.rs covers the copy.)
#[test]
fn insert_select_runs_outside_an_explicit_transaction() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let source = server.unique_name("is_a");
        table(&mut a, &source).await;
        for extended in [true, false] {
            let target = server.unique_name("is_b");
            table(&mut a, &target).await;
            let insert = format!(
                "INSERT INTO {source} (id, label) VALUES ({}, 'a')",
                1 + i32::from(extended)
            );
            let copy = format!("INSERT INTO {target} SELECT * FROM {source}");
            let messages = if extended {
                let mut group = one_statement(&insert);
                group.extend(one_statement(&copy));
                a.round_trip(&group).await
            } else {
                a.simple(&format!("{insert}; {copy}")).await
            };
            let copied = if extended { "INSERT 0 1" } else { "INSERT 0 2" };
            assert_eq!(error(&messages), None, "extended {extended}: {messages:?}");
            assert_eq!(command_tags(&messages), ["INSERT 0 1", copied]);
            let messages = a.simple(&format!("SELECT id FROM {target}")).await;
            assert_eq!(
                data_rows(&messages).len(),
                if extended { 1 } else { 2 },
                "{messages:?}"
            );

            let messages = a.simple(&format!("BEGIN; {copy}")).await;
            assert_eq!(
                error(&messages).as_deref().map(|e| e.starts_with("0A000:")),
                Some(true),
                "{messages:?}"
            );
            exec(&mut a, "ROLLBACK").await;
        }
    });
}

/// DROP waits for a transaction that has written the table, and a
/// `lock_timeout` ends the wait with 55P03; the transaction then commits into
/// the table it wrote.
#[test]
fn drop_table_waits_for_a_transaction_that_wrote_it() {
    run(async {
        let (_server, mut a, mut b, t) = two_connections("ddl_a").await;
        exec(
            &mut a,
            &format!("BEGIN; INSERT INTO {t} (id, label) VALUES (1, 'a')"),
        )
        .await;
        exec(&mut b, "SET lock_timeout = '300ms'").await;
        let messages = b.simple(&format!("DROP TABLE {t}")).await;
        assert_eq!(
            error(&messages).as_deref().map(|e| e.starts_with("55P03:")),
            Some(true),
            "{messages:?}"
        );
        assert_eq!(command_tags(&a.simple("COMMIT").await), ["COMMIT"]);
        assert_eq!(labeled_ids(&mut b, &t).await, ["1|a"]);
        exec(&mut b, &format!("DROP TABLE {t}")).await;
    });
}

/// ── Locks and bounds ───────────────────────────────────────────────────────

/// An error inside an explicit transaction releases its table locks at once:
/// another writer does not wait for the ROLLBACK.
#[test]
fn a_failed_transaction_holds_no_table_lock() {
    run(async {
        let (_server, mut a, mut b, t) = two_connections("lock_a").await;
        exec(
            &mut a,
            &format!("INSERT INTO {t} (id, label) VALUES (1, 'a')"),
        )
        .await;
        let messages = a
            .simple(&format!(
                "BEGIN; UPDATE {t} SET label = 'lost' WHERE id = 1; SELECT 1/0"
            ))
            .await;
        assert_eq!(ready_status(&messages), "E", "{messages:?}");
        let update = format!("UPDATE {t} SET label = 'b' WHERE id = 1");
        let messages = tokio::time::timeout(std::time::Duration::from_secs(8), b.simple(&update))
            .await
            .expect("a writer waits for a transaction that can only roll back");
        assert_eq!(command_tags(&messages), ["UPDATE 1"], "{messages:?}");
        assert_eq!(command_tags(&a.simple("COMMIT").await), ["ROLLBACK"]);
        assert_eq!(labeled_ids(&mut a, &t).await, ["1|b"]);
    });
}

/// The wait for a table lock ends at `lock_timeout` (55P03) or at
/// `statement_timeout` (57014), whichever is shorter: over both protocols, for
/// a lone statement, and for the statements that cannot stage. What was told it
/// failed is not applied later.
#[test]
fn every_write_that_waits_ends_at_the_timeouts_and_is_not_applied() {
    run(async {
        let (_server, mut a, mut b, t) = two_connections("lock_c").await;
        let other = format!("{t}_other");
        table(&mut b, &other).await;
        let row =
            |table: &str, id: i32| format!("INSERT INTO {table} (id, label) VALUES ({id}, 'a')");
        exec(&mut b, &row(&t, 1)).await;
        exec(&mut b, &row(&other, 7)).await;
        exec(&mut a, &format!("BEGIN; {}", row(&t, 2))).await;
        for (setting, code) in [("lock_timeout", "55P03"), ("statement_timeout", "57014")] {
            exec(&mut b, &format!("SET {setting} = '300ms'")).await;
            for sql in [
                row(&t, 3),
                format!("UPDATE {t} SET label = 'z' WHERE id = 1"),
                format!("DELETE FROM {t} WHERE id = 1"),
                format!("TRUNCATE {t}"),
                format!("TRUNCATE {other}, {t}"),
                format!("INSERT INTO {t} (id, label) SELECT id, label FROM {other}"),
                format!(
                    "EXPLAIN ANALYZE INSERT INTO {t} (id, label) SELECT id, label FROM {other}"
                ),
                format!("ALTER TABLE {t} ADD COLUMN extra BIGINT"),
                format!("DROP TABLE {t}"),
            ] {
                for extended in [false, true] {
                    let what = format!("`{sql}` {setting} extended {extended}");
                    let answer = run_statement(&mut b, &sql, extended);
                    let messages = tokio::time::timeout(WAIT * 10, answer)
                        .await
                        .unwrap_or_else(|_| panic!("{what} still waits"));
                    expect_error(&messages, code, &what);
                }
            }
            exec(&mut b, &format!("RESET {setting}")).await;
        }
        exec(&mut a, "COMMIT").await;
        tokio::time::sleep(WAIT).await;
        assert_eq!(labeled_ids(&mut b, &t).await, ["1|a", "2|a"]);
        assert_eq!(labeled_ids(&mut b, &other).await, ["7|a"]);
    });
}

/// A cancel request ends the wait for a table lock (57014), and the statement
/// is not applied later.
#[test]
fn a_cancel_request_ends_a_lock_wait() {
    run(async {
        let (server, mut a, mut b, t) = two_connections("cancel_a").await;
        let row = |id: i32| format!("INSERT INTO {t} (id, label) VALUES ({id}, 'a')");
        exec(&mut a, &format!("BEGIN; {}", row(1))).await;
        for extended in [false, true] {
            start_statement(&mut b, &row(2), extended).await;
            tokio::time::sleep(WAIT).await;
            request_cancel(&server, &b.startup).await;
            let messages = tokio::time::timeout(WAIT * 6, b.until_ready())
                .await
                .expect("the canceled statement still waits");
            expect_error(&messages, "57014", &format!("extended {extended}"));
        }
        exec(&mut a, "COMMIT").await;
        tokio::time::sleep(WAIT).await;
        assert_eq!(labeled_ids(&mut b, &t).await, ["1|a"]);
        exec(&mut b, &row(3)).await;
        // A request that comes too late ends no later statement.
        for (extended, held, waiting) in [(false, 4, 5), (true, 6, 7)] {
            exec(&mut a, &format!("BEGIN; {}", row(held))).await;
            request_cancel(&server, &b.startup).await;
            tokio::time::sleep(WAIT).await;
            start_statement(&mut b, &row(waiting), extended).await;
            tokio::time::sleep(WAIT).await;
            exec(&mut a, "COMMIT").await;
            assert_eq!(error(&b.until_ready().await), None, "extended {extended}");
        }
        assert_eq!(
            labeled_ids(&mut b, &t).await,
            ["1|a", "3|a", "4|a", "5|a", "6|a", "7|a"]
        );
    });
}

/// A write over REST does not wait forever for an open pgwire transaction: it
/// ends with 409, is not applied, and works once the table is free.
#[test]
fn a_rest_write_does_not_wait_forever_for_an_open_transaction() {
    run(async {
        let (server, mut a, mut b, t) = two_connections("rest_a").await;
        let insert = |id: i32| format!("INSERT INTO {t} (id, label) VALUES ({id}, 'a')");
        let (rest, url) = server.rest_client().expect("REST client");
        let post = async |sql: String| {
            let request = rest
                .post(format!("{url}/api/v2/sql"))
                // The tenant pgwire takes from the database name.
                .header("x-tenant-id", "proximadb")
                .timeout(std::time::Duration::from_secs(40))
                .json(&serde_json::json!({ "query": sql }))
                .send();
            let response = request.await.expect("an answer over REST");
            let status = response.status().as_u16();
            (status, response.text().await.unwrap_or_default())
        };
        let (status, body) = post(insert(1)).await;
        assert_eq!(status, 200, "{body}");
        exec(&mut a, &format!("BEGIN; {}", insert(2))).await;
        let (status, body) = post(insert(3)).await;
        assert_eq!(status, 409, "{body}");
        exec(&mut a, "COMMIT").await;
        assert_eq!(labeled_ids(&mut b, &t).await, ["1|a", "2|a"]);
        let (status, body) = post(insert(4)).await;
        assert_eq!(status, 200, "{body}");
    });
}

/// COPY into a table another transaction holds waits as INSERT does, ends at
/// the same timeouts with nothing stored, and stores its rows once the table is
/// free.
#[test]
fn a_copy_waits_for_the_table_and_ends_at_the_timeouts() {
    async fn copy(wire: &mut Wire, table: &str, row: &str) -> Vec<Msg> {
        wire.send(b'Q', &cstr(&format!("COPY {table} FROM STDIN")))
            .await;
        wire.until(b'G').await;
        wire.send(b'd', row.as_bytes()).await;
        wire.send(b'c', b"").await;
        tokio::time::timeout(WAIT * 10, wire.until_ready())
            .await
            .expect("COPY still waits")
    }
    run(async {
        let (_server, mut a, mut b, t) = two_connections("lock_copy").await;
        let held = format!("BEGIN; INSERT INTO {t} (id, label) VALUES (1, 'a')");
        exec(&mut a, &held).await;
        for (setting, code) in [("lock_timeout", "55P03"), ("statement_timeout", "57014")] {
            exec(&mut b, &format!("SET {setting} = '300ms'")).await;
            let messages = copy(&mut b, &t, "2\tb\n").await;
            expect_error(&messages, code, setting);
            exec(&mut b, &format!("RESET {setting}")).await;
        }
        exec(&mut a, "COMMIT").await;
        tokio::time::sleep(WAIT).await;
        assert_eq!(labeled_ids(&mut b, &t).await, ["1|a"]);
        let messages = copy(&mut b, &t, "3\tc\n").await;
        assert_eq!(command_tags(&messages), ["COPY 1"], "{messages:?}");
        assert_eq!(labeled_ids(&mut b, &t).await, ["1|a", "3|c"]);
    });
}

/// A client that goes away while its statement waits for a lock: the statement
/// is not applied when the lock comes.
#[test]
fn a_write_whose_client_has_gone_is_not_applied() {
    run(async {
        for extended in [false, true] {
            let (server, mut a, mut b, t) = two_connections("gone_a").await;
            let mut c = connect(&server).await;
            let row = |id: i32| format!("INSERT INTO {t} (id, label) VALUES ({id}, 'a')");
            exec(&mut a, &format!("BEGIN; {}", row(1))).await;
            start_statement(&mut b, &row(2), extended).await;
            start_statement(&mut c, &format!("TRUNCATE {t}"), extended).await;
            tokio::time::sleep(WAIT).await;
            b.drop_socket();
            c.drop_socket();
            tokio::time::sleep(WAIT).await;
            exec(&mut a, "COMMIT").await;
            tokio::time::sleep(WAIT).await;
            assert_eq!(
                labeled_ids(&mut a, &t).await,
                ["1|a"],
                "extended {extended}"
            );
        }
    });
}

/// A write that waited for an open transaction acts on the rows that one left,
/// not on those it saw before it waited.
#[test]
fn a_write_that_waited_reads_its_rows_after_the_wait() {
    run(async {
        for extended in [false, true] {
            for (writer, waiter, tag, left) in [
                (
                    "UPDATE {t} SET label = 'kept' WHERE id = 2",
                    "DELETE FROM {t} WHERE label = 'x'",
                    "DELETE 1",
                    &["2|kept"][..],
                ),
                (
                    "UPDATE {t} SET label = 'kept' WHERE id = 2",
                    "UPDATE {t} SET label = 'y' WHERE label = 'x'",
                    "UPDATE 1",
                    &["1|y", "2|kept"][..],
                ),
                (
                    "INSERT INTO {t} (id, label) VALUES (3, 'x')",
                    "TRUNCATE {t}",
                    "TRUNCATE TABLE",
                    &[][..],
                ),
            ] {
                let (_server, mut a, mut b, t) = two_connections("wait_a").await;
                let sql = |text: &str| text.replace("{t}", &t);
                let seed = sql("INSERT INTO {t} (id, label) VALUES (1, 'x'), (2, 'x')");
                exec(&mut a, &seed).await;
                exec(&mut a, &format!("BEGIN; {}", sql(writer))).await;
                start_statement(&mut b, &sql(waiter), extended).await;
                tokio::time::sleep(WAIT).await;
                exec(&mut a, "COMMIT").await;
                let messages = b.until_ready().await;
                assert_eq!(error(&messages), None, "`{waiter}` extended {extended}");
                assert_eq!(command_tags(&messages), [tag], "extended {extended}");
                assert_eq!(labeled_ids(&mut a, &t).await, left, "`{waiter}`");
            }
        }
    });
}

/// The command tag of a lone statement means its commit: a client that reads
/// the tag, and not yet ReadyForQuery, finds the row from another connection.
#[test]
fn the_tag_of_a_lone_simple_write_follows_its_commit() {
    run(async {
        let (_server, mut a, mut b, t) = two_connections("tag_a").await;
        let total = format!("SELECT count(*) FROM {t}");
        for id in 1..=20 {
            let insert = format!("INSERT INTO {t} (id, label) VALUES ({id}, 'a')");
            start_statement(&mut a, &insert, false).await;
            let messages = a.until(b'C').await;
            assert_eq!(command_tags(&messages), ["INSERT 0 1"]);
            assert_eq!(count(&mut b, &total).await, id, "after the tag of row {id}");
            a.until_ready().await;
        }
    });
}

/// The wait of an extended round trip ends at the shorter of the two timeouts.
#[test]
fn lock_wait_ends_at_the_shorter_of_the_two_timeouts() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("lock_b");
        table(&mut a, &t).await;
        exec(
            &mut a,
            &format!("BEGIN; INSERT INTO {t} (id, label) VALUES (1, 'a')"),
        )
        .await;
        for (settings, code) in [
            (&["SET lock_timeout = '300ms'"][..], "55P03:"),
            (&["SET lock_timeout = 300"][..], "55P03:"),
            (&["SET statement_timeout = '0.3s'"][..], "57014:"),
            (
                &[
                    "SET lock_timeout = '300ms'",
                    "SET statement_timeout = '1min'",
                ][..],
                "55P03:",
            ),
        ] {
            let mut b = connect(&server).await;
            for setting in settings {
                exec(&mut b, setting).await;
            }
            let started = std::time::Instant::now();
            let messages = b
                .round_trip(&one_statement(&format!(
                    "INSERT INTO {t} (id, label) VALUES (2, 'b')"
                )))
                .await;
            assert_eq!(
                error(&messages).as_deref().map(|e| e.starts_with(code)),
                Some(true),
                "{settings:?}: {messages:?}"
            );
            assert!(
                started.elapsed() < std::time::Duration::from_secs(8),
                "{settings:?} waited {:?}",
                started.elapsed()
            );
        }
        exec(&mut a, "ROLLBACK").await;
    });
}

/// One unit takes more than the 8 MiB the statement buffer held, and past its
/// bound it is 54000 with nothing written.
#[test]
fn a_unit_past_the_memory_bound_is_54000_and_writes_nothing() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("bound_x");
        table(&mut a, &t).await;
        let label = "x".repeat(900_000);
        let group = |ids: std::ops::Range<i32>| {
            ids.flat_map(|id| {
                one_statement(&format!(
                    "INSERT INTO {t} (id, label) VALUES ({id}, '{label}')"
                ))
            })
            .collect::<Vec<_>>()
        };
        let messages = a.round_trip(&group(0..12)).await;
        assert_eq!(error(&messages), None);
        let total = format!("SELECT count(*) FROM {t}");
        assert_eq!(count(&mut a, &total).await, 12);
        let messages = a.round_trip(&group(100..180)).await;
        let refusal = error(&messages).unwrap_or_default();
        assert!(refusal.starts_with("54000:"), "{refusal}");
        assert_eq!(count(&mut a, &total).await, 12);
    });
}

/// The bound counts the rows a unit holds, not the length of its SQL: a few
/// short UPDATEs of long rows pass it.
#[test]
fn the_memory_bound_counts_the_staged_rows() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("bound_y");
        exec(
            &mut a,
            &format!("CREATE TABLE {t} (id BIGINT PRIMARY KEY, n BIGINT, label VARCHAR)"),
        )
        .await;
        let label = "x".repeat(900_000);
        for id in 0..10 {
            let row = format!("INSERT INTO {t} (id, n, label) VALUES ({id}, 0, '{label}')");
            exec(&mut a, &row).await;
        }
        for extended in [false, true] {
            exec(&mut a, "BEGIN").await;
            let mut accepted = 0;
            let refusal = loop {
                assert!(accepted < 12, "108 MB of rows staged, extended {extended}");
                let n = accepted + 1;
                let update = format!("UPDATE {t} SET n = {n} WHERE id >= 0");
                let messages = run_statement(&mut a, &update, extended).await;
                if error(&messages).is_some() {
                    break messages;
                }
                accepted += 1;
            };
            expect_error(&refusal, "54000", "past the bound");
            assert!(accepted >= 7, "refused after {accepted} x 9 MB");
            assert_eq!(command_tags(&a.simple("ROLLBACK").await), ["ROLLBACK"]);
            let changed = format!("SELECT count(*) FROM {t} WHERE n > 0");
            assert_eq!(count(&mut a, &changed).await, 0);
        }
    });
}

/// ── RETURNING refusals ─────────────────────────────────────────────────────

/// A RETURNING column the table does not have refuses the statement before it
/// writes, on both protocols; a table that does not exist is 42P01.
#[test]
fn a_returning_list_that_cannot_be_resolved_writes_nothing() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("ret_x");
        table(&mut a, &t).await;
        exec(
            &mut a,
            &format!("INSERT INTO {t} (id, label) VALUES (1, 'a')"),
        )
        .await;
        for (sql, code) in [
            (
                format!("INSERT INTO {t} (id, label) VALUES (2, 'b') RETURNING nosuch"),
                "42703:",
            ),
            (
                format!("UPDATE {t} SET label = 'z' WHERE id = 1 RETURNING nosuch"),
                "42703:",
            ),
            (
                format!("DELETE FROM {t} WHERE id = 1 RETURNING nosuch"),
                "42703:",
            ),
            (
                format!("DELETE FROM {t}_none WHERE id = 1 RETURNING id"),
                "42P01:",
            ),
            (
                format!("INSERT INTO {t} (id, label) VALUES (2, 'b') RETURNING other.id"),
                "42P01:",
            ),
            (
                format!("DELETE FROM {t} WHERE id = 1 RETURNING other.*"),
                "42P01:",
            ),
        ] {
            for extended in [false, true] {
                let messages = if extended {
                    a.round_trip(&one_statement(&sql)).await
                } else {
                    a.simple(&sql).await
                };
                assert_eq!(
                    error(&messages).as_deref().map(|e| e.starts_with(code)),
                    Some(true),
                    "`{sql}` extended {extended}: {messages:?}"
                );
                assert_eq!(labeled_ids(&mut a, &t).await, ["1|a"], "`{sql}`");
            }
        }
    });
}

/// The target's alias qualifies RETURNING columns, and an unquoted output
/// alias folds to lowercase, on both protocols.
#[test]
fn returning_reads_the_target_alias_and_folds_an_unquoted_output_name() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("ret_y");
        table(&mut a, &t).await;
        exec(
            &mut a,
            &format!("INSERT INTO {t} (id, label) VALUES (1, 'a')"),
        )
        .await;
        let sql = format!("UPDATE {t} AS x SET label = 'b' WHERE id = 1 RETURNING x.id AS Foo");
        expect_result(&a.simple(&sql).await, &[("foo", 20)], &[&["1"]]);
        expect_result(
            &a.round_trip(&one_statement(&sql)).await,
            &[("foo", 20)],
            &[&["1"]],
        );
    });
}

/// ── A failed transaction ───────────────────────────────────────────────────

/// In a failed transaction a statement is not analyzed: an unknown column is
/// 25P02, on both protocols. `ROLLBACK; INSERT` in one message ends it, and the
/// rest of the message runs in a transaction of its own.
#[test]
fn a_failed_transaction_ends_inside_a_message_and_analyzes_nothing_before() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("fail_a");
        table(&mut a, &t).await;
        let row = |id: i32| format!("INSERT INTO {t} (id, label) VALUES ({id}, 'a')");
        for (id, end) in [(1, "ROLLBACK"), (2, "COMMIT")] {
            assert_eq!(ready_status(&a.simple("BEGIN; SELECT 1/0").await), "E");
            for extended in [false, true] {
                let unknown = format!("{} RETURNING nosuch", row(9));
                let messages = run_statement(&mut a, &unknown, extended).await;
                expect_error(&messages, "25P02", &format!("extended {extended}"));
            }
            let messages = a.simple(&format!("{end}; {}", row(id))).await;
            assert_eq!(error(&messages), None, "{messages:?}");
            assert_eq!(command_tags(&messages), ["ROLLBACK", "INSERT 0 1"]);
            assert_eq!(ready_status(&messages), "I");
        }
        // The rest of the message is one unit: its error undoes its insert.
        a.simple("BEGIN; SELECT 1/0").await;
        let messages = a.simple(&format!("ROLLBACK; {}; SELECT 1/0", row(3))).await;
        expect_error(&messages, "22012", "after ROLLBACK");
        assert_eq!(ready_status(&messages), "I");
        assert_eq!(labeled_ids(&mut a, &t).await, ["1|a", "2|a"]);
    });
}

/// ── Session default, vector tables, result cache ───────────────────────────

/// The read-only session default refuses a write outside a transaction block
/// too, and `ISOLATION LEVEL` alone does not clear it.
#[test]
fn a_read_only_session_default_refuses_writes_outside_a_transaction_block() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("sess_b");
        table(&mut a, &t).await;
        exec(
            &mut a,
            "SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY",
        )
        .await;
        exec(
            &mut a,
            "SET SESSION CHARACTERISTICS AS TRANSACTION ISOLATION LEVEL READ COMMITTED",
        )
        .await;
        let insert = format!("INSERT INTO {t} (id, label) VALUES (1, 'no')");
        for messages in [
            a.simple(&insert).await,
            a.simple(&format!("SELECT 1; {insert}")).await,
            a.round_trip(&one_statement(&insert)).await,
            a.simple(&format!("TRUNCATE {t}")).await,
        ] {
            assert_eq!(
                error(&messages).as_deref().map(|e| e.starts_with("25006:")),
                Some(true),
                "{messages:?}"
            );
        }
        assert!(labeled_ids(&mut a, &t).await.is_empty());
    });
}

/// The default access mode is one setting, `default_transaction_read_only`:
/// `SET SESSION CHARACTERISTICS` and `SET` both write it; RESET, DISCARD ALL and
/// the ROLLBACK of the transaction that set it take it back; and the client is
/// told each change (PostgreSQL).
#[test]
fn the_read_only_session_default_is_a_session_parameter() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("sess_c");
        table(&mut a, &t).await;
        let mut id = 0;
        for set in [
            "SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY",
            "SET default_transaction_read_only = on",
            "SET default_transaction_read_only TO 'true'",
        ] {
            for reset in [
                "SET SESSION CHARACTERISTICS AS TRANSACTION READ WRITE",
                "SET default_transaction_read_only = off",
                "SET default_transaction_read_only TO DEFAULT",
                "RESET default_transaction_read_only",
                "RESET ALL",
                "DISCARD ALL",
            ] {
                for extended in [false, true] {
                    id += 1;
                    let what = format!("`{set}` `{reset}` extended {extended}");
                    let insert = format!("INSERT INTO {t} (id, label) VALUES ({id}, 'a')");
                    let messages = run_statement(&mut a, set, extended).await;
                    assert_eq!(
                        reported_read_only(&messages).as_deref(),
                        Some("on"),
                        "{what}"
                    );
                    let messages = run_statement(&mut a, &insert, extended).await;
                    expect_error(&messages, "25006", &what);
                    let messages = run_statement(&mut a, reset, extended).await;
                    assert_eq!(error(&messages), None, "{what}");
                    assert_eq!(
                        reported_read_only(&messages).as_deref(),
                        Some("off"),
                        "{what}"
                    );
                    let messages = run_statement(&mut a, &insert, extended).await;
                    assert_eq!(error(&messages), None, "{what}");
                }
            }
            // Undone with its transaction: a ROLLBACK, and an error.
            for end in ["ROLLBACK", "SELECT 1/0; ROLLBACK"] {
                id += 1;
                a.simple(&format!("BEGIN; {set}; {end}")).await;
                a.simple("ROLLBACK").await;
                exec(
                    &mut a,
                    &format!("INSERT INTO {t} (id, label) VALUES ({id}, 'a')"),
                )
                .await;
            }
            // Kept by its commit.
            exec(&mut a, &format!("BEGIN; {set}; COMMIT")).await;
            let insert = format!("INSERT INTO {t} (id, label) VALUES (0, 'a')");
            expect_error(&a.simple(&insert).await, "25006", set);
            exec(&mut a, "RESET ALL").await;
        }
        // SET LOCAL ends with its transaction; a value that is no Boolean is refused.
        exec(
            &mut a,
            "BEGIN; SET LOCAL default_transaction_read_only = on; COMMIT",
        )
        .await;
        exec(
            &mut a,
            &format!("INSERT INTO {t} (id, label) VALUES (0, 'a')"),
        )
        .await;
        let messages = a.simple("SET default_transaction_read_only = maybe").await;
        expect_error(&messages, "22023", "maybe");
    });
}

/// With the OLAP result cache on, a query outside a transaction looks in it;
/// inside a unit that holds staged writes it does not, since a result cached
/// before them would hide them. (Not a materialized table: the cache skips
/// those anyway.)
#[test]
fn a_query_does_not_look_in_the_result_cache_while_it_holds_staged_writes() {
    // SAFETY: no other thread of this process runs yet (nextest gives each
    // test its own process).
    unsafe { std::env::set_var("PROXIMADB_QUERY_RESULT_CACHE", "1") };
    fn lookups() -> u64 {
        let cache = proximadb::network::postgres::relational_pipeline::olap_result_cache();
        let stats = cache.expect("the cache is on in this process").stats();
        stats.hits + stats.misses
    }
    run(async {
        let (_server, mut a, mut b, t) = two_connections("cache_a").await;
        let insert = |id: i32| format!("INSERT INTO {t} (id, label) VALUES ({id}, 'x')");
        exec(&mut a, &insert(1)).await;
        let sql = format!("SELECT COUNT(*) AS c FROM {t}");
        let before = lookups();
        assert_eq!(count(&mut a, &sql).await, 1);
        let outside = lookups();
        assert!(outside > before, "outside a transaction the cache is read");

        exec(&mut a, &format!("BEGIN; {}", insert(2))).await;
        assert_eq!(count(&mut a, &sql).await, 2, "its own staged row");
        assert_eq!(lookups(), outside, "the cache was read inside the unit");
        assert_eq!(count(&mut b, &sql).await, 1, "another connection");
        exec(&mut a, "ROLLBACK").await;
        assert_eq!(count(&mut a, &sql).await, 1, "after ROLLBACK");
    });
}

/// A table with a VECTOR column does not commit atomically yet: a write to it
/// inside an explicit transaction is refused, and nothing is written.
#[test]
fn a_vector_table_cannot_join_an_explicit_transaction() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        let t = server.unique_name("vec_a");
        exec(
            &mut a,
            &format!("CREATE TABLE {t} (id BIGINT PRIMARY KEY, e VECTOR(3))"),
        )
        .await;
        let insert = format!("INSERT INTO {t} (id, e) VALUES (1, '[1,2,3]')");
        let messages = a.simple(&format!("BEGIN; {insert}")).await;
        assert_eq!(
            error(&messages).as_deref().map(|e| e.starts_with("0A000:")),
            Some(true),
            "{messages:?}"
        );
        assert_eq!(ready_status(&messages), "E");
        exec(&mut a, "ROLLBACK").await;
        let total = format!("SELECT count(*) FROM {t}");
        assert_eq!(count(&mut a, &total).await, 0);
        exec(&mut a, &insert).await;
        assert_eq!(count(&mut a, &total).await, 1);
    });
}

/// A write to a table with a VECTOR column, in a message or a Sync group, sees
/// the rows the statements before it wrote, and does not wait for a lock its own
/// connection holds. A later error undoes neither (TD-PGOLTP-9).
#[test]
fn a_vector_table_write_follows_the_writes_before_it() {
    run(async {
        let server = TestPgServer::start().await.expect("server");
        let mut a = connect(&server).await;
        for extended in [false, true] {
            let (parent, child) = (server.unique_name("note"), server.unique_name("embedding"));
            table(&mut a, &parent).await;
            exec(
                &mut a,
                &format!(
                    "CREATE TABLE {child} (id BIGINT PRIMARY KEY, did BIGINT, e VECTOR(3), \
                     FOREIGN KEY (did) REFERENCES {parent}(id) ON DELETE CASCADE)"
                ),
            )
            .await;
            let doc = |id: i32| format!("INSERT INTO {parent} (id, label) VALUES ({id}, 'a')");
            let vector = |id: i32, doc: i32| {
                format!("INSERT INTO {child} (id, did, e) VALUES ({id}, {doc}, '[1,2,3]')")
            };
            for statements in [
                vec![doc(1), vector(1, 1)],
                vec![
                    format!("{} ON CONFLICT (id) DO UPDATE SET label = 'b'", doc(2)),
                    vector(2, 2),
                ],
                vec![doc(3), format!("DELETE FROM {parent} WHERE id = 1")],
            ] {
                let answer = async {
                    if extended {
                        let group: Vec<_> = statements
                            .iter()
                            .flat_map(|sql| one_statement(sql))
                            .collect();
                        a.round_trip(&group).await
                    } else {
                        a.simple(&statements.join("; ")).await
                    }
                };
                let messages = tokio::time::timeout(std::time::Duration::from_secs(8), answer)
                    .await
                    .unwrap_or_else(|_| panic!("{statements:?} waits for itself"));
                assert_eq!(error(&messages), None, "{statements:?} extended {extended}");
            }
            assert_eq!(labeled_ids(&mut a, &parent).await, ["2|a", "3|a"]);
            let left = format!("SELECT count(*) FROM {child}");
            assert_eq!(count(&mut a, &left).await, 1, "extended {extended}");
            if !extended {
                let messages = a
                    .simple(&format!("{}; {}; SELECT 1/0", doc(4), vector(4, 4)))
                    .await;
                expect_error(&messages, "22012", "the division");
                assert_eq!(count(&mut a, &left).await, 2);
                assert_eq!(labeled_ids(&mut a, &parent).await, ["2|a", "3|a", "4|a"]);
            }
        }
    });
}
